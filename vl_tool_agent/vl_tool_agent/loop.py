"""OpenAI-compatible chat loop against vLLM with web_search tool."""

from __future__ import annotations

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from openai import APIConnectionError, OpenAI

from vl_tool_agent.config import Settings, load_settings
from vl_tool_agent.prompts import finalize_json_user_message, system_prompt
from vl_tool_agent.serper_tool import web_search

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web (Google via SerpAPI): AI Overview prose when available (no source list); otherwise fetches main text from up to two successful HTTPS page loads (tries further organic results on failure) when dependencies are installed, else organic snippets.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "search query"}},
                "required": ["query"],
            },
        },
    }
]

SUPPORTED_TOOL_NAMES = frozenset({"web_search"})

_TOOL_CALL_OPEN = re.compile(r"<tool_call>", re.IGNORECASE)
_TOOL_CALL_CLOSE = "</tool_call>"


def _tool_xml_parsing_enabled() -> bool:
    """Default on; set ``VL_PARSE_TOOL_XML=0`` to disable Qwen XML-in-content fallback."""
    v = (os.environ.get("VL_PARSE_TOOL_XML") or "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def parse_qwen_tool_calls_from_content(text: str) -> list[tuple[str, str, str]]:
    """Parse ``<tool_call>{...}</tool_call>`` blocks. Returns ``(id, name, arguments_json_str)``.

    Used when vLLM leaves ``message.tool_calls`` empty but emits Qwen XML in ``content``.
    """
    if not text or "<tool_call>" not in text.lower():
        return []
    out: list[tuple[str, str, str]] = []
    pos = 0
    dec = json.JSONDecoder()
    while True:
        m = _TOOL_CALL_OPEN.search(text, pos)
        if not m:
            break
        jstart = text.find("{", m.end())
        if jstart < 0:
            break
        close = text.find(_TOOL_CALL_CLOSE, jstart)
        if close < 0:
            break
        chunk = text[jstart:close].strip()
        try:
            obj, _ = dec.raw_decode(chunk)
        except json.JSONDecodeError:
            pos = m.end()
            continue
        if not isinstance(obj, dict):
            pos = close + len(_TOOL_CALL_CLOSE)
            continue
        name = (obj.get("name") or "").strip() or "unknown"
        args = obj.get("arguments")
        if isinstance(args, dict):
            args_str = json.dumps(args, ensure_ascii=False)
        elif isinstance(args, str):
            args_str = args
        else:
            args_str = "{}"
        tid = f"vl_xml_{len(out)}"
        out.append((tid, name, args_str))
        pos = close + len(_TOOL_CALL_CLOSE)
    return out


def _strip_json_fence(text: str) -> str:
    t = text.strip()
    m = re.match(r"^```(?:json)?\s*([\s\S]*?)```\s*$", t)
    if m:
        return m.group(1).strip()
    return t


def parse_json_object(text: str) -> dict[str, Any]:
    raw = _strip_json_fence(text)
    return json.loads(raw)


def _raw_debug_enabled() -> bool:
    v = (os.environ.get("VL_DEBUG_RAW_COMPLETIONS") or "").strip().lower()
    return v in ("1", "true", "yes", "on")


def _raw_completions_log_path() -> str:
    return (os.environ.get("VL_RAW_COMPLETIONS_LOG") or "raw_completions.log").strip() or "raw_completions.log"


def _append_raw_debug_log(text: str) -> None:
    """Write to stderr and append to the raw log file (same destination for completions + tool bodies)."""
    sys.stderr.write(text)
    path = _raw_completions_log_path()
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)
    except OSError:
        pass


def _debug_raw_completion_logged(resp: Any, label: str) -> None:
    """If ``VL_DEBUG_RAW_COMPLETIONS`` is set, log full API response JSON to stderr and ``raw_completions.log``."""
    if not _raw_debug_enabled():
        return
    try:
        payload = resp.model_dump()
    except Exception:
        payload = {"_error": "could not model_dump response", "_repr": repr(resp)}
    text = (
        f"\n--- VL_DEBUG_RAW_COMPLETIONS {label} ---\n"
        + json.dumps(payload, ensure_ascii=False, indent=2, default=str)
        + "\n"
    )
    _append_raw_debug_log(text)


def _debug_tool_result_logged(tool_call_id: str, name: str, content: str) -> None:
    """When ``VL_DEBUG_RAW_COMPLETIONS`` is set, log tool message bodies (search tool text) to stderr and ``raw_completions.log``."""
    if not _raw_debug_enabled():
        return
    block = {
        "tool_call_id": tool_call_id,
        "name": name,
        "content": content,
    }
    text = f"\n--- VL_DEBUG_TOOL_RESULT ---\n{json.dumps(block, ensure_ascii=False, indent=2, default=str)}\n"
    _append_raw_debug_log(text)


def _tool_body_from_name_and_args(name: str, args_str: str, s: Settings) -> str:
    try:
        args = json.loads(args_str or "{}")
    except json.JSONDecodeError:
        args = {}
    if name == "web_search":
        q = str(args.get("query", "")).strip() or "(empty query)"
        try:
            return web_search(
                q,
                api_key=s.serper_api_key,
                num=s.serper_num_results,
                title_max=s.serper_title_max_chars,
                snippet_max=s.serper_snippet_max_chars,
                tool_max_chars=s.serper_tool_max_chars,
                gl=s.serper_gl,
                hl=s.serper_hl,
                structured_extract=s.web_search_structured_extract,
                hint_extract_window_before=s.hint_extract_window_before,
                hint_extract_window_after=s.hint_extract_window_after,
                hint_extract_max_per_label=s.hint_extract_max_per_label,
                hint_extract_fallback_chars=s.hint_extract_fallback_chars,
            )
        except Exception as e:
            return f"web_search error: {e}"
    return f"unknown tool: {name}"


def _tool_bodies_parallel_ordered(
    specs: list[tuple[str, str, str]],
    s: Settings,
) -> list[tuple[str, str, str]]:
    """Run ``_tool_body_from_name_and_args`` in parallel when len(specs) > 1.

    ``specs`` are ``(tool_call_id, name, arguments_json_str)`` in assistant order.
    Returns ``(tool_call_id, name, body)`` in the same order.
    """
    if not specs:
        return []
    if len(specs) == 1:
        tid, name, args_str = specs[0]
        body = _tool_body_from_name_and_args(name, args_str, s)
        return [(tid, name, body)]

    def _one(args: tuple[str, str, str]) -> str:
        _, name, args_str = args
        return _tool_body_from_name_and_args(name, args_str, s)

    max_workers = min(len(specs), 8)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        bodies = list(ex.map(_one, specs))
    return [(specs[i][0], specs[i][1], bodies[i]) for i in range(len(specs))]


def _completion_without_tools(
    client: OpenAI,
    s: Settings,
    messages: list[dict[str, Any]],
) -> tuple[str, dict[str, Any] | None]:
    """Single chat completion with no tools (final JSON extraction)."""
    resp = client.chat.completions.create(
        model=s.vllm_model,
        messages=messages,
        temperature=s.temperature,
    )
    _debug_raw_completion_logged(resp, "finalize_no_tools")
    text = resp.choices[0].message.content or ""
    if not text.strip():
        return text, None
    try:
        return text, parse_json_object(text)
    except (json.JSONDecodeError, ValueError):
        return text, None


def run_tool_loop(
    *,
    user_content: str | list[dict[str, Any]],
    settings: Settings | None = None,
    api_key: str | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Run tool rounds; return (raw_last_message, parsed_json_or_none)."""
    s = settings or load_settings()
    system_text = system_prompt()
    key = api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
    client = OpenAI(base_url=s.vllm_base_url, api_key=key)
    uc: str | list[dict[str, Any]]
    if isinstance(user_content, list):
        uc = user_content
    else:
        uc = [{"type": "text", "text": str(user_content)}]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": uc},
    ]

    last_text = ""
    for _ in range(s.max_tool_rounds):
        try:
            resp = client.chat.completions.create(
                model=s.vllm_model,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=s.temperature,
            )
        except APIConnectionError as e:
            curl = f"{s.vllm_base_url.rstrip('/')}/models"
            raise RuntimeError(
                f"Cannot reach vLLM at {s.vllm_base_url!r}. "
                "Start `vllm serve` on that host and port first (if it crashed, fix GPU memory flags). "
                f"Check with: curl -sS {curl}"
            ) from e
        _debug_raw_completion_logged(resp, "tool_round")
        msg = resp.choices[0].message
        last_text = msg.content or ""

        if msg.tool_calls:
            messages.append(msg.model_dump())
            specs: list[tuple[str, str, str]] = []
            for tc in msg.tool_calls:
                fn = tc.function
                name = fn.name
                try:
                    args = json.loads(fn.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                args_str = json.dumps(args, ensure_ascii=False)
                specs.append((tc.id, name, args_str))
            for tid, name, body in _tool_bodies_parallel_ordered(specs, s):
                _debug_tool_result_logged(tid, name, body)
                messages.append({"role": "tool", "tool_call_id": tid, "content": body})
            continue

        xml_calls: list[tuple[str, str, str]] = []
        if _tool_xml_parsing_enabled():
            xml_calls = parse_qwen_tool_calls_from_content(last_text)

        if xml_calls and any(name in SUPPORTED_TOOL_NAMES for _, name, _ in xml_calls):
            assistant_tool_calls: list[dict[str, Any]] = []
            for tid, name, args_str in xml_calls:
                assistant_tool_calls.append(
                    {
                        "id": tid,
                        "type": "function",
                        "function": {"name": name, "arguments": args_str},
                    }
                )
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": assistant_tool_calls,
                }
            )
            for tid, name, body in _tool_bodies_parallel_ordered(xml_calls, s):
                _debug_tool_result_logged(tid, name, body)
                messages.append({"role": "tool", "tool_call_id": tid, "content": body})
            continue

        if last_text.strip():
            try:
                return last_text, parse_json_object(last_text)
            except (json.JSONDecodeError, ValueError):
                pass
        messages.append(msg.model_dump())
        messages.append({"role": "user", "content": finalize_json_user_message()})
        return _completion_without_tools(client, s, messages)

    messages.append({"role": "user", "content": finalize_json_user_message()})
    return _completion_without_tools(client, s, messages)
