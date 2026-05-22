"""OpenAI-compatible chat loop against vLLM with tool calling.

Flow per run:

1. System prompt + user message (schema, media note, optional image; video may be deferred).
2. Up to ``settings.max_tool_rounds`` rounds of ``chat.completions`` with tools.
3. On each round: execute ``web_search`` (SerpAPI) and/or honor ``request_visual_context``
   (attach deferred ``video_url`` as a follow-up user message).
4. If the model returns JSON in ``content``, parse and return; otherwise append
   :func:`vl_tool_agent.prompts.finalize_json_user_message` and call vLLM once without tools.

Qwen models may emit tools as native ``tool_calls`` or as ``<tool_call>`` XML in ``content``;
see :func:`parse_qwen_tool_calls_from_content` when ``VL_PARSE_TOOL_XML`` is enabled.
"""

from __future__ import annotations

import json
import os
import copy
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from openai import APIConnectionError, OpenAI

from vl_tool_agent.config import Settings, load_settings
from vl_tool_agent.messages import build_visual_context_user_content
from vl_tool_agent.prompts import finalize_json_user_message, system_prompt
from vl_tool_agent.serper_tool import web_search

# OpenAI function-tool definitions passed to vLLM (--enable-auto-tool-choice + qwen3_xml).
TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web for factual grounding about a named attraction, venue, "
                "business, event, or location."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Single composite search query containing all needed facts."
                        ),
                    },
                    "attraction_key": {
                        "type": "string",
                        "description": (
                            "Stable identifier for the attraction row."
                        ),
                    },
                },
                "required": ["query", "attraction_key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "request_visual_context",
            "description": (
                "Attach deferred video frames so the assistant can inspect on-screen "
                "visual information not present in text."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": (
                            "What missing information the visuals may reveal."
                        ),
                    }
                },
                "required": ["reason"],
            },
        },
    },
]

SUPPORTED_TOOL_NAMES = frozenset({"web_search", "request_visual_context"})


def tools_for_settings(s: Settings) -> list[dict[str, Any]]:
    """Tool definitions; when one-search-per-attraction is on, require ``attraction_key`` for ``web_search``."""
    out = copy.deepcopy(TOOLS)
    if s.web_search_one_per_attraction:
        fn = out[0]["function"]
        params = fn["parameters"]
        props = params.setdefault("properties", {})
        props["attraction_key"] = {
            "type": "string",
            "description": (
                "Stable id for this attraction row (e.g. slug from title|type|city). "
                "At most one live SerpAPI web_search per distinct key per run; put hours, address, menu, and dates into one query."
            ),
        }
        params["required"] = ["query", "attraction_key"]
        fn["description"] = (
            "One search per attraction: pass attraction_key and a single composite query (hours + address + menu + dates as needed). "
            + fn["description"]
        )
    return out


def _web_search_dedupe_key(args: dict[str, Any]) -> str:
    """Stable key for one-search-per-attraction: ``attraction_key`` or normalized query."""
    k = str(args.get("attraction_key", "")).strip().lower()
    if k:
        return k
    q = str(args.get("query", "")).strip().lower()
    return re.sub(r"\s+", " ", q)[:800]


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
    """Parse a single JSON object from assistant text (strips optional markdown fences)."""
    raw = _strip_json_fence(text)
    return json.loads(raw)


def _raw_debug_enabled() -> bool:
    v = (os.environ.get("VL_DEBUG_RAW_COMPLETIONS") or "").strip().lower()
    return v in ("1", "true", "yes", "on")


def _initial_input_debug_enabled() -> bool:
    v = (os.environ.get("VL_DEBUG_INITIAL_INPUT") or "").strip().lower()
    return v in ("1", "true", "yes", "on")


def _media_note_debug_enabled() -> bool:
    v = (os.environ.get("VL_DEBUG_MEDIA_NOTE") or "").strip().lower()
    return v in ("1", "true", "yes", "on")


def debug_media_note_logged(media_note: str) -> None:
    """If ``VL_DEBUG_MEDIA_NOTE`` is set, log the Media block sent to the model (caption/transcript)."""
    if not _media_note_debug_enabled():
        return
    note = (media_note or "").strip()
    has_caption = "caption:\n" in note
    has_transcript = "transcript:\n" in note
    cap_len = 0
    tr_len = 0
    if has_caption:
        cap_part = note.split("caption:\n", 1)[1]
        cap_body = cap_part.split("\ntranscript:\n", 1)[0] if has_transcript else cap_part
        cap_len = len(cap_body.strip())
    if has_transcript:
        tr_body = note.split("transcript:\n", 1)[-1]
        tr_len = len(tr_body.strip())
    summary = (
        f"has_caption={has_caption} caption_chars={cap_len} "
        f"has_transcript={has_transcript} transcript_chars={tr_len} media_note_chars={len(note)}"
    )
    text = f"\n--- VL_DEBUG_MEDIA_NOTE ({summary}) ---\n{note}\n--- end VL_DEBUG_MEDIA_NOTE ---\n"
    _append_raw_debug_log(text)


def _raw_completions_log_path() -> str:
    return (os.environ.get("VL_RAW_COMPLETIONS_LOG") or "raw_completions.log").strip() or "raw_completions.log"


def truncate_raw_completions_log() -> None:
    """Truncate the raw completions log file (fresh start for each CLI run)."""
    path = _raw_completions_log_path()
    try:
        with open(path, "w", encoding="utf-8"):
            pass
    except OSError:
        pass


def _append_raw_debug_log(text: str) -> None:
    """Write to stderr and append to the raw log file (same destination for completions + tool bodies)."""
    sys.stderr.write(text)
    path = _raw_completions_log_path()
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)
    except OSError:
        pass


def _sanitize_vlm_content_for_debug(content: Any, *, max_text_chars: int = 80_000) -> Any:
    """Make message content safe to print (omit huge data: URLs; cap giant text)."""
    if isinstance(content, str):
        if content.startswith("data:") and "base64" in content[:80].lower():
            return f"[omitted inline data URL, {len(content)} chars]"
        if len(content) > max_text_chars:
            return content[: max_text_chars - 40] + f"\n… [text truncated, total {len(content)} chars]"
        return content
    if isinstance(content, list):
        out: list[Any] = []
        for part in content:
            if not isinstance(part, dict):
                out.append(part)
                continue
            p = dict(part)
            t = p.get("type")
            if t == "text" and isinstance(p.get("text"), str):
                txt = p["text"]
                if len(txt) > max_text_chars:
                    p["text"] = txt[: max_text_chars - 40] + f"\n… [text truncated, total {len(txt)} chars]"
            elif t == "image_url" and isinstance(p.get("image_url"), dict):
                u = (p["image_url"].get("url") or "") if isinstance(p["image_url"], dict) else ""
                if isinstance(u, str) and u.startswith("data:"):
                    p = {**p, "image_url": {"url": f"[omitted inline image, {len(u)} chars]"}}
            elif t == "video_url" and isinstance(p.get("video_url"), dict):
                u = (p["video_url"].get("url") or "") if isinstance(p["video_url"], dict) else ""
                if isinstance(u, str) and u.startswith("data:"):
                    p = {**p, "video_url": {"url": f"[omitted inline video, {len(u)} chars]"}}
            out.append(p)
        return out
    return content


def _debug_initial_vlm_input_logged(
    messages: list[dict[str, Any]],
    *,
    settings: Settings,
    deferred_video_url: str | None = None,
) -> None:
    """If ``VL_DEBUG_INITIAL_INPUT`` is set, log system + first user turn (caption/schema context) to stderr and log file."""
    if not _initial_input_debug_enabled():
        return
    snapshot: list[dict[str, Any]] = []
    for m in messages[:2]:
        role = m.get("role")
        content = m.get("content")
        snapshot.append(
            {
                "role": role,
                "content": _sanitize_vlm_content_for_debug(content),
            }
        )
    block: dict[str, Any] = {
        "vllm_base_url": settings.vllm_base_url,
        "vllm_model": settings.vllm_model,
        "deferred_video_url": (
            "[set; omitted from log — enable VL_DEBUG_DEFERRED_VIDEO_URL=1 to print]"
            if deferred_video_url
            else None
        ),
        "initial_messages": snapshot,
    }
    if deferred_video_url and (os.environ.get("VL_DEBUG_DEFERRED_VIDEO_URL") or "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        dv = deferred_video_url
        if isinstance(dv, str) and dv.startswith("data:"):
            block["deferred_video_url"] = f"[inline data URL, {len(dv)} chars]"
        else:
            block["deferred_video_url"] = dv
    text = (
        "\n--- VL_DEBUG_INITIAL_VLM_INPUT ---\n"
        + json.dumps(block, ensure_ascii=False, indent=2, default=str)
        + "\n"
    )
    _append_raw_debug_log(text)


def _slim_raw_completion_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Drop redundant empty ``tool_calls`` lists (same meaning as omitted) after ``exclude_none`` dump."""
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return payload
    slim_choices: list[Any] = []
    for ch in choices:
        if not isinstance(ch, dict):
            slim_choices.append(ch)
            continue
        ch_copy = dict(ch)
        msg = ch_copy.get("message")
        if isinstance(msg, dict):
            msg_copy = dict(msg)
            if msg_copy.get("tool_calls") == []:
                msg_copy.pop("tool_calls", None)
            ch_copy["message"] = msg_copy
        slim_choices.append(ch_copy)
    out = dict(payload)
    out["choices"] = slim_choices
    return out


def _debug_raw_completion_logged(resp: Any, label: str) -> None:
    """If ``VL_DEBUG_RAW_COMPLETIONS`` is set, log full API response JSON to stderr and ``raw_completions.log``."""
    if not _raw_debug_enabled():
        return
    try:
        # Slim debug logs: omit null API keys; strip empty tool_calls (Qwen often uses XML, not native tool_calls).
        payload = _slim_raw_completion_payload(resp.model_dump(exclude_none=True))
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


def _tool_body_from_name_and_args(
    name: str,
    args_str: str,
    s: Settings,
    *,
    used_attraction_keys: set[str] | None = None,
) -> str:
    """Execute one tool call; only ``web_search`` hits SerpAPI (others return status text)."""
    try:
        args = json.loads(args_str or "{}")
    except json.JSONDecodeError:
        args = {}
    if name == "web_search":
        q = str(args.get("query", "")).strip() or "(empty query)"
        dedupe_key: str | None = None
        if used_attraction_keys is not None and s.web_search_one_per_attraction:
            dedupe_key = _web_search_dedupe_key(args)
            if dedupe_key in used_attraction_keys:
                return (
                    "(web_search skipped: attraction_key already searched this run; "
                    "reuse the earlier web_search tool message for that key.)"
                )
        try:
            result = web_search(
                q,
                api_key=s.serper_api_key,
                num=s.serper_num_results,
                title_max=s.serper_title_max_chars,
                snippet_max=s.serper_snippet_max_chars,
                tool_max_chars=s.serper_tool_max_chars,
                gl=s.serper_gl,
                hl=s.serper_hl,
                structured_extract=s.web_search_structured_extract,
                ai_overview_followup=s.ai_overview_followup,
                hint_extract_window_before=s.hint_extract_window_before,
                hint_extract_window_after=s.hint_extract_window_after,
                hint_extract_max_per_label=s.hint_extract_max_per_label,
                hint_extract_fallback_chars=s.hint_extract_fallback_chars,
                hint_extract_max_hint_chars=s.hint_extract_max_hint_chars,
            )
            if dedupe_key is not None and used_attraction_keys is not None:
                used_attraction_keys.add(dedupe_key)
            return result
        except Exception as e:
            return f"web_search error: {e}"
    return f"unknown tool: {name}"


def _visual_reason_from_args(args_str: str) -> str:
    try:
        args = json.loads(args_str or "{}")
    except json.JSONDecodeError:
        args = {}
    return str(args.get("reason", "")).strip()


def _run_web_search_specs(
    tool_specs: list[tuple[str, str, str]],
    s: Settings,
    used_attraction_keys: set[str],
) -> list[tuple[str, str, str]]:
    """Run web_search tools; sequential with dedupe when ``web_search_one_per_attraction``."""
    if not tool_specs:
        return []
    if s.web_search_one_per_attraction:
        return [
            (
                tid,
                name,
                _tool_body_from_name_and_args(
                    name, args_str, s, used_attraction_keys=used_attraction_keys
                ),
            )
            for tid, name, args_str in tool_specs
        ]
    return _tool_bodies_parallel_ordered(tool_specs, s)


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
    deferred_video_url: str | None = None,
    settings: Settings | None = None,
    api_key: str | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Run the vLLM tool loop until JSON is produced or rounds are exhausted.

    Args:
        user_content: First user message (string or OpenAI multimodal parts).
        deferred_video_url: Video URL or ``data:`` URI to attach after ``request_visual_context``.
        settings: Overrides :func:`vl_tool_agent.config.load_settings` when omitted.
        api_key: OpenAI client API key (defaults to ``OPENAI_API_KEY`` or ``EMPTY``).

    Returns:
        ``(raw_assistant_text, parsed_dict)`` — ``parsed_dict`` is ``None`` if JSON parse failed.
    """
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
    _debug_initial_vlm_input_logged(messages, settings=s, deferred_video_url=deferred_video_url)

    # Deferred video: model must call request_visual_context before we attach frames.
    visual_context_enabled = False
    visual_requests_seen = 0

    last_text = ""
    used_attraction_keys: set[str] = set()  # VL_WEB_SEARCH_ONE_PER_ATTRACTION dedupe
    for _ in range(s.max_tool_rounds):
        try:
            resp = client.chat.completions.create(
                model=s.vllm_model,
                messages=messages,
                tools=tools_for_settings(s),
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
            tool_specs = [(tid, name, args_str) for tid, name, args_str in specs if name == "web_search"]
            visual_specs = [(tid, args_str) for tid, name, args_str in specs if name == "request_visual_context"]

            for tid, args_str in visual_specs:
                visual_requests_seen += 1
                reason = _visual_reason_from_args(args_str)
                if visual_context_enabled:
                    body = "VISUAL_CONTEXT_ALREADY_ENABLED"
                elif not deferred_video_url:
                    body = "VISUAL_CONTEXT_UNAVAILABLE"
                elif visual_requests_seen > max(1, s.max_visual_requests):
                    body = "VISUAL_CONTEXT_REQUEST_LIMIT_REACHED"
                else:
                    visual_context_enabled = True
                    body = "VISUAL_CONTEXT_ENABLED"
                if reason:
                    body = f"{body}: {reason}"
                _debug_tool_result_logged(tid, "request_visual_context", body)
                messages.append({"role": "tool", "tool_call_id": tid, "content": body})

            for tid, name, body in _run_web_search_specs(tool_specs, s, used_attraction_keys):
                _debug_tool_result_logged(tid, name, body)
                messages.append({"role": "tool", "tool_call_id": tid, "content": body})

            if visual_context_enabled and deferred_video_url:
                messages.append(
                    {
                        "role": "user",
                        "content": build_visual_context_user_content(video_url=deferred_video_url),
                    }
                )
                deferred_video_url = None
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
            tool_specs = [(tid, name, args_str) for tid, name, args_str in xml_calls if name == "web_search"]
            visual_specs = [(tid, args_str) for tid, name, args_str in xml_calls if name == "request_visual_context"]

            for tid, args_str in visual_specs:
                visual_requests_seen += 1
                reason = _visual_reason_from_args(args_str)
                if visual_context_enabled:
                    body = "VISUAL_CONTEXT_ALREADY_ENABLED"
                elif not deferred_video_url:
                    body = "VISUAL_CONTEXT_UNAVAILABLE"
                elif visual_requests_seen > max(1, s.max_visual_requests):
                    body = "VISUAL_CONTEXT_REQUEST_LIMIT_REACHED"
                else:
                    visual_context_enabled = True
                    body = "VISUAL_CONTEXT_ENABLED"
                if reason:
                    body = f"{body}: {reason}"
                _debug_tool_result_logged(tid, "request_visual_context", body)
                messages.append({"role": "tool", "tool_call_id": tid, "content": body})

            for tid, name, body in _run_web_search_specs(tool_specs, s, used_attraction_keys):
                _debug_tool_result_logged(tid, name, body)
                messages.append({"role": "tool", "tool_call_id": tid, "content": body})

            if visual_context_enabled and deferred_video_url:
                messages.append(
                    {
                        "role": "user",
                        "content": build_visual_context_user_content(video_url=deferred_video_url),
                    }
                )
                deferred_video_url = None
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
