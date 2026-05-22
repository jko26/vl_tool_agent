"""SerpAPI web search tool implementation for the vLLM ``web_search`` function.

Result priority:

1. **Google AI Overview** prose (optional follow-up via ``google_ai_overview`` when stubbed).
2. If no overview: **structured** ``DATE:`` / ``TIME:`` / ``ADDRESS:`` hints from HTTPS page fetches
   (when ``structured_extract=True``), else compact organic snippets or fetched page excerpts.

Requires ``SERPAPI_API_KEY``. Optional ``vl-agent-fetch`` extra for trafilatura page extraction.
"""

from __future__ import annotations

import ipaddress
import json
import os
from typing import Any
from urllib.parse import urlparse

import requests

from vl_tool_agent.tool_hint_extract import (
    HintExtractParams,
    format_fallback_item,
    hint_block_has_date_time_address_complete,
    hint_block_has_time_and_address,
    hint_label_kinds_present,
    structured_hint_lines,
)
from vl_tool_agent.tool_hint_extract.windows import collapse_whitespace

SERPAPI_SEARCH = "https://serpapi.com/search"
_TARGET_SUCCESSFUL_ORGANIC_FETCHES = 2
_ORGANIC_FETCH_FAILURE_PREFIXES = (
    "(install ",
    "(skip:",
    "(no extractable",
    "(fetch failed:",
)


def _organic_fetch_excerpt_failed(excerpt: str) -> bool:
    """True when ``_fetch_single_url_excerpt`` returned an error placeholder, not page text."""
    s = (excerpt or "").strip()
    if not s:
        return True
    return s.startswith(_ORGANIC_FETCH_FAILURE_PREFIXES)


def _api_key(api_key: str | None) -> str:
    key = api_key or os.environ.get("SERPAPI_API_KEY") or os.environ.get("SERPER_API_KEY")
    if not key:
        raise ValueError("SERPAPI_API_KEY (or legacy SERPER_API_KEY) is not set")
    return key


def _serpapi_get(params: dict[str, Any], *, timeout_s: int = 45) -> dict[str, Any]:
    # Never chain HTTPError: its message includes the request URL with api_key= in the query string.
    try:
        r = requests.get(SERPAPI_SEARCH, params=params, timeout=timeout_s)
        r.raise_for_status()
    except requests.HTTPError as e:
        code = e.response.status_code if e.response is not None else 0
        if code == 401:
            raise RuntimeError(
                "SerpAPI returned 401 Unauthorized. Set SERPAPI_API_KEY to a key from "
                "https://serpapi.com/manage-api-key — Serper.dev keys do not work on SerpAPI."
            ) from None
        raise RuntimeError(f"SerpAPI request failed (HTTP {code}).") from None
    except requests.RequestException as e:
        raise RuntimeError(f"SerpAPI request failed: {type(e).__name__}") from None
    try:
        data = r.json()
    except json.JSONDecodeError as e:
        raise RuntimeError("SerpAPI returned non-JSON response.") from e
    err = data.get("error")
    if err:
        raise RuntimeError(str(err))
    return data


def serpapi_google_search_raw(
    query: str,
    *,
    api_key: str | None = None,
    num: int = 5,
    gl: str | None = None,
    hl: str | None = None,
    timeout_s: int = 45,
) -> dict[str, Any]:
    """Low-level SerpAPI ``engine=google`` JSON (includes ``ai_overview`` when present)."""
    key = _api_key(api_key)
    params: dict[str, Any] = {
        "engine": "google",
        "q": query,
        "api_key": key,
        "num": min(max(num, 1), 10),
    }
    if gl:
        params["gl"] = gl
    if hl:
        params["hl"] = hl
    return _serpapi_get(params, timeout_s=timeout_s)


def serpapi_ai_overview_raw(
    page_token: str,
    *,
    api_key: str | None = None,
    timeout_s: int = 45,
) -> dict[str, Any]:
    """Expand a stubbed AI Overview using SerpAPI ``engine=google_ai_overview``."""
    key = _api_key(api_key)
    return _serpapi_get(
        {"engine": "google_ai_overview", "page_token": page_token, "api_key": key},
        timeout_s=timeout_s,
    )


def _block_has_snippet(block: dict[str, Any]) -> bool:
    t = block.get("type")
    if t in ("paragraph", "heading") and (block.get("snippet") or "").strip():
        return True
    if t == "list":
        for item in block.get("list") or []:
            if isinstance(item, str) and item.strip():
                return True
            if isinstance(item, dict):
                if (item.get("snippet") or "").strip() or (item.get("title") or "").strip():
                    return True
                for sb in item.get("text_blocks") or []:
                    if isinstance(sb, dict) and _block_has_snippet(sb):
                        return True
    if t == "expandable":
        for sb in block.get("text_blocks") or []:
            if isinstance(sb, dict) and _block_has_snippet(sb):
                return True
    if t == "comparison":
        return bool(block.get("comparison"))
    return False


def _ai_overview_has_body(ao: dict[str, Any]) -> bool:
    for b in ao.get("text_blocks") or []:
        if isinstance(b, dict) and _block_has_snippet(b):
            return True
    return False


def _needs_overview_followup(ao: dict[str, Any] | None) -> bool:
    if not ao:
        return False
    pt = (ao.get("page_token") or "").strip()
    if not pt:
        return False
    return not _ai_overview_has_body(ao)


def _walk_text_block(block: dict[str, Any], lines: list[str], indent: str) -> None:
    t = block.get("type")
    if t == "paragraph":
        snip = (block.get("snippet") or "").strip()
        if snip:
            lines.append(f"{indent}{snip}")
        return
    if t == "heading":
        snip = (block.get("snippet") or "").strip()
        if snip:
            lines.append(f"{indent}{snip}")
        return
    if t == "list":
        for item in block.get("list") or []:
            if isinstance(item, str):
                s = item.strip()
                if s:
                    lines.append(f"{indent}- {s}")
                continue
            if not isinstance(item, dict):
                continue
            title = (item.get("title") or "").strip()
            snip = (item.get("snippet") or "").strip()
            nested = item.get("text_blocks")
            if title or snip:
                part = ": ".join(x for x in (title, snip) if x)
                lines.append(f"{indent}- {part}")
            if nested:
                for nb in nested:
                    if isinstance(nb, dict):
                        _walk_text_block(nb, lines, indent + "  ")
        return
    if t == "expandable":
        title = (block.get("title") or "").strip()
        if title:
            lines.append(f"{indent}{title}")
        for nb in block.get("text_blocks") or []:
            if isinstance(nb, dict):
                _walk_text_block(nb, lines, indent + "  ")
        return
    if t == "comparison":
        labels = block.get("product_labels") or []
        for row in block.get("comparison") or []:
            if not isinstance(row, dict):
                continue
            feat = row.get("feature")
            vals = row.get("values") or []
            if feat is not None and vals:
                lines.append(f"{indent}{feat}: {' | '.join(str(v) for v in vals)}")
            elif labels and vals:
                lines.append(f"{indent}{' | '.join(str(v) for v in vals)}")
        return
    snip = (block.get("snippet") or "").strip()
    if snip:
        lines.append(f"{indent}{snip}")


def _format_ai_overview(ao: dict[str, Any]) -> str:
    """Full text_blocks walk. Never serializes the top-level ``references`` array."""
    lines: list[str] = []
    for b in ao.get("text_blocks") or []:
        if isinstance(b, dict):
            _walk_text_block(b, lines, "")
    return "\n".join(lines).strip()


def _walk_prose_only_block(block: dict[str, Any], lines: list[str], indent: str) -> None:
    """Paragraph + heading only; skips lists (often source bullets). Recurses expandable."""
    t = block.get("type")
    if t == "paragraph":
        snip = (block.get("snippet") or "").strip()
        if snip:
            lines.append(f"{indent}{snip}")
        return
    if t == "heading":
        snip = (block.get("snippet") or "").strip()
        if snip:
            lines.append(f"{indent}{snip}")
        return
    if t == "expandable":
        for nb in block.get("text_blocks") or []:
            if isinstance(nb, dict):
                _walk_prose_only_block(nb, lines, indent + "  ")
        return


def _format_ai_overview_prose_only(ao: dict[str, Any]) -> str:
    """Overview summary without ``references`` and without list blocks."""
    lines: list[str] = []
    for b in ao.get("text_blocks") or []:
        if isinstance(b, dict):
            _walk_prose_only_block(b, lines, "")
    return "\n".join(lines).strip()


def _rich_snippet_excerpt(item: dict[str, Any], *, cap: int) -> str:
    """Extra text from SerpAPI organic rich_snippet when present (list-style snippets)."""
    rs = item.get("rich_snippet")
    if not isinstance(rs, dict) or cap < 20:
        return ""
    lst = rs.get("list")
    if not isinstance(lst, list):
        return ""
    parts: list[str] = []
    for el in lst[:6]:
        if isinstance(el, str) and el.strip():
            parts.append(el.strip())
        elif isinstance(el, dict):
            title = (el.get("title") or "").strip()
            snip = (el.get("snippet") or "").strip()
            if title and snip:
                parts.append(f"{title}: {snip}")
            elif title or snip:
                parts.append(title or snip)
    if not parts:
        return ""
    out = " | ".join(parts)
    return out if len(out) <= cap else out[: cap - 1] + "..."


def _organic_item_body_for_extract(
    item: dict[str, Any], *, snippet_max: int
) -> str:
    """Snippet + optional date + rich_snippet lines (no title/link); used for structured extract."""
    snip = ((item.get("snippet") or "") or "")[:snippet_max].strip()
    extra = _rich_snippet_excerpt(item, cap=min(800, snippet_max)).strip()
    date = (item.get("date") or "").strip()
    parts: list[str] = []
    if snip:
        parts.append(snip)
    if date:
        parts.append(f"date: {date}")
    if extra:
        parts.append(extra)
    return "\n".join(parts)


def _answer_knowledge_prefix(raw: dict[str, Any]) -> str:
    """Optional answer_box prefix only (no knowledge_graph — too large / noisy for tool context)."""
    lines: list[str] = []
    key = "answer_box"
    if key in raw and raw[key]:
        lines.append(f"{key}: {json.dumps(raw[key], ensure_ascii=False)[:2000]}")
    return "\n".join(lines)


def _merge_structured_hint_lines(blocks: list[str]) -> str:
    """Dedupe DATE:/TIME:/ADDRESS: lines from multiple format_fallback_item bodies (order preserved)."""
    seen: set[str] = set()
    out: list[str] = []
    for block in blocks:
        for line in (block or "").splitlines():
            s = line.strip()
            if (
                s.startswith("DATE:")
                or s.startswith("TIME:")
                or s.startswith("ADDRESS:")
            ):
                if s not in seen:
                    seen.add(s)
                    out.append(s)
    return "\n".join(out)


def _truncate_plain_excerpt(text: str, max_chars: int) -> str:
    """Whitespace-collapsed excerpt capped at max_chars with ASCII ellipsis."""
    t = collapse_whitespace((text or "").strip())
    if not t or max_chars <= 0:
        return ""
    if len(t) <= max_chars:
        return t
    ell = "..."
    room = max_chars - len(ell)
    if room <= 0:
        return ell[:max_chars]
    return t[:room].rstrip() + ell


def _first_organic_serp_fallback(
    raw: dict[str, Any],
    *,
    num: int,
    title_max: int,
    snippet_max: int,
) -> str:
    """Title, link, and snippet body for the first organic hit (when fetch yields no structured hints)."""
    organic = raw.get("organic_results") or []
    cap = min(max(num, 1), 10)
    for item in organic[:cap]:
        if not isinstance(item, dict):
            continue
        title = ((item.get("title") or "").strip())[:title_max]
        link = (item.get("link") or "").strip()
        body = _organic_item_body_for_extract(item, snippet_max=snippet_max).strip()
        if not title and not link and not body:
            continue
        lines = ["=== Top organic result (SERP) ==="]
        if title:
            lines.append(title)
        if link:
            lines.append(link)
        if body:
            lines.append(body)
        return "\n".join(lines)
    return ""


def compact_organic_results(
    raw: dict[str, Any],
    *,
    num: int,
    title_max: int = 240,
    snippet_max: int = 2400,
) -> str:
    """Numbered organic titles, links, and snippets (non-structured fallback path)."""
    lines: list[str] = []
    prefix = _answer_knowledge_prefix(raw)
    if prefix:
        lines.append(prefix)
    organic = raw.get("organic_results") or []
    cap = min(max(num, 1), 10)
    for i, item in enumerate(organic[:cap], 1):
        if not isinstance(item, dict):
            continue
        title = (item.get("title") or "")[:title_max]
        link = item.get("link") or ""
        snip = (item.get("snippet") or "")[:snippet_max]
        extra = _rich_snippet_excerpt(item, cap=min(800, snippet_max))
        date = (item.get("date") or "").strip()
        date_line = f"\n   date: {date}" if date else ""
        extra_line = f"\n   {extra}" if extra else ""
        lines.append(f"{i}. {title}\n   {link}\n   {snip}{date_line}{extra_line}")
    return "\n".join(lines)


def _fetch_organic_disabled() -> bool:
    """Default: fetch top HTTPS organic pages when no overview. Set VL_FETCH_ORGANIC_URLS=0 for snippets only."""
    v = (os.environ.get("VL_FETCH_ORGANIC_URLS") or "").strip().lower()
    return v in ("0", "false", "no", "off")


def _int_env(name: str, default: int, lo: int, hi: int) -> int:
    try:
        x = int((os.environ.get(name) or "").strip() or str(default))
    except ValueError:
        x = default
    return max(lo, min(x, hi))


def _float_env(name: str, default: float, lo: float, hi: float) -> float:
    try:
        x = float((os.environ.get(name) or "").strip() or str(default))
    except ValueError:
        x = default
    return max(lo, min(x, hi))


def _fetch_url_not_allowed(url: str) -> bool:
    """True if URL must not be fetched (non-HTTPS, missing host, private/loopback IP)."""
    u = (url or "").strip()
    if not u.startswith("https://"):
        return True
    try:
        parsed = urlparse(u)
        host = (parsed.hostname or "").strip().lower()
        if not host or host == "localhost":
            return True
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return True
        except ValueError:
            pass
    except Exception:
        return True
    return False


def _organic_https_candidates(
    raw: dict[str, Any], *, max_scan: int, title_max: int
) -> list[tuple[str, str]]:
    """Ordered (https_url, title) from organic results for in-depth fetch (scan beyond top two for retries)."""
    organic = raw.get("organic_results") or []
    out: list[tuple[str, str]] = []
    scan = max(1, min(max_scan, len(organic)))
    for item in organic[:scan]:
        if not isinstance(item, dict):
            continue
        link = (item.get("link") or "").strip()
        if _fetch_url_not_allowed(link):
            continue
        title = ((item.get("title") or "").strip())[:title_max]
        out.append((link, title))
    return out


def _fetch_single_url_excerpt(
    url: str,
    *,
    timeout_s: float,
    max_bytes: int,
    max_chars: int,
) -> str:
    try:
        import httpx
        import trafilatura
    except ImportError as e:
        return f"(install pip extra vl-agent-fetch for trafilatura: {e})"

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
    }
    try:
        with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
            with client.stream("GET", url, headers=headers) as resp:
                resp.raise_for_status()
                ctype = (resp.headers.get("content-type") or "").lower()
                if "text/html" not in ctype and "application/xhtml+xml" not in ctype:
                    return f"(skip: unexpected content-type {ctype!r})"
                chunks: list[bytes] = []
                total = 0
                for block in resp.iter_bytes():
                    if not block:
                        continue
                    chunks.append(block)
                    total += len(block)
                    if total >= max_bytes:
                        break
        raw_bytes = b"".join(chunks)[:max_bytes]
        html = raw_bytes.decode("utf-8", errors="replace")
        text = (trafilatura.extract(html, url=url) or "").strip()
        if not text:
            return "(no extractable main text from HTML)"
        if len(text) > max_chars:
            return text[: max_chars - 1] + "..."
        return text
    except Exception as e:
        msg = str(e).strip() or type(e).__name__
        return f"(fetch failed: {msg})"[:400]


def _organic_fetch_collect_successes(
    raw: dict[str, Any],
    *,
    num: int,
    title_max: int,
    hint_extract: HintExtractParams | None,
) -> tuple[list[tuple[str, str, str]], str]:
    """HTTPS organic URL fetches plus merged structured hints.

    Returns ``(successes, merged_structured_hints)``. When ``hint_extract`` is set,
    each new URL skips DATE/TIME/ADDRESS extraction for kinds already found on a
    prior URL; stops early when DATE, TIME, and ADDRESS are all present, or when
    ``VL_ORGANIC_FETCH_TARGET_SUCCESS`` successes are collected.
    """
    if _fetch_organic_disabled():
        return [], ""
    try:
        import trafilatura  # noqa: F401
    except ImportError:
        return [], ""
    max_scan = max(
        _int_env("VL_ORGANIC_FETCH_MAX_CANDIDATES", 10, 2, 15),
        min(max(num, 1), 10),
    )
    target_ok = _int_env(
        "VL_ORGANIC_FETCH_TARGET_SUCCESS",
        _TARGET_SUCCESSFUL_ORGANIC_FETCHES,
        1,
        5,
    )
    candidates = _organic_https_candidates(
        raw, max_scan=max_scan, title_max=title_max
    )
    if not candidates:
        return [], ""
    max_chars = _int_env("VL_ORGANIC_FETCH_MAX_CHARS_PER_URL", 3500, 200, 8000)
    max_bytes = _int_env("VL_ORGANIC_FETCH_MAX_BYTES", 786432, 50_000, 2_097_152)
    timeout_s = _float_env("VL_ORGANIC_FETCH_TIMEOUT_S", 10.0, 2.0, 60.0)
    successes: list[tuple[str, str, str]] = []
    merged_seen: set[str] = set()
    merged_order: list[str] = []
    merged_text = ""

    for url, title in candidates:
        if len(successes) >= target_ok:
            break
        excerpt = _fetch_single_url_excerpt(
            url,
            timeout_s=timeout_s,
            max_bytes=max_bytes,
            max_chars=max_chars,
        )
        if _organic_fetch_excerpt_failed(excerpt):
            continue
        successes.append((url, title, excerpt))

        if hint_extract is not None:
            omit = hint_label_kinds_present(merged_text)
            piece = format_fallback_item(
                excerpt, hint_extract, omit_labels=omit
            )
            for line in structured_hint_lines(piece):
                if line not in merged_seen:
                    merged_seen.add(line)
                    merged_order.append(line)
            merged_text = "\n".join(merged_order)
            if hint_block_has_date_time_address_complete(merged_text):
                break

    return successes, merged_text


def _organic_fetch_only_body(
    raw: dict[str, Any],
    *,
    num: int,
    title_max: int,
    hint_extract: HintExtractParams | None = None,
) -> str | None:
    """HTTPS page excerpts when fetch is allowed and deps exist (up to target_ok successes).

    With structured hints, merges DATE/TIME/ADDRESS across URLs without re-extracting filled kinds;
    stops early when all three are present, or after VL_ORGANIC_FETCH_TARGET_SUCCESS successes.
    """
    successes, merged_inc = _organic_fetch_collect_successes(
        raw, num=num, title_max=title_max, hint_extract=hint_extract
    )
    if not successes:
        return None
    if hint_extract is not None:
        return merged_inc if merged_inc else None
    lines: list[str] = []
    prefix = _answer_knowledge_prefix(raw)
    if prefix:
        lines.append(prefix)
    lines.append("=== Web results (fetched pages; no AI Overview) ===")
    for i, (url, title, excerpt) in enumerate(successes, 1):
        head = (title or "(no title)").strip() or "(no title)"
        lines.append(f"{i}. {head}\n{url}\n{excerpt}")
    return "\n".join(lines)


def web_search(  # noqa: PLR0913
    query: str,
    *,
    api_key: str | None = None,
    num: int = 5,
    title_max: int = 240,
    snippet_max: int = 2400,
    tool_max_chars: int = 8000,
    gl: str | None = None,
    hl: str | None = None,
    structured_extract: bool = False,
    ai_overview_followup: bool = True,
    hint_extract_window_before: int = 40,
    hint_extract_window_after: int = 40,
    hint_extract_max_per_label: int = 2,
    hint_extract_fallback_chars: int = 350,
    hint_extract_max_hint_chars: int = 0,
) -> str:
    """Run Google via SerpAPI and return compact text for the model tool message.

    The string is capped at ``tool_max_chars``. When an AI Overview exists, organic
    fetches are skipped. Structured mode uses :mod:`vl_tool_agent.tool_hint_extract`
    on fetched HTML excerpts.
    """
    raw = serpapi_google_search_raw(query, api_key=api_key, num=num, gl=gl, hl=hl)
    ao = raw.get("ai_overview")
    if (
        ai_overview_followup
        and isinstance(ao, dict)
        and _needs_overview_followup(ao)
    ):
        try:
            raw_ov = serpapi_ai_overview_raw(ao["page_token"], api_key=api_key)
            ao2 = raw_ov.get("ai_overview")
            if isinstance(ao2, dict) and _ai_overview_has_body(ao2):
                ao = ao2
        except Exception:
            pass

    parts: list[str] = []
    if isinstance(ao, dict) and _ai_overview_has_body(ao):
        body = _format_ai_overview_prose_only(ao)
        if not body:
            body = _format_ai_overview(ao)
        if body:
            parts.append("=== Google AI Overview ===\n" + body)

    if not parts:
        hp: HintExtractParams | None = None
        if structured_extract:
            hp = HintExtractParams(
                window_before=hint_extract_window_before,
                window_after=hint_extract_window_after,
                max_per_label=hint_extract_max_per_label,
                fallback_chars=hint_extract_fallback_chars,
                max_hint_value_chars=hint_extract_max_hint_chars,
            )
            # Structured: DATE:/TIME:/ADDRESS: from fetches when present; else excerpt, else SERP.
            successes, merged_hints = _organic_fetch_collect_successes(
                raw, num=num, title_max=title_max, hint_extract=hp
            )
            fetch_merged: str | None = None
            if successes and merged_hints:
                fetch_merged = merged_hints
            if fetch_merged:
                parts.append(fetch_merged)
            else:
                fb_chars = _int_env("VL_STRUCTURED_FALLBACK_CHARS", 500, 50, 8000)
                fallback = ""
                if successes:
                    fallback = _truncate_plain_excerpt(successes[0][2], fb_chars)
                if fallback:
                    parts.append(f"=== First fetched page (excerpt) ===\n{fallback}")
                else:
                    serp_fb = _first_organic_serp_fallback(
                        raw, num=num, title_max=title_max, snippet_max=snippet_max
                    )
                    if serp_fb:
                        parts.append(serp_fb)
                    else:
                        parts.append(
                            "(No usable text from search results for this query.)"
                        )
        else:
            organic = compact_organic_results(
                raw,
                num=num,
                title_max=title_max,
                snippet_max=snippet_max,
            ).strip()
            if organic:
                fetch_body = _organic_fetch_only_body(
                    raw, num=num, title_max=title_max, hint_extract=None
                )
                if fetch_body is not None:
                    block = fetch_body
                else:
                    hint = ""
                    if not _fetch_organic_disabled():
                        try:
                            import trafilatura  # noqa: F401
                        except ImportError:
                            hint = (
                                "\n\n(install: pip install -e \".[vl-agent-fetch]\" for full-page excerpts "
                                "from organic HTTPS results; up to two fetches unless structured DATE+TIME+ADDRESS "
                                "hints appear after the first)"
                            )
                    block = "=== Web results (no AI Overview for this query) ===\n" + organic + hint
                parts.append(block)
            else:
                parts.append(
                    "(No AI Overview and no organic results; try a different query or check hl=en / gl=us for overview coverage.)"
                )

    text = "\n\n".join(parts)
    if len(text) > tool_max_chars:
        return text[: tool_max_chars - 20] + "\n...[truncated]"
    return text
