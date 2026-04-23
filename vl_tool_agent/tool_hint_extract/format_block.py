"""Format time/address excerpts or a plain fallback slice for organic fallback bodies."""

from __future__ import annotations

from dataclasses import dataclass

from vl_tool_agent.tool_hint_extract.address_spans import find_address_spans_optional
from vl_tool_agent.tool_hint_extract.time_spans import find_time_date_spans
from vl_tool_agent.tool_hint_extract.windows import (
    collapse_whitespace,
    expand_window,
    snap_edges_to_newlines,
)


@dataclass(frozen=True)
class HintExtractParams:
    window_before: int = 60
    window_after: int = 100
    max_per_label: int = 4
    fallback_chars: int = 350


def _excerpt_for_span(text: str, start: int, end: int, p: HintExtractParams) -> str:
    lo, hi = expand_window(start, end, len(text), p.window_before, p.window_after)
    lo, hi = snap_edges_to_newlines(text, lo, hi)
    chunk = text[lo:hi].strip()
    if not chunk:
        return ""
    return collapse_whitespace(chunk)


def format_fallback_item(text: str, params: HintExtractParams | None = None) -> str:
    """Structured TIME:/ADDRESS: lines when spans match; else a short plain-text fallback."""
    p = params or HintExtractParams()
    raw = text or ""
    lines: list[str] = []

    time_spans = find_time_date_spans(raw)
    for start, end in time_spans[: p.max_per_label]:
        ex = _excerpt_for_span(raw, start, end, p)
        if ex:
            lines.append(f"TIME: {ex}")

    addr_spans = find_address_spans_optional(raw)
    for start, end in addr_spans[: p.max_per_label]:
        ex = _excerpt_for_span(raw, start, end, p)
        if ex:
            lines.append(f"ADDRESS: {ex}")

    if lines:
        seen: set[str] = set()
        uniq: list[str] = []
        for ln in lines:
            if ln not in seen:
                seen.add(ln)
                uniq.append(ln)
        return "\n".join(uniq)

    t = collapse_whitespace(raw.strip())
    if not t:
        return ""
    cap = p.fallback_chars
    if cap <= 0:
        return ""
    if len(t) <= cap:
        return t
    ell = "..."
    room = cap - len(ell)
    if room <= 0:
        return ell[:cap]
    return t[:room].rstrip() + ell


def format_fallback_item_indented(
    text: str,
    params: HintExtractParams | None = None,
    *,
    indent: str = "   ",
) -> str:
    """``format_fallback_item`` with each line prefixed (for under title/link in organic blocks)."""
    block = format_fallback_item(text, params)
    if not block:
        return ""
    out_lines: list[str] = []
    for line in block.split("\n"):
        if line.strip():
            out_lines.append(indent + line)
        else:
            out_lines.append(indent.rstrip("\t "))
    return "\n".join(out_lines)
