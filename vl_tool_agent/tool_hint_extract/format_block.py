"""Format date/time/address excerpts or a plain fallback slice for organic fallback bodies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import AbstractSet

from vl_tool_agent.tool_hint_extract.address_spans import find_address_spans_optional
from vl_tool_agent.tool_hint_extract.time_spans import (
    find_calendar_date_spans,
    find_clock_time_spans,
)
from vl_tool_agent.tool_hint_extract.windows import (
    collapse_whitespace,
    expand_window,
    snap_edges_to_newlines,
)


@dataclass(frozen=True)
class HintExtractParams:
    """Tuning for :func:`format_fallback_item` (mirrors ``VL_EXTRACT_*`` env vars)."""

    window_before: int = 40  # chars of context before each regex match
    window_after: int = 40  # chars after each match; 0 = match only
    max_per_label: int = 2  # max DATE:/TIME:/ADDRESS: lines per excerpt per kind
    fallback_chars: int = 350  # plain-text slice when no regex hits
    max_hint_value_chars: int = 0  # cap per hint value; 0 = no cap


def _excerpt_for_span(text: str, start: int, end: int, p: HintExtractParams) -> str:
    n = len(text)
    if p.window_before == 0 and p.window_after == 0:
        # Matched span only (no surrounding context). Do not snap to full lines—that
        # pulled entire SERP lines ("View all event details…") into hint lines.
        lo, hi = max(0, start), min(n, end)
        chunk = text[lo:hi].strip()
    else:
        lo, hi = expand_window(start, end, n, p.window_before, p.window_after)
        lo, hi = snap_edges_to_newlines(text, lo, hi)
        chunk = text[lo:hi].strip()
    if not chunk:
        return ""
    out = collapse_whitespace(chunk)
    cap = p.max_hint_value_chars
    if cap > 0 and len(out) > cap:
        ell = "..."
        return out[: cap - len(ell)].rstrip() + ell
    return out


def hint_label_kinds_present(block: str) -> frozenset[str]:
    """Which of DATE, TIME, ADDRESS appear as structured hint lines."""
    kinds: set[str] = set()
    for line in (block or "").splitlines():
        s = line.strip()
        if s.startswith("DATE:"):
            kinds.add("DATE")
        elif s.startswith("TIME:"):
            kinds.add("TIME")
        elif s.startswith("ADDRESS:"):
            kinds.add("ADDRESS")
    return frozenset(kinds)


def hint_block_has_date_time_address_complete(block: str) -> bool:
    """True when hints include at least one DATE:, TIME:, and ADDRESS: line."""
    k = hint_label_kinds_present(block)
    return "DATE" in k and "TIME" in k and "ADDRESS" in k


def hint_block_has_date_time_and_address(block: str) -> bool:
    """True when hints include ADDRESS and at least one of DATE: or TIME: (clock)."""
    has_date = has_clock = has_addr = False
    for line in (block or "").splitlines():
        s = line.strip()
        if s.startswith("DATE:"):
            has_date = True
        elif s.startswith("TIME:"):
            has_clock = True
        elif s.startswith("ADDRESS:"):
            has_addr = True
    return has_addr and (has_date or has_clock)


def hint_block_has_time_and_address(block: str) -> bool:
    """Backward-compatible alias for :func:`hint_block_has_date_time_and_address`."""
    return hint_block_has_date_time_and_address(block)


def structured_hint_lines(block: str) -> list[str]:
    """Lines starting with DATE:/TIME:/ADDRESS: (stripped), deduped in order."""
    seen: set[str] = set()
    out: list[str] = []
    for line in (block or "").splitlines():
        s = line.strip()
        if (
            s.startswith("DATE:")
            or s.startswith("TIME:")
            or s.startswith("ADDRESS:")
        ) and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def format_fallback_item(
    text: str,
    params: HintExtractParams | None = None,
    *,
    omit_labels: AbstractSet[str] | None = None,
) -> str:
    """Structured DATE:/TIME:/ADDRESS: lines when spans match; else plain-text fallback.

    ``omit_labels``: subset of ``{\"DATE\", \"TIME\", \"ADDRESS\"}`` — skip regex extraction
    for kinds already filled from another excerpt (incremental multi-URL merge).
    """
    p = params or HintExtractParams()
    skip = frozenset(x.upper() for x in (omit_labels or ()))
    raw = text or ""
    lines: list[str] = []

    if "DATE" not in skip:
        date_spans = find_calendar_date_spans(raw)
        for start, end in date_spans[: p.max_per_label]:
            ex = _excerpt_for_span(raw, start, end, p)
            if ex:
                lines.append(f"DATE: {ex}")

    if "TIME" not in skip:
        clock_spans = find_clock_time_spans(raw)
        for start, end in clock_spans[: p.max_per_label]:
            ex = _excerpt_for_span(raw, start, end, p)
            if ex:
                lines.append(f"TIME: {ex}")

    if "ADDRESS" not in skip:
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
