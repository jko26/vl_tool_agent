"""Interval merge and character-window clipping for excerpt extraction."""

from __future__ import annotations


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or touching [start, end) half-open intervals."""
    if not intervals:
        return []
    spans = sorted((int(a), int(b)) for a, b in intervals if a < b)
    out: list[tuple[int, int]] = [spans[0]]
    for a, b in spans[1:]:
        la, lb = out[-1]
        if a <= lb:
            out[-1] = (la, max(lb, b))
        else:
            out.append((a, b))
    return out


def expand_window(
    start: int,
    end: int,
    text_len: int,
    before: int,
    after: int,
) -> tuple[int, int]:
    """Clamp expanded window within [0, text_len)."""
    lo = max(0, start - max(0, before))
    hi = min(text_len, end + max(0, after))
    return lo, hi


def snap_edges_to_newlines(
    text: str,
    lo: int,
    hi: int,
    *,
    max_snap: int = 48,
) -> tuple[int, int]:
    """Optionally shrink slice to avoid starting/ending mid-line."""
    if hi <= lo or not text:
        return lo, hi
    n = len(text)
    lo2, hi2 = lo, hi
    i = lo2 - 1
    steps = 0
    while i >= 0 and steps < max_snap:
        if text[i] == "\n":
            lo2 = i + 1
            break
        i -= 1
        steps += 1
    j = hi2
    steps = 0
    while j < n and steps < max_snap:
        if text[j] == "\n":
            hi2 = j
            break
        j += 1
        steps += 1
    if hi2 <= lo2:
        return lo, hi
    return lo2, hi2


def collapse_whitespace(s: str) -> str:
    """Normalize internal whitespace."""
    return " ".join(s.split())


# end
