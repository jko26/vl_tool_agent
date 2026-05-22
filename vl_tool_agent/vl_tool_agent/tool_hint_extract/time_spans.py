"""Time and date span detection (regex) for English-heavy web text."""

from __future__ import annotations

import re

from vl_tool_agent.tool_hint_extract.windows import merge_intervals

# Order: more specific patterns first where it matters.
_TIME_DATE_RES: tuple[re.Pattern[str], ...] = (
    # 9:00 am – 11:00 am style (single match for range if contiguous)
    re.compile(
        r"\b\d{1,2}:\d{2}\s*(?:[ap]\.?m\.?)\s*[–—-]\s*\d{1,2}:\d{2}\s*(?:[ap]\.?m\.?)\b",
        re.I,
    ),
    re.compile(r"\b\d{1,2}:\d{2}\s*(?:[ap]\.?m\.?)\b", re.I),
    re.compile(r"\b\d{1,2}\s*(?:[ap]\.?m\.?)\b", re.I),
    # April 11, 2026 | Apr 11 2026 | April 11
    re.compile(
        r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?,?(?:\s+\d{2,4})?\b",
        re.I,
    ),
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(
        r"\b(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b,?\s+"
        r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}\b",
        re.I,
    ),
)


def find_time_date_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for rx in _TIME_DATE_RES:
        for m in rx.finditer(text):
            spans.append((m.start(), m.end()))
    return merge_intervals(spans)
