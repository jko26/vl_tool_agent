"""Clock-time and calendar-date span detection (regex) for English-heavy web text."""

from __future__ import annotations

import re

from vl_tool_agent.tool_hint_extract.windows import merge_intervals

# Clock / time-of-day (not calendar dates).
_CLOCK_TIME_RES: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b\d{1,2}:\d{2}\s*(?:[ap]\.?m\.?)\s*[–—-]\s*\d{1,2}:\d{2}\s*(?:[ap]\.?m\.?)\b",
        re.I,
    ),
    re.compile(r"\b\d{1,2}:\d{2}\s*(?:[ap]\.?m\.?)\b", re.I),
    re.compile(r"\b\d{1,2}\s*(?:[ap]\.?m\.?)\b", re.I),
)

# Calendar dates (month/day/year styles).
_CALENDAR_DATE_RES: tuple[re.Pattern[str], ...] = (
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


def find_clock_time_spans(text: str) -> list[tuple[int, int]]:
    """Spans matching clock times (e.g. 9:00 am, 3 pm, ranges)."""
    spans: list[tuple[int, int]] = []
    for rx in _CLOCK_TIME_RES:
        for m in rx.finditer(text):
            spans.append((m.start(), m.end()))
    return merge_intervals(spans)


def find_calendar_date_spans(text: str) -> list[tuple[int, int]]:
    """Spans matching calendar dates (named months, ISO, slash dates, weekday+month+day)."""
    spans: list[tuple[int, int]] = []
    for rx in _CALENDAR_DATE_RES:
        for m in rx.finditer(text):
            spans.append((m.start(), m.end()))
    return merge_intervals(spans)


def find_time_date_spans(text: str) -> list[tuple[int, int]]:
    """All temporal spans (clock + calendar), merged (union for overlap)."""
    spans: list[tuple[int, int]] = []
    for rx in _CLOCK_TIME_RES + _CALENDAR_DATE_RES:
        for m in rx.finditer(text):
            spans.append((m.start(), m.end()))
    return merge_intervals(spans)
