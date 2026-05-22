"""US-style address span detection: optional ``usaddress`` validation + street regex."""

from __future__ import annotations

import re

from vl_tool_agent.tool_hint_extract.windows import merge_intervals

# Liberal street line; validated with usaddress when available.
_STREET_LINE = re.compile(
    r"\b\d{1,5}\b"
    r"(?:\s+[NSWE]\.?)?"
    r"\s+[A-Za-z0-9.'\-]+(?:\s+[A-Za-z0-9.'\-]+){0,8}"
    r"\s+"
    r"(?:Street|St\.?|Avenue|Ave\.?|Road|Rd\.?|Drive|Dr\.?|Boulevard|Blvd\.?|"
    r"Lane|Ln\.?|Court|Ct\.?|Place|Pl\.?|Way|Circle|Cir\.?|Trail|Trl\.?)\b"
    r"(?:\s*,?\s*(?:Suite|Ste|Apt|Unit|#)\s*[A-Za-z0-9\-]+)?"
    r"(?:\s*,?\s*[A-Za-z][A-Za-z\s]{2,35})?"  # city fragment
    r"(?:\s*,?\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?)?",  # optional state ZIP
    re.I,
)


def _usaddress_tag(s: str):
    import usaddress  # type: ignore[import-not-found]

    return usaddress.tag(s)


def find_address_spans(text: str) -> list[tuple[int, int]]:
    """Return merged [start, end) spans for street lines validated by usaddress."""
    spans: list[tuple[int, int]] = []
    for m in _STREET_LINE.finditer(text):
        chunk = m.group(0).strip()
        if len(chunk) < 8:
            continue
        try:
            tagged, addr_type = _usaddress_tag(chunk)
        except Exception:
            continue
        if addr_type not in ("Street Address", "Ambiguous", "Intersection"):
            continue
        if "AddressNumber" not in tagged or "StreetName" not in tagged:
            continue
        spans.append((m.start(), m.end()))
    return merge_intervals(spans)


def find_address_spans_optional(text: str) -> list[tuple[int, int]]:
    """If ``usaddress`` is not installed, return []."""
    try:
        import usaddress  # noqa: F401
    except ImportError:
        return []
    return find_address_spans(text)
