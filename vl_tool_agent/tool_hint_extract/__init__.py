"""Compact date/time/address excerpts for ``web_search`` when AI Overview is absent.

Used when ``VL_WEB_SEARCH_STRUCTURED_EXTRACT=1``: regex + optional **usaddress**
validation on trafilatura-fetched page text. See :func:`format_fallback_item`.
"""

from vl_tool_agent.tool_hint_extract.format_block import (
    HintExtractParams,
    format_fallback_item,
    format_fallback_item_indented,
    hint_block_has_date_time_address_complete,
    hint_block_has_date_time_and_address,
    hint_block_has_time_and_address,
    hint_label_kinds_present,
    structured_hint_lines,
)

__all__ = [
    "HintExtractParams",
    "format_fallback_item",
    "format_fallback_item_indented",
    "hint_block_has_date_time_address_complete",
    "hint_block_has_date_time_and_address",
    "hint_block_has_time_and_address",
    "hint_label_kinds_present",
    "structured_hint_lines",
]
