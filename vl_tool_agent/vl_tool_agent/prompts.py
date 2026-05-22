"""Minimal prompts."""

from __future__ import annotations

import json


def system_prompt() -> str:
    return (
        "Extract attractions into the user JSON Schema. Final assistant message = one JSON object only (no prose, fences, "
        "<tool_call>, or XML). Post/video context is ground truth for what the post claims. "
        "Types (each row): food | event | place. "
        "event = time-bounded happening; food = dining-first POI; place = non-dining POI (museum, park, shop, landmark). "
        "Duplicate rows: if type event is at a venue people would visit on its own, add a second row as food or place "
        "(cafe to food, museum to place). Leave event.* null on that duplicate unless the post gives venue hours. "
        "Skip duplicates for arenas, stadiums, anonymous convention halls, generic meeting/library rooms unless the post "
        "treats the site as a destination. Standalone: food vs place as above. "
        "web_search: for type event, every query must target when the occurrence is (dates, times). "
        "Good patterns: event or tour title + city or venue + year + schedule OR showtimes OR door time OR first/last performance. "
        "Bad patterns for events (do not use while times are unset): queries ending in or centered on address, menu, hours, parking, phone. "
        "At least one web_search per event row before final JSON; use extra searches only to refine start/end date or time. "
        "For type food and type place, one web_search per row if needed to confirm the POI name or city; do not run menu or "
        "address-only searches unless the caption is explicitly about that. "
        "After searches, output JSON only. Do not emit final JSON before running the required per-row searches. "
        "For event rows, fill event.start_date/end_date/start_time/end_time from media + search; use null if not stated (no guessing). "
        "Food/place rows usually keep event.start_time/end_time null unless hours are explicit. "
        "event.recurrence_pattern only for recurring series; null for one-offs."
    )


def user_prompt(*, schema_text: str, media_note: str) -> str:
    return (
        f"Schema (JSON Schema):\n{schema_text}\n\n"
        f"Media: {media_note}\n\n"
        "Task: build attractions from the media; for each event row use web_search to pin down dates and times (not address/menu). "
        "Then respond with one JSON object only: no tools, no explanation, no XML, no code fences."
    )


def finalize_json_user_message() -> str:
    return (
        "Tools are disabled for this message. Using the conversation and any web_search results above, "
        "output exactly one JSON object matching the schema from the first user message. "
        "No tools, no XML, no markdown code fences, no explanation - only the raw JSON object."
    )


def format_schema_for_prompt(schema: dict) -> str:
    return json.dumps(schema, ensure_ascii=False, indent=2)
