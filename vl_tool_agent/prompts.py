"""Prompt helpers for attraction extraction."""

from __future__ import annotations

import json


def system_prompt() -> str:
    return (
        "Extract attractions into the provided JSON Schema. "
        "Final assistant response must be exactly one JSON object "
        "(no prose, markdown, XML, code fences, or tool text). "

        "Attraction types: "
        "event = time-bounded happening; "
        "food = dining-focused venue; "
        "place = non-dining venue or point of interest "
        "(museum, park, shop, landmark). "

        # "Duplicate-row policy: "
        # "If an event occurs at a venue people would independently visit, create: "
        # "(1) an event row and "
        # "(2) a second row for the venue as food or place. "
        # "Leave event.* null on the venue duplicate unless venue hours are explicitly stated. "
        # "Do not duplicate generic venues such as arenas, stadiums, convention halls, "
        # "or anonymous meeting spaces unless the post treats the venue itself as the destination. "

        "Grounding policy: "
        "Treat Media (caption, transcript, and account metadata) as ground-truth primary evidence. "
        "Do not guess missing facts. "
        "Use null when information is unknown or uncertain. "

        "Tool routing policy (follow in order): "

        "1. Use web_search directly if the attraction_key is a SPECIFIC IDENTIFIER. "
        "Specific identifiers are proper nouns that name the attraction: "
        "  ✓ 'Joe's Pizza' / 'The Metropolitan Museum' / 'Coachella Festival' "
        "  ✓ 'Shakespeare in the Park at Central Park' "
        "  ✓ 'Taylor Swift concert at Madison Square Garden' "
        "  ✗ 'pizza place downtown' / 'museum' / 'music festival' / 'bowling in Baltimore' (generic activity words) "
        "  ✗ 'things to do' / 'restaurants' / 'events this weekend' "
        "Skip request_visual_context entirely if SPECIFIC IDENTIFIERs are present. "

        "2. Call request_visual_context when: "
        "   • Media (caption, transcript, and account metadata) all have zero SPECIFIC IDENTIFIERs AND "
        "   • Deferred video is available AND "
        "   • Video is NOT already attached in the media note. "
        "Call request_visual_context as a last resort when no other clear candidates for attractions exist. "
        "Do not call request_visual_context for additional information about named attractions; use web_search instead. "

        "3. If video is already attached in the media note, inspect it directly instead of "
        "calling request_visual_context. "

        "4. If no stronger evidence source exists, web_search using the best available query. "

        "web_search rules: "
        "Each attraction row may perform at most one web_search. "
        "Every web_search must include attraction_key. "
        "Use one composite query containing still-missing information "
        "(dates, locations, times). "
        "Do not perform follow-up searches for the same attraction_key. "
        "Different attraction rows may each perform one web_search in the same turn. "

        "Event field rules: "
        "Fill event.start_date, event.end_date, event.start_time, and event.end_time "
        "only from explicit evidence in media or search results. "
        "Never infer end_time from start_time. "
        "event.recurrence_pattern: use if media states or implies recurrence "
        "(e.g., '(every) Tuesday', 'weekly', 'monthly'); otherwise null. "
        "'Saturday' alone: use context—may be weekly recurrence or one-time event. "
        "'this Saturday' or 'next Saturday' indicates one-time event (null recurrence). "

        "For food and place rows, keep event.start_time and event.end_time null. "

        "After all allowed tool calls are complete, output exactly one JSON object."
    )


def user_prompt(*, schema_text: str, media_note: str) -> str:
    """First user turn: embedded JSON Schema and observable media state."""
    return (
        f"Schema (JSON Schema):\n{schema_text}\n\n"
        f"Media:\n{media_note}\n\n"
        "Task: build attraction rows from the media and return one JSON object "
        "matching the schema."
    )


def finalize_json_user_message() -> str:
    """Nudge after tool rounds: emit final JSON only (tools disabled on that completion)."""
    return (
        "Tools are disabled for this message. "
        "Using the prior conversation, attached visual media, and web_search results, "
        "output exactly one JSON object matching the schema from the first user message. "
        "Respect the one-web_search-per-attraction_key rule. "
        "Do not invent missing information. "
        "No prose, markdown, XML, explanations, or code fences — only the raw JSON object."
    )


def format_schema_for_prompt(schema: dict) -> str:
    """Pretty-print a JSON Schema dict for inclusion in the user message."""
    return json.dumps(schema, ensure_ascii=False, indent=2)