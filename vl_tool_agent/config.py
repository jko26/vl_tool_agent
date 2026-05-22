"""Environment-driven settings for vLLM, SerpAPI, and extraction heuristics.

Load with :func:`load_settings` (reads ``VLLM_*``, ``SERPER_*``, ``VL_*`` vars).
The CLI also loads ``vl_tool_agent/.env`` via python-dotenv when installed.
See ``README.md`` for the full variable table.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _bool_env(key: str, default: bool) -> bool:
    v = (os.environ.get(key) or "").strip().lower()
    if not v:
        return default
    return v not in ("0", "false", "no", "off")


def _int_env_bounds(key: str, default: int, lo: int, hi: int) -> int:
    try:
        x = int((os.environ.get(key) or "").strip() or str(default))
    except ValueError:
        x = default
    return max(lo, min(x, hi))


def _optional_str_env(key: str) -> str | None:
    v = (os.environ.get(key) or "").strip()
    return v or None


@dataclass(frozen=True)
class Settings:
    """Immutable runtime configuration snapshot from environment variables."""

    vllm_base_url: str
    vllm_model: str
    serper_api_key: str | None
    max_tool_rounds: int
    temperature: float
    serper_num_results: int
    serper_title_max_chars: int
    serper_snippet_max_chars: int
    serper_tool_max_chars: int
    serper_gl: str | None
    serper_hl: str | None
    web_search_structured_extract: bool
    hint_extract_window_before: int
    hint_extract_window_after: int
    hint_extract_max_per_label: int
    hint_extract_fallback_chars: int
    hint_extract_max_hint_chars: int
    ai_overview_followup: bool
    defer_video_attachment: bool
    max_visual_requests: int
    web_search_one_per_attraction: bool


def load_settings() -> Settings:
    """Build :class:`Settings` from the current process environment.

    SerpAPI key: ``SERPAPI_API_KEY`` (``SERPER_API_KEY`` accepted as legacy name).
    Video deferral: ``VL_DEFER_VIDEO_ATTACHMENT`` or legacy ``VL_VISUAL_AUTONOMY``.
    """
    # Default 8001 when 8000 is often taken; override with VLLM_BASE_URL.
    base = (os.environ.get("VLLM_BASE_URL") or "http://127.0.0.1:8001/v1").rstrip("/")
    # Qwen3-VL line (HF: Qwen/Qwen3-VL-*-Instruct). Default 8B to match Modal deploy; override VLLM_MODEL for 4B/32B/etc.
    model = os.environ.get("VLLM_MODEL") or "Qwen/Qwen3-VL-8B-Instruct"
    key = os.environ.get("SERPAPI_API_KEY") or os.environ.get("SERPER_API_KEY") or None
    rounds = int(os.environ.get("MAX_TOOL_ROUNDS", "80"))
    temp = float(os.environ.get("VLLM_TEMPERATURE", "0"))
    serper_n = int(os.environ.get("SERPER_NUM_RESULTS", "3"))
    title_m = int(os.environ.get("SERPER_TITLE_MAX_CHARS", "240"))
    snippet_m = int(os.environ.get("SERPER_SNIPPET_MAX_CHARS", "1600"))
    tool_mc = int(os.environ.get("SERPER_TOOL_MAX_CHARS", "6500"))
    structured = _bool_env("VL_WEB_SEARCH_STRUCTURED_EXTRACT", False)
    win_b = _int_env_bounds("VL_EXTRACT_WINDOW_BEFORE", 40, 0, 2000)
    win_a = _int_env_bounds("VL_EXTRACT_WINDOW_AFTER", 40, 0, 2000)
    max_lab = _int_env_bounds("VL_EXTRACT_MAX_PER_LABEL", 2, 1, 20)
    fb_chars = _int_env_bounds("VL_EXTRACT_FALLBACK_CHARS", 350, 0, 8000)
    max_hint = _int_env_bounds("VL_EXTRACT_MAX_HINT_CHARS", 240, 0, 2000)
    ai_overview_followup = _bool_env("VL_AI_OVERVIEW_FOLLOWUP", True)
    if (os.environ.get("VL_DEFER_VIDEO_ATTACHMENT") or "").strip():
        defer_video_attachment = _bool_env("VL_DEFER_VIDEO_ATTACHMENT", True)
    else:
        defer_video_attachment = _bool_env("VL_VISUAL_AUTONOMY", True)
    max_visual_requests = _int_env_bounds("VL_MAX_VISUAL_REQUESTS", 1, 1, 5)
    one_search_per_attraction = _bool_env("VL_WEB_SEARCH_ONE_PER_ATTRACTION", True)
    return Settings(
        vllm_base_url=base,
        vllm_model=model,
        serper_api_key=key,
        max_tool_rounds=max(1, rounds),
        temperature=temp,
        serper_num_results=max(1, min(serper_n, 10)),
        serper_title_max_chars=max(20, min(title_m, 2000)),
        serper_snippet_max_chars=max(50, min(snippet_m, 8000)),
        serper_tool_max_chars=max(500, min(tool_mc, 50000)),
        # SerpAPI Google: default US + English for AI Overview / organic coverage.
        serper_gl=_optional_str_env("SERPER_GL") or "us",
        serper_hl=_optional_str_env("SERPER_HL") or "en",
        web_search_structured_extract=structured,
        hint_extract_window_before=win_b,
        hint_extract_window_after=win_a,
        hint_extract_max_per_label=max_lab,
        hint_extract_fallback_chars=fb_chars,
        hint_extract_max_hint_chars=max_hint,
        ai_overview_followup=ai_overview_followup,
        defer_video_attachment=defer_video_attachment,
        max_visual_requests=max_visual_requests,
        web_search_one_per_attraction=one_search_per_attraction,
    )
