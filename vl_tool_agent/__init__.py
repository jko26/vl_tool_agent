"""Minimal vLLM OpenAI-client tool loop + SerpAPI (Google AI Overview) web_search for structured event extraction."""

from vl_tool_agent.loop import run_tool_loop
from vl_tool_agent.social_resolve import (
    VideoContext,
    format_video_context_for_prompt,
    resolve_video_url_for_vllm,
    resolve_video_url_for_vllm_with_context,
)

__all__ = [
    "VideoContext",
    "format_video_context_for_prompt",
    "resolve_video_url_for_vllm",
    "resolve_video_url_for_vllm_with_context",
    "run_tool_loop",
]
