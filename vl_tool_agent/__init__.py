"""Vision-language tool agent for structured attraction extraction.

This package wires a **Qwen3-VL** model served by **vLLM** (OpenAI-compatible ``/v1``) to:

- Multimodal user messages (image/video URLs or inline ``data:`` video from social links)
- A **tool loop** (:func:`vl_tool_agent.loop.run_tool_loop`) with ``web_search`` (SerpAPI) and
  optional deferred video via ``request_visual_context``
- A default **JSON Schema** for attractions (:mod:`vl_tool_agent.schema`)

Typical entry points:

- CLI: ``python -m vl_tool_agent`` (:mod:`vl_tool_agent.cli`)
- Library: lazy exports below (heavy imports deferred until accessed)
- Modal deploy: :mod:`vl_tool_agent.modal_vllm_app`, gateway :mod:`vl_tool_agent.vllm_gateway`

See ``vl_tool_agent/README.md`` for environment variables and vLLM flags.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "VideoContext",
    "format_video_context_for_prompt",
    "resolve_video_url_for_vllm",
    "resolve_video_url_for_vllm_with_context",
    "run_tool_loop",
]


def __getattr__(name: str) -> Any:
    """Lazy-export heavy symbols so ``import vl_tool_agent.vllm_gateway`` works on slim images."""
    if name == "run_tool_loop":
        from vl_tool_agent.loop import run_tool_loop

        return run_tool_loop
    if name == "VideoContext":
        from vl_tool_agent.social_resolve import VideoContext

        return VideoContext
    if name == "format_video_context_for_prompt":
        from vl_tool_agent.social_resolve import format_video_context_for_prompt

        return format_video_context_for_prompt
    if name == "resolve_video_url_for_vllm":
        from vl_tool_agent.social_resolve import resolve_video_url_for_vllm

        return resolve_video_url_for_vllm
    if name == "resolve_video_url_for_vllm_with_context":
        from vl_tool_agent.social_resolve import resolve_video_url_for_vllm_with_context

        return resolve_video_url_for_vllm_with_context
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
