"""Multimodal user messages for OpenAI-compatible vLLM (HTTPS URLs only).

vLLM expects OpenAI-style content parts: ``text``, ``image_url``, ``video_url``.
Local ``file://`` paths are not supported; social videos are inlined as ``data:`` URIs
by :mod:`vl_tool_agent.social_resolve` before calling these helpers.
"""

from __future__ import annotations


def build_user_content(
    *,
    text: str,
    image_url: str | None = None,
    video_url: str | None = None,
) -> str | list[dict]:
    """Build user ``content`` for ``chat.completions``.

    Returns plain ``text`` when no media is attached; otherwise a list of parts.
    """
    parts: list[dict] = [{"type": "text", "text": text}]
    if image_url:
        parts.append({"type": "image_url", "image_url": {"url": image_url}})
    if video_url:
        parts.append({"type": "video_url", "video_url": {"url": video_url}})
    if len(parts) == 1:
        return text
    return parts


def _bool_line(key: str, value: bool) -> str:
    return f"{key}: {'true' if value else 'false'}"


def media_note_for_prompt(
    *,
    image_url: str | None = None,
    video_url: str | None = None,
    deferred_video_available: bool = False,
    post_context: str = "",
) -> str:
    """Structured observable media state for the user prompt (policy lives in system prompt)."""
    lines = [
        "MEDIA STATE",
        _bool_line("image_attached", bool(image_url)),
        _bool_line("video_attached", bool(video_url)),
        _bool_line("deferred_video_available", deferred_video_available),
    ]
    extra = (post_context or "").strip()
    if extra:
        lines.extend(["", extra])
    return "\n".join(lines)


def build_text_only_user_content(*, text: str) -> str:
    """Return a text-only user payload when video is deferred."""
    return text


def build_visual_context_user_content(*, video_url: str, text: str | None = None) -> list[dict]:
    """Attach deferred visuals after a model request in the tool loop."""
    lead = (text or "Visual context is now available. Re-evaluate unresolved fields using the video.").strip()
    return [
        {"type": "text", "text": lead},
        {"type": "video_url", "video_url": {"url": video_url}},
    ]
