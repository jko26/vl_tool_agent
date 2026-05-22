"""Multimodal user messages for OpenAI-compatible vLLM (HTTPS URLs only)."""

from __future__ import annotations


def build_user_content(
    *,
    text: str,
    image_url: str | None = None,
    video_url: str | None = None,
) -> str | list[dict]:
    parts: list[dict] = [{"type": "text", "text": text}]
    if image_url:
        parts.append({"type": "image_url", "image_url": {"url": image_url}})
    if video_url:
        parts.append({"type": "video_url", "video_url": {"url": video_url}})
    if len(parts) == 1:
        return text
    return parts


def media_note_for_prompt(
    *,
    image_url: str | None = None,
    video_url: str | None = None,
    post_context: str = "",
) -> str:
    bits = []
    if image_url:
        bits.append(f"image url: {image_url}")
    if video_url:
        if video_url.startswith("data:"):
            n = len(video_url)
            bits.append(f"video: inline data URL (~{n // 1_000_000}M chars)")
        else:
            bits.append(f"video url: {video_url}")
    base = "; ".join(bits) if bits else "none"
    extra = (post_context or "").strip()
    if extra:
        return f"{base}\n\nPost / video context:\n{extra}"
    return base
