"""CLI for vl_tool_agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load_local_dotenv() -> None:
    """Load ``vl_tool_agent/.env`` if present (optional ``python-dotenv`` extra)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    env_path = Path(__file__).resolve().parent / ".env"
    if env_path.is_file():
        load_dotenv(env_path, override=False)


from vl_tool_agent.config import load_settings
from vl_tool_agent.loop import run_tool_loop
from vl_tool_agent.messages import build_user_content, media_note_for_prompt
from vl_tool_agent.prompts import format_schema_for_prompt, user_prompt
from vl_tool_agent.schema import ExtractionOutput, default_json_schema
from vl_tool_agent.social_resolve import (
    format_video_context_for_prompt,
    resolve_video_url_for_vllm_with_context,
)


def main(argv: list[str] | None = None) -> int:
    _load_local_dotenv()
    p = argparse.ArgumentParser(description="Extract structured events via vLLM + SerpAPI web_search tool loop.")
    p.add_argument("--image-url", dest="image_url", help="HTTPS URL to an image")
    p.add_argument(
        "--video-url",
        dest="video_url",
        help="HTTPS URL to a video (direct MP4/WebM, or TikTok/Instagram/YouTube page URL)",
    )
    p.add_argument(
        "--no-video-resolve",
        action="store_true",
        help="Do not run yt-dlp; pass --video-url through unchanged (for direct CDN links)",
    )
    p.add_argument(
        "--no-whisper",
        action="store_true",
        help="After yt-dlp download, skip faster-whisper (caption/account from metadata still included)",
    )
    p.add_argument(
        "--schema-file",
        type=Path,
        help="JSON file containing JSON Schema (optional; default is ExtractionOutput schema)",
    )
    p.add_argument("--print-raw", action="store_true", help="Print model raw text before validated JSON")
    args = p.parse_args(argv)

    if not args.image_url and not args.video_url:
        print("Provide --image-url and/or --video-url", file=sys.stderr)
        return 2

    settings = load_settings()
    video_for_model = args.video_url
    post_context = ""
    if video_for_model and not args.no_video_resolve:
        try:
            video_for_model, vctx = resolve_video_url_for_vllm_with_context(
                video_for_model,
                vllm_base_url=settings.vllm_base_url,
                transcribe=False if args.no_whisper else None,
            )
            post_context = format_video_context_for_prompt(vctx)
        except Exception as e:
            print(f"error: could not resolve video URL for vLLM: {e}", file=sys.stderr)
            return 1

    if args.schema_file:
        schema = json.loads(Path(args.schema_file).read_text(encoding="utf-8"))
    else:
        schema = default_json_schema()

    schema_text = format_schema_for_prompt(schema)
    note = media_note_for_prompt(
        image_url=args.image_url,
        video_url=video_for_model,
        post_context=post_context,
    )
    utext = user_prompt(schema_text=schema_text, media_note=note)
    uc = build_user_content(text=utext, image_url=args.image_url, video_url=video_for_model)

    raw, parsed = run_tool_loop(user_content=uc, settings=settings)

    if args.print_raw:
        print(raw, file=sys.stderr)

    if parsed is None:
        print(raw or "(empty response)", file=sys.stderr)
        print("error: could not parse JSON from model output", file=sys.stderr)
        return 1

    try:
        out = ExtractionOutput.model_validate(parsed)
    except Exception as e:
        print(json.dumps(parsed, ensure_ascii=False, indent=2))
        print(f"warning: schema validation failed: {e}", file=sys.stderr)
        return 1

    print(json.dumps(out.model_dump(exclude_none=False), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
