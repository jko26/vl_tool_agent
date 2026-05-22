"""Command-line entry for attraction extraction.

Resolves optional social video URLs (yt-dlp), builds prompts, runs
:func:`vl_tool_agent.loop.run_tool_loop`, validates against
:class:`vl_tool_agent.schema.ExtractionOutput`, and prints JSON to stdout.

Run: ``python -m vl_tool_agent --image-url …`` or ``--video-url …``.
"""

from __future__ import annotations  # noqa: I001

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
from vl_tool_agent.loop import debug_media_note_logged, run_tool_loop, truncate_raw_completions_log
from vl_tool_agent.messages import build_text_only_user_content, build_user_content, media_note_for_prompt
from vl_tool_agent.prompts import format_schema_for_prompt, user_prompt
from vl_tool_agent.schema import ExtractionOutput, default_json_schema
from vl_tool_agent.social_resolve import (
    format_video_context_for_prompt,
    resolve_video_url_for_vllm_with_context,
)
from vl_tool_agent.transcription import whisper_deps_ok


def main(argv: list[str] | None = None) -> int:
    """Parse args, run the tool loop, print validated JSON (exit 0) or errors (1/2)."""
    _load_local_dotenv()
    truncate_raw_completions_log()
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
    p.add_argument(
        "--defer-video-attachment",
        dest="defer_video_attachment",
        action="store_true",
        help="Resolve video metadata but defer attaching frames until request_visual_context",
    )
    p.add_argument(
        "--no-defer-video-attachment",
        dest="defer_video_attachment",
        action="store_false",
        help="Attach resolved video in the initial user message",
    )
    p.add_argument("--visual-autonomy", dest="defer_video_attachment", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--no-visual-autonomy", dest="defer_video_attachment", action="store_false", help=argparse.SUPPRESS)
    p.set_defaults(defer_video_attachment=None)
    p.add_argument("--print-raw", action="store_true", help="Print model raw text before validated JSON")
    args = p.parse_args(argv)

    if not args.image_url and not args.video_url:
        print("Provide --image-url and/or --video-url", file=sys.stderr)
        return 2

    if args.video_url and not args.no_video_resolve and not args.no_whisper:
        whisper_err = whisper_deps_ok()
        if whisper_err:
            print(f"error: {whisper_err}", file=sys.stderr)
            print(
                "  If you use a venv, run: .venv_vl/bin/python -m vl_tool_agent.cli …",
                file=sys.stderr,
            )
            return 1

    settings = load_settings()
    defer_video_attachment = (
        settings.defer_video_attachment
        if args.defer_video_attachment is None
        else bool(args.defer_video_attachment)
    )
    video_for_model = args.video_url
    post_context = ""
    if video_for_model and not args.no_video_resolve:
        try:
            video_for_model, vctx = resolve_video_url_for_vllm_with_context(
                video_for_model,
                vllm_base_url=settings.vllm_base_url,
                transcribe=not args.no_whisper,
            )
            post_context = format_video_context_for_prompt(vctx)
        except Exception as e:
            print(f"error: could not resolve video URL for vLLM: {e}", file=sys.stderr)
            return 1

    if args.schema_file:
        schema = json.loads(Path(args.schema_file).read_text(encoding="utf-8"))
    else:
        schema = default_json_schema()

    # Deferred: metadata in prompt now; video bytes attached after request_visual_context.
    deferred_video_url = video_for_model if (defer_video_attachment and video_for_model) else None
    initial_video_url = None if deferred_video_url else video_for_model

    schema_text = format_schema_for_prompt(schema)
    note = media_note_for_prompt(
        image_url=args.image_url,
        video_url=initial_video_url,
        deferred_video_available=bool(deferred_video_url),
        post_context=post_context,
    )
    debug_media_note_logged(note)
    utext = user_prompt(
        schema_text=schema_text,
        media_note=note,
    )
    if deferred_video_url:
        uc = build_user_content(text=utext, image_url=args.image_url, video_url=None)
        uc = build_text_only_user_content(text=utext) if uc == utext else uc
    else:
        uc = build_user_content(text=utext, image_url=args.image_url, video_url=initial_video_url)

    raw, parsed = run_tool_loop(user_content=uc, deferred_video_url=deferred_video_url, settings=settings)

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
