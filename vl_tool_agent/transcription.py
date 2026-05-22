"""Speech-to-text for social video ingestion.

Called from :func:`vl_tool_agent.social_resolve.ytdlp_social_inline_bundle` after each
inline yt-dlp download (unless ``transcribe=False`` / CLI ``--no-whisper``). Requires **ffmpeg**
on ``PATH`` and the **faster-whisper** package (``pip install faster-whisper`` or ``.[vl-agent]``).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def _which(name: str) -> str | None:
    return shutil.which(name)


def whisper_deps_ok() -> str | None:
    """Return an error message if Whisper cannot run, else ``None``."""
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return (
            "faster-whisper is not installed for this Python "
            f"({sys.executable}). Run: pip install faster-whisper"
        )
    if not _which("ffmpeg"):
        return "ffmpeg not found on PATH (required to extract audio for Whisper)."
    return None


def extract_audio_wav_16k_mono(video_path: Path, out_wav: Path) -> None:
    ffmpeg = _which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH; required for Whisper.")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(video_path),
            "-map",
            "0:a:0?",
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(out_wav),
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr or r.stdout}")


def transcribe_video_file_with_reason(video_path: Path) -> tuple[str, str | None]:
    """Return ``(transcript, failure_reason)``. ``failure_reason`` is ``None`` on success."""
    dep_err = whisper_deps_ok()
    if dep_err:
        return "", dep_err

    from faster_whisper import WhisperModel

    vp = Path(video_path)
    if not vp.is_file():
        return "", f"video file not found: {vp}"

    model_name = (os.environ.get("WHISPER_MODEL") or "small").strip() or "small"
    device = (os.environ.get("WHISPER_DEVICE") or "cpu").strip() or "cpu"
    compute_type = (os.environ.get("WHISPER_COMPUTE_TYPE") or "").strip() or "default"
    if compute_type == "default":
        compute_type = "float16" if device == "cuda" else "int8"
    try:
        beam = max(1, int(os.environ.get("WHISPER_BEAM_SIZE", "5")))
    except ValueError:
        beam = 5

    with tempfile.TemporaryDirectory(prefix="vl_whisper_") as td:
        wav = Path(td) / "speech.wav"
        try:
            extract_audio_wav_16k_mono(vp, wav)
        except Exception as e:
            return "", f"ffmpeg audio extract failed: {e}"
        if not wav.is_file() or wav.stat().st_size < 64:
            return (
                "",
                "extracted audio is empty or too small (yt-dlp may have downloaded video-only; "
                "check ffmpeg merge)",
            )
        try:
            model = WhisperModel(model_name, device=device, compute_type=compute_type)
            segments, _info = model.transcribe(
                str(wav),
                beam_size=beam,
                vad_filter=True,
            )
        except Exception as e:
            return "", f"WhisperModel.transcribe failed: {e}"
        parts: list[str] = []
        for seg in list(segments):
            t = (seg.text or "").strip()
            if t:
                parts.append(t)
        text = "\n".join(parts).strip()
        if not text:
            return "", "Whisper produced no speech segments"
        return text, None


def transcribe_video_file(video_path: Path) -> str:
    """Return plain text transcript, or empty string on failure / no audio."""
    text, _reason = transcribe_video_file_with_reason(video_path)
    return text
