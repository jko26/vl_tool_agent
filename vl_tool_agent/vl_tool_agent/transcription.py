"""Faster-Whisper on a local video file (set15server-style; requires ffmpeg)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def _which(name: str) -> str | None:
    return shutil.which(name)


def video_has_audio_stream(video_path: Path) -> bool:
    ffprobe = _which("ffprobe")
    if not ffprobe:
        return True
    try:
        r = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "csv=p=0",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        return r.returncode == 0 and bool((r.stdout or "").strip())
    except (OSError, subprocess.TimeoutExpired):
        return False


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


def transcribe_video_file(video_path: Path) -> str:
    """Return plain text transcript, or empty string on failure / no audio."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return ""

    vp = Path(video_path)
    if not vp.is_file() or not video_has_audio_stream(vp):
        return ""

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
        except Exception:
            return ""
        if not wav.is_file() or wav.stat().st_size < 64:
            return ""
        try:
            model = WhisperModel(model_name, device=device, compute_type=compute_type)
            segments, _info = model.transcribe(str(wav), beam_size=beam)
        except Exception:
            return ""
        parts: list[str] = []
        for seg in segments:
            t = (seg.text or "").strip()
            if t:
                parts.append(t)
        return "\n".join(parts).strip()
