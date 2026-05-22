"""Resolve social video URLs for vLLM (TikTok / Instagram / YouTube).

Follows set15server patterns: httpx redirects + Instagram login guard, yt-dlp with
optional ``YTDLP_COOKIES_*`` env vars.

**Why not pass yt-dlp CDN URLs to remote vLLM:** TikTok (and similar) signed URLs often
return **403** when fetched from another IP or User-Agent (e.g. Modal). By default we
**download bytes with yt-dlp on the client** and send ``data:video/*;base64,...``, which
vLLM accepts without server-side HTTP fetch.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx


@dataclass(frozen=True)
class VideoContext:
    """Caption and account from yt-dlp JSON (TikTok / Reels / Shorts / etc.).

    ``transcript`` is filled when the client downloads the video (inline mode) and
    ``faster-whisper`` transcribes the local file. URL mode skips Whisper (no local path).
    """

    caption: str = ""
    account: str = ""
    transcript: str = ""


def _whisper_enabled() -> bool:
    v = (os.environ.get("VL_WHISPER") or "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def format_video_context_for_prompt(ctx: VideoContext) -> str:
    """Human-readable block for the user prompt (truncates long transcripts)."""
    cap = (ctx.caption or "").strip()
    acc = (ctx.account or "").strip()
    tr = (ctx.transcript or "").strip()
    if not cap and not acc and not tr:
        return ""
    try:
        lim = max(500, int(os.environ.get("VL_TRANSCRIPT_MAX_CHARS", "16000")))
    except ValueError:
        lim = 16_000
    if len(tr) > lim:
        tr = tr[: lim - 24].rstrip() + "\n… (truncated)"
    lines: list[str] = []
    if acc:
        lines.append(f"Account: {acc}")
    if cap:
        lines.append(f"Caption: {cap}")
    if tr:
        lines.append(f"Transcript (Whisper):\n{tr}")
    return "\n".join(lines)

_YTDLP_COOKIE_FILE: str | None = None


def _ytdlp_cookie_args() -> list[str]:
    global _YTDLP_COOKIE_FILE
    for key in ("YTDLP_COOKIES_FILE", "YTDLP_COOKIES_PATH"):
        p = (os.environ.get(key) or "").strip()
        if p and Path(p).is_file():
            return ["--cookies", p]
    b64 = (os.environ.get("YTDLP_COOKIES_B64") or "").strip()
    if not b64:
        return []
    if _YTDLP_COOKIE_FILE and Path(_YTDLP_COOKIE_FILE).is_file():
        return ["--cookies", _YTDLP_COOKIE_FILE]
    raw = base64.b64decode("".join(b64.split()), validate=False)
    if not raw.strip():
        raise RuntimeError("YTDLP_COOKIES_B64 decodes to empty")
    tmp = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
    tmp.mkdir(parents=True, exist_ok=True)
    out = tmp / "vl_ytdlp_cookies.txt"
    out.write_bytes(raw)
    try:
        out.chmod(0o600)
    except OSError:
        pass
    _YTDLP_COOKIE_FILE = str(out.resolve())
    return ["--cookies", _YTDLP_COOKIE_FILE]


def _instagram_resolved_is_login(resolved_url: str) -> bool:
    p = urlparse(resolved_url)
    host = (p.netloc or "").lower()
    path = (p.path or "").lower()
    return "instagram.com" in host and "/accounts/login" in path


def resolve_redirect(url: str) -> str:
    with httpx.Client(
        timeout=20.0,
        follow_redirects=True,
        headers={"User-Agent": "Mozilla/5.0 (compatible; vl-tool-agent/1.0)"},
    ) as c:
        r = c.get(url.strip())
        r.raise_for_status()
        return str(r.url)


def page_url_for_ytdlp(original_url: str, resolved_url: str) -> str:
    if _instagram_resolved_is_login(resolved_url):
        return original_url.strip()
    return resolved_url


def _host(url: str) -> str:
    return (urlparse(url).netloc or "").lower()


def _needs_ytdlp(url: str) -> bool:
    h = _host(url)
    if "tiktok.com" in h or h.endswith(".tiktok.com"):
        return True
    if "instagram.com" in h:
        return True
    if "youtube.com" in h or "youtu.be" in h:
        return True
    return False


def _social_video_mode() -> str:
    """``inline`` (default): data URI after yt-dlp download. ``url``: pass CDN URL (often fails on Modal)."""
    m = (os.environ.get("VL_SOCIAL_VIDEO_MODE") or "inline").strip().lower()
    return m if m in ("inline", "url") else "inline"


def _inline_max_bytes() -> int:
    raw = (os.environ.get("VL_INLINE_VIDEO_MAX_BYTES") or "").strip()
    if raw:
        return max(1_000_000, int(raw))
    return 120 * 1024 * 1024


def caption_and_account_from_ytdlp_info(info: dict) -> tuple[str, str]:
    """Match set15server ``social_ingest`` helpers (title/description + uploader)."""
    title = (info.get("title") or "").strip()
    desc = (info.get("description") or "").strip()
    if title and desc and title != desc:
        caption = f"{title}\n{desc}".strip()
    else:
        caption = (title or desc).strip()
    uid = (info.get("uploader_id") or "").strip()
    upl = (info.get("uploader") or "").strip()
    if uid and upl and uid != upl:
        handle = uid if uid.startswith("@") else f"@{uid}"
        account = f"{upl} ({handle})"
    else:
        account = uid or upl
    return caption, account


def _load_first_info_json(directory: Path) -> dict:
    infos = sorted(directory.rglob("*info.json"))
    if not infos:
        return {}
    try:
        return json.loads(infos[0].read_text(encoding="utf-8", errors="replace"))
    except (json.JSONDecodeError, OSError):
        return {}


def _pick_progressive_url(info: dict) -> str | None:
    if info.get("url") and str(info["url"]).startswith("http"):
        return str(info["url"])
    formats = info.get("formats") or []
    best: dict | None = None
    best_h = -1
    for f in formats:
        if not isinstance(f, dict):
            continue
        u = f.get("url")
        if not u or not str(u).startswith("http"):
            continue
        if f.get("vcodec") in (None, "none", "None") or f.get("acodec") in (None, "none", "None"):
            continue
        h = int(f.get("height") or 0)
        if h >= best_h:
            best_h = h
            best = f
    if best and best.get("url"):
        return str(best["url"])
    for f in reversed(formats):
        if not isinstance(f, dict):
            continue
        u = f.get("url")
        if not u or not str(u).startswith("http"):
            continue
        if f.get("vcodec") in (None, "none", "None"):
            continue
        if f.get("acodec") not in (None, "none", "None"):
            continue
        return str(u)
    return None


def ytdlp_dump_json(page_url: str, *, timeout: int = 180) -> dict:
    """``yt-dlp -J --skip-download`` — metadata + format URLs (no merge)."""
    if not shutil.which("yt-dlp"):
        raise RuntimeError(
            "yt-dlp is not on PATH. Install: pip install yt-dlp (included in the vl_agent extra)."
        )
    cmd = [
        "yt-dlp",
        "-J",
        "--no-warnings",
        "--no-playlist",
        "--skip-download",
        *_ytdlp_cookie_args(),
        page_url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip() or f"exit {proc.returncode}"
        raise RuntimeError(f"yt-dlp failed for {page_url!r}:\n{msg}")
    return json.loads(proc.stdout)


def progressive_http_url_from_ytdlp_info(info: dict) -> str:
    url = _pick_progressive_url(info)
    if not url:
        raise RuntimeError("yt-dlp returned no progressive HTTP video URL for this page.")
    return url


def ytdlp_direct_video_url(page_url: str, *, timeout: int = 180) -> str:
    return progressive_http_url_from_ytdlp_info(ytdlp_dump_json(page_url, timeout=timeout))


def _bytes_to_video_data_url(data: bytes) -> str:
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        mime = "video/webm"
    else:
        mime = "video/mp4"
    b64 = base64.standard_b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"


def ytdlp_social_inline_bundle(
    page_url: str, *, timeout: int = 600, transcribe: bool = False
) -> tuple[str, VideoContext]:
    """Download once with yt-dlp; read ``*info.json`` for caption/account; optional Whisper on the file.

    Do **not** use ``-o -`` here: TikTok/YouTube often need ``bestvideo+bestaudio`` + ffmpeg
    merge, which does not reliably stream to stdout. Remote vLLM cannot re-fetch CDN URLs
    (403); inlining bytes avoids server-side HTTP fetches.
    """
    if not shutil.which("yt-dlp"):
        raise RuntimeError(
            "yt-dlp is not on PATH. Install: pip install yt-dlp (included in the vl_agent extra)."
        )
    max_bytes = _inline_max_bytes()
    with tempfile.TemporaryDirectory(prefix="vl_ytdlp_") as td:
        work = Path(td)
        out_tmpl = str(work / "%(id)s.%(ext)s")
        cmd = [
            "yt-dlp",
            *_ytdlp_cookie_args(),
            page_url,
            "-f",
            "bestvideo+bestaudio/best",
            "--merge-output-format",
            "mp4",
            "-o",
            out_tmpl,
            "--no-playlist",
            "--quiet",
            "--no-warnings",
        ]
        proc = subprocess.run(
            cmd,
            cwd=work,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(
                f"yt-dlp download failed for {page_url!r} (exit {proc.returncode}). "
                "Install ffmpeg if merge is required. stderr:\n"
                f"{err[:4000]}"
            )
        mp4s = sorted(work.glob("*.mp4"))
        if not mp4s:
            raise RuntimeError("yt-dlp produced no MP4 in temp dir (merge may need ffmpeg on PATH).")
        vp = mp4s[0]
        sz = vp.stat().st_size
        if sz < 100_000:
            raise RuntimeError("Downloaded video is missing or too small.")
        if sz > max_bytes:
            raise RuntimeError(
                f"Downloaded video ({sz} bytes) exceeds VL_INLINE_VIDEO_MAX_BYTES ({max_bytes}). "
                "Raise the limit or trim the source."
            )
        info = _load_first_info_json(work)
        cap, acc = caption_and_account_from_ytdlp_info(info)
        transcript = ""
        if transcribe:
            from vl_tool_agent.transcription import transcribe_video_file

            transcript = transcribe_video_file(vp)
        data = vp.read_bytes()
    return _bytes_to_video_data_url(data), VideoContext(caption=cap, account=acc, transcript=transcript)


def ytdlp_social_video_as_data_url(page_url: str, *, timeout: int = 600) -> str:
    url, _ = ytdlp_social_inline_bundle(page_url, timeout=timeout, transcribe=False)
    return url


def _vllm_host_is_local(vllm_base_url: str) -> bool:
    """True only when the OpenAI client targets this machine (CDN URL mode is safe)."""
    u = (vllm_base_url or "").strip()
    if not u:
        return False
    h = (urlparse(u).hostname or "").lower()
    if not h:
        return False
    if h.endswith(".modal.run") or h.endswith(".modal.host"):
        return False
    return h in ("localhost", "127.0.0.1", "::1", "0.0.0.0")


def resolve_video_url_for_vllm_with_context(
    video_url: str,
    *,
    vllm_base_url: str | None = None,
    timeout: int = 180,
    transcribe: bool | None = None,
) -> tuple[str, VideoContext]:
    """Like ``resolve_video_url_for_vllm`` but also returns caption/account (yt-dlp) and transcript (inline + Whisper).

    ``transcribe``: ``None`` = honor ``VL_WHISPER``; ``False`` = skip Whisper; ``True`` = always run when inline.
    """
    raw = (video_url or "").strip()
    if not raw.startswith(("http://", "https://")):
        raise ValueError("video URL must start with http:// or https://")
    if not _needs_ytdlp(raw):
        return raw, VideoContext()
    resolved = resolve_redirect(raw)
    page = page_url_for_ytdlp(raw, resolved)
    base = vllm_base_url or os.environ.get("VLLM_BASE_URL") or ""
    use_url_mode = _social_video_mode() == "url" and _vllm_host_is_local(base)
    if use_url_mode:
        info = ytdlp_dump_json(page, timeout=timeout)
        cap, acc = caption_and_account_from_ytdlp_info(info)
        return (
            progressive_http_url_from_ytdlp_info(info),
            VideoContext(caption=cap, account=acc, transcript=""),
        )
    stream_timeout = int(os.environ.get("VL_YTDLP_STREAM_TIMEOUT", str(max(timeout, 600))))
    if transcribe is False:
        do_tr = False
    elif transcribe is True:
        do_tr = True
    else:
        do_tr = _whisper_enabled()
    return ytdlp_social_inline_bundle(page, timeout=stream_timeout, transcribe=do_tr)


def resolve_video_url_for_vllm(
    video_url: str,
    *,
    vllm_base_url: str | None = None,
    timeout: int = 180,
) -> str:
    """Return ``video_url`` unchanged for non-social links.

    For TikTok / Instagram / YouTube pages: default **inline** (data URI via yt-dlp
    download on this machine — same idea as set15server, without relying on the GPU
    server to fetch TikTok CDNs; those often **403** from Modal).

    ``VL_SOCIAL_VIDEO_MODE=url`` passes a direct CDN URL only when **vLLM is local**
    (``localhost`` / ``127.0.0.1``); for remote URLs it is ignored so Modal never gets
    a fragile TikTok link.
    """
    url, _ = resolve_video_url_for_vllm_with_context(
        video_url, vllm_base_url=vllm_base_url, timeout=timeout
    )
    return url
