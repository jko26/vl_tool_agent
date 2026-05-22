"""Resolve social video URLs for vLLM (TikTok / Instagram / YouTube).

Follows set15server patterns: httpx redirects + Instagram login guard, yt-dlp via the
Python API (``yt_dlp.YoutubeDL``), optional ``YTDLP_COOKIES_*`` env vars — aligned with
``set15server/server/integrations/social_fetch/fetch_ytdlp.py``.

**Why not pass yt-dlp CDN URLs to remote vLLM:** TikTok (and similar) signed URLs often
return **403** when fetched from another IP or User-Agent (e.g. Modal). By default we
**download bytes with yt-dlp on the client** and send ``data:video/*;base64,...``, which
vLLM accepts without server-side HTTP fetch.
"""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

try:
    import yt_dlp
except ImportError:  # pragma: no cover - optional until pip install yt-dlp
    yt_dlp = None  # type: ignore[misc, assignment]


def _local_date_iso_for_context() -> str:
    """Calendar date in the local timezone when social metadata was gathered."""
    return datetime.now().astimezone().date().isoformat()


@dataclass(frozen=True)
class VideoContext:
    """Caption and account from yt-dlp JSON (TikTok / Reels / Shorts / etc.).

    ``transcript`` is filled when the client uses inline download and ``faster-whisper``
    runs on the local file (default on every inline resolve). URL mode skips Whisper (no local path).

    ``as_of_date`` is set when resolving TikTok / Instagram / YouTube page URLs so the
    model can ground relative times and tool calls (e.g. search date ranges) to "today".

    ``upload_date`` / ``upload_weekday`` come from yt-dlp metadata when available and
    can be used to ground relative phrasing in the caption/transcript (e.g. "next Friday").
    """

    caption: str = ""
    account: str = ""
    transcript: str = ""
    as_of_date: str = ""
    upload_date: str = ""
    upload_weekday: str = ""


def format_video_context_for_prompt(ctx: VideoContext) -> str:
    """Human-readable block for the user prompt (truncates long transcripts)."""
    cap = (ctx.caption or "").strip()
    acc = (ctx.account or "").strip()
    tr = (ctx.transcript or "").strip()
    ad = (ctx.as_of_date or "").strip()
    ud = (ctx.upload_date or "").strip()
    uw = (ctx.upload_weekday or "").strip()
    if not cap and not acc and not tr and not ad and not ud and not uw:
        return ""
    try:
        lim = max(500, int(os.environ.get("VL_TRANSCRIPT_MAX_CHARS", "16000")))
    except ValueError:
        lim = 16_000
    if len(tr) > lim:
        tr = tr[: lim - 24].rstrip() + "\n… (truncated)"
    lines: list[str] = []
    if ad:
        lines.append(f"as_of_date: {ad}")
    if ud and uw:
        lines.append(f"upload_date: {ud} ({uw})")
    elif ud:
        lines.append(f"upload_date: {ud}")
    if acc:
        lines.append(f"account:\n{acc}")
    if cap:
        lines.append(f"caption:\n{cap}")
    if tr:
        lines.append(f"transcript:\n{tr}")
    return "\n".join(lines)


_YTDLP_COOKIE_FILE: str | None = None


def _ytdlp_cookiefile_path() -> str | None:
    """Resolve cookie file path for ``YoutubeDL`` ``cookiefile`` (same env semantics as former CLI ``--cookies``)."""
    global _YTDLP_COOKIE_FILE
    for key in ("YTDLP_COOKIES_FILE", "YTDLP_COOKIES_PATH"):
        p = (os.environ.get(key) or "").strip()
        if p and Path(p).is_file():
            return str(Path(p).resolve())
    b64 = (os.environ.get("YTDLP_COOKIES_B64") or "").strip()
    if not b64:
        return None
    if _YTDLP_COOKIE_FILE and Path(_YTDLP_COOKIE_FILE).is_file():
        return _YTDLP_COOKIE_FILE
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
    return _YTDLP_COOKIE_FILE


def _require_ytdlp() -> Any:
    if yt_dlp is None:
        raise RuntimeError(
            "yt-dlp Python package required. Install: pip install yt-dlp (included in the vl_agent extra)."
        )
    return yt_dlp


def _single_video_info(info: Any) -> dict:
    """unwrap playlist wrapper from ``extract_info`` (matches fetch_ytdlp)."""
    if not isinstance(info, dict):
        return {}
    if info.get("_type") == "playlist" and info.get("entries"):
        entries = info.get("entries") or []
        for ent in entries:
            if isinstance(ent, dict):
                return ent
        return {}
    return info


def _ytdlp_merge_opts_common(*, timeout: float | None) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 3,
    }
    if timeout is not None and timeout > 0:
        opts["socket_timeout"] = timeout
    ck = _ytdlp_cookiefile_path()
    if ck:
        opts["cookiefile"] = ck
    return opts


def _instagram_resolved_is_login(resolved_url: str) -> bool:
    p = urlparse(resolved_url)
    host = (p.netloc or "").lower()
    path = (p.path or "").lower()
    return "instagram.com" in host and "/accounts/login" in path


def resolve_redirect(url: str) -> str:
    """Follow HTTP redirects (short links, share URLs) to the final page URL."""
    with httpx.Client(
        timeout=20.0,
        follow_redirects=True,
        headers={"User-Agent": "Mozilla/5.0 (compatible; vl-tool-agent/1.0)"},
    ) as c:
        r = c.get(url.strip())
        r.raise_for_status()
        return str(r.url)


def page_url_for_ytdlp(original_url: str, resolved_url: str) -> str:
    """Pick the URL passed to yt-dlp (original when Instagram redirects to login)."""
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


def upload_date_and_weekday_from_ytdlp_info(info: dict) -> tuple[str, str]:
    """Best-effort normalized upload date and weekday from yt-dlp metadata."""
    raw_upload = str(info.get("upload_date") or "").strip()
    if raw_upload:
        try:
            d = datetime.strptime(raw_upload, "%Y%m%d").date()
            return d.isoformat(), d.strftime("%A")
        except ValueError:
            # Keep raw value visible if format is non-standard.
            return raw_upload, ""
    ts = info.get("timestamp")
    if ts is not None:
        try:
            d = datetime.utcfromtimestamp(int(ts)).date()
            return d.isoformat(), d.strftime("%A")
        except (ValueError, TypeError, OSError, OverflowError):
            return "", ""
    return "", ""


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
    """Metadata + format URLs via ``YoutubeDL.extract_info(..., download=False)`` (former ``yt-dlp -J --skip-download``)."""
    ydl_mod = _require_ytdlp()
    opts = _ytdlp_merge_opts_common(timeout=float(timeout))
    opts["skip_download"] = True
    try:
        with ydl_mod.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(page_url, download=False)
    except ydl_mod.utils.DownloadError as e:
        raise RuntimeError(f"yt-dlp failed for {page_url!r}:\n{e}") from e
    if info is None:
        raise RuntimeError(f"yt-dlp returned no info for {page_url!r}")
    out = _single_video_info(info)
    return out if isinstance(out, dict) else {}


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


# TikTok often exposes a video-only MP4; never use bare ``best[ext=mp4]`` (picks HEVC without audio).
YTDLP_SOCIAL_FORMAT = (
    "bestvideo[ext=mp4]+bestaudio[ext=m4a]/"
    "bestvideo+bestaudio/"
    "bv*+ba/"
    "best[ext=mp4][acodec!=none]/"
    "best[acodec!=none]/"
    "b[acodec!=none]"
)
YTDLP_SOCIAL_FORMAT_MERGE_RETRY = "bestvideo+bestaudio/bv*+ba/b[acodec!=none]"


def _video_file_has_audio(path: Path) -> bool:
    """True when ffprobe finds at least one audio stream."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return True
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
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    return r.returncode == 0 and "audio" in (r.stdout or "").lower()


def _find_downloaded_video(work: Path, prefix: str) -> Path | None:
    """Locate merged video file under ``work`` (set15server fetch_ytdlp-style then glob fallback)."""
    for ext in ("mp4", "webm", "mkv", "mov"):
        # Build ``prefix.ext`` explicitly — ``Path.with_suffix`` requires a leading dot (``'.mp4'`` not ``'mp4'``).
        cand = work / f"{prefix}.{ext}"
        if cand.is_file() and cand.stat().st_size > 1000:
            return cand
    for name in sorted(work.iterdir()):
        if name.name.startswith(prefix) and "." in name.name:
            low = name.name.lower()
            if any(low.endswith(x) for x in (".mp4", ".webm", ".mkv", ".mov")):
                if name.is_file() and name.stat().st_size > 1000:
                    return name
    mp4s = sorted(work.glob("*.mp4"))
    if mp4s and mp4s[0].stat().st_size > 1000:
        return mp4s[0]
    return None


def ytdlp_social_inline_bundle(
    page_url: str, *, timeout: int = 600, transcribe: bool = True
) -> tuple[str, VideoContext]:
    """Download once via ``YoutubeDL``; caption/account from ``info``; Whisper on the file by default.

    Do **not** stream to stdout: TikTok/YouTube often need ``bestvideo+bestaudio`` + ffmpeg
    merge. Remote vLLM cannot re-fetch CDN URLs (403); inlining bytes avoids server-side HTTP.
    Set ``transcribe=False`` only to skip Whisper (e.g. CLI ``--no-whisper``).
    """
    ydl_mod = _require_ytdlp()
    max_bytes = _inline_max_bytes()
    prefix = "vl_social"

    def _download(format_selector: str) -> dict:
        opts: dict[str, Any] = {
            **_ytdlp_merge_opts_common(timeout=float(timeout)),
            "outtmpl": out_tmpl,
            "format": format_selector,
            "merge_output_format": "mp4",
        }
        try:
            with ydl_mod.YoutubeDL(opts) as ydl:
                raw_info = ydl.extract_info(page_url, download=True)
        except ydl_mod.utils.DownloadError as e:
            raise RuntimeError(
                f"yt-dlp download failed for {page_url!r}. Install ffmpeg if merge is required.\n{e}"
            ) from e
        if raw_info is None:
            raise RuntimeError(f"yt-dlp returned no info for {page_url!r}")
        info = _single_video_info(raw_info)
        return info if isinstance(info, dict) else {}

    with tempfile.TemporaryDirectory(prefix="vl_ytdlp_") as td:
        work = Path(td)
        out_tmpl = str(work / f"{prefix}.%(ext)s")

        info = _download(YTDLP_SOCIAL_FORMAT)
        vp = _find_downloaded_video(work, prefix)
        if vp is None:
            raise RuntimeError("yt-dlp produced no MP4 (or merged video) in temp dir — ffmpeg may be missing.")

        if not _video_file_has_audio(vp):
            print(
                "warning: yt-dlp download has no audio stream; retrying with video+audio merge "
                f"(python={sys.executable})",
                file=sys.stderr,
            )
            for p in work.iterdir():
                if p.is_file():
                    p.unlink()
            info = _download(YTDLP_SOCIAL_FORMAT_MERGE_RETRY)
            vp = _find_downloaded_video(work, prefix)
            if vp is None:
                raise RuntimeError(
                    "yt-dlp merge retry produced no MP4 — ffmpeg may be missing or TikTok returned no audio."
                )
            if not _video_file_has_audio(vp):
                print(
                    "warning: merged download still has no audio (Whisper will be skipped for this clip)",
                    file=sys.stderr,
                )

        sz = vp.stat().st_size
        if sz < 100_000:
            raise RuntimeError("Downloaded video is missing or too small.")
        if sz > max_bytes:
            raise RuntimeError(
                f"Downloaded video ({sz} bytes) exceeds VL_INLINE_VIDEO_MAX_BYTES ({max_bytes}). "
                "Raise the limit or trim the source."
            )
        cap, acc = caption_and_account_from_ytdlp_info(info)
        upd, upw = upload_date_and_weekday_from_ytdlp_info(info)
        transcript = ""
        if transcribe:
            from vl_tool_agent.transcription import transcribe_video_file_with_reason

            transcript, whisper_err = transcribe_video_file_with_reason(vp)
            if not (transcript or "").strip():
                detail = whisper_err or "unknown error"
                print(
                    f"warning: whisper returned no transcript after inline download: {detail} "
                    f"(python={sys.executable})",
                    file=sys.stderr,
                )
        data = vp.read_bytes()
    return _bytes_to_video_data_url(
        data
    ), VideoContext(
        caption=cap,
        account=acc,
        transcript=transcript,
        as_of_date=_local_date_iso_for_context(),
        upload_date=upd,
        upload_weekday=upw,
    )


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

    ``transcribe``: ``None`` or ``True`` = run Whisper after inline download; ``False`` = skip (CLI ``--no-whisper``).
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
        upd, upw = upload_date_and_weekday_from_ytdlp_info(info)
        return (
            progressive_http_url_from_ytdlp_info(info),
            VideoContext(
                caption=cap,
                account=acc,
                transcript="",
                as_of_date=_local_date_iso_for_context(),
                upload_date=upd,
                upload_weekday=upw,
            ),
        )
    stream_timeout = int(os.environ.get("VL_YTDLP_STREAM_TIMEOUT", str(max(timeout, 600))))
    do_tr = transcribe is not False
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
