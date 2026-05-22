"""FastAPI gateway for Modal (or local) vLLM deployments.

Exposes:

- ``POST /v1/extract/url`` — resolve social URL, run one-shot extraction (no tool loop)
- Catch-all proxy to ``VLLM_INTERNAL_BASE`` (default ``http://127.0.0.1:8002``) for OpenAI routes

Used when vLLM runs behind a separate process; the CLI talks to ``/v1`` directly.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from functools import partial
from typing import Any

import httpx
from fastapi import Body, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from vl_tool_agent.messages import build_user_content, media_note_for_prompt
from vl_tool_agent.prompts import format_schema_for_prompt
from vl_tool_agent.schema import default_json_schema
from vl_tool_agent.social_resolve import (
    format_video_context_for_prompt,
    resolve_video_url_for_vllm_with_context,
)

log = logging.getLogger(__name__)

INTERNAL_VLLM = (os.environ.get("VLLM_INTERNAL_BASE") or "http://127.0.0.1:8002").rstrip("/")

_DROP_REQ_HEADERS = frozenset(
    {x.lower() for x in ("host", "connection", "content-length", "transfer-encoding")}
)
_DROP_RESP_HEADERS = frozenset(
    {x.lower() for x in ("connection", "keep-alive", "transfer-encoding")}
)

def _strip_json_fence(text: str) -> str:
    t = text.strip()
    m = re.match(r"^```(?:json)?\s*([\s\S]*?)```\s*$", t)
    if m:
        return m.group(1).strip()
    return t


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse one JSON object from model text (no ``openai`` dependency for Modal gateway)."""
    raw = _strip_json_fence(text)
    return json.loads(raw)


def _gateway_debug_logging() -> None:
    """Enable DEBUG for this module when MODAL_DEBUG_LOGS or GATEWAY_DEBUG is set."""
    v = (os.environ.get("MODAL_DEBUG_LOGS") or os.environ.get("GATEWAY_DEBUG") or "").strip().lower()
    if v not in ("1", "true", "yes", "on"):
        return
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        force=True,
    )
    log.setLevel(logging.DEBUG)
    for noisy in ("httpcore", "h2", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.INFO)
    log.debug("[gateway:8001] debug logging enabled (MODAL_DEBUG_LOGS/GATEWAY_DEBUG)")


_EXTRACT_SYSTEM = (
    "You extract structured attraction data from the attached video plus any post/caption context. "
    "Respond with exactly one JSON object matching the JSON Schema shown in the user message. "
    "No markdown code fences, no XML, no tool calls, and no explanatory text outside the JSON object."
)


def create_app():
    """Build the FastAPI app (module-level ``app`` is created at import time)."""
    from fastapi import FastAPI

    app = FastAPI(title="vl_tool_agent vLLM gateway")
    _gateway_debug_logging()

    def _expect_internal_key(x_internal_key: str | None) -> None:
        expected = (os.environ.get("VLLM_INTERNAL_KEY") or "").strip()
        if not expected:
            return
        if (x_internal_key or "").strip() != expected:
            raise HTTPException(status_code=401, detail="Unauthorized")

    async def _forward_to_vllm(
        request: Request,
        *,
        path: str,
        stream_upstream: bool,
    ) -> StreamingResponse | JSONResponse:
        q = request.url.query
        base = f"{INTERNAL_VLLM}/{path}".rstrip("/") if path else INTERNAL_VLLM + "/"
        url = base + (("?" + str(q)) if q else "")
        log.debug("[gateway:8001->vLLM] %s %s stream=%s", request.method.upper(), url, stream_upstream)

        fwd = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in _DROP_REQ_HEADERS
        }
        timeout = httpx.Timeout(
            connect=60.0,
            read=float(os.environ.get("GATEWAY_VLLM_READ_TIMEOUT", "7200")),
            write=7200.0,
            pool=60.0,
        )
        body = await request.body()
        req = httpx.Request(request.method.upper(), url, headers=fwd, content=body)
        async with httpx.AsyncClient(timeout=timeout) as client:
            if stream_upstream:
                aresp = await client.send(req, stream=True)
                hdrs = {k.decode("latin-1"): v.decode("latin-1") for k, v in aresp.headers.raw}
                out_h = {k: v for k, v in hdrs.items() if k.lower() not in _DROP_RESP_HEADERS}

                async def gen():
                    try:
                        async for chunk in aresp.aiter_raw():
                            yield chunk
                    finally:
                        await aresp.aclose()

                return StreamingResponse(gen(), status_code=aresp.status_code, headers=out_h)
            resp = await client.send(req)
            try:
                ct = resp.headers.get("content-type", "")
                if "application/json" in ct:
                    try:
                        data = resp.json()
                    except json.JSONDecodeError:
                        data = {"raw": resp.text}
                else:
                    data = {"raw": resp.text}
                out_h = {k: v for k, v in resp.headers.items() if k.lower() not in _DROP_RESP_HEADERS}
                return JSONResponse(content=data, status_code=resp.status_code, headers=out_h)
            finally:
                await resp.aclose()

    @app.post("/v1/extract/url")
    async def extract_url(
        payload: dict[str, Any] = Body(...),
        x_internal_key: str | None = Header(None, alias="X-Internal-Key"),
    ):
        t_req = time.monotonic()
        _expect_internal_key(x_internal_key)
        raw = payload.get("url")
        if not isinstance(raw, str) or not raw.strip().startswith(("http://", "https://")):
            raise HTTPException(status_code=400, detail="Missing or invalid 'url'")
        url = raw.strip()
        log.info("[extract] POST /v1/extract/url started url=%s", url[:220])
        model = (
            os.environ.get("VLLM_MODEL") or os.environ.get("VLLM_MODEL_NAME") or "Qwen/Qwen3-VL-8B-Instruct"
        )
        try:
            t_max = int(os.environ.get("EXTRACT_MAX_TOKENS", "4096"))
        except ValueError:
            t_max = 4096
        t_max = max(256, min(t_max, 8192))
        try:
            temp = float(os.environ.get("VLLM_TEMPERATURE", "0"))
        except ValueError:
            temp = 0.0

        t_resolve = time.monotonic()
        try:
            # yt-dlp/download can take minutes; run off the asyncio loop so uvicorn stays responsive.
            video_url, ctx = await asyncio.to_thread(
                partial(
                    resolve_video_url_for_vllm_with_context,
                    url,
                    vllm_base_url=os.environ.get("VLLM_BASE_URL"),
                    transcribe=True,
                )
            )
        except Exception as e:
            log.exception("resolve_video_url_for_vllm_with_context")
            raise HTTPException(status_code=502, detail=f"URL resolution failed: {e!s}") from e
        log.info(
            "[extract] resolved video payload in %.1fs (inline/url mode); caption_len=%s",
            time.monotonic() - t_resolve,
            len((ctx.caption or "") + (ctx.transcript or "")),
        )

        schema = default_json_schema()
        media_note = media_note_for_prompt(
            video_url=video_url,
            deferred_video_available=False,
            post_context=format_video_context_for_prompt(ctx),
        )
        user_text = (
            f"JSON Schema:\n{format_schema_for_prompt(schema)}\n\n"
            f"Media / context:\n{media_note}\n\n"
            "Task: produce the attractions list from the video and context. "
            'If the post is not about visitable POIs or events, return {"attractions": []}.'
        )
        content = build_user_content(text=user_text, video_url=video_url)
        inner = {
            "model": model,
            "messages": [
                {"role": "system", "content": _EXTRACT_SYSTEM},
                {"role": "user", "content": content},
            ],
            "temperature": temp,
            "max_tokens": t_max,
        }
        timeout = httpx.Timeout(
            connect=60.0,
            read=float(os.environ.get("EXTRACT_HTTP_TIMEOUT_SECONDS", "1200")),
            write=1200.0,
            pool=60.0,
        )
        log.info("[extract] calling vLLM chat/completions model=%s max_tokens=%s", model, t_max)
        t_llm = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                r = await client.post(f"{INTERNAL_VLLM}/v1/chat/completions", json=inner)
        except httpx.RequestError as e:
            raise HTTPException(status_code=503, detail=f"vLLM unreachable: {e!s}") from e
        log.info(
            "[extract] vLLM responded status=%s in %.1fs",
            r.status_code,
            time.monotonic() - t_llm,
        )
        if r.status_code >= 400:
            detail: Any
            try:
                detail = r.json()
            except Exception:
                detail = r.text
            raise HTTPException(status_code=r.status_code, detail=detail)
        try:
            data = r.json()
            text = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as e:
            raise HTTPException(status_code=502, detail=f"Bad vLLM response shape: {e!s}") from e
        if not (text or "").strip():
            raise HTTPException(status_code=502, detail="Empty assistant content from vLLM")
        try:
            parsed = parse_json_object(text)
        except (json.JSONDecodeError, ValueError) as e:
            raise HTTPException(
                status_code=502,
                detail={
                    "error": "assistant JSON parse failed",
                    "message": str(e),
                    "raw": text[:8000],
                },
            ) from e
        log.info("[extract] done ok total=%.1fs url=%s", time.monotonic() - t_req, url[:220])
        return {"url": url, "extraction": parsed, "model": model}

    @app.get("/v1/extract/url")
    async def extract_url_get_help() -> None:
        """``curl https://host/v1/extract/url`` without ``-d`` defaults to GET; answer with a hint."""
        raise HTTPException(
            status_code=405,
            detail=(
                "Use POST with JSON body {\"url\": \"https://...\"}. "
                "curl uses GET unless you pass a body (-d/--data-binary); "
                "example: curl -sS -X POST -H 'Content-Type: application/json' "
                '-d \'{"url":"https://example.com/video"}\' "https://…/v1/extract/url"'
            ),
        )

    @app.api_route(
        "/{full_path:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"],
    )
    async def proxy(request: Request, full_path: str):
        path = full_path or ""
        stream_up = False
        if request.method.upper() == "POST" and "chat/completions" in path:
            b = await request.body()
            try:
                j = json.loads(b) if b else {}
                stream_up = bool(j.get("stream"))
            except (json.JSONDecodeError, TypeError):
                stream_up = False

            async def receive():
                return {"type": "http.request", "body": b, "more_body": False}

            req = Request(dict(request.scope), receive)
            return await _forward_to_vllm(req, path=path, stream_upstream=stream_up)

        return await _forward_to_vllm(request, path=path, stream_upstream=False)

    return app


app = create_app()
