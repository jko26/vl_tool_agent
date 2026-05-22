"""POST ``/v1/extract/url`` against the Modal gateway (or any compatible host).

Modal's edge often returns **303** with ``Location`` containing ``__modal_function_call_id``.
**HTTP 303** means the follow-up must be a **GET** to ``Location`` (not a second POST; repeating POST
triggers ``modal-http: bad redirect method``). For 307/308, the method is preserved (POST again).

Modal may also return **303** with ``Location`` equal to the **same** URL as your GET while the job
runs (long TikTok resolve + vLLM). That is not a redirect hop to follow in a tight loop — poll after a delay.

``curl -L`` is a poor fit for POST+Modal—use this helper.

Environment:

- ``MODAL_EXTRACT_BASE`` or ``VLLM_BASE_URL`` — gateway base ending in ``/v1`` or full extract URL.
- ``VLLM_INTERNAL_KEY`` — sent as ``X-Internal-Key`` when set on the server.
- ``MODAL_EXTRACT_POLL_SECONDS`` — wait between GETs on same-URL 303; default ``3``.
- ``MODAL_EXTRACT_MAX_POLLS`` — max same-URL polls; default ``900``.
- ``EXTRACT_HTTP_TIMEOUT_SECONDS`` — per-request read timeout; default ``1200``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from urllib.parse import urljoin, urlparse, urlunparse

import httpx

_REDIRECT = frozenset({301, 302, 303, 307, 308})


def _next_hop_uses_post(redirect_status: int) -> bool:
    """307/308 preserve the method; 301/302/303 follow with GET (RFC 7231; Modal result URLs)."""
    return redirect_status in (307, 308)


def _urls_equivalent(a: str, b: str) -> bool:
    """Same resource (ignore fragment); normalize scheme/netloc case."""
    pa, pb = urlparse(a), urlparse(b)
    pa = pa._replace(fragment="", scheme=pa.scheme.lower(), netloc=pa.netloc.lower())
    pb = pb._replace(fragment="", scheme=pb.scheme.lower(), netloc=pb.netloc.lower())
    return urlunparse(pa) == urlunparse(pb)


def _extract_endpoint(base: str) -> str:
    b = (base or "").strip().rstrip("/")
    if not b:
        raise ValueError("empty base URL; set MODAL_EXTRACT_BASE or VLLM_BASE_URL or pass --base")
    if b.endswith("/v1/extract/url"):
        return b
    if b.endswith("/v1"):
        return f"{b}/extract/url"
    return f"{b}/v1/extract/url"


def _default_base() -> str:
    return (os.environ.get("MODAL_EXTRACT_BASE") or os.environ.get("VLLM_BASE_URL") or "").strip().rstrip(
        "/"
    )


def _internal_headers() -> dict[str, str]:
    key = (os.environ.get("VLLM_INTERNAL_KEY") or "").strip()
    if not key:
        return {}
    return {"X-Internal-Key": key}


def _client_timeout() -> httpx.Timeout:
    try:
        read_s = float(os.environ.get("EXTRACT_HTTP_TIMEOUT_SECONDS", "1200"))
    except ValueError:
        read_s = 1200.0
    return httpx.Timeout(connect=60.0, read=read_s, write=1200.0, pool=60.0)


def _new_client() -> httpx.Client:
    return httpx.Client(
        timeout=_client_timeout(),
        follow_redirects=False,
        http2=False,
        trust_env=False,
    )


def post_extract(
    endpoint: str,
    payload: dict,
    *,
    headers: dict[str, str],
    client: httpx.Client,
    max_hops: int = 24,
    verbose: bool = False,
) -> httpx.Response:
    """POST ``/v1/extract/url`` then follow redirects until a final response.

    Modal often returns **303** with ``Location``; RFC 7231 requires the follow-up to be
    **GET** (not POST). Same-URL 303 while yt-dlp/vLLM runs is handled by polling with
    ``MODAL_EXTRACT_POLL_SECONDS`` rather than spinning in a tight redirect loop.
    """
    try:
        poll_s = float(os.environ.get("MODAL_EXTRACT_POLL_SECONDS", "3"))
    except ValueError:
        poll_s = 3.0
    try:
        max_same_polls = int(os.environ.get("MODAL_EXTRACT_MAX_POLLS", "900"))
    except ValueError:
        max_same_polls = 900

    url = endpoint
    use_post = True
    hop = 0
    same_poll = 0
    req_no = 0
    while hop < max_hops:
        if use_post:
            r = client.post(
                url,
                json=payload,
                headers=headers,
                follow_redirects=False,
            )
        else:
            r = client.get(
                url,
                headers=headers,
                follow_redirects=False,
            )
        req_no += 1
        if verbose and r.history:
            print(f"[modal_extract] warn: unexpected redirect history (len={len(r.history)})", file=sys.stderr)
        if verbose:
            loc0 = (r.headers.get("location") or r.headers.get("Location") or "").strip()
            line = f"[modal_extract] req {req_no} hop {hop + 1}: {r.request.method!r} status={r.status_code} url={str(r.request.url)[:220]!r}"
            if r.status_code in _REDIRECT and loc0:
                line += f" -> {loc0[:220]!r}"
            print(line, file=sys.stderr)
        if r.status_code not in _REDIRECT:
            return r
        loc = (r.headers.get("location") or r.headers.get("Location") or "").strip()
        if not loc:
            return r
        req_url = str(r.request.url)
        next_url = urljoin(req_url, loc)
        if _urls_equivalent(req_url, next_url):
            same_poll += 1
            if same_poll > max_same_polls:
                print(
                    f"[modal_extract] gave up after {max_same_polls} polls (same-URL 303). Last status={r.status_code}",
                    file=sys.stderr,
                )
                return r
            if verbose:
                print(
                    f"[modal_extract] same-URL 303 (Modal still running yt-dlp/vLLM): poll {same_poll}/{max_same_polls}, sleeping {poll_s}s — use MODAL_EXTRACT_POLL_SECONDS to tune",
                    file=sys.stderr,
                )
            time.sleep(poll_s)
            use_post = False
            continue

        same_poll = 0
        url = next_url
        use_post = _next_hop_uses_post(r.status_code)
        hop += 1
    return r


def run_probe(endpoint: str, *, headers: dict[str, str], verbose: bool) -> int:
    with _new_client() as client:
        r = post_extract(
            endpoint,
            {"url": "https://example.com/"},
            headers=headers,
            client=client,
            max_hops=24,
            verbose=verbose,
        )
    print(r.status_code)
    if r.status_code in _REDIRECT:
        loc = (r.headers.get("location") or r.headers.get("Location") or "").strip()
        if loc:
            print(loc)
    return 0 if r.status_code < 500 else 1


def main(argv: list[str] | None = None) -> int:
    """CLI: call gateway extract endpoint and print JSON (or probe redirect behavior)."""
    p = argparse.ArgumentParser(description="POST /v1/extract/url (Modal 303: GET follow + same-URL polling).")
    p.add_argument(
        "--base",
        default=_default_base(),
        help="Gateway base (.../v1) or full .../v1/extract/url. Default: MODAL_EXTRACT_BASE or VLLM_BASE_URL.",
    )
    p.add_argument("--url", default="", help="Video or post URL (https://...).")
    p.add_argument(
        "positional_url",
        nargs="?",
        default="",
        help="Same as --url if given as first positional argument.",
    )
    p.add_argument(
        "--probe",
        action="store_true",
        help="Dummy extract through the same redirect/poll logic.",
    )
    p.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Log each hop / poll to stderr.",
    )
    p.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON body on success.",
    )
    args = p.parse_args(argv)

    try:
        endpoint = _extract_endpoint(args.base)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2

    hdrs = _internal_headers()
    if args.probe:
        return run_probe(endpoint, headers=hdrs, verbose=args.verbose)

    url = (args.url or args.positional_url or "").strip()
    if not url.startswith(("http://", "https://")):
        print("Provide --url or positional URL starting with http:// or https://", file=sys.stderr)
        return 2

    payload = {"url": url}
    with _new_client() as client:
        r = post_extract(endpoint, payload, headers=hdrs, client=client, verbose=args.verbose)

    if args.verbose:
        print(f"[modal_extract] final_status={r.status_code} final_method={r.request.method}", file=sys.stderr)
        if r.history:
            for i, h in enumerate(r.history):
                print(
                    f"[modal_extract] history[{i}] {h.status_code} {h.request.method!r} {h.request.url!r}",
                    file=sys.stderr,
                )

    text = r.text
    if r.headers.get("content-type", "").startswith("application/json"):
        try:
            data = r.json()
        except json.JSONDecodeError:
            data = None
        if data is not None:
            if args.pretty:
                print(json.dumps(data, indent=2, ensure_ascii=False))
            else:
                print(json.dumps(data, ensure_ascii=False))
            return 0 if r.is_success else 1

    _hint_modal_worker_crash(text)
    print(text, end="" if text.endswith("\n") else "\n")
    return 0 if r.is_success else 1


def _hint_modal_worker_crash(body: str) -> None:
    low = body.lower()
    if "terminated by signal" in low or ("internal error" in low and "function" in low):
        print(
            "[modal_extract] Hint: Modal killed the inference worker mid-request "
            "(often CUDA OOM on T4 vision jobs). Read Modal Logs; keep "
            "MODAL_MAX_CONCURRENT_INPUTS=1, MAX_MODEL_LEN and GPU_MEMORY_UTILIZATION modest.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    raise SystemExit(main())
