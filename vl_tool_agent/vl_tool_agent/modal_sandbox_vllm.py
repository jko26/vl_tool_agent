"""
Run Qwen3-VL vLLM inside a Modal Sandbox with a TCP readiness probe and timing.

This complements ``modal_vllm_app.py`` (``@modal.web_server`` deploy). Sandboxes support
``readiness_probe`` + ``wait_until_ready()`` for measuring how long until the server
accepts connections on the vLLM port.

From repo root (Modal CLI logged in, ``pip install 'modal>=0.67'``). Prefer module mode:

  modal run -m vl_tool_agent.modal_sandbox_vllm

Alternatively: ``modal run vl_tool_agent/modal_sandbox_vllm.py`` (same image bundles ``vl_tool_agent``).

Optional env (same as ``modal_vllm_app``): ``VLLM_MODEL``, ``MAX_MODEL_LEN``,
``GPU_MEMORY_UTILIZATION``, ``VLLM_ENFORCE_EAGER`` (``1`` / ``true`` for ``--enforce-eager``;
faster startup, slower inference), ``VL_MODAL_GPU`` (default ``L40S``),
``VL_MODAL_PROBE_INTERVAL_MS`` (default ``250``).

After the probe passes, prints wall-clock seconds until ready and the tunneled base URL
for ``VLLM_BASE_URL`` (append ``/v1``). The sandbox keeps running until you interrupt.
"""

from __future__ import annotations

import os
import shlex
import time

import modal

from vl_tool_agent.modal_vllm_resources import (
    CACHE_MOUNT,
    VLLM_PORT,
    cache_env,
    vllm_image,
    vllm_serve_argv,
    volume,
)

app = modal.App("vl-tool-agent-vllm-sandbox")


@app.local_entrypoint()
def main() -> None:
    probe_ms = int(os.environ.get("VL_MODAL_PROBE_INTERVAL_MS", "250"))
    probe_ms = max(50, min(probe_ms, 10_000))
    readiness = modal.Probe.with_tcp(VLLM_PORT, interval_ms=probe_ms)

    gpu = os.environ.get("VL_MODAL_GPU", "L40S")
    serve_timeout = int(os.environ.get("VL_MODAL_SANDBOX_TIMEOUT_SEC", str(60 * 60)))
    ready_timeout = int(os.environ.get("VL_MODAL_READY_TIMEOUT_SEC", str(20 * 60)))

    env = {**cache_env()}
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_ENABLE_HF_TRANSFER"):
        v = os.environ.get(key)
        if v:
            env[key] = v

    hf = f"{CACHE_MOUNT}/huggingface"
    vc = f"{CACHE_MOUNT}/vllm"
    tc = f"{CACHE_MOUNT}/triton"
    inner = " ".join(shlex.quote(a) for a in vllm_serve_argv())
    start_sh = f"mkdir -p {shlex.quote(hf)} {shlex.quote(vc)} {shlex.quote(tc)} && exec {inner}"

    t0 = time.perf_counter()
    sandbox = modal.Sandbox.create(
        "bash",
        "-lc",
        start_sh,
        app=app,
        image=vllm_image,
        gpu=gpu,
        volumes={CACHE_MOUNT: volume},
        env=env,
        timeout=serve_timeout,
        readiness_probe=readiness,
        encrypted_ports=[VLLM_PORT],
    )
    try:
        sandbox.wait_until_ready(timeout=ready_timeout)
    except Exception:
        sandbox.terminate(wait=True)
        raise

    elapsed = time.perf_counter() - t0
    print(f"vLLM readiness (TCP {VLLM_PORT}): {elapsed:.2f}s until probe succeeded")

    tun = sandbox.tunnels(timeout=120)
    port_info = tun.get(VLLM_PORT)
    if port_info is None:
        print("warning: no tunnel metadata for vLLM port; check Modal dashboard for URLs")
    else:
        base = getattr(port_info, "url", None) or str(port_info)
        print(f"OpenAI-compatible base (set VLLM_BASE_URL): {base.rstrip('/')}/v1")

    print("Sandbox is running; interrupt (Ctrl+C) to exit.")
    sandbox.wait()
