"""
Stub Modal app: OpenAI-compatible vLLM for Qwen3-VL (tool parser qwen3_xml).

Sandbox TCP readiness probe + startup timing:

  modal run vl_tool_agent/modal_sandbox_vllm.py

Deploy from repo root (directory that contains the ``vl_tool_agent`` package). Prefer **module** mode so
Modal mounts the whole package (otherwise only ``modal_vllm_app.py`` is staged and imports break):

  modal deploy -m vl_tool_agent.modal_vllm_app
  modal serve -m vl_tool_agent.modal_vllm_app

File-path ``modal deploy vl_tool_agent/modal_vllm_app.py`` also works if the image includes the package
(see ``modal_vllm_resources.vllm_image``).

Set client:

  VLLM_BASE_URL=https://<workspace>--vl-tool-agent-vllm-serve.modal.run/v1

Optional HF_TOKEN: add secrets=[modal.Secret.from_name("huggingface")] to @app.function
if the checkpoint is gated; create the secret in the Modal UI.

A named Modal Volume (``vl-tool-agent-vllm-cache``) is mounted at ``/cache`` so Hugging Face hub
weights and vLLM's compile cache survive cold starts (``HF_HOME``, ``VLLM_CACHE_ROOT``). First
deploy still downloads the model once into the volume.

``--generation-config vllm`` makes per-request sampling (e.g. ``temperature=0`` from the OpenAI client)
honored instead of the Hugging Face checkpoint's ``generation_config.json``.

Memory: Qwen3-VL-8B uses most of an L4; MAX_MODEL_LEN=32768 will not leave enough KV cache.
Default MAX_MODEL_LEN is conservative for gpu=L4; on A10G/A100 set MAX_MODEL_LEN and optionally
GPU_MEMORY_UTILIZATION higher in the Modal function env.

Optional ``VLLM_ENFORCE_EAGER=1``: adds ``--enforce-eager`` (skips CUDA graph capture;
faster cold start, slower inference).
"""

from __future__ import annotations

import os
import subprocess

import modal

from vl_tool_agent.modal_vllm_resources import (
    CACHE_MOUNT,
    VLLM_PORT,
    cache_env,
    vllm_image,
    vllm_serve_argv,
    volume,
)

app = modal.App("vl-tool-agent-vllm")


@app.function(
    image=vllm_image,
    gpu="L40S",
    timeout=60 * 60,
    scaledown_window=10 * 60,
    volumes={CACHE_MOUNT: volume},
)
@modal.concurrent(max_inputs=8)
@modal.web_server(port=VLLM_PORT, startup_timeout=20 * 60)
def serve() -> None:
    for p in (
        f"{CACHE_MOUNT}/huggingface",
        f"{CACHE_MOUNT}/vllm",
        f"{CACHE_MOUNT}/triton",
    ):
        os.makedirs(p, exist_ok=True)
    for k, v in cache_env().items():
        os.environ[k] = v

    # L4 + 8B VL: weights ~16+ GiB; 32k context needs ~4.5 GiB KV - OOM. ~4k fits; raise on bigger GPUs.
    # Model id and limits come from env inside vllm_serve_argv() (default MODEL_NAME in modal_vllm_resources).
    subprocess.Popen(vllm_serve_argv())

