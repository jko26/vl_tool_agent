"""
Stub Modal app: OpenAI-compatible vLLM for Qwen3-VL (tool parser qwen3_xml).

Deploy from repo root:

  modal deploy vl_tool_agent/modal_vllm_app.py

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
"""

from __future__ import annotations

import os
import subprocess

import modal

app = modal.App("vl-tool-agent-vllm")

MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"
VLLM_PORT = 8000
CACHE_MOUNT = "/cache"
VOLUME_NAME = "vl-tool-agent-vllm-cache"

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.19.0")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)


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
    hf_home = f"{CACHE_MOUNT}/huggingface"
    vllm_cache = f"{CACHE_MOUNT}/vllm"
    triton_cache = f"{CACHE_MOUNT}/triton"
    for p in (hf_home, vllm_cache, triton_cache):
        os.makedirs(p, exist_ok=True)
    os.environ["HF_HOME"] = hf_home
    os.environ["VLLM_CACHE_ROOT"] = vllm_cache
    os.environ["TRITON_CACHE_DIR"] = triton_cache

    model = os.environ.get("VLLM_MODEL", MODEL_NAME)
    # L4 + 8B VL: weights ~16+ GiB; 32k context needs ~4.5 GiB KV — OOM. ~4k fits; raise on bigger GPUs.
    max_len = os.environ.get("MAX_MODEL_LEN", "32768")
    mem_util = os.environ.get("GPU_MEMORY_UTILIZATION", "0.92")
    cmd = [
        "vllm",
        "serve",
        model,
        "--served-model-name",
        model,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--max-model-len",
        max_len,
        "--gpu-memory-utilization",
        mem_util,
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_xml",
        "--generation-config",
        "vllm",
    ]
    subprocess.Popen(cmd)

