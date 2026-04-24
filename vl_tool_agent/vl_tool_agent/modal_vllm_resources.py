"""Shared Modal image, volume, and constants for vLLM (web_server deploy and Sandbox runner)."""

from __future__ import annotations

import os
from pathlib import Path

import modal

MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"
VLLM_PORT = 8000
CACHE_MOUNT = "/cache"
VOLUME_NAME = "vl-tool-agent-vllm-cache"

# This file lives inside ``vl_tool_agent/``; Modal only stages the entry script at ``/root/`` unless
# we also ship the package. Mount it at ``/root/vl_tool_agent`` so ``import vl_tool_agent.*`` works.
_VL_TOOL_AGENT_DIR = Path(__file__).resolve().parent

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.19.0")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_dir(
        str(_VL_TOOL_AGENT_DIR),
        remote_path="/root/vl_tool_agent",
        # copy=True: package must exist before Modal imports ``modal_vllm_app`` at ``/root/`` (file-path serve).
        copy=True,
        ignore=["__pycache__", "**/__pycache__/**", ".env", ".env.*"],
    )
)


def _env_truthy(key: str) -> bool:
    v = (os.environ.get(key) or "").strip().lower()
    return v in ("1", "true", "yes", "on")


def vllm_serve_argv() -> list[str]:
    """CLI argv for `vllm serve` (same flags as ``modal_vllm_app.serve``).

    Set ``VLLM_ENFORCE_EAGER=1`` to add ``--enforce-eager`` (skips CUDA graph capture:
    faster cold start, slower steady-state inference).
    """
    model = os.environ.get("VLLM_MODEL", MODEL_NAME)
    max_len = os.environ.get("MAX_MODEL_LEN", "20000")
    mem_util = os.environ.get("GPU_MEMORY_UTILIZATION", "0.92")
    argv: list[str] = [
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
    if _env_truthy("VLLM_ENFORCE_EAGER"):
        argv.append("--enforce-eager")
    return argv


def cache_env() -> dict[str, str]:
    """HF / vLLM / Triton cache dirs on the mounted volume."""
    hf_home = f"{CACHE_MOUNT}/huggingface"
    vllm_cache = f"{CACHE_MOUNT}/vllm"
    triton_cache = f"{CACHE_MOUNT}/triton"
    return {
        "HF_HOME": hf_home,
        "VLLM_CACHE_ROOT": vllm_cache,
        "TRITON_CACHE_DIR": triton_cache,
    }
