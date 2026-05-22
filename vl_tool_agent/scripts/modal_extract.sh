#!/usr/bin/env bash
# POST /v1/extract/url with Modal-safe redirect handling (no curl -L).
# Package root is parent of this file's directory; monorepo root is one level above that.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VL_PKG="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_PARENT="$(cd "${VL_PKG}/.." && pwd)"
export PYTHONPATH="${REPO_PARENT}${PYTHONPATH:+:${PYTHONPATH}}"
exec python -m vl_tool_agent.modal_extract "$@"

