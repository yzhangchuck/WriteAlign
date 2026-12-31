#!/usr/bin/env bash
# Qwen3.5 GDN kernels used in the RTX 5090 (SM120) stack.
# Qwen2.5 / Llama do not need this script: FLASH_CAUSAL_PREFILL is PyTorch SDPA.
set -euo pipefail

PYTHON="${PYTHON:-python}"
FLASH_QLA_VERSION="${FLASH_QLA_VERSION:-0.1.4}"
TILELANG_VERSION="${TILELANG_VERSION:-0.1.16}"
CAUSAL_CONV1D_VERSION="${CAUSAL_CONV1D_VERSION:-1.7.0}"
# causal_conv1d wheels. RTX 5090 / torch 2.11 cu128 used astral cu128.
EXTRA_INDEX="${EXTRA_INDEX:-https://wheels.astral.sh/simple/cu128/}"

echo "Installing FlashQLA ${FLASH_QLA_VERSION} + tilelang ${TILELANG_VERSION}"
"$PYTHON" -m pip install "flash-qla==${FLASH_QLA_VERSION}" "tilelang==${TILELANG_VERSION}"

echo "Installing causal_conv1d ${CAUSAL_CONV1D_VERSION} from ${EXTRA_INDEX}"
"$PYTHON" -m pip install "causal_conv1d==${CAUSAL_CONV1D_VERSION}" --extra-index-url "${EXTRA_INDEX}"

"$PYTHON" - <<'PY'
from write_prediction.kernels import apply_accelerations
status = apply_accelerations()
print(status.as_dict())
if not status.flash_qla:
    raise SystemExit("flash-qla did not patch Qwen3.5 (install transformers 5.x with qwen3_5)")
if not status.causal_conv1d:
    raise SystemExit("causal_conv1d import failed")
print("Qwen3.5 kernels OK")
PY
