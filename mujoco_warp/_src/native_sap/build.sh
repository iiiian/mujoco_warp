#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NVCC="${NVCC:-$(command -v nvcc || true)}"
if [[ -z "${NVCC}" && -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
  NVCC="${CUDA_HOME}/bin/nvcc"
fi
if [[ -z "${NVCC}" ]]; then
  echo "error: nvcc not found on PATH (or set NVCC / CUDA_HOME)" >&2
  exit 1
fi

ARCH="${CUDA_ARCH:-native}"
OUT="${SCRIPT_DIR}/libnative_sap.so"

echo "Building ${OUT} with ${NVCC} (-arch=${ARCH})..."
"${NVCC}" -std=c++20 -O3 -DNDEBUG -arch="${ARCH}" --cudart=static --shared -Xcompiler -fPIC \
  -I "${SCRIPT_DIR}" \
  "${SCRIPT_DIR}/native_sap.cu" \
  "${SCRIPT_DIR}/c_api.cu" \
  -o "${OUT}"
echo "Built ${OUT}"
