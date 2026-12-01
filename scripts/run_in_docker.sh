#!/usr/bin/env bash
# Unified Docker runner for BeMimic on 2x RTX 4090 (reuses read-only blinkmorphmimic Warp image).
set -euo pipefail

IMAGE="${BEMIMIC_IMAGE:-blinkmorphmimic:train-warp-workspace-20261121}"
GPUS="${BEMIMIC_GPUS:-0,1}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

mkdir -p "${ROOT_DIR}/runs/.cache/warp" "${ROOT_DIR}/runs/.inductor_cache"

exec docker run --rm --init --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  --gpus "\"device=${GPUS}\"" \
  -e PYTHONPATH="${ROOT_DIR}" \
  -e MUJOCO_GL=egl \
  -e PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
  -e XDG_CACHE_HOME="${ROOT_DIR}/runs/.cache" \
  -e WARP_CACHE_DIR="${ROOT_DIR}/runs/.cache/warp" \
  -e TORCHINDUCTOR_CACHE_DIR="${ROOT_DIR}/runs/.inductor_cache" \
  -v "${ROOT_DIR}:${ROOT_DIR}" \
  -v "${ROOT_DIR}/runs/.cache/warp:/home/isaaclab/.cache/warp" \
  -v "/data/kk/data:/data/kk/data:ro" \
  -v "/data/kk/wammimic:/data/kk/wammimic:ro" \
  -v "/data/kk/P-BFM:/data/kk/P-BFM:ro" \
  -v "/data/kk/blinkmorphmimic:/data/kk/blinkmorphmimic:ro" \
  -w "${ROOT_DIR}" \
  --entrypoint python \
  "${IMAGE}" "$@"
