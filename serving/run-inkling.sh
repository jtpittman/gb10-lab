#!/usr/bin/env bash
# Launch standalone Inkling-2-Mini on an isolated Docker bridge for GB10 (sm_121).
#
# Usage:
#   ./run-inkling.sh <profile> [--dry-run] [extra server args...]
#
# Profiles:
#   vllm-bf16      vLLM nightly + DSpark K=7 probabilistic + BF16 KV (59.1 tok/s solo, 140s boot)
#   vllm-fp8kv     vLLM nightly + DSpark K=7 probabilistic + FP8 KV (195.8 tok/s c=8 agg)
#   sglang-mxfp8   SGLang inkling-2-mini + DSPARK K=7 + mxfp8 draft head (3,150 tok/s 8K prefill)
#   sglang-unc     Inkling-2-Mini-OpenUncensored on SGLang DSPARK K=7 + mxfp8 draft head

set -euo pipefail

PROFILE="${1:?usage: run-inkling.sh <vllm-bf16|vllm-fp8kv|sglang-mxfp8|sglang-unc> [--dry-run] [extra args...]}"
shift
DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi

BIND_IP="${GB10_BIND_IP:-127.0.0.1}"
PORT="${PORT:-8000}"
CONTAINER_NAME="${CONTAINER_NAME:-inkling-2-mini}"
NETWORK_NAME="inkling_isolated"
BRIDGE_NAME="br-inkling"
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
CACHE_BASE="${INKLING_CACHE_BASE:-$HOME/.cache/inkling-2-mini}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.70}"

PORT_ARGS=(-p "${BIND_IP}:${PORT}:${PORT}")
if [[ "$BIND_IP" != "127.0.0.1" && "$BIND_IP" != "0.0.0.0" ]]; then
  PORT_ARGS+=(-p "127.0.0.1:${PORT}:${PORT}")
fi

case "$PROFILE" in
  vllm-bf16|vllm-fp8kv)
    MODEL_SUB="${INKLING_MODEL_SUB:-Inkling-2-Mini}"
    SERVED_NAME="${SERVED_NAME:-Inkling-2-Mini}"
    IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:nightly}"
    EXTRA_ENGINE=()
    [[ "$PROFILE" != "vllm-fp8kv" ]] || EXTRA_ENGINE+=(--kv-cache-dtype fp8)
    DOCKER_CMD=(
      docker run -d
      --name "$CONTAINER_NAME"
      --gpus all --ipc=host
      --cap-drop=ALL
      --security-opt=no-new-privileges:true
      --network "$NETWORK_NAME"
      "${PORT_ARGS[@]}"
      -e HF_HUB_OFFLINE=1
      -e TORCHINDUCTOR_CACHE_DIR=/root/.cache/vllm/inductor
      -e TRITON_CACHE_DIR=/root/.cache/vllm/triton
      -v "${MODELS_DIR}:/models:ro"
      -v "${CACHE_BASE}/vllm:/root/.cache/vllm"
      "$IMAGE" "/models/${MODEL_SUB}"
      --served-model-name "$SERVED_NAME"
      --host 0.0.0.0 --port "$PORT"
      --tensor-parallel-size 1
      --max-model-len "$MAX_MODEL_LEN"
      --max-num-seqs "${MAX_NUM_SEQS:-8}"
      --gpu-memory-utilization "$GPU_MEM_UTIL"
      --reasoning-parser inkling
      --enable-auto-tool-choice --tool-call-parser inkling
      --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
      "${EXTRA_ENGINE[@]}"
      "$@"
    )
    ;;
  sglang-mxfp8|sglang-unc)
    if [[ "$PROFILE" == "sglang-unc" ]]; then
      MODEL_SUB="${INKLING_UNC_SUB:-Inkling-2-Mini-OpenUncensored}"
      SERVED_NAME="${SERVED_NAME:-Inkling-2-Mini-OpenUncensored}"
    else
      MODEL_SUB="${INKLING_MODEL_SUB:-Inkling-2-Mini}"
      SERVED_NAME="${SERVED_NAME:-Inkling-2-Mini}"
    fi
    IMAGE="${SGLANG_IMAGE:-lmsysorg/sglang:inkling-2-mini}"
    DOCKER_CMD=(
      docker run -d
      --name "$CONTAINER_NAME"
      --gpus all --ipc=host
      --cap-drop=ALL
      --security-opt=no-new-privileges:true
      --network "$NETWORK_NAME"
      "${PORT_ARGS[@]}"
      -e HF_HUB_OFFLINE=1
      -e TORCHINDUCTOR_CACHE_DIR=/tmp/sgl-cache/inductor
      -e TRITON_CACHE_DIR=/tmp/sgl-cache/triton
      -e FLASHINFER_WORKSPACE_BASE=/tmp/sgl-cache/flashinfer
      -v "${MODELS_DIR}:/models:ro"
      -v "${CACHE_BASE}/sglang:/tmp/sgl-cache"
      "$IMAGE"
      python3 -m sglang.launch_server
      --model-path "/models/${MODEL_SUB}"
      --served-model-name "$SERVED_NAME"
      --host 0.0.0.0 --port "$PORT"
      --context-length "$MAX_MODEL_LEN"
      --mem-fraction-static "$GPU_MEM_UTIL"
      --reasoning-parser inkling
      --tool-call-parser inkling2
      --speculative-algorithm DSPARK
      --speculative-dspark-block-size 7
      --speculative-dspark-lm-head-dtype mxfp8
      --trust-remote-code
      "$@"
    )
    ;;
  *)
    echo "Unknown profile: $PROFILE" >&2
    exit 64
    ;;
esac

if [[ "$DRY_RUN" == "1" ]]; then
  printf '[dry-run] profile=%s\n  ' "$PROFILE"
  printf '%q ' "${DOCKER_CMD[@]}"
  echo
  exit 0
fi

[[ -f "${MODELS_DIR}/${MODEL_SUB}/config.json" ]] || {
  echo "Missing checkpoint config: ${MODELS_DIR}/${MODEL_SUB}/config.json" >&2
  exit 1
}

mkdir -p "${CACHE_BASE}/vllm/inductor" "${CACHE_BASE}/vllm/triton" \
  "${CACHE_BASE}/sglang/inductor" "${CACHE_BASE}/sglang/triton" "${CACHE_BASE}/sglang/flashinfer"
chmod -R 0777 "$CACHE_BASE" 2>/dev/null || true

if ! docker network inspect "$NETWORK_NAME" >/dev/null 2>&1; then
  docker network create \
    --driver bridge \
    --opt "com.docker.network.bridge.name=${BRIDGE_NAME}" \
    "$NETWORK_NAME" >/dev/null
fi
sudo "$(dirname "$(readlink -f "$0")")/enforce-egress-drop.sh" "$BRIDGE_NAME"

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
"${DOCKER_CMD[@]}" >/dev/null

echo "Waiting for $CONTAINER_NAME ($PROFILE) on http://127.0.0.1:${PORT}/v1/models ..."
for ((i = 1; i <= 240; i++)); do
  if curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "Ready after $((i * 2))s: http://${BIND_IP}:${PORT}/v1"
    exit 0
  fi
  if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || echo false)" != "true" ]]; then
    echo "Container exited early:" >&2
    docker logs --tail 60 "$CONTAINER_NAME" >&2 || true
    exit 1
  fi
  sleep 2
done

echo "Timed out waiting for $CONTAINER_NAME" >&2
exit 1
