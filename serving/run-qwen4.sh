#!/usr/bin/env bash
# Launch standalone Qwen4-35B-A3B-NVFP4 on an isolated Docker bridge for 1x GB10 (sm_121).
#
# Usage:
#   ./run-qwen4.sh <profile> [--dry-run] [extra server args...]
#
# Profiles:
#   sglang-base     SGLang without speculative decoding (lossless greedy SHA-256 baseline)
#   sglang-nextn    SGLang + native BF16 NEXTN MTP (3 steps / topk 1 / 4 draft tokens)
#   sglang-dflash2  SGLang + RadixArk/Qwen4-35B-A3B-Dflash2 (block size 8, BF16 draft KV)

set -euo pipefail

PROFILE="${1:?usage: run-qwen4.sh <sglang-base|sglang-nextn|sglang-dflash2> [--dry-run] [extra args...]}"
shift
DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi

BIND_IP="${GB10_BIND_IP:-127.0.0.1}"
PORT="${PORT:-8000}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b}"
NETWORK_NAME="qwen4_isolated"
BRIDGE_NAME="br-qwen4"
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
MODEL_SUB="${QWEN4_MODEL_SUB:-Qwen4-35B-A3B-NVFP4}"
DFLASH_SUB="${QWEN4_DFLASH_SUB:-Qwen4-35B-A3B-Dflash2}"
SERVED_NAME="${SERVED_NAME:-Qwen4-35B-A3B-NVFP4}"
CACHE_BASE="${QWEN4_CACHE_BASE:-$HOME/.cache/qwen4-35b-a3b}"
IMAGE="${SGLANG_IMAGE:-lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf}"
CONTEXT_LEN="${CONTEXT_LEN:-65536}"
MEM_FRACTION="${MEM_FRACTION:-0.72}"
LINEAR_BACKEND="${LINEAR_BACKEND:-flashinfer}"
QSA_INDEXER_DTYPE="${QSA_INDEXER_DTYPE:-fp8_e4m3}"
MAMBA_SSM_DTYPE="${MAMBA_SSM_DTYPE:-bfloat16}"

PORT_ARGS=(-p "${BIND_IP}:${PORT}:${PORT}")
if [[ "$BIND_IP" != "127.0.0.1" && "$BIND_IP" != "0.0.0.0" ]]; then
  PORT_ARGS+=(-p "127.0.0.1:${PORT}:${PORT}")
fi

SPEC_ARGS=()
NEED_DFLASH=0
case "$PROFILE" in
  sglang-base)
    ;;
  sglang-nextn)
    SPEC_ARGS=(
      --speculative-algorithm NEXTN
      --speculative-num-steps "${NEXTN_STEPS:-3}"
      --speculative-eagle-topk "${NEXTN_TOPK:-1}"
      --speculative-num-draft-tokens "${NEXTN_DRAFT_TOKENS:-4}"
    )
    ;;
  sglang-dflash2)
    NEED_DFLASH=1
    SPEC_ARGS=(
      --disable-radix-cache
      --enable-custom-logit-processor
      --speculative-algorithm DFLASH
      --speculative-draft-model-path "/models/${DFLASH_SUB}"
      --speculative-dflash-block-size "${DFLASH_BLOCK_SIZE:-8}"
      --speculative-draft-kv-cache-dtype bf16
      --speculative-use-block-verification
    )
    ;;
  *)
    echo "Unknown profile: $PROFILE" >&2
    exit 64
    ;;
esac

DOCKER_CMD=(
  docker run -d
  --name "$CONTAINER_NAME"
  --gpus all --ipc=host
  --cap-drop=ALL
  --security-opt=no-new-privileges:true
  --network "$NETWORK_NAME"
  "${PORT_ARGS[@]}"
  -e HF_HUB_OFFLINE=1
  -e TRANSFORMERS_OFFLINE=1
  -e TORCHINDUCTOR_CACHE_DIR=/tmp/sgl-cache/inductor
  -e TRITON_CACHE_DIR=/tmp/sgl-cache/triton
  -e FLASHINFER_WORKSPACE_BASE=/tmp/sgl-cache/flashinfer
  -v "${MODELS_DIR}:/models:ro"
  -v "${CACHE_BASE}/sglang:/tmp/sgl-cache"
  -v "${CACHE_BASE}/sglang-root:/root/.cache/sglang"
  "$IMAGE"
  python3 -m sglang.launch_server
  --model-path "/models/${MODEL_SUB}"
  --served-model-name "$SERVED_NAME"
  --trust-remote-code
  --tp-size 1
  --host 0.0.0.0 --port "$PORT"
  --context-length "$CONTEXT_LEN"
  --mem-fraction-static "$MEM_FRACTION"
  --qsa-indexer-dtype "$QSA_INDEXER_DTYPE"
  --linear-attn-prefill-backend "$LINEAR_BACKEND"
  --linear-attn-decode-backend "$LINEAR_BACKEND"
  --mamba-ssm-dtype "$MAMBA_SSM_DTYPE"
  --reasoning-parser qwen4
  --tool-call-parser qwen4
  "${SPEC_ARGS[@]}"
  "$@"
)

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
if [[ "$NEED_DFLASH" == "1" ]]; then
  [[ -f "${MODELS_DIR}/${DFLASH_SUB}/config.json" ]] || {
    echo "Missing DFlash2 draft config: ${MODELS_DIR}/${DFLASH_SUB}/config.json" >&2
    exit 1
  }
fi

mkdir -p "${CACHE_BASE}/sglang/inductor" "${CACHE_BASE}/sglang/triton" "${CACHE_BASE}/sglang/flashinfer" "${CACHE_BASE}/sglang-root"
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
for ((i = 1; i <= 300; i++)); do
  if curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "Ready after $((i * 2))s: http://${BIND_IP}:${PORT}/v1"
    exit 0
  fi
  if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || echo false)" != "true" ]]; then
    echo "Container exited early:" >&2
    docker logs --tail 80 "$CONTAINER_NAME" >&2 || true
    exit 1
  fi
  sleep 2
done

echo "Timed out waiting for $CONTAINER_NAME" >&2
docker logs --tail 80 "$CONTAINER_NAME" >&2 || true
exit 1
