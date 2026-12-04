#!/usr/bin/env bash
# Launch standalone TensorFold v1.2.7 on an isolated Docker bridge for GB10 (sm_121).
#
# Usage:
#   ./run-tensorfold.sh <profile> [--dry-run] [extra serve args...]
#
# Profiles:
#   ablit-a05-bf16   alpha=0.5 MXFP8 QSA blend + BF16 paged KV + DE=6 + 2-branch tree MTP
#   nvfp4-bf16       Stock NVFP4 + BF16 paged KV + DE=6 + 2-branch tree MTP
#   ablit-bf16       drowzeys alpha=1.0 sidecar + BF16 paged KV
#   nvfp4-fp8        Baseline FP8 KV configuration (for comparison)
#   int4-bf16        azampatti INT4-AutoRound (requires zig-db28187 image)
#   qwen27b-4bit     Qwen3.8-27B MLX-4bit + DFlash2 4-bit drafter + BF16 KV + loop-guard

set -euo pipefail

PROFILE="${1:?usage: run-tensorfold.sh <profile> [--dry-run] [extra serve args...]}"
shift
DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi

BIND_IP="${GB10_BIND_IP:-127.0.0.1}"
PORT="${PORT:-8080}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen38-flash-next}"
NETWORK_NAME="tf_isolated"
BRIDGE_NAME="br-tensorfold"
IMAGE="${TF_IMAGE:-tensorfold-qwen38:v1.2.7-split-head}"
CPUSET="${TF_CPUSET:-5-9,15-19}"

HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
KERNEL_CACHE_BASE="${KERNEL_CACHE_BASE:-$HOME/.cache/tensorfold-qwen38}"
PROMPT_DISK_CACHE="${PROMPT_DISK_CACHE:-$HOME/.cache/tensorfold-qwen38/prompt-disk-cache}"

FP4_REV="${FP4_REV:-b9ce18a6887e18c089fdea8509a33e63429a3300}"
ABLIT_A05_SUB="${ABLIT_A05_SUB:-tensorfold-qwen38/ablit-alpha05-b9ce18a6-c44f5b92}"
ABLIT_SUB="${ABLIT_SUB:-tensorfold-qwen38/ablit-b9ce18a6-c44f5b92}"

PARALLEL="${PARALLEL:-8}"
CONTEXT="${CONTEXT:-262144}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
KV_DTYPE="bf16"
VISION="0"
TEMP="${TEMP:-0.6}"
REASONING_EFFORT="${REASONING_EFFORT:-medium}"
TF_CHUNK="${TF_CHUNK:-3072}"
TF_CHUNK_SOLO="${TF_CHUNK_SOLO:-8192}"
TF_DRAFTS="${TF_DRAFTS:-6}"
TF_DRAFTS_GREEDY="${TF_DRAFTS_GREEDY:-8}"
TF_GREEDY_WIDE="${TF_GREEDY_WIDE:-8}"
TF_DRAFT_EXPERTS="${TF_DRAFT_EXPERTS:-6}"
TF_TREE_BRANCH="${TF_TREE_BRANCH:-1}"
TF_TREE_DEPTH="${TF_TREE_DEPTH:-1}"
TF_TREE_TOP1="${TF_TREE_TOP1:-0.65}"
TF_TREE_TOP2="${TF_TREE_TOP2:-0.25}"
TF_CONF="${TF_CONF:--0.4}"
TF_KV_PAGES="${TF_KV_PAGES:-64}"
RESERVE_GIB="${RESERVE_GIB:-5}"
USE_DECODE_SHARE=1
USE_DISK_CACHE=1

case "$PROFILE" in
  ablit-a05-bf16)
    MODEL_SUB="${ABLIT_A05_SUB}"
    SERVED_NAME="qwen3.8-flash-next-ablit-a05-bf16"
    ;;
  nvfp4-bf16)
    MODEL_SUB="hub/models--nvidia--Qwen3.8-Flash-Next-FP4-Local/snapshots/${FP4_REV}"
    SERVED_NAME="qwen3.8-flash-next-nvfp4-bf16"
    ;;
  ablit-bf16)
    MODEL_SUB="${ABLIT_SUB}"
    SERVED_NAME="qwen3.8-flash-next-ablit-bf16"
    PARALLEL="${PARALLEL_ABLIT:-4}"
    ;;
  nvfp4-fp8)
    MODEL_SUB="hub/models--nvidia--Qwen3.8-Flash-Next-FP4-Local/snapshots/${FP4_REV}"
    SERVED_NAME="Qwen3.8-Flash-Next"
    KV_DTYPE="fp8"
    VISION="1"
    TEMP="1.0"
    TF_CHUNK="3072"
    TF_KV_PAGES=""
    RESERVE_GIB="9"
    USE_DECODE_SHARE=0
    USE_DISK_CACHE=0
    REASONING_EFFORT=""
    ;;
  int4-bf16)
    INT4_DIR="$HF_CACHE/hub/models--azampatti--Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound"
    INT4_REV="$(cat "$INT4_DIR/refs/main" 2>/dev/null || ls -1 "$INT4_DIR/snapshots" 2>/dev/null | head -1 || echo missing)"
    MODEL_SUB="hub/models--azampatti--Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound/snapshots/${INT4_REV}"
    SERVED_NAME="Qwen3.8-Flash-Next-INT4"
    IMAGE="${TF_INT4_IMAGE:-tensorfold-qwen38:zig-db28187}"
    KV_FLAG="--kv-dtype"
    USE_DECODE_SHARE=0
    USE_DISK_CACHE=0
    RAM_PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-16}"
    ;;
  qwen27b-4bit)
    Q27_DIR="$HF_CACHE/hub/models--TensorFold--Qwen3.8-27B-MLX-4bit"
    Q27_REV="$(cat "$Q27_DIR/refs/main" 2>/dev/null || ls -1 "$Q27_DIR/snapshots" 2>/dev/null | head -1 || echo main)"
    DF2_DIR="$HF_CACHE/hub/models--z-lab--Qwen3.8-27B-DFlash2"
    DF2_REV="$(cat "$DF2_DIR/refs/main" 2>/dev/null || ls -1 "$DF2_DIR/snapshots" 2>/dev/null | head -1 || echo main)"
    MODEL_SUB="hub/models--TensorFold--Qwen3.8-27B-MLX-4bit/snapshots/${Q27_REV}"
    DRAFTER_SUB="hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/${DF2_REV}"
    SERVED_NAME="Qwen3.8-27B"
    ALIAS_NAME="Qwen3.8-27B"
    CONTEXT="${CONTEXT_Q27:-131072}"
    MAX_TOKENS="${MAX_TOKENS_Q27:-16384}"
    USE_DISK_CACHE=0
    USE_LOOP_GUARD=1
    ;;
  *)
    echo "Unknown profile: $PROFILE" >&2
    exit 64
    ;;
esac

SERVE_ARGS=(
  serve "/hf-cache/${MODEL_SUB}"
  --name "$SERVED_NAME"
  --alias "${ALIAS_NAME:-Qwen3.8-Flash-Next}"
  --host 0.0.0.0
  --port "$PORT"
  --context "$CONTEXT"
  --parallel "$PARALLEL"
  --max-tokens "$MAX_TOKENS"
  "${KV_FLAG:---kv-cache}" "$KV_DTYPE"
  --temperature "$TEMP"
  --top-p 0.95
  --top-k 20
  --thinking
  --no-update-check
)

[[ -z "${DRAFTER_SUB:-}" ]] || SERVE_ARGS+=(--drafter "/hf-cache/${DRAFTER_SUB}" --drafter-bits "${DRAFTER_BITS:-4}")
[[ "${USE_LOOP_GUARD:-0}" != "1" ]] || SERVE_ARGS+=(--loop-guard)

[[ -z "${RAM_PROMPT_CACHE_GIB:-}" ]] || SERVE_ARGS+=(--prompt-cache-gib "$RAM_PROMPT_CACHE_GIB")
[[ "$USE_DECODE_SHARE" != "1" ]] || SERVE_ARGS+=(--decode-share "${DECODE_SHARE:-0.5}")
[[ "$USE_DISK_CACHE" != "1" ]] || SERVE_ARGS+=(--prompt-cache-disk /prompt-cache --prompt-cache-gib "${PROMPT_CACHE_DISK_GIB:-32}")
[[ -z "$REASONING_EFFORT" ]] || SERVE_ARGS+=(--reasoning-effort "$REASONING_EFFORT")
if [[ -n "${THINKING_BUDGET:-8192}" && "${THINKING_BUDGET:-8192}" != "0" ]]; then
  SERVE_ARGS+=(--thinking-budget "${THINKING_BUDGET:-8192}")
fi
[[ "$VISION" != "1" ]] || SERVE_ARGS+=(--vision --vision-max-images 16 --vision-image-tokens 4096)
SERVE_ARGS+=("$@")

ENV_FLAGS=(
  -e HF_HUB_OFFLINE=1
  -e TENSORFOLD_NO_UPDATE_CHECK=1
  -e TENSORFOLD_NO_LIVE=1
  -e TENSORFOLD_MEMORY_RESERVE_GIB="$RESERVE_GIB"
  -e TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS=1
  -e TF_FLASHNEXT_CHUNK="$TF_CHUNK"
  -e TF_FLASHNEXT_CHUNK_SOLO="$TF_CHUNK_SOLO"
  -e TF_FLASHNEXT_DRAFTS="$TF_DRAFTS"
  -e TF_FLASHNEXT_DRAFTS_GREEDY="$TF_DRAFTS_GREEDY"
  -e TF_FLASHNEXT_GREEDY_WIDE="$TF_GREEDY_WIDE"
  -e TF_FLASHNEXT_DRAFT_EXPERTS="$TF_DRAFT_EXPERTS"
  -e TF_FLASHNEXT_TREE_BRANCH="$TF_TREE_BRANCH"
  -e TF_FLASHNEXT_TREE_DEPTH="$TF_TREE_DEPTH"
  -e TF_FLASHNEXT_TREE_TOP1="$TF_TREE_TOP1"
  -e TF_FLASHNEXT_TREE_TOP2="$TF_TREE_TOP2"
  -e TF_FLASHNEXT_MAIN_HEAD="${TF_MAIN_HEAD:-bf16}"
  -e TF_FLASHNEXT_CONFIDENCE="$TF_CONF"
  -e TF_FLASHNEXT_SHARED_DRAFTS=0
  -e TF_FLASHNEXT_DRAFT_HEAD="${TF_DRAFT_HEAD:-affine4}"
  -e TF_FLASHNEXT_SAMPLED_HEADS=1
  -e TF_FLASHNEXT_KEEP_LATE=1
  -e TF_FLASHNEXT_SHARED_SIDE=1
  -e TF_FLASHNEXT_GDN_LANES=1
  -e TF_FLASHNEXT_WARM_AHEAD=1
  -e TF_FLASHNEXT_PROMPT_EXPERT_TILE=2
  -e TF_FLASHNEXT_PROMPT_MX128=1024
)
[[ -z "$TF_KV_PAGES" ]] || ENV_FLAGS+=(-e TF_FLASHNEXT_KV_PAGES="$TF_KV_PAGES")
if [[ "$PROFILE" == "int4-bf16" ]]; then
  ENV_FLAGS+=(
    -e TENSORFOLD_CUDA_KERNELS=/opt/tensorfold/share/tensorfold/cuda/sm121
    -e TF_FLASHNEXT_DEPTH="${TF_DEPTH:-15}"
    -e TF_FLASHNEXT_PRODUCT_STREAMS=2
    -e TF_FLASHNEXT_PREFILL_TAIL=512
    -e TF_FLASHNEXT_YARN=0
  )
fi

KCACHE="$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$IMAGE" 2>/dev/null || true)"
[[ -n "$KCACHE" ]] || KCACHE="kernels"
KERNEL_CACHE="${KERNEL_CACHE_BASE}/${KCACHE}"

PORT_ARGS=(-p "${BIND_IP}:${PORT}:${PORT}")
if [[ "$BIND_IP" != "127.0.0.1" && "$BIND_IP" != "0.0.0.0" ]]; then
  PORT_ARGS+=(-p "127.0.0.1:${PORT}:${PORT}")
fi

DOCKER_CMD=(
  docker run -d
  --name "$CONTAINER_NAME"
  --gpus all
  --cpuset-cpus="$CPUSET"
  --cap-drop=ALL
  --security-opt=no-new-privileges:true
  --shm-size=16g
  --ulimit memlock=-1
  --ulimit stack=67108864
  --network "$NETWORK_NAME"
  "${PORT_ARGS[@]}"
  "${ENV_FLAGS[@]}"
  -v "${HF_CACHE}:/hf-cache:ro"
  -v "${KERNEL_CACHE}:/cache"
  -v "${PROMPT_DISK_CACHE}:/prompt-cache"
  "$IMAGE"
  tensorfold-native "${SERVE_ARGS[@]}"
)

if [[ "$DRY_RUN" == "1" ]]; then
  printf '[dry-run] profile=%s\n  ' "$PROFILE"
  printf '%q ' "${DOCKER_CMD[@]}"
  echo
  exit 0
fi

[[ -f "${HF_CACHE}/${MODEL_SUB}/config.json" ]] || {
  echo "Missing checkpoint config: ${HF_CACHE}/${MODEL_SUB}/config.json" >&2
  exit 1
}

mkdir -p "$KERNEL_CACHE" "$PROMPT_DISK_CACHE"
chmod 0777 "$PROMPT_DISK_CACHE" "$KERNEL_CACHE" 2>/dev/null || true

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
    docker logs --tail 60 "$CONTAINER_NAME" >&2 || true
    exit 1
  fi
  sleep 2
done

echo "Timed out waiting for $CONTAINER_NAME" >&2
exit 1
