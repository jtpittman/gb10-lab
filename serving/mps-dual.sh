#!/usr/bin/env bash
# Run two co-resident inference containers on a single GB10 under NVIDIA CUDA MPS
# (default 70% / 30% active thread split, disjoint Cortex-X925 cores).
#
# Note on CUDA Forward Compatibility:
#   Containers running CUDA 13.3 forward-compat (e.g., nvcr.io/nvidia/pytorch:26.07-py3
#   on a 580.x CUDA 13.0 host driver) cannot speak to the older host MPS RPC daemon
#   (CUDA_ERROR_MPS_RPC_FAILURE / status 806). Set NO_MPS=1 to run time-sliced
#   co-residency until the host driver matches the container CUDA major/minor.
#
# Usage:
#   ./mps-dual.sh start [gemma26b|qwen27b|gemma31b] [inkling-unc|inkling|qwen27b] [--dry-run]
#   NO_MPS=1 ./mps-dual.sh start qwen27b inkling [--dry-run]
#   ./mps-dual.sh stop

set -euo pipefail

ACTION="${1:?usage: mps-dual.sh <start|stop|status> [primary_kind] [peer_kind] [--dry-run]}"
shift || true

MPS_PIPE_DIR="/tmp/nvidia-mps"
MPS_LOG_DIR="/tmp/nvidia-mps-log"
NETWORK_NAME="mps_dual_isolated"
BRIDGE_NAME="br-mps-dual"
BIND_IP="${GB10_BIND_IP:-127.0.0.1}"

stop_mps() {
  docker rm -f mps-primary mps-secondary >/dev/null 2>&1 || true
  if pgrep -f nvidia-cuda-mps-control >/dev/null 2>&1; then
    echo quit | CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE_DIR" nvidia-cuda-mps-control || true
  fi
}

if [[ "$ACTION" == "stop" ]]; then
  stop_mps
  exit 0
fi

if [[ "$ACTION" == "status" ]]; then
  pgrep -af nvidia-cuda-mps || echo "MPS daemon not running"
  docker ps --filter "name=mps-"
  exit 0
fi

PRIMARY_KIND="${1:-gemma26b}"
PEER_KIND="${2:-inkling-unc}"
DRY_RUN=0
if [[ "${3:-}" == "--dry-run" || "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

PRIMARY_MPS_PCT="${PRIMARY_MPS_PCT:-70}"
PEER_MPS_PCT="${PEER_MPS_PCT:-30}"
NO_MPS="${NO_MPS:-0}"
PRIMARY_PORT="${PRIMARY_PORT:-8080}"
PEER_PORT="${PEER_PORT:-8000}"

PRI_MPS_ARGS=()
PEER_MPS_ARGS=()
if [[ "$NO_MPS" != "1" ]]; then
  PRI_MPS_ARGS=(
    -e CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE_DIR"
    -e CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="$PRIMARY_MPS_PCT"
    -v "${MPS_PIPE_DIR}:${MPS_PIPE_DIR}"
  )
  PEER_MPS_ARGS=(
    -e CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE_DIR"
    -e CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="$PEER_MPS_PCT"
    -v "${MPS_PIPE_DIR}:${MPS_PIPE_DIR}"
  )
fi

HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
LLAMA_BIN_DIR="${LLAMA_BIN_DIR:-$HOME/models/llama-bin}"

PRI_PORTS=(-p "${BIND_IP}:${PRIMARY_PORT}:${PRIMARY_PORT}")
PEER_PORTS=(-p "${BIND_IP}:${PEER_PORT}:${PEER_PORT}")
if [[ "$BIND_IP" != "127.0.0.1" && "$BIND_IP" != "0.0.0.0" ]]; then
  PRI_PORTS+=(-p "127.0.0.1:${PRIMARY_PORT}:${PRIMARY_PORT}")
  PEER_PORTS+=(-p "127.0.0.1:${PEER_PORT}:${PEER_PORT}")
fi

case "$PRIMARY_KIND" in
  gemma26b)
    PRI_CMD=(
      docker run -d --name mps-primary
      --gpus all --ipc=host
      --user 1000:1000
      --cpuset-cpus="5-7,15-17"
      --cap-drop=ALL --security-opt=no-new-privileges:true
      --network "$NETWORK_NAME"
      "${PRI_PORTS[@]}"
      -e HOME=/tmp
      -e LD_LIBRARY_PATH=/opt/llama-bin:/usr/local/cuda/targets/sbsa-linux/lib
      -e CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE_DIR"
      -e CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="$PRIMARY_MPS_PCT"
      -e GGML_CUDA_MOE_CONCURRENT=1
      -e GGML_CUDA_PDL=1
      -e GGML_CUDA_GRAPH_OPT=1
      -v "${MPS_PIPE_DIR}:${MPS_PIPE_DIR}"
      -v "${LLAMA_BIN_DIR}:/opt/llama-bin:ro"
      -v "${MODELS_DIR}:/models:ro"
      nvcr.io/nvidia/pytorch:26.07-py3
      /opt/llama-bin/llama-server
      --host 0.0.0.0 --port "$PRIMARY_PORT"
      --model /models/gemma-4-26B-A4B-it-SOMPOA-heresy-Q8_0/gemma-4-26B-A4B-it-SOMPOA-heresy.Q8_0.gguf
      --alias gemma-4-26b-a4b-sompoa
      --ctx-size 131072 --parallel 4 --kv-unified
      --n-gpu-layers 999 --flash-attn on
      --batch-size 2048 --ubatch-size 1024
      --threads 6 --threads-batch 6
      --cache-type-k f16 --cache-type-v f16
      --reasoning on --reasoning-budget 2048
      --reasoning-budget-message "Thinking budget reached; emitting final verified answer."
      --temp 0.6 --top-p 0.95 --top-k 64 --jinja
    )
    ;;
  gemma31b)
    PRI_CMD=(
      docker run -d --name mps-primary
      --gpus all --ipc=host
      --user 1000:1000
      --cpuset-cpus="5-7,15-17"
      --cap-drop=ALL --security-opt=no-new-privileges:true
      --network "$NETWORK_NAME"
      "${PRI_PORTS[@]}"
      -e HOME=/tmp
      -e LD_LIBRARY_PATH=/opt/llama-bin:/usr/local/cuda/targets/sbsa-linux/lib
      -e CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE_DIR"
      -e CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="$PRIMARY_MPS_PCT"
      -e GGML_CUDA_PDL=1
      -e GGML_CUDA_GRAPH_OPT=1
      -v "${MPS_PIPE_DIR}:${MPS_PIPE_DIR}"
      -v "${LLAMA_BIN_DIR}:/opt/llama-bin:ro"
      -v "${MODELS_DIR}:/models:ro"
      nvcr.io/nvidia/pytorch:26.07-py3
      /opt/llama-bin/llama-server
      --host 0.0.0.0 --port "$PRIMARY_PORT"
      --model /models/gemma-4-31B-it-heretic-Q6_K/gemma-4-31B-it-heretic.Q6_K.gguf
      --alias gemma-4-31b-heretic
      --ctx-size 131072 --parallel 4 --kv-unified
      --n-gpu-layers 999 --flash-attn on
      --batch-size 2048 --ubatch-size 1024
      --threads 6 --threads-batch 6
      --cache-type-k f16 --cache-type-v f16
      --reasoning on --reasoning-budget 2048
      --reasoning-budget-message "Thinking budget reached; emitting final verified answer."
      --temp 0.6 --top-p 0.95 --top-k 64 --jinja
    )
    ;;
  qwen27b)
    Q27_DIR="$HF_CACHE/hub/models--TensorFold--Qwen3.8-27B-MLX-4bit"
    Q27_REV="$(cat "$Q27_DIR/refs/main" 2>/dev/null || ls -1 "$Q27_DIR/snapshots" 2>/dev/null | head -1 || echo main)"
    DF2_DIR="$HF_CACHE/hub/models--z-lab--Qwen3.8-27B-DFlash2"
    DF2_REV="$(cat "$DF2_DIR/refs/main" 2>/dev/null || ls -1 "$DF2_DIR/snapshots" 2>/dev/null | head -1 || echo main)"
    PRI_CMD=(
      docker run -d --name mps-primary
      --gpus all --ipc=host
      --cpuset-cpus="5-7,15-17"
      --cap-drop=ALL --security-opt=no-new-privileges:true
      --network "$NETWORK_NAME"
      "${PRI_PORTS[@]}"
      -e HF_HUB_OFFLINE=1
      -e TENSORFOLD_NO_UPDATE_CHECK=1
      -e TENSORFOLD_NO_LIVE=1
      -e TENSORFOLD_MEMORY_RESERVE_GIB="${Q27_RESERVE_GIB:-55}"
      "${PRI_MPS_ARGS[@]}"
      -v "${HF_CACHE}:/root/.cache/huggingface:ro"
      -v "$HOME/.cache/tensorfold-q27:/cache"
      "${TF_IMAGE:-tensorfold-qwen38:v1.2.7-split-head}"
      tensorfold-native serve "/root/.cache/huggingface/hub/models--TensorFold--Qwen3.8-27B-MLX-4bit/snapshots/${Q27_REV}"
      --name Qwen3.8-27B --host 0.0.0.0 --port "$PRIMARY_PORT"
      --context 65536 --parallel 4 --max-tokens 16384
      --kv-cache bf16 --temperature 0.6 --top-p 0.95 --top-k 20
      --drafter "/root/.cache/huggingface/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/${DF2_REV}"
      --drafter-bits 4 --loop-guard
      --thinking --thinking-budget 8192 --reasoning-effort medium --decode-share 0.5 --no-update-check
    )
    ;;
  *)
    echo "Unknown PRIMARY_KIND: $PRIMARY_KIND" >&2
    exit 64
    ;;
esac

case "$PEER_KIND" in
  inkling-unc|inkling)
    if [[ "$PEER_KIND" == "inkling-unc" ]]; then
      INK_PATH="/models/Inkling-2-Mini-OpenUncensored"
      PEER_LABEL="Inkling-2-Mini-OpenUncensored"
    else
      INK_PATH="/models/Inkling-2-Mini"
      PEER_LABEL="Inkling-2-Mini"
    fi
    VLLM_EXTRA_FLAGS=()
    [[ "${VLLM_EAGER:-0}" != "1" ]] || VLLM_EXTRA_FLAGS+=(--enforce-eager)
    PEER_CMD=(
      docker run -d --name mps-secondary
      --gpus all --ipc=host
      --cpuset-cpus="8-9,18-19"
      --cap-drop=ALL --security-opt=no-new-privileges:true
      --network "$NETWORK_NAME"
      "${PEER_PORTS[@]}"
      -e HF_HUB_OFFLINE=1
      -e TORCHINDUCTOR_CACHE_DIR=/root/.cache/vllm/inductor
      -e TRITON_CACHE_DIR=/root/.cache/vllm/triton
      "${PEER_MPS_ARGS[@]}"
      -v "${MODELS_DIR}:/models:ro"
      -v "$HOME/.cache/vllm-mps:/root/.cache/vllm"
      vllm/vllm-openai:nightly "$INK_PATH"
      --served-model-name "$PEER_LABEL"
      --host 0.0.0.0 --port "$PEER_PORT"
      --tensor-parallel-size 1
      --max-model-len 65536
      --max-num-seqs 4
      --gpu-memory-utilization 0.30
      --reasoning-parser inkling
      --enable-auto-tool-choice --tool-call-parser inkling
      --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
      "${VLLM_EXTRA_FLAGS[@]}"
    )
    ;;
  qwen27b)
    PEER_LABEL="Qwen3.8-27B"
    Q27_DIR="$HF_CACHE/hub/models--TensorFold--Qwen3.8-27B-MLX-4bit"
    Q27_REV="$(cat "$Q27_DIR/refs/main" 2>/dev/null || ls -1 "$Q27_DIR/snapshots" 2>/dev/null | head -1 || echo main)"
    PEER_CMD=(
      docker run -d --name mps-secondary
      --gpus all --ipc=host
      --cpuset-cpus="8-9,18-19"
      --cap-drop=ALL --security-opt=no-new-privileges:true
      --network "$NETWORK_NAME"
      "${PEER_PORTS[@]}"
      -e HF_HUB_OFFLINE=1
      -e TENSORFOLD_NO_UPDATE_CHECK=1
      -e TENSORFOLD_MEMORY_RESERVE_GIB=75
      -e CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE_DIR"
      -e CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="$PEER_MPS_PCT"
      -v "${MPS_PIPE_DIR}:${MPS_PIPE_DIR}"
      -v "${HF_CACHE}:/root/.cache/huggingface:ro"
      -v "$HOME/.cache/tensorfold-q27:/cache"
      "${TF_IMAGE:-tensorfold-qwen38:v1.2.7-split-head}"
      tensorfold-native serve "/root/.cache/huggingface/hub/models--TensorFold--Qwen3.8-27B-MLX-4bit/snapshots/${Q27_REV}"
      --name Qwen3.8-27B --host 0.0.0.0 --port "$PEER_PORT"
      --context 131072 --parallel 4 --max-tokens 16384
      --temperature 0.6 --thinking --thinking-budget 2048 --decode-share 0.5 --no-update-check
    )
    ;;
  *)
    echo "Unknown PEER_KIND: $PEER_KIND (expected inkling-unc, inkling, or qwen27b)" >&2
    exit 64
    ;;
esac

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[dry-run] MPS (${PRIMARY_MPS_PCT}% / ${PEER_MPS_PCT}%)"
  printf '  PRIMARY:   '; printf '%q ' "${PRI_CMD[@]}"; echo
  printf '  SECONDARY: '; printf '%q ' "${PEER_CMD[@]}"; echo
  exit 0
fi

mkdir -p "$MPS_PIPE_DIR" "$MPS_LOG_DIR" "$HOME/.cache/vllm-mps" "$HOME/.cache/tensorfold-q27"
chmod 0777 "$MPS_PIPE_DIR" "$MPS_LOG_DIR" "$HOME/.cache/vllm-mps" "$HOME/.cache/tensorfold-q27"
stop_mps

if [[ "$NO_MPS" != "1" ]]; then
  CUDA_VISIBLE_DEVICES=0 CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE_DIR" CUDA_MPS_LOG_DIRECTORY="$MPS_LOG_DIR" \
    nvidia-cuda-mps-control -d
fi

if ! docker network inspect "$NETWORK_NAME" >/dev/null 2>&1; then
  docker network create \
    --driver bridge \
    --opt "com.docker.network.bridge.name=${BRIDGE_NAME}" \
    "$NETWORK_NAME" >/dev/null
fi
sudo "$(dirname "$(readlink -f "$0")")/enforce-egress-drop.sh" "$BRIDGE_NAME"

"${PRI_CMD[@]}" >/dev/null
"${PEER_CMD[@]}" >/dev/null

echo "Started MPS containers:"
echo "  Primary   (${PRIMARY_MPS_PCT}% SMs): http://${BIND_IP}:${PRIMARY_PORT}/v1 ($PRIMARY_KIND)"
echo "  Secondary (${PEER_MPS_PCT}% SMs): http://${BIND_IP}:${PEER_PORT}/v1 ($PEER_LABEL)"
