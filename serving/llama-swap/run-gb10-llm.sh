#!/usr/bin/env bash
set -euo pipefail

profile="${1:?usage: run-gb10-llm.sh <profile> <port>}"
port="${2:?usage: run-gb10-llm.sh <profile> <port>}"

setup_llama_env() {
  export LD_LIBRARY_PATH="/opt/llama-bin:/usr/local/cuda/targets/sbsa-linux/lib:${LD_LIBRARY_PATH:-}"
  export GGML_SCHED_BATCH_HOST_INPUTS=0
  export GGML_CUDA_FUSE_HC_GATE=1
  export GGML_CUDA_FUSE_HC_CONSUMER=1
  export GGML_CUDA_REUSE_Q8=1
  export GGML_CUDA_SPARK_MMQ_FUSION=1
  export GGML_CUDA_SPARK_MMQ_COMPACT_GRID=1
  export GGML_CUDA_SPARK_MMQ_TILE=64
  export GGML_CUDA_SPARK_MMQ_TILE_FUSED=64
  export GGML_CUDA_MMQ_PREC=q4
  export GGML_CUDA_CPY_F32_VEC=1
  export GGML_CUDA_SPARK_MMVQ_2W=1
  export GGML_CUDA_MOE_CONCURRENT=1
  export GGML_CUDA_FA_576_WHOLE_TILES=1
  export GGML_CUDA_PDL=1
  export GGML_CUDA_GRAPH_OPT=1
}

setup_tensorfold_env() {
  export HF_HUB_OFFLINE=1
  export HF_HOME=/hf-cache
  export CUDA_CACHE_PATH=/cache/nv
  export TENSORFOLD_NO_UPDATE_CHECK=1
  export TENSORFOLD_NO_LIVE=1
  export TENSORFOLD_MEMORY_RESERVE_GIB="${TF_RESERVE_GIB:-5}"
  export TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS=1
  export TF_FLASHNEXT_CHUNK="${TF_CHUNK:-3072}"
  export TF_FLASHNEXT_CHUNK_SOLO="${TF_CHUNK_SOLO:-8192}"
  export TF_FLASHNEXT_DRAFTS="${TF_DRAFTS:-6}"
  export TF_FLASHNEXT_DRAFTS_GREEDY="${TF_DRAFTS_GREEDY:-8}"
  export TF_FLASHNEXT_GREEDY_WIDE="${TF_GREEDY_WIDE:-8}"
  export TF_FLASHNEXT_CONFIDENCE="${TF_CONF:--0.4}"
  export TF_FLASHNEXT_SHARED_DRAFTS="${TF_SHARED_DRAFTS:-0}"
  export TF_FLASHNEXT_DRAFT_HEAD="${TF_DRAFT_HEAD:-affine4}"
  [[ -z "${TF_ATTN_LANES:-}" ]] || export TF_FLASHNEXT_ATTN_LANES="$TF_ATTN_LANES"
  [[ -z "${TF_DECODE_GRAPH:-}" ]] || export TF_FLASHNEXT_DECODE_GRAPH="$TF_DECODE_GRAPH"
  [[ -z "${TF_DRAFT_VOCAB:-}" ]] || export TF_FLASHNEXT_DRAFT_VOCAB="$TF_DRAFT_VOCAB"
  [[ -z "${TF_PLE_IO:-}" ]] || export TF_FLASHNEXT_PLE_IO="$TF_PLE_IO"
  [[ -z "${TF_TABLE_WARM:-}" ]] || export TF_FLASHNEXT_TABLE_WARM="$TF_TABLE_WARM"
  export TF_FLASHNEXT_DRAFT_EXPERTS="${TF_DRAFT_EXPERTS:-6}"
  [[ -z "${TF_THINK_EXPERTS:-}" ]] || export TF_FLASHNEXT_THINK_EXPERTS="$TF_THINK_EXPERTS"
  export TF_FLASHNEXT_MAIN_HEAD="${TF_MAIN_HEAD:-bf16}"
  export TF_FLASHNEXT_TREE_BRANCH="${TF_TREE_BRANCH:-1}"
  [[ -z "${TF_TREE_MAX_WIDTH:-}" ]] || export TF_FLASHNEXT_TREE_MAX_WIDTH="$TF_TREE_MAX_WIDTH"
  export TF_FLASHNEXT_TREE_DEPTH="${TF_TREE_DEPTH:-1}"
  export TF_FLASHNEXT_TREE_TOP1="${TF_TREE_TOP1:-0.65}"
  export TF_FLASHNEXT_TREE_TOP2="${TF_TREE_TOP2:-0.25}"
  export TF_FLASHNEXT_SAMPLED_HEADS=1
  export TF_FLASHNEXT_KEEP_LATE=1
  export TF_FLASHNEXT_SHARED_SIDE=1
  export TF_FLASHNEXT_GDN_LANES=1
  export TF_FLASHNEXT_WARM_AHEAD=1
  export TF_FLASHNEXT_PROMPT_EXPERT_TILE=2
  export TF_FLASHNEXT_PROMPT_MX128=1024
  export TF_FLASHNEXT_KV_PAGES="${TF_KV_PAGES:-64}"
  mkdir -p /cache/nv /prompt-cache/ablit /prompt-cache/ablit-a05 /prompt-cache/nvfp4
}

TF_ALLOWED_HOSTS=(--allowed-host 127.0.0.1 --allowed-host localhost)
if [[ -n "${TF_EXTRA_ALLOWED_HOSTS:-}" ]]; then
  for h in ${TF_EXTRA_ALLOWED_HOSTS//,/ }; do
    TF_ALLOWED_HOSTS+=(--allowed-host "$h")
  done
fi

FP4_REV="${FP4_REV:-b9ce18a6887e18c089fdea8509a33e63429a3300}"

case "$profile" in
  tf-ablit-bf16)
    setup_tensorfold_env
    exec /opt/tensorfold/native/bin/tensorfold-native serve \
      "${TF_ABLIT_VIEW:-/hf-cache/tensorfold-qwen38/ablit-b9ce18a6-c44f5b92}" \
      --name qwen3.8-flash-next-ablit-bf16 \
      --host 127.0.0.1 \
      --port "$port" \
      "${TF_ALLOWED_HOSTS[@]}" \
      --context 262144 \
      --parallel "${TF_PARALLEL:-4}" \
      --max-tokens 32768 \
      --kv-cache bf16 \
      --temperature "${TF_TEMP:-0.6}" \
      --top-p 0.95 \
      --top-k 20 \
      --thinking \
      --thinking-budget "${TF_THINK_BUDGET:-8192}" \
      --reasoning-effort "${TF_EFFORT:-medium}" \
      --decode-share "${TF_DECODE_SHARE:-0.5}" \
      --prompt-cache-disk /prompt-cache/ablit \
      --prompt-cache-gib "${TF_DISK_CACHE_GIB:-32}" \
      --no-update-check
    ;;
  tf-ablit-a05-bf16)
    setup_tensorfold_env
    exec /opt/tensorfold/native/bin/tensorfold-native serve \
      "${TF_ABLIT_A05_VIEW:-/hf-cache/tensorfold-qwen38/ablit-alpha05-b9ce18a6-c44f5b92}" \
      --name qwen3.8-flash-next-ablit-a05-bf16 \
      --alias Qwen3.8-Flash-Next \
      --host 127.0.0.1 \
      --port "$port" \
      "${TF_ALLOWED_HOSTS[@]}" \
      --context 262144 \
      --parallel "${TF_PARALLEL:-8}" \
      --max-tokens 32768 \
      --kv-cache bf16 \
      --temperature "${TF_TEMP:-0.6}" \
      --top-p 0.95 \
      --top-k 20 \
      --thinking \
      --thinking-budget "${TF_THINK_BUDGET:-8192}" \
      --reasoning-effort "${TF_EFFORT:-medium}" \
      --decode-share "${TF_DECODE_SHARE:-0.5}" \
      --prompt-cache-disk /prompt-cache/ablit-a05 \
      --prompt-cache-gib "${TF_DISK_CACHE_GIB:-32}" \
      --no-update-check
    ;;
  tf-nvfp4-bf16)
    setup_tensorfold_env
    exec /opt/tensorfold/native/bin/tensorfold-native serve \
      "/hf-cache/hub/models--nvidia--Qwen3.8-Flash-Next-FP4-Local/snapshots/${FP4_REV}" \
      --name qwen3.8-flash-next-nvfp4-bf16 \
      --host 127.0.0.1 \
      --port "$port" \
      "${TF_ALLOWED_HOSTS[@]}" \
      --context 262144 \
      --parallel "${TF_PARALLEL:-8}" \
      --max-tokens 32768 \
      --kv-cache bf16 \
      --temperature "${TF_TEMP:-0.6}" \
      --top-p 0.95 \
      --top-k 20 \
      --thinking \
      --thinking-budget "${TF_THINK_BUDGET:-8192}" \
      --reasoning-effort "${TF_EFFORT:-medium}" \
      --decode-share "${TF_DECODE_SHARE:-0.5}" \
      --prompt-cache-disk /prompt-cache/nvfp4 \
      --prompt-cache-gib "${TF_DISK_CACHE_GIB:-32}" \
      --no-update-check
    ;;
  huihui)
    setup_llama_env
    exec /opt/llama-bin/llama-server \
      --port "$port" \
      --host 127.0.0.1 \
      --model /models/Huihui-Qwen3.8-Flash-Next-abliterated-v2-UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
      --mmproj /models/Huihui-Qwen3.8-Flash-Next-abliterated-v2-UD-Q4_K_XL/mmproj-Qwen3.8-Flash-Next-BF16.gguf \
      --mmproj-offload \
      --image-min-tokens 1024 \
      --alias huihui-qwen3.8-flash-next-ablit-v2 \
      --ctx-size 262144 \
      --parallel 4 \
      --kv-unified \
      --n-gpu-layers 999 \
      --split-mode none \
      --override-tensor '^per_layer_token_embd\.weight$=CPU,^token_embd\.weight$=CUDA0' \
      --load-mode dio \
      --lazy-mode on \
      --no-host \
      --fit off \
      --flash-attn on \
      --batch-size 4096 \
      --ubatch-size 2048 \
      --threads "${LLAMA_THREADS:-8}" \
      --threads-batch "${LLAMA_THREADS_BATCH:-10}" \
      --cache-type-k f16 \
      --cache-type-v f16 \
      --cache-ram 4096 \
      --spec-type "${LLAMA_SPEC_TYPE:-none}" \
      --reasoning on \
      --reasoning-budget "${LLAMA_THINK_BUDGET:-2048}" \
      --reasoning-budget-message "Thinking budget reached; emitting final verified answer." \
      --n-predict 32768 \
      --temp "${LLAMA_TEMP:-0.6}" \
      --top-p 0.95 \
      --top-k 20 \
      --no-context-shift \
      --metrics \
      --jinja
    ;;
  gemma31b)
    setup_llama_env
    exec /opt/llama-bin/llama-server \
      --port "$port" \
      --host 127.0.0.1 \
      --model /models/gemma-4-31B-it-heretic-Q6_K/gemma-4-31B-it-heretic.Q6_K.gguf \
      --alias gemma-4-31b-heretic \
      --ctx-size 131072 \
      --parallel 4 \
      --kv-unified \
      --n-gpu-layers 999 \
      --split-mode none \
      --load-mode dio \
      --flash-attn on \
      --batch-size 2048 \
      --ubatch-size 1024 \
      --threads 4 \
      --threads-batch 4 \
      --cache-type-k f16 \
      --cache-type-v f16 \
      --cache-ram 4096 \
      --spec-type none \
      --reasoning on \
      --reasoning-budget "${LLAMA_THINK_BUDGET:-2048}" \
      --reasoning-budget-message "Thinking budget reached; emitting final verified answer." \
      --n-predict 16384 \
      --temp 0.6 \
      --top-p 0.95 \
      --top-k 64 \
      --min-p 0 \
      --repeat-penalty 1.0 \
      --no-context-shift \
      --metrics \
      --jinja
    ;;
  gemma26b)
    setup_llama_env
    exec /opt/llama-bin/llama-server \
      --port "$port" \
      --host 127.0.0.1 \
      --model /models/gemma-4-26B-A4B-it-SOMPOA-heresy-Q8_0/gemma-4-26B-A4B-it-SOMPOA-heresy.Q8_0.gguf \
      --mmproj /models/gemma-4-26B-A4B-it-SOMPOA-heresy-Q8_0/gemma-4-26B-A4B-it-SOMPOA-heresy.mmproj-f16.gguf \
      --mmproj-offload \
      --alias gemma-4-26b-a4b-sompoa \
      --ctx-size 131072 \
      --parallel 4 \
      --kv-unified \
      --n-gpu-layers 999 \
      --split-mode none \
      --load-mode dio \
      --flash-attn on \
      --batch-size 2048 \
      --ubatch-size 1024 \
      --threads 4 \
      --threads-batch 4 \
      --cache-type-k f16 \
      --cache-type-v f16 \
      --cache-ram 4096 \
      --spec-type none \
      --reasoning on \
      --reasoning-budget "${LLAMA_THINK_BUDGET:-2048}" \
      --reasoning-budget-message "Thinking budget reached; emitting final verified answer." \
      --n-predict 16384 \
      --temp 0.6 \
      --top-p 0.95 \
      --top-k 64 \
      --min-p 0 \
      --repeat-penalty 1.0 \
      --no-context-shift \
      --metrics \
      --jinja
    ;;
  hy4)
    setup_llama_env
    exec /opt/llama-bin/llama-server \
      --port "$port" \
      --host 127.0.0.1 \
      --model /models/hy4-flash/Hy4-flash-SPARK-4Bit-Fast.gguf \
      --mmproj /models/hy4-flash/mmproj-Hy4-flash-bf16.gguf \
      --mmproj-offload \
      --alias hy4-flash \
      --ctx-size 262144 \
      --parallel 1 \
      --n-gpu-layers 999 \
      --split-mode none \
      --override-tensor '^per_layer_token_embd\.weight$=CPU,^token_embd\.weight$=CUDA0' \
      --load-mode dio \
      --lazy-mode on \
      --no-host \
      --fit off \
      --flash-attn on \
      --batch-size 4096 \
      --ubatch-size 2048 \
      --threads 4 \
      --threads-batch 4 \
      --cache-type-k f16 \
      --cache-type-v f16 \
      --cache-ram 4096 \
      --spec-type draft-mtp \
      --spec-draft-n-max 4 \
      --spec-draft-p-min 0.75 \
      --metrics \
      --jinja
    ;;
  *)
    echo "Unknown GB10 LLM profile: $profile" >&2
    exit 64
    ;;
esac
