# `llama-swap` stack for 1x NVIDIA GB10

Runs TensorFold `v1.2.7` and `llama.cpp` (`sm_121` MMQ fusion) models behind a single OpenAI-compatible `/v1` endpoint (`127.0.0.1:8080` by default) with automatic model swapping and zero-egress container isolation.

## Prerequisites

- Patched TensorFold Docker image (`GB10_LLM_IMAGE`, default `tensorfold-qwen38:v1.2.7-split-head` built with MiaAI-Lab `0001`–`0005` + [`../../patches/tensorfold-v1.2.7/`](../../patches/tensorfold-v1.2.7/README.md))
- Local `llama-swap` binary (`LLAMA_SWAP_BIN`, default `~/models/llama-swap-v277/llama-swap`)
- Local `llama.cpp` binaries (`LLAMA_BIN_DIR`, default `~/models/llama-bin`)
- Checkpoints in `HF_CACHE_DIR` (default `~/.cache/huggingface`) and GGUFs in `MODELS_DIR` (default `~/models`)

## Profiles (`llama-swap.yaml`)

- `qwen3.8-flash-next-ablit-a05-bf16` (preloaded, alias `Qwen3.8-Flash-Next`) — `alpha = 0.5` MXFP8 QSA blend, 8x 262K paged BF16 KV, `DE=6`, 2-branch tree MTP
- `qwen3.8-flash-next-nvfp4-bf16` — stock NVIDIA NVFP4, 8x 262K paged BF16 KV
- `qwen3.8-flash-next-ablit-bf16` — `drowzeys` `alpha = 1.0` sidecar, 4x 262K paged BF16 KV
- `huihui-qwen3.8-flash-next-ablit-v2` — `llama.cpp` GGUF `UD-Q4_K_XL` + BF16 mmproj vision (`--reasoning-budget 2048`)
- `gemma-4-31b-heretic`, `gemma-4-26b-a4b-sompoa`, `hy4-flash` — `llama.cpp` GGUF profiles

## Launch

```bash
cd serving/llama-swap
docker compose up -d
sudo ./enforce-egress-drop.sh br-llamacpp
curl -s http://127.0.0.1:8080/v1/models
```

Override bind address, port, UID/GID, or CPU pinning via environment variables (`GB10_BIND_IP`, `GB10_PORT`, `GB10_UID_GID`, `GB10_CPUSET`, `TF_EXTRA_ALLOWED_HOSTS`).
