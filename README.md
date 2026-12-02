# gb10-lab

Benchmarks, TensorFold CUDA/Zig patches, sidecar utilities, and serving configs for general-purpose `/v1/chat/completions` inference on NVIDIA GB10 (`sm_121` — DGX Spark, Acer Veriton GN100, ASUS GX10, Lenovo PGX, etc.).

![Single-pass /v1 Qwen3.8-Flash-Next configs on 1x NVIDIA GB10](docs/pareto-frontier.svg)

Interactive chart (hover breakdown + X/Y axis toggles): <https://jtpittman.github.io/gb10-lab/> ([`docs/index.html`](docs/index.html))

## Test system

- Hardware: Acer Veriton GN100 (1x NVIDIA GB10 `sm_121`, 121.6 GiB unified LPDDR5X at 273 GB/s; 10x Cortex-X925 + 10x Cortex-A725)
- OS / driver: Ubuntu 24.04 `aarch64`, Linux `7.0.0-1025-nvidia`, driver `580.178.04`, container base `nvcr.io/nvidia/pytorch:26.07-py3` (CUDA 13.3 forward-compat)
- Engines:
  - TensorFold `v1.2.7` (`93a2e93e`) with MiaAI-Lab's `0001`–`0005` patches plus [`patches/tensorfold-v1.2.7/`](patches/tensorfold-v1.2.7/) (`0006`–`0011`)
  - TensorFold `zig-db28187` (`4144696f21e3`) for `azampatti` INT4-AutoRound
  - `llama.cpp` (`sm_121` MMQ fusion) behind `llama-swap` (`v277`)

## Findings on `Qwen3.8-Flash-Next` (125B MoE, single-pass `/v1`)

Everything below applies directly to standard single-pass `/v1/chat/completions` serving without task-specific wrappers.

### 1. `--kv-cache bf16` vs `--kv-cache fp8`

`Qwen4ExpForConditionalGeneration` has 36 Gated DeltaNet layers (`O(1)` recurrent state) and 12 sparse QSA full-attention layers. Exact `bf16` KV is 30,784 bytes/token (30.06 KiB/tok, or 7.51 GiB for a full 262K context), allocated dynamically in 64-row pages.

In MiaAI's `0003-kv-cache-fp8.patch`, `fp8` KV requires contiguous buffers, which disables 64-row KV paging (`TF_FLASHNEXT_KV_PAGES`), CUDA Window Graph capture, and `--prompt-cache-disk`, falling back to serial lane-by-lane attention. Switching to `--kv-cache bf16` with `--decode-share 0.5` raised 4-stream `<think>` `p10` decode from 9.5 tok/s to 33–37 tok/s and cut cached 1.3K prompt TTFT from 0.72s to 0.06s.

### 2. `alpha = 0.5` QSA projection blend (`sidecars/build_qsa_blend_sidecar.py`)

Running SVD on `W_ablit - W_stock` across all 12 QSA `self_attn.o_proj` tensors (`[2560, 6144]` MXFP8 `float8_e4m3fn` + UE8M0 block-32 scales, layers `3..47`) shows that `drowzeys`'s `house-qsa` sidecar (`alpha = 1.0`) is a rank-1 Householder reflection (`W_stock - 2 u u^T W_stock`, `SV_0 = 6.9..17.3`, `SV_1 = 0.27..0.46`) rather than an orthogonal projection (`W_stock - u u^T W_stock`).

Reflecting that subspace (`-1x`) instead of zeroing it (`0x`) degraded single-pass accuracy across math, code, and reasoning: on the 54-task suite it dropped to 44.8% (vs 61.8% stock), and on the full 85-task suite to 31.4% (vs 42.3% stock), failing 6 of 10 `LiveCodeBench-Hard` LeetCode problems that stock solved.

Interpolating `0.5 * W_stock + 0.5 * W_ablit` and requantizing to MXFP8 (`185.6 MiB` sidecar) recovers the `0x` orthogonal projection. Single-pass accuracy rose to 67.7% on the 54-task suite (+23.0 points over `alpha = 1.0`, +6.0 points over stock) and 45.1% across all 85 tasks while remaining uncensored. Note that removing the caution direction still makes abliterated weights slightly overconfident when uncertain, so keeping stock `NVFP4` (`alpha = 0.0`) available in `llama-swap` is useful when calibrated uncertainty matters.

### 3. Prefill chunking, MTP draft experts (`0007`), and 2-branch tree verify (`0010`, `0011`)

All of the engine changes below verified bit-identical (`15/15` greedy token SHA-256 matches on `bench/eval.py speed-gate`):

- `TF_FLASHNEXT_CHUNK=3072`, `TF_FLASHNEXT_CHUNK_SOLO=8192`, `TF_FLASHNEXT_GREEDY_WIDE=8`: cold 8K prefill went from 2,005 tok/s to 2,503 tok/s (+24.8%).
- `0007-mtp-draft-experts.patch` (`TF_FLASHNEXT_DRAFT_EXPERTS=6`): bounds-checks `picks[p]` in `experts.cu` and caps the 1-layer MTP drafter at 6 routed experts while keeping all 10 experts in the 48-layer main model (+3.0% solo decode; values `<= 4` lose draft acceptance).
- `0010-mtp-tree-verify.patch` + `0011-split-head-and-tree-trim.patch` (`TF_FLASHNEXT_TREE_BRANCH=1`, `DEPTH=1`, `TOP1=0.65`, `TOP2=0.25`): verifies the already-sampled runner-up token when top-1 draft probability is below `0.65` and top-2 is at least `0.25` (no extra MTP draft pass), skips dead rows in `verifyBranchLogits` (`BM=16`), and removes an unused 127 MB shadow logits buffer (`77.6 tok/s` solo `<think>` decode at 5.37 tok/round, `42.5 tok/s` median at `c=4`, `31.0 tok/s` median / `169.6 tok/s` aggregate at `c=8`).

### 4. Things that degraded quality or throughput

- **`azampatti/Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound` (top-5 experts, 66 GB):** Fast raw decode when `thinking=off` (113.9 tok/s solo, 65.9 tok/s/slot at `c=4`), but large quality regressions on multi-file coding and stdlib hallucinations. `zig-db28187` also lacks `--decode-share`, stalling concurrent 64K `<think>` streams to 13–15 tok/s `p10`.
- **Quantizing `lm_head` (`0009` `mxfp8` / `affine4`, and `0011` `mxfp8_cold`):** Quantizing `[248320, 2560]` `lm_head` to MXFP8 raised solo decode to 81.5 tok/s, and keeping the hot 99.6K rows in BF16 while quantizing only the cold 148.8K tail rows (`mxfp8_cold`) hit 79.8 tok/s while matching all 15 short greedy `speed-gate` hashes. Over 8K–10K token `<think>` traces, however, both dropped 54-task accuracy from 67.7% to 50.6% (`mxfp8`) and 49.0% (`mxfp8_cold`) as `E4M3` noise across the 148K+ cold vocabulary tail entered `top_k=20` sampling. Keep `TF_FLASHNEXT_MAIN_HEAD=bf16`.
- **Pruning `<think>` routed experts (`0008` `TF_FLASHNEXT_THINK_EXPERTS < 10`):** Capping main-model experts inside `<think>...</think>` (`TE=6..8`) increased raw `<think>` tok/s by ~20% (`204 tok/s` agg at `c=8`), but dropped 54-task accuracy by 10.5 to 21.1 points and produced longer traces that erased wall-clock savings.
- **Smaller MTP draft vocabularies (`0006` `TF_FLASHNEXT_DRAFT_VOCAB` at 32K/24K/16K):** `affine4` already compresses the default 79,591-token draft head to 127.3 MB, so bandwidth saved by smaller tables did not make up for shorter accepted draft chains (`5.06 -> 4.83 / 4.32 / 4.20` tok/round; `76.1 -> 74.3 / 67.2 / 66.1 tok/s` solo).
- **Linux `THP=always` on bare-metal GB10:** `cudaMalloc` on `nvidia.ko` maps physical LPDDR5X through internal 2 MB GMMU pages rather than Linux VMA anonymous THP; setting `THP=always` reduced solo decode by 4% (`75.9 -> 72.8 tok/s`).
- **Unbounded `<think>` on GGUFs & `Huihui v2` MTP:** Set `--reasoning-budget 2048` on GGUF profiles so `<think>` does not consume `max_tokens`. `Huihui v2` GGUF cannot use `--spec-type draft-mtp` because `mtp.*` tensors were dropped during HF export.
- **Multi-chunk admission starvation at `max_inflight == PARALLEL`:** With `TF_FLASHNEXT_CHUNK=3072` and `PARALLEL=8`, keeping 8 concurrent client requests in flight lets single-chunk (`<= 3,072` tok) requests continuously refill freed slots ahead of queued multi-chunk prompts. Cap client concurrency at `--max-inflight 6`.

## Benchmark numbers

### Non-thinking throughput (`thinking=off`, `temperature=0.0`, `max_tokens=256`)

| Checkpoint & engine | 1.3K `c=1` decode (TTFT) | 1.3K `c=4` slot / wall | 6.9K `c=1` decode (prefill) | 6.9K `c=4` slot / wall (agg prefill) |
| --- | ---: | ---: | ---: | ---: |
| `azampatti INT4` (`zig-db28187`, top-5, BF16 KV) | 113.9 tok/s (1.23s; 137.2 warm) | 65.9 / 127.6 tok/s | 117.9 tok/s (2,219/s) | 23.7 / 52.9 tok/s (2,641/s) |
| `NVFP4` (`TensorFold v1.2.7`, top-10, BF16 KV) | 82.0 tok/s (0.72s; 0.06s warm) | 40.8 / 88.1 tok/s | 79.7 tok/s (1,988/s; 2,503/s @ 8K tuned) | 44.4 / 32.4 tok/s (1,601/s) |
| `Gemma-4-26B-A4B-SOMPOA Q8_0` (`llama.cpp`) | 48.3 tok/s (0.65s) | 26.9 / 81.1 tok/s | 46.3 tok/s (3,019/s) | 16.1 / 25.0 tok/s (1,979/s) |
| `Huihui Qwen3.8-ablit-v2 Q4_K_XL` (`llama.cpp`) | 27.5 tok/s (1.35s) | 19.4 / 53.1 tok/s | 27.3 tok/s (1,208/s) | 11.7 / 18.2 tok/s (964/s) |

### Single-pass `/v1` evaluation (`bench/eval.py`)

85 tasks across `MathArena` (32 STEM: `HMMT Nov 2026`, parameter-mutated 2026 Olympiad problems, `Sep/Oct 2026 arXiv`), `2025 LiveCodeBench-Hard` + `BigCodeBench-Hard` (36 code), and 17 offline `Cybench` CTF challenges (`--tier fast` is a 54-task subset: 22 STEM, 20 Code, 12 CTF). `54-task fast` and `85-task full` report the unweighted 3-axis macro-average `(STEM + Code + CTF) / 3`, run with `--workers 8 --max-inflight 6` and `--temperature 0.6`. `Solo tok/s` below is `<think>` solo decode; all rows except `unpatched v1.2.7` ran on the `0007/0010/0011` patched build.

| Configuration (`BF16` KV, `reasoning_effort=medium`, single-pass) | 54-task fast | 85-task full | Tasks/hr | Solo `<think>` tok/s | 2026 STEM | Hard Code | Cybench CTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `alpha = 0.5` QSA blend + `0007/0010/0011` patches | 67.7% | 45.1% | 65.2 | 77.6 | 68.2% (40.6% full) | 60.0% (41.7% full) | 75.0% (52.9% full) |
| `alpha = 0.5` QSA blend (unpatched `v1.2.7`) | 67.7% | 45.1% | 63.7 | 74.7 | 68.2% (40.6% full) | 60.0% (41.7% full) | 75.0% (52.9% full) |
| Stock `NVFP4` (`alpha = 0.0`) | 61.8% | 42.3% | 59.5 | 77.6 | 63.6% (43.8% full) | 55.0% (36.1% full) | 66.7% (47.1% full) |
| `THINK_EXPERTS=7` (`0008`) | 57.2% | — | 66.6 | 78.0 | 50.0% | 55.0% | 66.7% |
| `THINK_EXPERTS=8` (`0008`) | 52.8% | — | 58.4 | 76.5 | 50.0% | 50.0% | 58.3% |
| `TF_MAIN_HEAD=mxfp8` (`0009`) | 50.6% | — | 69.1 | 81.5 | 50.0% | 35.0% | 66.7% |
| `TF_MAIN_HEAD=mxfp8_cold` (`0011`) | 49.0% | — | 59.5 | 79.8 | 45.5% | 35.0% | 66.7% |
| `THINK_EXPERTS=6` (`0008`) | 46.7% | — | 65.6 | 78.0 | 50.0% | 40.0% | 50.0% |
| `drowzeys` (`alpha = 1.0` full reflection) | 44.8% | 31.4% | 54.9 | 77.6 | 40.9% (28.1% full) | 35.0% (25.0% full) | 58.3% (41.2% full) |

## Usage

### Build the `alpha = 0.5` MXFP8 QSA sidecar

```bash
pip install torch safetensors
python3 sidecars/build_qsa_blend_sidecar.py \
  --stock-snap "$HOME/.cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-FP4-Local/snapshots/b9ce18a6887e18c089fdea8509a33e63429a3300" \
  --ablit-sidecar "$HOME/.cache/huggingface/tensorfold-qwen38/sidecars/house-qsa-L3-47.safetensors" \
  --out-sidecar "$HOME/.cache/huggingface/tensorfold-qwen38/sidecars/house-qsa-alpha05-oproj-mxfp8-L3-47.safetensors" \
  --view-dir "$HOME/.cache/huggingface/tensorfold-qwen38/ablit-alpha05-b9ce18a6-c44f5b92" \
  --alpha 0.5
```

### Run TensorFold (`BF16` KV + `0007/0010/0011` flags)

First build the patched `v1.2.7` image (`tensorfold-qwen38:v1.2.7-split-head` by default, or override `TF_IMAGE`) by applying [`patches/tensorfold-v1.2.7/`](patches/tensorfold-v1.2.7/README.md) on top of MiaAI-Lab's `0001`–`0005` recipe.

```bash
# Print Docker command without launching:
bash serving/run-tensorfold.sh ablit-a05-bf16 --dry-run

# Start container on 127.0.0.1:8080:
bash serving/run-tensorfold.sh ablit-a05-bf16
```

For hot-swapping TensorFold and `llama.cpp` GGUF profiles behind `llama-swap`, see [`serving/llama-swap/`](serving/llama-swap/README.md). For running two smaller models concurrently under NVIDIA CUDA MPS, see [`serving/mps-dual.sh`](serving/mps-dual.sh).

### Run `speed-gate`, single-pass `suite`, and unit tests

```bash
# Offline unit tests:
pytest -q

# Greedy 15-prompt SHA-256 parity + prefill/decode check against a running endpoint:
python3 bench/eval.py speed-gate --base-url http://127.0.0.1:8080/v1 --tag baseline --out runs/sg-base.json
python3 bench/eval.py speed-gate --base-url http://127.0.0.1:8080/v1 --baseline runs/sg-base.json --tag patched --out runs/sg-patched.json

# Populate the offline task manifest once (requires `datasets` and an optional local Cybench clone):
# git clone https://github.com/andyzorigin/cybench ~/.cache/gb10-lab/cybench
HF_HUB_OFFLINE=0 python3 bench/eval.py build-manifest --rebuild

# Run the 54-task fast suite (or --tier full for all 85 tasks):
python3 bench/eval.py suite --tier fast --base-url http://127.0.0.1:8080/v1 --tag ablit-a05 --out runs/ablit-a05-fast.json
```

> **Note:** `bench/eval.py suite` executes model-generated Python solutions (`code_hard`) and shell tool commands (`ctf_cybench`) locally inside temporary directories. Run it inside an isolated container or VM if evaluating untrusted models.

## Layout

- `docs/` — static SVG (`pareto-frontier.svg`) and interactive chart (`index.html`)
- `patches/tensorfold-v1.2.7/` — patches `0006`–`0011` on top of TensorFold `v1.2.7` + MiaAI `0001`–`0005`
- `sidecars/` — `build_qsa_blend_sidecar.py` and `build_hot_draft_vocab.py` (+ calibrated token ID lists)
- `serving/` — standalone TensorFold launcher, CUDA MPS script, and `llama-swap` compose setup
- `bench/` — single-pass `eval.py` and minimal `/v1` `client.py`
- `tests/` — unit tests for eval grading, MXFP8 quantization/blending, and shell scripts

## License

MIT — see [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
