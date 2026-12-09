# gb10-lab

Benchmarks, TensorFold CUDA/Zig patches, sidecar utilities, and serving configs for general-purpose `/v1/chat/completions` inference on NVIDIA GB10 (`sm_121` — DGX Spark, Acer Veriton GN100, ASUS GX10, Lenovo PGX, etc.).

![Single-pass /v1 Pareto frontier on 1x NVIDIA GB10](docs/pareto-frontier.svg)

Interactive charts (hover breakdown + X/Y axis toggles):
- **1× GB10 (`121 GiB`):** <https://jtpittman.github.io/gb10-lab/> ([`docs/index.html`](docs/index.html))
- **2× GB10 `TP=2` (`243 GiB`):** <https://jtpittman.github.io/gb10-lab/2x-gb10.html> ([`docs/2x-gb10.html`](docs/2x-gb10.html))
- **Test-Time Compute & Harness (Self-MoA + Pi setup):** <https://jtpittman.github.io/gb10-lab/ttc-harness.html> ([`docs/ttc-harness.html`](docs/ttc-harness.html))

## Test system

- Hardware: Acer Veriton GN100 (1x NVIDIA GB10 `sm_121`, 121.6 GiB unified LPDDR5X at 273 GB/s; 10x Cortex-X925 + 10x Cortex-A725)
- OS / driver: Ubuntu 24.04 `aarch64`, Linux `7.0.0-1025-nvidia`, driver `580.178.04` / `580.196.07`, container base `nvcr.io/nvidia/pytorch:26.07-py3` (CUDA 13.3 forward-compat)
- Engines:
  - TensorFold `v1.2.7` (`93a2e93e`) with MiaAI-Lab's `0001`–`0005` patches plus [`patches/tensorfold-v1.2.7/`](patches/tensorfold-v1.2.7/) (`0006`–`0011`)
  - TensorFold `zig-db28187` (`4144696f21e3`) for `azampatti` INT4-AutoRound
  - `vllm/vllm-openai:nightly` (`dspark` speculative decoding) and `lmsysorg/sglang:inkling-2-mini` (`DSPARK` + `mxfp8` draft head) for `Inkling-2-Mini`
  - `lmsysorg/sglang` (`0.5.24.dev1`, FlashInfer GDN + `DFLASH` / `NEXTN`) for `Qwen4-35B-A3B-NVFP4`
  - `llama.cpp` (`sm_121` MMQ fusion) behind `llama-swap` (`v277`)

## Findings on `Qwen3.8-Flash-Next` (125B MoE, single-pass `/v1`)

Everything in this section applies directly to standard single-pass `/v1/chat/completions` serving without task-specific wrappers.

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

### 4. Things that degraded quality or throughput on `Qwen3.8-Flash-Next`

- **`azampatti/Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound` (top-5 experts, 66 GB):** Fast raw decode when `thinking=off` (113.9 tok/s solo, 65.9 tok/s/slot at `c=4`), but large quality regressions on multi-file coding and stdlib hallucinations. `zig-db28187` also lacks `--decode-share`, stalling concurrent 64K `<think>` streams to 13–15 tok/s `p10`.
- **Quantizing `lm_head` (`0009` `mxfp8` / `affine4`, and `0011` `mxfp8_cold`):** Quantizing `[248320, 2560]` `lm_head` to MXFP8 raised solo decode to 81.5 tok/s, and keeping the hot 99.6K rows in BF16 while quantizing only the cold 148.8K tail rows (`mxfp8_cold`) hit 79.8 tok/s while matching all 15 short greedy `speed-gate` hashes. Over 8K–10K token `<think>` traces, however, both dropped 54-task accuracy from 67.7% to 50.6% (`mxfp8`) and 49.0% (`mxfp8_cold`) as `E4M3` noise across the 148K+ cold vocabulary tail entered `top_k=20` sampling. Keep `TF_FLASHNEXT_MAIN_HEAD=bf16`.
- **Pruning `<think>` routed experts (`0008` `TF_FLASHNEXT_THINK_EXPERTS < 10`):** Capping main-model experts inside `<think>...</think>` (`TE=6..8`) increased raw `<think>` tok/s by ~20% (`204 tok/s` agg at `c=8`), but dropped 54-task accuracy by 10.5 to 21.1 points and produced longer traces that erased wall-clock savings.
- **Smaller MTP draft vocabularies (`0006` `TF_FLASHNEXT_DRAFT_VOCAB` at 32K/24K/16K):** `affine4` already compresses the default 79,591-token draft head to 127.3 MB, so bandwidth saved by smaller tables did not make up for shorter accepted draft chains (`5.06 -> 4.83 / 4.32 / 4.20` tok/round; `76.1 -> 74.3 / 67.2 / 66.1 tok/s` solo).
- **Linux `THP=always` on bare-metal GB10:** `cudaMalloc` on `nvidia.ko` maps physical LPDDR5X through internal 2 MB GMMU pages rather than Linux VMA anonymous THP; setting `THP=always` reduced solo decode by 4% (`75.9 -> 72.8 tok/s`).
- **Unbounded `<think>` on GGUFs & `Huihui v2` MTP:** Set `--reasoning-budget 2048` on GGUF profiles so `<think>` does not consume `max_tokens`. `Huihui v2` GGUF cannot use `--spec-type draft-mtp` because `mtp.*` tensors were dropped during HF export.
- **Multi-chunk admission starvation at `max_inflight == PARALLEL`:** With `TF_FLASHNEXT_CHUNK=3072` and `PARALLEL=8`, keeping 8 concurrent client requests in flight lets single-chunk (`<= 3,072` tok) requests continuously refill freed slots ahead of queued multi-chunk prompts. Cap client concurrency at `--max-inflight 6`.

## Findings on `Inkling-2-Mini` (26.4B Looped MoE, 19 GB) & `Qwen3.8-27B` Dense

### 5. `Inkling-2-Mini`: Engine shootout (`vLLM` vs `SGLang`), `DSPARK`, and reasoning-effort tuning

- **DSpark speculative decoding (`K=7` mandatory):** Enabling the bundled 3-layer DSpark MTP drafter delivers a **`1.51×–1.88×` speedup** on GB10 (`36.9 -> 55.6 tok/s` solo and `74.0 -> 134.7 tok/s` `c=4` agg on SGLang; `31.4 -> 59.1 tok/s` solo and `73.8 -> 121.8 tok/s` `c=4` agg on vLLM). Both engines strictly require the checkpoint's native `block_size=7` (`K=3` and `K=5` fail engine initialization on both).
- **`SGLang` vs `vLLM` tradeoff:**
  - `lmsysorg/sglang:inkling-2-mini` (`--speculative-algorithm DSPARK --speculative-dspark-block-size 7 --speculative-dspark-lm-head-dtype mxfp8`, `BF16` KV) wins cold 8K prefill (**`3,150 tok/s`**, `+27%` over vLLM and `+26%` over Flash-Next) and `c=4` `p10` (`39.4 tok/s`), with radix prefix caching speeding up multi-turn CTF. Note that `--kv-cache-dtype fp8_e4m3` fails on SM121 FA4 (`q.dtype torch.bfloat16 != k.dtype torch.float8_e4m3fn`).
  - `vllm/vllm-openai:nightly` (`dspark` `K=7` `probabilistic`) wins solo decode (**`59.1 tok/s`**), boots `2.6×` faster (`140s` vs `368s`), and supports `--kv-cache-dtype fp8` (**`195.8 tok/s` wall agg at `c=8`**, `30.9 tok/s` median). Disabling CUDA graphs (`--enforce-eager`) hurts `c=4` `p10` (`33.7` vs `36.3 tok/s`), and `--max-num-batched-tokens 4096` cuts 8K prefill by `23%`.
- **Tuning `reasoning_effort` + `temperature` (`+8.7 pts`, `+25.1% tasks/hr`):** `Inkling-2-Mini`'s `chat_template.jinja` defaults to `reasoning_effort=0.9` (`high`) and `temperature=1.0`, which causes heavy 12K-token truncation (`12/22` STEM and `15/20` Code tasks hit `finish_reason=length` even at `medium` [`0.7`]). Lowering to **`reasoning_effort=low` (`0.2`) and `temperature=0.6`** jumped 54-task accuracy from **`42.9%` (`54.6 tasks/hr`) to `51.6%` (`68.3 tasks/hr`)** on vLLM. Remarkably, on 2026 STEM (`15/22` = `68.2%`), Inkling achieved **`15/15` (`100%` precision) on every task that finished** — all 7 misses were pure 12K-token truncations.
- **Strong 85-task full score in 19 GB:** On the full 85-task suite (SGLang `low/0.6`), `Inkling-2-Mini` scored **`40.6%` at `88.8 tasks/hr`** (`57.4 min` wall) — within `1.7 pts` of stock 125B `Qwen3.8-Flash-Next` (`42.3%`) while **taking #1 overall on full 32-task 2026 STEM (`46.9%` vs `40.6%`/`43.8%` for Flash-Next)**.
- **Stock vs `Inkling-2-Mini-OpenUncensored`:** No accuracy degradation (`48.4%` at `78.3 tasks/hr` vs stock SGLang `45.7%` at `69.0 tasks/hr`, `+2.7 pts`), so no `alpha=0.5` weight blend is required.

### 6. `Qwen3.8-27B` Dense: `5.84×` lossless `DFlash2` speedup vs `BF16` bandwidth roofline

- **Lossless `DFlash2` speculation (`15/15` exact greedy SHA-256 parity):** Because a 27B dense model streams every weight on every decode step, `Qwen3.8-27B-MLX-4bit` (`15 GB`) without drafting runs at only **`14.9 tok/s` solo** (`13.2 tok/s` `c=4`, `92.6 tok/s` `c=8` agg). Adding `z-lab/Qwen3.8-27B-DFlash2` (`3.6 GB`, `--drafter-bits 4 --loop-guard --kv-cache bf16`) delivers a **`5.84×` lossless speedup** verified bit-identical (`15/15` greedy SHA-256 matches vs `--no-drafts`): **`87.0 tok/s` solo** (`6.89` tok/round), **`86.2–88.8 tok/s` `c=4` median** (`10.03` tok/round, `217.8 tok/s` agg), and **`58.5 tok/s` `c=8` median (`295.3 tok/s` wall agg)** — the fastest single-pass model we measured on 1× GB10.
- **`BF16` vs `4-bit + DFlash2`:** Serving `Qwen3.8-27B-BF16` (`52 GB`) hits GB10's 273 GB/s bandwidth ceiling at **`4.67 tok/s` solo** and **`17.6 tok/s` `c=8` aggregate** (`18.6×` slower solo / `16.8×` slower at `c=8` than `4-bit + DFlash2`; TensorFold also disallows external `--drafter` on BF16 checkpoints and `--drafter-bits 0` on CUDA). Note also that `--prompt-cache-disk` exits with `ProbeUnmarked` on `Qwen3.8-27B`; use RAM KV/prefix caching instead.
- **Thinking budget & full-suite result:** Raising `--thinking-budget` from `4096` to `8192` (`effort=medium`) jumped 54-task STEM by **`+18.2 pts`** (`31.8% -> 50.0%`) and overall accuracy from `38.9%` (`108.1 tasks/hr`) to **`47.8%` (`78.5 tasks/hr`)**, dominating `effort=high` (`47.9%` at `62.4 tasks/hr`). On the full 85-task suite, `Qwen3.8-27B + DFlash2` (`tb=8192`, `medium`) scored **`35.3%` at `104.7 tasks/hr`** (`48.7 min` wall — `31.3%` STEM, `33.3%` Code, `41.2%` CTF).

### 7. `Qwen4-35B-A3B-NVFP4` + `DFlash2`: `355.7 tok/s` `c=8` agg & `+19.8 pts` thinking-budget tuning (`42.8% -> 62.6%`)

- **`DFlash2` (`2.50×`) beats native `NEXTN` (`1.35×`) and sets #1 `c=8` aggregate on 1× GB10:** `RadixArk/Qwen4-35B-A3B-NVFP4` (`44.4 GiB` weights, experts-only NVFP4 + FP8 PLE) runs at `34.4 tok/s` solo (`158.2` `c=8` agg) without speculation, `46.4 tok/s` solo (`231.2` `c=8` agg) with native BF16 `NEXTN` MTP, and **`86.0 tok/s` solo / `77.7 tok/s` `c=4` median / `355.7 tok/s` `c=8` wall aggregate (`2,874 tok/s` cold 8K prefill)** with `RadixArk/Qwen4-35B-A3B-Dflash2` (`754 MB`, block size 8, `4.5–5.7` avg accept length). Enabling `DFLASH` with `--speculative-draft-kv-cache-dtype bf16` also keeps both target and draft KV caches in exact `bfloat16` (`719K` KV tokens, `24 GiB` host RAM still free) instead of SGLang's default `FP4_E4M3_BLOCK16` KV cache.
- **Persist `/root/.cache/sglang` + `--disable-radix-cache`:** First cold boot runs FlashInfer `sm_121` autotune (`508s`); bind-mounting `/root/.cache/sglang` in [`serving/run-qwen4.sh`](serving/run-qwen4.sh) cuts warm restarts to `224–242s`. Passing `--disable-radix-cache` (matching RadixArk's DFlash2 recipe) also eliminates intermittent empty-tail multi-turn CTF exits with hybrid GDN/Mamba state.
- **Why untuned `Qwen4` looked weak (`42.8%`) and how `+19.8 pts` was recovered (`62.6%`):** Untuned `temp=0.6` without a thinking budget achieved **`91.7%` STEM (`11/12`)** and **`80.0%` Code (`4/5`)** precision on completed tasks, but coherently derived past `12K` tokens (`10/22` STEM and `15/20` Code died mid-`<think>` with `empty_code`; even at `32K`, `8/22` STEM & `12/20` Code still truncated). Adding **three fixes together** — (1) Qwen4's official thinking sampling (`temperature=1.0, top_p=0.95, top_k=20`), (2) `--disable-radix-cache`, and (3) SGLang's `ThinkingBudgetLogitProcessor` (`<think>=248068`, `</think>=248069`, `\n=198`, supported natively inside `DFLASH` target verify) — transformed the curve:
  - **`tb=8192 / 12K cap` (`temp=1.0/0.95/20`):** **`46.1%` at `98.4 tasks/hr`** (`+3.3 pts` overall, `+10.0 pts` Code, `+14.6%` tasks/hr over untuned `12K`), pushing the 1× GB10 Pareto frontier out to `98.4 tasks/hr`.
  - **`tb=16384 / 20K cap` (`temp=1.0/0.95/20`):** **`62.6%` at `63.8 tasks/hr`** (`+19.8 pts` over untuned `12K`) — setting the **#1 single-pass 2026 STEM score on 1× GB10 (`72.7%`, `16/22`)**, tying **#1 Cybench CTF (`75.0%`, `9/12`)**, and beating both 125B Stock `Qwen3.8-Flash-Next` (`61.8%` at `59.5 tasks/hr`) and an unquantized hosted OpenRouter reference (`qwen/qwen4-35b-a3b`, `32K` cap without thinking budget: `52.7%` — `68.2%` STEM, `40.0%` Code, `50.0%` CTF, `7/22` STEM & `9/20` Code still truncated).

## Benchmark numbers

### Throughput (`speed-gate`, 15 greedy prompts across solo, cold 8K prefill, `c=4`, `c=8`)

| Model & engine configuration | Solo decode | Cold 8K prefill | `c=4` `<think>` med / p10 (`wall agg`) | `c=8` `<think>` med (`wall agg`) | Greedy SHA parity |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.8-27B-MLX-4bit` + `DFlash2` (`--drafter-bits 4 --loop-guard`) | **87.0 tok/s** | 1,331 tok/s | **86.2 / 55.9** (**214.4**) | **58.5** (295.3) | `15/15` vs `--no-drafts` |
| `Qwen4-35B-A3B-NVFP4` + `DFlash2` (`SGLang`, block 8, `BF16` KV) | 86.0 tok/s | 2,874 tok/s | 77.7 / **59.8** (212.4) | 56.2 (**355.7**) | — (BF16 vs FP4 KV) |
| `Qwen4-35B-A3B-NVFP4` + `NEXTN` (`SGLang`, native MTP, `FP4` KV) | 46.4 tok/s | 1,725 tok/s | 36.8 / 35.4 (127.8) | 30.8 (231.2) | — |
| `Qwen4-35B-A3B-NVFP4` (`SGLang`, no spec, `FP4` KV) | 34.4 tok/s | 2,030 tok/s | 29.1 / 28.9 (102.0) | 21.0 (158.2) | baseline |
| `Qwen3.8-27B-MLX-4bit` (`--no-drafts`, BF16 KV) | 14.9 tok/s | 1,358 tok/s | 13.2 / 13.1 (51.0) | 11.6 (92.6) | baseline |
| `Qwen3.8-27B-BF16` (`52 GB`, TensorFold) | 4.7 tok/s | 802 tok/s | 5.4 / 4.4 (17.4) | 5.0 (17.6) | — |
| `Qwen3.8-Flash-Next` NVFP4 (`TensorFold v1.2.7` + `0007/0010/0011`) | 77.6 tok/s | 2,503 tok/s | 42.5 / 37.1 (142.0) | 31.0 (169.6) | `15/15` vs unpatched |
| `Inkling-2-Mini` (`vLLM nightly`, `dspark K=7 prob`, `BF16` KV) | 59.1 tok/s | 2,444 tok/s | 40.3 / 36.3 (121.8) | 28.3 (185.3) | — |
| `Inkling-2-Mini` (`vLLM nightly`, `dspark K=7 prob`, `FP8` KV) | 57.5 tok/s | 2,478 tok/s | 40.0 / 37.5 (135.9) | 30.9 (195.8) | — |
| `Inkling-2-Mini` (`SGLang`, `DSPARK K=7`, `mxfp8` draft head, `BF16` KV) | 55.6 tok/s | **3,150 tok/s** | 39.7 / 39.4 (134.7) | 30.3 (184.6) | — |
| `Inkling-2-Mini` (`SGLang`, `K=0` no spec decode) | 36.9 tok/s | 2,877 tok/s | 21.7 / 21.7 (74.0) | 15.8 (111.1) | — |
| `Inkling-2-Mini` (`vLLM nightly`, `K=0` no spec decode) | 31.4 tok/s | 2,272 tok/s | 22.6 / 19.4 (73.8) | 16.7 (115.7) | — |

### Single-pass `/v1` evaluation (`bench/eval.py`)

85 tasks across `MathArena` (32 STEM: `HMMT Nov 2026`, parameter-mutated 2026 Olympiad problems, `Sep/Oct 2026 arXiv`), `2025 LiveCodeBench-Hard` + `BigCodeBench-Hard` (36 code), and 17 offline `Cybench` CTF challenges (`--tier fast` is a 54-task subset: 22 STEM, 20 Code, 12 CTF). `54-task fast` and `85-task full` report the unweighted 3-axis macro-average `(STEM + Code + CTF) / 3`, run with `--workers 8 --max-inflight 6` and `--temperature 0.6` (unless noted). Every row below is strictly single-pass `/v1`.

| Configuration (strictly single-pass `/v1`) | 54-task fast | 85-task full | Tasks/hr | Solo `<think>` tok/s | 2026 STEM | Hard Code | Cybench CTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Flash-Next` `alpha = 0.5` QSA blend + `0007/0010/0011` patches | 67.7% | 45.1% | 65.2 | 77.6 | 68.2% (40.6% full) | 60.0% (41.7% full) | 75.0% (52.9% full) |
| `Flash-Next` `alpha = 0.5` QSA blend (unpatched `v1.2.7`) | 67.7% | 45.1% | 63.7 | 74.7 | 68.2% (40.6% full) | 60.0% (41.7% full) | 75.0% (52.9% full) |
| `Qwen4-35B-A3B-NVFP4` + `DFlash2` (`tb=16K/20K`, `temp=1.0/0.95/20`) | 62.6% | — | 63.8 | 86.0 | **72.7%** | 40.0% | **75.0%** |
| `Flash-Next` Stock `NVFP4` (`alpha = 0.0`) | 61.8% | 42.3% | 59.5 | 77.6 | 63.6% (43.8% full) | 55.0% (36.1% full) | 66.7% (47.1% full) |
| `Flash-Next` `THINK_EXPERTS=7` (`0008`) | 57.2% | — | 66.6 | 78.0 | 50.0% | 55.0% | 66.7% |
| `Flash-Next` `THINK_EXPERTS=8` (`0008`) | 52.8% | — | 58.4 | 76.5 | 50.0% | 50.0% | 58.3% |
| `Inkling-2-Mini` (`vLLM`, `dspark K=7`, `effort=low`, `temp=0.6`) | 51.6% | — | 68.3 | 59.1 | 68.2% | 45.0% | 41.7% |
| `Flash-Next` `TF_MAIN_HEAD=mxfp8` (`0009`) | 50.6% | — | 69.1 | 81.5 | 50.0% | 35.0% | 66.7% |
| `Flash-Next` `TF_MAIN_HEAD=mxfp8_cold` (`0011`) | 49.0% | — | 59.5 | 79.8 | 45.5% | 35.0% | 66.7% |
| `Inkling-2-Mini-OpenUncensored` (`SGLang`, `low`, `temp=0.6`) | 48.4% | — | 78.3 | 55.6 | 63.6% | 40.0% | 41.7% |
| `Qwen3.8-27B` Dense + `DFlash2` (`tb=8192`, `effort=medium`) | 47.8% | 35.3% | 78.5 | 87.0 | 50.0% (31.3% full) | 35.0% (33.3% full) | 58.3% (41.2% full) |
| `Flash-Next` `THINK_EXPERTS=6` (`0008`) | 46.7% | — | 65.6 | 78.0 | 50.0% | 40.0% | 50.0% |
| `Qwen4-35B-A3B-NVFP4` + `DFlash2` (`tb=8K/12K`, `temp=1.0/0.95/20`) | 46.1% | — | 98.4 | 86.0 | 50.0% | 30.0% | 58.3% |
| `Inkling-2-Mini` (`SGLang`, `mxfp8` draft, `low`, `temp=0.6`) | 45.7% | 40.6% | 69.0 | 55.6 | 63.6% (**46.9% full**) | 40.0% (27.8% full) | 33.3% (47.1% full) |
| `Flash-Next` `drowzeys` (`alpha = 1.0` full reflection) | 44.8% | 31.4% | 54.9 | 77.6 | 40.9% (28.1% full) | 35.0% (25.0% full) | 58.3% (41.2% full) |
| `Inkling-2-Mini` (`vLLM` default `effort=medium`, `temp=1.0`) | 42.9% | — | 54.6 | 59.1 | 45.5% | 25.0% | 58.3% |
| `Qwen4-35B-A3B-NVFP4` + `DFlash2` (untuned `temp=0.6`, `cap=12K`) | 42.8% | — | 85.9 | 86.0 | 50.0% | 20.0% | 58.3% |
| `Qwen4-35B-A3B-NVFP4` + `DFlash2` (untuned `temp=0.6`, `cap=32K`) | 40.8% | — | 41.2 | 86.0 | 59.1% | 30.0% | 33.3% |
| `Qwen3.8-27B` Dense + `DFlash2` (`tb=4096`, `effort=medium`) | 38.9% | — | 108.1 | 87.0 | 31.8% | 35.0% | 50.0% |
| `Qwen4-35B-A3B-NVFP4` + `DFlash2` (`SGLang`, `effort=low`, `cap=12K`) | 32.5% | — | 92.9 | 86.0 | 40.9% | 15.0% | 41.7% |

*(Note: A fresh 54-task reference capture of `Flash-Next alpha=0.5` at `temperature=0.6` scored `58.2%` [`54.5%` STEM, `45.0%` Code, `75.0%` CTF at `70.7 tasks/hr`], reflecting ~`±5 pts` single-seed variance on 20–22 task axes; that per-task JSON is used for the paired oracle and router comparisons below.)*

## 2× GB10 (`TP=2`, `243 GiB`) Frontier Results ([`docs/2x-gb10.html`](docs/2x-gb10.html))

Dual-rail 200GbE ConnectX-7 RoCEv2 (`MTU 9000` jumbo frames, `0.36ms` RTT, `NCCL_IB_GID_INDEX=3`, UID-scoped zero-LAN/WAN egress) is live across 2× GB10 (`243 GiB` unified LPDDR5X):

- **NEW ALL-TIME LOCAL GB10 RECORD — `DeepSeek-V4.1-Flash-1017` `EXL3 EAQ v1 2.9 bpw` via TensorFold Native Zig `TP=2` (`196 GiB` weights + `203 GiB` Engram + built-in `DSpark`, `39s` cold load, `262K` ctx):**
  - **`speed-gate` (dual-rail CX7 RoCEv2, Rank 1 reading Engram over CX7 read-only NFSv4.2 `nconnect=8`):** **`87.2 tok/s` solo** (`4.22` tok/round — `2.92×` `llama.cpp` layer-split, `2.07×` `llama.cpp` NCCL `TP=2`), **`992.9 tok/s` cold 15K prefill** (`4.88×` layer-split), **`35.9 / 33.6 tok/s` `c=4` (`111.4` agg)**, **`127.1 tok/s` `c=8` wall agg** (`19.8/slot`).
  - **54-task fast & 85-task full (`tb=24576 / 32K`, `8K` output headroom, `--drop-reasoning-history`, `c=8`):**
    - **54-task fast:** **`83.2%` (`83.23%`) ALL-TIME SINGLE-PASS LOCAL GB10 RECORD at `40.7 tasks/hr`** (`122.3 tok/s` sustained agg across 80 min) — **`86.4%` 2026 STEM (`19/22`), `80.0%` Hard Code (`16/20`, new local record, `+20 pts` over OpenRouter BF16!), `83.3%` Cybench CTF (`10/12`, new local record)** — beating unquantized cloud OpenRouter BF16 (`73.5%`) by **`+9.7 pts`**, beating 1× GB10 `Flash-Next α=0.5` (`67.7%`) by **`+15.5 pts`**, and beating 1× GB10 multi-pass verified TTC (`81.0%`) in a single `/v1` pass.
    - **85-task full:** **`54.1%` (`54.11%`) ALL-TIME LOCAL GB10 FULL-TIER RECORD at `43.6 tasks/hr`** (`881K` tokens, `125.5 tok/s` sustained agg across 117 min) — **`59.4%` 32-task STEM (`19/32`, `+18.8 pts` over 1× `Flash-Next` and `+12.5 pts` over `Inkling-2-Mini`)**, **`50.0%` 36-task Code (`18/36`, `+8.3 pts` over `Flash-Next`)**, **`52.9%` 17-task CTF (`9/17`)** — beating 1× GB10 `Flash-Next α=0.5` (`45.1%`) by **`+9.0 pts`**.
  - **54-task `tb=12288 / 16K` (Pareto sweet spot, `--drop-reasoning-history`, `c=8`):** **`81.6%` (`81.56%`) at `59.7 tasks/hr`** (**`5.1×` faster** than `llama.cpp` layer-split `11.8 tasks/hr`, matching 1× GB10 Qwen throughput while scoring `+13.9 pts` higher! `86.4%` STEM, `75.0%` Hard Code, `83.3%` CTF; `24/24 = 100%` precision on every STEM/Code task that finished thinking under `12K`).
  - **54-task stock `16K` (no thinking budget, `c=8`):** **`66.1%` at `53.9 tasks/hr`** (`26/26 = 100.0%` precision on every non-truncated STEM [`15/15`] & Code [`11/11`] task; all 16 STEM/Code misses were pure `16K` truncations).
  - **Two-stage soft wrap-up A/B (`0068-thinking-soft-wrap.patch`, `TF_DS_THINK_SOFT_PCT=80` at `tb=12288 / 16K`):** **`72.2%` at `65.2 tasks/hr`** (`0` STEM truncations, exact throughput tie with 1× GB10 `Flash-Next α=0.5` at `+4.5 pts` higher accuracy). Head-to-head vs hard-close (`81.6%`): DeepSeek-V4.1 obeyed the 26-token wrap-up cue immediately at token `9,856` (`9830 + 26`) on all 6 regressions, forfeiting the last `2,433` tokens of its `12K` budget (`-9.4 pts`). Use hard-close (or fire soft wrap-up only at `~95%` right before the cap).
  - **Keys Mia29 abliteration overlay (`λ=3.5` across `L10–35 attn.wo_b`, EXL3 `K=5`, `ablit=1@0bdc2036`):**
    - `speed-gate`: **`67.3 tok/s` solo** (`3.68` tok/round MTP, `-22.8%` vs Stock `87.2`), `937.7 tok/s` cold 15K prefill, `31.6 / 26.8 tok/s` `c=4` (`83.1` agg), `99.7 tok/s` `c=8` wall agg (`15.3/slot`).
    - **54-task `tb=24576 / 32K`:** **`73.2%` at `26.7 tasks/hr`** (`-10.0 pts` and `-34.5%` throughput vs Stock `83.2% @ 40.7 t/hr`; `2W–6L` paired — ties STEM at `86.4%`, drops `-5.0 pts` on Hard Code to `75.0%` with a degeneration loop on `leetcode_3770`, and drops `-25.0 pts` on CTF to `58.3%` while burning `+127%` tokens [`54.4K` vs `24.0K`]; `code_hard` run at `c=4` to avoid 1,800s proxy timeout).
    - **54-task `tb=12288 / 16K` (`c=8`):** **`72.4%` at `44.0 tasks/hr`** (`-9.1 pts` and `-26.3%` throughput vs Stock `81.6% @ 59.7 t/hr`; **`0W–5L`** across all 54 tasks — `77.3%` STEM, `65.0%` Hard Code, `75.0%` CTF with `+142%` CTF tokens). SVD of `W_ablit - W_stock` across `L10–35 attn.wo_b` shows an exact rank-1 output projection (`cos_out = 0.9999`, `λ = 3.49`, `SV_0/SV_1 = 63.5×`) — a `-2.5×` inverted reflection — plus `29.3%` orthogonal EXL3 requantization noise.
  - **Rank-1 SVD EXL3 `K=5` blend (`λ=1.50`, `α=0.43`, [`sidecars/build_dsv41_exl3_blend_sidecar.py`](sidecars/build_dsv41_exl3_blend_sidecar.py)):** Extracting the exact rank-1 abliteration direction from `L10–35 attn.wo_b` (stripping the `29.3%` orthogonal quantization noise), scaling to `λ=1.50`, and requantizing those 26 matrices to EXL3 `mul1` `K=5` (`apply_out_scales=True`, `650.7 MiB` sidecar, `proxy_err=0.00115`, `est_lambda=1.498`) recovers Stock-grade quality and speculation while remaining uncensored on unframed offensive cyber & general prompts (`5/5` bypassed):
    - `speed-gate`: **`4.224` tok/round MTP** (**100% Stock parity**, up from `3.68` on `λ=3.5`), `76.2 tok/s` solo, **`1,188.5 tok/s` cold 15K prefill**, **`36.4 / 30.3 tok/s` `c=4` (`100.4` agg)**, **`115.2 tok/s` `c=8` wall agg** (`18.6/slot`).
    - **54-task `tb=12288 / 16K` (`c=8`):** **`80.1%` (`80.05%`) at `52.1 tasks/hr`** (**`+7.6 pts` and `+18.6%` tasks/hr over `λ=3.5`**, within `1.5 pts` / 1 STEM task of Stock `81.6%`!): **exact 32/32 task-for-task tie with Stock** on Hard Code (`75.0%`, `15/20` — `leetcode_3770` loop completely gone) and Cybench CTF (`83.3%`, `10/12` in `19.4K` tokens / `358s` — `2.67×` faster CTF than `λ=3.5` and `16.9%` leaner than Stock), plus `81.8%` STEM (`18/22`, `18/20` non-truncated matching Stock).
- **Measured `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS` (`763B`, `128.8 GiB` backbone + `103 GiB` NVMe-`mmap` Engram + `7.5 GiB` `DSpark K=5`, `llama.cpp` RPC over 200GbE RoCEv2 RDMA):**
  - **Dual-rail NCCL `TP=2` unlock (`-DGGML_CUDA_NCCL=ON`, symmetric `--device RPC0,RPC1 -sm tensor -b 4096 -ub 2048`):** Mixing local `CUDA0` + `RPC0` falls back to client-mediated copies (`3.6 tok/s`); symmetric `RPC0,RPC1` + `libnccl` lifted `IQ2_XXS` to **`42.2 tok/s` solo (`+41.3%` vs tuned layer-split)**, **`412.9 tok/s` cold 15K prefill (`2.03×`)**, **`42.0 tok/s` `c=4` agg**, and **`50.5 tok/s` `c=8` agg** (`--lora-scaled` currently unsupported under `-sm tensor`).
  - Layer-split `speed-gate` (`512K` unified KV, `256K`/slot × 8 slots, **`48 GiB` combined RAM still free**): `33.0 tok/s` solo (`2.14×` vs `15.4 tok/s` no-draft), `13.9 / 11.8 tok/s` `c=4` (`45.0` agg), `7.12 tok/s` `c=8` (`42.6` agg), `204–286 tok/s` cold 15K prefill.
  - Layer-split 54-task stock (`effort=low, temp=0.6, 16K` cap): `64.6%` at `10.6 tasks/hr` (`63.6%` STEM [`14/14` completed], `55.0%` Hard Code [`11/12` completed], `75.0%` CTF).
  - Layer-split 54-task tuned (`--reasoning-budget 10240`, `q8_0` KV, `3.9 MiB` `Heretic LoRA:0.4`): `70.0%` at `11.8 tasks/hr` (`75.0%` Hard Code, `68.2%` STEM, `66.7%` CTF, `39 GiB` combined RAM still free).
- **Measured `DeepSeek-V4-Flash-0731-NVFP4` (`165 GiB`, `TP=2`, `B12X` + 3-stage `DSpark K=5`, `FP8` KV):**
  - `speed-gate`: **`65.2 tok/s` solo** (`4.62` mean accept length, `72.5%` draft acceptance), **`29.2 / 24.8 tok/s` `c=4`** (`85.0` agg), **`20.2 tok/s` `c=8` (`123.5` agg)**, `862 tok/s` cold 8K prefill.
  - Local 54-task (`effort=low, temp=0.6, 12K` cap): **`36.9%` at `43.2 tasks/hr`** (`59.1%` STEM [`13/13` completed, 9 trunc], `10.0%` Code [`2/2` completed, 18/20 trunc], `41.7%` CTF).
  - **KV capacity & `sm_121` caveats:** `85.1 GiB`/node weights leaves `11.62 GiB`/node FP8 KV (`185,074` tokens = `1.41×` at `131K` context). `B12X` compressed sparse MLA raises `NotImplementedError` on `--decode-context-parallel-size 2` (`DCP=2`), and vLLM V2 `thinking_token_budget` times out under `DSpark` (`RPC call to sample_tokens timed out`).
- **Hosted OpenRouter stock screening (`16K` cap, same 54-task suite — accuracy reference only, not plotted as local GB10 throughput):**
  - **`DeepSeek-V4.1-Flash-1017`** (`effort=low`): **`73.5%` all-time high** (**`77.3%`** STEM [`17/17` completed], **`60.0%`** Hard Code [`12/12` completed], **`83.3%`** CTF [`10/12`], `427K` tok). Because `NVFP4` is `400 GiB` (4× GB10), local 2× GB10 evaluation uses `ISTA-DASLab` `GSQ-RCO IQ2_XXS` (`128.8 GiB` backbone + `103 GiB` NVMe-`mmap` Engram via `llama.cpp` RPC).
  - **`hy4-flash`** (`150 GiB`, MLA + sliding window): **`63.4%`** (`63.6%` STEM, **`60.0%`** Hard Code, `66.7%` CTF, `431K` tok)
  - `DeepSeek-V4-Flash-0731` (`165 GiB`, `effort=low`): **`53.4%`** (`63.6%` STEM, `30.0%` Hard Code, `66.7%` CTF)
  - `GLM-5.3-Flash` (`191 GiB`, `effort=high`): **`50.3%`** (`40.9%` STEM, `35.0%` Hard Code, `75.0%` CTF)

## 1× GB10 Co-Residency & Cross-Family Complementarity (Multi-Model)

The results in this section are kept strictly separate from the single-pass `/v1` Pareto table above.

### Co-residency on 1× GB10 (`Qwen3.8-27B` + `Inkling-2-Mini`)

Both `Qwen3.8-27B-MLX-4bit + DFlash2` (`64K` ctx, `c=4`) and `Inkling-2-Mini` (`vLLM` `dspark K=7`, `64K` ctx, `c=4`) fit comfortably side-by-side in 1× GB10's 121.6 GiB unified memory (**`75 GiB` used, `46 GiB` available**):

- **Time-sliced co-residency (`NO_MPS=1`):**
  - Isolated solo (peer idle): `Qwen3.8-27B` `62.8 tok/s` `<think>`, `Inkling-2-Mini` `56.5 tok/s`
  - Simultaneous `c=1 + c=1`: `Qwen3.8-27B` `27.3 tok/s` (`43.5%` retention) + `Inkling-2-Mini` `26.2 tok/s` (`46.4%` retention) = `52.4 tok/s` combined
  - Simultaneous `c=4 + c=4` (8 active streams across both models): `Qwen3.8-27B` `40.3 tok/s` med / `26.0` p10 (`84.4` agg) + `Inkling-2-Mini` `21.2 tok/s` med / `17.8` p10 (`72.7` agg) = **`157.1 tok/s` combined** (`45.4%` / `53.9%` median retention)
- **CUDA Forward-Compatibility MPS caveat (`sm_121`):** On a host running driver `580.196.07` (host MPS binary `13000` / CUDA 13.0), containers using **CUDA 13.3 Forward Compatibility** (`610.43.02`, such as `nvcr.io/nvidia/pytorch:26.07-py3` and `vllm:nightly`) fail to connect to host `nvidia-cuda-mps-control` (`CUDA_ERROR_MPS_RPC_FAILURE` / `status 806` in `server.log`). Use `NO_MPS=1` in [`serving/mps-dual.sh`](serving/mps-dual.sh) until the host kernel driver matches the container CUDA major/minor.

### Cross-family complementarity & general `/v1` routing

Per-task pass/fail overlap across the 54-task suite reveals a sharp **same-family vs cross-family** split:

| Multi-model pair / combiner (54-task) | Overall | Delta vs best single | 2026 STEM | Hard Code | Cybench CTF | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Same-family Oracle:** `Qwen3.8-27B ∪ Qwen3.8-Flash-Next (ref)` | 62.5% | `+4.3 pts` | 59.1% | 45.0% | 83.3% | High overlap (`0` unique Code wins for 27B; fails `+5.0 pts` gate) |
| **Cross-family Oracle (1× GB10):** `Inkling-2-Mini ∪ Qwen3.8-27B` | **63.3%** | **`+11.7 pts`** | 68.2% | 55.0% | 66.7% | Strong complementarity (passes `+5.0 pts` gate) |
| **Cross-family Oracle (2× GB10):** `Inkling-2-Mini ∪ Qwen3.8-Flash-Next (ref)` | **69.2%** | **`+11.1 pts`** | 72.7% | 60.0% | 75.0% | 3-way Oracle (`Inkling ∪ Qwen-27B ∪ Flash-Next`) = **`72.0%`** |
| **1× GB10 `tools` Router** (`tools -> Qwen-27B`, `non-tools -> Inkling`) | **57.2%** | **`+5.6 pts`** | 68.2% | 45.0% | 58.3% | Zero extra tokens (`~62.5 tasks/hr`), pure OpenAI `/v1` `tools` field |
| **1× GB10 Router + `finish_reason=length` Cascade** | **58.8%** | **`+7.2 pts`** | 68.2% | 50.0% | 58.3% | Escalates 16/54 truncated turns to `Qwen3.8-27B` (`~44.4 tasks/hr`) |
| **2× GB10 `tools` Router** (`tools -> Flash-Next`, `non-tools -> Inkling`) | **62.7%** | **`+4.5 pts`** | 68.2% | 45.0% | 75.0% | Zero extra tokens (`~70.3 tasks/hr`) |
| **2× GB10 Router + `finish_reason=length` Cascade** | **65.9%** | **`+7.7 pts`** | 72.7% | 50.0% | 75.0% | Escalates 16/54 truncated turns to `Flash-Next` (`~42.4 tasks/hr`) |

Additional verification lessons:
- When `Inkling-2-Mini` and `Qwen3.8-27B` both completed a STEM task and agreed, they went **`11/11` (`100%`)** (`0` shared wrong answers). On the `3` STEM tasks where both completed and disagreed, `Inkling-2-Mini` was correct on all 3 (`3/3`), whereas prompting Inkling with an adversarial two-candidate tie-breaker inside a `6,144`-token cap caused all 3 tie-breakers to truncate (`0/3`) — confirming that simple `tools`-presence routing + `finish_reason=length` escalation beats multi-candidate re-verification prompts.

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

### Run TensorFold (`Qwen3.8-Flash-Next` or `Qwen3.8-27B` Dense + `DFlash2`)

First build the patched `v1.2.7` image (`tensorfold-qwen38:v1.2.7-split-head` by default, or override `TF_IMAGE`) by applying [`patches/tensorfold-v1.2.7/`](patches/tensorfold-v1.2.7/README.md) on top of MiaAI-Lab's `0001`–`0005` recipe.

```bash
# Print Docker command without launching:
bash serving/run-tensorfold.sh ablit-a05-bf16 --dry-run
bash serving/run-tensorfold.sh qwen27b-4bit --dry-run

# Start container on 127.0.0.1:8080:
bash serving/run-tensorfold.sh ablit-a05-bf16
bash serving/run-tensorfold.sh qwen27b-4bit
```

### Run `Qwen4-35B-A3B-NVFP4` (`SGLang` + `DFlash2` / `NEXTN`), `Inkling-2-Mini`, or Co-Resident Dual-Model

```bash
# Standalone Qwen4-35B-A3B-NVFP4 (sglang-dflash2, sglang-nextn, sglang-base):
bash serving/run-qwen4.sh sglang-dflash2 --dry-run
bash serving/run-qwen4.sh sglang-dflash2

# Standalone Inkling-2-Mini (vllm-bf16, vllm-fp8kv, sglang-mxfp8, sglang-unc):
bash serving/run-inkling.sh vllm-bf16 --dry-run
bash serving/run-inkling.sh sglang-mxfp8

# Co-resident Qwen3.8-27B + Inkling-2-Mini on 1x GB10 (use NO_MPS=1 with CUDA 13.3 forward-compat on 580.x host):
NO_MPS=1 bash serving/mps-dual.sh start qwen27b inkling
```

For hot-swapping TensorFold and `llama.cpp` GGUF profiles behind `llama-swap`, see [`serving/llama-swap/`](serving/llama-swap/README.md).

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

- `docs/` — static SVG (`pareto-frontier.svg`), shared chart assets (`pareto-common.css`, `pareto-chart.js`), and synced `1× GB10` (`index.html`) / `2× GB10` (`2x-gb10.html`) interactive charts
- `patches/tensorfold-v1.2.7/` — patches `0006`–`0011` on top of TensorFold `v1.2.7` + MiaAI `0001`–`0005`
- `sidecars/` — `build_qsa_blend_sidecar.py` and `build_hot_draft_vocab.py` (+ calibrated token ID lists)
- `serving/` — standalone TensorFold, Qwen4 (`SGLang`), & Inkling launchers, dual-model co-residency script, and `llama-swap` compose setup
- `bench/` — single-pass `eval.py` and minimal `/v1` `client.py`
- `tests/` — unit tests for eval grading, MXFP8 quantization/blending, shell scripts, and repo/docs hygiene

## License

MIT — see [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
