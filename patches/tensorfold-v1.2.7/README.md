# TensorFold `v1.2.7` patches (`0006`–`0011`)

Unified-diff patches against TensorFold `v1.2.7` (`93a2e93e`), applied in order (`0006` -> `0011`) after MiaAI-Lab's `0001`–`0005` patchset (<https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold>).

All runtime knobs added by these patches are opt-in via environment variables and default to stock behavior when unset.

| Patch | Environment variable(s) | Summary & result on GB10 |
| --- | --- | --- |
| `0006-mtp-hot-draft-vocab.patch` | `TF_FLASHNEXT_DRAFT_VOCAB=<path>` | Loads a custom tile-aligned (`% 64 == 0`) MTP draft token ID file in `cuda_mtp.zig`. Lossless, but smaller subsets (32K/24K/16K) reduced solo decode (`76.1 -> 74.3 / 67.2 / 66.1 tok/s`) because `affine4` already compresses the 79,591-ID default table to 127.3 MB. Leave unset. |
| `0007-mtp-draft-experts.patch` | `TF_FLASHNEXT_DRAFT_EXPERTS=6` | Bounds-checks `picks[p]` in `experts.cu` and caps routed experts on the 1-layer MTP drafter while keeping all 10 experts on the 48-layer main model. `DE=6` is bit-exact on greedy SHA-256 and adds ~3% solo decode (`<= 4` loses acceptance). |
| `0008-phase-aware-think-experts.patch` | `TF_FLASHNEXT_THINK_EXPERTS=<k>` | Per-row `s.row_topk` cap inside `<think>...</think>`, restoring 10 experts at `</think>`. `TE=6..8` increased raw `<think>` tok/s ~20% (`204 tok/s` agg at `c=8`) but dropped 54-task accuracy by 10.5–21.1 points. Leave unset. |
| `0009-main-head-mxfp8.patch` | `TF_FLASHNEXT_MAIN_HEAD=bf16\|mxfp8\|affine4` | Optional load-time quantization of `language_model.lm_head.weight` (`[248320, 2560]`). `mxfp8` hit 81.5 tok/s solo (+7.4%) but dropped 54-task accuracy by 17.2 points. Keep `bf16`. |
| `0010-mtp-tree-verify.patch` | `TF_FLASHNEXT_TREE_BRANCH=1` `TF_FLASHNEXT_TREE_DEPTH=1` `TF_FLASHNEXT_TREE_TOP1=0.65` `TF_FLASHNEXT_TREE_TOP2=0.25` | 2-branch speculative MTP tree verification using shadow lanes (bit-exact greedy SHA-256). At `DEPTH=1`, attaches the sampled runner-up token on uncertain splits (`p1 < 0.65`, `p2 >= 0.25`) with zero extra MTP draft passes (`77.6 tok/s` solo, `5.37` tok/round). |
| `0011-split-head-and-tree-trim.patch` | `TF_FLASHNEXT_MAIN_HEAD=bf16` (or `mxfp8_cold`) | Skips dead rows in `verifyBranchLogits` (`BM=16`) and removes an unused 127 MB shadow `sh.logits` allocation. Also implements a 3-band `BF16` hot / `MXFP8` cold split head (`mxfp8_cold`), which matched short greedy hashes at 79.8 tok/s but still lost 18.7 points on 8K–10K `<think>` tasks; keep `bf16`. |

## Applying

Copy `0006`–`0011` into `patches/` in your `Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold` build checkout so `scripts/prepare.sh` applies `0001`–`0011` before `zig build`:

```bash
cp /path/to/gb10-lab/patches/tensorfold-v1.2.7/00*.patch /path/to/flashnext-tf/patches/
```

See [`../../THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md) for TensorFold and MiaAI-Lab license notices.
