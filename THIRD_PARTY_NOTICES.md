# Third-Party Notices

`gb10-lab` is licensed under the MIT License (see [LICENSE](LICENSE)).

Several patches in `patches/tensorfold-v1.2.7/` apply on top of **TensorFold** (`v1.2.7`, commit `93a2e93e`) and the **MiaAI-Lab** single-DGX-Spark patchset (`0001..0005`), quoting lines of upstream source as unified-diff context. No model weights or container images are redistributed in this repository.

---

## TensorFold

- Upstream: <https://github.com/ashhart/TensorFold> (`v1.2.7`, commit `93a2e93e`; Zig/CUDA serving path in PR `#443` by Jürgen Schmied / `jschmied`)
- License: Apache License, Version 2.0 (from `0.6.0` onward) and MIT License (for code written prior to `0.6.0`).
- Upstream `NOTICE`:
  > TensorFold
  > Copyright 2026 TensorFold contributors
  > https://github.com/ashhart/TensorFold

Upstream MIT notice preserved for diff context in `patches/tensorfold-v1.2.7/*.patch`:

```text
Copyright (c) 2026 TensorFold contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## MiaAI-Lab Single-DGX-Spark TensorFold Recipe

- Upstream: <https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold>
- License: MIT License (`Copyright (c) 2026 MiaAI-Lab`)
- Patches `0006` through `0011` in `patches/tensorfold-v1.2.7/` apply cleanly on top of a TensorFold `v1.2.7` source tree already patched with MiaAI-Lab's `0001`–`0005` series.

---

## Referenced External Checkpoints & Benchmarks (Not Redistributed)

- `nvidia/Qwen3.8-Flash-Next-FP4-Local` — governed by the NVIDIA Open Model Agreement and Qwen Community License 1.0 (`Qwen/Qwen3.8-Flash-Next`).
- `drowzeys/keys-Qwen3.8-Flash-Next-NVFP4-FP4-QAD-house-qsa-L3-47` — optional MXFP8 QSA overlay (`sidecars/build_qsa_blend_sidecar.py` reads local snapshots downloaded separately by the user).
- `llama-swap` (<https://github.com/mostlygeek/llama-swap>) — MIT License.
- `llama.cpp` (<https://github.com/ggml-org/llama.cpp>) — MIT License.
- External benchmark datasets loaded locally by `bench/eval.py` (`MathArena`, `LiveCodeBench`, `BigCodeBench`, `andyzorigin/cybench`) remain under their respective upstream dataset licenses and are never bundled in this repository.
