#!/usr/bin/env python3
"""Build an alpha-blended MXFP8 QSA `self_attn.o_proj` sidecar & symlinked checkpoint view for TensorFold.

Given:
  - Stock NVIDIA NVFP4 snapshot (`W_stock`, alpha = 0.0)
  - drowzeys `house-qsa` MXFP8 sidecar (`W_ablit`, alpha = 1.0)

Computes for each of the 12 sparse QSA layers (`L3, 7, 11, ..., 47`):
    W_blend(alpha) = (1.0 - alpha) * W_stock + alpha * W_ablit

Requantizes `W_blend` to exact OCP MXFP8 (`float8_e4m3fn` codes + `uint8` UE8M0 block-32 scales,
selecting the MSE-optimal E8M0 exponent per 32-element block), writes the ~186 MB `.safetensors`
sidecar, and invokes `ablit_view.py` logic to create a zero-copy symlinked checkpoint folder
compatible with `tensorfold-native serve`.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import tempfile
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

QSA_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47)
PREFIX = "model.language_model.layers."
INDEX_NAME = "model.safetensors.index.json"
F8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0


def dequant_mxfp8_g32(weight_f8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """Exact OCP MXFP8 g32 dequantization matching TensorFold `qmmf.cu` (`e4m3 * 2^(u8 - 127)`)."""
    rows, cols = weight_f8.shape
    if cols % 32 != 0:
        raise ValueError(f"Expected cols divisible by 32, got {weight_f8.shape}")
    blocks = cols // 32
    if tuple(scale_u8.shape) != (rows, blocks):
        raise ValueError(f"Scale shape {tuple(scale_u8.shape)} != ({rows}, {blocks})")
    scale = torch.pow(2.0, scale_u8.to(torch.float32) - 127.0)
    w_f32 = weight_f8.to(torch.float32).reshape(rows, blocks, 32) * scale.unsqueeze(-1)
    return w_f32.reshape(rows, cols)


def quant_mxfp8_g32_mse(w_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize float32 `[rows, cols]` to `(float8_e4m3fn, uint8 UE8M0)` with 2-candidate MSE search."""
    rows, cols = w_f32.shape
    blocks = cols // 32
    x = w_f32.reshape(rows, blocks, 32)
    amax = x.abs().amax(dim=-1).clamp_min(1e-38)

    # Smallest exponent e_hi with 2^(e_hi - 127) * 448 >= amax
    e_hi = (torch.ceil(torch.log2(amax / F8_MAX)) + 127.0).clamp(0.0, 254.0).to(torch.int32)
    e_lo = (e_hi - 1).clamp(0, 254)

    def _eval_exp(e_int: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sc = torch.pow(2.0, e_int.to(torch.float32) - 127.0).unsqueeze(-1)
        scaled = (x / sc).clamp(-F8_MAX, F8_MAX)
        q_f8 = scaled.to(torch.float8_e4m3fn)
        recon = q_f8.to(torch.float32) * sc
        mse = (recon - x).square().sum(dim=-1)
        return q_f8, mse

    q_hi, mse_hi = _eval_exp(e_hi)
    q_lo, mse_lo = _eval_exp(e_lo)

    use_lo = mse_lo < mse_hi
    best_e = torch.where(use_lo, e_lo, e_hi).to(torch.uint8)
    best_q = torch.where(use_lo.unsqueeze(-1), q_lo, q_hi)

    # Zero blocks get exponent 0 and code 0
    zero_mask = x.abs().amax(dim=-1) == 0.0
    if zero_mask.any():
        best_e = torch.where(zero_mask, torch.zeros_like(best_e), best_e)

    return best_q.reshape(rows, cols).contiguous(), best_e.contiguous()


def build_symlink_view(stock_snap: pathlib.Path, sidecar_file: pathlib.Path, view_dir: pathlib.Path) -> None:
    """Create a zero-copy symlinked checkpoint folder overriding the 24 QSA `o_proj` entries."""
    side_name = sidecar_file.name
    if not side_name.startswith("00-") and not side_name.startswith("ablit-") and not side_name.startswith("house-"):
        raise ValueError(f"Sidecar filename {side_name!r} must sort lexicographically before 'model-00001'")
    side_rel = f"tensors/{side_name}"

    idx_path = stock_snap / INDEX_NAME
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    wm: dict[str, str] = idx["weight_map"]
    want = [f"{PREFIX}{layer}.self_attn.o_proj.{part}" for layer in QSA_LAYERS for part in ("weight", "weight_scale")]
    for k in want:
        if k not in wm:
            raise KeyError(f"Stock index missing {k}")
    if not all(side_rel < shard for shard in set(wm.values())):
        raise ValueError(f"{side_rel!r} does not sort before all stock shards")

    view_dir.parent.mkdir(parents=True, exist_ok=True)
    if view_dir.exists():
        shutil.rmtree(view_dir)

    tmp = pathlib.Path(tempfile.mkdtemp(dir=str(view_dir.parent), prefix=".blend-view-"))
    try:
        os.chmod(tmp, 0o755)
        (tmp / "tensors").mkdir()

        def _rel_symlink(target: pathlib.Path, link_path: pathlib.Path) -> None:
            rel = os.path.relpath(target, link_path.parent)
            os.symlink(rel, link_path)

        for entry in sorted(stock_snap.iterdir()):
            if entry.name == INDEX_NAME:
                continue
            if entry.name == "tensors" and entry.is_dir():
                for shard in sorted(entry.iterdir()):
                    _rel_symlink(shard, tmp / "tensors" / shard.name)
            else:
                _rel_symlink(entry, tmp / entry.name)

        _rel_symlink(sidecar_file, tmp / side_rel)
        for k in want:
            wm[k] = side_rel
        (tmp / INDEX_NAME).write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")
        os.rename(tmp, view_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def blend_sidecar(
    stock_snap: pathlib.Path,
    ablit_sidecar: pathlib.Path,
    out_sidecar: pathlib.Path,
    view_dir: pathlib.Path | None,
    alpha: float,
) -> dict[str, Any]:
    wm = json.loads((stock_snap / INDEX_NAME).read_text(encoding="utf-8"))["weight_map"]
    tensors_out: dict[str, torch.Tensor] = {}
    layer_stats: list[dict[str, Any]] = []

    with safe_open(str(ablit_sidecar), framework="pt", device="cpu") as fa:
        for layer in QSA_LAYERS:
            kw = f"{PREFIX}{layer}.self_attn.o_proj.weight"
            ks = f"{PREFIX}{layer}.self_attn.o_proj.weight_scale"
            stock_shard = stock_snap / wm[kw]
            with safe_open(str(stock_shard), framework="pt", device="cpu") as fs:
                w_stock = dequant_mxfp8_g32(fs.get_tensor(kw), fs.get_tensor(ks))
                w_ablit = dequant_mxfp8_g32(fa.get_tensor(kw), fa.get_tensor(ks))

            w_blend = (1.0 - alpha) * w_stock + alpha * w_ablit
            q_w, q_s = quant_mxfp8_g32_mse(w_blend)
            w_recon = dequant_mxfp8_g32(q_w, q_s)
            rel_err = (torch.linalg.norm(w_recon - w_blend) / torch.linalg.norm(w_blend)).item()

            tensors_out[kw] = q_w
            tensors_out[ks] = q_s
            layer_stats.append({"layer": layer, "rel_quant_err": round(rel_err, 6)})

    out_sidecar.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors_out, str(out_sidecar))
    if view_dir is not None:
        build_symlink_view(stock_snap, out_sidecar, view_dir)

    return {
        "alpha": alpha,
        "out_sidecar": str(out_sidecar),
        "size_mib": round(out_sidecar.stat().st_size / (1024 * 1024), 2),
        "view_dir": str(view_dir) if view_dir else None,
        "max_rel_quant_err": max(s["rel_quant_err"] for s in layer_stats),
        "layers": layer_stats,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build alpha-blended MXFP8 QSA sidecar for Qwen3.8-Flash-Next")
    ap.add_argument("--stock-snap", required=True, help="Path to stock NVFP4 snapshot dir")
    ap.add_argument("--ablit-sidecar", required=True, help="Path to drowzeys house-qsa .safetensors file")
    ap.add_argument("--out-sidecar", required=True, help="Output .safetensors path (filename must start with ablit-/house-/00-)")
    ap.add_argument("--view-dir", default="", help="Optional symlinked checkpoint view directory to create")
    ap.add_argument("--alpha", type=float, default=0.5, help="Interpolation weight (0.0=stock, 0.5=projection, 1.0=drowzeys)")
    args = ap.parse_args()

    summary = blend_sidecar(
        stock_snap=pathlib.Path(args.stock_snap),
        ablit_sidecar=pathlib.Path(args.ablit_sidecar),
        out_sidecar=pathlib.Path(args.out_sidecar),
        view_dir=pathlib.Path(args.view_dir) if args.view_dir else None,
        alpha=args.alpha,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
