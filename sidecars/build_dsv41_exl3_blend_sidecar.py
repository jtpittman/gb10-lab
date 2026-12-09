#!/usr/bin/env python3
"""Build a rank-1 SVD / alpha-blended EXL3 K=5 `attn.wo_b` sidecar for DeepSeek-V4.1-Flash-1017.

Given:
  - Stock EXL3 2.9 bpw checkpoint (`W_stock`, alpha = 0.0)
  - Keys Mia29 abliterated EXL3 K=5 sidecar (`W_ablit`, alpha = 1.0, lambda = 3.5 across L10..35)

For each of the 26 layers (`layers.10` .. `layers.35`), reconstructs `W_stock` and `W_ablit`
(`[8192, 5120]`) in float32 via ExLlamaV3, inspects `Delta = W_ablit - W_stock` via SVD, blends:
  - `rank1` (default): `W_blend = W_stock + alpha * (s0 * u0 @ v0^T)` (avoids carrying
    `W_ablit`'s orthogonal EXL3 requantization noise across the other 5,119 directions)
  - `linear`:          `W_blend = (1 - alpha) * W_stock + alpha * W_ablit`

Requantizes `W_blend` to EXL3 `mul1` `K=5` (`apply_out_scales=True`) using an identity Hessian
(`H = I_8192`), verifies roundtrip NMSE, writes the ~651 MiB `.safetensors` sidecar, and
optionally creates a zero-copy symlinked checkpoint view updating `model.safetensors.index.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import sys
import tempfile
import time
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

LAYERS = tuple(range(10, 36))
SUFS = ("trellis", "suh", "svh", "mul1")
INDEX_NAME = "model.safetensors.index.json"
IN_FEATURES = 8192
OUT_FEATURES = 5120


def _import_exl3(exl3_repo: str | None) -> tuple[Any, Any, Any, Any, int, int]:
    if exl3_repo:
        repo_path = str(pathlib.Path(exl3_repo).resolve())
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)
    from exllamav3.modules.quant.exl3 import LinearEXL3
    from exllamav3.modules.quant.exl3_lib.quantize import (
        had_k,
        had_n,
        preapply_had_l,
        preapply_had_r,
        quantize_exl3,
    )

    return LinearEXL3, quantize_exl3, preapply_had_l, preapply_had_r, had_k, had_n


@torch.no_grad()
def dequant_exl3_f32(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    exl3_api: tuple[Any, Any, Any, Any, int, int],
    device: torch.device,
) -> torch.Tensor:
    """Reconstruct EXL3 tensor `(in_features, out_features)` into float32 on `device`."""
    LinearEXL3, _, preapply_had_l, preapply_had_r, had_k, had_n = exl3_api
    suh = tensors[f"{prefix}.suh"].to(device=device, dtype=torch.half)
    svh = tensors[f"{prefix}.svh"].to(device=device, dtype=torch.half)
    trellis = tensors[f"{prefix}.trellis"].to(device=device, dtype=torch.int16)
    mul1 = tensors[f"{prefix}.mul1"].to(device=device, dtype=torch.int32)
    lin = LinearEXL3(
        config=None,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        suh=suh,
        svh=svh,
        trellis=trellis,
        mul1=mul1,
    )
    # Reconstruct rotated-basis inner matrix, then apply Hadamard + scales in FP32.
    w = lin.get_inner_weight_tensor().to(torch.float32)
    w = preapply_had_l(w, had_k)
    w *= suh.to(torch.float32).unsqueeze(1)
    w = preapply_had_r(w, had_n)
    w *= svh.to(torch.float32).unsqueeze(0)
    return w


@torch.no_grad()
def svd_top_k(delta: torch.Tensor, k: int = 4) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute top-k singular triplets of `delta` (`[8192, 5120]`) via randomized SVD on GPU."""
    # Oversampled randomized SVD (q=4 power iterations) is exact to ~1e-6 for rank-1 + noise
    u, s, v = torch.svd_lowrank(delta, q=max(k + 8, 16), niter=6)
    return u[:, :k], s[:k], v[:, :k]


def load_layer_tensors(
    stock_dir: pathlib.Path,
    wm: dict[str, str],
    ablit_handle: Any,
    layer: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    prefix = f"layers.{layer}.attn.wo_b"
    keys = [f"{prefix}.{s}" for s in SUFS]
    ablit_t = {k: ablit_handle.get_tensor(k) for k in keys}

    shards = sorted({wm[k] for k in keys})
    stock_t: dict[str, torch.Tensor] = {}
    for sh in shards:
        with safe_open(str(stock_dir / sh), framework="pt", device="cpu") as fs:
            for k in keys:
                if wm[k] == sh:
                    stock_t[k] = fs.get_tensor(k)
    return stock_t, ablit_t


def build_symlink_view(
    stock_dir: pathlib.Path,
    sidecar_file: pathlib.Path,
    view_dir: pathlib.Path,
    layers: tuple[int, ...] = LAYERS,
) -> None:
    """Create a zero-copy symlinked checkpoint view redirecting L10..35 wo_b to `sidecar_file`."""
    idx_path = stock_dir / INDEX_NAME
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    wm: dict[str, str] = idx["weight_map"]
    want = [f"layers.{layer}.attn.wo_b.{s}" for layer in layers for s in SUFS]
    for k in want:
        if k not in wm:
            raise KeyError(f"Stock index missing {k}")

    side_name = "zz-ablit-sidecar.safetensors"
    view_dir.parent.mkdir(parents=True, exist_ok=True)
    if view_dir.exists():
        shutil.rmtree(view_dir)

    tmp = pathlib.Path(tempfile.mkdtemp(dir=str(view_dir.parent), prefix=".exl3-blend-view-"))
    try:
        os.chmod(tmp, 0o755)

        def _rel_link(target: pathlib.Path, link_path: pathlib.Path) -> None:
            real_target = target.resolve()
            rel = os.path.relpath(real_target, link_path.parent)
            os.symlink(rel, link_path)

        for entry in sorted(stock_dir.iterdir()):
            if entry.name == INDEX_NAME or entry.name.startswith("."):
                continue
            _rel_link(entry, tmp / entry.name)

        _rel_link(sidecar_file, tmp / side_name)
        for k in want:
            wm[k] = side_name
        (tmp / INDEX_NAME).write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")
        os.rename(tmp, view_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def main() -> int:
    ap = argparse.ArgumentParser(description="SVD-inspect and blend EXL3 K=5 L10..35 attn.wo_b for DeepSeek-V4.1")
    ap.add_argument("--stock-dir", type=pathlib.Path, required=True, help="Stock EXL3 2.9 bpw model directory")
    ap.add_argument("--ablit-sidecar", type=pathlib.Path, required=True, help="Keys Mia29 EXL3 K=5 .safetensors sidecar")
    ap.add_argument("--exl3-repo", default="", help="Path to exllamav3 checkout (optional if already on PYTHONPATH)")
    ap.add_argument("--alpha", type=float, default=0.43, help="Blend factor (0.43 -> lambda=1.50, 0.50 -> lambda=1.75)")
    ap.add_argument("--blend-mode", choices=("rank1", "linear"), default="rank1")
    ap.add_argument("--svd-only", action="store_true", help="Only dequantize & report SVD stats; do not requantize")
    ap.add_argument("--out-sidecar", type=pathlib.Path, default=None, help="Output blended EXL3 K=5 .safetensors path")
    ap.add_argument("--view-dir", type=pathlib.Path, default=None, help="Optional zero-copy symlinked checkpoint view dir")
    ap.add_argument("--seed", type=int, default=1017, help="Base RNG seed for EXL3 Hadamard sign flips")
    ap.add_argument("--layers", default="", help="Optional comma-separated layer subset (default: 10..35)")
    args = ap.parse_args()

    if not args.svd_only and args.out_sidecar is None:
        raise SystemExit("--out-sidecar is required unless --svd-only is set")

    layers = tuple(int(x) for x in args.layers.split(",") if x.strip()) if args.layers else LAYERS
    device = torch.device("cuda:0")
    exl3_api = _import_exl3(args.exl3_repo or None)
    _, quantize_exl3, _, _, _, _ = exl3_api

    wm = json.loads((args.stock_dir / INDEX_NAME).read_text(encoding="utf-8"))["weight_map"]
    out_tensors: dict[str, torch.Tensor] = {}
    stats: list[dict[str, Any]] = []
    t_start = time.monotonic()

    with safe_open(str(args.ablit_sidecar), framework="pt", device="cpu") as fa:
        for layer in layers:
            t0 = time.monotonic()
            prefix = f"layers.{layer}.attn.wo_b"
            stock_t, ablit_t = load_layer_tensors(args.stock_dir, wm, fa, layer)

            w_stock = dequant_exl3_f32(stock_t, prefix, exl3_api, device)
            w_ablit = dequant_exl3_f32(ablit_t, prefix, exl3_api, device)
            delta = w_ablit - w_stock

            w_norm = torch.linalg.norm(w_stock).item()
            d_norm = torch.linalg.norm(delta).item()
            rel_fro_full = d_norm / max(w_norm, 1e-12)

            u, s, v = svd_top_k(delta, k=4)
            sv = [float(x) for x in s.tolist()]
            rank1_energy = (sv[0] ** 2) / max(d_norm ** 2, 1e-12)
            sv_ratio = sv[0] / max(sv[1], 1e-12)

            # Check whether delta is right-action (-lambda W v v^T) or left-action (-lambda u u^T W)
            # In LinearEXL3 layout [in=8192, out=5120], output-space projection acts on cols (right):
            # W_ablit = W_stock - lambda * (W_stock @ v0) @ v0^T  =>  u0_pred = -(W_stock @ v0) / ||W_stock @ v0||
            v0 = v[:, 0]
            u0 = u[:, 0]
            wv0 = w_stock @ v0
            wv0_norm = torch.linalg.norm(wv0).item()
            cos_out = float(torch.dot(u0, wv0).abs().item() / max(wv0_norm, 1e-12))
            est_lambda_out = sv[0] / max(wv0_norm, 1e-12)

            row: dict[str, Any] = {
                "layer": layer,
                "rel_fro_ablit": round(rel_fro_full, 5),
                "sv0": round(sv[0], 4),
                "sv1": round(sv[1], 4),
                "sv0_sv1_ratio": round(sv_ratio, 2),
                "rank1_energy": round(rank1_energy, 4),
                "cos_out_proj": round(cos_out, 4),
                "est_lambda_out": round(est_lambda_out, 3),
            }

            if args.svd_only:
                print(
                    f"[L{layer:02d}] rel_fro={rel_fro_full:.4f} SV0={sv[0]:.3f} SV1={sv[1]:.3f} "
                    f"(ratio={sv_ratio:.1f}x, E1={rank1_energy*100:.1f}%) "
                    f"cos_out={cos_out:.4f} est_lambda={est_lambda_out:.2f} ({time.monotonic()-t0:.1f}s)",
                    flush=True,
                )
                stats.append(row)
                del w_stock, w_ablit, delta, u, s, v
                continue

            if args.blend_mode == "rank1":
                delta_r1 = (sv[0] * u0).unsqueeze(1) * v0.unsqueeze(0)
                w_blend = w_stock + args.alpha * delta_r1
            else:
                w_blend = (1.0 - args.alpha) * w_stock + args.alpha * w_ablit

            rel_fro_target = (torch.linalg.norm(w_blend - w_stock) / max(w_norm, 1e-12)).item()

            # Requantize to EXL3 mul1 K=5 with identity Hessian + output channel scales
            H_data = {
                "H": torch.eye(IN_FEATURES, dtype=torch.float32, device=device),
                "count": 1,
                "finalized": False,
                "L": None,
            }
            quant_args = {
                "K": 5,
                "mul1": True,
                "apply_out_scales": True,
                "devices": [0],
                "seed": args.seed + layer,
                "sigma_reg": 0.025,
            }
            w_q, proxy_err, q_tensors = quantize_exl3(
                w_blend.clone().contiguous(),
                H_data,
                quant_args,
                return_weight_q=True,
                verbose=False,
            )
            nmse = (
                torch.linalg.norm(w_q - w_blend).square()
                / torch.linalg.norm(w_blend).square().clamp_min(1e-20)
            ).item()
            rel_fro_quant = (torch.linalg.norm(w_q - w_stock) / max(w_norm, 1e-12)).item()

            for suf in SUFS:
                out_tensors[f"{prefix}.{suf}"] = q_tensors[suf].detach().cpu().contiguous()

            row.update(
                {
                    "rel_fro_target": round(rel_fro_target, 5),
                    "rel_fro_quant": round(rel_fro_quant, 5),
                    "proxy_err": round(float(proxy_err), 6),
                    "roundtrip_nmse": round(nmse, 6),
                    "wall_s": round(time.monotonic() - t0, 2),
                }
            )
            stats.append(row)
            print(
                f"[L{layer:02d}] mode={args.blend_mode} alpha={args.alpha:.3f} (eff_lam~{est_lambda_out*args.alpha:.2f}) "
                f"rel_fro={rel_fro_target:.4f}->{rel_fro_quant:.4f} proxy={proxy_err:.5f} "
                f"nmse={nmse:.5f} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )
            del w_stock, w_ablit, delta, w_blend, w_q, H_data, q_tensors
            torch.cuda.empty_cache()

    summary: dict[str, Any] = {
        "blend_mode": args.blend_mode,
        "alpha": args.alpha,
        "effective_lambda_nominal": round(3.5 * args.alpha, 3),
        "n_layers": len(layers),
        "mean_rel_fro_ablit": round(sum(r["rel_fro_ablit"] for r in stats) / len(stats), 5),
        "mean_sv0_sv1_ratio": round(sum(r["sv0_sv1_ratio"] for r in stats) / len(stats), 2),
        "mean_rank1_energy": round(sum(r["rank1_energy"] for r in stats) / len(stats), 4),
        "mean_cos_out_proj": round(sum(r["cos_out_proj"] for r in stats) / len(stats), 4),
        "mean_est_lambda_out": round(sum(r["est_lambda_out"] for r in stats) / len(stats), 3),
        "total_wall_s": round(time.monotonic() - t_start, 1),
        "layers": stats,
    }

    if not args.svd_only and args.out_sidecar is not None:
        args.out_sidecar.parent.mkdir(parents=True, exist_ok=True)
        tmp_sc = args.out_sidecar.with_suffix(args.out_sidecar.suffix + ".tmp")
        save_file(out_tensors, str(tmp_sc))
        os.chmod(tmp_sc, 0o644)
        tmp_sc.replace(args.out_sidecar)
        summary.update(
            {
                "out_sidecar": str(args.out_sidecar),
                "size_mib": round(args.out_sidecar.stat().st_size / (1024 * 1024), 2),
                "mean_roundtrip_nmse": round(sum(r["roundtrip_nmse"] for r in stats) / len(stats), 6),
                "mean_proxy_err": round(sum(r["proxy_err"] for r in stats) / len(stats), 6),
                "mean_rel_fro_quant": round(sum(r["rel_fro_quant"] for r in stats) / len(stats), 5),
            }
        )
        meta_path = args.out_sidecar.with_suffix(".meta.json")
        meta_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if args.view_dir is not None:
            build_symlink_view(args.stock_dir, args.out_sidecar, args.view_dir, layers=layers)
            summary["view_dir"] = str(args.view_dir)

    print(json.dumps({k: v for k, v in summary.items() if k != "layers"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
