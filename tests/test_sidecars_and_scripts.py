"""Tests for MXFP8 QSA sidecar blending, MTP draft vocab tables, client workspace paths, and shell scripts."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SIDECARS_DIR = REPO_ROOT / "sidecars"
BENCH_DIR = REPO_ROOT / "bench"
for d in (SIDECARS_DIR, BENCH_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import client  # noqa: E402


def test_hot_vocab_tables_sorted_unique_and_tile_aligned() -> None:
    vocab_dir = SIDECARS_DIR / "vocab"
    manifest = json.loads((vocab_dir / "hot_vocab_manifest.json").read_text(encoding="utf-8"))
    assert manifest["default_vocab_count"] == 79591
    for label, expected in (("16k", 16384), ("24k", 24576), ("32k", 32768), ("48k", 49152)):
        meta = manifest["variants"][label]
        assert meta["count"] == expected
        assert expected % 64 == 0
        lines = (vocab_dir / meta["file"]).read_text(encoding="utf-8").splitlines()
        ids = [int(x) for x in lines if x.strip()]
        assert len(ids) == expected
        assert ids == sorted(set(ids))
        assert ids[0] >= 0 and ids[-1] < 248320


def test_hot_vocab_rejects_unaligned_size() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(SIDECARS_DIR / "build_hot_draft_vocab.py"),
            "--tokenizer",
            "/nonexistent/tokenizer.json",
            "--default-vocab",
            "/nonexistent/default.txt",
            "--out-dir",
            "/tmp/unused",
            "--sizes",
            "1000",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "multiple of 64" in proc.stderr or "multiple of 64" in proc.stdout


def test_workspace_tool_blocks_path_traversal() -> None:
    with tempfile.TemporaryDirectory() as td:
        err = client.execute_workspace_tool(pathlib.Path(td), "read_file", {"path": "../../etc/passwd"})
        assert err.startswith("ERROR:")


def test_mxfp8_qsa_blend_quantizer_and_view_builder() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    import torch
    from safetensors.torch import save_file

    import build_qsa_blend_sidecar as bq  # type: ignore[import-not-found]

    torch.manual_seed(42)
    x = torch.randn(64, 128, dtype=torch.float32) * 0.03
    q_w, q_s = bq.quant_mxfp8_g32_mse(x)
    assert q_w.dtype == torch.float8_e4m3fn and tuple(q_w.shape) == (64, 128)
    assert q_s.dtype == torch.uint8 and tuple(q_s.shape) == (64, 4)
    recon = bq.dequant_mxfp8_g32(q_w, q_s)
    rel_err = (torch.linalg.norm(recon - x) / torch.linalg.norm(x)).item()
    assert rel_err < 0.05

    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        stock = root / "stock"
        (stock / "tensors").mkdir(parents=True)
        (stock / "config.json").write_text('{"model_type":"qwen4_exp"}\n')
        stock_tensors = {}
        ablit_tensors = {}
        wm = {}
        for lyr in bq.QSA_LAYERS:
            kw = f"{bq.PREFIX}{lyr}.self_attn.o_proj.weight"
            ks = f"{bq.PREFIX}{lyr}.self_attn.o_proj.weight_scale"
            ws_f32 = torch.full((8, 64), 0.02, dtype=torch.float32)
            wa_f32 = torch.full((8, 64), 0.06, dtype=torch.float32)
            stock_tensors[kw], stock_tensors[ks] = bq.quant_mxfp8_g32_mse(ws_f32)
            ablit_tensors[kw], ablit_tensors[ks] = bq.quant_mxfp8_g32_mse(wa_f32)
            wm[kw] = "tensors/model-00001-of-00001.safetensors"
            wm[ks] = "tensors/model-00001-of-00001.safetensors"
        save_file(stock_tensors, str(stock / "tensors" / "model-00001-of-00001.safetensors"))
        (stock / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))

        ablit_sc = root / "house-qsa.safetensors"
        save_file(ablit_tensors, str(ablit_sc))

        out_sc = root / "sidecars" / "house-qsa-alpha05.safetensors"
        view = root / "view-a05"
        res = bq.blend_sidecar(stock, ablit_sc, out_sc, view, alpha=0.5)
        assert res["max_rel_quant_err"] < 0.05
        view_wm = json.loads((view / "model.safetensors.index.json").read_text())["weight_map"]
        assert all(v == "tensors/house-qsa-alpha05.safetensors" for v in view_wm.values())
        assert (view / "tensors" / "house-qsa-alpha05.safetensors").is_file()


def test_serving_scripts_syntax_and_dry_run() -> None:
    serving = REPO_ROOT / "serving"
    scripts = [
        serving / "run-tensorfold.sh",
        serving / "run-inkling.sh",
        serving / "run-qwen4.sh",
        serving / "mps-dual.sh",
        serving / "enforce-egress-drop.sh",
        serving / "llama-swap" / "run-gb10-llm.sh",
        serving / "llama-swap" / "enforce-egress-drop.sh",
    ]
    for sc in scripts:
        chk = subprocess.run(["bash", "-n", str(sc)], capture_output=True, text=True)
        assert chk.returncode == 0, f"bash -n failed on {sc}: {chk.stderr}"

    tf_dry = subprocess.run(
        ["bash", str(serving / "run-tensorfold.sh"), "ablit-a05-bf16", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    out_tf = tf_dry.stdout
    assert "--kv-cache bf16" in out_tf
    assert "--decode-share" in out_tf
    assert "TF_FLASHNEXT_TREE_BRANCH=1" in out_tf

    q27_dry = subprocess.run(
        ["bash", str(serving / "run-tensorfold.sh"), "qwen27b-4bit", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--drafter-bits 4" in q27_dry.stdout
    assert "--loop-guard" in q27_dry.stdout
    assert "--kv-cache bf16" in q27_dry.stdout

    ink_dry = subprocess.run(
        ["bash", str(serving / "run-inkling.sh"), "sglang-mxfp8", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--speculative-algorithm DSPARK" in ink_dry.stdout
    assert "--speculative-dspark-lm-head-dtype mxfp8" in ink_dry.stdout

    mps_dry = subprocess.run(
        ["bash", str(serving / "mps-dual.sh"), "start", "qwen27b", "inkling", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=70" in mps_dry.stdout
    assert "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=30" in mps_dry.stdout
    assert "--drafter-bits 4" in mps_dry.stdout

    q4_nextn = subprocess.run(
        ["bash", str(serving / "run-qwen4.sh"), "sglang-nextn", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--speculative-algorithm NEXTN" in q4_nextn.stdout
    assert "--reasoning-parser qwen4" in q4_nextn.stdout

    q4_dflash = subprocess.run(
        ["bash", str(serving / "run-qwen4.sh"), "sglang-dflash2", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--speculative-algorithm DFLASH" in q4_dflash.stdout
    assert "--speculative-draft-kv-cache-dtype bf16" in q4_dflash.stdout
    assert "--disable-radix-cache" in q4_dflash.stdout
    assert "--enable-custom-logit-processor" in q4_dflash.stdout
