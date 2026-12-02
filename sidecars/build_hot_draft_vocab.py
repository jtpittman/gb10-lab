#!/usr/bin/env python3
"""Build tile-aligned (`% 64 == 0`) MTP draft token subsets for Qwen3.8-Flash-Next on TensorFold (`TF_FLASHNEXT_DRAFT_VOCAB`)."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer


def parse_default_ids(path: Path) -> list[int]:
    raw = path.read_text(encoding="utf-8")
    return sorted({int(tok) for tok in re.split(r"[\s,]+", raw.strip()) if tok})


def collect_files(roots: list[str], max_file_bytes: int = 2_000_000) -> list[str]:
    exts = {".py", ".md", ".zig", ".rs", ".ts", ".js", ".sh", ".json", ".yaml", ".toml"}
    skip_dirs = {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "target",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".system_generated",
    }
    found: set[str] = set()
    for root in roots:
        p = Path(root)
        if not p.exists():
            continue
        if p.is_file():
            found.add(str(p.resolve()))
            continue
        for dirpath, dirnames, filenames in os.walk(p):
            dirnames[:] = [d for d in dirnames if d not in skip_dirs and not d.startswith(".cache")]
            for fn in filenames:
                if os.path.splitext(fn)[1] in exts:
                    full = os.path.abspath(os.path.join(dirpath, fn))
                    try:
                        if os.path.getsize(full) <= max_file_bytes:
                            found.add(full)
                    except OSError:
                        continue
    return sorted(found)


def count_tokens(tok: Tokenizer, files: list[str], max_chars_per_file: int = 120_000) -> tuple[Counter[int], int]:
    counts: Counter[int] = Counter()
    total = 0
    texts: list[str] = []
    for path in files:
        try:
            with open(path, encoding="utf-8", errors="ignore") as fh:
                chunk = fh.read(max_chars_per_file)
            if chunk:
                texts.append(chunk)
        except OSError:
            continue
    for idx in range(0, len(texts), 128):
        for enc in tok.encode_batch(texts[idx : idx + 128], add_special_tokens=False):
            counts.update(enc.ids)
            total += len(enc.ids)
    return counts, total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", required=True, type=Path, help="Path to Qwen3.8 tokenizer.json")
    ap.add_argument("--default-vocab", required=True, type=Path, help="Path to TensorFold draft_vocab_default.txt")
    ap.add_argument("--out-dir", required=True, type=Path, help="Directory to write hot_vocab_<Nk>.txt + manifest.json")
    ap.add_argument(
        "--corpus-root",
        action="append",
        default=[],
        help="Corpus directory to mine token frequencies from (repeatable)",
    )
    ap.add_argument(
        "--sizes",
        default="16384,24576,32768",
        help="Comma-separated target vocab sizes (each must be a multiple of 64)",
    )
    args = ap.parse_args()

    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
    for sz in sizes:
        if sz <= 0 or sz % 64 != 0:
            raise SystemExit(f"Target size {sz} must be a positive multiple of 64")

    tok = Tokenizer.from_file(str(args.tokenizer))
    default_ids = parse_default_ids(args.default_vocab)
    default_set = set(default_ids)

    files = collect_files(args.corpus_root)
    train_files = [f for i, f in enumerate(files) if i % 3 != 0]
    heldout_files = [f for i, f in enumerate(files) if i % 3 == 0]

    train_freq, train_tot = count_tokens(tok, train_files)
    test_freq, test_tot = count_tokens(tok, heldout_files)

    # Always keep special/chat/tool/think control tokens (>= 248000) present in default_ids,
    # then rank remaining candidate IDs by (-empirical_count, bpe_token_id).
    mandatory_special = [tid for tid in default_ids if tid >= 248000]
    candidates = sorted(
        [tid for tid in default_ids if tid < 248000],
        key=lambda tid: (-train_freq[tid], tid),
    )
    ranked = mandatory_special + candidates

    base_cov = (
        sum(c for tid, c in test_freq.items() if tid in default_set) / test_tot * 100.0
        if test_tot
        else 0.0
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "default_vocab_count": len(default_ids),
        "corpus_files_total": len(files),
        "train_tokens": train_tot,
        "heldout_tokens": test_tot,
        "default_79k_heldout_coverage_pct": round(base_cov, 4),
        "variants": {},
    }

    for sz in sizes:
        chosen = sorted(ranked[:sz])
        assert len(chosen) == sz and len(set(chosen)) == sz
        chosen_set = set(chosen)
        cov = (
            sum(c for tid, c in test_freq.items() if tid in chosen_set) / test_tot * 100.0
            if test_tot
            else 0.0
        )
        chain6 = (cov / 100.0) ** 6 * 100.0
        affine4_mb = sz * 2560 * 5 / 8 / 1e6
        label = f"{sz // 1024}k"
        out_path = args.out_dir / f"hot_vocab_{label}.txt"
        out_path.write_text("\n".join(str(tid) for tid in chosen) + "\n", encoding="utf-8")
        manifest["variants"][label] = {
            "count": sz,
            "file": out_path.name,
            "affine4_mb": round(affine4_mb, 2),
            "bf16_mb": round(sz * 2560 * 2 / 1e6, 2),
            "heldout_per_token_coverage_pct": round(cov, 4),
            "est_6tok_chain_survival_pct": round(chain6, 2),
        }
        print(
            f"Wrote {out_path} ({sz:,} IDs, {affine4_mb:.1f} MB affine4): "
            f"held-out={cov:.3f}% (vs {base_cov:.3f}% @ 79.6k), 6-tok survival={chain6:.1f}%"
        )

    (args.out_dir / "hot_vocab_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
