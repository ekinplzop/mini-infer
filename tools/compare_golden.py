#!/usr/bin/env python3
"""
Phase 3 Gate: Compare C++ mini_infer_cli FP32 layer outputs and 32-token greedy decode
against HuggingFace Qwen2.5-0.5B-Instruct golden reference.

Exits 0 iff:
  - Every layer (embedding, layer_00..23, final_norm) relative L2 error < 1e-3
    and max relative error < 1e-3
  - Final logits top-1 token matches HF
  - All 32 greedy generated tokens match HF 100%
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def find_cli_exe(root: Path) -> Path:
    candidates = [
        root / "build" / "audit" / "mini_infer_cli.exe",
        root / "build" / "mini_infer_cli.exe",
        root / "build" / "audit" / "mini_infer_cli",
        root / "build" / "mini_infer_cli",
    ]
    existing = [c for c in candidates if c.exists()]
    if not existing:
        raise FileNotFoundError(f"Could not find mini_infer_cli binary in {candidates}")
    return max(existing, key=lambda p: p.stat().st_mtime)


def metrics(cpp_arr: np.ndarray, hf_arr: np.ndarray) -> tuple[float, float, float, float]:
    diff = cpp_arr - hf_arr
    l2_rel = float(np.linalg.norm(diff) / (np.linalg.norm(hf_arr) + 1e-12))
    max_abs = float(np.max(np.abs(diff)))
    max_rel = float(max_abs / (np.max(np.abs(hf_arr)) + 1e-12))
    denom = float(np.linalg.norm(cpp_arr) * np.linalg.norm(hf_arr))
    cos_sim = float(np.dot(cpp_arr.ravel(), hf_arr.ravel()) / denom) if denom > 0 else 1.0
    return l2_rel, max_rel, max_abs, cos_sim


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Compare mini_infer_cli layer outputs and greedy tokens vs HF")
    parser.add_argument("--golden-dir", default=str(root / "tests" / "golden_hf"))
    parser.add_argument("--model", default=str(root / "models" / "qwen2.5-0.5b-instruct-fp32.minf"))
    parser.add_argument("--dump-dir", default=str(root / "build" / "golden_cpp_dump"))
    parser.add_argument("--backend", default="avx2", choices=["naive", "avx2", "int8"])
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()

    golden_dir = Path(args.golden_dir)
    minf_path = Path(args.model)
    dump_dir = Path(args.dump_dir)

    if not (golden_dir / "meta.json").exists():
        print(f"[FAIL] Missing HF golden data in {golden_dir}. Run tools/dump_reference.py first.")
        return 1
    if not minf_path.exists():
        print(f"[FAIL] Missing .minf model at {minf_path}. Run tools/export_hf.py first.")
        return 1

    with open(golden_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    cli_exe = find_cli_exe(root)
    prompt_csv = ",".join(str(t) for t in meta["prompt_tokens"])

    cmd = [
        str(cli_exe),
        "--model", str(minf_path),
        "--tokens", prompt_csv,
        "--backend", args.backend,
        "--max-tokens", str(args.max_tokens),
        "--temp", "0",
        "--dump", str(dump_dir),
    ]
    print(f"Running C++ CLI: {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        print(f"[FAIL] mini_infer_cli exited with {proc.returncode}")
        return 1

    names = ["embedding"] + [f"layer_{l:02d}" for l in range(meta["n_layers"])] + ["final_norm"]
    all_ok = True
    worst_l2 = 0.0
    worst_max_rel = 0.0

    print(f"\n{'Tensor':<14} {'L2_RelErr':>12} {'Max_RelErr':>12} {'Max_AbsErr':>12} {'CosSim':>12} {'Status':>8}")
    print("-" * 74)
    for name in names:
        hf_arr = np.load(golden_dir / f"{name}.npy").astype(np.float32)
        cpp_raw = np.fromfile(dump_dir / f"{name}.bin", dtype=np.float32)
        if cpp_raw.size != hf_arr.size:
            print(f"{name:<14} SIZE MISMATCH cpp={cpp_raw.size} vs hf={hf_arr.size}")
            all_ok = False
            continue
        cpp_arr = cpp_raw.reshape(hf_arr.shape)
        l2_rel, max_rel, max_abs, cos_sim = metrics(cpp_arr, hf_arr)
        worst_l2 = max(worst_l2, l2_rel)
        worst_max_rel = max(worst_max_rel, max_rel)
        ok = (l2_rel < 1e-3) and (max_rel < 1e-3)
        if not ok:
            all_ok = False
        print(f"{name:<14} {l2_rel:>12.3e} {max_rel:>12.3e} {max_abs:>12.3e} {cos_sim:>12.7f} {'PASS' if ok else 'FAIL':>8}")

    hf_logits = np.load(golden_dir / "logits.npy").astype(np.float32)
    cpp_logits = np.fromfile(dump_dir / "logits.bin", dtype=np.float32)
    l2_rel, max_rel, max_abs, cos_sim = metrics(cpp_logits, hf_logits)
    hf_top1 = int(np.argmax(hf_logits))
    cpp_top1 = int(np.argmax(cpp_logits))
    logits_ok = (l2_rel < 1e-3) and (hf_top1 == cpp_top1)
    if not logits_ok:
        all_ok = False
    print(f"{'logits':<14} {l2_rel:>12.3e} {max_rel:>12.3e} {max_abs:>12.3e} {cos_sim:>12.7f} {'PASS' if logits_ok else 'FAIL':>8}")
    print(f"\nLogits top-1: C++={cpp_top1} vs HF={hf_top1}")

    with open(dump_dir / "greedy_tokens.json", "r", encoding="utf-8") as f:
        cpp_gen = json.load(f)["generated_tokens"]
    hf_gen = meta["greedy_32_tokens"][:args.max_tokens]
    matches = sum(1 for a, b in zip(cpp_gen, hf_gen) if a == b)
    tokens_ok = (len(cpp_gen) == len(hf_gen)) and (cpp_gen == hf_gen)
    if not tokens_ok:
        all_ok = False

    print(f"Greedy {len(hf_gen)}-token match: {matches}/{len(hf_gen)}")
    print(f"  HF : {hf_gen}")
    print(f"  C++: {cpp_gen}")
    print(f"  Decoded text (HF): {meta['greedy_32_text']!r}")
    print(f"Summary: worst_L2_rel={worst_l2:.3e}, worst_max_rel={worst_max_rel:.3e}, gate={'PASS' if all_ok else 'FAIL'}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
