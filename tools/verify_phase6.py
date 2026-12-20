#!/usr/bin/env python3
"""
Phase 6 Gate Verification Script for mini-infer on real Qwen2.5-0.5B-Instruct.
Checks Gate 1 (heterogeneous concurrency/CoW/preemption parity), Gate 2 (batched scaling &
Continuous vs Static batching), Gate 3 (fixed KV budget concurrency multiplier & physical
utilization conservation <= 1.0), and Gate 4 (Prefix Sharing + CoW savings).
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def resolve_exe(root: Path, explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    candidates = [root / rel for rel in ("build/mini_infer_phase6.exe", "build/audit/mini_infer_phase6.exe", "build/mini_infer_phase6", "build/audit/mini_infer_phase6")]
    existing = [c for c in candidates if c.exists()]
    if not existing:
        raise FileNotFoundError("Could not locate mini_infer_phase6 binary in build/ or build/audit/")
    return max(existing, key=lambda p: p.stat().st_mtime)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", default=None, help="Path to mini_infer_phase6.exe")
    parser.add_argument("--model-q8", default="models/qwen2.5-0.5b-instruct-q8_0.minf")
    parser.add_argument("--model-fp32", default="models/qwen2.5-0.5b-instruct-fp32.minf")
    parser.add_argument("--out", default="build/bench_phase6.json")
    parser.add_argument("--check-only", action="store_true", help="Validate existing JSON without re-running binary")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    out_json = root / args.out

    if not args.check_only:
        exe = resolve_exe(root, args.exe)
        cmd = [str(exe), "--model-q8", str(root / args.model_q8), "--out", str(out_json)]
        fp32_path = root / args.model_fp32
        if fp32_path.exists():
            cmd.extend(["--model-fp32", str(fp32_path)])
        print("[verify_phase6] Running:", " ".join(cmd))
        proc = subprocess.run(cmd, cwd=root)
        if proc.returncode != 0:
            print(f"[verify_phase6] Binary exited with code {proc.returncode}")
            return proc.returncode

    if not out_json.exists():
        print(f"[verify_phase6] Missing output JSON: {out_json}")
        return 1

    data = json.loads(out_json.read_text(encoding="utf-8"))
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)
            print(f"  [FAIL] {msg}")
        else:
            print(f"  [PASS] {msg}")

    print("\n[verify_phase6] Validating Gate 1-4 metrics:")
    g1 = data.get("gate1_concurrency_parity", {})
    check(g1.get("q8_0_passed") is True, "Gate 1 Q8_0 concurrency parity passed")
    if "fp32_passed" in g1:
        check(g1.get("fp32_passed") is True, "Gate 1 FP32 concurrency parity passed")
    check(g1.get("total_requests", 0) >= 8, f"Gate 1 N={g1.get('total_requests')} >= 8")
    check(g1.get("exact_matches") == g1.get("total_requests"), "Gate 1 100% token-for-token exact matches")
    check(g1.get("total_preemptions", 0) > 0, f"Gate 1 triggered preemption ({g1.get('total_preemptions')})")
    check(g1.get("cow_copies", 0) > 0, f"Gate 1 triggered CoW ({g1.get('cow_copies')})")
    check(g1.get("peak_saved_blocks", 0) > 0, f"Gate 1 prefix sharing saved blocks ({g1.get('peak_saved_blocks')})")
    check(0.0 < g1.get("peak_physical_utilization", 2.0) <= 1.0,
          f"Gate 1 physical utilization conservation ({g1.get('peak_physical_utilization')} <= 1.0)")
    check(g1.get("zero_leaks") is True, "Gate 1 zero leaked KV blocks")

    scale = data.get("gate2_batch_scaling", [])
    batch_sizes = [row.get("batch_size") for row in scale]
    check(batch_sizes == [1, 2, 4, 8, 16], f"Gate 2A covers B=[1,2,4,8,16] (got {batch_sizes})")
    if scale:
        by_b = {row.get("batch_size"): row for row in scale}
        b4 = by_b.get(4, {})
        b8 = by_b.get(8, {})
        b16 = by_b.get(16, {})
        check(b8.get("batched_tok_s", 0.0) > b4.get("batched_tok_s", 0.0),
              f"Gate 2A monotonic scaling B=8 ({b8.get('batched_tok_s', 0.0):.2f}) > B=4 ({b4.get('batched_tok_s', 0.0):.2f})")
        check(b16.get("speedup", 0.0) > 2.0,
              f"Gate 2A B=16 Batched GEMM speedup {b16.get('speedup', 0.0):.2f}x > 2.0x over serial GEMV")

    c_vs_s = data.get("gate2_continuous_vs_static", {})
    check(c_vs_s.get("continuous_throughput_tok_s", 0.0) > c_vs_s.get("static_throughput_tok_s", 0.0),
          f"Gate 2B Continuous ({c_vs_s.get('continuous_throughput_tok_s'):.2f} tok/s) > Static ({c_vs_s.get('static_throughput_tok_s'):.2f} tok/s)")
    check(c_vs_s.get("continuous_avg_ttft_ms", 1e9) < c_vs_s.get("static_avg_ttft_ms", 0.0),
          f"Gate 2B Continuous avg TTFT ({c_vs_s.get('continuous_avg_ttft_ms'):.2f} ms) < Static ({c_vs_s.get('static_avg_ttft_ms'):.2f} ms)")

    g3 = data.get("gate3_fixed_memory_capacity", {})
    check(g3.get("capacity_multiplier", 0.0) >= 8.0,
          f"Gate 3 64MB KV capacity multiplier {g3.get('capacity_multiplier'):.1f}x >= 8x")
    check(0.0 < g3.get("peak_physical_utilization", 2.0) <= 1.0,
          f"Gate 3 physical utilization <= 1.0 ({g3.get('peak_physical_utilization'):.4f})")

    g4 = data.get("gate4_prefix_sharing", {})
    check(g4.get("parity_passed") is True, "Gate 4 prefix sharing output parity passed")
    check(g4.get("shared_prefix_tokens", 0) >= 128,
          f"Gate 4 shared prefix length {g4.get('shared_prefix_tokens', 0)} >= 128 tokens")
    net_saved = g4.get("peak_blocks_no_sharing", 0) - g4.get("peak_blocks_with_sharing", 0)
    check(g4.get("saved_blocks", 0) == net_saved and net_saved > 0,
          f"Gate 4 net saved physical blocks ({g4.get('saved_blocks')} == {net_saved})")
    expected_pct = 100.0 * net_saved / max(1, g4.get("peak_blocks_no_sharing", 1))
    check(abs(g4.get("kv_memory_saved_pct", 0.0) - expected_pct) < 0.05,
          f"Gate 4 net KV saved {g4.get('kv_memory_saved_pct', 0.0):.2f}% matches {expected_pct:.2f}%")
    check(g4.get("cow_copies", 0) > 0, f"Gate 4 CoW tail copies ({g4.get('cow_copies')})")
    check(g4.get("ttft_speedup", 0.0) > 1.2, f"Gate 4 TTFT speedup {g4.get('ttft_speedup'):.2f}x > 1.2x")
    check(0.0 < g4.get("peak_physical_utilization", 2.0) <= 1.0,
          f"Gate 4 physical utilization <= 1.0 ({g4.get('peak_physical_utilization'):.4f})")

    if failures:
        print(f"\n[verify_phase6] FAILED ({len(failures)} failures)")
        return 1
    print("\n[verify_phase6] ALL PHASE 6 GATES PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
