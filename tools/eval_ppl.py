#!/usr/bin/env python3
"""
Phase 5 Gate: Teacher-Forced Perplexity (PPL) quality check between
FP32 and Q8_0 on >= 256 tokens of real Chinese + English text.
Passes (exit 0) iff |PPL(Q8_0) - PPL(FP32)| / PPL(FP32) < 0.01 (1%).
"""

import argparse
import re
import struct
import subprocess
import sys
from pathlib import Path

from transformers import AutoTokenizer


def find_cli_exe(root: Path) -> Path:
    candidates = [
        root / "build" / "mini_infer_cli.exe",
        root / "build" / "audit" / "mini_infer_cli.exe",
        root / "build" / "mini_infer_cli",
        root / "build" / "audit" / "mini_infer_cli",
    ]
    existing = [c for c in candidates if c.exists()]
    if not existing:
        raise FileNotFoundError(f"Could not find mini_infer_cli binary in {candidates}")
    return max(existing, key=lambda p: p.stat().st_mtime)


def run_ppl(cli_exe: Path, model_path: Path, backend: str, tok_bin: Path, threads: int = 8) -> float:
    cmd = [
        str(cli_exe),
        "--model", str(model_path),
        "--backend", backend,
        "--threads", str(threads),
        "--eval-ppl", str(tok_bin),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(proc.stdout.strip())
    if proc.returncode != 0:
        print(proc.stderr)
        raise RuntimeError(f"CLI exited with {proc.returncode}")
    m = re.search(r"ppl=([0-9]+\.[0-9]+)", proc.stdout)
    if not m:
        raise RuntimeError(f"Could not parse ppl from output: {proc.stdout}")
    return float(m.group(1))


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Evaluate Teacher-Forced PPL of FP32 vs Q8_0 .minf models")
    parser.add_argument("--hf-dir", default=str(root / "models" / "Qwen2.5-0.5B-Instruct"))
    parser.add_argument("--fp32-model", default=str(root / "models" / "qwen2.5-0.5b-instruct-fp32.minf"))
    parser.add_argument("--q8-model", default=str(root / "models" / "qwen2.5-0.5b-instruct-q8_0.minf"))
    parser.add_argument("--max-diff", type=float, default=0.01, help="Max relative PPL diff (default 0.01 = 1%)")
    args = parser.parse_args()

    model_dir = Path(args.hf_dir)
    fp32_minf = Path(args.fp32_model)
    q8_minf = Path(args.q8_model)

    for p in (model_dir, fp32_minf, q8_minf):
        if not p.exists():
            print(f"[FAIL] Missing {p}")
            return 1

    passage = (
        "Modern large language model inference is fundamentally split into two distinct regimes: "
        "compute-bound prefill and memory-bandwidth-bound autoregressive decode. "
        "During prefill, processing a long user prompt enables high arithmetic intensity through "
        "batched matrix-matrix multiplication (GEMM), where register tiling and cache reuse allow "
        "CPUs and GPUs to saturate compute units. Conversely, during token-by-token generation, "
        "each step multiplies a matrix by a single activation vector (GEMV), yielding an arithmetic "
        "intensity near 0.5 FLOPs per byte in FP32. Consequently, weight quantization such as symmetric "
        "group-wise INT8 (Q8_0) reduces DRAM traffic by over 3.5x while preserving numerical fidelity.\n\n"
        "在现代大模型推理引擎中，PagedAttention 通过固定大小的物理块池与逻辑页表消除了连续预分配带来的"
        "内外部碎片问题，并支持基于引用计数的写时复制（Copy-on-Write）系统提示词前缀共享。"
        "结合迭代级 Continuous Batching 调度器与预分配对齐的 Arena 内存池，引擎可以在单机有限内存下"
        "稳定服务长上下文与高并发请求，同时避免推理热路径中的动态堆分配抖动与缓存伪共享。"
    )

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    ids = tok.encode(passage, add_special_tokens=False)
    print(f"Encoded PPL evaluation text: {len(ids)} tokens (>= 256 required)")
    assert len(ids) >= 256, f"Expected >= 256 tokens, got {len(ids)}"

    tok_bin = root / "build" / "ppl_tokens.bin"
    tok_bin.parent.mkdir(parents=True, exist_ok=True)
    with open(tok_bin, "wb") as f:
        f.write(struct.pack("<I", len(ids)))
        f.write(struct.pack(f"<{len(ids)}i", *ids))

    cli_exe = find_cli_exe(root)
    ppl_fp32 = run_ppl(cli_exe, fp32_minf, "avx2", tok_bin, threads=8)
    ppl_q8 = run_ppl(cli_exe, q8_minf, "int8", tok_bin, threads=8)

    rel_diff = abs(ppl_q8 - ppl_fp32) / ppl_fp32
    print(f"PPL comparison: FP32={ppl_fp32:.6f}, Q8_0={ppl_q8:.6f}, rel_diff={rel_diff * 100:.4f}%")
    if rel_diff < args.max_diff:
        print(f"[PASS] Phase 5/9 PPL Gate: Q8_0 vs FP32 relative difference < {args.max_diff * 100:.2f}%!")
        return 0
    print(f"[FAIL] Phase 5/9 PPL Gate: relative difference >= {args.max_diff * 100:.2f}%")
    return 1


if __name__ == "__main__":
    sys.exit(main())
