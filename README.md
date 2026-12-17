# mini-infer: High-Performance C++20 LLM Inference Engine

`mini-infer` is a dependency-free, modern **C++20** Transformer inference engine built from scratch that directly loads and runs **Qwen2.5-0.5B-Instruct** (`FP32` and offline `Q8_0` `.minf v2` via zero-copy `mmap`). It implements a pure-C++ **Qwen2 Byte-Level BPE Tokenizer** (100% parity with HuggingFace across 1,758+ test cases), **AVX2 + FMA + OpenMP** compute kernels, **`Q8_0` integer SIMD (`_mm256_maddubs_epi16`)**, **PagedAttention KV Cache with Copy-on-Write prefix sharing**, and **strict zero-heap-allocation decode**.

---

## Architecture

```mermaid
flowchart LR
    HF["HF safetensors + tokenizer.json"] -->|"tools/export_hf.py (--quant fp32|q8_0)"| MINF[".minf v2 (64B Header + 128B Tensor Dir + CRC32)"]
    MINF -->|"mmap zero-copy"| W["FP32 / Q8_0 Weight Views"]
    REQ["Text Prompt / --chat"] --> TOK["Pure-C++ Qwen2 BPE (NFC + 7-branch Split)"]
    TOK --> FWD["Chunked Prefill (4xM Q8 GEMM) & Decode (Fused QKV/MLP)"]
    W --> FWD
    KV["PagedKVCache (Block Pool + CoW) + ArenaAllocator"] <--> FWD
    FWD --> SMP["Zero-Alloc Top-K/Top-P Sampler"] --> OUT["Streaming UTF-8 Output"]
```

### Verified Engineering Highlights (Phases 0 – 6)
- **Exact HuggingFace Alignment**: All 26 tensors (`embedding`, `layer_00..23`, `final_norm`, `logits`) match HF `Qwen2.5-0.5B-Instruct` FP32 with worst L2 relative error **`3.838e-06`** (`< 1e-3` gate) and **`32/32`** exact greedy token match.
- **Pure-C++ Qwen2 Byte-Level BPE + Streaming UTF-8**: Zero external runtime dependencies (no `std::regex`, no JSON lib); implements Special Token splitting, UAX #15 NFC, 7-branch codepoint pre-tokenizer, min-heap BPE merges, and `StreamingDecoder` byte buffering (`1250/1250` parity with HF `AutoTokenizer`).
- **Proven Zero-Heap-Allocation Decode**: Pre-allocated 64B-aligned `ArenaAllocator` (`ArenaScope` RAII rollback), pre-reserved `PagedKVCache` block tables, and min-heap Top-K `Sampler` — verified via global `operator new` / `new[]` hooks to perform **`0` heap allocations** across 64 consecutive decode steps (spanning 4+ KV blocks, both FP32 & INT8, greedy & Top-K/Top-P sampling).
- **Offline `Q8_0` `.minf v2` + Quantization Quality**: Compresses `Qwen2.5-0.5B-Instruct` from **1,884.59 MB** (`FP32`) to **530.24 MB** (`Q8_0`, **3.55x** reduction) with Teacher-Forced Perplexity difference **`0.7893%`** (`< 1%` gate: `81.633` FP32 vs `80.989` Q8_0 on 259 tokens).
- **Batched Decode GEMM + Continuous Batching + CoW Prefix Sharing**: Merges all active sequences per step into `[B, dim]` Batched GEMMs (fused QKV & Gate/Up+SwiGLU Q8 kernels, `nb`-outer L1 tiling so 530 MB weights stream once per step) alongside `(b, h)`-parallel `PagedAttention` and `fork_sequence` Copy-on-Write — **10/10** exact greedy concurrency parity across both `FP32` and `Q8_0` even under tight-KV preemption + CoW.

---

## Verified Single-Sequence Cold-Cache Benchmarks (Phase 5)

Measured on **13th Gen Intel Core i5-13500HX (6P + 8E = 20 Threads, 24 MB L3, AVX2 + FMA)**, compiled with `g++ 14.2.0 -O3 -mavx2 -mfma -fopenmp -Wa,-muse-unaligned-vector-move`.

### 1. Real 24-Layer `Qwen2.5-0.5B-Instruct` End-to-End (`prompt=128, gen=64`, `build/bench_phase5.json`)

| Backend | Threads | Weight Size | Prefill (`tok/s`) | Decode (`tok/s`) | Decode Speedup vs Naive |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `NAIVE_FP32` | 1 | 1884.59 MB | 3.54 | 2.57 | 1.00x |
| `AVX2_FP32 + OpenMP` | 4 | 1884.59 MB | 136.16 | 20.24 | 7.87x |
| **`AVX2_INT8 (Q8_0 mmap)`** | **4** | **530.24 MB** (**3.55x** smaller) | **231.21** | **52.01** (sweep peak **54.48**) | **20.22x** (**2.57x** vs AVX2 FP32) |

### 2. P/E Heterogeneous Core Thread Sweep (`Qwen2.5-0.5B-Instruct Q8_0`, `p=128, n=64`)

| Threads | 1 | 4 | 6 | 8 | 12 | 14 | 20 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Prefill (`tok/s`)** | 68.87 | 252.65 | 271.62 | 315.11 | 348.68 | 343.58 | **368.52** |
| **Decode (`tok/s`)** | 25.38 | **54.48** | 49.88 | 51.99 | 48.96 | 45.38 | 41.95 |

> *Observation*: Compute-bound Prefill scales up to all 20 threads (`368.52 tok/s`), whereas memory-bandwidth-bound Decode saturates DDR5 bandwidth on 4 P-cores (`54.48 tok/s`) and degrades at 14–20 threads due to E-core stragglers and OpenMP barrier overhead across 24 layers.

### 3. Cold-Cache GEMV DRAM Bandwidth (`24 × 2048x2048` Rotating Pool: 384 MB FP32 / 108 MB Q8_0)

| Kernel (`threads=4`) | Latency / Matrix | Effective DRAM Bandwidth | Speedup vs Naive |
| :--- | :---: | :---: | :---: |
| `NAIVE_FP32` (1t) | 5.301 ms | — | 1.00x |
| `AVX2_FP32` (4t) | 0.783 ms | 21.41 GB/s | 6.77x |
| `AVX2_INT8 Q8_0` (4t) | **0.443 ms** | 10.65 GB/s | **11.96x** (**1.77x** vs AVX2 FP32) |

### 4. Same-Machine CPU Comparison vs Official `llama.cpp` (`b13418`, `qwen2.5-0.5b-instruct-q8_0.gguf`, `-ngl 0 -p 128 -n 64`)

| Engine / Config | Single-Thread Decode (`t=1`) | Matched `t=4` Decode | Peak Decode | Peak Prefill (`t=20`) |
| :--- | :---: | :---: | :---: | :---: |
| **`llama.cpp` (`b13418` Alderlake AVX-VNNI)** | 20.62 tok/s | 59.66 ~ 71.97 tok/s | 89.12 (`t=14`) ~ 92.65 (`t=12`) | 423.98 ~ 425.03 tok/s |
| **`mini-infer` (Portable AVX2 + OpenMP)** | **25.38 tok/s** (**1.23x**) | **54.48 tok/s** (**75.7%–91.3%**) | **54.48 tok/s** (`t=4`, **58.8%–61.1%**) | **368.52 tok/s** (**86.7%–86.9%**) |

---

## Verified Batched Serving & Paged KV Benchmarks (Phase 6)

All Phase 6 gates measured on real 24-layer **`Qwen2.5-0.5B-Instruct` (`Q8_0`)** via [`mini_infer_phase6`](benchmarks/bench_phase6.cpp) (`tools/verify_phase6.py`, `build/bench_phase6.json`, `threads=12`).

### 1. Batched Decode GEMM Scaling (`B = 1..16`, `ctx = 128`)

| Batch Size (`B`) | Serial GEMV Loop (`tok/s`) | Batched Decode GEMM (`tok/s`) | Speedup vs Serial | Batched Step Latency (`ms`) |
| :---: | :---: | :---: | :---: | :---: |
| `1` | 52.49 | 52.49 | 1.00x | 19.05 |
| `2` | 50.94 | **103.05** | **2.02x** | 19.41 |
| `4` | 53.01 | **181.49** | **3.42x** | 22.04 |
| `8` | 50.65 | **238.00** | **4.70x** | 33.61 |
| `16` | 48.81 | **209.49** | **4.29x** | 76.38 |

### 2. Continuous Batching vs Static Batching (`12` Mixed Short/Long Requests, `bs = 4`)

| Scheduler Mode | Total Steps | Throughput (`tok/s`) | Avg TTFT (`ms`) |
| :--- | :---: | :---: | :---: |
| Static Batching (`bs = 4`) | 120 | 41.12 | 2083.10 |
| **Continuous Batching (`bs = 4`)** | **65** | **60.87** (**1.48x**) | **1440.24** (**1.45x** faster) |

### 3. Paged KV Memory Capacity & Prefix Sharing + CoW

- **Gate 1 (Heterogeneous Concurrency Parity)**: `10/10` concurrent mixed requests (shared partial-block prefix + standalone sequences under tight KV budget forcing `4` recompute preemptions and `6` CoW copies) matched standalone serial greedy outputs **100% token-for-token** in both **`Q8_0`** and **`FP32`**, with `0` leaked KV blocks and peak physical utilization `0.9653 <= 1.0`.
- **Gate 3 (Fixed `64 MB` KV Budget Capacity)**: Compared against contiguous `max_seq_len = 2048` pre-allocation (`48 MiB/req` → max `1` concurrent request in `64 MB`), `PagedKVCacheManager` (`block_size = 16`, `170` blocks) simultaneously served **`16` concurrent active requests** (**`16.0x` concurrency**) at peak `128/170` blocks and `1.0000` physical utilization (`0` preemptions).
- **Gate 4 (Shared System Prompt `180` tokens × `8` Queries)**: Zero-copy `fork_sequence` + CoW (`8` tail copies) reduced peak KV blocks from `104` to `28` (**`88` saved blocks / `84.62%` KV saved**, `0.9375` peak physical utilization) and cut average TTFT from **`4810.01 ms` → `476.82 ms`** (**`10.09x` speedup**) with `100%` output parity.

---

## Quickstart

### Build (Windows MinGW / Linux GCC / Clang)
```powershell
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=g++ -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### Export Real Model (`FP32` or Offline `Q8_0`) & Run Streaming Chat
```powershell
python tools/export_hf.py --hf-dir models/Qwen2.5-0.5B-Instruct --out models/qwen2.5-0.5b-instruct-q8_0.minf --quant q8_0
.\build\mini_infer_cli.exe --model models/qwen2.5-0.5b-instruct-q8_0.minf --inspect
.\build\mini_infer_cli.exe --model models/qwen2.5-0.5b-instruct-q8_0.minf --chat --backend int8 --threads 4 --max-tokens 128
```

### Run Tests, Golden Alignment, PPL Gate & Benchmarks
```powershell
.\build\mini_infer_tests.exe
python tools/compare_golden.py
python tools/tokenizer_cases.py --check
python tools/eval_ppl.py
python tools/verify_phase6.py
.\build\mini_infer_bench.exe --json build/bench_phase5.json
powershell -ExecutionPolicy Bypass -File scripts/audit.ps1
```

---

## Repository Structure

```text
mini-infer/
├── include/mini_infer/       # Public headers (config, memory, mmap, kernels, paged_kv_cache, model, scheduler, sampler, tokenizer)
├── src/
│   ├── core/                 # 64B aligned ArenaAllocator (+ ArenaScope) & cross-platform MMapFile
│   ├── ops/                  # Naive FP32, AVX2+FMA+OpenMP FP32, Q8_0 INT8 L1-tiled GEMM & fused QKV/MLP kernels
│   ├── kv_cache/             # PagedKVCacheManager (block pool, ref-counting, CoW, parallel GQA batch decode)
│   ├── model/                # LlamaModel (chunked prefill, zero-alloc decode, forward_batch_decode, Q8_0 mmap)
│   ├── engine/               # Zero-alloc Top-K/Top-P Sampler, pure-C++ Qwen2 BPE Tokenizer, ContinuousBatchScheduler
│   └── cli/                  # mini_infer_cli (--chat, --inspect, --dump, --tokenize-batch, --eval-ppl)
├── tests/                    # 12 unit test suites (zero-alloc decode, M=600 prefill, KV conservation, CB parity)
├── benchmarks/               # bench_engine.cpp (Phase 5) & bench_phase6.cpp (Phase 6 real-model Gates 1-4)
├── tools/                    # export_hf.py, dump_reference.py, compare_golden.py, tokenizer_cases.py, eval_ppl.py, verify_phase6.py
├── scripts/                  # Reviewer audit harness (audit.ps1)
└── docs/                     # ROADMAP, PROGRESS, reviews & interview guide
```
