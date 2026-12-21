# mini-infer: High-Performance C++20 LLM Inference Engine

![CI](https://github.com/ekinplzop/mini-infer/actions/workflows/ci.yml/badge.svg)

`mini-infer` is a dependency-free, modern **C++20** Transformer inference engine built from scratch that directly loads and runs **Qwen2.5-0.5B-Instruct**, **Qwen2.5-1.5B-Instruct**, and **Llama-3.2-1B-Instruct** (`FP32` and offline `Q8_0` `.minf v2` via zero-copy `mmap`). It implements a pure-C++ **Qwen2 & Llama-3 (`tiktoken`) Byte-Level BPE Tokenizer** (100.0% parity with HuggingFace across 3,000+ test cases), **Llama-3 piecewise frequency RoPE scaling**, **AVX2 + FMA + OpenMP** compute kernels, **`Q8_0` integer SIMD (`_mm256_maddubs_epi16`)**, **PagedAttention KV Cache with Copy-on-Write prefix sharing**, and **strict zero-heap-allocation decode**.

## Supported Models (Verified Real-Model Matrix)

Measured on **Intel Core i5-13500HX (6P + 8E, 24 MB L3, AVX2 + FMA)**, `p=128, n=64`, `Q8_0` `t=4` P-core affinity (`High`, `0x0FFF`):

| Model | Arch / GQA | `Q8_0` Weight MB (`mmap`) | HF FP32 Max L2 Err / Greedy | Tokenizer Parity vs HF | `Q8_0` PPL Diff | Prefill (`t=4`) | Decode (`t=4`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B-Instruct`** | 24L, `d=896`, 14:2, QKV bias | **530.24 MB** (`3.55x`) | `6.083e-6` / **`32/32`** | **`1,758/1,758`** (100%) | **`0.7893%`** | **204.64 tok/s** (20t peak `368.52`) | **52.69 tok/s** (sweep peak `54.48`) |
| **`Llama-3.2-1B-Instruct`** | 16L, `d=2048`, 32:8, Llama-3 RoPE | **1,326.07 MB** (`3.54x`) | `2.135e-6` / **`32/32`** | **`1,290/1,290`** (100%) | **`0.1917%`** | **87.57 tok/s** | **25.02 tok/s** |
| **`Qwen2.5-1.5B-Instruct`** | 28L, `d=1536`, 12:2, QKV bias | **1,656.62 MB** (`3.55x`) | `3.239e-5` / **`32/32`** | **`1,250/1,250`** (100%) | **`1.0143%`** | **61.32 tok/s** | **20.07 tok/s** |

> *Effective DDR5 Decode Bandwidth Consistency*: `530×52.7 ≈ 27.3 GB/s`, `1326×25.0 ≈ 32.4 GB/s`, `1657×20.1 ≈ 32.5 GB/s` — confirming decode throughput scales inversely with `Q8_0` weight size right against the DRAM bandwidth ceiling.

*(Cross-platform CI configured via [`.github/workflows/ci.yml`](.github/workflows/ci.yml) for `ubuntu-latest` GCC and `windows-latest` MSYS2 MinGW64 `-Werror` builds + `mini_infer_tests`.)*

---

## Architecture

```mermaid
flowchart LR
    HF["HF safetensors + tokenizer.json"] -->|"tools/export_hf.py (--quant fp32|q8_0)"| MINF[".minf v2 (64B Header + 128B Tensor Dir + CRC32)"]
    MINF -->|"mmap zero-copy"| W["FP32 / Q8_0 Weight Views"]
    REQ["Text Prompt / --chat"] --> TOK["Pure-C++ Qwen2 & Llama-3 BPE (NFC/No-NFC + 7-branch Split)"]
    TOK --> FWD["Chunked Prefill (4xM Q8 GEMM) & Decode (Fused QKV/MLP)"]
    W --> FWD
    KV["PagedKVCache (Block Pool + CoW) + ArenaAllocator"] <--> FWD
    FWD --> SMP["Zero-Alloc Top-K/Top-P Sampler"] --> OUT["Streaming UTF-8 Output"]
```

### Verified Engineering Highlights (Phases 0 – 8)
- **Exact HuggingFace Alignment**: All 26 tensors (`embedding`, `layer_00..23`, `final_norm`, `logits`) match HF `Qwen2.5-0.5B-Instruct` FP32 with worst L2 relative error **`6.083e-06`** (`< 1e-3` gate) and **`32/32`** exact greedy token match.
- **Pure-C++ Qwen2 Byte-Level BPE + Streaming UTF-8**: Zero external runtime dependencies (no `std::regex`, no JSON lib); implements Special Token splitting, UAX #15 NFC, 7-branch codepoint pre-tokenizer, min-heap BPE merges, and `StreamingDecoder` byte buffering (`1250/1250` parity gate + `508/508` adversarial blind test = **`1,758/1,758`** 100% match with HF `AutoTokenizer`).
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

### 5. Matched P-Core `B=8` Batched Decode vs `llama-batched-bench` (`Qwen2.5-0.5B-Instruct Q8_0`, `-ngl 0 -npp 128 -ntg 64`)

*(Both engines pinned to P-cores `0x0FFF`, `High` priority to avoid Win11 EcoQoS background throttling)*

| Threads | Batch (`B`) | `llama-batched-bench` (`AVX-VNNI`) | `mini-infer` (Portable AVX2) | `mini-infer / llama.cpp` |
| :---: | :---: | :---: | :---: | :---: |
| **`t = 4`** | `B = 1` | 43.24 tok/s | **49.77 tok/s** | **1.15x** |
| **`t = 4`** | **`B = 8`** | 181.49 tok/s | **169.38 tok/s** (`3.40x` scaling) | **93.3%** |
| **`t = 12`** | `B = 1` | 77.12 tok/s | 43.33 tok/s | 56.2% |
| **`t = 12`** | **`B = 8`** | 281.55 tok/s | **217.56 tok/s** (**`5.02x` scaling**) | **77.3%** |

## Verified Batched Serving & Paged KV Benchmarks (Phase 6 / 8)

All Phase 6 gates measured on real 24-layer **`Qwen2.5-0.5B-Instruct` (`Q8_0`)** via [`bench_phase6.cpp`](benchmarks/bench_phase6.cpp) (`python tools/verify_phase6.py`, `build/bench_phase6.json`, `threads=12`).

> **Note on Windows 11 EcoQoS**: Background CLI invocations on hybrid Intel laptops may trigger Intel Thread Director EcoQoS (~50% clock throttling), yielding lower absolute `tok/s` while preserving batching/scheduling speedup ratios. Both active-clock peak measurements (`4c61177` / Review 4) and the latest background `build/bench_phase6.json` metrics are reported transparently below.

### 1. Batched Decode GEMM Scaling (`B = 1..16`, `ctx = 128`)

| Batch Size (`B`) | Serial GEMV Loop (Active / EcoQoS) | Batched Decode GEMM (Active / EcoQoS) | Speedup vs Serial |
| :---: | :---: | :---: | :---: |
| `1` | 52.49 / 25.98 tok/s | 52.49 / 25.98 tok/s | 1.00x / 1.00x |
| `2` | 50.94 / 21.98 tok/s | **103.05** / 31.31 tok/s | **2.02x** / 1.43x |
| `4` | 53.01 / 25.46 tok/s | **181.49** / 48.36 tok/s | **3.42x** / 1.90x |
| `8` | 50.65 / 24.77 tok/s | **238.00** / 67.05 tok/s | **4.70x** / 2.71x |
| `16` | 48.81 / 25.69 tok/s | **209.49** / **71.38** tok/s | **4.29x** / **2.78x** |

### 2. Continuous Batching vs Static Batching (`12` Mixed Short/Long Requests, `bs = 4`)

*(Fair comparison: both Static and Continuous modes execute `LlamaModel::forward_batch_decode`)*

| Scheduler Mode | Total Steps | Throughput (`tok/s`, Latest JSON / Active) | Avg TTFT (`ms`, Latest JSON / Active) |
| :--- | :---: | :---: | :---: |
| Static Batching (`bs = 4`) | 120 | 29.40 / 41.12 | 3852.11 / 2083.10 |
| **Continuous Batching (`bs = 4`)** | **65** | **73.71 (2.51x)** / **60.87 (1.48x)** | **1152.32 (3.34x faster)** / **1440.24 (1.45x faster)** |

### 3. Paged KV Memory Capacity & Prefix Sharing + CoW

- **Gate 1 (Heterogeneous Concurrency Parity)**: `10/10` concurrent mixed requests (shared partial-block prefix + standalone sequences under tight KV budget forcing `4` recompute preemptions and `6` CoW copies) matched standalone serial greedy outputs **100% token-for-token** in both **`Q8_0`** and **`FP32`**, with `0` leaked KV blocks and peak physical utilization `0.9653 <= 1.0`.
- **Gate 3 (Fixed `64 MB` KV Budget Capacity)**: Compared against contiguous `max_seq_len = 2048` pre-allocation (`48 MiB/req` → max `1` concurrent request in `64 MB`), `PagedKVCacheManager` (`block_size = 16`, `170` blocks) simultaneously served **`16` concurrent active requests** (**`16.0x` concurrency**) at peak `128/170` blocks and `1.0000` physical utilization (`0` preemptions).
- **Gate 4 (Shared System Prompt `180` tokens × `8` Queries)**: Zero-copy `fork_sequence` + CoW (`8` tail copies) reduced peak physical KV blocks from `104` to `28` (**net saved `76` physical blocks / `73.08%` net KV memory saved**, across `88` reused child prefix block references, `0.9375` peak physical utilization) and cut average TTFT from **`4615.95 ms` → `456.37 ms`** (**`10.11x` speedup**) with `100%` output parity.

---

## Real Multi-Turn CLI Chat & Code Generation Demo

Captured directly from `mini_infer_cli.exe --model models/qwen2.5-0.5b-instruct-q8_0.minf --chat --backend int8 --threads 4 --temp 0 --max-tokens 192` showing zero-copy `Q8_0 mmap`, pure-C++ Chinese/English BPE tokenization, C++ code generation, and **incremental `PagedKVCacheManager` reuse across turns**:

```text
[mini-infer chat] Backend=AVX2_INT8 (type /exit or EOF to quit)
User> 请记住暗号：天青色等烟雨。只回复“收到”两个字。
[chat] Turn 1: reusing 0 KV tokens from cache, prefilling 49 new tokens
Assistant: 收到
[chat] Turn 1 generated 1 tokens (prefill=828.1 ms, decode=36.0 ms, kv_len=50)

User> 我刚才让你记住的暗号是什么？
[chat] Turn 2: reusing 50 KV tokens from cache, prefilling 19 new tokens
Assistant: 我刚才让你记住的暗号是“天青色等烟雨”。
[chat] Turn 2 generated 16 tokens (prefill=334.2 ms, decode=606.2 ms, kv_len=85)

User> Write a short C++ function int sum_1_to_n(int n) using a loop.
[chat] Turn 3: reusing 85 KV tokens from cache, prefilling 29 new tokens
Assistant: Certainly! Below is a simple C++ function that calculates the sum of the first `n` natural numbers using a loop:

```cpp
#include <iostream>

// Function to calculate the sum of the first n natural numbers
int sum_1_to_n(int n) {
    int sum = 0;
    for (int i = 1; i <= n; ++i) {
        sum += i;
    }
    return sum;
}

int main() {
    int n = 10; // Example value for n
    int result = sum_1_to_n(n);
    std::cout << "The sum of the first " << n << " natural numbers is: " << result << std::endl;
    return 0;
}
```
[chat] Turn 3 generated 192 tokens (prefill=413.7 ms, decode=7503.2 ms, kv_len=305)
```

---

## Quickstart

### 1. Build (Windows MinGW / Linux GCC / Clang)
```powershell
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=g++ -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### 2. Export `.minf v2` (Qwen2.5 & Llama-3.2), Inspect CRC32 & Chat
```powershell
# Qwen2.5-0.5B / 1.5B-Instruct (streaming exporter keeps RAM < 1 GB)
python tools/export_hf.py --hf-dir models/Qwen2.5-0.5B-Instruct --out models/qwen2.5-0.5b-instruct-fp32.minf --quant fp32
python tools/export_hf.py --hf-dir models/Qwen2.5-0.5B-Instruct --out models/qwen2.5-0.5b-instruct-q8_0.minf --quant q8_0
python tools/export_hf.py --hf-dir models/Qwen2.5-1.5B-Instruct --out models/qwen2.5-1.5b-instruct-q8_0.minf --quant q8_0

# Llama-3.2-1B-Instruct (auto-sets kMinfFlagLlama3Rope + kMinfFlagLlama3Tokenizer; auto-detects Llama-3 Instruct chat template)
python tools/export_hf.py --hf-dir models/Llama-3.2-1B-Instruct --out models/llama-3.2-1b-instruct-q8_0.minf --quant q8_0

.\build\mini_infer_cli.exe --model models/qwen2.5-0.5b-instruct-q8_0.minf --inspect
.\build\mini_infer_cli.exe --model models/llama-3.2-1b-instruct-q8_0.minf --chat --backend int8 --threads 4 --max-tokens 192
```

### 3. Run All Verification Gates & Benchmarks
```powershell
.\build\mini_infer_tests.exe
python tools/dump_reference.py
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
│   ├── engine/               # Zero-alloc Top-K/Top-P Sampler, pure-C++ Qwen2 & Llama-3 BPE Tokenizer, ContinuousBatchScheduler
│   └── cli/                  # mini_infer_cli (--chat, --inspect, --dump, --tokenize-batch, --eval-ppl)
├── tests/                    # 13 unit test suites (zero-alloc decode, M=600 prefill, KV conservation, CB parity, Llama-3 RoPE/BPE)
├── benchmarks/               # bench_engine.cpp (Phase 5) & bench_phase6.cpp (Phase 6 real-model Gates 1-4)
├── tools/                    # export_hf.py, dump_reference.py, compare_golden.py, tokenizer_cases.py, eval_ppl.py, verify_phase6.py
├── scripts/                  # Reviewer audit harness (audit.ps1)
└── docs/                     # DESIGN.md, ARCHITECTURE_AND_INTERVIEW.md, ROADMAP.md, PROGRESS.md, reviews/
```

---

## Documentation

| Document | Purpose |
| :--- | :--- |
| [docs/DESIGN.md](docs/DESIGN.md) | Systems design whitepaper: `.minf v2` byte layout, `ArenaScope` zero-alloc lifecycle, `Q8_0` `maddubs` overflow proof, `PagedKVCache` CoW state machine & Roofline analysis |
| [docs/ARCHITECTURE_AND_INTERVIEW.md](docs/ARCHITECTURE_AND_INTERVIEW.md) | Complete Phase 0–9 benchmark scorecard, **3 ready-to-paste resume descriptions**, and **15 deep-dive interview Q&As with debugging stories** |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Phase-by-phase engineering plan, verification gates, and collaboration rules |
| [docs/PROGRESS.md](docs/PROGRESS.md) | Chronological milestone log, audit summaries, and test outputs |
