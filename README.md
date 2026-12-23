# mini-infer: High-Performance C++20 LLM Inference Engine

![CI](https://github.com/ekinplzop/mini-infer/actions/workflows/ci.yml/badge.svg)

`mini-infer` is a dependency-free, modern **C++20** Transformer inference engine built from scratch that directly loads and runs **Qwen2.5-0.5B-Instruct**, **Qwen2.5-1.5B-Instruct**, and **Llama-3.2-1B-Instruct** (`FP32`, offline `Q8_0`, and offline `Q4_0` W4A8 `.minf v2` via zero-copy `mmap`). It implements a pure-C++ **Qwen2 & Llama-3 (`tiktoken`) Byte-Level BPE Tokenizer** (100.0% parity with HuggingFace across 4,298+ cases), **Llama-3 piecewise frequency RoPE scaling**, a **zero-alloc C++20 hybrid spin `ThreadPool`**, **runtime CPUID-dispatched `AVX-VNNI` (`w + 128` zero-DRAM-traffic `_mm256_dpbusd_epi32`) + AVX2/FMA/F16C** compute kernels, **single-pass Online Softmax + F16C `FP16` Paged KV Cache with 64-bit chained Block-Hash Automatic Prefix Caching (Knuth-R LRU) & CoW**, **token-budgeted Chunked Prefill**, and **strict zero-heap-allocation single & batched decode**.

## `v1.1 -> v2.0` Four-Bottleneck Evolution & Performance Leap

Measured on **Intel Core i5-13500HX (6P + 8E, 24 MB L3, AVX2 + FMA + F16C + AVX-VNNI)**, real `Qwen2.5-0.5B-Instruct` & `Qwen2.5-1.5B-Instruct` weights (`p=128, n=64`, P-core affinity `0x0FFF`, `High` priority):

| Bottleneck | `v1.1` Baseline | `v2.0` Upgrade | Verified Measured Leap |
| :--- | :--- | :--- | :--- |
| **1. KV Capacity & Attention Scratch** | 2-pass Softmax (`scores` in Arena) + `FP32` KV (`170` blocks in `64 MB`) | Single-pass **Online Softmax** (`0 B` Arena scores) + **F16C `FP16` KV** (`341` blocks) | **`64 MB` concurrency: `17 -> 34` reqs (`2.00x`, `34.0x` vs static pre-alloc)**; `32/32` Greedy parity (`0.0141%` FP32-model PPL diff) |
| **2. Manual Prefix Sharing & Head-of-Line ITL** | Manual static prefix fork + full-prompt admission + `100k`-step D1 edge deadlock | **64-bit Block-Hash APC** (Knuth-R tombstone-free hash + O(1) LRU) + **Chunked Prefill (`128`)** + Hold-and-Wait fix | APC **`64.00%` hit / `1.54x` TTFT**; `1042`-tok prompt **P99 ITL `5700.85 -> 1785.93 ms` (`3.19x` lower, max `4.28x`)**; Batch **`0` heap allocs** |
| **3. OpenMP Barriers & Portable-Only AVX2** | OpenMP fork-join barriers + portable AVX2 only (`0.5B Q8_0 t=4`: `52.69 tok/s`) | Zero-alloc **C++20 hybrid spin `ThreadPool`** + **CPUID `AVX-VNNI` (`w + 128`, 0 extra weight bytes)** | `0.5B Q8_0 t=4`: **`52.69 -> 68.91 tok/s` (`+30.8%`)**; Prefill **`+13%` (`t=1`) / `+11%` (`t=4`)** from VNNI; `t=1` **`1.20x`** & `t=4` **`93.0%`** vs `llama.cpp b13418` |
| **4. DRAM Weight Ceiling & CRC32 Audit** | `Q8_0` floor (`530 MB` / `1,657 MB`) + bit-serial CRC32 (`297.0 s` on `14.2 GB`) | Offline **`Q4_0` W4A8** (`18 B/grp`, `7.11x` body, `embed=Q8_0`) + **`constexpr` Slicing-by-8 CRC32** | **`0.5B Q4_0`: `338.28 MB`, `89.85 tok/s` (`1.32x` vs Q8_0, `1.21x` vs `llama.cpp` Q8_0)**; **`1.5B Q4_0`: `953.78 MB`, `34.07 tok/s` (`1.51x`)**; CRC32 **`14.1x`** faster (`21.1 s`) |

## Supported Models (Verified Real-Model Matrix)

Measured on **Intel Core i5-13500HX (6P + 8E, 24 MB L3, AVX2 + FMA + F16C + AVX-VNNI)**, `p=128, n=64`, `t=4` P-core affinity (`High`, `0x0FFF`):

| Model | Arch / GQA | `Q8_0` Weight MB (`mmap`) | `Q4_0` Weight MB (`mmap`) | HF FP32 Max L2 Err / Greedy | Tokenizer Parity vs HF | `Q8_0` / `Q4_0` PPL Diff | `Q8_0` Prefill / Decode (`t=4`, `v2.0`) | `Q4_0` Decode (`t=4`, `v2.0`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B-Instruct`** | 24L, `d=896`, 14:2, QKV bias | **530.24 MB** (`3.55x`) | **338.28 MB** (`5.57x` total) | `6.083e-6` / **`32/32`** | **`1,758/1,758`** (100%) | `0.81%` / `21.38%`* | **293.26 / 68.18 tok/s** (AVX2 `68.91`) | **89.85 tok/s** (`1.32x`) |
| **`Llama-3.2-1B-Instruct`** | 16L, `d=2048`, 32:8, Llama-3 RoPE | **1,326.07 MB** (`3.54x`) | **804.07 MB** (`5.85x` total) | `2.135e-6` / **`32/32`** | **`1,290/1,290`** (100%) | **`0.02%`** / `28.60%`* | **125.08 / 27.77 tok/s** | **39.78 tok/s** (`1.43x`, `t=12: 40.88`) |
| **`Qwen2.5-1.5B-Instruct`** | 28L, `d=1536`, 12:2, QKV bias | **1,656.62 MB** (`3.55x`) | **953.78 MB** (`5.97x` total) | `3.239e-5` / **`32/32`** | **`1,250/1,250`** (100%) | `1.11%` / `8.88%`* | **85.98 / 22.61 tok/s** | **34.07 tok/s** (`1.51x`) |

> \* **Q4_0 Scale Choice Note**: `export_hf.py` uses asymmetric range-preserving scale `d = max(max/7, -min/8)` with `embed_tokens` in `Q8_0` (`tie_word_embeddings=1`). On the 259-token bilingual PPL benchmark, this achieves **2.16x lower PPL degradation** on `Qwen2.5-1.5B` (`+8.88%`) than `llama.cpp`'s standard signed `d = max / -8.0` (`+19.18%`), while preserving coherent multi-turn Chinese/English & C++ code generation (see `v2.0` smoke test below). Smaller `0.5B` / `1B` models are inherently more sensitive to 4-bit weight quantization (`+21.38%` / `+28.60%`), so `Q8_0` is recommended for `0.5B`/`1B` quality and `Q4_0` for peak speed / sub-1 GB footprint.

> *Effective DDR5 Decode Bandwidth Consistency (`v2.0`, `t=4` P-cores)*: `338×89.85 ≈ 30.4 GB/s`, `530×68.91 ≈ 36.5 GB/s`, `804×39.78 ≈ 32.0 GB/s`, `1326×27.77 ≈ 36.8 GB/s`, `954×34.07 ≈ 32.5 GB/s`, `1657×22.61 ≈ 37.5 GB/s` — decode throughput tracks weight bytes right against dual-channel DDR5 bandwidth.

*(Cross-platform CI configured via [`.github/workflows/ci.yml`](.github/workflows/ci.yml) for `ubuntu-latest` GCC and `windows-latest` MSYS2 MinGW64 `-Werror` builds + `mini_infer_tests`. **`-mavxvnni` is NOT enabled globally** — AVX-VNNI kernels compile per-function via `__attribute__((target("avx2,fma,avxvnni")))` with runtime CPUID + `XGETBV` dispatch so AMD EPYC runners never hit `SIGILL`.)*

---

## Architecture

```mermaid
flowchart LR
    HF["HF safetensors + tokenizer.json"] -->|"tools/export_hf.py (--quant fp32/q8_0/q4_0)"| MINF[".minf v2 (64B Header + 128B Dir + Slicing-by-8 CRC32)"]
    MINF -->|"mmap zero-copy"| W["FP32 / Q8_0 / Q4_0 Weight Views"]
    REQ["Text Prompt / --chat"] --> TOK["Pure-C++ Qwen2 & Llama-3 BPE (NFC/No-NFC + 7-branch Split)"]
    TOK --> SCHED["ContinuousBatchScheduler (Chunked Prefill + Block-Hash APC + Per-Req RNG)"]
    SCHED -->|"M > 1 Prefill / B >= 1 Decode"| FWD["LlamaModel (C++20 Spin ThreadPool + CPUID AVX-VNNI / AVX2)"]
    W --> FWD
    KV["PagedKVCache (FP32 / F16C FP16 + Online Softmax + Knuth-R LRU + CoW)"] <--> FWD
    ARENA["ArenaAllocator + ArenaScope (0 Heap Allocs)"] <--> FWD
    FWD --> SMP["Zero-Alloc Top-K/Top-P Sampler"] --> OUT["Streaming UTF-8 Output"]
```

### Verified Engineering Highlights (`v2.0.0`, Phases 0 – 11)
- **Exact HuggingFace Alignment**: All 26 tensors (`embedding`, `layer_00..23`, `final_norm`, `logits`) match HF `Qwen2.5-0.5B-Instruct` FP32 with worst L2 relative error **`6.083e-06`** (`< 1e-3` gate) and **`32/32`** exact greedy token match; `Llama-3.2-1B` achieves **`2.135e-06`** and `Qwen2.5-1.5B` **`3.239e-05`**.
- **Pure-C++ Qwen2 & Llama-3 Byte-Level BPE + Streaming UTF-8**: Zero external runtime dependencies (no `std::regex`, no JSON lib); implements Special Token splitting, UAX #15 NFC (skipped for Llama-3), 7-branch codepoint pre-tokenizer (`\p{N}` vs `\p{N}{1,3}`), min-heap BPE merges, and `StreamingDecoder` byte buffering (**4,298/4,298** gate cases + **1,142** blind adversarial cases = 100% match vs HF `AutoTokenizer`).
- **Proven Zero-Heap-Allocation Single & Batched Decode**: Pre-allocated 64B-aligned `ArenaAllocator` (`ArenaScope` RAII rollback), `0 B` Attention `scores` via single-pass Online Softmax, pre-reserved `PagedKVCache` block tables & scheduler vectors, min-heap Top-K `Sampler`, and function-pointer trampoline `ThreadPool` — verified via global `::operator new` / `new[]` hooks (`nm` `_Znwy` bound) to perform **`0` heap allocations** across 64-step single decode, 32-step `B=4` batched decode (`FP32+FP32KV`, `Q8_0+FP16KV`, `Q4_0+FP16KV`), and 200 `ThreadPool` dispatches.
- **Offline `Q8_0` & `Q4_0` W4A8 + Zero-Traffic `AVX-VNNI`**: `Q8_0` (`3.55x`, `0.19%–1.11%` PPL diff) shifts weights in-register (`w + 128`) with `_mm256_dpbusd_epi32` to eliminate extra weight-sum DRAM streams; `Q4_0` (`18 B/grp = 7.11x` body, split-half nibble packing + FP16 scales) uses `sum(q_w * q_x) - 8 * sum(q_x)` with zero inner-loop sign flips, boosting `1.5B` decode **`1.51x`** (`22.61 -> 34.07 tok/s`) and `0.5B` decode to **`89.85 tok/s`**.
- **Single-Pass Online Softmax + F16C `FP16` KV + Block-Hash APC (LRU)**: Eliminates `scores` materialization, doubles `64 MB` KV capacity (`17 -> 34` active sequences, `34.0x` vs static pre-alloc), automatically caches full 16-token blocks via 64-bit chained hashes + Knuth Algorithm R open-addressing map + intrusive O(1) LRU (`64.00%` hit, `1.54x` TTFT), and preserves `used + free + evictable == total` & `physical_utilization <= 1.0`.
- **Batched Decode GEMM + Chunked Prefill + Continuous Batching**: L1-reused `nb`-outer Batched GEMMs + fused QKV/SwiGLU + token-budgeted Chunked Prefill (`3.19x` lower P99 ITL) + Hold-and-Wait deadlock fix (Review 6 Bug D1) — **`10/10`** exact greedy concurrency parity across both `FP32` and `Q8_0` even under tight-KV preemption + CoW.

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

### 4. `v2.0` Same-Machine P-Core Comparison vs Official `llama.cpp` (`b13418`, `qwen2.5-0.5b-instruct-q8_0.gguf`, `-ngl 0 -p 128 -n 64`)

*(Both engines pinned to P-cores `0x0FFF`, `High` priority; `build/bench_phase11.json` vs `llama-bench -r 2`)*

| Threads | `llama.cpp` (`b13418` AVX-VNNI) `pp128` / `tg64` | `v1.1` (`OpenMP + AVX2`) `pp128` / `tg64` | **`v2.0` (`Spin Pool + AVX2`) `pp128` / `tg64`** | **`v2.0` (`Spin Pool + AVX-VNNI w+128`) `pp128` / `tg64`** | `v2.0 / llama.cpp` (`tg64`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`t = 1`** | 97.56 / 26.08 tok/s | 68.87 / 25.38 tok/s | 81.36 / 31.06 tok/s | **92.16 / 31.32 tok/s** (`+13.3%` pp) | **1.20x** (`94.5%` pp) |
| **`t = 4`** | 335.85 / 74.10 tok/s | 252.65 / 54.48 tok/s | 265.04 / **68.91 tok/s** | **293.26** / 68.18 tok/s (`+10.6%` pp) | **92.0%–93.0%** (`87.3%` pp) |
| **`t = 8`** | 404.16 / 84.62 tok/s | 315.11 / 51.99 tok/s | 338.01 / 61.54 tok/s | **367.96 / 61.64 tok/s** (`+8.9%` pp) | **72.8%** (`91.0%` pp) |
| **`t = 12`** | 525.64 / 75.39 tok/s | 348.68 / 48.96 tok/s | 338.04 / **54.43 tok/s** | **352.47** / 51.49 tok/s (`+4.3%` pp) | **72.2%** (`67.1%` pp) |

> *Bonus*: On `Qwen2.5-0.5B-Instruct`, `mini-infer v2.0 Q4_0 W4A8` (`338.28 MB`) reaches **`89.85 tok/s`** at `t=4` — **`1.21x` faster** than `llama.cpp Q8_0` (`74.10 tok/s`).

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

````text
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
````

---

## Quickstart

### 1. Build (Windows MinGW / Linux GCC / Clang)
```powershell
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=g++ -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### 2. Export `.minf v2` (Qwen2.5 & Llama-3.2), Inspect CRC32 & Chat
```powershell
# Qwen2.5-0.5B / 1.5B-Instruct (streaming exporter keeps RAM < 1 GB; supports fp32 / q8_0 / q4_0)
python tools/export_hf.py --hf-dir models/Qwen2.5-0.5B-Instruct --out models/qwen2.5-0.5b-instruct-q8_0.minf --quant q8_0
python tools/export_hf.py --hf-dir models/Qwen2.5-1.5B-Instruct --out models/qwen2.5-1.5b-instruct-q4_0.minf --quant q4_0

# Llama-3.2-1B-Instruct (auto-sets kMinfFlagLlama3Rope + kMinfFlagLlama3Tokenizer; auto-detects Llama-3 Instruct chat template)
python tools/export_hf.py --hf-dir models/Llama-3.2-1B-Instruct --out models/llama-3.2-1b-instruct-q8_0.minf --quant q8_0
python tools/export_hf.py --hf-dir models/Llama-3.2-1B-Instruct --out models/llama-3.2-1b-instruct-q4_0.minf --quant q4_0

.\build\mini_infer_cli.exe --model models/qwen2.5-0.5b-instruct-q8_0.minf --inspect
.\build\mini_infer_cli.exe --model models/qwen2.5-1.5b-instruct-q4_0.minf --chat --backend q4 --kv-dtype fp16 --threads 4 --max-tokens 192
.\build\mini_infer_cli.exe --model models/llama-3.2-1b-instruct-q4_0.minf --chat --backend q4 --kv-dtype fp16 --threads 4 --max-tokens 192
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
│   ├── core/                 # 64B aligned ArenaAllocator (+ ArenaScope), MMapFile & zero-alloc hybrid spin ThreadPool
│   ├── ops/                  # Naive FP32, AVX2+FMA FP32, CPUID AVX-VNNI (w+128), Q8_0 & Q4_0 W4A8 L1-tiled/fused kernels
│   ├── kv_cache/             # PagedKVCacheManager (FP32/F16C FP16, Online Softmax, Block-Hash APC + Knuth-R LRU, CoW)
│   ├── model/                # LlamaModel (chunked prefill, zero-alloc single/batch decode, Q8_0/Q4_0 mmap)
│   ├── engine/               # Zero-alloc Top-K/Top-P Sampler, pure-C++ Qwen2 & Llama-3 BPE, ContinuousBatchScheduler
│   └── cli/                  # mini_infer_cli (--chat, --backend q4|int8|avx2, --kv-dtype fp16|fp32, --inspect, --eval-ppl)
├── tests/                    # 20 unit test suites (Online Softmax, FP16 KV, APC LRU, D1 deadlock, 0-alloc, Spin Pool, VNNI, Q4_0)
├── benchmarks/               # bench_engine.cpp (P5), bench_phase6.cpp (P6), bench_phase10.cpp (P10), bench_phase11.cpp (P11)
├── tools/                    # export_hf.py, dump_reference.py, compare_golden.py, tokenizer_cases.py, eval_ppl.py, verify_phase6.py
├── scripts/                  # Reviewer audit harness (audit.ps1)
└── docs/                     # DESIGN.md, ARCHITECTURE_AND_INTERVIEW.md, ROADMAP.md, PROGRESS.md, reviews/
```

---

## Documentation

| Document | Purpose |
| :--- | :--- |
| [docs/DESIGN.md](docs/DESIGN.md) | Systems design whitepaper: `.minf v2`, Online Softmax + `FP16` KV, Block-Hash APC (Knuth-R LRU), Chunked Prefill + D1 deadlock proof, Spin `ThreadPool`, `w+128` AVX-VNNI & `Q4_0` W4A8 |
| [docs/ARCHITECTURE_AND_INTERVIEW.md](docs/ARCHITECTURE_AND_INTERVIEW.md) | `v1.1 -> v2.0` evolution table, Phase 0–11 scorecard, **3 ready-to-paste resume descriptions**, and **20 deep-dive interview Q&As with debugging stories** |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Phase-by-phase engineering plan, verification gates, and collaboration rules |
| [docs/PROGRESS.md](docs/PROGRESS.md) | Chronological milestone log, audit summaries, and test outputs |
