# mini-infer: High-Performance C++20 LLM Inference Engine

`mini-infer` is a dependency-free, modern **C++20** Transformer inference engine built from scratch for Llama / Qwen2-style decoder-only architectures. It implements **zero-copy `mmap` weight loading**, **64-byte aligned arena memory management**, **AVX2 + FMA + OpenMP** compute kernels, **group-wise INT8 (`Q8_0`) SIMD quantization**, **PagedAttention KV Cache with Copy-on-Write prefix sharing**, and an **iteration-level Continuous Batching scheduler** with KV-exhaustion preemption.

> **Status Notice (Phase 0)**: All benchmark tables currently below use **synthetic weights only for kernel-level micro-comparison (合成权重，仅用于内核对比)** and will be replaced after Phase 3 (HuggingFace layer-by-layer alignment) and Phase 5 (cold-cache real-model benchmarking) gates pass.

---

## Architecture

```mermaid
flowchart TD
    A["CLI / ContinuousBatchScheduler<br/>(Iteration-level Admission & Preemption)"] --> B["LlamaModel (C++20 Engine)<br/>Prefill (GEMM) & Decode (GEMV)"]
    B --> C["Zero-Copy MMap Loader (.minf)<br/>+ 64B-Aligned ArenaAllocator"]
    B --> D["Compute Kernels Dispatch<br/>NAIVE_FP32 | AVX2_FP32+OMP | AVX2_INT8 (Q8_0)"]
    B --> E["PagedKVCacheManager<br/>Block Pool + RefCount + CoW Prefix Sharing"]
    B --> F["Sampler & Tokenizer<br/>Greedy / Temp / Top-K / Top-P"]
```

### Core Engineering Highlights
- **Zero-Allocation Hot Loop**: All intermediate activations (`Q/K/V`, `AttnOut`, `SwiGLU` gates, `Q8_0` scratch) live in a pre-allocated 64-byte aligned `ArenaAllocator` (Phase 5 will verify zero heap allocations via `operator new` counter).
- **Cross-Platform MMap Loader**: Native `CreateFileMappingA` / `MapViewOfFile` (Windows) and POSIX `mmap` (Linux/macOS) for `.minf` model startup.
- **SIMD + INT8 (`Q8_0`) Integer Acceleration**: Symmetric group-wise (`group_size = 32`) INT8 quantization with runtime activation quantization and AVX2 `_mm256_maddubs_epi16` + `_mm256_madd_epi16` integer dot kernels + OpenMP multi-threading.
- **PagedAttention + Copy-on-Write (CoW)**: Physical KV block pool (`[num_blocks, n_layers, 2, block_size, n_kv_heads, head_dim]`) with reference-counted `fork_sequence` prefix sharing and automatic CoW isolation on divergence.
- **Iteration-Level Continuous Batching**: Slot-level admission and preemption scheduler (batched decode GEMM scheduled for Phase 6).

---

## Synthetic Kernel Comparison Benchmarks (合成权重，仅用于内核对比)

> **Warning**: The measurements below were collected on **synthetic random weights** (`mini_infer_bench.exe`) for kernel micro-comparison only; they do **not** represent real-model end-to-end serving throughput and are awaiting Phase 3/5/6 real-model cold-cache verification.

Measured on **13th Gen Intel Core i5-13500HX (14 Cores / 20 Threads, AVX2 + FMA, OpenMP 4.5)**, compiled with `g++ 14.2.0 -O3 -mavx2 -mfma -fopenmp`.

### 1. Synthetic GEMV Kernel Micro-Benchmarks (Warm-Cache, 合成权重仅用于内核对比)

| Shape (`Out x In`) | Naive FP32 (ms) | AVX2+OMP FP32 (ms) | AVX2+OMP INT8 `Q8_0` (ms) | AVX2 Speedup vs Naive | INT8 Speedup vs Naive |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `896 x 896` | 0.717 | 0.121 | 0.099 | 5.95x | 7.28x |
| `4864 x 896` | 2.915 | 0.240 | 0.169 | 12.14x | 17.29x |
| `2048 x 2048` | 3.293 | 0.313 | 0.208 | 10.52x | 15.80x |
| `5632 x 2048` | 7.835 | 0.772 | 0.239 | 10.15x | 32.81x |

### 2. Synthetic Transformer Decode Weight Footprint (`dim=896, hidden=4864, 12L`, 合成权重仅用于内核对比)

| Backend | Weight Footprint | Relative Speedup vs Naive FP32 |
| :--- | :---: | :---: |
| `NAIVE_FP32` | 738.59 MB | 1.00x |
| `AVX2_FP32 + OpenMP` | 738.59 MB | 5.90x |
| `AVX2_INT8 (Q8_0)` | 227.91 MB (3.24x smaller) | 10.62x (1.80x vs AVX2 FP32) |

*(Real-model throughput numbers will be added only after Phase 3 HF golden alignment and Phase 5 cold-cache benchmarking pass.)*

### 3. PagedAttention KV Cache Memory Efficiency (100 Synthetic Seqs, `max_seq=2048`)

| Allocation Strategy | Allocated KV Memory | Memory Reduction | Notes |
| :--- | :---: | :---: | :--- |
| Contiguous Pre-Allocation | 2400.00 MB | Baseline | Internal fragmentation |
| Paged KV Cache (`block_size=16`) | 685.50 MB | -71.44% | 98.62% block utilization |
| Paged + CoW Prefix Sharing (256-tok prompt) | 388.50 MB | -83.81% | Zero-copy shared full prefix blocks |

---

## Quickstart

### Build (Windows MinGW / Linux GCC / Clang)
```powershell
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=g++ -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

### Generate Synthetic Verification Model & Run All Tests
```powershell
python tools/gen_synthetic_model.py
.\build\mini_infer_tests.exe
```

### Run Audit Script
```powershell
powershell -ExecutionPolicy Bypass -File scripts/audit.ps1
```

---

## Repository Structure

```text
mini-infer/
├── include/mini_infer/       # Public headers (config, memory, mmap, kernels, paged_kv_cache, model, scheduler)
├── src/
│   ├── core/                 # 64B aligned ArenaAllocator & cross-platform MMapFile
│   ├── ops/                  # Naive FP32, AVX2+FMA+OpenMP FP32, and Q8_0 INT8 SIMD kernels
│   ├── kv_cache/             # PagedKVCacheManager (ref-counting, CoW, GQA paged decode)
│   ├── model/                # LlamaModel (prefill GEMM, decode GEMV, runtime backend switch)
│   ├── engine/               # Sampler, Tokenizer, ContinuousBatchScheduler & StaticBatchBaseline
│   └── cli/                  # mini_infer_cli entrypoint
├── tests/                    # Numerical correctness, CoW isolation, preemption & synthetic golden checks
├── benchmarks/               # Synthetic kernel, KV memory & engine micro-benchmarks
├── tools/                    # Synthetic golden generator & HuggingFace safetensors exporter
├── scripts/                  # Reviewer audit harness (audit.ps1)
└── docs/                     # ROADMAP, PROGRESS, reviews & interview guide
```
