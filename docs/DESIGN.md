# `mini-infer` Systems Design Whitepaper

> Detailed architectural specification for **mini-infer** — a zero-dependency C++20 LLM inference engine targeting **Qwen2.5-0.5B-Instruct** (`FP32` and offline `Q8_0`), covering binary serialization, memory lifetime guarantees, AVX2/FMA SIMD quantization & kernel fusion, PagedAttention + CoW prefix caching, pure-C++ Byte-Level BPE tokenization, and iteration-level Continuous Batching.

---

## 1. End-to-End Engine Architecture

```mermaid
flowchart LR
    HF["HuggingFace Safetensors & tokenizer.json"] -->|"tools/export_hf.py (--quant fp32|q8_0)"| MINF[".minf v2 Binary (64B Header + 128B Dir + CRC32)"]
    MINF -->|"MMapFile (Zero-Copy Virtual View)"| MODEL["LlamaModel (24 Layers, GQA 14:2, QKV Bias, RoPE Table)"]
    USER["User Prompt / Multi-Turn --chat"] --> TOK["Qwen2 Byte-Level BPE (Special -> NFC -> 7-Branch -> Merges)"]
    TOK --> SCHED["ContinuousBatchScheduler (Waiting / Running + Prefix Fork)"]
    SCHED -->|"M > 1 Prefill (Chunk=256) / B >= 1 Decode"| FWD["LlamaModel::forward_prefill / forward_batch_decode"]
    MODEL --> FWD
    ARENA["ArenaAllocator + ArenaScope (64B Aligned Bump Pool)"] <-->|"0 Heap Allocs in Decode"| FWD
    KV["PagedKVCacheManager (6D Block Pool + RefCounts + CoW)"] <-->|"O(1) Fork / Append / Parallel Attention"| FWD
    FWD -->|"logits [B, 151936]"| SMP["Zero-Alloc Top-K / Top-P Sampler (Min-Heap)"]
    SMP -->|"token IDs"| SDEC["StreamingDecoder (UTF-8 Safe Buffering)"]
```

### Module & File Map

| Layer | Public Interface | Implementation | Responsibility |
| :--- | :--- | :--- | :--- |
| **Config & Format** | [config.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/config.h), [minf_format.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/minf_format.h) | — | Hyperparameters (`dim=896, hidden=4864, layers=24, heads=14/2, vocab=151936`), packed v1/v2 binary structs, IEEE CRC32 |
| **Core Memory & I/O** | [memory.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/memory.h), [mmap_file.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/mmap_file.h) | [memory.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/core/memory.cpp), [mmap_file.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/core/mmap_file.cpp) | 64B-aligned `AlignedPtr`, monotonic bump `ArenaAllocator`, RAII `ArenaScope`, Win32 `CreateFileMapping` / POSIX `mmap` |
| **Compute Kernels** | [kernels.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/kernels.h) | [naive_kernels.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/ops/naive_kernels.cpp), [avx2_kernels.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/ops/avx2_kernels.cpp), [quant_kernels.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/ops/quant_kernels.cpp) | Reference FP32, AVX2/FMA FP32, `Q8_0` `_mm256_maddubs_epi16` GEMV/GEMM, L1-reused `nb`-outer Batched GEMM, fused QKV & Gate+Up+SwiGLU |
| **Paged KV Cache** | [paged_kv_cache.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/paged_kv_cache.h) | [paged_kv_cache.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/kv_cache/paged_kv_cache.cpp) | 6D physical pool (`block_size=16`), per-sequence `SequenceKVTable`, ref-counted `fork_sequence` + CoW, conserved telemetry, `(b, h)`-parallel GQA attention |
| **Model Engine** | [llama_model.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/llama_model.h) | [llama_model.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/model/llama_model.cpp) | `.minf v1/v2` loader + CRC32 inspector, `double`-precision RoPE cache, Chunked Prefill (`256`), single-token & batched decode |
| **Serving & Text** | [scheduler.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/scheduler.h), [sampler.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/sampler.h), [tokenizer.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/tokenizer.h) | [scheduler.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/engine/scheduler.cpp), [sampler.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/engine/sampler.cpp), [tokenizer.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/engine/tokenizer.cpp), [unicode_tables.h](file:///d:/Antigravity%20IDE/Code/mini-infer/src/engine/unicode_tables.h) | Iteration-level Continuous Batching, Prefix Sharing admission, recompute preemption, zero-alloc min-heap Sampler, 4-stage Qwen2 BPE + streaming UTF-8 decoder |
| **CLI & Tooling** | — | [main.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/cli/main.cpp), `tools/*.py`, `benchmarks/*.cpp` | `--chat` multi-turn KV reuse, `--inspect`, `--eval-ppl`, `--dump`, HF alignment, BPE & Phase 6 Gate verifiers |

---

## 2. `.minf v2` Zero-Copy Binary Weight Format

Unlike `.minf v1` (which relied on an implicit sequential layout without QKV bias or metadata checksums), `.minf v2` ([minf_format.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/minf_format.h)) uses a self-describing, 64-byte-aligned tensor directory verified with per-tensor IEEE CRC32.

### Byte Layout

```text
Offset (Bytes)   Size            Field / Section
──────────────────────────────────────────────────────────────────────────
0x0000           64 B            MinfHeader (magic='MINF', version=2, flags, tensor_count=293)
0x0040           N * 128 B       MinfTensorEntry[0 .. N-1]
                                   ├── name[64]     (UTF-8 null-terminated)
                                   ├── dtype (4B)   (0=FP32, 3=Q8_0, 4=U8)
                                   ├── ndim  (4B) + shape[4] (32B)
                                   ├── offset (8B)  (64-byte aligned file offset)
                                   ├── nbytes (8B)
                                   └── crc32  (4B) + reserved (4B)
0x0040 + 128N    0..63 B         Zero-padding to next 64-byte boundary
Payload          sum(aligned)    Tensor & Tokenizer Blobs (each 64B aligned):
                                   ├── tokenizer.vocab / tokenizer.merges / tokenizer.special_tokens
                                   ├── model.embed_tokens.weight  [FP32 or Q8_0 (qs + scales)]
                                   ├── model.layers.{0..23}.{qkv + biases + o + mlp + norms}
                                   ├── model.norm.weight
                                   └── (optional) lm_head.weight (omitted when tie_word_embeddings=1)
```

### Key Design Decisions
- **64-Byte Payload Alignment for Zero-Copy `mmap`**: On Windows (`MapViewOfFile`) and POSIX (`mmap`), file offsets that are multiples of `64` bytes inherit 4 KiB page-base alignment modulo `64`, allowing AVX2 (`_mm256_loadu_ps`) and cache-line-aligned pointers (`const float*`, `const int8_t*`) directly into virtual address space without copying gigabytes into `malloc` buffers.
- **`tie_word_embeddings = 1` Weight Aliasing**: Qwen2.5-0.5B-Instruct shares `embed_tokens` (`151,936 × 896`) with `lm_head`. By recording `tie_word_embeddings = 1` in `MinfHeader` and binding `lm_head_` / `lm_head_q8_` directly to the embedding tensor view, `qwen2.5-0.5b-instruct-q8_0.minf` stores **293 tensors** in **534.19 MB** on disk (`530.24 MB` live tensor views) instead of duplicating the 136M-parameter head (compared against `qwen2.5-0.5b-instruct-q8_0.gguf` at `638.7 MiB`, where `output.weight` was exported untied).
- **Per-Tensor `MinfDType::Q8_0` Serialization**: Quantized linear matrices store `[out_dim * padded_in_dim]` `int8_t` weights followed tightly by `[out_dim * (padded_in_dim / 32)]` `float` scales inside one 64B-aligned payload blob, enabling instant startup and zero runtime quantization overhead when loading `q8_0.minf`.

---

## 3. Zero-Heap-Allocation Memory Architecture

### `ArenaAllocator` + `ArenaScope` + Chunked Prefill

Early stress testing (Review 1, Bugs **B1** & **B2**) exposed two Arena exhaustion crashes:
1. **B1 (`M=150` INT8 OOM)**: Inside a 24-layer loop, `gemm_q8_0_avx2`, `gemv_q8_0_*`, and `paged_attention_decode` linearly appended temporary scratchpad buffers (quantized activations and attention score arrays) without freeing them until the end of the forward pass (`O(L × ops)` growth).
2. **B2 (`M=600` FP32 OOM)**: Pre-allocating `[M, dim]` and `[M, hidden]` across an unbounded prompt exceeded the fixed `512`-token activation budget even though Qwen2.5 supports 32K context.

```text
ArenaAllocator (pre-allocated once at LlamaModel load, 64B aligned)
┌──────────────────────────────────────────────────────────────────────────────┐
│ Permanent Forward Frame (reset once per step / chunk):                       │
│   X[M,dim] | XB[M,dim] | Q[M,dim] | K[M,kv] | V[M,kv] | AttnOut | HB | HB2  │
├──────────────────────────────────────────────────────────────────────────────┤
│ Operator Ephemeral Scratch (reclaimed immediately via RAII ArenaScope):       │
│   mark() ──► [a_qs / a_sc / attn_scores] ──► ~ArenaScope() restores offset_  │
│   (peak_offset_ watermark is preserved monotonically for telemetry)          │
└──────────────────────────────────────────────────────────────────────────────┘
```

- **Bounded Memory Across Arbitrary Prompt Lengths**: `LlamaModel::forward_prefill` slices prompts of any length (`M = 600`, `M = 700`, up to `32,768`) into `kPrefillChunkSize = 256` chunks via `forward_prefill_chunk`, keeping peak Arena memory invariant at **13,570 KB (`FP32`)** and **14,936 KB (`INT8`)** (measured at `M = 700` across 3 chunks).
- **Eliminating Decode Heap Allocations (`Sampler` + `SequenceKVTable`)**:
  - Original `Sampler::sample` constructed a `std::vector<std::pair<float, int32_t>>` of `151,936` elements (`~1.2 MB` per decode step) and ran `std::exp()` on all 151,936 vocabulary logits.
  - Refactored `Sampler` ([sampler.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/engine/sampler.cpp)) pre-allocates `workspace_` via `reserve(vocab_size)`. When `top_k > 0`, because $\exp(\cdot)$ is strictly monotonic, it maintains a size-`K` min-heap directly over raw logits ($O(V \log K)$) and only evaluates `std::exp()` on the **40** surviving Top-K logits instead of 151,936!
  - `PagedKVCacheManager::allocate_sequence` and `fork_sequence` pre-reserve `SequenceKVTable::block_ids` to `ceil(max_seq_len / block_size)` so crossing 16-token block boundaries never triggers `std::vector` reallocation.
- **Empirical Proof via Global `operator new` Hooks**: [test_all.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/tests/test_all.cpp) overrides global `::operator new` / `operator new[]` (`_Znwy`, verified via `nm` in Review 3 to bind directly into `mini_infer_tests.exe`) and runs `test_zero_heap_alloc_decode`: across **64 consecutive decode steps** spanning `>= 4` KV blocks under all 4 combinations of `(AVX2_FP32, AVX2_INT8) × (temp=0 greedy, temp=0.8 top_k=40 top_p=0.9)`, measured heap allocations = **`0`**.

---

## 4. `Q8_0` Quantization & AVX2/FMA Kernel Optimization

### Group-Symmetric `Q8_0` & Mathematical Proof Against `_mm256_maddubs_epi16` Overflow

Weights and online-quantized activations use symmetric `group_size = 32`:
$$\text{scale}_g = \frac{\max_{i \in [0, 32)} |w_{g,i}|}{127.0}, \quad q_{g,i} = \text{clamp}\!\left(\text{round}\!\left(\frac{w_{g,i}}{\text{scale}_g}\right), -127, 127\right)$$

**Why `-127..127` (never `-128`) is mathematically mandatory on AVX2**:
AVX2 provides `_mm256_maddubs_epi16(a_u8, b_s8)`, which requires the **first operand to be unsigned `uint8`** and computes pairwise horizontal sums of adjacent products into **signed `int16` lanes** with saturation (`clamp[-32768, 32767]`):
$$s_j = |w_{2j}| \cdot (\text{sign}(w_{2j}) \cdot x_{2j}) + |w_{2j+1}| \cdot (\text{sign}(w_{2j+1}) \cdot x_{2j+1})$$
- We obtain `(abs_w, signed_x)` cleanly without branches via `_mm256_sign_epi8(w, w)` and `_mm256_sign_epi8(x, w)`.
- Notice why `-128` would corrupt arithmetic twice:
  1. In two's complement, `_mm256_sign_epi8(-128, -128)` negates `-128`, which overflows back to `-128` (interpreted as `uint8 = 128`, though `-128 * -1 = +128` overflows `int8`), and `_mm256_sign_epi8(-128, -1)` saturates/stays `-128`.
  2. With $w, x \in [-127, 127]$, the maximum magnitude of any sum of two adjacent products is:
     $$|s_j| \le 127 \times 127 + 127 \times 127 = 32,258 < 32,767 = \text{INT16\_MAX}$$
     Guaranteeing **zero saturation** in `_mm256_maddubs_epi16`, after which `_mm256_madd_epi16(prod16, ones16)` promotes exactly into 8 `int32` accumulators and converts via `_mm256_cvtepi32_ps` for group FMA with `(w_scale[g] * x_scale[g])`.

### Cache Hierarchy Tuning: Solving False Sharing & Batch Scaling

| Bottleneck Discovered | Root Cause | Solution Implemented | Measured Result |
| :--- | :--- | :--- | :--- |
| **Prefill False Sharing** (Review 2) | Parallelizing `r = 0..N-1` individually wrote `C[m*N + r]` across adjacent threads inside the same 64B cache line and re-scanned `[M, K]` activations `N` times (`M=700` took `10,289 ms`) | 4-row `M` register blocking (`q8_gemm_tile<4>`) + 64B-aligned `N` strips | `M=700` INT8 Prefill cut **`2.45x`**: `10,289 ms -> 4,200.84 ms` |
| **Repeated Quantization & OpenMP Barriers** | `forward_token` quantized `xb` 3× for QKV and 2× for Gate/Up; separate OpenMP barriers per projection (`193` barriers/token) | Fused `gemm_q8_0_qkv_avx2` (`nowait`) and `gemm_q8_0_gate_up_swiglu_avx2` (keeps `gate` & `up` in YMM registers, skips `HB2` store) | Single-seq decode rose from `~22` to **`54.48 tok/s`** (`20.22x` vs Naive FP32) |
| **Batched `B=8/16` Multi-Pass Weight Read** (Phase 6) | `mb`-outer tiling (`tile / n_blocks`) streamed the 530 MB model weights `M/4` times from DRAM when `B=8, 16`, plus `schedule(guided)` chunk=1 caused lock contention on `151,936`-row `lm_head` | **`nb`-outer L1-reuse tiling** (`kTileN = 16`: `16 * 896B = 14.3 KB` Q8 strip stays resident in L1d across all `mb` blocks!) + `dynamic` chunk `max(1, n_blocks/64)` + fused Batched `QKV` & `Gate+Up+SwiGLU` kernels | Batch scaling `B=1 -> 2 -> 4 -> 8 -> 16`: monotonic throughput up to **`4.70x`** at `B=8` active clocks (**`238.00 tok/s`**) / **`2.78x`** under background EcoQoS (`71.38 tok/s` at `B=16`) |

---

## 5. `PagedKVCacheManager`: Layout, CoW State Machine & Conservation

### 6-Dimensional Physical Block Pool

All layers' KV states share one 64B-aligned pool:
$$\text{Pool Shape} = [\text{num\_blocks},\; n\_\text{layers}=24,\; 2\;(K/V),\; \text{block\_size}=16,\; n\_\text{kv\_heads}=2,\; \text{head\_dim}=64]$$
- **Memory per token**: $24 \times 2 \times 2 \times 64 \times 4\text{ B} = 24,576\text{ B} = 24\text{ KiB/token}$.
- **Memory per physical block (16 tokens)**: $16 \times 24\text{ KiB} = 393,216\text{ B} = 384\text{ KiB/block}$.
- **64 MiB Budget Pool**: $\lfloor 67,108,864 / 393,216 \rfloor = 170\text{ blocks}$, whereas contiguous `max_seq_len = 2048` pre-allocation requires `48 MiB/request` (`max 1 request` in 64 MiB).

### Copy-on-Write (CoW) & Reference-Count State Machine

```mermaid
stateDiagram-v2
    [*] --> Free : "Pool init (free_list_)"
    Free --> Exclusive : "alloc_physical_block() [ref_count = 1]"
    Exclusive --> Exclusive : "append_token_slot() when offset != 0 & ref == 1"
    Exclusive --> Shared : "fork_sequence() [ref_count++]"
    Shared --> Shared : "another fork_sequence() [ref_count++]"
    Shared --> CowIsolated : "append_token_slot() on shared tail [offset != 0 & ref > 1]"
    CowIsolated --> Exclusive : "alloc cow_blk (ref=1), memcpy 384KiB, old block ref--"
    Exclusive --> Free : "free_sequence() [ref_count-- == 0]"
    Shared --> Exclusive : "peer free_sequence() drops ref_count to 1"
```

### Physical Utilization Conservation & Net Saving Accounting

Before Pitfall P2 was fixed, summing every sequence's `seq_len` divided by `allocated_bytes` allowed `memory_utilization > 1.0` under `fork_sequence` (violating conservation of physical memory). `KVTelemetry` ([paged_kv_cache.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/kv_cache/paged_kv_cache.cpp)) enforces two cleanly separated metrics:
1. **Physical Slot Utilization (`<= 1.0` always)**:
   Maintains `max_slots[phys]` deduplicated by `phys` block ID so each physical slot `[0..block_size-1]` is counted at most once:
   $$\text{physical\_utilization} = \frac{\sum_{\text{phys}} \max_{\text{seq} \ni \text{phys}} \text{used}(\text{seq}, \text{phys}) \times \text{bytes\_per\_token}}{\text{used\_blocks} \times \text{bytes\_per\_block}} \le 1.0$$
2. **End-to-End Net Prefix Savings vs Logical Block Reuse**:
   When evaluating Gate 4 (`8` queries sharing a `180`-token System Prompt), the master prefix sequence (`prefix_seq_id = -1`) occupies `12` logical blocks (`11` full + `1` partial tail). Comparing peak physical blocks against an identical baseline without prefix sharing:
   - `peak_blocks_no_sharing = 104`, `peak_blocks_with_sharing = 28` → **Net Saved Blocks** $= 104 - 28 = \mathbf{76}$ (**Net KV Savings** $= 76 / 104 = \mathbf{73.08\%}$), while the 8 child queries reuse **`88`** shared prefix block references (`8 × 11` full blocks) and isolate their partial tail block via `8` CoW copies.

---

## 6. `ContinuousBatchScheduler`, Batched Decode GEMM & Roofline Analysis

```mermaid
flowchart TD
    STEP["Iteration Step"] --> CHECK{"Active running_ KV budget sufficient?"}
    CHECK -->|"No free blocks"| PREEMPT["Evict tail running_ req (free_sequence, push_front waiting_, preemptions++)"]
    PREEMPT --> CHECK
    CHECK -->|"Yes (B > 0)"| BATCH["LlamaModel::forward_batch_decode ([B, dim] -> [B, vocab_size])"]
    BATCH --> SAMPLE["Sample B tokens & free finished sequences immediately"]
    SAMPLE --> ADMIT{"running_.size() < max_num_seqs & waiting_ fit KV?"}
    ADMIT -->|"Starts with shared prefix"| FORK["fork_sequence(prefix_seq_id) + delta Prefill (start_pos = shared_len)"]
    ADMIT -->|"No shared prefix"| FULL["allocate_sequence + full Prefill (start_pos = 0)"]
    FORK --> STEPDONE["Next step (emit token / track TTFT)"]
    FULL --> STEPDONE
    ADMIT -->|"Empty or KV full"| STEPDONE
```

### Roofline Arithmetic Intensity: Why Batched Decode & Continuous Batching Are Orthogonal

For `Qwen2.5-0.5B-Instruct` (`Q8_0`, `530.24 MB` weights):
- **Single-Sequence Decode (`B = 1`)**: Each step executes ~`988M` MAC operations (`~1.98 GFLOPs`, including `lm_head`) while streaming `~530 MB` of `Q8_0` weights + scales (`1.125 B/weight`), giving an arithmetic intensity of:
  $$\text{AI}(B=1) \approx \frac{2 \text{ FLOPs}}{1.125 \text{ B}} \approx \mathbf{1.78\text{ FLOP/Byte}}$$
  Far left of the modern DDR5 CPU Roofline ridge point (~20–40 FLOP/Byte), so single-request decode is strictly **DRAM bandwidth bound** (`~54.48 tok/s` saturating at `t=4` P-cores).
- **Batched Decode (`B` active sequences via `forward_batch_decode`)**: All linear layers (`Q/K/V`, `Wo`, `Gate/Up/Down`, `lm_head`) coalesce `B` tokens into `[B, K] × [N, K]^T`, reading the `530 MB` weight file **once per step** regardless of `B`:
  $$\text{AI}(B) \approx 1.78 \times B \implies \text{AI}(B=8) \approx \mathbf{14.2\text{ FLOP/Byte}}$$
  Moving dramatically rightward along the Roofline slope toward compute-bound execution, unlocking **near-linear scaling** (`2.02x` at `B=2`, `3.42x` at `B=4`, peak `4.70x` active / `2.78x` background EcoQoS at `B=8..16`), while `(b, h)`-parallel GQA `paged_attention_batch_decode` attends independently over each sequence's non-contiguous page table.
- **Orthogonal Gains of Continuous Batching**: Even when comparing against a Static Batching baseline that **also uses `forward_batch_decode`**, eliminating head-of-line padding on mixed short (`max_new=6`) and long (`max_new=40`) requests cuts scheduler iterations from `120 -> 65` steps, lifting total throughput by **`1.48x–2.51x`** and accelerating average TTFT by **`1.45x–3.34x`**.

---

## 7. Dependency-Free Qwen2 Byte-Level BPE Tokenizer

Implemented purely in C++20 ([tokenizer.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/engine/tokenizer.cpp) + [unicode_tables.h](file:///d:/Antigravity%20IDE/Code/mini-infer/src/engine/unicode_tables.h)) directly reading `vocab`, `merges` (`151,387` rules), and `22` `special_tokens` from `.minf v2` without `std::regex`, JSON parsers, or Python:
1. **Stage 1 (Special Tokens)**: Greedy substring split passing `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, etc. unnormalized directly to their token IDs (`151643..151664`).
2. **Stage 2 (UAX #15 NFC)**: Canonical decomposition + combining class canonical ordering + Hangul algorithmic/primary composition using compact compile-time tables generated by [gen_unicode_tables.py](file:///d:/Antigravity%20IDE/Code/mini-infer/tools/gen_unicode_tables.py).
3. **Stage 3 (Hand-Written 7-Branch Codepoint Pre-Tokenizer)**: Exact state machine replicating Qwen2's regex `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+` — preserving single-digit `\p{N}` splits, case-insensitive English contractions, and `\s+(?!\S)` indentation lookahead rules.
4. **Stage 4 (GPT-2 Byte-to-Unicode + Min-Heap BPE + Streaming UTF-8)**: O(N log N) min-heap merges prioritizing `(lowest rank, leftmost offset)`, plus `StreamingDecoder` holding incomplete multi-byte UTF-8 lead sequences across token boundaries so multi-byte CJK/Emoji tokens never emit replacement characters (`U+FFFD`) mid-stream (`1,758/1,758` **100.0%** exact match against HuggingFace `AutoTokenizer`).


---

## 8. Cross-Family Generalization: `Qwen2.5-1.5B` & `Llama-3.2-1B` (Phase 9)

Without changing `sizeof(MinfHeader)` (still strictly **64 bytes**) or breaking any existing `v1.0.0` `.minf` binary, Phase 9 extends `.minf v2` using two flag bits and one optional tensor directory entry:

| Extension | Flag Bit | Payload / Behavior | Backward Compatibility |
| :--- | :---: | :--- | :--- |
| **Llama-3 Piecewise RoPE** | `kMinfFlagLlama3Rope = 1u << 2` | Optional FP32 `[4]` tensor `"model.rope_scaling"` = `[factor, low_freq_factor, high_freq_factor, original_max_position_embeddings]` | Absent on Qwen2/legacy files → standard RoPE (`rs.enabled = false`) |
| **Llama-3 `tiktoken` BPE** | `kMinfFlagLlama3Tokenizer = 1u << 3` | Selects `TokenizerProfile::LLAMA3`: skips UAX #15 NFC, matches `\p{N}{1,3}` (1–3 Unicode digits) instead of `\p{N}` | Absent on Qwen2/legacy files → `TokenizerProfile::QWEN2` |

### Key Implementation Details
- **Exact Llama-3 Frequency Scaling** (`LlamaModel::compute_rope_inv_freq`, `double` precision): matches HuggingFace `_compute_llama3_parameters` across all three wavelength zones (`wavelen < orig_ctx/high_f` unchanged, `wavelen > orig_ctx/low_f` divided by `factor`, intermediate smoothed linearly). Runtime `hdr.max_seq_len` is capped at `min(max_position_embeddings, 32768)` while RoPE uses `original_max_position_embeddings = 8192`.
- **Dynamic EOS & Fast Special Token Lookup**: `Tokenizer::load_bpe` populates `eos_token_ids_` dynamically from `{"<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>"}` and initializes a 256-byte `special_first_byte_[]` table so scanning 256 Llama-3 special tokens runs in O(1) on ordinary bytes.
- **Chat Template Auto-Detection** ([main.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/cli/main.cpp)): detects `<|start_header_id|>` + `<|eot_id|>` to emit **Llama-3 Instruct** headers (`<|begin_of_text|>` on Turn 1 only, incremental `PagedKVCache` reuse on subsequent turns), otherwise uses **Qwen2 ChatML**.
- **Streaming `export_hf.py`**: indexes tensor shapes via `safe_open(...).get_slice(k).get_shape()` in Pass 1 and streams/quantizes one tensor at a time in Pass 2, keeping peak RAM bounded even when exporting `Qwen2.5-1.5B-Instruct` FP32 (`5.89 GB`).
- **CMake Cross-Platform Guard**: `-Wa,-muse-unaligned-vector-move` is scoped to `$<$<BOOL:${MINGW}>:...>` so Linux GCC builds cleanly in [`.github/workflows/ci.yml`](file:///d:/Antigravity%20IDE/Code/mini-infer/.github/workflows/ci.yml) alongside Windows MSYS2 MinGW64 (`-Werror`).
