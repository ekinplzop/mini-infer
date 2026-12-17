# `mini-infer` 系统架构精讲与高频面试题库

> ⚠️ **阶段说明（Phase 0）**：当前项目正按 `docs/ROADMAP.md` 严格推进真实模型对齐。在 Phase 3（真实权重与 HuggingFace 逐层误差 < 1e-3）及 Phase 5（真实模型冷缓存压测）通过之前，文中保留的加速比数据均注明为 **“合成权重，仅用于内核对比”**，不代表真实模型上线吞吐，且暂不回填真实吞吐数字至简历条目。

---

## 一、系统全局架构与源码地图

| 模块 | 头文件 | 实现文件 | 核心职责 |
| :--- | :--- | :--- | :--- |
| **配置与格式** | [config.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/config.h)<br>[minf_format.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/minf_format.h) | — | 模型超参、`BackendType` 枚举、`.minf` 二进制格式定义 |
| **内存与零拷贝加载** | [memory.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/memory.h)<br>[mmap_file.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/mmap_file.h) | [memory.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/core/memory.cpp)<br>[mmap_file.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/core/mmap_file.cpp) | 64B 对齐分配、`ArenaAllocator` 推理草稿池、跨平台 `CreateFileMapping`/`mmap` |
| **计算算子与量化** | [kernels.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/kernels.h) | [naive_kernels.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/ops/naive_kernels.cpp)<br>[avx2_kernels.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/ops/avx2_kernels.cpp)<br>[quant_kernels.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/ops/quant_kernels.cpp) | 标量参考算子、AVX2+FMA+OpenMP 向量化算子、`Q8_0` 整型 SIMD 量化矩阵乘 |
| **PagedAttention** | [paged_kv_cache.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/paged_kv_cache.h) | [paged_kv_cache.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/kv_cache/paged_kv_cache.cpp) | 物理块池、逻辑-物理页表、引用计数 Prefix Sharing、Copy-on-Write、GQA 分页注意力 |
| **模型前向推理** | [llama_model.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/llama_model.h) | [llama_model.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/model/llama_model.cpp) | Decoder-only Transformer 前向（`forward_prefill` + `forward_token`） |
| **调度与采样** | [scheduler.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/scheduler.h)<br>[sampler.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/sampler.h)<br>[tokenizer.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/tokenizer.h) | [scheduler.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/engine/scheduler.cpp)<br>[sampler.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/engine/sampler.cpp)<br>[tokenizer.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/engine/tokenizer.cpp) | Continuous Batching 调度框架、Top-K/Top-P 采样、Tokenizer |
| **测试与压测** | — | [test_all.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/tests/test_all.cpp)<br>[bench_engine.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/benchmarks/bench_engine.cpp) | 单元测试套件与合成内核微基准（待 Phase 5 替换为真实模型冷缓存压测） |

---

## 二、核心技术原理与工程 Trade-off

### 1. 为什么 Decode 阶段是 Memory-Bound，以及 INT8 `Q8_0` 如何减少访存？
- **算术强度（Arithmetic Intensity）分析**：
  - Autoregressive Decode 每次只生成 1 个 token，矩阵乘退化为 **GEMV**（`y = W * x`）。对一个 $N \times K$ 矩阵，计算量约 $2NK$ FLOPs，但需要从内存读取 $4NK$ 字节（FP32），算术强度仅为 **0.5 FLOP/Byte**，远低于现代 CPU 的屋脊线拐点，因此性能受限于内存/缓存带宽。
- **`Q8_0` 对称分组量化（`group_size = 32`）**：
  - 每 32 个 FP32 权重提取一个 $\text{scale} = \frac{\max(|w|)}{127.0}$，权重压缩为 $[-127, 127]$ 的 `int8_t`。每个权重仅占 $(32 \times 1 + 4) / 32 = 1.125\text{ Byte}$，内存占用降为 FP32 的 **1/3.56**。
- **AVX2 整型点积核（避免循环内反量化）**：
  - 先将输入向量 $x$ 量化为 `Q8_0`（$O(K)$ 开销，所有行共享），内核再利用 `_mm256_sign_epi8` + `_mm256_maddubs_epi16` + `_mm256_madd_epi16` 一次处理 32 个 `int8 × int8` 乘加并累加到 8 个 `int32`，每组仅乘一次 `w_scale * x_scale`。
  - 权重和激活严格钳位在 `[-127, 127]`（排除 `-128`），因此 `127 * 127 * 2 = 32258 < 32767`，保证 `_mm256_maddubs_epi16` 不会发生 `int16` 溢出。
  - *合成权重（仅用于内核对比）*：在 `5632 x 2048` 矩阵上（单矩阵约 6.5 MB，可驻留于 L3 缓存内），INT8 `Q8_0` 较单线程标量 Naive 加速 `32.81x`。注：真实大模型冷缓存带宽及多线程加速比需在 Phase 5 实测。

### 2. PagedAttention 与 Copy-on-Write（CoW）前缀共享
- **物理块池设计**：统一分配 `[num_blocks, n_layers, 2, block_size, n_kv_heads, head_dim]` 连续池，每个请求通过 `SequenceKVTable.block_ids` 逻辑映射到非连续物理块（默认 `block_size = 16`）。
- **CoW（写时复制）**：`fork_sequence(src, dst)` 时只复制 `block_ids` 数组并将物理块 `ref_counts_[blk]++`，实现前缀块的零拷贝共享。当子序列向共享的未满尾块追加新 token（`ref_count > 1`）时，`append_token_slot` 触发 CoW：新分配物理块、拷贝原块内容、将旧块 `ref_count--`，再写入新 token。
- *合成负载模拟结果（仅用于内核对比）*：100 并发请求（共享 256-token 前缀，`max_seq=2048`）场景下，相比连续最坏情况预分配 `2400.00 MB`，Paged + CoW 占用 `388.50 MB`（节省 `83.81%`）。

---

## 三、高频面试 10 问与标准回答（结合当前代码及演进路线）

1. **Q：大模型推理 Prefill 和 Decode 阶段的性能瓶颈有什么本质区别？**
   - **A**：Prefill 一次性处理长 prompt，本质是 **GEMM**，算术强度高，属于 Compute-Bound；Decode 每次生成 1 个 token，本质是 **GEMV**，算术强度仅 ~0.5 FLOP/Byte，属于 Memory-Bandwidth-Bound。Prefill 重点做寄存器分块与权重复用；Decode 重点压缩权重体积（如 `Q8_0`）与并行度调优。

2. **Q：你做 `Q8_0` 量化时为什么能比 FP32 快，如果写不好为什么反而会变慢？**
   - **A**：如果在 GEMV 内层把每个 `int8` 逐批转回 `float` 再做 FMA，指令开销大反而比 FP32 更慢。正确做法是将激活向量预先量化一次，内层用 `_mm256_maddubs_epi16` + `_mm256_madd_epi16` 整型 SIMD 一次处理 32 个元素，每组只做一次 float scale 乘加。

3. **Q：使用 `_mm256_maddubs_epi16` 时遇到什么坑？怎么保证不溢出？**
   - **A**：`maddubs` 要求首操作数为 `uint8`、次操作数为 `int8`，我利用 `_mm256_sign_epi8(w, w)` 和 `_mm256_sign_epi8(x, w)` 转换符号；并将量化值严格钳位到 `[-127, 127]`（排除 `-128`），保证无符号化与两两相加（最大 `32258 < 32767`）绝不溢出 `int16`。

4. **Q：PagedAttention 是怎么解决 KV Cache 内存碎片的？物理块太大或太小分别有什么问题？**
   - **A**：把 KV 序列切分成固定大小的物理块按需分配，消除按 `max_seq_len` 预分配导致的内部碎片和连续分配造成的外部碎片。块太小会导致页表与循环控制开销变大、访存不连续；块太大会增大最后一个未满块的内部碎片。

5. **Q：你的 Copy-on-Write（CoW）前缀共享具体是怎么触发和回收的？**
   - **A**：每个物理块维护 `ref_counts_`。`fork_sequence` 只复制页表并递增引用计数。完整块只读共享；当某条序列向共享的未满尾块（`ref_count > 1`）追加 token 时，新分配一块并拷贝旧块、原块 `ref_count--` 后再写入，释放序列时 `ref_count` 归零才回收到 `free_list_`。

6. **Q：在 MinGW + AVX2 下编译有什么特别需要注意的坑？**
   - **A**：GCC 在 Win64 ABI 上只保证 16 字节栈对齐，若 `__m256` 寄存器发生栈溢出（spill）可能生成 `vmovaps` 导致随机段错误（GCC bug 54412），因此非 MSVC 分支必须开启 `-Wa,-muse-unaligned-vector-move`。

7. **Q：为什么需要 `ArenaAllocator`，怎么严格证明真正做到“零堆分配”？**
   - **A**：在模型热路径里避免 `std::vector` 频繁构造和系统 `malloc` 锁竞争。仅靠肉眼看还不够，还需要在 Phase 5 消除 `Sampler` 等处的临时 `std::vector` 兜底，并通过重载全局 `operator new` 计数断言 decode 循环内分配次数严格为 0。

8. **Q：Continuous Batching 为什么在 CPU 上必须配合 Batched Decode GEMM？**
   - **A**：如果不把 `B` 条活跃序列的 QKV/O/MLP 线性层合并成一次矩阵乘（GEMM），只是循环逐条调 GEMV，每步依然要读 `B` 遍权重，总吞吐并不会随 batch 近似线性增长。因此 Phase 6 必须把 decode 升级为 Batched GEMM + 各自页表 Attention。

9. **Q：GQA（Grouped-Query Attention）中 KV 头如何映射与压缩存储？**
   - **A**：设 `kv_mul = n_heads / n_kv_heads`，第 `h` 个 Query 头共享第 `h / kv_mul` 个 KV 头（例如 `14 Q : 2 KV` 时 `kv_mul = 7`，KV 缓存体积直接压缩 7 倍）。

10. **Q：如何保证推理引擎的端到端数值正确性？**
    - **A**：既要做对齐/非对齐维度的标量 vs SIMD 算子单测（`< 1e-5`），更要以官方 HuggingFace `transformers` FP32 前向为黄金参考，逐层比对 Embedding、每层 Hidden State（相对误差 `< 1e-3`）以及 32 步 Greedy 解码结果完全一致。

---

## 四、简历条目占位模板（待 Phase 3/5/6 真实模型门禁全部通过后回填真实数据）

> 请严格按 `docs/ROADMAP.md` 第 6 节模板，待 Phase 3（HF 逐层对齐）、Phase 4（真 BPE）、Phase 5/6（真实模型冷缓存压测）全部通过后再填入真实数字。
