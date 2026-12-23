# `mini-infer` 系统架构总览、简历定稿与高频深水区面试宝典

> 本指南全部基于 **真实 `Qwen2.5-0.5B-Instruct`、`Qwen2.5-1.5B-Instruct` 与 `Llama-3.2-1B-Instruct`（`FP32`、离线 `Q8_0` 与离线 `Q4_0` W4A8）** 在 **Intel Core i5-13500HX（6P + 8E = 20 线程，24 MB L3，AVX2+FMA+F16C+AVX-VNNI）** 上的实测与审核门禁数据撰写（无任何合成权重占位数据）。深入底层实现细节与 Mermaid 状态机图请参阅 [DESIGN.md](DESIGN.md)。

---

## 〇、`v1.1 -> v2.0` 四大瓶颈演进与性能跃升总表

| 核心瓶颈维度 | `v1.1` 基线 | `v2.0` 架构升级 | 真实模型实测跃升（i5-13500HX P 核 `0x0FFF`, `High`） |
| :--- | :--- | :--- | :--- |
| **1. KV 容量与 Attention 临时缓冲** | 双遍 Softmax（`Arena` 物化 `scores`）+ `FP32` KV（`64 MB` 仅 `170` 块） | 单遍 **Online Softmax**（`0 B` Arena scores）+ **F16C `FP16` KV**（`341` 块） | **`64 MB` 并发 `17 -> 34`（`2.00x`, `34.0x` vs 连续预分配）**，`32/32` Greedy 一致（FP32 模型 PPL 差 **`0.0141%`**） |
| **2. 自动前缀复用与长 Prompt 尾延迟** | 手动静态前缀分叉 + 整段 Prefill 队头阻塞 + D1 边界死锁 | **64-bit 链式 Block-Hash APC**（Knuth-R 无墓碑哈希 + O(1) LRU）+ **Chunked Prefill (`128`)** + 破除 Hold-and-Wait | APC 命中 **`64.00%` / `1.54x` TTFT**；`1042`-tok 插入 **P99 ITL `5700.85 -> 1785.93 ms`（降 `3.19x`, max `4.28x`）**；Batch **`0` 堆分配** |
| **3. OpenMP 屏障开销与 AVX2 指令天花板** | 高频 OpenMP fork-join + 仅便携 AVX2（`0.5B Q8_0 t=4`: `52.69 tok/s`） | 零分配 **C++20 混合自旋 `ThreadPool`** + **CPUID `AVX-VNNI`（`w+128` 零额外权重流量）** | `0.5B Q8_0 t=4`: **`52.69 -> 68.91 tok/s`（`+30.8%`）**；VNNI Prefill **`+13%` (`t=1`) / `+11%` (`t=4`)**；对比 `llama.cpp` **`t=1` `1.20x`、`t=4` `93.0%`** |
| **4. 权重内存墙与 CRC32 校验速度** | `Q8_0` 体积下限（`530 / 1,657 MB`）+ 逐 bit CRC32（`14.2 GB` 耗时 `297.0 s`） | 离线 **`Q4_0` W4A8**（`18 B/grp`, 主体 `7.11x`, `embed=Q8_0`）+ **`constexpr` Slicing-by-8 CRC32** | **`0.5B Q4_0`: `338.28 MB`, `89.85 tok/s`（`1.32x` vs Q8_0, `1.21x` vs `llama.cpp` Q8_0）**；**`1.5B Q4_0`: `953.78 MB`, `34.07 tok/s`（`1.51x`）**；CRC32 **`14.1x`** 提速（`21.1 s`） |

---

## 一、核心工程成果与全门禁实测成绩单

| 验证维度 | 实测命令 / 工具 | 核心量化指标（100% 真实多模型实测） |
| :--- | :--- | :--- |
| **跨家族 HuggingFace 逐层对齐** | [compare_golden.py](../tools/compare_golden.py) | `Qwen2.5-0.5B` 最大 L2 误差 **`6.083e-6`** (`32/32`)；`Qwen2.5-1.5B` **`3.239e-5`** (`32/32`)；**`Llama-3.2-1B`（`rope_type=llama3`）`2.135e-6` (`32/32`)** |
| **纯 C++20 双家族 BPE 分词器** | [tokenizer_cases.py](../tools/tokenizer_cases.py) | 零依赖手写（无 `std::regex`），支持 `QWEN2`（NFC + `\p{N}`）与 `LLAMA3`（无 NFC + `\p{N}{1,3}` + 动态 EOS）；`Qwen2.5-0.5B` **`1,758/1,758`**、`Qwen2.5-1.5B` **`1,250/1,250`**、**`Llama-3.2-1B` `1,290/1,290`（100.0% 零误差）** |
| **离线 `Q8_0` / `Q4_0` 与 CRC32** | [export_hf.py](../tools/export_hf.py) + [eval_ppl.py](../tools/eval_ppl.py) | Slicing-by-8 CRC32（`14.2 GB` 实盘 **`14.1x`** 提速）：`Q8_0` 压缩 **`3.55x`**（`0.5B/1B/1.5B` PPL 差 `0.81% / 0.02% / 1.11%`）；`Q4_0` W4A8 主体 **`7.11x`**（`0.5B` `338.28 MB` / `21.38%`, `Llama-3.2-1B` `804.07 MB` / `28.60%`, `1.5B` `953.78 MB` / `8.88%`，优于 `llama.cpp` 有符号尺度 `19.18%`） |
| **全链路零堆分配铁证** | [test_all.cpp](../tests/test_all.cpp) | 重载全局 `::operator new` / `new[]`（`nm -C` 核实 `_Znwy` 实绑定），**`20/20` 单测全过**（`-Werror` 0 警告）：单序列 `64` 步、`B=4` 批处理 `32` 步（`FP32/Q8_0/Q4_0` + `FP32/FP16 KV`）与 `200` 次 `ThreadPool` 分发均严格 **`0` 次堆分配** |
| **`v2.0` P 核性能 & `llama.cpp` 对标** | [bench_phase11.cpp](../benchmarks/bench_phase11.cpp) | `0.5B Q8_0`（Spin Pool + CPUID AVX-VNNI）：`t=1` **`31.32 vs 26.08 tok/s` (`1.20x`)**、`t=4` **`68.91 (AVX2) / 68.18 (VNNI) vs 74.10 tok/s` (`92.0%–93.0%`)**、`t=8` `61.64 vs 84.62`；`Q4_0 t=4`：`0.5B` **`89.85 tok/s`**（`1.21x` vs `llama.cpp` Q8_0），`Llama-3.2-1B` **`39.78 tok/s`**（`1.43x` vs Q8_0 `27.77`），`1.5B` **`34.07 tok/s`**（`1.51x` vs Q8_0） |
| **Batched GEMM + 连续批处理** | [verify_phase6.py](../tools/verify_phase6.py) | `N=10` 异构并发（含 4 次抢占重算 + 6 次 CoW）**FP32/Q8_0 均 `10/10` 逐 token 一致**；`B=8` Batched Decode 达 **`238.00 tok/s`（`4.70x`）**；同口径对比 Static Batching 吞吐 **`1.48x~2.51x`**、TTFT 降 **`1.45x~3.34x`**；Chunked Prefill (`128`) 将长 Prompt 插入 P99 ITL 降低 **`3.19x`**（max **`4.28x`**） |
| **Online Softmax + `FP16` KV + APC** | [bench_phase10.cpp](../benchmarks/bench_phase10.cpp) | `64 MB` KV 预算：`FP32 KV` **`17`** 并发 → **`FP16 KV` `34` 并发（`34.0x` vs 连续预分配）**；自动 Block-Hash APC（Knuth-R + O(1) LRU）命中 **`64.00%`**、TTFT **`1.54x`**；手动前缀共享净省 **`73.08%`** 峰值 KV 物理块（`104→28`）、TTFT **`10.11x`** |

---

## 二、3 版可直接复制进简历的项目描述（数字 100% 真实自洽）

> **使用建议**：校招/实习投递时，根据岗位JD选择对应版本，确保简历上写出的每一个指标都能在本项目的单测/脚本/源码中现场追溯。

### 版本 A：AI Infra / 大模型推理引擎岗专项版

**mini-infer：零依赖 C++20 跨家族大模型推理引擎（`v2.0.0`）**（个人独立研发 · 开源作品）
- **跨家族模型对齐与 `.minf v2` 存储基建**：自研向后兼容的 `.minf v2` 零拷贝 `mmap` 格式（64B 头 + 128B 目录 + `constexpr` Slicing-by-8 CRC32，14.2 GB 实盘校验提速 **`14.1x`**）与纯 C++20 双家族 BPE 分词器（无 `std::regex`，支持 `Qwen2` NFC/`\p{N}` 与 `Llama-3` 无 NFC/`\p{N}{1,3}`/动态 EOS，**`4,298`** 条门禁 + **`1,142`** 条盲测 **100% 零误差**）；对齐 `Qwen2.5-0.5B/1.5B` 与 `Llama-3.2-1B`（含分段频率 RoPE）误差 **`2.14e-6~3.24e-5`**、`32/32` 全一致，配置 Linux/Win64 双平台 `-Werror` CI。
- **自旋线程池、CPUID `AVX-VNNI` 与 `Q4_0` W4A8 量化内核**：编写零堆分配 C++20 混合自旋 `ThreadPool`（替代 OpenMP 屏障，`0.5B Q8_0 t=4` Decode 由 `52.69` 跃升至 **`68.91 tok/s`，`+30.8%`**）；运行时 CPUID 动态分发 **`AVX-VNNI`（`w+128` 寄存器偏移恒等式，消除 `w_group_sums` 额外 DRAM 流量与 4 条预取流，Prefill `+4%~+13%`）**；落地离线 **`Q4_0` W4A8**（主体 `7.11x`，分半 nibble 打包 + `sum(q_w*q_x)-8*sum(q_x)`），**`0.5B` `338.28 MB` 达 `89.85 tok/s`（`1.21x` vs `llama.cpp` Q8_0）**、**`Llama-3.2-1B` `804.07 MB` 达 `39.78 tok/s`（`1.43x` vs Q8_0）**、**`1.5B` `953.78 MB` 达 `34.07 tok/s`（`1.51x` vs Q8_0，PPL 差 `8.88%` 优于有符号 `max/-8` 的 `19.18%`）**；同绑 P 核对比 `llama.cpp b13418`（Q8_0）：**`t=1` `1.20x`、`t=4` `92.0%–93.0%`、`t=4 B=8` `93.3%`**。
- **Online Softmax、`FP16` KV 与自动 Block-Hash 前缀缓存**：实现单遍 **Online Softmax**（`Arena` scores **`0` 字节**）与 F16C **`FP16` KV Cache**（`64 MB` 并发 **`17 -> 34` 条 / `34.0x` vs 连续预分配**，`32/32` Greedy 一致）；基于 64-bit 链式哈希 + **Knuth Algorithm R 无墓碑开放寻址表** + 侵入式 O(1) LRU 实现 **自动前缀缓存（APC）**（`64.00%` 命中率、`1.54x` TTFT 加速，严守 `used+free+evictable==total`）；手动共享前缀净省 **`73.08%`** 峰值 KV 物理块、TTFT 加速 **`10.11x`**。
- **连续批处理、Chunked Prefill 与全链路零堆分配铁证**：实现 `forward_batch_decode`（`B=8` **`238.00 tok/s` / `4.70x`**，连续批处理较同口径静态批处理吞吐 **`1.48x~2.51x`**、TTFT 降 **`1.45x~3.34x`**）与调度级 **Chunked Prefill (`128`)**（长 Prompt 插入 **P99 ITL 降 `3.19x` / max `4.28x`**，根治常驻前缀与 Hold-and-Wait 死锁 D1）+ Per-Request 独立 RNG；经全局 `::operator new` 钩子（`nm -C` 验证）实测单序列 64 步与批处理 `B=4` 32 步（含 `Q4_0+FP16 KV`）均严格 **`0` 次堆分配**（`20/20` 单测全过）。

### 版本 B：C++ 高性能系统 / 基础架构通用版

**mini-infer：现代 C++20 高性能张量计算与并发内存调度系统（`v2.0.0`）**
- **系统级内存、无锁线程调度与零堆分配保证**：基于 `mmap` 与 64B 对齐实现 `.minf v2` 零拷贝加载器（`constexpr` Slicing-by-8 CRC32 校验 14.2 GB 提速 **`14.1x`**）；设计单调池 `ArenaAllocator` + `ArenaScope` 与 **C++20 零分配混合自旋 `ThreadPool`**（函数指针 trampoline + `400×_mm_pause()` 短自旋 + `seq_cst` CV 休眠，吞吐较 OpenMP **`+30.8%`**），通过全局 `::operator new/new[]` 实测单序列 64 步、批处理 32 步与 200 次线程池分发均 **`0` 次堆分配**。
- **SIMD 微架构、缓存局部性与动态指令分发**：基于 AVX2/FMA/F16C 与 **CPUID 运行时动态分发 `AVX-VNNI`**（杜绝全局 `-mavxvnni` 引发异构 CPU `SIGILL`），通过 `4×M` 寄存器分块、`nb` 外层 L1 复用与 **`w+128` 零额外 DRAM 流量恒等式** 根治跨核伪共享及 L1D 预取流溢出（Prefill 降耗 `2.45x`、`+4%~+13%` VNNI 增益，`B=8` 吞吐 **`4.70x`**），实现 `Q8_0` (`3.55x`) 与 `Q4_0` W4A8 (`7.11x` 主体) 量化加速 **`1.32x~1.51x`**。
- **页式内存池、无墓碑哈希 LRU 与并发死锁根治**：实现字节化 `FP32/FP16` 页式块池（`64 MB` **`34.0x`** 并发密度）+ CoW 前缀共享（净省 **`73.08%`**）+ **Knuth Algorithm R 无墓碑哈希表 / 侵入式 O(1) LRU** 自动缓存（5,000 轮高压置换零泄漏）；实现带 **Hold-and-Wait 破除** 与超限快拒的迭代级抢占/Chunked Prefill 调度器（**P99 ITL 降 `3.19x`**），三模型 `N=10` 抢占/CoW 并发 **`10/10` 逐 token 一致**。
- **零外部依赖工程基建与跨平台 CI**：手写 UTF-8 状态机、UAX #15 NFC 与最小堆双家族 BPE（覆盖三模型 **`4,298`** 条门禁 + **`1,142`** 条独立盲测 **100% 零误差**），搭建 Linux/Win64 GitHub Actions `-Werror` CI 与 `audit.ps1` 自动化红线门禁（含本机盘符 URI 扫描）。

### 版本 C：一页纸简历精炼 4 行版

**mini-infer `v2.0` — 零依赖 C++20 大模型推理引擎（`Qwen2.5-0.5B/1.5B` + `Llama-3.2-1B`）**
- 使用 **C++20 + 自旋 `ThreadPool` + CPUID `AVX-VNNI` / AVX2 / F16C** 从零实现跨家族推理引擎：`.minf v2` 零拷贝格式（Slicing-by-8 CRC32 提速 **`14.1x`**）与双家族 BPE（**`4,298`** 门禁 + **`1,142`** 盲测 100% 零误差），三模型误差 **`2.14e-6~3.24e-5`**、`32/32` 全一致，双平台 `-Werror` CI。
- 落地 `Q8_0`（`w+128` 零额外 DRAM 流量 VNNI，Prefill **`+13%`**）与离线 **`Q4_0` W4A8**（主体 **`7.11x`**，**`0.5B` `89.85 tok/s` / `1.21x` vs `llama.cpp` Q8_0**，**`Llama-3.2-1B` `804 MB` / `39.78 tok/s` / `1.43x` vs Q8_0**，**`1.5B` `954 MB` / `34.07 tok/s` / `1.51x` vs Q8_0**）；`ThreadPool` 较 OpenMP **`+30.8%`**，P 核 `Q8_0` 对标 `llama.cpp b13418` **`t=1` `1.20x`、`t=4` `93.0%`**。
- 实现单遍 **Online Softmax**（`0 B` scores）+ **F16C `FP16` KV**（`64 MB` **`34.0x`** 并发）+ **64-bit Block-Hash APC**（Knuth-R 无墓碑哈希 + O(1) LRU，**`64%` 命中 / `1.54x` TTFT**）+ 手动前缀共享净省 **`73.08%`** 峰值 KV / **`10.11x`** TTFT。
- 实现 **`forward_batch_decode`（`B=8` `238 tok/s` / `4.70x`）**、连续批处理（吞吐 **`1.48x~2.51x`**）与 **Chunked Prefill（P99 ITL 降 `3.19x` + 根治 D1 死锁）**；全局 `operator new` 实测单序列 64 步与 `B=4` 批处理 32 步均 **`0` 堆分配**（`20/20` 单测全过）。

---

## 三、20 道深水区面试追问与满分回答（融入真实排障实战）

### 1. MinGW Win64 ABI 栈对齐与 AVX2 `vmovaps` 崩溃
- **Q**：在 Windows 上用 MinGW GCC 编译 AVX2 代码时遇到过什么底层 ABI 坑？怎么解决的？
- **A**：Win64 ABI 仅保证调用边界 **16 字节栈对齐**，而不保证 AVX2 所需的 32 字节对齐。当优化器在 `__m256` 寄存器压力大发生栈溢出（register spill）时，GCC 默认可能发射要求 32B 对齐的 `vmovaps`，一旦栈帧未对齐 32B 就会在运行时触发 `0xC0000005`（Access Violation）随机崩溃（GCC Bug 54412）。我们在 [CMakeLists.txt](../CMakeLists.txt) 非 MSVC 分支强制添加 `-Wa,-muse-unaligned-vector-move`，让汇编器把栈相关对齐访存转换为安全的 `vmovups`，并在代码内显式使用 `_mm256_loadu_ps` / `aligned_alloc_64`。

### 2. Review 1 压力盲测定位的两个 Arena OOM 缺陷（Bug B1 & B2）
- **Q**：你的 `ArenaAllocator` 怎么处理算子草稿内存与超长序列激活？出现过什么崩溃，怎么根治的？
- **A**：Phase 3 后盲测抓出了两个 OOM：① **B1（`M=150` INT8 OOM）**：每层 7 个量化算子和 `paged_attention_decode` 都从 `arena_` 线性追加临时激活量化缓冲却从未释放，导致 24 层消耗按 $O(L \times \text{ops})$ 滚雪球膨胀；我们在 [memory.h](../include/mini_infer/memory.h) 新增保留 `peak_offset_` 的 `mark()/restore()` 及 RAII 守卫 `ArenaScope`，算子退出即刻回滚偏移（`M=18` INT8 峰值从 `7.80 MB` 骤降至 `1.05 MB`）。② **B2（`M=600` FP32 OOM）**：`init_arena` 按 `min(max_seq_len, 512)` 初始化，长 prompt 直接越界；我们在 `forward_prefill` 实现了 `kPrefillChunkSize=256` 的 **Chunked Prefill**，任意 32K 长序列都被切成 256-token 块复用同一片 Arena，实测 `M=700` 跨 3 chunk 峰值锁死在 `13.57 MB (FP32)` / `14.94 MB (Q8_0)`。

### 3. 如何“证明”而不只是“口头声称” Decode 阶段零堆分配？
- **Q**：你怎么证明整个 Decode 热路径没有任何隐式动态分配？排查过哪些隐藏的 `malloc`？
- **A**：排查后清除了两大隐式堆分配来源：① [sampler.cpp](../src/engine/sampler.cpp) 原先每步分配 `151,936` 项的 `std::vector<pair<float, int32_t>>`（`1.2 MB/step`）并对全词表做 15 万次 `std::exp()`，现改为预 `reserve` 的 `workspace_`，且利用 `exp` 单调性先用大小 `K` 的最小堆筛选 Top-K 再仅对 40 个元素算 `std::exp()`；② `PagedKVCacheManager` 在 `allocate_sequence` 和 `fork_sequence` 时提前 `block_ids.reserve(max_blocks)`，防止跨越 16-token 块边界时 `push_back` 扩容。证明方式上，在 [test_all.cpp](../tests/test_all.cpp) 重载全局 `::operator new` / `new[]`（用 `nm` 验证 `_Znwy` 符号绑定在可执行文件 `T` 段未被旁路），`test_zero_heap_alloc_decode` 连续运行 **64 步 Decode × 4 组模式**实测堆分配次数严格等于 `0`。

### 4. `Q8_0` `_mm256_maddubs_epi16` 的有符号转换与防溢出数学证明
- **Q**：AVX2 没有原生的 `int8 × int8 -> int32` 指令，你怎么高效计算 `Q8_0` 点积，如何绝对保证不溢出？
- **A**：使用 `_mm256_maddubs_epi16(u8, s8)`，它把相邻两个字节乘积相加写入 `int16` 并带有饱和行为。因此我们用两条指令把双有符号乘法无分支转为“一非负一有符号”：`abs_w = _mm256_sign_epi8(vw, vw)`、`signed_x = _mm256_sign_epi8(vx, vw)`，再用 `_mm256_madd_epi16(..., ones16)` 垂直扩位相加到 8 个 `int32`。关键数学保证在于量化时**严格将权重与激活钳位在 `[-127, 127]`（绝不用 `-128`）**：一方面避免 `-(-128)` 在 `int8` 中溢出，另一方面相邻两项乘积和最大值为 `127 × 127 + 127 × 127 = 32,258 < 32,767 (INT16_MAX)`，严格永不发生 `int16` 饱和截断。

### 5. `gemm_q8_0_avx2` 跨核伪共享（False Sharing）真实排障案例
- **Q**：你遇到过最典型的多核性能异常是什么？怎么定位并解决的？
- **A**：Review 2 压测时发现一个反直觉现象：`M=150` INT8 Prefill 仅需 `548 ms`，但 `M=700`（输入仅增 `4.67x`）耗时却暴涨 `18.8x` 到 `10,289 ms`！排查 [quant_kernels.cpp](../src/ops/quant_kernels.cpp) 发现两重病根：① 外层循环直接按单个输出列 `r = 0..N-1` 划分 OpenMP 线程并写 `C[m*N + r]`，导致相邻线程写同一条 **64B 缓存行** 内的相邻 float，每步都触发 MESI 缓存行无效乒乓；② 每算 1 个输出通道就把 `[M, K]` 量化激活从 L2/L3 重扫一遍（单层高达数 GB 重复流量）。改成 **`4×M` 寄存器分块（加载一次权重同时点积 4 行激活）+ `64B` 对齐 `N` 条带分片** 后，`M=700` 直接从 `10,289 ms` 降到 **`4,200.84 ms`（`2.45x`）**。

### 6. Batched Decode 为何在 `B=8` 掉速？`nb` 外层 L1 复用与核融合破局
- **Q**：把 `forward_token` 升级到 `forward_batch_decode` 后，小 Batch（`B=2, 4, 8, 16`）分块有哪些关键调优？
- **A**：Phase 6 初版我们用 `mb` 作为二维分块外层，且使用 `schedule(guided)`：这导致两个隐患：① `B=8, 16` 时 `mb=0..3`，外层分块会把 530 MB 模型权重重复从 DRAM 流式读入 2~4 遍（致使 `B=8` 反而比 `B=4` 慢）；② `lm_head` 有 `151,936` 行，`schedule(guided)` 在末尾 `chunk=1` 产生严重动态调度锁竞争，且 24 层 × 7 个独立投影屏障过多。最终我们重构为：**`nb` 外层 + `kTileN=16` L1 复用分块**（`16 × 896 B = 14.3 KB` 权重条带在 L1d 内连续复用跨所有 `mb` 行，保证 530 MB 权重每 step 只出 DRAM 一次）、`omp_chunk = max(1, n_blocks/64)` 的粗粒度 `dynamic` 调度，并新增预量化融合核 **`gemm_q8_0_qkv_prequant_avx2`** 与 **`gemm_q8_0_gate_up_swiglu_prequant_avx2`**（层内屏障由 7 次砍至 4 次且消灭 `HB2` 中间落盘），使满血时钟下 `B=8` 一举跃升至 **`238.00 tok/s`（`4.70x`）**。

### 7. 单线程反超 `llama.cpp` `1.23x`，为什么 12 线程时 `llama.cpp` 更快？
- **Q**：你和官方 `llama.cpp` 在同机纯 CPU 同配置做了真实对标，为什么单线程你快 `23%`，而多线程峰值是它的 `~59%`？
- **A**：非常诚实的微架构对照（`bench_phase5.json` + Review 3 独立核验）：
  - **单线程胜出（`25.38 vs 20.62 tok/s`，`1.23x`）**：`.minf v2` 忠实实现了 `tie_word_embeddings=1`（`Q8_0` 权重体积仅 **`530.2 MB`**），而同模型 `GGUF` 未绑共享输出头（`638.7 MiB`），同时 `mini-infer` 消除了每层重复量化与多余控制流开销，访存更紧致。
  - **多线程差距（峰值 `54.48 vs 92.65 tok/s`）**：在 i5-13500HX 上，`llama.cpp` 运行时检测到了 Raptor Lake 的 **`AVX-VNNI` (`vpdpbusd`)** 专用内积指令（1 条指令等效手写 `AVX2` 的 `sign_epi8 + maddubs + madd` 4 条指令！），并且使用了无 fork-join 屏障开销的常驻自旋线程池；而 `mini-infer` 为保持通用 AVX2 可移植性并遵循 OpenMP 标准同步原语，仍能达到同 `t=4` 线程的 **`75.7%~91.3%`** 和 Prefill `t=20` 的 **`86.8%`**。

### 8. 异构大小核（6P+8E）线程扩展曲线与 Windows 11 EcoQoS 现象
- **Q**：为什么你的 Prefill 在 20 线程最快，而 Decode 却在 4 线程见顶、20 线程反而掉到 `41.95 tok/s`？
- **A**：这是**计算受限 vs 带宽受限**与**大小核（P-core + E-core）拖尾**叠加的典型表现：Prefill 是高度计算受限的 GEMM，6P+8E 全部 20 个逻辑核一起算能达到 `368.52 tok/s`；而单序列 Decode 是极度 DRAM 带宽受限的 GEMV，**4 个高频 P 核（`54.48 tok/s`）就已打满双通道 DDR5 内存带宽**，继续加到 14~20 线程不仅没有多余带宽可用，还会因为 E 核算得慢拖住 OpenMP `parallel for` 屏障同步（straggler）外加 24 层屏障延迟放大而性能回退。同时，Windows 11 后台无焦点进程会被 Intel Thread Director 触发 **EcoQoS 能效调度**（单核与多线程频率约降为前台的 50%~55%，`B=1` 约 `26 tok/s`，`B=16` 最高 `71.38 tok/s`），因此实测与基准需要严格区分前台满血态与后台态。

### 9. Batched Decode GEMM 与 Continuous Batching 的正交收益是如何公平拆解的？
- **Q**：很多仓库对比 Continuous Batching 时把“串行调 GEMV”和“Batched GEMM”混在一起比，你的实验是怎么避免不公平对比的？
- **A**：在 [scheduler.cpp](../src/engine/scheduler.cpp) 中，我们**把基线 `run_static_batch_baseline` 也一起升级成调用 `forward_batch_decode`**！因此实验把两类正交收益彻底剥离（Review 4 高度认可）：① **算子/访存层收益（`forward_batch_decode` vs 串行 GEMV）**：把 $B$ 遍权重读取合并为 1 遍，算术强度从 ~1.78 随 $B$ 成倍右移，吞吐提升高达 **`4.70x`**；② **调度层收益（Continuous vs Static，同为 Batched GEMM）**：消除短请求被同批长请求（`max_new=40` vs `6`）造成的队头阻塞与空转步（总迭代步从 **`120` 步直降为 `65` 步**），纯粹凭借空闲槽位实时接纳把总吞吐再拔高 **`1.48x~2.51x`**、平均 TTFT 降低 **`1.45x~3.34x`**。

### 10. `PagedKVCacheManager` 物理利用率守恒与 Gate 4 净节省口径修正
- **Q**：在 Prefix Sharing 下怎么统计 KV 内存利用率才不会算出“超过 100%”的 Bug？怎么严格核对省下的块数？
- **A**：最初 Pitfall P2 把每条逻辑序列的 `seq_len` 相加除以已分配物理块字节，在 `fork_sequence` 后会算出 `>100%` 的虚假利用率。修复方式是在 `KVTelemetry` 中维护 `max_slots[phys]` **按物理块 ID 去重**统计真实写入的物理槽位，从数学上恒保 `physical_utilization <= 1.0`（例如 Gate 1 为 `0.9653`、Gate 3 为 `1.0000`、Gate 4 为 `0.9375`）。同样地，统计 Gate 4 端到端前缀共享收益时，由于母版前缀序列（`prefix_seq_id = -1`，占 `12` 块）也驻留在同一个池里，不能拿包含母版逻辑块差的 `88` 去直接除以无共享基线 `104`（否则 `88/104 = 84.62%` 与 `104 -> 28` 差值矛盾）；正确口径是 **净节省峰值物理块 `104 - 28 = 76` 块（`76/104 = 73.08%`）**，同时单独注明 8 条子序列共复用了 `88` 个前缀块引用。

### 11. 紧缩 KV 预算下的 Recompute 抢占、CoW 与 100% 并发一致性保证
- **Q**：如果运行中的序列把空闲 KV 块耗尽了怎么办？被抢占后与共享前缀结合怎么保证输出和单独跑逐 token 完全一致？
- **A**：`ContinuousBatchScheduler::step` 在调用 `forward_batch_decode` 前先汇总存活序列本步所需新块总数 `total_decode_blocks_needed()`；一旦超出空闲池，按尾部优先（最新接纳序列 `running_.back()`）执行 **Recompute 抢占**：释放其 KV 物理块、`preemptions++` 并插回 `waiting_` 队头。当后续内存释放重新接纳时，如果该请求最初匹配 `shared_prefix_tokens_`，会再度零拷贝 `fork_sequence(prefix_seq_id_)` 复用静态前缀块，仅重算 `[shared_len .. prompt_len + already_generated_len)` 区间，且写入共享未满尾块时自动触发 CoW 复制隔离。在 `Qwen2.5-0.5B-Instruct` FP32 与 Q8_0 双模型上的 Gate 1（`N=10` 含 4 次抢占与 6 次 CoW），实测 **10/10 与单条串行 Greedy 逐 token 完全一致、0 物理块泄漏**。

### 12. 为什么拒绝 `std::regex` 而纯手写 Qwen2 Byte-Level BPE 分词器？
- **Q**：C++ 实现与 HuggingFace 100% 一致的 Qwen2 分词器最难的地方在哪里？
- **A**：C++11/20 标准库的 `<regex>` 既**不支持 `\p{L}` / `\p{N}` Unicode 字符类**，也无法原生处理 UTF-8 码点属性且回溯极慢。我们利用 Python 脚本离线抽出紧凑 `constexpr` Unicode 查找表（[unicode_tables.h](../src/engine/unicode_tables.h)），在 [tokenizer.cpp](../src/engine/tokenizer.cpp) 手写完整 4 步流水线：① Special Tokens 优先直通切分；② UAX #15 NFC（规范分解 + 组合类排序 + 韩文算法合成）；③ 码点级 7 分支预切分状态机（精确复现不区分大小写缩写、`\p{N}` 单数字切分及 `\s+(?!\S)` 逆向空白前瞻规则，彻底决定代码多行缩进切分）；④ GPT-2 Byte-to-Unicode 与 `O(N log N)` 最小堆 BPE 合并，加上按字节缓冲的 `StreamingDecoder` 防止跨 token 汉字/Emoji 吐出 `` 乱码。最终在 1,250 条门禁用例与 508 条对抗盲测中达到 **`1,758/1,758`（100.0%）零误差**。

### 13. 与 HuggingFace 逐层对齐时重点验证了哪些细节？
- **Q**：推理框架最容易错在什么地方？你怎么锁定 `Qwen2.5-0.5B-Instruct` 的隐藏 bug？
- **A**：大模型前向只要有一个符号或顺序搞错，后面的隐状态误差就会指数级发散。我们通过 [dump_reference.py](../tools/dump_reference.py) 导出 HF `embedding`、`layer_00..23`、`final_norm`、`logits` 全 26 个二进制张量并逐层比对：① 补齐 Qwen2 特有的 **`q_proj / k_proj / v_proj` bias**（必须加在 RoPE 之前）；② 将 RoPE 改用 **`double` 精度预计算表 `[max_seq, head_dim/2]`** 消除 `powf` 累积误差；③ 验证 GQA 14 Query : 2 KV（`kv_mul = 7`）与 **NeoX half-split RoPE**（前半与后半配对旋转，而非相邻奇偶配对）。最终全 26 层最大 L2 相对误差压至 **`6.083e-6`**，Greedy 32 token **`32/32`** 命中。

### 14. 为什么自定义 `.minf v2` 而不直接解析 GGUF 或 Safetensors？
- **Q**：`.minf v2` 相比 `.minf v1` 做了什么演进？为什么自己设计二进制格式？
- **A**：`.minf v1` 靠隐式顺序读权重，一旦增删 QKV bias 或换量化粒度极易错位损坏。`.minf v2` 采用 **64B 固定头 + `N × 128B` 显式张量目录 + 64B 对齐负载 + 每张量 IEEE CRC32**：运行时支持按名称绑定与 `--inspect` 一键完整性校验（`293/293`），`mmap` 后可直接当作 64B 对齐的 `float*` / `int8_t*` 原地访问，同时内置 tokenizer 资产实现**单文件纯 C++ 交付**（不引入 JSON/Protobuf 运行时依赖）。

### 15. 如何确保性能测试“不自嗨”（冷缓存纪律与量化 PPL 门禁）？
- **Q**：做算子微基准和量化模型评测时容易踩什么虚假指标陷阱？你是怎么防呆的？
- **A**：常见两个陷阱：① **热缓存假象**：单个小矩阵（比如 6 MB）连续循环几百次全驻留在 CPU L3（24 MB）里，测出的“几十上百 GB/s”其实是 L3 带宽而非真实内存带宽；为此我们的 GEMV 微基准使用 **24 组 `2048×2048` 旋转权重池（FP32 384 MB / Q8_0 108 MB > 4× L3）**，端到端压测更直接在真实 530 MB~1.88 GB 权重上运行；② **合成权重 / 伪量化质量**：[audit.ps1](../scripts/audit.ps1) 自动扫描禁止基准使用合成权重，并用 [eval_ppl.py](../tools/eval_ppl.py) 卡死 `Q8_0` 与 `FP32` 真实文本 Teacher-Forced 困惑度相对误差 **`< 1%`（实测 `0.7893%`）**。

### 16. 单遍 Online Softmax + F16C `FP16` KV 为什么比两遍 Softmax 更省内存？怎么保证数值稳定？
- **Q**：你在 `v2.0` 移除了 `scores` 数组并把 KV Cache 改成 `FP16`，怎么防止在线 `exp()` 上溢或 `FP16` 精度崩塌？
- **A**：两遍 Softmax 必须先物化 `[B, n_heads, seq_len]` 的分数数组（长上下文/大 Batch 吃掉巨量 Arena 空间并二次遍历 KV）。单遍 **Online Softmax** 仅在栈上维护标量最大值 `m`、指数和 `l` 及输出向量 `acc[head_dim]`：每次遇到更大内积 `s > m` 时立即用 `alpha = expf(m - s) <= 1` 等比缩放历史 `acc *= alpha`、`l = l * alpha + 1.0f`，使全部指数参数严格 `<= 0`，**绝不产生 `exp()` 上溢或 `NaN`**。F16C 路径下仅在存储时用 `_mm256_cvtps_ph` 压成 16-bit，计算时立即 `_mm256_cvtph_ps` 解压回 FP32 寄存器做点积与累加，实测非对齐 `head_dim=38`、6 倍异常内积跳变误差 `< 1e-5`，`64 MB` 并发上限从 **`17` 直接翻倍到 `34` 条（`34.0x` vs 定长预分配）**。

### 17. Knuth Algorithm R 无墓碑开放寻址哈希表与自动前缀缓存（APC）边界
- **Q**：你的自动 Block-Hash 前缀缓存为什么不用 `std::unordered_map` + `std::list`？删除缓存块时怎么避免堆分配和墓碑退化？
- **A**：`std::unordered_map` 和 `std::list` 的节点插入/删除每次都会触发 `malloc/free`，直接破坏 **Batch 稳态 `0` 堆分配** 约束；普通开放寻址使用 Tombstone（墓碑）在高频 LRU 淘汰后会迅速污染探测链。我们采用**侵入式双向链表** + **扁平开放寻址表（Knuth Algorithm R 后移删除）**：删除槽位 `hole` 后沿探测链检查环形半开区间 `(hole, cur]`，把可前移的键原地搬回 `hole`（无墓碑、无分配），并在 Review 6 的 **5,000 轮随机搅动盲测**中全程零键丢失、严守 `used + free + evictable == total`。同时有个极易漏掉的边界：即使 prompt **100% 整块命中缓存**，`match_or_fork_prefix()` 也必须强制保留至少 **1 个末尾 token** 走前向计算，否则无法产出首步 `logits`。

### 18. Review 6 抓出的 Chunked Prefill Hold-and-Wait 死锁（Bug D1）真实复盘
- **Q**：跨步 Chunked Prefill 在紧缩 KV 池和常驻共享前缀同时开启时，遇到过什么并发死锁？
- **A**：Review 6 用最小用例（`4` 块池 + `2` 块常驻共享前缀 + `chunk=16` + 1 条 `48`-tok 非匹配请求）精准复现了 **100,000 步死循环**：① 超限预检只比 `3 <= total_blocks(4)` 而没扣除常驻前缀独占的 `2` 块，准入时又只看首 chunk 的 `1` 块（`1 <= 2` 放行），吃光可用块推进到 `32/48` 后因 `running_` 为空抢占循环不触发而永久卡死；② `prefilling_` 允许同时挂入多条半成品请求，可能互相持有块构成 **Coffman Hold-and-Wait 死锁**。根治措施：**超限预检精确扣除 `pinned_blocks`** 超限即刻 fast-reject，且 **`waiting_` 仅在 `prefilling_.empty()` 时准入**（严格至多 1 条在途分块 Prefill，辅以 `running_.empty() && prefilling_.size() > 1` 回退兜底），配合单测回归彻底消除死锁。

### 19. 手写 C++20 自旋线程池：启动竞态（`start_gen`）与 `w+128` 零流量 `AVX-VNNI` 踩坑实录
- **Q**：把 OpenMP 换成自旋线程池以及接入 `AVX-VNNI` 时，遇到过哪些最隐蔽的性能或并发 Bug？
- **A**：两个极具代表性的底层实战坑：
  1. **世代号启动竞态（Hang）**：初版工作线程启动后在 `worker_loop` 内读取 `seen_gen = generation_.load()`，如果主线程在 OS 真正调度起子线程前就已经发布了第 1 批任务，子线程就会把第 1 批任务直接跳过造成主线程永久自旋等待。修复是在持锁创建线程的 `spawn_workers_locked()` 中捕获 `start_gen` 按值传入 `worker_loop`，并用 `400 × _mm_pause()` 短自旋 + `seq_cst` CV 休眠（零 `std::function` 分配），`0.5B Q8_0 t=4` Decode 直接从 `52.69` 飙升至 **`68.91 tok/s`（`+30.8%`）**。
  2. **`x+128` vs `w+128` 的 L1 预取流翻车**：初版 `AVX-VNNI` 对激活做 `u_x = x + 128` 并预存 `int16_t w_group_sums`，虽然 `t=1` 快了，但 `t=4..12` Decode 反而比 AVX2 **慢了 12%**！定位发现 `w_group_sums` 增加了 **+6.25% DRAM 读流量** 并把 4 行展开的内存流数推高到 **12 条**，撑爆了 Raptor Lake 的 L1D 硬件预取器。改为对称恒等式 **寄存器内 `u_w = vw ^ 0x80`（1 周期 `vpxor`，0 额外权重字节）+ 减去 L1 常驻的 `x_group_sum[g] << 7`** 后，彻底消灭回归：Decode 与 AVX2 持平（±1%），Prefill 净赚 **`+4%~+13%`**！同时严格按函数 `__attribute__((target("avx2,fma,avxvnni")))` + `OSXSAVE/XGETBV/CPUID` 动态分发，杜绝云端 CI AMD EPYC 触发 `SIGILL`。

### 20. 离线 `Q4_0` W4A8 为什么 `max(max/7, -min/8)` 比 `llama.cpp` 的 `max/-8` 精度高一倍？
- **Q**：你在做 `Q4_0` 量化时对比过哪些 scale 方案？怎么在 AVX2 上无分支算 4-bit × 8-bit？
- **A**：`Q4_0`（`group_size=32`, `18 B/group = 7.11x`）采用分半 nibble 打包 `byte[j] = q[j] | (q[j+16] << 4)`，`q ∈ [0, 15]` 天然非负；读出时 `and(0x0F)` + `srli(4)` + `set_m128i(hi, lo)` 即可按自然顺序 `0..31` 还原为 `uint8`，利用恒等式 $\sum (q_w - 8) q_x = \sum q_w q_x - 8 \sum q_x$（最大相邻乘积和 `15×127×2 = 3,810 < 32,767` 绝不溢出）零 `sign_epi8` 直接送入 `maddubs`/`dpbusd`。在 `Qwen2.5-1.5B-Instruct` 259-token 双语 PPL 实测中，我们做了一组对照消融：标准 `llama.cpp` 有符号尺度 `d = max / -8.0` 导致 PPL 飙升 **`+19.18%`**，而无截断区间尺度 **`d = max(max/7, -min/8)`** 将误差压至 **`+8.88%`**（精度损失直接减半，且在 `1.5B` 体积仅 `953.78 MB` 下实现 **`34.07 tok/s` / `1.51x`** 提速与流畅中英代码多轮对话）；我们也如实记录了 `0.5B` 小模型对 4-bit 更敏感（`+21.38%`），推荐 `0.5B` 质量优先选 `Q8_0`、速度优先选 `Q4_0`（`89.85 tok/s`）。
