# Review 0 — 现有代码基线审核（2026-12-17）

审核对象：`mini-infer` 工作区（**尚无任何 commit**），约 1700 行 C++。

## 总体判断

计算核与 KV 管理的底子**质量不错**，但项目现在离"真实模型吐字"还差三块：**无法编译**、**权重格式缺 Qwen 必需的 bias**、**tokenizer 不是 BPE**。另外 config 默认值是玩具规模（dim=128、vocab=512），需要警惕执行方在合成权重上"演示成功"——这类结果不能写进简历。

当前所处阶段：Phase 1 做了大半，Phase 0 未通过。

## ✅ 已做好的部分（已核对）

| 模块 | 结论 |
|---|---|
| `memory` | 64B 对齐分配 + Arena（bump allocator，含峰值统计），move 语义正确 |
| `mmap_file` | Win32 / POSIX 双实现，错误路径会释放句柄 |
| `avx2_kernels` | gemv 4 路累加器展开、gemm 4×1 寄存器分块，OpenMP 按阈值开启，写法合理 |
| `quant_kernels` | Q8_0（group=32，对称）；`sign_epi8 + maddubs + madd` 整数点积技巧**正确**，127×127×2 不会溢出 int16；4×int32→32×int8 打包后的 `permutevar8x32(0,4,1,5,2,6,3,7)` 重排**正确** |
| `paged_kv_cache` | 布局 `[block][layer][K/V][slot][kv_dim]`；空闲链表、引用计数、fork + 写时复制逻辑正确；paged attention 正确处理 GQA（`kv_h = h / kv_mul`） |
| `rope` | rotate_half 风格，与 HF Qwen2/Llama 一致 |

## ❌ 阻塞问题（必须修）

1. **无法构建**：CMakeLists 引用了 5 个不存在的文件：`src/model/llama_model.cpp`、`src/engine/scheduler.cpp`、`src/cli/main.cpp`、`tests/test_all.cpp`、`benchmarks/bench_engine.cpp`。CMake 在 configure 阶段就会失败。
2. **从未 commit**：没有任何历史，无法 diff 审核。→ 立即做首次提交。
3. **`.minf` 缺少 q/k/v bias**：Qwen2.5 的 `q_proj/k_proj/v_proj` 有 bias，不加载 bias 输出就是乱码。另外格式依赖隐式张量顺序，建议改为带张量目录的 v2（见 ROADMAP Phase 2）。
4. **Tokenizer 是"贪心最长匹配"，不是 BPE**：最长匹配上限 16 字节，并且对未知字节取模 `% vocab_size`。对真实的 Qwen 词表（151936 个 token + 151387 条 merges）会产生和 HF 不同的 token 序列，模型输入就错了。必须实现 byte-level BPE（ROADMAP Phase 4）。
5. **MinGW + AVX2 栈对齐风险**：GCC 在 Win64 上不保证 32 字节栈对齐，`__m256` 溢出到栈时可能用 `vmovaps` 导致随机段错误（GCC bug 54412）。在非 MSVC 分支加上 `-Wa,-muse-unaligned-vector-move`。

## ⚠️ 需要改进（不阻塞，但影响简历上的说法）

6. **"零动态分配"目前不成立**：
   - 每个核都有 `std::vector` 兜底分配（`scratch == nullptr` 时）；
   - `Sampler::sample` 每个 token 分配 `vocab_size` 个 pair（Qwen 约 1.2MB），`top_k<=0` 时还会全量 `std::sort`；
   - `paged_attention_decode` 也有兜底 vector。
   → 引擎内必须始终传入 Arena；用重载 `operator new` 计数的测试来证明。
7. **RoPE** 每次调用都重新计算 `pow/cos/sin`（每 token 每层 32 次 pow）→ 改为预计算表。
8. **舍入不一致**：标量量化用 `lround`（四舍五入远离 0），AVX2 用 `cvtps_epi32`（四舍六入五成双）→ 测试比较量化值时允许 ±1。
9. `swiglu_avx2` 实际上是标量实现——名字有误导性，要么向量化（多项式 exp），要么别在简历里说它是 SIMD。
10. `softmax_avx2` 的 exp 部分是标量（std::exp），attention 长序列时会成为热点。
11. `telemetry().memory_utilization` 对 fork 共享的块重复计数，可能大于 1.0。
12. `paged_attention_decode` 在 `len<=0` 时 memset 的长度是 `cfg_.dim`，应为 `n_heads*head_dim`（Qwen 恰好相等，换模型会出错）。
13. 目前只有逐 token 的 decode attention，prefill 只能一个一个 token 喂——v1 可以接受，但"批量 prefill（GEMM + causal attention）"是后续性能的重要一环。
14. 13500HX 是大小核（6P+8E），`schedule(static)` 会被 E 核拖慢 → Phase 5 做线程数与调度方式扫描。

---

## Review 0b — 补充审核（23:10，执行方新增 model / scheduler / bench / README / 面试文档之后）

构建已通过，5/5 单测通过（阻塞项 1 已解决）。但新代码暴露出**更严重的问题：README 和面试文档里的数字全部来自合成随机权重，而且有几条说法与代码不符。** 这些内容现在写进简历，面试时会被一个追问打穿。

### 🔴 红线问题

| # | 文档里的说法 | 代码里的事实 | 面试官的追问 |
|---|---|---|---|
| R1 | "Real Qwen2.5-0.5B / Llama-1B" | 所有 benchmark 都是 `LlamaModel::create_synthetic(...)` 生成的随机权重（bench_engine.cpp:170, 218）；**从来没有加载过真实模型** | "模型回答一句'你好'给我看看？" |
| R2 | "HuggingFace Safetensors 一键导出" | `export_hf.py` **丢掉了 q/k/v bias**，C++ 侧也没有任何 bias 字段 → Qwen2.5 真实权重跑出来是乱码 | 同上 |
| R3 | "Python Golden 端到端对齐" | golden 由 `gen_synthetic_model.py` 生成——同一个作者写的第二份实现，只能证明**自洽**，不能证明**正确**（两边都没有 bias、都用同一套 RoPE 理解，错也是一起错） | "你和 HF transformers 对过吗？" |
| R4 | "Continuous Batching 吞吐 3.09x" | 调度器 decode 时对每个请求**逐条调用 `forward_token`**（scheduler.cpp:68），并没有把 batch 合并成 GEMM。CPU 上没有 batched GEMM，continuous batching 不可能带来真实的吞吐提升；3.09x 来自 static 基线的空转/等待，属于对比口径问题 | "batch 里 8 条序列在一个 step 里是怎么一起算的？" |
| R5 | "INT8 54.33 GB/s，32.81x" | `5632x2048` 的 Q8 矩阵约 13MB，**能装进 13500HX 的 24MB L3**；重复跑同一矩阵测的是缓存带宽而不是内存带宽。32.81x 的对照组是单线程标量 naive，口径虚高 | "这个带宽是冷缓存测的吗？" |
| R6 | "decode 0 次堆分配" | 没有任何测试证明；scheduler 每步还会构造 `std::vector`（scheduler.cpp:30, 93），tokenizer 仍然是贪心最长匹配 | "怎么证明是 0？" |

### 处理意见

1. **暂停**往 README / 面试文档里加数字。在 Phase 3 Gate 通过之前，把现有 benchmark 表标注为"合成权重、仅供内核对比"，删除 "Real Qwen2.5-0.5B" 字样。
2. 立刻转向 **Phase 2 → Phase 3**：
   - `export_hf.py` 导出 q/k/v bias；`.minf` 升级 v2（张量目录）；
   - 下载 `Qwen/Qwen2.5-0.5B-Instruct`，新增 `tools/dump_reference.py`（HF 逐层 hidden + logits）和 `tools/compare_golden.py`（审核脚本会自动运行它）；
   - Gate：逐层相对误差 < 1e-3，greedy 32 token 与 HF 完全一致。
3. 然后 Phase 4 真 BPE tokenizer（审核脚本会自动运行 `tools/tokenizer_cases.py --check`）。
4. Phase 6 时把 decode 改成真正的 batched forward：B 个序列的 QKV/O/MLP 合并成一次 GEMM，attention 按各自页表计算。只有这样"continuous batching 提升吞吐"才站得住。
5. 微基准改为冷缓存：轮流使用总大小 > 64MB 的多份权重矩阵，或者直接用真实模型整层权重；加速比以"AVX2 FP32 多线程"为基线。

---

## 给执行方的下一步指令

> 读 `docs/ROADMAP.md`。先完成 Phase 0：补齐 CMake 引用的 5 个文件（可以是 stub）、加 MinGW 对齐编译选项、首次 commit 并打 tag `phase-0`；然后修 Phase 1 的单测（含非整数倍维度）、RoPE 预计算表。完成后更新 `docs/PROGRESS.md`，并运行 `scripts/audit.ps1` 把输出贴进去。在 Phase 3（与 HF 逐层对齐）通过之前，不要开始做 scheduler/batching 和 CUDA。
