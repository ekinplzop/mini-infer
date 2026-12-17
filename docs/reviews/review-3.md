# Review 3 — Phase 5（单序列性能 + 零堆分配铁证 + 冷缓存压测 & `llama.cpp` 对标）验收审核报告（2026-12-18 00:22）

审核基线：`HEAD = 430fda7`（tag: `phase-5`，对比基线 `review-2 = bcfb1b3`）。

## 一、总体结论：**Phase 5 全部硬核门禁通过（PASS）**

审核方对所有单测符号表、离线 `Q8_0` 权重文件、困惑度（PPL）脚本以及官方 `llama.cpp` 同机基准进行了**逐项独立复跑核验**，数据真实、工程手段扎实，完全具备写进简历接受高强度面试追问的硬度：

1. **Decode 循环“零堆分配”铁证核验通过**：
   - `nm` 符号表核实 `mini_infer_tests.exe` 的全局 `_Znwy`（`operator new(std::size_t)`）确系本工程自定义钩子（`T` 段实绑定，未被 `libstdc++` 旁路）；
   - `Sampler` 采用预分配最小堆直接在原始 logits 上筛选 Top-K 后再仅做 $K$ 次 `std::exp`（省去每步 1.2 MB `std::vector` 分配与 15 万次 `exp`），`PagedKVCacheManager` 预留 `block_ids` 容量消除跨块扩容；
   - `test_zero_heap_alloc_decode` 在连续 64 步 decode（跨 4+ 个物理块，覆盖 FP32/INT8 × Greedy/Top-K-Top-P 共 4 组配置）下实测 **堆分配次数严格等于 `0`**（`10/10` 单测全过）。
2. **算子融合、伪共享消除与离线 `Q8_0` `.minf v2` 落地**：
   - `gemm_q8_0_avx2` 升级为 4 行 `M` 寄存器分块 + 64 列 `N` 缓存行对齐条带，消除了 Review 2 指出的跨核伪共享与激活重扫；
   - `gemv_q8_0_qkv_avx2`（单次量化 `xb` + 单并行域 `nowait`）与 `gemv_q8_0_gate_up_swiglu_avx2`（寄存器内直接融合 Gate/Up 点积与 SwiGLU，省去中间 `4864` 维激活落存）设计非常漂亮；
   - `models/qwen2.5-0.5b-instruct-q8_0.minf`（`534.19 MB`，`3.55x` 压缩）独立执行 `--inspect`：**`293/293` 张量 64B 对齐与 CRC32 100% 通过**，支持 zero-copy `mmap` 直读。
3. **量化质量（PPL）与同机 `llama.cpp` 独立复测核实**：
   - **PPL 独立复跑**：259 tokens 真实中英双语段落上，FP32 `ppl = 81.633248` vs Q8_0 `ppl = 80.988876`，相对差 **`0.7893% < 1%`**，完全复现。
   - **`llama.cpp` 独立复跑**：审核方直接调用 `third_party/llama_cpp/llama-bench.exe -m models/qwen2.5-0.5b-instruct-q8_0.gguf -ngl 0 -p 128 -n 64` 实测 `t=4` Decode `72.88 tok/s`、`t=12` Decode `93.19 tok/s`，与 `PROGRESS.md` 记录（`71.97` / `92.65 tok/s`）吻合（误差 `< 1.3%`）。`mini-infer` 纯手写可移植 AVX2 达到 `llama.cpp`（Alderlake `AVX-VNNI` 专用核 + 自旋线程池）同线程 `t=4` 的 **`75%+`**、峰值吞吐的 **`~59%`**、单线程的 **`1.23x`**、20 线程 Prefill 的 **`86.8%`**——诚实可信且含金量极高！
   - 💡 *审核方补充洞察（可写入面试总结）*：① Windows 11 在无前台窗口的后台进程会触发 Intel Thread Director **EcoQoS 能效核调度**（实测后台 EcoQoS 下单核与多线程频率约降为前台满血涡轮的 50%~55%，最优线程数落在 `6` 核即 6 个物理 P 核）；② GGUF 的 `qwen2.5-0.5b` 未共享 `output.weight`（体积 `638.7 MiB / 630M params`），而 `.minf v2` 忠实实现了 `tie_word_embeddings=1`（体积仅 `530.2 MiB`），这也是单线程下 `mini-infer` 反超 `llama.cpp` 的重要架构原因之一。

---

## 二、Phase 6（PagedAttention + Batched Decode GEMM + Continuous Batching）高标准攻坚规范

Phase 6 是整个推理引擎**系统架构含金量最高**的一环。在 Review 0b（红线 R4）中我们指出：当前 `ContinuousBatchScheduler::step()` 在 decode 阶段仍是 `for (i = 0..B-1) model.forward_token(...)` 逐条串行调 GEMV（每步把 530MB 权重从内存重读 $B$ 遍，吞吐不随 batch 增长）。

Phase 6 必须把它升级为**真正的 Batched Decode GEMM**，并提前规避审核方在代码走查中发现的 **2 个潜在坑点**：

### ⚠️ 提前预警的 2 个代码坑点（务必一并解决）
1. **坑点 P1 — `gemm_fp32_avx2` 在小 Batch（$M = 2, 4, 8$）下线程度严重不足**：
   - 查看 `src/ops/avx2_kernels.cpp:173`：当前 `gemm_fp32_avx2` 外层仅对 `m_blocks = (M + 3) / 4` 并行！当 Batched Decode 的 `M = B = 4` 时，`m_blocks = 1`，**只会用到 1 个线程**！
   - 同样检查 `gemm_q8_0_avx2`：当前 `kTileN = 64`，对 `wk/wv`（`N = 128`）在 `M = 4` 时 `total_tiles = 1 * 2 = 2` 偏少。当 `M <= 16` 时可将 `N` 分块粒度自适应调小（如 `kTileN = 16` 或 `32`），并把 `gemm_fp32_avx2` 也改为 `(mb, nb)` 二维分块并行，确保 $B = 2, 4, 8, 16$ 时所有线程满载且无伪共享！
2. **坑点 P2 — `PagedKVCacheManager::telemetry()` 在 Prefix Sharing 下物理利用率超过 100%**：
   - 查看 `src/kv_cache/paged_kv_cache.cpp:280`：当前直接累加所有序列的 `seq_len` 作为 `active_bytes` 除以 `allocated_bytes`。当 `fork_sequence` 共享前缀块时，`memory_utilization` 会算成 `> 1.0`（如 10 条序列共享则高达 `1000%`，违背物理内存守恒，面试官一眼会抓！）。
   - **修复要求**：在 `KVTelemetry` 中严格区分：
     - `physical_used_slots` / `physical_active_bytes`（统计每个已分配物理块内实际写入的有效 slot 数，满足 `physical_utilization = physical_active_bytes / allocated_bytes <= 1.0`，真实反映内部碎片率）；
     - `logical_token_bytes`（所有活跃序列逻辑 token 总字节数）与 `prefix_sharing_saved_bytes` / `saved_blocks`（反映 CoW 前缀共享省下的物理块与等效压缩比）。

### 🎯 Phase 6 核心实现与 4 道验收门（Gate 1 ~ Gate 4）

1. **真正合并权重访存的 `LlamaModel::forward_batch_decode`**：
   - 接口支持传入 $B$ 条活跃序列 `(seq_ids[B], tokens[B], positions[B])`，一次调用同时输出 `logits_out[B * vocab_size]`；
   - 每层内部：$B$ 条序列拼成 `[B, dim]` 激活矩阵，**所有线性层（`Wq/Wk/Wv`、`Wo`、`W_gate/W_up/W_down` 以及最终 1.36 亿参数的 `lm_head`）全部走一次 Batched GEMM**（每步仅从 DRAM 读取 **1 遍** 530MB 模型权重！）；RoPE 按各自 `positions[b]` 施加，KV 写入各自新分配槽位，PagedAttention 按每条序列各自的 `SequenceKVTable` 独立寻址（可跨序列/头 OpenMP 并行）；
   - `ContinuousBatchScheduler::step()` 的 Decode 阶段在完成 KV 块预算检查与必要抢占后，将所有存活 running 序列打包调用一次 `forward_batch_decode`！（且在稳态无抢占/无队列 vector 重分配时保持热路径基于 Arena 零/极低分配）。
2. **调度器接入 Prefix Sharing（系统提示词前缀缓存 / `fork_sequence`）**：
   - 支持共享前缀（例如注册/预填充一次公共 System Prompt 模板序列，后续并发请求通过 `fork_sequence` O(1) 共享完整前缀物理块，仅对各自的 user prompt 做增量 `forward_prefill(..., start_pos=prefix_len, ...)`，并在尾块未满时自动触发 CoW 写时复制隔离！）。
3. **Phase 6 四项硬门禁（均须在真实 24 层 `Qwen2.5-0.5B-Instruct` 上验证并输出 `build/bench_phase6.json`）**：
   - **Gate 1（并发正确性铁律）**：在 `tests/test_all.cpp` 及真实 `Qwen2.5-0.5B-Instruct` 上，运行 $N \ge 8$ 条长短不一的真实提示词并发请求（覆盖：① 普通并发 Batched Decode；② 共享 System Prompt 前缀 CoW 分叉并发；③ 紧缩 KV 块预算触发抢占恢复），Greedy（`temp=0`）生成的 token 序列必须与每条请求**单独串行运行的结果 100% 逐 token 完全一致**（FP32 与 Q8_0 均须验证）！
   - **Gate 2（Batch 吞吐扩展曲线）**：在真实 `Qwen2.5-0.5B-Instruct Q8_0` 上实测 `B = 1, 2, 4, 8, 16` 的 Batched Decode 总吞吐（`tok/s`），对比逐条串行 GEMV 循环基线，展示合并访存带来的显著吞吐倍增曲线，同时对比混合长短请求下 Continuous Batching vs Static Batching 的总吞吐与平均 TTFT。
   - **Gate 3（固定内存预算下的并发容量倍增）**：给定固定 KV 内存池预算（例如 `64 MB` 或 `128 MB`），对比“按 `max_seq_len`（如 `2048` 或模型原生 `32768`）连续预分配”与“PagedKVCache (`block_size=16`) 按需分配”可同时承载的最大并发序列数（**X 倍并发提升**）与真实物理块利用率（`<= 100%`）。
   - **Gate 4（Prefix Sharing + CoW 实测收益）**：在多条共享同一 System Prompt（如 `128~256` tokens）的真实并发请求上，实测 `fork_sequence` 节省的物理 KV 块数、内存节省比例以及首字延迟（TTFT）加速比。

---

## 三、给执行方的下一步指令

> Phase 5 验收全绿通过（审核方独立核验了 `_Znwy` 符号表零堆分配钩子、复跑了 `eval_ppl.py` `0.7893% < 1%`、并直接运行 `llama-bench.exe` 核实了同机对标数据的真实性）！请先完整阅读 `docs/reviews/review-3.md`。
>
> 现在进入系统设计含金量最高的 **Phase 6（PagedAttention + Batched Decode GEMM + Continuous Batching + Prefix Sharing）**：
> 1. **先修 `review-3.md` 预警的 2 个坑点**：
>    - **P1**：将 `gemm_fp32_avx2` 升级为 `(mb, nb)` 二维分块并行，并在小 `M`（`M <= 16`）时调细 `gemm_q8_0_avx2` / `gemm_fp32_avx2` 的 `N` 分块粒度，确保 `B = 2, 4, 8, 16` 时多线程满载且无伪共享；
>    - **P2**：修正 `PagedKVCacheManager::telemetry()`，严格区分物理块有效填充率（`physical_utilization <= 1.0`）与逻辑共享字节数 / 节省块数，杜绝 CoW 共享下物理利用率 `> 100%` 的统计漏洞。
> 2. **实现真正的 `LlamaModel::forward_batch_decode` 并接入 `ContinuousBatchScheduler`**：
>    - 将 $B$ 条 running 序列合并为 `[B, dim]` 激活矩阵，所有 QKV / O / Gate / Up / Down 及 `151936 x 896` 的 `lm_head` 全部走一次 Batched GEMM（每步只读一遍 530MB 权重！），PagedAttention 按各自页表跨序列/头并行解码；
>    - 在调度器中支持共享 System Prompt 前缀（`fork_sequence` + 增量 user prompt prefill + 尾块 CoW 隔离）。
> 3. **打穿 Phase 6 四道门禁（真实 24 层 `Qwen2.5-0.5B-Instruct` 实测并输出 `build/bench_phase6.json`）**：
>    - **Gate 1**：$N \ge 8$ 条并发请求（含普通并发、共享前缀 CoW 分叉、紧缩 KV 抢占重算）Greedy 输出与单条串行运行 **100% 逐 token 一致**（写进单测 + 真实模型校验脚本）；
>    - **Gate 2**：实测 `B = 1, 2, 4, 8, 16` 的 Batched Decode 总吞吐 `tok/s` 扩展曲线（对比逐条串行 GEMV），以及混合长短负载下 Continuous vs Static Batching 的吞吐与 TTFT 对比；
>    - **Gate 3**：固定 KV 内存预算下 Paged vs 连续预分配（`max_seq_len`）的最大并发数提升倍数与真实物理块利用率；
>    - **Gate 4**：共享 System Prompt 前缀（CoW）节省的物理块数与 TTFT 提升。
> 4. 完成后运行 `powershell -ExecutionPolicy Bypass -File scripts/audit.ps1 -Since review-3`，将全部实测数据写入 `docs/PROGRESS.md` 与 `README.md`，提交并打 tag `phase-6`。（注：本机未安装 CUDA Toolkit `nvcc`，Phase 6 完成后我们将直接进入最终章 Phase 8 架构文档、简历终稿定稿与面试问答打磨！）
