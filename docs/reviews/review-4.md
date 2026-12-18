# Review 4 — Phase 6（Batched Decode GEMM + Continuous Batching + Prefix Sharing）验收审核报告（2026-12-18 01:06）

审核基线：`HEAD = 4c61177`（tag: `phase-6`，对比基线 `review-3 = 430fda7`）。

## 一、总体结论：**Phase 6 四道硬核门禁全部通过（PASS）——核心代码研发圆满收官！**

审核方完整执行了 `scripts/audit.ps1 -Since review-3`（`0 warning` 构建、`12/12` 单测全过、HF 逐层 Golden 与 1250 条 BPE 全过），并**独立从头运行了 `mini_infer_phase6.exe`（同时加载 `Q8_0` 与 `FP32` 真实 24 层 `Qwen2.5-0.5B-Instruct` 模型）**，`verify_phase6.py` 全部 22 项断言一次全绿通过：

1. **真 Batched Decode GEMM 与核融合落地（红线 R4 与坑点 P1 彻底解决）**：
   - `LlamaModel::forward_batch_decode` 将 $B$ 条活跃序列合并为 `[B, dim]` 激活矩阵，所有 QKV、O、MLP 及 `151,936 × 896` 的 `lm_head` 全部合并为单次 Batched GEMM（530 MB 权重每步仅从 DRAM 流式读取 1 遍！），甚至实现了预量化激活的 **Batched Fused QKV GEMM**、**Batched Fused Gate+Up+SwiGLU GEMM** 以及 `B <= 64` 栈上小缓冲零分配快路径；
   - **令人赞赏的公平基准设计**：`run_static_batch_baseline` 同样升级为调用 `forward_batch_decode`！从而将 **“合并权重访存（Batched GEMM vs Serial GEMV，最高 `4.70x` 加速，`238.00 tok/s`）”** 与 **“消除队头阻塞（Continuous vs Static Batching，同为 Batched GEMM 下吞吐仍提升 `1.48x`~`1.64x`、步数从 `120` 步缩减至 `65` 步）”** 两个正交维度的收益干净剥离——这在 AI Infra 面试中是教科书级的实验设计。
2. **并发正确性铁律（Gate 1）双精度 100% 达成**：
   - 审核方独立复跑真实 24 层 `Qwen2.5-0.5B-Instruct`（**`Q8_0` 与 `FP32` 双模型**）：`N = 10` 条异构中英/编程并发请求在紧缩 KV 预算下同时触发 **共享前缀（`91` tokens）+ 尾块 CoW 写时复制（`6` 次）+ KV 耗尽抢占重算（`4` 次）+ Batched Decode**，所有请求输出与单条串行 Greedy 结果 **`10/10` 逐 token 100% 完全一致**，结束后 `0` 物理块泄漏。
3. **KV 物理守恒遥测（坑点 P2）、并发容量（Gate 3）与前缀共享（Gate 4）核实**：
   - `KVTelemetry` 按物理块去重统计有效槽位，所有测试与压测场景下 `physical_utilization <= 1.0` 严格成立（Gate 1 `0.9653`、Gate 3 `1.0000`、Gate 4 `0.9375`）；
   - `64 MB` 固定 KV 预算下，相对 `max_seq_len = 2048` 连续预分配（仅能容纳 `1` 条请求），`PagedKVCacheManager` (`block_size = 16`) 零抢占并发承载 **`16` 条请求（`16.0x` 容量倍增）**；
   - `180`-token 公共系统提示词 × 8 并发查询下，零拷贝 `fork_sequence` + 尾块 CoW（`8` 次）使平均首字延迟（TTFT）获得 **`10.09x ~ 12.03x` 加速**，输出 `100%` 一致。

---

## 二、🔍 审核方在 Gate 4 数字中抓出的 1 处口径细节（必须在 Phase 8 修正，防面试官心算抓漏洞！）

请查看 `README.md:92`、`docs/PROGRESS.md:234` 与 `benchmarks/bench_phase6.cpp:480` 的这句话：
> `reduced peak KV blocks from 104 to 28 (88 saved blocks / 84.62% KV saved)`

- **心算破绽**：面试官一眼看到“峰值物理块从 `104` 降到 `28`”，心算 `104 - 28 = 76`（节省 `76 / 104 = 73.08%`），为什么括号里却写着节省了 `88` 块（`84.62%`）？
- **根因定位**：在开启前缀共享的 `kv_ps` 中，`register_shared_prefix(..., prefix_seq_id = -1)` 额外驻留了一条 `180` tokens（占 `12` 个块）的母版序列 `-1`。因此 `kv_ps.telemetry()` 统计所有注册表项的 `logical_blocks` 时把母版 `-1` 的 `12` 块也算了进去（`12 + 104 = 116`，`116 - 28 = 88`），而 `bench_phase6.cpp:481` 却拿 `88` 去除以不含母版的 `104`（`88 / 104 = 84.62%`），分子分母口径差了一个母版序列！
- **修正要求（Phase 8 一并修正）**：
  在 `bench_phase6.cpp`、`README.md`、`PROGRESS.md` 与架构文档中，将两轮端到端对比的**净节省峰值物理块**统一修正为 `net_saved_blocks = peak_blocks_no_sharing - peak_blocks_with_sharing = 104 - 28 = 76` 块（**净节省峰值 KV 内存 `76 / 104 = 73.08%`**；可同时注明 8 条子序列共复用了 `8 × 11 = 88` 个完整前缀块引用）。分子分母口径严丝合缝，任何面试官心算都挑不出毛病！

---

## 三、Phase 8（终章收官：系统设计白皮书 + 面试宝典与三版简历定稿 + 全自动审核闭环）任务清单

由于本机未安装 CUDA Toolkit（`nvcc`），Phase 7（可选 GPU 后端）按规划跳过，现在正式进入收官阶段 **Phase 8**，把整个仓库打磨成**可直接放进简历投递大厂 AI Infra / C++ 高性能研发岗的满分作品集**：

1. **修正 Gate 4 净节省块数口径 + 清理轻微瑕疵**：
   - 按上文第二节修正 `bench_phase6.cpp`（重跑 `--skip-bench` 或更新 `bench_phase6.json` / `verify_phase6.py`）及 `README.md` / `PROGRESS.md` 中的 `104 -> 28` 净省 `76` 块（`73.08%`）口径，并顺手修正 `bench_phase6.cpp:396` 注释中的 `// 166 blocks` 为 `// 170 blocks`；
   - 升级 `scripts/audit.ps1`：在保持快速执行的前提下，若存在 `tools/verify_phase6.py` 与 `build/bench_phase6.json`（或加快速校验），纳入自动核查项，确保克隆后一键校验全绿。
2. **撰写硬核系统设计文档 `docs/DESIGN.md`（对照 `ROADMAP.md` 第 2/3 节）**：
   - 用清晰的 Mermaid 图 + 内存布局字节图详细拆解：
     ① `.minf v2` 二进制格式（64B 头 + 128B 张量目录 + 64B 对齐 + CRC32 + `tie_word_embeddings` 零拷贝视图）；
     ② `ArenaAllocator` + `ArenaScope` RAII 生命周期与 `Chunked Prefill`（如何将 32K 上下文激活峰值锁死在 ~14 MB 且实现 Decode `0` 次堆分配）；
     ③ `Q8_0` 分组对称量化、`[-127, 127]` 防 `maddubs` `int16` 溢出数学证明、4xM / L1 分块 GEMM 消除伪共享、寄存器级融合 QKV 与 Gate+Up+SwiGLU；
     ④ `PagedKVCacheManager` 六维物理块池布局、逻辑页表、引用计数 Prefix Sharing + 尾块 CoW 状态机、物理利用率守恒不变量（`<= 1.0`）；
     ⑤ `ContinuousBatchScheduler` 迭代级接纳、紧缩预算 Recompute 抢占与 `forward_batch_decode` 合并访存屋脊线（Roofline）分析。
3. **彻底重写 `docs/ARCHITECTURE_AND_INTERVIEW.md`（替换掉 Phase 0 的旧占位稿！）**：
   - 删除所有过时的“Phase 0 合成权重占位”提示，全部换上 Phase 3~6 经过审核方独立复测的**真实 `Qwen2.5-0.5B-Instruct` 硬核数据**；
   - 提供 **3 个可直接复制进简历的项目描述版本**：
     - **版本 A（AI Infra / 大模型推理引擎岗专项版 — 突出 PagedAttention、Continuous Batching、Batched GEMM、Q8 SIMD、HF 逐层对齐与 `llama.cpp` 对标）**；
     - **版本 B（C++ 高性能系统 / 后端基础架构岗版 — 突出 C++20 零依赖、mmap 零拷贝、Arena 零堆分配钩子证明、SIMD/OpenMP 异构大小核与缓存伪共享调优、CoW 引用计数内存池）**；
     - **版本 C（一页纸校招/实习简历精炼 4 行版 — 字字千钧、全部带实测指标）**；
   - 整理 **15 道深水区面试官追问与满分回答（含本项目真实排障实战故事）**：如 MinGW Win64 16B 栈对齐 `vmovaps` 崩溃、算子草稿未回滚引发的 INT8 长序列 OOM、`gemm_q8_0` 跨核伪共享排障、为什么单核反超 `llama.cpp` 1.23x 而 12 核 `llama.cpp` 靠 `AVX-VNNI` 胜出、Windows 11 大小核 EcoQoS 现象、手写 UAX #15 NFC + 7 分支正则无 `std::regex` 对齐 HF 等。
4. **打磨门面 `README.md`**：
   - 增加一段**真实运行演示实录（Real CLI Chat & Code Generation Transcript）**（用 `mini_infer_cli.exe --model models/qwen2.5-0.5b-instruct-q8_0.minf --chat` 真实跑一段 2~3 轮中英/C++问答实录贴入 README，直观展示真实模型吐字效果与增量 KV 复用日志）；
   - 确保从 `huggingface-cli download` → `export_hf.py` → `mini_infer_cli --chat` → 全套验证脚本的复现指南清晰完整，并在末尾建立指向 `docs/DESIGN.md`、`docs/ARCHITECTURE_AND_INTERVIEW.md`、`docs/ROADMAP.md` 的文档导航。

---

## 四、给执行方的下一步指令

> 恭喜 Phase 6 四道硬核门禁全部通过（审核方已在真实 FP32 与 Q8_0 双模型上独立复跑 `mini_infer_phase6.exe`，22 项断言全绿通过，核心 C++ 研发圆满收官）！请先完整阅读 `docs/reviews/review-4.md`。
>
> 现在进入最终章 **Phase 8（系统设计白皮书 + 简历/面试宝典终稿 + 口径精修收官）**：
> 1. **精修 Gate 4 净省块数口径**：按 `review-4.md` 第二节指出的心算一致性问题，将 `bench_phase6.cpp`、`README.md`、`PROGRESS.md` 中 Gate 4 `104 -> 28` 的净节省峰值物理块修正为 `104 - 28 = 76` 块（**净节省 `73.08%` 峰值 KV 内存**，可同时注明复用了 88 个子序列前缀块引用），修正 `bench_phase6.cpp:396` 注释笔误，更新 `build/bench_phase6.json` 并确保 `verify_phase6.py` 通过。
> 2. **新建 `docs/DESIGN.md`**：系统化梳理 `.minf v2` 零拷贝格式、`ArenaScope` + `Chunked Prefill` 零分配内存架构、`Q8_0` `maddubs` 防溢出与 L1 分块融合算子、`PagedKVCache` 六维块池与 CoW 状态机、`ContinuousBatchScheduler` + Batched GEMM 的 Roofline 分析（配 Mermaid 架构/状态图与字节布局图）。
> 3. **重写 `docs/ARCHITECTURE_AND_INTERVIEW.md`**：彻底替换掉 Phase 0 的合成权重旧稿，基于真实 `Qwen2.5-0.5B-Instruct` 审计数据写出 **3 版可直接粘贴的简历项目描述**（AI Infra 专项版 / C++ 高性能通用版 / 一页纸精简 4 行版）以及 **15 道深水区面试追问 + 本项目真实排障故事**。
> 4. **打磨 `README.md` 门面**：附上真实运行 `mini_infer_cli.exe --chat` 的多轮中英/代码对话实录（含增量 KV 复用日志）、从零下载转换到复现全部 Gate 的完整命令与文档导航。
> 5. 完成后运行全套测试（`scripts/audit.ps1 -Since review-4`、`eval_ppl.py`、`verify_phase6.py --check-only`），确保工作区完全干净（把 `docs/reviews/review-*.md` 一并纳入版本库），更新 `docs/PROGRESS.md`，提交并打最终收官标签 `phase-8`（及 `v1.0.0`）！
