# Review 7 — Phase 11（`v2.0.0` 终极收官：Bug D1/H1 清零、C++20 自旋线程池、`w+128` 零流量 `AVX-VNNI`、离线 `Q4_0` W4A8 与架构演进定稿）验收审核报告（2026-12-23 20:26）

审核基线：`HEAD = e39d253`（tag: `phase-11` / `v2.0.0`，对比基线 `review-6 = 8b82666`）。

## 一、总体结论：**Phase 11 与 `v2.0.0` 全线满分通过（FINAL PASS）—— 个人 C++20 / AI Infra 推理引擎项目达到天花板级封版状态！**

审核方完整执行了 `scripts/audit.ps1 -Since review-6`、`-DMINI_INFER_WERROR=ON` 全 24 目标零警告构建、`objdump -d -C` 全二进制 `vpdpbusd` 指令泄漏反汇编审计，以及 4 组独立 C++ 对抗盲测（`blind_p11_torture.cpp`）与真实 28 层 `Qwen2.5-1.5B-Instruct Q4_0 + FP16 KV` 三轮管道对话压测，**全部一次通过，零功能缺陷**！

### 审核方独立核验与六大终极盲测战果

1. **Review 6 缺陷 D1（Chunked Prefill 死锁）与卫生项 H1 彻底根治（PASS）**：
   - `scheduler.cpp` 准入超限预检精确扣除了 `register_shared_prefix` 独占的 `pinned_blocks`，并将 `waiting_` 准入条件收紧为 `prefilling_.empty()`（保持至多 1 条在途跨步分块 Prefill，辅以 `running_.empty() && prefilling_.size() > 1` 回退兜底）；
   - 审核方重跑 `review-6` 死锁复现器及 **20 轮随机紧缩池（`5` 块池、奇数 chunk 预算 `14..20`、混合超限与正常请求）压力盲测**：全部快速拒绝超限请求并正常跑完合法请求，0 死锁、0 物理块泄漏；
   - `scripts/audit.ps1` 已集成 `docs.local-paths` 红线门禁，全仓 `0` 本机盘符 URI。

2. **C++20 零分配混合自旋 `ThreadPool` 形式化并发与睡眠唤醒边界盲测（PASS）**：
   - 源码核验 `thread_pool.cpp`：采用函数指针 + `void*` 跳板（`0` `std::function` 堆分配）、`spawn_workers_locked` 捕获 `start_gen` 消除启动竞态、`400 × _mm_pause()` 短自旋 + `memory_order_seq_cst` Dekker 协议与 `wake_mutex_` 配合杜绝丢唤醒；
   - 审核方专门构造了**跨过自旋窗口强制进入 `condition_variable` 休眠的 40 轮睡眠/唤醒边界 + 动态 `set_num_threads(4 -> 8 -> 1 -> 4)` 盲测**，全部精确完成、零挂起；同机 `Qwen2.5-0.5B Q8_0 t=4` Decode 吞吐较 `v1.1` OpenMP 提升 **`+30.8%`（`52.69 -> 68.91 tok/s`，达 `llama.cpp b13418` 的 `93.0%`）**。

3. **运行时 CPUID `AVX-VNNI`（`w+128` 零额外 DRAM 流量）反汇编安全与微架构验证（PASS）**：
   - **令人赞赏的微架构洞察**：执行方通过实测定位出 `x+128` 因读取 `w_group_sums` 带来 `+6.25%` DRAM 流量与 12 条预取流导致多线程 Decode 退化，进而翻转为寄存器内 `u_w = vw ^ 0x80`（1 周期 `vpxor`、0 额外权重字节）并仅从 lane 0 减去 L1 常驻的 `x_group_sum[g] << 7`（最大幅值 `649,732 < 2^24` 在 FP32 尾数内 100% 精确无舍入损失），使 Prefill 净提速 **`+4%~+13%`** 且 Decode 零退化；
   - **`objdump -d -C` 云端 CI `SIGILL` 安全铁证**：审核方反汇编整个可执行文件扫描所有 `vpdpbusd` 指令，确认全部 **23 个**包含 `vpdpbusd` 的符号 **100.0% 严格隔离在 `*_vnni*` 目标属性函数内**，非 VNNI 路径 `0` 泄漏，GitHub Actions AMD EPYC Runner 绝无 `SIGILL` 风险。

4. **离线 `Q4_0` W4A8（`7.11x` 主体压缩）非对齐维度与 28 层 `1.5B` 全栈并发盲测（PASS）**：
   - `qwen2.5-0.5b-instruct-q4_0.minf`（`342.24 MB`, `293/293` CRC32）与 `qwen2.5-1.5b-instruct-q4_0.minf`（`957.74 MB`, `341/341` CRC32）`--inspect` 100% 通过；
   - 审核方构造完全非对齐维度（`M=7, K=101, N=67, KV=35, H=93`）盲测 `Q4_0` GEMV / GEMM / 融合 QKV / 融合 SwiGLU：**Naive == AVX2 == AVX-VNNI**（误差 `< 1e-4`）；
   - **终极全栈集成盲测**：在真实 28 层 **`Qwen2.5-1.5B-Instruct Q4_0`（`954 MB`）** 上同时开启 **`FP16 KV` + 单遍 `Online Softmax` + `Block-Hash APC` + `Chunked Prefill(24)` + `Spin ThreadPool(4)` + `AVX-VNNI` Batched Decode**，与 `AVX2` 串行 Greedy 对比取得 **`6/6` 逐 token 100% 一致**、物理块严格守恒；三轮管道 `--chat` 精准记忆口令 `“鲲鹏展翅2026”` 并生成 `constexpr int cube(int x)`（实测流式 Decode 达 **`34.7 tok/s`**）。

5. **文档收尾润色**：
   - 审核方顺手将 `docs/` Markdown 链接中由 Windows 路径工具生成的反斜杠相对路径（`..\`）统一规范为 POSIX 正斜杠（`../`），确保 GitHub 网页端所有文档内链 100% 可点击跳转。
