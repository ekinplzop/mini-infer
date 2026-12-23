# Review 6 — Phase 10（Online Softmax、`FP16` KV、自动 Block-Hash APC LRU、调度级 Chunked Prefill 与 Batch 零堆分配）验收审核报告（2026-12-23 19:22）

审核基线：`HEAD = 8b82666`（tag: `phase-10`，对比基线 `v1.1.0 = 420ae3c`）。

## 一、总体结论：**核心内核与数据结构质量极高（有条件通过 Conditional PASS）—— 抓出 1 个跨步 Chunked Prefill 边界死锁（D1）与 1 处文档路径脱敏回归（H1），并入 Phase 11 首要任务一并修复！**

审核方完整执行了 `scripts/audit.ps1 -Since v1.1.0`、`-DMINI_INFER_WERROR=ON` 零警告构建、`nm -C` 全局 `operator new` 符号绑定核验，并编写了 2 套独立 C++ 对抗盲测程序（`deadlock_repro.cpp` 与 `blind_p10_torture.cpp`）及跨模型 `FP16 KV` 多轮对话实测：

### 审核方独立核验与盲测通过项

1. **`constexpr` Slicing-by-8 CRC32 实盘 14.2 GB 提速 `14.1x`（PASS）**：
   - 审核方对磁盘上全部 5 份真实 `.minf` 模型权重（`0.5B Q8_0`、`1.5B FP32/Q8_0`、`Llama-3.2-1B FP32/Q8_0`，合计 `14.2 GB`）连续运行 `--inspect`：总耗时从 `review-5` 逐 bit 版的 **`297.0 秒` 骤降至 `21.11 秒`（实盘提速 `14.1x`）**，全部张量（`293/293`、`341/341`、`150/150`）CRC32 与 64B 对齐 100% 通过。
2. **单遍 Online Softmax + F16C `FP16` KV Cache 非对齐维度与极值盲测（PASS）**：
   - 彻底移除了 `scores` 在 `ArenaAllocator` 中的物化（`scratch.peak_bytes() == 0`）；
   - 审核方构造了原单测未覆盖的**非 8 倍数 `head_dim = 38`**（强制覆盖全部 F16C 标量尾部循环）、`head_dim = 128`（`Qwen2.5-1.5B`）、`head_dim = 260 > 256`（堆回退分支）以及 **6 倍极端异常内积跳变**（考验 `alpha = exp(m - s)` 在线重标定稳定性）：全部无 `NaN/Inf`，FP32 误差 `< 1e-5`，FP16 AVX2 与 Naive 误差 `< 1e-5`；
   - 独立管道实测 `Qwen2.5-1.5B-Instruct Q8_0 --kv-dtype fp16 --chat`：Turn 2 增量复用 `46` 个 FP16 KV token 精准输出口令 `“清风明月”`。
3. **扁平开放寻址哈希表（Knuth Algorithm R 删除）+ 侵入式 LRU 自动前缀缓存 5,000 轮高压置换盲测（PASS）**：
   - 数学核验 `hash_erase` 的环形半开区间 `(hole, cur]` 判定式在跨 `0` 回绕时 100% 精确无误，零墓碑、零动态分配；
   - 审核方在 `8` 物理块 / `32` 哈希槽的小池上运行 **5,000 轮随机分配、前缀复用复活（727 次命中）、释放与 LRU 驱逐高压搅动测试**：每一步均严格满足 `used_blocks + free_blocks + evictable_blocks == total_blocks` 且 `physical_utilization <= 1.0`，零键丢失、零块泄漏。
4. **Batched Serving 稳态严格 `0` 堆分配铁证（PASS）**：
   - `nm -C` 核实全部 4 个 `operator new / new[]`（含 `std::align_val_t`）均实绑定在可执行文件 `T` 代码段，`test_batch_scheduler_zero_heap_alloc` 在 `32 步 × B=4 × {FP32+FP32KV, Q8_0+FP16KV}` 混合 Per-Request Top-K/Top-P 采样下堆分配严格等于 `0`。

---

## 二、🐛 审核方盲测抓出的 1 个真实调度死锁缺陷（D1）与 1 处脱敏回归（H1）（必须在 Phase 11 开头优先清零！）

### 1. Bug D1（已用 C++ 最小用例实测复现）：`ContinuousBatchScheduler` 跨步 Chunked Prefill 在 `running_` 为空时的 Hold-and-Wait / 常驻前缀死锁
- **复现场景与实测输出**：
  在 `4` 块总容量的 `PagedKVCacheManager` 中，`register_shared_prefix` 常驻占用了 `2` 块（剩余可用池仅 `2` 块）；开启 `max_prefill_tokens_per_step = 16` 后提交 1 条不匹配该前缀、`prompt_len = 48`（需 `3` 块）的请求，实测直接死循环 `100,000` 步并抛出异常：
  `[REPRODUCED BUG A] Pinned-prefix + Chunked Prefill Deadlock: ContinuousBatchScheduler exceeded max step guard`
- **两重根因分析**（[scheduler.cpp](../../src/engine/scheduler.cpp)）：
  1. **超限预检未扣除常驻 `register_shared_prefix` 物理块**：第 `324` 行仅判断 `total_blocks_needed > kv_cache.total_blocks()`（`3 <= 4` 放行），而分块模式下 `admission_blocks_needed` 仅看首 chunk 的 `1` 块（`1 <= 2` 准入成功！）。当前两步吃光剩余 `2` 块推进到 `prefill_pos = 32/48` 后，因 `running_` 为空，顶部第 `236` 行 `while (!running_.empty() && ...)` 抢占循环永不执行，请求永久卡死在 `prefilling_` 中！
  2. **多条 `prefilling_` 请求间的 Hold-and-Wait 死锁隐患**：第 `309–316` 行中，当 `prefilling_.front()` 因空闲块不足导致 `advance_prefilling_front` 返回 `false` 时，`prefill_budget` 仍大于 `0`，第 `316` 行的 `waiting_` 循环仍会尝试准入下一条首 chunk 较小的请求进入 `prefilling_` 吃掉最后剩余块；一旦 `running_` 排空，`prefilling_` 中多条半成品请求互相持有块、互等对方释放，构成经典 Coffman Hold-and-Wait 死锁。
- **修复要求**：
  1. 准入超限检查时精确计算该请求可使用的最大物理块池上限：若 `has_shared_prefix_` 激活且该请求**不走** `can_fork_prefix`，需从 `kv_cache.total_blocks()` 中扣除常驻 `prefix_seq_id_` 独占的物理块数（若走 `can_fork_prefix`，则校验新增非共享块数 `<= kv_cache.total_blocks() - pinned_prefix_blocks`），超限直接 fast-reject（`failed = true`）；
  2. **打破 `prefilling_` Hold-and-Wait**：仅当 `prefilling_.empty()` 时才从 `waiting_` 准入新请求进入 `prefilling_`（保持至多 1 条在途跨步分块 Prefill 序列，既严格遵循 FCFS 不饿死大请求，又从数学上保证在 `running_` 排空后唯一一条 `prefilling_` 序列必定能拿齐所需块完成 Prefill！）；同时若 `running_.empty() && prefilling_.size() > 1` 且队首缺块，支持回退 `prefilling_.back()` 至 `waiting_` 队首兜底。
  3. 在 `test_scheduler_chunked_prefill_and_per_request_sampling` 中加入上述常驻前缀 + 超限 Chunked Prefill 快速拒绝及紧缩池多请求 Chunked Prefill 无死锁回归断言。

### 2. 卫生项 H1（开源脱敏回归）：`docs/PROGRESS.md` 新增段落重新带入了本机绝对路径 URI
- `docs/PROGRESS.md` 第 `396–419` 行重新带入了本机磁盘绝对路径协议链接。请全部替换为标准相对路径（如 `../include/mini_infer/minf_format.h`），并在 `scripts/audit.ps1` 红线扫描中加一条检查：扫描非 `docs/reviews/` 受控文件禁止出现本机盘符 URI（如 `file:///[a-zA-Z]:/`），永久防止推上 GitHub 时泄露本机路径。
