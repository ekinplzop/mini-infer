# Review 5 — Phase 9（跨家族多模型泛化 `Qwen2.5-1.5B` + `Llama-3.2-1B`、`B=8` `llama.cpp` 对标与 GitHub CI 就绪）验收审核报告（2026-12-21 12:18）

审核基线：`HEAD = e8bc8ce`（tag: `phase-9`，对比基线 `v1.0.0 = 253913a`）。

## 一、总体结论：**Phase 9 四道交付门禁与审核方四大突袭盲测全部一次通过（PASS）！**

本次 Phase 9 的工程质量非常扎实：执行方不仅零破坏完成了 `.minf v2` 跨家族扩展（`MinfHeader` 严格保持 64 字节，所有 12 月 17 日导出的旧 `.minf` 二进制原封未动直接兼容），还将 `export_hf.py` 重构为流式逐张量量化写出，成功解锁了 **`Qwen2.5-1.5B-Instruct`**（`28L, dim=1536, head_dim=128, GQA 12:2`）与 **`Llama-3.2-1B-Instruct`**（`16L, dim=2048, GQA 32:8, rope_type=llama3, tiktoken BPE`），并补齐了同绑 P 核下的 `B=8` `llama.cpp` 并发吞吐对标与双平台 `-Werror` GitHub Actions CI。

### 审核方独立核验与四大突袭盲测战果

1. **老文件“偷梁换柱”核查与 `audit.ps1 -Since v1.0.0` 全门禁复验（PASS）**：
   - 核查文件时间戳：`qwen2.5-0.5b-instruct-fp32.minf`（`2026-12-17 23:15`）、`qwen2.5-0.5b-instruct-q8_0.minf`（`2026-12-17 23:56`）与 `tests/data/tiny_model.minf`（`2026-12-17 23:04`）均**未发生任何重导覆盖**；
   - `scripts/audit.ps1 -Since v1.0.0` 全绿通过；核查 `tolerance lines changed: 4` 仅为 `eval_ppl.py` 增加 `--max-diff` CLI 参数（默认值仍严格为 `0.01 = 1%`）及新增单测 `< 1e-12` 断言，**既有测试容差 0 放宽、断言 0 删减**；
   - 独立执行 `-DCMAKE_CXX_FLAGS="-Werror"` Release 全量构建：19 个目标 **0 warning / 0 error**，`13/13` 单测（含 64 步 Decode `0` 堆分配测试与新增 `test_llama3_rope_and_tokenizer_profile`）全部 PASS；
   - 独立扫描磁盘上全部 5 份 `.minf`（合计约 `14.2 GB`）的 `--inspect` 64B 对齐与 IEEE CRC32：`0.5B Q8_0` (`293/293`)、`1.5B FP32/Q8_0` (`341/341`)、`Llama-3.2-1B FP32/Q8_0` (`150/150`) **100% 校验通过**。

2. **突袭盲测一：双新模型各 `571` 条全新对抗分词盲测（PASS — `1,142/1,142` 100.0% 零误差）**：
   - 审核方使用独立随机种子（`20261221`）构造了执行方从未见过的 571 条魔鬼边界样本（覆盖 `\p{N}` vs `\p{N}{1,3}` 1~13 位连续数字、圈号/全角/阿拉伯 Unicode 数字、Llama-3 禁用 NFC 下的 `e\u0301a` 组合音标 + 字母粘连、跨家族特殊 Token `<|eot_id|>/<|im_start|>` 混排与缩进空白前瞻）：
     - `Llama-3.2-1B-Instruct`：Encode **`571/571`** | Decode **`571/571`** | Streaming **`571/571`**；
     - `Qwen2.5-1.5B-Instruct`：Encode **`571/571`** | Decode **`571/571`** | Streaming **`571/571`**。
   - 叠加仓库内门禁用例，本项目纯 C++20 BPE 分词器已累计通过 **`5,440` 条跨家族用例 100.0% 零误差验证**。

3. **突袭盲测二：全新未见 Prompt 逐层 FP32 隐状态对齐 + 16 步 Greedy + 首轮单 BOS 多轮对话核验（PASS）**：
   - **`Llama-3.2-1B-Instruct`（44-token C++ `constexpr` & `20261221 % 1000` 全新盲测 Prompt）**：全层对比 HuggingFace `LlamaForCausalLM (FP32)`，`final_norm` L2 相对误差 **`2.024e-06`**，`logits` L2 相对误差 **`2.244e-06`**（比 `1e-3` 门禁低两个半数量级），**`16/16` Greedy Token 100% 一致**；
   - **`Qwen2.5-1.5B-Instruct`（50-token 操作系统分页内存与除法全新盲测 Prompt）**：全层对比 HuggingFace `Qwen2ForCausalLM (FP32)`，最坏 L2 相对误差 **`4.351e-06`**，`logits` L2 相对误差 **`1.482e-06`**，**`16/16` Greedy Token 100% 一致**；
   - **Llama-3 `--chat` 双重 BOS 陷阱排查**：管道输入两轮英文暗号（`7391`）对话，实测 Turn 1 `prefilling 31 new tokens` 与 HF 标准单 `<|begin_of_text|>` 编码长度 **精确等于 `31` tokens（确认无双 BOS 隐患）**，Turn 2 增量复用 `32` 个 Paged KV tokens 后精准输出 `7391` 并在 `<|eot_id|>` 干净停机。

4. **突袭盲测三（超纲压力测试）：首次在 `Llama-3.2-1B` 与 `Qwen2.5-1.5B` 上运行 `ContinuousBatchScheduler` + `forward_batch_decode` + CoW + 抢占重算（PASS）**：
   - 审核方直接将两款新模型喂入 `mini_infer_phase6.exe --skip-bench` Gate 1：
     - **`Llama-3.2-1B-Instruct Q8_0`**（`32:8 GQA, dim=2048`）：`shared_prefix_len=103`，`preemptions=2`，`cow_copies=5`，`peak_saved_blocks=18`，`peak_phys_util=0.9531 <= 1.0`，**`10/10` 逐 token 与串行 Greedy 完全一致，`0` 物理块泄漏**！
     - **`Qwen2.5-1.5B-Instruct Q8_0`**（`12:2 GQA, head_dim=128, hidden=8960`）：`shared_prefix_len=91`，`preemptions=5`，`cow_copies=6`，`peak_saved_blocks=15`，`peak_phys_util=0.9653 <= 1.0`，**`10/10` 逐 token 与串行 Greedy 完全一致，`0` 物理块泄漏**！
   - 这直接证明不仅单序列前向泛化成功，连整个 **Batched Fused QKV/SwiGLU GEMM + PagedAttention CoW + Continuous Batching 抢占调度栈** 在跨模型维度（`head_dim=64/128`、`n_heads=12/14/32`）下也 100% 健壮通用！

---

## 二、🔍 正式推送到 GitHub 前建议顺手收尾的 4 处微小打磨项（非阻塞，5 分钟即可封版 `v1.1.0`）

虽然核心功能与精度全部满分通过，但为确保推上 GitHub 后双平台 Actions 一次亮绿灯、面试官挑不出任何文档毛刺，建议推远程前做一次 5 分钟微收尾：

1. **跨平台头文件显式包含（防 Linux/libc++ CI 编译隐患）**：
   - `tests/test_all.cpp:74` 使用了 `std::max`，目前未显式 `#include <algorithm>`（在 MinGW `libstdc++` 下靠其他头间接带入通过，但在部分 Linux 标准库版本下可能报错），请补上 `#include <algorithm>`。
2. **补齐 Llama-3.2 官方第 3 个 EOS `<|eom_id|>` (`128008`)**：
   - `models/Llama-3.2-1B-Instruct/config.json` 中定义了 `"eos_token_id": [128001, 128008, 128009]`。目前 `src/engine/tokenizer.cpp:467` 已动态识别 `<|end_of_text|>` (`128001`) 与 `<|eot_id|>` (`128009`)，建议顺手把 `"<|eom_id|>"` 也加入 `eos_token_ids_` 判定列表，做到与 HF `config.json` 100% 严丝合缝。
3. **`README.md` 与文档的 3 处计数/文案同步**：
   - `README.md:25` 架构图中的 `Pure-C++ Qwen2 BPE` 同步为 `Pure-C++ Qwen2 & Llama-3 BPE`，`README.md:216-217` 目录树注释中的 `Pure-C++ Qwen2 BPE` / `12 unit test suites` 更新为 `13 unit test suites`，`README.md:226` `Phase 0–8` 更新为 `Phase 0–9`；
   - `docs/ARCHITECTURE_AND_INTERVIEW.md:45`（简历版本 B 第 4 条）仍写 `1,758/1,758 边界用例全对`，可与版本 A/C 同步为双家族三模型累计用例数；
   - 推送 GitHub 建仓后，记得将 `README.md:3` CI 徽章 URL 中的 `your-org` 替换为真实 GitHub 用户名。
4. **纳入本审核报告并打 `v1.1.0` 发布标签**：
   - 将 `docs/reviews/review-5.md` 一并提交入库，运行 `scripts/audit.ps1 -Since review-5` 确认全绿后打上里程碑标签 `v1.1.0`。
