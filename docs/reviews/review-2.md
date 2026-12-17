# Review 2 — Phase 4 + Arena OOM 修复验收与对抗盲测报告（2026-12-17 23:50）

审核基线：`HEAD = bcfb1b3`（tag: `phase-4`，对比基线 `review-1 = 63edaf0`）。

## 一、总体结论：**Phase 4 与 Bug B1/B2 修复高分通过（PASS）**

这一轮的工程质量非常亮眼，所有必修复项与 Phase 4 门禁经审核方独立对抗测试全部零误差通过：

1. **Bug B1（`ArenaScope`）与 Bug B2（`Chunked Prefill`）彻底根治**：
   - `M = 18`（INT8）的 Arena 峰值从修复前的 `7800.98 KB` 直降至 **`1050.19 KB`**（下降 **7.4 倍**）；
   - 原先必崩的 `M = 150`（INT8）与 `M = 600`（FP32）均正常跑通；
   - **审核方加码盲测 `M = 700`（跨越 3 个 256-chunk）**：`AVX2_FP32`（峰值恒定 `13,570 KB`）与 `AVX2_INT8`（峰值恒定 `14,936 KB`）均平稳通过，`test_all.cpp` `8/8` 单测全过，`Q8_0` 权重量化余弦相似度已收紧至 `> 0.999`。
2. **纯 C++20 手写 Qwen2 BPE 分词器达到工业级对齐**：
   - 零外部依赖完整实现了 Special Tokens 原串优先切分、UAX #15 Unicode NFC（含组合重排与韩文音节算法合成）、手写 7 分支码点预切分（包括逆向贪心匹配 `\s*[\r\n]+` 与 `\s+(?!\S)`）、最小堆 BPE 合并与 `StreamingDecoder` 半截 UTF-8 字节缓冲。
   - 执行方门禁 `tokenizer_cases.py --check`：**`1250/1250`（100.0%）** encode / decode / streaming 全一致；
   - **审核方独立对抗盲测（508 条未见过样本）**：直接喂入 `src/engine/tokenizer.cpp` C++ 源码、`docs/ROADMAP.md`、藏文/天城文/泰文/希伯来文/越南语多重组合音标 NFD 串、平面外数学符号、家庭 ZWJ Emoji 及 500 条随机边界组合，结果 **`508/508`（100.0% 零误差）** 与 HuggingFace Rust `tokenizers` 完全一致（累计 **1,758/1,758** 零差异）！
3. **多轮流式 `--chat` 与增量 PagedKVCache 复用验证通过**：
   - 审核方实测两轮中文“记暗号”对话（Turn 1：`"请记住暗号：天青色等烟雨。只回复“收到”两个字。"` → 回复 `"收到"` 并在 EOS 停机，`kv_len=50`；Turn 2：`"我刚才让你记住的暗号是什么？"` → 增量复用 `50` 个历史 KV token，仅预填充 `25` 个增量 token，准确回复 `"天青色等烟雨。"`），且正确处理了 `max_tokens` 截断时的 `unfed_token` 衔接细节。

---

## 二、审核方压测发现的 2 个性能瓶颈（正好在 Phase 5 攻坚解决！）

在 `M = 700` 与真实模型实测中，审核方定位到两个非常典型、解决后能大幅拉升简历含金量的性能瓶颈：

1. **Prefill 阶段 `gemm_q8_0_avx2` 存在严重伪共享（False Sharing）与激活重复扫存**：
   - 现象：`M = 150` INT8 Prefill 仅需 `548 ms`，但 `M = 700` 暴涨至 `10,289 ms`（token 数 `4.67x`，耗时却涨了 `18.8x`！）。
   - 根因：`src/ops/quant_kernels.cpp:289` 外层按单个输出行 `#pragma omp parallel for (r = 0..out_dim)` 并行，内层循环 `m = 0..M-1` 写 `C[m * out_dim + r]`。这导致：① 相邻线程写同一 64B 缓存行内的相邻 float（`C[m*N + r]` 与 `C[m*N + r + 1]`），每步触发跨核缓存行失效乒乓；② 每算 1 行权重都要把 `M × K` 的量化激活从 L2/L3 重扫一遍（`M=256, K=4864` 时单层扫 6GB！）。
   - 优化方向：像 `gemm_fp32_avx2` 一样按 `M` 维做 4 行寄存器分块（加载一次 `vw` 同时点积 4 行激活 `a0..a3`），或外层按 `m_block` 并行，既彻底消除 `C` 的跨线程伪共享，又把权重/激活访存砍掉 4 倍！
2. **Decode 阶段（当前 INT8 单序列约 `18~27 tok/s`）的异构大小核与重复量化/同步开销**：
   - 本机 `i5-13500HX` 为 **6P（12 线程）+ 8E（8 线程）= 20 逻辑线程**。默认 20 线程 `schedule(static)` 在带宽受限的 GEMV 上会被 E 核拖尾（straggler），且单 token 前向高达 `24 × 8 + 1 = 193` 次 OpenMP fork-join 屏障；
   - 同时 `forward_token` 中 `attn_norm` 后的同一份 `xb` 被 `wq/wk/wv` 重复调用 `quantize_vec_q8_0_avx2` 量化了 3 次，`ffn_norm` 后的 `xb` 被 `w_gate/w_up` 重复量化了 2 次。预先量化一次 `xb` 并合并同输入的线性投影并行域（或调优最佳 P 核线程数 `6/8/12`），可显著降低单步延迟。

---

## 三、Phase 5（单序列性能 + 零堆分配硬证明 + 冷缓存压测 & `llama.cpp` 对标）验收规范

严格对照 `docs/ROADMAP.md` Phase 5 Gate，逐项要求如下：

1. **Decode 循环“零堆分配”硬核证明（简历核心卖点的铁证）**：
   - 彻底消除 `Sampler::sample` 每步构造 `std::vector<std::pair<float, int32_t>>`（151,936 词表每步 1.2MB 堆分配）和全量 `std::exp` / `std::sort`：在 `Sampler` 内预分配固定工作区（或接入 `ArenaAllocator`），`top_k > 0` 时利用对数单调性先用 `nth_element / partial_sort` 在原始 logits 上选出 Top-K 再算 `exp`（单步省掉 15 万次 `std::exp`！）。
   - 检查 `SequenceKVTable::block_ids` 在 decode 跨越 16-token 物理块边界时 `push_back` 可能触发的 `std::vector` 扩容（可在 `allocate_sequence` 时预 `reserve`），确保整个 decode 热路径（`forward_token` + `paged_attention_decode` + `Sampler::sample`）无任何隐式堆分配。
   - **必加单测 `test_zero_heap_alloc_decode`**：在 `tests/test_all.cpp` 中通过全局 `operator new` / `operator new[]` 钩子统计线程分配次数，断言在连续 **64 步 decode**（跨越至少 4 个 KV 物理块边界）中，无论 `AVX2_FP32` 还是 `AVX2_INT8`、无论 `temp=0`（Greedy）还是 `temp=0.8, top_k=40, top_p=0.9`（核采样），**堆分配次数严格等于 `0`**！
2. **单序列性能优化与离线 `Q8_0` `.minf` 支持**：
   - 优化 `gemm_q8_0_avx2`（消除伪共享与 4x 激活重扫）与 `gemv_q8_0_avx2` / `forward_token`（消除同输入 `xb` 重复量化、减少 OpenMP 屏障）；
   - （强烈建议）支持离线导出/加载 `Q8_0` 权重的 `.minf v2`（`MinfDType::Q8_0` 已在 `minf_format.h` 预留！），实现真正的 `mmap` INT8 权重秒级启动与内存减半（可选再加 `Q4_0` 作进阶对比）；
   - 做异构 CPU 大小核扫描：实测 `OMP_NUM_THREADS` $\in \{1, 4, 6, 8, 12, 14, 20\}$ 及调度策略对真实 `Qwen2.5-0.5B-Instruct` Prefill & Decode `tok/s` 的影响。
3. **真实模型冷缓存基准 `bench_engine`（输出 JSON）与量化 PPL 门禁**：
   - 升级 `benchmarks/bench_engine.cpp`（支持 `--model models/qwen2.5-0.5b-instruct-fp32.minf --json build/bench_phase5.json`）：
     - 端到端压测**必须基于真实 24 层 Qwen2.5-0.5B-Instruct**（权重 560MB~1.98GB，天然远超 24MB L3 缓存，测出的是 100% 真实的冷缓存 DRAM 带宽吞吐！固定 `prompt_len=128, gen_len=64`，记录 `NAIVE_FP32` / `AVX2_FP32` / `AVX2_INT8` 的 Prefill & Decode `tok/s` 及线程扩展曲线）；
     - 若保留算子级 GEMV 微基准，必须轮转总体积 `>= 96 MB`（`>= 4x L3`）的多组权重矩阵测量冷缓存有效内存带宽（GB/s），禁止把 L3 热缓存带宽当内存带宽写进报告！
   - **量化质量 PPL 门禁**：编写脚本或 CLI 模式，在一段 `>= 256 tokens` 的固定真实中英文本上计算 Teacher-Forced 困惑度（Perplexity），验证 **`Q8_0` 与 `FP32` 的 PPL 相对误差 `< 1%`**。
4. **同机同配置对标 `llama.cpp`（严禁编造数字！）**：
   - 下载官方 `llama.cpp` Windows AVX2 预编译包（或本地编译 `llama-bench` / 转换 `Qwen2.5-0.5B-Instruct` 为 `Q8_0` GGUF，放入 gitignore 的目录），在**同一台 i5-13500HX、同一模型、同为 `Q8_0`、相同线程数、相同 `p=128 / n=64`（关闭 GPU `-ngl 0` 纯 CPU AVX2 对齐口径！）**下实测 `llama-bench`，如实记录两者的 Prefill / Decode `tok/s` 与比值。（若外网下载受阻，如实报告阻塞原因让我或用户协助，**绝对禁止估算或编造 `llama.cpp` 数字**！）

---

## 四、给执行方的下一步指令

> Phase 4 与 Bug B1/B2 修复审核高分通过（审核方独立 508 条多语种/源码对抗盲测 100% 零误差，`M=700` 长序列峰值稳定在 14MB，两轮记暗号对话增量复用 KV 完全正确）！请先阅读 `docs/reviews/review-2.md`。
>
> 现在正式进入 **Phase 5（单序列极致性能优化 + 零堆分配铁证 + 真实模型冷缓存压测 & `llama.cpp` 对标）**：
> 1. **零堆分配硬证明**：重构 `Sampler` 消除每步 `std::vector` 分配与全词表 15 万次 `std::exp`（先在 logits 上做 Top-K 再算 `exp`），预留 `SequenceKVTable::block_ids` 容量防止跨块扩容；在 `tests/test_all.cpp` 重载全局 `operator new / new[]` 计数，新增 `test_zero_heap_alloc_decode` 断言连续 64 步 decode（覆盖跨物理块、FP32/INT8、`temp=0` 与 `temp=0.8` 采样）**堆分配次数严格 `== 0`**。
> 2. **性能攻坚**：修复 `review-2.md` 指出的 `gemm_q8_0_avx2` 跨线程伪共享与激活重扫问题（做 4 行 `M` 分块，解决 `M=700` Prefill 耗时 10s 的陡增）；消除 `forward_token` 中同一 `xb` 在 Q/K/V 和 Gate/Up 上的重复激活量化与多余 OpenMP 屏障；支持离线 `Q8_0` `.minf v2` 权重导出与 `mmap` 加载；扫描 `i5-13500HX` 线程数 `{1, 4, 6, 8, 12, 14, 20}` 找出大小核最优配置。
> 3. **冷缓存压测 + PPL + `llama.cpp` 对标**：
>    - 升级 `bench_engine` 在真实 `Qwen2.5-0.5B-Instruct` 上跑 `prompt=128, gen=64` 输出 JSON（微基准若测 GB/s 必须轮转 `>= 96MB` 冷缓存权重池）；
>    - 编写 PPL 校验工具，验证真实文本（`>= 256 tokens`）上 `Q8_0` vs `FP32` 困惑度（PPL）相对差 `< 1%`；
>    - 获取 `llama.cpp`（纯 CPU `-ngl 0`、同模型 `Q8_0`、同线程数、同 `p=128, n=64`）实测对比并如实记录比值（严禁估算或编造任何外部对比数据，若下载受限请如实说明）。
> 4. 完成后运行 `scripts/audit.ps1 -Since review-2`，将全部实测表格与 JSON 摘要写入 `docs/PROGRESS.md`（此时允许将**经过冷缓存实测的单序列真实数字**更新至文档，Batching 数字仍留待 Phase 6 Batched GEMM 完成后再写），提交并打 tag `phase-5`。
