# Review 1 — Phase 0 / 2 / 3 验收审核与独立盲测报告（2026-12-17 23:25）

审核基线：`HEAD = 63edaf0`（tags: `phase-0`, `phase-2`, `phase-3`）。

## 一、总体结论：**Phase 0 / 2 / 3 核心门禁通过（PASS），但独立压力盲测抓出 2 个 Arena OOM 缺陷（需在 Phase 4 一并修复）**

这是一次非常扎实的版本推进：
1. **构建与历史规范达标**：Git 历史干净，`CMakeLists.txt` 已加入 `-Wa,-muse-unaligned-vector-move`，`0 warning` 编译通过，`6/6` 单元测试通过；README 与面试文档已按要求清理未验证的性能声明。
2. **`.minf v2` 设计规范**：128B 显式张量目录 + 64B 对齐 + IEEE CRC32 校验（`293/293` 张量全部通过），完整导出 `q/k/v bias` 与词表/merges/special_tokens 数据块。
3. **真实模型逐层对齐与独立盲测双双通过（里程碑突破！）**：
   - `compare_golden.py`（中文提示词）：26 个张量最大 L2 相对误差 **`3.838e-6`**、最大单元素相对误差 **`1.090e-5`**（远优于 `< 1e-3` 门禁），32 步 Greedy 与 HuggingFace **`32/32` 逐 token 一致**。
   - **审核方独立盲测（全新英文 C++ 编程题 Prompt，防止单样本过拟合）**：
     对未见过的 Prompt `"<|im_start|>user\nWrite a short C++ loop to sum 1 to 100.<|im_end|>\n<|im_start|>assistant\n"` 独立运行官方 HuggingFace `Qwen2.5-0.5B-Instruct` 对比 `mini_infer_cli.exe`：
     - `--backend avx2`（FP32）：**`32/32` token 与 HF 100% 一致**；
     - `--backend int8`（`Q8_0`）：**同样 `32/32` token 与 HF FP32 100% 一致**（输出完整正确的 `#include <iostream> ...` 代码）！这证明权重绑定、QKV bias、RoPE 缓存、GQA PagedAttention 以及 `Q8_0` 量化前向链路在数学上完全正确。

---

## 二、🔴 审核方压力盲测抓出的 2 个必修 Bug（必须在 Phase 4 修复并补回归单测）

审核方用长序列 Prompt 对 `mini_infer_cli.exe` 做边界压力测试时，复现了 **2 个确定性崩溃（`ArenaAllocator out of memory`）**：

### Bug B1 — 算子临时缓冲未按作用域回滚，导致 INT8 Prefill 在 `M = 150` 即 OOM 崩溃
- **复现命令与现象**：
  传入 150 个 token 执行 `mini_infer_cli.exe --model models/qwen2.5-0.5b-instruct-fp32.minf --tokens <150个ID> --backend int8 --max-tokens 2`，进程直接崩溃：
  `terminate called after throwing an instance of 'std::runtime_error': what(): ArenaAllocator out of memory`。
- **根因定位**：
  即便只有 18 个 token，`--backend int8` 的 `Arena peak` 也高达 `7800.98 KB`（FP32 仅 `1319.97 KB`）。原因是 `LlamaModel::forward_prefill` / `forward_token` 只在入口调了一次 `arena_.reset()`，而在 24 层循环内部，`gemm_q8_0_avx2`（每层 7 次 × 24 层 = 168 次）、`gemv_q8_0_avx2` 以及 `paged_attention_decode`（每层 `M` 次 × 24 层）不断向 `arena_` 单向线性追加临时缓冲，**算子返回后从未回滚偏移量**，导致草稿内存按 $O(L \times \text{ops})$ 无意义累加爆炸。
- **修复要求**：
  在 `ArenaAllocator` 中增加 `mark()` / `restore(std::size_t)` 及 RAII 守卫 `ArenaScope`（注意保留 `peak_offset_` 峰值统计不回退）。在 `gemv_q8_0_*`、`gemm_q8_0_avx2`、`paged_attention_decode` 内部使用 `ArenaScope`，算子退出即回收临时草稿空间。

### Bug B2 — Prefill 激活池硬编码 `512` 上限且无分块（Chunked Prefill），导致 FP32 在 `M = 600` 即 OOM 崩溃
- **复现命令与现象**：
  传入 600 个 token 执行 `mini_infer_cli.exe ... --backend avx2 --max-tokens 2`，同样抛出 `ArenaAllocator out of memory`（Qwen2.5 的 `max_seq_len = 32768`，600 token 是极其常见的正常输入）。
- **根因定位**：
  `LlamaModel` 构造函数写死 `init_arena(std::min<int32_t>(cfg.max_seq_len, 512))`，而 `forward_prefill` 直接一次性按 `M` 分配整段 `X/XB/Q/K/V/AttnOut/HB/HB2`。
- **修复要求**：
  在 `LlamaModel::forward_prefill` 中实现 **Chunked Prefill**（例如 `kPrefillChunkSize = 256` 或 `512`：当 `M > chunk_size` 且非 `--dump` 全量导出时，按 chunk 切片循环调用子批次 prefill 并推进 `start_pos`；若开启 `--dump` 可按需临时扩容或跨 chunk 拼接写出）。
  **顺带收益**：`Scoped Arena + Chunked Prefill` 使任意长上下文（直至 32K）的激活峰值严格恒定在十几 MB 以内，这本身也是推理引擎面试的极佳亮点！
- **回归单测要求**：在 `tests/test_all.cpp` 新增用例，验证 `M > 512`（或 `chunk_size` 跨多块）的 `forward_prefill` 在 `AVX2_FP32` 与 `AVX2_INT8` 下均不崩溃，且最终 logits 与逐 token `forward_token` 严格一致（FP32 `< 1e-4`）。

---

## 三、Phase 4（真 Byte-Level BPE Tokenizer + 流式对话 CLI）高标准实施规范

核查 `models/Qwen2.5-0.5B-Instruct/tokenizer.json` 后，明确以下**零妥协技术细节**（防止踩坑）：

1. **直接从 `.minf v2` 加载分词器资产**：
   `LlamaModel::load_from_minf` 必须完整解析 `tokenizer.vocab`、`tokenizer.merges`（`151,387` 条）、`tokenizer.special_tokens`（`22` 个特殊/附加 token，ID `151643..151664`；注意 `151665..151935` 是对齐填充槽位），**运行时严禁依赖外部 Python 或 JSON 库**（`special_tokens` 仅是简单的 `{"token": id}` 键值对，手写轻量解析或按二进制表解析即可）。
2. **严格对齐 Qwen2 分词流水线（4 步缺一不可）**：
   - **Step 1 — Special Tokens 优先切分**：`added_tokens` 的 `normalized` 均为 `false`，必须在正则切分和 NFC 之前，按原串切分出 `<|im_start|>`、`<|im_end|>`、`<|endoftext|>` 等特殊 token 直通对应 ID。
   - **Step 2 — Unicode NFC 归一化**：`tokenizer.json` 声明了 `"normalizer": {"type": "NFC"}`（至少保证常见组合音标字符或常见等价序列与 HF 一致，并在测试集覆盖）。
   - **Step 3 — 手写 UTF-8 码点级 Qwen2 预切分器（严禁用 `std::regex`）**：
     C++ 标准库 `std::regex` 不支持 `\p{L}` / `\p{N}`。必须手写 UTF-8 解码 + Unicode 类别判定（Letter `\p{L}`、Number `\p{N}`、Whitespace `\s`、换行 `\r\n`），精确复现 Qwen2 的 7 分支正则：
     `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
     ⚠️ **高频翻车点提醒**：
     - 缩写分支 `(?i:'s|'t|'re|'ve|'m|'ll|'d)` **不区分大小写**（如 `'S`, `'RE`）；
     - 数字 `\p{N}` 是**单个数字码点**独立成块（无 `+` 号！例如 `"2026"` 预切分为 `"2","0","2","6"`）；
     - 空白分支 `\s+(?!\S)` vs `\s+`：例如 `"   hello"` 必须切为 `"  "`（2 个空格，满足后面紧跟空白从而 `(?!\S)` 成立）+ `" hello"`（前导 1 个空格被 `[^\r\n\p{L}\p{N}]?\p{L}+` 吞入）！连续换行与缩进（Python/C++ 代码块）全靠这条规则对齐。
   - **Step 4 — GPT-2 Byte-to-Unicode + BPE 秩合并 + 流式 UTF-8 解码**：
     - 每次迭代严格合并 `(rank 最小, 位置最左)` 的相邻对；
     - **流式解码防乱码**：中文字符或 Emoji 的 UTF-8 字节可能跨 2~3 个 byte-level token 才拼齐，CLI 流式打印时必须维护未完成 UTF-8 字节缓冲，拼成完整合法码点后再刷出到终端，避免吐字过程中闪现 ``。
3. **CLI 交互与多轮 KV 复用**：
   - 支持 `--chat`（多轮交互或单轮指令自动套用 Qwen ChatML 模板 `<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`）；
   - 遇到 EOS（`<|im_end|>=151645` 或 `<|endoftext|>=151643`）立即停止生成；
   - 多轮对话必须在已有 `PagedKVCacheManager` 序列上增量追加新一轮增量 token（复用历史 KV，不能每轮清空重算整段历史！）。
4. **Phase 4 Gate 硬门槛**：
   - 新增 `tools/tokenizer_cases.py`（支持 `--check`，退出码 `0` 表示通过，`scripts/audit.ps1` 会自动调用）：构造 **≥ 1000 条**高难度用例（中英混排、C++/Python 多行缩进代码、`\r\n` 与 `\n`、多位数与浮点数、大小写英文缩写、4 字节 Emoji、连续尾随/前导空格、内嵌 `<|im_start|>` 特殊 token、长段落），C++ 端 `encode` 结果与 HuggingFace `AutoTokenizer(..., add_special_tokens=False)` 达到 **`100.0%`（1000+/1000+ 零误差）完全一致**，且 `decode` 往返无损！

---

## 四、给执行方的下一步指令

> 恭喜 Phase 0 / 2 / 3 核心门禁通过（独立盲测 FP32 与 INT8 均 32/32 对齐 HF）！请先阅读 `docs/reviews/review-1.md`。
> 接下来进入 **Phase 4（真 Byte-Level BPE Tokenizer + 流式对话 CLI）**，并**同步修掉审核压力测试抓出的 2 个必修缺陷**：
> 1. **修 Bug B1 & B2**：给 `ArenaAllocator` 增加 `mark()/restore()` + RAII `ArenaScope` 回收单次算子草稿内存（解决 INT8 在 `M=150` 时 Arena OOM）；给 `LlamaModel::forward_prefill` 增加 Chunked Prefill（解决 `M=600` 超 512 上限 OOM），并在 `tests/test_all.cpp` 补充跨 chunk（`M > 512`）FP32 & INT8 回归单测。顺便检查 `test_quantization_q8_0` 的余弦相似度门限能否从 `0.998` 收紧至 ROADMAP 要求的 `0.999`。
> 2. **完成 Phase 4**：从 `.minf v2` 直接加载 vocab / merges / special_tokens，纯 C++ 手写 Qwen2 完整分词流水线（Special Tokens 直通 → NFC → 手写 UTF-8 7 分支预切分 → Byte-Level BPE 合并 → 防半截 UTF-8 乱码的流式解码），绝不用 `std::regex` 或第三方库。
> 3. **CLI 升级**：支持 `--chat`（ChatML 模板、EOS `151645/151643` 自动停机、流式吐字、多轮对话增量复用 PagedKVCache）。Windows 控制台输出注意设置 `SetConsoleOutputCP(CP_UTF8)` 防止中文乱码。
> 4. **验收门禁**：编写 `tools/tokenizer_cases.py --check`，覆盖 ≥ 1000 条高难边界用例（含多空格缩进代码、Emoji、缩写、数字、特殊 token、`\r\n`），与 HF `AutoTokenizer` 必须 **100%（零差异）一致**。完成后运行 `scripts/audit.ps1 -Since review-1`，更新 `docs/PROGRESS.md`，提交并打 tag `phase-4`。在 Phase 5 之前依然不准向 README 写入未经冷缓存校验的性能数字。
