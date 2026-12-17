# Mini-Infer 推进进度记录（PROGRESS）

> 本文件按 `docs/ROADMAP.md` 规范记录每个阶段的完成情况、Gate 验证命令与实测输出、`scripts/audit.ps1` 审核汇总表、已知问题与下一步计划。

---

## Phase 0 — 骨架能编译 + 清理未验证声明 + 首次提交

- **完成内容**：
  1. 初始化 git 仓库，完善 `.gitignore`（排除 `build/`、`models/`、`tests/golden_hf/`、`*.safetensors`）。
  2. 在 `CMakeLists.txt` 非 MSVC 编译选项中加入 `-Wa,-muse-unaligned-vector-move`，规避 MinGW Win64 栈未 32 字节对齐引发的 `__m256` 溢出崩溃风险。
  3. 清理 `README.md` 与 `docs/ARCHITECTURE_AND_INTERVIEW.md` 中对真实模型的未验证声明，将现有 benchmark 明确标注为"合成权重，仅用于内核对比"，暂停新增性能数字直至 Phase 3/5 通过。
  4. 建立 `docs/PROGRESS.md` 并完成首次提交与 `phase-0` tag。
- **已知问题（待后续阶段解决）**：
  - `.minf` 当前为 v1，缺少 Qwen2 所需的 `q_proj/k_proj/v_proj` bias 与张量目录（Phase 2 解决）。
  - RoPE 每次前向动态计算 `pow/cos/sin`（Phase 2 改为预计算缓存表）。
  - Tokenizer 当前为贪心最长匹配占位实现（Phase 4 替换为 byte-level BPE）。
  - `Sampler::sample` 仍存在单步 `std::vector` 分配（Phase 5 消除并加 `operator new` 计数证明）。
- **下一步**：执行 Phase 2（`.minf` v2 张量目录 + QKV bias + RoPE 预计算表 + `export_hf.py` 升级 + 下载真实模型并验证 CRC32）。

### Phase 0 `scripts/audit.ps1` 汇总表

```text
Check                Status Detail
-----                ------ ------
git.history          PASS   1 commits, phase tags: phase-0
git.worktree         PASS   clean
cmake.sources        PASS   13 sources all present
build.configure      PASS   ok
build.compile        PASS   ok, 0 warning lines
tests.unit           PASS   exit 0 (5/5 test suites passed)
golden.hf            TODO   tools/compare_golden.py not present (Phase 3 gate)
golden.tokenizer     TODO   tools/tokenizer_cases.py not present (Phase 4 gate)
claims.unverified    PASS   claims consistent with golden status
bench.synthetic      WARN   2 benchmark sites use synthetic weights
zero-alloc.static    WARN   32 heap-alloc sites in hot dirs (must be outside decode loop)
simd.silent-fallback WARN   1 calls to *_naive inside SIMD files
code.todo            INFO   0 TODO/FIXME/stub markers
docs.progress        PASS   updated 0.0 h ago
```

---

## Phase 2 — 权重格式 v2（张量目录 + QKV bias + RoPE 缓存）与转换器

- **完成内容**：
  1. 将 [minf_format.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/minf_format.h) 升级至 `.minf v2`：新增 128 字节 `MinfTensorEntry` 张量目录、64 字节对齐校验及 IEEE CRC32 校验。
  2. 在 [llama_model.cpp](file:///d:/Antigravity%20IDE/Code/mini-infer/src/model/llama_model.cpp) 实现 v1/v2 双格式兼容加载、按张量名绑定、**`q_proj/k_proj/v_proj` bias** 前向注入（RoPE 之前）、`double` 精度预计算 RoPE `cos/sin` 缓存表（[kernels.h](file:///d:/Antigravity%20IDE/Code/mini-infer/include/mini_infer/kernels.h) `rope_apply_cached`），并支持 `--inspect` 与 `--dump`。
  3. 升级 [export_hf.py](file:///d:/Antigravity%20IDE/Code/mini-infer/tools/export_hf.py) 支持 `bfloat16 -> float32` 转换、导出 `q/k/v bias` 与词表/merges/special_tokens 块及 JSON 清单。
  4. 新增单测 `test_minf_v2_and_qkv_bias`（`6/6` 测试套件全部通过）。
- **Phase 2 Gate 实测证据**：
  - 导出目标模型（`dim=896, hidden=4864, layers=24, heads=14/2, vocab=151936, tie=1, flags=0x3`）共 `1,980,276,032 bytes`（`293` 个张量，含 QKV bias）。
  - 执行 `.\build\mini_infer_cli.exe --model <exported-v2.minf> --inspect`：`Checksums verified: 293/293`，全部 64B 对齐且 CRC32 一致。
- **下一步**：执行 Phase 3（编写 `tools/dump_reference.py` 与 `tools/compare_golden.py`，逐层对齐 HF FP32 隐状态与 32-token greedy 输出）。

### Phase 2 `scripts/audit.ps1` 汇总表

```text
Check                Status Detail
-----                ------ ------
git.history          PASS   3 commits, phase tags: phase-0,phase-2
git.worktree         PASS   clean (updated after commit)
cmake.sources        PASS   13 sources all present
build.configure      PASS   ok
build.compile        PASS   ok, 0 warning lines
tests.unit           PASS   exit 0 (6/6 test suites passed)
golden.hf            TODO   tools/compare_golden.py not present (Phase 3 gate)
golden.tokenizer     TODO   tools/tokenizer_cases.py not present (Phase 4 gate)
claims.unverified    PASS   claims consistent with golden status
bench.synthetic      WARN   2 benchmark sites use synthetic weights
zero-alloc.static    WARN   37 heap-alloc sites in hot dirs (must be outside decode loop)
simd.silent-fallback WARN   1 calls to *_naive inside SIMD files
code.todo            INFO   0 TODO/FIXME/stub markers
docs.progress        PASS   updated 0.0 h ago
tests.integrity      PASS   removed assertions: 0, tolerance lines changed: 4, deleted test files: 0
```

---

## Phase 3 — 真实模型 FP32 逐层对齐 HuggingFace（Golden Gate）

- **完成内容**：
  1. 新增 [dump_reference.py](file:///d:/Antigravity%20IDE/Code/mini-infer/tools/dump_reference.py)：加载 `Qwen2.5-0.5B-Instruct`（FP32 CPU），对固定中文对话提示词（16 tokens）导出 `embedding`、`layer_00..23`、`final_norm`、`logits` 以及 32 步 greedy 解码序列。
  2. 新增 [compare_golden.py](file:///d:/Antigravity%20IDE/Code/mini-infer/tools/compare_golden.py)：自动调用 `mini_infer_cli`（`--backend avx2 --temp 0 --dump`），逐层核验相对误差与 32-token greedy 一致性。
- **Phase 3 Gate 实测证据**：
  - 全部 26 个张量（`embedding`、`layer_00..23`、`final_norm`、`logits`）：
    - 最大 L2 相对误差：`3.838e-06`（远低于门槛 `< 1e-3`）
    - 最大单元素相对误差：`1.090e-05`（远低于门槛 `< 1e-3`）
    - `logits` 相对误差：`2.281e-06`，余弦相似度 `0.9999999`，Top-1 token `104564` 完全一致
  - Greedy 32-token 生成序列：**`32/32` 与 HuggingFace 完全一致**，解码输出：`'计算机是一种能够执行指令的电子设备。<|im_end|>...'`
- **下一步**：推进 Phase 4（实现 byte-level BPE Tokenizer，包含 GPT-2 byte↔unicode 映射、merges 合并、Qwen2 预切分正则规则，并通过 `tokenizer_cases.py` 1000+ 用例校验）。

### Phase 3 `scripts/audit.ps1` 汇总表

```text
Check                Status Detail
-----                ------ ------
git.history          PASS   5 commits, phase tags: phase-0,phase-2,phase-3
git.worktree         PASS   clean
cmake.sources        PASS   13 sources all present
build.configure      PASS   ok
build.compile        PASS   ok, 0 warning lines
tests.unit           PASS   exit 0 (6/6 test suites passed)
golden.hf            PASS   exit 0, see build\audit\golden.log
golden.tokenizer     TODO   tools/tokenizer_cases.py not present (Phase 4 gate)
claims.unverified    PASS   claims consistent with golden status
bench.synthetic      WARN   2 benchmark sites use synthetic weights
zero-alloc.static    WARN   37 heap-alloc sites in hot dirs (must be outside decode loop)
simd.silent-fallback WARN   1 calls to *_naive inside SIMD files
code.todo            INFO   0 TODO/FIXME/stub markers
docs.progress        PASS   updated 0.0 h ago
tests.integrity      PASS   removed assertions: 0, tolerance lines changed: 0, deleted test files: 0
```
