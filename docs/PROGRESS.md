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
