# Mini-Infer 总体规划（ROADMAP）

> 本文件是项目的"宪法"：执行方（写代码的对话）按阶段推进，审核方（规划对话）按每个阶段的 **Gate（验收门）** 逐项核验。
> 没有 Gate 证据（命令 + 输出数字）的阶段，一律视为**未完成**。

---

## 0. 一句话定位（写在简历最上面）

**Mini-Infer：纯 C++20 从零实现的大模型推理引擎。** 直接读取 **Qwen2.5-0.5B-Instruct 的真实权重**，输出 logits 与 HuggingFace transformers 逐层对齐；实现了 **PagedAttention 分页 KV Cache + Continuous Batching 调度**、**Q8_0/Q4_0 分组量化 + AVX2/FMA SIMD + OpenMP** 计算核，decode 循环**零堆分配**；可选补一版 **CUDA 后端**（RTX 4050）。

北极星指标（项目成立的前提）：**真实模型 + 与 HF 对齐 + 能对话吐字**。合成随机权重跑出来的数字，不能写进简历。

---

## 1. 硬性技术决策

| 项 | 决策 | 理由 |
|---|---|---|
| 主目标模型 | **Qwen2.5-0.5B-Instruct** | FP32 约 2GB，16GB 内存装得下；结构 = Llama + QKV bias，改动最小；不用申请 HF 访问权限 |
| 备选模型 | Llama-3.2-1B（加分项） | 需要实现 llama3 RoPE scaling（factor=32），要在 HF 申请访问 |
| 运行时 | 纯 C++20，零第三方依赖 | 简历卖点 |
| 离线工具 | Python（只用于权重转换、生成 golden 参考） | 运行时不能依赖 Python |
| 编译链 | MinGW g++ 14 + Ninja（主），MSVC 2022（兼容性编译） | 本机已有 |
| CPU | i5-13500HX：6P + 8E，AVX2/FMA，**无 AVX-512** | 只写 AVX2 路径；注意大小核调度 |
| GPU | RTX 4050 Laptop 6GB（sm_89） | Phase 7 CUDA 在本机完成，无需租卡 |

### Qwen2.5-0.5B-Instruct 关键参数（实现时逐项核对）

```
hidden_size=896  intermediate_size=4864  num_hidden_layers=24
num_attention_heads=14  num_key_value_heads=2  head_dim=64   (GQA, kv_mul=7)
vocab_size=151936  rope_theta=1000000.0  rms_norm_eps=1e-6
tie_word_embeddings=true   q_proj/k_proj/v_proj 有 bias；o_proj、MLP 无 bias
RoPE 风格：rotate_half（前半/后半配对，NeoX 风格），不是交错配对
eos: <|im_end|>=151645, <|endoftext|>=151643；无 BOS
chat 模板：<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n
```

---

## 2. 架构与目录

```
mini-infer/
├── include/mini_infer/      公共头文件
├── src/
│   ├── core/                memory(Arena/对齐分配)、mmap、计时器、分配计数器
│   ├── ops/                 naive_kernels / avx2_kernels / quant_kernels(q8_0, q4_0)
│   ├── kv_cache/            paged_kv_cache（块池、页表、引用计数、CoW、paged attention）
│   ├── model/               qwen2_model：权重绑定、prefill、batched decode
│   ├── engine/              tokenizer(byte-level BPE)、sampler、scheduler(continuous batching)、engine API
│   ├── cli/                 main.cpp：generate / chat / bench 子命令
│   └── cuda/                （Phase 7 可选）
├── tools/                   convert_hf_to_minf.py, dump_reference.py, compare_golden.py, tokenizer_cases.py
├── tests/                   单元测试 + golden 端到端测试
├── benchmarks/              bench_kernels / bench_engine，输出 JSON
├── scripts/audit.ps1        一键审核脚本（构建 + 测试 + golden + 红线检查）
└── docs/                    ROADMAP.md, PROGRESS.md, DESIGN.md, BENCHMARK.md, reviews/
```

```mermaid
flowchart LR
    HF["HF safetensors + tokenizer.json"] -->|"tools/convert_hf_to_minf.py"| MINF[".minf 文件（头 + 张量目录 + 词表/merges + 权重）"]
    MINF -->|"mmap 零拷贝"| W["权重视图 / 加载时量化 Q8_0"]
    REQ["请求（文本）"] --> TOK["BPE Tokenizer"] --> SCH["Scheduler：waiting / running 队列"]
    SCH -->|"每步选一批序列"| FWD["Qwen2 Forward：RMSNorm→QKV(+bias)→RoPE→PagedAttn→O→SwiGLU MLP"]
    W --> FWD
    KV["PagedKVCache：块池 + 页表 + CoW"] <--> FWD
    FWD --> LOG["logits"] --> SMP["Sampler：temp / top-k / top-p"] --> SCH
    SCH -->|"EOS / max_tokens"| OUT["流式输出"]
```

---

## 3. 阶段计划与验收门（Gate）

每个阶段结束时：一次（或多次）commit，打 tag `phase-N`，并在 `docs/PROGRESS.md` 写明**证据**（命令 + 输出数字）。

### Phase 0 — 骨架能编译（立即）
- CMakeLists 里引用的文件全部存在（可以先放 stub），`git` 首次提交。
- MinGW + AVX2 加上 `-Wa,-muse-unaligned-vector-move`（GCC 在 Win64 上不保证 32 字节栈对齐，溢出 `__m256` 时可能段错误）。
- **Gate**：`scripts/audit.ps1` 构建通过，0 error；`mini_infer_tests` 能运行且返回 0。

### Phase 1 — 计算核正确性
- naive vs AVX2 vs Q8 全部有单测；随机形状，**必须包含非 8/32 整数倍的维度**。
- RoPE 改为预计算 cos/sin 表 `[max_seq, head_dim/2]`。
- **Gate**：FP32 AVX2 与 naive 的最大相对误差 < 1e-4；Q8 gemv 与 FP32 的余弦相似度 > 0.999；量化值允许 ±1 误差（`lround` 与 `cvtps` 舍入方式不同）。附 `bench_kernels` 的 GFLOPS / GB/s 表。

### Phase 2 — 权重格式 v2 + 转换器
- `.minf` v2：在固定头后面加**张量目录**（name, dtype, ndim, shape, offset, nbytes），不再依赖隐式顺序；包含 **q/k/v bias**、词表 + BPE merges + 特殊 token。
- 所有张量 64 字节对齐，便于 mmap 后直接 SIMD 读取。
- **Gate**：C++ 加载器枚举所有张量，逐个 checksum 与 Python 侧一致；文件大小与张量总和吻合。

### Phase 3 — FP32 单序列正确性（**最关键的里程碑**）
- `tools/dump_reference.py`：固定 prompt token ids，用 HF 跑一遍，保存 embedding、每层输出 hidden、最终 logits（.npy 或 raw bin）。
- C++ 端提供 `--dump` 模式输出同样的中间结果，`compare_golden.py` 逐层比对。
- **Gate**：每层 hidden 最大相对误差 < 1e-3；最终 logits top-1 一致；**greedy 生成 32 个 token 与 HF 完全一致**。

### Phase 4 — 真 Tokenizer + 能对话
- Byte-level BPE：GPT-2 byte↔unicode 映射、按 merges rank 合并、手写 Qwen2 的预切分（等价于其 regex：英文缩写、字母串、单个数字、标点、空白规则）、特殊 token 直通。
- Chat 模板、EOS 停止、流式输出。
- **Gate**：`tools/tokenizer_cases.py` 生成 ≥1000 条用例（中英混合、emoji、代码、数字、连续空格/换行），C++ encode 的 token ids 与 HF **100% 一致**，decode 往返一致。CLI `chat` 能用中文正常对话（录 GIF）。

### Phase 5 — 单序列性能
- AVX2 + OpenMP 全链路；Q8_0 权重（加载时量化或离线量化），可选 Q4_0。
- **decode 零堆分配**：所有临时缓冲来自 Arena；测试里重载全局 `operator new` 计数，**decode 循环中计数必须 = 0**（这是"零动态分配"这条简历描述的硬证据）。
- Sampler 去掉每 token 的 `std::vector` 分配和全量排序（151936 个词，每步约 1.2MB 分配）。
- 大小核调优：测 `OMP_NUM_THREADS` = 6/12/14/20，以及 static 与 dynamic/guided 调度。
- **Gate**：`bench_engine` 输出 JSON（prompt 长度、生成长度、线程数、预热次数都固定）：FP32-naive / FP32-AVX2 / Q8-AVX2 三档的 prefill & decode tok/s；**同模型、同量化、同线程数下和 llama.cpp 对比**（如实记录比值，达到 llama.cpp 的 50% 以上就很有说服力）。
- 量化质量：Q8 与 FP32 在一段固定文本上的困惑度（PPL）差 < 1%。

### Phase 6 — PagedAttention + Continuous Batching（**系统设计的亮点**）
- Scheduler：waiting / running / (swapped) 三个队列；每步按空闲块数决定接纳新请求；块不足时**抢占**（重算策略）。
- **Batched decode**：B 个序列的线性层合并成一次 GEMM（每步只读一遍权重 → 吞吐随 B 近似线性增长，这是 continuous batching 的意义所在）；attention 按各自页表分别计算。
- 前缀共享：同一 system prompt 的请求通过 `fork_sequence` 共享块，CoW 写时复制。
- **Gate**：
  1. 正确性：N 个并发请求（greedy）的输出与逐个串行运行**逐 token 一致**；
  2. 吞吐曲线：B = 1/2/4/8/16 时的总 tok/s；
  3. 显存（内存）利用率：Paged 方式与"按 max_seq_len 连续预分配"方式的对比（同负载下可容纳的并发数）；
  4. 前缀共享节省的块数。

### Phase 7 — CUDA 后端（可选加分）
- Q8 gemv/gemm kernel、paged attention kernel、RMSNorm/RoPE/SwiGLU 融合；KV 块池放显存。
- **Gate**：同一套 golden 测试在 GPU 上通过；记录 decode tok/s 与 CPU 对比。

### Phase 8 — 包装
- README：架构图、关键设计决策、benchmark 图表、demo GIF、复现命令。
- `docs/DESIGN.md`：KV 布局、调度策略、量化格式、内存规划。
- 简历条目与面试问答清单。

---

## 4. 协作契约（执行方必须遵守）

1. **按阶段推进**，不要跳过 Phase 3 去做性能或 batching。
2. 每个阶段：commit 信息以 `phase-N:` 开头，完成后打 tag `phase-N`。
3. 每次停下来前更新 `docs/PROGRESS.md`：做了什么 / Gate 命令与输出 / 已知问题 / 下一步。
4. **禁止**：放宽已有测试的容差、删除或跳过测试、用合成权重的结果冒充真实模型、AVX2 路径悄悄回退到 naive、benchmark 不同配置之间不对齐。
5. 若必须偏离本计划（换模型、改格式），先在 PROGRESS.md 写明原因。

## 5. 审核流程（审核方执行）

1. 运行 `powershell -ExecutionPolicy Bypass -File scripts/audit.ps1`：git 状态、缺失源文件、构建、单测、golden、红线扫描。
2. `git diff review-<N-1>..HEAD`：重点看测试容差、被删掉的测试、Gate 声明与实际输出是否一致。
3. 对照本文件的 Gate 逐条打勾，写 `docs/reviews/review-N.md`，打 tag `review-N`。
4. 产出一段"给执行方的下一步指令"，由用户转发。

## 6. 简历条目草稿（已回填真实实测数据；完整三版简历见 [ARCHITECTURE_AND_INTERVIEW.md](ARCHITECTURE_AND_INTERVIEW.md)）

- 使用 C++20 从零实现 LLM 推理引擎，可直接加载 Qwen2.5-0.5B-Instruct 真实权重（`.minf v2` `mmap` 零拷贝），手写 byte-level BPE 分词器（`1,758/1,758` 与 HF 零误差对齐），全 26 层 logits/hidden 与 HuggingFace 逐层最大 L2 相对误差 **`6.08e-6`**，32 步 greedy 输出 **`32/32`** 逐 token 一致。
- 实现 PagedAttention 分页 KV Cache（6 维块池 + 页表 + 引用计数 + 尾块 CoW 前缀共享）与 Continuous Batching 调度器（接纳/抢占重算 + `forward_batch_decode`），固定 `64 MB` KV 池并发容量提升 **`16.0x`**（物理利用率守恒 `<= 1.0`），`B=8` Batched Decode 满血吞吐达 **`238.00 tok/s`（`4.70x` vs 串行 GEMV）**，相对 Batched Static 吞吐提升 **`1.48x~2.51x`**，`180`-token 共享前缀净节省 **`73.08%`** 峰值 KV 内存（`104 -> 28` 块）并加速 TTFT **`10.11x`**。
- 实现 `Q8_0` 分组对称量化与 AVX2 `maddubs` 整数点积核 + OpenMP `nb` 外层 L1 复用分块及融合算子，权重内存降低 **`3.55x`**（`1,884.59 MB -> 530.24 MB`，PPL 差 **`0.7893%`**），decode 速度 **`54.48 tok/s`**（为 FP32 朴素实现的 **`20.22x`**），同配置对比 `llama.cpp (b13418)` 单线程反超 **`1.23x`**、`t=4` 达 **`75.7%~91.3%`**、`t=20` Prefill 达 **`86.8%`**；`ArenaScope` + 最小堆 `Sampler` 经全局 `operator new` 钩子实测 **64 步 decode 严格 `0` 堆分配**。
- （Phase 7 可选扩展）CUDA 后端：Q8 GEMV 与 paged attention kernel。
