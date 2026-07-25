# 推测解码（Speculative Decoding）

> 核心文件：`python/sglang/srt/speculative/`

## 概述

推测解码是一种**加速推理**的技术：用一个轻量级"草稿模型"快速生成多个候选 token，然后用完整的目标模型并行验证这些 token 的正确性。如果验证通过，一次前向就生成了多个 token，实现端到端的加速。

## 原理

```
传统解码（逐 token 生成）：
Step 1: 目标模型 forward → token A
Step 2: 目标模型 forward → token B
Step 3: 目标模型 forward → token C
                              → 3 次 forward 生成 3 个 token

推测解码（批量验证）：
Step 1: 草稿模型快速生成 → [A, B, C, D, E]（5 个候选）
Step 2: 目标模型一次验证 → [✓, ✓, ✓, ✗, -] → 接受 3 个 token
                              → 1 次 forward 生成 3 个 token（加速 3x）
```

## 架构总览

```
speculative/
├── spec_registry.py              ← 推测算法注册表
├── base_spec_worker.py           ← BaseSpecWorker 抽象基类
├── eagle_worker_v2.py            ← Eagle 架构（主流方案）
├── dflash_worker_v2.py           ← DFlash 架构
├── ngram_worker.py               ← N-gram 推测
├── multi_layer_eagle_worker_v2.py← 多层 Eagle
├── frozen_kv_mtp_worker_v2.py    ← 冻结 KV MTP
├── standalone_worker_v2.py       ← 独立工作进程
├── dspark_components/            ← DSpark（决策驱动推测）
├── drafthttp/                    ← 远程草稿 HTTP 服务
├── decoupled_spec_io.py          ← 解耦推测 I/O
├── ragged_verify.py              ← 不规则验证
├── spec_info.py / spec_utils.py / draft_utils.py ← 共享工具
└── cpp_ngram/                    ← C++ N-gram 实现
```

## 推测方案对比

| 方案 | 草稿来源 | 优点 | 缺点 |
|------|---------|------|------|
| **Eagle** | 小型 Transformer | 高质量候选、高接受率 | 需要额外模型，显存开销大 |
| **DFlash** | 解耦 FlashAttention | 低延迟草稿 | 候选质量略低于 Eagle |
| **N-gram** | 输入文本的 n-gram 匹配 | 零额外模型、零显存 | 依赖文本模式 |
| **DSpark** | 决策树 + 小模型 | 自适应、高质量 | 实现最复杂 |
| **Frozen KV MTP** | 共享 KV Cache 的多 token 预测 | 无需额外模型 | 训练依赖强 |

### Eagle（`eagle_worker_v2.py`）

Eagle（Eagle-2/Eagle-3）是 SGLang 主推的推测解码方案，使用一个额外的轻量 Transformer 作为草稿模型：

```python
class EagleWorker:
    def draft_generate(self, hidden_states):
        # 使用 Eagle 草稿模型快速生成候选 token
        for _ in range(spec_steps):
            draft_logits = self.eagle_model(hidden_states)
            draft_token = sample(draft_logits)
            candidates.append(draft_token)
        return candidates

    def verify(self, candidates, target_model):
        # 目标模型并行验证所有候选 token
        target_logits = target_model(candidates)
        # 确定接受哪些 token
        accepted = rejection_sampling(candidates, target_logits)
        return accepted
```

**Eagle 关键组件：**
- `EagleDraftInput` / `EagleVerifyInput`：草稿和验证阶段的输入封装
- `EAGLEDraftCudaGraphRunner`：草稿模型的 CUDA Graph 加速
- 多层变体（`multi_layer_eagle_worker_v2.py`）支持更深层的草稿模型

### DFlash（`dflash_worker_v2.py`）

DFlash 使用解耦的 FlashAttention 作为草稿，不依赖额外模型：

```python
class DFlashWorker:
    def draft_generate(self, ...):
        # 基于解耦注意力的快速草稿生成
        # 计算量远小于完整 Transformer forward
        ...
```

### N-gram（`ngram_worker.py`）

基于已有文本的 n-gram 频率统计生成草稿：

```python
class NGramWorker:
    def __init__(self):
        self.corpus = NgramCorpus()   # C++ 实现的 n-gram 语料库

    def draft_generate(self, context):
        # 从语料库中查找最匹配的 n-gram 续写
        candidates = self.corpus.lookup(context)
        return candidates
```

### DSpark（`dspark_components/`）

DSpark（Decision-driven Speculative Parallelism）是最复杂的推测方案：

```python
class DSparkWorker:
    def __init__(self):
        self.planner = DSparkVerifyPlanner()
        self.proposer = DraftBlockProposer()
        self.verifier = TargetVerifyExecutor()
        self.observers = DsparkStepObservers()

    def speculate(self, context):
        # 1. 规划：决定推测策略
        plan = self.planner.plan(context)
        # 2. 提议：生成候选块
        blocks = self.proposer.propose(context, plan)
        # 3. 验证：目标模型验证
        accepted = self.verifier.verify(blocks)
        # 4. 学习：记录接受率，自适应调整
        self.observers.record(accepted)
        return accepted
```

## 注册与扩展

通过 `spec_registry.py` 中的 `CustomSpecAlgo` 注册新算法：

```python
@CustomSpecAlgo.register("my_algo")
class MySpecWorker(BaseSpecWorker):
    ...
```

## 自适应推测

`AdaptiveSpeculativeParams` / `AdaptiveController` 根据运行时的接受率动态调整推测参数：

- 如果接受率高 → 增加推测步数
- 如果接受率低 → 减少推测步数
- 持续监控目标模型的验证结果

## 推测解码的通信开销分析

推测解码的通信开销来源于其独特的"草稿生成 → 批量验证"两阶段工作流。与常规解码相比，推测解码在目标模型的每次验证中引入了额外的通信量。

### 通信量模型

```
常规解码（每步）：
  Target model forward × 1
  → TP all-reduce × n_layers × 2     ← 每层一次前向+一次反向传播（推理只需前向）
  → Logits all-gather × 1

推测解码（每步）：
  Draft model forward × spec_steps     ← 草稿模型（可能在不同设备上）
  + Target model forward × 1           ← 批量验证（多个候选 token 一起）
  → TP all-reduce × n_layers × 2
  → Logits all-gather × 1
```

**关键差异**：推测解码不减少通信步数，而是在**同等通信量下获得更多 token**。

### 通信开销的主要来源

| 开销类型 | 原因 | 典型影响 |
|---------|------|---------|
| **额外 target all-reduce** | 验证阶段需要加长序列送入 target 模型（候选 token 数 = spec_steps + 1） | 序列长度变为 (1 + spec_steps)，通信量同比增加 |
| **草稿模型通信** | 草稿模型使用独立 TP 组时，引入额外的 all-reduce | 每步额外 ~5-50 µs |
| **草稿→验证切换** | 草稿输出需传入 target 模型，跨模型数据传输 | 若在不同 GPU 则有 PCIe 延迟 |
| **推测拒绝惩罚** | 拒绝的 token 浪费了验证阶段的所有通信开销 | 接受率 80% 时有效通信效率降低 20% |
| **远程草稿延迟** | HTTP 草稿服务需网络往返 | 增加毫秒级延迟（仅 `drafthttp`） |

### 草稿模型的通信模式

| 草稿方案 | 通信模式 | 额外通信量 | 通信关键点 |
|---------|---------|-----------|-----------|
| **Eagle (同进程)** | 目标模型 TP 组复用 | 无额外 all-reduce | Eagle 模型在目标模型所在 GPU 上运行，共享 TP 组 |
| **Eagle (独立 GPU)** | 独立 TP all-reduce | 草稿 all-reduce × spec_steps | 草稿 GPU 需将 hidden_states 传到 target GPU |
| **DFlash** | 解耦注意力，零额外通信 | 无 | 基于目标模型已有的注意力结果 |
| **N-gram** | 纯 CPU 计算，无通信 | 无 | 无 GPU 间通信 |
| **DSpark** | 同上（模型内部） | 同 Eagle | 决策驱动的规划→提议→验证流程 |
| **远程草稿 HTTP** | HTTP 网络传输 | 序列化+网络往返 | 每次草稿需 HTTP 请求/响应 |

### Prefill 与 Decode 阶段的对比

| 维度 | Prefill | Decode |
|------|---------|--------|
| 推测解码适用性 | **通常不适用**（Prefill 本身已并行处理所有 token） | **核心场景**（逐 token 生成耗时多） |
| 通信影响 | 无（推测解码仅用于 Decode 阶段） | 增加验证序列长度，通信量 O(spec_steps) |
| 接受率影响 | N/A | 低接受率时额外通信成为纯开销 |
| CUDA Graph 加速 | 无影响 | 草稿和验证阶段均可使用 CUDA Graph，减少内核启动开销 |

### SGLang 对推测解码通信开销的优化

| 优化手段 | 原理 |
|---------|------|
| **同进程草稿模型** | Eagle 草稿与目标模型在同 TP 组内执行，复用已有的 all-reduce 通信 |
| **CUDA Graph 加速** | 将草稿生成和验证的 CUDA 内核序列编译为 Graph，减少启动开销 |
| **自适应推测步数** | 根据实时接受率动态调整 spec_steps，避免低接受率时浪费通信带宽 |
| **批量验证** | 将多个候选 token 合并为一次 target forward，分摊通信开销 |
| **不规则验证 (Ragged Verify)** | 对变长候选块采用不规则的验证策略，减少不必要的填充 |

## 学习产出

- 理解推测解码的核心原理：草稿生成 → 批量验证 → 接受/拒绝
- 掌握五种推测方案（Eagle/DFlash/N-gram/DSpark/Frozen KV）的对比
- 理解 Eagle 草稿模型的架构和 CUDA Graph 加速
- 了解自适应推测的参数调整策略
- 了解推测解码的注册和扩展机制
