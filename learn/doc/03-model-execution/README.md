# 阶段三：模型执行与推理核心

> 目标：深入理解模型加载、层实现、模型前向传播、采样和约束解码的完整推理链路。

## 目录

1. [模型加载（Model Loading）](01-model-loading.md)
2. [模型目录与实现（Models）](02-models.md)
3. [层实现（Layers）](03-layers.md)
4. [模型执行器（Model Executor）](04-model-executor.md)
5. [采样（Sampling）](05-sampling.md)
6. [约束解码（Constrained Decoding）](06-constrained-decoding.md)
7. [编译优化（Compilation）](07-compilation.md)
8. [多模态支持（Multimodal）](08-multimodal.md)
9. [权重同步（Weight Sync）](09-weight-sync.md)
10. [JIT Kernel](10-jit-kernel.md)

## 模型执行管道概览

阶段二分析了从 HTTP 请求到 Scheduler 调度再到 TP Worker 的完整路径。阶段三则聚焦于 TP Worker 内部的**模型执行子管道**——即从 `ForwardBatch` 到最终输出 token 的 GPU 侧计算流程：

```
Scheduler (CPU) → ScheduleBatch
    │
    ▼
ModelRunner (GPU orchestrator)
    │
    ├─ 1. 构建 ForwardBatch ─────────── forward_batch_info.py
    │      (input_ids, positions, kv_indices, attention_mask...)
    │
    ├─ 2. layer_setup 解析 PP 层归属 ── model_runner_components/layer_setup.py
    │
    ├─ 3. 模型 forward ──────────────── models/llama.py (以 LLaMA 为例)
    │      │
    │      ├── VocabParallelEmbedding  ── layers/vocab_parallel_embedding.py
    │      ├── DecoderLayer × N
    │      │    ├── Attention (RadixAttention)
    │      │    │    └── 后端调度: FlashInfer / FlashAttention / Triton ...
    │      │    └── MLP (或 MoE)
    │      └── Final RMSNorm + LM Head
    │
    ├─ 4. LogitsProcessor ────────────── layers/logits_processor.py
    │      (softcapping, scaling, TP all-gather)
    │
    ├─ 5. Sampler ────────────────────── layers/sampler.py + sampling/
    │      (grammar masking → penalties → top-k/top-p/min-p → 采样)
    │
    └─ 6. LogitsProcessorOutput ───────→ Scheduler (新 token)
```

## 核心文件一览

| 组件 | 关键文件 | 行数估算 | 说明 |
|------|---------|---------|------|
| 模型加载 | `model_loader/` | ~3k | 权重加载、Checkpoint 引擎适配 |
| 模型实现 | `models/llama.py` | ~900 | 标准 Transformer 模板 |
| 层库 | `layers/` | ~300+ 文件 | 神经网络层核心库 |
| 注意力后端 | `layers/attention/` | 15+ 后端 | RadixAttention 分发 |
| 模型执行器 | `model_executor/model_runner.py` | ~73k | **核心编排器** |
| 采样 | `layers/sampler.py` + `sampling/` | ~2k | 采样策略与惩罚 |
| 约束解码 | `constrained/` | ~10 文件 | 结构化输出 |
| 编译优化 | `compilation/` | ~15 文件 | torch.compile 集成 |
| 多模态 | `multimodal/` | ~20+ 文件 | 图像/音频处理 |
| 权重同步 | `weight_sync/` | ~2 文件 | 多设备权重同步 |
| JIT 内核 | `jit_kernel/` | ~200+ .cuh | 运行时编译 CUDA 内核 |

## 推荐学习路径

1. **先读 `models/llama.py`** — 理解标准 Transformer 在 SGLang 中的实现模板
2. **再读 `layers/` 基础层** — linear、layernorm、activation、vocab_parallel_embedding
3. **深入 `attention/`** — 理解 RadixAttention 如何调度到不同后端
4. **理解 `model_runner.py`** — 整个模型执行的编排中心
5. **最后读量化、MoE、Sampling、约束解码等高级特性**

## 与阶段二的关联

阶段二（SRT 核心）解释了请求如何在 `TokenizerManager → Scheduler → TP Worker` 之间流转。阶段三则深入到 TP Worker 内部，完整解析 GPU 上的模型执行链路。

```
阶段二: HTTP → TokenizerManager → Scheduler → TP Worker
                                                     │
阶段三:                                       ModelRunner
                                                  ↓
                                          模型 forward (layers/models)
                                                  ↓
                                          LogitsProcessor → Sampler
                                                  ↓
                                           新 token → Scheduler
```
