# 模型目录与实现（Models）

> 核心文件：`python/sglang/srt/models/`（约 200+ 模型文件）

## 概述

`models/` 目录是 SGLang 中所有模型架构的具体实现。每个模型架构对应一个文件（如 `llama.py`、`qwen2.py`），定义了完整的 `nn.Module` 网络结构。模型文件遵循统一的模板模式，并在启动时通过 `ModelRegistry` 自动注册。

## 自动注册机制：ModelRegistry

位于 `models/registry.py`，是模型发现的中央注册表：

```python
# 启动时扫描所有模型文件
def import_model_classes(package_name: str):
    for module in pkgutil.iter_modules(package.__path__):
        if hasattr(module, "EntryClass"):
            for cls in module.EntryClass:
                model_arch_name_to_cls[cls.__name__] = cls
```

每个模型文件末尾定义 `EntryClass` 列表，列出该文件支持的所有架构名称：

```python
# llama.py 末尾
EntryClass = [
    LlamaForCausalLM,        # 标准 LLaMA
    Phi3ForCausalLM,         # Phi-3 也复用 LLaMA 架构
    InternLM3ForCausalLM,    # InternLM3
    IQuestCoderForCausalLM,  # IQuestCoder
]
```

解析流程：

```
HF config.architectures = ["LlamaForCausalLM"]
    → import_model_classes 注册 LlamaForCausalLM → LlamaForCausalLM class
    → get_model_architecture 在注册表中查找
    → 返回 (LlamaForCausalLM, "LlamaForCausalLM")
```

如果架构不在 SGLang 原生支持列表中，会回退到 **Transformers 后端**（`TransformersForCausalLM`）。

## 标准模型模板：以 LLaMA 为例

`llama.py` 是 SGLang 所有模型实现的标准模板，文件结构如下：

### 层次结构

```
LlamaForCausalLM                  ← 顶层，继承 nn.Module
├── LlamaModel                    ← Transformer 主体
│   ├── VocabParallelEmbedding    ← 词嵌入（仅在 PP rank 0）
│   ├── LlamaDecoderLayer × N     ← 解码器层
│   │   ├── input_layernorm       ← RMSNorm
│   │   ├── LlamaAttention        ← 自注意力
│   │   │   ├── QKVParallelLinear ← QKV 投影（TP 并行）
│   │   │   ├── RotaryEmbedding   ← RoPE 旋转位置编码
│   │   │   └── RadixAttention    ← 注意力分发（选择后端）
│   │   │   └── RowParallelLinear ← 输出投影（TP 并行）
│   │   ├── post_attention_layernorm ← RMSNorm
│   │   └── LlamaMLP              ← 前馈网络
│   │       ├── MergedColumnParallelLinear ← gate+up 融合投影
│   │       ├── SiluAndMul        ← SiLU 激活函数
│   │       └── RowParallelLinear ← 下投影
│   └── norm (RMSNorm)            ← 最终归一化（仅在 PP rank last）
├── lm_head (ParallelLMHead)      ← 语言模型头（词表投影）
└── LogitsProcessor               ← Logits 处理（softcapping、采样）
```

### 前向传播流程

```python
def forward(self, input_ids, positions, forward_batch):
    # 1. 嵌入
    hidden_states = self.model(input_ids, positions, forward_batch)
    #     ├── embed_tokens(input_ids)          [PP rank 0]
    #     └── PPProxyTensors 传递             [非 PP rank 0]
    #
    # 2. N 层 DecoderLayer
    #     for each layer:
    #       residual → input_layernorm → self_attn → post_attention_layernorm → mlp
    #
    # 3. 最终归一化                              [PP rank last]
    #     hidden_states = norm(hidden_states, residual)

    # 4. Logits 处理
    return self.logits_processor(input_ids, hidden_states, self.lm_head, forward_batch)
```

### QKV 融合与张量并行

`llama.py` 展示了如何在模型层中集成张量并行（TP）：

- **`QKVParallelLinear`**：将 Q/K/V 三个投影融合为一个并行线性层。在 TP 维度上，Q 头数按 `总头数 / TP 大小` 分割，KV 头同步分割
- **`MergedColumnParallelLinear`**：将 gate_proj 和 up_proj 融合。权重按列分割
- **`RowParallelLinear`**：输出投影，权重按行分割，结果在 TP 间 all-reduce

TP 的维度计算在 `LlamaAttention.__init__` 中：

```python
self.total_num_heads = num_heads
self.num_heads = self.total_num_heads // tp_size
self.total_num_kv_heads = num_kv_heads
# KV 头分割策略
if self.total_num_kv_heads >= tp_size:
    assert self.total_num_kv_heads % tp_size == 0
else:
    assert tp_size % self.total_num_kv_heads == 0
self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
```

### Pipeline Parallelism（PP）支持

模型加载时通过 `get_pp_indices()` 计算当前 PP rank 负责哪些层：

```python
self.layers, self.start_layer, self.end_layer = make_layers(
    num_hidden_layers,
    lambda idx: LlamaDecoderLayer(...),
    pp_rank=pp_group.rank_in_group,
    pp_size=pp_group.world_size,
)
```

- 非 PP rank 0 使用 `PPMissingLayer` 代替 `VocabParallelEmbedding`
- 非 PP rank last 使用 `PPProxyTensors` 传递中间状态
- PP rank 间的隐藏状态通过显式的 `pp_proxy_tensors` 参数传递

## 其他关键模型变体

### DeepSeek 系列（MLA 注意力）

`deepseek.py` / `deepseek_v2.py` / `deepseek_v4.py` 实现了 **Multi-head Latent Attention（MLA）**，这是 DeepSeek 的核心创新：

- 将 KV 投影到低维潜空间，大幅减少 KV Cache 占用
- 使用解耦的 Q 和 RoPE 机制
- 需要自定义的注意力后端（`flashinfer_mla_backend`、`flashmla_backend` 等）
- 在权重加载后需要 `post_load_weights()` 做额外的张量衍生

### MoE 模型（Mixture-of-Experts）

如 DeepSeek、Mixtral 等模型使用 MoE 替代标准 MLP：

- 每个 MoE 层包含多个 "专家"（独立的 FFN）
- 路由网络（Router/gate）为每个 token 选择 top-k 专家
- 使用 `FusedMoE` 层（见 `layers/moe/`）
- 支持 Expert Parallelism（EP）分发

### 推测解码模型

`dflash.py` 和 `eagle3.py` 实现了推测解码的草稿模型，其架构与传统模型不同：

- 通常更小更浅的网络结构
- 与主模型共享部分层或嵌入
- 目标是以低成本生成可被主模型验证的候选 token

## 模型实现的关键约定

每个模型文件遵守以下约定：

| 约定 | 说明 |
|------|------|
| `EntryClass` 列表 | 文件末尾定义，列出支持的架构类名 |
| `forward()` 签名 | `(input_ids, positions, forward_batch, ...) → LogitsProcessorOutput` |
| `load_weights()` | 可选，自定义权重加载逻辑 |
| `_init_model()` | 可选，模型子类可重写以替换主干模型 |
| `Packed modules` | 通过 `stacked_params_mapping` 声明融合参数 |

## 模型文件速览

| 文件 | 架构 | 特点 |
|------|------|------|
| `llama.py` | LLaMA 系列基础模板 | 标准 Transformer，支持 TP/PP |
| `qwen2.py` / `qwen2_moe.py` | Qwen 系列 | Qwen2、Qwen2.5 系列 |
| `deepseek.py` | DeepSeek V1/V2 | MLA 注意力 |
| `deepseek_v2.py` | DeepSeek V2/V3 | MLA + MoE |
| `deepseek_v4.py` | DeepSeek V4 | MLA + DSA + 最新优化 |
| `mistral.py` | Mistral 系列 | Sliding Window Attention |
| `gemma2.py` / `gemma3.py` | Google Gemma | GeGLU + 特殊 RoPE |
| `commandr.py` | Cohere Command-R | 简单架构，适合入门 |
| `baichuan.py` | 百川系列 | 小参数量 |
| `dflash.py` | 推测解码 | 草稿模型 |

## 学习产出

- 理解 `ModelRegistry` 的自动注册机制和 `EntryClass` 的作用
- 掌握 LLaMA 模板的完整层次结构（从嵌入到 Logits）
- 理解 QKV 融合在张量并行下的分割策略
- 理解 Pipeline Parallelism 下层的分配和状态传递
- 了解 MLA、MoE、推测解码等特殊架构的差异
