# 层实现（Layers）

> 核心文件：`python/sglang/srt/layers/`（300+ 文件）

## 概述

`layers/` 是 SGLang **神经网络层的核心库**，包含了模型实现所需的所有基础构建模块。这里的每一层都是针对推理引擎特化的——支持张量并行、量化、多种注意力后端调度等。模型文件（如 `llama.py`）本质上是在**组合**这些层来构建完整的网络结构。

## 层架构总览

```
layers/
├── linear.py                     ← 张量并行线性层（核心）
├── activation.py                 ← 激活函数
├── layernorm.py                  ← 归一化层
├── vocab_parallel_embedding.py   ← 词表并行嵌入 + LM Head
├── radix_attention.py            ← RadixAttention（注意力调度中心）
├── radix_linear_attention.py     ← 线性注意力变体
├── dp_attention.py               ← 数据并行注意力
├── logits_processor.py           ← Logits 处理
├── logprob_processor.py          ← Logprob 处理
├── sampler.py                    ← 采样器
├── moe/                          ← MoE 层（FusedMoE）
├── attention/                    ← 注意力后端实现
│   ├── base_attn_backend.py      ← 抽象基类
│   ├── attention_registry.py     ← 后端注册表
│   ├── flashinfer_backend.py     ← FlashInfer 后端
│   ├── flashattention_backend.py ← FlashAttention 后端
│   ├── triton_backend.py         ← Triton 后端
│   ├── flashmla_backend.py       ← FlashMLA 后端
│   └── ... (15+ 后端)
├── rotary_embedding/             ← RoPE 旋转位置编码
├── quantization/                 ← 量化方案
└── cp/                           ← Context Parallelism
```

## 核心层详解

### 1. 张量并行线性层（`linear.py`） <!-- anchor: tp-linear-layers -->

这是 SGLang 中**最重要的基础设施层**。所有线性变换都通过这里的类实现，它们内建了张量并行（TP）支持。

| 类 | TP 策略 | 前向行为 | 典型用途 |
|----|---------|---------|---------|
| `ColumnParallelLinear` | 权重按列分割 | 输出 = W_col · input，直接返回分片 | QKV 投影的单个组件 |
| `MergedColumnParallelLinear` | 多个列并行层融合 | 将 gate 和 up 的合并权重一次性计算 | `gate_up_proj` |
| `QKVParallelLinear` | Q/KV 头数分割 | Q 头均匀分割，KV 头按 TP 大小调整 | `qkv_proj` |
| `RowParallelLinear` | 权重按行分割 | 输出 = W_row · input，all-reduce 汇总 | `o_proj`、`down_proj` |
| `ReplicatedLinear` | 权重在每个 TP rank 完整复制 | 无通信 | 小规模投影层 |

TP 通信模式：

```
ColumnParallel:     input → [W_col] → output_shard (无需通信)
MergedColumnParallel: input → [W_gate, W_up] → [gate_shard, up_shard] (无需通信)
QKVParallel:        input → [W_q, W_k, W_v] → [q_shard, k_shard, v_shard] (无需通信)
RowParallel:        input_shard → [W_row] → partial → all-reduce → output
```

### 2. 注意力调度中心（`radix_attention.py`）

`RadixAttention` 是 SGLang 注意力的总调度器。它本身不实现注意力算法，而是根据运行时的 `ForwardMode` 和配置选择合适的注意力后端。

```python
def forward(self, q, k, v, forward_batch):
    # 场景一：extend 模式 + tc-piecewise 上下文
    if forward_batch.forward_mode.is_extend() and piecewise_context:
        # 使用统一的 piecewise 注意力操作
        return unified_attention_with_output(q, k, v, output, save_kv_cache, layer_id)

    # 场景二：decode 模式或非 piecewise 模式
    else:
        # 委托给动态选择的注意力后端
        return get_attn_backend().forward(q, k, v, self, forward_batch, save_kv_cache)
```

**注意力后端选择流程**：

1. `ModelRunner` 启动时调用 `build_attention_backends()`
2. 根据 `AttentionArch` 枚举值从 `attention_registry.py` 查找对应的后端类
3. 实例化后端并存入 `ForwardContext`
4. 运行时通过 `get_attn_backend()` 获取

支持的注意力后端（`attention/` 目录）：

| 后端 | 说明 | 典型硬件 |
|------|------|---------|
| `flashinfer_backend` | FlashInfer 内核（prefill + decode） | NVIDIA GPU |
| `flashattention_backend` | FlashAttention-2/3（最全面） | NVIDIA GPU |
| `triton_backend` | 纯 Triton 实现 | 通用 |
| `torch_native_backend` | PyTorch SDPA 回退 | 通用 |
| `flashmla_backend` | FlashMLA（DeepSeek MLA 优化） | NVIDIA GPU |
| `flashinfer_mla_backend` | FlashInfer 的 MLA 后端 | NVIDIA GPU |
| `cutlass_mla_backend` | CUTLASS 实现的 MLA | NVIDIA sm90+ |
| `deepseek_v4_backend` | DeepSeek-V4 定制注意力 | NVIDIA GPU |
| `dsa_backend` | Dynamic Sparse Attention | NVIDIA GPU |
| `tbo_backend` | Tiled Batch Offloading | 显存受限 |
| `intel_amx_backend` | Intel AMX 加速 | Intel XPU |
| `xpu_backend` | XPU 注意力 | Intel XPU |
| `trtllm_mha_backend` | TensorRT-LLM MHA | NVIDIA GPU |
| `nsa_backend` | Native Sparse Attention | NVIDIA GPU |
| `hybrid_attn_backend` | 混合注意力（稀疏 + 线性） | 高级架构 |
| `mamba` | Mamba/Mamba2 SSM 状态空间模型 | 替代架构 |
| `linear/` | 线性注意力（GDN, KDA, Lightning） | 替代架构 |

### 3. 词表并行嵌入（`vocab_parallel_embedding.py`）

包含两个核心类：

- **`VocabParallelEmbedding`**：输入词嵌入，词表维度按 TP 分割。每个 rank 只持有 `vocab_size / tp_size` 的词嵌入向量
- **`ParallelLMHead`**：语言模型头（输出投影）。权重与 `VocabParallelEmbedding` 共享（当 `tie_word_embeddings=True` 时）

### 4. MoE 层（`moe/`）

MoE 层是 SGLang 中最复杂的层之一，包含多个子组件：

```
moe/
├── fused_moe_triton/          ← 标准 Triton MoE 实现
│   ├── layer.py               ← FusedMoE 层
│   └── triton_kernels_moe.py  ← 底层 Triton 内核
├── fused_moe_native.py        ← PyTorch 原生回退
├── cutlass_moe.py             ← CUTLASS MoE
├── moe_runner/                ← MoE 运行时选择最佳后端
├── token_dispatcher/          ← Token 到专家的分发策略
├── ep_moe/                    ← Expert Parallelism MoE
└── topk.py / hash_topk.py    ← Top-k 路由
```

MoE 前向流程：

```
输入 x
    → Router(gate) 计算每个 token 的专家分数
    → top-k 选择活跃专家
    → Token 分发到对应专家（Token Dispatcher）
    → 每个专家执行 FFN
    → 输出合并（加权求和）
    → all-reduce 汇总
```

### 5. 量化方案（`quantization/`）

SGLang 支持多种量化方案，每种都在 `quantization/` 下有对应的目录或文件：

| 量化方案 | 精度 | 典型实现 |
|---------|------|---------|
| FP8 | W8A8 / 动态 FP8 | `fp8/` |
| INT8 | W8A16 / W4A8 | `w8a16/`, `blockwise_int8/` |
| INT4 | MXFP4 / NVFP4 / Blockwise | `mxfp4/`, `nvfp4/` |
| AWQ | W4A16 激活感知 | `awq/` |
| GPTQ | W4A16 后训练量化 | `gptq_marlin/` |
| GGUF | 多种精度（GGML 格式） | `gguf/` |
| Compressed-Tensors | 压缩张量格式 | `compressed_tensors/` |
| BitsAndBytes | 4-bit QLoRA | `bitsandbytes/` |

每个量化方案提供：
- `create_weights()`：按量化格式初始化权重张量
- `weight_loader`：加载量化权重
- `apply()` / `forward()`：量化前向计算

### 6. RoPE 旋转位置编码（`rotary_embedding/`）

```python
rotary_embedding/
├── base.py       ← 核心 RotaryEmbedding 类
├── factory.py    ← get_rope() 工厂函数
├── mrope.py      ← 多分辨率 RoPE（用于多模态）
├── rope_variant.py ← 各种变体（Neox, GPT-J 等）
├── yarn.py       ← YaRN 长度外推
└── utils.py      ← apply_rotary_pos_emb() 辅助函数
```

`get_rope()` 工厂函数根据模型配置自动选择合适的 RoPE 实现。

### 7. LogitsProcessor（`logits_processor.py`）

连接模型输出和采样的桥梁：

```python
class LogitsProcessor(nn.Module):
    def forward(self, input_ids, hidden_states, lm_head, forward_batch):
        # 1. 通过 lm_head 计算 logits
        logits = lm_head(hidden_states)
        # 2. 应用 softcapping（如需要）
        # 3. TP 间 all-gather logits（如需要）
        # 4. 调用 sampler 采样
        return self.sampler(logits, forward_batch)
```

返回 `LogitsProcessorOutput`，包含：
- `next_token_ids`：采样得到的下一个 token
- `logprobs`：对应 logprob
- `token_logprobs`：请求 token 的 logprob

### 8. Sampler（`sampler.py`）

采样器应用采样策略选择下一个 token：

```python
def forward(self, logits, forward_batch):
    # 1. 从 SamplingBatchInfo 获取采样参数
    # 2. 应用 vocabulary mask（来自约束解码）
    # 3. 根据策略采样：
    #    - top-k + top-p 采样（flashinfer）
    #    - min-p 采样
    #    - greedy 采样
    # 4. TP 间同步 token 选择（如需要）
    # 5. 返回采样结果
```

## RadixAttention 与传统注意力的区别

| 特性 | 传统注意力（如 HuggingFace） | RadixAttention（SGLang） |
|------|---------------------------|------------------------|
| 后端选择 | 固定实现（如 FlashAttention） | 运行时动态选择 15+ 后端 |
| KV Cache 管理 | 在模型外部管理 | 通过 RadixAttention 参数传递 cache 信息 |
| 前缀复用 | 不支持 | 通过 Radix Tree 自动匹配前缀 |
| Piecewise 编译 | 不支持 | 支持 CUDA Graph piecewise 集成 |
| 跨层 KV 共享 | 不支持 | 支持跨层 KV 传递 |

## 学习产出

- 理解五种线性层（Column/MergedColumn/QKV/Row/Replicated）的 TP 通信模式
- 理解 `RadixAttention` 如何作为调度中心路由到不同注意力后端
- 掌握 MoE 层的完整前向流程（Router → Top-k → Dispatch → Compute → Combine）
- 了解 SGLang 支持的量化方案及其实现模式
- 理解 LogitsProcessor 到 Sampler 的连接链路
