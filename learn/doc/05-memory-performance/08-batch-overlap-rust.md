# 批处理重叠、Rust 组件与 Protobuf

> 核心文件：`python/sglang/srt/batch_overlap/`、`rust/`、`proto/`

## 批处理重叠（Batch Overlap / TBO）

批处理重叠是 SGLang 的关键性能优化，通过将 batch 分成子批次并重叠执行注意力（Attention）和 MoE 计算来隐藏通信延迟。

### 为什么需要重叠

在 MoE 模型中，token 到专家的分发（all-to-all）是主要性能瓶颈：

```
传统执行（无重叠）：
┌─────┬─────┬─────┬─────┬─────┐
│Attn │ MoE │ All │Attn │ MoE │  ← GPU 空闲等待通信
│     │     │2All │     │     │
└─────┴─────┴─────┴─────┴─────┘
                            ← 气泡 →

重叠执行：
┌─────────┬─────────┬─────────┐
│Attn(A)  │ MoE(A)  │Attn(B)  │  ← A 的 MoE 与 B 的 Attn 重叠
│Attn(B)  │ MoE(A)  │ MoE(B)  │
└─────────┴─────────┴─────────┘
```

### Two-Batch Overlap（TBO）

`two_batch_overlap.py`（40KB）是批处理重叠的主要实现：

```python
class TwoBatchOverlapStrategy:
    def execute(self, batch):
        # 1. 将 batch 分成两个子批次 A 和 B
        sub_batch_a, sub_batch_b = split_batch(batch)

        # 2. 重叠执行
        # 阶段 1: A 做 Attention → B 做 Attention
        # 阶段 2: A 做 MoE → B 同时做 Attention（重叠！）
        # 阶段 3: B 做 MoE → A 准备下一层
        for layer in layers:
            execute_overlapped_operations(
                sub_batch_a, sub_batch_b, layer
            )
```

与 Token Dispatcher 的集成：

```python
# two_batch_overlap.py 支持多种 MoE 分发后端的重叠
# - DeepEP
# - Mooncake
# - MoRI
# - NIXL
```

### Operations Strategy（`operations_strategy.py`）

构建给定模型和 batch 配置的分阶段执行计划：

```python
class OperationsStrategy:
    def build_plan(self, model, batch_config):
        # 分析模型结构（层数、MoE 层位置）
        # 生成顺序或重叠的执行计划
        # 返回 Operation 列表
```

### 单批重叠（`single_batch_overlap.py`）

在单个 batch 内部做流水线 MoE 阶段重叠，适用于无法分割 batch 的场景。

### 批处理不变操作（`batch_invariant_ops/`）

存储与 batch 无关的操作结果，避免重复计算。

## Rust 组件

SGLang 有两个 Rust 原生组件，通过高性能的 Rust 实现替代 Python 的热点路径。

### sglang-grpc

Rust 实现的 gRPC 服务器，使用 `tonic` 框架提供高性能的推理服务接口：

```rust
// sglang-grpc/src/ 主要模块
// - SglangService 实现（gRPC handler）
// - Bridge 层：Python Engine ↔ Rust gRPC
// - 流式文本生成处理
```

支持的 RPC（对应 `proto/sglang/runtime/v1/sglang.proto`）：

| RPC | 类型 | 说明 |
|-----|------|------|
| `TextGenerate` | 服务端流式 | 文本生成（首选） |
| `Generate` | 一元 | 文本生成 |
| `TextEmbed` | 一元 | 文本嵌入 |
| `Classify` | 一元 | 文本分类 |
| `Tokenize` / `Detokenize` | 一元 | 分词/去分词 |
| `ChatComplete` | 服务端流式 | OpenAI 兼容聊天 |
| `Complete` | 服务端流式 | OpenAI 兼容补全 |
| `StartProfile` / `StopProfile` | 一元 | Profiling 控制 |

### sglang-mm

Rust 实现的多模态预处理库：

```rust
// sglang-mm/src/
// - 图像预处理：resize（bilinear/bicubic/lanczos 等算法）
// - 视频帧提取
// - 处理器注册表
```

Rust 实现相比 Python PIL 在大批量图像处理时性能提升显著。

## Protocol Buffers

`proto/sglang/runtime/v1/sglang.proto` 定义了 gRPC 服务的完整接口：

### 关键消息类型

| 消息 | 说明 |
|------|------|
| `GenerateRequest` / `GenerateResponse` | 推理请求/响应 |
| `SamplingParams` | 采样参数（temperature、top_p 等） |
| `DisaggregatedParams` | PD 分离参数（bootstrap host/port/room） |
| `OpenAIRequest` / `OpenAIStreamChunk` | OpenAI 兼容接口 |

### 所有服务方法

- `TextGenerate`（流式）— 核心推理接口
- `ChatComplete` / `Complete` — OpenAI 兼容
- `OpenAIEmbed` / `Embed` — Embedding
- `Classify` / `OpenAIClassify` — 分类
- `Score` / `Rerank` — 评分与重排
- `Tokenize` / `Detokenize` — 分词服务
- `HealthCheck` / `GetModelInfo` / `GetServerInfo` — 管理
- `FlushCache` / `Abort` — 缓存与请求控制
- `StartProfile` / `StopProfile` — Profiling
- `UpdateWeightsFromDisk` — 权重热更新

## 学习产出

- 理解 Two-Batch Overlap 如何通过子批次重叠隐藏 MoE all-to-all 通信延迟
- 了解 Rust 组件（sglang-grpc、sglang-mm）的定位和性能优势
- 了解 Protobuf 定义的完整 gRPC 服务接口
- 理解 batch_invariant_ops 的缓存复用策略
