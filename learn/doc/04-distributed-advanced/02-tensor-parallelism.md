# 张量并行（Tensor Parallelism）

> 核心文件：`python/sglang/srt/managers/tp_worker.py`、`python/sglang/srt/layers/linear.py`

## 概述

张量并行（TP）是 SGLang 最核心、最常用的并行策略。它将单个 Transformer 层的参数（权重、注意力头）沿特定维度分割到多个 GPU 上，每张卡只负责一部分计算，通过 all-reduce 通信汇总结果。

## TP 的原理

```
                 ┌──────────────┐
                 │   输入序列    │
                 └──────┬───────┘
                        │
          ┌─────────────┼─────────────┐
          │             │             │
          ▼             ▼             ▼
     ┌────────┐   ┌────────┐   ┌────────┐
     │ GPU 0  │   │ GPU 1  │   │ GPU 2  │   GPU 3
     │ head 0 │   │ head 1 │   │ head 2 │   head 3
     │ weight │   │ weight │   │ weight │   weight
     │ shard  │   │ shard  │   │ shard  │   shard
     └───┬────┘   └───┬────┘   └───┬────┘   └───┬────┘
         │             │             │             │
         └─────────────┼─────────────┼─────────────┘
                       │ all-reduce  │
                       ▼             ▼
                 ┌────────────────────────┐
                 │    输出（全部 GPU 相同） │
                 └────────────────────────┘
```

## TP Worker（`tp_worker.py`）

`TpModelWorker` 是每个张量并行进程的核心。它持有 `ModelRunner` 实例，对外提供前向传播接口：

```python
class BaseTpWorker(ABC):
    def forward_batch_generation(self, ...) -> LogitsProcessorOutput:
        # 调用 model_runner.forward()
        ...

    def forward_batch_embedding(self, ...):
        # embedding 模型的前向
        ...

    def update_weights_from_disk(self, ...)
    def update_weights_from_tensor(self, ...)
    def update_weights_from_distributed(self, ...)
    def update_weights_from_ipc(self, ...)

    def get_weights_by_name(self, name)
    def send_weights_to_remote_instance(self, ...)

    def load_lora_adapter(self, ...)
    def unload_lora_adapter(self, ...)
```

`TpModelWorker` 由 Scheduler 调用，接收 `ScheduleBatch` 后转发到 `ModelRunner`。

## 线性层的 TP 分割

阶段三已详述了五种 TP 线性层的分割策略，这里用一个统一示例总结：

假设 TP size = 2，hidden_size = 4096：

| 层类型 | 权重形状 | 分割方式 | 每卡权重 | 通信 |
|--------|---------|---------|---------|------|
| `ColumnParallelLinear` | [4096, 4096] | 按列 dim=0 | [2048, 4096] | 无 |
| `RowParallelLinear` | [4096, 4096] | 按行 dim=1 | [4096, 2048] | all-reduce |
| `QKVParallelLinear` | — | Q/KV 头分割 | head/2 | 无 |
| `MergedColumnParallelLinear` | [2×4096, 4096] | 按列 | [2048, 4096] | 无 |

## 注意力头的 TP 分割

在 `LlamaAttention` 中：

```python
# 总头数 = 32, TP size = 4
self.total_num_heads = 32      # 逻辑 Q 头总数
self.num_heads = 8             # 每卡实际 Q 头数 (32/4)

self.total_num_kv_heads = 8    # 逻辑 KV 头总数
self.num_kv_heads = 2          # 每卡实际 KV 头数 (8/4)
```

## Scheduler 与 TP Worker 的交互

```
Scheduler（唯一，CPU 进程）
    │
    │  ScheduleBatch（包含完整的 batch 信息）
    ▼
TpModelWorker.forward_batch_generation(schedule_batch)
    │
    ├── 构建 ForwardBatch（GPU 张量）
    ├── model.forward()              ← 每卡只计算自己的分片
    ├── LogitsProcessor（TP all-gather logits）
    └── 返回 LogitsProcessorOutput
    │
    ▼
Scheduler 获取采样结果
```

## TP 各阶段的通信开销分析

TP 的通信模式看似简单（all-reduce / all-gather），但在 Prefill 和 Decode 两个阶段中，通信开销的特征截然不同。

### Prefill 阶段

Prefill 阶段并行处理全部输入 token，计算量大，通信带宽往往不是瓶颈：

```
通信量（每层 each all-reduce）
  = batch_size × seq_len × hidden_size × 2   （激活值 fp16）
  = O(seq_len × hidden_size)

示例：batch=1, seq_len=4096, hidden_size=4096
  → 每次 all-reduce 传输约 32 MB
```

在 Prefill 中，计算时间远大于通信时间，**通信可被计算流水线重叠掩盖**。SGLang 通过 `tensor_model_parallel_fused_allreduce_rmsnorm` 等融合内核将 all-reduce 与后续的 RMSNorm 计算重叠，进一步降低通信开销的感知。

### Decode 阶段

Decode 阶段逐 token 生成，每步只计算一个 token，计算量极小：

```
通信量（每层 each all-reduce）
  = batch_size × 1 × hidden_size × 2
  = O(hidden_size)

示例：batch=64, seq_len=1, hidden_size=4096
  → 每次 all-reduce 传输约 0.5 MB（但每步都要做！）
```

此时 **all-reduce 延迟成为主要瓶颈**，因为计算量太小无法掩盖通信。典型延迟数据：

| 互联方式 | 带宽 | 单次 all-reduce 延迟 (64B hidden) |
|---------|------|----------------------------------|
| NVLink 4 (H100) | 900 GB/s | ~3-5 µs |
| NVLink 3 (A100) | 600 GB/s | ~5-8 µs |
| PCIe 5.0 x16 | 64 GB/s | ~15-25 µs |
| RoCE/RDMA (跨节点) | 200-400 Gb/s | ~50-100 µs |

### Logits all-gather 的特殊开销

在模型最后一层，TP 需要对 logits 做 all-gather 以合并完整的词表概率分布：

```
通信量（all-gather logits）
  = batch_size × vocab_size × 2

示例：vocab_size=128256（如 Llama-3）
  batch=64 → 约 16 MB
  batch=1  → 约 0.25 MB
```

- **Prefill** 中 logits all-gather 开销可被前向计算掩盖
- **Decode** 中每步都需要 all-gather logits，对于大词表模型（如 Llama-3 128k 词表），这是 Decode 阶段 TP 通信开销的主要来源之一

### SGLang 的优化手段

| 优化手段 | 原理 | 适用阶段 |
|---------|------|---------|
| **融合 all-reduce + RMSNorm** | 将 all-reduce 结果直接传入 RMSNorm 计算，减少内核启动和显存读写 | Prefill + Decode |
| **CustomAllreduce** | 基于 CUDA 内核的自定义 all-reduce，利用 NVLink 拓扑做优化 | Decode（延迟敏感） |
| **PP 与 TP 结合** | PP 减少了单阶段内层数，从而间接减少 TP all-reduce 的次数 | 两者 |
| **TP 与 DP 结合** | DP 不引入额外通信，降低 TP 组大小可减少 all-reduce 延迟 | Decode（控制延迟） |

### Prefill 与 Decode 的通信开销对比

| 维度 | Prefill | Decode |
|------|---------|--------|
| 单次通信量 | 大（O(seq_len × hidden)） | 小（O(hidden)） |
| 通信步数 | 每层 1~2 次 all-reduce | 每层 + logits all-gather |
| 通信能否掩盖 | ✅ 能被计算掩盖 | ❌ 难以掩盖 |
| 延迟敏感度 | 低 | **高**（每步 ~5-100µs） |
| 主要瓶颈 | 计算带宽 | **通信延迟** |

## TP 的优缺点

**优点：**
- 降低单卡显存需求（参数、激活值都按 TP size 缩减）
- 计算通信比高（all-reduce 与计算可流水线重叠）
- 延迟最低（相比 PP/DP）

**缺点：**
- 需要高带宽通信（通常要求 NVLink 或同等水平互联）
- 受单节点 GPU 数量限制（通常为 4-8 卡）
- 扩缩容不够灵活（所有 TP rank 必须一起启动）

## 学习产出

- 理解 TP 对权重和注意力头的分割策略
- 理解 `QKVParallelLinear` 的 Q/KV 头数分割规则
- 理解 TP Worker 在 Scheduler 和 ModelRunner 之间的桥梁角色
- 掌握 TP 的通信模式和适用场景
