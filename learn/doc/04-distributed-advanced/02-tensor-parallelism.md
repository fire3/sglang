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
