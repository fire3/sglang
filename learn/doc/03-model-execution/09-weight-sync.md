# 权重同步（Weight Sync）

> 核心文件：`python/sglang/srt/weight_sync/`

## 概述

权重同步模块负责在分布式推理环境中同步模型权重。在张量并行（TP）场景下，每个 GPU 持有模型权重的分片；当需要运行时更新权重（如 LoRA 适配器切换、模型微调同步）时，需要通过高效的通信机制在所有设备间同步权重数据。

## 架构总览

```
weight_sync/
├── tensor_bucket.py    ← FlattenedTensorBucket：多张量扁平化桶
└── utils.py            ← update_weights()：异步权重更新入口
```

## 核心概念

### FlattenedTensorBucket（`tensor_bucket.py`）

`FlattenedTensorBucket` 是权重同步的核心数据结构，解决了一个关键问题：**分布式系统中有大量参数，逐张量传输效率极低**。

它的工作原理：

```python
class FlattenedTensorBucket:
    def __init__(self):
        self.tensors = {}      # 命名的张量映射
        self.flattened = None  # 所有张量拼接后的连续缓冲区
        self.metadata = {}     # 每个张量的偏移量、形状信息

    def add_tensor(self, name, tensor):
        # 注册一个张量到桶中
        pass

    def flatten(self):
        # 将所有张量拼接到一个连续缓冲区
        # 保存元数据以便后续重建
        pass

    def update(self, name, tensor):
        # 更新指定张量的数据在缓冲区中的对应位置
        pass

    def get_flattened(self):
        # 返回连续缓冲区（用于通信）
        return self.flattened
```

**设计优势**：

1. **高效通信**：一次 all-gather / all-reduce 调用即可同步所有权重，而非 N 次独立的通信
2. **内存连续**：连续内存访问对 GPU 通信更友好
3. **元数据保留**：扁平化后仍可通过元数据还原为原始命名张量

### 权重更新流程（`utils.py`）

`update_weights()` 是权重更新的入口函数：

```python
async def update_weights(model, target_rank=0):
    # 1. 收集模型所有权重到桶中
    bucket = FlattenedTensorBucket()
    for name, param in model.named_parameters():
        bucket.add_tensor(name, param.data)

    # 2. 扁平化
    bucket.flatten()

    # 3. 在 TP rank 0 上收集更新请求
    if tp_rank == target_rank:
        # 通过 IPC 从引擎接收权重更新请求
        update_request = await recv_weight_update()

        # 4. 应用更新
        for name, new_weight in update_request.items():
            bucket.update(name, new_weight)

    # 5. 广播或 all-gather 同步到所有 TP rank
    dist.broadcast(bucket.get_flattened(), src=target_rank)

    # 6. 每个 TP rank 从桶重建所有权重
    bucket.restore_all()
```

## 使用场景

权重同步主要用于以下场景：

| 场景 | 触发时机 | 通信模式 |
|------|---------|---------|
| LoRA 适配器切换 | 运行时请求 | TP all-gather |
| 模型微调参数同步 | 训练/微调步 | All-reduce |
| 多节点权重分发 | 节点加入 | Broadcast |
| PD 分离权重同步 | Prefill↔Decode 切换 | NCCL send/recv |

## 与 ModelRunner 的集成

`ModelRunner` 中通过 `weight_updater.py`（位于 `model_runner_components/`）与权重同步模块交互：

```python
class WeightUpdater:
    def __init__(self, model_runner):
        self.model = model_runner.model
        self.bucket = FlattenedTensorBucket()
        self._init_bucket()

    def _init_bucket(self):
        for name, param in self.model.named_parameters():
            self.bucket.add_tensor(name, param.data)
        self.bucket.flatten()

    async def update(self, weight_update_request):
        await update_weights(self.model, self.bucket, weight_update_request)
```

## 学习产出

- 理解 `FlattenedTensorBucket` 的设计原理：多张量扁平化减少通信次数
- 理解权重更新的异步流程
- 了解不同场景下（LoRA 切换、微调同步、PD 分离）的权重同步模式
