# TP Worker（张量并行工作者）

> 参考文件：`python/sglang/srt/managers/tp_worker.py`

## 角色与职责

`TP Worker` 是直接在 GPU 上执行模型推理的组件。在张量并行（TP）模式下，多个 TP Worker 共同处理同一个模型的不同部分。

**核心职责**：
1. **模型加载**：将模型权重从磁盘加载到 GPU
2. **前向传播**：执行模型的 `forward()` 计算
3. **采样**：从 logits 中采样生成下一个 token
4. **KV Cache 管理**：在 GPU 上管理 KV Cache
5. **CUDA Graph**：构建和运行 CUDA Graph 加速

## 核心实现

```python
class TpWorker:
    def __init__(self, server_args):
        # 分布式初始化
        self.tp_rank = get_tp_rank()
        self.tp_size = server_args.tp_size
        
        # 加载模型
        self.model = self._load_model(server_args)
        
        # 初始化 KV Cache
        self.kv_cache = self._init_kv_cache(server_args)
        
        # CUDA Graph
        self.cuda_graph_runner = ...
    
    def _load_model(self, server_args):
        """加载模型到 GPU"""
        # 1. 获取模型类
        model_cls = get_model_class(server_args.model_path)
        
        # 2. 初始化模型（只加载本 TP rank 的权重分片）
        model = model_cls(
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            ...
        )
        
        # 3. 加载权重
        load_weights(model, server_args.model_path)
        
        # 4. 移动到 GPU
        model = model.cuda()
        
        return model
    
    def forward_batch(self, batch: Batch) -> ModelOutput:
        """执行一个批次的前向传播"""
        # 1. 准备输入张量
        input_ids = batch.input_ids.cuda()
        positions = batch.positions.cuda()
        
        # 2. 执行前向
        with torch.inference_mode():
            logits = self.model(
                input_ids=input_ids,
                positions=positions,
                kv_cache=self.kv_cache,
                ...
            )
        
        # 3. 采样
        next_tokens = self.sampler.sample(logits)
        
        return ModelOutput(
            next_tokens=next_tokens,
            logprobs=logprobs,
            ...
        )
```

## TP Worker 在 SRT 管道中的位置

TP Worker 是 **Scheduler 与 ModelRunner 之间的桥梁**。它接收 Scheduler 发出的 `ScheduleBatch`，转发给 `ModelRunner` 执行前向传播，然后返回采样结果。

### 关键接口

`BaseTpWorker`（`tp_worker.py:68`）定义了 TP Worker 的契约：

| 方法 | 用途 |
|------|------|
| `forward_batch_generation()` | 生成模型的前向传播入口 |
| `forward_batch_embedding()` | Embedding 模型的前向入口 |
| `update_weights_from_disk()` / `update_weights_from_tensor()` | 权重热更新 |
| `load_lora_adapter()` / `unload_lora_adapter()` | LoRA 适配器管理 |

### 多进程通信模式

每个 TP Worker 运行在独立进程中，通过 ZMQ IPC 与主进程的 Scheduler 通信：

```
Scheduler（主进程）
    │ ZMQ IPC（广播到所有 TP Worker）
    │
   ┌─┼─┬─┐
   ▼ ▼ ▼ ▼
 TP Wkr 0-3（独立进程）
    │
    └── NCCL all-reduce（GPU 间，张量通信）
```

**关键设计原则**：
- Scheduler 向所有 TP Worker **广播**相同的请求，各自独立执行分片计算
- 张量通信（all-reduce）通过 NCCL / torch.distributed 完成，**不经过 Scheduler**
- 每个 TP Worker 拥有独立的 KV Cache（按 KV head 数分片）

### KV Cache TP 分片

```python
num_kv_heads = max(1, total_num_kv_heads // tp_size)  # 每卡的 KV head 数
```

每个 rank 的 KV 缓冲区形状为 `[num_slots, heads_per_rank, head_dim]`。KV Cache **不跨 Worker 传输**——只有输出 hidden states 需 all-reduce。

> 详细的 TP 前向传播、TP 线性层分割 → 详见阶段三 [03-layers.md](../03-model-execution/03-layers.md)

## 分布式通信

### 通信操作

| 操作 | 函数 | 用途 |
|------|------|------|
| all-reduce | `tensor_model_parallel_all_reduce()` | 每层输出、MoE 中间结果 |
| all-gather | `tensor_model_parallel_all_gather()` | Q/K 头收集 |
| fused all-reduce + rmsnorm | `tensor_model_parallel_fused_allreduce_rmsnorm()` | 融合优化 |

### 平台无关的通信层

`GroupCoordinator`（`parallel_state.py:220`）统一管理所有通信路径，自动选择 CUDA 的 NCCL、NPU 的 HCCL、XPU 的 XCCL 等后端：

```python
# 无需开发者关心——GroupCoordinator 自动选择
tensor_model_parallel_all_reduce(hidden_states)
```

> GroupCoordinator 机制、设备通信器、多平台通信后端 → 详见阶段四 [01-distributed-basics.md](../04-distributed-advanced/01-distributed-basics.md)

## 跨机扩展方案

当模型单机装不下时，TP 之上可叠加跨机策略。每种策略适用于不同的模型架构和场景：

| 策略 | 适用模型 | 原理 | 参考文档 |
|------|---------|------|---------|
| 流水线并行 PP | 稠密模型 | 层序列跨机 | [阶段四 PP/DP](../04-distributed-advanced/03-pipeline-data-parallelism.md) |
| 专家并行 EP | MoE 模型 | 专家跨机分发 | [阶段四 专家并行](../04-distributed-advanced/04-expert-parallelism.md) |
| PD 分离 | 所有模型 | Prefill/Decode 独立集群 | [阶段四 PD 分离](../04-distributed-advanced/05-pd-disaggregation.md) |
| 数据并行 DP | 单机可装 | 请求副本水平扩展 | [阶段四 PP/DP](../04-distributed-advanced/03-pipeline-data-parallelism.md) |

> 各方案的原理详解、启动命令和组合策略 → 详见阶段四


