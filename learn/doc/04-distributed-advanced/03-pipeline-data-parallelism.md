# 流水线并行与数据并行

> 核心文件：`python/sglang/srt/managers/scheduler_pp_mixin.py`、`python/sglang/srt/managers/data_parallel_controller.py`

## 概述

流水线并行（PP）将模型的不同层分配到不同设备上，形成推理流水线；数据并行（DP）将请求分发到多个完整模型副本上。两者解决的问题不同，但可以组合使用。

## 流水线并行（Pipeline Parallelism）

### 原理

PP 按层分割模型：GPU 0 持有第 0-9 层，GPU 1 持有第 10-19 层，以此类推。输入依次经过各 GPU 处理，形成流水线。

```
输入 → [GPU0: Layers 0-9] → [GPU1: Layers 10-19] → ... → [GPU N] → 输出
           ↑ P2P send/recv   ↑ P2P send/recv               ↑
```

### SchedulerPPMixin

`SchedulerPPMixin` 为 Scheduler 添加了 PP 支持。它是一个混入类（mixin），与主 Scheduler 组合使用：

```python
class SchedulerPPMixin:
    def event_loop_pp(self):
        """PP 调度主循环"""
        while True:
            # 1. 从前一阶段接收请求
            recv_reqs = self.recv_requests()

            # 2. 将请求发送到下一阶段
            self.send_requests(recv_reqs)

            # 3. 获取当前批次的代理张量
            proxy_tensors = self.recv_proxy_tensors()

            # 4. 运行前向传播（只运行本阶段负责的层）
            batch = self.get_new_batch()
            logits = self.model_runner.forward(batch, proxy_tensors)

            # 5. 发送输出到下一阶段
            self.send_outputs(logits)

            # 6. 接收下一阶段的输入
            next_input = self.recv_next_input()
```

### 关键设计

- **异步发送/同步接收**：P2P send 是异步的（不阻塞主循环），P2P recv 是同步的（等待数据到达）
- **Micro-batch 流水线重叠**：通过 `pp_async_batch_depth` 配置并发微批次数，让计算和通信重叠
- **PPProxyTensors**：跨 PP 阶段传递中间 hidden_states 和 residual，而非整个 batch

### 层分配

```python
# 在模型初始化时计算每 PP rank 的层范围
pp_start_layer, pp_end_layer = get_pp_indices(
    num_hidden_layers,          # 模型总层数
    pp_rank,                    # 当前 PP rank
    pp_size,                    # PP 总大小
)
```

## 数据并行（Data Parallelism）

### 原理

DP 将输入请求分发到多个独立的模型副本（每个副本在一个 GPU 上），各副本独立执行推理，互不通信。

```
请求流 → DataParallelController
           ├── GPU 0（完整模型副本） ← 请求 1, 5, 9...
           ├── GPU 1（完整模型副本） ← 请求 2, 6, 10...
           ├── GPU 2（完整模型副本） ← 请求 3, 7, 11...
           └── GPU 3（完整模型副本） ← 请求 4, 8, 12...
```

### DataParallelController

`DataParallelController`（`data_parallel_controller.py`）是 DP 的核心：

```python
class DataParallelController:
    def __init__(self, dp_size, ...):
        # 启动 dp_size 个 scheduler 子进程
        for i in range(dp_size):
            self.workers.append(run_scheduler_process_func(i))

    def dispatch_request(self, req):
        # 根据负载均衡策略选择 worker
        worker_id = self.load_balancer.select_worker()
        self.workers[worker_id].send(req)
```

### 负载均衡策略

| 策略 | 说明 |
|------|------|
| `ROUND_ROBIN` | 轮询分发 |
| `FOLLOW_BOOTSTRAP_ROOM` | 按启动顺序 |
| `TOTAL_REQUESTS` | 按当前请求数最少 |
| `TOTAL_TOKENS` | 按当前 token 数最少 |

### DP Attention

SGLang 在 DP 基础上实现了**数据并行注意力（DP Attention）**，将 KV Cache 也按 DP 维度分割：

```python
# dp_attention.py
def initialize_dp_attention():
    # 将 batch 按 data parallel rank 分割
    local_kv_cache = kv_cache[dp_rank::dp_size]

    # 每个 DP rank 只处理自己分片的注意力
    # 前向结束后通过 all-gather 合并结果
```

DP Attention 的填充模式：

| 模式 | 说明 | 适用场景 |
|------|------|---------|
| `MAX_LEN` | all-gather 填充到最大序列长度 | 序列长度差异小 |
| `SUM_LEN` | all-reduce 填充到序列长度总和 | 序列长度差异大 |

## PP 与 DP 各阶段的通信开销分析

### PP 的通信开销

PP 的通信模式是 P2P send/recv，传递的是层间激活值（hidden_states）。其开销特征与 TP 截然不同：

**通信量计算：**

```
单次 P2P 传输量（每对相邻阶段）
  = batch_size × seq_len × hidden_size × 2

示例：batch=1, seq_len=4096, hidden_size=4096
  → 约 32 MB / 次

Decode 阶段：
  = batch_size × 1 × hidden_size × 2
  → 约 0.5 MB / 次（batch=64）
```

**开销的主要来源：**

| 开销类型 | 原因 | 典型影响 |
|---------|------|---------|
| **流水线气泡** | 填满和排空阶段部分 GPU 空闲 | 利用率损失 = (PP_size - 1) / (PP_size + micro_batches - 1) |
| **P2P 延迟** | send/recv 跨节点时受网络延迟影响 | 单次 ~10-100µs（跨节点）|
| **Micro-batch 数量不足** | micro_batch < PP_size 时气泡率陡增 | 利用率随 micro_batch 增加而提高 |
| **跨节点带宽限制** | PCIe/NVLink vs 网络带宽差异 | 跨节点 PP 延迟为机内的 5-10 倍 |

**Prefill vs Decode 对比：**

| 维度 | Prefill | Decode |
|------|---------|--------|
| 单次 P2P 通信量 | 大（O(seq_len × hidden)） | 小（O(hidden)） |
| 气泡影响 | 高（Prefill 时间长，气泡更显著） | 低（每步时间短，气泡相对小） |
| 跨节点瓶颈 | 带宽敏感（传输大量激活值） | 延迟敏感（每步等待 P2P） |
| SGLang 优化 | `pp_async_batch_depth` 异步重叠 | micro-batch 合并减少通信次数 |

**SGLang 对 PP 通信开销的优化：**

1. **异步发送 / 同步接收**：send 不阻塞主循环，接收端等待数据到达
2. **PPProxyTensors**：只传递必要的 hidden_states 和 residual，而非完整 batch 对象
3. **`pp_async_batch_depth`**：配置并发微批次数，让计算和 P2P 通信重叠
4. **TP + PP 组合**：在 PP 内部使用 TP 减少单卡的层范围，从而降低单次 P2P 传输量

### DP 的通信开销

传统 DP 在推理过程中 **没有 GPU 间通信**，仅涉及 CPU 端的请求分发。其开销主要来自：

| 开销来源 | 说明 | 缓解手段 |
|---------|------|---------|
| **负载不均** | 长序列请求集中在某副本 | 智能负载均衡（按 token 数） |
| **调度延迟** | 分发请求的 CPU 开销 | 异步队列、批量分发 |
| **尾延迟** | 慢副本拖慢整体 | 动态迁移、超时重试 |

### DP Attention 的通信开销

DP Attention 打破了 DP 零通信的特性，引入了额外的 GPU 间通信：

```
通信量：
  all-gather: O(batch_size × seq_len × d_head)    ← 收集各 DP rank 的注意力输出
  all-reduce: O(batch_size × seq_len)             ← 汇总注意力分数

相比传统 DP：额外增加了注意力层的 all-gather 和 all-reduce
```

| 填充模式 | 通信量 | 适用场景 |
|---------|-------|---------|
| `MAX_LEN` | O(batch × max_seq_len × d_head) | 序列长度差异小 |
| `SUM_LEN` | O(batch × sum_seq_len × d_head) | 序列长度差异大（更高效） |

**注意**：DP Attention 的通信开销只在注意力层引入，远小于 TP 每层 all-reduce 的开销。但在长序列场景下，all-gather 的通信量会显著增加。

## TP + PP + DP 组合

在实际部署中，三种并行策略可以组合使用：

```
                 DP（请求分发）
                    │
    ┌───────────────┼───────────────┐
    │               │               │
  TP×PP Group     TP×PP Group     TP×PP Group
    │               │               │
  [GPU0-3]        [GPU4-7]        [GPU8-11]
  TP=4, PP=1      TP=4, PP=1      TP=4, PP=1

# 或者更复杂的组合：
  TP=2, PP=2, DP=4
  # 每个 TP 组 2 卡，PP 跨越 2 个 TP 组，共 4 个数据并行副本
  # 总 GPU 数 = 2 × 2 × 4 = 16
```

## 学习产出

- 理解 PP 按层分割的原理和 `SchedulerPPMixin` 的事件循环
- 理解 `PPProxyTensors` 在阶段间传递的设计
- 理解 DP 的请求分发机制和负载均衡策略
- 了解 DP Attention 如何进一步分散注意力计算
- 掌握 TP + PP + DP 组合使用的通信拓扑
