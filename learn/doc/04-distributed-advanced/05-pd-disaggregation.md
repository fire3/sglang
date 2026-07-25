# PD 分离架构（Prefill/Decode Disaggregation）

> 核心文件：`python/sglang/srt/disaggregation/`

## 概述

PD 分离是 SGLang 的核心创新之一。它将推理过程的两个阶段——Prefill（预填充，处理输入）和 Decode（逐 token 生成）——分配到不同的服务器上，各自独立扩缩容。这解决了传统推理架构中 Prefill 和 Decode 资源需求不匹配的问题。

## 为什么需要 PD 分离

Prefill 和 Decode 的计算特性差异巨大：

| 特性 | Prefill | Decode |
|------|---------|--------|
| 计算密集型 | 是（并行处理全部输入 token） | 否（逐 token 生成） |
| 内存密集型 | 否 | 是（需读取全部 KV Cache） |
| 计算/内存比 | 高 | 低 |
| 延迟要求 | 中等 | 极低（每次生成 < 10ms） |
| 理想硬件 | 高算力 GPU（H100） | 高内存带宽 GPU（H200/MI300X） |
| 批次大小 | 小（受输入长度限制） | 大（可合并多请求） |

PD 分离允许 Prefill 池使用计算型 GPU，Decode 池使用大显存 GPU，各自按需扩缩容。

## 架构总览

```
                    ┌──────────────┐
                    │   客户端      │
                    └──────┬───────┘
                           │ 请求
                           ▼
┌──────────────────────────────────────────────┐
│            Router / 负载均衡器                │
│  将请求路由到合适的 Prefill 和 Decode 节点     │
└──────┬───────────────────────────┬───────────┘
       │                           │
       ▼                           ▼
┌──────────────┐          ┌──────────────┐
│ Prefill 节点  │          │ Prefill 节点  │  Prefill 池
│ GPU: A100    │          │ GPU: A100    │  （计算优化）
└──────┬───────┘          └──────┬───────┘
       │                         │
       │    KV Cache 传输         │
       │   (Mooncake/MoRI/NIXL)   │
       ▼                         ▼
┌──────────────┐          ┌──────────────┐
│ Decode 节点   │          │ Decode 节点   │  Decode 池
│ GPU: H200    │          │ GPU: H200    │  （显存优化）
└──────────────┘          └──────────────┘
       │                         │
       └────────────┬────────────┘
                    │ 输出 token
                    ▼
              客户端响应
```

## 核心组件

### Prefill Server（`prefill.py`）

Prefill Server 的请求队列管理：

```
Bootstrap Queue → Waiting Queue → Inflight Queue
     │                │                │
     │ 接收新请求      │ 等待资源        │ 正在执行
     │                │                │
     └────────────────┴────────────────┘
                     │
                     ▼
         1. Handshake + KV 预分配
         2. 执行 Prefill 前向
         3. 通过传输后端发送 KV Cache 到 Decode
```

### Decode Server（`decode.py`）

Decode Server 接收 Prefill 传来的 KV Cache，跳过 prefill 阶段直接开始 decode：

```
PreallocQueue → TransferQueue → WaitingQueue → RunningBatch
     │               │               │               │
     │ KV 已分配     │ 传输中        │ 就绪           │ 正在执行
     │               │               │               │
     └───────────────┴───────────────┴───────────────┘
                                                     │
                                          PrebuiltExtendBatch
                                          (跳过 prefill forward)
                                                     │
                                                 解码迭代
```

关键：`PrebuiltExtendBatch` 利用已就绪的 KV Cache 构建 batch，直接进入 decode 循环，无需再次执行 prefill。

### 分离模式

```python
class DisaggregationMode(Enum):
    NULL = 0       # 不启用 PD 分离（传统模式）
    PREFILL = 1    # 当前节点是 Prefill 角色
    DECODE = 2     # 当前节点是 Decode 角色
```

### Encoder Server（`encode_server.py`）

在多模态场景中，多模态编码（图像/音频处理）可以作为一个独立的编码服务运行，结果通过 `encode_receiver.py` 发送到 Prefill 或 Decode 节点。

## 传输后端

PD 分离的核心挑战是高效地将 KV Cache 从 Prefill 节点传输到 Decode 节点。SGLang 支持多种传输后端：

| 后端 | 目录 | 传输方式 | 适用场景 |
|------|------|---------|---------|
| Mooncake | `mooncake/` | RDMA | 高性能数据中心 |
| MoRI | `mori/` | RDMA | 阿里巴巴基础设施 |
| NIXL | `nixl/` | 多种传输 | 通用分布式 |
| Ascend | `ascend/` | HCCL | 华为昇腾集群 |
| Fake | `fake/` | 内存拷贝 | 测试调试 |

### NCCL vs Mooncake

NCCL 和 Mooncake 都涉及跨 GPU 数据传输，但在 PD 分离架构中的角色完全不同：

| | NCCL | Mooncake |
|---|---|---|
| **用途** | TP/PP 组内的张量集合通信 | Prefill→Decode 的 KV Cache 传输 |
| **通信对象** | 同一节点内的 GPU，或 PP 跨机 GPU | Prefill 节点 GPU → Decode 节点 GPU |
| **传输内容** | 激活值（hidden states）、梯度 | KV Cache（key/value 张量） |
| **时机** | 每层前向传播中（同步） | Prefill 完成后（异步） |
| **协议** | NVIDIA NCCL（GPU 专用） | Mooncake TransferEngine（RDMA） |
| **通信模式** | all-reduce / all-gather / reduce-scatter | RDMA Write（一端写另一端显存） |

NCCL 管的是"模型怎么算"（激活值通信），Mooncake 管的是"算完的结果怎么传"（KV Cache 传输）。两者互不替代，在一个 PD 分离部署中各司其职。

### 启动命令

```bash
# Step 1: Prefill 节点
python -m sglang.launch_server \
  --model deepseek-v3 \
  --tp-size 8 --nnodes 2 --node-rank 0 \
  --disaggregation-mode prefill \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device mlx5_0

# Step 2: Decode 节点
python -m sglang.launch_server \
  --model deepseek-v3 \
  --tp-size 8 --nnodes 2 --node-rank 0 \
  --disaggregation-mode decode \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device mlx5_0

# Step 3: Router（SMG）
python -m sglang_router.launch_router \
  --pd-disaggregation \
  --prefill http://127.0.0.1:30000 \
  --decode http://127.0.0.1:30001 \
  --host 0.0.0.0 --port 8000
```

### 异构 TP

Prefill 和 Decode 可使用不同的 `tp-size`。例如 Prefill 用 `--tp-size 16` 加速 prompt 处理，Decode 用 `--tp-size 8` 节省显存。需要设置环境变量 `SGLANG_DISAGG_STAGING_BUFFER=1`，由 staging buffer 在不同 TP 布局之间重新排列数据。

### 无 RDMA 调试

```bash
# TCP 模式（无 RDMA 时调试）
--disaggregation-transfer-backend mooncake_tcp
# Fake 模式（单机模拟）
--disaggregation-transfer-backend fake
```

## PD 分离的收益

1. **独立扩缩容**：Prefill 池和 Decode 池可以按不同比例扩展（如 Prefill:Decode = 1:3）
2. **硬件异构**：Prefill 用高算力 GPU，Decode 用高显存 GPU
3. **提升利用率**：Decode 节点可以运行更大的批次，GPU 利用率更高
4. **降低 TTFB（首 token 延迟）**：Prefill 节点专用化后响应更快

## PD 分离的通信开销分析

PD 分离引入了与传统并行策略不同的通信模式：**跨节点的 KV Cache 传输**。这不是每层每步的同步通信，而是一次性的异步大数据传输。

### 通信量计算

```
KV Cache 传输量（一次 Prefill → Decode）
  = n_layers × n_kv_heads × seq_len × d_head × 2 × sizeof(dtype)

示例：Llama-3-70B, tp_size=8, seq_len=4096
  n_layers=80, n_kv_heads=8, d_head=128
  → 每个 TP rank 传输约 80 × 8 × 4096 × 128 × 2 × 2 = 1.34 GB
  → 总传输量（所有 rank）= 1.34 GB × 8 = 10.7 GB
```

### 开销的主要来源

| 开销类型 | 原因 | 典型影响 |
|---------|------|---------|
| **大块数据传输** | KV Cache 体积极大（数 GB 级别） | 传输耗时百毫秒到秒级 |
| **网络带宽限制** | 跨集群网络（如 200-400 Gbps）远低于 NVLink（900 GB/s） | 带宽延迟约 50-200 ms |
| **Staging Buffer 管理** | 预分配缓冲区的分配/回收/内存拷贝 | 额外 ~5-10% 延迟 |
| **异构 TP 重排** | Prefill 和 Decode TP size 不同时，需通过 staging buffer 重排数据 | 增加重排开销 |
| **RDMA vs TCP 差异** | RDMA 减少 CPU 参与，TCP 需要多次内存拷贝 | RDMA 延迟为 TCP 的 ~1/5 |

### Prefill 内通信 vs PD 跨节点通信对比

```
┌─────────────────┐            ┌─────────────────┐
│   Prefill 节点   │            │   Decode 节点     │
│                  │            │                   │
│  TP all-reduce   │            │  TP all-reduce    │
│  (每层, 同步)     │            │  (每步, 同步)      │
│  ~5-50 µs/次     │            │  ~3-5 µs/次       │
│                  │            │                   │
│  ────────────────│ KV Cache   │ ────────────────  │
│  KV Cache 就绪   │ ────────▶  │  KV Cache 加载    │
│                  │ RDMA Write │  跳过 Prefill     │
│                  │  ~50-200ms │  直接进入 Decode  │
└─────────────────┘            └─────────────────┘
```

| 通信类型 | 传输内容 | 延迟 | 频率 | 同步性 |
|---------|---------|------|------|-------|
| TP all-reduce | 激活值（MB 级） | µs 级 | 每层 | 同步（阻塞） |
| KV Cache 传输 | KV cache（GB 级） | ms~s 级 | 每个请求 1 次 | 异步（不阻塞 Prefill） |

### SGLang 对 PD 通信开销的优化

| 优化手段 | 原理 |
|---------|------|
| **RDMA Write** | 通过 Mooncake/NIXL 直接写入远程 GPU 显存，避免 CPU 中转 |
| **Staging Buffer 预分配** | 预先分配好传输缓冲区，避免运行时动态分配 |
| **传输后端选择** | RDMA（生产）＞ TCP（调试）＞ Fake（单机测试） |
| **异步传输 + 队列** | 通过多级队列（TransferQueue）管理传输生命周期，不阻塞 Prefill 推理 |
| **异构 TP 优化** | Staging Buffer 自动处理不同 TP 布局间的数据重排，最小化转换开销 |
| **Prefill 内 TP 优化** | 在 Prefill 内部使用高效 TP 减少 Prefill 耗时，进而降低 KV Cache 传输对端到端延迟的影响 |

### 端到端延迟模型

PD 分离的端到端延迟 = Prefill 时间 + KV Cache 传输时间 + Decode 首 token 时间

```
示例：Llama-3-70B, seq_len=4096, tp_size=8, 200 Gbps 网络
  Prefill:          ∼300 ms
  KV 传输:          ∼100 ms  (1.34 GB / 200 Gbps × 2)
  Decode 首 token:  ∼15 ms
  总延迟:           ∼415 ms

无 PD 分离的直接方案：
  Prefill:          ∼300 ms
  Decode 首 token:  ∼15 ms
  总延迟:           ∼315 ms
  
PD 分离的额外延迟 ≈ 100 ms (KV 传输)，但换来独立扩缩容和高吞吐收益
```

## 学习产出

- 理解 PD 分离的动机：Prefill 和 Decode 的资源需求差异
- 掌握 Prefill Server 和 Decode Server 的队列管理机制
- 理解 `PrebuiltExtendBatch` 如何跳过 prefill 直接开始 decode
- 了解四种 KV Cache 传输后端的选型
- 理解 PD 分离在硬件异构场景中的成本优势
