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

## PD 分离的收益

1. **独立扩缩容**：Prefill 池和 Decode 池可以按不同比例扩展（如 Prefill:Decode = 1:3）
2. **硬件异构**：Prefill 用高算力 GPU，Decode 用高显存 GPU
3. **提升利用率**：Decode 节点可以运行更大的批次，GPU 利用率更高
4. **降低 TTFB（首 token 延迟）**：Prefill 节点专用化后响应更快

## 学习产出

- 理解 PD 分离的动机：Prefill 和 Decode 的资源需求差异
- 掌握 Prefill Server 和 Decode Server 的队列管理机制
- 理解 `PrebuiltExtendBatch` 如何跳过 prefill 直接开始 decode
- 了解四种 KV Cache 传输后端的选型
- 理解 PD 分离在硬件异构场景中的成本优势
