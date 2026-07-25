# KV 缓存传输（KV Cache Transfer）

> 核心文件：`python/sglang/srt/disaggregation/base/`、`python/sglang/srt/disaggregation/common/`

## 概述

KV Cache 传输是 PD 分离架构的关键支撑技术。Prefill 节点产生的 KV Cache 需要通过高速网络传输到 Decode 节点，才能让 Decode 节点跳过 prefill 阶段直接开始 token 生成。

## 传输架构

```
Prefill 节点                              Decode 节点
┌──────────────────┐                  ┌──────────────────┐
│  Prefill Forward  │                  │                  │
│      │           │                  │                  │
│      ▼           │                  │                  │
│  KV Cache 生成   │                  │                  │
│      │           │                  │                  │
│      ▼           │   ┌─────────┐    │                  │
│  KVSender        │──▶│  传输层  │───▶│  KVReceiver      │
│  (conn.py)       │   │(RDMA/   │    │  (conn.py)       │
│                  │   │ TCP)    │    │                  │
│                  │   └─────────┘    │  KV Cache 就绪    │
└──────────────────┘                  └──────────────────┘
```

## 抽象接口层（`base/`）

定义了一组基类，各传输后端实现这些接口：

```python
class BaseKVManager(ABC):
    """KV 缓存生命周期管理。"""
    def allocate(self, req): ...
    def free(self, req): ...

class BaseKVSender(ABC):
    """发送端：将 KV Cache 发送到远程节点。"""
    def send_kv(self, req, kv_cache): ...

class BaseKVReceiver(ABC):
    """接收端：从远程节点接收 KV Cache。"""
    def recv_kv(self, req) -> KVObject: ...

class BaseKVBootstrapServer(ABC):
    """引导服务器：节点发现和握手。"""
    def bootstrap(self, ...): ...
```

## 公共实现（`common/`）

`CommonKVManager`、`CommonKVSender`、`CommonKVReceiver` 是各传输后端的通用基实现，封装了以下逻辑：

### Staging Buffer（`staging_buffer.py`）

预分配的内存缓冲区，用于暂存传输中的 KV Cache：

```python
class StagingBuffer:
    def __init__(self, max_size):
        self.buffer = pre_allocate(max_size)  # 预分配
        self.slots = Bitmap(max_size)          # 空闲位图

    def get_slot(self) -> int:
        return self.slots.allocate()

    def put(self, data, slot_id):
        self.buffer[slot_id] = data
```

### Staging Handler（`staging_handler.py`）

管理传输的全生命周期——从发送端序列化到接收端反序列化：

```python
class StagingHandler:
    def send(self, kv_data):
        slot = self.staging_buffer.get_slot()
        self.sender.send(kv_data, slot)
        # 异步等待传输完成
        self.poller.poll(slot)

    def recv(self) -> KVData:
        slot = self.poller.wait_for_data()
        data = self.staging_buffer.read(slot)
        self.staging_buffer.free(slot)
        return data
```

## 传输后端连接器

### Mooncake（`mooncake/conn.py`）

基于 Mooncake 传输引擎的 RDMA 实现：

```python
class MooncakeKVSender(BaseKVSender):
    def __init__(self):
        self.engine = MooncakeTransferEngine()
        self.engine.init_rdma()

    def send_kv(self, req, kv_cache):
        # 通过 RDMA 直接写入远程 GPU 内存
        self.engine.rdma_write(
            remote_addr=req.decode_node_addr,
            data=kv_cache.data_ptr(),
            size=kv_cache.numel() * kv_cache.element_size(),
        )
```

### NIXL（`nixl/`）

NIXL 是 SGLang 中最大的传输后端（112KB），提供最丰富的传输策略：

- 支持多种底层传输（RDMA、TCP、共享内存）
- 动态选择最优传输路径
- 批量传输优化

### MoRI（`mori/`）

阿里巴巴内部使用的传输后端：

- 针对阿里巴巴基础设施优化
- 与阿里云网络深度集成

### Ascend（`ascend/`）

华为昇腾 NPU 的传输后端：

- 使用 HCCL 通信原语
- 适配昇腾特有的内存管理

## KV 缓存卸载管理（`decode_kvcache_offload_manager.py`）

Decode 节点的 KV Cache 卸载管理器，负责在显存不足时将不活跃序列的 KV Cache 卸载到 CPU 内存：

```python
class DecodeKVCacheOffloadManager:
    def offload(self, req):
        # 将 req 的 KV Cache 从 GPU 拷贝到 CPU
        cpu_tensors = [t.cpu() for t in req.kv_cache]
        req.kv_cache = None
        req.offloaded = cpu_tensors

    def reload(self, req):
        # 将 req 的 KV Cache 从 CPU 拷贝回 GPU
        for t in req.offloaded:
            req.kv_cache.append(t.cuda())
        req.offloaded = None
```

## KV Cache 传输的通信开销分析

KV Cache 传输是 PD 分离中端到端延迟的关键组成部分。与模型推理中的同步集合通信不同，KV Cache 传输是大块数据的一次性异步传输。

### 通信量模型

```
总传输量 = Σ（每层 × 每 KV 头 × 序列长度 × 头维度 × 2 (K+V) × 数据类型大小）

对于 TP 分割后的每个 rank：
  每 rank 传输量 = n_layers × (n_kv_heads / tp_size) × seq_len × d_head × 2 × sizeof(dtype)
```

| 模型 | 参数量 | seq_len=4096 单 rank 传输量 | seq_len=32768 单 rank 传输量 |
|------|-------|----------------------------|-----------------------------|
| Llama-3-8B (tp=1) | 8B | 80×8×4096×128×2×2 = **1.34 GB** | 80×8×32768×128×2×2 = **10.7 GB** |
| Llama-3-70B (tp=8) | 70B | 80×1×4096×128×2×2 = **0.17 GB** | 80×1×32768×128×2×2 = **1.34 GB** |
| DeepSeek-V3 (tp=16) | 671B | 60×1×4096×128×2×2 = **0.13 GB** | 60×1×32768×128×2×2 = **1.0 GB** |

### 传输带宽瓶颈

| 传输路径 | 理论带宽 | 有效带宽（考虑开销） | seq_len=4096 传输时间 |
|---------|---------|------------------|---------------------|
| GPU → GPU (NVLink, 机内) | 900 GB/s | ~400 GB/s | ~0.4 ms |
| GPU → GPU (RDMA, 跨机) | 200-400 Gb/s (~50 GB/s) | ~30 GB/s | ~5-10 ms |
| GPU → GPU (TCP, 跨机) | 100-400 Gb/s | ~10 GB/s | ~15-30 ms |
| GPU → CPU (PCIe) | 64 GB/s (PCIe 5.0 x16) | ~25 GB/s | ~7-10 ms |

### 开销的主要来源

| 开销类型 | 原因 | 典型影响 |
|---------|------|---------|
| **RDMA 注册/反注册** | 每次传输前需要将 GPU 内存注册到 RDMA 区域 | 首次传输额外延迟 ~1-5 ms |
| **Staging Buffer 拷贝** | 数据从模型 KV Cache → Staging Buffer → 传输引擎 | 额外 1-2 次显存拷贝 |
| **内存带宽争用** | 传输过程与推理计算共享显存带宽 | Prefill 节点 ~5-10% 性能下降 |
| **序列维度线性增长** | KV Cache 随序列长度成正比增长 | seq_len 翻倍 → 传输量翻倍 |
| **并发传输竞争** | 多个 Prefill 节点同时向一个 Decode 节点发送 | 网络拥塞导致延迟增加 |
| **TP 重排开销** | 异构 TP 时数据需要在不同布局间转换 | 额外 10-20% 传输时间 |

### SGLang 传输后端的性能特征

| 后端 | 传输方式 | CPU 参与度 | 延迟特征 | 适用规模 |
|------|---------|-----------|---------|---------|
| **Mooncake (RDMA)** | GPU 直接 RDMA Write | 低（卸载到网卡） | 稳定低延迟 | 数据中心大规模 |
| **Mooncake (TCP)** | TCP 套接字传输 | 高（CPU 负责拷贝） | 高延迟，波动大 | 调试/无 RDMA 环境 |
| **NIXL** | 多路径动态选择 | 中等 | 自适应优化 | 通用分布式 |
| **MoRI** | 阿里云专有 RDMA | 低 | 阿里内网优化 | 阿里基础设施 |
| **Ascend** | HCCL P2P | 中等 | 华为集群优化 | 昇腾集群 |
| **Fake** | 内存 memcpy | 最低（纯内存操作） | 极低（无实际网络） | 单机测试 |

### Prefill 与 Decode 的不同视角

| 维度 | Prefill 节点视角 | Decode 节点视角 |
|------|----------------|----------------|
| 传输时序 | Prefill 完成后发送，**不阻塞后续推理** | 等待传输完成才能开始 decode |
| 影响 | 发送 KV Cache 消耗显存带宽，略微拖慢下一批 Prefill | 传输延迟直接影响 TTFB（首 token 延迟） |
| 传输量 | 刚生成的 KV Cache（新鲜度最高） | 需准备 Staging Buffer 接收 |
| 并发策略 | 可批量合并多个请求的 KV Cache 一起发送 | 多请求传输队列管理，优先处理已完成的传输 |
```

## 学习产出

- 理解 KV Cache 传输在 PD 分离架构中的核心地位
- 掌握传输抽象层（Manager/Sender/Receiver/BootstrapServer）的接口设计
- 了解四种传输后端（Mooncake/NIXL/MoRI/Ascend）的适用场景
- 理解 Staging Buffer 预分配机制和传输生命周期管理
