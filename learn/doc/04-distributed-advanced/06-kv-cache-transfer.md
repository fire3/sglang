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

## 学习产出

- 理解 KV Cache 传输在 PD 分离架构中的核心地位
- 掌握传输抽象层（Manager/Sender/Receiver/BootstrapServer）的接口设计
- 了解四种传输后端（Mooncake/NIXL/MoRI/Ascend）的适用场景
- 理解 Staging Buffer 预分配机制和传输生命周期管理
