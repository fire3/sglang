# 分布式基础

> 核心文件：`python/sglang/srt/distributed/`

## 概述

分布式基础层是 SGLang 所有并行策略的基石，提供进程组管理、通信原语和分布式启动等核心能力。所有上层并行策略（TP/PP/DP/EP）都建立在这一层之上。

## 架构总览

```
distributed/
├── parallel_state.py          ← 核心：GroupCoordinator + 并行组访问器
├── communication_op.py        ← 通信操作封装
├── bootstrap.py               ← 分布式启动入口
├── parallel_state_wrapper.py  ← 轻量级并行状态
├── naive_distributed.py       ← 朴素分布式（文件系统信标）
├── communication_tags.py      ← 通信标签约定
├── utils.py                   ← 工具函数
└── device_communicators/      ← 设备级通信器实现
    ├── pynccl.py              ← PyNccl 通信器
    ├── custom_all_reduce.py   ← 自定义 all-reduce
    ├── mooncake_transfer_engine.py ← Mooncake RDMA
    ├── shm_broadcast.py       ← 共享内存广播
    ├── torch_symm_mem.py      ← 对称内存通信
    ├── npu_communicator.py    ← NPU 通信器
    └── ...
```

## 核心组件

### GroupCoordinator（`parallel_state.py`）

`GroupCoordinator` 是 SGLang 分布式通信的中枢，它封装了一个 PyTorch `ProcessGroup`，并提供了丰富的通信操作和多后端支持：

```python
class GroupCoordinator:
    def __init__(self, ...):
        # 核心进程组
        self.device_group: ProcessGroup   # 设备间通信（NCCL/HCCL）
        self.cpu_group: ProcessGroup      # CPU 通信（Gloo）

        # 可插拔通信器
        self.pynccl_comm: PyNcclCommunicator
        self.ca_comm: CustomAllreduce
        self.shm_broadcast: SHMBroadcaster
        self.mooncake: MooncakeTransferEngine
        self.symm_mem_comm: TorchSymmMemCommunicator

    # 通信原语
    def all_reduce(self, input_, op=ReduceOp.SUM):
        # 根据配置选择底层实现
        if self.ca_comm and should_use_ca:
            return self.ca_comm.all_reduce(input_)
        return self.device_group.all_reduce(input_)

    def all_gather(self, output, input_, ...)
    def reduce_scatter(self, output, input_, ...)
    def all_to_all_single(self, output, input_, ...)
    def broadcast(self, input_, src)
    def send(self, tensor, dst)
    def recv(self, tensor, src)
```

### 并行组访问器

SGLang 维护多个独立的并行组，通过顶层函数访问：

```python
get_tp_group()       # 张量并行组
get_pp_group()       # 流水线并行组
get_world_group()    # 全局通信组
get_attn_tp_group()  # 注意力 TP 组
get_moe_tp_group()   # MoE TP 组
get_moe_ep_group()   # MoE 专家并行组
get_moe_dp_group()   # MoE 数据并行组
```

### 通信操作封装（`communication_op.py`）

提供了命名的通信操作，隐藏 `GroupCoordinator` 的内部细节：

```python
# TP 通信
tensor_model_parallel_all_reduce(tensor)
tensor_model_parallel_all_gather(tensor, dim=-1)

# 注意力 TP
attention_tensor_model_parallel_all_reduce(tensor)

# MoE 通信
moe_tensor_model_parallel_all_reduce(tensor)
moe_tensor_model_parallel_all_gather(tensor)

# 融合操作
tensor_model_parallel_fused_allreduce_rmsnorm(tensor, ...)
```

### 分布式启动（`bootstrap.py`）

`init_torch_distributed()` 是 SGLang 分布式初始化的入口：

1. 解析分布式后端类型（NCCL/Gloo/Mooncake）
2. 调用 `torch.distributed.init_process_group()`
3. 调用 `initialize_model_parallel()` 创建各并行组
4. 配置自定义 all-reduce 标志

## 设备级通信器（`device_communicators/`）

| 通信器 | 用途 | 底层技术 |
|--------|------|---------|
| `PyNcclCommunicator` | 基础 NCCL 通信 | `torch.cuda.nccl` |
| `CustomAllreduce` | 自定义加速 all-reduce | CUDA 内核 |
| `PyMscclppCommunicator` | 微尺度集合通信 | MSCCL++ |
| `TorchSymmMemCommunicator` | 对称内存通信 | CUDA IPC |
| `TritonSymmMemAllGather` | Triton 对称内存 all-gather | Triton |
| `SharedMemoryBroadcaster` | 共享内存广播 | POSIX SHM |
| `MooncakeTransferEngine` | 跨节点 RDMA 传输 | Mooncake |
| `NPUCommunicator` | Ascend NPU 通信 | HCCL |
| `XPUCommunicator` | Intel XPU 通信 | oneCCL |

### 多平台通信后端一览

不同硬件平台使用不同的分布式通信后端和自定义通信器：

| 设备类型 | torch.distributed 后端 | 自定义 Communicator | 底层库 |
|---------|------------------------|-------------------|--------|
| CUDA | nccl | PyNccl | libnccl.so |
| ROCm/AMD | nccl（HIP 兼容层） | PyNccl | librccl.so |
| NPU/Ascend | hccl | NpuCommunicator | torch_npu |
| HPU/Habana | hccl | HpuCommunicator | htorch |
| XPU/Intel | xccl | XpuCommunicator | oneCCL |
| MUSA | mccl | PyNccl | libmccl.so |
| CPU | gloo | 无（直接 torch.dist） | Gloo |
| MLX/Apple | 无分布式支持 | N/A | N/A |

### 各平台并行能力

| 平台 | TP | PP | EP | DP | PD 分离 |
|------|----|----|----|----|--------|
| CUDA | ✅ NCCL | ✅ NCCL P2P | ✅ DeepEP/Mooncake | ✅ | ✅ Mooncake |
| ROCm | ✅ RCCL | ✅ RCCL | ⚠️ 部分 | ✅ | ❌ |
| NPU | ✅ HCCL | ✅ HCCL | ✅ AscendFuseEP | ✅ | ✅ Ascend |
| XPU | ✅ XCCL | ❌ | ❌ | ✅ | ❌ |
| HPU | ✅ HCCL | ❌ | ❌ | ✅ | ❌ |
| CPU | ✅ Gloo | ❌ | ❌ | ✅ | ❌ |
| MUSA | ✅ MCCL | ❌ | ❌ | ✅ | ❌ |
| MLX | ❌ | ❌ | ❌ | ❌ | ❌ |

## 通信标签（`communication_tags.py`）

定义了一组命名的标签常量，用于标识不同的通信操作类型，便于调试和 profiling：

```python
# 示例标签
FORWARD_ALL_REDUCE = 1
BACKWARD_ALL_REDUCE = 2
ALL_GATHER = 3
REDUCE_SCATTER = 4
```

## 学习产出

- 理解 `GroupCoordinator` 作为分布式通信中枢的设计
- 掌握 SGLang 的多并行组架构（TP/PP/DP/EP 各有独立组）
- 了解设备级通信器的可插拔设计
- 理解分布式启动的完整流程
