# 模型执行器（Model Executor）

> 核心文件：`python/sglang/srt/model_executor/`

## 概述

`model_executor/` 是 SGLang 中**模型执行的编排中心**。它以 `ModelRunner` 为核心，连接了阶段二的 Scheduler（CPU 侧）和阶段三的模型前向传播（GPU 侧），负责管理模型实例、KV Cache、CUDA Graph 捕获/回放，以及前向传播的全生命周期。

## 架构总览

```
model_executor/
├── model_runner.py              ← 核心编排器（~73k 行）
├── forward_batch_info.py        ← ForwardBatch 数据类
├── forward_context.py           ← 线程本地前向上下文
├── mindspore_runner.py          ← MindSpore 分布式初始化（仅 NPU）
├── model_runner_components/     ← Runner 子组件
│   ├── attention_backend_setup.py
│   ├── cuda_graph_setup.py
│   ├── layer_setup.py
│   ├── load_model_utils.py
│   ├── moe_ep_setup.py
│   └── ...
├── runner/                      ← 前向执行器
│   ├── base_runner.py           ← BaseRunner 抽象
│   ├── eager_runner.py          ← 即时执行
│   ├── prefill_cuda_graph_runner.py
│   └── decode_cuda_graph_runner.py
└── runner_backend/              ← CUDA Graph 后端策略
    ├── full_cuda_graph_backend.py
    ├── breakable_cuda_graph_backend.py
    └── tc_piecewise_cuda_graph_backend.py

# 平台相关的目录（位于 model_executor 外部）
hardware_backend/                 ← 硬件后端目录
├── npu/                         ← Ascend NPU
│   ├── attention/              ← NPU 注意力后端（ascend_backend 等）
│   ├── graph_runner/           ← NPUGraphRunner
│   └── sampler/                ← NPU 采样内核
├── xpu/                         ← Intel XPU
│   ├── graph_runner/           ← XPUGraphRunner
│   └── attention/              ← XPU 注意力后端
└── musa/                        ← MUSA (DCU)
    └── attention/              ← MUSA 注意力后端

platforms/                        ← 平台抽象层
├── interface.py                 ← SRTPlatform 基类
├── device_mixin.py              ← DeviceMixin + PlatformEnum
├── cuda.py                      ← CudaSRTPlatform
├── rocm.py                      ← RocmSRTPlatform
└── cpu.py                       ← CpuSRTPlatform
```

## ModelRunner：核心编排器

`ModelRunner` 是整个模型执行的中枢，职责包括：

### 初始化阶段

```python
class ModelRunner:
    def __init__(self, ...):
        # 1. 加载模型
        self.model = load_model_with_memory_saver(...)
        #    → 调用 model_loader.get_model()

        # 2. 初始化 KV Cache 池
        kv_pool = KVPool(...)

        # 3. 构建注意力后端
        build_attention_backends(self.model, ...)

        # 4. 解析 PP 层分配
        ModelLayerInfo.resolve(self.model, ...)

        # 5. 设置 CUDA Graph 配置
        CudaGraphConfig(...)

        # 6. 初始化 MoE EP（如需要）
        init_lplb_solvers(...)

        # 7. 初始化权重同步
        WeightUpdater(...)
```

### 运行时前向传播

`ModelRunner` 从 Scheduler 接收 `ScheduleBatch`（CPU 侧），转换成 `ForwardBatch`（GPU 侧），执行模型前向：

```python
def forward(self, schedule_batch):
    # 1. 构建 ForwardBatch
    forward_batch = ForwardBatch.init_new(schedule_batch)

    # 2. 捕获 CUDA Graph（如需要且是首次）
    if not self.cuda_graph_captured and should_capture:
        capture_cuda_graphs(self.model, forward_batch)
        self.cuda_graph_captured = True

    # 3. 执行前向传播
    if use_cuda_graph:
        logits_output = self.run_with_cuda_graph(forward_batch)
    else:
        logits_output = self.run_with_eager(forward_batch)

    # 4. 返回 LogitsProcessorOutput
    return logits_output
```

### 前向模式（ForwardMode）

SGLang 定义了三种前向模式，由 `forward_batch_info.py` 中的 `ForwardMode` 枚举表示：

| 模式 | 说明 | 典型场景 |
|------|------|---------|
| `PREFILL` | 首次推理，处理整个输入序列 | 新请求的第一次推理 |
| `DECODE` | 逐个 token 生成 | 后续的每个推理步骤 |
| `EXTEND` | 扩展已有前缀的新内容 | 多轮对话中追加新消息 |

`ForwardMode` 影响注意力后端的选择（prefill 用 FlashInfer 的 prefill 内核，decode 用 decode 内核）。

## ForwardBatch：CPU→GPU 的桥梁

`ForwardBatch` 是将 Scheduler 的调度决策传递到 GPU 的关键数据结构：

```python
@dataclass
class ForwardBatch:
    forward_mode: ForwardMode
    input_ids: torch.Tensor          # token IDs
    positions: torch.Tensor          # 位置编码
    req_pool_indices: torch.Tensor   # 请求池索引
    seq_lens: torch.Tensor           # 序列长度
    attn_backend: ...                # 注意力后端实例
    # ... 以及其他 GPU 侧的 batch 元数据
```

`ForwardBatch` 中的张量都在 GPU 上，可以直接用于模型前向计算。

## CUDA Graph 支持

CUDA Graph 是 SGLang 性能优化的关键。`model_runner_components/cuda_graph_setup.py` 负责：

1. **捕获**：使用 `torch.cuda.CUDAGraph` 捕获模型 decode 阶段的完整计算图
2. **回放**：在推理时使用相同的图，跳过 PyTorch 调度开销
3. **管理**：维护不同 batch size / seq len 组合的图缓存

三种 CUDA Graph 后端策略：

| 后端 | 说明 | 适用场景 |
|------|------|---------|
| `full_cuda_graph_backend` | 单一大图 | 稳定 batch size |
| `breakable_cuda_graph_backend` | 支持提前退出 | 变长序列 |
| `tc_piecewise_cuda_graph_backend` | 分段编译 | torch.compile 集成 |

## 多平台支持（Multi-Platform）

SGLang 不仅支持 NVIDIA CUDA，还通过**分层平台抽象**支持多种硬件后端，包括 Ascend NPU（华为）、Intel XPU、AMD ROCm、MUSA（DCU）和 CPU 推理。

### 平台抽象层（`platforms/`）

`python/sglang/srt/platforms/` 定义了统一平台接口，解决不同硬件的差异化需求：

| 文件 | 平台 | 关键能力 |
|------|------|---------|
| `interface.py` | `SRTPlatform` 基类 | 定义 `support_cuda_graph()`、`supports_fp8()`、`get_default_attention_backend()` 等抽象接口 |
| `cuda.py` | `CudaSRTPlatform` | 支持 FP8、CUDA Graph、Piecewise Graph |
| `rocm.py` | `RocmSRTPlatform` | 继承 `CudaDeviceMixin`（共用 `torch.cuda` HIP shim），保守默认值 |
| `cpu.py` | `CpuSRTPlatform` | 全部返回 False，使用 gloo 分布式后端 |
| `device_mixin.py` | `DeviceMixin` | `PlatformEnum`（CUDA/ROCM/CPU/XPU/MUSA/NPU/TPU/MPS/OOT）+ 查询方法 |

平台自动发现（`__init__.py`）：
```python
# 优先级：SGLANG_USE_CPU_ENGINE → CUDA 可用 → ROCm(hip) → 回退基类
# OOT 插件通过 entry_points "sglang.srt.platforms" 注册
```

### 平台检测函数（遗留机制）

位于 `python/sglang/srt/utils/common.py`，在 `layers/` 和 `model_executor/` 中被广泛使用（200+ 处）：

| 函数 | 检测方式 | 影响范围 |
|------|---------|---------|
| `is_cuda()` | `torch.cuda.is_available() and torch.version.cuda` | 默认 CUDA 路径 |
| `is_hip()` | `torch.version.hip is not None` | ROCm 分支 |
| `is_npu()` | `hasattr(torch, "npu")` | Ascend NPU 分支 |
| `is_xpu()` | `hasattr(torch, "xpu")` | Intel XPU 分支 |
| `is_musa()` | `torch.version.musa` | MUSA DCU 分支 |
| `is_cpu()` | `SGLANG_USE_CPU_ENGINE=1` | CPU 推理 |

代码库正处于**双层平台过渡期**：遗留的 `is_*()` 函数驱动绝大多数平台分支，新的 `current_platform` 单例提供更清晰的 OOT 插件支持。

### 平台对比：模型执行核心差异

下图展示了各平台在模型执行器关键环节的实现差异：

```
                       ┌────────────────────────────────────────────────────────────┐
                       │                    model_runner.py                         │
                       │  初始化 → 前向传播 → 结果返回                               │
                       └────┬──────────┬──────────┬──────────┬──────────┬──────────┘
                            │          │          │          │          │
         ┌──────────────────┼──────────┼──────────┼──────────┼──────────┼──────────┐
         │       CUDA       │   ROCm   │   NPU    │   XPU    │   MUSA   │   CPU    │
─────────┼──────────────────┼──────────┼──────────┼──────────┼──────────┼──────────┤
Graph    │ 支持              │ 不支持   │ NPU      │ XPU      │ 不支持   │ 不支持   │
Runner   │ CUDA Graph       │          │ Graph    │ Graph    │          │          │
─────────┼──────────────────┼──────────┼──────────┼──────────┼──────────┼──────────┤
默认     │ FlashInfer /     │ 同CUDA  │ Ascend   │ Intel    │ MUSA     │ torch    │
注意力   │ FlashAttention   │ (HIP)   │ 后端     │ AMX 后端 │ FlashAttn│ SDPA     │
─────────┼──────────────────┼──────────┼──────────┼──────────┼──────────┼──────────┤
FP8 支持 │ ✓                │ ✗        │ ✗        │ ✗        │ ✗        │ ✗        │
─────────┼──────────────────┼──────────┼──────────┼──────────┼──────────┼──────────┤
Piecewise│ 支持              │ ✗        │ 支持     │ 支持     │ ✗        │ ✗        │
编译     │                  │          │ (NPU)    │ (XPU)    │          │          │
─────────┼──────────────────┼──────────┼──────────┼──────────┼──────────┼──────────┤
专用     │ 标准 Inductor    │ 同CUDA  │ 昇腾     │ Intel    │ —        │ —        │
编译器   │                  │          │ CANN     │ oneDNN   │          │          │
─────────┼──────────────────┼──────────┼──────────┼──────────┼──────────┼──────────┤
分布式   │ NCCL             │ RCCL     │ HCCL     │ oneCCL   │ —        │ Gloo     │
通信     │                  │          │          │          │          │          │
─────────┼──────────────────┼──────────┼──────────┼──────────┼──────────┼──────────┤
量化     │ FP8/INT4/AWQ/    │ 同CUDA  │ NPU      │ —        │ —        │ —        │
方案     │ GPTQ/GGUF...     │ (受限)   │ MXFP4    │          │          │          │
─────────┴──────────────────┴──────────┴──────────┴──────────┴──────────┴──────────┘
```

### Graph Runner 的平台分发

`cuda_graph_setup.py` 根据设备类型选择对应的 Graph Runner：

```python
# cuda_graph_setup.py 中的分发逻辑
graph_runner_map = {
    "cuda": DecodeCudaGraphRunner,
    "npu":  NPUGraphRunner,       # hardware_backend/npu/graph_runner/
    "xpu":  XPUGraphRunner,       # hardware_backend/xpu/graph_runner/
    "musa": DecodeCudaGraphRunner, # 复用 CUDA 路径
    "cpu":  DecodeCudaGraphRunner, # CPU 回退
}
```

各平台 Graph Runner 的位置和实现：

| 平台 | Graph Runner | 文件路径 | 实现差异 |
|------|-------------|---------|---------|
| CUDA | `DecodeCudaGraphRunner` | `runner/decode_cuda_graph_runner.py` | 标准 CUDA Graph 捕获 |
| NPU  | `NPUGraphRunner` | `hardware_backend/npu/graph_runner/` | 华为昇腾专用图捕获，支持 `torch_npu.graph` |
| XPU  | `XPUGraphRunner` | `hardware_backend/xpu/graph_runner/` | Intel XPU 图捕获 |
| ROCm | 无独立实现 | — | 共享 `CudaDeviceMixin`，但 `support_cuda_graph()` 返回 False，走 eager 路径 |

### NPU（Ascend）特有的 MindSpore 集成

`mindspore_runner.py` 仅在 `model_impl=MINDSPORE` 且 `is_npu()` 时激活。它的职责**不是**执行模型前向，而是初始化 MindSpore 分布式运行时：

```python
# mindspore_runner.py 的核心功能
def init_mindspore_env():
    # 1. 设置 MindSpore 环境变量
    os.environ["MS_ROLE"] = "MS_WORKER"
    os.environ["MS_WORKER_NUM"] = str(world_size)

    # 2. 初始化 Ascend 设备
    ms.set_device("Ascend", local_rank)

    # 3. 复用已有的 torch HCCL 通信器
    #    → 从 torch 进程组提取 hccl 句柄
    #    → 传入 MindSpore create_group()
    #    → 实现 torch + MindSpore 共享同一个通信环
    reuse_hccl_comm(torch_group, ms_group)
```

这种设计使得 SGLang 的模型定义（PyTorch）与 MindSpore 后端可以共存于同一分布式环境中。

### 注意力后端的平台分发

`RadixAttention` 在运行时通过 `attention_registry.py` 根据平台选择后端：

```python
# AttentionArch.dsv4 的分发示例
if _is_npu:
    backend_cls = AscendAttnBackend        # NPU 专用
elif _is_hip:
    backend_cls = DeepseekV4HipRadixBackend # ROCm 专用
else:
    backend_cls = DeepseekV4AttnBackend     # CUDA 默认
```

### MultiPlatformOp：算子级平台分发

`layers/utils/multi_platform.py` 中的 `MultiPlatformOp` 提供了算子级别的多平台路由：

```python
class MultiPlatformOp:
    def forward(self, *args, **kwargs):
        # 按优先级尝试各平台实现
        if is_cuda():    return self.forward_cuda(*args, **kwargs)
        if is_hip():     return self.forward_hip(*args, **kwargs)   # → 委托给 forward_cuda
        if is_npu():     return self.forward_npu(*args, **kwargs)   # → 委托给 forward_native
        if is_xpu():     return self.forward_xpu(*args, **kwargs)   # → 委托给 forward_native
        if is_musa():    return self.forward_musa(*args, **kwargs)  # → 委托给 forward_native
        if is_cpu():     return self.forward_cpu(*args, **kwargs)   # → 委托给 forward_native
        # OOT 平台通过 current_platform.get_dispatch_key_name() 查找
        return self._oot_forward_registry[key](*args, **kwargs)
```

关键设计：ROCm 的 `forward_hip()` 委托给 `forward_cuda()`，因为 AMD ROCm 兼容 CUDA 编程模型。NPU/XPU/MUSA/CPU 则委托给 `forward_native()`（纯 PyTorch 实现）。

### 各平台在模型执行中的要点总结

| 方面 | CUDA（NVIDIA） | ROCm（AMD） | NPU（Ascend） | XPU（Intel） | MUSA（DCU） | CPU |
|------|----------------|-------------|---------------|--------------|-------------|-----|
| 推理性能 | ★★★★★ | ★★★★☆ | ★★★★☆ | ★★★☆☆ | ★★★☆☆ | ★★☆☆☆ |
| 功能完整度 | 100%（参考实现） | ~80% | ~75% | ~60% | ~50% | ~40% |
| Graph 加速 | 完整 CUDA Graph | 不支持（Eager） | NPU Graph | XPU Graph | 不支持 | 不支持 |
| 注意力后端 | 15+ 种选择 | FlashInfer(HIP) | Ascend 定制 | Intel AMX | MUSA FlashAttn | torch SDPA |
| 分布式后端 | NCCL | RCCL | HCCL | oneCCL | — | Gloo |
| 特有组件 | — | — | MindSpore Runner<br>NPU MXFP4 量化 | XPU piecewise 编译 | — | — |

## 前向执行器（runner/）

`BaseRunner` 定义前向执行的接口：

| 实现 | 说明 |
|------|------|
| `eager_runner` | 即时执行，每次调用都经过完整 PyTorch 调度 |
| `prefill_cuda_graph_runner` | Prefill 阶段的 CUDA Graph 加速 |
| `decode_cuda_graph_runner` | Decode 阶段的 CUDA Graph 加速 |

## 子组件详解

### `attention_backend_setup.py`

在模型加载后根据 `ModelConfig.AttentionArch` 选择并初始化注意力后端：

```python
def build_attention_backends(model, ...):
    arch = model_config.attention_arch
    backend_cls = AttentionRegistry.get(arch)
    attn_backend = backend_cls(...)
    # 存入 ForwardContext 供 RadixAttention 运行时使用
```

### `layer_setup.py`

`ModelLayerInfo` 解析模型的层次结构，确定当前 PP rank 负责哪些层：

- 通过遍历模型的 `named_modules()` 识别所有 `DecoderLayer` 类模块
- 计算 `start_layer` / `end_layer` 索引
- 为 CUDA Graph 捕获提供层级别的元数据

### `load_model_utils.py`

封装模型加载过程中与内存管理相关的逻辑：

- `load_model_with_memory_saver()`：在加载模型时预留 KV Cache 内存
- `build_load_config()`：构建 `LoadConfig` 参数
- `load_kv_cache_scales()`：加载 KV Cache 量化缩放因子

### `weight_updater.py`

`WeightUpdater` 处理运行时的权重更新（如 LoRA 适配器的热加载），通过 `weight_sync/` 模块的通信原语完成。

## 完整执行时序

```
Scheduler (CPU)
    │
    ├── ScheduleBatch 构建
    │
    ▼
ModelRunner.forward(ScheduleBatch)
    │
    ├── ForwardBatch.init_new()        ← CPU→GPU 数据传输
    │
    ├── CUDA Graph 捕获/回放决策
    │
    ├── model.forward(                ← 模型前向（GPU）
    │     input_ids,
    │     positions,
    │     forward_batch,
    │   )
    │   │
    │   ├── embed_tokens(input_ids)
    │   ├── for each layer:
    │   │     ├── RadixAttention.forward()
    │   │     │     └── get_attn_backend().forward()
    │   │     └── MLP / MoE.forward()
    │   └── lm_head(hidden_states)
    │
    ├── LogitsProcessor.process()
    │     └── Sampler.sample()
    │
    └── LogitsProcessorOutput
          │
          ▼
    Scheduler (CPU)  ← GPU→CPU 结果回传
```

## 关键文件清单

| 文件 | 行数 | 说明 |
|------|------|------|
| `model_runner.py` | ~73k | 核心编排器 |
| `forward_batch_info.py` | ~600 | ForwardBatch 和 ForwardMode |
| `forward_context.py` | ~200 | 线程本地上下文 |
| `model_runner_components/attention_backend_setup.py` | ~300 | 注意力后端初始化 |
| `model_runner_components/cuda_graph_setup.py` | ~500 | CUDA Graph 捕获 |
| `model_runner_components/layer_setup.py` | ~200 | 层分配 |
| `model_runner_components/load_model_utils.py` | ~300 | 模型加载工具 |
| `runner/eager_runner.py` | ~200 | 即时执行器 |
| `runner/prefill_cuda_graph_runner.py` | ~300 | Prefill Graph 执行器 |
| `runner/decode_cuda_graph_runner.py` | ~500 | Decode Graph 执行器 |

## 学习产出

- 理解 `ModelRunner` 作为模型执行中枢的职责
- 理解 `ForwardBatch` 作为 CPU→GPU 桥梁的数据结构设计
- 理解三种 ForwardMode（Prefill / Decode / Extend）的区别
- 理解 CUDA Graph 的三种后端策略及应用场景
- 掌握 TP Worker 内部从 ScheduleBatch 到 LogitsProcessorOutput 的完整执行链路
- **理解 SGLang 的多平台架构**：`platforms/` 抽象层 vs 遗留 `is_*()` 检测函数
- **了解六种平台（CUDA/ROCm/NPU/XPU/MUSA/CPU）在模型执行中的核心差异**
- **掌握 Graph Runner 的平台分发机制和 MindSpore 集成的特殊设计**
