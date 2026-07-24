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
