# 模型加载（Model Loading）

> 核心文件：`python/sglang/srt/model_loader/`

## 概述

模型加载是推理管线的第一步：将预训练权重从磁盘加载到 GPU 上，并实例化对应的 `nn.Module` 模型对象。SGLang 的模型加载系统继承了 vLLM 的设计，并做了大量定制化扩展，支持 HuggingFace、GGUF、BitsAndBytes、Sharded State 等多种加载格式。

## 架构总览

```
get_model()                                     ← 入口
    │
    ▼
get_model_loader()                              ← 根据 LoadFormat 选择具体加载器
    │
    ├── DummyModelLoader       ── 虚拟权重（测试用）
    ├── ShardedStateLoader     ── 分片状态加载
    ├── GGUFModelLoader         ── GGUF 格式
    ├── BitsAndBytesModelLoader ── 4-bit 量化
    ├── IncModelLoader          ── AutoRound 量化
    ├── ModelOptModelLoader     ── ModelOpt 量化
    ├── LayeredModelLoader      ── 分层加载
    └── DefaultModelLoader      ── 默认（HF SafeTensors）
        │
        ▼
    loader.load_model()
        │
        ├── 1. 解析模型架构 → get_model_architecture()
        ├── 2. 实例化模型类 → model_cls(...)
        ├── 3. 加载权重     → load_weights()
        │      └── AutoWeightsLoader.auto_load()
        ├── 4. 后处理       → post_load_weights() (MLA 等)
        └── 5. GPU 上下     → model.cuda() / to(device)
```

## 核心流程详解

### 1. 入口：`get_model()`

位于 `model_loader/__init__.py`，是整个加载的顶层入口：

```python
def get_model(
    *,
    model_config: ModelConfig,
    load_config: LoadConfig,
    device_config: DeviceConfig,
) -> nn.Module:
    loader = get_model_loader(load_config, model_config)
    return loader.load_model(
        model_config=model_config,
        device_config=device_config,
    )
```

`ModelRunner` 在初始化时调用此函数。

### 2. 加载器选择：`get_model_loader()`

根据 `LoadConfig.load_format` 选择具体的加载器子类。加载格式（`LoadFormat`）包括：

| 格式 | 加载器 | 用途 |
|------|--------|------|
| `DUMMY` | `DummyModelLoader` | 测试用，不加载真实权重 |
| `SHARDED_STATE` | `ShardedStateLoader` | 分片 checkpoint 状态 |
| `BITSANDBYTES` | `BitsAndBytesModelLoader` | 4-bit QLoRA 量化 |
| `GGUF` | `GGUFModelLoader` | GGUF 格式（llama.cpp 生态） |
| `LAYERED` | `LayeredModelLoader` | 分层加载 |
| `AUTO` / 默认 | `DefaultModelLoader` | 标准 HF SafeTensors 加载 |

### 3. 模型架构解析：`get_model_architecture()`

位于 `model_loader/utils.py`，核心逻辑：

1. **读取 HuggingFace config** 中的 `architectures` 字段（如 `["LlamaForCausalLM"]`）
2. **查询 ModelRegistry**，检查 SGLang 是否有原生实现（`get_supported_archs()`）
3. **三种解析路径**：
   - `ModelImpl.SGLANG`：使用原生实现（如 `sglang/srt/models/llama.py`）
   - `ModelImpl.TRANSFORMERS`：回退到 HuggingFace transformers 实现
   - `ModelImpl.MINDSPORE`：使用 MindSpore 后端
4. 返回 `(model_cls, resolved_arch)` 元组

关键设计：每类模型的 `EntryClass` 列表定义了该模型文件支持哪些 HuggingFace architecture 名称，实现自动注册。

### 4. 权重加载：AutoWeightsLoader

位于 `model_loader/auto_loader.py` 和 `models/utils.py`，是 SGLang 的核心加载引擎：

- **`AutoWeightsLoader`**：自动遍历模型的所有参数，匹配 checkpoint 中的权重名称，逐张量加载
- **`StackedParamsDispatch`**：处理**融合参数的路由**，例如将 checkpoint 中的 `q_proj`、`k_proj`、`v_proj` 三个独立权重映射到融合后的 `qkv_proj` 参数的对应分片
- **`WeightsMapper`**：权重名称映射器，处理不同 checkpoint 格式间的命名差异

```python
# 标准 QKV 映射示例
STANDARD_QKV_MAPPING = StackedParamsDispatch([
    ("qkv_proj", "q_proj", "q"),   # q_proj → qkv_proj 的 q 分片
    ("qkv_proj", "k_proj", "k"),   # k_proj → qkv_proj 的 k 分片
    ("qkv_proj", "v_proj", "v"),   # v_proj → qkv_proj 的 v 分片
])
```

**Post-Load 扩展**：部分模型（如 DeepSeek MLA）需要在权重加载后进行额外的 GPU 衍生计算（如分解 `w_kc` / `w_vc`），这通过 `load_weights(..., run_post_load=True)` + `post_load_weights()` 两阶段协议实现。

### 5. 权重下载工具：`weight_utils.py`

提供多种权重迭代器：

- `safetensors_weights_iterator` — SafeTensors 格式迭代器
- `pt_weights_iterator` — PyTorch pickle 格式迭代器
- `buffered_multi_thread_safetensors_weights_iterator` — 多线程缓冲加载
- `gguf_quant_weights_iterator` — GGUF 量化权重
- `download_weights_from_hf` — 从 HuggingFace Hub 下载
- `initialize_dummy_weights` — 初始化虚拟权重

### 6. 远程实例权重加载

SGLang 支持多节点部署，通过 NCCL 进行节点间的权重传输：

- `remote_instance_weight_loader_utils.py` 封装了：
  - `RemoteInstanceWeightLoaderBackend`：远程实例权重传输后端
  - `register_memory_region`：注册跨节点内存区域
  - `trigger_transferring_weights_request`：触发权重传输请求

## 加载流程中的关键设计决策

### 设备上下文管理

`device_loading_context()` 上下文管理器负责在加载期间将参数临时移到目标设备，加载完成后恢复原位。这是为了兼容不同的加载格式和量化方案。

### 异步加载

通过 `should_async_load()` 判断：CPU 上的大张量适合用线程池异步加载（重叠 H2D 拷贝），设备上的张量则同步加载以避免 GIL 开销。

### 量化感知加载

不同的量化方案需要不同的加载路径：
- ModelOpt 量化有自己的量化-导出流水线（`ModelOptModelLoader`）
- GGUF 格式自带量化信息
- BitsAndBytes 使用 `IncModelLoader`

## 加载模式（LoadFormat）

| 模式 | 说明 | 典型场景 |
|------|------|---------|
| `AUTO` | 自动检测格式（默认） | 大多数场景 |
| `SAFETENSORS` | 显式使用 SafeTensors | HF 模型 |
| `GGUF` | GGUF 格式 | llama.cpp 兼容 |
| `BITSANDBYTES` | 4-bit 量化 | 低显存推理 |
| `SHARDED_STATE` | 预分片状态 | 大规模分布式 |
| `DUMMY` | 空权重 | 调试/测试 |

## 与阶段二的关联

模型加载发生在 `ModelRunner` 初始化阶段，**在服务器启动时执行一次**（除非后续有 LoRA 权重热更新）。它是阶段二中启动流程的关键组成部分：

```
launch_server.py
    → Engine.__init__
        → ModelRunner.__init__
            → get_model()        ← 这里（阶段三）
                → load_weights()
```

## 关键文件清单

| 文件 | 行数 | 说明 |
|------|------|------|
| `model_loader/__init__.py` | ~40 | `get_model()` 入口 |
| `model_loader/loader.py` | ~3500 | `BaseModelLoader` 基类 + 所有具体加载器 |
| `model_loader/auto_loader.py` | ~500 | `AutoWeightsLoader`、`StackedParamsDispatch` |
| `model_loader/weight_utils.py` | ~600 | 权重下载和迭代器工具 |
| `model_loader/utils.py` | ~350 | 模型架构解析、`get_model_architecture()` |
| `model_loader/remote_instance_weight_loader_utils.py` | ~200 | 远程实例权重传输 |

## 学习产出

- 理解 `get_model()` → `get_model_architecture()` → `load_weights()` 的完整链路
- 理解 `StackedParamsDispatch` 如何处理融合参数的权重映射
- 理解三种模型实现（SGLang native / Transformers / MindSpore）的选择策略
- 了解 SGLang 如何处理不同量化方案的权重加载
