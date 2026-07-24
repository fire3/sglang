# 多 LoRA 支持

> 核心文件：`python/sglang/srt/lora/`

## 概述

LoRA（Low-Rank Adaptation）是一种高效的模型微调方法，通过注入少量可训练参数适配特定任务。SGLang 的 LoRA 系统支持在推理时动态加载和切换多个 LoRA 适配器，无需重启服务。

## 架构总览

```
lora/
├── lora_manager.py       ← LoRAManager（核心编排器）
├── layers.py             ← BaseLayerWithLoRA（模块替换）
├── lora.py               ← LoRALayer、LoRAAdapter 数据结构
├── mem_pool.py           ← LoRAMemoryPool（权重内存管理）
├── lora_config.py        ← LoRAConfig 配置
├── lora_registry.py      ← LoRARef 注册表
├── utils.py              ← LoRABatchInfo 等工具
├── backend/              ← 计算后端
│   ├── triton_backend.py ← Triton LoRA 内核
│   ├── torch_backend.py  ← PyTorch 回退
│   ├── chunked_backend.py← 分块 LoRA
│   └── ascend_backend.py ← Ascend NPU 后端
└── marlin_lora_temp/     ← Marlin 4-bit LoRA 模板
```

## LoRA 在推理中的生命周期

```
启动时：
  1. 加载 LoRA 适配器权重到 CPU
  2. 自动检测目标模块（auto_detect_lora_target_modules）
  3. 用 BaseLayerWithLoRA 包装替换基础模型的目标模块

推理时：
  4. Scheduler 为每个请求指定 lora_path
  5. LoRAManager 选择活跃适配器（max_loras_per_batch）
  6. 将适配器权重传输到 GPU（LoRAMemoryPool）
  7. LoRA 后端执行批量 A/B 矩阵乘法
```

## LoRAManager（`lora_manager.py`）

`LoRAManager` 是 LoRA 系统的核心编排器：

```python
class LoRAManager:
    def __init__(self, model, server_args):
        # 1. 自动检测可应用 LoRA 的目标模块
        self.target_modules = auto_detect_lora_target_modules(model)

        # 2. 替换基础模型的对应模块
        for name, module in model.named_modules():
            if name in self.target_modules:
                replace_with_lora_wrapper(module)

        # 3. 初始化内存池
        self.memory_pool = LoRAMemoryPool(...)

    def schedule_loras(self, batch):
        # 选择当前批次需要加载的 LoRA 适配器
        active_adapters = select_top_k(batch.lora_ids, max_loras_per_batch)

        # 将权重传输到 GPU
        for adapter in active_adapters:
            self.memory_pool.transfer_to_device(adapter)
```

## LoRA 内存管理（`mem_pool.py`）

`LoRAMemoryPool` 管理 LoRA 权重在 CPU 和 GPU 间的传输，支持 CUDA Graph 对齐：

- **Pinned CPU 内存**：预分配固定的 CPU 缓冲区，加速 H2D 传输
- **GPU 工作区**：每个活跃适配器的工作区
- **权重批处理**：多个适配器的权重合并为 batch，减少内核启动次数

## LoRA 计算后端

| 后端 | 说明 | 性能 |
|------|------|------|
| `TritonLoRABackend` | Triton 内核（首选） | ★★★★★ |
| `ChunkedLoRABackend` | 分块计算 | ★★★★☆ |
| `TorchLoRABackend` | PyTorch 回退 | ★★★☆☆ |
| `AscendLoRABackend` | Ascend NPU 优化 | ★★★☆☆ |

## LoRA 层替换（`layers.py`）

`BaseLayerWithLoRA` 是替换目标模块的包装类，每个目标模块类型有对应的子类：

| 包装类 | 替换目标 | 说明 |
|--------|---------|------|
| `QKVParallelLinearWithLoRA` | `qkv_proj` | QKV 投影 + LoRA |
| `GateUpParallelLinearWithLoRA` | `gate_up_proj` | 门控+上投影 |
| `RowParallelLinearWithLoRA` | `o_proj`, `down_proj` | 输出投影 |
| `VocabParallelEmbeddingWithLoRA` | `embed_tokens` | 词嵌入 |
| `ParallelLMHeadWithLoRA` | `lm_head` | 语言模型头 |
| `FusedMoEWithLoRA` | MoE 层 | MoE 专家的 LoRA |

## 学习产出

- 理解 LoRA 适配器在推理时的动态加载流程
- 掌握 `LoRAManager` 的适配器选择和调度逻辑
- 了解 `LoRAMemoryPool` 的 CPU/GPU 内存管理
- 了解四种 LoRA 计算后端的选型
- 理解 `BaseLayerWithLoRA` 如何包装替换目标模块
