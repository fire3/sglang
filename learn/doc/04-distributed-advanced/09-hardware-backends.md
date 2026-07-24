# 硬件后端（Hardware Backend）

> 核心文件：`python/sglang/srt/hardware_backend/`

## 概述

`hardware_backend/` 目录包含针对各硬件平台优化的后端实现。与 `platforms/` 的抽象接口层不同，这里提供的是**具体实现**——包括注意力内核、MoE 路由、量化方法和图执行器等。

## 硬件后端总览

```
hardware_backend/
├── gpu/              ← NVIDIA GPU（CUDA）
├── npu/              ← Ascend NPU（华为）
├── xpu/              ← Intel XPU
├── cpu/              ← Intel CPU / AMX
├── musa/             ← Moore Threads MUSA（国产 GPU）
└── mlx/              ← Apple Silicon MLX（Mac）
```

## NVIDIA GPU（`gpu/`）

NVIDIA 后端提供基于 CUDA 的线性层内核：

- `AWQLinearKernel` — AWQ 量化线性层
- `AWQMarlinLinearKernel` — Marlin 优化的 AWQ
- `GPTQLinearKernel` / `GPTQMarlinLinearKernel` — GPTQ 量化
- `GPTQMarlinMoEKernel` — MoE 专用的 Marlin 内核

## Ascend NPU（`npu/`）

Ascend NPU 是 SGLang 中**最复杂**的硬件后端，提供完整的推理能力：

| 组件 | 实现 | 说明 |
|------|------|------|
| 注意力 | `AscendAttnBackend` | 标准 Ascend 注意力 |
| 注意力 | `DeepseekV4AscendAttnBackend` | DeepSeek-V4 MLA 注意力 |
| 图执行 | `NPUGraphRunner` | NPU 图捕获与回放 |
| 图后端 | `NPUCudaGraphBackend` | NPU 版本的 CUDA Graph |
| KV 池 | `NPUPagedTokenToKVPoolAllocator` | 分页 KV Cache 管理器 |
| KV 池 | `NPUMHATokenToKVPool` / `NPUMLATokenToKVPool` | MHA 和 MLA 各自的池 |
| MoE | `NPUMoEInitRouting` | NPU MoE 初始化路由 |
| MoE | `NPUSwiglu` | NPU SwiGLU 激活 |
| MoE | `NPUFinalizeRouting` | NPU 最终路由合并 |
| 量化 | `NPUW8A8Int8LinearMethod` | INT8 量化 |
| 量化 | `NPUMXFP4LinearMethod` | MXFP4 量化 |
| 量化 | `NPUW4A4Int4MoEMethod` | MoE W4A4 量化 |

NPU 后端的**分页 KV Cache 分配器**针对昇腾的内存架构做了定制优化：

```python
class NPUPagedTokenToKVPoolAllocator:
    def allocate(self, req):
        # 昇腾特化的内存分配策略
        # 处理大页对齐、连续内存要求等
        block = self.pool.alloc_contiguous(req.num_blocks)
        return block
```

## Intel XPU（`xpu/`）

Intel XPU（包括 Intel Data Center GPU Max 系列）后端：

- `XPUGraphRunner` — XPU 图执行器
- `FullXPUGraphBackend` — XPU 全覆盖图后端
- 自定义 FLA（Flash Linear Attention）内核：
  - `chunk_delta_h` — 分块增量隐藏状态
  - `chunk_fwd` — 分块前向
  - `fused_sigmoid_gating_recurrent` — 融合 Sigmoid 门控循环

## Intel CPU / AMX（`cpu/`）

CPU 后端利用 Intel AMX（Advanced Matrix Extensions）加速量化推理：

- `AWQIntelAMXLinearKernel` — Intel AMX 优化的 AWQ
- `GPTQIntelAMXLinearKernel` — Intel AMX 优化的 GPTQ

## Moore Threads MUSA（`musa/`）

MUSA（Moore Threads 的 CUDA 兼容层）后端子：

- `MusaFlashAttentionBackend` — MUSA FlashAttention
- `MusaFlashAttentionMultiStepBackend` — 多步 MUSA 注意力

## Apple Silicon MLX（`mlx/`）

Apple Silicon（Mac）后端使用 MLX 框架实现完整的模型执行能力：

| 组件 | 说明 |
|------|------|
| `MlxModelRunner` | MLX 版本的 ModelRunner |
| `MlxTpModelWorker` | MLX TP Worker |
| `MLXAttentionWrapper` | MLX 注意力封装 |
| `ContiguousAttentionKVCache` | 连续 KV Cache |
| `PoolBackedAttentionKVCache` | 池化 KV Cache |
| `FusedSwitchSwiGLU` | 融合 Switch SwiGLU |
| `MlxAOTKernelRegistry` | MLX AOT 内核注册表 |

MLX 后端将 PyTorch 模型移植到 Apple Silicon 的 Metal 后端上运行，利用 MPS（Metal Performance Shaders）加速。

## 学习产出

- 了解 SGLang 支持的六个硬件后端（GPU/NPU/XPU/CPU/MUSA/MLX）
- 理解 NPU 后端的完整组件体系（注意力/MoE/量化/图执行）
- 了解各后端的特化优化方向
- 掌握硬件后端与平台抽象层（`platforms/`）的关系与区别
