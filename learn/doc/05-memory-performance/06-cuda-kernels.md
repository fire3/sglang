# CUDA 内核开发

> 核心文件：`sgl-kernel/`（AOT 编译）、`python/sglang/jit_kernel/`（JIT 编译）

## 概述

SGLang 有两个内核包：**sgl-kernel**（AOT 预编译）和 **jit_kernel**（运行时编译）。两者服务于不同的场景，共同提供高性能的 GPU 计算能力。

## AOT vs JIT 对比

| 特性 | sgl-kernel（AOT） | jit_kernel（JIT） |
|------|------------------|------------------|
| 编译时机 | `pip install` 时 | 模型加载/首次使用时 |
| 分发方式 | PyPI 包（`sglang-kernel`） | 随 `sglang` 源码分发 |
| 内核数量 | ~200+ | ~100+ |
| 优化级别 | 最高（面向多个 sm 架构） | 当前硬件特化 |
| 开发语言 | CUDA C++ / HIP / Metal | CUDA C++ / Triton |
| 适用场景 | 标准算子、稳定内核 | 自定义融合、架构特化 |
| 调试难度 | 需要完整编译环境 | 运行时可修改 |

## sgl-kernel（AOT 编译包）

### 目录结构

```
sgl-kernel/
├── csrc/               ← CUDA/HIP 源码
│   ├── allreduce/      — 自定义 all-reduce
│   ├── attention/      — CUTLASS MLA、merge_attn_states
│   ├── cutlass_extensions/ — CUTLASS 3.x 混合输入 GEMM
│   ├── elementwise/    — 激活函数、RoPE、top-k
│   ├── gemm/           — FP8、INT8、AWQ、GPTQ、Marlin
│   ├── moe/            — MoE 内核、量化 MoE
│   ├── quantization/   — GGUF 量化
│   ├── mamba/          — 因果卷积 1D
│   ├── speculative/    — Eagle 工具、ngram
│   └── cpu/            — CPU 回退实现
├── python/sgl_kernel/  ← Python 绑定
│   ├── __init__.py     — 导出全部函数
│   ├── attention.py    — 注意力绑定
│   ├── flash_attn.py   — FlashAttention 绑定
│   ├── moe.py          — MoE 绑定
│   ├── gemm.py         — GEMM 绑定
│   └── ...
├── tests/              — ~50 个测试
├── benchmark/          — ~30 个基准
└── CMakeLists.txt      — 构建系统
```

### 主要内核分类

| 类别 | 内核 | 说明 |
|------|------|------|
| 注意力 | `flash_attn_varlen_func` | 变长 FlashAttention |
| 注意力 | `flash_attn_with_kvcache` | KV Cache 版注意力 |
| 注意力 | `flash_mla` | MLA 注意力（DeepSeek） |
| 注意力 | `merge_attn_states` | 合并注意力状态 |
| GEMM | FP8/INT8/AWQ/GPTQ/Marlin | 多种精度的矩阵乘法 |
| MoE | `fused_experts` | 融合 MoE 专家计算 |
| MoE | `topk_softmax` / `topk_sigmoid` | MoE 路由 |
| AllReduce | `custom_all_reduce` | 自定义 all-reduce |
| 元素级 | `silu_and_mul` | SiLU 激活 |
| 元素级 | `rmsnorm` | RMS 归一化 |
| 元素级 | `rotary_embedding` | RoPE 位置编码 |

### Python 绑定模式

```python
# python/sgl_kernel/__init__.py
# 每个内核通过 torch.library 注册为自定义算子
torch.ops.sgl_kernel.flash_attn_varlen_func(...)
torch.ops.sgl_kernel.rmsnorm(...)
torch.ops.sgl_kernel.fused_experts(...)
```

## jit_kernel（运行时编译）

已在阶段三的 [10-jit-kernel.md](../03-model-execution/10-jit-kernel.md) 中详细分析。这里重点补充与 sgl-kernel 的协作关系：

```
模型前向计算
    │
    ├── 标准操作 → sgl-kernel (AOT，高性能)
    │              ├── attention/flash_attn
    │              ├── linear/GEMM
    │              └── rmsnorm/activation
    │
    └── 定制操作 → jit_kernel (JIT，灵活)
                   ├── 模型特有的融合内核
                   ├── 新架构的临时实现
                   └── 调试/实验性内核
```

## 内核开发指南

添加新内核的推荐流程：

1. **先用 Triton 原型**（`jit_kernel/triton/`）验证正确性
2. **迁移到 CUTLASS/CUDA**（`sgl-kernel/csrc/`）获取最高性能
3. **添加 Python 绑定**（`sgl-kernel/python/sgl_kernel/`）
4. **编写测试**（`sgl-kernel/tests/`）
5. **编写基准**（`sgl-kernel/benchmark/`）

> 详细教程：`run_skill("add-sgl-kernel")` 和 `run_skill("add-jit-kernel")`

## 学习产出

- 理解 AOT（sgl-kernel）和 JIT（jit_kernel）两种内核编译模式
- 了解 sgl-kernel 的主要内核分类（Attention/GEMM/MoE/AllReduce/Elementwise）
- 掌握新内核开发的推荐流程：Triton → CUTLASS → 绑定 → 测试 → 基准
- 理解两套内核在推理管线中的协作关系
