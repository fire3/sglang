# JIT Kernel

> 核心文件：`python/sglang/jit_kernel/`

## 概述

`jit_kernel/` 目录包含 SGLang 中所有**运行时编译（JIT）的 CUDA 内核**。与 `sgl-kernel/`（AOT 预编译）不同，JIT 内核在模型加载或首次使用时编译，可以利用当前硬件的特定指令集生成最优代码。

这些内核覆盖了注意力（attention）、矩阵乘法（GEMM）、MoE、元素级操作、KV Cache 管理和多模态处理等关键计算任务。

## 目录结构

```
jit_kernel/
├── __main__.py              ← JIT 编译入口
├── csrc/                    ← CUDA C++ 源码（~200+ .cuh 文件）
│   ├── attention/           ← 注意力内核
│   ├── gemm/                ← GEMM 内核
│   ├── moe/                 ← MoE 内核
│   ├── elementwise/         ← 元素级操作
│   ├── kv_cache/            ← KV Cache 操作
│   ├── distributed/         ← 分布式通信
│   └── ...
├── flash_attn/              ← FlashAttention CUTLASS DSL 内核
├── triton/                  ← Triton JIT 内核
├── moe_*.py                 ← MoE wrapper 内核
├── cutedsl_*.py             ← CUTEdSL 内核
├── fp8_*.py / mxfp8.py      ← FP8 量化内核
├── rope.py / rmsnorm_hf.py  ← 元素级 OP 内核
├── kvcache.py               ← KV Cache 内核
├── dsv4/                    ← DeepSeek-V4 内核
├── dsa/                     ← Dynamic Sparse Attention 内核
└── tests/                   ← 内核正确性测试
```

## JIT 与 AOT 的对比

| 特性 | JIT Kernel（jit_kernel/） | AOT Kernel（sgl-kernel/） |
|------|--------------------------|--------------------------|
| 编译时机 | 运行时加载时 | 安装时（pip install） |
| 优化目标 | 当前硬件特性 | 预定义的架构集合 |
| 灵活性 | 可按需生成变体 | 固定实现 |
| 编译耗时 | 启动时一次性开销 | 安装时开销 |
| 适用场景 | 自定义融合内核、架构特化 | 标准算子、稳定内核 |

## 内核分类

### 注意力相关

| 内核 | 目录/文件 | 说明 |
|------|----------|------|
| FlashAttention CUTLASS DSL | `flash_attn/` | sm90/sm100 MLA 变体 |
| Dynamic Sparse Attention | `csrc/dsa/`、`dsa/` | 动态稀疏注意力 |
| DeepSeek-V4 注意力 | `csrc/deepseek_v4/`、`dsv4/` | 压缩/TopK/注意力 |
| KV Cache 注意力 | `csrc/attention/` | 前缀匹配注意力 |
| 线性注意力 | `csrc/attention/linear/` | GDN、KDA 等 |

### MoE 相关

| 内核 | 文件 | 说明 |
|------|------|------|
| MoE Permute | `moe_align_block_size.py` | token 排序到专家 |
| MoE Fused Gate | `moe_fused_gate.py` | 融合路由门控 |
| MoE TopK Sigmoid | `moe_topk_sigmoid.py` | top-k 选择 + sigmoid |
| MoE Finalize | `moe_finalize_fuse.py` | 输出合并 |

### 量化相关

| 内核 | 文件 | 说明 |
|------|------|------|
| FP8 量化 | `fp8_*.py` | W8A8 量化 |
| MXFP8 | `mxfp8.py` | MXFP8 格式 |
| Per-tensor FP8 | `per_tensor_quant_fp8.py` | 逐张量 FP8 |
| INT4/FP8 混合 | `int4fp8_utils.py` | 混合精度 |

### 元素级操作

| 内核 | 文件 | 说明 |
|------|------|------|
| RoPE | `rope.py` | 旋转位置编码 |
| RMSNorm | `rmsnorm_hf.py` | RMS 层归一化 |
| 融合 NLP 归一化 | `fused_eh_norm.py` | 融合归一化 |

### KV Cache 管理

| 内核 | 文件 | 说明 |
|------|------|------|
| 通用 KV Cache | `kvcache.py` | 缓存读写 |
| HiCache | `hicache.py` | 层次化缓存 |
| HiSparse | `hisparse.py` | 稀疏缓存 |
| KV Canary | `kv_canary/` | 缓存验证 |

### DeepSeek 专用

| 内核 | 目录 | 说明 |
|------|------|------|
| DSv4 压缩 | `dsv4/compress*.py` | MLA 潜空间压缩 |
| DSv4 TopK | `dsv4/topk*.py` | 稀疏 TopK |
| DSv4 注意力 | `dsv4/attention*.py` | 定制注意力 |
| DSv4 GEMM | `dsv4/gemm*.py` | 定制矩阵乘法 |
| DSv4 MoE | `dsv4/moe*.py` | 定制 MoE |

### 其他

| 内核 | 文件 | 说明 |
|------|------|------|
| Triton 内核 | `triton/` | 纯 Triton 实现 |
| 扩散模型 | `diffusion/` | Causal Conv3D, Group Norm |
| MiniMax | `minimax_*.py` | MiniMax 专用内核 |
| Inkling | `inkling_*.py` | Inkling 优化 |
| CUTEdSL | `cutedsl_*.py` | CUTEdSL 内核 |

## JIT 编译流程

```python
# __main__.py 中的典型编译流程
def compile_kernel(src_path, kernel_name):
    # 1. 读取 CUDA C++ 源码
    source = read_file(src_path)

    # 2. 应用编译时配置（如 sm 版本）
    compile_args = get_compile_args(device_capability())

    # 3. 使用 torch.utils.cpp_extension 编译
    module = torch.utils.cpp_extension.load_inline(
        name=kernel_name,
        cpp_sources=[],
        cuda_sources=[source],
        functions=[kernel_name],
        extra_cuda_cflags=compile_args,
    )

    # 4. 返回可调用的内核函数
    return getattr(module, kernel_name)
```

## 学习产出

- 理解 JIT Kernel 与 AOT Kernel 的区别和使用场景
- 了解 JIT 内核的编译流程（加载 → 编译 → 调用）
- 掌握 JIT 内核覆盖的主要计算领域（Attention、MoE、量化、KV Cache）
- 了解 DeepSeek 专用内核的组织方式（dsv4/）
- 为后续阶段五（性能优化）中更深入的 CUDA 内核分析打下基础
