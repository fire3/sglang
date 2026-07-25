# 编译优化（Compilation）

> 核心文件：`python/sglang/srt/compilation/`

## 概述

SGLang 通过编译优化加速模型推理，主要利用 `torch.compile` 和自定义的 CUDA Graph 分段策略。`compilation/` 模块提供了将模型计算图分割、编译和优化的框架。

## 整体策略

SGLang 采用**三层编译优化**：

```
第一层：CUDA Graph 捕获            ← model_runner_components/cuda_graph_setup.py
        完整的 model.forward() 捕获为一个 CUDA Graph
        性能收益：消除 Python 和 PyTorch 框架开销

第二层：torch.compile + 分段编译    ← compilation/
        将模型图分割为可独立编译的片段
        性能收益：算子融合、内核自动调优

第三层：自定义 CUDA 内核（JIT/AOT）  ← jit_kernel/ + sgl-kernel/
        手写的高性能内核替换通用算子
        性能收益：融合 kernel、减少全局内存访问
```

## 编译模块架构

```
compilation/
├── compile.py                       ← 入口：IntermediateTensors、编译配置
├── backend.py                       ← make_compiler() / make_backend()
├── compiler_interface.py            ← CompilerInterface ABC + EagerAdapter + InductorAdaptor
├── compilation_config.py            ← CompilationConfig 数据类
├── compilation_counter.py           ← 编译计数
├── compile_phase.py                 ← 编译阶段定义
├── cuda_piecewise_backend.py        ← CUDA 分段后端
├── npu_piecewise_backend.py        ← NPU 分段后端
├── xpu_piecewise_backend.py        ← XPU 分段后端
├── fix_functionalization.py        ← torch.functionalization 修复
├── fx_utils.py                      ← FX 图工具
├── inductor_pass.py                 ← Inductor pass 管理
├── pass_manager.py                  ← PostGradPassManager
├── torch_compile_decoration.py      ← torch.compile 装饰器
└── weak_ref_tensor.py              ← 弱引用张量包装
```

## 核心概念

### Piecewise 编译

分段编译（Piecewise Compilation）是 SGLang 的核心创新之一。它将模型的计算图分割为多个**独立的可编译片段**，每个片段可以单独用 `torch.compile` 优化：

```python
# 模型图被分割为：
# [Embed] → [Layer 0-3] → [Layer 4-7] → ... → [LM Head]
#     ↑          ↑             ↑                  ↑
#  片段 0      片段 1         片段 2            片段 N
```

每段的边界选择在层（DecoderLayer）之间，因为层的输入/输出接口是标准化了的 `(hidden_states, residual)` 元组。

### 编译器后端

| 实现 | 说明 |
|------|------|
| `EagerAdapter` | 无编译，直接执行（调试用） |
| `InductorAdaptor` | 使用 PyTorch Inductor 进行 AOT 编译 |
| `cuda_piecewise_backend` | CUDA 分段编译后端 |
| `npu_piecewise_backend` | NPU 分段编译后端 |
| `xpu_piecewise_backend` | XPU 分段编译后端 |

### CompilationConfig

编译配置中心，控制：

- `enable_torch_compile`：是否启用 torch.compile
- `compile_backend`：选择编译器后端
- `piecewise_size`：分段粒度（每几层为一个片段）
- `cudagraph_capture`：是否捕获 CUDA Graph

### PostGradPassManager

`pass_manager.py` 中的 `PostGradPassManager` 管理 torch.compile 的后向梯度 pass。在推理场景中，主要关注：

- 算子融合（fuse attention + MLP 的通信）
- 死代码消除
- 内存规划优化

## 与 ModelRunner 的集成

编译优化在 `ModelRunner` 的初始化阶段和首次前向传播时发生：

```python
# ModelRunner 初始化时
if self.enable_torch_compile:
    self.compile_config = CompilationConfig(...)
    self.compiler = make_compiler(self.compile_config)

# 首次前向传播时
if self.enable_torch_compile and not self.is_compiled:
    self.model = torch.compile(
        self.model,
        backend=self.compiler.backend,
        ...
    )
    self.is_compiled = True
```

## RadixAttention 的特殊处理

`RadixAttention` 在编译过程中有特殊的处理路径：

- 在 `radix_attention.py` 中使用 `@register_split_op` 装饰器标记为分段操作（`register_split_op`）
- 分段编译时，注意力操作可以作为独立的图边界
- Extend 模式下，`tc_piecewise_cuda_graph_backend` 接管注意力操作的分段管理

## 学习产出

- 理解 SGLang 的三层编译优化策略（CUDA Graph → torch.compile → 自定义内核）
- 理解 Piecewise 编译如何分割模型计算图
- 了解 `CompilationConfig` 的主要配置项
- 掌握 `RadixAttention` 在编译流程中的特殊处理
