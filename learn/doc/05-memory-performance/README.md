# 阶段五：内存管理、性能优化与工程扩展

> 目标：理解 SGLang 的内存管理策略——RadixAttention 前缀缓存、KV Cache 管理、LoRA 适配、CUDA 内核开发和 Profiling 工具。

## 目录

1. [内存缓存系统总览](01-mem-cache-overview.md)
2. [RadixAttention 前缀缓存](02-radix-cache.md)
3. [KV Cache 管理与配置](03-kv-cache-management.md)
4. [高级缓存：HiCache/SWA/Mamba/DSv4](04-hicache-swa-mamba.md)
5. [多 LoRA 支持](05-lora.md)
6. [CUDA 内核开发](06-cuda-kernels.md)
7. [Profiling、配置与插件系统](07-profiling-config.md)
8. [批处理重叠、Rust 组件与 Protobuf](08-batch-overlap-rust.md)

## 与前面阶段的关系

```
阶段二：调度器 → 阶段三：模型执行 → 阶段四：分布式
                ↓
          阶段五：内存管理（Cache 命中/未命中）
                ↓
          影响调度决策（前缀匹配、KV 复用）
```

阶段五的缓存和内存组件是贯穿所有推理阶段的**基础设施**——调度器依赖 Radix Cache 做前缀匹配，模型执行依赖 KV Cache 池分配显存，性能优化依赖 CUDA 内核的高效实现。

## 核心文件一览

| 组件 | 关键文件 | 行数 | 说明 |
|------|---------|------|------|
| Radix Cache | `radix_cache.py` | 31K | Python 前缀树实现 |
| Radix Cache(C++) | `cpp_radix_tree/` | 40K | C++ 加速版本 |
| 统一 Radix Cache | `unified_radix_cache.py` | 120K | 复合缓存编排器 |
| 内存池 | `memory_pool.py` | 205K | 两层池：页表+KV 数据 |
| KV 配置器 | `kv_cache_configurator.py` | 84K | 池类型/大小/量化选择 |
| LoRA 管理 | `lora_manager.py` | 43K | LoRA 适配器编排 |
| LoRA 层 | `layers.py` | 50K | 模块替换包装 |
| sgl-kernel | `sgl-kernel/` | 200+ 内核 | AOT 编译 CUDA 库 |
| JIT Kernel | `jit_kernel/` | ~200 .cuh | 运行时编译 |
| 批重叠 | `batch_overlap/` | 66K | 两批 MoE+Attention 重叠 |
| 插件系统 | `plugins/` | 21K | Hook 注册表 |
