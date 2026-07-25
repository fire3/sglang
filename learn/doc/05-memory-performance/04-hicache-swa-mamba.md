# 高级缓存：HiCache/SWA/Mamba/DSv4

> 核心文件：`python/sglang/srt/mem_cache/hicache_storage.py`、`swa_memory_pool.py`、`mamba_radix_cache.py`、`deepseek_v4_memory_pool.py`

## 概述

除了标准的 Radix Cache 和 MHA KV Cache，SGLang 还支持多种高级缓存方案，用于处理特殊架构和优化场景。

## HiCache / HiSparse

HiCache 是 SGLang 的层次化 KV Cache 系统，支持跨 GPU 的 KV Cache 迁移和稀疏化：

```
GPU 显存（L1）    →     CPU 内存（L2）    →     分布式存储（L3）
  高频访问                低频访问               归档/备份
  快速读取                可接受延迟               高延迟
```

| 组件 | 文件 | 说明 |
|------|------|------|
| `HiRadixCache` | `hiradix_cache.py` | 层次化 Radix 缓存 |
| `HiCacheStorage` | `hicache_storage.py` | 跨层存储管理 |
| `HiMambaRadixCache` | `hi_mamba_radix_cache.py` | Mamba 的层次化缓存 |

HiSparse 在 HiCache 基础上增加**稀疏化**——只存储关键 token 的 KV，进一步降低显存：

- `HiSparseTokenToKVPoolAllocator` — 稀疏 KV 分配器
- `DeepSeekV4HiSparseTokenToKVPoolAllocator` — DSv4 专用

## SWA（Sliding Window Attention）缓存

Sliding Window Attention（Mistral 等模型使用）的缓存与传统 MHA 不同——它只需要维护一个固定大小的滑动窗口：

| 组件 | 说明 |
|------|------|
| `SWATokenToKVPoolAllocator` | SWA 的 token 级分配器 |
| `PureSWATokenToKVPoolAllocator` | 纯 SWA 分配器（无标准 MHA） |
| `SWAMemoryPool` | SWA 物理缓冲区 |
| `SWARadixCache` | SWA 的 Radix 前缀缓存 |
| `PureSWARadixCache` | 纯 SWA Radix 缓存 |

SWA 缓存的关键区别：窗口外的 KV 自动丢弃，无需淘汰策略。

## Mamba 缓存

Mamba 架构使用 SSM（状态空间模型）替代注意力，其"缓存"是状态向量而非 KV：

| 组件 | 说明 |
|------|------|
| `MambaSlotAllocator` | Mamba 状态 slot 分配 |
| `MambaCheckpointPool` | Mamba checkpoint 池（用于 rollback） |
| `MambaRadixCache` | Mamba 状态的 Radix 缓存 |

Mamba 缓存的难点：SSM 状态不能像 KV 那样直接拼接和分割，需要特殊的 Checkpoint 机制支持前缀复用。

## DeepSeek-V4 专用内存

DSv4 使用 MLA + DSA（Dynamic Sparse Attention），需要特殊的内存管理：

| 组件 | 说明 |
|------|------|
| `DeepSeekV4MemoryPool` | DSv4 专用内存池 |
| `DeepSeekV4CompressState` | MLA 潜空间压缩状态管理 |
| `DSACacheLayerSplit` | DSA 缓存的层间分割 |

## 混合缓存（`hybrid_cache/`）

`HybridCacheController` 管理同时包含 MHA + SWA + Mamba 多种架构的缓存。`HybridPoolAssembler` 在统一内存区域中分配不同架构的池：

```
统一内存区域
├── MHA 池 ── 标准注意力
├── SWA 池 ── Sliding Window
└── Mamba 池 ── SSM 状态
```

## 学习产出

- 理解 HiCache 的三层层次化存储架构（GPU→CPU→分布式）
- 了解 SWA 缓存的滑动窗口特性和与 MHA 缓存的差异
- 理解 Mamba SSM 状态缓存的特殊挑战
- 了解 DeepSeek-V4 的 MLA + DSA 内存需求
- 理解混合缓存如何在统一区域内管理多种架构
