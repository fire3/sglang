# 内存缓存系统总览

> 核心文件：`python/sglang/srt/mem_cache/`（50+ 文件）

## 概述

`mem_cache/` 是 SGLang 内存管理的核心，管理着推理过程中最关键的内存资源——KV Cache。它包含三层架构：

1. **前缀缓存层**（Radix Cache）— 基于基数树的前缀匹配与复用
2. **内存池层**（Memory Pool）— 物理 KV 缓冲区的分配与管理
3. **配置层**（Configurator）— 根据模型参数和运行时配置选择具体实现

```
请求进入 → Scheduler 调度
              │
              ▼
        Radix Cache（前缀匹配）
              │ 返回匹配的前缀长度 + 缓存节点
              ▼
        KV Cache Pool（分配新 slot）
              │ 写入新计算的 KV
              ▼
        模型前向传播
              │
              ▼
        Radix Cache（插入新节点）
```

## 三层架构

### 第一层：前缀缓存

| 实现 | 文件 | 说明 |
|------|------|------|
| `RadixCache` | `radix_cache.py` | Python 实现的基数树 |
| `RadixTreeCpp` | `cpp_radix_tree/` | C++ 加速版本 |
| `UnifiedRadixCache` | `unified_radix_cache.py` | 复合缓存（Tree+Full+Mamba+SWA） |
| `ChunkCache` | `chunk_cache.py` | 分块前缀缓存 |
| `SessionRadixCache` | `session_radix_cache.py` | 会话级缓存 |
| `MultimodalCache` | `multimodal_cache.py` | 多模态嵌入缓存 |

### 第二层：内存池

```
ReqToTokenPool                 TokenToKVPoolAllocator → KVCache
（请求→token 的页表映射）        （物理 KV 数据的分配器）   （实际缓冲区）
```

内存池的类型对应不同注意力架构：

| 池类型 | 适用注意力 | 说明 |
|--------|-----------|------|
| `MHATokenToKVPool` | 标准 MHA | 通用多头注意力 |
| `MLATokenToKVPool` | MLA（DeepSeek） | 潜空间 KV 缓存 |
| `PageMajorTokenToKVPool` | 页主序缓存 | 连续页布局 |
| `FP4TokenToKVPool` | FP4 量化 | MXFP4 KV 缓存 |
| `DSATokenToKVPool` | DSA（DSv4） | 动态稀疏注意力 |
| `MiniMaxSparseTokenToKVPool` | MiniMax | 稀疏注意力 |
| `HybridTokenToKVPool` | 混合架构 | MHA+SWA+Mamba |

### 第三层：KV Cache 配置器

`kv_cache_configurator.py` 根据 `ModelConfig` 和 `ServerArgs` 选择并实例化具体的内存池和分配器：

```python
def configure_kv_cache(model_config, server_args):
    # 1. 根据 attention 架构选择池类型
    # 2. 计算池大小（max_total_num_tokens）
    # 3. 选择量化方案（FP8/FP4/MXFP8）
    # 4. 选择淘汰策略
    # 5. 实例化并返回池对象
```

## 淘汰策略（`evict_policy.py`）

SGLang 支持多种可插拔的缓存淘汰策略：

| 策略 | 说明 |
|------|------|
| `LRUStrategy` | 最近最少使用（默认） |
| `LFUStrategy` | 最不经常使用 |
| `FIFOStrategy` | 先进先出 |
| `MRUStrategy` | 最近最常使用 |
| `SLRUStrategy` | 分段 LRU（ probationary + protected 段） |
| `PriorityStrategy` | 优先级淘汰 |

## 外部存储后端（`storage/`）

KV Cache 可以卸载到外部存储系统，支持分布式缓存：

| 后端 | 说明 |
|------|------|
| AIBrix | AIBrix 分布式缓存 |
| FlexKV | 分布式基数树缓存 |
| LMCache | LMCache 集成 |
| MoonCakeStore | Mooncake 存储后端 |
| NIXL | NIXL 传输后端 |
| HF3FS | 3FS 文件系统 |
| File | 本地文件缓存 |
| SIMM | SIMM 存储 |
| EIC | EIC 存储 |
| UMBP | UMBP 存储 |

## 学习产出

- 理解 mem_cache 的三层架构：前缀缓存 → 内存池 → 配置器
- 了解 10+ 种内存池类型对应不同注意力架构
- 掌握可插拔的淘汰策略和外部存储后端
