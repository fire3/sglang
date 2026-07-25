# KV Cache 管理与配置

> 核心文件：`python/sglang/srt/mem_cache/memory_pool.py`、`kv_cache_configurator.py`、`allocator/`

## 概述

KV Cache 是推理过程中最占用显存的部分。SGLang 通过两层池结构管理 KV Cache——`ReqToTokenPool` 维护逻辑到物理的地址映射，`TokenToKVPoolAllocator` + `KVCache` 管理物理缓冲区。

## 两层池架构

```
逻辑层：ReqToTokenPool
┌─────────────────────────────┐
│ request_id → token_slot[]   │  页表映射
│ (req_0 → [0, 1, 2, 3, ...])│  每个请求的 token 位置
│ (req_1 → [4, 5, 6, ...])   │
└─────────────────────────────┘
         │ 分配/释放 slot
         ▼
物理层：TokenToKVPoolAllocator → KVCache
┌─────────────────────────────┐
│ k_buffer[layer] = Tensor    │  实际 KV 数据
│ v_buffer[layer] = Tensor    │  形状: [num_slots, heads, head_dim]
│                            │
│ Allocator 维护空闲列表       │
│ - allocate(): 返回空闲 slot  │
│ - free(slot): 回收 slot     │
└─────────────────────────────┘
```

## 分配器类型（`allocator/`）

| 分配器 | 分配粒度 | 说明 |
|--------|---------|------|
| `TokenToKVPoolAllocator` | 1 token | 最细粒度分配 |
| `PagedTokenToKVPoolAllocator` | 多 page | 预分配 page，适合大 batch |
| `MambaSlotAllocator` | Mamba 状态 | SSM 状态的内存分配 |
| `SWATokenToKVPoolAllocator` | SWA window | Sliding Window 分配 |
| `HiSparseTokenToKVPoolAllocator` | 稀疏页 | HiSparse 分配 |

## KV Cache 数据类型

SGLang 支持多种 KV Cache 量化类型，平衡显存和精度：

| 类型 | 每元素字节 | 说明 |
|------|-----------|------|
| FP16/BF16 | 2 字节 | 标准精度 |
| FP8 (E4M3/E5M2) | 1 字节 | 8 位浮点 |
| MXFP4 | 0.5 字节 | 微缩放 FP4 |
| FP4 (NVFP4) | 0.5 字节 | NVIDIA FP4 |
| INT8 | 1 字节 | 整数量化 |

## 内存池配置（`kv_cache_configurator.py`）

`KV Cache Configurator` 在服务器启动时根据模型和运行时参数配置内存池：

```python
def configure(model_config, server_args):
    # 1. 确定总 token 容量
    max_tokens = compute_max_tokens(gpu_memory, model_params)

    # 2. 选择池类型
    if is_mla(model_config):
        pool_cls = MLATokenToKVPool
    elif is_dsa(model_config):
        pool_cls = DSATokenToKVPool
    else:
        pool_cls = MHATokenToKVPool

    # 3. 设置量化
    kv_dtype = select_kv_dtype(server_args.kv_cache_dtype)

    # 4. 创建分配器
    allocator = PagedTokenToKVPoolAllocator(page_size=...)

    # 5. 初始化 KV 缓冲区
    kv_cache = pool_cls(max_tokens, head_num, head_dim, kv_dtype)

    # 6. 创建页表池
    req_to_token = ReqToTokenPool(max_requests, max_tokens_per_req)

    return kv_cache, req_to_token, allocator
```

## 内存预算计算

SGLang 会根据可用显存自动计算 KV Cache 容量：

```python
# 估算逻辑
free_memory = get_available_gpu_memory()
model_memory = estimate_model_size(model_config)
kv_memory = free_memory - model_memory - reserve_memory
max_tokens = kv_memory / (num_layers * num_heads * head_dim * dtype_size * 2)
```

## 写时复制（COW）

当多个请求共享同一个 Radix Cache 节点但需要差异化的 KV 更新时，SGLang 使用 COW：

```python
# 共享节点被修改前先复制
if node.ref_count > 1:
    new_slot = allocator.allocate()
    copy_kv_cache(old_slot, new_slot)  # 复制 KV 数据
    node.slot = new_slot
    node.ref_count = 1
```

## 学习产出

- 理解两层池架构：ReqToTokenPool（页表）+ TokenToKVPool（物理数据）
- 了解 5 种分配器的粒度差异
- 掌握 KV Cache 量化的精度-显存权衡
- 理解内存预算的计算逻辑
- 理解写时复制在共享前缀场景中的作用
