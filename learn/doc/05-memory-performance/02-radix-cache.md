# RadixAttention 前缀缓存

> 核心文件：`python/sglang/srt/mem_cache/radix_cache.py`、`cpp_radix_tree/`

## 概述

RadixAttention 前缀缓存是 SGLang 的核心创新。它使用**基数树（Radix Tree）**数据结构存储和匹配请求间的公共前缀，实现 KV Cache 的高效复用。

## 为什么需要前缀缓存

在 LLM 推理中，前缀复用是极其常见的：

```
请求 A: "什么是SGLang？请用中文回答"
请求 B: "什么是SGLang？请用英文回答"
                ↑
            公共前缀，KV Cache 可复用
```

传统方案逐个 token 计算，公共前缀的 KV Cache 被重复计算。Radix Cache 通过树结构自动识别和复用这些公共前缀。

## 基数树（Radix Tree）原理

```
                    (root)
                      │
                   "什么是"
                      │
                    SGLang
                    /     \
               ？请用中文     ？请用英文
                回答          回答
```

- **路径压缩**：连续的 token 序列存储在单个节点中（而非每个 token 一个节点）
- **前缀共享**：公共前缀共享同一个路径
- **写时复制（COW）**：当需要修改共享节点时，先复制再修改

### 核心操作

```python
class RadixCache:
    def match_prefix(self, key: RadixKey) -> MatchResult:
        """匹配最长公共前缀"""
        # 从根节点开始，逐层比较 token 序列
        # 返回匹配长度 + 最后一个匹配节点
        ...

    def insert(self, key: RadixKey, value):
        """插入新序列"""
        # 先 match_prefix
        # 在首个不匹配位置分裂节点
        # 添加新叶子节点
        ...

    def evict(self) -> int:
        """淘汰最低优先级节点，释放 KV slot"""
        # 按淘汰策略选择叶子节点
        # 删除节点并调整树结构
        # 返回释放的 token 数
        ...
```

### Insert 时的节点分裂

```
插入前: [A, B, C, D, E]
匹配到: [A, B, C]
                (root)
                  │
               [A,B,C,D,E]    ← 单个节点

插入 "A,B,C,X,Y" 后:
                (root)
                  │
               [A,B,C]
                /     \
            [D,E]    [X,Y]    ← 节点分裂
```

## C++ 加速版本

`cpp_radix_tree/` 使用 C++ 实现相同的 Radix Tree 逻辑，通过 `torch.utils.cpp_extension` JIT 编译加载：

```
Python RadixCache             C++ RadixTreeCpp
├── TreeNode (Python object)   ├── Node (C++ struct, pool-allocated)
├── children: dict             ├── children: unordered_map
├── eviction: heapq            ├── eviction: std::set
└── COW: Python refcount       └── COW: shared_ptr
```

C++ 版本在大规模树（数十万节点）下性能优势明显，Python 版本在中小规模下更灵活。

## UnifiedRadixCache

`unified_radix_cache.py`（120KB）是 SGLang 最复杂的缓存组件，它协调多个子缓存组件：

```
UnifiedRadixCache
├── TreeComponent    ← 标准 Radix Tree
├── FullComponent    ← 完整 KV 缓存（非前缀匹配）
├── MambaComponent   ← Mamba SSM 状态缓存
└── SWAComponent     ← Sliding Window Attention 缓存
```

各组件可以独立设置淘汰层（device/host），并通过 `CacheTransferPhase` 协调跨组件的缓存传输。

## 前缀缓存生命周期

```
① 请求到达 Scheduler
② Scheduler 调用 radix_cache.match_prefix(input_ids)
③ 返回匹配长度 + 已缓存的 KV 索引
④ 模型只计算未匹配部分的 KV
⑤ 计算完成后调用 radix_cache.insert(new_tokens)
⑥ 空间不足时 radix_cache.evict() 淘汰旧节点
```

## 学习产出

- 理解 Radix Tree 的路径压缩和前缀共享原理
- 掌握 match_prefix / insert / evict 三个核心操作
- 理解写时复制（COW）在共享前缀时的作用
- 了解 Python 和 C++ 两种实现的性能权衡
- 理解 UnifiedRadixCache 协调多组件缓存的架构
