# 阶段五：内存管理、性能优化与工程扩展

## 目标
理解 SGLang 的内存管理策略（重点：RadixAttention 前缀缓存和 KV Cache 管理）、性能优化技巧，以及工程扩展组件（LoRA、插件、内核开发）。

## 分析内容

### 5.1 内存缓存系统（Mem Cache）
- `python/sglang/srt/mem_cache/` — **SGLang 的内存管理核心**
  - `radix_cache.py` — RadixAttention 的前缀树缓存实现
  - `radix_cache_cpp.py` — C++ 版本 Radix Cache
  - `unified_radix_cache.py` — 统一 Radix Cache
  - `unified_memory_pool.py` / `unified_cache_components/` — 统一池
  - `memory_pool.py` — 基础内存池
  - `memory_pool_host.py` — 主机端内存池
  - `allocation.py` / `allocation_sizing.py` — 分配与大小计算
  - `allocator/` — 分配器实现
  - `evict_policy.py` — 缓存淘汰策略（LRU, LFU 等）
  - `flush_cache.py` — 缓存刷新
  - `chunk_cache.py` — 分块缓存
  - `multimodal_cache.py` — 多模态缓存
  - `session_radix_cache.py` — 会话级 Radix Cache
  - `kv_cache_builder.py` — KV Cache 构建器
  - `kv_cache_configurator.py` — KV Cache 配置器
  - `kv_cache_dtype.py` — KV Cache 数据类型
  - `kv_vmm_backing.py` — KV VMM 后端
  - `base_prefix_cache.py` — 前缀缓存基类
  - `layout/` / `storage/` — 存储布局
  - `sparsity/` — 稀疏缓存

### 5.2 HiCache / HiSparse 缓存
- `python/sglang/srt/mem_cache/hiradix_cache.py` — HiRadix Cache
- `python/sglang/srt/mem_cache/hicache_storage.py` — HiCache 存储
- `python/sglang/srt/mem_cache/hi_mamba_radix_cache.py` — Hi Mamba Radix

### 5.3 SWA（Sliding Window Attention）内存
- `python/sglang/srt/mem_cache/swa_memory_pool.py`
- `python/sglang/srt/mem_cache/swa_radix_cache.py`
- `python/sglang/srt/mem_cache/pure_swa_radix_cache.py`
- `python/sglang/srt/mem_cache/base_swa_memory_pool.py`

### 5.4 Mamba 相关缓存
- `python/sglang/srt/mem_cache/mamba_radix_cache.py`
- `python/sglang/srt/mem_cache/mamba_checkpoint_pool.py`
- `python/sglang/srt/mem_cache/mamba_slot_fused.py`

### 5.5 DeepSeek-V4 专用内存
- `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`
- `python/sglang/srt/mem_cache/deepseek_v4_compress_state.py`
- `python/sglang/srt/mem_cache/dsa_cache_layer_split.py`

### 5.6 混合缓存
- `python/sglang/srt/mem_cache/hybrid_cache/` — 混合缓存方案

### 5.7 C++ 实现
- `python/sglang/srt/mem_cache/cpp_radix_tree/` — C++ 实现的 Radix Tree
- `python/sglang/srt/mem_cache/cpp_utils/` — C++ 工具

### 5.8 多 LoRA 支持
- `python/sglang/srt/lora/` — LoRA 适配
- 理解 LoRA 权重加载、批量调度、与 Radix Cache 的协作

### 5.9 CUDA 内核开发
- **sgl-kernel（AOT 编译内核）**：`sgl-kernel/`
  - `csrc/` — CUDA/C++ 源码
  - `python/` — Python 绑定
  - `include/` — 头文件
  - `tests/` — 测试
  - `benchmark/` — 基准测试
- **JIT Kernel**：`python/sglang/jit_kernel/` — 运行时编译的轻量内核
- `python/sglang/kernels/` — Python 内核包装
- `python/sglang/kernel_api_logging.py` — 内核 API 日志

### 5.10  Profiling 与分析
- `python/sglang/profiler.py` — Profiling 工具
- `python/sglang/srt/managers/scheduler_components/profiler_manager.py`
- `python/sglang/srt/state_capturer/` — 状态捕获
- `python/sglang/srt/debug_utils/` — 调试工具

### 5.11 配置管理
- `python/sglang/srt/configs/` — 模型和运行时配置
- `python/sglang/srt/arg_groups/` — 参数分组

### 5.12 插件系统
- `python/sglang/srt/plugins/` — 插件机制
- `python/sglang/srt/multiplex/` — 多路复用

### 5.13 批处理重叠优化
- `python/sglang/srt/batch_overlap/` — 批处理重叠执行
- `python/sglang/srt/batch_invariant_ops/` — 批处理不变操作

### 5.14 Rust 组件
- `rust/sglang-grpc/` — Rust gRPC 服务
- `rust/sglang-mm/` — Rust 多模态代理

### 5.15 Protocol Buffers
- `proto/sglang/` — gRPC 服务的 Protobuf 定义

## 产出
- RadixAttention 前缀缓存的内存布局图
- KV Cache 各组件的关系图
- AOT vs JIT 内核的适用场景对比
- LoRA 与基础模型共存的内存策略

## 参考文件
| 文件 | 位置 |
|---|---|
| 添加 JIT 内核教程 | `run_skill("add-jit-kernel")` |
| 添加 sgl-kernel 教程 | `run_skill("add-sgl-kernel")` |
