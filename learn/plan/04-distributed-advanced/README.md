# 阶段四：分布式计算与高级特性

## 目标
理解 SGLang 的分布式推理能力：张量并行、流水线并行、数据并行、专家并行、PD 分离（Prefill/Decode Disaggregation）以及推测解码。

## 分析内容

### 4.1 分布式基础
- `python/sglang/srt/distributed/` — **分布式通信核心**
  - `parallel_state.py` — 并行状态管理
  - `communication_op.py` — 通信操作（all-reduce, all-gather 等）
  - `bootstrap.py` — 分布式启动
  - `device_communicators/` — 设备级通信器
  - `communication_tags.py` — 通信标签约定
- 理解 TP（张量并行）、PP（流水线并行）、DP（数据并行）的初始化

### 4.2 张量并行（Tensor Parallelism）
- `python/sglang/srt/layers/model_parallel.py` — 模型并行工具
- `python/sglang/srt/layers/vocab_parallel_embedding.py` — 词表并行
- `python/sglang/srt/layers/logits_processor.py` 中的并行处理
- `python/sglang/srt/managers/tp_worker.py` — TP 工作进程

### 4.3 流水线并行（Pipeline Parallelism — PP）
- `python/sglang/srt/managers/scheduler_pp_mixin.py` — 调度器的 PP 混入
- 理解 PP 中微批次（micro-batch）的调度

### 4.4 数据并行（Data Parallelism — DP）
- `python/sglang/srt/managers/data_parallel_controller.py` — DP 控制器
- DP Attention：`python/sglang/srt/layers/dp_attention.py`
- `python/sglang/srt/managers/scheduler_components/dp_attn.py`

### 4.5 专家并行（Expert Parallelism — EP）
- `python/sglang/srt/elastic_ep/` — 弹性专家并行
- `python/sglang/srt/managers/hisparse_coordinator.py` — Hi-Sparse 协调器
- `python/sglang/srt/eplb/` — Expert Load Balancing（专家负载均衡）
- MoE 相关实现：`python/sglang/srt/layers/moe/`

### 4.6 PD 分离（Prefill/Decode Disaggregation）
- `python/sglang/srt/disaggregation/` — **PD 分离核心**
  - `base/` — 基础架构
  - `encode_server.py` / `encode_receiver.py` / `encode_grpc_server.py` — 编码端
  - `decode.py` — 解码端
  - `prefill.py` — Prefill 端
  - `mooncake/` — Mooncake 传输后端
  - `mori/` — MoRI 传输后端
  - `nixl/` — NIXL 传输后端
  - `kv_events.py` — KV 缓存事件
  - `common/` — 公共组件
- 理解 PD 分离的架构收益：Prefill 和 Decode 独立扩缩容

### 4.7 KV 缓存传输
- `python/sglang/srt/disaggregation/decode_kvcache_offload_manager.py` — KV 缓存卸载管理
- `python/sglang/srt/disaggregation/decode_hicache_mixin.py` — HiCache 混入

### 4.8 推测解码（Speculative Decoding）
- `python/sglang/srt/speculative/` — **推测解码子系统**
  - `eagle_worker_v2.py` / `eagle_info.py` / `eagle_utils.py` — Eagle 架构
  - `multi_layer_eagle_worker_v2.py` — 多层 Eagle
  - `dflash_info.py` / `dflash_worker_v2.py` — DFlash 架构
  - `dflash_info_v2.py` — DFlash V2
  - `ngram_worker.py` / `ngram_info.py` — N-gram 推测
  - `frozen_kv_mtp_worker_v2.py` — 冻结 KV MTP
  - `standalone_worker_v2.py` — 独立工作进程
  - `draft_utils.py` / `spec_utils.py` / `spec_info.py` — 工具和共享逻辑
  - `spec_registry.py` — 推测架构注册表
  - `ragged_verify.py` — 不规则验证
  - `decoupled_spec_io.py` — 解耦推测 I/O

### 4.9 Ray 集成
- `python/sglang/srt/ray/` — Ray 分布式框架集成

### 4.10 DLLM 框架
- `python/sglang/srt/dllm/` — 分布式 LLM 框架（高级分布式特性）

### 4.11 硬件后端（Hardware Backend）
- `python/sglang/srt/hardware_backend/` — 硬件后端抽象
  - `gpu/` — NVIDIA GPU
  - `cpu/` — Intel CPU
  - `xpu/` — Intel XPU
  - `npu/` — Ascend NPU
  - `mlx/` — Apple MLX
  - `musa/` — Moore Threads MUSA

### 4.12 平台适配层（Platforms）
- `python/sglang/srt/platforms/` — 平台特定实现
  - `cuda.py` / `rocm.py` / `cpu.py`
  - `interface.py` — 平台接口抽象

## 推荐学习路径
1. 先理解单机单卡推理（阶段三的内容）
2. 然后学习张量并行（TP）
3. 再扩展到数据并行（DP）和流水线并行（PP）
4. 最后深入 PD 分离和推测解码

## 产出
- 各种并行策略的适用场景对比表
- PD 分离架构详解及数据流图
- 推测解码各方案（Eagle vs DFlash vs N-gram）的对比
- 分布式通信拓扑图

## 参考文件
| 文件 | 位置 |
|---|---|
| 运行时上下文 | `python/sglang/srt/runtime_context.py` |
