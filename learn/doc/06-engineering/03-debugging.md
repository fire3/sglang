# 调试方法论

> SGLang 提供了丰富的调试工具和技能，覆盖 CUDA 崩溃、分布式 Hang、生产事故排查和 Profiling 分析。

## 速查表

| 场景 | 工具/技能 | 说明 |
|------|----------|------|
| CUDA 内核崩溃 | `run_skill("debug-cuda-crash")` | 启用内核 API 日志定位崩溃点 |
| 分布式进程挂起 | `run_skill("debug-distributed-hang")` | 通过 `pstack`/`gdb` 定位 hang 位置 |
| 生产事故排查 | `run_skill("sglang-prod-incident-triage")` | Replay-first 调试流程 |
| Profiling 追踪 | `run_skill("generate-profile")` | 生成 e2e Chrome Trace |
| Torch Profiler 分析 | `run_skill("llm-torch-profiler-analysis")` | 统一分析框架 |

## CUDA 崩溃调试

当遇到 CUDA 内核崩溃（如 `CUDA error: an illegal memory access`）时：

```python
# 启用内核 API 日志
export SGLANG_ENABLE_KERNEL_API_LOGGING=1
```

这会记录每个 CUDA 内核调用的参数和返回状态，精确定位崩溃发生在哪个内核调用中。

主要捕获的内核类型：
- `torch.ops.sgl_kernel.*` — sgl-kernel 调用
- `torch.ops.flashinfer.*` — FlashInfer 调用
- `torch.ops.triton.*` — Triton 内核调用

> 详细流程：`run_skill("debug-cuda-crash")`

## 分布式 Hang 调试

当分布式训练/推理进程挂起时：

```bash
# 1. 获取所有进程的堆栈
pstack <PID>          # 或 gdb -batch -ex bt
python -c "import torch; print(torch.distributed.get_debug_info())"

# 2. 检查 NCCL 状态
export NCCL_DEBUG=INFO

# 3. 分析通信拓扑
python -m sglang.check_env
```

常见 hang 原因：
- NCCL all-reduce 未同步（部分 rank 提前退出）
- ZMQ IPC 死锁
- CUDA Graph 捕获超时

> 详细流程：`run_skill("debug-distributed-hang")`

## 生产事故排查

生产环境的问题排查流程：

```
1. 收集现场
   ├── 服务器日志
   ├── GPU 指标（nvidia-smi）
   ├── 请求延迟分布
   └── 内存使用情况

2. 回放复现
   ├── 使用相同的请求负载
   ├── 在调试模式下启动
   └── 监控关键指标

3. 定位根因
   ├── 慢请求 → 调度器/模型前向
   ├── OOM → KV Cache 配置
   └── 错误响应 → 采样/tokenizer
```

> 详细流程：`run_skill("sglang-prod-incident-triage")`

## Profiling 与性能分析

### 生成 Profiling 追踪

```bash
# 对正在运行的服务器进行 profiling
python -m sglang.profiler \
  --url http://localhost:30000 \
  --num-steps 10
```

输出：Chrome Trace 格式的 JSON 文件，可在 `chrome://tracing` 中可视化。

> 详细流程：`run_skill("generate-profile")`

### Torch Profiler 分析

对于更深入的分析，使用 `llm-torch-profiler-analysis` 技能：

- 支持 `sglang`、`vllm`、`TensorRT-LLM`、`TokenSpeed` 框架
- 统一分析框架，对比不同框架的性能瓶颈
- 提供算子级别的性能分解

> 详细流程：`run_skill("llm-torch-profiler-analysis")`

## 调试工具包

SGLang 的 `debug_utils/` 目录提供了一系列调试工具（已在阶段五详述）：

| 工具 | 用途 |
|------|------|
| `comparator/` | 张量比较器，对齐和对比两次运行的输出 |
| `dumper.py` | 在模型 forward 中捕获激活值 |
| `schedule_simulator/` | 离线模拟调度策略 |
| `cuda_coredump.py` | CUDA 崩溃分析 |
| `text_comparator.py` | 文本输出对比 |

## 学习产出

- 掌握 CUDA 崩溃的核心调试手段（内核 API 日志）
- 理解分布式 Hang 的排查步骤
- 了解生产事故的 replay-first 排查流程
- 掌握 Profiling 追踪的生成和分析
