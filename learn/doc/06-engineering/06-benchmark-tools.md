# Benchmark、环境检查与常用技能

> 核心文件：`benchmark/`、`python/sglang/benchmark/`、`python/sglang/check_env.py`

## Benchmark 套件

SGLang 的 benchmark 分布在顶层 `benchmark/` 和 `python/sglang/benchmark/` 中。

### 顶层 Benchmark（`benchmark/`）

59 个子目录 + 10 个独立脚本，覆盖各种场景：

| 类别 | 示例 |
|------|------|
| 模型特定 | `deepseek_v3/`、`llava_bench/`、`mmlu/`、`gsm8k/` |
| 内核/算子 | `bench_rope/`、`bench_linear_attention/`、`kernels/` |
| 系统 | `benchmark_batch/`、`scheduler/`、`prefill_only/` |
| 特性 | `json_decode_regex/`、`lora/`、`multi_turn_chat/` |
| 独立脚本 | `bench_adaptive_speculative.py`、`bench_pynccl_allocator/` |

### 包内 Benchmark（`python/sglang/benchmark/`）

```python
python/sglang/benchmark/
├── serving.py              ← 主 benchmark 套件（103KB）
├── one_batch.py            ← 单 batch 测试（37KB）
├── one_batch_server.py     ← 单 batch 服务端（50KB）
├── offline_throughput.py   ← 离线吞吐测试（20KB）
├── endpoint.py             ← 端点测试（4KB）
├── bench_utils.py          ← 工具函数
├── datasets/               ← 生成数据集
│   ├── random.py
│   ├── sharegpt.py
│   ├── image.py
│   └── ...
├── dspark_sps_profiler.py  ← DSpark 性能分析
└── dspark_sts_fit.py
```

### 运行 Benchmark

```bash
# 离线吞吐测试
python -m sglang.benchmark.offline_throughput \
  --model meta-llama/Llama-2-7b-chat-hf

# 服务端性能测试
python -m sglang.benchmark.serving \
  --model meta-llama/Llama-2-7b-chat-hf \
  --num-prompts 1000

# 基准目录中的脚本
python benchmark/benchmark_batch/main.py
```

## 环境检查工具

`python/sglang/check_env.py` 打印运行环境的诊断报告：

```bash
python -m sglang.check_env
```

输出包括：

```python
# 1. 软件版本
# 列出 50+ 关键包的版本号（sglang、flashinfer、triton、transformers 等）
PACKAGE_LIST = ["sglang", "flashinfer_python", "triton", "transformers", ...]

# 2. 平台信息（自动检测）
# GPUEnv（CUDA）/ HIPEnv（ROCm）/ NPUEnv（Ascend）/ MUSAEnv / MPSEnv
# 报告：设备名称、驱动版本、编译器版本、GPU 拓扑

# 3. 系统信息
# Python 版本、PyTorch 版本、操作系统、ulimit
```

### DeepGEMM 编译

```bash
python -m sglang.compile_deep_gemm
```

用于编译 DeepGEMM 内核（DeepSeek 模型需要的 FP8 GEMM 优化）。

## 常用技能索引

以下是 SGLang 开发中常用的 Reasonix 技能，可通过 `run_skill()` 或 `/<name>` 调用：

### 代码审查

| 技能 | 用途 |
|------|------|
| `run_skill("review")` | 审查当前分支变更的正确性 |
| `run_skill("security_review")` | 安全专项审查 |
| `run_skill("mechanical-refactor-verify")` | 机械重构的机器可验证性检查 |

### 测试与 CI

| 技能 | 用途 |
|------|------|
| `run_skill("test")` | 运行测试套件并自动诊断失败 |
| `run_skill("write-sglang-test")` | 编写新测试（含模板） |
| `run_skill("sglang-bisect-ci-regression")` | CI 回归问题的二分定位 |
| `run_skill("ci-workflow-guide")` | CI 工作流详细指南 |

### 调试

| 技能 | 用途 |
|------|------|
| `run_skill("debug-cuda-crash")` | CUDA 内核崩溃调试 |
| `run_skill("debug-distributed-hang")` | 分布式 Hang 调试 |
| `run_skill("sglang-prod-incident-triage")` | 生产事故排查 |
| `run_skill("generate-profile")` | 生成 e2e Profiling 追踪 |
| `run_skill("llm-torch-profiler-analysis")` | Torch Profiler 统一分析 |

### 文档与贡献

| 技能 | 用途 |
|------|------|
| `run_skill("cookbook-add-model")` | 新增 Cookbook 页面 |
| `run_skill("cookbook-migrate-model")` | 迁移旧模板 Cookbook |
| `run_skill("cookbook-review-pr")` | 审查 Cookbook PR |
| `run_skill("init")` | 初始化/刷新 AGENTS.md |

### 其他

| 技能 | 用途 |
|------|------|
| `run_skill("sglang-cherrypick")` | Cherry-pick 合并 PR 到发布分支 |
| `run_skill("env-var-conventions")` | 环境变量约定规范 |
| `run_skill("sglang-runtime-context")` | RuntimeContext 使用说明 |
| `run_skill("large-class-style")` | 大类代码风格约定 |
| `run_skill("speculative-naming")` | 推测解码命名约定 |
| `run_skill("clean-startup-log")` | 清理启动日志 |
| `run_skill("scripted-runtime-notes")` | 脚本化运行时要求 |
| `run_skill("add-jit-kernel")` | 添加 JIT CUDA 内核 |
| `run_skill("add-sgl-kernel")` | 添加 AOT CUDA/++ 内核 |

## 学习产出

- 了解 benchmark 套件的组织方式和运行方法
- 掌握环境检查工具的使用
- 了解 20+ 常用技能的分类和用途
