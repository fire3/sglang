# 阶段二：服务端运行时（SRT）核心

## 目标
深入理解 SGLang Runtime 的核心架构：服务器启动流程、请求处理管道、任务调度与 Tokenization 管理。

## 分析内容

### 2.1 服务器启动流程
- `python/sglang/launch_server.py` — 启动入口
- `python/sglang/srt/server_args.py` — 全部服务端参数（约 380KB，需重点理解参数分类）
- `python/sglang/srt/server_args_config_parser.py` — 参数解析
- 跟踪从 `launch_server` 到 `Engine` 实例化的完整链路

### 2.2 引擎核心（Engine）
- `python/sglang/srt/entrypoints/engine.py` — 主引擎实现
- `python/sglang/srt/entrypoints/EngineBase.py` — 引擎基类
- `python/sglang/srt/entrypoints/engine_score_mixin.py` — 评分混入
- 理解引擎的生命周期管理

### 2.3 HTTP 与 OpenAI API 入口
- `python/sglang/srt/entrypoints/http_server.py` — HTTP 服务器
- `python/sglang/srt/entrypoints/http_server_engine.py` — HTTP 引擎适配
- `python/sglang/srt/entrypoints/openai/` — OpenAI 兼容 API
  - `serving_chat.py` — Chat 补全
  - `serving_completions.py` — 文本补全
  - `serving_embedding.py` — Embedding
  - `serving_rerank.py` — Rerank
  - `serving_score.py` — 评分
  - `serving_tokenize.py` — Tokenize
  - `serving_responses.py` — Responses API
  - `protocol.py` — 协议定义
- `python/sglang/srt/entrypoints/grpc_server.py` — gRPC 接口
- `python/sglang/srt/entrypoints/grpc_bridge.py` — gRPC 桥接

### 2.4 Tokenizer Manager（分词器管理）
- `python/sglang/srt/managers/tokenizer_manager.py` — 核心实现
- `python/sglang/srt/managers/tokenizer_control_mixin.py` — 控制混入
- `python/sglang/srt/managers/tokenizer_manager_score_mixin.py` — 评分混入
- `python/sglang/srt/managers/multi_tokenizer_mixin.py` — 多 tokenizer 支持
- `python/sglang/srt/managers/async_dynamic_batch_tokenizer.py` — 异步动态批处理
- `python/sglang/srt/tokenizer/` — tokenizer 工具目录
- 理解请求从接收到 tokenize 的完整路径

### 2.5 调度器（Scheduler）
- `python/sglang/srt/managers/scheduler.py` — **核心调度器**
- `python/sglang/srt/managers/schedule_policy.py` — 调度策略
- `python/sglang/srt/managers/schedule_batch.py` — 批次管理
- `python/sglang/srt/managers/scheduler_pp_mixin.py` — Pipeline Parallel 混入
- `python/sglang/srt/managers/scheduler_input_blocker.py` — 输入阻塞
- `python/sglang/srt/managers/prefill_delayer.py` — Prefill 延迟策略
- 理解 Continuous Batching 和 RadixAttention 的调度配合

### 2.6 Scheduler 子组件
- `python/sglang/srt/managers/scheduler_components/`：
  - `request_receiver.py` — 请求接收
  - `output_sender.py` / `output_streamer.py` — 输出发送/流式
  - `batch_result_processor.py` — 批处理结果
  - `flush_wrapper.py` — 刷新包装
  - `ipc_channels.py` — 进程间通信
  - `metrics_reporter.py` — 指标上报
  - `profiler_manager.py` — Profiling 管理
  - `weight_updater.py` — 权重更新

### 2.7 TP Worker（张量并行工作者）
- `python/sglang/srt/managers/tp_worker.py` — 张量并行工作进程
- 理解 TP Worker 在调度中的角色

### 2.8 Data Parallel Controller（数据并行控制器）
- `python/sglang/srt/managers/data_parallel_controller.py`

### 2.9 Detokenizer Manager（去分词管理）
- `python/sglang/srt/managers/detokenizer_manager.py`

### 2.10 运行时上下文
- `python/sglang/srt/runtime_context.py` — 进程级运行时状态
- 推荐先阅读技能文档：`run_skill("sglang-runtime-context")`

### 2.11 连接器与通信
- `python/sglang/srt/connector/` — 模块间连接抽象
- `python/sglang/srt/communicator.py` — 跨进程通信

### 2.12 Observability（可观测性）
- `python/sglang/srt/observability/` — 日志、跟踪、指标

## 关键交互流程
```
HTTP/gRPC 请求
  → TokenizerManager（分词）
    → Scheduler（调度）
      → TP Worker（模型推理）
    ← Detokenizer（去分词）
  → HTTP/gRPC 响应
```

## 产出
- 请求处理管道的完整流程图
- 调度器工作机制详解
- TokenizerManager ↔ Scheduler ↔ TPWorker 的交互协议
- HTTP / gRPC / Engine 三者的关系图

## 参考文件
| 文件 | 位置 |
|---|---|
| 环境变量约定 | `python/sglang/srt/environ.py` |
| 运行时上下文 | `python/sglang/srt/runtime_context.py` |
