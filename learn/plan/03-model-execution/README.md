# 阶段三：模型执行与推理核心

## 目标
深入理解模型加载、层实现、模型前向传播、采样和约束解码的完整推理链路。

## 分析内容

### 3.1 模型加载（Model Loading）
- `python/sglang/srt/model_loader/` — 模型加载器
- 理解 HuggingFace 权重加载、checkpoint 引擎适配
- `python/sglang/srt/checkpoint_engine/` — checkpoint 引擎

### 3.2 模型目录（Models）
- `python/sglang/srt/models/` — **包含全部支持的模型实现**
- 从简单模型入手分析，例如 `baichuan.py` 或 `commandr.py`
- 分析主流模型：
  - `llama.py` / `qwen.py` / `mistral.py` — 主流 LLaMA 架构
  - `deepseek.py` / `deepseek_v2.py` — DeepSeek 系列（MLA 注意力）
  - `deepseek_v4.py` — 最新 DeepSeek-V4 架构
  - `dflash.py` — 推测解码模型
- 理解模型注册、`forward()` 流程、Layer 配置

### 3.3 层实现（Layers）
- `python/sglang/srt/layers/` — **神经网络层核心库**
  - `attention/` — 注意力机制（FlashInfer、FlashAttention、RadixAttention）
  - `linear.py` — 线性层（包括量化）
  - `activation.py` — 激活函数
  - `layernorm.py` — 层归一化
  - `rotary_embedding/` — RoPE 旋转位置编码
  - `moe/` — Mixture-of-Experts 层
  - `logits_processor.py` — Logits 处理
  - `logprob_processor.py` — Logprob 处理
  - `sampler.py` — 采样器
  - `vocab_parallel_embedding.py` — 词表并行嵌入
  - `quantization/` — 量化支持（FP4/FP8/INT4/AWQ/GPTQ）
  - `attention/radix_attention.py` / `radix_linear_attention.py` — RadixAttention 实现

### 3.4 模型执行器（Model Executor）
- `python/sglang/srt/model_executor/` — 模型执行管理
- 理解模型如何被调度到 GPU 执行

### 3.5 采样（Sampling）
- `python/sglang/srt/sampling/` — 采样参数和逻辑
- 理解 top-k、top-p、temperature、beam search 等采样策略的实现

### 3.6 结构化输出 / 约束解码（Constrained Decoding）
- `python/sglang/srt/constrained/` — 约束解码
  - `grammar_manager.py` — 语法管理器
  - `xgrammar_backend.py` — xGrammar 后端子
  - `outlines_backend.py` — Outlines 后端子
  - `llguidance_backend.py` — LLGuidance 后端
  - `reasoner_grammar_backend.py` — 推理器语法后端
- 理解 JSON Schema / CFG 约束下的 token 生成流程

### 3.7 编译优化（Compilation）
- `python/sglang/srt/compilation/` — torch.compile / CUDA Graph 编译
- 理解模型按需编译（JIT）和预先编译策略

### 3.8 多模态支持（Multimodal）
- `python/sglang/srt/multimodal/` — 多模态处理
- `python/sglang/multimodal_gen/` — 多模态生成（图像/视频/音频）
- `python/sglang/srt/managers/multimodal_processor.py` — 多模态处理管理器
- 理解图像/视频输入的处理流程

### 3.9 权重同步（Weight Sync）
- `python/sglang/srt/weight_sync/` — 多设备权重同步机制，用于大规模并行

### 3.10 JIT Kernel
- `python/sglang/jit_kernel/` — JIT 编译的 CUDA 内核
- 轻量级、运行时编译的 GPU 内核集合

## 推荐学习路径
1. 先通读 `models/llama.py` 理解标准 Transformer 实现
2. 再阅读 `layers/` 中各基础层
3. 然后深入 `attention/` 理解 RadixAttention
4. 最后阅读量化、MoE 等高级特性

## 产出
- 模型前向传播的完整流程图（从输入到输出）
- 各层组件的职责和接口说明
- RadixAttention 与传统注意力机制的区别
- 约束解码的工作机制图解

## 参考文件
| 文件 | 位置 |
|---|---|
| 内核相关 | `python/sglang/kernels/` |
| JIT 内核 | `python/sglang/jit_kernel/` |
