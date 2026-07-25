# 采样（Sampling）

> 核心文件：`python/sglang/srt/sampling/` + `python/sglang/srt/layers/sampler.py`

## 概述

采样是模型推理管线的最后一步：从模型输出的 logits 中选择实际生成的 token。SGLang 的采样系统分为三层：

1. **采样参数**（`sampling/SamplingParams`）— 请求级别的采样配置
2. **采样批次信息**（`sampling/SamplingBatchInfo`）— 批处理后的 GPU 侧采样元数据
3. **采样器**（`layers/sampler.py`）— 实际的采样内核调用

## 架构总览

```
LogitsProcessor
    │
    ├── 应用 softcapping
    ├── TP all-gather logits
    │
    ▼
Sampler                                    ← layers/sampler.py
    │
    ├── 从 SamplingBatchInfo 获取参数      ← sampling/sampling_batch_info.py
    │      ├── temperature（每个请求独立）
    │      ├── top_p / top_k / min_p
    │      └── vocab_mask（语法约束）
    │
    ├── 应用惩罚项                         ← sampling/penaltylib/
    │      ├── FrequencyPenalty
    │      ├── PresencePenalty
    │      ├── RepetitionPenalty
    │      └── MinNewTokens
    │
    ├── 采样策略
    │      ├── top-k + top-p → flashinfer 内核
    │      ├── min-p        → flashinfer 内核
    │      ├── greedy       → torch.argmax
    │      └── beam search  → 自定义实现
    │
    └── LogitsProcessorOutput
           ├── next_token_ids
           ├── logprobs
           └── token_logprobs
```

## 采样参数（`sampling_params.py`）

`SamplingParams` 使用 `msgspec` 进行高效序列化，包含所有请求级别的采样配置：

| 参数 | 类型 | 说明 |
|------|------|------|
| `temperature` | float | 采样温度（0=贪婪） |
| `top_p` | float | 核心采样概率阈值 |
| `top_k` | int | 保留概率最高的 k 个 token |
| `min_p` | float | 最小概率缩放 |
| `frequency_penalty` | float | 频率惩罚 |
| `presence_penalty` | float | 存在惩罚 |
| `repetition_penalty` | float | 重复惩罚 |
| `max_new_tokens` | int | 最大生成 token 数 |
| `stop` | str/list | 停止字符串 |
| `seed` | int | 随机种子 |

## 采样批次信息（`sampling_batch_info.py`）

`SamplingBatchInfo` 将从 Scheduler 获得的 `ScheduleBatch` 转换为 GPU 上的采样张量：

```python
class SamplingBatchInfo:
    temperatures: torch.Tensor     # [batch_size] 浮点张量
    top_ps: torch.Tensor           # [batch_size]
    top_ks: torch.Tensor           # [batch_size]
    vocab_mask: torch.Tensor       # [batch_size, vocab_size] 语法约束掩码
    ...
```

关键功能：
- **词汇掩码**：从约束解码（grammar）生成，屏蔽不符合语法规则的 token
- **惩罚应用**：通过 `CustomLogitProcessor` 或 `penaltylib/Orchestrator` 在 logits 上应用惩罚

## 采样器内核（`layers/sampler.py`）

`Sampler` 是一个 `nn.Module`，使用 flashinfer 或 Triton 的高效采样内核：

```python
class Sampler(nn.Module):
    def forward(self, logits, forward_batch):
        # 获取批次采样信息
        sampling_info = forward_batch.sampling_info

        if use_flashinfer:
            # 使用 flashinfer 的 top-k/top-p/min-p 内核
            probs = torch.softmax(logits, dim=-1)
            if top_k > 0 or top_p < 1.0:
                next_token = top_k_top_p_sampling_from_probs(probs, ...)
            elif min_p > 0:
                next_token = min_p_sampling_from_probs(probs, ...)
        else:
            # PyTorch 回退
            ...

        return LogitsProcessorOutput(next_token, logprobs, ...)
```

## 惩罚项库（`penaltylib/`）

`penaltylib/` 提供了四种惩罚类型的独立实现和一个编排器：

| 惩罚 | 机制 | 效果 |
|------|------|------|
| `FrequencyPenalty` | 按 token 出现次数线性减少 logits | 减少重复词 |
| `PresencePenalty` | 已出现的 token 统一减去固定值 | 鼓励新词 |
| `RepetitionPenalty` | 按 token 出现次数指数缩放 | 强力去重 |
| `MinNewTokens` | 强制覆盖前 N 个 token 的重复惩罚 | 确保新内容 |

`Orchestrator` 按正确的顺序组合所有惩罚项并应用到 logits。

## 完整采样流程

```
模型编码器输出 hidden_states
    │
    ▼
lm_head(hidden_states) → logits        ← 投影到词表空间
    │
    ▼
1. Softcapping（如需要）                ← LogitsProcessor
2. TP all-gather（合并所有 TP rank 的 logits）
    │
    ▼
3. 应用语法掩码（vocab_mask）           ← SamplingBatchInfo
    │
    ▼
4. 应用惩罚项                            ← penaltylib/Orchestrator
    │
    ▼
5. Softmax 归一化到概率分布
    │
    ▼
6. 采样策略：
   ├── top-k + top-p → flashinfer
   ├── min-p         → flashinfer
   └── greedy        → argmax
    │
    ▼
LogitsProcessorOutput(next_token_ids, logprobs, ...)
    │
    ▼
Scheduler（CPU 侧获取新 token）
```

## 学习产出

- 理解 `SamplingParams` → `SamplingBatchInfo` → `Sampler` 的三层采样架构
- 理解词汇掩码如何将约束解码集成到采样流程
- 了解 frequency/presence/repetition 惩罚项的机制
- 掌握 flashinfer 采样内核的性能优势
