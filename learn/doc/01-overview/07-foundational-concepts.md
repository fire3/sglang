# 推理基础概念

> 在学习后续的分布式并行和高级特性之前，先掌握这些贯穿全篇的核心概念。

## 大语言模型推理的基本流程

LLM（大语言模型）推理的核心是**自回归生成（Autoregressive Generation）**：模型每次生成一个 token（词元），将新生成的 token 追加到输入序列中，作为下一步的输入，如此循环直到遇到终止条件。

```
输入: "中国的首都是"
         │
         ▼
Step 1: 模型 forward  → 生成 "北"
         │
Step 2: 模型 forward（输入变为 "中国的首都是北"） → 生成 "京"
         │
Step 3: 模型 forward（输入变为 "中国的首都是北京"） → 生成 "。"
         │
Step 4: 模型 forward（输入变为 "中国的首都是北京。"） → 生成 <EOS>（结束）
         │
         ▼
输出: "北京。"
```

每一次模型 forward 都包含两个阶段：**Prefill**（预填充）和 **Decode**（解码）。

## Prefill（预填充）

### 是什么

Prefill 是推理的第一步，一次性处理**全部输入 token**（即用户输入的 prompt）。它以并行方式计算所有输入位置对应的隐藏状态（hidden states），生成初始的 KV Cache，并预测第一个输出 token。

```
输入: "中国的首都是"

在 Prefill 阶段：
  ┌──┬──┬──┬──┬──┬──┐
  │中│国│的│首│都│是│  ← 全部 6 个 token 同时进入模型
  └──┴──┴──┴──┴──┴──┘
      │ 并行计算 ↓
  ┌──┬──┬──┬──┬──┬──┐
  │h1│h2│h3│h4│h5│h6│  ← 每个位置生成 hidden state
  └──┴──┴──┴──┴──┴──┘
      │ 只取最后一个位置
      ▼
  ┌──┐
  │北│  ← 第一个输出 token
  └──┘
```

### 特性

| 特性 | 说明 |
|------|------|
| **计算密集型** | 同时处理所有 token，矩阵乘法计算量巨大 |
| **通信瓶颈低** | 计算量大，GPU 通信开销可被计算掩盖 |
| **并行度高** | 序列内所有 token 可并行计算注意力 |
| **延迟指标** | **TTFT**（Time to First Token）—— 从请求发出到收到第一个 token 的时间 |

### 影响通信量的因素

| 因素 | 影响 |
|------|------|
| 序列长度（seq_len） | Prefill 通信量 ≈ O(seq_len × hidden_size)，长序列时急剧增加 |
| 批次大小（batch_size） | 多请求合并为一次 Prefill，通信量线性增加 |
| 模型宽度（hidden_size） | 直接影响 all-reduce 的数据量 |

## Decode（解码）

### 是什么

Decode 是推理的第二步及后续步骤，**逐 token 生成**输出序列。每步只处理最新生成的一个 token，利用之前 Prefill 生成的 KV Cache 来加速计算。

```
Prefill 完成后，进入 Decode 循环：

Step 1:  输入 token "北" + 已有 KV Cache → 生成 "京"
                       ↓
Step 2:  输入 token "京" + 已有 KV Cache → 生成 "。"
                       ↓
Step 3:  输入 token "。" + 已有 KV Cache → 生成 <EOS>
```

每一步都只计算新 token 的注意力，而无需重新计算前面所有 token 的注意力——这正是 KV Cache 的作用。

### 特性

| 特性 | 说明 |
|------|------|
| **内存带宽密集型** | 计算量小（一个 token），但需读取全部 KV Cache |
| **通信瓶颈高** | 计算量极小，GPU 通信延迟无法掩盖 |
| **顺序依赖** | 下一步依赖上一步的输出，无法并行 |
| **延迟指标** | **TPOT**（Time per Output Token）—— 每生成一个 token 的平均时间 |

### 为什么 Decode 是通信瓶颈

以 TP=8 的部署为例，Decode 一步中：

- **计算量**：只做 1 个 token 的注意力 + FFN，约几百万次浮点运算
- **通信量**：每层 all-reduce 传输 hidden_size × 2 bytes，约几十 KB
- **通信/计算比**：通信延迟（~5-50 µs）远大于计算时间（~1-2 µs）

这就是为什么 TP 在 Decode 阶段效率下降，而 PD 分离、推测解码等高级技术主要针对 Decode 阶段优化。

## Prefill 与 Decode 对比

| 维度 | Prefill | Decode |
|------|---------|--------|
| **处理方式** | 并行处理全部输入 token | 逐 token 自回归生成 |
| **计算密度** | 高（计算密集型） | 低（内存带宽密集型） |
| **单步耗时** | 长（数十到数百 ms） | 短（数 ms） |
| **通信能否掩盖** | ✅ 计算可掩盖通信 | ❌ 通信成为瓶颈 |
| **典型延迟指标** | TTFT（首 token 延迟） | TPOT（每 token 延迟） |
| **理想硬件** | 高算力 GPU（H100） | 高内存带宽 GPU（H200） |
| **通信量特征** | O(seq_len × hidden_size) | O(hidden_size) / 步 |
| **优化目标** | 降低 TTFB | 提高吞吐、降低 TPOT |

## KV Cache — 让 Decode 加速的关键

### 是什么

KV Cache 是 Transformer 推理中的核心加速技术。在自回归生成中，每个 token 的注意力计算需要关注之前的所有 token。如果不做缓存，每步都要重新计算所有历史 token 的 Key 和 Value 矩阵——代价极高。

KV Cache 将每一层、每个注意力头中已计算好的 **Key 矩阵**和 **Value 矩阵**存储下来，在后续 Decode 步骤中直接复用：

```
Step 1 (Prefill):  计算所有 token 的 K, V → 存入 KV Cache
                    KV Cache = [K1, V1, K2, V2, ..., K6, V6]

Step 2 (Decode):  只需计算新 token "北" 的 K7, V7
                  从 KV Cache 读取 [K1..K6, V1..V6] 用于注意力计算
                  更新 KV Cache = [..., K7, V7]

Step 3 (Decode):  只需计算新 token "京" 的 K8, V8
                  从 KV Cache 读取 [K1..K7, V1..V7]
                  更新 KV Cache = [..., K8, V8]
```

### KV Cache 的大小

```
KV Cache 大小 = n_layers × n_kv_heads × seq_len × d_head × 2 × sizeof(dtype)

示例：Llama-3-8B，seq_len=4096
  n_layers=32, n_kv_heads=8, d_head=128
  → 32 × 8 × 4096 × 128 × 2 × 2 字节 = **约 0.5 GB**

示例：Llama-3-70B，seq_len=4096
  n_layers=80, n_kv_heads=8, d_head=128
  → 80 × 8 × 4096 × 128 × 2 × 2 字节 = **约 1.34 GB**
```

KV Cache 随序列长度线性增长，是长上下文推理中最大的显存消耗来源。

### KV Cache 与分布式并行

| 并行策略 | KV Cache 的处理方式 |
|---------|-------------------|
| **TP（张量并行）** | 每个 TP rank 持有一部分 KV head，KV Cache 在 TP 组内分片 |
| **PP（流水线并行）** | 每个 PP rank 持有自己层范围内的 KV Cache |
| **DP（数据并行）** | 每个 DP 副本持有完整的 KV Cache（独立） |
| **EP（专家并行）** | KV Cache 与专家无关，按 TP/PP 方式管理 |
| **PD 分离** | Prefill 节点生成的 KV Cache 需**传输**到 Decode 节点 |

## 关键延迟指标

### TTFT（Time to First Token）

从客户端发送请求到收到第一个输出 token 的时间。主要取决于 **Prefill 耗时** + 网络传输。

```
TTFT = Prefill 时间 + （若有 PD 分离）KV Cache 传输时间
```

低 TTFT 要求：快速 Prefill、低网络延迟。

### TPOT（Time per Output Token）

每生成一个输出 token 的平均时间。主要取决于 **Decode 单步耗时**。

```
TPOT = Decode 单步时间 ≈ max(model_forward_time, all_reduce_latency)
```

低 TPOT 要求：减少 Decode 单步延迟、优化 TP 通信。

### Throughput（吞吐量）

系统每秒生成的 token 总数。

```
Throughput = batch_size / TPOT × tokens_per_request
```

高吞吐要求：增大 batch size、高效调度、减少通信开销。

## 常见的推理执行模式

| 模式 | 说明 | 适用场景 |
|------|------|---------|
| **单请求（Online）** | 逐请求推理，低延迟优先 | 交互式聊天、实时应用 |
| **静态批处理（Static Batching）** | 固定 batch 一起 Prefill + Decode | 离线批量推理 |
| **连续批处理（Continuous Batching）** | 动态管理 batch，请求完成立刻插入新请求 | 在线服务（SGLang 采用） |
| **Speculative Decoding（推测解码）** | 草稿模型生成候选 + 目标模型批量验证 | 加速 Decode（2-3x） |
| **PD 分离（PD Disaggregation）** | Prefill 和 Decode 分到不同集群 | 高并发场景、异构硬件 |

## 关键概念速查表

| 概念 | 一句话定义 |
|------|-----------|
| **Token** | 文本的最小单位（词/子词/字符），模型输入输出的基本单元 |
| **Hidden state** | token 经过 Transformer 层后的向量表示，维度 = hidden_size |
| **Logits** | 模型最后一层输出的原始分数（未归一化），维度 = vocab_size |
| **Softmax** | 将 logits 转化为概率分布 |
| **Sampling** | 从概率分布中选择实际输出 token 的策略（greedy/top-k/top-p/temperature） |
| **Attention** | Transformer 的核心机制，让每个 token 关注序列中其他 token |
| **KV Cache** | 缓存已算好的 Key/Value 矩阵，避免重复计算 |
| **Autoregressive** | 每次输出作为下一步输入的自回归生成方式 |
| **Prefill** | 并行处理全部输入 token 的阶段 |
| **Decode** | 逐 token 生成的阶段 |
| **TTFT** | 首 token 到达时间 |
| **TPOT** | 每输出 token 的平均时间 |
| **Continuous Batching** | SGLang 采用的动态批处理技术 |

## 与后续章节的关联

掌握上述概念后，在后续学习中将能更好地理解：

- **阶段二（SRT 核心）**：Scheduler 如何管理 Prefill/Decode 的调度？Continuous Batching 如何工作？
- **阶段三（模型执行）**：模型的 forward 过程如何拆解为 Prefill 和 Decode 两个路径？
- **阶段四（分布式计算）**：TP 在 Prefill 和 Decode 阶段的通信开销为何差异巨大？PD 分离为何要把两个阶段拆开？
- **阶段五（内存性能）**：KV Cache 管理策略如何影响显存利用率和推理吞吐？
