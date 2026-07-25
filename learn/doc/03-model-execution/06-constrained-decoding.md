# 约束解码（Constrained Decoding）

> 核心文件：`python/sglang/srt/constrained/`

## 概述

约束解码（也称为结构化输出）是 SGLang 的关键创新之一。它允许在 token 生成过程中施加**硬约束**，确保输出符合特定的格式要求——如 JSON Schema、正则表达式、CFG（上下文无关文法）或推理标签格式。相比后处理验证，约束解码在生成过程中直接屏蔽非法 token，避免无效输出并降低延迟。

## 架构总览

```
约束定义（用户指定）
    │
    ├── JSON Schema
    ├── 正则表达式
    ├── CFG 文法
    └── 推理标签（&lt;think&gt; 等）
    │
    ▼
GrammarManager                       ← grammar_manager.py
    │
    ├── 编译为有限状态机（FSM）
    ├── 为每个请求维护语法状态
    └── 生成词汇掩码
    │
    ▼
Grammar 后端（多选一）
    │
    ├── xgrammar_backend.py          ← XGrammar（BNF→token 掩码）
    ├── outlines_backend.py          ← Outlines（regex→FSM）
    ├── llguidance_backend.py        ← LLGuidance（缓存编译）
    └── reasoner_grammar_backend.py  ← 推理器语法（&lt;think&gt; 标签）
    │
    ▼
词汇掩码（vocab_mask）
    │
    └──→ SamplingBatchInfo.vocab_mask
            │
            ▼
        采样器（应用掩码，屏蔽非法 token）
```

## 核心组件

### GrammarManager（`grammar_manager.py`）

`GrammarManager` 是约束解码的中央协调器：

- **语法编译**：将 JSON Schema / regex / CFG 编译为有限状态机
- **状态维护**：每个请求跟踪当前语法状态（在 FSM 中的位置）
- **掩码生成**：根据当前状态计算哪些 token 是合法的
- **缓存**：复用已编译的语法，避免重复编译开销

```python
class GrammarManager:
    def init_grammar(self, request):
        # 将约束编译为 FSM
        backend = create_grammar_backend(request.grammar_type)
        fsm = backend.compile(request.grammar)
        return GrammarState(fsm)

    def get_vocab_mask(self, grammar_state):
        # 根据当前 FSM 状态计算合法 token 掩码
        return grammar_state.compute_allowed_tokens()
```

### 语法后端子（`base_grammar_backend.py`）

定义了 `BaseGrammarBackend` 抽象基类和 `create_grammar_backend()` 工厂函数，运行时根据配置选择后端。

### XGrammar 后端子（`xgrammar_backend.py`）

使用 [XGrammar](https://github.com/mlc-ai/xgrammar) 库，将 BNF 文法转换为 token 级别的掩码：

- 支持 JSON Schema、正则表达式和 CFG
- 高性能的掩码生成（使用 bitset 或 tensor 掩码）
- 编译缓存避免重复工作

### Outlines 后端子（`outlines_backend.py`）

使用 [Outlines](https://github.com/dottxt-ai/outlines) 库，将正则表达式转换为有限状态机：

- 成熟稳定的 regex→FSM 转换
- 支持 `outlines_jump_forward.py` 中的跳前向解码优化
- 跳前向：当 FSM 明确指向固定字符串时，直接生成多 token 而非逐 token 生成

### LLGuidance 后端子（`llguidance_backend.py`）

使用 [LLGuidance](https://github.com/guidance-ai/llguidance) 后端：

- 高效的语法编译缓存
- 轻量级集成

### ReasonerGrammarBackend（`reasoner_grammar_backend.py`）

专门为**推理模型**（如 DeepSeek-R1 系列）设计的语法后端：

- 处理 `&lt;think&gt;` / `&lt;/think&gt;` 等推理标签的结构化输出
- 管理推理阶段与回答阶段的语法切换
- 确保模型输出符合推理流程的格式要求

## 与采样器的集成

约束解码的词汇掩码通过 `SamplingBatchInfo` 传递到采样器：

```
GrammarManager.get_vocab_mask(grammar_state)
    → 返回二进制掩码（1=允许, 0=禁止）
    → 写入 SamplingBatchInfo.vocab_mask
    → Sampler 在采样前应用掩码：
        logits[~vocab_mask] = -inf
        probs = softmax(logits)
        # 现在非法 token 的概率为 0
```

## 性能优化

SGLang 在约束解码上有多项优化：

1. **编译缓存**：相同语法不会重复编译
2. **跳前向解码**：当语法确定时，一次生成多个 token
3. **bitset 掩码**：使用高效的数据结构表示词汇掩码
4. **异步掩码更新**：掩码生成与模型计算流水线重叠

## JSON Schema 约束示例

```
用户请求: {"type": "object", "properties": {"name": {"type": "string"}}}
    ↓
GrammarManager 编译为 FSM
    ↓
Step 1: FSM 状态 = { 只能输出 '{' }
    → 词汇掩码只允许 '{' 对应的 token
Step 2: FSM 状态 = { 可以输出 '"name"' 或空白 }
    → 词汇掩码只允许 '"' 和空白字符
    ...
Step N: FSM 状态 = { 只能输出 '}' }
    → 词汇掩码只允许 '}' 对应的 token
```

## 学习产出

- 理解约束解码的原理：将格式约束编译为 FSM，再转换为词汇掩码
- 了解四种语法后端（XGrammar / Outlines / LLGuidance / Reasoner）的差异
- 理解词汇掩码如何与 `SamplingBatchInfo` 和 `Sampler` 集成
- 掌握跳前向解码（jump-forward）的优化策略
- 了解推理器语法后端对 &lt;think&gt; 标签的特殊处理
