# 测试体系

> 核心文件：`test/`、`python/sglang/test/`

## 概述

SGLang 的测试体系分为三个层级：**单元测试 → 集成测试 → 手动测试**，分布在 `test/` 顶层目录和 `python/sglang/test/` 包内。

## 测试目录结构

```
test/
├── pytest.ini              ← Pytest 配置（asyncio_mode = auto）
├── run_suite.py            ← 测试运行器入口
├── srt/                    ← SRT 集成测试
│   ├── models/             ← 模型测试
│   └── test_*.py           ← 60+ 测试文件
├── registered/             ← CI 注册的主测试库（75+ 子目录）
│   ├── models_e2e/         ← 模型端到端测试
│   ├── scheduler/          ← 调度器测试
│   ├── lora/               ← LoRA 测试
│   ├── spec_decode/        ← 推测解码测试
│   └── ...
├── manual/                 ← 多 GPU 手动测试
│   ├── 4-gpu-models/
│   └── 8-gpu-models/
└── lm_eval_configs/        ← LM Eval Harness 配置

python/sglang/test/         ← 测试基础架构（被 test/ 引用）
├── test_utils.py           ← 核心工具函数（89KB）
├── runners.py              ← 测试运行器抽象
├── server_fixtures/        ← Pytest fixtures
│   ├── default_fixture.py
│   ├── disaggregation_fixture.py
│   ├── eagle_fixture.py
│   └── ...
├── kits/                   ← 可复用的测试工具包
│   ├── basic_api_contract_kit.py
│   ├── basic_decode_correctness_kit.py
│   ├── json_constrained_kit.py
│   ├── kl_divergence_kit.py
│   └── ...
└── ci/                     ← CI 注册工具
    ├── ci_register.py
    └── ci_utils.py
```

## 测试类别

| 类别 | 位置 | 说明 |
|------|------|------|
| 模型端到端测试 | `registered/models_e2e/` | 验证具体模型（Llama、Qwen 等）的正确性 |
| 调度器测试 | `registered/scheduler/` | 调度策略和批处理逻辑 |
| LoRA 测试 | `registered/lora/` | LoRA 适配器加载和推理 |
| 推测解码测试 | `registered/spec_decode/` | Eagle、DFlash、N-gram |
| 约束解码测试 | `registered/constrained/` | JSON Schema、grammar |
| 分布式测试 | `registered/distributed/` | TP/PP/DP 通信 |
| SRT 集成测试 | `srt/` | 引擎、API 端点等集成测试 |
| 手动测试 | `manual/` | 4-8 GPU 的大模型测试 |

## 测试运行器

`run_suite.py` 是测试运行入口，支持多种运行模式：

```bash
# 运行特定测试套件
python test/run_suite.py --suite srt

# 运行注册的测试模块
python test/run_suite.py --suite registered/models_e2e
```

## 编写测试

```python
# test/registered/scheduler/test_schedule_batch.py
from sglang.test.test_utils import CustomTestCase

class TestScheduleBatch(CustomTestCase):
    def test_basic_batch(self):
        # 测试基本批处理逻辑
        ...
```

> 编写新测试的详细指南：`run_skill("write-sglang-test")`

## Pytest 配置

`test/pytest.ini`：
```ini
[pytest]
asyncio_mode = auto
```

启用 `asyncio_mode = auto` 使得异步测试函数可以直接编写。

## 学习产出

- 理解 SGLang 的三级测试体系：单元测试 → 集成测试 → 手动测试
- 了解测试目录结构和 `python/sglang/test/` 中的共享基础设施
- 掌握 `run_suite.py` 的运行方式
