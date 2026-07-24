# CI/CD 管道

> 核心文件：`.github/`（GitHub Actions 工作流）

## 概述

SGLang 使用 GitHub Actions 做 CI/CD，管道按阶段组织、逐级门控，确保合入代码的质量。

## CI 阶段划分

```
PR 提交 → Lint → PR Test → PR Gate → Merge → Nightly
  │        │        │          │                 │
  │     ruff    sgl-kernel   stage 测试      NVIDIA 全量
  │     black   JIT kernel  分区 1-3         AMD 全量
  │     isort   Rust                          NPU 全量
  │     codespell multimodal                   MUSA 全量
  │     clang   test/                          Intel 全量
```

### 阶段一：Lint（`lint.yml`）

每次 PR 和 push 触发，检查代码格式和风格：

| 检查项 | 工具 | 说明 |
|--------|------|------|
| Python 格式化 | black | 代码风格统一 |
| Import 排序 | isort | 导入顺序检查 |
| Python 检查 | ruff | F401/F821/UP037 规则 |
| C++/CUDA 格式 | clang-format | C++ 代码格式 |
| 拼写检查 | codespell | 拼写错误 |
| 链接检查 | lychee | 断链检测 |
| 通用检查 | pre-commit-hooks | 空白字符、YAML、TOML 等 |

### 阶段二：PR Test（`pr-test.yml`、`pr-test-extra.yml`）

并行的测试矩阵，在不同硬件平台上运行：

| 工作流 | 平台 | 测试范围 |
|--------|------|---------|
| `pr-test.yml` | NVIDIA GPU | 核心功能测试 |
| `pr-test-amd.yml` | AMD ROCm | AMD 兼容性测试 |
| `pr-test-npu.yml` | Ascend NPU | NPU 兼容性测试 |
| `pr-test-musa.yml` | Moore Threads | MUSA 兼容性测试 |
| `pr-test-xpu.yml` | Intel XPU | XPU 兼容性测试 |

### 阶段三：PR Gate（`pr-gate.yml`）

合入门控，包含：

- **`pr-test-stage.yml`** — 分区测试（stage 1/2/3），按模型/特性分区
- **`pr-test-check-changes.yml`** — 变更检测，决定需要运行哪些测试

### 阶段四：Nightly（`nightly-*.yml`）

每日全量测试（30+ 工作流）：

- `nightly-test-nvidia.yml` — NVIDIA 全量模型测试
- `nightly-test-amd.yml` — AMD ROCm 全量测试
- `nightly-test-npu.yml` — Ascend NPU 全量测试
- 发布相关：`release-docker.yml`、`release-pypi.yml`、`release-whl-kernel.yml`

## 基础设施工作流

| 工作流 | 用途 |
|--------|------|
| `labeler.yml` | 自动添加 PR 标签 |
| `slash-command-handler.yml` | 处理 `/` 斜杠命令 |
| `rerun-test.yml` | 重跑失败的测试 |
| `bot-bump-*.yml` | 依赖更新机器人 |
| `actions/check-maintenance/` | 维护状态检查 |
| `actions/wait-for-jobs/` | 作业等待协调 |
| `actions/upload-cuda-coredumps/` | CUDA 崩溃上传 |

## 发布管道

```yaml
# 发布流程
release-tag.yml        ← 打标签 → 
release-pypi.yml       ← PyPI 发布 →
release-docker*.yml    ← Docker 镜像发布 →
release-whl-kernel.yml ← sgl-kernel Wheel 发布
```

## Skill 参考

> 详细的 CI 工作流指南：`run_skill("ci-workflow-guide")`

> CI 回归二分定位：`run_skill("sglang-bisect-ci-regression")`

## 学习产出

- 理解 SGLang 的四阶段 CI 管道（Lint → PR Test → PR Gate → Nightly）
- 了解多平台 CI 的并行测试矩阵（NVIDIA/AMD/NPU/MUSA/Intel）
- 掌握发布管道的流程（Tag → PyPI → Docker → Wheel）
