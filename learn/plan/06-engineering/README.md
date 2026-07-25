# 阶段六：工程实践与社区贡献

## 目标
理解 SGLang 的工程实践：测试体系、CI/CD 流程、调试方法论和贡献指南，为实际参与开发做准备。

## 分析内容

### 6.1 测试体系
- `test/` — 顶层测试目录
  - `test/srt/` — SRT 层级测试（重点）
  - `test/manual/` — 手动测试
  - `test/registered/` — 注册测试
  - `test/run_suite.py` — 测试运行器
  - `test/pytest.ini` — Pytest 配置
- `python/sglang/test/` — Python 包内测试
- 理解测试类别：单元测试 vs 集成测试 vs 性能测试
- 推荐使用技能：`run_skill("write-sglang-test")`

### 6.2 CI/CD 管道
- `.github/` — GitHub Actions 工作流
  - 理解 stage 编排、测试分区、门控机制
- 推荐使用技能：`run_skill("ci-workflow-guide")`

### 6.3 调试方法论
- **CUDA 崩溃调试**：`run_skill("debug-cuda-crash")`
- **分布式 Hang 调试**：`run_skill("debug-distributed-hang")`
- **生产事故排查**：`run_skill("sglang-prod-incident-triage")`
- **Profiling 追踪生成**：`run_skill("generate-profile")`
- **torch profiler 分析**：`run_skill("llm-torch-profiler-analysis")`

### 6.4 代码规范与风格
- `.pre-commit-config.yaml` — 预提交检查
- `.isort.cfg` — Import 排序
- `.codespellrc` — 拼写检查
- `.coveragerc` — 覆盖率配置
- **大类的代码风格**：`run_skill("large-class-style")` — `Scheduler`, `TokenizerManager`, `ModelRunner`

### 6.5 环境变量约定
- `python/sglang/srt/environ.py` — 所有环境变量的定义和访问
- 推荐使用技能：`run_skill("env-var-conventions")`

### 6.6 运行时配置约定
- 技能：`run_skill("sglang-runtime-context")` — RuntimeContext 层级
- `python/sglang/srt/runtime_context.py`
- `python/sglang/srt/server_args.py`

### 6.7 文档与贡献
- `docs_new/` — Mintlify 文档网站
  - 文档结构分析
  - Cookbook 系统：`docs_new/cookbook/`
- `CONTRIBUTING.md`（在 `docs_new/` 中）
- `CODE_OF_CONDUCT.md`
- 理解 Cookbook 格式：`run_skill("cookbook-add-model")`

### 6.8 Example 集合
- `examples/` — 使用示例

### 6.9 Benchmark 套件
- `benchmark/` — 性能基准测试（46 个子目录）
- `python/sglang/benchmark/` — Python 层基准
- 各个 `bench_*.py` 脚本

### 6.10 Environment Check
- `python/sglang/check_env.py` — 环境状态检查工具
- `python/sglang/compile_deep_gemm.py` — DeepGEMM 编译

### 6.11 常用技能索引
| 技能 | 用途 |
|---|---|
| `run_skill("test")` | 运行测试套件并诊断失败 |
| `run_skill("review")` | 审查当前分支变更 |
| `run_skill("security_review")` | 安全审查 |
| `run_skill("mechanical-refactor-verify")` | 机械重构验证 |
| `run_skill("sglang-cherrypick")` | Cherry-pick 合并 PR 到发布分支 |
| `run_skill("sglang-bisect-ci-regression")` | CI 回归二分定位 |
| `run_skill("write-sglang-test")` | 编写新测试 |
| `run_skill("init")` | 初始化/刷新 AGENTS.md |

## 产出
- 测试分类体系与运行方式
- CI 阶段划分图
- 常用调试流程速查表
- 从阅读到贡献的路径建议

## 参考文件
| 文件 | 位置 |
|---|---|
| AGENTS.md | `.claude/AGENTS.md` |
| Dev Container | `.devcontainer/` |
| 会话历史 | 可通过 `list_sessions` 查看 |
