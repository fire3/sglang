# 阶段六：工程实践与社区贡献

> 目标：理解 SGLang 的工程实践——测试体系、CI/CD 流程、调试方法论和贡献指南，为实际参与开发做准备。

## 目录

1. [测试体系](01-testing.md)
2. [CI/CD 管道](02-ci-cd.md)
3. [调试方法论](03-debugging.md)
4. [代码规范、环境变量与运行时配置](04-code-style-env.md)
5. [文档、贡献指南与 Examples](05-docs-contributing.md)
6. [Benchmark、环境检查与常用技能](06-benchmark-tools.md)

## 工程基础设施总览

```
┌─────────────────────────────────────────────────────────────────┐
│                    SGLang 工程基础设施                            │
├─────────────┬─────────────┬──────────────┬──────────────────────┤
│   测试体系   │   CI/CD     │   代码规范   │    文档与贡献         │
│             │             │              │                      │
│  test/      │ .github/    │ pre-commit   │  docs_new/            │
│  ├── srt/   │ ├── pr-gate │ ├── ruff     │  ├── Mintlify docs    │
│  ├── registered/│ ├── pr-test│ ├── black ├── cookbook/           │
│  ├── manual/│ ├── nightly │ ├── isort    │  ├── CONTRIBUTING.md  │
│  └── run_suite.py│── lint/│ └── codespell│  └── integrations/    │
│             │             │              │                      │
│  pytest +   │ GitHub      │ .pre-commit  │  Mintlify +          │
│  custom     │ Actions     │ config.yaml  │  Markdown            │
│  framework  │             │              │                      │
└─────────────┴─────────────┴──────────────┴──────────────────────┘
```
