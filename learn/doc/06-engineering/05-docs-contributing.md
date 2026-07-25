# 文档、贡献指南与 Examples

> 核心文件：`docs_new/`、`CONTRIBUTING.md`、`examples/`

## 文档系统（`docs_new/`）

SGLang 使用 **Mintlify** 构建文档网站，源码在 `docs_new/` 目录。

### 目录结构

```
docs_new/
├── index.mdx              ← 首页
├── docs.json              ← Mintlify 配置（51KB）
├── CONTRIBUTING.md        ← 贡献指南
├── AGENTS.md              ← AI Agent 配置
├── cookbook/              ← Cookbook 示例
│   ├── intro.mdx
│   ├── base/              ← 基础篇
│   │   ├── benchmarks/
│   │   └── reference/
│   ├── autoregressive/    ← 自回归模型
│   ├── diffusion/         ← 扩散模型
│   ├── omni/              ← 多模态
│   ├── specbundle/        ← 推测解码
│   └── vla/               ← Vision-Language-Action
├── src/snippets/          ← 可复用的代码片段
├── cards/                 ← 首页卡片
├── demo/                  ← 演示
├── scripts/
└── custom.css
```

### 构建与预览

```bash
# 本地运行（需要 Node.js）
npx mintlify dev

# 检查断链
npx mintlify broken-links
```

### Cookbook 系统

`cookbook/` 目录包含按类型组织的使用示例，每个 cookbook 页面由配置驱动：

```
cookbook/
├── intro.mdx              ← 引导页
├── base/                  ← 基础使用（benchmark、reference）
├── autoregressive/        ← 自回归模型示例
├── diffusion/             ← 扩散模型示例
├── omni/                  ← 多模态示例
├── specbundle/            ← 推测解码示例
└── vla/                   ← VLA 示例
```

> 新增 Cookbook 页面：`run_skill("cookbook-add-model")`
> 迁移旧模板：`run_skill("cookbook-migrate-model")`

## 贡献指南（`CONTRIBUTING.md`）

`CONTRIBUTING.md` 位于 `docs_new/CONTRIBUTING.md`，包含：

- **开发环境搭建**：克隆、安装依赖、验证环境
- **分支策略**：feature branch → main
- **PR 流程**：描述模板、测试要求、review 流程
- **代码规范**：pre-commit、命名约定
- **测试要求**：新功能必须包含测试

### 行为准则

`CODE_OF_CONDUCT.md`（项目根目录）定义了社区的参与者行为准则。

## Examples（`examples/`）

`examples/` 目录包含纯 Python 使用示例：

| 子目录 | 说明 |
|--------|------|
| `runtime/` | Engine API 使用时示例（chain_of_verification、lora、multimodal 等） |
| `frontend_language/` | 前端语言使用（quick_start、usage） |
| `profiler/` | Profiling 示例 |
| `monitoring/` | 监控集成示例 |
| `sagemaker/` | AWS SageMaker 部署 |
| `checkpoint_engine/` | Checkpoint 引擎使用 |
| `chat_template/` | Chat 模板配置 |
| `usage/` | 通用使用示例 |
| `sgl-model-gateway/` | Rust 网关 |
| `experimental/sgl-router/` | Rust 路由器 |

> 注意：所有 example 目前为 Python，无 JavaScript 示例。

## 从阅读到贡献的路径推荐

```
1. 阅读阶段一、二 → 理解项目全貌
2. 阅读阶段三、四 → 深入核心实现
3. 阅读阶段五 → 理解内存和性能
4. 阅读本阶段 → 掌握工程实践

准备贡献：
   ├── 熟悉 CI 流程（阶段六 02-ci-cd）
   ├── 设置 pre-commit（阶段六 04-code-style-env）
   ├── 阅读 CONTRIBUTING.md
   ├── 通过 good first issue 入手
   └── 提交 PR 后通过 PR Gate
```

## 学习产出

- 了解 Mintlify 文档系统的结构和构建方式
- 了解 Cookbook 系统的配置驱动模型
- 了解贡献指南的主要内容
- 掌握从阅读到贡献的完整路径
