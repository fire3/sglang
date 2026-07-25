# 代码规范、环境变量与运行时配置

> 核心文件：`.pre-commit-config.yaml`、`python/sglang/srt/environ.py`、`python/sglang/srt/runtime_context.py`

## 代码规范

SGLang 使用 `pre-commit` 管理代码规范，在提交和推送时自动检查。

### 配置文件位置

| 文件 | 用途 |
|------|------|
| `.pre-commit-config.yaml` | 所有 hook 定义 |
| `.isort.cfg` | Import 排序配置 |
| `.codespellrc` | 拼写检查配置 |
| `.coveragerc` | 覆盖率配置 |

### 启用的 Hook

| 类别 | Hook | 阶段 |
|------|------|------|
| Python 格式化 | `black-jupyter` | pre-commit |
| Import 排序 | `isort` | pre-commit |
| Python 检查 | `ruff`（F401/F821/UP037） | pre-commit |
| 拼写检查 | `codespell` | pre-commit |
| C++/CUDA 格式 | `clang-format` | pre-commit |
| Notebook 清理 | `nbstripout` | pre-commit |
| 链接检查 | `lychee` | manual |
| Mintlify 检查 | `mint broken-links` | manual |
| 通用检查 | `check-yaml`, `check-toml`, `check-ast` 等 14 个 | pre-commit |
| 大小限制 | `check-added-large-files`（1500KB） | pre-commit |
| 安全检查 | `detect-private-key`, `check-merge-conflict` | pre-commit |
| 本地检查 | `check-chinese-characters`, `rustfmt` 等 | pre-commit |

### 使用方式

```bash
# 安装 hook
pre-commit install

# 手动运行所有 hook
pre-commit run --all-files

# 运行特定 hook
pre-commit run ruff --all-files
```

### 大类代码风格

SGLang 中的三个超大 class（`Scheduler`、`TokenizerManager`、`ModelRunner`）有特殊的代码风格约定，称为"冻结代码"风格：

- 这些类由于历史原因已经变得很大
- 新代码应添加为独立模块/函数而非继续扩充类
- 重构时应以"提取独立组件"为目标

> 详细说明：`run_skill("large-class-style")`

## 环境变量系统（`environ.py`）

SGLang 的所有环境变量集中定义在 `environ.py` 中，采用**类型化描述符**系统：

```python
# 环境变量的定义方式
class Envs:
    # 各分类的环境变量
    # 模型下载
    SGLANG_USE_MODELSCOPE = EnvBool("SGLANG_USE_MODELSCOPE", default=False)

    # 服务器配置
    SGLANG_TORCH_PROFILER_DIR = EnvStr("SGLANG_TORCH_PROFILER_DIR", default="/tmp")

    # CUDA Graph
    SGLANG_GRAPH_DISABLE_PAD_VOCAB_SIZE = EnvBool(...)

    # 调度
    SGLANG_ENABLE_OVERLAP_SCHEDULER = EnvBool(...)
```

### 环境变量类型

| 类型 | Python 类型 | 说明 |
|------|-----------|------|
| `EnvBool` | `bool` | `true`/`1`/`yes` 等 |
| `EnvInt` | `int` | 整数值 |
| `EnvFloat` | `float` | 浮点值 |
| `EnvStr` | `str` | 字符串 |
| `EnvTuple` | `tuple` | 逗号分隔的元组 |
| `EnvJSON` | `dict/list` | JSON 格式 |

### 迁移支持

- **`SGL_*` → `SGLANG_*`**：自动迁移旧命名前缀
- **别名支持**：`EnvBoolWithAlias` 等支持旧名称并发出 DeprecationWarning
- **废弃标记**：环境变量被 CLI flag 替代后，自动警告并提示使用 `--flag`

### 命名约定

所有环境变量以 `SGLANG_` 前缀开头，旧 `SGL_` 前缀自动迁移。

> 完整规范：`run_skill("env-var-conventions")`

## 运行时配置

`RuntimeContext` 负责管理进程级的运行时状态：

| 组件 | 说明 |
|------|------|
| `get_server_args()` | 获取当前进程的 `ServerArgs` |
| `get_parallel()` | 获取并行组信息（TP rank/size 等） |
| `get_attn_backend()` | 获取当前注意力后端 |

RuntimeContext 在进程启动时初始化，通过线程局部变量（`contextvars`）传递。

> 详细说明：`run_skill("sglang-runtime-context")`

## 学习产出

- 掌握 pre-commit hook 的使用和配置
- 理解环境变量的类型化定义系统和命名约定
- 了解 RuntimeContext 的层级结构和访问方式
- 了解大类代码的"冻结代码"风格约定
