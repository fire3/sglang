# 阶段一：项目概览与基础架构

## 目标
建立对 SGLang 项目的整体认知：它是做什么的、如何组织的、核心模块间的关系是什么。

## 分析内容

### 1.1 项目背景与定位
- 阅读 README.md，理解项目目标与核心特性
- 了解 RadixAttention、前缀缓存（prefix caching）等核心技术创新
- 了解支持的硬件平台（NVIDIA/AMD/Intel/TPU/Ascend）和模型类型（LLM/多模态/扩散模型）
- 关注项目的社区生态与应用规模

### 1.2 顶层目录结构
| 目录/文件 | 用途 |
|---|---|
| `python/sglang/` | 主 Python 包 |
| `python/sglang/srt/` | 服务端运行时（SGLang Runtime）— **核心引擎** |
| `python/sglang/lang/` | SGLang 前端语言 — 编程接口 |
| `python/sglang/jit_kernel/` | JIT 编译的 CUDA 内核 |
| `sgl-kernel/` | 预编译的 AOT CUDA/C++ 内核包 |
| `rust/` | Rust 组件（gRPC 和 multimodal 代理） |
| `proto/` | Protocol Buffers 定义 |
| `test/` | 测试套件（srt/manual/registered） |
| `benchmark/` | 性能基准测试 |
| `docs_new/` | Mintlify 文档网站 |
| `3rdparty/` | 第三方依赖 |
| `docker/` | Docker 镜像构建 |

### 1.3 Python 包入口分析
- 阅读 `python/sglang/__init__.py` — 了解导出接口
- 阅读 `python/sglang/launch_server.py` — 服务启动入口
- 阅读 `python/sglang/global_config.py` — 全局配置
- 阅读 `python/sglang/version.py` — 版本信息

### 1.4 构建系统
- 阅读 `python/pyproject.toml` — 项目元数据与依赖
- 阅读 `python/setup.py` — 编译安装脚本
- 了解多平台 pyproject 变体（cpu/npu/xpu/other）

### 1.5 前端语言（sglang.lang）
- 阅读 `python/sglang/lang/` 下的文件：
  - `api.py` — 用户 API
  - `ir.py` — 中间表示
  - `interpreter.py` — 解释器
  - `tracer.py` — 追踪器
  - `chat_template.py` — 聊天模板
  - `choices.py` — 选择结构
  - `backend/` — 后端抽象

### 1.6 CLI 与工具
- 阅读 `python/sglang/cli/` — 命令行接口
- 阅读 `python/sglang/utils.py` — 通用工具函数
- 阅读 `python/sglang/check_env.py` — 环境检查脚本

## 产出
- 项目结构图（目录树 + 模块依赖关系）
- 核心模块职责清单
- SGLang 前端语言与后端运行时之间的分界理解

## 参考文件
| 文件 | 位置 |
|---|---|
| 项目主页 | `README.md` |
| 贡献指南 | `docs_new/CONTRIBUTING.md` |
| 代码规范 | `.pre-commit-config.yaml`, `.isort.cfg` |
