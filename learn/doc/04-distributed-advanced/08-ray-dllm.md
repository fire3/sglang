# Ray 集成与 DLLM 框架

> 核心文件：`python/sglang/srt/ray/`、`python/sglang/srt/dllm/`

## Ray 集成

Ray 是 SGLang 的分布式编排层，用于在多节点环境中管理 SGLang 组件（Engine、Scheduler、HTTP Server）的生命周期。

### 架构总览

```python
ray/
├── engine.py               ← RayEngine：分布式编排入口
├── http_server.py          ← Ray 托管的 HTTP 服务
├── scheduler_actor.py      ← Ray Actor 封装的 Scheduler
└── data_parallel_controller.py ← Ray 版 DP 控制器
```

### RayEngine（`engine.py`）

`RayEngine` 是 Ray 模式下的核心入口。它将 SGLang 的各个组件作为 Ray Actor 启动，通过 Ray 的对象存储和任务系统协调通信：

```python
class RayEngine:
    def __init__(self, server_args):
        # 1. 初始化 Ray 集群
        ray.init(address=server_args.ray_address)

        # 2. 为每个 GPU 创建 Scheduler Actor
        self.schedulers = [
            SchedulerActor.remote(rank=i)
            for i in range(num_gpus)
        ]

        # 3. 创建 HTTP Server Actor
        self.http_server = HTTPServerActor.remote()

    async def handle_request(self, request):
        # 通过 Ray 远程调用分发请求
        result = await self.schedulers[0].handle.remote(request)
        return result
```

### SchedulerActor（`scheduler_actor.py`）

将 SGLang 的 `Scheduler` 封装为 Ray Actor，使其可以在 Ray 集群中远程调用：

```python
@ray.remote
class SchedulerActor:
    def __init__(self, rank):
        self.scheduler = Scheduler(rank)

    def handle(self, request):
        return self.scheduler.handle_request(request)
```

### HTTP Server Actor（`http_server.py`）

Ray 版本的 HTTP 服务器：

```python
@ray.remote
class HTTPServerActor:
    def __init__(self):
        self.app = create_app()
        # 监听端口...

    def get_requests(self):
        # 从 Ray 对象存储获取请求
        ...
```

### 使用场景

Ray 集成主要适用于：

- **多节点部署**：跨多台物理机运行 SGLang
- **弹性扩缩**：Ray 的自动扩缩容能力
- **资源管理**：利用 Ray 的调度器管理 GPU 资源

## DLLM 框架

DLLM（Diffusion Large Language Model）是 SGLang 对**扩散语言模型**的支持框架。与传统的自回归生成不同，扩散语言模型通过迭代去噪生成文本。

### 核心文件

```
dllm/
├── config.py                  ← DllmConfig 配置类
├── algorithm/                 ← 生成算法
│   ├── base.py               ← 算法基类
│   ├── joint_threshold.py    ← JointThreshold 算法
│   └── low_confidence.py      ← LowConfidence 算法
└── mixin/                     ← Scheduler 混入
    ├── req.py                ← 请求管理混入
    └── scheduler.py           ← 调度逻辑混入
```

### DllmConfig（`config.py`）

```python
@dataclass
class DllmConfig:
    block_size: int = 32
    mask_id: int = 126336       # 特殊掩码 token ID
    algorithm: str = "joint_threshold"
    max_running_requests: int = 0

    # 自动检测模型架构
    # LLaDA2MoeModelLM → MoE 扩散模型
    # SDARForCausalLM / SDARMoeForCausalLM → 扩散自回归混合
```

### 生成算法

| 算法 | 说明 | 适用场景 |
|------|------|---------|
| `JointThreshold` | 联合阈值去噪 | 标准扩散 LLM |
| `LowConfidence` | 低置信度优先去噪 | 高质量生成 |

### SchedulerDllmMixin（`mixin/scheduler.py`）

为 Scheduler 添加扩散 LLM 调度能力：

```python
class SchedulerDllmMixin:
    def get_new_batch_dllm(self):
        # 创建扩散模型的特殊 prefill batch
        ...

    def process_batch_result_dllm(self, batch):
        # 处理 FDFO（First-Done-First-Out）模式的 batch 结果
        ...
```

## 学习产出

- 理解 Ray 集成如何将 SGLang 组件部署到多节点集群
- 了解 `RayEngine` 的 Actor 化管理模式
- 理解 DLLM 框架对扩散语言模型的支持
- 了解扩散 LLM 与传统自回归解码的本质区别
