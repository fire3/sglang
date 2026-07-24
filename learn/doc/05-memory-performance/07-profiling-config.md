# Profiling、配置与插件系统

> 核心文件：`python/sglang/profiler.py`、`python/sglang/srt/configs/`、`python/sglang/srt/plugins/`、`python/sglang/srt/debug_utils/`

## Profiling 工具

SGLang 提供了命令行 profiling 工具，用于性能分析和瓶颈定位。

### 使用方式

```bash
# 对一个正在运行的 SGLang 服务器进行 profiling
python -m sglang.profiler \
  --url http://localhost:30000 \
  --num-steps 10 \
  --output-dir /tmp/profile
```

### 核心功能

```python
# profiler.py 的关键函数
def run_profile(url, num_steps, activities, output_dir):
    # 1. POST /start_profile 启动 profiler
    # 2. 等待 num_steps 次推理
    # 3. 收集 Chrome trace 文件
    # 4. 可选按阶段分割（profile_by_stage）
    # 5. 保存 server_args.json + trace 文件
```

Profiling 输出包含：
- **Chrome Trace**（可在 `chrome://tracing` 中可视化）
- **按阶段分割的 trace**（prefill/decode 各自独立）
- **合并 trace**（多 rank 合并）

### 调度器 Profiling

`profiler_manager.py`（`scheduler_components/profiler_manager.py`）专门负责调度器的性能分析，跟踪调度决策的时间分布。

## 配置管理（`configs/`）

### ModelConfig（`model_config.py`）

`ModelConfig` 是配置系统的核心，负责从 HuggingFace config 中提取模型参数，并检测特殊架构：

```python
class ModelConfig:
    def __init__(self, hf_config):
        self.hidden_size = hf_config.hidden_size
        self.num_hidden_layers = hf_config.num_hidden_layers
        self.num_attention_heads = hf_config.num_attention_heads

        # 自动检测架构类型
        self.attention_arch = detect_attention_arch(hf_config)
        # → AttentionArch.MLA / MHA / DSA / HYBRID ...

        self.is_moe = detect_moe(hf_config)
        self.is_multimodal = detect_multimodal(hf_config)
```

关键检测逻辑：
- **MLA 检测**：通过 `q_lora_rank` 或 `kv_lora_rank` 属性
- **DSA 检测**：通过 `topk_method` 或 `select_topk` 属性
- **MoE 检测**：通过 `num_experts`、`moe_intermediate_size` 等
- **混合架构**：通过 `hybrid_override_pattern` 属性

### 其他配置

| 文件 | 说明 |
|------|------|
| `load_config.py` | 权重加载配置（格式、量化、dtype） |
| `device_config.py` | 设备选择（CUDA/CPU） |
| `update_config.py` | 加载后的配置修补 |
| `mamba_utils.py` | Mamba/SSM 状态大小推导 |
| `hybrid_arch.py` | 混合架构配置 |

### 参数分组（`arg_groups/`）

将 `ServerArgs` 中的大量启动参数按功能分组，便于维护和文档化。

## 调试工具（`debug_utils/`）

| 工具 | 说明 |
|------|------|
| `comparator/` | 张量比较器——对齐和比较两次运行的模型输出，含可视化报告 |
| `dumper.py` | 张量转储——在 forward pass 中捕获激活值 |
| `schedule_simulator/` | 调度模拟器——离线模拟调度策略 |
| `source_patcher/` | 源码补丁——运行时修改代码 |
| `cuda_coredump.py` | CUDA 崩溃分析 |
| `text_comparator.py` | 文本输出对比 |

## 插件系统（`plugins/`）

### 插件发现

```python
# __init__.py
def load_plugins():
    # 从 setuptools entry_points 发现插件
    # sglang.srt.plugins → 加载插件模块
    # sglang.srt.platforms → 加载硬件平台
    # 调用 HookRegistry.apply_hooks()
```

### HookRegistry（`hook_registry.py`）

HookRegistry 允许插件在任何 SGLang 函数/方法上注册钩子：

```python
# 支持的钩子类型
BEFORE  — 在目标函数前执行
AFTER   — 在目标函数后执行
AROUND  — 包裹目标函数
REPLACE — 完全替换目标函数

# 示例：在调度器上注册钩子
HookRegistry.register_before(
    "sglang.srt.managers.scheduler.Scheduler.schedule",
    my_custom_hook
)
```

### 多路复用（`multiplex/`）

支持通过单个 GPU 进程处理多个模型的推理请求。

## 状态捕获（`state_capturer/`）

捕获 MoE 推理过程中的路由决策，用于离线分析和专家优化：

```python
class BaseDeviceCache:
    def capture(self, layer_id, topk_indices):
        # 记录每层每个 token 的 top-k 专家选择
        # 存储在 pinned GPU 缓冲区
```

## 学习产出

- 掌握 `sglang.profiler` 的命令行使用和 Chrome Trace 分析
- 了解 `ModelConfig` 的架构自动检测逻辑
- 理解插件系统的 `HookRegistry` 四种钩子类型
- 了解调试工具套件的用途（比较器、模拟器、补丁器）
