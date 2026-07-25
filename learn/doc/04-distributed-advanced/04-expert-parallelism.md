# 专家并行（Expert Parallelism）

> 核心文件：`python/sglang/srt/elastic_ep/`、`python/sglang/srt/eplb/`

## 概述

专家并行（EP）是专门为 MoE（Mixture-of-Experts）模型设计的并行策略。在 MoE 模型中，每个 token 只激活少量专家（如 top-2），EP 将不同专家分布到不同 GPU 上，每卡只计算部分专家的前向传播。

与 TP 不同，EP 不需要 all-reduce——它使用 **all-to-all** 通信将 token 分发到对应专家所在的设备。

## 原理

```
输入 token 序列
    │
    ▼
Router（每 GPU 上都有的门控网络）
    │  计算每个 token 的 top-2 专家分配
    ▼
Token → Expert 映射
    │
    │  all-to-all 通信：按专家分配重排 token
    ▼
GPU 0（专家 A, B）  GPU 1（专家 C, D）  GPU 2（专家 E, F）
    │                    │                    │
计算专家 FFN          计算专家 FFN          计算专家 FFN
    │                    │                    │
    └────────────────────┼────────────────────┘
                         │  all-to-all 通信：token 回到原设备
                         ▼
                输出合并后的 token 序列
```

## 弹性专家并行（Elastic EP）

`elastic_ep.py` 实现了**动态** EP：专家可以运行时加入或退出，无需重启服务：

```python
class ElasticEPState:
    active_ranks: List[int]     # 当前活跃的 EP rank
    effective_ep_size: int      # 有效 EP 大小
    pending_ep_size: int        # 待加入的 EP 大小
    scale_phase: str            # 扩缩容阶段

class ElasticEPStateManager:
    def on_scale_event(self):
        # 1. 更新活跃 rank 列表
        # 2. 重新配置 GroupCoordinator
        # 3. 触发专家备份恢复
```

弹性 EP 的核心价值：在训练/推理过程中，某个 GPU 故障或新节点加入时，可以在不中断服务的情况下调整专家分布。

## 专家负载均衡（EPLB）

`eplb/` 解决专家间的负载不均衡问题：

| 组件 | 职责 |
|------|------|
| `ExpertLocationMetadata` | 物理专家 ↔ 逻辑专家的映射表 |
| `ExpertLocationUpdater` | 周期性重新计算专家放置 |
| `ExpertDistributionRecorder` | 记录每轮前向的专家路由统计 |
| `LPLBSolver` | 求解线性规划问题，实现负载均衡 |
| `EPLBManager` | 协调整体的负载均衡工作流 |

EPLB 算法有多种实现：

```python
class EplbAlgorithm(Enum):
    DeepSeekEPLB = auto()          # DeepSeek 标准方案
    DeepSeekVecEPLB = auto()       # 向量化版本
    ElasticityAwareEPLB = auto()   # 弹性感知版本
```

## Expert Backup

`expert_backup_client.py` / `expert_backup_manager.py` 处理专家的权重备份和恢复：

```python
class ExpertBackupManager:
    def backup_expert(self, expert_id):
        # 将专家权重保存到备份节点
        self.transfer_server.send(expert_id, weights)

    def restore_expert(self, expert_id):
        # 从备份节点恢复专家权重
        weights = self.backup_client.recv(expert_id)
        return weights
```

## MoE 路由与分发

EP 的 token 分发通过 `moe/token_dispatcher/` 中的多种策略实现：

| 分发策略 | 说明 |
|---------|------|
| `standard` | 标准 top-k 分发 |
| `flashinfer` | FlashInfer 加速分发 |
| `deepep` | DeepEP 分发 |
| `moriep` | MoRI 分发 |
| `mooncake` | Mooncake 传输分发 |
| `nixl` | NIXL 分发 |
| `ascend_tp` | Ascend NPU TP 分发 |

## EP 各阶段的通信开销分析

EP 使用 **all-to-all** 通信模式，这是它与 TP/PP 最本质的区别。all-to-all 的通信模式在 MoE 层中发生两次：第一次将 token 分发到对应专家所在设备，第二次将专家输出归还到原始设备。

### 通信量计算

```
每次 all-to-all 通信量（一次 MoE 层）
  = 每个设备发送到其他设备的 token 数 × hidden_size × 2 × (ep_size - 1)
  
对于均衡分布：
  = n_tokens / ep_size × hidden_size × 2 × (ep_size - 1)

示例：ep_size=8, n_tokens=4096, hidden_size=4096
  → 每次 all-to-all 约 28 MB（发送）+ 28 MB（接收）
  → 每个 MoE 层两次 = 56 MB
```

### All-to-all vs All-reduce 通信量对比

| 通信模式 | 通信量 | 可扩展性 |
|---------|-------|---------|
| **All-reduce** (TP) | O(N) —— 每个节点发送/接收与自身数据量相当 | 随节点数线性扩展 |
| **All-to-all** (EP) | O(N × (ep_size-1)/ep_size) —— 每个节点需与所有其他节点交换数据 | 随节点数 **超线性增长** |

### 开销的主要来源

| 开销类型 | 原因 | 典型影响 |
|---------|------|---------|
| **All-to-all 通信量** | 每个设备需与每个其他设备交换数据，N² 通信模式 | ep_size 翻倍 → 通信量几乎翻倍 |
| **专家负载不均** | 热门专家（如 common tokens）收到远超均值的 token | 慢专家拖慢整个 MoE 层 |
| **Incast 拥塞** | 多节点同时向同一节点发送数据，导致网络拥塞 | 尾部延迟恶化 |
| **token 重排开销** | all-to-all 后本地 token 顺序与原始不同，需要重排 | 额外 CPU/GPU 处理 |
| **Prefill/Decode 差异** | Decode 阶段 batch 更大，token 数更多，通信量更大 | Decode 通信压力显著高于 Prefill |

### Prefill 与 Decode 阶段的对比

| 维度 | Prefill | Decode |
|------|---------|--------|
| Token 数 | 大（序列中所有 token 同时参与） | 大（批次中所有请求各产生 1 个 token） |
| 专家分布特征 | 按 prompt 内容分布，差异大 | 多请求混合后分布趋于均匀 |
| All-to-all 通信量 | O(seq_len × ep_size) | O(batch_size × ep_size) |
| 主要瓶颈 | 计算+通信（计算可部分掩盖通信） | **通信带宽**（计算量极小） |
| 负载均衡难度 | 高（单批次内容相似，热点集中） | 低（多请求混合后更均匀） |

### SGLang 对 EP 通信开销的优化

| 优化手段 | 原理 |
|---------|------|
| **DeepEP 分发** | 使用 DeepEP 的高性能 all-to-all 实现，优化 RDMA 传输路径 |
| **EPLB 负载均衡** | 通过线性规划求解最优专家分布，减少跨节点 all-to-all 量 |
| **弹性 EP** | 动态调整 EP 规模，在负载低时减少通信节点数 |
| **MoRI / Mooncake 分发** | 利用 RDMA 加速 all-to-all 传输，降低延迟 |
| **Token 合并** | 将多个小 token 批次合并为一次 all-to-all，减少通信次数 |
| **拓扑感知放置** | 将频繁通信的 expert 对放置在拓扑相近的设备上 |

## 学习产出

- 理解 EP 与 TP 的本质区别：all-to-all vs all-reduce
- 理解弹性 EP 如何实现运行时动态扩缩容
- 了解 EPLB 解决负载均衡的机制
- 了解多种 token 分发策略的适用场景
