# Mooncake 传输引擎与 PD 分离部署

> 参考文件：
> - `python/sglang/srt/disaggregation/mooncake/conn.py`
> - `python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py`
> - `python/sglang/srt/disaggregation/decode.py`
> - `python/sglang/srt/disaggregation/prefill.py`
> - `python/sglang/srt/environ.py`（Mooncake 环境变量定义）
> - `docs_new/docs/advanced_features/pd_disaggregation.mdx`

## 问题背景

当模型大到一台机器装不下时，常用的方案是 TP + PP 或 TP + EP。但这些方案都有一个问题：**每层都跨机通信**，对网络延迟极其敏感。

PD（Prefill/Decode）分离是一种不同的思路——**不切模型，切阶段**：

1. 一批机器专门做 **Prefill**（处理 prompt、计算 KV Cache）
2. 另一批机器专门做 **Decode**（逐 token 生成）
3. Prefill 算完 KV Cache 后，通过 RDMA 高速传输给 Decode 节点
4. Decode 节点拿着 KV Cache 继续生成

Mooncake 就是实现这个 KV Cache 高速传输的引擎。

## Mooncake 到底是什么？

**Mooncake 不是一个独立服务，而是一个 Python/C++ 库**（pip 包 `mooncake-transfer-engine`）。

```
你 pip install mooncake-transfer-engine
        │
        ▼
你的 Python 进程里 import mooncake 后
        │
        ▼
Mooncake TransferEngine 在你进程内直接初始化 RDMA 网卡
        │
        ▼
Prefill 进程 → RDMA Write → Decode 进程
        （GPU 显存 → GPU 显存，零拷贝）
```

没有单独的 mooncake 守护进程。它只是你已有进程里的一个库——开着 RDMA 网卡等待传输。

### 两种模式

| 模式 | 用途 | 需要外部服务吗？ |
|---|---|---|
| **PD 传输** | Prefill→Decode 的 KV Cache 传输 | 不需要（P2P 直连） |
| **HiCache L3 存储** | 分布式 KV Cache 缓存池 | 需要 `mooncake_master` 等 |

我们只关心 PD 传输模式。HiCache 是另一回事。

## 整体架构：这些服务到底怎么耦合的？

这是最令人困惑的部分。让我们厘清每个组件的作用。

```
                        ┌──────────────────────────────┐
                        │        客户端（你的代码）        │
                        │    POST /v1/chat/completions  │
                        └──────────────┬───────────────┘
                                       │
                                       ▼
                        ┌──────────────────────────────┐
                        │    SMG Router（独立 Rust 进程） │
                        │    sglang_router.launch_router │
                        │                               │
                        │  职责：接收请求，决定发给谁       │
                        │  1. 分配 bootstrap_room 编号    │
                        │  2. 注入 bootstrap_host/port    │
                        │  3. 转发给 prefll 节点           │
                        └──────────────┬───────────────┘
                                       │ HTTP 转发请求
                                       │（带 bootstrap 元数据）
                                       ▼
         ┌─────────────────────────────────────────────────────────┐
         │                    Prefill 节点                          │
         │                                                         │
         │  启动时：                                                │
         │    ├── 正常初始化 SGLang 服务器（加载模型、TP 初始化等）      │
         │    ├── 启动 ZMQ Bootstrap Server（端口预先指定）            │
         │    ├── 初始化 Mooncake TransferEngine（开 RDMA 网卡）      │
         │    └── 启动 HTTP 服务（/v1/chat/completions 等）          │
         │                                                         │
         │  请求到达时：                                             │
         │    ├── 正常做 Prefill 前向计算                             │
         │    ├── 创建 MooncakeKVSender                              │
         │    ├── 等待 Decode 端的 Bootstrap 注册（握手）              │
         │    └── 通过 Mooncake RDMA Write 把 KV Cache 传过去        │
         └──────────────┬─────────────────────────────────────────┘
                        │ ① Decode 端先连 Bootstrap Server
                        │    注册自己的 GPU 显存地址
                        │
                        │ ② Prefill 算完 KV Cache 后
                        │    RDMA Write 直写 Decode GPU 显存
                        ▼
         ┌─────────────────────────────────────────────────────────┐
         │                    Decode 节点                           │
         │                                                         │
         │  启动时：                                                │
         │    ├── 同样初始化 SGLang 服务器                             │
         │    ├── 初始化 Mooncake TransferEngine                     │
         │    └── 启动 HTTP 服务                                     │
         │                                                         │
         │  请求到达（被 Router 转发到 Prefill）时：                   │
         │    ├── Decode 节点并**不知道**请求到了                      │
         │    └── 直到 ...                                          │
         │                                                         │
         │  当 Decode 节点的 HTTP 端口被 Router 转发请求时：           │
         │    ├── 创建 MooncakeKVReceiver                            │
         │    ├── 向 Prefill 的 Bootstrap Server 注册（握手）          │
         │    │    ├── 发送自己的 GPU 显存地址                         │
         │    │    ├── 发送 session_id（mooncake 端点标识）            │
         │    │    └── 发送需要填充的 KV page 索引                    │
         │    │                                                     │
         │    ├── 等待 KVPoll 返回 Success                            │
         │    │    （此时 KV Cache 已从 Prefill GPU 写到 Decode GPU）  │
         │    │                                                     │
         │    └── 将请求加入 decode 等待队列 → RunningBatch
         │        开始逐 token 生成                                  │
         └─────────────────────────────────────────────────────────┘
```

### 关键理解：谁和谁通信？

| 通信方向 | 协议 | 数据内容 |
|---|---|---|
| 客户端 → Router | HTTP | 推理请求 |
| Router → Prefill | HTTP | 转发请求 + bootstrap 元数据 |
| Router → Decode | HTTP | 转发请求（带 bootstrap_room） |
| Decode → Prefill Bootstrap Server | ZMQ | GPU 显存地址、session_id、KV page 索引 |
| Prefill GPU → Decode GPU | **RDMA** | KV Cache 数据（零拷贝，不经 CPU） |
| Prefill → Decode（辅信道） | RDMA or TCP | 首采样 token、logprobs、cached_tokens |

**Router 在路由完请求后就退出了数据路径**——它不参与 RDMA 传输，不参与 KV Cache 管理，只负责"指路"。

### 启动流程详解

```
Step 1: 启动 Prefill 节点
─────────────────────────
python -m sglang.launch_server \
  --model deepseek-v3 \
  --tp-size 8 \
  --nnodes 2 \
  --node-rank 0 \
  --disaggregation-mode prefill \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device mlx5_0

服务器启动过程中：
  ├── 加载模型权重到 GPU
  ├── 初始化 torch.distributed（NCCL）
  ├── 初始化 Mooncake TransferEngine
  │     ├── 开 RDMA 网卡 mlx5_0
  │     ├── 获取 RPC 端口（Mooncake 内部用于 P2P 连接）
  │     └── 注册本进程所有 GPU 显存到 Mooncake
  ├── 启动 ZMQ Bootstrap Server（监听端口，等待 Decode 握手）
  └── 启动 HTTP 服务（监听 30000 端口）


Step 2: 启动 Decode 节点
─────────────────────────
python -m sglang.launch_server \
  --model deepseek-v3 \
  --tp-size 8 \
  --nnodes 2 \
  --node-rank 0 \
  --disaggregation-mode decode \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device mlx5_0

服务器启动过程中：
  ├── 加载模型权重到 GPU
  ├── 初始化 torch.distributed（NCCL）
  ├── 初始化 Mooncake TransferEngine
  │     ├── 开 RDMA 网卡 mlx5_0
  │     ├── 获取 RPC 端口
  │     └── 注册本进程所有 GPU 显存到 Mooncake
  └── 启动 HTTP 服务（监听 30001 端口）


Step 3: 启动 Router
────────────────────
python -m sglang_router.launch_router \
  --pd-disaggregation \
  --prefill http://127.0.0.1:30000 \     # Prefill 的 HTTP 地址
  --decode http://127.0.0.1:30001 \       # Decode 的 HTTP 地址
  --host 0.0.0.0 --port 8000

Router 启动后：
  ├── 向 Prefill 的 /route 发 GET 请求
  │    获取 Prefill 的 TP 规模、DP 规模等信息
  ├── 向 Decode 的 /route 发 GET 请求
  │    获取 Decode 的信息
  └── 开始监听 8000 端口，等待客户端请求
```

### 完整请求生命周期（逐步跟踪）

这是一个请求从发起到完成的全过程，每一步标注通信方式：

```
① 客户端发送 POST /v1/chat/completions → Router（HTTP）
   Router 决定路由到 Prefill
   
② Router 转发请求 → Prefill HTTP 端口（HTTP）
   请求体中注入：
   - bootstrap_host = Prefill 地址
   - bootstrap_port = Bootstrap Server 端口
   - bootstrap_room = 唯一整数 ID

③ Router 也转发请求 → Decode HTTP 端口（HTTP）
   请求体中同样包含上述 bootstrap 元数据

④ Decode 收到请求后创建 MooncakeKVReceiver
   通过 bootstrap 元数据连接 Prefill 的 Bootstrap Server（ZMQ）
   注册信息：
   - session_id = "hostname:rpc_port"（Mooncake 端点标识）
   - dst_kv_ptrs = GPU 显存地址数组（要在哪里写数据）
   - dst_tp_rank = 本 rank
   - dst_attn_tp_size = 本节点的 TP 规模
   - dst_kv_item_len = 每个 KV item 的字节数

⑤ Prefill 收集所有 Decode rank 的注册信息
   存储在 decode_kv_args_table 中（按 session_id 索引）

⑥ Decode 发送元数据（ZMQ）
   send_metadata():
   - dst_kv_indices = 需要填充的 KV page 索引
   - dst_aux_index = 辅助数据（sampled token）槽位
   - dst_state_indices = 模型状态索引（mamba/SWA 等）

⑦ Prefill 开始做前向计算
   正常执行 forward()，计算所有层的 KV Cache

⑧ Prefill 创建 TransferKVChunk
   调用 MooncakeKVSender.send()
   将 chunk 推入 FastQueue

⑨ Background transfer_worker 线程取出 chunk
   调用 engine.batch_transfer_sync_write()
     ├── src: Prefill GPU 显存（刚算出的 KV）
     ├── dst: Decode GPU 显存（之前注册的地址）
     └── 传输方式: RDMA Write（零拷贝，不经过 CPU）

⑩ 最后一次 transfer 写入辅助数据
   包括：第一个采样的 token、logprobs、cached_tokens 计数

⑪ Decode 轮询到 KVPoll 状态变为 Success
   调用 _commit_transfer_to_req()
     ├── 从辅助缓冲区读取 sampled token
     ├── 写入 request.output_ids
     └── 清除 receiver 状态

⑫ Decode 将请求加入 WaitingQueue
   等待调度器 pick up → RunningBatch
   开始逐 token 解码

⑬ Decode 完成生成
   返回 HTTP 响应给 Router → 返回给客户端
```

## 为什么需要这么多步骤？

这是最容易被误解的地方。**Mooncake 的传输不是"推送"模型，而是"拉取"模型**：

```
❌ 直觉上认为：
   Prefill "算完了，把数据推给 Decode"
   
✅ 实际是：
   Decode 先告诉 Prefill "我的 GPU 显存地址在这里，你来写"
   Prefill 算完后，直接 RDMA Write 到那个地址
   Decode 轮询到数据就绪，拿起来直接用
```

这种设计的原因是：

1. **RDMA Write 需要目标端先注册内存**——Decode 必须先把 GPU 显存告诉 Mooncake 驱动，获取远程可写的地址
2. **零拷贝**——数据直接从 Prefill GPU → Decode GPU，不走 CPU 内存，不经过任何中间进程
3. **异步**——Decode 注册完就可以去做别的事，Prefill 算完自会写入，写入完成 Decode 自然知道

## 配置参考

### 启动参数

| 参数 | 说明 | 示例值 |
|---|---|---|
| `--disaggregation-mode` | 节点角色 | `prefill` 或 `decode` |
| `--disaggregation-transfer-backend` | 传输后端 | `mooncake`（首选）、`nixl`、`mooncake_tcp`（无 RDMA 时） |
| `--disaggregation-ib-device` | RDMA 网卡名 | `mlx5_0` 或 `mlx5_0,mlx5_1`（多网卡） |
| `--nnodes` | 总节点数 | `2` |
| `--node-rank` | 当前节点编号 | `0`、`1` |
| `--tp-size` | 单机内 TP 规模 | `8` |
| `--dp-size` | DP 副本数 | `4` |
| `--enable-dp-attention` | 跨节点 DP attention | 与 DP > 1 配合 |

### 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `MOONCAKE_PROTOCOL` | `rdma` | 传输协议：`rdma`、`tcp`、`efa` |
| `MC_FORCE_TCP` | 不设置 | 设 `1` 强制走 TCP（无 RDMA 时调试用） |
| `SGLANG_DISAGGREGATION_THREAD_POOL_SIZE` | 自动 | 传输工作线程数 |
| `SGLANG_DISAGGREGATION_QUEUE_SIZE` | `4` | 分片传输队列数 |
| `SGLANG_DISAGG_STAGING_BUFFER` | 不设置 | 启用异构 TP staging buffer（Prefill 和 Decode 的 tp-size 不同时需启用） |
| `MOONCAKE_LOCAL_HOSTNAME` | `localhost` | 本机主机名，Mooncake 内部绑定用 |
| `MOONCAKE_TE_META_DATA_SERVER` | `P2PHANDSHAKE` | 元数据服务器模式。PD 分离用 P2P |

### 异构 TP

Prefill 和 Decode 可以使用不同的 `tp-size`。例如 Prefill 用 `--tp-size 16` 加速 prompt 处理，Decode 用 `--tp-size 8` 节省显存。

```
Prefill TP=16                    Decode TP=8
   ┌───┬───┬───┬───┐             ┌───┬───┐
   │ 0 │ 1 │ 2 │ 3 │             │ 0 │ 1 │
   ├───┼───┼───┼───┤   staging   ├───┼───┤
   │ 4 │ 5 │ 6 │ 7 │  ────────→  │ 2 │ 3 │
   ├───┼───┼───┼───┤   buffer    ├───┼───┤
   │ 8 │ 9 │10 │11 │             │ 4 │ 5 │
   ├───┼───┼───┼───┤             ├───┼───┤
   │12 │13 │14 │15 │             │ 6 │ 7 │
   └───┴───┴───┴───┘             └───┴───┘
```

需要设置 `SGLANG_DISAGG_STAGING_BUFFER=1`。staging buffer 负责在不同 TP 布局之间重新排列数据。

## 无 RDMA 时调试

如果测试环境没有 RDMA 网卡，可以用 `mooncake_tcp` 后端或 `fake` 后端：

```bash
# TCP 模式（走网络而不是 RDMA，速度慢但能跑通）
python -m sglang.launch_server \
  --disaggregation-transfer-backend mooncake_tcp \
  ...

# Fake 模式（单机调试，不走网络，Prefill 和 Decode 在同一进程内模拟）
python -m sglang.launch_server \
  --disaggregation-transfer-backend fake \
  ...
```

## 常见误解

| 误解 | 真相 |
|---|---|
| Mooncake 是一个独立服务 | ❌ 是一个嵌入式库，在你的 SGLang 进程内运行 |
| Router 参与了数据传输 | ❌ Router 只负责"指路"，路由完就退出数据路径 |
| Prefill 把数据推给 Decode | ❌ Decode 先注册显存地址，Prefill "写入"到该地址 |
| Mooncake 需要额外部署 | ✅ 只需 `pip install mooncake-transfer-engine` |
| PD 分离提高单请求速度 | ❌ 它提高的是**整体吞吐**，不是单请求延迟（因为多了 RDMA 传输这一步） |
| 没有 RDMA 就不能用 | ❌ 可以用 `mooncake_tcp` 或 `fake` 后端调试 |
