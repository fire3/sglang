# Mooncake 传输引擎（SRT 集成点）

> 参考文件：
> - `python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py`
> - `python/sglang/srt/disaggregation/mooncake/conn.py`
> - `python/sglang/srt/environ.py`（Mooncake 环境变量定义）

## 在 SRT 管道中的角色

Mooncake 是 SGLang 的跨节点 RDMA 传输引擎，在 SRT 中有两个集成点：

### 1. TP Worker 初始化中的 Mooncake

`TpModelWorker` 初始化时，如果检测到跨机 EP（`ep_size > tp_size`）或 PD 分离模式，会按需初始化 Mooncake：

```python
# tp_worker.py / model_runner.py
maybe_init_shared_mooncake_transfer_engine(server_args)
```

这一步在 `torch.distributed` 初始化完成后执行，与 NCCL 并行存在——NCCL 管激活值 all-reduce，Mooncake 管跨机 KV Cache 传输。

### 2. PD 分离中的 Mooncake

在 PD 分离部署中，Mooncake 负责将 Prefill 节点计算好的 KV Cache 通过 RDMA Write 零拷贝传输到 Decode 节点 GPU 显存。请参考阶段四的完整文档：

> 完整的 PD 分离架构、Prefill/Decode Server 队列管理、请求生命周期
> → 详见阶段四 [05 PD 分离架构](../04-distributed-advanced/05-pd-disaggregation.md)

> KV 缓存传输抽象层、四种传输后端对比、Staging Buffer 机制
> → 详见阶段四 [06 KV 缓存传输](../04-distributed-advanced/06-kv-cache-transfer.md)

## 常见误解

| 误解 | 真相 |
|---|---|
| Mooncake 是一个独立服务 | ❌ 是一个嵌入式库，在你的 SGLang 进程内运行 |
| Router 参与了数据传输 | ❌ Router 只负责"指路"，路由完就退出数据路径 |
| Prefill 把数据推给 Decode | ❌ Decode 先注册显存地址，Prefill "写入"到该地址 |
| Mooncake 需要额外部署 | ✅ 只需 `pip install mooncake-transfer-engine` |
| PD 分离提高单请求速度 | ❌ 它提高的是**整体吞吐**，不是单请求延迟（因为多了 RDMA 传输这一步） |
| 没有 RDMA 就不能用 | ❌ 可以用 `mooncake_tcp` 或 `fake` 后端调试 |
