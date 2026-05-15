# 综合试卷答案与评分要点

本答案用于自查。表述不必完全一致，但需要覆盖关键因果关系。

## 一、选择题

1. B
2. B
3. B
4. C
5. B
6. B
7. B
8. B
9. B
10. B

## 二、简答题

1. prefill 与 decode
   - prefill 处理完整 prompt，一次写入多 token 的 K/V，通常计算量大、并行度高。
   - decode 每步为每个请求生成一个新 token，并追加 K/V，单步 token 少但请求多。
   - prefill 影响 TTFT，decode 影响持续生成速度和 TPOT。
   - 系统需要同时平衡 batched tokens、请求数、显存和调度开销。

2. KV cache 的收益和代价
   - 收益：decode 时复用历史 token 的 K/V，避免每步重算完整上下文。
   - 代价：占用大量显存，且随层数、head 数、head dim、上下文长度、batch size 增长。
   - serving 中请求长度不一、动态进入退出，容易产生碎片和调度压力。
   - 因此 KV cache 管理直接影响吞吐、并发数和可服务上下文长度。

3. prefix cache
   - prefix cache 复用共享前缀已经计算出的 KV cache，因此主要减少共享 prompt 的 prefill 计算。
   - decode 生成的是新 token，通常仍需要逐步执行，不能直接由 prefix cache 消除。
   - 当请求没有共享前缀、共享前缀很短、答案生成很长导致 decode 占主导时，收益不明显。
   - 它适合长文档问答、多轮对话固定历史、系统 prompt 很长且重复的场景。

4. CUDA 内存层级
   - global memory 容量大但延迟高，优化重点是减少读写和提升 coalescing。
   - shared memory 位于片上，容量较小但快，适合 block 内线程共享和 tile 复用。
   - register 是每个线程私有的最快存储，用于保存局部变量和累加值。
   - 算子优化通常是在 HBM 读写、shared memory 复用、register 压力、occupancy 之间权衡。

## 三、源码阅读题

1. `LLMEngine.step`
   - 先调用 `Scheduler.schedule` 得到本轮请求列表和是否 prefill。
   - 统计本轮 token 数，用于吞吐显示。
   - 调用 `ModelRunner.run` 执行模型并采样得到 token ids。
   - 调用 `Scheduler.postprocess` 更新 block hash、请求 token、状态和释放资源。
   - 返回已经完成请求的输出。

2. waiting 与 running
   - waiting 保存未完成 prefill 或被抢占的请求，主要受 `max_num_batched_tokens` 和 KV cache 分配约束。
   - running 保存已经进入 decode 的请求，通常每轮每请求追加一个 token。
   - prefill 的工作量由 prompt token 数决定，decode 的工作量更多由活跃请求数决定。
   - 分开处理有助于调度器在吞吐、显存和公平性之间做取舍。

3. `BlockManager` 与 prefix cache
   - hash 用于为完整 token block 建立可查找的 prefix 标识。
   - token 校验用于避免 hash 冲突或错误复用。
   - ref count 允许多个请求共享同一个 cached block，并在引用归零后释放。
   - block table 记录每个请求逻辑 block 对应的物理 KV cache block。
   - 分配时先找可复用 prefix block，再为剩余 block 分配新空间。

4. `prepare_prefill` 与 `prepare_decode`
   - prefill 会处理一段 prompt token，准备 `cu_seqlens_q`、`cu_seqlens_k`、最大序列长度等变长 attention 元数据。
   - prefill 还会生成 `slot_mapping`，说明新 K/V 写入位置；prefix cache 命中时会带上 `block_tables`。
   - decode 每个请求通常只输入 last token，需要 `context_lens` 表示历史上下文长度。
   - decode 总是依赖 `block_tables` 读取历史 KV cache，并用 `slot_mapping` 写入新 token 的 K/V。

## 四、算子分析题

1. softmax
   - naive softmax 往往分多步执行 max、减法、exp、sum、除法，每一步都可能读写 HBM。
   - fused softmax 尽量把一行数据读入片上存储，在同一个 kernel 中完成 max、sum 和归一化。
   - 优化重点是减少 HBM 往返、保持数值稳定、处理不规则列数。

2. reduction
   - reduction 需要把多个线程的局部结果合成一个结果。
   - shared memory 适合 block 内线程交换中间结果，但需要同步。
   - warp shuffle 可以在 warp 内直接交换寄存器数据，减少 shared memory 访问和同步开销。
   - 两者常组合使用：warp 内归约，再跨 warp 汇总。

3. tiled GEMM
   - GEMM 中 A/B 元素会被多个输出元素复用。
   - tiling 把 A/B 的小块加载到 shared memory，让同一 block 内线程多次使用。
   - 这样可以减少 global memory 访问，提高算术强度。
   - tile 大小需要平衡 shared memory、register、occupancy 和硬件矩阵指令。

4. FlashAttention
   - 核心动机是 IO-aware：减少 HBM 与片上存储之间的读写，而不是只减少 FLOPs。
   - 普通 attention 可能显式保存完整 attention score 矩阵。
   - FlashAttention 分块计算 QK、在线维护 softmax 统计量，并直接累加到输出，避免大中间矩阵落 HBM。
   - 它保持精确 attention 语义，同时显著降低长序列下的内存流量。

5. PagedAttention
   - block table 让 kernel 读取 K/V 时需要额外索引，逻辑连续的上下文可能对应不连续的物理 block。
   - 这会增加地址计算复杂性，也可能影响访存连续性。
   - serving 系统愿意使用它，是因为 block 级 KV cache 管理能减少碎片、提高并发、支持动态请求和共享 prefix。
   - 系统层的显存效率收益通常值得 kernel 层承担额外复杂性。

## 五、系统设计题

优秀答案应包含以下要点：

- 先观察 nano-vLLM 的 `Scheduler`、`BlockManager`、`ModelRunner.prepare_prefill`、`prepare_decode`、`Attention`，重点记录 `slot_mapping`、`block_tables`、`context_lens`、`cu_seqlens` 的来源和语义。
- 基础算子顺序建议为 vector add、reduction、softmax、tiled GEMM，再进入 attention。每一步都要有 reference output。
- 正确性验证应包含小 shape、随机 shape、边界 shape、不同 context length、不同 block table，以及与 PyTorch 或现有 attention 后端对比。
- 性能验证应使用 Nsight Compute 或同类 profiler，关注 kernel 时间、memory throughput、SM utilization、occupancy、warp stall、HBM 读写量。
- 风险控制应先旁路实现原型，不替换主链路；先支持固定 head size / dtype / batch 形状；保留 fallback；只在输出一致后再逐步接入 decode 或 paged KV cache。
- 能说明最终目标是让自定义 kernel 正确消费 nano-vLLM 已经准备好的元数据，而不是重写整个推理系统。
