# CUDA 算子学习路线

这条路线的目标不是一开始就写出生产级 attention kernel，而是建立从简单算子到 LLM attention kernel 的优化直觉。

## 核心观察方式

分析任何 CUDA 算子时，先问五个问题：

1. 每个输出元素由谁计算？
2. 每个线程读写哪些地址？
3. 数据是否被重复读取，能否在 shared memory 或 register 中复用？
4. 是否需要同步或归约？
5. 主要瓶颈更像 memory-bound 还是 compute-bound？

## 阶段 1：vector add

学习目标：

- 理解 kernel launch。
- 理解 `gridDim`、`blockDim`、`blockIdx`、`threadIdx`。
- 理解一维线程映射到一维数组。

重点问题：

- 如何处理数组长度不是 block size 整数倍？
- 每个线程读几个元素、写几个元素？
- global memory 访问是否连续？

掌握标准：

- 能画出 thread id 到数组 index 的映射。
- 能解释为什么连续线程访问连续地址更容易 coalescing。

## 阶段 2：reduction

学习目标：

- 理解并行归约。
- 理解 shared memory 与 block 内同步。
- 理解 warp-level primitive 的用途。

重点问题：

- 为什么不能让所有线程直接写同一个输出地址？
- block 内归约为什么需要同步？
- warp shuffle 相比 shared memory 归约有什么优势？

掌握标准：

- 能解释 tree reduction 的基本过程。
- 能指出 naive reduction 可能存在的分支、同步和访存问题。

## 阶段 3：layer norm / RMS norm

学习目标：

- 连接 reduction 与深度学习常用算子。
- 理解一行 hidden state 内的均值、方差或 RMS 统计。
- 理解 elementwise 与 reduction 混合型算子。

重点问题：

- 一行由一个 block 处理还是多个 block 处理？
- 统计量放在 register、shared memory 还是 global memory？
- hidden size 变化会如何影响线程组织？

掌握标准：

- 能说明 norm 算子为什么通常是 memory-bound。
- 能解释为什么 fusion 可以减少 HBM 读写。

## 阶段 4：softmax

学习目标：

- 理解数值稳定 softmax。
- 理解 max reduction、sum reduction、normalize 三步。
- 理解 fused softmax 的带宽收益。

重点问题：

- 为什么先减去最大值？
- naive softmax 为什么会多次读写全矩阵？
- 一行太长时，一个 block 是否还能装下？

掌握标准：

- 能写出 softmax 的稳定计算公式。
- 能解释 fused softmax 为什么减少 HBM 流量。
- 能把 Triton fused softmax 教程中的行级处理方式翻译成 CUDA 思路。

## 阶段 5：tiled GEMM

学习目标：

- 理解矩阵乘法的数据复用。
- 理解 shared memory tiling。
- 理解 register blocking 和 Tensor Core 的动机。

重点问题：

- 为什么直接从 global memory 读 A/B 会浪费带宽？
- tile 大小如何影响 shared memory、register 和 occupancy？
- Tensor Core 为什么需要特定数据布局和精度？

掌握标准：

- 能画出 C tile、A tile、B tile 的关系。
- 能解释 tiled GEMM 的主要收益来自数据复用。
- 能说出 CUTLASS 这类库为什么要抽象 layout、tile 和 math atom。

## 阶段 6：标准 attention

学习目标：

- 把 QK、softmax、PV 串起来。
- 理解 attention 的中间矩阵可能非常大。
- 理解 FlashAttention 的 IO-aware 动机。

重点问题：

- 标准 attention 为什么会产生 O(seq_len^2) 的 attention score？
- 如果把 score 全部写回 HBM，会有什么成本？
- online softmax 如何帮助分块计算保持精确 softmax 语义？

掌握标准：

- 能解释 FlashAttention 的核心目标是减少 HBM 与片上存储之间的数据搬运。
- 能说明 attention 优化不只是“矩阵乘法更快”，还包括中间结果不落 HBM。

## 阶段 7：paged attention

学习目标：

- 理解 KV cache 不再要求物理连续。
- 理解 block table 如何把逻辑上下文映射到物理 cache block。
- 理解 paged layout 给 kernel 索引和访存带来的复杂性。

重点问题：

- 为什么 serving 系统希望按 block 管理 KV cache？
- block table 在 attention kernel 中解决什么问题？
- 逻辑连续但物理不连续的 K/V 会如何影响访存？

掌握标准：

- 能说明 PagedAttention 借鉴了操作系统分页思想。
- 能解释一个 thread block 处理哪个 sequence、head、partition。
- 能把 vLLM Paged Attention 文档中的 sequence、context、block、warp、grid 概念对应到 CUDA 执行模型。

## 性能分析路线

优化前先建立假设：

- 如果 HBM 读写量大，优先看 Memory Workload、L2、DRAM throughput。
- 如果算术强度高，优先看 SM utilization、Tensor Core utilization、instruction mix。
- 如果很多 warp 等待，查看 warp stall reason，但不要脱离整体利用率解释。
- 如果 launch 很多、每个 kernel 很小，考虑系统层 overhead、CUDA graph 或 fusion。

常见误区：

- 只看 occupancy，不看实际瓶颈。
- 只减少 kernel 时间，不看端到端请求 latency。
- 只优化单请求，不看 batching 后的吞吐。
- 没有 reference output 就谈性能优化。

## 与 nano-vLLM 的连接

nano-vLLM 中你能看到系统如何准备 attention 所需元数据：

- `slot_mapping`：当前 token 的 K/V 写入哪个物理 slot。
- `block_tables`：读取历史 K/V 时如何找到物理 block。
- `context_lens`：每个请求已有上下文长度。
- `cu_seqlens_q` / `cu_seqlens_k`：变长 attention 的序列边界。

CUDA 算子的学习目标，就是最终能回答：

> 当这些元数据进入 attention kernel 后，线程如何分工读取 Q/K/V、计算 QK、执行 softmax、累加 V，并把输出写回？

这就是从推理系统走向 CUDA 算子的真正连接点。
