# 12 周深入学习路线

节奏建议：每周 4 到 6 小时。每周包含三个动作：读资料、画图复述、回答自测问题。不要只收藏链接，真正的理解来自“能画出来、能讲清楚、能发现哪里还含糊”。

## 第 1 周：Transformer 推理最小闭环

目标：

- 解释 decoder-only LLM 如何从 prompt 生成下一个 token。
- 区分 token、embedding、hidden state、logits。

核心概念：

- causal language modeling
- Q/K/V attention
- logits 与 sampling
- prompt tokens 与 completion tokens

阅读任务：

- 复习任意 Transformer decoder 图解资料。
- 阅读 nano-vLLM README，了解项目目标和使用方式。

自测问题：

- 为什么生成任务需要循环调用模型？
- logits 为什么还不能直接等同于最终 token？
- temperature 越大，采样结果通常会怎样变化？

## 第 2 周：prefill、decode 与 KV cache

目标：

- 能解释 prefill 和 decode 的不同计算形态。
- 能说明 KV cache 的收益和代价。

核心概念：

- prefill
- decode
- KV cache
- context length
- max model length

阅读任务：

- 阅读 vLLM 与 nano-vLLM 中关于 KV cache、prefill、decode 的相关说明。
- 对照模型 forward，画出 prompt token 如何写入 K/V。

自测问题：

- 为什么 prefill 往往计算密集，而 decode 更容易出现小 batch 和调度开销？
- KV cache 中的 K/V 通常按哪些维度组织？
- 如果没有 KV cache，decode 每一步会多做哪些重复工作？

## 第 3 周：vLLM 系统架构

目标：

- 建立 vLLM 的 entrypoint、engine、worker、model runner 分层认知。
- 理解 offline inference 与 API server 的入口差异。

核心概念：

- `LLM`
- OpenAI-compatible API server
- engine
- worker
- model runner

阅读任务：

- 阅读 [vLLM Architecture Overview](https://docs.vllm.ai/en/v0.18.1/design/arch_overview/)。
- 画出一次请求从入口到 worker 的路径。

自测问题：

- 为什么 serving 系统需要 engine 层，而不是直接调用 model？
- worker 为什么通常绑定一个加速设备？
- model runner 和 model 本身的职责有什么区别？

## 第 4 周：调度与 continuous batching

目标：

- 理解请求为什么要被调度。
- 能解释 waiting、running、finished 状态转换。

核心概念：

- continuous batching
- preemption
- max number of sequences
- max batched tokens
- request lifecycle

阅读任务：

- 阅读 nano-vLLM `Scheduler` 的主流程。
- 思考 prefill 和 decode 为什么通常分开调度。

自测问题：

- 为什么 prefill 阶段要限制 batched tokens？
- 为什么 decode 阶段需要在 running 队列中循环选请求？
- 当 KV cache 空间不足时，调度器有哪些选择？

## 第 5 周：nano-vLLM 源码主链路

目标：

- 看懂 nano-vLLM 从 `LLM.generate` 到模型执行的主链路。
- 能说出 `Sequence`、`Scheduler`、`ModelRunner` 的职责。

核心概念：

- sequence object
- request state
- model input preparation
- sampler

阅读任务：

- 阅读 [nano-vLLM 源码导读](03-nano-vllm-source-map.md) 的前半部分。
- 对照源码画出“一个请求生成一个 token”的数据流。

自测问题：

- `Sequence` 为什么要保存 `num_cached_tokens` 和 `num_scheduled_tokens`？
- `ModelRunner` 为什么要准备 `input_ids`、`positions`、`slot_mapping`？
- sampler 位于模型前向之前还是之后？为什么？

## 第 6 周：BlockManager、prefix cache 与 CUDA graph

目标：

- 理解 KV cache block 的分配、释放、复用。
- 解释 prefix cache 的命中条件和收益范围。
- 理解 CUDA graph 为什么有助于降低 decode 开销。

核心概念：

- block table
- ref count
- prefix hash
- prefix cache
- CUDA graph capture / replay

阅读任务：

- 阅读 nano-vLLM `BlockManager`、`ModelRunner.capture_cudagraph`、`Attention`。
- 阅读 [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/v0.18.2/features/automatic_prefix_caching/)。

自测问题：

- prefix cache 为什么通常只缓存完整 block？
- ref count 对共享 KV block 有什么意义？
- CUDA graph 对 shape 动态变化有什么限制？

## 第 7 周：CUDA 编程模型

目标：

- 建立 CUDA kernel 的执行模型。
- 能解释 thread、warp、block、grid 的层级关系。

核心概念：

- kernel launch
- grid / block / thread
- warp
- SIMT
- occupancy

阅读任务：

- 阅读 CUDA C++ Programming Guide 中 Programming Model、Hardware Implementation、Performance Guidelines 相关章节。
- 找一个 vector add 示例，手动画出线程到元素的映射。

自测问题：

- block 内线程为什么能共享 shared memory？
- warp divergence 为什么会降低效率？
- occupancy 和 latency hiding 有什么关系？

## 第 8 周：CUDA 内存层级与访存优化

目标：

- 理解 global/shared/register/local memory 的差异。
- 能解释 memory coalescing 与 bank conflict。

核心概念：

- global memory transaction
- coalesced access
- shared memory
- bank conflict
- register pressure

阅读任务：

- 阅读 CUDA C++ Best Practices Guide 中 memory optimization 相关章节。
- 对照一个 tiled matrix multiplication 示例，理解数据复用。

自测问题：

- 为什么同样是读 global memory，连续地址访问更容易高效？
- shared memory 解决的是容量问题、带宽问题还是复用问题？
- register 使用太多可能造成什么后果？

## 第 9 周：reduction 与 softmax 算子

目标：

- 理解并行归约的常见写法。
- 理解 softmax 为什么适合 fusion。

核心概念：

- block reduction
- warp shuffle
- numerical stability
- row-wise softmax
- kernel fusion

阅读任务：

- 阅读 CUDA samples 中 reduction 相关示例说明。
- 阅读 [Triton Fused Softmax Tutorial](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)。

自测问题：

- softmax 为什么通常先减去行最大值？
- naive softmax 为什么会产生多次 HBM 读写？
- reduction 中什么时候需要 block 内同步？

## 第 10 周：GEMM、attention 与 PagedAttention

目标：

- 理解 GEMM 为什么是深度学习核心算子。
- 理解 attention 的 QK、softmax、PV 如何关联。
- 理解 PagedAttention 对 KV cache 访存方式的影响。

核心概念：

- tiled GEMM
- Tensor Core
- online softmax
- FlashAttention
- PagedAttention
- block table

阅读任务：

- 阅读 [FlashAttention](https://arxiv.org/abs/2205.14135) 摘要与算法动机。
- 阅读 [vLLM Paged Attention](https://docs.vllm.ai/en/v0.18.2/design/paged_attention/)。

自测问题：

- FlashAttention 的核心优化目标是什么？
- PagedAttention 为什么会引入 block table？
- paged KV cache 给 attention kernel 带来什么额外索引成本？

## 第 11 周：性能分析与 Nsight Compute

目标：

- 建立“先测量、再优化”的习惯。
- 能读懂基本 profiler 指标。

核心概念：

- latency / throughput
- occupancy
- memory workload
- roofline
- warp stall
- achieved occupancy

阅读任务：

- 阅读 [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) 中 Introduction、sections、occupancy、memory workload 相关内容。
- 选择一个算子，写出你预计的瓶颈和验证指标。

自测问题：

- 为什么只看 kernel 时间不够？
- memory-bound 和 compute-bound 的优化方向有什么不同？
- achieved occupancy 低一定要提高吗？

## 第 12 周：综合复盘与试卷

目标：

- 把系统链路和算子链路合并起来。
- 完成综合试卷并自评。

核心概念：

- end-to-end token generation
- system bottleneck
- kernel bottleneck
- source code reasoning
- design tradeoff

阅读任务：

- 复读 [知识地图](00-overview.md) 和 [nano-vLLM 源码导读](03-nano-vllm-source-map.md)。
- 闭卷完成 [综合试卷](../exam/final-exam.md)。

自测问题：

- 一个新请求与已有请求共享长前缀时，系统应该怎样复用计算？
- 如果 decode 阶段 GPU 利用率低，可能是系统问题还是算子问题？
- 如果要从 nano-vLLM 过渡到手写 attention kernel，最小可行路径是什么？
