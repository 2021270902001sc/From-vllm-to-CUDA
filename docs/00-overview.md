# 知识地图：从 vLLM 到 nano-vLLM，再到 CUDA 算子

这条路线的核心问题是：一个 token 是怎样被高吞吐地生成出来的？

回答这个问题需要跨过三层：

1. LLM 推理语义：prefill、decode、KV cache、sampling、batching。
2. 推理系统设计：请求调度、显存块管理、prefix cache、CUDA graph、worker 与 model runner。
3. GPU 算子实现：线程组织、访存层级、softmax、GEMM、attention kernel、profiling。

## 第一层：LLM 推理语义

LLM 推理不是“一次前向就结束”。一个请求通常经历两个阶段：

- `prefill`：处理完整 prompt，生成每层 attention 的 KV cache。这个阶段 token 数多，计算更像批量矩阵运算。
- `decode`：每次只生成一个新 token，并把新 token 的 K/V 追加到 KV cache。这个阶段单步 token 少，但请求数可能很多。

理解这两个阶段，是理解 vLLM、nano-vLLM 和 CUDA attention kernel 的入口。

关键概念：

- KV cache：保存历史 token 的 key/value，避免每次 decode 都重新计算完整上下文。
- batching：把多个请求合并执行，提高 GPU 利用率。
- continuous batching：请求可以动态进入和退出批次，而不是等一批请求全部完成。
- sampling：从 logits 得到下一个 token，可以是 greedy、temperature sampling、top-k、top-p 等。

## 第二层：推理系统设计

完整 vLLM 是生产级系统，代码量大、抽象层多。nano-vLLM 的价值在于：它保留了核心推理链路，但以更小的代码量展示主要机制。

可以把推理系统想成下面的流水线：

```text
prompt
  -> tokenizer
  -> Sequence
  -> Scheduler
  -> BlockManager
  -> ModelRunner
  -> Attention / KV cache
  -> Sampler
  -> output token
```

每个模块解决的问题不同：

- `Sequence`：描述一个请求的 token、状态和采样参数。
- `Scheduler`：决定本轮执行哪些请求，是 prefill 还是 decode。
- `BlockManager`：管理 KV cache block，处理分配、释放、复用和 prefix cache。
- `ModelRunner`：准备输入张量，执行模型前向，管理 CUDA graph 和多卡进程。
- `Attention`：把新 K/V 写入 cache，并在 prefill/decode 中调用合适的 attention 路径。
- `Sampler`：把 logits 变成 token。

## 第三层：CUDA 算子实现

系统层让 GPU 有活可干，算子层决定 GPU 干得快不快。

CUDA 算子学习可以按下面的阶梯推进：

```text
vector add
  -> reduction
  -> layer norm / RMS norm
  -> softmax
  -> tiled GEMM
  -> attention
  -> paged attention
```

每往后一步，都会增加一种新的复杂性：

- vector add：理解 grid、block、thread 和全局内存访问。
- reduction：理解并行归约、warp 内通信、同步和 shared memory。
- softmax：理解数值稳定性、两次归约、kernel fusion 和带宽瓶颈。
- GEMM：理解 tiling、数据复用、shared memory、register blocking 和 Tensor Core。
- attention：理解 QK、softmax、PV 的融合，以及 HBM 与 SRAM 之间的数据搬运。
- paged attention：理解非连续 KV cache block 对 attention 访存模式的影响。

## nano-vLLM 与 vLLM 的关系

nano-vLLM 不是 vLLM 的完整替代品，而是学习入口：

- 它更适合看清主链路：请求进入、调度、KV cache 分配、模型执行、采样输出。
- 它使用 FlashAttention / Triton 等现有组件，不要求一开始手写所有 CUDA 内核。
- 它保留了 prefix caching、tensor parallel、CUDA graph 等高性能推理关键词。

完整 vLLM 更适合作为扩展阅读：

- 架构文档说明了 entrypoint、engine、worker、model runner 的分层。
- PagedAttention 文档说明了 block table、context、warp、thread block、grid 等概念如何落到 attention kernel。
- 生产特性如 OpenAI-compatible API、分布式推理、量化、多 LoRA、监控等，可以放在第二轮学习。

## 一条主线问题

学习时可以一直追问同一个问题：

> 当一个请求进入推理引擎后，系统如何决定它在哪一步执行、KV cache 放在哪里、attention 如何读到历史 token、GPU 算子为什么能高效执行？

如果你能从 Python 对象、张量形状、显存块、CUDA 线程组织四个角度回答这个问题，就已经打通了从 vLLM 到 CUDA 的核心路径。
