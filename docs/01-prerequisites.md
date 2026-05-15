# 前置知识清单

这份清单不是入场考试，而是减少学习中途卡住的概率。建议先用一两天快速自查：会的跳过，不会的补到“能解释、能读代码”的程度即可。

## Python 与工程基础

需要掌握：

- 基本数据结构：`list`、`dict`、`deque`、`Enum`。
- 面向对象：类、继承、属性、状态封装。
- 类型标注：`list[int]`、`tuple[...]`、可选类型。
- 多进程基础：进程、共享内存、事件同步的概念。
- Git 基础：clone、commit、branch、remote、push。

自查问题：

- 为什么调度器常用队列保存 waiting / running 请求？
- 一个对象如果要跨进程传递，哪些状态需要序列化？
- 为什么开源学习仓库要把资料、试卷、答案分开组织？

## PyTorch 基础

需要掌握：

- `torch.Tensor` 的 shape、dtype、device、stride。
- CPU tensor 与 CUDA tensor 的区别。
- `torch.inference_mode()` 的作用。
- `torch.compile`、CUDA graph、non-blocking copy 的大致目的。
- `nn.Module` 的前向调用链。

自查问题：

- 为什么推理阶段通常不需要 autograd？
- 为什么 `pin_memory=True` 和 `cuda(non_blocking=True)` 常一起出现？
- 为什么 decode 阶段的小 batch 更容易受 CPU overhead 影响？

## Transformer 推理基础

需要掌握：

- tokenization、embedding、decoder-only Transformer。
- multi-head attention 与 grouped-query attention 的基本形状。
- Q、K、V、logits、vocab size、hidden size、head size。
- causal mask 的目的。
- temperature sampling 的直觉。

自查问题：

- 为什么 decoder-only 模型生成第 N 个 token 时不能看未来 token？
- 为什么 KV cache 可以避免重复计算历史 token 的 K/V？
- prefill 和 decode 的张量形状有什么差异？

## LLM Serving 基础

需要掌握：

- offline inference 与 online serving 的区别。
- latency、throughput、TTFT、TPOT 的含义。
- batching 与 continuous batching。
- 显存预算：模型权重、KV cache、临时激活、CUDA graph 额外内存。
- prefix cache 的适用场景。

自查问题：

- 为什么长 prompt 的共享前缀适合 prefix caching？
- 为什么 decode 阶段一次只追加一个 token，但仍然需要调度？
- 为什么高吞吐服务通常不能只关心单请求 latency？

## GPU 与 CUDA 基础

需要掌握：

- CPU host 与 GPU device 的区别。
- kernel launch、grid、block、thread。
- warp 通常是 32 个线程共同调度的执行单位。
- global memory、shared memory、register、local memory 的速度与容量差异。
- memory coalescing、bank conflict、occupancy 的基本含义。

自查问题：

- 为什么连续线程访问连续地址通常更高效？
- shared memory 为什么能加速 tiled GEMM？
- occupancy 高是否一定代表性能高？为什么？

## 建议补齐标准

进入 12 周路线前，不需要手写高性能 CUDA kernel，但最好做到：

- 能读懂 nano-vLLM 中的 Python 主链路。
- 能画出 Transformer 一次 forward 的主要张量。
- 能解释 KV cache 为什么会消耗大量显存。
- 能说出 CUDA kernel 中 thread/block/grid 的关系。
- 能知道 Nsight Compute 是用来分析 GPU kernel 的，而不是普通 Python profiler。
