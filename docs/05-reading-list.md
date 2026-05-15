# 资料索引与阅读顺序

本页按学习阶段整理资料。建议优先读官方文档、论文和源码，再看博客或二手解读。

## 1. nano-vLLM

必读：

- [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)
- [README](https://github.com/GeeeekExplorer/nano-vllm/blob/main/README.md)
- [`engine/llm_engine.py`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/llm_engine.py)
- [`engine/scheduler.py`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/scheduler.py)
- [`engine/block_manager.py`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/block_manager.py)
- [`engine/model_runner.py`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/model_runner.py)
- [`layers/attention.py`](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/attention.py)

阅读重点：

- `LLMEngine.step` 如何串起调度、执行和后处理。
- `Scheduler.schedule` 如何区分 prefill 和 decode。
- `BlockManager` 如何处理 block 分配、hash 与复用。
- `ModelRunner` 如何准备输入张量和 CUDA graph。
- `Attention` 如何消费 `slot_mapping` 和 `block_tables`。

## 2. vLLM 系统设计

必读：

- [vLLM Architecture Overview](https://docs.vllm.ai/en/v0.18.1/design/arch_overview/)
- [vLLM Paged Attention](https://docs.vllm.ai/en/v0.18.2/design/paged_attention/)
- [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/v0.18.2/features/automatic_prefix_caching/)
- [vLLM CUDA Graphs](https://docs.vllm.ai/en/v0.18.2/design/cuda_graphs/)
- [vLLM Model Runner V2 Design Document](https://docs.vllm.ai/en/v0.18.0/design/model_runner_v2/)

阅读重点：

- entrypoint、engine、worker、model runner 的分工。
- PagedAttention 中 block 与 CUDA thread block 的概念区别。
- prefix caching 适合哪些 workload，不适合哪些 workload。
- CUDA graph 解决的主要是重复执行路径中的调度开销。

## 3. PagedAttention 论文

必读：

- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)

阅读重点：

- KV cache 显存浪费来自哪里。
- block-level memory management 如何降低碎片。
- PagedAttention 为什么适合 serving 场景。
- 吞吐提升数字必须结合模型、序列长度、请求模式和硬件条件理解。

## 4. CUDA 官方资料

必读：

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
- [NVIDIA CUDA Samples](https://github.com/NVIDIA/cuda-samples)

阅读重点：

- Programming Model：thread、block、grid、kernel。
- Hardware Implementation：warp、SM、SIMT。
- Performance Guidelines：memory throughput、instruction throughput、parallel execution。
- Best Practices：coalescing、shared memory、occupancy、profiling。

## 5. Profiling

必读：

- [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- [Nsight Compute Documentation](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html)

阅读重点：

- section set 与 metric collection。
- Occupancy 不等于性能，但低 occupancy 可能影响 latency hiding。
- Memory Workload Analysis 用来定位 memory bottleneck。
- Roofline 帮助判断 compute-bound 与 memory-bound。

## 6. Softmax、GEMM 与 Attention

必读：

- [Triton Fused Softmax Tutorial](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)
- [FlashAttention](https://arxiv.org/abs/2205.14135)
- [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass)

阅读重点：

- fused softmax 如何减少 HBM 读写。
- FlashAttention 的 IO-aware 视角。
- CUTLASS 如何抽象高性能 GEMM 的 tile、layout 和数据搬运。

## 推荐阅读顺序

1. nano-vLLM README，先知道项目边界。
2. 本仓库 `docs/00-overview.md`，建立知识地图。
3. vLLM Architecture Overview，理解生产系统分层。
4. nano-vLLM `llm_engine.py`、`scheduler.py`、`block_manager.py`，看最小系统。
5. vLLM Automatic Prefix Caching 与 PagedAttention，理解 KV cache 管理思想。
6. CUDA Programming Guide 的编程模型和性能章节。
7. Triton Fused Softmax 与 FlashAttention，进入算子优化。
8. Nsight Compute Profiling Guide，学习如何验证性能判断。

## 阅读产出模板

每读完一份资料，建议记录四件事：

- 这份资料解决了什么问题？
- 它引入了哪些新概念？
- 它和 nano-vLLM 主链路的哪个模块有关？
- 如果要验证它的说法，需要看什么代码、指标或实验？
