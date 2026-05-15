# From vLLM to CUDA

面向中文学习者的 LLM 推理系统与 CUDA 算子学习路线。这个仓库以 nano-vLLM 为可读源码入口，逐步过渡到 vLLM 的系统设计、PagedAttention 的 KV cache 管理思想，以及 CUDA 算子优化的基本方法。

本仓库是纯文档型资料库，不包含可运行 CUDA/C++/Python 练习代码。它更适合作为学习计划、自测材料、源码走读提纲和公开学习记录。

## 适合人群

- 已经会 Python，并能读懂基本 PyTorch / Transformer 代码。
- 想从 nano-vLLM 入门 LLM 推理引擎，而不是直接扎进完整 vLLM 大型代码库。
- 想理解 prefill、decode、KV cache、prefix cache、continuous batching、CUDA graph 和 attention kernel 的关系。
- 想为后续手写 CUDA / Triton 算子建立清晰路线。

## 仓库结构

```text
.
├── docs/
│   ├── 00-overview.md
│   ├── 01-prerequisites.md
│   ├── 02-12-week-roadmap.md
│   ├── 03-nano-vllm-source-map.md
│   ├── 04-cuda-operator-path.md
│   └── 05-reading-list.md
├── exam/
│   ├── final-exam.md
│   ├── final-exam-answer-key.md
│   └── rubric.md
├── CONTRIBUTING.md
├── LICENSE
└── README.md
```

## 推荐学习顺序

1. 先读 [知识地图](docs/00-overview.md)，建立从系统到算子的全局视角。
2. 对照 [前置知识清单](docs/01-prerequisites.md)，补齐 Python、PyTorch、Transformer 和 GPU 基础。
3. 按 [12 周学习路线](docs/02-12-week-roadmap.md) 执行，每周完成阅读任务和自测问题。
4. 在第 5 周后重点阅读 [nano-vLLM 源码导读](docs/03-nano-vllm-source-map.md)。
5. 在第 7 周后重点阅读 [CUDA 算子学习路线](docs/04-cuda-operator-path.md)。
6. 最后完成 [综合试卷](exam/final-exam.md)，再用 [答案与评分要点](exam/final-exam-answer-key.md) 自查。

## 学习目标

完成本仓库路线后，你应该能够：

- 用自己的话解释一次 LLM 请求如何经历 prefill、decode、调度、KV cache 写入、采样与输出。
- 画出 nano-vLLM 中 `LLMEngine`、`Scheduler`、`BlockManager`、`ModelRunner`、`Attention` 的协作关系。
- 说明 prefix caching 为什么主要优化 prefill，而不是 decode。
- 解释 PagedAttention 中 block table 与 KV cache block 的作用。
- 判断一个 CUDA 算子的主要瓶颈更可能来自访存、并行度、同步、寄存器压力还是指令吞吐。
- 从 vector add、reduction、softmax、GEMM 逐步过渡到 attention kernel 的优化思路。

## 主要资料来源

- [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)
- [vLLM Architecture Overview](https://docs.vllm.ai/en/v0.18.1/design/arch_overview/)
- [vLLM Paged Attention](https://docs.vllm.ai/en/v0.18.2/design/paged_attention/)
- [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/v0.18.2/features/automatic_prefix_caching/)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
- [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- [Triton Fused Softmax Tutorial](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)
- [FlashAttention](https://arxiv.org/abs/2205.14135)

## 使用建议

- 每周至少保留一次“源码复述”时间：不看笔记，画出模块关系和数据流。
- 遇到 CUDA 性能概念时，先问“这个操作读写了多少 HBM 数据”，再问“线程如何分工”。
- 读 nano-vLLM 时优先抓主链路，不急着追所有模型细节。
- 做试卷时先闭卷完成，再看答案；答案不是唯一表述，重点是概念和因果链条是否完整。

## License

本仓库采用 MIT License。文档中引用的外部项目、论文和文档仍遵循其各自许可。
