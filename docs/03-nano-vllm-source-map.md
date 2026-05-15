# nano-vLLM 源码导读

本导读面向“第一次读 LLM 推理引擎源码”的学习者。目标不是记住每一行代码，而是把请求生命周期、KV cache 生命周期和 GPU 执行入口串起来。

上游项目：[GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)

## 先抓主链路

建议先按这个顺序读：

```text
nanovllm/llm.py
  -> engine/llm_engine.py
  -> engine/sequence.py
  -> engine/scheduler.py
  -> engine/block_manager.py
  -> engine/model_runner.py
  -> layers/attention.py
  -> layers/sampler.py
```

主链路可以压缩成一句话：

> `LLMEngine` 把 prompt 包装成 `Sequence`，交给 `Scheduler` 选择本轮执行的请求；`BlockManager` 管理 KV cache block；`ModelRunner` 准备输入并执行模型；`Attention` 写入和读取 KV cache；`Sampler` 从 logits 采样新 token；最后 `Scheduler.postprocess` 更新请求状态。

## `LLM` 与 `LLMEngine`

`nanovllm/llm.py` 中的 `LLM` 只是继承 `LLMEngine`，真正逻辑在 `engine/llm_engine.py`。

重点职责：

- 读取配置并初始化 tokenizer。
- 根据 `tensor_parallel_size` 启动多个 `ModelRunner` 进程。
- 创建 `Scheduler`。
- 把用户输入加入 waiting 队列。
- 在 `generate` 循环中反复执行 `step`，直到所有请求完成。

关键方法：

- `add_request`：把 prompt 编码为 token id，并创建 `Sequence`。
- `step`：调用 `scheduler.schedule()`，再调用 `model_runner.run()`，最后调用 `scheduler.postprocess()`。
- `generate`：用户接口，负责批量添加请求、维护进度条、收集输出。

阅读时要注意：

- `step` 是系统主循环的最小单位。
- `num_tokens` 在 prefill 和 decode 下含义不同，用来估算吞吐。
- `LLMEngine` 不直接关心 attention 的细节，它只协调模块。

## `Config`

`config.py` 中的 `Config` 是全局配置对象。

重点字段：

- `max_num_batched_tokens`：限制一次 prefill 可处理的 token 数。
- `max_num_seqs`：限制同时参与调度的请求数。
- `max_model_len`：最大上下文长度。
- `gpu_memory_utilization`：用于估算可分配给 KV cache 的显存比例。
- `tensor_parallel_size`：张量并行进程数。
- `enforce_eager`：是否禁用 CUDA graph。
- `kvcache_block_size`：KV cache block 的 token 粒度。
- `num_kvcache_blocks`：运行时根据显存计算得到。

学习重点：

- 配置对象让多个模块共享同一组约束。
- KV cache block size 直接影响 block table、prefix cache 和显存碎片。
- `max_num_batched_tokens` 与 `max_num_seqs` 分别控制 token 维度和 request 维度的批处理规模。

## `Sequence`

`engine/sequence.py` 描述单个请求。

重点字段：

- `token_ids`：prompt token 与已生成 token 的完整列表。
- `status`：`WAITING`、`RUNNING`、`FINISHED`。
- `num_prompt_tokens`：prompt 长度。
- `num_cached_tokens`：已经在 KV cache 中可复用的 token 数。
- `num_scheduled_tokens`：本轮计划执行的 token 数。
- `is_prefill`：当前是否处于 prefill 路径。
- `block_table`：逻辑 token block 到物理 KV cache block 的映射。
- `temperature`、`max_tokens`、`ignore_eos`：采样控制参数。

阅读时要注意：

- `Sequence` 同时保存请求状态和调度进度。
- `block_table` 是系统层与 attention kernel 之间的重要桥梁。
- `num_cached_tokens` 和 `num_scheduled_tokens` 让 chunked prefill 与 prefix cache 成为可能。

## `Scheduler`

`engine/scheduler.py` 决定每一步运行哪些请求。

它维护两个队列：

- `waiting`：尚未完成 prefill 或被抢占后等待重新调度的请求。
- `running`：已经进入 decode 阶段的请求。

prefill 调度逻辑：

- 从 `waiting` 队列取请求。
- 如果请求还没有 `block_table`，先问 `BlockManager.can_allocate` 是否有足够空间。
- 结合 prefix cache 命中结果，计算本轮真正需要执行的 token 数。
- 受 `max_num_batched_tokens` 和 `max_num_seqs` 约束。
- 如果 prompt 太长，可以只调度一部分，形成 chunked prefill。

decode 调度逻辑：

- 从 `running` 队列取请求。
- 每个请求本轮通常只调度 1 个 token。
- 如果追加 token 需要新 block 但空闲 block 不足，则触发 preemption。
- 已调度请求会放回 running 队列等待下一轮。

postprocess 逻辑：

- 对新完成的 block 计算 hash，供 prefix cache 使用。
- 更新 `num_cached_tokens`。
- 把采样 token 追加到 `Sequence`。
- 如果遇到 EOS 或达到 `max_tokens`，释放 block 并标记完成。

学习重点：

- 调度器的核心不是“跑模型”，而是决定谁有资格在本步跑。
- prefill 是 token 数约束，decode 是请求数约束。
- preemption 是显存压力下的简单恢复策略。

## `BlockManager`

`engine/block_manager.py` 管理 KV cache block。

核心结构：

- `blocks`：所有物理 block 的元信息。
- `free_block_ids`：空闲 block 队列。
- `used_block_ids`：正在使用的 block 集合。
- `hash_to_block_id`：prefix cache 的索引表。

每个 `Block` 保存：

- `block_id`
- `ref_count`
- `hash`
- `token_ids`

关键方法：

- `can_allocate(seq)`：判断能否为请求分配 block，并返回可复用的 prefix block 数。
- `allocate(seq, num_cached_blocks)`：把缓存命中的 block 与新 block 写入 `seq.block_table`。
- `deallocate(seq)`：减少引用计数，必要时释放 block。
- `can_append(seq)` / `may_append(seq)`：decode 阶段追加 token 前检查是否需要新 block。
- `hash_blocks(seq)`：为完整 block 计算递进 hash，建立 prefix cache 索引。

学习重点：

- prefix cache 依赖“完整 block + prefix hash + token 校验”。
- `ref_count` 允许多个请求共享同一个 cached block。
- block table 把逻辑连续的 token 序列映射到可能不连续的物理 KV cache。

## `ModelRunner`

`engine/model_runner.py` 是模型执行与 GPU 资源管理的中心。

启动阶段：

- 初始化 NCCL 进程组。
- 设置 CUDA device。
- 加载模型权重。
- warmup 模型。
- 根据剩余显存分配 KV cache。
- 如果未强制 eager，则 capture CUDA graph。

输入准备：

- `prepare_prefill`：
  - 生成 `input_ids`、`positions`。
  - 生成 `cu_seqlens_q`、`cu_seqlens_k`。
  - 生成 `slot_mapping`，说明新 K/V 写入哪个 cache slot。
  - 在 prefix cache 命中时准备 `block_tables`。
- `prepare_decode`：
  - 每个请求只取 last token。
  - 生成 context length。
  - 生成 `block_tables`，供 attention 读取历史 K/V。
- `prepare_sample`：
  - 准备每个请求的 temperature。

执行路径：

- prefill 或 eager 模式直接执行模型。
- decode 且 batch size 合适时复用已 capture 的 CUDA graph。
- 模型输出 hidden states 后，通过 `compute_logits` 得到 logits。
- `Sampler` 得到 token ids。

学习重点：

- `ModelRunner` 同时承担“模型执行”和“输入张量编排”。
- decode 阶段 CUDA graph 的价值在于减少重复 launch 和 Python 调度开销。
- `slot_mapping` 和 `block_tables` 是 attention 与 KV cache 对接的核心元数据。

## `Attention`

`layers/attention.py` 是理解 KV cache 与 attention 后端连接的关键文件。

主要动作：

- 用 Triton kernel 把当前 step 的 K/V 写入 `k_cache`、`v_cache`。
- prefill 无 prefix cache 时，走变长 attention。
- prefill 有 prefix cache 时，使用 block table 读取历史 K/V。
- decode 时，使用 KV cache 和 block table 计算单步 attention。

关键元数据来自 `Context`：

- `is_prefill`
- `cu_seqlens_q`
- `cu_seqlens_k`
- `slot_mapping`
- `context_lens`
- `block_tables`

学习重点：

- attention 层不决定调度，它只消费调度和 cache 管理准备好的元数据。
- `slot_mapping` 决定写入位置。
- `block_tables` 决定读取历史 K/V 的位置。
- nano-vLLM 使用现有 attention 后端，有助于先理解系统，再深入 kernel。

## `Sampler`

`layers/sampler.py` 把 logits 转为下一个 token。

它做的事情：

- 把 logits 转为 float。
- 按 temperature 缩放。
- softmax 得到概率。
- 使用指数分布技巧进行采样。

学习重点：

- sampler 是 decode 闭环的一部分，不是模型主体。
- temperature 属于每个请求的采样参数，所以 batch 内不同请求可以有不同 temperature。
- 采样输出会回到 `Scheduler.postprocess`，追加到对应 `Sequence`。

## 读源码时的三张图

建议手动画三张图：

1. 请求状态图：`WAITING -> RUNNING -> FINISHED`，包含 preemption 回到 waiting 的路径。
2. KV cache 图：token block、physical block、block table、ref count、prefix hash。
3. 单步执行图：`Scheduler.schedule -> ModelRunner.prepare_* -> model -> Sampler -> Scheduler.postprocess`。

只要这三张图能画清楚，nano-vLLM 的主干就已经读通了。
