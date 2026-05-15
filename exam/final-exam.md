# 综合试卷：From vLLM to CUDA

总分 100 分。建议闭卷完成，时间 120 分钟。完成后再查看 `final-exam-answer-key.md`。

## 一、选择题（共 20 分，每题 2 分）

1. 在 LLM 推理中，`prefill` 阶段主要负责什么？
   - A. 每次只处理最后一个 token
   - B. 处理 prompt 并建立 KV cache
   - C. 删除已经完成的请求
   - D. 把 logits 转成 token

2. `decode` 阶段通常每个请求每步调度几个新 token？
   - A. 0 个
   - B. 1 个
   - C. 一个完整 prompt
   - D. 等于 vocabulary size

3. KV cache 的主要作用是：
   - A. 保存模型权重
   - B. 缓存历史 token 的 key/value，减少重复计算
   - C. 替代 tokenizer
   - D. 让 softmax 不需要归一化

4. nano-vLLM 中 `Scheduler` 的核心职责是：
   - A. 编译 CUDA kernel
   - B. 加载模型参数
   - C. 决定本轮运行哪些请求以及运行多少 token
   - D. 实现 tokenizer

5. `BlockManager` 中 `block_table` 的作用最接近：
   - A. 记录 vocabulary 到 token 的映射
   - B. 记录逻辑 token block 到物理 KV cache block 的映射
   - C. 记录 CUDA block 到 CPU thread 的映射
   - D. 记录模型层名到权重文件的映射

6. prefix cache 对哪类场景最有帮助？
   - A. 所有请求完全没有共享前缀
   - B. 多个请求共享长 prompt 前缀
   - C. 只生成很长答案但 prompt 很短
   - D. vocabulary 特别小

7. CUDA 中 warp 通常指：
   - A. 一个 CPU 线程
   - B. 一组同时调度执行的 GPU 线程
   - C. 一个完整模型层
   - D. 一个显存分配器

8. global memory coalescing 主要优化的是：
   - A. CPU 到磁盘的 I/O
   - B. GPU 线程访问全局内存的事务效率
   - C. Python 对象序列化速度
   - D. tokenizer 的编码速度

9. softmax 中常先减去每行最大值，主要是为了：
   - A. 提高 vocabulary size
   - B. 避免指数溢出，提高数值稳定性
   - C. 减少模型层数
   - D. 让 decode 不再需要 KV cache

10. Nsight Compute 更适合用来分析：
    - A. Git commit 历史
    - B. CUDA kernel 的性能指标
    - C. Markdown 格式
    - D. tokenizer 词表内容

## 二、简答题（共 20 分，每题 5 分）

1. 用自己的话解释 prefill 和 decode 的区别，并说明它们对系统吞吐的影响。

2. 说明 KV cache 的收益和代价。为什么 KV cache 管理会成为 LLM serving 的核心问题？

3. prefix cache 为什么主要优化 prefill 阶段？它在哪些场景下收益不明显？

4. 简述 CUDA 的 global memory、shared memory、register 的差异，并说明它们对算子优化的意义。

## 三、源码阅读题（共 20 分，每题 5 分）

1. 解释 nano-vLLM 中 `LLMEngine.step` 的主要流程。它如何连接调度器、模型执行和后处理？

2. `Scheduler.schedule` 为什么要分别处理 waiting 队列和 running 队列？这对应 prefill/decode 的什么差异？

3. `BlockManager` 如何支持 prefix cache？请说明 hash、token 校验、ref count、block table 各自的作用。

4. `ModelRunner.prepare_prefill` 与 `prepare_decode` 准备的输入元数据有什么不同？请至少提到 `slot_mapping`、`block_tables`、`context_lens` 或 `cu_seqlens` 中的两个。

## 四、算子分析题（共 25 分，每题 5 分）

1. 分析 naive softmax 为什么会产生较多 HBM 读写。fused softmax 的基本优化思路是什么？

2. reduction 算子中为什么常使用 shared memory 或 warp shuffle？它们分别解决什么问题？

3. tiled GEMM 为什么能提升性能？请从数据复用和内存层级角度说明。

4. FlashAttention 的核心优化动机是什么？它和普通 attention 的主要区别在哪里？

5. PagedAttention 中 block table 会给 attention kernel 带来什么额外复杂性？为什么 serving 系统仍然愿意使用这种设计？

## 五、系统设计题（共 15 分）

你准备从 nano-vLLM 过渡到自定义 CUDA attention 算子。请设计一个最小可行学习与改造方案，要求包含：

- 你会先在 nano-vLLM 中观察哪些模块和元数据。
- 你会先实现或分析哪些基础 CUDA 算子。
- 你如何验证自定义 attention 算子的正确性。
- 你如何用 profiler 判断性能瓶颈。
- 你会如何控制风险，避免一开始就改动过大。
