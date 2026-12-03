# 模型运行时：权重复用与缓存生命周期

## 两次评测之间：可复用权重，重新建解码器

[`ModelStore.new_decoder`](<../../eval/decoder.py#L81-L116>) 用加载配置判断是否可以复用上一轮的模型权重。即使能复用，也会新建解码器；换了权重配置，会先释放上一组。想知道某种模式需要几个模型、target 放在哪张卡，从[模型加载与放置](<../../src/model_runtime.py#L130-L159>)和[DSD 放置测试](<../../test/test_dsd_target_placement.py#L55-L89>)开始读。

## 同一样本回滚，与切换样本重置，不是一回事

- **回滚**发生在同一个样本内。一次验证拒绝了后缀，调用 `KVCacheModel.rollback(end_pos)` 回到指定位置；在 CUDA Graph 路径中移动写入位置，而不是重建整个缓存。
- **重置**发生在换样本时。`reset_for_new_sample()` 清空序列状态；已捕获的图和预分配缓冲仍可复用，旧样本的概率历史不再可见。

两者的实现相邻，见 [`KVCacheModel` 的重置与回滚](<../../src/model_gpu.py#L906-L941>)。要判断应回滚到哪一个 token，看[一轮解码](<decoding.md>)；跨评测的调用顺序见[仓库结构](<../architecture.md>)。
