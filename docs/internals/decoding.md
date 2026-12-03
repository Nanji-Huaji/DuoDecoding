# 一轮解码：验证草稿并接回前缀

不同方法的提案和通信流程不同。本页以调用共享验证函数的路径为例；要找某个方法自己的循环，从[模式清单](<../modes_inventory.md>)进入。

## 验证和收尾是两步

草稿模型从已确认的前缀提出候选 token。目标模型看过这些候选后，[`verify_draft_sequence`](<../../src/decoding_ops.py#L502-L521>) 确定能接受到哪里；[`finalize_verification`](<../../src/decoding_ops.py#L710-L772>) 根据结果回滚缓存、采样下一个 token，并返回新前缀。模型缓存的回滚含义见[模型与缓存](<model-runtime.md>)。

## 尾轮：请求长度不等于实际长度

假设请求 5 个草稿 token，但草稿和目标的概率历史只覆盖 2 个。这 2 个若都被接受，本轮就是全接受：下一个 token 应从目标分布采样，而不是走拒绝时的残差采样。收尾函数用实际长度 `actual_gamma` 做这个判断。

对照测试：[可用历史不足时缩短草稿](<../../test/test_decoding_ops_payload.py#L9>)、[拒绝与全接受两种缓存终点](<../../test/test_engine_finalize_verification.py#L42-L74>)。返回[仓库结构](<../architecture.md>)。
