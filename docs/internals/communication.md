# 通信与计费：一次传输不一定是一次往返

解码方法决定发什么、在哪条链路发；`CommunicationSimulator` 负责累计字节、结算时间。这里解释实现，要选论文比较口径请看[实验协议](<../protocol.md>)。

## 同一轮、同一链路发两次会怎样？

在 `per_transfer` 下，每次调用 [`simulate_transfer()`](<../../src/communication.py#L448-L492>) 即时计费。在 `per_round` 下，两次调用先往这条链路的暂存区累计字节，都返回 `0.0`。轮末 [`flush_round()`](<../../src/communication.py#L395-L406>) 才对有载荷的链路分别结算：字节相加，同一链路只计一次往返。返回零不等于没有通信。

## 怎样验证记账没有变？

[SpecEdge 的 token 通信测试](<../../test/test_specedge.py#L66-L83>)用相同的两轮输入检查两种计费方式：总字节不变，edge–cloud 连接次数分别是 4（逐传输）和 2（逐轮）。改动轮末结算时，这两项要分开核对。对应的解码入口见[仓库结构](<../architecture.md>)。
