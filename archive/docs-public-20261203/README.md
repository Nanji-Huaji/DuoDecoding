# 旧版公开文档 · 2026-12-03

这里保存了整理前 `docs/` 下已纳入 Git 的全部 **48 篇 Markdown 文档**。每篇都直接取自公开提交 [`4e331a7`](https://github.com/Nanji-Huaji/DuoDecoding/tree/4e331a76c4664b9443a1a2ea22018cfdf39b769b/docs)，与原文件逐字节一致。只归档文档，不复制论文草稿、实验输出或本机工作记录。

| 要找什么 | 入口 |
| --- | --- |
| 当前复现步骤、协议、模式索引 | [复现一行实验](../../docs/experiments.md) · [实验协议](../../docs/protocol.md) · [解码模式](../../docs/modes_inventory.md) |
| 以前的实现说明或参数 | [旧基线说明](docs/baselines.md) · [旧参数表](docs/param_ledger.md) · [全部历史文档](docs/) |
| 当时的脚本、行号或实验附件 | 打开[原提交的文档目录](https://github.com/Nanji-Huaji/DuoDecoding/tree/4e331a76c4664b9443a1a2ea22018cfdf39b769b/docs)。历史文档内的链接按当时的目录结构解释，旧测量不代表当前结果。 |

从本归档目录运行 `sha256sum -c SHA256SUMS` 即可校验所有副本。要在本地查看某份文档及其原路径，可从仓库根目录运行：

```sh
git show 4e331a76c4664b9443a1a2ea22018cfdf39b769b:docs/baselines.md
```
