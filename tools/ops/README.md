# 运维脚本

以下命令从仓库根目录、在项目 Python 环境中运行：

| 用途 | 命令 | 行为 |
| --- | --- | --- |
| 管理 RL 训练 | `python tools/ops/auto_train_manager.py --help` | 查看参数不会启动训练；实际运行仍使用根目录的 `cmds/`、日志和 `checkpoints/`。 |
| 空闲时启动训练 | `python tools/ops/scheduled_train.py` | 等待一小时，再连续五次按分钟检查所有 GPU 的利用率是否低于 5%，然后启动默认训练。 |
| 观察训练日志 | `python tools/ops/monitor_convergence.py <日志路径>` | 持续读取日志并提示 TPS 是否趋稳，不会停止训练。 |

`local/` 用于未纳入 Git 的本机运维工具；不会随克隆分发。

本机如有 `local/upload_acc_heads.py`，运行 `python tools/ops/local/upload_acc_heads.py` 可离线预览 SpecDec++ 预测头的文件清单、总大小和目标仓库。确认后在同一条命令末尾加 `--execute` 才会上传；可用 `--repo-id 用户名/仓库名` 改目标。上传需要对目标仓库有写权限的 Hugging Face 登录凭据。
