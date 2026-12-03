# 复算论文主表的一行：Llama / GSM8K / DSD

论文主表用 **20 Mbps**。DSD 这一行先在 46 Mbps 下用 GPU 生成原始记录，再按 20 Mbps 回放逐轮通信。下面的 `main46` 只做前半步；若已有论文归档，可直接按[架构页的示例](<architecture.md>)在 CPU 上复算原表数值。

以下命令从仓库根目录运行。新克隆要初始化[源码和网络轨迹子模块](<../.gitmodules>)：克隆时加 `--recurse-submodules`，或克隆后执行 `git submodule update --init --recursive`。在已安装项目依赖的 Python 环境中操作；没有 GPU 也可以先做预览。

## 1. 选定配置，不运行模型

```sh
python -m src.experiments.paper_rerun --stage main46 --dry-run
```

每行第一列是完整配置 ID，末段随配置内容变化。下面从当次预览中选出唯一匹配的 ID，而不是把某个版本的哈希写死：

```sh
CELL_ID=$(python -m src.experiments.paper_rerun --stage main46 --dry-run |
  awk '$1 ~ /^llama[.]gsm8k[.]dist_spec[.]/ {id=$1; n++} END {if (n==1) print id}')
python -m src.experiments.paper_rerun --stage main46 --cells "${CELL_ID:?未选中唯一配置}" --dry-run
```

看到 `dry-run`、`cells=1/…` 和期望的方法名再继续。`unassigned` 表示尚未指定 GPU，不是失败。换方法时先查[模式索引](<modes_inventory.md>)；只改筛选条件，不要去掉 `--cells` 后跑整表。

## 2. 检查这一行所需的本地输入

在同一个 shell 运行：

```sh
python -m src.experiments.paper_rerun --stage main46 --cells "${CELL_ID:?请先选择配置}" --preflight
```

预检不会启动 GPU worker，也不写实验结果。先解决它报告的缺失项：依赖环境见[安装说明](<../SETUP.md>)，验收头和 RL 权重（仅相应方法需要）见[资产清单说明](<../checkpoints/README.md>)。缺输入不是算法失败，预检通过也不是论文结果。

## 3. 真跑：只用已经分配给你的 GPU

**以下命令会运行模型、写入磁盘。** 预检通过后才使用。先在当前 shell 设置 `GPU_GROUP`（分配给单个 worker 的物理 GPU 编号，多个用逗号分隔）以及 `RUN_ID`（未使用过的运行名）。不提供默认卡号，也不要复用旧运行目录。

```sh
python -m src.experiments.paper_rerun --stage main46 --cells "${CELL_ID:?请先选择配置}" \
  --execute --gpus "${GPU_GROUP:?请先确认 GPU 分配}" --run-id "${RUN_ID:?请先设置新名字}"
```

## 4. 确认这一行成功，再比较数字

运行目录是 `experiments/paper_reruns/<run-id>/`。从 `manifest.json` 核对配置 ID 和冻结输入；在 `summary.json` 找到同一 `cell_id`，确认 `status` 是 `success`，然后去 `cells/` 取该配置的指标。失败时先看该条目的错误和 `logs/`；有运行目录、模型输出或部分汇总，都不代表这一行成功。见[单项结果校验](<../src/experiments/paper_rerun.py#L270-L316>)。

## 5. 把这条 DSD 记录按 20 Mbps 计时

确认上一步成功后，在同一终端运行。输入是单个配置带逐轮通信记录的指标文件，不是运行汇总：

```sh
METRICS="experiments/paper_reruns/${RUN_ID:?}/cells/${CELL_ID##*.}/dist_spec_gsm8k_metrics.json"
COMM_TRACE='' python scripts/rebill.py "$METRICS" --bandwidth 20 --floor 2 \
  --bw-model fluid --round-trip per_round --ntt-ms 50 --batch-delay-ms 50
```

用「新吞吐」读 20 Mbps 这一行。自己的运行保留自己的 GPU 计算时间，不保证与论文数值相同。这个步骤适用于固定策略基线；CEE-SD 的策略会响应带宽，必须在 20 Mbps 下重新解码。五种方法的主表数值和 notebook 读法见[架构页](<architecture.md>)，跨运行比较的条件见[实验协议](<protocol.md>)。
