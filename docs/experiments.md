# 论文实验：复算 Table V 与分析 CEE-SD 策略

要核对论文数值，有论文归档时只需 CPU：可以[选择归档记录并回放 DSD](#archive-record)，或[从已核验的 CSV 读出主表](#main-table)。普通 Git 克隆不含 `experiments/paper_dispatch/` 下的论文源记录、核验 CSV 和 20 Mbps 调度脚本。没有归档，也可以[用 GPU 生成自己的 DSD 记录](#fresh-record)，再用同一条回放命令复算；这能复现实验流程，不保证得到论文的耗时。文末的[三项策略实验](#policy-analysis)不属于 Table V。

## 主表的 45 项结果从哪里来

Table V 比较 Llama、Qwen1.5、Qwen3 在 MT-Bench noeval、GSM8K、HumanEval 上的五种方法。同一模型系列、同一任务使用相同的 Target 和题目。每个配置 80 题，每次作答最多生成 128 个新 token；MT-Bench 每题两轮，因此是 160 次生成。模型在 GPU 上以 BF16 运行，不量化；通信时间按消息和链路条件模拟。主表中端–边链路固定为 563 Mbps，边–云链路的标称带宽为 20 Mbps。

| 方法 | 20 Mbps 结果的取得方式 | 配置数 |
| --- | --- | ---: |
| DSD、TK-SLT、DSSD、CUHLM | 这些基线在主表配置下不按带宽改变解码策略。在 CPU 上按新带宽回放 46 Mbps GPU 记录中的逐轮边–云字节数；生成的 token、计算时间和 Target 前向次数不变。DSD 取 `gamma=3`。 | 36 |
| CEE-SD | 每个配置用一张 RTX A6000，在模拟的 20 Mbps 链路下重新解码。虽然权重冻结，控制器仍会根据带宽选择压缩宽度和草稿早停阈值；回放旧字节数得不到新策略生成的草稿。 | 9 |

[分阶段运行器](<../src/experiments/matrix.py#L225-L232>)的 `main46` 是 46 Mbps 源运行，没有 `main20` 阶段。跨运行比较还需核对冻结的输入、硬件和计费条件，见[实验协议](<protocol.md>)。

## 复算一行：Llama / GSM8K / DSD

以下 shell 命令从仓库根目录运行，在同一个终端里选择一种输入，再做回放。按[安装说明](<../SETUP.md>)启用项目的 Python 环境，克隆时加 `--recurse-submodules`，或在已有克隆中运行 `git submodule update --init --recursive`，初始化[源码和网络轨迹子模块](<../.gitmodules#L1-L6>)。

<a id="archive-record"></a>

### 输入 A：用论文归档（无需 GPU）

确认已将单独取得的论文归档放在 `experiments/paper_dispatch/`，选择 DSD 的 46 Mbps 指标文件：

```sh
ARCH=experiments/paper_dispatch
METRICS="$ARCH/20261122-1706/runs/s06-perf/cells/31422e0d67f784c2/dist_spec_gsm8k_metrics.json"
```

直接跳到[按 20 Mbps 回放](#replay)。

<a id="fresh-record"></a>

### 输入 B：自己生成一条 46 Mbps 记录（需要 GPU）

先预览，不运行模型。每行第一列是完整配置 ID，末段随配置内容变化。下面从本次预览里选出唯一的 Llama / GSM8K / DSD，再核对一次：

```sh
python -m src.experiments.paper_rerun --stage main46 --dry-run
CELL_ID=$(python -m src.experiments.paper_rerun --stage main46 --dry-run |
  awk '$1 ~ /^llama[.]gsm8k[.]dist_spec[.]/ {id=$1; n++} END {if (n==1) print id}')
python -m src.experiments.paper_rerun --stage main46 --cells "${CELL_ID:?未选中唯一配置}" --dry-run
```

看到 `dry-run`、`cells=1/…` 和 `dist_spec` 再继续。`unassigned` 表示尚未指定 GPU。换方法时先查[模式索引](<modes_inventory.md>)，不要删掉 `--cells` 后跑整表。

```sh
python -m src.experiments.paper_rerun --stage main46 --cells "${CELL_ID:?请先选择配置}" --preflight
```

预检不需要 GPU，不启动 worker，也不写实验结果。若提示缺少本地输入，先按提示补齐；验收头和 RL 权重仅相应方法需要，见[资产清单说明](<../checkpoints/README.md>)。预检通过不代表解码成功。

**下一条命令会启动 GPU 推理并写入磁盘。** 预检通过后，设置 `GPU_GROUP` 为已分配给这个 worker 的物理 GPU 编号（多卡用逗号分隔，不扩大已有的可见范围），`RUN_ID` 为未使用过的运行名，不要复用旧目录。

```sh
python -m src.experiments.paper_rerun --stage main46 --cells "${CELL_ID:?请先选择配置}" \
  --execute --gpus "${GPU_GROUP:?请先确认 GPU 分配}" --run-id "${RUN_ID:?请先设置新名字}"
```

在 `experiments/paper_reruns/<run-id>/manifest.json` 核对配置 ID 和冻结输入，在同目录的 `summary.json` 查同一 `cell_id`。只有 `status` 为 `success` 才取指标；失败时看该条目的错误和 `logs/`，不能把部分输出当作完整结果。见[单项结果校验](<../src/experiments/paper_rerun.py#L270-L316>)。成功后选择本次的单项指标文件，而非运行汇总：

```sh
METRICS="experiments/paper_reruns/${RUN_ID:?}/cells/${CELL_ID##*.}/dist_spec_gsm8k_metrics.json"
```

<a id="replay"></a>

### 按 20 Mbps 回放（两种输入共用，无需 GPU）

```sh
COMM_TRACE='' python scripts/rebill.py "${METRICS:?请先选择输入 A 或 B}" --bandwidth 20 --floor 2 \
  --bw-model fluid --round-trip per_round --ntt-ms 50 --batch-delay-ms 50
```

[回放脚本](<../scripts/rebill.py#L119-L148>)读取 `comm_trace_edge_cloud`，沿实测的 `static` 轨迹模拟传输；20 Mbps 是标称带宽，不是恒定带宽。它保留原记录的字节数和计算时间，替换通信及排队时间，不重新生成 token。确认字节核对为 `✓`，再读「新吞吐」。没有逐轮记录的旧指标无法回放。

论文归档中，这一行的通信时间由 450.8 s 增至 686.3 s，脚本显示吞吐由 11.135 降至 **8.865 tokens/s**。主表直接将未舍入值 `8.864882…` 保留两位小数，得到 **8.86**，不要用显示值二次舍入。输入 B 保留本次实测的 GPU 计算时间，数值可能不同。

<a id="main-table"></a>

## 从归档和 Notebook 核对主表

要查全部 45 项结果，先确认单独的论文归档已就位。归档中的 CEE-SD 调度脚本把 9 个配置分别交给 `eval.worker`；每项保存配置清单、逐题 JSONL、指标文件和 `summary.json`。以下命令只预览按 GPU 分组的 9 个运行名，不启动解码：

```sh
W20=experiments/paper_dispatch/wan20-ceesd-n80
python -B "$W20/ops/execute_authorized.py" --preview
```

该脚本的执行路径绑定原始工作树、解释器、权重和 GPU 分配，不能把它当作通用的 20 Mbps 启动器。读表无需运行它。

从仓库根目录打开[指标分解 Notebook](<../notebooks/table_generator_ver2.ipynb>)：

```sh
jupyter notebook notebooks/table_generator_ver2.ipynb
```

下列 Python 路径以 `notebooks/` 为内核工作目录。在顶部新建一个代码单元读已核验的 CSV；改动 `family` 和 `task` 即可看其他组合。不要改用[旧主表 Notebook](<../notebooks/main_table.ipynb>)：它在旧结果目录中按文件名选最后一个匹配的汇总，还缺少 TK-SLT。

```python
from pathlib import Path
import pandas as pd

w20 = Path("../experiments/paper_dispatch/wan20-ceesd-n80")
table = pd.read_csv(w20 / "analysis/verified-75e77b1666b4105c/primary-five-metrics.csv")
rows = table.query("wan_mbps == 20 and family == 'llama' and task == 'gsm8k'")
rows[["method", "thr", "cost", "racce", "tcomm", "fwd"]].round(2)
```

Llama / GSM8K，20 Mbps，80 题：

| 方法 | 吞吐（tokens/s） | 云端验证估算费用（美元/80 题） | 云端草稿接受率（%） | 通信时间（ms/生成 token） | 云端前向次数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DSD | 8.86 | 0.15 | 42.06 | 67.02 | 4566 |
| DSSD | 20.55 | 0.07 | 48.94 | 17.15 | 2134 |
| TK-SLT | 15.39 | 0.14 | 21.01 | 20.53 | 3900 |
| CUHLM | 6.95 | 0.32 | — | 47.54 | 9718 |
| CEE-SD | 24.01 | 0.08 | 57.18 | 11.28 | 2191 |

CEE-SD 的云端前向次数比最快基线 DSSD 略多（2191 对 2134），但每个生成 token 的通信时间较短，吞吐高 16.8%。通信列计入所有模拟链路，不含排队；费用按标定的云端前向耗时估算，不是租卡账单。

接受率是 `100 × draft_accepted_tokens / draft_generated_tokens`，不是 GSM8K 的答案准确率。[CUHLM](<../src/baselines/cuhlm.py#L217-L306>)把低置信度提议送云端验证，其他提议可在本地定稿；它的接受计数混合了两者，故表中填 `—`，不填 0。

要核对 CEE-SD 的 24.01 tokens/s，把该分解 Notebook 原代码单元末尾的 `main()` 替换为下面的调用，然后运行该单元：

```python
main(w20 / "remote/runs/w20-llama-gsm8k/summary.json")
```

这里读的是单项成功记录；换汇总文件前先核对条目 `status`，`main()` 不会过滤失败项。它会在内核工作目录写入或覆盖 `experiment_results_table.md`。本例生成 10,240 个 token；`wall_time` 的 426.54 s 已含 201.46 s 计算、115.53 s 模拟通信、109.55 s 排队。总 token 数除以 `wall_time` 就是 24.01 tokens/s，不要再加一次通信或排队时间。

<a id="policy-analysis"></a>

## 三项 CEE-SD 策略实验

### 熵分箱：历史记录能说明什么？

从 Git LFS 取回[历史 Llama 主策略经验缓冲区](<../archive/checkpoints_llama/rl_adapter_main.pth.buffer>)。该文件用 pickle 序列化，**只加载来源可信的文件**。用工作目录为 `notebooks/` 的内核运行[熵与策略 Notebook](<../notebooks/plot_figure4_entropy_strategy_redesign.ipynb>)，将输入限定为这一份：

```python
candidate_paths = [Path('../archive/checkpoints_llama/rl_adapter_main.pth.buffer')]
```

在 CPU 上运行到 `summary`，看每个熵区间的记录数、平均 top-k 和平均阈值。1,537 条记录中的熵特征全都等于裁剪上限 1.0；Notebook 将它们乘以 10 后，只有 `(8, 10]` 有数据。这份记录不能复现跨区间的趋势。若没有找到非空缓冲区，Notebook 会提示 `Using deterministic demo data`，演示数据不是观测结果；若文件仍是未展开的 LFS 指针，则会加载报错。

### 固定上行 top-k：每轮要多传多少字节？

[扫描脚本](<../scripts/k_sweep.sh#L11-L45>)把主策略早停阈值固定为 0.8，改变 `--rl_force_topk`。这里的 `k` 是每行压缩概率分布保留的词表项数，不是每轮发送的 token 数。可在 `notebooks/` 下用 CPU 直接读[11 档扫描结果](<../archive/sweeps/topk_ksweep_summary.csv>)：

```python
import pandas as pd
pd.read_csv('../archive/sweeps/topk_ksweep_summary.csv')
```

记录用 Llama / GSM8K、46 Mbps、40 题、温度 0.7 和 `--no-charge_residual_payload`。每轮字节数用边–云总字节数除以 Target 前向次数。以下两档接受率相同，`k=1024` 每轮多传约 1469 字节；两档吞吐保留两位小数后相同。

| 上行 k | 云端草稿接受率 | 边–云字节/轮 | 吞吐（tokens/s） |
| ---: | ---: | ---: | ---: |
| 128 | 45.04% | 414.8 | 21.55 |
| 1024 | 45.04% | 1883.9 | 21.55 |

### 固定 k：草稿早停阈值如何影响前向次数？

在同一批 10 道 GSM8K 题上固定 `k=128`，比较 0.4 和 0.8 两个主阶段早停阈值。在 [`per_token` 模式](<../src/adapter.py#L118-L131>)下，最近一个 token 的预测拒绝概率超过阈值时就停止起草，Target 的验证规则不变。初始值和策略覆盖值都要设置，使配置从第一次提议起生效。

以下命令会按[46 Mbps 预设](<../src/protocols.py#L274-L287>)运行两次 GPU 解码。先备齐模型、验收头和策略权重；从仓库根目录运行，只设置已分配的 `GPU`，并为 `RUN_ID` 选新名字，确认下面两个输出目录均不存在。

```sh
for t in 0.4 0.8; do
  CUDA_VISIBLE_DEVICES="${GPU:?请先确认 GPU 分配}" python -m eval.eval_gsm8k \
    --eval_mode adaptive_tridecoding --protocol paper_table5 --eval_data_num 10 \
    --little_model llama-68m --draft_model tiny-llama-1.1b --target_model llama-2-13b \
    --use_rl_adapter --disable_rl_update --gamma1 16 --gamma2 16 \
    --transfer_top_k 128 --rl_force_topk 128 --arp_stop_mode per_token \
    --draft_target_threshold "$t" --rl_force_threshold "$t" \
    -e "${RUN_ID:?请先设置新名字}-k128-t$t" || break
done
```

分别读取 `exp/${RUN_ID}-k128-t0.4/` 和 `exp/${RUN_ID}-k128-t0.8/` 下的 `adaptive_tridecoding_gsm8k_metrics.json`，比较 `target_forward_times` 和 `throughput`。若要用这套设置扫 top-k，就固定两个阈值参数，同时调整两个 top-k 参数和输出名。这组 10 题用贪心解码，不能复现上一组温度 0.7 的 40 题扫描结果。
