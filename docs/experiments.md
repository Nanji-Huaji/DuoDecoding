# Reproducing the Main Experiments

This guide explains how to reproduce the results in Table V. Choose a starting point based on the data you have:

- **If you have the paper archive**, you only need a CPU. You can [replay the archived DSD run](#archive-record) or [read the verified Table V results from the CSV](#main-table).
- **If you do not have the archive**, first [generate a DSD record on a GPU](#fresh-record), then use the same CPU replay command. This reproduces the procedure; the timings depend on your GPU.

> A standard `git clone` does not include `experiments/paper_dispatch/`. The paper archive contains the original run records, the verified CSV, and the 20 Mbps dispatch script.

The [three CEE-SD policy experiments](#policy-analysis) at the end of this guide are separate from Table V.

## Where the 45 results in Table V come from

Table V compares five methods across three model families (Llama, Qwen1.5, and Qwen3) and three tasks (MT-Bench in `noeval` mode, GSM8K, and HumanEval): 3 × 3 × 5 = 45 configurations. Within each model family and task, all five methods use the same target model and questions.

- Each configuration uses 80 questions and generates at most 128 new tokens per turn. MT-Bench has two turns per question, for a total of 160 generations.
- The models run on GPUs in BF16 without quantization. Communication time is simulated from message sizes and link conditions.
- The device–edge link is fixed at 563 Mbps. The nominal edge–cloud bandwidth is 20 Mbps.

| Method | How the 20 Mbps result was obtained | Configurations |
| --- | --- | ---: |
| DSD, TK-SLT, DSSD, CUHLM | In the Table V configurations, these baselines do not change their decoding policy with bandwidth. Replay the per-round edge–cloud byte counts from the 46 Mbps GPU runs on a CPU at 20 Mbps. The generated tokens, measured compute time, and target forward-pass counts stay unchanged. DSD uses `gamma=3`. | 36 |
| CEE-SD | Even with frozen policy weights, the controller uses bandwidth to choose the compression width and draft early-stop threshold. Those choices can change the draft itself, so these configurations were decoded again under the simulated 20 Mbps link, each on one RTX A6000. | 9 |

The [`paper_rerun` runner](<../src/experiments/paper_rerun.py#L433-L436>) uses the [`main46` stage](<../src/experiments/matrix.py#L225-L232>) for the 46 Mbps reference runs; it has no separate `main20` stage. Before comparing runs, check the recorded inputs, hardware, and communication accounting rules against the [experiment protocol](<protocol.md>).

## Reproduce one row: Llama / GSM8K / DSD

Run the following commands from the repository root in the same shell session. Choose **one** input below (A or B), then run the replay command.

Before you start:

1. Follow the [setup instructions](<../README.md#setup>) to activate the project's Python environment.
2. Initialize the [submodules](<../.gitmodules#L1-L6>): clone with `--recurse-submodules`, or run `git submodule update --init --recursive` in an existing checkout.

<a id="archive-record"></a>

### Input A: Use the paper archive (CPU only)

With the archive in `experiments/paper_dispatch/`, select the metrics file from the 46 Mbps DSD run:

```sh
ARCH=experiments/paper_dispatch
METRICS="$ARCH/20261122-1706/runs/s06-perf/cells/31422e0d67f784c2/dist_spec_gsm8k_metrics.json"
```

Skip to [Replay at 20 Mbps](#replay).

<a id="fresh-record"></a>

### Input B: Generate a new 46 Mbps record (GPU required)

**Step 1: Preview and select the configuration.** `--dry-run` lists configurations without loading any models. The first column of each configuration row is its full ID; the hash at the end depends on the configuration. Select the single Llama / GSM8K / DSD entry, then preview it again:

```sh
python -m src.experiments.paper_rerun --stage main46 --dry-run
CELL_ID=$(python -m src.experiments.paper_rerun --stage main46 --dry-run |
  awk '$1 ~ /^llama[.]gsm8k[.]dist_spec[.]/ {id=$1; n++} END {if (n==1) print id}')
python -m src.experiments.paper_rerun --stage main46 --cells "${CELL_ID:?Expected exactly one matching configuration}" --dry-run
```

Look for `dry-run`, `cells=1/…`, and `dist_spec` in the output. `unassigned` means no GPU has been assigned yet. To select a different method, see the [mode inventory](<modes_inventory.md>). **Keep `--cells` when executing the run; omitting it selects the entire `main46` stage.**

**Step 2: Run the preflight check.**

```sh
python -m src.experiments.paper_rerun --stage main46 --cells "${CELL_ID:?Select a configuration first}" --preflight
```

Preflight does not require a GPU, start a worker, or write experiment results. If it reports missing local inputs, supply them before continuing. Only some methods need acceptance heads or RL weights; see [models and checkpoints](<../README.md#models-acceptance-heads-and-rl-checkpoints>).

**Step 3: Execute the run.** Set `GPU_GROUP` to the physical GPU ID allocated to this worker, or a comma-separated list for a multi-GPU allocation. Do not expand the set of visible devices. Set `RUN_ID` to a new, unused run name. The following command starts GPU inference and writes the results to disk:

```sh
python -m src.experiments.paper_rerun --stage main46 --cells "${CELL_ID:?Select a configuration first}" \
  --execute --gpus "${GPU_GROUP:?Confirm your GPU allocation first}" --run-id "${RUN_ID:?Set a new run name first}"
```

**Step 4: Verify the result and select the metrics file.** Once the run finishes:

- Check the configuration ID and frozen inputs in `experiments/paper_reruns/<run-id>/manifest.json`.
- Find the matching `cell_id` in `summary.json` in the same directory. Use the metrics only if `status` is `success`. On failure, inspect the error in that entry and the worker log under `logs/`. See [how the runner validates and summarizes each result](<../src/experiments/paper_rerun.py#L270-L316>).

Select the per-configuration metrics file, not the run summary:

```sh
METRICS="experiments/paper_reruns/${RUN_ID:?}/cells/${CELL_ID##*.}/dist_spec_gsm8k_metrics.json"
```

<a id="replay"></a>

### Replay at 20 Mbps (either input; CPU only)

```sh
COMM_TRACE='' python scripts/rebill.py "${METRICS:?Choose input A or B first}" --bandwidth 20 --floor 2 \
  --bw-model fluid --round-trip per_round --ntt-ms 50 --batch-delay-ms 50
```

[`scripts/rebill.py`](<../scripts/rebill.py#L119-L148>) reads `comm_trace_edge_cloud` from the record and replays the transfers against the measured `static` network trace. The 20 Mbps value is **nominal**, not a constant rate. The script keeps the original byte counts and compute time, replaces the communication and queuing times, and does not regenerate tokens. Check that the byte-count comparison shows `✓` before reading the new throughput. Older metrics files without a per-round trace cannot be replayed.

For the archived run, communication time rises from 450.8 s to 686.3 s, and the displayed throughput falls from 11.135 to **8.865 tokens/s**. Table V reports **8.86** because it rounds the underlying value, `8.864882…`, directly to two decimal places. Do not round the displayed value a second time. With input B, replay uses the compute time measured on your own GPU, so the throughput can differ.

<a id="main-table"></a>

## Check Table V against the archive and notebook

**Preview the CEE-SD runs.** The archived dispatcher sends nine configurations to `eval.worker`. Each run has its own configuration manifest, per-question JSONL records, metrics file, and `summary.json`. This command previews the nine run names grouped by GPU without starting inference:

```sh
W20=experiments/paper_dispatch/wan20-ceesd-n80
python -B "$W20/ops/execute_authorized.py" --preview
```

The dispatcher's execution path depends on the original environment and GPU allocation. It is not a general-purpose 20 Mbps launcher, and you do not need to execute it to check the table.

**Read the verified CSV.** From the repository root, open the [metrics breakdown notebook](<../notebooks/table_generator_ver2.ipynb>):

```sh
jupyter notebook notebooks/table_generator_ver2.ipynb
```

The Python paths below assume the kernel's working directory is `notebooks/`. Add a cell at the top of the notebook to read the verified CSV. Change `family` and `task` to inspect another combination. Do not use the [legacy main-table notebook](<../notebooks/main_table.ipynb>) for this check: it selects the last matching summary JSON by filename from an older results directory, and its method list omits TK-SLT.

```python
from pathlib import Path
import pandas as pd

w20 = Path("../experiments/paper_dispatch/wan20-ceesd-n80")
table = pd.read_csv(w20 / "analysis/verified-75e77b1666b4105c/primary-five-metrics.csv")
rows = table.query("wan_mbps == 20 and family == 'llama' and task == 'gsm8k'")
rows[["method", "thr", "cost", "racce", "tcomm", "fwd"]].round(2)
```

Llama / GSM8K at 20 Mbps, 80 questions:

| Method | Throughput (tokens/s) | Estimated cloud verification cost (USD per 80 questions) | Cloud draft acceptance (%) | Communication time (ms per generated token) | Cloud forward passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| DSD | 8.86 | 0.15 | 42.06 | 67.02 | 4566 |
| DSSD | 20.55 | 0.07 | 48.94 | 17.15 | 2134 |
| TK-SLT | 15.39 | 0.14 | 21.01 | 20.53 | 3900 |
| CUHLM | 6.95 | 0.32 | — | 47.54 | 9718 |
| CEE-SD | **24.01** | 0.08 | 57.18 | 11.28 | 2191 |

How to read the columns:

- **Communication time** is total simulated transfer time across all links divided by the number of generated tokens. It excludes queuing.
- **Estimated cost** is based on calibrated cloud forward-pass times.
- **Cloud draft acceptance** is `100 × draft_accepted_tokens / draft_generated_tokens`. [CUHLM](<../src/baselines/cuhlm.py#L217-L306>) sends low-confidence proposals to the cloud for verification but can finalize others locally. Its counter combines both paths, so the table reports `—` rather than a cloud acceptance rate.

CEE-SD makes slightly more cloud forward passes than DSSD, the fastest baseline (2,191 vs. 2,134). However, it spends less time communicating per generated token (11.28 ms vs. 17.15 ms), and its throughput is 16.8% higher.

**Recompute CEE-SD throughput.** In the original code cell of the [breakdown notebook](<../notebooks/table_generator_ver2.ipynb>), replace the final `main()` call with the following, then run the cell:

```python
main(w20 / "remote/runs/w20-llama-gsm8k/summary.json")
```

This summary contains one successful run. If you use a different summary, check that the entries you want have `status` set to `success`; `main()` does not filter out failed runs. The notebook writes or overwrites `experiment_results_table.md` in the kernel's working directory.

The run generated 10,240 tokens in 426.54 s of protocol time (`wall_time`): 201.46 s of computation, 115.53 s of simulated communication, and 109.55 s of queuing. Dividing 10,240 tokens by 426.54 s gives **24.01 tokens/s**.

<a id="policy-analysis"></a>

## Three CEE-SD policy experiments

These experiments examine how CEE-SD chooses its drafting and compression settings. Their results are not part of Table V.

### Experiment 1: What the historical buffer can tell us about entropy

Fetch the [policy replay buffer](<../archive/checkpoints_llama/rl_adapter_main.pth.buffer>) with Git LFS. It is serialized with pickle; **load it only if you trust its source**. Open the [entropy-binning notebook](<../notebooks/plot_figure4_entropy_strategy_redesign.ipynb>) with `notebooks/` as the kernel's working directory, and restrict the input to this file:

```python
candidate_paths = [Path('../archive/checkpoints_llama/rl_adapter_main.pth.buffer')]
```

Run the notebook on CPU through the `summary` cell to see the record count, mean top-k, and mean early-stop threshold for each entropy bin. If the notebook finds no nonempty buffer, it prints `Using deterministic demo data`. Those values are illustrative, not observations. If the file is still a Git LFS pointer, loading fails instead.

**Limitation:** All 1,537 records have an entropy feature at the clipping limit of 1.0. After the notebook multiplies it by 10, every record falls in the same bin, `(8, 10]`. This buffer cannot show how the policy varies across entropy bins.

### Experiment 2: How uplink top-k affects bytes per round at a fixed threshold

The [sweep script](<../scripts/k_sweep.sh#L11-L45>) fixes the main policy's early-stop threshold at 0.8 and varies `--rl_force_topk`. Here, `k` is the number of vocabulary entries retained in each compressed probability row, not the number of draft tokens.

- Run conditions: Llama / GSM8K, 46 Mbps, 40 questions, sampling temperature 0.7, and `--no-charge_residual_payload`.
- Mean bytes per round = total edge–cloud bytes divided by the number of target forward passes.

From `notebooks/`, read the [sweep summary CSV](<../archive/sweeps/topk_ksweep_summary.csv>) on CPU:

```python
import pandas as pd
pd.read_csv('../archive/sweeps/topk_ksweep_summary.csv')
```

| Uplink k | Cloud draft acceptance | Edge–cloud bytes per round | Throughput (tokens/s) |
| ---: | ---: | ---: | ---: |
| 128 | 45.04% | 414.8 | 21.55 |
| 1024 | 45.04% | 1883.9 | 21.55 |

The two settings have the same reported cloud draft acceptance. With `k=1024`, each round transfers about 1,469 more bytes, but the two throughput values are identical when rounded to two decimal places.

### Experiment 3: How the draft early-stop threshold affects forward passes at fixed k

Hold `k=128` and compare main-stage early-stop thresholds of 0.4 and 0.8 on the same ten GSM8K questions. In [`per_token` mode](<../src/adapter.py#L118-L131>), drafting stops when the most recent token's predicted rejection probability exceeds the threshold. The target model's verification rule does not change. Set both the initial threshold and the policy override so that the chosen value applies from the first proposal.

The following commands run GPU decoding twice under the [46 Mbps `paper_table5` preset](<../src/protocols.py#L274-L289>). First make sure the base models, acceptance heads, and policy weights are available. From the repository root, set `GPU` to an allocated device and choose a new `RUN_ID`. Neither output directory should already exist.

```sh
for t in 0.4 0.8; do
  CUDA_VISIBLE_DEVICES="${GPU:?Confirm your GPU allocation first}" python -m eval.eval_gsm8k \
    --eval_mode adaptive_tridecoding --protocol paper_table5 --eval_data_num 10 \
    --little_model llama-68m --draft_model tiny-llama-1.1b --target_model llama-2-13b \
    --use_rl_adapter --disable_rl_update --gamma1 16 --gamma2 16 \
    --transfer_top_k 128 --rl_force_topk 128 --arp_stop_mode per_token \
    --draft_target_threshold "$t" --rl_force_threshold "$t" \
    -e "${RUN_ID:?Set a new run name first}-k128-t$t" || break
done
```

Read `adaptive_tridecoding_gsm8k_metrics.json` in each of `exp/${RUN_ID}-k128-t0.4/` and `exp/${RUN_ID}-k128-t0.8/`. Compare `target_forward_times` and `throughput`.

To sweep top-k with these commands instead, hold both threshold parameters fixed, change `--transfer_top_k` and `--rl_force_topk` together, and use a distinct output name for each setting.

> This ten-question experiment uses greedy decoding. Its results are not directly comparable to the 40-question sweep at temperature 0.7 in Experiment 2.
