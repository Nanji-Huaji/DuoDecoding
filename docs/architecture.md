# Repository Structure and Experiment Guide

The paper’s main table (Table V) compares five decoding methods at a nominal **20 Mbps edge–cloud bandwidth**, with the device–edge link fixed at 563 Mbps. Within each model family and benchmark, the methods use the same target model and questions. Model inference runs on a GPU; the network simulator computes transfer time from the messages and link conditions. The reported throughput includes computation, communication, and cloud queuing.

## From Configuration to Metrics

### Derivation of the 45 Main Table Entries

Table V covers three model families (Llama, Qwen1.5, and Qwen3) and three benchmarks (MT-Bench, GSM8K, and HumanEval). Each task uses 80 questions with a generation limit of 128 new tokens per turn. MT-Bench has two turns per question, so its 80 questions yield 160 generations. The 45 entries come from two kinds of run:

| Method | How the 20 Mbps result is obtained | Entries |
| --- | --- | ---: |
| DSD, TK-SLT, DSSD, CUHLM | Replay the 46 Mbps GPU run’s per-round WAN byte counts on CPU at 20 Mbps. In these configurations the decoding policy does not depend on bandwidth, so the generated tokens, computation time, and target forward counts stay unchanged. Table V uses `gamma=3` for DSD. | 36 |
| CEE-SD | Decode again under the simulated 20 Mbps link, using one RTX A6000 per configuration. The policy weights are frozen, but the controller observes bandwidth when choosing the compression width and draft early-stop threshold. Replaying its old messages would miss changes in the draft itself. | 9 |

### Recomputing a Single Entry via Script: Llama / GSM8K / DSD

Run the commands below from the repository root with the project environment active and the [network trace submodule](<../.gitmodules#L4-L6>) initialized. The paper’s source records, verified CSV, and 20 Mbps dispatcher are in a separate archive under `experiments/paper_dispatch/`, not in a standard Git clone. Without that archive, follow the [Single-Configuration Run Guide](<experiments.md>) to generate your own DSD record and substitute its metrics path below. That reproduces the procedure, not necessarily the paper’s timings.

```bash
ARCH=experiments/paper_dispatch
DSD="$ARCH/20261122-1706/runs/s06-perf/cells/31422e0d67f784c2/dist_spec_gsm8k_metrics.json"
COMM_TRACE='' python scripts/rebill.py "$DSD" --bandwidth 20 --floor 2 \
  --bw-model fluid --round-trip per_round --ntt-ms 50 --batch-delay-ms 50
```

The [replay script](<../scripts/rebill.py#L119-L148>) uses the measured `static` trace: the rate varies over time even though the nominal bandwidth is 20 Mbps. It keeps the byte counts and replaces the communication and queue terms in the recorded protocol time. Communication rises from **450.8 s to 686.3 s**; throughput falls from **11.135 to 8.865 tokens/s** in the script’s output. Table V rounds the underlying `8.864882…` directly to two decimals: **8.86**. No tokens are regenerated.

For CEE-SD, the archived dispatcher sent nine configurations to `eval.worker`. Each run has a configuration manifest, per-question JSONL output, metrics, and a summary. With the archive in place, preview the nine run IDs grouped by GPU without launching inference:

```bash
W20=experiments/paper_dispatch/wan20-ceesd-n80
python -B "$W20/ops/execute_authorized.py" --preview
```

The dispatcher’s execution path is pinned to the original worktrees, interpreter, checkpoints, and GPU assignments. In the [standard staged runner](<../src/experiments/matrix.py#L224-L231>), `main46` means the 46 Mbps reference run; there is no `main20` stage.

### Reading the 20 Mbps Main Table via Notebook

Open the [breakdown notebook](<../notebooks/table_generator_ver2.ipynb>) from the repository root. The Python paths below assume the kernel’s working directory is `notebooks/`.

```bash
jupyter notebook notebooks/table_generator_ver2.ipynb
```

Insert a code cell at the top and run it to read the verified 45-entry CSV. Change `family` or `task` to inspect another subset. Use this CSV for Table V: the [legacy main-table notebook](<../notebooks/main_table.ipynb>) instead picks the last matching summary filename in an older results directory and omits TK-SLT.

```python
from pathlib import Path
import pandas as pd

w20 = Path("../experiments/paper_dispatch/wan20-ceesd-n80")
table = pd.read_csv(w20 / "analysis/verified-75e77b1666b4105c/primary-five-metrics.csv")
rows = table.query("wan_mbps == 20 and family == 'llama' and task == 'gsm8k'")
rows[["method", "thr", "cost", "racce", "tcomm", "fwd"]].round(2)
```

**Llama / GSM8K, 20 Mbps, 80 questions:**

| Method | Throughput (tokens/s) | Est. cloud verification cost (USD/80 questions) | Cloud draft acceptance (%) | Communication (ms/generated token) | Cloud forward calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| DSD | 8.86 | 0.15 | 42.06 | 67.02 | 4566 |
| DSSD | 20.55 | 0.07 | 48.94 | 17.15 | 2134 |
| TK-SLT | 15.39 | 0.14 | 21.01 | 20.53 | 3900 |
| CUHLM | 6.95 | 0.32 | — | 47.54 | 9718 |
| CEE-SD | 24.01 | 0.08 | 57.18 | 11.28 | 2191 |

CEE-SD’s throughput is 16.8% higher than that of the fastest baseline, DSSD, despite slightly more cloud forward calls (2,191 vs. 2,134). The dollar column estimates the cost of those calls from calibrated forward times; it is not a GPU rental bill. Communication time per token includes all simulated links but excludes queuing.

Cloud draft acceptance is `100 × draft_accepted_tokens / draft_generated_tokens`, not GSM8K answer accuracy. [CUHLM](<../src/baselines/cuhlm.py#L217-L306>) verifies uncertain proposals at the cloud but can finalize others locally. Its accepted-token counter includes both, so Table V reports `—` rather than a cloud acceptance rate or zero.

To check CEE-SD’s **24.01 tokens/s**, replace the final `main()` call in the breakdown notebook’s original code cell with this call, then run that cell:

```python
main(w20 / "remote/runs/w20-llama-gsm8k/summary.json")
```

This reads the single successful run and writes `experiment_results_table.md` in the kernel’s working directory. If you supply another summary, check its entries’ `status` first: `main()` does not filter failures. Here, 10,240 generated tokens divided by 426.54 s gives 24.01 tokens/s. That `wall_time` already includes 201.46 s of computation, 115.53 s of simulated communication, and 109.55 s of queuing; do not add the delays again.

## Core Modules and Code Entry Points

| Modification target | Code entry point | How to check a change |
| --- | --- | --- |
| Prompt loading and generation | [`Gsm8kTask`](<../eval/eval_gsm8k.py#L73-L123>) loads questions and formats prompts; its `run` method calls [`EvaluationRun.generate`](<../eval/runner.py#L43-L68>) to run the selected decoding method. | Compare `question`, `gen_ids`, and `new_tokens` in the [per-question GSM8K output](<../eval/eval_gsm8k.py#L172-L189>). |
| CEE-SD adaptive decoding policy | [`CeeSdMixin.adaptive_tridecoding`](<../src/baselines/cee.py#L139-L178>) and the [main-stage policy decision](<../src/baselines/cee.py#L864-L909>). | Rerun decoding at the target bandwidth. Old messages cannot tell you which drafts a changed policy would generate. |
| Baseline communication and throughput | [`CommunicationSimulator`](<../src/communication.py#L98-L147>) models transfers; [`rebill_artifact`](<../scripts/rebill.py#L119-L148>) replays fixed-policy records; [`Evaluation.eval`](<../eval/runner.py#L119-L136>) aggregates direct runs. | Check `comm_trace_edge_cloud` in the metrics JSON for per-round bytes. Compute throughput as total generated tokens divided by total protocol time; do not average per-question speeds. |

## Policy Analysis Experiments

These three experiments examine CEE-SD’s policy and are separate from the 20 Mbps main table. The first two can be read from archived data on CPU.

**Entropy and Policy Selection.** Fetch the [historical Llama main-agent replay buffer](<../archive/checkpoints_llama/rl_adapter_main.pth.buffer>) with Git LFS; only open trusted pickle files. Run the [entropy notebook](<../notebooks/plot_figure4_entropy_strategy_redesign.ipynb>) from `notebooks/`, set `candidate_paths = [Path('../archive/checkpoints_llama/rl_adapter_main.pth.buffer')]`, and stop at `summary`. It reports the observation count, mean top-k, and mean threshold per entropy bin. All 1,537 stored entropy features equal 1.0, the clipping limit. The notebook rescales them to 10.0, so only `(8, 10]` is populated and this buffer cannot show a cross-bin trend. If no nonempty buffer is found, the notebook prints `Using deterministic demo data`; an unexpanded LFS pointer instead causes a load error.

**Fixed Uplink Top-k.** The [sweep script](<../scripts/k_sweep.sh#L11-L45>) sets the main policy’s early-stop threshold to 0.8 and varies `--rl_force_topk`. Here `k` is the number of vocabulary entries retained per compressed probability row, not the number of tokens sent in a round. From `notebooks/`, use `pd.read_csv('../archive/sweeps/topk_ksweep_summary.csv')` to see [all 11 settings](<../archive/sweeps/topk_ksweep_summary.csv>). Two Llama / GSM8K rows are shown below (46 Mbps, 40 questions, temperature 0.7, `--no-charge_residual_payload`). Bytes/round is total edge–cloud bytes divided by target forward calls.

| Uplink k | Cloud draft acceptance | Edge–cloud bytes/round | Throughput (tokens/s) |
| ---: | ---: | ---: | ---: |
| 128 | 45.04% | 414.8 | 21.55 |
| 1024 | 45.04% | 1883.9 | 21.55 |

**Confidence Threshold.** Hold `k=128` fixed and compare two main-stage early-stop thresholds on the same 10 GSM8K questions. In [`per_token` mode](<../src/adapter.py#L118-L131>), drafting stops when the latest token’s predicted rejection probability exceeds the threshold; the target’s verification rule does not change. Set both the initial values and the policy overrides so the settings apply from the first proposal. With the models, acceptance heads, and policy checkpoints in place, run from the repository root using an allocated `GPU` and an unused `RUN_ID`. This runs two GPU decodes under the [46 Mbps preset](<../src/protocols.py#L274-L287>):

```bash
for t in 0.4 0.8; do
  CUDA_VISIBLE_DEVICES="${GPU:?Specify an allocated GPU ID}" python -m eval.eval_gsm8k \
    --eval_mode adaptive_tridecoding --protocol paper_table5 --eval_data_num 10 \
    --little_model llama-68m --draft_model tiny-llama-1.1b --target_model llama-2-13b \
    --use_rl_adapter --disable_rl_update --gamma1 16 --gamma2 16 \
    --transfer_top_k 128 --rl_force_topk 128 --arp_stop_mode per_token \
    --draft_target_threshold "$t" --rl_force_threshold "$t" \
    -e "${RUN_ID:?Set an unused run ID}-k128-t$t" || break
done
```

Compare `target_forward_times` and `throughput` in `adaptive_tridecoding_gsm8k_metrics.json` under `exp/${RUN_ID}-k128-t0.4/` and `exp/${RUN_ID}-k128-t0.8/`. To sweep top-k with this setup instead, hold both threshold flags constant and vary both top-k flags and the output name. The 10-question test uses greedy decoding; it does not reproduce the 40-question sweep above.
