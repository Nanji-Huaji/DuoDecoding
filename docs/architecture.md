# Repository Architecture: From Evaluation Entry Points to Decoding Methods

DuoDecoding runs language models on GPUs to generate and verify tokens. A built-in network simulator computes the time to transfer messages between device, edge, and cloud. These are logical protocol roles: the models can share a single GPU if they fit, or run across multiple GPUs on one node. No physical network between the three tiers is required.

Single-task entry points and batch runners share an evaluator. Task modules load samples, construct prompts, and interpret answers. Decoding methods decide who drafts, who verifies, and what each tier sends. The evaluator provides the interface for writing per-sample records and aggregates decoding metrics across the run.

![Repository architecture: single-task and batch entry points share an evaluator and decoding methods](assets/repository-architecture.svg)

## Directory Layout

| Directory | Responsibility |
| --- | --- |
| [`eval/`](../eval/) | Task modules handle sample loading, prompt construction, and answer parsing. The shared evaluator manages each run, writes the records supplied by the task, and aggregates metrics. |
| [`src/`](../src/), [`src/baselines/`](../src/baselines/) | Core decoding loops, model loading and KV cache management, adaptive policies, and communication simulation. `baselines/` contains both reference methods such as DSD and DSSD and the CEE-SD implementation. |
| [`src/experiments/`](../src/experiments/) | Batch orchestration **source code**. The [experiment matrix](../src/experiments/matrix.py) defines configurations; the [staged runner](../src/experiments/paper_rerun.py) records their inputs and assigns them to workers that use the same decoding implementations as single-task runs. |
| [`configs/`](../configs/), [`data/`](../data/) | `configs/` stores model aliases, path mappings, and forward-pass cost calibrations. `data/` holds local task files such as MT-Bench and the [bandwidth trace submodule](../.gitmodules#L4-L6). The [task data loader](../eval/data.py#L16-L44) reads GSM8K through Hugging Face Datasets. |
| `models/`, [`checkpoints/`](../checkpoints/) | `models/` is a conventional location for local base models. The [checkpoint manifest](../checkpoints/manifest.json) indexes RL policy weights and acceptance heads; the heads normally live in the [SpecDec++ submodule](../.gitmodules#L1-L3). The manifest is tracked in Git; the weights needed for inference are obtained separately. |
| [`scripts/`](../scripts/), [`cmds/`](../cmds/), [`tools/`](../tools/), [`test/`](../test/) | `scripts/` and `cmds/` contain sweep and training scripts. `tools/` provides utilities for managing checkpoints and validating runs. `test/` holds regression tests for decoding, caching, and communication behavior. |
| [`notebooks/`](../notebooks/), [`figures/`](../figures/) | Notebooks analyze experiment outputs and generate summary tables. `figures/` stores rendered plots and plotting scripts. |
| [`docs/`](./), [`archive/`](../archive/) | `docs/` contains the current guides; [`docs/internals/`](internals/) explains implementation details. `archive/` preserves historical documentation, policy checkpoints, and sweep records, not the outputs of a new run. |

Runtime artifacts are separate from the orchestration source. A single-task run with a relative run name [writes under `exp/<run-name>/`](../src/utils.py#L1348-L1349). When executed, the [staged runner](../src/experiments/paper_rerun.py#L368-L430) creates a fresh `experiments/paper_reruns/<run-id>/`. Its `manifest.json` records input metadata and GPU assignments, `cells/` holds per-configuration records and metrics, `logs/` contains worker logs, and `summary.json` records each configuration's status as it finishes.

## Runtime View: Anatomy of an Evaluation Run

![Runtime view: one GSM8K evaluation with CEE-SD, from model setup to per-sample records and run metrics](assets/evaluation-runtime.svg)

Read the left side from top to bottom: one configuration starts an evaluation, the task calls the generation interface for each sample, and CEE-SD repeats drafting and verification until generation stops. The right side shows what survives each boundary: a worker can reuse compatible model weights across evaluations, metric counters belong to one evaluation, and sequence state belongs to one sample.

Whether started from a single-task CLI or dispatched to [`eval.worker`](../eval/worker.py#L77-L106), the run enters [`Evaluation.eval`](../eval/runner.py#L94-L118). For GSM8K, [`Gsm8kTask`](../eval/eval_gsm8k.py#L73-L123) loads questions and formats prompts. Its [task loop](../eval/eval_gsm8k.py#L147-L189) encodes each prompt into `input_ids` and calls [`EvaluationRun.generate`](../eval/runner.py#L43-L68). When the run is initialized, the [method registry](../src/register.py#L41-L56) binds the decoding function selected by `eval_mode`. The same task can therefore use two-model DSD or three-model CEE-SD without changing its prompt or scoring code. See the [Modes Inventory](modes_inventory.md) for registered names and implementations.

In DSD, Draft proposes tokens and Target verifies them. [CEE-SD](../src/baselines/cee.py#L265-L366) adds an inner stage: the device-side Little model drafts, and the edge-side Draft model verifies that draft and extends the resulting prefix. Tokens accepted by Draft are still candidates. The cloud-side Target verifies the combined proposal before the decoder [commits the accepted prefix and appends the next token](../src/baselines/cee.py#L408-L460).

When enabled, the [main-stage policy](../src/baselines/cee.py#L864-L909) uses link conditions and draft statistics to choose a compression width (`top-k`) and a draft early-stop threshold. Here `top-k` counts vocabulary entries retained per compressed probability row, **not** the number of draft tokens. The threshold can shorten subsequent drafts; it does not decide which tokens Target accepts. See [One Decoding Round](internals/decoding.md) for how verification retains a prefix and chooses the next token.

## State Lifecycles and Throughput Accounting

When a worker processes consecutive configurations, [`ModelStore.new_decoder`](../eval/decoder.py#L81-L116) creates a fresh decoder even if it can reuse the resident language-model weights. If the load settings change, it releases the old set before loading another. The KV cache has a shorter lifetime: within a sample, a rejection rolls the cache back to the retained prefix; at the start of a new sample, sequence state is cleared. A captured CUDA Graph and its preallocated buffers can be reused without carrying tokens from one sample into the next. See [Model and Cache Runtime](internals/model-runtime.md).

The decoding method chooses the message payload and link. [`CommunicationSimulator`](../src/communication.py#L395-L406) accounts for payload size, bandwidth, and round-trip latency according to the configured mode. With `per_round`, it sums the bytes on each link and charges one round trip per link with a nonzero payload when the round is flushed. With `per_transfer`, it charges each transfer separately. See [Communication Timing](internals/communication.md).

After each generation, GSM8K appends a [JSONL record](../eval/eval_gsm8k.py#L163-L189) containing the question, generated token IDs, answer text, and grading result. After the sample loop, the [evaluator writes the run-level metrics JSON](../eval/runner.py#L119-L136). Throughput is `generated_tokens / wall_time`: total generated tokens divided by total protocol time, not the mean of per-prompt speeds. For [CEE-SD](../src/baselines/cee.py#L738-L773), protocol time includes measured decoding time, simulated communication, and modeled queuing. It is not the host stopwatch time for the CLI run. Compare methods under the same workload, hardware, and accounting rules; see the [Experiment Protocol](protocol.md) for those conditions and the [Experiment Guide](experiments.md) for execution and table generation.
