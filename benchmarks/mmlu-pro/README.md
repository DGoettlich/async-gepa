# MMLU-Pro

We compare [batched GEPA](https://arxiv.org/abs/2610.36774) and AsyncGEPA on the same task. Both optimize a single system prompt for answering multiple-choice questions across all subjects. The questions, answer choices and scoring rule stay fixed.

## Setup

Each run starts with the same system prompt.

> Answer the multiple-choice question. Briefly explain your reasoning and identify the correct option.

We split the 70 official [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) validation questions into 35 training questions for reflection and 35 validation questions for selecting prompts. We evaluate both selected prompts on the same 128 questions from the official test set. The optimizer never sees those test results. [splits.json](../../artifacts/mmlu-pro/splits.json) records the question IDs in order.

| Setting | Both runs |
|---|---|
| Student | Qwen/Qwen3-4B served by vLLM 0.35.0, thinking off |
| Context / maximum response | 8,192 / 2,048 tokens |
| Reflector | GLM-5.3-Flash via OpenRouter |
| Hardware | Separate Modal workers, one NVIDIA L40S each |
| Package | `async-gepa==0.1.0a2` |
| Proposal sampling | Two parent selections, two proposals per selection |
| Reflection minibatch | Three training questions |
| Budget | 1,000 student evaluations per scheduler |

Each correct response earns one point. The response must end with `Answer: <letter>`. The reflector sees the training questions, generated responses and correct answers. We ask it to address the underlying mistakes with general instructions and exclude question-specific facts, worked solutions and answer keys.

Batched GEPA waits for the proposals in a batch to finish each stage together. AsyncGEPA uses `ContinuousRollouts()` so that ready proposals can advance while others wait for reflection.

## Results

<p align="center">
  <img src="../../artifacts/mmlu-pro/pareto.png" alt="Test accuracy versus full optimization time" width="49%">
  <img src="../../artifacts/mmlu-pro/speed.png" alt="Time to 1,000 evaluations" width="49%">
</p>

| | Batched GEPA | AsyncGEPA |
|---|---:|---:|
| Time to 1,000 evaluations | 21m 19s | 3m 56s |
| Full optimization time | 22m 12s | 4m 53s |
| Completed evaluations | 1,017 | 1,152 |
| Reflections | 73 | 65 |
| Validation accuracy | 20/35 → 25/35 | 21/35 → 27/35 |
| Test accuracy | 61.95 ± 2.15% | 61.17 ± 2.15% |

The shaded region in the left plot marks runs that would finish sooner and score higher than batched GEPA. Full optimization time includes work already underway when the budget was reached. It excludes server startup and testing. The recorded runs included a preliminary test pass before timing started, which warmed up the server. The current optimization script skips that pass.

<p align="center">
  <img src="../../artifacts/mmlu-pro/gpu.png" alt="GPU utilization during evaluation and reflection" width="49%">
  <img src="../../artifacts/mmlu-pro/reflection-wait.png" alt="Fraction of optimization time spent waiting for reflection or busy" width="49%">
</p>

Both GPU plots cover the full optimization. We sample GPU utilization every 200 ms with `nvidia-smi`. Yellow shading marks periods with at least one reflection request in flight. Each dashed line marks when the other scheduler finished optimization.

We estimate time from the nearest GPU sample. Any utilization above zero counts as busy. At zero utilization, only time overlapping a reflection request counts as waiting for reflection. Concurrent requests count once. Idle time outside reflection remains uncolored.

Batched GEPA spent about 13m 01s (58.7%) idle during reflection. AsyncGEPA spent about 8s (2.8%) idle during reflection. The two runs also took different paths through the search, so this accounts for only part of the runtime difference.

<p align="center">
  <img src="../../artifacts/mmlu-pro/validation.png" alt="Best validation accuracy over the full optimization" width="49%">
  <img src="../../artifacts/mmlu-pro/test.png" alt="Mean held-out accuracy with one standard deviation" width="49%">
</p>

We ran one optimization per scheduler. We then evaluated each selected prompt ten times on the same 128 questions using a single L40S. The engine seed stayed at 0. Both prompts used the same request seed in each pass, from 1 through 10. We alternated which prompt ran first.

The error bars show one sample standard deviation across test passes. They describe sampling variation for these two prompts. In a separate check, the baseline prompt averaged 61.72% over the same ten seeds. Neither selected prompt showed a clear improvement over that baseline on the held-out questions.

## Reproduce the figures

From the repository root, run the following command to regenerate all six PNGs from [batched.json](../../artifacts/mmlu-pro/batched.json), [async.json](../../artifacts/mmlu-pro/async.json) and [test.json](../../artifacts/mmlu-pro/test.json). The first two files contain the selected prompts. The third records each test pass and its per-question scores.

```bash
uv run benchmarks/mmlu-pro/plot.py
```

## Run the benchmark

Authenticate with Modal and set `OPENROUTER_API_KEY` in your environment. This command starts two paid GPU workers and makes paid reflection requests. It replaces the local measurement files as each run finishes.

```bash
uv run benchmarks/mmlu-pro/optimize.py
```

Evaluate both selected prompts on one paid L40S without calling the reflector. This replaces `test.json`.

```bash
uv run benchmarks/mmlu-pro/test.py
```

Run the plotting command again to visualize the new measurements. The student and optimizer use fixed seeds, but model responses and completion order can vary between runs.
