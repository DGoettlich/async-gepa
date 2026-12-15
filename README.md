<p align="center">
  <img src="https://raw.githubusercontent.com/DGoettlich/async-gepa/main/assets/async-gepa-logo.png" alt="AsyncGEPA" width="450">
</p>

An experimental fork of [GEPA](https://github.com/gepa-ai/gepa) with continuous asynchronous rollouts.

AsyncGEPA accelerates prompt optimization by overlapping evaluation and reflection. This is particularly useful when the model being optimized runs locally and the reflection model is accessed through an external API.

On MMLU-Pro, AsyncGEPA completed optimization **4.54× faster than batched GEPA** while achieving comparable test accuracy.

<p align="center">
  <img src="https://raw.githubusercontent.com/DGoettlich/async-gepa/main/artifacts/mmlu-pro/pareto.png" alt="Test accuracy versus full optimization time" width="540">
</p>

Both use the same underlying optimization algorithm. The expected benefit of asynchronous scheduling is faster optimization, with no systematic advantage in accuracy.

## Installation

```bash
uv pip install async-gepa
```

## Usage

Enable continuous scheduling with an asynchronous evaluation adapter.

```python
from async_gepa import optimize
from async_gepa.strategies.scheduling import ContinuousRollouts

result = optimize(
    seed_candidate=seed_candidate,
    trainset=trainset,
    valset=valset,
    adapter=adapter,
    reflection_lm=reflection_lm,
    max_metric_calls=1_000,
    scheduler=ContinuousRollouts(
        max_in_flight_proposals=8,
        max_in_flight_rollouts=64,
        max_proposal_age=3,
    ),
)

print(result.best_candidate)
```

The adapter implements `async def evaluate(...)`, retaining GEPA's inputs and result format. Omit `scheduler` and use a synchronous adapter for standard GEPA execution.

See the [practical guide](https://github.com/DGoettlich/async-gepa/blob/main/docs/usage.md) for adapting your evaluator, configuring concurrency and using custom strategies.

## Benchmarks

### MMLU-Pro

In the experiment shown above, we optimized a shared system prompt for Qwen3-4B, served locally through vLLM on an NVIDIA L40S, using GLM-5.3-Flash via OpenRouter for reflection.

Both schedulers started from the same system prompt and used the same questions, models, sampling strategy and budget of 1,000 student evaluations.

| | Batched GEPA | AsyncGEPA |
|---|---:|---:|
| Optimization time | 22m 12s | **4m 53s** |
| Mean GPU utilization | 40.8% | **97.1%** |
| GPU idle during reflection | 58.7% | **2.8%** |
| Test accuracy | 61.95 ± 2.15% | 61.17 ± 2.15% |

Test accuracy is reported as mean ± standard deviation across ten evaluations of each selected prompt on 128 held-out questions, using a seeded engine and seeded requests.

[Experimental setup and reproduction](https://github.com/DGoettlich/async-gepa/tree/main/benchmarks/mmlu-pro) · [Measurements and plots](https://github.com/DGoettlich/async-gepa/tree/main/artifacts/mmlu-pro)

## How it works

GEPA alternates between evaluating candidates and reflecting on their performance to propose improvements. When reflection is handled by an external model, the local GPU can sit idle while waiting for a response.

<p align="center">
  <img src="https://raw.githubusercontent.com/DGoettlich/async-gepa/main/assets/async-gepa-scheduling.png" alt="GEPA, batched GEPA and AsyncGEPA scheduling">
</p>

- **GEPA** advances one proposal at a time.
- **Batched GEPA** processes multiple proposals concurrently but waits for each stage to finish across the batch.
- **AsyncGEPA** lets proposals advance independently as their dependencies finish.

At the heart of AsyncGEPA is a **shared queue of evaluation requests**. Whenever an evaluation finishes, another queued request can immediately take its place, even if it belongs to a different proposal. This allows the GPU to continue evaluating candidates while other proposals await reflection.

### GPU utilization in practice

We can observe this directly in the MMLU-Pro experiment. The yellow intervals indicate when the reflection model was processing requests.

<p align="center">
  <img src="https://raw.githubusercontent.com/DGoettlich/async-gepa/main/artifacts/mmlu-pro/gpu.png" alt="Full GPU utilization traces for batched GEPA and AsyncGEPA, with reflection intervals in yellow" width="540">
</p>

With batched GEPA, GPU utilization repeatedly drops to zero during reflection. With AsyncGEPA, the GPU remains busy throughout most of those intervals.

<p align="center">
  <img src="https://raw.githubusercontent.com/DGoettlich/async-gepa/main/artifacts/mmlu-pro/reflection-wait.png" alt="Share of optimization time with an idle GPU during reflection, 58.7% for batched GEPA and 2.8% for AsyncGEPA" width="540">
</p>

Over the entire optimization, the GPU spent **58.7% of its time idle during reflection** with batched GEPA, compared with **2.8%** with AsyncGEPA.

## Documentation

- [Practical guide](https://github.com/DGoettlich/async-gepa/blob/main/docs/usage.md) — execution modes, adapters, concurrency and custom strategies.
- [API reference](https://github.com/DGoettlich/async-gepa/blob/main/docs/api.md) — asynchronous classes and their differences from GEPA.
- [GEPA documentation](https://gepa.dev/) — optimization concepts and unchanged functionality.
