# /// script
# requires-python = ">=3.12"
# dependencies = ["modal==1.6.3", "datasets==5.1.0"]
# ///
"""Run both schedulers with `uv run benchmarks/mmlu-pro/optimize.py`. Requires Modal and OPENROUTER_API_KEY."""

import asyncio
import json
import os
import subprocess
import threading
from contextlib import contextmanager
from time import monotonic

import modal
from student import ARTIFACTS, URL, Student, image, load_questions, serve_student

# GEPA optimizes this initial system prompt across all MMLU-Pro questions.
INITIAL_SYSTEM_PROMPT = (
    "Answer the multiple-choice question. Briefly explain your reasoning and identify the correct option."
)
REFLECTION_PROMPT_TEMPLATE = """\
You are optimizing the system prompt for a model that answers
multiple-choice questions across a wide range of subjects.

Revise the system prompt to improve accuracy on unseen questions.
Use the examples, model responses and evaluation feedback to diagnose
problems with the current instructions.

The examples represent only a small sample of the task. Identify
underlying mistakes and address them through general instructions
that you expect to improve performance across the larger dataset.
Never include example-specific facts, hints, exceptions, worked
solutions or answer keys.

You may make small edits or substantially rewrite the instructions,
as appropriate. Keep the instructions concise and preserve the
required output format.

Current system prompt:
<curr_param>

Evaluation feedback:
<side_info>

Provide the revised system prompt within ``` blocks.
"""
OPENROUTER = "https://openrouter.ai/api/v1"


class Measurements:
    def __init__(self):
        self.start = monotonic()
        self.evaluations = []
        self.reflections = []
        self.validation = []
        self.gpu = []

    def elapsed(self):
        return monotonic() - self.start

    def on_valset_evaluated(self, event):
        self.validation.append([self.elapsed(), event["average_score"]])

    @contextmanager
    def monitor(self):
        process = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
                "--loop-ms=200",
            ],
            stdout=subprocess.PIPE,
            text=True,
        )

        def sample():
            for line in process.stdout:
                if line.strip().isdigit():
                    self.gpu.append([monotonic(), int(line)])

        reader = threading.Thread(target=sample)
        reader.start()
        try:
            yield
        finally:
            process.terminate()
            process.wait()
            reader.join()


def make_evaluation_batch(rows, capture_traces):
    from async_gepa.core.adapter import EvaluationBatch

    return EvaluationBatch(
        outputs=[r[0] for r in rows],
        scores=[r[1] for r in rows],
        trajectories=[r[2] for r in rows] if capture_traces else None,
    )


class Adapter:
    propose_new_texts = None

    def __init__(self, student, request_loop):
        self.student = student
        self.request_loop = request_loop

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        return {"system": eval_batch.trajectories}

    async def evaluate_candidate(self, batch, candidate, capture_traces):
        rows = await asyncio.gather(*(self.student(row, candidate) for row in batch))
        return make_evaluation_batch(rows, capture_traces)

    def batch_evaluate(self, items, capture_traces=True):
        jobs = [
            self.request_loop.start_task_soon(self.evaluate_candidate, batch, candidate, capture_traces)
            for candidate, batch in items
        ]
        return [job.result() for job in jobs]

    def evaluate(self, batch, candidate, capture_traces=False):
        return self.request_loop.call(self.evaluate_candidate, batch, candidate, capture_traces)


class AsyncAdapter(Adapter):
    async def evaluate(self, batch, candidate, capture_traces=False):
        job = self.request_loop.start_task_soon(self.evaluate_candidate, batch, candidate, capture_traces)
        return await asyncio.wrap_future(job)


class Reflector:
    def __init__(self, client, request_loop, measurements):
        self.client = client
        self.request_loop = request_loop
        self.measurements = measurements

    async def reflect(self, prompt):
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        start = self.measurements.elapsed()
        response = await self.client.chat.completions.create(model="z-ai/glm-5.3-flash", messages=messages)
        self.measurements.reflections.append([start, self.measurements.elapsed()])
        return response.choices[0].message.content or ""

    def __call__(self, prompt):
        return self.request_loop.call(self.reflect, prompt)

    def batch_complete(self, messages):
        jobs = [self.request_loop.start_task_soon(self.reflect, prompt) for prompt in messages]
        return [job.result() for job in jobs]


def benchmark(mode, data, request_loop, student_client, teacher_client):
    from async_gepa import optimize
    from async_gepa.strategies.proposal_sampling import PxNSampling
    from async_gepa.strategies.scheduling import ContinuousRollouts

    measurements = Measurements()
    seed = {"system": INITIAL_SYSTEM_PROMPT}
    student = Student(student_client, measurements)
    reflector = Reflector(teacher_client, request_loop, measurements)
    continuous = mode == "async"
    adapter = AsyncAdapter if continuous else Adapter

    with measurements.monitor():
        measurements.start = monotonic()
        result = optimize(
            seed_candidate=seed,
            trainset=data["train"],
            valset=data["val"],
            adapter=adapter(student, request_loop),
            scheduler=ContinuousRollouts() if continuous else None,
            sampling_strategy=PxNSampling(p=2, n=2),
            reflection_minibatch_size=3,
            max_metric_calls=1_000,
            reflection_lm=reflector,
            reflection_prompt_template=REFLECTION_PROMPT_TEMPLATE,
            callbacks=[measurements],
            seed=0,
        )
        seconds = measurements.elapsed()
    evaluations = sorted(measurements.evaluations, key=lambda row: row[1])
    best = result.candidates[result.best_idx]
    return {
        "seconds": seconds,
        "selected_prompt": best["system"],
        "metric_calls": result.total_metric_calls,
        "evaluations": evaluations,
        "reflections": sorted(measurements.reflections),
        "gpu": [[t - measurements.start, u] for t, u in measurements.gpu if 0 <= t - measurements.start <= seconds],
        "validation": measurements.validation,
    }


app = modal.App("mmlu-pro-scheduling")
secret = modal.Secret.from_dict({"OPENROUTER_API_KEY": os.getenv("OPENROUTER_API_KEY", "")})


@app.function(
    image=image.add_local_python_source("student"),
    gpu="L40S",
    cpu=4,
    memory=16384,
    timeout=3600,
    scaledown_window=2,
    secrets=[secret],
)
def run(mode, data):
    from anyio.from_thread import start_blocking_portal
    from openai import AsyncOpenAI

    key = os.environ.pop("OPENROUTER_API_KEY")
    with (
        serve_student(),
        start_blocking_portal() as request_loop,
        request_loop.wrap_async_context_manager(
            AsyncOpenAI(base_url=URL + "/v1", api_key="EMPTY", timeout=300)
        ) as student,
        request_loop.wrap_async_context_manager(
            AsyncOpenAI(base_url=OPENROUTER, api_key=key, timeout=150, max_retries=1)
        ) as teacher,
    ):
        return mode, benchmark(mode, data, request_loop, student, teacher)


def main():
    data = load_questions("train", "val")
    with app.run():
        for mode, results in run.map(["batched", "async"], kwargs={"data": data}, order_outputs=False):
            (ARTIFACTS / f"{mode}.json").write_text(json.dumps(results) + "\n")
            print(mode, results["metric_calls"], results["seconds"])


if __name__ == "__main__":
    main()
