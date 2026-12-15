# /// script
# requires-python = ">=3.12"
# dependencies = ["modal==1.6.3", "datasets==5.1.0"]
# ///
"""Evaluate both selected prompts ten times on the held-out MMLU-Pro questions."""

import asyncio
import json
from statistics import fmean

import modal
from student import ARTIFACTS, URL, Student, image, load_questions, serve_student

app = modal.App("mmlu-pro-test")


@app.function(
    image=image.add_local_python_source("student"), gpu="L40S", cpu=4, memory=16384, timeout=1500, scaledown_window=2
)
async def evaluate(questions, prompts):
    from openai import AsyncOpenAI

    results = {"batched": [], "async": []}
    with serve_student():
        async with AsyncOpenAI(base_url=URL + "/v1", api_key="EMPTY", timeout=300) as client:
            student = Student(client)
            for seed in range(1, 11):
                # Alternate which prompt runs first on the shared server.
                modes = ("batched", "async") if seed % 2 else ("async", "batched")
                for mode in modes:
                    candidate = {"system": prompts[mode]}
                    rows = await asyncio.gather(*(student(q, candidate, seed=seed) for q in questions))
                    scores = [int(score) for _, score, _ in rows]
                    results[mode].append({"seed": seed, "accuracy": fmean(scores), "scores": scores})
    return results


def main():
    questions = load_questions("test")["test"]
    prompts = {
        mode: json.loads((ARTIFACTS / f"{mode}.json").read_text())["selected_prompt"] for mode in ("batched", "async")
    }
    with app.run():
        results = evaluate.remote(questions, prompts)
    (ARTIFACTS / "test.json").write_text(json.dumps(results) + "\n")


if __name__ == "__main__":
    main()
