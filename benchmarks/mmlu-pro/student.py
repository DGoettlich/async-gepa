"""Shared MMLU-Pro questions and student inference."""

import asyncio
import json
import re
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import modal

ARTIFACTS = Path(__file__).resolve().parent.parent.parent / "artifacts/mmlu-pro"
MODEL = "Qwen/Qwen3-4B"
URL = "http://127.0.0.1:8000"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential")
    .pip_install("vllm==0.35.0", "python-dotenv", "async-gepa==0.1.0a2")
)


def load_questions(*splits):
    from datasets import load_dataset

    ids = json.loads((ARTIFACTS / "splits.json").read_text())
    dataset = load_dataset("TIGER-Lab/MMLU-Pro", token=False).select_columns(
        ["question_id", "question", "options", "answer"]
    )
    # train and val share the official validation split. test has its own IDs.
    result = {}
    for name in splits:
        source = dataset["test" if name == "test" else "validation"]
        index = {qid: i for i, qid in enumerate(source["question_id"])}
        result[name] = [source[index[qid]] for qid in ids[name]]
    return result


class Student:
    def __init__(self, client, measurements=None):
        self.client = client
        self.slots = asyncio.Semaphore(64)
        self.measurements = measurements

    async def __call__(self, row, candidate, *, seed=0):
        choices = "\n".join(f"{chr(65 + i)}. {option}" for i, option in enumerate(row["options"]) if option != "N/A")
        question = f"Question:\n{row['question']}\n\nOptions:\n{choices}\n\nEnd your response with: Answer: <letter>"
        async with self.slots:
            if self.measurements is not None:
                start = self.measurements.elapsed()
            response = await self.client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": candidate["system"]},
                    {"role": "user", "content": question},
                ],
                seed=seed,
                max_tokens=2048,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        text = response.choices[0].message.content or ""
        answer = re.search(r"Answer:\s*([A-J])\s*$", text)
        score = float(answer is not None and answer[1] == row["answer"])
        if self.measurements is not None:
            self.measurements.evaluations.append([start, self.measurements.elapsed(), response.usage.completion_tokens])
        feedback = {"Inputs": question, "Generated": text, "Feedback": f"Correct answer: {row['answer']}"}
        return text, score, feedback


@contextmanager
def serve_student():
    import httpx

    process = subprocess.Popen(
        [
            "vllm",
            "serve",
            MODEL,
            "--host",
            "127.0.0.1",
            "--max-model-len",
            "8192",
            "--seed",
            "0",
            "--disable-uvicorn-access-log",
        ]
    )
    try:
        with httpx.Client(timeout=2) as probe:
            while process.poll() is None:
                try:
                    if probe.get(f"{URL}/health").is_success:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(1)
            else:
                raise RuntimeError("vLLM stopped during startup")
        yield
    finally:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
