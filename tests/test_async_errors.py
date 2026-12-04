import asyncio

import pytest
from test_async_loop import AsyncAdapter
from test_parallel_valset_eval import ImprovingAdapter

from async_gepa import optimize
from async_gepa.core.callbacks import GEPACallback
from async_gepa.core.engine import AsyncGEPAEngine
from async_gepa.strategies.proposal_sampling import PxNSampling
from async_gepa.strategies.proposal_selection import AllImprovements
from async_gepa.strategies.scheduling import ContinuousRollouts


class Events(GEPACallback):
    def __init__(self):
        self.errors = []
        self.ended = []

    def on_error(self, event):
        self.errors.append(event)

    def on_iteration_end(self, event):
        self.ended.append(event["iteration"])


def run(events, **kwargs):
    return optimize(
        seed_candidate={"system_prompt": "s"},
        trainset=[{"split": "train"} for _ in range(8)],
        valset=[{"split": "val"} for _ in range(4)],
        reflection_lm=None,
        callbacks=[events],
        max_metric_calls=80,
        **kwargs,
    )


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("raise_on_exception", [False, True])
def test_selector_failure_matches_gepa(asynchronous, raise_on_exception):
    class FailOnce:
        failed = False

        def select(self, proposals, state, acceptance_criterion):
            if not self.failed:
                self.failed = True
                raise RuntimeError("selection failed")
            return AllImprovements().select(proposals, state, acceptance_criterion)

    events = Events()
    kwargs = {
        "adapter": AsyncAdapter() if asynchronous else ImprovingAdapter(),
        "sampling_strategy": PxNSampling(2, 2),
        "selection_strategy": FailOnce(),
        "raise_on_exception": raise_on_exception,
    }
    if asynchronous:
        kwargs["scheduler"] = ContinuousRollouts(max_in_flight_proposals=1)
    if raise_on_exception:
        with pytest.raises(RuntimeError, match="selection failed"):
            run(events, **kwargs)
    else:
        assert len(run(events, **kwargs).candidates) > 1
    assert len(events.errors) == 1
    assert events.errors[0]["will_continue"] is (not raise_on_exception)
    assert events.errors[0]["iteration"] in events.ended
    assert len(events.ended) == len(set(events.ended))


@pytest.mark.parametrize("progress", [False, True])
@pytest.mark.parametrize("raise_on_exception", [False, True])
def test_merge_failure_obeys_gepa_policy(monkeypatch, progress, raise_on_exception):
    calls = []

    async def merge(self, state, trace):
        calls.append(trace["i"])
        if len(calls) == 1:
            if progress:
                await self.invoke_batch_evaluate([(state.program_candidates[0], [{"split": "train"}])])
                state.total_num_evals += 1
            raise RuntimeError("merge failed")
        return None

    monkeypatch.setattr(AsyncGEPAEngine, "_run_merge_attempt", merge)
    events = Events()
    kwargs = {
        "adapter": AsyncAdapter(),
        "use_merge": True,
        "raise_on_exception": raise_on_exception,
        "scheduler": ContinuousRollouts(max_in_flight_proposals=1),
    }
    if raise_on_exception or not progress:
        with pytest.raises(RuntimeError, match="merge failed"):
            run(events, **kwargs)
    else:
        run(events, **kwargs)
        assert len(calls) > 1
    assert len(events.errors) == 1
    assert events.errors[0]["will_continue"] is (progress and not raise_on_exception)
    assert events.errors[0]["iteration"] in events.ended


@pytest.mark.parametrize("limit", [1, 2, 8])
def test_failed_group_discards_siblings_but_other_groups_continue(monkeypatch, limit):
    from async_gepa.proposer.reflective_mutation.reflective_mutation import AsyncReflectiveMutationProposer

    original = AsyncReflectiveMutationProposer.propose
    started = []
    cancelled = []
    failed = asyncio.Event()

    async def propose(self, state, *, tasks, proposal_trace, parent_evaluations):
        iteration = proposal_trace["i"]
        started.append(iteration)
        if iteration == 0:
            if started.count(0) == 1:
                # complete real parent/rewrite evaluations before failing.
                await original(
                    self, state, tasks=tasks, proposal_trace=proposal_trace, parent_evaluations=parent_evaluations
                )
                failed.set()
                raise RuntimeError("proposal failed")
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.append(iteration)
                raise
        await failed.wait()
        return await original(
            self, state, tasks=tasks, proposal_trace=proposal_trace, parent_evaluations=parent_evaluations
        )

    monkeypatch.setattr(AsyncReflectiveMutationProposer, "propose", propose)
    events = Events()
    result = run(
        events,
        adapter=AsyncAdapter(),
        raise_on_exception=False,
        sampling_strategy=PxNSampling(2, 2),
        scheduler=ContinuousRollouts(max_in_flight_proposals=limit),
    )
    assert len(result.candidates) > 1
    assert len(events.errors) == 1
    assert events.errors[0]["will_continue"] is True
    assert events.ended.count(1) == 1
    assert any(iteration > 0 for iteration in started)
    assert started.count(0) == min(limit, 4)
    assert len(cancelled) == min(limit, 4) - 1


@pytest.mark.parametrize("selection", [AllImprovements(), None])
def test_validation_failure_recovers_and_checkpoints_group(monkeypatch, tmp_path, selection):
    from async_gepa.strategies.proposal_selection import BestImprovement

    original = AsyncGEPAEngine._evaluate_programs_on_valset
    failed = False

    async def evaluate(self, *args, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            raise RuntimeError("validation failed")
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(AsyncGEPAEngine, "_evaluate_programs_on_valset", evaluate)
    events = Events()
    result = run(
        events,
        adapter=AsyncAdapter(),
        raise_on_exception=False,
        sampling_strategy=PxNSampling(2, 2),
        selection_strategy=selection or BestImprovement(),
        run_dir=str(tmp_path),
        scheduler=ContinuousRollouts(max_in_flight_proposals=1),
    )
    from async_gepa.core.state import GEPAState

    restored = GEPAState.load(str(tmp_path))
    assert restored.is_consistent()
    assert restored.program_candidates == result.candidates
    assert len(result.candidates) > 1
    assert len(events.errors) == 1
    assert events.errors[0]["will_continue"] is True
    assert events.ended.count(events.errors[0]["iteration"]) == 1


def test_simultaneous_sibling_failures_report_one_group_error(monkeypatch):
    from async_gepa.proposer.reflective_mutation.reflective_mutation import AsyncReflectiveMutationProposer

    original = AsyncReflectiveMutationProposer.propose

    async def propose(self, state, *, tasks, proposal_trace, parent_evaluations):
        if proposal_trace["i"] == 0:
            # both tasks fail before the scheduler collects either result.
            state.total_num_evals += 1
            raise RuntimeError("proposal failed")
        return await original(
            self, state, tasks=tasks, proposal_trace=proposal_trace, parent_evaluations=parent_evaluations
        )

    monkeypatch.setattr(AsyncReflectiveMutationProposer, "propose", propose)
    events = Events()
    run(
        events,
        adapter=AsyncAdapter(),
        raise_on_exception=False,
        sampling_strategy=PxNSampling(2, 2),
        scheduler=ContinuousRollouts(max_in_flight_proposals=2),
    )
    assert len(events.errors) == 1
    assert events.ended.count(1) == 1
