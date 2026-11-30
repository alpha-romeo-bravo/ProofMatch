"""Every suite that can make a live call draws on the run's one budget."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from proofmatch.adapters.llm.fake import FakeLLMProvider
from proofmatch_evals import cli, providers, stack
from proofmatch_evals.cli import RunRequest
from proofmatch_evals.providers import CallBudget, MissTracker

#: How each suite that can go live gets its model: behind ``stack.metered``, in a stack opened by
#: ``stack.open``, or both.
WAYS = {
    "mutations": {"metered"},
    "intent": {"metered"},
    "judge": {"metered"},
    "fairness": {"metered"},
    "injection": {"metered", "open"},
    "scenarios": {"open"},
    "followup": {"open"},
    "variants": {"open"},
}


def test_every_suite_that_can_go_live_is_covered() -> None:
    assert set(WAYS) == {name for name, suite in cli.SUITES.items() if suite.live}


@pytest.mark.parametrize("name", list(WAYS))
def test_a_suite_hands_the_run_budget_to_whatever_gives_it_a_model(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, list[Any]] = {"metered": [], "open": []}

    @asynccontextmanager
    async def metered(mode: Any, tracker: Any, **kwargs: Any) -> AsyncIterator[Any]:
        seen["metered"].append(kwargs.get("budget"))
        raise stack.StackUnavailable("stopped here")
        yield tracker  # pragma: no cover

    @asynccontextmanager
    async def opened(mode: Any, **kwargs: Any) -> AsyncIterator[Any]:
        seen["open"].append(kwargs.get("budget"))
        raise stack.StackUnavailable("stopped here")
        yield None  # pragma: no cover

    def fake_build(mode: Any, folder: Path, **kwargs: Any) -> MissTracker:
        return MissTracker(FakeLLMProvider({}))

    # Neither the real database nor the real model is reached, and no settings are read: the
    # providers, the model ids, the metering and the stack are all replaced.
    monkeypatch.setattr(providers, "build", fake_build)
    monkeypatch.setattr(providers, "model_ids", lambda: providers.ModelIds("model-a", "model-b"))
    monkeypatch.setattr(stack, "metered", metered)
    monkeypatch.setattr(stack, "open", opened)
    budget = CallBudget(1)
    request = RunRequest(
        mode="live",
        planned_calls=1,
        datasets_dir=cli.DATASETS_DIR,
        cassettes_dir=tmp_path,
        budget=budget,
    )

    cli.SUITES[name].run(request)

    for way in WAYS[name]:
        assert seen[way], f"{name} never asked {way}"
        assert all(item is budget for item in seen[way])
