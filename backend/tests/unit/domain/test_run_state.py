from itertools import product

import pytest
from hypothesis import given
from hypothesis import strategies as st

from proofmatch.domain.run_state import (
    TRANSITIONS,
    IllegalTransition,
    RunStatus,
    is_terminal,
    transition,
)

S = RunStatus

TERMINAL = (S.COMPLETED, S.COMPLETED_DEGRADED, S.FAILED, S.CANCELLED)
NON_TERMINAL = tuple(s for s in RunStatus if s not in TERMINAL)

LISTED: frozenset[tuple[RunStatus, RunStatus]] = frozenset(
    {
        (S.RECEIVED, S.PARSING),
        (S.PARSING, S.NEEDS_INPUT),
        (S.PARSING, S.QUOTING),
        (S.NEEDS_INPUT, S.PARSING),
        (S.QUOTING, S.RANKING),
        (S.QUOTING, S.COMPLETED),
        (S.QUOTING, S.COMPLETED_DEGRADED),
        (S.RANKING, S.EXPLAINING),
        (S.RANKING, S.COMPLETED),
        (S.RANKING, S.COMPLETED_DEGRADED),
        (S.EXPLAINING, S.VERIFYING),
        (S.EXPLAINING, S.COMPLETED_DEGRADED),
        (S.VERIFYING, S.EXPLAINING),
        (S.VERIFYING, S.COMPLETED),
        (S.VERIFYING, S.COMPLETED_DEGRADED),
    }
    | {(state, end) for state in NON_TERMINAL for end in (S.FAILED, S.CANCELLED)}
)

UNLISTED = [pair for pair in product(RunStatus, RunStatus) if pair not in LISTED]


def test_status_values_are_the_state_names() -> None:
    assert [s.value for s in RunStatus] == [s.name for s in RunStatus]
    assert len(RunStatus) == 11


@pytest.mark.parametrize(("current", "target"), sorted(LISTED))
def test_every_listed_transition_is_allowed(current: RunStatus, target: RunStatus) -> None:
    assert transition(current, target) is target


@pytest.mark.parametrize(("current", "target"), UNLISTED)
def test_every_unlisted_transition_raises(current: RunStatus, target: RunStatus) -> None:
    with pytest.raises(IllegalTransition) as excinfo:
        transition(current, target)
    assert excinfo.value.current is current
    assert excinfo.value.target is target
    assert current.value in str(excinfo.value)
    assert target.value in str(excinfo.value)


def test_table_matches_listed_transitions() -> None:
    from_table = {(c, t) for c, targets in TRANSITIONS.items() for t in targets}
    assert from_table == LISTED
    assert set(TRANSITIONS) == set(RunStatus)


@pytest.mark.parametrize("status", TERMINAL)
def test_terminal_states_have_no_exits(status: RunStatus) -> None:
    assert is_terminal(status)
    assert TRANSITIONS[status] == frozenset()
    for target in RunStatus:
        with pytest.raises(IllegalTransition):
            transition(status, target)


@pytest.mark.parametrize("status", NON_TERMINAL)
def test_non_terminal_states_are_not_terminal(status: RunStatus) -> None:
    assert not is_terminal(status)


@pytest.mark.parametrize("status", NON_TERMINAL)
def test_cancel_and_fail_reachable_from_every_non_terminal_state(status: RunStatus) -> None:
    assert transition(status, S.CANCELLED) is S.CANCELLED
    assert transition(status, S.FAILED) is S.FAILED


@given(st.data())
def test_random_walks_end_terminal_or_stay_legal(data: st.DataObject) -> None:
    current = S.RECEIVED
    for _ in range(data.draw(st.integers(min_value=0, max_value=40))):
        allowed = sorted(TRANSITIONS[current])
        if not allowed:
            break
        target = data.draw(st.sampled_from(allowed))
        current = transition(current, target)
        assert current is target
    if is_terminal(current):
        for target in RunStatus:
            with pytest.raises(IllegalTransition):
                transition(current, target)
