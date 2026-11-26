"""Run lifecycle: states and the single table of legal transitions."""

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType


class RunStatus(StrEnum):
    RECEIVED = "RECEIVED"
    PARSING = "PARSING"
    NEEDS_INPUT = "NEEDS_INPUT"
    QUOTING = "QUOTING"
    RANKING = "RANKING"
    EXPLAINING = "EXPLAINING"
    VERIFYING = "VERIFYING"
    COMPLETED = "COMPLETED"
    COMPLETED_DEGRADED = "COMPLETED_DEGRADED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


_S = RunStatus

_TERMINAL: frozenset[RunStatus] = frozenset(
    {_S.COMPLETED, _S.COMPLETED_DEGRADED, _S.FAILED, _S.CANCELLED}
)

_FORWARD: dict[RunStatus, frozenset[RunStatus]] = {
    _S.RECEIVED: frozenset({_S.PARSING}),
    _S.PARSING: frozenset({_S.NEEDS_INPUT, _S.QUOTING}),
    _S.NEEDS_INPUT: frozenset({_S.PARSING}),
    _S.QUOTING: frozenset({_S.RANKING, _S.COMPLETED, _S.COMPLETED_DEGRADED}),
    _S.RANKING: frozenset({_S.EXPLAINING, _S.COMPLETED, _S.COMPLETED_DEGRADED}),
    _S.EXPLAINING: frozenset({_S.VERIFYING, _S.COMPLETED_DEGRADED}),
    _S.VERIFYING: frozenset({_S.EXPLAINING, _S.COMPLETED, _S.COMPLETED_DEGRADED}),
}

TRANSITIONS: Mapping[RunStatus, frozenset[RunStatus]] = MappingProxyType(
    {
        status: (
            frozenset()
            if status in _TERMINAL
            else _FORWARD.get(status, frozenset()) | {_S.FAILED, _S.CANCELLED}
        )
        for status in RunStatus
    }
)


class IllegalTransition(Exception):
    def __init__(self, current: RunStatus, target: RunStatus) -> None:
        super().__init__(f"illegal run transition {current.value} -> {target.value}")
        self.current = current
        self.target = target


def is_terminal(status: RunStatus) -> bool:
    return status in _TERMINAL


def transition(current: RunStatus, target: RunStatus) -> RunStatus:
    if target not in TRANSITIONS[current]:
        raise IllegalTransition(current, target)
    return target
