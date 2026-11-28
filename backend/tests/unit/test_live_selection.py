"""Tests that call the real model service run only when the marker expression asks for them."""

import pytest

from tests.conftest import live_tests_selected


@pytest.mark.parametrize("expression", ["live", "integration and live", "live or integration"])
def test_an_expression_naming_live_selects_live_tests(expression: str) -> None:
    assert live_tests_selected(expression)


@pytest.mark.parametrize("expression", ["", "integration", "not integration", "unit"])
def test_any_other_expression_leaves_live_tests_skipped(expression: str) -> None:
    assert not live_tests_selected(expression)


def test_not_live_never_selects_them() -> None:
    assert not live_tests_selected("integration and not live")
