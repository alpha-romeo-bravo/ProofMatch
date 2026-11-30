"""The fake model provider: a dispatcher with deterministic accounting and injectable faults."""

from collections.abc import Mapping
from typing import Any

import pytest

from proofmatch.adapters.llm.fake import FakeFault, FakeLLMProvider, parse_fake_faults
from proofmatch.application.ports import (
    LLMError,
    LLMRefused,
    LLMUnavailable,
    StructuredRequest,
)
from tests.fakes import make_llm_request

pytestmark = pytest.mark.anyio


def _echo_first_block(request: StructuredRequest) -> Mapping[str, Any]:
    return {"evidence": request.untrusted[0].text[:6]}


async def test_the_responder_for_the_purpose_answers() -> None:
    provider = FakeLLMProvider({"extract": _echo_first_block})
    request = make_llm_request()

    result = await provider.generate(request)

    assert result.data == {"evidence": "I need"}
    assert request.untrusted[0].text.startswith(result.data["evidence"])
    assert result.model == "fake"
    assert result.stop_reason == "complete"


async def test_token_counts_are_deterministic_quarters_of_the_text_length() -> None:
    provider = FakeLLMProvider({"extract": lambda _request: {"a": "b"}})
    request = make_llm_request(system="x" * 40, instructions="y" * 20)
    sent = len(request.system) + len(request.instructions) + len(request.untrusted[0].text)

    first = await provider.generate(request)
    second = await provider.generate(request)

    assert first == second
    assert first.input_tokens == sent // 4
    assert first.output_tokens == len('{"a":"b"}') // 4
    assert first.latency_ms == 0


async def test_a_purpose_without_a_responder_is_unavailable_and_not_retryable() -> None:
    provider = FakeLLMProvider({"extract": _echo_first_block})

    with pytest.raises(LLMUnavailable) as excinfo:
        await provider.generate(make_llm_request(purpose="judge"))

    assert excinfo.value.retryable is False


@pytest.mark.parametrize(
    ("fault", "error", "retryable"),
    [
        ("unavailable", LLMUnavailable, True),
        ("timeout", LLMUnavailable, True),
        ("refused", LLMRefused, None),
    ],
)
async def test_each_injected_fault_raises_the_matching_error(
    fault: FakeFault, error: type[LLMError], retryable: bool | None
) -> None:
    provider = FakeLLMProvider(
        {"extract": _echo_first_block, "explain": _echo_first_block},
        {"extract": fault},
    )

    with pytest.raises(error) as excinfo:
        await provider.generate(make_llm_request())
    if retryable is not None:
        assert isinstance(excinfo.value, LLMUnavailable)
        assert excinfo.value.retryable is retryable

    # A fault is per purpose: the other purposes still answer.
    result = await provider.generate(make_llm_request(purpose="explain"))
    assert result.model == "fake"


def test_an_empty_fault_setting_means_no_faults() -> None:
    assert parse_fake_faults("") == {}
    assert parse_fake_faults("   ") == {}


def test_a_fault_may_name_the_follow_up_purpose() -> None:
    assert parse_fake_faults('{"followup": "unavailable"}') == {"followup": "unavailable"}


def test_faults_parse_from_json() -> None:
    assert parse_fake_faults('{"extract": "unavailable", "judge": "refused"}') == {
        "extract": "unavailable",
        "judge": "refused",
    }


@pytest.mark.parametrize(
    ("raw", "named"),
    [
        ('{"summarise": "unavailable"}', "summarise"),
        ('{"extract": "explode"}', "explode"),
        ("not json", "JSON"),
        ('["extract"]', "object"),
    ],
)
def test_bad_fault_settings_name_what_is_wrong(raw: str, named: str) -> None:
    with pytest.raises(ValueError, match=named):
        parse_fake_faults(raw)
