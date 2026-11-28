"""Choosing the provider from settings."""

from collections.abc import Callable
from pathlib import Path

import pytest

from proofmatch.adapters.llm import build_provider
from proofmatch.adapters.llm.fake import FakeLLMProvider
from proofmatch.adapters.llm.gemini import GeminiProvider
from proofmatch.adapters.llm.replay import ReplayLLMProvider
from proofmatch.application.ports import LLMRefused
from proofmatch.config.settings import Settings
from tests.fakes import make_llm_request

pytestmark = pytest.mark.anyio

SettingsFactory = Callable[..., Settings]


def test_fake_is_the_default(make_settings: SettingsFactory) -> None:
    assert isinstance(build_provider(make_settings()), FakeLLMProvider)


def test_replay_reads_the_cassette_directory(
    make_settings: SettingsFactory, tmp_path: Path
) -> None:
    provider = build_provider(make_settings(llm_provider="replay", llm_cassette_dir=tmp_path))

    assert isinstance(provider, ReplayLLMProvider)


async def test_fake_faults_come_from_settings(make_settings: SettingsFactory) -> None:
    provider = build_provider(make_settings(llm_fake_faults='{"extract": "refused"}'))

    with pytest.raises(LLMRefused):
        await provider.generate(make_llm_request())


def test_bad_fault_settings_stop_the_start(make_settings: SettingsFactory) -> None:
    with pytest.raises(ValueError, match="explode"):
        build_provider(make_settings(llm_fake_faults='{"extract": "explode"}'))


def test_gemini_builds_the_live_provider(make_settings: SettingsFactory) -> None:
    settings = make_settings(llm_provider="gemini", gemini_api_key="test-key-not-real")

    assert isinstance(build_provider(settings), GeminiProvider)


def test_gemini_without_a_key_stops_the_start(make_settings: SettingsFactory) -> None:
    with pytest.raises(ValueError, match="gemini_api_key is required"):
        make_settings(llm_provider="gemini")
