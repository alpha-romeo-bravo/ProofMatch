"""Model providers and the choice between them."""

from proofmatch.adapters.llm.fake import FakeLLMProvider, parse_fake_faults
from proofmatch.adapters.llm.replay import ReplayLLMProvider
from proofmatch.application.ports import LLMProvider
from proofmatch.config.settings import Settings

__all__ = ["build_provider"]


def build_provider(settings: Settings) -> LLMProvider:
    """The provider the settings name, before any spend guard is put around it."""
    if settings.llm_provider == "fake":
        return FakeLLMProvider({}, parse_fake_faults(settings.llm_fake_faults))
    if settings.llm_provider == "replay":
        return ReplayLLMProvider(settings.llm_cassette_dir)
    raise RuntimeError(f"the {settings.llm_provider} provider is not available in this build")
