"""Model providers and the choice between them."""

from proofmatch.adapters.llm.fake import FakeLLMProvider, parse_fake_faults
from proofmatch.adapters.llm.fake_explain import explain_responder, judge_responder
from proofmatch.adapters.llm.fake_extract import extract_responder
from proofmatch.adapters.llm.fake_followup import followup_responder
from proofmatch.adapters.llm.gemini import GeminiProvider
from proofmatch.adapters.llm.replay import ReplayLLMProvider
from proofmatch.application.ports import LLMProvider
from proofmatch.config.settings import Settings

__all__ = ["GeminiProvider", "build_provider"]


def build_provider(settings: Settings) -> LLMProvider:
    """The provider the settings name, before any spend guard is put around it."""
    if settings.llm_provider == "fake":
        return FakeLLMProvider(
            {
                "extract": extract_responder,
                "explain": explain_responder,
                "judge": judge_responder,
                "followup": followup_responder,
            },
            parse_fake_faults(settings.llm_fake_faults),
        )
    if settings.llm_provider == "replay":
        return ReplayLLMProvider(settings.llm_cassette_dir)
    return GeminiProvider(settings)
