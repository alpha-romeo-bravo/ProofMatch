"""One real call to the model service. Excluded from normal runs: use ``-m live``.

It sends one short synthetic prompt and prints only the planned call count and a boolean. The
key is read from the settings and is never printed.
"""

import pytest

from proofmatch.adapters.llm.gemini import GeminiProvider
from proofmatch.application.ports import StructuredRequest, UntrustedBlock
from proofmatch.config.settings import Settings

pytestmark = [pytest.mark.live, pytest.mark.anyio]

PLANNED_CALLS = 1


async def test_one_structured_call_answers() -> None:
    settings = Settings()
    if settings.gemini_api_key is None or not settings.gemini_api_key.get_secret_value():
        pytest.skip("no model key is configured")
    provider = GeminiProvider(settings)
    request = StructuredRequest(
        purpose="extract",
        prompt_id="smoke.v1",
        model=settings.llm_model,
        system="Answer with JSON only.",
        instructions="Reply with ok set to true.",
        untrusted=(UntrustedBlock(label="note", text="Synthetic test text."),),
        schema={"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
        # Thinking tokens count toward the output limit.
        max_output_tokens=1024,
        timeout_s=15.0,
    )
    print(f"planned model calls: {PLANNED_CALLS}")
    try:
        result = await provider.generate(request)
    finally:
        await provider.aclose()

    ok = result.data.get("ok")
    print(f"ok: {ok}")
    assert ok is True
