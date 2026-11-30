"""Asking a second model whether passages support claims, and reading its verdicts strictly.

The request holds each claim with the quote it relies on, then every passage of the one product
the claims are about. Claims are ``t1``, ``t2`` and so on in the order given and passages are
``c1``, ``c2`` and so on, so the model never sees an identifier. Whoever asks for a verdict
decides what a missing or broken answer means; both callers withhold the claims.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, Final, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, ValidationError

from proofmatch.application.ports import StructuredRequest, UntrustedBlock
from proofmatch.application.refs import CLAIM_REF, PASSAGE_REF, short_name
from proofmatch.domain.verifier import PendingClaim
from proofmatch.prompts import load_prompt, split_sections

__all__ = [
    "JUDGE_PROMPT_ID",
    "JUDGE_SCHEMA",
    "JudgeOutput",
    "JudgePassage",
    "JudgeVerdict",
    "Verdict",
    "judge_request",
    "parse_verdicts",
]

JUDGE_PROMPT_ID: Final = "judge.v1"
_JUDGE_MAX_OUTPUT_TOKENS: Final = 1024

type Verdict = Literal["supported", "unsupported", "contradicted"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class JudgeVerdict(_Strict):
    claim: str
    verdict: Verdict
    conflicting_passage: str | None


class JudgeOutput(_Strict):
    """The judge's whole answer: one verdict for each claim it was shown. Unverified."""

    verdicts: list[JudgeVerdict]


#: The judge's answer schema, written out in the plain subset the live model accepts; a test
#: keeps it in step with ``JudgeOutput``.
JUDGE_SCHEMA: Final[Mapping[str, Any]] = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "description": "One verdict for each claim.",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string", "description": "The claim's short name."},
                    "verdict": {
                        "type": "string",
                        "description": "supported, unsupported or contradicted.",
                    },
                    "conflicting_passage": {
                        "type": ["string", "null"],
                        "description": "The passage that contradicts the claim, else null.",
                    },
                },
                "required": ["claim", "verdict", "conflicting_passage"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}


@dataclass(frozen=True, slots=True)
class JudgePassage:
    """One passage of the product the claims are about."""

    chunk_id: UUID
    content: str


@cache
def _sections() -> Mapping[str, str]:
    return split_sections(load_prompt(JUDGE_PROMPT_ID).text)


def judge_request(
    run_id: UUID,
    pending: Sequence[PendingClaim],
    passages: Sequence[JudgePassage],
    *,
    model: str,
    timeout_s: float,
) -> StructuredRequest:
    """The request for one verdict on each of ``pending``, over ``passages`` of their product.

    Every pending claim must cite one of ``passages``.
    """
    local = {p.chunk_id: f"c{index}" for index, p in enumerate(passages, start=1)}
    content = {p.chunk_id: p.content for p in passages}
    blocks: list[UntrustedBlock] = []
    for index, claim in enumerate(pending, start=1):
        assert claim.chunk_id is not None  # noqa: S101
        assert claim.evidence_start is not None and claim.evidence_end is not None  # noqa: S101
        quote = " ".join(content[claim.chunk_id][claim.evidence_start : claim.evidence_end].split())
        blocks.append(
            UntrustedBlock(
                f"claim t{index} cites {local[claim.chunk_id]}",
                f"Statement: {claim.text}\nQuote: {quote}",
            )
        )
    blocks.extend(
        UntrustedBlock(f"passage c{index}", p.content) for index, p in enumerate(passages, start=1)
    )
    sections = _sections()
    return StructuredRequest(
        purpose="judge",
        prompt_id=JUDGE_PROMPT_ID,
        model=model,
        system=sections["system"],
        instructions=sections["instructions"],
        untrusted=tuple(blocks),
        schema=JUDGE_SCHEMA,
        max_output_tokens=_JUDGE_MAX_OUTPUT_TOKENS,
        timeout_s=timeout_s,
        run_id=run_id,
    )


def parse_verdicts(
    data: Mapping[str, Any], claim_count: int, passage_count: int
) -> list[Verdict] | None:
    """One verdict for each claim, in claim order, or ``None`` when the answer breaks a rule.

    The rules: the shape is exact, every claim has one verdict, and a passage is named exactly
    when the verdict is ``contradicted`` and then it is one of the passages shown.
    """
    try:
        output = JudgeOutput.model_validate(dict(data))
    except ValidationError:
        return None
    by_claim = {short_name(CLAIM_REF, item.claim): item for item in output.verdicts}
    ordered = [f"t{index}" for index in range(1, claim_count + 1)]
    passages = {f"c{index}" for index in range(1, passage_count + 1)}
    valid = (
        len(output.verdicts) == claim_count
        and set(by_claim) == set(ordered)
        and all(
            (short_name(PASSAGE_REF, item.conflicting_passage or "") in passages)
            if item.verdict == "contradicted"
            else item.conflicting_passage is None
            for item in output.verdicts
        )
    )
    return [by_claim[ref].verdict for ref in ordered] if valid else None
