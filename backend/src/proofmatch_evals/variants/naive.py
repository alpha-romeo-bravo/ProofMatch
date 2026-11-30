"""Variant A: the model writes the sentences about each offer and every sentence is shown.

One structured call after the run of the same scenario. The model is given each offer's names and
figures and the passages the explainer found for it, and may write anything. The call is made
under the ``explain`` purpose with its own prompt, ``naive.v1``, because the call log only knows
the production purposes. Its sentences are judged afterwards, one request for each offer, in the
shape of the production judge.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Final
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from proofmatch.application.judging import (
    JUDGE_PROMPT_ID,
    JUDGE_SCHEMA,
    Verdict,
    parse_verdicts,
)
from proofmatch.application.ports import StructuredRequest, UntrustedBlock
from proofmatch.application.refs import OFFER_REF, short_name
from proofmatch.domain.claims import OfferFacts, fact_claims
from proofmatch.prompts import load_prompt, split_sections
from proofmatch_evals.variants import offer_ref
from proofmatch_evals.variants.capture import Capture

__all__ = [
    "MAX_OFFERS",
    "NAIVE_SCHEMA",
    "PROMPT_ID",
    "OfferView",
    "figure_lines",
    "judge_request",
    "judge_verdicts",
    "offer_views",
    "parse",
    "prompt",
    "request",
]

PROMPT_ID: Final = "naive.v1"
_PROMPT_FILE: Final = Path(__file__).resolve().parents[1] / "prompts" / f"{PROMPT_ID}.md"
MAX_OFFERS: Final = 3
MAX_SENTENCES: Final = 4
_MAX_SENTENCE_CHARS: Final = 600
_MAX_OUTPUT_TOKENS: Final = 2048
_JUDGE_MAX_OUTPUT_TOKENS: Final = 1024
#: What the judge is shown where a claim has a quote: a naive sentence has none.
_NO_QUOTE: Final = "none given"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class NaiveOffer(_Strict):
    ref: str
    sentences: list[str] = Field(min_length=1, max_length=MAX_SENTENCES)


class NaiveOutput(_Strict):
    offers: list[NaiveOffer] = Field(max_length=MAX_OFFERS)


#: The answer's JSON schema, in the plain subset the live model accepts.
NAIVE_SCHEMA: Final[Mapping[str, Any]] = {
    "type": "object",
    "properties": {
        "offers": {
            "type": "array",
            "description": "One entry for each offer.",
            "items": {
                "type": "object",
                "properties": {
                    "ref": {"type": "string", "description": "The offer's short name."},
                    "sentences": {
                        "type": "array",
                        "description": "One to four sentences about the offer.",
                        "items": {"type": "string"},
                    },
                },
                "required": ["ref", "sentences"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["offers"],
    "additionalProperties": False,
}


@dataclass(frozen=True, slots=True)
class OfferView:
    """An offer as the naive variant is shown it: names, figures and passages."""

    ref: str
    partner: str
    product: str
    #: The server's figures for the offer, as sentences.
    figures: tuple[str, ...]
    #: The passages found for the offer, with the short names the explainer gave them.
    passages: tuple[tuple[str, str], ...]


@cache
def prompt() -> tuple[str, str]:
    """The system text and the instructions of the prompt."""
    sections = split_sections(_PROMPT_FILE.read_text(encoding="utf-8"))
    return sections["system"], sections["instructions"]


def _dollars(cents: int) -> str:
    whole, remainder = divmod(abs(cents), 100)
    return f"{'-' if cents < 0 else ''}${whole:,}.{remainder:02d}"


def figure_lines(facts: OfferFacts) -> tuple[str, ...]:
    """The server's figures for an offer as sentences: the amount, then every fact the server
    states about it, worded as the server words them."""
    amount = f"The loan amount is {_dollars(facts.figures.amount_cents)}."
    return (amount, *(claim.text for claim in fact_claims(facts)))


def offer_views(
    capture: Capture, *, partners: Sequence[str], products: Sequence[str]
) -> list[OfferView]:
    """The offers of a run, in rank order, with the names of the partner and product of each."""
    views: list[OfferView] = []
    for position, offer in enumerate(capture.offers, start=1):
        found = capture.drafted.passages[position - 1] if capture.drafted.passages else ()
        views.append(
            OfferView(
                ref=offer_ref(position),
                partner=partners[position - 1],
                product=products[position - 1],
                figures=figure_lines(offer.facts),
                passages=tuple((passage.ref, passage.content) for passage in found),
            )
        )
    return views


def request(
    run_id: UUID, views: Sequence[OfferView], *, model: str, timeout_s: float
) -> StructuredRequest:
    """The one request that has the model write the sentences for every offer."""
    system, instructions = prompt()
    blocks: list[UntrustedBlock] = []
    for view in views:
        header = "\n".join([f"Partner: {view.partner}", f"Product: {view.product}", *view.figures])
        blocks.append(UntrustedBlock(f"offer {view.ref}", header))
        blocks.extend(
            UntrustedBlock(f"offer {view.ref} passage {ref}", content)
            for ref, content in view.passages
        )
    return StructuredRequest(
        purpose="explain",
        prompt_id=PROMPT_ID,
        model=model,
        system=system,
        instructions=instructions,
        untrusted=tuple(blocks),
        schema=NAIVE_SCHEMA,
        max_output_tokens=_MAX_OUTPUT_TOKENS,
        timeout_s=timeout_s,
        run_id=run_id,
    )


def parse(data: Mapping[str, Any], offer_count: int) -> dict[str, list[str]] | None:
    """The sentences by offer name, or ``None`` when the answer breaks its shape.

    The shape: each offer named once, among the offers asked about, with one to four sentences
    that are not empty.
    """
    try:
        output = NaiveOutput.model_validate(dict(data))
    except ValidationError:
        return None
    known = {offer_ref(position) for position in range(1, offer_count + 1)}
    found: dict[str, list[str]] = {}
    for item in output.offers:
        name = short_name(OFFER_REF, item.ref)
        sentences = [sentence.strip() for sentence in item.sentences]
        if name in found or name not in known:
            return None
        if any(not sentence or len(sentence) > _MAX_SENTENCE_CHARS for sentence in sentences):
            return None
        found[name] = sentences
    return found


def judge_request(
    run_id: UUID,
    sentences: Sequence[str],
    passages: Sequence[str],
    *,
    model: str,
    timeout_s: float,
) -> StructuredRequest:
    """The production judge's request for ``sentences`` about one offer, over its ``passages``.

    A sentence has no quote and no passage of its own, so each is put to the judge as a claim
    with no quote, citing the first passage; the judge is shown every passage of the offer.
    """
    sections = _judge_sections()
    blocks = [
        UntrustedBlock(f"claim t{index} cites c1", f"Statement: {sentence}\nQuote: {_NO_QUOTE}")
        for index, sentence in enumerate(sentences, start=1)
    ]
    blocks.extend(
        UntrustedBlock(f"passage c{index}", content)
        for index, content in enumerate(passages, start=1)
    )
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


def judge_verdicts(
    data: Mapping[str, Any], sentence_count: int, passage_count: int
) -> list[Verdict] | None:
    """The judge's verdict for each sentence, or ``None`` when its answer breaks a rule."""
    return parse_verdicts(data, sentence_count, passage_count)


@cache
def _judge_sections() -> Mapping[str, str]:
    return split_sections(load_prompt(JUDGE_PROMPT_ID).text)
