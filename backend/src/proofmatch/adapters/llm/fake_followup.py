"""The fake model's answers to follow-up requests: plain rules, no understanding.

The block labelled ``question`` holds the question. The blocks labelled ``turn 1 action``, ``turn
2 action`` and so on are the steps taken so far, each followed by ``turn N result``; the turn now
asked for is one more than the number of action blocks. Passages found by a search are the blocks
labelled ``passage c1 offer o1`` and so on, in order.

* A question containing "penalty" or "fee": turn 1 searches offer ``o1`` with the question
  (cut at 200 characters) as the query. Turn 2 submits one term claim for the first passage found:
  its first sentence (whitespace collapsed, cut at a word boundary when longer than 280
  characters) as both the statement and the supporting quote, so the claim is a verbatim excerpt.
  With no passage found it submits ``not_found``.
* Otherwise a question containing "$" or "months" and a number: turn 1 simulates a payment for
  ``o1`` from the first number written in it, as a term when "months" follows it and as an extra
  monthly amount in dollars when it does not. Turn 2 submits the simulation ``s1``, or
  ``not_found`` when the step gave an error or a refusal.
* Anything else, and any turn after the second, submits ``not_found``.
"""

import re
from collections.abc import Mapping
from typing import Any, Final

from proofmatch.adapters.llm.fake_explain import first_sentence
from proofmatch.application.ports import StructuredRequest

__all__ = ["followup_responder"]

_QUERY_MAX_CHARS: Final = 200

_ACTION_LABEL: Final = re.compile(r"turn \d+ action")
_PASSAGE_LABEL: Final = re.compile(r"passage (c\d+) offer (o\d+)")
_FIRST_NUMBER: Final = re.compile(r"(\d[\d,]*)(\s*months?\b)?", re.IGNORECASE)
_SIMULATED: Final = "simulation s1:"


def _action(action: str, **fields: Any) -> dict[str, Any]:
    return {
        "action": action,
        "offer": None,
        "query": None,
        "term_months": None,
        "extra_monthly_dollars": None,
        "facts": [],
        "term_claims": [],
        "simulations": [],
        "not_found": False,
        **fields,
    }


def _not_found() -> dict[str, Any]:
    return _action("submit_answer", not_found=True)


def followup_responder(request: StructuredRequest) -> Mapping[str, Any]:
    """Answer a follow-up request from its blocks by the rules above."""
    blocks = {block.label: block.text for block in request.untrusted}
    question = blocks.get("question", "")
    lowered = question.lower()
    turn = sum(1 for label in blocks if _ACTION_LABEL.fullmatch(label)) + 1
    if "penalty" in lowered or "fee" in lowered:
        return _search_path(question, request, turn)
    if "$" in question or "months" in lowered:
        return _simulation_path(question, blocks, turn)
    return _not_found()


def _search_path(question: str, request: StructuredRequest, turn: int) -> Mapping[str, Any]:
    if turn == 1:
        return _action("search_product_terms", offer="o1", query=question[:_QUERY_MAX_CHARS])
    if turn != 2:
        return _not_found()
    for block in request.untrusted:
        found = _PASSAGE_LABEL.fullmatch(block.label)
        sentence = first_sentence(block.text)
        if found is not None and sentence:
            claim = {
                "offer": found.group(2),
                "statement": sentence,
                "passage": found.group(1),
                "supporting_quote": sentence,
            }
            return _action("submit_answer", term_claims=[claim])
    return _not_found()


def _simulation_path(question: str, blocks: Mapping[str, str], turn: int) -> Mapping[str, Any]:
    if turn == 1:
        found = _FIRST_NUMBER.search(question)
        if found is None:
            return _not_found()
        number = int(found.group(1).replace(",", ""))
        if found.group(2) is not None:
            return _action("simulate_payment", offer="o1", term_months=number)
        return _action("simulate_payment", offer="o1", extra_monthly_dollars=number)
    if turn == 2 and blocks.get("turn 1 result", "").startswith(_SIMULATED):
        return _action("submit_answer", simulations=["s1"])
    return _not_found()
