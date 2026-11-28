"""The fixed questions asked when a required field could not be read from the message.

The wording is ours, one question per field, so what a person is asked never depends on what
anyone typed or on what a model said.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

__all__ = ["Choice", "Question", "QuestionKind", "questions_for"]

QuestionKind = Literal["choice", "money", "state"]


@dataclass(frozen=True, slots=True)
class Choice:
    """One answer to pick: the value that is sent back and the words shown."""

    value: str
    label: str


@dataclass(frozen=True, slots=True)
class Question:
    field: str
    prompt: str
    kind: QuestionKind
    choices: tuple[Choice, ...]


_QUESTIONS: Final = {
    "amount": Question("amount", "How much do you want to borrow?", "money", ()),
    "purpose": Question(
        "purpose",
        "What is the loan for?",
        "choice",
        (
            Choice("debt_consolidation", "Pay off debt"),
            Choice("home_improvement", "Home improvement"),
            Choice("major_purchase", "A major purchase"),
            Choice("medical", "Medical costs"),
            Choice("other", "Something else"),
        ),
    ),
    "credit_band": Question(
        "credit_band",
        "How would you describe your credit?",
        "choice",
        (
            Choice("excellent", "Excellent"),
            Choice("good", "Good"),
            Choice("fair", "Fair"),
            Choice("poor", "Poor"),
            Choice("unsure", "Not sure"),
        ),
    ),
    "annual_income": Question(
        "annual_income", "What is your yearly income before tax?", "money", ()
    ),
    "employment": Question(
        "employment",
        "What is your work situation?",
        "choice",
        (
            Choice("employed", "Employed"),
            Choice("self_employed", "Self-employed"),
            Choice("retired", "Retired"),
            Choice("unemployed", "Not working"),
            Choice("student", "Student"),
        ),
    ),
    "state": Question("state", "Which state do you live in?", "state", ()),
}


def questions_for(fields: Sequence[str]) -> list[Question]:
    """The question for each field, in the order given. An unknown field raises ``ValueError``."""
    try:
        return [_QUESTIONS[field] for field in fields]
    except KeyError as error:
        raise ValueError(f"no question for the field {error.args[0]}") from None
