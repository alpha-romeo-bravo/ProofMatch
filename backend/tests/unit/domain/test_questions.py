"""The fixed questions asked when a field could not be read from the message."""

import pytest

from proofmatch.domain.intent import CreditBand, Employment, Purpose
from proofmatch.domain.intent_draft import IntentDraft, missing_required
from proofmatch.domain.questions import Choice, Question, questions_for


def test_every_required_field_has_its_fixed_question() -> None:
    questions = questions_for(missing_required(IntentDraft()))

    assert [(q.field, q.prompt, q.kind) for q in questions] == [
        ("amount", "How much do you want to borrow?", "money"),
        ("purpose", "What is the loan for?", "choice"),
        ("credit_band", "How would you describe your credit?", "choice"),
        ("annual_income", "What is your yearly income before tax?", "money"),
        ("employment", "What is your work situation?", "choice"),
        ("state", "Which state do you live in?", "state"),
    ]


def test_the_choices_carry_the_wire_values_and_the_copy() -> None:
    by_field = {q.field: q for q in questions_for(missing_required(IntentDraft()))}

    assert by_field["purpose"].choices == (
        Choice("debt_consolidation", "Pay off debt"),
        Choice("home_improvement", "Home improvement"),
        Choice("major_purchase", "A major purchase"),
        Choice("medical", "Medical costs"),
        Choice("other", "Something else"),
    )
    assert by_field["credit_band"].choices == (
        Choice("excellent", "Excellent"),
        Choice("good", "Good"),
        Choice("fair", "Fair"),
        Choice("poor", "Poor"),
        Choice("unsure", "Not sure"),
    )
    assert by_field["employment"].choices == (
        Choice("employed", "Employed"),
        Choice("self_employed", "Self-employed"),
        Choice("retired", "Retired"),
        Choice("unemployed", "Not working"),
        Choice("student", "Student"),
    )
    assert by_field["amount"].choices == ()
    assert by_field["annual_income"].choices == ()
    assert by_field["state"].choices == ()


def test_choice_values_are_exactly_the_enum_values() -> None:
    by_field = {q.field: q for q in questions_for(missing_required(IntentDraft()))}

    assert [c.value for c in by_field["purpose"].choices] == [m.value for m in Purpose]
    assert [c.value for c in by_field["credit_band"].choices] == [m.value for m in CreditBand]
    assert [c.value for c in by_field["employment"].choices] == [m.value for m in Employment]


def test_only_the_fields_asked_for_come_back_in_the_order_given() -> None:
    assert [q.field for q in questions_for(["state", "amount"])] == ["state", "amount"]
    assert questions_for([]) == []


def test_an_unknown_field_is_refused() -> None:
    with pytest.raises(ValueError, match="monthly_debt"):
        questions_for(["monthly_debt"])


def test_a_question_is_a_plain_value() -> None:
    question = questions_for(["state"])[0]

    assert question == Question("state", "Which state do you live in?", "state", ())
