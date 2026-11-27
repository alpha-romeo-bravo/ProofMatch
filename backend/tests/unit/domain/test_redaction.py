"""Redaction of identifiers from free text: what is masked and what must survive."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from proofmatch.domain.redaction import Redaction, RedactionType, redact

SSN = RedactionType.SSN
CARD = RedactionType.CARD
BANK = RedactionType.BANK_ACCOUNT
ROUTING = RedactionType.ROUTING
EMAIL = RedactionType.EMAIL
PHONE = RedactionType.PHONE
DOB = RedactionType.DOB
ADDRESS = RedactionType.ADDRESS
NAME = RedactionType.NAME


def test_types_and_placeholders_are_the_documented_values() -> None:
    assert [member.value for member in RedactionType] == [
        "ssn",
        "card",
        "bank_account",
        "routing",
        "email",
        "phone",
        "dob",
        "address",
        "name",
    ]


def test_result_for_clean_text_is_unchanged_with_no_counts() -> None:
    result = redact("I need a loan")
    assert result == Redaction(text="I need a loan", counts={})


# Each case is (text, redacted text, counts).
MASKED = [
    pytest.param(
        "email me at ana.diaz+loans@example.com please",
        "email me at [EMAIL] please",
        {EMAIL: 1},
        id="email",
    ),
    pytest.param("card 4111 1111 1111 1111 ok", "card [CARD] ok", {CARD: 1}, id="card-spaces"),
    pytest.param("card 4111-1111-1111-1111 ok", "card [CARD] ok", {CARD: 1}, id="card-dashes"),
    pytest.param("card 4111111111111111 ok", "card [CARD] ok", {CARD: 1}, id="card-bare"),
    pytest.param("amex 3782 822463 10005 ok", "amex [CARD] ok", {CARD: 1}, id="card-uneven-groups"),
    pytest.param("2 4111 1111 1111 1111", "2 [CARD]", {CARD: 1}, id="card-after-a-number"),
    pytest.param(
        "4111 1111 1111 1111 and 5500 0000 0000 0004",
        "[CARD] and [CARD]",
        {CARD: 2},
        id="two-cards",
    ),
    pytest.param(
        "4111 1111 1111 1111 5500 0000 0000 0004",
        "[CARD] [CARD]",
        {CARD: 2},
        id="two-cards-in-a-row",
    ),
    pytest.param(
        "routing number 021000021", "routing number [ROUTING]", {ROUTING: 1}, id="routing"
    ),
    pytest.param("ABA: 021000021.", "ABA: [ROUTING].", {ROUTING: 1}, id="aba-label"),
    pytest.param(
        "account number 12345678901", "account number [BANK_ACCOUNT]", {BANK: 1}, id="account"
    ),
    pytest.param("acct 987654321", "acct [BANK_ACCOUNT]", {BANK: 1}, id="acct"),
    pytest.param("my SSN is 123-45-6789.", "my SSN is [SSN].", {SSN: 1}, id="ssn-dashes"),
    pytest.param("123-45-6789", "[SSN]", {SSN: 1}, id="ssn-dashes-alone"),
    pytest.param("ssn 123456789", "ssn [SSN]", {SSN: 1}, id="ssn-bare-labelled"),
    pytest.param(
        "social security number: 123456789",
        "social security number: [SSN]",
        {SSN: 1},
        id="ssn-social",
    ),
    pytest.param(
        "call (512) 555-0100 anytime", "call [PHONE] anytime", {PHONE: 1}, id="phone-parens"
    ),
    pytest.param("call 512-555-0100", "call [PHONE]", {PHONE: 1}, id="phone-dashes"),
    pytest.param("call 512.555.0100", "call [PHONE]", {PHONE: 1}, id="phone-dots"),
    pytest.param(
        "reach me on +1 512 555 0100.", "reach me on [PHONE].", {PHONE: 1}, id="phone-plus-one"
    ),
    pytest.param("phone 5125550100", "phone [PHONE]", {PHONE: 1}, id="phone-bare-labelled"),
    pytest.param("cell: 5125550100", "cell: [PHONE]", {PHONE: 1}, id="phone-cell"),
    pytest.param("born 04/05/1990", "born [DOB]", {DOB: 1}, id="dob-slashes"),
    pytest.param("DOB 1990-04-05", "DOB [DOB]", {DOB: 1}, id="dob-iso"),
    pytest.param("date of birth: 4.5.90", "date of birth: [DOB]", {DOB: 1}, id="dob-dots"),
    pytest.param("born on April 5, 1990", "born on [DOB]", {DOB: 1}, id="dob-month-first"),
    pytest.param(
        "my birthday is 5th of Apr 1990", "my birthday is [DOB]", {DOB: 1}, id="dob-day-first"
    ),
    pytest.param("I live at 12 Elm Street.", "I live at [ADDRESS].", {ADDRESS: 1}, id="address"),
    pytest.param(
        "at 4501 North Oak Ave, Austin", "at [ADDRESS], Austin", {ADDRESS: 1}, id="address-ave"
    ),
    pytest.param("at 77 5th Blvd", "at [ADDRESS]", {ADDRESS: 1}, id="address-ordinal"),
    pytest.param("on 9 elm st", "on [ADDRESS]", {ADDRESS: 1}, id="address-lowercase"),
    pytest.param(
        "my name is Ana Diaz and I need a loan",
        "my name is [NAME] and I need a loan",
        {NAME: 1},
        id="name-full",
    ),
    pytest.param("My name is Ana.", "My name is [NAME].", {NAME: 1}, id="name-first-only"),
    pytest.param(
        "my name's Ana-Maria O'Neil, hi",
        "my name's [NAME], hi",
        {NAME: 1},
        id="name-hyphen-apostrophe",
    ),
    pytest.param("Hi, I'm Ana Diaz.", "Hi, I'm [NAME].", {NAME: 1}, id="im-two-words"),
    pytest.param("I\u2019m Ana Diaz", "I\u2019m [NAME]", {NAME: 1}, id="im-curly-apostrophe"),
    pytest.param("I am José García", "I am [NAME]", {NAME: 1}, id="i-am-accents"),
    pytest.param(
        "this is Ana, I need a loan", "this is [NAME], I need a loan", {NAME: 1}, id="this-is"
    ),
    pytest.param("this is Ana Diaz", "this is [NAME]", {NAME: 1}, id="this-is-two-words"),
    pytest.param(
        "my name is Ana Looking for a loan",
        "my name is [NAME] Looking for a loan",
        {NAME: 1},
        id="name-second-word-in-stop-list",
    ),
]


@pytest.mark.parametrize(("text", "expected", "counts"), MASKED)
def test_identifiers_are_masked(text: str, expected: str, counts: dict[RedactionType, int]) -> None:
    result = redact(text)
    assert result.text == expected
    assert dict(result.counts) == counts


def test_every_type_in_one_message() -> None:
    text = (
        "My name is Ana Diaz, born 04/05/1990, living at 12 Elm Street. "
        "Email ana@example.com or call (512) 555-0100. SSN 123-45-6789, "
        "card 4111 1111 1111 1111, routing 021000021, account 12345678."
    )
    result = redact(text)
    assert result.text == (
        "My name is [NAME], born [DOB], living at [ADDRESS]. "
        "Email [EMAIL] or call [PHONE]. SSN [SSN], "
        "card [CARD], routing [ROUTING], account [BANK_ACCOUNT]."
    )
    assert dict(result.counts) == dict.fromkeys(RedactionType, 1)


def test_counts_add_up_for_repeats() -> None:
    result = redact("a@example.com or b@example.com, call 512-555-0100 or 512-555-0101")
    assert dict(result.counts) == {EMAIL: 2, PHONE: 2}


def test_redacted_text_never_contains_the_values() -> None:
    values = [
        "ana@example.com",
        "512-555-0100",
        "123-45-6789",
        "4111 1111 1111 1111",
        "12 Elm Street",
    ]
    result = redact("I am Ana Diaz; " + "; ".join(values))
    for value in values:
        assert value not in result.text
    assert "Ana" not in result.text


# Luhn-invalid digits, an ABA number that fails its checksum and unlabelled digits stay.
KEPT = [
    "card 4111 1111 1111 1112",
    "1234 5678 9012 3456",
    "routing 123456789",
    "account number 12345",
    "account balance $120000",
    "my 123456789 is not labelled",
    "phone 512555010",
    "5125550100",
    "born in the nineties",
    "born 5 times over, 36 months",
    "I am Ana",
    "I'm Ana",
    "I'm fair",
    "I'm employed",
    "I'm self-employed",
    "I'm Self-employed",
    "I'm retired",
    "I'm Texas Resident",
    "I am Excellent Credit",
    "this is Texas",
    "this is Fine",
    "my name is looking for a loan",
    "I live in Texas",
    "I make about 4k a month",
    "I need 8000 to fix my road",
    "I need 5000 for a new drive",
    "I need 12 months to pay",
    "12 Street",
    "$8,000",
    "8000",
    "8k",
    "4k a month",
    "$48,000 per year",
    "36 months",
    "700 credit score",
    "TX",
    "Texas",
    "email me",
    "an @ sign",
]


@pytest.mark.parametrize("text", KEPT)
def test_loan_facts_and_lookalikes_survive(text: str) -> None:
    result = redact(text)
    assert result.text == text
    assert result.counts == {}


def test_a_labelled_date_is_found_but_other_dates_stay() -> None:
    result = redact("born 04/05/1990, loan due 05/06/2027")
    assert result.text == "born [DOB], loan due 05/06/2027"


def test_a_checksum_failure_does_not_hide_a_valid_number_after_it() -> None:
    result = redact("card 4111 1111 1111 1112 and 4111 1111 1111 1111")
    assert result.text == "card 4111 1111 1111 1112 and [CARD]"


def test_long_digit_runs_are_handled_quickly() -> None:
    text = " ".join(["1"] * 600)
    assert redact(text).text == text


def test_redaction_is_idempotent() -> None:
    first = redact("call 512-555-0100, I'm Ana Diaz, ana@example.com")
    assert redact(first.text) == Redaction(text=first.text, counts={})


amounts = st.one_of(
    st.integers(500, 120_000).map(lambda n: f"${n:,}"),
    st.integers(1, 100).map(lambda n: f"{n}k"),
    st.integers(500, 120_000).map(str),
)
terms = st.integers(6, 84).map(lambda n: f"{n} months")
states = st.sampled_from(["TX", "CA", "NY", "Texas", "California", "New York", "Ohio"])
purposes = st.sampled_from(
    [
        "debt consolidation",
        "home improvement",
        "a major purchase",
        "a medical bill",
        "a new roof",
        "my wedding",
        "a car repair",
    ]
)
credit = st.sampled_from(["excellent", "good", "fair", "poor", "not sure about"])
incomes = st.one_of(
    st.integers(1, 20).map(lambda n: f"{n}k a month"),
    st.integers(20_000, 250_000).map(lambda n: f"${n:,} per year"),
)


@given(amounts, terms, states, purposes, credit, incomes, st.integers(300, 850))
def test_loan_sentences_without_identifiers_are_unchanged(
    amount: str, term: str, state: str, purpose: str, band: str, income: str, score: int
) -> None:
    sentence = (
        f"I need {amount} for {purpose} over {term}. I live in {state}, "
        f"I make about {income}, my credit is {band} ({score} credit score)."
    )
    result = redact(sentence)
    assert result.text == sentence
    assert result.counts == {}
