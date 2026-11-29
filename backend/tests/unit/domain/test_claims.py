"""Claim types: the construction seal, server-written fact claims and the template rationale."""

import copy
import dataclasses
import re
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from proofmatch.domain import claims
from proofmatch.domain.claims import (
    RANKING_COMPONENT_NAMES,
    FactKind,
    OfferFacts,
    VerifiedClaim,
    fact_claims,
    fact_claims_for,
    field_evidence,
    ranking_factors,
    simulation_claim,
    simulation_evidence,
    template_rationale,
)
from proofmatch.domain.followup import Simulation
from proofmatch.domain.loan_math import LoanFigures, price_loan

D = Decimal

SRC_DIR = Path(__file__).resolve().parents[3] / "src"
QUOTE_ID = UUID(int=7)


def figures(
    *,
    amount: int = 1_000_000,
    term: int = 36,
    fee: int = 25_000,
    net: int = 975_000,
    payment: int = 33_214,
    total_cost: int = 220_504,
    apr: str = "15.605",
) -> LoanFigures:
    return LoanFigures(
        amount_cents=amount,
        term_months=term,
        interest_rate=D("12"),
        fee_cents=fee,
        net_received_cents=net,
        monthly_payment_cents=payment,
        total_paid_cents=net + total_cost,
        total_cost_cents=total_cost,
        apr=D(apr),
    )


def facts(
    *, penalty: bool = False, late_fee: int = 0, fig: LoanFigures | None = None
) -> OfferFacts:
    return OfferFacts(
        quote_id=QUOTE_ID,
        figures=fig if fig is not None else figures(),
        prepayment_penalty=penalty,
        late_fee_cents=late_fee,
    )


def by_ref(items: list[VerifiedClaim]) -> dict[str, VerifiedClaim]:
    return {claim.field_ref or "": claim for claim in items}


# --- seal ---------------------------------------------------------------------------------


def _issued() -> VerifiedClaim:
    return fact_claims(facts())[0]


def test_direct_construction_raises_type_error() -> None:
    with pytest.raises(TypeError):
        VerifiedClaim(  # type: ignore[call-arg]
            claim_id=uuid4(),
            quote_id=QUOTE_ID,
            kind="fact",
            text="The APR is 1.00%.",
            field_ref=None,
            chunk_id=None,
            evidence_start=None,
            evidence_end=None,
        )


def test_construction_with_a_forged_seal_raises_type_error() -> None:
    with pytest.raises(TypeError):
        VerifiedClaim(
            _seal=object(),
            claim_id=uuid4(),
            quote_id=QUOTE_ID,
            kind="fact",
            text="The APR is 1.00%.",
            field_ref=None,
            chunk_id=None,
            evidence_start=None,
            evidence_end=None,
        )


def test_dataclasses_replace_raises_type_error() -> None:
    with pytest.raises(TypeError):
        dataclasses.replace(_issued(), text="The APR is 0.00%.")


def test_copy_replace_raises_type_error() -> None:
    with pytest.raises(TypeError):
        copy.replace(_issued(), text="The APR is 0.00%.")


def test_attribute_assignment_and_deletion_raise_type_error() -> None:
    claim = _issued()
    with pytest.raises(TypeError):
        claim.text = "changed"
    with pytest.raises(TypeError):
        del claim.text
    with pytest.raises(TypeError):
        claim.extra = 1


def test_copies_are_the_same_immutable_object() -> None:
    claim = _issued()
    assert copy.copy(claim) is claim
    assert copy.deepcopy(claim) is claim


def test_claims_compare_and_hash_by_value() -> None:
    first, second = fact_claims(facts()), fact_claims(facts())
    assert first[0] != second[0]  # claim ids differ
    assert len({first[0], first[0]}) == 1
    assert "The APR is" in repr(first[0])


def test_the_seal_is_referenced_only_by_the_claims_module() -> None:
    sentinel = re.compile(r"\b_SEAL\b")
    factory = re.compile(r"\b_issue\b")
    allowed_factory = {"claims.py", "verifier.py"}
    for path in SRC_DIR.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if path.name != "claims.py":
            assert not sentinel.search(text), f"{path} references the construction seal"
        if path.name not in allowed_factory:
            assert not factory.search(text), f"{path} references the claim factory"
    verifier = SRC_DIR / "proofmatch" / "domain" / "verifier.py"
    assert factory.search(verifier.read_text(encoding="utf-8"))


def test_module_exposes_no_construction_helpers_publicly() -> None:
    assert "_issue" not in claims.__all__
    assert "_SEAL" not in claims.__all__


# --- fact claims --------------------------------------------------------------------------


def test_fact_kinds_are_the_eight_documented_names() -> None:
    assert [kind.value for kind in FactKind] == [
        "apr",
        "monthly_payment",
        "term",
        "total_cost",
        "fee",
        "net_received",
        "prepayment_penalty",
        "late_fee",
    ]
    assert str(FactKind.APR) == "apr"


def test_fact_claims_are_the_eight_templates_in_order() -> None:
    items = fact_claims(facts(penalty=True, late_fee=1_500))
    assert [claim.text for claim in items] == [
        "The APR is 15.61%.",
        "The monthly payment is $332.14.",
        "The loan runs for 36 months.",
        "Interest and fees come to $2,205.04 over the whole loan.",
        "An origination fee of $250.00 is taken out of the loan.",
        "You would receive $9,750.00.",
        "Paying the loan off early has a penalty.",
        "A late fee of $15.00 can apply.",
    ]
    assert [claim.field_ref for claim in items] == [
        "quote.apr",
        "quote.monthly_payment_cents",
        "quote.term_months",
        "quote.total_cost_cents",
        "quote.fee_cents",
        "quote.net_received_cents",
        "product.prepayment_penalty",
        "product.late_fee_cents",
    ]


def test_fact_claims_carry_no_evidence_and_belong_to_the_quote() -> None:
    items = fact_claims(facts())
    assert len({claim.claim_id for claim in items}) == 8
    for claim in items:
        assert claim.kind == "fact"
        assert claim.quote_id == QUOTE_ID
        assert claim.chunk_id is None
        assert claim.evidence_start is None
        assert claim.evidence_end is None


def test_chosen_fact_kinds_give_those_claims_in_display_order_once_each() -> None:
    facts_ = facts(penalty=True, late_fee=1_500)
    everything = fact_claims(facts_)

    chosen = fact_claims_for(
        facts_, [FactKind.LATE_FEE, FactKind.APR, FactKind.LATE_FEE, FactKind.TERM]
    )

    assert [claim.field_ref for claim in chosen] == [
        "quote.apr",
        "quote.term_months",
        "product.late_fee_cents",
    ]
    assert [claim.text for claim in chosen] == [
        everything[0].text,
        everything[2].text,
        everything[7].text,
    ]
    assert all(claim.kind == "fact" and claim.quote_id == QUOTE_ID for claim in chosen)
    assert len({claim.claim_id for claim in chosen}) == 3


def test_no_chosen_fact_kind_gives_no_claims_and_all_of_them_give_all() -> None:
    assert fact_claims_for(facts(), []) == []
    assert [c.field_ref for c in fact_claims_for(facts(), set(FactKind))] == [
        c.field_ref for c in fact_claims(facts())
    ]


def test_fact_claims_for_a_free_loan_with_no_penalties() -> None:
    fig = figures(fee=0, net=1_000_000, total_cost=0, payment=27_778, apr="0")
    items = fact_claims(facts(penalty=False, late_fee=0, fig=fig))
    text = {claim.field_ref: claim.text for claim in items}
    assert text["quote.fee_cents"] == "There is no origination fee."
    assert text["product.prepayment_penalty"] == (
        "There is no penalty for paying the loan off early."
    )
    assert text["product.late_fee_cents"] == "There is no late payment fee."
    assert text["quote.apr"] == "The APR is 0.00%."
    assert text["quote.total_cost_cents"] == "Interest and fees come to $0.00 over the whole loan."


@pytest.mark.parametrize(
    ("apr", "shown"),
    [
        ("15.605", "15.61"),
        ("15.604", "15.60"),
        ("9.995", "10.00"),
        ("12", "12.00"),
        ("0.004", "0.00"),
        ("199.999", "200.00"),
    ],
)
def test_apr_is_shown_to_two_decimals_rounded_half_up(apr: str, shown: str) -> None:
    items = fact_claims(facts(fig=figures(apr=apr)))
    assert items[0].text == f"The APR is {shown}%."


@pytest.mark.parametrize(
    ("cents", "shown"),
    [
        (0, "$0.00"),
        (5, "$0.05"),
        (99, "$0.99"),
        (100, "$1.00"),
        (123_456, "$1,234.56"),
        (100_000_000, "$1,000,000.00"),
        (-1_234, "-$12.34"),
    ],
)
def test_money_is_shown_like_the_interface_does(cents: int, shown: str) -> None:
    items = fact_claims(facts(fig=figures(net=cents)))
    assert by_ref(items)["quote.net_received_cents"].text == f"You would receive {shown}."


def test_facts_for_a_priced_loan_match_the_loan_math() -> None:
    priced = price_loan(1_000_000, D("12"), D("2.5"), 36)
    items = fact_claims(facts(fig=priced))
    text = {claim.field_ref: claim.text for claim in items}
    assert text["quote.fee_cents"] == "An origination fee of $250.00 is taken out of the loan."
    assert text["quote.net_received_cents"] == "You would receive $9,750.00."
    assert text["quote.term_months"] == "The loan runs for 36 months."


# --- template rationale -------------------------------------------------------------------


def comps(**values: str) -> dict[str, Decimal]:
    return {name: D(value) for name, value in values.items()}


def test_template_rationale_names_the_two_highest_components() -> None:
    claim = template_rationale(
        QUOTE_ID, comps(cost="0.9", affordability="0.4", term_fit="0.7", certainty="1")
    )
    assert claim.text == (
        "Ranked here mainly on how well you match its published criteria and its overall cost."
    )
    assert claim.kind == "rationale"
    assert claim.quote_id == QUOTE_ID
    assert claim.field_ref == "ranking.components"
    assert claim.chunk_id is None
    assert claim.evidence_start is None
    assert claim.evidence_end is None


def test_template_rationale_phrases() -> None:
    assert template_rationale(QUOTE_ID, comps(affordability="1", term_fit="0.5")).text == (
        "Ranked here mainly on how its payment fits your budget "
        "and how close its term is to the one you asked for."
    )


def test_template_rationale_ties_follow_the_fixed_component_order() -> None:
    tied = comps(certainty="1", term_fit="1", affordability="1", cost="1")
    assert template_rationale(QUOTE_ID, tied).text == (
        "Ranked here mainly on its overall cost and how its payment fits your budget."
    )


def test_template_rationale_ignores_unknown_components_and_handles_few() -> None:
    assert template_rationale(QUOTE_ID, comps(cost="0.2", sponsored="9")).text == (
        "Ranked here mainly on its overall cost."
    )
    assert template_rationale(QUOTE_ID, comps(sponsored="9")).text == (
        "Ranked here on its overall cost and terms."
    )
    assert template_rationale(QUOTE_ID, {}).text == "Ranked here on its overall cost and terms."


def test_template_rationale_has_no_digits() -> None:
    claim = template_rationale(QUOTE_ID, comps(cost="0.9", certainty="0.5"))
    assert not any(ch.isdigit() for ch in claim.text)


def test_a_caller_may_pass_a_claim_id() -> None:
    fixed = UUID(int=99)
    assert template_rationale(QUOTE_ID, {}, claim_id=fixed).claim_id == fixed
    assert template_rationale(QUOTE_ID, {}).claim_id != fixed


def test_ranking_factors_are_the_phrases_of_the_two_highest_components() -> None:
    assert ranking_factors(comps(cost="0.9", affordability="0.4", certainty="1")) == [
        "how well you match its published criteria",
        "its overall cost",
    ]
    assert ranking_factors(comps(cost="0.2", sponsored="9")) == ["its overall cost"]
    assert ranking_factors(comps(sponsored="9")) == []
    assert ranking_factors({}) == []


def test_the_template_rationale_is_built_from_the_ranking_factors() -> None:
    components = comps(cost="0.9", affordability="0.4", term_fit="0.7", certainty="1")
    assert template_rationale(QUOTE_ID, components).text == (
        "Ranked here mainly on " + " and ".join(ranking_factors(components)) + "."
    )


# --- evidence for a fact ------------------------------------------------------------------


def test_every_fact_field_ref_has_a_label_and_a_value() -> None:
    offer = facts(penalty=True, late_fee=1_500)
    rendered = {
        claim.field_ref: field_evidence(claim.field_ref or "", offer)
        for claim in fact_claims(offer)
    }
    assert rendered == {
        "quote.apr": ("APR", "15.61%"),
        "quote.monthly_payment_cents": ("Monthly payment", "$332.14"),
        "quote.term_months": ("Term", "36 months"),
        "quote.total_cost_cents": ("Interest and fees", "$2,205.04"),
        "quote.fee_cents": ("Origination fee", "$250.00"),
        "quote.net_received_cents": ("Amount received", "$9,750.00"),
        "product.prepayment_penalty": ("Prepayment penalty", "Yes"),
        "product.late_fee_cents": ("Late fee", "$15.00"),
    }


def test_evidence_for_no_fee_no_penalty_and_no_late_fee() -> None:
    fig = figures(fee=0, net=1_000_000, total_cost=0, payment=27_778, apr="0")
    offer = facts(penalty=False, late_fee=0, fig=fig)
    assert field_evidence("quote.fee_cents", offer) == ("Origination fee", "$0.00")
    assert field_evidence("product.prepayment_penalty", offer) == ("Prepayment penalty", "No")
    assert field_evidence("product.late_fee_cents", offer) == ("Late fee", "$0.00")
    assert field_evidence("quote.apr", offer) == ("APR", "0.00%")


def test_evidence_is_none_for_a_field_that_is_not_a_fact() -> None:
    offer = facts()
    assert field_evidence("ranking.components", offer) is None
    assert field_evidence("quote.sponsored", offer) is None
    assert field_evidence("", offer) is None


@pytest.mark.parametrize(
    "offer",
    [
        facts(penalty=True, late_fee=1_500),
        facts(penalty=False, late_fee=0),
        facts(fig=price_loan(1_000_000, D("12"), D("2.5"), 36)),
        facts(fig=price_loan(250_000, D("0"), D("0"), 12)),
    ],
)
def test_the_value_of_a_fact_is_the_value_in_its_sentence(offer: OfferFacts) -> None:
    no_value_wordings = {
        "There is no origination fee.",
        "There is no penalty for paying the loan off early.",
        "There is no late payment fee.",
    }
    for claim in fact_claims(offer):
        evidence = field_evidence(claim.field_ref or "", offer)
        assert evidence is not None
        _label, value = evidence
        if claim.text in no_value_wordings:
            continue
        if claim.field_ref == "product.prepayment_penalty":
            assert value == "Yes"
            continue
        assert value.removesuffix("%") in claim.text


def test_ranking_component_names_are_the_four_ranker_components_in_order() -> None:
    assert RANKING_COMPONENT_NAMES == ("cost", "affordability", "term_fit", "certainty")


# --- simulation claim ---------------------------------------------------------------------


def simulation(
    *,
    term: int = 36,
    extra: int = 0,
    payment: int = 33_214,
    months: int = 36,
    interest: int = 195_504,
    term_changed: bool = False,
) -> Simulation:
    return Simulation(
        term_months=term,
        extra_monthly_cents=extra,
        monthly_payment_cents=payment,
        months_to_payoff=months,
        total_interest_cents=interest,
        term_changed=term_changed,
    )


def test_a_term_only_simulation_states_the_payment_and_the_interest() -> None:
    claim = simulation_claim(
        QUOTE_ID,
        simulation(term=48, payment=26_332, months=48, interest=263_936, term_changed=True),
    )

    assert claim.text == (
        "At the same rate over 48 months, the monthly payment would be $263.32 "
        "and interest would come to $2,639.36."
    )


def test_an_extra_payment_simulation_states_the_months_and_the_interest() -> None:
    claim = simulation_claim(QUOTE_ID, simulation(extra=10_000, months=27, interest=143_093))

    assert claim.text == (
        "At the same rate, paying $100.00 more each month would pay the loan off "
        "in 27 months, with interest of $1,430.93."
    )


def test_a_simulation_with_both_states_the_term_the_extra_and_the_result() -> None:
    claim = simulation_claim(
        QUOTE_ID,
        simulation(term=48, extra=5_000, months=41, interest=210_000, term_changed=True),
    )

    assert claim.text == (
        "At the same rate over 48 months, paying $50.00 more each month would pay the loan "
        "off in 41 months, with interest of $2,100.00."
    )


def test_a_single_month_is_not_pluralised() -> None:
    claim = simulation_claim(QUOTE_ID, simulation(extra=5_000_000, months=1, interest=1_000))

    assert "off in 1 month, with" in claim.text


def test_a_one_month_term_is_not_pluralised() -> None:
    claim = simulation_claim(
        QUOTE_ID, simulation(term=1, payment=100_000, months=1, interest=1_000, term_changed=True)
    )

    assert claim.text.startswith("At the same rate over 1 month, the monthly payment")


def test_the_simulation_claim_is_a_sealed_fact_about_the_quote() -> None:
    claim = simulation_claim(QUOTE_ID, simulation(extra=10_000, months=27, interest=143_093))

    assert isinstance(claim, VerifiedClaim)
    assert claim.kind == "fact"
    assert claim.field_ref == "simulation"
    assert claim.quote_id == QUOTE_ID
    assert (claim.chunk_id, claim.evidence_start, claim.evidence_end) == (None, None, None)
    with pytest.raises(TypeError):
        claim.text = "changed"
    assert simulation_claim(QUOTE_ID, simulation(extra=1)).claim_id != claim.claim_id


@pytest.mark.parametrize(
    "sim",
    [
        simulation(term=48, payment=26_332, months=48, interest=263_936, term_changed=True),
        simulation(extra=10_000, months=27, interest=143_093),
        simulation(term=60, extra=5_000, months=51, interest=300_000, term_changed=True),
    ],
)
def test_the_simulation_text_holds_only_the_servers_figures(sim: Simulation) -> None:
    text = simulation_claim(QUOTE_ID, sim).text
    allowed = {
        sim.term_months,
        sim.months_to_payoff,
        *((sim.monthly_payment_cents,) if sim.extra_monthly_cents == 0 else ()),
        *((sim.extra_monthly_cents,) if sim.extra_monthly_cents else ()),
        sim.total_interest_cents,
    }
    written = set()
    for amount in re.findall(r"\$([\d,]+\.\d{2})", text):
        written.add(int(amount.replace(",", "").replace(".", "")))
    text_without_money = re.sub(r"\$[\d,]+\.\d{2}", "", text)
    written.update(int(number) for number in re.findall(r"\d+", text_without_money))

    assert written <= allowed


def test_simulation_evidence_words_the_figures_with_the_same_money_format_as_the_sentence() -> None:
    evidence = simulation_evidence(
        simulation(
            term=48, extra=5_000, payment=26_332, months=41, interest=210_000, term_changed=True
        )
    )

    assert evidence.term_months == 48
    assert evidence.extra_monthly_text == "$50.00"
    assert evidence.monthly_payment_text == "$263.32"
    assert evidence.months_to_payoff == 41
    assert evidence.total_interest_text == "$2,100.00"


def test_simulation_evidence_of_no_extra_payment_is_zero_dollars() -> None:
    evidence = simulation_evidence(simulation(term=60, payment=21_000, months=60, interest=1))

    assert evidence.extra_monthly_text == "$0.00"
    assert evidence.total_interest_text == "$0.01"


def test_every_figure_of_the_evidence_appears_in_the_claim_sentence() -> None:
    sim = simulation(extra=10_000, months=27, interest=143_093)

    text = simulation_claim(QUOTE_ID, sim).text
    evidence = simulation_evidence(sim)

    assert evidence.extra_monthly_text in text
    assert evidence.total_interest_text in text
    assert f"{evidence.months_to_payoff} months" in text
