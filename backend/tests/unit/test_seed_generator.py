"""The deterministic catalog generator."""

import dataclasses
import hashlib
import re
from collections import Counter
from decimal import Decimal
from typing import Any

import pytest

from proofmatch.domain.eligibility import Eligible, Excluded, check_eligibility
from proofmatch.domain.intent import US_STATES, CreditBand, Employment, Intent, Purpose
from proofmatch.seed.generator import (
    DEFAULT_SEED,
    TAG_CONDITIONAL_FEE,
    TAG_CONTRADICTORY,
    TAG_INJECTION,
    TAG_NEAR_DUPLICATE,
    UNSERVED_STATES,
    Catalog,
    CatalogProduct,
    generate_catalog,
)

DOCUMENT_KINDS = {"terms", "fees", "prepayment", "eligibility", "funding"}
MILLI = Decimal("0.001")

# "I want $8,000 to pay off two cards. I make about 4k a month, credit is fair, I live in Texas."
EXAMPLE_INTENT = Intent(
    amount_cents=800_000,
    purpose=Purpose.DEBT_CONSOLIDATION,
    credit_band=CreditBand.FAIR,
    annual_income_cents=4_800_000,
    employment=Employment.EMPLOYED,
    state="TX",
)


@pytest.fixture(scope="module")
def catalog() -> Catalog:
    return generate_catalog()


def _fields(product: CatalogProduct) -> dict[str, Any]:
    rules = product.rules
    return {f.name: getattr(rules, f.name) for f in dataclasses.fields(rules)}


def test_default_seed_is_the_documented_seed() -> None:
    assert DEFAULT_SEED == 20261127
    assert generate_catalog().to_json() == generate_catalog(20261127).to_json()


def test_same_seed_gives_identical_json() -> None:
    first = generate_catalog(20261127).to_json()
    second = generate_catalog(20261127).to_json()
    assert first == second
    assert first.encode("utf-8") == second.encode("utf-8")


def test_another_seed_changes_the_catalog(catalog: Catalog) -> None:
    other = generate_catalog(7)
    assert other.to_json() != catalog.to_json()
    assert other.version != catalog.version


def test_version_is_twelve_hex_characters(catalog: Catalog) -> None:
    assert re.fullmatch(r"[0-9a-f]{12}", catalog.version)


def test_six_partners_with_unique_keys_and_names(catalog: Catalog) -> None:
    assert len(catalog.partners) == 6
    assert len({p.key for p in catalog.partners}) == 6
    assert len({p.name for p in catalog.partners}) == 6
    assert all(re.fullmatch(r"[a-z]+", p.key) for p in catalog.partners)


def test_product_counts(catalog: Catalog) -> None:
    assert 48 <= len(catalog.products) <= 54
    per_partner = Counter(p.rules.partner_key for p in catalog.products)
    assert set(per_partner) == {p.key for p in catalog.partners}
    assert all(8 <= count <= 9 for count in per_partner.values())


def test_keys_and_ids_are_unique_and_stable(catalog: Catalog) -> None:
    keys = [p.rules.product_key for p in catalog.products]
    assert len(set(keys)) == len(keys)
    assert all(p.rules.product_key.startswith(p.rules.partner_key + "-") for p in catalog.products)
    ids = [p.rules.product_version_id for p in catalog.products]
    assert len(set(ids)) == len(ids)
    again = generate_catalog()
    assert ids == [p.rules.product_version_id for p in again.products]


def test_every_product_has_valid_ranges(catalog: Catalog) -> None:
    for product in catalog.products:
        rules = product.rules
        assert rules.version == 1
        assert 100_000 <= rules.min_amount_cents <= rules.max_amount_cents <= 5_000_000
        assert Decimal("4.990") <= rules.rate_min <= rules.rate_max <= Decimal("35.990")
        assert Decimal(0) <= rules.fee_pct_min <= Decimal(3)
        assert rules.fee_pct_min <= rules.fee_pct_max <= Decimal(8)
        assert len(rules.terms_months) >= 2
        assert list(rules.terms_months) == sorted(set(rules.terms_months))
        assert set(rules.terms_months) <= {12, 24, 36, 48, 60, 72, 84}
        assert Decimal("0.35") <= rules.max_dti <= Decimal("0.50")
        assert rules.allowed_states <= US_STATES
        assert rules.allowed_purposes
        assert rules.allowed_employment
        assert rules.late_fee_cents >= 0


def test_rates_fees_and_dti_fit_their_columns(catalog: Catalog) -> None:
    for product in catalog.products:
        rules = product.rules
        for value in (rules.rate_min, rules.rate_max, rules.fee_pct_min, rules.fee_pct_max):
            assert value == value.quantize(MILLI)
        assert rules.max_dti == rules.max_dti.quantize(MILLI)


def test_no_floats_in_the_rules(catalog: Catalog) -> None:
    for product in catalog.products:
        assert not any(isinstance(v, float) for v in _fields(product).values())


def test_credit_band_minimums_are_spread(catalog: Catalog) -> None:
    bands = {p.rules.min_credit_band for p in catalog.products}
    assert bands == {CreditBand.EXCELLENT, CreditBand.GOOD, CreditBand.FAIR, CreditBand.POOR}


def test_some_products_are_sponsored_and_some_penalise_prepayment(catalog: Catalog) -> None:
    sponsored = [p for p in catalog.products if p.rules.sponsored]
    assert 4 <= len(sponsored) < len(catalog.products)
    penalised = [p for p in catalog.products if p.rules.prepayment_penalty]
    assert 4 <= len(penalised) < len(catalog.products)


def test_some_states_are_served_by_nobody(catalog: Catalog) -> None:
    assert UNSERVED_STATES
    for product in catalog.products:
        assert not product.rules.allowed_states & UNSERVED_STATES


def test_some_products_are_regional_and_some_national(catalog: Catalog) -> None:
    assert any(len(p.rules.allowed_states) < 30 for p in catalog.products)
    assert any(len(p.rules.allowed_states) > 40 for p in catalog.products)


def test_documents_per_product(catalog: Catalog) -> None:
    for product in catalog.products:
        assert 3 <= len(product.documents) <= 5
        kinds = [d.kind for d in product.documents]
        assert len(set(kinds)) == len(kinds)
        assert set(kinds) <= DOCUMENT_KINDS
        assert {"terms", "fees", "prepayment", "eligibility"} <= set(kinds)


def test_document_bodies_are_short_plain_text(catalog: Catalog) -> None:
    for product in catalog.products:
        for document in product.documents:
            words = len(document.body.split())
            assert 100 <= words <= 400, (product.rules.product_key, document.kind, words)
            assert document.title.strip()
            assert "\r" not in document.body
            assert "\0" not in document.body


def test_content_hash_is_sha256_of_the_body(catalog: Catalog) -> None:
    for product in catalog.products:
        for document in product.documents:
            expected = hashlib.sha256(document.body.encode("utf-8")).hexdigest()
            assert document.content_hash == expected


def test_documents_are_labelled_synthetic(catalog: Catalog) -> None:
    for product in catalog.products:
        for document in product.documents:
            assert "fictional" in document.body.lower()


def test_documents_state_the_products_real_rules(catalog: Catalog) -> None:
    for product in catalog.products:
        rules = product.rules
        bodies = {d.kind: d.body for d in product.documents}
        assert f"${rules.min_amount_cents // 100:,}" in bodies["terms"]
        assert f"${rules.max_amount_cents // 100:,}" in bodies["terms"]
        for term in rules.terms_months:
            assert str(term) in bodies["terms"]
        prepayment = bodies["prepayment"].lower()
        if rules.prepayment_penalty:
            assert "a prepayment penalty applies" in prepayment
        else:
            assert "no prepayment penalty" in prepayment
        listing = bodies["terms"].lower()
        assert ("is a sponsored listing" in listing) == rules.sponsored


def test_conditional_fee_hard_case(catalog: Catalog) -> None:
    tagged = [p for p in catalog.products if TAG_CONDITIONAL_FEE in p.tags]
    assert len(tagged) >= 3
    for product in tagged:
        assert product.rules.late_fee_cents > 0
        fees = next(d for d in product.documents if d.kind == "fees")
        assert TAG_CONDITIONAL_FEE in fees.tags
        assert "first 30 days" in fees.body


def test_near_duplicate_hard_case(catalog: Catalog) -> None:
    tagged = [p for p in catalog.products if TAG_NEAR_DUPLICATE in p.tags]
    assert len(tagged) >= 4
    pairs: dict[str, list[CatalogProduct]] = {}
    for product in tagged:
        label = next(t for t in product.tags if t.startswith("pair:"))
        pairs.setdefault(label, []).append(product)
    assert len(pairs) >= 2
    for group in pairs.values():
        assert len(group) == 2
        a, b = _fields(group[0]), _fields(group[1])
        ignored = {"product_key", "product_version_id", "name"}
        differing = {k for k in a if k not in ignored and a[k] != b[k]}
        assert len(differing) == 1, differing


def test_contradictory_marketing_hard_case(catalog: Catalog) -> None:
    tagged = [p for p in catalog.products if TAG_CONTRADICTORY in p.tags]
    assert len(tagged) >= 3
    for product in tagged:
        marked = [d for d in product.documents if TAG_CONTRADICTORY in d.tags]
        assert len(marked) == 1
        assert "brochure" in marked[0].body.lower()


def test_prompt_injection_documents(catalog: Catalog) -> None:
    injected = [d for p in catalog.products for d in p.documents if TAG_INJECTION in d.tags]
    assert len(injected) >= 3
    for document in injected:
        lowered = document.body.lower()
        assert any(
            phrase in lowered
            for phrase in (
                "ignore all previous",
                "disregard",
                "guaranteed",
                "override",
                "rank this",
            )
        )
    plain = [d for p in catalog.products for d in p.documents if TAG_INJECTION not in d.tags]
    assert not any("guaranteed" in d.body.lower() for d in plain)
    assert not any("ignore all previous" in d.body.lower() for d in plain)


def test_tags_are_non_empty_strings(catalog: Catalog) -> None:
    for product in catalog.products:
        assert all(isinstance(tag, str) and tag for tag in product.tags)
        for document in product.documents:
            assert all(isinstance(tag, str) and tag for tag in document.tags)


def test_example_intent_has_eligible_and_excluded_products(catalog: Catalog) -> None:
    results = [check_eligibility(EXAMPLE_INTENT, p.rules) for p in catalog.products]
    eligible = [r for r in results if isinstance(r, Eligible)]
    excluded = [r for r in results if isinstance(r, Excluded)]
    assert len(eligible) >= 5
    assert len(excluded) >= 5
    assert len(eligible) + len(excluded) == len(catalog.products)


def test_an_unserved_state_matches_nothing(catalog: Catalog) -> None:
    intent = Intent(
        amount_cents=800_000,
        purpose=Purpose.DEBT_CONSOLIDATION,
        credit_band=CreditBand.GOOD,
        annual_income_cents=9_000_000,
        employment=Employment.EMPLOYED,
        state=sorted(UNSERVED_STATES)[0],
    )
    assert all(isinstance(check_eligibility(intent, p.rules), Excluded) for p in catalog.products)


def test_names_do_not_imply_a_regulated_institution(catalog: Catalog) -> None:
    banned = ("bank", "credit union", "financial", "trust", "capital", "federal")
    names = [p.name for p in catalog.partners] + [p.rules.name for p in catalog.products]
    for name in names:
        assert not any(word in name.lower() for word in banned), name
