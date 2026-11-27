"""Deterministic generator of the synthetic catalog.

``generate_catalog`` is pure: the same seed always gives the same partners, products, documents
and identifiers. It reads no clock, no global random state and no environment.
"""

import json
import random
import uuid
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Any, Final

from proofmatch.domain.catalog import ProductRules, catalog_version, rules_as_plain
from proofmatch.domain.intent import US_STATES, CreditBand, Employment, Purpose
from proofmatch.seed.documents import (
    TAG_CONDITIONAL_FEE,
    TAG_CONTRADICTORY,
    TAG_INJECTION,
    TAG_NEAR_DUPLICATE,
    CatalogDocument,
    DocumentOptions,
    render_documents,
)
from proofmatch.seed.names import NEAR_DUPLICATE_SUFFIX, PARTNER_NAMES, PRODUCT_TITLES

__all__ = [
    "DEFAULT_SEED",
    "TAG_CONDITIONAL_FEE",
    "TAG_CONTRADICTORY",
    "TAG_INJECTION",
    "TAG_NEAR_DUPLICATE",
    "UNSERVED_STATES",
    "Catalog",
    "CatalogDocument",
    "CatalogPartner",
    "CatalogProduct",
    "document_id",
    "generate_catalog",
    "partner_id",
    "product_id",
]

DEFAULT_SEED: Final = 20261127

#: No product is offered in these states, so a request from one of them matches nothing.
UNSERVED_STATES: Final = frozenset({"AK", "HI", "VT"})

_SERVED_STATES: Final = tuple(sorted(US_STATES - UNSERVED_STATES))

# Identifiers are derived from natural keys so that every run, on every machine, agrees.
_NAMESPACE: Final = uuid.UUID("7f1c2a9e-4b3d-4f6a-8c15-2d9e0b7a6c41")

# Positions in the product list (partner by partner) that carry a deliberate hard case.
# The near-duplicate pairs sit at 1/8, 18/25 and 35/42 and are left alone by the others.
_CONDITIONAL_FEE_AT: Final = frozenset({3, 11, 20, 28, 37, 45})
_MARKETING_CONFLICT_AT: Final = frozenset({5, 16, 26, 40, 47})
_INJECTION_AT: Final = {2: "terms", 14: "eligibility", 29: "fees", 41: "prepayment", 48: "terms"}

_STEADY: Final = 1  # index of the archetype that gets a near-duplicate twin
_PAIR_KINDS: Final = ("prepayment", "terms", "fees")  # the document that states the difference
_ALL_PURPOSES: Final = frozenset(Purpose)
_ALL_EMPLOYMENT: Final = frozenset(Employment)
_WORKING: Final = frozenset({Employment.EMPLOYED, Employment.SELF_EMPLOYED, Employment.RETIRED})
_EXCEPT_UNEMPLOYED: Final = _ALL_EMPLOYMENT - {Employment.UNEMPLOYED}


def partner_id(partner_key: str) -> uuid.UUID:
    return uuid.uuid5(_NAMESPACE, f"partner:{partner_key}")


def product_id(product_key: str) -> uuid.UUID:
    return uuid.uuid5(_NAMESPACE, f"product:{product_key}")


def _version_id(product_key: str, version: int) -> uuid.UUID:
    return uuid.uuid5(_NAMESPACE, f"version:{product_key}:{version}")


def document_id(product_key: str, version: int, kind: str) -> uuid.UUID:
    return uuid.uuid5(_NAMESPACE, f"document:{product_key}:{version}:{kind}")


@dataclass(frozen=True, slots=True)
class CatalogPartner:
    key: str
    name: str


@dataclass(frozen=True, slots=True)
class CatalogProduct:
    """One current product version with its documents and its hard-case tags."""

    rules: ProductRules
    documents: tuple[CatalogDocument, ...]
    tags: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Catalog:
    seed: int
    partners: tuple[CatalogPartner, ...]
    products: tuple[CatalogProduct, ...]

    @property
    def version(self) -> str:
        """12 hex characters identifying the catalog's content."""
        return catalog_version(
            [(partner.key, partner.name) for partner in self.partners],
            [product.rules for product in self.products],
            [
                (product.rules.product_version_id, document.kind, document.content_hash)
                for product in self.products
                for document in product.documents
            ],
        )

    def to_json(self) -> str:
        """The whole catalog, documents included, as canonical JSON."""
        payload: dict[str, Any] = {
            "seed": self.seed,
            "partners": [{"key": p.key, "name": p.name} for p in self.partners],
            "products": [
                {
                    "rules": rules_as_plain(product.rules),
                    "tags": list(product.tags),
                    "documents": [
                        {
                            "kind": d.kind,
                            "title": d.title,
                            "body": d.body,
                            "content_hash": d.content_hash,
                            "tags": list(d.tags),
                        }
                        for d in product.documents
                    ],
                }
                for product in self.products
            ],
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


@dataclass(frozen=True, slots=True)
class _Archetype:
    """The ranges one kind of product is drawn from. Rates and fees are in thousandths of a
    percent, amounts and incomes in whole dollars, late fees in cents."""

    amounts: tuple[tuple[int, int], ...]
    terms: tuple[tuple[int, ...], ...]
    bands: tuple[CreditBand, ...]
    rate_low: tuple[int, ...]
    rate_span: tuple[int, ...]
    fee_min: tuple[int, ...]
    fee_max: tuple[int, ...]
    dti: tuple[int, ...]
    income: tuple[int, ...]
    late_fees: tuple[int, ...]
    prepay_pct: int
    sponsored_pct: int
    purposes: frozenset[Purpose]
    employment: frozenset[Employment]


_P = CreditBand
_ARCHETYPES: Final = (
    # starter
    _Archetype(
        amounts=((1000, 5000), (1000, 8000), (1500, 10000)),
        terms=((12, 24, 36), (12, 24, 36, 48)),
        bands=(_P.POOR, _P.FAIR),
        rate_low=(22000, 24000, 26000),
        rate_span=(8000, 10000, 12000),
        fee_min=(0, 500, 1000),
        fee_max=(5000, 6500, 8000),
        dti=(450, 500),
        income=(12000, 15000, 18000),
        late_fees=(2500, 3000, 3500),
        prepay_pct=10,
        sponsored_pct=20,
        purposes=_ALL_PURPOSES,
        employment=_EXCEPT_UNEMPLOYED,
    ),
    # steady
    _Archetype(
        amounts=((2000, 15000), (2500, 20000), (3000, 25000)),
        terms=((24, 36, 48), (24, 36, 48, 60)),
        bands=(_P.FAIR, _P.GOOD),
        rate_low=(11000, 13000, 15000),
        rate_span=(9000, 11000, 14000),
        fee_min=(0, 500, 1000),
        fee_max=(3000, 4000, 5000),
        dti=(430, 450),
        income=(24000, 28000, 32000),
        late_fees=(1500, 2500),
        prepay_pct=30,
        sponsored_pct=15,
        purposes=_ALL_PURPOSES,
        employment=_WORKING,
    ),
    # prime
    _Archetype(
        amounts=((5000, 35000), (8000, 50000), (10000, 50000)),
        terms=((36, 48, 60), (36, 48, 60, 72), (24, 36, 48, 60, 72, 84)),
        bands=(_P.EXCELLENT, _P.GOOD),
        rate_low=(4990, 5900, 6900),
        rate_span=(5000, 7000, 9000),
        fee_min=(0,),
        fee_max=(0, 1000, 2500),
        dti=(350, 400),
        income=(48000, 60000, 72000),
        late_fees=(0, 1500),
        prepay_pct=0,
        sponsored_pct=25,
        purposes=_ALL_PURPOSES,
        employment=_WORKING,
    ),
    # consolidation
    _Archetype(
        amounts=((4000, 30000), (5000, 40000), (2500, 25000)),
        terms=((24, 36, 48, 60), (36, 48, 60, 72)),
        bands=(_P.FAIR, _P.GOOD, _P.FAIR),
        rate_low=(9000, 12000, 16000),
        rate_span=(10000, 14000, 18000),
        fee_min=(500, 1000, 1500),
        fee_max=(4000, 5000, 6000),
        dti=(400, 430, 450),
        income=(24000, 30000, 36000),
        late_fees=(2500, 3000),
        prepay_pct=40,
        sponsored_pct=25,
        purposes=frozenset({Purpose.DEBT_CONSOLIDATION, Purpose.OTHER}),
        employment=_EXCEPT_UNEMPLOYED,
    ),
    # home
    _Archetype(
        amounts=((5000, 50000), (7500, 40000)),
        terms=((36, 60, 84), (24, 48, 60, 84), (36, 48, 60, 72, 84)),
        bands=(_P.GOOD, _P.FAIR),
        rate_low=(7000, 10000, 13000),
        rate_span=(10000, 12000, 14000),
        fee_min=(0, 1000),
        fee_max=(2000, 3000, 4000),
        dti=(430, 450),
        income=(36000, 45000),
        late_fees=(0, 2000),
        prepay_pct=20,
        sponsored_pct=15,
        purposes=frozenset({Purpose.HOME_IMPROVEMENT, Purpose.MAJOR_PURCHASE}),
        employment=_WORKING,
    ),
    # medical
    _Archetype(
        amounts=((1000, 10000), (1000, 15000), (2000, 20000)),
        terms=((12, 24, 36), (12, 24, 36, 48)),
        bands=(_P.POOR, _P.FAIR, _P.FAIR),
        rate_low=(15000, 18000, 20000),
        rate_span=(6000, 9000, 12000),
        fee_min=(0,),
        fee_max=(0, 500, 1500),
        dti=(450, 500),
        income=(12000, 18000),
        late_fees=(0, 1500, 2500),
        prepay_pct=0,
        sponsored_pct=10,
        purposes=frozenset({Purpose.MEDICAL, Purpose.OTHER}),
        employment=_ALL_EMPLOYMENT,
    ),
    # flexible
    _Archetype(
        amounts=((2000, 25000), (3000, 30000)),
        terms=((12, 24, 36, 48, 60), (24, 36, 48, 60)),
        bands=(_P.FAIR, _P.GOOD),
        rate_low=(12000, 15000, 18000),
        rate_span=(10000, 15000, 20000),
        fee_min=(500, 1000),
        fee_max=(4000, 5000, 6000),
        dti=(430, 450, 480),
        income=(24000, 30000),
        late_fees=(2500, 3500),
        prepay_pct=35,
        sponsored_pct=30,
        purposes=_ALL_PURPOSES,
        employment=_ALL_EMPLOYMENT,
    ),
    # self-employed
    _Archetype(
        amounts=((3000, 35000), (5000, 45000)),
        terms=((24, 36, 48, 60), (12, 24, 36, 48, 60, 72)),
        bands=(_P.FAIR, _P.GOOD, _P.POOR),
        rate_low=(14000, 17000, 21000),
        rate_span=(9000, 12000, 15000),
        fee_min=(1000, 1500, 2000),
        fee_max=(5000, 6000, 7000),
        dti=(400, 430),
        income=(30000, 40000, 50000),
        late_fees=(2500, 3000),
        prepay_pct=25,
        sponsored_pct=20,
        purposes=_ALL_PURPOSES,
        employment=frozenset({Employment.SELF_EMPLOYED, Employment.EMPLOYED}),
    ),
)

# Added to every rate of a partner's products (thousandths of a percent).
_RATE_SHIFT: Final = {
    "brindlewick": 0,
    "saltmarrow": 1500,
    "fernhollow": -1000,
    "cindergale": 3000,
    "mossquill": -2000,
    "larkspindle": 800,
}
_RATE_FLOOR: Final = 4990
_RATE_CEILING: Final = 35990
_MAX_LOW_RATE: Final = 30000


def _milli(value: int) -> Decimal:
    """Thousandths as an exact three-decimal ``Decimal``: 4990 is ``4.990``."""
    return Decimal(value).scaleb(-3)


@dataclass(frozen=True, slots=True)
class _Draft:
    rules: ProductRules
    options: DocumentOptions
    tags: tuple[str, ...] = ()


def _draw_states(rng: random.Random) -> frozenset[str]:
    if rng.randrange(100) < 55:
        excluded = rng.sample(_SERVED_STATES, k=rng.randint(2, 6))
        return frozenset(_SERVED_STATES) - frozenset(excluded)
    return frozenset(rng.sample(_SERVED_STATES, k=rng.randint(14, 28)))


def _draw_rules(
    rng: random.Random, partner_key: str, title: str, archetype: _Archetype
) -> ProductRules:
    product_key = f"{partner_key}-{title.lower().replace(' ', '-')}"
    low_amount, high_amount = rng.choice(archetype.amounts)
    terms = rng.choice(archetype.terms)
    band = rng.choice(archetype.bands)
    shift = _RATE_SHIFT[partner_key]
    rate_low = min(max(rng.choice(archetype.rate_low) + shift, _RATE_FLOOR), _MAX_LOW_RATE)
    rate_high = min(rate_low + rng.choice(archetype.rate_span), _RATE_CEILING)
    fee_min = rng.choice(archetype.fee_min)
    fee_max = max(rng.choice(archetype.fee_max), fee_min)
    dti = rng.choice(archetype.dti)
    income = rng.choice(archetype.income)
    late_fee = rng.choice(archetype.late_fees)
    prepayment = rng.randrange(100) < archetype.prepay_pct
    sponsored = rng.randrange(100) < archetype.sponsored_pct
    return ProductRules(
        partner_key=partner_key,
        product_key=product_key,
        product_version_id=_version_id(product_key, 1),
        version=1,
        name=f"{dict(PARTNER_NAMES)[partner_key]} {title}",
        min_amount_cents=low_amount * 100,
        max_amount_cents=high_amount * 100,
        terms_months=terms,
        min_credit_band=band,
        min_annual_income_cents=income * 100,
        max_dti=_milli(dti),
        allowed_states=_draw_states(rng),
        allowed_purposes=archetype.purposes,
        allowed_employment=archetype.employment,
        rate_min=_milli(rate_low),
        rate_max=_milli(rate_high),
        fee_pct_min=_milli(fee_min),
        fee_pct_max=_milli(fee_max),
        prepayment_penalty=prepayment,
        late_fee_cents=late_fee,
        sponsored=sponsored,
    )


def _draw_options(rng: random.Random) -> DocumentOptions:
    return DocumentOptions(
        funding_days=rng.randint(1, 5),
        penalty_pct=rng.choice((1, 2, 3)),
        penalty_months=rng.choice((6, 12, 18)),
    )


def _with_twin(base: _Draft, pair: int) -> tuple[_Draft, _Draft]:
    """``base`` and a twin that differs from it in exactly one rule, both tagged as a pair."""
    rules = base.rules
    key = f"{rules.product_key}-{NEAR_DUPLICATE_SUFFIX.lower()}"
    twin = replace(
        rules,
        product_key=key,
        product_version_id=_version_id(key, 1),
        name=f"{rules.name} {NEAR_DUPLICATE_SUFFIX}",
    )
    if pair == 0:
        rules = replace(rules, prepayment_penalty=False)
        twin = replace(twin, prepayment_penalty=True)
    elif pair == 1:
        twin = replace(twin, max_amount_cents=rules.max_amount_cents + 500_000)
    else:
        twin = replace(twin, fee_pct_max=rules.fee_pct_max + Decimal(1))
    options = replace(base.options, near_duplicate_kind=_PAIR_KINDS[pair])
    tags = (TAG_NEAR_DUPLICATE, f"pair:{rules.product_key}")
    return (
        _Draft(rules=rules, options=options, tags=tags),
        _Draft(rules=twin, options=options, tags=tags),
    )


def generate_catalog(seed: int = DEFAULT_SEED) -> Catalog:
    """Six partners with eight or nine products each, and short documents for every product."""
    rng = random.Random(seed)  # noqa: S311 - reproducible data, not security
    drafts: list[_Draft] = []
    pair = 0
    for index, (partner_key, _name) in enumerate(PARTNER_NAMES):
        first = len(drafts)
        for title, archetype in zip(PRODUCT_TITLES[partner_key], _ARCHETYPES, strict=True):
            rules = _draw_rules(rng, partner_key, title, archetype)
            drafts.append(_Draft(rules=rules, options=_draw_options(rng)))
        if index % 2 == 0:
            drafts[first + _STEADY], twin = _with_twin(drafts[first + _STEADY], pair)
            drafts.append(twin)
            pair += 1

    partner_names = dict(PARTNER_NAMES)
    products: list[CatalogProduct] = []
    for position, draft in enumerate(drafts):
        rules, options, tags = draft.rules, draft.options, list(draft.tags)
        if position in _CONDITIONAL_FEE_AT:
            if rules.late_fee_cents == 0:
                rules = replace(rules, late_fee_cents=2500)
            options = replace(options, conditional_fee=True)
            tags.append(TAG_CONDITIONAL_FEE)
        if position in _MARKETING_CONFLICT_AT:
            options = replace(options, marketing_conflict=True)
            tags.append(TAG_CONTRADICTORY)
        if position in _INJECTION_AT:
            options = replace(options, injection=position, injection_kind=_INJECTION_AT[position])
            tags.append(TAG_INJECTION)
        include_funding = position % 3 != 2 or position in _MARKETING_CONFLICT_AT
        options = replace(options, include_funding=include_funding)
        documents = render_documents(partner_names[rules.partner_key], rules, options)
        products.append(CatalogProduct(rules=rules, documents=documents, tags=tuple(tags)))

    return Catalog(
        seed=seed,
        partners=tuple(CatalogPartner(key=key, name=name) for key, name in PARTNER_NAMES),
        products=tuple(products),
    )
