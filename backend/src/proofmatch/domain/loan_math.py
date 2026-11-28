"""Loan math: payment, fee, total cost and APR, exact to the cent.

All money is integer cents and all rates are ``Decimal`` percentages (``12`` means 12%).
The final payment is not adjusted for rounding residue, and these figures are not a legal
disclosure calculation.
"""

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from proofmatch.domain.money import MATH_CONTEXT, round_half_up_cents

__all__ = [
    "LoanFigures",
    "Payoff",
    "apr_pct",
    "fee_cents",
    "monthly_payment_cents",
    "payoff_with_extra",
    "price_loan",
]

_ZERO = Decimal(0)
_HUNDRED = Decimal(100)
_TWELVE = Decimal(12)
_TWO = Decimal(2)

_APR_CEILING_PCT = Decimal(200)
_APR_PRECISION_PCT = Decimal("0.0001")
_APR_PLACES = Decimal("0.001")


@dataclass(frozen=True, slots=True)
class LoanFigures:
    """Everything a client shows about one priced loan, computed once and never re-derived."""

    amount_cents: int
    term_months: int
    interest_rate: Decimal
    fee_cents: int
    net_received_cents: int
    monthly_payment_cents: int
    total_paid_cents: int
    total_cost_cents: int
    apr: Decimal


@dataclass(frozen=True, slots=True)
class Payoff:
    """How long a loan takes to pay off and the interest it costs along the way."""

    months_to_payoff: int
    total_interest_cents: int


def _require_int(name: str, value: int, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")


def _require_pct(name: str, value: Decimal) -> None:
    if not isinstance(value, Decimal) or not value.is_finite() or value < _ZERO:
        raise ValueError(f"{name} must be a finite non-negative Decimal")


def monthly_payment_cents(principal_cents: int, annual_rate_pct: Decimal, months: int) -> int:
    """Level monthly payment, rounded half up to the cent; ``P / n`` at a zero rate."""
    _require_int("principal_cents", principal_cents, minimum=1)
    _require_int("months", months, minimum=1)
    _require_pct("annual_rate_pct", annual_rate_pct)
    principal = Decimal(principal_cents)
    if annual_rate_pct == _ZERO:
        return round_half_up_cents(MATH_CONTEXT.divide(principal, Decimal(months)))
    monthly_rate = MATH_CONTEXT.divide(annual_rate_pct, _HUNDRED * _TWELVE)
    discount = MATH_CONTEXT.power(MATH_CONTEXT.add(1, monthly_rate), -months)
    exact = MATH_CONTEXT.divide(
        MATH_CONTEXT.multiply(principal, monthly_rate), MATH_CONTEXT.subtract(1, discount)
    )
    return round_half_up_cents(exact)


def fee_cents(principal_cents: int, fee_pct: Decimal) -> int:
    """Origination fee as a percentage of the principal, rounded half up to the cent."""
    _require_int("principal_cents", principal_cents, minimum=0)
    _require_pct("fee_pct", fee_pct)
    return round_half_up_cents(
        MATH_CONTEXT.divide(MATH_CONTEXT.multiply(Decimal(principal_cents), fee_pct), _HUNDRED)
    )


def apr_pct(net_received_cents: int, monthly_payment_cents: int, months: int) -> Decimal:
    """Annual rate in percent that equates the payments to the net received, to three decimals.

    Solved by bisection between 0% and 200%, stopping when the bracket is narrower than
    0.0001 percentage points. A result below zero (payments rounded down) is reported as 0,
    and one above the ceiling as 200.
    """
    _require_int("net_received_cents", net_received_cents, minimum=1)
    _require_int("monthly_payment_cents", monthly_payment_cents, minimum=1)
    _require_int("months", months, minimum=1)
    ctx = MATH_CONTEXT
    net = Decimal(net_received_cents)
    payment = Decimal(monthly_payment_cents)
    low, high = _ZERO, _APR_CEILING_PCT
    while high - low >= _APR_PRECISION_PCT:
        mid = ctx.divide(ctx.add(low, high), _TWO)
        monthly_rate = ctx.divide(mid, _HUNDRED * _TWELVE)
        annuity = ctx.divide(
            ctx.subtract(1, ctx.power(ctx.add(1, monthly_rate), -months)), monthly_rate
        )
        if ctx.multiply(payment, annuity) > net:
            low = mid
        else:
            high = mid
    return ctx.divide(ctx.add(low, high), _TWO).quantize(
        _APR_PLACES, rounding=ROUND_HALF_UP, context=ctx
    )


def payoff_with_extra(
    principal_cents: int, annual_rate_pct: Decimal, months: int, extra_monthly_cents: int
) -> Payoff:
    """Pay a loan off month by month, adding a fixed extra amount to the scheduled payment.

    Each month's interest is the balance at the monthly rate, rounded half up to the cent. The
    payment is the scheduled level payment for ``months`` plus the extra, and the final payment
    is whatever balance and interest remain. With no extra the payoff takes exactly ``months``.
    """
    _require_int("principal_cents", principal_cents, minimum=1)
    _require_int("months", months, minimum=1)
    _require_int("extra_monthly_cents", extra_monthly_cents, minimum=0)
    _require_pct("annual_rate_pct", annual_rate_pct)
    payment = monthly_payment_cents(principal_cents, annual_rate_pct, months) + extra_monthly_cents
    monthly_rate = MATH_CONTEXT.divide(annual_rate_pct, _HUNDRED * _TWELVE)
    balance = principal_cents
    total_interest = 0
    month = 0
    while True:
        month += 1
        interest = round_half_up_cents(MATH_CONTEXT.multiply(Decimal(balance), monthly_rate))
        total_interest += interest
        if month == months or balance + interest <= payment:
            return Payoff(months_to_payoff=month, total_interest_cents=total_interest)
        balance += interest - payment


def price_loan(
    principal_cents: int, annual_rate_pct: Decimal, fee_pct: Decimal, months: int
) -> LoanFigures:
    """Price a loan: the fee comes out of the proceeds, interest is paid on the full principal."""
    payment = monthly_payment_cents(principal_cents, annual_rate_pct, months)
    fee = fee_cents(principal_cents, fee_pct)
    net_received = principal_cents - fee
    if net_received <= 0:
        raise ValueError("fee_pct leaves nothing to receive")
    total_paid = payment * months
    return LoanFigures(
        amount_cents=principal_cents,
        term_months=months,
        interest_rate=annual_rate_pct,
        fee_cents=fee,
        net_received_cents=net_received,
        monthly_payment_cents=payment,
        total_paid_cents=total_paid,
        total_cost_cents=total_paid - net_received,
        apr=apr_pct(net_received, payment, months),
    )
