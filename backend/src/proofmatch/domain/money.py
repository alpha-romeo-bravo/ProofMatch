"""Money helpers: whole cents as ``int``, rates as ``Decimal``, rounding half up."""

from decimal import ROUND_HALF_UP, Context, Decimal

__all__ = ["CENT", "MATH_CONTEXT", "round_half_up_cents"]

CENT = Decimal(1)

#: Local arithmetic context for money and rate calculations. The global context is never touched.
MATH_CONTEXT = Context(prec=34)


def round_half_up_cents(value: Decimal) -> int:
    """Round an amount expressed in cents to a whole number of cents, halves away from zero."""
    return int(value.quantize(CENT, rounding=ROUND_HALF_UP, context=MATH_CONTEXT))
