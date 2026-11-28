"""Masking of personal identifiers in free text.

Detectors run in a fixed order and each replaces what it finds with a
placeholder such as ``[PHONE]``, so no two ever claim the same characters.
Only unambiguous shapes are masked: a number needs a valid checksum or a
label next to it, and a name needs a self-introduction. Anything doubtful
stays, because the loan facts in a message matter more than catching every
identifier. The limits are stated on each detector.

Only counts are reported, never the values that were found.
"""

import re
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum

__all__ = ["Redaction", "RedactionType", "redact"]


class RedactionType(StrEnum):
    SSN = "ssn"
    CARD = "card"
    BANK_ACCOUNT = "bank_account"
    ROUTING = "routing"
    EMAIL = "email"
    PHONE = "phone"
    DOB = "dob"
    ADDRESS = "address"
    NAME = "name"


@dataclass(frozen=True, slots=True)
class Redaction:
    """The text with identifiers masked, and how many of each type were found."""

    text: str
    counts: Mapping[RedactionType, int]


def _placeholder(kind: RedactionType) -> str:
    return f"[{kind.name}]"


# --- checksums ---------------------------------------------------------------------------


def _luhn_valid(digits: str) -> bool:
    total = 0
    for position, character in enumerate(reversed(digits)):
        digit = int(character)
        if position % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _aba_valid(digits: str) -> bool:
    weights = (3, 7, 1, 3, 7, 1, 3, 7, 1)
    return sum(int(d) * w for d, w in zip(digits, weights, strict=True)) % 10 == 0


# --- patterns that replace one group of a match ------------------------------------------


@dataclass(frozen=True, slots=True)
class _Rule:
    """A pattern whose ``value`` group is replaced when ``accept`` (if any) agrees."""

    kind: RedactionType
    pattern: re.Pattern[str]
    accept: Callable[[str], bool] | None = None


def _labelled(label: str, gap: int, value: str) -> re.Pattern[str]:
    """``label``, then up to ``gap`` characters with no digits, then ``value``."""
    return re.compile(
        rf"\b(?:{label})\b[^\d\n]{{0,{gap}}}?(?<![\d$])(?P<value>{value})(?!\d)", re.IGNORECASE
    )


_EMAIL = _Rule(
    RedactionType.EMAIL,
    re.compile(r"(?P<value>[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)"),
)

# Nine digits right after "routing" or "ABA" that satisfy the ABA checksum.
_ROUTING = _Rule(RedactionType.ROUTING, _labelled("routing|aba", 30, r"\d{9}"), _aba_valid)

# Six to seventeen digits right after "account" or "acct". Digits that follow "$" are an amount.
_BANK_ACCOUNT = _Rule(RedactionType.BANK_ACCOUNT, _labelled("account|acct", 30, r"\d{6,17}"))

_SSN_DASHED = _Rule(
    RedactionType.SSN, re.compile(r"(?<![\d-])(?P<value>\d{3}-\d{2}-\d{4})(?![\d-])")
)
# Nine bare digits are only an SSN when labelled as one.
_SSN_LABELLED = _Rule(RedactionType.SSN, _labelled("ssn|social security", 20, r"\d{9}"))

# US formats only. Ten bare digits are a phone number only when labelled as one.
_PHONE_FORMATTED = _Rule(
    RedactionType.PHONE,
    re.compile(
        r"(?<![\w$])(?P<value>(?:\+?1[ .-]?)?(?:\(\d{3}\)[ .-]?|\d{3}[ .-])\d{3}[ .-]\d{4})(?!\d)"
    ),
)
_PHONE_LABELLED = _Rule(
    RedactionType.PHONE, _labelled(r"(?:phone|call|cell|tel)[a-z]*", 20, r"\d{10}")
)

_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DATE = (
    r"\d{4}-\d{1,2}-\d{1,2}"
    r"|\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}"
    rf"|{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH},?\s+\d{{4}}"
)
# A full date within 25 characters after a birth label. A year alone stays.
_DOB = _Rule(
    RedactionType.DOB,
    re.compile(
        rf"\b(?:born|dob|date of birth|birthday)\b.{{0,25}}?\b(?P<value>{_DATE})(?!\d)",
        re.IGNORECASE,
    ),
)

_STREET_SUFFIXES = (
    "street|st|avenue|ave|road|rd|lane|ln|drive|dr|boulevard|blvd|court|ct|way|place|pl"
    "|terrace|circle"
)
# Words that open or continue a loan sentence and cannot be part of a street name, so that
# "8000 to fix my road" is not read as an address.
_NOT_STREET_WORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "my",
        "our",
        "your",
        "his",
        "her",
        "their",
        "its",
        "and",
        "or",
        "but",
        "so",
        "if",
        "as",
        "than",
        "then",
        "of",
        "in",
        "on",
        "at",
        "by",
        "with",
        "from",
        "into",
        "over",
        "under",
        "about",
        "around",
        "per",
        "to",
        "for",
        "i",
        "me",
        "we",
        "you",
        "it",
        "is",
        "are",
        "was",
        "be",
        "been",
        "that",
        "this",
        "these",
        "those",
        "not",
        "no",
        "need",
        "want",
        "borrow",
        "owe",
        "pay",
        "paid",
        "have",
        "has",
        "had",
        "make",
        "made",
        "earn",
        "get",
        "take",
        "cover",
        "fix",
        "buy",
        "use",
        "k",
        "month",
        "months",
        "year",
        "years",
        "day",
        "days",
        "week",
        "weeks",
        "dollar",
        "dollars",
        "bucks",
        "usd",
        "percent",
        "apr",
        "credit",
        "score",
        "loan",
        "loans",
        "income",
        "payment",
        "payments",
        "term",
        "rate",
        "debt",
        "bill",
        "bills",
    ]
)
_STREET_WORD = re.compile(r"(?:\d+(?:st|nd|rd|th)|[A-Za-z][A-Za-z'-]*)")
_ADDRESS = re.compile(
    rf"(?<![\w$,.])(?P<value>\d{{1,6}}(?:\s+(?P<words>(?:\S+\s+){{0,3}}?))(?:{_STREET_SUFFIXES}))\b",
    re.IGNORECASE,
)

_UPPER = "A-ZÀ-ÖØ-Þ"
_LOWER = "a-zß-öø-ÿ"
_APOSTROPHE = "['\u2019]"
# One capitalised word: Ana, Ana-Maria, O'Neil. A word that runs on (Self-employed) is no match.
_CAPITALISED_WORD = (
    rf"(?:[{_UPPER}](?:{_APOSTROPHE}[{_UPPER}])?[{_LOWER}]+(?:-[{_UPPER}][{_LOWER}]+)?)"
    r"(?![\w'\u2019-])"
)
_NAME = re.compile(
    rf"\b(?P<lead>(?i:my name(?:{_APOSTROPHE}s| is)|this is|i(?:{_APOSTROPHE}m| am)))\s+"
    rf"(?P<first>{_CAPITALISED_WORD})(?P<rest>\s+(?P<second>{_CAPITALISED_WORD}))?"
)
_STATE_NAMES = (
    "Alabama Alaska Arizona Arkansas California Colorado Connecticut Delaware Florida Georgia "
    "Hawaii Idaho Illinois Indiana Iowa Kansas Kentucky Louisiana Maine Maryland Massachusetts "
    "Michigan Minnesota Mississippi Missouri Montana Nebraska Nevada New Hampshire Jersey Mexico "
    "York North Carolina Dakota Ohio Oklahoma Oregon Pennsylvania Rhode Island South Tennessee "
    "Texas Utah Vermont Virginia Washington West Wisconsin Wyoming District of Columbia"
)
# Words that follow "I'm" or "this is" in a loan request without being a name.
_NOT_NAMES = frozenset(
    word.lower()
    for word in (
        f"{_STATE_NAMES} Excellent Good Fair Poor Great Bad Average Unsure Decent Okay Ok "
        "Employed Unemployed Self Retired Student Working Looking Hoping Trying Currently "
        "Planning Thinking Wanting Needing Applying Seeking Single Married Divorced Widowed "
        "Disabled Unable Not Very Just Also Still Now Here There Fine Urgent Important "
        "Sorry Happy Ready Sure Interested Based Living Located Over Under Between Behind "
        "Monday Tuesday Wednesday Thursday Friday Saturday Sunday "
        "January February March April May June July August September October November December "
        "A An The My Our It In At On To For From With And But Or If So As Of I We You"
    ).split()
)


def _apply(text: str, rule: _Rule, counts: Counter[RedactionType]) -> str:
    def replace(found: re.Match[str]) -> str:
        if rule.accept is not None and not rule.accept(found.group("value")):
            return found.group(0)
        counts[rule.kind] += 1
        start, end = found.span("value")
        whole, offset = found.group(0), found.start()
        return f"{whole[: start - offset]}{_placeholder(rule.kind)}{whole[end - offset :]}"

    return rule.pattern.sub(replace, text)


# --- cards -------------------------------------------------------------------------------

_DIGIT_RUN = re.compile(r"(?<!\d)\d+(?:[ -]\d+)*(?!\d)")
_DIGIT_GROUP = re.compile(r"\d+")
_CARD_DIGITS = range(13, 20)


def _card_shaped(lengths: list[int]) -> bool:
    """One block of digits, or 4-4-4-4 (the last group may be short), 4-6-5 or 4-6-4."""
    if len(lengths) == 1:
        return True
    if lengths in ([4, 6, 5], [4, 6, 4]):
        return True
    return lengths[0] == 4 and all(n == 4 for n in lengths[1:-1]) and lengths[-1] <= 4


def _card_end(run: str, groups: list[tuple[int, int]], first: int) -> int | None:
    """Index of the last group of the longest card number that starts at group ``first``."""
    digits = ""
    lengths: list[int] = []
    last: int | None = None
    for index in range(first, len(groups)):
        block = run[groups[index][0] : groups[index][1]]
        digits += block
        lengths.append(len(block))
        if len(digits) > _CARD_DIGITS[-1]:
            break
        if len(digits) in _CARD_DIGITS and _card_shaped(lengths) and _luhn_valid(digits):
            last = index
    return last


def _mask_cards(text: str, counts: Counter[RedactionType]) -> str:
    """Mask 13 to 19 digits, optionally grouped by single spaces or dashes, that pass Luhn."""

    def replace(found: re.Match[str]) -> str:
        run = found.group(0)
        groups = [group.span() for group in _DIGIT_GROUP.finditer(run)]
        pieces: list[str] = []
        cursor = 0
        index = 0
        while index < len(groups):
            last = _card_end(run, groups, index)
            if last is None:
                index += 1
                continue
            pieces.append(run[cursor : groups[index][0]])
            pieces.append(_placeholder(RedactionType.CARD))
            cursor = groups[last][1]
            counts[RedactionType.CARD] += 1
            index = last + 1
        pieces.append(run[cursor:])
        return "".join(pieces)

    return _DIGIT_RUN.sub(replace, text)


# --- addresses and names -----------------------------------------------------------------


def _mask_addresses(text: str, counts: Counter[RedactionType]) -> str:
    """Mask a house number, one to three street-name words and a street suffix."""

    def replace(found: re.Match[str]) -> str:
        words = found.group("words").split()
        # A street needs a name between the number and the suffix.
        named = bool(words) and all(
            _STREET_WORD.fullmatch(w) and w.lower() not in _NOT_STREET_WORDS for w in words
        )
        if not named:
            return found.group(0)
        counts[RedactionType.ADDRESS] += 1
        return _placeholder(RedactionType.ADDRESS)

    return _ADDRESS.sub(replace, text)


def _mask_names(text: str, counts: Counter[RedactionType]) -> str:
    """Mask a name that follows "my name is", "this is" or "I'm" / "I am".

    "I'm" and "I am" need two capitalised words, so "I'm Ana" alone stays. Names written
    in lower case or all capitals are not recognised.
    """

    def replace(found: re.Match[str]) -> str:
        first, second = found.group("first"), found.group("second")
        if first.lower() in _NOT_NAMES:
            return found.group(0)
        two_words = second is not None and second.lower() not in _NOT_NAMES
        if found.group("lead").lower().startswith("i") and not two_words:
            return found.group(0)
        counts[RedactionType.NAME] += 1
        kept = "" if two_words or second is None else found.group("rest")
        return f"{found.group('lead')} {_placeholder(RedactionType.NAME)}{kept}"

    return _NAME.sub(replace, text)


def redact(text: str) -> Redaction:
    """Mask identifiers in ``text``; see the module notes for what is and is not found."""
    counts: Counter[RedactionType] = Counter()
    result = _apply(text, _EMAIL, counts)
    result = _mask_cards(result, counts)
    result = _apply(result, _ROUTING, counts)
    result = _apply(result, _BANK_ACCOUNT, counts)
    result = _apply(result, _SSN_DASHED, counts)
    result = _apply(result, _SSN_LABELLED, counts)
    result = _apply(result, _PHONE_FORMATTED, counts)
    result = _apply(result, _PHONE_LABELLED, counts)
    result = _apply(result, _DOB, counts)
    result = _mask_addresses(result, counts)
    result = _mask_names(result, counts)
    return Redaction(text=result, counts=dict(counts))
