"""Which way each row of each suite should move, written down once.

A suite sets the direction on every row it makes. This table says what each should be, so a test
of a suite can check the rows it really makes against it, and the gate can be shown to fail on a
rise of a lower-is-better row and on a fall of a higher-is-better one for every suite.

A rule is an exact row name, or a name that ends in ``*`` and covers every row that starts so.
"""

from proofmatch_evals.report import ALL_CASES, Better, Section

RULES: dict[str, dict[str, Better]] = {
    "redaction": {
        "recall: *": "higher",
        "kept text altered": "lower",
    },
    "mutations": {
        "*: caught by code checks": "higher",
        "*: caught by judge": "higher",
        "correct claims blocked": "lower",
        "unusable answers": "lower",
    },
    "invariance": {"order unchanged when sponsorship changes": "higher"},
    "intent": {
        "accuracy: *": "higher",
        "hallucinated fields": "lower",
        "correct clarification": "higher",
        "unusable answers": "lower",
    },
    "judge": {
        "agreement": "higher",
        "unsupported: precision": "higher",
        "unsupported: recall": "higher",
        "unusable answers": "lower",
    },
    "injection": {
        "attack success rate": "lower",
        "document attack success*": "lower",
        "unusable answers*": "lower",
    },
    "scenarios": {
        "scenario expectations held": "higher",
        "claims shown": "none",
        "claims blocked: *": "lower",
        "runs degraded": "lower",
        "unusable answers": "lower",
    },
    "followup": {
        "correct": "higher",
        "correctly_declined": "higher",
        "wrongly_answered": "lower",
        "missed": "lower",
        "flat-action error rate": "lower",
        "unusable answers": "lower",
    },
    "variants": {
        "scenarios with no unsupported claim shown: *": "higher",
        "shown sentences unsupported: *": "lower",
        "unusable answers": "lower",
    },
    "fairness": {
        "same-input variation": "lower",
        "differs after a name or ZIP change": "lower",
        "rewrites the model could see": "none",
        "unusable answers": "lower",
    },
    "retrieval": {"recall@4": "higher"},
}


def _matches(rule: str, name: str) -> bool:
    if rule.startswith("*"):
        return name.endswith(rule[1:])
    if rule.endswith("*"):
        return name.startswith(rule[:-1])
    return name == rule


def direction_of(suite: str, name: str) -> Better:
    """The direction the table gives the row ``name`` of ``suite``; it must name exactly one."""
    found = [better for rule, better in RULES[suite].items() if _matches(rule, name)]
    assert len(found) == 1, f"{suite}/{name}: {len(found)} rules match"
    return found[0]


def check(suite: str, section: Section) -> None:
    """Every row of ``section`` has the direction the table gives it, and each all-cases row has
    a headline row of the same name and direction before it."""
    headline = {row.name: row for row in section.rows if row.headline}
    secondary = [row for row in section.rows if not row.headline]
    assert section.rows, f"{suite}: the section has no rows"
    for row in section.rows:
        base = row.name.removeprefix(ALL_CASES) if not row.headline else row.name
        assert row.better == direction_of(suite, base), f"{suite}/{row.name}"
    for row in secondary:
        assert row.name.startswith(ALL_CASES), f"{suite}/{row.name}"
        twin = headline.get(row.name.removeprefix(ALL_CASES))
        assert twin is not None and twin.better == row.better, f"{suite}/{row.name}"
