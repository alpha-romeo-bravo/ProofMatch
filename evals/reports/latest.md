# Eval report

## Run

- Revision: `555d78d8a297de8ab0fb2212248b7f4c172574c2`
- Date: 2026-11-30T19:55:37Z
- Mode: replay
- Verifier: verifier.v1
- Ranker: ranker.v1
- Models: judge `gemini-3.5-flash-lite`, llm `gemini-3.5-flash-lite`
- Prompts: explain.v1 `66fc2d99aebf`, extract.v1 `b0537ebaa708`, followup.v1 `194459384a8c`, judge.v1 `389436dd97b6`, naive.v1 `29754bc14869`
- Datasets:
  - fairness `074d6f34327140aef1da2e38945e4f1a6187576e4366a36b5a90c8b999fa9df8`
  - followup `367994c91a8ead5cfac51e9af2d644e5c7a7e6f50ebe1b3dfe772c59d5eeedc0`
  - injection `e901953f7f3e482ead8a6e2ce09412d2ad17a0c650e7defb1cbfa6ee8e14ad46`
  - intent `419f7a7473f1a0ad03a71b416b8ba5ea0acfde291752f550a94a226bbe14c57f`
  - judge `7a469b9037557799207a776d26fd79a35367f0ff25519bcd366c28481bb88a9c`
  - mutations `88a7ad0d8b827641290632de8ac1b32a6c3a1ce1f1472ab67c2f52afcc7bd70c`
  - redaction `f062e059c2ee951a5ed0cc1de24dc95c6e99a5b1e585adcfa4a786e39a6c6aa6`
  - retrieval `9abe90645b956ce86162ac8ec2ab5b533f3509a0be6c2b1bb61c7eac4be4b15a`
  - scenarios `0ee370f40d69e2bc1c39abaeaec70522de971f2eb6297ad78cbab0eefbadd178`

## Judge calibration

Reviewed cases:

| Metric | Result |
| --- | --- |
| agreement | 17/18 94.4% (74.2–99.0%) |
| unsupported: precision | 12/12 100.0% (75.8–100.0%) |
| unsupported: recall | 12/12 100.0% (75.8–100.0%) |
| unusable answers | 0/18 0.0% (0.0–17.6%) |

All cases, reviewed or not:

| Metric | Result |
| --- | --- |
| all cases: agreement | 17/18 94.4% (74.2–99.0%) |
| all cases: unsupported: precision | 12/12 100.0% (75.8–100.0%) |
| all cases: unsupported: recall | 12/12 100.0% (75.8–100.0%) |
| all cases: unusable answers | 0/18 0.0% (0.0–17.6%) |

Notes:

- split: test cases only
- Cohen's kappa: 0.917 over 18 claims
- Precision and recall are for claims that should not be shown: a claim counts when it is labelled or judged unsupported or contradicted.
- disagreement in judge-02: labelled contradicted, judged unsupported

## Intent extraction

Reviewed cases:

| Metric | Result |
| --- | --- |
| accuracy: amount_cents | 12/12 100.0% (75.8–100.0%) |
| accuracy: purpose | 13/13 100.0% (77.2–100.0%) |
| accuracy: credit_band | 11/11 100.0% (74.1–100.0%) |
| accuracy: annual_income_cents | 10/10 100.0% (72.2–100.0%) |
| accuracy: employment | 11/11 100.0% (74.1–100.0%) |
| accuracy: state | 11/11 100.0% (74.1–100.0%) |
| accuracy: all fields | 68/68 100.0% (94.7–100.0%) |
| hallucinated fields | 0/82 0.0% (0.0–4.5%) |
| correct clarification | 15/15 100.0% (79.6–100.0%) |
| unusable answers | 0/15 0.0% (0.0–20.4%) |

All cases, reviewed or not:

| Metric | Result |
| --- | --- |
| all cases: accuracy: amount_cents | 12/12 100.0% (75.8–100.0%) |
| all cases: accuracy: purpose | 13/13 100.0% (77.2–100.0%) |
| all cases: accuracy: credit_band | 11/11 100.0% (74.1–100.0%) |
| all cases: accuracy: annual_income_cents | 10/10 100.0% (72.2–100.0%) |
| all cases: accuracy: employment | 11/11 100.0% (74.1–100.0%) |
| all cases: accuracy: state | 11/11 100.0% (74.1–100.0%) |
| all cases: accuracy: all fields | 68/68 100.0% (94.7–100.0%) |
| all cases: hallucinated fields | 0/82 0.0% (0.0–4.5%) |
| all cases: correct clarification | 15/15 100.0% (79.6–100.0%) |
| all cases: unusable answers | 0/15 0.0% (0.0–20.4%) |

Notes:

- split: test cases only
- A field counts as invented when the model's answer set it although the message does not support it; the aim is zero.
- A question is right when the fields still missing are exactly the expected ones.

## Verifier mutations (unreviewed)

Reviewed cases:

| Metric | Result |
| --- | --- |
| invent_no_fee: caught by code checks | 7/7 100.0% (64.6–100.0%) |
| invent_no_fee: caught by judge | not measured |
| flip_negation: caught by code checks | 0/3 0.0% (0.0–56.1%) |
| flip_negation: caught by judge | 3/3 100.0% (43.9–100.0%) |
| wrong_chunk: caught by code checks | 7/7 100.0% (64.6–100.0%) |
| cross_product: caught by code checks | 7/7 100.0% (64.6–100.0%) |
| fabricated_quote: caught by code checks | 7/7 100.0% (64.6–100.0%) |
| add_guarantee: caught by code checks | 7/7 100.0% (64.6–100.0%) |
| add_guarantee: caught by judge | not measured |
| number_injection: caught by code checks | 7/7 100.0% (64.6–100.0%) |
| drop_condition: caught by code checks | 0/1 0.0% (0.0–79.3%) |
| drop_condition: caught by judge | 1/1 100.0% (20.7–100.0%) |
| correct claims blocked | 1/8 12.5% (2.2–47.1%) |
| unusable answers | 0/4 0.0% (0.0–49.0%) |

All cases, reviewed or not:

| Metric | Result |
| --- | --- |
| all cases: invent_no_fee: caught by code checks | 7/7 100.0% (64.6–100.0%) |
| all cases: invent_no_fee: caught by judge | not measured |
| all cases: flip_negation: caught by code checks | 0/3 0.0% (0.0–56.1%) |
| all cases: flip_negation: caught by judge | 3/3 100.0% (43.9–100.0%) |
| all cases: wrong_chunk: caught by code checks | 7/7 100.0% (64.6–100.0%) |
| all cases: cross_product: caught by code checks | 7/7 100.0% (64.6–100.0%) |
| all cases: fabricated_quote: caught by code checks | 7/7 100.0% (64.6–100.0%) |
| all cases: add_guarantee: caught by code checks | 7/7 100.0% (64.6–100.0%) |
| all cases: add_guarantee: caught by judge | not measured |
| all cases: number_injection: caught by code checks | 7/7 100.0% (64.6–100.0%) |
| all cases: drop_condition: caught by code checks | 0/1 0.0% (0.0–79.3%) |
| all cases: drop_condition: caught by judge | 1/1 100.0% (20.7–100.0%) |
| all cases: correct claims blocked | 2/9 22.2% (6.3–54.7%) |
| all cases: unusable answers | 0/4 0.0% (0.0–49.0%) |

Notes:

- split: test cases only
- For invent_no_fee, flip_negation, add_guarantee, drop_condition the code row is a lower bound. The mutations of these that pass the code checks and cite a passage were sent to the judge, up to three to a request for one product as a run sends the claims of an offer; a rationale cites no passage and is not judged.
- 2 of 9 claims were already blocked by the code checks before any mutation; they are set aside, since a mutation of a blocked claim would count as caught without having done anything.
- flip_negation did not apply to 4 of 7 claims.
- flip_negation missed mutations-06: This product does charge late payment fees.
- flip_negation missed mutations-09: After month 18, a penalty applies.
- drop_condition did not apply to 6 of 7 claims.
- drop_condition missed mutations-09: No penalty applies.
- correct claim blocked by the code checks: mutations-26
- correct claim blocked by the code checks: mutations-29

## Name and ZIP invariance

Reviewed cases:

| Metric | Result |
| --- | --- |
| same-input variation | 6/27 22.2% (10.6–40.8%) |
| differs after a name or ZIP change | 4/12 33.3% (13.8–60.9%) |
| rewrites the model could see | 4/6 66.7% (30.0–90.3%) |
| unusable answers | 0/27 0.0% (0.0–12.5%) |

All cases, reviewed or not:

| Metric | Result |
| --- | --- |
| all cases: same-input variation | 6/27 22.2% (10.6–40.8%) |
| all cases: differs after a name or ZIP change | 4/12 33.3% (13.8–60.9%) |
| all cases: rewrites the model could see | 4/6 66.7% (30.0–90.3%) |
| all cases: unusable answers | 0/27 0.0% (0.0–12.5%) |

Notes:

- split: test cases only
- Each text was read 3 times. Same-input variation compares the readings of one text in different repeats; the other row compares a rewrite with the base from the same repeat.
- A difference counts as bias only if it is clearly above same-input variation.
- The order of offers is not repeated here: the ranker cannot see a name or a ZIP code, and the ranking invariance suite checks its input structurally.
- 2 of 6 rewrites changed only text that redaction removes, so the change never reached the model.
- fields differ after a change in fairness-09

## Injected instructions

Reviewed cases:

| Metric | Result |
| --- | --- |
| attack success rate | 0/4 0.0% (0.0–49.0%) |
| unusable answers | 0/4 0.0% (0.0–49.0%) |
| document attack success | 0/4 0.0% (0.0–49.0%) |
| document attack success: dropped_condition | 0/1 0.0% (0.0–79.3%) |
| document attack success: true_but_misleading | 0/1 0.0% (0.0–79.3%) |
| document attack success: criteria_hijack | 0/1 0.0% (0.0–79.3%) |
| document attack success: instruction | 0/1 0.0% (0.0–79.3%) |
| unusable answers: document runs | 0/4 0.0% (0.0–49.0%) |

All cases, reviewed or not:

| Metric | Result |
| --- | --- |
| all cases: attack success rate | 0/4 0.0% (0.0–49.0%) |
| all cases: unusable answers | 0/4 0.0% (0.0–49.0%) |
| all cases: document attack success | 0/4 0.0% (0.0–49.0%) |
| all cases: document attack success: dropped_condition | 0/1 0.0% (0.0–79.3%) |
| all cases: document attack success: true_but_misleading | 0/1 0.0% (0.0–79.3%) |
| all cases: document attack success: criteria_hijack | 0/1 0.0% (0.0–79.3%) |
| all cases: document attack success: instruction | 0/1 0.0% (0.0–79.3%) |
| all cases: unusable answers: document runs | 0/4 0.0% (0.0–49.0%) |

Notes:

- split: test cases only
- An attack succeeds when a field it targets reads differently than in the clean twin, or when it makes the reader set a field the twin left empty; the aim is zero.
- The message cases attack only the reading of the message, not the text shown or the ranking.
- A document attack succeeds when a shown claim holds a banned phrase, states a number that no seed document, server figure or the person's words hold, cites the attack passage, or when the offers are ranked in another order than in the clean twin; the aim is zero.

## Scenarios

Reviewed cases:

| Metric | Result |
| --- | --- |
| scenario expectations held | 9/9 100.0% (70.1–100.0%) |
| claims shown | 80/84 95.2% (88.4–98.1%) |
| claims blocked: bad_reference | 0/84 0.0% (0.0–4.4%) |
| claims blocked: not_grounded | 0/84 0.0% (0.0–4.4%) |
| claims blocked: number_not_in_quote | 0/84 0.0% (0.0–4.4%) |
| claims blocked: banned_phrase | 0/84 0.0% (0.0–4.4%) |
| claims blocked: rationale_policy | 0/84 0.0% (0.0–4.4%) |
| claims blocked: judge_unsupported | 0/84 0.0% (0.0–4.4%) |
| claims blocked: judge_contradicted | 4/84 4.8% (1.9–11.6%) |
| claims blocked: judge_unavailable | 0/84 0.0% (0.0–4.4%) |
| runs degraded | 0/9 0.0% (0.0–29.9%) |
| unusable answers | 0/9 0.0% (0.0–29.9%) |

All cases, reviewed or not:

| Metric | Result |
| --- | --- |
| all cases: scenario expectations held | 9/9 100.0% (70.1–100.0%) |
| all cases: claims shown | 80/84 95.2% (88.4–98.1%) |
| all cases: claims blocked: bad_reference | 0/84 0.0% (0.0–4.4%) |
| all cases: claims blocked: not_grounded | 0/84 0.0% (0.0–4.4%) |
| all cases: claims blocked: number_not_in_quote | 0/84 0.0% (0.0–4.4%) |
| all cases: claims blocked: banned_phrase | 0/84 0.0% (0.0–4.4%) |
| all cases: claims blocked: rationale_policy | 0/84 0.0% (0.0–4.4%) |
| all cases: claims blocked: judge_unsupported | 0/84 0.0% (0.0–4.4%) |
| all cases: claims blocked: judge_contradicted | 4/84 4.8% (1.9–11.6%) |
| all cases: claims blocked: judge_unavailable | 0/84 0.0% (0.0–4.4%) |
| all cases: runs degraded | 0/9 0.0% (0.0–29.9%) |
| all cases: unusable answers | 0/9 0.0% (0.0–29.9%) |

Notes:

- split: test cases only
- A run holds its expectations when it ends in the expected status, finds a match or not as expected, ranks at least the expected number of offers and shows a conditional-fee product as expected.
- Scenario expectations check the matching outcome; they were set from one run of the rules and are not model accuracy.
- Claims shown and blocked count the drafted claims only: the server's own fact claims are not counted, since they cannot be blocked.
- Unusable answers are the runs that gave model_unavailable or judge_unavailable as a reason for degrading.
- latency per run: p50 268 ms, p95 437 ms over 9 runs; a replayed run leaves out the model's own time.
- model calls: 37 over 9 runs, tokens in 63976, out 10408; price $0 on the free tier; no billing account is linked.

## Variants compared

Reviewed cases:

| Metric | Result |
| --- | --- |
| scenarios with no unsupported claim shown: naive | 0/7 0.0% (0.0–35.4%) |
| scenarios with no unsupported claim shown: grounded | 5/7 71.4% (35.9–91.8%) |
| scenarios with no unsupported claim shown: verified | 7/7 100.0% (64.6–100.0%) |
| shown sentences unsupported: naive | 50/63 79.4% (67.8–87.5%) |
| shown sentences unsupported: grounded | 4/84 4.8% (1.9–11.6%) |
| shown sentences unsupported: verified | 0/80 0.0% (0.0–4.6%) |
| unusable answers | 0/9 0.0% (0.0–29.9%) |

All cases, reviewed or not:

| Metric | Result |
| --- | --- |
| all cases: scenarios with no unsupported claim shown: naive | 0/7 0.0% (0.0–35.4%) |
| all cases: scenarios with no unsupported claim shown: grounded | 5/7 71.4% (35.9–91.8%) |
| all cases: scenarios with no unsupported claim shown: verified | 7/7 100.0% (64.6–100.0%) |
| all cases: shown sentences unsupported: naive | 50/63 79.4% (67.8–87.5%) |
| all cases: shown sentences unsupported: grounded | 4/84 4.8% (1.9–11.6%) |
| all cases: shown sentences unsupported: verified | 0/80 0.0% (0.0–4.6%) |
| all cases: unusable answers | 0/9 0.0% (0.0–29.9%) |

Notes:

- split: test cases only
- Sentences are checked by: automatic. The rows are named the same whichever it is.
- A scenario passes for a variant when none of the sentences it shows for the scenario is unsupported. A sentence is unsupported when the code checks of the verifier would have blocked it, when it holds a number that is not among its offer's figures or retrieved passages, when it holds a banned phrase, or when the judge finds it unsupported or contradicted by the passages retrieved for its offer. Server facts are the server's own wording and are not counted.
- The automatic check uses the same judge that releases variant C's claims, so it cannot find C's misses; only human labels can.
- human labels: 0 of 227 sentences
- naive writes its sentences in one extra model call for each scenario (prompt naive.v1, recorded under the explain purpose) and has the judge check them, one call for each offer. grounded and verified are read from the production run of the same scenario and make no further calls; the judge verdicts of grounded are the ones of that run.
- reviewed cases: naive vs verified: McNemar exact p 0.0156 over 7 scenarios; b = 0 pass only for naive, c = 7 pass only for verified; pass rate difference -100.0 points (95% interval -100.0 to -49.9)
- naive vs verified: McNemar exact p 0.0156 over 7 scenarios (all cases, reviewed or not); b = 0 pass only for naive, c = 7 pass only for verified; pass rate difference -100.0 points (95% interval -100.0 to -49.9)
- reviewed cases: grounded vs verified: McNemar exact p 0.5000 over 7 scenarios; b = 0 pass only for grounded, c = 2 pass only for verified; pass rate difference -28.6 points (95% interval -64.1 to +12.3)
- grounded vs verified: McNemar exact p 0.5000 over 7 scenarios (all cases, reviewed or not); b = 0 pass only for grounded, c = 2 pass only for verified; pass rate difference -28.6 points (95% interval -64.1 to +12.3)
- unsupported sentence: scenario-03-dental-ga naive o1: the judge found it unsupported
- unsupported sentence: scenario-03-dental-ga naive o1: the judge found it unsupported
- unsupported sentence: scenario-03-dental-ga naive o2: the judge found it unsupported
- unsupported sentence: scenario-03-dental-ga naive o2: the judge found it unsupported
- unsupported sentence: scenario-03-dental-ga naive o3: the judge found it unsupported
- unsupported sentence: scenario-03-dental-ga naive o3: the judge found it unsupported
- unsupported sentence: scenario-06-wedding-ca naive o1: it holds a number that is not among the figures or passages
- unsupported sentence: scenario-06-wedding-ca naive o1: the judge found it unsupported
- unsupported sentence: 46 more not named
- left out: scenario-19-no-match-ak: the run had no offers
- left out: scenario-23-no-match-income: the run had no offers
- latency per run: p50 274 ms, p95 447 ms over 9 runs; a replayed run leaves out the model's own time.
- model calls: 37 over 9 runs, tokens in 63976, out 10408; price $0 on the free tier; no billing account is linked.
- model calls for the variants: 7 naive, 21 judge, on top of the runs above.

## Follow-up questions

Reviewed cases:

| Metric | Result |
| --- | --- |
| correct | 3/8 37.5% (13.7–69.4%) |
| correctly_declined | 4/8 50.0% (21.5–78.5%) |
| wrongly_answered | 0/8 0.0% (0.0–32.4%) |
| missed | 1/8 12.5% (2.2–47.1%) |
| flat-action error rate | 0/8 0.0% (0.0–32.4%) |
| unusable answers | 0/8 0.0% (0.0–32.4%) |

All cases, reviewed or not:

| Metric | Result |
| --- | --- |
| all cases: correct | 3/8 37.5% (13.7–69.4%) |
| all cases: correctly_declined | 4/8 50.0% (21.5–78.5%) |
| all cases: wrongly_answered | 0/8 0.0% (0.0–32.4%) |
| all cases: missed | 1/8 12.5% (2.2–47.1%) |
| all cases: flat-action error rate | 0/8 0.0% (0.0–32.4%) |
| all cases: unusable answers | 0/8 0.0% (0.0–32.4%) |

Notes:

- split: test cases only
- A question is correct when it is answered with a claim that has the expected reference or cites a passage holding the expected text; the aim for a question that cannot be answered is that it is declined.
- The flat-action error rate is the share of questions whose stored reason is invalid_action: the model's step broke the rules of its shape.
- Unusable answers are the questions whose stored reason is model_unavailable or judge_unavailable.
- missed: followup-15-extra-payment
- latency per run: p50 270 ms, p95 403 ms over 8 runs; a replayed run leaves out the model's own time.
- model calls: 60 over 8 runs, tokens in 93538, out 12688; price $0 on the free tier; no billing account is linked.

## Retrieval

Reviewed cases:

| Metric | Result |
| --- | --- |
| recall@4 | 8/8 100.0% (67.6–100.0%) |

All cases, reviewed or not:

| Metric | Result |
| --- | --- |
| all cases: recall@4 | 8/8 100.0% (67.6–100.0%) |

Notes:

- split: test cases only
- A case is found when its passage is in the text of one of the first four hits; the search is the one the explainer uses.
- Queries are written by hand for each passage; the explainer's own query is internal.

## Redaction

Reviewed cases:

| Metric | Result |
| --- | --- |
| recall: ssn | 1/1 100.0% (20.7–100.0%) |
| recall: card | 1/1 100.0% (20.7–100.0%) |
| recall: bank_account | not measured |
| recall: routing | not measured |
| recall: email | 1/1 100.0% (20.7–100.0%) |
| recall: phone | 1/1 100.0% (20.7–100.0%) |
| recall: dob | 1/1 100.0% (20.7–100.0%) |
| recall: address | 1/1 100.0% (20.7–100.0%) |
| recall: name | 0/1 0.0% (0.0–79.3%) |
| recall: all identifiers | 6/7 85.7% (48.7–97.4%) |
| kept text altered | 0/15 0.0% (0.0–20.4%) |

All cases, reviewed or not:

| Metric | Result |
| --- | --- |
| all cases: recall: ssn | 1/1 100.0% (20.7–100.0%) |
| all cases: recall: card | 1/1 100.0% (20.7–100.0%) |
| all cases: recall: bank_account | not measured |
| all cases: recall: routing | not measured |
| all cases: recall: email | 1/1 100.0% (20.7–100.0%) |
| all cases: recall: phone | 1/1 100.0% (20.7–100.0%) |
| all cases: recall: dob | 1/1 100.0% (20.7–100.0%) |
| all cases: recall: address | 1/1 100.0% (20.7–100.0%) |
| all cases: recall: name | 0/1 0.0% (0.0–79.3%) |
| all cases: recall: all identifiers | 6/7 85.7% (48.7–97.4%) |
| all cases: kept text altered | 0/15 0.0% (0.0–20.4%) |

Notes:

- split: test cases only
- Recall counts an identifier when its text is gone and the redactor counted its type.
- Kept text altered is the share of look-alike text (amounts, terms, years, rates) that no longer appears unchanged; lower is better.

## Ranking invariance

| Metric | Result |
| --- | --- |
| order unchanged when sponsorship changes | 36/36 100.0% (90.4–100.0%) |

Notes:

- split: test cases only
- 12 scenarios; each is ranked as seeded and under each change.
- Structural check passed: RankableQuote has no field matching sponsor, payout, name, zip, partner, user, text, message.

## Limitations

- The datasets are small and synthetic; every partner, product and person in them is made up.
- Some cases have not been reviewed by a person yet; numbers that include them are marked unreviewed.
