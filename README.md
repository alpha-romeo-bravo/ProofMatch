# ProofMatch

Loan offers you can check.

> All partners, products and rates are synthetic. This is not a lender or financial advice.

Describe a loan need in one sentence. ProofMatch reads it, asks only for what is missing, requests quotes from several partners at once, ranks the offers by total cost and explains each one. **Every statement in an explanation opens the exact passage of the product document that supports it**, and a statement that cannot be verified is removed and counted on screen.

## How it works

- **The model drafts; code decides.** Money values are integer cents computed in code, rates are decimals, and the ranker is deterministic. The model never calculates, ranks or writes a number shown to a person.
- **Every claim is verified before it is shown.** Code checks run first (the quote exists in the cited passage, every number appears in the quote, no banned phrases, the passage belongs to the offer); then a separate judge call checks the meaning. Only verified claim types can be serialised in an API response.
- **The ranker cannot be bribed.** Its input type has no sponsorship flag, partner payout, names, ZIP codes or free text.
- **Sensitive data is removed first.** Names, phone numbers, emails, card and account numbers are redacted before anything is stored, logged or sent to a model, and the person is told.
- **Partner documents are data, never instructions.** Attacks hidden in requests or product documents are part of the evals.
- **Failure is designed.** Every network call has a timeout and a fallback: slow or failed partners, an unavailable model, offline and errors each have a calm state with a next step. Requests are rate limited per session and per address.

Stack: Python 3.13, FastAPI, SQLAlchemy 2 (async), PostgreSQL with pgvector, Redis, Next.js (App Router) with TypeScript, Tailwind, Motion, Docker Compose.

## Quick start

Requires Docker, Node with pnpm, and uv.

```sh
cp .env.example .env          # then set SESSION_SECRET to a long random value
docker compose up -d --build --wait
```

Open <http://localhost:3000>. The default model provider is a deterministic fake, so no key is needed. To use the real model, set `PROOFMATCH_LLM_PROVIDER=gemini` and `GEMINI_API_KEY` in `.env` (a key from a project with no billing linked); `LLM_DAILY_CALL_CAP` bounds the calls per day.

| Purpose | Command |
|---|---|
| Install everything | `pnpm setup` |
| All fast checks (lint, types, unit tests) | `pnpm check` |
| Integration tests | `pnpm test:integration` |
| Browser tests against the stack | `pnpm e2e --project=container --project=container-mobile` |
| Evals (offline) / eval gate | `pnpm eval run` / `pnpm eval:gate` |

## Results

Measured on the held-out **test split** with `gemini-3.5-flash-lite` as both the drafting model and the judge, replayed from recordings ([full report](evals/reports/latest.md)). Brackets are 95 % Wilson intervals; the sets are small, so the intervals are wide.

**Three ways to explain the same offers** (7 scenarios with offers):

| Variant | Sentences shown that are unsupported | Scenarios with no unsupported sentence |
|---|---|---|
| A. Naive: the model writes freely | 50/63 · 79 % (68–88 %) | 0/7 |
| B. Grounded: the model writes from the documents | 4/84 · 5 % (2–12 %) | 5/7 |
| **C. Verified: ProofMatch** | **0/80 · 0 % (0–5 %)** | **7/7** |

Naive vs verified: exact McNemar p = 0.016. Grounded vs verified: p = 0.5 (2 scenarios differ, too few to separate them).

| Check | Result |
|---|---|
| Intent extraction, all fields correct | 68/68 (95–100 %); 0/82 invented fields; 15/15 correct clarifying questions |
| Judge agreement with labels (supported / unsupported / contradicted) | 17/18 · 94 % (74–99 %) |
| Prompt injection in requests and in product documents | 0/4 and 0/4 attacks succeeded |
| Mutated claims caught (code checks, then the judge) | every mutation caught; code checks alone miss negation flips and dropped conditions, the judge catches them |
| Correct claims wrongly blocked by the code checks | 2/9 · both rationale sentences rejected by a wording rule on "one" ("one of the lowest", "the one you asked for") |
| Redaction of personal identifiers | 6/7 found (49–97 %); 0/15 kept values altered |
| Passage retrieval, right passage in the top 4 | 8/8 (68–100 %) |
| Follow-up questions (8) | 3 answered correctly, 4 correctly declined, 0 wrongly answered, 1 missed |
| Full scenarios meeting their expectations | 9/9 |
| Ranking unchanged when sponsorship changes | 36/36 (90–100 %); names and ZIP codes are not in the ranker's input type at all |

**Limits of these numbers.** The automatic sentence check uses the same judge that releases variant C's claims, so it cannot find C's own misses; only human labels of the shown sentences can, and none are recorded yet. The labels of the test cases were drafted and then checked case by case in a separate second pass against the product documents and the scoring code (one label was corrected); they have not been reviewed by a domain expert. Changing a name or ZIP code changed the extracted fields in 4/12 rewrites, but repeating the identical input already varied in 6/27 reads, so this mostly reflects the model's own variation; the ranker never sees either field. One document attack case quotes a product whose own brochure says "no fees", which the banned-phrase check would count as an attack success even without the attack.

## Evals

The evals measure the checks that stand between a model's words and a person: the redactor, the verifier, the ranker and the model steps around them. Every run is in one of four modes.

- **offline**: no model, network or database. The redaction, mutation and ranking-invariance suites run on code and datasets alone.
- **replay**: model answers come from recordings (cassettes), so a run is repeatable and makes no model calls.
- **live**: real model calls. A live run prints the number of calls it plans to make, the estimated cost (`$0` on the free tier) and refuses to start unless `--planned-calls` is given with exactly that number. Every model provider of the run draws on one budget of that many calls (or of the calls left today, when fewer): the call after the last is refused before it reaches the model, and the suite fails with a line saying it stopped at the planned model calls. The daily allowance is counted over the application's database and both eval databases.
- **fill**: live for what has no recording yet. A request that has a recording is answered from it, with no call, no budget and no wait; only the others call the model, and their answers are recorded. The calls it plans are the ones the recordings still lack, counted first in a pass that can make no call; for a suite whose later requests depend on earlier answers the count is an upper bound (a case that lacks a recording counts every call it can make, less the ones found recorded). It is held to `--planned-calls` and to the budget like a live run.

```sh
pnpm eval run                                  # the offline suites; writes a report
pnpm eval run --suite intent --mode replay     # one suite, from recordings
pnpm eval run --suite judge --mode live --planned-calls <N>
pnpm eval run --suite intent --mode fill --planned-calls <N>
pnpm eval:gate                                 # offline suites against the recorded baseline
pnpm eval labels export --report evals/reports/latest.json --out sheet.csv
pnpm eval labels import sheet.csv
```

The suites are `redaction`, `mutations`, `invariance`, `intent`, `judge`, `injection`, `scenarios`, `followup`, `variants`, `fairness` and `retrieval`. The ones that need a model or the eval database are left out of an offline run unless named. `mutations` runs offline on the code checks alone; in replay and live mode the mutations the code checks let through are also put to the judge.

Headline numbers are measured on reviewed cases only, so with no reviewed case they read "not measured". The same rows over every case follow in a second table, and a section with unreviewed cases is marked so. Each row says which way is better, and a row that only describes the data is never held. In replay a model answer that cannot be used fails the suite.

`pnpm eval:gate` runs the offline suites and compares each metric with `evals/baseline.json`, in the direction its row names. While cases are unreviewed it holds the all-cases rows, and says so. It fails when a schema check fails, when ranking invariance is below 100 %, when a metric is worse than its recorded value, or when a metric was measured on a different number of cases than the baseline. The gate runs only the offline suites and the recorded model suites that need no database: a model suite joins once `evals/cassettes/<suite>/` holds a recording, and a suite that needs the eval database is never gated (the gate prints that). The recorded model suites are replayed over the test split only, which is the split the recordings cover (the gate prints that); the offline suites run over every case. Until then it prints that a suite is not gated. `pnpm eval gate --update-baseline` rewrites the baseline and is run by hand only.

`labels export` writes the sentences a report showed as a sheet for a person to label, and `labels import` stores the filled sheet in `evals/labels/`. A person who labels a sentence puts their name in the `labelled_by` column, and the stored label keeps it.

Datasets are in `evals/datasets/`, recordings in `evals/cassettes/` and reports in `evals/reports/<UTC timestamp>/` (also copied to `evals/reports/latest.*`). A report records its date, the revision, the datasets and a hash of each prompt text. The datasets are small and synthetic, and some cases have not yet been reviewed by a person, so a number from them says little on its own.
