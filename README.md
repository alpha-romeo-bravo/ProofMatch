# ProofMatch

**Loan offers you can check.** Describe a loan need in one sentence; ProofMatch reads it, asks only for what is missing, requests quotes from several lenders at once, ranks the offers by total cost and explains each one. Every statement in an explanation opens the exact passage of the lender's document that supports it, and anything that cannot be verified is removed and counted on screen.

[![CI](https://github.com/alpha-romeo-bravo/ProofMatch/actions/workflows/ci.yml/badge.svg)](https://github.com/alpha-romeo-bravo/ProofMatch/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB)
![Next.js App Router](https://img.shields.io/badge/Next.js-App%20Router-000000)
![PostgreSQL with pgvector](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1)

> All lenders, products and rates are synthetic. This is not a lender or financial advice.

<p align="center">
  <img src="docs/images/walkthrough.gif" alt="A request becomes editable chips, lenders reply, offers are ranked and a statement opens its highlighted source passage" width="760">
</p>

## Why

A language model makes loan comparison conversational, but in finance a fluent wrong answer is worse than no answer. ProofMatch treats the model as an untrusted drafter: code computes, ranks and verifies, and only claims that pass verification reach the person. The evaluation suite measures how much that matters (see [Results](#results)).

## Highlights

- **Every claim is verified before it is shown.** Deterministic checks run first (the quote exists in the cited passage, every number appears in the quote, the passage belongs to the offer, no banned phrases); a separate judge call then checks the meaning. Only verified claim types are serialisable in API responses.
- **The model never does the maths or the ranking.** Money is integer cents, rates are decimals and the ranker is deterministic. Its input type has no sponsorship flag, partner payout, names, ZIP codes or free text, so none of them can steer it.
- **Privacy first.** Names, phone numbers, emails, card and account numbers are redacted before anything is stored, logged or sent to a model, and the person is told.
- **Untrusted inputs stay data.** Prompt-injection attacks hidden in requests and in lender documents are part of the evals.
- **Failure is designed, not hoped away.** Every network call has a timeout and a fallback; slow or failed lenders, an unavailable model, offline and errors each have a calm state with a next step. Starting searches and asking questions are rate limited per session and per address (Redis, with an in-process fallback).
- **Accessible by default.** A keyboard-only journey, 360 px and 200 % zoom without horizontal scroll, axe in every state, 44 px targets and reduced motion, all asserted in browser tests.

## Screenshots

| Ranked, explained offers | Proof for a claim | Phone width |
|---|---|---|
| <img src="docs/images/results-1280.png" alt="Ranked offers with editable request chips, lender progress and verified explanations" width="320"> | <img src="docs/images/sheet-1280.png" alt="Proof sheet with the supporting passage highlighted and how it was checked" width="320"> | <img src="docs/images/results-360.png" alt="The results at 360 px" width="140"> |

| Degraded service | No match |
|---|---|
| <img src="docs/images/degraded-1280.png" alt="Banner naming what is reduced when a lender or the model is unavailable" width="320"> | <img src="docs/images/no-match-1280.png" alt="No-match state with reasons and one-tap edits" width="320"> |

<sub>Captured by the browser tests against the Compose stack, with the deterministic fake model.</sub>

## Architecture

```mermaid
flowchart LR
  user([Person]) --> web["Web<br/>Next.js · TypeScript"]
  web -- "same-origin proxy<br/>REST + server-sent events" --> api["API<br/>FastAPI"]
  api --> db[("PostgreSQL<br/>+ pgvector")]
  api --> redis[("Redis<br/>rate limits · event wake-ups")]
  api -- "quotes with timeouts,<br/>a deadline and a circuit breaker" --> partners["Partner simulator<br/>synthetic lenders"]
  api -- "structured output,<br/>timeouts and fallbacks" --> llm["Language model<br/>fake · replay · live"]
```

The backend follows a ports-and-adapters design: `domain/` holds the pure rules (money, loan maths, eligibility, ranker, verifier, redaction) with no I/O; `application/` orchestrates them through ports such as `LLMProvider`, `PartnerGateway`, `RunRepository` and `RateLimiter`; `adapters/` implement those ports. Import contracts enforce the layering in CI.

### One search, end to end

```mermaid
sequenceDiagram
  autonumber
  participant P as Person
  participant A as API
  participant M as Model
  participant L as Lenders
  P->>A: "I need $8,000 to pay off two cards..."
  A->>A: redact personal data
  A->>M: extract intent (structured output)
  A-->>P: editable chips and only the missing questions
  A->>L: quotes in parallel, within a deadline
  L-->>A: offers; slow or failed lenders are reported
  A->>A: eligibility, loan maths, deterministic ranking
  A->>M: draft explanations that cite passages
  A->>A: code checks, then a judge on meaning
  A-->>P: verified claims only, each with its passage
  P->>A: follow-up question
  A-->>P: an answer with evidence, or "the documents don't say"
```

Progress streams to the browser as server-sent events that resume from `Last-Event-ID`, so a dropped connection picks up where it left off.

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

How the suites are run, recorded and gated: [docs/evals.md](docs/evals.md).

## Quick start

Requires Docker, Node with pnpm, and [uv](https://docs.astral.sh/uv/).

```sh
cp .env.example .env          # then set SESSION_SECRET to a long random value
docker compose up -d --build --wait
```

Open <http://localhost:3000>. The default model provider is a deterministic fake, so no key is needed. To use a real model, set `PROOFMATCH_LLM_PROVIDER=gemini` and `GEMINI_API_KEY` in `.env` (a key from a project with no billing linked); `LLM_DAILY_CALL_CAP` bounds the calls per day.

## Development

| Purpose | Command |
|---|---|
| Install everything | `pnpm setup` |
| Dev servers (needs `db` and `redis` running) | `pnpm dev` |
| All fast checks: lint, types, unit tests | `pnpm check` |
| Integration tests (Compose Postgres) | `pnpm test:integration` |
| Browser tests against the running stack | `pnpm e2e --project=container --project=container-mobile` |
| Failure drills (slow lender, model off) | `pnpm e2e:drills` |
| Evals, offline / against the baseline | `pnpm eval run` / `pnpm eval:gate` |
| Regenerate API types / check drift | `pnpm gen:api` / `pnpm check:api-drift` |

The browser tests start many searches from one address, so set `RUN_RATE_PER_SESSION`, `RUN_RATE_PER_IP`, `QUESTION_RATE_PER_SESSION` and `QUESTION_RATE_PER_IP` to `1000` in `.env` before running them against the stack, as CI does.

Every pull request runs lint, strict types (mypy, tsc), unit and integration tests, the eval gate, an API type drift check, secret scanning, image builds and the browser tests.

## Project layout

```text
backend/src/proofmatch/        API service
  domain/                      pure rules: money, loan maths, eligibility, ranker, verifier, redaction
  application/                 use cases and ports: runs, extraction, explaining, judging, follow-up
  adapters/                    Postgres, Redis, model providers, partner gateway, embeddings
  api/                         HTTP routes, sessions, problem responses, rate limits
backend/src/partner_sim/       synthetic lender service
backend/src/proofmatch_evals/  eval runner, suites, report writer and gate
web/src/features/              ask, run, offers, proof sheet, follow-up
evals/                         datasets, recordings, baseline and the published report
infra/                         Dockerfiles and database setup
```

## Tech stack

Python 3.13, FastAPI, SQLAlchemy 2 (async), Alembic, PostgreSQL with pgvector, Redis, structlog · Next.js (App Router), TypeScript, Tailwind CSS v4, shadcn/ui, Motion · pytest, Vitest, Playwright, axe · Docker Compose, GitHub Actions · uv and pnpm.
