# Evals

How the evaluation suites are run, gated and recorded. The results are summarised in the [README](../README.md#results) and in full in [`evals/reports/latest.md`](../evals/reports/latest.md).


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
