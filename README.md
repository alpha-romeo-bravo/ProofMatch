# ProofMatch

Loan offers you can check.

> All partners, products and rates are synthetic. This is not a lender or financial advice.

## Evals

The evals measure the checks that stand between a model's words and a person: the redactor, the verifier, the ranker and the model steps around them. Every run is in one of three modes.

- **offline**: no model, network or database. The redaction, mutation and ranking-invariance suites run on code and datasets alone.
- **replay**: model answers come from recordings (cassettes), so a run is repeatable and makes no model calls.
- **live**: real model calls. A live run prints the number of calls it plans to make and refuses to start unless `--planned-calls` is given with exactly that number.

```sh
pnpm eval run                                  # the offline suites; writes a report
pnpm eval run --suite intent --mode replay     # one suite, from recordings
pnpm eval run --suite judge --mode live --planned-calls <N>
pnpm eval:gate                                 # offline suites against the recorded baseline
pnpm eval labels export --report evals/reports/latest.json --out sheet.csv
pnpm eval labels import sheet.csv
```

The suites are `redaction`, `mutations`, `invariance`, `intent`, `judge`, `injection`, `scenarios`, `followup`, `variants`, `fairness` and `retrieval`. The ones that need a model or the eval database are left out of an offline run unless named.

`pnpm eval:gate` runs the offline suites and compares each metric with `evals/baseline.json`. It fails when a schema check fails, when ranking invariance is below 100 %, or when a metric is worse than its recorded value. A model suite joins the gate once `evals/cassettes/<suite>/` holds a recording; until then the gate prints that it is not gated. `pnpm eval gate --update-baseline` rewrites the baseline and is run by hand only.

`labels export` writes the sentences a report showed as a sheet for a person to label, and `labels import` stores the filled sheet in `evals/labels/`.

Datasets are in `evals/datasets/`, recordings in `evals/cassettes/` and reports in `evals/reports/<UTC timestamp>/` (also copied to `evals/reports/latest.*`). The datasets are small and synthetic, and some cases have not yet been reviewed by a person, so a number from them says little on its own.
