"use client";

import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import type { Evidence } from "@/lib/api/types";
import { splitPassage, wholePercent } from "./evidenceText";

const REQUEST_TIMEOUT_MS = 10_000;

type Loaded =
  | { kind: "loading" }
  | { kind: "ready"; evidence: Evidence }
  | { kind: "gone" }
  | { kind: "failed" };

const COMPONENT_LABELS: Readonly<Record<string, string>> = {
  cost: "Cost",
  affordability: "Fits your budget",
  term_fit: "Term fit",
  certainty: "Matches lender criteria",
};

function isEvidence(value: unknown): value is Evidence {
  if (typeof value !== "object" || value === null) return false;
  const kind = (value as { kind?: unknown }).kind;
  return kind === "field" || kind === "passage" || kind === "ranking" || kind === "simulation";
}

function Source({ evidence }: { evidence: Evidence }) {
  if (evidence.kind === "field") {
    return (
      <dl className="flex flex-col gap-1">
        <dt className="text-sm text-muted">{evidence.label}</dt>
        <dd className="font-mono text-sm text-ink">{evidence.value_text}</dd>
      </dl>
    );
  }
  if (evidence.kind === "passage") {
    const { before, marked, after } = splitPassage(
      evidence.content,
      evidence.evidence_start,
      evidence.evidence_end,
    );
    return (
      <div className="flex flex-col gap-2">
        <p className="text-sm text-muted">
          {evidence.document_title} · version {evidence.product_version}
        </p>
        {evidence.heading !== "" ? (
          <p className="text-sm font-medium text-ink">{evidence.heading}</p>
        ) : null}
        <p className="font-mono text-sm leading-body text-ink">
          {before}
          {marked !== "" ? <mark className="bg-mark text-ink">{marked}</mark> : null}
          {after}
        </p>
      </div>
    );
  }
  if (evidence.kind === "simulation") {
    // The server words every amount; the page only places the texts and counts it is given.
    const figures: readonly (readonly [string, string])[] = [
      ["Extra each month", evidence.extra_monthly_text],
      ["Monthly payment", evidence.monthly_payment_text],
      ["Term in months", String(evidence.term_months)],
      ["Months to pay off", String(evidence.months_to_payoff)],
      ["Total interest", evidence.total_interest_text],
    ];
    return (
      <dl className="grid grid-cols-1 gap-x-6 gap-y-2 sm:grid-cols-2">
        {figures.map(([label, value]) => (
          <div key={label} className="flex flex-col">
            <dt className="text-sm text-muted">{label}</dt>
            <dd className="font-mono text-sm tabular-nums text-ink">{value}</dd>
          </div>
        ))}
      </dl>
    );
  }
  return (
    <dl className="grid grid-cols-1 gap-x-6 gap-y-2 sm:grid-cols-2">
      {evidence.components.map((component) => {
        const percent = wholePercent(component.value);
        if (percent === null) return null;
        return (
          <div key={component.name} className="flex flex-col">
            <dt className="text-sm text-muted">
              {COMPONENT_LABELS[component.name] ?? component.name}
            </dt>
            <dd className="font-mono text-sm tabular-nums text-ink">{percent}</dd>
          </div>
        );
      })}
    </dl>
  );
}

/**
 * The source behind one claim, fetched when it first opens. Everything shown
 * is text; the supporting words are marked, never rendered as markup.
 */
export function EvidencePanel({
  id,
  runId,
  claimId,
}: {
  id: string;
  runId: string;
  claimId: string;
}) {
  const [loaded, setLoaded] = useState<Loaded>({ kind: "loading" });
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let current = true;
    const url = `/api/runs/${encodeURIComponent(runId)}/claims/${encodeURIComponent(claimId)}/evidence`;
    (async () => {
      try {
        const response = await fetch(url, {
          credentials: "same-origin",
          signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
        });
        if (response.status === 404) return { kind: "gone" } as const;
        if (!response.ok) return { kind: "failed" } as const;
        const body: unknown = await response.json();
        return isEvidence(body)
          ? ({ kind: "ready", evidence: body } as const)
          : ({ kind: "failed" } as const);
      } catch {
        return { kind: "failed" } as const;
      }
    })().then((result) => {
      if (current) setLoaded(result);
    });
    return () => {
      current = false;
    };
  }, [runId, claimId, attempt]);

  return (
    <div id={id} className="mt-2 rounded-control border border-line bg-bg p-4">
      {loaded.kind === "loading" ? (
        <p role="status" className="text-sm text-muted">
          Loading source…
        </p>
      ) : null}
      {loaded.kind === "ready" ? <Source evidence={loaded.evidence} /> : null}
      {loaded.kind === "gone" ? (
        <p className="text-sm text-muted">This source is no longer available.</p>
      ) : null}
      {loaded.kind === "failed" ? (
        <div className="flex flex-col items-start gap-3">
          <p className="text-sm text-danger">Couldn&apos;t load the source.</p>
          <Button
            type="button"
            variant="outline"
            onClick={() => {
              setLoaded({ kind: "loading" });
              setAttempt((count) => count + 1);
            }}
          >
            Try again
          </Button>
        </div>
      ) : null}
    </div>
  );
}
