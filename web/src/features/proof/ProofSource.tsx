import type { Evidence } from "@/lib/api/types";
import { splitPassage, wholePercent } from "@/features/offers/evidenceText";

const COMPONENT_LABELS: Readonly<Record<string, string>> = {
  cost: "Cost",
  affordability: "Fits your budget",
  term_fit: "Term fit",
  certainty: "Matches lender criteria",
};

/**
 * What stands behind a claim, as the server sent it. Everything shown is text;
 * the supporting words are marked, never rendered as markup. The server words
 * every amount; the page only places the texts and counts it is given.
 */
export function ProofSource({ evidence }: { evidence: Evidence }) {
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
          {marked !== "" ? <mark className="proof-mark">{marked}</mark> : null}
          {after}
        </p>
      </div>
    );
  }
  if (evidence.kind === "simulation") {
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
