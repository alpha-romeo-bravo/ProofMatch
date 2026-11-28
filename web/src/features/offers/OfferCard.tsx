import { Badge } from "@/components/ui/badge";
import type { OfferSummary, VerifiedClaimOut } from "@/lib/api/types";
import { formatApr, formatCents } from "@/lib/format";
import { OfferClaims } from "./OfferClaims";

function Figure({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex flex-col">
      <dt className="text-sm text-muted">{label}</dt>
      <dd className="text-base tabular-nums text-ink">{value}</dd>
    </div>
  );
}

/**
 * One ranked offer. Every figure comes from the API as cents or a decimal
 * string. The claims arrive after the offer, so the card is complete without them.
 */
export function OfferCard({
  runId,
  offer,
  claims,
  removed = 0,
}: {
  runId: string;
  offer: OfferSummary;
  claims?: readonly VerifiedClaimOut[];
  removed?: number;
}) {
  const likely = offer.match_status === "likely";
  return (
    <article
      aria-labelledby={`offer-${offer.quote_id}`}
      className="flex flex-col gap-4 rounded-card border border-line bg-surface p-5"
    >
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-center gap-3">
          <span
            aria-hidden="true"
            className="flex size-8 items-center justify-center rounded-full bg-proof-tint font-display text-xl text-ink"
          >
            {offer.rank}
          </span>
          <h2 id={`offer-${offer.quote_id}`} className="text-xl font-medium text-ink">
            <span className="sr-only">Rank {offer.rank}: </span>
            {offer.partner_display_name}
          </h2>
        </div>
        <div className="flex flex-wrap gap-2">
          {offer.sponsored ? <Badge>Sponsored</Badge> : null}
          <Badge variant={likely ? "proof" : "caution"}>
            {likely ? "Likely match" : "Possible match"}
          </Badge>
        </div>
      </header>

      <p className="flex flex-wrap items-baseline gap-x-2 text-ink">
        <span className="font-display text-3xl tabular-nums leading-display">
          {formatCents(offer.monthly_payment_cents)}
        </span>
        <span className="text-base text-muted">a month for {offer.term_months} months</span>
      </p>

      <dl className="grid grid-cols-2 gap-x-6 gap-y-3 sm:grid-cols-3">
        <Figure label="Total cost" value={formatCents(offer.total_cost_cents)} />
        <Figure label="You receive" value={formatCents(offer.net_received_cents)} />
        <Figure label="APR" value={formatApr(offer.apr)} />
      </dl>

      {(claims && claims.length > 0) || removed > 0 ? (
        <OfferClaims runId={runId} claims={claims ?? []} removed={removed} />
      ) : null}
    </article>
  );
}
