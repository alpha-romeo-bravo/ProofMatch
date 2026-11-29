"use client";

import { useId, useState } from "react";
import type { VerifiedClaimOut } from "@/lib/api/types";
import { EvidencePanel } from "./EvidencePanel";
import { removedClaimsText } from "./evidenceText";

function Chevron({ open }: { open: boolean }) {
  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 16 16"
      className={`mt-1.5 size-4 shrink-0 text-muted transition-transform duration-(--duration-fast) ${open ? "rotate-180" : ""}`}
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d="M4 6l4 4 4-4" />
    </svg>
  );
}

function ClaimItem({
  claim,
  runId,
  open,
  onToggle,
  panelId,
}: {
  claim: VerifiedClaimOut;
  runId: string;
  open: boolean;
  onToggle: () => void;
  panelId: string;
}) {
  return (
    <li data-claim-kind={claim.kind}>
      <button
        type="button"
        aria-expanded={open}
        aria-controls={panelId}
        onClick={onToggle}
        className="flex min-h-11 w-full items-start justify-between gap-3 rounded-control py-2 text-left text-base text-ink hover:bg-proof-tint"
      >
        <span>{claim.text}</span>
        <Chevron open={open} />
      </button>
      {open ? <EvidencePanel id={panelId} runId={runId} claimId={claim.claim_id} /> : null}
    </li>
  );
}

/**
 * Claims as a list, each opening its source. Which source is open belongs to
 * the caller, so several lists can share one: only one is open at a time.
 */
export function ClaimList({
  runId,
  claims,
  openId,
  onOpenChange,
}: {
  runId: string;
  claims: readonly VerifiedClaimOut[];
  openId: string | null;
  onOpenChange: (claimId: string | null) => void;
}) {
  const id = useId();
  return (
    <ul className="flex flex-col">
      {claims.map((claim) => (
        <ClaimItem
          key={claim.claim_id}
          claim={claim}
          runId={runId}
          open={openId === claim.claim_id}
          onToggle={() => onOpenChange(openId === claim.claim_id ? null : claim.claim_id)}
          panelId={`${id}-${claim.claim_id}`}
        />
      ))}
    </ul>
  );
}

/**
 * What stands behind an offer: why it fits, the terms checked against the
 * lender's own documents, and the facts it states. Each claim opens its source;
 * one source is open at a time.
 */
export function OfferClaims({
  runId,
  claims,
  removed,
}: {
  runId: string;
  claims: readonly VerifiedClaimOut[];
  removed: number;
}) {
  const [openId, setOpenId] = useState<string | null>(null);

  const rationale = claims.filter((claim) => claim.kind === "rationale");
  const terms = claims.filter((claim) => claim.kind === "term");
  const facts = claims.filter((claim) => claim.kind === "fact");

  const list = (group: readonly VerifiedClaimOut[]) => (
    <ClaimList runId={runId} claims={group} openId={openId} onOpenChange={setOpenId} />
  );

  return (
    <div className="flex flex-col gap-4 border-t border-line pt-4">
      {rationale.length > 0 ? (
        <section className="flex flex-col gap-1">
          <h3 className="text-sm text-muted">Why this fits</h3>
          {list(rationale)}
        </section>
      ) : null}

      {terms.length > 0 ? (
        <section className="flex flex-col gap-1">
          <h3 className="text-sm text-muted">Terms</h3>
          {list(terms)}
        </section>
      ) : null}

      {facts.length > 0 ? (
        <details className="group">
          <summary className="flex min-h-11 cursor-pointer items-center text-sm text-muted">
            Checked facts
          </summary>
          {list(facts)}
        </details>
      ) : null}

      {removed > 0 ? <p className="text-sm text-muted">{removedClaimsText(removed)}</p> : null}
    </div>
  );
}
