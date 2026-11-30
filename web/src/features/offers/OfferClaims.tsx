"use client";

import { useCallback, useRef, useState } from "react";
import type { VerifiedClaimOut } from "@/lib/api/types";
import { Icon } from "@/components/Icon";
import type ProofSheetComponent from "@/features/proof/ProofSheet";
import { SheetLoadFailed } from "@/features/proof/SheetLoadFailed";
import { retryableImport } from "@/lib/retryableImport";
import { removedClaimsText } from "./evidenceText";

// The sheet and its animation code load when a claim is first opened.
const proofSheet = retryableImport(() => import("@/features/proof/ProofSheet"));

type Sheet = typeof ProofSheetComponent;

/**
 * Claims as a list, each opening its proof in a sheet. The sheet loads on the
 * first open and stays mounted so it can close with its exit; focus goes back to
 * the claim that opened it. If the sheet cannot be fetched the list stays and
 * says so beside the claims, with a way to try again.
 */
export function ClaimList({
  runId,
  claims,
}: {
  runId: string;
  claims: readonly VerifiedClaimOut[];
}) {
  const [claim, setClaim] = useState<VerifiedClaimOut | null>(null);
  const [open, setOpen] = useState(false);
  // Held in an object: a component is a function, which state would call.
  const [sheet, setSheet] = useState<{ Component: Sheet } | null>(() => {
    const loaded = proofSheet.peek();
    return loaded ? { Component: loaded } : null;
  });
  const [loadFailed, setLoadFailed] = useState(false);
  const trigger = useRef<HTMLElement | null>(null);
  const close = useCallback(() => setOpen(false), []);

  const fetchSheet = useCallback(() => {
    setLoadFailed(false);
    proofSheet.load().then(
      (Component) => setSheet({ Component }),
      () => setLoadFailed(true),
    );
  }, []);

  return (
    <>
      <ul className="flex flex-col">
        {claims.map((item) => (
          <li key={item.claim_id} data-claim-kind={item.kind}>
            <button
              type="button"
              aria-haspopup="dialog"
              onClick={(event) => {
                trigger.current = event.currentTarget;
                setClaim(item);
                setOpen(true);
                if (sheet === null) fetchSheet();
              }}
              className="flex min-h-11 w-full items-start justify-between gap-3 rounded-control py-2 text-left text-base text-ink hover:bg-proof-tint"
            >
              <span>{item.text}</span>
              <Icon name="chevron-right" className="mt-1.5 size-4 text-muted" />
            </button>
          </li>
        ))}
      </ul>
      {loadFailed ? <SheetLoadFailed onRetry={fetchSheet} /> : null}
      {claim !== null && sheet !== null ? (
        <sheet.Component
          open={open}
          runId={runId}
          claim={claim}
          onClose={close}
          returnFocusTo={trigger}
        />
      ) : null}
    </>
  );
}

/**
 * What stands behind an offer: why it fits, the terms checked against the
 * lender's own documents, and the facts it states. Each claim opens its proof.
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
  const rationale = claims.filter((claim) => claim.kind === "rationale");
  const terms = claims.filter((claim) => claim.kind === "term");
  const facts = claims.filter((claim) => claim.kind === "fact");

  const list = (group: readonly VerifiedClaimOut[]) => <ClaimList runId={runId} claims={group} />;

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
          <summary className="flex min-h-11 cursor-pointer items-center justify-between gap-3 text-sm text-muted">
            Checked facts
            <Icon
              name="chevron-down"
              className="size-4 transition-transform duration-(--duration-fast) motion-safe:group-open:rotate-180"
            />
          </summary>
          {list(facts)}
        </details>
      ) : null}

      {removed > 0 ? <p className="text-sm text-muted">{removedClaimsText(removed)}</p> : null}
    </div>
  );
}
