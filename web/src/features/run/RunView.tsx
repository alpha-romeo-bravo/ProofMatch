"use client";

import Link from "next/link";
import { OfferCard } from "@/features/offers/OfferCard";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import type { RunSnapshot, RunStatus } from "@/lib/api/types";
import { IntentChips } from "./IntentChips";
import { PartnerProgress } from "./PartnerProgress";
import { isTerminalStatus } from "./runReducer";
import { useRunEvents } from "./useRunEvents";

const WORKING_TEXT: Partial<Record<RunStatus, string>> = {
  RECEIVED: "Reading your request",
  PARSING: "Reading your request",
  QUOTING: "Asking lenders",
  RANKING: "Comparing offers",
  EXPLAINING: "Checking explanations",
  VERIFYING: "Checking explanations",
};

const BEFORE_QUOTES: readonly RunStatus[] = ["RECEIVED", "PARSING", "NEEDS_INPUT"];

function degradedText(reasons: readonly string[]): string {
  if (reasons.includes("partner_unavailable")) {
    return "Some lenders did not reply, so these results may be incomplete.";
  }
  return "Some checks were skipped, so these results may be incomplete.";
}

function offersReadyText(count: number): string {
  return count === 1 ? "1 offer ready" : `${count} offers ready`;
}

function SkeletonCards() {
  // Placeholders fade in after a short delay, so a fast reply never flashes them.
  return (
    <ul aria-hidden="true" className="flex flex-col gap-4">
      {[0, 1, 2].map((slot) => (
        <li
          key={slot}
          className="h-44 animate-fade rounded-card bg-line/60"
          style={{ animationDelay: "150ms" }}
        />
      ))}
    </ul>
  );
}

export function RunView({
  runId,
  snapshot,
  requestId,
}: {
  runId: string;
  snapshot: RunSnapshot;
  requestId: string;
}) {
  const state = useRunEvents(runId, snapshot);
  const finished = isTerminalStatus(state.status);
  const failed = state.status === "FAILED";
  const cancelled = state.status === "CANCELLED";
  const quoting = !BEFORE_QUOTES.includes(state.status) || Object.keys(state.partners).length > 0;
  const workingText = WORKING_TEXT[state.status];

  return (
    <main id="main" className="mx-auto flex w-full max-w-3xl flex-1 flex-col gap-6 px-4 py-8">
      <div className="flex flex-wrap items-center gap-3">
        <h1 className="font-display text-3xl leading-display text-ink">Your offers</h1>
        <Badge variant="neutral">Demo data</Badge>
      </div>

      <IntentChips chips={state.intent} />

      {!finished && workingText ? <p className="text-sm text-muted">{workingText}</p> : null}

      {quoting && !cancelled ? <PartnerProgress partners={state.partners} /> : null}

      {state.degradedReasons.length > 0 ? (
        <p className="rounded-control bg-caution-tint px-4 py-3 text-sm text-caution">
          {degradedText(state.degradedReasons)}
        </p>
      ) : null}

      {failed ? (
        <div role="alert" className="flex flex-col gap-3 rounded-card bg-danger-tint p-5">
          <h2 className="text-xl font-medium text-danger">This search did not finish</h2>
          <p className="text-base text-ink">
            Something went wrong on our side. Start a new search to try again.
          </p>
          <p className="text-sm text-ink">
            Request id <code className="font-mono">{requestId}</code>
          </p>
          <div>
            <Button asChild>
              <Link href="/">Try again</Link>
            </Button>
          </div>
        </div>
      ) : null}

      {cancelled ? (
        <div className="flex flex-col gap-3">
          <p className="text-base text-ink">This search was cancelled.</p>
          <div>
            <Button asChild>
              <Link href="/">Start a new search</Link>
            </Button>
          </div>
        </div>
      ) : null}

      <p role="status" className="sr-only">
        {state.offers.length > 0 ? offersReadyText(state.offers.length) : ""}
      </p>

      {state.offers.length > 0 ? (
        <ol aria-label="Ranked offers" className="flex flex-col gap-4">
          {state.offers.map((offer, index) => (
            <li
              key={offer.quote_id}
              className="animate-rise"
              style={{ animationDelay: `${Math.min(index, 3) * 50}ms` }}
            >
              <OfferCard offer={offer} />
            </li>
          ))}
        </ol>
      ) : finished && !failed && !cancelled ? (
        <div className="flex flex-col gap-3">
          <h2 className="text-xl font-medium text-ink">No offers matched</h2>
          <p className="text-base text-muted">
            Try a different amount, or start a new search with more detail.
          </p>
          <div>
            <Button asChild>
              <Link href="/">Start a new search</Link>
            </Button>
          </div>
        </div>
      ) : !finished ? (
        <SkeletonCards />
      ) : null}
    </main>
  );
}
