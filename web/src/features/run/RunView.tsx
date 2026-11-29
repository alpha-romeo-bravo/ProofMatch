"use client";

import Link from "next/link";
import { AskQuestion } from "@/features/followup/AskQuestion";
import { OfferCard } from "@/features/offers/OfferCard";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import type { RunSnapshot, RunStatus } from "@/lib/api/types";
import { IntentChips } from "./IntentChips";
import { degradedLines } from "./degradedText";
import { PartnerProgress } from "./PartnerProgress";
import { Questions } from "./Questions";
import { reasonTexts } from "./reasonText";
import { redactionText } from "./redactionText";
import { isTerminalStatus } from "./runReducer";
import { useRunEvents } from "./useRunEvents";

const WORKING_TEXT: Partial<Record<RunStatus, string>> = {
  RECEIVED: "Reading your request",
  PARSING: "Reading your request",
  QUOTING: "Asking lenders",
  RANKING: "Comparing offers",
};

const BEFORE_QUOTES: readonly RunStatus[] = ["RECEIVED", "PARSING", "NEEDS_INPUT"];

const NO_REASONS_TEXT = "Lenders that could serve you did not make an offer.";

function failureText(code: string | undefined): string {
  switch (code) {
    case "partners_unavailable":
      return "None of the lenders replied. This is usually brief, so try again in a moment.";
    case "interrupted":
      return "This search was interrupted before it finished. Start it again to see your offers.";
    default:
      return "Something went wrong on our side. Start a new search to try again.";
  }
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
  const noMatchReasons = reasonTexts(state.noMatch?.reasonCodes ?? []);
  const workingText = WORKING_TEXT[state.status];
  const checking = state.status === "EXPLAINING" || state.status === "VERIFYING";
  const waiting = state.status === "NEEDS_INPUT" && state.questions !== null;
  const removedText = redactionText(state.redaction);
  const degraded = degradedLines(state.degradedReasons);
  const askable =
    (state.status === "COMPLETED" || state.status === "COMPLETED_DEGRADED") &&
    state.offers.length > 0;

  return (
    <main id="main" className="mx-auto flex w-full max-w-3xl flex-1 flex-col gap-6 px-4 py-8">
      <div className="flex flex-wrap items-center gap-3">
        <h1 className="font-display text-3xl leading-display text-ink">Your offers</h1>
        <Badge variant="neutral">Demo data</Badge>
      </div>

      <IntentChips chips={state.intent} />

      {removedText ? <p className="text-sm text-muted">{removedText}</p> : null}

      {!finished && workingText ? <p className="text-sm text-muted">{workingText}</p> : null}

      {waiting && state.questions ? <Questions runId={runId} questions={state.questions} /> : null}

      {quoting && !cancelled ? (
        <PartnerProgress contacted={state.contacted} partners={state.partners} />
      ) : null}

      {degraded.length > 0 ? (
        <div className="flex flex-col gap-1 rounded-control bg-caution-tint px-4 py-3 text-sm text-caution">
          {degraded.map((line) => (
            <p key={line}>{line}</p>
          ))}
        </div>
      ) : null}

      {failed ? (
        <div role="alert" className="flex flex-col gap-3 rounded-card bg-danger-tint p-5">
          <h2 className="text-xl font-medium text-danger">This search did not finish</h2>
          <p className="text-base text-ink">{failureText(state.failure?.code)}</p>
          <p className="text-sm text-ink">
            Request id <code className="font-mono">{requestId}</code>
          </p>
          <div>
            <Button asChild>
              <Link href="/">{state.failure?.retryable ? "Try again" : "Start a new search"}</Link>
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

      {checking ? (
        <p role="status" className="text-sm text-muted">
          Checking explanations…
        </p>
      ) : null}

      {state.offers.length > 0 ? (
        <ol aria-label="Ranked offers" className="flex flex-col gap-4">
          {state.offers.map((offer, index) => (
            <li
              key={offer.quote_id}
              className="animate-rise"
              style={{ animationDelay: `${Math.min(index, 3) * 50}ms` }}
            >
              <OfferCard
                runId={runId}
                offer={offer}
                claims={state.claims[offer.quote_id]}
                removed={state.removed[offer.quote_id]}
              />
            </li>
          ))}
        </ol>
      ) : finished && !failed && !cancelled ? (
        <div className="flex flex-col gap-3">
          <h2 className="text-xl font-medium text-ink">No offers matched</h2>
          {noMatchReasons.length > 0 ? (
            <>
              <p className="text-base text-muted">Lenders could not offer a loan because:</p>
              <ul className="flex list-disc flex-col gap-1 pl-5 text-base text-ink">
                {noMatchReasons.map((text) => (
                  <li key={text}>{text}</li>
                ))}
              </ul>
            </>
          ) : (
            <p className="text-base text-muted">{NO_REASONS_TEXT}</p>
          )}
          <div>
            <Button asChild>
              <Link href="/">Start a new search</Link>
            </Button>
          </div>
        </div>
      ) : !finished && !waiting ? (
        <SkeletonCards />
      ) : null}

      {askable ? (
        <AskQuestion
          runId={runId}
          offers={state.offers.map((offer) => ({
            quoteId: offer.quote_id,
            name: offer.partner_display_name,
          }))}
        />
      ) : null}
    </main>
  );
}
