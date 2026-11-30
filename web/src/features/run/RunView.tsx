"use client";

import Link from "next/link";
import { useState } from "react";
import { MotionConfig } from "motion/react";
import { AskQuestion } from "@/features/followup/AskQuestion";
import { OfferList } from "@/features/offers/OfferList";
import { quotesAtLoad } from "@/features/offers/arrivals";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import type { RunSnapshot, RunStatus } from "@/lib/api/types";
import { skeletonDelayMs } from "@/lib/motion";
import { useAfterDelay } from "@/lib/useAfterDelay";
import { ConnectionStatus } from "./ConnectionStatus";
import { DegradedBanner } from "./DegradedBanner";
import { ErrorPanel } from "./ErrorPanel";
import { IntentChips } from "./IntentChips";
import { NoMatch } from "./NoMatch";
import { degradedLines } from "./degradedText";
import { PartnerProgress } from "./PartnerProgress";
import { Questions } from "./Questions";
import { redactionText } from "./redactionText";
import { isTerminalStatus } from "./runReducer";
import { offersReadyText, statusLine } from "./statusLine";
import { useRunEvents } from "./useRunEvents";

const BEFORE_QUOTES: readonly RunStatus[] = ["RECEIVED", "PARSING", "NEEDS_INPUT"];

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

const LOST_TOUCH_TEXT = "We lost touch with your search. Try again to pick up where it left off.";

function SkeletonCards() {
  return (
    <ul aria-hidden="true" className="flex flex-col gap-4">
      {[0, 1, 2].map((slot) => (
        <li key={slot} className="h-44 animate-fade rounded-card bg-line/60" />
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
  const { state, link } = useRunEvents(runId, snapshot);
  // The offers on the page when it opened; any that arrive after it enter with motion.
  const [present] = useState(() => quotesAtLoad(snapshot));
  const finished = isTerminalStatus(state.status);
  const failed = state.status === "FAILED";
  const cancelled = state.status === "CANCELLED";
  const quoting = !BEFORE_QUOTES.includes(state.status) || Object.keys(state.partners).length > 0;
  const line = statusLine(state.status, state.offers.length);
  const checking = state.status === "EXPLAINING" || state.status === "VERIFYING";
  const waiting = state.status === "NEEDS_INPUT" && state.questions !== null;
  const removedText = redactionText(state.redaction);
  const degraded = degradedLines(state.degradedReasons);
  const waitingForOffers = state.offers.length === 0 && !finished && !waiting;
  // Placeholders show only for a wait that lasts, so a fast reply never flashes them.
  const showSkeleton = useAfterDelay(waitingForOffers, skeletonDelayMs);
  const askable =
    (state.status === "COMPLETED" || state.status === "COMPLETED_DEGRADED") &&
    state.offers.length > 0;

  return (
    <MotionConfig reducedMotion="user">
      <main id="main" className="mx-auto flex w-full max-w-3xl flex-1 flex-col gap-6 px-4 py-8">
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="font-display text-3xl leading-display text-ink">Your offers</h1>
          <Badge variant="neutral">Demo data</Badge>
        </div>

        {state.intent.length > 0 || !finished ? (
          // The row keeps its height before the chips arrive, so nothing below it moves.
          <div className="min-h-7">
            <IntentChips chips={state.intent} />
          </div>
        ) : null}

        {removedText ? <p className="text-sm text-muted">{removedText}</p> : null}

        {line ? (
          <p role={checking ? "status" : undefined} className="text-sm text-muted">
            {line}
          </p>
        ) : null}

        {waiting && state.questions ? (
          <Questions runId={runId} questions={state.questions} />
        ) : null}

        {quoting && !cancelled ? (
          <PartnerProgress contacted={state.contacted} partners={state.partners} />
        ) : null}

        <DegradedBanner lines={degraded} />

        {failed ? (
          <ErrorPanel sentence={failureText(state.failure?.code)} requestId={requestId}>
            <Button asChild>
              <Link href="/">Try again</Link>
            </Button>
          </ErrorPanel>
        ) : null}

        {link.kind === "error" && !finished ? (
          <ErrorPanel sentence={LOST_TOUCH_TEXT} requestId={link.requestId}>
            <Button type="button" onClick={() => window.location.reload()}>
              Try again
            </Button>
          </ErrorPanel>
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

        <ConnectionStatus link={link} />

        <p role="status" className="sr-only">
          {state.offers.length > 0 ? offersReadyText(state.offers.length) : ""}
        </p>

        {state.offers.length > 0 ? (
          <OfferList
            runId={runId}
            offers={state.offers}
            claims={state.claims}
            removed={state.removed}
            present={present}
          />
        ) : finished && !failed && !cancelled ? (
          <NoMatch runId={runId} reasonCodes={state.noMatch?.reasonCodes ?? []} />
        ) : showSkeleton ? (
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
    </MotionConfig>
  );
}
