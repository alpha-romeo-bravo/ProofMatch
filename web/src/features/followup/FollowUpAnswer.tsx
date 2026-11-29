"use client";

import { useState } from "react";
import { ClaimList } from "@/features/offers/OfferClaims";
import { removedClaimsText } from "@/features/offers/evidenceText";
import { redactionText } from "@/features/run/redactionText";
import type { QuestionAnswer } from "@/lib/api/types";

/**
 * One question and how it ended. The question is the person's own words with
 * personal details masked, shown as text. Under it are the claims that passed
 * verification, each opening its source, or the sentence the server sends for
 * a question it could not answer.
 */
export function FollowUpAnswer({ runId, answer }: { runId: string; answer: QuestionAnswer }) {
  const [openId, setOpenId] = useState<string | null>(null);
  const removedDetails = redactionText(answer.redaction, "question");

  return (
    <li className="flex flex-col gap-3 rounded-card border border-line bg-surface p-5">
      <p className="text-base font-medium break-words text-ink">{answer.question}</p>
      {removedDetails ? <p className="text-sm text-muted">{removedDetails}</p> : null}

      {answer.claims.length > 0 ? (
        <ClaimList runId={runId} claims={answer.claims} openId={openId} onOpenChange={setOpenId} />
      ) : null}
      {answer.message ? <p className="text-base text-ink">{answer.message}</p> : null}
      {answer.removed > 0 ? (
        <p className="text-sm text-muted">{removedClaimsText(answer.removed)}</p>
      ) : null}
    </li>
  );
}
