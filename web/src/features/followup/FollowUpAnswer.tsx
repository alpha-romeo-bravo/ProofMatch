"use client";

import { useState } from "react";
import { ClaimList } from "@/features/offers/OfferClaims";
import { removedClaimsText } from "@/features/offers/evidenceText";
import { redactionText } from "@/features/run/redactionText";
import type { QuestionAnswer } from "@/lib/api/types";
import { labelGroups, type OfferName } from "./groupClaims";

/**
 * One question and how it ended. The question is the person's own words with
 * personal details masked, shown as text. Under it are the claims that passed
 * verification, under the name of the offer each is about and each opening its
 * source, or the sentence the server sends for a question it could not answer.
 */
export function FollowUpAnswer({
  runId,
  answer,
  offers,
}: {
  runId: string;
  answer: QuestionAnswer;
  offers: readonly OfferName[];
}) {
  const [openId, setOpenId] = useState<string | null>(null);
  const removedDetails = redactionText(answer.redaction, "question");
  const groups = labelGroups(answer.offers, offers);

  return (
    <li className="flex flex-col gap-3 rounded-card border border-line bg-surface p-5">
      <p className="text-base font-medium break-words text-ink">{answer.question}</p>
      {removedDetails ? <p className="text-sm text-muted">{removedDetails}</p> : null}

      {groups.map((group) => (
        <section key={group.quoteId} className="flex flex-col gap-1">
          {group.name !== null ? (
            <h3 className="text-sm break-words text-muted">{group.name}</h3>
          ) : null}
          <ClaimList runId={runId} claims={group.claims} openId={openId} onOpenChange={setOpenId} />
        </section>
      ))}
      {answer.message ? <p className="text-base text-ink">{answer.message}</p> : null}
      {answer.removed > 0 ? (
        <p className="text-sm text-muted">{removedClaimsText(answer.removed)}</p>
      ) : null}
    </li>
  );
}
