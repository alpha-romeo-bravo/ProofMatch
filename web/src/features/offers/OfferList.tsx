"use client";

import { useState } from "react";
import { motion, useReducedMotion } from "motion/react";
import type { OfferSummary, VerifiedClaimOut } from "@/lib/api/types";
import { duration, easeOut, motionFor, staggerDelay } from "@/lib/motion";
import { OfferCard } from "./OfferCard";

/**
 * The ranked offers. An offer that arrives rises in, a little after the one
 * before it; one that was already on the page when it opened does not move at
 * all. When the order changes, each card slides to its new place. For a
 * person who asked for less motion, every card is simply there.
 */
export function OfferList({
  runId,
  offers,
  claims,
  removed,
}: {
  runId: string;
  offers: readonly OfferSummary[];
  claims: Readonly<Record<string, readonly VerifiedClaimOut[] | undefined>>;
  removed: Readonly<Record<string, number | undefined>>;
}) {
  const reduced = useReducedMotion() === true;
  // Fixed when the list first renders: these were there before anything arrived.
  const [present] = useState(() => new Set(offers.map((offer) => offer.quote_id)));
  const arrivals = offers.filter((offer) => !present.has(offer.quote_id));

  return (
    <ol aria-label="Ranked offers" className="flex flex-col gap-4">
      {offers.map((offer) => (
        <motion.li
          key={offer.quote_id}
          layout={reduced ? false : "position"}
          variants={motionFor(reduced, staggerDelay(arrivals.indexOf(offer)))}
          initial={reduced || present.has(offer.quote_id) ? false : "hidden"}
          animate="shown"
          transition={{ layout: { duration: duration.base, ease: easeOut } }}
        >
          <OfferCard
            runId={runId}
            offer={offer}
            claims={claims[offer.quote_id]}
            removed={removed[offer.quote_id]}
          />
        </motion.li>
      ))}
    </ol>
  );
}
