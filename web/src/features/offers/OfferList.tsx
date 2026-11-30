"use client";

import { motion, useReducedMotion } from "motion/react";
import type { OfferSummary, VerifiedClaimOut } from "@/lib/api/types";
import { duration, easeOut, motionFor, staggerDelay } from "@/lib/motion";
import { OfferCard } from "./OfferCard";
import { arrivalOrder } from "./arrivals";

/**
 * The ranked offers. An offer that arrives rises in, a little after the one
 * before it; one that was already on the page when it opened does not move at
 * all. When the order changes, each card slides to its new place. For a
 * person who asked for less motion, every card is simply there.
 *
 * `present` is the quotes the page opened with. It comes from the page's first
 * snapshot, not from this list's first render, because the list is mounted at
 * the moment the offers arrive.
 */
export function OfferList({
  runId,
  offers,
  claims,
  removed,
  present,
}: {
  runId: string;
  offers: readonly OfferSummary[];
  claims: Readonly<Record<string, readonly VerifiedClaimOut[] | undefined>>;
  removed: Readonly<Record<string, number | undefined>>;
  present: ReadonlySet<string>;
}) {
  const reduced = useReducedMotion() === true;
  const arrivals = arrivalOrder(offers, present);

  return (
    <ol aria-label="Ranked offers" className="flex flex-col gap-4">
      {offers.map((offer) => (
        <motion.li
          key={offer.quote_id}
          layout={reduced ? false : "position"}
          variants={motionFor(reduced, staggerDelay(arrivals.get(offer.quote_id) ?? 0))}
          initial={reduced || !arrivals.has(offer.quote_id) ? false : "hidden"}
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
