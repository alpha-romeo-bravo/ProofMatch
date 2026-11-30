import type { OfferSummary, RunSnapshot } from "@/lib/api/types";
import { stateFromSnapshot } from "@/features/run/runReducer";

/** The offers a snapshot already carried: the ones on the page when it opened. */
export function quotesAtLoad(snapshot: RunSnapshot): ReadonlySet<string> {
  return new Set(stateFromSnapshot(snapshot).offers.map((offer) => offer.quote_id));
}

/**
 * Each offer that was not there at load, with its place among those that
 * arrived, so they can enter one after another.
 */
export function arrivalOrder(
  offers: readonly OfferSummary[],
  present: ReadonlySet<string>,
): ReadonlyMap<string, number> {
  const arrivals = offers.filter((offer) => !present.has(offer.quote_id));
  return new Map(arrivals.map((offer, index) => [offer.quote_id, index]));
}
