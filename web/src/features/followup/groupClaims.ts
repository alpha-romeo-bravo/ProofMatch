import type { FollowUpOfferClaims, VerifiedClaimOut } from "@/lib/api/types";

/** An offer of the run as the question section knows it: which quote, and what to call it. */
export type OfferName = { quoteId: string; name: string };

export type LabelledGroup = {
  quoteId: string;
  /** The offer's display name, or `null` for an offer this run does not list. */
  name: string | null;
  claims: readonly VerifiedClaimOut[];
};

/**
 * The claims of an answer, one group for each offer, in the order the server
 * sent them (the offers' rank order). A group of an unknown offer keeps its
 * claims and has no name; a group with no claims is not shown.
 */
export function labelGroups(
  offers: readonly FollowUpOfferClaims[],
  names: readonly OfferName[],
): LabelledGroup[] {
  const byQuote = new Map(names.map((offer) => [offer.quoteId, offer.name]));
  return offers
    .filter((group) => group.claims.length > 0)
    .map((group) => ({
      quoteId: group.quote_id,
      name: byQuote.get(group.quote_id) ?? null,
      claims: group.claims,
    }));
}
