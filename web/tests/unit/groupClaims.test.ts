import { describe, expect, it } from "vitest";
import { labelGroups } from "@/features/followup/groupClaims";
import type { FollowUpOfferClaims } from "@/lib/api/types";

const claim = (id: string) => ({ claim_id: id, kind: "fact" as const, text: `Sentence ${id}.` });
const group = (quote_id: string, ...ids: string[]): FollowUpOfferClaims => ({
  quote_id,
  claims: ids.map(claim),
});

const names = [
  { quoteId: "q1", name: "First Lender" },
  { quoteId: "q2", name: "Second Lender" },
];

describe("labelGroups", () => {
  it("names each group by its offer and keeps the order the server sent", () => {
    const groups = labelGroups([group("q1", "a", "b"), group("q2", "c")], names);
    expect(groups.map((item) => item.name)).toEqual(["First Lender", "Second Lender"]);
    expect(groups.map((item) => item.claims.map((c) => c.claim_id))).toEqual([["a", "b"], ["c"]]);
  });

  it("does not reorder by the names it is given", () => {
    const groups = labelGroups([group("q2", "c"), group("q1", "a")], names);
    expect(groups.map((item) => item.name)).toEqual(["Second Lender", "First Lender"]);
  });

  it("shows a group of an unknown offer without a name, and keeps its claims", () => {
    const groups = labelGroups([group("q9", "z"), group("q1", "a")], names);
    expect(groups).toHaveLength(2);
    expect(groups[0]).toMatchObject({ quoteId: "q9", name: null });
    expect(groups[0]?.claims.map((c) => c.claim_id)).toEqual(["z"]);
    expect(groups[1]?.name).toBe("First Lender");
  });

  it("has no groups when there are no claims", () => {
    expect(labelGroups([], names)).toEqual([]);
    expect(labelGroups([group("q1")], names)).toEqual([]);
  });
});
