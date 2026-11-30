import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { OfferSummary, RunEvent, RunSnapshot } from "@/lib/api/types";
import { OfferList } from "@/features/offers/OfferList";
import { arrivalOrder, quotesAtLoad } from "@/features/offers/arrivals";

const RUN_ID = "0b6b629a-1d61-4870-a577-a68f5461f7b1";

function offer(rank: number): OfferSummary {
  return {
    quote_id: `quote-${rank}`,
    rank,
    partner_key: `demo-${rank}`,
    partner_display_name: `Test lender ${rank}`,
    monthly_payment_cents: 33214,
    total_cost_cents: 1195704,
    net_received_cents: 1000000,
    apr: "15.605",
    term_months: 36,
    match_status: "likely",
    sponsored: false,
  };
}

function snapshotWith(events: RunEvent[]): RunSnapshot {
  return { run_id: RUN_ID, status: "QUOTING", events } as unknown as RunSnapshot;
}

const ranked = (offers: OfferSummary[]): RunEvent => ({
  seq: 2,
  type: "offers.ranked",
  run_id: RUN_ID,
  at: "2026-11-27T10:00:00Z",
  data: { offers },
});

describe("quotesAtLoad", () => {
  it("is empty when the page opens before any offer exists", () => {
    expect(quotesAtLoad(snapshotWith([])).size).toBe(0);
  });

  it("holds the offers a snapshot already carried", () => {
    const present = quotesAtLoad(snapshotWith([ranked([offer(1), offer(2)])]));
    expect([...present].sort()).toEqual(["quote-1", "quote-2"]);
  });
});

describe("arrivalOrder", () => {
  const offers = [offer(1), offer(2), offer(3)];

  it("puts every offer that was not there at load in the order it arrived", () => {
    const order = arrivalOrder(offers, new Set());
    expect([...order.entries()]).toEqual([
      ["quote-1", 0],
      ["quote-2", 1],
      ["quote-3", 2],
    ]);
  });

  it("leaves out offers that were already on the page", () => {
    const order = arrivalOrder(offers, new Set(["quote-1", "quote-3"]));
    expect([...order.entries()]).toEqual([["quote-2", 0]]);
  });

  it("is empty when everything was there at load", () => {
    expect(arrivalOrder(offers, new Set(offers.map((o) => o.quote_id))).size).toBe(0);
  });
});

describe("OfferList", () => {
  const html = (present: ReadonlySet<string>) =>
    renderToStaticMarkup(
      createElement(OfferList, {
        runId: RUN_ID,
        offers: [offer(1), offer(2)],
        claims: {},
        removed: {},
        present,
      }),
    );

  it("starts offers that arrive hidden, so they can rise in", () => {
    expect(html(new Set()).match(/opacity:0/g)).toHaveLength(2);
  });

  it("shows offers that were there at load at once, with nothing to animate", () => {
    expect(html(new Set(["quote-1", "quote-2"]))).not.toContain("opacity:0");
  });
});
