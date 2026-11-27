import { describe, expect, it } from "vitest";
import type { OfferSummary, RunEvent, RunSnapshot } from "@/lib/api/types";
import {
  applyEvents,
  initialRunState,
  isFinalEvent,
  isTerminalStatus,
  parseRunEvent,
  runReducer,
  stateFromSnapshot,
} from "@/features/run/runReducer";

const RUN_ID = "0b6b629a-1d61-4870-a577-a68f5461f7b1";
const AT = "2026-11-27T10:00:00Z";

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

const events = {
  status: (seq: number, s: "PARSING" | "QUOTING" | "RANKING" | "CANCELLED"): RunEvent => ({
    seq,
    type: "run.status",
    run_id: RUN_ID,
    at: AT,
    data: { status: s },
  }),
  intent: (seq: number): RunEvent => ({
    seq,
    type: "intent.parsed",
    run_id: RUN_ID,
    at: AT,
    data: { fields: [{ field: "amount", label: "Amount", value: "$10,000" }] },
  }),
  responded: (seq: number, key: string): RunEvent => ({
    seq,
    type: "partner.responded",
    run_id: RUN_ID,
    at: AT,
    data: { partner_key: key, display_name: `Lender ${key}`, latency_ms: 120 },
  }),
  failed: (seq: number, key: string): RunEvent => ({
    seq,
    type: "partner.failed",
    run_id: RUN_ID,
    at: AT,
    data: { partner_key: key, display_name: `Lender ${key}`, reason_code: "timeout" },
  }),
  contacted: (seq: number, keys: string[]): RunEvent => ({
    seq,
    type: "partners.contacted",
    run_id: RUN_ID,
    at: AT,
    data: { partners: keys.map((key) => ({ partner_key: key, display_name: `Lender ${key}` })) },
  }),
  noMatch: (seq: number, codes: string[] | null): RunEvent => ({
    seq,
    type: "run.completed",
    run_id: RUN_ID,
    at: AT,
    data: {
      status: "COMPLETED",
      degraded_reasons: [],
      no_match:
        codes === null
          ? null
          : {
              reason_counts: codes.map((code, index) => ({ reason_code: code, count: index + 1 })),
            },
    },
  }),
  ranked: (seq: number): RunEvent => ({
    seq,
    type: "offers.ranked",
    run_id: RUN_ID,
    at: AT,
    data: { offers: [offer(2), offer(1)] },
  }),
  completed: (seq: number): RunEvent => ({
    seq,
    type: "run.completed",
    run_id: RUN_ID,
    at: AT,
    data: { status: "COMPLETED_DEGRADED", degraded_reasons: ["partner_unavailable"] },
  }),
  runFailed: (seq: number): RunEvent => ({
    seq,
    type: "run.failed",
    run_id: RUN_ID,
    at: AT,
    data: { code: "internal_error", retryable: true },
  }),
};

function replay(list: RunEvent[]) {
  return list.reduce(runReducer, initialRunState(RUN_ID));
}

describe("initialRunState", () => {
  it("starts empty and received", () => {
    expect(initialRunState(RUN_ID)).toEqual({
      runId: RUN_ID,
      status: "RECEIVED",
      lastSeq: 0,
      intent: [],
      contacted: null,
      partners: {},
      offers: [],
      degradedReasons: [],
      noMatch: null,
    });
  });
});

describe("runReducer", () => {
  it("applies run.status", () => {
    const state = replay([events.status(1, "PARSING")]);
    expect(state.status).toBe("PARSING");
    expect(state.lastSeq).toBe(1);
  });

  it("applies intent.parsed", () => {
    const state = replay([events.intent(1)]);
    expect(state.intent).toEqual([{ field: "amount", label: "Amount", value: "$10,000" }]);
  });

  it("applies partner.responded", () => {
    const state = replay([events.responded(1, "a")]);
    expect(state.partners.a).toEqual({
      partnerKey: "a",
      displayName: "Lender a",
      outcome: "responded",
      latencyMs: 120,
    });
  });

  it("partner.failed marks partner failed", () => {
    const state = replay([events.failed(1, "b")]);
    expect(state.partners.b).toEqual({
      partnerKey: "b",
      displayName: "Lender b",
      outcome: "failed",
      reasonCode: "timeout",
    });
  });

  it("applies offers.ranked in rank order", () => {
    const state = replay([events.ranked(1)]);
    expect(state.offers.map((o) => o.rank)).toEqual([1, 2]);
  });

  it("run.completed sets terminal status and degraded reasons", () => {
    const state = replay([events.completed(1)]);
    expect(state.status).toBe("COMPLETED_DEGRADED");
    expect(isTerminalStatus(state.status)).toBe(true);
    expect(state.degradedReasons).toEqual(["partner_unavailable"]);
  });

  it("partners.contacted records who was asked, in order", () => {
    const state = replay([events.contacted(1, ["b", "a"])]);
    expect(state.contacted).toEqual([
      { partnerKey: "b", displayName: "Lender b" },
      { partnerKey: "a", displayName: "Lender a" },
    ]);
  });

  it("partners.contacted with no partners is an empty list, not null", () => {
    expect(replay([events.contacted(1, [])]).contacted).toEqual([]);
  });

  it("run.completed with no_match keeps the reason codes in API order and drops the counts", () => {
    const state = replay([events.noMatch(1, ["state", "amount"])]);
    expect(state.noMatch).toEqual({ reasonCodes: ["state", "amount"] });
  });

  it("run.completed with an empty no_match gives no reason codes", () => {
    expect(replay([events.noMatch(1, [])]).noMatch).toEqual({ reasonCodes: [] });
  });

  it("run.completed without no_match leaves noMatch null", () => {
    expect(replay([events.completed(1)]).noMatch).toBeNull();
    expect(replay([events.noMatch(1, null)]).noMatch).toBeNull();
  });

  it("run.failed sets the failed status and the failure", () => {
    const state = replay([events.runFailed(1)]);
    expect(state.status).toBe("FAILED");
    expect(state.failure).toEqual({ code: "internal_error", retryable: true });
  });

  it("ignores events with seq <= lastSeq", () => {
    const first = replay([events.status(1, "PARSING"), events.responded(2, "a")]);
    expect(runReducer(first, events.responded(2, "a"))).toBe(first);
    expect(runReducer(first, events.status(1, "QUOTING"))).toBe(first);
    expect(runReducer(first, events.failed(1, "a"))).toBe(first);
  });

  it("ignores unknown event types", () => {
    const state = replay([events.status(1, "PARSING")]);
    const unknown = { seq: 2, type: "something.new", run_id: RUN_ID, at: AT, data: {} };
    expect(runReducer(state, unknown as unknown as RunEvent)).toBe(state);
  });

  it("does not mutate the previous state", () => {
    const before = replay([events.responded(1, "a")]);
    const snapshot = structuredClone(before);
    runReducer(before, events.failed(2, "b"));
    expect(before).toEqual(snapshot);
  });
});

describe("stateFromSnapshot", () => {
  const list = [
    events.status(1, "PARSING"),
    events.intent(2),
    events.status(3, "QUOTING"),
    events.responded(4, "a"),
    events.failed(5, "b"),
  ];

  function snapshot(overrides: Partial<RunSnapshot> = {}): RunSnapshot {
    return {
      run_id: RUN_ID,
      status: "QUOTING",
      events: list,
      degraded_reasons: [],
      ...overrides,
    };
  }

  it("then replaying the same events changes nothing", () => {
    const state = stateFromSnapshot(snapshot());
    expect(list.reduce(runReducer, state)).toEqual(state);
    expect(state.lastSeq).toBe(5);
  });

  it("derives the status from the events, not from the snapshot status field", () => {
    // The snapshot's status was read after a later write than its events.
    const state = stateFromSnapshot(snapshot({ status: "COMPLETED" }));
    expect(state.status).toBe("QUOTING");
  });

  it("takes the latest status-bearing event even when events arrive unordered", () => {
    const state = stateFromSnapshot(snapshot({ events: [...list].reverse() }));
    expect(state.status).toBe("QUOTING");
    expect(state.lastSeq).toBe(5);
  });

  it("is received for a snapshot with no events", () => {
    const state = stateFromSnapshot(snapshot({ events: [], status: "PARSING" }));
    expect(state).toEqual(initialRunState(RUN_ID));
  });
});

describe("parseRunEvent", () => {
  it("parses an event envelope", () => {
    const event = events.status(1, "PARSING");
    expect(parseRunEvent(JSON.stringify(event))).toEqual(event);
  });

  it("returns null for text that is not an event", () => {
    expect(parseRunEvent("not json")).toBeNull();
    expect(parseRunEvent("[]")).toBeNull();
    expect(parseRunEvent('{"seq":"1","type":"run.status","data":{}}')).toBeNull();
    expect(parseRunEvent('{"seq":1,"type":2,"data":{}}')).toBeNull();
    expect(parseRunEvent('{"seq":1,"type":"run.status"}')).toBeNull();
  });
});

describe("applyEvents", () => {
  it("applies events in sequence order and skips ones already applied", () => {
    const list = [events.status(1, "PARSING"), events.responded(2, "a"), events.failed(3, "b")];
    const state = applyEvents(initialRunState(RUN_ID), [...list].reverse());
    expect(state.lastSeq).toBe(3);
    expect(Object.keys(state.partners).sort()).toEqual(["a", "b"]);
    expect(applyEvents(state, list)).toBe(state);
  });
});

describe("isFinalEvent", () => {
  it("is true for events after which the stream ends", () => {
    expect(isFinalEvent(events.completed(1))).toBe(true);
    expect(isFinalEvent(events.runFailed(1))).toBe(true);
    expect(isFinalEvent(events.status(1, "CANCELLED"))).toBe(true);
  });

  it("is false for the others", () => {
    expect(isFinalEvent(events.status(1, "QUOTING"))).toBe(false);
    expect(isFinalEvent(events.responded(1, "a"))).toBe(false);
    expect(isFinalEvent(events.ranked(1))).toBe(false);
  });
});
