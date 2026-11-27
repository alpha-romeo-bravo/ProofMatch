import type { IntentChip, OfferSummary, RunEvent, RunSnapshot, RunStatus } from "@/lib/api/types";

export type PartnerProgress = {
  partnerKey: string;
  displayName: string;
  outcome: "responded" | "failed";
  latencyMs?: number;
  reasonCode?: string;
};

export type ContactedPartner = { partnerKey: string; displayName: string };

export type RunState = {
  runId: string;
  status: RunStatus;
  /** Highest event sequence applied; the stream resumes after it. */
  lastSeq: number;
  intent: IntentChip[];
  /** The lenders being asked; `null` until the API says, empty when none could be asked. */
  contacted: ContactedPartner[] | null;
  partners: Record<string, PartnerProgress>;
  offers: OfferSummary[];
  degradedReasons: string[];
  /** Why no offer was produced, in the order the API sent the reasons; `null` otherwise. */
  noMatch: { reasonCodes: string[] } | null;
  failure?: { code: string; retryable: boolean };
};

const TERMINAL: readonly RunStatus[] = ["COMPLETED", "COMPLETED_DEGRADED", "FAILED", "CANCELLED"];

export function isTerminalStatus(status: RunStatus): boolean {
  return TERMINAL.includes(status);
}

export function initialRunState(runId: string): RunState {
  return {
    runId,
    status: "RECEIVED",
    lastSeq: 0,
    intent: [],
    contacted: null,
    partners: {},
    offers: [],
    degradedReasons: [],
    noMatch: null,
  };
}

/**
 * Apply one event. An event at or below `lastSeq` was already applied (a
 * reconnect or a snapshot overlap) and changes nothing; so does an event type
 * this version does not know.
 */
export function runReducer(state: RunState, event: RunEvent): RunState {
  if (event.seq <= state.lastSeq) return state;
  const next = { ...state, lastSeq: event.seq };
  switch (event.type) {
    case "run.status":
      return { ...next, status: event.data.status };
    case "intent.parsed":
      return { ...next, intent: event.data.fields };
    case "partners.contacted":
      return {
        ...next,
        contacted: event.data.partners.map((partner) => ({
          partnerKey: partner.partner_key,
          displayName: partner.display_name,
        })),
      };
    case "partner.responded":
      return {
        ...next,
        partners: {
          ...state.partners,
          [event.data.partner_key]: {
            partnerKey: event.data.partner_key,
            displayName: event.data.display_name,
            outcome: "responded",
            latencyMs: event.data.latency_ms,
          },
        },
      };
    case "partner.failed":
      return {
        ...next,
        partners: {
          ...state.partners,
          [event.data.partner_key]: {
            partnerKey: event.data.partner_key,
            displayName: event.data.display_name,
            outcome: "failed",
            reasonCode: event.data.reason_code,
          },
        },
      };
    case "offers.ranked":
      return { ...next, offers: [...event.data.offers].sort((a, b) => a.rank - b.rank) };
    case "run.completed":
      return {
        ...next,
        status: event.data.status,
        degradedReasons: event.data.degraded_reasons,
        noMatch: event.data.no_match
          ? { reasonCodes: event.data.no_match.reason_counts.map((entry) => entry.reason_code) }
          : null,
      };
    case "run.failed":
      return {
        ...next,
        status: "FAILED",
        failure: { code: event.data.code, retryable: event.data.retryable },
      };
    default:
      return state;
  }
}

/** Apply events in sequence order; ones already applied change nothing. */
export function applyEvents(state: RunState, events: readonly RunEvent[]): RunState {
  return [...events].sort((a, b) => a.seq - b.seq).reduce(runReducer, state);
}

/** True for the event after which the API ends the stream. */
export function isFinalEvent(event: RunEvent): boolean {
  switch (event.type) {
    case "run.completed":
    case "run.failed":
      return true;
    case "run.status":
      return isTerminalStatus(event.data.status);
    default:
      return false;
  }
}

/**
 * State from a snapshot. The status comes from replaying the snapshot's own
 * events, not from its `status` field, which may have been read after a later
 * write than the events were: the state shown is always one its events explain.
 */
export function stateFromSnapshot(snapshot: RunSnapshot): RunState {
  return applyEvents(initialRunState(snapshot.run_id), snapshot.events);
}

/** Parse the `data` of a server-sent event; `null` when it is not an event envelope. */
export function parseRunEvent(data: string): RunEvent | null {
  let value: unknown;
  try {
    value = JSON.parse(data);
  } catch {
    return null;
  }
  if (typeof value !== "object" || value === null) return null;
  const candidate = value as Record<string, unknown>;
  if (
    typeof candidate.seq !== "number" ||
    typeof candidate.type !== "string" ||
    typeof candidate.data !== "object" ||
    candidate.data === null
  ) {
    return null;
  }
  // The shape is checked up to the envelope; the reducer ignores unknown types.
  return value as RunEvent;
}
