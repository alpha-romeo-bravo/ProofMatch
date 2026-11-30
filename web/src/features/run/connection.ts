/** Refused or unanswered polls in a row before the page reports an error. */
export const FAILURES_BEFORE_ERROR = 3;

export const OFFLINE_TEXT = "You're offline. We'll keep what's here and reconnect.";
export const RECONNECTING_TEXT = "Reconnecting…";

/** How the page stands with the service. The content on the page is never touched by it. */
export type Link =
  | { kind: "live" }
  | { kind: "offline" }
  | { kind: "reconnecting" }
  | { kind: "error"; requestId: string | null };

export type ConnectionState = { link: Link; failures: number };

export type ConnectionEvent =
  | { type: "offline" }
  /** `watching` is true while the run is still going, so there is something to reconnect to. */
  | { type: "online"; watching: boolean }
  /** The stream is trying again after an error. */
  | { type: "retrying" }
  /** An event or a snapshot arrived. */
  | { type: "alive" }
  /** A poll was refused or got no answer; `requestId` is the one the response carried, if any. */
  | { type: "failed"; requestId: string | null };

export const initialConnection: ConnectionState = { link: { kind: "live" }, failures: 0 };

const LIVE: ConnectionState = initialConnection;

/**
 * The next state. An event that changes nothing returns the state it was given,
 * so a repeat never causes a render and never speaks again.
 */
export function linkReducer(state: ConnectionState, event: ConnectionEvent): ConnectionState {
  const { link } = state;
  switch (event.type) {
    case "offline":
      return link.kind === "offline" ? state : { link: { kind: "offline" }, failures: 0 };
    case "online":
      if (link.kind !== "offline") return state;
      return event.watching ? { link: { kind: "reconnecting" }, failures: 0 } : LIVE;
    case "alive":
      // The browser's word that it is offline stands until it says it is back.
      if (link.kind === "offline") return state;
      return link.kind === "live" && state.failures === 0 ? state : LIVE;
    case "retrying":
      if (link.kind !== "live") return state;
      return { link: { kind: "reconnecting" }, failures: state.failures };
    case "failed": {
      if (link.kind === "offline") return state;
      // The first error stands, with its request id, until something arrives.
      if (link.kind === "error") return state;
      const failures = state.failures + 1;
      if (failures >= FAILURES_BEFORE_ERROR) {
        return { link: { kind: "error", requestId: event.requestId }, failures };
      }
      return { link: { kind: "reconnecting" }, failures };
    }
  }
}

/**
 * The words for the page's one polite status line. The same status always
 * gives the same text, so showing it again says nothing new; an error has an
 * alert of its own and adds nothing here.
 */
export function announcementFor(link: Link): string {
  switch (link.kind) {
    case "offline":
      return OFFLINE_TEXT;
    case "reconnecting":
      return RECONNECTING_TEXT;
    default:
      return "";
  }
}
