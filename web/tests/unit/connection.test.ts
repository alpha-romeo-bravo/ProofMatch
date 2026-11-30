import { describe, expect, it } from "vitest";
import {
  FAILURES_BEFORE_ERROR,
  OFFLINE_TEXT,
  RECONNECTING_TEXT,
  announcementFor,
  initialConnection,
  linkReducer,
  type ConnectionEvent,
  type ConnectionState,
} from "@/features/run/connection";

function run(events: readonly ConnectionEvent[], from: ConnectionState = initialConnection) {
  return events.reduce(linkReducer, from);
}

describe("linkReducer", () => {
  it("starts live", () => {
    expect(initialConnection.link).toEqual({ kind: "live" });
  });

  it("goes offline when the browser says so, and stays so on every repeat", () => {
    const offline = run([{ type: "offline" }]);
    expect(offline.link).toEqual({ kind: "offline" });
    expect(linkReducer(offline, { type: "offline" })).toBe(offline);
  });

  it("reconnects after coming back online while the run is still going", () => {
    const state = run([{ type: "offline" }, { type: "online", watching: true }]);
    expect(state.link).toEqual({ kind: "reconnecting" });
  });

  it("is live at once after coming back online when nothing is being watched", () => {
    const state = run([{ type: "offline" }, { type: "online", watching: false }]);
    expect(state.link).toEqual({ kind: "live" });
  });

  it("ignores coming online when it was never offline", () => {
    expect(linkReducer(initialConnection, { type: "online", watching: true })).toBe(
      initialConnection,
    );
  });

  it("is live again as soon as anything arrives", () => {
    const state = run([{ type: "offline" }, { type: "online", watching: true }, { type: "alive" }]);
    expect(state.link).toEqual({ kind: "live" });
    expect(linkReducer(state, { type: "alive" })).toBe(state);
  });

  it("stays offline until the browser says it is online, whatever still arrives", () => {
    const offline = run([{ type: "offline" }]);
    expect(linkReducer(offline, { type: "alive" })).toBe(offline);
    expect(linkReducer(offline, { type: "retrying" })).toBe(offline);
  });

  it("shows reconnecting while the stream retries, without counting a failure", () => {
    const state = run([{ type: "retrying" }, { type: "retrying" }, { type: "retrying" }]);
    expect(state.link).toEqual({ kind: "reconnecting" });
    expect(state.failures).toBe(0);
  });

  it("turns a run of refused polls into an error that keeps the request id", () => {
    let state = initialConnection;
    for (let count = 1; count < FAILURES_BEFORE_ERROR; count += 1) {
      state = linkReducer(state, { type: "failed", requestId: `id-${count}` });
      expect(state.link).toEqual({ kind: "reconnecting" });
    }
    state = linkReducer(state, { type: "failed", requestId: "last-id" });
    expect(state.link).toEqual({ kind: "error", requestId: "last-id" });
  });

  it("counts failures only in a row", () => {
    let state = run([
      { type: "failed", requestId: null },
      { type: "failed", requestId: null },
      { type: "alive" },
    ]);
    expect(state.failures).toBe(0);
    state = run(
      [
        { type: "failed", requestId: null },
        { type: "failed", requestId: null },
      ],
      state,
    );
    expect(state.link.kind).toBe("reconnecting");
  });

  it("stays offline, not in error, when polls fail without a network", () => {
    let state = run([{ type: "offline" }]);
    for (let count = 0; count < 2 * FAILURES_BEFORE_ERROR; count += 1) {
      state = linkReducer(state, { type: "failed", requestId: null });
    }
    expect(state.link).toEqual({ kind: "offline" });
  });

  it("keeps the first error, and its request id, however many more polls fail", () => {
    const failed = run([
      ...Array.from({ length: FAILURES_BEFORE_ERROR - 1 }, () => ({
        type: "failed" as const,
        requestId: null,
      })),
      { type: "failed", requestId: "first-id" },
    ]);
    expect(failed.link).toEqual({ kind: "error", requestId: "first-id" });
    expect(linkReducer(failed, { type: "failed", requestId: "second-id" })).toBe(failed);
    expect(linkReducer(failed, { type: "failed", requestId: null })).toBe(failed);
  });

  it("starts a new count, and may take a new request id, once the connection has recovered", () => {
    const failed = run(
      Array.from({ length: FAILURES_BEFORE_ERROR }, () => ({
        type: "failed" as const,
        requestId: "old-id",
      })),
    );
    const again = run(
      [
        { type: "alive" },
        ...Array.from({ length: FAILURES_BEFORE_ERROR }, () => ({
          type: "failed" as const,
          requestId: "new-id",
        })),
      ],
      failed,
    );
    expect(again.link).toEqual({ kind: "error", requestId: "new-id" });
  });

  it("leaves an error only when something arrives", () => {
    const failed = run(
      Array.from({ length: FAILURES_BEFORE_ERROR }, () => ({
        type: "failed" as const,
        requestId: null,
      })),
    );
    expect(failed.link).toEqual({ kind: "error", requestId: null });
    expect(linkReducer(failed, { type: "retrying" })).toBe(failed);
    expect(linkReducer(failed, { type: "alive" }).link).toEqual({ kind: "live" });
  });
});

describe("announcementFor", () => {
  it("says nothing while live and nothing for an error, which has its own alert", () => {
    expect(announcementFor({ kind: "live" })).toBe("");
    expect(announcementFor({ kind: "error", requestId: "x" })).toBe("");
  });

  it("uses the agreed words", () => {
    expect(announcementFor({ kind: "offline" })).toBe(OFFLINE_TEXT);
    expect(OFFLINE_TEXT).toBe("You're offline. We'll keep what's here and reconnect.");
    expect(announcementFor({ kind: "reconnecting" })).toBe(RECONNECTING_TEXT);
    expect(RECONNECTING_TEXT).toBe("Reconnecting…");
  });

  it("gives the same text for the same status, so a re-render announces nothing new", () => {
    const first = announcementFor({ kind: "reconnecting" });
    const again = announcementFor({ kind: "reconnecting" });
    expect(again).toBe(first);
    const states = run([{ type: "retrying" }, { type: "retrying" }, { type: "retrying" }]);
    expect(announcementFor(states.link)).toBe(first);
  });

  it("changes the text once for each change of status", () => {
    const sequence = [
      { type: "offline" },
      { type: "offline" },
      { type: "online", watching: true },
      { type: "retrying" },
      { type: "alive" },
      { type: "alive" },
    ] as const;
    const spoken: string[] = [];
    let state = initialConnection;
    for (const event of sequence) {
      state = linkReducer(state, event);
      const text = announcementFor(state.link);
      if (spoken.at(-1) !== text) spoken.push(text);
    }
    expect(spoken).toEqual([OFFLINE_TEXT, RECONNECTING_TEXT, ""]);
  });
});
