"use client";

import { useEffect, useReducer, useRef } from "react";
import type { RunEvent, RunSnapshot } from "@/lib/api/types";
import { initialConnection, linkReducer, type Link } from "./connection";
import {
  applyEvents,
  isFinalEvent,
  isTerminalStatus,
  parseRunEvent,
  stateFromSnapshot,
  type RunState,
} from "./runReducer";

/** Consecutive stream errors before the hook falls back to polling. */
const MAX_CONSECUTIVE_ERRORS = 3;
const POLL_INTERVAL_MS = 2_000;
const REQUEST_ID = /^[\w-]{1,64}$/;

function reduceEvents(state: RunState, events: readonly RunEvent[]): RunState {
  return applyEvents(state, events);
}

/** The id a response carries for the request, or `null` when it has none we can show. */
function requestIdOf(response: Response): string | null {
  const value = response.headers.get("x-request-id");
  return value !== null && REQUEST_ID.test(value) ? value : null;
}

/**
 * Live state of a run and how the page stands with the service. Starts from the
 * server-loaded snapshot, follows the event stream from the last event seen, and
 * closes once the run is over. If the stream keeps failing it polls the snapshot
 * until the run is over, so the page still reaches its final state. What is on
 * the page is never dropped when the connection is.
 */
export function useRunEvents(
  runId: string,
  snapshot: RunSnapshot,
): { state: RunState; link: Link } {
  const [state, dispatch] = useReducer(reduceEvents, snapshot, stateFromSnapshot);
  const [connection, report] = useReducer(linkReducer, initialConnection);

  const lastSeq = useRef(state.lastSeq);
  useEffect(() => {
    lastSeq.current = state.lastSeq;
  }, [state.lastSeq]);

  const finished = isTerminalStatus(state.status);
  const watching = useRef(!finished);
  useEffect(() => {
    watching.current = !finished;
  }, [finished]);

  // The browser's own word on whether there is a network, for as long as the page is open.
  useEffect(() => {
    if (!navigator.onLine) report({ type: "offline" });
    const goOffline = () => report({ type: "offline" });
    const goOnline = () => report({ type: "online", watching: watching.current });
    window.addEventListener("offline", goOffline);
    window.addEventListener("online", goOnline);
    return () => {
      window.removeEventListener("offline", goOffline);
      window.removeEventListener("online", goOnline);
    };
  }, []);

  useEffect(() => {
    if (finished) return;

    let source: EventSource | null = null;
    let timer: ReturnType<typeof setInterval> | null = null;
    let closed = false;
    let consecutiveErrors = 0;

    const poll = async () => {
      try {
        const response = await fetch(`/api/runs/${encodeURIComponent(runId)}`, {
          cache: "no-store",
          credentials: "same-origin",
        });
        if (response.status === 404 && timer !== null) {
          clearInterval(timer);
          timer = null;
          return;
        }
        if (!response.ok) {
          if (!closed) report({ type: "failed", requestId: requestIdOf(response) });
          return;
        }
        const body: RunSnapshot = await response.json();
        if (closed) return;
        report({ type: "alive" });
        dispatch(body.events);
      } catch {
        // The next tick tries again.
        if (!closed) report({ type: "failed", requestId: null });
      }
    };

    const startPolling = () => {
      source?.close();
      source = null;
      if (timer !== null) return;
      void poll();
      timer = setInterval(() => void poll(), POLL_INTERVAL_MS);
    };

    const url = `/api/runs/${encodeURIComponent(runId)}/events?after=${lastSeq.current}`;
    source = new EventSource(url);
    source.onopen = () => report({ type: "alive" });
    source.onmessage = (message: MessageEvent<string>) => {
      consecutiveErrors = 0;
      report({ type: "alive" });
      const event = parseRunEvent(message.data);
      if (event === null) return;
      dispatch([event]);
      if (isFinalEvent(event)) source?.close();
    };
    source.onerror = () => {
      consecutiveErrors += 1;
      report({ type: "retrying" });
      // A stream the browser has given up on (for example after a rejected
      // response) will not reconnect, so waiting for more errors would hang.
      if (
        source?.readyState === EventSource.CLOSED ||
        consecutiveErrors >= MAX_CONSECUTIVE_ERRORS
      ) {
        startPolling();
      }
    };

    // Back online: ask once at once instead of waiting for the stream's own retry.
    const askNow = () => void poll();
    window.addEventListener("online", askNow);

    return () => {
      closed = true;
      source?.close();
      if (timer !== null) clearInterval(timer);
      window.removeEventListener("online", askNow);
    };
  }, [runId, finished]);

  return { state, link: connection.link };
}
