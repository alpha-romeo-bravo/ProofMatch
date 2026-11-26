"use client";

import { useEffect, useReducer, useRef } from "react";
import type { RunEvent, RunSnapshot } from "@/lib/api/types";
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

function reduceEvents(state: RunState, events: readonly RunEvent[]): RunState {
  return applyEvents(state, events);
}

/**
 * Live state of a run. Starts from the server-loaded snapshot, follows the
 * event stream from the last event seen, and closes once the run is over. If
 * the stream keeps failing it polls the snapshot until the run is over, so the
 * page still reaches its final state.
 */
export function useRunEvents(runId: string, snapshot: RunSnapshot): RunState {
  const [state, dispatch] = useReducer(reduceEvents, snapshot, stateFromSnapshot);

  const lastSeq = useRef(state.lastSeq);
  useEffect(() => {
    lastSeq.current = state.lastSeq;
  }, [state.lastSeq]);

  const finished = isTerminalStatus(state.status);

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
        if (!response.ok) return;
        const body: RunSnapshot = await response.json();
        if (!closed) dispatch(body.events);
      } catch {
        // The next tick tries again.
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
    source.onmessage = (message: MessageEvent<string>) => {
      consecutiveErrors = 0;
      const event = parseRunEvent(message.data);
      if (event === null) return;
      dispatch([event]);
      if (isFinalEvent(event)) source?.close();
    };
    source.onerror = () => {
      consecutiveErrors += 1;
      // A stream the browser has given up on (for example after a rejected
      // response) will not reconnect, so waiting for more errors would hang.
      if (
        source?.readyState === EventSource.CLOSED ||
        consecutiveErrors >= MAX_CONSECUTIVE_ERRORS
      ) {
        startPolling();
      }
    };

    return () => {
      closed = true;
      source?.close();
      if (timer !== null) clearInterval(timer);
    };
  }, [runId, finished]);

  return state;
}
