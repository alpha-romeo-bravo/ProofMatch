"use client";

import { useCallback, useEffect, useReducer, useRef } from "react";
import type { QuestionAnswer, QuestionList } from "@/lib/api/types";
import { rateLimitText, retryAfterSeconds } from "@/lib/rateLimit";

const ASK_TIMEOUT_MS = 35_000;
const LIST_TIMEOUT_MS = 10_000;

export type Failure = "busy" | "limit" | "rate" | "failed";

/** One question as sent: its text and the key that makes a retry of it safe. */
export type Attempt = { text: string; key: string };

export type QuestionsState = {
  phase: "idle" | "sending" | "answered" | "declined" | "error";
  /** Oldest first. */
  answers: readonly QuestionAnswer[];
  /** The question whose outcome is unknown or refused; `null` once an answer settles it. */
  attempt: Attempt | null;
  failure: Failure | null;
  /** Seconds the server asked for before another try, when the failure is `rate`. */
  retryAfterS?: number;
};

export type Action =
  | { type: "loaded"; answers: readonly QuestionAnswer[] }
  | { type: "send"; attempt: Attempt }
  | { type: "answered"; answer: QuestionAnswer }
  | { type: "failed"; failure: Failure; retryAfterS?: number };

export const initialState: QuestionsState = {
  phase: "idle",
  answers: [],
  attempt: null,
  failure: null,
};

/**
 * The attempt for a question about to be sent. A retry of the same text keeps
 * its key, so the server never counts it twice; any other text gets a new key.
 */
export function nextAttempt(
  previous: Attempt | null,
  text: string,
  makeKey: () => string,
): Attempt {
  return previous !== null && previous.text === text ? previous : { text, key: makeKey() };
}

function withAnswer(answers: readonly QuestionAnswer[], answer: QuestionAnswer) {
  return answers.some((item) => item.question_id === answer.question_id)
    ? answers
    : [...answers, answer];
}

export function reduce(state: QuestionsState, action: Action): QuestionsState {
  switch (action.type) {
    case "loaded": {
      // What was asked before comes first; anything already shown is not repeated.
      const known = new Set(state.answers.map((item) => item.question_id));
      const earlier = action.answers.filter((item) => !known.has(item.question_id));
      return earlier.length === 0 ? state : { ...state, answers: [...earlier, ...state.answers] };
    }
    case "send":
      return {
        ...state,
        phase: "sending",
        attempt: action.attempt,
        failure: null,
        retryAfterS: undefined,
      };
    case "answered":
      return {
        phase: action.answer.status === "answered" ? "answered" : "declined",
        answers: withAnswer(state.answers, action.answer),
        attempt: null,
        failure: null,
      };
    case "failed":
      return { ...state, phase: "error", failure: action.failure, retryAfterS: action.retryAfterS };
  }
}

/** The kind of failure for a problem code. The server's own words are never shown. */
export function failureKind(code: unknown): Failure {
  if (code === "question_busy") return "busy";
  if (code === "question_limit") return "limit";
  return "failed";
}

const FAILURE_TEXT: Readonly<Record<Exclude<Failure, "rate">, string>> = {
  busy: "Your last question is still being checked.",
  limit: "That's the limit of questions for this search.",
  failed: "Couldn't send your question. Try again.",
};

export function failureText(failure: Failure, retryAfterS?: number): string {
  return failure === "rate" ? rateLimitText(retryAfterS) : FAILURE_TEXT[failure];
}

function isOfferClaims(value: unknown): boolean {
  if (typeof value !== "object" || value === null) return false;
  const group = value as { quote_id?: unknown; claims?: unknown };
  return typeof group.quote_id === "string" && Array.isArray(group.claims);
}

function isAnswer(value: unknown): value is QuestionAnswer {
  if (typeof value !== "object" || value === null) return false;
  const body = value as Partial<Record<keyof QuestionAnswer, unknown>>;
  return (
    typeof body.question_id === "string" &&
    typeof body.question === "string" &&
    (body.status === "answered" || body.status === "not_found" || body.status === "unverified") &&
    Array.isArray(body.offers) &&
    body.offers.every(isOfferClaims) &&
    Array.isArray(body.redaction) &&
    typeof body.removed === "number"
  );
}

export type Outcome =
  | { type: "answered"; answer: QuestionAnswer }
  | { type: "failed"; failure: Failure; retryAfterS?: number };

/**
 * What a reply to asking means: an answer, or the failure its problem code names.
 * A 429 is a pause of `retryAfterS` seconds, whatever its body says.
 */
export function outcomeOf(status: number, body: unknown, retryAfterS?: number): Outcome {
  if (status === 429) return { type: "failed", failure: "rate", retryAfterS };
  if (status === 200) {
    return isAnswer(body)
      ? { type: "answered", answer: body }
      : { type: "failed", failure: "failed" };
  }
  const code = typeof body === "object" && body !== null ? (body as { code?: unknown }).code : null;
  return { type: "failed", failure: failureKind(code) };
}

async function readJson(response: Response): Promise<unknown> {
  try {
    return await response.json();
  } catch {
    return null;
  }
}

function isList(value: unknown): value is QuestionList {
  if (typeof value !== "object" || value === null) return false;
  const questions = (value as { questions?: unknown }).questions;
  return Array.isArray(questions) && questions.every(isAnswer);
}

/**
 * The questions of one run: earlier ones are read when it mounts, and each new
 * one is sent once at a time. A failed read of the earlier ones shows none.
 */
export function useQuestions(runId: string) {
  const [state, dispatch] = useReducer(reduce, initialState);
  // Set at once, not through state: a second submit can arrive before React re-renders.
  const inFlight = useRef(false);
  const attempt = useRef<Attempt | null>(null);
  const path = `/api/runs/${encodeURIComponent(runId)}/questions`;

  useEffect(() => {
    let current = true;
    (async () => {
      try {
        const response = await fetch(path, {
          credentials: "same-origin",
          signal: AbortSignal.timeout(LIST_TIMEOUT_MS),
        });
        if (!response.ok) return;
        const body = await readJson(response);
        if (current && isList(body)) dispatch({ type: "loaded", answers: body.questions });
      } catch {
        // Nothing earlier to show.
      }
    })();
    return () => {
      current = false;
    };
  }, [path]);

  /** Sends one question. Resolves true once it has an answer, which may be a decline. */
  const ask = useCallback(
    async (typed: string): Promise<boolean> => {
      const text = typed.trim();
      if (text === "" || inFlight.current) return false;
      inFlight.current = true;
      const sent = nextAttempt(attempt.current, text, () => crypto.randomUUID());
      attempt.current = sent;
      dispatch({ type: "send", attempt: sent });
      try {
        const response = await fetch(path, {
          method: "POST",
          headers: { "content-type": "application/json", "idempotency-key": sent.key },
          body: JSON.stringify({ question: text }),
          credentials: "same-origin",
          signal: AbortSignal.timeout(ASK_TIMEOUT_MS),
        });
        const outcome = outcomeOf(
          response.status,
          await readJson(response),
          retryAfterSeconds(response.headers),
        );
        if (outcome.type === "answered") {
          attempt.current = null;
          dispatch({ type: "answered", answer: outcome.answer });
          return true;
        }
        dispatch({ type: "failed", failure: outcome.failure, retryAfterS: outcome.retryAfterS });
        return false;
      } catch {
        // No answer: the question may have arrived, so a retry keeps the same key.
        dispatch({ type: "failed", failure: "failed" });
        return false;
      } finally {
        inFlight.current = false;
      }
    },
    [path],
  );

  return { state, ask };
}
