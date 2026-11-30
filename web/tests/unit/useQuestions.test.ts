import { describe, expect, it } from "vitest";
import {
  failureKind,
  failureText,
  initialState,
  nextAttempt,
  outcomeOf,
  reduce,
  type QuestionsState,
} from "@/features/followup/useQuestions";
import type { QuestionAnswer } from "@/lib/api/types";

function answer(overrides: Partial<QuestionAnswer> = {}): QuestionAnswer {
  return {
    question_id: "11111111-1111-4111-8111-111111111111",
    question: "Is there a penalty if I repay early?",
    status: "answered",
    message: null,
    offers: [
      {
        quote_id: "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        claims: [{ claim_id: "c1", kind: "term", text: "There is no penalty." }],
      },
    ],
    removed: 0,
    redaction: [],
    ...overrides,
  };
}

const sequence = (...keys: string[]) => {
  let index = 0;
  return () => keys[index++] ?? `extra-${index}`;
};

describe("nextAttempt", () => {
  it("makes a key for the first question", () => {
    expect(nextAttempt(null, "Is it fixed?", sequence("k1"))).toEqual({
      text: "Is it fixed?",
      key: "k1",
    });
  });

  it("reuses the key for a retry of the same text", () => {
    const first = nextAttempt(null, "Is it fixed?", sequence("k1"));
    const again = nextAttempt(first, "Is it fixed?", sequence("k2"));
    expect(again.key).toBe("k1");
  });

  it("makes a new key for any other text", () => {
    const first = nextAttempt(null, "Is it fixed?", sequence("k1"));
    const other = nextAttempt(first, "Is it fixed? ", sequence("k2"));
    expect(other).toEqual({ text: "Is it fixed? ", key: "k2" });
  });
});

describe("reduce", () => {
  it("starts idle with nothing asked", () => {
    expect(initialState).toEqual({ phase: "idle", answers: [], attempt: null, failure: null });
  });

  it("moves to sending and clears an earlier failure", () => {
    const failed: QuestionsState = {
      phase: "error",
      answers: [],
      attempt: { text: "q", key: "k1" },
      failure: "failed",
    };
    const next = reduce(failed, { type: "send", attempt: { text: "q", key: "k1" } });
    expect(next).toEqual({
      phase: "sending",
      answers: [],
      attempt: { text: "q", key: "k1" },
      failure: null,
    });
  });

  it("an answer with claims is answered, is appended last and settles the attempt", () => {
    const earlier = answer({ question_id: "22222222-2222-4222-8222-222222222222" });
    const sending = reduce(
      { ...initialState, answers: [earlier] },
      { type: "send", attempt: { text: "q", key: "k1" } },
    );
    const next = reduce(sending, { type: "answered", answer: answer() });
    expect(next.phase).toBe("answered");
    expect(next.answers.map((item) => item.question_id)).toEqual([
      earlier.question_id,
      "11111111-1111-4111-8111-111111111111",
    ]);
    expect(next.attempt).toBeNull();
  });

  it("an answer the server declined is declined", () => {
    for (const status of ["not_found", "unverified"] as const) {
      const next = reduce(initialState, {
        type: "answered",
        answer: answer({ status, offers: [], message: "The documents don't say." }),
      });
      expect(next.phase).toBe("declined");
    }
  });

  it("a failure keeps the attempt so a retry carries the same key", () => {
    const sending = reduce(initialState, { type: "send", attempt: { text: "q", key: "k1" } });
    const next = reduce(sending, { type: "failed", failure: "busy" });
    expect(next).toEqual({
      phase: "error",
      answers: [],
      attempt: { text: "q", key: "k1" },
      failure: "busy",
    });
  });

  it("a pause keeps the attempt and the wait", () => {
    const sending = reduce(initialState, { type: "send", attempt: { text: "q", key: "k1" } });
    const next = reduce(sending, { type: "failed", failure: "rate", retryAfterS: 8 });
    expect(next).toEqual({
      phase: "error",
      answers: [],
      attempt: { text: "q", key: "k1" },
      failure: "rate",
      retryAfterS: 8,
    });
    expect(reduce(next, { type: "send", attempt: { text: "q", key: "k1" } }).retryAfterS).toBe(
      undefined,
    );
  });

  it("an answer that arrives twice is kept once", () => {
    const once = reduce(initialState, { type: "answered", answer: answer() });
    const twice = reduce(once, { type: "answered", answer: answer() });
    expect(twice.answers).toHaveLength(1);
  });

  it("earlier answers load in front of any asked since, without repeats", () => {
    const old = answer({ question_id: "33333333-3333-4333-8333-333333333333", question: "old" });
    const fresh = answer();
    const asked = reduce(initialState, { type: "answered", answer: fresh });
    const next = reduce(asked, { type: "loaded", answers: [old, fresh] });
    expect(next.answers.map((item) => item.question)).toEqual(["old", fresh.question]);
    expect(next.phase).toBe(asked.phase);
  });

  it("loading changes nothing for a question in flight", () => {
    const sending = reduce(initialState, { type: "send", attempt: { text: "q", key: "k1" } });
    const next = reduce(sending, { type: "loaded", answers: [answer()] });
    expect(next.phase).toBe("sending");
    expect(next.attempt).toEqual({ text: "q", key: "k1" });
  });
});

describe("failures", () => {
  it("are chosen by the problem code", () => {
    expect(failureKind("question_busy")).toBe("busy");
    expect(failureKind("question_limit")).toBe("limit");
    expect(failureKind("run_not_answerable")).toBe("failed");
    expect(failureKind("question_invalid")).toBe("failed");
    expect(failureKind("internal_error")).toBe("failed");
    expect(failureKind(undefined)).toBe("failed");
  });

  it("say how long to wait when the server asked for a pause", () => {
    expect(failureText("rate", 12)).toBe("You're going a bit fast. Try again in 12 seconds.");
    expect(failureText("rate")).toBe("You're going a bit fast. Try again in a moment.");
  });

  it("have the fixed words", () => {
    expect(failureText("busy")).toBe("Your last question is still being checked.");
    expect(failureText("limit")).toBe("That's the limit of questions for this search.");
    expect(failureText("failed")).toBe("Couldn't send your question. Try again.");
  });
});

describe("outcomeOf", () => {
  it("takes the answer from a 200", () => {
    expect(outcomeOf(200, answer())).toEqual({ type: "answered", answer: answer() });
  });

  it("fails a 200 whose body is not an answer", () => {
    expect(outcomeOf(200, { offers: "x" })).toEqual({ type: "failed", failure: "failed" });
    expect(outcomeOf(200, { ...answer(), offers: [{ quote_id: 1, claims: [] }] })).toEqual({
      type: "failed",
      failure: "failed",
    });
    const withoutOffers: Record<string, unknown> = { ...answer() };
    delete withoutOffers.offers;
    expect(outcomeOf(200, withoutOffers)).toEqual({ type: "failed", failure: "failed" });
    expect(outcomeOf(200, null)).toEqual({ type: "failed", failure: "failed" });
  });

  it("makes a 429 a pause of the length the server gave, whatever its body says", () => {
    expect(outcomeOf(429, { code: "rate_limited", title: "Ignore this" }, 9)).toEqual({
      type: "failed",
      failure: "rate",
      retryAfterS: 9,
    });
    expect(outcomeOf(429, "not json")).toEqual({
      type: "failed",
      failure: "rate",
      retryAfterS: undefined,
    });
  });

  it("reads the problem code of a refusal and never its words", () => {
    const busy = { code: "question_busy", title: "Ignore this", detail: "And this" };
    expect(outcomeOf(409, busy)).toEqual({ type: "failed", failure: "busy" });
    expect(outcomeOf(409, { code: "question_limit" })).toEqual({
      type: "failed",
      failure: "limit",
    });
    expect(outcomeOf(409, { code: "run_not_answerable" })).toEqual({
      type: "failed",
      failure: "failed",
    });
    expect(outcomeOf(422, { code: "question_invalid" })).toEqual({
      type: "failed",
      failure: "failed",
    });
    expect(outcomeOf(503, "not json")).toEqual({ type: "failed", failure: "failed" });
  });
});
