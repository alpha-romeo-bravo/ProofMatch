import { describe, expect, it } from "vitest";
import { buildAnswers, fieldsWithProblems, parseDollars } from "@/features/run/answers";
import type { InputQuestion } from "@/lib/api/types";

describe("parseDollars", () => {
  it("reads whole dollars with or without a sign and separators, as cents", () => {
    expect(parseDollars("8000")).toBe(800_000);
    expect(parseDollars("8,000")).toBe(800_000);
    expect(parseDollars("$8,000")).toBe(800_000);
    expect(parseDollars("  $ 1,250,000 ")).toBe(125_000_000);
    expect(parseDollars("0")).toBe(0);
  });

  it("reads cents exactly, without floating point", () => {
    expect(parseDollars("8,000.5")).toBe(800_050);
    expect(parseDollars("8000.05")).toBe(800_005);
    expect(parseDollars("19.99")).toBe(1_999);
    expect(parseDollars("1234567890.99")).toBe(123_456_789_099);
  });

  it("refuses anything that is not an amount of money", () => {
    for (const text of ["", "  ", "abc", "-5", "8k", "8,00", "1,2345", "8.123", "$", "1e3", ".5"]) {
      expect(parseDollars(text), text).toBeNull();
    }
  });

  it("refuses an amount no request could hold", () => {
    expect(parseDollars("99999999999999")).toBeNull();
  });
});

const QUESTIONS: InputQuestion[] = [
  { field: "amount", prompt: "How much?", kind: "money", choices: [] },
  {
    field: "credit_band",
    prompt: "Credit?",
    kind: "choice",
    choices: [{ value: "fair", label: "Fair" }],
  },
  { field: "state", prompt: "State?", kind: "state", choices: [] },
];

describe("buildAnswers", () => {
  it("sends money as cents, choices as their value and a state in capitals", () => {
    const result = buildAnswers(QUESTIONS, {
      amount: "$8,000",
      credit_band: "fair",
      state: " tx ",
    });
    expect(result).toEqual({
      ok: true,
      answers: { amount: 800_000, credit_band: "fair", state: "TX" },
    });
  });

  it("reports every question left blank or unreadable, by field", () => {
    const result = buildAnswers(QUESTIONS, { amount: "lots", state: "Texas" });
    expect(result).toEqual({
      ok: false,
      problems: { amount: "money", credit_band: "missing", state: "state" },
    });
  });

  it("refuses an amount of zero", () => {
    const result = buildAnswers([QUESTIONS[0]], { amount: "0" });
    expect(result).toEqual({ ok: false, problems: { amount: "money" } });
  });

  it("accepts no income at all, which is a real answer", () => {
    const income: InputQuestion = {
      field: "annual_income",
      prompt: "Income?",
      kind: "money",
      choices: [],
    };
    expect(buildAnswers([income], { annual_income: "0" })).toEqual({
      ok: true,
      answers: { annual_income: 0 },
    });
  });

  it("takes a state from a choice list as it is", () => {
    const withChoices: InputQuestion = {
      field: "state",
      prompt: "State?",
      kind: "state",
      choices: [{ value: "TX", label: "Texas" }],
    };
    expect(buildAnswers([withChoices], { state: "TX" })).toEqual({
      ok: true,
      answers: { state: "TX" },
    });
  });
});

describe("fieldsWithProblems", () => {
  it("names the answer fields the API refused", () => {
    expect(
      fieldsWithProblems([
        { loc: ["body", "answers", "amount"], type: "less_than_equal" },
        { loc: ["body", "answers", "state"], type: "value_error" },
        { loc: ["body"], type: "value_error" },
      ]),
    ).toEqual(["amount", "state"]);
  });

  it("is empty without errors", () => {
    expect(fieldsWithProblems(undefined)).toEqual([]);
    expect(fieldsWithProblems(null)).toEqual([]);
  });
});

describe("buildAnswers for the repayment term", () => {
  const term: InputQuestion = {
    field: "preferred_term",
    prompt: "How long do you want to repay over?",
    kind: "choice",
    choices: [
      { value: "24", label: "24 months" },
      { value: "36", label: "36 months" },
    ],
  };

  it("sends the term as a whole number of months, as the API requires", () => {
    expect(buildAnswers([term], { preferred_term: "36" })).toEqual({
      ok: true,
      answers: { preferred_term: 36 },
    });
  });

  it("refuses a term that is not a whole number of months", () => {
    expect(buildAnswers([term], { preferred_term: "soon" })).toEqual({
      ok: false,
      problems: { preferred_term: "missing" },
    });
  });
});
