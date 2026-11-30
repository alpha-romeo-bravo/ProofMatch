import { describe, expect, it } from "vitest";
import {
  EDIT_FIELDS,
  editButtonLabel,
  editQuestion,
  type EditField,
} from "@/features/run/editFields";
import { buildAnswers } from "@/features/run/answers";

describe("editQuestion", () => {
  it("asks for the amount in dollars, as the first question does", () => {
    expect(editQuestion("amount")).toEqual({
      field: "amount",
      prompt: "How much do you want to borrow?",
      kind: "money",
      choices: [],
    });
  });

  it("names the answer fields the API takes", () => {
    const fields = EDIT_FIELDS.map((field) => editQuestion(field).field);
    expect(fields).toEqual([
      "amount",
      "preferred_term",
      "credit_band",
      "annual_income",
      "state",
      "purpose",
      "employment",
      "monthly_debt",
    ]);
  });

  it("offers every credit band, purpose and work situation the API accepts", () => {
    expect(editQuestion("credit_band").choices.map((choice) => choice.value)).toEqual([
      "excellent",
      "good",
      "fair",
      "poor",
      "unsure",
    ]);
    expect(editQuestion("purpose").choices.map((choice) => choice.value)).toEqual([
      "debt_consolidation",
      "home_improvement",
      "major_purchase",
      "medical",
      "other",
    ]);
    expect(editQuestion("employment").choices.map((choice) => choice.value)).toEqual([
      "employed",
      "self_employed",
      "retired",
      "unemployed",
      "student",
    ]);
  });

  it("asks for a state as free text, and for money where money is meant", () => {
    expect(editQuestion("state")).toMatchObject({ kind: "state", choices: [] });
    expect(editQuestion("income")).toMatchObject({ kind: "money" });
    expect(editQuestion("dti")).toMatchObject({ kind: "money" });
  });

  it("offers the terms in months and turns the pick into a number", () => {
    const question = editQuestion("term");
    expect(question.kind).toBe("choice");
    expect(question.choices[0]).toEqual({ value: "12", label: "12 months" });
    expect(question.choices.at(-1)).toEqual({ value: "84", label: "84 months" });
    expect(buildAnswers([question], { preferred_term: "48" })).toEqual({
      ok: true,
      answers: { preferred_term: 48 },
    });
  });

  it("builds answers the form accepts for each field", () => {
    const typed: Record<EditField, string> = {
      amount: "8,000",
      term: "36",
      credit_band: "good",
      income: "60,000",
      state: "tx",
      purpose: "medical",
      employment: "retired",
      dti: "250",
    };
    for (const field of EDIT_FIELDS) {
      const question = editQuestion(field);
      expect(buildAnswers([question], { [question.field]: typed[field] }).ok, field).toBe(true);
    }
  });
});

describe("editButtonLabel", () => {
  it("says what the button changes", () => {
    expect(editButtonLabel("amount")).toBe("Change the amount");
    expect(editButtonLabel("term")).toBe("Change the term");
    expect(editButtonLabel("credit_band")).toBe("Change your credit");
    expect(editButtonLabel("income")).toBe("Change your income");
    expect(editButtonLabel("state")).toBe("Change your state");
    expect(editButtonLabel("purpose")).toBe("Change the purpose");
    expect(editButtonLabel("employment")).toBe("Change your work situation");
    expect(editButtonLabel("dti")).toBe("Change your monthly debt");
  });
});
