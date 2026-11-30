import type { InputQuestion, ProblemDetails } from "@/lib/api/types";

/** Dollars written as a person writes them: `8000`, `8,000`, `$8,000`, `8,000.50`. */
const DOLLARS = /^\$?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{1,2}))?$/;
/** The API takes at most this many cents (a trillion dollars is a hundred billion of them). */
const MAX_CENTS = 10 ** 12;

/**
 * Integer cents from what was typed, or `null` when it is not an amount of
 * money. Arithmetic is on digits, never on a float.
 */
export function parseDollars(text: string): number | null {
  const match = DOLLARS.exec(text.trim());
  if (match === null) return null;
  const [, dollars, fraction = ""] = match;
  const digits = dollars.replaceAll(",", "");
  if (digits.length > 13) return null;
  const cents = Number(digits) * 100 + Number(fraction.padEnd(2, "0"));
  return cents <= MAX_CENTS ? cents : null;
}

export type AnswerValue = number | string;
export type AnswerProblem = "missing" | "money" | "state";
export type BuiltAnswers =
  | { ok: true; answers: Record<string, AnswerValue> }
  | { ok: false; problems: Record<string, AnswerProblem> };

const STATE_CODE = /^[A-Za-z]{2}$/;
const WHOLE_NUMBER = /^\d{1,3}$/;
/** Answers the API takes as a number of months, though they are picked from choices. */
const MONTHS_FIELDS: readonly string[] = ["preferred_term"];

/**
 * The answers body from what was typed or picked, one entry per question: money
 * as cents, a state as two capitals, a choice as its value. Every question that
 * is blank or unreadable is reported, so the form can show all of them at once.
 */
export function buildAnswers(
  questions: readonly InputQuestion[],
  typed: Readonly<Record<string, string>>,
): BuiltAnswers {
  const answers: Record<string, AnswerValue> = {};
  const problems: Record<string, AnswerProblem> = {};
  for (const question of questions) {
    const text = (typed[question.field] ?? "").trim();
    if (text === "") {
      problems[question.field] = "missing";
    } else if (question.kind === "money") {
      const cents = parseDollars(text);
      if (cents === null || (cents === 0 && question.field === "amount"))
        problems[question.field] = "money";
      else answers[question.field] = cents;
    } else if (question.kind === "state" && question.choices.length === 0) {
      if (STATE_CODE.test(text)) answers[question.field] = text.toUpperCase();
      else problems[question.field] = "state";
    } else if (MONTHS_FIELDS.includes(question.field)) {
      if (WHOLE_NUMBER.test(text)) answers[question.field] = Number(text);
      else problems[question.field] = "missing";
    } else {
      answers[question.field] = text;
    }
  }
  return Object.keys(problems).length === 0 ? { ok: true, answers } : { ok: false, problems };
}

/** The answer fields a refused request names, in the order the API lists them. */
export function fieldsWithProblems(errors: ProblemDetails["errors"]): string[] {
  const fields: string[] = [];
  for (const { loc } of errors ?? []) {
    const index = loc.indexOf("answers");
    const field = index >= 0 ? loc[index + 1] : undefined;
    if (typeof field === "string" && !fields.includes(field)) fields.push(field);
  }
  return fields;
}
