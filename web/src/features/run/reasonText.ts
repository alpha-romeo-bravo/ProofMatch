import type { EditField } from "./editFields";

const KNOWN: Readonly<Record<string, string>> = {
  amount: "The amount is outside what lenders offer",
  term: "The repayment term is not offered",
  credit_band: "Your credit band is below what lenders accept",
  income: "Your income is below lenders' minimums",
  state: "Not offered in your state",
  purpose: "Not offered for this purpose",
  employment: "Not offered for your employment type",
  dti: "Your existing debt is too high a share of your income",
};

const OTHER = "Other lender rules";

/** The detail a person can change to get past each rule. */
const EDITS: Readonly<Record<string, EditField>> = {
  amount: "amount",
  term: "term",
  credit_band: "credit_band",
  income: "income",
  state: "state",
  purpose: "purpose",
  employment: "employment",
  dti: "dti",
};

export type NoMatchReason = { text: string; edit: EditField | null };

/**
 * Plain-language reasons for the rule codes the API sends, in the order given.
 * A code this version does not know reads as "Other lender rules", shown once.
 */
export function reasonTexts(codes: readonly string[]): string[] {
  const texts: string[] = [];
  for (const code of codes) {
    const text = Object.hasOwn(KNOWN, code) ? KNOWN[code] : OTHER;
    if (!texts.includes(text)) texts.push(text);
  }
  return texts;
}

/**
 * The reasons as `reasonTexts` words them, each with the detail that can change it.
 * Rules this version does not know have nothing to edit.
 */
export function noMatchReasons(codes: readonly string[]): NoMatchReason[] {
  const reasons: NoMatchReason[] = [];
  for (const code of codes) {
    const known = Object.hasOwn(KNOWN, code);
    const text = known ? KNOWN[code] : OTHER;
    if (reasons.some((reason) => reason.text === text)) continue;
    reasons.push({ text, edit: known && Object.hasOwn(EDITS, code) ? EDITS[code] : null });
  }
  return reasons;
}
