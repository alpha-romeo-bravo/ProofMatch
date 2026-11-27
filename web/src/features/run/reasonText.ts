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
