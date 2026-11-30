/** What each degraded reason the API sends reduced, in words a person can act on. */
export const DEGRADED_TEXT: Readonly<Record<string, string>> = {
  partner_unavailable: "Some lenders didn't reply, so you're seeing fewer offers.",
  model_unavailable: "Explanations are shorter because our checker was unavailable.",
  judge_unavailable: "Explanations are shorter because our checker was unavailable.",
  daily_cap_reached: "Explanations are shorter because we reached today's usage limit.",
  embedder_unavailable:
    "Lender documents could not be searched fully, so explanations may cite fewer terms.",
};

export const GENERIC_DEGRADED_TEXT = "Some features are reduced right now.";

/**
 * The lines explaining a degraded run, each at most once, in the order of the
 * reasons. A reason with no wording of its own falls back to the general line
 * only when nothing else is said.
 */
export function degradedLines(reasons: readonly string[]): string[] {
  const lines: string[] = [];
  for (const reason of reasons) {
    if (!Object.hasOwn(DEGRADED_TEXT, reason)) continue;
    const line = DEGRADED_TEXT[reason];
    if (!lines.includes(line)) lines.push(line);
  }
  if (lines.length === 0 && reasons.length > 0) lines.push(GENERIC_DEGRADED_TEXT);
  return lines;
}
