const PARTNERS = "Some lenders did not reply, so these results may be incomplete.";
const STANDARD = "Showing standard explanations.";
const GENERIC = "Some checks were skipped, so these results may be incomplete.";

/** Reasons that mean the offers carry the standard explanations. */
const STANDARD_WORDING: readonly string[] = [
  "model_unavailable",
  "daily_cap_reached",
  "judge_unavailable",
];

/**
 * The lines explaining a degraded run, each at most once. A reason with no
 * wording of its own falls back to the general line only when nothing else is said.
 */
export function degradedLines(reasons: readonly string[]): string[] {
  const lines: string[] = [];
  if (reasons.includes("partner_unavailable")) lines.push(PARTNERS);
  if (reasons.some((reason) => STANDARD_WORDING.includes(reason))) lines.push(STANDARD);
  if (lines.length === 0 && reasons.length > 0) lines.push(GENERIC);
  return lines;
}
