const PLAIN_DECIMAL = /^(\d+)(?:\.(\d+))?$/;

export type PassageParts = { before: string; marked: string; after: string };

/**
 * A passage cut around its supporting span. The API counts offsets in Unicode
 * code points, so the text is split by code point, never by UTF-16 unit. A
 * span that does not lie inside the passage marks nothing.
 */
export function splitPassage(content: string, start: number, end: number): PassageParts {
  const points = Array.from(content);
  if (
    !Number.isInteger(start) ||
    !Number.isInteger(end) ||
    start < 0 ||
    start >= end ||
    end > points.length
  ) {
    return { before: content, marked: "", after: "" };
  }
  return {
    before: points.slice(0, start).join(""),
    marked: points.slice(start, end).join(""),
    after: points.slice(end).join(""),
  };
}

/**
 * A score out of one as a whole percent, rounded half up, read from the API's
 * decimal string without ever parsing it as a float: `"0.8125"` gives `"81%"`.
 * `null` when the text is not a plain decimal.
 */
export function wholePercent(value: string): string | null {
  const match = PLAIN_DECIMAL.exec(value);
  if (match === null) return null;
  const [, whole, fraction = ""] = match;
  const thousandths = BigInt(whole + fraction.padEnd(3, "0").slice(0, 3));
  const percent = (thousandths + BigInt(5)) / BigInt(10);
  return `${percent}%`;
}

/** The line under an offer that had statements withheld. */
export function removedClaimsText(count: number): string {
  return count === 1
    ? "1 statement removed: we couldn't verify it"
    : `${count} statements removed: we couldn't verify them`;
}
