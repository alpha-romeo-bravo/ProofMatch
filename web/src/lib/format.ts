const wholeDollars = new Intl.NumberFormat("en-US");

/** Dollars from integer cents, using integer arithmetic only: `33214` becomes `"$332.14"`. */
export function formatCents(cents: number): string {
  if (!Number.isSafeInteger(cents)) {
    throw new RangeError(`Expected whole cents, got ${cents}`);
  }
  const negative = cents < 0;
  const absolute = Math.abs(cents);
  const dollars = wholeDollars.format(Math.floor(absolute / 100));
  const remainder = (absolute % 100).toString().padStart(2, "0");
  return `${negative ? "-" : ""}$${dollars}.${remainder}`;
}

const PLAIN_DECIMAL = /^(\d+)(?:\.(\d+))?$/;

/**
 * A percentage with two decimals from the API's decimal string, rounded half
 * up. The string is never parsed as a float, so `"15.605"` gives `"15.61%"`.
 */
export function formatApr(apr: string): string {
  const match = PLAIN_DECIMAL.exec(apr);
  if (match === null) throw new RangeError(`Expected a plain decimal, got "${apr}"`);
  const [, whole, fraction = ""] = match;
  const padded = fraction.padEnd(3, "0");
  const hundredths = BigInt(whole + padded.slice(0, 2));
  const roundUp = padded.charCodeAt(2) >= "5".charCodeAt(0);
  const total = roundUp ? hundredths + BigInt(1) : hundredths;
  const text = total.toString().padStart(3, "0");
  return `${text.slice(0, -2)}.${text.slice(-2)}%`;
}
