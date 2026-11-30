// What a refused request (429) tells the person: how long to wait, in calm words.

/** The longest wait shown, so a strange value never shows a huge number. */
const MAX_WAIT_S = 3_600;

/**
 * Whole seconds from a `Retry-After` header, or `undefined` when it is missing
 * or is anything but a plain positive number (a date, a fraction, zero).
 */
export function retryAfterSeconds(headers: Headers): number | undefined {
  const value = headers.get("retry-after");
  if (value === null || !/^\d+$/.test(value)) return undefined;
  const seconds = Number(value);
  return seconds >= 1 ? Math.min(seconds, MAX_WAIT_S) : undefined;
}

export function rateLimitText(seconds: number | undefined): string {
  const wait =
    seconds === undefined ? "a moment" : `${seconds} ${seconds === 1 ? "second" : "seconds"}`;
  return `You're going a bit fast. Try again in ${wait}.`;
}
