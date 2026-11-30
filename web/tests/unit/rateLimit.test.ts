import { describe, expect, it } from "vitest";
import { rateLimitText, retryAfterSeconds } from "@/lib/rateLimit";

describe("retryAfterSeconds", () => {
  it("reads whole seconds from the header", () => {
    expect(retryAfterSeconds(new Headers({ "retry-after": "17" }))).toBe(17);
  });

  it("is undefined when the header is missing", () => {
    expect(retryAfterSeconds(new Headers())).toBeUndefined();
  });

  it("is undefined for anything that is not a plain positive number of seconds", () => {
    for (const value of ["", "0", "-3", "1.5", "soon", "Wed, 21 Oct 2026 07:28:00 GMT", "1e3"]) {
      expect(retryAfterSeconds(new Headers({ "retry-after": value }))).toBeUndefined();
    }
  });

  it("is capped at an hour so an odd value never shows a huge wait", () => {
    expect(retryAfterSeconds(new Headers({ "retry-after": "999999" }))).toBe(3600);
  });
});

describe("rateLimitText", () => {
  it("says how long to wait", () => {
    expect(rateLimitText(30)).toBe("You're going a bit fast. Try again in 30 seconds.");
  });

  it("says one second in the singular", () => {
    expect(rateLimitText(1)).toBe("You're going a bit fast. Try again in 1 second.");
  });

  it("still says something calm when the wait is not known", () => {
    expect(rateLimitText(undefined)).toBe("You're going a bit fast. Try again in a moment.");
  });
});
