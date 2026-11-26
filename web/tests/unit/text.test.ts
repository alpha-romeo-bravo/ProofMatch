import { describe, expect, it } from "vitest";
import { codePointLength } from "@/lib/text";

describe("codePointLength", () => {
  it("counts an emoji as one character, as the server does", () => {
    expect("😀".repeat(2000).length).toBe(4000);
    expect(codePointLength("😀".repeat(2000))).toBe(2000);
  });

  it("counts plain text and the empty string", () => {
    expect(codePointLength("")).toBe(0);
    expect(codePointLength("I need $8,000")).toBe(13);
  });
});
