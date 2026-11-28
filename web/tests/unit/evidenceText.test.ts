import { describe, expect, it } from "vitest";
import { removedClaimsText, splitPassage, wholePercent } from "@/features/offers/evidenceText";

describe("splitPassage", () => {
  it("cuts the supporting words out of the passage", () => {
    expect(splitPassage("Repay early with no fee.", 12, 23)).toEqual({
      before: "Repay early ",
      marked: "with no fee",
      after: ".",
    });
  });

  it("counts offsets in code points, not UTF-16 units", () => {
    const content = "😀 Early repayment is free.";
    // The emoji is one code point and two UTF-16 units: the span starts after "😀 ".
    const start = Array.from("😀 ").length;
    const end = start + "Early repayment".length;
    expect(splitPassage(content, start, end)).toEqual({
      before: "😀 ",
      marked: "Early repayment",
      after: " is free.",
    });
  });

  it("handles an emoji inside the span", () => {
    expect(splitPassage("a😀b😀c", 1, 4)).toEqual({ before: "a", marked: "😀b😀", after: "c" });
  });

  it("marks nothing when the span lies outside the passage", () => {
    expect(splitPassage("short", 3, 99)).toEqual({ before: "short", marked: "", after: "" });
    expect(splitPassage("short", 4, 2)).toEqual({ before: "short", marked: "", after: "" });
    expect(splitPassage("short", -1, 2)).toEqual({ before: "short", marked: "", after: "" });
  });
});

describe("wholePercent", () => {
  it("shows a score out of one as a whole percent, rounded half up", () => {
    expect(wholePercent("0.8125")).toBe("81%");
    expect(wholePercent("0.815")).toBe("82%");
    expect(wholePercent("0.5")).toBe("50%");
    expect(wholePercent("1")).toBe("100%");
    expect(wholePercent("0")).toBe("0%");
    expect(wholePercent("1.000")).toBe("100%");
    expect(wholePercent("0.004")).toBe("0%");
    expect(wholePercent("0.995")).toBe("100%");
  });

  it("gives null for text that is not a plain decimal", () => {
    expect(wholePercent("abc")).toBeNull();
    expect(wholePercent("-0.5")).toBeNull();
    expect(wholePercent("")).toBeNull();
  });
});

describe("removedClaimsText", () => {
  it("says how many statements were removed", () => {
    expect(removedClaimsText(1)).toBe("1 statement removed: we couldn't verify it");
    expect(removedClaimsText(2)).toBe("2 statements removed: we couldn't verify them");
  });
});
