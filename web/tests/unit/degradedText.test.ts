import { describe, expect, it } from "vitest";
import { DEGRADED_TEXT, GENERIC_DEGRADED_TEXT, degradedLines } from "@/features/run/degradedText";

const PARTNERS = "Some lenders didn't reply, so you're seeing fewer offers.";
const SHORTER = "Explanations are shorter because our checker was unavailable.";
const LIMIT = "Explanations are shorter because we reached today's usage limit.";
const SEARCH =
  "Lender documents could not be searched fully, so explanations may cite fewer terms.";
const GENERIC = "Some features are reduced right now.";

describe("degradedLines", () => {
  it("says nothing when nothing is degraded", () => {
    expect(degradedLines([])).toEqual([]);
  });

  it("names what each reason reduced", () => {
    expect(degradedLines(["partner_unavailable"])).toEqual([PARTNERS]);
    expect(degradedLines(["model_unavailable"])).toEqual([SHORTER]);
    expect(degradedLines(["judge_unavailable"])).toEqual([SHORTER]);
    expect(degradedLines(["daily_cap_reached"])).toEqual([LIMIT]);
    expect(degradedLines(["embedder_unavailable"])).toEqual([SEARCH]);
  });

  it("keeps the table in one place, one line per reason the API sends", () => {
    expect(Object.keys(DEGRADED_TEXT).sort()).toEqual([
      "daily_cap_reached",
      "embedder_unavailable",
      "judge_unavailable",
      "model_unavailable",
      "partner_unavailable",
    ]);
    expect(GENERIC_DEGRADED_TEXT).toBe(GENERIC);
  });

  it("says a line once, however many reasons lead to it", () => {
    expect(degradedLines(["model_unavailable", "judge_unavailable"])).toEqual([SHORTER]);
  });

  it("lists the lines in the order of the reasons", () => {
    expect(degradedLines(["model_unavailable", "partner_unavailable"])).toEqual([
      SHORTER,
      PARTNERS,
    ]);
    expect(degradedLines(["partner_unavailable", "model_unavailable"])).toEqual([
      PARTNERS,
      SHORTER,
    ]);
  });

  it("falls back to the general line for a reason it does not know", () => {
    expect(degradedLines(["something_new"])).toEqual([GENERIC]);
  });

  it("does not add the general line when other lines already say what is reduced", () => {
    expect(degradedLines(["partner_unavailable", "something_new"])).toEqual([PARTNERS]);
  });

  it("ignores names that only look like table entries", () => {
    expect(degradedLines(["constructor", "toString"])).toEqual([GENERIC]);
  });
});
