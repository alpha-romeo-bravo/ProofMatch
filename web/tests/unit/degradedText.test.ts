import { describe, expect, it } from "vitest";
import { degradedLines } from "@/features/run/degradedText";

const PARTNERS = "Some lenders did not reply, so these results may be incomplete.";
const STANDARD = "Showing standard explanations.";
const GENERIC = "Some checks were skipped, so these results may be incomplete.";

describe("degradedLines", () => {
  it("says nothing when nothing is degraded", () => {
    expect(degradedLines([])).toEqual([]);
  });

  it("explains a missing lender", () => {
    expect(degradedLines(["partner_unavailable"])).toEqual([PARTNERS]);
  });

  it("explains standard wording once, whichever way the model was missing", () => {
    for (const reason of ["model_unavailable", "daily_cap_reached", "judge_unavailable"]) {
      expect(degradedLines([reason]), reason).toEqual([STANDARD]);
    }
    expect(degradedLines(["model_unavailable", "judge_unavailable", "daily_cap_reached"])).toEqual([
      STANDARD,
    ]);
  });

  it("shows both lines when both apply", () => {
    expect(degradedLines(["partner_unavailable", "model_unavailable"])).toEqual([
      PARTNERS,
      STANDARD,
    ]);
  });

  it("falls back to the general line for any other reason", () => {
    expect(degradedLines(["embedder_unavailable"])).toEqual([GENERIC]);
    expect(degradedLines(["something_new"])).toEqual([GENERIC]);
  });
});
