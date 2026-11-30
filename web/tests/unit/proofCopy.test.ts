import { describe, expect, it } from "vitest";
import { proofCopy } from "@/features/proof/proofCopy";

const KINDS = ["passage", "field", "ranking", "simulation"] as const;

describe("proofCopy", () => {
  it("words how a passage was checked and what that cannot tell you", () => {
    expect(proofCopy("passage")).toEqual({
      checked:
        "This sentence was matched word for word in the lender's document, and a second check confirmed the document supports the statement.",
      limits:
        "It shows what the document says, not whether you will be approved or what the lender decides.",
    });
  });

  it("words a field as a figure taken from the quote", () => {
    expect(proofCopy("field")).toEqual({
      checked: "This figure comes from the lender's quote, not from a written explanation.",
      limits: "Quotes can change when the lender reviews your application.",
    });
  });

  it("words a ranking as fixed rules that never use sponsorship or names", () => {
    expect(proofCopy("ranking")).toEqual({
      checked:
        "The order comes from fixed rules over cost, fit with your budget, term and lender criteria. Sponsorship and names are not used.",
      limits: "A higher place means a better fit with what you told us, not a promise of approval.",
    });
  });

  it("words a simulation as figures calculated from the offer", () => {
    expect(proofCopy("simulation")).toEqual({
      checked: "These figures were calculated from the offer's rate and your numbers.",
      limits: "Real payments depend on the final terms and when payments are made.",
    });
  });

  it("is plain sentences: no exclamation marks, each ends with a full stop", () => {
    for (const kind of KINDS) {
      const { checked, limits } = proofCopy(kind);
      for (const text of [checked, limits]) {
        expect(text).not.toContain("!");
        expect(text.endsWith(".")).toBe(true);
        expect(text.trim()).toBe(text);
      }
    }
  });
});
