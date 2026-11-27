import { describe, expect, it } from "vitest";
import { reasonTexts } from "@/features/run/reasonText";

describe("reasonTexts", () => {
  it.each([
    ["amount", "The amount is outside what lenders offer"],
    ["term", "The repayment term is not offered"],
    ["credit_band", "Your credit band is below what lenders accept"],
    ["income", "Your income is below lenders' minimums"],
    ["state", "Not offered in your state"],
    ["purpose", "Not offered for this purpose"],
    ["employment", "Not offered for your employment type"],
    ["dti", "Your existing debt is too high a share of your income"],
  ])("explains %s in plain language", (code, text) => {
    expect(reasonTexts([code])).toEqual([text]);
  });

  it("keeps the order of the codes", () => {
    expect(reasonTexts(["state", "amount"])).toEqual([
      "Not offered in your state",
      "The amount is outside what lenders offer",
    ]);
  });

  it("shows unknown codes once, as other rules", () => {
    expect(reasonTexts(["mystery", "state", "other_thing"])).toEqual([
      "Other lender rules",
      "Not offered in your state",
    ]);
  });

  it("never repeats a known code", () => {
    expect(reasonTexts(["state", "state"])).toEqual(["Not offered in your state"]);
  });

  it("is empty for no codes", () => {
    expect(reasonTexts([])).toEqual([]);
  });
});
