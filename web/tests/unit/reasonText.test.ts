import { describe, expect, it } from "vitest";
import { noMatchReasons, reasonTexts } from "@/features/run/reasonText";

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

describe("noMatchReasons", () => {
  it("pairs each reason with the one detail that can change it", () => {
    expect(noMatchReasons(["state", "amount", "credit_band"])).toEqual([
      { text: "Not offered in your state", edit: "state" },
      { text: "The amount is outside what lenders offer", edit: "amount" },
      { text: "Your credit band is below what lenders accept", edit: "credit_band" },
    ]);
  });

  it("maps every known code to an edit", () => {
    const codes = [
      "amount",
      "term",
      "credit_band",
      "income",
      "state",
      "purpose",
      "employment",
      "dti",
    ];
    expect(noMatchReasons(codes).map((reason) => reason.edit)).toEqual(codes);
  });

  it("shows an unknown code once as other rules, with nothing to edit", () => {
    expect(noMatchReasons(["mystery", "other_thing"])).toEqual([
      { text: "Other lender rules", edit: null },
    ]);
  });

  it("agrees with reasonTexts on the words", () => {
    const codes = ["dti", "mystery", "state", "state"];
    expect(noMatchReasons(codes).map((reason) => reason.text)).toEqual(reasonTexts(codes));
  });

  it("is empty for no codes", () => {
    expect(noMatchReasons([])).toEqual([]);
  });
});
