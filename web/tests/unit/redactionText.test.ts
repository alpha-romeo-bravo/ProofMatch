import { describe, expect, it } from "vitest";
import { redactionText } from "@/features/run/redactionText";
import type { RedactionType } from "@/lib/api/types";

describe("redactionText", () => {
  it("names one kind of detail", () => {
    expect(redactionText(["phone"])).toBe("We removed a phone number before saving your request.");
  });

  it("joins two with and", () => {
    expect(redactionText(["phone", "email"])).toBe(
      "We removed a phone number and an email address before saving your request.",
    );
  });

  it("joins three with a comma and and, no serial comma", () => {
    expect(redactionText(["ssn", "card", "dob"])).toBe(
      "We removed a Social Security number, a card number and a date of birth before saving your request.",
    );
  });

  it("words every kind the API can report", () => {
    const all: Record<RedactionType, string> = {
      ssn: "a Social Security number",
      card: "a card number",
      bank_account: "a bank account number",
      routing: "a routing number",
      email: "an email address",
      phone: "a phone number",
      dob: "a date of birth",
      address: "a street address",
      name: "a name",
    };
    for (const [type, words] of Object.entries(all)) {
      expect(redactionText([type as RedactionType])).toBe(
        `We removed ${words} before saving your request.`,
      );
    }
  });

  it("skips a kind it does not know, and says nothing when none is left", () => {
    expect(redactionText(["phone", "hologram" as RedactionType])).toBe(
      "We removed a phone number before saving your request.",
    );
    expect(redactionText(["hologram" as RedactionType])).toBeNull();
    expect(redactionText([])).toBeNull();
  });

  it("says question when the noun is question, and request by default", () => {
    expect(redactionText(["email"], "question")).toBe(
      "We removed an email address before saving your question.",
    );
    expect(redactionText(["email"], "request")).toBe(redactionText(["email"]));
    expect(redactionText([], "question")).toBeNull();
  });
});
