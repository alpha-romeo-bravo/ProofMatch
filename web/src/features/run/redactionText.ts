import type { RedactionType } from "@/lib/api/types";

const WORDS: Readonly<Record<RedactionType, string>> = {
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

/**
 * What was removed from the message, in plain words and never with a value:
 * "a phone number and an email address". A kind this version does not know is
 * left out; `null` when nothing is left to say. `noun` is what was saved: the
 * request by default, or a question.
 */
export function redactionText(
  types: readonly RedactionType[],
  noun: "request" | "question" = "request",
): string | null {
  const words = types.filter((type) => Object.hasOwn(WORDS, type)).map((type) => WORDS[type]);
  if (words.length === 0) return null;
  const list =
    words.length === 1
      ? words[0]
      : `${words.slice(0, -1).join(", ")} and ${words[words.length - 1]}`;
  return `We removed ${list} before saving your ${noun}.`;
}
