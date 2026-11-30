import type { Evidence } from "@/lib/api/types";

export type ProofCopy = {
  /** How the claim was checked, in words that match the kind of evidence. */
  checked: string;
  /** What that check cannot tell the person. */
  limits: string;
};

const COPY: Readonly<Record<Evidence["kind"], ProofCopy>> = {
  passage: {
    checked:
      "This sentence was matched word for word in the lender's document, and a second check confirmed the document supports the statement.",
    limits:
      "It shows what the document says, not whether you will be approved or what the lender decides.",
  },
  field: {
    checked: "This figure comes from the lender's quote, not from a written explanation.",
    limits: "Quotes can change when the lender reviews your application.",
  },
  ranking: {
    checked:
      "The order comes from fixed rules over cost, fit with your budget, term and lender criteria. Sponsorship and names are not used.",
    limits: "A higher place means a better fit with what you told us, not a promise of approval.",
  },
  simulation: {
    checked: "These figures were calculated from the offer's rate and your numbers.",
    limits: "Real payments depend on the final terms and when payments are made.",
  },
};

/** The fixed words under a proof sheet for one kind of evidence. */
export function proofCopy(kind: Evidence["kind"]): ProofCopy {
  return COPY[kind];
}
