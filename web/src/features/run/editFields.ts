import type { InputQuestion } from "@/lib/api/types";

/** The details a person can change after a search found nothing. */
export type EditField =
  "amount" | "term" | "credit_band" | "income" | "state" | "purpose" | "employment" | "dti";

export const EDIT_FIELDS: readonly EditField[] = [
  "amount",
  "term",
  "credit_band",
  "income",
  "state",
  "purpose",
  "employment",
  "dti",
];

const TERMS_MONTHS = [12, 24, 36, 48, 60, 72, 84];

const QUESTIONS: Readonly<Record<EditField, InputQuestion>> = {
  amount: {
    field: "amount",
    prompt: "How much do you want to borrow?",
    kind: "money",
    choices: [],
  },
  term: {
    field: "preferred_term",
    prompt: "How long do you want to repay over?",
    kind: "choice",
    choices: TERMS_MONTHS.map((months) => ({ value: String(months), label: `${months} months` })),
  },
  credit_band: {
    field: "credit_band",
    prompt: "How would you describe your credit?",
    kind: "choice",
    choices: [
      { value: "excellent", label: "Excellent" },
      { value: "good", label: "Good" },
      { value: "fair", label: "Fair" },
      { value: "poor", label: "Poor" },
      { value: "unsure", label: "Not sure" },
    ],
  },
  income: {
    field: "annual_income",
    prompt: "What is your yearly income before tax?",
    kind: "money",
    choices: [],
  },
  state: {
    field: "state",
    prompt: "Which state do you live in?",
    kind: "state",
    choices: [],
  },
  purpose: {
    field: "purpose",
    prompt: "What is the loan for?",
    kind: "choice",
    choices: [
      { value: "debt_consolidation", label: "Pay off debt" },
      { value: "home_improvement", label: "Home improvement" },
      { value: "major_purchase", label: "A major purchase" },
      { value: "medical", label: "Medical costs" },
      { value: "other", label: "Something else" },
    ],
  },
  employment: {
    field: "employment",
    prompt: "What is your work situation?",
    kind: "choice",
    choices: [
      { value: "employed", label: "Employed" },
      { value: "self_employed", label: "Self-employed" },
      { value: "retired", label: "Retired" },
      { value: "unemployed", label: "Not working" },
      { value: "student", label: "Student" },
    ],
  },
  dti: {
    field: "monthly_debt",
    prompt: "How much do you pay each month on your existing debts?",
    kind: "money",
    choices: [],
  },
};

const LABELS: Readonly<Record<EditField, string>> = {
  amount: "Change the amount",
  term: "Change the term",
  credit_band: "Change your credit",
  income: "Change your income",
  state: "Change your state",
  purpose: "Change the purpose",
  employment: "Change your work situation",
  dti: "Change your monthly debt",
};

/** The question that changes one detail, in the shape the answers form already takes. */
export function editQuestion(field: EditField): InputQuestion {
  return QUESTIONS[field];
}

export function editButtonLabel(field: EditField): string {
  return LABELS[field];
}
