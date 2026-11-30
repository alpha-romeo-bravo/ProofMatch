"use client";

import { useRouter } from "next/navigation";
import { useId, useRef, useState, type FormEvent } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import type { CreateRunResponse, InputQuestion, ProblemDetails } from "@/lib/api/types";
import { rateLimitText, retryAfterSeconds } from "@/lib/rateLimit";
import { buildAnswers, fieldsWithProblems, type AnswerProblem } from "./answers";

const REQUEST_TIMEOUT_MS = 15_000;

type FieldProblem = AnswerProblem | "refused";
type Failure = "moved" | "rate" | "failed";

function isFreeState(question: InputQuestion): boolean {
  return question.kind === "state" && question.choices.length === 0;
}

function problemText(question: InputQuestion, problem: FieldProblem): string {
  switch (problem) {
    case "missing":
      if (question.kind === "money") return "Enter an amount in dollars.";
      if (isFreeState(question)) return "Enter a two-letter state code, like TX.";
      return "Choose one.";
    case "money":
      return "Enter a whole-dollar amount, like 8,000.";
    case "state":
      return "Use the two-letter state code, like TX.";
    case "refused":
      return "Check this answer.";
  }
}

async function readProblem(response: Response): Promise<ProblemDetails | null> {
  try {
    const body: ProblemDetails = await response.json();
    return typeof body.code === "string" ? body : null;
  } catch {
    return null;
  }
}

function ChoiceChips({
  question,
  value,
  onChange,
  describedBy,
}: {
  question: InputQuestion;
  value: string;
  onChange: (value: string) => void;
  describedBy: string | undefined;
}) {
  return (
    <div className="flex flex-wrap gap-2">
      {question.choices.map((choice) => {
        const choiceId = `${question.field}-${choice.value}`;
        return (
          <div key={choice.value} className="relative">
            <input
              type="radio"
              id={choiceId}
              name={question.field}
              value={choice.value}
              checked={value === choice.value}
              onChange={() => onChange(choice.value)}
              aria-describedby={describedBy}
              className="peer absolute inset-0 size-full cursor-pointer opacity-0"
            />
            <label
              htmlFor={choiceId}
              className="inline-flex min-h-11 items-center rounded-control border border-control bg-surface px-4 text-base text-ink transition-colors duration-(--duration-fast) peer-checked:border-proof peer-checked:bg-proof-tint peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-proof"
            >
              {choice.label}
            </label>
          </div>
        );
      })}
    </div>
  );
}

/**
 * The questions a run waits on, as one form. What the person typed stays when
 * a send fails, and a retry of the same answers carries the same key, so the
 * server never counts them twice.
 */
export function Questions({
  runId,
  questions,
  heading = "A few details first",
  submitLabel = "Continue",
}: {
  runId: string;
  questions: readonly InputQuestion[];
  heading?: string;
  submitLabel?: string;
}) {
  const router = useRouter();
  const id = useId();
  const formRef = useRef<HTMLFormElement>(null);
  const [typed, setTyped] = useState<Record<string, string>>({});
  const [problems, setProblems] = useState<Record<string, FieldProblem>>({});
  const [failure, setFailure] = useState<Failure | null>(null);
  const [waitS, setWaitS] = useState<number | undefined>(undefined);
  // The questions these answers were sent for: the form stays disabled until new ones arrive.
  const [sentFor, setSentFor] = useState<readonly InputQuestion[] | null>(null);
  const [sending, setSending] = useState(false);
  // Set at once, not through state: a second submit can arrive before React re-renders.
  const inFlight = useRef(false);
  const attempt = useRef<{ body: string; key: string } | null>(null);

  const pending = sending || sentFor === questions;

  function focusField(field: string) {
    formRef.current?.querySelector<HTMLElement>(`[name="${field}"]`)?.focus();
  }

  function setValue(field: string, value: string) {
    setTyped((current) => ({ ...current, [field]: value }));
    setProblems((current) => {
      if (!(field in current)) return current;
      const rest = { ...current };
      delete rest[field];
      return rest;
    });
    setFailure(null);
  }

  async function submit() {
    if (inFlight.current || pending) return;

    const built = buildAnswers(questions, typed);
    if (!built.ok) {
      setProblems(built.problems);
      setFailure(null);
      const first = questions.find((question) => question.field in built.problems);
      if (first) focusField(first.field);
      return;
    }

    inFlight.current = true;
    setSending(true);
    setProblems({});
    setFailure(null);

    const body = JSON.stringify({ answers: built.answers });
    if (attempt.current?.body !== body) attempt.current = { body, key: crypto.randomUUID() };

    try {
      const response = await fetch(`/api/runs/${encodeURIComponent(runId)}/answers`, {
        method: "POST",
        headers: { "content-type": "application/json", "idempotency-key": attempt.current.key },
        body,
        credentials: "same-origin",
        signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
      });
      if (response.ok) {
        const sent: CreateRunResponse = await response.json();
        setSentFor(questions);
        if (sent.run_id !== runId) router.push(`/runs/${encodeURIComponent(sent.run_id)}`);
        return;
      }
      // The server answered, so a retry of this body is a new attempt, except after a 5xx.
      if (response.status < 500) attempt.current = null;
      if (response.status === 409) {
        setFailure("moved");
      } else if (response.status === 429) {
        setWaitS(retryAfterSeconds(response.headers));
        setFailure("rate");
      } else if (response.status === 422) {
        const refused = fieldsWithProblems((await readProblem(response))?.errors).filter((field) =>
          questions.some((question) => question.field === field),
        );
        if (refused.length > 0) {
          setProblems(Object.fromEntries(refused.map((field) => [field, "refused" as const])));
          focusField(refused[0]);
        } else {
          setFailure("failed");
        }
      } else {
        setFailure("failed");
      }
    } catch {
      // No answer: the answers may have arrived, so a retry keeps the same key.
      setFailure("failed");
    } finally {
      inFlight.current = false;
      setSending(false);
    }
  }

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void submit();
  }

  return (
    <form
      ref={formRef}
      onSubmit={onSubmit}
      noValidate
      aria-labelledby={`${id}-heading`}
      className="flex flex-col gap-5 rounded-card border border-line bg-surface p-5"
    >
      <h2 id={`${id}-heading`} className="text-xl font-medium text-ink">
        {heading}
      </h2>

      {questions.map((question) => {
        const fieldId = `${id}-${question.field}`;
        const errorId = `${fieldId}-error`;
        const problem = problems[question.field];
        const describedBy = problem ? errorId : undefined;
        const asChoice =
          question.kind === "choice" || (question.kind === "state" && !isFreeState(question));
        const error = problem ? (
          <p id={errorId} className="text-sm text-danger">
            {problemText(question, problem)}
          </p>
        ) : null;

        if (asChoice) {
          return (
            <fieldset key={question.field} className="flex min-w-0 flex-col gap-2">
              <legend className="mb-2 text-base font-medium text-ink">{question.prompt}</legend>
              <ChoiceChips
                question={question}
                value={typed[question.field] ?? ""}
                onChange={(value) => setValue(question.field, value)}
                describedBy={describedBy}
              />
              {error}
            </fieldset>
          );
        }

        const money = question.kind === "money";
        return (
          <div key={question.field} className="flex flex-col gap-2">
            <label htmlFor={fieldId} className="text-base font-medium text-ink">
              {question.prompt}
            </label>
            <Input
              id={fieldId}
              name={question.field}
              type="text"
              inputMode={money ? "decimal" : "text"}
              autoComplete={money ? "off" : "address-level1"}
              autoCapitalize={money ? "off" : "characters"}
              maxLength={money ? 20 : 2}
              placeholder={money ? "8,000" : "TX"}
              value={typed[question.field] ?? ""}
              onChange={(event) => setValue(question.field, event.target.value)}
              aria-invalid={problem ? true : undefined}
              aria-describedby={
                [money ? `${fieldId}-hint` : null, describedBy].filter(Boolean).join(" ") ||
                undefined
              }
              className={money ? "max-w-60" : "max-w-24 uppercase"}
              disabled={pending}
            />
            {money ? (
              <p id={`${fieldId}-hint`} className="text-sm text-muted">
                In dollars, for example 8,000.
              </p>
            ) : null}
            {error}
          </div>
        );
      })}

      {failure === "moved" ? (
        <div role="alert" className="flex flex-col gap-3 rounded-control bg-caution-tint px-4 py-3">
          <p className="text-sm text-caution">This run has moved on.</p>
          <div>
            <Button type="button" variant="outline" onClick={() => window.location.reload()}>
              Reload
            </Button>
          </div>
        </div>
      ) : null}
      {failure === "rate" ? (
        <p role="alert" className="rounded-control bg-danger-tint px-4 py-3 text-sm text-danger">
          {rateLimitText(waitS)}
        </p>
      ) : null}
      {failure === "failed" ? (
        <p role="alert" className="rounded-control bg-danger-tint px-4 py-3 text-sm text-danger">
          Couldn&apos;t send your answers. Try again.
        </p>
      ) : null}

      <div>
        <Button type="submit" disabled={pending}>
          {submitLabel}
        </Button>
      </div>
    </form>
  );
}
