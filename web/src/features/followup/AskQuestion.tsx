"use client";

import { useId, useRef, useState, type FormEvent } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { FollowUpAnswer } from "./FollowUpAnswer";
import type { OfferName } from "./groupClaims";
import { failureText, useQuestions } from "./useQuestions";

const MAX_CHARACTERS = 500;

/**
 * Questions about the offers of a finished run, with the answers so far.
 * `offers` names each offer of the run, so an answer can say which offer a claim is about.
 * What was typed stays when a send fails, and a retry of it is the same
 * question to the server, never a second one.
 */
export function AskQuestion({ runId, offers }: { runId: string; offers: readonly OfferName[] }) {
  const id = useId();
  const headingId = `${id}-heading`;
  const inputId = `${id}-question`;
  const errorId = `${id}-error`;
  const inputRef = useRef<HTMLInputElement>(null);
  const [text, setText] = useState("");
  const { state, ask } = useQuestions(runId);

  const sending = state.phase === "sending";
  const failure = state.phase === "error" ? state.failure : null;
  const latest = state.answers[state.answers.length - 1];
  const announcement =
    state.phase === "answered"
      ? "Answer ready"
      : state.phase === "declined" && latest
        ? "No verified answer"
        : "";

  async function submit() {
    if (sending || text.trim() === "") return;
    const answered = await ask(text);
    if (answered) setText("");
    inputRef.current?.focus();
  }

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void submit();
  }

  return (
    <section aria-labelledby={headingId} className="flex flex-col gap-4">
      <h2 id={headingId} className="text-xl font-medium text-ink">
        Ask about these offers
      </h2>

      {state.answers.length > 0 ? (
        <ol aria-label="Your questions" className="flex flex-col gap-4">
          {state.answers.map((answer) => (
            <FollowUpAnswer
              key={answer.question_id}
              runId={runId}
              answer={answer}
              offers={offers}
            />
          ))}
        </ol>
      ) : null}

      <p role="status" className="sr-only">
        {announcement}
      </p>
      {sending ? (
        <p role="status" className="text-sm text-muted">
          Checking the documents…
        </p>
      ) : null}
      {failure ? (
        <p
          id={errorId}
          role="alert"
          className="rounded-control bg-danger-tint px-4 py-3 text-sm text-danger"
        >
          {failureText(failure, state.retryAfterS)}
        </p>
      ) : null}

      <form onSubmit={onSubmit} noValidate className="flex items-start gap-2">
        <label htmlFor={inputId} className="sr-only">
          Your question
        </label>
        <Input
          id={inputId}
          ref={inputRef}
          name="question"
          type="text"
          value={text}
          onChange={(event) => setText(event.target.value)}
          placeholder="Ask about these offers…"
          maxLength={MAX_CHARACTERS}
          autoComplete="off"
          readOnly={sending}
          aria-invalid={failure ? true : undefined}
          aria-describedby={failure ? errorId : undefined}
          className="min-w-0 flex-1"
        />
        <Button type="submit" disabled={sending}>
          Ask
        </Button>
      </form>
    </section>
  );
}
