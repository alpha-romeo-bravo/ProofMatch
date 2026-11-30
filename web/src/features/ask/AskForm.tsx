"use client";

import { useRouter } from "next/navigation";
import { useId, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import type { CreateRunResponse, ProblemDetails } from "@/lib/api/types";
import { rateLimitText, retryAfterSeconds } from "@/lib/rateLimit";
import { codePointLength } from "@/lib/text";

const MAX_CHARACTERS = 2_000;
/** The counter appears once the message is within a tenth of the limit. */
const COUNTER_FROM = 1_800;
const REQUEST_TIMEOUT_MS = 15_000;

const EXAMPLES = [
  {
    label: "Consolidate cards",
    message:
      "I want $8,000 to pay off two cards. I make about 4k a month, credit is fair, I live in Texas.",
  },
  {
    label: "Home repair",
    message:
      "I need $12,000 to fix our roof. I earn about $5,500 a month, my credit is good, I live in Ohio.",
  },
] as const;

type Failure = { text: string; requestId?: string };

function formatCount(value: number): string {
  return value.toLocaleString("en-US");
}

async function readProblem(response: Response): Promise<ProblemDetails | null> {
  try {
    const body: ProblemDetails = await response.json();
    return typeof body.code === "string" ? body : null;
  } catch {
    return null;
  }
}

function failureFor(
  status: number,
  problem: ProblemDetails | null,
  retryAfterS: number | undefined,
): Failure {
  const requestId = problem?.request_id;
  if (status === 422 || status === 413) {
    return {
      text: `Write between 1 and ${formatCount(MAX_CHARACTERS)} characters about the loan you need.`,
      requestId,
    };
  }
  if (status === 429) {
    return { text: rateLimitText(retryAfterS), requestId };
  }
  return { text: "We couldn't start your search. Try again in a moment.", requestId };
}

export function AskForm() {
  const router = useRouter();
  const [message, setMessage] = useState("");
  const [pending, setPending] = useState(false);
  const [failure, setFailure] = useState<Failure | null>(null);

  const textareaRef = useRef<HTMLTextAreaElement>(null);
  // Set at once, not through state: a second submit can arrive before React re-renders.
  const submitting = useRef(false);
  // The key of an attempt whose outcome is unknown, so a retry of the same
  // message replays it instead of creating a second run.
  const attempt = useRef<{ message: string; key: string } | null>(null);

  const id = useId();
  const textareaId = `${id}-message`;
  const hintId = `${id}-hint`;
  const countId = `${id}-count`;
  const errorId = `${id}-error`;

  const length = codePointLength(message);
  const overBy = length - MAX_CHARACTERS;
  const showCounter = length >= COUNTER_FROM;
  const describedBy = [hintId, showCounter ? countId : null, failure ? errorId : null]
    .filter(Boolean)
    .join(" ");

  function fail(next: Failure) {
    setFailure(next);
    textareaRef.current?.focus();
  }

  async function submit() {
    if (submitting.current) return;

    const text = message.trim();
    if (text === "") {
      fail({ text: "Write a sentence about the loan you need, then choose Find offers." });
      return;
    }
    if (codePointLength(text) > MAX_CHARACTERS) {
      fail({ text: `Shorten your message to ${formatCount(MAX_CHARACTERS)} characters or fewer.` });
      return;
    }

    submitting.current = true;
    setPending(true);
    setFailure(null);

    if (attempt.current?.message !== text) {
      attempt.current = { message: text, key: crypto.randomUUID() };
    }

    try {
      const response = await fetch("/api/runs", {
        method: "POST",
        headers: { "content-type": "application/json", "idempotency-key": attempt.current.key },
        body: JSON.stringify({ message: text }),
        credentials: "same-origin",
        signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
      });
      if (response.ok) {
        const created: CreateRunResponse = await response.json();
        // Stay disabled while the next page loads.
        router.push(`/runs/${encodeURIComponent(created.run_id)}`);
        return;
      }
      // The server answered, so the attempt is settled and a retry is a new one.
      attempt.current = null;
      fail(
        failureFor(
          response.status,
          await readProblem(response),
          retryAfterSeconds(response.headers),
        ),
      );
    } catch {
      // No answer: the run may exist, so a retry keeps the same key.
      fail({ text: "We couldn't reach the service. Check your connection and try again." });
    }
    submitting.current = false;
    setPending(false);
  }

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void submit();
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      void submit();
    }
  }

  function fillExample(example: string) {
    setMessage(example);
    setFailure(null);
    textareaRef.current?.focus();
  }

  return (
    <form onSubmit={onSubmit} noValidate className="flex flex-col gap-4">
      <div className="flex flex-col gap-2">
        <label htmlFor={textareaId} className="text-base font-medium text-ink">
          What do you need?
        </label>
        <Textarea
          id={textareaId}
          ref={textareaRef}
          name="message"
          value={message}
          onChange={(event) => {
            setMessage(event.target.value);
            if (failure) setFailure(null);
          }}
          onKeyDown={onKeyDown}
          placeholder="I want $8,000 to pay off two cards. I make about 4k a month…"
          aria-invalid={failure ? true : undefined}
          aria-describedby={describedBy}
          autoComplete="off"
          spellCheck
        />
        <p id={hintId} className="text-sm text-muted">
          Say how much, what for, your income, your credit and your state.
        </p>
        {showCounter ? (
          <p id={countId} className={overBy > 0 ? "text-sm text-danger" : "text-sm text-muted"}>
            {overBy > 0
              ? `${formatCount(overBy)} characters over the ${formatCount(MAX_CHARACTERS)} limit`
              : `${formatCount(length)} of ${formatCount(MAX_CHARACTERS)} characters`}
          </p>
        ) : null}
        {failure ? (
          <div
            id={errorId}
            role="alert"
            className="rounded-control bg-danger-tint px-3 py-2 text-sm text-danger"
          >
            <p>{failure.text}</p>
            {failure.requestId ? (
              <p>
                Request id: <code className="font-mono">{failure.requestId}</code>
              </p>
            ) : null}
          </div>
        ) : null}
      </div>

      <div>
        <Button type="submit" disabled={pending}>
          {pending ? "Finding offers" : "Find offers"}
        </Button>
      </div>

      <div className="flex flex-col gap-2">
        <p className="text-sm text-muted">Or start from an example</p>
        <ul className="flex flex-wrap gap-2">
          {EXAMPLES.map((example) => (
            <li key={example.label}>
              <Button
                type="button"
                variant="outline"
                disabled={pending}
                onClick={() => fillExample(example.message)}
              >
                {example.label}
              </Button>
            </li>
          ))}
        </ul>
      </div>

      <p className="text-sm text-muted">No SSN or name needed · Demo data</p>
    </form>
  );
}
