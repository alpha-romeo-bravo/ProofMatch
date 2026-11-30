"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { EDIT_FIELDS, editButtonLabel, editQuestion, type EditField } from "./editFields";
import { Questions } from "./Questions";
import { noMatchReasons } from "./reasonText";

const NO_REASONS_TEXT = "No lender matched these details.";

/**
 * A finished search that found nothing: why, and for each reason the one detail
 * that changes it. A change opens the same answers form a waiting run uses and
 * starts a new search from it, so what else was said is kept.
 */
export function NoMatch({ runId, reasonCodes }: { runId: string; reasonCodes: readonly string[] }) {
  const reasons = noMatchReasons(reasonCodes);
  const [editing, setEditing] = useState<EditField | null>(null);
  const [choosing, setChoosing] = useState(false);
  const form = useRef<HTMLDivElement>(null);
  const details = useRef<HTMLUListElement>(null);
  const canEdit = reasons.length === 0 || reasons.some((reason) => reason.edit !== null);

  // The button that opened the list of details is gone once it opens, so the focus goes to the list.
  useEffect(() => {
    if (choosing) details.current?.querySelector<HTMLElement>("button")?.focus();
  }, [choosing]);

  // Opening a change moves the focus into it, so a keyboard follows the action.
  useEffect(() => {
    if (editing !== null) form.current?.querySelector<HTMLElement>("[name]")?.focus();
  }, [editing]);

  return (
    <div className="flex flex-col gap-4">
      <h2 className="text-xl font-medium text-ink">No offers matched</h2>

      {reasons.length > 0 ? (
        <>
          <p className="text-base text-muted">Lenders could not offer a loan because:</p>
          <ul className="flex flex-col gap-3">
            {reasons.map((reason) => (
              <li key={reason.text} className="flex flex-wrap items-center justify-between gap-3">
                <span className="text-base text-ink">{reason.text}</span>
                {reason.edit ? (
                  <Button
                    type="button"
                    variant="outline"
                    aria-expanded={editing === reason.edit}
                    onClick={() => setEditing(reason.edit)}
                  >
                    {editButtonLabel(reason.edit)}
                  </Button>
                ) : null}
              </li>
            ))}
          </ul>
        </>
      ) : (
        <>
          <p className="text-base text-muted">{NO_REASONS_TEXT}</p>
          {!choosing ? (
            <div>
              <Button type="button" variant="outline" onClick={() => setChoosing(true)}>
                Edit your details
              </Button>
            </div>
          ) : (
            <ul ref={details} aria-label="Details you can change" className="flex flex-wrap gap-2">
              {EDIT_FIELDS.map((field) => (
                <li key={field}>
                  <Button
                    type="button"
                    variant="outline"
                    aria-expanded={editing === field}
                    onClick={() => setEditing(field)}
                  >
                    {editButtonLabel(field)}
                  </Button>
                </li>
              ))}
            </ul>
          )}
        </>
      )}

      {editing !== null ? (
        <div ref={form}>
          <Questions
            key={editing}
            runId={runId}
            questions={[editQuestion(editing)]}
            heading="Change a detail"
            submitLabel="Search again"
          />
        </div>
      ) : null}

      <div>
        <Button asChild variant={canEdit ? "outline" : "default"}>
          <Link href="/">Start a new search</Link>
        </Button>
      </div>
    </div>
  );
}
