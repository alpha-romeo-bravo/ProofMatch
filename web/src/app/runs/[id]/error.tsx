"use client";

import { NextStep } from "@/components/NextStep";

/**
 * What the run page shows if something in it breaks while it is open. Nothing
 * of the error itself is shown; the page can be tried again from here.
 */
export default function RunError({
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  return (
    <NextStep
      title="Something went wrong"
      actionLabel="Start a new search"
      retry={
        <button type="button" onClick={reset}>
          Try again
        </button>
      }
    >
      This page stopped working; try again, or start a new search.
    </NextStep>
  );
}
