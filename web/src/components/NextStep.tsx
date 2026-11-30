import Link from "next/link";
import type { ReactElement, ReactNode } from "react";
import { Button } from "@/components/ui/button";

/** A calm full-page message that always offers a way forward. */
export function NextStep({
  title,
  children,
  requestId,
  actionLabel,
  retry,
}: {
  title: string;
  children: ReactNode;
  requestId?: string | null;
  actionLabel: string;
  /** A link element that tries the same thing again; it becomes the main action. */
  retry?: ReactElement;
}) {
  return (
    <main id="main" className="mx-auto flex w-full max-w-3xl flex-1 flex-col gap-4 px-4 py-12">
      <h1 className="font-display text-3xl leading-display text-ink">{title}</h1>
      <p className="max-w-[68ch] text-base text-muted">{children}</p>
      <div className="flex flex-wrap gap-3">
        {retry ? <Button asChild>{retry}</Button> : null}
        <Button asChild variant={retry ? "outline" : "default"}>
          <Link href="/">{actionLabel}</Link>
        </Button>
      </div>
      {requestId ? (
        <p className="text-sm text-muted">
          Request id: <code className="font-mono">{requestId}</code>
        </p>
      ) : null}
    </main>
  );
}
