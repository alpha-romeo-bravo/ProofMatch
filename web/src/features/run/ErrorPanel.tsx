import type { ReactNode } from "react";
import { Icon } from "@/components/Icon";

/**
 * What happened, what to do and, when there is one, the id of the request that
 * failed, so it can be quoted. The action goes in as children. It never shows
 * text the service sent.
 */
export function ErrorPanel({
  sentence,
  requestId,
  children,
}: {
  sentence: string;
  requestId?: string | null;
  children: ReactNode;
}) {
  return (
    <div
      role="alert"
      data-state="error"
      className="flex flex-col gap-3 rounded-card bg-danger-tint p-5"
    >
      <h2 className="flex items-center gap-2 text-xl font-medium text-danger">
        <Icon name="alert" className="size-5" />
        Something went wrong
      </h2>
      <p className="text-base text-ink">{sentence}</p>
      {requestId ? (
        <p className="text-sm text-ink">
          Request id: <code className="font-mono">{requestId}</code>
        </p>
      ) : null}
      <div>{children}</div>
    </div>
  );
}
