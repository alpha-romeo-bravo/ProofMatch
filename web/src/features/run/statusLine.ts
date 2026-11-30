import type { RunStatus } from "@/lib/api/types";

export function offersReadyText(count: number): string {
  return count === 1 ? "1 offer ready" : `${count} offers ready`;
}

/**
 * The one line under the title that says where the run is. It changes in
 * place from the first step to the last, so the page below it never moves.
 * A run that failed or was cancelled has no line: its own message says so.
 */
export function statusLine(status: RunStatus, offerCount: number): string | null {
  switch (status) {
    case "RECEIVED":
    case "PARSING":
      return "Reading your request";
    case "NEEDS_INPUT":
      return "Waiting for your answers";
    case "QUOTING":
      return "Asking lenders";
    case "RANKING":
      return "Comparing offers";
    case "EXPLAINING":
    case "VERIFYING":
      return "Checking explanations…";
    case "COMPLETED":
    case "COMPLETED_DEGRADED":
      return offerCount > 0 ? offersReadyText(offerCount) : "Search finished";
    case "FAILED":
    case "CANCELLED":
      return null;
  }
}
