import { cookies } from "next/headers";
import { apiBaseUrl } from "@/lib/api/baseUrl";
import type { RunSnapshot } from "@/lib/api/types";
import { isUuid } from "@/lib/proxy/upstreamPath";

/** Longest the page waits for the API before showing the error state. */
const LOAD_TIMEOUT_MS = 5_000;
const SESSION_COOKIE = "pm_session";

export type RunLoad =
  | { kind: "ok"; snapshot: RunSnapshot; requestId: string }
  | { kind: "not_found" }
  | { kind: "error"; requestId: string };

/**
 * Read a run's snapshot from the API on the server, as the visitor: their
 * session cookie goes along, so a run that belongs to someone else is a 404.
 */
export async function loadRun(runId: string): Promise<RunLoad> {
  const requestId = crypto.randomUUID();
  if (!isUuid(runId)) return { kind: "not_found" };

  const base = apiBaseUrl();
  if (!base) return { kind: "error", requestId };

  const headers = new Headers({ accept: "application/json", "x-request-id": requestId });
  const session = (await cookies()).get(SESSION_COOKIE);
  if (session) headers.set("cookie", `${SESSION_COOKIE}=${session.value}`);

  try {
    const response = await fetch(new URL(`/v1/runs/${runId}`, base), {
      headers,
      cache: "no-store",
      signal: AbortSignal.timeout(LOAD_TIMEOUT_MS),
    });
    if (response.status === 404) return { kind: "not_found" };
    const echoed = response.headers.get("x-request-id") ?? requestId;
    if (!response.ok) return { kind: "error", requestId: echoed };

    const snapshot: RunSnapshot = await response.json();
    if (!Array.isArray(snapshot.events)) return { kind: "error", requestId: echoed };
    return { kind: "ok", snapshot, requestId: echoed };
  } catch {
    return { kind: "error", requestId };
  }
}
