import type { Evidence } from "@/lib/api/types";

const REQUEST_TIMEOUT_MS = 10_000;

export type EvidenceResult =
  { kind: "ready"; evidence: Evidence } | { kind: "gone" } | { kind: "failed" };

type Fetcher = (url: string, init?: RequestInit) => Promise<Response>;

// Evidence is kept for the life of the page, one entry for each claim of a run.
const held = new Map<string, Evidence>();
const inFlight = new Map<string, Promise<EvidenceResult>>();

const keyOf = (runId: string, claimId: string) => `${runId}:${claimId}`;

function isEvidence(value: unknown): value is Evidence {
  if (typeof value !== "object" || value === null) return false;
  const kind = (value as { kind?: unknown }).kind;
  return kind === "field" || kind === "passage" || kind === "ranking" || kind === "simulation";
}

async function request(runId: string, claimId: string, fetcher: Fetcher): Promise<EvidenceResult> {
  const url = `/api/runs/${encodeURIComponent(runId)}/claims/${encodeURIComponent(claimId)}/evidence`;
  try {
    const response = await fetcher(url, {
      credentials: "same-origin",
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
    if (response.status === 404) return { kind: "gone" };
    if (!response.ok) return { kind: "failed" };
    const body: unknown = await response.json();
    return isEvidence(body) ? { kind: "ready", evidence: body } : { kind: "failed" };
  } catch {
    return { kind: "failed" };
  }
}

/** The evidence for a claim if it has been fetched already, else `null`. */
export function cachedEvidence(runId: string, claimId: string): Evidence | null {
  return held.get(keyOf(runId, claimId)) ?? null;
}

/**
 * The evidence for one claim. A claim is fetched once; callers that ask while
 * the request is out share it. Only evidence that arrived is kept: a failure or
 * a source that is gone is asked for again next time.
 */
export function loadEvidence(
  runId: string,
  claimId: string,
  fetcher: Fetcher = (url, init) => fetch(url, init),
): Promise<EvidenceResult> {
  const key = keyOf(runId, claimId);
  const evidence = held.get(key);
  if (evidence !== undefined) return Promise.resolve({ kind: "ready", evidence });
  const pending = inFlight.get(key);
  if (pending !== undefined) return pending;

  const started = request(runId, claimId, fetcher)
    .then((result) => {
      if (result.kind === "ready") held.set(key, result.evidence);
      return result;
    })
    .finally(() => {
      inFlight.delete(key);
    });
  inFlight.set(key, started);
  return started;
}

/** Forgets everything held. */
export function clearEvidenceCache(): void {
  held.clear();
  inFlight.clear();
}
