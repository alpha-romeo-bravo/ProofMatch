"use client";

import { useCallback, useEffect, useState } from "react";
import { cachedEvidence, loadEvidence, type EvidenceResult } from "./evidenceCache";

export type EvidenceView = { kind: "loading" } | EvidenceResult;

/**
 * The evidence for one claim. Evidence the page already holds shows at once,
 * with no request; otherwise it is fetched, and a failure can be tried again.
 */
export function useEvidence(runId: string, claimId: string) {
  const [view, setView] = useState<EvidenceView>(() => {
    const held = cachedEvidence(runId, claimId);
    return held === null ? { kind: "loading" } : { kind: "ready", evidence: held };
  });
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let current = true;
    void loadEvidence(runId, claimId).then((result) => {
      if (current) setView(result);
    });
    return () => {
      current = false;
    };
  }, [runId, claimId, attempt]);

  const retry = useCallback(() => {
    setView({ kind: "loading" });
    setAttempt((count) => count + 1);
  }, []);

  return { view, retry };
}
