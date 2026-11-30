import { beforeEach, describe, expect, it, vi } from "vitest";
import { cachedEvidence, clearEvidenceCache, loadEvidence } from "@/features/proof/evidenceCache";

type Fetcher = (url: string, init?: RequestInit) => Promise<Response>;

const FIELD = { kind: "field", label: "APR", value_text: "11.9%" };

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });
}

beforeEach(() => {
  clearEvidenceCache();
});

describe("loadEvidence", () => {
  it("asks the claim's evidence route and returns what it sends", async () => {
    const fetcher = vi.fn<Fetcher>(async () => json(FIELD));
    const result = await loadEvidence("run 1", "c/1", fetcher);
    expect(result).toEqual({ kind: "ready", evidence: FIELD });
    expect(fetcher).toHaveBeenCalledTimes(1);
    expect(fetcher.mock.calls[0][0]).toBe("/api/runs/run%201/claims/c%2F1/evidence");
  });

  it("does not ask again for a claim it already holds", async () => {
    const fetcher = vi.fn<Fetcher>(async () => json(FIELD));
    await loadEvidence("r", "c", fetcher);
    expect(cachedEvidence("r", "c")).toEqual(FIELD);
    const again = await loadEvidence("r", "c", fetcher);
    expect(again).toEqual({ kind: "ready", evidence: FIELD });
    expect(fetcher).toHaveBeenCalledTimes(1);
  });

  it("shares one request between callers that ask while it is in flight", async () => {
    const fetcher = vi.fn<Fetcher>(async () => json(FIELD));
    const [first, second] = await Promise.all([
      loadEvidence("r", "c", fetcher),
      loadEvidence("r", "c", fetcher),
    ]);
    expect(first).toEqual(second);
    expect(fetcher).toHaveBeenCalledTimes(1);
  });

  it("keeps a separate entry for each run and claim", async () => {
    const fetcher = vi.fn<Fetcher>(async () => json(FIELD));
    await loadEvidence("r1", "c", fetcher);
    await loadEvidence("r2", "c", fetcher);
    await loadEvidence("r1", "d", fetcher);
    expect(fetcher).toHaveBeenCalledTimes(3);
    expect(cachedEvidence("r1", "x")).toBeNull();
  });

  it("does not keep a failed request, so the next ask goes out again", async () => {
    const fetcher = vi
      .fn<Fetcher>()
      .mockResolvedValueOnce(json({}, 500))
      .mockRejectedValueOnce(new Error("offline"))
      .mockResolvedValueOnce(json({ kind: "unknown" }))
      .mockResolvedValueOnce(json(FIELD));
    expect(await loadEvidence("r", "c", fetcher)).toEqual({ kind: "failed" });
    expect(await loadEvidence("r", "c", fetcher)).toEqual({ kind: "failed" });
    expect(await loadEvidence("r", "c", fetcher)).toEqual({ kind: "failed" });
    expect(cachedEvidence("r", "c")).toBeNull();
    expect(await loadEvidence("r", "c", fetcher)).toEqual({ kind: "ready", evidence: FIELD });
    expect(fetcher).toHaveBeenCalledTimes(4);
  });

  it("reports a source that is gone, and does not keep it either", async () => {
    const fetcher = vi
      .fn<Fetcher>()
      .mockResolvedValueOnce(json({}, 404))
      .mockResolvedValueOnce(json(FIELD));
    expect(await loadEvidence("r", "c", fetcher)).toEqual({ kind: "gone" });
    expect(cachedEvidence("r", "c")).toBeNull();
    expect(await loadEvidence("r", "c", fetcher)).toEqual({ kind: "ready", evidence: FIELD });
  });

  it("gives every request a timeout", async () => {
    const fetcher = vi.fn<Fetcher>(async () => json(FIELD));
    await loadEvidence("r", "c", fetcher);
    expect(fetcher.mock.calls[0][1]?.signal).toBeInstanceOf(AbortSignal);
  });
});
