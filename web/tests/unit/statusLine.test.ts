import { describe, expect, it } from "vitest";
import { statusLine } from "@/features/run/statusLine";
import type { RunStatus } from "@/lib/api/types";

describe("statusLine", () => {
  it("says what the run is doing while it works", () => {
    expect(statusLine("RECEIVED", 0)).toBe("Reading your request");
    expect(statusLine("PARSING", 0)).toBe("Reading your request");
    expect(statusLine("QUOTING", 0)).toBe("Asking lenders");
    expect(statusLine("RANKING", 0)).toBe("Comparing offers");
    expect(statusLine("EXPLAINING", 3)).toBe("Checking explanations…");
    expect(statusLine("VERIFYING", 3)).toBe("Checking explanations…");
  });

  it("says it waits for the person when it does", () => {
    expect(statusLine("NEEDS_INPUT", 0)).toBe("Waiting for your answers");
  });

  it("counts the offers once the run has finished, in the right number", () => {
    expect(statusLine("COMPLETED", 1)).toBe("1 offer ready");
    expect(statusLine("COMPLETED", 3)).toBe("3 offers ready");
    expect(statusLine("COMPLETED_DEGRADED", 2)).toBe("2 offers ready");
  });

  it("closes a finished run that has no offer", () => {
    expect(statusLine("COMPLETED", 0)).toBe("Search finished");
  });

  it("has no line for a run that failed or was cancelled, which say so themselves", () => {
    expect(statusLine("FAILED", 0)).toBeNull();
    expect(statusLine("CANCELLED", 0)).toBeNull();
  });

  it("has a line for every other status", () => {
    const all: RunStatus[] = [
      "RECEIVED",
      "PARSING",
      "NEEDS_INPUT",
      "QUOTING",
      "RANKING",
      "EXPLAINING",
      "VERIFYING",
      "COMPLETED",
      "COMPLETED_DEGRADED",
    ];
    for (const status of all) expect(statusLine(status, 1)).not.toBeNull();
  });
});
