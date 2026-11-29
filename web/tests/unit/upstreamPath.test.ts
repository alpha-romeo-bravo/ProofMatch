import { describe, expect, it } from "vitest";
import { timeoutFor, upstreamPath } from "@/lib/proxy/upstreamPath";

const id = "0b6b629a-1d61-4870-a577-a68f5461f7b1";
const claim = "5c1f0f0e-52d4-4e0c-9a5b-0d0a0e6a9d11";

describe("upstreamPath", () => {
  it("allows the run routes", () => {
    expect(upstreamPath("POST", ["runs"])).toBe("/v1/runs");
    expect(upstreamPath("GET", ["runs", id])).toBe(`/v1/runs/${id}`);
    expect(upstreamPath("GET", ["runs", id, "events"])).toBe(`/v1/runs/${id}/events`);
    expect(upstreamPath("POST", ["runs", id, "cancel"])).toBe(`/v1/runs/${id}/cancel`);
    expect(upstreamPath("POST", ["runs", id, "answers"])).toBe(`/v1/runs/${id}/answers`);
  });

  it("allows asking and reading the questions of a run", () => {
    expect(upstreamPath("POST", ["runs", id, "questions"])).toBe(`/v1/runs/${id}/questions`);
    expect(upstreamPath("GET", ["runs", id, "questions"])).toBe(`/v1/runs/${id}/questions`);
  });

  it("rejects the questions route for other methods, ids and shapes", () => {
    expect(upstreamPath("PUT", ["runs", id, "questions"])).toBeNull();
    expect(upstreamPath("DELETE", ["runs", id, "questions"])).toBeNull();
    expect(upstreamPath("POST", ["runs", "not-a-uuid", "questions"])).toBeNull();
    expect(upstreamPath("GET", ["runs", "..", "questions"])).toBeNull();
    expect(upstreamPath("GET", ["runs", id, "questions", "extra"])).toBeNull();
    expect(upstreamPath("POST", ["runs", id, "questions", claim])).toBeNull();
    expect(upstreamPath("POST", ["questions"])).toBeNull();
    expect(upstreamPath("POST", ["runs", id, "question"])).toBeNull();
  });

  it("allows reading the evidence of a claim", () => {
    expect(upstreamPath("GET", ["runs", id, "claims", claim, "evidence"])).toBe(
      `/v1/runs/${id}/claims/${claim}/evidence`,
    );
  });

  it("rejects the evidence route for other methods, ids and shapes", () => {
    expect(upstreamPath("POST", ["runs", id, "claims", claim, "evidence"])).toBeNull();
    expect(upstreamPath("PUT", ["runs", id, "claims", claim, "evidence"])).toBeNull();
    expect(upstreamPath("GET", ["runs", id, "claims", "not-a-uuid", "evidence"])).toBeNull();
    expect(upstreamPath("GET", ["runs", id, "claims", "..", "evidence"])).toBeNull();
    expect(upstreamPath("GET", ["runs", "not-a-uuid", "claims", claim, "evidence"])).toBeNull();
    expect(upstreamPath("GET", ["runs", id, "claims", claim, "evidence", "extra"])).toBeNull();
    expect(upstreamPath("GET", ["runs", id, "claims", claim])).toBeNull();
    expect(upstreamPath("GET", ["runs", id, "claims", "evidence"])).toBeNull();
    expect(upstreamPath("GET", ["runs", id, "claim", claim, "evidence"])).toBeNull();
  });

  it("rejects methods a route does not accept", () => {
    expect(upstreamPath("GET", ["runs"])).toBeNull();
    expect(upstreamPath("POST", ["runs", id])).toBeNull();
    expect(upstreamPath("POST", ["runs", id, "events"])).toBeNull();
    expect(upstreamPath("GET", ["runs", id, "cancel"])).toBeNull();
    expect(upstreamPath("GET", ["runs", id, "answers"])).toBeNull();
    expect(upstreamPath("PUT", ["runs", id, "answers"])).toBeNull();
    expect(upstreamPath("POST", ["runs", "answers"])).toBeNull();
  });

  it("rejects everything else", () => {
    expect(upstreamPath("GET", [])).toBeNull();
    expect(upstreamPath("GET", ["healthz"])).toBeNull();
    expect(upstreamPath("GET", ["docs"])).toBeNull();
    expect(upstreamPath("GET", ["openapi.json"])).toBeNull();
    expect(upstreamPath("GET", ["runs", id, "events", "extra"])).toBeNull();
    expect(upstreamPath("POST", ["runs", id, "answers", "extra"])).toBeNull();
    expect(upstreamPath("GET", ["v1", "runs"])).toBeNull();
  });

  it("rejects ids that are not UUIDs, including path tricks", () => {
    expect(upstreamPath("GET", ["runs", "not-a-uuid"])).toBeNull();
    expect(upstreamPath("GET", ["runs", ".."])).toBeNull();
    expect(upstreamPath("GET", ["runs", `${id}/../x`])).toBeNull();
    expect(upstreamPath("GET", ["runs", "%2e%2e"])).toBeNull();
    expect(upstreamPath("POST", ["runs", "not-a-uuid", "answers"])).toBeNull();
  });
});

describe("timeoutFor", () => {
  it("gives a question to the model more time than any other call", () => {
    expect(timeoutFor("POST", ["runs", id, "questions"])).toBe(30_000);
  });

  it("keeps every other call at ten seconds", () => {
    expect(timeoutFor("GET", ["runs", id, "questions"])).toBe(10_000);
    expect(timeoutFor("POST", ["runs"])).toBe(10_000);
    expect(timeoutFor("POST", ["runs", id, "answers"])).toBe(10_000);
    expect(timeoutFor("POST", ["runs", id, "cancel"])).toBe(10_000);
    expect(timeoutFor("GET", ["runs", id])).toBe(10_000);
    expect(timeoutFor("GET", ["runs", id, "claims", claim, "evidence"])).toBe(10_000);
    expect(timeoutFor("POST", ["runs", id, "questions", "extra"])).toBe(10_000);
  });
});
