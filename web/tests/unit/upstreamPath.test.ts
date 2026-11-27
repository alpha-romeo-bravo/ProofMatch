import { describe, expect, it } from "vitest";
import { upstreamPath } from "@/lib/proxy/upstreamPath";

const id = "0b6b629a-1d61-4870-a577-a68f5461f7b1";

describe("upstreamPath", () => {
  it("allows the run routes", () => {
    expect(upstreamPath("POST", ["runs"])).toBe("/v1/runs");
    expect(upstreamPath("GET", ["runs", id])).toBe(`/v1/runs/${id}`);
    expect(upstreamPath("GET", ["runs", id, "events"])).toBe(`/v1/runs/${id}/events`);
    expect(upstreamPath("POST", ["runs", id, "cancel"])).toBe(`/v1/runs/${id}/cancel`);
    expect(upstreamPath("POST", ["runs", id, "answers"])).toBe(`/v1/runs/${id}/answers`);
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
