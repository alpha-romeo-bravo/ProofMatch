import { afterEach, describe, expect, it, vi } from "vitest";
import { apiBaseUrl } from "@/lib/api/baseUrl";

describe("apiBaseUrl", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
  });

  it("uses the configured address", () => {
    vi.stubEnv("API_INTERNAL_URL", "http://api:8000");
    vi.stubEnv("NODE_ENV", "production");
    expect(apiBaseUrl()).toBe("http://api:8000");
  });

  it("falls back to the loopback API in development", () => {
    vi.stubEnv("API_INTERNAL_URL", "");
    vi.stubEnv("NODE_ENV", "development");
    expect(apiBaseUrl()).toBe("http://127.0.0.1:8000");
  });

  it("never guesses in production or tests", () => {
    vi.stubEnv("API_INTERNAL_URL", "");
    vi.stubEnv("NODE_ENV", "production");
    expect(apiBaseUrl()).toBeUndefined();
    vi.stubEnv("NODE_ENV", "test");
    expect(apiBaseUrl()).toBeUndefined();
  });
});
