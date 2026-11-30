import { describe, expect, it } from "vitest";
import { retryableImport } from "@/lib/retryableImport";

describe("retryableImport", () => {
  it("loads once and hands the same module to everyone after", async () => {
    let calls = 0;
    const loader = retryableImport(async () => {
      calls += 1;
      return { default: "module" };
    });
    expect(loader.peek()).toBeNull();
    expect(await loader.load()).toBe("module");
    expect(await loader.load()).toBe("module");
    expect(calls).toBe(1);
    expect(loader.peek()).toBe("module");
  });

  it("shares one load between callers that ask while it is under way", async () => {
    let calls = 0;
    const loader = retryableImport(async () => {
      calls += 1;
      return { default: "module" };
    });
    await Promise.all([loader.load(), loader.load()]);
    expect(calls).toBe(1);
  });

  it("fails for the caller, and tries again the next time it is asked", async () => {
    let calls = 0;
    const loader = retryableImport(async () => {
      calls += 1;
      if (calls === 1) throw new Error("offline");
      return { default: "module" };
    });
    await expect(loader.load()).rejects.toThrow("offline");
    expect(loader.peek()).toBeNull();
    expect(await loader.load()).toBe("module");
    expect(calls).toBe(2);
  });
});
