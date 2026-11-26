import { describe, expect, it } from "vitest";
import { buildCsp, newNonce } from "@/lib/csp";

function directive(policy: string, name: string): string | undefined {
  return policy
    .split(";")
    .map((part) => part.trim())
    .find((part) => part === name || part.startsWith(`${name} `));
}

describe("buildCsp", () => {
  const policy = buildCsp("abc123", false);

  it("allows scripts only from this origin and with the nonce", () => {
    expect(directive(policy, "script-src")).toBe(
      "script-src 'self' 'nonce-abc123' 'strict-dynamic'",
    );
  });

  it("adds eval only in development", () => {
    expect(directive(buildCsp("abc123", true), "script-src")).toContain("'unsafe-eval'");
    expect(policy).not.toContain("unsafe-eval");
  });

  it("locks down everything else to this origin", () => {
    expect(directive(policy, "default-src")).toBe("default-src 'self'");
    expect(directive(policy, "style-src")).toBe("style-src 'self' 'unsafe-inline'");
    expect(directive(policy, "img-src")).toBe("img-src 'self' data:");
    expect(directive(policy, "font-src")).toBe("font-src 'self'");
    expect(directive(policy, "connect-src")).toBe("connect-src 'self'");
    expect(directive(policy, "object-src")).toBe("object-src 'none'");
    expect(directive(policy, "base-uri")).toBe("base-uri 'self'");
    expect(directive(policy, "form-action")).toBe("form-action 'self'");
    expect(directive(policy, "frame-ancestors")).toBe("frame-ancestors 'none'");
  });

  it("is a single line", () => {
    expect(policy).not.toMatch(/\s{2,}|\n/);
  });
});

describe("newNonce", () => {
  it("is base64 and differs on every call", () => {
    const a = newNonce();
    const b = newNonce();
    expect(a).toMatch(/^[A-Za-z0-9+/]+=*$/);
    expect(a).not.toBe(b);
  });
});
