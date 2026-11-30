import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { contrastRatio } from "@/lib/contrast";

const css = readFileSync(resolve(import.meta.dirname, "../../src/app/globals.css"), "utf8");

function rootTokens(source: string): Record<string, string> {
  const block = /:root\s*\{([^}]*)\}/.exec(source);
  if (!block) throw new Error("No :root block found in globals.css");
  const tokens: Record<string, string> = {};
  for (const match of block[1].matchAll(/--([\w-]+)\s*:\s*(#[0-9a-fA-F]{6})\s*;/g)) {
    tokens[match[1]] = match[2];
  }
  return tokens;
}

const tokens = rootTokens(css);

function ratio(foreground: string, background: string): number {
  const a = tokens[foreground];
  const b = tokens[background];
  if (!a || !b) throw new Error(`Missing token: ${foreground} or ${background}`);
  return contrastRatio(a, b);
}

describe("design tokens", () => {
  it("defines every token from the design table", () => {
    for (const name of [
      "bg",
      "surface",
      "ink",
      "muted",
      "line",
      "control",
      "proof",
      "on-proof",
      "proof-tint",
      "mark",
      "caution",
      "caution-tint",
      "danger",
      "danger-tint",
    ]) {
      expect(tokens[name], name).toBeDefined();
    }
  });

  it.each([
    ["ink", "bg"],
    ["ink", "surface"],
    ["muted", "bg"],
    ["muted", "surface"],
    ["on-proof", "proof"],
    ["proof", "bg"],
    ["caution", "caution-tint"],
    ["danger", "danger-tint"],
    ["ink", "proof-tint"],
  ])("text pairs meet 4.5:1: %s on %s", (foreground, background) => {
    expect(ratio(foreground, background)).toBeGreaterThanOrEqual(4.5);
  });

  it.each([
    ["control", "bg"],
    ["control", "surface"],
  ])("control border meets 3:1: %s on %s", (foreground, background) => {
    expect(ratio(foreground, background)).toBeGreaterThanOrEqual(3);
  });
});

describe("floating-layer shadow", () => {
  it("is one soft shadow of the ink colour, reachable as a utility, with no raw colour", () => {
    const root = /:root\s*\{([^}]*)\}/.exec(css)![1];
    const token = /--elevation-float\s*:\s*([^;]+);/.exec(root)?.[1] ?? "";
    expect(token).toContain("var(--ink)");
    expect(token).not.toMatch(/#[0-9a-fA-F]{3,8}|rgba?\(/);
    expect(css).toMatch(/--shadow-float\s*:\s*var\(--elevation-float\)\s*;/);
  });
});

describe("contrastRatio", () => {
  it("is 21 for black on white and symmetric", () => {
    expect(contrastRatio("#000000", "#FFFFFF")).toBeCloseTo(21, 5);
    expect(contrastRatio("#FFFFFF", "#000000")).toBeCloseTo(21, 5);
  });

  it("is 1 for identical colours", () => {
    expect(contrastRatio("#7C847D", "#7c847d")).toBeCloseTo(1, 5);
  });
});
