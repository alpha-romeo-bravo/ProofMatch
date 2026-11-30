import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { useReducedMotion } from "motion/react";
import {
  duration,
  easeOut,
  fadeFor,
  motionFor,
  pressScale,
  skeletonDelayMs,
  springSheet,
  stagger,
  staggerCap,
  staggerDelay,
} from "@/lib/motion";

const css = readFileSync(resolve(import.meta.dirname, "../../src/app/globals.css"), "utf8");

function cssSeconds(name: string): number {
  const match = css.match(new RegExp(String.raw`--duration-${name}:\s*(\d+)ms;`));
  if (!match) throw new Error(`--duration-${name} not found`);
  return Number(match[1]) / 1000;
}

describe("motion tokens", () => {
  it("holds the agreed durations, easing, spring and stagger", () => {
    expect(duration).toEqual({ fast: 0.15, base: 0.24, slow: 0.36 });
    expect([...easeOut]).toEqual([0.22, 1, 0.36, 1]);
    expect(springSheet).toEqual({ type: "spring", stiffness: 380, damping: 36 });
    expect(stagger).toBe(0.05);
    expect(staggerCap).toBe(4);
  });

  it("matches the duration and easing variables in the stylesheet", () => {
    expect(cssSeconds("fast")).toBe(duration.fast);
    expect(cssSeconds("base")).toBe(duration.base);
    expect(cssSeconds("slow")).toBe(duration.slow);
    expect(css).toContain(`--ease-out-soft: cubic-bezier(${easeOut.join(", ")});`);
  });
});

describe("staggerDelay", () => {
  it("steps by the stagger interval", () => {
    expect(staggerDelay(0)).toBe(0);
    expect(staggerDelay(1)).toBeCloseTo(0.05, 10);
    expect(staggerDelay(2)).toBeCloseTo(0.1, 10);
    expect(staggerDelay(3)).toBeCloseTo(0.15, 10);
  });

  it("stops growing at the cap, so a long list never waits long", () => {
    expect(staggerDelay(4)).toBeCloseTo(0.15, 10);
    expect(staggerDelay(40)).toBeCloseTo(0.15, 10);
  });

  it("treats a negative index as the first", () => {
    expect(staggerDelay(-2)).toBe(0);
  });
});

describe("stagger span", () => {
  // Floating point sums can land a hair above the exact value.
  const within = (seconds: number, limit: number) => seconds <= limit + 1e-9;

  it("starts the last neighbour no later than the short duration, however long the list", () => {
    for (let index = -2; index < 200; index += 1) {
      expect(within(staggerDelay(index), duration.fast)).toBe(true);
    }
    expect(within(stagger * (staggerCap - 1), duration.fast)).toBe(true);
  });
});

describe("press feedback", () => {
  it("is a small shrink, the same in the stylesheet", () => {
    expect(pressScale).toBeGreaterThan(0.9);
    expect(pressScale).toBeLessThan(1);
    expect(css).toContain(`--press-scale: ${pressScale};`);
  });
});

describe("skeleton delay", () => {
  it("is the short duration, in milliseconds", () => {
    expect(skeletonDelayMs).toBe(duration.fast * 1000);
  });
});

describe("motionFor", () => {
  it("moves and fades in when motion is allowed", () => {
    const variants = motionFor(false);
    expect(variants.hidden).toEqual({ opacity: 0, y: 8 });
    expect(variants.shown).toMatchObject({
      opacity: 1,
      y: 0,
      transition: { duration: duration.base, ease: easeOut, delay: 0 },
    });
  });

  it("only fades, quickly, when motion is reduced", () => {
    const variants = motionFor(true);
    expect(variants.hidden).toEqual({ opacity: 0 });
    expect(variants.shown).toEqual({
      opacity: 1,
      transition: { duration: duration.fast, delay: 0 },
    });
  });
});

describe("motionFor with a delay", () => {
  it("waits before entering, in both modes", () => {
    expect(motionFor(false, 0.1).shown).toMatchObject({ transition: { delay: 0.1 } });
    expect(motionFor(true, 0.1).shown).toMatchObject({ transition: { delay: 0.1 } });
  });

  it("has no delay by default", () => {
    expect(motionFor(false).shown).toMatchObject({ transition: { delay: 0 } });
  });
});

describe("fadeFor", () => {
  it("only fades, never moves", () => {
    for (const reduced of [false, true]) {
      const variants = fadeFor(reduced, 0.05);
      expect(variants.hidden).toEqual({ opacity: 0 });
      expect(variants.shown).toMatchObject({ opacity: 1, transition: { delay: 0.05 } });
      expect(JSON.stringify(variants)).not.toMatch(/"(x|y|scale)"/);
    }
  });

  it("is quicker when motion is reduced", () => {
    expect(fadeFor(false).shown).toMatchObject({ transition: { duration: duration.base } });
    expect(fadeFor(true).shown).toMatchObject({ transition: { duration: duration.fast } });
  });
});

describe("reduced-motion hook", () => {
  it("comes from the motion package", () => {
    expect(typeof useReducedMotion).toBe("function");
  });
});
