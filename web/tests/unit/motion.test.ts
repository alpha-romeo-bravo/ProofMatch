import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { useReducedMotion } from "motion/react";
import {
  duration,
  easeOut,
  motionFor,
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

describe("motionFor", () => {
  it("moves and fades in when motion is allowed", () => {
    const variants = motionFor(false);
    expect(variants.hidden).toEqual({ opacity: 0, y: 8 });
    expect(variants.shown).toMatchObject({
      opacity: 1,
      y: 0,
      transition: { duration: duration.base, ease: easeOut },
    });
  });

  it("only fades, quickly, when motion is reduced", () => {
    const variants = motionFor(true);
    expect(variants.hidden).toEqual({ opacity: 0 });
    expect(variants.shown).toEqual({ opacity: 1, transition: { duration: duration.fast } });
  });
});

describe("reduced-motion hook", () => {
  it("comes from the motion package", () => {
    expect(typeof useReducedMotion).toBe("function");
  });
});
