import type { Transition, Variants } from "motion/react";

/**
 * Motion tokens. The durations and the easing curve equal the CSS variables in
 * `globals.css`, so a CSS transition and a Motion animation feel the same.
 */
export const duration = { fast: 0.15, base: 0.24, slow: 0.36 } as const;

export const easeOut = [0.22, 1, 0.36, 1] as const;

export const springSheet = {
  type: "spring",
  stiffness: 380,
  damping: 36,
} as const satisfies Transition;

/** Seconds between neighbours in a list that enters one after another. */
export const stagger = 0.05;

/** How many neighbours are staggered; later ones enter together with the last. */
export const staggerCap = 4;

export function staggerDelay(index: number): number {
  return Math.max(0, Math.min(index, staggerCap - 1)) * stagger;
}

/** The scale of a pressed button. The same value is `--press-scale` in `globals.css`. */
export const pressScale = 0.97;

/** How long a wait lasts before a placeholder for it shows, in milliseconds. */
export const skeletonDelayMs = duration.fast * 1000;

/**
 * Enter variants for an element: it rises and fades in, or, when the person
 * asked for reduced motion, only fades in, quickly. `delay` is in seconds.
 */
export function motionFor(reduced: boolean, delay = 0): Variants {
  if (reduced) {
    return {
      hidden: { opacity: 0 },
      shown: { opacity: 1, transition: { duration: duration.fast, delay } },
    };
  }
  return {
    hidden: { opacity: 0, y: 8 },
    shown: { opacity: 1, y: 0, transition: { duration: duration.base, ease: easeOut, delay } },
  };
}

/** Enter variants for something that only fades in, such as a chip that has just resolved. */
export function fadeFor(reduced: boolean, delay = 0): Variants {
  return {
    hidden: { opacity: 0 },
    shown: {
      opacity: 1,
      transition: { duration: reduced ? duration.fast : duration.base, ease: easeOut, delay },
    },
  };
}
