"use client";

import { useState } from "react";
import { motion, useReducedMotion } from "motion/react";
import { Badge } from "@/components/ui/badge";
import type { IntentChip } from "@/lib/api/types";
import { fadeFor, staggerDelay } from "@/lib/motion";

/**
 * What we understood from the request, as read-only chips. Chips that arrive
 * fade in one after another; chips that were there when the page opened do not,
 * and neither do any for a person who asked for less motion.
 */
export function IntentChips({ chips }: { chips: readonly IntentChip[] }) {
  const reduced = useReducedMotion() === true;
  const [present] = useState(() => new Set(chips.map((chip) => chip.field)));
  if (chips.length === 0) return null;
  const arrivals = chips.filter((chip) => !present.has(chip.field));
  return (
    <ul aria-label="What we understood" className="flex flex-wrap gap-2">
      {chips.map((chip) => (
        <motion.li
          key={chip.field}
          variants={fadeFor(reduced, staggerDelay(arrivals.indexOf(chip)))}
          initial={reduced || present.has(chip.field) ? false : "hidden"}
          animate="shown"
        >
          <Badge>
            <span className="sr-only">{chip.label}: </span>
            {chip.value}
          </Badge>
        </motion.li>
      ))}
    </ul>
  );
}
