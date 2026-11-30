import { Badge } from "@/components/ui/badge";
import type { IntentChip } from "@/lib/api/types";
import { staggerDelay } from "@/lib/motion";

/** What we understood from the request, as read-only chips. */
export function IntentChips({ chips }: { chips: readonly IntentChip[] }) {
  if (chips.length === 0) return null;
  return (
    <ul aria-label="What we understood" className="flex flex-wrap gap-2">
      {chips.map((chip, index) => (
        <li
          key={chip.field}
          className="animate-fade"
          style={{ animationDelay: `${staggerDelay(index)}s` }}
        >
          <Badge>
            <span className="sr-only">{chip.label}: </span>
            {chip.value}
          </Badge>
        </li>
      ))}
    </ul>
  );
}
