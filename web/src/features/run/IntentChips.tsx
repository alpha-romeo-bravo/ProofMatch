import { Badge } from "@/components/ui/badge";
import type { IntentChip } from "@/lib/api/types";

/** What we understood from the request, as read-only chips. */
export function IntentChips({ chips }: { chips: readonly IntentChip[] }) {
  if (chips.length === 0) return null;
  return (
    <ul aria-label="What we understood" className="flex flex-wrap gap-2">
      {chips.map((chip) => (
        <li key={chip.field} className="animate-fade">
          <Badge>
            <span className="sr-only">{chip.label}: </span>
            {chip.value}
          </Badge>
        </li>
      ))}
    </ul>
  );
}
