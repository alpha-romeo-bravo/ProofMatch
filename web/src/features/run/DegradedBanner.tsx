import { Icon } from "@/components/Icon";

/** What is reduced in a finished run, in words and with an icon: never colour alone. */
export function DegradedBanner({ lines }: { lines: readonly string[] }) {
  if (lines.length === 0) return null;
  return (
    <div
      data-state="degraded"
      className="flex items-start gap-3 rounded-control bg-caution-tint px-4 py-3 text-sm text-caution"
    >
      <Icon name="alert" className="mt-0.5 size-4" />
      <div className="flex flex-col gap-1">
        {lines.map((line) => (
          <p key={line}>{line}</p>
        ))}
      </div>
    </div>
  );
}
