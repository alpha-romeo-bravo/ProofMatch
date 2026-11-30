import { Button } from "@/components/ui/button";

/**
 * Shown next to the claims when the proof sheet's code could not be fetched.
 * Everything else on the page stays as it was.
 */
export function SheetLoadFailed({ onRetry }: { onRetry: () => void }) {
  return (
    <div role="alert" className="flex flex-col items-start gap-3 py-2">
      <p className="text-sm text-danger">
        Couldn&apos;t load the source. Check your connection, then try again.
      </p>
      <Button type="button" variant="outline" onClick={onRetry}>
        Try again
      </Button>
    </div>
  );
}
