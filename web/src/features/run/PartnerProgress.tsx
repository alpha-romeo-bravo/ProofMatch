import type { PartnerProgress as PartnerOutcome } from "./runReducer";

/** Lenders asked in every search. The API does not send the count, so it is fixed here. */
export const PARTNER_COUNT = 6;

/** Dots differ in shape as well as colour: filled circle, hollow circle, diamond. */
function Dot({ state }: { state: "responded" | "failed" | "waiting" }) {
  const shape =
    state === "responded"
      ? "rounded-full bg-proof"
      : state === "failed"
        ? "rotate-45 bg-caution"
        : "rounded-full border-2 border-control";
  return <span aria-hidden="true" data-partner-dot={state} className={`block size-3 ${shape}`} />;
}

/**
 * How many lenders have answered. The line of text is the live region: it is
 * the only thing announced, once per change. A lender that did not answer is
 * named in text as well as shown with a different dot.
 */
export function PartnerProgress({
  partners,
  total = PARTNER_COUNT,
}: {
  partners: Readonly<Record<string, PartnerOutcome>>;
  total?: number;
}) {
  const known = Object.values(partners);
  const replied = known.filter((partner) => partner.outcome === "responded").length;
  const failed = known.filter((partner) => partner.outcome === "failed");
  const waiting = Math.max(total - known.length, 0);

  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center gap-3">
        <div aria-hidden="true" className="flex items-center gap-2">
          {known.map((partner) => (
            <Dot key={partner.partnerKey} state={partner.outcome} />
          ))}
          {Array.from({ length: waiting }, (_, index) => (
            <Dot key={`waiting-${index}`} state="waiting" />
          ))}
        </div>
        <p role="status" aria-live="polite" aria-atomic="true" className="text-sm text-ink">
          {replied} of {total} lenders replied
        </p>
      </div>
      {failed.length > 0 ? (
        <ul className="flex flex-col gap-1">
          {failed.map((partner) => (
            <li key={partner.partnerKey} className="text-sm text-caution">
              {partner.displayName} did not reply.
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}
