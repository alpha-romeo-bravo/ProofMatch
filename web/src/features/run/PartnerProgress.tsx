import type { ContactedPartner, PartnerProgress as PartnerOutcome } from "./runReducer";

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
 * named in text as well as shown with a different dot. The lenders asked come
 * from the API; for a run that never said, the ones heard from are the total.
 */
export function PartnerProgress({
  contacted,
  partners,
}: {
  contacted: readonly ContactedPartner[] | null;
  partners: Readonly<Record<string, PartnerOutcome>>;
}) {
  const known = Object.values(partners);
  const asked = (contacted ?? []).map((partner) => partner.partnerKey);
  const keys = [...asked, ...known.map((partner) => partner.partnerKey)].filter(
    (key, index, all) => all.indexOf(key) === index,
  );
  const total = keys.length;
  if (total === 0) return null;

  const replied = known.filter((partner) => partner.outcome === "responded").length;
  const failed = known.filter((partner) => partner.outcome === "failed");

  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center gap-3">
        <div aria-hidden="true" className="flex items-center gap-2">
          {keys.map((key) => (
            <Dot key={key} state={partners[key]?.outcome ?? "waiting"} />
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
