"use client";

import { useEffect, useRef, useState, useSyncExternalStore, type RefObject } from "react";
import { AnimatePresence, motion, useDragControls, useReducedMotion } from "motion/react";
import type { PanInfo } from "motion/react";
import { Dialog } from "radix-ui";
import { Button } from "@/components/ui/button";
import { duration, easeOut, springSheet } from "@/lib/motion";
import type { VerifiedClaimOut } from "@/lib/api/types";
import { ProofSource } from "./ProofSource";
import { proofCopy } from "./proofCopy";
import { useEvidence } from "./useEvidence";

/** The width from which the sheet comes in from the side. */
const WIDE_QUERY = "(min-width: 768px)";

/** Dragged past this share of its height, a bottom sheet closes. */
const CLOSE_SHARE = 0.3;

/** A downward flick faster than this, in pixels a second, closes a bottom sheet. */
const CLOSE_VELOCITY = 500;

/** How long evidence may take before a placeholder shows. */
const SKELETON_DELAY_MS = 150;

function useWide(): boolean {
  return useSyncExternalStore(
    (notify) => {
      const query = window.matchMedia(WIDE_QUERY);
      query.addEventListener("change", notify);
      return () => query.removeEventListener("change", notify);
    },
    () => window.matchMedia(WIDE_QUERY).matches,
    () => false,
  );
}

function Placeholder() {
  return (
    <div className="flex flex-col gap-2" data-proof-placeholder>
      <p role="status" className="sr-only">
        Loading source…
      </p>
      <div
        aria-hidden="true"
        className="h-4 w-1/3 rounded-control bg-line motion-safe:animate-pulse"
      />
      <div
        aria-hidden="true"
        className="h-4 w-full rounded-control bg-line motion-safe:animate-pulse"
      />
      <div
        aria-hidden="true"
        className="h-4 w-4/5 rounded-control bg-line motion-safe:animate-pulse"
      />
    </div>
  );
}

function ProofBody({ runId, claim }: { runId: string; claim: VerifiedClaimOut }) {
  const { view, retry } = useEvidence(runId, claim.claim_id);
  const [late, setLate] = useState(false);

  useEffect(() => {
    if (view.kind !== "loading") return;
    const timer = window.setTimeout(() => setLate(true), SKELETON_DELAY_MS);
    return () => window.clearTimeout(timer);
  }, [view.kind]);

  if (view.kind === "loading") return late ? <Placeholder /> : null;
  if (view.kind === "gone") {
    return <p className="text-sm text-muted">This source is no longer available.</p>;
  }
  if (view.kind === "failed") {
    return (
      <div className="flex flex-col items-start gap-3">
        <p className="text-sm text-danger">Couldn&apos;t load the source.</p>
        <Button type="button" variant="outline" onClick={retry}>
          Try again
        </Button>
      </div>
    );
  }

  const copy = proofCopy(view.evidence.kind);
  return (
    <>
      <ProofSource evidence={view.evidence} />
      <section className="flex flex-col gap-1">
        <h3 className="text-sm text-muted">How this was checked</h3>
        <p className="text-base text-ink">{copy.checked}</p>
      </section>
      <section className="flex flex-col gap-1">
        <h3 className="text-sm text-muted">What this check can&apos;t tell you</h3>
        <p className="text-base text-ink">{copy.limits}</p>
      </section>
    </>
  );
}

/**
 * The proof behind one claim, in a sheet: from the right on a wide screen, from
 * the bottom on a narrow one. It stays mounted while it closes so the exit can
 * play; the claim shown is the caller's to keep until then.
 */
export default function ProofSheet({
  open,
  runId,
  claim,
  onClose,
  returnFocusTo,
}: {
  open: boolean;
  runId: string;
  claim: VerifiedClaimOut;
  onClose: () => void;
  returnFocusTo: RefObject<HTMLElement | null>;
}) {
  const wide = useWide();
  const reduced = useReducedMotion() === true;
  const controls = useDragControls();
  const sheetRef = useRef<HTMLDivElement>(null);
  const draggable = !wide && !reduced;

  const hidden = reduced ? { opacity: 0 } : wide ? { x: "100%" } : { y: "100%" };
  const shown = reduced ? { opacity: 1 } : wide ? { x: 0 } : { y: 0 };
  const transition = reduced ? { duration: duration.fast } : springSheet;

  function onDragEnd(_event: PointerEvent | MouseEvent | TouchEvent, info: PanInfo) {
    const height = sheetRef.current?.offsetHeight ?? 0;
    if (info.offset.y > height * CLOSE_SHARE || info.velocity.y > CLOSE_VELOCITY) onClose();
  }

  const placement = wide
    ? "inset-y-0 right-0 w-[min(28rem,calc(100vw-2rem))] rounded-l-sheet"
    : "inset-x-0 bottom-0 max-h-[85dvh] rounded-t-sheet";

  return (
    <Dialog.Root open={open} onOpenChange={(next) => (next ? undefined : onClose())}>
      <AnimatePresence>
        {open ? (
          <Dialog.Portal forceMount>
            <Dialog.Overlay asChild forceMount>
              <motion.div
                className="fixed inset-0 z-40 bg-ink/40"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: reduced ? duration.fast : duration.base, ease: easeOut }}
              />
            </Dialog.Overlay>
            <Dialog.Content
              asChild
              forceMount
              aria-describedby={undefined}
              onOpenAutoFocus={(event) => {
                event.preventDefault();
                sheetRef.current?.focus();
              }}
              onCloseAutoFocus={(event) => {
                event.preventDefault();
                returnFocusTo.current?.focus();
              }}
            >
              <motion.div
                ref={sheetRef}
                className={`fixed z-50 flex flex-col bg-surface shadow-float outline-none ${placement}`}
                initial={hidden}
                animate={shown}
                exit={hidden}
                transition={transition}
                drag={draggable ? "y" : false}
                dragControls={controls}
                dragListener={false}
                dragConstraints={{ top: 0 }}
                dragElastic={{ top: 0, bottom: 0 }}
                dragSnapToOrigin
                onDragEnd={onDragEnd}
              >
                <div
                  className={`shrink-0 ${draggable ? "touch-none" : ""}`}
                  onPointerDown={draggable ? (event) => controls.start(event) : undefined}
                >
                  {wide ? null : (
                    <div data-proof-handle className="flex justify-center pt-3">
                      <span aria-hidden="true" className="h-1 w-10 rounded-full bg-control" />
                    </div>
                  )}
                  <Dialog.Title className="px-5 pt-4 pb-3 text-xl font-medium break-words text-ink">
                    {claim.text}
                  </Dialog.Title>
                </div>

                <div
                  role="region"
                  aria-label="Source and checks"
                  tabIndex={0}
                  className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto overscroll-contain px-5 pb-4"
                >
                  <ProofBody key={claim.claim_id} runId={runId} claim={claim} />
                </div>

                <div className="shrink-0 border-t border-line px-5 py-3">
                  <Dialog.Close asChild>
                    <Button type="button" variant="outline" className="w-full md:w-auto">
                      Close
                    </Button>
                  </Dialog.Close>
                </div>
              </motion.div>
            </Dialog.Content>
          </Dialog.Portal>
        ) : null}
      </AnimatePresence>
    </Dialog.Root>
  );
}
