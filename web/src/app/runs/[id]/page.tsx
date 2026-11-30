import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { NextStep } from "@/components/NextStep";
import { loadRun } from "@/features/run/loadRun";
import { RunView } from "@/features/run/RunView";

export const metadata: Metadata = {
  title: "Your offers",
  robots: { index: false },
};

export default async function RunPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const result = await loadRun(id);

  if (result.kind === "not_found") notFound();
  if (result.kind === "error") {
    return (
      <NextStep
        title="Something went wrong"
        actionLabel="Start a new search"
        requestId={result.requestId}
        retry={<Link href={`/runs/${id}`}>Try again</Link>}
      >
        We couldn&apos;t load your offers because the service did not answer in time. Try again, or
        start a new search.
      </NextStep>
    );
  }
  return <RunView runId={id} snapshot={result.snapshot} requestId={result.requestId} />;
}
