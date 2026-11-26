import Link from "next/link";

export function SiteHeader() {
  return (
    <header className="mx-auto flex w-full max-w-3xl items-center px-4 pt-2">
      <Link href="/" className="inline-flex min-h-11 items-center font-display text-xl text-ink">
        ProofMatch
      </Link>
    </header>
  );
}
