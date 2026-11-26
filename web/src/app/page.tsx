import { AskForm } from "@/features/ask/AskForm";

export default function Home() {
  return (
    <main id="main" className="mx-auto flex w-full max-w-3xl flex-1 flex-col gap-8 px-4 py-10">
      <div className="flex flex-col gap-2">
        <h1 className="font-display text-3xl leading-display text-ink sm:text-4xl">
          Loan offers you can check.
        </h1>
        <p className="text-xl text-muted">Tell us what you need.</p>
      </div>
      <AskForm />
    </main>
  );
}
