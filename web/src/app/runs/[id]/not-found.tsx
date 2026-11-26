import { NextStep } from "@/components/NextStep";

export default function RunNotFound() {
  return (
    <NextStep title="We can't find that search" actionLabel="Start a new search">
      Searches are private to the browser that started them, and they are removed after a while.
      Start a new search to see offers.
    </NextStep>
  );
}
