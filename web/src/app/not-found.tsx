import { NextStep } from "@/components/NextStep";

export default function NotFound() {
  return (
    <NextStep title="We can't find that page" actionLabel="Start a new search">
      The link may be wrong or out of date. Searches are private to the browser that started them.
    </NextStep>
  );
}
