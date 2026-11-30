import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { SheetLoadFailed } from "@/features/proof/SheetLoadFailed";

describe("SheetLoadFailed", () => {
  const markup = renderToStaticMarkup(createElement(SheetLoadFailed, { onRetry: vi.fn() }));

  it("is announced, says what happened and what to do", () => {
    expect(markup).toContain('role="alert"');
    expect(markup).toContain("Couldn&#x27;t load the source.");
    expect(markup).toContain("Check your connection, then try again.");
  });

  it("offers a retry", () => {
    expect(markup).toContain("<button");
    expect(markup).toContain("Try again");
  });
});
