import { createElement, isValidElement, type ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import RunError from "@/app/runs/[id]/error";

const failure = Object.assign(new Error("secret internal detail"), { digest: "abc123" });

describe("the run page's error screen", () => {
  it("says something went wrong, in calm words, and offers a retry and a new search", () => {
    const markup = renderToStaticMarkup(
      createElement(RunError, { error: failure, reset: vi.fn() }),
    );
    expect(markup).toContain("<h1");
    expect(markup).toContain("Something went wrong");
    expect(markup).toContain("Try again");
    expect(markup).toContain("Start a new search");
  });

  it("never shows the error's own words or its digest", () => {
    const markup = renderToStaticMarkup(
      createElement(RunError, { error: failure, reset: vi.fn() }),
    );
    expect(markup).not.toContain("secret internal detail");
    expect(markup).not.toContain("abc123");
  });

  it("tries the page again through the reset it was given", () => {
    const reset = vi.fn();
    const screen = RunError({ error: failure, reset }) as ReactElement<{
      retry: ReactElement<{ onClick: () => void }>;
    }>;
    expect(isValidElement(screen.props.retry)).toBe(true);
    screen.props.retry.props.onClick();
    expect(reset).toHaveBeenCalledTimes(1);
  });
});
