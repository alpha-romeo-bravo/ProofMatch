import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ConnectionStatus } from "@/features/run/ConnectionStatus";
import { DegradedBanner } from "@/features/run/DegradedBanner";
import { ErrorPanel } from "@/features/run/ErrorPanel";

describe("ErrorPanel", () => {
  const html = (requestId?: string | null) =>
    renderToStaticMarkup(
      createElement(
        ErrorPanel,
        { sentence: "Try again in a moment.", requestId } as Parameters<typeof ErrorPanel>[0],
        createElement("button", null, "Try again"),
      ),
    );

  it("says what happened, what to do, and offers the action", () => {
    const markup = html();
    expect(markup).toContain('role="alert"');
    expect(markup).toContain("Something went wrong");
    expect(markup).toContain("Try again in a moment.");
    expect(markup).toContain("<button>Try again</button>");
  });

  it("shows the request id in the monospace font when one is known", () => {
    expect(html("req-123")).toContain('Request id: <code class="font-mono">req-123</code>');
  });

  it("shows no request id line when none is known", () => {
    expect(html(null)).not.toContain("Request id");
    expect(html(undefined)).not.toContain("Request id");
  });

  it("uses the danger tint and an icon, not colour alone", () => {
    const markup = html();
    expect(markup).toContain("bg-danger-tint");
    expect(markup).toContain("<svg");
  });
});

describe("DegradedBanner", () => {
  it("shows each line with the caution tint and an icon", () => {
    const markup = renderToStaticMarkup(
      createElement(DegradedBanner, { lines: ["First line.", "Second line."] }),
    );
    expect(markup).toContain("bg-caution-tint");
    expect(markup).toContain("text-caution");
    expect(markup).toContain("<svg");
    expect(markup).toContain("First line.");
    expect(markup).toContain("Second line.");
  });

  it("shows nothing without lines", () => {
    expect(renderToStaticMarkup(createElement(DegradedBanner, { lines: [] }))).toBe("");
  });
});

describe("ConnectionStatus", () => {
  const html = (link: Parameters<typeof ConnectionStatus>[0]["link"]) =>
    renderToStaticMarkup(createElement(ConnectionStatus, { link }));

  it("is one polite status region that is always on the page", () => {
    for (const kind of ["live", "offline", "reconnecting"] as const) {
      const markup = html({ kind });
      expect(markup).toContain('role="status"');
      expect(markup).toContain('aria-live="polite"');
    }
  });

  it("is hidden from sight but not from the region while nothing is wrong", () => {
    expect(html({ kind: "live" })).toContain("sr-only");
  });

  it("shows the offline words quietly", () => {
    const markup = html({ kind: "offline" });
    expect(markup).toContain(
      "You&#x27;re offline. We&#x27;ll keep what&#x27;s here and reconnect.",
    );
    expect(markup).toContain("text-muted");
    expect(html({ kind: "reconnecting" })).toContain("Reconnecting…");
  });
});
