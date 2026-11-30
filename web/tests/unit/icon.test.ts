import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { Icon, iconNames } from "@/components/Icon";

describe("Icon", () => {
  it("draws the chevron with the current text colour, hidden from assistive tech", () => {
    const html = renderToStaticMarkup(createElement(Icon, { name: "chevron-down" }));
    expect(html).toContain('aria-hidden="true"');
    expect(html).toContain('viewBox="0 0 16 16"');
    expect(html).toContain('stroke="currentColor"');
    expect(html).toContain('fill="none"');
    expect(html).toContain('<path d="M4 6l4 4 4-4"');
  });

  it("takes its size and colour from the class name", () => {
    const html = renderToStaticMarkup(
      createElement(Icon, { name: "chevron-down", className: "size-4 text-muted" }),
    );
    expect(html).toContain("size-4 text-muted");
    expect(html).toContain("shrink-0");
  });

  it("draws the right-pointing chevron the same way", () => {
    const html = renderToStaticMarkup(createElement(Icon, { name: "chevron-right" }));
    expect(html).toContain('aria-hidden="true"');
    expect(html).toContain('stroke="currentColor"');
    expect(html).toContain('<path d="M6 4l4 4-4 4"');
  });

  it("draws the alert as a triangle with a mark, in the current colour", () => {
    const html = renderToStaticMarkup(createElement(Icon, { name: "alert" }));
    expect(html).toContain('aria-hidden="true"');
    expect(html).toContain('stroke="currentColor"');
    expect(html).toContain('<path d="M8 2.5l6 10.5H2z');
  });

  it("offers only icons that have a drawing", () => {
    expect(iconNames).toEqual(["chevron-down", "chevron-right", "alert"]);
    for (const name of iconNames) {
      expect(renderToStaticMarkup(createElement(Icon, { name }))).toContain("<path");
    }
  });
});
