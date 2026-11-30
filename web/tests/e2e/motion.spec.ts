// What moves on the run page, and what must not. The layout may not jump while
// a run fills in, and a person who asked for less motion sees nothing move.
import { expect, test, type Page, type Route } from "@playwright/test";

const MESSAGE =
  "I want $8,000 to pay off two cards. I make about 4k a month, I'm employed full time, credit is fair, I live in Texas.";

/** The most the page may shift while a whole run arrives. */
const MAX_LAYOUT_SHIFT = 0.1;

const RUN = "[0-9a-f-]{36}";
const SNAPSHOT_URL = new RegExp(`/api/runs/${RUN}$`);
const EVENTS_URL = new RegExp(`/api/runs/${RUN}/events(\\?.*)?$`);

type Snapshot = {
  events: { type: string; data: Record<string, unknown> }[];
  [key: string]: unknown;
};

const offerCards = (page: Page) =>
  page.getByRole("list", { name: "Ranked offers" }).getByRole("article");

async function ask(page: Page) {
  await page.goto("/");
  await page.getByLabel("What do you need?").fill(MESSAGE);
  await page.getByRole("button", { name: "Find offers" }).click();
  await expect(page).toHaveURL(/\/runs\/[0-9a-f-]{36}$/);
}

/** Adds up the layout shifts the browser reports, ignoring those right after input. */
async function measureLayoutShift(page: Page) {
  await page.addInitScript(() => {
    const sink = { total: 0 };
    Object.assign(window, { __shift: sink });
    new PerformanceObserver((list) => {
      for (const entry of list.getEntries()) {
        const shift = entry as PerformanceEntry & { value: number; hadRecentInput: boolean };
        if (!shift.hadRecentInput) sink.total += shift.value;
      }
    }).observe({ type: "layout-shift", buffered: true });
  });
}

const layoutShift = (page: Page) =>
  page.evaluate(() => (window as unknown as { __shift: { total: number } }).__shift.total);

/** Waits until every offer shows its checked statements, the last thing to arrive. */
async function waitForWholeRun(page: Page) {
  await expect(offerCards(page)).toHaveCount(3, { timeout: 30_000 });
  for (let index = 0; index < 3; index += 1) {
    await expect(
      offerCards(page).nth(index).locator('[data-claim-kind="term"]').first(),
    ).toBeVisible({ timeout: 30_000 });
  }
  await expect(page.getByText("6 of 6 lenders replied")).toBeVisible();
  // Late arrivals would still count, so give them a moment.
  await page.waitForTimeout(800);
}

// Polls of a run still in flight when a test ends are dropped, not failed.
test.afterEach(async ({ page }) => {
  await page.unrouteAll({ behavior: "ignoreErrors" });
});

// The first visit to a route compiles it in development, which can finish a
// run before the page renders and compile work shifts nothing but time.
test.beforeAll(async ({ browser }, testInfo) => {
  test.setTimeout(120_000);
  const context = await browser.newContext({ baseURL: testInfo.project.use.baseURL });
  const page = await context.newPage();
  await ask(page);
  await waitForWholeRun(page);
  await context.close();
});

test.describe("layout shift", () => {
  test("a whole run, from the ask page to the checked offers, stays under the limit", async ({
    page,
  }, testInfo) => {
    await measureLayoutShift(page);
    await ask(page);
    await waitForWholeRun(page);

    const total = await layoutShift(page);
    console.log(`[${testInfo.project.name}] layout shift, whole run: ${total.toFixed(4)}`);
    expect(total).toBeLessThan(MAX_LAYOUT_SHIFT);
  });

  test("a run that ends reduced adds its banner without a jump", async ({ page }, testInfo) => {
    await page.route(EVENTS_URL, (route) => route.fulfill({ status: 500, body: "" }));
    // The offers come first and the end of the run, with what was reduced, two polls later.
    let polls = 0;
    await page.route(SNAPSHOT_URL, async (route: Route) => {
      const response = await route.fetch();
      const snapshot = (await response.json()) as Snapshot;
      const atEnd = snapshot.events.findIndex((event) => event.type === "run.completed");
      polls += 1;
      const events =
        atEnd >= 0 && polls <= 2
          ? snapshot.events.slice(
              0,
              snapshot.events.findIndex((e) => e.type === "offers.ranked") + 1,
            )
          : snapshot.events.map((event) =>
              event.type === "run.completed"
                ? { ...event, data: { ...event.data, degraded_reasons: ["partner_unavailable"] } }
                : event,
            );
      await route.fulfill({ response, json: { ...snapshot, events } });
    });
    await measureLayoutShift(page);
    await ask(page);
    await expect(page.locator("[data-state=degraded]")).toBeVisible({ timeout: 30_000 });
    await expect(offerCards(page)).toHaveCount(3);
    await page.waitForTimeout(800);

    const total = await layoutShift(page);
    console.log(`[${testInfo.project.name}] layout shift, reduced run: ${total.toFixed(4)}`);
    expect(total).toBeLessThan(MAX_LAYOUT_SHIFT);
  });

  test.describe("at phone width", () => {
    test.use({ viewport: { width: 360, height: 800 } });

    test("a whole run stays under the limit", async ({ page }, testInfo) => {
      await measureLayoutShift(page);
      await ask(page);
      await waitForWholeRun(page);

      const total = await layoutShift(page);
      console.log(`[${testInfo.project.name}] layout shift, phone: ${total.toFixed(4)}`);
      expect(total).toBeLessThan(MAX_LAYOUT_SHIFT);
    });
  });
});

/**
 * Watches every frame for anything that moves or scales. Reports the first
 * thing it saw: an element with a transform, or an animation of one.
 */
async function watchMovement(page: Page) {
  await page.addInitScript(() => {
    const seen: string[] = [];
    Object.assign(window, { __moved: seen });
    const moves = (transform: string) =>
      transform !== "none" && !/^matrix\(1, 0, 0, 1, 0, 0\)$/.test(transform);
    const sample = () => {
      for (const element of document.querySelectorAll("main li, main article")) {
        const transform = getComputedStyle(element).transform;
        if (moves(transform)) seen.push(`transform ${transform}`);
      }
      for (const animation of document.getAnimations()) {
        const effect = animation.effect as KeyframeEffect | null;
        const keyframes = effect?.getKeyframes?.() ?? [];
        if (
          keyframes.some(
            (frame) => "transform" in frame || "translate" in frame || "scale" in frame,
          )
        ) {
          seen.push(
            "animation of a transform " +
              JSON.stringify(keyframes) +
              " " +
              ((effect as KeyframeEffect).target as Element)?.outerHTML.slice(0, 120),
          );
        }
      }
      requestAnimationFrame(sample);
    };
    requestAnimationFrame(sample);
  });
}

/**
 * Watches the offers' own entrance. The layout animation only moves a card; it
 * never changes its opacity, so a card that is part way to fully shown can only
 * be one that is rising in. `apart` counts frames in which two cards were at
 * different points of it, which is the stagger.
 */
async function watchOfferEntry(page: Page) {
  await page.addInitScript(() => {
    const entry = { dimmed: 0, apart: 0 };
    Object.assign(window, { __entry: entry });
    const sample = () => {
      const opacities = [...document.querySelectorAll('ol[aria-label="Ranked offers"] > li')].map(
        (item) => Number(getComputedStyle(item).opacity),
      );
      if (opacities.some((opacity) => opacity < 1)) entry.dimmed += 1;
      if (new Set(opacities).size > 1) entry.apart += 1;
      requestAnimationFrame(sample);
    };
    requestAnimationFrame(sample);
  });
}

const entered = (page: Page) =>
  page.evaluate(
    () => (window as unknown as { __entry: { dimmed: number; apart: number } }).__entry,
  );

const moved = (page: Page) =>
  page.evaluate(() => (window as unknown as { __moved: string[] }).__moved);
const runningAnimations = (page: Page) =>
  page.evaluate(() => document.getAnimations().filter((a) => a.playState === "running").length);

test.describe("reduced motion", () => {
  test.describe("asked for", () => {
    test.use({ reducedMotion: "reduce" });

    test("nothing moves while a run arrives, and nothing is still animating after", async ({
      page,
    }) => {
      await watchMovement(page);
      await ask(page);
      await waitForWholeRun(page);

      expect(await moved(page)).toEqual([]);
      await expect.poll(() => runningAnimations(page)).toBe(0);
    });
  });

  test.describe("not asked for", () => {
    test.use({ reducedMotion: "no-preference" });

    test("the movement watch can tell when something moves", async ({ page }) => {
      await watchMovement(page);
      await ask(page);
      await waitForWholeRun(page);

      expect((await moved(page)).length).toBeGreaterThan(0);
    });

    test("offers that arrive rise in one after another", async ({ page }) => {
      await watchOfferEntry(page);
      await ask(page);
      await waitForWholeRun(page);

      const { dimmed, apart } = await entered(page);
      expect(dimmed).toBeGreaterThan(0);
      expect(apart).toBeGreaterThan(0);
    });

    test("offers that were there when the page opened do not move in", async ({ page }) => {
      await ask(page);
      await waitForWholeRun(page);

      await watchOfferEntry(page);
      await page.reload();
      await expect(offerCards(page)).toHaveCount(3);
      await page.waitForTimeout(800);

      expect(await entered(page)).toEqual({ dimmed: 0, apart: 0 });
    });
  });
});
