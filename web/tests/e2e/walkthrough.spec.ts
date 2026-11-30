// The whole journey with a keyboard alone, and every state of the pages at
// small widths, with axe and with targets a thumb can hit.
import { expect, test, type Locator, type Page } from "@playwright/test";
import {
  MESSAGE_WITHOUT_STATE,
  STATES,
  askBox,
  blockingViolations,
  claimButtons,
  findOffers,
  fitsWidth,
  offerCards,
  proofSheet,
  reach,
  type RunPageState,
} from "./support/runStates";

// Fading cards would otherwise produce transient contrast findings.
test.use({ reducedMotion: "reduce" });

// Polls of a run still in flight when a test ends are dropped, not failed.
test.afterEach(async ({ page }) => {
  await page.unrouteAll({ behavior: "ignoreErrors" });
});

// The first visit to a route compiles it in development, and several workers
// doing that together can fail. Visiting each route once first avoids it.
test.beforeAll(async ({ browser }, testInfo) => {
  test.setTimeout(120_000);
  const context = await browser.newContext({ baseURL: testInfo.project.use.baseURL });
  const page = await context.newPage();
  await reach(page, "results");
  await reach(page, "no match");
  await context.close();
});

/** The most key presses the walk may spend looking for one control. */
const MOST_TABS = 80;

/** Presses Tab until the control has the focus. */
async function tabTo(page: Page, control: Locator) {
  for (let presses = 0; presses <= MOST_TABS; presses += 1) {
    if (await control.evaluate((element) => element === document.activeElement)) return;
    await page.keyboard.press("Tab");
  }
  throw new Error(`Tab never reached ${control}`);
}

const holdsFocus = (element: Locator) =>
  element.evaluate((node) => node.contains(document.activeElement));

test.describe("by keyboard", () => {
  test("ask, answer the questions, open a proof, ask a follow-up and close, with no pointer", async ({
    page,
  }) => {
    test.setTimeout(90_000);

    // Ask.
    await page.goto("/");
    await tabTo(page, askBox(page));
    await page.keyboard.type(MESSAGE_WITHOUT_STATE);
    await page.keyboard.press("Tab");
    await expect(findOffers(page)).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(page).toHaveURL(/\/runs\/[0-9a-f-]{36}$/);

    // Answer the questions and reach Continue.
    await expect(page.getByRole("heading", { name: "A few details first" })).toBeVisible();
    await tabTo(page, page.getByLabel("Which state do you live in?"));
    await page.keyboard.type("TX");
    await page.keyboard.press("Tab");
    await expect(page.getByRole("button", { name: "Continue" })).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(offerCards(page)).toHaveCount(3, { timeout: 30_000 });
    const claim = claimButtons(offerCards(page).first(), "term").first();
    await expect(claim).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("button", { name: "Ask", exact: true })).toBeVisible();

    // Open the proof behind a term, then close it: the focus goes back to the term.
    await tabTo(page, claim);
    await page.keyboard.press("Enter");
    await expect(proofSheet(page).locator("mark")).toBeVisible();
    expect(await holdsFocus(proofSheet(page))).toBe(true);
    await page.keyboard.press("Escape");
    await expect(proofSheet(page)).toHaveCount(0);
    await expect(claim).toBeFocused();

    // Ask a follow-up and open the proof of its answer.
    const question = page.getByPlaceholder("Ask about these offers…");
    await tabTo(page, question);
    await page.keyboard.type("Is there a penalty if I repay early?");
    await page.keyboard.press("Tab");
    await expect(page.getByRole("button", { name: "Ask", exact: true })).toBeFocused();
    await page.keyboard.press("Enter");
    const answer = page
      .getByRole("list", { name: "Your questions" })
      .locator("[data-claim-kind=term] > button")
      .first();
    await expect(answer).toBeVisible({ timeout: 30_000 });
    await tabTo(page, answer);
    await page.keyboard.press("Space");
    await expect(proofSheet(page).locator("mark")).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(proofSheet(page)).toHaveCount(0);
    await expect(answer).toBeFocused();
  });
});

const VIEWS = [
  { name: "phone width", viewport: { width: 360, height: 800 }, deviceScaleFactor: 1 },
  // 200 % zoom of a 1280 px window is a 640 px page drawn at twice the density.
  { name: "200% zoom", viewport: { width: 640, height: 400 }, deviceScaleFactor: 2 },
] as const;

for (const view of VIEWS) {
  test.describe(view.name, () => {
    test.use({ viewport: view.viewport, deviceScaleFactor: view.deviceScaleFactor });

    for (const state of STATES) {
      test(`${state} fits the screen and passes axe`, async ({ page }) => {
        await reach(page, state);
        expect(await fitsWidth(page)).toBe(true);
        expect(await blockingViolations(page)).toEqual([]);
      });
    }
  });
}

/** Interactive elements on the page that are smaller than a fingertip. */
async function smallTargets(page: Page) {
  return page.evaluate(() => {
    const MIN = 44;
    const selector =
      'a[href], button, input:not([type="hidden"]), textarea, select, summary, [role="button"], [role="link"], [role="checkbox"], [role="radio"], [role="tab"], [tabindex]:not([tabindex="-1"])';
    const dialog = document.querySelector('[role="dialog"]');
    const root: ParentNode = dialog ?? document;
    const small: string[] = [];
    const exempt: string[] = [];
    let scanned = 0;
    for (const element of root.querySelectorAll<HTMLElement>(selector)) {
      const style = getComputedStyle(element);
      if (style.visibility === "hidden" || style.display === "none") continue;
      const box = element.getBoundingClientRect();
      // Text kept for screen readers is clipped to nothing.
      if (style.clipPath !== "none" || style.clip === "rect(0px, 0px, 0px, 0px)") continue;
      if (box.width <= 1 || box.height <= 1) continue;
      scanned += 1;
      if (box.width >= MIN && box.height >= MIN) continue;
      const name = `${element.tagName.toLowerCase()} "${(element.textContent ?? "").trim().slice(0, 30)}" ${Math.round(box.width)}x${Math.round(box.height)}`;
      // A link inside a sentence is exempt from the size rule.
      const sentence = element.closest("p, li");
      const inline =
        element.tagName === "A" &&
        sentence !== null &&
        (sentence.textContent ?? "").trim() !== (element.textContent ?? "").trim();
      (inline ? exempt : small).push(name);
    }
    return { small, exempt, scanned };
  });
}

for (const width of [360, 1280]) {
  test.describe(`targets at ${width} px`, () => {
    test.use({ viewport: { width, height: 800 } });

    for (const state of STATES) {
      test(`${state}: every control is at least 44 by 44`, async ({ page }, testInfo) => {
        await reach(page, state);
        if (state === "results") {
          // The checked facts hide more controls until they are opened.
          for (const summary of await page.locator("summary").all()) await summary.click();
          await expect(claimButtons(offerCards(page).first(), "fact").first()).toBeVisible();
        }
        if (state === "no match") {
          await page.getByRole("button", { name: "Change your state" }).click();
          await expect(page.getByLabel("Which state do you live in?")).toBeVisible();
        }
        const { small, exempt, scanned } = await smallTargets(page);
        // A scan that found nothing to measure proves nothing.
        expect(scanned).toBeGreaterThan(0);
        if (exempt.length > 0) console.log(`[${testInfo.project.name}] ${state} exempt: ${exempt}`);
        expect(small).toEqual([]);
      });
    }
  });
}

test("the skip link, once it has the focus, is at least 44 by 44", async ({ page }) => {
  await page.goto("/");
  await page.keyboard.press("Tab");
  const link = page.getByRole("link", { name: "Skip to content" });
  await expect(link).toBeFocused();
  const box = (await link.boundingBox())!;
  expect(box.width).toBeGreaterThanOrEqual(44);
  expect(box.height).toBeGreaterThanOrEqual(44);
});

/**
 * Pictures of the main states for people to look at. They are written only
 * when a path prefix is given, and never into the repository.
 */
const SHOTS = process.env.PROOFMATCH_SHOTS_PREFIX;
const SHOT_STATES: readonly RunPageState[] = ["ask", "results", "sheet", "degraded", "no match"];

for (const width of [360, 1280]) {
  test.describe(`pictures at ${width} px`, () => {
    test.skip(SHOTS === undefined, "set PROOFMATCH_SHOTS_PREFIX to write the pictures");
    test.use({ viewport: { width, height: 800 } });

    for (const state of SHOT_STATES) {
      test(state, async ({ page }) => {
        await reach(page, state);
        await page.screenshot({
          path: `${SHOTS}${state.replace(" ", "-")}-${width}.png`,
          fullPage: state !== "sheet",
        });
      });
    }
  });
}
