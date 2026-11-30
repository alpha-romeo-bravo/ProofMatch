// How much script a first visit downloads, measured in the browser against a
// production build. Development servers send unminified code, so only the
// container projects run this.
import { expect, test, type Page } from "@playwright/test";
import { ask, claimButtons, expectResults, offerCards, proofSheet } from "./support/runStates";

/**
 * The most compressed script, in bytes, a first visit may download: what the
 * production build measured (149.2 kB and 209.5 kB), and about 15 % more.
 */
const BUDGET_BYTES = {
  home: 176_000,
  run: 247_000,
};

type Scripts = { files: number; encoded: number; transferred: number };

/** The scripts the page has fetched so far, counted once each. */
async function scriptsLoaded(page: Page): Promise<Scripts> {
  return page.evaluate(() => {
    const seen = new Map<string, PerformanceResourceTiming>();
    for (const entry of performance.getEntriesByType("resource") as PerformanceResourceTiming[]) {
      if (new URL(entry.name).pathname.endsWith(".js")) seen.set(entry.name, entry);
    }
    const entries = [...seen.values()];
    return {
      files: entries.length,
      encoded: entries.reduce((sum, entry) => sum + entry.encodedBodySize, 0),
      transferred: entries.reduce((sum, entry) => sum + entry.transferSize, 0),
    };
  });
}

const kilobytes = (bytes: number) => `${(bytes / 1024).toFixed(1)} kB`;

test.describe("script size of a first visit", () => {
  test.beforeEach(({}, testInfo) => {
    test.skip(!testInfo.project.name.startsWith("container"), "needs a production build");
  });

  test("the ask page", async ({ browser }, testInfo) => {
    const context = await browser.newContext({ baseURL: testInfo.project.use.baseURL });
    const page = await context.newPage();
    await page.goto("/", { waitUntil: "networkidle" });
    const scripts = await scriptsLoaded(page);
    console.log(
      `[${testInfo.project.name}] ask page: ${scripts.files} files, ${kilobytes(scripts.encoded)} compressed, ${kilobytes(scripts.transferred)} transferred`,
    );
    expect(scripts.encoded).toBeLessThan(BUDGET_BYTES.home);
    await context.close();
  });

  test("a finished run, and the proof sheet it opens later", async ({ browser }, testInfo) => {
    const baseURL = testInfo.project.use.baseURL;
    const maker = await browser.newContext({ baseURL });
    const creating = await maker.newPage();
    await ask(creating);
    await expectResults(creating);
    const runUrl = creating.url();
    const session = await maker.storageState();
    await maker.close();

    // A fresh browser with the same session, so nothing comes from a cache.
    const context = await browser.newContext({ baseURL, storageState: session });
    const page = await context.newPage();
    await page.goto(runUrl);
    await expectResults(page);
    await page.waitForTimeout(500);
    const scripts = await scriptsLoaded(page);
    console.log(
      `[${testInfo.project.name}] run page: ${scripts.files} files, ${kilobytes(scripts.encoded)} compressed, ${kilobytes(scripts.transferred)} transferred`,
    );
    expect(scripts.encoded).toBeLessThan(BUDGET_BYTES.run);

    // The sheet's code comes only when a claim is opened.
    await claimButtons(offerCards(page).first(), "term").first().click();
    await expect(proofSheet(page).locator("mark")).toBeVisible();
    const withSheet = await scriptsLoaded(page);
    console.log(
      `[${testInfo.project.name}] proof sheet adds: ${withSheet.files - scripts.files} files, ${kilobytes(withSheet.encoded - scripts.encoded)} compressed`,
    );
    await context.close();
  });
});
