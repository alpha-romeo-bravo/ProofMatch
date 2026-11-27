import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

const MESSAGE =
  "I want $8,000 to pay off two cards. I make about 4k a month, I'm employed full time, credit is fair, I live in Texas.";

/** Least gap, in milliseconds, between the first lender reply and the first offer. */
const MIN_STREAM_GAP_MS = 300;

type Marks = { firstReply?: number; firstOffer?: number };

/** The invented lenders in the seeded catalog. */
const PARTNER_NAMES = [
  "Brindlewick",
  "Saltmarrow",
  "Fernhollow",
  "Cindergale",
  "Mossquill",
  "Larkspindle",
];

const askBox = (page: Page) => page.getByLabel("What do you need?");
const findOffers = (page: Page) => page.getByRole("button", { name: "Find offers" });
const offerCards = (page: Page) =>
  page.getByRole("list", { name: "Ranked offers" }).getByRole("article");

function watchRunRequests(page: Page): string[] {
  const posts: string[] = [];
  page.on("request", (request) => {
    if (request.method() === "POST" && new URL(request.url()).pathname === "/api/runs") {
      posts.push(request.url());
    }
  });
  return posts;
}

async function ask(page: Page, message = MESSAGE) {
  await page.goto("/");
  await askBox(page).fill(message);
  await findOffers(page).click();
  await expect(page).toHaveURL(/\/runs\/[0-9a-f-]{36}$/);
}

async function expectFinishedRun(page: Page) {
  await expect(offerCards(page)).toHaveCount(3);
  await expect(page.getByText("6 of 6 lenders replied")).toBeVisible();
  await expect(page.getByText("Some lenders did not reply", { exact: false })).toHaveCount(0);
  await expect(page.getByText("did not reply.")).toHaveCount(0);
  const names = await offerCards(page).getByRole("heading").allTextContents();
  for (const name of names) {
    expect(PARTNER_NAMES.some((partner) => name.includes(partner))).toBe(true);
  }
}

// The first visit to a route compiles it in development, which can finish a
// run before the page renders. Visiting each route once keeps the timed run live.
test.beforeAll(async ({ browser }, testInfo) => {
  test.setTimeout(120_000);
  const context = await browser.newContext({ baseURL: testInfo.project.use.baseURL });
  const page = await context.newPage();
  await ask(page);
  await expectFinishedRun(page);
  await context.close();
});

test("journey: message to ranked offers streams incrementally", async ({ page }, testInfo) => {
  // Record, from inside the page, when each change reaches it.
  await page.addInitScript(() => {
    const marks: Marks = {};
    Object.assign(window, { __marks: marks });
    new MutationObserver(() => {
      const text = document.body?.textContent ?? "";
      if (marks.firstReply === undefined && text.includes("1 of 6 lenders replied")) {
        marks.firstReply = performance.now();
      }
      if (
        marks.firstOffer === undefined &&
        document.querySelector('ol[aria-label="Ranked offers"] article')
      ) {
        marks.firstOffer = performance.now();
      }
    }).observe(document, { subtree: true, childList: true, characterData: true });
  });

  await ask(page);
  await expectFinishedRun(page);
  await expect(page.getByText("Demo data").first()).toBeVisible();

  const marks = await page.evaluate(() => (window as unknown as { __marks: Marks }).__marks);
  expect(marks.firstReply, "the page never showed '1 of 6 lenders replied'").toBeDefined();
  expect(marks.firstOffer, "the page never showed an offer").toBeDefined();
  const gap = marks.firstOffer! - marks.firstReply!;
  console.log(`[${testInfo.project.name}] first reply to first offer: ${Math.round(gap)} ms`);
  expect(gap).toBeGreaterThanOrEqual(MIN_STREAM_GAP_MS);
});

test("journey: reload mid-run resumes without duplicates", async ({ page }) => {
  await ask(page);
  await expect(
    page.locator("[data-partner-dot]:not([data-partner-dot=waiting])").first(),
  ).toBeVisible();
  await page.reload();

  await expectFinishedRun(page);
  await expect(page.locator("[data-partner-dot]")).toHaveCount(6);
  await expect(page.locator("[data-partner-dot=responded]")).toHaveCount(6);
  await expect(page.locator("[data-partner-dot=failed]")).toHaveCount(0);
  const names = await offerCards(page).getByRole("heading").allTextContents();
  expect(new Set(names).size).toBe(3);
});

test("journey: no match shows reasons", async ({ page }) => {
  await page.goto("/");
  // Alaska is not offered by any lender in the seeded catalog.
  const created = await page.request.post("/api/runs", {
    headers: { "idempotency-key": crypto.randomUUID() },
    data: {
      intent: {
        amount_cents: 800_000,
        purpose: "debt_consolidation",
        credit_band: "fair",
        annual_income_cents: 4_800_000,
        employment: "employed",
        state: "AK",
      },
    },
  });
  expect(created.status()).toBe(202);
  const { run_id: runId } = (await created.json()) as { run_id: string };

  await page.goto(`/runs/${runId}`);
  await expect(page.getByRole("heading", { name: "No offers matched" })).toBeVisible();
  await expect(page.getByText("Not offered in your state")).toBeVisible();
  await expect(page.getByRole("link", { name: "Start a new search" })).toHaveAttribute("href", "/");
  await expect(page.getByText("lenders replied")).toHaveCount(0);
  await expect(page.locator("[data-partner-dot]")).toHaveCount(0);
  await expect(offerCards(page)).toHaveCount(0);
});

test("journey: keyboard only", async ({ page }) => {
  await page.goto("/");

  // The skip link and the header link come before the form.
  for (let presses = 0; presses < 6; presses += 1) {
    await page.keyboard.press("Tab");
    if (await askBox(page).evaluate((element) => element === document.activeElement)) break;
  }
  await expect(askBox(page)).toBeFocused();
  await page.keyboard.type(MESSAGE);

  await page.keyboard.press("Tab");
  await expect(findOffers(page)).toBeFocused();
  const ring = await findOffers(page).evaluate((element) => {
    const style = getComputedStyle(element);
    return {
      visible: element.matches(":focus-visible"),
      style: style.outlineStyle,
      width: style.outlineWidth,
    };
  });
  expect(ring.visible).toBe(true);
  expect(ring.style).not.toBe("none");
  expect(ring.width).not.toBe("0px");

  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/\/runs\//);
  await expectFinishedRun(page);
});

test("journey: axe clean on ask and results", async ({ page }) => {
  const blocking = async () => {
    const results = await new AxeBuilder({ page }).analyze();
    return results.violations.filter(
      (violation) => violation.impact === "serious" || violation.impact === "critical",
    );
  };
  const fitsScreen = () =>
    page.evaluate(
      () => document.documentElement.scrollWidth <= document.documentElement.clientWidth,
    );

  await page.goto("/");
  await expect(askBox(page)).toBeVisible();
  expect(await blocking()).toEqual([]);
  expect(await fitsScreen()).toBe(true);

  await ask(page);
  await expectFinishedRun(page);
  expect(await blocking()).toEqual([]);
  expect(await fitsScreen()).toBe(true);
});

test("journey: another browser context cannot open the run", async ({
  page,
  browser,
}, testInfo) => {
  await ask(page);
  const runUrl = page.url();
  await expectFinishedRun(page);

  const other = await browser.newContext({ baseURL: testInfo.project.use.baseURL });
  const stranger = await other.newPage();
  const response = await stranger.goto(runUrl);
  expect(response?.status()).toBe(404);
  await expect(stranger.getByRole("heading", { name: "We can't find that search" })).toBeVisible();
  await expect(stranger.getByRole("link", { name: "Start a new search" })).toBeVisible();
  await expect(offerCards(stranger)).toHaveCount(0);
  await other.close();
});

test.describe("one message, one run", () => {
  test("a double click sends exactly one request", async ({ page }) => {
    const posts = watchRunRequests(page);

    await page.goto("/");
    await askBox(page).fill(MESSAGE);
    await findOffers(page).dblclick();
    await expect(page).toHaveURL(/\/runs\//);
    await expectFinishedRun(page);

    expect(posts).toHaveLength(1);
  });

  test("Ctrl+Enter and a click in the same instant send one request", async ({ page }) => {
    const posts = watchRunRequests(page);

    await page.goto("/");
    await askBox(page).fill(MESSAGE);
    // Both events in one task, before React can render the disabled button.
    await page.evaluate(() => {
      const box = document.querySelector("textarea");
      const button = [...document.querySelectorAll("button")].find(
        (candidate) => candidate.textContent === "Find offers",
      );
      box?.dispatchEvent(
        new KeyboardEvent("keydown", {
          key: "Enter",
          ctrlKey: true,
          bubbles: true,
          cancelable: true,
        }),
      );
      button?.click();
    });
    await expect(page).toHaveURL(/\/runs\//);
    await expectFinishedRun(page);

    expect(posts).toHaveLength(1);
  });
});

test.describe("message length", () => {
  test("a whitespace-only message shows an error and sends nothing", async ({ page }) => {
    const posts = watchRunRequests(page);

    await page.goto("/");
    await askBox(page).fill("   \n  ");
    await findOffers(page).click();

    // Next also keeps an empty alert region for route changes, so match by text.
    await expect(page.getByRole("alert").filter({ hasText: "Write a sentence" })).toBeVisible();
    expect(posts).toEqual([]);
  });

  test("2,000 emoji are accepted and 2,001 are refused", async ({ page }) => {
    const posts = watchRunRequests(page);

    await page.goto("/");
    // Each emoji is two UTF-16 units but one character.
    const emoji = String.fromCodePoint(0x1f600);
    await askBox(page).fill(emoji.repeat(2_001));
    await expect(page.getByText("1 characters over the 2,000 limit")).toBeVisible();
    await findOffers(page).click();
    await expect(page.getByRole("alert").filter({ hasText: "Shorten your message" })).toBeVisible();
    expect(posts).toEqual([]);

    await askBox(page).fill(emoji.repeat(2_000));
    await expect(page.getByText("2,000 of 2,000 characters")).toBeVisible();
    const created = page.waitForResponse(
      (response) =>
        new URL(response.url()).pathname === "/api/runs" && response.request().method() === "POST",
    );
    await findOffers(page).click();
    expect((await created).status()).toBe(202);
    await expect(page).toHaveURL(/\/runs\//);
    expect(posts).toHaveLength(1);
  });
});
