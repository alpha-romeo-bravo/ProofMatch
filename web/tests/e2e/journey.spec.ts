import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Locator, type Page } from "@playwright/test";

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
  const names = await offerCards(page).getByRole("heading", { level: 2 }).allTextContents();
  for (const name of names) {
    expect(PARTNER_NAMES.some((partner) => name.includes(partner))).toBe(true);
  }
}

const MESSAGE_WITHOUT_STATE =
  "I want $8,000 to pay off two cards. I make about 4k a month, I'm employed full time, credit is fair, call me on 555-123-4567.";

const questionsHeading = (page: Page) => page.getByRole("heading", { name: "A few details first" });

/** The claim buttons of one kind inside an offer card. */
const claimButtons = (card: Locator, kind: "fact" | "term" | "rationale") =>
  card.locator(`[data-claim-kind="${kind}"] > button`);

/** The panel a claim button opens. */
async function panelOf(page: Page, button: Locator): Promise<Locator> {
  const id = await button.getAttribute("aria-controls");
  return page.locator(`[id="${id}"]`);
}

async function expectClaimsShown(page: Page) {
  const cards = offerCards(page);
  await expect(cards).toHaveCount(3);
  for (let index = 0; index < 3; index += 1) {
    const card = cards.nth(index);
    await expect(claimButtons(card, "rationale")).toHaveCount(1);
    await expect(claimButtons(card, "fact")).toHaveCount(8);
    expect(await claimButtons(card, "term").count()).toBeGreaterThanOrEqual(1);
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
  const names = await offerCards(page).getByRole("heading", { level: 2 }).allTextContents();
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

test.describe("request limits", () => {
  test("a refused search says how long to wait and sends the same message again later", async ({
    page,
  }) => {
    let calls = 0;
    await page.route("**/api/runs", async (route) => {
      if (route.request().method() !== "POST") return route.continue();
      calls += 1;
      if (calls > 1) return route.continue();
      return route.fulfill({
        status: 429,
        contentType: "application/problem+json",
        headers: { "retry-after": "12" },
        body: JSON.stringify({
          type: "about:blank",
          title: "Server words that must not show",
          status: 429,
          code: "rate_limited",
          request_id: "req-limited-1",
          retryable: true,
        }),
      });
    });

    await page.goto("/");
    await askBox(page).fill(MESSAGE);
    await findOffers(page).click();

    const notice = page.getByRole("alert").filter({ hasText: "going a bit fast" });
    await expect(notice).toHaveText(/You're going a bit fast\. Try again in 12 seconds\./);
    await expect(page.getByText("Server words that must not show")).toHaveCount(0);
    await expect(askBox(page)).toHaveValue(MESSAGE);

    await findOffers(page).click();
    await expect(page).toHaveURL(/\/runs\/[0-9a-f-]{36}$/);
  });
});

test.describe("claims and their sources", () => {
  test("every explained offer shows a rationale, terms and eight checked facts", async ({
    page,
  }) => {
    await ask(page);
    await expectFinishedRun(page);
    await expectClaimsShown(page);

    const first = offerCards(page).first();
    await first.getByText("Checked facts").click();
    await expect(claimButtons(first, "fact").first()).toBeVisible();
    await expect(page.getByText("Showing standard explanations.")).toHaveCount(0);
  });

  test("opening a term shows its passage with the supporting words marked", async ({
    page,
  }, testInfo) => {
    await ask(page);
    await expectFinishedRun(page);
    await expectClaimsShown(page);

    const button = claimButtons(offerCards(page).first(), "term").first();
    await expect(button).toHaveAttribute("aria-expanded", "false");
    await button.click();
    await expect(button).toHaveAttribute("aria-expanded", "true");

    const panel = await panelOf(page, button);
    const mark = panel.locator("mark");
    await expect(mark).toBeVisible();
    const marked = (await mark.textContent()) ?? "";
    expect(marked.length).toBeGreaterThan(0);
    const passage = (await panel.locator("p.font-mono").textContent()) ?? "";
    expect(passage).toContain(marked);
    await expect(panel.getByText(/· version \d+/)).toBeVisible();

    await page.screenshot({ path: testInfo.outputPath("evidence-open.png"), fullPage: true });
  });

  test("opening a fact shows the field and its value, and only one source is open", async ({
    page,
  }) => {
    await ask(page);
    await expectFinishedRun(page);
    await expectClaimsShown(page);

    const card = offerCards(page).first();
    await card.getByText("Checked facts").click();
    const apr = claimButtons(card, "fact").filter({ hasText: "The APR is" });
    await apr.click();
    const panel = await panelOf(page, apr);
    await expect(panel.getByText("APR", { exact: true })).toBeVisible();
    const shown = (await apr.textContent()) ?? "";
    const value = /The APR is ([\d.]+%)/.exec(shown)?.[1];
    expect(value).toBeDefined();
    await expect(panel.getByText(value!, { exact: true })).toBeVisible();

    const term = claimButtons(card, "term").first();
    await term.click();
    await expect(term).toHaveAttribute("aria-expanded", "true");
    await expect(apr).toHaveAttribute("aria-expanded", "false");
    await expect(card.locator("[aria-expanded=true]")).toHaveCount(1);
  });

  test("opening the rationale shows the ranking components as percentages", async ({ page }) => {
    await ask(page);
    await expectFinishedRun(page);
    await expectClaimsShown(page);

    const rationale = claimButtons(offerCards(page).first(), "rationale");
    await rationale.click();
    const panel = await panelOf(page, rationale);
    await expect(panel.getByText("Cost", { exact: true })).toBeVisible();
    await expect(panel.getByText(/^\d{1,3}%$/).first()).toBeVisible();
  });

  test("a source that fails can be retried and one that is gone says so", async ({ page }) => {
    await ask(page);
    await expectFinishedRun(page);
    await expectClaimsShown(page);

    // Development renders twice and so asks twice: the answer follows the mode, not the call.
    let mode: "fail" | "gone" | "pass" = "fail";
    await page.route("**/claims/*/evidence", async (route) => {
      if (mode === "fail") return route.fulfill({ status: 500, body: "" });
      if (mode === "gone") return route.fulfill({ status: 404, body: "" });
      return route.continue();
    });

    const button = claimButtons(offerCards(page).first(), "term").first();
    await button.click();
    await expect(page.getByText("Couldn't load the source.")).toBeVisible();
    mode = "gone";
    await page.getByRole("button", { name: "Try again" }).click();
    await expect(page.getByText("This source is no longer available.")).toBeVisible();

    mode = "pass";
    // Closing and opening again asks once more, and this time the call goes through.
    await button.click();
    await button.click();
    await expect(page.locator("mark")).toBeVisible();
  });
});

test.describe("questions", () => {
  test("a message with no state asks, takes the answer and shows offers", async ({ page }) => {
    await ask(page, MESSAGE_WITHOUT_STATE);

    await expect(questionsHeading(page)).toBeVisible();
    await expect(page.getByLabel("Which state do you live in?")).toBeVisible();
    // The phone number was masked, and the page says so without repeating it.
    await expect(
      page.getByText("We removed a phone number before saving your request."),
    ).toBeVisible();
    await expect(page.getByText("555-123-4567")).toHaveCount(0);
    await expect(offerCards(page)).toHaveCount(0);

    // An empty answer is refused where it is, and nothing is sent.
    const answers: string[] = [];
    page.on("request", (request) => {
      if (request.url().endsWith("/answers")) answers.push(request.url());
    });
    await page.getByRole("button", { name: "Continue" }).click();
    await expect(page.getByText("Enter a two-letter state code, like TX.")).toBeVisible();
    expect(answers).toEqual([]);

    await page.getByLabel("Which state do you live in?").fill("tx");
    await page.getByRole("button", { name: "Continue" }).click();

    await expectFinishedRun(page);
    await expect(questionsHeading(page)).toHaveCount(0);
    await expectClaimsShown(page);
    expect(answers).toHaveLength(1);
  });

  test("an example from the ask page reaches its question", async ({ page }) => {
    await page.goto("/");
    await page.getByRole("button", { name: "Consolidate cards" }).click();
    await findOffers(page).click();
    await expect(page).toHaveURL(/\/runs\/[0-9a-f-]{36}$/);

    await expect(questionsHeading(page)).toBeVisible();
    await page.getByRole("radio", { name: "Employed", exact: true }).check();
    await page.getByRole("button", { name: "Continue" }).click();
    await expectFinishedRun(page);
  });

  test("answers that cannot be sent stay in the form and can be sent again", async ({ page }) => {
    await ask(page, MESSAGE_WITHOUT_STATE);
    await expect(questionsHeading(page)).toBeVisible();

    const keys: (string | undefined)[] = [];
    let calls = 0;
    await page.route("**/api/runs/*/answers", async (route) => {
      calls += 1;
      keys.push(route.request().headers()["idempotency-key"]);
      if (calls === 1) return route.fulfill({ status: 503, body: "" });
      return route.continue();
    });

    const state = page.getByLabel("Which state do you live in?");
    await state.fill("TX");
    await page.getByRole("button", { name: "Continue" }).click();
    await expect(page.getByText("Couldn't send your answers. Try again.")).toBeVisible();
    await expect(state).toHaveValue("TX");

    await page.getByRole("button", { name: "Continue" }).click();
    await expectFinishedRun(page);
    expect(keys).toHaveLength(2);
    expect(keys[0]).toBeTruthy();
    expect(keys[1]).toBe(keys[0]);
  });

  test("a run that has moved on says so", async ({ page }) => {
    await ask(page, MESSAGE_WITHOUT_STATE);
    await expect(questionsHeading(page)).toBeVisible();
    await page.route("**/api/runs/*/answers", (route) =>
      route.fulfill({
        status: 409,
        contentType: "application/problem+json",
        body: JSON.stringify({
          type: "about:blank",
          title: "Conflict",
          status: 409,
          code: "run_busy",
          request_id: "x",
        }),
      }),
    );
    await page.getByLabel("Which state do you live in?").fill("TX");
    await page.getByRole("button", { name: "Continue" }).click();
    await expect(page.getByText("This run has moved on.")).toBeVisible();
    await expect(page.getByRole("button", { name: "Reload" })).toBeVisible();
  });

  test("a refused answer is named next to its field", async ({ page }) => {
    await ask(page, MESSAGE_WITHOUT_STATE);
    await expect(questionsHeading(page)).toBeVisible();
    await page.route("**/api/runs/*/answers", (route) =>
      route.fulfill({
        status: 422,
        contentType: "application/problem+json",
        body: JSON.stringify({
          type: "about:blank",
          title: "Invalid",
          status: 422,
          code: "invalid_request",
          request_id: "x",
          errors: [{ loc: ["body", "answers", "state"], type: "value_error" }],
        }),
      }),
    );
    const state = page.getByLabel("Which state do you live in?");
    await state.fill("ZZ");
    await page.getByRole("button", { name: "Continue" }).click();
    await expect(page.getByText("Check this answer.")).toBeVisible();
    await expect(state).toHaveAttribute("aria-invalid", "true");
    await expect(state).toHaveAccessibleDescription("Check this answer.");
  });
});

test("journey: axe clean on questions and an open source", async ({ page }, testInfo) => {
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

  await ask(page, MESSAGE_WITHOUT_STATE);
  await expect(questionsHeading(page)).toBeVisible();
  expect(await blocking()).toEqual([]);
  expect(await fitsScreen()).toBe(true);

  // With an error showing, too.
  await page.getByRole("button", { name: "Continue" }).click();
  await expect(page.getByText("Enter a two-letter state code, like TX.")).toBeVisible();
  expect(await blocking()).toEqual([]);

  await page.getByLabel("Which state do you live in?").fill("TX");
  await page.getByRole("button", { name: "Continue" }).click();
  await expectFinishedRun(page);
  await expectClaimsShown(page);

  const card = offerCards(page).first();
  await card.getByText("Checked facts").click();
  expect(await blocking()).toEqual([]);

  await claimButtons(card, "term").first().click();
  await expect(page.locator("mark")).toBeVisible();
  expect(await blocking()).toEqual([]);
  expect(await fitsScreen()).toBe(true);
  await page.screenshot({ path: testInfo.outputPath("evidence-open.png"), fullPage: true });
});

const PENALTY_QUESTION = "Is there a penalty if I repay early?";
const CRYPTO_QUESTION = "Can I pay with crypto?";
const SIMULATION_QUESTION = "What if I pay $50 more each month?";

const questionBox = (page: Page) => page.getByPlaceholder("Ask about these offers…");
const askButton = (page: Page) => page.getByRole("button", { name: "Ask", exact: true });
const askedQuestions = (page: Page) => page.getByRole("list", { name: "Your questions" });
const busyLine = (page: Page) => page.getByText("Checking the documents…");

/** The question and its answer, found by the question's text. */
const answerTo = (page: Page, question: string) =>
  askedQuestions(page).locator(":scope > li").filter({ hasText: question });

async function askAbout(page: Page, question: string) {
  await questionBox(page).fill(question);
  await askButton(page).click();
}

/** A run with offers, opened and ready for a question. */
async function finishedRun(page: Page) {
  await ask(page);
  await expectFinishedRun(page);
  await expect(questionBox(page)).toBeVisible();
}

test.describe("questions about the offers", () => {
  test("a verified answer opens its source, a decline says so, and a reload keeps both", async ({
    page,
  }) => {
    await finishedRun(page);

    await askAbout(page, PENALTY_QUESTION);
    const answer = answerTo(page, PENALTY_QUESTION);
    const claim = answer.locator("[data-claim-kind=term] > button");
    await expect(claim).toHaveCount(1);
    await expect(questionBox(page)).toHaveValue("");

    // The claim stands under the name of the offer it is about, a name the run already shows.
    const heading = answer.locator("section > h3");
    await expect(heading).toHaveCount(1);
    const offerNames = (
      await page.getByRole("list", { name: "Ranked offers" }).getByRole("heading").allTextContents()
    ).map((text) => text.replace(/^Rank \d+: /, ""));
    expect(offerNames).toContain((await heading.textContent()) ?? "");
    await expect(answer.locator("section:has(> h3) [data-claim-kind=term] > button")).toHaveCount(
      1,
    );

    await claim.click();
    await expect(claim).toHaveAttribute("aria-expanded", "true");
    await expect(answer.locator("mark")).toBeVisible();
    expect(((await answer.locator("mark").textContent()) ?? "").length).toBeGreaterThan(0);

    await askAbout(page, CRYPTO_QUESTION);
    await expect(
      answerTo(page, CRYPTO_QUESTION).getByText("The documents don't say."),
    ).toBeVisible();
    await expect(askedQuestions(page).locator(":scope > li")).toHaveCount(2);

    await page.reload();
    await expectFinishedRun(page);
    const items = askedQuestions(page).locator(":scope > li");
    await expect(items).toHaveCount(2);
    await expect(items.nth(0)).toContainText(PENALTY_QUESTION);
    await expect(items.nth(1)).toContainText(CRYPTO_QUESTION);
    await expect(
      answerTo(page, CRYPTO_QUESTION).getByText("The documents don't say."),
    ).toBeVisible();

    // The first answer's claim still opens its source after the reload.
    await answerTo(page, PENALTY_QUESTION).locator("[data-claim-kind=term] > button").click();
    await expect(answerTo(page, PENALTY_QUESTION).locator("mark")).toBeVisible();
  });

  test("a payment simulation is a claim whose source lists the figures", async ({ page }) => {
    await finishedRun(page);
    await askAbout(page, SIMULATION_QUESTION);

    const answer = answerTo(page, SIMULATION_QUESTION);
    const claim = answer.locator("[data-claim-kind=fact] > button");
    await expect(claim).toHaveCount(1);
    await claim.click();
    const panel = answer.locator(`[id="${await claim.getAttribute("aria-controls")}"]`);
    await expect(panel.getByText("Extra each month")).toBeVisible();
    await expect(panel.getByText("Monthly payment")).toBeVisible();
    await expect(panel.getByText("Months to pay off")).toBeVisible();
    await expect(panel.getByText("Total interest")).toBeVisible();
    await expect(panel.locator("mark")).toHaveCount(0);
  });

  test("the question is shown as plain text and personal details are masked", async ({ page }) => {
    await finishedRun(page);
    await askAbout(page, "Is <b>this</b> a penalty? Call me on 555-123-4567.");

    const item = askedQuestions(page).locator(":scope > li").first();
    await expect(item).toContainText("Is <b>this</b> a penalty?");
    await expect(askedQuestions(page).locator("b")).toHaveCount(0);
    await expect(page.getByText("555-123-4567")).toHaveCount(0);
    await expect(
      page.getByText("We removed a phone number before saving your question."),
    ).toBeVisible();
  });

  test("the question box is not shown before the run has offers", async ({ page }) => {
    await ask(page, MESSAGE_WITHOUT_STATE);
    await expect(questionsHeading(page)).toBeVisible();
    await expect(questionBox(page)).toHaveCount(0);
  });

  test("a question in flight shows the busy line and cannot be sent twice", async ({ page }) => {
    await finishedRun(page);
    const posts: string[] = [];
    await page.route("**/api/runs/*/questions", async (route) => {
      if (route.request().method() !== "POST") return route.continue();
      posts.push(route.request().url());
      await new Promise((resolve) => setTimeout(resolve, 700));
      return route.continue();
    });

    await questionBox(page).fill(CRYPTO_QUESTION);
    await askButton(page).dblclick();
    await expect(busyLine(page)).toBeVisible();
    await expect(askButton(page)).toBeDisabled();
    await expect(answerTo(page, CRYPTO_QUESTION)).toBeVisible();
    await expect(busyLine(page)).toHaveCount(0);
    expect(posts).toHaveLength(1);
  });

  test("a failed question keeps its text, is retried with the same key, and new text gets a new one", async ({
    page,
  }) => {
    await finishedRun(page);
    const keys: (string | undefined)[] = [];
    let calls = 0;
    await page.route("**/api/runs/*/questions", async (route) => {
      if (route.request().method() !== "POST") return route.continue();
      calls += 1;
      keys.push(route.request().headers()["idempotency-key"]);
      if (calls === 1) return route.abort("failed");
      if (calls === 2) {
        return route.fulfill({
          status: 409,
          contentType: "application/problem+json",
          body: JSON.stringify({
            type: "about:blank",
            title: "Server words that must not show",
            detail: "Neither must these",
            status: 409,
            code: "question_busy",
            request_id: "x",
          }),
        });
      }
      return route.continue();
    });

    await askAbout(page, CRYPTO_QUESTION);
    await expect(page.getByText("Couldn't send your question. Try again.")).toBeVisible();
    await expect(questionBox(page)).toHaveValue(CRYPTO_QUESTION);

    await askButton(page).click();
    await expect(page.getByText("Your last question is still being checked.")).toBeVisible();
    await expect(page.getByText("Server words that must not show")).toHaveCount(0);
    await expect(page.getByText("Neither must these")).toHaveCount(0);
    await expect(questionBox(page)).toHaveValue(CRYPTO_QUESTION);

    await askButton(page).click();
    await expect(answerTo(page, CRYPTO_QUESTION)).toBeVisible();
    expect(keys).toHaveLength(3);
    expect(keys[0]).toBeTruthy();
    expect(keys[1]).toBe(keys[0]);
    expect(keys[2]).toBe(keys[0]);

    await askAbout(page, "Is there a late fee?");
    await expect(answerTo(page, "Is there a late fee?")).toBeVisible();
    expect(keys).toHaveLength(4);
    expect(keys[3]).toBeTruthy();
    expect(keys[3]).not.toBe(keys[0]);
  });

  test("the limit of questions is named", async ({ page }) => {
    await finishedRun(page);
    await page.route("**/api/runs/*/questions", (route) =>
      route.request().method() !== "POST"
        ? route.continue()
        : route.fulfill({
            status: 409,
            contentType: "application/problem+json",
            body: JSON.stringify({
              type: "about:blank",
              title: "Conflict",
              status: 409,
              code: "question_limit",
              request_id: "x",
            }),
          }),
    );
    await askAbout(page, CRYPTO_QUESTION);
    await expect(page.getByText("That's the limit of questions for this search.")).toBeVisible();
  });
});

test("journey: axe clean with an answer and its source open", async ({ page }, testInfo) => {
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

  await finishedRun(page);
  expect(await blocking()).toEqual([]);

  await askAbout(page, PENALTY_QUESTION);
  const answer = answerTo(page, PENALTY_QUESTION);
  await answer.locator("[data-claim-kind=term] > button").click();
  await expect(answer.locator("mark")).toBeVisible();
  expect(await blocking()).toEqual([]);
  expect(await fitsScreen()).toBe(true);

  await askAbout(page, CRYPTO_QUESTION);
  await expect(answerTo(page, CRYPTO_QUESTION).getByText("The documents don't say.")).toBeVisible();
  expect(await blocking()).toEqual([]);
  expect(await fitsScreen()).toBe(true);

  await answer.scrollIntoViewIfNeeded();
  await page.screenshot({ path: testInfo.outputPath("answer-open.png"), fullPage: true });
});
