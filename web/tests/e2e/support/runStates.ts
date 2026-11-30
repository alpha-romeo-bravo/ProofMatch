// The states of the ask and run pages, each reached the way a person (or a
// fault) would reach it, shared by the specs that walk through all of them.
import AxeBuilder from "@axe-core/playwright";
import { expect, type Locator, type Page, type Route } from "@playwright/test";

export const MESSAGE =
  "I want $8,000 to pay off two cards. I make about 4k a month, I'm employed full time, credit is fair, I live in Texas.";
export const MESSAGE_WITHOUT_STATE =
  "I want $8,000 to pay off two cards. I make about 4k a month, I'm employed full time, credit is fair, call me on 555-123-4567.";

export const STATES = [
  "ask",
  "questions",
  "results",
  "sheet",
  "degraded",
  "no match",
  "error",
] as const;
export type RunPageState = (typeof STATES)[number];

const RUN = "[0-9a-f-]{36}";
const SNAPSHOT_URL = new RegExp(`/api/runs/${RUN}$`);
const EVENTS_URL = new RegExp(`/api/runs/${RUN}/events(\\?.*)?$`);

type Snapshot = {
  events: { type: string; data: Record<string, unknown> }[];
  [key: string]: unknown;
};

export const askBox = (page: Page) => page.getByLabel("What do you need?");
export const findOffers = (page: Page) => page.getByRole("button", { name: "Find offers" });
export const offerCards = (page: Page) =>
  page.getByRole("list", { name: "Ranked offers" }).getByRole("article");
export const claimButtons = (scope: Page | Locator, kind: "fact" | "term" | "rationale") =>
  scope.locator(`[data-claim-kind="${kind}"] > button`);
export const proofSheet = (page: Page) => page.getByRole("dialog");

export async function ask(page: Page, message = MESSAGE) {
  await page.goto("/");
  await askBox(page).fill(message);
  await findOffers(page).click();
  await expect(page).toHaveURL(/\/runs\/[0-9a-f-]{36}$/);
}

/** Waits for three offers, each with its checked statements. */
export async function expectResults(page: Page) {
  await expect(offerCards(page)).toHaveCount(3, { timeout: 30_000 });
  for (let index = 0; index < 3; index += 1) {
    await expect(claimButtons(offerCards(page).nth(index), "term").first()).toBeVisible({
      timeout: 30_000,
    });
  }
  await expect(page.getByText("6 of 6 lenders replied")).toBeVisible();
  await expect(page.getByRole("button", { name: "Ask", exact: true })).toBeVisible();
}

/** Makes the page follow the run by polling, which it does when the stream is refused. */
async function refuseStream(page: Page) {
  await page.route(EVENTS_URL, (route) => route.fulfill({ status: 500, body: "" }));
}

async function createRunWithoutMatch(page: Page): Promise<string> {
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
  return ((await created.json()) as { run_id: string }).run_id;
}

/** Brings the page to one of its states and waits until it has settled there. */
export async function reach(page: Page, state: RunPageState) {
  switch (state) {
    case "ask":
      await page.goto("/");
      await expect(askBox(page)).toBeVisible();
      return;
    case "questions":
      await ask(page, MESSAGE_WITHOUT_STATE);
      await expect(page.getByRole("heading", { name: "A few details first" })).toBeVisible();
      return;
    case "results":
      await ask(page);
      await expectResults(page);
      return;
    case "sheet":
      await ask(page);
      await expectResults(page);
      await claimButtons(offerCards(page).first(), "term").first().click();
      await expect(proofSheet(page).locator("mark")).toBeVisible();
      // The sheet's own entrance is over when it has stopped moving.
      await page.waitForTimeout(600);
      return;
    case "degraded":
      await refuseStream(page);
      await page.route(SNAPSHOT_URL, async (route: Route) => {
        try {
          const response = await route.fetch();
          const snapshot = (await response.json()) as Snapshot;
          await route.fulfill({
            response,
            json: {
              ...snapshot,
              events: snapshot.events.map((event) =>
                event.type === "run.completed"
                  ? { ...event, data: { ...event.data, degraded_reasons: ["partner_unavailable"] } }
                  : event,
              ),
            },
          });
        } catch {
          // A poll still in flight when the test ends has nobody left to answer.
        }
      });
      await ask(page);
      await expect(page.locator("[data-state=degraded]")).toBeVisible({ timeout: 30_000 });
      await expectResults(page);
      return;
    case "no match": {
      const runId = await createRunWithoutMatch(page);
      await page.goto(`/runs/${runId}`);
      await expect(page.getByRole("heading", { name: "No offers matched" })).toBeVisible();
      return;
    }
    case "error":
      await refuseStream(page);
      await page.route(SNAPSHOT_URL, (route) =>
        route.fulfill({
          status: 503,
          contentType: "application/problem+json",
          headers: { "x-request-id": "req-walk-0001" },
          body: "{}",
        }),
      );
      await ask(page);
      await expect(page.getByText("Request id: req-walk-0001")).toBeVisible({ timeout: 20_000 });
      return;
  }
}

/** Whether axe finds nothing serious or critical on the page as it is. */
export async function blockingViolations(page: Page) {
  const results = await new AxeBuilder({ page }).analyze();
  return results.violations.filter(
    (violation) => violation.impact === "serious" || violation.impact === "critical",
  );
}

export const fitsWidth = (page: Page) =>
  page.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth);
