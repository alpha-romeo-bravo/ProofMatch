// Failure drills. They need the stack started with compose.drills.yaml (one slow
// lender, a fast sweeper) and restart a service, so they run only through
// `pnpm e2e:drills`, one test at a time.
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

const MESSAGE =
  "I want $8,000 to pay off two cards. I make about 4k a month, I'm employed full time, credit is fair, I live in Texas.";
const API_READY_URL = "http://127.0.0.1:8000/readyz";
const REPO_ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const COMPOSE = ["compose", "-f", "compose.yaml", "-f", "compose.drills.yaml"];

test.describe.configure({ mode: "serial" });

const offerCards = (page: Page) =>
  page.getByRole("list", { name: "Ranked offers" }).getByRole("article");

async function expectNoBlockingViolations(page: Page) {
  const results = await new AxeBuilder({ page }).analyze();
  expect(
    results.violations.filter(
      (violation) => violation.impact === "serious" || violation.impact === "critical",
    ),
  ).toEqual([]);
}

async function ask(page: Page) {
  await page.goto("/");
  await page.getByLabel("What do you need?").fill(MESSAGE);
  await page.getByRole("button", { name: "Find offers" }).click();
  await expect(page).toHaveURL(/\/runs\/[0-9a-f-]{36}$/);
}

function compose(...args: string[]) {
  execFileSync("docker", [...COMPOSE, ...args], { cwd: REPO_ROOT, stdio: "inherit" });
}

async function waitForApi(timeoutMs: number) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(API_READY_URL, { signal: AbortSignal.timeout(2_000) });
      if (response.ok) return;
    } catch {
      // Not up yet.
    }
    await new Promise((resolve) => setTimeout(resolve, 1_000));
  }
  throw new Error(`The API was not ready at ${API_READY_URL} within ${timeoutMs} ms`);
}

test("drill: one slow lender leaves a degraded run with offers", async ({ page }) => {
  await ask(page);

  await expect(page.getByText("5 of 6 lenders replied")).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText("Cindergale did not reply.")).toBeVisible();
  // The slow lender is marked by its own dot as well as by words, and the others carry on.
  await expect(page.locator("[data-partner-dot=failed]")).toHaveCount(1);
  await expect(page.locator("[data-partner-dot=responded]")).toHaveCount(5);
  await expect(
    page.getByText("Some lenders didn't reply, so you're seeing fewer offers."),
  ).toBeVisible();
  await expect(page.locator("[data-state=degraded] svg")).toHaveCount(1);
  expect(await offerCards(page).count()).toBeGreaterThanOrEqual(1);
  await expectNoBlockingViolations(page);
});

test("drill: an API killed mid-run ends in the interrupted view", async ({ page }) => {
  test.setTimeout(240_000);
  await ask(page);
  await expect(
    page.locator("[data-partner-dot]:not([data-partner-dot=waiting])").first(),
  ).toBeVisible();

  try {
    // SIGKILL: the graceful shutdown path never gets to settle the run.
    compose("kill", "api");
  } finally {
    compose("start", "api");
  }
  await waitForApi(90_000);
  await page.reload();

  await expect(page.getByRole("alert").filter({ hasText: "Something went wrong" })).toBeVisible({
    timeout: 90_000,
  });
  await expect(
    page.getByText(
      "This search was interrupted before it finished. Start it again to see your offers.",
    ),
  ).toBeVisible();
  await expect(page.getByRole("link", { name: "Try again" })).toHaveAttribute("href", "/");
  await expect(page.getByText(/^Request id: /)).toBeVisible();
  await expectNoBlockingViolations(page);
});

test("drill @model-off: every field is asked, then offers come with standard explanations", async ({
  page,
}) => {
  test.setTimeout(120_000);
  await ask(page);

  await expect(page.getByRole("heading", { name: "A few details first" })).toBeVisible({
    timeout: 30_000,
  });
  const form = page.getByRole("form", { name: "A few details first" });
  await form.getByLabel("How much do you want to borrow?").fill("$8,000");
  await form.getByRole("radio", { name: "Pay off debt" }).check();
  await form.getByRole("radio", { name: "Fair", exact: true }).check();
  await form.getByLabel("What is your yearly income before tax?").fill("48,000");
  await form.getByRole("radio", { name: "Employed", exact: true }).check();
  await form.getByLabel("Which state do you live in?").fill("TX");
  await form.getByRole("button", { name: "Continue" }).click();

  await expect(
    page.getByText("Explanations are shorter because our checker was unavailable."),
  ).toBeVisible({
    timeout: 60_000,
  });
  await expectNoBlockingViolations(page);
  await expect(page.getByRole("heading", { name: "A few details first" })).toHaveCount(0);
  const cards = offerCards(page);
  expect(await cards.count()).toBeGreaterThanOrEqual(1);
  for (let index = 0; index < (await cards.count()); index += 1) {
    await expect(cards.nth(index).locator('[data-claim-kind="rationale"]')).toHaveCount(1);
  }

  // The model is off for follow-up questions too: the answer is a fixed sentence, not an error.
  await page
    .getByPlaceholder("Ask about these offers…")
    .fill("Is there a penalty if I repay early?");
  await page.getByRole("button", { name: "Ask", exact: true }).click();
  await expect(page.getByText("I couldn't verify an answer to that.")).toBeVisible({
    timeout: 60_000,
  });
});
