// One test for each state the run page can be in. States the stack does not
// produce on its own (a run held in one step, an extra withheld statement, a
// connection that fails) are reached by answering the page's own requests for
// a run with a changed copy of what the API sent. Everything the page shows is
// still what its code makes of those answers.
import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page, type Route } from "@playwright/test";

const MESSAGE =
  "I want $8,000 to pay off two cards. I make about 4k a month, I'm employed full time, credit is fair, I live in Texas.";
const MESSAGE_WITHOUT_STATE =
  "I want $8,000 to pay off two cards. I make about 4k a month, I'm employed full time, credit is fair, call me on 555-123-4567.";

const RUN = "[0-9a-f-]{36}";
const SNAPSHOT_URL = new RegExp(`/api/runs/${RUN}$`);
const EVENTS_URL = new RegExp(`/api/runs/${RUN}/events(\\?.*)?$`);

// Fading cards would otherwise produce transient contrast findings.
test.use({ reducedMotion: "reduce" });

type Snapshot = {
  status: string;
  events: {
    seq: number;
    type: string;
    run_id: string;
    at: string;
    data: Record<string, unknown>;
  }[];
  [key: string]: unknown;
};

const offerCards = (page: Page) =>
  page.getByRole("list", { name: "Ranked offers" }).getByRole("article");
const questionsHeading = (page: Page) => page.getByRole("heading", { name: "A few details first" });

async function ask(page: Page, message = MESSAGE) {
  await page.goto("/");
  await page.getByLabel("What do you need?").fill(message);
  await page.getByRole("button", { name: "Find offers" }).click();
  await expect(page).toHaveURL(/\/runs\/[0-9a-f-]{36}$/);
}

async function expectNoBlockingViolations(page: Page) {
  const results = await new AxeBuilder({ page }).analyze();
  expect(
    results.violations.filter(
      (violation) => violation.impact === "serious" || violation.impact === "critical",
    ),
  ).toEqual([]);
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= document.documentElement.clientWidth,
    ),
  ).toBe(true);
}

/** Makes the page follow the run by polling, which it does when the stream is refused. */
async function refuseStream(page: Page, headers: Record<string, string> = {}) {
  await page.route(EVENTS_URL, (route) => route.fulfill({ status: 500, headers, body: "" }));
}

/** Answers each poll of a run with the API's snapshot after `change` has altered it. */
async function serveChanged(page: Page, change: (snapshot: Snapshot) => Snapshot) {
  await refuseStream(page);
  await page.route(SNAPSHOT_URL, async (route: Route) => {
    const response = await route.fetch();
    const snapshot = (await response.json()) as Snapshot;
    await route.fulfill({ response, json: change(snapshot) });
  });
}

function lastSeq(snapshot: Snapshot): number {
  return Math.max(...snapshot.events.map((event) => event.seq));
}

function withBlocked(snapshot: Snapshot, quoteId: string, times: number): Snapshot {
  const template = snapshot.events[0];
  const added = Array.from({ length: times }, (_, index) => ({
    seq: lastSeq(snapshot) + 1 + index,
    type: "claim.blocked",
    run_id: template.run_id,
    at: template.at,
    data: { kind: "term", quote_id: quoteId, reason: "not_grounded" },
  }));
  return { ...snapshot, events: [...snapshot.events, ...added] };
}

function offerIds(snapshot: Snapshot): string[] {
  const ranked = snapshot.events.find((event) => event.type === "offers.ranked");
  const offers = (ranked?.data.offers ?? []) as { quote_id: string }[];
  return offers.map((offer) => offer.quote_id);
}

// Polls of a run still in flight when a test ends are dropped, not failed.
test.afterEach(async ({ page }) => {
  await page.unrouteAll({ behavior: "ignoreErrors" });
});

test.describe("first visit", () => {
  test("shows example chips that fill the box, and the privacy line", async ({ page }) => {
    await page.goto("/");
    const box = page.getByLabel("What do you need?");
    await expect(page.getByRole("button", { name: "Consolidate cards" })).toBeVisible();
    await expect(page.getByRole("button", { name: "Home repair" })).toBeVisible();
    await expect(page.getByText("No SSN or name needed · Demo data")).toBeVisible();

    await page.getByRole("button", { name: "Home repair" }).click();
    await expect(box).toHaveValue(/fix our roof/);
    await expectNoBlockingViolations(page);
  });
});

test.describe("sensitive data removed", () => {
  test("names the kind removed, never the value", async ({ page }) => {
    await ask(page, MESSAGE_WITHOUT_STATE);
    await expect(questionsHeading(page)).toBeVisible();

    await expect(
      page.getByText("We removed a phone number before saving your request."),
    ).toBeVisible();
    await expect(page.getByText("555-123-4567")).toHaveCount(0);
    expect(await page.content()).not.toContain("555-123-4567");
    await expectNoBlockingViolations(page);
  });
});

test.describe("parsing", () => {
  test("shows what was understood as chips", async ({ page }) => {
    await ask(page);
    const chips = page.getByRole("list", { name: "What we understood" });
    await expect(chips).toBeVisible();
    await expect(chips.getByRole("listitem").first()).toBeVisible();
    expect(await chips.getByRole("listitem").count()).toBeGreaterThanOrEqual(4);
    await expect(chips.getByText("$8,000")).toBeVisible();
    await expect(offerCards(page)).toHaveCount(3, { timeout: 30_000 });
    await expectNoBlockingViolations(page);
  });
});

test.describe("missing info", () => {
  test("asks inline and keeps what was typed when sending fails", async ({ page }) => {
    await ask(page, MESSAGE_WITHOUT_STATE);
    await expect(questionsHeading(page)).toBeVisible();
    await page.route("**/api/runs/*/answers", (route) => route.fulfill({ status: 503, body: "" }));

    const state = page.getByLabel("Which state do you live in?");
    await state.fill("TX");
    await page.getByRole("button", { name: "Continue" }).click();
    await expect(page.getByText("Couldn't send your answers. Try again.")).toBeVisible();
    await expect(state).toHaveValue("TX");
    await expect(questionsHeading(page)).toBeVisible();
    await expectNoBlockingViolations(page);
  });
});

test.describe("explaining", () => {
  test("shows that explanations are being checked while the offers are there", async ({ page }) => {
    await serveChanged(page, (snapshot) => {
      const at = snapshot.events.findIndex(
        (event) =>
          event.type === "run.status" &&
          ["EXPLAINING", "VERIFYING"].includes(event.data.status as string),
      );
      return { ...snapshot, events: snapshot.events.slice(0, at + 1) };
    });
    await ask(page);

    await expect(page.getByText("Checking explanations…")).toBeVisible();
    await expect(offerCards(page).first()).toBeVisible();
    await expectNoBlockingViolations(page);
  });
});

test.describe("claim removed", () => {
  test("says how many statements were removed from an offer, in the right number", async ({
    page,
  }) => {
    await serveChanged(page, (snapshot) => {
      const [first, second] = offerIds(snapshot);
      return withBlocked(withBlocked(snapshot, first, 1), second, 2);
    });
    await ask(page);

    await expect(offerCards(page)).toHaveCount(3);
    await expect(offerCards(page).nth(0)).toContainText(
      "1 statement removed: we couldn't verify it",
    );
    await expect(offerCards(page).nth(1)).toContainText(
      "2 statements removed: we couldn't verify them",
    );
    await expect(offerCards(page).nth(2)).not.toContainText("removed:");
    await expectNoBlockingViolations(page);
  });
});

test.describe("degraded", () => {
  test("a reason this version does not know gives the general line, with an icon", async ({
    page,
  }) => {
    await serveChanged(page, (snapshot) => ({
      ...snapshot,
      events: snapshot.events.map((event) =>
        event.type === "run.completed"
          ? {
              ...event,
              data: {
                ...event.data,
                status: "COMPLETED_DEGRADED",
                degraded_reasons: ["something_new"],
              },
            }
          : event,
      ),
    }));
    await ask(page);

    const banner = page.locator("[data-state=degraded]");
    await expect(banner).toContainText("Some features are reduced right now.");
    await expect(banner.locator("svg")).toHaveCount(1);
    await expect(offerCards(page)).toHaveCount(3);
    await expectNoBlockingViolations(page);
  });
});

test.describe("no match", () => {
  async function runWithoutMatch(page: Page): Promise<string> {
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
    return runId;
  }

  test("lists the reasons and changes the one detail in one step", async ({ page }) => {
    const runId = await runWithoutMatch(page);
    await expect(page.getByRole("heading", { name: "No offers matched" })).toBeVisible();
    await expect(page.getByText("Not offered in your state")).toBeVisible();
    await expectNoBlockingViolations(page);

    // From the keyboard: the button opens the answers form and the focus follows.
    await page.getByRole("button", { name: "Change your state" }).focus();
    await page.keyboard.press("Enter");
    const state = page.getByLabel("Which state do you live in?");
    await expect(state).toBeFocused();
    await expectNoBlockingViolations(page);

    await state.fill("TX");
    await page.getByRole("button", { name: "Search again" }).click();
    await expect(page).not.toHaveURL(new RegExp(runId));
    await expect(page).toHaveURL(/\/runs\/[0-9a-f-]{36}$/);
    await expect(offerCards(page)).toHaveCount(3, { timeout: 30_000 });
  });

  test("without reasons it says so and offers every detail to change", async ({ page }) => {
    await serveChanged(page, (snapshot) => ({
      ...snapshot,
      events: snapshot.events
        .filter((event) => event.type !== "offers.ranked")
        .map((event) =>
          event.type === "run.completed"
            ? { ...event, data: { ...event.data, no_match: { reason_counts: [] } } }
            : event,
        ),
    }));
    await ask(page);

    await expect(page.getByText("No lender matched these details.")).toBeVisible();
    await page.getByRole("button", { name: "Edit your details" }).click();
    for (const label of [
      "Change the amount",
      "Change the term",
      "Change your credit",
      "Change your income",
      "Change your state",
      "Change the purpose",
      "Change your work situation",
      "Change your monthly debt",
    ]) {
      await expect(page.getByRole("button", { name: label })).toBeVisible();
    }
    await expectNoBlockingViolations(page);
  });

  test("from the keyboard, opening the details to change moves the focus into them", async ({
    page,
  }) => {
    await serveChanged(page, (snapshot) => ({
      ...snapshot,
      events: snapshot.events
        .filter((event) => event.type !== "offers.ranked")
        .map((event) =>
          event.type === "run.completed"
            ? { ...event, data: { ...event.data, no_match: { reason_counts: [] } } }
            : event,
        ),
    }));
    await ask(page);

    await expect(page.getByText("No lender matched these details.")).toBeVisible();
    await page.getByRole("button", { name: "Edit your details" }).focus();
    await page.keyboard.press("Enter");
    await expect(page.getByRole("button", { name: "Change the amount" })).toBeFocused();

    // Choosing a detail carries the focus on, into its field.
    await page.keyboard.press("Enter");
    await expect(page.getByLabel("How much do you want to borrow?")).toBeFocused();
  });
});

test.describe("offline or reconnecting", () => {
  test("keeps what is on the page, says so quietly, and reconnects", async ({ page, context }) => {
    // Follow the run by polling. Until told otherwise the run is held before its offers, so it
    // is still going when the network comes back, and each answer then arrives late.
    await refuseStream(page);
    let hold = 0;
    let held = true;
    await page.route(SNAPSHOT_URL, async (route) => {
      if (hold > 0) await new Promise((resolve) => setTimeout(resolve, hold));
      const response = await route.fetch();
      const snapshot = (await response.json()) as Snapshot;
      const ranked = snapshot.events.findIndex((event) => event.type === "offers.ranked");
      const events = held && ranked >= 0 ? snapshot.events.slice(0, ranked) : snapshot.events;
      await route.fulfill({ response, json: { ...snapshot, events } });
    });
    await ask(page);
    await expect(
      page.locator("[data-partner-dot]:not([data-partner-dot=waiting])").first(),
    ).toBeVisible();
    const understood = page.getByRole("list", { name: "What we understood" });
    await expect(understood).toBeVisible();

    await context.setOffline(true);
    const status = page.getByRole("status").filter({ hasText: /offline|Reconnecting/ });
    await expect(status).toHaveText("You're offline. We'll keep what's here and reconnect.");
    await expect(understood).toBeVisible();
    await expect(
      page.locator("[data-partner-dot]:not([data-partner-dot=waiting])").first(),
    ).toBeVisible();
    await expectNoBlockingViolations(page);

    hold = 2_500;
    await context.setOffline(false);
    await expect(page.getByRole("status").filter({ hasText: "Reconnecting…" })).toHaveText(
      "Reconnecting…",
    );
    await expectNoBlockingViolations(page);

    // The first answer after the network is back ends the status; the run then carries on.
    await expect(page.getByText("Reconnecting…")).toHaveCount(0, { timeout: 10_000 });
    held = false;
    await expect(offerCards(page)).toHaveCount(3, { timeout: 30_000 });
    await expect(page.getByText("You're offline.")).toHaveCount(0);
  });
});

test.describe("offline claim", () => {
  test("opening a claim with no network keeps the page and offers to try again", async ({
    page,
    context,
  }) => {
    await ask(page);
    await expect(offerCards(page)).toHaveCount(3, { timeout: 30_000 });
    const claim = offerCards(page).first().locator('[data-claim-kind="term"] > button').first();
    await expect(claim).toBeVisible({ timeout: 30_000 });
    // The run is over, so nothing else is being fetched while the network is gone.
    await expect(page.getByText("6 of 6 lenders replied")).toBeVisible();

    await context.setOffline(true);
    await claim.click();
    const failed = page.getByRole("alert").filter({ hasText: "Couldn't load the source" });
    await expect(failed).toBeVisible();
    await expect(offerCards(page)).toHaveCount(3);
    await expect(claim).toBeVisible();
    await expect(page.getByRole("heading", { name: "Something went wrong" })).toHaveCount(0);
    await expectNoBlockingViolations(page);

    await context.setOffline(false);
    await failed.getByRole("button", { name: "Try again" }).click();
    await expect(page.getByRole("dialog")).toBeVisible();
    await expect(failed).toHaveCount(0);
  });
});

test.describe("error", () => {
  test("while the connection stays down the alert and its request id are left as they were", async ({
    page,
  }) => {
    await refuseStream(page);
    // Every refused poll comes back with an id of its own, as it does from the service.
    let polls = 0;
    await page.route(SNAPSHOT_URL, (route) => {
      polls += 1;
      return route.fulfill({
        status: 503,
        contentType: "application/problem+json",
        headers: { "x-request-id": `req-poll-${polls}` },
        body: "{}",
      });
    });
    await ask(page);

    const panel = page.getByRole("alert").filter({ hasText: "Something went wrong" });
    await expect(panel).toBeVisible({ timeout: 20_000 });
    const id = await panel.locator("code").textContent();
    await panel.evaluate((node) => {
      const changes = { count: 0 };
      Object.assign(window, { __alertChanges: changes });
      new MutationObserver((records) => {
        changes.count += records.length;
      }).observe(node, {
        subtree: true,
        childList: true,
        characterData: true,
        attributes: true,
      });
    });

    // Two more polls fail while the alert is on the page.
    const seen = polls;
    await expect.poll(() => polls, { timeout: 15_000 }).toBeGreaterThanOrEqual(seen + 2);
    await expect(panel.locator("code")).toHaveText(id ?? "");
    expect(
      await page.evaluate(
        () => (window as unknown as { __alertChanges: { count: number } }).__alertChanges.count,
      ),
    ).toBe(0);
  });

  test("a page that breaks while it is open shows a calm screen that can be tried again", async ({
    page,
  }) => {
    await refuseStream(page);
    // The first poll carries an offers event the page cannot read.
    let broken = true;
    await page.route(SNAPSHOT_URL, async (route: Route) => {
      const response = await route.fetch();
      const snapshot = (await response.json()) as Snapshot;
      if (!broken) return route.fulfill({ response, json: snapshot });
      const last = snapshot.events[snapshot.events.length - 1];
      const unreadable = {
        seq: lastSeq(snapshot) + 1,
        type: "offers.ranked",
        run_id: last.run_id,
        at: last.at,
        data: { offers: null },
      };
      return route.fulfill({
        response,
        json: { ...snapshot, events: [...snapshot.events, unreadable] },
      });
    });
    await ask(page);

    await expect(page.getByRole("heading", { level: 1, name: "Something went wrong" })).toBeVisible(
      {
        timeout: 20_000,
      },
    );
    await expect(page.getByRole("link", { name: "Start a new search" })).toBeVisible();
    await expectNoBlockingViolations(page);

    broken = false;
    await page.getByRole("button", { name: "Try again" }).click();
    await expect(offerCards(page)).toHaveCount(3, { timeout: 30_000 });
    await expect(page.getByText("Something went wrong")).toHaveCount(0);
  });

  test("a connection that keeps failing shows what to do and the request id, never the server's words", async ({
    page,
  }) => {
    await refuseStream(page, { "x-request-id": "req-stream-1" });
    let broken = true;
    await page.route(SNAPSHOT_URL, (route) => {
      if (!broken) return route.continue();
      return route.fulfill({
        status: 503,
        contentType: "application/problem+json",
        headers: { "x-request-id": "req-e2e-0001" },
        body: JSON.stringify({
          type: "about:blank",
          title: "Database exploded",
          detail: "psql: secret internal detail",
          status: 503,
          code: "service_unavailable",
          request_id: "req-e2e-0001",
        }),
      });
    });
    await ask(page);

    const panel = page.getByRole("alert").filter({ hasText: "Something went wrong" });
    await expect(panel).toBeVisible({ timeout: 20_000 });
    await expect(
      panel.getByText("We lost touch with your search.", { exact: false }),
    ).toBeVisible();
    await expect(panel.getByText("Request id: req-e2e-0001")).toBeVisible();
    await expect(panel.locator("code")).toHaveCSS("font-family", /mono|Mono/);
    await expect(page.getByText("Database exploded")).toHaveCount(0);
    await expect(page.getByText("secret internal detail")).toHaveCount(0);
    await expectNoBlockingViolations(page);

    broken = false;
    await panel.getByRole("button", { name: "Try again" }).click();
    await expect(offerCards(page)).toHaveCount(3, { timeout: 30_000 });
    await expect(page.getByText("Something went wrong")).toHaveCount(0);
  });
});

test("states: axe clean at phone width for error, degraded and no match", async ({ page }) => {
  // An error from a connection that keeps failing.
  await refuseStream(page);
  await page.route(SNAPSHOT_URL, (route) =>
    route.fulfill({
      status: 503,
      headers: { "x-request-id": "req-phone-0001" },
      contentType: "application/problem+json",
      body: "{}",
    }),
  );
  await ask(page);
  await expect(page.getByText("Request id: req-phone-0001")).toBeVisible({ timeout: 20_000 });
  await expectNoBlockingViolations(page);

  // A degraded run.
  await page.unroute(SNAPSHOT_URL);
  await page.route(SNAPSHOT_URL, async (route) => {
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
  });
  await ask(page);
  await expect(
    page.getByText("Some lenders didn't reply, so you're seeing fewer offers."),
  ).toBeVisible({
    timeout: 30_000,
  });
  await expectNoBlockingViolations(page);

  // No match, with the form for one change open.
  await page.unroute(SNAPSHOT_URL);
  await page.unroute(EVENTS_URL);
  await page.goto("/");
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
  const { run_id: runId } = (await created.json()) as { run_id: string };
  await page.goto(`/runs/${runId}`);
  await page.getByRole("button", { name: "Change your state" }).click();
  await expect(page.getByLabel("Which state do you live in?")).toBeFocused();
  await expectNoBlockingViolations(page);
});
