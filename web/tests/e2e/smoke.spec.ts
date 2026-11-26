import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

test("home renders and has no accessibility violations", async ({ page }) => {
  await page.goto("/");

  await expect(
    page.getByRole("heading", { level: 1, name: "Loan offers you can check." }),
  ).toBeVisible();
  await expect(page.getByText("Demo data")).toBeVisible();

  const results = await new AxeBuilder({ page }).analyze();
  const blocking = results.violations.filter(
    (violation) => violation.impact === "serious" || violation.impact === "critical",
  );
  expect(blocking).toEqual([]);
});

test("pages carry a nonce policy and the static security headers", async ({ page }) => {
  const response = await page.goto("/");
  expect(response).not.toBeNull();
  const headers = response!.headers();

  const policy = headers["content-security-policy"];
  expect(policy).toBeDefined();
  const nonce = /'nonce-([A-Za-z0-9+/=]+)'/.exec(policy)?.[1];
  expect(nonce).toBeDefined();
  expect(policy).toContain("object-src 'none'");
  expect(policy).toContain("frame-ancestors 'none'");

  // Next applies the request's nonce to its own scripts.
  expect(await response!.text()).toContain(`nonce="${nonce}"`);

  expect(headers["x-content-type-options"]).toBe("nosniff");
  expect(headers["referrer-policy"]).toBe("strict-origin-when-cross-origin");
  expect(headers["permissions-policy"]).toBe("camera=(), microphone=(), geolocation=()");
  expect(headers["x-powered-by"]).toBeUndefined();

  // Every request gets its own nonce.
  const second = await page.goto("/");
  const secondNonce = /'nonce-([A-Za-z0-9+/=]+)'/.exec(
    second!.headers()["content-security-policy"],
  )?.[1];
  expect(secondNonce).not.toBe(nonce);
});

test("the page runs its scripts without policy violations", async ({ page }) => {
  const problems: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error" || /content security policy/i.test(message.text())) {
      problems.push(message.text());
    }
  });
  page.on("pageerror", (error) => problems.push(error.message));

  await page.goto("/");
  // Choosing an example fills the box only if the page's scripts ran.
  await page.getByRole("button", { name: "Consolidate cards" }).click();
  await expect(page.getByLabel("What do you need?")).toHaveValue(/pay off two cards/);

  expect(problems).toEqual([]);
});

test("a whitespace-only message shows an error and sends nothing", async ({ page }) => {
  const posts: string[] = [];
  page.on("request", (request) => {
    if (request.method() === "POST") posts.push(request.url());
  });

  await page.goto("/");
  await page.getByLabel("What do you need?").fill("   \n  ");
  await page.getByRole("button", { name: "Find offers" }).click();

  // Next also keeps an empty alert region for route changes, so match by text.
  await expect(page.getByRole("alert").filter({ hasText: "Write a sentence" })).toBeVisible();
  expect(posts).toEqual([]);
});
