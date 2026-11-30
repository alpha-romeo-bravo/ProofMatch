import { defineConfig, devices, type Project } from "@playwright/test";

const HOST = "http://127.0.0.1";
const WEB_URL = `${HOST}:3000`;
const API_URL = `${HOST}:8000`;

// Projects named `container` run against an already running Compose stack at
// PLAYWRIGHT_BASE_URL. Without such a project (or a base URL), the `dev`
// projects start the API and the web dev server themselves.
function selectedProjects(): string[] {
  const names: string[] = [];
  const args = process.argv;
  args.forEach((arg, index) => {
    if (arg.startsWith("--project=")) names.push(arg.slice("--project=".length));
    else if (arg === "--project" && args[index + 1] !== undefined) names.push(args[index + 1]);
  });
  return names;
}

// The failure drills restart services and need the stack from the drills
// override, so they run only when `pnpm e2e:drills` asks for them (it sets this
// variable), always against the running stack, and no other project runs them.
const DRILLS = "drills";
const DRILLS_SPEC = /drills\.spec\.ts$/;
const runningDrills = process.env.PROOFMATCH_E2E_DRILLS === "1";

// Worker processes load this file again without the command line, so the
// choice made by the main process is handed down through the environment.
const TARGET_VARIABLE = "PROOFMATCH_E2E_TARGET";

function chooseTarget(): "dev" | "container" {
  if (runningDrills) return "container";
  const inherited = process.env[TARGET_VARIABLE];
  if (inherited === "dev" || inherited === "container") return inherited;
  const selected = selectedProjects();
  const target =
    selected.length > 0
      ? selected.some((name) => name.startsWith("container"))
      : Boolean(process.env.PLAYWRIGHT_BASE_URL);
  return target ? "container" : "dev";
}

const target = chooseTarget();
process.env[TARGET_VARIABLE] = target;
const againstContainer = target === "container";

const baseURL = againstContainer ? (process.env.PLAYWRIGHT_BASE_URL ?? WEB_URL) : WEB_URL;

const MOBILE_ONLY = /axe clean/;
const mobile = {
  ...devices["Pixel 7"],
  viewport: { width: 360, height: 800 },
  // Fading cards would otherwise produce transient contrast findings.
  reducedMotion: "reduce" as const,
};

function projectsFor(prefix: "dev" | "container"): Project[] {
  return [
    {
      name: prefix,
      use: { ...devices["Desktop Chrome"] },
      grepInvert: MOBILE_ONLY,
      testIgnore: DRILLS_SPEC,
    },
    {
      name: `${prefix}-mobile`,
      use: mobile,
      grep: MOBILE_ONLY,
      testIgnore: DRILLS_SPEC,
    },
  ];
}

export default defineConfig({
  testDir: "tests/e2e",
  fullyParallel: true,
  forbidOnly: Boolean(process.env.CI),
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: {
    baseURL,
    trace: "on-first-retry",
  },
  projects: [
    ...projectsFor(againstContainer ? "container" : "dev"),
    ...(runningDrills
      ? [
          {
            name: DRILLS,
            use: { ...devices["Desktop Chrome"] },
            testMatch: DRILLS_SPEC,
            fullyParallel: false,
          },
        ]
      : []),
  ],
  webServer: againstContainer
    ? undefined
    : [
        {
          // Reads DATABASE_URL, REDIS_URL, PARTNER_SIM_URL, SESSION_SECRET and
          // PROOFMATCH_ENV from the process environment or the root .env file.
          command:
            "uv --directory ../backend run uvicorn proofmatch.main:app --host 127.0.0.1 --port 8000",
          url: `${API_URL}/readyz`,
          // The tests start many searches from one address, so the request limits are lifted.
          env: {
            RUN_RATE_PER_SESSION: "1000",
            RUN_RATE_PER_IP: "1000",
            QUESTION_RATE_PER_SESSION: "1000",
            QUESTION_RATE_PER_IP: "1000",
          },
          reuseExistingServer: !process.env.CI,
          timeout: 120_000,
        },
        {
          command: "pnpm exec next dev --hostname 127.0.0.1 --port 3000",
          url: WEB_URL,
          env: { API_INTERNAL_URL: API_URL, NEXT_TELEMETRY_DISABLED: "1" },
          reuseExistingServer: !process.env.CI,
          timeout: 120_000,
        },
      ],
});
