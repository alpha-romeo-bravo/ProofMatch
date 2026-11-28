// Runs the failure drills against the container stack. The drills need the
// overrides in compose.drills.yaml (and, for the model-off pass, in
// compose.drills.model-off.yaml), so the stack is brought up with them first and
// always put back to the normal one afterwards, even when a drill fails.
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const shell = process.platform === "win32";

function run(command, args, env = {}) {
  const result = spawnSync(command, args, {
    cwd: root,
    stdio: "inherit",
    shell,
    env: { ...process.env, ...env },
  });
  return result.status ?? 1;
}

/** Bring the stack up with the given override files, then run the drills the filter picks. */
function pass(overrides, filter) {
  const files = ["compose.yaml", ...overrides].flatMap((file) => ["-f", file]);
  const up = run("docker", ["compose", ...files, "up", "-d", "--wait"]);
  if (up !== 0) return up;
  return run(
    "pnpm",
    [
      "--dir",
      "web",
      "exec",
      "playwright",
      "test",
      "--project=drills",
      "--workers=1",
      ...filter,
    ],
    {
      PROOFMATCH_E2E_DRILLS: "1",
      PLAYWRIGHT_BASE_URL:
        process.env.PLAYWRIGHT_BASE_URL ?? "http://127.0.0.1:3000",
    },
  );
}

const failures = [];

if (pass(["compose.drills.yaml"], ["--grep-invert", "@model-off"]) !== 0) {
  failures.push("failure drills");
}
if (
  pass(
    ["compose.drills.yaml", "compose.drills.model-off.yaml"],
    ["--grep", "@model-off"],
  ) !== 0
) {
  failures.push("model-off drill");
}

const restored = run("docker", ["compose", "up", "-d", "--wait"]);
if (restored !== 0) console.error("The normal stack could not be restored.");
if (failures.length > 0) console.error(`Failed: ${failures.join(", ")}.`);

process.exit(failures.length > 0 ? 1 : restored);
