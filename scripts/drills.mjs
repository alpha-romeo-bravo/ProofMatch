// Runs the failure drills against the container stack. The drills need the
// override in compose.drills.yaml, so the stack is brought up with it first and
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

let code = run("docker", [
  "compose",
  "-f",
  "compose.yaml",
  "-f",
  "compose.drills.yaml",
  "up",
  "-d",
  "--wait",
]);

if (code === 0) {
  code = run(
    "pnpm",
    [
      "--dir",
      "web",
      "exec",
      "playwright",
      "test",
      "--project=drills",
      "--workers=1",
    ],
    {
      PROOFMATCH_E2E_DRILLS: "1",
      PLAYWRIGHT_BASE_URL:
        process.env.PLAYWRIGHT_BASE_URL ?? "http://127.0.0.1:3000",
    },
  );
}

const restored = run("docker", ["compose", "up", "-d", "--wait"]);
if (restored !== 0) console.error("The normal stack could not be restored.");

process.exit(code !== 0 ? code : restored);
