// The only API routes the proxy will reach. Everything else is a 404 so the
// proxy cannot be used as an open relay to the rest of the API.

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

/** True for a canonical UUID, the only shape a run id can have. */
export function isUuid(value: string): boolean {
  return UUID.test(value);
}

type Method = "GET" | "POST";

const ROUTES: readonly { method: Method; pattern: readonly string[] }[] = [
  { method: "POST", pattern: ["runs"] },
  { method: "GET", pattern: ["runs", ":id"] },
  { method: "GET", pattern: ["runs", ":id", "events"] },
  { method: "POST", pattern: ["runs", ":id", "cancel"] },
  { method: "POST", pattern: ["runs", ":id", "answers"] },
  { method: "GET", pattern: ["runs", ":id", "claims", ":id", "evidence"] },
];

/** The API path for a proxied request, or `null` when it is not allowed. */
export function upstreamPath(method: string, segments: readonly string[]): string | null {
  for (const route of ROUTES) {
    if (route.method !== method || route.pattern.length !== segments.length) continue;
    const matches = route.pattern.every((part, index) =>
      part === ":id" ? isUuid(segments[index]) : part === segments[index],
    );
    if (matches) return `/v1/${segments.join("/")}`;
  }
  return null;
}
