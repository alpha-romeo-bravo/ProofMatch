// Allow-lists for the headers the proxy passes in each direction. Anything
// not listed is dropped, so connection-level headers and anything a browser or
// an intermediary adds never reach the other side. `host` is never forwarded.

const REQUEST_ALLOWED = [
  "cookie",
  "content-type",
  "idempotency-key",
  "last-event-id",
  "x-request-id",
  "accept",
  "if-none-match",
] as const;

const RESPONSE_ALLOWED = [
  "content-type",
  "cache-control",
  "x-request-id",
  "x-accel-buffering",
  "etag",
  "vary",
  "retry-after",
] as const;

export function forwardRequestHeaders(incoming: Headers): Headers {
  const out = new Headers();
  for (const name of REQUEST_ALLOWED) {
    const value = incoming.get(name);
    if (value !== null) out.set(name, value);
  }
  return out;
}

export function forwardResponseHeaders(upstream: Headers): Headers {
  const out = new Headers();
  for (const name of RESPONSE_ALLOWED) {
    const value = upstream.get(name);
    if (value !== null) out.set(name, value);
  }
  // `get("set-cookie")` joins values; each cookie must stay its own header.
  for (const cookie of upstream.getSetCookie()) {
    out.append("set-cookie", cookie);
  }
  return out;
}
