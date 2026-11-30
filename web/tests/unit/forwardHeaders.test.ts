import { describe, expect, it } from "vitest";
import { forwardRequestHeaders, forwardResponseHeaders } from "@/lib/proxy/forwardHeaders";

describe("forwardRequestHeaders", () => {
  it("keeps the allowed headers", () => {
    const incoming = new Headers({
      cookie: "pm_session=abc",
      "content-type": "application/json",
      "idempotency-key": "key-1",
      "last-event-id": "4",
      "x-request-id": "req-1",
      accept: "text/event-stream",
      "if-none-match": '"0123456789abcdef0123456789abcdef"',
    });
    const out = forwardRequestHeaders(incoming);
    expect(Object.fromEntries(out.entries())).toEqual({
      cookie: "pm_session=abc",
      "content-type": "application/json",
      "idempotency-key": "key-1",
      "last-event-id": "4",
      "x-request-id": "req-1",
      accept: "text/event-stream",
      "if-none-match": '"0123456789abcdef0123456789abcdef"',
    });
  });

  it("drops hop-by-hop headers and never forwards host", () => {
    const incoming = new Headers({
      connection: "keep-alive",
      "keep-alive": "timeout=5",
      "transfer-encoding": "chunked",
      upgrade: "websocket",
      host: "127.0.0.1:3000",
      "content-length": "12",
      cookie: "pm_session=abc",
    });
    const out = forwardRequestHeaders(incoming);
    for (const name of [
      "connection",
      "keep-alive",
      "transfer-encoding",
      "upgrade",
      "host",
      "content-length",
    ]) {
      expect(out.has(name)).toBe(false);
    }
    expect(out.get("cookie")).toBe("pm_session=abc");
  });

  it("drops headers that are not on the allow-list", () => {
    const incoming = new Headers({
      authorization: "Bearer secret",
      "x-forwarded-for": "10.0.0.1",
      "x-internal": "1",
      "user-agent": "test",
    });
    expect([...forwardRequestHeaders(incoming).keys()]).toEqual([]);
  });
});

describe("forwardResponseHeaders", () => {
  it("keeps the allowed headers", () => {
    const upstream = new Headers({
      "content-type": "text/event-stream",
      "cache-control": "no-cache, no-transform",
      "x-request-id": "req-1",
      "x-accel-buffering": "no",
      etag: '"0123456789abcdef0123456789abcdef"',
      vary: "Cookie",
      "retry-after": "17",
    });
    const out = forwardResponseHeaders(upstream);
    expect(out.get("content-type")).toBe("text/event-stream");
    expect(out.get("cache-control")).toBe("no-cache, no-transform");
    expect(out.get("x-request-id")).toBe("req-1");
    expect(out.get("x-accel-buffering")).toBe("no");
    expect(out.get("etag")).toBe('"0123456789abcdef0123456789abcdef"');
    expect(out.get("vary")).toBe("Cookie");
    expect(out.get("retry-after")).toBe("17");
  });

  it("drops content-encoding, content-length and connection headers", () => {
    const upstream = new Headers({
      "content-encoding": "gzip",
      "content-length": "10",
      connection: "close",
      "transfer-encoding": "chunked",
      "content-type": "application/json",
    });
    const out = forwardResponseHeaders(upstream);
    expect([...out.keys()]).toEqual(["content-type"]);
  });

  it("keeps every set-cookie value", () => {
    const upstream = new Headers();
    upstream.append("set-cookie", "pm_session=abc; Path=/; HttpOnly");
    upstream.append("set-cookie", "other=1; Path=/");
    const out = forwardResponseHeaders(upstream);
    expect(out.getSetCookie()).toEqual(["pm_session=abc; Path=/; HttpOnly", "other=1; Path=/"]);
  });
});
