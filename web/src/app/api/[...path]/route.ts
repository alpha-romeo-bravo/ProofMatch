import { apiBaseUrl } from "@/lib/api/baseUrl";
import { forwardRequestHeaders, forwardResponseHeaders } from "@/lib/proxy/forwardHeaders";
import { upstreamPath } from "@/lib/proxy/upstreamPath";

// Streams must reach the browser as they are produced, so this runs on the
// Node runtime, is never cached, and passes bodies through without buffering.
export const runtime = "nodejs";
export const dynamic = "force-dynamic";

/** Longest wait for the API to start answering, and for a whole non-stream call. */
const API_TIMEOUT_MS = 10_000;

const PROBLEM_TYPE = "application/problem+json";

function problem(status: number, code: string, title: string, requestId: string): Response {
  return new Response(
    JSON.stringify({
      type: "about:blank",
      title,
      status,
      code,
      request_id: requestId,
      ...(status === 503 ? { retryable: true } : {}),
    }),
    {
      status,
      headers: {
        "content-type": PROBLEM_TYPE,
        "cache-control": "no-store",
        "x-request-id": requestId,
      },
    },
  );
}

async function proxy(request: Request, segments: string[]): Promise<Response> {
  const requestId = crypto.randomUUID();
  const path = upstreamPath(request.method, segments);
  if (path === null) return problem(404, "not_found", "Not found", requestId);

  const base = apiBaseUrl();
  if (!base) return problem(503, "api_unavailable", "The service is unavailable", requestId);

  const isStream = segments[segments.length - 1] === "events";
  const search = new URL(request.url).search;
  const target = new URL(`${path}${search}`, base);

  const headers = forwardRequestHeaders(request.headers);
  headers.set("x-request-id", requestId);

  // Aborted when the browser disconnects, when the API takes too long to start
  // answering, and, for calls that are not streams, when the whole call is slow.
  const controller = new AbortController();
  const abort = () => controller.abort();
  request.signal.addEventListener("abort", abort, { once: true });
  const headerTimer = setTimeout(abort, API_TIMEOUT_MS);
  const totalTimer = isStream ? undefined : setTimeout(abort, API_TIMEOUT_MS);
  const cleanUp = () => {
    clearTimeout(headerTimer);
    if (totalTimer !== undefined) clearTimeout(totalTimer);
    request.signal.removeEventListener("abort", abort);
  };

  const hasBody = request.method !== "GET" && request.body !== null;
  const init: RequestInit & { duplex?: "half" } = {
    method: request.method,
    headers,
    body: hasBody ? request.body : undefined,
    duplex: hasBody ? "half" : undefined,
    redirect: "manual",
    cache: "no-store",
    signal: controller.signal,
  };

  let upstream: Response;
  try {
    upstream = await fetch(target, init);
  } catch {
    cleanUp();
    return problem(503, "api_unavailable", "The service is unavailable", requestId);
  }
  clearTimeout(headerTimer);

  const responseInit = {
    status: upstream.status,
    headers: forwardResponseHeaders(upstream.headers),
  };
  if (upstream.body === null) {
    cleanUp();
    return new Response(null, responseInit);
  }
  // Timers are released when the body ends or the call is aborted; the
  // pass-through adds no buffering of its own.
  controller.signal.addEventListener("abort", cleanUp, { once: true });
  return new Response(
    upstream.body.pipeThrough(new TransformStream({ flush: cleanUp })),
    responseInit,
  );
}

type Context = { params: Promise<{ path: string[] }> };

export async function GET(request: Request, context: Context): Promise<Response> {
  const { path } = await context.params;
  return proxy(request, path);
}

export async function POST(request: Request, context: Context): Promise<Response> {
  const { path } = await context.params;
  return proxy(request, path);
}
