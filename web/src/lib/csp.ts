/** A fresh, unguessable value for one request's script nonce. */
export function newNonce(): string {
  return btoa(crypto.randomUUID());
}

/**
 * The Content-Security-Policy for a page. Scripts run only when they carry
 * the request's nonce; `strict-dynamic` lets those scripts load their own
 * chunks. Evaluation is allowed only in development, where React uses it to
 * rebuild server stack traces.
 */
export function buildCsp(nonce: string, development: boolean): string {
  const scriptSrc = ["'self'", `'nonce-${nonce}'`, "'strict-dynamic'"];
  if (development) scriptSrc.push("'unsafe-eval'");
  return [
    "default-src 'self'",
    `script-src ${scriptSrc.join(" ")}`,
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data:",
    "font-src 'self'",
    "connect-src 'self'",
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "frame-ancestors 'none'",
  ].join("; ");
}
