/** Where the web server reaches the API, or `undefined` when it is not configured. */
export function apiBaseUrl(): string | undefined {
  const configured = process.env.API_INTERNAL_URL;
  if (configured) return configured;
  // A development server works without extra setup; production never guesses.
  return process.env.NODE_ENV === "development" ? "http://127.0.0.1:8000" : undefined;
}
