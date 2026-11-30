import { announcementFor, type Link } from "./connection";

/**
 * The page's one quiet status line for the connection. It is always on the
 * page, so a change of its text is announced once and a repeat is not.
 */
export function ConnectionStatus({ link }: { link: Link }) {
  const text = announcementFor(link);
  return (
    <p
      role="status"
      aria-live="polite"
      aria-atomic="true"
      data-state={link.kind === "live" ? undefined : link.kind}
      className={text ? "text-sm text-muted" : "sr-only"}
    >
      {text}
    </p>
  );
}
