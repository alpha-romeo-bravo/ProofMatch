const paths = {
  "chevron-down": "M4 6l4 4 4-4",
  "chevron-right": "M6 4l4 4-4 4",
  alert: "M8 2.5l6 10.5H2zM8 6.5v3M8 11.25v.01",
} as const;

export type IconName = keyof typeof paths;

export const iconNames = Object.keys(paths) as IconName[];

/**
 * A small line icon, drawn in the current text colour. Size and colour come
 * from the class name. It is decorative: the control that holds it carries the
 * accessible name.
 */
export function Icon({ name, className }: { name: IconName; className?: string }) {
  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 16 16"
      className={className ? `shrink-0 ${className}` : "shrink-0"}
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d={paths[name]} />
    </svg>
  );
}
