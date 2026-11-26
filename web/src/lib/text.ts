/**
 * Length in Unicode code points, the way the API counts a message. The
 * string `length` counts UTF-16 units, so an emoji would count as two.
 */
export function codePointLength(value: string): number {
  return [...value].length;
}
