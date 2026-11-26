import { describe, expect, it } from "vitest";
import { formatApr, formatCents } from "@/lib/format";

describe("formatCents", () => {
  it("formats whole cents as dollars", () => {
    expect(formatCents(33214)).toBe("$332.14");
    expect(formatCents(0)).toBe("$0.00");
    expect(formatCents(1000000)).toBe("$10,000.00");
  });

  it("keeps leading zeros in the cents", () => {
    expect(formatCents(5)).toBe("$0.05");
    expect(formatCents(100005)).toBe("$1,000.05");
  });

  it("formats large amounts with grouping", () => {
    expect(formatCents(123456789012)).toBe("$1,234,567,890.12");
  });

  it("rejects values that are not whole cents", () => {
    expect(() => formatCents(1.5)).toThrow();
    expect(() => formatCents(Number.NaN)).toThrow();
  });
});

describe("formatApr", () => {
  it("rounds half up to two decimals from the decimal string", () => {
    expect(formatApr("15.605")).toBe("15.61%");
    expect(formatApr("14.125")).toBe("14.13%");
  });

  it("rounds down below the half and pads short values", () => {
    expect(formatApr("14.124")).toBe("14.12%");
    expect(formatApr("9")).toBe("9.00%");
    expect(formatApr("9.5")).toBe("9.50%");
  });

  it("carries across the whole part", () => {
    expect(formatApr("9.995")).toBe("10.00%");
    expect(formatApr("99.999")).toBe("100.00%");
  });

  it("does not suffer float error on halves", () => {
    expect(formatApr("1.005")).toBe("1.01%");
    expect(formatApr("0.015")).toBe("0.02%");
  });

  it("rejects text that is not a plain decimal", () => {
    expect(() => formatApr("abc")).toThrow();
    expect(() => formatApr("-1.5")).toThrow();
    expect(() => formatApr("")).toThrow();
  });
});
