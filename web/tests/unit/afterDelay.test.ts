import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { afterDelay } from "@/lib/useAfterDelay";

describe("afterDelay", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("calls back once the delay has passed, and not before", () => {
    const callback = vi.fn();
    afterDelay(150, callback);

    vi.advanceTimersByTime(149);
    expect(callback).not.toHaveBeenCalled();

    vi.advanceTimersByTime(1);
    expect(callback).toHaveBeenCalledTimes(1);

    vi.advanceTimersByTime(1_000);
    expect(callback).toHaveBeenCalledTimes(1);
  });

  it("never calls back when cancelled in time", () => {
    const callback = vi.fn();
    const cancel = afterDelay(150, callback);

    vi.advanceTimersByTime(100);
    cancel();
    vi.advanceTimersByTime(1_000);

    expect(callback).not.toHaveBeenCalled();
  });

  it("keeps separate delays apart", () => {
    const early = vi.fn();
    const late = vi.fn();
    afterDelay(100, early);
    const cancelLate = afterDelay(200, late);

    vi.advanceTimersByTime(100);
    expect(early).toHaveBeenCalledTimes(1);
    cancelLate();
    vi.advanceTimersByTime(500);
    expect(late).not.toHaveBeenCalled();
  });
});
