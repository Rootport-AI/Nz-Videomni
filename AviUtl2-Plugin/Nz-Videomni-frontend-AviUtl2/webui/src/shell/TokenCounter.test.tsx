import { describe, expect, it } from "vitest";
import { isOverTokenLimit } from "./TokenCounter";

describe("TokenCounter", () => {
  it("isOverTokenLimit needs both a count and a limit", () => {
    expect(isOverTokenLimit(1025, 1024)).toBe(true);
    expect(isOverTokenLimit(1024, 1024)).toBe(false);
    expect(isOverTokenLimit(5000, null)).toBe(false);
    expect(isOverTokenLimit(null, 1024)).toBe(false);
  });
});
