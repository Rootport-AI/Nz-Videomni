import { describe, expect, it } from "vitest";
import { joinedInsertFrame } from "./fpsConvert";

describe("fpsConvert", () => {
  describe("joinedInsertFrame (JOIN_FEATURE_RESEARCH.md §4.5)", () => {
    // A source spanning frames [100, 220] inclusive at 24fps: real length is
    // (220 - 100 + 1) / 24 = 121/24 ≈ 5.0417s. frameEnd is INCLUSIVE, so the
    // source tail-next frame is 221.
    const base = { frameStart: 100, frameEnd: 220, projectFps: 24 };

    it("keeps only the trimmed tail: head = tail-next − round(keptSeconds × fps)", () => {
      // trimmed 3.0s -> kept ≈ 2.0417s -> round(2.0417*24)=49 -> 221 - 49 = 172.
      expect(joinedInsertFrame({ ...base, trimmedSourceSeconds: 3.0 })).toBe(172);
    });

    it("a trim exceeding the source keeps nothing: head lands at the tail-next frame", () => {
      // kept = max(0, 5.04 - 999) = 0 -> 221 - round(0) = 221 (the whole joined
      // clip is continuation, starting right after the original source's tail).
      expect(joinedInsertFrame({ ...base, trimmedSourceSeconds: 999 })).toBe(221);
    });
  });
});
