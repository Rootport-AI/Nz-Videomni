import { describe, expect, it } from "vitest";
import { computeTargetNumFrames, floorToFrameGrid } from "./deriveDuration";

// A module-local fixture shaped like `limits.spill_free_frames`, intentionally
// independent of `defaultConfig.ts`'s actual delivered values (it is not meant
// to track them — only to exercise this module's own logic). 481/257/153 are
// all already valid 8n+1 values, as the real backend map's entries are.
const SPILL_MAP = { "512x320": 481, "1280x768": 257, "1920x1088": 153 };

const MIN = 9;
const MAX = 481;

describe("computeTargetNumFrames", () => {
  describe('policy: "comfortCeiling"', () => {
    it("clamps the resolved ceiling into [minNumFrames, maxNumFrames]", () => {
      expect(
        computeTargetNumFrames({
          policy: "comfortCeiling",
          width: 512,
          height: 320,
          spillFreeFrames: SPILL_MAP,
          minNumFrames: MIN,
          maxNumFrames: 257, // narrower than the resolved 481 ceiling
        }),
      ).toBe(257);
    });

    it("returns null when the comfort ceiling can't be resolved (empty map)", () => {
      expect(
        computeTargetNumFrames({
          policy: "comfortCeiling",
          width: 512,
          height: 320,
          spillFreeFrames: {},
          minNumFrames: MIN,
          maxNumFrames: MAX,
        }),
      ).toBeNull();
      expect(
        computeTargetNumFrames({
          policy: "comfortCeiling",
          width: 512,
          height: 320,
          spillFreeFrames: null,
          minNumFrames: MIN,
          maxNumFrames: MAX,
        }),
      ).toBeNull();
    });
  });

  describe('policy: "materialClampedToCeiling"', () => {
    it("raises the result to minNumFrames when the material is too short, even past what the ceiling would otherwise allow", () => {
      // 0.2s * 24fps = 4.8 -> floor to 4 -> grid-floors to 9, which is below
      // this call's minNumFrames (25), so it's raised to 25 — above both the
      // material-derived 9 AND would-be ceiling comparisons.
      expect(
        computeTargetNumFrames({
          policy: "materialClampedToCeiling",
          width: 1280,
          height: 768,
          spillFreeFrames: SPILL_MAP,
          minNumFrames: 25,
          maxNumFrames: MAX,
          materialDurationSec: 0.2,
          genFps: 24,
        }),
      ).toBe(25);
    });
  });
});

describe("floorToFrameGrid", () => {
  it("floors down to the nearest grid value below", () => {
    expect(floorToFrameGrid(234)).toBe(233);
    expect(floorToFrameGrid(240)).toBe(233);
    expect(floorToFrameGrid(24)).toBe(17);
    expect(floorToFrameGrid(16)).toBe(9);
  });
});

describe("computeTargetNumFrames — selectedRangeLength (§1-17 Retake)", () => {
  const BASE = {
    policy: "selectedRangeLength" as const,
    width: 1280,
    height: 768,
    // 快適上限の表を渡しても無視されることを見るために、あえて埋めてある。
    spillFreeFrames: { "1280x768": 257 },
    minNumFrames: 9,
    maxNumFrames: 481,
  };

  it("快適上限では切り下げない（この方針だけは上限表を見ない）", () => {
    // 快適上限 257 を超える長さでも、そのまま返る（max_num_frames までは通す）。
    expect(
      computeTargetNumFrames({ ...BASE, selectedRangeFrames: 300, projectFps: 30, genFps: 30 }),
    ).toBe(300);
  });
});
