import { describe, expect, it } from "vitest";
import { resolveSpillFreeFrames } from "./spillUtils";

// A local fixed copy of config.yaml's `limits.spill_free_frames` (no example
// map lives in API_REFERENCE.md any more).
const SPILL_MAP = { "1280x768": 273, "1920x1088": 161, "2560x1472": 81 };

describe("resolveSpillFreeFrames", () => {
  it("falls back to the nearest key by pixel area when there is no exact match", () => {
    // 512x320 (area 163,840) is closest to 1280x768 (area 983,040) of the three keys.
    expect(resolveSpillFreeFrames(SPILL_MAP, 512, 320)).toBe(273);
    // 1920x1080 (area 2,073,600) is closest to 1920x1088 (area 2,088,960).
    expect(resolveSpillFreeFrames(SPILL_MAP, 1920, 1080)).toBe(161);
    // 3840x2160 (area 8,294,400) is closest to 2560x1472 (area 3,768,320) of these three.
    expect(resolveSpillFreeFrames(SPILL_MAP, 3840, 2160)).toBe(81);
  });
});
