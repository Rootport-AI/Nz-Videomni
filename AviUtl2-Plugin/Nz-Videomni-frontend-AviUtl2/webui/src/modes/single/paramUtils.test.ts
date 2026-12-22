import { describe, expect, it } from "vitest";
import {
  ceilToMultiple,
  floorToMultiple,
  isDimensionOnGrid,
  isNumFramesOnGrid,
  isStepEvent,
  roundToMultiple,
  snapFrameRate,
  snapNumFrames,
} from "./paramUtils";

describe("roundToMultiple (width/height slider snapping, 64)", () => {
  it("rounds to the nearest multiple of 64", () => {
    expect(roundToMultiple(500, 64, 256, 1920)).toBe(512);
    expect(roundToMultiple(530, 64, 256, 1920)).toBe(512);
    expect(roundToMultiple(545, 64, 256, 1920)).toBe(576);
  });
});

describe("ceilToMultiple (Get size from AviUtl2)", () => {
  it("rounds up to the next multiple of 64 for a non-multiple size", () => {
    // AviUtl2 edit is 1920x1080 -> width already a multiple of 64, height
    // (1080) is not (1080/64 = 16.875) -> must round UP to 1088, never down.
    expect(ceilToMultiple(1920, 64, 256, 1920)).toBe(1920);
    expect(ceilToMultiple(1080, 64, 128, 1088)).toBe(1088);
  });
});

describe("floorToMultiple (e.g. deriving a resolution seam's upper bound)", () => {
  it("rounds down to the nearest multiple of 128 (IC-LoRA max_height=1088 case)", () => {
    expect(floorToMultiple(1088, 128, 128, 1088)).toBe(1024);
  });
});

describe("snapNumFrames (8n+1, slider snaps in steps of 8)", () => {
  it("snaps an arbitrary value to the nearest 8n+1", () => {
    expect(snapNumFrames(50, 9, 481)).toBe(49);
    // 53 is exactly halfway between 49 and 57; Math.round breaks ties up.
    expect(snapNumFrames(53, 9, 481)).toBe(57);
    expect(snapNumFrames(55, 9, 481)).toBe(57);
  });
});

describe("isStepEvent (WebView2/Chromium number-input stepper vs. manual typing)", () => {
  it("treats manual text insertion as not a step event", () => {
    expect(isStepEvent({ inputType: "insertText" } as unknown as Event)).toBe(false);
  });
  it("treats an empty-string inputType (stepper arrow/↑↓ key) as a step event", () => {
    expect(isStepEvent({ inputType: "" } as unknown as Event)).toBe(true);
  });
});

describe("isNumFramesOnGrid (send-time num_frames validation)", () => {
  it("rejects a value that isn't 8n+1", () => {
    expect(isNumFramesOnGrid(50, 9, 481)).toBe(false);
    expect(isNumFramesOnGrid(48, 9, 481)).toBe(false);
  });
});

describe("isDimensionOnGrid (send-time width/height validation)", () => {
  it("rejects a non-multiple of 64", () => {
    expect(isDimensionOnGrid(500, 64, 256, 1920)).toBe(false);
  });
});

// 台帳§3-71/§3-72 (2026-09-02): whole frame rates only. This describe absorbed
// `prefillSeed.test.ts`'s old `snapMaterialFps` block when the two snaps were
// merged into one function — the material-fps cases below are that block,
// verbatim in substance, plus the cases the wider contract added (`null`, and
// the callers that lean on the [1,60] clamp).
describe("snapFrameRate (台帳§3-71/§3-72: generation fps is always a whole number)", () => {
  it("rounds the real-world non-integer rates to their intended integer", () => {
    expect(snapFrameRate(29.97)).toBe(30);
    expect(snapFrameRate(23.976)).toBe(24);
    expect(snapFrameRate(59.94)).toBe(60);
    // The exact rationals an NTSC project's rate/scale produces, not just the
    // rounded decimals a fixture would type.
    expect(snapFrameRate(30000 / 1001)).toBe(30);
    expect(snapFrameRate(24000 / 1001)).toBe(24);
    // An already-integer rate passes through untouched.
    expect(snapFrameRate(30)).toBe(30);
    expect(snapFrameRate(24)).toBe(24);
  });

  it("clamps to [FRAME_RATE_MIN, FRAME_RATE_MAX] — the range the server enforces", () => {
    // A 120/240 fps material would otherwise seed a value the backend rejects
    // with a 422 before the user has even seen the form.
    expect(snapFrameRate(120)).toBe(60);
    expect(snapFrameRate(240)).toBe(60);
    expect(snapFrameRate(61)).toBe(60);
    // Below the floor: 0.4 rounds to 0, which the clamp lifts to 1.
    expect(snapFrameRate(0.4)).toBe(1);
    expect(snapFrameRate(0.5)).toBe(1);
  });

  it("returns undefined for every 'no usable rate' shape (null / absent / 0 / negative / non-finite)", () => {
    // `undefined` = an older native build that doesn't emit `mediaFps`; `0` = the
    // mediaWidth/mediaHeight "0 means unknown" convention, which is where a
    // non-video object and an unsupported container (mkv/webm) both land — a
    // NORMAL outcome that simply falls through to the next fps tier. `null` is
    // the shape a bridge field takes when native reports "not applicable".
    expect(snapFrameRate(undefined)).toBeUndefined();
    expect(snapFrameRate(null)).toBeUndefined();
    expect(snapFrameRate(0)).toBeUndefined();
    expect(snapFrameRate(-30)).toBeUndefined();
    expect(snapFrameRate(Number.NaN)).toBeUndefined();
    expect(snapFrameRate(Number.POSITIVE_INFINITY)).toBeUndefined();
    expect(snapFrameRate(Number.NEGATIVE_INFINITY)).toBeUndefined();
  });
});
