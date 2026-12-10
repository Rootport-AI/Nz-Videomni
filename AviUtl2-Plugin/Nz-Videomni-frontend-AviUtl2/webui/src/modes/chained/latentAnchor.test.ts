import { describe, expect, it } from "vitest";
import {
  fitLatentAnchorWindow,
  h3LatentFirstFrame,
  h3LatentOfFrame,
  latentAnchorRampRange,
  latentAnchorRequestOf,
  latentAnchorUnavailableReason,
  latentAnchorView,
  latentAnchorWindowChoiceOf,
  latentAnchorWindowStops,
  latentAnchorInitialSettings,
  resolveLatentAnchorDefaults,
  snapRampEndFrame,
} from "./latentAnchor";
import type { LatentAnchorChainFacts, LatentAnchorRules } from "./latentAnchor";

// 台帳 §1-308: the TS mirror of `h3_chain_math.py`'s Latent anchor mapping
// (plan 「工学上の決定」3), checked against the SAME data the backend's tests use.

/** The served rules (`GET /models` `constraints.chain.latent_anchor`, MiniMax H3). */
const RULES: LatentAnchorRules = {
  strength: { min: 0, max: 1, step: 0.1, default: 1 },
  capContrastPct: { min: 0, max: 100, step: 1, default: 20 },
  capColorPct: { min: 0, max: 200, step: 1, default: 100 },
  rampEndFrame: { min: 23, default: 70, maxMargin: 22 },
  anchorWindow: { step: 17, minFrames: 51, fixedBelow: 56 },
  formulaVersion: 1,
};

/** The overlap in video latents (`h3_chain_math.H3_CHAIN_OVERLAP_LATENTS`: 22 frames -> 7). */
const OVERLAP_LATENTS = 7;

// ── Data copied verbatim from the backend's `tests/test_h3_chain_math.py` ──
// (`FRAME_TO_LATENT`, `LATENT_TO_FIRST_FRAME` and `LATENT_ANCHOR_TABLE`, as of
// commit 9079fde8). A change there must be copied here; the two suites then
// check the Python and the TS mapping against the same rows.

/** `FRAME_TO_LATENT`: 0-based frame -> latent. */
const FRAME_TO_LATENT: ReadonlyArray<[number, number]> = [
  [0, 0], [1, 1], [4, 1], [5, 2], [16, 4], [17, 5], [18, 6], [21, 6], [22, 7], [25, 7], [26, 8],
  [34, 10], [35, 11], [68, 20], [69, 21], [220, 64], [238, 70], [242, 71], [458, 134], [480, 141],
];
/** `LATENT_TO_FIRST_FRAME`: latent -> its first 0-based frame. */
const LATENT_TO_FIRST_FRAME: ReadonlyArray<[number, number]> = [
  [0, 0], [1, 1], [2, 5], [4, 13], [5, 17], [6, 18], [7, 22], [14, 47], [21, 69], [71, 239],
];

interface TableRow {
  frames: number;
  latents: number;
  ramp_range: [number, number];
  ramp_default: number;
  n_default: number;
  n_max: number;
  stops: number[];
  window_fixed: boolean;
  windows: number;
  window_default: [number, number];
  window_latents: [number, number];
}

/** `LATENT_ANCHOR_TABLE`: a chain whose every clip has `frames` frames (so
 * `frames` is both F1 and F). */
const LATENT_ANCHOR_TABLE: readonly TableRow[] = [
  { frames: 22, latents: 7, ramp_range: [23, 23], ramp_default: 23, n_default: 0, n_max: 0,
    stops: [0, 17, 22], window_fixed: true, windows: 1,
    window_default: [1, 22], window_latents: [0, 6] },
  { frames: 39, latents: 12, ramp_range: [23, 23], ramp_default: 23, n_default: 0, n_max: 0,
    stops: [0, 17, 34, 39], window_fixed: true, windows: 1,
    window_default: [1, 39], window_latents: [0, 11] },
  { frames: 56, latents: 17, ramp_range: [23, 34], ramp_default: 34, n_default: 2, n_max: 2,
    stops: [0, 17, 34, 51, 56], window_fixed: false, windows: 2,
    window_default: [1, 56], window_latents: [0, 16] },
  { frames: 73, latents: 22, ramp_range: [23, 51], ramp_default: 51, n_default: 7, n_max: 7,
    stops: [0, 17, 34, 51, 68, 73], window_fixed: false, windows: 5,
    window_default: [1, 73], window_latents: [0, 21] },
  { frames: 243, latents: 72, ramp_range: [23, 221], ramp_default: 70, n_default: 14, n_max: 57,
    stops: [0, 17, 34, 51, 68, 85, 102, 119, 136, 153, 170, 187, 204, 221, 238, 243],
    window_fixed: false, windows: 90, window_default: [1, 243], window_latents: [0, 71] },
  { frames: 481, latents: 142, ramp_range: [23, 459], ramp_default: 70, n_default: 14, n_max: 127,
    stops: [0, 17, 34, 51, 68, 85, 102, 119, 136, 153, 170, 187, 204, 221, 238, 255, 272, 289, 306, 323,
            340, 357, 374, 391, 408, 425, 442, 459, 476, 481],
    window_fixed: false, windows: 377, window_default: [1, 481], window_latents: [0, 141] },
];

// ── end of the copied data ──

/** `N = latent(ramp_end_frame - 1) - 7` (`latent_anchor_geometry`). */
function rampLatents(rampEndFrame: number): number {
  return h3LatentOfFrame(rampEndFrame - 1) - OVERLAP_LATENTS;
}

/** The windows the two-thumb slider can reach on these stops: every (low, high)
 * pair at least `minFrames` apart, or only the whole clip when it is fixed. */
function reachableWindows(f1: number): Array<[number, number]> {
  const stops = latentAnchorWindowStops(f1, RULES.anchorWindow.step);
  if (f1 < RULES.anchorWindow.fixedBelow) return [[1, f1]];
  const out: Array<[number, number]> = [];
  for (let low = 0; low < stops.length; low += 1) {
    for (let high = low + 1; high < stops.length; high += 1) {
      if (stops[high]! - stops[low]! >= RULES.anchorWindow.minFrames) out.push([stops[low]! + 1, stops[high]!]);
    }
  }
  return out;
}

describe("latentAnchor — the frame <-> latent mapping (mirrors h3_chain_math)", () => {
  it("matches the backend's spot values", () => {
    expect(FRAME_TO_LATENT.map(([f]) => [f, h3LatentOfFrame(f)])).toEqual(FRAME_TO_LATENT);
    expect(LATENT_TO_FIRST_FRAME.map(([j]) => [j, h3LatentFirstFrame(j)])).toEqual(LATENT_TO_FIRST_FRAME);
  });

  it("is consistent for every 17a+5 length up to a = 30 (the backend's brute-force range)", () => {
    for (let a = 1; a <= 30; a += 1) {
      const f = 17 * a + 5;
      const got = Array.from({ length: f }, (_, x) => h3LatentOfFrame(x));
      expect(got[got.length - 1]).toBe(5 * a + 1);
      expect([...new Set(got)]).toEqual(Array.from({ length: 5 * a + 2 }, (_, j) => j));
      for (let j = 0; j < 5 * a + 2; j += 1) {
        const first = h3LatentFirstFrame(j);
        expect(first).toBe(got.indexOf(j));
        expect(first === 0 || h3LatentOfFrame(first - 1) === j - 1).toBe(true);
      }
    }
  });

  it("refuses a negative or fractional frame / latent", () => {
    expect(() => h3LatentOfFrame(-1)).toThrow(RangeError);
    expect(() => h3LatentOfFrame(1.5)).toThrow(RangeError);
    expect(() => h3LatentFirstFrame(-1)).toThrow(RangeError);
  });
});

describe("latentAnchor — the backend's shared table (LATENT_ANCHOR_TABLE)", () => {
  it.each(LATENT_ANCHOR_TABLE.map((row) => [row.frames, row] as const))("%i frames", (_frames, row) => {
    const f = row.frames;
    const clips = [f, f];
    expect(h3LatentOfFrame(f - 1) + 1).toBe(row.latents);
    const range = latentAnchorRampRange(clips, RULES.rampEndFrame);
    expect([range.min, range.max]).toEqual(row.ramp_range);
    const defaults = resolveLatentAnchorDefaults(clips, RULES);
    expect(defaults.ramp_end_frame).toBe(row.ramp_default);
    expect(rampLatents(defaults.ramp_end_frame)).toBe(row.n_default);
    expect(rampLatents(range.max)).toBe(row.n_max);
    expect(latentAnchorWindowStops(f, RULES.anchorWindow.step)).toEqual(row.stops);
    expect(f < RULES.anchorWindow.fixedBelow).toBe(row.window_fixed);
    expect([defaults.anchor_start_frame, defaults.anchor_end_frame]).toEqual(row.window_default);
    expect([h3LatentOfFrame(defaults.anchor_start_frame - 1), h3LatentOfFrame(defaults.anchor_end_frame - 1)]).toEqual(
      row.window_latents,
    );
    // The slider reaches exactly as many windows as the server accepts.
    expect(reachableWindows(f)).toHaveLength(row.windows);
    // The form's own defaults (a fresh form on these clips) are the server's.
    const view = latentAnchorView(RULES, latentAnchorInitialSettings(RULES), {
      firstClipFrames: f,
      rampBasis: f,
      clipCount: 2,
      hasSourceVideo: false,
      piH3On: false,
    });
    expect(latentAnchorRequestOf(view)).toEqual(defaults);
    expect(view.rampFixed).toBe(row.ramp_range[0] === row.ramp_range[1]);
    expect(view.window.fixed).toBe(row.window_fixed);
  });

  it("243 frames: the stops end …, 238, 243 and (188, 243) is reachable but (205, 243) is not", () => {
    const stops = latentAnchorWindowStops(243, 17);
    expect(stops.slice(-3)).toEqual([221, 238, 243]);
    const windows = reachableWindows(243).map(([s, e]) => `${s}-${e}`);
    expect(windows).toContain("1-243");
    expect(windows).toContain("1-51");
    expect(windows).toContain("188-243");
    expect(windows).not.toContain("205-243");
  });

  it("F is the shortest clip from clip 2 on (clip 1 alone for one clip)", () => {
    expect(latentAnchorRampRange([243, 39], RULES.rampEndFrame)).toEqual({ min: 23, max: 23 });
    expect(latentAnchorRampRange([243, 56], RULES.rampEndFrame)).toEqual({ min: 23, max: 34 });
    expect(latentAnchorRampRange([39, 243, 56, 243], RULES.rampEndFrame)).toEqual({ min: 23, max: 34 });
    expect(latentAnchorRampRange([243], RULES.rampEndFrame)).toEqual({ min: 23, max: 221 });
  });
});

describe("latentAnchor — the なじませ区間 snap on release (owner decisions 1 and 3)", () => {
  const range243 = { min: 23, max: 221 };

  it("22 or less -> 23; above F - 22 -> F - 22 (shown as it is)", () => {
    for (const v of [0, 1, 22]) expect(snapRampEndFrame(v, range243)).toBe(23);
    expect(snapRampEndFrame(222, range243)).toBe(221);
    expect(snapRampEndFrame(243, range243)).toBe(221);
    expect(snapRampEndFrame(221, range243)).toBe(221);
  });

  it("otherwise the first frame of the latent holding it (70 stays 70)", () => {
    expect(snapRampEndFrame(70, range243)).toBe(70);
    expect(snapRampEndFrame(23, range243)).toBe(23);
    expect(snapRampEndFrame(26, range243)).toBe(23);
    expect(snapRampEndFrame(27, range243)).toBe(27);
    expect(snapRampEndFrame(73, range243)).toBe(70);
    expect(snapRampEndFrame(74, range243)).toBe(74);
    // Just under F - 22: the latent's own first frame (only F - 22 itself is kept).
    expect(snapRampEndFrame(220, range243)).toBe(218);
    // Every snapped value is a latent's first frame + 1 and keeps its latent.
    for (let v = 23; v < 221; v += 1) {
      const snapped = snapRampEndFrame(v, range243);
      expect(h3LatentFirstFrame(h3LatentOfFrame(snapped - 1))).toBe(snapped - 1);
      expect(h3LatentOfFrame(snapped - 1)).toBe(h3LatentOfFrame(v - 1));
    }
  });

  it("a later clip of 39 frames (F - 22 = 17 < 23): fixed at 23", () => {
    const range = latentAnchorRampRange([243, 39], RULES.rampEndFrame);
    for (const v of [0, 23, 30, 70]) expect(snapRampEndFrame(v, range)).toBe(23);
  });

  it("a one-step increase reaches the next latent; a decrease the latent below", () => {
    expect(snapRampEndFrame(71, range243, "up")).toBe(74);
    expect(snapRampEndFrame(70, range243, "up")).toBe(70);
    expect(snapRampEndFrame(69, range243, "down")).toBe(69);
    expect(snapRampEndFrame(68, range243, "down")).toBe(65);
    expect(snapRampEndFrame(219, range243, "up")).toBe(221);
  });
});

describe("latentAnchor — fitting the window to clip 1's length", () => {
  const rules = RULES.anchorWindow;

  it("the default (whole clip, end = last frame) follows clip 1's length", () => {
    expect(fitLatentAnchorWindow({ start: 1, end: "last" }, 243, rules)).toMatchObject({ start: 1, end: 243, fixed: false });
    expect(fitLatentAnchorWindow({ start: 1, end: "last" }, 124, rules)).toMatchObject({ start: 1, end: 124 });
  });

  it("an end beyond clip 1 becomes the last frame; a start that leaves < 51 frames moves to the largest that does", () => {
    // 188..243 (56 frames) on a clip that shrinks to 226 frames: end -> 226, start -> 171 (226 - 170 = 56).
    const shrunk = fitLatentAnchorWindow({ start: 188, end: "last" }, 226, rules);
    expect(shrunk).toMatchObject({ start: 171, end: 226, fixed: false });
    const fromNumber = fitLatentAnchorWindow({ start: 188, end: 238 }, 226, rules);
    expect(fromNumber).toMatchObject({ start: 171, end: 226 });
    expect(fromNumber.stops[fromNumber.high]).toBe(226);
    // An end still inside the clip stays where it is.
    expect(fitLatentAnchorWindow({ start: 1, end: 221 }, 226, rules)).toMatchObject({ start: 1, end: 221 });
  });

  it("under 56 frames: the whole clip, fixed", () => {
    expect(fitLatentAnchorWindow({ start: 188, end: 238 }, 39, rules)).toMatchObject({ start: 1, end: 39, fixed: true });
    expect(fitLatentAnchorWindow({ start: 1, end: "last" }, 22, rules)).toMatchObject({ start: 1, end: 22, fixed: true });
  });

  it("the last stop is stored as 'last', any other as its frame", () => {
    const stops = latentAnchorWindowStops(243, 17);
    expect(latentAnchorWindowChoiceOf(stops, 0, stops.length - 1)).toEqual({ start: 1, end: "last" });
    expect(latentAnchorWindowChoiceOf(stops, 11, stops.length - 2)).toEqual({ start: 188, end: 238 });
  });
});

describe("latentAnchor — when it can be used", () => {
  const usable: LatentAnchorChainFacts = {
    firstClipFrames: 243,
    rampBasis: 243,
    clipCount: 6,
    hasSourceVideo: false,
    piH3On: false,
  };

  it("names the first conflict in the server's order (V2V, pi-H3, one clip)", () => {
    expect(latentAnchorUnavailableReason(usable)).toBeNull();
    expect(latentAnchorUnavailableReason({ ...usable, clipCount: 1 })).toBe("singleClip");
    expect(latentAnchorUnavailableReason({ ...usable, piH3On: true, clipCount: 1 })).toBe("piH3");
    expect(latentAnchorUnavailableReason({ ...usable, hasSourceVideo: true, piH3On: true, clipCount: 1 })).toBe(
      "sourceVideo",
    );
  });

  it("sends nothing while unchecked or unusable, and the object at strength 0 / caps 0", () => {
    const settings = latentAnchorInitialSettings(RULES);
    expect(latentAnchorRequestOf(latentAnchorView(RULES, { ...settings, enabled: false }, usable))).toBeNull();
    expect(latentAnchorRequestOf(latentAnchorView(RULES, settings, { ...usable, piH3On: true }))).toBeNull();
    expect(latentAnchorRequestOf(null)).toBeNull();
    // Owner decision 5: the identity settings are still sent (the server records `applied: false`).
    expect(latentAnchorRequestOf(latentAnchorView(RULES, { ...settings, strength: 0 }, usable))).toMatchObject({
      strength: 0,
    });
    expect(
      latentAnchorRequestOf(latentAnchorView(RULES, { ...settings, capContrastPct: 0, capColorPct: 0 }, usable)),
    ).toMatchObject({ cap_contrast_pct: 0, cap_color_pct: 0 });
  });
});
