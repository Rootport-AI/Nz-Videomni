import { describe, expect, it } from "vitest";
import type { LoraSpec } from "../../api/types";
import {
  audioLatentsRequired,
  audioLengthPrecheck,
  audioSegmentWindows,
  buildChainRequest,
  chainLayoutError,
  clampCropOutput,
  computeOutputFrames,
  isCropOutputValid,
  pyRound,
  rawFramesForAudio,
  snapClipNumFrames,
  suggestFramesForAudio,
  audioDriftSeamFlags,
  clipStartFrames,
  computeFixedOverlapOutputFrames,
} from "./chainUtils";
import type { ChainLayoutError } from "./chainUtils";
import { STAGE2_WINDOW_PRESETS } from "../../shell/tokenBudget";

describe("chainUtils", () => {
  describe("snapClipNumFrames / snapContextFrames", () => {
    it("snaps to the nearest 8n+1 within bounds", () => {
      expect(snapClipNumFrames(100)).toBe(97);
      expect(snapClipNumFrames(1)).toBe(9);
      expect(snapClipNumFrames(10_000)).toBe(481);
      expect(snapClipNumFrames(100, 50)).toBeLessThanOrEqual(50);
    });
  });

  describe("clampCropOutput (N1: no 32-multiple grid, Gradio-faithful)", () => {
    it("passes an arbitrary in-range integer through unchanged (e.g. 1080, previously wrongly rounded to 1088)", () => {
      expect(clampCropOutput({ width: 1920, height: 1080 }, 1920, 1088)).toEqual({ width: 1920, height: 1080 });
    });
  });

  describe("isCropOutputValid", () => {
    it("accepts an arbitrary in-range integer with no grid constraint (1920x1080 within a 1920x1088 generation)", () => {
      expect(isCropOutputValid({ width: 1920, height: 1080 }, 1920, 1088)).toBe(true);
    });
  });

  describe("buildChainRequest", () => {
    const base = {
      prompt: "a cat riding a skateboard",
      width: 512,
      height: 320,
      frameRate: 24,
      seed: -1,
      overlapFrames: 3,
      overlapStrength: 0.5,
      chunkedUpsample: true,
    };

    it("carries a lora's audio_strength through to the request body untouched (no field projection)", () => {
      const loras: LoraSpec[] = [{ name: "X", strength: 0.8, audio_strength: 0.3 }];
      const request = buildChainRequest({ ...base, clips: [{ id: "c0", prompt: "", numFrames: 49 }], loras });
      expect(request.loras).toEqual([{ name: "X", strength: 0.8, audio_strength: 0.3 }]);
    });
  });

  describe("computeOutputFrames", () => {
    it("matches the PHASE3_CLIP_CONCAT_STATUS.md worked example: [121,121] overlap=3 -> 225", () => {
      expect(computeOutputFrames([121, 121], 3, null)).toBe(225);
    });

    it("subtracts V2V context_frames from the same layout: 225 - 73 -> 152", () => {
      expect(computeOutputFrames([121, 121], 3, 73)).toBe(152);
    });
  });

  describe("audioLatentsRequired", () => {
    it("matches the multi-clip join subtraction (cross-checked against computeOutputFrames' own [121,121] worked example)", () => {
      // Same [121,121] overlap=3 layout as the computeOutputFrames test above:
      // f_total=29 -> total_px=225 (matches that test's video-frame result) ->
      // a_total=round(225/24*25)=234.
      expect(audioLatentsRequired([121, 121], 24, 3)).toBe(234);
    });
  });

  describe("rawFramesForAudio / suggestFramesForAudio", () => {
    it("suggestFramesForAudio matches handlers.suggest_frames_for_audio's formula for representative durations", () => {
      expect(suggestFramesForAudio(2.0, 24)).toBe(41);
      expect(suggestFramesForAudio(10.0, 24)).toBe(rawFramesForAudio(10.0, 24));
    });
  });

  describe("audioLengthPrecheck", () => {
    it("reports insufficient audio with the exact seconds required (mirrors a2v_msg_too_short's need_s)", () => {
      // audioLatentsRequired([49],24,3)=51 -> requiredSeconds=51/25=2.04; 1.0s
      // of audio (available=round(25)=25) falls well short of that.
      const result = audioLengthPrecheck(1.0, 49, 24);
      expect(result.ok).toBe(false);
      expect(result.requiredSeconds).toBeCloseTo(2.04, 5);
    });
  });

  // ── §1-16 long-form A2V geometry ──────────────────────────────────────────
  // Every expected value below was produced by RUNNING the backend
  // (`Nz-Videomni/.venv/Scripts/python.exe` importing `chain_math`), not
  // by re-deriving the formulas here — the backend is the single source of
  // truth and these tests exist to catch the mirror drifting from it.

  describe("pyRound (Python's round(), banker's rounding)", () => {
    it("rounds exact halves to EVEN, where Math.round rounds up", () => {
      // Paired with the backend's own `round()`:
      //   round(0.5)=0  round(1.5)=2  round(2.5)=2  round(12.5)=12
      //   round(13.5)=14  round(24.5)=24
      expect(pyRound(0.5)).toBe(0);
      expect(pyRound(1.5)).toBe(2);
      expect(pyRound(2.5)).toBe(2);
      expect(pyRound(12.5)).toBe(12);
      expect(pyRound(13.5)).toBe(14);
      expect(pyRound(24.5)).toBe(24);
      // The whole point: Math.round disagrees on every one of the "down" cases.
      expect(Math.round(12.5)).toBe(13);
    });

    it("changes a REAL audio-latent count: 49 frames @ 50fps is 24.5 -> 24, not 25", () => {
      // chain_math.a_frames_for_px(49, 50.0) == 24 (verified against the
      // backend venv). With Math.round the mirror would have said 25 and every
      // 50fps A2V length check would have been off by one latent frame.
      expect(audioLatentsRequired([49], 50, 3)).toBe(24);
      expect(audioLatentsRequired([25], 50, 3)).toBe(12);
    });
  });

  describe("audioSegmentWindows", () => {
    const pairs = (windows: ReturnType<typeof audioSegmentWindows>) =>
      windows === null ? null : windows.map((w) => [w.startLatent, w.lenLatent]);

    it("matches the backend for uneven clips and non-default fps/kv", () => {
      // [257,129,65] @25fps kv=3: seg_audio=[257,129,65], a_total=417,
      // ka_list=[17,17].
      expect(pairs(audioSegmentWindows([257, 129, 65], 25, 3))).toEqual([
        [0, 257],
        [240, 129],
        [352, 65],
      ]);
      // [49,49,49] @24fps kv=1: a_total=151, ka_list=[1,1].
      expect(pairs(audioSegmentWindows([49, 49, 49], 24, 1))).toEqual([
        [0, 51],
        [50, 51],
        [100, 51],
      ]);
      // [121,121] @24fps kv=3: a_total=234, ka_list=[18].
      expect(pairs(audioSegmentWindows([121, 121], 24, 3))).toEqual([
        [0, 126],
        [108, 126],
      ]);
      // [257,257] @30fps kv=3: a_total=414, ka_list=[14].
      expect(pairs(audioSegmentWindows([257, 257], 30, 3))).toEqual([
        [0, 214],
        [200, 214],
      ]);
    });
  });

  describe("chainLayoutError", () => {
    // Non-integer NTSC rates, spelled the way the form computes them.
    const FPS_23_976 = 24000 / 1001;
    const FPS_24 = 24;
    const FPS_25 = 25;
    const FPS_29_97 = 30000 / 1001;
    const FPS_30 = 30;
    const FPS_50 = 50;
    const FPS_60 = 60;

    // Ground truth: each row was produced by calling
    // `chain_math.compute_chain_layout(clips, fps, kv=kv, v_tile=…, v_adv=…)`
    // in the backend venv and recording whether/how it raised. A 6,000-row
    // randomised superset of this table (12 frame rates x kv 1-8 x both
    // windows x 1-24 clips) was checked against this mirror during development
    // and matched on every row; the rows kept here are the interesting ones.
    const CASES: Array<{
      clips: number[];
      fps: number;
      kv: number;
      window: "standard" | "high_resolution";
      expected: ChainLayoutError | null;
    }> = [
      { clips: [257, 257], fps: FPS_24, kv: 3, window: "standard", expected: null },
      { clips: [257, 257], fps: FPS_29_97, kv: 3, window: "standard", expected: "audioReassemblyMismatch" },
      { clips: [257, 257], fps: FPS_29_97, kv: 3, window: "high_resolution", expected: "audioReassemblyMismatch" },
      { clips: [257, 257, 257], fps: FPS_29_97, kv: 3, window: "standard", expected: "audioReassemblyMismatch" },
      { clips: [257, 257], fps: FPS_23_976, kv: 3, window: "standard", expected: null },
      { clips: [121, 121], fps: FPS_23_976, kv: 3, window: "standard", expected: "audioReassemblyMismatch" },
      { clips: [481], fps: FPS_23_976, kv: 3, window: "standard", expected: "audioReassemblyMismatch" },
      { clips: [481], fps: FPS_24, kv: 3, window: "standard", expected: null },
      { clips: [257, 257], fps: FPS_25, kv: 3, window: "standard", expected: null },
      { clips: [257, 257], fps: FPS_30, kv: 3, window: "standard", expected: null },
      { clips: [257, 257], fps: FPS_50, kv: 3, window: "standard", expected: null },
      { clips: [257, 257], fps: FPS_60, kv: 3, window: "standard", expected: null },
      { clips: [257, 257], fps: FPS_50, kv: 1, window: "standard", expected: "degenerateAudioOverlap" },
      { clips: [153, 153], fps: FPS_50, kv: 8, window: "standard", expected: "audioReassemblyMismatch" },
      { clips: [9, 9], fps: FPS_24, kv: 1, window: "standard", expected: "degenerateAudioOverlap" },
      { clips: [17], fps: FPS_24, kv: 3, window: "standard", expected: "kvTooLarge" },
      { clips: [25, 25], fps: FPS_24, kv: 3, window: "standard", expected: null },
      { clips: [201, 201], fps: FPS_24, kv: 1, window: "standard", expected: "degenerateAudioOverlap" },
      { clips: [201, 201], fps: FPS_29_97, kv: 1, window: "standard", expected: "audioReassemblyMismatch" },
      { clips: Array<number>(24).fill(481), fps: FPS_24, kv: 3, window: "standard", expected: null },
      { clips: Array<number>(24).fill(481), fps: FPS_30, kv: 8, window: "standard", expected: "audioReassemblyMismatch" },
      { clips: Array<number>(24).fill(481), fps: FPS_29_97, kv: 3, window: "standard", expected: "audioReassemblyMismatch" },
      { clips: [257, 129, 65], fps: FPS_25, kv: 3, window: "standard", expected: null },
      { clips: [169, 169], fps: FPS_23_976, kv: 3, window: "standard", expected: "audioReassemblyMismatch" },
      { clips: [169, 169], fps: FPS_24, kv: 3, window: "high_resolution", expected: null },
      { clips: [97, 97], fps: FPS_23_976, kv: 3, window: "high_resolution", expected: "audioReassemblyMismatch" },
      { clips: [65, 65, 65, 65], fps: FPS_30, kv: 1, window: "standard", expected: "degenerateAudioOverlap" },
      { clips: [33, 33, 33], fps: FPS_24, kv: 1, window: "high_resolution", expected: "degenerateAudioOverlap" },
    ];

    it.each(CASES)(
      "$clips @ $fps fps, kv=$kv, $window -> $expected",
      ({ clips, fps, kv, window, expected }) => {
        expect(chainLayoutError(clips, fps, kv, STAGE2_WINDOW_PRESETS[window])).toBe(expected);
      },
    );
  });
});

// ── §1-106: the pixel-frame overlap (MiniMax H3) ────────────────────────────
// Expected values are the measurement table (VERIFICATION_LOG §183.8) — the
// same table `tests/test_h3_chain_math.py` uses for `h3_chain_math.py`.
describe("chainUtils — fixed-overlap geometry (§1-106)", () => {
  const H3_GRID = { step: 17, offset: 5 };

  describe("snapClipNumFrames / recommendedClipFrames with the loaded grid", () => {
    it("snaps onto 17n+5 within [22, 481] when given H3's grid", () => {
      expect(snapClipNumFrames(49, 481, H3_GRID, 22)).toBe(56);
      expect(snapClipNumFrames(121, 481, H3_GRID, 22)).toBe(124);
      expect(snapClipNumFrames(1, 481, H3_GRID, 22)).toBe(22);
      expect(snapClipNumFrames(9999, 481, H3_GRID, 22)).toBe(481);
    });
  });

  const TABLE: ReadonlyArray<{
    name: string;
    lengths: number[];
    overlap: number;
    starts: number[];
    total: number;
    drift: boolean[];
  }> = [
    // §183.8 C0-C3: 124 x 3, O = 22 -> S = 102, 204; F = 328; no placement error.
    { name: "C0-C3", lengths: [124, 124, 124], overlap: 22, starts: [0, 102, 204], total: 328, drift: [false, false, false] },
    // §183.8 C4: O = 5 -> S = 119, 238 (placement error 1/3 at both seams).
    { name: "C4", lengths: [124, 124, 124], overlap: 5, starts: [0, 119, 238], total: 362, drift: [false, true, true] },
    // §183.8 C5: O = 39 -> S = 85, 170 (placement error 1/3 at both seams).
    { name: "C5", lengths: [124, 124, 124], overlap: 39, starts: [0, 85, 170], total: 294, drift: [false, true, true] },
    // The boundary pairs: 22 (the grid floor) then 39 (the i>=1 floor).
    { name: "22+39+39", lengths: [22, 39, 39], overlap: 22, starts: [0, 0, 17], total: 56, drift: [false, false, true] },
    // 141 = 17*8+5 puts the next seam off the boundary; 124 = 17*7+5 does not.
    { name: "141+124", lengths: [141, 124], overlap: 22, starts: [0, 119], total: 243, drift: [false, true] },
    { name: "124+141", lengths: [124, 141], overlap: 22, starts: [0, 102], total: 243, drift: [false, false] },
    // The plan's audio-excess -1 example; the seam itself lands off the boundary.
    { name: "141+107", lengths: [141, 107], overlap: 22, starts: [0, 119], total: 226, drift: [false, true] },
  ];

  for (const row of TABLE) {
    it(`${row.name}: starts, output length and drift flags`, () => {
      expect(clipStartFrames(row.lengths, row.overlap)).toEqual(row.starts);
      expect(computeFixedOverlapOutputFrames(row.lengths, row.overlap)).toBe(row.total);
      expect(audioDriftSeamFlags(row.lengths, row.overlap)).toEqual(row.drift);
    });
  }
});
