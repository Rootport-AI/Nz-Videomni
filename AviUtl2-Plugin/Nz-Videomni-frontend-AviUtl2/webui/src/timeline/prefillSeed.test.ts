import { describe, expect, it } from "vitest";
import type { ResultOf } from "../bridge";
import { FALLBACK_APP_CONFIG } from "../modes/single/defaultConfig";
import type { PrefillResolutionPolicy } from "../shell/PrefillPolicyContext";
import {
  resolvePrefillSeed,
} from "./prefillSeed";

type Selection = ResultOf<"timeline.getSelection">;

// A single-object selection with the fields resolvePrefillSeed reads
// (media resolution/duration + frame span on the item; rate/scale at the top).
// §3-13: `item` is a Partial of the contract-v11 item, so a case that needs the
// material's own framerate passes `{ mediaFps: 29.97 }` here; leaving it out is
// the "native reported nothing" shape every pre-existing case relies on.
function makeSelection(
  item: Partial<Selection["selected"][number]> = {},
  top: Partial<Pick<Selection, "rate" | "scale">> = {},
): Selection {
  return {
    hasRange: true,
    rangeStart: 0,
    rangeEnd: 120,
    selected: [
      {
        layer: 1,
        frameStart: 0,
        frameEnd: 120,
        effectName: "動画ファイル",
        filePath: "C:\\v\\a.mp4",
        objectName: "a",
        textContent: null,
        mediaWidth: 1280,
        mediaHeight: 768,
        mediaDurationSec: 0,
        ...item,
      },
    ],
    cursorFrame: 0,
    cursorLayer: 1,
    rate: 24,
    scale: 1,
    sampleRate: 44100,
    ...top,
  };
}

const cfg = FALLBACK_APP_CONFIG;

// W1: the two axes are independent. Both default to "material" here so the
// existing width/height/fps/DURATION cases keep their material semantics; the
// crossing cases below pass explicit per-axis policies.
function seed(
  intent: string,
  selection: Selection,
  sizePolicy: PrefillResolutionPolicy = "material",
  fpsPolicy: PrefillResolutionPolicy = "material",
) {
  return resolvePrefillSeed({ intent, selection, config: cfg, sizePolicy, fpsPolicy });
}

// §3-13 (contract v11): native reports the material's RAW framerate and this
// layer decides the integer the generation actually runs at.
// 台帳§3-71/§3-72 (2026-09-02): the snap itself moved to
// `modes/single/paramUtils.ts`'s `snapFrameRate` (one source of truth for every
// fps entry point), so the unit cases that used to live here — the
// `snapMaterialFps` describe — now live in `paramUtils.test.ts`. What stays here
// is what only this module can answer: which TIER a value comes from, and which
// of the two rates derived from `rate/scale` gets snapped.
describe("resolvePrefillSeed — fps snapping (台帳§3-71/§3-72)", () => {
  it("snaps the PROJECT tier too: an NTSC project (30000/1001) seeds 30 and reports the raw rate", () => {
    // This is the case the §3-71/§3-72 fix is really about: before it, only the
    // material tier was snapped, so an NTSC PROJECT's 29.97 went into the
    // request untouched.
    const s = seed("image-to-video", makeSelection({}, { rate: 30000, scale: 1001 }), "material", "project");
    expect(s.frameRate).toBe(30);
    expect(s.frameRateSnappedFrom).toBeCloseTo(29.97, 4);
  });

  it("snaps the MATERIAL tier: a 23.976fps clip seeds 24 and reports 23.976", () => {
    const s = seed(
      "image-to-video",
      makeSelection({ mediaFps: 23.976 }, { rate: 30, scale: 1 }),
      "material",
      "material",
    );
    expect(s.frameRate).toBe(24);
    expect(s.frameRateSnappedFrom).toBe(23.976);
  });

  it("falls through to the project tier when the material's own fps is unusable, and snaps THAT", () => {
    // `mediaFps: 0` is native's "unknown" (a non-video object, or an
    // unsupported container) — tier 2 takes over, and it is snapped as well.
    const s = seed(
      "image-to-video",
      makeSelection({ mediaFps: 0 }, { rate: 24000, scale: 1001 }),
      "material",
      "material",
    );
    expect(s.frameRate).toBe(24);
    expect(s.frameRateSnappedFrom).toBeCloseTo(23.976, 4);
  });

  // ⚠ REGRESSION GUARD (台帳§3-71/§3-72, plan §2 item 1): the `selectedRangeLength`
  // policy's `projectFps` must stay RAW. It is the PROJECT's timebase — the thing
  // that turns a selected frame RANGE into real seconds — not a rate anything
  // generates at, so snapping it would mis-measure the selection and Retake would
  // open on the wrong frames. `computeTargetNumFrames` computes
  // `round(selectedRangeFrames / projectFps * genFps)` (no 8n+1 snap on this
  // policy — see `deriveDuration.ts`), so a snapped `projectFps` would make the
  // whole expression collapse to `selectedRangeFrames` itself.
  it("Retake: a 120fps project converts the range at the RAW 120 while generating at the clamped 60", () => {
    // Chosen because the two answers differ by a FACTOR OF TWO rather than the
    // 0.1% an NTSC pair gives: `snapFrameRate(120)` clamps to 60, so a snapped
    // `projectFps` would read 300 project frames as 300 generation frames
    // instead of the correct 150.
    const selection = {
      ...makeSelection({ frameStart: 0, frameEnd: 299 }, { rate: 120, scale: 1 }),
      rangeStart: 0,
      rangeEnd: 299,
    };
    const s = seed("retake", selection, "material", "project");
    expect(s.frameRate).toBe(60);
    // 300 project frames / 120 = 2.5s; x 60fps = 150. (A snapped projectFps
    // would give 300 — twice the length the user selected.)
    expect(s.numFrames).toBe(150);
  });
});

describe("resolvePrefillSeed — width/height/fps", () => {
  it("seeds width/height from the material and fps from the selection rate/scale (material/material)", () => {
    // §3-13: this fixture carries no `mediaFps`, so the fps axis's `material`
    // lands on its tier-2 fallback — the selection's own rate/scale. The tier-1
    // (material fps) cases live in their own describe below.
    const s = seed("image-to-video", makeSelection({ mediaWidth: 800, mediaHeight: 600 }, { rate: 30, scale: 1 }));
    // 800x600 on the general 64 grid -> 832x640; fps = 30/1.
    expect(s.derived.width).toBe(832);
    expect(s.derived.height).toBe(640);
    expect(s.frameRate).toBe(30);
    // `derived` is returned whole (notes etc. survive for the caller).
    expect(Array.isArray(s.derived.notes)).toBe(true);
  });

  it("rounds IC-LoRA (reference-video) width/height to the 128 grid", () => {
    const s = seed("reference-video", makeSelection({ mediaWidth: 1000, mediaHeight: 700 }));
    expect(s.derived.width).toBe(1024);
    expect(s.derived.height).toBe(768);
  });

  it("ignores the material size/rate when BOTH axes are `panel` and no panel is given (config defaults, no fps seed)", () => {
    const s = seed(
      "image-to-video",
      makeSelection({ mediaWidth: 512, mediaHeight: 320 }, { rate: 30, scale: 1 }),
      "panel",
      "panel",
    );
    expect(s.derived.width).toBe(cfg.generation_defaults.width); // 1280
    expect(s.derived.height).toBe(cfg.generation_defaults.height); // 768
    expect(s.frameRate).toBeUndefined();
    // Comfort ceiling still resolves off the config-default resolution.
    expect(s.numFrames).toBe(273);
  });
});

// §3-13 (contract v11): the fps axis's three tiers, each isolated by a fixture
// where the three candidate values are all different — the material's own fps
// (29.97 -> 30), the selection's project rate (25) and the config default (24).
describe("resolvePrefillSeed — fps の3段フォールバック（§3-13）", () => {
  it("3段目: 素材 fps も rate/scale も無ければ undefined（設定の既定 fps を使う）", () => {
    const s = seed(
      "image-to-video",
      makeSelection({ mediaWidth: 512, mediaHeight: 320, mediaFps: 0 }, { rate: 0, scale: 1 }),
      "material",
      "material",
    );
    expect(s.frameRate).toBeUndefined();
  });

  it("fps=project は素材 fps を見ない（軸ごとにポリシーが効く）", () => {
    // 同じ 29.97 の素材でも、project ならプロジェクトの 25 のまま。
    const s = seed(
      "image-to-video",
      makeSelection({ mediaWidth: 512, mediaHeight: 320, mediaFps: 29.97 }, { rate: 25, scale: 1 }),
      "material",
      "project",
    );
    expect(s.frameRate).toBe(25);
  });

  it("素材 fps は尺→フレーム数の換算（genFps）にも波及する（意図どおり）", () => {
    // #2 reference-video: 素材尺は 121 プロジェクトフレーム / 24fps = 121/24 秒。
    // genFps 24 なら 121 フレーム、genFps 30 なら floor(151.25)=151 -> 8n+1 で 145。
    const item = { mediaWidth: 1280, mediaHeight: 768, frameStart: 0, frameEnd: 120 };
    expect(seed("reference-video", makeSelection(item, { rate: 24, scale: 1 })).numFrames).toBe(121);
    expect(
      seed("reference-video", makeSelection({ ...item, mediaFps: 29.97 }, { rate: 24, scale: 1 })).numFrames,
    ).toBe(145);
  });
});

describe("resolvePrefillSeed — DURATION (comfortCeiling intents)", () => {
  for (const intent of ["extend-video", "image-to-video", "image-to-clip-chain", "current-frame-to-clip-chain"]) {
    it(`${intent}: DURATION is the resolution's comfort ceiling (512x320 -> 481)`, () => {
      const s = seed(intent, makeSelection({ mediaWidth: 512, mediaHeight: 320 }));
      expect(s.derived.width).toBe(512);
      expect(s.numFrames).toBe(481);
    });
  }

  it("comfortCeiling lowers DURATION for a large resolution (1920x1088 -> 161)", () => {
    expect(seed("image-to-video", makeSelection({ mediaWidth: 1920, mediaHeight: 1088 })).numFrames).toBe(161);
  });
});

describe("resolvePrefillSeed — DURATION (materialClampedToCeiling intents, W4 span-based)", () => {
  it("#2 reference-video: clamps to the SPAN length when under the ceiling (121-frame span -> 121)", () => {
    // 1280x768 (128-aligned) -> ceiling 273. Span (120-0+1)=121 frames @24fps
    // maps to 121 frames (on the 8n+1 grid), which is < 273 so the span wins.
    const s = seed(
      "reference-video",
      makeSelection({ mediaWidth: 1280, mediaHeight: 768, frameStart: 0, frameEnd: 120, mediaDurationSec: 999 }, { rate: 24, scale: 1 }),
    );
    expect(s.numFrames).toBe(121);
  });

  it("#2 reference-video: clamps to the comfort ceiling when the SPAN is longer (721-frame span -> 161)", () => {
    // 1920x1152 (128 grid) -> nearest-area ceiling 161; a 721-frame span floors
    // well past 161, so it clamps DOWN to 161.
    const s = seed(
      "reference-video",
      makeSelection({ mediaWidth: 1920, mediaHeight: 1152, frameStart: 0, frameEnd: 720, mediaDurationSec: 2 }, { rate: 24, scale: 1 }),
    );
    expect(s.numFrames).toBe(161);
  });

  it("#7 audio-to-video: keeps the panel's size and seeds from the object's timeline SPAN, not the full-file duration", () => {
    // Audio has no media resolution (0) -> the panel's 896x1152 stays, with no
    // source note. Span 121 frames @24fps -> 121 (under the ceiling). The
    // full-file mediaDurationSec (999) is deliberately ignored.
    const s = resolvePrefillSeed({
      intent: "audio-to-video",
      selection: makeSelection(
        { mediaWidth: 0, mediaHeight: 0, frameStart: 0, frameEnd: 120, mediaDurationSec: 999 },
        { rate: 24, scale: 1 },
      ),
      config: cfg,
      sizePolicy: "material",
      fpsPolicy: "material",
      panel: { width: 896, height: 1152, frameRate: 24 },
    });
    expect(s.derived.width).toBe(896);
    expect(s.derived.height).toBe(1152);
    expect(s.derived.notes).toEqual([]);
    expect(s.numFrames).toBe(121);
  });

  it("falls back (undefined DURATION) when the span is unresolvable (rate/scale <= 0)", () => {
    // No rate -> the span can't be resolved: the policy resolves nothing, so
    // numFrames is undefined and the caller keeps the config default.
    expect(seed("reference-video", makeSelection({ frameStart: 0, frameEnd: 120 }, { rate: 0, scale: 1 })).numFrames).toBeUndefined();
    expect(seed("audio-to-video", makeSelection({ mediaWidth: 0, mediaHeight: 0 }, { rate: 24, scale: 0 })).numFrames).toBeUndefined();
  });
});

describe("selectedRangeFramesForIntent / retake の尺シード（§1-17）", () => {
  it("fps ポリシーが panel（操作パネルの値の受け渡しなし）なら、設定の生成 fps へ換算される", () => {
    // プロジェクト 30fps・150 フレーム = 5.0 秒 -> 既定 24fps で 120 フレーム。
    const sel = makeSelection({}, { rate: 30, scale: 1 });
    const ranged: Selection = { ...sel, hasRange: true, rangeStart: 60, rangeEnd: 209 };
    const s = seed("retake", ranged, "material", "panel");
    expect(s.frameRate).toBeUndefined(); // 設定の既定を使う
    expect(s.numFrames).toBe(120);
  });

  it("範囲が無い retake は尺を決めない（設定の既定へ落ちる）", () => {
    const sel = makeSelection({}, { rate: 30, scale: 1 });
    expect(seed("retake", { ...sel, hasRange: false }).numFrames).toBeUndefined();
  });
});

// 台帳 §1-114: the `panel` policy keeps the panel's CURRENT values (the Single
// screen hands them in as `panel`), still run through the intent's grid.
describe("resolvePrefillSeed — the panel policy (台帳 §1-114)", () => {
  const panel = { width: 832, height: 448, frameRate: 30 };
  const sel = makeSelection(
    { mediaWidth: 1920, mediaHeight: 1080, mediaFps: 25 },
    { rate: 24, scale: 1 },
  );

  it("size=panel keeps the panel's width/height (not the material's) and drops the source note", () => {
    const s = resolvePrefillSeed({
      intent: "image-to-video",
      selection: sel,
      config: cfg,
      sizePolicy: "panel",
      fpsPolicy: "material",
      panel,
    });
    expect(s.derived.width).toBe(832);
    expect(s.derived.height).toBe(448);
    expect(s.derived.notes.some((n) => n.kind === "fromProject")).toBe(false);
    // The fps axis is independent: still the material's own rate.
    expect(s.frameRate).toBe(25);
  });

  it("fps=panel keeps the panel's fps over the material's and the project's", () => {
    const s = resolvePrefillSeed({
      intent: "image-to-video",
      selection: sel,
      config: cfg,
      sizePolicy: "material",
      fpsPolicy: "panel",
      panel,
    });
    expect(s.frameRate).toBe(30);
    expect(s.frameRateSnappedFrom).toBeUndefined();
    expect(s.derived.width).toBe(1920);
  });
});

// 2026-08-31: when the caller threads the engine family + acceleration settings
// (AppShell and SingleScreen both do), a Single-系 prefill's DURATION seeds to
// the SAME smart ceiling Create's comfort marker will then display. On LTX,
// Chain-系 intents are a different quantity (a per-clip length inside a chain)
// and stay on the legacy table.
describe("resolvePrefillSeed — smart comfort ceiling (2026-08-31)", () => {
  /** All five toggles on: exactly what the served `ltx` row requires. The sixth
   * (`keepResidentEmbeddings`, 台帳 §3-114) sits at its server default because
   * no served row's `requires` map names it — it takes no part in the match. */
  const FULL_ACCELERATION = {
    attentionBackend: "sage",
    blockSwapPrefetch: true,
    keepResident: true,
    fusedGgufDequantKernel: true,
    vaeMode: "prune_vaed",
    keepResidentEmbeddings: false,
    vram16Mode: true,
    piH3: "off",
    solVae: false,
    keepReferenceLatents: false,
    keepTextConditioning: false,
    sparkH3: false,
    sparkH3TopkPercent: 20,
    sparkH3FullSteps: 2,
    teCombinedRead: false,
    embedMp4Metadata: true,
  } as const;

  function smartSeed(intent: string, selection: Selection, engineFamily = "ltx", weightClass = "4bit") {
    return resolvePrefillSeed({
      intent,
      selection,
      config: cfg,
      sizePolicy: "material",
      fpsPolicy: "material",
      engineFamily,
      acceleration: FULL_ACCELERATION,
      sageAvailable: true,
      weightClass,
    });
  }

  it("#4 image-to-video seeds the SMART 345 at 1280x768 with all five toggles on (ltx 4bit)", () => {
    // Same input on both sides — the acceleration trio (plus the weight class,
    // §1-31) is the only difference.
    const selection = makeSelection({ mediaWidth: 1280, mediaHeight: 768 });
    expect(seed("image-to-video", selection).numFrames).toBe(273);
    expect(smartSeed("image-to-video", selection).numFrames).toBe(345);
  });

  it("Chain-系 intents on LTX keep the legacy ceiling even with the trio threaded", () => {
    // `image-to-clip-chain` (#6) targets the Chained screen, so Create's
    // single-shot line must not follow it there.
    const selection = makeSelection({ mediaWidth: 1280, mediaHeight: 768 });
    expect(smartSeed("image-to-clip-chain", selection).numFrames).toBe(273);
    expect(smartSeed("extend-video", selection).numFrames).toBe(273);
  });

  it("#2 reference-video's material clamp moves onto the smart line too", () => {
    // A 721-frame span at 1280x768 is far past either ceiling, so the clamp
    // decides — and it is the smart one.
    const selection = makeSelection(
      { mediaWidth: 1280, mediaHeight: 768, frameStart: 0, frameEnd: 720, mediaDurationSec: 2 },
      { rate: 24, scale: 1 },
    );
    expect(seed("reference-video", selection).numFrames).toBe(273);
    expect(smartSeed("reference-video", selection).numFrames).toBe(345);
  });
});
