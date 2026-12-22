import { describe, expect, it } from "vitest";
import {
  EFFECT_NAME_AUDIO,
  EFFECT_NAME_IMAGE,
  EFFECT_NAME_PARTIAL_FILTER,
  EFFECT_NAME_TEXT,
  EFFECT_NAME_VIDEO,
  END_SOURCE_MIN_DURATION_SEC,
  GEN_FPS,
  ICLORA_MIN_DURATION_SEC,
  V2V_MIN_DURATION_SEC,
  guardMenuSelection,
  lengthFloorForAction,
  lengthMarginForAction,
  requiredKindsOf,
} from "./menuSelection";
import type { SelectionItem, TimelineSelection } from "./menuSelection";
import type { TrimSelectionItem } from "./sourceTrim";
import { routeMenuAction } from "./menuRouting";
import type { MaterialKind, MenuRoute } from "./menuRouting";

function makeSelection(overrides: Partial<TimelineSelection> = {}): TimelineSelection {
  return {
    hasRange: true,
    rangeStart: 0,
    rangeEnd: 60,
    selected: [
      { layer: 1, frameStart: 0, frameEnd: 60, effectName: "動画ファイル", filePath: "C:\\v\\a.mp4", objectName: "a", textContent: null, mediaWidth: 1920, mediaHeight: 1080, mediaDurationSec: 0 },
    ],
    cursorFrame: 30,
    cursorLayer: 1,
    rate: 30,
    scale: 1,
    sampleRate: 44100,
    ...overrides,
  };
}

// --- I6 guards (§4-2 / §4-3 / §4-5) ---------------------------------------

const EFFECT_BY_KIND: Record<MaterialKind, string> = {
  video: EFFECT_NAME_VIDEO,
  image: EFFECT_NAME_IMAGE,
  audio: EFFECT_NAME_AUDIO,
  text: EFFECT_NAME_TEXT,
  // §3-54 (2026-09-11): not a 素材 kind — the 部分フィルタ object 追尾
  // follows. `Record<MaterialKind, …>` is what forces this line to exist.
  partialFilter: EFFECT_NAME_PARTIAL_FILTER,
};

/** A single selected object with a given effectName and duration; other fields
 * are inert defaults. */
function makeItem(effectName: string, mediaDurationSec = 0): SelectionItem {
  return {
    layer: 1, frameStart: 0, frameEnd: 60, effectName,
    filePath: "C:\\m\\x", objectName: "x", textContent: null,
    mediaWidth: 1920, mediaHeight: 1080, mediaDurationSec,
  };
}

/** Non-null resolved route (all eight object actions + two layer actions
 * exist in the table). */
function route(action: string): MenuRoute {
  const r = routeMenuAction(action);
  if (r === null) throw new Error(`no route for ${action}`);
  return r;
}

const OBJECT_ACTIONS = [
  "extendVideo", "referenceVideo", "imageToVideo",
  "addImageKeyframe", "imageToClipChain", "audioToVideo", "appendText",
  // 台帳§1-16 長尺A2V (2026-08-10). Like #7 it accepts an audio OR a video
  // object (台帳 §1-113), so the matrix below covers a two-kind set too.
  "audioToLongA2v",
  // W0 Edit-系 (2026-08-09). `makeSelection` defaults to `hasRange: true`, so
  // the (e) range guard never fires in the shared kind/multi-select matrices
  // below — exactly right: those exercise (a)-(c), and (e) has its own describe.
  "outpaintVideo", "retakeRange",
  // §3-54 物体追尾 (2026-09-11). The only action requiring `partialFilter`,
  // so the matrix below proves both halves at once: it passes on a 部分フィルタ
  // and is refused on all four 素材 kinds, while every OTHER action is refused
  // on a 部分フィルタ.
  "trackObject",
] as const;
const ALL_KINDS: MaterialKind[] = ["video", "image", "audio", "text", "partialFilter"];

describe("guardMenuSelection — multiple selection (§4-2)", () => {
  it("blocks any object command when two or more objects are selected", () => {
    const sel = makeSelection({
      selected: [makeItem(EFFECT_NAME_VIDEO, 10), makeItem(EFFECT_NAME_VIDEO, 10)],
    });
    for (const action of OBJECT_ACTIONS) {
      const r = guardMenuSelection(route(action), sel);
      expect(r.ok).toBe(false);
      if (!r.ok) expect(r.note.noteKind).toBe("multipleSelection");
    }
  });
});

describe("guardMenuSelection — undeterminable kind (§4-3)", () => {
  it("returns unsupportedType for an unrecognized effectName", () => {
    const sel = makeSelection({ selected: [makeItem("")] });
    const r = guardMenuSelection(route("imageToVideo"), sel);
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.note.noteKind).toBe("unsupportedType");
  });
});

describe("guardMenuSelection — required-kind matrix (§4-3)", () => {
  // Table-driven: every object action × every kind. A long (10s) media duration
  // keeps the #1/#2 length guard out of the way so this isolates the type check.
  for (const action of OBJECT_ACTIONS) {
    const required = requiredKindsOf(route(action).requiredKind);
    for (const kind of ALL_KINDS) {
      it(`${action} + ${kind}`, () => {
        const sel = makeSelection({ selected: [makeItem(EFFECT_BY_KIND[kind], 10)] });
        const r = guardMenuSelection(route(action), sel);
        if (required.includes(kind)) {
          expect(r.ok).toBe(true);
        } else if (required.length === 1) {
          expect(r).toEqual({ ok: false, note: { noteKind: "typeMismatch", selected: kind, required: required[0] } });
        } else {
          expect(r).toEqual({ ok: false, note: { noteKind: "typeMismatchAny", selected: kind, required } });
        }
      });
    }
  }
});

describe("guardMenuSelection — length guard (§4-5)", () => {
  /** §1-6: a 60-second video object carrying the contract-v10 playback fields,
   * so `decideSourceTrim` actually reaches a `trim: true` — the ribbon plays
   * from 5.0s to the end of the file. */
  function trimmableVideoItem(overrides: Partial<TrimSelectionItem>): SelectionItem {
    const item: TrimSelectionItem = {
      ...makeItem(EFFECT_NAME_VIDEO, 60),
      hasPlaybackRange: true,
      playbackStartSec: 5,
      playbackEndSec: 60,
      ...overrides,
    };
    return item;
  }

  // --- #1 extendVideo: measured on the FULL source duration -----------------

  it("台帳 §1-121: extendVideo's floor follows a server-fixed carry-over (22 frames ≈ 0.92 s)", () => {
    const opts = { v2vContextFrames: 22 };
    expect(lengthFloorForAction("extendVideo", opts)).toBe(22 / 24);
    // A 2-second clip — under LTX's 73-frame floor — passes on 22 …
    const twoSeconds = makeSelection({ selected: [makeItem(EFFECT_NAME_VIDEO, 2)] });
    expect(guardMenuSelection(route("extendVideo"), twoSeconds).ok).toBe(false);
    expect(guardMenuSelection(route("extendVideo"), twoSeconds, opts).ok).toBe(true);
    // … and just under 22 frames is refused, quoting that floor.
    const short = makeSelection({ selected: [makeItem(EFFECT_NAME_VIDEO, 22 / 24 - 0.01)] });
    const r = guardMenuSelection(route("extendVideo"), short, opts);
    expect(r.ok).toBe(false);
    if (!r.ok && r.note.noteKind === "videoTooShort") {
      expect(r.note.requiredSeconds).toBe(22 / 24);
    } else {
      throw new Error("expected videoTooShort");
    }
    // The option moves #1's floor only.
    expect(lengthFloorForAction("referenceVideo", opts)).toBe(lengthFloorForAction("referenceVideo"));
    // Omitted = the LTX default.
    expect(lengthFloorForAction("extendVideo", {})).toBe(V2V_MIN_DURATION_SEC);
  });

  // §1-6: #1 now measures "the material that will actually be uploaded", i.e.
  // `decideSourceTrim`'s window when a trim applies. Today's bridge reports no
  // playback position, so every case ABOVE (and every real right-click) keeps
  // measuring the full `mediaDurationSec` — these two pin the trimmed branch,
  // using synthesized playback fields.
  it("extendVideo: with a live trim decision, measures the TRIMMED window, not the full file", () => {
    // A 60s file whose ribbon uses only 1s (30 frames @30fps) starting at 5s.
    // The full file would sail past the 3.04s floor; the trim window must not.
    const sel = makeSelection({
      selected: [trimmableVideoItem({ frameStart: 0, frameEnd: 29 })],
      rate: 30,
      scale: 1,
    });
    const r = guardMenuSelection(route("extendVideo"), sel);
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.note.noteKind).toBe("videoTooShort");
  });

  it("extendVideo: passes when duration is unknown (mediaDurationSec === 0)", () => {
    // 0 means "duration unknown" (a failed get_media_info lookup), not
    // "0 seconds" — per §4-5's crash-avoidance intent we must not assert
    // "too short" without a measurement, so it passes and the server arbitrates.
    const sel = makeSelection({ selected: [makeItem(EFFECT_NAME_VIDEO, 0)] });
    expect(guardMenuSelection(route("extendVideo"), sel).ok).toBe(true);
  });

  // --- #2 referenceVideo: SAME rule as #1 since the 2026-08-01 §1-6 拡張 ------
  // (the trim window when one fires, the full file when it does not).

  /** A #2 selection whose ribbon really is trimmable: `frames` frames @24fps out
   * of a 60s file, played from 5.0s to the end. `decideSourceTrim` reaches
   * `trim: true` and its window is the ribbon's own span (the played window,
   * 55s, is far longer, so `min` picks the span). */
  function referenceTrimmable(frames: number): TimelineSelection {
    return makeSelection({
      selected: [trimmableVideoItem({ frameStart: 0, frameEnd: frames - 1 })],
      rate: 24,
      scale: 1,
    });
  }

  it("referenceVideo: blocks a trim window just under the floor (24 frames @24fps < floor)", () => {
    // 挙動更新: previously this was `videoSpan(24)` — a fixture with
    // `mediaDurationSec: 0` and no playback fields, which under the unified rule
    // measures nothing at all and passes (see the "unknown duration" case
    // below). It now carries the playback fields so a real 1.0s trim window is
    // what falls under the 25/24 ≈ 1.04s floor.
    const sel = referenceTrimmable(24);
    const r = guardMenuSelection(route("referenceVideo"), sel);
    expect(r.ok).toBe(false);
    if (!r.ok && r.note.noteKind === "videoTooShort") {
      expect(r.note.requiredSeconds).toBe(ICLORA_MIN_DURATION_SEC);
    } else {
      throw new Error("expected videoTooShort");
    }
  });
});

// ---------------------------------------------------------------------------
// W0 (2026-08-09) §4 範囲系ガード — `retakeRange` only.
// ---------------------------------------------------------------------------

describe("guardMenuSelection: range guard (W0)", () => {
  it("refuses retakeRange when no frame range is selected", () => {
    const result = guardMenuSelection(route("retakeRange"), makeSelection({ hasRange: false }));
    expect(result).toEqual({ ok: false, note: { noteKind: "rangeNotSelected" } });
  });
});

describe("guardMenuSelection — (f) Alpha Gen は 1 対 1 の動画だけ（Alpha Gen 第 2 弾）", () => {
  const withItem = (fields: Partial<SelectionItem>): TimelineSelection =>
    makeSelection({ selected: [{ ...makeItem(EFFECT_NAME_VIDEO), ...fields }] });

  it("再生速度 50% は断る", () => {
    expect(guardMenuSelection(route("alphaGenVideo"), withItem({ playbackSpeed: 0.5 }))).toEqual({
      ok: false,
      note: { noteKind: "alphaGenNotOneToOne" },
    });
  });
});

describe("guardMenuSelection — (e2) 範囲が短すぎる（§1-17 Retake、W3 が起こす）", () => {
  // 判定は「生成 fps の上限 60 でも足りない」= 73/60 ≈ 1.2167 秒未満のときだけ。
  // @30fps ならプロジェクト 37 フレーム以上あれば通る（ceil(1.2167 × 30) = 37）。
  it("どの生成 fps でも足りない範囲だけを弾き、必要フレーム数を伝える", () => {
    const sel = makeSelection({ rangeStart: 0, rangeEnd: 34 }); // 35 フレーム = 1.167 秒
    expect(guardMenuSelection(route("retakeRange"), sel)).toEqual({
      ok: false,
      note: { noteKind: "rangeTooShort", requiredFrames: 37 },
    });
  });

  it("境界のすぐ内側（37 フレーム @30fps）は通す", () => {
    const sel = makeSelection({ rangeStart: 0, rangeEnd: 36 }); // 37 フレーム = 1.2333 秒
    expect(guardMenuSelection(route("retakeRange"), sel)).toEqual({ ok: true });
  });
});

// ---------------------------------------------------------------------------
// 素材（末尾）(2026-08-15) — the first action that accepts a SET of kinds
// (`requiredKind: ["video", "image"]`), and the first whose §4-5 length floor
// must apply to only one of them.
// ---------------------------------------------------------------------------

describe("guardMenuSelection — endWithThis (素材（末尾）)", () => {
  // --- §4-5 length floor: VIDEO only ---------------------------------------

  it("allows one frame of container-measurement slack below the floor", () => {
    // A 9-frame material whose container under-reports by a hair must not be
    // refused destructively at the right click — the form (which measures the
    // SERVER's frame count) is the real arbiter.
    const sel = makeSelection({
      selected: [makeItem(EFFECT_NAME_VIDEO, END_SOURCE_MIN_DURATION_SEC - 0.001)],
    });
    expect(guardMenuSelection(route("endWithThis"), sel)).toEqual({ ok: true });
    expect(lengthMarginForAction("endWithThis")).toBeCloseTo(1 / GEN_FPS, 12);
  });

  it("does NOT apply the floor to an image — a still with a 0 duration passes", () => {
    // The whole point of scoping (d) to `kind === "video"`: a still has no
    // duration to measure, so an image must never be called "too short".
    const zeroDuration = makeSelection({ selected: [makeItem(EFFECT_NAME_IMAGE, 0)] });
    expect(guardMenuSelection(route("endWithThis"), zeroDuration)).toEqual({ ok: true });
    // ...and not even a positive-but-tiny duration (some probes report one for
    // an image) may trip it.
    const tinyDuration = makeSelection({ selected: [makeItem(EFFECT_NAME_IMAGE, 0.04)] });
    expect(guardMenuSelection(route("endWithThis"), tinyDuration)).toEqual({ ok: true });
  });
});
