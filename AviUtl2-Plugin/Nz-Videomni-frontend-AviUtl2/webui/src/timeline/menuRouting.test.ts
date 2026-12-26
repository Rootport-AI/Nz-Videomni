import { describe, expect, it } from "vitest";
import {
  routeMenuAction,
} from "./menuRouting";
import type { MenuPlacement, MenuRequiredKind, MenuTargetMode } from "./menuRouting";
import type { ReferenceKind } from "../modes/single/referenceRules";

/** The full contract from the right-click redesign spec
 * (Docs/RIGHTCLICK_REDESIGN_SPEC.md §3-4 object menu / §3-6 layer menu,
 * mapping §7-1, kind/placement §4 / §5-9). Each row asserts the exact routing
 * decision AND the I6 metadata, so a change to the table (or a drift from
 * `plugin.cpp`'s identifiers) fails loudly. */
const EXPECTED: Array<{
  action: string;
  targetMode: MenuTargetMode;
  intent: string;
  needsSelection: boolean;
  requiredKind: MenuRequiredKind;
  placement: MenuPlacement;
  clipIndex?: number;
  reference?: ReferenceKind;
}> = [
  // Object-menu commands (#1-#8 + the §1-16 long-a2v pair), in spec order. All
  // needsSelection.
  // Metadata per §3-4/§5-9: #1(video,A) #2(video,B) #3(video,B) #4(image,A)
  // #5(image,branch=null) #6(image,A) #7(audio,B) #8(text,B).
  { action: "extendVideo", targetMode: "chained", intent: "extend-video", needsSelection: true, requiredKind: "video", placement: "A" },
  { action: "referenceVideo", targetMode: "single", intent: "reference-video", needsSelection: true, requiredKind: "video", placement: "B" },
  // 台帳§1-15 W4 (2026-08-11): the Chain-targeted IC-LoRA sibling of #2. Same
  // requiredKind / placement as the item it mirrors; only the target mode
  // (chained) and the intent differ — exactly like the §1-16 pair below.
  { action: "referenceVideoChain", targetMode: "chained", intent: "reference-video-chain", needsSelection: true, requiredKind: "video", placement: "B" },
  // 台帳§1-16 長尺A2V (2026-08-10): the two Chain-targeted a2v siblings. Same
  // requiredKind / placement as the #7 items they mirror; only the target
  // mode (chained) and the intent differ.
  { action: "audioToLongA2v", targetMode: "chained", intent: "audio-to-long-a2v", needsSelection: true, requiredKind: ["audio", "video"], placement: "B" },
  { action: "imageToVideo", targetMode: "single", intent: "image-to-video", needsSelection: true, requiredKind: "image", placement: "A" },
  { action: "addImageKeyframe", targetMode: "single", intent: "add-image-keyframe", needsSelection: true, requiredKind: "image", placement: null },
  // One intent for all six (the length rule keys on it); the clip travels beside it.
  ...[0, 1, 2, 3, 4, 5].map((clipIndex) => ({
    action: `imageToClip${clipIndex + 1}`,
    targetMode: "chained" as const,
    intent: "image-to-clip-chain",
    needsSelection: true,
    requiredKind: "image" as const,
    placement: "A" as const,
    clipIndex,
  })),
  // Into the Reference cards: Create's, and one Chained clip's. `reference` is both
  // the kind of card and the mark that the base model must take references.
  { action: "referenceImage", targetMode: "single", intent: "reference-image", needsSelection: true, requiredKind: "image", placement: null, reference: "picture" },
  ...[0, 1, 2, 3, 4, 5].flatMap((clipIndex) => {
    const row = { targetMode: "chained" as const, needsSelection: true, placement: null, clipIndex };
    const reference = { ...row, intent: "reference-to-clip" };
    return [
      { ...reference, action: `videoRefToClip${clipIndex + 1}`, requiredKind: "video" as const, reference: "video" as const },
      { ...reference, action: `imageRefToClip${clipIndex + 1}`, requiredKind: "image" as const, reference: "picture" as const },
      {
        ...reference,
        action: `audioRefToClip${clipIndex + 1}`,
        requiredKind: ["audio", "video"] as const,
        reference: "audio" as const,
      },
      { ...row, action: `textToClip${clipIndex + 1}`, intent: "text-to-clip", requiredKind: "text" as const },
    ];
  }),
  // 素材（末尾）(2026-08-15): the mirror of #1 `extendVideo`, and the FIRST entry
  // whose requiredKind is a SET — it accepts a video or an image. The row-level
  // assertion below uses `toEqual`, so the array compares structurally.
  { action: "endWithThis", targetMode: "chained", intent: "end-with-this", needsSelection: true, requiredKind: ["video", "image"], placement: "E" },
  { action: "audioToVideo", targetMode: "single", intent: "audio-to-video", needsSelection: true, requiredKind: ["audio", "video"], placement: "B" },
  { action: "appendText", targetMode: "single", intent: "append-text", needsSelection: true, requiredKind: "text", placement: "B" },
  // W2 ⬇ object quick-insert: position/type-check exempt (requiredKind null),
  // no placement (early-return replace-insert, no provisional reserved).
  { action: "insertProvisionalResult", targetMode: "single", intent: "insert-provisional-result", needsSelection: false, requiredKind: null, placement: null },
  // W0 Edit-系 (2026-08-09). Both require a video selection and land on the
  // Edit tab. outpaintVideo places nothing (placement null, MenuPlacement doc
  // meaning 3 — W2 owns the output geometry); retakeRange uses系統 D (選択範囲
  // と頭を揃える), which `placementParams` maps onto native's B.
  { action: "outpaintVideo", targetMode: "edit", intent: "outpaint", needsSelection: true, requiredKind: "video", placement: null },
  { action: "retakeRange", targetMode: "edit", intent: "retake", needsSelection: true, requiredKind: "video", placement: "D" },
  // Layer-menu commands (#9-#12). needsSelection false (position-based),
  // requiredKind null (exempt from the type check). #9/#10/#12 placement C
  // (cursor); #11 branches on the live keyframe count at append time (null).
  { action: "textToVideoHere", targetMode: "single", intent: "text-to-video", needsSelection: false, requiredKind: null, placement: "C" },
  { action: "imageFromCurrentFrame", targetMode: "single", intent: "image-from-frame", needsSelection: false, requiredKind: null, placement: "C" },
  { action: "addCurrentFrameAsKeyframe", targetMode: "single", intent: "add-current-frame-keyframe", needsSelection: false, requiredKind: null, placement: null },
  { action: "currentFrameToClipChain", targetMode: "chained", intent: "current-frame-to-clip-chain", needsSelection: false, requiredKind: null, placement: "C", clipIndex: 0 },
  // W3 ⬇ layer quick-insert here: position-based, no provisional (plain insert
  // at the cursor), so requiredKind and placement are both null.
  { action: "insertLatestResultHere", targetMode: "single", intent: "insert-latest-result", needsSelection: false, requiredKind: null, placement: null },
  // §3-54 物体追尾 (2026-09-11): the first row targeting the Toolbox tab, the
  // only one requiring `partialFilter`, and the only object command that is not
  // a generation origin — hence `placement: null` with nothing downstream of it
  // (the route early-returns in `AppShell.handleRoute`).
  { action: "trackObject", targetMode: "toolbox", intent: "track-object", needsSelection: true, requiredKind: "partialFilter", placement: null },
  // 台帳 §3-55 Inpainting (2026-09-14): the first PAIR of rows feeding one panel,
  // one per right-click (owner decision D6). Two different required kinds, two
  // different intents, and `placement: null` on both — the seat is taken at
  // Generate time, not at right-click time (D8).
  { action: "inpaintPartialFilter", targetMode: "edit", intent: "inpaint-mask", needsSelection: true, requiredKind: "partialFilter", placement: null },
  { action: "inpaintVideo", targetMode: "edit", intent: "inpaint-target", needsSelection: true, requiredKind: "video", placement: null },
  // Alpha Gen 第 2 弾 (2026-10-13), 右クリック #24: shaped like `outpaintVideo`.
  { action: "alphaGenVideo", targetMode: "edit", intent: "alpha-gen", needsSelection: true, requiredKind: "video", placement: null },
];

describe("routeMenuAction", () => {
  it.each(EXPECTED)(
    "routes $action -> $targetMode / $intent (needsSelection=$needsSelection, kind=$requiredKind, placement=$placement)",
    (expected) => {
      expect(routeMenuAction(expected.action)).toEqual(expected);
    },
  );
});
