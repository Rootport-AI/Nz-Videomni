import { beforeEach, describe, expect, it } from "vitest";
import {
  clearInpaintSlots,
  getInpaintSlots,
  inpaintTargetKey,
  markInpaintUploadStarted,
  publishInpaintPartialFilter,
  publishInpaintTarget,
  resetInpaintSlots,
  setInpaintTargetUpload,
} from "./inpaintSlots";
import type { SelectionItem, TimelineSelection } from "./menuSelection";

// 台帳 §3-55: この保管庫が存在する理由は「右クリック 2 回で成立する唯一の機能」
// だから。下の 6 本は、そのために必要なことだけを押さえている。

function item(overrides: Partial<SelectionItem> = {}): SelectionItem {
  return {
    layer: 3,
    frameStart: 0,
    frameEnd: 240,
    effectName: "動画ファイル",
    filePath: "C:\\v\\a.mp4",
    objectName: "a",
    textContent: null,
    mediaWidth: 1920,
    mediaHeight: 1080,
    mediaDurationSec: 8,
    ...overrides,
  };
}

function selection(): TimelineSelection {
  return {
    hasRange: false,
    rangeStart: 0,
    rangeEnd: 0,
    selected: [item()],
    cursorFrame: 0,
    cursorLayer: 0,
    rate: 30,
    scale: 1,
    sampleRate: 44100,
  };
}

beforeEach(() => {
  resetInpaintSlots();
});

describe("timeline/inpaintSlots", () => {
  it("keeps BOTH slots whichever right-click arrives first (実機ゲート G2)", () => {
    // これが保管庫の存在理由そのもの: 片方の publish がもう片方を消したら、
    // 2 回目の右クリックで 1 回目が消える。
    publishInpaintPartialFilter({ layer: 5, frameStart: 100, frameEnd: 340, rate: 30, scale: 1, midpoints: 3 });
    publishInpaintTarget({ item: item(), selection: selection() });
    expect(getInpaintSlots().partialFilter).not.toBeNull();
    expect(getInpaintSlots().target).not.toBeNull();

    resetInpaintSlots();
    publishInpaintTarget({ item: item(), selection: selection() });
    publishInpaintPartialFilter({ layer: 5, frameStart: 100, frameEnd: 340, rate: 30, scale: 1, midpoints: 3 });
    expect(getInpaintSlots().partialFilter).not.toBeNull();
    expect(getInpaintSlots().target).not.toBeNull();
  });

  it("bumps `version` for the partial filter ONLY", () => {
    // フレーム数欄の再シードはこの番号で駆動される。対象動画の差し替えでも
    // 増やすと、打ち直したフレーム数が既定へ戻る事故になる。
    publishInpaintPartialFilter({ layer: 5, frameStart: 100, frameEnd: 340, rate: 30, scale: 1, midpoints: 3 });
    const after = getInpaintSlots().version;
    expect(after).toBe(1);

    publishInpaintTarget({ item: item(), selection: selection() });
    setInpaintTargetUpload("vid-1", false);
    expect(getInpaintSlots().version).toBe(after);

    publishInpaintPartialFilter({ layer: 6, frameStart: 0, frameEnd: 8, rate: 30, scale: 1, midpoints: 3 });
    expect(getInpaintSlots().version).toBe(after + 1);
  });

  it("ORs `trimFailed` rather than overwriting it, and ignores a write with no target", () => {
    publishInpaintTarget({ item: item(), selection: selection() });
    setInpaintTargetUpload("vid-1", true);
    setInpaintTargetUpload("vid-1", false);
    // 一度立った「トリムできなかった」は、その素材を使う限り消えない事実。
    expect(getInpaintSlots().target?.trimFailed).toBe(true);

    clearInpaintSlots();
    // ❌ のあとに飛行中のアップロードが着地しても、何も復活させない。
    setInpaintTargetUpload("vid-2", false);
    expect(getInpaintSlots().target).toBeNull();
  });

  it("bumps `subTabRequest` on BOTH publishes (敵対的レビュー M2)", () => {
    // サブタブを寄せる合図はこのカウンタだけ。画面を作り直さないので、
    // どちらの右クリックでも増えなければ、2 回目で Inpainting に来ない。
    publishInpaintPartialFilter({ layer: 5, frameStart: 100, frameEnd: 340, rate: 30, scale: 1, midpoints: 3 });
    expect(getInpaintSlots().subTabRequest).toBe(1);
    publishInpaintTarget({ item: item(), selection: selection() });
    expect(getInpaintSlots().subTabRequest).toBe(2);
    // 同じ対象をもう一度右クリック —— 上げ直しはしないが、合図だけは出す。
    publishInpaintTarget({ item: item(), selection: selection() });
    expect(getInpaintSlots().subTabRequest).toBe(3);
  });

  it("keeps the upload when the SAME target is right-clicked again", () => {
    // 敵対的レビュー M3: 飛行中のアップロードを掛け直す理由が無い。鍵が同じ
    // ままなので、`useInpaintForm` の効果は 2 回目を早期 return する。
    publishInpaintTarget({ item: item(), selection: selection() });
    const key = inpaintTargetKey(getInpaintSlots().target, getInpaintSlots().targetVersion);
    setInpaintTargetUpload("vid-1", false);

    publishInpaintTarget({ item: item(), selection: selection() });
    expect(getInpaintSlots().target?.videoId).toBe("vid-1");
    expect(inpaintTargetKey(getInpaintSlots().target, getInpaintSlots().targetVersion)).toBe(key);

    // 別のオブジェクトなら鍵が変わり、id も捨てる。
    publishInpaintTarget({ item: item({ layer: 9 }), selection: selection() });
    expect(getInpaintSlots().target?.videoId).toBeNull();
    expect(inpaintTargetKey(getInpaintSlots().target, getInpaintSlots().targetVersion)).not.toBe(key);
  });

  it("remembers which target an upload was STARTED for, and forgets it on ❌", () => {
    publishInpaintTarget({ item: item(), selection: selection() });
    const key = inpaintTargetKey(getInpaintSlots().target, getInpaintSlots().targetVersion)!;
    markInpaintUploadStarted(key);
    expect(getInpaintSlots().uploadStartedFor).toBe(key);
    // 同じ鍵の再記録はスナップショットを動かさない（描画ループを作らない）。
    const snapshot = getInpaintSlots();
    markInpaintUploadStarted(key);
    expect(getInpaintSlots()).toBe(snapshot);

    clearInpaintSlots();
    expect(getInpaintSlots().uploadStartedFor).toBeNull();
  });
});

