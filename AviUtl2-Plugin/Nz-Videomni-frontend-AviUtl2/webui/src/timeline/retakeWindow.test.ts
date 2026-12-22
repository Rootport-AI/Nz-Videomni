import { describe, expect, it } from "vitest";
import {
  RETAKE_WINDOW_MAX_PX,
  RETAKE_WINDOW_MIN_PX,
  mapRangeToMaterialSec,
  normalizeSelectionRange,
  resolveRetakeWindow,
} from "./retakeWindow";
import type { RetakeRangeResult, RetakeWindowResult } from "./retakeWindow";
import type { TrimSelectionItem } from "./sourceTrim";

/**
 * §1-17 Retake の窓決定コア。
 *
 * ここで最も重要なのは 2 本:
 *  - 「選択範囲は閉区間」という**未確定の仮説**を pin した
 *    `normalizeSelectionRange` のテスト（F0 が実機で確定したら、直すのは
 *    その 1 関数とこのテストの期待値だけ）、
 *  - 全長リボン（`spanCoversWholeMedia`）の条件付き許可 —— 再生開始が 0 で
 *    ないものを許すと**別の場所を無言で撮り直す**ため、許可と拒否の両方向を
 *    独立したケースで押さえてある。
 */

/** `decideSourceTrim` と同じく、選択スナップショットは rate/scale しか使わない。 */
const SEL_30FPS = { rate: 30, scale: 1 };
/** 1/fps = 0.25 ちょうど。境界の算術が二進で厳密に表せるので、浮動小数の
 * ごみが結論を左右しないケース用。 */
const SEL_4FPS = { rate: 4, scale: 1 };

/** 素材 10 秒・リボンは 0〜59（60 フレーム = 2.0 秒 @30fps）。全長より十分
 * 短いので、既定では §1-6 のトリムが立つ（＝写像の起点が再生開始秒になる）。 */
function makeItem(overrides: Partial<TrimSelectionItem> = {}): TrimSelectionItem {
  return {
    layer: 1,
    frameStart: 0,
    frameEnd: 59,
    effectName: "動画ファイル",
    filePath: "C:\\v\\a.mp4",
    objectName: "a",
    textContent: null,
    mediaWidth: 1920,
    mediaHeight: 1080,
    mediaDurationSec: 10,
    hasPlaybackRange: true,
    playbackStartSec: 0,
    playbackEndSec: 10,
    ...overrides,
  };
}

function expectRangeSkip(result: RetakeRangeResult, reason: string): void {
  expect(result.ok).toBe(false);
  if (!result.ok) expect(result.reason).toBe(reason);
}

function expectWindowSkip(result: RetakeWindowResult, reason: string): void {
  expect(result.ok).toBe(false);
  if (!result.ok) expect(result.reason).toBe(reason);
}

describe("normalizeSelectionRange — 閉区間仮説の隔離点（F0 未確定）", () => {
  /**
   * ⚠️ このテストは**仮説の pin** であって、実機で確認した事実ではない。
   *
   * 仮説: `timeline.getSelection` の `rangeStart`/`rangeEnd` は閉区間
   * （`rangeEnd` を含む）。根拠は同じスナップショット内の
   * `frameStart`/`frameEnd` の既存慣行だけで、範囲側の規約は TS/native とも
   * 未文書（bridge.cpp は SDK 値を無変換で流すだけ）。
   *
   * 実機確定後にここが半開だと判明した場合、直すのは
   * **`timeline/selectionRange.ts` の `normalizeSelectionRange` 本体 1 行**
   * （`rangeEnd + 1`）と、この describe 内の期待値だけ。`retakeWindow` は
   * それを再 export しているだけで、`prefillSeed` の右クリック尺シードも
   * 同じ葉を見ているので、両方とも自動で追随する。
   */
  it("閉区間として +1 し、半開 [start, endEx) を返す", () => {
    expect(normalizeSelectionRange({ rangeStart: 10, rangeEnd: 20 })).toEqual({
      startFrame: 10,
      endFrameEx: 21,
    });
  });
});

describe("mapRangeToMaterialSec — 範囲固有の拒否", () => {
  it("リボンより手前だけの範囲 -> rangeOutsideObject", () => {
    const item = makeItem({ frameStart: 100, frameEnd: 200 });
    expectRangeSkip(
      mapRangeToMaterialSec(item, SEL_30FPS, { rangeStart: 0, rangeEnd: 99 }),
      "rangeOutsideObject",
    );
  });
});

describe("mapRangeToMaterialSec — 交差クランプ", () => {
  it("両端がはみ出した範囲はリボンの内側へ詰められる", () => {
    const item = makeItem({ frameStart: 100, frameEnd: 199 });
    const result = mapRangeToMaterialSec(item, SEL_30FPS, { rangeStart: 50, rangeEnd: 500 });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.startFrame).toBe(100);
    expect(result.endFrameEx).toBe(200); // frameEnd 199 は閉区間 -> 200 が排他端
    expect(result.frameCount).toBe(100);
    expect(result.durationSec).toBeCloseTo(100 / 30, 9);
  });
});

describe("mapRangeToMaterialSec — 素材秒への写像", () => {
  it("再生開始が 0 でないとき、その分だけ素材秒が後ろへずれる", () => {
    // 再生開始 2.5 秒 + (108-100)/4 = 2.0 秒 -> 4.5 秒
    const item = makeItem({
      frameStart: 100,
      frameEnd: 115, // 16 フレーム = 4.0 秒 @4fps
      playbackStartSec: 2.5,
      playbackEndSec: 6.5,
    });
    const result = mapRangeToMaterialSec(item, SEL_4FPS, { rangeStart: 108, rangeEnd: 115 });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.startSec).toBe(4.5);
    // §1-6 のトリム付きアップロードでは、切り出しファイル内の窓開始は
    // startSec - trimOffsetSec = 2.0 秒になる（F3 が使う）。
    expect(result.trimOffsetSec).toBe(2.5);
    // 使える素材は 2.5〜6.5 秒。頭より前（0〜2.5 秒）は画面に出ていない。
    expect(result.materialStartSec).toBe(2.5);
    expect(result.materialDurationSec).toBe(6.5);
  });
});

describe("mapRangeToMaterialSec — spanCoversWholeMedia の条件付き許可", () => {
  /** 素材 2 秒ちょうどをリボンが丸ごと占めている状態（60 フレーム @30fps）。 */
  function fullLength(overrides: Partial<TrimSelectionItem> = {}): TrimSelectionItem {
    return makeItem({ frameStart: 0, frameEnd: 59, mediaDurationSec: 2, playbackEndSec: 2, ...overrides });
  }

  it("再生開始 0 の素直な全長リボンは通り、起点 0 で写像される", () => {
    const result = mapRangeToMaterialSec(fullLength({ playbackStartSec: 0 }), SEL_30FPS, {
      rangeStart: 30,
      rangeEnd: 59,
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.startSec).toBe(1); // 30/30
    expect(result.trimOffsetSec).toBe(0);
  });

  /**
   * `decideSourceTrim` は `spanCoversWholeMedia` を再生速度・ループ・中間点より
   * **先に**判定して即 return するので、全長リボンではその 3 つのチェックに
   * 到達しない（`sourceTrim.ts` 176-207 行）。`mapRangeToMaterialSec` は同じ
   * しきい値で自前にやり直すことになっており、以下 3 本がその pin。
   * 3 本とも「リボン長 = 素材全長」を満たすフィクスチャでなければ意味がない
   * （満たさないと `decideSourceTrim` 側で普通に弾かれてしまい、やり直しの
   * コードを一度も通らない）ので、`fullLength()` を使っている。
   */
  it("全長リボン × ループ再生 -> loopEnabled（早期 return に隠れる穴）", () => {
    // 0〜0.5 秒を 4 回ループして 2 秒のリボンを埋めている状態。素直に写すと
    // 1.5 秒地点＝実際は素材 0.0 秒、を撮り直してしまう。
    const item = fullLength({ loopPlay: true, playbackStartSec: 0, playbackEndSec: 0.5 });
    expectRangeSkip(mapRangeToMaterialSec(item, SEL_30FPS, { rangeStart: 30, rangeEnd: 59 }), "loopEnabled");
  });

  it("再生開始が 0 でない全長リボンは弾く（別の場所を撮り直す無言の故障の防止）", () => {
    // R4 の実測状態: 頭を右へ引っぱってもリボン長は変わらず、尾は静止フレーム。
    // 長さは全長のままなのに再生窓は 0.5 秒目から始まっている。
    const item = fullLength({ hasPlaybackRange: true, playbackStartSec: 0.5, playbackEndSec: 2 });
    expectRangeSkip(
      mapRangeToMaterialSec(item, SEL_30FPS, { rangeStart: 30, rangeEnd: 59 }),
      "spanCoversWholeMedia",
    );
  });
});

describe("mapRangeToMaterialSec — 静止フレームの尻尾（R4）", () => {
  /** 10 秒のリボンだが、実際に再生しているのは素材の 0〜8 秒だけ。残り 2 秒は
   * 8 秒目のコマが止まって見えている（`sourceTrim.ts` の R4 所見）。 */
  function frozenTail(): TrimSelectionItem {
    return makeItem({
      frameStart: 0,
      frameEnd: 299, // 300 フレーム = 10.0 秒 @30fps
      mediaDurationSec: 20,
      playbackStartSec: 0,
      playbackEndSec: 8,
    });
  }

  it("交差は静止フレームの手前で止まる", () => {
    const result = mapRangeToMaterialSec(frozenTail(), SEL_30FPS, { rangeStart: 200, rangeEnd: 299 });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.endFrameEx).toBe(240); // 8.0 秒 × 30fps
    expect(result.frameCount).toBe(40);
    // 使える素材の終端もファイル全長 20 秒ではなく 8 秒。
    expect(result.materialDurationSec).toBe(8);
  });
});

describe("resolveRetakeWindow", () => {
  const GEN_FPS = 24;

  it("格子に乗らない長さは切り下げられる", () => {
    const result = resolveRetakeWindow({
      startSec: 0,
      durationSec: 152 / GEN_FPS, // 145 と 153 の間
      genFps: GEN_FPS,
      materialDurationSec: 30,
    });
    expect(result.ok).toBe(true);
    if (result.ok) expect(result.frames).toBe(145);
  });

  it("上限超過は頭アンカーで切り詰める（開始は動かさない）", () => {
    const result = resolveRetakeWindow({
      startSec: 5,
      durationSec: 400 / GEN_FPS,
      genFps: GEN_FPS,
      materialDurationSec: 60,
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.frames).toBe(RETAKE_WINDOW_MAX_PX);
    expect(result.startSec).toBe(5); // 頭は動かない
    expect(result).toMatchObject({ clamped: true, padded: false, shifted: false });
  });

  it("素材の終端に当たったら開始を手前へずらす（shifted）", () => {
    // 素材 10 秒・窓 73f @24fps = 3.041666… 秒 -> 開始の上限は 6.958333… 秒
    const result = resolveRetakeWindow({
      startSec: 9,
      durationSec: 40 / GEN_FPS,
      genFps: GEN_FPS,
      materialDurationSec: 10,
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.frames).toBe(RETAKE_WINDOW_MIN_PX);
    expect(result.startSec).toBeCloseTo(10 - 73 / 24, 9);
    expect(result).toMatchObject({ padded: true, shifted: true });
  });

  it("materialStartSec より手前を頼まれたら頭で止める（shifted）", () => {
    const result = resolveRetakeWindow({
      startSec: 1,
      durationSec: 145 / GEN_FPS,
      genFps: GEN_FPS,
      materialDurationSec: 20,
      materialStartSec: 2.5,
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.startSec).toBe(2.5);
    expect(result.shifted).toBe(true);
  });

  it("使える素材（始端〜終端）が窓より短ければ outOfMaterial", () => {
    // 2.5〜5.0 秒 = 2.5 秒しかないのに窓の下限は 73f @24fps = 3.04 秒。
    expectWindowSkip(
      resolveRetakeWindow({
        startSec: 2.6,
        durationSec: 2,
        genFps: GEN_FPS,
        materialDurationSec: 5,
        materialStartSec: 2.5,
      }),
      "outOfMaterial",
    );
  });
});

describe("mapRangeToMaterialSec -> resolveRetakeWindow の受け渡し", () => {
  it("写像の出力をそのまま食わせて窓が決まる", () => {
    const item = makeItem({ frameStart: 0, frameEnd: 299, mediaDurationSec: 30, playbackEndSec: 30 });
    const mapped = mapRangeToMaterialSec(item, SEL_30FPS, { rangeStart: 60, rangeEnd: 209 });
    expect(mapped.ok).toBe(true);
    if (!mapped.ok) return;

    const window = resolveRetakeWindow({
      startSec: mapped.startSec,
      durationSec: mapped.durationSec,
      genFps: 24,
      materialDurationSec: mapped.materialDurationSec,
      materialStartSec: mapped.materialStartSec,
    });
    expect(window.ok).toBe(true);
    if (!window.ok) return;
    // 150 プロジェクトフレーム @30fps = 5.0 秒 -> 24fps で 120 -> 切り下げて 113
    expect(window.frames).toBe(113);
    expect(window.startSec).toBe(2); // 60/30
  });
});

/** §1-123: 格子は引数（MiniMax H3 は 17n+5）。省略時は LTX の 8n+1 のまま。 */
describe("窓の格子（§1-123）", () => {
  const H3_GRID = { step: 17, offset: 5 };

  it("resolveRetakeWindow は渡した格子で切り下げ、[73, 481] へ収める", () => {
    const base = { startSec: 0, genFps: 24, materialDurationSec: 60, minFrames: 73, maxFrames: 481, grid: H3_GRID };
    const snapped = resolveRetakeWindow({ ...base, durationSec: 120 / 24 });
    expect(snapped.ok && snapped.frames).toBe(107);
    const floor = resolveRetakeWindow({ ...base, durationSec: 30 / 24 });
    expect(floor.ok && floor.frames).toBe(73);
    expect(floor.ok && floor.padded).toBe(true);
    const ceiling = resolveRetakeWindow({ ...base, durationSec: 600 / 24 });
    expect(ceiling.ok && ceiling.frames).toBe(481);
    expect(ceiling.ok && ceiling.clamped).toBe(true);
  });
});
