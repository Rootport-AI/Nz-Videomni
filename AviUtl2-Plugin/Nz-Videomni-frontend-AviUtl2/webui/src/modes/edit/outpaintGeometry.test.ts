import { describe, expect, it } from "vitest";
import {
  centerPads,
  clampPad,
  comfortTokenEstimate,
  featherWidthPx,
  isOverComfortBudget,
  MAX_PAD,
  maxNumFrames,
  MIN_INNER_SIDE,
  outpaintReasons,
  stage2FromStage1,
} from "./outpaintGeometry";
import type { OutpaintReasonsInput } from "./outpaintGeometry";

describe("pad の範囲クランプ（0 起点・1px 刻み・スナップしない）", () => {
  // 2026-08-11 オーナー決定の中核。ここが緑である限り「指定した値と違う値が
  // 出てくる」ことは起こらない。
  it("128 の倍数でない値もそのまま通る（自動スナップをしない）", () => {
    expect(clampPad(7)).toBe(7);
    expect(clampPad(10)).toBe(10);
    expect(clampPad(20)).toBe(20);
    expect(clampPad(127)).toBe(127);
    expect(clampPad(129)).toBe(129);
  });

  it("負値は 0、上限は定数 4096（対辺には依存しない）", () => {
    expect(clampPad(-1)).toBe(0);
    expect(clampPad(-500)).toBe(0);
    // 第2弾: 上限は API のパッド上限そのもの。元動画の大きさも対辺の値も
    // 関係しない —— 4096 を超えるキャンバスは理由コードが止める。
    expect(clampPad(99_999)).toBe(MAX_PAD);
    expect(clampPad(MAX_PAD)).toBe(MAX_PAD);
    expect(clampPad(MAX_PAD + 1)).toBe(MAX_PAD);
  });
});

describe("centerPads（センタリングを入にした瞬間の等分・2026-08-12）", () => {
  it("奇数の合計は切り捨てる（1px 消えるのは許容済み）", () => {
    // 10 + 21 = 31 -> 15/15。合計は 30 になる。
    expect(centerPads({ left: 10, right: 21, top: 0, bottom: 0 })).toEqual({
      left: 15,
      right: 15,
      top: 0,
      bottom: 0,
    });
  });
});

describe("maxNumFrames", () => {
  it("8n+1 でない積は切り捨てて 8n+1 に丸める", () => {
    expect(maxNumFrames(1, 24)).toBe(17); // 24 -> 17
    expect(maxNumFrames(3, 30)).toBe(89); // 90 -> 89
    expect(maxNumFrames(12.3, 30)).toBe(369); // 369 = 8*46+1
  });
});

describe("快適上限（警告のみ・ブロックではない）", () => {
  it("推定トークン数は ⌊幅/32⌋*⌊高さ/32⌋*潜在フレーム数", () => {
    // 1280x768 = 40*24 = 960 マス。潜在 13 コマで 12480。
    expect(comfortTokenEstimate(1280, 768, 97)).toBe(12_480);
    // 1920x1088 = 60*34 = 2040 マス。潜在 21 コマで 42840。
    expect(comfortTokenEstimate(1920, 1088, 161)).toBe(42_840);
  });

  it("ちょうど予算どおりは超過ではない（境界は `>`）", () => {
    // 1920x1088 = 2040 マス、潜在 22 コマ（169 フレーム）でちょうど 44880。
    expect(comfortTokenEstimate(1920, 1088, 169)).toBe(44_880);
    expect(isOverComfortBudget(1920, 1088, 169, 44_880)).toBe(false);
    expect(isOverComfortBudget(1920, 1088, 169, 44_879)).toBe(true);
  });
});

describe("マスクブラー（膨張段数 <-> 実寸ピクセル）", () => {
  it("実寸は 段数 × キャンバス長辺 ÷ 64", () => {
    // 既定の 5 段・1920px 長辺 = 150px —— `OutpaintPreview` に直書きされていた
    // 旧定数と一致する（この式はその定数の一般化なので、ここがずれたら
    // プレビューの破線も凡例の数字もずれる）。
    expect(featherWidthPx(5, 1920)).toBe(150);
    expect(featherWidthPx(5, 1280)).toBe(100);
    expect(featherWidthPx(1, 1280)).toBe(20);
    expect(featherWidthPx(15, 1280)).toBe(300);
  });

  it("stage 1 が 0 のときだけ stage 2 も 0、それ以外は下限 1", () => {
    expect(stage2FromStage1(0)).toBe(0);
    expect(stage2FromStage1(1)).toBe(1); // round(0.4)=0 だが下限で 1
    expect(stage2FromStage1(2)).toBe(1);
    expect(stage2FromStage1(-3)).toBe(0);
    expect(stage2FromStage1(Number.NaN)).toBe(0);
  });
});

describe("outpaintReasons", () => {
  const READY: OutpaintReasonsInput = {
    prompt: "a wide shot of a city",
    sourceStatus: "ready",
    sourceVideoId: "vid-1",
    sourceTrimFailed: false,
    sourceWidth: 1265,
    sourceHeight: 720,
    sourceDurationSec: 8,
    pads: { left: 7, right: 8, top: 24, bottom: 24 },
    numFrames: 97,
    maxNumFrames: 185,
    hasOutpaintLora: true,
  };

  it("プロンプトが空白だけなら promptEmpty", () => {
    expect(outpaintReasons({ ...READY, prompt: "   " })).toContain("promptEmpty");
  });

  it("ソース未設定・アップロード中・失敗をそれぞれ区別する", () => {
    expect(outpaintReasons({ ...READY, sourceStatus: "idle", sourceVideoId: null })).toContain("sourceMissing");
    expect(outpaintReasons({ ...READY, sourceStatus: "uploading", sourceVideoId: null })).toContain("sourceUploading");
    expect(outpaintReasons({ ...READY, sourceStatus: "error", sourceVideoId: null })).toContain("sourceUploadFailed");
  });

  it("トリム失敗は生成ブロック", () => {
    expect(outpaintReasons({ ...READY, sourceTrimFailed: true })).toContain("sourceTrimFailed");
  });

  it(`元動画が ${MIN_INNER_SIDE}px 未満なら innerTooSmall`, () => {
    expect(outpaintReasons({ ...READY, sourceHeight: 200, pads: { left: 7, right: 8, top: 28, bottom: 28 } })).toContain(
      "innerTooSmall",
    );
    expect(outpaintReasons({ ...READY, sourceWidth: 255, sourceHeight: 256, pads: { left: 0, right: 1, top: 0, bottom: 0 } })).toContain(
      "innerTooSmall",
    );
    expect(outpaintReasons({ ...READY, sourceWidth: 256, sourceHeight: 256, pads: { left: 0, right: 128, top: 0, bottom: 0 } })).not.toContain(
      "innerTooSmall",
    );
  });

  it("num_frames が 8n+1 でない・上限超え・下限割れなら numFramesOffGrid", () => {
    expect(outpaintReasons({ ...READY, numFrames: 100 })).toEqual(["numFramesOffGrid"]);
    // 上限は元動画の長さから毎回導出される値（state に持たない）。
    expect(outpaintReasons({ ...READY, numFrames: 193, maxNumFrames: 185 })).toEqual(["numFramesOffGrid"]);
    expect(outpaintReasons({ ...READY, numFrames: 1 })).toEqual(["numFramesOffGrid"]);
    expect(outpaintReasons({ ...READY, numFrames: 185 })).toEqual([]);
  });

  // --- 128 の格子（2026-08-11・パッド 1px 刻み化の中核） --------------------
  // 値の自動スナップをやめた代わりに、格子から外れたキャンバスはここで止める。
  // 幅と高さを別コードにしてあるのは仕様（片方だけ直すと片方の行だけ消える）。

  it("寸法不明のあいだは格子コードを出さない（mediaInfoUnknown が先に止める）", () => {
    const reasons = outpaintReasons({ ...READY, sourceWidth: 0, sourceHeight: 0, sourceDurationSec: 0 });
    expect(reasons).toContain("mediaInfoUnknown");
    expect(reasons).not.toContain("canvasWidthOffGrid");
    expect(reasons).not.toContain("canvasHeightOffGrid");
    expect(reasons).not.toContain("canvasWidthTooLarge");
    expect(reasons).not.toContain("canvasHeightTooLarge");
  });

  // --- 4096 の上限（2026-08-11 第2弾） -------------------------------------
  // 対辺連動をやめ、入力部品では 4096 超を止めなくなったので、ここが唯一の関門に
  // なった。格子と同じく幅・高さは別コードで、拡張後キャンバスを測る。

  it("パッドを盛って幅が 4096 を超えたら canvasWidthTooLarge", () => {
    // 1265 + 2000 + 959 = 4224（=128×33 なので格子は合っている＝TooLarge 単独で
    // 出る）。対辺連動を廃止したことで初めて到達できるようになった経路の回帰。
    const reasons = outpaintReasons({ ...READY, pads: { left: 2000, right: 959, top: 24, bottom: 24 } });
    expect(reasons).toEqual(["canvasWidthTooLarge"]);
  });
});

// §1-125 MiniMax H3: the grids come in as arguments; their defaults are LTX's,
// so every call above (which passes none) is the LTX result unchanged.
describe("§1-125: 格子を引数で受ける（既定は LTX の値）", () => {
  const H3_GRID = { step: 17, offset: 5 };
  const H3_READY: OutpaintReasonsInput = {
    prompt: "a wide shot of a city",
    sourceStatus: "ready",
    sourceVideoId: "vid-1",
    sourceTrimFailed: false,
    sourceWidth: 1280,
    sourceHeight: 720,
    sourceDurationSec: 8,
    pads: { left: 12, right: 20, top: 0, bottom: 48 }, // 1312 x 768
    numFrames: 124,
    maxNumFrames: 192,
    hasOutpaintLora: false,
    canvasMultiple: 32,
    frameGrid: H3_GRID,
    minNumFrames: 22,
    requireLora: false,
  };

  it("maxNumFrames は 17n+5 に切り下げ、下限は 22", () => {
    expect(maxNumFrames(8, 24, H3_GRID, 22)).toBe(192); // 192 = 17*11+5
    expect(maxNumFrames(5, 24, H3_GRID, 22)).toBe(107); // 120 -> 107
    expect(maxNumFrames(0.5, 24, H3_GRID, 22)).toBe(22);
    expect(maxNumFrames(0, 24, H3_GRID, 22)).toBe(22);
    // 既定は LTX の 8n+1・9 のまま。
    expect(maxNumFrames(5, 24)).toBe(maxNumFrames(5, 24, { step: 8, offset: 1 }, 9));
  });

  it("キャンバスは 32 の格子で測る（128 に乗らない 1312 も通り、32 から外れれば止まる）", () => {
    expect(outpaintReasons({ ...H3_READY, pads: { left: 13, right: 20, top: 0, bottom: 48 } })).toEqual([
      "canvasWidthOffGrid",
    ]);
    expect(outpaintReasons({ ...H3_READY, pads: { left: 12, right: 20, top: 1, bottom: 48 } })).toEqual([
      "canvasHeightOffGrid",
    ]);
  });

  it("フレーム数は 17n+5 と下限 22 で測る", () => {
    expect(outpaintReasons({ ...H3_READY, numFrames: 121 })).toEqual(["numFramesOffGrid"]); // 8n+1 だが 17n+5 ではない
    expect(outpaintReasons({ ...H3_READY, numFrames: 5 })).toEqual(["numFramesOffGrid"]); // 格子上だが下限未満
    expect(outpaintReasons({ ...H3_READY, numFrames: 22 })).toEqual([]);
  });
});
