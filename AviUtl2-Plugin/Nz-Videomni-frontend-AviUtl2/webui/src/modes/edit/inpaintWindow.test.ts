import { describe, expect, it } from "vitest";
import {
  INPAINT_FRAMES_MAX,
  defaultInpaintFrames,
  defaultInpaintFramesOnGrid,
  placeInpaintWindow,
  projectFramesFor,
  roundUpTo17n5,
  roundUpTo8n1,
} from "./inpaintWindow";

// 台帳 §3-55 / オーナー裁定 D3: 窓の規則そのもの。純関数なので、実機ゲート
// G4（右クリックでフレーム数が埋まる／端で頭側へずれる／収まらない）の判定条件は
// 全部ここで固定できる。

describe("roundUpTo8n1", () => {
  it("rounds UP, never down", () => {
    // 切り下げにすると部分フィルタの尻尾がマスクの外へ出る、というのがこの
    // 関数が `snapRetakeWindowFrames`（切り下げ）を借りない理由そのもの。
    expect(roundUpTo8n1(10)).toBe(17);
    expect(roundUpTo8n1(16)).toBe(17);
    expect(roundUpTo8n1(18)).toBe(25);
    expect(roundUpTo8n1(120)).toBe(121);
  });
});

describe("defaultInpaintFrames", () => {
  it("clamps to the API ceiling (D12: 481 is the hard limit)", () => {
    expect(defaultInpaintFrames(0, 999)).toBe(INPAINT_FRAMES_MAX);
  });
});

describe("placeInpaintWindow", () => {
  /** 部分フィルタ 100..340（241 フレーム）／リボン 0..600。 */
  const base = { filterStart: 100, filterEnd: 340, ribbonStart: 0, ribbonEnd: 600 };

  it("shifts the window earlier when its tail would leave the ribbon", () => {
    // 部分フィルタが尻尾近く（500..560）で、窓 241 は 740 まで要る → 頭側へ。
    const placed = placeInpaintWindow({ ...base, filterStart: 500, filterEnd: 560, frames: 241 });
    expect(placed).toEqual({
      windowStart: 360, // 600 - 241 + 1
      windowEnd: 600,
      frames: 241,
      shiftedHead: true,
      coversFilter: true,
    });
  });

  it("returns null when the partial filter does not overlap the ribbon", () => {
    // 対象動画の上に載っていない部分フィルタからはマスクを作れない。
    expect(placeInpaintWindow({ ...base, ribbonStart: 400, ribbonEnd: 600, frames: 9 })).toBeNull();
    expect(placeInpaintWindow({ ...base, ribbonStart: 0, ribbonEnd: 50, frames: 9 })).toBeNull();
  });

  it("clamps to the ribbon's head when the filter starts before it", () => {
    const placed = placeInpaintWindow({
      filterStart: 10,
      filterEnd: 200,
      ribbonStart: 50,
      ribbonEnd: 600,
      frames: 121,
    });
    expect(placed).toMatchObject({ windowStart: 50, windowEnd: 170, shiftedHead: false });
  });
});

// 台帳 §1-124: MiniMax H3 の Inpainting（17n+5・[22, 345]・32 の倍数・24fps 固定）。

describe("roundUpTo17n5", () => {
  it("rounds UP onto 17n+5, leaving grid values alone", () => {
    expect(roundUpTo17n5(22)).toBe(22);
    expect(roundUpTo17n5(23)).toBe(39);
    expect(roundUpTo17n5(39)).toBe(39);
    expect(roundUpTo17n5(40)).toBe(56);
    expect(roundUpTo17n5(73)).toBe(73);
    expect(roundUpTo17n5(124)).toBe(124);
    expect(roundUpTo17n5(345)).toBe(345);
  });
});

describe("projectFramesFor", () => {
  it("rounds UP when converting to the project fps", () => {
    // 切り上げでないと、マスクの長さが 24fps 換算で F を割る。
    expect(projectFramesFor(73, 30)).toBe(92); // ceil(91.25)
    expect(projectFramesFor(73, 60)).toBe(183); // ceil(182.5)
    expect(projectFramesFor(73, 23.976)).toBe(73); // ceil(72.93)
  });
});

describe("defaultInpaintFramesOnGrid", () => {
  it("clamps to [22, 345]", () => {
    expect(defaultInpaintFramesOnGrid(10, 24)).toBe(22);
    expect(defaultInpaintFramesOnGrid(10000, 24)).toBe(345);
  });
});
