import { describe, expect, it } from "vitest";
import { deriveGenerationParams } from "./deriveGenerationParams";
import type { GenerationParamLimits, ResolutionNote } from "./deriveGenerationParams";
import { en, ja } from "../i18n/strings";

/** Mirrors the real server config (Docs/API_REFERENCE.md §3.2 /
 * defaultConfig.ts's FALLBACK_APP_CONFIG.limits): max_height=1088 is
 * deliberately *not* a multiple of 128, which is exactly the case the
 * IC-LoRA floor-clamp test below exercises. */
const LIMITS: GenerationParamLimits = {
  minWidth: 256,
  maxWidth: 1920,
  minHeight: 128,
  maxHeight: 1088,
};

describe("deriveGenerationParams", () => {
  it("floor-clamps the upper bound to a real multiple (max_height=1088 -> 1024 for IC-LoRA)", () => {
    const result = deriveGenerationParams({
      mediaWidth: 1024,
      mediaHeight: 1080,
      projectWidth: 1920,
      projectHeight: 1080,
      isICLora: true,
      limits: LIMITS,
    });
    expect(result.height).toBe(1024);
    expect(result.clamped).toBe(true);
    expect(result.notes).toContainEqual({ kind: "limitedToMax", width: 1920, height: 1024 });
  });

  it("clamps up to the minimum when the rounded value falls below it", () => {
    const result = deriveGenerationParams({
      mediaWidth: 300,
      mediaHeight: 50,
      projectWidth: 1920,
      projectHeight: 1080,
      isICLora: false,
      limits: LIMITS,
    });
    expect(result.height).toBe(128);
    expect(result.clamped).toBe(true);
    expect(result.notes).toContainEqual({ kind: "raisedToMin", width: 256, height: 128 });
  });

  it("has a sentence for every kind of note in both languages", () => {
    const size = { width: 1280, height: 720 };
    const cases: [ResolutionNote, string, string][] = [
      [
        { kind: "fromMaterial", ...size },
        "Set from the selected material's resolution, 1280×720",
        "選択素材の解像度 1280×720 に合わせて決定",
      ],
      [
        { kind: "fromProject", ...size },
        "Set from the project settings, 1280×720",
        "プロジェクト設定 1280×720 に合わせて決定",
      ],
      [
        { kind: "roundedForICLora", multiple: 128 },
        "Rounded to a multiple of 128 for IC-LoRA",
        "IC-LoRAのため128の倍数に丸め",
      ],
      [{ kind: "rounded", multiple: 64 }, "Rounded to a multiple of 64", "64の倍数に丸め"],
      [{ kind: "limitedToMax", ...size }, "Limited to the maximum, 1280×720", "上限 1280×720 にクランプ"],
      [{ kind: "raisedToMin", ...size }, "Raised to the minimum, 1280×720", "下限 1280×720 にクランプ"],
    ];
    for (const [note, enText, jaText] of cases) {
      expect(en.single.referenceVideo.resolutionNote(note)).toBe(enText);
      expect(ja.single.referenceVideo.resolutionNote(note)).toBe(jaText);
    }
  });
});
