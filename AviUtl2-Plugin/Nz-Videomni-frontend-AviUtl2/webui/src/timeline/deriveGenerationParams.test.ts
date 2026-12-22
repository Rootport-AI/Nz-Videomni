import { describe, expect, it } from "vitest";
import { deriveGenerationParams } from "./deriveGenerationParams";
import type { GenerationParamLimits } from "./deriveGenerationParams";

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
    expect(result.notes.some((n) => n.includes("上限") && n.includes("1024"))).toBe(true);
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
    expect(result.notes.some((n) => n.includes("下限") && n.includes("128"))).toBe(true);
  });
});
