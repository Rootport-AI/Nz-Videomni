import { act, renderHook } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { BaseModelConstraints } from "../api/types";
import { createMockBridge } from "../bridge/mockBridge";
import { FALLBACK_APP_CONFIG } from "../modes/single/defaultConfig";
import { useGenerationForm } from "../modes/single/useGenerationForm";
import { DEFAULT_END_SOURCE_STRENGTH, DEFAULT_OVERLAP_FRAMES, DEFAULT_OVERLAP_STRENGTH } from "../modes/chained/chainUtils";
import { useChainForm } from "../modes/chained/useChainForm";
import { resolveGenerationConstraints } from "../shell/generationConstraints";
import h3Chained from "./__fixtures__/h3-chained.json";
import h3Single from "./__fixtures__/h3-single.json";
import ltxChained from "./__fixtures__/ltx-chained.json";
import ltxSingleT2v from "./__fixtures__/ltx-single-t2v.json";
import { parseRecipe } from "./recipe";
import type { RecipeLoad } from "./recipe";

// What the two forms make of a recipe beyond the round trip through the app
// (`AppShell.recipe.test.tsx`): values that go out only with a material, and
// records that are out of range or incomplete.

const H3_BLOCK: BaseModelConstraints = {
  num_frames: { step: 17, offset: 5, min: 22, max: 481 },
  dimension_multiple: 32,
  frame_rate: { min: 24, max: 24 },
  sampling: {
    num_inference_steps: { min: 1, max: 50, step: 1, default: 20 },
    shift_video: { min: 1, max: 20, step: 0.1, default: 12 },
    shift_audio: { min: 1, max: 20, step: 0.1, default: 3 },
  },
  source_audio: { strength: { min: 0, max: 1, step: 0.05, default: 0.5 } },
  chain: {
    overlap_frames: 22,
    overlap_pixel_frames: { min: 5, max: 39, step: 17, default: 22 },
    source_video: { context_frames: { min: 22, max: 73, step: 17, default: 22 } },
    latent_anchor: {
      strength: { min: 0, max: 1, step: 0.1, default: 1 },
      cap_contrast_pct: { min: 0, max: 100, step: 1, default: 20 },
      cap_color_pct: { min: 0, max: 200, step: 1, default: 100 },
      ramp_end_frame: { min: 23, default: 70, max_margin: 22 },
      anchor_window: { step: 17, min_frames: 51, fixed_below: 56 },
      formula_version: 1,
    },
  },
};
const H3 = resolveGenerationConstraints(H3_BLOCK);

/** The record with `request` fields laid over it, as the screens take it. */
function loadOf(record: { request: object }, request: object = {}): RecipeLoad {
  const parsed = parseRecipe(JSON.stringify({ ...record, request: { ...record.request, ...request } }));
  if (!parsed.ok) throw new Error(parsed.reason);
  return { recipe: parsed.recipe, controlLora: null };
}

function chainForm(recipe: RecipeLoad, constraints?: typeof H3) {
  const nativeBridge = createMockBridge({ delayMs: 0 });
  return renderHook(() => useChainForm(FALLBACK_APP_CONFIG, "p", { nativeBridge, constraints }, { recipe })).result;
}

function singleForm(load: RecipeLoad, constraints?: typeof H3) {
  const nativeBridge = createMockBridge({ delayMs: 0 });
  const { result } = renderHook(() => useGenerationForm(FALLBACK_APP_CONFIG, "p", { nativeBridge, constraints }));
  act(() => result.current.loadRecipe(load));
  return result;
}

describe("Chained from a recipe", () => {
  it("holds the values that go out only with a material", () => {
    const strengths = { conditioning_attention_strength: 0.7, reference_video_strength: 0.85 };
    expect(chainForm(loadOf(ltxChained, strengths)).current).toMatchObject({
      contextFrames: 25,
      endSourceStrength: 0.8,
      conditioningAttentionStrength: 0.7,
      referenceVideoStrength: 0.85,
    });
    const source = { source_video: { video_id: "v", context_frames: 56 } };
    expect(chainForm(loadOf(h3Chained, source), H3).current.contextFrames).toBe(56);
  });

  it("keeps the LTX-only values of a fixed-overlap record out", () => {
    const { current } = chainForm(loadOf(h3Chained, { overlap_frames: 7, overlap_strength: 0.9 }), H3);
    expect(current).toMatchObject({ overlapFrames: DEFAULT_OVERLAP_FRAMES, overlapStrength: DEFAULT_OVERLAP_STRENGTH });
    expect(current.chunkedUpsample).toBe(true);
  });

  it("turns Latent anchor off for a video that did not use it", () => {
    expect(chainForm(loadOf(h3Chained), H3).current.latentAnchor?.enabled).toBe(true);
    expect(chainForm(loadOf(h3Chained, { latent_anchor: null }), H3).current.latentAnchor?.enabled).toBe(false);
  });

  it("makes the recorded clips the user's own, so an auto-fit leaves them", () => {
    expect(chainForm(loadOf(ltxChained)).current.clips).toMatchObject([
      { prompt: "", numFrames: 121, intact: false },
      { prompt: "The train enters a tunnel.", numFrames: 97, intact: false },
      { prompt: "Snow falls.", numFrames: 145, intact: false },
    ]);
  });

  it("puts what is missing at its default and what is out of range inside it", () => {
    const { current } = chainForm(
      loadOf(ltxChained, { width: 961, height: 99_999, seed: null, end_source: null, overlap_frames: 400, clips: [{ num_frames: 100 }, {}] }),
    );
    expect(current.common.width).toBe(960);
    expect(current.common.height).toBe(current.limits.maxHeight);
    expect(current.endSourceStrength).toBe(DEFAULT_END_SOURCE_STRENGTH);
    expect(current.clips.map((clip) => (clip.numFrames - 1) % 8)).toEqual([0, 0]);
    expect(current.overlapFrames).toBeLessThan(400);
  });
});

describe("Single from a recipe", () => {
  it("holds the source audio's Strength until the sound is attached again", () => {
    const sound = { source_audio: { audio_id: "a", strength: 0.8 } };
    expect(singleForm(loadOf(h3Single, sound), H3).current.sourceAudioStrength).toBe(0.8);
    expect(singleForm(loadOf(h3Single), H3).current.sourceAudioStrength).toBe(0.5);
  });

  it("puts what is missing at its default and what is out of range inside it", () => {
    const defaults = FALLBACK_APP_CONFIG.generation_defaults;
    const wrong = { width: "x", height: 1, num_frames: 123, num_inference_steps: 999, shift_video: null, crop_output: 3 };
    const { values, cropOutput, limits } = singleForm(loadOf(h3Single, wrong), H3).current;
    expect(values).toMatchObject({ height: limits.minHeight, numFrames: 124, frameRate: 24 });
    expect(values.width).toBe(Math.round(defaults.width / 32) * 32);
    expect(values.sampling).toEqual({ numInferenceSteps: 50, shiftVideo: 12, shiftAudio: 5 });
    expect(cropOutput).toBeNull();
  });

  it("goes back to the default sampling for a video whose pi-H3 fixed it", () => {
    const { values } = singleForm(loadOf(h3Single, { pi_h3: "v15_4steps", num_inference_steps: 4 }), H3).current;
    expect(values.sampling).toEqual({ numInferenceSteps: 20, shiftVideo: 12, shiftAudio: 3 });
  });

  it("keeps the crop of the recorded size", () => {
    expect(singleForm(loadOf(ltxSingleT2v)).current.cropOutput).toEqual({ width: 960, height: 540 });
  });
});
