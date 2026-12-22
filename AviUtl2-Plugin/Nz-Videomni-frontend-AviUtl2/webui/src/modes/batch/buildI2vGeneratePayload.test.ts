import { act, renderHook } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { ConditioningImage, CropOutput } from "../../api/types";
import { dedupeLoraSpecs } from "../../lora/controlLoras";
import { parseLoraPrompt } from "../../lora/loraTags";
import { ACCELERATION_DEFAULTS } from "../../shell/accelerationSettings";
import type { AccelerationSettings } from "../../shell/accelerationSettings";
import { DYNAMIC_PROMPTS_DEFAULTS } from "../../shell/dynamicPromptsSettings";
import type { DynamicPromptsSettings } from "../../shell/dynamicPromptsSettings";
import type { NagSettings } from "../../shell/nagSettings";
import { FALLBACK_APP_CONFIG } from "../single/defaultConfig";
import { useGenerationForm } from "../single/useGenerationForm";
import { buildI2vGeneratePayload } from "./buildI2vGeneratePayload";
import type { BuildI2vGeneratePayloadParams } from "./buildI2vGeneratePayload";

// Deliberately NOT `FALLBACK_APP_CONFIG.generation_defaults`: the byte-equality
// block below drives `useGenerationForm` to exactly these values, so a future
// change to the Create defaults can neither break the comparison nor make it
// pass for the wrong reason. 768/512 are on the 64 grid and 121 is 8n+1, so the
// hook's initializer stores them verbatim.
const WIDTH = 768;
const HEIGHT = 512;
const NUM_FRAMES = 121;
const FRAME_RATE = 30;
const SEED = 42;

const BASE: BuildI2vGeneratePayloadParams = {
  prompt: "a cat riding a skateboard",
  width: WIDTH,
  height: HEIGHT,
  cropOutput: null,
  numFrames: NUM_FRAMES,
  frameRate: FRAME_RATE,
  seed: SEED,
};

const ENABLED_NAG: NagSettings = {
  text: "blurry, low quality, distorted, watermark, text",
  enabled: true,
  scale: 11.0,
  tau: 2.5,
  alpha: 0.25,
  method: "nag",
  vsfScale: 1.5,
};

const SAGE: AccelerationSettings = { ...ACCELERATION_DEFAULTS, attentionBackend: "sage" };

/** §3-153: WIDTH×HEIGHT (768×512) に対して妥当なクロップ。`setCropOutput` は
 * 与えられた値をそのまま保持する（件D 自由入力化 2026-09-16）ので、この定数が
 * 範囲内であること自体が fixture の番人。 */
const CROP: CropOutput = { width: 640, height: 384 };

const KEYFRAME: ConditioningImage = { image_id: "img-1", frame_idx: 0, strength: 0.8 };

describe("buildI2vGeneratePayload", () => {
  // D11: 共通欄はCreate画面の単発i2vとバイト等価でなければならない。参照は
  // `useGenerationForm.toGenerateRequest()` ＋ `SingleScreen`のconditioning付与
  // （参照動画無し・制御LoRA無しが前提。§3-153 でクロップは等価対象に入った）。
  describe("Single（toGenerateRequest）とのバイト等価", () => {
    function singleRequest(
      prompt: string,
      deps: { nag?: NagSettings; acceleration?: AccelerationSettings; dynamicPrompts?: DynamicPromptsSettings } = {},
      conditioningImages: ConditioningImage[] = [],
      cropOutput: CropOutput | null = null,
    ): string {
      // width/height/numFrames/frameRate/seed are driven through the hook's
      // own setters (the form has no seeded initial values since 台帳 §1-114).
      const { result } = renderHook(() => useGenerationForm(FALLBACK_APP_CONFIG, prompt, deps));
      act(() => {
        result.current.setWidth(WIDTH);
        result.current.setHeight(HEIGHT);
        result.current.setNumFrames(NUM_FRAMES);
        result.current.setFrameRate(FRAME_RATE);
        result.current.setSeed(SEED);
      });
      if (cropOutput !== null) {
        act(() => {
          result.current.setCropOutput(cropOutput);
        });
        // `setCropOutput` stores the value verbatim (free entry, 2026-09-16),
        // so the comparison is only meaningful once the hook really holds it —
        // this line is what guards the fixture against drifting out of range.
        expect(result.current.cropOutput).toEqual(cropOutput);
      }
      // The comparison is only meaningful if the hook really holds the values
      // this test compares against.
      expect(result.current.values).toMatchObject({
        width: WIDTH,
        height: HEIGHT,
        numFrames: NUM_FRAMES,
        frameRate: FRAME_RATE,
        seed: SEED,
      });
      const request = result.current.toGenerateRequest();
      return JSON.stringify(
        conditioningImages.length > 0 ? { ...request, conditioning_images: conditioningImages } : request,
      );
    }

    /** `batchRunner.processRow`と同じ前処理: 行を合成した文字列から`<lora:>`
     * タグを切り出し、残りの本文だけをビルダーへ渡す（ここでは行が空なので、
     * 合成結果＝共通プロンプトそのもの）。 */
    function batchRequest(
      prompt: string,
      extra: Partial<BuildI2vGeneratePayloadParams> = {},
      conditioningImages: ConditioningImage[] = [],
    ): string {
      const { strippedPrompt, loras: parsedLoras } = parseLoraPrompt(prompt);
      const loras = dedupeLoraSpecs(parsedLoras);
      return JSON.stringify(
        buildI2vGeneratePayload({
          ...BASE,
          prompt: strippedPrompt,
          ...(loras.length > 0 ? { loras } : {}),
          ...extra,
          ...(conditioningImages.length > 0 ? { conditioningImages } : {}),
        }),
      );
    }

    it("出力クロップON（§3-153: Createの継承値がSingleと同じ位置・同じ値で載る）", () => {
      const prompt = "a cat riding a skateboard";
      expect(batchRequest(prompt, { cropOutput: CROP })).toBe(singleRequest(prompt, {}, [], CROP));
    });

    it("全部乗せ（NAG on・sage・LoRA・conditioning_images）", () => {
      const prompt = "a cat <lora:Pixar_Toon:1.5> riding a skateboard";
      const deps = { nag: ENABLED_NAG, acceleration: SAGE };
      expect(batchRequest(prompt, deps, [KEYFRAME])).toBe(singleRequest(prompt, deps, [KEYFRAME]));
    });

    it("Dynamic Prompts on/off stays byte-identical to Single toGenerateRequest()", () => {
      const prompt = "a cat <lora:Pixar_Toon:1.5> riding a skateboard";
      expect(batchRequest(prompt, { dynamicPrompts: DYNAMIC_PROMPTS_DEFAULTS })).toBe(
        singleRequest(prompt, { dynamicPrompts: DYNAMIC_PROMPTS_DEFAULTS }),
      );
      const enabled: DynamicPromptsSettings = {
        enabled: true,
        linkSeed: true,
        writeTemplateToMetadata: false,
      };
      expect(batchRequest(prompt, { dynamicPrompts: enabled })).toBe(singleRequest(prompt, { dynamicPrompts: enabled }));
    });
  });
});
