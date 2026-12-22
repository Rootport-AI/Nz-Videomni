import { describe, expect, it } from "vitest";
import type { NagSettings } from "../../shell/nagSettings";
import { ACCELERATION_DEFAULTS } from "../../shell/accelerationSettings";
import { DYNAMIC_PROMPTS_DEFAULTS } from "../../shell/dynamicPromptsSettings";
import { buildA2vChainPayload, composeRowPrompt, type BuildA2vChainPayloadParams } from "./buildA2vChainPayload";

describe("composeRowPrompt", () => {
  it("行プロンプトが空(空白のみ含む)なら常に共通プロンプトのみ（modeを問わない）", () => {
    expect(composeRowPrompt("common", "", "add")).toBe("common");
    expect(composeRowPrompt("common", "   ", "replace")).toBe("common");
  });

  it("add: 共通プロンプトの末尾に行プロンプトを追記する", () => {
    expect(composeRowPrompt("common", "row", "add")).toBe("common row");
    expect(composeRowPrompt("", "row", "add")).toBe("row");
  });

  it("replace: 行プロンプトのみを使う（共通プロンプトを丸ごと置換）", () => {
    expect(composeRowPrompt("common", "row", "replace")).toBe("row");
  });
});

describe("buildA2vChainPayload", () => {
  const base: BuildA2vChainPayloadParams = {
    audioId: "audio-1",
    numFrames: 121,
    prompt: "a cat talking",
    width: 768,
    height: 512,
    frameRate: 24,
    seed: 42,
    chunkedUpsample: true,
  };

  it("useAdapter=trueならreference_video_idが付く。強度は1.0未満のときだけ付く", () => {
    const p1 = buildA2vChainPayload({ ...base, useAdapter: true, referenceVideoId: "vid-1" });
    expect(p1.reference_video_id).toBe("vid-1");
    expect(p1).not.toHaveProperty("conditioning_attention_strength");
    expect(p1).not.toHaveProperty("reference_video_strength");

    const p2 = buildA2vChainPayload({
      ...base,
      useAdapter: true,
      referenceVideoId: "vid-1",
      controlAdherence: 0.6,
      referenceStrength: 0.9,
    });
    expect(p2.conditioning_attention_strength).toBe(0.6);
    expect(p2.reference_video_strength).toBe(0.9);

    const p3 = buildA2vChainPayload({
      ...base,
      useAdapter: true,
      referenceVideoId: "vid-1",
      controlAdherence: 1.0,
      referenceStrength: 1.0,
    });
    expect(p3).not.toHaveProperty("conditioning_attention_strength");
    expect(p3).not.toHaveProperty("reference_video_strength");
  });

  // NAG (2026-07-28): the additive `nagRequestFields(params.nag)` spread,
  // placed immediately after `negative_prompt` in the payload literal.
  describe("nag", () => {
    const ENABLED_NAG: NagSettings = {
      text: "blurry, low quality, distorted, watermark, text",
      enabled: true,
      scale: 11.0,
      tau: 2.5,
      alpha: 0.25,
      method: "nag",
      vsfScale: 1.5,
    };

    it("without nag: JSON.stringify is byte-identical to a payload literally built without any NAG fields (key order + absence)", () => {
      const payload = buildA2vChainPayload(base);
      const expected = {
        prompt: "a cat talking",
        negative_prompt: "",
        width: 768,
        height: 512,
        crop_output: null,
        frame_rate: 24,
        num_inference_steps: 8,
        guidance_scale: 1.0,
        seed: 42,
        pipeline: "distilled",
        overlap_frames: 3,
        overlap_strength: 0.5,
        clips: [{ num_frames: 121 }],
        source_audio: { audio_id: "audio-1" },
        chunked_upsample: true,
        stage2_window: "full_length",
      };
      expect(JSON.stringify(payload)).toBe(JSON.stringify(expected));
    });

    it("with enabled nag: negative_prompt is overridden by nag.text, and the 6 nag_*/neg_method/vsf_scale keys appear right after it", () => {
      const payload = buildA2vChainPayload({ ...base, negativePrompt: "old negative", nag: ENABLED_NAG });
      expect(payload.negative_prompt).toBe(ENABLED_NAG.text);
      expect(payload.nag_enabled).toBe(true);
      expect(payload.nag_scale).toBe(11.0);
      expect(payload.nag_tau).toBe(2.5);
      expect(payload.nag_alpha).toBe(0.25);
      expect(payload.neg_method).toBe("nag");
      expect(payload.vsf_scale).toBe(1.5);

      // Key-order proof: negative_prompt, then the 6 additive keys, in that order.
      const keys = Object.keys(payload);
      const idx = keys.indexOf("negative_prompt");
      expect(keys.slice(idx, idx + 7)).toEqual([
        "negative_prompt",
        "nag_enabled",
        "nag_scale",
        "nag_tau",
        "nag_alpha",
        "neg_method",
        "vsf_scale",
      ]);
    });
  });

  // Acceleration (2026-07-31): the additive
  // `accelerationRequestFields(params.acceleration)` spread, LAST in the
  // payload literal.
  describe("acceleration", () => {
    it("sage: exactly one key more, appended at the end", () => {
      const baseline = buildA2vChainPayload(base);
      const sage = buildA2vChainPayload({
        ...base,
        acceleration: { ...ACCELERATION_DEFAULTS, attentionBackend: "sage" },
      });
      expect(sage.attention_backend).toBe("sage");
      expect(Object.keys(sage)).toEqual([...Object.keys(baseline), "attention_backend"]);
    });

    it("adds dynamic_prompts_* fields only when Dynamic Prompts is enabled", () => {
      const baseline = buildA2vChainPayload(base);
      expect(JSON.stringify(buildA2vChainPayload({ ...base, dynamicPrompts: DYNAMIC_PROMPTS_DEFAULTS }))).toBe(
        JSON.stringify(baseline),
      );
      const enabled = buildA2vChainPayload({
        ...base,
        dynamicPrompts: { enabled: true, linkSeed: true, writeTemplateToMetadata: false },
      });
      expect(enabled).toMatchObject({
        dynamic_prompts_enabled: true,
        dynamic_prompts_link_seed: true,
        dynamic_prompts_write_template: false,
      });
    });
  });
});
