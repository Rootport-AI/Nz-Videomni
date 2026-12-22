import { describe, expect, it } from "vitest";
import type { GenerateChainRequest } from "../../api/types";
import type { UseChainFormResult } from "../chained/useChainForm";
import type { ChainSnapshotSource } from "./chainSnapshot";
import { buildI2vLongTemplate, buildRowPayload } from "./buildI2vLongPayload";

/**
 * Compile-time pin for the ONLY coupling this feature has to the Chain screen:
 * the real `UseChainFormResult` must stay structurally assignable to
 * `ChainSnapshotSource`. A Chain refactor that renames a required field, or
 * retypes any field, fails `npm run typecheck` here instead of silently breaking
 * the batch at runtime. Type-only import — no `modes/chained/` code is pulled in.
 */
type ChainFormSatisfiesSnapshot = UseChainFormResult extends ChainSnapshotSource ? true : never;
// `never` にはどんな値も代入できないので、代入不能になった時点で型検査が落ちる。
const chainFormSatisfiesSnapshot: ChainFormSatisfiesSnapshot = true;
void chainFormSatisfiesSnapshot;

/** A "everything the Chain form can possibly emit" request — every optional
 * field of `GenerateChainRequest` present — so the key-set pin below actually
 * has something to detect a regression against. Key order matches
 * `chainUtils.buildChainRequest`'s emission order. */
function fullBase(): GenerateChainRequest {
  return {
    prompt: "base prompt",
    width: 768,
    height: 512,
    frame_rate: 24,
    seed: 42,
    overlap_frames: 3,
    overlap_strength: 0.5,
    clips: [
      { num_frames: 121, conditioning_images: [{ image_id: "img-chain-start", frame_idx: 0, strength: 1.0 }] },
      { num_frames: 121, prompt: "clip 1 own prompt" },
      { num_frames: 97 },
    ],
    chunked_upsample: true,
    negative_prompt: "worst quality",
    nag_enabled: true,
    nag_scale: 5,
    nag_tau: 2.5,
    nag_alpha: 0.25,
    neg_method: "vsf",
    vsf_scale: 1.5,
    // Acceleration (2026-07-31): the Chain form emits this right after the
    // NAG/VSF block, and this batch must pass it through verbatim — it has
    // NO source changes of its own for this feature.
    attention_backend: "sage",
    crop_output: { width: 704, height: 480 },
    source_video: { video_id: "vid-1", context_frames: 41 },
    // §1-16 長尺A2V: `buildChainRequest` emits this right after `source_video`.
    // Both slots filled at once is not a state the Chain form can reach (they are
    // mutually exclusive), but the template must strip BOTH regardless.
    source_audio: { audio_id: "aud-1" },
    loras: [{ name: "style", strength: 1.0 }],
    reference_video_id: "ref-1",
    conditioning_attention_strength: 0.8,
    reference_video_strength: 0.9,
    // 素材（末尾）v2: `buildChainRequest` emits this right after
    // `source_audio`. Like the two slots above it is mutually exclusive with
    // them on the real form, but the template must strip it regardless.
    end_source: { video_id: "end-1", context_frames: 72, strength: 1.0 },
  };
}

/** The minimal, realistic scratch-mode base (no source video, no start frame,
 * no LoRAs) — the shape the batch actually sees most of the time. */
function scratchBase(): GenerateChainRequest {
  return {
    prompt: "a cat",
    width: 768,
    height: 512,
    frame_rate: 24,
    seed: -1,
    overlap_frames: 3,
    overlap_strength: 0.5,
    clips: [{ num_frames: 121 }, { num_frames: 121 }],
    chunked_upsample: true,
  };
}

describe("buildI2vLongTemplate", () => {
  it("回帰ピン: template のキー集合そのもの（未知キーの出現・既知キーの消失を検知する）", () => {
    const template = buildI2vLongTemplate({ base: fullBase() });
    // `GenerateChainRequest` に新しいフィールドが生えて Chain 画面が送るように
    // なったとき、それをバッチが素通ししている（＝ここに現れる）ことを目視で
    // 確認するためのピン。落ちたら「意図した追加か」を判断して更新する。
    expect(Object.keys(template)).toEqual([
      "prompt",
      "width",
      "height",
      "frame_rate",
      "seed",
      "overlap_frames",
      "overlap_strength",
      "clips",
      "chunked_upsample",
      "negative_prompt",
      "nag_enabled",
      "nag_scale",
      "nag_tau",
      "nag_alpha",
      "neg_method",
      "vsf_scale",
      "attention_backend",
      "crop_output",
      "loras",
      // §1-15 参照動画: `reference_video_id` とその強度2種はここに現れない
      // （テンプレート化の時点で剥がすため）。素材（末尾）の `end_source`
      // も同じ理由で現れない。
    ]);
  });
});

describe("buildRowPayload", () => {
  const template = buildI2vLongTemplate({ base: scratchBase() });
  /** The common "no row prompt" call — image only, add mode. */
  const withImage = (imageId: string) => buildRowPayload(template, { imageId, rowPrompt: "", promptMode: "add" });

  it("clip0にのみ frame_idx=0 / strength=1.0 の画像を1点載せる", () => {
    const request = withImage("img-row-1");
    expect(request.clips[0]?.conditioning_images).toEqual([{ image_id: "img-row-1", frame_idx: 0, strength: 1.0 }]);
    expect(request.clips[1]?.conditioning_images).toBeUndefined();
    expect("conditioning_images" in request.clips[1]!).toBe(false);
  });

  it("台帳 §1-121: omitStrength なら clip0 の画像に strength キーそのものを付けない（未指定は従来どおり 1.0）", () => {
    const omitted = buildRowPayload(template, { imageId: "img-row-1", rowPrompt: "", promptMode: "add", omitStrength: true });
    expect(omitted.clips[0]?.conditioning_images).toEqual([{ image_id: "img-row-1", frame_idx: 0 }]);
    expect("strength" in omitted.clips[0]!.conditioning_images![0]!).toBe(false);
    const explicitFalse = buildRowPayload(template, {
      imageId: "img-row-1",
      rowPrompt: "",
      promptMode: "add",
      omitStrength: false,
    });
    expect(explicitFalse).toEqual(withImage("img-row-1"));
  });

  it("行プロンプトをmodeに従って共通プロンプトへ合成する（3分岐）", () => {
    expect(buildRowPayload(template, { imageId: "i", rowPrompt: "in the rain", promptMode: "add" }).prompt).toBe(
      "a cat in the rain",
    );
    expect(buildRowPayload(template, { imageId: "i", rowPrompt: "a dog", promptMode: "replace" }).prompt).toBe("a dog");
    // 行プロンプトが空ならmodeを問わず共通プロンプトそのまま。
    expect(buildRowPayload(template, { imageId: "i", rowPrompt: "   ", promptMode: "replace" }).prompt).toBe("a cat");
  });

  it("行プロンプトはclip個別プロンプトを書き換えない（案A）", () => {
    const withClipPrompt = buildI2vLongTemplate({ base: fullBase() });
    const request = buildRowPayload(withClipPrompt, { imageId: "i", rowPrompt: "a dog", promptMode: "replace" });
    expect(request.prompt).toBe("a dog");
    expect(request.clips[1]?.prompt).toBe("clip 1 own prompt");
  });

  it("template を一切変更しない（コピーオンライト）", () => {
    const pristine = structuredClone(template);
    buildRowPayload(template, { imageId: "img-row-1", rowPrompt: "in the rain", promptMode: "add" });
    expect(template).toEqual(pristine);
    expect("conditioning_images" in template.clips[0]!).toBe(false);
    expect(template.prompt).toBe("a cat");
  });
});
