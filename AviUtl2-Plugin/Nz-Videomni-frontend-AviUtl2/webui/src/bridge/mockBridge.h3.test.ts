import { describe, expect, it } from "vitest";
import type { BaseModelBlock, ModelsResponse, StatusResponse } from "../api/types";
import { createMockBridge, createMockFs } from "./mockBridge";
import type { MockBridgeOptions } from "./mockBridge";

// MiniMax H3 第 2 弾 (2026-10-17): the fixture server's third base model —
// its `constraints`, its feature names, its own install knob, and the
// `POST /generate` checks it judges against the ACTIVE base model's rules.

type Bridge = ReturnType<typeof createMockBridge>;

async function listModels(bridge: Bridge): Promise<BaseModelBlock[]> {
  const res = await bridge.request("backend.request", { method: "GET", path: "/api/v1/models" });
  return ((res.body as ModelsResponse).base_models ?? []) as BaseModelBlock[];
}

async function load(bridge: Bridge, id: string) {
  return bridge.request("backend.request", {
    method: "POST",
    path: "/api/v1/pipeline/load",
    body: { base_model: id },
  });
}

function generate(bridge: Bridge, body: Record<string, unknown>) {
  return bridge.request("backend.request", { method: "POST", path: "/api/v1/generate", body });
}

const BODY = { prompt: "a cat", width: 1280, height: 704, num_frames: 124, frame_rate: 24, seed: 1 };

describe("mockBridge — MiniMax H3", () => {
  it("publishes MiniMax H3 with its constraints and feature names; LTX gets the LTX rules", async () => {
    const blocks = await listModels(createMockBridge({ delayMs: 0 }));
    const h3 = blocks.find((b) => b.id === "MiniMaxH3");
    expect(h3).toMatchObject({ display_name: "MiniMax H3", engine_family: "h3" });
    expect(h3?.constraints).toMatchObject({
      num_frames: { step: 17, offset: 5, min: 22, max: 481 },
      dimension_multiple: 32,
      frame_rate: { min: 24, max: 24 },
      keyframes: { step: 1, offset: 0 },
    });
    expect(h3?.constraints?.sampling?.num_inference_steps.default).toBe(20);
    expect(h3?.unsupported_features).toEqual(
      expect.arrayContaining(["reference_video", "nag", "keyframe_strength"]),
    );
    // §1-123: H3 runs a Retake now — `retake` left, and `constraints.retake`
    // carries the middle-audio Strength slider. LTX publishes no `retake` block.
    expect(h3?.unsupported_features).not.toContain("retake");
    expect(h3?.constraints?.retake).toEqual({ audio_strength: { min: 0, max: 1, step: 0.05, default: 0.5 } });
    // §1-125: H3 runs an Outpainting now — `outpaint` left, and
    // `constraints.outpaint` carries the source-audio Strength and mask-blur
    // sliders. LTX publishes no `outpaint` block.
    expect(h3?.unsupported_features).not.toContain("outpaint");
    expect(h3?.constraints?.outpaint).toEqual({
      audio_strength: { min: 0, max: 1, step: 0.05, default: 0.5 },
      blend_dilation_stage1: { min: 0, max: 15, step: 1, default: 1 },
    });
    // §1-106: H3 chains now — `chain` left, and the chain material it cannot
    // take is published instead; `constraints.chain` carries the fixed seam.
    // 台帳 §1-121: V2V and the opening image opened, so `v2v` and
    // `chain_start_image` left as well.
    expect(h3?.unsupported_features).not.toContain("chain");
    expect(h3?.unsupported_features).toEqual(expect.arrayContaining(["end_source", "a2v"]));
    expect(h3?.unsupported_features).not.toContain("v2v");
    expect(h3?.unsupported_features).not.toContain("chain_start_image");
    // §1-120: the per-clip A2V of the chain (its Strength slider).
    // 台帳 §1-308: the latent anchor's rules, as `GET /models` publishes them.
    expect(h3?.constraints?.chain).toEqual({
      overlap_frames: 22,
      source_audio: { strength: { min: 0, max: 1, step: 0.05, default: 0.5 } },
      latent_anchor: {
        strength: { min: 0, max: 1, step: 0.1, default: 1 },
        cap_contrast_pct: { min: 0, max: 100, step: 1, default: 20 },
        cap_color_pct: { min: 0, max: 200, step: 1, default: 100 },
        ramp_end_frame: { min: 23, default: 70, max_margin: 22 },
        anchor_window: { step: 17, min_frames: 51, fixed_below: 56 },
        formula_version: 1,
      },
    });
    expect(h3?.unsupported_features).not.toContain("multi_keyframes");
    const ltx = blocks.find((b) => b.id === "LTX23");
    expect(ltx?.constraints).toMatchObject({
      num_frames: { step: 8, offset: 1 },
      sampling: null,
      keyframes: { step: 8, offset: 1 },
    });
    expect(ltx?.constraints?.chain).toBeUndefined();
    expect(ltx?.constraints?.retake).toBeUndefined();
    expect(ltx?.constraints?.outpaint).toBeUndefined();
    expect(ltx?.unsupported_features).not.toContain("chain_start_image");
    // 台帳 §1-101: VRAM 16GB mode is H3's own — H3 does NOT publish the name,
    // both LTX engines do (which hides the Settings row there).
    expect(h3?.unsupported_features).not.toContain("vram16_mode");
    expect(ltx?.unsupported_features).toContain("vram16_mode");
    expect(blocks.find((b) => b.id === "LTX25")?.unsupported_features).toContain("vram16_mode");
    // 台帳 §1-100: the fused GGUF kernel is the other way round — H3 (no GGUF
    // weights) publishes the name, neither LTX engine does.
    expect(h3?.unsupported_features).toContain("fused_gguf_dequant_kernel");
    expect(ltx?.unsupported_features).not.toContain("fused_gguf_dequant_kernel");
    expect(blocks.find((b) => b.id === "LTX25")?.unsupported_features).not.toContain("fused_gguf_dequant_kernel");
  });

  it("follows its OWN install knob, not LTX 2.5's", async () => {
    const options: MockBridgeOptions = { delayMs: 0, ltx25Install: "full", h3Install: "none" };
    const blocks = await listModels(createMockBridge(options));
    expect(blocks.find((b) => b.id === "LTX25")).toMatchObject({ installed: true });
    expect(blocks.find((b) => b.id === "MiniMaxH3")).toMatchObject({ present: false, installed: false });
  });

  it("judges POST /generate by the ACTIVE base model's rules", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    // On LTX 2.3 a 17n+5 length and a 32-only width are refused, as before.
    expect((await generate(bridge, BODY)).status).toBe(422);

    expect((await load(bridge, "MiniMaxH3")).status).toBe(200);
    // On MiniMax H3: 8n+1 and a non-24 fps are refused…
    expect((await generate(bridge, { ...BODY, num_frames: 121 })).status).toBe(422);
    expect((await generate(bridge, { ...BODY, frame_rate: 30 })).status).toBe(422);
    expect((await generate(bridge, { ...BODY, num_inference_steps: 99 })).status).toBe(422);
    // …and its own grid, size multiple and sampling values are accepted.
    const ok = await generate(bridge, { ...BODY, num_inference_steps: 20, shift_video: 12, shift_audio: 3 });
    expect(ok.status).toBe(202);
  });

  // §1-106: H3 chains — a plain chain is accepted, and only the
  // material it declares unsupported is refused, field by field.
  function chain(bridge: Bridge, extra: Record<string, unknown> = {}, clips: unknown[] = [{ num_frames: 124 }, { num_frames: 124 }]) {
    return bridge.request("backend.request", {
      method: "POST",
      path: "/api/v1/generate/chain",
      body: { prompt: "a cat", width: 1280, height: 704, frame_rate: 24, seed: 1, clips, ...extra },
    });
  }

  it("accepts a text-only POST /generate/chain while MiniMax H3 is loaded", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    expect((await load(bridge, "MiniMaxH3")).status).toBe(200);
    const res = await chain(bridge, { num_inference_steps: 20, shift_video: 12, shift_audio: 3 });
    expect(res.status).toBe(202);
  });

  it("refuses the chain material MiniMax H3 declares (an image strength, end source, A2V)", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    expect((await load(bridge, "MiniMaxH3")).status).toBe(200);
    const cases: Array<[string, Awaited<ReturnType<typeof chain>>]> = [
      [
        "keyframe_strength",
        await chain(bridge, {}, [
          { num_frames: 124, conditioning_images: [{ image_id: "img", frame_idx: 0, strength: 1 }] },
          { num_frames: 124 },
        ]),
      ],
      ["end_source", await chain(bridge, { end_source: { image_id: "img", context_frames: 8, strength: 1 } })],
      ["a2v", await chain(bridge, { source_audio: { audio_id: "aud" } })],
    ];
    for (const [feature, res] of cases) {
      expect(res.status, feature).toBe(422);
      const error = (res.body as { error: { code: string; message: string } }).error;
      expect(error.code, feature).toBe("FEATURE_UNSUPPORTED");
      expect(error.message, feature).toContain(`'${feature}'`);
    }
  });

  // 台帳 §1-121: V2V (with the fixed 22-frame context, on one clip) and an
  // opening image with no strength are accepted on H3.
  it("accepts a V2V chain and a strength-less opening image while MiniMax H3 is loaded", async () => {
    const v2v = createMockBridge({ delayMs: 0 });
    expect((await load(v2v, "MiniMaxH3")).status).toBe(200);
    const res = await chain(v2v, { source_video: { video_id: "vid", context_frames: 22 } }, [{ num_frames: 39 }]);
    expect(res.status).toBe(202);

    const i2v = createMockBridge({ delayMs: 0 });
    expect((await load(i2v, "MiniMaxH3")).status).toBe(200);
    const res2 = await chain(i2v, {}, [
      { num_frames: 124, conditioning_images: [{ image_id: "img", frame_idx: 0 }] },
      { num_frames: 124 },
    ]);
    expect(res2.status).toBe(202);
  });

  // §1-123: a one-clip Retake with `audio_strength` (and no seam / Stage-2 /
  // `regenerate_audio`) is accepted on H3, as an LTX Retake is.
  it("accepts a Retake chain with `audio_strength` while MiniMax H3 is loaded", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    expect((await load(bridge, "MiniMaxH3")).status).toBe(200);
    const res = await chain(
      bridge,
      {
        num_inference_steps: 20,
        shift_video: 12,
        shift_audio: 3,
        retake: { video_id: "vid", window_start_sec: 1.5, audio_strength: 0.5 },
      },
      [{ num_frames: 124 }],
    );
    expect(res.status).toBe(202);
  });

  // §1-125: the H3 Outpainting body (a 32-multiple canvas, 17n+5 frames, 24
  // fps, `outpaint.source_video_id` and no `reference_video_id` / control LoRA)
  // is accepted on `/generate`.
  it("accepts an Outpainting with `outpaint.source_video_id` while MiniMax H3 is loaded", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    expect((await load(bridge, "MiniMaxH3")).status).toBe(200);
    const res = await generate(bridge, {
      prompt: "wider",
      width: 1344,
      height: 768,
      num_frames: 124,
      frame_rate: 24,
      seed: -1,
      num_inference_steps: 20,
      shift_video: 12,
      shift_audio: 3,
      outpaint: {
        pad_left: 12,
        pad_right: 20,
        pad_top: 0,
        pad_bottom: 48,
        source_video_id: "vid",
        audio_strength: 0.5,
        blend_dilation_stage1: 1,
      },
    });
    expect(res.status).toBe(202);
  });

  it("does not refuse an opening image with a strength on LTX 2.3 (the predicate is H3's declared list)", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    const res = await chain(bridge, {}, [
      { num_frames: 121, conditioning_images: [{ image_id: "img", frame_idx: 0, strength: 1 }] },
      { num_frames: 121 },
    ]);
    expect(res.status).toBe(202);
  });

  // §1-127: `nag` on H3 closes the NAG METHOD only — a VSF negative prompt
  // is accepted on `/generate` and `/generate/chain` alike, and the NAG
  // method (named, or left to the server's default) is refused as `nag`.
  describe("§1-127 negative prompt on MiniMax H3: VSF only", () => {
    const NEG = { nag_enabled: true, negative_prompt: "blurry" };
    const H3_SAMPLING = { num_inference_steps: 20, shift_video: 12, shift_audio: 3 };

    async function h3Bridge(): Promise<Bridge> {
      const bridge = createMockBridge({ delayMs: 0 });
      expect((await load(bridge, "MiniMaxH3")).status).toBe(200);
      return bridge;
    }

    function expectNagRefusal(res: Awaited<ReturnType<typeof generate>>) {
      expect(res.status).toBe(422);
      const error = (res.body as { error: { code: string; message: string } }).error;
      expect(error.code).toBe("FEATURE_UNSUPPORTED");
      expect(error.message).toContain("'nag'");
    }

    it.each([
      ["omitted", {}],
      ['"nag"', { neg_method: "nag" }],
    ] as const)("POST /generate refuses the NAG method (%s) as 'nag'", async (_label, method) => {
      expectNagRefusal(await generate(await h3Bridge(), { ...BODY, ...H3_SAMPLING, ...NEG, ...method }));
    });

    it("POST /generate accepts the VSF method", async () => {
      const res = await generate(await h3Bridge(), { ...BODY, ...H3_SAMPLING, ...NEG, neg_method: "vsf", vsf_scale: 3 });
      expect(res.status).toBe(202);
    });

    it.each([
      ["omitted", {}],
      ['"nag"', { neg_method: "nag" }],
    ] as const)("POST /generate/chain refuses the NAG method (%s) as 'nag'", async (_label, method) => {
      expectNagRefusal(await chain(await h3Bridge(), { ...H3_SAMPLING, ...NEG, ...method }));
    });

    it("POST /generate/chain accepts the VSF method", async () => {
      const res = await chain(await h3Bridge(), { ...H3_SAMPLING, ...NEG, neg_method: "vsf", vsf_scale: 3 });
      expect(res.status).toBe(202);
    });

    it("LTX 2.3 keeps accepting the NAG method on both routes", async () => {
      const single = await generate(createMockBridge({ delayMs: 0 }), {
        ...BODY,
        num_frames: 121,
        ...NEG,
        neg_method: "nag",
      });
      expect(single.status).toBe(202);
      const chained = await chain(createMockBridge({ delayMs: 0 }), { ...NEG, neg_method: "nag" }, [
        { num_frames: 121 },
        { num_frames: 121 },
      ]);
      expect(chained.status).toBe(202);
    });
  });

  // §1-107: the Ref2VA reference limits are H3's own.
  it("publishes `reference` for MiniMax H3 only (LTX publishes none)", async () => {
    const blocks = await listModels(createMockBridge({ delayMs: 0 }));
    expect(blocks.find((b) => b.id === "MiniMaxH3")?.constraints?.reference).toEqual({
      max_images: 9,
      max_videos: 3,
      max_audios: 3,
      max_total: 12,
      video_total_sec: 15,
      audio_total_sec: 15,
      clip_min_sec: 2,
    });
    expect(blocks.find((b) => b.id === "LTX23")?.constraints?.reference).toBeUndefined();
    expect(blocks.find((b) => b.id === "LTX25")?.constraints?.reference).toBeUndefined();
  });

  it("fs.probeMediaInfo returns a MockFs entry's own durationSec ahead of the global knob", async () => {
    const fs = createMockFs({
      folders: {
        "C:\\clips": [
          { name: "a.mp4", sizeBytes: 1, mtimeMs: 0, durationSec: 6 },
          { name: "b.mp4", sizeBytes: 1, mtimeMs: 0 },
        ],
      },
    });
    const bridge = createMockBridge({ delayMs: 0, fs, probeMediaInfoDurationSec: 10 });
    expect((await bridge.request("fs.probeMediaInfo", { filePath: "C:\\clips\\a.mp4" })).durationSec).toBe(6);
    expect((await bridge.request("fs.probeMediaInfo", { filePath: "C:\\clips\\b.mp4" })).durationSec).toBe(10);
    expect((await bridge.request("fs.probeMediaInfo", { filePath: "C:\\elsewhere\\c.mp4" })).durationSec).toBe(10);
  });

  // §1-107: `references` on POST /generate — LTX refuses it, H3 checks the shape.
  it("refuses `references` on LTX with 422 FEATURE_UNSUPPORTED; H3 checks the shape and stores it", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    const references = [
      { kind: "picture", id: "mock-image-1", slot: 1 },
      { kind: "video", id: "mock-video-1", slot: 2, max_sec: 7.5 },
    ];
    for (const id of ["LTX23", "LTX25"]) {
      if (id !== "LTX23") expect((await load(bridge, id)).status).toBe(200);
      const res = await generate(bridge, { ...BODY, num_frames: 121, references });
      expect(res.status).toBe(422);
      const error = (res.body as { error: { code: string; message: string } }).error;
      expect(error.code).toBe("FEATURE_UNSUPPORTED");
      expect(error.message).toContain("'references'");
      expect(blocksFeature(await listModels(bridge), id)).toContain("references");
    }
    expect(blocksFeature(await listModels(bridge), "MiniMaxH3")).not.toContain("references");

    expect((await load(bridge, "MiniMaxH3")).status).toBe(200);
    expect((await generate(bridge, { ...BODY, references: "nope" })).status).toBe(422);
    expect((await generate(bridge, { ...BODY, references: [{ kind: "image", id: "x", slot: 1 }] })).status).toBe(422);
    expect((await generate(bridge, { ...BODY, references: [{ kind: "picture", id: "", slot: 1 }] })).status).toBe(422);
    expect((await generate(bridge, { ...BODY, references: [{ kind: "picture", id: "x", slot: 0 }] })).status).toBe(422);
    expect((await generate(bridge, { ...BODY, references })).status).toBe(202);
  });

  // Ruling 107 (2026-11-23): pi-H3.
  it("publishes constraints.pi_h3 for MiniMax H3 only, and `pi_h3` in both LTX engines' unsupported_features", async () => {
    const blocks = await listModels(createMockBridge({ delayMs: 0 }));
    // Ruling 118: four choices — v1.0's two, then v1.5's two (the same values).
    const piH3 = blocks.find((b) => b.id === "MiniMaxH3")?.constraints?.pi_h3;
    expect(piH3).toEqual({
      "4steps": { num_inference_steps: 4, shift_video: 12, shift_audio: 3 },
      "2steps": { num_inference_steps: 2, shift_video: 12, shift_audio: 3 },
      v15_4steps: { num_inference_steps: 4, shift_video: 12, shift_audio: 3 },
      v15_2steps: { num_inference_steps: 2, shift_video: 12, shift_audio: 3 },
    });
    expect(Object.keys(piH3 ?? {})).toEqual(["4steps", "2steps", "v15_4steps", "v15_2steps"]);
    expect(blocksFeature(blocks, "MiniMaxH3")).not.toContain("pi_h3");
    for (const id of ["LTX23", "LTX25"]) {
      expect(blocks.find((b) => b.id === id)?.constraints?.pi_h3).toBeUndefined();
      expect(blocksFeature(blocks, id)).toContain("pi_h3");
    }
  });

  it("refuses pi_h3 on LTX (single and chain) with 422 FEATURE_UNSUPPORTED; \"off\" passes", async () => {
    for (const id of ["LTX23", "LTX25"]) {
      const bridge = createMockBridge({ delayMs: 0 });
      if (id !== "LTX23") expect((await load(bridge, id)).status).toBe(200);
      const single = await generate(bridge, { ...BODY, num_frames: 121, width: 1280, height: 704, pi_h3: "4steps" });
      expect(single.status).toBe(422);
      const error = (single.body as { error: { code: string; message: string; detail?: string } }).error;
      expect(error.code).toBe("FEATURE_UNSUPPORTED");
      expect(error.detail).toBe("pi-H3 は MiniMax H3 専用です。LTX では使えません。");
      const chained = await chain(bridge, { pi_h3: "2steps" }, [{ num_frames: 121 }]);
      expect(chained.status).toBe(422);
      expect((chained.body as { error: { code: string } }).error.code).toBe("FEATURE_UNSUPPORTED");
      const offChain = await chain(bridge, { pi_h3: "off" }, [{ num_frames: 121 }]);
      expect(offChain.body).not.toMatchObject({ error: { code: "FEATURE_UNSUPPORTED" } });
    }
  });

  it("accepts pi_h3 on MiniMax H3 with the sampling values omitted, and refuses an explicit different one", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    expect((await load(bridge, "MiniMaxH3")).status).toBe(200);
    const mismatch = await generate(bridge, { ...BODY, pi_h3: "4steps", num_inference_steps: 20 });
    expect(mismatch.status).toBe(422);
    expect((mismatch.body as { error: { code: string } }).error.code).toBe("VALIDATION_ERROR");
    expect((await generate(bridge, { ...BODY, pi_h3: "4steps", num_inference_steps: 4 })).status).toBe(202);
  });

  // Ruling 118: the two v1.5 choices, judged against their own served values.
  it("accepts v15_4steps / v15_2steps on MiniMax H3 and refuses an explicit sampling value that differs", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    expect((await load(bridge, "MiniMaxH3")).status).toBe(200);
    const mismatch = await generate(bridge, { ...BODY, pi_h3: "v15_2steps", num_inference_steps: 4 });
    expect(mismatch.status).toBe(422);
    const error = (mismatch.body as { error: { code: string; detail: Array<{ msg: string }> } }).error;
    expect(error.code).toBe("VALIDATION_ERROR");
    expect(error.detail[0]!.msg).toContain('pi_h3="v15_2steps"');
    expect(error.detail[0]!.msg).toContain("num_inference_steps=2");
    // Omitted sampling values (what the WebUI sends) pass, and so do matching ones.
    expect((await generate(bridge, { ...BODY, pi_h3: "v15_4steps" })).status).toBe(202);
  });

  it("accepts a v1.5 choice on a MiniMax H3 chain, and refuses it together with sol_vae", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    expect((await load(bridge, "MiniMaxH3")).status).toBe(200);
    const pair = await chain(bridge, { pi_h3: "v15_4steps", sol_vae: true });
    expect(pair.status).toBe(422);
    const error = (pair.body as { error: { code: string; detail: Array<{ msg: string }> } }).error;
    expect(error.detail[0]!.msg).toContain('pi_h3="v15_4steps" と sol_vae=true は同時に指定できません。');
    expect((await chain(bridge, { pi_h3: "v15_4steps" })).status).toBe(202);
  });

  it("refuses a v1.5 choice on LTX with 422 FEATURE_UNSUPPORTED, like v1.0", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    const single = await generate(bridge, { ...BODY, num_frames: 121, width: 1280, height: 704, pi_h3: "v15_4steps" });
    expect(single.status).toBe(422);
    expect((single.body as { error: { code: string } }).error.code).toBe("FEATURE_UNSUPPORTED");
    const chained = await chain(bridge, { pi_h3: "v15_2steps" }, [{ num_frames: 121 }]);
    expect(chained.status).toBe(422);
    expect((chained.body as { error: { code: string } }).error.code).toBe("FEATURE_UNSUPPORTED");
  });

  it("GET /status publishes the top-level pi_h3 block with all four choices installed", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    const res = await bridge.request("backend.request", { method: "GET", path: "/api/v1/status" });
    const body = res.body as StatusResponse;
    expect(body.pi_h3).toEqual({
      available: { "4steps": true, "2steps": true, v15_4steps: true, v15_2steps: true },
    });
    // Not inside the acceleration block (that carries only the environment's capabilities).
    expect(body.acceleration).not.toHaveProperty("pi_h3");
  });

  // 2026-11-24: Sol-H3-VAE.
  it("publishes `sol_vae` in both LTX engines' unsupported_features, not MiniMax H3's", async () => {
    const blocks = await listModels(createMockBridge({ delayMs: 0 }));
    expect(blocksFeature(blocks, "MiniMaxH3")).not.toContain("sol_vae");
    for (const id of ["LTX23", "LTX25"]) expect(blocksFeature(blocks, id)).toContain("sol_vae");
  });

  it("refuses sol_vae: true on LTX (single and chain) with 422 FEATURE_UNSUPPORTED; false passes", async () => {
    for (const id of ["LTX23", "LTX25"]) {
      const bridge = createMockBridge({ delayMs: 0 });
      if (id !== "LTX23") expect((await load(bridge, id)).status).toBe(200);
      const single = await generate(bridge, { ...BODY, num_frames: 121, width: 1280, height: 704, sol_vae: true });
      expect(single.status).toBe(422);
      const error = (single.body as { error: { code: string; detail?: string } }).error;
      expect(error.code).toBe("FEATURE_UNSUPPORTED");
      expect(error.detail).toBe("Sol-H3-VAE は MiniMax H3 専用です。LTX では使えません。");
      const chained = await chain(bridge, { sol_vae: true }, [{ num_frames: 121 }]);
      expect(chained.status).toBe(422);
      expect((chained.body as { error: { code: string } }).error.code).toBe("FEATURE_UNSUPPORTED");
      const offChain = await chain(bridge, { sol_vae: false }, [{ num_frames: 121 }]);
      expect(offChain.body).not.toMatchObject({ error: { code: "FEATURE_UNSUPPORTED" } });
    }
  });

  it("accepts sol_vae on MiniMax H3 with the sampling values sent, and refuses it together with pi_h3", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    expect((await load(bridge, "MiniMaxH3")).status).toBe(200);
    const pair = await generate(bridge, { ...BODY, pi_h3: "4steps", sol_vae: true });
    expect(pair.status).toBe(422);
    const error = (pair.body as { error: { code: string; detail: Array<{ msg: string }> } }).error;
    expect(error.code).toBe("VALIDATION_ERROR");
    expect(error.detail[0]!.msg).toContain('pi_h3="4steps" と sol_vae=true は同時に指定できません。');
    expect((await generate(bridge, { ...BODY, sol_vae: true, num_inference_steps: 20 })).status).toBe(202);
  });

  it("refuses a MiniMax H3 chain with sol_vae together with pi_h3, and accepts sol_vae alone", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    expect((await load(bridge, "MiniMaxH3")).status).toBe(200);
    const pair = await chain(bridge, { pi_h3: "2steps", sol_vae: true });
    expect(pair.status).toBe(422);
    const error = (pair.body as { error: { code: string; detail: Array<{ msg: string }> } }).error;
    expect(error.code).toBe("VALIDATION_ERROR");
    expect(error.detail[0]!.msg).toContain('pi_h3="2steps" と sol_vae=true は同時に指定できません。');
    expect((await chain(bridge, { sol_vae: true, num_inference_steps: 20, shift_video: 12, shift_audio: 3 })).status).toBe(
      202,
    );
  });

  // §1-109: a clip's own `references` on POST /generate/chain.
  it("refuses a clip's `references` on LTX with 422 FEATURE_UNSUPPORTED; H3 checks each clip's shape", async () => {
    const references = [{ kind: "picture", id: "mock-image-1", slot: 1 }];
    for (const id of ["LTX23", "LTX25"]) {
      // A fresh fixture per engine: the accepted chain below leaves a job running.
      const bridge = createMockBridge({ delayMs: 0 });
      if (id !== "LTX23") expect((await load(bridge, id)).status).toBe(200);
      const res = await chain(bridge, {}, [{ num_frames: 121 }, { num_frames: 121, references }]);
      expect(res.status, id).toBe(422);
      const error = (res.body as { error: { code: string; message: string } }).error;
      expect(error.code, id).toBe("FEATURE_UNSUPPORTED");
      expect(error.message, id).toContain("'references'");
      // An empty list is not a request.
      expect((await chain(bridge, {}, [{ num_frames: 121, references: [] }, { num_frames: 121 }])).status, id).toBe(
        202,
      );
    }

    const bridge = createMockBridge({ delayMs: 0 });
    expect((await load(bridge, "MiniMaxH3")).status).toBe(200);
    const bad = await chain(bridge, {}, [{ num_frames: 124 }, { num_frames: 124, references: [{ kind: "image", id: "x", slot: 1 }] }]);
    expect(bad.status).toBe(422);
    expect((await chain(bridge, {}, [{ num_frames: 124, references: "nope" }, { num_frames: 124 }])).status).toBe(422);
    // An empty list passes the shape check on H3 too (a fresh fixture: the
    // accepted chain below leaves a job running).
    const fresh = createMockBridge({ delayMs: 0 });
    expect((await load(fresh, "MiniMaxH3")).status).toBe(200);
    expect((await chain(fresh, {}, [{ num_frames: 124, references: [] }, { num_frames: 124 }])).status).toBe(202);
    expect((await chain(bridge, {}, [{ num_frames: 124 }, { num_frames: 124, references }])).status).toBe(202);
  });

  // §1-120: a clip's own `source_audio` on POST /generate/chain.
  it("refuses a clip's `source_audio` on LTX with 422 FEATURE_UNSUPPORTED; H3 checks its shape and the V2V clash", async () => {
    const sourceAudio = { audio_id: "mock-audio-1", strength: 0.5, offset_frames: 102 };
    for (const id of ["LTX23", "LTX25"]) {
      const bridge = createMockBridge({ delayMs: 0 });
      if (id !== "LTX23") expect((await load(bridge, id)).status).toBe(200);
      const res = await chain(bridge, {}, [{ num_frames: 121 }, { num_frames: 121, source_audio: sourceAudio }]);
      expect(res.status, id).toBe(422);
      const error = (res.body as { error: { code: string; message: string } }).error;
      expect(error.code, id).toBe("FEATURE_UNSUPPORTED");
      expect(error.message, id).toContain("'source_audio'");
    }

    const bridge = createMockBridge({ delayMs: 0 });
    expect((await load(bridge, "MiniMaxH3")).status).toBe(200);
    const bad: unknown[] = [
      { audio_id: "", strength: 0.5, offset_frames: 0 },
      { audio_id: "a", strength: 1.5, offset_frames: 0 },
      { audio_id: "a", strength: 0.5, offset_frames: -1 },
      { audio_id: "a", strength: 0.5, offset_frames: 1.5 },
      "nope",
    ];
    for (const spec of bad) {
      const res = await chain(bridge, {}, [{ num_frames: 124, source_audio: spec }, { num_frames: 124 }]);
      expect(res.status, JSON.stringify(spec)).toBe(422);
      expect((res.body as { error: { code: string } }).error.code).toBe("VALIDATION_ERROR");
    }
    // Exclusive with a V2V source.
    const v2v = await chain(bridge, { source_video: { video_id: "vid", context_frames: 22 } }, [
      { num_frames: 124, source_audio: sourceAudio },
    ]);
    expect(v2v.status).toBe(422);
    // The chain-wide `source_audio` stays refused (`a2v`).
    const top = await chain(bridge, { source_audio: { audio_id: "aud" } });
    expect(top.status).toBe(422);
    expect((top.body as { error: { message: string } }).error.message).toContain("'a2v'");
    // The defaults may be left out; the request is stored as sent.
    const ok = await chain(bridge, {}, [
      { num_frames: 124, source_audio: { audio_id: "mock-audio-1" } },
      { num_frames: 124, source_audio: sourceAudio },
    ]);
    expect(ok.status).toBe(202);
  });

  it("publishes `transformer_role` for the active H3 from the selected transformer's name (null otherwise)", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    const roleOf = async (id: string) => (await listModels(bridge)).find((b) => b.id === id)?.transformer_role;
    expect(await roleOf("LTX23")).toBeNull();
    expect((await load(bridge, "MiniMaxH3")).status).toBe(200);
    // The fixture's H3 transformer is called "default": no role.
    expect(await roleOf("MiniMaxH3")).toBeNull();
    expect(await roleOf("LTX23")).toBeNull();
  });

  it("publishes `transformer_quant_class` as \"int8\" for the active H3 (null otherwise)", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    const kindOf = async (id: string) =>
      (await listModels(bridge)).find((b) => b.id === id)?.transformer_quant_class;
    // LTX active: every entry is null, the inactive H3 included.
    expect(await kindOf("LTX23")).toBeNull();
    expect(await kindOf("MiniMaxH3")).toBeNull();
    expect((await load(bridge, "MiniMaxH3")).status).toBe(200);
    // The fixture's only H3 transformer is the int8 default.
    expect(await kindOf("MiniMaxH3")).toBe("int8");
    expect(await kindOf("LTX23")).toBeNull();
  });

  // 台帳 §1-297: keep reference latents resident.
  it("publishes `keep_reference_latents` in both LTX engines' unsupported_features, not MiniMax H3's", async () => {
    const blocks = await listModels(createMockBridge({ delayMs: 0 }));
    expect(blocksFeature(blocks, "MiniMaxH3")).not.toContain("keep_reference_latents");
    for (const id of ["LTX23", "LTX25"]) expect(blocksFeature(blocks, id)).toContain("keep_reference_latents");
  });

  it("refuses keep_reference_latents: true on LTX (single and chain) with 422 FEATURE_UNSUPPORTED; false passes", async () => {
    for (const id of ["LTX23", "LTX25"]) {
      const bridge = createMockBridge({ delayMs: 0 });
      if (id !== "LTX23") expect((await load(bridge, id)).status).toBe(200);
      const single = await generate(bridge, { ...BODY, num_frames: 121, width: 1280, height: 704, keep_reference_latents: true });
      expect(single.status).toBe(422);
      expect((single.body as { error: { code: string } }).error.code).toBe("FEATURE_UNSUPPORTED");
      const chained = await chain(bridge, { keep_reference_latents: true }, [{ num_frames: 121 }]);
      expect(chained.status).toBe(422);
      expect((chained.body as { error: { code: string } }).error.code).toBe("FEATURE_UNSUPPORTED");
      const offChain = await chain(bridge, { keep_reference_latents: false }, [{ num_frames: 121 }]);
      expect(offChain.body).not.toMatchObject({ error: { code: "FEATURE_UNSUPPORTED" } });
    }
  });

  it("accepts keep_reference_latents on MiniMax H3, single and chain", async () => {
    // One bridge per request: the fixture runs a single job at a time (409).
    const single = createMockBridge({ delayMs: 0 });
    expect((await load(single, "MiniMaxH3")).status).toBe(200);
    expect((await generate(single, { ...BODY, keep_reference_latents: true })).status).toBe(202);
    const chained = createMockBridge({ delayMs: 0 });
    expect((await load(chained, "MiniMaxH3")).status).toBe(200);
    expect((await chain(chained, { keep_reference_latents: true })).status).toBe(202);
  });

  // 台帳 §1-303: text encoder combined read.
  it("publishes `te_combined_read` in both LTX engines' unsupported_features, not MiniMax H3's", async () => {
    const blocks = await listModels(createMockBridge({ delayMs: 0 }));
    expect(blocksFeature(blocks, "MiniMaxH3")).not.toContain("te_combined_read");
    for (const id of ["LTX23", "LTX25"]) expect(blocksFeature(blocks, id)).toContain("te_combined_read");
  });

  it("refuses te_combined_read: true on LTX (single and chain) with 422 FEATURE_UNSUPPORTED; false passes", async () => {
    for (const id of ["LTX23", "LTX25"]) {
      const bridge = createMockBridge({ delayMs: 0 });
      if (id !== "LTX23") expect((await load(bridge, id)).status).toBe(200);
      const single = await generate(bridge, { ...BODY, num_frames: 121, width: 1280, height: 704, te_combined_read: true });
      expect(single.status).toBe(422);
      expect((single.body as { error: { code: string } }).error.code).toBe("FEATURE_UNSUPPORTED");
      const chained = await chain(bridge, { te_combined_read: true }, [{ num_frames: 121 }]);
      expect(chained.status).toBe(422);
      expect((chained.body as { error: { code: string } }).error.code).toBe("FEATURE_UNSUPPORTED");
      const offChain = await chain(bridge, { te_combined_read: false }, [{ num_frames: 121 }]);
      expect(offChain.body).not.toMatchObject({ error: { code: "FEATURE_UNSUPPORTED" } });
    }
  });

  it("accepts te_combined_read on MiniMax H3, single and chain", async () => {
    // One bridge per request: the fixture runs a single job at a time (409).
    const single = createMockBridge({ delayMs: 0 });
    expect((await load(single, "MiniMaxH3")).status).toBe(200);
    expect((await generate(single, { ...BODY, te_combined_read: true })).status).toBe(202);
    const chained = createMockBridge({ delayMs: 0 });
    expect((await load(chained, "MiniMaxH3")).status).toBe(200);
    expect((await chain(chained, { te_combined_read: true })).status).toBe(202);
  });

  // 裁定 113: Spark-H3.
  it("publishes `spark_h3` in both LTX engines' unsupported_features (right after sol_vae), not MiniMax H3's", async () => {
    const blocks = await listModels(createMockBridge({ delayMs: 0 }));
    expect(blocksFeature(blocks, "MiniMaxH3")).not.toContain("spark_h3");
    for (const id of ["LTX23", "LTX25"]) {
      const features = blocksFeature(blocks, id);
      expect(features[features.indexOf("sol_vae") + 1]).toBe("spark_h3");
    }
  });

  it("refuses spark_h3: true on LTX (single and chain) with 422 FEATURE_UNSUPPORTED; false passes", async () => {
    for (const id of ["LTX23", "LTX25"]) {
      const bridge = createMockBridge({ delayMs: 0 });
      if (id !== "LTX23") expect((await load(bridge, id)).status).toBe(200);
      const single = await generate(bridge, {
        ...BODY,
        num_frames: 121,
        width: 1280,
        height: 704,
        spark_h3: true,
        spark_h3_topk_ratio: 0.2,
        spark_h3_full_steps: 2,
      });
      expect(single.status).toBe(422);
      const error = (single.body as { error: { code: string; message: string; detail?: string } }).error;
      expect(error.code).toBe("FEATURE_UNSUPPORTED");
      expect(error.detail).toBe("Spark-H3 は MiniMax H3 専用です。LTX では使えません。");
      const chained = await chain(
        bridge,
        { spark_h3: true, spark_h3_topk_ratio: 0.2, spark_h3_full_steps: 2 },
        [{ num_frames: 121 }],
      );
      expect(chained.status).toBe(422);
      expect((chained.body as { error: { code: string } }).error.code).toBe("FEATURE_UNSUPPORTED");
      const offChain = await chain(bridge, { spark_h3: false }, [{ num_frames: 121 }]);
      expect(offChain.body).not.toMatchObject({ error: { code: "FEATURE_UNSUPPORTED" } });
    }
  });

  // 台帳 §1-298: keep the text encoder's conditioning cached.
  it("does NOT publish `keep_text_conditioning` in any engine's unsupported_features (台帳 §1-299)", async () => {
    const blocks = await listModels(createMockBridge({ delayMs: 0 }));
    for (const id of ["MiniMaxH3", "LTX23", "LTX25"]) expect(blocksFeature(blocks, id)).not.toContain("keep_text_conditioning");
  });

  it("accepts keep_text_conditioning: true on LTX (single and chain)", async () => {
    for (const id of ["LTX23", "LTX25"]) {
      const single = createMockBridge({ delayMs: 0 });
      if (id !== "LTX23") expect((await load(single, id)).status).toBe(200);
      expect(
        (await generate(single, { ...BODY, num_frames: 121, width: 1280, height: 704, keep_text_conditioning: true })).status,
      ).toBe(202);
      // The chain may still 422 on this fixture's own clip rules; what matters
      // is that the key is not what it refuses, and that it changes nothing.
      const loaded = async () => {
        const b = createMockBridge({ delayMs: 0 });
        if (id !== "LTX23") expect((await load(b, id)).status).toBe(200);
        return b;
      };
      const withKey = await chain(await loaded(), { keep_text_conditioning: true }, [{ num_frames: 121 }]);
      const withoutKey = await chain(await loaded(), {}, [{ num_frames: 121 }]);
      expect(withKey.body).not.toMatchObject({ error: { code: "FEATURE_UNSUPPORTED" } });
      expect(withKey.status).toBe(withoutKey.status);
    }
  });

  it("accepts keep_text_conditioning on MiniMax H3, single and chain", async () => {
    // One bridge per request: the fixture runs a single job at a time (409).
    const single = createMockBridge({ delayMs: 0 });
    expect((await load(single, "MiniMaxH3")).status).toBe(200);
    expect((await generate(single, { ...BODY, keep_text_conditioning: true })).status).toBe(202);
    const chained = createMockBridge({ delayMs: 0 });
    expect((await load(chained, "MiniMaxH3")).status).toBe(200);
    expect((await chain(chained, { keep_text_conditioning: true })).status).toBe(202);
  });

  // 台帳 §3-280 (r): MiniMax H3 refuses empty and whitespace-only prompts
  // across every mode (plain /generate, Outpainting, Inpainting, plain Chain
  // and Retake) with 422 VALIDATION_ERROR.
  describe("台帳 §3-280 — empty and whitespace-only prompt rejection on MiniMax H3", () => {
    it.each(["", "   "] as const)(
      "rejects %j across plain /generate, Outpainting, Inpainting, Chain and Retake with 422 VALIDATION_ERROR",
      async (badPrompt) => {
        const bridge = createMockBridge({ delayMs: 0 });
        expect((await load(bridge, "MiniMaxH3")).status).toBe(200);

        const plain = await generate(bridge, { ...BODY, prompt: badPrompt });
        expect(plain.status).toBe(422);
        expect((plain.body as { error: { code: string } }).error.code).toBe("VALIDATION_ERROR");

        const outpaint = await generate(bridge, {
          ...BODY,
          prompt: badPrompt,
          width: 1344,
          height: 768,
          outpaint: {
            pad_left: 12,
            pad_right: 20,
            pad_top: 0,
            pad_bottom: 48,
            source_video_id: "vid",
            audio_strength: 0.5,
            blend_dilation_stage1: 1,
          },
        });
        expect(outpaint.status).toBe(422);
        expect((outpaint.body as { error: { code: string } }).error.code).toBe("VALIDATION_ERROR");

        const inpaint = await generate(bridge, {
          ...BODY,
          prompt: badPrompt,
          inpaint: {
            mask_video_id: "mask",
            source_video_id: "vid",
            window_start_sec: 0,
            audio_strength: 0.5,
            blend_dilation_stage1: 1,
          },
        });
        expect(inpaint.status).toBe(422);
        expect((inpaint.body as { error: { code: string } }).error.code).toBe("VALIDATION_ERROR");

        const chained = await chain(bridge, { prompt: badPrompt });
        expect(chained.status).toBe(422);
        expect((chained.body as { error: { code: string } }).error.code).toBe("VALIDATION_ERROR");

        const retake = await chain(
          bridge,
          { prompt: badPrompt, retake: { video_id: "vid", window_start_sec: 1.5, audio_strength: 0.5 } },
          [{ num_frames: 124 }],
        );
        expect(retake.status).toBe(422);
        expect((retake.body as { error: { code: string } }).error.code).toBe("VALIDATION_ERROR");
      },
    );

    it("checks each clip's composed prompt on Chain (empty clip fails 422; all non-empty passes 202)", async () => {
      const bridge = createMockBridge({ delayMs: 0 });
      expect((await load(bridge, "MiniMaxH3")).status).toBe(200);

      const partial = await chain(bridge, { prompt: "   " }, [
        { num_frames: 124, prompt: "a cat" },
        { num_frames: 124 },
      ]);
      expect(partial.status).toBe(422);
      expect((partial.body as { error: { code: string } }).error.code).toBe("VALIDATION_ERROR");

      const complete = await chain(bridge, { prompt: "   " }, [
        { num_frames: 124, prompt: "a cat" },
        { num_frames: 124, prompt: "a dog" },
      ]);
      expect(complete.status).toBe(202);
    });
  });
});

function blocksFeature(blocks: BaseModelBlock[], id: string): string[] {
  return blocks.find((b) => b.id === id)?.unsupported_features ?? [];
}
