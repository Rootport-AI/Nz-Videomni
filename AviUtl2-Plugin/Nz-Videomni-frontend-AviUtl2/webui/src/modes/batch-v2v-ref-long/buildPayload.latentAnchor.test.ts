import { describe, expect, it } from "vitest";
import type { GenerateChainRequest } from "../../api/types";
import { createInitialState } from "../single/referenceRules";
import type { ReferenceRules } from "../single/referenceRules";
import { buildRowRequest, buildV2vRefLongTemplate, rowUploadTargets, uploadKey } from "./buildPayload";
import type { RowRequestSettings } from "./buildPayload";
import type { RowPlan } from "./types";

// 台帳 §1-308: the template comes from the Chain form's `buildRequest()`, so
// it may carry `latent_anchor`, and every row keeps it exactly as built. 裁定
// 120: a row that adds `source_video` (an opening video, V2V) keeps it too —
// the server takes the pair and leaves clip 1's first 22 frames out of the
// anchor window (until then such a row dropped it, 裁定 117 ⑬). 裁定 119: an
// image row (i2v) keeps it as well.

const RULES: ReferenceRules = {
  maxImages: 9,
  maxVideos: 3,
  maxAudios: 3,
  maxTotal: 12,
  videoTotalSec: 15,
  audioTotalSec: 15,
  clipMinSec: 1,
};

const SETTINGS: RowRequestSettings = {
  mainPromptMode: "add",
  contextFrames: 22,
  rules: RULES,
  role: "ref2va",
  omitStrength: true,
};

const LATENT_ANCHOR = {
  strength: 0.6,
  ramp_end_frame: 70,
  anchor_start_frame: 18,
  anchor_end_frame: 221,
  cap_contrast_pct: 35,
  cap_color_pct: 150,
};

function base(withAnchor: boolean): GenerateChainRequest {
  return {
    prompt: "shared",
    width: 768,
    height: 512,
    frame_rate: 24,
    seed: 7,
    clips: [{ num_frames: 243 }, { num_frames: 243 }],
    ...(withAnchor ? { latent_anchor: { ...LATENT_ANCHOR } } : {}),
  };
}

function plan(source: RowPlan["source"]): RowPlan {
  return {
    index: 0,
    source,
    mainPrompt: "",
    clips: [
      { promptMode: "add", prompt: "", refs: createInitialState(RULES) },
      { promptMode: "add", prompt: "", refs: createInitialState(RULES) },
    ],
    outFileName: "a.mp4",
  };
}

function idsFor(p: RowPlan): Map<string, string> {
  return new Map(rowUploadTargets(p, RULES).map((t, i) => [t.key, `id${i}`]));
}

describe("buildRowRequest — Latent anchor (台帳 §1-308)", () => {
  it("a row with an opening video sends source_video and the template's latent_anchor exactly (裁定 120)", () => {
    const template = buildV2vRefLongTemplate(base(true));
    const p = plan({ path: "D:\\v\\a.mp4", kind: "video" });
    const ids = idsFor(p);
    const req = buildRowRequest(template, p, ids, SETTINGS);
    expect(req.source_video).toEqual({ video_id: ids.get(uploadKey("video", "D:\\v\\a.mp4")), context_frames: 22 });
    expect(req.latent_anchor).toBe(template.latent_anchor);
    expect(req.latent_anchor).toEqual(LATENT_ANCHOR);
    // The template itself is left as it was (it serves every row of the run).
    expect(template).not.toHaveProperty("source_video");
    expect(template.latent_anchor).toEqual(LATENT_ANCHOR);
  });

  it("a row without an opening video keeps the template's latent_anchor exactly", () => {
    const template = buildV2vRefLongTemplate(base(true));
    const p = plan(null);
    const req = buildRowRequest(template, p, idsFor(p), SETTINGS);
    expect(req).not.toHaveProperty("source_video");
    expect(req.latent_anchor).toEqual(LATENT_ANCHOR);
    expect(req.latent_anchor).toBe(template.latent_anchor);
  });

  it("an image row keeps the template's latent_anchor exactly (the same object), next to its clip-0 image", () => {
    const template = buildV2vRefLongTemplate(base(true));
    const p = plan({ path: "D:\\v\\a.png", kind: "image" });
    const ids = idsFor(p);
    const req = buildRowRequest(template, p, ids, SETTINGS);
    expect(req).not.toHaveProperty("source_video");
    expect(req.latent_anchor).toBe(template.latent_anchor);
    expect(req.latent_anchor).toEqual(LATENT_ANCHOR);
    expect(req.clips[0]?.conditioning_images).toEqual([{ image_id: ids.get(uploadKey("image", "D:\\v\\a.png")), frame_idx: 0 }]);
  });

  it("a template without latent_anchor stays without it, whatever the start source", () => {
    const template = buildV2vRefLongTemplate(base(false));
    expect(template).not.toHaveProperty("latent_anchor");
    const sources: RowPlan["source"][] = [{ path: "D:\\v\\a.mp4", kind: "video" }, { path: "D:\\v\\a.png", kind: "image" }, null];
    for (const source of sources) {
      const p = plan(source);
      expect(buildRowRequest(template, p, idsFor(p), SETTINGS)).not.toHaveProperty("latent_anchor");
    }
  });
});
