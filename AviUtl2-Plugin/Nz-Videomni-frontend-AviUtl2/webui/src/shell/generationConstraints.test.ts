import { describe, expect, it } from "vitest";
import type { BaseModelConstraints } from "../api/types";
import {
  snapNumFrames,
} from "../modes/single/paramUtils";
import {
  fixedFrameRate,
  frameLimitsFor,
  LTX_GENERATION_CONSTRAINTS,
  resolveGenerationConstraints,
} from "./generationConstraints";

// MiniMax H3 第 2 弾 (2026-10-17): the served `constraints` block and the grid
// helpers that take it — the pure half of 2c-G1.

/** MiniMax H3's block, verbatim from the plan's §3.3 JSON. */
const H3: BaseModelConstraints = {
  num_frames: { step: 17, offset: 5, min: 22, max: 481 },
  dimension_multiple: 32,
  frame_rate: { min: 24, max: 24 },
  sampling: {
    num_inference_steps: { min: 1, max: 50, step: 1, default: 20 },
    shift_video: { min: 1, max: 20, step: 0.1, default: 12 },
    shift_audio: { min: 1, max: 20, step: 0.1, default: 3 },
  },
  keyframes: { step: 1, offset: 0 },
};

/** LTX's block, as the server will publish it. */
const LTX: BaseModelConstraints = {
  num_frames: { step: 8, offset: 1, min: 9, max: 481 },
  dimension_multiple: 64,
  frame_rate: { min: 1, max: 60 },
  sampling: null,
  keyframes: { step: 8, offset: 1 },
};

describe("paramUtils grid helpers (17n+5 / 32)", () => {
  const grid = { step: 17, offset: 5 };

  it("snapNumFrames lands on 17n+5 within [22, 481]", () => {
    expect(snapNumFrames(121, 22, 481, grid)).toBe(124);
    expect(snapNumFrames(1, 22, 481, grid)).toBe(22);
    expect(snapNumFrames(10_000, 22, 481, grid)).toBe(481);
    expect(snapNumFrames(345, 22, 481, grid)).toBe(345);
  });
});

describe("generationConstraints", () => {
  it("falls back to the LTX rules when the server publishes none", () => {
    expect(resolveGenerationConstraints(undefined)).toBe(LTX_GENERATION_CONSTRAINTS);
    expect(resolveGenerationConstraints(null)).toBe(LTX_GENERATION_CONSTRAINTS);
    expect(LTX_GENERATION_CONSTRAINTS.frameGrid).toEqual({ step: 8, offset: 1 });
    expect(LTX_GENERATION_CONSTRAINTS.minNumFrames).toBe(9);
    expect(LTX_GENERATION_CONSTRAINTS.dimensionMultiple).toBe(64);
    expect(LTX_GENERATION_CONSTRAINTS.sampling).toBeNull();
    expect(LTX_GENERATION_CONSTRAINTS.keyframeGrid).toEqual({ step: 8, offset: 1 });
    expect(fixedFrameRate(LTX_GENERATION_CONSTRAINTS)).toBeNull();
  });

  it("camelCases the served reference limits; absent or null (LTX, the fallback) means no Reference", () => {
    const reference = {
      max_images: 9,
      max_videos: 3,
      max_audios: 3,
      max_total: 12,
      video_total_sec: 15,
      audio_total_sec: 15,
      clip_min_sec: 2,
    };
    expect(resolveGenerationConstraints({ ...H3, reference }).reference).toEqual({
      maxImages: 9,
      maxVideos: 3,
      maxAudios: 3,
      maxTotal: 12,
      videoTotalSec: 15,
      audioTotalSec: 15,
      clipMinSec: 2,
    });
    expect(resolveGenerationConstraints({ ...H3, reference: null }).reference).toBeNull();
    expect(resolveGenerationConstraints(LTX).reference).toBeNull();
    expect(LTX_GENERATION_CONSTRAINTS.reference).toBeNull();
  });

  it("flattens MiniMax H3's block", () => {
    const c = resolveGenerationConstraints(H3);
    expect(c.frameGrid).toEqual({ step: 17, offset: 5 });
    expect(c.minNumFrames).toBe(22);
    expect(c.maxNumFrames).toBe(481);
    expect(c.dimensionMultiple).toBe(32);
    expect(fixedFrameRate(c)).toBe(24);
    expect(c.sampling?.num_inference_steps.default).toBe(20);
  });

  it("takes the chain's two served frame ranges; a server that publishes neither has `overlap_frames` alone", () => {
    const overlap = { min: 5, max: 39, step: 17, default: 22 };
    const context = { min: 22, max: 73, step: 17, default: 22 };
    expect(
      resolveGenerationConstraints({
        ...H3,
        chain: { overlap_frames: 22, overlap_pixel_frames: overlap, source_video: { context_frames: context } },
      }).chain,
    ).toEqual({ overlapFrames: 22, overlapPixelFrames: overlap, contextFrames: context });
    const only22 = { min: 22, max: 22, step: 1, default: 22 };
    expect(resolveGenerationConstraints({ ...H3, chain: { overlap_frames: 22 } }).chain).toEqual({
      overlapFrames: 22,
      overlapPixelFrames: only22,
      contextFrames: only22,
    });
  });

  it("frameLimitsFor takes the engine floor and the smaller ceiling, floored onto the grid", () => {
    expect(frameLimitsFor(LTX_GENERATION_CONSTRAINTS, 481)).toEqual({ minNumFrames: 9, maxNumFrames: 481 });
    // The fallback adds no cap of its own (a test config of 4801 keeps it).
    expect(frameLimitsFor(LTX_GENERATION_CONSTRAINTS, 4801)).toEqual({ minNumFrames: 9, maxNumFrames: 4801 });
    const h3 = resolveGenerationConstraints(H3);
    expect(frameLimitsFor(h3, 481)).toEqual({ minNumFrames: 22, maxNumFrames: 481 });
    expect(frameLimitsFor(h3, 4801)).toEqual({ minNumFrames: 22, maxNumFrames: 481 });
    expect(frameLimitsFor(h3, 300)).toEqual({ minNumFrames: 22, maxNumFrames: 294 });
  });
});
