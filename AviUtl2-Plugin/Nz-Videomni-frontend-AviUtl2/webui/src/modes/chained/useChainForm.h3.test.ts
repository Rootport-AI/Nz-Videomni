import { act, renderHook, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { BaseModelConstraints } from "../../api/types";
import { createMockBridge } from "../../bridge/mockBridge";
import { resolveGenerationConstraints } from "../../shell/generationConstraints";
import type { GenerationConstraints } from "../../shell/generationConstraints";
import { FALLBACK_APP_CONFIG } from "../single/defaultConfig";
import { useChainForm } from "./useChainForm";
import type { ChainHiddenPanels, ChainUnavailablePanels, UseChainFormDeps } from "./useChainForm";

// §1-106: Chained's form under the served constraints. Every pre-existing
// `useChainForm` test omits `constraints` and so pins the LTX side; this file
// pins what changes on MiniMax H3 (17n+5 clips, 32 multiple, 24fps, sampling,
// the pixel-frame overlap) and that a served LTX block changes nothing.

const H3_BLOCK: BaseModelConstraints = {
  num_frames: { step: 17, offset: 5, min: 22, max: 481 },
  dimension_multiple: 32,
  frame_rate: { min: 24, max: 24 },
  sampling: {
    num_inference_steps: { min: 1, max: 50, step: 1, default: 20 },
    shift_video: { min: 1, max: 20, step: 0.1, default: 12 },
    shift_audio: { min: 1, max: 20, step: 0.1, default: 3 },
  },
  chain: { overlap_frames: 22 },
};
const LTX_BLOCK: BaseModelConstraints = {
  num_frames: { step: 8, offset: 1, min: 9, max: 481 },
  dimension_multiple: 64,
  frame_rate: { min: 1, max: 60 },
  sampling: null,
};
/** A server that publishes no range for the overlap and the carried-over
 * frames: both stay at 22. */
const H3 = resolveGenerationConstraints(H3_BLOCK);
const H3_RANGES = resolveGenerationConstraints({
  ...H3_BLOCK,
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
});
const LTX = resolveGenerationConstraints(LTX_BLOCK);

/** 台帳 §1-121: what `AppShell` derives from MiniMax H3's list — the SOURCE card
 * (V2V and the opening image) is open; A2V greys; End source and IC-LoRA are
 * closed AND hidden, and the opening image's strength is hidden. */
const H3_CLOSED: ChainUnavailablePanels = { a2v: true, endSource: true, reference: true };
const H3_HIDDEN: ChainHiddenPanels = { endSource: true, reference: true, startImageStrength: true };

function renderForm(constraints: GenerationConstraints | undefined, extra: Partial<UseChainFormDeps> = {}) {
  const nativeBridge = createMockBridge({ delayMs: 0 });
  return renderHook(
    ({ c }: { c: GenerationConstraints | undefined }) =>
      useChainForm(FALLBACK_APP_CONFIG, "a cat riding a skateboard", { nativeBridge, constraints: c, ...extra }),
    { initialProps: { c: constraints } },
  );
}

describe("useChainForm — MiniMax H3 constraints (§1-106)", () => {
  it("output length is Σ − 22 × (n − 1), and the audio note follows the seam", () => {
    const { result } = renderForm(H3);
    const [c0, c1] = result.current.clips;
    act(() => {
      result.current.setClipNumFrames(c0!.id, 124);
      result.current.setClipNumFrames(c1!.id, 124);
    });
    expect(result.current.outputFrames).toBe(226);
    expect(result.current.clipAudioDriftFlags).toEqual([false, false]);
    act(() => result.current.setClipNumFrames(c0!.id, 141));
    expect(result.current.outputFrames).toBe(243);
    expect(result.current.clipAudioDriftFlags).toEqual([false, true]);
    // Never a gate.
    expect(result.current.isValid).toBe(true);
  });

  it("clips after the first must reach 39 (overlap + 17); the first may be 22", () => {
    const { result } = renderForm(H3);
    const [c0, c1] = result.current.clips;
    act(() => {
      result.current.setClipNumFrames(c0!.id, 22);
      result.current.setClipNumFrames(c1!.id, 39);
    });
    expect(result.current.minFramesForOverlap).toBe(39);
    expect(result.current.validityReasons).not.toContain("clipTooShortForOverlap");
    act(() => result.current.setClipNumFrames(c1!.id, 22));
    expect(result.current.validityReasons).toContain("clipTooShortForOverlap");
  });

  it("the request carries the sampling values and none of the four LTX seam fields", () => {
    const { result } = renderForm(H3);
    act(() => result.current.setSamplingValue("numInferenceSteps", 8.4));
    act(() => result.current.setStage2Window("high_resolution"));
    const req = result.current.buildRequest();
    expect(req.num_inference_steps).toBe(8);
    expect(req.shift_video).toBe(12);
    expect(req.shift_audio).toBe(3);
    expect(req.frame_rate).toBe(24);
    // The overlap is sent at its default too.
    expect(req.overlap_pixel_frames).toBe(22);
    for (const key of ["overlap_frames", "overlap_strength", "chunked_upsample", "stage2_window"]) {
      expect(req).not.toHaveProperty(key);
    }
  });

  it("a served LTX block changes nothing (same request keys as the LTX fallback)", () => {
    const served = renderForm(LTX).result.current.buildRequest();
    const fallback = renderForm(undefined).result.current.buildRequest();
    expect(Object.keys(served)).toEqual(Object.keys(fallback));
    expect(served).toMatchObject({ overlap_frames: 3, overlap_strength: 0.5, chunked_upsample: true });
    expect(served).not.toHaveProperty("num_inference_steps");
    expect(served).not.toHaveProperty("overlap_pixel_frames");
  });

  it("a base-model switch re-snaps the clips, the size and fps, and resets the sampling sliders", () => {
    const { result, rerender } = renderForm(undefined);
    const [c0, c1] = result.current.clips;
    act(() => {
      result.current.setClipNumFrames(c0!.id, 121);
      result.current.setClipNumFrames(c1!.id, 49);
      result.current.setFrameRate(30);
    });
    rerender({ c: H3 });
    expect(result.current.clips.map((clip) => clip.numFrames)).toEqual([124, 56]);
    expect(result.current.common.frameRate).toBe(24);
    expect(result.current.sampling).toEqual({ numInferenceSteps: 20, shiftVideo: 12, shiftAudio: 3 });
    expect(result.current.validityReasons).toEqual([]);
    rerender({ c: LTX });
    expect(result.current.clips.every((clip) => (clip.numFrames - 1) % 8 === 0)).toBe(true);
    expect(result.current.sampling).toBeNull();
    expect(result.current.fixedOverlapFrames).toBeNull();
  });
});

describe("useChainForm — material left in a closed panel (§1-106)", () => {
  it("raises `materialInClosedPanel` only for a CLOSED panel that holds something", async () => {
    const nativeBridge = createMockBridge({ delayMs: 0 });
    const { result, rerender } = renderHook(
      ({ closed }: { closed: ChainUnavailablePanels }) =>
        useChainForm(FALLBACK_APP_CONFIG, "a cat", { nativeBridge, unavailablePanels: closed }),
      { initialProps: { closed: {} as ChainUnavailablePanels } },
    );
    await act(async () => {
      await result.current.attachSourceByPath("C:\\img\\start.png", "start.png");
    });
    expect(result.current.validityReasons).not.toContain("materialInClosedPanel");
    rerender({ closed: { v2v: true } });
    expect(result.current.validityReasons).not.toContain("materialInClosedPanel");
    rerender({ closed: { startImage: true } });
    expect(result.current.validityReasons).toContain("materialInClosedPanel");
    expect(result.current.isValid).toBe(false);
    // Removing it (the clear button stays live in a closed panel) lifts the block.
    act(() => result.current.clearSource());
    expect(result.current.validityReasons).not.toContain("materialInClosedPanel");
    expect(result.current.isValid).toBe(true);
  });
});

describe("useChainForm — MiniMax H3 V2V and the opening image (台帳 §1-121)", () => {
  async function attachVideo(result: { current: ReturnType<typeof useChainForm> }) {
    await act(async () => {
      await result.current.attachSourceByPath("C:\\v\\clip.mp4", "clip.mp4");
    });
    await waitFor(() => expect(result.current.sourceVideo.state.status).toBe("ready"));
  }

  it("a server with no ranges carries over 22 frames: nothing to choose, clip 0 re-fit to 39, output Σ − 22 × n", async () => {
    const { result } = renderForm(H3, { unavailablePanels: H3_CLOSED, hiddenPanels: H3_HIDDEN });
    const [c0, c1] = result.current.clips;
    act(() => {
      result.current.setClipNumFrames(c0!.id, 22);
      result.current.setClipNumFrames(c1!.id, 124);
    });
    expect(result.current.contextFrames).toBe(22);
    expect(result.current.contextFramesLimits).toMatchObject({ min: 22, max: 22 });
    expect(result.current.fixedOverlapLimits).toMatchObject({ min: 22, max: 22 });

    await attachVideo(result);
    // 22 + one 17 step.
    expect(result.current.clips[0]!.numFrames).toBe(39);
    expect(result.current.isContextFramesValid).toBe(true);
    // 39 + 124 − 22 (seam) − 22 (the carried-over head, cut off the file).
    expect(result.current.outputFrames).toBe(119);
    expect(result.current.validityReasons).toEqual([]);

    const req = result.current.buildRequest();
    expect(req.source_video).toEqual({ video_id: result.current.sourceVideo.state.id, context_frames: 22 });
    expect(req.clips[0]).not.toHaveProperty("conditioning_images");
  });

  it("the overlap and the carried-over frames move independently, each into its own floors, length and field", async () => {
    const { result, rerender } = renderForm(H3_RANGES, { unavailablePanels: H3_CLOSED, hiddenPanels: H3_HIDDEN });
    const ltxContext = renderForm(undefined).result.current.contextFrames;
    const [c0, c1] = result.current.clips;
    const floors = () => [result.current.firstClipMinFrames, result.current.minFramesForOverlap];
    // The overlap alone is unsaved work; the carried-over frames are not, as on LTX.
    act(() => result.current.setContextFrames(39));
    expect(result.current.isDirty).toBe(false);
    act(() => result.current.setFixedOverlapFrames(39));
    expect(result.current.isDirty).toBe(true);
    act(() => {
      result.current.setContextFrames(22);
      result.current.setFixedOverlapFrames(22);
    });

    act(() => {
      result.current.setClipNumFrames(c0!.id, 22);
      result.current.setClipNumFrames(c1!.id, 124);
    });
    expect(floors()).toEqual([22, 39]);

    // Without a source video clip 1 has to hold the overlap itself.
    act(() => result.current.setFixedOverlapFrames(39));
    expect(result.current.contextFrames).toBe(22);
    expect(floors()).toEqual([39, 56]);
    expect(result.current.validityReasons).toContain("clipTooShortForOverlap");
    act(() => result.current.setClipNumFrames(c0!.id, 39));
    expect(result.current.validityReasons).toEqual([]);
    expect(result.current.outputFrames).toBe(124);

    act(() => result.current.setContextFrames(73));
    expect(result.current.fixedOverlapFrames).toBe(39);
    expect(floors()).toEqual([39, 56]);
    await attachVideo(result);
    // 73 + one 17 step.
    expect(result.current.clips[0]!.numFrames).toBe(90);
    expect(floors()).toEqual([90, 56]);
    // 90 + 124 − 39 (seam) − 73 (the carried-over head).
    expect(result.current.outputFrames).toBe(102);
    expect(result.current.validityReasons).toEqual([]);
    const req = result.current.buildRequest();
    expect(req.overlap_pixel_frames).toBe(39);
    expect(req.source_video?.context_frames).toBe(73);

    act(() => result.current.setFixedOverlapFrames(5));
    expect(result.current.contextFrames).toBe(73);
    expect(floors()).toEqual([90, 22]);

    // A base-model switch: LTX's own value was never touched, H3's go back to 22.
    rerender({ c: LTX });
    expect(result.current.contextFrames).toBe(ltxContext);
    expect(result.current.contextFramesLimits.step).toBe(8);
    rerender({ c: H3_RANGES });
    expect([result.current.fixedOverlapFrames, result.current.contextFrames]).toEqual([22, 22]);
  });

  it("the latent anchor follows both: the ramp starts after the overlap, the window ends past the carried-over frames", async () => {
    const { result } = renderForm(H3_RANGES, { unavailablePanels: H3_CLOSED, hiddenPanels: H3_HIDDEN });
    act(() => {
      for (const clip of result.current.clips) result.current.setClipNumFrames(clip.id, 243);
      result.current.setFixedOverlapFrames(39);
      result.current.setContextFrames(73);
    });
    // 1..51: the shortest window from the first frame.
    act(() => result.current.latentAnchorControls.setWindow(0, 3));
    expect(result.current.latentAnchor?.rampRange).toEqual({ min: 40, max: 204 });
    expect(result.current.buildRequest().latent_anchor?.anchor_end_frame).toBe(51);
    await attachVideo(result);
    expect(result.current.buildRequest().latent_anchor?.anchor_end_frame).toBe(85);
    // Without the video the user's own window is back.
    act(() => result.current.clearSource());
    expect(result.current.buildRequest().latent_anchor?.anchor_end_frame).toBe(51);
    // A batch row's opening video uses the same window.
    const batch = renderForm(H3_RANGES, { batchClipFloorRelaxed: true }).result;
    act(() => {
      for (const clip of batch.current.clips) batch.current.setClipNumFrames(clip.id, 243);
      batch.current.setContextFrames(73);
    });
    act(() => batch.current.latentAnchorControls.setWindow(0, 3));
    expect(batch.current.buildRequest().latent_anchor?.anchor_end_frame).toBe(85);
  });

  it("sends the opening image without `strength` while the strength is hidden; LTX keeps sending it", async () => {
    for (const [hidden, expectStrength] of [
      [H3_HIDDEN, false],
      [{} as ChainHiddenPanels, true],
    ] as const) {
      const { result } = renderForm(hidden === H3_HIDDEN ? H3 : undefined, { hiddenPanels: hidden });
      await act(async () => {
        await result.current.attachSourceByPath("C:\\img\\start.png", "start.png");
      });
      await waitFor(() => expect(result.current.startFrame.items[0]?.status).toBe("ready"));
      expect(result.current.omitStartImageStrength).toBe(!expectStrength);
      const image = result.current.buildRequest().clips[0]!.conditioning_images![0]!;
      expect(image.frame_idx).toBe(0);
      expect("strength" in image).toBe(expectStrength);
    }
  });

  it("End source and IC-LoRA material left in a HIDDEN panel reads as absent, and comes back on LTX", async () => {
    const nativeBridge = createMockBridge({ delayMs: 0 });
    const { result, rerender } = renderHook(
      ({ c, closed, hidden }: { c: GenerationConstraints | undefined; closed: ChainUnavailablePanels; hidden: ChainHiddenPanels }) =>
        useChainForm(FALLBACK_APP_CONFIG, "a cat", {
          nativeBridge,
          constraints: c,
          unavailablePanels: closed,
          hiddenPanels: hidden,
        }),
      { initialProps: { c: undefined as GenerationConstraints | undefined, closed: {}, hidden: {} } },
    );
    // Attached on LTX: an end image, a reference video and a control LoRA.
    await act(async () => {
      await result.current.attachEndSourceByPath("C:\\i\\tail.png", "tail.png");
    });
    await waitFor(() => expect(result.current.endSourceStatus).toBe("ready"));
    await act(async () => {
      await result.current.attachReferenceByPath("C:\\ref\\control.mp4", "control.mp4");
    });
    await waitFor(() => expect(result.current.referenceVideo.state.status).toBe("ready"));
    act(() => result.current.setControlLora({ name: "canny-control", strength: 1 }));
    expect(result.current.hasEndSource).toBe(true);
    expect(result.current.hasReferenceVideo).toBe(true);

    // The switch to MiniMax H3: both panels hidden — nothing blocks Generate and
    // nothing of it rides on the request.
    rerender({ c: H3, closed: H3_CLOSED, hidden: H3_HIDDEN });
    expect(result.current.hasEndSource).toBe(false);
    expect(result.current.hasReferenceVideo).toBe(false);
    expect(result.current.controlLora).toBeNull();
    expect(result.current.validityReasons).not.toContain("materialInClosedPanel");
    expect(result.current.validityReasons).toEqual([]);
    expect(result.current.isValid).toBe(true);
    const req = result.current.buildRequest();
    for (const key of ["end_source", "reference_video_id", "conditioning_attention_strength", "reference_video_strength", "loras"]) {
      expect(req).not.toHaveProperty(key);
    }
    // The clip list was not re-laid by the switch.
    expect(result.current.clips).toHaveLength(2);

    // Back on LTX the stored material is there again.
    rerender({ c: undefined, closed: {}, hidden: {} });
    expect(result.current.hasEndSource).toBe(true);
    expect(result.current.hasReferenceVideo).toBe(true);
    expect(result.current.controlLora).toEqual({ name: "canny-control", strength: 1 });
    expect(result.current.validityReasons).toContain("endSourceConflictsWithReference");
  });
});

describe("useChainForm — presets and the added-clip slider under the loaded rules (§1-106)", () => {
  it("a preset on a fixed-overlap base model takes the preset's own length on 17n+5 (no LTX comfort ceiling)", () => {
    const config = {
      ...FALLBACK_APP_CONFIG,
      generation_presets: { p: { width: 1280, height: 704, crop_output: null, num_frames: 121 } },
      limits: { ...FALLBACK_APP_CONFIG.limits, spill_free_frames: { "1280x704": 257 } },
    };
    const nativeBridge = createMockBridge({ delayMs: 0 });
    const h3 = renderHook(() => useChainForm(config, "x", { nativeBridge, constraints: H3 })).result;
    act(() => h3.current.applyPreset("p"));
    expect(h3.current.clips.map((clip) => clip.numFrames)).toEqual([124, 124]);
    expect(h3.current.addedClipFrames).toBe(124);
    // LTX keeps reading its comfort ceiling.
    const ltx = renderHook(() => useChainForm(config, "x", { nativeBridge })).result;
    act(() => ltx.current.applyPreset("p"));
    expect(ltx.current.clips.map((clip) => clip.numFrames)).toEqual([257, 257]);
  });
});

describe("useChainForm — a right-click seed under MiniMax H3's rules (§1-106)", () => {
  it("snaps the seed's size, fps and clip-0 length onto the rules at INIT (not only on a rule change)", () => {
    const nativeBridge = createMockBridge({ delayMs: 0 });
    const { result } = renderHook(() =>
      useChainForm(
        FALLBACK_APP_CONFIG,
        "x",
        { nativeBridge, constraints: H3 },
        { width: 1920, height: 1080, frameRate: 30, numFrames: 121 },
      ),
    );
    expect(result.current.common.width).toBe(1920);
    expect(result.current.common.height).toBe(1088);
    expect(result.current.common.frameRate).toBe(24);
    expect(result.current.clips[0]!.numFrames).toBe(124);
    expect(result.current.validityReasons).toEqual([]);
  });
});

// §1-120: the long-audio card's distribute mode (`constraints.chain.source_audio`).
describe("useChainForm — MiniMax H3 distribute mode (§1-120)", () => {
  const H3_A2V = resolveGenerationConstraints({
    ...H3_BLOCK,
    chain: { overlap_frames: 22, source_audio: { strength: { min: 0, max: 1, step: 0.05, default: 0.5 } } },
  });

  it("keeps the LTX long-A2V machinery out: no auto-fit, no LTX gates, no 🎵, no chain-wide source_audio", async () => {
    const { result } = renderForm(H3_A2V);
    const before = result.current.clips.map((clip) => clip.numFrames);
    // 1 s of audio: on LTX this is `audioTooShortForChain`; 1 hour would be
    // `tooLong` at attach time. Neither fires here.
    await act(async () => {
      await result.current.attachAudioByPath("C:\a\long.wav", "long.wav", { knownDurationSec: 1 });
    });
    await waitFor(() => expect(result.current.audioDurationSec).toBe(1));
    expect(result.current.audioFitEvent).toBeNull();
    expect(result.current.clips.map((clip) => clip.numFrames)).toEqual(before);
    for (const code of ["audioTooLong", "audioTooShortForChain", "audioTooShort", "chainLayoutInvalid"]) {
      expect(result.current.validityReasons).not.toContain(code);
    }
    expect(result.current.audioSurplusSec).toBeNull();
    expect(result.current.audioAtMaxClips).toBe(false);
    expect(result.current.audioSegmentWindowsForClips).toBeNull();
    act(() => result.current.adjustClipsForAudio());
    expect(result.current.audioFitEvent).toBeNull();
    expect(result.current.buildRequest()).not.toHaveProperty("source_audio");

    // A track longer than any LTX chain is kept (no attach-time detach).
    await act(async () => {
      await result.current.attachAudioByPath("C:\a\hour.wav", "hour.wav", { knownDurationSec: 3600 });
    });
    await waitFor(() => expect(result.current.audioDurationSec).toBe(3600));
    expect(result.current.audioAttachError).toBeNull();
    expect(result.current.sourceAudio.state.status).toBe("ready");
  });

  it("switching to LTX with the same track attached does not auto-fit it there", async () => {
    const { result, rerender } = renderForm(H3_A2V);
    await act(async () => {
      await result.current.attachAudioByPath("C:\a\long.wav", "long.wav", { knownDurationSec: 60 });
    });
    await waitFor(() => expect(result.current.audioDurationSec).toBe(60));
    rerender({ c: undefined });
    expect(result.current.audioFitEvent).toBeNull();
    // LTX's chain-wide `source_audio` is back.
    expect(result.current.buildRequest().source_audio).toEqual({ audio_id: expect.any(String) });
  });

  it("applyClipLengths grows and shrinks the list, keeping ids, prompts and `intact`", () => {
    const { result } = renderForm(H3_A2V);
    const [first, second] = result.current.clips;
    act(() => result.current.setClipPrompt(first!.id, "hello"));
    let ids: string[] = [];
    act(() => {
      ids = result.current.applyClipLengths([226, 226, 226, 107]);
    });
    expect(result.current.clips.map((clip) => clip.numFrames)).toEqual([226, 226, 226, 107]);
    expect(result.current.clips.map((clip) => clip.id)).toEqual(ids);
    expect(ids.slice(0, 2)).toEqual([first!.id, second!.id]);
    expect(result.current.clips[0]).toMatchObject({ prompt: "hello", intact: false });
    expect(result.current.clips[3]?.intact).toBe(true);

    act(() => {
      ids = result.current.applyClipLengths([209, 39]);
    });
    expect(result.current.clips.map((clip) => clip.numFrames)).toEqual([209, 39]);
    expect(ids).toEqual([first!.id, second!.id]);
    expect(result.current.clips[0]?.intact).toBe(false);
  });
});
