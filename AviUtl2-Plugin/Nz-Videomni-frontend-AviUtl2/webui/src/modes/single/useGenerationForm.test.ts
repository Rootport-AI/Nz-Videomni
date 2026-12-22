import { act, renderHook, waitFor } from "@testing-library/react";
import { useState } from "react";
import { describe, expect, it } from "vitest";
import type { AppConfig } from "../../api/types";
import { createMockBridge, createMockFs } from "../../bridge/mockBridge";
import type { BridgeMethod, NativeBridge, ParamsOf, ResultOf } from "../../bridge";
import type { ControlLoraSelection } from "../../lora/controlLoras";
import type { NagSettings } from "../../shell/nagSettings";
import { ACCELERATION_DEFAULTS } from "../../shell/accelerationSettings";
import type { AccelerationSettings } from "../../shell/accelerationSettings";
import { DYNAMIC_PROMPTS_DEFAULTS } from "../../shell/dynamicPromptsSettings";
import type { DynamicPromptsSettings } from "../../shell/dynamicPromptsSettings";
import { suggestFramesForAudio } from "../chained/chainUtils";
import { FALLBACK_APP_CONFIG } from "./defaultConfig";
import { useGenerationForm } from "./useGenerationForm";
import type { UseGenerationFormDeps } from "./useGenerationForm";

/** IC-LoRA UI redesign (第5波): `controlLora`/`setControlLora` are owned by
 * the CALLER (`AppShell` in production — see `useGenerationForm`'s own doc
 * comment for why), not by the hook itself. This harness reproduces that
 * shape with a plain `useState` so tests can drive `result.current.setControlLora`
 * the same way `AppShell`'s own state would react. */
function renderFormWithControlLora(
  prompt: string,
  config: AppConfig = FALLBACK_APP_CONFIG,
  deps: Omit<UseGenerationFormDeps, "controlLora" | "setControlLora"> = {},
) {
  return renderHook(() => {
    const [controlLora, setControlLora] = useState<ControlLoraSelection | null>(null);
    return useGenerationForm(config, prompt, { ...deps, controlLora, setControlLora });
  });
}

/** Renders the Create form backed by a mock bridge whose virtual filesystem
 * knows the wav duration `ui.pickFile` (mocked to resolve `picked-audio-1.wav`
 * under `C:\Users\mock\Pictures`, per `mockBridge.ts`'s `handlePickFile`) will
 * resolve to — so `sourceAudio.pick()` exercises the full pick -> probe ->
 * auto-adjust chain. Mirrors `modes/chained/useChainForm.test.ts`'s `setupA2V`. */
function setupA2V(durationSec: number, prompt = "a music video", deps: UseGenerationFormDeps = {}) {
  const mockFs = createMockFs({
    folders: {
      "C:\\Users\\mock\\Pictures": [{ name: "picked-audio-1.wav", sizeBytes: 4_096, mtimeMs: 0, durationSec }],
    },
  });
  const mockBridge = createMockBridge({ delayMs: 0, fs: mockFs });
  const { result } = renderHook(() =>
    useGenerationForm(FALLBACK_APP_CONFIG, prompt, { ...deps, nativeBridge: mockBridge }),
  );
  return { result, mockBridge };
}

describe("useGenerationForm", () => {
  // 台帳§3-71/§3-72: the fps field only ever holds a whole frame rate in [1, 60].
  // The rounding rules themselves are `paramUtils.test.ts`'s; these pin that
  // Create's setter and lazy init are wired to them.
  describe("frame rate (whole frame rates only)", () => {
    it("setFrameRate rounds a non-integer rate to the nearest integer", () => {
      const { result } = renderHook(() => useGenerationForm(FALLBACK_APP_CONFIG, "x"));
      act(() => result.current.setFrameRate(29.97));
      expect(result.current.values.frameRate).toBe(30);
      act(() => result.current.setFrameRate(23.976));
      expect(result.current.values.frameRate).toBe(24);
    });
  });

  it("isValid/validityReasons follow the externally-provided prompt argument (owned by the shared PromptBar)", () => {
    const { result, rerender } = renderHook(({ prompt }) => useGenerationForm(FALLBACK_APP_CONFIG, prompt), {
      initialProps: { prompt: "" },
    });
    expect(result.current.isValid).toBe(false);
    expect(result.current.validityReasons).toContain("promptEmpty");

    rerender({ prompt: "a cat riding a skateboard" });
    expect(result.current.isValid).toBe(true);
    expect(result.current.validityReasons).not.toContain("promptEmpty");

    const request = result.current.toGenerateRequest();
    expect(request).toEqual({
      prompt: "a cat riding a skateboard",
      width: 1280,
      height: 768,
      // generation_defaults.crop_output is null by default (2026-08-18: crop
      // OFF by default; a preset selection still carries its own crop_output),
      // so the field is absent from the request entirely.
      num_frames: 345,
      frame_rate: 24,
      seed: -1,
    });
    // negative_prompt is absent only when nag is not supplied (2026-07-28 NAG
    // contract); the other three remain permanently banned (see NAG-enabled
    // coverage further below for the ON-time shape).
    expect(request).not.toHaveProperty("negative_prompt");
    expect(request).not.toHaveProperty("guidance_scale");
    expect(request).not.toHaveProperty("num_inference_steps");
    expect(request).not.toHaveProperty("pipeline");
  });

  // NAG (2026-07-28): `deps.nag` threads into both `validityReasons` and
  // `toGenerateRequest` via the shared `nagRequestFields`/`isNagNegativeEmpty`
  // contract (`shell/nagSettings.ts`).
  describe("NAG (deps.nag)", () => {
    const ENABLED_NAG: NagSettings = {
      text: "blurry, low quality, distorted, watermark, text",
      enabled: true,
      scale: 11.0,
      tau: 2.5,
      alpha: 0.25,
      method: "nag",
      vsfScale: 1.5,
    };

    it("enabled with a non-empty body: the request carries exactly the 7 additive fields with their values", () => {
      const { result } = renderHook(() => useGenerationForm(FALLBACK_APP_CONFIG, "a cat riding a skateboard", { nag: ENABLED_NAG }));

      const request = result.current.toGenerateRequest();
      expect(request.negative_prompt).toBe(ENABLED_NAG.text);
      expect(request.nag_enabled).toBe(true);
      expect(request.nag_scale).toBe(11.0);
      expect(request.nag_tau).toBe(2.5);
      expect(request.nag_alpha).toBe(0.25);
      expect(request.neg_method).toBe("nag");
      expect(request.vsf_scale).toBe(1.5);
      expect(result.current.validityReasons).not.toContain("nagNegativeEmpty");
      expect(result.current.isValid).toBe(true);
    });

    it("enabled with an empty body: validityReasons carries nagNegativeEmpty and isValid is false", () => {
      const { result } = renderHook(() =>
        useGenerationForm(FALLBACK_APP_CONFIG, "a cat riding a skateboard", { nag: { ...ENABLED_NAG, text: "" } }),
      );
      expect(result.current.validityReasons).toContain("nagNegativeEmpty");
      expect(result.current.isValid).toBe(false);
    });

    it("disabled: no nagNegativeEmpty reason even with an empty body, and no additive fields on the request", () => {
      const { result } = renderHook(() =>
        useGenerationForm(FALLBACK_APP_CONFIG, "a cat riding a skateboard", { nag: { ...ENABLED_NAG, enabled: false, text: "" } }),
      );
      expect(result.current.validityReasons).not.toContain("nagNegativeEmpty");
      expect(result.current.isValid).toBe(true);

      const request = result.current.toGenerateRequest();
      expect(request).not.toHaveProperty("negative_prompt");
      expect(request).not.toHaveProperty("nag_enabled");
      expect(request).not.toHaveProperty("nag_scale");
      expect(request).not.toHaveProperty("nag_tau");
      expect(request).not.toHaveProperty("nag_alpha");
      expect(request).not.toHaveProperty("neg_method");
      expect(request).not.toHaveProperty("vsf_scale");
    });
  });

  // Acceleration (2026-07-31): `deps.acceleration` threads into
  // `toGenerateRequest`/`buildA2vRequest` through the single
  // `accelerationRequestFields` contract (`shell/accelerationSettings.ts`).
  describe("Acceleration (deps.acceleration)", () => {
    const SAGE: AccelerationSettings = { ...ACCELERATION_DEFAULTS, attentionBackend: "sage" };

    it("sage: exactly ONE key more than the default request", () => {
      const baseline = renderHook(() =>
        useGenerationForm(FALLBACK_APP_CONFIG, "a cat riding a skateboard"),
      ).result.current.toGenerateRequest();
      const sage = renderHook(() =>
        useGenerationForm(FALLBACK_APP_CONFIG, "a cat riding a skateboard", { acceleration: SAGE }),
      ).result.current.toGenerateRequest();

      expect(sage.attention_backend).toBe("sage");
      expect(Object.keys(sage)).toEqual([...Object.keys(baseline), "attention_backend"]);
      expect(sage).toEqual({ ...baseline, attention_backend: "sage" });
    });

    it("block-swap prefetch off: exactly ONE key more than the default request", () => {
      // S4 (2026-08-01): ACCELERATION_DEFAULTS.blockSwapPrefetch is now true
      // (server default), so it's turning it OFF that now differs from the
      // default request.
      const baseline = renderHook(() =>
        useGenerationForm(FALLBACK_APP_CONFIG, "a cat riding a skateboard"),
      ).result.current.toGenerateRequest();
      const prefetch = renderHook(() =>
        useGenerationForm(FALLBACK_APP_CONFIG, "a cat riding a skateboard", {
          acceleration: { ...ACCELERATION_DEFAULTS, blockSwapPrefetch: false },
        }),
      ).result.current.toGenerateRequest();

      expect(prefetch.block_swap_prefetch).toBe(false);
      expect(Object.keys(prefetch)).toEqual([...Object.keys(baseline), "block_swap_prefetch"]);
      expect(prefetch).toEqual({ ...baseline, block_swap_prefetch: false });
    });

    it("keep-resident on: exactly ONE key more than the default request", () => {
      // §48 (2026-08-02): the server default is FALSE here — the opposite
      // direction from `block_swap_prefetch` above — so it's turning it ON
      // that differs from the default request.
      const baseline = renderHook(() =>
        useGenerationForm(FALLBACK_APP_CONFIG, "a cat riding a skateboard"),
      ).result.current.toGenerateRequest();
      const keepResident = renderHook(() =>
        useGenerationForm(FALLBACK_APP_CONFIG, "a cat riding a skateboard", {
          acceleration: { ...ACCELERATION_DEFAULTS, keepResident: true },
        }),
      ).result.current.toGenerateRequest();

      expect(keepResident.keep_resident).toBe(true);
      expect(Object.keys(keepResident)).toEqual([...Object.keys(baseline), "keep_resident"]);
      expect(keepResident).toEqual({ ...baseline, keep_resident: true });
    });

    it("A2V: the same rule applies to buildA2vRequest (absent by default, one key under sage)", async () => {
      const plain = setupA2V(2.0);
      act(() => {
        void plain.result.current.sourceAudio.pick();
      });
      await waitFor(() => expect(plain.result.current.isA2v).toBe(true));
      const plainPayload = plain.result.current.buildA2vRequest([]);
      expect(plainPayload).not.toHaveProperty("attention_backend");

      const sage = setupA2V(2.0, "a music video", { acceleration: SAGE });
      act(() => {
        void sage.result.current.sourceAudio.pick();
      });
      await waitFor(() => expect(sage.result.current.isA2v).toBe(true));
      const sagePayload = sage.result.current.buildA2vRequest([]);
      expect(sagePayload.attention_backend).toBe("sage");
      // `source_audio.audio_id` differs per run, so compare key sets rather
      // than whole payloads.
      expect(Object.keys(sagePayload)).toEqual([...Object.keys(plainPayload), "attention_backend"]);
    });
  });

  describe("applyPreset", () => {
    it("turns crop OFF (null) when the preset defines none, clearing a previously-set crop", () => {
      const { result } = renderHook(() => useGenerationForm(FALLBACK_APP_CONFIG, "x"));

      act(() => result.current.applyPreset("standard_720p")); // has a crop_output
      expect(result.current.cropOutput).not.toBeNull();

      act(() => result.current.applyPreset("minimal")); // crop_output: null
      expect(result.current.cropOutput).toBeNull();
    });
  });

  describe("smart comfort marker (2026-08-18, served as a table since 2026-08-31)", () => {
    // All five Acceleration toggles at the calibrated all-on configuration —
    // exactly what the served `comfort_budgets.ltx` row's `requires` demands;
    // see `accelerationSettings.effectiveAccelerationFields` for why every one
    // of these must hold and how sage's 3-valued availability plays in.
    const FULL_ACCELERATION: AccelerationSettings = {
      attentionBackend: "sage",
      blockSwapPrefetch: true,
      keepResident: true,
      fusedGgufDequantKernel: true,
      vaeMode: "prune_vaed",
      // 台帳 §3-114: at its server default on purpose — no served row's
      // `requires` map names `keep_resident_embeddings`, so it takes no part in
      // the match, and the calibration behind these rows is the five above.
      keepResidentEmbeddings: false,
      // §3-164: the Output row, at its server default; not part of the match.
      vram16Mode: true,
      piH3: "off",
      solVae: false,
      keepReferenceLatents: false,
      keepTextConditioning: false,
      sparkH3: false,
      sparkH3TopkPercent: 20,
      sparkH3FullSteps: 2,
      teCombinedRead: false,
      embedMp4Metadata: true,
    };

    /** LTX 2.3's engine family — its 4bit row is the all-on one above (its
     * DEFAULT configuration deliberately has no row). */
    const LTX = "ltx";

    it("regression: reads the matched row's SINGLE budget, not its chain budget", () => {
      // The served LTX 2.3 8bit row: single 32,640, chain 32,384. Misreading
      // the CHAIN budget here would compute 257 at 1280x768 instead of 265 — a
      // mistake TypeScript's structural typing cannot catch (both are plain
      // `number` fields on the same row), so this has to be an explicit runtime
      // assertion.
      const { result } = renderHook(() =>
        useGenerationForm(FALLBACK_APP_CONFIG, "x", {
          acceleration: FULL_ACCELERATION,
          sageAvailable: true,
          engineFamily: LTX,
          weightClass: "8bit",
        }),
      );
      expect(result.current.spillThresholdFrames).toBe(265);
      expect(result.current.spillThresholdFrames).not.toBe(257);
    });
  });

  it("in IC-LoRA mode snaps width/height to multiples of 128 and floors the max onto that grid (1088 -> 1024)", () => {
    // Pin the config maxima to 1920x1088 so the 128-grid floor is observable
    // (the real-server 4096 is itself a clean 128-multiple, floors to a no-op).
    const config: AppConfig = {
      ...FALLBACK_APP_CONFIG,
      limits: { ...FALLBACK_APP_CONFIG.limits, max_width: 1920, max_height: 1088 },
    };
    // Y1: IC-LoRA mode is now dynamic — a selected control LoRA (which mandates a
    // reference video) puts the form on the 128 grid without needing an actual
    // upload here (this test doesn't assert isValid). `renderFormWithControlLora`
    // is REQUIRED: a bare `renderHook`'s `setControlLora` is a no-op (AppShell
    // owns the selection state), so the injection would silently do nothing.
    const { result } = renderFormWithControlLora("x", config);
    act(() => result.current.setControlLora({ name: "canny-control", strength: 1.0 }));

    expect(result.current.isICLora).toBe(true);
    // Exposed max_height (1088) is not a clean multiple of 128 -> floored to 1024.
    expect(result.current.limits.maxHeight).toBe(1024);

    // Requesting the full 1088 must clamp to 1024, not round up past the ceiling.
    act(() => result.current.setHeight(1088, true));
    expect(result.current.values.height).toBe(1024);

    // Arbitrary values snap to the nearest 128 (snap path).
    act(() => result.current.setWidth(1000, true));
    expect(result.current.values.width).toBe(1024);
    expect(result.current.values.width % 128).toBe(0);

    act(() => result.current.setHeight(200, true));
    expect(result.current.values.height).toBe(256);
    expect(result.current.values.height % 128).toBe(0);
  });

  describe("N3: reference-video loras gate", () => {
    it("conditioningAttentionStrength/referenceVideoStrength default to null and are sent only once set, alongside a ready + lora'd reference video", async () => {
      const mockBridge = createMockBridge({ delayMs: 0 });
      const { result } = renderHook(() =>
        useGenerationForm(FALLBACK_APP_CONFIG, "a cat <lora:Pixar_Toon:1.0>", { nativeBridge: mockBridge }),
      );
      expect(result.current.conditioningAttentionStrength).toBeNull();
      expect(result.current.referenceVideoStrength).toBeNull();

      await act(async () => {
        await result.current.referenceVideo.pick();
      });
      await waitFor(() => expect(result.current.referenceVideo.state.status).toBe("ready"));

      expect(result.current.toGenerateRequest()).not.toHaveProperty("conditioning_attention_strength");

      act(() => result.current.setConditioningAttentionStrength(0.7));
      act(() => result.current.setReferenceVideoStrength(0));

      const request = result.current.toGenerateRequest();
      expect(request.conditioning_attention_strength).toBe(0.7);
      expect(request.reference_video_strength).toBe(0); // 0 is a valid, distinct value
    });
  });

  describe("IC-LoRA UI redesign (第5波): state-owned control LoRA <-> reference-video gate", () => {
    it("toGenerateRequest merges the control selection FIRST, then the prompt's style tags", async () => {
      const mockBridge = createMockBridge({ delayMs: 0 });
      const { result } = renderFormWithControlLora("a cat <lora:Pixar_Toon:1.0>", FALLBACK_APP_CONFIG, {
        nativeBridge: mockBridge,
      });

      act(() => result.current.setControlLora({ name: "canny-control", strength: 0.8 }));
      await act(async () => {
        await result.current.referenceVideo.pick();
      });
      await waitFor(() => expect(result.current.referenceVideo.state.status).toBe("ready"));

      const request = result.current.toGenerateRequest();
      expect(request.loras).toEqual([
        { name: "canny-control", strength: 0.8 },
        { name: "Pixar_Toon", strength: 1.0 },
      ]);
      expect(request.prompt).toBe("a cat"); // the style tag is still stripped from the body
      expect(request.reference_video_id).toBe(result.current.referenceVideo.state.id);
    });
  });

  describe("A2V (Group3 item11)", () => {
    // 2026-08-31: the clamp reads the marker's own value, so the two can never
    // disagree. These pin BOTH branches of the marker against the SAME hook
    // result rather than against a hard-coded number.
    it("clamps the wav auto-adjust to exactly spillThresholdFrames, on the legacy branch and the smart one", async () => {
      // Legacy branch: LTX 2.3's default configuration has no served row.
      const { result: legacy } = setupA2V(30, "a music video", { engineFamily: "ltx" });
      act(() => {
        void legacy.current.sourceAudio.pick();
      });
      await waitFor(() => expect(legacy.current.sourceAudio.state.status).toBe("ready"));
      await waitFor(() => expect(legacy.current.values.numFrames).toBe(legacy.current.spillThresholdFrames));
      expect(legacy.current.isComfortMarkerSmart).toBe(false);
      expect(legacy.current.values.numFrames).toBe(273);

      // Smart branch: LTX 2.5's served rows need the weight class alone, so the
      // same wav auto-adjusts to the smart 377 (4bit) instead — matching what
      // the marker shows.
      const { result: smart } = setupA2V(30, "a music video", { engineFamily: "ltx25", weightClass: "4bit" });
      act(() => {
        void smart.current.sourceAudio.pick();
      });
      await waitFor(() => expect(smart.current.sourceAudio.state.status).toBe("ready"));
      await waitFor(() => expect(smart.current.values.numFrames).toBe(smart.current.spillThresholdFrames));
      expect(smart.current.isComfortMarkerSmart).toBe(true);
      expect(smart.current.values.numFrames).toBe(377);
    });

    it("buildA2vRequest assembles a distilled single-clip A2V chain payload", async () => {
      const { result } = setupA2V(2.0);
      act(() => {
        void result.current.sourceAudio.pick();
      });
      await waitFor(() => expect(result.current.isA2v).toBe(true));

      const payload = result.current.buildA2vRequest([]);
      expect(payload.pipeline).toBe("distilled");
      expect(payload.num_inference_steps).toBe(8);
      expect(payload.guidance_scale).toBe(1.0);
      expect(payload.overlap_frames).toBe(3);
      expect(payload.overlap_strength).toBe(0.5);
      expect(payload.chunked_upsample).toBe(true);
      // §1-19 (2026-08-11): Single's A2V chain always requests the full-length
      // stage-2 window (1 clip = 1 tile, no seams).
      expect(payload.stage2_window).toBe("full_length");
      expect(payload.clips).toHaveLength(1);
      expect(payload.source_audio.audio_id).toBe(result.current.sourceAudio.state.id);
      expect(payload.source_audio.audio_id).toBeTruthy();
      // No reference-video / adapter fields on a plain A2V request.
      expect(payload).not.toHaveProperty("reference_video_id");
    });

    it("buildA2vRequest strips <lora:...> tags into loras[] and carries keyframes on the clip", async () => {
      const { result } = setupA2V(2.0, "a cat <lora:Pixar_Toon:1.5> dancing");
      act(() => {
        void result.current.sourceAudio.pick();
      });
      await waitFor(() => expect(result.current.isA2v).toBe(true));

      const conditioning = [{ image_id: "img-1", frame_idx: 0, strength: 1.0 }];
      const payload = result.current.buildA2vRequest(conditioning);
      expect(payload.prompt).toBe("a cat dancing");
      expect(payload.loras).toEqual([{ name: "Pixar_Toon", strength: 1.5 }]);
      expect(payload.clips[0].conditioning_images).toEqual(conditioning);
    });

    it("source audio and the IC-LoRA reference video are combinable (both isA2v and isICLora hold), carrying the reference fields when a loRA is present", async () => {
      const mockBridge = createMockBridge({ delayMs: 0 });
      const { result } = renderHook(() =>
        // A prompt STYLE tag supplies the loRA N3 requires alongside the
        // reference video, so `mergedLoras` is non-empty.
        useGenerationForm(FALLBACK_APP_CONFIG, "a cat <lora:Pixar_Toon:1.0>", { nativeBridge: mockBridge }),
      );

      // A reference video puts the form in IC-LoRA mode.
      await act(async () => {
        await result.current.referenceVideo.pick();
      });
      await waitFor(() => expect(result.current.referenceVideo.state.status).toBe("ready"));
      expect(result.current.isICLora).toBe(true);
      expect(result.current.isA2v).toBe(false);

      // Attaching audio now ALSO turns on A2V — the two coexist.
      act(() => {
        void result.current.sourceAudio.pick();
      });
      await waitFor(() => expect(result.current.sourceAudio.state.status).toBe("ready"));
      expect(result.current.isA2v).toBe(true);
      expect(result.current.isICLora).toBe(true);

      // The audio-driven chain payload carries the reference-video fields.
      const payload = result.current.buildA2vRequest([]);
      expect(payload.reference_video_id).toBe(result.current.referenceVideo.state.id);
      expect(payload.reference_video_id).toBeTruthy();
      expect(payload.loras).toEqual([{ name: "Pixar_Toon", strength: 1.0 }]);
    });

    // Contract v7 (drag-and-drop): `GenerationForm`'s SourceAudioSection
    // DropZone calls `form.attachSourceAudioByPath` (never
    // `sourceAudio.uploadPath` directly). This asserts the wav-duration
    // auto-adjust probe fires for a drop exactly as it does for a pick —
    // since §3-36 both paths feed the probe the same
    // `sourceAudio.state.filePath`, so this is the regression guard for that
    // unification as much as for the drop path itself.
    it("attachSourceAudioByPath (drag-and-drop) auto-adjusts numFrames just like pick() does", async () => {
      const mockFs = createMockFs({
        folders: {
          "C:\\Users\\mock\\Downloads": [{ name: "dropped.wav", sizeBytes: 4_096, mtimeMs: 0, durationSec: 2.0 }],
        },
      });
      const mockBridge = createMockBridge({ delayMs: 0, fs: mockFs });
      const { result } = renderHook(() =>
        useGenerationForm(FALLBACK_APP_CONFIG, "a music video", { nativeBridge: mockBridge }),
      );
      expect(result.current.isA2v).toBe(false);

      await act(async () => {
        await result.current.attachSourceAudioByPath("C:\\Users\\mock\\Downloads\\dropped.wav", "dropped.wav");
      });

      await waitFor(() => expect(result.current.sourceAudio.state.status).toBe("ready"));
      expect(result.current.isA2v).toBe(true);

      const expected = suggestFramesForAudio(2.0, result.current.values.frameRate);
      await waitFor(() => expect(result.current.values.numFrames).toBe(expected));
      expect(result.current.audioFramesAdjustedEvent).toEqual({ id: 1, frames: expected, durationSec: 2.0 });
    });
  });

  // Contract v7 (drag-and-drop): GenerationForm's ReferenceVideoSection
  // DropZone calls `form.referenceVideo.uploadPath` directly (no new
  // function needed — see useGenerationForm.ts's comment on the resnap
  // effect). This confirms that path alone, without ever going through
  // `pick()`/`ui.pickFile`, still drives the 128-grid re-snap.
  it("referenceVideo.uploadPath (drag-and-drop path) alone still triggers the IC-LoRA 128-grid re-snap", async () => {
    const mockBridge = createMockBridge({ delayMs: 0 });
    // Pin a generation_defaults height that is NOT a multiple of 128 (the real
    // default 768 happens to be one), so the 128-grid re-snap is observable
    // once IC-LoRA activates.
    const config: AppConfig = {
      ...FALLBACK_APP_CONFIG,
      generation_defaults: {
        ...FALLBACK_APP_CONFIG.generation_defaults,
        width: 512,
        height: 320,
        crop_output: null,
      },
    };
    const { result } = renderHook(() => useGenerationForm(config, "a cat", { nativeBridge: mockBridge }));

    expect(result.current.isICLora).toBe(false);
    // Default seed (config.generation_defaults): height 320 is NOT a multiple
    // of 128, so a real re-snap is observable once IC-LoRA activates.
    expect(result.current.values.height % 128).not.toBe(0);

    await act(async () => {
      await result.current.referenceVideo.uploadPath("C:\\Users\\mock\\Downloads\\ref.mp4", "ref.mp4");
    });

    await waitFor(() => expect(result.current.referenceVideo.state.status).toBe("ready"));
    expect(result.current.isICLora).toBe(true);
    expect(result.current.values.width % 128).toBe(0);
    expect(result.current.values.height % 128).toBe(0);
  });

  // Y1 (参照動画を外すとGenerate復帰不能になるバグの根治・案A): IC-LoRA mode is now
  // determined dynamically off the live reference video / control LoRA, not a
  // mount-frozen intent flag — so removing the reference video that a routed #2
  // auto-loaded relaxes the form back out of IC-LoRA mode and restores Generate.
  describe("Y1: dynamic IC-LoRA mode (removing the reference video restores Generate)", () => {
    it("a #2 reference video drops out of IC-LoRA mode when it is cleared, un-blocking isValid", async () => {
      const mockBridge = createMockBridge({ delayMs: 0 });
      // A valid prompt but no LoRA.
      const { result } = renderHook(() =>
        useGenerationForm(FALLBACK_APP_CONFIG, "a cat", { nativeBridge: mockBridge }),
      );
      // Clear the default crop so the isValid assertions isolate the IC-LoRA gate.
      act(() => result.current.setCropOutput(null));

      // Attach the reference video (the #2 auto-load). Now genuinely in IC-LoRA
      // mode; the lora-less prompt makes referenceNeedsLoras block Generate.
      await act(async () => {
        await result.current.referenceVideo.pick();
      });
      await waitFor(() => expect(result.current.referenceVideo.state.status).toBe("ready"));
      expect(result.current.isICLora).toBe(true);
      expect(result.current.validityReasons).toContain("referenceNeedsLoras");
      expect(result.current.isValid).toBe(false);

      // Remove the reference video (🔁/❌, id -> null). Pre-Y1 the frozen intent
      // kept isICLora true forever, leaving referenceNeedsLoras + Generate stuck.
      // Now the mode relaxes and Generate is restored; the 128-snapped dimensions
      // stay valid on the relaxed 64 grid (no dimensionsOffGrid).
      act(() => result.current.referenceVideo.clear());
      await waitFor(() => expect(result.current.referenceVideo.state.status).not.toBe("ready"));
      expect(result.current.isICLora).toBe(false);
      expect(result.current.validityReasons).not.toContain("referenceNeedsLoras");
      expect(result.current.validityReasons).not.toContain("dimensionsOffGrid");
      expect(result.current.isValid).toBe(true);
    });
  });

});

// W7: `validityReasons` is the structured breakdown behind `isValid`. Each case
// breaks exactly one gate and asserts the matching code appears; the invariant
// `isValid === (validityReasons.length === 0)` is checked throughout.
describe("useGenerationForm — validityReasons (W7)", () => {
  it("reports dimensionsOffGrid for an off-grid width, and clears it once re-snapped", () => {
    const { result } = renderHook(() => useGenerationForm(FALLBACK_APP_CONFIG, "a cat"));
    act(() => result.current.setCropOutput(null)); // isolate the dimension gate
    expect(result.current.validityReasons).toEqual([]);

    act(() => result.current.setWidth(500, false));
    expect(result.current.validityReasons).toContain("dimensionsOffGrid");
    expect(result.current.isValid).toBe(false);

    act(() => result.current.setWidth(500, true));
    expect(result.current.validityReasons).not.toContain("dimensionsOffGrid");
    expect(result.current.isValid).toBe(true);
  });

  it("reports numFramesOffGrid for an off-grid frame count", () => {
    const { result } = renderHook(() => useGenerationForm(FALLBACK_APP_CONFIG, "a cat"));
    act(() => result.current.setNumFrames(50, false)); // not 8n+1
    expect(result.current.validityReasons).toContain("numFramesOffGrid");
    expect(result.current.isValid).toBe(false);
  });

  // 件D 自由入力化 (2026-09-16): `setCropOutput` stores what it is handed,
  // unchanged. The two ways an invalid crop can arrive are covered here — a
  // value above the generation size, and an emptied input (`NaN`) — and both
  // survive in state while `isValid` refuses to submit them.
  it("keeps a hand-typed crop verbatim: over the generation size, then blank", () => {
    const { result } = renderHook(() => useGenerationForm(FALLBACK_APP_CONFIG, "a cat"));
    act(() => result.current.setCropOutput({ width: 5000, height: 768 }));
    expect(result.current.cropOutput).toEqual({ width: 5000, height: 768 });
    expect(result.current.validityReasons).toContain("cropInvalid");
    expect(result.current.isValid).toBe(false);

    act(() => result.current.setCropOutput({ width: NaN, height: 768 }));
    const crop = result.current.cropOutput;
    if (crop === null) throw new Error("expected a crop");
    expect(Number.isNaN(crop.width)).toBe(true);
    expect(crop.height).toBe(768);
    expect(result.current.validityReasons).toContain("cropInvalid");
    expect(result.current.isValid).toBe(false);
  });

  it("reports controlNeedsReference when a control LoRA is selected with no reference video", () => {
    const { result } = renderFormWithControlLora("a cat");
    act(() => result.current.setControlLora({ name: "canny-control", strength: 1.0 }));
    expect(result.current.validityReasons).toContain("controlNeedsReference");
    expect(result.current.isValid).toBe(false);
  });

  it("reports audioTooShort once numFrames outgrows the attached wav", async () => {
    const { result } = setupA2V(2.0);
    act(() => {
      void result.current.sourceAudio.pick();
    });
    await waitFor(() => expect(result.current.isA2v).toBe(true));
    await waitFor(() => expect(result.current.audioPrecheck?.ok).toBe(true));
    expect(result.current.validityReasons).not.toContain("audioTooShort");

    act(() => result.current.setNumFrames(FALLBACK_APP_CONFIG.limits.max_num_frames));
    expect(result.current.validityReasons).toContain("audioTooShort");
    expect(result.current.isValid).toBe(false);
  });

  // §1-113 G-7 (2026-11-01): an audio whose length cannot be measured here
  // (non-wav such as mp3/mp4 — the native probe answers `isWav: false`) must
  // NOT block Generate; the server's preflight (422 `SOURCE_AUDIO_TOO_SHORT`)
  // decides, same as Chained's `audioLengthKnown` rule. The assertion waits
  // until the probe has actually been called AND settled — asserting before
  // that would pass even with the old "unknown = too short" line.
  it("does not report audioTooShort for an unmeasurable (non-wav) audio once the probe has settled", async () => {
    const mockFs = createMockFs({
      folders: {
        "C:\\Users\\mock\\Downloads": [{ name: "song.mp3", sizeBytes: 4_096, mtimeMs: 0 }],
      },
    });
    const probes: Promise<unknown>[] = [];
    const bridge = recordsAudioProbes(createMockBridge({ delayMs: 0, fs: mockFs }), probes);
    const { result } = renderHook(() =>
      useGenerationForm(FALLBACK_APP_CONFIG, "a music video", { nativeBridge: bridge }),
    );
    const framesBefore = result.current.values.numFrames;

    await act(async () => {
      await result.current.attachSourceAudioByPath("C:\\Users\\mock\\Downloads\\song.mp3", "song.mp3");
    });
    await waitFor(() => expect(result.current.isA2v).toBe(true));
    await waitFor(() => expect(probes).toHaveLength(1));
    await act(async () => {
      await Promise.allSettled(probes);
    });

    expect(result.current.audioPrecheck).toBeNull();
    expect(result.current.validityReasons).not.toContain("audioTooShort");
    expect(result.current.validityReasons).toEqual([]);
    expect(result.current.isValid).toBe(true);
    // No auto-adjust for a non-wav (the rule stays wav-only).
    expect(result.current.values.numFrames).toBe(framesBefore);
  });

  // §1-6 拡張 (2026-08-01): #2 IC-LoRA の参照動画もリボン範囲で切り出すように
  // なったので、切り出しを頼んだのに `trimmed: true` が返らなかった場合は
  // Generate を止める。Chain 側 `sourceTrimFailed` と同型。
  describe("referenceTrimFailed (§1-6 拡張)", () => {
    it("reports referenceTrimFailed when a requested reference trim is not confirmed", async () => {
      const inner = createMockBridge({ delayMs: 0 });
      const { result } = renderHook(() =>
        useGenerationForm(FALLBACK_APP_CONFIG, "a cat", { nativeBridge: dropsTrimQuery(inner) }),
      );

      await act(async () => {
        await result.current.referenceVideo.uploadPath("C:\\v\\ref.mp4", "ref.mp4", {
          trim_start_sec: "1.000",
          trim_duration_sec: "5.000",
        });
      });
      await waitFor(() => expect(result.current.referenceVideo.state.status).toBe("ready"));

      expect(result.current.referenceVideo.state.trimFailed).toBe(true);
      expect(result.current.validityReasons).toContain("referenceTrimFailed");
      expect(result.current.isValid).toBe(false);
    });
  });

  describe("Dynamic Prompts propagation & C1 reference-video relaxation", () => {
    it("omits dynamic_prompts_* when disabled and sends them while preserving dynamic LoRA tags when enabled", () => {
      const off = renderHook(() =>
        useGenerationForm(FALLBACK_APP_CONFIG, "a cat {<lora:A:0.8>|<lora:B:0.6>} <lora:Static:1.0>", {
          dynamicPrompts: DYNAMIC_PROMPTS_DEFAULTS,
        }),
      );
      const offReq = off.result.current.toGenerateRequest();
      expect(offReq).not.toHaveProperty("dynamic_prompts_enabled");
      expect(offReq.loras).toEqual([
        { name: "A", strength: 0.8 },
        { name: "B", strength: 0.6 },
        { name: "Static", strength: 1.0 },
      ]);

      const enabled: DynamicPromptsSettings = {
        enabled: true,
        linkSeed: true,
        writeTemplateToMetadata: false,
      };
      const on = renderHook(() =>
        useGenerationForm(FALLBACK_APP_CONFIG, "a cat {<lora:A:0.8>|<lora:B:0.6>} <lora:Static:1.0>", {
          dynamicPrompts: enabled,
        }),
      );
      const onReq = on.result.current.toGenerateRequest();
      expect(onReq.prompt).toBe("a cat {<lora:A:0.8>|<lora:B:0.6>}");
      expect(onReq.loras).toEqual([{ name: "Static", strength: 1.0 }]);
      expect(onReq).toMatchObject({
        dynamic_prompts_enabled: true,
        dynamic_prompts_link_seed: true,
        dynamic_prompts_write_template: false,
      });
    });

    it("C1: relaxes referenceVideoNeedsLoras and still sends reference_video_id when Dynamic Prompts is enabled with dynamic syntax", async () => {
      const mockBridge = createMockBridge({ delayMs: 0 });
      const enabled: DynamicPromptsSettings = {
        enabled: true,
        linkSeed: false,
        writeTemplateToMetadata: true,
      };
      const { result } = renderHook(() =>
        useGenerationForm(FALLBACK_APP_CONFIG, "a cat {<lora:canny-control:1.0>|<lora:depth-control:1.0>}", {
          nativeBridge: mockBridge,
          dynamicPrompts: enabled,
        }),
      );

      await act(async () => {
        await result.current.referenceVideo.uploadPath("C:\\v\\ref.mp4", "ref.mp4");
      });
      await waitFor(() => expect(result.current.referenceVideo.state.status).toBe("ready"));

      expect(result.current.referenceVideoNeedsLoras).toBe(false);
      expect(result.current.validityReasons).not.toContain("referenceNeedsLoras");
      const req = result.current.toGenerateRequest();
      expect(req.reference_video_id).toBe(result.current.referenceVideo.state.id);
      expect(req.dynamic_prompts_enabled).toBe(true);
      expect(req).not.toHaveProperty("loras");
    });
  });
});

/**
 * §1-113 G-7: passes every call through to `inner`, but records each
 * `fs.probeAudioDuration` promise in `sink` so a test can wait until the
 * audio-length probe has really been made and has settled.
 */
function recordsAudioProbes(inner: NativeBridge, sink: Promise<unknown>[]): NativeBridge {
  return {
    ...inner,
    request<M extends BridgeMethod>(method: M, params: ParamsOf<M>): Promise<ResultOf<M>> {
      const pending = inner.request(method, params);
      if (method === "fs.probeAudioDuration") sink.push(pending);
      return pending;
    },
  };
}

/**
 * §1-6 拡張: a stand-in for an OLD native build (or any backend that cannot cut)
 * — it strips contract v10's `query` before the call reaches the mock, so the
 * response comes back with `trimmed: false` even though a trim was asked for.
 * That is exactly the situation `referenceTrimFailed` exists to catch. Mirrors
 * `modes/chained/useChainForm.test.ts`'s helper of the same name.
 */
function dropsTrimQuery(inner: NativeBridge): NativeBridge {
  return {
    ...inner,
    request<M extends BridgeMethod>(method: M, params: ParamsOf<M>): Promise<ResultOf<M>> {
      if (method === "backend.uploadFile") {
        const { query: _dropped, ...rest } = params as ParamsOf<"backend.uploadFile">;
        return inner.request(method, rest as ParamsOf<M>);
      }
      return inner.request(method, params);
    },
  };
}
