import { act, renderHook } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createMockBridge } from "../../bridge/mockBridge";
import { resolveGenerationConstraints } from "../../shell/generationConstraints";
import { FALLBACK_APP_CONFIG } from "../single/defaultConfig";
import { useChainForm } from "../chained/useChainForm";
import { buildI2vLongTemplate, buildRowPayload } from "./buildI2vLongPayload";

// 台帳 §1-308 (DEVLOG §194.4 (h)): Batch i2v-long copies the Chain form's
// `buildRequest()` as its template, so the Latent anchor rides along — every
// row's request carries the same `latent_anchor` the Chained screen would send,
// and none when the screen would send none.

const H3 = resolveGenerationConstraints({
  num_frames: { step: 17, offset: 5, min: 22, max: 481 },
  dimension_multiple: 32,
  frame_rate: { min: 24, max: 24 },
  sampling: {
    num_inference_steps: { min: 1, max: 50, step: 1, default: 20 },
    shift_video: { min: 1, max: 20, step: 0.1, default: 12 },
    shift_audio: { min: 1, max: 20, step: 0.1, default: 3 },
  },
  chain: {
    overlap_frames: 22,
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

function renderChainForm() {
  const nativeBridge = createMockBridge({ delayMs: 0 });
  const hook = renderHook(() => useChainForm(FALLBACK_APP_CONFIG, "a cat", { nativeBridge, constraints: H3 }));
  act(() => {
    hook.result.current.applyClipLengths([243, 243, 243]);
  });
  return hook;
}

function rowOf(base: ReturnType<ReturnType<typeof renderChainForm>["result"]["current"]["buildRequest"]>) {
  return buildRowPayload(buildI2vLongTemplate({ base }), {
    imageId: "img-row-1",
    rowPrompt: "row",
    promptMode: "add",
    omitStrength: true,
  });
}

describe("Batch i2v-long inherits the Latent anchor (台帳 §1-308)", () => {
  it("each row carries the Chain form's latent_anchor, as it is", () => {
    const { result } = renderChainForm();
    act(() => {
      result.current.latentAnchorControls.setStrength(0.5);
      result.current.latentAnchorControls.setCapContrastPct(35);
    });
    const base = result.current.buildRequest();
    expect(base.latent_anchor).toEqual({
      strength: 0.5,
      ramp_end_frame: 70,
      anchor_start_frame: 1,
      anchor_end_frame: 243,
      cap_contrast_pct: 35,
      cap_color_pct: 100,
    });
    const row = rowOf(base);
    expect(row.latent_anchor).toEqual(base.latent_anchor);
    // The row's own changes are made as before.
    expect(row.clips[0]?.conditioning_images).toEqual([{ image_id: "img-row-1", frame_idx: 0 }]);
  });

  it("no row carries it while the Chain form sends none (unchecked)", () => {
    const { result } = renderChainForm();
    act(() => {
      result.current.latentAnchorControls.setEnabled(false);
    });
    const base = result.current.buildRequest();
    expect(base).not.toHaveProperty("latent_anchor");
    expect(rowOf(base)).not.toHaveProperty("latent_anchor");
  });
});
