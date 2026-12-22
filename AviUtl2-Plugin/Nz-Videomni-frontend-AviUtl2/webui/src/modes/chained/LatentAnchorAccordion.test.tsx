import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { createMockBridge } from "../../bridge/mockBridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { en, LANG_STORAGE_KEY } from "../../i18n/strings";
import { resolveGenerationConstraints } from "../../shell/generationConstraints";
import { FALLBACK_APP_CONFIG } from "../single/defaultConfig";
import { LatentAnchorAccordion } from "./LatentAnchorAccordion";
import type { LatentAnchorView } from "./latentAnchor";
import { useChainForm } from "./useChainForm";
import type { UseChainFormResult } from "./useChainForm";

// 台帳 §1-308: the Latent anchor accordion driven by the real `useChainForm`
// under MiniMax H3's served constraints (the same block `GET /models` sends).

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

const nativeBridge = createMockBridge({ delayMs: 0 });
let form: UseChainFormResult;

interface HarnessProps {
  /** Laid over the form's view (e.g. an unavailable reason the chain alone would not give). */
  view?: Partial<LatentAnchorView> | undefined;
  /** The whole form busy (a submission in flight). */
  disabled?: boolean | undefined;
}

function Harness({ view, disabled }: HarnessProps) {
  form = useChainForm(FALLBACK_APP_CONFIG, "a cat", { nativeBridge, constraints: H3 });
  return (
    <LatentAnchorAccordion
      view={{ ...form.latentAnchor!, ...view }}
      controls={form.latentAnchorControls}
      disabled={disabled}
    />
  );
}

function renderAccordion(lengths: number[] = [243, 243], props: HarnessProps = {}) {
  const tree = (next: HarnessProps) => (
    <LanguageProvider>
      <Harness {...next} />
    </LanguageProvider>
  );
  const utils = render(tree(props));
  act(() => {
    form.applyClipLengths(lengths);
  });
  const details = utils.container.querySelector("details.latent-anchor-accordion") as HTMLDetailsElement;
  const body = details.querySelector(".form-accordion-body") as HTMLElement;
  return { ...utils, details, body, rerenderWith: (next: HarnessProps) => utils.rerender(tree(next)) };
}

const t = en.chained.latentAnchor;
const ramp = () =>
  (screen.getByText(t.rampLabel).closest("label") as HTMLElement).querySelector<HTMLInputElement>(
    'input[type="range"]',
  )!;
const rampNumber = () =>
  (screen.getByText(t.rampLabel).closest("label") as HTMLElement).querySelector<HTMLInputElement>(
    'input[type="number"]',
  )!;

afterEach(() => {
  window.localStorage.removeItem(LANG_STORAGE_KEY);
});

describe("LatentAnchorAccordion", () => {
  it("the window steps by 17 frames and ends …, 238, 243 (243-frame clip 1)", () => {
    renderAccordion();
    const end = screen.getByRole("slider", { name: t.windowEndLabel }) as HTMLInputElement;
    const start = screen.getByRole("slider", { name: t.windowStartLabel }) as HTMLInputElement;
    expect(end.max).toBe("15");
    expect(end).toHaveAttribute("aria-valuetext", t.frameValueText(243));
    fireEvent.change(end, { target: { value: "14" } });
    expect(end).toHaveAttribute("aria-valuetext", t.frameValueText(238));
    expect(form.latentAnchor?.window).toMatchObject({ start: 1, end: 238 });
    fireEvent.change(end, { target: { value: "13" } });
    expect(end).toHaveAttribute("aria-valuetext", t.frameValueText(221));
    fireEvent.change(start, { target: { value: "1" } });
    expect(start).toHaveAttribute("aria-valuetext", t.frameValueText(18));
    expect(screen.getByText(t.windowRangeText(18, 221))).toBeInTheDocument();
    // At least 51 frames: the start cannot pass 221 - 51 = 170 (frame 171).
    fireEvent.change(start, { target: { value: "15" } });
    expect(start).toHaveAttribute("aria-valuetext", t.frameValueText(171));
  });

  it("the なじませ区間 snaps when the thumb is let go: 22 -> 23, F - 21 -> F - 22, otherwise to its latent's first frame", () => {
    renderAccordion();
    fireEvent.change(ramp(), { target: { value: "22" } });
    expect(ramp().value).toBe("22"); // shown as it is while held
    fireEvent.pointerUp(ramp());
    expect(ramp().value).toBe("23");
    expect(form.latentAnchor?.rampEndFrame).toBe(23);
    // F = 243: F - 21 = 222 -> 221.
    fireEvent.change(ramp(), { target: { value: "222" } });
    fireEvent.pointerUp(ramp());
    expect(ramp().value).toBe("221");
    fireEvent.change(ramp(), { target: { value: "73" } });
    fireEvent.pointerUp(ramp());
    expect(ramp().value).toBe("70");
    // A typed number is held until Enter / blur, then snapped the same way.
    fireEvent.input(rampNumber(), { target: { value: "100" }, inputType: "insertText" });
    expect(rampNumber().value).toBe("100");
    fireEvent.keyDown(rampNumber(), { key: "Enter" });
    expect(rampNumber().value).toBe("99");
    fireEvent.input(rampNumber(), { target: { value: "5" }, inputType: "insertText" });
    fireEvent.blur(rampNumber());
    expect(rampNumber().value).toBe("23");
  });

  it("a focus pass commits nothing, so a value the clips clamped is not written over the user's", () => {
    renderAccordion([243, 56]);
    expect(ramp().value).toBe("34"); // 70 fitted to F - 22 = 34
    fireEvent.blur(ramp());
    fireEvent.keyUp(ramp(), { key: "Tab" });
    act(() => {
      form.applyClipLengths([243, 243]);
    });
    expect(ramp().value).toBe("70");
  });

  it("a one-step keyboard increase moves to the next latent instead of snapping back", () => {
    renderAccordion();
    fireEvent.change(ramp(), { target: { value: "71" } });
    fireEvent.keyUp(ramp(), { key: "ArrowRight" });
    expect(ramp().value).toBe("74");
    fireEvent.change(ramp(), { target: { value: "73" } });
    fireEvent.keyUp(ramp(), { key: "ArrowLeft" });
    expect(ramp().value).toBe("70");
    // The number box's stepper (a change with no inputType) commits at once, the same way.
    fireEvent.change(rampNumber(), { target: { value: "71" } });
    expect(rampNumber().value).toBe("74");
    fireEvent.change(rampNumber(), { target: { value: "73" } });
    expect(rampNumber().value).toBe("70");
  });
});
