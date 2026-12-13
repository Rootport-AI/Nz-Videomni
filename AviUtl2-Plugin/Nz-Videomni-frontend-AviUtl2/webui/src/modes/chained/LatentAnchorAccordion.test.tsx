import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { createMockBridge } from "../../bridge/mockBridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { en, ja, LANG_STORAGE_KEY } from "../../i18n/strings";
import { resolveGenerationConstraints } from "../../shell/generationConstraints";
import { FALLBACK_APP_CONFIG } from "../single/defaultConfig";
import { LatentAnchorAccordion } from "./LatentAnchorAccordion";
import type { LatentAnchorUnavailableReason, LatentAnchorView } from "./latentAnchor";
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

/** A view the given reason makes unusable (as `latentAnchorView` builds it: not active). */
const unusable = (reason: LatentAnchorUnavailableReason): Partial<LatentAnchorView> => ({
  unavailableReason: reason,
  active: false,
});

/** No element's hover carries `text`. */
function expectNoTitleWith(container: HTMLElement, text: string) {
  const titles = Array.from(container.querySelectorAll("[title]"), (el) => el.getAttribute("title") ?? "");
  expect(titles.filter((title) => title.includes(text))).toEqual([]);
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
  it("the checkbox does not open or close the accordion; the heading text does", () => {
    const { details } = renderAccordion();
    const checkbox = screen.getByRole("checkbox", { name: t.enableLabel });
    expect(details.open).toBe(false);
    expect(checkbox).toBeChecked();
    // Not wrapped in a <label>.
    expect(checkbox.closest("label")).toBeNull();
    fireEvent.click(checkbox);
    expect(checkbox).not.toBeChecked();
    expect(form.latentAnchor?.enabled).toBe(false);
    expect(details.open).toBe(false);
    fireEvent.click(screen.getByText(t.heading));
    expect(details.open).toBe(true);
    fireEvent.click(checkbox);
    expect(checkbox).toBeChecked();
    expect(details.open).toBe(true);
    fireEvent.click(screen.getByText(t.heading));
    expect(details.open).toBe(false);
  });

  it("hovers: the heading and every item carry the wording", () => {
    renderAccordion();
    expect(screen.getByText(t.heading)).toHaveAttribute("title", t.headingHint);
    expect(screen.getByText(t.strengthLabel).closest("label")).toHaveAttribute("title", t.strengthHint);
    expect(screen.getByText(t.rampLabel).closest("label")).toHaveAttribute("title", t.rampHint(22));
    expect(screen.getByText(t.windowLabel).closest(".field")).toHaveAttribute("title", t.windowHint);
    expect(screen.getByText(t.capHeading)).toBeInTheDocument();
    expect(screen.getByText(t.capContrastLabel).closest("label")).toHaveAttribute("title", t.capContrastHint);
    expect(screen.getByText(t.capColorLabel).closest("label")).toHaveAttribute("title", t.capColorHint);
  });

  it("the なじませ区間 hover's frame count is the served ramp_end_frame minimum - 1, not a literal", () => {
    renderAccordion([243, 243], { view: { rampRange: { min: 30, max: 221 } } });
    expect(screen.getByText(t.rampLabel).closest("label")).toHaveAttribute("title", t.rampHint(29));
  });

  it("ja: the owner's labels and hovers, verbatim", () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "ja");
    renderAccordion();
    const j = ja.chained.latentAnchor;
    expect(screen.getByText("Latent anchor")).toHaveAttribute(
      "title",
      "連結クリップ数が増えると、色調が濃くなる場合があります。それを補正します。",
    );
    expect(screen.getByText("補正の強さ").closest("label")).toHaveAttribute(
      "title",
      "クリップ1の色調にどれだけ近づけるかを指定します。強度が上がると細部がボヤける場合があります。",
    );
    expect(screen.getByText("なじませ区間").closest("label")).toHaveAttribute(
      "title",
      "補正の強さが最大になるまでの区間を指定します。クリップの繋ぎ目での色調の急変を防ぎ、自然になじませます。（冒頭と末尾の22フレームは指定できません）",
    );
    expect(screen.getByText("色調の基準区間").closest(".field")).toHaveAttribute(
      "title",
      "クリップ1のうち、色調補正の基準にする区間を指定します。",
    );
    expect(screen.getByText("補正の上限")).toBeInTheDocument();
    expect(screen.getByText("濃さ").closest("label")).toHaveAttribute(
      "title",
      "コントラスト・彩度の補正の効きすぎを防ぎます。",
    );
    expect(screen.getByText("色味").closest("label")).toHaveAttribute("title", "明るさ・色合いの補正の効きすぎを防ぎます。");
    expect(j.unavailable).toEqual({
      sourceVideo: "素材（冒頭）が動画のときは使えません。",
      piH3: "pi-H3 がオンのときは使えません。",
      singleClip: "クリップが 1 つのときは使えません。",
    });
  });

  it("the defaults on a 243-frame chain: strength 1.0, 70, the whole clip 1, 20 % / 100 %", () => {
    renderAccordion();
    expect(ramp().value).toBe("70");
    expect(ramp().min).toBe("0");
    expect(ramp().max).toBe("243");
    expect(screen.getByText(t.windowRangeText(1, 243))).toBeInTheDocument();
    const strength = screen.getByText(t.strengthLabel).closest("label")!.querySelector('input[type="range"]')!;
    expect(strength).toHaveValue("1");
    expect(screen.getByText(t.capContrastLabel).closest("label")!.querySelector('input[type="number"]')).toHaveValue(20);
    expect(screen.getByText(t.capColorLabel).closest("label")!.querySelector('input[type="number"]')).toHaveValue(100);
  });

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

  it("a later clip of 39 frames: the なじませ区間 is fixed at 23 and greyed", () => {
    renderAccordion([243, 39]);
    expect(ramp().value).toBe("23");
    expect(ramp()).toBeDisabled();
    expect(rampNumber()).toBeDisabled();
    // The rest stays live.
    expect(screen.getByRole("slider", { name: t.windowEndLabel })).toBeEnabled();
  });

  it("clip 1 under 56 frames: the window is the whole clip 1, greyed; the feature stays usable", () => {
    renderAccordion([39, 243]);
    expect(screen.getByRole("slider", { name: t.windowStartLabel })).toBeDisabled();
    expect(screen.getByRole("slider", { name: t.windowEndLabel })).toBeDisabled();
    expect(screen.getByText(t.windowRangeText(1, 39))).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: t.enableLabel })).toBeChecked();
    expect(form.buildRequest().latent_anchor).toMatchObject({ anchor_start_frame: 1, anchor_end_frame: 39 });
  });

  it("a single clip: unchecked, greyed, the reason at the top of the body; a second clip: the line goes", () => {
    const { container, body } = renderAccordion([243]);
    const checkbox = screen.getByRole("checkbox", { name: t.enableLabel });
    expect(checkbox).not.toBeChecked();
    expect(checkbox).toBeDisabled();
    const line = body.firstElementChild as HTMLElement;
    expect(line.tagName).toBe("P");
    expect(line).toHaveClass("latent-anchor-reason");
    expect(line.textContent).toBe(t.unavailable.singleClip);
    expect(checkbox).toHaveAccessibleDescription(t.unavailable.singleClip);
    expectNoTitleWith(container, t.unavailable.singleClip);
    expect(ramp()).toBeDisabled();
    // The user's choice is kept underneath.
    expect(form.latentAnchor?.enabled).toBe(true);
    expect(form.buildRequest()).not.toHaveProperty("latent_anchor");

    act(() => {
      form.applyClipLengths([243, 243]);
    });
    expect(checkbox).toBeEnabled();
    expect(checkbox).toBeChecked();
    expect(container.querySelector(".latent-anchor-reason")).toBeNull();
    expect(checkbox).not.toHaveAccessibleDescription();
  });

  it.each(["sourceVideo", "piH3", "singleClip"] as const)(
    "%s: the reason is the body's first element, the checkbox's description, and no hover",
    (reason) => {
      const { container, body } = renderAccordion([243, 243], { view: unusable(reason) });
      const text = t.unavailable[reason];
      const line = body.firstElementChild as HTMLElement;
      expect(line.tagName).toBe("P");
      expect(line).toHaveClass("latent-anchor-reason");
      expect(line.textContent).toBe(text);
      const checkbox = screen.getByRole("checkbox", { name: t.enableLabel });
      expect(checkbox).toBeDisabled();
      expect(checkbox).toHaveAccessibleDescription(text);
      expectNoTitleWith(container, text);
    },
  );

  it("usable again: the reason line and the checkbox's description go", () => {
    const { container, rerenderWith } = renderAccordion([243, 243], { view: unusable("piH3") });
    const checkbox = screen.getByRole("checkbox", { name: t.enableLabel });
    expect(container.querySelector(".latent-anchor-reason")).not.toBeNull();
    rerenderWith({});
    expect(checkbox).toBeEnabled();
    expect(container.querySelector(".latent-anchor-reason")).toBeNull();
    expect(checkbox).not.toHaveAccessibleDescription();
  });

  it("a busy form greys everything but shows no reason line; a reason still shows while busy", () => {
    const { container, rerenderWith } = renderAccordion([243, 243], { disabled: true });
    const checkbox = screen.getByRole("checkbox", { name: t.enableLabel });
    expect(checkbox).toBeDisabled();
    expect(ramp()).toBeDisabled();
    expect(container.querySelector(".latent-anchor-reason")).toBeNull();
    expect(checkbox).not.toHaveAccessibleDescription();

    rerenderWith({ disabled: true, view: unusable("piH3") });
    expect(container.querySelector(".latent-anchor-reason")?.textContent).toBe(t.unavailable.piH3);
    expect(checkbox).toHaveAccessibleDescription(t.unavailable.piH3);
  });
});
