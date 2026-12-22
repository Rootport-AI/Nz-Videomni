import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { ReactNode } from "react";
import { apiClient } from "../../api/client";
import type { BaseModelConstraints } from "../../api/types";
import { bridge } from "../../bridge";
import { createMockBridge } from "../../bridge/mockBridge";
import type { MockBridgeOptions } from "../../bridge/mockBridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { en } from "../../i18n/strings";
import { JobsProvider } from "../../jobs/JobsContext";
import { ACCELERATION_DEFAULTS } from "../../shell/accelerationSettings";
import { ToastProvider } from "../../shell/ToastContext";
import { PrefillPolicyProvider } from "../../shell/PrefillPolicyContext";
import { ShowNoteProvider } from "../../shell/NoteArea";
import { resolveGenerationConstraints } from "../../shell/generationConstraints";
import { __resetV2vRefLongStoreForTests } from "../batch-v2v-ref-long/store";
import { ChainedScreen } from "./ChainedScreen";
import type { ChainedScreenProps } from "./ChainedScreen";

// 台帳 §1-308: the Latent anchor accordion on the Chained screen — where it
// sits, when it is there, when it can be used, what the request carries, a
// base-model switch and a shrinking clip 1. Same harness as
// `ChainedScreen.h3.test.tsx` (the screen given MiniMax H3's served constraints).

const H3_BLOCK: BaseModelConstraints = {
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
};
const H3 = resolveGenerationConstraints(H3_BLOCK);
const LTX = resolveGenerationConstraints({
  num_frames: { step: 8, offset: 1, min: 9, max: 481 },
  dimension_multiple: 64,
  frame_rate: { min: 1, max: 60 },
  sampling: null,
});

const H3_PROPS: Partial<ChainedScreenProps> = {
  constraints: H3,
  a2vUnavailable: true,
  endSourceUnavailable: true,
  referenceUnavailable: true,
  endSourceHidden: true,
  referenceHidden: true,
  startImageStrengthHidden: true,
  loraAudioHidden: true,
};

const t = en.chained.latentAnchor;

function Providers({ children, nativeBridge }: { children: ReactNode; nativeBridge: ReturnType<typeof createMockBridge> }) {
  return (
    <LanguageProvider>
      <ToastProvider>
        <PrefillPolicyProvider>
          <ShowNoteProvider showNote={() => {}}>
            <JobsProvider nativeBridge={nativeBridge}>{children}</JobsProvider>
          </ShowNoteProvider>
        </PrefillPolicyProvider>
      </ToastProvider>
    </LanguageProvider>
  );
}

function screenWith(nativeBridge: ReturnType<typeof createMockBridge>, extra: Partial<ChainedScreenProps>) {
  return (
    <Providers nativeBridge={nativeBridge}>
      <ChainedScreen
        prompt="a cat riding a skateboard"
        baseUrl={null}
        nativeBridge={nativeBridge}
        highlightedJobId={null}
        onJobSubmitted={() => {}}
        controlLoraNames={new Set()}
        {...extra}
      />
    </Providers>
  );
}

async function renderChain(extra: Partial<ChainedScreenProps> = H3_PROPS, options: Omit<MockBridgeOptions, "delayMs"> = {}) {
  const nativeBridge = createMockBridge({ delayMs: 0, ...options });
  const utils = render(screenWith(nativeBridge, extra));
  await screen.findByText(/^clip 1$/i, {}, { timeout: 5_000 });
  return { ...utils, rerenderWith: (next: Partial<ChainedScreenProps>) => utils.rerender(screenWith(nativeBridge, next)) };
}

const CHAIN_PATH = "/api/v1/generate/chain";

function lastChainBody(spy: { mock: { calls: unknown[][] } }): Record<string, unknown> {
  const calls = spy.mock.calls.filter(
    (c) => c[0] === "backend.request" && (c[1] as { path?: string }).path === CHAIN_PATH,
  );
  const last = calls[calls.length - 1];
  return ((last?.[1] as { body?: Record<string, unknown> } | undefined)?.body ?? {}) as Record<string, unknown>;
}

const accordion = (container: HTMLElement) => container.querySelector("details.latent-anchor-accordion");
const checkbox = () => screen.getByRole("checkbox", { name: t.enableLabel });
const clipNumbers = (container: HTMLElement) =>
  Array.from(container.querySelectorAll<HTMLInputElement>(".clip-card input[type='number']"));

/** Sets every clip's duration (a stepper-style change snaps onto 17n+5). */
async function setClipLengths(container: HTMLElement, lengths: number[]) {
  for (const [i, n] of lengths.entries()) {
    fireEvent.change(clipNumbers(container)[i]!, { target: { value: String(n) } });
    await waitFor(() => expect(clipNumbers(container)[i]!.value).toBe(String(n)));
  }
}

async function generate(user: ReturnType<typeof userEvent.setup>) {
  const button = screen.getByRole("button", { name: /^generate$/i });
  await waitFor(() => expect(button).toBeEnabled(), { timeout: 5_000 });
  await user.click(button);
}

afterEach(async () => {
  vi.restoreAllMocks();
  __resetV2vRefLongStoreForTests();
  // Leave no job running on the app-wide fixture for the next file.
  for (let i = 0; i < 50; i += 1) {
    const jobs = await apiClient.listJobs();
    if (jobs.every((j) => j.status !== "queued" && j.status !== "running")) return;
  }
});

describe("ChainedScreen — Latent anchor (台帳 §1-308)", () => {
  it("default 6 × 243: sends latent_anchor with all six default values", async () => {
    const requestSpy = vi.spyOn(bridge, "request");
    const { container } = await renderChain();
    const user = userEvent.setup();
    for (let i = 0; i < 4; i += 1) await user.click(screen.getByRole("button", { name: en.chained.addClipButton }));
    await waitFor(() => expect(clipNumbers(container)).toHaveLength(6));
    await setClipLengths(container, [243, 243, 243, 243, 243, 243]);
    await generate(user);
    await waitFor(() => expect(lastChainBody(requestSpy)).toHaveProperty("clips"));
    const body = lastChainBody(requestSpy);
    expect(body.latent_anchor).toEqual({
      strength: 1,
      ramp_end_frame: 70,
      anchor_start_frame: 1,
      anchor_end_frame: 243,
      cap_contrast_pct: 20,
      cap_color_pct: 100,
    });
    expect((body.clips as unknown[]).length).toBe(6);
    expect(Object.keys(body).at(-1)).toBe("latent_anchor");
  }, 30_000);

  it("pi-H3 on: greyed with its reason and no key; off again: the user's settings come back", async () => {
    const requestSpy = vi.spyOn(bridge, "request");
    const { container, rerenderWith } = await renderChain();
    await setClipLengths(container, [243, 243]);
    // A user value to see restored.
    const strength = within(accordion(container) as HTMLElement)
      .getByText(t.strengthLabel)
      .closest("label")!
      .querySelector<HTMLInputElement>('input[type="number"]')!;
    fireEvent.change(strength, { target: { value: "0.4" } });
    rerenderWith({ ...H3_PROPS, acceleration: { ...ACCELERATION_DEFAULTS, piH3: "4steps" } });
    await waitFor(() => expect(checkbox()).toBeDisabled());
    expect(checkbox()).not.toBeChecked();
    expect(checkbox()).toHaveAccessibleDescription(t.unavailable.piH3);
    // The reason is a line at the top of the accordion body, not a hover.
    const reasonLine = accordion(container)!.querySelector(".form-accordion-body")!.firstElementChild;
    expect(reasonLine).toHaveClass("latent-anchor-reason");
    expect(reasonLine?.textContent).toBe(t.unavailable.piH3);
    expect(strength).toBeDisabled();
    await generate(userEvent.setup());
    await waitFor(() => expect(lastChainBody(requestSpy)).toHaveProperty("clips"));
    expect(lastChainBody(requestSpy)).not.toHaveProperty("latent_anchor");
    expect(lastChainBody(requestSpy).pi_h3).toBe("4steps");

    rerenderWith(H3_PROPS);
    await waitFor(() => expect(checkbox()).toBeEnabled());
    expect(checkbox()).toBeChecked();
    expect(strength.value).toBe("0.4");
    expect(checkbox()).not.toHaveAccessibleDescription();
    expect(accordion(container)!.querySelector(".latent-anchor-reason")).toBeNull();
  }, 20_000);

  it("a Start source video (V2V): still usable and checked; the request carries both source_video and latent_anchor", async () => {
    // 裁定 120: V2V is no conflict (the server leaves clip 1's first 22 frames
    // out of the window), so the box stays as it was and the key rides along.
    const requestSpy = vi.spyOn(bridge, "request");
    const { container } = await renderChain(H3_PROPS, { pickFileName: "clip.mp4" });
    await setClipLengths(container, [243, 243]);
    const user = userEvent.setup();
    const source = container.querySelector(".source-section") as HTMLElement;
    await user.click(within(source).getByRole("button", { name: en.chained.sourceInput.chooseButton }));
    await screen.findByText(en.chained.sourceVideo.contextFramesHint(22), {}, { timeout: 5_000 });
    expect(checkbox()).toBeEnabled();
    expect(checkbox()).toBeChecked();
    expect(checkbox()).not.toHaveAccessibleDescription();
    expect(accordion(container)!.querySelector(".latent-anchor-reason")).toBeNull();
    await generate(user);
    await waitFor(() => expect(lastChainBody(requestSpy)).toHaveProperty("source_video"));
    const body = lastChainBody(requestSpy);
    // The window is what the slider shows (from frame 1); the server does the skipping.
    expect(body.latent_anchor).toEqual({
      strength: 1,
      ramp_end_frame: 70,
      anchor_start_frame: 1,
      anchor_end_frame: 243,
      cap_contrast_pct: 20,
      cap_color_pct: 100,
    });
  }, 20_000);

  it("a base-model switch puts every value back to its default (checkbox on)", async () => {
    const { container, rerenderWith } = await renderChain();
    await setClipLengths(container, [243, 243]);
    fireEvent.click(checkbox());
    const end = () => screen.getByRole("slider", { name: t.windowEndLabel });
    fireEvent.change(end(), { target: { value: "14" } });
    expect(end()).toHaveAttribute("aria-valuetext", t.frameValueText(238));

    rerenderWith({ constraints: LTX });
    await waitFor(() => expect(accordion(container)).toBeNull());
    rerenderWith(H3_PROPS);
    await waitFor(() => expect(accordion(container)).not.toBeNull());
    await setClipLengths(container, [243, 243]);
    expect(checkbox()).toBeChecked();
    expect(end()).toHaveAttribute("aria-valuetext", t.frameValueText(243));
  }, 20_000);
});
