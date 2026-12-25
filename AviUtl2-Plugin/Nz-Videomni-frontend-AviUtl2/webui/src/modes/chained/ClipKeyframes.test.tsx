import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { createMockBridge } from "../../bridge/mockBridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { en } from "../../i18n/strings";
import { FALLBACK_APP_CONFIG } from "../single/defaultConfig";
import { ClipKeyframes } from "./ClipKeyframes";
import type { ClipKeyframeEntry, ClipKeyframesProps } from "./ClipKeyframes";

// One Chained clip's keyframes: the position that counts (shown, checked, sent)
// is the stored one kept out of the carried-over frames; the stored one itself
// changes only when the user moves the image. Drawn on MiniMax H3's grid, where
// every frame is a position.

const H3_GRID = { step: 1, offset: 0 };

function renderClip(props: Partial<ClipKeyframesProps> = {}) {
  const register = vi.fn<(clipId: string, entry: ClipKeyframeEntry) => void>();
  const touchClip = vi.fn<(clipId: string) => void>();
  let current: ClipKeyframesProps = {
    clipId: "clip-b",
    config: FALLBACK_APP_CONFIG,
    nativeBridge: createMockBridge({ delayMs: 0 }),
    numFrames: 124,
    frameRate: 24,
    grid: H3_GRID,
    carriedOverFrames: 22,
    strengthHidden: true,
    blockedReason: null,
    disabled: false,
    touchClip,
    register,
    unregister: vi.fn(),
    ...props,
  };
  const tree = () => (
    <LanguageProvider>
      <ClipKeyframes {...current} />
    </LanguageProvider>
  );
  const view = render(tree());
  const rerender = (next: Partial<ClipKeyframesProps>) => {
    current = { ...current, ...next };
    view.rerender(tree());
  };
  const entry = () => register.mock.calls.at(-1)![1];
  const add = async (...positions: number[]) => {
    await act(async () => {
      for (const position of positions) await entry().ops.addFromPath(`C:\\i\\${position}.png`, `${position}.png`, position);
    });
  };
  return { ...view, rerender, entry, add, touchClip };
}

const box = () => screen.getByRole("checkbox", { name: en.chained.clipKeyframes.toggleLabel });
const frameInput = () => document.querySelector<HTMLInputElement>(".kfc-field input[type='number']")!;
const positions = (entry: ClipKeyframeEntry) => entry.items.map((item) => item.frameIdx);

describe("ClipKeyframes", () => {
  it("an image the carried-over frames grew over is shown and sent right after them, and goes back when they shrink", async () => {
    const { rerender, entry, add } = renderClip();
    fireEvent.click(box());
    await add(30);
    expect(frameInput()).toHaveValue(30);

    rerender({ carriedOverFrames: 39 });
    expect(screen.getByText(en.chained.clipKeyframes.carriedOverHint(39))).toBeInTheDocument();
    expect(frameInput()).toHaveValue(39);
    expect(positions(entry())).toEqual([39]);
    expect(entry().images.map((image) => image.frame_idx)).toEqual([39]);

    rerender({ carriedOverFrames: 22 });
    expect(frameInput()).toHaveValue(30);
    expect(entry().images.map((image) => image.frame_idx)).toEqual([30]);
  });

  it("follows a base model switch to another grid, and back", async () => {
    const { rerender, entry, add } = renderClip();
    await add(22, 60);
    rerender({ grid: { step: 8, offset: 1 }, carriedOverFrames: 17, numFrames: 121 });
    expect(positions(entry())).toEqual([17, 57]);
    rerender({ grid: H3_GRID, carriedOverFrames: 22, numFrames: 124 });
    expect(positions(entry())).toEqual([22, 60]);
  });

  it("pressing the pin or leaving the FRAME box unchanged keeps the stored position; a real move replaces it", async () => {
    const { container, rerender, entry, add } = renderClip();
    fireEvent.click(box());
    await add(30);
    rerender({ carriedOverFrames: 39 });

    const pin = container.querySelector(".kf-pin-bar")!;
    fireEvent.pointerDown(pin, { pointerId: 1 });
    fireEvent.pointerUp(pin, { pointerId: 1 });
    fireEvent.focus(frameInput());
    fireEvent.blur(frameInput());
    rerender({ carriedOverFrames: 22 });
    expect(positions(entry())).toEqual([30]);

    rerender({ carriedOverFrames: 39 });
    fireEvent.focus(frameInput());
    fireEvent.change(frameInput(), { target: { value: "50" } });
    fireEvent.blur(frameInput());
    rerender({ carriedOverFrames: 22 });
    expect(positions(entry())).toEqual([50]);
  });

  it("the box off, or a blocked clip, keeps the images and takes them out of use", async () => {
    const { rerender, entry, add } = renderClip();
    fireEvent.click(box());
    await add(30);
    expect(entry().active).toBe(true);

    fireEvent.click(box());
    expect(entry().active).toBe(false);
    expect(document.querySelector(".kfc-card")).toBeNull();
    fireEvent.click(box());
    expect(frameInput()).toHaveValue(30);

    rerender({ blockedReason: "blocked" });
    expect(entry().active).toBe(false);
    expect(screen.getByText("blocked")).toBeInTheDocument();
    expect(box()).toBeDisabled();
    expect(frameInput()).toBeDisabled();
    expect(positions(entry())).toEqual([30]);
  });

  it("is invalid when an image is past the end, or when two land on one position", async () => {
    const { rerender, entry, add } = renderClip();
    await add(24, 30);
    expect(entry().invalid).toBe(false);
    rerender({ numFrames: 30 });
    expect(entry().invalid).toBe(true);
    rerender({ numFrames: 124, carriedOverFrames: 39 });
    expect(positions(entry())).toEqual([39, 39]);
    expect(entry().invalid).toBe(true);
  });

  it("marks the clip as the user's own once it holds an image, box off included", async () => {
    const { add, touchClip } = renderClip();
    expect(touchClip).not.toHaveBeenCalled();
    await add(30);
    expect(box()).not.toBeChecked();
    await waitFor(() => expect(touchClip).toHaveBeenCalledWith("clip-b"));
  });
});
