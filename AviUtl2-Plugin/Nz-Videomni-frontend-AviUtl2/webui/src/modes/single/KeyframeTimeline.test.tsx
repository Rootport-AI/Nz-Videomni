import { fireEvent, render } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { KeyframeTimeline, type KeyframeTimelineProps } from "./KeyframeTimeline";
import type { KeyframeItem } from "./keyframeUtils";

// Grid: multiple=8, offset=1. With numFrames=41 the valid positions are
// {0, 1, 9, 17, 25, 33}; numFrames-1 = 40 and maxPlaceable = 33. The track is
// pinned to left=0/width=400, so a frame `f` maps to clientX `f*10` and
// positionToRatio(f) = f/40 (e.g. 9 -> "22.5%", 25 -> "62.5%", 33 -> "82.5%").
// The left-edge snap-to-zero zone is max(offsetPx/2, 14) = max(5, 14) = 14px
// here, so any clientX <= 14 lands on position 0.
const NUM_FRAMES = 41;

function makeItem(id: string, frameIdx: number, withThumb = true): KeyframeItem {
  return {
    id,
    filePath: `C:/tmp/${id}.png`,
    fileName: `${id}.png`,
    imageId: `img-${id}`,
    thumbnailDataUrl: withThumb ? "data:image/png;base64,AAAA" : null,
    frameIdx,
    strength: 0.8,
    status: "ready",
    errorCode: null,
  };
}

function renderTimeline(overrides: Partial<KeyframeTimelineProps> = {}) {
  const onCommitFrameIdx = vi.fn();
  const props: KeyframeTimelineProps = {
    items: [],
    numFrames: NUM_FRAMES,
    frameRate: 24,
    multiple: 8,
    offset: 1,
    disabled: false,
    onCommitFrameIdx,
    ...overrides,
  };
  const utils = render(
    <LanguageProvider>
      <KeyframeTimeline {...props} />
    </LanguageProvider>,
  );
  // Fix the track geometry so clientX <-> frame conversion is deterministic.
  const track = utils.container.querySelector(".kf-track") as HTMLElement;
  vi.spyOn(track, "getBoundingClientRect").mockReturnValue({
    left: 0,
    right: 400,
    top: 0,
    bottom: 8,
    width: 400,
    height: 8,
    x: 0,
    y: 0,
    toJSON: () => ({}),
  } as DOMRect);
  return { ...utils, onCommitFrameIdx, track };
}

function barPins(container: HTMLElement): HTMLElement[] {
  return Array.from(container.querySelectorAll<HTMLElement>(".kf-pin-bar"));
}

describe("KeyframeTimeline", () => {
  it("commits the forward-slid landing value when dropped onto an occupied tick", () => {
    const items = [makeItem("a", 9), makeItem("b", 17)];
    const { container, onCommitFrameIdx } = renderTimeline({ items });
    const dragged = barPins(container)[0]!;

    fireEvent.pointerDown(dragged, { pointerId: 1 });
    fireEvent.pointerMove(dragged, { pointerId: 1, clientX: 170 }); // frame 17 (taken) -> 25
    fireEvent.pointerUp(dragged, { pointerId: 1, clientX: 170 });

    expect(onCommitFrameIdx).toHaveBeenCalledWith("a", 25);
  });

  it("the left end is 0, or the lower bound when there is one", () => {
    const dragToLeftEnd = (overrides: Partial<KeyframeTimelineProps>) => {
      const { container, onCommitFrameIdx, unmount } = renderTimeline({ items: [makeItem("a", 25)], ...overrides });
      const pin = barPins(container)[0]!;
      const valueMin = container.querySelector("[aria-valuemin]")!.getAttribute("aria-valuemin");
      fireEvent.pointerDown(pin, { pointerId: 1 });
      fireEvent.pointerMove(pin, { pointerId: 1, clientX: 0 });
      fireEvent.pointerUp(pin, { pointerId: 1, clientX: 0 });
      unmount();
      return [valueMin, onCommitFrameIdx.mock.calls.at(-1)];
    };
    expect(dragToLeftEnd({})).toEqual(["0", ["a", 0]]);
    expect(dragToLeftEnd({ min: 17 })).toEqual(["17", ["a", 17]]);
  });
});
