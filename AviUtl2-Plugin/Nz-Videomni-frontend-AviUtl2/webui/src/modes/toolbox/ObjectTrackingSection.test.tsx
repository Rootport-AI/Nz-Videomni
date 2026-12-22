import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createMockBridge } from "../../bridge/mockBridge";
import type { MockBridgeOptions } from "../../bridge/mockBridge";
import type { ResultOf } from "../../bridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { OBJECT_TRACKING_DEFAULTS } from "../../shell/objectTrackingSettings";
import type { ObjectTrackingSettings } from "../../shell/objectTrackingSettings";
import { ObjectTrackingSection } from "./ObjectTrackingSection";
import type { ObjectTrackRequest } from "./useObjectTracking";

// §3-54 物体追尾 (2026-09-11). The panel's own behaviour, in isolation from the
// right-click spine (`App.trackRoute.test.tsx` covers that end to end): the
// seven controls, the mock model radio, what a run in flight does to them, the
// stop button, the unavailable state, and how a failure is worded.

/** A single selected 部分フィルタ spanning frames 100..340 on layer 4. */
function partialFilterSelection(): ResultOf<"timeline.getSelection"> {
  return {
    hasRange: false,
    rangeStart: 0,
    rangeEnd: 0,
    selected: [
      {
        layer: 4,
        frameStart: 100,
        frameEnd: 340,
        effectName: "部分フィルタ",
        filePath: null,
        objectName: "mosaic",
        textContent: null,
        mediaWidth: 0,
        mediaHeight: 0,
        mediaDurationSec: 0,
      },
    ],
    cursorFrame: 7,
    cursorLayer: 0,
    rate: 30,
    scale: 1,
    sampleRate: 44100,
  };
}

function trackRequest(): ObjectTrackRequest {
  return { selection: partialFilterSelection() };
}

interface RenderOptions {
  trackingAvailable?: boolean;
  trackingReason?: string;
  request?: ObjectTrackRequest | undefined;
  settings?: Partial<ObjectTrackingSettings>;
  bridgeOptions?: MockBridgeOptions;
  /** Controlled clock for the rate readout. */
  now?: () => number;
}

function renderSection(options: RenderOptions = {}) {
  const bridge = createMockBridge({ delayMs: 0, ...options.bridgeOptions });
  const handlers = {
    onSearchFactorChange: vi.fn(),
    onLostScoreThresholdChange: vi.fn(),
    onLostBehaviorChange: vi.fn(),
    onSmoothingChange: vi.fn(),
    onFollowSizeChange: vi.fn(),
    onKeyframeStrideChange: vi.fn(),
    onStartTracking: vi.fn(),
  };
  render(
    <LanguageProvider>
      <ObjectTrackingSection
        trackingAvailable={options.trackingAvailable ?? true}
        trackingReason={options.trackingReason}
        trackRequest={options.request}
        nativeBridge={bridge}
        settings={{ ...OBJECT_TRACKING_DEFAULTS, ...options.settings }}
        now={options.now}
        {...handlers}
      />
    </LanguageProvider>,
  );
  return { bridge, handlers };
}

const control = (name: RegExp | string) => screen.getAllByLabelText(name);

describe("ObjectTrackingSection — the seven settings", () => {
  beforeEach(() => {
    window.localStorage.clear();
  });
  afterEach(() => {
    window.localStorage.clear();
  });

  it("clamps a number box typed past the maximum", () => {
    const { handlers } = renderSection({ settings: { keyframeStride: 1 } });
    fireEvent.change(control(/keyframe interval/i)[1] as HTMLInputElement, {
      target: { value: "99" },
    });
    // Never above the slider's own ceiling, whatever was typed — native would
    // answer `BAD_REQUEST` minutes into a run otherwise.
    expect(handlers.onKeyframeStrideChange).toHaveBeenCalledWith(10);
  });
});

describe("ObjectTrackingSection — a run", () => {
  it("calls timeline.cancelTracking when Stop is pressed", async () => {
    const { bridge } = renderSection({
      request: trackRequest(),
      bridgeOptions: { delayMs: 40 },
    });
    const spy = vi.spyOn(bridge, "request");
    const stop = screen.getByRole("button", { name: /stop/i });
    // Synchronous check + `fireEvent.click`, no `await` before the click: `waitFor` waits a
    // `setTimeout(0)` after success, which can let the 40ms mock timer finish the run and disable Stop first.
    expect(stop).toBeEnabled();
    fireEvent.click(stop);
    await waitFor(() => {
      expect(spy.mock.calls.some(([m]) => m === "timeline.cancelTracking")).toBe(true);
    });
  });
});

// 🎯 追尾を開始 (2026-09-16): the panel's own entrance to a run. Everything
// past the pre-check belongs to `AppShell` — which is why the assertions below are
// about `onStartTracking` and about `timeline.trackObject` NOT being fired from
// here. `App.trackRoute.test.tsx` owns the other end of that road.
describe("ObjectTrackingSection — the start button", () => {
  const startButton = () => screen.getByRole("button", { name: /start tracking/i });

  it("is greyed while a run is in flight and comes back once it settles", async () => {
    renderSection({ request: trackRequest(), bridgeOptions: { holdUploads: false, delayMs: 30 } });
    await waitFor(() => {
      expect(startButton()).toBeDisabled();
    });
    await waitFor(() => {
      expect(startButton()).toBeEnabled();
    });
  });
});
