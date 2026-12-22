import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type { NativeBridge } from "../../bridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { ReferenceAccordion } from "./ReferenceAccordion";
import type { ReferenceAccordionProps } from "./ReferenceAccordion";
import { createInitialState, referenceReducer, summarizeReference } from "./referenceRules";
import type { ReferenceRules, ReferenceSlotsApi, ReferenceState } from "./referenceRules";

const RULES: ReferenceRules = {
  maxImages: 9,
  maxVideos: 3,
  maxAudios: 3,
  maxTotal: 12,
  videoTotalSec: 15,
  audioTotalSec: 15,
  clipMinSec: 2,
};

/** Fills a slot through the real reducer (attachStart then attachDone). */
function fill(
  state: ReferenceState,
  kind: "picture" | "video" | "audio",
  slot: number,
  durationSec: number | null = null,
): ReferenceState {
  const started = referenceReducer(state, {
    type: "attachStart",
    kind,
    slot,
    filePath: `C:\\x\\${kind}${slot}`,
    fileName: `${kind}${slot}.bin`,
  });
  return referenceReducer(started, {
    type: "attachDone",
    kind,
    slot,
    id: `id-${kind}-${slot}`,
    durationSec,
    thumbnailDataUrl: null,
    trimFailed: false,
  });
}

function makeApi(state: ReferenceState, overrides: Partial<ReferenceSlotsApi> = {}): ReferenceSlotsApi {
  return {
    state,
    summary: summarizeReference(state, RULES),
    rules: RULES,
    attach: vi.fn().mockResolvedValue(undefined),
    pick: vi.fn().mockResolvedValue(undefined),
    adopt: vi.fn(),
    clear: vi.fn(),
    attachToFirstEmpty: vi.fn().mockReturnValue(1),
    setEnabled: vi.fn(),
    setA2vSlot: vi.fn(),
    ...overrides,
  };
}

function renderAccordion(api: ReferenceSlotsApi, props: Partial<ReferenceAccordionProps> = {}) {
  const base: ReferenceAccordionProps = {
    api,
    openSignal: 0,
    onAppendTag: vi.fn(),
    a2v: {
      available: true,
      strength: 0.5,
      onStrengthChange: vi.fn(),
      strengthMin: 0,
      strengthMax: 1,
      strengthStep: 0.05,
      tooShortWarning: null,
    },
    ...props,
  };
  const view = render(
    <LanguageProvider>
      <ReferenceAccordion {...base} />
    </LanguageProvider>,
  );
  return { ...view, props: base };
}

function enabled(state: ReferenceState): ReferenceState {
  return referenceReducer(state, { type: "setEnabled", enabled: true });
}

describe("ReferenceAccordion", () => {
  it("appends the card's tag from the pen button and calls pick / clear", async () => {
    let state = enabled(createInitialState(RULES));
    state = fill(state, "video", 2, 5);
    const api = makeApi(state);
    const { props } = renderAccordion(api);
    const card = screen.getByTestId("ref-slot-video-2");
    await userEvent.click(within(card).getByRole("button", { name: /add this tag/i }));
    expect(props.onAppendTag).toHaveBeenCalledWith("<Video 2>");
    await userEvent.click(within(card).getByRole("button", { name: /change file/i }));
    expect(api.pick).toHaveBeenCalledWith("video", 2);
    await userEvent.click(within(card).getByRole("button", { name: /clear this card/i }));
    expect(api.clear).toHaveBeenCalledWith("video", 2);
  });

  // 台帳 §1-113: an Audios card also takes a video file (only its sound is used).
  it("attaches a dropped video file to an Audios card", async () => {
    const api = makeApi(enabled(createInitialState(RULES)));
    const nativeBridge = {
      requestWithFiles: vi.fn().mockResolvedValue({ files: [{ filePath: "C:/a/clip.mp4", fileName: "clip.mp4" }] }),
    } as unknown as NativeBridge;
    renderAccordion(api, { nativeBridge });
    fireEvent.drop(screen.getByTestId("ref-slot-audio-1"), {
      dataTransfer: { files: [new File([], "clip.mp4")] },
    });
    await waitFor(() => expect(api.attach).toHaveBeenCalledWith("audio", 1, "C:/a/clip.mp4", "clip.mp4"));
  });

  it("shows the truncated, too-short and unknown-length warnings", () => {
    let state = enabled(createInitialState(RULES));
    state = fill(state, "video", 1, 10);
    state = fill(state, "video", 2, 6); // truncated to 5s
    state = fill(state, "audio", 1, 1); // too short
    state = fill(state, "audio", 2, null); // unknown
    renderAccordion(makeApi(state));
    expect(within(screen.getByTestId("ref-slot-video-2")).getByText(/Only the first 5\.0s/)).toBeInTheDocument();
    expect(within(screen.getByTestId("ref-slot-video-1")).queryByText(/Only the first/)).toBeNull();
    expect(within(screen.getByTestId("ref-slot-audio-1")).getByText(/Shorter than 2s/)).toBeInTheDocument();
    expect(within(screen.getByTestId("ref-slot-audio-2")).getByText(/could not be measured/)).toBeInTheDocument();
  });
});
