import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Profiler, type ReactNode } from "react";
import { apiClient } from "../../api/client";
import type { TransformerRole } from "../../api/types";
import { bridge as appBridge } from "../../bridge";
import { createMockBridge } from "../../bridge/mockBridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { en } from "../../i18n/strings";
import { JobsProvider } from "../../jobs/JobsContext";
import { ToastProvider } from "../../shell/ToastContext";
import { PrefillPolicyProvider } from "../../shell/PrefillPolicyContext";
import { ShowNoteProvider } from "../../shell/NoteArea";
import { resolveGenerationConstraints } from "../../shell/generationConstraints";
import { dispatchChainCommand, resetChainLiveCommands } from "../../timeline/chainLiveCommands";
import type { ChainClipReferenceCommand } from "../../timeline/chainLiveCommands";
import { getChainDirty, resetProvisionalReservation } from "../../timeline/provisionalReservation";
import { ChainedScreen } from "./ChainedScreen";
import type { ChainedScreenProps } from "./ChainedScreen";

// §1-109: MiniMax H3's per-clip Reference cards on the Chained screen —
// rendered directly with H3's served constraints (which carry `reference`).
//  - the References checkbox (H3 only, default off) shows one embedded
//    accordion per clip; off hides them and keeps the cards;
//  - only the clips with a used card get `clips[i].references`, never off H3
//    and never on FL2VA;
//  - a card that will be sent and is still uploading blocks Generate;
//  - the notices are Create's, the "no references" one only when every clip
//    has none; a filled card makes the screen dirty.

const CHAIN_PATH = "/api/v1/generate/chain";

const H3_REFERENCE = resolveGenerationConstraints({
  num_frames: { step: 17, offset: 5, min: 22, max: 481 },
  dimension_multiple: 32,
  frame_rate: { min: 24, max: 24 },
  sampling: {
    num_inference_steps: { min: 1, max: 50, step: 1, default: 20 },
    shift_video: { min: 1, max: 20, step: 0.1, default: 12 },
    shift_audio: { min: 1, max: 20, step: 0.1, default: 3 },
  },
  chain: { overlap_frames: 22 },
  reference: {
    max_images: 9,
    max_videos: 3,
    max_audios: 3,
    max_total: 12,
    video_total_sec: 15,
    audio_total_sec: 15,
    clip_min_sec: 2,
  },
});

const H3_PROPS: Partial<ChainedScreenProps> = {
  constraints: H3_REFERENCE,
  v2vUnavailable: true,
  a2vUnavailable: true,
  endSourceUnavailable: true,
  referenceUnavailable: true,
  startImageUnavailable: true,
  batchI2vLongUnavailable: true,
};

const NOTICE = {
  fl2va: en.single.reference.notices.fl2vaLoaded,
  ref2va: en.single.reference.notices.ref2vaLoaded,
  none: en.single.reference.notices.noReferences,
};
const CARD_UPLOADING = en.single.generateReasons.referenceCardUploading;

let notes: string[] = [];

function Providers({ children, nativeBridge }: { children: ReactNode; nativeBridge: ReturnType<typeof createMockBridge> }) {
  return (
    <LanguageProvider>
      <ToastProvider>
        <PrefillPolicyProvider>
          <ShowNoteProvider showNote={(_kind, message) => notes.push(String(message))}>
            <JobsProvider nativeBridge={nativeBridge}>{children}</JobsProvider>
          </ShowNoteProvider>
        </PrefillPolicyProvider>
      </ToastProvider>
    </LanguageProvider>
  );
}

let commits = 0;

function renderChain(
  extra: Partial<ChainedScreenProps> = H3_PROPS,
  options: { holdUploads?: boolean; transformerRole?: TransformerRole | null } = {},
) {
  const nativeBridge = createMockBridge({ delayMs: 0, holdUploads: options.holdUploads ?? false });
  // Submissions go through the app-wide singleton client, so spy on that.
  const requestSpy = vi.spyOn(appBridge, "request");
  const tree = (props: Partial<ChainedScreenProps>, role: TransformerRole | null) => (
    <Providers nativeBridge={nativeBridge}>
      <Profiler id="chained" onRender={() => (commits += 1)}>
        <ChainedScreen
          prompt="a cat riding a skateboard"
          baseUrl={null}
          nativeBridge={nativeBridge}
          highlightedJobId={null}
          onJobSubmitted={() => {}}
          controlLoraNames={new Set()}
          transformerRole={role}
          {...props}
        />
      </Profiler>
    </Providers>
  );
  const view = render(tree(extra, options.transformerRole ?? null));
  const chainBodies = () =>
    requestSpy.mock.calls
      .filter((c) => c[0] === "backend.request" && (c[1] as { path?: string }).path === CHAIN_PATH)
      .map((c) => (c[1] as { body: Record<string, unknown> }).body);
  /** Another base model's props / role on the same screen instance (a switch). */
  const switchTo = (props: Partial<ChainedScreenProps>, role: TransformerRole | null = null) =>
    view.rerender(tree(props, role));
  return { ...view, nativeBridge, chainBodies, switchTo };
}

const clipCards = () => Array.from(document.querySelectorAll<HTMLElement>(".clip-card"));
const clipCard = (index: number) => {
  const card = clipCards()[index];
  if (!card) throw new Error(`no clip card ${index}`);
  return card;
};
const referencesBox = () => screen.queryByRole("checkbox", { name: en.chained.referencesToggleLabel });

async function waitForClips() {
  await screen.findByText(/^clip 1$/i, {}, { timeout: 5_000 });
}

function setReferences(on: boolean) {
  const box = referencesBox() as HTMLInputElement;
  if (box.checked !== on) fireEvent.click(box);
}

function openClipReference(card: HTMLElement) {
  const summary = within(card).getByText(en.single.reference.heading, { selector: "summary" });
  const details = summary.closest("details") as HTMLDetailsElement;
  if (!details.open) fireEvent.click(summary);
}

function pickPicture(card: HTMLElement, slotNumber: number) {
  openClipReference(card);
  const slot = within(card).getByTestId(`ref-slot-picture-${slotNumber}`);
  fireEvent.click(within(slot).getByRole("button", { name: en.single.reference.chooseButton }));
}

async function waitForReady(cardIndex: number, slotNumber: number) {
  await waitFor(
    () => {
      const slot = within(clipCard(cardIndex)).getByTestId(`ref-slot-picture-${slotNumber}`);
      expect(within(slot).getByRole("button", { name: en.single.reference.tagButton })).toBeEnabled();
      expect(slot.querySelector(".keyframe-spinner")).toBeNull();
    },
    { timeout: 5_000 },
  );
}

const generateButton = () => screen.getByRole("button", { name: /^generate$/i });

async function clickGenerate() {
  await waitFor(() => expect(generateButton()).toBeEnabled(), { timeout: 5_000 });
  fireEvent.click(generateButton());
}

/** On LTX the clips sit on the 8n+1 grid; re-applied until Generate opens. */
async function clickGenerateOnLtxGrid() {
  await waitFor(
    () => {
      for (const input of document.querySelectorAll<HTMLInputElement>(".clip-card input[type='number']")) {
        fireEvent.change(input, { target: { value: "121" } });
        fireEvent.blur(input);
      }
      expect(generateButton()).toBeEnabled();
    },
    { timeout: 5_000 },
  );
  fireEvent.click(generateButton());
}

const noticeShown = (text: string) => screen.queryByText(text, { selector: "p.warning-banner" }) !== null;

async function drainJobs(): Promise<void> {
  for (let i = 0; i < 50; i += 1) {
    const jobs = await apiClient.listJobs();
    if (jobs.every((j) => j.status !== "queued" && j.status !== "running")) return;
  }
}

beforeEach(() => {
  commits = 0;
  notes = [];
  resetProvisionalReservation();
});

afterEach(async () => {
  vi.restoreAllMocks();
  await drainJobs();
  resetProvisionalReservation();
  resetChainLiveCommands();
});

describe("ChainedScreen — §1-109 per-clip References", () => {
  it(
    "only the second clip holds a picture: clips[1].references alone, and ✒ appends to that clip's own prompt",
    async () => {
      const { chainBodies } = renderChain();
      await waitForClips();
      setReferences(true);
      pickPicture(clipCard(1), 2);
      await waitForReady(1, 2);

      // The ON badge follows the clip's own count (n ≥ 1).
      expect(within(clipCard(1)).getByText(en.single.reference.onBadge)).toBeInTheDocument();
      expect(within(clipCard(0)).queryByText(en.single.reference.onBadge)).toBeNull();

      const slot = within(clipCard(1)).getByTestId("ref-slot-picture-2");
      fireEvent.click(within(slot).getByRole("button", { name: en.single.reference.tagButton }));
      expect((within(clipCard(1)).getByRole("textbox") as HTMLTextAreaElement).value).toBe("<Picture 2>");
      expect((within(clipCard(0)).getByRole("textbox") as HTMLTextAreaElement).value).toBe("");

      await clickGenerate();
      await waitFor(() => expect(chainBodies()).toHaveLength(1), { timeout: 5_000 });
      const clips = chainBodies()[0]!.clips as Record<string, unknown>[];
      expect(clips).toHaveLength(2);
      expect(clips[0]).not.toHaveProperty("references");
      expect(clips[1]!.references).toEqual([{ kind: "picture", id: expect.stringMatching(/^mock-image-/), slot: 2 }]);
    },
    20_000,
  );

  it(
    "off: nothing is sent and the accordions hide, but the cards are kept for the next on",
    async () => {
      const { chainBodies } = renderChain();
      await waitForClips();
      setReferences(true);
      pickPicture(clipCard(0), 1);
      await waitForReady(0, 1);

      setReferences(false);
      expect(document.querySelector(".ref-accordion")).toBeNull();
      await clickGenerate();
      await waitFor(() => expect(chainBodies()).toHaveLength(1), { timeout: 5_000 });
      for (const clip of chainBodies()[0]!.clips as Record<string, unknown>[]) {
        expect(clip).not.toHaveProperty("references");
      }

      setReferences(true);
      await waitForReady(0, 1);
    },
    20_000,
  );

  it(
    "H3 with a card, then LTX: no references in the body and no checkbox; back on H3 the card is still there",
    async () => {
      const { chainBodies, switchTo } = renderChain();
      await waitForClips();
      setReferences(true);
      pickPicture(clipCard(0), 1);
      await waitForReady(0, 1);

      switchTo({});
      await waitFor(() => expect(referencesBox()).toBeNull(), { timeout: 5_000 });
      expect(document.querySelector(".ref-accordion")).toBeNull();
      await clickGenerateOnLtxGrid();
      await waitFor(() => expect(chainBodies()).toHaveLength(1), { timeout: 5_000 });
      for (const clip of chainBodies()[0]!.clips as Record<string, unknown>[]) {
        expect(clip).not.toHaveProperty("references");
      }

      switchTo(H3_PROPS);
      await waitFor(() => expect(referencesBox()).toBeChecked(), { timeout: 5_000 });
      await waitForReady(0, 1);
    },
    20_000,
  );

  it(
    "FL2VA: on shows ① and sends no references",
    async () => {
      const { chainBodies } = renderChain(H3_PROPS, { transformerRole: "fl2va" });
      await waitForClips();
      expect(noticeShown(NOTICE.fl2va)).toBe(false);
      setReferences(true);
      expect(noticeShown(NOTICE.fl2va)).toBe(true);
      pickPicture(clipCard(0), 1);
      await waitForReady(0, 1);

      await clickGenerate();
      await waitFor(() => expect(chainBodies()).toHaveLength(1), { timeout: 5_000 });
      for (const clip of chainBodies()[0]!.clips as Record<string, unknown>[]) {
        expect(clip).not.toHaveProperty("references");
      }
    },
    20_000,
  );

  it(
    "a card that will be sent and is still uploading blocks Generate with its reason; off does not",
    async () => {
      const { nativeBridge } = renderChain(H3_PROPS, { holdUploads: true });
      await waitForClips();
      await waitFor(() => expect(generateButton()).toBeEnabled(), { timeout: 5_000 });
      setReferences(true);
      pickPicture(clipCard(1), 1);
      await waitFor(
        () =>
          expect(within(clipCard(1)).getByTestId("ref-slot-picture-1").querySelector(".keyframe-spinner")).not.toBeNull(),
        { timeout: 5_000 },
      );
      expect(await screen.findByText(CARD_UPLOADING, {}, { timeout: 5_000 })).toBeInTheDocument();
      expect(generateButton()).toBeDisabled();

      // Off: the card would not be sent, so it does not block.
      setReferences(false);
      await waitFor(() => expect(screen.queryByText(CARD_UPLOADING)).not.toBeInTheDocument(), { timeout: 5_000 });
      expect(generateButton()).toBeEnabled();

      setReferences(true);
      expect(await screen.findByText(CARD_UPLOADING, {}, { timeout: 5_000 })).toBeInTheDocument();
      act(() => nativeBridge.releaseUploads());
      await waitForReady(1, 1);
      expect(screen.queryByText(CARD_UPLOADING)).not.toBeInTheDocument();
      expect(generateButton()).toBeEnabled();
    },
    20_000,
  );
});

describe("ChainedScreen — right-clicked references", () => {
  const reference = (
    clipNumber: number,
    kind: ChainClipReferenceCommand["kind"],
    fileName: string,
  ): ChainClipReferenceCommand => ({
    type: "reference",
    clipIndex: clipNumber - 1,
    kind,
    filePath: `C:\\m\\${fileName}`,
    fileName,
  });
  const added = (clipNumber: number, fileName: string, grownTo: number | null = null) =>
    en.notes.addedToClip("reference", clipNumber, fileName, grownTo);
  const isOpen = (index: number) => clipCard(index).querySelector<HTMLDetailsElement>(".ref-accordion")!.open;

  /** Sends the commands and waits for as many notes. */
  async function rightClick(...commands: ChainClipReferenceCommand[]) {
    const expected = notes.length + commands.length;
    act(() => commands.forEach(dispatchChainCommand));
    await waitFor(() => expect(notes).toHaveLength(expected), { timeout: 5_000 });
  }

  it(
    "turns References on, opens that clip's cards and sends the file as its reference",
    async () => {
      const { chainBodies } = renderChain();
      await waitForClips();
      expect(referencesBox()).not.toBeChecked();
      await rightClick(reference(2, "picture", "a.png"));
      expect(notes).toEqual([added(2, "a.png")]);
      expect(referencesBox()).toBeChecked();
      expect([isOpen(0), isOpen(1)]).toEqual([false, true]);

      await waitForReady(1, 1);
      await clickGenerate();
      await waitFor(() => expect(chainBodies()).toHaveLength(1), { timeout: 5_000 });
      const clips = chainBodies()[0]!.clips as Record<string, unknown>[];
      expect(clips).toHaveLength(2);
      expect(clips[0]).not.toHaveProperty("references");
      expect(clips[1]!.references).toEqual([{ kind: "picture", id: expect.stringMatching(/^mock-image-/), slot: 1 }]);
    },
    20_000,
  );

  it("a clip that is not there yet is added first, as long as the last one; a closed accordion already on screen opens too", async () => {
    renderChain();
    await waitForClips();
    const duration = (index: number) => clipCard(index).querySelector<HTMLInputElement>("input[type='number']")!;
    fireEvent.change(duration(1), { target: { value: "226" } });
    fireEvent.blur(duration(1));
    await rightClick(reference(4, "video", "b.mp4"), reference(1, "video", "c.mp4"));
    expect(notes).toEqual([added(4, "b.mp4", 4), added(1, "c.mp4")]);
    expect(clipCards()).toHaveLength(4);
    expect([1, 2, 3].map((index) => duration(index).value)).toEqual(["226", "226", "226"]);
    expect([0, 1, 2, 3].map(isOpen)).toEqual([true, false, false, true]);
    expect(within(clipCard(3)).getByTestId("ref-slot-video-1")).toHaveTextContent("b.mp4");
    expect(within(clipCard(0)).getByTestId("ref-slot-video-1")).toHaveTextContent("c.mp4");
  });

  it("four videos in a row: three go in, the fourth is refused and changes nothing", async () => {
    const { nativeBridge } = renderChain();
    const spy = vi.spyOn(nativeBridge, "request");
    await waitForClips();
    await rightClick(...["1.mp4", "2.mp4", "3.mp4", "4.mp4"].map((name) => reference(1, "video", name)));
    const full = en.notes.referenceSlotsFull(en.single.reference.rowTitle.video);
    expect(notes).toEqual([added(1, "1.mp4"), added(1, "2.mp4"), added(1, "3.mp4"), full]);
    expect(isOpen(0)).toBe(true);
    for (const slot of [1, 2, 3]) {
      expect(within(clipCard(0)).getByTestId(`ref-slot-video-${slot}`)).toHaveTextContent(`${slot}.mp4`);
    }

    setReferences(false);
    await rightClick(reference(1, "video", "5.mp4"));
    expect(notes.at(-1)).toBe(full);
    expect(referencesBox()).not.toBeChecked();
    expect(spy.mock.calls.filter(([method]) => method === "backend.uploadFile")).toHaveLength(3);
  });

  it("a clip that uses an earlier clip's references is refused, there yet or not: no clip added, nothing uploaded", async () => {
    const { nativeBridge } = renderChain();
    const spy = vi.spyOn(nativeBridge, "request");
    await waitForClips();
    setReferences(true);
    openClipReference(clipCard(0));
    fireEvent.click(within(clipCard(0)).getByRole("checkbox", { name: en.chained.clipReferenceFollow.label }));
    setReferences(false);

    await rightClick(reference(2, "picture", "a.png"), reference(5, "picture", "b.png"));
    expect(notes).toEqual(["Clip 2: Clip 1's references are used.", "Clip 5: Clip 1's references are used."]);
    expect(clipCards()).toHaveLength(2);
    expect(referencesBox()).not.toBeChecked();
    expect(spy.mock.calls.map(([method]) => method)).not.toContain("backend.uploadFile");
  });
});

describe("ChainedScreen — use the same references for the following clips", () => {
  const FOLLOW_LABEL = en.chained.clipReferenceFollow.label;
  const followBox = (index: number) => {
    const card = clipCard(index);
    openClipReference(card);
    return within(card).getByRole("checkbox", { name: FOLLOW_LABEL }) as HTMLInputElement;
  };
  const accordionsShown = () => clipCards().map((card) => card.querySelector(".ref-accordion") !== null);
  const addClip = () => fireEvent.click(screen.getByRole("button", { name: en.chained.addClipButton }));
  const sentClips = (bodies: Record<string, unknown>[]) => bodies[0]!.clips as { references?: { id: string }[] }[];

  async function renderFourClips(options: Parameters<typeof renderChain>[1] = {}) {
    const view = renderChain(H3_PROPS, options);
    await waitForClips();
    addClip();
    addClip();
    await waitFor(() => expect(clipCards()).toHaveLength(4), { timeout: 5_000 });
    setReferences(true);
    return view;
  }

  it(
    "on at clip 2: clips 3 and 4 lose their accordion and send clip 2's references; clip 1 sends its own",
    async () => {
      const { chainBodies } = await renderFourClips();
      pickPicture(clipCard(0), 1);
      pickPicture(clipCard(1), 1);
      // Clip 4 holds a picture of its own, which it must not send while hidden.
      pickPicture(clipCard(3), 1);
      await waitForReady(0, 1);
      await waitForReady(1, 1);
      await waitForReady(3, 1);
      fireEvent.click(followBox(1));
      expect(accordionsShown()).toEqual([true, true, false, false]);

      await clickGenerate();
      await waitFor(() => expect(chainBodies()).toHaveLength(1), { timeout: 5_000 });
      const clips = sentClips(chainBodies());
      const followed = clips[1]!.references!;
      expect(followed).toEqual([{ kind: "picture", id: expect.stringMatching(/^mock-image-/), slot: 1 }]);
      expect(clips[2]!.references).toEqual(followed);
      // Every upload gets a fresh mock id, so clip 4's own picture would differ.
      expect(clips[3]!.references).toEqual(followed);
      expect(clips[0]!.references![0]!.id).not.toBe(followed[0]!.id);
    },
    20_000,
  );

  it(
    "removing the checked clip: every card shows its accordion again, none checked",
    async () => {
      await renderFourClips();
      fireEvent.click(followBox(1));
      fireEvent.click(within(clipCard(1)).getByRole("button", { name: en.chained.removeClipButton }));
      await waitFor(() => expect(clipCards()).toHaveLength(3), { timeout: 5_000 });
      expect(accordionsShown()).toEqual([true, true, true]);
      for (let i = 0; i < 3; i += 1) expect(followBox(i).checked).toBe(false);
    },
    15_000,
  );

  it(
    "③ counts the cards in use: a picture on a hidden card only, with the followed card empty, shows ③",
    async () => {
      renderChain(H3_PROPS, { transformerRole: "ref2va" });
      await waitForClips();
      addClip();
      addClip();
      await waitFor(() => expect(clipCards()).toHaveLength(4), { timeout: 5_000 });
      setReferences(true);
      pickPicture(clipCard(3), 1);
      await waitForReady(3, 1);
      await waitFor(() => expect(noticeShown(NOTICE.none)).toBe(false), { timeout: 5_000 });

      fireEvent.click(followBox(1));
      await waitFor(() => expect(noticeShown(NOTICE.none)).toBe(true), { timeout: 5_000 });
    },
    20_000,
  );

  it(
    "a picture on a hidden card still makes the screen dirty",
    async () => {
      // Two clips: adding clips would make the form itself dirty.
      renderChain();
      await waitForClips();
      await waitFor(() => expect(getChainDirty()).toBe(false), { timeout: 5_000 });
      setReferences(true);
      pickPicture(clipCard(1), 1);
      await waitForReady(1, 1);
      await waitFor(() => expect(getChainDirty()).toBe(true), { timeout: 5_000 });

      fireEvent.click(followBox(0));
      expect(accordionsShown()).toEqual([true, false]);
      expect(getChainDirty()).toBe(true);
    },
    15_000,
  );
});
