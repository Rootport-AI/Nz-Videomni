import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ReactNode } from "react";
import { apiClient } from "../../api/client";
import type { BaseModelConstraints, GenerateChainRequest } from "../../api/types";
import { bridge as singletonBridge } from "../../bridge";
import { createMockBridge } from "../../bridge/mockBridge";
import type { MockBridge, MockBridgeOptions } from "../../bridge/mockBridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { en } from "../../i18n/strings";
import { JobsProvider } from "../../jobs/JobsContext";
import ltxChained from "../../recipe/__fixtures__/ltx-chained.json";
import { parseRecipe } from "../../recipe/recipe";
import { resolveGenerationConstraints } from "../../shell/generationConstraints";
import { ShowNoteProvider } from "../../shell/NoteArea";
import {
  PREFILL_FPS_POLICY_STORAGE_KEY,
  PREFILL_SIZE_POLICY_STORAGE_KEY,
  PrefillPolicyProvider,
} from "../../shell/PrefillPolicyContext";
import { ToastProvider, useToasts } from "../../shell/ToastContext";
import { dispatchChainCommand, resetChainLiveCommands } from "../../timeline/chainLiveCommands";
import type { ChainClipImageCommand } from "../../timeline/chainLiveCommands";
import {
  bindToJob,
  getChainDirty,
  publishChainReservation,
  reservePlacement,
  resetProvisionalReservation,
} from "../../timeline/provisionalReservation";
import { ChainedScreen } from "./ChainedScreen";
import type { ChainedScreenProps } from "./ChainedScreen";

// The clips' keyframes on the Chained screen: what goes out per clip, what
// holds Generate, what the other parts of the form may do to a clip that has an
// image, and the right-clicked images that join the chain being built.

const CHAIN_PATH = "/api/v1/generate/chain";

const H3: BaseModelConstraints = {
  num_frames: { step: 17, offset: 5, min: 22, max: 481 },
  dimension_multiple: 32,
  frame_rate: { min: 24, max: 24 },
  sampling: null,
  keyframes: { step: 1, offset: 0 },
  chain: { overlap_frames: 22 },
};

/** What `AppShell` derives from MiniMax H3's list. */
const H3_PROPS: Partial<ChainedScreenProps> = {
  constraints: resolveGenerationConstraints(H3),
  engineFamily: "h3",
  a2vUnavailable: true,
  endSourceUnavailable: true,
  referenceUnavailable: true,
  endSourceHidden: true,
  referenceHidden: true,
  startImageStrengthHidden: true,
};

/** The same with the references and the per-clip audio, i.e. with the question
 * about the clips the user edited. */
const H3_AUDIO_PROPS: Partial<ChainedScreenProps> = {
  ...H3_PROPS,
  a2vUnavailable: false,
  constraints: resolveGenerationConstraints({
    ...H3,
    reference: {
      max_images: 9,
      max_videos: 3,
      max_audios: 3,
      max_total: 12,
      video_total_sec: 15,
      audio_total_sec: 15,
      clip_min_sec: 2,
    },
    chain: { overlap_frames: 22, source_audio: { strength: { min: 0, max: 1, step: 0.05, default: 0.5 } } },
  }),
};

let notes: string[] = [];
const showNote = (_kind: string, message: ReactNode) => {
  notes.push(String(message));
};

/** Stands in for `shell/Toasts.tsx`, which the app mounts above the screens. */
function ToastSpy() {
  return <>{useToasts().toasts.map((toast) => toast.message)}</>;
}

function renderChain(options: MockBridgeOptions = {}, props: Partial<ChainedScreenProps> = {}) {
  const nativeBridge: MockBridge = createMockBridge({ delayMs: 0, ...options });
  const spy = vi.spyOn(nativeBridge, "request");
  const view = render(
    <LanguageProvider>
      <ToastProvider>
        <PrefillPolicyProvider>
          <ShowNoteProvider showNote={showNote}>
            <JobsProvider nativeBridge={nativeBridge}>
              <ChainedScreen
                prompt="a cat riding a skateboard"
                baseUrl={null}
                nativeBridge={nativeBridge}
                highlightedJobId={null}
                onJobSubmitted={() => {}}
                controlLoraNames={new Set()}
                {...props}
              />
              <ToastSpy />
            </JobsProvider>
          </ShowNoteProvider>
        </PrefillPolicyProvider>
      </ToastProvider>
    </LanguageProvider>,
  );
  return { ...view, nativeBridge, spy };
}

const settled = () => screen.findByText(/^clip 1$/i, {}, { timeout: 5_000 });
const clipCards = () => Array.from(document.querySelectorAll<HTMLElement>(".clip-card"));
const clipCard = (number: number) => {
  const card = clipCards()[number - 1];
  if (!card) throw new Error(`no clip ${number}`);
  return card;
};
const box = (number: number) =>
  within(clipCard(number)).getByRole("checkbox", { name: en.chained.clipKeyframes.toggleLabel });
/** The clip's FRAME boxes, i.e. where its images are shown. */
const positions = (number: number) =>
  Array.from(clipCard(number).querySelectorAll<HTMLInputElement>(".kfc-field input[type='number']")).map((i) =>
    Number(i.value),
  );
const durationInput = (number: number) =>
  within(clipCard(number)).getByText(en.chained.clipNumFramesLabel).closest(".field")!.querySelector<HTMLInputElement>(
    "input[type='number']",
  )!;
const durations = () => clipCards().map((_, i) => Number(durationInput(i + 1).value));
const sizeInput = (label: string) =>
  screen.getByText(label, { selector: ".field-label" }).closest("label")!.querySelector<HTMLInputElement>(
    "input[type='number']",
  )!;
const size = () => [Number(sizeInput(en.single.size.width).value), Number(sizeInput(en.single.size.height).value)];
const fpsInput = () => screen.getByRole<HTMLInputElement>("spinbutton", { name: /fps/i });
const type = (input: HTMLInputElement, value: number) => {
  fireEvent.focus(input);
  fireEvent.change(input, { target: { value: String(value) } });
  fireEvent.blur(input);
};
const generateButton = () => document.querySelector<HTMLButtonElement>(".generation-column .generate-button")!;
const seatCalls = (spy: ReturnType<typeof renderChain>["spy"]) =>
  spy.mock.calls
    .map(([method]) => method as string)
    .filter((method) => method === "timeline.insertProvisional" || method === "timeline.updateProvisionalReservation");

function imageCommand(clipNumber: number, fileName: string, media = { width: 1280, height: 768 }): ChainClipImageCommand {
  const filePath = `C:\\i\\${fileName}`;
  return {
    type: "image",
    intent: "image-to-clip-chain",
    clipIndex: clipNumber - 1,
    filePath,
    fileName,
    projectSize: null,
    seat: { placement: "A", material: { layer: 2, frameStart: 10, frameEnd: 130 } },
    selection: {
      hasRange: true,
      rangeStart: 10,
      rangeEnd: 130,
      selected: [
        {
          layer: 2,
          frameStart: 10,
          frameEnd: 130,
          effectName: "画像ファイル",
          filePath,
          objectName: fileName,
          textContent: null,
          mediaWidth: media.width,
          mediaHeight: media.height,
          mediaDurationSec: 0,
        },
      ],
      cursorFrame: 0,
      cursorLayer: 0,
      rate: 30,
      scale: 1,
      sampleRate: 44100,
    },
  };
}

/** Sends the commands and waits for as many notes. */
async function rightClick(...commands: ChainClipImageCommand[]) {
  const expected = notes.length + commands.length;
  act(() => commands.forEach(dispatchChainCommand));
  await waitFor(() => expect(notes).toHaveLength(expected), { timeout: 5_000 });
}

/** Sends the command and gives it more than the time it takes to land. */
async function clickAndGiveTime(command: ChainClipImageCommand) {
  act(() => dispatchChainCommand(command));
  await act(() => new Promise<void>((resolve) => setTimeout(resolve, 100)));
}

/** Drops a start source on its card and waits for it to be in. */
async function attachStartSource(container: HTMLElement) {
  fireEvent.drop(container.querySelector(".source-section")!, { dataTransfer: { files: [new File([], "clip.mp4")] } });
  await waitFor(() => expect(box(1)).toBeDisabled(), { timeout: 5_000 });
}

const dropAudio = (container: HTMLElement) =>
  fireEvent.drop(container.querySelector(".chain-audio-section")!, {
    dataTransfer: { files: [new File([], "track.mp3")] },
  });

const isChainCall = ([method, params]: readonly unknown[]) =>
  method === "backend.request" && (params as { path?: string }).path === CHAIN_PATH;

/** Presses Generate and returns the clips of the request that went out. */
async function generatedClips(): Promise<GenerateChainRequest["clips"]> {
  const spy = vi.spyOn(singletonBridge, "request");
  await waitFor(() => expect(generateButton()).toBeEnabled(), { timeout: 5_000 });
  fireEvent.click(generateButton());
  await waitFor(() => expect(spy.mock.calls.some(isChainCall)).toBe(true), { timeout: 5_000 });
  const params = spy.mock.calls.find(isChainCall)![1] as { body: GenerateChainRequest };
  return params.body.clips;
}

beforeEach(() => {
  notes = [];
  window.localStorage.setItem(PREFILL_SIZE_POLICY_STORAGE_KEY, "material");
  window.localStorage.setItem(PREFILL_FPS_POLICY_STORAGE_KEY, "panel");
});

afterEach(async () => {
  vi.restoreAllMocks();
  resetChainLiveCommands();
  resetProvisionalReservation();
  window.localStorage.clear();
  for (let i = 0; i < 50; i += 1) {
    const jobs = await apiClient.listJobs();
    if (jobs.every((j) => j.status !== "queued" && j.status !== "running")) return;
  }
});

describe("ChainedScreen — the clips' keyframes", () => {
  it("sends each clip's own images, and none of a clip whose box is off", async () => {
    renderChain();
    await settled();
    await rightClick(imageCommand(1, "a.png"), imageCommand(2, "b.png"), imageCommand(3, "c.png"));
    fireEvent.click(box(3));
    const clips = await generatedClips();
    expect(clips.map((clip) => clip.conditioning_images?.map((image) => image.frame_idx))).toEqual([[0], [17], undefined]);
    expect(clips[1]!.conditioning_images![0]).toHaveProperty("strength");
  });

  it("MiniMax H3: the images start at 22 on clip 2 and carry no strength", async () => {
    renderChain({}, H3_PROPS);
    await settled();
    await rightClick(imageCommand(2, "b.png"));
    expect(within(clipCard(2)).queryByText(en.single.keyframes.strengthLabel)).not.toBeInTheDocument();
    const clips = await generatedClips();
    expect(clips[1]!.conditioning_images).toEqual([{ image_id: expect.any(String), frame_idx: 22 }]);
    expect(clips[0]).not.toHaveProperty("conditioning_images");
  });

  it("holds Generate while an image uploads or sits out of range, and names the reason; a clip with its box off holds nothing", async () => {
    const { nativeBridge } = renderChain({ holdUploads: true });
    await settled();
    await waitFor(() => expect(generateButton()).toBeEnabled());
    act(() => dispatchChainCommand(imageCommand(2, "b.png")));
    expect(await screen.findByText(en.single.generateReasons.keyframeUploading)).toBeInTheDocument();
    expect(generateButton()).toBeDisabled();
    fireEvent.click(box(2));
    await waitFor(() => expect(generateButton()).toBeEnabled());
    fireEvent.click(box(2));

    act(() => nativeBridge.releaseUploads());
    await waitFor(() => expect(generateButton()).toBeEnabled(), { timeout: 5_000 });
    // A preset, like a longer overlap, moves things without asking: two images
    // on neighbouring positions end up on one.
    await rightClick(imageCommand(2, "c.png"));
    type(clipCard(2).querySelectorAll<HTMLInputElement>(".kfc-field input[type='number']")[1]!, 25);
    expect(positions(2)).toEqual([17, 25]);
    const overlap = screen.getByText(en.chained.overlapFramesLabel).closest(".field")!.querySelector("input")!;
    fireEvent.change(overlap, { target: { value: "4" } });
    const reason = en.chained.generateReasons.clipKeyframesInvalid([2]);
    expect(await screen.findByText(reason)).toBeInTheDocument();
    expect(positions(2)).toEqual([25, 25]);
    expect(generateButton()).toBeDisabled();
    fireEvent.click(box(2));
    await waitFor(() => expect(generateButton()).toBeEnabled());
    expect(screen.queryByText(reason)).not.toBeInTheDocument();
  });

  it("shortening a clip past an image asks first: Cancel keeps both, Apply drops the image", async () => {
    renderChain();
    await settled();
    await rightClick(imageCommand(2, "a.png"), imageCommand(2, "b.png"));
    const before = durations();
    const [first, second] = positions(2);
    expect(second).toBeGreaterThan(97);

    type(durationInput(2), 97);
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText(en.single.keyframes.shrinkModal.body(97, 1))).toBeInTheDocument();
    fireEvent.click(within(dialog).getByRole("button", { name: en.single.keyframes.shrinkModal.cancelButton }));
    await waitFor(() => expect(durations()).toEqual(before));
    expect(positions(2)).toEqual([first, second]);

    type(durationInput(2), 97);
    fireEvent.click(
      within(await screen.findByRole("dialog")).getByRole("button", { name: en.single.keyframes.shrinkModal.applyButton }),
    );
    await waitFor(() => expect(durations()[1]).toBe(97));
    expect(positions(2)).toEqual([first]);
  });

  it("the audio auto-fit leaves a clip that holds an image alone, box off included", async () => {
    const { container } = renderChain({ probeMediaInfoDurationSec: 20 });
    await settled();
    fireEvent.click(box(2));
    fireEvent.click(within(clipCard(2)).getByRole("button", { name: /^add keyframe/i }));
    fireEvent.click(box(2));
    const [, clip2] = durations();
    dropAudio(container);
    await waitFor(() => expect(container).toHaveTextContent(en.chained.sourceAudio.fitToast.adjusted(20)), {
      timeout: 5_000,
    });
    expect(durations()[1]).toBe(clip2);
    fireEvent.click(box(2));
    expect(positions(2)).toEqual([17]);
  });

  it("a start source greys clip 1 with the reason, keeps its images and does not send them", async () => {
    const { container } = renderChain();
    await settled();
    await rightClick(imageCommand(1, "a.png"), imageCommand(2, "b.png"));
    await attachStartSource(container);
    expect(within(clipCard(1)).getByText(en.chained.clipKeyframes.blockedBySourceVideo)).toBeInTheDocument();
    expect(positions(1)).toEqual([0]);
    expect(box(2)).toBeEnabled();
    const clips = await generatedClips();
    expect(clips[0]).not.toHaveProperty("conditioning_images");
    expect(clips[1]!.conditioning_images).toHaveLength(1);
  });

  it("an image makes the chain dirty even with its box off, so a remounting right-click asks first", async () => {
    renderChain();
    await settled();
    fireEvent.click(box(2));
    fireEvent.click(within(clipCard(2)).getByRole("button", { name: /^add keyframe/i }));
    await waitFor(() => expect(getChainDirty()).toBe(true));
    fireEvent.click(box(2));
    expect(getChainDirty()).toBe(true);
    fireEvent.click(box(2));
    fireEvent.click(within(clipCard(2)).getByRole("button", { name: en.single.keyframes.removeButton }));
    await waitFor(() => expect(getChainDirty()).toBe(false));
  });

  it("Batch i2v-long says the clips' images are not used, only while they would be", async () => {
    renderChain();
    await settled();
    await rightClick(imageCommand(1, "a.png"));
    expect(screen.getByText(en.batchI2vLong.notes.clipImagesIgnored)).toBeInTheDocument();
    fireEvent.click(box(1));
    expect(screen.queryByText(en.batchI2vLong.notes.clipImagesIgnored)).not.toBeInTheDocument();
  });
});

describe("ChainedScreen — right-clicked images", () => {
  it("the first one turns the clip's keyframes on, sizes the whole chain and places the seat; the next only joins", async () => {
    const { spy } = renderChain();
    await settled();
    const [defaultFrames] = durations();
    await rightClick(imageCommand(2, "a.png"));
    expect(notes).toEqual([en.notes.addedToClip("image", 2, "a.png", null)]);
    expect(box(2)).toBeChecked();
    expect(box(1)).not.toBeChecked();
    expect(positions(2)).toEqual([17]);
    expect(size()).toEqual([1280, 768]);
    const [frames1, frames2] = durations();
    expect(frames1).not.toBe(defaultFrames);
    expect(frames2).toBe(frames1);
    await waitFor(() => expect(seatCalls(spy)).toEqual(["timeline.insertProvisional"]));
    // The seat is as long as the finished chain: both clips less the overlap.
    expect(spy).toHaveBeenCalledWith(
      "timeline.insertProvisional",
      expect.objectContaining({ placement: "A", materialLayer: 2, numFrames: frames1! + frames2! - 17 }),
    );

    await rightClick(imageCommand(2, "b.png", { width: 640, height: 384 }));
    const [, second] = positions(2);
    expect(second).toBeGreaterThan(frames2! / 2);
    expect(size()).toEqual([1280, 768]);
    expect(durations()).toEqual([frames1, frames2]);
    expect(seatCalls(spy)).toHaveLength(1);
  });

  it("another first image, after the only one is removed, fits the chain again and takes the seat along", async () => {
    const { spy } = renderChain();
    await settled();
    await rightClick(imageCommand(1, "a.png", { width: 1920, height: 1088 }));
    const before = { size: size(), durations: durations() };
    await waitFor(() => expect(seatCalls(spy)).toEqual(["timeline.insertProvisional"]));
    fireEvent.click(within(clipCard(1)).getByRole("button", { name: en.single.keyframes.removeButton }));

    const material = { layer: 5, frameStart: 200, frameEnd: 260 };
    await rightClick({
      ...imageCommand(1, "b.png", { width: 640, height: 384 }),
      seat: { placement: "A", material },
    });
    expect(before.size).not.toEqual([640, 384]);
    expect(size()).toEqual([640, 384]);
    const [frames1, frames2] = durations();
    expect(frames1).toBeGreaterThan(before.durations[0]!);
    expect(frames2).toBe(frames1);
    await waitFor(() => expect(seatCalls(spy)).toHaveLength(2));
    expect(spy).toHaveBeenLastCalledWith(
      "timeline.updateProvisionalReservation",
      expect.objectContaining({
        materialLayer: 5,
        materialFrameStart: 200,
        materialFrameEnd: 260,
        numFrames: frames1! + frames2! - 17,
      }),
    );
  });

  it("leaves what was changed by hand: the size, the fps and one clip's length", async () => {
    window.localStorage.setItem(PREFILL_FPS_POLICY_STORAGE_KEY, "project");
    renderChain();
    await settled();
    const [defaultFrames] = durations();
    type(sizeInput(en.single.size.width), 1024);
    type(fpsInput(), 25);
    type(durationInput(1), 97);
    const sized = size();
    await rightClick(imageCommand(1, "a.png"));
    expect(size()).toEqual(sized);
    expect(fpsInput()).toHaveValue(25);
    expect(durations()[0]).toBe(97);
    expect(durations()[1]).not.toBe(defaultFrames);
  });

  it("leaves the lengths alone while a long audio is attached", async () => {
    const { container } = renderChain({ probeMediaInfoDurationSec: 28 });
    await settled();
    // A clip with a prompt of its own stays at the default length and the fit
    // lays the rest out around it.
    const [defaultFrames] = durations();
    fireEvent.change(clipCard(1).querySelector(".clip-prompt-input")!, { target: { value: "a dog" } });
    dropAudio(container);
    await waitFor(() => expect(durations()[1]).not.toBe(defaultFrames), { timeout: 5_000 });
    const fitted = durations();
    expect(fitted[0]).toBe(defaultFrames);
    await rightClick(imageCommand(1, "a.png", { width: 640, height: 384 }));
    expect(size()).toEqual([640, 384]);
    expect(durations()).toEqual(fitted);
  });

  it("leaves the length alone while an end source is attached", async () => {
    const { selection } = imageCommand(1, "end.png");
    renderChain({}, { initialIntent: { intent: "end-with-this", targetMode: "chained", selection } });
    await settled();
    await waitFor(() => expect(notes).toEqual([en.notes.loadedFromRightClick("end.png")]), { timeout: 5_000 });
    const seeded = durations();
    await rightClick(imageCommand(1, "a.png", { width: 640, height: 384 }));
    expect(positions(1)).toEqual([0]);
    expect(durations()).toEqual(seeded);
  });

  it("leaves the values a recipe filled in, even where they equal the defaults, and still places the seat", async () => {
    window.localStorage.setItem(PREFILL_FPS_POLICY_STORAGE_KEY, "project");
    const clip = ltxChained.request.clips[0]!;
    const parsed = parseRecipe(
      JSON.stringify({
        ...ltxChained,
        request: {
          ...ltxChained.request,
          width: 1280,
          height: 768,
          clips: [345, 345].map((num_frames) => ({ ...clip, num_frames })),
        },
      }),
    );
    if (!parsed.ok) throw new Error(parsed.reason);
    const { spy } = renderChain({}, { recipe: { recipe: parsed.recipe, controlLora: null } });
    await settled();
    await rightClick(imageCommand(1, "a.png", { width: 640, height: 384 }));
    expect(size()).toEqual([1280, 768]);
    expect(fpsInput()).toHaveValue(24);
    expect(durations()).toEqual([345, 345]);
    await waitFor(() => expect(seatCalls(spy)).toEqual(["timeline.insertProvisional"]));
  });

  it("adds the clips that are missing, as long as the last one, and says so", async () => {
    renderChain();
    await settled();
    await rightClick(imageCommand(1, "a.png"));
    type(durationInput(2), 97);
    await rightClick(imageCommand(4, "d.png"));
    expect(notes.at(-1)).toBe(en.notes.addedToClip("image", 4, "d.png", 4));
    expect(durations().slice(1)).toEqual([97, 97, 97]);
    expect(positions(4)).toEqual([17]);
  });

  it("a refused image changes nothing: no clip added, nothing uploaded, no seat moved", async () => {
    const { nativeBridge, container, spy } = renderChain();
    await settled();
    // A job holds the seat the first image would take.
    await reservePlacement(nativeBridge, {
      placement: "A",
      material: { layer: 1, frameStart: 0, frameEnd: 10 },
      numFrames: 49,
      genFps: 30,
      displayText: "(i2v)",
    });
    await bindToJob(nativeBridge, { jobId: "job-1", numFrames: 49, genFps: 30, displayText: "(i2v)" });
    spy.mockClear();
    const before = { durations: durations(), size: size() };
    await rightClick(imageCommand(5, "a.png"));
    expect(notes).toEqual([en.notes.reservationBusy]);
    expect({ durations: durations(), size: size() }).toEqual(before);
    expect(spy.mock.calls.map(([method]) => method)).not.toContain("backend.uploadFile");
    expect(seatCalls(spy)).toEqual([]);

    // With a start source in, no image takes the seat, so they join — not on clip 1.
    await attachStartSource(container);
    await rightClick(imageCommand(1, "b.png"), imageCommand(2, "c.png"));
    expect(notes.slice(1)).toEqual([
      en.chained.clipKeyframes.blockedBySourceVideo,
      en.notes.addedToClip("image", 2, "c.png", null),
    ]);
    expect(seatCalls(spy)).toEqual([]);
  });

  it("images clicked before the screen is there are taken in order; the ones with no room left are refused", async () => {
    const names = Array.from({ length: 11 }, (_, i) => `${i}.png`);
    names.forEach((name) => dispatchChainCommand(imageCommand(1, name)));
    renderChain();
    await settled();
    await waitFor(() => expect(notes).toHaveLength(11), { timeout: 10_000 });
    expect(notes).toContain(en.notes.keyframeLimitReached);
    const shown = Array.from(clipCard(1).querySelectorAll(".kfc-thumb img")).map((img) => img.getAttribute("alt"));
    expect(shown.length).toBeGreaterThan(1);
    expect(shown).toEqual(names.slice(0, shown.length));
  });

  it("an image clicked while the request is being sent waits, and lands once it is through", async () => {
    renderChain();
    await settled();
    let releaseSubmit = () => {};
    const submitHeld = new Promise<void>((resolve) => {
      releaseSubmit = resolve;
    });
    const request = singletonBridge.request.bind(singletonBridge) as (...args: unknown[]) => Promise<unknown>;
    const spy = vi.spyOn(singletonBridge, "request").mockImplementation((async (...args: unknown[]) => {
      if (isChainCall(args)) await submitHeld;
      return request(...args);
    }) as typeof singletonBridge.request);
    await waitFor(() => expect(generateButton()).toBeEnabled(), { timeout: 5_000 });
    fireEvent.click(generateButton());
    await waitFor(() => expect(spy.mock.calls.some(isChainCall)).toBe(true));

    await clickAndGiveTime(imageCommand(2, "a.png"));
    expect(notes).toEqual([]);
    expect(box(2)).not.toBeChecked();
    releaseSubmit();
    await waitFor(() => expect(notes).toEqual([en.notes.addedToClip("image", 2, "a.png", null)]), { timeout: 5_000 });
    expect(positions(2)).toEqual([17]);
  });

  it("an image clicked while the clips are in question waits for the answer, so Yes does not take it away", async () => {
    const { container } = renderChain({ probeMediaInfoDurationSec: 10 }, H3_AUDIO_PROPS);
    await settled();
    type(durationInput(1), 226);
    type(durationInput(2), 226);
    dropAudio(container);
    const yes = await screen.findByRole("button", { name: en.chained.sourceAudio.confirm.confirmLabel });

    await clickAndGiveTime(imageCommand(2, "a.png"));
    expect(notes).toEqual([]);
    expect(box(2)).not.toBeChecked();
    fireEvent.click(yes);
    await waitFor(() => expect(notes).toHaveLength(1), { timeout: 5_000 });
    expect(durations()[0]).toBe(209);
    expect(positions(2)).toEqual([22]);
  });

  it.each([
    { taker: "a Chained right-click", chained: true, calls: [] },
    { taker: "another screen", chained: false, calls: ["timeline.updateProvisionalReservation"] },
  ])("the first image and a seat already taken by $taker", async ({ chained, calls }) => {
    const { nativeBridge, spy } = renderChain();
    await settled();
    const { pendingId } = await reservePlacement(nativeBridge, {
      placement: "A",
      material: { layer: 1, frameStart: 0, frameEnd: 10 },
      numFrames: 49,
      genFps: 30,
      displayText: "(i2v)",
    });
    if (chained) publishChainReservation(pendingId);
    spy.mockClear();
    await rightClick(imageCommand(1, "a.png"));
    expect(seatCalls(spy)).toEqual(calls);
  });
});
