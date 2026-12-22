import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useState, type ReactNode } from "react";
import { bridge as appBridge } from "../../bridge";
import { createMockBridge, createMockFs } from "../../bridge/mockBridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { JobsProvider } from "../../jobs/JobsContext";
import { ToastProvider } from "../../shell/ToastContext";
import { PrefillPolicyProvider } from "../../shell/PrefillPolicyContext";
import { ShowNoteProvider } from "../../shell/NoteArea";
import { resolveGenerationConstraints } from "../../shell/generationConstraints";
import type { GenerationConstraints } from "../../shell/generationConstraints";
import { dispatchCreateCommand, resetCreateLiveCommands } from "../../timeline/createLiveCommands";
import type { TransformerRole } from "../../api/types";
import { SingleScreen } from "./SingleScreen";

// §1-107: the Reference accordion wired into Create. With MiniMax H3's
// constraints (which carry `reference`):
//  - ✒ appends the card's tag to the shared prompt with one space;
//  - an Audios card ticked "Audio to video" (Enable on) reaches `/generate` as
//    the usual `source_audio {audio_id, strength}`, through `form.sourceAudio`,
//    and no `references` (A2V is exclusive);
//  - Enable off: the tick does nothing (the checkbox is disabled, its check
//    kept), no `source_audio`, no `references`;
//  - Enable on + a tick on an empty card: Generate stops with its reason; on
//    a card still uploading, with the upload-wait reason (§1-117);
//  - Enable on: the used cards go out as `references` (not on FL2VA, never
//    off H3), a still-uploading card that would be sent blocks Generate, and
//    the role / empty notices show under Generate;
//  - 台帳 §1-119: with the `h3` engine family, the comfort marker counts the
//    Reference cards sent (a 15 s video moves it from 481 to 345);
// and with LTX's constraints Create is exactly as before.

const H3_CONSTRAINTS = resolveGenerationConstraints({
  num_frames: { step: 17, offset: 5, min: 22, max: 481 },
  dimension_multiple: 32,
  frame_rate: { min: 24, max: 24 },
  sampling: null,
  source_audio: { strength: { min: 0, max: 1, step: 0.05, default: 0.5 } },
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

const notes: { kind: string; message: string }[] = [];

/** Counts of `fs.probeAudioDuration` calls: how many were made and how many
 * have settled. Since §1-113 G-7 (2026-11-01) an attached audio whose length
 * is not yet measured no longer blocks Generate, so "Generate is enabled" no
 * longer means "the wav probe has finished" — the grid helpers below wait on
 * these counts instead. */
interface AudioProbeCounts {
  called: number;
  settled: number;
}

/** The counts of the LATEST `renderCreate`. Each render gets its own object,
 * so a late callback from an earlier test only touches that test's counts. */
let currentAudioProbes: AudioProbeCounts = { called: 0, settled: 0 };

function Providers({ children, nativeBridge }: { children: ReactNode; nativeBridge: ReturnType<typeof createMockBridge> }) {
  return (
    <LanguageProvider>
      <ToastProvider>
        <PrefillPolicyProvider>
          <ShowNoteProvider showNote={(kind, message) => notes.push({ kind, message })}>
            <JobsProvider nativeBridge={nativeBridge}>{children}</JobsProvider>
          </ShowNoteProvider>
        </PrefillPolicyProvider>
      </ToastProvider>
    </LanguageProvider>
  );
}

/** Owns the prompt the way `AppShell` does, and shows it for the assertions. */
function Harness({
  constraints,
  nativeBridge,
  initialPrompt,
  transformerRole = null,
  engineFamily,
}: {
  constraints: GenerationConstraints | undefined;
  nativeBridge: ReturnType<typeof createMockBridge>;
  initialPrompt: string;
  transformerRole?: TransformerRole | null;
  engineFamily?: string | undefined;
}) {
  const [prompt, setPrompt] = useState(initialPrompt);
  return (
    <>
      <output data-testid="prompt">{prompt}</output>
      <SingleScreen
        prompt={prompt}
        onPromptChange={setPrompt}
        baseUrl={null}
        constraints={constraints}
        transformerRole={transformerRole}
        engineFamily={engineFamily}
        nativeBridge={nativeBridge}
        highlightedJobId={null}
        onJobSubmitted={() => {}}
        controlLora={null}
        setControlLora={() => {}}
        controlLoraNames={new Set()}
      />
    </>
  );
}

function renderCreate(
  constraints: GenerationConstraints | undefined,
  initialPrompt = "a cat riding a skateboard",
  options: { transformerRole?: TransformerRole | null; holdUploads?: boolean; engineFamily?: string } = {},
) {
  // A 20 s wav, so the audio covers the form's default duration.
  const fs = createMockFs({
    folders: {
      "C:\\a": [{ name: "bg.wav", sizeBytes: 4_096, mtimeMs: 0, durationSec: 20 }],
      "C:\\v": [{ name: "clip.mp4", sizeBytes: 4_096, mtimeMs: 0, durationSec: 5 }],
    },
  });
  const nativeBridge = createMockBridge({ delayMs: 0, fs, holdUploads: options.holdUploads ?? false });
  // Count the audio-length probes (see `audioProbes`). "Settled" is marked a
  // macrotask later, so the form's own reaction to the answer (the wav
  // auto-adjust of Frames) has already run when a helper sees it.
  const audioProbes: AudioProbeCounts = { called: 0, settled: 0 };
  currentAudioProbes = audioProbes;
  const innerRequest = nativeBridge.request.bind(nativeBridge);
  vi.spyOn(nativeBridge, "request").mockImplementation(((method: string, params: unknown) => {
    const pending = (innerRequest as (m: string, p: unknown) => Promise<unknown>)(method, params);
    if (method === "fs.probeAudioDuration") {
      audioProbes.called += 1;
      void pending.finally(() => {
        setTimeout(() => {
          audioProbes.settled += 1;
        }, 0);
      }).catch(() => {});
    }
    return pending;
  }) as typeof nativeBridge.request);
  // Submissions go through the app-wide singleton client, so spy on that.
  const requestSpy = vi.spyOn(appBridge, "request");
  const tree = (next: GenerationConstraints | undefined, role: TransformerRole | null) => (
    <Providers nativeBridge={nativeBridge}>
      <Harness
        constraints={next}
        nativeBridge={nativeBridge}
        initialPrompt={initialPrompt}
        transformerRole={role}
        engineFamily={options.engineFamily}
      />
    </Providers>
  );
  const view = render(tree(constraints, options.transformerRole ?? null));
  const postsTo = (path: string) =>
    requestSpy.mock.calls
      .filter((c) => c[0] === "backend.request" && (c[1] as { path?: string }).path === path)
      .map((c) => (c[1] as { body: Record<string, unknown> }).body);
  /** Re-renders with another base model's constraints / role (a switch). */
  const switchTo = (next: GenerationConstraints | undefined, role: TransformerRole | null = null) =>
    view.rerender(tree(next, role));
  return { postsTo, switchTo, nativeBridge };
}

const slot = (id: string) => screen.getByTestId(id);

/** Waits for Create to mount its form (config loaded) and the card to exist. */
async function waitForCard(id: string) {
  await screen.findByTestId(id, {}, { timeout: 5_000 });
}

/** The card's ✒ button turns enabled once the card holds a file. */
async function waitForReady(id: string) {
  await waitFor(
    () => {
      const card = slot(id);
      expect(within(card).getByRole("button", { name: /add this tag/i })).toBeEnabled();
      expect(card.querySelector(".keyframe-spinner")).toBeNull();
    },
    { timeout: 5_000 },
  );
}

/** True once the form's audio (if any) has had its length probe made and
 * settled — the A2V mode badge shows exactly while an audio is attached and
 * ready, which is when the form probes it. */
function audioProbeDone(): boolean {
  const a2v = Array.from(document.querySelectorAll(".mode-badge")).some((b) => b.textContent === "A2V");
  if (a2v && currentAudioProbes.called === 0) return false;
  return currentAudioProbes.settled === currentAudioProbes.called;
}

async function clickGenerateOnH3Grid() {
  // Without an AviUtl2 selection the form starts off H3's 17n+5 grid; type a
  // valid length, re-applied until Generate opens AND the wav probe (which may
  // re-seed Frames) has settled — an enabled Generate alone no longer implies
  // the probe is done (§1-113 G-7).
  await waitFor(
    () => {
      const duration = document.querySelector<HTMLInputElement>("input[type=number][step='17']")!;
      fireEvent.change(duration, { target: { value: "277" } });
      fireEvent.blur(duration);
      expect(audioProbeDone()).toBe(true);
      expect(duration.value).toBe("277");
      expect(screen.getByRole("button", { name: /^generate$/i })).toBeEnabled();
    },
    { timeout: 5_000 },
  );
  fireEvent.click(screen.getByRole("button", { name: /^generate$/i }));
}

beforeEach(() => {
  notes.length = 0;
});

afterEach(() => {
  resetCreateLiveCommands();
  vi.restoreAllMocks();
});

// ── §1-107: the `references` body, the upload gate and the notices ─────────────

const NOTICE = {
  fl2va: "An FL2VA model is loaded. The references will be ignored. Load a Ref2VA model or a Hybrid model.",
  ref2va: "A Ref2VA model is loaded. When no references are used, an FL2VA model or a Hybrid model is more accurate.",
  none: "There are no reference files.",
};
const CARD_UPLOADING = "Wait for the reference file upload to finish.";
const A2V_AUDIO_MISSING = "Add the audio to use for Audio to video.";

const generateButton = () => document.querySelector<HTMLButtonElement>(".generate-button")!;

/** Puts the form on H3's 17n+5 grid (as `clickGenerateOnH3Grid` does) and
 * waits for Generate to open, without clicking it. */
async function putOnH3Grid() {
  await waitFor(
    () => {
      const duration = document.querySelector<HTMLInputElement>("input[type=number][step='17']")!;
      fireEvent.change(duration, { target: { value: "277" } });
      fireEvent.blur(duration);
      expect(audioProbeDone()).toBe(true);
      expect(duration.value).toBe("277");
      expect(generateButton()).toBeEnabled();
    },
    { timeout: 5_000 },
  );
}

function openReference() {
  const summary = screen.getByText("Reference", { selector: "summary" });
  const details = summary.closest("details") as HTMLDetailsElement;
  if (!details.open) fireEvent.click(summary);
}

function setEnabled(on: boolean) {
  const box = screen.getByRole("checkbox", { name: "Enable" }) as HTMLInputElement;
  if (box.checked !== on) fireEvent.click(box);
}

function pickPicture(slotNumber: number) {
  fireEvent.click(within(slot(`ref-slot-picture-${slotNumber}`)).getByRole("button", { name: /choose file/i }));
}

async function clickGenerateOnLtxGrid() {
  await waitFor(
    () => {
      const duration = document.querySelector<HTMLInputElement>("input[type=number][step='8']")!;
      fireEvent.change(duration, { target: { value: "121" } });
      fireEvent.blur(duration);
      expect(audioProbeDone()).toBe(true);
      expect(duration.value).toBe("121");
      expect(screen.getByRole("button", { name: /^generate$/i })).toBeEnabled();
    },
    { timeout: 5_000 },
  );
  fireEvent.click(screen.getByRole("button", { name: /^generate$/i }));
}

const noticeShown = (text: string) => screen.queryByText(text, { selector: "p.warning-banner" }) !== null;

describe("SingleScreen — §1-107 Reference body and notices", () => {
  it(
    "Enable on with one picture: /generate carries references [{kind, id, slot}]",
    async () => {
      const { postsTo } = renderCreate(H3_CONSTRAINTS, "a cat <Picture 2>", { transformerRole: "ref2va" });
      await waitForCard("ref-slot-picture-2");
      openReference();
      pickPicture(2);
      await waitForReady("ref-slot-picture-2");
      setEnabled(true);

      await clickGenerateOnH3Grid();
      await waitFor(() => expect(postsTo("/api/v1/generate")).toHaveLength(1));
      const body = postsTo("/api/v1/generate")[0]!;
      expect(body.references).toEqual([{ kind: "picture", id: expect.stringMatching(/^mock-image-/), slot: 2 }]);
      expect(body).not.toHaveProperty("source_audio");
    },
    20_000,
  );

  it(
    "Ref2VA loaded: ② while Enable is off; Enable on with no card shows ③ only",
    async () => {
      renderCreate(H3_CONSTRAINTS, "a cat", { transformerRole: "ref2va" });
      await waitForCard("ref-slot-picture-1");
      openReference();
      expect(noticeShown(NOTICE.ref2va)).toBe(true);
      expect(noticeShown(NOTICE.none)).toBe(false);
      setEnabled(true);
      expect(noticeShown(NOTICE.ref2va)).toBe(false);
      expect(noticeShown(NOTICE.none)).toBe(true);
      expect(noticeShown(NOTICE.fl2va)).toBe(false);
    },
    15_000,
  );

  it(
    "H3 with Enable on, then a switch to LTX: the kept cards are not sent",
    async () => {
      const { postsTo, switchTo } = renderCreate(H3_CONSTRAINTS, "a cat");
      await waitForCard("ref-slot-picture-1");
      openReference();
      pickPicture(1);
      await waitForReady("ref-slot-picture-1");
      setEnabled(true);

      switchTo(undefined);
      await waitFor(() => expect(screen.queryByTestId("ref-slot-picture-1")).not.toBeInTheDocument());
      await clickGenerateOnLtxGrid();
      await waitFor(() => expect(postsTo("/api/v1/generate")).toHaveLength(1));
      expect(postsTo("/api/v1/generate")[0]).not.toHaveProperty("references");
    },
    20_000,
  );

  it(
    "Audio to video ticked on an empty card: Generate is disabled with its reason; Enable off lifts it (§1-117)",
    async () => {
      renderCreate(H3_CONSTRAINTS, "a cat");
      await waitForCard("ref-slot-audio-1");
      openReference();
      setEnabled(true);
      await putOnH3Grid();
      expect(screen.queryByText(A2V_AUDIO_MISSING)).not.toBeInTheDocument();
      fireEvent.click(within(slot("ref-slot-audio-1")).getByRole("checkbox", { name: "Audio to video" }));
      expect(await screen.findByText(A2V_AUDIO_MISSING)).toBeInTheDocument();
      expect(generateButton()).toBeDisabled();
      // Every other card is grey, the empty ticked one is not.
      expect(slot("ref-slot-picture-1")).toHaveClass("ref-slot-ignored");
      expect(slot("ref-slot-audio-1")).not.toHaveClass("ref-slot-ignored");

      setEnabled(false);
      await waitFor(() => expect(screen.queryByText(A2V_AUDIO_MISSING)).not.toBeInTheDocument());
      expect(generateButton()).toBeEnabled();
      expect(within(slot("ref-slot-audio-1")).getByRole("checkbox", { name: "Audio to video" })).toBeDisabled();
    },
    15_000,
  );

  it(
    "Audio to video ticked, then the audio attached: waits while uploading, sends source_audio once ready, 🔁 brings the reason back (§1-117)",
    async () => {
      const { nativeBridge, postsTo } = renderCreate(H3_CONSTRAINTS, "a cat", { holdUploads: true });
      await waitForCard("ref-slot-audio-1");
      openReference();
      setEnabled(true);
      fireEvent.click(within(slot("ref-slot-audio-1")).getByRole("checkbox", { name: "Audio to video" }));
      act(() => {
        dispatchCreateCommand({ type: "addReferenceAudio", filePath: "C:\\a\\bg.wav", fileName: "bg.wav" });
      });
      await waitFor(() => expect(slot("ref-slot-audio-1").querySelector(".keyframe-spinner")).not.toBeNull());
      expect(await screen.findByText(CARD_UPLOADING)).toBeInTheDocument();
      expect(screen.queryByText(A2V_AUDIO_MISSING)).not.toBeInTheDocument();
      expect(generateButton()).toBeDisabled();

      act(() => nativeBridge.releaseUploads());
      await waitForReady("ref-slot-audio-1");
      await waitFor(() => expect(screen.queryByText(CARD_UPLOADING)).not.toBeInTheDocument());
      expect(screen.queryByText(A2V_AUDIO_MISSING)).not.toBeInTheDocument();

      await clickGenerateOnH3Grid();
      await waitFor(() => expect(postsTo("/api/v1/generate")).toHaveLength(1));
      const body = postsTo("/api/v1/generate")[0]!;
      expect((body.source_audio as { audio_id: unknown }).audio_id).toMatch(/^mock-audio-/);
      expect(body).not.toHaveProperty("references");

      // The form is locked while the submit is in flight; 🔁 opens once it lands.
      const clearButton = within(slot("ref-slot-audio-1")).getByRole("button", { name: /clear this card/i });
      await waitFor(() => expect(clearButton).toBeEnabled());
      fireEvent.click(clearButton);
      expect(await screen.findByText(A2V_AUDIO_MISSING)).toBeInTheDocument();
      expect(within(slot("ref-slot-audio-1")).getByRole("checkbox", { name: "Audio to video" })).toBeChecked();
    },
    15_000,
  );
});
