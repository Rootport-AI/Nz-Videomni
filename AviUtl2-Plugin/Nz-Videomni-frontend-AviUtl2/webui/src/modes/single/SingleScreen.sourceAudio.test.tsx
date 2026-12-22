import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { ReactNode } from "react";
import { bridge as appBridge } from "../../bridge";
import { createMockBridge, createMockFs } from "../../bridge/mockBridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { JobsProvider } from "../../jobs/JobsContext";
import { ToastProvider } from "../../shell/ToastContext";
import { PrefillPolicyProvider } from "../../shell/PrefillPolicyContext";
import { ShowNoteProvider } from "../../shell/NoteArea";
import { resolveGenerationConstraints } from "../../shell/generationConstraints";
import { SingleScreen } from "./SingleScreen";

// Single-clip A2V routing: an engine that publishes `constraints.source_audio`
// (MiniMax H3) submits the card through `/generate` with
// `source_audio: {audio_id, strength}`; one that does not (LTX) keeps the
// chain submission. The audio is attached through the A2V card's 📁 button.

const H3_CONSTRAINTS = resolveGenerationConstraints({
  num_frames: { step: 17, offset: 5, min: 22, max: 481 },
  dimension_multiple: 32,
  frame_rate: { min: 24, max: 24 },
  sampling: null,
  source_audio: { strength: { min: 0, max: 1, step: 0.05, default: 0.5 } },
});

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

async function renderWithAudio(constraints: typeof H3_CONSTRAINTS | undefined, pickFileName = "bg.wav") {
  // A 20 s wav, so the audio covers the form's default duration. Any other
  // name (e.g. an mp4) has no measurable length (`fs.probeAudioDuration`
  // answers `isWav: false`).
  const fs = createMockFs({
    folders: {
      "C:\\Users\\mock\\Pictures": [
        { name: "bg.wav", sizeBytes: 4_096, mtimeMs: 0, durationSec: 20 },
        { name: "clip.mp4", sizeBytes: 4_096, mtimeMs: 0 },
      ],
    },
  });
  const nativeBridge = createMockBridge({ delayMs: 0, fs, pickFileName });
  // Submissions go through the app-wide singleton client, so spy on that.
  const requestSpy = vi.spyOn(appBridge, "request");
  render(
    <Providers nativeBridge={nativeBridge}>
      <SingleScreen
        prompt="a cat riding a skateboard"
        baseUrl={null}
        constraints={constraints}
        nativeBridge={nativeBridge}
        highlightedJobId={null}
        onJobSubmitted={() => {}}
        controlLora={null}
        setControlLora={() => {}}
        controlLoraNames={new Set()}
      />
    </Providers>,
  );
  const postsTo = (path: string) =>
    requestSpy.mock.calls
      .filter((c) => c[0] === "backend.request" && (c[1] as { path?: string }).path === path)
      .map((c) => (c[1] as { body: Record<string, unknown> }).body);
  // The audio-length probe goes through the screen's own native bridge.
  const nativeSpy = vi.spyOn(nativeBridge, "request");
  fireEvent.click(await screen.findByRole("button", { name: /choose audio file/i }));
  await waitFor(() => expect(screen.getByRole("button", { name: /remove audio/i })).toBeEnabled(), { timeout: 5_000 });
  return { postsTo, nativeSpy };
}

async function clickGenerate() {
  // Re-query on every poll: the button is re-rendered while the form settles.
  await waitFor(() => expect(screen.getByRole("button", { name: /^generate$/i })).toBeEnabled(), { timeout: 5_000 });
  fireEvent.click(screen.getByRole("button", { name: /^generate$/i }));
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("SingleScreen — single-clip A2V routing", () => {
  // §1-113 G-7 (2026-11-01): an mp4 (length unknown here — only a wav's header
  // is measured) must not lock Generate; the server's preflight (422
  // `SOURCE_AUDIO_TOO_SHORT`) decides. Before the fix the unknown length was
  // treated as "too short" and Generate stayed disabled forever.
  it(
    "an mp4 on the A2V card (length unknown) leaves Generate enabled and the request is sent",
    async () => {
      const { postsTo, nativeSpy } = await renderWithAudio(undefined, "clip.mp4");
      // Wait for the length probe to have been made, then for it to settle.
      await waitFor(() => expect(nativeSpy.mock.calls.some((c) => c[0] === "fs.probeAudioDuration")).toBe(true));
      const probeIndex = nativeSpy.mock.calls.findIndex((c) => c[0] === "fs.probeAudioDuration");
      await nativeSpy.mock.results[probeIndex]!.value;
      await clickGenerate();

      await waitFor(() => expect(postsTo("/api/v1/generate/chain")).toHaveLength(1));
    },
    15_000,
  );
});
