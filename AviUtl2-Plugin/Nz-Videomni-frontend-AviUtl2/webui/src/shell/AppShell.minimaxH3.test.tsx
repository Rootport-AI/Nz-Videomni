import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { bridge as appBridge, TIMELINE_MENU_INVOKED_EVENT } from "../bridge";
import type { ResultOf } from "../bridge";
import { resetCreateLiveCommands } from "../timeline/createLiveCommands";
import { resetExtractObjectAudioChain } from "../timeline/extractObjectAudio";
import { resetInpaintSlots } from "../timeline/inpaintSlots";
import { ICLORA_MIN_DURATION_SEC } from "../timeline/menuSelection";
import { resetProvisionalReservation } from "../timeline/provisionalReservation";
import { createMockBridge } from "../bridge/mockBridge";
import type { NativeBridge } from "../bridge";
import { createApiClient } from "../api/client";
import type { ModelsResponse, StatusResponse } from "../api/types";
import { en } from "../i18n/strings";
import { ACCELERATION_STORAGE_KEY, readStoredAcceleration } from "./accelerationSettings";
import { AppShell } from "./AppShell";
import { DEFAULT_NEGATIVE_PROMPT, VSF_SCALE_DEFAULT } from "./nagSettings";

// MiniMax H3 第 2 弾 (2026-10-17) — 2c-G1, end to end through the fixture
// server: picking "MiniMax H3" in the header, with NO engine id read anywhere
// on screen (only `GET /models`' `constraints` and `unsupported_features`).

const SINGLE_PANEL = '[role="tabpanel"]:not([hidden])';

function singlePanel(): HTMLElement {
  const el = document.querySelector(SINGLE_PANEL);
  if (!el) throw new Error("no visible tab panel");
  return el as HTMLElement;
}

/** Create's comfort-marker tick value, or `null` when none is drawn. */
function createMarker(): string | null {
  return document.querySelector(`${SINGLE_PANEL} datalist#spill-tick option`)?.getAttribute("value") ?? null;
}

/** Create's DURATION number input — the only number input whose `step` is the
 * frame grid's (8 on LTX, 17 on MiniMax H3) inside the Duration label. */
function durationNumber(): HTMLInputElement {
  const label = within(singlePanel()).getByText("Duration").closest("label");
  if (!label) throw new Error("no Duration field");
  return label.querySelector('input[type="number"]') as HTMLInputElement;
}

/** Adds `count` keyframe cards through Create's "Add keyframe" button and
 * fills each one with its own 📸 capture, so every card ends up "ready". The
 * capture and the upload are two fixture round trips (200 ms each on the
 * app-wide fixture), hence the longer wait. */
async function addCapturedKeyframes(user: ReturnType<typeof userEvent.setup>, panel: HTMLElement, count: number) {
  for (let n = 1; n <= count; n++) {
    await user.click(within(panel).getByRole("button", { name: /add keyframe/i }));
    await waitFor(() => expect(panel.querySelectorAll(".keyframe-list .kfc-card")).toHaveLength(n));
    const empty = Array.from(panel.querySelectorAll<HTMLElement>(".keyframe-list .kfc-card")).find((card) =>
      within(card).queryByText(/no image yet/i),
    );
    if (!empty) throw new Error("no empty card to capture into");
    await user.click(within(empty).getByRole("button", { name: /capture/i }));
    // Ready = neither the empty hint nor the upload spinner (the card goes
    // "uploading" the moment the capture starts, so the hint alone clears early).
    await waitFor(
      () => {
        expect(within(panel).queryByText(/no image yet/i)).not.toBeInTheDocument();
        expect(panel.querySelector(".keyframe-list .kfc-spinner")).toBeNull();
      },
      { timeout: 5_000 },
    );
  }
}

/** `bridge` defaults to a fresh fixture server. The submit test passes the
 * app-wide singleton instead: Create's submit goes through the singleton
 * `apiClient`, so the header switch has to reach the SAME fixture server for
 * the generate request to be judged against MiniMax H3's rules. The job ledger
 * is bound to the same `bridge`: left to its default it polls the singleton,
 * where the submit test's job is still running and disables the base-model
 * dropdown for whichever test comes next. */
async function renderApp(bridge: NativeBridge = createMockBridge({ delayMs: 0 })): Promise<NativeBridge> {
  render(<AppShell nativeBridge={bridge} apiClient={createApiClient(bridge)} />);
  await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });
  const select = (await screen.findByRole("combobox", { name: /base model/i })) as HTMLSelectElement;
  await waitFor(() => expect(select.value).toBe("LTX23"));
  return bridge;
}

/** Picks a base model and waits for the load to land. The dropdown shows the
 * pick at once, so its value alone says nothing; it stays disabled until the
 * new `GET /models` has been applied. */
async function switchTo(id: string) {
  const user = userEvent.setup();
  const select = screen.getByRole("combobox", { name: /base model/i }) as HTMLSelectElement;
  await user.selectOptions(select, id);
  await waitFor(
    () => {
      expect(select.value).toBe(id);
      expect(select).toBeEnabled();
    },
    { timeout: 5_000 },
  );
}

describe("AppShell — MiniMax H3 (第 2 弾, 2c-G1)", () => {
  beforeEach(() => {
    window.localStorage.clear();
    resetExtractObjectAudioChain();
  });
  afterEach(() => {
    window.localStorage.clear();
    vi.restoreAllMocks();
  });

  // §1-123: with the Edit tab live, the Retake right-click passes the sub-tab
  // gate (`EDIT_INTENT_SUB_TABS`) and opens its H3-shaped panel.
  describe("§1-123 Edit right-clicks on MiniMax H3", () => {
    beforeEach(() => {
      resetProvisionalReservation();
      // 台帳 §1-124 弾 2: the Inpainting right-click fills the module-level
      // store, which outlives a render.
      resetInpaintSlots();
    });
    afterEach(() => {
      resetInpaintSlots();
    });

    function videoSelection(): ResultOf<"timeline.getSelection"> {
      return {
        hasRange: true,
        rangeStart: 48,
        rangeEnd: 96,
        selected: [
          {
            layer: 3,
            frameStart: 10,
            frameEnd: 130,
            effectName: "動画ファイル",
            filePath: "C:\\v\\a.mp4",
            objectName: "a",
            textContent: null,
            mediaWidth: 1920,
            mediaHeight: 1080,
            mediaDurationSec: 5,
          },
        ],
        cursorFrame: 0,
        cursorLayer: 0,
        rate: 30,
        scale: 1,
        sampleRate: 44100,
      };
    }

    it(
      "H3: the Retake right-click opens Edit on Retake with the Strength slider and no Stage-2 window",
      async () => {
        const bridge = createMockBridge({ delayMs: 0 });
        await renderApp(bridge);
        await switchTo("MiniMaxH3");
        await waitFor(() => expect(within(singlePanel()).getByText("Steps")).toBeInTheDocument());
        act(() => {
          bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "retakeRange", selection: videoSelection() });
        });
        await waitFor(() => expect(screen.getByRole("tab", { name: "Edit" })).toHaveAttribute("aria-selected", "true"), {
          timeout: 5_000,
        });
        // §1-125: scoped to the Retake panel — the always-mounted Outpainting
        // panel carries its own "Audio Strength" slider on H3.
        const edit = singlePanel().querySelector(".retake-panel") as HTMLElement;
        await waitFor(() => expect(within(edit).getByText("Audio Strength")).toBeInTheDocument());
        expect(within(edit).queryByText("Picture and sound")).not.toBeInTheDocument();
        expect(within(edit).queryByText("Stage-2 (upscale pass) clip length")).not.toBeInTheDocument();
        expect(within(edit).getByText("The join keeps 22 frames at the front and 22 at the back.")).toBeInTheDocument();
      },
      20_000,
    );
  });

  it(
    "MiniMax H3: the submitted body carries the three sampling values, fps 24, a 17n+5 length, the negative prompt in VSF, no keyframe strength and the LoRA's audio strength",
    async () => {
      const bridge = await renderApp(appBridge);
      const requestSpy = vi.spyOn(bridge, "request");
      const user = userEvent.setup();

      // Turn NAG ON while LTX is loaded — the H3 request carries it in the VSF
      // method (the shell moves the method on the switch).
      await user.click(screen.getByText("Negative Prompt"));
      await user.click(screen.getByRole("checkbox", { name: /non-cfg negative/i }));

      await switchTo("MiniMaxH3");
      await waitFor(() => expect(within(singlePanel()).getByText("Steps")).toBeInTheDocument());
      // 台帳 §1-97: two keyframes, whose `strength` key must not be sent.
      await addCapturedKeyframes(user, singlePanel(), 2);

      // A 3-argument tag: its chip shows the audio side, and both numbers are
      // sent.
      fireEvent.change(screen.getByPlaceholderText(/describe the video/i), {
        target: { value: "a cat riding a skateboard <lora:Pixar_Toon:0.8:0.3>" },
      });
      const chip = await waitFor(() => {
        const el = document.querySelector('.lora-chip[data-lora-name="Pixar_Toon"]');
        expect(el).not.toBeNull();
        return el as HTMLElement;
      });
      expect(chip.querySelector(".lora-chip-audio-toggle")).not.toBeNull();
      expect(chip.querySelector(".lora-chip-video-icon")).not.toBeNull();
      expect(chip.querySelector(".lora-chip-audio")).toHaveTextContent("0.30");
      const generate = screen.getByRole("button", { name: /^generate$/i });
      await waitFor(() => expect(generate).not.toBeDisabled());
      await user.click(generate);

      const isGenerate = (c: unknown[]) =>
        c[0] === "backend.request" && (c[1] as { path?: string }).path === "/api/v1/generate";
      await waitFor(() => expect(requestSpy.mock.calls.some(isGenerate)).toBe(true));
      const sent = requestSpy.mock.calls.findIndex(isGenerate);
      const body = (requestSpy.mock.calls[sent]?.[1] as { body?: Record<string, unknown> } | undefined)?.body ?? {};
      expect(body.num_inference_steps).toBe(20);
      expect(body.shift_video).toBe(12);
      expect(body.shift_audio).toBe(3);
      expect(body.frame_rate).toBe(24);
      expect(((body.num_frames as number) - 5) % 17).toBe(0);
      expect((body.width as number) % 32).toBe(0);
      expect(body.nag_enabled).toBe(true);
      expect(body.neg_method).toBe("vsf");
      expect(body.negative_prompt).toBe(DEFAULT_NEGATIVE_PROMPT);
      expect(body.vsf_scale).toBe(VSF_SCALE_DEFAULT);
      const images = body.conditioning_images as Record<string, unknown>[];
      expect(images).toHaveLength(2);
      expect(images[0]?.frame_idx).toBe(0);
      for (const image of images) expect(image).not.toHaveProperty("strength");
      expect(body.loras).toEqual([{ name: "Pixar_Toon", strength: 0.8, audio_strength: 0.3 }]);
      // The fixture validated it against H3's own rules and accepted it.
      expect(await requestSpy.mock.results[sent]!.value).toMatchObject({ status: 202 });
    },
    20_000,
  );

  // ── §1-107: right-click #2 / #7 / #10 on MiniMax H3 ─────────────
  describe("§1-107 right-click into the Reference accordion", () => {
    beforeEach(() => {
      resetProvisionalReservation();
      resetCreateLiveCommands();
      resetExtractObjectAudioChain();
    });

    /** A video object whose ribbon is frames 30..119 @30fps of a 10.7 s file,
     * played from 1.0 s to 4.0 s — `decideSourceTrim` cuts a 3.000 s window. */
    function trimmedVideoSelection(filePath: string): ResultOf<"timeline.getSelection"> {
      return {
        hasRange: true,
        rangeStart: 30,
        rangeEnd: 119,
        selected: [
          {
            layer: 1,
            frameStart: 30,
            frameEnd: 119,
            effectName: "動画ファイル",
            filePath,
            objectName: "a",
            textContent: null,
            mediaWidth: 1280,
            mediaHeight: 720,
            mediaDurationSec: 10.7,
            hasPlaybackRange: true,
            playbackStartSec: 1.0,
            playbackEndSec: 4.0,
          },
        ],
        cursorFrame: 0,
        cursorLayer: 1,
        rate: 30,
        scale: 1,
        sampleRate: 44100,
      };
    }

    function audioSelection(filePath: string): ResultOf<"timeline.getSelection"> {
      const sel = trimmedVideoSelection(filePath);
      return {
        ...sel,
        selected: [{ ...sel.selected[0]!, effectName: "音声ファイル", mediaWidth: 0, mediaHeight: 0 }],
      };
    }

    const card = (id: string) => within(singlePanel()).getByTestId(id);

    async function waitForCardReady(id: string) {
      await waitFor(
        () => {
          expect(within(card(id)).getByRole("button", { name: /add this tag/i, hidden: true })).toBeEnabled();
          expect(card(id).querySelector(".keyframe-spinner")).toBeNull();
        },
        { timeout: 5_000 },
      );
    }

    it(
      "H3: #2 and #7 fill the first free card without remounting Create (prompt and other cards survive); #2 carries the trimmed length",
      async () => {
        const bridge = createMockBridge({ delayMs: 0 });
        const requestSpy = vi.spyOn(bridge, "request");
        await renderApp(bridge);
        await switchTo("MiniMaxH3");
        await waitFor(() => expect(card("ref-slot-video-1")).toBeInTheDocument());
        fireEvent.change(screen.getByPlaceholderText(/describe the video/i), {
          target: { value: "a cat on a skateboard" },
        });

        // #2 → Videos card 1, trimmed to the ribbon; the card shows the trimmed 3.0 s.
        act(() => {
          bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
            action: "referenceVideo",
            selection: trimmedVideoSelection("C:\\v\\one.mp4"),
          });
        });
        await waitForCardReady("ref-slot-video-1");
        expect(within(card("ref-slot-video-1")).getByText("one.mp4")).toBeInTheDocument();
        expect(within(card("ref-slot-video-1")).getByText("3.0s")).toBeInTheDocument();
        expect(requestSpy).toHaveBeenCalledWith("backend.uploadFile", {
          kind: "video",
          filePath: "C:\\v\\one.mp4",
          query: { trim_start_sec: "1.000", trim_duration_sec: "3.000" },
        });

        // A second #2 lands in card 2; card 1 is untouched.
        act(() => {
          bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
            action: "referenceVideo",
            selection: trimmedVideoSelection("C:\\v\\two.mp4"),
          });
        });
        await waitForCardReady("ref-slot-video-2");
        expect(within(card("ref-slot-video-2")).getByText("two.mp4")).toBeInTheDocument();
        expect(within(card("ref-slot-video-1")).getByText("one.mp4")).toBeInTheDocument();

        // #7 → the object's ribbon range is extracted (solo) and the wav lands in
        // Audios card 1 (台帳 §1-113).
        act(() => {
          bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
            action: "audioToVideo",
            selection: audioSelection("C:\\a\\voice.wav"),
          });
        });
        await waitForCardReady("ref-slot-audio-1");
        expect(requestSpy).toHaveBeenCalledWith("timeline.extractAudio", {
          layer: 1,
          frameStart: 30,
          frameCount: 90,
          audioMode: "solo",
          soloKeepLayers: [1],
        });
        expect(within(card("ref-slot-audio-1")).getByText(/^extract_1_30_\d+\.wav$/)).toBeInTheDocument();
        expect(screen.getByText(/loaded the object's sound/i)).toBeInTheDocument();
        expect(within(card("ref-slot-video-1")).getByText("one.mp4")).toBeInTheDocument();
        expect((screen.getByPlaceholderText(/describe the video/i) as HTMLTextAreaElement).value).toBe(
          "a cat on a skateboard",
        );
        // Enable is left off (owner ruling 14); still on Single.
        expect(within(singlePanel()).getByRole("checkbox", { name: "Enable", hidden: true })).not.toBeChecked();
        expect(screen.getByRole("tab", { name: "Single" })).toHaveAttribute("aria-selected", "true");
      },
      25_000,
    );

    it(
      "a video under the IC-LoRA floor is refused on LTX; on H3 it fills a card, with the short-clip warning",
      async () => {
        const bridge = createMockBridge({ delayMs: 0 });
        const requestSpy = vi.spyOn(bridge, "request");
        await renderApp(bridge);
        // 15 frames @30fps: a 0.5 s window.
        const sel = trimmedVideoSelection("C:\\v\\short.mp4");
        const selection = { ...sel, selected: [{ ...sel.selected[0]!, frameEnd: 44 }] };

        act(() => {
          bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "referenceVideo", selection });
        });
        expect(await screen.findByText(en.notes.videoTooShort(ICLORA_MIN_DURATION_SEC))).toBeInTheDocument();
        expect(requestSpy).not.toHaveBeenCalledWith("backend.uploadFile", expect.anything());

        await switchTo("MiniMaxH3");
        await waitFor(() => expect(card("ref-slot-video-1")).toBeInTheDocument());
        act(() => {
          bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "referenceVideo", selection });
        });
        await waitForCardReady("ref-slot-video-1");
        expect(card("ref-slot-video-1")).toHaveTextContent("short.mp4");
        expect(within(card("ref-slot-video-1")).getByText("0.5s")).toBeInTheDocument();
        expect(within(card("ref-slot-video-1")).getByText(en.single.reference.tooShortWarning(2))).toBeInTheDocument();
      },
      20_000,
    );

    function imageSelection(filePath: string): ResultOf<"timeline.getSelection"> {
      const sel = trimmedVideoSelection(filePath);
      return { ...sel, selected: [{ ...sel.selected[0]!, effectName: "画像ファイル" }] };
    }

    it(
      "H3: an image goes into Create's first Pictures card, Enable left as it is and nothing placed",
      async () => {
        const bridge = createMockBridge({ delayMs: 0 });
        const requestSpy = vi.spyOn(bridge, "request");
        await renderApp(bridge);
        await switchTo("MiniMaxH3");
        await waitFor(() => expect(card("ref-slot-picture-1")).toBeInTheDocument());
        act(() => {
          bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
            action: "referenceImage",
            selection: imageSelection("C:\\i\\still.png"),
          });
        });
        await waitForCardReady("ref-slot-picture-1");
        expect(card("ref-slot-picture-1")).toHaveTextContent("still.png");
        expect(screen.getByText(en.notes.loadedFromRightClick("still.png"))).toBeInTheDocument();
        expect(singlePanel().querySelector<HTMLDetailsElement>(".ref-accordion")!.open).toBe(true);
        expect(within(singlePanel()).getByRole("checkbox", { name: "Enable" })).not.toBeChecked();
        expect(screen.getByRole("tab", { name: "Single" })).toHaveAttribute("aria-selected", "true");
        expect(requestSpy).not.toHaveBeenCalledWith("timeline.insertProvisional", expect.anything());
      },
      20_000,
    );

    it(
      "H3: a video (cut to its ribbon) and an object's extracted sound reach the Chained clips they were sent to",
      async () => {
        const bridge = createMockBridge({ delayMs: 0 });
        const requestSpy = vi.spyOn(bridge, "request");
        await renderApp(bridge);
        await switchTo("MiniMaxH3");
        await waitFor(() => expect(card("ref-slot-video-1")).toBeInTheDocument());
        const clipSlot = (index: number, id: string) =>
          within(singlePanel().querySelectorAll<HTMLElement>(".clip-card")[index]!).getByTestId(id);

        act(() => {
          bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
            action: "videoRefToClip1",
            selection: trimmedVideoSelection("C:\\v\\one.mp4"),
          });
        });
        await waitFor(() => expect(clipSlot(0, "ref-slot-video-1")).toHaveTextContent("3.0s"), { timeout: 5_000 });
        expect(screen.getByRole("tab", { name: "Chained" })).toHaveAttribute("aria-selected", "true");
        expect(requestSpy).toHaveBeenCalledWith("backend.uploadFile", {
          kind: "video",
          filePath: "C:\\v\\one.mp4",
          query: { trim_start_sec: "1.000", trim_duration_sec: "3.000" },
        });

        act(() => {
          bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
            action: "audioRefToClip2",
            selection: trimmedVideoSelection("C:\\v\\two.mp4"),
          });
        });
        await waitFor(() => expect(clipSlot(1, "ref-slot-audio-1")).toHaveTextContent(/extract_1_30_\d+\.wav/), {
          timeout: 5_000,
        });
        expect(clipSlot(0, "ref-slot-audio-1")).not.toHaveTextContent(/extract_/);
        expect(requestSpy).not.toHaveBeenCalledWith("timeline.insertProvisional", expect.anything());
      },
      20_000,
    );

    it(
      "LTX: a row that needs references is refused with the base-model note alone — no tab switch, no upload, nothing placed",
      async () => {
        const bridge = createMockBridge({ delayMs: 0 });
        const requestSpy = vi.spyOn(bridge, "request");
        await renderApp(bridge);
        act(() => {
          bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
            action: "videoRefToClip1",
            selection: trimmedVideoSelection("C:\\v\\one.mp4"),
          });
        });
        expect(await screen.findByText(en.notes.modeUnsupportedByBaseModel)).toBeInTheDocument();
        expect(screen.getByRole("tab", { name: "Single" })).toHaveAttribute("aria-selected", "true");
        const methods = requestSpy.mock.calls.map(([method]) => method);
        expect(methods).not.toContain("backend.uploadFile");
        expect(methods).not.toContain("timeline.insertProvisional");
      },
      15_000,
    );

    /** A cursor-only selection (#9 / #10 read no object). */
    function cursorSelection(): ResultOf<"timeline.getSelection"> {
      return {
        hasRange: false,
        rangeStart: 0,
        rangeEnd: 0,
        selected: [],
        cursorFrame: 360,
        cursorLayer: 4,
        rate: 30,
        scale: 1,
        sampleRate: 44100,
      };
    }

    /** Sets Create's width/height through the two sliders. */
    function setPanelSize(width: number, height: number) {
      const panel = singlePanel();
      fireEvent.change(within(panel).getByRole("slider", { name: /width/i }), { target: { value: String(width) } });
      fireEvent.change(within(panel).getByRole("slider", { name: /height/i }), { target: { value: String(height) } });
    }

    it(
      "H3: #10 at 1920x1088 sets DURATION to the rows line with one keyframe (345) (台帳 §1-119)",
      async () => {
        const bridge = createMockBridge({ delayMs: 0 });
        const requestSpy = vi.spyOn(bridge, "request");
        await renderApp(bridge);
        await switchTo("MiniMaxH3");
        await waitFor(() => expect(within(singlePanel()).getByText("Steps")).toBeInTheDocument());
        setPanelSize(1920, 1088);
        await waitFor(() => expect(createMarker()).toBe("362"));

        act(() => {
          bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "imageFromCurrentFrame", selection: cursorSelection() });
        });
        await waitFor(
          () =>
            expect(requestSpy).toHaveBeenCalledWith(
              "timeline.insertProvisional",
              expect.objectContaining({ numFrames: 345 }),
            ),
          { timeout: 5_000 },
        );
        await waitFor(() => expect(durationNumber().value).toBe("345"));
        // The captured card makes the form's own marker agree.
        await waitFor(() => expect(createMarker()).toBe("345"), { timeout: 5_000 });
      },
      20_000,
    );
  });
});

// ── §1-106: MiniMax H3's Chained tab, from the fixture's GET /models alone ──
// No engine id is read anywhere: the screen follows `constraints` (17n+5 clips,
// 24fps, the sampling sliders, `chain.overlap_frames`) and the booleans
// `unsupported_features` turns into (end_source / a2v / reference_video /
// keyframe_strength — 台帳 §1-121: `v2v` and `chain_start_image` left, and
// end_source / reference_video hide their accordions rather than grey them).
describe("AppShell — MiniMax H3 Chained (§1-106)", () => {
  beforeEach(() => {
    window.localStorage.clear();
    resetProvisionalReservation();
    resetCreateLiveCommands();
  });
  afterEach(() => {
    window.localStorage.clear();
    vi.restoreAllMocks();
  });

  async function openChained() {
    await userEvent.setup().click(screen.getByRole("tab", { name: "Chained" }));
    await waitFor(() => expect(within(singlePanel()).getByText("Clips")).toBeInTheDocument());
    return singlePanel();
  }

  /** Every clip card's DURATION number input, in order. */
  function clipDurations(panel: HTMLElement): HTMLInputElement[] {
    return Array.from(panel.querySelectorAll<HTMLInputElement>(".clip-card input[type='number']"));
  }

  it(
    "MiniMax H3: the Chained tab opens in the fixed-overlap mode and closes the material it cannot take",
    async () => {
      await renderApp();
      await switchTo("MiniMaxH3");
      await waitFor(() => expect(screen.getByRole("tab", { name: "Chained" })).not.toBeDisabled());
      const panel = await openChained();

      // Fixed-overlap mode: no seam blend, no chunked upsample, no stage-2 window,
      // no "Total input / Est.", and the sampling sliders in place of the CFG row.
      await waitFor(() => expect(within(panel).getByText("Steps")).toBeInTheDocument());
      expect(within(panel).queryByText("Seam blend width")).not.toBeInTheDocument();
      expect(within(panel).queryByText("Seam blend strength")).not.toBeInTheDocument();
      expect(within(panel).queryByText("Chunked upsample")).not.toBeInTheDocument();
      expect(within(panel).queryByText("CFG scale")).not.toBeInTheDocument();
      expect(within(panel).queryByText(/Total input:/)).not.toBeInTheDocument();
      expect(within(panel).queryByText(/Est\./)).not.toBeInTheDocument();

      // 17n+5 clips with a 17 step; fps pinned at 24.
      const durations = clipDurations(panel);
      expect(durations).toHaveLength(2);
      for (const input of durations) {
        expect(input.step).toBe("17");
        expect((Number(input.value) - 5) % 17).toBe(0);
      }
      const fps = within(panel).getByRole("spinbutton", { name: /fps/i }) as HTMLInputElement;
      expect(fps).toBeDisabled();
      expect(fps.value).toBe("24");

      // 台帳 §1-121: the SOURCE card is open, and so is every clip's keyframe
      // box, with no reason line. 裁定 119: the batch is Batch
      // Chained: MiniMax H3 (it takes images too); Batch i2v-long is not drawn.
      const source = panel.querySelector(".source-section") as HTMLElement;
      expect(
        within(source).getByRole("button", { name: en.chained.sourceInput.chooseButton, hidden: true }),
      ).not.toBeDisabled();
      const boxes = within(panel).getAllByRole("checkbox", {
        name: en.chained.clipKeyframes.toggleLabel,
        hidden: true,
      });
      expect(boxes).toHaveLength(2);
      for (const box of boxes) expect(box).toBeEnabled();
      expect(within(panel).queryByText(en.chained.unavailableOnBaseModel.startImage)).not.toBeInTheDocument();
      expect(within(panel).queryByText(en.chained.unavailableOnBaseModel.sourceVideo)).not.toBeInTheDocument();
      expect(within(panel).getByText("Batch Chained: MiniMax H3")).toBeInTheDocument();
      expect(within(panel).queryByText("Batch i2v-long (prototype)")).not.toBeInTheDocument();
      // The carried-over frames and the overlap are two radio groups, each with
      // its own choice.
      expect(source.querySelectorAll("input[type='range']")).toHaveLength(0);
      const checkedIn = (container: HTMLElement, name: string) =>
        within(within(container).getByRole("radiogroup", { name, hidden: true })).getByRole("radio", {
          checked: true,
          hidden: true,
        });
      expect(checkedIn(source, en.chained.sourceVideo.contextFramesLabel)).toHaveAccessibleName("22f(≈0.92s)");
      expect(checkedIn(panel, en.chained.clipOverlapLabel)).toHaveAccessibleName("22f(≈0.92s)");
      // End source and IC-LoRA are HIDDEN — not in the DOM at all, no reason line.
      expect(panel.querySelector(".chain-end-source-pick")).toBeNull();
      expect(panel.querySelector(".chain-reference-pick")).toBeNull();
      expect(within(panel).queryByText(/End source is not available/)).not.toBeInTheDocument();
      expect(within(panel).queryByText(/Reference video \(control IC-LoRA\) is not available/)).not.toBeInTheDocument();
      // §1-120: A2V opens in the distribute mode (`constraints.chain.source_audio`).
      expect(within(panel).queryByText(/Generating from an audio track \(A2V\) is not available/)).not.toBeInTheDocument();
      expect(within(panel).getByRole("button", { name: en.chained.sourceAudio.h3.distributeButton, hidden: true })).toBeInTheDocument();
    },
    20_000,
  );

  it(
    "MiniMax H3: Chained right-click entries into closed panels are refused with one note and nothing else; #1 is not",
    async () => {
      const bridge = createMockBridge({ delayMs: 0 });
      const requestSpy = vi.spyOn(bridge, "request");
      await renderApp(bridge);
      await switchTo("MiniMaxH3");
      await waitFor(() => expect(screen.getByRole("tab", { name: "Chained" })).not.toBeDisabled());
      const selection: ResultOf<"timeline.getSelection"> = {
        hasRange: false,
        rangeStart: 0,
        rangeEnd: 0,
        selected: [
          {
            layer: 1,
            frameStart: 0,
            frameEnd: 59,
            effectName: "動画ファイル",
            filePath: "C:\\v\\one.mp4",
            objectName: "a",
            textContent: null,
            mediaWidth: 1280,
            mediaHeight: 720,
            mediaDurationSec: 2,
            hasPlaybackRange: false,
            playbackStartSec: 0,
            playbackEndSec: 0,
          },
        ],
        cursorFrame: 0,
        cursorLayer: 1,
        rate: 30,
        scale: 1,
        sampleRate: 44100,
      };
      // 台帳 §1-121: the two closed (hidden) Chain panels still refuse their
      // right-click entries — End source and the IC-LoRA reference.
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "endWithThis", selection });
      });
      await screen.findByText(/End source is not available on the selected base model/, {}, { timeout: 5_000 });
      // Nothing else: still on Single, nothing uploaded, no provisional placed.
      expect(screen.getByRole("tab", { name: "Single" })).toHaveAttribute("aria-selected", "true");
      expect(requestSpy.mock.calls.some((c) => c[0] === "backend.uploadFile")).toBe(false);
      expect(requestSpy.mock.calls.some((c) => c[0] === "timeline.insertProvisional")).toBe(false);

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "referenceVideoChain", selection });
      });
      await screen.findByText(/Reference video \(control IC-LoRA\) is not available on the selected base model/, {}, {
        timeout: 5_000,
      });
      expect(screen.getByRole("tab", { name: "Single" })).toHaveAttribute("aria-selected", "true");
      expect(requestSpy.mock.calls.some((c) => c[0] === "backend.uploadFile")).toBe(false);

      // #1 (extend the video) opens now, and its length floor is H3's 22
      // carried-over frames (≈ 0.92 s): this 2-second clip — refused on LTX's
      // 73-frame floor (≈ 3.04 s) — lands on the Chained tab.
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "extendVideo", selection });
      });
      await waitFor(() => expect(screen.getByRole("tab", { name: "Chained" })).toHaveAttribute("aria-selected", "true"), {
        timeout: 5_000,
      });
      expect(screen.queryByText(/A source VIDEO cannot be used on the selected base model/)).not.toBeInTheDocument();
    },
    20_000,
  );
});

// ── §1-120: #18 (the long a2v right-click) on MiniMax H3 ──
describe("AppShell — MiniMax H3 Chained long A2V (§1-120)", () => {
  beforeEach(() => {
    window.localStorage.clear();
    resetProvisionalReservation();
    resetCreateLiveCommands();
    resetExtractObjectAudioChain();
  });
  afterEach(() => {
    window.localStorage.clear();
    vi.restoreAllMocks();
  });

  /** Every clip card's DURATION, in order (the §1-106 describe's one-liner). */
  function clipDurationValues(): number[] {
    return Array.from(singlePanel().querySelectorAll<HTMLInputElement>(".clip-card input[type='number']")).map((input) =>
      Number(input.value),
    );
  }

  function audioObjectSelection(): ResultOf<"timeline.getSelection"> {
    return {
      hasRange: false,
      rangeStart: 0,
      rangeEnd: 0,
      selected: [
        {
          layer: 4,
          frameStart: 0,
          frameEnd: 899,
          effectName: "音声ファイル",
          filePath: "C:\\a\\voice.wav",
          objectName: "a",
          textContent: null,
          mediaWidth: 0,
          mediaHeight: 0,
          mediaDurationSec: 30,
          hasPlaybackRange: false,
          playbackStartSec: 0,
          playbackEndSec: 0,
        },
      ],
      cursorFrame: 0,
      cursorLayer: 1,
      rate: 30,
      scale: 1,
      sampleRate: 44100,
    };
  }

  it(
    "with `constraints.chain.source_audio`: #18 lands on Chained and distributes the audio once",
    async () => {
      const bridge = createMockBridge({ delayMs: 0 });
      await renderApp(bridge);
      await switchTo("MiniMaxH3");
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "audioToLongA2v", selection: audioObjectSelection() });
      });
      await waitFor(() => expect(screen.getByRole("tab", { name: "Chained" })).toHaveAttribute("aria-selected", "true"), {
        timeout: 5_000,
      });
      // 900 frames at 30 fps = 30 s (the extraction's own length).
      await waitFor(
        () => expect(screen.getAllByText(en.chained.sourceAudio.h3.toast.distributed(30))).toHaveLength(1),
        { timeout: 5_000 },
      );
      const box = within(singlePanel()).getByRole("checkbox", { name: "References" });
      expect(box).toBeChecked();
      expect(screen.queryByText(/Generating from an audio track \(A2V\) is not available/)).not.toBeInTheDocument();
      // Plan §10: assigned from the default [345, 345] (never the seed's comfort
      // ceiling): 30 s at 24 fps = 720 frames -> a third clip of 73.
      await waitFor(() => expect(clipDurationValues()).toEqual([345, 345, 73]), { timeout: 5_000 });
    },
    20_000,
  );
});

// ── §1-109: the per-clip References on H3's Chained tab, end to end ──
// `transformerRole` reaches the Chained screen from `GET /models` (the
// fixture's H3 transformer is "default", so the role is patched into the
// response here): Ref2VA with References off shows ②, on with no card ③.
describe("AppShell — MiniMax H3 Chained References (§1-109)", () => {
  beforeEach(() => {
    window.localStorage.clear();
    resetProvisionalReservation();
    resetCreateLiveCommands();
  });
  afterEach(() => {
    window.localStorage.clear();
    vi.restoreAllMocks();
  });

  const REF2VA_NOTICE =
    "A Ref2VA model is loaded. When no references are used, an FL2VA model or a Hybrid model is more accurate.";
  const NONE_NOTICE = "There are no reference files.";

  it(
    "LTX 2.3 has no References checkbox; H3 (Ref2VA) has it off with ②, and on with ③",
    async () => {
      const bridge = createMockBridge({ delayMs: 0 });
      const realRequest = bridge.request.bind(bridge);
      vi.spyOn(bridge, "request").mockImplementation((async (method: string, params: unknown) => {
        const res = await (realRequest as (m: string, p: unknown) => Promise<unknown>)(method, params);
        if (method === "backend.request" && (params as { path?: string }).path === "/api/v1/models") {
          const body = (res as { body: ModelsResponse }).body;
          for (const block of body.base_models ?? []) {
            if (block.active && block.engine_family === "h3") block.transformer_role = "ref2va";
          }
        }
        return res;
      }) as typeof bridge.request);
      await renderApp(bridge);
      await userEvent.setup().click(screen.getByRole("tab", { name: "Chained" }));
      await waitFor(() => expect(within(singlePanel()).getByText("Clips")).toBeInTheDocument(), { timeout: 5_000 });
      expect(within(singlePanel()).queryByRole("checkbox", { name: "References" })).toBeNull();
      expect(within(singlePanel()).queryByText(REF2VA_NOTICE)).toBeNull();

      await switchTo("MiniMaxH3");
      const box = await within(singlePanel()).findByRole("checkbox", { name: "References" }, { timeout: 5_000 });
      expect(box).not.toBeChecked();
      await waitFor(() => expect(within(singlePanel()).getByText(REF2VA_NOTICE)).toBeInTheDocument(), { timeout: 5_000 });
      expect(within(singlePanel()).queryByText(NONE_NOTICE)).toBeNull();

      fireEvent.click(box);
      await waitFor(() => expect(within(singlePanel()).getByText(NONE_NOTICE)).toBeInTheDocument(), { timeout: 5_000 });
      expect(within(singlePanel()).queryByText(REF2VA_NOTICE)).toBeNull();
      expect(singlePanel().querySelectorAll(".clip-card .ref-accordion")).toHaveLength(2);
    },
    20_000,
  );
});

// ── A stored pi-H3 version whose file is not installed ──
describe("AppShell — MiniMax H3: a stored pi-H3 version and `/status`'s `pi_h3`", () => {
  beforeEach(() => {
    window.localStorage.clear();
  });
  afterEach(() => {
    window.localStorage.clear();
    vi.restoreAllMocks();
  });

  /** Opens the app with pi-H3 v1.5 (4 steps) stored and, once both `GET
   * /models` and `GET /status` have landed, the Settings panel; returns its
   * Fast VAE dropdown. The fixture server is on MiniMax H3 from the start: a
   * start on LTX puts pi-H3 back to Off through the feature scope, whatever
   * `/status` says. `/status` is read through the app-wide singleton, so its
   * `pi_h3` block is patched there. */
  async function openWithStoredV15(piH3: StatusResponse["pi_h3"]) {
    window.localStorage.setItem(ACCELERATION_STORAGE_KEY, JSON.stringify({ piH3: "v15_4steps" }));
    const realRequest = appBridge.request.bind(appBridge);
    vi.spyOn(appBridge, "request").mockImplementation((async (method: string, params: unknown) => {
      const res = await (realRequest as (m: string, p: unknown) => Promise<unknown>)(method, params);
      if (method !== "backend.request" || (params as { path?: string }).path !== "/api/v1/status") return res;
      const { body } = res as { body: StatusResponse };
      // Idle, whatever job an earlier test left on the singleton.
      return { status: 200, body: { ...body, queue: { ...body.queue, running: 0 }, pi_h3: piH3 } };
    }) as typeof appBridge.request);

    const bridge = createMockBridge({ delayMs: 0 });
    const apiClient = createApiClient(bridge);
    await apiClient.loadPipeline({}, "MiniMaxH3");
    render(<AppShell nativeBridge={bridge} apiClient={apiClient} />);
    const select = await screen.findByRole<HTMLSelectElement>("combobox", { name: /base model/i });
    await waitFor(() => expect(select.value).toBe("MiniMaxH3"));
    await screen.findByText(en.serverStatus.online);
    await userEvent.setup().click(screen.getByRole("button", { name: "Settings" }));
    return screen.getByRole("combobox", { name: "Fast VAE" });
  }

  const AVAILABLE = { "4steps": true, "2steps": true, v15_4steps: true, v15_2steps: true };

  it("goes back to Off, saved, when the file is reported missing", async () => {
    const fastVae = await openWithStoredV15({ available: { ...AVAILABLE, v15_4steps: false } });
    await waitFor(() => expect(readStoredAcceleration().piH3).toBe("off"));
    expect(fastVae).toHaveDisplayValue("Off");
  });

  it.each([
    ["the file is installed", { available: AVAILABLE }],
    ["the server has no `pi_h3` block", undefined],
  ])("stays as stored when %s", async (_name, piH3) => {
    const fastVae = await openWithStoredV15(piH3);
    expect(fastVae).toHaveDisplayValue("pi-H3(v1.5) 4s");
    expect(readStoredAcceleration().piH3).toBe("v15_4steps");
  });
});
