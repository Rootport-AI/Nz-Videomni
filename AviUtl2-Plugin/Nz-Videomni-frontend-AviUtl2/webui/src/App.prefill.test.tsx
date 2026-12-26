import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMockBridge, createMockFs } from "./bridge/mockBridge";
import { bridge as singletonBridge, TIMELINE_MENU_INVOKED_EVENT, TIMELINE_PROJECT_LOADED_EVENT } from "./bridge";
import type { MockBridge, MockBridgeOptions, ResultOf } from "./bridge";
import { en } from "./i18n/strings";
import { AppShell } from "./shell/AppShell";
import {
  PREFILL_SIZE_POLICY_STORAGE_KEY,
  PREFILL_FPS_POLICY_STORAGE_KEY,
} from "./shell/PrefillPolicyContext";
import {
  getChainDirty,
  getPublishedKeyframeCount,
  getReservationPhase,
  resetProvisionalReservation,
} from "./timeline/provisionalReservation";
import { resetChainLiveCommands } from "./timeline/chainLiveCommands";
import { resetCreateLiveCommands } from "./timeline/createLiveCommands";
import { snapNumFrames } from "./modes/single/paramUtils";
import { suggestFramesForAudio } from "./modes/chained/chainUtils";
import { resetExtractObjectAudioChain } from "./timeline/extractObjectAudio";
import { END_SOURCE_SEED_MAX_FRAMES } from "./timeline/prefillSeed";
import { END_SOURCE_CONTEXT_FRAMES } from "./timeline/tailAlign";
import { ACCELERATION_STORAGE_KEY } from "./shell/accelerationSettings";

// Integration coverage for the right-click "routing -> prefill" host wiring
// (task: ルーティング→プリフィル). A mock bridge is injected into `AppShell`
// so `useMenuRouter` subscribes to *it*; emitting `timeline.menuInvoked`
// through that bridge should switch mode and prefill the target form's
// resolution from `selection.mediaWidth/Height` (via `deriveGenerationParams`).
//
// (`useConfig`/`useServerStatus` still talk to the app-wide singleton mock —
// jsdom has no WebView2 host — which is what supplies the form's `/config`
// limits; only the menu-routing seam is exercised against the injected bridge.)

function selectionWith(mediaWidth: number, mediaHeight: number): ResultOf<"timeline.getSelection"> {
  return {
    hasRange: true,
    rangeStart: 0,
    rangeEnd: 120,
    selected: [
      {
        layer: 1,
        frameStart: 0,
        frameEnd: 120,
        effectName: "動画ファイル",
        filePath: "C:\\v\\a.mp4",
        objectName: "a",
        textContent: null,
        mediaWidth,
        mediaHeight,
        mediaDurationSec: 0,
      },
    ],
    cursorFrame: 0,
    cursorLayer: 1,
    rate: 30,
    scale: 1,
    sampleRate: 44100,
  };
}

// A layer-menu selection (no selected object; ✨/📷 generate at a cursor
// position rather than off an existing object). `cursorLayer`/`cursorFrame` are
// SDK-0-based; the ✨ G1 toast echoes them 1-based (L=+1, F=+1).
function layerSelection(cursorLayer: number, cursorFrame: number): ResultOf<"timeline.getSelection"> {
  return {
    hasRange: false,
    rangeStart: 0,
    rangeEnd: 0,
    selected: [],
    cursorFrame,
    cursorLayer,
    rate: 30,
    scale: 1,
    sampleRate: 44100,
  };
}

// An image object selection (for the image-required items #4/#5/#6). `layer`/
// `frameStart`/`frameEnd` are the material range placement A/B derive from.
function imageSelection(
  layer = 2,
  frameStart = 10,
  frameEnd = 130,
): ResultOf<"timeline.getSelection"> {
  return {
    hasRange: true,
    rangeStart: frameStart,
    rangeEnd: frameEnd,
    selected: [
      {
        layer,
        frameStart,
        frameEnd,
        effectName: "画像ファイル",
        filePath: "C:\\i\\a.png",
        objectName: "a",
        textContent: null,
        mediaWidth: 800,
        mediaHeight: 600,
        mediaDurationSec: 0,
      },
    ],
    cursorFrame: 0,
    cursorLayer: 0,
    rate: 30,
    scale: 1,
    sampleRate: 44100,
  };
}

// A text object selection (for #8 append-text). Text objects have no backing
// file (`filePath: null`), so `resolveMenuSelection` re-queries `getSelection`;
// tests pass this same object as the mock's `selection` so the re-query returns
// the text body. `body` defaults to "hello"; pass "" for the empty-body branch.
function textSelection(body = "hello"): ResultOf<"timeline.getSelection"> {
  const sel = imageSelection();
  return {
    ...sel,
    selected: [{ ...sel.selected[0]!, effectName: "テキスト", filePath: null, textContent: body }],
  };
}

// The shared prompt textarea (owned by AppShell's PromptBar, above the tabs).
// Queried by its unique placeholder — the wrapping <label> folds the token
// counter into the accessible name, so a name match isn't exact.
const promptBox = () => screen.getByPlaceholderText(/describe the video/i) as HTMLTextAreaElement;

// An audio object selection (for #7 audio-to-video).
function audioSelection(): ResultOf<"timeline.getSelection"> {
  const sel = imageSelection();
  return {
    ...sel,
    selected: [
      {
        ...sel.selected[0]!,
        effectName: "音声ファイル",
        filePath: "C:\\a\\voice.wav",
        mediaWidth: 0,
        mediaHeight: 0,
      },
    ],
  };
}

// W8: an image object of a specific media resolution (for #4 imageToVideo's
// DURATION comfort-ceiling seed). `mediaDurationSec` is irrelevant to the
// comfortCeiling policy, so it's left 0.
function imageSelectionSized(mediaWidth: number, mediaHeight: number): ResultOf<"timeline.getSelection"> {
  const sel = imageSelection();
  return { ...sel, selected: [{ ...sel.selected[0]!, mediaWidth, mediaHeight, mediaDurationSec: 0 }] };
}

// W8: a video object with an explicit media resolution + real-time duration +
// project rate/scale (for #2 referenceVideo's materialClampedToCeiling seed —
// the DURATION derives from `mediaDurationSec * (rate/scale)`).
function videoSelectionSized(
  mediaWidth: number,
  mediaHeight: number,
  mediaDurationSec: number,
  rate = 24,
  scale = 1,
): ResultOf<"timeline.getSelection"> {
  return {
    hasRange: true,
    rangeStart: 0,
    rangeEnd: 120,
    selected: [
      {
        layer: 1,
        frameStart: 0,
        frameEnd: 120,
        effectName: "動画ファイル",
        filePath: "C:\\v\\a.mp4",
        objectName: "a",
        textContent: null,
        mediaWidth,
        mediaHeight,
        mediaDurationSec,
      },
    ],
    cursorFrame: 0,
    cursorLayer: 1,
    rate,
    scale,
    sampleRate: 44100,
  };
}

// Every mode screen is mounted at once now (only the active one visible), and
// Create/Chain both carry width/height inputs that can share a default value,
// so display-value queries are scoped to the single visible panel via
// `within(panel())` — `getByRole("tabpanel")` skips the hidden screens.
const panel = () => screen.getByRole("tabpanel");

// W1: pin the SIZE policy to "material" and the FPS policy to "panel" so
// neither axis triggers the async getEditInfo overwrite — a few DURATION
// assertions here isolate the W4 span-based seed and would otherwise be a beat
// behind the project-fps recompute (a divergence covered by App.prefillPolicy.test.tsx).
// The fps axis is pinned to the synchronous choice that ignores the material
// (台帳 §1-114: "panel", which keeps the panel's fps — the config default 24 on a
// fresh render). That equals these selections' own rate (24), so the
// span-derived DURATION values below are the same either way.
function pinMaterialPolicies(): void {
  window.localStorage.setItem(PREFILL_SIZE_POLICY_STORAGE_KEY, "material");
  window.localStorage.setItem(PREFILL_FPS_POLICY_STORAGE_KEY, "panel");
}

// Post-review fix (2026-08-31, A-1): pins all FIVE Acceleration toggles on
// BEFORE render, via the same `localStorage` key `useAccelerationSettings`'s
// lazy initializer reads. With this pinned, `resolveComfortRow`
// matches the `ltx` row (or, before `GET /models` lands, the identical
// compatibility shim — see `shell/comfortTable.ts`), so the SMART
// per-resolution ceiling applies instead of the legacy `spill_free_frames`
// table.
function pinAllOnAcceleration(): void {
  window.localStorage.setItem(
    ACCELERATION_STORAGE_KEY,
    JSON.stringify({
      attentionBackend: "sage",
      blockSwapPrefetch: true,
      keepResident: true,
      fusedGgufDequantKernel: true,
      vaeMode: "prune_vaed",
    }),
  );
}

describe("App / right-click routing -> prefill", () => {
  // localStorage persists across tests within a file (jsdom is per-file), so
  // clear it before each test — otherwise a policy pinned by one test would leak
  // into the next. Cleared state = the product defaults (size material, fps project).
  beforeEach(() => {
    window.localStorage.clear();
    resetCreateLiveCommands();
    resetChainLiveCommands();
    resetExtractObjectAudioChain();
  });
  afterEach(() => {
    window.localStorage.clear();
  });

  it(
    "Y1: removing a #2-routed reference video relaxes IC-LoRA mode and restores Generate (was permanently blocked)",
    async () => {
      // Regression for Y1 (参照動画を外すとGenerate復帰不能になるバグの根治・案A):
      // a routed #2 used to FREEZE IC-LoRA mode at mount, so removing the
      // reference video left `isICLora` stuck true and the `referenceNotReady`
      // reason / disabled Generate permanent. Now the mode is dynamic, so
      // clearing the reference restores Generate.
      const bridge = createMockBridge({ delayMs: 0 });
      render(<AppShell nativeBridge={bridge} />);

      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      // A valid shared prompt so IC-LoRA state is the only remaining blocker.
      const user = userEvent.setup();
      await user.type(promptBox(), "a cat riding a skateboard");

      // Route #2 — media 1300x720 ceils on the 128 grid to 1408x768, which keeps
      // the default crop (1280x720) valid, and auto-loads the reference video.
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
          action: "referenceVideo",
          selection: selectionWith(1300, 720),
        });
      });

      // Reference video auto-loads to ready (IC-LoRA active). A lora-less
      // reference blocks Generate on `referenceNeedsLoras`.
      await waitFor(
        () => {
          expect(within(panel()).getAllByDisplayValue("1408").length).toBeGreaterThan(0);
        },
        { timeout: 5_000 },
      );
      const generateButton = () => screen.getByRole("button", { name: /^generate$/i }) as HTMLButtonElement;
      await waitFor(() => expect(generateButton()).toBeDisabled(), { timeout: 5_000 });

      // Remove the reference video via the ❌ "Remove IC-LoRA" button (clears the
      // reference + any control LoRA + strengths in one click).
      const removeButton = within(panel()).getByRole("button", { name: /remove ic-lora/i });
      await user.click(removeButton);

      // Generate is restored — the dynamic mode relaxed out of IC-LoRA, so the
      // reference gates cleared and nothing else blocks a plain T2V submit.
      await waitFor(() => expect(generateButton()).toBeEnabled(), { timeout: 5_000 });
    },
    20_000,
  );

  it(
    "extendVideo routes to Chain, prefilling the common resolution snapped to a multiple of 64 and auto-loading the source video (#1)",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0 });
      const spy = vi.spyOn(bridge, "request");
      render(<AppShell nativeBridge={bridge} />);

      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      // media 800x600 with the general 64 grid -> ceil to 832 x 640.
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
          action: "extendVideo",
          selection: selectionWith(800, 600),
        });
      });

      // The Chain tab should become the active one.
      await waitFor(
        () => {
          expect(screen.getByRole("tab", { name: /^chained$/i })).toHaveAttribute("aria-selected", "true");
        },
        { timeout: 5_000 },
      );

      await waitFor(
        () => {
          expect(within(panel()).getAllByDisplayValue("832").length).toBeGreaterThan(0);
          expect(within(panel()).getAllByDisplayValue("640").length).toBeGreaterThan(0);
        },
        { timeout: 5_000 },
      );

      // #1 (I8 §3-4): the selected video's filePath is auto-uploaded into the
      // source_video slot.
      await waitFor(
        () => {
          expect(spy).toHaveBeenCalledWith(
            "backend.uploadFile",
            expect.objectContaining({ kind: "video", filePath: "C:\\v\\a.mp4" }),
          );
        },
        { timeout: 5_000 },
      );

      // §6 receipt note names the loaded file.
      expect(await screen.findByText(/loaded from a right-click: a\.mp4/i)).toBeInTheDocument();
    },
    15_000,
  );

  it(
    "✨ shows the §5-4 fallback note (layer shown +1) when native falls back to layer_max+1",
    async () => {
      // §5-4 / §6-3: when the cursor spot is occupied, native places the
      // provisional on layer_max+1 and reports usedFallback=true; the note area
      // then explains it, with the layer number shown +1 (1-based, §6-3).
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0 });
      const original = bridge.request.bind(bridge);
      // Force just the provisional insert to report a fallback placement
      // (SDK-0-based layer 11 -> shown as 12); everything else is unchanged.
      vi.spyOn(bridge, "request").mockImplementation((method, params) => {
        if (method === "timeline.insertProvisional") {
          return Promise.resolve({
            inserted: true,
            layer: 11,
            frame: 360,
            objectName: "provisional-fallback",
            placedLayer: 11,
            placedFrame: 360,
            usedFallback: true,
          }) as ReturnType<typeof original>;
        }
        return original(method, params);
      });
      render(<AppShell nativeBridge={bridge} />);

      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
          action: "textToVideoHere",
          selection: layerSelection(4, 360),
        });
      });

      // The fallback note appears in the shared note area, layer shown +1 (12).
      const note = await screen.findByText(/frontmost layer 12/i, undefined, { timeout: 5_000 });
      expect(note).toBeInTheDocument();
    },
    15_000,
  );

  // --- I8: Chain-discard confirm (§3-4 ※) ----------------------------------

  // Loads a source into the Chain form (via #1) so it becomes dirty, leaving the
  // app on the Chain tab with a reserved seat. Shared setup for the two dialog
  // tests below.
  async function makeChainDirtyViaExtendVideo(bridge: ReturnType<typeof createMockBridge>) {
    act(() => {
      bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "extendVideo", selection: selectionWith(800, 600) });
    });
    await waitFor(
      () => {
        expect(screen.getByRole("tab", { name: /^chained$/i })).toHaveAttribute("aria-selected", "true");
      },
      { timeout: 5_000 },
    );
    // The published dirty flag is what the confirm gate reads.
    await waitFor(() => expect(getChainDirty()).toBe(true), { timeout: 5_000 });
  }

  it(
    "a dirty Chain shows the discard dialog on an end-source route; Cancel does nothing (no load, no remount)",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0 });
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      await makeChainDirtyViaExtendVideo(bridge);

      const spy = vi.spyOn(bridge, "request");
      const user = userEvent.setup();
      const routeAndCancel = async () => {
        act(() => {
          bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "endWithThis", selection: imageSelection(2, 10, 130) });
        });
        // The confirm dialog appears (Chain form is dirty from the #1 source).
        const dialog = await screen.findByRole("dialog", undefined, { timeout: 5_000 });
        expect(within(dialog).getByText(/discard the current edits on the chained screen/i)).toBeInTheDocument();
        await user.click(within(dialog).getByRole("button", { name: /^cancel$/i }));
        await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
      };

      // Cancel: nothing else happens — no image auto-load, no reservation move.
      // The second round asks again because the form is still dirty, and its
      // dialog comes after a timeline round trip of its own, so whatever the
      // first one went on to request is on record by then.
      await routeAndCancel();
      await routeAndCancel();
      expect(spy).not.toHaveBeenCalledWith("backend.uploadFile", expect.objectContaining({ kind: "image" }));
      expect(spy).not.toHaveBeenCalledWith("timeline.updateProvisionalReservation", expect.anything());
    },
    20_000,
  );

  it(
    "a dirty Chain's end-source route continues the load when the discard dialog is confirmed (OK)",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0 });
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      await makeChainDirtyViaExtendVideo(bridge);

      const spy = vi.spyOn(bridge, "request");
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "endWithThis", selection: imageSelection(2, 10, 130) });
      });

      const dialog = await screen.findByRole("dialog", undefined, { timeout: 5_000 });
      const user = userEvent.setup();
      await user.click(within(dialog).getByRole("button", { name: /^ok$/i }));

      // OK: the end source now auto-loads (remount + prefill proceeds).
      await waitFor(
        () => {
          expect(spy).toHaveBeenCalledWith(
            "backend.uploadFile",
            expect.objectContaining({ kind: "image", filePath: "C:\\i\\a.png" }),
          );
        },
        { timeout: 5_000 },
      );
      expect(await screen.findByText(/loaded from a right-click: a\.png/i)).toBeInTheDocument();
    },
    20_000,
  );

  it(
    "an image for a clip joins the chain being built: no discard dialog, the start source stays, and so does the seat",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0 });
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      await makeChainDirtyViaExtendVideo(bridge);
      await waitFor(() => expect(getReservationPhase()).toBe("reserved"), { timeout: 5_000 });

      const spy = vi.spyOn(bridge, "request");
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "imageToClip2", selection: imageSelection(2, 10, 130) });
      });
      // The start source came with one clip, so the second one is added for the image.
      expect(
        await screen.findByText(en.notes.addedToClip("image", 2, "a.png", 2), undefined, { timeout: 5_000 }),
      ).toBeInTheDocument();
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
      expect(within(panel()).getByRole("button", { name: en.chained.sourceInput.clearButton })).toBeEnabled();
      expect(spy).not.toHaveBeenCalledWith("timeline.updateProvisionalReservation", expect.anything());

      // Clip 1 is the start source's.
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "imageToClip1", selection: imageSelection(2, 10, 130) });
      });
      await waitFor(() =>
        expect(screen.getAllByText(en.chained.clipKeyframes.blockedBySourceVideo)).toHaveLength(2),
      );
      expect(spy.mock.calls.filter(([method]) => method === "backend.uploadFile")).toHaveLength(1);
    },
    20_000,
  );

  // --- I7: unified handleRoute (guard-first, busy-guard, placement) ---------

  it(
    "a type-mismatch guard shows a note and does NOTHING else (no tab switch, no reservation)",
    async () => {
      // §4-3: extendVideo requires a video; an image selection mismatches. The
      // guard must fire before anything destructive — no Chain switch, no
      // provisional insert.
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0 });
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });
      await waitFor(() => expect(getReservationPhase()).toBe("idle"));

      const spy = vi.spyOn(bridge, "request");
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "extendVideo", selection: imageSelection() });
      });

      // The mismatch note appears…
      await screen.findByText(/requires a video/i, undefined, { timeout: 5_000 });
      // …and we stayed on Create (no Chain switch) and issued no provisional RPC.
      expect(screen.getByRole("tab", { name: /^single$/i })).toHaveAttribute("aria-selected", "true");
      expect(spy).not.toHaveBeenCalledWith("timeline.insertProvisional", expect.anything());
      expect(spy).not.toHaveBeenCalledWith("timeline.updateProvisionalReservation", expect.anything());
    },
    15_000,
  );

  it(
    "a material item (imageToVideo) inserts a placement-A provisional with the material range",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0 });
      const spy = vi.spyOn(bridge, "request");
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });
      await waitFor(() => expect(getReservationPhase()).toBe("idle"));

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
          action: "imageToVideo",
          selection: imageSelection(2, 10, 130),
        });
      });

      await waitFor(
        () => {
          expect(spy).toHaveBeenCalledWith(
            "timeline.insertProvisional",
            expect.objectContaining({
              placement: "A",
              materialLayer: 2,
              materialFrameStart: 10,
              materialFrameEnd: 130,
            }),
          );
        },
        { timeout: 5_000 },
      );
      // Still routed to Create (imageToVideo's target).
      expect(screen.getByRole("tab", { name: /^single$/i })).toHaveAttribute("aria-selected", "true");
    },
    15_000,
  );

  // --- I11: #8 appendText (early-return append + placement B) ----------------

  it(
    "#8 appends the text body to an empty prompt, shows the receipt note, reserves a placement-B provisional, and never remounts Create",
    async () => {
      resetProvisionalReservation();
      // The text object's filePath is null, so resolveMenuSelection re-queries
      // getSelection — point the mock at the same text selection.
      const bridge = createMockBridge({ delayMs: 0, selection: textSelection() });
      const spy = vi.spyOn(bridge, "request");
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });
      await waitFor(() => expect(getReservationPhase()).toBe("idle"));

      // Hand-edit the width first — #8 must not remount Create (§3-4 #8).
      const widthInput = within(panel()).getByRole("slider", { name: /width/i }) as HTMLInputElement;
      fireEvent.change(widthInput, { target: { value: "896" } });
      expect(widthInput.value).toBe("896");

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "appendText", selection: textSelection() });
      });

      // The body is appended to the (empty) shared prompt — no leading newline.
      await waitFor(() => expect(promptBox().value).toBe("hello"), { timeout: 5_000 });
      // §3-4 #8 receipt note.
      expect(screen.getByText(/appended to the prompt: hello/i)).toBeInTheDocument();
      // §5-9 system B: a provisional head-aligned with the text object (layer 2,
      // frames 10..130 from imageSelection()'s range).
      await waitFor(
        () => {
          expect(spy).toHaveBeenCalledWith(
            "timeline.insertProvisional",
            expect.objectContaining({
              placement: "B",
              materialLayer: 2,
              materialFrameStart: 10,
              materialFrameEnd: 130,
            }),
          );
        },
        { timeout: 5_000 },
      );
      // No remount: the edited width survives, and #8 never switched tabs.
      expect((within(panel()).getByRole("slider", { name: /width/i }) as HTMLInputElement).value).toBe("896");
      expect(screen.getByRole("tab", { name: /^single$/i })).toHaveAttribute("aria-selected", "true");
    },
    15_000,
  );

  it(
    "#8 is refused entirely while the seat is ⏳生成中 (no append, no reservation)",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({
        delayMs: 0,
        selection: textSelection(),
        provisionalOrphans: [{ jobId: "job-busy", layer: 0, frame: 0 }],
      });
      const spy = vi.spyOn(bridge, "request");
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });
      await waitFor(() => expect(getReservationPhase()).toBe("generating"));

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "appendText", selection: textSelection() });
      });

      await screen.findByText(/new reservation cannot be made/i, undefined, { timeout: 5_000 });
      expect(promptBox().value).toBe("");
      expect(spy).not.toHaveBeenCalledWith("timeline.insertProvisional", expect.anything());
      expect(spy).not.toHaveBeenCalledWith("timeline.updateProvisionalReservation", expect.anything());
    },
    15_000,
  );

  it(
    "a text for a clip goes onto the end of that clip's own prompt, on a line of its own; the missing clip is added, nothing is captured or placed",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0, selection: textSelection() });
      const spy = vi.spyOn(bridge, "request");
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      const clipPrompts = () =>
        Array.from(document.querySelectorAll<HTMLTextAreaElement>(".clip-prompt-input")).map((input) => input.value);
      const sendToClip3 = () =>
        act(() => {
          bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "textToClip3", selection: textSelection() });
        });
      sendToClip3();
      expect(
        await screen.findByText(en.notes.addedToClip("text", 3, "hello", 3), undefined, { timeout: 5_000 }),
      ).toBeInTheDocument();
      expect(clipPrompts()).toEqual(["", "", "hello"]);
      expect(screen.getByRole("tab", { name: /^chained$/i })).toHaveAttribute("aria-selected", "true");

      sendToClip3();
      await waitFor(() => expect(clipPrompts()).toEqual(["", "", "hello\nhello"]), { timeout: 5_000 });
      expect(screen.getByText(en.notes.addedToClip("text", 3, "hello", null))).toBeInTheDocument();
      expect(promptBox().value).toBe("");
      expect(spy).not.toHaveBeenCalledWith("timeline.captureFrame", expect.anything());
      expect(spy).not.toHaveBeenCalledWith("timeline.insertProvisional", expect.anything());
    },
    15_000,
  );

  // --- I11: #5 addImageKeyframe (live append, count-branched placement) -------

  it(
    "#5 (count 0) appends the image as the 1st keyframe, switches to Create, reserves placement A, and keeps the form",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0 });
      const spy = vi.spyOn(bridge, "request");
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });
      await waitFor(() => expect(getReservationPhase()).toBe("idle"));

      // Hand-edit the width — #5 keeps the panel state (no remount).
      const widthInput = within(panel()).getByRole("slider", { name: /width/i }) as HTMLInputElement;
      fireEvent.change(widthInput, { target: { value: "896" } });
      expect(widthInput.value).toBe("896");

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "addImageKeyframe", selection: imageSelection(2, 10, 130) });
      });

      // The image is appended into KEYFRAMES (an image upload) and becomes the
      // 1st keyframe -> mode badge I2V.
      await waitFor(
        () => {
          expect(spy).toHaveBeenCalledWith(
            "backend.uploadFile",
            expect.objectContaining({ kind: "image", filePath: "C:\\i\\a.png" }),
          );
        },
        { timeout: 5_000 },
      );
      // §5-9 system A: a provisional placed off the image's tail (frames 10..130).
      await waitFor(
        () => {
          expect(spy).toHaveBeenCalledWith(
            "timeline.insertProvisional",
            expect.objectContaining({ placement: "A", materialFrameStart: 10, materialFrameEnd: 130 }),
          );
        },
        { timeout: 5_000 },
      );
      await waitFor(
        () => expect(within(panel()).getByText(/i2v \(1 keyframe\)/i)).toBeInTheDocument(),
        { timeout: 5_000 },
      );
      await waitFor(
        () => expect(screen.getByText(/appended the image to a keyframe: a\.png/i)).toBeInTheDocument(),
        { timeout: 5_000 },
      );
      // Switched to Create, and the edited width survives (no remount).
      expect(screen.getByRole("tab", { name: /^single$/i })).toHaveAttribute("aria-selected", "true");
      expect((within(panel()).getByRole("slider", { name: /width/i }) as HTMLInputElement).value).toBe("896");
    },
    15_000,
  );

  it(
    "#5 (count>0) appends another keyframe but touches no reservation",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0 });
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });
      await waitFor(() => expect(getReservationPhase()).toBe("idle"));

      // First #5 makes the image the 1st keyframe (count 0 -> placement A).
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "addImageKeyframe", selection: imageSelection(2, 10, 130) });
      });
      // Wait for BOTH the append (count 1) and the placement-A insert to settle
      // (reserved phase) before spying, so the first #5's own insertProvisional
      // can't leak into the second #5's assertions.
      await waitFor(() => expect(getReservationPhase()).toBe("reserved"), { timeout: 5_000 });
      await waitFor(() => expect(getPublishedKeyframeCount()).toBe(1), { timeout: 5_000 });

      // Now spy — the SECOND #5 (count 1) must append only, no reservation RPC.
      const spy = vi.spyOn(bridge, "request");
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "addImageKeyframe", selection: imageSelection(2, 10, 130) });
      });

      // A 2nd keyframe is appended (image upload) …
      await waitFor(
        () => {
          expect(spy).toHaveBeenCalledWith(
            "backend.uploadFile",
            expect.objectContaining({ kind: "image", filePath: "C:\\i\\a.png" }),
          );
        },
        { timeout: 5_000 },
      );
      await waitFor(() => expect(getPublishedKeyframeCount()).toBe(2), { timeout: 5_000 });
      // … but the seat was never inserted-into or moved.
      expect(spy).not.toHaveBeenCalledWith("timeline.insertProvisional", expect.anything());
      expect(spy).not.toHaveBeenCalledWith("timeline.updateProvisionalReservation", expect.anything());
    },
    15_000,
  );

  it(
    "#5 (count 0) is refused entirely while ⏳生成中 (no append, no reservation)",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({
        delayMs: 0,
        provisionalOrphans: [{ jobId: "job-busy", layer: 0, frame: 0 }],
      });
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });
      await waitFor(() => expect(getReservationPhase()).toBe("generating"));

      // Start on Chain so a (forbidden) switch-to-Create would be observable.
      const user = userEvent.setup();
      await user.click(screen.getByRole("tab", { name: /^chained$/i }));
      await waitFor(() =>
        expect(screen.getByRole("tab", { name: /^chained$/i })).toHaveAttribute("aria-selected", "true"),
      );

      const spy = vi.spyOn(bridge, "request");
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "addImageKeyframe", selection: imageSelection() });
      });

      await screen.findByText(/new reservation cannot be made/i, undefined, { timeout: 5_000 });
      // Full reject: no append, no reservation, no tab switch.
      expect(spy).not.toHaveBeenCalledWith("backend.uploadFile", expect.objectContaining({ kind: "image" }));
      expect(spy).not.toHaveBeenCalledWith("timeline.insertProvisional", expect.anything());
      expect(spy).not.toHaveBeenCalledWith("timeline.updateProvisionalReservation", expect.anything());
      expect(screen.getByRole("tab", { name: /^chained$/i })).toHaveAttribute("aria-selected", "true");
    },
    15_000,
  );

  // --- W5: #11 addCurrentFrameAsKeyframe (capture -> tail keyframe, no remount) ---

  it(
    "addCurrentFrameAsKeyframe (count 0) captures the frame as the 1st keyframe, reserves placement C at the cursor, and keeps the form (#11)",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0 });
      const spy = vi.spyOn(bridge, "request");
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });
      await waitFor(() => expect(getReservationPhase()).toBe("idle"));

      // Hand-edit the width — #11 keeps the panel state (no remount).
      const widthInput = within(panel()).getByRole("slider", { name: /width/i }) as HTMLInputElement;
      fireEvent.change(widthInput, { target: { value: "896" } });
      expect(widthInput.value).toBe("896");

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
          action: "addCurrentFrameAsKeyframe",
          selection: layerSelection(4, 360),
        });
      });

      // The current frame is captured (native RPC) into KEYFRAMES and becomes the
      // 1st keyframe -> mode badge I2V.
      await waitFor(() => expect(spy).toHaveBeenCalledWith("timeline.captureFrame", {}), { timeout: 5_000 });
      await waitFor(
        () => expect(within(panel()).getByText(/i2v \(1 keyframe\)/i)).toBeInTheDocument(),
        { timeout: 5_000 },
      );

      // §5-9 system C: a provisional reserved at the right-click cursor
      // (SDK 0-based layer 4 / frame 360).
      await waitFor(
        () => {
          expect(spy).toHaveBeenCalledWith(
            "timeline.insertProvisional",
            expect.objectContaining({ placement: "C", cursorLayer: 4, cursorFrame: 360 }),
          );
        },
        { timeout: 5_000 },
      );

      // Receipt note (capture-based, so it fires once the card reaches "ready"),
      // and the edited width survives (Create was NOT remounted).
      await screen.findByText(/captured the current frame into a keyframe/i, undefined, { timeout: 5_000 });
      const widthAfter = within(panel()).getByRole("slider", { name: /width/i }) as HTMLInputElement;
      expect(widthAfter.value).toBe("896");
      expect(screen.getByRole("tab", { name: /^single$/i })).toHaveAttribute("aria-selected", "true");
    },
    15_000,
  );

  it(
    "addCurrentFrameAsKeyframe (count>0) appends another captured keyframe but touches no reservation (#11)",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0 });
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });
      await waitFor(() => expect(getReservationPhase()).toBe("idle"));

      // Seed one keyframe via the panel's own button (count -> 1) without touching
      // the reservation seat.
      const user = userEvent.setup();
      await user.click(screen.getByRole("button", { name: /add keyframe/i }));
      await waitFor(() => expect(getPublishedKeyframeCount()).toBe(1), { timeout: 5_000 });

      // Now spy — the #11 append (count 1) must capture + append only, no reservation.
      const spy = vi.spyOn(bridge, "request");
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
          action: "addCurrentFrameAsKeyframe",
          selection: layerSelection(4, 360),
        });
      });

      await waitFor(() => expect(spy).toHaveBeenCalledWith("timeline.captureFrame", {}), { timeout: 5_000 });
      await waitFor(() => expect(getPublishedKeyframeCount()).toBe(2), { timeout: 5_000 });
      // The seat was never inserted-into or moved.
      expect(spy).not.toHaveBeenCalledWith("timeline.insertProvisional", expect.anything());
      expect(spy).not.toHaveBeenCalledWith("timeline.updateProvisionalReservation", expect.anything());
    },
    15_000,
  );

  it(
    "addCurrentFrameAsKeyframe (count 0) is refused entirely while ⏳生成中 (no capture, no reservation) (#11)",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({
        delayMs: 0,
        provisionalOrphans: [{ jobId: "job-busy", layer: 0, frame: 0 }],
      });
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });
      await waitFor(() => expect(getReservationPhase()).toBe("generating"));

      // Start on Chain so a (forbidden) switch-to-Create would be observable.
      const user = userEvent.setup();
      await user.click(screen.getByRole("tab", { name: /^chained$/i }));
      await waitFor(() =>
        expect(screen.getByRole("tab", { name: /^chained$/i })).toHaveAttribute("aria-selected", "true"),
      );

      const spy = vi.spyOn(bridge, "request");
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
          action: "addCurrentFrameAsKeyframe",
          selection: layerSelection(4, 360),
        });
      });

      await screen.findByText(/new reservation cannot be made/i, undefined, { timeout: 5_000 });
      // Full reject: no capture, no reservation, no tab switch.
      expect(spy).not.toHaveBeenCalledWith("timeline.captureFrame", {});
      expect(spy).not.toHaveBeenCalledWith("timeline.insertProvisional", expect.anything());
      expect(spy).not.toHaveBeenCalledWith("timeline.updateProvisionalReservation", expect.anything());
      expect(screen.getByRole("tab", { name: /^chained$/i })).toHaveAttribute("aria-selected", "true");
    },
    15_000,
  );

  // --- W5: #12 currentFrameToClipChain (capture -> clip 1's keyframes) ---

  it(
    "currentFrameToClipChain captures the frame into clip 1 and reserves at the cursor (#12)",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0 });
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      const spy = vi.spyOn(bridge, "request");
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
          action: "currentFrameToClipChain",
          selection: layerSelection(4, 360),
        });
      });

      expect(await screen.findByText(/^Added the image to Clip 1: /, undefined, { timeout: 5_000 })).toBeInTheDocument();
      expect(screen.getByRole("tab", { name: /^chained$/i })).toHaveAttribute("aria-selected", "true");
      expect(spy).toHaveBeenCalledWith("timeline.captureFrame", {});
      expect(spy).toHaveBeenCalledWith("backend.uploadFile", expect.objectContaining({ kind: "image" }));
      await waitFor(() =>
        expect(spy).toHaveBeenCalledWith(
          "timeline.insertProvisional",
          expect.objectContaining({ placement: "C", cursorLayer: 4, cursorFrame: 360 }),
        ),
      );
    },
    20_000,
  );

  // --- 6-b: reload-time seat rebuild (projectLoaded push + on-demand re-sync) ---

  it(
    "rebuilds the reservation seat when a projectLoaded event arrives (§6-b push)",
    async () => {
      // A provisional that survived a project reopen isn't in memory yet (the
      // seat starts idle after the mount reconcile finds nothing). When native
      // fires `timeline.projectLoaded`, the WebUI re-runs
      // `timeline.scanProvisionals` and rebuilds the seat from the surviving
      // `pending-…` placeholder.
      resetProvisionalReservation();
      const opts: MockBridgeOptions = { delayMs: 0, provisionalOrphans: [] };
      const bridge = createMockBridge(opts);
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });
      await waitFor(() => expect(getReservationPhase()).toBe("idle"));

      // A provisional now "exists" on the reopened timeline; the projectLoaded
      // push should make the WebUI re-scan and restore the seat.
      opts.provisionalOrphans = [{ jobId: "pending-survivor", layer: 2, frame: 20 }];
      const spy = vi.spyOn(bridge, "request");
      act(() => {
        bridge.emit(TIMELINE_PROJECT_LOADED_EVENT, {});
      });

      await waitFor(() => expect(getReservationPhase()).toBe("reserved"), { timeout: 5_000 });
      expect(spy).toHaveBeenCalledWith("timeline.scanProvisionals", {});
    },
    15_000,
  );

  it(
    "right-click re-syncs from the timeline: an idle-in-memory seat with a live ⏳生成中 still trips the busy-guard",
    async () => {
      // Insurance path (§6-b): even if `projectLoaded` never fired, a
      // generation-origin right-click re-runs the reconcile *before* the
      // busy-guard, so a job-bound `NzVideomni#<jobId>` present on the timeline
      // (memory still idle) makes the guard refuse the new reservation.
      resetProvisionalReservation();
      const opts: MockBridgeOptions = { delayMs: 0, provisionalOrphans: [] };
      const bridge = createMockBridge(opts);
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });
      await waitFor(() => expect(getReservationPhase()).toBe("idle"));

      // A real generation (non-pending id -> job-bound) is now on the timeline,
      // but the in-memory seat was never told about it.
      opts.provisionalOrphans = [{ jobId: "live-job-77", layer: 0, frame: 0 }];
      const spy = vi.spyOn(bridge, "request");
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "imageToVideo", selection: imageSelection() });
      });

      await screen.findByText(/new reservation cannot be made/i, undefined, { timeout: 5_000 });
      expect(spy).not.toHaveBeenCalledWith("timeline.insertProvisional", expect.anything());
      expect(spy).not.toHaveBeenCalledWith("timeline.updateProvisionalReservation", expect.anything());
    },
    15_000,
  );

  // --- I9: Create-side material wiring (#2 referenceVideo / #4 imageToVideo) ---

  it(
    "referenceVideo auto-loads the selected video into the IC-LoRA reference slot with the filePath (#2)",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0 });
      const spy = vi.spyOn(bridge, "request");
      render(<AppShell nativeBridge={bridge} />);

      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      // media 1000x700 with the IC-LoRA 128 grid -> ceil to 1024 x 768.
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
          action: "referenceVideo",
          selection: selectionWith(1000, 700),
        });
      });

      // #2: the selected video's filePath is auto-uploaded into the reference
      // (IC-LoRA) slot — a VIDEO upload, path-carried.
      await waitFor(
        () => {
          expect(spy).toHaveBeenCalledWith(
            "backend.uploadFile",
            expect.objectContaining({ kind: "video", filePath: "C:\\v\\a.mp4" }),
          );
        },
        { timeout: 5_000 },
      );

      // 128-rounding still in force (prefilled resolution), and the §6 receipt note.
      await waitFor(() => {
        expect(within(panel()).getAllByDisplayValue("1024").length).toBeGreaterThan(0);
        expect(within(panel()).getAllByDisplayValue("768").length).toBeGreaterThan(0);
      });
      expect(await screen.findByText(/loaded from a right-click: a\.mp4/i)).toBeInTheDocument();
      // Stayed on Create.
      expect(screen.getByRole("tab", { name: /^single$/i })).toHaveAttribute("aria-selected", "true");
    },
    15_000,
  );

  it(
    "imageToVideo shows the §6-2 missing-material note when the keyframe upload fails (#4)",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0, failUploadFile: "FILE_NOT_FOUND" });
      render(<AppShell nativeBridge={bridge} />);

      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
          action: "imageToVideo",
          selection: imageSelection(2, 10, 130),
        });
      });

      await screen.findByText(/source file was not found/i, undefined, { timeout: 5_000 });
    },
    15_000,
  );

  // --- 台帳 §1-114: #2/#4/#7 arrive live (no remount) ------------------------

  it(
    "#4 replaces the existing frame-0 keyframe's image in place and leaves the other cards alone (§1-114)",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0 });
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      const imageAt = (filePath: string) => {
        const sel = imageSelection(2, 10, 130);
        return { ...sel, selected: [{ ...sel.selected[0]!, filePath }] };
      };

      // #4 a.png -> the frame-0 card; #5 b.png -> a second card at the tail.
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "imageToVideo", selection: imageAt("C:\\i\\a.png") });
      });
      await waitFor(() => expect(within(panel()).getByAltText("a.png")).toBeInTheDocument(), { timeout: 5_000 });
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "addImageKeyframe", selection: imageAt("C:\\i\\b.png") });
      });
      await waitFor(() => expect(within(panel()).getByAltText("b.png")).toBeInTheDocument(), { timeout: 5_000 });
      expect(getPublishedKeyframeCount()).toBe(2);

      // #4 c.png: the frame-0 card's image is swapped — no third card.
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "imageToVideo", selection: imageAt("C:\\i\\c.png") });
      });
      await waitFor(() => expect(within(panel()).getByAltText("c.png")).toBeInTheDocument(), { timeout: 5_000 });
      expect(within(panel()).queryByAltText("a.png")).not.toBeInTheDocument();
      expect(within(panel()).getByAltText("b.png")).toBeInTheDocument();
      expect(getPublishedKeyframeCount()).toBe(2);
      expect(await screen.findByText(/loaded from a right-click: c\.png/i)).toBeInTheDocument();
    },
    20_000,
  );

  // W6: #10's frame-0 collision bugfix — when a frame-0 card already exists,
  // captureFrameToKeyframe must REPLACE its image in place (captureIntoCard)
  // instead of always appending a second frame-0 card (the old always-append
  // `addFromCapture(0)` behavior, which left two cards stacked at frame 0).

  it(
    "imageFromCurrentFrame replaces an existing frame-0 card in place instead of appending a duplicate (#10 W6 bugfix)",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0 });
      render(<AppShell nativeBridge={bridge} />);

      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      // Seed a frame-0 card via #5 (addImageKeyframe) — it lands at frame 0
      // (count 0 -> nextAddPosition 0), the SAME slot #10 targets.
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "addImageKeyframe", selection: imageSelection(2, 10, 130) });
      });
      await waitFor(() => expect(getPublishedKeyframeCount()).toBe(1), { timeout: 5_000 });
      await waitFor(
        () => expect(within(panel()).getByText(/i2v \(1 keyframe\)/i)).toBeInTheDocument(),
        { timeout: 5_000 },
      );
      await waitFor(() => expect(within(panel()).getByAltText("a.png")).toBeInTheDocument(), { timeout: 5_000 });

      // #10: a frame-0 card is already there, so this must REPLACE its image
      // (captureIntoCard) rather than append a second frame-0 card.
      const spy = vi.spyOn(bridge, "request");
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
          action: "imageFromCurrentFrame",
          selection: layerSelection(4, 360),
        });
      });

      await waitFor(() => expect(spy).toHaveBeenCalledWith("timeline.captureFrame", {}), { timeout: 5_000 });
      await screen.findByText(/captured the current frame into a keyframe/i, undefined, { timeout: 5_000 });

      // Card count is unchanged (still 1) — no collision, no duplicate card —
      // and the frame-0 card's image was swapped for the capture.
      expect(getPublishedKeyframeCount()).toBe(1);
      expect(within(panel()).getByText(/i2v \(1 keyframe\)/i)).toBeInTheDocument();
      expect(within(panel()).getAllByRole("img")).toHaveLength(1);
      expect(within(panel()).queryByAltText("a.png")).not.toBeInTheDocument();
      expect(within(panel()).getByAltText(/^frame_\d+_\d+\.png$/)).toBeInTheDocument();
    },
    15_000,
  );

  // --- #7 audioToVideo (台帳 §1-113: solo extraction of the ribbon range) -----

  it(
    "audioToVideo: Frames follows the extracted wav's measured length (#7, no ribbon cap)",
    async () => {
      resetProvisionalReservation();
      // The mock's first extraction is `extract_<layer>_<frameStart>_1.wav`; give
      // that file a 2.5 s length (the ribbon itself is 121 frames = ~4 s @30fps).
      const fs = createMockFs({
        folders: {
          "C:\\Users\\mock\\AppData\\Local\\Temp\\Nz-Videomni": [
            { name: "extract_2_10_1.wav", sizeBytes: 4_096, mtimeMs: 0, durationSec: 2.5 },
          ],
        },
      });
      // The project rate is 30 fps; LTX grid 8n+1 in [9, 481].
      const expected = snapNumFrames(suggestFramesForAudio(2.5, 30), 9, 481);
      expect(expected).not.toBe(121);
      const bridge = createMockBridge({ delayMs: 0, fs });
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "audioToVideo", selection: audioSelection() });
      });
      await screen.findByText(/loaded the object's sound/i, undefined, { timeout: 5_000 });

      await waitFor(
        () => {
          const duration = document.querySelector<HTMLInputElement>("input[type=number][step='8']")!;
          expect(duration).not.toBeNull();
          expect(Number(duration.value)).toBe(expected);
        },
        { timeout: 5_000 },
      );
    },
    15_000,
  );

  it(
    "audioToVideo accepts a VIDEO object and extracts its own sound in solo mode (#7)",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0 });
      const spy = vi.spyOn(bridge, "request");
      render(<AppShell nativeBridge={bridge} />);

      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      // selectionWith(): video, layer 1, frameStart 0, frameEnd 120 -> frameCount 121.
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
          action: "audioToVideo",
          selection: selectionWith(800, 600),
        });
      });

      await waitFor(
        () => {
          expect(spy).toHaveBeenCalledWith("timeline.extractAudio", {
            layer: 1,
            frameStart: 0,
            frameCount: 121,
            audioMode: "solo",
            soloKeepLayers: [1],
          });
        },
        { timeout: 5_000 },
      );
      await waitFor(
        () => {
          expect(spy).toHaveBeenCalledWith(
            "backend.uploadFile",
            expect.objectContaining({ kind: "audio", filePath: expect.stringContaining("extract_1_0_") }),
          );
        },
        { timeout: 5_000 },
      );
      await screen.findByText(/loaded the object's sound/i, undefined, { timeout: 5_000 });
      expect(screen.getByRole("tab", { name: /^single$/i })).toHaveAttribute("aria-selected", "true");
    },
    15_000,
  );

  // --- 台帳§1-16 長尺A2V: the Chain-targeted right-click audio item (#18) ------
  //
  // It cuts the SELECTED (audio or video) OBJECT'S RIBBON RANGE with
  // `timeline.extractAudio` and hands the wav to Chained's audio slot. What the
  // tests below must prove is exactly
  // what a unit test cannot: that the right-click really lands on the Chained
  // tab, that the extraction arguments describe the ribbon (frameCount is
  // INCLUSIVE) in solo mode, that the wav reaches the
  // AUDIO upload channel, and that the once-per-track auto-fit fires once.
  //
  // The mock's `timeline.extractAudio` reports `durationSec = frameCount * scale
  // / rate` off the project rate (30/1), so a 1200-frame ribbon is a 40s track —
  // long enough for a real multi-clip fit rather than a degenerate one.

  /** A video object occupying [frameStart, frameEnd] on `layer`. */
  function videoSelectionSpan(layer = 1, frameStart = 0, frameEnd = 1199): ResultOf<"timeline.getSelection"> {
    const sel = selectionWith(512, 320);
    return { ...sel, selected: [{ ...sel.selected[0]!, layer, frameStart, frameEnd }] };
  }

  /** The auto-fit success toast, WITH the length baked into it. The 40.00s is
   * `timeline.extractAudio`'s own `durationSec` (1200 frames / 30fps) travelling
   * through `attachAudioByPath`'s `knownDurationSec` — tier 1 of the hook's
   * three-tier length resolution — so this one regex proves both that the fit
   * ran and that it ran on the EXACT measured length rather than a probe's
   * guess. Counting matches is how "exactly once" is asserted. */
  const AUDIO_FIT_TOAST = /adjusted the clips to match the 40\.00s audio/i;

  it(
    "🎵 audioToLongA2v accepts a VIDEO object and extracts its ribbon's own sound (solo) into the chain's audio slot",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0 });
      const spy = vi.spyOn(bridge, "request");
      render(<AppShell nativeBridge={bridge} />);

      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
          action: "audioToLongA2v",
          selection: videoSelectionSpan(),
        });
      });

      // Unlike #7 (which stays on Create), this one lands on Chained.
      await waitFor(
        () => expect(screen.getByRole("tab", { name: /^chained$/i })).toHaveAttribute("aria-selected", "true"),
        { timeout: 5_000 },
      );

      // Solo (the video's own layer only), ribbon range,
      // frameCount = frameEnd - frameStart + 1 = 1200.
      await waitFor(
        () => {
          expect(spy).toHaveBeenCalledWith("timeline.extractAudio", {
            layer: 1,
            frameStart: 0,
            frameCount: 1200,
            audioMode: "solo",
            soloKeepLayers: [1],
          });
        },
        { timeout: 5_000 },
      );

      // The extracted wav goes to the AUDIO upload channel (never the video one).
      await waitFor(
        () => {
          expect(spy).toHaveBeenCalledWith(
            "backend.uploadFile",
            expect.objectContaining({ kind: "audio", filePath: expect.stringContaining("extract_1_0_") }),
          );
        },
        { timeout: 5_000 },
      );
      expect(spy).not.toHaveBeenCalledWith("backend.uploadFile", expect.objectContaining({ kind: "video" }));

      await screen.findByText(/loaded the object's sound/i, undefined, { timeout: 5_000 });

      // The wav is visibly in the Chained panel's audio card…
      await waitFor(
        () => expect(within(panel()).getByText(/extract_1_0_\d+\.wav/)).toBeInTheDocument(),
        { timeout: 5_000 },
      );
      // …and the once-per-track auto-fit fired exactly once (one toast, one
      // extraction — the mount effect is StrictMode-double-invoked).
      await waitFor(() => expect(screen.getAllByText(AUDIO_FIT_TOAST)).toHaveLength(1), { timeout: 5_000 });
      expect(spy.mock.calls.filter(([method]) => method === "timeline.extractAudio")).toHaveLength(1);
      // …without any probe round trip: `knownDurationSec` short-circuits all
      // three tiers of the length resolution.
      expect(spy).not.toHaveBeenCalledWith("fs.probeAudioDuration", expect.anything());
      expect(spy).not.toHaveBeenCalledWith("fs.probeMediaInfo", expect.anything());
    },
    20_000,
  );

  // --- 台帳§1-15 W4: 🎬 referenceVideoChain (right-click -> Chained's reference) --
  //
  // The Chain-targeted twin of #2. What only an integration test can prove is
  // the chain of four hand-offs the unit tests each see one end of: the menu
  // event routes to the CHAINED tab (not Create, where #2 goes), the selected
  // video's path reaches the REFERENCE upload channel (not the source-video
  // one), the accordion W3 collapsed that slot into is opened by the mount-time
  // `useLayoutEffect` so the material is visible where it landed, and the
  // upload carries the slot's `max_frames` cap.

  /** The Chained tab's reference accordion `<details>`, found through its
   * summary. Scoped to the visible tabpanel — Create carries an accordion with
   * the identical heading, and every tab is mounted at once. */
  function referenceAccordion(): HTMLDetailsElement {
    const summary = within(panel()).getByText(/^reference video \(ic-lora\)$/i);
    const details = summary.closest("details");
    expect(details).not.toBeNull();
    return details as HTMLDetailsElement;
  }

  it(
    "🎬 referenceVideoChain routes to Chained, uploads to the reference slot, and opens its accordion",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0 });
      const spy = vi.spyOn(bridge, "request");
      render(<AppShell nativeBridge={bridge} />);

      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
          action: "referenceVideoChain",
          selection: selectionWith(512, 320),
        });
      });

      // Unlike #2 (which stays on Create), this one lands on Chained.
      await waitFor(
        () => expect(screen.getByRole("tab", { name: /^chained$/i })).toHaveAttribute("aria-selected", "true"),
        { timeout: 5_000 },
      );

      // The selected video goes up as a VIDEO upload carrying the reference
      // slot's standing cap. `selectionWith` reports no playback position, so
      // `decideSourceTrim` declines and no trim keys ride along — the cap is the
      // whole query, exactly as for a manual 📁 attach.
      await waitFor(
        () => {
          expect(spy).toHaveBeenCalledWith("backend.uploadFile", {
            kind: "video",
            filePath: "C:\\v\\a.mp4",
            query: { max_frames: "11544" },
          });
        },
        { timeout: 5_000 },
      );

      // It landed in the REFERENCE card (the source card would show it too, so
      // the accordion scope is what distinguishes them)…
      await waitFor(
        () => expect(within(referenceAccordion()).getByText("a.mp4")).toBeInTheDocument(),
        { timeout: 5_000 },
      );
      // …and that accordion was opened on mount, so the material is not hidden
      // behind a collapsed summary. The audio one beside it stays shut.
      expect(referenceAccordion().open).toBe(true);
      const audioSummary = within(panel()).getByText(/^audio to video \(a2v\)$/i);
      expect((audioSummary.closest("details") as HTMLDetailsElement).open).toBe(false);
    },
    20_000,
  );

  // --- Replace-insert E2E: ✨ -> Generate -> 完了 -> 🎞 replaces the marker ------

  it(
    "✨ reserve -> Generate -> complete -> 🎞 replaces the job's marker in place (mode replaced, marker gone)",
    async () => {
      // The full place-and-replace loop, end to end through the real app UI. This
      // one must run on a SINGLE bridge: the job ledger / JobCard I/O go through
      // the app-wide singleton mock (the injected `nativeBridge` prop only wires
      // the menu-routing seam + direct timeline calls, not the ledger's apiClient),
      // so we render AppShell WITHOUT an injected bridge (everything -> singleton)
      // and drive the ✨ menu event + assertions against that same singleton. A ✨
      // reservation binds to the real job on Generate; once the job completes, the
      // card's 🎞 insert must REPLACE the job's provisional marker in place
      // (`timeline.insertMediaForJob` mode "replaced") — the marker disappears from
      // the timeline table and the reservation seat is freed.
      resetProvisionalReservation();
      const bridge = singletonBridge as unknown as MockBridge;
      const spy = vi.spyOn(bridge, "request");
      const user = userEvent.setup();
      render(<AppShell />);

      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });
      await waitFor(() => expect(getReservationPhase()).toBe("idle"), { timeout: 5_000 });

      // ✨ reserves a provisional at the cursor (seat -> reserved).
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
          action: "textToVideoHere",
          selection: layerSelection(0, 0),
        });
      });
      await waitFor(() => expect(getReservationPhase()).toBe("reserved"), { timeout: 5_000 });

      // Prompt + smallest preset, then Generate. The reservation binds to the real
      // job id (seat -> generating), so its marker is now keyed by that job id.
      await user.type(promptBox(), "a cat riding a skateboard");
      const presetSelect = await within(panel()).findByLabelText(/presets/i, {}, { timeout: 5_000 });
      await user.selectOptions(presetSelect, "smoke_test");
      await user.click(screen.getByRole("button", { name: /^generate$/i }));

      // The job runs to completion and its card exposes the 🎞 Insert button.
      const insertButton = await screen.findByRole("button", { name: /^insert$/i }, { timeout: 20_000 });
      await user.click(insertButton);
      await screen.findByRole("button", { name: /^inserted$/i }, { timeout: 10_000 });

      // The 🎞 went through the replace-insert RPC, and it REPLACED (not appended).
      const insertIdx = spy.mock.calls.findIndex((c) => c[0] === "timeline.insertMediaForJob");
      expect(insertIdx).toBeGreaterThanOrEqual(0);
      const jobId = (spy.mock.calls[insertIdx]![1] as { jobId: string }).jobId;
      expect(await spy.mock.results[insertIdx]!.value).toMatchObject({ mode: "replaced" });

      // The marker is gone from the timeline table (the video took its slot), and
      // the reservation seat is freed.
      const after = await bridge.request("timeline.scanProvisionals", {});
      expect(after.orphans.map((o) => o.jobId)).not.toContain(jobId);
      expect(getReservationPhase()).toBe("idle");
    },
    40_000,
  );

  // --- W8: right-click DURATION decision engine ------------------------------

  it(
    "#4 imageToVideo seeds DURATION to the SMART per-resolution ceiling when acceleration is all-on (1280x768 -> 345, not the legacy 273)",
    async () => {
      // Post-review fix A-1 (2026-08-31): end-to-end wiring check for
      // `shell/comfortTable.ts`'s `resolveComfortRow`/`comfortFramesForBudget`
      // reaching the right-click DURATION seed through
      // `AppShell`/`resolvePrefillSeed`. All five Acceleration toggles on ->
      // the served `ltx` 4bit row matches (the mock `GET /models` names the
      // active transformer 4bit, §1-31) -> the comfort budget widens from the
      // legacy table's 273 (nearest-area lookup at 1280x768) to the smart
      // per-resolution ceiling's 345 (comfortFramesForBudget(1280, 768, 42840,
      // ...) — same anchor `shell/comfortDisplayTable.test.ts` pins).
      resetProvisionalReservation();
      pinAllOnAcceleration();
      const bridge = createMockBridge({ delayMs: 0 });
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "imageToVideo", selection: imageSelectionSized(1280, 768) });
      });
      // The form starts at these very values, so wait for the receipt note: it
      // is shown by the same handler right after the seed is applied.
      await screen.findByText(/loaded from a right-click: a\.png/i, undefined, { timeout: 5_000 });

      await waitFor(
        () => {
          expect(within(panel()).getAllByDisplayValue("1280").length).toBeGreaterThan(0);
          expect(
            (within(panel()).getByRole("slider", { name: /duration/i }) as HTMLInputElement).value,
          ).toBe("345");
        },
        { timeout: 5_000 },
      );
    },
    15_000,
  );

  it(
    "#9 ✨ live-sets DURATION to the published resolution's comfort ceiling and reserves the same length (no remount)",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0 });
      const requestSpy = vi.spyOn(bridge, "request");
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      // Edit width to 512 (published resolution 512x768 -> nearest-area comfort
      // ceiling is the "small" 960x576 bucket, 481 — see DEVLOG.md §41.1a).
      const widthInput = within(panel()).getByRole("slider", { name: /width/i }) as HTMLInputElement;
      fireEvent.change(widthInput, { target: { value: "512" } });
      expect(widthInput.value).toBe("512");
      // DURATION starts at the config default (345).
      expect((within(panel()).getByRole("slider", { name: /duration/i }) as HTMLInputElement).value).toBe("345");

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "textToVideoHere", selection: layerSelection(4, 360) });
      });

      // DURATION is live-set to 481 (512x768's ceiling), with no remount — the
      // edited width survives.
      await waitFor(
        () => {
          expect(
            (within(panel()).getByRole("slider", { name: /duration/i }) as HTMLInputElement).value,
          ).toBe("481");
        },
        { timeout: 5_000 },
      );
      expect((within(panel()).getByRole("slider", { name: /width/i }) as HTMLInputElement).value).toBe("512");

      // The provisional reservation uses the SAME length (481), not the old 345.
      await waitFor(
        () => {
          expect(requestSpy).toHaveBeenCalledWith(
            "timeline.insertProvisional",
            expect.objectContaining({ placement: "C", cursorLayer: 4, cursorFrame: 360, numFrames: 481 }),
          );
        },
        { timeout: 5_000 },
      );
    },
    15_000,
  );

  // --- W8 (owner requirement 2026-07-21 #1): the provisional reservation for a
  // MATERIAL item is placed at the DURATION-engine length from the outset (via
  // the shared `resolvePrefillSeed`), NOT the config default — so its ribbon
  // matches the prefilled form the instant it appears. ----------------------

  it(
    "#4 imageToVideo reserves the provisional at the comfort-ceiling DURATION (512x320 -> numFrames 481, not the 273 ceiling at the default resolution)",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0 });
      const spy = vi.spyOn(bridge, "request");
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "imageToVideo", selection: imageSelectionSized(512, 320) });
      });

      await waitFor(
        () => {
          expect(spy).toHaveBeenCalledWith(
            "timeline.insertProvisional",
            expect.objectContaining({ placement: "A", numFrames: 481 }),
          );
        },
        { timeout: 5_000 },
      );
    },
    15_000,
  );

  // --- 台帳 §1-114: the opposite source slot survives because nothing remounts ---
  //
  // W5 used to CARRY the opposite slot across a #2/#7 remount. Since §1-114 the
  // material items arrive live, so there is nothing to carry: the other slot is
  // simply never touched.

  // The mode badges (`.mode-badge`) are the cleanest live signal of which source
  // slots are populated: "IC-LoRA" appears while a reference video is attached,
  // "A2V" while a source audio is.
  const modeBadges = () => Array.from(panel().querySelectorAll(".mode-badge")).map((el) => el.textContent);
  const uploadsOfKind = (spy: ReturnType<typeof vi.spyOn>, kind: string) =>
    spy.mock.calls.filter(
      (c: unknown[]) => c[0] === "backend.uploadFile" && (c[1] as { kind?: string } | undefined)?.kind === kind,
    );

  it(
    "#7 audioToVideo leaves the existing IC-LoRA reference video in place and keeps the 128 grid (§1-114, no remount)",
    async () => {
      resetProvisionalReservation();
      pinMaterialPolicies();
      const bridge = createMockBridge({ delayMs: 0 });
      const spy = vi.spyOn(bridge, "request");
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      // First fill the IC-LoRA reference slot via a #2 route (the badge shows
      // once the upload is ready — IC-LoRA mode follows the live id).
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "referenceVideo", selection: selectionWith(1000, 700) });
      });
      await waitFor(() => expect(modeBadges()).toContain("IC-LoRA"), { timeout: 5_000 });
      expect(uploadsOfKind(spy, "video")).toHaveLength(1);

      // Now #7 audio-to-video: only the source-audio slot (and the seed) changes.
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "audioToVideo", selection: audioSelection() });
      });

      // The new audio loads (A2V badge) AND the reference video is still there
      // (IC-LoRA badge still present).
      await waitFor(
        () => expect(modeBadges()).toEqual(expect.arrayContaining(["IC-LoRA", "A2V"])),
        { timeout: 5_000 },
      );

      // The reference video was NOT re-uploaded; only the new audio uploaded.
      expect(uploadsOfKind(spy, "video")).toHaveLength(1);
      expect(spy).toHaveBeenCalledWith(
        "backend.uploadFile",
        expect.objectContaining({ kind: "audio", filePath: expect.stringContaining("extract_2_10_") }),
      );

      // The attached reference video keeps the form on the 128 grid: #7's seed
      // goes through the live setters, which round on that grid, so Generate is
      // never blocked as `dimensionsOffGrid`.
      const widthInput = within(panel()).getByRole("slider", { name: /width/i }) as HTMLInputElement;
      expect(Number(widthInput.value) % 128).toBe(0);
    },
    20_000,
  );

  // --- 素材（末尾）系統E: 末尾合わせの予約 ----------------------------------
  //
  // The result ENDS with the material, so the provisional has to start
  // `出力長 − 凍結分` frames BEFORE it. Native knows no such placement, so
  // `AppShell` Step 8 computes the shift and `placementParams` maps "E" onto
  // native's "B" — which is why the assertion below is about "B" plus a
  // SHIFTED `materialFrameStart`, not about an "E" ever reaching the wire.
  it(
    "endWithThis reserves TAIL-ALIGNED: placement B on the wire, with the start shifted back off the material",
    async () => {
      resetProvisionalReservation();
      const bridge = createMockBridge({ delayMs: 0 });
      const spy = vi.spyOn(bridge, "request");
      render(<AppShell nativeBridge={bridge} />);
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });
      await waitFor(() => expect(getReservationPhase()).toBe("idle"));

      // A 10-second 1280x720 video sitting at frames 600..720 of a 24fps project.
      const selection = videoSelectionSized(1280, 720, 10, 24, 1);
      const material = { ...selection.selected[0]!, layer: 1, frameStart: 600, frameEnd: 720 };
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
          action: "endWithThis",
          selection: { ...selection, selected: [material], rangeStart: 600, rangeEnd: 720 },
        });
      });

      await waitFor(
        () => expect(spy).toHaveBeenCalledWith("timeline.insertProvisional", expect.anything()),
        { timeout: 5_000 },
      );
      const call = spy.mock.calls.find(([method]) => method === "timeline.insertProvisional")!;
      const params = call[1] as {
        placement: string;
        materialLayer: number;
        materialFrameStart: number;
        numFrames: number;
        genFps: number;
      };

      // "E" is a WebUI-only系統 — it must never reach native.
      expect(params.placement).toBe("B");
      // 窓内モード: the reserved LENGTH is the clip length itself — the material
      // is frozen into the last 8 frames of it, never appended after it — and
      // the seed is rounded down to one stage-2 window (169).
      expect(params.numFrames).toBe(END_SOURCE_SEED_MAX_FRAMES);
      expect(END_SOURCE_SEED_MAX_FRAMES).toBe(169);
      // The material's own start is 600; the provisional starts EARLIER, by the
      // part that does NOT overlap the material, converted to project frames.
      // Both rates are 24 here, so the shift is `numFrames − 9` exactly — the
      // extra 1 is the causal VAE's keyframe primer (材料の2〜9フレーム目が
      // 錨8fに重なるため、素材の1フレーム目はさらに1フレーム手前にある).
      expect(params.materialFrameStart).toBe(
        600 - (params.numFrames - (END_SOURCE_CONTEXT_FRAMES + 1)),
      );
      expect(params.materialFrameStart).toBeLessThan(600);
      expect(params.materialLayer).toBe(1);
      await waitFor(() => expect(getReservationPhase()).toBe("reserved"));
    },
    20_000,
  );
});
