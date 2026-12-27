import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { createMockBridge } from "./bridge/mockBridge";
import { TIMELINE_MENU_INVOKED_EVENT } from "./bridge";
import type { MockBridgeOptions, ResultOf } from "./bridge";
import type { PrefillResolutionPolicy } from "./shell/PrefillPolicyContext";
import { AppShell } from "./shell/AppShell";
import {
  PREFILL_SIZE_POLICY_STORAGE_KEY,
  PREFILL_FPS_POLICY_STORAGE_KEY,
} from "./shell/PrefillPolicyContext";
import { resetProvisionalReservation } from "./timeline/provisionalReservation";
import { resetChainLiveCommands } from "./timeline/chainLiveCommands";
import { resetCreateLiveCommands } from "./timeline/createLiveCommands";
import { ACCELERATION_STORAGE_KEY } from "./shell/accelerationSettings";

// W1 integration coverage: the right-click prefill SIZE and FPS policies are now
// two independent axes (Settings → PrefillPolicyContext), each persisted under
// its own localStorage key that `PrefillPolicyProvider` reads on mount — so each
// test writes the key(s) it needs BEFORE rendering `AppShell`. Only the
// right-click prefill's initial values change; the routing/reservation machinery
// is unchanged (covered by App.prefill.test.tsx).
//
// §3-13 (2026-09-01): the fps axis's `material` is live again and now reads the
// selected object's OWN framerate (contract v11 `mediaFps`), so the cases that
// used to assert X1's coercion to `project` assert the material's snapped fps
// instead — the mock-side verification of the whole native→bridge→prefill path.

function selectionWith(
  mediaWidth: number,
  mediaHeight: number,
  rate = 30,
  scale = 1,
  effectName = "動画ファイル",
  filePath = "C:\\v\\a.mp4",
  // §3-13 (contract v11): the object's OWN probed framerate, RAW as native
  // reports it. Omitted by default so every pre-existing case keeps the
  // "native told us nothing" shape it was written against.
  mediaFps?: number,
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
        effectName,
        filePath,
        objectName: "a",
        textContent: null,
        mediaWidth,
        mediaHeight,
        mediaDurationSec: 0,
        ...(mediaFps !== undefined ? { mediaFps } : {}),
      },
    ],
    cursorFrame: 0,
    cursorLayer: 1,
    rate,
    scale,
    sampleRate: 44100,
  };
}

function imageSel(
  mediaWidth: number,
  mediaHeight: number,
  rate = 30,
  scale = 1,
  mediaFps?: number,
): ResultOf<"timeline.getSelection"> {
  return selectionWith(mediaWidth, mediaHeight, rate, scale, "画像ファイル", "C:\\i\\a.png", mediaFps);
}

const panel = () => screen.getByRole("tabpanel");
const fpsInput = () => within(panel()).getByRole("spinbutton", { name: /fps/i }) as HTMLInputElement;

function setSizePolicy(policy: PrefillResolutionPolicy): void {
  window.localStorage.setItem(PREFILL_SIZE_POLICY_STORAGE_KEY, policy);
}
function setFpsPolicy(policy: PrefillResolutionPolicy): void {
  window.localStorage.setItem(PREFILL_FPS_POLICY_STORAGE_KEY, policy);
}

async function renderReady(options: MockBridgeOptions) {
  const bridge = createMockBridge(options);
  render(<AppShell nativeBridge={bridge} />);
  await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });
  return bridge;
}

describe("App / right-click prefill size & fps policies (W1)", () => {
  beforeEach(() => {
    resetProvisionalReservation();
    resetCreateLiveCommands();
    resetChainLiveCommands();
    window.localStorage.clear();
  });
  afterEach(() => {
    window.localStorage.clear();
  });

  // --- Create ---------------------------------------------------------------

  it(
    "default (nothing stored): size from the material, fps from the PROJECT (getEditInfo)",
    async () => {
      // No keys written -> size defaults to material, fps defaults to project.
      // editInfo fps (60) is distinct from the selection's own rate (30), so a
      // resulting fps of 60 proves the fps came from the project, not the material.
      const bridge = await renderReady({ delayMs: 0, editInfo: { width: 1024, height: 512, rate: 60, scale: 1 } });

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "imageToVideo", selection: imageSel(800, 600, 30, 1) });
      });

      // size from the material (800x600 -> 832x640); fps overwritten from the project (60).
      await waitFor(
        () => {
          expect(within(panel()).getAllByDisplayValue("832").length).toBeGreaterThan(0);
          expect(within(panel()).getAllByDisplayValue("640").length).toBeGreaterThan(0);
          expect(fpsInput().value).toBe("60");
        },
        { timeout: 5_000 },
      );
    },
    15_000,
  );

  it(
    "① size=panel × fps=panel (台帳 §1-114): the panel's current width/height/fps are kept, the material ignored",
    async () => {
      setSizePolicy("panel");
      setFpsPolicy("panel");
      const bridge = await renderReady({ delayMs: 0, editInfo: { width: 1024, height: 512, rate: 60, scale: 1 } });

      // Hand-set the panel to values no other candidate produces: 960x448 / 30
      // (material 832x640 / 29.97->30 is avoided by giving the material 25fps,
      // project 1024x512/60, config 1280x768/24).
      fireEvent.change(within(panel()).getByRole("slider", { name: /width/i }), { target: { value: "960" } });
      fireEvent.change(within(panel()).getByRole("slider", { name: /height/i }), { target: { value: "448" } });
      fireEvent.change(fpsInput(), { target: { value: "30" } });
      fireEvent.blur(fpsInput());
      expect(fpsInput().value).toBe("30");

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
          action: "imageToVideo",
          selection: imageSel(800, 600, 25, 1, 25),
        });
      });
      // The receipt note is shown by the same handler right after the seed is
      // applied, so once it is up the seed has landed.
      await screen.findByText(/loaded from a right-click: a\.png/i, undefined, { timeout: 5_000 });

      expect((within(panel()).getByRole("slider", { name: /width/i }) as HTMLInputElement).value).toBe("960");
      expect((within(panel()).getByRole("slider", { name: /height/i }) as HTMLInputElement).value).toBe("448");
      expect(fpsInput().value).toBe("30");
      expect(within(panel()).queryByDisplayValue("832")).not.toBeInTheDocument();
      expect(within(panel()).queryByDisplayValue("1024")).not.toBeInTheDocument();
    },
    15_000,
  );

  it(
    "③ material with a material whose resolution is unknown (audio): the panel's width/height stay, with no reason shown",
    async () => {
      const bridge = await renderReady({ delayMs: 0 });
      const slider = (name: RegExp) => within(panel()).getByRole("slider", { name }) as HTMLInputElement;
      fireEvent.change(slider(/width/i), { target: { value: "1152" } });
      fireEvent.change(slider(/height/i), { target: { value: "896" } });

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
          action: "audioToVideo",
          selection: selectionWith(0, 0, 30, 1, "音声ファイル", "C:\\a\\voice.wav"),
        });
      });
      // The fps axis's default (`project`, 30) shows that the seed has landed.
      await waitFor(() => expect(fpsInput().value).toBe("30"), { timeout: 5_000 });

      expect(slider(/width/i).value).toBe("1152");
      expect(slider(/height/i).value).toBe("896");
      expect(within(panel()).queryByText(/^set from the/i)).not.toBeInTheDocument();
    },
    15_000,
  );

  it(
    "② project: the reasons shown for the resolution become the project's once its size lands",
    async () => {
      setSizePolicy("project");
      const bridge = await renderReady({ delayMs: 0, editInfo: { width: 1000, height: 512, rate: 30, scale: 1 } });

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "imageToVideo", selection: imageSel(800, 600, 30, 1) });
      });

      expect(
        await screen.findByText(
          "Set from the project settings, 1000×512 / Rounded to a multiple of 64",
          undefined,
          { timeout: 5_000 },
        ),
      ).toBeInTheDocument();
    },
    15_000,
  );

  it(
    "② project runs once per right-click: a later hand edit is overwritten again only by the next right-click (台帳 §1-114)",
    async () => {
      setSizePolicy("project");
      setFpsPolicy("project");
      const bridge = await renderReady({ delayMs: 0, editInfo: { width: 1024, height: 512, rate: 60, scale: 1 } });
      const spy = vi.spyOn(bridge, "request");
      const editInfoCalls = () => spy.mock.calls.filter((call) => call[0] === "getEditInfo").length;
      const widthSlider = () => within(panel()).getByRole("slider", { name: /width/i }) as HTMLInputElement;

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "imageToVideo", selection: imageSel(800, 600, 30, 1) });
      });
      await waitFor(() => expect(widthSlider().value).toBe("1024"), { timeout: 5_000 });
      expect(editInfoCalls()).toBe(1);

      // A hand edit afterwards stays: nothing re-applies the project on its own.
      fireEvent.change(widthSlider(), { target: { value: "640" } });
      expect(widthSlider().value).toBe("640");

      // The next right-click runs the overwrite again (once).
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "imageToVideo", selection: imageSel(800, 600, 30, 1) });
      });
      await waitFor(() => expect(widthSlider().value).toBe("1024"), { timeout: 5_000 });
      expect(editInfoCalls()).toBe(2);
    },
    15_000,
  );

  it.each([768, 720])(
    "② size=project with acceleration all-on: DURATION is RE-derived at the project's own resolution, rounded up, using the SMART ceiling (1280x%i -> 1280x768 -> 345, not the legacy 273)",
    async (projectHeight) => {
      // Post-review fix A-1 (2026-08-31): `SingleScreen.tsx`'s size=project
      // overwrite must recompute the smart ceiling at the OVERWRITTEN
      // (project) width/height, not reuse whatever `resolvePrefillSeed`
      // resolved at the material's geometry — see the comment above
      // `smartCeiling` in that file. All five Acceleration toggles on selects
      // the served `ltx` row.
      setSizePolicy("project");
      setFpsPolicy("project");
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
      // The project's resolution (1280x768) differs from the material
      // (832x640) so the overwrite is observable, and is itself the
      // `spill_free_frames` legacy table's key with the widest gap to the
      // smart value (273 vs. 345 — the 2.3 4bit all-on line, since the mock
      // `GET /models` names the active transformer 4bit, §1-31).
      const bridge = await renderReady({
        delayMs: 0,
        editInfo: { width: 1280, height: projectHeight, rate: 24, scale: 1 },
      });

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "imageToVideo", selection: imageSel(800, 600, 30, 1) });
      });
      // The form starts at the project's very values, so wait for the receipt
      // note: it is shown by the same handler right after the seed is applied.
      await screen.findByText(/loaded from a right-click: a\.png/i, undefined, { timeout: 5_000 });

      await waitFor(
        () => {
          expect(within(panel()).getAllByDisplayValue("1280").length).toBeGreaterThan(0);
          expect(within(panel()).getAllByDisplayValue("768").length).toBeGreaterThan(0);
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
    "② project falls back to the material seed when getEditInfo fails",
    async () => {
      setSizePolicy("project");
      setFpsPolicy("project");
      const bridge = await renderReady({ delayMs: 0, failEditInfo: true });

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "imageToVideo", selection: imageSel(800, 600, 30, 1) });
      });

      // getEditInfo rejects -> the material-derived seed stays (832x640, fps 30).
      await waitFor(
        () => {
          expect(within(panel()).getAllByDisplayValue("832").length).toBeGreaterThan(0);
          expect(within(panel()).getAllByDisplayValue("640").length).toBeGreaterThan(0);
        },
        { timeout: 5_000 },
      );
      expect(fpsInput().value).toBe("30");
    },
    15_000,
  );

  // --- W1 axis crossings ----------------------------------------------------

  it(
    "crossing size=project × fps=material: size overwritten from getEditInfo, fps left at the material's own",
    async () => {
      setSizePolicy("project");
      setFpsPolicy("material");
      const bridge = await renderReady({ delayMs: 0, editInfo: { width: 1024, height: 512, rate: 60, scale: 1 } });

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, {
          action: "imageToVideo",
          selection: imageSel(800, 600, 25, 1, 29.97),
        });
      });

      // The axes split cleanly: size 1024x512 from getEditInfo, while the fps
      // stays the material's own 29.97 -> 30 — the `project` mount effect must
      // apply only ITS axis and leave the fps alone (not the project's 60).
      await waitFor(
        () => {
          expect(within(panel()).getAllByDisplayValue("1024").length).toBeGreaterThan(0);
          expect(within(panel()).getAllByDisplayValue("512").length).toBeGreaterThan(0);
          expect(fpsInput().value).toBe("30");
        },
        { timeout: 5_000 },
      );
    },
    15_000,
  );

  it(
    "② project (Chain): overwrites the common width/height/fps from getEditInfo",
    async () => {
      setSizePolicy("project");
      setFpsPolicy("project");
      const bridge = await renderReady({ delayMs: 0, editInfo: { width: 1024, height: 512, rate: 60, scale: 1 } });

      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "extendVideo", selection: selectionWith(800, 600, 30, 1) });
      });

      await waitFor(
        () => {
          expect(screen.getByRole("tab", { name: /^chained$/i })).toHaveAttribute("aria-selected", "true");
        },
        { timeout: 5_000 },
      );
      await waitFor(
        () => {
          expect(within(panel()).getAllByDisplayValue("1024").length).toBeGreaterThan(0);
          expect(within(panel()).getAllByDisplayValue("512").length).toBeGreaterThan(0);
          expect(fpsInput().value).toBe("60");
        },
        { timeout: 5_000 },
      );
    },
    15_000,
  );

  it.each([
    { width: 1024, height: 512, roundedHeight: 512, frames: "481" },
    { width: 1280, height: 720, roundedHeight: 768, frames: "273" },
  ])(
    "② project (an image for a clip): the project's size rounded up ($width×$height -> $width×$roundedHeight), and every clip's length follows that size, not the image's",
    async ({ width, height, roundedHeight, frames }) => {
      setSizePolicy("project");
      const bridge = await renderReady({ delayMs: 0, editInfo: { width, height, rate: 30, scale: 1 } });
      const lengths = () =>
        Array.from(panel().querySelectorAll(".clip-card")).map(
          (card) => card.querySelector<HTMLInputElement>("input[type='number']")!.value,
        );

      // At 3840x2160 the comfort ceiling is far below the one at either size.
      act(() => {
        bridge.emit(TIMELINE_MENU_INVOKED_EVENT, { action: "imageToClip2", selection: imageSel(3840, 2160, 30, 1) });
      });
      await screen.findByText("Added the image to Clip 2: a.png", undefined, { timeout: 5_000 });
      const slider = (name: RegExp) => within(panel()).getByRole("slider", { name }) as HTMLInputElement;
      expect(slider(/^width/i).value).toBe(String(width));
      expect(slider(/^height/i).value).toBe(String(roundedHeight));
      expect(fpsInput().value).toBe("30");
      expect(lengths()).toEqual([frames, frames]);
    },
    15_000,
  );
});
