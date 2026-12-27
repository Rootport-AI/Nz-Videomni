import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { ReactNode } from "react";
import { createMockBridge } from "../../bridge/mockBridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { en } from "../../i18n/strings";
import { JobsProvider } from "../../jobs/JobsContext";
import { ToastProvider } from "../../shell/ToastContext";
import { PREFILL_SIZE_POLICY_STORAGE_KEY, PrefillPolicyProvider } from "../../shell/PrefillPolicyContext";
import { ShowNoteProvider } from "../../shell/NoteArea";
import { holdAnswers, serveLargeSizeLimits } from "../../test/bridgeHelpers";
import type { GenerationPrefill } from "../../timeline/generationPrefill";
import { ChainedScreen } from "./ChainedScreen";

/**
 * §1-15 (clip-wise IC-LoRA reference), plan F5: the stage-1 comfort-budget
 * warning banner, which lives on the SCREEN rather than in
 * `ChainReferencePanel` itself because it needs the WHOLE form's resolution and
 * longest clip length, not just the panel's own state.
 */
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

const CONTROL_NAMES = new Set(["canny-control"]);
const DOWNSCALE_FACTORS = new Map([["canny-control", 2]]);

async function renderChain(
  options: Parameters<typeof createMockBridge>[0] = {},
  initialIntent?: GenerationPrefill,
  nativeBridge = createMockBridge({ delayMs: 0, ...options }),
) {
  const view = render(
    <Providers nativeBridge={nativeBridge}>
      <ChainedScreen
        prompt="a cat riding a skateboard"
        baseUrl={null}
        initialIntent={initialIntent}
        nativeBridge={nativeBridge}
        highlightedJobId={null}
        onJobSubmitted={() => {}}
        controlLoraNames={CONTROL_NAMES}
        referenceDownscaleFactors={DOWNSCALE_FACTORS}
      />
    </Providers>,
  );
  await screen.findByText(/^clip 1$/i, {}, { timeout: 5_000 });
  return { ...view, nativeBridge };
}

function attachReference(container: HTMLElement, fileName = "ref.mp4") {
  fireEvent.drop(container.querySelector(".chain-reference-section")!, {
    dataTransfer: { files: [new File([], fileName)] },
  });
}

/** Cranks the chain up to a size/length combination that lands comfortably
 * over the stage-1 budget with a reference attached: the mock config's own
 * maximum resolution (1920x1088 — `mockBridge.ts`'s `limits.max_width/
 * max_height`) and the longest a clip can be (481 frames,
 * `MAX_CLIP_NUM_FRAMES`). At `refScale=2` that's `30*17*61 + 15*8*61 =
 * 38,430` tokens against the 25,000 budget (`chainStage1Tokens`'s own
 * formula) — even the smaller deblur factor (`refScale=1`) would still clear
 * it, so this is a deliberately generous margin rather than a
 * knee-of-the-curve pin (that calibration lives in the backend's own
 * `tests/test_chain_math_reference.py`, plan G4).
 *
 * Driven by direct DOM queries rather than `getByRole`/`getByLabelText`:
 * `SizeFields`/`DurationField` wrap a RANGE and a NUMBER input in the SAME
 * `<label>`, so the accessible-name algorithm folds both inputs' live values
 * into every one of their names (e.g. "Width 1280") — there is no name string
 * stable enough to query by. */
function maximizeStage1Load(container: HTMLElement) {
  const sizeFields = container.querySelectorAll<HTMLElement>(".size-field-stack .field");
  const widthInput = sizeFields[0]!.querySelector<HTMLInputElement>('input[type="number"]')!;
  fireEvent.change(widthInput, { target: { value: "1920" } });
  const heightInput = sizeFields[1]!.querySelector<HTMLInputElement>('input[type="number"]')!;
  fireEvent.change(heightInput, { target: { value: "1088" } });

  const firstClipNumFramesInput = container.querySelector<HTMLInputElement>('.clip-card input[type="number"]')!;
  fireEvent.change(firstClipNumFramesInput, { target: { value: "481" } });
}

describe("ChainedScreen — §1-15 参照動画", () => {
  describe("the stage-1 comfort-budget banner", () => {
    it("appears once a reference is attached AND the chain is over the comfort budget — and never blocks Generate", async () => {
      const { container } = await renderChain({ probeMediaInfoWidth: 1280, probeMediaInfoHeight: 768 });

      attachReference(container);
      await screen.findByAltText(en.chained.referenceVideo.videoPlaceholderAlt);

      const user = userEvent.setup();
      await user.selectOptions(screen.getByRole("combobox", { name: en.chained.referenceVideo.controlLoraLabel }), "canny-control");

      maximizeStage1Load(container);

      expect(await screen.findByText(en.chained.referenceVideo.stage1OverBudgetWarning)).toBeInTheDocument();
      // Amber advisory, not the blocking red banner class.
      const banner = screen.getByText(en.chained.referenceVideo.stage1OverBudgetWarning);
      expect(banner).toHaveClass("warning-banner", "warning-banner-mild");
      // Non-blocking: Generate stays enabled (the reference is attached, a
      // control LoRA is selected, everything else about the default chain is
      // still valid).
      expect(screen.getByRole("button", { name: en.chained.generateButton })).toBeEnabled();
    });
  });

  describe("the project's size on a right-click", () => {
    afterEach(() => {
      vi.restoreAllMocks();
      window.localStorage.clear();
    });

    const prefill: GenerationPrefill = {
      intent: "reference-video-chain",
      targetMode: "chained",
      selection: {
        hasRange: true,
        rangeStart: 0,
        rangeEnd: 120,
        selected: [
          {
            layer: 1,
            frameStart: 0,
            frameEnd: 120,
            effectName: "動画ファイル",
            filePath: "C:\\v\\ref.mp4",
            objectName: "a",
            textContent: null,
            mediaWidth: 1280,
            mediaHeight: 768,
            mediaDurationSec: 4,
          },
        ],
        cursorFrame: 0,
        cursorLayer: 1,
        rate: 30,
        scale: 1,
        sampleRate: 44100,
      },
    };

    const size = (container: HTMLElement) =>
      Array.from(container.querySelectorAll<HTMLInputElement>('.size-field-stack .field input[type="number"]'))
        .slice(0, 2)
        .map((input) => input.value);

    it("sets clip 1's length for the rounded size, not the project's own", async () => {
      window.localStorage.setItem(PREFILL_SIZE_POLICY_STORAGE_KEY, "project");
      // The served table's nearest entry by area is 273 frames at 1920x790 and
      // 161 at 1920x896.
      const { container } = await renderChain({ editInfo: { width: 1920, height: 790 } }, prefill);

      await waitFor(() => expect(size(container)).toEqual(["1920", "896"]));
      expect(container.querySelector<HTMLInputElement>('.clip-card input[type="number"]')!.value).toBe("161");
    });

    it.each([
      { order: "the project's size first", methods: ["getEditInfo", "backend.uploadFile"] },
      { order: "the upload first", methods: ["backend.uploadFile", "getEditInfo"] },
    ])("rounds 1080 up to 1152, which Generate accepts ($order)", async ({ methods }) => {
      window.localStorage.setItem(PREFILL_SIZE_POLICY_STORAGE_KEY, "project");
      serveLargeSizeLimits();
      const nativeBridge = createMockBridge({ delayMs: 0, editInfo: { width: 1920, height: 1080 } });
      const { release } = holdAnswers(nativeBridge, methods);
      const { container } = await renderChain({}, prefill, nativeBridge);
      const landed: Record<string, () => Promise<unknown>> = {
        getEditInfo: () => waitFor(() => expect(size(container)[0]).toBe("1920")),
        "backend.uploadFile": () => screen.findByAltText(en.chained.referenceVideo.videoPlaceholderAlt),
      };

      for (const method of methods) {
        release(method);
        await landed[method]!();
      }

      expect(size(container)).toEqual(["1920", "1152"]);
      const user = userEvent.setup();
      await user.selectOptions(
        screen.getByRole("combobox", { name: en.chained.referenceVideo.controlLoraLabel }),
        "canny-control",
      );
      expect(screen.getByRole("button", { name: en.chained.generateButton })).toBeEnabled();
    });
  });
});
