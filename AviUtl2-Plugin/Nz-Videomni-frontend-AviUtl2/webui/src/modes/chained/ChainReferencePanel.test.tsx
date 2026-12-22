import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { NativeBridge } from "../../bridge";
import { createMockBridge } from "../../bridge/mockBridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { en } from "../../i18n/strings";
import { OUTPAINT_LORA_NAME } from "../../lora/controlLoras";
import { FALLBACK_APP_CONFIG } from "../single/defaultConfig";
import { ChainReferencePanel } from "./ChainReferencePanel";
import { useChainForm } from "./useChainForm";
import type { UseChainFormResult } from "./useChainForm";

/**
 * §1-15 (clip-wise IC-LoRA reference), plan F3: Chain's own reference-video
 * card. Same two-harness recipe as `ChainAudioPanel.test.tsx`: the default
 * harness drives the REAL `useChainForm` behind the real panel through the
 * mock bridge (attach/drop/clear/pick, the control-LoRA select, the two
 * opt-in strength sliders); the note-priority matrix spreads a handful of
 * overrides over the same real hook result, since driving a V2V conflict or a
 * failed probe through the real hook would make the SETUP — not the
 * assertion — the thing under test.
 */

const CONTROL_NAMES = new Set(["canny-control", "pose-control"]);

function Harness({
  nativeBridge,
  overrides,
  disabled = false,
  controlLoraNames = CONTROL_NAMES,
}: {
  nativeBridge: NativeBridge;
  overrides?: Partial<UseChainFormResult>;
  disabled?: boolean;
  controlLoraNames?: ReadonlySet<string>;
}) {
  const form = useChainForm(FALLBACK_APP_CONFIG, "a cat riding a skateboard", {
    nativeBridge,
    controlLoraNames,
  });
  return (
    <LanguageProvider>
      <ChainReferencePanel form={{ ...form, ...overrides }} disabled={disabled} nativeBridge={nativeBridge} />
    </LanguageProvider>
  );
}

const t = en.chained.referenceVideo;

describe("ChainReferencePanel (§1-15 参照動画)", () => {
  describe("the control-LoRA select and its strength slider", () => {
    it("excludes in-outpainting from the dropdown even when the form reports it as a control LoRA", () => {
      // Docs/PENDING_TASKS_CLOSED.md §3-70 (filed as §1-13 at the time), T2
      // (2026-08-11): `in-outpainting` has its own dedicated place —
      // the Edit tab's Outpainting panel — so Chain's own dropdown must never
      // offer it, even though `form.controlLoraNames` (unfiltered, per
      // `lora/controlLoras.ts`'s doc comment) legitimately contains it.
      const nativeBridge = createMockBridge({ delayMs: 0 });
      render(
        <Harness
          nativeBridge={nativeBridge}
          controlLoraNames={new Set(["canny-control", OUTPAINT_LORA_NAME, "pose-control"])}
        />,
      );

      const select = screen.getByRole("combobox") as HTMLSelectElement;
      const optionLabels = Array.from(select.options).map((o) => o.textContent);
      expect(optionLabels).toEqual([t.controlLoraNoneOption, "canny-control", "pose-control"]);
      expect(optionLabels).not.toContain(OUTPAINT_LORA_NAME);
    });
  });
});
