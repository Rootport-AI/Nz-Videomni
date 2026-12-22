import { fireEvent, render, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { NativeBridge } from "../../bridge";
import { createMockBridge } from "../../bridge/mockBridge";
import type { MockBridgeOptions } from "../../bridge/mockBridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { en } from "../../i18n/strings";
import { FALLBACK_APP_CONFIG } from "../single/defaultConfig";
import { ChainEndSourcePanel } from "./ChainEndSourcePanel";
import { useChainForm } from "./useChainForm";
import type { UseChainFormResult } from "./useChainForm";

/**
 * 素材（末尾）: the end-source card — the REAL `useChainForm` behind the real
 * panel, driven through the mock bridge.
 */
function Harness({
  nativeBridge,
  overrides,
  disabled = false,
}: {
  nativeBridge: NativeBridge;
  overrides?: Partial<UseChainFormResult>;
  disabled?: boolean;
}) {
  const form = useChainForm(FALLBACK_APP_CONFIG, "a cat riding a skateboard", { nativeBridge });
  return (
    <LanguageProvider>
      <ChainEndSourcePanel form={{ ...form, ...overrides }} disabled={disabled} nativeBridge={nativeBridge} />
    </LanguageProvider>
  );
}

const t = en.chained.endSource;

function setup(options: MockBridgeOptions = {}, overrides?: Partial<UseChainFormResult>) {
  const nativeBridge = createMockBridge({ delayMs: 0, ...options });
  const view = render(<Harness nativeBridge={nativeBridge} {...(overrides ? { overrides } : {})} />);
  return { ...view, nativeBridge };
}

/** Drops one file onto the card (the whole card is the drop target). */
function dropEndSource(container: HTMLElement, fileName: string) {
  fireEvent.drop(container.querySelector(".chain-end-source-section")!, {
    dataTransfer: { files: [new File([], fileName)] },
  });
}

function noteText(container: HTMLElement): string {
  return container.querySelector(".chain-end-source-note")!.textContent ?? "";
}

/** The strength slider — the only control this card has (バッチ1・2026-08-18).
 * Scoped to its own class rather than "any range input in the controls
 * column" so this stays pointed at the strength control specifically if a
 * future control is ever added alongside it. */
function strengthSlider(container: HTMLElement): HTMLInputElement | null {
  return container.querySelector<HTMLInputElement>(".chain-end-source-strength input[type=\"range\"]");
}

describe("ChainEndSourcePanel (素材（末尾）)", () => {
  describe("the attach states", () => {
    it("a dropped IMAGE shows the still-image warning; the strength slider is still there (unconditional)", async () => {
      const { container } = setup();

      dropEndSource(container, "tail.png");

      await waitFor(() => expect(noteText(container)).toBe(t.stillImageNote));
      // The exact owner-agreed sentence, not a paraphrase.
      expect(t.stillImageNote).toBe("The last 8 frames will be a still image.");
      expect(strengthSlider(container)).not.toBeNull();
    });
  });
});
