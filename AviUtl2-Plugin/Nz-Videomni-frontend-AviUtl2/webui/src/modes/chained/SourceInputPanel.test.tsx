import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { NativeBridge } from "../../bridge";
import { createMockBridge } from "../../bridge/mockBridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { FALLBACK_APP_CONFIG } from "../single/defaultConfig";
import { SourceInputPanel } from "./SourceInputPanel";
import { useChainForm } from "./useChainForm";

// `nativeBridge` is created once in each test body and threaded in as a prop
// (rather than inside `Harness`) so its identity — and the mock's internal
// state (upload gate, fs, etc.) — survives every re-render `useChainForm`
// triggers, instead of being rebuilt from scratch each time.
function Harness({
  nativeBridge,
  videoUnavailable = false,
}: {
  nativeBridge: NativeBridge;
  videoUnavailable?: boolean;
}) {
  const form = useChainForm(FALLBACK_APP_CONFIG, "a cat riding a skateboard", { nativeBridge });
  return (
    <LanguageProvider>
      {/* `nativeBridge` is threaded into the panel too (not just the form
          hook) so the drag-and-drop tests' `ui.resolveDroppedFiles` round
          trip goes through the SAME mock instance as everything else,
          instead of silently falling back to the (unrelated) default bridge
          singleton `useFileDrop` would otherwise pick up. */}
      <SourceInputPanel
        form={form}
        disabled={false}
        nativeBridge={nativeBridge}
        mediaSize={form.sourceMediaSize}
        videoUnavailable={videoUnavailable}
      />
    </LanguageProvider>
  );
}

describe("SourceInputPanel", () => {
  // Contract v7 (drag-and-drop): the same unified source input additionally
  // accepts a drop, routed through `useChainForm.attachSourceByPath`. Owner
  // redesign (2026-07-18): the drop target is now the whole `.source-section`
  // card itself (no wrapping `DropZone`), so every drop event below fires on
  // that root element rather than a `.drop-zone` child.
  describe("drag-and-drop (contract v7)", () => {
    it("dropping an image keeps scratch mode and shows the STRENGTH slider", async () => {
      const mockBridge = createMockBridge({ delayMs: 0 });
      const { container } = render(<Harness nativeBridge={mockBridge} />);
      const zone = container.querySelector(".source-section")!;

      fireEvent.drop(zone, { dataTransfer: { files: [new File([], "photo.png")] } });

      // Unlike the STRENGTH slider (also shown, disabled, before anything is
      // attached — see the unselected-state test above), Clear only enables
      // once the image is actually attached, so this is the real "it worked"
      // signal to wait on.
      await waitFor(() => expect(screen.getByRole("button", { name: /^clear$/i })).toBeEnabled());
      expect(screen.getByText(/^strength$/i)).toBeInTheDocument();
      expect(screen.queryByText(/context frames/i)).not.toBeInTheDocument();
    });
  });
});
