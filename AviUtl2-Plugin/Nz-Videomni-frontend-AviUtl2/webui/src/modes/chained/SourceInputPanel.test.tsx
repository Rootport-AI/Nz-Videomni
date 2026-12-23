import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { NativeBridge } from "../../bridge";
import { createMockBridge } from "../../bridge/mockBridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { en, ja } from "../../i18n/strings";
import { resolveGenerationConstraints } from "../../shell/generationConstraints";
import type { GenerationConstraints } from "../../shell/generationConstraints";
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
  constraints,
}: {
  nativeBridge: NativeBridge;
  videoUnavailable?: boolean;
  constraints?: GenerationConstraints;
}) {
  const form = useChainForm(FALLBACK_APP_CONFIG, "a cat riding a skateboard", { nativeBridge, constraints });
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
      // attached), Clear only enables once the image is actually attached, so
      // this is the real "it worked" signal to wait on.
      await waitFor(() => expect(screen.getByRole("button", { name: /^clear$/i })).toBeEnabled());
      expect(screen.getByText(/^strength$/i)).toBeInTheDocument();
      expect(screen.queryByText(/context frames/i)).not.toBeInTheDocument();
    });
  });

  describe("the carried-over frames", () => {
    const H3 = {
      num_frames: { step: 17, offset: 5, min: 22, max: 481 },
      dimension_multiple: 32,
      frame_rate: { min: 24, max: 24 },
      sampling: null,
    };
    const radios = () => screen.queryAllByRole<HTMLInputElement>("radio");
    const radio = (frames: number) => radios().find((input) => input.value === String(frames))!;

    it("MiniMax H3: radios with nothing attached and with an image, grey while a video uploads", async () => {
      const mockBridge = createMockBridge({ delayMs: 0, holdUploads: true });
      const constraints = resolveGenerationConstraints({
        ...H3,
        chain: {
          overlap_frames: 22,
          source_video: { context_frames: { min: 22, max: 73, step: 17, default: 22 } },
        },
      });
      const { container } = render(<Harness nativeBridge={mockBridge} constraints={constraints} />);
      expect(screen.getByRole("radiogroup", { name: en.chained.sourceVideo.contextFramesLabel })).toBeInTheDocument();
      expect(radios().map((input) => input.value)).toEqual(["22", "39", "56", "73"]);
      expect(radio(22)).toBeChecked();
      expect(radio(39)).toHaveAccessibleName("39 frames (1.63s)");
      expect(ja.chained.framesReadout(39, 39 / 24)).toBe("39フレーム（1.63秒）");
      const drop = (fileName: string) =>
        fireEvent.drop(container.querySelector(".source-section")!, {
          dataTransfer: { files: [new File([], fileName)] },
        });

      drop("clip.mp4");
      await waitFor(() => expect(radio(39)).toBeDisabled());
      act(() => mockBridge.releaseUploads());
      await waitFor(() => expect(radio(39)).toBeEnabled());

      drop("photo.png");
      await screen.findByText(/photo\.png/);
      fireEvent.click(radio(39));
      expect(radio(39)).toBeChecked();
    });

    it("no radios on LTX, nor on a server that offers 22 only: there the bare number, with a video", async () => {
      const mockBridge = createMockBridge({ delayMs: 0 });
      const { unmount } = render(<Harness nativeBridge={mockBridge} />);
      expect(radios()).toHaveLength(0);
      unmount();
      const { container } = render(
        <Harness
          nativeBridge={mockBridge}
          constraints={resolveGenerationConstraints({ ...H3, chain: { overlap_frames: 22 } })}
        />,
      );
      expect(radios()).toHaveLength(0);
      expect(screen.queryByText(en.chained.sourceVideo.contextFramesLabel)).toBeNull();
      fireEvent.drop(container.querySelector(".source-section")!, {
        dataTransfer: { files: [new File([], "clip.mp4")] },
      });
      expect((await screen.findByText(en.chained.sourceVideo.contextFramesLabel)).parentElement).toHaveTextContent(/22$/);
      expect(radios()).toHaveLength(0);
      expect(screen.queryByRole("slider")).toBeNull();
    });
  });
});
