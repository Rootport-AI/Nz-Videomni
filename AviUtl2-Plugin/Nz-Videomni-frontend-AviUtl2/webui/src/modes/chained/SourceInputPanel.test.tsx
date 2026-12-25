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
  // Contract v7 (drag-and-drop): the card additionally
  // accepts a drop, routed through `useChainForm.attachSourceByPath`. Owner
  // redesign (2026-07-18): the drop target is now the whole `.source-section`
  // card itself (no wrapping `DropZone`), so every drop event below fires on
  // that root element rather than a `.drop-zone` child.
  describe("drag-and-drop (contract v7)", () => {
    it("takes a video only: a dropped image is refused with the video formats, and nothing attaches", async () => {
      const mockBridge = createMockBridge({ delayMs: 0 });
      const { container } = render(<Harness nativeBridge={mockBridge} />);
      const zone = container.querySelector(".source-section")!;

      fireEvent.drop(zone, { dataTransfer: { files: [new File([], "photo.png")] } });
      expect(await screen.findByText(en.dnd.unsupportedVideo)).toBeInTheDocument();
      expect(screen.getByRole("button", { name: en.chained.sourceInput.clearButton })).toBeDisabled();

      fireEvent.drop(zone, { dataTransfer: { files: [new File([], "clip.mp4")] } });
      await waitFor(() =>
        expect(screen.getByRole("button", { name: en.chained.sourceInput.clearButton })).toBeEnabled(),
      );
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

    it("MiniMax H3: radios with nothing attached, grey while a video uploads", async () => {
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
      expect(radio(39)).toHaveAccessibleName("39f(≈1.63s)");
      expect(ja.chained.framesReadout(39, 39 / 24)).toBe("39f(≒1.63s)");
      fireEvent.click(radio(39));
      expect(radio(39)).toBeChecked();

      fireEvent.drop(container.querySelector(".source-section")!, {
        dataTransfer: { files: [new File([], "clip.mp4")] },
      });
      await waitFor(() => expect(radio(39)).toBeDisabled());
      act(() => mockBridge.releaseUploads());
      await waitFor(() => expect(radio(39)).toBeEnabled());
      expect(radio(39)).toBeChecked();
    });

    it("LTX: a slider, usable once a video is in", async () => {
      const mockBridge = createMockBridge({ delayMs: 0 });
      const { container } = render(<Harness nativeBridge={mockBridge} />);
      expect(radios()).toHaveLength(0);
      expect(screen.getByRole("slider")).toBeDisabled();
      fireEvent.drop(container.querySelector(".source-section")!, {
        dataTransfer: { files: [new File([], "clip.mp4")] },
      });
      await waitFor(() => expect(screen.getByRole("slider")).toBeEnabled());
    });

    it("a server that offers 22 only: the bare number, nothing to choose", () => {
      render(
        <Harness
          nativeBridge={createMockBridge({ delayMs: 0 })}
          constraints={resolveGenerationConstraints({ ...H3, chain: { overlap_frames: 22 } })}
        />,
      );
      expect(screen.getByText(en.chained.sourceVideo.contextFramesLabel).parentElement).toHaveTextContent(/22$/);
      expect(radios()).toHaveLength(0);
      expect(screen.queryByRole("slider")).toBeNull();
    });
  });
});
