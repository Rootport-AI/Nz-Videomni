import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type { NativeBridge } from "../../bridge";
import { createMockBridge } from "../../bridge/mockBridge";
import type { MockBridgeOptions } from "../../bridge/mockBridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { en } from "../../i18n/strings";
import { FALLBACK_APP_CONFIG } from "../single/defaultConfig";
import { ChainAudioPanel } from "./ChainAudioPanel";
import { useChainForm } from "./useChainForm";
import type { UseChainFormResult } from "./useChainForm";

/**
 * §1-16 長尺A2V: Chain's own audio card — the REAL `useChainForm` behind the
 * real panel, driven through the mock bridge.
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
      <ChainAudioPanel form={{ ...form, ...overrides }} disabled={disabled} nativeBridge={nativeBridge} />
    </LanguageProvider>
  );
}

const t = en.chained.sourceAudio;

function setup(options: MockBridgeOptions = {}, overrides?: Partial<UseChainFormResult>) {
  const nativeBridge = createMockBridge({ delayMs: 0, ...options });
  const view = render(
    <Harness nativeBridge={nativeBridge} {...(overrides ? { overrides } : {})} />,
  );
  return { ...view, nativeBridge };
}

describe("ChainAudioPanel (§1-16 長尺A2V)", () => {
  describe("the three attach states", () => {
    it("📁 asks the native dialog for audio OR video, and uploads the pick as audio", async () => {
      const user = userEvent.setup();
      const { nativeBridge } = setup({ pickFileName: "clip.mov", probeMediaInfoDurationSec: 8 });
      const spy = vi.spyOn(nativeBridge, "request");

      await user.click(screen.getByRole("button", { name: t.chooseButton }));

      await waitFor(() => expect(screen.getByText("clip.mov")).toBeInTheDocument());
      expect(spy).toHaveBeenCalledWith("ui.pickFile", { kind: "audioOrVideo" });
      expect(spy).toHaveBeenCalledWith("backend.uploadFile", expect.objectContaining({ kind: "audio" }));
    });
  });
});
