import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactElement } from "react";
import { describe, expect, it, vi } from "vitest";
import { LanguageProvider } from "../i18n/LanguageContext";
import { LoraChips } from "./LoraChips";

/** `LoraChips` calls `useStrings()` (M7b) — every render needs a
 * `LanguageProvider` ancestor. */
function renderWithLanguage(ui: ReactElement) {
  return render(<LanguageProvider>{ui}</LanguageProvider>);
}

describe("LoraChips", () => {
  describe("audio strength badge + mute toggle", () => {
    it("clicking the toggle on an audible (undefined) tag sets audio_strength to 0", async () => {
      const user = userEvent.setup();
      const onChange = vi.fn();
      renderWithLanguage(<LoraChips prompt="<lora:X:0.8> a cat" onChange={onChange} />);

      await user.click(screen.getByRole("button", { name: /mute x audio/i }));

      expect(onChange).toHaveBeenCalledWith("<lora:X:0.8:0.0> a cat");
    });

    it("clicking the toggle on a muted tag removes the audio strength, so it follows the video again", async () => {
      const user = userEvent.setup();
      const onChange = vi.fn();
      renderWithLanguage(<LoraChips prompt="<lora:X:0.8:0.0> a cat" onChange={onChange} />);

      await user.click(screen.getByRole("button", { name: /unmute x audio/i }));

      expect(onChange).toHaveBeenCalledWith("<lora:X:0.8> a cat");
    });

    it("adjusting strength via +/- preserves an existing audio badge", async () => {
      const user = userEvent.setup();
      const onChange = vi.fn();
      renderWithLanguage(<LoraChips prompt="<lora:X:0.8:0.3> a cat" onChange={onChange} />);

      await user.click(screen.getByRole("button", { name: /increase x strength/i }));

      expect(onChange).toHaveBeenCalledWith("<lora:X:0.9:0.3> a cat");
    });
  });
});
