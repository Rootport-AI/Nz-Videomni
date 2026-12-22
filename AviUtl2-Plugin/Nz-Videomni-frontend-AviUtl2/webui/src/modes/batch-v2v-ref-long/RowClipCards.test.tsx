import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { NativeBridge } from "../../bridge";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { RowClipCards } from "./RowClipCards";
import { emptyRefs, makeForm } from "./fakeForm.testSupport";
import type { UseV2vRefLongFormResult } from "./types";

function fakeBridge(): NativeBridge {
  return { request: vi.fn().mockResolvedValue({ dataUrl: "data:image/png;base64,AA" }) } as unknown as NativeBridge;
}

function renderCards(form: UseV2vRefLongFormResult, rowIndex = 0) {
  return render(
    <LanguageProvider>
      <RowClipCards form={form} rowIndex={rowIndex} nativeBridge={fakeBridge()} />
    </LanguageProvider>,
  );
}

function card(clip: number): HTMLElement {
  return screen.getByTestId(`v2v-clip-card-${clip}`);
}

describe("RowClipCards", () => {
  it("the clip prompt and its add/replace mode go through the form", () => {
    const form = makeForm({
      clipCount: 2,
      clips: { "0:1": { promptMode: "replace", prompt: "rain", refs: emptyRefs() } },
    });
    renderCards(form);
    const second = within(card(1));
    expect(second.getByRole("textbox", { name: "Clip prompt" })).toHaveValue("rain");
    expect(second.getByRole("radio", { name: "Replace" })).toBeChecked();
    fireEvent.change(second.getByRole("textbox", { name: "Clip prompt" }), { target: { value: "snow" } });
    expect(form.setClipPrompt).toHaveBeenCalledWith(0, 1, "snow");
    fireEvent.click(second.getByRole("radio", { name: "Add" }));
    expect(form.setClipPromptMode).toHaveBeenCalledWith(0, 1, "add");
    expect(within(card(0)).getByRole("radio", { name: "Add" })).toBeChecked();
  });
});
