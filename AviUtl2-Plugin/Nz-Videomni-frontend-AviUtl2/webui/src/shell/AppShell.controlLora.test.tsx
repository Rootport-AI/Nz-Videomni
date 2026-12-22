import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { createMockBridge } from "../bridge/mockBridge";
import { AppShell } from "./AppShell";

// IC-LoRA UI redesign (2026-07-17, 第5波): integration coverage for the part
// of the redesign that can only be observed at the `AppShell` level — the
// auto-migration effect that moves a hand-typed `<lora:name:strength>` control
// tag into the panel. Unit-level coverage for the pure merge/gate logic lives
// in `lora/controlLoras.test.ts` / `modes/single/useGenerationForm.test.ts` /
// `modes/chained/useChainForm.test.ts`.
//
// The mock bridge's default `GET /loras` fixture (`bridge/mockBridge.ts`)
// already includes `kind: "control"` entries, so no fixture override is needed
// here.

async function renderAppAndWaitForCreate() {
  const bridge = createMockBridge({ delayMs: 0 });
  render(<AppShell nativeBridge={bridge} />);
  await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });
  return bridge;
}

/** Opens the "Reference video (IC-LoRA)" `<details>` accordion — its content
 * (the dropdown, the strength slider, the warnings) isn't exposed to
 * role-based queries while collapsed, same as any real browser.
 *
 * Y1: scoped to the accordion `<summary>` specifically — once a control LoRA is
 * selected the form is in IC-LoRA mode, so the Batch section also renders a "A
 * reference video (IC-LoRA) is active…" `<p>` banner that otherwise matches the
 * same text (a plain `getByText` then finds two elements).
 *
 * W3 (2026-08-11): Chain's own reference-video accordion now uses the exact
 * same summary wording (`chained.referenceVideo.heading`, deliberately
 * matched to Single's), and every screen is always mounted
 * (`App.test.tsx`'s doc comment) — so a bare `screen.getByText` would find
 * TWO `<summary>`s once Chain exists in the tree. Scoped to
 * `getByRole("tabpanel")`, which (per that same convention) returns only the
 * single *visible* panel — Single's, since every call site here runs while
 * that tab is active. */
async function openReferenceVideoAccordion(user: ReturnType<typeof userEvent.setup>) {
  const panel = screen.getByRole("tabpanel");
  await user.click(within(panel).getByText(/reference video \(ic-lora\)/i, { selector: "summary" }));
}

describe("AppShell — IC-LoRA control-LoRA panel (第5波)", () => {
  it(
    "a hand-typed control-LoRA tag auto-migrates into the panel, strips the tag from the prompt, and toasts",
    async () => {
      const user = userEvent.setup();
      await renderAppAndWaitForCreate();

      const promptBox = screen.getByPlaceholderText(/describe the video/i);
      // Only the closing `>` is typed: that keystroke is what completes the tag.
      fireEvent.change(promptBox, { target: { value: "a cat <lora:canny-control:0.8" } });
      await user.type(promptBox, ">");

      await screen.findByText(/moved the.*canny-control.*panel above/i, {}, { timeout: 5_000 });

      expect((promptBox as HTMLTextAreaElement).value).toBe("a cat");

      await openReferenceVideoAccordion(user);
      const select = await screen.findByRole("combobox", { name: /^control lora$/i });
      expect((select as HTMLSelectElement).value).toBe("canny-control");
      const slider = await screen.findByRole("slider", { name: /control lora strength/i });
      expect((slider as HTMLInputElement).valueAsNumber).toBeCloseTo(0.8);
    },
    15_000,
  );
});
