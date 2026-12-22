import { describe, expect, it } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import App from "./App";

// All three mode screens are always mounted now (only the active one is
// visible), so labels/text that exist on more than one screen — e.g. the
// "Presets" control on both Create and Chain — appear twice in the DOM.
// `getByRole("tabpanel")` returns the single *visible* panel (hidden subtrees
// are skipped by role queries), so `within(panel())` scopes such ambiguous
// text/label/display-value queries to the screen actually on screen.
const panel = () => screen.getByRole("tabpanel");

// jsdom has no `window.chrome.webview`, so `src/bridge/index.ts` selects the
// dev mock bridge automatically — these tests exercise the whole M2 Create
// screen wired to that mock end-to-end, on top of the unit-level tests in
// `src/bridge/`, `src/api/` and `src/modes/single/`.

describe("App / Create screen", () => {
  it(
    "preserves an edited Create form value across a tab switch to Chain and back (state-persistence acceptance)",
    async () => {
      // The whole point of always-mounting the mode screens: switching tabs no
      // longer unmounts (and resets) the form. Edit Create's width, bounce to
      // Chain and back, and the edit must still be there.
      const user = userEvent.setup();
      render(<App />);

      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      // The "Width" <label> wraps a range slider then a number input; the label
      // names the slider (first labelable descendant), so query it by role and
      // set a clean multiple of 64 in one deterministic change — both the
      // slider and its twin number input track the same form state.
      const widthInput = within(panel()).getByRole("slider", { name: /width/i }) as HTMLInputElement;
      fireEvent.change(widthInput, { target: { value: "832" } });
      expect(widthInput.value).toBe("832");

      await user.click(screen.getByRole("tab", { name: /^chained$/i }));
      await screen.findByRole("tab", { name: /^chained$/i });
      await user.click(screen.getByRole("tab", { name: /^single$/i }));
      await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });

      // Create was never unmounted, so the edited width survives.
      const widthAfter = within(panel()).getByRole("slider", { name: /width/i }) as HTMLInputElement;
      expect(widthAfter.value).toBe("832");
    },
    20_000,
  );
});
