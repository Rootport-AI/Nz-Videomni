import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import App from "./App";
import { bridge } from "./bridge";

// Create and Chain are both mounted at once now (only the active tab is
// visible), and they share one JobsContext, so the running job's
// `Clip x/y` badge renders in *both* ledgers. `getByRole("tabpanel")` returns
// the single visible panel; `within(panel())` scopes such duplicated text to
// the screen that's actually on screen.
const panel = () => screen.getByRole("tabpanel");

// M6 end-to-end coverage for the Chain screen, mirroring App.test.tsx's
// structure for Create: exercises the whole ChainedScreen wired to the dev
// mock bridge (`src/bridge/mockBridge.ts`), on top of the unit-level
// coverage in `src/modes/chained/*.test.ts`.

describe("App / Chain screen", () => {
  it(
    "runs a 2-clip from-scratch chain: prompt -> generate -> poll (clip/clip_count visible) -> completed -> insert",
    async () => {
      const requestSpy = vi.spyOn(bridge, "request");
      const user = userEvent.setup();
      render(<App />);

      const promptBox = await screen.findByPlaceholderText(/describe the video/i, {}, { timeout: 5_000 });
      fireEvent.change(promptBox, { target: { value: "a cat riding a skateboard, then a dog joins in" } });

      const chainedTab = await screen.findByRole("tab", { name: /^chained$/i }, { timeout: 5_000 });
      await user.click(chainedTab);

      // No source video attached => the auto-detected "scratch" mode, which
      // starts with the 2-clip minimum already satisfied, so Generate needs
      // nothing more than the prompt.
      const generateButton = await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });
      await waitFor(() => expect(generateButton).toBeEnabled());

      await user.click(generateButton);

      // The recorded request rather than the "Generating…" label, which is only
      // on screen until the job settles.
      await waitFor(() =>
        expect(
          requestSpy.mock.calls.some(
            (c) => c[0] === "backend.request" && (c[1] as { path?: string }).path === "/api/v1/generate/chain",
          ),
        ).toBe(true),
      );

      // The clip/clip_count badge (Docs/API_REFERENCE.md §6 `clip`/
      // `clip_count`) should surface on the ledger's `JobCard` while running,
      // before the job completes.
      await waitFor(
        () => {
          // Scoped to the visible Chain panel: the same job's badge also
          // renders in the hidden Create ledger (shared JobsContext).
          expect(within(panel()).getByText(/Clip \d\/\d/)).toBeInTheDocument();
        },
        { timeout: 12_000 },
      );

      // U-R1: insert now runs from the ledger's `JobCard` (`strings.jobs.insert`
      // /`inserted`), not the removed inline `GenerationPanel`.
      const insertButton = await screen.findByRole("button", { name: /^insert$/i }, { timeout: 15_000 });
      await user.click(insertButton);

      await waitFor(() => {
        expect(screen.getByRole("button", { name: /^inserted$/i })).toBeInTheDocument();
      });
    },
    30_000,
  );
});
