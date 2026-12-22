import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { createMockBridge } from "../bridge/mockBridge";
import type { MockBridgeOptions } from "../bridge/mockBridge";
import { AppShell } from "./AppShell";

// Header BASE MODEL dropdown (§3-97 P7, `Docs/MULTI_ENGINE_DESIGN.md` §6).
//
// THE SPEC HERE IS THE INVERSE of what this file tested until 2026-08-20. The
// dropdown used to be a mock: two hard-coded literals, and picking "LTX 2.5"
// snapped back to "LTX 2.3" SILENTLY, on purpose — there was nothing behind it
// to explain. It is now really wired, so the same click has to do the opposite:
// say what happened and why. "Silently reverts" is no longer the guarantee;
// "reverts AND tells you" is (guard 4 — the display must never disagree with
// what is actually loaded, and a wordless revert looks like a broken widget).
//
// The options are the server's `base_models[]`, not client-side literals, so
// none of these assertions name a model the fixture did not declare.

async function renderApp(options: MockBridgeOptions = {}) {
  const bridge = createMockBridge({ delayMs: 0, ...options });
  const requests = vi.spyOn(bridge, "request");
  const utils = render(<AppShell nativeBridge={bridge} />);
  await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });
  const select = await screen.findByRole("combobox", { name: /base model/i });
  await waitFor(() => expect((select as HTMLSelectElement).value).toBe("LTX23"));
  return { ...utils, select: select as HTMLSelectElement, requests };
}

function loadCalls(requests: { mock: { calls: unknown[][] } }) {
  return requests.mock.calls.filter(
    (call) => call[0] === "backend.request" && (call[1] as { path?: string } | undefined)?.path === "/api/v1/pipeline/load",
  );
}

describe("AppShell — header base-model dropdown", () => {
  // §3-166 (2026-09-24): the Settings panel shows the SAME control, fed by the
  // same `useBaseModels()` call. Its aria-label matches the header's, so every
  // lookup inside the dialog is scoped with `within(dialog)`.
  it("the Settings panel offers the same options, and picking there loads the base model and remounts the Models section", async () => {
    const { select, requests } = await renderApp({ ltx25Install: "full" });
    const user = userEvent.setup();

    await user.click(screen.getByRole("button", { name: "Settings" }));
    const dialog = screen.getByRole("dialog", { name: "Settings" });
    expect(within(dialog).getByRole("heading", { name: "Base model" })).toBeInTheDocument();
    const settingsSelect = within(dialog).getByRole("combobox", { name: /base model/i }) as HTMLSelectElement;
    expect(settingsSelect).not.toBe(select);

    const headerOptions = (within(select).getAllByRole("option") as HTMLOptionElement[]).map((o) => [
      o.value,
      o.textContent,
    ]);
    const settingsOptions = (within(settingsSelect).getAllByRole("option") as HTMLOptionElement[]).map((o) => [
      o.value,
      o.textContent,
    ]);
    expect(settingsOptions).toEqual(headerOptions);
    expect(settingsSelect.value).toBe("LTX23");

    // The Models section below it, captured by node identity: a keyed remount
    // replaces the DOM node, a re-render keeps it.
    const modelsHeadingBefore = within(dialog).getByRole("heading", { name: "Models" });

    await user.selectOptions(settingsSelect, "LTX25");

    // One `POST /pipeline/load`, the same one the header dropdown sends.
    await waitFor(() => expect(loadCalls(requests)).toHaveLength(1));
    expect(loadCalls(requests)[0]?.[1]).toMatchObject({ body: { base_model: "LTX25", models: {} } });
    // Both views follow the one state.
    await waitFor(() => expect(select.value).toBe("LTX25"));
    expect(settingsSelect.value).toBe("LTX25");
    await waitFor(() =>
      expect(within(dialog).getByRole("heading", { name: "Models" })).not.toBe(modelsHeadingBefore),
    );
  });
});
