import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { bridge as appBridge } from "../bridge";
import { createMockBridge } from "../bridge/mockBridge";
import type { MockBridge, MockBridgeOptions } from "../bridge/mockBridge";
import { withExtraUnsupportedFeatures } from "../test/unsupportedFeatures";
import { ACCELERATION_STORAGE_KEY, readStoredAcceleration } from "./accelerationSettings";
import { AppShell } from "./AppShell";

// §3-98 Phase 5 — the WebUI half of the LTX 2.5 v1 feature scope.
//
// The server refuses what its engine cannot run (422 `FEATURE_UNSUPPORTED`)
// and PUBLISHES the same list on `GET /models` so the WebUI can grey the
// controls first. This file covers the greying end-to-end, through the fixture
// server rather than by handing components props — the whole point of the
// design is that the names come from the backend, and a test that supplies
// them itself would pass even if the response were never read.
//
// `ltx25Install: "full"` puts LTX 2.5's weights on disk, which makes it
// selectable AND loadable.

const AS_LTX25: MockBridgeOptions = {
  delayMs: 0,
  ltx25Install: "full",
};

async function renderApp(
  options: MockBridgeOptions = {},
  extraUnsupported: readonly string[] = [],
  existing?: MockBridge,
) {
  const base = existing ?? createMockBridge({ delayMs: 0, ...options });
  const bridge = extraUnsupported.length
    ? withExtraUnsupportedFeatures(base, "LTX25", extraUnsupported)
    : base;
  const utils = render(<AppShell nativeBridge={bridge} />);
  await screen.findByRole("button", { name: /^generate$/i }, { timeout: 5_000 });
  const select = (await screen.findByRole("combobox", { name: /base model/i })) as HTMLSelectElement;
  await waitFor(() => expect(select.value).toBe("LTX23"));
  return { ...utils, select, bridge };
}

/** Switch the header dropdown to LTX 2.5 and wait for the load to settle. The
 * dropdown shows the pick at once and stays disabled until the load is over. */
async function switchToLtx25(select: HTMLSelectElement) {
  const user = userEvent.setup();
  await user.selectOptions(select, "LTX25");
  await waitFor(() => {
    expect(select.value).toBe("LTX25");
    expect(select).toBeEnabled();
  });
}

function tab(name: string) {
  return screen.getByRole("tab", { name });
}

/** One of the Edit tab's SUB-tabs.
 *
 * Reached through the sub-tab strip rather than by role name alone, because the
 * main mode tabs and these are both `role="tab"` and every mode panel stays
 * mounted (hidden) — so a bare `getByRole` would be ambiguous. `container` is
 * used for the same reason the Chain-panel tests below use it: a hidden panel
 * is out of the accessibility tree but still in the DOM. */
function editSubTab(container: HTMLElement, name: string) {
  const strip = container.querySelector(".edit-subtabs");
  if (!strip) throw new Error("the Edit sub-tab strip is not mounted");
  return within(strip as HTMLElement).getByRole("tab", { name, hidden: true });
}

describe("AppShell — base-model feature scope", () => {
  // backend Docs/PENDING_TASKS_CLOSED.md's old §1-26 (hiding PrunaVAED on LTX 2.5,
  // closed 2026-09-01): the two PrunaVAED tests below SEED this key, and every
  // `AppShell` mount writes it back through `useAccelerationSettings` — so a
  // leftover would decide the next test's starting choice. Same precaution
  // `SettingsPanel.test.tsx` takes for the same key.
  beforeEach(() => {
    window.localStorage.removeItem(ACCELERATION_STORAGE_KEY);
  });

  afterEach(() => {
    window.localStorage.removeItem(ACCELERATION_STORAGE_KEY);
  });

  it("switching back to LTX 2.3 restores the Edit sub-tab", async () => {
    // The same round trip the tab-level test used to make, one level down:
    // a restriction that never lifts is not a restriction, it is a broken build.
    // Synthetic for the same reason the test above is — and here the need is
    // sharper still, because a round trip driven by a list that greys nothing
    // would compare "not disabled" with "not disabled" at both ends.
    const { select, container } = await renderApp(AS_LTX25, ["retake"]);
    const user = userEvent.setup();

    await switchToLtx25(select);
    await waitFor(() => expect(editSubTab(container, "Retake")).toBeDisabled());
    expect(editSubTab(container, "Outpainting")).not.toBeDisabled();

    await user.selectOptions(select, "LTX23");
    await waitFor(() => expect(select.value).toBe("LTX23"));

    await waitFor(() => expect(editSubTab(container, "Retake")).not.toBeDisabled());
    expect(editSubTab(container, "Outpainting")).not.toBeDisabled();
    for (const name of ["Single", "Chained", "Edit", "Inventory"]) {
      expect(tab(name)).not.toBeDisabled();
    }
  });

  it("bounces out of a mode the new base model cannot run", async () => {
    // The case greying alone cannot cover: the user is ALREADY on Edit when
    // they switch. Leaving that panel open behind a disabled tab would let them
    // fill in a form whose every submission comes back 422.
    //
    // THE BASE MODEL HERE IS SYNTHETIC, and since 台帳 §3-150 ALL THREE of its
    // halves are. Edit greys only when all three of its sub-modes are refused;
    // the Retake increment gave the engine 撮り直し, the Outpainting increment
    // gave it 画角拡張, and §3-150 gave it Inpainting — so the fixture's
    // LTX 2.5 refuses none of the three now and every name here has to be
    // injected. The names are added to the published list rather than the test
    // being re-pointed at a different tab every time the engine grows. What is
    // under test is the BOUNCE, not today's feature list (that is
    // `bridge/mockBridge.test.ts`'s job). Alpha Gen 第 2 弾 made it four
    // sub-modes, so `alpha_gen` is injected too (2.5 runs it).
    const { select } = await renderApp(AS_LTX25, ["retake", "outpaint", "inpaint", "alpha_gen"]);
    const user = userEvent.setup();

    await user.click(tab("Edit"));
    await waitFor(() => expect(tab("Edit")).toHaveAttribute("aria-selected", "true"));

    await switchToLtx25(select);

    await waitFor(() => expect(tab("Single")).toHaveAttribute("aria-selected", "true"));
    expect(tab("Edit")).toBeDisabled();
  });

  // -- §3-102: the four Chain material panels --------------------------------
  //
  // With `chain` gone from LTX 2.5's scope the Chained TAB is live, so the
  // greying moves one level down: the panels that attach material the engine
  // still cannot use grey individually, each with its own stated reason. The
  // Chained tabpanel is `hidden` while another mode is selected, but jsdom keeps
  // its children in the DOM either way — `container.querySelector` reaches them
  // with no tab switch, exactly as the Batch A2V tests below do.
  //
  // §3-102 SECOND stage (V2V + A2V, incl. long A2V): the split moved again.
  // `v2v` and `a2v` left the declared list, so the A2V track panel and the V2V
  // half of the source card come BACK.
  //
  // §3-102 THIRD stage (Style LoRA + IC-LoRA, long IC-LoRA included):
  // `reference_video` left too, so the reference panel came back as well and
  // 素材（末尾） was the ONLY Chain material still greyed.
  //
  // END-SOURCE increment: `end_source` left as well, and with it the LAST name
  // that greyed ANY Chain material panel on this engine. The suite below is
  // therefore split in two, which is the same bargain the Edit sub-tab tests
  // struck one increment earlier:
  //
  //   * the MECHANISM — a published feature name greys ITS panel and states
  //     ITS reason — is driven with a SYNTHETIC name added to the response
  //     (`withExtraUnsupportedFeatures`), so it keeps testing the wiring
  //     whatever the engine grows next;
  //   * TODAY'S ANSWER — LTX 2.5 greys none of the four — is asserted against
  //     the real fixture. Both halves are needed: the first alone would pass on
  //     a build that greys everything, the second alone on a build that greys
  //     nothing ever.

  // -- backend Docs/PENDING_TASKS_CLOSED.md's old §1-26 (closed 2026-09-01): PrunaVAED,
  // -- a Settings row rather than a mode ---------------------------------------
  //
  // The name `prune_vaed` is a REAL entry on LTX 2.5's published list (unlike
  // the synthetic ones above), and unlike every other feature in this file it
  // greys nothing: an engine that publishes it answers `vae_mode` with a 422
  // instead of degrading, so the row is HIDDEN and the stored choice is written
  // back to the server default.

  /** Seeds the persisted Acceleration choices with PrunaVAED selected — the
   * leftover a user leaves behind by picking it on LTX 2.3. Written as the
   * whole JSON object `readStoredAcceleration` reads, so the other four fields
   * land on their own defaults rather than on `undefined`. */
  function storePruneVaed() {
    window.localStorage.setItem(
      ACCELERATION_STORAGE_KEY,
      JSON.stringify({
        attentionBackend: "sdpa",
        blockSwapPrefetch: true,
        keepResident: false,
        fusedGgufDequantKernel: true,
        vaeMode: "prune_vaed",
      }),
    );
  }

  /** The PrunaVAED row itself — its `role="group"` button pair, named by
   * `strings.settings.accelVaeLabel`. */
  function vaeRow() {
    return screen.queryByRole("group", { name: /^VAE \(video decode\)$/ });
  }

  /** The row's warning note (`strings.settings.accelVaeNote`), a SIBLING of the
   * row rather than a child — which is the whole reason the two are wrapped by
   * one condition, and why both are asserted here. */
  function vaeNote() {
    return screen.queryByText(/a pruned decoder speeds up video reconstruction/i);
  }

  it("hides the PrunaVAED row AND its note on LTX 2.5", async () => {
    // PrunaVAED is stored as the choice, so BOTH halves are on screen to begin
    // with — without that the note would be absent either way and the
    // disappearance of the row alone would prove nothing about it.
    storePruneVaed();
    const { select } = await renderApp(AS_LTX25);
    const user = userEvent.setup();

    await user.click(screen.getByRole("button", { name: "Settings" }));
    expect(vaeRow()).toBeInTheDocument();
    expect(vaeNote()).toBeInTheDocument();

    // The panel stays open across the switch: the header dropdown is outside
    // the modal, and watching the row vanish in place is exactly the moment
    // this hiding exists for.
    await switchToLtx25(select);

    await waitFor(() => expect(vaeRow()).toBeNull());
    expect(vaeNote()).toBeNull();
  });

  it("writes a leftover PrunaVAED choice back to the server default on LTX 2.5", async () => {
    // Hiding the row is not enough on its own: the choice PERSISTS, so a
    // `vae_mode: "prune_vaed"` picked on LTX 2.3 would keep riding along on
    // every request to an engine that 422s it. The normalization effect is what
    // this asserts, through `localStorage` rather than through the UI — the row
    // it would have shown up in is gone by then.
    storePruneVaed();
    const { select } = await renderApp(AS_LTX25);
    expect(readStoredAcceleration().vaeMode).toBe("prune_vaed");

    await switchToLtx25(select);

    await waitFor(() => expect(readStoredAcceleration().vaeMode).toBe("default"));
  });

  // -- 台帳 §3-114 (2026-09-03): keep the embeddings processor resident, the
  // -- same mechanism RUNNING BACKWARDS ------------------------------------
  //
  // `keep_resident_embeddings` is a REAL entry too, but on LTX 2.3's published
  // list rather than LTX 2.5's — it names LTX 2.5's embeddings processor, a
  // component 2.3's pipeline does not have. So this is the first feature in
  // this file whose row is hidden BEFORE the base-model switch and appears
  // AFTER it, and the first one LTX 2.3 has ever refused. Everything else about
  // it matches PrunaVAED above: a hard 422 rather than a downgrade, so the row
  // is hidden outright and a leftover choice is written back.

  /** Seeds the persisted Acceleration choices with the embeddings processor
   * kept resident — the leftover a user leaves behind by turning it on while
   * LTX 2.5 is loaded. Whole JSON object, same as {@link storePruneVaed}. */
  function storeKeepResidentEmbeddings() {
    window.localStorage.setItem(
      ACCELERATION_STORAGE_KEY,
      JSON.stringify({
        attentionBackend: "sdpa",
        blockSwapPrefetch: true,
        keepResident: false,
        fusedGgufDequantKernel: true,
        vaeMode: "default",
        keepResidentEmbeddings: true,
      }),
    );
  }

  it("writes a leftover keep-embeddings-resident choice back to the server default on LTX 2.3", async () => {
    // Hiding the row is not enough on its own, same as PrunaVAED: the choice
    // PERSISTS, so a `true` picked on LTX 2.5 would keep riding along on every
    // request to LTX 2.3, which 422s it. Here the write-back fires at STARTUP
    // rather than after a switch — LTX 2.3 is the model that loads first — so
    // this is the "leftover from a previous session" half of the effect, which
    // the PrunaVAED pair covers only through a switch.
    storeKeepResidentEmbeddings();
    await renderApp(AS_LTX25);

    await waitFor(() => expect(readStoredAcceleration().keepResidentEmbeddings).toBe(false));
  });

  // -- 台帳 §1-101 (2026-10-18): VRAM 16GB mode, MiniMax H3's own row ---------
  //
  // Scoped the same way as the embeddings-resident row above (the engines
  // WITHOUT it publish the name), but here it is BOTH LTX engines, and the
  // default is ON — so the write-back lands on `true`.

  // -- Ruling 107 / Sol-H3-VAE: the Fast VAE row, MiniMax H3's own ----------
  //
  // Scoped like VRAM 16GB mode (both LTX engines publish `pi_h3` and
  // `sol_vae`), but the defaults are off — so the write-back lands on `"off"`
  // / `false`, and the notes show only while a choice is on.

  // -- 台帳 §1-297: Keep reference latents resident, MiniMax H3's own row ------
  //
  // Scoped like VRAM 16GB mode (both LTX engines publish
  // `keep_reference_latents`), but the default is OFF — so the write-back lands
  // on `false`, and the note shows only while ON.

  // -- 台帳 §1-303: Text encoder combined read, MiniMax H3's own row -----------
  //
  // Scoped like Keep reference latents (both LTX engines publish
  // `te_combined_read`), default OFF — so the write-back lands on `false`, and
  // the note shows only while ON.

  // -- 台帳 §1-298 / §1-299: Text encoder conditioning cache --------------------
  //
  // MiniMax H3, LTX 2.3 and LTX 2.5 all take it now (§1-299), so the fixture's
  // LTX engines no longer publish `keep_text_conditioning`: the row shows and
  // a stored ON survives. The hiding mechanism itself stays for a server that
  // still refuses it on LTX; those tests hand the name in through
  // `withExtraUnsupportedFeatures` (an older server, imitated).

  it("LTX 2.3 sends keep_text_conditioning: true when the stored choice is ON", async () => {
    window.localStorage.setItem(ACCELERATION_STORAGE_KEY, JSON.stringify({ keepTextConditioning: true }));
    // Create submits through the app-wide singleton client, so the app-wide
    // fixture (LTX 2.3 active) is what carries the request here.
    const { bridge } = await renderApp({}, [], appBridge as MockBridge);
    const original = bridge.request.bind(bridge);
    const requestSpy = vi.spyOn(bridge, "request").mockImplementation(((method: string, params: unknown) => {
      // Recorded and answered with a 422 so no job is left running.
      if (method === "backend.request" && (params as { path?: string }).path === "/api/v1/generate") {
        return Promise.resolve({
          status: 422,
          body: { error: { code: "VALIDATION_ERROR", message: "recorded by the test", detail: [] } },
        });
      }
      return (original as (m: string, p: unknown) => Promise<unknown>)(method, params);
    }) as typeof bridge.request);
    const user = userEvent.setup();

    fireEvent.change(screen.getByPlaceholderText(/describe the video/i), {
      target: { value: "a cat riding a skateboard" },
    });
    const generate = screen.getByRole("button", { name: /^generate$/i });
    await waitFor(() => expect(generate).not.toBeDisabled());
    await user.click(generate);

    const isGenerate = (c: unknown[]) =>
      c[0] === "backend.request" && (c[1] as { path?: string }).path === "/api/v1/generate";
    await waitFor(() => expect(requestSpy.mock.calls.some(isGenerate)).toBe(true));
    const call = requestSpy.mock.calls.find(isGenerate);
    const body = (call?.[1] as { body?: Record<string, unknown> } | undefined)?.body ?? {};
    expect(body.keep_text_conditioning).toBe(true);
  });

  // -- 台帳 §1-100: Fused GGUF Dequantization Kernel, hidden on MiniMax H3 -----
  //
  // MiniMax H3 has no GGUF weights, so it publishes `fused_gguf_dequant_kernel`
  // (the server ignores the field there rather than 422-ing it). Scoped the
  // other way round from VRAM 16GB mode: LTX 2.3 / 2.5 keep the row. Default
  // ON, so the write-back lands on `true`.
});
