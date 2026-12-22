import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { createMockBridge } from "../bridge/mockBridge";
import { LanguageProvider } from "../i18n/LanguageContext";
import { LANG_STORAGE_KEY } from "../i18n/strings";
import { JobsProvider } from "../jobs/JobsContext";
import { SettingsPanel } from "./SettingsPanel";
import { ToastProvider } from "./ToastContext";
import { ThemeProvider } from "./ThemeContext";
import {
  PrefillPolicyProvider,
  PREFILL_SIZE_POLICY_STORAGE_KEY,
  PREFILL_FPS_POLICY_STORAGE_KEY,
} from "./PrefillPolicyContext";
import { ACCELERATION_STORAGE_KEY, readStoredAcceleration } from "./accelerationSettings";
import { useAccelerationSettings } from "./useAccelerationSettings";
import type { ServerStatusState } from "../modes/single/useServerStatus";
import type { StatusResponse } from "../api/types";

/** A minimal `GET /status` body — only the acceleration block matters for
 * these tests, but `StatusResponse`'s required fields still have to be there. */
function statusWithSage(sageAvailable: boolean | undefined): StatusResponse {
  return {
    server: "running",
    version: "0.4.0-test",
    host: "127.0.0.1",
    port: 18620,
    pipeline_loaded: false,
    pipeline_type: null,
    gpu: { available: true, name: "test", vram_total_mb: 16000, vram_used_mb: 0, vram_free_mb: 16000 },
    queue: { mode: "single_job_in_memory", pending: 0, running: 0, completed: 0, failed: 0 },
    // `undefined` models a backend older than §43 (no acceleration block at
    // all) — the "unknown" case, which must NOT disable the sage button.
    ...(sageAvailable === undefined
      ? {}
      : { acceleration: { attention_backends: ["sdpa", "sage"], sage_available: sageAvailable } }),
  };
}

/** Acceleration is owned by `AppShell` in production (D1: useState + props, no
 * Context), so this direct-render test owns it the same way — a tiny harness
 * that calls the REAL `useAccelerationSettings`, which is what makes the
 * localStorage-persistence assertion below end-to-end rather than a mock. */
function Harness({
  bridge,
  onSaved,
  onClose,
  serverStatus,
  engineFamily,
  fastVaeUnsupported,
  sparkH3Unsupported,
}: {
  bridge: ReturnType<typeof createMockBridge>;
  onSaved: () => void;
  onClose: () => void;
  serverStatus: ServerStatusState;
  engineFamily: string;
  fastVaeUnsupported: boolean;
  sparkH3Unsupported: boolean;
}) {
  const accelerationControls = useAccelerationSettings();
  return (
    <SettingsPanel
      onClose={onClose}
      onSaved={onSaved}
      nativeBridge={bridge}
      acceleration={accelerationControls.acceleration}
      onAttentionBackendChange={accelerationControls.setAttentionBackend}
      onBlockSwapPrefetchChange={accelerationControls.setBlockSwapPrefetch}
      onKeepResidentChange={accelerationControls.setKeepResident}
      onFusedGgufDequantKernelChange={accelerationControls.setFusedGgufDequantKernel}
      // 台帳 §1-100: hidden on an engine that publishes
      // `fused_gguf_dequant_kernel` (MiniMax H3). Same "supported" case as the
      // rows below; the hiding is covered in `AppShell.featureScope.test.tsx`.
      fusedGgufDequantKernelUnsupported={false}
      onVaeModeChange={accelerationControls.setVaeMode}
      // backend Docs/PENDING_TASKS_CLOSED.md's old §1-26 (closed 2026-09-01): the
      // PrunaVAED row is hidden only on an engine that publishes `prune_vaed`;
      // these tests render the panel directly, with no base model in play, so
      // they take the ordinary "supported" case. The hiding itself is covered
      // end-to-end through the fixture server in `AppShell.featureScope.test.tsx`.
      vaeUnsupported={false}
      onKeepResidentEmbeddingsChange={accelerationControls.setKeepResidentEmbeddings}
      // 台帳 §3-114: the mirror image of `vaeUnsupported` above — this row is
      // hidden on an engine that publishes `keep_resident_embeddings`, which is
      // LTX 2.3 rather than LTX 2.5. Same reasoning applies here: these tests
      // render the panel directly with no base model in play, so they take the
      // ordinary "supported" case, and the hiding itself is covered end-to-end
      // through the fixture server in `AppShell.featureScope.test.tsx`.
      keepResidentEmbeddingsUnsupported={false}
      onVram16ModeChange={accelerationControls.setVram16Mode}
      // 台帳 §1-101: hidden on an engine that publishes `vram16_mode` (LTX 2.3 /
      // 2.5). Same "supported" case as the two rows above; the hiding is
      // covered in `AppShell.featureScope.test.tsx`.
      vram16Unsupported={false}
      onFastVaeChange={accelerationControls.setFastVae}
      // Ruling 107 / Sol-H3-VAE: hidden on an engine that publishes `pi_h3` or
      // `sol_vae` (LTX 2.3 / 2.5).
      // `false` (the "supported" case) unless a test asks for the hidden one;
      // the hiding through the fixture server is in
      // `AppShell.featureScope.test.tsx`.
      fastVaeUnsupported={fastVaeUnsupported}
      onKeepReferenceLatentsChange={accelerationControls.setKeepReferenceLatents}
      // 台帳 §1-297: hidden on an engine that publishes `keep_reference_latents`
      // (LTX 2.3 / 2.5). Same "supported" case as the rows above; the hiding is
      // covered in `AppShell.featureScope.test.tsx`.
      keepReferenceLatentsUnsupported={false}
      onKeepTextConditioningChange={accelerationControls.setKeepTextConditioning}
      // 台帳 §1-298 / §1-299: hidden only where a server publishes `keep_text_conditioning`
      // (an older server, on LTX); covered in `AppShell.featureScope.test.tsx`.
      keepTextConditioningUnsupported={false}
      onTeCombinedReadChange={accelerationControls.setTeCombinedRead}
      // 台帳 §1-303: hidden on an engine that publishes `te_combined_read`
      // (LTX 2.3 / 2.5). Same "supported" case as the rows above; the hiding is
      // covered in `AppShell.featureScope.test.tsx`.
      teCombinedReadUnsupported={false}
      onSparkH3Change={accelerationControls.setSparkH3}
      onSparkH3TopkPercentChange={accelerationControls.setSparkH3TopkPercent}
      onSparkH3FullStepsChange={accelerationControls.setSparkH3FullSteps}
      // 裁定 113: hidden on an engine that publishes `spark_h3` (LTX 2.3 / 2.5);
      // `false` unless a test asks for the hidden case.
      sparkH3Unsupported={sparkH3Unsupported}
      onEmbedMp4MetadataChange={accelerationControls.setEmbedMp4Metadata}
      // §3-166: the base-model dropdown is fed by `AppShell` in production;
      // these direct-render tests hand it an empty list (its placeholder). The
      // shared behaviour is covered in `AppShell.toolVersion.test.tsx`.
      baseModelOptions={[]}
      baseModelValue=""
      onBaseModelChange={() => {}}
      serverBusy={false}
      activeBaseModelId=""
      engineFamily={engineFamily}
      serverStatus={serverStatus}
    />
  );
}

/** `engineFamily` defaults to `""` — the "no base model loaded yet" value —
 * so the comfort-limit section stays out of every test that is not about it
 * (§3-163). */
function renderPanel(
  bridge: ReturnType<typeof createMockBridge>,
  onSaved = vi.fn(),
  onClose = vi.fn(),
  serverStatus: ServerStatusState = { kind: "online", status: statusWithSage(true) },
  engineFamily = "",
  fastVaeUnsupported = false,
  sparkH3Unsupported = false,
) {
  const rendered = render(
    // N8: `SettingsPanel` now also calls `useTheme()` (theme toggle, next to
    // the language toggle) — `ThemeProvider` must wrap it here since this
    // test renders `SettingsPanel` directly instead of through `AppShell`.
    // W7: it also calls `usePrefillPolicy()`, so `PrefillPolicyProvider` is
    // needed here for the same reason.
    <ThemeProvider>
      <LanguageProvider>
        <PrefillPolicyProvider>
          {/* `ModelsPanel` (rendered inside `SettingsPanel`) reads
              `useJobsContext()` directly — it is one of the two issuers of
              `POST /pipeline/load`, so it takes the flag from its owner rather
              than through two layers of props. `JobsProvider` needs a
              `ToastProvider` above it for the job-settled toasts. */}
          <ToastProvider>
            <JobsProvider nativeBridge={bridge}>
              <Harness
                bridge={bridge}
                onSaved={onSaved}
                onClose={onClose}
                serverStatus={serverStatus}
                engineFamily={engineFamily}
                fastVaeUnsupported={fastVaeUnsupported}
                sparkH3Unsupported={sparkH3Unsupported}
              />
            </JobsProvider>
          </ToastProvider>
        </PrefillPolicyProvider>
      </LanguageProvider>
    </ThemeProvider>,
  );
  // `container` is handed back for the one assertion that has no accessible
  // handle: the table's scroll WRAPPER is a presentational div (§3-163).
  return { onSaved, onClose, container: rendered.container };
}

/** Ruling 118 ⑥: the Fast VAE row's six labels in the owner's order (the same
 * literals in both languages), and the same six as its three rows. */
const FAST_VAE_ROWS: readonly (readonly string[])[] = [
  ["Off", "Sol"],
  ["pi-H3(v1) 4s", "pi-H3(v1) 2s"],
  ["pi-H3(v1.5) 4s", "pi-H3(v1.5) 2s"],
];
const FAST_VAE_LABELS: readonly string[] = FAST_VAE_ROWS.flat();
/** Ruling 118 ⑥: the one line under the row while any pi-H3 button is grey
 * (the owner's wording), and the greyed button's tooltip. */
const PI_H3_NOT_INSTALLED_EN = "Greyed-out versions are not installed. Add them with install-MiniMaxH3-pi-H3.bat.";
const PI_H3_UNAVAILABLE_TOOLTIP_EN = "This pi-H3 version is not installed.";

describe("SettingsPanel", () => {
  beforeEach(() => {
    // Keep the language toggle deterministic across tests (defaults to English).
    window.localStorage.removeItem(LANG_STORAGE_KEY);
    window.localStorage.removeItem(PREFILL_SIZE_POLICY_STORAGE_KEY);
    window.localStorage.removeItem(PREFILL_FPS_POLICY_STORAGE_KEY);
    // Acceleration (2026-07-31): the attention backend PERSISTS, so a leftover
    // key from a previous test would otherwise decide the next test's default.
    window.localStorage.removeItem(ACCELERATION_STORAGE_KEY);
  });

  it("saves a new backend URL and calls onSaved (task brief: re-check /status immediately)", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    const user = userEvent.setup();
    const { onSaved } = renderPanel(bridge);

    const input = await screen.findByDisplayValue("http://127.0.0.1:18620");
    await user.clear(input);
    await user.type(input, "http://192.168.1.30:18620");

    const saveButton = screen.getByRole("button", { name: /^save$/i });
    await user.click(saveButton);

    await waitFor(() => {
      expect(onSaved).toHaveBeenCalledTimes(1);
    });

    await expect(bridge.request("settings.get", {})).resolves.toEqual({ baseUrl: "http://192.168.1.30:18620" });
  });

  it("disables the sage button only when /status explicitly reports sage_available:false", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    renderPanel(bridge, vi.fn(), vi.fn(), { kind: "online", status: statusWithSage(false) });

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const attention = within(screen.getByRole("group", { name: "Attention" }));
    expect(attention.getByRole("button", { name: "sage attention" })).toBeDisabled();
    expect(attention.getByRole("button", { name: "sdpa" })).toBeEnabled();
  });

  // Keep-resident (2026-08-02, backend §48). The mirror image of the prefetch
  // row above: the server default is OFF, so the note is HIDDEN at rest and
  // appears only once the user opts in.
  const KEEP_RESIDENT_GROUP = "Keep the model skeleton resident (cache between jobs)";

  // §1-10 (2026-08-03): keep-resident is greyed out — and RENDERS Off, never
  // "On but greyed out" — while block-swap prefetch is effectively off.
  const KEEP_RESIDENT_PREFETCH_TOOLTIP = "Available only while block-swap prefetch is enabled.";

  it("greys keep-resident out, shows Off, and restores the stored On when the prefetch toggle comes back", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    const user = userEvent.setup();
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const keepResident = within(screen.getByRole("group", { name: KEEP_RESIDENT_GROUP }));
    const prefetch = within(screen.getByRole("group", { name: "Block-swap prefetch" }));

    await user.click(keepResident.getByRole("button", { name: "On" }));
    await waitFor(() => {
      expect(keepResident.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "true");
    });

    await user.click(prefetch.getByRole("button", { name: "Off" }));

    await waitFor(() => {
      expect(keepResident.getByRole("button", { name: "On" })).toBeDisabled();
    });
    expect(keepResident.getByRole("button", { name: "Off" })).toBeDisabled();
    // Off is what the row SHOWS, matching what the request now carries.
    expect(keepResident.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "true");
    expect(keepResident.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "false");
    expect(screen.queryByText(/64GB or more of memory recommended/)).not.toBeInTheDocument();
    expect(keepResident.getByRole("button", { name: "On" })).toHaveAttribute(
      "title",
      KEEP_RESIDENT_PREFETCH_TOOLTIP,
    );
    expect(keepResident.getByRole("button", { name: "Off" })).toHaveAttribute(
      "title",
      KEEP_RESIDENT_PREFETCH_TOOLTIP,
    );
    // The STORED choice is kept — that is what makes the restore below
    // automatic rather than something the user has to redo.
    await waitFor(() => {
      expect(readStoredAcceleration().keepResident).toBe(true);
    });

    await user.click(prefetch.getByRole("button", { name: "On" }));
    await waitFor(() => {
      expect(keepResident.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "true");
    });
    expect(keepResident.getByRole("button", { name: "On" })).toBeEnabled();
    expect(keepResident.getByRole("button", { name: "Off" })).toBeEnabled();
    expect(keepResident.getByRole("button", { name: "On" })).not.toHaveAttribute("title");
    expect(screen.getByText(/64GB or more of memory recommended/)).toBeInTheDocument();
  });

  // Ruling 107 (2026-11-23) / Sol-H3-VAE (2026-11-24): the "Fast VAE" row.
  // Six buttons in three rows since ruling 118 ⑥ (Off / Sol, pi-H3(v1) 4s /
  // 2s, pi-H3(v1.5) 4s / 2s), default Off. Under them ONE paragraph: the
  // choice's note (none for Off); for the pi-H3 choices only, the plain
  // sentence and then the red bold warning in the same paragraph.
  const PI_H3_WARNING = "pi-H3 is not recommended when using Turbo LoRA or Turbo models.";
  const PI_H3_DETAIL = "Generation is faster, but video quality is reduced.";
  const SOL_NOTE =
    "A lightweight decoder (Sol-H3-VAE) speeds up generation. Output quality may be slightly reduced. When Sol cannot be used (e.g. the video is too long), the standard VAE is used instead.";

  /** The pi-H3 paragraph: one <p class="field-hint"> reading note, detail,
   * warning in that order, with the red bold <strong> being only the warning. */
  function expectPiH3Paragraph(note: string, detail: string, warning: string, separator: string) {
    const strong = screen.getByText(warning);
    expect(strong.tagName).toBe("STRONG");
    expect(strong).toHaveClass("field-hint-error");
    const paragraph = strong.parentElement!;
    expect(paragraph.tagName).toBe("P");
    expect(paragraph).toHaveClass("field-hint");
    expect(paragraph).not.toHaveClass("field-hint-error");
    expect(paragraph.querySelectorAll("strong")).toHaveLength(1);
    expect(paragraph.textContent).toBe(note + separator + detail + separator + warning);
    expect(paragraph.lastChild).toBe(strong);
    expect(document.querySelectorAll("p.field-hint-error, p > strong.field-hint-error")).toHaveLength(1);
    return paragraph;
  }

  it("Fast VAE: six buttons in three rows, per-choice notes, the warning for pi-H3 only, and both fields persisted", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    const user = userEvent.setup();
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const groupElement = screen.getByRole("group", { name: "Fast VAE" });
    const row = within(groupElement);
    expect(row.getAllByRole("button").map((b) => b.textContent)).toEqual(FAST_VAE_LABELS);
    // Ruling 118 ⑥: three rows inside the ONE group, each its own toggle row.
    const rows = Array.from(groupElement.children);
    expect(rows.map((r) => r.className)).toEqual(Array(3).fill("settings-lang-toggle"));
    expect(rows.map((r) => Array.from(r.querySelectorAll("button")).map((b) => b.textContent))).toEqual(FAST_VAE_ROWS);
    expect(groupElement).toHaveClass("settings-fast-vae");
    // With no `pi_h3` block in `/status` (unknown) nothing is greyed out.
    for (const button of row.getAllByRole("button")) {
      expect(button).toBeEnabled();
      expect(button).not.toHaveAttribute("title");
    }
    expect(screen.queryByText(PI_H3_NOT_INSTALLED_EN)).not.toBeInTheDocument();
    const pressed = () => row.getAllByRole("button").filter((b) => b.getAttribute("aria-pressed") === "true");
    expect(pressed().map((b) => b.textContent)).toEqual(["Off"]);
    expect(screen.queryByText("4steps model.", { exact: false })).not.toBeInTheDocument();
    expect(screen.queryByText(SOL_NOTE)).not.toBeInTheDocument();
    expect(screen.queryByText(PI_H3_WARNING)).not.toBeInTheDocument();

    await user.click(row.getByRole("button", { name: "pi-H3(v1) 4s" }));
    await waitFor(() => expect(pressed().map((b) => b.textContent)).toEqual(["pi-H3(v1) 4s"]));
    const paragraph4 = expectPiH3Paragraph("pi-H3 v1.0 4steps model.", PI_H3_DETAIL, PI_H3_WARNING, " ");
    // Buttons, then the one paragraph.
    expect(groupElement.compareDocumentPosition(paragraph4) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    await waitFor(() => {
      expect(readStoredAcceleration()).toMatchObject({ piH3: "4steps", solVae: false });
    });

    await user.click(row.getByRole("button", { name: "pi-H3(v1) 2s" }));
    await waitFor(() => expect(pressed().map((b) => b.textContent)).toEqual(["pi-H3(v1) 2s"]));
    const paragraph2 = expectPiH3Paragraph("pi-H3 v1.0 2steps model.", PI_H3_DETAIL, PI_H3_WARNING, " ");
    expect(paragraph2.textContent).not.toContain("4steps");
    await waitFor(() => {
      expect(readStoredAcceleration()).toMatchObject({ piH3: "2steps", solVae: false });
    });

    // Ruling 118: the two v1.5 choices — their own notes, the same warning (⑨).
    await user.click(row.getByRole("button", { name: "pi-H3(v1.5) 4s" }));
    await waitFor(() => expect(pressed().map((b) => b.textContent)).toEqual(["pi-H3(v1.5) 4s"]));
    expectPiH3Paragraph("pi-H3 v1.5 4steps model.", PI_H3_DETAIL, PI_H3_WARNING, " ");
    expect(screen.queryByText("pi-H3 v1.0", { exact: false })).not.toBeInTheDocument();
    await waitFor(() => {
      expect(readStoredAcceleration()).toMatchObject({ piH3: "v15_4steps", solVae: false });
    });

    await user.click(row.getByRole("button", { name: "pi-H3(v1.5) 2s" }));
    await waitFor(() => expect(pressed().map((b) => b.textContent)).toEqual(["pi-H3(v1.5) 2s"]));
    const paragraph15 = expectPiH3Paragraph("pi-H3 v1.5 2steps model.", PI_H3_DETAIL, PI_H3_WARNING, " ");
    expect(paragraph15.textContent).not.toContain("4steps");
    await waitFor(() => {
      expect(readStoredAcceleration()).toMatchObject({ piH3: "v15_2steps", solVae: false });
    });

    // Sol: its note only — no warning, and pi-H3 goes off in the same click.
    await user.click(row.getByRole("button", { name: "Sol" }));
    await waitFor(() => expect(pressed().map((b) => b.textContent)).toEqual(["Sol"]));
    const solNote = screen.getByText(SOL_NOTE);
    expect(solNote).toHaveClass("field-hint");
    expect(solNote).not.toHaveClass("field-hint-error");
    expect(screen.queryByText("2steps model.", { exact: false })).not.toBeInTheDocument();
    expect(screen.queryByText(PI_H3_WARNING)).not.toBeInTheDocument();
    expect(screen.queryByText(PI_H3_DETAIL, { exact: false })).not.toBeInTheDocument();
    await waitFor(() => {
      expect(readStoredAcceleration()).toMatchObject({ piH3: "off", solVae: true });
    });

    await user.click(row.getByRole("button", { name: "Off" }));
    await waitFor(() => expect(pressed().map((b) => b.textContent)).toEqual(["Off"]));
    expect(screen.queryByText(SOL_NOTE)).not.toBeInTheDocument();
    expect(screen.queryByText(PI_H3_WARNING)).not.toBeInTheDocument();
    await waitFor(() => {
      expect(readStoredAcceleration()).toMatchObject({ piH3: "off", solVae: false });
    });
  });

  /** Answers `POST /pipeline/load` on `bridge` with `status`/`error` and
   * passes everything else through to the fixture. */
  function rejectPipelineLoad(
    bridge: ReturnType<typeof createMockBridge>,
    status: number,
    error: { code: string; message: string; detail?: string },
  ) {
    const original = bridge.request.bind(bridge);
    vi.spyOn(bridge, "request").mockImplementation(((method: string, params: unknown) => {
      if (method === "backend.request" && (params as { path?: string }).path === "/api/v1/pipeline/load") {
        return Promise.resolve({ status, body: { error } });
      }
      return (original as (m: string, p: unknown) => Promise<unknown>)(method, params);
    }) as typeof bridge.request);
  }

  it("a 422 model-load refusal shows the server's detail as the reason", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    rejectPipelineLoad(bridge, 422, {
      code: "MODEL_INCOMPATIBLE",
      message: "selected model 'transformer/default' failed the compatibility precheck",
      detail: "This transformer uses a quantization format this engine cannot load.",
    });
    const user = userEvent.setup();
    renderPanel(bridge);

    const loadButton = await screen.findByRole("button", { name: "Load selected models" });
    await waitFor(() => expect(loadButton).toBeEnabled());
    await user.click(loadButton);

    expect(
      await screen.findByText(
        "Model load failed: This transformer uses a quantization format this engine cannot load.",
      ),
    ).toBeInTheDocument();
  });
});

/** Ruling 118 ④・⑥: a pi-H3 button is greyed out (with a `title`) only on an
 * explicit `false` in `GET /status`'s TOP-LEVEL `pi_h3.available`; unknown
 * leaves it usable (the Sage / Spark-H3 rule); while any button is grey, one
 * line under the row says why; a stored choice whose file is missing stays
 * pressed and stored. */
describe("SettingsPanel — Fast VAE availability (ruling 118)", () => {
  beforeEach(() => {
    window.localStorage.removeItem(LANG_STORAGE_KEY);
    window.localStorage.removeItem(ACCELERATION_STORAGE_KEY);
  });

  type PiH3Available = NonNullable<NonNullable<StatusResponse["pi_h3"]>["available"]>;

  /** `statusWithSage(true)` plus a top-level `pi_h3` block; `undefined` models
   * a server older than ruling 118 (no block at all). */
  function statusWithPiH3(available: PiH3Available | undefined): StatusResponse {
    return { ...statusWithSage(true), ...(available === undefined ? {} : { pi_h3: { available } }) };
  }

  const V15_MISSING: PiH3Available = { "4steps": true, "2steps": true, v15_4steps: false, v15_2steps: false };

  async function open(status: ServerStatusState) {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    renderPanel(bridge, vi.fn(), vi.fn(), status);
    await screen.findByDisplayValue("http://127.0.0.1:18620");
    return within(screen.getByRole("group", { name: "Fast VAE" }));
  }

  it("a stored v1.5 choice whose file is missing stays pressed and active-styled while greyed out, and stays stored", async () => {
    window.localStorage.setItem(ACCELERATION_STORAGE_KEY, JSON.stringify({ piH3: "v15_4steps" }));
    const user = userEvent.setup();
    const row = await open({ kind: "online", status: statusWithPiH3(V15_MISSING) });
    const stored = row.getByRole("button", { name: "pi-H3(v1.5) 4s" });
    expect(stored).toBeDisabled();
    expect(stored).toHaveAttribute("aria-pressed", "true");
    expect(stored).toHaveClass("mode-tab--active");
    expect(stored).toHaveAttribute("title", PI_H3_UNAVAILABLE_TOOLTIP_EN);
    expect(row.getAllByRole("button").filter((b) => b.getAttribute("aria-pressed") === "true")).toEqual([stored]);
    // Its note and the shared warning stay, and the line says why it is grey.
    expectPiH3Paragraph("pi-H3 v1.5 4steps model.", PI_H3_DETAIL, PI_H3_WARNING, " ");
    expect(screen.getByText(PI_H3_NOT_INSTALLED_EN)).toBeInTheDocument();
    // A click on the grey button does nothing; the stored value is never rewritten.
    await user.click(stored);
    expect(stored).toHaveAttribute("aria-pressed", "true");
    expect(readStoredAcceleration().piH3).toBe("v15_4steps");
    expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).piH3).toBe("v15_4steps");
    // Moving off it is still possible (Off is never greyed out).
    await user.click(row.getByRole("button", { name: "Off" }));
    await waitFor(() => expect(readStoredAcceleration().piH3).toBe("off"));
  });

  const PI_H3_WARNING = "pi-H3 is not recommended when using Turbo LoRA or Turbo models.";
  const PI_H3_DETAIL = "Generation is faster, but video quality is reduced.";

  /** The same paragraph check as the main describe's (one <p class="field-hint">
   * reading note, detail, warning, with only the warning in red bold). */
  function expectPiH3Paragraph(note: string, detail: string, warning: string, separator: string) {
    const strong = screen.getByText(warning);
    expect(strong.tagName).toBe("STRONG");
    expect(strong).toHaveClass("field-hint-error");
    const paragraph = strong.parentElement!;
    expect(paragraph.tagName).toBe("P");
    expect(paragraph.textContent).toBe(note + separator + detail + separator + warning);
    expect(document.querySelectorAll("p.field-hint-error, p > strong.field-hint-error")).toHaveLength(1);
  }
});
