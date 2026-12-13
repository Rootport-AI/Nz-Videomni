import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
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
  readStoredSizePolicy,
  readStoredFpsPolicy,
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

/** Same shape as {@link statusWithSage}, for the block-swap prefetch
 * availability flag (backend §44). `undefined` models a backend older than
 * §44 with no `block_swap_prefetch_available` field at all (still "unknown",
 * must NOT disable the On button). */
function statusWithPrefetch(prefetchAvailable: boolean | undefined): StatusResponse {
  return {
    server: "running",
    version: "0.4.0-test",
    host: "127.0.0.1",
    port: 18620,
    pipeline_loaded: false,
    pipeline_type: null,
    gpu: { available: true, name: "test", vram_total_mb: 16000, vram_used_mb: 0, vram_free_mb: 16000 },
    queue: { mode: "single_job_in_memory", pending: 0, running: 0, completed: 0, failed: 0 },
    ...(prefetchAvailable === undefined
      ? {}
      : { acceleration: { sage_available: true, block_swap_prefetch_available: prefetchAvailable } }),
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
const PI_H3_NOT_INSTALLED_JA = "灰色の版は導入されていません。install-MiniMaxH3-pi-H3.bat で追加できます。";
const PI_H3_UNAVAILABLE_TOOLTIP_EN = "This pi-H3 version is not installed.";
const PI_H3_UNAVAILABLE_TOOLTIP_JA = "このバージョンの pi-H3 は導入されていません。";

const KEEP_REFERENCE_LATENTS_LABEL = "Keep reference latents resident (MiniMax H3)";
const KEEP_REFERENCE_LATENTS_NOTE_EN =
  "64GB or more of main memory recommended. Keeps the encoded reference pictures, videos and audio in main memory, so the next generation with the same references and the following clips of a Chained job skip their encoding. The output does not change.";

const KEEP_TEXT_CONDITIONING_LABEL = "Text encoder conditioning cache";
const KEEP_TEXT_CONDITIONING_NOTE_EN =
  "Caches the conditioning the text encoder outputs and reuses it to speed up generation. 64GB or more of memory recommended (because the cache is kept in main memory. LTX: about 13 MB per entry; MiniMax H3: under 1 MB per entry for a prompt alone, several hundred MB with many references; held per clip in Chained)";
const TE_COMBINED_READ_LABEL = "Text encoder combined read";
const TE_COMBINED_READ_NOTE_EN = "For a Chained job, the text encoder processes all clips together in one pass.";
const TE_COMBINED_READ_NEGATIVE_EN =
  "* In Single too, when there is a negative prompt, the text encoder's usual two passes are combined into one.";
const TE_COMBINED_READ_LONG_VIDEO_EN = "* With a long reference video, generation may become slower.";
const TE_COMBINED_READ_LONG_VIDEO_DETAIL_EN = " (On an RTX 4070 Ti SUPER: reference videos of 8 seconds or longer)";
const TE_COMBINED_READ_EXPERIMENTAL_EN = "* Experimental: verified only on an RTX 4070 Ti SUPER.";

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

  it("shows the current backend URL from settings.get", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    renderPanel(bridge);

    const input = await screen.findByDisplayValue("http://127.0.0.1:18620");
    expect(input).toBeInTheDocument();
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

  it("shows an inline error for BAD_REQUEST and does not call onSaved", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    const user = userEvent.setup();
    const { onSaved } = renderPanel(bridge);

    const input = await screen.findByDisplayValue("http://127.0.0.1:18620");
    await user.clear(input);
    await user.type(input, "not a url");

    const saveButton = screen.getByRole("button", { name: /^save$/i });
    await user.click(saveButton);

    expect(await screen.findByText(/invalid backend url/i)).toBeInTheDocument();
    expect(onSaved).not.toHaveBeenCalled();

    // The backend URL itself must not have been clobbered by the failed save.
    await expect(bridge.request("settings.get", {})).resolves.toEqual({ baseUrl: "http://127.0.0.1:18620" });
  });

  it("toggling the language button switches the panel's own copy to Japanese", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    const user = userEvent.setup();
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const japaneseButton = screen.getByRole("button", { name: "日本語" });
    await user.click(japaneseButton);

    expect(await screen.findByRole("button", { name: "保存" })).toBeInTheDocument();
  });

  it("shows the size/fps policy groups under the shared right-click heading, defaulting size=material, fps=project", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");

    // X6: the shared heading over both policy axes renders.
    expect(screen.getByText("Right-click menu:")).toBeInTheDocument();

    const sizeGroup = within(screen.getByRole("group", { name: "Match Gen video size to the..." }));
    const fpsGroup = within(screen.getByRole("group", { name: "Match Gen video FPS to the..." }));

    // 台帳 §1-114: "panel" (keep the panel's values) replaced "Dev" in both
    // groups, with its tooltip.
    expect(sizeGroup.queryByRole("button", { name: "Dev" })).not.toBeInTheDocument();
    expect(sizeGroup.getByRole("button", { name: "panel" })).toHaveAttribute(
      "title",
      "Keep the values currently set in the panel",
    );
    expect(fpsGroup.getByRole("button", { name: "panel" })).toHaveAttribute(
      "title",
      "Keep the values currently set in the panel",
    );

    // Size default is "material"; fps default is "project" — each group's own
    // pressed button reflects its own axis, independently.
    expect(sizeGroup.getByRole("button", { name: "materials" })).toHaveAttribute("aria-pressed", "true");
    expect(sizeGroup.getByRole("button", { name: "project" })).toHaveAttribute("aria-pressed", "false");
    expect(fpsGroup.getByRole("button", { name: "project" })).toHaveAttribute("aria-pressed", "true");
    expect(fpsGroup.getByRole("button", { name: "materials" })).toHaveAttribute("aria-pressed", "false");

    // §3-13: BOTH axes' "materials" buttons are active. The fps one was disabled
    // under X1 while native could not read a material's fps; contract v11's
    // `mediaFps` gives it a real value, so the two axes are the same shape now.
    expect(fpsGroup.getByRole("button", { name: "materials" })).toBeEnabled();
    expect(sizeGroup.getByRole("button", { name: "materials" })).toBeEnabled();
  });

  it("selecting each prefill policy persists it to its own localStorage key", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    const user = userEvent.setup();
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const sizeGroup = within(screen.getByRole("group", { name: "Match Gen video size to the..." }));
    const fpsGroup = within(screen.getByRole("group", { name: "Match Gen video FPS to the..." }));

    // Change the size axis to "project"...
    await user.click(sizeGroup.getByRole("button", { name: "project" }));
    await waitFor(() => {
      expect(sizeGroup.getByRole("button", { name: "project" })).toHaveAttribute("aria-pressed", "true");
    });
    // ...and the fps axis to "panel".
    await user.click(fpsGroup.getByRole("button", { name: "panel" }));
    await waitFor(() => {
      expect(fpsGroup.getByRole("button", { name: "panel" })).toHaveAttribute("aria-pressed", "true");
    });

    expect(window.localStorage.getItem(PREFILL_SIZE_POLICY_STORAGE_KEY)).toBe("project");
    expect(window.localStorage.getItem(PREFILL_FPS_POLICY_STORAGE_KEY)).toBe("panel");
    expect(readStoredSizePolicy()).toBe("project");
    expect(readStoredFpsPolicy()).toBe("panel");

    // §3-13: the fps axis's "materials" is a real, clickable choice now — it
    // presses and persists like any other, where X1 left it inert.
    await user.click(fpsGroup.getByRole("button", { name: "materials" }));
    await waitFor(() => {
      expect(fpsGroup.getByRole("button", { name: "materials" })).toHaveAttribute("aria-pressed", "true");
    });
    expect(window.localStorage.getItem(PREFILL_FPS_POLICY_STORAGE_KEY)).toBe("material");
    expect(readStoredFpsPolicy()).toBe("material");
  });

  it("renders the Acceleration section: sdpa selected, the one remaining mock row disabled", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");

    expect(screen.getByText("Acceleration:")).toBeInTheDocument();

    const attention = within(screen.getByRole("group", { name: "Attention" }));
    expect(attention.getByRole("button", { name: "sdpa" })).toHaveAttribute("aria-pressed", "true");
    expect(attention.getByRole("button", { name: "sage attention" })).toHaveAttribute("aria-pressed", "false");
    // sage is available in this fixture, so the button is selectable.
    expect(attention.getByRole("button", { name: "sage attention" })).toBeEnabled();
    // The "same seed no longer reproduces the same details" note only shows
    // while sage is actually selected.
    expect(screen.queryByText(/fine details of the output change/)).not.toBeInTheDocument();

    // §1-11: the fused-dequant row is REAL — it sits where the old mock did,
    // defaults to On since 2026-08-04 (backend §51 flipped the server default
    // after gates G1-G8), and BOTH buttons are enabled (no availability gate of
    // any kind).
    const fused = within(screen.getByRole("group", { name: "Fused GGUF Dequantization Kernel" }));
    expect(fused.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "true");
    expect(fused.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "false");
    expect(fused.getByRole("button", { name: "On" })).toBeEnabled();
    expect(fused.getByRole("button", { name: "Off" })).toBeEnabled();
    // Its note shows while it is ON — which, like block-swap prefetch, is now
    // the resting state.
    expect(screen.getByText(/how the model's compressed weights are unpacked/)).toBeInTheDocument();

    // §52 (2026-08-05): the VAE row is REAL now — the last mock in this
    // section. It defaults to the unmodified decoder (the server default), and
    // BOTH buttons are enabled: like the fused-kernel row it has no
    // availability gate of any kind. The display name is "PrunaVAED"; the API
    // value it sends stays `"prune_vaed"`.
    const vae = within(screen.getByRole("group", { name: "VAE (video decode)" }));
    expect(vae.getByRole("button", { name: "Default" })).toHaveAttribute("aria-pressed", "true");
    expect(vae.getByRole("button", { name: "PrunaVAED" })).toHaveAttribute("aria-pressed", "false");
    expect(vae.getByRole("button", { name: "Default" })).toBeEnabled();
    expect(vae.getByRole("button", { name: "PrunaVAED" })).toBeEnabled();
    // Its quality note only shows while PrunaVAED is actually selected.
    expect(screen.queryByText(/Output quality may be slightly reduced/)).not.toBeInTheDocument();
  });

  it("selecting PrunaVAED moves aria-pressed, shows the quality note, and persists to localStorage (§52)", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    const user = userEvent.setup();
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const vae = within(screen.getByRole("group", { name: "VAE (video decode)" }));
    await user.click(vae.getByRole("button", { name: "PrunaVAED" }));

    await waitFor(() => {
      expect(vae.getByRole("button", { name: "PrunaVAED" })).toHaveAttribute("aria-pressed", "true");
    });
    expect(vae.getByRole("button", { name: "Default" })).toHaveAttribute("aria-pressed", "false");
    expect(screen.getByText(/Output quality may be slightly reduced/)).toBeInTheDocument();

    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!)).toEqual({
        attentionBackend: "sdpa",
        blockSwapPrefetch: true,
        keepResident: false,
        fusedGgufDequantKernel: true,
        vaeMode: "prune_vaed",
        keepResidentEmbeddings: false,
        vram16Mode: true,
        piH3: "off",
        solVae: false,
        keepReferenceLatents: false,
        keepTextConditioning: false,
        sparkH3: false,
        sparkH3TopkPercent: 20,
        sparkH3FullSteps: 2,
        teCombinedRead: false,
        embedMp4Metadata: true,
      });
    });
    expect(readStoredAcceleration().vaeMode).toBe("prune_vaed");

    // Clicking Default again hides the note and flips aria-pressed back.
    await user.click(vae.getByRole("button", { name: "Default" }));
    await waitFor(() => {
      expect(vae.getByRole("button", { name: "Default" })).toHaveAttribute("aria-pressed", "true");
    });
    expect(screen.queryByText(/Output quality may be slightly reduced/)).not.toBeInTheDocument();
  });

  it("keeps the VAE row usable while block-swap prefetch is unavailable (no gate at all, §52)", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    // Prefetch reported unavailable — which DOES grey keep-resident out.
    renderPanel(bridge, vi.fn(), vi.fn(), { kind: "online", status: statusWithPrefetch(false) });

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const vae = within(screen.getByRole("group", { name: "VAE (video decode)" }));
    expect(vae.getByRole("button", { name: "Default" })).toBeEnabled();
    expect(vae.getByRole("button", { name: "PrunaVAED" })).toBeEnabled();
  });

  it("selecting sage moves aria-pressed, shows the seed-detail note, and persists to localStorage", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    const user = userEvent.setup();
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const attention = within(screen.getByRole("group", { name: "Attention" }));
    await user.click(attention.getByRole("button", { name: "sage attention" }));

    await waitFor(() => {
      expect(attention.getByRole("button", { name: "sage attention" })).toHaveAttribute("aria-pressed", "true");
    });
    expect(attention.getByRole("button", { name: "sdpa" })).toHaveAttribute("aria-pressed", "false");
    expect(screen.getByText(/With sage attention, fine details of the output change/)).toBeInTheDocument();

    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).attentionBackend).toBe("sage");
    });
    expect(readStoredAcceleration().attentionBackend).toBe("sage");
  });

  it("disables the sage button only when /status explicitly reports sage_available:false", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    renderPanel(bridge, vi.fn(), vi.fn(), { kind: "online", status: statusWithSage(false) });

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const attention = within(screen.getByRole("group", { name: "Attention" }));
    expect(attention.getByRole("button", { name: "sage attention" })).toBeDisabled();
    expect(attention.getByRole("button", { name: "sdpa" })).toBeEnabled();
  });

  it("leaves the sage button enabled while availability is unknown (no status / old backend)", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    // No /status at all yet.
    renderPanel(bridge, vi.fn(), vi.fn(), { kind: "checking" });
    await screen.findByDisplayValue("http://127.0.0.1:18620");
    expect(
      within(screen.getByRole("group", { name: "Attention" })).getByRole("button", { name: "sage attention" }),
    ).toBeEnabled();
  });

  it("leaves the sage button enabled against a pre-§43 backend with no acceleration block", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    renderPanel(bridge, vi.fn(), vi.fn(), { kind: "online", status: statusWithSage(undefined) });
    await screen.findByDisplayValue("http://127.0.0.1:18620");
    expect(
      within(screen.getByRole("group", { name: "Attention" })).getByRole("button", { name: "sage attention" }),
    ).toBeEnabled();
  });

  it("renders the block-swap prefetch row: on selected by default (post-S4), note shown", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const prefetch = within(screen.getByRole("group", { name: "Block-swap prefetch" }));
    expect(prefetch.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "true");
    expect(prefetch.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "false");
    expect(prefetch.getByRole("button", { name: "On" })).toBeEnabled();
    expect(prefetch.getByRole("button", { name: "Off" })).toBeEnabled();
    expect(screen.getByText(/only the transfer method changes/)).toBeInTheDocument();
  });

  it("selecting Off for block-swap prefetch moves aria-pressed, hides the note, and persists to localStorage", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    const user = userEvent.setup();
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const prefetch = within(screen.getByRole("group", { name: "Block-swap prefetch" }));
    await user.click(prefetch.getByRole("button", { name: "Off" }));

    await waitFor(() => {
      expect(prefetch.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "true");
    });
    expect(prefetch.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "false");
    expect(screen.queryByText(/only the transfer method changes/)).not.toBeInTheDocument();

    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!)).toEqual({
        attentionBackend: "sdpa",
        blockSwapPrefetch: false,
        keepResident: false,
        fusedGgufDequantKernel: true,
        vaeMode: "default",
        keepResidentEmbeddings: false,
        vram16Mode: true,
        piH3: "off",
        solVae: false,
        keepReferenceLatents: false,
        keepTextConditioning: false,
        sparkH3: false,
        sparkH3TopkPercent: 20,
        sparkH3FullSteps: 2,
        teCombinedRead: false,
        embedMp4Metadata: true,
      });
    });
    expect(readStoredAcceleration().blockSwapPrefetch).toBe(false);

    // Clicking On again restores the note and flips aria-pressed back.
    await user.click(prefetch.getByRole("button", { name: "On" }));
    await waitFor(() => {
      expect(prefetch.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "true");
    });
    expect(screen.getByText(/only the transfer method changes/)).toBeInTheDocument();
  });

  it("disables only the On button when /status explicitly reports block_swap_prefetch_available:false", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    renderPanel(bridge, vi.fn(), vi.fn(), { kind: "online", status: statusWithPrefetch(false) });

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const prefetch = within(screen.getByRole("group", { name: "Block-swap prefetch" }));
    expect(prefetch.getByRole("button", { name: "On" })).toBeDisabled();
    expect(prefetch.getByRole("button", { name: "On" })).toHaveAttribute(
      "title",
      "The server is not running with block swap, so this has no effect.",
    );
    // Off must always stay clickable — it never has a "this has no effect" state.
    expect(prefetch.getByRole("button", { name: "Off" })).toBeEnabled();
  });

  it("leaves both block-swap prefetch buttons enabled while availability is unknown (no status / old backend)", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    renderPanel(bridge, vi.fn(), vi.fn(), { kind: "checking" });
    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const prefetch = within(screen.getByRole("group", { name: "Block-swap prefetch" }));
    expect(prefetch.getByRole("button", { name: "On" })).toBeEnabled();
    expect(prefetch.getByRole("button", { name: "Off" })).toBeEnabled();
  });

  it("leaves both block-swap prefetch buttons enabled against a pre-§44 backend with no availability field", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    renderPanel(bridge, vi.fn(), vi.fn(), { kind: "online", status: statusWithPrefetch(undefined) });
    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const prefetch = within(screen.getByRole("group", { name: "Block-swap prefetch" }));
    expect(prefetch.getByRole("button", { name: "On" })).toBeEnabled();
    expect(prefetch.getByRole("button", { name: "Off" })).toBeEnabled();
  });

  // Keep-resident (2026-08-02, backend §48). The mirror image of the prefetch
  // row above: the server default is OFF, so the note is HIDDEN at rest and
  // appears only once the user opts in.
  const KEEP_RESIDENT_GROUP = "Keep the model skeleton resident (cache between jobs)";
  /** §1-11 (2026-08-04): the fused GGUF dequantization kernel row's label. */
  const FUSED_KERNEL_GROUP = "Fused GGUF Dequantization Kernel";

  it("renders the keep-resident row: off selected by default, no note shown", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const keepResident = within(screen.getByRole("group", { name: KEEP_RESIDENT_GROUP }));
    expect(keepResident.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "true");
    expect(keepResident.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "false");
    expect(screen.queryByText(/64GB or more of memory recommended/)).not.toBeInTheDocument();
  });

  it("selecting On for keep-resident moves aria-pressed, shows the note, and persists to localStorage", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    const user = userEvent.setup();
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const keepResident = within(screen.getByRole("group", { name: KEEP_RESIDENT_GROUP }));
    await user.click(keepResident.getByRole("button", { name: "On" }));

    await waitFor(() => {
      expect(keepResident.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "true");
    });
    expect(keepResident.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "false");
    expect(screen.getByText(/64GB or more of memory recommended/)).toBeInTheDocument();

    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!)).toEqual({
        attentionBackend: "sdpa",
        blockSwapPrefetch: true,
        keepResident: true,
        fusedGgufDequantKernel: true,
        vaeMode: "default",
        keepResidentEmbeddings: false,
        vram16Mode: true,
        piH3: "off",
        solVae: false,
        keepReferenceLatents: false,
        keepTextConditioning: false,
        sparkH3: false,
        sparkH3TopkPercent: 20,
        sparkH3FullSteps: 2,
        teCombinedRead: false,
        embedMp4Metadata: true,
      });
    });
    expect(readStoredAcceleration().keepResident).toBe(true);

    // Clicking Off again hides the note and flips aria-pressed back.
    await user.click(keepResident.getByRole("button", { name: "Off" }));
    await waitFor(() => {
      expect(keepResident.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "true");
    });
    expect(screen.queryByText(/64GB or more of memory recommended/)).not.toBeInTheDocument();
  });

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

  it("greys keep-resident out when /status explicitly reports block_swap_prefetch_available:false", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    // The capability half of the rule: the local prefetch toggle is still at
    // its default (on), but the server says prefetch does nothing here.
    renderPanel(bridge, vi.fn(), vi.fn(), { kind: "online", status: statusWithPrefetch(false) });

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const keepResident = within(screen.getByRole("group", { name: KEEP_RESIDENT_GROUP }));
    expect(keepResident.getByRole("button", { name: "On" })).toBeDisabled();
    expect(keepResident.getByRole("button", { name: "Off" })).toBeDisabled();
    expect(keepResident.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "true");
    expect(keepResident.getByRole("button", { name: "On" })).toHaveAttribute(
      "title",
      KEEP_RESIDENT_PREFETCH_TOOLTIP,
    );
  });

  it("leaves keep-resident clickable while prefetch availability is unknown (offline / pre-§44 backend)", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    renderPanel(bridge, vi.fn(), vi.fn(), { kind: "checking" });

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const keepResident = within(screen.getByRole("group", { name: KEEP_RESIDENT_GROUP }));
    expect(keepResident.getByRole("button", { name: "On" })).toBeEnabled();
    expect(keepResident.getByRole("button", { name: "Off" })).toBeEnabled();
    expect(keepResident.getByRole("button", { name: "On" })).not.toHaveAttribute("title");
  });

  // §1-11 (2026-08-04): the fused GGUF dequantization kernel row. Unlike
  // keep-resident above it is gated on NOTHING, so there is no "greyed out"
  // case to test — only the click/persist round-trip.
  it("selecting Off for the fused dequant kernel moves aria-pressed, hides the note, and persists", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    const user = userEvent.setup();
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const fused = within(screen.getByRole("group", { name: FUSED_KERNEL_GROUP }));
    await user.click(fused.getByRole("button", { name: "Off" }));

    await waitFor(() => {
      expect(fused.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "true");
    });
    expect(fused.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "false");
    expect(screen.queryByText(/how the model's compressed weights are unpacked/)).not.toBeInTheDocument();

    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!)).toEqual({
        attentionBackend: "sdpa",
        blockSwapPrefetch: true,
        keepResident: false,
        fusedGgufDequantKernel: false,
        vaeMode: "default",
        keepResidentEmbeddings: false,
        vram16Mode: true,
        piH3: "off",
        solVae: false,
        keepReferenceLatents: false,
        keepTextConditioning: false,
        sparkH3: false,
        sparkH3TopkPercent: 20,
        sparkH3FullSteps: 2,
        teCombinedRead: false,
        embedMp4Metadata: true,
      });
    });
    expect(readStoredAcceleration().fusedGgufDequantKernel).toBe(false);

    // Clicking On again restores the note and flips aria-pressed back.
    await user.click(fused.getByRole("button", { name: "On" }));
    await waitFor(() => {
      expect(fused.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "true");
    });
    expect(screen.getByText(/how the model's compressed weights are unpacked/)).toBeInTheDocument();
  });

  // 台帳 §1-101 (2026-10-18): VRAM 16GB mode. Same shape as the fused-kernel
  // row: default ON, note only while ON, no gate, OFF persists.
  it("VRAM 16GB mode defaults to ON with its note; selecting OFF hides the note and persists", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    const user = userEvent.setup();
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const vram16 = within(screen.getByRole("group", { name: "VRAM 16GB mode" }));
    expect(vram16.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "true");
    expect(vram16.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "false");
    expect(screen.getByText(/Splits the denoising computation so the job fits in 16GB of VRAM/)).toBeInTheDocument();

    await user.click(vram16.getByRole("button", { name: "Off" }));
    await waitFor(() => {
      expect(vram16.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "true");
    });
    expect(screen.queryByText(/Splits the denoising computation so the job fits in 16GB of VRAM/)).not.toBeInTheDocument();
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!)).toEqual({
        attentionBackend: "sdpa",
        blockSwapPrefetch: true,
        keepResident: false,
        fusedGgufDequantKernel: true,
        vaeMode: "default",
        keepResidentEmbeddings: false,
        vram16Mode: false,
        piH3: "off",
        solVae: false,
        keepReferenceLatents: false,
        keepTextConditioning: false,
        sparkH3: false,
        sparkH3TopkPercent: 20,
        sparkH3FullSteps: 2,
        teCombinedRead: false,
        embedMp4Metadata: true,
      });
    });
    expect(readStoredAcceleration().vram16Mode).toBe(false);
  });

  // 台帳 §1-297: "Keep reference latents resident (MiniMax H3)". Default OFF,
  // note only while ON, no gate, ON persists.
  it("Keep reference latents defaults to OFF without its note; selecting ON shows the note and persists", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    const user = userEvent.setup();
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const row = within(screen.getByRole("group", { name: KEEP_REFERENCE_LATENTS_LABEL }));
    expect(row.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "true");
    expect(row.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "false");
    expect(screen.queryByText(KEEP_REFERENCE_LATENTS_NOTE_EN)).not.toBeInTheDocument();

    await user.click(row.getByRole("button", { name: "On" }));
    await waitFor(() => {
      expect(row.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "true");
    });
    const note = screen.getByText(KEEP_REFERENCE_LATENTS_NOTE_EN);
    expect(note).toHaveClass("field-hint");
    await waitFor(() => {
      expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!)).toEqual({
        attentionBackend: "sdpa",
        blockSwapPrefetch: true,
        keepResident: false,
        fusedGgufDequantKernel: true,
        vaeMode: "default",
        keepResidentEmbeddings: false,
        vram16Mode: true,
        piH3: "off",
        solVae: false,
        keepReferenceLatents: true,
        keepTextConditioning: false,
        sparkH3: false,
        sparkH3TopkPercent: 20,
        sparkH3FullSteps: 2,
        teCombinedRead: false,
        embedMp4Metadata: true,
      });
    });

    await user.click(row.getByRole("button", { name: "Off" }));
    await waitFor(() => {
      expect(row.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "true");
    });
    expect(screen.queryByText(KEEP_REFERENCE_LATENTS_NOTE_EN)).not.toBeInTheDocument();
    expect(readStoredAcceleration().keepReferenceLatents).toBe(false);
  });

  it("Keep reference latents reads the owner's Japanese wording in Japanese, and restores a stored ON", async () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "ja");
    window.localStorage.setItem(ACCELERATION_STORAGE_KEY, JSON.stringify({ keepReferenceLatents: true }));
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const row = within(screen.getByRole("group", { name: "参照素材の潜在の常駐（MiniMax H3）" }));
    expect(row.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "true");
    expect(
      screen.getByText(
        "メインメモリ64GB以上を推奨。参照画像・参照動画・参照音声を符号化した結果をメインメモリに保持し、同じ参照素材を使う次の生成と、Chainedの後続クリップで符号化を省きます。生成結果は変わりません。",
      ),
    ).toBeInTheDocument();
  });

  // 台帳 §1-298: "Text encoder conditioning cache". Default OFF,
  // note only while ON, no gate, ON persists.
  it("Text encoder conditioning cache defaults to OFF without its note; selecting ON shows the note and persists", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    const user = userEvent.setup();
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const row = within(screen.getByRole("group", { name: KEEP_TEXT_CONDITIONING_LABEL }));
    expect(row.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "true");
    expect(row.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "false");
    expect(screen.queryByText(KEEP_TEXT_CONDITIONING_NOTE_EN)).not.toBeInTheDocument();

    await user.click(row.getByRole("button", { name: "On" }));
    await waitFor(() => {
      expect(row.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "true");
    });
    expect(screen.getByText(KEEP_TEXT_CONDITIONING_NOTE_EN)).toHaveClass("field-hint");
    await waitFor(() => {
      expect(readStoredAcceleration().keepTextConditioning).toBe(true);
    });
    // The reference-latents row is untouched by this one.
    expect(readStoredAcceleration().keepReferenceLatents).toBe(false);

    await user.click(row.getByRole("button", { name: "Off" }));
    await waitFor(() => {
      expect(row.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "true");
    });
    expect(screen.queryByText(KEEP_TEXT_CONDITIONING_NOTE_EN)).not.toBeInTheDocument();
    expect(readStoredAcceleration().keepTextConditioning).toBe(false);
  });

  it("Text encoder conditioning cache reads the owner's Japanese wording in Japanese, and restores a stored ON", async () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "ja");
    window.localStorage.setItem(ACCELERATION_STORAGE_KEY, JSON.stringify({ keepTextConditioning: true }));
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const row = within(screen.getByRole("group", { name: "テキストエンコーダーの条件付けのキャッシュ" }));
    expect(row.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "true");
    expect(
      screen.getByText(
        "テキストエンコーダーの出力する条件付けをキャッシュして使い回すことで、生成を高速化します。メモリ64GB以上推奨（※キャッシュをメインメモリに置くため。LTX は 1 件 約 13MB。MiniMax H3 はプロンプトだけなら 1 件 1MB 未満、参照素材が多いと 1 件で数百 MB。Chained ではクリップごとに持ちます）",
      ),
    ).toBeInTheDocument();
  });

  it("the two memory rows are independent: switching one leaves the other's value and note alone", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    const user = userEvent.setup();
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const latents = within(screen.getByRole("group", { name: KEEP_REFERENCE_LATENTS_LABEL }));
    const conditioning = within(screen.getByRole("group", { name: KEEP_TEXT_CONDITIONING_LABEL }));

    await user.click(latents.getByRole("button", { name: "On" }));
    await waitFor(() => expect(readStoredAcceleration().keepReferenceLatents).toBe(true));
    expect(readStoredAcceleration().keepTextConditioning).toBe(false);
    expect(conditioning.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.queryByText(KEEP_TEXT_CONDITIONING_NOTE_EN)).not.toBeInTheDocument();

    await user.click(conditioning.getByRole("button", { name: "On" }));
    await waitFor(() => expect(readStoredAcceleration().keepTextConditioning).toBe(true));
    expect(readStoredAcceleration().keepReferenceLatents).toBe(true);
    expect(screen.getByText(KEEP_REFERENCE_LATENTS_NOTE_EN)).toBeInTheDocument();
    expect(screen.getByText(KEEP_TEXT_CONDITIONING_NOTE_EN)).toBeInTheDocument();

    await user.click(latents.getByRole("button", { name: "Off" }));
    await waitFor(() => expect(readStoredAcceleration().keepReferenceLatents).toBe(false));
    expect(readStoredAcceleration().keepTextConditioning).toBe(true);
    expect(conditioning.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.queryByText(KEEP_REFERENCE_LATENTS_NOTE_EN)).not.toBeInTheDocument();
    expect(screen.getByText(KEEP_TEXT_CONDITIONING_NOTE_EN)).toBeInTheDocument();
  });

  // 台帳 §1-303: "Text encoder combined read". Default OFF, note only while ON,
  // no gate, ON persists. The explanation is FOUR lines in ONE paragraph; only
  // the first half of the third line (the long-reference-video warning) is red
  // bold, its parenthetical stays plain.
  /** The ON-only paragraph: one <p class="field-hint"> reading note, BR,
   * negative remark, BR, <strong> warning, plain detail, BR, experimental
   * remark — and no second paragraph. */
  function expectTeCombinedReadParagraph(lines: {
    note: string;
    negative: string;
    longVideo: string;
    longVideoDetail: string;
    experimental: string;
  }) {
    const { note, negative, longVideo, longVideoDetail, experimental } = lines;
    const paragraph = screen.getByText(
      (_content, element) =>
        element?.tagName === "P" &&
        element.textContent === `${note}${negative}${longVideo}${longVideoDetail}${experimental}`,
    );
    expect(paragraph.tagName).toBe("P");
    expect(paragraph).toHaveClass("field-hint");
    expect(paragraph).not.toHaveClass("field-hint-error");
    expect(paragraph.querySelectorAll("br")).toHaveLength(3);
    const strongs = paragraph.querySelectorAll("strong");
    expect(strongs).toHaveLength(1);
    expect(strongs[0]).toHaveClass("field-hint-error");
    expect(strongs[0]?.textContent).toBe(longVideo);
    expect(paragraph.childNodes.length).toBe(8);
    expect(paragraph.childNodes[0]?.nodeName).toBe("#text");
    expect(paragraph.childNodes[0]?.textContent).toBe(note);
    expect(paragraph.childNodes[1]?.nodeName).toBe("BR");
    expect(paragraph.childNodes[2]?.nodeName).toBe("#text");
    expect(paragraph.childNodes[2]?.textContent).toBe(negative);
    expect(paragraph.childNodes[3]?.nodeName).toBe("BR");
    expect(paragraph.childNodes[4]).toBe(strongs[0]);
    // The parenthetical is a plain text node OUTSIDE the <strong>.
    expect(paragraph.childNodes[5]?.nodeName).toBe("#text");
    expect(paragraph.childNodes[5]?.textContent).toBe(longVideoDetail);
    expect(strongs[0]?.textContent).not.toContain(longVideoDetail);
    expect(paragraph.childNodes[6]?.nodeName).toBe("BR");
    expect(paragraph.childNodes[7]?.nodeName).toBe("#text");
    expect(paragraph.childNodes[7]?.textContent).toBe(experimental);
  }

  it("Text encoder combined read sits right under the conditioning cache, defaults to OFF without its note; ON shows the four lines in one paragraph and persists", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    const user = userEvent.setup();
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const groups = screen.getAllByRole("group").map((g) => g.getAttribute("aria-label"));
    expect(groups.indexOf(TE_COMBINED_READ_LABEL)).toBe(groups.indexOf(KEEP_TEXT_CONDITIONING_LABEL) + 1);
    const row = within(screen.getByRole("group", { name: TE_COMBINED_READ_LABEL }));
    expect(row.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "true");
    expect(row.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "false");
    expect(screen.queryByText(TE_COMBINED_READ_NOTE_EN, { exact: false })).not.toBeInTheDocument();
    expect(screen.queryByText(TE_COMBINED_READ_EXPERIMENTAL_EN, { exact: false })).not.toBeInTheDocument();

    await user.click(row.getByRole("button", { name: "On" }));
    await waitFor(() => {
      expect(row.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "true");
    });
    expectTeCombinedReadParagraph({
      note: TE_COMBINED_READ_NOTE_EN,
      negative: TE_COMBINED_READ_NEGATIVE_EN,
      longVideo: TE_COMBINED_READ_LONG_VIDEO_EN,
      longVideoDetail: TE_COMBINED_READ_LONG_VIDEO_DETAIL_EN,
      experimental: TE_COMBINED_READ_EXPERIMENTAL_EN,
    });
    await waitFor(() => {
      expect(readStoredAcceleration().teCombinedRead).toBe(true);
    });
    // The conditioning-cache row is untouched by this one.
    expect(readStoredAcceleration().keepTextConditioning).toBe(false);

    await user.click(row.getByRole("button", { name: "Off" }));
    await waitFor(() => {
      expect(row.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "true");
    });
    expect(screen.queryByText(TE_COMBINED_READ_NOTE_EN, { exact: false })).not.toBeInTheDocument();
    expect(screen.queryByText(TE_COMBINED_READ_NEGATIVE_EN, { exact: false })).not.toBeInTheDocument();
    expect(screen.queryByText(TE_COMBINED_READ_LONG_VIDEO_EN, { exact: false })).not.toBeInTheDocument();
    expect(screen.queryByText(TE_COMBINED_READ_EXPERIMENTAL_EN, { exact: false })).not.toBeInTheDocument();
    expect(readStoredAcceleration().teCombinedRead).toBe(false);
  });

  it("Text encoder combined read reads the owner's Japanese wording in Japanese, and restores a stored ON", async () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "ja");
    window.localStorage.setItem(ACCELERATION_STORAGE_KEY, JSON.stringify({ teCombinedRead: true }));
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const row = within(screen.getByRole("group", { name: "テキストエンコーダーのまとめ読み" }));
    expect(row.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "true");
    expectTeCombinedReadParagraph({
      note: "Chainedのテキストエンコーダーの処理を、全クリップまとめて1回で処理します。",
      negative: "※Singleでもネガティブプロンプトがある場合、通常は2回あるテキストエンコーダーの処理を1回にまとめます。",
      longVideo: "※長い参照動画がある場合、生成が遅くなる可能性があります。",
      longVideoDetail: "（RTX 4070 ti SUPERの場合、8秒以上の参照動画）",
      experimental: "※実験的機能：RTX 4070 ti SUPERでのみ実機検証しています。",
    });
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

  it("Fast VAE's pi-H3 note and warning read the owner's Japanese wording in Japanese", async () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "ja");
    window.localStorage.setItem(ACCELERATION_STORAGE_KEY, JSON.stringify({ piH3: "2steps" }));
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const row = within(screen.getByRole("group", { name: "Fast VAE" }));
    // The labels are the same literals in Japanese.
    expect(row.getAllByRole("button").map((b) => b.textContent)).toEqual(FAST_VAE_LABELS);
    expect(row.getByRole("button", { name: "pi-H3(v1) 2s" })).toHaveAttribute("aria-pressed", "true");
    expectPiH3Paragraph(
      "pi-H3 v1.0 の 2 ステップ版で生成します。",
      "生成が高速になる代わりに、動画の品質は劣化します。",
      "pi-H3はTurbo LoRAやTurboモデルとの併用は非推奨です。",
      "",
    );
  });

  it.each([
    { piH3: "4steps", note: "pi-H3 v1.0 の 4 ステップ版で生成します。" },
    { piH3: "v15_4steps", note: "pi-H3 v1.5 の 4 ステップ版で生成します。" },
    { piH3: "v15_2steps", note: "pi-H3 v1.5 の 2 ステップ版で生成します。" },
  ])("Fast VAE's $piH3 note reads the owner's Japanese wording, with the same warning", async ({ piH3, note }) => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "ja");
    window.localStorage.setItem(ACCELERATION_STORAGE_KEY, JSON.stringify({ piH3 }));
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    expectPiH3Paragraph(
      note,
      "生成が高速になる代わりに、動画の品質は劣化します。",
      "pi-H3はTurbo LoRAやTurboモデルとの併用は非推奨です。",
      "",
    );
  });

  it("Fast VAE's Sol note reads the owner's Japanese wording verbatim, with no warning", async () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "ja");
    window.localStorage.setItem(ACCELERATION_STORAGE_KEY, JSON.stringify({ solVae: true }));
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const row = within(screen.getByRole("group", { name: "Fast VAE" }));
    expect(row.getByRole("button", { name: "Sol" })).toHaveAttribute("aria-pressed", "true");
    expect(row.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "false");
    expect(
      screen.getByText(
        "軽量化した復元処理（Sol-H3-VAE）で生成を高速化します。出力品質がわずかに低下する可能性があります。Solを使えない場合（動画が長すぎる等）には、代わりに通常のVAEが使われます。",
      ),
    ).toBeInTheDocument();
    expect(screen.queryByText("pi-H3はTurbo LoRAやTurboモデルとの併用は非推奨です。")).not.toBeInTheDocument();
  });

  it("hides the Fast VAE row and its notes on an engine that refuses pi_h3 / sol_vae", async () => {
    window.localStorage.setItem(ACCELERATION_STORAGE_KEY, JSON.stringify({ piH3: "4steps" }));
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    renderPanel(bridge, vi.fn(), vi.fn(), { kind: "online", status: statusWithSage(true) }, "", true);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    expect(screen.queryByRole("group", { name: "Fast VAE" })).not.toBeInTheDocument();
    expect(screen.queryByText("pi-H3 v1.0 4steps model.")).not.toBeInTheDocument();
    expect(screen.queryByText(PI_H3_WARNING)).not.toBeInTheDocument();
    // The neighbouring row is still there.
    expect(screen.getByRole("group", { name: "VRAM 16GB mode" })).toBeInTheDocument();
  });

  // §3-164 (2026-09-24): the Output group's one row, between Acceleration and
  // the backend URL field.
  it("the Output row defaults to ON, and selecting OFF moves aria-pressed and persists", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    const user = userEvent.setup();
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    expect(screen.getByText("Metadata output:")).toBeInTheDocument();
    const embed = within(
      screen.getByRole("group", { name: "Write generation conditions into the generated mp4 as metadata" }),
    );
    expect(embed.getByRole("button", { name: "On" })).toHaveAttribute("aria-pressed", "true");

    await user.click(embed.getByRole("button", { name: "Off" }));

    await waitFor(() => {
      expect(embed.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "true");
    });
    await waitFor(() => {
      expect(readStoredAcceleration().embedMp4Metadata).toBe(false);
    });
  });

  it("keeps the fused dequant kernel row usable while block-swap prefetch is off (no gate at all)", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    const user = userEvent.setup();
    // Prefetch reported unavailable — which DOES grey keep-resident out.
    renderPanel(bridge, vi.fn(), vi.fn(), { kind: "online", status: statusWithPrefetch(false) });

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    expect(
      within(screen.getByRole("group", { name: KEEP_RESIDENT_GROUP })).getByRole("button", { name: "On" }),
    ).toBeDisabled();

    const fused = within(screen.getByRole("group", { name: FUSED_KERNEL_GROUP }));
    expect(fused.getByRole("button", { name: "Off" })).toBeEnabled();
    expect(fused.getByRole("button", { name: "Off" })).not.toHaveAttribute("title");
    // Click the button that actually MOVES the row (the default is On), so a
    // silently-frozen control cannot pass this test.
    await user.click(fused.getByRole("button", { name: "Off" }));
    await waitFor(() => {
      expect(fused.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "true");
    });
  });

  it("shows no comfort-limit section while no base model's engine is known", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    // The raw /config viewer below it IS there, so this is "the section is
    // absent", not "the config never arrived".
    await screen.findByText("Raw /config");
    expect(screen.queryByText("Comfort-limit guide")).not.toBeInTheDocument();
  });

  it("shows the comfort-limit table, its scroll wrapper and one column per weight class for an engine that has one", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    const { container } = renderPanel(bridge, vi.fn(), vi.fn(), undefined, "ltx25");

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    expect(await screen.findByText("Comfort-limit guide")).toBeInTheDocument();
    expect(container.querySelector(".comfort-table-scroll")).not.toBeNull();
    // §1-31: the resolution header, the 2.3 default table, then 2 families ×
    // 3 weight classes — in that order.
    expect(screen.getAllByRole("columnheader").map((th) => th.textContent)).toEqual([
      "Resolution",
      "2.3 4-bit default",
      "2.3 4-bit all on",
      "2.3 8-bit",
      "2.3 Q6_K all on",
      "2.5 4-bit",
      "2.5 8-bit",
      "2.5 Q6_K",
    ]);
    // The old hand-written fp8 / Q6 columns are gone.
    expect(screen.queryByRole("columnheader", { name: "2.5 fp8" })).not.toBeInTheDocument();
    expect(screen.queryByRole("columnheader", { name: "2.3 fp8 (default)" })).not.toBeInTheDocument();
    // The hint above the table (owner wording 2026-10-06).
    expect(
      screen.getByText(
        "A rough guide to the frame counts that avoid the slowdown caused by VRAM overflow (see COMFORT_LIMIT_TABLE.md for details).",
      ),
    ).toBeInTheDocument();
    // The 1280x768 row: 2.3 default 273, then the served lines (the mock
    // mirrors the fallback table).
    const row = screen.getByRole("cell", { name: "1280x768" }).closest("tr");
    expect(Array.from(row?.querySelectorAll("td") ?? []).map((td) => td.textContent)).toEqual([
      "1280x768",
      "273",
      "345",
      "265",
      "353",
      "377",
      "313",
      "353",
    ]);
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

  it("a non-422 model-load failure keeps the generic hint, not the server's detail", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    rejectPipelineLoad(bridge, 500, {
      code: "PIPELINE_LOAD_FAILED",
      message: "pipeline load failed",
      detail: "RuntimeError: CUDA out of memory",
    });
    const user = userEvent.setup();
    renderPanel(bridge);

    const loadButton = await screen.findByRole("button", { name: "Load selected models" });
    await waitFor(() => expect(loadButton).toBeEnabled());
    await user.click(loadButton);

    expect(
      await screen.findByText(
        "Model load failed: Failed to load the model pipeline. Check the server's VRAM and logs, then retry.",
      ),
    ).toBeInTheDocument();
    expect(screen.queryByText(/CUDA out of memory/)).not.toBeInTheDocument();
  });

  it("closing calls onClose", async () => {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    const user = userEvent.setup();
    const { onClose } = renderPanel(bridge);

    await screen.findByDisplayValue("http://127.0.0.1:18620");
    const closeButton = screen.getByRole("button", { name: /^close$/i });
    await user.click(closeButton);

    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it.each([
    {
      lang: "en" as const,
      expectedSpecialGroups: new Map<string, readonly string[]>([
        ["Language", ["English", "日本語"]],
        ["Theme", ["Dark", "Light"]],
        ["Match Gen video size to the...", ["panel", "project", "materials"]],
        ["Match Gen video FPS to the...", ["panel", "project", "materials"]],
        ["Attention", ["sdpa", "sage attention"]],
        ["VAE (video decode)", ["Default", "PrunaVAED"]],
        // Ruling 118 ⑥: six buttons (three rows inside the one group) — Off
        // still comes first.
        ["Fast VAE", FAST_VAE_LABELS],
        ["Spark-H3", ["Off", "Spark-H3"]],
      ]),
    },
    {
      lang: "ja" as const,
      expectedSpecialGroups: new Map<string, readonly string[]>([
        ["言語", ["English", "日本語"]],
        ["テーマ", ["ダーク", "ライト"]],
        ["サイズはどれに合わせる？", ["操作パネル", "プロジェクト", "素材"]],
        ["fpsはどれに合わせる？", ["操作パネル", "プロジェクト", "素材"]],
        ["Attention機構の実装", ["sdpa", "sage attention"]],
        ["VAE（映像の復元処理）", ["標準", "PrunaVAED"]],
        ["Fast VAE", FAST_VAE_LABELS],
        ["Spark-H3", ["Off", "Spark-H3"]],
      ]),
    },
  ])(
    "keeps every 2-option toggle in Off/On order and avoids legacy ON/OFF/off labels ($lang)",
    async ({ lang, expectedSpecialGroups }) => {
      if (lang === "ja") {
        window.localStorage.setItem(LANG_STORAGE_KEY, "ja");
      }
      const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
      renderPanel(bridge);

      await screen.findByDisplayValue("http://127.0.0.1:18620");

      const groups = screen.getAllByRole("group");
      const seenSpecialLabels = new Set<string>();
      const onOffGroupLabels: string[] = [];

      for (const group of groups) {
        const label = group.getAttribute("aria-label");
        expect(label).toBeTruthy();
        if (label === null) continue;

        const buttonLabels = within(group)
          .getAllByRole("button")
          .map((button) => button.textContent);

        const expectedSpecial = expectedSpecialGroups.get(label);
        if (expectedSpecial !== undefined) {
          expect(seenSpecialLabels.has(label)).toBe(false);
          expect({ label, buttons: buttonLabels }).toEqual({ label, buttons: expectedSpecial });
          seenSpecialLabels.add(label);
        } else {
          expect({ label, buttons: buttonLabels }).toEqual({ label, buttons: ["Off", "On"] });
          onOffGroupLabels.push(label);
        }
      }

      expect(groups).toHaveLength(17);
      expect(seenSpecialLabels.size).toBe(expectedSpecialGroups.size);
      expect(onOffGroupLabels).toHaveLength(9);

      const forbiddenLabels = new Set(["ON", "OFF", "off"]);
      const allButtonLabels = screen.getAllByRole("button").map((button) => button.textContent?.trim() ?? "");
      expect(allButtonLabels.filter((text) => forbiddenLabels.has(text))).toEqual([]);
    },
  );
});

/** 裁定 113: the "Off / Spark-H3" row under the Attention row and its two
 * sliders (MINIMAX_H3_DESIGN §6.11). */
describe("SettingsPanel — Spark-H3", () => {
  beforeEach(() => {
    window.localStorage.removeItem(LANG_STORAGE_KEY);
    window.localStorage.removeItem(ACCELERATION_STORAGE_KEY);
  });

  function statusWithSpark(available: boolean | undefined): StatusResponse {
    return {
      ...statusWithSage(true),
      acceleration: {
        attention_backends: ["sdpa", "sage"],
        sage_available: true,
        ...(available === undefined ? {} : { spark_h3_available: available }),
      },
    };
  }

  async function open(
    status: ServerStatusState = { kind: "online", status: statusWithSpark(true) },
    sparkH3Unsupported = false,
  ) {
    const bridge = createMockBridge({ delayMs: 0, baseUrl: "http://127.0.0.1:18620" });
    const rendered = renderPanel(bridge, vi.fn(), vi.fn(), status, "", false, sparkH3Unsupported);
    await screen.findByDisplayValue("http://127.0.0.1:18620");
    return rendered;
  }

  const NOTE_EN = 'For "Full-attention steps", about 20% of the total steps is a good guide (1 for 4 denoising steps, 2 for 8, 4 for 20).';

  it("shows the row with off selected and no sliders by default", async () => {
    await open();
    const row = within(screen.getByRole("group", { name: "Spark-H3" }));
    expect(row.getByRole("button", { name: "Off" })).toHaveAttribute("aria-pressed", "true");
    expect(row.getByRole("button", { name: "Spark-H3" })).toHaveAttribute("aria-pressed", "false");
    expect(row.getByRole("button", { name: "Spark-H3" })).toBeEnabled();
    expect(screen.queryByRole("slider", { name: /^Full-attention ratio/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("slider", { name: /^Full-attention steps/ })).not.toBeInTheDocument();
    expect(screen.queryByText(NOTE_EN)).not.toBeInTheDocument();
  });

  it("sits right under the sdpa / sage attention row, inside the same Attention field", async () => {
    await open();
    const attention = screen.getByRole("group", { name: "Attention" });
    const spark = screen.getByRole("group", { name: "Spark-H3" });
    expect(attention.nextElementSibling).toBe(spark);
    expect(spark.parentElement).toBe(attention.parentElement);
  });

  it("an unusable environment greys the button but keeps a stored Spark-H3 on (selected, sliders shown)", async () => {
    window.localStorage.setItem(ACCELERATION_STORAGE_KEY, JSON.stringify({ sparkH3: true }));
    await open({ kind: "online", status: statusWithSpark(false) });
    const spark = within(screen.getByRole("group", { name: "Spark-H3" })).getByRole("button", { name: "Spark-H3" });
    expect(spark).toBeDisabled();
    expect(spark).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("slider", { name: /^Full-attention ratio/ })).toBeInTheDocument();
    expect(readStoredAcceleration().sparkH3).toBe(true);
  });

  it("is hidden outright on an engine that publishes spark_h3", async () => {
    window.localStorage.setItem(ACCELERATION_STORAGE_KEY, JSON.stringify({ sparkH3: true }));
    await open(undefined, true);
    expect(screen.queryByRole("group", { name: "Spark-H3" })).not.toBeInTheDocument();
    expect(screen.queryByRole("slider", { name: /^Full-attention ratio/ })).not.toBeInTheDocument();
  });

  it("greys the Spark-H3 button with a tooltip only on an explicit spark_h3_available:false", async () => {
    await open({ kind: "online", status: statusWithSpark(false) });
    const row = within(screen.getByRole("group", { name: "Spark-H3" }));
    const spark = row.getByRole("button", { name: "Spark-H3" });
    expect(spark).toBeDisabled();
    expect(spark).toHaveAttribute("title", "Spark-H3 is not available in this environment.");
    expect(row.getByRole("button", { name: "Off" })).toBeEnabled();
  });

  it("leaves the Spark-H3 button usable while there is no status yet", async () => {
    await open({ kind: "checking" });
    const spark = within(screen.getByRole("group", { name: "Spark-H3" })).getByRole("button", { name: "Spark-H3" });
    expect(spark).toBeEnabled();
    expect(spark).not.toHaveAttribute("title");
  });

  it("leaves the Spark-H3 button usable against a backend with no spark_h3_available field", async () => {
    await open({ kind: "online", status: statusWithSpark(undefined) });
    const spark = within(screen.getByRole("group", { name: "Spark-H3" })).getByRole("button", { name: "Spark-H3" });
    expect(spark).toBeEnabled();
    expect(spark).not.toHaveAttribute("title");
  });

  it("selecting Spark-H3 shows the two sliders (ranges, defaults, markers, note) and persists", async () => {
    const user = userEvent.setup();
    await open();
    await user.click(within(screen.getByRole("group", { name: "Spark-H3" })).getByRole("button", { name: "Spark-H3" }));

    const ratio = screen.getByRole("slider", { name: /^Full-attention ratio/ });
    expect(ratio).toHaveAttribute("min", "1");
    expect(ratio).toHaveAttribute("max", "50");
    expect(ratio).toHaveAttribute("step", "1");
    expect(ratio).toHaveValue("20");
    const steps = screen.getByRole("slider", { name: /^Full-attention steps/ });
    expect(steps).toHaveAttribute("min", "0");
    expect(steps).toHaveAttribute("max", "10");
    expect(steps).toHaveAttribute("step", "1");
    expect(steps).toHaveValue("2");

    // Two markers, both on the ratio slider, at 10 and 20, drawn like the
    // comfort marker; none on the steps slider.
    const markers = Array.from(document.querySelectorAll<HTMLElement>("[data-size-marker]"));
    expect(markers.map((m) => m.dataset.markerValue)).toEqual(["10", "20"]);
    for (const marker of markers) {
      expect(marker).toHaveClass("size-marker", "size-marker-comfort");
      expect(marker).toHaveAttribute("title", "Recommended range (10–20%)");
      expect(ratio.closest("label")).toContainElement(marker);
    }
    expect(steps.closest("label")?.querySelector("[data-size-marker]")).toBeNull();
    expect(screen.getByText(NOTE_EN)).toBeInTheDocument();
    await waitFor(() => expect(readStoredAcceleration().sparkH3).toBe(true));
  });

  it("selecting off hides the sliders and keeps their values stored", async () => {
    window.localStorage.setItem(
      ACCELERATION_STORAGE_KEY,
      JSON.stringify({ sparkH3: true, sparkH3TopkPercent: 13, sparkH3FullSteps: 4 }),
    );
    const user = userEvent.setup();
    await open();
    expect(screen.getByRole("slider", { name: /^Full-attention ratio/ })).toHaveValue("13");
    expect(screen.getByRole("slider", { name: /^Full-attention steps/ })).toHaveValue("4");
    await user.click(within(screen.getByRole("group", { name: "Spark-H3" })).getByRole("button", { name: "Off" }));
    expect(screen.queryByRole("slider", { name: /^Full-attention ratio/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("slider", { name: /^Full-attention steps/ })).not.toBeInTheDocument();
    expect(screen.queryByText(NOTE_EN)).not.toBeInTheDocument();
    await waitFor(() =>
      expect(readStoredAcceleration()).toMatchObject({ sparkH3: false, sparkH3TopkPercent: 13, sparkH3FullSteps: 4 }),
    );
  });

  it("moving a slider persists the whole number", async () => {
    window.localStorage.setItem(ACCELERATION_STORAGE_KEY, JSON.stringify({ sparkH3: true }));
    await open();
    fireEvent.change(screen.getByRole("slider", { name: /^Full-attention ratio/ }), { target: { value: "15" } });
    fireEvent.change(screen.getByRole("slider", { name: /^Full-attention steps/ }), { target: { value: "1" } });
    await waitFor(() =>
      expect(readStoredAcceleration()).toMatchObject({ sparkH3TopkPercent: 15, sparkH3FullSteps: 1 }),
    );
  });

  it("reads the owner's Japanese wording in Japanese", async () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "ja");
    window.localStorage.setItem(ACCELERATION_STORAGE_KEY, JSON.stringify({ sparkH3: true }));
    await open({ kind: "online", status: statusWithSpark(false) });
    expect(
      within(screen.getByRole("group", { name: "Spark-H3" })).getByRole("button", { name: "Spark-H3" }),
    ).toHaveAttribute("title", "この環境では Spark-H3 を使えません。");
    expect(screen.getByRole("slider", { name: /^フルで演算する割合/ })).toBeInTheDocument();
    expect(screen.getByRole("slider", { name: /^フル演算するステップ数/ })).toBeInTheDocument();
    expect(
      screen.getByText("フル演算するステップ数は、総ステップ数の 2 割が目安です（デノイズ4 stepsなら 1、8 stepsなら 2、20 stepsなら 4）"),
    ).toBeInTheDocument();
    for (const marker of document.querySelectorAll("[data-size-marker]")) {
      expect(marker).toHaveAttribute("title", "推奨の範囲（10〜20%）");
    }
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

  it("greys out exactly the versions reported false, with a title, and leaves the rest usable", async () => {
    const row = await open({ kind: "online", status: statusWithPiH3(V15_MISSING) });
    for (const name of ["pi-H3(v1.5) 4s", "pi-H3(v1.5) 2s"]) {
      const button = row.getByRole("button", { name });
      expect(button).toBeDisabled();
      expect(button).toHaveAttribute("title", PI_H3_UNAVAILABLE_TOOLTIP_EN);
      expect(button).toHaveAttribute("aria-pressed", "false");
    }
    for (const name of ["Off", "Sol", "pi-H3(v1) 4s", "pi-H3(v1) 2s"]) {
      const button = row.getByRole("button", { name });
      expect(button).toBeEnabled();
      expect(button).not.toHaveAttribute("title");
    }
  });

  it("greys out a v1.0 button just the same when its file is the missing one", async () => {
    const row = await open({
      kind: "online",
      status: statusWithPiH3({ "4steps": false, "2steps": true, v15_4steps: true, v15_2steps: true }),
    });
    expect(row.getByRole("button", { name: "pi-H3(v1) 4s" })).toBeDisabled();
    expect(row.getByRole("button", { name: "pi-H3(v1) 4s" })).toHaveAttribute("title", PI_H3_UNAVAILABLE_TOOLTIP_EN);
    for (const name of ["pi-H3(v1) 2s", "pi-H3(v1.5) 4s", "pi-H3(v1.5) 2s"]) {
      expect(row.getByRole("button", { name })).toBeEnabled();
    }
    expect(screen.getByText(PI_H3_NOT_INSTALLED_EN)).toBeInTheDocument();
  });

  it.each([
    { label: "no status yet", status: { kind: "checking" } as ServerStatusState },
    { label: "a server with no pi_h3 block", status: { kind: "online", status: statusWithPiH3(undefined) } as ServerStatusState },
    {
      label: "a pi_h3 block with no available map",
      status: { kind: "online", status: { ...statusWithSage(true), pi_h3: {} } } as ServerStatusState,
    },
    { label: "an empty available map", status: { kind: "online", status: statusWithPiH3({}) } as ServerStatusState },
  ])("leaves every button usable, with no title and no note, for $label (unknown)", async ({ status }) => {
    const row = await open(status);
    expect(row.getAllByRole("button").map((b) => b.textContent)).toEqual(FAST_VAE_LABELS);
    for (const button of row.getAllByRole("button")) {
      expect(button).toBeEnabled();
      expect(button).not.toHaveAttribute("title");
    }
    expect(screen.queryByText(PI_H3_NOT_INSTALLED_EN)).not.toBeInTheDocument();
  });

  it("shows no not-installed line while every version is installed", async () => {
    const row = await open({
      kind: "online",
      status: statusWithPiH3({ "4steps": true, "2steps": true, v15_4steps: true, v15_2steps: true }),
    });
    for (const button of row.getAllByRole("button")) expect(button).toBeEnabled();
    expect(screen.queryByText(PI_H3_NOT_INSTALLED_EN)).not.toBeInTheDocument();
  });

  it("shows the not-installed line once, under the buttons and above the choice's note, while any button is grey", async () => {
    window.localStorage.setItem(ACCELERATION_STORAGE_KEY, JSON.stringify({ piH3: "4steps" }));
    await open({ kind: "online", status: statusWithPiH3(V15_MISSING) });
    const lines = screen.getAllByText(PI_H3_NOT_INSTALLED_EN);
    expect(lines).toHaveLength(1);
    const line = lines[0]!;
    expect(line.tagName).toBe("P");
    expect(line).toHaveClass("field-hint");
    expect(line).not.toHaveClass("field-hint-error");
    const group = screen.getByRole("group", { name: "Fast VAE" });
    expect(group.compareDocumentPosition(line) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    // The line sits directly under the row's field, ahead of the note paragraph.
    expect(group.closest(".field")?.nextElementSibling).toBe(line);
    const note = screen.getByText("pi-H3 v1.0 4steps model.", { exact: false });
    expect(line.compareDocumentPosition(note) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("reads the line and the tooltip in Japanese", async () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "ja");
    const row = await open({ kind: "online", status: statusWithPiH3(V15_MISSING) });
    expect(row.getByRole("button", { name: "pi-H3(v1.5) 4s" })).toHaveAttribute("title", PI_H3_UNAVAILABLE_TOOLTIP_JA);
    expect(screen.getByText(PI_H3_NOT_INSTALLED_JA)).toBeInTheDocument();
    expect(screen.queryByText(PI_H3_NOT_INSTALLED_EN)).not.toBeInTheDocument();
  });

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
