import { useCallback, useMemo } from "react";
import type { NativeBridge } from "../bridge";
import { createApiClient } from "../api/client";
import type { ApiClient } from "../api/client";
import { useLanguage, useStrings } from "../i18n/LanguageContext";
import type { Lang } from "../i18n/LanguageContext";
import { ModelsPanel } from "./ModelsPanel";
import { BaseModelSelect } from "./BaseModelSelect";
import type { BaseModelOption } from "./useBaseModels";
import { DangerZonePanel } from "./DangerZonePanel";
import { useSettings } from "./useSettings";
import { useConfig } from "../modes/single/useConfig";
import { redactConfigForDisplay } from "./redactConfig";
import { apiKeyStatus } from "./apiKeyStatus";
import { useTheme } from "./ThemeContext";
import type { Theme } from "./ThemeContext";
import { usePrefillPolicy } from "./PrefillPolicyContext";
import type { PrefillResolutionPolicy } from "./PrefillPolicyContext";
import {
  SPARK_H3_FULL_STEPS_MAX,
  SPARK_H3_FULL_STEPS_MIN,
  SPARK_H3_TOPK_PERCENT_MARKERS,
  SPARK_H3_TOPK_PERCENT_MAX,
  SPARK_H3_TOPK_PERCENT_MIN,
  blockSwapPrefetchAvailability,
  blockSwapPrefetchEffective,
  fastVaeChoice,
  keepResidentEffective,
  sageAvailability,
  sparkH3Availability,
} from "./accelerationSettings";
import type { AccelerationSettings, AttentionBackend, FastVaeChoice, VaeMode } from "./accelerationSettings";
import { comfortDisplayTableFor, resolveComfortCell } from "./comfortDisplayTable";
import { FloatSliderField } from "../modes/single/FloatSliderField";
import type { ServerStatusState } from "../modes/single/useServerStatus";
import "./SettingsPanel.css";

const LANGUAGE_OPTIONS: ReadonlyArray<{ lang: Lang; label: string }> = [
  { lang: "en", label: "English" },
  { lang: "ja", label: "日本語" },
];

/** Acceleration → Attention. Deliberately NOT translated (and so not built
 * from `strings`, unlike every other option list in this panel): "sdpa" and
 * "sage attention" are the implementations' own fixed technical names, and the
 * backend's Gradio UI renders the identical untranslated pair — a user
 * comparing the two UIs, a log line, or the plan's own wording all say the
 * same thing this way. */
const ATTENTION_OPTIONS: ReadonlyArray<{ backend: AttentionBackend; label: string }> = [
  { backend: "sdpa", label: "sdpa" },
  { backend: "sage", label: "sage attention" },
];

/** Acceleration → Attention's second row (裁定 113): "off / Spark-H3". Not
 * translated, for {@link ATTENTION_OPTIONS}' reason — technical names. */
const SPARK_H3_OPTIONS: ReadonlyArray<{ on: boolean; label: string }> = [
  { on: false, label: "off" },
  { on: true, label: "Spark-H3" },
];

export interface SettingsPanelProps {
  onClose: () => void;
  /** Called right after a successful `settings.set` (task brief §2: "保存で
   * settings.set→成功したら/statusを即時再確認") — `AppShell` wires this to
   * `useServerStatus`'s `retry()`. */
  onSaved: () => void;
  /** Acceleration (2026-07-31): the shared settings object owned by
   * `AppShell` (D1: `AppShell` useState + props, no Context — see
   * `shell/accelerationSettings.ts`). This panel is the only place any of it
   * is edited; every submission path merely reads it. */
  acceleration: AccelerationSettings;
  onAttentionBackendChange: (value: AttentionBackend) => void;
  /** Acceleration (2026-08-01, backend §44): block-swap prefetch toggle. */
  onBlockSwapPrefetchChange: (value: boolean) => void;
  /** Acceleration (2026-08-02, backend §48): keep-model-skeleton-resident
   * toggle. Gated on block-swap prefetch since §1-10 — see the row itself. */
  onKeepResidentChange: (value: boolean) => void;
  /** Acceleration (2026-08-04, backend §51 / ledger §1-11): fused GGUF
   * dequantization kernel. An INDEPENDENT toggle — unlike keep-resident it has
   * no `/status` capability flag and no relationship to prefetch; it is hidden
   * per engine family via {@link fusedGgufDequantKernelUnsupported}. */
  onFusedGgufDequantKernelChange: (value: boolean) => void;
  /** 台帳 §1-100: whether the LOADED base model's engine publishes
   * `fused_gguf_dequant_kernel` (MiniMax H3, which has no GGUF weights) —
   * derived by `AppShell` from `GET /models`' `unsupported_features`, never
   * from a base-model id. HIDES the row and its note; the server ignores the
   * field there, so the row would be a control that does nothing. */
  fusedGgufDequantKernelUnsupported: boolean;
  /** Acceleration (2026-08-05, backend §52): the PrunaVAED decoder choice.
   * INDEPENDENT like the fused-kernel row — no `/status` capability flag and
   * no relationship to any other row (a server without the pruned weights
   * degrades per job on its own). */
  onVaeModeChange: (value: VaeMode) => void;
  /** backend Docs/PENDING_TASKS_CLOSED.md's old §1-26 (2026-09-01, closed): whether the
   * LOADED base model's engine refuses `prune_vaed` — `AppShell` derives it from the
   * `unsupported_features` list `GET /models` publishes, never from a base-model id.
   * Unlike sage and block-swap prefetch (greyed out, since the server downgrades on
   * its own), this one HIDES the row outright: an engine that publishes the name
   * 422s the field, so there is no degraded-but-working choice left to offer. */
  vaeUnsupported: boolean;
  /** Acceleration (2026-09-03, 台帳 §3-114): keep LTX 2.5's embeddings
   * processor resident between jobs. INDEPENDENT like the fused-kernel and VAE
   * rows — no `/status` capability flag, and, unlike the keep-resident row it
   * sits under, no dependency on block-swap prefetch either. */
  onKeepResidentEmbeddingsChange: (value: boolean) => void;
  /** 台帳 §3-114: whether the LOADED base model's engine refuses
   * `keep_resident_embeddings` — derived by `AppShell` from the
   * `unsupported_features` list `GET /models` publishes, never from a
   * base-model id. Same HIDE-don't-grey treatment as {@link vaeUnsupported},
   * and for the same reason (a hard 422, not a silent downgrade) — but the
   * OTHER WAY ROUND: the embeddings processor is LTX 2.5's own component, so it
   * is LTX 2.3 that publishes the name and hides this row. */
  keepResidentEmbeddingsUnsupported: boolean;
  /** Acceleration (2026-10-18, 台帳 §1-101): VRAM 16GB mode (MiniMax H3 only).
   * INDEPENDENT like the fused-kernel row — no `/status` capability flag and no
   * relationship to any other row. */
  onVram16ModeChange: (value: boolean) => void;
  /** 台帳 §1-101: whether the LOADED base model's engine refuses `vram16_mode`
   * — derived by `AppShell` from `GET /models`' `unsupported_features`, never
   * from a base-model id. Same HIDE-don't-grey treatment as
   * {@link keepResidentEmbeddingsUnsupported}; it is LTX 2.3 / 2.5 that
   * publish the name and hide this row. */
  vram16Unsupported: boolean;
  /** Acceleration (2026-11-24): the "Fast VAE" row (MiniMax H3 only) — pi-H3
   * (ruling 107) and Sol-H3-VAE as one four-button choice. Wired to
   * `useAccelerationSettings`'s `setFastVae`, the one setter that writes both
   * stored fields. No `/status` capability flag. */
  onFastVaeChange: (value: FastVaeChoice) => void;
  /** Whether the LOADED base model's engine refuses `pi_h3` or `sol_vae` —
   * derived by `AppShell` from `GET /models`' `unsupported_features`, never
   * from a base-model id. Same HIDE-don't-grey treatment as
   * {@link vram16Unsupported}; it is LTX 2.3 / 2.5 that publish the names and
   * hide this row (and its notes). */
  fastVaeUnsupported: boolean;
  /** Acceleration (台帳 §1-297): "Keep reference latents resident" (MiniMax H3
   * only). INDEPENDENT like the VRAM 16GB row — no `/status` capability flag
   * and no relationship to any other row. */
  onKeepReferenceLatentsChange: (value: boolean) => void;
  /** Whether the LOADED base model's engine refuses `keep_reference_latents` —
   * derived by `AppShell` from `GET /models`' `unsupported_features`, never
   * from a base-model id. Same HIDE-don't-grey treatment as
   * {@link vram16Unsupported}; it is LTX 2.3 / 2.5 that publish the name and
   * hide this row (and its note). */
  keepReferenceLatentsUnsupported: boolean;
  /** Acceleration (台帳 §1-298): "Text encoder conditioning cache" (MiniMax H3,
   * LTX 2.3, LTX 2.5; §1-299). INDEPENDENT of every other row, the reference-latents row included. */
  onKeepTextConditioningChange: (value: boolean) => void;
  /** Whether the LOADED base model's engine refuses `keep_text_conditioning` —
   * derived by `AppShell` from `GET /models`' `unsupported_features`, never
   * from a base-model id. Same HIDE-don't-grey treatment as
   * {@link keepReferenceLatentsUnsupported}. */
  keepTextConditioningUnsupported: boolean;
  /** Acceleration (台帳 §1-303): "Text encoder combined read" (MiniMax H3
   * only). INDEPENDENT of every other row. */
  onTeCombinedReadChange: (value: boolean) => void;
  /** Whether the LOADED base model's engine refuses `te_combined_read` —
   * derived by `AppShell` from `GET /models`' `unsupported_features`, never
   * from a base-model id. Same HIDE-don't-grey treatment as
   * {@link keepReferenceLatentsUnsupported}; it is LTX 2.3 / 2.5 that publish
   * the name and hide this row (and its note). */
  teCombinedReadUnsupported: boolean;
  /** Acceleration (裁定 113): the "off / Spark-H3" row under the Attention row
   * and its two sliders (MiniMax H3 only). The ratio slider's value is the
   * stored whole percent. The Spark-H3 button is greyed out only on an explicit
   * `spark_h3_available: false` in `GET /status` (the Sage rule). */
  onSparkH3Change: (value: boolean) => void;
  onSparkH3TopkPercentChange: (value: number) => void;
  onSparkH3FullStepsChange: (value: number) => void;
  /** Whether the LOADED base model's engine refuses `spark_h3` — derived by
   * `AppShell` from `GET /models`' `unsupported_features`, never from a
   * base-model id. HIDES the row and its sliders; it is LTX 2.3 / 2.5 that
   * publish the name. */
  sparkH3Unsupported: boolean;
  /** Output (§3-164, 2026-09-24): whether finished mp4s get the generation
   * conditions written into their `comment` tag. Stored alongside the
   * acceleration choices (`acceleration.embedMp4Metadata`). */
  onEmbedMp4MetadataChange: (value: boolean) => void;
  /** §3-166 (2026-09-24): the base-model dropdown shown above the Models
   * section. All four come from `AppShell`'s single `useBaseModels()` call and
   * its `handleBaseModelChange` — the same ones the header dropdown uses — so
   * this panel holds no base-model state of its own. */
  baseModelOptions: BaseModelOption[];
  baseModelValue: string;
  onBaseModelChange: (id: string) => void;
  /** Disables the dropdown while the server is occupied, like the header's. */
  serverBusy: boolean;
  /** The LOADED base model's id (`useBaseModels().active`). The Models section
   * is keyed on it: `useModels` reads `GET /models` only on mount, so a
   * completed switch must remount it or it would keep showing (and sending)
   * the previous base model's categories. */
  activeBaseModelId: string;
  /** §3-163: the LOADED base model's engine family (`AppShell`'s
   * `baseModels.activeEngineFamily`), which decides WHICH comfort-limit table
   * the section at the bottom shows — or, for a family with no table (and for
   * `""`, i.e. before `GET /models` lands or offline), that there is no section
   * at all. Read off the loaded model rather than the dropdown's selection for
   * the same reason the comfort MARKER is (`shell/useBaseModels.ts`). */
  engineFamily: string;
  /** `AppShell`'s existing `useServerStatus` state (the same `/status` poll the
   * header badge reads) — the ONLY source of sage availability. No separate
   * capability hook/fetch exists on purpose; see
   * `shell/useAccelerationSettings.ts`. */
  serverStatus: ServerStatusState;
  /** Test-only override; production call sites omit it. */
  nativeBridge?: NativeBridge;
}

/** The M7b connection-settings panel: backend URL (bridge contract v4
 * `settings.get`/`settings.set`) plus the language toggle, opened from the
 * gear icon in `AppShell`'s header. A lightweight modal — no portal/focus
 * trap library, matching the rest of this app's dependency-light approach
 * (`Toasts.tsx` is the only other floating-overlay precedent). */
export function SettingsPanel({
  onClose,
  onSaved,
  acceleration,
  onAttentionBackendChange,
  onBlockSwapPrefetchChange,
  onKeepResidentChange,
  onFusedGgufDequantKernelChange,
  fusedGgufDequantKernelUnsupported,
  onVaeModeChange,
  vaeUnsupported,
  onKeepResidentEmbeddingsChange,
  keepResidentEmbeddingsUnsupported,
  onVram16ModeChange,
  vram16Unsupported,
  onFastVaeChange,
  fastVaeUnsupported,
  onKeepReferenceLatentsChange,
  keepReferenceLatentsUnsupported,
  onKeepTextConditioningChange,
  keepTextConditioningUnsupported,
  onTeCombinedReadChange,
  teCombinedReadUnsupported,
  onSparkH3Change,
  onSparkH3TopkPercentChange,
  onSparkH3FullStepsChange,
  sparkH3Unsupported,
  onEmbedMp4MetadataChange,
  baseModelOptions,
  baseModelValue,
  onBaseModelChange,
  serverBusy,
  activeBaseModelId,
  engineFamily,
  serverStatus,
  nativeBridge,
}: SettingsPanelProps) {
  const strings = useStrings();
  const { lang, setLang } = useLanguage();
  const { theme, setTheme } = useTheme();
  // N8: unlike `LANGUAGE_OPTIONS` (deliberately not translated — see its own
  // comment below), the theme toggle's own labels ("Dark"/"Light") are
  // ordinary UI copy, so this is built from `strings` instead of a
  // module-level constant.
  const themeOptions: ReadonlyArray<{ theme: Theme; label: string }> = [
    { theme: "dark", label: strings.settings.themeDark },
    { theme: "light", label: strings.settings.themeLight },
  ];
  // W1: right-click prefill size/fps policies — two independent toggles now
  // (localStorage-only, like the theme toggle). Each offers the same three
  // choices; order mirrors the spec's ①②③ reading (panel → project →
  // material) rather than the storage/default order.
  const { sizePolicy, setSizePolicy, fpsPolicy, setFpsPolicy } = usePrefillPolicy();
  const prefillPolicyOptions: ReadonlyArray<{ policy: PrefillResolutionPolicy; label: string }> = [
    { policy: "panel", label: strings.settings.prefillPolicyPanel },
    { policy: "project", label: strings.settings.prefillPolicyProject },
    { policy: "material", label: strings.settings.prefillPolicyMaterial },
  ];
  // Acceleration: sage is greyed out ONLY on an explicit `sage_available:
  // false` from `GET /status`. Unknown (still checking / offline / a backend
  // older than §43) leaves it selectable — the server downgrades to sdpa by
  // itself when sage is asked for and unavailable, so this is a courtesy, not
  // a safety gate (see `sageAvailability`'s own doc comment).
  const statusBody = serverStatus.kind === "online" || serverStatus.kind === "busy" ? serverStatus.status : null;
  const sageDisabled = sageAvailability(statusBody) === false;
  // Spark-H3 (裁定 113): the same "explicit false only" rule as sage.
  const sparkH3Disabled = sparkH3Availability(statusBody) === false;
  // Block-swap prefetch (2026-08-01, backend §44): same "explicit false only"
  // disabling rule as sage — see `blockSwapPrefetchAvailability`'s own doc
  // comment.
  const prefetchAvailable = blockSwapPrefetchAvailability(statusBody);
  const prefetchDisabled = prefetchAvailable === false;
  // Keep-resident (§1-10, 2026-08-03): usable only while prefetch is
  // EFFECTIVELY on — the local toggle plus the same "explicit false only"
  // capability rule as the row above. While it is not, both buttons are
  // disabled and the row RENDERS Off (`keepResidentShown`), never "On but
  // greyed out": the stored choice is kept and returns on its own once
  // prefetch does. `acceleration` already arrives folded from
  // `useAccelerationSettings`; deriving it here too is what makes this panel
  // correct on its own terms (and testable without `AppShell`).
  const keepResidentUsable = blockSwapPrefetchEffective(acceleration, prefetchAvailable);
  const keepResidentShown = keepResidentEffective(acceleration, prefetchAvailable);
  // Fast VAE (2026-11-24): the pressed button and its plain note (none for Off).
  const fastVae = fastVaeChoice(acceleration);
  const fastVaeNotes: Record<FastVaeChoice, string | null> = {
    off: null,
    "4steps": strings.settings.accelFastVaePiH3FourStepsNote,
    "2steps": strings.settings.accelFastVaePiH3TwoStepsNote,
    sol: strings.settings.accelFastVaeSolNote,
  };
  const fastVaeNote = fastVaeNotes[fastVae];
  const settings = useSettings(nativeBridge);
  // N11/N10: fetched once here and shared by both the comfort-limit table and
  // the raw /config viewer below — `useConfig()` already caches within its
  // own effect, but calling it twice would still mean two separate `GET
  // /config` requests, so both new sections read from this single call.
  const configState = useConfig();
  // §3-163: which comfort-limit table to draw, or `null` for "no section".
  // A plain lookup, so no memo — and deliberately NOT folded into the JSX
  // below, so the "is there a section at all?" question is answered in one
  // place that the tests can reason about.
  const comfortTable = comfortDisplayTableFor(engineFamily);
  // Models section (S1): only build a bespoke ApiClient when a test override
  // is supplied — production call sites pass no `nativeBridge`, so
  // `ModelsPanel`/`useModels` fall back to the app-wide `apiClient`
  // singleton, same as every other bridge-backed hook in this app.
  const modelsApiClient: ApiClient | undefined = useMemo(
    () => (nativeBridge ? createApiClient(nativeBridge) : undefined),
    [nativeBridge],
  );

  const handleSave = useCallback(() => {
    void settings.submit().then(
      () => onSaved(),
      () => {
        // Already captured in `settings.save` and rendered below; nothing
        // else to do here (task brief: BAD_REQUEST is shown inline).
      },
    );
  }, [settings, onSaved]);

  const busy = settings.save.status === "saving" || settings.load.status === "loading";

  return (
    <div className="settings-overlay" role="presentation" onClick={onClose}>
      <div
        className="settings-panel"
        role="dialog"
        aria-modal="true"
        aria-label={strings.settings.title}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="settings-panel-head">
          <h2>{strings.settings.title}</h2>
          <button type="button" className="toast-dismiss" aria-label={strings.settings.closeDialogAriaLabel} onClick={onClose}>
            ×
          </button>
        </div>

        <div className="field">
          <span className="field-label">{strings.settings.languageLabel}</span>
          <div className="settings-lang-toggle" role="group" aria-label={strings.settings.languageLabel}>
            {/* Each option always shows its own language's native name (task
             * brief: "ヘッダに言語トグル（EN/JA）") — deliberately not run
             * through `useStrings()`, so a user who can't read the current
             * language can still find their own. */}
            {LANGUAGE_OPTIONS.map(({ lang: option, label }) => (
              <button
                key={option}
                type="button"
                className={`mode-tab${lang === option ? " mode-tab--active" : ""}`}
                aria-pressed={lang === option}
                onClick={() => setLang(option)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="field">
          <span className="field-label">{strings.settings.themeLabel}</span>
          <div className="settings-lang-toggle" role="group" aria-label={strings.settings.themeLabel}>
            {themeOptions.map(({ theme: option, label }) => (
              <button
                key={option}
                type="button"
                className={`mode-tab${theme === option ? " mode-tab--active" : ""}`}
                aria-pressed={theme === option}
                onClick={() => setTheme(option)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {/* X6: a shared heading over both the size and fps policy toggles —
         * they are two facets of the one "right-click menu" prefill choice.
         * Y2: `settings-group-heading` (SettingsPanel.css) pulls it closer to
         * its own group below than to THEME above — this bare span sits
         * directly in `.settings-panel`'s flex column, so plain `gap`
         * treated it as equidistant from both neighbors. */}
        <span className="field-label settings-group-heading">{strings.settings.rightClickMenuHeading}</span>

        <div className="field">
          <span className="field-label">{strings.settings.prefillSizePolicyLabel}</span>
          <div className="settings-lang-toggle" role="group" aria-label={strings.settings.prefillSizePolicyLabel}>
            {/* Size axis: all three choices are active — as are the fps axis's
             * below, since §3-13 made "materials" real there too. */}
            {prefillPolicyOptions.map(({ policy: option, label }) => (
              <button
                key={option}
                type="button"
                className={`mode-tab${sizePolicy === option ? " mode-tab--active" : ""}`}
                aria-pressed={sizePolicy === option}
                title={option === "panel" ? strings.settings.prefillPolicyPanelTooltip : undefined}
                onClick={() => setSizePolicy(option)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="field">
          <span className="field-label">{strings.settings.prefillFpsPolicyLabel}</span>
          <div className="settings-lang-toggle" role="group" aria-label={strings.settings.prefillFpsPolicyLabel}>
            {/* Fps axis: the same shape as the size axis above. §3-13 restored
             * the "materials" button — native probes the material's own fps
             * (contract v11 `mediaFps`) and the prefill layer snaps it to an
             * integer, falling back to the project's fps when it can't be read. */}
            {prefillPolicyOptions.map(({ policy: option, label }) => (
              <button
                key={option}
                type="button"
                className={`mode-tab${fpsPolicy === option ? " mode-tab--active" : ""}`}
                aria-pressed={fpsPolicy === option}
                title={option === "panel" ? strings.settings.prefillPolicyPanelTooltip : undefined}
                onClick={() => setFpsPolicy(option)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {/* Directly after the right-click menu group and BEFORE Acceleration
         * (owner instruction 2026-09-01: move Models up here). It used to sit
         * below the Save/Close actions, away from the connection settings'
         * primary button; the owner asked for the base-model controls to be
         * reachable without scrolling past every acceleration row instead. */}
        {/* §3-166 (2026-09-24): the base-model dropdown, directly above the
         * Models section it decides the contents of. Same component and same
         * handler as the header's, fed from `AppShell`. */}
        <div className="models-section">
          <h3>{strings.settings.baseModelHeading}</h3>
          <BaseModelSelect
            className="field-select"
            options={baseModelOptions}
            value={baseModelValue}
            disabled={serverBusy}
            onChange={onBaseModelChange}
          />
        </div>
        <ModelsPanel
          key={activeBaseModelId}
          {...(modelsApiClient !== undefined ? { apiClient: modelsApiClient } : {})}
        />

        {/* Acceleration (2026-07-31, backend §43; block-swap prefetch added
            2026-08-01, backend §44; keep-resident added 2026-08-02, backend
            §48; fused GGUF dequant kernel added 2026-08-04, backend §51;
            PrunaVAED added 2026-08-05, backend §52). Five rows under one
            heading, ALL of them REAL — the VAE row was the last mock and its
            buttons are live as of 2026-08-05. Nothing here renders a
            live-looking control for a no-op, which is the discipline the
            section has followed since it was written. */}
        <span className="field-label settings-group-heading">{strings.settings.accelerationHeading}</span>

        {/* Fused GGUF dequantization kernel (2026-08-04, backend §51). Keeps
            the position the old `fused_gguf_dequant_gemm` MOCK held at the
            head of this section — that mock was removed outright (owner
            ruling 2026-08-04) and this REAL toggle took its place. Same
            two-button shape as prefetch/keep-resident, but NOT gated on
            Triton availability: the backend publishes no availability flag
            for it (same discipline as `keep_resident`) and it depends on no
            other row. HIDDEN OUTRIGHT, row and note under the ONE condition,
            on an engine whose `unsupported_features` name
            `fused_gguf_dequant_kernel` (MiniMax H3 — 台帳 §1-100), exactly
            like the VRAM 16GB row further down. */}
        {!fusedGgufDequantKernelUnsupported && (
          <>
            <div className="field">
              <span className="field-label">{strings.settings.accelFusedGgufKernelLabel}</span>
              <div className="settings-lang-toggle" role="group" aria-label={strings.settings.accelFusedGgufKernelLabel}>
                {[
                  { on: true, label: strings.settings.accelFusedGgufKernelOn },
                  { on: false, label: strings.settings.accelFusedGgufKernelOff },
                ].map(({ on, label }) => (
                  <button
                    key={label}
                    type="button"
                    className={`mode-tab${acceleration.fusedGgufDequantKernel === on ? " mode-tab--active" : ""}`}
                    aria-pressed={acceleration.fusedGgufDequantKernel === on}
                    onClick={() => onFusedGgufDequantKernelChange(on)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
            {/* Shown only while it is ON, like the prefetch/keep-resident notes —
                and like them it is reassurance, not a warning: the output is
                bit-identical either way. */}
            {acceleration.fusedGgufDequantKernel && (
              <p className="field-hint">{strings.settings.accelFusedGgufKernelNote}</p>
            )}
          </>
        )}

        <div className="field">
          <span className="field-label">{strings.settings.accelAttentionLabel}</span>
          <div className="settings-lang-toggle" role="group" aria-label={strings.settings.accelAttentionLabel}>
            {ATTENTION_OPTIONS.map(({ backend, label }) => {
              const isSage = backend === "sage";
              return (
                <button
                  key={backend}
                  type="button"
                  className={`mode-tab${acceleration.attentionBackend === backend ? " mode-tab--active" : ""}`}
                  aria-pressed={acceleration.attentionBackend === backend}
                  disabled={isSage && sageDisabled}
                  title={isSage && sageDisabled ? strings.settings.accelSageUnavailableTooltip : undefined}
                  onClick={() => onAttentionBackendChange(backend)}
                >
                  {label}
                </button>
              );
            })}
          </div>
          {/* 裁定 113: Spark-H3, layered on top of the choice above — a second
              row of buttons inside the same field, with no heading of its own.
              Hidden (with its sliders) on an engine that publishes `spark_h3`. */}
          {!sparkH3Unsupported && (
            <div className="settings-lang-toggle" role="group" aria-label={strings.settings.accelSparkH3Label}>
              {SPARK_H3_OPTIONS.map(({ on, label }) => (
                <button
                  key={label}
                  type="button"
                  className={`mode-tab${acceleration.sparkH3 === on ? " mode-tab--active" : ""}`}
                  aria-pressed={acceleration.sparkH3 === on}
                  disabled={on && sparkH3Disabled}
                  title={on && sparkH3Disabled ? strings.settings.accelSparkH3UnavailableTooltip : undefined}
                  onClick={() => onSparkH3Change(on)}
                >
                  {label}
                </button>
              ))}
            </div>
          )}
        </div>
        {/* The two sliders show only while Spark-H3 is selected; their values
            stay stored while it is off. */}
        {!sparkH3Unsupported && acceleration.sparkH3 && (
          <>
            <FloatSliderField
              label={strings.settings.accelSparkH3TopkLabel}
              value={acceleration.sparkH3TopkPercent}
              min={SPARK_H3_TOPK_PERCENT_MIN}
              max={SPARK_H3_TOPK_PERCENT_MAX}
              step={1}
              disabled={false}
              onChange={onSparkH3TopkPercentChange}
              markers={SPARK_H3_TOPK_PERCENT_MARKERS.map((value) => ({
                value,
                title: strings.settings.accelSparkH3TopkMarkerTitle,
              }))}
            />
            <FloatSliderField
              label={strings.settings.accelSparkH3FullStepsLabel}
              value={acceleration.sparkH3FullSteps}
              min={SPARK_H3_FULL_STEPS_MIN}
              max={SPARK_H3_FULL_STEPS_MAX}
              step={1}
              disabled={false}
              onChange={onSparkH3FullStepsChange}
            />
            <p className="field-hint">{strings.settings.accelSparkH3FullStepsNote}</p>
          </>
        )}
        {/* The one piece of copy the owner asked to be unmissable: sage is not
            bit-identical to sdpa, so a fixed seed no longer reproduces the
            exact same frames. Shown only while sage is actually selected. */}
        {acceleration.attentionBackend === "sage" && <p className="field-hint">{strings.settings.accelSageNote}</p>}

        <div className="field">
          <span className="field-label">{strings.settings.accelPrefetchLabel}</span>
          <div className="settings-lang-toggle" role="group" aria-label={strings.settings.accelPrefetchLabel}>
            {[
              { on: true, label: strings.settings.accelPrefetchOn },
              { on: false, label: strings.settings.accelPrefetchOff },
            ].map(({ on, label }) => (
              <button
                key={label}
                type="button"
                className={`mode-tab${acceleration.blockSwapPrefetch === on ? " mode-tab--active" : ""}`}
                aria-pressed={acceleration.blockSwapPrefetch === on}
                disabled={on && prefetchDisabled}
                title={on && prefetchDisabled ? strings.settings.accelPrefetchUnavailableTooltip : undefined}
                onClick={() => onBlockSwapPrefetchChange(on)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
        {/* Unlike sage's note above, this one is not a warning — the output
            is bit-identical either way, only the transfer method changes. */}
        {acceleration.blockSwapPrefetch && <p className="field-hint">{strings.settings.accelPrefetchNote}</p>}

        {/* Keep-resident (2026-08-02, backend §48). Same two-button shape as
            the prefetch row above. §1-10 (2026-08-03) added the dependency on
            prefetch: BOTH buttons go disabled while prefetch is effectively
            off (the backend's guard would silently turn keep-resident off
            anyway, so offering the choice there was the "the UI says it's on"
            trap in miniature). Unlike the prefetch row's own gate, the OFF
            button is disabled too — there is nothing left to choose. */}
        <div className="field">
          <span className="field-label">{strings.settings.accelKeepResidentLabel}</span>
          <div className="settings-lang-toggle" role="group" aria-label={strings.settings.accelKeepResidentLabel}>
            {[
              { on: true, label: strings.settings.accelKeepResidentOn },
              { on: false, label: strings.settings.accelKeepResidentOff },
            ].map(({ on, label }) => (
              <button
                key={label}
                type="button"
                className={`mode-tab${keepResidentShown === on ? " mode-tab--active" : ""}`}
                aria-pressed={keepResidentShown === on}
                disabled={!keepResidentUsable}
                title={!keepResidentUsable ? strings.settings.accelKeepResidentPrefetchOffTooltip : undefined}
                onClick={() => onKeepResidentChange(on)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
        {/* Shown only while it is ON — the RAM cost is the thing the reader
            needs in front of them at that moment. Not a warning about output
            quality: like prefetch, the frames are bit-identical either way. */}
        {keepResidentShown && <p className="field-hint">{strings.settings.accelKeepResidentNote}</p>}

        {/* Keep the embeddings processor resident (2026-09-03, 台帳 §3-114) —
            the sibling of the row above, over a different object. Same
            two-button shape, but NO prefetch gate: this one is a switch of its
            own on a different engine, so both buttons stay live whatever
            block-swap prefetch is doing, and the row renders the raw stored
            choice rather than a folded one.

            HIDDEN OUTRIGHT — not greyed — on an engine whose published
            `unsupported_features` name `keep_resident_embeddings`, exactly like
            the PrunaVAED row below and for the same reason (a hard 422, not a
            silent downgrade). What differs is WHICH engine that is: the
            embeddings processor exists only on LTX 2.5, so it is LTX 2.3 that
            hides this row. Row and note are wrapped by the ONE condition on
            purpose — they are siblings, and condition-ing only the row would
            leave the note stranded. */}
        {!keepResidentEmbeddingsUnsupported && (
          <>
            <div className="field">
              <span className="field-label">{strings.settings.accelKeepResidentEmbeddingsLabel}</span>
              <div
                className="settings-lang-toggle"
                role="group"
                aria-label={strings.settings.accelKeepResidentEmbeddingsLabel}
              >
                {[
                  { on: true, label: strings.settings.accelKeepResidentEmbeddingsOn },
                  { on: false, label: strings.settings.accelKeepResidentEmbeddingsOff },
                ].map(({ on, label }) => (
                  <button
                    key={label}
                    type="button"
                    className={`mode-tab${acceleration.keepResidentEmbeddings === on ? " mode-tab--active" : ""}`}
                    aria-pressed={acceleration.keepResidentEmbeddings === on}
                    onClick={() => onKeepResidentEmbeddingsChange(on)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
            {/* Shown only while it is ON, like the keep-resident note above:
                the RAM cost is what the reader needs in front of them at that
                moment. Not an output warning — the frames are bit-identical
                either way. */}
            {acceleration.keepResidentEmbeddings && (
              <p className="field-hint">{strings.settings.accelKeepResidentEmbeddingsNote}</p>
            )}
          </>
        )}

        {/* PrunaVAED (2026-08-05, backend §52). Same two-button shape as the
            fused-kernel row above and, like it, gated on no `/status`
            capability flag: the backend publishes none and instead degrades per
            job (`vae_mode_used: "on->off"`) when the pruned weights are absent.

            backend Docs/PENDING_TASKS_CLOSED.md's old §1-26 (2026-09-01, closed): the
            row and its note are HIDDEN OUTRIGHT — not
            greyed — on an engine whose published `unsupported_features` name
            `prune_vaed`, because there the field is a hard 422 rather than a
            silent downgrade. Both are wrapped by the ONE condition on purpose:
            they are siblings, and condition-ing only the row would leave the
            note stranded. */}
        {!vaeUnsupported && (
          <>
            <div className="field">
              <span className="field-label">{strings.settings.accelVaeLabel}</span>
              <div className="settings-lang-toggle" role="group" aria-label={strings.settings.accelVaeLabel}>
                {[
                  { mode: "default" as const, label: strings.settings.accelVaeDefault },
                  { mode: "prune_vaed" as const, label: strings.settings.accelVaePruneVaed },
                ].map(({ mode, label }) => (
                  <button
                    key={mode}
                    type="button"
                    className={`mode-tab${acceleration.vaeMode === mode ? " mode-tab--active" : ""}`}
                    aria-pressed={acceleration.vaeMode === mode}
                    onClick={() => onVaeModeChange(mode)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
            {/* Shown only while PrunaVAED is selected. Unlike the three
                bit-identical rows above, this note is a WARNING in the same
                spirit as sage's: a pruned decoder is a different decoder, so
                the output can differ slightly. */}
            {acceleration.vaeMode === "prune_vaed" && <p className="field-hint">{strings.settings.accelVaeNote}</p>}
          </>
        )}

        {/* Fast VAE (2026-11-24) — MiniMax H3 only: pi-H3 (ruling 107) and
            Sol-H3-VAE as ONE four-button choice over the two stored fields
            (`fastVaeChoice` reads the pressed button, `onFastVaeChange` writes
            both). Right after the PrunaVAED row (which H3 hides, so on H3 it
            shows directly above VRAM 16GB mode). Under the buttons: the
            choice's note (none for Off) as ONE paragraph; for the two pi-H3
            choices only (`piH3 !== "off"`) the same paragraph continues with
            a sentence in the plain type and ends with the red bold warning. Whether
            Turbo is actually in use is not judged, and nothing stops the job.
            HIDDEN OUTRIGHT, row and notes under the ONE condition, on an engine
            whose `unsupported_features` name `pi_h3` or `sol_vae` (LTX 2.3 /
            2.5). */}
        {!fastVaeUnsupported && (
          <>
            <div className="field">
              <span className="field-label">{strings.settings.accelFastVaeLabel}</span>
              <div className="settings-lang-toggle" role="group" aria-label={strings.settings.accelFastVaeLabel}>
                {[
                  { choice: "off" as const, label: strings.settings.accelFastVaeOff },
                  { choice: "4steps" as const, label: strings.settings.accelFastVaePiH3FourSteps },
                  { choice: "2steps" as const, label: strings.settings.accelFastVaePiH3TwoSteps },
                  { choice: "sol" as const, label: strings.settings.accelFastVaeSol },
                ].map(({ choice, label }) => (
                  <button
                    key={choice}
                    type="button"
                    className={`mode-tab${fastVae === choice ? " mode-tab--active" : ""}`}
                    aria-pressed={fastVae === choice}
                    onClick={() => onFastVaeChange(choice)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
            {fastVaeNote !== null && (
              <p className="field-hint">
                {fastVaeNote}
                {acceleration.piH3 !== "off" && (
                  <>
                    {strings.settings.accelPiH3NoteDetail}
                    <strong className="field-hint-error">{strings.settings.accelPiH3Note}</strong>
                  </>
                )}
              </p>
            )}
          </>
        )}

        {/* VRAM 16GB mode (2026-10-18, 台帳 §1-101) — MiniMax H3 only. Same
            two-button shape as the fused-kernel row at the head of this
            section and, like it, default ON with its note shown only while ON
            (reassurance: precision does not change). HIDDEN OUTRIGHT on an
            engine whose `unsupported_features` name `vram16_mode` (LTX 2.3 /
            2.5), with row and note under the ONE condition, exactly like the
            embeddings-resident row above. */}
        {!vram16Unsupported && (
          <>
            <div className="field">
              <span className="field-label">{strings.settings.accelVram16Label}</span>
              <div className="settings-lang-toggle" role="group" aria-label={strings.settings.accelVram16Label}>
                {[
                  { on: true, label: strings.settings.accelVram16On },
                  { on: false, label: strings.settings.accelVram16Off },
                ].map(({ on, label }) => (
                  <button
                    key={label}
                    type="button"
                    className={`mode-tab${acceleration.vram16Mode === on ? " mode-tab--active" : ""}`}
                    aria-pressed={acceleration.vram16Mode === on}
                    onClick={() => onVram16ModeChange(on)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
            {acceleration.vram16Mode && <p className="field-hint">{strings.settings.accelVram16Note}</p>}
          </>
        )}

        {/* Keep reference latents resident (台帳 §1-297) — MiniMax H3 only. Same
            two-button shape as the VRAM 16GB row above, default OFF, with its
            note shown only while ON (the main-memory cost is what the reader
            needs in front of them at that moment; not an output warning).
            HIDDEN OUTRIGHT, row and note under the ONE condition, on an engine
            whose `unsupported_features` name `keep_reference_latents` (LTX 2.3 /
            2.5). */}
        {!keepReferenceLatentsUnsupported && (
          <>
            <div className="field">
              <span className="field-label">{strings.settings.accelKeepReferenceLatentsLabel}</span>
              <div
                className="settings-lang-toggle"
                role="group"
                aria-label={strings.settings.accelKeepReferenceLatentsLabel}
              >
                {[
                  { on: true, label: strings.settings.accelKeepReferenceLatentsOn },
                  { on: false, label: strings.settings.accelKeepReferenceLatentsOff },
                ].map(({ on, label }) => (
                  <button
                    key={label}
                    type="button"
                    className={`mode-tab${acceleration.keepReferenceLatents === on ? " mode-tab--active" : ""}`}
                    aria-pressed={acceleration.keepReferenceLatents === on}
                    onClick={() => onKeepReferenceLatentsChange(on)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
            {acceleration.keepReferenceLatents && (
              <p className="field-hint">{strings.settings.accelKeepReferenceLatentsNote}</p>
            )}
          </>
        )}

        {/* Text encoder conditioning cache (台帳 §1-298 / §1-299) — MiniMax H3,
            LTX 2.3 and LTX 2.5. Same shape as the reference-latents row above:
            two buttons, default OFF, note shown only while ON, hidden outright
            (row and note) only on an engine whose `unsupported_features` name
            `keep_text_conditioning` (an older server that still refuses it on
            LTX). */}
        {!keepTextConditioningUnsupported && (
          <>
            <div className="field">
              <span className="field-label">{strings.settings.accelKeepTextConditioningLabel}</span>
              <div
                className="settings-lang-toggle"
                role="group"
                aria-label={strings.settings.accelKeepTextConditioningLabel}
              >
                {[
                  { on: true, label: strings.settings.accelKeepTextConditioningOn },
                  { on: false, label: strings.settings.accelKeepTextConditioningOff },
                ].map(({ on, label }) => (
                  <button
                    key={label}
                    type="button"
                    className={`mode-tab${acceleration.keepTextConditioning === on ? " mode-tab--active" : ""}`}
                    aria-pressed={acceleration.keepTextConditioning === on}
                    onClick={() => onKeepTextConditioningChange(on)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
            {acceleration.keepTextConditioning && (
              <p className="field-hint">{strings.settings.accelKeepTextConditioningNote}</p>
            )}
          </>
        )}

        {/* Text encoder combined read (台帳 §1-303) — MiniMax H3 only. Same
            shape as the conditioning-cache row above: two buttons, default OFF,
            note shown only while ON, hidden outright (row and note) on an
            engine whose `unsupported_features` name `te_combined_read` (LTX
            2.3 / 2.5). The explanation is FOUR lines in ONE paragraph,
            separated by line breaks (separate paragraphs would open wide gaps
            between them): the note, the negative-prompt remark, the
            long-reference-video warning, and the "experimental" remark. Only
            the first half of the third line is red bold (`field-hint-error`,
            like the pi-H3 note above); its parenthetical stays plain. */}
        {!teCombinedReadUnsupported && (
          <>
            <div className="field">
              <span className="field-label">{strings.settings.accelTeCombinedReadLabel}</span>
              <div className="settings-lang-toggle" role="group" aria-label={strings.settings.accelTeCombinedReadLabel}>
                {[
                  { on: true, label: strings.settings.accelTeCombinedReadOn },
                  { on: false, label: strings.settings.accelTeCombinedReadOff },
                ].map(({ on, label }) => (
                  <button
                    key={label}
                    type="button"
                    className={`mode-tab${acceleration.teCombinedRead === on ? " mode-tab--active" : ""}`}
                    aria-pressed={acceleration.teCombinedRead === on}
                    onClick={() => onTeCombinedReadChange(on)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
            {acceleration.teCombinedRead && (
              <p className="field-hint">
                {strings.settings.accelTeCombinedReadNote}
                <br />
                {strings.settings.accelTeCombinedReadNegative}
                <br />
                <strong className="field-hint-error">{strings.settings.accelTeCombinedReadLongVideo}</strong>
                {strings.settings.accelTeCombinedReadLongVideoDetail}
                <br />
                {strings.settings.accelTeCombinedReadExperimental}
              </p>
            )}
          </>
        )}

        {/* Output (§3-164, 2026-09-24): right after Acceleration, before the
            connection settings. Same two-button shape as every other boolean
            row in this panel. */}
        <span className="field-label settings-group-heading">{strings.settings.outputHeading}</span>
        <div className="field">
          <span className="field-label">{strings.settings.embedMp4MetadataLabel}</span>
          <div className="settings-lang-toggle" role="group" aria-label={strings.settings.embedMp4MetadataLabel}>
            {[
              { on: true, label: strings.settings.embedMp4MetadataOn },
              { on: false, label: strings.settings.embedMp4MetadataOff },
            ].map(({ on, label }) => (
              <button
                key={label}
                type="button"
                className={`mode-tab${acceleration.embedMp4Metadata === on ? " mode-tab--active" : ""}`}
                aria-pressed={acceleration.embedMp4Metadata === on}
                onClick={() => onEmbedMp4MetadataChange(on)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <label className="field">
          <span className="field-label">{strings.settings.backendUrlLabel}</span>
          <input
            type="text"
            className="settings-url-input"
            value={settings.baseUrlInput}
            placeholder={strings.settings.backendUrlPlaceholder}
            disabled={settings.load.status === "loading"}
            onChange={(e) => settings.setBaseUrlInput(e.target.value)}
          />
        </label>
        {settings.load.status === "loading" && <p className="hint">{strings.settings.loadingCurrent}</p>}
        {settings.load.status === "error" && <p className="field-hint field-hint-error">{strings.settings.loadError}</p>}
        {settings.save.status === "error" && (
          <p className="field-hint field-hint-error">
            {settings.save.code === "BAD_REQUEST" ? strings.settings.invalidUrl : settings.save.message}
          </p>
        )}

        <div className="settings-panel-actions">
          <button type="button" className="secondary-button" onClick={onClose}>
            {strings.settings.close}
          </button>
          <button type="button" className="primary-button" disabled={busy} onClick={handleSave}>
            {settings.save.status === "saving" ? strings.settings.saving : strings.settings.save}
          </button>
        </div>

        {/* N11: comfort-limit table, and N10: raw /config JSON viewer. Both
         * sections share the single `configState` fetched above — mirrors
         * `ModelsPanel`'s own "independent section" placement (task brief:
         * settings has no config today, so this is the panel's first consumer
         * of it). */}
        {configState.status === "loading" && <p className="hint">{strings.settings.configLoading}</p>}
        {configState.status === "ready" && (
          <>
            {/* §3-163: the SHAPE comes from `shell/comfortDisplayTable.ts`, every
             * number from the served `limits` — this panel writes neither, it
             * only lays the cells out. A family with no table renders nothing
             * here rather than an empty frame. */}
            {comfortTable && (
              <div className="models-section">
                <h3>{strings.settings.comfortSectionTitle}</h3>
                <p className="field-hint">{strings.settings.comfortHint}</p>
                <div className="comfort-table-scroll">
                  <table className="comfort-table">
                    <thead>
                      <tr>
                        <th>{strings.settings.comfortResolutionHeader}</th>
                        {comfortTable.columns.map((column) => (
                          <th key={column.id}>{strings.settings[column.labelKey]}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {comfortTable.rows.map((resolution) => (
                        <tr key={resolution}>
                          <td>{resolution}</td>
                          {comfortTable.columns.map((column) => {
                            const frames = resolveComfortCell(configState.config.limits, resolution, column);
                            return (
                              <td key={column.id}>{frames === null ? strings.settings.comfortDash : frames}</td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            <div className="models-section">
              <h3>{strings.settings.apiKeySectionTitle}</h3>
              <p className="field-hint">{strings.settings.apiKeyHint}</p>
              {/* N13: presence/absence only — the key's value must never be
               * rendered (see `apiKeyStatus.ts`'s doc comment). */}
              {(() => {
                const status = apiKeyStatus(configState.config, configState.usingFallback);
                if (status === "set") {
                  return <span className="badge badge-connected">{strings.settings.apiKeySet}</span>;
                }
                if (status === "unset") {
                  return <span className="badge badge-neutral">{strings.settings.apiKeyUnset}</span>;
                }
                return <span className="badge badge-checking">{strings.settings.apiKeyUnknown}</span>;
              })()}
            </div>

            <div className="models-section">
              <h3>{strings.settings.rawConfigSectionTitle}</h3>
              {configState.usingFallback && (
                <p className="field-hint field-hint-error">{strings.settings.rawConfigFallbackNote}</p>
              )}
              {/* N10 follow-up: secrets like `server.api_key` must never hit
               * the screen in plaintext — display a redacted copy, never
               * `configState.config` directly (see `redactConfig.ts`). */}
              <pre className="raw-config-json">{JSON.stringify(redactConfigForDisplay(configState.config), null, 2)}</pre>
            </div>
          </>
        )}

        {/* N4: "danger zone" — pipeline unload + bulk purge of terminal jobs.
         * Placed last on purpose: these are slow-to-notice, consequential
         * actions that must never be reachable by whatever muscle-memory click
         * lands on the connection settings' primary button. (`ModelsPanel`
         * shared that reasoning until 2026-09-01, when the owner moved it up
         * above Acceleration.) Reuses the same apiClient instance (test
         * override only; production omits it and both fall back to the
         * app-wide singleton). */}
        <DangerZonePanel {...(modelsApiClient !== undefined ? { apiClient: modelsApiClient } : {})} />
      </div>
    </div>
  );
}
