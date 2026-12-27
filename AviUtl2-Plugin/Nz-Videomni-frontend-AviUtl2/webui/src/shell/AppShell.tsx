import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { bridge as defaultBridge, TIMELINE_PROJECT_LOADED_EVENT } from "../bridge";
import type { NativeBridge } from "../bridge";
import {
  getChainDirty,
  getPublishedFormValues,
  getPublishedKeyframeCount,
  getReservationPhase,
  markJobInserted,
  publishChainReservation,
  publishRetakeReservation,
  reconcileFromTimeline,
  reservePlacement,
} from "../timeline/provisionalReservation";
import {
  getInpaintSlots,
  midpointsFromSectionCount,
  publishInpaintPartialFilter,
  publishInpaintTarget,
} from "../timeline/inpaintSlots";
import { recordSourceLocation } from "../timeline/sourceLocationMap";
import { formatMenuGuardNote, guardMenuSelection } from "../timeline/menuSelection";
import type { TimelineSelection } from "../timeline/menuSelection";
import { END_SOURCE_CONTEXT_FRAMES, tailAlignedStartFrame } from "../timeline/tailAlign";
import { computeTargetNumFrames } from "../timeline/deriveDuration";
import { resolvePrefillSeed, seedKeyframeCount } from "../timeline/prefillSeed";
import { dispatchChainCommand } from "../timeline/chainLiveCommands";
import type { ChainClipImageCommand } from "../timeline/chainLiveCommands";
import { dispatchCreateCommand } from "../timeline/createLiveCommands";
import type { ReferenceMaterial } from "../timeline/createLiveCommands";
import { decideSourceTrim, trimQuery } from "../timeline/sourceTrim";
import { fileNameFromPath } from "../modes/single/keyframeUtils";
import { extractAudioFailureNote, extractObjectAudio } from "../timeline/extractObjectAudio";
import { LanguageProvider, useStrings } from "../i18n/LanguageContext";
import { JobsProvider, useJobsContext } from "../jobs/JobsContext";
import { downloadAndInsertVideo } from "../jobs/downloadAndInsert";
import { createApiClient } from "../api/client";
import type { ApiClient } from "../api/client";
import type { JobResponse, StatusResponse } from "../api/types";
import type { ControlLoraSelection } from "../lora/controlLoras";
import { parseLoraPrompt, stripLoraTagsByName } from "../lora/loraTags";
import { ChainedScreen } from "../modes/chained/ChainedScreen";
import { EditScreen } from "../modes/edit/EditScreen";
import { SingleScreen } from "../modes/single/SingleScreen";
import { FALLBACK_APP_CONFIG } from "../modes/single/defaultConfig";
import { StatusHeader } from "../modes/single/StatusHeader";
import { useBaseUrl } from "../modes/single/useBaseUrl";
import { useConfig } from "../modes/single/useConfig";
import { useServerStatus } from "../modes/single/useServerStatus";
import { InventoryScreen } from "../modes/inventory/InventoryScreen";
import { ToolboxScreen } from "../modes/toolbox/ToolboxScreen";
import type { ObjectTrackRequest } from "../modes/toolbox/useObjectTracking";
import { useLoras } from "../modes/inventory/useLoras";
import type { GenerationPrefill } from "../timeline/generationPrefill";
import { useMenuRouter } from "../timeline/useMenuRouter";
import type { RoutedMenuCommand } from "../timeline/useMenuRouter";
import type { RecipeLoad } from "../recipe/recipe";
import { useRecipeLoad } from "../recipe/useRecipeLoad";
import type { ConfirmTexts } from "../recipe/useRecipeLoad";
import { ConfirmDialog } from "./ConfirmDialog";
import { ModeTabs } from "./ModeTabs";
import { NagAccordion } from "./NagAccordion";
import { NoteArea, ShowNoteProvider } from "./NoteArea";
import type { AppNote, ShowNote } from "./NoteArea";
import { PromptBar } from "./PromptBar";
import { usePromptTokenCounts } from "./usePromptTokenCounts";
import { SettingsPanel } from "./SettingsPanel";
import { PrefillPolicyProvider, usePrefillPolicy } from "./PrefillPolicyContext";
import { ThemeProvider } from "./ThemeContext";
import { ToastProvider, useToasts } from "./ToastContext";
import { Toasts } from "./Toasts";
import { blockSwapPrefetchAvailability, piH3ChoiceUnavailable, sageAvailability } from "./accelerationSettings";
import {
  comfortFramesForBudget,
  resolveComfortRow,
  resolveSequenceRowsBudget,
  singleLegacySpillTable,
} from "./comfortTable";
import { H3_NO_CONDITIONING, h3ComfortFrames } from "./h3SequenceRows";
import {
  accelerationResetsFor,
  batchA2vDisabledFor,
  batchI2vLongDisabledFor,
  chainPanelsDisabledFor,
  chainPanelsHiddenFor,
  editSubTabsDisabledFor,
  nagMethodDisabledFor,
  settingsRowsHiddenFor,
  singleSectionsDisabledFor,
  singleSectionsHiddenFor,
} from "./featureScope";
import type { ChainPanelsDisabled, EditSubTabsDisabled } from "./featureScope";
import { frameLimitsFor } from "./generationConstraints";
import { snapNumFrames } from "../modes/single/paramUtils";
import { useAccelerationSettings } from "./useAccelerationSettings";
import { useDynamicPromptsSettings } from "./useDynamicPromptsSettings";
import { baseModelInstaller, useBaseModels } from "./useBaseModels";
import { BaseModelSelect } from "./BaseModelSelect";
import { useControlLoraNames, useDepthLoraNames, useReferenceDownscaleFactors } from "./useControlLoraNames";
import { useNagSettings } from "./useNagSettings";
import { resolveTrackingStatus } from "./objectTrackingSettings";
import { useObjectTrackingSettings } from "./useObjectTrackingSettings";
import "./AppShell.css";

/** The mounted modes. `"toolbox"` joined on 2026-09-11 (§3-54 物体追尾),
 * promoted from the last disabled mock tab exactly the way `"edit"` was on
 * 2026-08-09: an entry here, a `remountTokens` counter, a `MenuTargetMode`
 * value, and a panel in the always-mounted body below.
 *
 * Note what did NOT change with it: `shell/featureScope.ts` gets no `toolbox`
 * row (the `inventory` precedent — no engine limitation can reach a tool that
 * issues no generation). That matters because `handleRoute`'s Step 0 refuses
 * any route whose target is in `disabledModes`, so a row added there later
 * would silently kill the 追尾 right-click. */
export type AppMode = "single" | "chained" | "edit" | "inventory" | "toolbox";

/** §1-106: the Chained right-click entries, each with the ONE material
 * panel it fills on arrival and the line that
 * panel shows when it is closed (`strings.chained.unavailableOnBaseModel`).
 * `handleRoute` refuses an entry whose panel the loaded base model has closed —
 * the same "a note and nothing else" shape as Step 0 — because the Chained TAB
 * stays live on such a base model, so Step 0 alone would let the entry through
 * to a panel that would only 422. Keyed by panel, never by engine. */
const CHAIN_INTENT_PANELS: Readonly<
  Record<
    string,
    {
      panel: keyof ChainPanelsDisabled;
      note: "sourceVideo" | "startImage" | "sourceAudio" | "endSource" | "referenceVideo";
    }
  >
> = {
  "extend-video": { panel: "v2v", note: "sourceVideo" },
  "image-to-clip-chain": { panel: "startImage", note: "startImage" },
  "current-frame-to-clip-chain": { panel: "startImage", note: "startImage" },
  "reference-video-chain": { panel: "reference", note: "referenceVideo" },
  "end-with-this": { panel: "endSource", note: "endSource" },
  "audio-to-long-a2v": { panel: "a2v", note: "sourceAudio" },
};

/** §1-123: the Edit right-click entries, each with the ONE sub-tab it lands
 * on. `handleRoute` refuses an entry whose sub-tab the loaded base model has
 * closed with that sub-tab's line (`strings.edit.unavailableOnBaseModel`) and
 * nothing else — the same shape as {@link CHAIN_INTENT_PANELS}, because the
 * Edit TAB stays live while some of its sub-tabs are grey (MiniMax H3: only
 * Retake is live; LTX 2.3: Alpha Gen is grey), so Step 0 alone would let the
 * entry through to a form that would only 422. Keyed by sub-tab, never by
 * engine. */
const EDIT_INTENT_SUB_TABS: Readonly<Record<string, keyof EditSubTabsDisabled>> = {
  outpaint: "outpainting",
  retake: "retake",
  "inpaint-mask": "inpainting",
  "inpaint-target": "inpainting",
  "alpha-gen": "alphaGen",
};

/** W3 (⬇ "insert the latest generation result here"): pick the most recently
 * completed job from the ledger. Sorts `completed_at` DESCENDING (latest first);
 * a `null` `completed_at` is treated as the OLDEST (sorted to the tail), and
 * ties (equal timestamps, or two nulls) break deterministically on `job_id` so
 * the "latest" choice is stable across re-polls. Pure. */
export function latestCompletedJob(jobs: readonly JobResponse[]): JobResponse | null {
  const completed = jobs.filter((job) => job.status === "completed");
  if (completed.length === 0) return null;
  const sorted = [...completed].sort((a, b) => {
    const ca = a.completed_at;
    const cb = b.completed_at;
    if (ca !== cb) {
      // A null timestamp is the oldest -> pushed to the descending tail.
      if (ca === null) return 1;
      if (cb === null) return -1;
      return ca < cb ? 1 : -1; // ISO 8601 strings sort chronologically.
    }
    // Deterministic tiebreak on the (unique) job id.
    return a.job_id < b.job_id ? 1 : a.job_id > b.job_id ? -1 : 0;
  });
  return sorted[0] ?? null;
}

/** X2(b): the ledger's terminal (completed/failed/cancelled) job ids, handed to
 * `reconcileFromTimeline` so a leftover `NzVideomni#<jobId>` tag from an
 * already-settled job can't hold the reservation seat `generating` (the
 * permanent post-422 block). An empty ledger (startup) yields an empty set —
 * the safe side: nothing is masked, so a real running job is still protected.
 * Pure. */
export function terminalJobIds(jobs: readonly JobResponse[]): ReadonlySet<string> {
  const ids = new Set<string>();
  for (const job of jobs) {
    if (job.status === "completed" || job.status === "failed" || job.status === "cancelled") {
      ids.add(job.job_id);
    }
  }
  return ids;
}

export interface AppShellProps {
  /** Test/integration seam: inject a mock `NativeBridge` so the whole shell
   * (menu router + every deps-injectable Screen) talks to it instead of the
   * app-wide singleton. Production (`App.tsx`) omits it — the singleton bridge
   * is used exactly as before. */
  nativeBridge?: NativeBridge | undefined;
  /** Test/integration seam: inject a mock `ApiClient` for the job-ledger poll
   * (`JobsProvider`), which otherwise binds to the app-wide singleton client
   * (its `GET /jobs` does NOT flow through the injected `nativeBridge`). Lets a
   * test seed a deterministic job list — e.g. the W2 ⬇ quick-insert, which
   * resolves the right-clicked reservation object's job out of that ledger.
   * Production (`App.tsx`) omits it — the singleton client is used as before. */
  apiClient?: ApiClient | undefined;
}

/** The app shell (task brief §1/§2/§6): header (title, server status, mode
 * tabs) -> shared prompt bar -> single-column mode body. U-R1: the always-on
 * right-hand job rail is gone — the job ledger now lives inside Create/Chain's
 * generation panel, so `.app-body` is one column. Wraps everything in the
 * theme/language/toast/jobs providers so any mode screen and the ledger can
 * share the same theme/language selection, job-list poll and toast queue —
 * `ThemeProvider` is
 * outermost (N8: more fundamental than language, and neither depends on the
 * other), then `LanguageProvider`, since `JobsProvider` itself renders
 * translated toast copy (`jobs/JobsContext.tsx`). Nested here (rather than in
 * `App.tsx`, which just renders `<AppShell/>`) so a direct `<AppShell/>`
 * render — as `App.prefill.test.tsx` does — still gets both providers. */
export function AppShell({ nativeBridge, apiClient }: AppShellProps = {}) {
  return (
    <ThemeProvider>
      <LanguageProvider>
        <PrefillPolicyProvider>
          <ToastProvider>
            <JobsProvider nativeBridge={nativeBridge} {...(apiClient ? { apiClient } : {})}>
              <AppShellBody nativeBridge={nativeBridge} />
            </JobsProvider>
          </ToastProvider>
        </PrefillPolicyProvider>
      </LanguageProvider>
    </ThemeProvider>
  );
}

function AppShellBody({ nativeBridge }: AppShellProps) {
  const strings = useStrings();
  // W2/W3 (⬇ quick-insert): the job ledger, mirrored into a ref so the stable
  // `handleRoute` callback can read the latest list without taking `jobs` as a
  // dependency (which would re-create the callback on every 2s poll). Updated
  // every render. `AppShellBody` renders inside `JobsProvider` (see `AppShell`),
  // so `useJobsContext` is in scope here.
  const { jobs, pipelineLoading, serverBusy, trackPipelineLoad } = useJobsContext();
  const jobsRef = useRef<JobResponse[]>(jobs);
  jobsRef.current = jobs;
  // Same mirroring, same reason, for the app-wide "the server is occupied"
  // fact (a job in flight OR a model load we started).
  const serverBusyRef = useRef<boolean>(serverBusy);
  serverBusyRef.current = serverBusy;
  const { state: serverStatus, retry } = useServerStatus(undefined, { localLoading: pipelineLoading });
  const baseUrl = useBaseUrl();
  const [mode, setMode] = useState<AppMode>("single");
  // W8 (owner requirement 2026-07-21 #1): the right-click prefill resolution/fps
  // policy (Settings), read here so `handleRoute`'s material-item reservation
  // length comes from the SAME `resolvePrefillSeed` inputs the remounted
  // Create/Chain form seeds from — the placed provisional's ribbon then matches
  // the form's own initial DURATION/fps rather than the config default.
  const { sizePolicy, fpsPolicy } = usePrefillPolicy();
  const [prompt, setPrompt] = useState("");
  const [highlightedJobId, setHighlightedJobId] = useState<string | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  // Header base-model dropdown (§3-97 P7): really wired since the multi-engine
  // groundwork — the hook owns the list, the displayed value and the
  // switch-is-load call; this component owns only the rendering and the one
  // toast per user action (`handleBaseModelChange` below).
  //
  // Bound to the injected `nativeBridge` when there is one, so a test can hand
  // it a fixture server with a specific install state; production passes no
  // bridge and the hook falls back to the app-wide singleton.
  const baseModelDeps = useMemo(
    () => ({
      ...(nativeBridge ? { apiClient: createApiClient(nativeBridge) } : {}),
      trackLoad: trackPipelineLoad,
    }),
    [nativeBridge, trackPipelineLoad],
  );
  const baseModels = useBaseModels(baseModelDeps);
  // §1-31: re-read `GET /models` whenever a pipeline load we started finishes
  // (`pipelineLoading` true→false), so `activeWeightClass` (and §1-107's
  // `activeTransformerRole`) follows a transformer swapped in Settings'
  // Models panel — that load does not go
  // through `switchBaseModel`. Both issuers (the Models panel and the header
  // dropdown) run through `trackPipelineLoad`, so this one edge catches both;
  // a header switch therefore refetches twice, which is harmless.
  const { refresh: refreshBaseModels } = baseModels;
  const wasPipelineLoadingRef = useRef(pipelineLoading);
  useEffect(() => {
    const wasLoading = wasPipelineLoadingRef.current;
    wasPipelineLoadingRef.current = pipelineLoading;
    if (wasLoading && !pipelineLoading) void refreshBaseModels();
  }, [pipelineLoading, refreshBaseModels]);
  // §3-98 P5: the mode tabs the LOADED base model's engine cannot run.
  // Read here rather than beside the bounce effect further down because there
  // are TWO readers: that effect (a mode whose tab just went grey must not stay
  // open) and `handleRoute` (a right-click routed AT such a mode must be refused
  // before it writes anything). One value, so the two can never disagree.
  const disabledModes = baseModels.disabledModes;
  // §3-165: the LOADED base model's `/models` display name ("LTX 2.3" /
  // "LTX 2.5"), read off `active` for the same reason `activeEngineFamily` is
  // — the stage-2 window labels quote that engine's comfort size. `""` until
  // the first `GET /models` lands.
  const activeEngineLabel = baseModels.options.find((o) => o.id === baseModels.active)?.displayName ?? "";

  // Shared note area (RIGHTCLICK_REDESIGN_SPEC.md §6): a single persistent slot
  // above the operation panel. One note at a time — `showNote` REPLACES whatever
  // is shown (§6-1). Owned here so the single `NoteArea` renders in its fixed
  // tab-bar-level slot; `showNote` is shared down to the screens via
  // `ShowNoteProvider` for I6/I7 (mismatch/receipt notes).
  const [note, setNote] = useState<AppNote | null>(null);
  const showNote = useCallback<ShowNote>((kind, message) => setNote({ kind, message }), []);
  const dismissNote = useCallback(() => setNote(null), []);
  // Right-click routing -> prefill. `pendingIntent` is the payload the target
  // mode consumes once (Chained / Edit; 台帳 §1-114: Create receives its
  // material items live over `createLiveCommands.ts` and is never remounted).
  //
  // Tab-state persistence (2026-07-18): all three mode screens are now mounted
  // at once (`.app-mode-body` below) and merely hidden when inactive, so a tab
  // switch no longer unmounts the form/preview/preset state. That makes the
  // Screen `key` the ONLY remaining remount lever, and it must be driven by
  // something that changes *only* when we actually want a remount.
  //
  // `remountTokens` is a per-mode monotonic counter, bumped in `handleRoute`
  // when a right-click routes an intent AT that mode. Create has no counter at
  // all (台帳 §1-114, 2026-10-31): every Create-bound right-click — the
  // keep-panel-state ✨ / 📷 (D3 owner decision) and the material items
  // #2/#4/#7 alike — reaches the mounted screen as a live command, so its
  // prompt, settings and slots survive. For the other modes the Screen `key` is
  // `${mode}-${remountTokens[mode]}`, so:
  //  - a fresh intent (even to the mode we're already on) bumps the counter ->
  //    the target Screen remounts and re-applies the new prefill (the frozen
  //    right-click behaviour), and
  //  - a manual tab switch, which nulls `pendingIntent`, leaves every counter
  //    untouched -> no Screen remounts, so edited form/preview state survives.
  //
  // The earlier design keyed off a `pendingIntent`-derived token, which under
  // always-mounted screens flipped the key back to a "base" value the moment
  // `pendingIntent` expired — silently remounting (and wiping) the very screen
  // the user was editing (adversarial review M-1). The counter fixes that: it
  // never decreases, so nothing an expiring `pendingIntent` does can change it.
  const [pendingIntent, setPendingIntent] = useState<GenerationPrefill | null>(null);
  // Toolbox › mp4 info: a recorded video's conditions for each screen. Chained
  // starts from its own on a remount, until a right-click remounts it; Create
  // gets its own as a live command (below).
  const [chainRecipe, setChainRecipe] = useState<RecipeLoad | null>(null);
  const [singleRecipe, setSingleRecipe] = useState<RecipeLoad | null>(null);
  // Counts the loads, so a right-click still rendering its sound can tell that
  // one came after it.
  const recipeLoadsRef = useRef(0);
  // §3-54: the routed 追尾 request. Deliberately NOT a `GenerationPrefill` —
  // this route seeds no form and generates nothing; it carries the guarded
  // selection to a screen that immediately turns it into one RPC. It carries
  // no discriminator of its own: what makes a second right-click on the SAME
  // object a new run is the bumped remount token below, not a field in this
  // payload.
  const [trackRequest, setTrackRequest] = useState<ObjectTrackRequest | null>(null);
  const [remountTokens, setRemountTokens] = useState<Record<Exclude<AppMode, "single">, number>>({
    chained: 0,
    // 2026-08-09 W0（共通スパイン）: `MenuTargetMode` に "edit" が入り、Edit も
    // 右クリックの転送先になった（outpaintVideo / retakeRange）。この枠は Step 6
    // の `setRemountTokens(prev => ({...prev, [target]: prev[target] + 1}))` が
    // target === "edit" のときそのまま加算するので、専用の分岐は無い。
    edit: 0,
    inventory: 0,
    // §3-54 (2026-09-11): Toolbox joined the same way Edit did. Its bump does
    // NOT ride Step 6's shared `[target]` increment though — the 追尾 route
    // early-returns long before that line — so it is bumped explicitly in that
    // early return, and that is the only place it moves.
    toolbox: 0,
  });

  // IC-LoRA UI redesign (2026-07-17, 第5波): the control-LoRA panel selection
  // is owned HERE, not by Create's own form state, for the same reason the
  // prompt itself lives here — it must survive a tab switch away from Create
  // and back (M2 of the plan's adversarial review: a form-local `controlLora`
  // would silently reset whenever Create remounted — which a right-click
  // prefill's `key` bump used to do; since 台帳 §1-114 Create is never
  // remounted by a right-click, while Chained/Edit still are). `useLoras`/`useConfig` are each also called independently by
  // Create/Chain/Library (no shared cache) — this is one more call in that
  // same pre-existing pattern, needed here only to resolve `controlLoraNames`
  // for the auto-migration effect below.
  const [controlLora, setControlLora] = useState<ControlLoraSelection | null>(null);
  const configState = useConfig();
  const config = configState.status === "ready" ? configState.config : FALLBACK_APP_CONFIG;
  // 台帳 §1-104: the server's LoRA list follows the LOADED base model (H3 and
  // LTX scan different directories), so a completed switch refetches it.
  const lorasState = useLoras({ refreshKey: baseModels.active });
  // M-1 (post-implementation adversarial review, 2026-07-17): stability of
  // this Set is load-bearing (it's a dependency of the auto-migration effect
  // below) — extracted into its own hook so that stability is independently
  // unit-tested (`useControlLoraNames.test.ts`) rather than only implied by
  // this call site. See that hook's own doc comment for why a naive
  // `useMemo(..., [config, lorasState])` would be unstable.
  const controlLoraNames = useControlLoraNames(config, lorasState);
  // §1-15 (chain reference video): the depth-preprocess subset of those
  // adapters, memoized against the same stable pieces. Chain-only — it feeds
  // `useChainForm`'s `depthChainUnsupported` gate, which pre-empts the server's
  // 422 for a depth adapter on a multi-clip chain. Empty (gate off) on any
  // server whose `GET /loras` does not publish `preprocess` yet.
  const depthLoraNames = useDepthLoraNames(lorasState);
  // §1-15, plan F5/F6: control-LoRA name -> `reference_downscale_factor`, off
  // the same stable pieces — feeds `ChainedScreen`'s stage-1 comfort-budget
  // warning banner (`shell/tokenBudget.ts`'s `chainStage1Tokens`' `refScale`).
  const referenceDownscaleFactors = useReferenceDownscaleFactors(lorasState);

  // NAG (2026-07-28): the shared "Negative Prompt" accordion's settings live
  // HERE for the identical reason `prompt`/`controlLora` do — a single
  // `AppShell`-level object survives a tab switch and a right-click remount's
  // `key` bump, so Create/Chain/Batch all keep reading the same state instead
  // of each mode screen silently resetting its own copy.
  const nagControls = useNagSettings();

  // 物体追尾 (§3-54, 2026-09-11): the same single-owner arrangement as
  // `nagControls` right above — one call, one object, handed to the Toolbox
  // screen. Called HERE rather than inside that screen because the screen is
  // REMOUNTED on every routed 追尾 (the `remountTokens.toolbox` bump), which
  // would reset a screen-local copy and send the RPC out with defaults the user
  // never chose.
  const objectTracking = useObjectTrackingSettings();
  // Dynamic Prompts: single-owner state alongside `nagControls`/`objectTracking`,
  // persisted to `localStorage` and shared across Toolbox, PromptBar, and every
  // generation mode screen.
  const dynamicPromptsControls = useDynamicPromptsSettings();
  const dynamicPromptsEnabled = dynamicPromptsControls.dynamicPrompts.enabled;
  // Whether the Toolbox panel's tracking run is in flight (owner gate
  // 2026-09-11). A REF, written by the panel through `onRunningChange` and read
  // only inside `handleRoute` — the route callback must see the current value
  // without being re-created (and without re-rendering the shell) every time a
  // run starts or ends, which is the same arrangement `serverBusyRef` (declared
  // near the top of this component) uses. Nothing renders off it.
  const trackingRunningRef = useRef(false);
  const handleTrackingRunningChange = useCallback((running: boolean) => {
    trackingRunningRef.current = running;
  }, []);

  // Acceleration (2026-07-31, backend §43): same single-owner arrangement as
  // `nagControls` right above — one call, one object, handed to the Settings
  // panel (the only editor) and to Create/Chain/Batch (readers, via each
  // screen's own props). Called HERE and nowhere else so a right-click remount
  // or a tab switch can never leave two screens submitting with different
  // attention backends.
  // §1-10 (2026-08-03): the hook also needs the block-swap-prefetch capability
  // flag off the `/status` poll above, so keep-resident can be folded down
  // to its effective value for readers. Three-valued (see
  // `blockSwapPrefetchAvailability`) — `null` never disables anything.
  // Smart comfort marker (2026-08-18): `statusBody` is pulled out so
  // `sageAvailability` can read the SAME `/status` body below, one poll
  // feeding both capability flags — see the `SingleScreen` prop for why the
  // marker needs sage's own availability, not just prefetch's.
  const statusBody = serverStatus.kind === "online" || serverStatus.kind === "busy" ? serverStatus.status : null;
  const accelerationControls = useAccelerationSettings(blockSwapPrefetchAvailability(statusBody));
  // Resolved ONCE (2026-08-31): three consumers now read sage's availability —
  // Create's and Chained's comfort marker, and `handleRoute`'s right-click
  // DURATION ceiling. A plain `boolean | null`, never the `/status` body
  // itself, so the route callback's dependency list stays keyed on the flag
  // that actually matters rather than on every poll's fresh object.
  const sageAvail = sageAvailability(statusBody);
  // §3-54 (2026-09-11): whether this server can run object tracking at all,
  // off the SAME `/status` poll `sageAvail` above reads — one poll feeding both
  // capability flags, no fetch of its own (the arrangement
  // `shell/accelerationSettings.ts`'s `sageAvailability` documents).
  //
  // Read off `serverStatus` rather than `statusBody`, which is the online/busy
  // pair ONLY: a base-model switch parks the status at `loading-models` for
  // minutes, and the tracking block is still there and still true throughout.
  // Falling back to `false` for that window would put "run install-UETrack.bat"
  // in front of a user whose tracking is installed and working.
  //
  // Some of those windows carry NO `/status` body at all to read it off —
  // `checking` before the first poll lands, `offline`/`error` while the backend
  // restarts, and a `loading-models` this WebUI raised itself (`status: null`)
  // — so the last observed block is kept in a ref and fed back in. That is what
  // makes the paragraph above true rather than merely intended.
  //
  // Two-valued, NOT three-valued like sage. Sage is three-valued because the
  // server degrades gracefully when it is asked for something it lacks, so
  // "unknown" must not disable anything; tracking has no such fallback — the
  // module is installed or it is not — and "unknown" leaves the panel nothing
  // better to say than "not available".
  const lastTrackingRef = useRef<StatusResponse["tracking"]>(undefined);
  const trackingStatus = resolveTrackingStatus(
    "status" in serverStatus ? serverStatus.status : null,
    lastTrackingRef.current,
  );
  lastTrackingRef.current = trackingStatus;
  const trackingAvailable = trackingStatus?.available ?? false;

  const toasts = useToasts();
  // Header base-model switch (§3-97 P7). One toast per user action, raised from
  // the outcome the hook RETURNS rather than from a state-change effect — an
  // effect watching hook state would have to guess whether a given render's
  // state belongs to the switch the user just made or a stale one.
  //
  // The failure copy is split by kind because the remedies genuinely differ:
  // wait for a job / wait for a load / install a batch file / read what the
  // server said. A 422's wording comes from the server verbatim: it names the
  // actual incompatibility (`Docs/MULTI_ENGINE_DESIGN.md` §2.5 — "no
  // foolproofing, solve it with error quality").
  const handleBaseModelChange = useCallback(
    (id: string) => {
      void (async () => {
        const outcome = await baseModels.switchBaseModel(id);
        switch (outcome.kind) {
          case "switched": {
            const option = baseModels.options.find((o) => o.id === outcome.id);
            toasts.push({ kind: "success", message: strings.toolVersion.switched(option?.displayName ?? outcome.id) });
            return;
          }
          case "not-installed":
            toasts.push({
              kind: "warning",
              message: strings.toolVersion.notInstalled(outcome.displayName, baseModelInstaller(outcome.id)),
            });
            return;
          case "busy":
            toasts.push({ kind: "warning", message: strings.toolVersion.switchFailedBusy });
            return;
          case "loading":
            toasts.push({ kind: "warning", message: strings.toolVersion.switchFailedLoading });
            return;
          case "rejected":
            toasts.push({ kind: "error", message: strings.toolVersion.switchFailedRejected(outcome.reason) });
            return;
          case "failed":
            toasts.push({ kind: "error", message: strings.toolVersion.switchFailed(outcome.message) });
            return;
        }
      })();
    },
    [baseModels, toasts, strings],
  );
  // IME composition guard for the auto-migration effect below: a control-LoRA
  // tag typed mid-composition (e.g. Japanese IME) must not be migrated out
  // from under the still-uncommitted input. A ref (not state) because it must
  // never itself trigger a re-render/re-run — only gates what the `prompt`
  // effect below does once IT re-runs for some other reason.
  const isComposingRef = useRef(false);
  const handlePromptCompositionStart = useCallback(() => {
    isComposingRef.current = true;
  }, []);
  const handlePromptCompositionEnd = useCallback(() => {
    isComposingRef.current = false;
  }, []);

  // Auto-migration (owner decision #2): a hand-typed control-LoRA tag in the
  // prompt moves into the `controlLora` panel state instead of staying a
  // prompt tag. `mode === "single"` only — Chain has no panel to migrate
  // into, so a control tag typed there is left for `useChainForm`'s own gate
  // (Step 5) to warn about and block on instead. Idempotent: once the
  // matching tag(s) are stripped, `tags`/`matched` are empty on the next run,
  // so this is safe under StrictMode's double-invoke and safe to depend on
  // `prompt` directly (no separate "already migrated" flag needed). The last
  // matched tag wins (mirrors a user re-typing/correcting their choice); any
  // earlier ones are discarded along with it, which is what the "multiple"
  // toast variant calls out.
  //
  // Known, accepted residual gaps (post-implementation adversarial review,
  // 2026-07-17 — neither is worth the added complexity to close):
  // (a) a SECOND control tag that finishes composing in the snapshot-to-commit
  //     window of this same effect run is discarded silently (no "multiple"
  //     toast for it) rather than folded in — a one-render-frame race that's
  //     practically unreachable outside of scripted/automated input.
  // (b) under StrictMode's double-invoke, a control tag already present in the
  //     prompt at MOUNT time (not typed afterward) would toast twice — not
  //     reachable today since nothing that seeds an initial prompt (the
  //     right-click prefill flow) ever writes a lora tag into it.
  useEffect(() => {
    if (mode !== "single") return;
    if (isComposingRef.current) return;
    if (controlLoraNames.size === 0) return;
    const { tags } = parseLoraPrompt(prompt, { skipDynamicVariants: dynamicPromptsEnabled });
    const matched = tags.filter((tag) => tag.valid && controlLoraNames.has(tag.name));
    if (matched.length === 0) return;
    const chosen = matched[matched.length - 1]!;
    setControlLora({ name: chosen.name, strength: chosen.strength });
    // Functional setter (M1 of the plan's adversarial review): rewrites
    // whatever the LATEST prompt is at commit time, not the `prompt` this
    // effect closed over — otherwise a keystroke landing between this
    // effect's schedule and its commit would be silently discarded.
    setPrompt((prev) => stripLoraTagsByName(prev, controlLoraNames, { skipDynamicVariants: dynamicPromptsEnabled }));
    toasts.push({
      kind: "success",
      message:
        matched.length > 1
          ? strings.single.referenceVideo.controlLoraMigratedMultiple(chosen.name)
          : strings.single.referenceVideo.controlLoraMigratedToast(chosen.name),
    });
  }, [prompt, mode, controlLoraNames, dynamicPromptsEnabled, toasts, strings]);

  // Toast click: highlight the job in the ledger. Create, Chain AND Edit each
  // mount one (Edit gained its own on 2026-08-09), so the only mode left with
  // no ledger to highlight in is Inventory — from there, switch to Create
  // first; otherwise the highlight would target a ledger that isn't rendered
  // and the toast click would look like it did nothing.
  const handleSelectJob = useCallback((jobId: string) => {
    setMode((current) => (current === "inventory" ? "single" : current));
    setHighlightedJobId(jobId);
  }, []);

  // The confirmation dialog, awaited as a boolean: `handleRoute` asks before a
  // Chained route remounts (and discards) a dirty Chain form (I8 §3-4 ※), and the
  // recipe load asks before it overwrites. There is one dialog, so a new
  // question answers the waiting one with `false`. The Promise's `resolve` is
  // parked in a ref (not state — a function-valued state confuses the setter's
  // updater/value overload) while the texts drive whether the dialog renders.
  const confirmResolveRef = useRef<((ok: boolean) => void) | null>(null);
  const [confirmTexts, setConfirmTexts] = useState<ConfirmTexts | null>(null);
  const confirmDialog = useCallback(
    (texts: ConfirmTexts) =>
      new Promise<boolean>((resolve) => {
        confirmResolveRef.current?.(false);
        confirmResolveRef.current = resolve;
        setConfirmTexts(texts);
      }),
    [],
  );
  const answerConfirm = useCallback((ok: boolean) => {
    setConfirmTexts(null);
    const resolve = confirmResolveRef.current;
    confirmResolveRef.current = null;
    resolve?.(ok);
  }, []);

  // §3-54 物体追尾: THE way a 追尾 run is started — one road, two doors. The
  // timeline right-click (`handleRoute`'s `trackObject` branch below) and the
  // Toolbox panel's own 「🎯 追尾を開始」 button (2026-09-16) both end here, so
  // the three refusals and the remount that IS the start signal cannot drift
  // apart between the two entrances.
  //
  // The refusals speak through the shared note area whichever door was used.
  // That is a consequence of keeping one road, accepted at the owner's gate
  // (2026-09-16): the first two are unreachable from the button (it is greyed
  // both when the server cannot track and while this panel's own run is going),
  // and only the mask-drawing refusal can actually arrive from a button press
  // and land outside the panel that was clicked.
  const startTrackingFromSelection = useCallback(
    (selection: TimelineSelection) => {
      if (!trackingAvailable) {
        // Refused in the §4 guard shape: guidance only, no tab switch. Opening
        // a panel whose every control is greyed would tell the user nothing
        // the note does not, and would strand them on a tab they cannot use.
        showNote("warning", strings.notes.trackingUnavailable);
        return;
      }
      // A run is already going (owner gate 2026-09-11). Everything below would
      // remount the Toolbox screen, and a remount THROWS AWAY the running run's
      // progress subscription and its pending promise: the panel froze mid-run
      // and the fresh one reported native's `TRACK_BUSY` as a failure, while the
      // run itself quietly finished. So the second right-click is refused HERE,
      // in the §4 guard's shape — guidance only, nothing touched.
      //
      // The tab switch is the one thing still done: it puts the user in front
      // of the run the note is talking about, and it changes nothing about the
      // run (no `trackRequest`, no remount token). Native's own `TRACK_BUSY`
      // stays as the safety net for anything that gets past this ref.
      if (trackingRunningRef.current) {
        showNote("warning", strings.notes.trackingBusy);
        setMode("toolbox");
        return;
      }
      // 台帳 §3-55 (m1): native's timeline-job slot is SHARED between 追尾 and
      // the Inpainting mask render, so starting a track while a mask is being
      // drawn would only earn a `TRACK_BUSY` from native — after this app had
      // already switched tabs and remounted the Toolbox screen. Refused here in
      // the same guidance-only shape, with the Inpainting wording (it is the
      // Inpainting run that is in the way).
      if (getInpaintSlots().busy) {
        showNote("warning", strings.edit.inpainting.busyRightClick);
        return;
      }
      // The selection alone — nothing is added to make a repeat right-click on
      // the same object "look different", because nothing downstream watches
      // this object for changes.
      setTrackRequest({ selection });
      // The bump is what starts the run: `ToolboxScreen` remounts, and
      // `useObjectTracking` fires on mount (the one-shot arrangement every
      // other screen's `initialIntent` uses). Bumped explicitly here because
      // this return is long before Step 6's shared `[target]` increment.
      setRemountTokens((prev) => ({ ...prev, toolbox: prev.toolbox + 1 }));
      setMode("toolbox");
    },
    [showNote, strings, trackingAvailable],
  );

  // Unified right-click handler (I7/I11, RIGHTCLICK_REDESIGN_SPEC.md §4/§5-6/§5-9).
  // A single fixed order runs for EVERY routed command:
  //   1. selection guard (§4)  2. on-demand reconcile (§6-b)  3. #8 appendText
  //   (early-return prompt append + placement B, §3-4 #8)  4. #5 addImageKeyframe
  //   (live keyframe append, conditional placement A on the append-time count,
  //   §3-4 #5)  4b. #11 addCurrentFrameAsKeyframe (W5: the capture twin of #5 —
  //   live keyframe append, conditional placement C at the cursor)  4c. an
  //   image for one Chained clip (live; the Chained screen guards and places; a
  //   reference or a text for a clip returns right after the guard)  5.
  //   reservation-seat busy-guard (§5-6)  6. prefill delivery (§3 remount for
  //   Chain/Edit material items, a live `prefillMaterial` for Create's
  //   #2/#4/#7 (台帳 §1-114), keep-state for ✨/📷/#11)  7. reservation length
  //   source (§5-1/D3)  8. provisional placement/move (§5-9).
  const handleRoute = useCallback(async (command: RoutedMenuCommand) => {
    const bridge = nativeBridge ?? defaultBridge;
    const route = command.route;
    const action = route.action;
    const target = route.targetMode;
    const intent = route.intent;

    // ── Step 0: the routed mode must actually be runnable on the LOADED base
    // model (§3-98 P5). Greying the tab covers the tab bar; it does NOT cover
    // the timeline's own context menu, which reaches the very same modes from
    // outside this app's UI entirely.
    //
    // This has to run FIRST — ahead of the selection guard, and far ahead of
    // Step 8 — because everything below is destructive in the §4 sense: the
    // route reserves a seat and writes a ⏳ provisional onto the user's
    // timeline. The bounce effect further down cannot undo that: it fires
    // AFTER `setMode`, by which time `placeProvisional` has already put an
    // object on the timeline that nothing will ever bind to or clean up. That
    // is a real, reproducible bug (right-click 撮り直し on a base model whose
    // engine has no Retake → a stray 仮オブジェクト left behind), not a
    // hypothetical — the fix is to refuse before the write, not to tidy after.
    //
    // Refusal shape is the §4 guard contract verbatim: a guidance note and
    // NOTHING else — no tab switch, no remount, no reservation, no prefill.
    // Deliberately NOT a bounce to Single: the user right-clicked an object,
    // not a tab, so silently relocating them would be a second surprise on top
    // of the refusal. The bounce effect keeps its own job (you are already ON
    // the mode when it goes grey); this keeps you from ever arriving.
    //
    // The three early-return channels below (`appendText`,
    // `insertProvisionalResult`, `insertLatestResultHere`) declare
    // `targetMode: "single"` as a formal default they never act on, and Single
    // is never in `disabledModes` — `shell/featureScope.ts`'s table gives it no
    // row, since Single IS the baseline every engine serves. So they pass
    // through here unchanged, exactly as they must.
    //
    // A row that needs references is refused the same way while the loaded base
    // model takes none: its screen is live, but has no card to put the file in.
    if (disabledModes.includes(target) || (route.reference && !baseModels.activeConstraints.reference)) {
      showNote("warning", strings.notes.modeUnsupportedByBaseModel);
      return;
    }

    // ── Step 0, one level down: refuse an entry whose Chained panel is closed
    // (see `CHAIN_INTENT_PANELS`). Computed in place: `chainPanels` is declared later.
    const chainEntry = target === "chained" ? CHAIN_INTENT_PANELS[intent] : undefined;
    // §1-120: an engine publishing `constraints.chain.sourceAudio` (MiniMax H3)
    // takes #18 into the long-audio card's distribute mode.
    if (
      chainEntry &&
      chainPanelsDisabledFor(
        baseModels.unsupportedFeatures,
        baseModels.activeConstraints.chain?.sourceAudio != null,
      )[chainEntry.panel]
    ) {
      showNote("warning", strings.chained.unavailableOnBaseModel[chainEntry.note]);
      return;
    }

    // ── Step 1: selection guard (§4). Runs FIRST for every command: multiple-
    // selection -> undeterminable kind -> required-kind mismatch -> #1/#2 length
    // guard. On any failure, show the guidance note and do NOTHING else — no tab switch, no remount, no reservation, no
    // prefill (§4 "破壊的な動作をしない"). Layer-menu items
    // (requiredKind null) always pass the guard.
    // 台帳 §1-121: #1's length floor follows the loaded base model's default
    // carried-over frame count — MiniMax H3's is the same 22 as its published
    // `overlapFrames`; LTX keeps the slider's default (73).
    const guard = guardMenuSelection(route, command.selection, {
      v2vContextFrames: baseModels.activeConstraints.chain?.overlapFrames,
      takesReferences: baseModels.activeConstraints.reference !== null,
    });
    if (!guard.ok) {
      showNote("warning", formatMenuGuardNote(guard.note, strings.notes));
      return;
    }

    // ── Step 0 for Edit's sub-tabs (Alpha Gen 第 2 弾, generalised in §1-123):
    // Step 0 refuses a route whose whole MODE is grey; a sub-tab can be grey
    // while Edit itself stays live (LTX 2.3: Alpha Gen; MiniMax H3: everything
    // but Retake), so its right-click is refused here in the same §4 shape — a
    // note and nothing else (see `EDIT_INTENT_SUB_TABS`). Placed after the
    // selection guard and ahead of the Inpainting/Outpainting/Retake handling
    // below. Computed in place rather than read from `editSubTabs` below: that
    // const is declared after this callback is created.
    const editSubTab = target === "edit" ? EDIT_INTENT_SUB_TABS[intent] : undefined;
    if (editSubTab && editSubTabsDisabledFor(baseModels.unsupportedFeatures)[editSubTab]) {
      showNote("warning", strings.edit.unavailableOnBaseModel[editSubTab]);
      return;
    }

    // ── A text for one Chained clip's own prompt. Live, no remount. No provisional
    // and no reservation-seat check: like a second keyframe, it joins the chain
    // being built instead of starting a generation. The Chained screen appends it.
    if (intent === "text-to-clip" && route.clipIndex !== undefined) {
      const text = command.selection.selected[0]?.textContent ?? "";
      if (text.length === 0) {
        showNote("warning", strings.notes.promptTextEmpty);
        return;
      }
      dispatchChainCommand({ type: "text", clipIndex: route.clipIndex, text });
      setMode(target);
      return;
    }

    // ── A file for the first free Reference card of its kind (base models whose
    // constraints carry `reference` — MiniMax H3), on Create or on one Chained
    // clip. The `reference` rows always; #2 and #7, which on LTX fill the
    // IC-LoRA / A2V slot below, on such a base model too. A live command, so
    // nothing is remounted (the prompt and the other cards survive), and like a
    // second keyframe: no provisional and no reservation-seat check.
    const referenceKind = baseModels.activeConstraints.reference
      ? (route.reference ?? (action === "referenceVideo" ? "video" : action === "audioToVideo" ? "audio" : undefined))
      : undefined;
    if (referenceKind) {
      const item = command.selection.selected[0];
      let material: ReferenceMaterial;
      if (referenceKind === "audio") {
        // The selected audio or video object's own sound over its ribbon range
        // (solo, `extractObjectAudio`).
        if (!item) {
          showNote("warning", strings.notes.sourceFileMissing);
          return;
        }
        showNote("info", strings.notes.extractingObjectAudio);
        const loadsAtStart = recipeLoadsRef.current;
        try {
          const { filePath, fileName } = await extractObjectAudio(bridge, item);
          material = { kind: referenceKind, filePath, fileName };
        } catch (err) {
          if (recipeLoadsRef.current === loadsAtStart) {
            showNote("warning", extractAudioFailureNote(err, strings.notes));
          }
          return;
        }
        if (recipeLoadsRef.current !== loadsAtStart) return;
      } else {
        const filePath = item?.filePath ?? null;
        material = { kind: referenceKind, filePath, fileName: filePath ? fileNameFromPath(filePath) : "" };
        if (referenceKind === "video") {
          // The ribbon's own range, exactly as the IC-LoRA #2 path trims it; the
          // card's seconds are the TRIMMED length.
          const decision = decideSourceTrim(item, command.selection);
          const query = trimQuery(decision);
          material.opts = {
            ...(query ? { query } : {}),
            ...(decision.trim ? { durationSec: decision.durationSec } : {}),
          };
        }
      }
      if (route.clipIndex === undefined) {
        dispatchCreateCommand({ type: "addReference", ...material });
      } else {
        dispatchChainCommand({ type: "reference", clipIndex: route.clipIndex, ...material });
      }
      setMode(target);
      return;
    }

    // ── §3-54 物体追尾 (trackObject): the Toolbox tab's tracking panel. An
    // early-return channel, and the FIRST route that is not a generation origin
    // at all — it edits the object the user already has (keyframes onto the
    // selected 部分フィルタ) and produces no clip, so everything below this
    // point is irrelevant to it:
    //  - no reconcile and no reservation seat (Steps 2/5/8): there is nothing
    //    to place, so there is no seat to take or to be blocked by;
    //  - no `serverBusyRef` check (Step 4d's shape): tracking runs on the CPU
    //    in a separate worker, so it neither waits for a generation nor blocks
    //    one (design doc §18). This is the one long operation in the app that
    //    is deliberately outside the one-job-at-a-time discipline;
    //  - no `pendingIntent`: the payload is a selection, not a form seed.
    //
    // Placed right after Step 1 so the §4 guard still runs first — the
    // required-kind check is what refuses "追尾 on a video" with the ordinary
    // mismatch note before any of this.
    if (action === "trackObject") {
      startTrackingFromSelection(command.selection);
      return;
    }

    // ── 台帳 §3-55 Inpainting (`inpaintPartialFilter` / `inpaintVideo`): the
    // Edit tab's Inpainting sub-tab. The app's FIRST flow fed by two separate
    // right-clicks (owner decision D6), which is what makes it an early-return
    // channel of its own rather than an ordinary Step 6 prefill:
    //  - the payload goes into the MODULE-level store
    //    (`timeline/inpaintSlots.ts`), not into `pendingIntent`, because the
    //    SECOND right-click must not wipe what the first one delivered. The
    //    store is what makes either order work (実機ゲート G2);
    //  - **NO REMOUNT, and no `pendingIntent` at all** (敵対的レビュー M2/M3).
    //    The remounting Chained/Edit routes bump `remountTokens` so the target
    //    screen re-reads a one-shot payload; this one must not, because this flow takes TWO
    //    right-clicks and a remount between them throws away everything the
    //    screen itself holds — the frames field, the seed, the upload in
    //    flight, the mask progress. Tabs are always mounted, so switching mode
    //    is enough to show the panel, and the store's `subTabRequest` counter
    //    is what tells `EditScreen` to select the Inpainting sub-tab;
    //  - no reservation seat and no busy-guard (Steps 5/8): the seat is taken
    //    at GENERATE time (owner decision D8, where the mask is rendered too),
    //    so taking one here would reserve it twice over for one generation —
    //    both table rows carry `placement: null` accordingly.
    //
    // Placed after Step 1 so the §4 guard runs first — the required-kind check
    // is what refuses "a video as the mask" and "a 部分フィルタ as the target"
    // with the ordinary mismatch note, before anything is stored.
    if (action === "inpaintPartialFilter" || action === "inpaintVideo") {
      const item = command.selection.selected[0];
      if (!item) return; // `guardMenuSelection` already refused this; belt and braces.
      // 敵対的レビュー m1: a mask render / upload / submit is in flight. Swapping
      // either input underneath a run in progress would make the mask and the
      // request disagree about what is being repainted, so the right-click is
      // refused in the §4 guard's shape — guidance only, nothing stored, no tab
      // switch (the user is already looking at the run if they are on Edit).
      if (getInpaintSlots().busy) {
        showNote("warning", strings.edit.inpainting.busyRightClick);
        return;
      }
      if (action === "inpaintPartialFilter") {
        publishInpaintPartialFilter({
          layer: item.layer,
          frameStart: item.frameStart,
          frameEnd: item.frameEnd,
          // The project's own fps, carried so the panel can place the window
          // without waiting for its `getEditInfo`.
          rate: command.selection.rate,
          scale: command.selection.scale,
          // 中間点の枚数 — the third value the design doc's card shows. Derived
          // here (not in the panel) so the selection snapshot's own field name
          // stops at this boundary.
          midpoints: midpointsFromSectionCount(item.sectionCount),
        });
      } else {
        publishInpaintTarget({ item, selection: command.selection });
      }
      setMode("edit");
      return;
    }

    // ── W2 (⬇ insertProvisionalResult): the right-clicked object is a Nz-Videomni
    // provisional reservation. When its backing job is already completed, run
    // the SAME replace-insert the panel's 🎞 button does (`downloadAndInsertVideo`
    // with no `plainInsertAt` → `insertForJob`, which replaces the marker in
    // place). This is an early-return channel: no mode switch, no reservation, no
    // provisional placement — feedback is a toast (not a note — W2 does not
    // surface a retreat), matching the job
    // ledger's own settle toasts. The job is resolved out of the mirrored ledger
    // by the object's `NzVideomni#<jobId>` name (the `menuInvoked` snapshot already
    // carries `objectName`, so `needsSelection` is false and nothing is re-queried).
    if (action === "insertProvisionalResult") {
      const objectName = command.selection.selected[0]?.objectName ?? null;
      const match = objectName ? /^NzVideomni#(.+)$/.exec(objectName) : null;
      if (match === null) {
        // (a) not a Nz-Videomni reservation object.
        toasts.push({ kind: "warning", message: strings.menuInsert.notProvisional });
        return;
      }
      const jobId = match[1]!;
      const job = jobsRef.current.find((j) => j.job_id === jobId);
      if (job === undefined) {
        // (b) the reservation's job is not (or no longer) in the ledger — e.g. a
        // never-generated `pending-…` reservation, or a job cleared server-side.
        toasts.push({ kind: "warning", message: strings.menuInsert.jobNotFound });
        return;
      }
      if (job.status === "completed") {
        // (c) done — insert (replace) exactly like the 🎞 button.
        try {
          const result = await downloadAndInsertVideo(bridge, jobId);
          // Y3 (W2 shared ✅, 非対称案): publish this job's insert so its
          // JobCard(s) flip 🎞→✅ in sync — W2's insert happens HERE in AppShell,
          // not in a card, so without this the ledger/History cards for the
          // just-inserted job would stay 🎞. Carry `filePath` so a ✅→🎞
          // re-insert reuses the download (avoids "Could not open destination
          // file"). ONLY W2 publishes — the manual per-card 🎞 stays
          // instance-local (unchanged). Marked ONLY on success (never in catch).
          markJobInserted(jobId, result.filePath);
          toasts.push({ kind: "success", message: strings.menuInsert.inserted });
        } catch {
          toasts.push({ kind: "warning", message: strings.menuInsert.insertFailed });
        }
      } else if (job.status === "queued" || job.status === "running") {
        // (d) still generating.
        toasts.push({ kind: "warning", message: strings.menuInsert.notReady });
      } else {
        // (e) failed / cancelled — no result to insert.
        toasts.push({ kind: "warning", message: strings.menuInsert.jobFailed });
      }
      return;
    }

    // ── W3 (⬇ insertLatestResultHere): a layer-menu quick-insert. Drop the most
    // recently completed generation result at the right-click position as a
    // PLAIN insert (`downloadAndInsertVideo`'s `plainInsertAt`), which bypasses
    // the replace-RPC so any provisional at the cursor is left untouched. Also an
    // early-return channel (no mode switch, no reservation): toast feedback, plus
    // the frontmost-layer note when the insert retreated (usedFallback).
    if (action === "insertLatestResultHere") {
      const latest = latestCompletedJob(jobsRef.current);
      if (latest === null) {
        toasts.push({ kind: "warning", message: strings.menuInsert.noCompleted });
        return;
      }
      const { cursorLayer, cursorFrame } = command.selection;
      // Guard against an unresolved cursor (native reports -1 for an unknown
      // layer/frame). Inserting position-less could drop the clip somewhere
      // unexpected, so abort with a note instead of mis-placing it.
      if (cursorLayer < 0 || cursorFrame < 0) {
        toasts.push({ kind: "warning", message: strings.menuInsert.noCursor });
        return;
      }
      try {
        const result = await downloadAndInsertVideo(bridge, latest.job_id, undefined, {
          plainInsertAt: { layer: cursorLayer, frame: cursorFrame },
        });
        toasts.push({ kind: "success", message: strings.menuInsert.insertedLatest });
        if (result.usedFallback) showNote("warning", strings.notes.insertedOnFrontmostLayer(result.layer + 1));
      } catch {
        toasts.push({ kind: "warning", message: strings.menuInsert.insertLatestFailed });
      }
      return;
    }

    // ── Step 2: on-demand re-sync (§6-b insurance). Rebuild the seat from the
    // LIVE timeline BEFORE any busy-guard so the decision is based on the
    // timeline 実体 rather than stale in-memory state — now ahead of the #5/#8
    // channels too, since both consult the reservation seat (§5-6). Closes the
    // reload gap even when the `projectLoaded` push (subscribed below) never
    // fired. Swallow any rejection so a reconcile hiccup never blocks the
    // right-click; `reconcileFromTimeline` resolves an RPC failure to `idle`
    // internally, so on failure we simply fall through.
    try {
      // X2(b): pass the ledger's terminal jobs so a stale `NzVideomni#<jobId>` tag
      // from an already-settled job doesn't get resurrected to `generating` (the
      // permanent post-422 block) — this reconcile runs BEFORE the busy-guard.
      await reconcileFromTimeline(bridge, terminalJobIds(jobsRef.current));
    } catch {
      // never block the right-click on a reconcile hiccup
    }

    // Shared provisional reservation for every generation-origin item (§5-9):
    // `reservePlacement` inserts a fresh placeholder when the seat is idle, or
    // MOVES the existing unbound reservation (§5-6 用途b). A normal insert/move
    // shows NO note — the provisional appearing on the timeline is the feedback
    // (§6 思想); only the layer_max+1 fallback gets one, layer shown +1 (§6-3).
    // Fire-and-forget so it never blocks the tab switch / prefill already done.
    const placeProvisional = (opts: {
      // W0: `"D"` (Retake, 選択範囲と頭を揃える) rides the same helper —
      // `reservePlacement`/`placementParams` maps it onto native's `"B"`.
      // 素材（末尾）v2: so does `"E"` (末尾合わせ), by the same mapping.
      placement: "A" | "B" | "C" | "D" | "E";
      material?: { layer: number; frameStart: number; frameEnd: number } | undefined;
      cursor?: { layer: number; frame: number } | undefined;
      numFrames: number;
      genFps: number;
      /** I6 Join: called with the fresh reservation's `pending-…` id once the
       * placeholder is on the timeline, so a v2v continuation can record its
       * source object's location keyed by that id (`sourceLocationMap`). */
      onReserved?: ((pendingId: string) => void) | undefined;
    }) => {
      void (async () => {
        try {
          // Stage 1 (§5-5 段階1): a fresh reservation / move always reads
          // "AI video will be placed here…" — fixed ASCII copy, NOT the prompt
          // (emoji-free so it never tofus in the AviUtl2 default font). The prompt
          // head only appears at stage 2 (Generate-time bind).
          const result = await reservePlacement(bridge, {
            placement: opts.placement,
            material: opts.material,
            cursor: opts.cursor,
            numFrames: opts.numFrames,
            genFps: opts.genFps,
            textPrefix: strings.provisional.reservedPrefix,
            displayText: strings.provisional.reservedBody,
          });
          opts.onReserved?.(result.pendingId);
          if (result.usedFallback) {
            showNote("warning", strings.notes.insertedOnFrontmostLayer(result.placedLayer + 1));
          }
        } catch {
          // A reservation-insert failure note is out of scope here; swallow so
          // it never breaks the mode switch / prefill already applied.
        }
      })();
    };

    // The keep-panel-state length source (§5-1/D3): #8/#5/✨/📷 do not remount
    // Create, so their placeholder length must match the LIVE form the user will
    // generate from — the published DURATION/fps, falling back to config defaults
    // before Create ever publishes.
    const publishedForKeepState = getPublishedFormValues();
    const keepStateNumFrames = publishedForKeepState?.numFrames ?? config.generation_defaults.num_frames;
    const keepStateGenFps = publishedForKeepState?.frameRate ?? config.generation_defaults.frame_rate;

    // W8 (#9 ✨ / #10 📷): the two keep-panel-state cursor items live-SET the
    // Create form's DURATION to the resolution's comfort ceiling — resolved ONCE
    // here from the live form's published width/height (these items never remount
    // Create, so there is no initial-seed path). The same value is used for both
    // the `setDuration` live command AND the reservation length below, so the
    // placeholder and the form can never diverge. `null` — nothing published yet,
    // or an unresolvable ceiling — means neither the form nor the reservation is
    // rewritten: both stay at the current published DURATION.
    //
    // 2026-08-31: #9/#10 do NOT go through `resolvePrefillSeed` (they never
    // remount Create), so the SMART ceiling is resolved here the same way that
    // function does it — off the LIVE published width/height, which is exactly
    // the geometry Create's own marker is reading at that moment. No matching
    // row (LTX 2.3's default configuration on 4bit / Q6_K, an older backend) leaves the field
    // off entirely and `computeTargetNumFrames` does its legacy lookup.
    //
    // Gated on the SAME intent check `cursorItemCeilingNumFrames` below uses
    // (single ternary, D tidy) — every other action reaching this shared
    // function has no use for either value, so there is no reason to spend a
    // `resolveComfortRow` lookup on it.
    //
    // The loaded base model's own frame floor/ceiling and
    // grid, and — for an engine the served comfort table has no profile for —
    // no ceiling at all, so #9/#10 leave DURATION as the live form already
    // holds it (on the grid) instead of rewriting it with the LTX lookup. A
    // sequence-rows engine (MiniMax H3, ledger §1-119) takes its rows line with
    // the item's keyframe count and no Reference card, and never falls to the
    // LTX lookup either (`singleLegacySpillTable`).
    const cursorItemFrameLimits = frameLimitsFor(baseModels.activeConstraints, config.limits.max_num_frames);
    const cursorItemRowsBudget = resolveSequenceRowsBudget(
      config.limits,
      baseModels.activeEngineFamily,
      baseModels.activeQuantClass,
    );
    const cursorItemSpillFreeFrames = singleLegacySpillTable(config.limits, baseModels.activeEngineFamily);
    const cursorItemComfortRow =
      (intent === "text-to-video" || intent === "image-from-frame") &&
      publishedForKeepState &&
      cursorItemRowsBudget === null &&
      cursorItemSpillFreeFrames !== null
        ? resolveComfortRow(
            config.limits,
            baseModels.activeEngineFamily,
            accelerationControls.acceleration,
            sageAvail,
            baseModels.activeWeightClass,
          )
        : null;
    const cursorItemSmartCeiling =
      (intent === "text-to-video" || intent === "image-from-frame") && publishedForKeepState && cursorItemRowsBudget !== null
        ? h3ComfortFrames(
            {
              width: publishedForKeepState.width,
              height: publishedForKeepState.height,
              keyframeCount: seedKeyframeCount(intent),
              references: H3_NO_CONDITIONING.references,
            },
            cursorItemRowsBudget,
            cursorItemFrameLimits.minNumFrames,
            cursorItemFrameLimits.maxNumFrames,
          )
        : cursorItemComfortRow && publishedForKeepState
          ? comfortFramesForBudget(
              publishedForKeepState.width,
              publishedForKeepState.height,
              cursorItemComfortRow.singleBudget,
              cursorItemFrameLimits.minNumFrames,
              cursorItemFrameLimits.maxNumFrames,
              cursorItemComfortRow.spatialFactor,
              cursorItemComfortRow.temporalFactor,
            )
          : null;
    const cursorItemCeilingNumFrames =
      (intent === "text-to-video" || intent === "image-from-frame") && publishedForKeepState
        ? computeTargetNumFrames({
            policy: "comfortCeiling",
            width: publishedForKeepState.width,
            height: publishedForKeepState.height,
            spillFreeFrames: cursorItemSpillFreeFrames,
            minNumFrames: cursorItemFrameLimits.minNumFrames,
            maxNumFrames: cursorItemFrameLimits.maxNumFrames,
            frameGrid: baseModels.activeConstraints.frameGrid,
            ...(cursorItemSmartCeiling !== null ? { comfortCeilingFrames: cursorItemSmartCeiling } : {}),
          })
        : null;

    // ── Step 3: #8 appendText (§3-4 #8 / §5-9 system B). Early-return channel:
    // append the text object's body to the shared prompt, then reserve a
    // provisional head-aligned with the text object. No tab switch, no remount.
    // Order is the strict §5-6 reading: busy-guard FIRST (a ⏳生成中 seat refuses
    // even the append), then empty-body guard (no append, no reservation), then
    // append + receipt + placement.
    if (action === "appendText") {
      if (getReservationPhase() === "generating") {
        showNote("warning", strings.notes.reservationBusy);
        return;
      }
      const text = command.selection.selected[0]?.textContent ?? "";
      if (text.length === 0) {
        // §3-4 #8 空本文: nothing to append, and no provisional either.
        showNote("warning", strings.notes.promptTextEmpty);
        return;
      }
      // §3-4 #8 区切り: a single newline between the existing prompt and the
      // appended text; no leading newline when the prompt was empty. No length cap.
      setPrompt((prev) => (prev ? `${prev}\n${text}` : text));
      // §3-4 #8 受領ノート: shown because the change is otherwise easy to miss.
      // The ellipsis is added ONLY when the body ran past the 20-char head.
      showNote("info", strings.notes.appendedToPrompt(text.slice(0, 20), text.length > 20));
      // §5-9 system B: head-aligned with the text object on layer_max+1.
      const item = command.selection.selected[0]!;
      placeProvisional({
        placement: "B",
        material: { layer: item.layer, frameStart: item.frameStart, frameEnd: item.frameEnd },
        numFrames: keepStateNumFrames,
        genFps: keepStateGenFps,
      });
      return;
    }

    // ── Step 4: #5 addImageKeyframe (§3-4 #5 branch / §5-9). Live-append channel
    // (no remount): the branch turns on the LIVE keyframe count Create publishes
    // (`getPublishedKeyframeCount`), captured BEFORE the append the live command
    // triggers — this append 直前 count is exactly what the spec keys on.
    //  - count 0 (becomes the 1st keyframe) = a new generation origin: busy-guard,
    //    then live-append + switch + placement A off the image (§5-9 A).
    //  - count > 0 (2枚目以降) = a plain append to an existing plan: the seat is
    //    never touched (no guard, no placement) — just live-append + switch.
    if (action === "addImageKeyframe") {
      const item = command.selection.selected[0]!;
      const filePath = item.filePath;
      const fileName = filePath ? fileNameFromPath(filePath) : "";
      const becomesFirstKeyframe = getPublishedKeyframeCount() === 0;
      if (becomesFirstKeyframe) {
        if (getReservationPhase() === "generating") {
          showNote("warning", strings.notes.reservationBusy);
          return;
        }
        dispatchCreateCommand({ type: "addImageKeyframe", filePath, fileName });
        setMode("single");
        placeProvisional({
          placement: "A",
          material: { layer: item.layer, frameStart: item.frameStart, frameEnd: item.frameEnd },
          numFrames: keepStateNumFrames,
          genFps: keepStateGenFps,
        });
      } else {
        dispatchCreateCommand({ type: "addImageKeyframe", filePath, fileName });
        setMode("single");
      }
      return;
    }

    // ── Step 4b: #11 addCurrentFrameAsKeyframe (W5 §5-9). The capture twin of #5
    // (addImageKeyframe): a live keyframe append that never remounts Create, but
    // the source is the CURRENT timeline frame (captured on the Create side via
    // the `addCaptureAsKeyframe` live command) rather than a right-clicked image.
    // Same count-branched placement as #5, but system C (the layer cursor) since
    // this is a layer-menu item with no selected object:
    //  - count 0 (becomes the 1st keyframe) = a new generation origin: busy-guard,
    //    then live-append + switch + placement C at the cursor.
    //  - count > 0 (2枚目以降) = a plain append to an existing plan: the seat is
    //    never touched (no guard, no placement) — just live-append + switch.
    if (action === "addCurrentFrameAsKeyframe") {
      const becomesFirstKeyframe = getPublishedKeyframeCount() === 0;
      if (becomesFirstKeyframe) {
        if (getReservationPhase() === "generating") {
          showNote("warning", strings.notes.reservationBusy);
          return;
        }
        dispatchCreateCommand({ type: "addCaptureAsKeyframe" });
        setMode("single");
        // System C: reserve at the right-click cursor. numFrames/genFps come from
        // the LIVE published form (this keeps the panel state, no remount), same
        // source #9/#10's placement-C reservation uses.
        placeProvisional({
          placement: "C",
          cursor: { layer: command.selection.cursorLayer, frame: command.selection.cursorFrame },
          numFrames: keepStateNumFrames,
          genFps: keepStateGenFps,
        });
      } else {
        dispatchCreateCommand({ type: "addCaptureAsKeyframe" });
        setMode("single");
      }
      return;
    }

    // ── Step 4c: an image for one Chained clip (`imageToClip1`–`imageToClip6`,
    // #12 with the current frame). Live, no remount and no discard confirm: the
    // chain being built stays. Whether the image fits, whether it is the first
    // one (which sizes the chain and takes the seat, so only that one is refused
    // while a job holds it) and how long the result is are the screen's to know,
    // so it guards, notes and places (`useClipCommands`).
    if (route.clipIndex !== undefined) {
      const { selection } = command;
      const item = selection.selected[0];
      const loadsAtStart = recipeLoadsRef.current;
      let filePath = item?.filePath ?? null;
      let seat: ChainClipImageCommand["seat"];
      if (item && route.placement === "A") {
        const { layer, frameStart, frameEnd } = item;
        seat = { placement: "A", material: { layer, frameStart, frameEnd } };
      } else {
        seat = { placement: "C", cursor: { layer: selection.cursorLayer, frame: selection.cursorFrame } };
        try {
          filePath = (await bridge.request("timeline.captureFrame", {})).filePath;
        } catch {
          showNote("warning", strings.notes.captureFrameFailed);
          return;
        }
      }
      let projectSize: ChainClipImageCommand["projectSize"] = null;
      if (sizePolicy === "project") {
        try {
          const { width, height } = await bridge.request("getEditInfo", {});
          projectSize = { width, height };
        } catch {
          // The screen falls back to the material's size.
        }
      }
      if (recipeLoadsRef.current !== loadsAtStart) return;
      dispatchChainCommand({
        type: "image",
        intent,
        clipIndex: route.clipIndex,
        filePath,
        fileName: filePath ? fileNameFromPath(filePath) : "",
        selection,
        projectSize,
        seat,
      });
      setMode(target);
      return;
    }

    // ── Step 4d: §1-17 Retake の server-busy ガード（オーナー目視 2026-08-10 ①）。
    // `retakeRange` **だけ**に効かせる。Step 5 の共通ガード（予約席）に足すと、
    // 素材系/カーソル系の 9 起点まで一緒に塞がってしまう —— あちらが見ているのは
    // 「席が ⏳生成中 で埋まっているか」であって、「サーバが忙しいか」ではない。
    //
    // 判定は `serverBusyRef`（毎描画更新）越し。`handleRoute` は `useCallback`
    // でポーリング由来の値を依存に取っていない（ポーリングのたびに作り直さない
    // ため）ので、context を直読みすると初回の `false` に凍りつく。読むのは述語
    // ではなく `JobsContext` が組み立て済みの真偽値 `serverBusy` そのもので、
    // Retake パネルの Generate ボタンが使っているのと同じ 1 本。
    if (action === "retakeRange" && serverBusyRef.current) {
      showNote("warning", strings.notes.reservationBusy);
      return;
    }

    // Everything past here is a generation-origin item with placement A/B/C
    // (#1/#2/#4/#7 … material, #9/#10 cursor).
    //
    // ── Step 5: reservation-seat busy-guard (§5-6). A ⏳生成中 (a job actually in
    // flight) holds the single seat, so a new generation reservation is refused:
    // note only — no prefill, no reservation, no tab switch.
    if (getReservationPhase() === "generating") {
      showNote("warning", strings.notes.reservationBusy);
      return;
    }

    // ── Step 5.5: Chain-discard confirm (§3-4 ※). A material item lands on Chain
    // and remounts its form, discarding any in-progress chain build. Prompt ONLY
    // when the live Chain form is actually dirty (a pristine/default Chain loads
    // uninterrupted). Cancel aborts EVERYTHING that follows — no prefill, no
    // reservation, no tab switch — so this sits before Step 6. An image for a
    // clip returned at Step 4c, so `target === "chained"` is the exact gate.
    if (target === "chained" && getChainDirty()) {
      const confirmed = await confirmDialog(strings.dialogs.chainDiscard);
      if (!confirmed) return;
    }

    // ── Step 6: prefill delivery. Chain/Edit material items (#1 …)
    // remount the target form and re-apply the fresh selection (pendingIntent +
    // per-mode remount token, so the other always-mounted screens keep state).
    // Create is never remounted (台帳 §1-114): its material items #2/#4/#7 are
    // delivered live as `prefillMaterial` — the mounted screen re-seeds its
    // size/fps/DURATION per the Settings policies and attaches the material,
    // keeping the prompt and every other slot. The two keep-panel-state cursor
    // items ✨/📷 (D3) deliver nothing here; they only switch mode and reserve.
    // W5 #11 add-current-frame-keyframe is likewise a no-remount item (it lands
    // via its own early-return block above, mirroring #5, before this line is
    // reached).
    const keepPanelState =
      intent === "text-to-video" ||
      intent === "image-from-frame" ||
      intent === "add-current-frame-keyframe";
    if (!keepPanelState) {
      if (target === "single") {
        if (intent === "reference-video" || intent === "image-to-video" || intent === "audio-to-video") {
          dispatchCreateCommand({ type: "prefillMaterial", intent, selection: command.selection });
        }
      } else {
        setPendingIntent({
          intent,
          targetMode: target,
          selection: command.selection,
        });
        if (target === "chained") setChainRecipe(null);
        setRemountTokens((prev) => ({ ...prev, [target]: prev[target] + 1 }));
      }
    }
    setMode(target);

    // I9 §3-6 #10: 📷 imageFromCurrentFrame is keep-panel-state (no remount), so
    // there is no `pendingIntent` to carry its "grab the current frame" work.
    // Deliver it over the live-command channel to the always-mounted Create
    // screen instead, which captures the frame into KEYFRAMES without wiping the
    // form. Sits AFTER the busy-guard/chain-discard gates (a refused route
    // returns above and never reaches here) and BEFORE the placement-C
    // reservation below (which still runs as system C for #10). ✨ #9
    // (text-to-video) shares `keepPanelState` but delivers nothing to the form.
    if (intent === "image-from-frame") {
      dispatchCreateCommand({ type: "captureFrameToKeyframe" });
    }

    // W8 (#9/#10): live-set the Create form's DURATION to the resolution's
    // comfort ceiling (computed above from the published width/height). Only
    // fired when it actually resolved — a null ceiling leaves the form's current
    // DURATION alone. This dispatch reaches the always-mounted Create screen's
    // `setDuration` subscriber (form value only; no remount).
    if (cursorItemCeilingNumFrames !== null) {
      dispatchCreateCommand({ type: "setDuration", numFrames: cursorItemCeilingNumFrames });
    }

    // ── Step 7: reservation length source. Two families:
    //  - ✨/📷 keep their panel state, so their placeholder length matches the
    //    LIVE form the user will generate from — the published DURATION/fps
    //    (`keepStateNumFrames`/`keepStateGenFps`), or the resolution's comfort
    //    ceiling live-set above for #9/#10 (`cursorItemCeilingNumFrames`),
    //    falling back to the config defaults before Create ever publishes (D3).
    //  - Material items (#1/#2/#4/#7 …) seed the form's DURATION/fps from
    //    the shared純関数 `resolvePrefillSeed` (Chain by remounting, Create live
    //    via `prefillMaterial`). Owner requirement 2026-07-21 #1: place the
    //    provisional at that SAME derived length from the outset (not the config
    //    default), so its ribbon matches the form the instant it appears. Both
    //    call `resolvePrefillSeed` with the identical right-click inputs, so they
    //    cannot diverge here. 台帳 §1-114: for Create that includes the panel's
    //    current width/height/fps (the input of the `panel` policy, and the size
    //    kept for a material whose resolution is unknown), read from the
    //    published form values — never for Chain/Edit, whose remounted form
    //    starts from the defaults (R-4).
    //
    // Two residual, transient divergences remain — both are accepted (not bugs)
    // and both converge at Generate via `bindToJob`'s
    // `timeline.updateProvisionalReservation` re-stamp (§5-3 用途b / owner
    // requirement #2): (a) the `project` policy's async `getEditInfo` overwrite
    // recomputes the form's DURATION a beat after placement, and (b) A2V (#7)
    // supersedes the material-clamped seed once the wav is actually measured.
    // (c) #18（長尺 A2V はクリップ列を音声に合わせて組み直す。H3 は 1 クリップ目に種を使わない）.
    //
    // §1-17 Retake (`retakeRange`, 系統"D") is a THIRD, deliberately different
    // case — and it is not a residual divergence at all. Its seed is the user's
    // SELECTED RANGE converted to generation frames (`resolvePrefillSeed`'s new
    // `selectedRangeLength` policy), which is the honest length to show the
    // moment the range is picked, but it is NOT the length that will be
    // generated: the pipeline can only produce an 8n+1 window inside [73,169]
    // (`timeline/retakeWindow.ts`). Rather than let the two drift, the Retake
    // panel RE-PLACES the reservation when Generate is pressed —
    // `reservePlacement` again, with the confirmed window's start frame and
    // length, which the seat's 用途b "move" path handles — and only then
    // submits. So this one genuinely converges, by打ち直し rather than by the
    // `bindToJob` re-stamp above.
    let numFrames: number;
    let genFps: number;
    if (keepPanelState) {
      numFrames = cursorItemCeilingNumFrames ?? keepStateNumFrames;
      genFps = keepStateGenFps;
    } else {
      const seed = resolvePrefillSeed({
        intent,
        selection: command.selection,
        config,
        sizePolicy,
        fpsPolicy,
        panel:
          target === "single" && publishedForKeepState
            ? {
                width: publishedForKeepState.width,
                height: publishedForKeepState.height,
                frameRate: publishedForKeepState.frameRate,
              }
            : undefined,
        // 2026-08-31: the same three inputs Create's own comfort marker reads,
        // so a reserved provisional's ribbon is the length the remounted form
        // will show. `SingleScreen`'s own `resolvePrefillSeed` call is handed
        // the identical trio — the two must never disagree (R-4). §1-31 adds
        // the weight class to both calls likewise.
        engineFamily: baseModels.activeEngineFamily,
        acceleration: accelerationControls.acceleration,
        sageAvailable: sageAvail,
        weightClass: baseModels.activeWeightClass,
        // §1-286: the quantisation kind picks H3's per-kind rows line, as in
        // `SingleScreen`'s own call.
        quantClass: baseModels.activeQuantClass,
        // The same rules `SingleScreen` hands its own call.
        constraints: baseModels.activeConstraints,
      });
      // A seed that resolved no DURATION (e.g. a comfortCeiling intent on an
      // engine with no comfort line) or no fps leaves that value as the form
      // holds it: for Create (never remounted, 台帳 §1-114) the live published
      // value, on the grid the form keeps it on; for the remounted Chain/Edit
      // forms the config default. Either way the ribbon and the form agree.
      numFrames =
        seed.numFrames ??
        (target === "single"
          ? snapNumFrames(
              keepStateNumFrames,
              cursorItemFrameLimits.minNumFrames,
              cursorItemFrameLimits.maxNumFrames,
              baseModels.activeConstraints.frameGrid,
            )
          : config.generation_defaults.num_frames);
      genFps = seed.frameRate ?? (target === "single" ? keepStateGenFps : config.generation_defaults.frame_rate);
    }

    // ── Step 8: place (or move) the provisional per the route's placement系統
    // (§5-9). Material A/B derive the position from the selected object's frame
    // range; cursor C from the edit cursor. Shares the `placeProvisional` helper
    // with #5/#8 (a fresh insert when the seat is idle, a MOVE when reserved —
    // §5-6 用途b).
    const placement = route.placement;
    // A seat a Chained item takes is remembered, so the first image added to
    // that chain leaves it where it is.
    const onChainReserved = target === "chained" ? publishChainReservation : undefined;
    if (
      placement === "A" ||
      placement === "B" ||
      placement === "C" ||
      placement === "D" ||
      placement === "E"
    ) {
      if (placement === "C") {
        placeProvisional({
          placement,
          cursor: { layer: command.selection.cursorLayer, frame: command.selection.cursorFrame },
          numFrames,
          genFps,
        });
      } else if (placement === "D") {
        // W0 系統D (retakeRange): the position is derived from the user's
        // SELECTED FRAME RANGE, not from the object's own span — a retake's
        // output covers the range, so its head belongs at `rangeStart`. The
        // arithmetic is native's `"B"` (`layer_max+1` + `materialFrameStart`),
        // so this passes the RANGE through the same `material` slot and
        // `placementParams` maps `"D"` → `"B"` on the way out. The layer is the
        // selected object's (honest bookkeeping; `"B"` ignores it and always
        // lands on `layer_max+1`). `guardMenuSelection` already refused a
        // `hasRange: false` selection, so the range here is real.
        const item = command.selection.selected[0]!;
        placeProvisional({
          placement,
          material: {
            layer: item.layer,
            frameStart: command.selection.rangeStart,
            frameEnd: command.selection.rangeEnd,
          },
          numFrames,
          genFps,
          // Retake パネルの❌（片付け）が「自分が置いた席かどうか」を見分ける
          // ための publish。これが無いと、Create 側の右クリックで席が移動した
          // あとの❌が、他タブの⏳リボンを消してしまう
          // （`provisionalReservation.ts` の同 publish の doc を参照）。
          onReserved: (pendingId) => publishRetakeReservation(pendingId),
        });
      } else if (placement === "E") {
        // 素材（末尾）系統E (末尾合わせ): the result ENDS with the selected
        // material, so its frozen tail has to land on the material's head — i.e.
        // the provisional starts `出力長 − 凍結分` frames EARLIER than the object.
        // Native has no such placement (see `menuRouting.ts`'s `MenuPlacement`),
        // so the shift is computed here and `placementParams` maps `"E"` onto
        // `"B"`, exactly the way 系統D already does.
        //
        // 窓内モード (2026-08-17): NEITHER length is an estimate any more. The
        // frozen tail is the constant `END_SOURCE_CONTEXT_FRAMES` whatever the
        // material turns out to be, and the output length is the seeded clip
        // length itself (`forceSingleClip`), so the seat lands where the finished
        // job lands. `ChainedScreen.handleGenerate` still re-places before
        // submitting, but now only to follow an edit the user made to the clip.
        //
        // 厳密整列（素材1フレーム目=出力の第(L−錨)フレーム、2026-08-17実測確認）:
        // the server cuts `context_frames + 1` frames off the material's head
        // (the causal VAE's keyframe primer), so the output's last 8 frames
        // correspond to the material's 2nd–9th frame, and the material's OWN
        // 1st frame lands one frame further back — at output frame `L − 錨`
        // (1-indexed). `leadPixelFrames` below is therefore `numFrames −
        // (END_SOURCE_CONTEXT_FRAMES + 1)`, not just `numFrames −
        // END_SOURCE_CONTEXT_FRAMES`: the `+1` is the primer frame, which is
        // material frames 2–9 (not 1–8) that get frozen onto the anchor.
        //
        // Deliberately NO `sourceLocationMap` entry: the Generate-time re-place
        // issues a new pending id, so a map entry keyed by this one would be
        // orphaned — the screen keeps its own local anchor instead.
        //
        // 逆順Chained (2026-08-18, second stage): unaffected by clip count. The
        // right-click reservation always starts the form at ONE clip
        // (`ChainedScreen`'s `forceSingleClip`), so `numFrames` here is still
        // exactly the seat's own single-clip length whether or not the user
        // goes on to add clips — `ChainedScreen.handleGenerate`'s re-place is
        // what catches up to a later multi-clip edit, not this initial seat.
        const item = command.selection.selected[0]!;
        placeProvisional({
          placement,
          material: {
            layer: item.layer,
            frameStart: tailAlignedStartFrame({
              materialFrameStart: item.frameStart,
              leadPixelFrames: numFrames - (END_SOURCE_CONTEXT_FRAMES + 1),
              genFps,
              projectRate: command.selection.rate,
              projectScale: command.selection.scale,
            }),
            frameEnd: item.frameEnd,
          },
          // 出力長 = クリップ尺そのもの。窓内モードでは素材の分だけ伸びたりしない。
          numFrames,
          genFps,
          onReserved: onChainReserved,
        });
      } else {
        // Guard (step 1) already enforced single-selection of the right kind, so
        // selected[0] exists for material placements.
        const item = command.selection.selected[0]!;
        placeProvisional({
          placement,
          material: { layer: item.layer, frameStart: item.frameStart, frameEnd: item.frameEnd },
          numFrames,
          genFps,
          // I6 Join: only the v2v continuation (#1 extend-video) needs its source
          // object's timeline location remembered — for the joined clip's
          // "source tail − trim" insert position (JOIN_FEATURE_RESEARCH.md §4.5).
          // Keyed by the reservation's pending id; re-keyed to the real job id at
          // Generate (ChainedScreen.onSubmitted).
          onReserved:
            intent === "extend-video"
              ? (pendingId) => {
                  onChainReserved?.(pendingId);
                  recordSourceLocation(pendingId, {
                    layer: item.layer,
                    frameStart: item.frameStart,
                    frameEnd: item.frameEnd,
                    filePath: item.filePath,
                    rate: command.selection.rate,
                    scale: command.selection.scale,
                  });
                }
              : onChainReserved,
        });
      }
    }
  }, [
    nativeBridge,
    prompt,
    config,
    sizePolicy,
    fpsPolicy,
    showNote,
    strings,
    confirmDialog,
    toasts,
    // 2026-08-31 (Step 7 / #9/#10 live-set): the comfort ceiling a routed
    // DURATION seeds to now follows the loaded engine + acceleration settings,
    // so a route decided from a stale trio would seed the wrong length. A plain
    // `boolean | null` for sage rather than the `/status` body itself, so the
    // 2-second poll's fresh object never re-creates this callback.
    baseModels.activeEngineFamily,
    // §1-31: the weight class picks the comfort row beside the engine family.
    baseModels.activeWeightClass,
    // §1-286: the quantisation kind picks H3's rows line (the cursor-item
    // ceiling and the seed both read it).
    baseModels.activeQuantClass,
    // The frame grid / fps / size rules the seeds follow.
    baseModels.activeConstraints,
    accelerationControls.acceleration,
    sageAvail,
    // Step 0. A memo in `useBaseModels` keyed on the ACTIVE base model's
    // feature list, so its identity changes only on mount and on a successful
    // base-model switch — not on the 2-second job poll. Cheap enough to take as
    // a real dependency (unlike `jobs`, which Step 4c reads through `jobsRef`
    // for exactly that reason), and taking it as one is what keeps a refused
    // route from being decided by a stale list.
    disabledModes,
    // Alpha Gen 第 2 弾: the sub-tab refusal above reads the loaded base model's
    // feature list (the same memo `disabledModes` is derived from).
    baseModels.unsupportedFeatures,
    // §3-54: the 追尾 early return delegates to the shared start function, so
    // the whole function is taken as the dependency rather than the flags it
    // reads. It is itself a `useCallback` over `trackingAvailable`, so a route
    // decided from a stale "the server cannot track" answer — which would
    // either refuse a working install or open a dead panel — is still what this
    // line prevents; it now does so one level up.
    startTrackingFromSelection,
  ]);

  // Reload/startup re-sync (§2): rebuild the single reservation seat from any
  // NzVideomni#… placeholders that survived a project reload, so the busy-guard and
  // the "予約席は1つ" move behave correctly after a restart. Runs once on mount;
  // `reconcileFromTimeline` swallows any RPC failure to `idle` internally, so a
  // host without the method (or a transport error) never blocks startup. A
  // job-bound marker restored as `generating` converges back to idle via the
  // JobsContext poll -> `releaseIfSettled` path (see that function's doc).
  const reconciledRef = useRef(false);
  useEffect(() => {
    if (reconciledRef.current) return;
    reconciledRef.current = true;
    // X2(b): terminal jobs from the ledger (empty on first paint = safe side).
    void reconcileFromTimeline(nativeBridge ?? defaultBridge, terminalJobIds(jobsRef.current));
  }, [nativeBridge]);

  // §6-b (projectLoaded push): the plugin fires `timeline.projectLoaded` after a
  // project is opened/reopened (plugin.cpp's OnProjectLoad). Re-run the reconcile
  // on every fire so a provisional that survived in a reopened .aup2 rebuilds the
  // single seat — the mount-once effect above cannot catch a load that happens
  // LATER (nor a second/third open). Kept separate from that effect (which stays
  // as a harmless first-paint attempt): this one only re-subscribes when the
  // bridge identity changes, mirroring `useMenuRouter`'s subscribe->unsubscribe
  // pattern.
  useEffect(() => {
    const b = nativeBridge ?? defaultBridge;
    const unsubscribe = b.on(TIMELINE_PROJECT_LOADED_EVENT, () => {
      // X2(b): terminal jobs from the ledger so a reopened .aup2's stale settled
      // tag can't hold the seat `generating`.
      void reconcileFromTimeline(b, terminalJobIds(jobsRef.current));
    });
    return unsubscribe;
  }, [nativeBridge]);

  useMenuRouter({ onRoute: handleRoute, nativeBridge });

  // A manual tab switch is a deliberate "start fresh" gesture: drop any pending
  // prefill so returning to a mode by hand shows its plain default form rather
  // than silently re-applying a stale right-click selection.
  const handleModeChange = useCallback((next: AppMode) => {
    setPendingIntent(null);
    setMode(next);
  }, []);

  // §3-98 P5: the loaded base model's engine cannot run every mode. Greying the
  // tab (below) is not enough on its own — the user can already BE on Chained
  // when they switch base models, and a mode whose tab is disabled must not
  // stay open behind it. Bounce back to Single, which every engine can serve.
  //
  // `disabledModes` is a memo in the hook, so this effect runs when the SET
  // changes, not on every poll. `setMode` with the value it already has is a
  // no-op in React, so the ordinary case (nothing disabled) costs nothing.
  useEffect(() => {
    if (!disabledModes.includes(mode)) return;
    setPendingIntent(null);
    setMode("single");
  }, [disabledModes, mode]);

  // The Settings rows a base model's feature scope HIDES outright (not greys):
  // an engine that publishes the name does not use the field (a 422, or
  // ignored), so there is nothing left to offer. WHICH feature name closes
  // which row is the declaration table's business (`shell/featureScope.ts` —
  // §3-135); this file only receives finished booleans, exactly as
  // `chainPanels`/`editSubTabs` below do.
  //
  // Read off the published `unsupported_features`, never a base-model id.
  const settingsRowsHidden = settingsRowsHiddenFor(baseModels.unsupportedFeatures);

  // §3-135: which rows get hidden AND what gets written back when they are is
  // the one table in `shell/featureScope.ts`, not two hand-written effects here.
  // The write-back is not optional tidiness: the stored choice PERSISTS, so a
  // value picked on a base model that supports it would otherwise keep riding
  // along on every request to an engine that refuses it and 422 every job
  // (the reason the old per-row comments gave, one row at a time). Which rows
  // carry a `resets` is `FEATURE_UI` in `shell/featureScope.ts` and nowhere
  // else. Their directions differ row by row — it is the engine WITHOUT the
  // part that publishes the name — and this code never has to know that; a
  // hidden row is a hidden row.
  //
  // Runs on a leftover from a previous session and on a switch made just now
  // with the one effect and no request of its own. `unsupportedFeatures` keeping
  // a stable reference between switches is a property of `AppShell` not polling
  // `refresh()`, not something this effect relies on: should that change, a
  // rebuilt list just re-fires it and `withServerDefaults` returns the same
  // settings object, which `setState` bails out on.
  const accelerationResets = useMemo(
    () => accelerationResetsFor(baseModels.unsupportedFeatures),
    [baseModels.unsupportedFeatures],
  );
  const { resetToServerDefaults } = accelerationControls;
  useEffect(() => {
    if (accelerationResets.length === 0) return;
    resetToServerDefaults(accelerationResets);
  }, [accelerationResets, resetToServerDefaults]);
  // A stored pi-H3 version whose file `/status` explicitly reports missing goes
  // back to Off, so the job runs with the standard VAE instead of the server's
  // 422. "Unknown" moves nothing (`piH3ChoiceUnavailable`).
  const { piH3 } = accelerationControls.acceleration;
  const piH3Missing = piH3 !== "off" && piH3ChoiceUnavailable(statusBody, piH3);
  useEffect(() => {
    if (piH3Missing) resetToServerDefaults(["piH3"]);
  }, [piH3Missing, resetToServerDefaults]);

  // §3-102 (LTX 2.5 Chained, first stage): once an engine CAN chain, the
  // Chained tab stays live but the material panels its engine still cannot use
  // have to grey individually. Computed here, so
  // `ChainedScreen` receives finished booleans and never reasons about engines
  // itself (the shell's standing rule for feature scope).
  // §1-120: the A2V panel reopens on an engine whose chain takes a per-clip
  // A2V (`constraints.chain.sourceAudio` published — MiniMax H3).
  const chainPanels = chainPanelsDisabledFor(
    baseModels.unsupportedFeatures,
    baseModels.activeConstraints.chain?.sourceAudio != null,
  );
  // 台帳 §1-121: the closed parts that VANISH rather than grey (the feature
  // table's `hides`); each is also closed in `chainPanels`.
  const chainHidden = chainPanelsHiddenFor(baseModels.unsupportedFeatures);

  // Same arrangement one level down inside Edit: the tab survives as long as
  // ONE of its sub-tabs runs here (`shell/featureScope.ts`'s
  // `CONTAINER_TARGETS` — `mode.edit` closes only once EVERY sub-tab its
  // `whenAll` names has), so a sub-tab that cannot run has to grey on its own. `EditScreen` receives
  // finished booleans and never reasons about engines itself.
  const editSubTabs = editSubTabsDisabledFor(baseModels.unsupportedFeatures);

  // The same arrangement for Create's own sections and for
  // the shared Negative Prompt accordion's NAG method (below).
  // Single-clip A2V: an engine that publishes `constraints.source_audio`
  // takes the source audio on `/generate` itself; otherwise A2V stays a chain
  // submit (capability-driven — the engine id is never read).
  const singleA2vAvailable = baseModels.activeConstraints.singleSourceAudio != null;
  const singleSections = singleSectionsDisabledFor(baseModels.unsupportedFeatures, singleA2vAvailable);
  const singleHidden = singleSectionsHiddenFor(baseModels.unsupportedFeatures);
  // An engine without the NAG method (`nag`) greys the NAG radio alone, and
  // the method moves to VSF here — one way, never moved back — so a NAG
  // chosen on another base model cannot 422 a job. Modelled on the
  // acceleration resets above: the effect depends on the extracted
  // `setMethod` (stable, `useCallback(..., [])`), not on `nagControls`,
  // which is rebuilt on every render.
  const nagMethodUnavailable = nagMethodDisabledFor(baseModels.unsupportedFeatures);
  const { setMethod: setNagMethod } = nagControls;
  useEffect(() => {
    if (nagMethodUnavailable) setNagMethod("vsf");
  }, [nagMethodUnavailable, setNagMethod]);
  // Create takes a recipe from an effect here, after its own effects have run:
  // a pi-H3 change in the same commit resets its step count and shifts, and the
  // recorded values have to land on top of that.
  useEffect(() => {
    if (singleRecipe) dispatchCreateCommand({ type: "loadRecipe", load: singleRecipe });
  }, [singleRecipe]);
  const recipeLoader = useRecipeLoad({
    strings,
    baseModels,
    prompt,
    setPrompt,
    nagControls,
    nagMethodUnavailable,
    accelerationControls,
    status: statusBody,
    settingsRowsHidden,
    dynamicPromptsControls,
    controlLora,
    controlLoraNames,
    lorasState,
    confirmDialog,
    isConfirmOpen: () => confirmResolveRef.current !== null,
    deliver: (load) => {
      recipeLoadsRef.current += 1;
      setPendingIntent(null);
      if (load.recipe.target === "chained") {
        setChainRecipe(load);
        setRemountTokens((prev) => ({ ...prev, chained: prev.chained + 1 }));
      } else {
        setControlLora(load.controlLora);
        setSingleRecipe(load);
      }
      setMode(load.recipe.target);
    },
    showNote,
  });

  // §1-111 prompt token counters. The shared prompt is counted the way it is
  // sent (`<lora:>` tags stripped); Chained gets the same stripped string and
  // counts its own clips. The model key re-counts after a base-model switch or
  // a pipeline (re)load, which is where a text-encoder swap lands.
  const parsedPrompt = useMemo(
    () => parseLoraPrompt(prompt, { skipDynamicVariants: dynamicPromptsEnabled }),
    [prompt, dynamicPromptsEnabled],
  );
  const strippedPrompt = parsedPrompt.strippedPrompt;
  // 台帳 §1-104: a LoRA in the prompt that the server's list marks
  // `supported === false` gets a non-blocking note under Create's Generate
  // button (the job still runs; on LTX the server's 422 says the rest).
  // Keyed on the ready ARRAY, not `lorasState` (a new object every render) —
  // the same arrangement as `useControlLoraNames`.
  const lorasReady = lorasState.status === "ready" ? lorasState.loras : null;
  const loraUnsupportedNotice = useMemo(() => {
    if (!lorasReady) return false;
    const unsupported = new Set(lorasReady.filter((l) => l.supported === false).map((l) => l.name));
    if (unsupported.size === 0) return false;
    return parsedPrompt.loras.some((l) => unsupported.has(l.name));
  }, [parsedPrompt, lorasReady]);
  const promptTokenLimit = baseModels.activeConstraints.promptTokenLimit;
  const promptTokenModelKey = `${baseModels.active}|${pipelineLoading}`;
  const promptTokens = usePromptTokenCounts(
    { prompt: strippedPrompt, negative_prompt: nagControls.nag.text },
    promptTokenModelKey,
  );

  const chainedIntent = pendingIntent?.targetMode === "chained" ? pendingIntent : undefined;
  // W0 (2026-08-09): same one-shot hand-off as the one above — Edit is now a
  // right-click destination (every `MENU_ROUTING_TABLE` entry whose
  // `targetMode` is `"edit"`).
  const editIntent = pendingIntent?.targetMode === "edit" ? pendingIntent : undefined;

  return (
    <div className="app-shell">
      <header className="app-header">
        {/* Base-model dropdown (§3-97 P7), in the old static "Nz-Videomni"
            title's spot. Options and labels come from the server's
            `base_models[]`; picking one loads it immediately. Disabled
            whenever the server is occupied (`serverBusy`) — a second pick
            would only earn a 409, and pre-empting that here keeps the user out
            of an error they cannot act on. */}
        <BaseModelSelect
          className="app-title-select"
          options={baseModels.options}
          value={baseModels.current}
          disabled={serverBusy}
          onChange={handleBaseModelChange}
        />
        <StatusHeader state={serverStatus} onRetry={retry} />
        <ModeTabs mode={mode} onChange={handleModeChange} disabledModes={disabledModes} />
        <button
          type="button"
          className="icon-button settings-gear"
          aria-label={strings.settings.title}
          title={strings.settings.title}
          onClick={() => setSettingsOpen(true)}
        >
          ⚙
        </button>
      </header>

      <PromptBar
        value={prompt}
        onChange={setPrompt}
        // Only suppress chips on Create — the panel these names would move
        // INTO only renders there; hiding them anywhere else would just make
        // a stray control tag invisible with no other way to see/remove it.
        hiddenNames={mode === "single" ? controlLoraNames : undefined}
        onCompositionStart={handlePromptCompositionStart}
        onCompositionEnd={handlePromptCompositionEnd}
        tokenCount={promptTokens?.prompt}
        tokenLimit={promptTokenLimit}
        dynamicPromptsEnabled={dynamicPromptsEnabled}
      />

      {/* NAG (2026-07-28): one shared accordion, outside every mode tab —
          Create/Chain/Batch/Edit all read the same settings (owner decision §UX 1).
          The NAG radio greys while the loaded base model cannot run the NAG
          method; the method has been moved to VSF above. */}
      <NagAccordion
        nag={nagControls.nag}
        controls={nagControls}
        nagMethodUnavailable={nagMethodUnavailable}
        tokenCount={promptTokens?.negative_prompt}
        tokenLimit={promptTokenLimit}
      />

      {/* Shared note area (§6): tab-bar-level slot, visible on all three
          screens, above the operation panel. Renders nothing until a note is
          shown. */}
      <NoteArea note={note} onDismiss={dismissNote} />

      <div className="app-body">
        <ShowNoteProvider showNote={showNote}>
        <main className="app-mode-body">
          {/* Every mode screen stays mounted; only the active one is
              visible. The wrapper is a bare <div> (no display styling) so the
              UA's `[hidden] { display: none }` does the hiding — form values,
              expanded previews, preset selection and the like therefore
              survive a tab switch instead of being torn down with the screen.
              `role="tabpanel"` also lets tests grab the single visible panel
              (`getByRole` skips hidden subtrees) to disambiguate the now
              double-mounted UI. See `remountTokens` above for how right-click
              prefills still force a targeted remount via `key` (every mode
              but Create, which takes its right-clicks live). */}
          {/* Toolbox (§3-54, 2026-09-11): promoted from the last disabled mock
              tab to a real mode, and a right-click destination in the same
              change (`trackObject`). First in the row, matching the tab order.
              Unlike Chain/Edit it takes no `initialIntent`: the 追尾
              route carries a SELECTION to act on, not a form to seed, so the
              one-shot payload is `trackRequest` + the same remount-token
              arrangement. The settings come from this shell's single
              `useObjectTrackingSettings` call, so a remount cannot reset
              them. */}
          <div role="tabpanel" hidden={mode !== "toolbox"}>
            <ToolboxScreen
              key={`toolbox-${remountTokens.toolbox}`}
              trackingAvailable={trackingAvailable}
              trackingReason={trackingStatus?.reason}
              trackRequest={trackRequest ?? undefined}
              nativeBridge={nativeBridge}
              settings={objectTracking.tracking}
              onSearchFactorChange={objectTracking.setSearchFactor}
              onLostScoreThresholdChange={objectTracking.setLostScoreThreshold}
              onLostBehaviorChange={objectTracking.setLostBehavior}
              onSmoothingChange={objectTracking.setSmoothing}
              onFollowSizeChange={objectTracking.setFollowSize}
              onKeyframeStrideChange={objectTracking.setKeyframeStride}
              onRunningChange={handleTrackingRunningChange}
              onStartTracking={startTrackingFromSelection}
              dynamicPrompts={dynamicPromptsControls.dynamicPrompts}
              onDynamicPromptsEnabledChange={dynamicPromptsControls.setEnabled}
              onDynamicPromptsLinkSeedChange={dynamicPromptsControls.setLinkSeed}
              onDynamicPromptsWriteTemplateChange={dynamicPromptsControls.setWriteTemplateToMetadata}
              recipeLoader={recipeLoader}
            />
          </div>
          <div role="tabpanel" hidden={mode !== "single"}>
            <SingleScreen
              prompt={prompt}
              onPromptChange={setPrompt}
              baseUrl={baseUrl}
              nativeBridge={nativeBridge}
              highlightedJobId={highlightedJobId}
              onJobSubmitted={setHighlightedJobId}
              controlLora={controlLora}
              setControlLora={setControlLora}
              controlLoraNames={controlLoraNames}
              nag={nagControls.nag}
              acceleration={accelerationControls.acceleration}
              dynamicPrompts={dynamicPromptsControls.dynamicPrompts}
              sageAvailable={sageAvail}
              /* 2026-08-31: the loaded engine keys the served comfort-budget
                 table, so Create's comfort marker follows the base model. */
              engineFamily={baseModels.activeEngineFamily}
              /* §1-31: the loaded transformer's weight class picks the row
                 beside the engine family. */
              weightClass={baseModels.activeWeightClass}
              /* §1-286: the loaded H3 transformer's quantisation kind picks the
                 rows line of the comfort markers. */
              transformerQuantClass={baseModels.activeQuantClass}
              /* §1-107: the loaded H3 transformer's role (FL2VA / Ref2VA)
                 decides whether the Reference cards are sent and which
                 notice shows under Generate. */
              transformerRole={baseModels.activeTransformerRole}
              /* §3-98 P5 (M4): the Batch A2V section lives on this screen but
                 submits chain jobs, so it follows the engine's feature scope
                 rather than Create's own. §1-126: an engine publishing
                 `constraints.source_audio` (MiniMax H3) gets every row on the
                 single `/generate` instead, so the panel opens there. */
              batchUnavailable={batchA2vDisabledFor(baseModels.unsupportedFeatures, singleA2vAvailable)}
              /* The loaded base model's numeric rules and
                 the Create sections its engine closes. */
              constraints={baseModels.activeConstraints}
              sectionsUnavailable={singleSections}
              sectionsHidden={singleHidden}
              loraUnsupportedNotice={loraUnsupportedNotice}
            />
          </div>
          <div role="tabpanel" hidden={mode !== "chained"}>
            <ChainedScreen
              key={`chained-${remountTokens.chained}`}
              prompt={prompt}
              strippedPrompt={strippedPrompt}
              promptTokenLimit={promptTokenLimit}
              promptTokenModelKey={promptTokenModelKey}
              isActive={mode === "chained"}
              baseUrl={baseUrl}
              initialIntent={chainedIntent}
              recipe={chainRecipe ?? undefined}
              nativeBridge={nativeBridge}
              highlightedJobId={highlightedJobId}
              onJobSubmitted={setHighlightedJobId}
              controlLoraNames={controlLoraNames}
              depthLoraNames={depthLoraNames}
              referenceDownscaleFactors={referenceDownscaleFactors}
              nag={nagControls.nag}
              acceleration={accelerationControls.acceleration}
              dynamicPrompts={dynamicPromptsControls.dynamicPrompts}
              /* 2026-08-31: same served comfort-budget table Create reads —
                 Chained takes the row's CHAIN budget (the stage-2 window
                 guide line), which currently differs from Create's only on
                 LTX 2.5. */
              sageAvailable={sageAvail}
              engineFamily={baseModels.activeEngineFamily}
              weightClass={baseModels.activeWeightClass}
              /* §1-286: the loaded H3 transformer's quantisation kind picks the
                 rows line of the comfort markers. */
              transformerQuantClass={baseModels.activeQuantClass}
              /* §3-165: the stage-2 window dropdown names the loaded engine. */
              engineLabel={activeEngineLabel}
              loraRefreshKey={baseModels.active}
              /* §3-102: the material panels the loaded engine's feature
                 scope can take down one by one — see `chainPanels` above. */
              v2vUnavailable={chainPanels.v2v}
              a2vUnavailable={chainPanels.a2v}
              endSourceUnavailable={chainPanels.endSource}
              referenceUnavailable={chainPanels.reference}
              /* §1-106: the clips' keyframes. */
              startImageUnavailable={chainPanels.startImage}
              /* 台帳 §1-121: the parts the feature table hides outright. */
              endSourceHidden={chainHidden.endSource}
              referenceHidden={chainHidden.reference}
              startImageStrengthHidden={chainHidden.startImageStrength}
              batchI2vLongUnavailable={batchI2vLongDisabledFor(baseModels.unsupportedFeatures)}
              /* §1-106: the loaded base model's numeric rules (clip grid, size
                 multiple, fixed fps, sampling sliders, a pixel-frame
                 overlap). */
              constraints={baseModels.activeConstraints}
              /* §1-109: the per-clip Reference cards follow the same role
                 rule as Create's (not sent on FL2VA, the notices). */
              transformerRole={baseModels.activeTransformerRole}
            />
          </div>
          {/* Edit (2026-08-09): promoted from a disabled mock tab to a real
              mode, and since W0 (共通スパイン) a right-click destination too —
              `initialIntent` + `remountTokens.edit` are the identical one-shot
              prefill arrangement Create/Chain use, so an Edit-系 right-click
              remounts the screen and re-applies the fresh selection while a
              manual tab switch leaves it (and its state) alone. Outpainting is
              a real panel now (Retake is still a placeholder), so the screen
              takes the same shared prompt + ledger props Create/Chain do — it
              mounts its own `JobLedger` below the panels. */}
          <div role="tabpanel" hidden={mode !== "edit"}>
            <EditScreen
              key={`edit-${remountTokens.edit}`}
              initialIntent={editIntent}
              prompt={prompt}
              baseUrl={baseUrl}
              nativeBridge={nativeBridge}
              highlightedJobId={highlightedJobId}
              onJobSubmitted={setHighlightedJobId}
              subTabsDisabled={editSubTabs}
              /* §1-27 (2026-09-05): Create/Chained already load Settings'
                 acceleration onto their requests — Edit was missing this
                 wire, so its jobs always ran the server default config. */
              acceleration={accelerationControls.acceleration}
              dynamicPrompts={dynamicPromptsControls.dynamicPrompts}
              nag={nagControls.nag}
              /* §3-134 (2026-09-04): the loaded engine picks the Edit
                 sub-tabs' 快適上限 lines (Outpainting's warning threshold among
                 them), the same way it keys Create's and Chained's comfort
                 markers above. */
              engineFamily={baseModels.activeEngineFamily}
              /* §1-31: the comfort rows Retake's stage-2 window labels and
                 Alpha Gen's line read are matched by weight class too
                 (Outpainting's line is not). */
              weightClass={baseModels.activeWeightClass}
              /* §1-286: the loaded H3 transformer's quantisation kind picks the
                 rows line of the comfort markers. */
              transformerQuantClass={baseModels.activeQuantClass}
              /* §3-165: the Retake stage-2 window labels read the same comfort
                 row Chained's do, and name the loaded engine; Alpha Gen's line
                 reads its row through the same inputs. */
              sageAvailable={sageAvail}
              engineLabel={activeEngineLabel}
              loraRefreshKey={baseModels.active}
              /* §1-123: the Retake form follows the loaded base model's rules
                 (window grid, size multiple, fixed fps, sampling, and the H3
                 shape via `constraints.retake`) — the same input Chained
                 takes. */
              constraints={baseModels.activeConstraints}
            />
          </div>
          <div role="tabpanel" hidden={mode !== "inventory"}>
            <InventoryScreen
              key={`inventory-${remountTokens.inventory}`}
              prompt={prompt}
              onPromptChange={setPrompt}
              baseUrl={baseUrl}
              nativeBridge={nativeBridge}
              refreshKey={baseModels.active}
            />
          </div>
        </main>
        </ShowNoteProvider>
      </div>

      <Toasts onSelectJob={handleSelectJob} />

      {settingsOpen && (
        <SettingsPanel
          onClose={() => setSettingsOpen(false)}
          onSaved={retry}
          acceleration={accelerationControls.acceleration}
          onAttentionBackendChange={accelerationControls.setAttentionBackend}
          onBlockSwapPrefetchChange={accelerationControls.setBlockSwapPrefetch}
          onKeepResidentChange={accelerationControls.setKeepResident}
          onFusedGgufDequantKernelChange={accelerationControls.setFusedGgufDequantKernel}
          fusedGgufDequantKernelUnsupported={settingsRowsHidden.fusedGgufDequantKernel}
          onVaeModeChange={accelerationControls.setVaeMode}
          vaeUnsupported={settingsRowsHidden.vae}
          onKeepResidentEmbeddingsChange={accelerationControls.setKeepResidentEmbeddings}
          keepResidentEmbeddingsUnsupported={settingsRowsHidden.keepResidentEmbeddings}
          onVram16ModeChange={accelerationControls.setVram16Mode}
          vram16Unsupported={settingsRowsHidden.vram16}
          onFastVaeChange={accelerationControls.setFastVae}
          fastVaeUnsupported={settingsRowsHidden.fastVae}
          onKeepReferenceLatentsChange={accelerationControls.setKeepReferenceLatents}
          keepReferenceLatentsUnsupported={settingsRowsHidden.keepReferenceLatents}
          onKeepTextConditioningChange={accelerationControls.setKeepTextConditioning}
          keepTextConditioningUnsupported={settingsRowsHidden.keepTextConditioning}
          onTeCombinedReadChange={accelerationControls.setTeCombinedRead}
          teCombinedReadUnsupported={settingsRowsHidden.teCombinedRead}
          onSparkH3Change={accelerationControls.setSparkH3}
          onSparkH3TopkPercentChange={accelerationControls.setSparkH3TopkPercent}
          onSparkH3FullStepsChange={accelerationControls.setSparkH3FullSteps}
          sparkH3Unsupported={settingsRowsHidden.sparkH3}
          onEmbedMp4MetadataChange={accelerationControls.setEmbedMp4Metadata}
          // §3-166: the same base-model state and handler the header dropdown
          // uses — one `useBaseModels()` call, two views of it.
          baseModelOptions={baseModels.options}
          baseModelValue={baseModels.current}
          activeBaseModelId={baseModels.active}
          onBaseModelChange={handleBaseModelChange}
          serverBusy={serverBusy}
          // §3-163: the same `activeEngineFamily` the three screens already
          // take — the comfort-limit table in the panel is chosen by the
          // LOADED engine, exactly like the comfort marker is.
          engineFamily={baseModels.activeEngineFamily}
          // The panel reads sage availability straight off this existing
          // shared /status poll — no capability fetch of its own.
          serverStatus={serverStatus}
        />
      )}

      {/* Rendered while `confirmDialog` awaits the user's answer. Keyed, so the
          second of two questions in a row takes the focus like the first. */}
      {confirmTexts && (
        <ConfirmDialog
          key={confirmTexts.title}
          title={confirmTexts.title}
          body={confirmTexts.body}
          confirmLabel={confirmTexts.confirmButton}
          cancelLabel={confirmTexts.cancelButton}
          onConfirm={() => answerConfirm(true)}
          onCancel={() => answerConfirm(false)}
        />
      )}
    </div>
  );
}
