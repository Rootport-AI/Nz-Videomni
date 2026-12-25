import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import type {
  AppConfig,
  GenerateChainRequest,
  ConditioningImage,
  ReferenceInputBody,
  TransformerQuantClass,
  TransformerRole,
} from "../../api/types";
import { bridge as defaultBridge } from "../../bridge";
import type { NativeBridge } from "../../bridge";
import { useStrings } from "../../i18n/LanguageContext";
import { useJobsContext } from "../../jobs/JobsContext";
import { JobLedger } from "../../jobs/JobLedger";
import { formatFps } from "../../jobs/fpsConvert";
import { useShowNote } from "../../shell/NoteArea";
import { useToasts } from "../../shell/ToastContext";
import type { NagSettings } from "../../shell/nagSettings";
import type { AccelerationSettings } from "../../shell/accelerationSettings";
import { sparkH3StepsTooFew, sparkH3VideoTooShort } from "../../shell/accelerationSettings";
import type { DynamicPromptsSettings } from "../../shell/dynamicPromptsSettings";
import { usePrefillPolicy } from "../../shell/PrefillPolicyContext";
import { usePromptTokenCounts } from "../../shell/usePromptTokenCounts";
import { resolveSequenceRowsBudget } from "../../shell/comfortTable";
import type { GenerationConstraints } from "../../shell/generationConstraints";
import { frameLimitsFor, LTX_GENERATION_CONSTRAINTS } from "../../shell/generationConstraints";
import { H3_NO_CONDITIONING, h3ComfortFrames, h3SequenceRows } from "../../shell/h3SequenceRows";
import type { H3SequenceInput } from "../../shell/h3SequenceRows";
import { SparkH3Notes } from "../../shell/SparkH3Notes";
import { omitLoraAudioStrength } from "../../lora/loraTags";
import type { RecipeLoad } from "../../recipe/recipe";
import { isChainStage1OverBudget } from "../../shell/tokenBudget";
import { STAGE2_WINDOW_OPTIONS } from "../../shell/tokenBudget";
import type { Stage2Window } from "../../shell/tokenBudget";
import { computeTargetNumFrames } from "../../timeline/deriveDuration";
import { resolvePrefillSeed } from "../../timeline/prefillSeed";
import type { GenerationPrefill } from "../../timeline/generationPrefill";
import {
  bindToJob,
  getReservationState,
  publishChainDirty,
  publishChainReservation,
  reservePlacement,
  rollbackReservedPlacement,
} from "../../timeline/provisionalReservation";
import { rekeySourceLocation } from "../../timeline/sourceLocationMap";
import { decideSourceTrim } from "../../timeline/sourceTrim";
import type { SourceTrimDecision } from "../../timeline/sourceTrim";
import { tailAlignedStartFrame } from "../../timeline/tailAlign";
import { ConfirmDialog } from "../../shell/ConfirmDialog";
import { extractAudioFailureNote, extractObjectAudio } from "../../timeline/extractObjectAudio";
import { fileNameFromPath, omitStrength } from "../single/keyframeUtils";
import {
  CropOutputField,
  FrameRateSeedFields,
  ReservedFields,
  SamplingFields,
  SizeFields,
} from "../single/CommonGenerationFields";
import { MIN_NUM_FRAMES } from "../single/defaultConfig";
import { GenerateButtonBar } from "../single/GenerateButtonBar";
import { GenerateReasonsNote } from "../single/GenerateReasonsNote";
import { PresetDropdown } from "../single/PresetDropdown";
import { RepeatCountField } from "../single/RepeatCountField";
import { submissionFingerprint } from "../single/repeatRun";
import type { ReferenceAccordionA2v } from "../single/ReferenceAccordion";
import { useGenerationSubmit } from "../single/useGeneration";
import { clamp, roundToMultiple, snapFrameRate } from "../single/paramUtils";
import type { FrameGrid } from "../single/paramUtils";
import { useConfig } from "../single/useConfig";
import { useRepeatRun, useRepeatRunDriver } from "../single/useRepeatRun";
import {
  appendReferenceTag,
  buildReferenceBody,
  countUsedReferences,
  referenceNotices,
  referenceSendUploading,
  sequenceReferences,
  type ReferenceRules,
} from "../single/referenceRules";
import { BatchI2vLongSection } from "../batch-i2v-long/BatchI2vLongSection";
import { BatchV2vRefLongSection } from "../batch-v2v-ref-long/BatchV2vRefLongSection";
import { v2vRefLongStore } from "../batch-v2v-ref-long/store";
import { ChainAudioPanel } from "./ChainAudioPanel";
import { ChainEndSourcePanel } from "./ChainEndSourcePanel";
import { ChainReferencePanel } from "./ChainReferencePanel";
import { ClipCard } from "./ClipCard";
import { ClipKeyframes } from "./ClipKeyframes";
import type { ClipKeyframeEntry } from "./ClipKeyframes";
import { ClipReferences } from "./ClipReferences";
import { FrameChoiceRadios } from "./FrameChoiceRadios";
import { LatentAnchorAccordion } from "./LatentAnchorAccordion";
import type { ClipReferenceEntry } from "./ClipReferences";
import { buildChainReasonMessages, type ChainScreenReasonCode } from "./generateReasonMessages";
import {
  audioFramesOf,
  chainTotal,
  clipA2vTooShort,
  clipSourceAudioBody,
  declaredA2vCardOf,
  declaredA2vSlotOf,
  h3ChainA2vReasons,
  holdsLongAudio,
  pickDistributionSlot,
  planH3AudioDistribution,
} from "./h3ChainAudio";
import type { H3AudioDistributionPlan, H3ChainA2vReasonClip, H3ChainA2vReasons } from "./h3ChainAudio";
import {
  clipStartFrames,
  MAX_CHAIN_TOTAL_FRAMES,
  MAX_OVERLAP_FRAMES,
  MAX_OVERLAP_STRENGTH,
  MIN_OVERLAP_FRAMES,
  MIN_OVERLAP_STRENGTH,
  pxFromVLatent,
  snapClipNumFrames,
} from "./chainUtils";
import { SourceInputPanel } from "./SourceInputPanel";
import { useChainForm } from "./useChainForm";
import type { ChainFormInitial, UseChainFormResult } from "./useChainForm";
import { useClipImageCommands } from "./useClipImageCommands";
import type { ChainAutoValues } from "./useClipImageCommands";
import "./ChainedScreen.css";

/** §1-109: the Reference rules before any base model has published
 * `constraints.reference` — no slots, and no clip cards mounted. Once H3's
 * rules have been seen they are kept (Create's `NO_REFERENCE_RULES` /
 * `lastReferenceRulesRef` arrangement), so the cards survive a trip through
 * LTX. A copy of Create's constant: `referenceRules.ts` stays untouched and a
 * component module (`SingleScreen.tsx`) should export components only. */
const NO_REFERENCE_RULES: ReferenceRules = {
  maxImages: 0,
  maxVideos: 0,
  maxAudios: 0,
  maxTotal: 0,
  videoTotalSec: 0,
  audioTotalSec: 0,
  clipMinSec: 0,
};

export interface ChainedScreenProps {
  /** Owned by `AppShell`'s shared `PromptBar`, above the mode tabs — same
   * convention as `SingleScreen`. */
  prompt: string;
  baseUrl: string | null;
  /** One-shot right-click prefill. Seeds the common width/height from the routed
   * selection and (I8, SPEC §3-4) auto-loads the material: #1 `extend-video` →
   * the source video slot, and so on per intent. Consumed once on the remount
   * that carries it. An image for a clip does not come this way: it arrives
   * live (`useClipImageCommands`). */
  initialIntent?: GenerationPrefill | undefined;
  /** A recorded video's conditions the form starts from (Toolbox › mp4 info).
   * Consumed once on the remount that carries it, like `initialIntent`; the two
   * never come together. */
  recipe?: RecipeLoad | undefined;
  /** Test/integration seam threaded from `AppShell`; production omits it. */
  nativeBridge?: NativeBridge | undefined;
  /** The currently highlighted job (last submitted / toast-clicked). */
  highlightedJobId: string | null;
  /** U-R1: report a freshly submitted `job_id` up to `AppShell`. */
  onJobSubmitted: (jobId: string) => void;
  /** Control-LoRA names (`lora/controlLoras.ts`'s `resolveControlLoraNames`,
   * computed by `AppShell`) — §1-15: Chain now HAS a control-LoRA selection of
   * its own (`useChainForm.controlLora`), so this feeds both that dropdown and
   * the `controlLoraNeedsReference` gate. */
  controlLoraNames: ReadonlySet<string>;
  /** §1-111 token counters: the shared prompt after `<lora:>` stripping (the
   * string actually sent), the engine's limit, the key that re-counts on a
   * model change, and whether the Chained tab is shown (the tab is
   * always-mounted; clips are counted only while it is). All optional so
   * direct-render tests keep compiling — no `strippedPrompt` = no counting. */
  strippedPrompt?: string | undefined;
  promptTokenLimit?: number | null | undefined;
  promptTokenModelKey?: string | undefined;
  isActive?: boolean | undefined;
  /** §1-15: the depth-preprocess control adapters (`resolveDepthLoraNames`,
   * computed by `AppShell`), for the `depthChainUnsupported` gate. Optional so
   * direct-render tests that predate it keep compiling — omitted means the gate
   * never fires, which is also what an older server (no `preprocess` field on
   * `GET /loras`) produces. */
  depthLoraNames?: ReadonlySet<string> | undefined;
  /** §1-15, plan F5/F6: control-LoRA name -> `reference_downscale_factor`
   * (`resolveReferenceDownscaleFactors`, computed by `AppShell`) — feeds the
   * stage-1 comfort-budget warning banner's `refScale`. Optional for the same
   * reason as `depthLoraNames`: a direct-render test that omits it, or a
   * server whose `GET /loras` doesn't publish the factor, simply falls back
   * to `2` (the union-control adapters' own factor) for every name. */
  referenceDownscaleFactors?: ReadonlyMap<string, number> | undefined;
  /** NAG (2026-07-28): the shared Negative Prompt accordion's settings,
   * owned by `AppShell` (single `NagSettings` object, D1). Optional so
   * pre-existing direct-render tests that omit it keep compiling —
   * `useChainForm` defaults an omitted `nag` to the frozen `NAG_OFF`
   * sentinel. */
  nag?: NagSettings | undefined;
  /** Acceleration (2026-07-31): the Settings panel's shared
   * attention-backend choice, owned by `AppShell` (single
   * `AccelerationSettings` object, D1). Optional for the same reason as
   * `nag` above — `useChainForm` defaults it to the frozen
   * `ACCELERATION_DEFAULTS` sentinel, which sends nothing. */
  acceleration?: AccelerationSettings | undefined;
  /** Dynamic Prompts settings owned by `AppShell`. */
  dynamicPrompts?: DynamicPromptsSettings | undefined;
  /** Smart comfort marker (2026-08-31): whether the server reports
   * SageAttention as usable (`shell/accelerationSettings.sageAvailability`,
   * resolved once by `AppShell` off the `/status` poll). Together with
   * {@link ChainedScreenProps.engineFamily} it selects the served
   * `config.limits.comfort_budgets` row whose CHAIN budget draws the stage-2
   * window guide line. Optional for the same reason as `nag`/`acceleration`
   * above — omitted means `null` ("unknown"), which never demotes sage. */
  sageAvailable?: boolean | null | undefined;
  /** Smart comfort marker (2026-08-31): the LOADED base model's engine family
   * (`useBaseModels().activeEngineFamily`) — the key into the served
   * comfort-budget table. Omitted/`""` ⇒ "engine unknown" ⇒ the compatibility
   * shim in `shell/comfortTable.ts`, i.e. the pre-table behaviour, so every
   * direct-render test that predates it keeps compiling. */
  engineFamily?: string | undefined;
  /** §1-31: the LOADED transformer's weight class
   * (`useBaseModels().activeWeightClass`), passed beside
   * {@link engineFamily} to `useChainForm`'s `resolveComfortRow`.
   * Omitted/`""` ⇒ unknown. */
  weightClass?: string | undefined;
  /** §1-286: the LOADED MiniMax H3 transformer's quantisation kind
   * (`useBaseModels().activeQuantClass`), which picks the per-kind rows line
   * for every clip's marker and the right-click seed
   * (`resolveSequenceRowsBudget`). Omitted/`null` ⇒ the default line. */
  transformerQuantClass?: TransformerQuantClass | null | undefined;
  /** §3-165: the LOADED base model's display name (`/models`
   * `base_models[].display_name`), printed in the stage-2 window dropdown's
   * labels. Omitted ⇒ `""`. */
  engineLabel?: string | undefined;
  /** 台帳 §1-104: the LOADED base model's id, used only as `useLoras`'s
   * `refreshKey` (the server's LoRA list follows the base model). Omitted ⇒
   * fetched once on mount, as before. */
  loraRefreshKey?: string | undefined;
  /** §3-102 (LTX 2.5 Chained, first stage): the material panels the
   * LOADED base model's engine cannot use, computed by `AppShell` from
   * `useBaseModels`' `unsupportedFeatures` (`shell/featureScope.ts`'s
   * `chainPanelsDisabledFor`) — this screen receives finished booleans and
   * never reasons about engines itself.
   * Each greys ONE panel and shows the matching line from
   * `strings.chained.unavailableOnBaseModel`; the Chained tab itself stays
   * live, because an engine that cannot chain at all loses the whole tab one
   * level up (`disabledModesFor`). Optional so the many direct-render tests
   * that predate them keep compiling — omitted means "no restriction", which
   * is also what an older server (no `unsupported_features`) produces.
   *
   * Material attached before a switch stays visible; Generate is blocked by
   * `materialInClosedPanel` and the clear button stays live — except in a
   * panel that is also HIDDEN (below), whose material reads as absent. */
  v2vUnavailable?: boolean | undefined;
  a2vUnavailable?: boolean | undefined;
  endSourceUnavailable?: boolean | undefined;
  referenceUnavailable?: boolean | undefined;
  /** §1-106 (`chain_start_image`): the clips' keyframes are closed on the
   * loaded base model. No shipped engine publishes it since 台帳 §1-121. Same
   * finished-boolean contract as the flags above. */
  startImageUnavailable?: boolean | undefined;
  /** 台帳 §1-121: the closed parts the feature table HIDES outright
   * (`featureScope.chainPanelsHiddenFor`; MiniMax H3) — the 素材（末尾） and
   * IC-LoRA accordions are not rendered, and the keyframe cards' strength
   * slider is not either. Material left in a hidden panel (attached
   * on another base model) reads as absent: it neither blocks Generate nor
   * rides on the request, and comes back on a switch to a base model that
   * shows the panel. A hidden keyframe strength is not sent. Omitted =
   * nothing hidden. */
  endSourceHidden?: boolean | undefined;
  referenceHidden?: boolean | undefined;
  startImageStrengthHidden?: boolean | undefined;
  /** §1-106 (`chain_start_image`): the Batch i2v-long section (every row puts
   * its image on clip 0) is closed — not rendered at all. Independently of
   * this, it is also not rendered while Batch Chained: MiniMax H3 is (裁定 119
   * — that batch takes images itself), and this flag does not reach that
   * batch's image rows. */
  batchI2vLongUnavailable?: boolean | undefined;
  /** 台帳 §1-104 / §1-106: the loaded base model's LoRAs have one strength
   * only (`featureScope.loraAudioStrengthHiddenFor`) — the request then
   * carries no `audio_strength`, exactly as Create's does. Omitted = sent. */
  loraAudioHidden?: boolean | undefined;
  /** §1-106: the loaded base model's numeric rules
   * (`useBaseModels().activeConstraints`, the object Create reads) — the clip
   * grid, the size multiple, a fixed fps, the sampling sliders and the
   * pixel-frame overlap. Omitted = LTX, so direct-render tests are unchanged. */
  constraints?: GenerationConstraints | undefined;
  /** §1-109: the loaded MiniMax H3 transformer's role
   * (`useBaseModels().activeTransformerRole`) — on FL2VA the clips' Reference
   * cards are not sent, and it picks the notices under Generate (Create's
   * rule). Omitted/`null` = unknown (a Hybrid: sent, no role notice). */
  transformerRole?: TransformerRole | null | undefined;
}

/** The Chain screen: `POST /generate/chain` with a single, auto-detected mode
 * (attach a source video → V2V continuation, otherwise a from-scratch clip
 * concatenation — no user-selectable submode). U-R1: submission goes through
 * the slim `useGenerationSubmit` (`submitChain`) Create also uses, and the
 * right column stacks the Generate button, a submit-error row, and the shared
 * `JobLedger`; `SizeFields`/`FrameRateSeedFields` still supply the common
 * width/height/frame_rate/seed section. */
export function ChainedScreen({
  prompt,
  strippedPrompt,
  promptTokenLimit,
  promptTokenModelKey,
  isActive,
  baseUrl,
  initialIntent,
  recipe,
  nativeBridge,
  highlightedJobId,
  onJobSubmitted,
  controlLoraNames,
  depthLoraNames,
  referenceDownscaleFactors,
  nag,
  acceleration,
  dynamicPrompts,
  sageAvailable,
  engineFamily,
  weightClass,
  transformerQuantClass,
  engineLabel,
  loraRefreshKey,
  v2vUnavailable,
  a2vUnavailable,
  endSourceUnavailable,
  referenceUnavailable,
  startImageUnavailable,
  endSourceHidden,
  referenceHidden,
  startImageStrengthHidden,
  batchI2vLongUnavailable,
  loraAudioHidden,
  constraints,
  transformerRole,
}: ChainedScreenProps) {
  const strings = useStrings();
  const configState = useConfig();

  if (configState.status === "loading") {
    return <p className="hint">{strings.single.loadingConfig}</p>;
  }

  return (
    <ChainedScreenBody
      config={configState.config}
      usingFallback={configState.usingFallback}
      prompt={prompt}
      strippedPrompt={strippedPrompt}
      promptTokenLimit={promptTokenLimit}
      promptTokenModelKey={promptTokenModelKey}
      isActive={isActive}
      baseUrl={baseUrl}
      initialIntent={initialIntent}
      recipe={recipe}
      nativeBridge={nativeBridge}
      highlightedJobId={highlightedJobId}
      onJobSubmitted={onJobSubmitted}
      controlLoraNames={controlLoraNames}
      depthLoraNames={depthLoraNames}
      referenceDownscaleFactors={referenceDownscaleFactors}
      nag={nag}
      acceleration={acceleration}
      dynamicPrompts={dynamicPrompts}
      sageAvailable={sageAvailable}
      engineFamily={engineFamily}
      weightClass={weightClass}
      transformerQuantClass={transformerQuantClass}
      engineLabel={engineLabel}
      loraRefreshKey={loraRefreshKey}
      v2vUnavailable={v2vUnavailable}
      a2vUnavailable={a2vUnavailable}
      endSourceUnavailable={endSourceUnavailable}
      referenceUnavailable={referenceUnavailable}
      startImageUnavailable={startImageUnavailable}
      endSourceHidden={endSourceHidden}
      referenceHidden={referenceHidden}
      startImageStrengthHidden={startImageStrengthHidden}
      batchI2vLongUnavailable={batchI2vLongUnavailable}
      loraAudioHidden={loraAudioHidden}
      constraints={constraints}
      transformerRole={transformerRole}
    />
  );
}

interface ChainedScreenBodyProps {
  config: AppConfig;
  usingFallback: boolean;
  prompt: string;
  strippedPrompt?: string | undefined;
  promptTokenLimit?: number | null | undefined;
  promptTokenModelKey?: string | undefined;
  isActive?: boolean | undefined;
  baseUrl: string | null;
  initialIntent?: GenerationPrefill | undefined;
  recipe?: RecipeLoad | undefined;
  nativeBridge?: NativeBridge | undefined;
  highlightedJobId: string | null;
  onJobSubmitted: (jobId: string) => void;
  controlLoraNames: ReadonlySet<string>;
  depthLoraNames?: ReadonlySet<string> | undefined;
  referenceDownscaleFactors?: ReadonlyMap<string, number> | undefined;
  nag?: NagSettings | undefined;
  acceleration?: AccelerationSettings | undefined;
  dynamicPrompts?: DynamicPromptsSettings | undefined;
  sageAvailable?: boolean | null | undefined;
  engineFamily?: string | undefined;
  weightClass?: string | undefined;
  transformerQuantClass?: TransformerQuantClass | null | undefined;
  engineLabel?: string | undefined;
  loraRefreshKey?: string | undefined;
  v2vUnavailable?: boolean | undefined;
  a2vUnavailable?: boolean | undefined;
  endSourceUnavailable?: boolean | undefined;
  referenceUnavailable?: boolean | undefined;
  startImageUnavailable?: boolean | undefined;
  endSourceHidden?: boolean | undefined;
  referenceHidden?: boolean | undefined;
  startImageStrengthHidden?: boolean | undefined;
  batchI2vLongUnavailable?: boolean | undefined;
  loraAudioHidden?: boolean | undefined;
  constraints?: GenerationConstraints | undefined;
  transformerRole?: TransformerRole | null | undefined;
}

function ChainedScreenBody({
  config,
  usingFallback,
  prompt,
  strippedPrompt,
  promptTokenLimit,
  promptTokenModelKey = "",
  isActive = false,
  baseUrl,
  initialIntent,
  recipe,
  nativeBridge,
  highlightedJobId,
  onJobSubmitted,
  controlLoraNames,
  depthLoraNames,
  referenceDownscaleFactors,
  nag,
  acceleration,
  dynamicPrompts,
  sageAvailable,
  engineFamily,
  weightClass,
  transformerQuantClass,
  engineLabel,
  loraRefreshKey,
  v2vUnavailable = false,
  a2vUnavailable = false,
  endSourceUnavailable = false,
  referenceUnavailable = false,
  startImageUnavailable = false,
  endSourceHidden = false,
  referenceHidden = false,
  startImageStrengthHidden = false,
  batchI2vLongUnavailable = false,
  loraAudioHidden = false,
  constraints,
  transformerRole,
}: ChainedScreenBodyProps) {
  const strings = useStrings();
  const jobsCtx = useJobsContext();
  // §1-80 Repeat count: run state at the top of the body so `onSubmitted`/
  // `onFailed` can reach it; the completion driver is wired after
  // `handleGenerate` (see `useRepeatRunDriver` further down).
  const repeat = useRepeatRun("chained");
  const { noteSubmitted: noteRepeatSubmitted, stop: stopRepeat } = repeat;

  // I12 (§5-3 用途a): `bindToJob` needs the confirmed length/fps + display text,
  // but `form`/`prompt` are read below this callback, so `onSubmitted` reads the
  // latest values through a ref refreshed on every render (mirrors SingleScreen).
  const bindInfoRef = useRef({ numFrames: 0, genFps: 0, displayText: "", textPrefix: "" });

  // U-R1: refresh the ledger + highlight the new job on a successful submit;
  // the submit hook holds `submitting` until this resolves (MN-6).
  const onSubmitted = useCallback(
    async (jobId: string) => {
      // §1-80: record the job a repeat waits on BEFORE the refresh (no-op
      // unless runs remain, so a single Generate is unchanged).
      noteRepeatSubmitted(jobId);
      await jobsCtx.refresh();
      onJobSubmitted(jobId);
      // I12 §5-3 用途a: hand a waiting right-click reservation off to this real job.
      // `bindToJob` is a no-op unless a reservation is actually waiting (phase
      // "reserved"), so a plain Chain Generate never touches the
      // seat. Runs only after the backend accepts the job, so a busy/422 sync
      // rejection leaves the reservation at stage 1 (spec design intent) — same
      // as SingleScreen.onSubmitted.
      const bridge = nativeBridge ?? defaultBridge;
      // I6 Join: re-key the v2v source location (recorded under the reservation's
      // pending id at right-click) to this real job id, at the same hand-off
      // moment `bindToJob` re-stamps the placeholder. Read the pending id BEFORE
      // the bind (which keeps it in state but sets the jobId); `rekeySourceLocation`
      // is a no-op when nothing was recorded (a plain manual v2v / image chain), so
      // this is safe for every Chain Generate. (JOIN_FEATURE_RESEARCH.md §4.5.)
      const reservedPendingId = getReservationState().pendingId;
      try {
        await bindToJob(bridge, { jobId, ...bindInfoRef.current });
      } catch {
        // A bind failure must never fail the submit; the reservation just stays
        // where it is and the user can retry from the timeline.
      }
      if (reservedPendingId !== null) rekeySourceLocation(reservedPendingId, jobId);
    },
    [jobsCtx, onJobSubmitted, nativeBridge, noteRepeatSubmitted],
  );
  // X2(a): a synchronous submit failure (422/busy) never reaches `onSubmitted`,
  // so a right-click reservation would stay `reserved` forever and
  // block every later generation. Roll the still-unbound seat + its placeholder
  // back to idle. `rollbackReservedPlacement` is a no-op unless a reservation is
  // actually waiting; it never touches a bound (`generating`) real job. The
  // `sourceLocationMap` pending-key residue is harmless (never re-keyed to a
  // real job, ignored by everything) so it is deliberately left uncleaned.
  const onFailed = useCallback(async () => {
    // §1-80: a rejected submit (409/422/transport) ends a repeat run.
    stopRepeat();
    const bridge = nativeBridge ?? defaultBridge;
    await rollbackReservedPlacement(bridge);
  }, [nativeBridge, stopRepeat]);
  const { submitState, submitChain } = useGenerationSubmit({ onSubmitted, onFailed });
  // Derive the initial common resolution from the routed selection. Computed
  // once — the body remounts via `key` on a new intent — and handed to the
  // form's lazy init. (`resolvePrefillSeed` decides the grid itself: §1-15 W4's
  // `reference-video-chain` seeds on 128, every other Chain intent on 64.)
  // W7: the right-click prefill resolution/fps policy (Settings). Only affects
  // the initial-value decision below — ordinary edits/presets are unchanged.
  const { sizePolicy, fpsPolicy } = usePrefillPolicy();
  // 台帳§3-71/§3-72: the seed is derived OUTSIDE `initialCommon` now (it used to
  // be a local inside that useMemo) so the fps-snap toast effect below can read
  // `frameRateSnappedFrom` off it. `initialCommon` still consumes exactly the
  // same object, so the form's lazy init is unchanged.
  const seed = useMemo(() => {
    if (!initialIntent) return null;
    // W8: the shared純関数 `resolvePrefillSeed` decides the common width/height +
    // fps + clip-0 DURATION from the SAME right-click inputs `AppShell`'s
    // reservation length uses, so a placed provisional's ribbon matches the
    // remounted Chain form (owner requirement 2026-07-21 #1). Every Chain prefill
    // (#1 extend-video / 台帳§1-16's long-a2v item …) is the `comfortCeiling`
    // DURATION policy — no Chain intent is materialClampedToCeiling, including long-a2v,
    // whose track length re-lays the WHOLE clip list through the audio auto-fit
    // instead of clamping clip 0 — so the seed's `numFrames` is that
    // resolution's comfort ceiling — on MiniMax H3 (ledger §1-276) clip 0's
    // sequence-rows marker, which is why the engine inputs are handed in: the
    // same set `AppShell`'s reservation length passes, so the seat and the form
    // agree. `panel` ignores the material's real size/rate; `material`/`project`
    // seed from it (`project` is overwritten below off getEditInfo). A
    // `null`/undefined seed value leaves the common field at the config default.
    return resolvePrefillSeed({
      intent: initialIntent.intent,
      selection: initialIntent.selection,
      config,
      sizePolicy,
      fpsPolicy,
      engineFamily,
      acceleration,
      sageAvailable,
      weightClass,
      quantClass: transformerQuantClass,
      constraints,
    });
  }, [
    initialIntent,
    config,
    sizePolicy,
    fpsPolicy,
    engineFamily,
    acceleration,
    sageAvailable,
    weightClass,
    transformerQuantClass,
    constraints,
  ]);

  /** §1-120 (plan §10): #18 on MiniMax H3's assign mode. The long audio is
   * assigned to the clips from the default lengths, as with 📁, so clip 0 never
   * takes the seed's comfort-ceiling length (and the `project` size policy does
   * not re-derive it either, below). */
  const h3LongA2vAssign = initialIntent?.intent === "audio-to-long-a2v" && constraints?.chain?.sourceAudio != null;

  const initialCommon = useMemo((): ChainFormInitial => {
    if (recipe) return { recipe };
    if (!initialIntent || !seed) return {};
    return {
      width: seed.derived.width,
      height: seed.derived.height,
      ...(seed.frameRate != null ? { frameRate: seed.frameRate } : {}),
      // §1-120: on H3's assign mode clip 0 starts at the config default (the
      // LTX long-a2v re-lays every clip through its auto-fit; H3's does not).
      ...(seed.numFrames != null && !h3LongA2vAssign ? { numFrames: seed.numFrames } : {}),
      // X4: #1 extend-video attaches a source video (V2V, 1-clip floor), but the
      // source is still idle at mount, so open the clip list at a single clip
      // instead of the scratch 2-clip minimum — otherwise a stray 2nd clip card
      // lingers even after the source turns ready. Every other prefill keeps the
      // 2-clip default.
      //
      // 素材（末尾）: `end-with-this` joins it for the same structural reason —
      // the end slot ALSO relaxes the floor to 1, and is also still idle at
      // mount, so it would otherwise pad a stray 2nd card too. 逆順Chained
      // (2026-08-18, second stage) removed this route's OWN reason (窓内モード's
      // now-gone single-clip ceiling) — a right-click reservation still starts
      // at the seat's own single clip either way, and the user is free to
      // `addClip` afterward now that a multi-clip end-source chain validates.
      ...(initialIntent.intent === "extend-video" || initialIntent.intent === "end-with-this"
        ? { forceSingleClip: true }
        : {}),
    };
  }, [recipe, initialIntent, seed, h3LongA2vAssign]);

  // Batch Chained: MiniMax H3 (internal name Batch v2v-ref-long): a scanned
  // opening VIDEO lets the clip cards go down to one clip, on MiniMax H3 only
  // (the section's own condition, read from the live constraints since the
  // form is not built yet). Opening images do not count: an image row needs 2
  // clips. Subscribed as a boolean so scan progress and row edits do not
  // re-render the screen.
  const batchHasOpeningVideo = useSyncExternalStore(
    v2vRefLongStore.subscribe,
    () => v2vRefLongStore.getSnapshot().scan?.source.some((f) => f.kind === "video") ?? false,
  );
  const batchClipFloorRelaxed =
    constraints?.reference != null && constraints?.chain?.overlapFrames != null && batchHasOpeningVideo;

  const form = useChainForm(
    config,
    prompt,
    {
      nativeBridge,
      controlLoraNames,
      depthLoraNames,
      nag,
      acceleration,
      dynamicPrompts,
      sageAvailable,
      engineFamily,
      weightClass,
      engineLabel,
      constraints,
      unavailablePanels: {
        v2v: v2vUnavailable,
        a2v: a2vUnavailable,
        endSource: endSourceUnavailable,
        reference: referenceUnavailable,
      },
      hiddenPanels: {
        endSource: endSourceHidden,
        reference: referenceHidden,
        startImageStrength: startImageStrengthHidden,
      },
      batchClipFloorRelaxed,
    },
    initialCommon,
  );
  /** §1-106: see `UseChainFormResult.fixedOverlapFrames`. */
  const fixedOverlap = form.fixedOverlapFrames !== null;

  // §1-109: MiniMax H3's per-clip Reference cards. `isH3` is the LIVE
  // constraints (never the kept rules), so cards left over on a trip through
  // LTX are never sent there. Each clip's `ClipReferences` owns its cards and
  // hands its summary up through `register`; the registry below is all this
  // body reads.
  const liveReferenceRules = constraints?.reference ?? null;
  const isH3 = liveReferenceRules !== null;
  // 裁定 119: Batch Chained: MiniMax H3 is drawn exactly when the live
  // constraints carry the reference rules and the fixed overlap, and Batch
  // i2v-long only when it is not — by the served capabilities, never the model
  // name. The two are never drawn together; exactly one is drawn unless
  // `chain_start_image` closes Batch i2v-long (no engine publishes it now).
  const mergedBatchShown = liveReferenceRules !== null && fixedOverlap;
  const referenceRulesRef = useRef<ReferenceRules>(NO_REFERENCE_RULES);
  if (liveReferenceRules !== null) referenceRulesRef.current = liveReferenceRules;
  /** H3 has been seen: the clip cards stay mounted from then on. */
  const referenceCardsMounted = referenceRulesRef.current !== NO_REFERENCE_RULES;
  const [referencesOn, setReferencesOn] = useState(false);
  /** The clip whose cards every following clip uses (`null` = each its own). */
  const [followFromClipId, setFollowFromClipId] = useState<string | null>(null);
  const [clipReferences, setClipReferences] = useState<Record<string, ClipReferenceEntry>>({});
  const registerClipReferences = useCallback((clipId: string, entry: ClipReferenceEntry) => {
    setClipReferences((prev) => {
      const current = prev[clipId];
      if (current && current.summary === entry.summary && current.slots === entry.slots) return prev;
      return { ...prev, [clipId]: entry };
    });
    // "Audio to video" and the follow box do not mix: a declaration turns it off.
    if (declaredA2vSlotOf(entry) !== null) setFollowFromClipId(null);
  }, []);
  const unregisterClipReferences = useCallback((clipId: string) => {
    setClipReferences((prev) => {
      if (!(clipId in prev)) return prev;
      const next = { ...prev };
      delete next[clipId];
      return next;
    });
  }, []);
  // Each clip's `ClipKeyframes` owns its image cards and registers them here,
  // the same arrangement. The ref follows synchronously, so a reader can tell
  // whether the rendered registry is already the latest one.
  const [clipKeyframes, setClipKeyframes] = useState<Readonly<Record<string, ClipKeyframeEntry>>>({});
  const clipKeyframesRef = useRef(clipKeyframes);
  const registerClipKeyframes = useCallback((clipId: string, entry: ClipKeyframeEntry) => {
    clipKeyframesRef.current = { ...clipKeyframesRef.current, [clipId]: entry };
    setClipKeyframes(clipKeyframesRef.current);
  }, []);
  const unregisterClipKeyframes = useCallback((clipId: string) => {
    const { [clipId]: _removed, ...rest } = clipKeyframesRef.current;
    clipKeyframesRef.current = rest;
    setClipKeyframes(rest);
  }, []);
  const keyframeGrid = (constraints ?? LTX_GENERATION_CONSTRAINTS).keyframeGrid;
  /** The frames clips 2+ take over from the previous clip — no image fits there. */
  const carriedOverFrames = form.fixedOverlapFrames ?? pxFromVLatent(form.overlapFrames);
  const role = transformerRole ?? null;
  const { clips, hasSourceVideo } = form;
  /** What the clips' images amount to. A clip whose box is off, or that cannot
   * take images right now, sends nothing and blocks nothing; its cards still
   * count as work in progress (`anyCard`). */
  const clipImages = useMemo(() => {
    const bodies: Record<string, ConditioningImage[]> = {};
    const invalidClips: number[] = [];
    let uploading = false;
    let anyCard = false;
    clips.forEach((clip, index) => {
      const entry = clipKeyframes[clip.id];
      if (!entry) return;
      if (entry.items.length > 0) anyCard = true;
      if (!entry.active) return;
      if (entry.images.length > 0) {
        bodies[clip.id] = startImageStrengthHidden ? omitStrength(entry.images) : entry.images;
      }
      if (entry.uploading) uploading = true;
      if (entry.invalid) invalidClips.push(index + 1);
    });
    return { bodies, invalidClips, uploading, anyCard, anySent: Object.keys(bodies).length > 0 };
  }, [clips, clipKeyframes, startImageStrengthHidden]);
  // A follow clip that left the list hides nothing (clip ids are never reused).
  const followIndex = followFromClipId === null ? -1 : clips.findIndex((c) => c.id === followFromClipId);
  /** Clip id -> the cards the clip actually uses: its own, or (after the
   * follow clip) the follow clip's. */
  const usedReferences = useMemo(() => {
    const used: Record<string, ClipReferenceEntry | undefined> = {};
    const followId = followIndex >= 0 ? clips[followIndex]?.id : undefined;
    clips.forEach((clip, index) => {
      used[clip.id] = clipReferences[followId !== undefined && index > followIndex ? followId : clip.id];
    });
    return used;
  }, [clips, clipReferences, followIndex]);
  const anyClipDeclaresA2v = Object.values(clipReferences).some((e) => declaredA2vSlotOf(e) !== null);
  const referenceView = useMemo(() => {
    const bodies: Record<string, ReferenceInputBody[]> = {};
    let uploading = false;
    let usedCount = 0;
    for (const clip of clips) {
      const entry = usedReferences[clip.id];
      if (!entry) continue;
      const { summary, slots } = entry;
      bodies[clip.id] = buildReferenceBody(summary, slots, role, isH3);
      if (referenceSendUploading(summary, slots, role, isH3)) uploading = true;
      usedCount += countUsedReferences(summary);
    }
    // The no-change check counts every clip's cards, hidden ones included.
    const anyFilled = Object.values(clipReferences).some((entry) => entry.summary.filled.total > 0);
    return { bodies, uploading, usedCount, anyFilled };
  }, [clips, usedReferences, clipReferences, role, isH3]);

  // Ledger §1-276: each clip's comfort marker on MiniMax H3's sequence-rows
  // line. A clip's S is Single's formula at the clip's length
  // (`shell/h3SequenceRows.ts`): the shared size, the images the clip uses
  // (the overlap pins rows, it adds none), and the Reference cards the clip
  // uses only while References is on (exactly what `buildSubmission` sends).
  // Derived, not stored — no state, no effect. Empty (no marker) when the
  // engine serves no rows line (LTX).
  //
  // 裁定 113: the per-clip composition is built once (`clipSequenceInputs`) and
  // read by both the comfort marker and Spark-H3's "short video" note below,
  // so the two can never count a clip differently.
  const clipFrameMin = form.clipFrameLimits.min;
  const clipFrameMax = form.clipFrameLimits.max;
  const { width: commonWidth, height: commonHeight } = form.common;
  const clipSequenceInputs = useMemo(() => {
    return clips.map((clip): { clip: (typeof clips)[number]; input: H3SequenceInput } => {
      const entry = usedReferences[clip.id];
      const keyframes = clipKeyframes[clip.id];
      return {
        clip,
        input: {
          width: commonWidth,
          height: commonHeight,
          keyframeCount: keyframes?.active ? keyframes.imageCount : 0,
          references:
            isH3 && referencesOn && entry ? sequenceReferences(entry.summary, entry.slots, role, isH3) : [],
        },
      };
    });
  }, [clips, commonWidth, commonHeight, clipKeyframes, referencesOn, usedReferences, role, isH3]);
  const clipComfort = useMemo(() => {
    const comfort: Record<string, number | null> = {};
    clipSequenceInputs.forEach(({ clip, input }) => {
      const budget = resolveSequenceRowsBudget(config.limits, engineFamily, transformerQuantClass);
      if (budget === null) return;
      comfort[clip.id] = h3ComfortFrames(input, budget, clipFrameMin, clipFrameMax);
    });
    return comfort;
  }, [clipSequenceInputs, config.limits, engineFamily, transformerQuantClass, clipFrameMin, clipFrameMax]);
  // 裁定 113: Spark-H3's two notes under Generate. The steps note reads the
  // chain's one step count (pi-H3's when it fixes it); the short-video note
  // shows when ANY clip's sequence is short.
  const sparkH3StepsNote = sparkH3StepsTooFew(acceleration, form.sampling, form.fixedSampling);
  const sparkH3ShortNote = sparkH3VideoTooShort(
    acceleration,
    clipSequenceInputs.map(({ clip, input }) => h3SequenceRows(input, clip.numFrames)),
  );
  /** A card that will be sent is still uploading: Generate waits (Create's rule). */
  const referenceUploading = isH3 && referencesOn && referenceView.uploading;
  /** Ruling: the "no references" notice shows only when EVERY clip has no
   * card in use. */
  // §1-120: a clip declaring "Audio to video" uses its audio (other cards are
  // left out), so the notices read A2V as active only while no clip WITHOUT
  // A2V has a card — a chain without any A2V reads exactly as before.
  const referenceA2vActive = useMemo(() => {
    let anyA2v = false;
    let plainClipHasCards = false;
    for (const entry of Object.values(clipReferences)) {
      if (declaredA2vSlotOf(entry) !== null) anyA2v = true;
      else if (entry.summary.filled.total > 0) plainClipHasCards = true;
    }
    return anyA2v && !plainClipHasCards;
  }, [clipReferences]);
  const referenceNoticeCodes = isH3
    ? referenceNotices({
        role,
        enabled: referencesOn,
        a2vActive: referenceA2vActive,
        usedCount: referenceView.usedCount,
      })
    : [];

  // §1-111: per-clip token counts (shared + own prompt, composed by the
  // server) — only while this always-mounted tab is shown, else nothing is sent.
  const clipTokens = usePromptTokenCounts(
    isActive && strippedPrompt !== undefined
      ? { prompt: strippedPrompt, clips: form.clips.map((clip) => clip.prompt) }
      : null,
    promptTokenModelKey,
  );

  // §1-15, plan F5: the stage-1 comfort-budget warning banner's inputs — a
  // reference active AND the LONGEST clip (the one whose stage-1 segment has
  // the most video-latent frames) would exceed `isChainStage1OverBudget` at
  // the current resolution. `referenceScale` looks up the SELECTED control
  // LoRA's `reference_downscale_factor` off the map `AppShell` resolved from
  // `GET /loras`; falls back to `2` (the union-control adapters' own factor)
  // whenever nothing is selected yet or the map has no entry for it — never
  // blocks the banner on missing data, just estimates conservatively.
  const maxClipFrames = form.clips.reduce((max, clip) => Math.max(max, clip.numFrames), 0);
  const referenceScale = form.controlLora ? (referenceDownscaleFactors?.get(form.controlLora.name) ?? 2) : 2;
  const stage1ReferenceOverBudget =
    form.isReferenceActive &&
    isChainStage1OverBudget(form.common.width, form.common.height, maxClipFrames, referenceScale);

  const showNote = useShowNote();
  const toasts = useToasts();

  // 台帳§3-71/§3-72: the Chain twin of `SingleScreen`'s fps-snap toast — tell the
  // user ONCE when a right-click prefill had to round the project's (or the
  // material's) frame rate to a whole number. Same rules as Create's: the
  // `project` mount overwrite below and manual typing stay silent (the field
  // shows the rounded value the same instant), and the one-shot ref + empty deps
  // pair with `AppShell`'s `remountTokens` key so every right-click gets exactly
  // one toast even under StrictMode's double-invoked mount effect.
  const fpsSnapToastedRef = useRef(false);
  useEffect(() => {
    if (fpsSnapToastedRef.current) return;
    const from = seed?.frameRateSnappedFrom;
    if (from === undefined || seed?.frameRate === undefined) return;
    fpsSnapToastedRef.current = true;
    toasts.push({ kind: "warning", message: strings.prefill.fpsSnappedToast(formatFps(from), seed.frameRate) });
    // eslint-disable-next-line react-hooks/exhaustive-deps -- one-shot mount consume
  }, []);

  // §1-16 長尺A2V: turn `adjustClipsForAudio`'s published outcome into a toast.
  // `useChainForm` never touches the toast system itself (it stays usable from a
  // plain `renderHook`) — it just bumps `audioFitEvent.id` once per run, and this
  // effect reports it. Keyed on `id` through a ref so StrictMode's double-invoked
  // effect shows the message once, exactly as `SingleScreen` does for Create's own
  // audio auto-adjust. Every outcome is reported, including the two that changed
  // nothing: an ↔️ press that silently did nothing is indistinguishable from a
  // dead button.
  const lastToastedAudioFitId = useRef<number | null>(null);
  useEffect(() => {
    const event = form.audioFitEvent;
    if (!event || lastToastedAudioFitId.current === event.id) return;
    lastToastedAudioFitId.current = event.id;
    const fit = strings.chained.sourceAudio.fitToast;
    switch (event.outcome) {
      case "adjusted":
      // The clip list WAS re-laid out; it just could not reach the end of the
      // track within 24 clips. The leftover tail is the panel's own note
      // (`atMaxClipsNote`), so the toast stays the plain success line.
      case "cappedAtMaxClips":
        toasts.push({ kind: "success", message: fit.adjusted(event.durationSec) });
        break;
      case "alreadyFits":
        toasts.push({ kind: "success", message: fit.alreadyFits });
        break;
      case "cannotFit":
        toasts.push({ kind: "warning", message: fit.cannotFit });
        break;
      case "noFlexibleClips":
        toasts.push({ kind: "warning", message: fit.noFlexibleClips });
        break;
    }
  }, [form.audioFitEvent, strings, toasts]);

  // ── §1-120: MiniMax H3's long A2V — the long audio distributed to every
  // clip's own Audios card (plan §7). Everything here is closed on
  // `h3Distribution` (the server publishes `constraints.chain.source_audio`
  // and the clips have Reference cards), except the 🔁 clean-up effect below.
  const chainSourceAudio = constraints?.chain?.sourceAudio ?? null;
  // Premise: a server that publishes `chain.source_audio` (H3) also publishes
  // `reference`, so `isH3` holds and every clip has cards to distribute into.
  const h3Distribution = form.chainAudioDistribution && chainSourceAudio !== null && isH3;
  const a2vStrengthRule = chainSourceAudio?.strength ?? null;
  const a2vStrengthDefault = a2vStrengthRule?.default ?? 0.5;
  const recordedA2vStrength = (raw: number | null | undefined): number =>
    raw == null || !a2vStrengthRule ? a2vStrengthDefault : clamp(raw, a2vStrengthRule.min, a2vStrengthRule.max);
  /** The long-audio card's Strength, copied into every clip on distribution —
   * which is why a loaded recipe starts it from the recorded clips' own. */
  const [longAudioStrength, setLongAudioStrength] = useState(() =>
    recordedA2vStrength(recipe?.recipe.clips.find((clip) => clip.sourceAudioStrength !== null)?.sourceAudioStrength),
  );
  /** Each clip's own Strength (its Audios card's slider), by clip id. */
  const [clipA2vStrength, setClipA2vStrength] = useState<Record<string, number>>(() =>
    Object.fromEntries(
      recipe
        ? form.clips.map((clip, index) => [clip.id, recordedA2vStrength(recipe.recipe.clips[index]?.sourceAudioStrength)])
        : [],
    ),
  );
  const longAudio = form.sourceAudio.state;
  const longAudioId = longAudio.id;
  const longAudioReadyId = longAudio.status === "ready" ? longAudio.id : null;
  const overlapForDistribution = form.fixedOverlapFrames ?? 0;
  const clipFps = form.common.frameRate;
  /** `A` of the plan: the long audio's length in frames, `null` when unknown. */
  const longAudioFrames =
    longAudioReadyId !== null && !form.audioProbeFailed && form.audioDurationSec !== null
      ? audioFramesOf(form.audioDurationSec, clipFps)
      : null;
  const clipStarts = useMemo(
    () => clipStartFrames(clips.map((clip) => clip.numFrames), overlapForDistribution),
    [clips, overlapForDistribution],
  );

  const clipReferencesRef = useRef(clipReferences);
  clipReferencesRef.current = clipReferences;

  /** The injection waiting for every target clip's cards to register. */
  const [pendingDistribution, setPendingDistribution] = useState<{
    audioId: string;
    fileName: string;
    filePath: string;
    durationSec: number | null;
    strength: number;
    clipIds: string[];
  } | null>(null);
  /** The y/n waiting on a plan that shortens or removes a clip the user edited. */
  const [distributionConfirm, setDistributionConfirm] = useState<H3AudioDistributionPlan | null>(null);

  const applyClipLengths = form.applyClipLengths;
  const clipIdList = useMemo(() => clips.map((clip) => clip.id), [clips]);
  const audioDurationForDistribution =
    !form.audioProbeFailed && form.audioDurationSec !== null ? form.audioDurationSec : null;
  const longAudioFileName = longAudio.fileName ?? "";
  const longAudioFilePath = longAudio.filePath ?? "";
  const applyDistribution = useCallback(
    (plan: H3AudioDistributionPlan | null) => {
      if (longAudioReadyId === null) return;
      const clipIds = plan ? applyClipLengths(plan.frames) : clipIdList;
      setReferencesOn(true);
      setPendingDistribution({
        audioId: longAudioReadyId,
        fileName: longAudioFileName,
        filePath: longAudioFilePath,
        durationSec: audioDurationForDistribution,
        strength: longAudioStrength,
        clipIds,
      });
      const toast = strings.chained.sourceAudio.h3.toast;
      toasts.push({
        kind: "success",
        message:
          audioDurationForDistribution !== null
            ? toast.distributed(audioDurationForDistribution)
            : toast.distributedUnknownLength,
      });
    },
    [
      longAudioReadyId,
      applyClipLengths,
      clipIdList,
      longAudioFileName,
      longAudioFilePath,
      audioDurationForDistribution,
      longAudioStrength,
      strings,
      toasts,
    ],
  );

  const { step: clipGridStep, offset: clipGridOffset } = (constraints ?? LTX_GENERATION_CONSTRAINTS).frameGrid;
  const firstClipMin = form.firstClipMinFrames ?? clipFrameMin;
  const intactList = useMemo(() => clips.map((clip) => clip.intact !== false), [clips]);
  const distribute = useCallback(() => {
    if (!h3Distribution || longAudioReadyId === null || hasSourceVideo) return;
    if (audioDurationForDistribution === null) {
      // The length is unknown: inject only, the server's preflight decides.
      applyDistribution(null);
      return;
    }
    const plan = planH3AudioDistribution({
      clipFrames: clips.map((clip) => clip.numFrames),
      intact: intactList,
      audioSec: audioDurationForDistribution,
      fps: clipFps,
      grid: { step: clipGridStep, offset: clipGridOffset, min: firstClipMin, max: clipFrameMax },
      overlap: overlapForDistribution,
      laterMin: form.minFramesForOverlap,
      addedMaxSec: 10,
      maxClips: form.maxClips,
      minClips: form.minClips,
    });
    if (plan.outcome === "tooShortForChain") {
      toasts.push({ kind: "warning", message: strings.chained.sourceAudio.h3.toast.tooShortForChain });
      return;
    }
    if (plan.needsConfirm) {
      setDistributionConfirm(plan);
      return;
    }
    applyDistribution(plan);
  }, [
    h3Distribution,
    longAudioReadyId,
    hasSourceVideo,
    audioDurationForDistribution,
    applyDistribution,
    clips,
    intactList,
    clipFps,
    clipGridStep,
    clipGridOffset,
    firstClipMin,
    clipFrameMax,
    overlapForDistribution,
    form.minFramesForOverlap,
    form.maxClips,
    form.minClips,
    toasts,
    strings,
  ]);

  // The injection, once every target clip has registered its cards (a clip
  // just added registers in its own layout effect). No upload: the long
  // audio's id goes into each clip as a ready card. A clip with no free audio
  // card (and no declared A2V card to replace) is left as it is.
  useEffect(() => {
    if (pendingDistribution === null) return;
    const entries = pendingDistribution.clipIds.map((id) => clipReferences[id]);
    if (entries.some((entry) => entry === undefined)) return;
    const noSlot: number[] = [];
    const strengths: Record<string, number> = {};
    pendingDistribution.clipIds.forEach((clipId, index) => {
      const entry = entries[index];
      if (!entry) return;
      const slot = pickDistributionSlot(entry, pendingDistribution.audioId);
      if (slot === null) {
        noSlot.push(index + 1);
        return;
      }
      entry.ops.adopt("audio", slot, {
        id: pendingDistribution.audioId,
        fileName: pendingDistribution.fileName,
        filePath: pendingDistribution.filePath,
        durationSec: pendingDistribution.durationSec,
      });
      entry.ops.setA2vSlot(slot);
      strengths[clipId] = pendingDistribution.strength;
    });
    setClipA2vStrength((prev) => ({ ...prev, ...strengths }));
    setPendingDistribution(null);
    if (noSlot.length > 0) {
      toasts.push({ kind: "warning", message: strings.chained.sourceAudio.h3.toast.noFreeSlot(noSlot) });
    }
  }, [pendingDistribution, clipReferences, toasts, strings]);

  // Once per long audio, the moment its length is known (or known to be
  // unknowable) — every attach route (📁, drop, #18) goes through
  // `attachAudioByPath`, so this one effect covers them all. Outside the
  // distribute mode the ref follows the current id, so an audio attached on LTX
  // is not distributed by a later switch to H3.
  const autoDistributedForIdRef = useRef<string | null>(null);
  const audioLengthSettled = form.audioDurationSec !== null || form.audioProbeFailed;
  useEffect(() => {
    if (!h3Distribution) {
      autoDistributedForIdRef.current = longAudioReadyId;
      return;
    }
    if (longAudioReadyId === null || !audioLengthSettled) return;
    if (autoDistributedForIdRef.current === longAudioReadyId) return;
    autoDistributedForIdRef.current = longAudioReadyId;
    distribute();
  }, [h3Distribution, longAudioReadyId, audioLengthSettled, distribute]);

  // 🔁 (or 📁 with another file): the cards holding the previous long audio are
  // emptied and their "Audio to video" check is removed (`clear` keeps the
  // check, which would otherwise stop Generate as an empty declaration).
  // Deliberately NOT closed on H3: a long audio removed on the LTX screen must
  // not survive in the cards as a hand-put audio (offset 0) back on H3.
  const prevLongAudioIdRef = useRef<string | null>(longAudioId);
  useEffect(() => {
    const prev = prevLongAudioIdRef.current;
    prevLongAudioIdRef.current = longAudioId;
    if (prev === null || prev === longAudioId) return;
    for (const entry of Object.values(clipReferencesRef.current)) {
      const declared = declaredA2vSlotOf(entry);
      for (const slot of entry.slots.audio) {
        if (slot.id !== prev) continue;
        entry.ops.clear("audio", slot.slot);
        if (declared === slot.slot) entry.ops.setA2vSlot(null);
      }
    }
  }, [longAudioId]);

  /** The reasons this screen adds to Generate's note in the distribute mode. */
  const h3A2v = useMemo((): H3ChainA2vReasons => {
    if (!h3Distribution) return { codes: [], tooShortClips: [], missingClips: [] };
    const reasonClips: H3ChainA2vReasonClip[] = clips.map((clip, index) => {
      const entry = clipReferences[clip.id];
      const slot = declaredA2vCardOf(entry);
      return {
        numFrames: clip.numFrames,
        start: clipStarts[index] ?? 0,
        a2v: slot ? { status: slot.status, id: slot.id, durationSec: slot.durationSec } : null,
        holdsLongAudio: entry !== undefined && longAudioReadyId !== null && holdsLongAudio(entry, longAudioReadyId),
      };
    });
    return h3ChainA2vReasons({
      clips: reasonClips,
      referencesOn,
      longAudioReadyId,
      audioFrames: longAudioFrames,
      hasSourceVideo,
      fps: clipFps,
    });
  }, [
    h3Distribution,
    clips,
    clipReferences,
    clipStarts,
    longAudioReadyId,
    referencesOn,
    longAudioFrames,
    hasSourceVideo,
    clipFps,
  ]);
  const h3A2vBlocked = h3A2v.codes.length > 0;

  /** The Audios cards' A2V side for one clip (distribute mode only). */
  const singleTooShortWarning = strings.single.sourceAudio.tooShortWarning;
  const a2vFor = (clipId: string, index: number): ReferenceAccordionA2v | undefined => {
    if (!h3Distribution || a2vStrengthRule === null) return undefined;
    const clip = clips[index];
    const entry = clipReferences[clipId];
    const start = clipStarts[index] ?? 0;
    const numFrames = clip?.numFrames ?? 0;
    const tooShort = clipA2vTooShort({
      card: declaredA2vCardOf(entry),
      start,
      numFrames,
      longAudioId: longAudioReadyId,
      longAudioFrames,
      fps: clipFps,
    });
    const tooShortWarning =
      tooShort === "long"
        ? strings.chained.sourceAudio.h3.longTooShortWarning
        : tooShort === "hand"
          ? singleTooShortWarning(numFrames / clipFps)
          : null;
    return {
      available: true,
      strength: clipA2vStrength[clipId] ?? a2vStrengthDefault,
      onStrengthChange: (value: number) => setClipA2vStrength((prev) => ({ ...prev, [clipId]: value })),
      strengthMin: a2vStrengthRule.min,
      strengthMax: a2vStrengthRule.max,
      strengthStep: a2vStrengthRule.step,
      tooShortWarning,
      window:
        longAudioReadyId !== null
          ? {
              audioId: longAudioReadyId,
              label: strings.chained.clipReferenceA2vWindow.label(
                (start / clipFps).toFixed(2),
                ((start + numFrames) / clipFps).toFixed(2),
              ),
              tooltip: strings.chained.clipReferenceA2vWindow.tooltip(overlapForDistribution),
            }
          : null,
    };
  };

  /** The panel's unused-tail note: 17 frames (one grid step) or more left. */
  const chainOutputFrames = chainTotal(
    clips.map((clip) => clip.numFrames),
    overlapForDistribution,
  );
  const unusedTailFrames = longAudioFrames !== null ? longAudioFrames - chainOutputFrames : null;
  const h3AudioPanel = h3Distribution && a2vStrengthRule !== null
    ? {
        strength: longAudioStrength,
        strengthRange: { min: a2vStrengthRule.min, max: a2vStrengthRule.max, step: a2vStrengthRule.step },
        onStrengthChange: setLongAudioStrength,
        onDistribute: distribute,
        distributeDisabled: pendingDistribution !== null,
        unusedTailSec:
          unusedTailFrames !== null && unusedTailFrames >= clipGridStep ? unusedTailFrames / clipFps : null,
      }
    : undefined;

  /** What this screen last filled in by itself — the right-click seed the form
   * mounted with, the `project` overwrite below, and the first image's
   * (`useClipImageCommands`). */
  const autoValuesRef = useRef<ChainAutoValues>({
    size: seed ? { width: form.common.width, height: form.common.height } : null,
    frameRate: seed ? form.common.frameRate : null,
    clipFrames: new Map(seed && form.clips[0] ? [[form.clips[0].id, form.clips[0].numFrames]] : []),
  });

  // W7 `project` policy: read the AviUtl2 project's own resolution/fps via
  // `getEditInfo` ONCE on this prefilling remount and overwrite the common
  // width/height/frameRate. A consumed ref limits it to a single run; a
  // getEditInfo failure leaves the material-derived seed in place (③ fallback).
  // Only runs for an actual prefill under the `project` policy.
  const projectOverwriteConsumedRef = useRef(false);
  useEffect(() => {
    if (projectOverwriteConsumedRef.current) return;
    // W1: independent axes — the overwrite runs whenever EITHER policy is
    // `project`, and each axis is applied only when its own policy is `project`.
    if (!initialIntent || (sizePolicy !== "project" && fpsPolicy !== "project")) return;
    projectOverwriteConsumedRef.current = true;
    void (async () => {
      const bridge = nativeBridge ?? defaultBridge;
      try {
        const editInfo = await bridge.request("getEditInfo", {});
        if (sizePolicy === "project") {
          form.setWidth(editInfo.width);
          form.setHeight(editInfo.height);
          const { minWidth, maxWidth, minHeight, maxHeight } = form.limits;
          autoValuesRef.current.size = {
            width: roundToMultiple(editInfo.width, form.sizeMultiple, minWidth, maxWidth),
            height: roundToMultiple(editInfo.height, form.sizeMultiple, minHeight, maxHeight),
          };
        }
        if (fpsPolicy === "project" && editInfo.scale > 0 && editInfo.rate > 0) {
          form.setFrameRate(editInfo.rate / editInfo.scale);
          autoValuesRef.current.frameRate = snapFrameRate(editInfo.rate / editInfo.scale) ?? null;
        }
        // W1/W8 (② project policy): every Chain intent is `comfortCeiling`, whose
        // DURATION depends on width/height ONLY (fps never enters the ceiling
        // calc), so clip 0's DURATION is recomputed only when the SIZE axis is
        // `project` — an fps-only project overwrite leaves the width/height seed
        // (and therefore the ceiling) untouched. Ledger §1-276: an engine with a
        // sequence-rows line (H3) re-derives clip 0's marker at the project size
        // on the served grid, exactly as `resolvePrefillSeed` seeded it; every
        // other engine keeps the legacy table. Leaves the seed in place when the
        // ceiling can't be resolved (null).
        // §1-120 (plan §10): not on H3's assign mode — clip 0 keeps the default
        // length the audio is assigned from (and stays intact for the y/n rule).
        if (sizePolicy === "project" && !h3LongA2vAssign) {
          const rowsBudget = resolveSequenceRowsBudget(config.limits, engineFamily, transformerQuantClass);
          let target: number | null;
          if (rowsBudget !== null) {
            const rules = constraints?.chain != null ? constraints : LTX_GENERATION_CONSTRAINTS;
            const frameLimits = frameLimitsFor(rules, config.limits.max_num_frames);
            const comfortCeilingFrames = h3ComfortFrames(
              {
                width: editInfo.width,
                height: editInfo.height,
                ...H3_NO_CONDITIONING,
              },
              rowsBudget,
              frameLimits.minNumFrames,
              frameLimits.maxNumFrames,
            );
            target = computeTargetNumFrames({
              policy: "comfortCeiling",
              width: editInfo.width,
              height: editInfo.height,
              spillFreeFrames: null,
              minNumFrames: frameLimits.minNumFrames,
              maxNumFrames: frameLimits.maxNumFrames,
              frameGrid: rules.frameGrid,
              ...(comfortCeilingFrames !== null ? { comfortCeilingFrames } : {}),
            });
          } else {
            target = computeTargetNumFrames({
              policy: "comfortCeiling",
              width: editInfo.width,
              height: editInfo.height,
              spillFreeFrames: config.limits.spill_free_frames,
              minNumFrames: MIN_NUM_FRAMES,
              maxNumFrames: config.limits.max_num_frames,
            });
          }
          const clip0 = form.clips[0];
          if (target !== null && clip0) {
            form.setClipNumFrames(clip0.id, target);
            autoValuesRef.current.clipFrames.set(
              clip0.id,
              snapClipNumFrames(
                target,
                clipFrameMax,
                { step: clipGridStep, offset: clipGridOffset },
                clipFrameMin,
              ),
            );
          }
        }
      } catch {
        // Fall back to the material-derived seed already in the form (③ behavior).
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps -- one-shot mount consume
  }, []);

  // I12: keep the bind-time snapshot current for `onSubmitted` above. The chain's
  // output length + common fps size the placeholder; the prompt head is the
  // stage-2 display text, prefixed with "Generating: " (spec §5-5 段階2 — passed
  // explicitly so native's default ⏳生成中 prefix is never used).
  bindInfoRef.current = {
    numFrames: form.outputFrames,
    genFps: form.common.frameRate,
    displayText: prompt.trim().slice(0, 20) || "(gen)",
    textPrefix: strings.provisional.generatingPrefix,
  };

  // I8 §3-4 (※): publish the live dirty state so `AppShell.handleRoute` can
  // decide whether a remounting right-click needs the "破棄して読み込みますか？" confirm.
  // Chain is always mounted (all tabs at once), so this keeps the shared flag
  // current no matter which tab is visible.
  // §1-109: a clip's filled Reference card and any image card (box off
  // included) count too, so the remount confirm is asked before a right-click
  // would silently drop them.
  const chainDirty = form.isDirty || referenceView.anyFilled || clipImages.anyCard;
  useEffect(() => {
    publishChainDirty(chainDirty);
  }, [chainDirty]);

  // I8 §3-4 / §6: auto-load the routed material ONCE on this remount. #1
  // `extend-video` loads the selected video into the source_video slot (V2V
  // continuation); §1-15 W4 `reference-video-chain` loads it into the
  // reference slot. A lazy useState initializer can't drive the async upload,
  // so this runs in a mount effect guarded by a consumed ref (StrictMode-safe;
  // the whole body remounts via `key` on a new intent, so a fresh ref = a fresh
  // one-shot per prefill). `autoLoadPendingRef` lets the status-watch effect
  // below report only THIS load's outcome (the §6-2 missing-material note),
  // never a later user-initiated source error.
  const autoLoadConsumedRef = useRef(false);
  const autoLoadPendingRef = useRef(false);
  // Tells the async auto-loads below that a remount replaced this form: their
  // notes would then overwrite the newer form's.
  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);
  /** 素材（末尾）v2 系統E: where the right-clicked END material sits on the
   * timeline, captured at auto-load time so `handleGenerate` can RE-PLACE the
   * provisional at the confirmed 末尾合わせ position (`timeline/tailAlign.ts`).
   *
   * A LOCAL ref rather than the shared `sourceLocationMap`, deliberately: the
   * re-place issues a NEW `pending-…` id (the seat's 用途b "move" path always
   * does), which orphans anything keyed by the old one — verified — and the
   * shared map is also Join's, so riding on it risks a cross-feature accident.
   * The anchor never has to survive a remount: a remount means a new right-click,
   * which brings its own anchor.
   *
   * `null` for every other route, INCLUDING a manual tab-opened Chain — which is
   * exactly what makes `handleGenerate` skip the re-place there instead of
   * inserting a placeholder nobody asked for. */
  const endSourceAnchorRef = useRef<{
    layer: number;
    frameStart: number;
    frameEnd: number;
    rate: number;
    scale: number;
  } | null>(null);
  useEffect(() => {
    if (autoLoadConsumedRef.current) return;
    const intent = initialIntent?.intent;
    if (
      intent !== "extend-video" &&
      intent !== "audio-to-long-a2v" &&
      intent !== "reference-video-chain" &&
      // 素材（末尾）: 🎬🖼️「これで終わる動画を作る」. Forgetting this line is a
      // SILENT no-op (the branch below simply never runs), so it is listed here
      // together with its branch and its `autoLoadStatus` arm — the three always
      // change as a set.
      intent !== "end-with-this"
    ) {
      return;
    }
    autoLoadConsumedRef.current = true;

    // 台帳§1-16 長尺A2V (#18, 台帳 §1-113 で動画オブジェクトも受ける): the selected
    // audio OR video object's own sound over its ribbon range is rendered to a
    // temp wav in SOLO mode (`timeline/extractObjectAudio.ts`, only the object's
    // layer kept audible) and handed to Chain's audio slot, which then auto-fits
    // the clip list to the measured length (exactly once — `useChainForm` keys
    // that on the upload id（H3 の割り当てモードは種の長さを使わず画面の割り当てが走る。`h3LongA2vAssign`・DEVLOG §166.11）). Going through extraction is what makes a TRIMMED
    // object contribute exactly the seconds its ribbon shows. Kept as its own
    // async routine because of the "extracting…" note and the native-specific
    // failure branches.
    if (intent === "audio-to-long-a2v") {
      const item = initialIntent?.selection?.selected[0];
      if (!item) {
        showNote("warning", strings.notes.sourceFileMissing);
        return;
      }
      void (async () => {
        showNote("info", strings.notes.extractingObjectAudio);
        try {
          const { filePath, fileName, durationSec } = await extractObjectAudio(
            nativeBridge ?? defaultBridge,
            item,
          );
          if (!mountedRef.current) return;
          showNote("info", strings.notes.loadedObjectAudio);
          autoLoadPendingRef.current = true;
          // `durationSec` is native's EXACT length for the wav it just wrote, so
          // it is handed over as `knownDurationSec` — tier 1 of the hook's
          // three-tier length resolution, which then skips every `fs.probe*`.
          void form.attachAudioByPath(filePath, fileName, { knownDurationSec: durationSec });
        } catch (err) {
          if (!mountedRef.current) return;
          showNote("warning", extractAudioFailureNote(err, strings.notes));
        }
      })();
      return;
    }

    const selection = initialIntent?.selection;
    const item = selection?.selected[0];
    const filePath = item?.filePath ?? null;
    if (!filePath) {
      // §6-2: the path couldn't even be resolved (object without a backing file).
      showNote("warning", strings.notes.sourceFileMissing);
      return;
    }
    const fileName = fileNameFromPath(filePath);
    // §6 receipt note, shown at load START — the visible source-slot fill is the
    // primary feedback; this reinforces it.
    showNote("info", strings.notes.loadedFromRightClick(fileName));
    autoLoadPendingRef.current = true;
    if (intent === "extend-video") {
      // #1: video path → source_video (routes by extension via attachSourceByPath).
      // §1-6: this is the ONE attach route with a timeline selection to measure,
      // so it is the only one that passes an `AttachedSourceInfo` — the trim
      // decision (which adds the upload's trim query when it fires) plus the
      // probed full-file duration gate B falls back to when it does not. Every
      // other route omits it and behaves exactly as before §1-6.
      const decision: SourceTrimDecision = selection
        ? decideSourceTrim(item, selection)
        : { trim: false, reason: "noItem" };
      void form.attachSourceByPath(filePath, fileName, {
        trim: decision,
        knownDurationSec: item && item.mediaDurationSec > 0 ? item.mediaDurationSec : null,
      });
    } else if (intent === "reference-video-chain") {
      // §1-15 W4 (2026-08-11): video path → the CHAIN's reference slot, the
      // long-form twin of Create's #2. The ribbon range is decided exactly the
      // way #1 above (and Create's #2) decides it — one `decideSourceTrim` call
      // on the same (item, selection) pair — and handed to the hook, which
      // merges it with the slot's standing `max_frames` cap and clamps the
      // window before sending. No `knownDurationSec`: the reference slot has no
      // `context_frames` length gate to feed, so there is nothing to measure.
      const decision: SourceTrimDecision = selection
        ? decideSourceTrim(item, selection)
        : { trim: false, reason: "noItem" };
      void form.attachReferenceByPath(filePath, fileName, decision);
    } else if (intent === "end-with-this") {
      // 素材（末尾）: image OR video path → the END slot, which routes by
      // extension itself (`attachEndSourceByPath` -> `routeSourceByExtension`).
      //
      // The ribbon range is honoured the same way #1 and `reference-video-chain`
      // honour it — one `decideSourceTrim` on the same (item, selection) pair —
      // and `knownDurationSec` is handed over as the FALLBACK the 9-frame length
      // gate reads when the server reports no measurement of its own (see
      // `useChainForm`'s `resolveEndSourceContext`). Both are meaningless for an
      // IMAGE and are simply ignored by the image branch.
      const decision: SourceTrimDecision = selection
        ? decideSourceTrim(item, selection)
        : { trim: false, reason: "noItem" };
      // v2 系統E: remember WHERE the material is, before the async attach — the
      // Generate-time re-place needs the object's own frame range and the
      // project's frame rate, and `initialIntent` is a one-shot this effect is
      // the last reader of.
      if (item && selection) {
        endSourceAnchorRef.current = {
          layer: item.layer,
          frameStart: item.frameStart,
          frameEnd: item.frameEnd,
          rate: selection.rate,
          scale: selection.scale,
        };
      }
      void form.attachEndSourceByPath(filePath, fileName, {
        trim: decision,
        knownDurationSec: item && item.mediaDurationSec > 0 ? item.mediaDurationSec : null,
      });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- one-shot mount consume
  }, []);

  // §6-2: replace the receipt with the missing-material note if the auto-load
  // upload failed. Gated on `autoLoadPendingRef` so it fires only for the
  // auto-load's own terminal state, then stops watching (a later manual re-pick
  // that errors won't re-trigger it). Each intent watches the slot it feeds.
  // 台帳§1-16: the long-a2v intent feeds the AUDIO slot, so it
  // watches that one — the extraction itself already reported its own failures
  // above, and this covers the upload of the extracted wav failing afterwards.
  // §1-15 W4: `reference-video-chain` feeds the REFERENCE slot, so it watches
  // that one — same one-shot receipt/failure contract as every branch above.
  const autoLoadIntent = initialIntent?.intent;
  const autoLoadStatus =
    autoLoadIntent === "extend-video"
      ? form.sourceVideo.state.status
      : autoLoadIntent === "audio-to-long-a2v"
        ? form.sourceAudio.state.status
        : autoLoadIntent === "reference-video-chain"
          ? form.referenceVideo.state.status
          : // 素材（末尾）: the END slot's own unified status covers both halves
            // (image or video), so one arm serves both material kinds.
            autoLoadIntent === "end-with-this"
            ? form.endSourceStatus
            : undefined;
  useEffect(() => {
    if (!autoLoadPendingRef.current) return;
    if (autoLoadStatus === "error") {
      showNote("warning", strings.notes.sourceFileMissing);
      autoLoadPendingRef.current = false;
    } else if (autoLoadStatus === "ready") {
      autoLoadPendingRef.current = false;
    }
  }, [autoLoadStatus, showNote, strings]);

  // MJ-1: the form is only frozen mid-submit; an occupied server (a running
  // job, or a model load) blocks the Generate button alone (`serverBusy`),
  // leaving fields editable. (This applies only while no Repeat count run is
  // active — while a run has remaining sends, the button is an always-enabled
  // Stop, and the automatic resend does not wait for serverBusy: a 409 ends the
  // run instead.)
  const submitting = submitState.phase === "submitting";
  const serverBusy = jobsCtx.serverBusy;
  const disabled = submitting;

  useClipImageCommands({
    config,
    nativeBridge: nativeBridge ?? defaultBridge,
    form,
    entries: clipKeyframes,
    liveEntries: clipKeyframesRef,
    autoValues: autoValuesRef,
    sequenceInputs: clipSequenceInputs,
    carriedOverFrames,
    keyframeGrid,
    clipGrid: { step: clipGridStep, offset: clipGridOffset },
    seedInputs: {
      sizePolicy,
      fpsPolicy,
      engineFamily,
      acceleration,
      sageAvailable,
      weightClass,
      quantClass: transformerQuantClass,
      constraints,
    },
    fromRecipe: recipe !== undefined,
    paused: disabled || distributionConfirm !== null,
  });

  /**
   * 素材（末尾）系統E: Generate 押下時の順序（EditScreen の Retake と同じ作法）:
   *  1. 右クリック由来のアンカーがあり、席が予約済みで、素材（末尾）が実際に
   *     使える状態なら、**確定した出力長で予約を打ち直す** —— 右クリック時の
   *     予約はシード値（快適上限を169fに丸めた長さ）で置いてあるので、ユーザーが
   *     クリップ尺をいじっていた場合にここで実物へ揃える
   *  2. 送信
   *
   * 打ち直しに失敗しても送信は続ける（リボンの位置が少しずれるだけで、生成その
   * ものは正しい）。手動でタブを開いた Generate はアンカーが無いので丸ごと
   * スキップされる —— そこで打ち直すと、誰も頼んでいない仮オブジェクトを
   * タイムラインに挿してしまう。
   *
   * `inFlightRef` は async 化に伴う連打ガード。`submitChain` 自身は同期的に
   * `submitting` を立てるが、それはこの関数の await のあとなので、その隙間に
   * 2 回目のクリックが入ると予約を二重に打ち直すことになる。
   *
   * 逆順Chained（2026-08-18・第2段階）: `clips.length` を一切見ていないのは
   * 意図どおり — `form.outputFrames`/`form.outputTailFrames` は複数クリップ
   * でも同じ意味（帯は常に最終クリップの内側）のままなので、この打ち直しは
   * クリップ数によらず成立する。
   */
  // 台帳 §1-104 / §1-106: the request this screen sends — the form's, minus
  // every LoRA's `audio_strength` on a base model whose LoRAs have one strength
  // only (Create's `buildSubmission` applies the same rule).
  // Each clip that uses images gets its own `conditioning_images`.
  // §1-109: with References on, each clip whose cards make a non-empty body
  // gets its own `references` (`buildReferenceBody` is empty off H3 and on
  // FL2VA, so neither ever receives the key). `buildRequest` maps `clips` one
  // to one, so the index pairs a request clip with its form clip.
  const buildRequest = form.buildRequest;
  const formClips = form.clips;
  const referenceBodies = referenceView.bodies;
  const clipImageBodies = clipImages.bodies;
  // §1-120: in the distribute mode (no source video) each clip whose declared
  // "Audio to video" card is ready also gets its own `source_audio`, after
  // `references` — the long audio with `offset_frames = S_i`, a hand-put audio
  // with 0 (`clipSourceAudioBody`). FL2VA included (A2V works there).
  const sendClipAudio = h3Distribution && !hasSourceVideo;
  const buildSubmission = useCallback((): GenerateChainRequest => {
    const built = buildRequest();
    const withLoras =
      loraAudioHidden && built.loras ? { ...built, loras: omitLoraAudioStrength(built.loras) } : built;
    return {
      ...withLoras,
      clips: withLoras.clips.map((clip, i) => {
        const clipId = formClips[i]?.id;
        if (clipId === undefined) return clip;
        const images = clipImageBodies[clipId];
        const withImages = images ? { ...clip, conditioning_images: images } : clip;
        if (!referencesOn) return withImages;
        const references = referenceBodies[clipId];
        const withReferences = references && references.length > 0 ? { ...withImages, references } : withImages;
        const entry = sendClipAudio ? clipReferences[clipId] : undefined;
        if (!entry) return withReferences;
        const sourceAudio = clipSourceAudioBody(entry, {
          longAudioId,
          start: clipStarts[i] ?? 0,
          strength: clipA2vStrength[clipId] ?? a2vStrengthDefault,
        });
        return sourceAudio ? { ...withReferences, source_audio: sourceAudio } : withReferences;
      }),
    };
  }, [
    buildRequest,
    loraAudioHidden,
    referencesOn,
    formClips,
    clipImageBodies,
    referenceBodies,
    sendClipAudio,
    clipReferences,
    longAudioId,
    clipStarts,
    clipA2vStrength,
    a2vStrengthDefault,
  ]);

  const inFlightRef = useRef(false);
  const handleGenerate = useCallback(async () => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    try {
      const anchor = endSourceAnchorRef.current;
      const frozenTail = form.outputTailFrames;
      if (anchor && form.hasEndSource && frozenTail > 0 && getReservationState().phase === "reserved") {
        try {
          const moved = await reservePlacement(nativeBridge ?? defaultBridge, {
            placement: "E",
            material: {
              layer: anchor.layer,
              // 系統E の本体: 厳密整列（素材1フレーム目=出力の第(L−錨)フレーム、
              // 2026-08-17実測確認）。素材に重なる末尾（凍結分）に加え、因果VAEの
              // プライマ1フレーム分（素材の2〜9フレーム目が錨に重なるため）も
              // 除いた長さだけ、素材の手前へずらす。`placementParams` が
              // "E" → "B" に写像するので、native にはこのシフト済みの値が
              // `materialFrameStart` として渡る。
              frameStart: tailAlignedStartFrame({
                materialFrameStart: anchor.frameStart,
                leadPixelFrames: form.outputFrames - (frozenTail + 1),
                genFps: form.common.frameRate,
                projectRate: anchor.rate,
                projectScale: anchor.scale,
              }),
              frameEnd: anchor.frameEnd,
            },
            numFrames: form.outputFrames,
            genFps: form.common.frameRate,
            textPrefix: strings.provisional.reservedPrefix,
            displayText: strings.provisional.reservedBody,
          });
          publishChainReservation(moved.pendingId);
        } catch {
          // 打ち直せなくても送信は続ける（上の doc 参照）。
        }
      }
      submitChain(buildSubmission());
    } finally {
      inFlightRef.current = false;
    }
  }, [form, submitChain, nativeBridge, strings, buildSubmission]);

  // §1-80 Repeat count driver: once the awaited job completes, send the next
  // run with the panel's values at that moment (same `handleGenerate`). The
  // settings fingerprint is the very request `handleGenerate` sends.
  const getRequestFingerprint = useCallback(() => submissionFingerprint(buildSubmission()), [buildSubmission]);
  const sendRepeat = useCallback(() => void handleGenerate(), [handleGenerate]);
  const pushToast = toasts.push;
  const onRepeatSettingsChanged = useCallback(
    () => pushToast({ kind: "warning", message: strings.repeatRun.settingsChangedToast }),
    [pushToast, strings],
  );
  // The images' own gates stay on this screen, out of `form.validityReasons`:
  // Batch i2v-long reads those and does not send the clips' images.
  const clipImagesInvalid = clipImages.invalidClips.length > 0;
  const canGenerate =
    form.isValid && !referenceUploading && !h3A2vBlocked && !clipImages.uploading && !clipImagesInvalid;
  useRepeatRunDriver(repeat, {
    jobs: jobsCtx.jobs,
    submitPhase: submitState.phase,
    canSubmit: canGenerate,
    getFingerprint: getRequestFingerprint,
    send: sendRepeat,
    onSettingsChanged: onRepeatSettingsChanged,
  });
  const repeating = repeat.remaining > 0;

  const generateLabel = submitting
    ? strings.chained.generatingButton
    : serverBusy
      ? strings.chained.busyButton
      : strings.chained.generateButton;

  // W7: the imperative "why is Generate disabled?" note under the button. Chain
  // has no screen-level gates beyond the hook's, so this is just the hook's
  // `validityReasons` mapped to copy. The map itself now lives in
  // `generateReasonMessages.ts` (§1-7) so Batch i2v-long can expand the very
  // same `validityReasons` with the very same wording; the content is
  // unchanged. `submitting`/`serverBusy` are not reasons (the label already
  // changes).
  const generateReasonMessages = buildChainReasonMessages(strings, {
    minFramesForOverlap: form.minFramesForOverlap,
    minClips: form.minClips,
    stage2MaxContextFrames: form.stage2MaxContextFrames,
    firstClipMinFrames: form.firstClipMinFrames,
    clipA2vAudioTooShortClips: h3A2v.tooShortClips,
    clipA2vAudioMissingClips: h3A2v.missingClips,
    clipKeyframesInvalidClips: clipImages.invalidClips,
  });

  // W3 レイアウト再構成 (2026-08-11): the reference-video (§1-15) and A2V
  // (§1-16) cards now live inside collapsed `<details className="form-
  // accordion">` wrappers below (reference first, audio second — owner
  // order), mirroring Single's own IC-LoRA/A2V accordions
  // (`modes/single/GenerationForm.tsx`). A right-click prefill that lands
  // material inside one of them should open it on mount instead of hiding
  // where the material went — same `useLayoutEffect` rationale as Single's:
  // this write must land in the SAME synchronous commit as the rest of the
  // mount, ahead of the auto-load `useEffect` above (a passive effect), or a
  // transient note from that effect can get coalesced away under React's
  // batching (see `GenerationForm.tsx`'s identical comment for the
  // regression this fixes — do NOT downgrade this to a plain `useEffect`).
  //
  // Both flags now have a real firing path, and both are handled by the
  // auto-load effect above: `autoOpenAudio` by 台帳§1-16's long-a2v
  // right-click intent, `autoOpenReference` by §1-15 W4's
  // `reference-video-chain` (2026-08-11).
  const audioAccordionRef = useRef<HTMLDetailsElement>(null);
  const referenceAccordionRef = useRef<HTMLDetailsElement>(null);
  const endSourceAccordionRef = useRef<HTMLDetailsElement>(null);
  const autoOpenAudio = initialIntent?.intent === "audio-to-long-a2v";
  const autoOpenReference = initialIntent?.intent === "reference-video-chain";
  // 素材（末尾）: 🎬🖼️「これで終わる動画を作る」 lands material in the end
  // accordion, so it opens on mount rather than hiding where the material went.
  const autoOpenEndSource = initialIntent?.intent === "end-with-this";
  useLayoutEffect(() => {
    if (autoOpenEndSource && endSourceAccordionRef.current) {
      endSourceAccordionRef.current.open = true;
    }
    if (autoOpenReference && referenceAccordionRef.current) {
      referenceAccordionRef.current.open = true;
    }
    if (autoOpenAudio && audioAccordionRef.current) {
      audioAccordionRef.current.open = true;
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- mount-only: this body remounts fresh per intent (key change on ChainedScreen), never re-renders with a new autoOpen* value on the same instance
  }, []);

  return (
    <>
    <div className="single-layout">
      <div className="generation-form chained-form">
        {usingFallback && <p className="warning-banner">{strings.chained.configFallbackWarning}</p>}

        <div className="mode-badge-row">
          <span className={`mode-badge${form.mode === "v2v" ? " mode-badge-i2v" : ""}`}>
            {form.mode === "v2v" ? strings.chained.modeBadge.v2v : strings.chained.modeBadge.scratch}
          </span>
        </div>

        {/* W3 レイアウト再構成 (2026-08-11, moved up from just above "Stage-2窓
            セレクト" below): both are advisories surfaced as early as possible,
            ahead of every field they're about, rather than buried after the
            clip list. §1-14: never a Generate gate — the budget marks "this
            will get heavy", not "this is invalid". */}
        {/* §1-106: the stage-2 window's comfort line has no meaning without a
            stage 2 (fixed-overlap mode). */}
        {!fixedOverlap && form.chainWindowOverBudget && (
          <p className="warning-banner">{strings.chained.stage2Window.overBudgetWarning}</p>
        )}

        {/* §1-15, plan F5: the reference video's OWN comfort-budget advisory —
            amber/non-blocking like the stage-2 one right above, and likewise
            never added to `validityReasons` (Generate stays enabled). */}
        {stage1ReferenceOverBudget && (
          <p className="warning-banner warning-banner-mild">{strings.chained.referenceVideo.stage1OverBudgetWarning}</p>
        )}

        <PresetDropdown
          config={config}
          onSelect={form.applyPreset}
          disabled={disabled}
          label={strings.chained.presets.label}
          placeholder={strings.single.presets.placeholder}
          orientationLabels={strings.single.presets.orientation}
        />

        <SizeFields
          width={form.common.width}
          height={form.common.height}
          minWidth={form.limits.minWidth}
          maxWidth={form.limits.maxWidth}
          minHeight={form.limits.minHeight}
          maxHeight={form.limits.maxHeight}
          disabled={disabled}
          onWidthChange={form.setWidth}
          onHeightChange={form.setHeight}
          gettingSize={form.gettingSize}
          getSizeError={form.getSizeError}
          onGetSize={() => void form.getSizeFromAviUtl2()}
          // §1-106: the loaded base model's multiple (32 on MiniMax H3). While
          // a reference video is active (an LTX-only mechanism) the default
          // step is kept, exactly as before.
          {...(form.isReferenceActive ? {} : { step: form.sizeMultiple })}
          // §1-106: no stage-2 window, no stage-2 comfort guide.
          {...(fixedOverlap ? {} : { budgetMarkers: form.chainWindowMarkers })}
        />

        <CropOutputField
          value={form.cropOutput}
          onChange={form.setCropOutput}
          maxWidth={form.common.width}
          maxHeight={form.common.height}
          disabled={disabled}
        />

        <FrameRateSeedFields
          frameRate={form.common.frameRate}
          seed={form.common.seed}
          disabled={disabled}
          onFrameRateChange={form.setFrameRate}
          onSeedChange={form.setSeed}
          fixedFrameRate={form.fixedFrameRate}
        />

        {/* §1-106: the sampling sliders in place of the reserved CFG row while
            the loaded base model publishes `constraints.sampling` — Create's
            exact arrangement (`GenerationForm.tsx`). */}
        {form.samplingConstraints && form.sampling ? (
          <SamplingFields
            constraints={form.samplingConstraints}
            values={form.sampling}
            fixedValues={form.fixedSampling}
            disabled={disabled}
            onChange={form.setSamplingValue}
          />
        ) : (
          <ReservedFields />
        )}

        {/* 台帳 §1-308: the Latent anchor accordion, directly below the SHIFT
            (audio) slider and ahead of the warning lines and the Start source
            card — only while the server publishes its rules (MiniMax H3). */}
        {form.latentAnchor && (
          <LatentAnchorAccordion view={form.latentAnchor} controls={form.latentAnchorControls} disabled={disabled} />
        )}

        {/* §3-102: one line saying why, the same shape `BatchSection` already
            uses for its own refusal, placed ABOVE the card it explains so a
            greyed control is never read before its reason. No shipped engine
            closes it: the banner is the mechanism for a server that publishes
            the name. */}
        {v2vUnavailable && (
          <p className="warning-banner">{strings.chained.unavailableOnBaseModel.sourceVideo}</p>
        )}
        <SourceInputPanel
          form={form}
          disabled={disabled}
          nativeBridge={nativeBridge}
          mediaSize={form.sourceMediaSize}
          videoUnavailable={v2vUnavailable}
        />

        <ClipsSection
          form={form}
          disabled={disabled}
          tokenCounts={clipTokens?.clips ?? null}
          tokenLimit={promptTokenLimit}
          clipComfort={clipComfort}
          keyframes={{
            config,
            nativeBridge,
            entries: clipKeyframes,
            grid: keyframeGrid,
            carriedOverFrames,
            strengthHidden: startImageStrengthHidden,
            unavailable: startImageUnavailable,
            register: registerClipKeyframes,
            unregister: unregisterClipKeyframes,
          }}
          references={{
            isH3,
            cardsMounted: referenceCardsMounted,
            rules: referenceRulesRef.current,
            on: referencesOn,
            onToggle: setReferencesOn,
            nativeBridge,
            register: registerClipReferences,
            unregister: unregisterClipReferences,
            a2vFor,
            followIndex,
            followBlocked: anyClipDeclaresA2v,
            onFollowChange: setFollowFromClipId,
          }}
        />

        {/* 素材（末尾）: directly after the clip list (plan §2-H) — the START
            material is above the list, the END material below it, so the two
            read in the order the output plays. Same accordion treatment as the
            two cards below (`showHeading={false}`; the heading lives in the
            `<summary>`), and the same mount-time auto-open ref for the
            right-click intent that lands material inside it. 台帳 §1-121: not
            rendered at all where the feature table hides it (MiniMax H3). */}
        {!endSourceHidden && (
          <details className="form-accordion" ref={endSourceAccordionRef}>
            <summary className="form-accordion-summary">{strings.chained.endSource.heading}</summary>
            <div className="form-accordion-body">
              {endSourceUnavailable && (
                <p className="warning-banner">{strings.chained.unavailableOnBaseModel.endSource}</p>
              )}
              <ChainEndSourcePanel
                form={form}
                disabled={disabled}
                unavailable={endSourceUnavailable}
                nativeBridge={nativeBridge}
                showHeading={false}
              />
            </div>
          </details>
        )}

        {/* W3 レイアウト再構成 (2026-08-11): §1-15 参照動画 then §1-16 長尺A2V,
            each collapsed inside its own accordion (owner order: reference
            first, audio second — swapped from the previous audio-first
            layout). `showHeading={false}` on the panel: the heading now lives
            in the `<summary>` instead. `ref` feeds the mount-time auto-open
            effect above (right-click prefills that land material inside one
            of these should open it, not hide it). 台帳 §1-121: not rendered at
            all where the feature table hides it (IC-LoRA is LTX's own). */}
        {!referenceHidden && (
          <details className="form-accordion" ref={referenceAccordionRef}>
            <summary className="form-accordion-summary">{strings.chained.referenceVideo.heading}</summary>
            <div className="form-accordion-body">
              {referenceUnavailable && (
                <p className="warning-banner">{strings.chained.unavailableOnBaseModel.referenceVideo}</p>
              )}
              <ChainReferencePanel
                form={form}
                disabled={disabled}
                unavailable={referenceUnavailable}
                nativeBridge={nativeBridge}
                showHeading={false}
              />
            </div>
          </details>
        )}

        <details className="form-accordion" ref={audioAccordionRef}>
          <summary className="form-accordion-summary">{strings.chained.sourceAudio.heading}</summary>
          <div className="form-accordion-body">
            {a2vUnavailable && (
              <p className="warning-banner">{strings.chained.unavailableOnBaseModel.sourceAudio}</p>
            )}
            <ChainAudioPanel
              form={form}
              disabled={disabled}
              unavailable={a2vUnavailable}
              nativeBridge={nativeBridge}
              showHeading={false}
              h3={h3AudioPanel}
            />
          </div>
        </details>

        {/* MiniMax H3: how many frames neighbouring clips share, in the place of
            LTX's seam-blend section. Not drawn while the server offers one
            value only. */}
        {form.fixedOverlapFrames !== null &&
          form.fixedOverlapLimits &&
          form.fixedOverlapLimits.min < form.fixedOverlapLimits.max && (
            <>
              <hr className="chained-section-divider" />
              <FrameChoiceRadios
                label={strings.chained.clipOverlapLabel}
                limits={form.fixedOverlapLimits}
                value={form.fixedOverlapFrames}
                disabled={disabled}
                fps={form.common.frameRate}
                onChange={form.setFixedOverlapFrames}
              />
            </>
          )}

        {/* §1-106: the seam-blend section and the stage-2 window are LTX's
            only. The fixed-overlap mode hides all of it — the two blend
            sliders, the reverse-chain hint, chunked upsample and the window
            select. */}
        {!fixedOverlap && (
        <>
        <hr className="chained-section-divider" />

        <div className="field">
          <span className="field-label">{strings.chained.overlapHeading}</span>
          <div className="field-row">
            <label className="field">
              <span className="field-label">{strings.chained.overlapFramesLabel}</span>
              <input
                type="range"
                min={MIN_OVERLAP_FRAMES}
                max={MAX_OVERLAP_FRAMES}
                step={1}
                value={form.overlapFrames}
                disabled={disabled}
                onChange={(e) => form.setOverlapFrames(Number(e.target.value))}
              />
              <span className="field-hint">{form.overlapFrames} frames</span>
            </label>
            <label className="field">
              <span className="field-label">{strings.chained.overlapStrengthLabel}</span>
              <input
                type="range"
                min={MIN_OVERLAP_STRENGTH}
                max={MAX_OVERLAP_STRENGTH}
                step={0.05}
                value={form.overlapStrength}
                disabled={disabled}
                onChange={(e) => form.setOverlapStrength(Number(e.target.value))}
              />
              <span className="field-hint">{form.overlapStrength.toFixed(2)}</span>
            </label>
          </div>
          {/* 逆順Chained (2026-08-18, second stage), 2.6(e): the seam-blend
              width is nudged to 1 the moment 素材（末尾）meets a 2nd clip (and
              restored on the way back out) — this line is the ONLY signal that
              happened, so the user knows the slider above is still theirs to
              move. §3-90: shown for the REVERSE chain only
              (`isReverseEndSource`, the same flag the nudge itself keys on) —
              attaching a 冒頭動画 makes it the forward `bridge` chain, where
              nothing was nudged and there is nothing to say. */}
          {form.isReverseEndSource && (
            <p className="field-hint">{strings.chained.endSource.reverseOverlapHint}</p>
          )}
          <label className="field field-inline">
            <input
              type="checkbox"
              checked={form.chunkedUpsample}
              disabled={disabled}
              onChange={(e) => form.setChunkedUpsample(e.target.checked)}
            />
            <span className="field-label">{strings.chained.chunkedUpsampleLabel}</span>
          </label>
          <p className="field-hint">{strings.chained.chunkedUpsampleHint}</p>
        </div>

        {/* §1-14/§3-57 stage-2 window. Copy rework (owner decision, 2026-08-09):
            presented as the LATENT-FRAME LENGTH of the clip stage-2 cuts the
            draft into (`vTile`). §3-165: one option per `STAGE2_WINDOW_OPTIONS`
            entry, each labelled with its recommended 16:9 size for the loaded
            engine (`form.stage2WindowLabel`) — see
            `strings.chained.stage2Window`'s own JSDoc in `i18n/strings.ts`. The hint is two paragraphs (`\n\n`-separated in the dictionary)
            rendered as two stacked `.field-hint`s so the break survives — that
            class doesn't set `white-space`, so a lone `\n` would collapse. */}
        <label className="field">
          <span className="field-label">{strings.chained.stage2Window.label}</span>
          <select
            value={form.stage2Window}
            disabled={disabled}
            onChange={(e) => form.setStage2Window(e.target.value as Stage2Window)}
          >
            {STAGE2_WINDOW_OPTIONS.map((window) => (
              <option key={window} value={window}>
                {form.stage2WindowLabel(window, strings.chained.stage2Window.optionTemplate)}
              </option>
            ))}
          </select>
          {strings.chained.stage2Window.hint.split("\n\n").map((paragraph, i) => (
            <p className="field-hint" key={i}>
              {paragraph}
            </p>
          ))}
        </label>
        </>
        )}

        {!form.isTotalFramesValid && (
          <p className="warning-banner">{strings.chained.totalFramesExceeded(MAX_CHAIN_TOTAL_FRAMES)}</p>
        )}
        {form.sourceVideo.state.status === "ready" && !form.isContextFramesValid && (
          <p className="warning-banner">{strings.chained.sourceVideo.contextFramesError}</p>
        )}
      </div>

      <div className="generation-column">
        <GenerateButtonBar
          label={repeating ? strings.repeatRun.stopButton(repeat.remaining) : generateLabel}
          disabled={repeating ? false : submitting || serverBusy || !canGenerate}
          onGenerate={
            repeating
              ? repeat.stop
              : () => repeat.start({ send: sendRepeat, fingerprint: getRequestFingerprint() })
          }
          belowButton={
            <RepeatCountField
              value={repeat.countText}
              onChange={repeat.setCountText}
              onBlur={repeat.commitCountText}
              disabled={repeating}
            />
          }
          // §1-106: "Total input n / 11544" and "Est." are LTX figures
          // (§3-261); the fixed-overlap mode shows neither.
          hint={
            fixedOverlap
              ? undefined
              : `${strings.chained.totalFramesLabel(form.totalFrames, MAX_CHAIN_TOTAL_FRAMES)} — ${form.estimateLabel}`
          }
        />
        <GenerateReasonsNote
          reasons={
            [
              ...form.validityReasons,
              ...(clipImages.uploading ? ["clipKeyframeUploading" as const] : []),
              ...(clipImagesInvalid ? ["clipKeyframesInvalid" as const] : []),
              ...(referenceUploading ? ["referenceCardUploading" as const] : []),
              ...h3A2v.codes,
            ] satisfies ChainScreenReasonCode[]
          }
          messages={generateReasonMessages}
        />
        {/* §1-109: H3 only, informational like Create's — one paragraph per
            sentence, never a reason to disable Generate. */}
        {referenceNoticeCodes.map((code) => (
          <p key={code} className="warning-banner warning-banner-mild" role="status">
            {strings.single.reference.notices[code]}
          </p>
        ))}
        {/* 裁定 113: informational like the notes above — never a reason to
            disable Generate. */}
        <SparkH3Notes stepsTooFew={sparkH3StepsNote} videoTooShort={sparkH3ShortNote} />
        {submitState.phase === "error" && (
          <div className="card card-error">
            <p className="error-code">{submitState.code}</p>
            <p>{submitState.message}</p>
            {submitState.detail !== undefined && <p>{submitState.detail}</p>}
          </div>
        )}
        <JobLedger baseUrl={baseUrl} highlightedJobId={highlightedJobId} nativeBridge={nativeBridge} />
      </div>
    </div>
    {/* §1-7 バッチi2v-long: Chainの設定を流用して画像1枚ごとに長尺chainを直列生成
        §1-106: closed (not rendered) where a clip cannot take an image.
        裁定 119: not rendered while Batch Chained: MiniMax H3 is (it takes
        images itself) — so not on MiniMax H3. */}
    {!batchI2vLongUnavailable && !mergedBatchShown && (
      <BatchI2vLongSection
        config={config}
        chain={form}
        clipImagesIgnored={clipImages.anySent}
        serverBusy={serverBusy}
        nativeBridge={nativeBridge}
        loraRefreshKey={loraRefreshKey}
      />
    )}
    {/* Batch Chained: MiniMax H3 (internal name Batch v2v-ref-long, 裁定 119):
        MiniMax H3 only (live reference rules, fixed overlap). */}
    {mergedBatchShown && liveReferenceRules !== null && (
      <BatchV2vRefLongSection
        config={config}
        chain={form}
        rules={liveReferenceRules}
        role={role}
        serverBusy={serverBusy}
        nativeBridge={nativeBridge}
        loraRefreshKey={loraRefreshKey}
      />
    )}
    {/* §1-120: only when the distribution shortens or removes a clip the user
        edited. "No" cancels the whole distribution (nothing is injected). */}
    {distributionConfirm && (
      <ConfirmDialog
        title={strings.chained.sourceAudio.confirm.title}
        body={strings.chained.sourceAudio.confirm.body(
          distributionConfirm.shrunk.map((s) => ({ clip: s.index + 1, from: s.from, to: s.to })),
          distributionConfirm.removed.map((index) => index + 1),
        )}
        confirmLabel={strings.chained.sourceAudio.confirm.confirmLabel}
        cancelLabel={strings.chained.sourceAudio.confirm.cancelLabel}
        onConfirm={() => {
          const plan = distributionConfirm;
          setDistributionConfirm(null);
          applyDistribution(plan);
        }}
        onCancel={() => setDistributionConfirm(null)}
      />
    )}
    </>
  );
}

/** §1-109: what `ClipsSection` needs for the per-clip Reference cards. */
interface ClipsSectionReferences {
  /** The loaded base model takes references: the checkbox and accordions show. */
  isH3: boolean;
  /** H3 has been seen: every clip keeps a `ClipReferences` mounted. */
  cardsMounted: boolean;
  rules: ReferenceRules;
  on: boolean;
  onToggle: (on: boolean) => void;
  nativeBridge?: NativeBridge | undefined;
  register: (clipId: string, entry: ClipReferenceEntry) => void;
  unregister: (clipId: string) => void;
  /** §1-120: the Audios cards' A2V side for one clip, or `undefined` (no box —
   * LTX, or a backend without `constraints.chain.source_audio`). */
  a2vFor: (clipId: string, index: number) => ReferenceAccordionA2v | undefined;
  /** The index of the clip whose cards the following clips use, or -1. */
  followIndex: number;
  /** Some clip declares "Audio to video": every follow box is greyed out. */
  followBlocked: boolean;
  onFollowChange: (clipId: string | null) => void;
}

/** What `ClipsSection` needs for the per-clip keyframes. */
interface ClipsSectionKeyframes {
  config: AppConfig;
  nativeBridge?: NativeBridge | undefined;
  /** Every clip's cards, by clip id. */
  entries: Readonly<Record<string, ClipKeyframeEntry>>;
  grid: FrameGrid;
  /** The frames clips 2+ carry over from the previous clip. */
  carriedOverFrames: number;
  strengthHidden: boolean;
  /** The loaded base model takes no images on its clips. */
  unavailable: boolean;
  register: (clipId: string, entry: ClipKeyframeEntry) => void;
  unregister: (clipId: string) => void;
}

function ClipsSection({
  form,
  disabled,
  tokenCounts,
  tokenLimit,
  clipComfort,
  keyframes,
  references,
}: {
  form: UseChainFormResult;
  disabled: boolean;
  tokenCounts: readonly number[] | null;
  tokenLimit: number | null | undefined;
  /** Ledger §1-276: each clip's comfort marker by clip id (empty = none). */
  clipComfort: Readonly<Record<string, number | null>>;
  keyframes: ClipsSectionKeyframes;
  references: ClipsSectionReferences;
}) {
  const strings = useStrings();
  return (
    <div className="field">
      {/* §1-109: the References checkbox at the heading's right end (H3 only)
          stands in for every clip accordion's Enable. Default off. */}
      <div className="clips-heading-row">
        <span className="field-label">{strings.chained.clipsHeading}</span>
        {references.isH3 && (
          <label className="field field-inline">
            <input
              type="checkbox"
              checked={references.on}
              disabled={disabled}
              onChange={(e) => references.onToggle(e.target.checked)}
            />
            <span>{strings.chained.referencesToggleLabel}</span>
          </label>
        )}
      </div>
      <ul className="clip-list">
        {/* §1-16 長尺A2V: `audioWindow` is the per-clip 🎵 badge's data. The
            windows are computed for the WHOLE list at once (each depends on
            every clip's length), so they are handed out here by index; `null`
            — no audio attached, or a geometry the mirror can't resolve — hides
            the badge. */}
        {form.clips.map((clip, index) => {
          const hidden = references.followIndex >= 0 && index > references.followIndex;
          const images = keyframes.entries[clip.id];
          return (
            <ClipCard
              key={clip.id}
              clip={clip}
              index={index}
              frameRate={form.common.frameRate}
              disabled={disabled}
              canRemove={form.clips.length > form.clipRemovalFloor}
              audioWindow={form.audioSegmentWindowsForClips?.[index] ?? null}
              tokenCount={tokenCounts?.[index]}
              tokenLimit={tokenLimit}
              frameLimits={form.clipFrameLimits}
              comfortThresholdFrames={clipComfort[clip.id] ?? null}
              showAudioDriftNote={form.clipAudioDriftFlags[index] ?? false}
              onPromptChange={(value) => form.setClipPrompt(clip.id, value)}
              onNumFramesChange={(value, snap) => form.setClipNumFrames(clip.id, value, snap)}
              onRemove={() => form.removeClip(clip.id)}
              keyframeGuard={
                images?.active ? { items: images.items, remove: images.ops.remove, grid: keyframes.grid } : undefined
              }
              keyframesSlot={
                <ClipKeyframes
                  clipId={clip.id}
                  config={keyframes.config}
                  nativeBridge={keyframes.nativeBridge}
                  numFrames={clip.numFrames}
                  frameRate={form.common.frameRate}
                  grid={keyframes.grid}
                  carriedOverFrames={index === 0 ? 0 : keyframes.carriedOverFrames}
                  strengthHidden={keyframes.strengthHidden}
                  blockedReason={
                    keyframes.unavailable
                      ? strings.chained.unavailableOnBaseModel.startImage
                      : index === 0 && form.hasSourceVideo
                        ? strings.chained.clipKeyframes.blockedBySourceVideo
                        : null
                  }
                  disabled={disabled}
                  touchClip={form.touchClip}
                  register={keyframes.register}
                  unregister={keyframes.unregister}
                />
              }
              // §1-109: mounted (not drawn) off H3 too once H3 was seen, so the
              // cards survive H3 -> LTX -> H3; drawn only while H3 + References on.
              referencesSlot={
                references.cardsMounted ? (
                  <ClipReferences
                    clipId={clip.id}
                    rules={references.rules}
                    referencesOn={references.isH3 && references.on && !hidden}
                    followedIndex={references.isH3 && references.on && hidden ? references.followIndex : undefined}
                    nativeBridge={references.nativeBridge}
                    disabled={disabled}
                    onAppendTag={(tag) => form.setClipPrompt(clip.id, appendReferenceTag(clip.prompt, tag))}
                    a2v={references.a2vFor(clip.id, index)}
                    follow={{
                      checked: index === references.followIndex,
                      a2vBlocked: references.followBlocked,
                      onChange: (on) => references.onFollowChange(on ? clip.id : null),
                    }}
                    register={references.register}
                    unregister={references.unregister}
                  />
                ) : undefined
              }
            />
          );
        })}
      </ul>

      <button type="button" className="secondary-button" disabled={disabled || !form.canAddClip} onClick={form.addClip}>
        {strings.chained.addClipButton}
      </button>
      {/* 逆順Chained (2026-08-18, second stage): an end source no longer caps
          the button at 1 clip — 2+ clips is the `reverse` mode the server now
          accepts (窓内モード, 2026-08-17, was single-clip only) — so this is
          back to the ONE plain reason every other Chain mode shares. */}
      {!form.canAddClip && <span className="field-hint"> {strings.chained.maxClipsReached(form.maxClips)}</span>}

      {/* W3 レイアウト再構成 (2026-08-11): moved here from the bottom of the
          form (below "クリップを追加" + the maxClipsReached span, NOT between
          them — an inline span sitting between a button and this paragraph
          would break the button/span's inline flow). The old accompanying
          `outputFramesNote` sentence is dropped (2026-08-11 owner feedback) —
          this predicted-output line now stands alone. */}
      {/* 素材（末尾）窓内モード: the TOTAL is the same either way (the anchor is
          frozen inside the last clip, not appended after it) — what the
          breakdown adds is WHICH part of that total is the material
          ("…・うち末尾0.3秒（8フレーム）は素材"). Without material attached it is
          the plain label, byte-identical to before this feature existed. */}
      <p className="field-hint">
        {form.outputTailFrames > 0
          ? strings.chained.outputFramesWithTailLabel(
              form.outputFrames,
              form.outputSeconds,
              form.outputTailFrames,
              form.outputTailSeconds,
            )
          : strings.chained.outputFramesLabel(form.outputFrames, form.outputSeconds)}
      </p>
    </div>
  );
}
