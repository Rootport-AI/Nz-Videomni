import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Dispatch, SetStateAction } from "react";
import type {
  AppConfig,
  GenerateChainRequest,
  GenerateRequest,
  TransformerQuantClass,
  TransformerRole,
} from "../../api/types";
import { bridge as defaultBridge } from "../../bridge";
import type { NativeBridge } from "../../bridge";
import { useStrings } from "../../i18n/LanguageContext";
import { useJobsContext } from "../../jobs/JobsContext";
import { JobLedger } from "../../jobs/JobLedger";
import { formatFps } from "../../jobs/fpsConvert";
import type { ControlLoraSelection } from "../../lora/controlLoras";
import type { NagSettings } from "../../shell/nagSettings";
import type { AccelerationSettings } from "../../shell/accelerationSettings";
import { sparkH3StepsTooFew, sparkH3VideoTooShort } from "../../shell/accelerationSettings";
import type { DynamicPromptsSettings } from "../../shell/dynamicPromptsSettings";
import { useToasts } from "../../shell/ToastContext";
import { usePrefillPolicy } from "../../shell/PrefillPolicyContext";
import { BatchSection } from "../batch/BatchSection";
import {
  comfortFramesForBudget,
  resolveComfortRow,
  resolveSequenceRowsBudget,
  singleLegacySpillTable,
} from "../../shell/comfortTable";
import { H3_NO_CONDITIONING, h3ComfortFrames, h3SequenceRows } from "../../shell/h3SequenceRows";
import { SparkH3Notes } from "../../shell/SparkH3Notes";
import type { H3SequenceShape } from "../../shell/h3SequenceRows";
import type { SingleSectionsDisabled, SingleSectionsHidden } from "../../shell/featureScope";
import { fixedFrameRate, frameLimitsFor, LTX_GENERATION_CONSTRAINTS } from "../../shell/generationConstraints";
import type { GenerationConstraints } from "../../shell/generationConstraints";
import { computeTargetNumFrames } from "../../timeline/deriveDuration";
import {
  DURATION_POLICY_BY_INTENT,
  materialDurationForIntent,
  resolvePrefillSeed,
  seedKeyframeCount,
} from "../../timeline/prefillSeed";
import type { TimelineSelection } from "../../timeline/menuSelection";
import type { PrefillResolutionPolicy } from "../../shell/PrefillPolicyContext";
import { extractAudioFailureNote, extractObjectAudio } from "../../timeline/extractObjectAudio";
import { decideSourceTrim, trimQuery } from "../../timeline/sourceTrim";
import { bindToJob, publishFormValues, publishKeyframeCount, rollbackReservedPlacement } from "../../timeline/provisionalReservation";
import { subscribeCreateCommands } from "../../timeline/createLiveCommands";
import type { CreateLiveCommand } from "../../timeline/createLiveCommands";
import { useShowNote } from "../../shell/NoteArea";
import { fileNameFromPath, omitStrength } from "./keyframeUtils";
import { omitLoraAudioStrength } from "../../lora/loraTags";
import { findOverflowFrameIdxs, nextAddPosition, placeableSlotCount } from "./keyframeGrid";
import { KeyframeShrinkModal } from "./KeyframeShrinkModal";
import { GenerateButtonBar } from "./GenerateButtonBar";
import { GenerateReasonsNote } from "./GenerateReasonsNote";
import { RepeatCountField } from "./RepeatCountField";
import { submissionFingerprint } from "./repeatRun";
import { GenerationForm } from "./GenerationForm";
import { snapFrameRate, snapNumFrames } from "./paramUtils";
import { useConfig } from "./useConfig";
import { useDurationShrinkGuard } from "./useDurationShrinkGuard";
import { useGenerationSubmit } from "./useGeneration";
import { useGenerationForm } from "./useGenerationForm";
import type { UseGenerationFormResult } from "./useGenerationForm";
import { useKeyframes } from "./useKeyframes";
import {
  appendReferenceTag,
  buildReferenceBody,
  countUsedReferences,
  declaredA2vSlot,
  referenceNotices,
  referenceSendUploading,
  sequenceReferences,
  type ReferenceAttachOptions,
  type ReferenceKind,
  type ReferenceRules,
} from "./referenceRules";
import { useReferenceA2vSync, useReferenceSlots } from "./useReferenceSlots";
import { useRepeatRun, useRepeatRunDriver } from "./useRepeatRun";
import "./SingleScreen.css";

/** §1-107: the Reference rules used before any base model has published
 * `constraints.reference` — no slots at all. Once H3's rules have been seen,
 * they are kept while another base model is loaded (see `referenceRules` in
 * the body), so the cards survive a round trip through LTX. */
const NO_REFERENCE_RULES: ReferenceRules = {
  maxImages: 0,
  maxVideos: 0,
  maxAudios: 0,
  maxTotal: 0,
  videoTotalSec: 0,
  audioTotalSec: 0,
  clipMinSec: 0,
};

/** The form setters the `project` overwrite writes through. */
type ProjectOverwriteSetters = Pick<UseGenerationFormResult, "setWidth" | "setHeight" | "setFrameRate" | "setNumFrames">;

interface ProjectOverwriteArgs {
  bridge: NativeBridge;
  intent: string;
  selection: TimelineSelection;
  sizePolicy: PrefillResolutionPolicy;
  fpsPolicy: PrefillResolutionPolicy;
  config: AppConfig;
  constraints: GenerationConstraints | undefined;
  engineFamily: string | undefined;
  acceleration: AccelerationSettings | undefined;
  sageAvailable: boolean | null | undefined;
  weightClass: string | undefined;
  quantClass: TransformerQuantClass | null | undefined;
  /** The width/height/fps this right-click's seed just applied — read back for
   * an axis whose policy is NOT `project` (the form state has not committed
   * yet when the overwrite starts, so `form.values` would be stale). */
  seeded: { width: number; height: number; frameRate: number };
  /** The form's setters at the moment `getEditInfo` answers — they are rebuilt
   * when the size grid changes (e.g. a #2 reference video turning ready), so
   * the ones captured at dispatch time could round on a stale grid. */
  getSetters: () => ProjectOverwriteSetters;
  /** False once a newer right-click has arrived: its own seed wins, and this
   * late `getEditInfo` answer is dropped. */
  isCurrent: () => boolean;
}

/**
 * W7 `project` policy: read the AviUtl2 project's own resolution/fps via
 * `getEditInfo` and overwrite the form's width/height/frameRate, then
 * recompute DURATION off the effective values. Runs once per `prefillMaterial`
 * whose size or fps policy is `project` (台帳 §1-114: formerly a one-shot mount
 * effect of the remounted Create). A `getEditInfo` failure leaves the seed in
 * place (③ fallback).
 */
async function applyProjectOverwrite(a: ProjectOverwriteArgs): Promise<void> {
  const { config, sizePolicy, fpsPolicy, engineFamily, acceleration, sageAvailable, weightClass, quantClass } = a;
  try {
    const editInfo = await a.bridge.request("getEditInfo", {});
    if (!a.isCurrent()) return;
    const form = a.getSetters();
    // 台帳§3-71/§3-72: snapped HERE, at the definition — not around the
    // `form.setFrameRate` call below — because `effectiveGenFps` further down
    // reads this value directly (it never goes through the form), so a snap
    // applied only at the setter would leave the DURATION recomputation
    // converting against a raw 29.97.
    // The `?? config…` fallback can only ever reach `effectiveGenFps`: the
    // `setFrameRate` call is itself guarded on a resolvable rate/scale, i.e.
    // exactly the case where `snapFrameRate` returns a number.
    const projectGenFps = snapFrameRate(editInfo.rate / editInfo.scale) ?? config.generation_defaults.frame_rate;
    // W1: apply only the axis (or axes) whose policy is `project`.
    if (sizePolicy === "project") {
      form.setWidth(editInfo.width);
      form.setHeight(editInfo.height);
    }
    if (fpsPolicy === "project" && editInfo.scale > 0 && editInfo.rate > 0) {
      form.setFrameRate(projectGenFps);
    }
    // W1/W8 (② project policy): keep DURATION consistent with the just-applied
    // axes. The DURATION target is recomputed off the EFFECTIVE resolution +
    // fps: the `project` axis takes the getEditInfo value, while a non-project
    // axis reads back the seed this right-click applied. This is the only way
    // the crossing cases (size=project × fps=material, and the reverse) land
    // correctly (adversarial review R4). The material duration input still goes
    // through `materialDurationForIntent` (M-1) so the span semantics match the
    // seed. Leaves the seed in place when the policy can't resolve a value
    // (null) or the intent has no DURATION policy.
    const effectiveWidth = sizePolicy === "project" ? editInfo.width : a.seeded.width;
    const effectiveHeight = sizePolicy === "project" ? editInfo.height : a.seeded.height;
    // A fixed engine rate is what the form holds and what the request carries,
    // whatever the `project` policy read.
    const rules = a.constraints ?? LTX_GENERATION_CONSTRAINTS;
    const effectiveGenFps = fixedFrameRate(rules) ?? (fpsPolicy === "project" ? projectGenFps : a.seeded.frameRate);
    const policy = DURATION_POLICY_BY_INTENT[a.intent];
    if (!policy) return;
    const materialDurationSec = materialDurationForIntent(a.intent, a.selection);
    // 2026-08-31: the smart ceiling has to be RE-derived here, not reused from
    // the seed, because `size=project` has just replaced the seed's
    // width/height with the project's — a token-derived ceiling computed at
    // the old geometry would be the wrong number.
    // Gated on `acceleration` for the same reason `resolvePrefillSeed` is: a
    // caller that does not thread the Settings state cannot say what would
    // effectively run, so it keeps the legacy ceiling.
    // No comfort line at all for an engine the served table has no profile
    // for — only the grid snap remains. A sequence-rows engine (MiniMax H3,
    // ledger §1-119) takes its rows line with the seed's keyframe count and no
    // Reference card, whatever the acceleration settings, and never falls to
    // the legacy lookup (`singleLegacySpillTable`); the `acceleration` gate
    // applies to the LTX token line only.
    const rowsBudget = resolveSequenceRowsBudget(config.limits, engineFamily, quantClass);
    const spillFreeFrames = singleLegacySpillTable(config.limits, engineFamily);
    const frameLimits = frameLimitsFor(rules, config.limits.max_num_frames);
    const comfortRow =
      rowsBudget === null && acceleration && spillFreeFrames !== null
        ? resolveComfortRow(config.limits, engineFamily, acceleration, sageAvailable ?? null, weightClass)
        : null;
    const smartCeiling =
      rowsBudget !== null
        ? h3ComfortFrames(
            {
              width: effectiveWidth,
              height: effectiveHeight,
              keyframeCount: seedKeyframeCount(a.intent),
              references: H3_NO_CONDITIONING.references,
            },
            rowsBudget,
            frameLimits.minNumFrames,
            frameLimits.maxNumFrames,
          )
        : comfortRow
          ? comfortFramesForBudget(
              effectiveWidth,
              effectiveHeight,
              comfortRow.singleBudget,
              frameLimits.minNumFrames,
              frameLimits.maxNumFrames,
              comfortRow.spatialFactor,
              comfortRow.temporalFactor,
            )
          : null;
    const target = computeTargetNumFrames({
      policy,
      width: effectiveWidth,
      height: effectiveHeight,
      spillFreeFrames,
      minNumFrames: frameLimits.minNumFrames,
      maxNumFrames: frameLimits.maxNumFrames,
      frameGrid: rules.frameGrid,
      ...(smartCeiling !== null ? { comfortCeilingFrames: smartCeiling } : {}),
      ...(materialDurationSec !== undefined ? { materialDurationSec } : {}),
      genFps: effectiveGenFps,
    });
    if (target !== null) form.setNumFrames(target);
  } catch {
    // Fall back to the seed already in the form (③ behavior).
  }
}

/** What the `prefillMaterial` handler is waiting on to report the §6-2
 * missing-material note: the reference-video / source-audio slot's status, the
 * replaced frame-0 keyframe card (`cardId`), or the card a fresh append adds
 * (the one id not in `beforeIds`). */
type MaterialWatch =
  | { kind: "referenceVideo" }
  | { kind: "sourceAudio" }
  | { kind: "keyframe"; cardId: string }
  | { kind: "keyframe"; beforeIds: ReadonlySet<string> };

export interface SingleScreenProps {
  /** Owned by `AppShell`'s shared `PromptBar`, above the mode tabs. */
  prompt: string;
  baseUrl: string | null;
  /** Test/integration seam threaded from `AppShell`; production omits it. */
  nativeBridge?: NativeBridge | undefined;
  /** The currently highlighted job (last submitted / toast-clicked), threaded
   * to the ledger below. */
  highlightedJobId: string | null;
  /** U-R1: report a freshly submitted `job_id` up to `AppShell`, which sets it
   * as the highlighted job (`setHighlightedJobId`). */
  onJobSubmitted: (jobId: string) => void;
  /** IC-LoRA UI redesign (第5波): the panel's selection state, owned by
   * `AppShell` (not this screen) — see its doc comment. Threaded straight
   * into `useGenerationForm`. */
  controlLora: ControlLoraSelection | null;
  setControlLora: (value: ControlLoraSelection | null) => void;
  controlLoraNames: ReadonlySet<string>;
  /** NAG (2026-07-28): the shared Negative Prompt accordion's settings,
   * owned by `AppShell` (single `NagSettings` object, D1) — same
   * "caller owns the state" shape as `controlLora` above. Optional (rather
   * than required) so pre-existing direct-render tests that don't pass it
   * keep compiling; every hook this flows into already defaults an omitted
   * `nag` to the frozen `NAG_OFF` sentinel. */
  nag?: NagSettings | undefined;
  /** Acceleration (2026-07-31): the Settings panel's shared attention-backend
   * choice, owned by `AppShell` (single `AccelerationSettings` object, D1) —
   * same "caller owns the state" shape as `nag` above. Optional so
   * pre-existing direct-render tests that omit it keep compiling;
   * `useGenerationForm` defaults it to the frozen `ACCELERATION_DEFAULTS`
   * sentinel, which sends nothing at all. */
  acceleration?: AccelerationSettings | undefined;
  /** Dynamic Prompts settings owned by `AppShell`. */
  dynamicPrompts?: DynamicPromptsSettings | undefined;
  /** Smart comfort marker (2026-08-18): whether the server reports
   * SageAttention as installed (`shell/accelerationSettings.sageAvailability`,
   * off the same `/status` poll `AppShell` already threads
   * `blockSwapPrefetchAvailability` from). `undefined`/omitted defaults to
   * `null` ("unknown") in `useGenerationForm`, same optional-dep shape as
   * `nag`/`acceleration` above — every pre-existing direct-render test that
   * doesn't pass it keeps compiling. */
  sageAvailable?: boolean | null | undefined;
  /** Smart comfort marker (2026-08-31): the LOADED base model's engine family
   * (`useBaseModels().activeEngineFamily`), the key into the served
   * `config.limits.comfort_budgets` table. Passed straight through to
   * `useGenerationForm` (and to `resolvePrefillSeed`/`computeTargetNumFrames`
   * for the right-click DURATION seed, so the seeded length matches the marker
   * the user then sees). Omitted/`""` ⇒ "engine unknown" ⇒ the compatibility
   * shim, so every direct-render test that predates it keeps compiling. */
  engineFamily?: string | undefined;
  /** §1-31: the LOADED transformer's weight class
   * (`useBaseModels().activeWeightClass`), threaded down the same road as
   * {@link engineFamily} to every `resolveComfortRow` call this screen makes.
   * Omitted/`""` ⇒ unknown ⇒ no `weight_class` in the match. */
  weightClass?: string | undefined;
  /** §1-286: the LOADED MiniMax H3 transformer's quantisation kind
   * (`useBaseModels().activeQuantClass`), threaded down the same road as
   * {@link weightClass} to every `resolveSequenceRowsBudget` call this screen
   * makes (the marker and the right-click DURATION seed). Omitted/`null` ⇒ the
   * default rows line. */
  transformerQuantClass?: TransformerQuantClass | null | undefined;
  /** §1-107: the LOADED MiniMax H3 transformer's role
   * (`useBaseModels().activeTransformerRole`), threaded down the same road as
   * {@link weightClass}. `"fl2va"` keeps the Reference cards out of the
   * `/generate` body; it and `"ref2va"` pick the notices under Generate.
   * Omitted/`null` ⇒ unknown (a Hybrid or unrecognised file: cards are sent,
   * no role notice). */
  transformerRole?: TransformerRole | null | undefined;
  /** §3-98 P5: Batch A2V submits `POST /generate/chain`, which the loaded base
   * model's engine may not support (`featureScope.batchA2vDisabledFor`; the
   * server answers such a request with 422 `FEATURE_UNSUPPORTED`). §1-126: on
   * an engine publishing `constraints.source_audio` (MiniMax H3) every row
   * goes to the single `POST /generate` instead, and the panel is open. `true`
   * greys the panel's controls the same
   * way its own runner state does — no new mechanism, just another reason.
   * Omitted ⇒ available, so every direct-render test keeps compiling. */
  batchUnavailable?: boolean | undefined;
  /** The LOADED base model's numeric rules
   * (`useBaseModels().activeConstraints`) — Create's frame grid, size
   * multiple, fps range and sampling sliders, threaded to `useGenerationForm`
   * and to this screen's right-click seeds (the same value `AppShell` hands its
   * own `resolvePrefillSeed` call). Omitted = the LTX rules, so every
   * direct-render test keeps compiling and behaving as before. */
  constraints?: GenerationConstraints | undefined;
  /** The parts of Create the loaded base model's engine
   * cannot use (`featureScope.singleSectionsDisabledFor`), as finished
   * booleans. Omitted = everything usable. A closed part's material reads as
   * absent (nothing of it is sent). */
  sectionsUnavailable?: SingleSectionsDisabled | undefined;
  /** 台帳 §1-121: the closed parts that are also HIDDEN
   * (`featureScope.singleSectionsHiddenFor`) — passed through to
   * `GenerationForm`. Omitted = nothing hidden. */
  sectionsHidden?: SingleSectionsHidden | undefined;
  /** 台帳 §1-104: the loaded base model's LoRAs have one strength only
   * (`featureScope.loraAudioStrengthHiddenFor`), so `audio_strength` is left
   * out of every `loras[]` entry. Omitted = sent as typed. */
  loraAudioHidden?: boolean | undefined;
  /** 台帳 §1-104: a LoRA in the prompt is marked unsupported by the server's
   * list — shows a non-blocking note under Generate (it never disables the
   * button). Omitted = no note. */
  loraUnsupportedNotice?: boolean | undefined;
  /** §1-107: `AppShell`'s shared prompt setter, used in its updater form by the
   * Reference cards' ✒ button to append a tag (`<Picture 1>`) to the prompt
   * without closing over a stale value. Omitted = ✒ does nothing. */
  onPromptChange?: Dispatch<SetStateAction<string>> | undefined;
}

/** The "Create" screen: T2V generation form (minus the prompt, which lives in
 * the shared `PromptBar`). U-R1: submission goes through the slim
 * `useGenerationSubmit` (`POST /generate` / `/generate/chain`, no polling), and
 * the right-hand `.generation-column` stacks the Generate button, a submit-error
 * row, and the full job ledger (`JobLedger`) — there is nothing to the right of
 * that panel. */
export function SingleScreen({
  prompt,
  baseUrl,
  nativeBridge,
  highlightedJobId,
  onJobSubmitted,
  controlLora,
  setControlLora,
  controlLoraNames,
  nag,
  acceleration,
  dynamicPrompts,
  sageAvailable,
  engineFamily,
  weightClass,
  transformerQuantClass,
  transformerRole,
  batchUnavailable,
  constraints,
  sectionsUnavailable,
  sectionsHidden,
  loraAudioHidden,
  loraUnsupportedNotice,
  onPromptChange,
}: SingleScreenProps) {
  const strings = useStrings();
  const configState = useConfig();

  if (configState.status === "loading") {
    return <p className="hint">{strings.single.loadingConfig}</p>;
  }

  return (
    <SingleScreenBody
      config={configState.config}
      usingFallback={configState.usingFallback}
      prompt={prompt}
      baseUrl={baseUrl}
      nativeBridge={nativeBridge}
      highlightedJobId={highlightedJobId}
      onJobSubmitted={onJobSubmitted}
      controlLora={controlLora}
      setControlLora={setControlLora}
      controlLoraNames={controlLoraNames}
      nag={nag}
      acceleration={acceleration}
      dynamicPrompts={dynamicPrompts}
      sageAvailable={sageAvailable}
      engineFamily={engineFamily}
      weightClass={weightClass}
      transformerQuantClass={transformerQuantClass}
      transformerRole={transformerRole}
      batchUnavailable={batchUnavailable}
      constraints={constraints}
      sectionsUnavailable={sectionsUnavailable}
      sectionsHidden={sectionsHidden}
      loraAudioHidden={loraAudioHidden}
      loraUnsupportedNotice={loraUnsupportedNotice}
      onPromptChange={onPromptChange}
    />
  );
}

interface SingleScreenBodyProps {
  config: AppConfig;
  usingFallback: boolean;
  prompt: string;
  baseUrl: string | null;
  nativeBridge?: NativeBridge | undefined;
  highlightedJobId: string | null;
  onJobSubmitted: (jobId: string) => void;
  controlLora: ControlLoraSelection | null;
  setControlLora: (value: ControlLoraSelection | null) => void;
  controlLoraNames: ReadonlySet<string>;
  nag?: NagSettings | undefined;
  acceleration?: AccelerationSettings | undefined;
  dynamicPrompts?: DynamicPromptsSettings | undefined;
  sageAvailable?: boolean | null | undefined;
  engineFamily?: string | undefined;
  weightClass?: string | undefined;
  transformerQuantClass?: TransformerQuantClass | null | undefined;
  transformerRole?: TransformerRole | null | undefined;
  batchUnavailable?: boolean | undefined;
  constraints?: GenerationConstraints | undefined;
  sectionsUnavailable?: SingleSectionsDisabled | undefined;
  sectionsHidden?: SingleSectionsHidden | undefined;
  loraAudioHidden?: boolean | undefined;
  loraUnsupportedNotice?: boolean | undefined;
  onPromptChange?: Dispatch<SetStateAction<string>> | undefined;
}

function SingleScreenBody({
  config,
  usingFallback,
  prompt,
  baseUrl,
  nativeBridge,
  highlightedJobId,
  onJobSubmitted,
  controlLora,
  setControlLora,
  controlLoraNames,
  nag,
  acceleration,
  dynamicPrompts,
  sageAvailable,
  engineFamily,
  weightClass,
  transformerQuantClass = null,
  transformerRole = null,
  batchUnavailable = false,
  constraints,
  sectionsUnavailable,
  sectionsHidden,
  loraAudioHidden = false,
  loraUnsupportedNotice = false,
  onPromptChange,
}: SingleScreenBodyProps) {
  const strings = useStrings();
  const toasts = useToasts();
  const jobsCtx = useJobsContext();
  const showNote = useShowNote();
  // §1-80 Repeat count: the run state lives here (top of the body) so
  // `onSubmitted`/`onFailed` below can reach it; the completion driver is
  // wired after `handleGenerate` (see `useRepeatRunDriver` further down).
  const repeat = useRepeatRun("single");
  const { noteSubmitted: noteRepeatSubmitted, stop: stopRepeat } = repeat;

  // I4 (✨ minimal binding): `bindToJob` needs the confirmed length/fps and a
  // display text, but `form`/`prompt` are declared below this callback, so we
  // read the latest values through a ref updated on every render (see below).
  const bindInfoRef = useRef({ numFrames: 0, genFps: 0, displayText: "", textPrefix: "" });

  // U-R1: on a successful submit, refresh the ledger (so the job is visible
  // before the button re-enables — MN-6) and highlight it. The submit hook
  // holds `submitting` until this resolves.
  const onSubmitted = useCallback(
    async (jobId: string) => {
      // §1-80: record the job a repeat waits on BEFORE the refresh (no-op
      // unless runs remain, so a single Generate is unchanged).
      noteRepeatSubmitted(jobId);
      await jobsCtx.refresh();
      onJobSubmitted(jobId);
      // I4: hand the reserved provisional (if any) off to this real job
      // (RIGHTCLICK_REDESIGN_SPEC.md §5-3 用途a). `bindToJob` is a no-op unless
      // a ✨ reservation is actually waiting (phase "reserved"), so a plain
      // panel-origin Generate never touches it. `onSubmitted` runs only after
      // the backend accepts the job — a 422/busy sync failure never gets here,
      // so the reservation correctly stays "reserved" (spec design intent).
      const bridge = nativeBridge ?? defaultBridge;
      try {
        await bindToJob(bridge, { jobId, ...bindInfoRef.current });
      } catch {
        // A bind failure must never fail the submit; the reservation just
        // stays where it is and the user can retry from the timeline.
      }
    },
    [jobsCtx, onJobSubmitted, nativeBridge, noteRepeatSubmitted],
  );
  // X2(a): a synchronous submit failure (422/busy) never reaches `onSubmitted`,
  // so a ✨/📷/#4/#5 right-click reservation would stay `reserved` forever and
  // block every later generation. Roll the still-unbound seat + its placeholder
  // back to idle. `rollbackReservedPlacement` is a no-op unless a reservation is
  // actually waiting (phase "reserved"), so a plain panel-origin Generate leaves
  // the seat untouched; it never touches a bound (`generating`) real job.
  const onFailed = useCallback(async () => {
    // §1-80: a rejected submit (409/422/transport) ends a repeat run.
    stopRepeat();
    const bridge = nativeBridge ?? defaultBridge;
    await rollbackReservedPlacement(bridge);
  }, [nativeBridge, stopRepeat]);
  const { submitState, submit, submitChain } = useGenerationSubmit({ onSubmitted, onFailed });

  // W7: the right-click prefill size/fps policies (Settings). They only affect
  // the `prefillMaterial` live command below — ordinary edits/presets are
  // unchanged.
  const { sizePolicy, fpsPolicy } = usePrefillPolicy();
  // Ledger §1-119: the keyframe and Reference hooks run BEFORE the form,
  // because the form's comfort marker counts their cards (`sequenceShape`).
  // Neither reads the form.
  const keyframes = useKeyframes(config, { nativeBridge });

  // §1-107: MiniMax H3's Reference accordion. Shown only while the
  // loaded base model's constraints carry `reference`; while they do not (LTX),
  // the hook keeps the last rules it was given (supervisor ruling: the
  // cards survive a trip through LTX and resume on H3), or no slots at all if
  // none were ever seen. The A2V card's audio is mirrored into `form.sourceAudio`
  // by `useReferenceA2vSync`, so the `/generate` body takes its `source_audio`
  // from the one existing road; the other used cards go out as `references`
  // (`buildSubmission`, H3 only — see `referenceBody` below).
  const liveReferenceRules = constraints?.reference ?? null;
  const lastReferenceRulesRef = useRef<ReferenceRules>(NO_REFERENCE_RULES);
  if (liveReferenceRules !== null) lastReferenceRulesRef.current = liveReferenceRules;
  const reference = useReferenceSlots(lastReferenceRulesRef.current, { nativeBridge });
  // §1-107: `liveReferenceRules` (not the kept `lastReferenceRulesRef`)
  // decides "H3", so the cards left Enabled on a trip through LTX are never
  // sent there.
  const isH3Reference = liveReferenceRules !== null;
  const referenceSummary = reference.summary;
  const referenceSlots = reference.state.slots;
  // Ledger §1-119: the composition the sequence-rows marker (MiniMax H3)
  // counts — the keyframe cards sent or still uploading, and the Reference
  // cards `buildReferenceBody` sends (uploading ones included).
  const keyframeItems = keyframes.items;
  const sequenceShape = useMemo<H3SequenceShape>(
    () => ({
      keyframeCount: keyframeItems.filter((item) => item.status === "ready" || item.status === "uploading").length,
      references: sequenceReferences(referenceSummary, referenceSlots, transformerRole, isH3Reference),
    }),
    [keyframeItems, referenceSummary, referenceSlots, transformerRole, isH3Reference],
  );
  const form = useGenerationForm(config, prompt, {
    nativeBridge,
    controlLora,
    setControlLora,
    controlLoraNames,
    nag,
    acceleration,
    dynamicPrompts,
    sageAvailable,
    engineFamily,
    weightClass,
    quantClass: transformerQuantClass,
    constraints,
    referenceVideoUnavailable: sectionsUnavailable?.referenceVideo,
    sequenceShape,
  });
  // 台帳 §1-114: what the latest `prefillMaterial` seed decided about the size
  // (`deriveGenerationParams`'s notes), shown in the IC-LoRA block. Empty until
  // a right-click arrives.
  const [resolutionNotes, setResolutionNotes] = useState<string[] | undefined>(undefined);
  // Right-click redesign W2: counters the `prefillMaterial` handler bumps to
  // open the IC-LoRA (#2) / A2V (#7) accordion where the material landed.
  const [icLoraOpenSignal, setIcLoraOpenSignal] = useState(0);
  const [a2vOpenSignal, setA2vOpenSignal] = useState(0);
  useReferenceA2vSync(reference, form.sourceAudio, liveReferenceRules !== null);
  const [referenceOpenSignal, setReferenceOpenSignal] = useState(0);
  // §1-107: the `references` body and its upload gate.
  const referenceBody = useMemo(
    () => buildReferenceBody(referenceSummary, referenceSlots, transformerRole, isH3Reference),
    [referenceSummary, referenceSlots, transformerRole, isH3Reference],
  );
  // §1-117: "Audio to video" checked (Enable on) is the declared slot. Until
  // its audio is adopted into `form.sourceAudio` (by `useReferenceA2vSync`,
  // one render after the card turns ready) Generate stops: an upload in flight
  // is `referenceCardUploading`; anything else (empty / failed / not adopted
  // yet) is `referenceA2vAudioMissing` — so no plain T2V slips out between.
  const referenceA2vDeclared = declaredA2vSlot(reference.state);
  const referenceA2vSlot =
    referenceA2vDeclared !== null ? reference.state.slots.audio[referenceA2vDeclared - 1] : undefined;
  const referenceA2vAdopted =
    form.sourceAudio.state.status === "ready" &&
    referenceA2vSlot?.id != null &&
    form.sourceAudio.state.id === referenceA2vSlot.id;
  const referenceA2vAudioMissing =
    isH3Reference && referenceA2vDeclared !== null && referenceA2vSlot?.status !== "uploading" && !referenceA2vAdopted;
  const referenceCardUploading = referenceSendUploading(
    referenceSummary,
    referenceSlots,
    transformerRole,
    isH3Reference,
  );
  const referenceNoticeCodes = isH3Reference
    ? referenceNotices({
        role: transformerRole,
        enabled: reference.state.enabled,
        a2vActive: referenceA2vDeclared !== null,
        usedCount: countUsedReferences(referenceSummary),
      })
    : [];
  const appendReferenceTagToPrompt = useCallback(
    (tag: string) => onPromptChange?.((prev) => appendReferenceTag(prev, tag)),
    [onPromptChange],
  );
  // 裁定 113: Spark-H3's two notes under Generate. The sequence estimate is the
  // comfort marker's: the form's size and frame count with its composition
  // (`sequenceShape`).
  const sparkH3StepsNote = sparkH3StepsTooFew(acceleration, form.values.sampling, form.fixedSampling);
  const sparkH3ShortNote = sparkH3VideoTooShort(acceleration, [
    h3SequenceRows(
      { width: form.values.width, height: form.values.height, ...sequenceShape },
      form.values.numFrames,
    ),
  ]);

  // §6-2: replace the `prefillMaterial` receipt with the missing-material note
  // if the material's upload failed. The handler records what it attached
  // (`materialWatch`); this watches only that slot / card and stops at its first
  // terminal state, so a later manual re-pick that errors never re-triggers it.
  // A keyframe is watched by its own card id (the replaced frame-0 card) or as
  // the one new card of an append — never as `items[0]`, which another card
  // can occupy.
  const [materialWatch, setMaterialWatch] = useState<MaterialWatch | null>(null);
  const watchedStatus = (() => {
    if (materialWatch === null) return undefined;
    if (materialWatch.kind === "referenceVideo") return form.referenceVideo.state.status;
    if (materialWatch.kind === "sourceAudio") return form.sourceAudio.state.status;
    const watch = materialWatch;
    const card =
      "cardId" in watch
        ? keyframes.items.find((item) => item.id === watch.cardId)
        : keyframes.items.find((item) => !watch.beforeIds.has(item.id));
    return card?.status;
  })();
  useEffect(() => {
    if (watchedStatus === "error") {
      showNote("warning", strings.notes.sourceFileMissing);
      setMaterialWatch(null);
    } else if (watchedStatus === "ready" || watchedStatus === "idle" || watchedStatus === "empty") {
      // "idle"/"empty": the user cleared the slot / card — stop watching, so a
      // later manual pick that fails is not reported as the right-click's.
      setMaterialWatch(null);
    }
  }, [watchedStatus, showNote, strings]);

  // I9 §3-6 (#10): 📷 imageFromCurrentFrame keeps the panel state (D3: no
  // remount), so AppShell can't hand it a `pendingIntent`. It instead dispatches
  // a live command to this always-mounted screen. On receipt we capture the
  // current timeline frame into KEYFRAMES at frame 0 — the SAME semantics as
  // the KEYFRAMES panel's own new-card 📸 button — with one collision fix
  // (W6, owner-confirmed spec):
  //
  //   • a frame-0 card already exists → REPLACE its image in place via
  //     `keyframes.captureIntoCard(existing.id)` (card count unchanged,
  //     frameIdx/strength preserved). This is the fix: the old code always
  //     called `addFromCapture(0)`, which APPENDED a second frame-0 card on
  //     top of the existing one whenever one was already there — a visible
  //     0-position collision that nothing auto-resolved.
  //   • no frame-0 card, under the cap → append a new one via
  //     `addFromCapture(0)`, exactly as before.
  //   • no frame-0 card, at the cap → `addFromCapture` would no-op, so the
  //     cap is checked up front and reported as a failure inline. The cap
  //     check only applies to this append path — the replace path above never
  //     grows the item count, so it proceeds even when the panel is full.
  //
  // Both `addFromCapture` and `captureIntoCard` swallow their own errors into
  // the target card's `"error"` status (neither throws), so the outcome can't
  // be read right after the await — the error setState hasn't committed yet.
  // Instead the handler records what to watch for in `capturePendingRef`
  // (the pre-capture card ids for the append path, or the target card's own
  // id for the replace path) and a status-watch effect (below) reports the
  // receipt/failure note once the relevant card reaches a terminal status
  // (`ready`/`error`) — the same watch pattern `prefillMaterial` uses. Refs
  // keep the subscription itself stable (subscribe once on mount) while
  // reading the latest keyframes/showNote/strings at dispatch time.
  const keyframesRef = useRef(keyframes);
  keyframesRef.current = keyframes;
  const showNoteRef = useRef(showNote);
  showNoteRef.current = showNote;
  const stringsRef = useRef(strings);
  stringsRef.current = strings;
  // §1-107: the Reference slots, read at dispatch time like keyframesRef.
  const referenceRef = useRef(reference);
  referenceRef.current = reference;
  // W8 (#9/#10 setDuration): the live-command subscription is created once, so
  // reach the current `form.setNumFrames` through a ref (mirrors keyframesRef)
  // rather than closing over the mount-time closure's stale setter.
  const setNumFramesRef = useRef(form.setNumFrames);
  setNumFramesRef.current = form.setNumFrames;
  // I11 §3-4 #5: the "Add keyframe" button's landing/cap semantics
  // (keyframeGrid) depend on the live DURATION and the base model's keyframe
  // grid (`constraints.keyframeGrid`). The subscription below is created once,
  // so read these through a ref updated on every render (mirroring
  // keyframesRef) rather than closing over stale values.
  const keyframeAddCtxRef = useRef({ numFrames: 0, multiple: 0, offset: 0 });
  keyframeAddCtxRef.current = {
    numFrames: form.values.numFrames,
    multiple: (constraints ?? LTX_GENERATION_CONSTRAINTS).keyframeGrid.step,
    offset: (constraints ?? LTX_GENERATION_CONSTRAINTS).keyframeGrid.offset,
  };
  // 台帳 §1-114 (#2/#4/#7 `prefillMaterial`): everything the handler reads at
  // dispatch time, refreshed every render like the refs above — `form.setWidth`
  // and friends are rebuilt whenever the size grid changes, and the policies /
  // base-model inputs must be the ones in force when the right-click arrives.
  const prefillCtx = {
    form,
    keyframes,
    sizePolicy,
    fpsPolicy,
    config,
    constraints,
    engineFamily,
    acceleration,
    sageAvailable,
    weightClass,
    quantClass: transformerQuantClass,
    nativeBridge,
    toasts,
  };
  const prefillCtxRef = useRef(prefillCtx);
  prefillCtxRef.current = prefillCtx;
  // One number per `prefillMaterial`, so a `project` overwrite whose
  // `getEditInfo` answers after a newer right-click is dropped.
  const prefillSeqRef = useRef(0);
  // The DURATION shrink guard (declared further down), read at dispatch time:
  // a right-click's DURATION goes through the same live-apply + confirm-before-
  // deleting-stranded-keyframes path as a hand edit of the Frames field
  // (committed with `origin: "prefill"` so the modal asks about the automatic
  // frame-count adjustment rather than "shorten the duration?").
  const shrinkGuardRef = useRef<{
    onDurationChange: (value: number, snap: boolean) => void;
    onDurationCommit: (value: number, snap: boolean, origin?: "prefill") => void;
  } | null>(null);
  // W6: the append path (new frame-0 card, or #11's tail card) is watched by
  // `beforeIds` diff (the card that wasn't there before); the replace path
  // (an existing frame-0 card whose image gets swapped via `captureIntoCard`)
  // never changes the id set, so it's watched by `cardId` — the target
  // card's own status transition — instead.
  const capturePendingRef = useRef<{ beforeIds: Set<string> } | { cardId: string } | null>(null);
  // I11 §3-4 #5: the #5 append's own pending card, watched below for its
  // receipt/missing-material note (same pattern as capturePendingRef for #10).
  const appendPendingRef = useRef<{ beforeIds: Set<string>; fileName: string } | null>(null);
  useEffect(() => {
    // 台帳 §1-114: a Single-bound material right-click (#2 reference video, #4
    // image-to-video, #7 audio-to-video) arrives LIVE — Create is never
    // remounted, so the prompt, the settings and every other slot survive.
    // In order: (1) resolve the seed with the panel's current values, (2) apply
    // it, (3) run the `project` overwrite if either axis asks for it, (4) attach
    // the material, (5) note + failure watch, (6) open the accordion it went in.
    const runPrefillMaterial = (command: Extract<CreateLiveCommand, { type: "prefillMaterial" }>) => {
      const ctx = prefillCtxRef.current;
      const { form: liveForm, keyframes: kf } = ctx;
      const showNoteNow = showNoteRef.current;
      const notes = stringsRef.current.notes;
      const { intent, selection } = command;
      prefillSeqRef.current += 1;
      const seq = prefillSeqRef.current;
      // DURATION from a right-click: the Frames field's own edit pair (apply
      // live, then raise the shrink modal if a keyframe would be stranded).
      // `"prefill"` words that modal as the right-click's automatic frame-count
      // adjustment; the material is attached whatever the answer (cancel only
      // restores Frames).
      const applyNumFrames = (value: number) => {
        const guard = shrinkGuardRef.current;
        if (!guard) {
          prefillCtxRef.current.form.setNumFrames(value);
          return;
        }
        guard.onDurationChange(value, true);
        guard.onDurationCommit(value, true, "prefill");
      };

      // (1) The same pure function (and the same inputs) `AppShell` sizes the
      // provisional with, so the ribbon and the form agree (R-4).
      const panel = {
        width: liveForm.values.width,
        height: liveForm.values.height,
        frameRate: liveForm.values.frameRate,
      };
      const seed = resolvePrefillSeed({
        intent,
        selection,
        config: ctx.config,
        sizePolicy: ctx.sizePolicy,
        fpsPolicy: ctx.fpsPolicy,
        panel,
        engineFamily: ctx.engineFamily,
        acceleration: ctx.acceleration,
        sageAvailable: ctx.sageAvailable,
        weightClass: ctx.weightClass,
        quantClass: ctx.quantClass,
        constraints: ctx.constraints,
      });

      // (2) Apply it. `derived` is already on the intent's grid (128 for #2),
      // which the current grid's setters leave unchanged.
      liveForm.setWidth(seed.derived.width);
      liveForm.setHeight(seed.derived.height);
      if (seed.frameRate !== undefined) liveForm.setFrameRate(seed.frameRate);
      if (seed.numFrames !== undefined) applyNumFrames(seed.numFrames);
      setResolutionNotes(seed.derived.notes);
      // 台帳§3-71/§3-72: tell the user when the project's (or the material's)
      // frame rate had to be rounded — the value they get is not their
      // project's. The `project` overwrite below stays silent (it would only
      // repeat this very seed).
      const snappedFrom = seed.frameRateSnappedFrom;
      if (snappedFrom !== undefined && seed.frameRate !== undefined) {
        ctx.toasts.push({
          kind: "warning",
          message: stringsRef.current.prefill.fpsSnappedToast(formatFps(snappedFrom), seed.frameRate),
        });
      }

      // (3) The `project` policy on either axis.
      if (ctx.sizePolicy === "project" || ctx.fpsPolicy === "project") {
        void applyProjectOverwrite({
          bridge: ctx.nativeBridge ?? defaultBridge,
          intent,
          selection,
          sizePolicy: ctx.sizePolicy,
          fpsPolicy: ctx.fpsPolicy,
          config: ctx.config,
          constraints: ctx.constraints,
          engineFamily: ctx.engineFamily,
          acceleration: ctx.acceleration,
          sageAvailable: ctx.sageAvailable,
          weightClass: ctx.weightClass,
          quantClass: ctx.quantClass,
          seeded: {
            width: seed.derived.width,
            height: seed.derived.height,
            frameRate: seed.frameRate ?? panel.frameRate,
          },
          getSetters: () => ({ ...prefillCtxRef.current.form, setNumFrames: applyNumFrames }),
          isCurrent: () => prefillSeqRef.current === seq,
        });
      }

      // (4)–(6) Attach the material.
      const item = selection.selected[0];
      if (intent === "audio-to-video") {
        // §3-4 #7 (台帳 §1-113): the selected audio OR video object's own sound
        // over its ribbon range is rendered to a wav in SOLO mode
        // (`timeline/extractObjectAudio.ts`) and fed into the source-audio slot.
        if (!item) {
          showNoteNow("warning", notes.sourceFileMissing);
          return;
        }
        setA2vOpenSignal((n) => n + 1);
        void (async () => {
          showNoteRef.current("info", stringsRef.current.notes.extractingObjectAudio);
          try {
            const { filePath, fileName } = await extractObjectAudio(
              prefillCtxRef.current.nativeBridge ?? defaultBridge,
              item,
            );
            // Success: the wav goes into the source-audio slot (wav output means
            // the form's Frames auto-adjust fires); the watch downgrades to the
            // missing-material note if the (temp-file) upload itself fails.
            showNoteRef.current("info", stringsRef.current.notes.loadedObjectAudio);
            // A newer right-click owns the failure watch.
            if (prefillSeqRef.current === seq) setMaterialWatch({ kind: "sourceAudio" });
            void prefillCtxRef.current.form.attachSourceAudioByPath(filePath, fileName);
          } catch (err) {
            showNoteRef.current("warning", extractAudioFailureNote(err, stringsRef.current.notes));
          }
        })();
        return;
      }

      const filePath = item?.filePath ?? null;
      if (!filePath) {
        // §6-2: the path couldn't even be resolved (object without a backing file).
        showNoteNow("warning", notes.sourceFileMissing);
        return;
      }
      const fileName = fileNameFromPath(filePath);
      if (intent === "reference-video") {
        // #2: video → IC-LoRA reference slot, trimmed to the ribbon's own range
        // (§1-6 拡張, the same conservative decision #1 uses; `trimQuery` is
        // `undefined` for every no-trim decision, so an untrimmed upload's
        // request params stay byte-identical). The form re-snaps width/height
        // to 128 once the upload id turns non-null — `uploadPath` clears the id
        // first, so a replacement re-snaps too.
        showNoteNow("info", notes.loadedFromRightClick(fileName));
        setMaterialWatch({ kind: "referenceVideo" });
        void liveForm.referenceVideo.uploadPath(filePath, fileName, trimQuery(decideSourceTrim(item, selection)));
        setIcLoraOpenSignal((n) => n + 1);
        return;
      }
      // #4: image → the frame-0 keyframe (the mode badge becomes I2V). An
      // existing frame-0 card has its image replaced in place (frameIdx and
      // strength kept, owner ruling 2026-10-31); otherwise a card is added at 0
      // under the same cap the "Add keyframe" button and #5 obey.
      const existingAtZero = kf.items.find((card) => card.frameIdx === 0);
      if (existingAtZero) {
        showNoteNow("info", notes.loadedFromRightClick(fileName));
        setMaterialWatch({ kind: "keyframe", cardId: existingAtZero.id });
        void kf.replaceFile(existingAtZero.id, filePath, fileName);
        return;
      }
      // The cap is measured against the DURATION this right-click just seeded.
      const { numFrames: liveNumFrames, multiple, offset } = keyframeAddCtxRef.current;
      const numFrames = seed.numFrames ?? liveNumFrames;
      if (kf.items.length >= Math.min(kf.maxItems, placeableSlotCount(numFrames, multiple, offset))) {
        showNoteNow("warning", notes.keyframeLimitReached);
        return;
      }
      showNoteNow("info", notes.loadedFromRightClick(fileName));
      setMaterialWatch({ kind: "keyframe", beforeIds: new Set(kf.items.map((card) => card.id)) });
      void kf.addFromPath(filePath, fileName, 0);
    };

    return subscribeCreateCommands((command) => {
      if (command.type === "prefillMaterial") {
        runPrefillMaterial(command);
        return;
      }
      if (command.type === "captureFrameToKeyframe") {
        const kf = keyframesRef.current;
        const existingAtZero = kf.items.find((item) => item.frameIdx === 0);
        if (existingAtZero) {
          // W6 bugfix: a frame-0 card is already there — replace its image in
          // place instead of appending a second frame-0 card on top of it (the
          // collision the old always-append code produced). Card count is
          // unchanged, so the cap below doesn't apply to this path.
          capturePendingRef.current = { cardId: existingAtZero.id };
          void kf.captureIntoCard(existingAtZero.id);
          return;
        }
        if (!kf.canAdd) {
          // At the keyframe cap: addFromCapture would no-op (no card added), so
          // report the failure here — nothing was captured.
          showNoteRef.current("warning", stringsRef.current.notes.captureFrameFailed);
          return;
        }
        capturePendingRef.current = { beforeIds: new Set(kf.items.map((item) => item.id)) };
        void kf.addFromCapture(0);
        return;
      }
      if (command.type === "addCaptureAsKeyframe") {
        // W5 #11: the capture twin of #10, but the captured frame lands at the
        // TAIL grid slot (the "Add keyframe" button's landing) instead of frame
        // 0. Same landing + cap semantics as #5's `addImageKeyframe` branch
        // below (nextAddPosition / effectiveMax), just fed by a capture rather
        // than a resolved file path. Reuses `capturePendingRef` so the #10
        // capture status-watch reports its receipt/failure note (capture-based:
        // the fileName is only known once the round trip completes).
        const kf = keyframesRef.current;
        const { numFrames, multiple, offset } = keyframeAddCtxRef.current;
        const occupied = new Set(kf.items.map((item) => item.frameIdx));
        const effectiveMax = Math.min(kf.maxItems, placeableSlotCount(numFrames, multiple, offset));
        const nextPos = nextAddPosition(occupied, numFrames, multiple, offset);
        if (kf.items.length >= effectiveMax || nextPos === null) {
          showNoteRef.current("warning", stringsRef.current.notes.keyframeLimitReached);
          return;
        }
        capturePendingRef.current = { beforeIds: new Set(kf.items.map((item) => item.id)) };
        void kf.addFromCapture(nextPos);
        return;
      }
      if (command.type === "addImageKeyframe") {
        // I11 §3-4 #5: append the right-clicked image to KEYFRAMES WITHOUT
        // remounting Create (the form/existing cards survive). AppShell already
        // decided the provisional (system A / none) from the pre-append count;
        // here we only add the card.
        const kf = keyframesRef.current;
        // §6-2: native couldn't resolve the object's backing file — surface the
        // shared missing-material note, mirroring #4's `!filePath` branch.
        if (!command.filePath) {
          showNoteRef.current("warning", stringsRef.current.notes.sourceFileMissing);
          return;
        }
        // Match the "Add keyframe" button's landing + cap semantics exactly
        // (KeyframesPanel): empty → frame 0; existing cards → the tail slot
        // `nextAddPosition` picks; blocked when the item cap is hit OR there is
        // no free grid slot left (atCapacity || noRoom → the button is disabled).
        const { numFrames, multiple, offset } = keyframeAddCtxRef.current;
        const occupied = new Set(kf.items.map((item) => item.frameIdx));
        const effectiveMax = Math.min(kf.maxItems, placeableSlotCount(numFrames, multiple, offset));
        const nextPos = nextAddPosition(occupied, numFrames, multiple, offset);
        if (kf.items.length >= effectiveMax || nextPos === null) {
          showNoteRef.current("warning", stringsRef.current.notes.keyframeLimitReached);
          return;
        }
        appendPendingRef.current = {
          beforeIds: new Set(kf.items.map((item) => item.id)),
          fileName: command.fileName,
        };
        void kf.addFromPath(command.filePath, command.fileName, nextPos);
        return;
      }
      if (command.type === "addReferenceVideo" || command.type === "addReferenceAudio") {
        // §1-107 (#2/#7 on MiniMax H3): the right-clicked video/audio goes into
        // the first free card of its Reference row WITHOUT remounting Create.
        // Enable is deliberately left as it is (owner ruling 14); the
        // accordion is only opened so the user sees where the file went.
        if (!command.filePath) {
          showNoteRef.current("warning", stringsRef.current.notes.sourceFileMissing);
          return;
        }
        const kind: ReferenceKind = command.type === "addReferenceVideo" ? "video" : "audio";
        const opts: ReferenceAttachOptions = {};
        if (command.type === "addReferenceVideo") {
          if (command.trimQuery) opts.query = command.trimQuery;
          if (command.durationSec !== undefined) opts.durationSec = command.durationSec;
        }
        const slot = referenceRef.current.attachToFirstEmpty(kind, command.filePath, command.fileName, opts);
        if (slot === null) {
          const kindLabel = stringsRef.current.single.reference.rowTitle[kind];
          showNoteRef.current("warning", stringsRef.current.notes.referenceSlotsFull(kindLabel));
          return;
        }
        showNoteRef.current(
          "info",
          kind === "audio"
            ? stringsRef.current.notes.loadedObjectAudio
            : stringsRef.current.notes.loadedFromRightClick(command.fileName),
        );
        setReferenceOpenSignal((n) => n + 1);
        return;
      }
      if (command.type === "setDuration") {
        // W8 (#9/#10): live-set DURATION only — no other form value is touched
        // (prompt / width / height / keyframes all survive). `setNumFrames`
        // re-snaps onto the frame grid in force and clamps into range, so an already-valid
        // ceiling passes through unchanged.
        setNumFramesRef.current(command.numFrames);
        return;
      }
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps -- subscribe once; refs carry live values
  }, []);

  // I11 §3-4 #5: report the append's outcome once the newly-added card settles
  // (receipt on "ready", §6-2 missing-material on "error") — the #10 watch's
  // twin for the live keyframe append.
  useEffect(() => {
    const pending = appendPendingRef.current;
    if (!pending) return;
    const added = keyframes.items.find((item) => !pending.beforeIds.has(item.id));
    if (!added) return; // card not appended yet
    if (added.status === "ready") {
      appendPendingRef.current = null;
      showNote("info", strings.notes.appendedImageToKeyframe(pending.fileName));
    } else if (added.status === "error") {
      appendPendingRef.current = null;
      showNote("warning", strings.notes.sourceFileMissing);
    }
    // "uploading"/"empty": keep waiting for the terminal status.
  }, [keyframes.items, showNote, strings]);

  // Report the #10 capture's outcome once the relevant card settles — either
  // the newly-appended card (`beforeIds` diff) or, for a W6 replace, the
  // existing frame-0 card itself (`cardId`, watched for its own status
  // transition since no id is added/removed in that path).
  useEffect(() => {
    const pending = capturePendingRef.current;
    if (!pending) return;
    const target =
      "cardId" in pending
        ? keyframes.items.find((item) => item.id === pending.cardId)
        : keyframes.items.find((item) => !pending.beforeIds.has(item.id));
    if (!target) return; // card not appended (or replace target gone) yet
    if (target.status === "ready") {
      capturePendingRef.current = null;
      showNote("info", strings.notes.capturedFrameToKeyframe);
    } else if (target.status === "error") {
      capturePendingRef.current = null;
      showNote("warning", strings.notes.captureFrameFailed);
    }
    // "uploading"/"empty": keep waiting for the terminal status.
  }, [keyframes.items, showNote, strings]);

  // I4: keep the bind-time snapshot current for `onSubmitted` above. `frameRate`
  // is the generation fps native uses to convert the placeholder length; the
  // prompt head is the confirmed stage-2 display text, prefixed with
  // "Generating: " (spec §5-5 段階2 — passed explicitly so native's default
  // ⏳生成中 prefix is never used).
  bindInfoRef.current = {
    numFrames: form.values.numFrames,
    genFps: form.values.frameRate,
    displayText: prompt.trim().slice(0, 20) || "(t2v)",
    textPrefix: strings.provisional.generatingPrefix,
  };

  // D3: publish the live DURATION/FPS so `AppShell`'s ✨ reservation — which no
  // longer remounts Create — sizes its provisional placeholder to the current
  // form rather than the config default. Cheap effect keyed only on the two
  // scalars, so it never adds a render.
  useEffect(() => {
    publishFormValues({
      numFrames: form.values.numFrames,
      frameRate: form.values.frameRate,
      // W8: width/height are the resolution AppShell resolves the #9/#10
      // comfort-ceiling DURATION from before dispatching `setDuration`.
      width: form.values.width,
      height: form.values.height,
    });
  }, [form.values.numFrames, form.values.frameRate, form.values.width, form.values.height]);

  // I11 §3-4 #5: publish the live keyframe count so `AppShell.handleRoute` can
  // branch #5 (addImageKeyframe) at append time — placement A only when this
  // append becomes the 1st keyframe (count 0), else no provisional (§5-9).
  // Keyed only on the length, so an unrelated card edit never re-publishes.
  useEffect(() => {
    publishKeyframeCount(keyframes.items.length);
  }, [keyframes.items.length]);

  const frameIdxMultiple = (constraints ?? LTX_GENERATION_CONSTRAINTS).keyframeGrid.step;
  const gridOffset = (constraints ?? LTX_GENERATION_CONSTRAINTS).keyframeGrid.offset;

  // Keyframe timeline rework (2026-07-18): a DURATION shrink (or a preset that
  // carries a shorter num_frames) can strand a keyframe past the placeable
  // grid. The guard live-applies the duration as before but raises a
  // confirmation modal before deleting the now-out-of-range keyframes.
  const shrinkGuard = useDurationShrinkGuard({
    numFrames: form.values.numFrames,
    setNumFrames: form.setNumFrames,
    applyPreset: form.applyPreset,
    getPresetNumFrames: (name) => {
      const preset = config.generation_presets[name];
      // Mirror exactly what `applyPreset(name)` would set: the preset's
      // num_frames run through the same snap/clamp the form uses.
      return preset
        ? snapNumFrames(preset.num_frames, form.limits.minNumFrames, form.limits.maxNumFrames, form.frameGrid)
        : null;
    },
    items: keyframes.items,
    removeKeyframe: keyframes.remove,
    multiple: frameIdxMultiple,
    offset: gridOffset,
  });
  shrinkGuardRef.current = shrinkGuard;

  // Final防壁 for out-of-range keyframes: the shrink guard covers deliberate
  // duration/preset edits, but a range-key nudge on the timeline, a click
  // before a field's blur commits, or an async race can still leave a pin
  // past the grid. Checked against ALL items (any status), so an "empty" or
  // still-"uploading" stranded pin blocks Generate just the same.
  const overflowKeyframes = findOverflowFrameIdxs(keyframes.items, form.values.numFrames, frameIdxMultiple, gridOffset);
  const hasOverflowKeyframes = overflowKeyframes.length > 0;

  // MJ-1: the form is only frozen while a submit is in flight; an occupied
  // server (`serverBusy` — a running job, or a model load) leaves the form
  // editable and blocks the Generate button alone. (This applies only while no
  // Repeat count run is active — while a run has remaining sends, the button is
  // an always-enabled Stop, and the automatic resend does not wait for
  // serverBusy: a 409 ends the run instead.)
  const submitting = submitState.phase === "submitting";
  const serverBusy = jobsCtx.serverBusy;

  // Group3 item11: an attached source audio switches submission to
  // `POST /generate/chain` (the distilled A2V fast path), carrying Create's
  // I2V keyframes on the single clip — unless the loaded base model takes the
  // source audio on `/generate` itself (it publishes
  // `constraints.source_audio`: MiniMax H3), where A2V is the usual
  // `/generate` body plus `source_audio`. Otherwise this is the usual T2V/I2V
  // `/generate` call. §1-80: assembled in one function so the submission and
  // the Repeat count settings fingerprint (Strength included) come from the
  // very same values.
  const { isA2v, buildA2vRequest, toGenerateRequest, singleSourceAudio, sourceAudioStrength } = form;
  const a2vOnGenerate = isA2v && singleSourceAudio !== null;
  const sourceAudioId = form.sourceAudio.state.id;
  const conditioningImages = keyframes.conditioningImages;
  // A base model without keyframe strength (`keyframe_strength`) refuses any
  // value, so the key is left out of every image (its strength row is hidden).
  const strengthOmitted = sectionsUnavailable?.keyframeStrength ?? false;
  const buildSubmission = useCallback(():
    | { kind: "chain"; body: GenerateChainRequest }
    | { kind: "generate"; body: GenerateRequest } => {
    if (isA2v && !a2vOnGenerate) return { kind: "chain", body: buildA2vRequest(conditioningImages) };
    const built = toGenerateRequest();
    // 台帳 §1-104: likewise a base model whose LoRAs have one strength only
    // gets no `audio_strength` (each chip's audio toggle is hidden).
    const request =
      loraAudioHidden && built.loras ? { ...built, loras: omitLoraAudioStrength(built.loras) } : built;
    const images = strengthOmitted ? omitStrength(conditioningImages) : conditioningImages;
    const withImages = images.length > 0 ? { ...request, conditioning_images: images } : request;
    // §1-107: the Reference cards (empty off H3 and on FL2VA).
    const withReferences = referenceBody.length > 0 ? { ...withImages, references: referenceBody } : withImages;
    return {
      kind: "generate",
      body:
        a2vOnGenerate && sourceAudioId
          ? { ...withReferences, source_audio: { audio_id: sourceAudioId, strength: sourceAudioStrength } }
          : withReferences,
    };
  }, [
    isA2v,
    a2vOnGenerate,
    sourceAudioId,
    sourceAudioStrength,
    buildA2vRequest,
    toGenerateRequest,
    conditioningImages,
    strengthOmitted,
    loraAudioHidden,
    referenceBody,
  ]);
  const getSubmissionFingerprint = useCallback(() => submissionFingerprint(buildSubmission()), [buildSubmission]);

  const handleGenerate = () => {
    const submission = buildSubmission();
    if (submission.kind === "chain") {
      submitChain(submission.body);
      return;
    }
    submit(submission.body);
  };

  // Group3 item11: `useGenerationForm` never touches the toast system (keeps it
  // usable from a plain `renderHook`) — it just bumps
  // `audioFramesAdjustedEvent.id` once per wav attach it could auto-adjust
  // `numFrames` from. This effect turns that into a visible toast, keyed on
  // `id` (ported from `ChainedScreen`).
  const lastToastedAudioEventId = useRef<number | null>(null);
  useEffect(() => {
    const event = form.audioFramesAdjustedEvent;
    if (!event || lastToastedAudioEventId.current === event.id) return;
    lastToastedAudioEventId.current = event.id;
    toasts.push({ kind: "success", message: strings.single.sourceAudio.framesAdjustedToast(event.frames, event.durationSec) });
  }, [form.audioFramesAdjustedEvent, strings, toasts]);

  // The Generate button's own disabled/label logic (`.generation-column`,
  // above the ledger). `serverBusy` blocks only this button (label
  // `busyButton`); everything else is a genuine "can't submit yet" guard.
  // (This applies only while no Repeat count run is active — while a run has
  // remaining sends, the button is an always-enabled Stop, and the automatic
  // resend does not wait for serverBusy: a 409 ends the run instead.)
  // The reference-video slot's upload state, ignored while the
  // loaded base model closes the reference video (`useGenerationForm`'s
  // `referenceVideoUnavailable` folds the rest of it).
  const referenceUploading = form.referenceVideo.state.status === "uploading";
  const referenceClosed = sectionsUnavailable?.referenceVideo ?? false;
  const generateDisabled =
    submitting ||
    serverBusy ||
    !form.isValid ||
    keyframes.isUploading ||
    // A source-audio upload still in flight must block submit — until it
    // resolves, `isA2v` is false and the request would wrongly go out as a
    // plain T2V/I2V.
    form.sourceAudio.state.status === "uploading" ||
    // Y1: a reference-video upload still in flight must block submit too. Since
    // 案A made `isICLora` fully dynamic off the live id, a routed #2 whose
    // reference video is still uploading has `isICLora === false` (id null), so
    // the `isICLora && !ready` gate below no longer covers this window — without
    // this the form would submit a reference-less plain T2V. Mirrors the
    // source-audio uploading gate directly above.
    // Not while the reference video is closed — the form then
    // reads it as absent, so an upload into the hidden slot must not block.
    (referenceUploading && !referenceClosed) ||
    // IC-LoRA requires a reference video before it can submit
    // (`reference_video_id` is mandatory for that flow).
    (form.isICLora && form.referenceVideo.state.status !== "ready") ||
    // §1-107: a Reference card that will be sent is still uploading (like a
    // keyframe upload; cards that are not sent never block).
    referenceCardUploading ||
    // §1-117: "Audio to video" checked with no audio in its card.
    referenceA2vAudioMissing ||
    // Keyframe timeline rework: an out-of-range keyframe blocks submit until
    // the user resolves it (moves/removes the pin or lengthens the duration).
    hasOverflowKeyframes;
  const generateLabel = submitting
    ? strings.single.generatingButton
    : serverBusy
      ? strings.single.busyButton
      : strings.single.generateButton;

  // W7: the imperative "why is Generate disabled?" note shown right under the
  // button. Composes the hook's own `validityReasons` with the four screen-level
  // gates that also feed `generateDisabled` above (each condition here is the
  // SAME one used there): keyframe/audio uploads in flight, an IC-LoRA route
  // whose reference video isn't ready yet, and an out-of-range keyframe.
  // `submitting`/`serverBusy` are deliberately NOT reasons — the button's own
  // label already changes for those. `overflowKeyframes` reuses the keyframe
  // out-of-range copy (its old standalone banner below is removed, folded here).
  const generateReasonCodes: string[] = [
    ...form.validityReasons,
    ...(keyframes.isUploading ? ["keyframeUploading"] : []),
    ...(form.sourceAudio.state.status === "uploading" ? ["audioUploading"] : []),
    // Y1: reference-video upload in flight (see the matching `generateDisabled`
    // gate) — the note tells the user to wait rather than leaving Generate
    // disabled with no reason line.
    ...(referenceUploading && !referenceClosed ? ["referenceUploading"] : []),
    ...(form.isICLora && form.referenceVideo.state.status !== "ready" ? ["referenceNotReady"] : []),
    ...(referenceCardUploading ? ["referenceCardUploading"] : []),
    ...(referenceA2vAudioMissing ? ["referenceA2vAudioMissing"] : []),
    ...(hasOverflowKeyframes ? ["overflowKeyframes"] : []),
  ];

  // §1-80 Repeat count driver: once the awaited job completes, send the next
  // run with the panel's values at that moment (same `handleGenerate`).
  const pushToast = toasts.push;
  const onRepeatSettingsChanged = useCallback(
    () => pushToast({ kind: "warning", message: strings.repeatRun.settingsChangedToast }),
    [pushToast, strings],
  );
  useRepeatRunDriver(repeat, {
    jobs: jobsCtx.jobs,
    submitPhase: submitState.phase,
    canSubmit: generateReasonCodes.length === 0,
    getFingerprint: getSubmissionFingerprint,
    send: handleGenerate,
    onSettingsChanged: onRepeatSettingsChanged,
  });
  const repeating = repeat.remaining > 0;
  const generateReasonMessages: Record<string, string> = {
    promptEmpty: strings.single.generateReasons.promptEmpty,
    dimensionsOffGrid: strings.single.generateReasons.dimensionsOffGrid,
    numFramesOffGrid: strings.single.generateReasons.numFramesOffGrid,
    audioTooShort: strings.single.generateReasons.audioTooShort,
    referenceNeedsLoras: strings.single.generateReasons.referenceNeedsLoras,
    // Both share one line — `GenerateReasonsNote` de-dups the duplicate (R2).
    controlNeedsReference: strings.single.generateReasons.attachReferenceVideo,
    referenceNotReady: strings.single.generateReasons.attachReferenceVideo,
    cropInvalid: strings.single.generateReasons.cropInvalid,
    keyframeUploading: strings.single.generateReasons.keyframeUploading,
    audioUploading: strings.single.generateReasons.audioUploading,
    referenceUploading: strings.single.generateReasons.referenceUploading,
    referenceCardUploading: strings.single.generateReasons.referenceCardUploading,
    referenceA2vAudioMissing: strings.single.generateReasons.referenceA2vAudioMissing,
    overflowKeyframes: strings.single.keyframes.outOfRangeGenerateHint,
    // §1-6 拡張 (2026-08-01): a reference-video range cut was requested but the
    // response did not confirm it (old plugin / no ffmpeg), so the stored upload
    // is the WHOLE file — generating would condition on the wrong footage. The
    // hook's own `validityReasons` pushes this code; the line mirrors Chain's
    // `chain.generateReasons.sourceTrimFailed`.
    referenceTrimFailed: strings.single.generateReasons.referenceTrimFailed,
    // NAG (2026-07-28): "non-CFG Negative" enabled with an empty body — the
    // hook's own `validityReasons` already pushes this code (mirrors the
    // backend's 422 for the same combination).
    nagNegativeEmpty: strings.single.generateReasons.nagNegativeEmpty,
  };

  // U4: the batch panel no longer owns width/height/frameRate/seed — it reads
  // them from the Create form (`BatchGenerationValues`). Memoized so the
  // batch hook's callbacks don't rebuild on every unrelated Create re-render.
  const batchGenerationValues = useMemo(
    () => ({
      width: form.values.width,
      height: form.values.height,
      frameRate: form.values.frameRate,
      seed: form.values.seed,
      numFrames: form.values.numFrames,
      // §3-153 出力クロップの継承 (2026-09-16): Batch has no crop field of its
      // own and inherits this one silently, exactly like NAG/Acceleration.
      cropOutput: form.cropOutput,
    }),
    [
      form.values.width,
      form.values.height,
      form.values.frameRate,
      form.values.seed,
      form.values.numFrames,
      form.cropOutput,
    ],
  );
  // §1-126: while the loaded engine takes A2V on `/generate`
  // (`constraints.singleSourceAudio` — MiniMax H3), the batch runs every row
  // on that route with this screen's own rules, omissions, sampling values and
  // A2V Strength. `undefined` on LTX: the batch as before.
  const batchRules = constraints ?? LTX_GENERATION_CONSTRAINTS;
  const batchSampling = form.values.sampling;
  const batchEngine = useMemo(
    () =>
      singleSourceAudio !== null
        ? {
            frameGrid: batchRules.frameGrid,
            minNumFrames: batchRules.minNumFrames,
            maxNumFrames: batchRules.maxNumFrames,
            dimensionMultiple: batchRules.dimensionMultiple,
            omitImageStrength: strengthOmitted,
            omitLoraAudioStrength: loraAudioHidden,
            sampling: batchSampling,
            sourceAudioStrength,
          }
        : undefined,
    [batchRules, singleSourceAudio, strengthOmitted, loraAudioHidden, batchSampling, sourceAudioStrength],
  );

  return (
    <>
      <div className="single-layout">
        <GenerationForm
          form={form}
          keyframes={keyframes}
          frameIdxMultiple={frameIdxMultiple}
          gridOffset={gridOffset}
          onDurationChange={shrinkGuard.onDurationChange}
          onDurationCommit={shrinkGuard.onDurationCommit}
          onApplyPreset={shrinkGuard.onApplyPreset}
          disabled={submitting}
          configFallbackWarning={usingFallback}
          resolutionNotes={resolutionNotes}
          config={config}
          nativeBridge={nativeBridge}
          referenceOpenSignal={icLoraOpenSignal}
          a2vOpenSignal={a2vOpenSignal}
          sectionsUnavailable={sectionsUnavailable}
          sectionsHidden={sectionsHidden}
          singleSourceAudio={form.singleSourceAudio}
          sourceAudioStrength={form.sourceAudioStrength}
          onSourceAudioStrengthChange={form.setSourceAudioStrength}
          reference={
            liveReferenceRules !== null
              ? {
                  api: reference,
                  openSignal: referenceOpenSignal,
                  onAppendTag: appendReferenceTagToPrompt,
                  a2v: {
                    available: form.singleSourceAudio != null,
                    strength: form.sourceAudioStrength,
                    onStrengthChange: form.setSourceAudioStrength,
                    strengthMin: form.singleSourceAudio?.strength.min ?? 0,
                    strengthMax: form.singleSourceAudio?.strength.max ?? 1,
                    strengthStep: form.singleSourceAudio?.strength.step ?? 0.05,
                    tooShortWarning:
                      form.audioPrecheck && !form.audioPrecheck.ok
                        ? strings.single.sourceAudio.tooShortWarning(form.audioPrecheck.requiredSeconds)
                        : null,
                  },
                }
              : undefined
          }
        />
        <div className="generation-column">
          <GenerateButtonBar
            label={repeating ? strings.repeatRun.stopButton(repeat.remaining) : generateLabel}
            disabled={repeating ? false : generateDisabled}
            onGenerate={
              repeating
                ? repeat.stop
                : () => repeat.start({ send: handleGenerate, fingerprint: getSubmissionFingerprint() })
            }
            belowButton={
              <RepeatCountField
                value={repeat.countText}
                onChange={repeat.setCountText}
                onBlur={repeat.commitCountText}
                disabled={repeating}
              />
            }
            hint={form.estimateLabel}
          />
          {/* W7: the out-of-range keyframe hint is now one of these reasons — the
              old standalone `hasOverflowKeyframes` banner was folded in here. */}
          <GenerateReasonsNote reasons={generateReasonCodes} messages={generateReasonMessages} />
          {/* 台帳 §1-104: informational only — deliberately NOT one of
              `generateReasonCodes`, so Generate stays enabled. */}
          {loraUnsupportedNotice && (
            <p className="warning-banner warning-banner-mild" role="status">
              {strings.single.loraUnsupportedNotice}
            </p>
          )}
          {/* §1-107: H3 only, informational like the LoRA note above — one
              paragraph per sentence, never a reason to disable Generate. */}
          {referenceNoticeCodes.map((code) => (
            <p key={code} className="warning-banner warning-banner-mild" role="status">
              {strings.single.reference.notices[code]}
            </p>
          ))}
          {/* 裁定 113: informational like the notes above — never one of
              `generateReasonCodes`. */}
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
      {/* webui-B (batch A2V): a collapsed-by-default section below the main
          single-generation layout — see BatchSection.tsx's doc comment for
          why it reuses this screen's `config`/`prompt` rather than owning
          its own config fetch or a separate prompt box. U4: the batch's
          width/height/frameRate/seed now come from this form's values, and
          `icLoraActive` drives the batch's 128-grid warning. */}
      <BatchSection
        config={config}
        prompt={prompt}
        generationValues={batchGenerationValues}
        icLoraActive={form.isICLora}
        keyframes={keyframes}
        nativeBridge={nativeBridge}
        nag={nag}
        acceleration={acceleration}
        dynamicPrompts={dynamicPrompts}
        /* §1-7 相互ロック 第2段 (2026-07-31): the same job-slot gate the Chain
           screen already hands to Batch i2v-long. */
        serverBusy={serverBusy}
        /* §3-98 P5: the loaded base model's engine cannot chain, so this
           panel's every job would come back 422. */
        unavailable={batchUnavailable}
        engine={batchEngine}
      />
      {shrinkGuard.pendingShrink && (
        <KeyframeShrinkModal
          pendingNumFrames={shrinkGuard.pendingShrink.pendingNumFrames}
          overflowCount={shrinkGuard.pendingShrink.overflowIds.length}
          origin={shrinkGuard.pendingShrink.origin}
          onApply={shrinkGuard.confirmShrink}
          onCancel={shrinkGuard.cancelShrink}
        />
      )}
    </>
  );
}
