import { useEffect, useRef, useState } from "react";
import type { AppConfig } from "../../api/types";
import type { NativeBridge } from "../../bridge";
import { useStrings } from "../../i18n/LanguageContext";
import { formatFps } from "../../jobs/fpsConvert";
import { resolveSequenceRowsBudget } from "../../shell/comfortTable";
import { h3ComfortFrames } from "../../shell/h3SequenceRows";
import type { H3SequenceInput } from "../../shell/h3SequenceRows";
import { useShowNote } from "../../shell/NoteArea";
import { useToasts } from "../../shell/ToastContext";
import { subscribeChainCommands } from "../../timeline/chainLiveCommands";
import type {
  ChainClipImageCommand,
  ChainClipReferenceCommand,
  ChainCommand,
} from "../../timeline/chainLiveCommands";
import { resolvePrefillSeed } from "../../timeline/prefillSeed";
import type { ResolvePrefillSeedArgs } from "../../timeline/prefillSeed";
import {
  getReservationPhase,
  isChainReservation,
  reservePlacement,
} from "../../timeline/provisionalReservation";
import { nextAddPosition, placeableSlotCount } from "../single/keyframeGrid";
import { ceilToMultiple, roundToMultiple } from "../single/paramUtils";
import type { FrameGrid } from "../single/paramUtils";
import { snapClipNumFrames } from "./chainUtils";
import type { ClipKeyframeEntry } from "./ClipKeyframes";
import type { ClipReferenceEntry } from "./ClipReferences";
import type { UseChainFormResult } from "./useChainForm";

/** What the screen last filled in by itself. A value that is neither the
 * default nor this one is the user's own, and is left alone. */
export interface ChainAutoValues {
  size: { width: number; height: number } | null;
  frameRate: number | null;
  /** By clip id. */
  clipFrames: Map<string, number>;
}

/** The inputs of the shared right-click seed that do not depend on the command. */
export type ClipImageSeedInputs = Pick<
  ResolvePrefillSeedArgs,
  "sizePolicy" | "fpsPolicy" | "engineFamily" | "acceleration" | "sageAvailable" | "weightClass" | "quantClass" | "constraints"
>;

export interface ClipCommandsDeps {
  config: AppConfig;
  nativeBridge: NativeBridge;
  form: UseChainFormResult;
  /** Every clip's image cards, by clip id — the rendered registry and its live
   * twin. They differ while a clip's latest cards are still on their way up. */
  entries: Readonly<Record<string, ClipKeyframeEntry>>;
  liveEntries: { readonly current: Readonly<Record<string, ClipKeyframeEntry>> };
  /** Every clip's Reference cards, by clip id. */
  clipReferences: Readonly<Record<string, ClipReferenceEntry>>;
  /** The clip whose references the later clips use, or -1. */
  followIndex: number;
  /** Checks the screen's References box, without which no clip shows its cards. */
  turnOnReferences: () => void;
  autoValues: { readonly current: ChainAutoValues };
  /** What each clip puts on the MiniMax H3 comfort line, in clip order. */
  sequenceInputs: readonly { input: H3SequenceInput }[];
  /** The frames clips 2+ carry over from the previous clip. */
  carriedOverFrames: number;
  keyframeGrid: FrameGrid;
  clipGrid: FrameGrid;
  seedInputs: ClipImageSeedInputs;
  /** The form started from a recorded video's conditions: the first image
   * leaves its size, fps and lengths alone. */
  fromRecipe: boolean;
  /** A submit is in flight, or a question about the clips is open: commands
   * wait. */
  paused: boolean;
}

/** A command whose clip is about to exist, waiting for the clip's cards. */
type Landing = {
  clipId: string;
  /** The clip count, when clips were added for it. */
  grownTo: number | null;
} & (
  | { type: "image"; command: ChainClipImageCommand; position: number; first: boolean }
  | { type: "reference"; command: ChainClipReferenceCommand }
);

/** The size, fps and clip lengths the first image sets, and what it leaves. */
function fitToFirstImage(command: ChainClipImageCommand, deps: ClipCommandsDeps) {
  const { config, form, sequenceInputs, clipGrid, seedInputs } = deps;
  const { common, pristineCommon, limits, sizeMultiple, clipFrameLimits } = form;
  const auto = deps.autoValues.current;
  const isSize = (size: { width: number; height: number } | null) =>
    size !== null && common.width === size.width && common.height === size.height;

  let size: { width: number; height: number } | null = null;
  if (seedInputs.sizePolicy !== "panel" && (isSize(pristineCommon) || isSize(auto.size))) {
    const item = command.selection.selected[0];
    if (seedInputs.sizePolicy === "project" && command.projectSize) {
      size = {
        width: roundToMultiple(command.projectSize.width, sizeMultiple, limits.minWidth, limits.maxWidth),
        height: roundToMultiple(command.projectSize.height, sizeMultiple, limits.minHeight, limits.maxHeight),
      };
    } else if (item && item.mediaWidth > 0 && item.mediaHeight > 0) {
      size = {
        width: ceilToMultiple(item.mediaWidth, sizeMultiple, limits.minWidth, limits.maxWidth),
        height: ceilToMultiple(item.mediaHeight, sizeMultiple, limits.minHeight, limits.maxHeight),
      };
    }
  }
  const { width, height } = size ?? common;

  const fpsIsAuto = common.frameRate === pristineCommon.frameRate || common.frameRate === auto.frameRate;
  // The size is settled above, so the seed is asked for this very size.
  const seed = resolvePrefillSeed({
    ...seedInputs,
    intent: command.intent,
    selection: command.selection,
    config,
    sizePolicy: "panel",
    fpsPolicy: fpsIsAuto ? seedInputs.fpsPolicy : "panel",
    panel: { width, height, frameRate: common.frameRate },
  });

  const budget = resolveSequenceRowsBudget(config.limits, seedInputs.engineFamily, seedInputs.quantClass);
  /** Clip `index`'s comfort ceiling at that size, or `null` when none is served. */
  const comfortFrames = (index: number): number | null => {
    const frames =
      budget === null
        ? seed.numFrames
        : h3ComfortFrames(
            {
              width,
              height,
              keyframeCount: index === command.clipIndex ? 1 : 0,
              references: sequenceInputs[index]?.input.references ?? [],
            },
            budget,
            clipFrameLimits.min,
            clipFrameLimits.max,
          );
    return frames == null ? null : snapClipNumFrames(frames, clipFrameLimits.max, clipGrid, clipFrameLimits.min);
  };
  // An attached long audio has laid the clips out to its own length, and an
  // end source caps the length its quality holds for.
  const lengthIsAuto = (clip: { id: string; numFrames: number }) =>
    !form.hasSourceAudio &&
    !form.hasEndSource &&
    (clip.numFrames === form.defaultClipNumFrames || clip.numFrames === auto.clipFrames.get(clip.id));

  return { size, seed, comfortFrames, lengthIsAuto };
}

type Refusal = "sourceFileMissing" | "startSource" | "reservationBusy" | "keyframeLimitReached";

/** Decides everything about one command from the form as it is, changing
 * nothing — a refused command must not leave an added clip behind. */
function planClipImage(command: ChainClipImageCommand, deps: ClipCommandsDeps) {
  const { config, form, entries, keyframeGrid } = deps;
  const { clips, hasSourceVideo } = form;
  const refuse = (refusal: Refusal) => ({ refusal }) as const;

  if (command.filePath === null) return refuse("sourceFileMissing");
  if (command.clipIndex === 0 && hasSourceVideo) return refuse("startSource");
  const first = !hasSourceVideo && clips.every((clip) => (entries[clip.id]?.items.length ?? 0) === 0);
  if (first && getReservationPhase() === "generating") return refuse("reservationBusy");

  const fit = first && !deps.fromRecipe ? fitToFirstImage(command, deps) : null;
  const last = clips[clips.length - 1];
  const cards = Array.from({ length: Math.max(clips.length, command.clipIndex + 1) }, (_, i) => clips[i] ?? last);
  const autoLengths = new Set<number>();
  const lengths = cards.map((card, i) => {
    const comfort = fit && card && fit.lengthIsAuto(card) ? fit.comfortFrames(i) : null;
    if (comfort !== null) autoLengths.add(i);
    return comfort ?? card?.numFrames ?? form.defaultClipNumFrames;
  });

  const target = clips[command.clipIndex];
  const occupied = new Set((target ? (entries[target.id]?.items ?? []) : []).map((item) => item.frameIdx));
  const count = target ? (entries[target.id]?.items.length ?? 0) : 0;
  const length = lengths[command.clipIndex] ?? form.defaultClipNumFrames;
  const min = command.clipIndex === 0 ? 0 : deps.carriedOverFrames;
  const { step, offset } = keyframeGrid;
  const position = nextAddPosition(occupied, length, step, offset, min);
  const max = Math.min(config.limits.max_conditioning_images, placeableSlotCount(length, step, offset, min));
  if (position === null || count >= max) return refuse("keyframeLimitReached");

  return { refusal: null, first, fit, lengths, autoLengths, position } as const;
}

/**
 * Adds the right-clicked images, references and texts to the chain being built,
 * one command at a time and in order. A command is decided against a settled form
 * (every clip's image cards registered, nothing of the previous command pending),
 * then applied: size/fps/lengths (first image only) and missing clips, and —
 * once the target clip's cards exist — the material and, for the first image,
 * the provisional object.
 */
export function useClipCommands(deps: ClipCommandsDeps): void {
  const { nativeBridge, form, entries, liveEntries, clipReferences, followIndex, autoValues, paused } = deps;
  const strings = useStrings();
  const showNote = useShowNote();
  const toasts = useToasts();
  const [queue, setQueue] = useState<readonly ChainCommand[]>([]);
  const [landing, setLanding] = useState<Landing | null>(null);

  useEffect(() => subscribeChainCommands((command) => setQueue((prev) => [...prev, command])), []);

  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  // Runs after every render: whether the next command may start depends on the
  // whole form, and the check is one array read while the queue is empty.
  // eslint-disable-next-line react-hooks/exhaustive-deps -- every pass takes one command off the queue
  useEffect(() => {
    const command = queue[0];
    if (!command || landing || paused || entries !== liveEntries.current) return;
    setQueue((prev) => prev.slice(1));
    const { clipIndex } = command;
    const grownTo = clipIndex < form.clips.length ? null : clipIndex + 1;

    if (command.type !== "image") {
      if (command.type === "reference") {
        if (command.filePath === null) {
          showNote("warning", strings.notes.sourceFileMissing);
          return;
        }
        if (followIndex >= 0 && clipIndex > followIndex) {
          const { clipLabel, clipReferenceFollow } = strings.chained;
          showNote("warning", `${clipLabel(clipIndex)}: ${clipReferenceFollow.followedNote(followIndex)}`);
          return;
        }
      }
      const lengths = form.clips.map((clip) => clip.numFrames);
      while (lengths.length <= clipIndex) lengths.push(lengths.at(-1) ?? form.defaultClipNumFrames);
      const clipId = form.applyClipLengths(lengths)[clipIndex]!;
      if (command.type === "reference") {
        setLanding({ type: "reference", command, clipId, grownTo });
        return;
      }
      const { text } = command;
      const prompt = form.clips[clipIndex]?.prompt;
      form.setClipPrompt(clipId, prompt ? `${prompt}\n${text}` : text);
      const head = text.length > 20 ? `${text.slice(0, 20)}…` : text;
      showNote("info", strings.notes.addedToClip("text", clipIndex + 1, head, grownTo));
      return;
    }

    const plan = planClipImage(command, deps);
    if (plan.refusal !== null) {
      const message =
        plan.refusal === "startSource"
          ? strings.chained.clipKeyframes.blockedBySourceVideo
          : strings.notes[plan.refusal];
      showNote("warning", message);
      return;
    }

    const { fit, lengths, autoLengths } = plan;
    const auto = autoValues.current;
    if (fit?.size) {
      form.setWidth(fit.size.width);
      form.setHeight(fit.size.height);
      auto.size = fit.size;
    }
    if (fit?.seed.frameRate !== undefined) {
      const { frameRate, frameRateSnappedFrom: from } = fit.seed;
      if (frameRate !== form.common.frameRate) {
        form.setFrameRate(frameRate);
        auto.frameRate = frameRate;
      }
      if (from !== undefined) {
        toasts.push({ kind: "warning", message: strings.prefill.fpsSnappedToast(formatFps(from), frameRate) });
      }
    }
    const ids = form.applyClipLengths(lengths);
    ids.forEach((id, i) => {
      if (autoLengths.has(i)) auto.clipFrames.set(id, lengths[i]!);
    });
    setLanding({
      type: "image",
      command,
      clipId: ids[clipIndex]!,
      position: plan.position,
      first: plan.first,
      grownTo,
    });
  });

  // eslint-disable-next-line react-hooks/exhaustive-deps -- a landing is cleared as soon as it is acted on
  useEffect(() => {
    if (!landing) return;
    const { clipId, grownTo } = landing;
    if (!(landing.type === "image" ? entries : clipReferences)[clipId]) {
      // The clip was removed before its cards ever registered.
      if (!form.clips.some((clip) => clip.id === clipId)) setLanding(null);
      return;
    }
    setLanding(null);
    const clipNumber = landing.command.clipIndex + 1;

    if (landing.type === "reference") {
      const { kind, filePath, fileName, opts } = landing.command;
      const slot = clipReferences[clipId]!.ops.attachToFirstEmpty(kind, filePath ?? "", fileName, opts);
      if (slot === null) {
        showNote("warning", strings.notes.referenceSlotsFull(strings.single.reference.rowTitle[kind]));
        return;
      }
      deps.turnOnReferences();
      showNote("info", strings.notes.addedToClip("reference", clipNumber, fileName, grownTo));
      return;
    }

    const { command, position, first } = landing;
    const entry = entries[clipId]!;
    entry.ops.turnOn();
    void entry.ops.addFromPath(command.filePath ?? "", command.fileName, position).then((outcome) => {
      if (!mountedRef.current) return;
      if (outcome === "error") showNote("warning", strings.notes.sourceFileMissing);
      if (outcome !== "ready") return;
      showNote("info", strings.notes.addedToClip("image", clipNumber, command.fileName, grownTo));
    });

    // The first image is where the chain starts from. A seat another Chained
    // right-click took says so already and stays; one an earlier first image
    // took moves here.
    if (!first || isChainReservation()) return;
    void (async () => {
      try {
        const result = await reservePlacement(nativeBridge, {
          ...command.seat,
          numFrames: form.outputFrames,
          genFps: form.common.frameRate,
          textPrefix: strings.provisional.reservedPrefix,
          displayText: strings.provisional.reservedBody,
        });
        if (result.usedFallback) {
          showNote("warning", strings.notes.insertedOnFrontmostLayer(result.placedLayer + 1));
        }
      } catch {
        // A failed placement never undoes the image.
      }
    })();
  });
}
