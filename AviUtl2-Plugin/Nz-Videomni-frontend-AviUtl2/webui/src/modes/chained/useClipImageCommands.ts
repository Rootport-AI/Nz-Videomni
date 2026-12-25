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
import type { ChainClipImageCommand } from "../../timeline/chainLiveCommands";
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

export interface ClipImageCommandsDeps {
  config: AppConfig;
  nativeBridge: NativeBridge;
  form: UseChainFormResult;
  /** Every clip's cards, by clip id — the rendered registry and its live twin.
   * They differ while a clip's latest cards are still on their way up. */
  entries: Readonly<Record<string, ClipKeyframeEntry>>;
  liveEntries: { readonly current: Readonly<Record<string, ClipKeyframeEntry>> };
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

/** An image whose clip is about to exist, waiting for the clip's cards. */
interface Landing {
  command: ChainClipImageCommand;
  clipId: string;
  position: number;
  first: boolean;
  /** The clip count, when clips were added for it. */
  grownTo: number | null;
}

/** The size, fps and clip lengths the first image sets, and what it leaves. */
function fitToFirstImage(command: ChainClipImageCommand, deps: ClipImageCommandsDeps) {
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
function planClipImage(command: ChainClipImageCommand, deps: ClipImageCommandsDeps) {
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
 * Adds the right-clicked images to the chain being built, one command at a
 * time and in order. A command is decided as a whole against a settled form
 * (every clip's cards registered, nothing of the previous command pending),
 * then applied: size/fps/lengths (first image only) and missing clips, and —
 * once the target clip's cards exist — the image and the provisional object.
 */
export function useClipImageCommands(deps: ClipImageCommandsDeps): void {
  const { nativeBridge, form, entries, liveEntries, autoValues, paused } = deps;
  const strings = useStrings();
  const showNote = useShowNote();
  const toasts = useToasts();
  const [queue, setQueue] = useState<readonly ChainClipImageCommand[]>([]);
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
      command,
      clipId: ids[command.clipIndex]!,
      position: plan.position,
      first: plan.first,
      grownTo: lengths.length > form.clips.length ? lengths.length : null,
    });
  });

  // eslint-disable-next-line react-hooks/exhaustive-deps -- a landing is cleared as soon as it is acted on
  useEffect(() => {
    if (!landing) return;
    const entry = entries[landing.clipId];
    if (!entry) {
      // The clip was removed before its cards ever registered.
      if (!form.clips.some((clip) => clip.id === landing.clipId)) setLanding(null);
      return;
    }
    setLanding(null);

    const { command, position, first, grownTo } = landing;
    const clipNumber = command.clipIndex + 1;
    entry.ops.turnOn();
    void entry.ops.addFromPath(command.filePath ?? "", command.fileName, position).then((outcome) => {
      if (!mountedRef.current) return;
      if (outcome === "error") showNote("warning", strings.notes.sourceFileMissing);
      if (outcome !== "ready") return;
      showNote(
        "info",
        grownTo !== null
          ? strings.notes.addedClipsAndImage(grownTo, clipNumber, command.fileName)
          : strings.notes.addedImageToClip(clipNumber, command.fileName),
      );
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
