import { useCallback, useLayoutEffect, useMemo, useState } from "react";
import type { AppConfig, ConditioningImage } from "../../api/types";
import type { NativeBridge } from "../../bridge";
import { useStrings } from "../../i18n/LanguageContext";
import { findOverflowFrameIdxs } from "../single/keyframeGrid";
import { KeyframesPanel } from "../single/KeyframesPanel";
import { buildConditioningImages, snapFrameIdx, sortByFrameIdx } from "../single/keyframeUtils";
import type { KeyframeItem } from "../single/keyframeUtils";
import type { FrameGrid } from "../single/paramUtils";
import { useKeyframes } from "../single/useKeyframes";
import type { UseKeyframesResult } from "../single/useKeyframes";

/** What the Chained screen does to one clip's cards from outside. */
export interface ClipKeyframeOps {
  addFromPath: UseKeyframesResult["addFromPath"];
  remove: UseKeyframesResult["remove"];
  turnOn: () => void;
}

/** What one clip's cards tell the Chained screen. */
export interface ClipKeyframeEntry {
  /** The cards at the positions that are shown and sent. */
  items: KeyframeItem[];
  /** The clip's images are used: the box is on and nothing blocks the clip. */
  active: boolean;
  uploading: boolean;
  /** A card is past the clip's last position, or two cards share one. */
  invalid: boolean;
  /** The clip's `conditioning_images` (the ready cards). */
  images: ConditioningImage[];
  /** Ready and uploading cards — what the MiniMax H3 comfort line counts. */
  imageCount: number;
  ops: ClipKeyframeOps;
}

export interface ClipKeyframesProps {
  clipId: string;
  config: AppConfig;
  nativeBridge?: NativeBridge | undefined;
  numFrames: number;
  frameRate: number;
  /** The loaded base model's keyframe grid (`constraints.keyframeGrid`). */
  grid: FrameGrid;
  /** The frames carried over from the previous clip, where no image can go
   * (`0` for clip 1). */
  carriedOverFrames: number;
  /** The loaded base model has no keyframe strength. */
  strengthHidden: boolean;
  /** Why this clip can't use images right now — the cards are kept, greyed and
   * not sent. `null` = it can. */
  blockedReason: string | null;
  disabled: boolean;
  /** Stable callbacks from the screen and the form. */
  touchClip: (clipId: string) => void;
  register: (clipId: string, entry: ClipKeyframeEntry) => void;
  unregister: (clipId: string) => void;
}

/**
 * One Chained clip's keyframes: a checkbox and Single's own panel. Mounted for
 * every clip (keyed by the clip id), so the cards survive the box going off;
 * removing the clip drops them.
 *
 * A card's stored position is where the user put it. The position that counts
 * — shown on the slider and the cards, checked, and sent — is computed once
 * here: on the loaded base model's grid and never inside the carried-over
 * frames. When those get shorter again, the stored position shows again.
 *
 * The state is handed up in a layout effect, as in `ClipReferences`.
 */
export function ClipKeyframes({
  clipId,
  config,
  nativeBridge,
  numFrames,
  frameRate,
  grid,
  carriedOverFrames,
  strengthHidden,
  blockedReason,
  disabled,
  touchClip,
  register,
  unregister,
}: ClipKeyframesProps) {
  const strings = useStrings();
  const t = strings.chained.clipKeyframes;
  const keyframes = useKeyframes(config, { nativeBridge });
  const { items: storedItems, setFrameIdx: storeFrameIdx, addFromPath, remove } = keyframes;
  const [on, setOn] = useState(false);
  const { step, offset } = grid;

  const items = useMemo(
    () =>
      sortByFrameIdx(
        storedItems.map((item) => ({
          ...item,
          frameIdx: Math.max(snapFrameIdx(item.frameIdx, step, offset), carriedOverFrames),
        })),
      ),
    [storedItems, step, offset, carriedOverFrames],
  );

  // Pressing a pin without moving it commits the position it is shown at; the
  // stored position must survive that.
  const setFrameIdx = useCallback(
    (id: string, value: number) => {
      if (items.some((item) => item.id === id && item.frameIdx === value)) return;
      storeFrameIdx(id, value);
    },
    [items, storeFrameIdx],
  );

  const ops = useMemo<ClipKeyframeOps>(
    () => ({ addFromPath, remove, turnOn: () => setOn(true) }),
    [addFromPath, remove],
  );
  const active = on && blockedReason === null;
  const entry = useMemo<ClipKeyframeEntry>(
    () => ({
      items,
      active,
      uploading: items.some((item) => item.status === "uploading"),
      invalid:
        findOverflowFrameIdxs(items, numFrames, step, offset).length > 0 ||
        new Set(items.map((item) => item.frameIdx)).size < items.length,
      images: buildConditioningImages(items),
      imageCount: items.filter((item) => item.status === "ready" || item.status === "uploading").length,
      ops,
    }),
    [items, active, numFrames, step, offset, ops],
  );

  useLayoutEffect(() => {
    register(clipId, entry);
  }, [clipId, register, entry]);

  useLayoutEffect(() => () => unregister(clipId), [clipId, unregister]);

  // An image makes the clip the user's own: the audio auto-fit neither resizes
  // nor removes it. Off counts too — the image is still there.
  const hasCards = items.length > 0;
  useLayoutEffect(() => {
    if (hasCards) touchClip(clipId);
  }, [hasCards, clipId, touchClip]);

  return (
    <div className="clip-keyframes">
      <label className="field field-inline">
        <input
          type="checkbox"
          checked={on}
          disabled={disabled || blockedReason !== null}
          onChange={(e) => setOn(e.target.checked)}
        />
        <span className="field-label">{t.toggleLabel}</span>
      </label>
      {blockedReason !== null && <p className="clip-note">{blockedReason}</p>}
      {on && blockedReason === null && carriedOverFrames > 0 && (
        <p className="clip-note">{t.carriedOverHint(carriedOverFrames)}</p>
      )}
      {on && (
        <KeyframesPanel
          keyframes={{ ...keyframes, items, setFrameIdx }}
          numFrames={numFrames}
          frameRate={frameRate}
          frameIdxMultiple={step}
          gridOffset={offset}
          minFrameIdx={carriedOverFrames}
          strengthUnavailable={strengthHidden}
          disabled={disabled || blockedReason !== null}
        />
      )}
    </div>
  );
}
