import { useLayoutEffect, useMemo, useState } from "react";
import type { NativeBridge } from "../../bridge";
import { ReferenceAccordion } from "../single/ReferenceAccordion";
import type { ReferenceAccordionA2v, ReferenceAccordionFollow } from "../single/ReferenceAccordion";
import type {
  ReferenceKind,
  ReferenceRules,
  ReferenceSlot,
  ReferenceSlotsApi,
  ReferenceSummary,
} from "../single/referenceRules";
import { useStrings } from "../../i18n/LanguageContext";
import { useReferenceSlots } from "../single/useReferenceSlots";

/** §1-109: what one clip's cards tell the Chained screen — enough for
 * `buildReferenceBody` / `referenceSendUploading` / `countUsedReferences`. */
export interface ClipReferenceEntry {
  summary: ReferenceSummary;
  slots: Record<ReferenceKind, ReferenceSlot[]>;
  /** The clip's stable slot mutations, for the screen's distribution of the long
   * audio (inject, clear, check) and for the right-clicked references. Built once
   * per clip (`useMemo` over `useCallback`s), never compared by the screen's
   * no-change check — only `summary` and `slots` are. */
  ops: ClipReferenceOps;
}

/** See {@link ClipReferenceEntry.ops}. `attachToFirstEmpty` also opens the
 * accordion when a card takes the file. */
export type ClipReferenceOps = Pick<ReferenceSlotsApi, "adopt" | "clear" | "setA2vSlot" | "attachToFirstEmpty">;

export interface ClipReferencesProps {
  clipId: string;
  /** The last `constraints.reference` the screen has seen (kept through LTX). */
  rules: ReferenceRules;
  /** Draw the accordion: the loaded base model takes references, the screen's
   * References checkbox is on, and the clip is not after the clip whose
   * references the following clips use. Off = hidden, the cards are kept. */
  referencesOn: boolean;
  /** The 0-based index of the clip whose references this clip uses (this clip
   * is after it). Given only while the base model takes references and the
   * References checkbox is on; then, with `referencesOn` off, a one-line note
   * names that clip where the accordion was. Not a flag: 0 is a clip. */
  followedIndex?: number | undefined;
  nativeBridge?: NativeBridge | undefined;
  disabled: boolean;
  /** The pen button: appends the card's tag to THIS clip's own prompt. */
  onAppendTag: (tag: string) => void;
  /** §1-120: the Audios cards' "Audio to video" side (MiniMax H3 with
   * `constraints.chain.source_audio`). Omitted = no box (LTX, or a backend
   * without the key) — the accordion then draws as before. */
  a2v?: ReferenceAccordionA2v | undefined;
  /** The "use the same references for the following clips" box, handed to
   * the accordion as is. Omitted = no box. */
  follow?: ReferenceAccordionFollow | undefined;
  /** Stable callbacks from the screen (`useCallback`). */
  register: (clipId: string, entry: ClipReferenceEntry) => void;
  unregister: (clipId: string) => void;
}

/**
 * §1-109: one Chained clip's Reference cards. Mounted for every clip (keyed by
 * the clip id) once MiniMax H3 has been seen, so the cards survive the
 * References checkbox going off and a trip through LTX; removing the clip
 * unmounts this and drops its cards. Drawn: the accordion, or, for a clip
 * after the one whose references are followed, a note naming that clip.
 *
 * The state is Create's own `useReferenceSlots`, with Enable switched on once
 * at mount (the embedded accordion draws no Enable checkbox — the screen-wide
 * References checkbox decides whether anything is sent). The state is handed
 * up in a layout effect, so the screen never renders a body older than the
 * cards on screen (an upload just started, a card just cleared).
 */
export function ClipReferences({
  clipId,
  rules,
  referencesOn,
  followedIndex,
  nativeBridge,
  disabled,
  onAppendTag,
  a2v,
  follow,
  register,
  unregister,
}: ClipReferencesProps) {
  const strings = useStrings();
  const api = useReferenceSlots(rules, { nativeBridge });
  const { setEnabled, state, summary, adopt, clear, setA2vSlot, attachToFirstEmpty } = api;
  const [openSignal, setOpenSignal] = useState(0);
  // Stable (each member is built on `useCallback`s of the hook), so the
  // registration below never changes because of it.
  const ops = useMemo<ClipReferenceOps>(
    () => ({
      adopt,
      clear,
      setA2vSlot,
      attachToFirstEmpty: (...args) => {
        const slot = attachToFirstEmpty(...args);
        if (slot !== null) setOpenSignal((n) => n + 1);
        return slot;
      },
    }),
    [adopt, clear, setA2vSlot, attachToFirstEmpty],
  );

  useLayoutEffect(() => {
    setEnabled(true);
  }, [setEnabled]);

  // Registering and unregistering are two effects, so a state change only
  // re-registers (the screen keeps its object when nothing changed) and the
  // key is removed when the clip goes away.
  useLayoutEffect(() => {
    register(clipId, { summary, slots: state.slots, ops });
  }, [clipId, register, state, summary, ops]);

  useLayoutEffect(() => () => unregister(clipId), [clipId, unregister]);

  if (!referencesOn) {
    if (followedIndex === undefined) return null;
    return <p className="clip-note">{strings.chained.clipReferenceFollow.followedNote(followedIndex)}</p>;
  }
  return (
    <ReferenceAccordion
      api={api}
      embedded
      openSignal={openSignal}
      // The References checkbox may go on together with the attach: the accordion
      // is then drawn with the signal already raised, and only a change opens it.
      defaultOpen={openSignal > 0}
      onAppendTag={onAppendTag}
      a2v={a2v}
      follow={follow}
      nativeBridge={nativeBridge}
      disabled={disabled}
    />
  );
}
