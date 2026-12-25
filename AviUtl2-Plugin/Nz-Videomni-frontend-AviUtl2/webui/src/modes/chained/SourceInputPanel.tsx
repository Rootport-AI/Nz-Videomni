import type { NativeBridge } from "../../bridge";
import { useStrings } from "../../i18n/LanguageContext";
import { useFileDrop } from "../../shell/useFileDrop";
import { VIDEO_PLACEHOLDER_DATA_URL } from "../../shell/thumbnailPlaceholders";
import { FrameChoiceRadios } from "./FrameChoiceRadios";
import type { UseChainFormResult } from "./useChainForm";

/** The extensions a drop on this card accepts — `sourceRouting.ts`'s video
 * half. */
const SOURCE_INPUT_EXTENSIONS = ["mp4", "mov", "webm", "mkv"];

export interface SourceInputPanelProps {
  form: UseChainFormResult;
  /** Disabled while a generation is in flight/reserved, mirroring the rest of
   * the form's fields. */
  disabled: boolean;
  /** Contract v7 (drag-and-drop): threaded down to this card's own
   * `useFileDrop` call (owner redesign 2026-07-18: the card is now the whole
   * drop target itself, no wrapping `DropZone`) so a test-injected bridge (or
   * the real one, `ChainedScreen` passes its own prop through unchanged)
   * resolves a dropped file's path — not a second, untracked default
   * singleton. Omitted -> `useFileDrop`'s own default. */
  nativeBridge?: NativeBridge | undefined;
  /** The attached material's pixel size (`useChainForm.sourceMediaSize`),
   * appended to the file-name line below — owner request 2026-08-10, so the
   * width/height sliders can be matched against the source. `null` (nothing
   * attached, still uploading, probe failed, or the file reports no size)
   * leaves the line as the bare file name, exactly as before. Taken as a prop
   * rather than read off `form` so the readout can be driven directly in
   * tests. */
  mediaSize: { width: number; height: number } | null;
  /** The loaded base model's engine cannot continue from a source video
   * (feature `v2v`): everything that adds or edits is dead, and the clear
   * button stays live. `ChainedScreen` renders the sentence explaining it
   * directly above the card. Omitted -> no restriction. No shipped engine
   * publishes the name; the prop is the mechanism. */
  videoUnavailable?: boolean | undefined;
}

/** Chain's source-video slot (V2V, `form.sourceVideo`): choose/change, clear,
 * drop, and how many frames carry over.
 *
 * The thumbnail/controls area keeps the SAME footprint whether or not a video
 * is attached, so attaching one does not reflow the rest of the form (a note
 * wrapping past its two reserved lines in a narrow column aside): the
 * carried-over-frames control is mounted in every state — the slider on LTX,
 * the radio group on MiniMax H3 — and the prose lives in its own
 * always-rendered `.source-input-note` line below it, sized by CSS
 * (`min-height` on `.source-input-controls`/`.source-input-note` in
 * `ChainedScreen.css`). */
export function SourceInputPanel({
  form,
  disabled,
  nativeBridge,
  mediaSize,
  videoUnavailable = false,
}: SourceInputPanelProps) {
  // Everything that adds or edits reads `closed`; the clear button reads
  // `disabled` alone.
  const closed = disabled || videoUnavailable;
  const strings = useStrings();
  const t = strings.chained.sourceInput;
  const svt = strings.chained.sourceVideo;

  const videoState = form.sourceVideo.state;
  const attached = form.hasSourceVideo;

  const busy = form.isPickingSource || videoState.status === "uploading";
  const chooseLabel = busy ? t.uploadingButton : attached ? t.changeButton : t.chooseButton;

  // The one always-rendered prose line under the control (see the class doc
  // comment above).
  const noteText = attached ? svt.contextFramesHint(form.contextFrames) : t.none;

  // 台帳 §1-121: a server that offers one carry-over value only leaves nothing
  // to choose — a read-only number instead.
  const contextFramesAdjustable = form.contextFramesLimits.min < form.contextFramesLimits.max;
  // MiniMax H3's radios are there in every state: Batch Chained's video rows use
  // their value whatever is attached here.
  const contextFramesAsRadios = form.fixedOverlapFrames !== null && contextFramesAdjustable;
  const contextFramesDisabled = closed || (attached && videoState.status !== "ready");

  // The whole card is the drop target — mirrors KeyframeCard.tsx's own
  // card-wide D&D.
  const {
    isDragOver,
    error: dropError,
    handlers: dropHandlers,
  } = useFileDrop({
    accept: SOURCE_INPUT_EXTENSIONS,
    onFile: (filePath, fileName) => void form.attachSourceByPath(filePath, fileName),
    disabled: closed || busy,
    nativeBridge,
  });

  const sectionClassName = ["field", "source-section", isDragOver ? "source-section-dragover" : ""]
    .filter(Boolean)
    .join(" ");

  return (
    <div
      className={sectionClassName}
      onDragEnter={dropHandlers.onDragEnter}
      onDragOver={dropHandlers.onDragOver}
      onDragLeave={dropHandlers.onDragLeave}
      onDrop={dropHandlers.onDrop}
    >
      {/* Owner redesign (2026-07-18): choose/change and clear collapsed to two
       * emoji icon buttons, stacked top-right (🔁 above 📁) — same recipe as
       * KeyframeCard.tsx's `.kfc-actions`. Text/aria-label/disabled carried
       * over unchanged from the old text buttons this replaces. */}
      <div className="source-input-actions">
        <button
          type="button"
          className="icon-action-button source-input-clear"
          title={t.clearButton}
          aria-label={t.clearButton}
          disabled={disabled || busy || !attached}
          onClick={form.clearSource}
        >
          <span aria-hidden="true">🔁</span>
        </button>
        <button
          type="button"
          className="icon-action-button source-input-pick"
          title={chooseLabel}
          aria-label={chooseLabel}
          disabled={closed || busy}
          onClick={() => void form.pickSource()}
        >
          <span aria-hidden="true">📁</span>
        </button>
      </div>

      <span className="field-label">{t.heading}</span>
      <p className="field-hint">{t.note}</p>

      <div className="source-input-body">
        <div className="keyframe-thumb">
          {attached ? (
            videoState.status === "uploading" ? (
              <span className="keyframe-spinner" role="status" aria-label={t.uploadingButton} />
            ) : (
              <img src={VIDEO_PLACEHOLDER_DATA_URL} alt={t.videoPlaceholderAlt} />
            )
          ) : (
            <span className="keyframe-thumb-filename">—</span>
          )}
        </div>

        <div className="source-input-controls">
          {contextFramesAsRadios ? (
            <FrameChoiceRadios
              label={svt.contextFramesLabel}
              limits={form.contextFramesLimits}
              value={form.contextFrames}
              disabled={contextFramesDisabled}
              fps={form.common.frameRate}
              onChange={form.setContextFrames}
            />
          ) : (
            <label className="field">
              <span className="field-label">{svt.contextFramesLabel}</span>
              {contextFramesAdjustable && (
                <input
                  type="range"
                  min={form.contextFramesLimits.min}
                  max={form.contextFramesLimits.max}
                  step={form.contextFramesLimits.step}
                  value={form.contextFrames}
                  // On LTX the value means nothing until a video is attached.
                  disabled={contextFramesDisabled || !attached}
                  onChange={(e) => form.setContextFrames(Number(e.target.value))}
                />
              )}
              <span className="field-hint">{form.contextFrames}</span>
            </label>
          )}
          {/* Always rendered, height reserved by CSS (see `noteText` above). */}
          <p className="field-hint source-input-note">{noteText}</p>
        </div>
      </div>

      {/* Owner redesign (2026-07-18): the choose/change + clear button row is
       * gone (folded into the top-right icon buttons above) — only the
       * attached file's name survives here, same condition as before. Owner
       * request 2026-08-10: the material's pixel size is appended here (Retake's
       * `sourceReadout` precedent — the size half is dropped entirely when it
       * isn't known, never shown as "0x0" or "unknown"). */}
      {attached && videoState.fileName && (
        <p className="field-hint">{t.sourceReadout(videoState.fileName, mediaSize?.width ?? 0, mediaSize?.height ?? 0)}</p>
      )}

      {/* Card-wide D&D's own error line (owner redesign 2026-07-18) — same
       * two error cases/copy `DropZone` used to show, just rendered directly
       * now that the card itself is the drop target (mirrors
       * KeyframeCard.tsx's own `.kfc-hint-error` drop-error line). Never
       * omitted: an unsupported/unresolvable drop must still be visible. */}
      {dropError && (
        <p className="field-hint field-hint-error">
          {dropError === "unsupported" ? strings.dnd.unsupportedVideo : strings.dnd.resolveFailed}
        </p>
      )}

      {videoState.status === "error" && (
        <p className="field-hint field-hint-error">{videoState.errorCode}</p>
      )}
      {form.sourceError && (
        <p className="field-hint field-hint-error">
          {form.sourceError === "UNSUPPORTED_FILE_TYPE" ? strings.dnd.unsupportedVideo : form.sourceError}
        </p>
      )}
    </div>
  );
}
