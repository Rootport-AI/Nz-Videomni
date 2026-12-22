/**
 * Edit タブの各サブタブの「なぜ生成ボタンが押せないのか」文言マップ。
 *
 * Deliberately the same shape as `modes/chained/generateReasonMessages.ts`'s
 * `buildChainReasonMessages(strings, opts) -> Record<reason code, string>`: the
 * renderer on the other end is the very same component
 * (`modes/single/GenerateReasonsNote.tsx`), which takes a list of codes plus a
 * code→sentence map and skips any code it has no entry for — which is why each
 * map is keyed by its form's reason type. Keeping the two builders structurally
 * identical means a reader who has seen one already knows this one.
 *
 * Kept dependency-light for the same reason as Chain's: types and two pure
 * constants. No React, no hooks — the caller passes the `useStrings()` result
 * in.
 *
 * NOTE — there is deliberately NO token-budget code here. 快適上限 (設計方針書
 * §4-5) is surfaced as a non-blocking warning banner inside the panel, not as a
 * Generate gate, and the shared token-budget module is another workstream's
 * territory.
 */
import type { Strings } from "../../i18n/strings";
import { CANVAS_MULTIPLE, MIN_INNER_SIDE, type OutpaintReasonCode } from "./outpaintGeometry";
import type { AlphaGenReasonCode } from "./useAlphaGenForm";
import type { InpaintReasonCode } from "./useInpaintForm";
import type { RetakeReasonCode } from "./useRetakeForm";

/** The one runtime value two of the lines interpolate. Taken as a parameter
 * object (rather than read off the form hook's result) so this module has no
 * dependency on `useOutpaintForm`'s result type. */
export interface OutpaintReasonMessageParams {
  /** The control LoRA the panel pins (`lora/controlLoras.OUTPAINT_LORA_NAME`,
   * `"in-outpainting"`), named in the `loraMissing` line so the user knows
   * exactly which file to install. */
  loraName: string;
  /** The smallest kept side the server accepts. Defaults to
   * {@link MIN_INNER_SIDE} — the only value production ever passes. */
  minInnerSide?: number;
  /** §1-125: the canvas grid the two off-grid lines name. Defaults to
   * {@link CANVAS_MULTIPLE} (LTX 128); MiniMax H3 passes its served
   * `constraints.dimension_multiple` (32). */
  canvasMultiple?: number;
}

/**
 * Builds the `code -> line` map `GenerateReasonsNote` consumes for
 * `outpaintGeometry.outpaintReasons`' output.
 *
 * The codes Create shares (`promptEmpty`, `numFramesOffGrid`,
 * `nagNegativeEmpty`) borrow Create's lines under
 * `strings.single.generateReasons`; the rest is Outpainting-specific copy under
 * `strings.edit.outpainting.generateReasons`.
 */
export function buildOutpaintReasonMessages(
  strings: Strings,
  { loraName, minInnerSide = MIN_INNER_SIDE, canvasMultiple = CANVAS_MULTIPLE }: OutpaintReasonMessageParams,
): Record<OutpaintReasonCode, string> {
  const t = strings.edit.outpainting.generateReasons;
  return {
    promptEmpty: strings.single.generateReasons.promptEmpty,
    // Free-typed frame counts pass through the field unsnapped exactly as they
    // do on Create, so the same line applies verbatim.
    numFramesOffGrid: strings.single.generateReasons.numFramesOffGrid,
    sourceMissing: t.sourceMissing,
    sourceUploading: t.sourceUploading,
    sourceUploadFailed: t.sourceUploadFailed,
    // §1-6: the trim was asked for but not applied, so the stored upload is the
    // WHOLE file — generating would extend the wrong part of the footage.
    sourceTrimFailed: t.sourceTrimFailed,
    mediaInfoUnknown: t.mediaInfoUnknown,
    padsZero: t.padsZero,
    // 2026-08-11: パッドが 1px 刻みになったので、拡張後キャンバスが格子（LTX 128・
    // §1-125 の H3 32。引数で受ける）から外れうる。幅と高さで別の行にすること —— `GenerateReasonsNote` は解決済みの
    // 文言で de-dup するため、共通の 1 文にすると片方だけ直した段階でも行が残る。
    // 他タブの `dimensionsOffGrid`（幅・高さ 1 行まとめ）を借りないのはこのため。
    canvasWidthOffGrid: t.canvasWidthOffGrid(canvasMultiple),
    canvasHeightOffGrid: t.canvasHeightOffGrid(canvasMultiple),
    // 第2弾（2026-08-11）: 4096 の上限も 128 の格子と同じくメッセージで担保する
    // ようになった（スライダー上限は定数 220、数値ボックスは 4096 固定で、どちらも
    // キャンバス寸法を見ていないため）。ここも幅・高さで別の行にする。
    canvasWidthTooLarge: t.canvasWidthTooLarge,
    canvasHeightTooLarge: t.canvasHeightTooLarge,
    innerTooSmall: t.innerTooSmall(minInnerSide),
    loraMissing: t.loraMissing(loraName),
    // 台帳 §3-317: `useOutpaintForm` が足すコード。Create の文言を借りる（Chain の表と同じ）。
    nagNegativeEmpty: strings.single.generateReasons.nagNegativeEmpty,
  };
}

/**
 * §1-17 Retake 版。`buildOutpaintReasonMessages` と同じ形（strings を受けて
 * `code -> 一文` の表を返すだけ）で、同じ `GenerateReasonsNote` が描く。
 *
 * 台帳 §3-280: LTX は「同じものをもう一度」のためにプロンプト空欄を許容する一方、
 * MiniMax H3 は必須のため `useRetakeForm` が H3 のみ `promptEmpty` を積む。
 * 文言は Create / Outpainting と同じ `strings.single.generateReasons.promptEmpty` を借りる。
 */
export function buildRetakeReasonMessages(strings: Strings): Record<RetakeReasonCode, string> {
  const t = strings.edit.retake.generateReasons;
  return {
    promptEmpty: strings.single.generateReasons.promptEmpty,
    sourceMissing: t.sourceMissing,
    sourceUploading: t.sourceUploading,
    sourceUploadFailed: t.sourceUploadFailed,
    sourceTrimFailed: t.sourceTrimFailed,
    rangeUnusable: t.rangeUnusable,
    outOfMaterial: t.outOfMaterial,
    // 幅・高さを編集可能にした（2026-08-10）ので、Create/Chain と同じ格子ゲートが
    // Retake にも要る。文言も同じもの（同じ指示・同じ言い回し）を借りる。
    dimensionsOffGrid: strings.single.generateReasons.dimensionsOffGrid,
    // 台帳 §3-317: Create の文言を借りる。
    nagNegativeEmpty: strings.single.generateReasons.nagNegativeEmpty,
  };
}

/** {@link buildInpaintReasonMessages} が `resolutionMismatch` の 1 行へ差し込む
 * 実測値（オーナー裁定 D5 の文面には 4 つの数字が入る）。
 *
 * 引数オブジェクトで受けるのは `buildOutpaintReasonMessages` と同じ理由 ——
 * このモジュールが `useInpaintForm` の結果の型に依存しないようにするため。素材寸が
 * 読めていないときは `0` が来るが、そのときは `mediaInfoUnknown` が先に立つので
 * この行は出ない（`GenerateReasonsNote` は理由コードに載った行しか描かない）。 */
export interface InpaintReasonMessageParams {
  /** 部分フィルタの解像度＝プロジェクトの解像度（`getEditInfo`）。 */
  filterWidth: number;
  filterHeight: number;
  /** 対象動画の実寸（選択スナップショットの `mediaWidth`/`mediaHeight`）。 */
  targetWidth: number;
  targetHeight: number;
}

/**
 * 台帳 §3-55 Inpainting 版。上の 2 つとまったく同じ形（strings と実測値を受けて
 * `code -> 一文` の表を返すだけ）で、同じ `GenerateReasonsNote` が描く。
 *
 * 台帳 §3-280: LTX は物体消去などのためプロンプト空欄を許容する一方、MiniMax H3 は
 * 必須のため `useInpaintForm` が H3 のみ `promptEmpty` を積む。文言は Create /
 * Outpainting と同じ `strings.single.generateReasons.promptEmpty` を借りる。
 */
export function buildInpaintReasonMessages(
  strings: Strings,
  { filterWidth, filterHeight, targetWidth, targetHeight }: InpaintReasonMessageParams,
): Record<InpaintReasonCode, string> {
  const t = strings.edit.inpainting.generateReasons;
  return {
    promptEmpty: strings.single.generateReasons.promptEmpty,
    partialFilterMissing: t.partialFilterMissing,
    targetMissing: t.targetMissing,
    sourceUploading: t.sourceUploading,
    sourceUploadFailed: t.sourceUploadFailed,
    sourceTrimFailed: t.sourceTrimFailed,
    mediaInfoUnknown: t.mediaInfoUnknown,
    resolutionMismatch: t.resolutionMismatch(filterWidth, filterHeight, targetWidth, targetHeight),
    windowNotCovered: t.windowNotCovered,
    maskRendering: t.maskRendering,
    // 台帳 §3-317: Create の文言を借りる。
    nagNegativeEmpty: strings.single.generateReasons.nagNegativeEmpty,
  };
}

/**
 * Alpha Gen 第 2 弾 版。上の 3 つと同じ形（strings を受けて `code -> 一文` の表を
 * 返すだけ）で、同じ `GenerateReasonsNote` が描く。`useAlphaGenForm` の
 * `validityReasons` の 3 コードに 1 行ずつ。
 */
export function buildAlphaGenReasonMessages(strings: Strings): Record<AlphaGenReasonCode, string> {
  const t = strings.edit.alphaGen.reasons;
  return {
    sourceMissing: t.sourceMissing,
    sourceTooShort: t.sourceTooShort,
    uploading: t.uploading,
  };
}
