/**
 * `timeline.getSelection` の **時間範囲**（`rangeStart`/`rangeEnd`）の開閉区間
 * 規約を引き受ける、依存ゼロの葉モジュール。
 *
 * ## なぜ独立したファイルなのか
 *
 * この規約は §1-17 Retake の 2 箇所から必要になる:
 *  - `timeline/retakeWindow.ts`（窓の写像）
 *  - `timeline/prefillSeed.ts`（右クリック時の仮オブジェクト尺のシード）
 *
 * ところが `retakeWindow.ts` は `sourceTrim.ts` を、`sourceTrim.ts` は
 * `prefillSeed.ts` を実行時 import しているので、`prefillSeed.ts` から
 * `retakeWindow.ts` を import すると**循環 import** になる。かといって
 * `+ 1` を両方に書き写すと、規約の置き場が 2 つになる。
 *
 * そこで規約だけを import を一切持たない葉へ出し、両方がここを見る。
 * `retakeWindow.ts` は後方互換のためこの 2 つを再 export しているので、
 * 呼び出し側は今までどおり `retakeWindow` から取ってもよい。
 */

/** タイムラインの時間範囲。`timeline.getSelection` の `rangeStart`/`rangeEnd`
 * と同じ形（プロジェクトフレーム）。パネル側で編集した値もこの形で渡す。 */
export interface TimelineFrameRange {
  rangeStart: number;
  rangeEnd: number;
}

/** 半開区間 `[startFrame, endFrameEx)` に正規化した時間範囲。 */
export interface HalfOpenFrameRange {
  startFrame: number;
  /** 終端（**含まない**）。 */
  endFrameEx: number;
}

/**
 * 選択範囲を半開区間へ正規化する。
 *
 * `timeline.getSelection` の `rangeStart`/`rangeEnd` は**閉区間**（`rangeEnd` を
 * 含む）。2026-08-10 の実機で確定（DEVLOG §68）。native は SDK の値を無変換で
 * 流すだけ。`retakeWindow.test.ts` が固定している。
 */
export function normalizeSelectionRange(range: TimelineFrameRange): HalfOpenFrameRange {
  return { startFrame: range.rangeStart, endFrameEx: range.rangeEnd + 1 };
}

/**
 * 選択範囲の長さ（プロジェクトフレーム数）。空/逆転/非有限は `0`。
 */
export function selectionRangeFrames(range: TimelineFrameRange): number {
  const { startFrame, endFrameEx } = normalizeSelectionRange(range);
  if (!Number.isFinite(startFrame) || !Number.isFinite(endFrameEx)) return 0;
  return Math.max(0, endFrameEx - startFrame);
}
