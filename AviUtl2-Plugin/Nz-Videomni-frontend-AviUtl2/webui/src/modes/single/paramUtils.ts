/**
 * Pure helpers enforcing the "frozen constraints" (Docs/API_REFERENCE.md
 * §5.1) a form must never violate: the width/height multiple and the
 * `num_frames` grid. Both are per base model (`GET /models`' `constraints`,
 * see `shell/generationConstraints.ts`), so they are arguments here, each
 * defaulting to the LTX value ({@link LTX_FRAME_GRID},
 * {@link LTX_DIMENSION_MULTIPLE}). Kept dependency-free
 * so they're trivially unit-testable and reusable by both the form and the
 * "Get size from AviUtl2" button.
 *
 * ⚠ Not everything here is a §5.1 frozen constraint: {@link snapFrameRate}'s
 * "whole frame rates only" rule is a UI POLICY this client chose (台帳
 * §3-71/§3-72), not something the API demands. Its doc comment spells the
 * distinction out.
 */

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/** Rounds to the nearest multiple of `multiple`, then clamps into [min, max].
 * Assumes `min`/`max` are themselves multiples of `multiple` (true for all
 * callers here: 256/1920 and 128/1088 are both multiples of 64). */
export function roundToMultiple(value: number, multiple: number, min: number, max: number): number {
  const rounded = Math.round(value / multiple) * multiple;
  return clamp(rounded, min, max);
}

/** Rounds *up* to the nearest multiple of `multiple`, then clamps into
 * [min, max]. Used by "Get size from AviUtl2", which must never request a
 * size smaller than the edit's actual resolution. */
export function ceilToMultiple(value: number, multiple: number, min: number, max: number): number {
  const rounded = Math.ceil(value / multiple) * multiple;
  return clamp(rounded, min, max);
}

/** Rounds *down* to the nearest multiple of `multiple`, then clamps into
 * [min, max]. Used where a value must never exceed a limit that is not
 * itself a clean multiple (e.g. deriving a resolution seam's upper bound). */
export function floorToMultiple(value: number, multiple: number, min: number, max: number): number {
  const rounded = Math.floor(value / multiple) * multiple;
  return clamp(rounded, min, max);
}

/** The width/height rule in force: the multiple and the bounds on it. */
export interface DimensionBounds {
  multiple: number;
  minWidth: number;
  maxWidth: number;
  minHeight: number;
  maxHeight: number;
}

/** `limits` on the general `multiple`, or — with a reference video or a control
 * LoRA — on `referenceMultiple`, whose maxima are floored and minima raised onto
 * it so a rounded value stays inside the real limits. */
export function dimensionBounds(
  limits: Omit<DimensionBounds, "multiple">,
  multiple: number,
  referenceMultiple: number | null,
): DimensionBounds {
  const { minWidth, maxWidth, minHeight, maxHeight } = limits;
  if (referenceMultiple === null) return { multiple, minWidth, maxWidth, minHeight, maxHeight };
  const width = floorToMultiple(maxWidth, referenceMultiple, 0, maxWidth);
  const height = floorToMultiple(maxHeight, referenceMultiple, 0, maxHeight);
  return {
    multiple: referenceMultiple,
    minWidth: ceilToMultiple(minWidth, referenceMultiple, minWidth, width),
    maxWidth: width,
    minHeight: ceilToMultiple(minHeight, referenceMultiple, minHeight, height),
    maxHeight: height,
  };
}

/** The `num_frames` lattice: valid values are `step * n + offset`. LTX's is
 * {@link LTX_FRAME_GRID}; every base model's own is served in `GET /models`'
 * `base_models[].constraints.num_frames`. */
export interface FrameGrid {
  step: number;
  offset: number;
}

/** LTX's 8n+1 lattice — the default every grid-taking helper here falls back
 * to, so a caller that never heard of another engine (Chained, Edit, Batch)
 * keeps calling them unchanged. */
export const LTX_FRAME_GRID: Readonly<FrameGrid> = Object.freeze({ step: 8, offset: 1 });

/** LTX's width/height multiple — the size sliders' default step. */
export const LTX_DIMENSION_MULTIPLE = 64;

/** Snaps `raw` to the nearest valid `num_frames` value (`grid.step * n +
 * grid.offset`, LTX's 8n+1 by default), clamped to [min, max]. `min`/`max` are
 * expected to already be on the grid (`shell/generationConstraints.ts`'s
 * `frameLimitsFor` floors the ceiling onto it). */
export function snapNumFrames(raw: number, min: number, max: number, grid: FrameGrid = LTX_FRAME_GRID): number {
  const { step, offset } = grid;
  const minN = Math.round((min - offset) / step);
  const maxN = Math.round((max - offset) / step);
  const n = clamp(Math.round((raw - offset) / step), minN, maxN);
  return n * step + offset;
}

/** True iff `value` already sits on the `num_frames` grid (LTX's 8n+1 by
 * default). */
export function isValidNumFrames(value: number, grid: FrameGrid = LTX_FRAME_GRID): boolean {
  return Number.isInteger(value) && value >= grid.offset && (value - grid.offset) % grid.step === 0;
}

/** The largest value on `grid` that does not exceed `frames`, never below the
 * grid's first non-trivial point (`step + offset`, i.e. 9 for 8n+1). The
 * grid-generic form of `timeline/deriveDuration.ts`'s `floorToFrameGrid`. */
export function floorToGrid(frames: number, grid: FrameGrid = LTX_FRAME_GRID): number {
  const n = Math.max(1, Math.floor((frames - grid.offset) / grid.step));
  return n * grid.step + grid.offset;
}

/**
 * The generation frame rate's inclusive lower bound — and, with
 * {@link FRAME_RATE_MAX}, the single source of truth for every fps field's
 * `min`/`max` (Create's + Chain's shared `FrameRateSeedFields`, Retake's and
 * Outpainting's own inline inputs) as well as {@link snapFrameRate}'s clamp.
 *
 * ⚠ This range IS a frozen server constraint (`api/`'s `Field(ge=1.0, le=60.0)`
 * — a value outside it is a 422), unlike the INTEGER part, which is a UI policy
 * only; see {@link snapFrameRate}.
 */
export const FRAME_RATE_MIN = 1;
/** The generation frame rate's inclusive upper bound — see {@link FRAME_RATE_MIN}. */
export const FRAME_RATE_MAX = 60;

/**
 * The fps every form's lazy initializer falls back to when its seed resolves to
 * nothing at all (no right-click seed, and a config value that isn't usable).
 *
 * ⚠ **Cross-reference — keep these two in step**: this is deliberately the same
 * number as `modes/single/defaultConfig.ts`'s
 * `FALLBACK_APP_CONFIG.generation_defaults.frame_rate` (`24.0`, at line 44 of
 * that file). It is duplicated here rather than imported so this module stays
 * dependency-free (see the header), which means changing the config default
 * without changing this constant would leave the two disagreeing — a form whose
 * seed failed would then land on a different fps than a form that had no seed.
 * If you change one, change the other.
 */
export const FRAME_RATE_FALLBACK = 24;

/**
 * Snaps a frame rate to the integer the generation will actually run at:
 * `Math.round` then clamped into [{@link FRAME_RATE_MIN}, {@link FRAME_RATE_MAX}].
 * Returns `undefined` for every "no usable rate" shape at once — `null`,
 * `undefined`, a non-finite number, or a non-positive one — which is the signal
 * each caller turns into its own fallback (a seed falls through to the next
 * tier; a form setter falls back to {@link FRAME_RATE_MIN}).
 *
 * **Why integers (台帳 §3-71 / §3-72).** A non-integer fps that reaches a
 * generation request breaks two things downstream, both of which the backend
 * fix would have had to reach through frozen code:
 *  - §3-71: Chained's stage-2 audio tile re-assembly check accumulates rounding
 *    error and rejects perfectly ordinary clip lists with a 422 (`[257, 257]` at
 *    29.97 is the headline case — fine at 24 or 30).
 *  - §3-72: the mp4 writer truncates the fps to an integer, so a 29.97 request
 *    produces a file whose audio drifts further out of sync the longer it runs.
 * Snapping at every CLIENT entry point closes both reproduction paths without
 * touching the server.
 *
 * ⚠ **This is a UI policy, not an API constraint** — deliberately unlike the
 * width/height/`num_frames` rules this module's header describes, which are the
 * frozen `Docs/API_REFERENCE.md` §5.1 contract. The server's schema accepts any
 * float in [1, 60] (an engine may narrow it through `constraints.frame_rate`;
 * a fixed rate never reaches this function — see
 * `shell/generationConstraints.ts`'s `fixedFrameRate`); we choose to send only
 * whole numbers. The RANGE, on the other hand, really is the server's (see
 * {@link FRAME_RATE_MIN}), which is why out-of-range input is clamped here
 * rather than rejected.
 *
 * `Math.round` alone is deliberate: every frame rate that exists in practice
 * (29.97 → 30, 23.976 → 24, 59.94 → 60) lands on its intended integer in one
 * step, so a tolerance band would only add a branch for the values that miss.
 * (Note the sibling implementations in `mcp_server/` and `gradio_ui/` round the
 * same way but do NOT clamp — they pass out-of-range values through to the
 * server's own 422. Don't write a parity test that assumes otherwise.) Pure.
 */
export function snapFrameRate(fps: number | null | undefined): number | undefined {
  if (fps === null || fps === undefined || !Number.isFinite(fps) || fps <= 0) return undefined;
  return clamp(Math.round(fps), FRAME_RATE_MIN, FRAME_RATE_MAX);
}

export function framesToSeconds(numFrames: number, frameRate: number): number {
  if (frameRate <= 0) return 0;
  return numFrames / frameRate;
}

/** Formats a bare seconds value as `12.3s` (one decimal), for the IC-LoRA /
 * A2V source cards' duration readout. NOTE: distinct from
 * `KeyframeTimeline.tsx`'s own local `formatSeconds` (which serves the pin
 * labels) — don't conflate the two; this one is the whole-file-length label. */
export function formatSecondsLabel(seconds: number): string {
  return `${seconds.toFixed(1)}s`;
}

/** Formats "N frames ≈ X.X s @ fps" for the duration hint under the frames slider. */
export function formatDurationHint(numFrames: number, frameRate: number): string {
  const seconds = framesToSeconds(numFrames, frameRate);
  return `${numFrames} frames ≈ ${seconds.toFixed(1)}s @ ${frameRate}fps`;
}

/** True iff the prompt is non-empty (there is no upper length limit). */
export function isValidPrompt(prompt: string): boolean {
  return prompt.length >= 1;
}

/** True iff `nativeEvent` represents a stepper/slider-driven change on a
 * width/height `<input type="number">` (spinner arrow click, ↑/↓ key, or a
 * range slider's `input` event) rather than manual keyboard entry — the
 * former should snap to the nearest valid multiple, the latter should pass
 * through untouched while the user is mid-typing. In Chromium (WebView2's
 * engine), stepper/slider `input` events either aren't `InputEvent`s or have
 * a falsy `inputType`, while manual text edits carry a truthy `inputType`
 * such as `"insertText"` or `"deleteContentBackward"`. */
export function isStepEvent(nativeEvent: Event): boolean {
  const inputType = (nativeEvent as InputEvent).inputType;
  return inputType === undefined || inputType === null || inputType === "";
}

/** True iff `value` is an integer multiple of `multiple` within [min, max].
 * Used as a final send-time validation gate for width/height. */
export function isDimensionOnGrid(value: number, multiple: number, min: number, max: number): boolean {
  return Number.isInteger(value) && value % multiple === 0 && value >= min && value <= max;
}

/** True iff `value` is a valid `num_frames` on `grid` (LTX's 8n+1 by default,
 * via {@link isValidNumFrames})
 * within `[min, max]`. Used as a final send-time validation gate for
 * `num_frames` (Create's single field, and each of Chain's per-clip
 * durations) — the same "free-typed manual entry passes through unsnapped,
 * `isValid` gates the grid at submit time" role {@link isDimensionOnGrid}
 * plays for width/height. `min`/`max` are always caller-supplied (never
 * hardcoded here) since Create and Chain draw them from different config
 * sources (`limits.minNumFrames/maxNumFrames` vs. `MIN_CLIP_NUM_FRAMES`/
 * `MAX_CLIP_NUM_FRAMES`). */
export function isNumFramesOnGrid(value: number, min: number, max: number, grid: FrameGrid = LTX_FRAME_GRID): boolean {
  return isValidNumFrames(value, grid) && value >= min && value <= max;
}
