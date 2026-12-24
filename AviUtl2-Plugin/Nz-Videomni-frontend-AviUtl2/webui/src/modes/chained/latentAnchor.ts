/**
 * Latent anchor (MiniMax H3 Chained, 台帳 §1-308): the frame <-> latent mapping
 * and the value rules the Chained form needs, mirrored from the backend's
 * `h3_chain_math.py` (`h3_latent_of_frame`, `h3_latent_first_frame`,
 * `latent_anchor_ramp_range`, `latent_anchor_window_stops`,
 * `resolve_latent_anchor_defaults`). The server stays the judge (its 422s are
 * `latent_anchor_violation`); this copy only lets the form show and send values
 * the server accepts. `latentAnchor.test.ts` checks it against the backend's
 * shared table (`tests/test_h3_chain_math.py`'s `LATENT_ANCHOR_TABLE`).
 *
 * Every number that is a rule (17, 51, 56, the defaults) comes from the served
 * `constraints.chain.latent_anchor` ({@link LatentAnchorRules}), except the
 * ramp's floor and margin, which follow the clips' overlap
 * ({@link latentAnchorRulesForOverlap}); only H3's VAE geometry (a 17-frame block is 5
 * latents: its first frame alone, then four of 4 frames) is fixed here.
 *
 * Frames are counted from 1 in the request (`ramp_end_frame`,
 * `anchor_start_frame`, `anchor_end_frame`, inclusive) and from 0 in the two
 * mapping functions, exactly as in the Python module. Pure; no React.
 */
import type { SamplingParamConstraint } from "../../api/types";
import type { RecipeLatentAnchor } from "../../recipe/recipe";
import { clamp } from "../single/paramUtils";

/** The served `constraints.chain.latent_anchor`, in the form's vocabulary
 * (`shell/generationConstraints.ts` flattens it). */
export interface LatentAnchorRules {
  strength: SamplingParamConstraint;
  capContrastPct: SamplingParamConstraint;
  capColorPct: SamplingParamConstraint;
  /** `ramp_end_frame` runs over `[min, max(min, F - maxMargin)]`; `default` is
   * clamped into that range (F: {@link latentAnchorRampBasis}). */
  rampEndFrame: { min: number; default: number; maxMargin: number };
  /** The window sits on `step` frames of clip 1 (its end may also be the
   * clip's last frame), is at least `minFrames` long, and is the whole clip
   * when clip 1 is under `fixedBelow` frames. */
  anchorWindow: { step: number; minFrames: number; fixedBelow: number };
  formulaVersion: number;
}

/** The served rules for an overlap of `overlap` frames: the ramp starts right
 * after the overlap and leaves it free at the end (the served floor and margin
 * are the 22-frame overlap's). */
export function latentAnchorRulesForOverlap(rules: LatentAnchorRules, overlap: number): LatentAnchorRules {
  return { ...rules, rampEndFrame: { ...rules.rampEndFrame, min: overlap + 1, maxMargin: overlap } };
}

/** `POST /generate/chain`'s `latent_anchor` as the form sends it: all six keys,
 * in the server's `LATENT_ANCHOR_FIELDS` order. */
export interface LatentAnchorRequestValues {
  strength: number;
  ramp_end_frame: number;
  anchor_start_frame: number;
  anchor_end_frame: number;
  cap_contrast_pct: number;
  cap_color_pct: number;
}

/** H3's frame grid step (17n+5) — one block of {@link LATENTS_PER_BLOCK} latents. */
const FRAMES_PER_BLOCK = 17;
const LATENTS_PER_BLOCK = 5;
/** Frames per latent past a block's first frame (16 / 4). */
const FRAMES_PER_LATENT = (FRAMES_PER_BLOCK - 1) / (LATENTS_PER_BLOCK - 1);

function wholeFrame(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 0) throw new RangeError(`${name} must be an integer >= 0 (${value})`);
  return value;
}

/** The video latent holding 0-based pixel frame `frame` (`h3_latent_of_frame`):
 * with `b = frame // 17` and `pos = frame % 17`, `5b` at `pos = 0`, else
 * `5b + 1 + (pos - 1) // 4`. */
export function h3LatentOfFrame(frame: number): number {
  const f = wholeFrame(frame, "frame");
  const b = Math.floor(f / FRAMES_PER_BLOCK);
  const pos = f % FRAMES_PER_BLOCK;
  const base = LATENTS_PER_BLOCK * b;
  return pos === 0 ? base : base + 1 + Math.floor((pos - 1) / FRAMES_PER_LATENT);
}

/** The first 0-based pixel frame of video latent `latent`
 * (`h3_latent_first_frame`): `17b` for `latent = 5b`, else `17b + 1 + 4 (r - 1)`
 * for `latent = 5b + r`. */
export function h3LatentFirstFrame(latent: number): number {
  const j = wholeFrame(latent, "latent");
  const b = Math.floor(j / LATENTS_PER_BLOCK);
  const r = j % LATENTS_PER_BLOCK;
  const base = FRAMES_PER_BLOCK * b;
  return r === 0 ? base : base + 1 + FRAMES_PER_LATENT * (r - 1);
}

/** F: the shortest clip from clip 2 on, or clip 1's length when it is the only
 * clip (`latent_anchor_ramp_basis`). `0` for an empty list. */
export function latentAnchorRampBasis(clipFrames: readonly number[]): number {
  if (clipFrames.length === 0) return 0;
  return clipFrames.length > 1 ? Math.min(...clipFrames.slice(1)) : clipFrames[0]!;
}

/** `ramp_end_frame`'s range `[min, max(min, F - maxMargin)]`, 1-based and
 * inclusive (`latent_anchor_ramp_range`). */
export function latentAnchorRampRange(
  clipFrames: readonly number[],
  rules: LatentAnchorRules["rampEndFrame"],
): { min: number; max: number } {
  return latentAnchorRampRangeFor(latentAnchorRampBasis(clipFrames), rules);
}

/** {@link latentAnchorRampRange} for an already-known F. */
export function latentAnchorRampRangeFor(
  f: number,
  rules: LatentAnchorRules["rampEndFrame"],
): { min: number; max: number } {
  return { min: rules.min, max: Math.max(rules.min, f - rules.maxMargin) };
}

/** The anchor window's boundaries on clip 1 (`firstFrames` = F1 frames):
 * `[0, step, ..., step * a, F1]` (`latent_anchor_window_stops`). A window
 * `[start, end]` runs from one boundary + 1 to a later one. */
export function latentAnchorWindowStops(firstFrames: number, step: number): number[] {
  if (!Number.isInteger(firstFrames) || firstFrames < 1) return [0];
  const stops: number[] = [];
  for (let s = 0; s < firstFrames; s += step) stops.push(s);
  stops.push(firstFrames);
  return stops;
}

/** The server's defaults for these clips (`resolve_latent_anchor_defaults`
 * with every value omitted): `ramp_end_frame` = `max(min, min(default,
 * F - maxMargin))`, the window clip 1's whole length. */
export function resolveLatentAnchorDefaults(
  clipFrames: readonly number[],
  rules: LatentAnchorRules,
): LatentAnchorRequestValues {
  const f = latentAnchorRampBasis(clipFrames);
  const ramp = rules.rampEndFrame;
  return {
    strength: rules.strength.default,
    ramp_end_frame: Math.max(ramp.min, Math.min(ramp.default, f - ramp.maxMargin)),
    anchor_start_frame: 1,
    anchor_end_frame: clipFrames[0] ?? 0,
    cap_contrast_pct: rules.capContrastPct.default,
    cap_color_pct: rules.capColorPct.default,
  };
}

/** Which way a keyboard / stepper edit moved the value (see
 * {@link snapRampEndFrame}). */
export type RampSnapDirection = "up" | "down";

/**
 * The value `ramp_end_frame` settles on once the thumb is let go (owner
 * decision, 裁定 117 ③・⑥): at or below `min - 1`
 * -> `min`; at or above `max` -> `max` (shown as it is); otherwise the first
 * frame of the latent that holds it (1-based `v` -> latent of 0-based `v - 1`
 * -> that latent's first frame + 1, so 70 stays 70). With `max <= min` the
 * value is `min`, fixed.
 *
 * `direction: "up"` is for a one-step keyboard / stepper increase: snapping
 * such a value back to the start of the latent it is in would undo the step,
 * so it moves to the NEXT latent's first frame instead. Pointer releases and
 * typed values pass no direction (the rule above as it is).
 */
export function snapRampEndFrame(
  value: number,
  range: { min: number; max: number },
  direction?: RampSnapDirection,
): number {
  const { min, max } = range;
  if (max <= min || !Number.isFinite(value)) return min;
  const v = Math.round(value);
  if (v < min) return min;
  if (v >= max) return max;
  const latent = h3LatentOfFrame(v - 1);
  let first = h3LatentFirstFrame(latent) + 1;
  if (direction === "up" && first < v) first = h3LatentFirstFrame(latent + 1) + 1;
  return Math.min(max, Math.max(min, first));
}

/** The user's window: a start frame (`step * m + 1`) and an end that is a
 * frame number (a multiple of `step`) or `"last"` — clip 1's last frame,
 * following its length. */
export interface LatentAnchorWindowChoice {
  start: number;
  end: number | "last";
}

/** The window the form shows and sends for clip 1's CURRENT length. */
export interface LatentAnchorWindow {
  /** The boundaries the two thumbs move over ({@link latentAnchorWindowStops}). */
  stops: number[];
  /** The thumbs' stop indices: `start = stops[low] + 1`, `end = stops[high]`. */
  low: number;
  high: number;
  start: number;
  end: number;
  /** Clip 1 is under `fixedBelow` frames: the whole clip, not adjustable. */
  fixed: boolean;
}

/**
 * Fits the user's window `choice` onto clip 1's current length `f1` (DEVLOG §194.2,
 * Clip 1 が縮んだとき). Under `fixedBelow` frames the
 * window is the whole clip. Otherwise an end past `f1` (or `"last"`) is the last
 * frame, and a start that no longer leaves `minFrames` before that end moves to
 * the largest boundary that does. An end within the first `carriedFrames`
 * frames (a source video's own, which cannot be the reference) moves to the
 * first boundary past them. The choice itself is not changed, so a clip that
 * grows back gets the user's window back.
 */
export function fitLatentAnchorWindow(
  choice: LatentAnchorWindowChoice,
  f1: number,
  rules: LatentAnchorRules["anchorWindow"],
  carriedFrames = 0,
): LatentAnchorWindow {
  const stops = latentAnchorWindowStops(f1, rules.step);
  const lastIndex = stops.length - 1;
  if (f1 < rules.fixedBelow) {
    return { stops, low: 0, high: lastIndex, start: 1, end: Math.max(0, f1), fixed: true };
  }
  const endIndex = choice.end === "last" || choice.end >= f1 ? -1 : stops.indexOf(choice.end);
  let high = endIndex < 0 ? lastIndex : endIndex;
  // An end too early for any window moves to the first boundary that holds one (none: the last).
  const minEnd = Math.max(rules.minFrames, carriedFrames + 1);
  if (stops[high]! < minEnd) {
    const first = stops.findIndex((s) => s >= minEnd);
    high = first < 0 ? lastIndex : first;
  }
  // A start that is not on a boundary (never produced by the slider) falls back to the first one.
  let low = Math.max(0, stops.indexOf(choice.start - 1));
  if (stops[high]! - stops[low]! < rules.minFrames) {
    low = 0;
    for (let i = high - 1; i >= 0; i -= 1) {
      if (stops[high]! - stops[i]! >= rules.minFrames) {
        low = i;
        break;
      }
    }
  }
  return { stops, low, high, start: stops[low]! + 1, end: stops[high]!, fixed: false };
}

/** The user's choice for thumbs at stop indices `low` / `high`: the last stop
 * is `"last"`, so the end follows clip 1's length from then on. */
export function latentAnchorWindowChoiceOf(stops: readonly number[], low: number, high: number): LatentAnchorWindowChoice {
  return { start: stops[low]! + 1, end: high >= stops.length - 1 ? "last" : stops[high]! };
}

/** The user's settings, as the form keeps them (DEVLOG §194.2). They
 * stay as they were while the correction cannot be used, and are put back to
 * {@link latentAnchorInitialSettings} on a base-model switch. */
export interface LatentAnchorSettings {
  /** The heading's checkbox (UI default on; the API default is off). */
  enabled: boolean;
  strength: number;
  /** The last committed なじませ区間 (1-based), before it is fitted to the clips. */
  rampEndFrame: number;
  window: LatentAnchorWindowChoice;
  capContrastPct: number;
  capColorPct: number;
}

/** The settings a fresh form (or a base-model switch) starts from: the served
 * defaults, the whole of clip 1 as the window, and the checkbox on. Without
 * served rules the accordion is not shown and nothing is sent, so the numbers
 * then only keep the shape filled. */
export function latentAnchorInitialSettings(rules: LatentAnchorRules | null): LatentAnchorSettings {
  return {
    enabled: true,
    strength: rules?.strength.default ?? 1,
    rampEndFrame: rules?.rampEndFrame.default ?? 0,
    window: { start: 1, end: "last" },
    capContrastPct: rules?.capContrastPct.default ?? 0,
    capColorPct: rules?.capColorPct.default ?? 0,
  };
}

/** The settings that repeat a recorded video's correction; `null` (not used)
 * leaves the checkbox off. A window end on clip 1's last frame follows that
 * clip's length. {@link latentAnchorView} fits the frame numbers to the clips. */
export function latentAnchorSettingsFrom(
  rules: LatentAnchorRules | null,
  recorded: RecipeLatentAnchor | null,
  firstClipFrames: number | null,
): LatentAnchorSettings {
  const initial = latentAnchorInitialSettings(rules);
  if (!rules || !recorded) return { ...initial, enabled: false };
  const within = (value: number | null, range: SamplingParamConstraint) =>
    clamp(value ?? range.default, range.min, range.max);
  return {
    enabled: true,
    strength: within(recorded.strength, rules.strength),
    rampEndFrame: recorded.rampEndFrame ?? initial.rampEndFrame,
    window: {
      start: recorded.start ?? initial.window.start,
      end: recorded.end === null || recorded.end === firstClipFrames ? "last" : recorded.end,
    },
    capContrastPct: Math.round(within(recorded.capContrastPct, rules.capContrastPct)),
    capColorPct: Math.round(within(recorded.capColorPct, rules.capColorPct)),
  };
}

/** Why the correction cannot run on this chain, in the server's order
 * (`latent_anchor_violation`: retake, pi-H3, one clip — a retake never
 * comes from the Chained screen). A V2V source video is no reason
 * (裁定 120: the server leaves the carried-over frames out of the window). */
export type LatentAnchorUnavailableReason = "piH3" | "singleClip";

/** What the accordion shows and the request carries, for the current chain. */
export interface LatentAnchorView {
  /** The user's checkbox, kept while the correction cannot be used. */
  enabled: boolean;
  /** Non-null: greyed (the checkbox shows unchecked) with this reason. */
  unavailableReason: LatentAnchorUnavailableReason | null;
  /** Checked AND usable: the request carries `latent_anchor`. */
  active: boolean;
  strength: number;
  strengthRange: SamplingParamConstraint;
  /** なじませ区間 as shown and sent (fitted to the clips' current lengths). */
  rampEndFrame: number;
  /** The values `ramp_end_frame` may take: `[min, max(min, F - margin)]`. */
  rampRange: { min: number; max: number };
  /** F, the slider's upper end (it runs from 0). */
  rampSliderMax: number;
  /** F - margin is below `min`: fixed at `min`, greyed. */
  rampFixed: boolean;
  window: LatentAnchorWindow;
  windowMinFrames: number;
  capContrastPct: number;
  capContrastRange: SamplingParamConstraint;
  capColorPct: number;
  capColorRange: SamplingParamConstraint;
}

/** The chain facts the view depends on (primitives, so a caller can memoize on them). */
export interface LatentAnchorChainFacts {
  /** Clip 1's length (F1). */
  firstClipFrames: number;
  /** F ({@link latentAnchorRampBasis}). */
  rampBasis: number;
  clipCount: number;
  /** A pi-H3 choice other than off (`accelerationRequestFields`' condition). */
  piH3On: boolean;
  /** Clip 1's leading frames that are a source video's own (0 = none). */
  carriedFrames: number;
}

/** The first reason the correction cannot be used, or `null`. */
export function latentAnchorUnavailableReason(facts: LatentAnchorChainFacts): LatentAnchorUnavailableReason | null {
  if (facts.piH3On) return "piH3";
  if (facts.clipCount < 2) return "singleClip";
  return null;
}

/** Builds the {@link LatentAnchorView} from the user's settings and the chain. */
export function latentAnchorView(
  rules: LatentAnchorRules,
  settings: LatentAnchorSettings,
  facts: LatentAnchorChainFacts,
): LatentAnchorView {
  const unavailableReason = latentAnchorUnavailableReason(facts);
  const rampRange = latentAnchorRampRangeFor(facts.rampBasis, rules.rampEndFrame);
  return {
    enabled: settings.enabled,
    unavailableReason,
    active: settings.enabled && unavailableReason === null,
    strength: settings.strength,
    strengthRange: rules.strength,
    rampEndFrame: snapRampEndFrame(settings.rampEndFrame, rampRange),
    rampRange,
    rampSliderMax: Math.max(rampRange.max, facts.rampBasis),
    rampFixed: rampRange.max <= rampRange.min,
    window: fitLatentAnchorWindow(settings.window, facts.firstClipFrames, rules.anchorWindow, facts.carriedFrames),
    windowMinFrames: rules.anchorWindow.minFrames,
    capContrastPct: settings.capContrastPct,
    capContrastRange: rules.capContrastPct,
    capColorPct: settings.capColorPct,
    capColorRange: rules.capColorPct,
  };
}

/** The request's `latent_anchor` for `view`, or `null` while it is not active. */
export function latentAnchorRequestOf(view: LatentAnchorView | null): LatentAnchorRequestValues | null {
  if (!view || !view.active) return null;
  return {
    strength: view.strength,
    ramp_end_frame: view.rampEndFrame,
    anchor_start_frame: view.window.start,
    anchor_end_frame: view.window.end,
    cap_contrast_pct: view.capContrastPct,
    cap_color_pct: view.capColorPct,
  };
}
