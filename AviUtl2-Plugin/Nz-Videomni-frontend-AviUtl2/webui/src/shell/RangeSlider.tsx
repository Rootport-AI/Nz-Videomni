import "./RangeSlider.css";

export interface RangeSliderProps {
  /** The boundaries the thumbs stop on, ascending (e.g. `[0, 17, …, 238, 243]`;
   * the gaps may differ — the last one usually does). The thumbs move over
   * their INDICES, so every stop is one keyboard step whatever its gap. */
  stops: readonly number[];
  /** The left thumb's stop index. */
  low: number;
  /** The right thumb's stop index. */
  high: number;
  /** The least `stops[high] - stops[low]` the thumbs may leave between them,
   * judged in the stops' own unit (frames), not in indices. */
  minSpan: number;
  /** Fired with both indices whenever a thumb moves; the moved one is already
   * held where it keeps `minSpan` to the other (the thumbs never cross). */
  onChange: (low: number, high: number) => void;
  disabled?: boolean | undefined;
  /** The thumbs' accessible names. */
  lowLabel: string;
  highLabel: string;
  /** Each thumb's `aria-valuetext` for a stop index (what a screen reader says
   * instead of the bare index — e.g. the frame number). */
  lowValueText: (index: number) => string;
  highValueText: (index: number) => string;
}

/** The largest left index that still leaves `minSpan` to the right thumb at `high`. */
function maxLowFor(stops: readonly number[], high: number, minSpan: number): number {
  for (let i = high - 1; i >= 0; i -= 1) {
    if (stops[high]! - stops[i]! >= minSpan) return i;
  }
  return 0;
}

/** The smallest right index that still leaves `minSpan` to the left thumb at `low`. */
function minHighFor(stops: readonly number[], low: number, minSpan: number): number {
  for (let i = low + 1; i < stops.length; i += 1) {
    if (stops[i]! - stops[low]! >= minSpan) return i;
  }
  return stops.length - 1;
}

/**
 * A two-thumb slider over a list of uneven stops (台帳 §1-308, the Latent
 * anchor's 色調の基準区間). Two plain `<input type="range">` over the stop
 * indices, laid on one track, so keyboard and screen-reader handling stay the
 * browser's own — the arrangement and CSS approach of `jobs/ThresholdRange.tsx`
 * (Alpha Gen's 0..255 pair), copied rather than shared so that component's DOM
 * and class names stay exactly as they are. Unlike it, the gap the thumbs must
 * keep is a minimum width in the stops' unit, and each thumb reads its value
 * out through `aria-valuetext`.
 */
export function RangeSlider({
  stops,
  low,
  high,
  minSpan,
  onChange,
  disabled = false,
  lowLabel,
  highLabel,
  lowValueText,
  highValueText,
}: RangeSliderProps) {
  const last = Math.max(0, stops.length - 1);
  const span = last > 0 ? last : 1;
  const leftPct = (low / span) * 100;
  const rightPct = ((last - high) / span) * 100;
  // Where the thumbs come close, only the upper input can be grabbed: lift the
  // left one in the upper half, so a pair pushed to the right end can still be
  // pulled apart (and the right one, on top by default, at the left end).
  const leftOnTop = low > span / 2;
  return (
    <div className={`range-slider${disabled ? " range-slider--disabled" : ""}`}>
      <div className="range-slider-track" aria-hidden="true">
        <div className="range-slider-fill" style={{ left: `${leftPct}%`, right: `${rightPct}%` }} />
      </div>
      <input
        type="range"
        className={`range-slider-input${leftOnTop ? " range-slider-input--top" : ""}`}
        min={0}
        max={last}
        step={1}
        value={low}
        disabled={disabled}
        aria-label={lowLabel}
        aria-valuetext={lowValueText(low)}
        onChange={(e) => onChange(Math.min(Number(e.target.value), maxLowFor(stops, high, minSpan)), high)}
      />
      <input
        type="range"
        className="range-slider-input"
        min={0}
        max={last}
        step={1}
        value={high}
        disabled={disabled}
        aria-label={highLabel}
        aria-valuetext={highValueText(high)}
        onChange={(e) => onChange(low, Math.max(Number(e.target.value), minHighFor(stops, low, minSpan)))}
      />
    </div>
  );
}
