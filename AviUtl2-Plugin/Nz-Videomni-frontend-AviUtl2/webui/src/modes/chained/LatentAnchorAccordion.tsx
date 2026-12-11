import { useId, useState } from "react";
import { useStrings } from "../../i18n/LanguageContext";
import { RangeSlider } from "../../shell/RangeSlider";
import { FloatSliderField } from "../single/FloatSliderField";
import { isStepEvent } from "../single/paramUtils";
import type { LatentAnchorView, RampSnapDirection } from "./latentAnchor";
import type { LatentAnchorControls } from "./useChainForm";
import "../../styles/formAccordion.css";
import "./LatentAnchorAccordion.css";

export interface LatentAnchorAccordionProps {
  view: LatentAnchorView;
  controls: LatentAnchorControls;
  /** The whole form is busy (a submission in flight): everything greys. */
  disabled?: boolean | undefined;
}

/**
 * 台帳 §1-308: the Latent anchor accordion (MiniMax H3 Chained's colour-creep
 * correction), rendered by `ChainedScreen` directly below the sampling
 * sliders' SHIFT (audio) row only while the server publishes
 * `constraints.chain.latent_anchor`. Presentation-only, like `NagAccordion`:
 * every value comes from `view`, every change goes through `controls`; the
 * one local state is the なじませ区間 field's in-progress drag.
 *
 * The heading's checkbox is a standalone input with an `aria-label`, NOT
 * wrapped in a `<label>`: a click on it is the input's own activation, so the
 * `<details>` does not toggle, while a click on the heading text does. While
 * the correction cannot be used the checkbox shows unchecked and greyed, and
 * the reason is a line of text at the top of the body (owner, 2026-12-11: a
 * hover did not show over the greyed checkbox), which the checkbox's
 * `aria-describedby` points at. The line follows `view.unavailableReason`
 * alone, not a busy form's `disabled`. `<details>` is uncontrolled and starts
 * closed, as `NagAccordion` does, so the line is seen once it is opened.
 */
export function LatentAnchorAccordion({ view, controls, disabled = false }: LatentAnchorAccordionProps) {
  const strings = useStrings();
  const t = strings.chained.latentAnchor;
  const reasonId = useId();
  const reason = view.unavailableReason !== null ? t.unavailable[view.unavailableReason] : null;
  const usable = view.unavailableReason === null;
  const off = !view.active || disabled;
  const { stops } = view.window;

  return (
    <details className="form-accordion latent-anchor-accordion">
      <summary className="form-accordion-summary latent-anchor-summary">
        <span
          className="latent-anchor-toggle"
          // A click on the span's own edge (not on the input) must not toggle the accordion either.
          onClick={(e) => {
            if (e.target === e.currentTarget) e.preventDefault();
          }}
        >
          <input
            type="checkbox"
            aria-label={t.enableLabel}
            aria-describedby={reason !== null ? reasonId : undefined}
            checked={view.enabled && usable}
            disabled={!usable || disabled}
            onChange={(e) => controls.setEnabled(e.target.checked)}
            // Enter on the focused checkbox would otherwise reach the summary and toggle it.
            onKeyDown={(e) => {
              if (e.key === "Enter") e.preventDefault();
            }}
          />
        </span>
        <span className="latent-anchor-heading" title={t.headingHint}>
          {t.heading}
        </span>
      </summary>
      <div className="form-accordion-body">
        {reason !== null && (
          <p id={reasonId} className="latent-anchor-reason">
            {reason}
          </p>
        )}
        <FloatSliderField
          inline
          label={t.strengthLabel}
          title={t.strengthHint}
          value={view.strength}
          min={view.strengthRange.min}
          max={view.strengthRange.max}
          step={view.strengthRange.step}
          disabled={off}
          onChange={controls.setStrength}
        />
        <RampEndField
          label={t.rampLabel}
          // The hint's frame count is the served ramp_end_frame minimum - 1 (22 today), not a literal.
          title={t.rampHint(view.rampRange.min - 1)}
          value={view.rampEndFrame}
          max={view.rampSliderMax}
          disabled={off || view.rampFixed}
          onCommit={controls.commitRampEndFrame}
        />
        <div className="field field-inline latent-anchor-window" title={t.windowHint}>
          <span className="field-label">{t.windowLabel}</span>
          <RangeSlider
            stops={stops}
            low={view.window.low}
            high={view.window.high}
            minSpan={view.windowMinFrames}
            disabled={off || view.window.fixed}
            onChange={controls.setWindow}
            lowLabel={t.windowStartLabel}
            highLabel={t.windowEndLabel}
            lowValueText={(index) => t.frameValueText((stops[index] ?? 0) + 1)}
            highValueText={(index) => t.frameValueText(stops[index] ?? 0)}
          />
          <span className="latent-anchor-window-text">{t.windowRangeText(view.window.start, view.window.end)}</span>
        </div>
        <div className="latent-anchor-caps">
          <span className="field-label">{t.capHeading}</span>
          <div className="latent-anchor-cap-row">
            <FloatSliderField
              inline
              label={t.capContrastLabel}
              title={t.capContrastHint}
              value={view.capContrastPct}
              min={view.capContrastRange.min}
              max={view.capContrastRange.max}
              step={view.capContrastRange.step}
              disabled={off}
              onChange={controls.setCapContrastPct}
            />
            <span className="latent-anchor-unit">%</span>
          </div>
          <div className="latent-anchor-cap-row">
            <FloatSliderField
              inline
              label={t.capColorLabel}
              title={t.capColorHint}
              value={view.capColorPct}
              min={view.capColorRange.min}
              max={view.capColorRange.max}
              step={view.capColorRange.step}
              disabled={off}
              onChange={controls.setCapColorPct}
            />
            <span className="latent-anchor-unit">%</span>
          </div>
        </div>
      </div>
    </details>
  );
}

interface RampEndFieldProps {
  label: string;
  title: string;
  /** The value shown and sent (already fitted to the clips). */
  value: number;
  /** F: the slider runs over `[0, max]`. */
  max: number;
  disabled: boolean;
  onCommit: (value: number, direction?: RampSnapDirection) => void;
}

/**
 * なじませ区間: a 0..F frame slider + number, wired like `DurationField`'s
 * `onCommit` (slider release / keyup / blur, number blur / Enter / stepper).
 * While a thumb is dragged (or a number typed) the raw value is held here and
 * shown as it is; once let go it goes to the form, which snaps it
 * (`latentAnchor.snapRampEndFrame`), and the field shows the form's value
 * again. A one-step keyboard / stepper edit passes its direction, so a step up
 * reaches the next latent instead of snapping back. Nothing is committed when
 * nothing moved (a focus pass), so a value the clips have clamped is not
 * written over the user's own.
 */
function RampEndField({ label, title, value, max, disabled, onCommit }: RampEndFieldProps) {
  const [draft, setDraft] = useState<number | null>(null);
  const shown = draft ?? value;
  const directionOf = (raw: number): RampSnapDirection | undefined =>
    raw > value ? "up" : raw < value ? "down" : undefined;
  const commit = (raw: number, direction?: RampSnapDirection) => {
    setDraft(null);
    onCommit(raw, direction);
  };
  const commitDraft = (raw: number, direction?: RampSnapDirection) => {
    if (draft !== null) commit(raw, direction);
  };
  return (
    <label className="field field-inline latent-anchor-ramp" title={title}>
      <span className="field-label">{label}</span>
      <input
        type="range"
        min={0}
        max={max}
        step={1}
        value={shown}
        disabled={disabled}
        onChange={(e) => setDraft(Number(e.target.value))}
        onPointerUp={(e) => commitDraft(Number(e.currentTarget.value))}
        onKeyUp={(e) => {
          const raw = Number(e.currentTarget.value);
          commitDraft(raw, directionOf(raw));
        }}
        onBlur={(e) => commitDraft(Number(e.currentTarget.value))}
      />
      <input
        type="number"
        min={0}
        max={max}
        step={1}
        value={shown}
        disabled={disabled}
        onChange={(e) => {
          const raw = Number(e.target.value);
          // A stepper click / arrow key is a self-contained commit (DurationField's rule).
          if (isStepEvent(e.nativeEvent)) commit(raw, directionOf(raw));
          else setDraft(raw);
        }}
        onBlur={(e) => commitDraft(Number(e.currentTarget.value))}
        onKeyDown={(e) => {
          if (e.key === "Enter") commitDraft(Number(e.currentTarget.value));
        }}
      />
    </label>
  );
}
