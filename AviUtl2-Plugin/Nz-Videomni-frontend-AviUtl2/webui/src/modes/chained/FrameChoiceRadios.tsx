import { useId } from "react";
import { useStrings } from "../../i18n/LanguageContext";

export interface FrameChoiceRadiosProps {
  label: string;
  /** The served range: one radio per `step` from `min` to `max`. */
  limits: { min: number; max: number; step: number };
  value: number;
  disabled: boolean;
  /** Turns each frame count into the seconds shown beside it. */
  fps: number;
  onChange: (frames: number) => void;
}

/** A frame count picked from a few served values (MiniMax H3's clip overlap
 * and carried-over frames). */
export function FrameChoiceRadios({ label, limits, value, disabled, fps, onChange }: FrameChoiceRadiosProps) {
  const strings = useStrings();
  // Per instance: radios sharing a `name` merge into one document-wide group.
  const id = useId();
  const choices: number[] = [];
  for (let frames = limits.min; frames <= limits.max; frames += limits.step) choices.push(frames);

  return (
    <div className="field" role="radiogroup" aria-labelledby={`${id}-label`}>
      <span id={`${id}-label`} className="field-label">
        {label}
      </span>
      <div className="batch-radio-row">
        {choices.map((frames) => (
          <label key={frames} className="field field-inline">
            <input
              type="radio"
              name={`${id}-frames`}
              value={frames}
              checked={value === frames}
              disabled={disabled}
              onChange={() => onChange(frames)}
            />
            <span>{strings.chained.framesReadout(frames, frames / fps)}</span>
          </label>
        ))}
      </div>
    </div>
  );
}
