import "./OnOffToggle.css";

export interface OnOffToggleProps {
  ariaLabel: string;
  value: boolean;
  offLabel: string;
  onLabel: string;
  onChange: (on: boolean) => void;
  disabled?: boolean | undefined;
  onDisabled?: boolean | undefined;
  title?: string | undefined;
  onTitle?: string | undefined;
}

/** Shared two-button Off / On toggle (left Off, right On). Extracted from
 * `SettingsPanel.tsx` so other screens (such as `Toolbox > Prompts`) reuse the
 * exact same accessible `role="group"` / `aria-pressed` interaction and styling. */
export function OnOffToggle({
  ariaLabel,
  value,
  offLabel,
  onLabel,
  onChange,
  disabled,
  onDisabled,
  title,
  onTitle,
}: OnOffToggleProps) {
  const options: ReadonlyArray<{ on: boolean; label: string }> = [
    { on: false, label: offLabel },
    { on: true, label: onLabel },
  ];
  return (
    <div className="on-off-toggle" role="group" aria-label={ariaLabel}>
      {options.map(({ on, label }) => {
        const isDisabled = Boolean(disabled || (on && onDisabled));
        const buttonTitle = on ? (onTitle ?? title) : title;
        return (
          <button
            key={on ? "on" : "off"}
            type="button"
            className={`mode-tab${value === on ? " mode-tab--active" : ""}`}
            aria-pressed={value === on}
            disabled={isDisabled}
            title={buttonTitle}
            onClick={() => onChange(on)}
          >
            {label}
          </button>
        );
      })}
    </div>
  );
}
