import { useStrings } from "../../i18n/LanguageContext";
import type { DynamicPromptsSettings } from "../../shell/dynamicPromptsSettings";
import { OnOffToggle } from "../../shell/OnOffToggle";

export interface PromptsSectionProps {
  settings: DynamicPromptsSettings;
  onEnabledChange: (value: boolean) => void;
  onLinkSeedChange: (value: boolean) => void;
  onWriteTemplateToMetadataChange: (value: boolean) => void;
}

/** `Toolbox > Prompts` sub-tab panel: Dynamic Prompts settings (Off / On,
 * seed linkage, metadata template recording) plus wildcards/syntax guidance. */
export function PromptsSection({
  settings,
  onEnabledChange,
  onLinkSeedChange,
  onWriteTemplateToMetadataChange,
}: PromptsSectionProps) {
  const t = useStrings().toolbox.prompts;
  const subOptionsDisabled = !settings.enabled;

  return (
    <section className="toolbox-section">
      <h2 className="toolbox-section-heading">{t.heading}</h2>

      <div className="toolbox-field">
        <OnOffToggle
          ariaLabel={t.toggleAriaLabel}
          value={settings.enabled}
          offLabel={t.off}
          onLabel={t.on}
          onChange={onEnabledChange}
        />
      </div>

      <div className="toolbox-field">
        <label className="field field-inline">
          <input
            type="checkbox"
            checked={settings.linkSeed}
            disabled={subOptionsDisabled}
            onChange={(e) => onLinkSeedChange(e.target.checked)}
          />
          <span className="field-label">{t.linkSeedLabel}</span>
        </label>
        <p className="field-hint">{t.linkSeedHint}</p>
      </div>

      <div className="toolbox-field">
        <label className="field field-inline">
          <input
            type="checkbox"
            checked={settings.writeTemplateToMetadata}
            disabled={subOptionsDisabled}
            onChange={(e) => onWriteTemplateToMetadataChange(e.target.checked)}
          />
          <span className="field-label">{t.writeTemplateLabel}</span>
        </label>
        <p className="field-hint">{t.writeTemplateHint}</p>
      </div>

      <div className="toolbox-field">
        <p className="field-label">{t.guideHeading}</p>
        <p className="field-hint">{t.wildcardsNote}</p>
        <p className="field-hint">{t.syntaxNote}</p>
        <p className="field-hint">{t.tokenCounterNote}</p>
      </div>
    </section>
  );
}
