import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { en, LANG_STORAGE_KEY } from "../../i18n/strings";
import { DYNAMIC_PROMPTS_DEFAULTS } from "../../shell/dynamicPromptsSettings";
import type { DynamicPromptsSettings } from "../../shell/dynamicPromptsSettings";
import { PromptsSection } from "./PromptsSection";

function renderSection(
  settings: DynamicPromptsSettings = DYNAMIC_PROMPTS_DEFAULTS,
  overrides: {
    onEnabledChange?: (value: boolean) => void;
    onLinkSeedChange?: (value: boolean) => void;
    onWriteTemplateToMetadataChange?: (value: boolean) => void;
    lang?: "en" | "ja";
  } = {},
) {
  window.localStorage.setItem(LANG_STORAGE_KEY, overrides.lang ?? "en");
  const onEnabledChange = overrides.onEnabledChange ?? vi.fn();
  const onLinkSeedChange = overrides.onLinkSeedChange ?? vi.fn();
  const onWriteTemplateToMetadataChange = overrides.onWriteTemplateToMetadataChange ?? vi.fn();

  const view = render(
    <LanguageProvider>
      <PromptsSection
        settings={settings}
        onEnabledChange={onEnabledChange}
        onLinkSeedChange={onLinkSeedChange}
        onWriteTemplateToMetadataChange={onWriteTemplateToMetadataChange}
      />
    </LanguageProvider>,
  );

  return {
    ...view,
    onEnabledChange,
    onLinkSeedChange,
    onWriteTemplateToMetadataChange,
  };
}

describe("PromptsSection (Toolbox > Prompts)", () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  it("enables both checkboxes when Dynamic prompts is On and forwards clicks to callbacks", async () => {
    const user = userEvent.setup();
    const { onEnabledChange, onLinkSeedChange, onWriteTemplateToMetadataChange } = renderSection({
      enabled: true,
      linkSeed: false,
      writeTemplateToMetadata: true,
    });

    const group = screen.getByRole("group", { name: en.toolbox.prompts.toggleAriaLabel });
    const [offBtn, onBtn] = within(group).getAllByRole("button");
    expect(offBtn).toHaveAttribute("aria-pressed", "false");
    expect(onBtn).toHaveAttribute("aria-pressed", "true");

    const linkSeed = screen.getByRole("checkbox", { name: en.toolbox.prompts.linkSeedLabel });
    const writeTemplate = screen.getByRole("checkbox", { name: en.toolbox.prompts.writeTemplateLabel });
    expect(linkSeed).toBeEnabled();
    expect(writeTemplate).toBeEnabled();

    await user.click(linkSeed);
    expect(onLinkSeedChange).toHaveBeenCalledWith(true);

    await user.click(writeTemplate);
    expect(onWriteTemplateToMetadataChange).toHaveBeenCalledWith(false);

    await user.click(offBtn!);
    expect(onEnabledChange).toHaveBeenCalledWith(false);
  });
});
