import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { en, ja, LANG_STORAGE_KEY } from "../../i18n/strings";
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

  it("renders Off left and On right, and disables both sub-option checkboxes while Off", () => {
    renderSection(DYNAMIC_PROMPTS_DEFAULTS);

    expect(screen.getByRole("heading", { name: en.toolbox.prompts.heading })).toBeInTheDocument();

    const group = screen.getByRole("group", { name: en.toolbox.prompts.toggleAriaLabel });
    const buttons = within(group).getAllByRole("button");
    expect(buttons.map((b) => b.textContent)).toEqual(["Off", "On"]);
    expect(buttons[0]).toHaveAttribute("aria-pressed", "true");
    expect(buttons[1]).toHaveAttribute("aria-pressed", "false");

    const linkSeed = screen.getByRole("checkbox", { name: en.toolbox.prompts.linkSeedLabel });
    const writeTemplate = screen.getByRole("checkbox", { name: en.toolbox.prompts.writeTemplateLabel });
    expect(linkSeed).not.toBeChecked();
    expect(linkSeed).toBeDisabled();
    expect(writeTemplate).toBeChecked();
    expect(writeTemplate).toBeDisabled();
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

  it("switches to On when clicking the On button while Off", async () => {
    const user = userEvent.setup();
    const { onEnabledChange } = renderSection(DYNAMIC_PROMPTS_DEFAULTS);

    const group = screen.getByRole("group", { name: en.toolbox.prompts.toggleAriaLabel });
    await user.click(within(group).getByRole("button", { name: "On" }));
    expect(onEnabledChange).toHaveBeenCalledWith(true);
  });

  it("shows wildcards folder, syntax, and pre-expansion token-counter guidance in both English and Japanese", () => {
    const enView = renderSection(DYNAMIC_PROMPTS_DEFAULTS, { lang: "en" });
    expect(screen.getByText(en.toolbox.prompts.wildcardsNote)).toBeInTheDocument();
    expect(screen.getByText(en.toolbox.prompts.syntaxNote)).toBeInTheDocument();
    expect(screen.getByText(en.toolbox.prompts.tokenCounterNote)).toBeInTheDocument();
    enView.unmount();

    renderSection(DYNAMIC_PROMPTS_DEFAULTS, { lang: "ja" });
    expect(screen.getByRole("checkbox", { name: ja.toolbox.prompts.linkSeedLabel })).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: ja.toolbox.prompts.writeTemplateLabel })).toBeInTheDocument();
    expect(screen.getByText(ja.toolbox.prompts.wildcardsNote)).toBeInTheDocument();
    expect(screen.getByText(ja.toolbox.prompts.syntaxNote)).toBeInTheDocument();
    expect(screen.getByText(ja.toolbox.prompts.tokenCounterNote)).toBeInTheDocument();
  });
});
