import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createMockBridge } from "../bridge/mockBridge";
import { LanguageProvider } from "../i18n/LanguageContext";
import { RowClipCards } from "../modes/batch-v2v-ref-long/RowClipCards";
import { makeForm } from "../modes/batch-v2v-ref-long/fakeForm.testSupport";
import { ClipCard } from "../modes/chained/ClipCard";
import { Mp4InfoSection } from "../modes/toolbox/Mp4InfoSection";
import { NagAccordion } from "./NagAccordion";
import { NAG_OFF } from "./nagSettings";
import { PromptBar } from "./PromptBar";

// §1-111: where the token counter sits in each prompt field and how the field
// reacts past the limit (red frame via `input-warning`, never a block).

const noop = () => {};
const controls = {
  setEnabled: noop,
  setText: noop,
  setScale: noop,
  setTau: noop,
  setAlpha: noop,
  setMethod: noop,
  setVsfScale: noop,
  resetParams: noop,
};

describe("PromptBar", () => {
  it("shows the token counter instead of n/2000, and flags the textarea past the limit", () => {
    const { container, rerender } = render(
      <LanguageProvider>
        <PromptBar value="hello" onChange={noop} tokenCount={10} tokenLimit={1024} />
      </LanguageProvider>,
    );
    expect(container.textContent).toContain("10 / 1024 tokens");
    expect(container.textContent).not.toContain("/2000");
    expect(container.querySelector("textarea.input-warning")).toBeNull();
    rerender(
      <LanguageProvider>
        <PromptBar value="hello" onChange={noop} tokenCount={1025} tokenLimit={1024} />
      </LanguageProvider>,
    );
    expect(container.querySelector("textarea.input-warning")).not.toBeNull();
    expect(container.querySelector(".token-counter.field-hint-error")).not.toBeNull();
  });

  it("shows no counter and no hint text without a count, even for an empty prompt", () => {
    const { container } = render(
      <LanguageProvider>
        <PromptBar value="" onChange={noop} />
      </LanguageProvider>,
    );
    expect(container.querySelector(".token-counter")).toBeNull();
    expect(container.querySelector(".field-hint")).toBeNull();
    // §1-112: no character cap on the textarea.
    expect(container.querySelector("textarea")).not.toHaveAttribute("maxlength");
  });

  it("shows the Dynamic badge to the left of TokenCounter inside a <span> wrapper when dynamicPromptsEnabled is true", () => {
    const { container, rerender } = render(
      <LanguageProvider>
        <PromptBar value="hello" onChange={noop} tokenCount={12} tokenLimit={1024} dynamicPromptsEnabled={false} />
      </LanguageProvider>,
    );
    expect(container.querySelector(".prompt-dynamic-badge")).toBeNull();

    rerender(
      <LanguageProvider>
        <PromptBar value="hello" onChange={noop} tokenCount={12} tokenLimit={1024} dynamicPromptsEnabled />
      </LanguageProvider>,
    );
    const rightGroup = container.querySelector(".prompt-field-head-right");
    expect(rightGroup?.tagName).toBe("SPAN");
    // Must never place a <div> inside <label>.
    expect(container.querySelector("label div")).toBeNull();
    const children = Array.from(rightGroup?.children ?? []);
    expect(children.map((el) => el.className)).toEqual(["prompt-dynamic-badge", "token-counter"]);
    expect(children[0]?.textContent).toBe("Dynamic");
    expect(children[1]?.textContent).toBe("12 / 1024 tokens");

    // Still renders cleanly when TokenCounter is null/omitted.
    rerender(
      <LanguageProvider>
        <PromptBar value="hello" onChange={noop} tokenCount={null} tokenLimit={null} dynamicPromptsEnabled />
      </LanguageProvider>,
    );
    const badgeOnly = container.querySelector(".prompt-dynamic-badge");
    expect(badgeOnly?.textContent).toBe("Dynamic");
    expect(container.querySelector(".token-counter")).toBeNull();
  });

  it("skips dynamic LoRA variants in LoraChips while dynamicPromptsEnabled is true", () => {
    const { rerender } = render(
      <LanguageProvider>
        <PromptBar value="{<lora:DynA:0.8>|<lora:DynB:0.6>} <lora:Static:1.0>" onChange={noop} dynamicPromptsEnabled />
      </LanguageProvider>,
    );
    expect(screen.queryByText("DynA")).not.toBeInTheDocument();
    expect(screen.queryByText("DynB")).not.toBeInTheDocument();
    expect(screen.getByText("Static")).toBeInTheDocument();

    rerender(
      <LanguageProvider>
        <PromptBar
          value="{<lora:DynA:0.8>|<lora:DynB:0.6>} <lora:Static:1.0>"
          onChange={noop}
          dynamicPromptsEnabled={false}
        />
      </LanguageProvider>,
    );
    expect(screen.getByText("DynA")).toBeInTheDocument();
    expect(screen.getByText("DynB")).toBeInTheDocument();
  });
});

describe("NagAccordion", () => {
  it("shows the counter even while the field is greyed (negative prompt off)", () => {
    const { container } = render(
      <LanguageProvider>
        <NagAccordion nag={NAG_OFF} controls={controls} tokenCount={42} tokenLimit={null} />
      </LanguageProvider>,
    );
    expect(container.querySelector(".token-counter")?.textContent).toBe("42 tokens");
    expect(screen.getByRole("textbox", { name: /negative prompt/i })).toBeDisabled();
    // §1-112: no character cap on the negative prompt either.
    expect(screen.getByRole("textbox", { name: /negative prompt/i })).not.toHaveAttribute("maxlength");
  });
});

describe("ClipCard", () => {
  const clip = { id: "c1", prompt: "x", numFrames: 97 };

  it("shows the clip's composed count and flags the textarea past the limit", () => {
    const { container } = render(
      <LanguageProvider>
        <ul>
          <ClipCard
            clip={clip}
            index={0}
            frameRate={24}
            disabled={false}
            canRemove={false}
            onPromptChange={noop}
            onNumFramesChange={noop}
            onRemove={noop}
            tokenCount={1100}
            tokenLimit={1024}
          />
        </ul>
      </LanguageProvider>,
    );
    expect(container.querySelector(".token-counter")?.textContent).toBe("1100 / 1024 tokens");
    expect(container.querySelector("textarea.clip-prompt-input.input-warning")).not.toBeNull();
  });
});

describe("auto-resize textarea opt-in and non-leakage", () => {
  it("applies auto-resize-textarea and expected row floors to PromptBar, NagAccordion, and ClipCard", () => {
    const promptView = render(
      <LanguageProvider>
        <PromptBar value="" onChange={noop} />
      </LanguageProvider>,
    );
    const promptTextarea = promptView.container.querySelector("textarea");
    expect(promptTextarea).toHaveClass("prompt-input", "auto-resize-textarea");
    expect(promptTextarea).toHaveAttribute("rows", "3");
    promptView.unmount();

    const nagView = render(
      <LanguageProvider>
        <NagAccordion nag={NAG_OFF} controls={controls} />
      </LanguageProvider>,
    );
    const nagTextarea = nagView.container.querySelector("textarea");
    expect(nagTextarea).toHaveClass("prompt-input", "auto-resize-textarea");
    expect(nagTextarea).toHaveAttribute("rows", "3");
    nagView.unmount();

    const clipView = render(
      <LanguageProvider>
        <ul>
          <ClipCard
            clip={{ id: "c1", prompt: "", numFrames: 97 }}
            index={0}
            frameRate={24}
            disabled={false}
            canRemove={false}
            onPromptChange={noop}
            onNumFramesChange={noop}
            onRemove={noop}
          />
        </ul>
      </LanguageProvider>,
    );
    const clipTextarea = clipView.container.querySelector("textarea");
    expect(clipTextarea).toHaveClass("clip-prompt-input", "auto-resize-textarea");
    expect(clipTextarea).toHaveAttribute("rows", "2");
    clipView.unmount();
  });

  it("does not leak auto-resize-textarea onto out-of-scope RowClipCards or Mp4InfoSection textareas", () => {
    const mockBridge = createMockBridge({ delayMs: 0 });

    const batchView = render(
      <LanguageProvider>
        <RowClipCards form={makeForm({ clipCount: 2 })} rowIndex={0} nativeBridge={mockBridge} />
      </LanguageProvider>,
    );
    const batchTextareas = batchView.container.querySelectorAll("textarea");
    expect(batchTextareas).toHaveLength(2);
    for (const ta of batchTextareas) {
      expect(ta).toHaveClass("clip-prompt-input");
      expect(ta).not.toHaveClass("auto-resize-textarea");
    }
    batchView.unmount();

    const mp4View = render(
      <LanguageProvider>
        <Mp4InfoSection nativeBridge={mockBridge} />
      </LanguageProvider>,
    );
    const mp4Textarea = mp4View.container.querySelector("textarea");
    expect(mp4Textarea).toHaveClass("prompt-input", "mp4info-textarea");
    expect(mp4Textarea).not.toHaveClass("auto-resize-textarea");
    mp4View.unmount();
  });
});
