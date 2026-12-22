import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { V2vRefLongTable } from "./V2vRefLongTable";
import { makeForm, makeRow, makeView } from "./fakeForm.testSupport";
import type { UseV2vRefLongFormResult } from "./types";

function renderTable(form: UseV2vRefLongFormResult) {
  return render(
    <LanguageProvider>
      <V2vRefLongTable form={form} />
    </LanguageProvider>,
  );
}

describe("V2vRefLongTable", () => {
  it("edits the main prompt and copies the chain prompt through the form", () => {
    const rowViews = [makeView(makeRow(0)), makeView(makeRow(1, { mainPrompt: "hello" }))];
    const form = makeForm({ rowViews });
    renderTable(form);
    const row = within(screen.getByTestId("v2v-row-1"));
    const input = row.getByRole("textbox", { name: "Main prompt edit" });
    expect(input).toHaveValue("hello");
    fireEvent.change(input, { target: { value: "hello world" } });
    expect(form.setRowMainPrompt).toHaveBeenCalledWith(1, "hello world");
    fireEvent.click(row.getByRole("button", { name: "Use the prompt" }));
    expect(form.copyChainPromptToRow).toHaveBeenCalledWith(1);
  });
});
