import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { en } from "../../i18n/strings";
import { V2vRefLongBody } from "./V2vRefLongBody";
import { makeForm } from "./fakeForm.testSupport";
import { createInitialV2vRefLongState } from "./store";
import type { UseV2vRefLongFormResult, V2vRefLongState } from "./types";

function renderBody(form: UseV2vRefLongFormResult) {
  return render(
    <LanguageProvider>
      <V2vRefLongBody form={form} />
    </LanguageProvider>,
  );
}

function stateWith(patch: Partial<V2vRefLongState>): V2vRefLongState {
  return { ...createInitialV2vRefLongState(), ...patch };
}

function reasonLines(): string[] {
  const note = screen.queryByRole("note");
  return note ? within(note).getAllByRole("listitem").map((li) => li.textContent ?? "") : [];
}

describe("V2vRefLongBody", () => {
  it("lists the panel's reasons and the kept Chain reasons; promptEmpty names the display rows", () => {
    renderBody(
      makeForm({
        blockReasons: ["fl2vaLoaded", "promptEmpty", "clipTooShortForOverlap", "lockedByOther"],
        chainBlockReasons: ["dimensionsOffGrid"],
        promptEmptyRows: [0, 4],
      }),
    );
    const lines = reasonLines();
    expect(lines).toContain(en.batchV2vRefLong.blockReasons.fl2vaLoaded);
    expect(lines).toContain(
      "These rows would be sent with an empty prompt: 1, 5. Write a prompt on the Clip Chain form, or in each row's Main prompt edit column.",
    );
    expect(lines.some((l) => l.includes("39"))).toBe(true);
    expect(lines).toHaveLength(5);
  });

  it("Start and Stop follow the run state", () => {
    const idle = makeForm({ canStart: true });
    const a = renderBody(idle);
    fireEvent.click(screen.getByRole("button", { name: "Start batch" }));
    expect(idle.start).toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: "Stop" })).toBeNull();
    a.unmount();

    const blocked = renderBody(makeForm({ canStart: false }));
    expect(screen.getByRole("button", { name: "Start batch" })).toBeDisabled();
    blocked.unmount();

    const running = makeForm({
      canStart: false,
      inputsLocked: true,
      state: stateWith({ run: { state: "running", lastStartResult: null, clipCount: 2 } }),
    });
    const b = renderBody(running);
    expect(screen.getByRole("button", { name: "Running…" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Stop" }));
    expect(running.stop).toHaveBeenCalled();
    b.unmount();

    renderBody(
      makeForm({
        canStart: false,
        inputsLocked: true,
        state: stateWith({ run: { state: "stopping", lastStartResult: null, clipCount: 2 } }),
      }),
    );
    expect(screen.getByRole("button", { name: "Stopping…" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Stop" })).toBeDisabled();
  });
});
