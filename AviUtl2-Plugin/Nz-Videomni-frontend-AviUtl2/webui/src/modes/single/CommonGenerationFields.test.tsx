import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { JobResponse } from "../../api/types";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { DurationField } from "./CommonGenerationFields";
import type { DurationFieldProps } from "./CommonGenerationFields";

// FrameRateSeedFields reads the job ledger via useJobsContext for the ♻ button;
// stub it so these unit tests don't need a full JobsProvider.
const mockJobs = vi.fn<() => JobResponse[]>(() => []);
vi.mock("../../jobs/JobsContext", () => ({
  useJobsContext: () => ({ jobs: mockJobs() }),
}));

function renderField(overrides: Partial<DurationFieldProps> = {}) {
  const onChange = vi.fn();
  const props: DurationFieldProps = {
    label: "Duration",
    value: 81,
    min: 9,
    max: 161,
    disabled: false,
    onChange,
    hint: "81 frames",
    ...overrides,
  };
  render(
    <LanguageProvider>
      <DurationField {...props} />
    </LanguageProvider>,
  );
  const range = screen.getByRole("slider") as HTMLInputElement;
  const number = screen.getByRole("spinbutton") as HTMLInputElement;
  return { onChange, range, number };
}

describe("DurationField onCommit", () => {
  it("number: fires onCommit(value, false) on blur", () => {
    const onCommit = vi.fn();
    const { number } = renderField({ onCommit });

    fireEvent.blur(number, { target: { value: "73" } });

    expect(onCommit).toHaveBeenCalledWith(73, false);
  });

  it("number: stepper-driven onChange (isStepEvent) immediately fires onCommit(value, true)", () => {
    const onCommit = vi.fn();
    const onChange = vi.fn();
    const { number } = renderField({ onCommit, onChange });

    // A stepper/spinner-driven change carries no InputEvent.inputType,
    // matching paramUtils.isStepEvent's detection of non-typed input.
    fireEvent.change(number, { target: { value: "89" } });

    expect(onChange).toHaveBeenCalledWith(89, true);
    expect(onCommit).toHaveBeenCalledWith(89, true);
  });
});
