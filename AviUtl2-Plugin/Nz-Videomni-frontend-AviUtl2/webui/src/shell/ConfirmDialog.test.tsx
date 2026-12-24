import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { ConfirmDialog } from "./ConfirmDialog";

it("a click on the background cancels, but the second click of a double click does not", () => {
  const onCancel = vi.fn();
  render(
    <ConfirmDialog title="t" body="b" confirmLabel="OK" cancelLabel="Cancel" onConfirm={vi.fn()} onCancel={onCancel} />,
  );
  const background = screen.getByRole("presentation");

  fireEvent.click(background, { detail: 2 });
  expect(onCancel).not.toHaveBeenCalled();

  fireEvent.click(background, { detail: 1 });
  expect(onCancel).toHaveBeenCalledOnce();
});
