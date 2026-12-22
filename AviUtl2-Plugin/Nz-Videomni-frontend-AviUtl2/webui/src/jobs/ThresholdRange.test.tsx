import { fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { LanguageProvider } from "../i18n/LanguageContext";
import { en } from "../i18n/strings";
import { ThresholdRange } from "./ThresholdRange";

/**
 * Alpha Gen 第 3 弾: the two-thumb threshold slider. The thumbs never cross
 * (held on the value side), equal values are allowed, and both stay ordinary
 * `<input type="range">` so the keyboard is the browser's own (jsdom does not
 * move a range on arrow keys, so a keyboard step is driven as the `change` it
 * produces).
 */
const t = en.jobs.alpha;

function Harness({ initial, onChange }: { initial: [number, number]; onChange?: (l: number, r: number) => void }) {
  const [[l, r], setValues] = useState(initial);
  return (
    <ThresholdRange
      transparent={l}
      opaque={r}
      onChange={(nextL, nextR) => {
        setValues([nextL, nextR]);
        onChange?.(nextL, nextR);
      }}
    />
  );
}

function renderRange(initial: [number, number], onChange?: (l: number, r: number) => void) {
  render(
    <LanguageProvider>
      <Harness initial={initial} {...(onChange ? { onChange } : {})} />
    </LanguageProvider>,
  );
  return {
    left: () => screen.getByRole("slider", { name: t.transparentThreshold }) as HTMLInputElement,
    right: () => screen.getByRole("slider", { name: t.opaqueThreshold }) as HTMLInputElement,
  };
}

describe("ThresholdRange", () => {
  it("the left thumb stops at the right one, and the right thumb at the left one (they never cross)", () => {
    const onChange = vi.fn();
    const { left, right } = renderRange([50, 100], onChange);
    fireEvent.change(left(), { target: { value: "180" } });
    expect(onChange).toHaveBeenLastCalledWith(100, 100);
    expect(left().value).toBe("100");
    fireEvent.change(right(), { target: { value: "20" } });
    expect(onChange).toHaveBeenLastCalledWith(100, 100);
    expect(right().value).toBe("100");
  });
});
