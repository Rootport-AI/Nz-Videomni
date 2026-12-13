import { fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { RangeSlider } from "./RangeSlider";

// 台帳 §1-308: the two-thumb slider over uneven stops (the Latent anchor's
// 色調の基準区間). The stops of a 243-frame clip 1: every 17 frames, then 243.
const STOPS = [0, 17, 34, 51, 68, 85, 102, 119, 136, 153, 170, 187, 204, 221, 238, 243];
const LAST = STOPS.length - 1;

function Harness({ onChange, disabled }: { onChange?: (low: number, high: number) => void; disabled?: boolean }) {
  const [range, setRange] = useState({ low: 0, high: LAST });
  return (
    <RangeSlider
      stops={STOPS}
      low={range.low}
      high={range.high}
      minSpan={51}
      disabled={disabled}
      onChange={(low, high) => {
        setRange({ low, high });
        onChange?.(low, high);
      }}
      lowLabel="Start"
      highLabel="End"
      lowValueText={(i) => `Frame ${STOPS[i]! + 1}`}
      highValueText={(i) => `Frame ${STOPS[i]!}`}
    />
  );
}

describe("RangeSlider", () => {
  it("works on stop indices and reads the frame numbers out", () => {
    render(<Harness />);
    const start = screen.getByRole("slider", { name: "Start" }) as HTMLInputElement;
    const end = screen.getByRole("slider", { name: "End" }) as HTMLInputElement;
    expect(start.min).toBe("0");
    expect(start.max).toBe(String(LAST));
    expect(start.step).toBe("1");
    expect(start.value).toBe("0");
    expect(end.value).toBe(String(LAST));
    expect(start).toHaveAttribute("aria-valuetext", "Frame 1");
    expect(end).toHaveAttribute("aria-valuetext", "Frame 243");
    fireEvent.change(end, { target: { value: String(LAST - 1) } });
    expect(end).toHaveAttribute("aria-valuetext", "Frame 238");
  });

  it("keeps the minimum width in FRAMES: the start stops at the last stop 51 frames before the end", () => {
    const onChange = vi.fn();
    render(<Harness onChange={onChange} />);
    const start = screen.getByRole("slider", { name: "Start" }) as HTMLInputElement;
    // Pushed all the way right: 243 - 187 = 56 >= 51, but 243 - 204 = 39 is too short.
    fireEvent.change(start, { target: { value: String(LAST) } });
    expect(onChange).toHaveBeenLastCalledWith(11, LAST);
    expect(start).toHaveAttribute("aria-valuetext", "Frame 188");
  });

  it("the end stops at the first stop 51 frames after the start (the last gap counts as its own 5 frames)", () => {
    const onChange = vi.fn();
    render(<Harness onChange={onChange} />);
    const start = screen.getByRole("slider", { name: "Start" }) as HTMLInputElement;
    const end = screen.getByRole("slider", { name: "End" }) as HTMLInputElement;
    fireEvent.change(start, { target: { value: "11" } }); // start 188
    // 238 - 187 = 51 is enough; dragging further left is held there.
    fireEvent.change(end, { target: { value: "0" } });
    expect(onChange).toHaveBeenLastCalledWith(11, 14);
    expect(end).toHaveAttribute("aria-valuetext", "Frame 238");
    // From the start, 51 frames is exactly stop 3 (frame 51).
    fireEvent.change(start, { target: { value: "0" } });
    fireEvent.change(end, { target: { value: "1" } });
    expect(onChange).toHaveBeenLastCalledWith(0, 3);
  });

  it("greys both thumbs while disabled", () => {
    render(<Harness disabled />);
    expect(screen.getByRole("slider", { name: "Start" })).toBeDisabled();
    expect(screen.getByRole("slider", { name: "End" })).toBeDisabled();
  });
});
