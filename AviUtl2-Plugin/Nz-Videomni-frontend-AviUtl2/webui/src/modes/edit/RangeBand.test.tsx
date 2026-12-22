import { fireEvent, render } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { LanguageProvider } from "../../i18n/LanguageContext";
import { RangeBand, type RangeBandProps } from "./RangeBand";

/**
 * §1-17 Retake の区間バー。
 *
 * トラックは左 0 / 幅 400px に固定し、素材も 400 フレームにしてあるので
 * **1 フレーム = 1px**。clientX がそのままフレーム番号になり、ドラッグの
 * 期待値が読んで分かる。
 */
const MATERIAL_FRAMES = 400;
const GEN_FPS = 24;

function renderBand(overrides: Partial<RangeBandProps> = {}) {
  const onChange = vi.fn();
  const props: RangeBandProps = {
    materialFrames: MATERIAL_FRAMES,
    startFrame: 100,
    frames: 145,
    genFps: GEN_FPS,
    glueHeadFrames: 25,
    glueTailFrames: 24,
    onChange,
    ...overrides,
  };
  const utils = render(
    <LanguageProvider>
      <RangeBand {...props} />
    </LanguageProvider>,
  );
  const track = utils.getByTestId("range-band-track");
  vi.spyOn(track, "getBoundingClientRect").mockReturnValue({
    left: 0,
    right: 400,
    top: 0,
    bottom: 18,
    width: 400,
    height: 18,
    x: 0,
    y: 0,
    toJSON: () => ({}),
  } as DOMRect);
  return { ...utils, onChange, track };
}

/** jsdom は `setPointerCapture`/`releasePointerCapture` を持たないので、
 * 呼ばれたかどうかを見るためにスパイを生やす（本体側は `?.` 越しに呼ぶ）。 */
function spyPointerCapture(el: HTMLElement) {
  const setPointerCapture = vi.fn();
  const releasePointerCapture = vi.fn();
  Object.assign(el, { setPointerCapture, releasePointerCapture });
  return { setPointerCapture, releasePointerCapture };
}

describe("RangeBand — ポインタ操作", () => {
  it("窓をつかんで動かすとキャプチャを取り、離すときに解放して確定する", () => {
    const { getByTestId, onChange } = renderBand();
    const window = getByTestId("range-band-window");
    const capture = spyPointerCapture(window);

    fireEvent.pointerDown(window, { pointerId: 3, clientX: 150 }); // 窓頭から +50 の位置をつかむ
    expect(capture.setPointerCapture).toHaveBeenCalledWith(3);

    fireEvent.pointerMove(window, { pointerId: 3, clientX: 200 }); // 頭は 150 へ
    expect(getByTestId("range-band-window").style.left).toBe("37.5%"); // 150/400
    expect(onChange).not.toHaveBeenCalled(); // ドラッグ中は上げない

    fireEvent.pointerUp(window, { pointerId: 3, clientX: 200 });
    expect(capture.releasePointerCapture).toHaveBeenCalledWith(3);
    expect(onChange).toHaveBeenCalledWith({ startFrame: 150, frames: 145 });
  });

  it("pointercancel はキャプチャを解放し、確定せずに元へ戻す", () => {
    const { getByTestId, onChange } = renderBand();
    const window = getByTestId("range-band-window");
    const capture = spyPointerCapture(window);

    fireEvent.pointerDown(window, { pointerId: 3, clientX: 150 });
    fireEvent.pointerMove(window, { pointerId: 3, clientX: 250 });
    expect(getByTestId("range-band-window").style.left).not.toBe("25%");

    fireEvent.pointerCancel(window, { pointerId: 3 });
    expect(capture.releasePointerCapture).toHaveBeenCalledWith(3);
    expect(onChange).not.toHaveBeenCalled();
    expect(getByTestId("range-band-window").style.left).toBe("25%"); // 元の 100/400
  });

  it("開始側ハンドルを外へ引っぱっても終端は動かず、上限で止まる", () => {
    const { getByTestId, onChange } = renderBand();
    const start = getByTestId("range-band-handle-start");
    spyPointerCapture(start);

    fireEvent.pointerDown(start, { pointerId: 2, clientX: 100 });
    fireEvent.pointerMove(start, { pointerId: 2, clientX: -500 });
    fireEvent.pointerUp(start, { pointerId: 2, clientX: -500 });

    // 終端 245 のまま長さが上限 169 -> 頭は 76
    expect(onChange).toHaveBeenCalledWith({ startFrame: 76, frames: 169 });
  });
});

describe("RangeBand — キーボード", () => {
  it("矢印は 1 フレーム、Shift つきは 8 フレーム動かす（終了側）", () => {
    const { getByTestId, onChange } = renderBand();
    const end = getByTestId("range-band-handle-end");

    fireEvent.keyDown(end, { key: "ArrowRight" });
    expect(onChange).toHaveBeenLastCalledWith({ startFrame: 100, frames: 146 });

    fireEvent.keyDown(end, { key: "ArrowLeft" });
    expect(onChange).toHaveBeenLastCalledWith({ startFrame: 100, frames: 144 });

    fireEvent.keyDown(end, { key: "ArrowRight", shiftKey: true });
    expect(onChange).toHaveBeenLastCalledWith({ startFrame: 100, frames: 153 });
  });
});
