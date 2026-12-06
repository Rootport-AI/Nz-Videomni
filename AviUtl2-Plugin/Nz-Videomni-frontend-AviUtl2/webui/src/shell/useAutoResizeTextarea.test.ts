import { cleanup, fireEvent, render } from "@testing-library/react";
import { createElement, StrictMode, useRef } from "react";
import type { SyntheticEvent } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useAutoResizeTextarea } from "./useAutoResizeTextarea";

interface StyleMetrics {
  lineHeight: string;
  fontSize: string;
  paddingTop: string;
  paddingBottom: string;
  borderTopWidth: string;
  borderBottomWidth: string;
  boxSizing: string;
}

const PROMPT_STYLE: StyleMetrics = {
  lineHeight: "21px",
  fontSize: "14px",
  paddingTop: "8px",
  paddingBottom: "8px",
  borderTopWidth: "1px",
  borderBottomWidth: "1px",
  boxSizing: "border-box",
};

const CLIP_STYLE: StyleMetrics = {
  lineHeight: "21px",
  fontSize: "14px",
  paddingTop: "6px",
  paddingBottom: "6px",
  borderTopWidth: "1px",
  borderBottomWidth: "1px",
  boxSizing: "border-box",
};

const DPI_150_PROMPT_STYLE: StyleMetrics = {
  lineHeight: "21px",
  fontSize: "14px",
  paddingTop: "8px",
  paddingBottom: "8px",
  borderTopWidth: "0.666667px",
  borderBottomWidth: "0.666667px",
  boxSizing: "border-box",
};

class MockResizeObserver {
  static instances: MockResizeObserver[] = [];

  readonly callback: ResizeObserverCallback;
  readonly observed = new Set<Element>();
  observeCount = 0;
  disconnectCount = 0;
  disconnected = false;

  constructor(callback: ResizeObserverCallback) {
    this.callback = callback;
    MockResizeObserver.instances.push(this);
  }

  observe(target: Element): void {
    this.observeCount += 1;
    this.observed.add(target);
  }

  unobserve(target: Element): void {
    this.observed.delete(target);
  }

  disconnect(): void {
    this.disconnectCount += 1;
    this.disconnected = true;
    this.observed.clear();
  }

  trigger(): void {
    if (this.disconnected || this.observed.size === 0) return;
    this.callback([], this as unknown as ResizeObserver);
  }
}

interface LayoutMock {
  style: StyleMetrics;
  offsetWidth: number;
  scrollHeight: number | ((el: HTMLTextAreaElement) => number);
  scrollX: number;
  scrollY: number;
}

interface HarnessProps {
  value: string;
  minRows: number;
  maxRows: number;
  inDetails?: boolean | undefined;
  onSyncHeightRef?: ((fn: () => void) => void) | undefined;
}

function Harness({ value, minRows, maxRows, inDetails = false, onSyncHeightRef }: HarnessProps) {
  const ref = useRef<HTMLTextAreaElement>(null);
  // Deliberately pass a fresh inline options object on every render to verify
  // dependency stability (no ResizeObserver churn across re-renders).
  const syncHeight = useAutoResizeTextarea(ref, value, { minRows, maxRows });
  onSyncHeightRef?.(syncHeight);

  const textarea = createElement("textarea", {
    ref,
    className: "auto-resize-textarea",
    value,
    onChange: () => {},
  });

  if (inDetails) {
    return createElement(
      "details",
      {
        onToggle: (e: SyntheticEvent<HTMLDetailsElement>) => {
          if (e.currentTarget.open) syncHeight();
        },
      },
      createElement("summary", null, "Negative Prompt"),
      textarea,
    );
  }

  return textarea;
}

describe("useAutoResizeTextarea", () => {
  const origOffsetWidth = Object.getOwnPropertyDescriptor(HTMLElement.prototype, "offsetWidth");
  const origScrollHeight = Object.getOwnPropertyDescriptor(Element.prototype, "scrollHeight");

  let layout: LayoutMock;
  let rafQueue: Map<number, FrameRequestCallback>;
  let nextRafId: number;
  let scrollToMock: ReturnType<typeof vi.fn<(x: number, y: number) => void>>;

  function flushRaf(): void {
    const entries = [...rafQueue.entries()];
    rafQueue.clear();
    for (const [, cb] of entries) {
      cb(0);
    }
  }

  function activeObserver(): MockResizeObserver {
    const active = [...MockResizeObserver.instances].reverse().find((inst) => !inst.disconnected);
    if (!active) throw new Error("No active MockResizeObserver");
    return active;
  }

  function getTextarea(container: HTMLElement): HTMLTextAreaElement {
    const el = container.querySelector("textarea");
    if (!el) throw new Error("Expected a textarea element");
    return el;
  }

  beforeEach(() => {
    MockResizeObserver.instances = [];
    rafQueue = new Map<number, FrameRequestCallback>();
    nextRafId = 1;
    layout = {
      style: PROMPT_STYLE,
      offsetWidth: 400,
      scrollHeight: 37,
      scrollX: 0,
      scrollY: 0,
    };

    const origGetComputedStyle = window.getComputedStyle.bind(window);
    vi.spyOn(window, "getComputedStyle").mockImplementation((el: Element) => {
      if (el.tagName === "TEXTAREA") {
        return { ...layout.style } as unknown as CSSStyleDeclaration;
      }
      return origGetComputedStyle(el);
    });

    Object.defineProperty(HTMLElement.prototype, "offsetWidth", {
      configurable: true,
      get(this: HTMLElement) {
        if (this.tagName === "TEXTAREA") return layout.offsetWidth;
        return 0;
      },
    });

    Object.defineProperty(Element.prototype, "scrollHeight", {
      configurable: true,
      get(this: Element) {
        if (this.tagName === "TEXTAREA") {
          return typeof layout.scrollHeight === "function"
            ? layout.scrollHeight(this as HTMLTextAreaElement)
            : layout.scrollHeight;
        }
        return 0;
      },
    });

    vi.spyOn(window, "scrollX", "get").mockImplementation(() => layout.scrollX);
    vi.spyOn(window, "scrollY", "get").mockImplementation(() => layout.scrollY);
    scrollToMock = vi.fn((x: number, y: number) => {
      layout.scrollX = x;
      layout.scrollY = y;
    });
    vi.stubGlobal("scrollTo", scrollToMock);

    vi.stubGlobal("ResizeObserver", MockResizeObserver);
    vi.stubGlobal(
      "requestAnimationFrame",
      vi.fn((cb: FrameRequestCallback) => {
        const id = nextRafId++;
        rafQueue.set(id, cb);
        return id;
      }),
    );
    vi.stubGlobal(
      "cancelAnimationFrame",
      vi.fn((id: number) => {
        rafQueue.delete(id);
      }),
    );
  });

  afterEach(() => {
    cleanup();
    if (origOffsetWidth) Object.defineProperty(HTMLElement.prototype, "offsetWidth", origOffsetWidth);
    if (origScrollHeight) Object.defineProperty(Element.prototype, "scrollHeight", origScrollHeight);
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("enforces floor, grows with content, and marks overflow at ceiling for 3-12 rows (81px-270px)", () => {
    layout.style = PROMPT_STYLE;
    layout.scrollHeight = 37; // 1 row -> clamped to 3-row floor

    const { container, rerender } = render(createElement(Harness, { value: "", minRows: 3, maxRows: 12 }));
    const el = getTextarea(container);

    expect(el.style.minHeight).toBe("81px");
    expect(el.style.height).toBe("81px");
    expect(el.hasAttribute("data-auto-resize-overflow")).toBe(false);

    // 5 rows: 21 * 5 + 16 = 121 -> + 2px border = 123px
    layout.scrollHeight = 121;
    rerender(createElement(Harness, { value: "five\nrows", minRows: 3, maxRows: 12 }));
    expect(el.style.height).toBe("123px");
    expect(el.hasAttribute("data-auto-resize-overflow")).toBe(false);

    // Exact 12 rows: 21 * 12 + 16 = 268 -> + 2px border = 270px, no overflow
    layout.scrollHeight = 268;
    rerender(createElement(Harness, { value: "twelve rows", minRows: 3, maxRows: 12 }));
    expect(el.style.height).toBe("270px");
    expect(el.hasAttribute("data-auto-resize-overflow")).toBe(false);

    // 13 rows: 21 * 13 + 16 = 289 -> capped at 270px with overflow attribute
    layout.scrollHeight = 289;
    rerender(createElement(Harness, { value: "thirteen rows", minRows: 3, maxRows: 12 }));
    expect(el.style.height).toBe("270px");
    expect(el.getAttribute("data-auto-resize-overflow")).toBe("true");
  });

  it("enforces floor, grows with content, and marks overflow at ceiling for 2-6 rows (56px-140px)", () => {
    layout.style = CLIP_STYLE;
    layout.scrollHeight = 33; // 1 row -> clamped to 2-row floor

    const { container, rerender } = render(createElement(Harness, { value: "", minRows: 2, maxRows: 6 }));
    const el = getTextarea(container);

    expect(el.style.minHeight).toBe("56px");
    expect(el.style.height).toBe("56px");
    expect(el.hasAttribute("data-auto-resize-overflow")).toBe(false);

    // 4 rows: 21 * 4 + 12 = 96 -> + 2px border = 98px
    layout.scrollHeight = 96;
    rerender(createElement(Harness, { value: "four rows", minRows: 2, maxRows: 6 }));
    expect(el.style.height).toBe("98px");
    expect(el.hasAttribute("data-auto-resize-overflow")).toBe(false);

    // Exact 6 rows: 21 * 6 + 12 = 138 -> + 2px border = 140px, no overflow
    layout.scrollHeight = 138;
    rerender(createElement(Harness, { value: "six rows", minRows: 2, maxRows: 6 }));
    expect(el.style.height).toBe("140px");
    expect(el.hasAttribute("data-auto-resize-overflow")).toBe(false);

    // 7 rows: 21 * 7 + 12 = 159 -> capped at 140px with overflow attribute
    layout.scrollHeight = 159;
    rerender(createElement(Harness, { value: "seven rows", minRows: 2, maxRows: 6 }));
    expect(el.style.height).toBe("140px");
    expect(el.getAttribute("data-auto-resize-overflow")).toBe("true");
  });

  it("shrinks automatically on text deletion and width expansion, clearing overflow and resetting scrollTop to 0", () => {
    layout.style = PROMPT_STYLE;
    layout.offsetWidth = 300;
    layout.scrollHeight = 331;

    const { container, rerender } = render(createElement(Harness, { value: "long prompt", minRows: 3, maxRows: 12 }));
    const el = getTextarea(container);
    expect(el.style.height).toBe("270px");
    expect(el.getAttribute("data-auto-resize-overflow")).toBe("true");

    // Text shortened below ceiling: shrinks, drops overflow attr, resets scrollTop
    el.scrollTop = 45;
    layout.scrollHeight = 100; // 4 rows: 21 * 4 + 16 = 100 -> 102px
    rerender(createElement(Harness, { value: "shorter", minRows: 3, maxRows: 12 }));
    expect(el.style.height).toBe("102px");
    expect(el.hasAttribute("data-auto-resize-overflow")).toBe(false);
    expect(el.scrollTop).toBe(0);

    // Cleared completely: clamps to floor 81px
    layout.scrollHeight = 37;
    rerender(createElement(Harness, { value: "", minRows: 3, maxRows: 12 }));
    expect(el.style.height).toBe("81px");
    expect(el.hasAttribute("data-auto-resize-overflow")).toBe(false);
    expect(el.scrollTop).toBe(0);

    // Grow back to overflow, then widen container so wrapped lines fit within ceiling
    layout.scrollHeight = 310;
    rerender(createElement(Harness, { value: "wrapped long prompt", minRows: 3, maxRows: 12 }));
    expect(el.style.height).toBe("270px");
    expect(el.getAttribute("data-auto-resize-overflow")).toBe("true");
    el.scrollTop = 30;

    layout.offsetWidth = 600;
    layout.scrollHeight = 163; // 7 rows: 21 * 7 + 16 = 163 -> 165px
    activeObserver().trigger();
    // Width-triggered sync runs asynchronously via rAF to avoid ResizeObserver loop errors
    expect(el.style.height).toBe("270px");
    expect(rafQueue.size).toBe(1);

    flushRaf();
    expect(el.style.height).toBe("165px");
    expect(el.hasAttribute("data-auto-resize-overflow")).toBe(false);
    expect(el.scrollTop).toBe(0);
  });

  it("avoids +1px floor drift and false overflow at 12 rows under Windows 150% DPI sub-pixel borders", () => {
    layout.style = DPI_150_PROMPT_STYLE;
    const borderY = 0.666667 * 2;
    let naturalContentPlusPadding = 37; // 1 row (empty)

    // Simulate real Chromium behavior: if `min-height` were NOT collapsed to 0px
    // during measurement, `scrollHeight` would be floored by `round(minHeight - borderY)`
    // (= 80px for minHeight=81px), which would then round up to 82px on re-apply.
    layout.scrollHeight = (el) => {
      const minH = Number.parseFloat(el.style.minHeight);
      const minInnerFromStyle = Number.isFinite(minH) && minH > 0 ? Math.round(minH - borderY) : 0;
      return Math.max(naturalContentPlusPadding, minInnerFromStyle);
    };

    const { container, rerender } = render(createElement(Harness, { value: "", minRows: 3, maxRows: 12 }));
    const el = getTextarea(container);

    expect(el.style.minHeight).toBe("81px");
    expect(el.style.height).toBe("81px");
    expect(el.hasAttribute("data-auto-resize-overflow")).toBe(false);

    // Exact 12 rows (268px padding-box) must not trigger overflow
    naturalContentPlusPadding = 268;
    rerender(createElement(Harness, { value: "12 rows exact", minRows: 3, maxRows: 12 }));
    expect(el.hasAttribute("data-auto-resize-overflow")).toBe(false);

    // 1px sub-pixel rounding bump (269px == maxInner + OVERFLOW_EPSILON_PX) must still not trigger overflow
    naturalContentPlusPadding = 269;
    rerender(createElement(Harness, { value: "12 rows +1px rounding", minRows: 3, maxRows: 12 }));
    expect(el.hasAttribute("data-auto-resize-overflow")).toBe(false);

    // Beyond epsilon (270px > 268 + 1) triggers overflow
    naturalContentPlusPadding = 270;
    rerender(createElement(Harness, { value: "over 12 rows", minRows: 3, maxRows: 12 }));
    expect(el.style.height).toBe("270px");
    expect(el.getAttribute("data-auto-resize-overflow")).toBe("true");
  });

  it("preserves manual resize height and scrollTop across subsequent edits while overflowing", () => {
    layout.style = PROMPT_STYLE;
    layout.scrollHeight = 340;

    const { container, rerender } = render(createElement(Harness, { value: "long text", minRows: 3, maxRows: 12 }));
    const el = getTextarea(container);
    expect(el.style.height).toBe("270px");
    expect(el.getAttribute("data-auto-resize-overflow")).toBe("true");

    // User drags the resize handle to 400px, then ResizeObserver fires
    el.style.height = "400px";
    activeObserver().trigger();
    expect(rafQueue.size).toBe(0);

    // User continues editing while still overflowing
    el.scrollTop = 64;
    layout.scrollHeight = 360;
    rerender(createElement(Harness, { value: "long text edited", minRows: 3, maxRows: 12 }));
    expect(el.style.height).toBe("400px");
    expect(el.getAttribute("data-auto-resize-overflow")).toBe("true");
    expect(el.scrollTop).toBe(64);
  });

  it("retains manual resize height when value updates before ResizeObserver fires (C-1 race)", () => {
    layout.style = PROMPT_STYLE;
    layout.scrollHeight = 340;

    const { container, rerender } = render(createElement(Harness, { value: "long text", minRows: 3, maxRows: 12 }));
    const el = getTextarea(container);
    expect(el.style.height).toBe("270px");

    // User drags to 400px, and a value update arrives BEFORE ResizeObserver callback runs
    el.style.height = "400px";
    layout.scrollHeight = 360;
    rerender(createElement(Harness, { value: "long text + immediate edit", minRows: 3, maxRows: 12 }));

    expect(el.style.height).toBe("400px");
    expect(el.getAttribute("data-auto-resize-overflow")).toBe("true");
  });

  it("does not interrupt a manual resize frame when width changes in the same ResizeObserver tick", () => {
    layout.style = PROMPT_STYLE;
    layout.offsetWidth = 400;
    layout.scrollHeight = 340;

    const { container, rerender } = render(createElement(Harness, { value: "long text", minRows: 3, maxRows: 12 }));
    const el = getTextarea(container);
    expect(el.style.height).toBe("270px");

    // Same tick: manual drag sets height=400px while page scrollbar narrows width to 385px
    el.style.height = "400px";
    layout.offsetWidth = 385;
    activeObserver().trigger();

    // No width-triggered resync scheduled; manual height is preserved
    expect(rafQueue.size).toBe(0);
    expect(el.style.height).toBe("400px");

    // Subsequent edit still remembers 400px
    rerender(createElement(Harness, { value: "long text still", minRows: 3, maxRows: 12 }));
    expect(el.style.height).toBe("400px");
    expect(el.getAttribute("data-auto-resize-overflow")).toBe("true");
  });

  it("clears manual resize state and returns to auto-shrink once content fits via deletion or width expansion", () => {
    layout.style = PROMPT_STYLE;
    layout.offsetWidth = 300;
    layout.scrollHeight = 340;

    const { container, rerender } = render(createElement(Harness, { value: "long", minRows: 3, maxRows: 12 }));
    const el = getTextarea(container);

    // Enter manual height 400px
    el.style.height = "400px";
    activeObserver().trigger();
    el.scrollTop = 50;

    // 1) Text shortened below ceiling -> manual state cleared, auto-shrinks, attr removed
    layout.scrollHeight = 121;
    rerender(createElement(Harness, { value: "short", minRows: 3, maxRows: 12 }));
    expect(el.style.height).toBe("123px");
    expect(el.hasAttribute("data-auto-resize-overflow")).toBe(false);
    expect(el.scrollTop).toBe(0);

    // Growing back past ceiling uses automatic maxHeight (270px), NOT stale 400px
    layout.scrollHeight = 340;
    rerender(createElement(Harness, { value: "long again", minRows: 3, maxRows: 12 }));
    expect(el.style.height).toBe("270px");
    expect(el.getAttribute("data-auto-resize-overflow")).toBe("true");

    // 2) Enter manual height 400px again, then widen container so text fits below ceiling
    el.style.height = "400px";
    activeObserver().trigger();
    el.scrollTop = 20;

    layout.offsetWidth = 600;
    layout.scrollHeight = 142; // 6 rows -> 144px
    activeObserver().trigger();
    flushRaf();
    expect(el.style.height).toBe("144px");
    expect(el.hasAttribute("data-auto-resize-overflow")).toBe(false);
    expect(el.scrollTop).toBe(0);

    // Narrowing again back past ceiling uses 270px, confirming manual height was cleared
    layout.offsetWidth = 300;
    layout.scrollHeight = 340;
    activeObserver().trigger();
    flushRaf();
    expect(el.style.height).toBe("270px");
    expect(el.getAttribute("data-auto-resize-overflow")).toBe("true");
  });

  it("skips hidden textareas (offsetWidth=0 and closed <details>) without losing manual height, and resizes on reveal", () => {
    // Part A: offsetWidth === 0 (e.g. inactive hidden tab) -> transitions to positive width
    layout.style = PROMPT_STYLE;
    layout.offsetWidth = 0;
    layout.scrollHeight = 121;

    const tabView = render(createElement(Harness, { value: "five rows", minRows: 3, maxRows: 12 }));
    const tabTextarea = getTextarea(tabView.container);
    expect(tabTextarea.style.height).toBe("");

    layout.offsetWidth = 400;
    activeObserver().trigger();
    flushRaf();
    expect(tabTextarea.style.height).toBe("123px");
    tabView.unmount();

    // Part B: closed <details> even when offsetWidth stays cached non-zero (Chromium content-visibility: hidden)
    layout.offsetWidth = 400;
    layout.scrollHeight = 340;

    const detailsView = render(
      createElement(Harness, { value: "long negative prompt", minRows: 3, maxRows: 12, inDetails: true }),
    );
    const details = detailsView.container.querySelector("details") as HTMLDetailsElement;
    const detailsTextarea = getTextarea(detailsView.container);

    expect(details.open).toBe(false);
    expect(detailsTextarea.style.height).toBe("");

    // Opening <details> triggers synchronous syncHeight via onToggle (no rAF wait)
    details.open = true;
    fireEvent(details, new Event("toggle"));
    expect(detailsTextarea.style.height).toBe("270px");
    expect(detailsTextarea.getAttribute("data-auto-resize-overflow")).toBe("true");

    // Manual resize to 400px, then close <details> while offsetWidth remains cached at 400
    detailsTextarea.style.height = "400px";
    activeObserver().trigger();

    details.open = false;
    fireEvent(details, new Event("toggle"));
    activeObserver().trigger();
    // Even if value updates while closed, hidden guard must not destroy manual height or overflow state
    detailsView.rerender(
      createElement(Harness, { value: "long negative prompt updated while closed", minRows: 3, maxRows: 12, inDetails: true }),
    );
    expect(detailsTextarea.style.height).toBe("400px");
    expect(detailsTextarea.getAttribute("data-auto-resize-overflow")).toBe("true");

    // Re-opening <details> restores / preserves the 400px manual height
    details.open = true;
    fireEvent(details, new Event("toggle"));
    expect(detailsTextarea.style.height).toBe("400px");
    expect(detailsTextarea.getAttribute("data-auto-resize-overflow")).toBe("true");
  });

  it("restores window scroll position when collapsing height during measurement shifts window.scrollY", () => {
    layout.style = PROMPT_STYLE;
    layout.scrollX = 12;
    layout.scrollY = 250;
    layout.scrollHeight = (el) => {
      if (el.style.height === "0px") {
        // Simulate page scroll jumping upward when the textarea temporarily collapses to 0px
        layout.scrollY = 120;
      }
      return 121;
    };

    const { rerender } = render(createElement(Harness, { value: "five rows", minRows: 3, maxRows: 12 }));
    expect(scrollToMock).toHaveBeenCalledTimes(1);
    expect(scrollToMock).toHaveBeenCalledWith(12, 250);
    expect(layout.scrollX).toBe(12);
    expect(layout.scrollY).toBe(250);

    // When window scroll does not change, window.scrollTo is not called unnecessarily
    scrollToMock.mockClear();
    layout.scrollHeight = 142;
    rerender(createElement(Harness, { value: "six rows", minRows: 3, maxRows: 12 }));
    expect(scrollToMock).not.toHaveBeenCalled();
  });

  it("handles React StrictMode double-mount safely and keeps ResizeObserver stable across inline options re-renders", () => {
    layout.style = PROMPT_STYLE;
    layout.scrollHeight = 340;

    // Part A: StrictMode double-mount
    const strictView = render(
      createElement(StrictMode, null, createElement(Harness, { value: "long text", minRows: 3, maxRows: 12 })),
    );
    const strictTextarea = getTextarea(strictView.container);

    expect(MockResizeObserver.instances).toHaveLength(2);
    expect(MockResizeObserver.instances[0]?.disconnected).toBe(true);
    expect(MockResizeObserver.instances[1]?.disconnected).toBe(false);
    expect(strictTextarea.style.height).toBe("270px");
    expect(strictTextarea.getAttribute("data-auto-resize-overflow")).toBe("true");

    // Initial ResizeObserver tick at unchanged width should NOT schedule a redundant rAF
    activeObserver().trigger();
    expect(rafQueue.size).toBe(0);
    strictView.unmount();

    // Part B: Inline options object passed on every re-render must NOT reconnect ResizeObserver
    MockResizeObserver.instances = [];
    const seenSyncRefs: Array<() => void> = [];
    layout.scrollHeight = 121;

    const { rerender } = render(
      createElement(Harness, {
        value: "a",
        minRows: 3,
        maxRows: 12,
        onSyncHeightRef: (fn) => seenSyncRefs.push(fn),
      }),
    );
    expect(MockResizeObserver.instances).toHaveLength(1);
    const observer = MockResizeObserver.instances[0];
    expect(observer?.observeCount).toBe(1);
    expect(observer?.disconnectCount).toBe(0);

    rerender(
      createElement(Harness, {
        value: "ab",
        minRows: 3,
        maxRows: 12,
        onSyncHeightRef: (fn) => seenSyncRefs.push(fn),
      }),
    );
    rerender(
      createElement(Harness, {
        value: "abc",
        minRows: 3,
        maxRows: 12,
        onSyncHeightRef: (fn) => seenSyncRefs.push(fn),
      }),
    );

    expect(MockResizeObserver.instances).toHaveLength(1);
    expect(observer?.observeCount).toBe(1);
    expect(observer?.disconnectCount).toBe(0);
    expect(seenSyncRefs[0]).toBe(seenSyncRefs[1]);
    expect(seenSyncRefs[1]).toBe(seenSyncRefs[2]);
  });
});
