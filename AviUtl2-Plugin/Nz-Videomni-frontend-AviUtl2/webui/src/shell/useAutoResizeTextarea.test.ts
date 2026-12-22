import { cleanup, fireEvent, render } from "@testing-library/react";
import { createElement, useRef } from "react";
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
});
