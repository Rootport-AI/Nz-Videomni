import { useCallback, useLayoutEffect, useRef } from "react";
import type { RefObject } from "react";
import "../styles/autoResizeTextarea.css";

export interface UseAutoResizeTextareaOptions {
  /** Floor height in rows (also applied as inline `min-height`). */
  minRows: number;
  /** Automatic expansion ceiling in rows before switching to scrollbar + vertical resize handle. */
  maxRows: number;
}

interface AutoResizeState {
  isOverflowing: boolean;
  manualHeightPx: number | null;
  lastAppliedStyleHeight: string;
  lastObservedWidth: number;
}

const OVERFLOW_ATTR = "data-auto-resize-overflow";
/** 1px tolerance in padding-box comparison so sub-pixel rounding at high DPI
 * (e.g. Windows 150%) does not falsely trigger overflow at exactly `maxRows`. */
const OVERFLOW_EPSILON_PX = 1;
const DEFAULT_LINE_HEIGHT_PX = 21;
const DEFAULT_LINE_HEIGHT_RATIO = 1.5;

function parsePx(value: string): number {
  const parsed = Number.parseFloat(value);
  return Number.isFinite(parsed) ? parsed : 0;
}

function resolveLineHeight(style: CSSStyleDeclaration): number {
  const lineHeight = Number.parseFloat(style.lineHeight);
  if (Number.isFinite(lineHeight) && lineHeight > 0) return lineHeight;
  const fontSize = Number.parseFloat(style.fontSize);
  if (Number.isFinite(fontSize) && fontSize > 0) return fontSize * DEFAULT_LINE_HEIGHT_RATIO;
  return DEFAULT_LINE_HEIGHT_PX;
}

/** True when the textarea cannot be reliably measured (hidden tab `[hidden]`,
 * collapsed `<details>` where Chromium's `content-visibility: hidden` can keep
 * a cached non-zero `offsetWidth`, or jsdom with default width 0). */
function isHiddenTextarea(el: HTMLTextAreaElement): boolean {
  return el.offsetWidth === 0 || el.closest("details:not([open])") !== null;
}

/** Detects a user drag on the native resize handle (`el.style.height` changed
 * externally while overflowing) and records the manual height. Called both in
 * `ResizeObserver` and at the top of `syncHeight` before collapsing height to
 * `0px` so a value update racing ahead of `ResizeObserver` cannot lose a fresh
 * manual resize. */
function captureManualResizeIfChanged(el: HTMLTextAreaElement, state: AutoResizeState): boolean {
  if (!state.isOverflowing) return false;
  const currentStyleHeight = el.style.height;
  if (currentStyleHeight === state.lastAppliedStyleHeight) return false;
  const parsed = Number.parseFloat(currentStyleHeight);
  if (!Number.isFinite(parsed) || parsed <= 0) return false;
  state.manualHeightPx = parsed;
  state.lastAppliedStyleHeight = currentStyleHeight;
  return true;
}

/**
 * Automatically grows and shrinks a `<textarea>` between `minRows` and
 * `maxRows` as its value or laid-out width changes. Once content exceeds
 * `maxRows`, sets `data-auto-resize-overflow="true"` (revealing scrollbar and
 * vertical resize handle via `styles/autoResizeTextarea.css`) and remembers any
 * user-dragged height until the content fits within `maxRows` again.
 *
 * Returns a stable `syncHeight` callback for callers that need an immediate
 * synchronous re-measure (e.g. `<details onToggle>` when opening).
 */
export function useAutoResizeTextarea(
  ref: RefObject<HTMLTextAreaElement | null>,
  value: string,
  options: UseAutoResizeTextareaOptions,
): () => void {
  const { minRows, maxRows } = options;
  const stateRef = useRef<AutoResizeState>({
    isOverflowing: false,
    manualHeightPx: null,
    lastAppliedStyleHeight: "",
    lastObservedWidth: 0,
  });

  const syncHeight = useCallback(() => {
    const el = ref.current;
    if (!el) return;

    const state = stateRef.current;
    if (isHiddenTextarea(el)) {
      state.lastObservedWidth = 0;
      return;
    }

    captureManualResizeIfChanged(el, state);

    const style = window.getComputedStyle(el);
    const lineHeight = resolveLineHeight(style);
    const paddingY = parsePx(style.paddingTop) + parsePx(style.paddingBottom);
    const borderY = parsePx(style.borderTopWidth) + parsePx(style.borderBottomWidth);
    const isBorderBox = style.boxSizing === "border-box";

    const minInner = lineHeight * minRows + paddingY;
    const maxInner = lineHeight * maxRows + paddingY;
    const toStyleHeightPx = (inner: number): number =>
      Math.ceil(isBorderBox ? inner + borderY : inner - paddingY);
    const minHeightPx = toStyleHeightPx(minInner);
    const maxHeightPx = toStyleHeightPx(maxInner);

    const prevOverflowY = el.style.overflowY;
    const prevScrollTop = el.scrollTop;
    const prevWinX = window.scrollX;
    const prevWinY = window.scrollY;

    // Collapse both `minHeight` and `height` with scrollbars suppressed during
    // measurement so `scrollHeight` reports true padding-box content height
    // without hysteresis or high-DPI `min-height` rounding feedback.
    el.style.overflowY = "hidden";
    el.style.minHeight = "0px";
    el.style.height = "0px";
    const contentPlusPaddingPx = el.scrollHeight;
    el.style.overflowY = prevOverflowY;
    el.style.minHeight = `${minHeightPx}px`;

    const overflowing = contentPlusPaddingPx > maxInner + OVERFLOW_EPSILON_PX;
    state.isOverflowing = overflowing;

    let targetHeightPx: number;
    if (!overflowing) {
      state.manualHeightPx = null;
      el.removeAttribute(OVERFLOW_ATTR);
      targetHeightPx = toStyleHeightPx(Math.max(minInner, contentPlusPaddingPx));
    } else {
      el.setAttribute(OVERFLOW_ATTR, "true");
      targetHeightPx = state.manualHeightPx !== null ? Math.max(minHeightPx, state.manualHeightPx) : maxHeightPx;
    }

    el.style.height = `${targetHeightPx}px`;
    state.lastAppliedStyleHeight = el.style.height;
    state.lastObservedWidth = el.offsetWidth;

    el.scrollTop = overflowing ? prevScrollTop : 0;
    if (window.scrollX !== prevWinX || window.scrollY !== prevWinY) {
      window.scrollTo(prevWinX, prevWinY);
    }
  }, [ref, minRows, maxRows]);

  useLayoutEffect(() => {
    syncHeight();
  }, [value, syncHeight]);

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === "undefined") return;

    const state = stateRef.current;
    let rafId: number | null = null;

    const scheduleSync = () => {
      if (typeof requestAnimationFrame === "undefined") {
        syncHeight();
        return;
      }
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
      }
      rafId = requestAnimationFrame(() => {
        rafId = null;
        syncHeight();
      });
    };

    const observer = new ResizeObserver(() => {
      if (isHiddenTextarea(el)) {
        state.lastObservedWidth = 0;
        return;
      }
      const manualChanged = captureManualResizeIfChanged(el, state);
      const currentWidth = el.offsetWidth;
      if (manualChanged) {
        // Skip width-triggered resync on a manual-drag frame (e.g. if the
        // page's vertical scrollbar toggled while dragging) so the drag is not
        // interrupted.
        state.lastObservedWidth = currentWidth;
        return;
      }
      const widthChanged = Math.abs(currentWidth - state.lastObservedWidth) >= 1;
      state.lastObservedWidth = currentWidth;
      if (widthChanged) {
        scheduleSync();
      }
    });

    observer.observe(el);

    return () => {
      observer.disconnect();
      if (rafId !== null && typeof cancelAnimationFrame !== "undefined") {
        cancelAnimationFrame(rafId);
      }
      rafId = null;
      state.lastObservedWidth = 0;
    };
  }, [ref, syncHeight]);

  return syncHeight;
}
