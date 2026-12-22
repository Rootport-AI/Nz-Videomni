import { renderHook, act } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { ReactNode } from "react";
import {
  PrefillPolicyProvider,
  usePrefillPolicy,
  PREFILL_SIZE_POLICY_STORAGE_KEY,
  PREFILL_FPS_POLICY_STORAGE_KEY,
  readStoredSizePolicy,
  readStoredFpsPolicy,
} from "./PrefillPolicyContext";

function wrapper({ children }: { children: ReactNode }) {
  return <PrefillPolicyProvider>{children}</PrefillPolicyProvider>;
}

describe("PrefillPolicyContext", () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  afterEach(() => {
    window.localStorage.clear();
  });

  it("restores each axis from its own persisted key on mount", () => {
    window.localStorage.setItem(PREFILL_SIZE_POLICY_STORAGE_KEY, "project");
    window.localStorage.setItem(PREFILL_FPS_POLICY_STORAGE_KEY, "panel");
    const { result } = renderHook(() => usePrefillPolicy(), { wrapper });
    expect(result.current.sizePolicy).toBe("project");
    expect(result.current.fpsPolicy).toBe("panel");
  });

  it("台帳 §1-114: a stored retired \"defaults\" (the former Dev) falls back to each axis default (no migration)", () => {
    window.localStorage.setItem(PREFILL_SIZE_POLICY_STORAGE_KEY, "defaults");
    window.localStorage.setItem(PREFILL_FPS_POLICY_STORAGE_KEY, "defaults");
    const { result } = renderHook(() => usePrefillPolicy(), { wrapper });
    expect(result.current.sizePolicy).toBe("material");
    expect(result.current.fpsPolicy).toBe("project");
    expect(readStoredSizePolicy()).toBe("material");
    expect(readStoredFpsPolicy()).toBe("project");
  });

  it("setSizePolicy/setFpsPolicy update state and persist each choice independently", () => {
    const { result } = renderHook(() => usePrefillPolicy(), { wrapper });

    act(() => {
      result.current.setSizePolicy("panel");
    });
    expect(result.current.sizePolicy).toBe("panel");
    // The fps axis is untouched by a size-axis change.
    expect(result.current.fpsPolicy).toBe("project");
    expect(window.localStorage.getItem(PREFILL_SIZE_POLICY_STORAGE_KEY)).toBe("panel");

    act(() => {
      result.current.setFpsPolicy("project");
    });
    expect(result.current.fpsPolicy).toBe("project");
    expect(result.current.sizePolicy).toBe("panel");
    expect(window.localStorage.getItem(PREFILL_FPS_POLICY_STORAGE_KEY)).toBe("project");
    expect(readStoredSizePolicy()).toBe("panel");
    expect(readStoredFpsPolicy()).toBe("project");
  });

  it("§3-13: setFpsPolicy('material') is kept and persisted as material (no coercion)", () => {
    const { result } = renderHook(() => usePrefillPolicy(), { wrapper });

    act(() => {
      result.current.setFpsPolicy("material");
    });
    // The fps axis stores "material" verbatim — the X1 二重防御 that rewrote it
    // to "project" is gone now that the choice does something.
    expect(result.current.fpsPolicy).toBe("material");
    expect(window.localStorage.getItem(PREFILL_FPS_POLICY_STORAGE_KEY)).toBe("material");
    expect(readStoredFpsPolicy()).toBe("material");

    // The SIZE axis accepts "material" too, and the two stay independent.
    act(() => {
      result.current.setSizePolicy("material");
    });
    expect(result.current.sizePolicy).toBe("material");
    expect(window.localStorage.getItem(PREFILL_SIZE_POLICY_STORAGE_KEY)).toBe("material");
  });
});
