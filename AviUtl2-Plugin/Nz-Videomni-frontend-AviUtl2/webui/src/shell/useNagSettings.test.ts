import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
  NAG_ALPHA_DEFAULT,
  NAG_SCALE_DEFAULT,
  NAG_TAU_DEFAULT,
  VSF_SCALE_DEFAULT,
} from "./nagSettings";
import { useNagSettings } from "./useNagSettings";

describe("useNagSettings", () => {
  beforeEach(() => {
    window.localStorage.clear();
  });
  afterEach(() => {
    window.localStorage.clear();
  });

  it("resetParams() restores scale/tau/alpha/vsfScale to their defaults but leaves method/text/enabled alone", () => {
    const { result } = renderHook(() => useNagSettings());

    act(() => {
      result.current.setMethod("vsf");
      result.current.setEnabled(true);
      result.current.setText("no cats");
      result.current.setScale(NAG_SCALE_DEFAULT + 1);
      result.current.setTau(NAG_TAU_DEFAULT + 1);
      result.current.setAlpha(NAG_ALPHA_DEFAULT + 0.1);
      result.current.setVsfScale(VSF_SCALE_DEFAULT + 1);
    });

    act(() => {
      result.current.resetParams();
    });

    expect(result.current.nag.scale).toBe(NAG_SCALE_DEFAULT);
    expect(result.current.nag.tau).toBe(NAG_TAU_DEFAULT);
    expect(result.current.nag.alpha).toBe(NAG_ALPHA_DEFAULT);
    expect(result.current.nag.vsfScale).toBe(VSF_SCALE_DEFAULT);
    // owner decision §UX 3: resetParams() never touches method/text/enabled.
    expect(result.current.nag.method).toBe("vsf");
    expect(result.current.nag.text).toBe("no cats");
    expect(result.current.nag.enabled).toBe(true);
  });
});
