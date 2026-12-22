import { act, renderHook, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { createMockBridge } from "../../bridge/mockBridge";
import { BackendApiError, createApiClient } from "../../api/client";
import type { ApiClient } from "../../api/client";
import { useGenerationSubmit } from "./useGeneration";
import type { GenerateRequest } from "../../api/types";

// U-R1: `useGenerationSubmit` is submit-only — it fires POST /generate(/chain)
// and hands the accepted job_id to `onSubmitted`; polling/insert/completion
// now live in the job ledger (`jobs/JobLedger.tsx` + `JobsContext`), covered by
// their own tests. Real timers throughout (mock bridge delay is 0ms here).

const REQUEST: GenerateRequest = {
  prompt: "a cat riding a skateboard",
  width: 384,
  height: 256,
  num_frames: 17,
  frame_rate: 24,
  seed: 1,
};

function setup(runningPollCount = 1) {
  const mockBridge = createMockBridge({ delayMs: 0, runningPollCount });
  const apiClient = createApiClient(mockBridge);
  return { mockBridge, apiClient };
}

describe("useGenerationSubmit", () => {
  it("holds 'submitting' until onSubmitted resolves (MN-6 double-click window)", async () => {
    const { apiClient } = setup();
    let release!: () => void;
    const onSubmitted = vi.fn(
      () =>
        new Promise<void>((resolve) => {
          release = resolve;
        }),
    );
    const { result } = renderHook(() => useGenerationSubmit({ apiClient, onSubmitted }));

    act(() => result.current.submit(REQUEST));
    await waitFor(() => expect(onSubmitted).toHaveBeenCalled());
    // Still submitting while onSubmitted (the ledger refresh) is pending.
    expect(result.current.submitState.phase).toBe("submitting");

    act(() => release());
    await waitFor(() => expect(result.current.submitState.phase).toBe("idle"));
  });

  // Ruling 107: the envelope's `detail` STRING rides along on the error state
  // (the card shows it as a third line); absent otherwise.
  it("carries the backend's detail string on the error state, and none when there is none", async () => {
    const detail = "pi-H3 のファイルがありません（pi-H3/pi-h3-4steps.safetensors）。";
    const withDetail = {
      generate: vi.fn(() => Promise.reject(new BackendApiError("MODEL_FILE_MISSING", "model file missing", 422, detail))),
    } as unknown as ApiClient;
    const a = renderHook(() => useGenerationSubmit({ apiClient: withDetail }));
    act(() => a.result.current.submit(REQUEST));
    await waitFor(() => expect(a.result.current.submitState.phase).toBe("error"));
    expect(a.result.current.submitState).toEqual({
      phase: "error",
      code: "MODEL_FILE_MISSING",
      message: "model file missing",
      detail,
    });

    // A 409 JOB_BUSY carries no detail: the state is exactly what it was.
    const { apiClient } = setup(50);
    await apiClient.generate(REQUEST);
    const b = renderHook(() => useGenerationSubmit({ apiClient }));
    act(() => b.result.current.submit(REQUEST));
    await waitFor(() => expect(b.result.current.submitState.phase).toBe("error"));
    expect(b.result.current.submitState).toStrictEqual({
      phase: "error",
      code: "JOB_BUSY",
      message: "Another job is already running",
    });
  });

  it("fires onFailed even when the hook unmounted mid-submit (runs before the mounted guard) — X2(a)", async () => {
    // The rollback cleans up MODULE-level reservation state, so it must run even
    // if the screen unmounted (a tab switch) while the submit was in flight —
    // that's exactly why `onFailed` fires ahead of the `mountedRef` guard.
    let rejectFire!: (err: unknown) => void;
    const apiClient = {
      generate: () => new Promise<{ job_id: string }>((_, reject) => {
        rejectFire = reject;
      }),
      generateChain: () => Promise.reject(new Error("unused")),
    } as unknown as ApiClient;

    const onFailed = vi.fn();
    const { result, unmount } = renderHook(() => useGenerationSubmit({ apiClient, onFailed }));

    act(() => result.current.submit(REQUEST));
    // Unmount BEFORE the submit rejects.
    unmount();
    await act(async () => {
      rejectFire(new Error("boom"));
      await Promise.resolve();
    });

    expect(onFailed).toHaveBeenCalledTimes(1);
  });
});
