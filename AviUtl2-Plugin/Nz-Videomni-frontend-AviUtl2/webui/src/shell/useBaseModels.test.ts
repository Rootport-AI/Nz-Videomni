import { act, renderHook, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { BackendApiError, createApiClient } from "../api/client";
import type { ApiClient } from "../api/client";
import { createMockBridge } from "../bridge/mockBridge";
import { useBaseModels } from "./useBaseModels";
import type { BaseModelSwitchOutcome } from "./useBaseModels";
import type { TrackPipelineLoad } from "../jobs/JobsContext";

/** A client that answers `GET /models` from the mock bridge (so the option
 * list is realistic) but fails `POST /pipeline/load` with a specific backend
 * error. Used for the two 409 guards, which the fixture server cannot produce
 * on its own: its loads are instantaneous (no `PIPELINE_LOADING` window) and
 * driving a real job in just to reach `JOB_BUSY` would test the fixture's job
 * bookkeeping rather than this hook's classification. */
function clientRejectingLoadWith(err: unknown): ApiClient {
  const real = createApiClient(createMockBridge({ delayMs: 0 }));
  return {
    ...real,
    loadPipeline: () => Promise.reject(err),
  };
}

/** A pass-through `TrackPipelineLoad` with a plain counter beside it —
 * `vi.fn` cannot carry the generic signature, and the tests only ever ask how
 * many times it ran. */
function countingTrackLoad(): { spy: ReturnType<typeof vi.fn>; trackLoad: TrackPipelineLoad } {
  const spy = vi.fn();
  return {
    spy,
    trackLoad: (promise) => {
      spy();
      return promise;
    },
  };
}

async function renderReady(apiClient: ApiClient) {
  const view = renderHook(() => useBaseModels({ apiClient }));
  await waitFor(() => expect(view.result.current.options.length).toBeGreaterThan(0));
  return view;
}

describe("useBaseModels", () => {
  it("a successful switch moves `current` and re-reads GET /models", async () => {
    const apiClient = createApiClient(createMockBridge({ delayMs: 0, ltx25Install: "full" }));
    const loadPipeline = vi.spyOn(apiClient, "loadPipeline");
    const { result } = await renderReady(apiClient);

    await act(async () => {
      await expect(result.current.switchBaseModel("LTX25")).resolves.toEqual({ kind: "switched", id: "LTX25" });
    });

    expect(result.current.current).toBe("LTX25");
    // Switching IS loading (§6.1), with no per-category selection of its own.
    expect(loadPipeline).toHaveBeenCalledWith({}, "LTX25");
    // The refetch is what makes the `active` flag follow the swap.
    expect(result.current.options.find((o) => o.id === "LTX25")).toBeDefined();
  });

  it("a base model with nothing on disk is refused locally — no request, no movement", async () => {
    const apiClient = createApiClient(createMockBridge({ delayMs: 0, ltx25Install: "none" }));
    const loadPipeline = vi.spyOn(apiClient, "loadPipeline");
    const { result } = await renderReady(apiClient);

    await act(async () => {
      await expect(result.current.switchBaseModel("LTX25")).resolves.toEqual({
        kind: "not-installed",
        id: "LTX25",
        displayName: "LTX 2.5",
      });
    });

    expect(loadPipeline).not.toHaveBeenCalled();
    expect(result.current.current).toBe("LTX23");
  });

  it("trackLoad wraps exactly one request per switch, and none for a local refusal", async () => {
    const apiClient = createApiClient(createMockBridge({ delayMs: 0, ltx25Install: "full" }));
    const { spy: tracked, trackLoad } = countingTrackLoad();
    const view = renderHook(() => useBaseModels({ apiClient, trackLoad }));
    await waitFor(() => expect(view.result.current.options.length).toBeGreaterThan(0));

    // The `GET /models` on mount is NOT a pipeline load.
    expect(tracked).not.toHaveBeenCalled();

    await act(async () => {
      await view.result.current.switchBaseModel("LTX25");
    });
    expect(tracked).toHaveBeenCalledTimes(1);
  });

  it("a partial install is NOT short-circuited — the server gets to say why", async () => {
    const apiClient = createApiClient(createMockBridge({ delayMs: 0, ltx25Install: "partial" }));
    const loadPipeline = vi.spyOn(apiClient, "loadPipeline");
    const { result } = await renderReady(apiClient);

    let outcome: BaseModelSwitchOutcome | undefined;
    await act(async () => {
      outcome = await result.current.switchBaseModel("LTX25");
    });

    expect(loadPipeline).toHaveBeenCalledWith({}, "LTX25");
    // 422 carries the server's `detail` through untouched.
    expect(outcome?.kind).toBe("rejected");
    expect(outcome?.kind === "rejected" ? outcome.reason : "").toContain("registered model file missing");
    expect(result.current.current).toBe("LTX23");
  });

  it("409 JOB_BUSY is its own outcome and reverts the selection", async () => {
    const apiClient = clientRejectingLoadWith(
      new BackendApiError("JOB_BUSY", "A job is already running (the server runs one job at a time)", 409),
    );
    const { result } = await renderReady(apiClient);

    await act(async () => {
      await expect(result.current.switchBaseModel("LTX25")).resolves.toEqual({ kind: "busy" });
    });

    expect(result.current.current).toBe("LTX23");
  });

  // ── 2026-08-31: activeEngineFamily (comfort-budget table key) ──────────────

  it("activeEngineFamily reflects the ACTIVE base model, and stays on the OLD family while a switch is in flight", async () => {
    // Mirrors "carries each base model's unsupported_features and reports the
    // ACTIVE one's" above, for the sibling field threaded to
    // `shell/comfortTable.ts`'s `resolveComfortRow`.
    const real = createApiClient(createMockBridge({ delayMs: 0, ltx25Install: "full" }));
    let releaseLoad: () => void = () => {};
    const gate = new Promise<void>((resolve) => {
      releaseLoad = resolve;
    });
    const apiClient: ApiClient = {
      ...real,
      loadPipeline: async (models, baseModel) => {
        await gate;
        return real.loadPipeline(models, baseModel);
      },
    };
    const { result } = await renderReady(apiClient);

    expect(result.current.options[0]?.engineFamily).toBe("ltx");
    expect(result.current.options[1]?.engineFamily).toBe("ltx25");
    // LTX 2.3 (the loaded/default model) is what is ACTIVE.
    expect(result.current.activeEngineFamily).toBe("ltx");

    let outcome: Promise<BaseModelSwitchOutcome>;
    act(() => {
      outcome = result.current.switchBaseModel("LTX25");
    });

    // `current` (the DISPLAYED selection) moves optimistically to `pending`...
    await waitFor(() => expect(result.current.current).toBe("LTX25"));
    // ...but `activeEngineFamily` (read off `active`, not `current` — see its
    // own doc comment) must NOT: the pipeline has not actually loaded yet, so
    // moving the comfort marker's line early would advertise a ceiling that
    // does not apply.
    expect(result.current.activeEngineFamily).toBe("ltx");

    releaseLoad();
    await act(async () => {
      await outcome;
    });

    // The switch completed — `active` (and therefore the family) followed.
    expect(result.current.activeEngineFamily).toBe("ltx25");
  });

  // ── MiniMax H3 第 2 弾: activeConstraints ────────────────────────────────

  it("activeConstraints follows the ACTIVE base model and keeps its identity across a refresh", async () => {
    const { result } = await renderReady(createApiClient(createMockBridge({ delayMs: 0 })));
    // LTX 2.3 publishes the LTX rules.
    expect(result.current.activeConstraints.frameGrid).toEqual({ step: 8, offset: 1 });
    expect(result.current.activeConstraints.sampling).toBeNull();

    await act(async () => {
      await result.current.switchBaseModel("MiniMaxH3");
    });
    const h3 = result.current.activeConstraints;
    expect(h3.frameGrid).toEqual({ step: 17, offset: 5 });
    expect(h3.minNumFrames).toBe(22);
    expect(h3.dimensionMultiple).toBe(32);
    expect(h3.frameRate).toEqual({ min: 24, max: 24 });
    expect(h3.sampling?.shift_video.default).toBe(12);

    // A refresh rebuilds `options`; an unchanged block must not look like a
    // switch (Create resets its sliders on a new object).
    await act(async () => {
      await result.current.refresh();
    });
    expect(result.current.activeConstraints).toBe(h3);
  });
});
