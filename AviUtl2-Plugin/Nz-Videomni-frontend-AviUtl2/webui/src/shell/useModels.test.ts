import { act, renderHook, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { ApiClient } from "../api/client";
import { createApiClient } from "../api/client";
import { createMockBridge } from "../bridge/mockBridge";
import type { ModelsResponse } from "../api/types";
import type { TrackPipelineLoad } from "../jobs/JobsContext";
import { useModels } from "./useModels";

const DESCRIPTOR_ORDER = ["transformer", "text_encoder", "video_vae", "audio"];

/** A client whose `GET /models` is the mock fixture put through `mutate` —
 * used below to reproduce a response that reached the WebUI with its object
 * keys reordered, which no fixture can produce on its own. */
function clientWithModels(mutate: (models: ModelsResponse) => ModelsResponse): ApiClient {
  const real = createApiClient(createMockBridge({ delayMs: 0 }));
  return { ...real, getModels: async () => mutate(await real.getModels()) };
}

/** Rebuilds an object with its keys in `order` (JS keeps string-key insertion
 * order, so this really does change what `Object.keys` returns). */
function reKey<T>(obj: Record<string, T>, order: readonly string[]): Record<string, T> {
  return Object.fromEntries(order.map((k) => [k, obj[k] as T]));
}

describe("useModels", () => {
  it("categoryOrder ignores the categories object's key order (2026-08-20 regression)", async () => {
    // The response the WebUI actually received on the real device had its
    // category keys alphabetised somewhere between the server and here (the
    // AviUtl2 plugin's WebView2 message channel is the only step that is not
    // ours). Reproduce exactly that: keys scrambled, `category_order` intact.
    const scrambled = ["audio", "text_encoder", "transformer", "video_vae"];
    const apiClient = clientWithModels((models) => ({
      ...models,
      categories: reKey(models.categories, scrambled) as ModelsResponse["categories"],
      base_models: (models.base_models ?? []).map((b) => ({
        ...b,
        categories: reKey(b.categories, scrambled),
      })),
    }));

    const { result } = renderHook(() => useModels({ apiClient }));
    await waitFor(() => expect(result.current.list.status).toBe("ready"));

    expect(result.current.categoryOrder).toEqual(DESCRIPTOR_ORDER);
  });

  it("loadPipeline() success updates the selected category's active name (via refresh)", async () => {
    const apiClient = createApiClient(createMockBridge({ delayMs: 0 }));
    const { result } = renderHook(() => useModels({ apiClient }));
    await waitFor(() => expect(result.current.list.status).toBe("ready"));

    act(() => {
      result.current.setSelection("transformer", "Sulphur-2-base-distil-Q4_K_M");
    });
    act(() => {
      result.current.loadPipeline();
    });
    expect(result.current.load.status).toBe("loading");

    await waitFor(() => expect(result.current.load.status).toBe("done"));
    if (result.current.load.status !== "done") throw new Error("unreachable");
    expect(result.current.load.models.transformer).toBe("Sulphur-2-base-distil-Q4_K_M");

    await waitFor(() => {
      if (result.current.list.status !== "ready") throw new Error("not ready");
      expect(result.current.list.models.categories.transformer.active).toBe("Sulphur-2-base-distil-Q4_K_M");
    });
  });

  it("loadPipeline() hands its request to trackLoad exactly once", async () => {
    const apiClient = createApiClient(createMockBridge({ delayMs: 0 }));
    const tracked = vi.fn();
    const trackLoad: TrackPipelineLoad = (promise) => {
      tracked();
      return promise;
    };
    const { result } = renderHook(() => useModels({ apiClient, trackLoad }));
    await waitFor(() => expect(result.current.list.status).toBe("ready"));

    // The `GET /models` on mount is NOT a pipeline load.
    expect(tracked).not.toHaveBeenCalled();

    act(() => {
      result.current.loadPipeline();
    });
    expect(tracked).toHaveBeenCalledTimes(1);
    await waitFor(() => expect(result.current.load.status).toBe("done"));
  });

  it("loadPipeline() sends timeoutMs=600000 to the bridge (model swap can take minutes)", async () => {
    const bridge = createMockBridge({ delayMs: 0 });
    const requestSpy = vi.spyOn(bridge, "request");
    const apiClient = createApiClient(bridge);

    const { result } = renderHook(() => useModels({ apiClient }));
    await waitFor(() => expect(result.current.list.status).toBe("ready"));

    act(() => {
      result.current.loadPipeline();
    });
    await waitFor(() => expect(result.current.load.status).toBe("done"));

    const loadCall = requestSpy.mock.calls.find(
      ([method, params]) =>
        method === "backend.request" && (params as { path?: string }).path === "/api/v1/pipeline/load",
    );
    expect(loadCall).toBeDefined();
    expect((loadCall?.[1] as { timeoutMs?: number }).timeoutMs).toBe(600_000);
  });
});
