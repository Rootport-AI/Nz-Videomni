import { act, renderHook, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { createApiClient } from "../../api/client";
import { createMockBridge } from "../../bridge/mockBridge";
import { useLoras } from "./useLoras";

describe("useLoras", () => {
  it("refetches whenever `refreshKey` changes, and only then (台帳 §1-104)", async () => {
    const base = createApiClient(createMockBridge({ delayMs: 0 }));
    const getLoras = vi.fn(() => base.getLoras());
    const apiClient = { ...base, getLoras };
    const { result, rerender } = renderHook(({ key }: { key: string }) => useLoras({ apiClient, refreshKey: key }), {
      initialProps: { key: "LTX23" },
    });

    await waitFor(() => expect(result.current.status).toBe("ready"));
    expect(getLoras).toHaveBeenCalledTimes(1);

    rerender({ key: "LTX23" });
    expect(getLoras).toHaveBeenCalledTimes(1);

    rerender({ key: "MiniMaxH3" });
    await waitFor(() => expect(getLoras).toHaveBeenCalledTimes(2));
  });

  it("`refresh` refetches every mounted list, not only its own", async () => {
    const base = createApiClient(createMockBridge({ delayMs: 0 }));
    const inventoryClient = { ...base, getLoras: vi.fn(() => base.getLoras()) };
    const shellClient = { ...base, getLoras: vi.fn(() => base.getLoras()) };
    const inventory = renderHook(() => useLoras({ apiClient: inventoryClient }));
    const shell = renderHook(() => useLoras({ apiClient: shellClient }));
    await waitFor(() => expect(inventory.result.current.status).toBe("ready"));
    await waitFor(() => expect(shell.result.current.status).toBe("ready"));

    await act(() => inventory.result.current.refresh());
    expect(inventoryClient.getLoras).toHaveBeenCalledTimes(2);
    expect(shellClient.getLoras).toHaveBeenCalledTimes(2);

    // A list whose screen is gone drops out.
    shell.unmount();
    await act(() => inventory.result.current.refresh());
    expect(shellClient.getLoras).toHaveBeenCalledTimes(2);
  });
});
