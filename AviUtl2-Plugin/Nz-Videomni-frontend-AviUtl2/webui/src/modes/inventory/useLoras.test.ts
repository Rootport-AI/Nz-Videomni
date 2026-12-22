import { renderHook, waitFor } from "@testing-library/react";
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
});
