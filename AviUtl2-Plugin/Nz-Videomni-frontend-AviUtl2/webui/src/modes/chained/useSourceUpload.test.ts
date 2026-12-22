import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createMockBridge } from "../../bridge/mockBridge";
import { useSourceUpload } from "./useSourceUpload";

describe("useSourceUpload", () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  describe("uploadPath (already-resolved file path, skipping ui.pickFile)", () => {
    it("generation token: a clear() mid-upload discards the stale result once it settles (no resurrection to 'ready')", async () => {
      const mockBridge = createMockBridge({ delayMs: 0, holdUploads: true });
      const { result } = renderHook(() => useSourceUpload("video", { nativeBridge: mockBridge }));

      act(() => {
        void result.current.uploadPath("C:\\Users\\mock\\Videos\\clip.mp4", "clip.mp4");
      });
      await waitFor(() => expect(result.current.state.status).toBe("uploading"));

      act(() => result.current.clear());
      expect(result.current.state.status).toBe("idle");

      act(() => {
        mockBridge.releaseUploads();
      });
      // Give the now-released upload a real tick to settle; it must stay idle.
      await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 0));
      });
      expect(result.current.state.status).toBe("idle");
    });

    it("generation token: a second uploadPath() call supersedes the first, whose late result is discarded", async () => {
      const mockBridge = createMockBridge({ delayMs: 0, holdUploads: true });
      const { result } = renderHook(() => useSourceUpload("video", { nativeBridge: mockBridge }));

      act(() => {
        void result.current.uploadPath("C:\\Users\\mock\\Videos\\first.mp4", "first.mp4");
      });
      await waitFor(() => expect(result.current.state.status).toBe("uploading"));

      // Re-picking before the first upload settles supersedes it in place —
      // `clear()` isn't involved here, just a second `uploadPath()` call.
      act(() => {
        void result.current.uploadPath("C:\\Users\\mock\\Videos\\second.mp4", "second.mp4");
      });
      expect(result.current.state.fileName).toBe("second.mp4");

      act(() => {
        mockBridge.releaseUploads();
      });
      await waitFor(() => expect(result.current.state.status).toBe("ready"));
      // The surviving state is the SECOND call's, not a stale first result.
      expect(result.current.state.fileName).toBe("second.mp4");
    });
  });
  // §1-6（元動画の範囲トリム, 契約v10）: `query` 未指定時にリクエストへキーが
  // 生えないことが「無トリム時のバイト等価」のFE側の要。
  describe("uploadPath query / trimFailed (§1-6, contract v10)", () => {
    it("omitting `query` sends EXACTLY the pre-v10 params (no key, not even undefined)", async () => {
      const mockBridge = createMockBridge({ delayMs: 0 });
      const spy = vi.spyOn(mockBridge, "request");
      const { result } = renderHook(() => useSourceUpload("video", { nativeBridge: mockBridge }));

      await act(async () => {
        await result.current.uploadPath("C:\\v\\clip.mp4", "clip.mp4");
      });

      expect(spy).toHaveBeenCalledWith("backend.uploadFile", { kind: "video", filePath: "C:\\v\\clip.mp4" });
      expect(result.current.state.trimFailed).toBe(false);
    });
  });
});
