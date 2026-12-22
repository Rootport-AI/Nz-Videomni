import { act, renderHook, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { createMockBridge } from "../../bridge/mockBridge";
import { FALLBACK_APP_CONFIG } from "./defaultConfig";
import type { KeyframeItem } from "./keyframeUtils";
import { useKeyframes, type UseKeyframesResult } from "./useKeyframes";

// Real timers throughout, mirroring useGeneration.test.ts: the mock bridge's
// simulated delay is 0ms so `waitFor`'s default timeout is more than enough.

/** `result.current.items[0]` is `KeyframeItem | undefined` under
 * `noUncheckedIndexedAccess` — every test here asserts the item exists first
 * (via `toHaveLength`/`waitFor`), so this just gives that a non-null type. */
function firstItem(keyframes: UseKeyframesResult): KeyframeItem {
  const item = keyframes.items[0];
  if (!item) throw new Error("expected at least one keyframe item");
  return item;
}

describe("useKeyframes", () => {
  it(
    "addFromCapture: captureFrame -> uploadFile -> makeThumbnail settles the card into 'ready' with an image_id",
    async () => {
      const mockBridge = createMockBridge({ delayMs: 0 });
      const { result } = renderHook(() => useKeyframes(FALLBACK_APP_CONFIG, { nativeBridge: mockBridge }));

      act(() => {
        void result.current.addFromCapture();
      });

      // The card appears immediately, in the uploading state, before the
      // capture round trip even settles.
      await waitFor(() => expect(result.current.items).toHaveLength(1));
      expect(firstItem(result.current).status).toBe("uploading");
      expect(result.current.isUploading).toBe(true);

      await waitFor(() => expect(firstItem(result.current).status).toBe("ready"));
      const item = firstItem(result.current);
      expect(item.imageId).toMatch(/^mock-image-/);
      expect(item.fileName).toMatch(/\.png$/);
      expect(item.thumbnailDataUrl).toMatch(/^data:image\/png;base64,/);
      expect(result.current.isUploading).toBe(false);
      expect(result.current.conditioningImages).toEqual([
        { image_id: item.imageId, frame_idx: 0, strength: 0.8 },
      ]);
    },
  );

  // --- captureIntoCard -------------------------------------------------------

  it("captureIntoCard: captureFrame -> replaceFile swaps the image onto the existing card, keeping frameIdx/strength", async () => {
    const mockBridge = createMockBridge({ delayMs: 0 });
    const { result } = renderHook(() => useKeyframes(FALLBACK_APP_CONFIG, { nativeBridge: mockBridge }));

    act(() => result.current.addEmpty(12));
    const id = firstItem(result.current).id;
    act(() => result.current.setStrength(id, 0.3));
    expect(firstItem(result.current).status).toBe("empty");

    await act(async () => {
      await result.current.captureIntoCard(id);
    });

    const item = firstItem(result.current);
    // Same single card (no new one added), now filled in from the capture.
    expect(result.current.items).toHaveLength(1);
    expect(item.id).toBe(id);
    expect(item.status).toBe("ready");
    expect(item.fileName).toMatch(/\.png$/);
    expect(item.imageId).toMatch(/^mock-image-/);
    expect(item.frameIdx).toBe(12);
    expect(item.strength).toBe(0.3);
  });

  it("captureIntoCard: ignores a card that is already 'uploading' (no-op, no re-entrant capture)", async () => {
    const mockBridge = createMockBridge({ delayMs: 0, holdUploads: true });
    const { result } = renderHook(() => useKeyframes(FALLBACK_APP_CONFIG, { nativeBridge: mockBridge }));

    act(() => {
      void result.current.addFromCapture(0);
    });
    await waitFor(() => expect(result.current.items).toHaveLength(1));
    const id = firstItem(result.current).id;
    expect(firstItem(result.current).status).toBe("uploading");

    // A second call while the first is still in flight (held open via
    // holdUploads) must be a complete no-op: no second captureFrame/upload
    // round trip, card untouched.
    await act(async () => {
      await result.current.captureIntoCard(id);
    });
    expect(result.current.items).toHaveLength(1);
    expect(firstItem(result.current).status).toBe("uploading");

    mockBridge.releaseUploads();
    await waitFor(() => expect(firstItem(result.current).status).toBe("ready"));
  });
});
