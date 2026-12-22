import { act, renderHook, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { MockBridge } from "../../bridge";
import { createMockBridge } from "../../bridge/mockBridge";
import { FALLBACK_APP_CONFIG } from "./defaultConfig";
import type { KeyframeItem } from "./keyframeUtils";
import { useKeyframes, type KeyframeOutcome, type UseKeyframesResult } from "./useKeyframes";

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

function deferred() {
  let resolve!: () => void;
  const promise = new Promise<void>((r) => {
    resolve = r;
  });
  return { promise, resolve };
}

/** Answers `method` with `handler`; every other method goes to the mock. */
function interceptRequest(bridge: MockBridge, method: string, handler: (params: unknown) => Promise<unknown>) {
  const original = bridge.request.bind(bridge) as (m: string, p: unknown) => Promise<unknown>;
  vi.spyOn(bridge, "request").mockImplementation(((m: string, p: unknown) =>
    m === method ? handler(p) : original(m, p)) as typeof bridge.request);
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

  // --- the last operation on a card wins --------------------------------------

  it("replaceFile: the older upload finishing last does not overwrite the newer one", async () => {
    const older = deferred();
    const bridge = createMockBridge({ delayMs: 0 });
    interceptRequest(bridge, "backend.uploadFile", async (params) => {
      const isOlder = (params as { filePath: string }).filePath === "C:\\a.png";
      if (isOlder) await older.promise;
      return { status: 200, body: { image_id: isOlder ? "image-a" : "image-b" } };
    });
    const { result } = renderHook(() => useKeyframes(FALLBACK_APP_CONFIG, { nativeBridge: bridge }));
    act(() => result.current.addEmpty(0));
    const id = firstItem(result.current).id;

    let pendingA!: Promise<KeyframeOutcome>;
    act(() => {
      pendingA = result.current.replaceFile(id, "C:\\a.png", "a.png");
    });
    await act(async () => {
      expect(await result.current.replaceFile(id, "C:\\b.png", "b.png")).toBe("ready");
    });
    await act(async () => {
      older.resolve();
      expect(await pendingA).toBeNull();
    });

    expect(firstItem(result.current)).toMatchObject({ fileName: "b.png", imageId: "image-b", status: "ready" });
  });

  it("captureIntoCard: a file dropped during the capture stays, and the capture resolves to null", async () => {
    const capture = deferred();
    const bridge = createMockBridge({ delayMs: 0 });
    interceptRequest(bridge, "timeline.captureFrame", async () => {
      await capture.promise;
      return { filePath: "C:\\frame.png", width: 64, height: 64 };
    });
    const { result } = renderHook(() => useKeyframes(FALLBACK_APP_CONFIG, { nativeBridge: bridge }));
    act(() => result.current.addEmpty(0));
    const id = firstItem(result.current).id;

    let pendingCapture!: Promise<KeyframeOutcome>;
    act(() => {
      pendingCapture = result.current.captureIntoCard(id);
    });
    await act(async () => {
      expect(await result.current.replaceFile(id, "C:\\b.png", "b.png")).toBe("ready");
    });
    await act(async () => {
      capture.resolve();
      expect(await pendingCapture).toBeNull();
    });

    expect(firstItem(result.current)).toMatchObject({ fileName: "b.png", status: "ready" });
  });
});
