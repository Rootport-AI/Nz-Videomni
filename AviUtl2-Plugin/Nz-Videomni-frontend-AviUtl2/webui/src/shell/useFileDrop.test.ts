import { act, renderHook, waitFor } from "@testing-library/react";
import type { DragEvent } from "react";
import { describe, expect, it, vi } from "vitest";
import { createMockBridge } from "../bridge/mockBridge";
import { useFileDrop } from "./useFileDrop";

/** Minimal stand-in for a React `DragEvent` — `useFileDrop` only ever reads
 * `preventDefault()` and `dataTransfer.files`, so a full jsdom `DragEvent`
 * (which doesn't implement a real `DataTransfer` anyway) isn't needed. */
function makeEvent(files: File[]): DragEvent<HTMLElement> {
  return {
    preventDefault: vi.fn(),
    dataTransfer: { files },
  } as unknown as DragEvent<HTMLElement>;
}

describe("useFileDrop", () => {
  it("clears isDragOver on drop and calls onFile for an accepted extension", async () => {
    const mockBridge = createMockBridge({ delayMs: 0 });
    const onFile = vi.fn();
    const { result } = renderHook(() => useFileDrop({ accept: ["mp4", "mov"], onFile, nativeBridge: mockBridge }));

    act(() => result.current.handlers.onDragEnter(makeEvent([])));
    expect(result.current.isDragOver).toBe(true);

    act(() => result.current.handlers.onDrop(makeEvent([new File([], "clip.mov")])));
    expect(result.current.isDragOver).toBe(false);

    await waitFor(() => expect(onFile).toHaveBeenCalledWith(expect.stringContaining("clip.mov"), "clip.mov"));
    expect(result.current.error).toBeNull();
  });

  it("sets error 'unsupported' for an extension not in accept, without calling onFile", async () => {
    const mockBridge = createMockBridge({ delayMs: 0 });
    const onFile = vi.fn();
    const { result } = renderHook(() => useFileDrop({ accept: ["mp4"], onFile, nativeBridge: mockBridge }));

    act(() => result.current.handlers.onDrop(makeEvent([new File([], "notes.txt")])));

    await waitFor(() => expect(result.current.error).toBe("unsupported"));
    expect(onFile).not.toHaveBeenCalled();
  });

  it("sets error 'resolveFailed' when ui.resolveDroppedFiles rejects", async () => {
    const mockBridge = createMockBridge({ delayMs: 0, failResolveDroppedFiles: true });
    const onFile = vi.fn();
    const { result } = renderHook(() => useFileDrop({ accept: ["mp4"], onFile, nativeBridge: mockBridge }));

    act(() => result.current.handlers.onDrop(makeEvent([new File([], "clip.mp4")])));

    await waitFor(() => expect(result.current.error).toBe("resolveFailed"));
    expect(onFile).not.toHaveBeenCalled();
  });

  it("disabled ignores dragenter/dragover/drop entirely", async () => {
    const mockBridge = createMockBridge({ delayMs: 0 });
    const onFile = vi.fn();
    const { result } = renderHook(() => useFileDrop({ accept: ["mp4"], onFile, disabled: true, nativeBridge: mockBridge }));

    act(() => result.current.handlers.onDragEnter(makeEvent([])));
    expect(result.current.isDragOver).toBe(false);

    act(() => result.current.handlers.onDrop(makeEvent([new File([], "clip.mp4")])));
    // Give any (incorrectly fired) async resolution a chance to land before
    // asserting nothing happened.
    await new Promise((r) => setTimeout(r, 10));
    expect(onFile).not.toHaveBeenCalled();
    expect(result.current.error).toBeNull();
  });

  // Bug fix (owner real-device report, 2026-07-18): `clear()` on the
  // caller's own state (e.g. GenerationForm's "Remove audio") is entirely
  // independent of this hook's `error` — without `resetErrorSignal`, a
  // rejected drop's "unsupported" message would survive a Clear click since
  // `error` otherwise only resets at the START of the next drop.
  it("resetErrorSignal changing clears a set error", async () => {
    const mockBridge = createMockBridge({ delayMs: 0 });
    const onFile = vi.fn();
    const { result, rerender } = renderHook(
      ({ resetErrorSignal }: { resetErrorSignal: number }) =>
        useFileDrop({ accept: ["mp4"], onFile, nativeBridge: mockBridge, resetErrorSignal }),
      { initialProps: { resetErrorSignal: 0 } },
    );

    act(() => result.current.handlers.onDrop(makeEvent([new File([], "notes.txt")])));
    await waitFor(() => expect(result.current.error).toBe("unsupported"));

    rerender({ resetErrorSignal: 1 });
    expect(result.current.error).toBeNull();
  });
});
