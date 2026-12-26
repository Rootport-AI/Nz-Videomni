import { afterEach, describe, expect, it, vi } from "vitest";
import { dispatchChainCommand, resetChainLiveCommands, subscribeChainCommands } from "./chainLiveCommands";
import type { ChainClipImageCommand, ChainCommand } from "./chainLiveCommands";

const command = (fileName: string): ChainClipImageCommand => ({
  type: "image",
  intent: "image-to-clip-chain",
  clipIndex: 0,
  filePath: `C:\\i\\${fileName}`,
  fileName,
  selection: {
    hasRange: false,
    rangeStart: 0,
    rangeEnd: 0,
    selected: [],
    cursorFrame: 0,
    cursorLayer: 0,
    rate: 30,
    scale: 1,
    sampleRate: 44100,
  },
  projectSize: null,
  seat: { placement: "C", cursor: { layer: 0, frame: 0 } },
});

afterEach(resetChainLiveCommands);

describe("chainLiveCommands", () => {
  it("keeps every command sent before the screen is there and hands them over once, in order", () => {
    dispatchChainCommand(command("a.png"));
    dispatchChainCommand(command("b.png"));
    const listener = vi.fn<(command: ChainCommand) => void>();
    const unsubscribe = subscribeChainCommands(listener);
    dispatchChainCommand(command("c.png"));
    expect(listener.mock.calls.map(([c]) => "fileName" in c && c.fileName)).toEqual(["a.png", "b.png", "c.png"]);

    unsubscribe();
    const next = vi.fn();
    subscribeChainCommands(next);
    expect(next).not.toHaveBeenCalled();
  });
});
