import { describe, expect, it } from "vitest";
import { createMockBridge, createMockFs } from "../../bridge/mockBridge";
import type { MockFsFileEntry } from "../../bridge/mockBridge";
import type { NativeBridge } from "../../bridge";
import { FALLBACK_APP_CONFIG } from "../single/defaultConfig";
import type { ReferenceRules } from "../single/referenceRules";
import { createDefaultFrame } from "./folderRules";
import { scanFolders } from "./scan";
import type { FolderFrame, ScanInputs } from "./types";

const RULES: ReferenceRules = {
  maxImages: 9,
  maxVideos: 3,
  maxAudios: 3,
  maxTotal: 12,
  videoTotalSec: 15,
  audioTotalSec: 15,
  clipMinSec: 1,
};
const UPLOAD = FALLBACK_APP_CONFIG.upload;

function entry(name: string, durationSec?: number): MockFsFileEntry {
  return { name, sizeBytes: 1000, mtimeMs: 0, ...(durationSec !== undefined ? { durationSec } : {}) };
}

/** Sets the default frame's Picture 1 / Picture 2 / Video 1 / Audio 1 paths. */
function frame(id: number, paths: { p1?: string; p2?: string; v1?: string; a1?: string }): FolderFrame {
  const base = createDefaultFrame(id);
  const byId: Record<number, string | undefined> = { 1: paths.p1, 2: paths.p2, 3: paths.v1, 4: paths.a1 };
  return { ...base, fields: base.fields.map((f) => ({ ...f, path: byId[f.id] ?? "" })) };
}

interface Call {
  method: string;
  params: unknown;
}

function spy(bridge: NativeBridge): { wrapped: NativeBridge; calls: Call[] } {
  const calls: Call[] = [];
  return {
    calls,
    wrapped: {
      request: (method, params) => {
        calls.push({ method, params });
        return bridge.request(method, params);
      },
      requestWithFiles: (method, params, files) => bridge.requestWithFiles(method, params, files),
      on: (event, handler) => bridge.on(event, handler),
    },
  };
}

function run(bridge: NativeBridge, inputs: ScanInputs, progress: Array<[number, number]> = []) {
  return scanFolders(bridge, inputs, UPLOAD, RULES, (done, total) => progress.push([done, total]));
}

describe("scanFolders", () => {
  it("picks up only the formats each field's card accepts (dotted lists, real mock matching)", async () => {
    const fs = createMockFs({
      folders: {
        "C:\\mix": [
          entry("a.png"),
          entry("b.mp4", 3),
          entry("c.wav", 2),
          entry("d.txt"),
          entry("e.JPG"),
        ],
      },
    });
    const bridge = createMockBridge({ delayMs: 0, fs });
    const result = await run(bridge, { videoDir: "C:\\mix", frames: [frame(1, { p1: "C:\\mix", v1: "C:\\mix", a1: "C:\\mix" })] });

    // The start source takes the videos and the images, each with its kind.
    expect(result.source.map((f) => [f.name, f.kind])).toEqual([
      ["a.png", "image"],
      ["b.mp4", "video"],
      ["e.JPG", "image"],
    ]);
    const [pic, vid, aud] = result.frames[0] ?? [];
    expect(pic).toMatchObject({ kind: "picture", slot: 1, path: "C:\\mix" });
    expect(pic?.files.map((f) => f.name)).toEqual(["a.png", "e.JPG"]);
    expect(vid?.files.map((f) => f.name)).toEqual(["b.mp4"]);
    // Audio takes video containers too.
    expect(aud?.files.map((f) => f.name)).toEqual(["b.mp4", "c.wav"]);
  });

  it("a mixed start source folder is one natural name order with kinds; the shared listings are left as they were", async () => {
    const fs = createMockFs({
      folders: { "C:\\mix": [entry("2.png"), entry("10.mp4", 4), entry("1.mp4", 3), entry("3.jpg")] },
    });
    const result = await run(createMockBridge({ delayMs: 0, fs }), {
      videoDir: "C:\\mix",
      frames: [frame(1, { p1: "C:\\mix", v1: "C:\\mix" })],
    });
    expect(result.source.map((f) => [f.name, f.kind])).toEqual([
      ["1.mp4", "video"],
      ["2.png", "image"],
      ["3.jpg", "image"],
      ["10.mp4", "video"],
    ]);
    // The Picture and Video fields read the same listings: one kind each, no `kind` key.
    const [pic, vid] = result.frames[0] ?? [];
    expect(pic?.files).toEqual([
      { name: "2.png", path: "C:\\mix\\2.png", sizeBytes: 1000, durationSec: null },
      { name: "3.jpg", path: "C:\\mix\\3.jpg", sizeBytes: 1000, durationSec: null },
    ]);
    expect(vid?.files).toEqual([
      { name: "1.mp4", path: "C:\\mix\\1.mp4", sizeBytes: 1000, durationSec: 3 },
      { name: "10.mp4", path: "C:\\mix\\10.mp4", sizeBytes: 1000, durationSec: 4 },
    ]);
  });

  it("measures only videos and audios, once per path, and reports progress", async () => {
    const fs = createMockFs({
      folders: {
        "C:\\v": [entry("a.mp4", 4), entry("b.mp4", 6)],
        "C:\\p": [entry("x.png", 9)],
        "C:\\au": [entry("s.wav", 2.5)],
      },
    });
    const { wrapped, calls } = spy(createMockBridge({ delayMs: 0, fs }));
    const progress: Array<[number, number]> = [];
    const result = await run(
      wrapped,
      { videoDir: "C:\\v", frames: [frame(1, { p1: "C:\\p", v1: "C:\\v", a1: "C:\\au" })] },
      progress,
    );
    const probed = calls.filter((c) => c.method === "fs.probeMediaInfo").map((c) => (c.params as { filePath: string }).filePath);
    expect(probed).toEqual(["C:\\v\\a.mp4", "C:\\v\\b.mp4", "C:\\au\\s.wav"]);
    expect(progress).toEqual([
      [0, 3],
      [1, 3],
      [2, 3],
      [3, 3],
    ]);
    expect(result.source.map((f) => f.durationSec)).toEqual([4, 6]);
    expect(result.frames[0]?.[1]?.files.map((f) => f.durationSec)).toEqual([4, 6]);
    expect(result.frames[0]?.[2]?.files[0]?.durationSec).toBe(2.5);
    expect(result.frames[0]?.[0]?.files[0]?.durationSec).toBeNull();
  });
});
