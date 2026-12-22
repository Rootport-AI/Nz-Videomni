import { describe, expect, it } from "vitest";
import { createInitialState } from "../single/referenceRules";
import type { ReferenceKind, ReferenceRules } from "../single/referenceRules";
import {
  buildRowPlan,
  effectiveClip,
  initialClipRefs,
  rowBlockReasons,
  rowIgnoredClips,
} from "./rowModel";
import type { RowEnv } from "./rowModel";
import type { OpeningFile, ScanResult, ScannedField, ScannedFile, V2vRow } from "./types";

const RULES: ReferenceRules = {
  maxImages: 9,
  maxVideos: 3,
  maxAudios: 3,
  maxTotal: 12,
  videoTotalSec: 15,
  audioTotalSec: 15,
  clipMinSec: 1,
};

const MB = 1024 * 1024;

function file(dir: string, name: string, extra: Partial<ScannedFile> = {}): ScannedFile {
  return { name, path: `${dir}\\${name}`, sizeBytes: 1000, durationSec: null, ...extra };
}

/** An opening video of the start source. */
function video(dir: string, name: string, extra: Partial<ScannedFile> = {}): OpeningFile {
  return { ...file(dir, name, extra), kind: "video" };
}

/** An opening image of the start source. */
function image(dir: string, name: string, extra: Partial<ScannedFile> = {}): OpeningFile {
  return { ...file(dir, name, extra), kind: "image" };
}

function field(kind: ReferenceKind, slot: number, dir: string, list: ScannedFile[]): ScannedField {
  return { kind, slot, path: dir, files: list };
}

function makeScan(opts: { source?: OpeningFile[]; frames?: ScannedField[][]; rules?: ReferenceRules } = {}): ScanResult {
  return {
    inputs: { videoDir: "S", frames: [] },
    source: opts.source ?? [],
    frames: opts.frames ?? [],
    rules: opts.rules ?? RULES,
  };
}

function row(index: number, patch: Partial<V2vRow> = {}): V2vRow {
  return { index, mainPrompt: "", clipEdits: {}, stat: "Waiting", output: "", error: "", ...patch };
}

const ENV: RowEnv = {
  clipCount: 2,
  clip0Frames: 49,
  minFramesWithSource: 39,
  contextFrames: 22,
  frameRate: 24,
  maxBytes: { image: 20 * MB, video: 200 * MB, audio: 200 * MB },
  fillFollowing: true,
};

/** Frame 1: Picture 1 (2 files), Video 1 (1 file, 4 s). Frame 2: Picture 1 (2 files). */
function standardScan(source: OpeningFile[] = [video("S", "a.mp4", { durationSec: 5 }), video("S", "b.mp4", { durationSec: 5 })]): ScanResult {
  return makeScan({
    source,
    frames: [
      [
        field("picture", 1, "P", [file("P", "1.png"), file("P", "2.png")]),
        field("video", 1, "V", [file("V", "v1.mp4", { durationSec: 4 })]),
      ],
      [field("picture", 1, "Q", [file("Q", "q1.png"), file("Q", "q2.png")])],
    ],
  });
}

describe("initialClipRefs", () => {
  it("puts the row's file of each field into the card of the same kind and position", () => {
    const refs = initialClipRefs(standardScan(), 0, 0, true);
    expect(refs.enabled).toBe(true);
    expect(refs.a2vSlot).toBeNull();
    expect(refs.slots.picture[0]).toMatchObject({
      kind: "picture",
      slot: 1,
      status: "ready",
      id: null,
      fileName: "1.png",
      filePath: "P\\1.png",
      durationSec: null,
      addedAt: 1,
    });
    expect(refs.slots.video[0]).toMatchObject({ slot: 1, status: "ready", filePath: "V\\v1.mp4", durationSec: 4, addedAt: 2 });
    expect(refs.slots.picture[1]?.status).toBe("empty");
  });

  it("the position follows the field's slot (Picture 2 goes into card 2)", () => {
    const scan = makeScan({ frames: [[field("picture", 2, "P2", [file("P2", "x.png")])]] });
    const refs = initialClipRefs(scan, 0, 0, true);
    expect(refs.slots.picture[0]?.status).toBe("empty");
    expect(refs.slots.picture[1]).toMatchObject({ slot: 2, fileName: "x.png", addedAt: 1 });
  });
});

describe("effectiveClip", () => {
  it("a prompt-only edit (refs null) follows fillFollowing; a card-touched edit does not", () => {
    const scan = standardScan();
    const promptOnly = row(0, { clipEdits: { 2: { promptMode: "replace", prompt: "p", refs: null } } });
    const on = effectiveClip(promptOnly, scan, 2, true);
    expect(on).toMatchObject({ promptMode: "replace", prompt: "p" });
    expect(on.refs.slots.picture[0]?.fileName).toBe("q1.png");
    expect(effectiveClip(promptOnly, scan, 2, false).refs.slots.picture[0]?.status).toBe("empty");

    const touchedRefs = initialClipRefs(scan, 0, 2, true);
    const touched = row(0, { clipEdits: { 2: { promptMode: "add", prompt: "", refs: touchedRefs } } });
    expect(effectiveClip(touched, scan, 2, false).refs).toBe(touchedRefs);
    expect(effectiveClip(touched, scan, 2, true).refs).toBe(touchedRefs);
  });
});

describe("rowBlockReasons", () => {
  it("sourceTooShort: only when the length is known", () => {
    const short = standardScan([video("S", "a.mp4", { durationSec: 0.5 })]);
    expect(rowBlockReasons(row(0), short, ENV)).toEqual([{ code: "sourceTooShort", frames: 22 }]);
    // 22/24 s rounds to exactly 22 frames: not short
    const edge = standardScan([video("S", "a.mp4", { durationSec: 22 / 24 })]);
    expect(rowBlockReasons(row(0), edge, ENV)).toEqual([]);
    const unknown = standardScan([video("S", "a.mp4", { durationSec: null })]);
    expect(rowBlockReasons(row(0), unknown, ENV)).toEqual([]);
  });

  it("an image row with one clip: noSourceSingleClip only (no sourceTooShort / clip0TooShort, even at 22 frames)", () => {
    // A length below the 22 context frames would be sourceTooShort on a video row.
    const scan = standardScan([image("S", "a.png", { durationSec: 0.5 }), video("S", "b.mp4", { durationSec: 5 })]);
    const oneClip = { ...ENV, clipCount: 1, clip0Frames: 22 };
    expect(rowBlockReasons(row(0), scan, oneClip)).toEqual([{ code: "noSourceSingleClip" }]);
    // The video row next to it keeps the video rules.
    expect(rowBlockReasons(row(1), scan, oneClip)).toEqual([{ code: "clip0TooShort", minFrames: 39 }]);
  });

  it("fileTooLarge: scanned files over their kind's cap; Audio fields use the audio cap", () => {
    const scan = makeScan({
      source: [video("S", "big.mp4", { sizeBytes: 300 * MB })],
      frames: [
        [
          field("picture", 1, "P", [file("P", "big.png", { sizeBytes: 21 * MB })]),
          field("audio", 1, "A", [file("A", "track.mp4", { sizeBytes: 150 * MB })]),
        ],
      ],
    });
    const env = { ...ENV, maxBytes: { image: 20 * MB, video: 200 * MB, audio: 100 * MB } };
    expect(rowBlockReasons(row(0), scan, env)).toEqual([
      { code: "fileTooLarge", fileName: "big.mp4", filePath: "S\\big.mp4", limitMb: 200 },
      { code: "fileTooLarge", fileName: "big.png", filePath: "P\\big.png", limitMb: 20 },
      { code: "fileTooLarge", fileName: "track.mp4", filePath: "A\\track.mp4", limitMb: 100 },
    ]);
  });

  it("noMaterial: no opening video and no used reference in clips 1..N", () => {
    // the base folder is frame 3's, past a clip count of 2
    const scan = makeScan({
      frames: [[field("picture", 1, "P", [file("P", "1.png")])], [], [field("video", 1, "V", [file("V", "a"), file("V", "b")])]],
    });
    const env = { ...ENV, fillFollowing: false };
    expect(rowBlockReasons(row(1), scan, env)).toEqual([{ code: "noMaterial" }]);
    expect(rowBlockReasons(row(0), scan, env)).toEqual([]);
  });
});

describe("rowIgnoredClips (⚠)", () => {
  it("a clip whose videos go past the 15 s total", () => {
    const scan = makeScan({
      frames: [
        [
          field("video", 1, "V1", [file("V1", "long.mp4", { durationSec: 16 })]),
          field("video", 2, "V2", [file("V2", "more.mp4", { durationSec: 3 })]),
        ],
      ],
    });
    expect(rowIgnoredClips(row(0), scan, 2, true)).toEqual([0, 1]);
    expect(rowIgnoredClips(row(0), scan, 2, false)).toEqual([0]);
  });
});

describe("rowHasUsedReference / buildRowPlan", () => {
  it("buildRowPlan carries the source, the main prompt, N clips and the output name", () => {
    const scan = standardScan();
    const edit = { promptMode: "replace" as const, prompt: "p", refs: createInitialState(RULES) };
    const plan = buildRowPlan(row(1, { mainPrompt: "m", clipEdits: { 0: edit } }), scan, 3, true);
    expect(plan.index).toBe(1);
    expect(plan.source).toEqual({ path: "S\\b.mp4", kind: "video" });
    expect(plan.mainPrompt).toBe("m");
    expect(plan.clips).toHaveLength(3);
    expect(plan.clips[0]).toEqual({ promptMode: "replace", prompt: "p", refs: edit.refs });
    expect(plan.clips[2]?.refs.slots.picture[0]?.fileName).toBe("q2.png");
    expect(plan.outFileName).toBe("b.mp4");
  });
});
