import { describe, expect, it } from "vitest";
import type { ReferenceRules } from "../single/referenceRules";
import { fieldSlot, isDefaultField } from "./folderRules";
import {
  __resetV2vRefLongStoreForTests,
  createInitialV2vRefLongState,
  reduceV2vRefLong,
} from "./store";
import type { V2vRefLongAction } from "./store";
import type { ScanResult, ScannedFile, V2vRefLongState } from "./types";

const RULES: ReferenceRules = {
  maxImages: 9,
  maxVideos: 3,
  maxAudios: 3,
  maxTotal: 12,
  videoTotalSec: 15,
  audioTotalSec: 15,
  clipMinSec: 1,
};

function f(dir: string, name: string): ScannedFile {
  return { name, path: `${dir}\\${name}`, sizeBytes: 1, durationSec: null };
}

function reduce(state: V2vRefLongState, ...actions: V2vRefLongAction[]): V2vRefLongState {
  return actions.reduce(reduceV2vRefLong, state);
}

/** Picture 1 of clip 1 from D:\work\pics (2 files). */
function scanResult(state: V2vRefLongState): ScanResult {
  return {
    inputs: { videoDir: state.inputs.videoDir, frames: state.inputs.frames },
    source: [],
    frames: [[{ kind: "picture", slot: 1, path: "D:\\work\\pics", files: [f("D:\\work\\pics", "1.png"), f("D:\\work\\pics", "2.png")] }]],
    rules: RULES,
  };
}

function scanned(): V2vRefLongState {
  const s = reduce(createInitialV2vRefLongState(), { type: "setFieldPath", frame: 0, fieldId: 1, path: "D:\\work\\pics" });
  return reduce(s, { type: "scanStarted" }, { type: "scanSucceeded", result: scanResult(s) });
}

describe("reduceV2vRefLong: inputs", () => {
  it("removeField on an added field removes it; the later ones move up and the kind can be added again", () => {
    let s = reduce(
      createInitialV2vRefLongState(),
      { type: "addField", frame: 0, kind: "picture", rules: RULES },
      { type: "addField", frame: 0, kind: "picture", rules: RULES },
      { type: "setFieldPath", frame: 0, fieldId: 5, path: "D:\\p3" },
      { type: "setFieldPath", frame: 0, fieldId: 6, path: "D:\\p4" },
    );
    s = reduce(s, { type: "removeField", frame: 0, fieldId: 5 });
    const frame = s.inputs.frames[0];
    if (!frame) throw new Error("no frame");
    expect(frame.fields.map((x) => x.id)).toEqual([1, 2, 6, 3, 4]);
    // Picture 4 is Picture 3 now, and is an added field still.
    expect(fieldSlot(frame, 6)).toBe(3);
    expect(isDefaultField(frame, 6)).toBe(false);
    expect(frame.fields.find((x) => x.id === 6)?.path).toBe("D:\\p4");

    s = reduce(s, { type: "addField", frame: 0, kind: "picture", rules: RULES });
    expect(s.inputs.frames[0]?.fields.filter((x) => x.kind === "picture")).toHaveLength(4);

    // Video 2 / Audio 2 are added fields too.
    const v = reduce(createInitialV2vRefLongState(), { type: "addField", frame: 0, kind: "video", rules: RULES });
    const removed = reduce(v, { type: "removeField", frame: 0, fieldId: 5 });
    expect(removed.inputs.frames[0]?.fields.map((x) => x.kind)).toEqual(["picture", "picture", "video", "audio"]);
  });
});

describe("reduceV2vRefLong: scan", () => {
  it("a hand-set output folder is kept by a scan", () => {
    const s = reduce(createInitialV2vRefLongState(), { type: "setOutDir", path: "D:\\mine" });
    const after = reduce(s, { type: "scanSucceeded", result: scanResult(s) });
    expect(after.inputs.outDir).toBe("D:\\mine");
    expect(after.inputs.outDirIsAuto).toBe(false);
  });
});

describe("reduceV2vRefLong: row edits", () => {
  it("a prompt edit keeps refs null (the folder assignment stays live)", () => {
    const s = reduce(scanned(), { type: "setClipPrompt", row: 1, clip: 1, prompt: "p" });
    const edit = s.rows[1]?.clipEdits[1];
    expect(edit).toEqual({ promptMode: "add", prompt: "p", refs: null });

    const mode = reduce(s, { type: "setClipPromptMode", row: 1, clip: 1, mode: "replace" });
    expect(mode.rows[1]?.clipEdits[1]).toEqual({ promptMode: "replace", prompt: "p", refs: null });
  });

  it("the first card touch copies the folder assignment in, and later prompt edits keep it", () => {
    const file = { fileName: "v.mp4", filePath: "D:\\v.mp4", durationSec: 4 };
    let s = reduce(scanned(), { type: "setClipPrompt", row: 1, clip: 0, prompt: "p" });
    s = reduce(s, { type: "setClipSlot", row: 1, clip: 0, kind: "video", slot: 1, file });
    const refs = s.rows[1]?.clipEdits[0]?.refs;
    expect(refs?.slots.picture[0]?.fileName).toBe("2.png");
    expect(refs?.slots.video[0]?.fileName).toBe("v.mp4");
    expect(refs?.enabled).toBe(true);
    s = reduce(s, { type: "setClipPrompt", row: 1, clip: 0, prompt: "q" });
    expect(s.rows[1]?.clipEdits[0]).toMatchObject({ prompt: "q", refs });
  });

  it("resetRow puts only Done/Failed back to Waiting", () => {
    let s = reduce(scanned(), { type: "rowPatched", row: 0, patch: { stat: "Done", output: "1.mp4" } });
    s = reduce(s, { type: "resetRow", row: 0 });
    expect(s.rows[0]).toMatchObject({ stat: "Waiting", output: "", error: "" });
    const generating = reduce(s, { type: "rowPatched", row: 0, patch: { stat: "Generating" } });
    expect(reduce(generating, { type: "resetRow", row: 0 })).toBe(generating);
  });
});

describe("reduceV2vRefLong: run", () => {
  it("rowPatched writes stat/output/error and leaves the edits alone", () => {
    const s = reduce(
      scanned(),
      { type: "setRowMainPrompt", row: 0, prompt: "keep" },
      { type: "setClipPrompt", row: 0, clip: 1, prompt: "clip" },
    );
    const patched = reduce(s, { type: "rowPatched", row: 0, patch: { stat: "Failed", error: "e" } });
    expect(patched.rows[0]).toMatchObject({ mainPrompt: "keep", stat: "Failed", error: "e", output: "" });
    expect(patched.rows[0]?.clipEdits).toBe(s.rows[0]?.clipEdits);
    expect(patched.rows[1]).toBe(s.rows[1]);
  });
});
