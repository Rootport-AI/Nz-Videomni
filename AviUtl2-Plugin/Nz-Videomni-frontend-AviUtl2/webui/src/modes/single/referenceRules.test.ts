import { describe, expect, it } from "vitest";
import {
  appendReferenceTag,
  buildReferenceBody,
  createInitialState,
  declaredA2vSlot,
  effectiveA2vSlot,
  referenceNotices,
  referenceReducer,
  referenceSendUploading,
  sequenceReferences,
  summarizeReference,
} from "./referenceRules";
import type { ReferenceAction, ReferenceKind, ReferenceRules, ReferenceState } from "./referenceRules";

// §1-107: the Reference accordion's reducer and rules.

const RULES: ReferenceRules = {
  maxImages: 9,
  maxVideos: 3,
  maxAudios: 3,
  maxTotal: 12,
  videoTotalSec: 15,
  audioTotalSec: 15,
  clipMinSec: 2,
};

function run(state: ReferenceState, ...actions: ReferenceAction[]): ReferenceState {
  return actions.reduce(referenceReducer, state);
}

/** attachStart + attachDone: a ready slot. */
function put(
  state: ReferenceState,
  kind: ReferenceKind,
  slot: number,
  durationSec: number | null = kind === "picture" ? null : 5,
): ReferenceState {
  return run(
    state,
    { type: "attachStart", kind, slot, filePath: `C:\\m\\${kind}${slot}`, fileName: `${kind}${slot}` },
    { type: "attachDone", kind, slot, id: `${kind}-${slot}`, durationSec, thumbnailDataUrl: null, trimFailed: false },
  );
}

function enabled(rules: ReferenceRules = RULES): ReferenceState {
  return referenceReducer(createInitialState(rules), { type: "setEnabled", enabled: true });
}

describe("referenceRules — state", () => {
  it("clearing the checked audio slot keeps the tick (§1-117)", () => {
    let s = run(put(enabled(), "audio", 2), { type: "setA2vSlot", slot: 2 });
    expect(s.a2vSlot).toBe(2);
    s = run(s, { type: "clear", kind: "audio", slot: 2 });
    expect(s.a2vSlot).toBe(2);
    expect(s.slots.audio[1]?.status).toBe("empty");
  });

  it("declaredA2vSlot: the checked slot while Enable is on, filled or not; effectiveA2vSlot: once ready", () => {
    const empty = run(enabled(), { type: "setA2vSlot", slot: 2 });
    expect(declaredA2vSlot(empty)).toBe(2);
    expect(effectiveA2vSlot(empty)).toBeNull();
    const ready = put(empty, "audio", 2);
    expect(declaredA2vSlot(ready)).toBe(2);
    expect(effectiveA2vSlot(ready)).toBe(2);
    const off = run(ready, { type: "setEnabled", enabled: false });
    expect(off.a2vSlot).toBe(2);
    expect(declaredA2vSlot(off)).toBeNull();
    expect(effectiveA2vSlot(off)).toBeNull();
    expect(declaredA2vSlot(enabled())).toBeNull();
  });
});

describe("referenceRules — summarizeReference", () => {
  it("10s / 6s / 5s videos: full length, the head 5s (truncated), left out — the raw total is over", () => {
    const s = put(put(put(enabled(), "video", 1, 10), "video", 2, 6), "video", 3, 5);
    const sum = summarizeReference(s, RULES);
    const [v1, v2, v3] = sum.slotUse.video;
    expect(v1).toMatchObject({ used: true, ignored: null, usedSec: 10, truncated: false });
    expect(v2).toMatchObject({ used: true, ignored: null, usedSec: 5, truncated: true, tooShort: false });
    expect(v3).toMatchObject({ used: false, ignored: "overDuration", usedSec: null });
    expect(sum.seconds.video).toBe(21);
    expect(sum.over.videoSec).toBe(true);
    expect(sum.filled).toEqual({ total: 3, picture: 0, video: 3, audio: 0 });
  });

  it("cuts by slot NUMBER, not by input order", () => {
    // Slot 3 entered first, slot 1 last: slot 1 still comes first in seconds.
    const s = put(put(put(enabled(), "audio", 3, 10), "audio", 2, 6), "audio", 1, 10);
    const [a1, a2, a3] = summarizeReference(s, RULES).slotUse.audio;
    expect(a1).toMatchObject({ used: true, usedSec: 10 });
    expect(a2).toMatchObject({ used: true, usedSec: 5, truncated: true });
    expect(a3).toMatchObject({ ignored: "overDuration" });
  });

  it("13 filled: the latest input is left out; re-attaching an older one swaps them", () => {
    let s = enabled();
    for (let i = 1; i <= 9; i += 1) s = put(s, "picture", i);
    for (let i = 1; i <= 3; i += 1) s = put(s, "video", i, 3);
    s = put(s, "audio", 1, 3);
    let sum = summarizeReference(s, RULES);
    expect(sum.filled.total).toBe(13);
    expect(sum.over.total).toBe(true);
    expect(sum.slotUse.audio[0]?.ignored).toBe("overTotal");
    expect(sum.slotUse.picture.every((u) => u.used)).toBe(true);

    // 🔁 on Picture 1: it gets the newest input number, so it is the 13th now.
    s = put(s, "picture", 1);
    sum = summarizeReference(s, RULES);
    expect(sum.slotUse.picture[0]?.ignored).toBe("overTotal");
    expect(sum.slotUse.audio[0]).toMatchObject({ used: true, ignored: null });

    // Clearing any slot brings the total back to 12: nothing is left out.
    s = run(s, { type: "clear", kind: "video", slot: 2 });
    sum = summarizeReference(s, RULES);
    expect(sum.filled.total).toBe(12);
    expect(sum.over.total).toBe(false);
    expect(sum.slotUse.picture[0]).toMatchObject({ used: true, ignored: null });
  });

  it("A2V on a slot still uploading is not in effect yet, but leaves out every other card and blocks Generate", () => {
    let s = run(put(enabled(), "picture", 1), {
      type: "attachStart",
      kind: "audio",
      slot: 1,
      filePath: "C:\\a.wav",
      fileName: "a.wav",
    });
    s = run(s, { type: "setA2vSlot", slot: 1 });
    expect(effectiveA2vSlot(s)).toBeNull();
    const sum = summarizeReference(s, RULES);
    expect(sum.slotUse.audio[0]).toMatchObject({ used: false, isA2v: true });
    expect(sum.slotUse.picture[0]?.ignored).toBe("a2vExclusive");
    expect(sum.filled.audio).toBe(0);
    // The audio rides `form.sourceAudio`, on FL2VA too; never off H3.
    expect(referenceSendUploading(sum, s.slots, "ref2va", true)).toBe(true);
    expect(referenceSendUploading(sum, s.slots, "fl2va", true)).toBe(true);
    expect(referenceSendUploading(sum, s.slots, "ref2va", false)).toBe(false);
    // Enable off overrides the check: nothing waits.
    const off = run(s, { type: "setEnabled", enabled: false });
    expect(referenceSendUploading(summarizeReference(off, RULES), off.slots, "ref2va", true)).toBe(false);
  });

  it("fills 15s exactly despite float sums (10.2 + 4.8)", () => {
    const s = put(put(put(enabled(), "video", 1, 10.2), "video", 2, 4.8), "video", 3, 3);
    const [v1, v2, v3] = summarizeReference(s, RULES).slotUse.video;
    expect(v1?.truncated).toBe(false);
    expect(v2).toMatchObject({ used: true, truncated: false });
    expect(v3?.ignored).toBe("overDuration");
  });

  it("an unknown length: warned, not greyed, not in the seconds", () => {
    const s = put(put(enabled(), "video", 1, null), "video", 2, 15);
    const sum = summarizeReference(s, RULES);
    expect(sum.slotUse.video[0]).toMatchObject({ used: true, ignored: null, durationUnknown: true, usedSec: null });
    expect(sum.slotUse.video[1]).toMatchObject({ used: true, usedSec: 15, truncated: false });
    expect(sum.seconds.video).toBe(15);
    // Still uploading: no warning yet.
    const uploading = run(enabled(), {
      type: "attachStart",
      kind: "audio",
      slot: 1,
      filePath: "C:\\a.mp3",
      fileName: "a.mp3",
    });
    expect(summarizeReference(uploading, RULES).slotUse.audio[0]).toMatchObject({
      used: true,
      durationUnknown: false,
    });
  });
});

describe("referenceRules — helpers", () => {
  it("appendReferenceTag: empty, trailing whitespace, ordinary, duplicate", () => {
    expect(appendReferenceTag("", "<Picture 1>")).toBe("<Picture 1>");
    expect(appendReferenceTag("   \n", "<Picture 1>")).toBe("<Picture 1>");
    expect(appendReferenceTag("a cat  \n", "<Video 1>")).toBe("a cat <Video 1>");
    expect(appendReferenceTag("a cat", "<Audio 2>")).toBe("a cat <Audio 2>");
    expect(appendReferenceTag("a <Audio 2>", "<Audio 2>")).toBe("a <Audio 2> <Audio 2>");
  });
});

describe("referenceRules — the /generate body (§1-107)", () => {
  const body = (s: ReferenceState, role: "fl2va" | "ref2va" | null = null, isH3 = true) =>
    buildReferenceBody(summarizeReference(s, RULES), s.slots, role, isH3);

  it("pictures, then videos, then audios, each by card number; max_sec only on a truncated card", () => {
    const s = put(put(put(put(put(enabled(), "audio", 2, 3), "video", 2, 10), "picture", 4), "video", 1, 8), "picture", 1);
    expect(body(s)).toEqual([
      { kind: "picture", id: "picture-1", slot: 1 },
      { kind: "picture", id: "picture-4", slot: 4 },
      { kind: "video", id: "video-1", slot: 1 },
      { kind: "video", id: "video-2", slot: 2, max_sec: 7 },
      { kind: "audio", id: "audio-2", slot: 2 },
    ]);
  });

  it("empty off H3, with FL2VA loaded, and with Enable off; a Hybrid / unknown file (null) and Ref2VA send", () => {
    const on = put(enabled(), "picture", 1);
    expect(body(on, null, false)).toEqual([]);
    expect(body(on, "fl2va")).toEqual([]);
    expect(body(on, "ref2va")).toHaveLength(1);
    expect(body(on, null)).toHaveLength(1);
    expect(body(put(createInitialState(RULES), "picture", 1), "ref2va")).toEqual([]);
  });

  it("left out by a rule, the effective A2V slot, an uploading card and an error card are not in the body", () => {
    let s = put(put(put(enabled(), "video", 1, 15), "video", 2, 4), "picture", 2);
    s = run(
      s,
      { type: "attachStart", kind: "picture", slot: 3, filePath: "C:\\p3", fileName: "p3" },
      { type: "attachStart", kind: "picture", slot: 5, filePath: "C:\\p5", fileName: "p5" },
      { type: "attachFail", kind: "picture", slot: 5, errorCode: "UPLOAD_FAILED" },
    );
    // video 2 is overDuration; picture 3 is still uploading; picture 5 failed.
    expect(body(s)).toEqual([
      { kind: "picture", id: "picture-2", slot: 2 },
      { kind: "video", id: "video-1", slot: 1 },
    ]);
    const a2v = run(put(s, "audio", 1, 5), { type: "setA2vSlot", slot: 1 });
    expect(body(a2v)).toEqual([]);
  });

  it("referenceSendUploading: only a card that would be sent blocks", () => {
    const uploading = run(enabled(), {
      type: "attachStart",
      kind: "picture",
      slot: 1,
      filePath: "C:\\p",
      fileName: "p",
    });
    const check = (s: ReferenceState, role: "fl2va" | "ref2va" | null, isH3: boolean) =>
      referenceSendUploading(summarizeReference(s, RULES), s.slots, role, isH3);
    expect(check(uploading, "ref2va", true)).toBe(true);
    expect(check(uploading, null, true)).toBe(true);
    expect(check(uploading, "fl2va", true)).toBe(false);
    expect(check(uploading, "ref2va", false)).toBe(false);
    expect(check(run(uploading, { type: "setEnabled", enabled: false }), "ref2va", true)).toBe(false);
    expect(check(put(enabled(), "picture", 1), "ref2va", true)).toBe(false);
  });
});

describe("referenceRules — sequenceReferences (§1-119)", () => {
  const refs = (s: ReferenceState, role: "fl2va" | "ref2va" | null = null, isH3 = true) =>
    sequenceReferences(summarizeReference(s, RULES), s.slots, role, isH3);

  it("empty off H3, with FL2VA loaded, with Enable off and while an A2V slot is declared", () => {
    const on = put(enabled(), "picture", 1);
    expect(refs(on, null, false)).toEqual([]);
    expect(refs(on, "fl2va")).toEqual([]);
    expect(refs(run(on, { type: "setEnabled", enabled: false }))).toEqual([]);
    expect(refs(run(on, { type: "setA2vSlot", slot: 1 }))).toEqual([]);
    expect(refs(run(put(on, "audio", 1, 5), { type: "setA2vSlot", slot: 1 }))).toEqual([]);
  });

  it("a truncated card carries its used seconds, an unknown length null, and an uploading card is included", () => {
    let s = put(put(put(enabled(), "video", 1, 10), "video", 2, 8), "audio", 1, null);
    s = run(s, { type: "attachStart", kind: "video", slot: 3, filePath: "C:\v3", fileName: "v3" });
    expect(refs(s)).toEqual([
      { kind: "video", seconds: 10 },
      { kind: "video", seconds: 5 },
      { kind: "video", seconds: null },
      { kind: "audio", seconds: null },
    ]);
  });
});

describe("referenceRules — referenceNotices (§1-107)", () => {
  const n = (role: "fl2va" | "ref2va" | null, enabled: boolean, a2vActive: boolean, usedCount: number) =>
    referenceNotices({ role, enabled, a2vActive, usedCount });

  it("① FL2VA + Enable on, ③ with no card — both at once", () => {
    expect(n("fl2va", true, false, 2)).toEqual(["fl2vaLoaded"]);
    expect(n("fl2va", true, false, 0)).toEqual(["fl2vaLoaded", "noReferences"]);
    expect(n("fl2va", false, false, 0)).toEqual([]);
  });

  it("② Ref2VA + Enable off only", () => {
    expect(n("ref2va", false, false, 0)).toEqual(["ref2vaLoaded"]);
    expect(n("ref2va", true, false, 1)).toEqual([]);
    expect(n("ref2va", true, false, 0)).toEqual(["noReferences"]);
  });

  it("A2V declared: neither ① nor ③", () => {
    expect(n("fl2va", true, true, 0)).toEqual([]);
    expect(n(null, true, true, 0)).toEqual([]);
  });
});
