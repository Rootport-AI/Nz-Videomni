import { describe, expect, it } from "vitest";
import type { KeyframeItem } from "./keyframeUtils";
import {
  findOverflowFrameIdxs,
  nearestGridPosition,
  nextAddPosition,
  placeableSlotCount,
  resolveLanding,
  validPositions,
} from "./keyframeGrid";

// The LTX keyframe grid (`constraints.keyframes`, Docs/API_REFERENCE.md §5.1).
const MULTIPLE = 8;
const OFFSET = 1;

function makeItem(overrides: Partial<KeyframeItem> = {}): KeyframeItem {
  return {
    id: "kf-1",
    filePath: "C:\\Users\\mock\\frame_1.png",
    fileName: "frame_1.png",
    imageId: "img-1",
    thumbnailDataUrl: null,
    frameIdx: 0,
    strength: 0.8,
    status: "ready",
    errorCode: null,
    ...overrides,
  };
}

describe("validPositions", () => {
  it("returns the full grid for a canonical 8n+1 numFrames", () => {
    const positions = validPositions(257, MULTIPLE, OFFSET);
    expect(positions.length).toBe(33);
    expect(positions[0]).toBe(0);
    expect(positions[1]).toBe(1);
    expect(positions[positions.length - 1]).toBe(249);
  });
});

describe("with a lower bound (a Chained clip after the first one)", () => {
  const MIN = 17;

  it("offers, counts and lands on nothing below it — position 0 included", () => {
    expect(validPositions(41, MULTIPLE, OFFSET, MIN)).toEqual([17, 25, 33]);
    expect(placeableSlotCount(41, MULTIPLE, OFFSET, MIN)).toBe(3);
    expect(nearestGridPosition(0, 41, MULTIPLE, OFFSET, MIN)).toBe(17);
    // Backward from the taken end: 25 and 17 are taken too, and 9 is not a way out.
    expect(
      resolveLanding({
        desired: 33,
        occupied: new Set([17, 25, 33]),
        numFrames: 41,
        multiple: MULTIPLE,
        offset: OFFSET,
        min: MIN,
        origin: 25,
      }),
    ).toBe(25);
  });

  it("puts the first image on it, and the next one halfway to the end", () => {
    expect(nextAddPosition(new Set(), 257, MULTIPLE, OFFSET, MIN)).toBe(17);
    expect(nextAddPosition(new Set([17]), 257, MULTIPLE, OFFSET, MIN)).toBe(137);
    // MiniMax H3: every frame up to the last one.
    expect(nextAddPosition(new Set(), 124, 1, 0, 22)).toBe(22);
    expect(validPositions(124, 1, 0, 22).at(-1)).toBe(123);
  });
});

describe("resolveLanding", () => {
  const base = { numFrames: 257, multiple: MULTIPLE, offset: OFFSET };

  it("jumps over a two-position occupied run forward", () => {
    expect(resolveLanding({ ...base, desired: 9, occupied: new Set([9, 17]), origin: 1 })).toBe(25);
  });

  it("falls back to scanning backward when nothing is free forward", () => {
    // 241 and 249 (the last grid position) are both taken, so the forward
    // scan from 241 has nowhere to go; it should walk back to 233 instead.
    expect(resolveLanding({ ...base, desired: 241, occupied: new Set([241, 249]), origin: 1 })).toBe(233);
  });
});

describe("nextAddPosition", () => {
  it("places the new pin at the rounded midpoint to the end", () => {
    expect(nextAddPosition(new Set([0]), 257, MULTIPLE, OFFSET)).toBe(129);
  });

  it("returns null when there's no free slot after the last pin", () => {
    expect(nextAddPosition(new Set([0, 249]), 257, MULTIPLE, OFFSET)).toBeNull();
  });
});

describe("findOverflowFrameIdxs", () => {
  it("uses maxPlaceablePosition, not numFrames-1, as the cutoff", () => {
    // For numFrames=257, numFrames-1 is 256 but maxPlaceable is 249: a pin
    // at 250-256 is within [0, numFrames-1] yet off the placeable grid.
    const items = [makeItem({ id: "a", frameIdx: 249 }), makeItem({ id: "b", frameIdx: 250 }), makeItem({ id: "c", frameIdx: 256 })];
    expect(findOverflowFrameIdxs(items, 257, MULTIPLE, OFFSET).map((i) => i.id)).toEqual(["b", "c"]);
  });
});

// 台帳 §1-97: MiniMax H3's keyframe grid is step 1 / offset 0 — any frame in
// [0, F-1]. The 8/1 expectations above are unchanged.
describe("MiniMax H3's 1/0 keyframe grid (any frame)", () => {
  const STEP = 1;
  const ORIGIN = 0;
  const F = 22; // H3's shortest length (17n+5)

  it("lists every frame 0..F-1 once (0 is not doubled)", () => {
    const positions = validPositions(F, STEP, ORIGIN);
    expect(positions).toEqual(Array.from({ length: F }, (_, i) => i));
    expect(new Set(positions).size).toBe(positions.length);
    expect(placeableSlotCount(F, STEP, ORIGIN)).toBe(F);
    expect(validPositions(1, STEP, ORIGIN)).toEqual([0]);
  });

  it("findOverflowFrameIdxs flags only frames past F-1", () => {
    const items = [
      makeItem({ id: "a", frameIdx: 0 }),
      makeItem({ id: "b", frameIdx: F - 1 }),
      makeItem({ id: "c", frameIdx: F }),
    ];
    expect(findOverflowFrameIdxs(items, F, STEP, ORIGIN).map((i) => i.id)).toEqual(["c"]);
    expect(findOverflowFrameIdxs(items, F - 1, STEP, ORIGIN).map((i) => i.id)).toEqual(["b", "c"]);
  });
});
