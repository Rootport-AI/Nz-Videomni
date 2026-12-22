import { describe, expect, it } from "vitest";
import {
  buildConditioningImages,
  omitStrength,
  snapFrameIdx,
  type KeyframeItem,
} from "./keyframeUtils";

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

describe("snapFrameIdx", () => {
  it("floors values between grid points down to the previous grid point", () => {
    expect(snapFrameIdx(5, 8, 1)).toBe(1);
    expect(snapFrameIdx(8, 8, 1)).toBe(1);
    expect(snapFrameIdx(16, 8, 1)).toBe(9);
    expect(snapFrameIdx(24, 8, 1)).toBe(17);
  });

  it("is the identity on MiniMax H3's 1/0 grid (any frame)", () => {
    for (const f of [0, 1, 2, 7, 8, 9, 61, 122, 123, 480]) expect(snapFrameIdx(f, 1, 0)).toBe(f);
  });
});

describe("buildConditioningImages", () => {
  it("includes only ready items with a resolved imageId", () => {
    const items = [
      makeItem({ id: "ready-1", imageId: "img-1", frameIdx: 0, strength: 0.8, status: "ready" }),
      makeItem({ id: "uploading-1", imageId: null, status: "uploading" }),
      makeItem({ id: "error-1", imageId: null, status: "error", errorCode: "FILE_NOT_FOUND" }),
      makeItem({ id: "ready-2", imageId: "img-2", frameIdx: 17, strength: 0.5, status: "ready" }),
    ];

    expect(buildConditioningImages(items)).toEqual([
      { image_id: "img-1", frame_idx: 0, strength: 0.8 },
      { image_id: "img-2", frame_idx: 17, strength: 0.5 },
    ]);
  });
});

describe("omitStrength", () => {
  it("removes the strength key itself (not set to undefined) and keeps the rest", () => {
    const images = buildConditioningImages([
      makeItem({ id: "a", imageId: "img-1", frameIdx: 0 }),
      makeItem({ id: "b", imageId: "img-2", frameIdx: 61, strength: 0.5 }),
    ]);
    const omitted = omitStrength(images);
    expect(omitted).toEqual([
      { image_id: "img-1", frame_idx: 0 },
      { image_id: "img-2", frame_idx: 61 },
    ]);
    for (const image of omitted) expect(Object.keys(image).sort()).toEqual(["frame_idx", "image_id"]);
    // The input is left untouched.
    expect(images[1]?.strength).toBe(0.5);
  });
});
