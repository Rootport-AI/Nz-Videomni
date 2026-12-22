import { describe, expect, it } from "vitest";
import { singleAudioPrecheck, suggestFramesForSingleAudio } from "./audioFit";

// MiniMax H3's grid (17n+5, 22..481).
const H3_GRID = { step: 17, offset: 5, min: 22, max: 481 };

describe("suggestFramesForSingleAudio", () => {
  it("picks the largest grid count the audio covers (3.886 s at 24 fps = 93 frames -> 90)", () => {
    expect(suggestFramesForSingleAudio(3.886, 24, H3_GRID)).toBe(90);
  });
});

describe("singleAudioPrecheck", () => {
  it("passes when the audio is exactly as long as the clip, fails a hair short", () => {
    expect(singleAudioPrecheck(3.75, 90, 24)).toBe(true);
    expect(singleAudioPrecheck(3.74, 90, 24)).toBe(false);
    expect(singleAudioPrecheck(4, 90, 24)).toBe(true);
  });
});
