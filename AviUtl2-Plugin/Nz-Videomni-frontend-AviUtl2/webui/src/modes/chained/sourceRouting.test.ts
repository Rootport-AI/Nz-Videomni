import { describe, expect, it } from "vitest";
import { routeSourceByExtension } from "./sourceRouting";

describe("routeSourceByExtension", () => {
  it("is case-insensitive", () => {
    expect(routeSourceByExtension("PHOTO.PNG")).toBe("image");
    expect(routeSourceByExtension("Clip.MP4")).toBe("video");
    expect(routeSourceByExtension("Mixed.WebP")).toBe("image");
    expect(routeSourceByExtension("Mixed.MKV")).toBe("video");
  });
});
