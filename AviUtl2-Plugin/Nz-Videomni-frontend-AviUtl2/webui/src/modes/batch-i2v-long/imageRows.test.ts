import { describe, expect, it } from "vitest";
import {
  DEFAULT_IMAGE_EXTENSIONS,
  deriveI2vLongOutDir,
  normalizeImageExtensions,
  scanImagesToRows,
  type ScannedImageFile,
} from "./imageRows";

/** Minimal `fs.listFiles` entry factory — only `name`/`sizeBytes` ever matter
 * to `scanImagesToRows`; `path`/`mtimeMs`/`durationSec` are carried along
 * because the real bridge response has them. */
function file(name: string, overrides: Partial<ScannedImageFile> = {}): ScannedImageFile {
  return {
    name,
    path: `C:\\imgs\\${name}`,
    sizeBytes: 1024,
    mtimeMs: 0,
    durationSec: 0,
    ...overrides,
  };
}

const PNG_ONLY = [".png"];

describe("normalizeImageExtensions", () => {
  it("空リスト/未指定/nullは既定の拡張子リストにフォールバックする", () => {
    expect(normalizeImageExtensions([])).toEqual([...DEFAULT_IMAGE_EXTENSIONS]);
    expect(normalizeImageExtensions(undefined)).toEqual([...DEFAULT_IMAGE_EXTENSIONS]);
    expect(normalizeImageExtensions(null)).toEqual([...DEFAULT_IMAGE_EXTENSIONS]);
    // 全要素が捨てられた場合も同じ（"実質空"の扱い）
    expect(normalizeImageExtensions(["", "  ", "."])).toEqual([...DEFAULT_IMAGE_EXTENSIONS]);
  });
});

describe("scanImagesToRows: 拡張子フィルタ", () => {
  it("拡張子は大文字小文字を区別せずに判定する", () => {
    const rows = scanImagesToRows([file("a.PNG"), file("b.png"), file("c.PnG")], PNG_ONLY);
    expect(rows.map((row) => row.image)).toEqual(["a.PNG", "b.png", "c.PnG"]);
  });
});

describe("deriveI2vLongOutDir", () => {
  it("末尾の区切り文字は無視する", () => {
    expect(deriveI2vLongOutDir("C:\\work\\images\\")).toBe("C:\\work\\images_i2vlong_out");
    expect(deriveI2vLongOutDir("C:\\work\\images\\\\")).toBe("C:\\work\\images_i2vlong_out");
  });
});
