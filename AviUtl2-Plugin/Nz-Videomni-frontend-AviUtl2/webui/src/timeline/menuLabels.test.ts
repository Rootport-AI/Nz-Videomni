/**
 * Keeps the right-click menu's three sources in step: the item tables in
 * `plugin.cpp`, the two `Language/*.aul2` files, and `MENU_ROUTING_TABLE`.
 *
 * AviUtl2 builds the submenus from the `\` in each displayed name, so a parent
 * that differs by one character in one row shows up as a second parent.
 */
/// <reference types="node" />
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { MENU_ROUTING_TABLE } from "./menuRouting";

/** Reads a file of the plugin project, the folder above `webui`. */
function readProjectFile(path: string): string {
  return readFileSync(resolve(import.meta.dirname, "../../..", path), "utf8");
}

/** The rows of one `TimelineMenuItem` table, with the C++ escapes resolved. */
function menuRows(source: string, table: string): Array<{ name: string; action: string }> {
  const body = new RegExp(`${table}\\[\\] = \\{([\\s\\S]*?)\\n\\};`).exec(source)?.[1] ?? "";
  return [...body.matchAll(/^\s*\{ L"((?:[^"\\]|\\.)*)",\s*"(\w+)"/gm)].map(([, literal = "", action = ""]) => ({
    name: literal.replace(/\\U([0-9A-Fa-f]{8})|\\(.)/g, (_, code?: string, char?: string) =>
      code ? String.fromCodePoint(parseInt(code, 16)) : (char ?? ""),
    ),
    action,
  }));
}

/** The menu lines (`name=label`) of a language file. */
function menuLabels(file: string): Array<{ name: string; label: string }> {
  return file
    .split(/\r?\n/)
    .filter((line) => line.startsWith("Nz-Videomni\\"))
    .map((line) => {
      const at = line.indexOf("=");
      return { name: line.slice(0, at), label: line.slice(at + 1) };
    });
}

/** Every parent of a menu name, top first: `a\b\c` -> `a`, `a\b`. */
function parentsOf(name: string): string[] {
  const parts = name.split("\\");
  return parts.slice(1).map((_, i) => parts.slice(0, i + 1).join("\\"));
}

function repeated<T>(values: T[]): T[] {
  return values.filter((value, i) => values.indexOf(value) !== i);
}

const PLUGIN_SOURCE = readProjectFile("native/src/plugin.cpp");
const ROWS = [...menuRows(PLUGIN_SOURCE, "kObjectMenuItems"), ...menuRows(PLUGIN_SOURCE, "kLayerMenuItems")];

/** The rows that add to one clip: action prefix -> the parent they sit under. */
const CLIP_PARENTS = {
  videoRefToClip: { English: "🎬 Video\\🎬 Chained: add to references (H3)", Japanese: "🎬 動画\\🎬 Chained: 参照に追加 (H3)" },
  imageToClip: { English: "🖼 Image\\🖼 Chained: add as a keyframe", Japanese: "🖼 画像\\🖼 Chained: キーフレームに追加" },
  imageRefToClip: { English: "🖼 Image\\🖼 Chained: add to references (H3)", Japanese: "🖼 画像\\🖼 Chained: 参照に追加 (H3)" },
  audioRefToClip: {
    English: "🎵 Audio (or a video's sound)\\🎵 Chained: add to references (H3)",
    Japanese: "🎵 音声（動画の音声も可）\\🎵 Chained: 参照に追加 (H3)",
  },
  textToClip: {
    English: "📝 Text\\📝 Chained: append to the unique prompt",
    Japanese: "📝 テキスト\\📝 Chained: 個別プロンプトに追記",
  },
};
const CLIP_ENTRY = { English: (n: number) => `To Clip ${n}`, Japanese: (n: number) => `クリップ ${n}に` };

describe.each(["English", "Japanese"] as const)("%s menu labels", (language) => {
  const labels = menuLabels(readProjectFile(`Language/${language}.NzVideomni.aul2`));

  it("has every menu name exactly once, and no other", () => {
    expect(labels.map(({ name }) => name).sort()).toEqual(ROWS.map(({ name }) => name).sort());
  });

  it("puts each clip row under the parent and the clip number its action stands for", () => {
    const labelOf = new Map(labels.map(({ name, label }) => [name, label]));
    const rows = ROWS.filter(({ action }) => /ToClip\d$/.test(action));
    expect(rows.map(({ name, action }) => ({ action, name, label: labelOf.get(name) }))).toEqual(
      Object.entries(CLIP_PARENTS).flatMap(([prefix, parent]) =>
        [1, 2, 3, 4, 5, 6].map((n) => ({
          action: `${prefix}${n}`,
          name: `Nz-Videomni\\${parent.English}\\${CLIP_ENTRY.English(n)}`,
          label: `Nz-Videomni\\${parent[language]}\\${CLIP_ENTRY[language](n)}`,
        })),
      ),
    );
  });

  it("groups the items under the same parents as the menu names", () => {
    expect(labels.filter(({ name, label }) => parentsOf(name).length !== parentsOf(label).length)).toEqual([]);

    const pairs = new Set(
      labels.flatMap(({ name, label }) => {
        const labelParents = parentsOf(label);
        return parentsOf(name).map((parent, i) => `${parent}=${labelParents[i]}`);
      }),
    );
    const parents = [...pairs].map((pair) => pair.split("="));
    // One label per parent, and one parent per label.
    expect(repeated(parents.map(([parent]) => parent))).toEqual([]);
    expect(repeated(parents.map(([, labelParent]) => labelParent))).toEqual([]);
  });
});

it("routes exactly the actions the menu tables emit", () => {
  // `endWithThis` takes a video or an image and has a row under each.
  expect(ROWS.map(({ action }) => action).sort()).toEqual([...Object.keys(MENU_ROUTING_TABLE), "endWithThis"].sort());
});
