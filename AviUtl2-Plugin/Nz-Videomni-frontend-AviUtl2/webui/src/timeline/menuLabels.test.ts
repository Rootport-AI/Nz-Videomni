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

describe.each(["English", "Japanese"])("%s menu labels", (language) => {
  const labels = menuLabels(readProjectFile(`Language/${language}.NzVideomni.aul2`));

  it("has every menu name exactly once, and no other", () => {
    expect(labels.map(({ name }) => name).sort()).toEqual(ROWS.map(({ name }) => name).sort());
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
  expect(ROWS.map(({ action }) => action).sort()).toEqual(Object.keys(MENU_ROUTING_TABLE).sort());
});
