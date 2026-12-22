import { describe, expect, it } from "vitest";
import type { AppLimits } from "../api/types";
import { FALLBACK_APP_CONFIG } from "../modes/single/defaultConfig";
import type { ComfortDisplayColumn } from "./comfortDisplayTable";
import { comfortDisplayTableFor, resolveComfortCell } from "./comfortDisplayTable";

/** The served limits, overridable per test. The base is
 * `FALLBACK_APP_CONFIG.limits`, which mirrors the backend's own defaults —
 * `spill_free_frames` for the legacy column and `comfort_budgets` (one row per
 * base model × weight class since §1-31, factors 32/8) for the derived ones.
 * Same helper shape as `comfortTable.test.ts` and `outpaintBudget.test.ts`. */
function limitsWith(overrides: Partial<AppLimits> = {}): AppLimits {
  return { ...FALLBACK_APP_CONFIG.limits, ...overrides };
}

/** The shipped column with this id (the test fails loudly when it is gone). */
function shippedColumn(id: string): ComfortDisplayColumn {
  const column = comfortDisplayTableFor("ltx")?.columns.find((c) => c.id === id);
  if (!column) throw new Error(`no shipped column ${id}`);
  return column;
}

describe("the LTX table as it ships", () => {
  it("converts each served line at 1280x768 (the owner's visual-check table)", () => {
    const limits = limitsWith();
    expect(resolveComfortCell(limits, "1280x768", shippedColumn("ltx-8bit"))).toBe(265);
    expect(resolveComfortCell(limits, "1280x768", shippedColumn("ltx-4bit"))).toBe(345);
    expect(resolveComfortCell(limits, "1280x768", shippedColumn("ltx-q6k"))).toBe(353);
    expect(resolveComfortCell(limits, "1280x768", shippedColumn("ltx25-8bit"))).toBe(313);
    expect(resolveComfortCell(limits, "1280x768", shippedColumn("ltx25-4bit"))).toBe(377);
    expect(resolveComfortCell(limits, "1280x768", shippedColumn("ltx25-q6k"))).toBe(353);
    // The 2.3 default column is the measured table, not a line.
    expect(resolveComfortCell(limits, "1280x768", shippedColumn("ltx-default"))).toBe(273);
  });
});
