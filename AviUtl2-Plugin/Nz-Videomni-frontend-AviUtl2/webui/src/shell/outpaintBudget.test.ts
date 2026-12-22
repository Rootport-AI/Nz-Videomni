import { describe, expect, it } from "vitest";
import type { AppLimits } from "../api/types";
import { FALLBACK_APP_CONFIG } from "../modes/single/defaultConfig";
import { resolveOutpaintComfortBudget } from "./outpaintBudget";

/** The served limits, with `comfort_budgets` overridable per test. The base is
 * `FALLBACK_APP_CONFIG.limits`, which mirrors the backend's own default table
 * (the `comfort` block of `scripts/manifests/*.json`, §1-31). Same helper shape as
 * `comfortTable.test.ts`. */
function limitsWith(overrides: Partial<AppLimits> = {}): AppLimits {
  return { ...FALLBACK_APP_CONFIG.limits, ...overrides };
}

describe("resolveOutpaintComfortBudget", () => {
  it("reads the served line for each calibrated engine family", () => {
    // 数値の正本はバックエンドの Docs/COMFORT_LIMIT_TABLE.md §9（2026-09-05
    // 全on再較正）。BE の tests/test_comfort_budgets.py が持つ**別々のリテラル**
    // と対になっており、片方だけ動かしても自動では突き合わされない。
    expect(resolveOutpaintComfortBudget(limitsWith(), "ltx")).toBe(42_240);
    expect(resolveOutpaintComfortBudget(limitsWith(), "ltx25")).toBe(46_080);
  });
});
