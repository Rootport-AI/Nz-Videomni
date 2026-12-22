import { describe, expect, it } from "vitest";
import type { AppLimits } from "../api/types";
import { FALLBACK_APP_CONFIG } from "../modes/single/defaultConfig";
import { isValidNumFrames } from "../modes/single/paramUtils";
import type { AccelerationSettings } from "./accelerationSettings";
import { ACCELERATION_DEFAULTS } from "./accelerationSettings";
import {
  comfortFramesForBudget,
  resolveComfortRow,
  resolveSequenceRowsBudget,
  singleLegacySpillTable,
} from "./comfortTable";

/** All five toggles at the all-on configuration the `ltx` row requires —
 * `attentionBackend: "sage"`, `keepResident: true` and `vaeMode: "prune_vaed"`
 * DIFFER from `ACCELERATION_DEFAULTS`.
 *
 * `keepResidentEmbeddings` (台帳 §3-114) stays at its SERVER DEFAULT here, and
 * deliberately: no served row's `requires` map mentions the key, so matching
 * cannot depend on it either way (`matchesRequires` iterates the row's keys).
 * The calibration those rows were measured at is the five above — writing the
 * sixth as `true` would suggest it took part. */
function allOn(overrides: Partial<AccelerationSettings> = {}): AccelerationSettings {
  return {
    attentionBackend: "sage",
    blockSwapPrefetch: true,
    keepResident: true,
    fusedGgufDequantKernel: true,
    vaeMode: "prune_vaed",
    keepResidentEmbeddings: false,
    vram16Mode: true,
    piH3: "off",
    solVae: false,
    keepReferenceLatents: false,
    keepTextConditioning: false,
    sparkH3: false,
    sparkH3TopkPercent: 20,
    sparkH3FullSteps: 2,
    teCombinedRead: false,
    embedMp4Metadata: true,
    ...overrides,
  };
}

/** The served limits, with `comfort_budgets` overridable per test. The base is
 * `FALLBACK_APP_CONFIG.limits`, which mirrors the backend's own default table. */
function limitsWith(overrides: Partial<AppLimits> = {}): AppLimits {
  return { ...FALLBACK_APP_CONFIG.limits, ...overrides };
}

/** The served limits with NO table at all — a backend older than 2026-08-31. */
function limitsWithoutTable(overrides: Partial<AppLimits> = {}): AppLimits {
  const limits = limitsWith(overrides);
  delete limits.comfort_budgets;
  return limits;
}

describe("resolveComfortRow", () => {
  describe("the served table (ltx / ltx25)", () => {
    it("matches the ltx 4bit row when the class is 4bit and all five toggles are effectively on", () => {
      const row = resolveComfortRow(limitsWith(), "ltx", allOn(), true, "4bit");
      expect(row).toEqual({
        singleBudget: 42840,
        chainBudget: 42240,
        alphaGenBudget: null,
        spatialFactor: 32,
        temporalFactor: 8,
        rowIndex: 0,
      });
    });

    it("returns null for ltx 4bit with any single toggle off", () => {
      expect(resolveComfortRow(limitsWith(), "ltx", allOn({ attentionBackend: "sdpa" }), true, "4bit")).toBeNull();
      expect(resolveComfortRow(limitsWith(), "ltx", allOn({ blockSwapPrefetch: false }), true, "4bit")).toBeNull();
      expect(resolveComfortRow(limitsWith(), "ltx", allOn({ keepResident: false }), true, "4bit")).toBeNull();
      expect(resolveComfortRow(limitsWith(), "ltx", allOn({ fusedGgufDequantKernel: false }), true, "4bit")).toBeNull();
      expect(resolveComfortRow(limitsWith(), "ltx", allOn({ vaeMode: "default" }), true, "4bit")).toBeNull();
    });

    it("matches no typed row while the weight class is unknown (`\"\"` or omitted) — the caller falls back", () => {
      // Every served row carries `weight_class`, so a match without one in the
      // field bag misses them all: the legacy `spill_free_frames` table (Create)
      // or the scalar key (Chained) applies, exactly like an unmatched config.
      for (const family of ["ltx", "ltx25"]) {
        expect(resolveComfortRow(limitsWith(), family, allOn(), true, "")).toBeNull();
        expect(resolveComfortRow(limitsWith(), family, allOn(), true)).toBeNull();
      }
    });
  });

  describe("row matching order and vocabulary", () => {
    it("takes the FIRST row whose requires all match, not the most specific one", () => {
      const limits = limitsWith({
        comfort_budgets: {
          ltx: {
            spatial_factor: 32,
            temporal_factor: 8,
            rows: [
              { requires: { vae_mode: "prune_vaed" }, single_budget: 10000, chain_budget: 11000 },
              { requires: {}, single_budget: 20000, chain_budget: 21000 },
            ],
          },
        },
      });
      expect(resolveComfortRow(limits, "ltx", allOn(), true)).toMatchObject({
        singleBudget: 10000,
        chainBudget: 11000,
        rowIndex: 0,
      });
      // With prune_vaed off the first row no longer matches, so the
      // unconditional second one does.
      expect(resolveComfortRow(limits, "ltx", allOn({ vaeMode: "default" }), true)).toMatchObject({
        singleBudget: 20000,
        rowIndex: 1,
      });
    });

    it("never matches a row that requires a key this WebUI version does not know", () => {
      const limits = limitsWith({
        comfort_budgets: {
          ltx: {
            spatial_factor: 32,
            temporal_factor: 8,
            rows: [
              { requires: { some_future_toggle: true }, single_budget: 10000, chain_budget: 11000 },
              { requires: {}, single_budget: 20000, chain_budget: 21000 },
            ],
          },
        },
      });
      // Falls through to the unconditional row — the safe side.
      expect(resolveComfortRow(limits, "ltx", allOn(), true)?.rowIndex).toBe(1);
    });
  });

  describe("compatibility shim (no served table, or an unknown engine family)", () => {
    it("uses the shim (NOT the served table) while the engine family is still unknown", () => {
      // `GET /models` has not landed yet, or the session is offline. Falling to
      // the table's `ltx`/`ltx25` lookup here would flicker; falling to the
      // legacy table would regress an all-on user's marker to the coarse value.
      expect(resolveComfortRow(limitsWith(), "", allOn(), true)?.rowIndex).toBe(-1);
      expect(resolveComfortRow(limitsWith(), undefined, allOn(), true)?.rowIndex).toBe(-1);
      // ...and the shim's all-on rule still applies with one toggle off.
      expect(resolveComfortRow(limitsWith(), "", allOn({ vaeMode: "default" }), true)).toBeNull();
      // The weight class takes no part in the shim (§1-31): a known class does
      // not move it, and the 8bit class does not make an all-off config match.
      expect(resolveComfortRow(limitsWith(), "", allOn(), true, "8bit")?.rowIndex).toBe(-1);
      expect(resolveComfortRow(limitsWithoutTable(), "ltx", allOn(), true, "8bit")?.rowIndex).toBe(-1);
      expect(resolveComfortRow(limitsWith(), "", ACCELERATION_DEFAULTS, true, "8bit")).toBeNull();
    });
  });
});

// Ledger §1-119: the sequence-rows line (MiniMax H3) and the legacy fallback.
/** The served limits with an `h3` profile whose line is `single_rows_budget`. */
function limitsWithH3Budget(single_rows_budget: number | null): AppLimits {
  return limitsWith({
    comfort_budgets: {
      ...FALLBACK_APP_CONFIG.limits.comfort_budgets,
      h3: { spatial_factor: 32, temporal_factor: 8, rows: [], single_rows_budget },
    },
  });
}

describe("resolveSequenceRowsBudget", () => {
  it("returns the w4a8 line for w4a8 and the default line for int8/fp8/null/undefined", () => {
    expect(resolveSequenceRowsBudget(limitsWith(), "h3", "w4a8")).toBe(203092);
    for (const kind of ["int8", "fp8", null, undefined] as const) {
      expect(resolveSequenceRowsBudget(limitsWith(), "h3", kind)).toBe(219516);
    }
  });
});

describe("singleLegacySpillTable", () => {
  it("returns null for h3, also when its value is unusable (0), and for a family without a profile", () => {
    expect(singleLegacySpillTable(limitsWith(), "h3")).toBeNull();
    expect(singleLegacySpillTable(limitsWithH3Budget(0), "h3")).toBeNull();
    expect(singleLegacySpillTable(limitsWith(), "wan")).toBeNull();
  });
});

// MIN_NUM_FRAMES=9 / max_num_frames=481, the same bounds
// `FALLBACK_APP_CONFIG.limits` publishes — see `defaultConfig.ts`.
const MIN_FRAMES = 9;
const MAX_FRAMES = 481;
const SF = 32;
const TF = 8;

describe("comfortFramesForBudget", () => {
  // Docs/COMFORT_LIMIT_TABLE.md's calibration table, reproduced independently
  // here — every value below is the closed-form inverse of the token formula at
  // 44,880, not copied from the plan.
  it("matches the calibration table at every anchor resolution", () => {
    expect(comfortFramesForBudget(1920, 1088, 44880, MIN_FRAMES, MAX_FRAMES, SF, TF)).toBe(169);
    expect(comfortFramesForBudget(1280, 768, 44880, MIN_FRAMES, MAX_FRAMES, SF, TF)).toBe(361);
    expect(comfortFramesForBudget(768, 1280, 44880, MIN_FRAMES, MAX_FRAMES, SF, TF)).toBe(361);
    expect(comfortFramesForBudget(2560, 1472, 44880, MIN_FRAMES, MAX_FRAMES, SF, TF)).toBe(89);
    expect(comfortFramesForBudget(1472, 2560, 44880, MIN_FRAMES, MAX_FRAMES, SF, TF)).toBe(89);
  });

  it("returns null when width/height don't reach one full cell (0-division guard)", () => {
    expect(comfortFramesForBudget(0, 768, 44880, MIN_FRAMES, MAX_FRAMES, SF, TF)).toBeNull();
    expect(comfortFramesForBudget(1280, 0, 44880, MIN_FRAMES, MAX_FRAMES, SF, TF)).toBeNull();
    // Number("") === 0: a hand-typed blank width/height field reaches here as a
    // bare 0, exactly like the explicit 0 case above.
    expect(comfortFramesForBudget(Number(""), 768, 44880, MIN_FRAMES, MAX_FRAMES, SF, TF)).toBeNull();
    expect(comfortFramesForBudget(-64, 768, 44880, MIN_FRAMES, MAX_FRAMES, SF, TF)).toBeNull();
  });

  // Restored from the old `modes/single/spillUtils.test.ts`'s
  // `singleComfortFrames` property sweep (moved here 2026-08-31 along with the
  // function itself) — a representative sweep of resolutions, at the default
  // spatial/temporal factors (32/8), asserting the result always lands on the
  // `8n+1` grid and inside `[minFrames, maxFrames]`.
  it("always returns a value on the 8n+1 grid, within [minFrames, maxFrames], across a representative sweep", () => {
    const sizes: Array<[number, number]> = [
      [256, 128],
      [320, 320],
      [512, 320],
      [640, 448],
      [768, 512],
      [960, 576],
      [1024, 640],
      [1152, 704],
      [1216, 704],
      [1280, 768],
      [1344, 768],
      [1408, 768],
      [1600, 896],
      [1792, 1024],
      [1920, 1088],
      [2048, 1152],
      [2304, 1344],
      [2560, 1472],
      [3072, 1728],
      [4096, 4096],
    ];
    expect(sizes.length).toBe(20);
    for (const [w, h] of sizes) {
      const result = comfortFramesForBudget(w, h, 44880, MIN_FRAMES, MAX_FRAMES, SF, TF);
      expect(result).not.toBeNull();
      expect(isValidNumFrames(result!)).toBe(true);
      expect(result!).toBeGreaterThanOrEqual(MIN_FRAMES);
      expect(result!).toBeLessThanOrEqual(MAX_FRAMES);
    }
  });
});
