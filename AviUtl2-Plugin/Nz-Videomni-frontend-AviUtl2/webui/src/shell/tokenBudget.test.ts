import { describe, expect, it } from "vitest";
import {
  chainComfortSize16x9,
  chainStage1Tokens,
  chainWindowBudgetMarkers,
  isChainStage1OverBudget,
  isChainWindowOverBudget,
} from "./tokenBudget";

describe("tokenBudget", () => {
  // ── resolution guides (2026-08-12) ─────────────────────────────────────────
  describe("chainComfortSize16x9", () => {
    it("every neighbouring 64-step is over budget — the guide really is the last comfortable pair", () => {
      expect(isChainWindowOverBudget(1856, 1024, "standard")).toBe(true);
      expect(isChainWindowOverBudget(1792, 1088, "standard")).toBe(true);
      expect(isChainWindowOverBudget(1984, 1088, "high_resolution")).toBe(true);
      expect(isChainWindowOverBudget(1920, 1152, "high_resolution")).toBe(true);
    });

    it("gives the §3-165 ladder its recommended pairs at both served budgets", () => {
      // 40,000 / 44,880 = the two budgets the ladder was laid out at
      // (COMFORT_LIMIT_TABLE §12): the compatibility scalar and the LTX 2.5
      // row of that time. Pure arithmetic pins now — the served rows live in
      // the backend manifests' `comfort` block since §1-31.
      expect(chainComfortSize16x9("w25", 40_000)).toEqual({ width: 1664, height: 960 });
      expect(chainComfortSize16x9("w46", 40_000)).toEqual({ width: 1216, height: 704 });
      expect(chainComfortSize16x9("w61", 40_000)).toEqual({ width: 1088, height: 576 });
      expect(chainComfortSize16x9("w25", 44_880)).toEqual({ width: 1792, height: 1024 });
      expect(chainComfortSize16x9("w46", 44_880)).toEqual({ width: 1280, height: 768 });
      expect(chainComfortSize16x9("w61", 44_880)).toEqual({ width: 1152, height: 640 });
      // The 128 grid a reference video puts the form on (owner check 3).
      expect(chainComfortSize16x9("w46", 40_000, 128)).toEqual({ width: 1152, height: 768 });
    });
  });

  describe("chainWindowBudgetMarkers", () => {
    it("shows the OTHER axis's ceiling once an axis passes its own guide", () => {
      const wide = chainWindowBudgetMarkers(1920, 768, "standard");
      expect(wide.limitHeight).toBe(960);
      expect(wide.limitWidth).toBeNull();
      const tall = chainWindowBudgetMarkers(1280, 1088, "standard");
      expect(tall.limitWidth).toBe(1664);
      expect(tall.limitHeight).toBeNull();
    });

    it("appears STRICTLY above the guide, never on it (`>`, not `>=`)", () => {
      // Sitting exactly on the recommended pair is the intended comfortable
      // state — a `>=` here would paint red over it. One 64-step past it does
      // warn. Both axes, so neither direction can regress alone.
      expect(chainWindowBudgetMarkers(1792, 768, "standard").limitHeight).toBeNull();
      expect(chainWindowBudgetMarkers(1856, 768, "standard").limitHeight).not.toBeNull();
      expect(chainWindowBudgetMarkers(1280, 1024, "standard").limitWidth).toBeNull();
      expect(chainWindowBudgetMarkers(1280, 1088, "standard").limitWidth).not.toBeNull();
    });
  });

  // ── §1-15 stage-1-with-reference budget (F6) ────────────────────────────────
  // Pinned against `Nz-Videomni/tests/test_chain_math_reference.py`'s
  // `test_chain_stage1_tokens_*` cases so the TS mirror stays numerically
  // identical to `chain_math.chain_stage1_tokens`.
  describe("chainStage1Tokens", () => {
    it("pins the integer-division order at an off-128-grid width (backend: test_chain_stage1_tokens_division_order_is_floor_at_each_step)", () => {
      // 1150//2 = 575; 575//32 = 17 (not 1150/64 = 17.97 rounded).
      expect(chainStage1Tokens(1150, 1536, 10)).toBe(17 * 24 * 10);
      // ref: (575//2)//32 = 287//32 = 8, (768//2)//32 = 12.
      expect(chainStage1Tokens(1150, 1536, 10, 2)).toBe((17 * 24 + 8 * 12) * 10);
    });
  });

  describe("isChainStage1OverBudget", () => {
    it("converts maxClipFrames to vLatent internally and compares against the budget", () => {
      // v_latent_frames(361) = 46 -> 24,840 < 25,000 -> not over budget.
      expect(isChainStage1OverBudget(1152, 1536, 361, 2)).toBe(false);
      // v_latent_frames(481) = 61 -> 32,940 > 25,000 -> over budget.
      expect(isChainStage1OverBudget(1152, 1536, 481, 2)).toBe(true);
      // No reference at all: a much shorter clip stays comfortably under budget
      // (432 spatial patches x vLatentFrames(121)=16 = 6,912).
      expect(isChainStage1OverBudget(1152, 1536, 121)).toBe(false);
    });
  });
});
