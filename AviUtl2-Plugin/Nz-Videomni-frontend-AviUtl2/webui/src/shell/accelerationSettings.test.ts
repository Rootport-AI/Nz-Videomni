import { beforeEach, describe, expect, it } from "vitest";
import {
  ACCELERATION_DEFAULTS,
  ACCELERATION_STORAGE_KEY,
  accelerationRequestFields,
  readStoredAcceleration,
  writeStoredAcceleration,
  effectiveAccelerationFields,
  fastVaeChoice,
  fastVaeSettings,
  piH3ChoiceUnavailable,
  withServerDefaults,
  type AccelerationSettings,
} from "./accelerationSettings";
import type { StatusResponse } from "../api/types";

/** Every toggle on — `attentionBackend: "sage"`, `keepResident: true`,
 * `vaeMode: "prune_vaed"` and, since 台帳 §3-114, `keepResidentEmbeddings: true`
 * DIFFER from `ACCELERATION_DEFAULTS` (the rest are already server-default
 * `true`/`false` as appropriate — see that constant's own doc comment).
 *
 * Note that this is NO LONGER identical to the "smart comfort marker" all-on
 * configuration: the served `comfort_budgets` rows' `requires` maps name the
 * original FIVE keys and say nothing about `keep_resident_embeddings`, so a row
 * matches whatever this sixth field holds (`shell/comfortTable.ts`'s
 * `matchesRequires` iterates the row's keys, not the field bag's). */
function makeAllOn(overrides: Partial<AccelerationSettings> = {}): AccelerationSettings {
  return {
    attentionBackend: "sage",
    blockSwapPrefetch: true,
    keepResident: true,
    fusedGgufDequantKernel: true,
    vaeMode: "prune_vaed",
    keepResidentEmbeddings: true,
    // §3-164: the Output row sharing this store, at its server default.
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

describe("effectiveAccelerationFields", () => {
  it("maps all seven toggles onto the server's own request-field vocabulary", () => {
    expect(effectiveAccelerationFields(makeAllOn(), true)).toEqual({
      attention_backend: "sage",
      block_swap_prefetch: true,
      keep_resident: true,
      fused_gguf_dequant_kernel: true,
      vae_mode: "prune_vaed",
      keep_resident_embeddings: true,
      vram16_mode: true,
      // Ruling 107: pi-H3 at its server default. No served row's `requires`
      // names it, so it takes no part in the match.
      pi_h3: "off",
      // Sol-H3-VAE: at its server default, and likewise named by no row.
      sol_vae: false,
      // 台帳 §1-297: likewise named by no row.
      keep_reference_latents: false,
      // 台帳 §1-298: likewise named by no row.
      keep_text_conditioning: false,
      // 裁定 113: likewise named by no row (its two number keys are left out).
      spark_h3: false,
      // 台帳 §1-303: likewise named by no row.
      te_combined_read: false,
    });
  });

  it("keeps sage when availability is unknown (null) — never demotes on unknown", () => {
    expect(effectiveAccelerationFields(makeAllOn(), null).attention_backend).toBe("sage");
  });

  it("demotes sage to sdpa only when the server explicitly reports it unavailable", () => {
    // The server would silently fall back to sdpa for this job, so a row that
    // requires `attention_backend: "sage"` must not match.
    expect(effectiveAccelerationFields(makeAllOn(), false).attention_backend).toBe("sdpa");
  });
});

// §3-135: the "cleanup" half of `shell/featureScope.ts`'s table — the field
// NAMES come from the table, the VALUES from `ACCELERATION_DEFAULTS`.
describe("withServerDefaults", () => {
  it("writes the named field back to the server default and leaves the other five untouched", () => {
    const before = makeAllOn(); // vaeMode: "prune_vaed"
    const after = withServerDefaults(before, ["vaeMode"]);

    expect(after).not.toBe(before);
    expect(after.vaeMode).toBe(ACCELERATION_DEFAULTS.vaeMode);
    expect(after).toEqual(makeAllOn({ vaeMode: ACCELERATION_DEFAULTS.vaeMode }));
    // Named explicitly too, because "leaves the others alone" is the whole
    // contract: hiding one row must not reset a choice another row still owns.
    expect(after.attentionBackend).toBe("sage");
    expect(after.blockSwapPrefetch).toBe(true);
    expect(after.keepResident).toBe(true);
    expect(after.fusedGgufDequantKernel).toBe(true);
    expect(after.keepResidentEmbeddings).toBe(true);
  });

  it("moves only the fields that are off their default when a list mixes both", () => {
    // `vaeMode` is already default here, `keepResidentEmbeddings` is not: the
    // whole-list "nothing to move" test must not short-circuit on the first
    // field it happens to look at.
    const before = makeAllOn({ vaeMode: "default" });
    const after = withServerDefaults(before, ["vaeMode", "keepResidentEmbeddings"]);
    expect(after).not.toBe(before);
    expect(after.vaeMode).toBe("default");
    expect(after.keepResidentEmbeddings).toBe(ACCELERATION_DEFAULTS.keepResidentEmbeddings);
  });
});

/** 台帳 §1-101 (2026-10-18): VRAM 16GB mode (MiniMax H3 only). Default ON, so
 * the key rides along only as `false` — the fused-kernel direction. */
describe("vram16Mode (§1-101)", () => {
  it("sends vram16_mode: false only while off", () => {
    expect(accelerationRequestFields({ ...ACCELERATION_DEFAULTS, vram16Mode: false })).toEqual({
      vram16_mode: false,
    });
  });
});

/** Ruling 107 (2026-11-23): pi-H3 — MiniMax H3's few-step sampler + DWD. */
describe("piH3 (ruling 107)", () => {
  it("sends pi_h3 only while a choice is selected", () => {
    expect(accelerationRequestFields({ ...ACCELERATION_DEFAULTS, piH3: "4steps" })).toEqual({ pi_h3: "4steps" });
    expect(accelerationRequestFields({ ...ACCELERATION_DEFAULTS, piH3: "2steps" })).toEqual({ pi_h3: "2steps" });
    // Ruling 118: the two v1.5 values go out verbatim, and nothing else.
    expect(accelerationRequestFields({ ...ACCELERATION_DEFAULTS, piH3: "v15_4steps" })).toEqual({
      pi_h3: "v15_4steps",
    });
    expect(accelerationRequestFields({ ...ACCELERATION_DEFAULTS, piH3: "v15_2steps" })).toEqual({
      pi_h3: "v15_2steps",
    });
  });

  describe("localStorage round trip", () => {
    beforeEach(() => {
      window.localStorage.clear();
    });

    it("writes and reads back each of the five values (v1.5 since ruling 118)", () => {
      for (const piH3 of ["off", "4steps", "2steps", "v15_4steps", "v15_2steps"] as const) {
        writeStoredAcceleration({ ...ACCELERATION_DEFAULTS, piH3 });
        expect(JSON.parse(window.localStorage.getItem(ACCELERATION_STORAGE_KEY)!).piH3).toBe(piH3);
        expect(readStoredAcceleration().piH3).toBe(piH3);
      }
    });

    it("reads a JSON blob without the key (written before ruling 107) as off", () => {
      window.localStorage.setItem(ACCELERATION_STORAGE_KEY, JSON.stringify({ attentionBackend: "sdpa" }));
      expect(readStoredAcceleration().piH3).toBe("off");
      expect(readStoredAcceleration().attentionBackend).toBe("sdpa");
    });

    it("reads an unknown value as off", () => {
      for (const bad of ["8steps", "4", true, 4, null, "OFF", "v15", "v15_8steps", "V15_4STEPS", "v1.5_4steps", "sol"]) {
        window.localStorage.setItem(ACCELERATION_STORAGE_KEY, JSON.stringify({ piH3: bad }));
        expect(readStoredAcceleration().piH3).toBe("off");
      }
    });
  });
});

/** Ruling 118 ④・⑥: whether `/status`'s TOP-LEVEL `pi_h3.available` reports a
 * choice's file as missing — `true` only on an explicit `false`. */
describe("piH3ChoiceUnavailable (ruling 118)", () => {
  const CHOICES = ["4steps", "2steps", "v15_4steps", "v15_2steps"] as const;

  function status(extra: Partial<StatusResponse>): StatusResponse {
    return {
      server: "running",
      version: "0.4.0-test",
      host: "127.0.0.1",
      port: 18620,
      pipeline_loaded: false,
      pipeline_type: null,
      gpu: { available: true, name: "test", vram_total_mb: 16000, vram_used_mb: 0, vram_free_mb: 16000 },
      queue: { mode: "single_job_in_memory", pending: 0, running: 0, completed: 0, failed: 0 },
      ...extra,
    };
  }

  it("is true only for the choices reported false", () => {
    const s = status({ pi_h3: { available: { "4steps": true, "2steps": true, v15_4steps: false, v15_2steps: false } } });
    expect(CHOICES.map((c) => piH3ChoiceUnavailable(s, c))).toEqual([false, false, true, true]);
    const v10Missing = status({ pi_h3: { available: { "4steps": false, "2steps": true, v15_4steps: true, v15_2steps: true } } });
    expect(CHOICES.map((c) => piH3ChoiceUnavailable(v10Missing, c))).toEqual([true, false, false, false]);
  });

  it("is false while unknown: no status, no block, no map, a missing key, or a non-boolean", () => {
    const unknowns: Array<StatusResponse | null | undefined> = [
      null,
      undefined,
      status({}),
      status({ pi_h3: {} }),
      status({ pi_h3: { available: {} } }),
      // A value of the wrong type from a misbehaving server is "unknown" too.
      status({ pi_h3: { available: { v15_4steps: "no" as unknown as boolean, v15_2steps: 0 as unknown as boolean } } }),
    ];
    for (const s of unknowns) {
      for (const c of CHOICES) expect(piH3ChoiceUnavailable(s, c)).toBe(false);
    }
  });
});

/** 台帳 §1-297: keep reference latents resident (MiniMax H3). */
describe("keepReferenceLatents (§1-297)", () => {
  it("sends keep_reference_latents: true only while on, and nothing else", () => {
    expect(accelerationRequestFields({ ...ACCELERATION_DEFAULTS, keepReferenceLatents: true })).toEqual({
      keep_reference_latents: true,
    });
  });
});

/** 台帳 §1-298: text encoder conditioning cache (MiniMax H3). */
describe("keepTextConditioning (§1-298)", () => {
  it("sends keep_text_conditioning: true only while on, and nothing else", () => {
    expect(accelerationRequestFields({ ...ACCELERATION_DEFAULTS, keepTextConditioning: true })).toEqual({
      keep_text_conditioning: true,
    });
  });
});

/** 台帳 §1-303: text encoder combined read (MiniMax H3). */
describe("teCombinedRead (§1-303)", () => {
  it("sends te_combined_read: true only while on, and nothing else", () => {
    expect(accelerationRequestFields({ ...ACCELERATION_DEFAULTS, teCombinedRead: true })).toEqual({
      te_combined_read: true,
    });
  });
});

/** 2026-11-24: Sol-H3-VAE, and the "Fast VAE" row's one rule over `piH3` +
 * `solVae`. */
describe("solVae (Sol-H3-VAE) and the Fast VAE row", () => {
  it("sends sol_vae: true only while on, without pi_h3", () => {
    expect(accelerationRequestFields({ ...ACCELERATION_DEFAULTS, solVae: true })).toEqual({ sol_vae: true });
  });

  it("fastVaeSettings: Sol turns pi-H3 off, any other choice turns Sol off", () => {
    expect(fastVaeSettings("sol")).toEqual({ piH3: "off", solVae: true });
    expect(fastVaeSettings("4steps")).toEqual({ piH3: "4steps", solVae: false });
    expect(fastVaeSettings("2steps")).toEqual({ piH3: "2steps", solVae: false });
    expect(fastVaeSettings("v15_4steps")).toEqual({ piH3: "v15_4steps", solVae: false });
    expect(fastVaeSettings("v15_2steps")).toEqual({ piH3: "v15_2steps", solVae: false });
    expect(fastVaeSettings("off")).toEqual({ piH3: "off", solVae: false });
  });

  it("fastVaeChoice reads back what fastVaeSettings wrote, for every choice", () => {
    for (const choice of ["off", "sol", "4steps", "2steps", "v15_4steps", "v15_2steps"] as const) {
      expect(fastVaeChoice(fastVaeSettings(choice))).toBe(choice);
    }
  });

  describe("localStorage round trip", () => {
    beforeEach(() => {
      window.localStorage.clear();
    });

    it("folds a stored pi-H3 choice + Sol pair to the pi-H3 choice with Sol off", () => {
      for (const piH3 of ["4steps", "2steps", "v15_4steps", "v15_2steps"] as const) {
        window.localStorage.setItem(ACCELERATION_STORAGE_KEY, JSON.stringify({ piH3, solVae: true }));
        const stored = readStoredAcceleration();
        expect(stored.piH3).toBe(piH3);
        expect(stored.solVae).toBe(false);
      }
    });
  });
});

/** §3-164 (2026-09-24): the Settings panel's Output row, stored alongside the
 * acceleration choices but kept out of the comfort matcher's field bag. */
describe("embedMp4Metadata (§3-164)", () => {
  it("sends embed_mp4_metadata: false only while off", () => {
    expect(accelerationRequestFields({ ...ACCELERATION_DEFAULTS, embedMp4Metadata: false })).toEqual({
      embed_mp4_metadata: false,
    });
  });

  describe("localStorage round trip", () => {
    beforeEach(() => {
      window.localStorage.clear();
    });

    it("reads a JSON blob without the key (written before §3-164) as on", () => {
      window.localStorage.setItem(ACCELERATION_STORAGE_KEY, JSON.stringify({ attentionBackend: "sage" }));
      expect(readStoredAcceleration().embedMp4Metadata).toBe(true);
    });

    it("reads a malformed value as on", () => {
      window.localStorage.setItem(ACCELERATION_STORAGE_KEY, JSON.stringify({ embedMp4Metadata: "no" }));
      expect(readStoredAcceleration().embedMp4Metadata).toBe(true);
    });
  });
});
