import { describe, expect, it } from "vitest";
import {
  a2vRouteFor,
  accelerationResetsFor,
  batchA2vDisabledFor,
  batchI2vLongDisabledFor,
  chainPanelsDisabledFor,
  chainPanelsHiddenFor,
  disabledModesFor,
  disabledUiTargets,
  editSubTabsDisabledFor,
  hiddenUiTargets,
  singleSectionsHiddenFor,
} from "./featureScope";

/** The set as a sorted array, so a comparison reads as a value rather than as a
 * sequence of `.has()` calls. */
function targets(unsupportedFeatures: readonly string[]): string[] {
  return [...disabledUiTargets(unsupportedFeatures)].sort();
}

describe("hiddenUiTargets / the hidden mappers (台帳 §1-121)", () => {
  it("MiniMax H3's list hides the End source and IC-LoRA accordions, the opening-image strength and Create's two parts", () => {
    // §1-123: `retake` left the list (H3 runs a Retake).
    const h3 = ["reference_video", "nag", "keyframe_strength", "end_source", "a2v", "lora_audio_strength"];
    expect(chainPanelsHiddenFor(h3)).toEqual({ endSource: true, reference: true, startImageStrength: true });
    expect(singleSectionsHiddenFor(h3)).toEqual({ referenceVideo: true, keyframeStrength: true });
    // `a2v` and `nag` grey rather than hide, so they are not in the hidden set.
    expect([...hiddenUiTargets(h3)].sort()).toEqual([
      "chainPanel.endSource",
      "chainPanel.reference",
      "chainPanel.startImageStrength",
      "createSection.keyframeStrength",
      "createSection.referenceVideo",
    ]);
  });
});

describe("disabledUiTargets", () => {
  it("ignores names it has never heard of, prototype keys included", () => {
    // `two_stage_hq` is a REAL server feature with no UI of its own; the other
    // two are why the lookup is a `Map` and not a plain object — `FEATURE_UI`
    // indexed by `"constructor"` would answer with `Object`'s.
    expect(targets(["two_stage_hq", "constructor", "__proto__"])).toEqual([]);
  });
});

describe("accelerationResetsFor", () => {
  it("names the settings field behind each hidden row", () => {
    expect(accelerationResetsFor(["prune_vaed"])).toEqual(["vaeMode"]);
    expect(accelerationResetsFor(["keep_resident_embeddings"])).toEqual(["keepResidentEmbeddings"]);
    expect(accelerationResetsFor(["vram16_mode"])).toEqual(["vram16Mode"]);
    expect(accelerationResetsFor(["fused_gguf_dequant_kernel"])).toEqual(["fusedGgufDequantKernel"]);
    expect(accelerationResetsFor(["pi_h3"])).toEqual(["piH3"]);
    expect(accelerationResetsFor(["sol_vae"])).toEqual(["solVae"]);
    expect(accelerationResetsFor(["pi_h3", "sol_vae"])).toEqual(["piH3", "solVae"]);
    expect(accelerationResetsFor(["keep_reference_latents"])).toEqual(["keepReferenceLatents"]);
    expect(accelerationResetsFor(["keep_text_conditioning"])).toEqual(["keepTextConditioning"]);
    expect(accelerationResetsFor(["keep_reference_latents", "keep_text_conditioning"])).toEqual([
      "keepReferenceLatents",
      "keepTextConditioning",
    ]);
    expect(accelerationResetsFor(["te_combined_read"])).toEqual(["teCombinedRead"]);
  });
});

// The four pure mappers are exported and tested directly: they are the single
// place a server-side FEATURE name becomes a greyed control, and driving them
// through the hook would only make a wrong mapping harder to read. Moved here
// from `useBaseModels.test.ts` with §3-135's table, assertion for assertion —
// unchanged, which is what proves the refactor was an equivalence.

describe("disabledModesFor", () => {
  it("Edit survives while ONE of its panels is runnable", () => {
    // The tab hosts Retake, Outpainting, (since §3-55) Inpainting and (since
    // Alpha Gen 第 2 弾) Alpha Gen; losing one — or three — is not losing the tab.
    expect(disabledModesFor(["retake"])).toEqual([]);
    expect(disabledModesFor(["outpaint"])).toEqual([]);
    expect(disabledModesFor(["inpaint"])).toEqual([]);
    expect(disabledModesFor(["alpha_gen"])).toEqual([]);
    expect(disabledModesFor(["retake", "outpaint"])).toEqual([]);
    expect(disabledModesFor(["retake", "outpaint", "inpaint"])).toEqual([]);
    expect(disabledModesFor(["retake", "outpaint", "inpaint", "alpha_gen"])).toEqual(["edit"]);
  });
});

describe("batchA2vDisabledFor", () => {
  it("§1-126: an engine taking A2V on the single route opens it whatever the list says (omitted = as before)", () => {
    expect(batchA2vDisabledFor(["a2v"], true)).toBe(false);
    expect(batchA2vDisabledFor(["chain", "a2v"], true)).toBe(false);
    expect(batchA2vDisabledFor(["a2v"], false)).toBe(true);
  });
});

describe("chainPanelsDisabledFor", () => {
  it("§1-120: `chainSourceAudioAvailable` reopens the A2V panel only (omitted = closed as before)", () => {
    expect(chainPanelsDisabledFor(["a2v"]).a2v).toBe(true);
    expect(chainPanelsDisabledFor(["a2v"], false).a2v).toBe(true);
    expect(chainPanelsDisabledFor(["a2v", "v2v"], true)).toMatchObject({ a2v: false, v2v: true });
    expect(chainPanelsDisabledFor([], true).a2v).toBe(false);
    // Batch A2V stays closed by `a2v` — not this function's to reopen.
    expect(disabledUiTargets(["a2v"]).has("createSection.batchA2v")).toBe(true);
  });

  it("台帳 §1-121: MiniMax H3's chain scope opens the SOURCE card (video and image), closes the other three", () => {
    const h3 = ["reference_video", "nag", "keyframe_strength", "end_source", "a2v", "retake"];
    expect(chainPanelsDisabledFor(h3)).toEqual({
      v2v: false,
      a2v: true,
      endSource: true,
      reference: true,
      startImage: false,
    });
    expect(disabledModesFor(h3)).not.toContain("chained");
    expect(batchI2vLongDisabledFor(h3)).toBe(false);
  });
});

describe("editSubTabsDisabledFor", () => {
  // The whole table, one row per input, so the mapping can be read off the test
  // the way `chainPanelsDisabledFor`'s can. `outpaint` -> `outpainting` is the
  // one place the server's feature name and the sub-tab's name differ, and it
  // is the single most likely thing to get wrong here.
  const TABLE: ReadonlyArray<{
    unsupported: readonly string[];
    expected: { retake: boolean; outpainting: boolean; inpainting: boolean; alphaGen: boolean };
    why: string;
  }> = [
    {
      unsupported: [],
      expected: { retake: false, outpainting: false, inpainting: false, alphaGen: false },
      why: "an older backend",
    },
    {
      unsupported: ["retake"],
      expected: { retake: true, outpainting: false, inpainting: false, alphaGen: false },
      why: "Retake only",
    },
    {
      unsupported: ["outpaint"],
      expected: { retake: false, outpainting: true, inpainting: false, alphaGen: false },
      why: "Outpainting only",
    },
    {
      unsupported: ["inpaint"],
      expected: { retake: false, outpainting: false, inpainting: true, alphaGen: false },
      why: "Inpainting only — §3-55's own name",
    },
    {
      unsupported: ["alpha_gen"],
      expected: { retake: false, outpainting: false, inpainting: false, alphaGen: true },
      why: "Alpha Gen only — Alpha Gen 第 2 弾's own name",
    },
    {
      unsupported: ["keep_resident_embeddings", "alpha_gen"],
      expected: { retake: false, outpainting: false, inpainting: false, alphaGen: true },
      why: "LTX 2.3's list TODAY — the alpha-gen IC-LoRA is an LTX 2.5 adapter",
    },
    {
      unsupported: ["retake", "outpaint", "inpaint"],
      expected: { retake: true, outpainting: true, inpainting: true, alphaGen: false },
      why: "three of four — Alpha Gen alone keeps the Edit tab",
    },
    {
      unsupported: ["retake", "outpaint", "inpaint", "alpha_gen"],
      expected: { retake: true, outpainting: true, inpainting: true, alphaGen: true },
      why: "all four — the Edit tab itself is gone at this point",
    },
    {
      unsupported: ["retake", "end_source", "two_stage_hq", "outpaint", "nag", "prune_vaed"],
      expected: { retake: true, outpainting: true, inpainting: false, alphaGen: false },
      why: "LTX 2.5's list as it stood before the Retake/End source 開通",
    },
    {
      unsupported: ["two_stage_hq", "outpaint", "nag", "prune_vaed"],
      expected: { retake: false, outpainting: true, inpainting: false, alphaGen: false },
      why: "…and after it: `retake` and `end_source` had left, `outpaint` had not",
    },
    {
      unsupported: ["two_stage_hq", "prune_vaed", "inpaint"],
      expected: { retake: false, outpainting: false, inpainting: true, alphaGen: false },
      why: "LTX 2.5's list for the fortnight §3-55 put ONE mode name on it — kept as the MECHANISM case now that no engine publishes it",
    },
    {
      unsupported: ["two_stage_hq", "prune_vaed"],
      expected: { retake: false, outpainting: false, inpainting: false, alphaGen: false },
      why: "LTX 2.5's list TODAY — §3-150 built the 2.5 inpaint driver and took `inpaint` off again, so NO sub-tab greys on either engine",
    },
  ];

  for (const { unsupported, expected, why } of TABLE) {
    it(`[${unsupported.join(", ")}] -> retake:${expected.retake} outpainting:${expected.outpainting} inpainting:${expected.inpainting} alphaGen:${expected.alphaGen} (${why})`, () => {
      expect(editSubTabsDisabledFor(unsupported)).toEqual(expected);
    });
  }
});

describe("a2vRouteFor / singleSectionsDisabledFor with single-clip A2V", () => {
  // `chain` is the name that closes `createSection.a2v` (MiniMax H3's list).
  it("a2vRouteFor: a published source_audio wins, even when chain is unsupported", () => {
    expect(a2vRouteFor(["chain"], true)).toBe("generate");
    expect(a2vRouteFor([], true)).toBe("generate");
  });

  it("a2vRouteFor: without source_audio the card routes through the chain while the chain is open, else nowhere", () => {
    expect(a2vRouteFor([], false)).toBe("chain");
    expect(a2vRouteFor(["chain"], false)).toBeNull();
  });
});
