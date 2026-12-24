import { describe, expect, it } from "vitest";
import h3Chained from "./__fixtures__/h3-chained.json";
import h3Single from "./__fixtures__/h3-single.json";
import h3SinglePiH3 from "./__fixtures__/h3-single-pih3.json";
import ltxChained from "./__fixtures__/ltx-chained.json";
import ltxSingleA2v from "./__fixtures__/ltx-single-a2v.json";
import ltxSingleLora from "./__fixtures__/ltx-single-lora.json";
import ltxSingleT2v from "./__fixtures__/ltx-single-t2v.json";
import { parseRecipe, placeRecipeLoras } from "./recipe";
import type { Recipe } from "./recipe";

function recipeOf(record: unknown): Recipe {
  const result = parseRecipe(JSON.stringify(record));
  if (!result.ok) throw new Error(`not loadable: ${result.reason}`);
  return result.recipe;
}

const reasonOf = (comment: string) => {
  const result = parseRecipe(comment);
  return result.ok ? "ok" : result.reason;
};

describe("parseRecipe", () => {
  it.each([
    ["a plain request", ltxSingleT2v, "single"],
    ["a one-clip chain with sound (Single's audio-to-video)", ltxSingleA2v, "single"],
    ["a chain", ltxChained, "chained"],
    ["a one-clip chain without sound", { ...ltxSingleA2v, request: { ...ltxSingleA2v.request, source_audio: null } }, "chained"],
  ])("%s goes to its screen", (_name, record, target) => {
    expect(recipeOf(record).target).toBe(target);
  });

  it("puts a one-clip chain's own text after the shared one", () => {
    const [clip] = ltxSingleA2v.request.clips;
    const request = { ...ltxSingleA2v.request, clips: [{ ...clip, prompt: "She waves." }] };
    expect(recipeOf({ ...ltxSingleA2v, request })).toMatchObject({
      prompt: "A singer on a stage She waves.",
      numFrames: 121,
      clips: [],
    });
  });

  it.each(["retake", "outpaint", "inpaint", "alpha_gen"])("a video made on the Edit tab is refused: %s", (job) => {
    for (const record of [ltxSingleT2v, ltxChained]) {
      expect(reasonOf(JSON.stringify({ ...record, request: { ...record.request, [job]: {} } }))).toBe("edit");
    }
  });

  it.each([
    ["LTX, a keyframe", ltxSingleT2v, { images: 1, videos: 0, audios: 0 }],
    ["LTX, a reference video", ltxSingleLora, { images: 0, videos: 1, audios: 0 }],
    ["LTX, a source video and an end image", ltxChained, { images: 1, videos: 1, audios: 0 }],
    ["MiniMax H3, references", h3Single, { images: 2, videos: 0, audios: 1 }],
    ["MiniMax H3, references and sound of the clips", h3Chained, { images: 1, videos: 0, audios: 1 }],
    ["none", h3SinglePiH3, { images: 0, videos: 0, audios: 0 }],
  ])("counts the materials: %s", (_name, record, materials) => {
    expect(recipeOf(record).materials).toEqual(materials);
  });

  it("counts a material used twice once", () => {
    const [clip] = h3Chained.request.clips;
    const request = { ...h3Chained.request, clips: [clip, clip, clip] };
    expect(recipeOf({ ...h3Chained, request }).materials).toEqual({ images: 1, videos: 0, audios: 0 });
  });

  it.each([
    ["not JSON", "Lavf61.1.100"],
    ["cut off", JSON.stringify(ltxSingleT2v).slice(0, 200)],
    ["empty", ""],
    ["null", "null"],
    ["a number", "3"],
    ["a list", "[]"],
    ["another program's JSON", '{"workflow":{"nodes":[]}}'],
    ["a request that is not an object", '{"request":"x"}'],
    ["no prompt", '{"request":{"width":512}}'],
    ["a chain without clips", '{"kind":"chain","request":{"prompt":"p","clips":[]}}'],
  ])("%s is not a record of ours", (_name, comment) => {
    expect(reasonOf(comment)).toBe("unreadable");
  });

  it("reads a field of the wrong type as not recorded, never as an error", () => {
    const wrong: unknown[] = [null, true, "x", -1, [], [null, 3, "x", []], {}, { strength: "x", name: 3, width: {} }];
    for (const record of [ltxSingleT2v, ltxSingleLora, h3Single, ltxChained, h3Chained]) {
      for (const field of Object.keys(record.request)) {
        for (const value of wrong) {
          const comment = JSON.stringify({ ...record, request: { ...record.request, [field]: value } });
          expect(() => parseRecipe(comment)).not.toThrow();
        }
      }
    }
    const request = { prompt: "p", width: "960", height: null, num_frames: [], loras: "x", attention_backend: "flash" };
    expect(recipeOf({ request, seed_used: "1", models: [] })).toMatchObject({
      baseModel: null,
      width: null,
      height: null,
      numFrames: null,
      seed: null,
      loras: [],
      negative: null,
      settings: { attentionBackend: null, vaeMode: "default", fastVae: "off", sparkH3: false },
    });
  });

  it("reads a record nested absurdly deep or using reserved key names", () => {
    const deep = `{"request":{"prompt":"p","x":${"[".repeat(5_000)}${"]".repeat(5_000)}}}`;
    expect(reasonOf(deep)).toBe("ok");
    const names = '{"request":{"prompt":"p","constructor":"a","__proto__":{"image_id":"i"},"stage2_window":"toString"}}';
    expect(parseRecipe(names)).toMatchObject({ ok: true, recipe: { stage2Window: null } });
  });
});

describe("placeRecipeLoras", () => {
  const CONTROL = new Set(["canny-control", "pose-control"]);

  it("writes style LoRAs as tags with the recorded numbers, and puts the control LoRA in its field", () => {
    expect(placeRecipeLoras(recipeOf(ltxSingleLora), CONTROL)).toEqual({
      prompt: "A dancer on a rooftop <lora:film-look:0.875:0.25> <lora:soft-light:0.6>",
      controlLora: { name: "canny-control", strength: 0.9 },
      leftOver: [],
    });
  });

  it("reports the control LoRAs after the first", () => {
    const loras = [
      { name: "pose-control", strength: 1 },
      { name: "canny-control", strength: 0.5 },
    ];
    const recipe = recipeOf({ request: { prompt: "p", loras } });
    expect(placeRecipeLoras(recipe, CONTROL)).toEqual({
      prompt: "p",
      controlLora: { name: "pose-control", strength: 1 },
      leftOver: ["canny-control"],
    });
  });

  it("skips a name that could not stand in a tag", () => {
    const loras = [{ name: "a:b" }, { name: "x>y" }, { name: "" }, { name: "ok" }];
    expect(placeRecipeLoras(recipeOf({ request: { prompt: "", loras } }), CONTROL).prompt).toBe("<lora:ok:1>");
  });
});
