import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { LoraEntry, StatusResponse } from "../api/types";
import { en } from "../i18n/strings";
import { settingsRowsHiddenFor } from "../shell/featureScope";
import { DEFAULT_NEGATIVE_PROMPT, NAG_SCALE_DEFAULT } from "../shell/nagSettings";
import { useAccelerationSettings } from "../shell/useAccelerationSettings";
import { useDynamicPromptsSettings } from "../shell/useDynamicPromptsSettings";
import { useNagSettings } from "../shell/useNagSettings";
import {
  publishChainDirty,
  publishSingleHasMaterial,
  resetProvisionalReservation,
} from "../timeline/provisionalReservation";
import h3Single from "./__fixtures__/h3-single.json";
import h3SinglePiH3 from "./__fixtures__/h3-single-pih3.json";
import ltxChained from "./__fixtures__/ltx-chained.json";
import ltxSingleA2v from "./__fixtures__/ltx-single-a2v.json";
import ltxSingleLora from "./__fixtures__/ltx-single-lora.json";
import ltxSingleT2v from "./__fixtures__/ltx-single-t2v.json";
import { parseRecipe } from "./recipe";
import { useRecipeLoad } from "./useRecipeLoad";
import type { ConfirmTexts, UseRecipeLoadDeps } from "./useRecipeLoad";

const OPTIONS = [
  { id: "A", displayName: "Model A", missing: [] },
  { id: "B", displayName: "Model B", missing: [] },
] as unknown as UseRecipeLoadDeps["baseModels"]["options"];
const loraEntries = (...names: string[]) => names.map((name) => ({ name })) as unknown as LoraEntry[];
const statusWith = (body: object) => body as unknown as StatusResponse;

/** The record as made on `baseModel`, with `request` fields laid over it. */
const recordOf = (record: { request: object }, request: object = {}, baseModel: string | null = "A") =>
  JSON.stringify({ ...record, models: { base_model: baseModel }, request: { ...record.request, ...request } });

/** The hook on the real settings hooks; `answers` are given in order. */
function setup(overrides: Partial<UseRecipeLoadDeps> = {}, answers: boolean[] = []) {
  const asked: ConfirmTexts[] = [];
  const spies = { setPrompt: vi.fn(), deliver: vi.fn(), showNote: vi.fn() };
  const confirmDialog = vi.fn(async (texts: ConfirmTexts) => {
    asked.push(texts);
    return answers.shift() ?? false;
  });
  const { result, rerender } = renderHook(
    (changed: Partial<UseRecipeLoadDeps>) => {
      const accelerationControls = useAccelerationSettings();
      const nagControls = useNagSettings();
      const dynamicPromptsControls = useDynamicPromptsSettings();
      const loader = useRecipeLoad({
        strings: en,
        baseModels: { options: OPTIONS, current: "A", active: "A" },
        prompt: "",
        nagControls,
        nagMethodUnavailable: false,
        accelerationControls,
        status: null,
        settingsRowsHidden: settingsRowsHiddenFor([]),
        dynamicPromptsControls,
        controlLora: null,
        controlLoraNames: new Set(["canny-control"]),
        lorasState: { status: "ready", loras: loraEntries("canny-control", "film-look", "soft-light") },
        confirmDialog,
        isConfirmOpen: () => false,
        ...spies,
        ...overrides,
        ...changed,
      });
      return { loader, accelerationControls, nagControls, dynamicPromptsControls };
    },
    { initialProps: {} },
  );
  const load = async (comment: string) => {
    const parsed = parseRecipe(comment);
    if (!parsed.ok) throw new Error(parsed.reason);
    await act(async () => {
      result.current.loader.load(parsed.recipe);
      await Promise.resolve();
    });
  };
  return { result, rerender, load, asked, confirmDialog, ...spies };
}

const OVERWRITE = en.dialogs.recipeOverwrite;
/** A record that needs no Settings change from the defaults. */
const PLAIN = recordOf(ltxSingleA2v);

beforeEach(() => {
  window.localStorage.clear();
  resetProvisionalReservation();
});
afterEach(() => {
  window.localStorage.clear();
});

describe("useRecipeLoad: whether a record can be loaded", () => {
  const t = en.toolbox.mp4info.loadProblem;
  const models = (current: string, active = current) => ({ baseModels: { options: OPTIONS, current, active } });

  it.each([
    ["the same base model", recordOf(ltxSingleT2v), models("A"), null],
    ["another base model", recordOf(ltxSingleT2v, {}, "B"), models("A"), t.differentBaseModel("Model B")],
    ["a base model this server does not list", recordOf(ltxSingleT2v, {}, "C"), models("A"), t.differentBaseModel("C")],
    ["no recorded base model", recordOf(ltxSingleT2v, {}, null), models("A"), t.baseModelNotRecorded],
    ["before the first model list", recordOf(ltxSingleT2v, {}, "B"), models(""), t.checking],
    ["while switching", recordOf(ltxSingleT2v), models("B", "A"), t.checking],
    ["a video made on the Edit tab", recordOf(ltxSingleT2v, { outpaint: {} }), models("A"), t.edit],
    ["another program's record", "{}", models("A"), t.unreadable],
  ])("%s", (_name, comment, overrides, expected) => {
    const { result } = setup(overrides);
    expect(result.current.loader.problem(parseRecipe(comment))).toBe(expected);
  });

  it("is judged again after the answer: a base model switched meanwhile stops the load", async () => {
    let answerYes = () => {};
    const { rerender, load, setPrompt, deliver, showNote } = setup({
      prompt: "mine",
      confirmDialog: () => new Promise((resolve) => (answerYes = () => resolve(true))),
    });
    await load(PLAIN);
    rerender(models("B"));
    await act(async () => answerYes());

    expect(setPrompt).not.toHaveBeenCalled();
    expect(deliver).not.toHaveBeenCalled();
    expect(showNote).toHaveBeenCalledExactlyOnceWith("warning", t.differentBaseModel("Model A"));
  });
});

describe("useRecipeLoad: the overwrite question", () => {
  type Hook = ReturnType<typeof setup>["result"]["current"];
  const withNegative = recordOf(ltxSingleT2v, { attention_backend: "sage", vae_mode: "default" });

  it.each<[string, string, Partial<UseRecipeLoadDeps>, (hook: Hook) => void, boolean]>([
    ["nothing entered", PLAIN, {}, () => {}, false],
    ["a prompt", PLAIN, { prompt: "mine" }, () => {}, true],
    ["a material on Single", PLAIN, {}, () => publishSingleHasMaterial(true), true],
    ["a control LoRA on Single", PLAIN, { controlLora: { name: "canny-control", strength: 1 } }, () => {}, true],
    ["edits on Chained, loading into Chained", recordOf(ltxChained), {}, () => publishChainDirty(true), true],
    ["edits on Chained, loading into Single", PLAIN, {}, () => publishChainDirty(true), false],
    ["NAG / VSF on", PLAIN, {}, (hook) => hook.nagControls.setEnabled(true), true],
    ["an own negative prompt that is replaced", withNegative, {}, (hook) => hook.nagControls.setText("mine"), true],
    ["an own negative prompt that stays", PLAIN, {}, (hook) => hook.nagControls.setText("mine"), false],
    ["the recorded negative prompt", withNegative, {}, (hook) => hook.nagControls.setText("blurry, washed out"), false],
  ])("%s", async (_name, comment, overrides, enter, expected) => {
    const { result, load, asked, deliver } = setup(overrides);
    act(() => enter(result.current));
    await load(comment);
    expect(asked.map(({ title }) => title)).toEqual(expected ? [OVERWRITE.title] : []);
    expect(deliver).toHaveBeenCalledTimes(expected ? 0 : 1);
  });
});

describe("useRecipeLoad: the Settings question", () => {
  const DIFFERENT = recordOf(ltxSingleT2v);

  it("'yes' changes what differs, and only that", async () => {
    const { result, load, asked, deliver } = setup({}, [true]);
    act(() => result.current.accelerationControls.setKeepResident(false));
    const before = result.current.accelerationControls.acceleration;
    await load(DIFFERENT);
    expect(asked).toHaveLength(1);
    expect(asked[0]!.body.split("\n")).toEqual([
      en.dialogs.recipeSettings.intro,
      "Attention: sage attention → sdpa",
      "VAE (video decode): Default → PrunaVAED",
      en.dialogs.recipeSettings.outro,
    ]);
    expect(result.current.accelerationControls.acceleration).toEqual({
      ...before,
      attentionBackend: "sdpa",
      vaeMode: "prune_vaed",
    });
    expect(deliver).toHaveBeenCalledOnce();
  });

  it("'no' leaves them and still loads the rest", async () => {
    const { result, load, setPrompt, deliver } = setup({}, [false]);
    const before = result.current.accelerationControls.acceleration;
    await load(DIFFERENT);
    expect(result.current.accelerationControls.acceleration).toEqual(before);
    expect(setPrompt).toHaveBeenCalledWith("A blue lighthouse at dusk");
    expect(deliver).toHaveBeenCalledOnce();
  });

  it("another question taking its place is not a 'no': nothing is loaded", async () => {
    const { load, setPrompt, deliver, showNote } = setup({ isConfirmOpen: () => true }, [false]);
    await load(DIFFERENT);
    expect(setPrompt).not.toHaveBeenCalled();
    expect(deliver).not.toHaveBeenCalled();
    expect(showNote).not.toHaveBeenCalled();
  });

  it("asks about Spark-H3's two numbers only for a video that used it", async () => {
    const used = setup();
    await used.load(recordOf(h3Single));
    expect(used.asked[0]!.body.split("\n").slice(1, -1)).toEqual([
      "Fast VAE: Off → Sol",
      "Spark-H3: Off → On",
      "Full-attention ratio: 20% → 29%",
      "Full-attention steps: 2 → 4",
    ]);
    const unused = setup();
    await unused.load(recordOf(h3Single, { sol_vae: false, spark_h3: false }));
    expect(unused.asked).toEqual([]);
  });

  it("does not ask about a row this base model does not have", async () => {
    const { load, asked } = setup({ settingsRowsHidden: settingsRowsHiddenFor(["prune_vaed", "pi_h3", "sol_vae", "spark_h3"]) });
    await load(recordOf(h3Single, { vae_mode: "prune_vaed" }));
    expect(asked).toEqual([]);
  });

  it("reports what this environment cannot use instead of asking", async () => {
    const status = statusWith({
      acceleration: { sage_available: false, spark_h3_available: false },
      pi_h3: { available: { v15_4steps: false } },
    });
    const { load, asked, showNote } = setup({ status });
    await load(recordOf(h3SinglePiH3, { spark_h3: true }));
    expect(asked).toEqual([]);
    expect(showNote).toHaveBeenCalledExactlyOnceWith(
      "info",
      "Loaded the generation conditions. Settings this environment cannot use: " +
        "Attention: sage attention, Fast VAE: pi-H3(v1.5) 4s, Spark-H3: On.",
    );
  });

  it.each([
    ["on, and the loaded text would be expanded again", true, "a {red|blue} car", ["Dynamic Prompts: On → Off"]],
    ["on, and plain text", true, "a red car", []],
    ["off", false, "a {red|blue} car", []],
  ])("Dynamic Prompts %s", async (_name, enabled, prompt, expected) => {
    const { result, load, asked } = setup({}, [true]);
    act(() => result.current.dynamicPromptsControls.setEnabled(enabled));
    await load(recordOf(ltxSingleA2v, { prompt }));
    expect(asked.flatMap(({ body }) => body.split("\n").slice(1, -1))).toEqual(expected);
    expect(result.current.dynamicPromptsControls.dynamicPrompts.enabled).toBe(enabled && expected.length === 0);
  });
});

describe("useRecipeLoad: what it sets itself", () => {
  it("takes over the recorded NAG / VSF values, and turns it off for a video without", async () => {
    const { result, load } = setup({}, [true, true]);
    await load(recordOf(ltxSingleT2v));
    expect(result.current.nagControls.nag).toEqual({
      enabled: true,
      text: "blurry, washed out",
      scale: 9,
      tau: 3.5,
      alpha: 0.4,
      method: "vsf",
      vsfScale: 2.5,
    });
    await load(PLAIN);
    expect(result.current.nagControls.nag).toMatchObject({ enabled: false, text: "blurry, washed out" });
  });

  it("fills what the record lacks with the defaults and clamps what is out of range", async () => {
    const { result, load } = setup({ nagMethodUnavailable: true });
    await load(recordOf(ltxSingleA2v, { nag_enabled: true, negative_prompt: 3, nag_scale: "x", nag_alpha: 99, neg_method: "nag" }));
    const { nag } = result.current.nagControls;
    expect(nag).toMatchObject({ enabled: true, text: DEFAULT_NEGATIVE_PROMPT, scale: NAG_SCALE_DEFAULT, method: "vsf" });
    expect(nag.alpha).toBeLessThanOrEqual(1);
  });

  it("names the LoRAs that are missing and the control LoRAs that do not fit", async () => {
    const { load, deliver, showNote } = setup({
      controlLoraNames: new Set(["canny-control", "pose-control"]),
      lorasState: { status: "ready", loras: loraEntries("canny-control", "pose-control", "film-look") },
    });
    const loras = [...ltxSingleLora.request.loras, { name: "pose-control", strength: 1 }];
    await load(recordOf(ltxSingleLora, { loras }));
    expect(deliver.mock.lastCall![0].controlLora).toEqual({ name: "canny-control", strength: 0.9 });
    expect(showNote).toHaveBeenCalledExactlyOnceWith(
      "info",
      "Loaded the generation conditions. This video uses materials (videos: 1). Attach them again. " +
        "LoRAs you do not have: soft-light. Only one control LoRA fits; left out: pose-control.",
    );
  });

  it("says only that it loaded when there is nothing to tell", async () => {
    const { load, showNote } = setup();
    await load(recordOf(ltxSingleA2v, { source_audio: null }));
    expect(showNote).toHaveBeenCalledExactlyOnceWith("info", "Loaded the generation conditions.");
  });
});
