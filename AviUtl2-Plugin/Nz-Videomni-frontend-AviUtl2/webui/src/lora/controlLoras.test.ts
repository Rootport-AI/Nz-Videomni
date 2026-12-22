import { describe, expect, it } from "vitest";
import type { AppConfig, LoraEntry } from "../api/types";
import type { LorasState } from "../modes/inventory/useLoras";
import { combineLoras, OUTPAINT_LORA_NAME, resolveControlLoraNames, selectableControlLoraNames } from "./controlLoras";

const IC_LORAS_MODEL: AppConfig["model"] = {
  ic_loras: {
    "canny-control": { path: "mock/canny.safetensors", preprocess: "canny" },
    "pose-control": { path: "mock/pose.safetensors", preprocess: "dwpose" },
  },
};

/** Only `model` is ever read by this module — the rest of `AppConfig` is
 * irrelevant to these tests, so this stub only needs to satisfy the type,
 * not represent a fully-populated config. */
function configWith(model: AppConfig["model"]): AppConfig {
  return { model } as AppConfig;
}

const LORAS_READY: LorasState = {
  status: "ready",
  loras: [
    { name: "Pixar_Toon", kind: "style", has_thumbnail: true, exists: true, source: "scan" },
    { name: "canny-control", kind: "control", has_thumbnail: true, exists: true, source: "config" },
    { name: "pose-control", kind: "control", has_thumbnail: false, exists: true, source: "config" },
  ] satisfies LoraEntry[],
};

describe("resolveControlLoraNames", () => {
  it("uses GET /loras' kind===\"control\" entries when the loras state is ready, excluding style entries", () => {
    const names = resolveControlLoraNames(configWith(IC_LORAS_MODEL), LORAS_READY);
    expect(names).toEqual(new Set(["canny-control", "pose-control"]));
  });

  it("falls back to config.model.ic_loras' keys while loading", () => {
    const names = resolveControlLoraNames(configWith(IC_LORAS_MODEL), { status: "loading" });
    expect(names).toEqual(new Set(["canny-control", "pose-control"]));
  });
});

describe("selectableControlLoraNames", () => {
  it("removes in-outpainting from an otherwise-untouched set", () => {
    const names = new Set(["canny-control", OUTPAINT_LORA_NAME, "pose-control"]);
    expect(selectableControlLoraNames(names)).toEqual(new Set(["canny-control", "pose-control"]));
  });
});

describe("combineLoras (Gradio-faithful merge, mirrors _combine_generate_loras)", () => {
  it("dedupes by name, keeping the FIRST occurrence's position but the LAST occurrence's strength", () => {
    // The control LoRA and a prompt tag happen to share a name — position 0
    // (the control slot) is kept, but the prompt tag's strength wins.
    const result = combineLoras({ name: "Shared", strength: 0.3 }, [
      { name: "Other", strength: 1.0 },
      { name: "Shared", strength: 0.9 },
    ]);
    expect(result).toEqual([
      { name: "Shared", strength: 0.9 },
      { name: "Other", strength: 1.0 },
    ]);
  });

  it("passes audio_strength through untouched — no field projection strips it", () => {
    const promptLoras = [{ name: "X", strength: 0.8, audio_strength: 0.3 }];
    expect(combineLoras(null, promptLoras)).toEqual([{ name: "X", strength: 0.8, audio_strength: 0.3 }]);
  });
});
