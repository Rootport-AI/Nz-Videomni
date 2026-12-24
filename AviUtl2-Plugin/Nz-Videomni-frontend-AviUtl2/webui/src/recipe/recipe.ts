/**
 * Reads the generation record embedded in an mp4 (the server's
 * `metadata.json`) into the values the Single and Chained screens take.
 *
 * The text comes from a file, so nothing in it is trusted: a field that is
 * missing or of the wrong type reads as `null`, and the screen puts its own
 * default there. Values come from `request`; only the seed comes from
 * `seed_used`, because the request's own may be "random". Ranges and grids are
 * the screens' business. Pure; no React.
 */
import type {
  ChainClip,
  ChainClipSourceAudio,
  CropOutput,
  EndSourceSpec,
  GenerateChainRequest,
  GenerateRequest,
  LatentAnchorSpec,
  LoraSpec,
  SourceVideoSpec,
} from "../api/types";
import type { ControlLoraSelection } from "../lora/controlLoras";
import {
  clampLoraAudioStrength,
  clampLoraStrength,
  isValidLoraName,
  LORA_STRENGTH_DEFAULT,
} from "../lora/loraTags";
import type { AttentionBackend, FastVaeChoice, VaeMode } from "../shell/accelerationSettings";
import type { NagSettings } from "../shell/nagSettings";
import { STAGE2_WINDOW_PRESETS } from "../shell/tokenBudget";
import type { Stage2Window } from "../shell/tokenBudget";

export type RecipeTarget = "single" | "chained";

/** The record's NAG / VSF values; the whole block is `null` when unused. */
export type RecipeNegative = { [K in Exclude<keyof NagSettings, "enabled">]: NagSettings[K] | null };

/** The recorded Settings that change the picture. `null` = not recorded, or a
 * choice this build does not know. */
export interface RecipeSettings {
  attentionBackend: AttentionBackend | null;
  vaeMode: VaeMode | null;
  fastVae: FastVaeChoice | null;
  sparkH3: boolean;
  sparkH3TopkPercent: number | null;
  sparkH3FullSteps: number | null;
}

export interface RecipeClip {
  prompt: string;
  numFrames: number | null;
  sourceAudioStrength: number | null;
}

export interface RecipeLatentAnchor {
  strength: number | null;
  rampEndFrame: number | null;
  start: number | null;
  end: number | null;
  capContrastPct: number | null;
  capColorPct: number | null;
}

/** How many different materials the video used. */
export interface RecipeMaterials {
  images: number;
  videos: number;
  audios: number;
}

export interface Recipe {
  target: RecipeTarget;
  baseModel: string | null;
  prompt: string;
  loras: LoraSpec[];
  width: number | null;
  height: number | null;
  /** `null` = no crop. */
  cropOutput: CropOutput | null;
  frameRate: number | null;
  seed: number | null;
  /** `null` when pi-H3 set the values itself: the screen goes back to its defaults. */
  sampling: { numInferenceSteps: number | null; shiftVideo: number | null; shiftAudio: number | null } | null;
  negative: RecipeNegative | null;
  settings: RecipeSettings;
  conditioningAttentionStrength: number | null;
  referenceVideoStrength: number | null;
  materials: RecipeMaterials;
  /** Single only. */
  numFrames: number | null;
  sourceAudioStrength: number | null;
  /** Chained only, down to `latentAnchor`. */
  clips: RecipeClip[];
  contextFrames: number | null;
  endSourceStrength: number | null;
  overlapFrames: number | null;
  overlapStrength: number | null;
  chunkedUpsample: boolean | null;
  stage2Window: Stage2Window | null;
  overlapPixelFrames: number | null;
  /** `null` = the correction was not used. */
  latentAnchor: RecipeLatentAnchor | null;
}

export type RecipeParseResult =
  | { ok: true; recipe: Recipe }
  /** `edit`: made on the Edit tab. `unreadable`: not a record of ours. */
  | { ok: false; reason: "unreadable" | "edit" };

/** An object from the file: its keys are known, the values are not. */
type Fields<T> = { readonly [K in keyof T]?: unknown };

type EditJobKey = "retake" | "outpaint" | "inpaint" | "alpha_gen";
const EDIT_JOB_KEYS: readonly EditJobKey[] = ["retake", "outpaint", "inpaint", "alpha_gen"];

type RecordedRequest = Fields<GenerateRequest & GenerateChainRequest & Record<EditJobKey, unknown>>;

function fieldsOf<T>(value: unknown): Fields<T> | null {
  return typeof value === "object" && value !== null && !Array.isArray(value) ? (value as Fields<T>) : null;
}

function listOf<T>(value: unknown): Fields<T>[] {
  if (!Array.isArray(value)) return [];
  return value.map((item) => fieldsOf<T>(item)).filter((item) => item !== null);
}

function num(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function text(value: unknown): string {
  return typeof value === "string" ? value : "";
}

function oneOf<T extends string>(value: unknown, choices: readonly T[]): T | null {
  return choices.find((choice) => choice === value) ?? null;
}

const MATERIAL_ID_KEYS = new Map<string, keyof RecipeMaterials>([
  ["image_id", "images"],
  ["video_id", "videos"],
  ["reference_video_id", "videos"],
  ["audio_id", "audios"],
]);
const REFERENCE_KINDS = new Map<string, keyof RecipeMaterials>([
  ["picture", "images"],
  ["video", "videos"],
  ["audio", "audios"],
]);

/** Counts the different material ids anywhere in the request. */
function countMaterials(request: unknown): RecipeMaterials {
  const ids = { images: new Set<string>(), videos: new Set<string>(), audios: new Set<string>() };
  const add = (kind: keyof RecipeMaterials | undefined, id: unknown) => {
    if (kind && typeof id === "string" && id !== "") ids[kind].add(id);
  };
  const pending: unknown[] = [request];
  while (pending.length > 0) {
    const value = pending.pop();
    if (typeof value !== "object" || value === null) continue;
    for (const [key, child] of Object.entries(value)) {
      add(MATERIAL_ID_KEYS.get(key), child);
      if (key === "references") {
        for (const item of listOf<{ kind: string; id: string }>(child)) add(REFERENCE_KINDS.get(text(item.kind)), item.id);
      }
      pending.push(child);
    }
  }
  return { images: ids.images.size, videos: ids.videos.size, audios: ids.audios.size };
}

function readLoras(value: unknown): LoraSpec[] {
  return listOf<LoraSpec>(value).flatMap((item): LoraSpec[] => {
    const name = text(item.name);
    // A name that cannot stand in a `<lora:…>` tag never came from this app.
    if (!isValidLoraName(name) || /[:<>]/.test(name)) return [];
    const audio = num(item.audio_strength);
    return [
      {
        name,
        strength: clampLoraStrength(num(item.strength) ?? LORA_STRENGTH_DEFAULT),
        ...(audio !== null ? { audio_strength: clampLoraAudioStrength(audio) } : {}),
      },
    ];
  });
}

function readCrop(value: unknown): CropOutput | null {
  const crop = fieldsOf<CropOutput>(value);
  const width = num(crop?.width);
  const height = num(crop?.height);
  return width !== null && height !== null ? { width, height } : null;
}

function readNegative(request: RecordedRequest): RecipeNegative | null {
  if (request.nag_enabled !== true) return null;
  return {
    text: typeof request.negative_prompt === "string" ? request.negative_prompt : null,
    scale: num(request.nag_scale),
    tau: num(request.nag_tau),
    alpha: num(request.nag_alpha),
    method: oneOf(request.neg_method, ["nag", "vsf"]),
    vsfScale: num(request.vsf_scale),
  };
}

function readSettings(request: RecordedRequest, piH3: unknown): RecipeSettings {
  const ratio = num(request.spark_h3_topk_ratio);
  const fastVae: FastVaeChoice | null =
    piH3 === "off"
      ? request.sol_vae === true
        ? "sol"
        : "off"
      : oneOf(piH3, ["4steps", "2steps", "v15_4steps", "v15_2steps"]);
  return {
    attentionBackend: oneOf(request.attention_backend, ["sdpa", "sage"]),
    vaeMode: oneOf(request.vae_mode ?? "default", ["default", "prune_vaed"]),
    fastVae,
    sparkH3: request.spark_h3 === true,
    sparkH3TopkPercent: ratio === null ? null : Math.round(ratio * 100),
    sparkH3FullSteps: num(request.spark_h3_full_steps),
  };
}

function readLatentAnchor(value: unknown): RecipeLatentAnchor | null {
  const anchor = fieldsOf<LatentAnchorSpec>(value);
  if (!anchor) return null;
  return {
    strength: num(anchor.strength),
    rampEndFrame: num(anchor.ramp_end_frame),
    start: num(anchor.anchor_start_frame),
    end: num(anchor.anchor_end_frame),
    capContrastPct: num(anchor.cap_contrast_pct),
    capColorPct: num(anchor.cap_color_pct),
  };
}

function readStage2Window(value: unknown): Stage2Window | null {
  return typeof value === "string" && Object.hasOwn(STAGE2_WINDOW_PRESETS, value) ? (value as Stage2Window) : null;
}

export function parseRecipe(comment: string): RecipeParseResult {
  let parsed: unknown;
  try {
    parsed = JSON.parse(comment);
  } catch {
    return { ok: false, reason: "unreadable" };
  }
  const record = fieldsOf<{ kind: string; request: unknown; seed_used: number; models: unknown }>(parsed);
  const request: RecordedRequest | null = fieldsOf(record?.request);
  if (!record || !request || typeof request.prompt !== "string") return { ok: false, reason: "unreadable" };
  if (EDIT_JOB_KEYS.some((key) => request[key] != null)) return { ok: false, reason: "edit" };

  const clips = listOf<ChainClip>(request.clips).map(
    (clip): RecipeClip => ({
      prompt: text(clip.prompt),
      numFrames: num(clip.num_frames),
      sourceAudioStrength: num(fieldsOf<ChainClipSourceAudio>(clip.source_audio)?.strength),
    }),
  );
  const isChain = record.kind === "chain";
  const [firstClip] = clips;
  if (isChain && !firstClip) return { ok: false, reason: "unreadable" };
  // Single's audio-to-video is submitted as a one-clip chain on an engine that
  // takes no source audio on `/generate`.
  const singleA2v = isChain && clips.length === 1 && request.source_audio != null;
  const target: RecipeTarget = isChain && !singleA2v ? "chained" : "single";
  const ownPrompt = target === "single" ? (firstClip?.prompt ?? "") : "";
  const piH3 = request.pi_h3 ?? "off";
  const models = fieldsOf<{ base_model: string }>(record.models);

  return {
    ok: true,
    recipe: {
      target,
      baseModel: typeof models?.base_model === "string" ? models.base_model : null,
      prompt: [request.prompt, ownPrompt].filter((part) => part !== "").join(" "),
      loras: readLoras(request.loras),
      width: num(request.width),
      height: num(request.height),
      cropOutput: readCrop(request.crop_output),
      frameRate: num(request.frame_rate),
      seed: num(record.seed_used),
      sampling:
        piH3 === "off"
          ? {
              numInferenceSteps: num(request.num_inference_steps),
              shiftVideo: num(request.shift_video),
              shiftAudio: num(request.shift_audio),
            }
          : null,
      negative: readNegative(request),
      settings: readSettings(request, piH3),
      conditioningAttentionStrength: num(request.conditioning_attention_strength),
      referenceVideoStrength: num(request.reference_video_strength),
      materials: countMaterials(request),
      numFrames: isChain ? (firstClip?.numFrames ?? null) : num(request.num_frames),
      sourceAudioStrength: num(fieldsOf<{ strength: number }>(request.source_audio)?.strength),
      clips: target === "chained" ? clips : [],
      contextFrames: num(fieldsOf<SourceVideoSpec>(request.source_video)?.context_frames),
      endSourceStrength: num(fieldsOf<EndSourceSpec>(request.end_source)?.strength),
      overlapFrames: num(request.overlap_frames),
      overlapStrength: num(request.overlap_strength),
      chunkedUpsample: typeof request.chunked_upsample === "boolean" ? request.chunked_upsample : null,
      stage2Window: readStage2Window(request.stage2_window),
      overlapPixelFrames: num(request.overlap_pixel_frames),
      latentAnchor: readLatentAnchor(request.latent_anchor),
    },
  };
}

/** A recipe with its LoRAs placed, as the screens take it. */
export interface RecipeLoad {
  recipe: Recipe;
  controlLora: ControlLoraSelection | null;
}

export interface PlacedLoras {
  /** The shared prompt: the recorded text, then one tag per style LoRA. */
  prompt: string;
  /** The first control LoRA — the panels hold one. */
  controlLora: ControlLoraSelection | null;
  /** The other control LoRAs, which have nowhere to go. */
  leftOver: string[];
}

export function placeRecipeLoras(recipe: Recipe, controlLoraNames: ReadonlySet<string>): PlacedLoras {
  const control = recipe.loras.filter((lora) => controlLoraNames.has(lora.name));
  const [first, ...rest] = control;
  // The numbers are written as recorded; `formatLoraTag` rounds them.
  const tags = recipe.loras
    .filter((lora) => !controlLoraNames.has(lora.name))
    .map(({ name, strength, audio_strength }) =>
      audio_strength === undefined ? `<lora:${name}:${strength}>` : `<lora:${name}:${strength}:${audio_strength}>`,
    );
  return {
    prompt: [...(recipe.prompt === "" ? [] : [recipe.prompt]), ...tags].join(" "),
    controlLora: first ? { name: first.name, strength: first.strength } : null,
    leftOver: rest.map((lora) => lora.name),
  };
}
