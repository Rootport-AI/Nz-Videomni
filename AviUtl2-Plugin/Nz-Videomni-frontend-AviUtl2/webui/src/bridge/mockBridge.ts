import {
  BridgeError,
  TIMELINE_MASK_PROGRESS_EVENT,
  TIMELINE_TRACK_PROGRESS_EVENT,
  type BridgeMethod,
  type NativeBridge,
  type ParamsOf,
  type ResultOf,
  type TimelineMaskProgressData,
  type TimelineTrackProgressData,
} from "./types";
import type { BaseModelConstraints } from "../api/types";

/** Default `getEditInfo` payload, matching the values noted in the M1 spec. */
const DEFAULT_EDIT_INFO: ResultOf<"getEditInfo"> = {
  width: 1920,
  height: 1080,
  rate: 30,
  scale: 1,
  sampleRate: 44100,
  frame: 120,
  // Native always sends these three (BRIDGE_CONTRACT.md §9): current layer,
  // project max frame, project max layer. Fixture-only values; no dev/test
  // consumer reads them yet.
  layer: 1,
  frameMax: 300,
  layerMax: 100,
};

/** Fixture mirroring `AppConfig.model_dump()` as documented in
 * Docs/API_REFERENCE.md §3.2 / §5.1. Only the parts the WebUI actually reads
 * (generation_presets/defaults/limits/upload) need to be realistic; the rest
 * is included for shape-fidelity but ignored by the client.
 *
 * Exported (B-1, 2026-08-12 adversarial review) solely so
 * `mockBridge.test.ts` can assert `limits` stays in parity with
 * `modes/single/defaultConfig.ts`'s `FALLBACK_APP_CONFIG.limits` — the two
 * are independently hand-maintained fixtures for the same real `/config`
 * contract ("mocks walk the real contract path" lesson), and this file's own
 * `limits` had silently drifted behind the real backend's
 * `chain_comfort_token_budget` key once before being caught. */
export const MOCK_CONFIG_BODY = {
  server: { host: "127.0.0.1", port: 18620, allow_all_cors: false, api_key: null },
  model: {
    backend: "mock",
    pipeline_type: "distilled",
    // N2: control IC-LoRAs for Create's dropdown (`GenerationForm.tsx`) —
    // full `{path, preprocess}` entries plus one legacy bare-path-shaped
    // entry (`deblur`), so dev/mock exercises both shapes
    // `AppConfig.model.ic_loras` accepts.
    ic_loras: {
      "canny-control": { path: "mock/canny.safetensors", preprocess: "canny" },
      "pose-control": { path: "mock/pose.safetensors", preprocess: "dwpose" },
      "depth-control": { path: "mock/depth.safetensors", preprocess: "depth" },
      "deblur": "mock/deblur.safetensors",
      // Docs/PENDING_TASKS_CLOSED.md §3-70 (filed as §1-13 at the time)
      // Outpainting: the Edit tab's pinned adapter (`lora/controlLoras.ts`'s
      // `OUTPAINT_LORA_NAME`). Must be present for `useOutpaintForm`'s
      // `hasOutpaintLora` gate to clear in dev/mock/tests.
      "in-outpainting": "mock/in-outpainting.safetensors",
    },
  },
  generation_presets: {
    smoke_test: { width: 384, height: 256, crop_output: null, num_frames: 17 },
    minimal: { width: 512, height: 320, crop_output: null, num_frames: 481 },
    small: {
      width: 960,
      height: 576,
      crop_output: { width: 960, height: 540 },
      num_frames: 481,
    },
    standard_720p: {
      width: 1280,
      height: 768,
      crop_output: { width: 1280, height: 720 },
      num_frames: 345,
    },
    FHD_1080p: {
      width: 1920,
      height: 1088,
      crop_output: { width: 1920, height: 1080 },
      num_frames: 161,
    },
    WQHD_1440p: {
      width: 2560,
      height: 1472,
      crop_output: { width: 2560, height: 1440 },
      num_frames: 81,
    },
  },
  generation_defaults: {
    width: 1280,
    height: 768,
    crop_output: null,
    num_frames: 345,
    frame_rate: 24.0,
    num_inference_steps: 8,
    guidance_scale: 1.0,
    seed: -1,
    pipeline: "distilled",
    conditioning_images: [],
  },
  upload: {
    dir: "./uploads",
    max_image_size_mb: 20,
    allowed_image_extensions: [".png", ".jpg", ".jpeg", ".webp"],
    normalize_to_png: true,
    max_video_size_mb: 200,
    allowed_video_extensions: [".mp4", ".mov", ".webm", ".mkv"],
    max_audio_size_mb: 200,
    allowed_audio_extensions: [".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".mp4", ".mov", ".webm", ".mkv"],
  },
  limits: {
    max_width: 1920,
    max_height: 1088,
    max_num_frames: 481,
    max_conditioning_images: 10,
    phase1_max_concurrent_jobs: 1,
    low_vram_disabled_required: false,
    // 2026-08-31 再測定・判定規則v3・LTX 2.3 既定構成（正本は
    // `Nz-Videomni/config.yaml` の `limits.spill_free_frames`）。
    spill_free_frames: { "512x320": 481, "960x576": 481, "1280x768": 273, "1920x1088": 161, "2560x1472": 81 },
    v2v_context_frames_default: 73,
    v2v_context_frames_min: 25,
    v2v_context_frames_max: 145,
    retake_window_min_frames: 73,
    retake_window_max_frames: 169,
    end_context_frames_default: 72,
    end_context_frames_min: 8,
    end_context_frames_max: 136,
    chain_comfort_token_budget: 40000,
    single_comfort_token_budget: 44880,
    // 快適上限マーカーの配信テーブル（2026-08-31）。`FALLBACK_APP_CONFIG.limits`
    // (`modes/single/defaultConfig.ts`) と**同内容**であること —— 下のパリティ
    // テストは片方向包含（fallback の全鍵がここにある）しか見ないので、中身の
    // ズレはテストでは捕まらない（写しの一致は `mockBridge.test.ts` の別テストが
    // 見る）。正本はバックエンドのマニフェストの `comfort`（§1-31）。`ltx` の
    // 4bit と Q6_K に既定構成の行が無いのは意図で、8bit 行は種別だけで一致する
    // （理由は defaultConfig.ts 側のコメント）。`outpaint_budget`（§3-135）の
    // 位置づけと、BE↔FE の数値一致が自動突き合わせされない件も同じコメント。
    // 形はサーバの `model_dump()` と同じではない：`null` の鍵（`outpaint_budget`・
    // `single_rows_budget`）は書かずに省く。`h3`（§1-119）は `rows` を持たず
    // 行数の線 `single_rows_budget` だけを持つ。
    comfort_budgets: {
      ltx: {
        spatial_factor: 32,
        temporal_factor: 8,
        rows: [
          {
            requires: {
              weight_class: "4bit",
              attention_backend: "sage",
              block_swap_prefetch: true,
              keep_resident: true,
              fused_gguf_dequant_kernel: true,
              vae_mode: "prune_vaed",
            },
            single_budget: 42840,
            chain_budget: 42240,
          },
          { requires: { weight_class: "8bit" }, single_budget: 32640, chain_budget: 32384 },
          {
            requires: {
              weight_class: "q6k",
              attention_backend: "sage",
              block_swap_prefetch: true,
              keep_resident: true,
              fused_gguf_dequant_kernel: true,
              vae_mode: "prune_vaed",
            },
            single_budget: 43200,
            chain_budget: 40832,
          },
        ],
        outpaint_budget: 42240,
      },
      ltx25: {
        spatial_factor: 32,
        temporal_factor: 8,
        rows: [
          // `alpha_gen_budget`（Alpha Gen 第 1 弾・暫定値）は単発の線のちょうど半分。
          // 正本はバックエンドの `Docs/COMFORT_LIMIT_TABLE.md` §9.5。
          { requires: { weight_class: "4bit" }, single_budget: 46920, chain_budget: 46376, alpha_gen_budget: 23460 },
          { requires: { weight_class: "8bit" }, single_budget: 38760, chain_budget: 39424, alpha_gen_budget: 19380 },
          { requires: { weight_class: "q6k" }, single_budget: 43344, chain_budget: 43648, alpha_gen_budget: 21672 },
        ],
        outpaint_budget: 46080,
      },
      // §1-286 / §1-291: the w4a8 and bf16_blocks weights take lower rows
      // lines; int8/fp8 fall back to `single_rows_budget`
      // (`Docs/COMFORT_LIMIT_TABLE.md` §21・§22).
      h3: {
        spatial_factor: 32,
        temporal_factor: 8,
        rows: [],
        single_rows_budget: 219516,
        single_rows_budget_by_quant_class: { w4a8: 203092, bf16_blocks: 168234 },
      },
    },
  },
  output: { dir: "./outputs", format: "mp4", save_metadata_json: true, keep_raw_frames: false },
};

/** Fixture for `GET /loras` (Docs/API_REFERENCE.md §3.6). Deliberately mixes
 * `has_thumbnail: true/false` across both kinds so the Library screen's
 * thumbnail-vs-placeholder fallback path is exercised in dev/tests without
 * needing a real image behind the (never actually fetched, in this mock)
 * thumbnail URL — the `true` entries below rely on their `<img>`'s
 * `onError` handler to fall back, exactly as it would for a genuinely
 * missing file.
 *
 * The `control` rows mirror `MOCK_CONFIG_BODY.model.ic_loras` ONE-FOR-ONE on
 * purpose: `lora/controlLoras.ts`'s `resolveControlLoraNames` reads this list
 * once `/loras` has landed but falls back to the `/config` keys before then, so
 * a row missing here would make the Create dropdown silently SHRINK the moment
 * `/loras` resolved. Keep the two lists in step whenever either gains an
 * adapter (`depth-control`/`deblur` were added on 2026-08-04 for exactly this
 * reason — see ledger §4-8(A)).
 *
 * 台帳 §1-104: every row carries `supported`; `LTX-2.3-Henshin` is the one
 * `supported: false` row (with a reason), so the Library's 非対応 badge and
 * Create's yellow note have something to show in dev/tests. */
const MOCK_LORAS: Array<{
  name: string;
  kind: "style" | "control";
  has_thumbnail: boolean;
  exists: boolean;
  source: string;
  supported: boolean;
  unsupported_reason: string | null;
}> = [
  { name: "Pixar_Toon", kind: "style", has_thumbnail: true, exists: true, source: "scan", supported: true, unsupported_reason: null },
  // A fixture: marked unsupported for EVERY mock base model (the list is
  // shared), not a claim about the real file on LTX.
  {
    name: "LTX-2.3-Henshin",
    kind: "style",
    has_thumbnail: false,
    exists: true,
    source: "scan",
    supported: false,
    unsupported_reason: "keys outside the engine's LoRA targets (e.g. adaLN_modulation)",
  },
  { name: "canny-control", kind: "control", has_thumbnail: true, exists: true, source: "config", supported: true, unsupported_reason: null },
  { name: "pose-control", kind: "control", has_thumbnail: false, exists: true, source: "config", supported: true, unsupported_reason: null },
  { name: "depth-control", kind: "control", has_thumbnail: false, exists: true, source: "config", supported: true, unsupported_reason: null },
  { name: "deblur", kind: "control", has_thumbnail: false, exists: true, source: "config", supported: true, unsupported_reason: null },
  // Docs/PENDING_TASKS_CLOSED.md §3-70 (filed as §1-13 at the time) Outpainting:
  // see the matching `ic_loras` entry above for why this
  // one must stay in step too. Deliberately EXCLUDED from Create/Chain's own
  // dropdown by `lora/controlLoras.ts`'s `UI_HIDDEN_CONTROL_LORA_NAMES` — see
  // `AppShell.controlLora.test.tsx`'s "lists every control adapter" test,
  // which pins the dropdown's set to the four names ABOVE this one on purpose.
  { name: "in-outpainting", kind: "control", has_thumbnail: false, exists: true, source: "config", supported: true, unsupported_reason: null },
];

/** Model management (S1) fixed category order, mirroring
 * `services/model_registry.py:69-97` `CATEGORIES`. */
const MOCK_MODEL_CATEGORIES = ["transformer", "text_encoder", "video_vae", "audio"] as const;
type MockModelCategory = (typeof MOCK_MODEL_CATEGORIES)[number];

interface MockModelEntryFixture {
  name: string;
  path: string;
  is_default: boolean;
  exists: boolean;
  source: "config" | "scan";
}

/** Fixture for `GET /models` (Docs/API_REFERENCE.md §3.5): each category gets
 * the always-present `"default"` entry plus one realistic alternate. The
 * `text_encoder` alternate has `exists: false` on purpose — it exercises the
 * "registered but the file is gone" (`MODEL_FILE_MISSING`) path and the
 * ModelsPanel's "(file missing)" annotation without needing a real missing
 * file on disk. */
const MOCK_MODEL_ENTRIES: Record<MockModelCategory, MockModelEntryFixture[]> = {
  transformer: [
    {
      name: "default",
      path: "models/LTX23/Weights/LTX-2.3-22B-distilled-1.1-Q4_K_M.gguf",
      is_default: true,
      exists: true,
      source: "config",
    },
    {
      name: "Sulphur-2-base-distil-Q4_K_M",
      path: "models/LTX23/Weights/Sulphur-2-base-distil-Q4_K_M.gguf",
      is_default: false,
      exists: true,
      source: "scan",
    },
  ],
  text_encoder: [
    {
      name: "default",
      path: "models/LTX23/TextEncoder/gemma-3-12b-it-Q4_K_M.gguf",
      is_default: true,
      exists: true,
      source: "config",
    },
    {
      name: "gemma-3-12b-it-Q8_0",
      path: "models/LTX23/TextEncoder/gemma-3-12b-it-Q8_0.gguf",
      is_default: false,
      exists: false,
      source: "scan",
    },
  ],
  video_vae: [
    {
      name: "default",
      path: "models/LTX23/VAE/LTX23_video_vae_bf16.safetensors",
      is_default: true,
      exists: true,
      source: "config",
    },
    {
      name: "LTX23_video_vae_fp16",
      path: "models/LTX23/VAE/LTX23_video_vae_fp16.safetensors",
      is_default: false,
      exists: true,
      source: "scan",
    },
  ],
  audio: [
    {
      name: "default",
      path: "models/LTX23/VAE/LTX23_audio_vae_bf16.safetensors",
      is_default: true,
      exists: true,
      source: "config",
    },
    {
      name: "LTX23_audio_vae_fp16",
      path: "models/LTX23/VAE/LTX23_audio_vae_fp16.safetensors",
      is_default: false,
      exists: true,
      source: "scan",
    },
  ],
};

/** Multi-engine (§3-97): the BASE MODELS this fixture server declares, in the
 * order `GET /models` returns them. Every one loads. `LTX23` is always fully
 * on disk; how much of each other one is on disk is its own knob
 * ({@link MockBridgeOptions.ltx25Install}, {@link MockBridgeOptions.h3Install}),
 * which is what lets the header dropdown's install guidance and the server's
 * missing-file refusal be exercised without a real download. */
const MOCK_BASE_MODELS = [
  { id: "LTX23", display_name: "LTX 2.3", engine_family: "ltx" },
  { id: "LTX25", display_name: "LTX 2.5", engine_family: "ltx25" },
  // A base model whose numeric rules differ from LTX's
  // (`MOCK_CONSTRAINTS_BY_FAMILY.h3`). Its profile in
  // `MOCK_CONFIG_BODY.limits.comfort_budgets` carries no rows, only the
  // sequence-rows line `single_rows_budget`, exactly like the real server
  // (ledger §1-119), so the comfort marker follows the composition.
  { id: "MiniMaxH3", display_name: "MiniMax H3", engine_family: "h3" },
] as const;

/** LTX 2.3 and 2.5 share one rule table (`services/engines/ltx/request_rules.py`),
 * so one constant. */
const MOCK_LTX_CONSTRAINTS: BaseModelConstraints = {
  num_frames: { step: 8, offset: 1, min: 9, max: 481 },
  dimension_multiple: 64,
  frame_rate: { min: 1, max: 60 },
  sampling: null,
  keyframes: { step: 8, offset: 1 },
  prompt_token_limit: 1024,
};

/** `base_models[].constraints` per ENGINE FAMILY, as the real `GET /models`
 * publishes them (built server-side from each engine adapter's rule table).
 * The fixture's `handleGenerate` validates against the ACTIVE base model's
 * entry, so a request that breaks its grid earns the same 422 a real server
 * gives. */
const MOCK_CONSTRAINTS_BY_FAMILY: Record<string, BaseModelConstraints> = {
  ltx: MOCK_LTX_CONSTRAINTS,
  ltx25: MOCK_LTX_CONSTRAINTS,
  h3: {
    num_frames: { step: 17, offset: 5, min: 22, max: 481 },
    dimension_multiple: 32,
    frame_rate: { min: 24, max: 24 },
    sampling: {
      num_inference_steps: { min: 1, max: 50, step: 1, default: 20 },
      shift_video: { min: 1, max: 20, step: 0.1, default: 12 },
      shift_audio: { min: 1, max: 20, step: 0.1, default: 3 },
    },
    keyframes: { step: 1, offset: 0 },
    prompt_token_limit: null,
    // 台帳 H3 A2V: the single-generate A2V route's Strength slider range, as
    // the real `GET /models` publishes it. LTX publishes no `source_audio`.
    source_audio: { strength: { min: 0, max: 1, step: 0.05, default: 0.5 } },
    // §1-107: the Ref2VA reference limits, as the real `GET /models`
    // publishes them. LTX publishes no `reference`.
    reference: {
      max_images: 9,
      max_videos: 3,
      max_audios: 3,
      max_total: 12,
      video_total_sec: 15,
      audio_total_sec: 15,
      clip_min_sec: 2,
    },
    // §1-106: the server-fixed chain seam (22 PIXEL frames), as the real
    // `GET /models` publishes it. LTX publishes no `chain` block.
    // §1-120: `source_audio` = the per-clip A2V of the chain (the Strength
    // slider's range, step and default), as the real `GET /models` publishes
    // it (`RequestRules.chain_source_audio_strength`).
    // 台帳 §1-308: the latent anchor's rules (`RequestRules.chain_latent_anchor`),
    // as the real `GET /models` publishes them. LTX publishes none.
    chain: {
      overlap_frames: 22,
      source_audio: { strength: { min: 0, max: 1, step: 0.05, default: 0.5 } },
      latent_anchor: {
        strength: { min: 0, max: 1, step: 0.1, default: 1 },
        cap_contrast_pct: { min: 0, max: 100, step: 1, default: 20 },
        cap_color_pct: { min: 0, max: 200, step: 1, default: 100 },
        ramp_end_frame: { min: 23, default: 70, max_margin: 22 },
        anchor_window: { step: 17, min_frames: 51, fixed_below: 56 },
        formula_version: 1,
      },
    },
    // §1-123: the Retake middle-audio Strength slider, as the real
    // `GET /models` publishes it (`RequestRules.retake_audio_strength`). LTX
    // publishes no `retake` block.
    retake: { audio_strength: { min: 0, max: 1, step: 0.05, default: 0.5 } },
    // §1-125: the Outpainting source-audio Strength and mask-blur (stage 1)
    // sliders, as the real `GET /models` publishes them
    // (`RequestRules.outpaint_*`). LTX publishes no `outpaint` block. The
    // single `/generate` handler below takes the H3 body (`outpaint` with
    // `source_video_id`, a 32-multiple canvas, 17n+5 frames) and answers 202.
    outpaint: {
      audio_strength: { min: 0, max: 1, step: 0.05, default: 0.5 },
      blend_dilation_stage1: { min: 0, max: 15, step: 1, default: 1 },
    },
    // §1-124: the Inpainting source-audio Strength and feather (stage 1)
    // sliders, as the real `GET /models` publishes them
    // (`RequestRules.inpaint_*`). LTX publishes no `inpaint` block.
    inpaint: {
      audio_strength: { min: 0, max: 1, step: 0.05, default: 0.5 },
      blend_dilation_stage1: { min: 0, max: 15, step: 1, default: 1 },
    },
    // Ruling 107: the sampling values each pi-H3 choice runs with, as the real
    // `GET /models` publishes them (`services/engines/h3/adapter.py`'s
    // `pi_h3_sampling`) — four choices since ruling 118 (v1.0's two, then
    // v1.5's two, the same values). LTX publishes no `pi_h3` block.
    pi_h3: {
      "4steps": { num_inference_steps: 4, shift_video: 12.0, shift_audio: 3.0 },
      "2steps": { num_inference_steps: 2, shift_video: 12.0, shift_audio: 3.0 },
      v15_4steps: { num_inference_steps: 4, shift_video: 12.0, shift_audio: 3.0 },
      v15_2steps: { num_inference_steps: 2, shift_video: 12.0, shift_audio: 3.0 },
    },
  },
};

/** §1-107: the fixture's stand-in for the server's SHA-256 role judgement —
 * a transformer whose selected NAME contains `ref2va` / `fl2va`, else `null`. */
function mockTransformerRole(name: string): "fl2va" | "ref2va" | null {
  const lower = name.toLowerCase();
  if (lower.includes("ref2va")) return "ref2va";
  if (lower.includes("fl2va")) return "fl2va";
  return null;
}

/** §1-107: `references` shape check only (an array of `{kind, id, slot}`);
 * returns the error message, or `null` when the shape holds. */
function mockReferencesShapeError(value: unknown): string | null {
  if (!Array.isArray(value)) return "references must be an array";
  for (const item of value as unknown[]) {
    const ref = (item ?? {}) as Record<string, unknown>;
    if (ref.kind !== "picture" && ref.kind !== "video" && ref.kind !== "audio") {
      return "references[].kind must be picture, video or audio";
    }
    if (typeof ref.id !== "string" || ref.id === "") return "references[].id must be a non-empty string";
    if (typeof ref.slot !== "number" || !Number.isInteger(ref.slot) || ref.slot < 1) {
      return "references[].slot must be an integer >= 1";
    }
  }
  return null;
}

/** `unsupported_features` per base model, verbatim from the server (each
 * engine adapter's `UNSUPPORTED_FEATURES`, `services/engines/<family>/adapter.py`, published by
 * `api/models_registry.py`). Reproduced rather than paraphrased: the WebUI's
 * greying is driven by these exact strings, so a fixture that invented its
 * own names would let a typo in the real mapping pass every test.
 *
 * LTX 2.3's array was EMPTY until 台帳 §3-114 (2026-09-03), and that emptiness
 * was the load-bearing half — it was what proved the ordinary case stays
 * untouched. It holds ONE name now, and the direction of the whole mechanism
 * is what changed with it: `keep_resident_embeddings` names a component only
 * LTX 2.5 has (its embeddings processor), so for the first time it is the OLDER
 * engine that has to say no. Mirrors `services/engines/ltx/adapter.py`'s
 * `REJECT_TABLE`, which the real `UNSUPPORTED_FEATURES` is derived from.
 *
 * §3-102 (LTX 2.5 Chained, first stage): `"chain"` is GONE from LTX25 — the
 * engine chains now.
 *
 * §3-102 second stage (V2V + A2V, incl. long A2V): `"v2v"` and `"a2v"` are gone
 * too — the engine takes a source video and a source audio track now, so both
 * Chain material panels and the Batch A2V section come back.
 *
 * §3-102 third stage (Style LoRA + IC-LoRA, long IC-LoRA included): `"loras"`
 * and `"reference_video"` leave as well — the engine attaches LoRAs and takes a
 * reference video now, on Single and on Chained alike.
 *
 * Retake increment: `"retake"` leaves too — the engine regenerates the middle
 * of a clip now.
 *
 * End source increment: `"end_source"` leaves as well, and it was the LAST
 * chain-family MODE name here — the engine runs the layout's own stage-1
 * schedule (last-to-first only in `reverse`, i.e. 2+ clips with no start
 * source; `in_window` and `bridge` generate forwards) and freezes the
 * material's band at the timeline's tail. What remains for LTX 2.5 is
 * engine-level features only, and `handleGenerateChain` refuses exactly
 * those. */
const MOCK_UNSUPPORTED_FEATURES: Record<string, readonly string[]> = {
  LTX23: [
    // 台帳 §3-114 (2026-09-03): THE FIRST NAME THIS ARRAY HAS EVER HELD, and
    // the first field LTX 2.3 has ever refused. `keep_resident_embeddings`
    // keeps LTX 2.5's EmbeddingsProcessor resident between jobs — 2.3's
    // pipeline has no such component, so a `true` earns a 422 here rather than
    // being ignored. Nothing else about this fixture's LTX 2.3 changes: the
    // per-field chain refusal loop below only fires on a field the ACTIVE base
    // model declares, so every other request 2.3 has ever served still sails
    // through untouched.
    "keep_resident_embeddings",
    // Alpha Gen (2026-10-07): the SECOND name, in the server's own order
    // (`services/engines/ltx/adapter.py`'s REJECT_TABLE). The `alpha-gen`
    // IC-LoRA is an LTX 2.5 adapter, so 2.3 refuses `POST /generate/alpha`
    // — and publishing the name is what greys the Edit tab's Alpha Gen
    // sub-tab while 2.3 is loaded (`shell/featureScope.ts`).
    "alpha_gen",
    // 台帳 §1-101 (2026-10-18): VRAM 16GB mode is MiniMax H3's own, so both
    // LTX engines publish the name (last, in the server's REJECT_TABLE order),
    // which hides the Settings row. No `MOCK_CHAIN_FEATURE_FIELDS` row: the
    // chain schema has no such field.
    "vram16_mode",
    // H3 A2V (single generate): `source_audio` on POST /generate is MiniMax
    // H3's own; both LTX engines refuse it (the server's REJECT_TABLE, last).
    "source_audio",
    // §1-107: `references` (H3 Ref2VA's Reference cards) likewise.
    "references",
    // Ruling 107: `pi_h3` (MiniMax H3's pi-H3) likewise — last, in the
    // server's REJECT_TABLE order. Hides the Settings row; the chain refusal
    // has its `MOCK_CHAIN_FEATURE_FIELDS` row below.
    "pi_h3",
    // Sol-H3-VAE (2026-11-24): `sol_vae` likewise — last, after `pi_h3` as in
    // the server's REJECT_TABLE. Hides the same Settings row ("Fast VAE").
    "sol_vae",
    // 裁定 113: `spark_h3` (MiniMax H3's Spark-H3) likewise — right after
    // `sol_vae`, as in the server's REJECT_TABLE. Hides the Settings row; the
    // chain refusal has its `MOCK_CHAIN_FEATURE_FIELDS` row below.
    "spark_h3",
    // 台帳 §1-297: `keep_reference_latents` likewise — after `spark_h3` as in
    // the server's REJECT_TABLE. Hides the Settings row; the chain refusal has
    // its `MOCK_CHAIN_FEATURE_FIELDS` row below.
    "keep_reference_latents",
    // 台帳 §1-299: `keep_text_conditioning` is NOT listed — LTX takes it (1-298
    // listed it; 1-299 lets LTX 2.3 / 2.5 use the cache).
    // 台帳 §1-303: `te_combined_read` (MiniMax H3's text encoder combined read)
    // is listed — last, after `keep_reference_latents`, as in the server's
    // REJECT_TABLE. Hides the Settings row; the chain refusal has its
    // `MOCK_CHAIN_FEATURE_FIELDS` row below.
    "te_combined_read",
  ],
  LTX25: [
    // Retake LEFT THIS LIST with the Retake increment: the 2.5 chain freezes
    // BOTH ends of a single window now (`engine25/chain25.py`), so the server
    // no longer 422s a `retake` chain -- and publishing the name here would go
    // on greying out the Edit tab's 撮り直し sub-tab, and with it the timeline's
    // right-click route into a mode that works. Mirrors
    // `services/engines/ltx25/adapter.py`'s UNSUPPORTED_FEATURES.
    //
    // `end_source` LEFT THIS LIST with the End-source increment. Note the
    // asymmetry the retake increment flagged: `retake` never had a row in
    // `MOCK_CHAIN_FEATURE_FIELDS` below, so removing it was a one-line change;
    // `end_source` DID have one, so this increment edited both places, which is
    // what keeps the fixture's 422 and its published list saying one thing.
    //
    // `outpaint` LEFT THIS LIST with the Outpainting increment, and it was the
    // LAST MODE of any kind on it: `engine25/outpaint25.py` drives the official
    // two-stage outpainting workflow now, so the server no longer 422s the
    // field — and publishing the name here would go on greying out the Edit
    // tab's 画角拡張 sub-tab for a mode that runs. It is a one-line removal for
    // the same reason `retake` was: the single `/generate` path has no
    // per-field refusal loop in this fixture, so there was nothing else to
    // edit. What LTX 2.5 publishes now is three ENGINE-LEVEL feature names.
    //
    // `nag` LEFT THIS LIST with the NAG/VSF increment. A CFG-free model cannot
    // be pushed away from an unconditional prediction, but it can be argued
    // with inside the one pass it does run -- which is what NAG and VSF do on
    // this engine now (`engine25/neg_prompt25.py`), so the server no longer
    // 422s the field and publishing the name here would go on greying out the
    // negative-prompt panel on the Single and Chained tabs, the method switch
    // and the three knobs behind it. It DID have a row in
    // `MOCK_CHAIN_FEATURE_FIELDS` below -- like `end_source` and unlike
    // `retake` -- but the row stays: what a row says is which feature name a
    // field belongs to, and membership in THIS list is what decides the 422.
    // What that leaves is a fixture with nothing reachable left to refuse,
    // which is why the two rows below it were added in the same commit.
    "two_stage_hq",
    "prune_vaed",
    // 台帳 §1-101 (2026-10-18): VRAM 16GB mode — see the LTX23 entry above.
    "vram16_mode",
    // 台帳 §3-55 Inpainting (2026-09-14): `inpaint` JOINED this list, and it
    // was the first MODE name to come BACK to it since `outpaint` left —
    // Inpainting shipped LTX 2.3-only in its first increment (owner decision
    // D11).
    //
    // 台帳 §3-150 (2026-09-15): and LEFT AGAIN, the only name in this
    // fixture's history to do both. `engine25/inpaint25.py` drives the masked
    // two-stage workflow on 2.5 now (the same 2.3-shipped In-Outpainting
    // IC-LoRA, over the same green canvas), so the adapter's `REJECT_TABLE`
    // dropped the row and `UNSUPPORTED_FEATURES` stopped publishing the name —
    // which is what re-lights the Edit tab's Inpainting sub-tab while a 2.5
    // base model is loaded. Like `retake` and `outpaint`, the single
    // `/generate` path has no per-field refusal loop in this fixture, so this
    // was the only place the fixture needed editing in either direction. What
    // LTX 2.5 publishes here is back to two ENGINE-LEVEL feature names and no
    // mode of any kind.
    // 高速化第2弾: `keep_resident` LEFT THIS LIST. The 2.5 engine keeps its
    // Gemma 4 text encoder resident between jobs now (opt-in, default off), so
    // the server no longer 422s the field — and publishing it here would grey
    // out a Settings control that works. Mirrors
    // `services/engines/ltx25/adapter.py`'s HONOURED_FIELDS.
    //
    // 高速化第3弾: `sage_attention` LEFT TOO, for the same reason and from the
    // same Settings panel. The 2.5 engine shares 2.3's sage service verbatim
    // now (`services/sage_attention_service.py` — the two engines' attention
    // contract is identical), so `attention_backend: "sage"` is honoured
    // rather than 422'd, and the worker echoes back what actually ran. That
    // leaves `prune_vaed` as the ONE acceleration name this fixture still
    // publishes for LTX 2.5.
    // H3 A2V: `source_audio` joined at the end — see the LTX23 entry above.
    "source_audio",
    // §1-107: `references` — see the LTX23 entry above.
    "references",
    // Ruling 107: `pi_h3` — see the LTX23 entry above.
    "pi_h3",
    // Sol-H3-VAE: `sol_vae` — see the LTX23 entry above.
    "sol_vae",
    // 裁定 113: `spark_h3` — see the LTX23 entry above.
    "spark_h3",
    // 台帳 §1-297: `keep_reference_latents` — see the LTX23 entry above.
    "keep_reference_latents",
    // 台帳 §1-299: `keep_text_conditioning` is NOT listed — LTX takes it.
    // 台帳 §1-303: `te_combined_read` — see the LTX23 entry above.
    "te_combined_read",
  ],
  // Derived the way the real adapter derives it
  // (`services/engines/h3/adapter.py`'s `UNSUPPORTED_FEATURES`) — every feature
  // name of the single-request reject table and of the chain reject table.
  // What each name closes on screen is `shell/featureScope.ts`'s `FEATURE_UI`.
  // §1-123: `retake` LEFT (H3 runs a Retake now; the chain handler below
  // takes `retake` with `audio_strength` and answers 202, as it does for
  // LTX), so Edit's tab opens with only the Retake sub-tab live.
  // §1-125: `outpaint` LEFT too (H3 runs an Outpainting by fixing the
  // source's tokens; the single handler takes `outpaint.source_video_id`), so
  // the Outpainting sub-tab opens beside Retake.
  // §1-124: `inpaint` LEFT as well (H3 repaints the mask by fixing the
  // tokens outside it; the handler takes `inpaint.source_video_id`).
  // 台帳 §1-104: `loras` left (H3 runs Style / Turbo LoRAs now) and
  // `lora_audio_strength` joined at the end (one strength per LoRA).
  // §1-106: `chain` LEFT (H3 chains now) and the chain material it
  // cannot take joined in its place. 台帳 §1-121: `v2v` and `chain_start_image`
  // left again (H3's chain continues a source video and starts from an
  // opening image), leaving `end_source` and `a2v` (only the chain-wide
  // `source_audio`; the panels reopen through constraints, §1-120／§1-126).
  MiniMaxH3: [
    "reference_video",
    "nag", // the NAG method only (VSF is accepted)
    "two_stage_hq",
    "guidance_scale",
    "alpha_gen",
    "prune_vaed",
    "keep_resident_embeddings",
    "keyframe_strength",
    "end_source",
    "a2v",
    // 台帳 §1-100: no GGUF weights, so the server IGNORES the field (no 422) — hides the Settings row only.
    "fused_gguf_dequant_kernel",
    "lora_audio_strength",
  ],
};

/** A negative prompt asking for the NAG METHOD — `nag_enabled` with
 * `neg_method` anything but `"vsf"` (omitted included, the server's default
 * being `"nag"`). This is what a base model declaring `nag` refuses, on
 * `/generate` and `/generate/chain` alike (MiniMax H3 runs VSF only); a VSF
 * request goes through. Mirrors the real H3 adapter's reject-table rows. */
const isNagMethodRequest = (req: Record<string, unknown>): boolean =>
  req.nag_enabled === true && req.neg_method !== "vsf";

/** §3-102: which `POST /generate/chain` field carries which FEATURE name, for
 * the fixture's own `FEATURE_UNSUPPORTED` refusal below. Mirrors
 * `services/engines/ltx25/adapter.py`'s chain reject table: the field is what a
 * request actually contains, the feature is what `GET /models` publishes and
 * the WebUI greys on.
 *
 * The pair is what makes the refusal HONEST — the fixture never invents a
 * limitation, it only enforces what the same fixture already declared for the
 * ACTIVE base model. That is why LTX 2.3 keeps sailing through every one of
 * these fields exactly as it always did EXCEPT the one it declares itself since
 * §3-114 (`keep_resident_embeddings`) — and why the
 * `source_video` / `source_audio` rows stay put now that LTX 2.5 no longer
 * declares `v2v` / `a2v` — and, third stage, why the `loras` /
 * `reference_video_id` rows stay put too: the row only says which feature name a field belongs
 * to, and membership in the declared list is what decides the 422. */
const MOCK_CHAIN_FEATURE_FIELDS: ReadonlyArray<{
  field: string;
  feature: string;
  /** How to read "the user asked for this" for THIS field, when the shared
   * {@link isChainFieldSet} predicate would get it wrong. Every row above the
   * two added by the NAG/VSF increment except `nag_enabled` is a
   * null/empty/false test, which is
   * what the shared predicate does; `pipeline` and `vae_mode` are the first
   * rows whose DEFAULT is a non-empty string, so without a predicate of their
   * own the shared one would read `"distilled"` / `"default"` as a request and
   * 422 every single chain. The whole request is passed as well, for a row
   * whose verdict depends on another field (`nag_enabled`, read together with
   * `neg_method`). */
  isSet?: (value: unknown, req: Record<string, unknown>) => boolean;
}> = [
  { field: "source_video", feature: "v2v" },
  { field: "source_audio", feature: "a2v" },
  { field: "reference_video_id", feature: "reference_video" },
  { field: "loras", feature: "loras" },
  // `nag` closes the NAG method only: a VSF negative prompt chains.
  { field: "nag_enabled", feature: "nag", isSet: (_v, req) => isNagMethodRequest(req) },
  // ADDED BY THE NAG/VSF INCREMENT, and the first rows this table has ever
  // gained rather than kept. Until then `nag_enabled` was the one declared
  // feature the chain fixture could actually refuse; with `nag` off the
  // published list, the refusal loop below had nothing left to fire on and the
  // fixture would have quietly stopped exercising the whole mechanism.
  //
  // THIS ALSO FIXES A LATENT FIXTURE BUG, and it is worth being precise about
  // where: the CHAIN path has this per-field refusal loop, so `two_stage_hq`
  // and `prune_vaed` were declared unsupported and then never enforced on it.
  // The single `/generate` path has no such loop (its refusals are individual
  // checks), so nothing there was ever wrong, and nothing there is being fixed.
  { field: "pipeline", feature: "two_stage_hq", isSet: (v) => v != null && v !== "distilled" },
  { field: "vae_mode", feature: "prune_vaed", isSet: (v) => v != null && v !== "default" },
  // 台帳 §3-114 (2026-09-03): the first row here whose feature belongs to LTX
  // 2.3's list rather than LTX 2.5's — see {@link MOCK_UNSUPPORTED_FEATURES}.
  // NO `isSet` of its own: the field is a boolean defaulting to `false`, which
  // is exactly the case the shared {@link isChainFieldSet} predicate reads
  // correctly (`false` is not a request, `true` is), unlike the two
  // string-valued rows above it.
  { field: "keep_resident_embeddings", feature: "keep_resident_embeddings" },
  // §1-106: the end source, a chain feature MiniMax H3 publishes that no row
  // above carried.
  { field: "end_source", feature: "end_source" },
  // 台帳 §1-121: the real H3 `CHAIN_REJECT_TABLE` dropped its opening-image row
  // (`chain_start_image`) and refuses a clip image's `strength` instead — it
  // lives INSIDE `clips`, hence a predicate of its own (a clip list is always
  // non-empty, so the shared test would refuse every chain). LTX publishes no
  // `keyframe_strength`, so its chains are untouched.
  {
    field: "clips",
    feature: "keyframe_strength",
    isSet: (v) =>
      Array.isArray(v) &&
      v.some((clip) => {
        const images = (clip as { conditioning_images?: unknown } | null)?.conditioning_images;
        return (
          Array.isArray(images) &&
          images.some((image) => (image as { strength?: unknown } | null)?.strength != null)
        );
      }),
  },
  // §1-109: a clip's own Reference cards (MiniMax H3 only — both LTX engines
  // declare `references`). Last, like the real `CHAIN_REJECT_TABLE` row, and
  // inside `clips` again, hence its own predicate.
  {
    field: "clips",
    feature: "references",
    isSet: (v) =>
      Array.isArray(v) &&
      v.some((clip) => {
        const refs = (clip as { references?: unknown } | null)?.references;
        return Array.isArray(refs) && refs.length > 0;
      }),
  },
  // §1-120: a clip's own A2V source audio (MiniMax H3 only). Last, like the
  // real LTX `CHAIN_REJECT_TABLE` row; the feature name is the single route's
  // `source_audio`, which both LTX engines already declare. The chain-wide
  // `source_audio` row above (`a2v`) stays: H3 still refuses the top-level one.
  {
    field: "clips",
    feature: "source_audio",
    isSet: (v) =>
      Array.isArray(v) && v.some((clip) => (clip as { source_audio?: unknown } | null)?.source_audio != null),
  },
  // Ruling 107: pi-H3 (MiniMax H3 only — both LTX engines declare `pi_h3`).
  // Last, like the real LTX `CHAIN_REJECT_TABLE` row. A string defaulting to
  // `"off"`, hence a predicate of its own (the `vae_mode` case).
  { field: "pi_h3", feature: "pi_h3", isSet: (v) => v != null && v !== "off" },
  // Sol-H3-VAE (MiniMax H3 only — both LTX engines declare `sol_vae`). Last,
  // like the real LTX `CHAIN_REJECT_TABLE` row; refused only when `true`.
  { field: "sol_vae", feature: "sol_vae", isSet: (v) => v === true },
  // 裁定 113: Spark-H3 (MiniMax H3 only — both LTX engines declare
  // `spark_h3`). Right after `sol_vae`, as in the real LTX
  // `CHAIN_REJECT_TABLE`; refused only when `true`.
  { field: "spark_h3", feature: "spark_h3", isSet: (v) => v === true },
  // 台帳 §1-297: keep reference latents resident (MiniMax H3 only — both LTX
  // engines declare `keep_reference_latents`). Last, like the real LTX
  // `CHAIN_REJECT_TABLE` row; refused only when `true`.
  {
    field: "keep_reference_latents",
    feature: "keep_reference_latents",
    isSet: (v) => v === true,
  },
  // 台帳 §1-303: text encoder combined read (MiniMax H3 only — both LTX engines
  // declare `te_combined_read`). Last, like the real LTX `CHAIN_REJECT_TABLE`
  // row; refused only when `true`.
  { field: "te_combined_read", feature: "te_combined_read", isSet: (v) => v === true },
];

/** §1-120: a clip's `source_audio` shape check only (`audio_id` a non-empty
 * string, `strength` in 0..1, `offset_frames` an integer ≥ 0; the last two
 * optional like the real schema's defaults). The audio's LENGTH is not checked
 * here — the fixture never measures an upload. */
function mockClipSourceAudioShapeError(value: unknown): string | null {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return "source_audio must be an object";
  }
  const spec = value as Record<string, unknown>;
  if (typeof spec.audio_id !== "string" || spec.audio_id === "") {
    return "source_audio.audio_id must be a non-empty string";
  }
  if (
    spec.strength !== undefined &&
    (typeof spec.strength !== "number" || !Number.isFinite(spec.strength) || spec.strength < 0 || spec.strength > 1)
  ) {
    return "source_audio.strength must be between 0 and 1";
  }
  if (
    spec.offset_frames !== undefined &&
    (typeof spec.offset_frames !== "number" || !Number.isInteger(spec.offset_frames) || spec.offset_frames < 0)
  ) {
    return "source_audio.offset_frames must be an integer >= 0";
  }
  return null;
}

const MOCK_DEFAULT_BASE_MODEL = "LTX23";

/** Which of `LTX25`'s per-category default files are on disk, per install
 * state, and so what a load of it does. `"none"` → nothing is `present`, so the
 * WebUI never asks the server. `"partial"` → the transformer alone, i.e.
 * `present` but not `installed`: the dropdown entry is selectable and the load
 * answers 422 naming the first missing category. `"full"` → it loads. */
const MOCK_LTX25_PRESENT_CATEGORIES: Record<"none" | "partial" | "full", readonly MockModelCategory[]> = {
  none: [],
  partial: ["transformer"],
  full: MOCK_MODEL_CATEGORIES,
};

/** Progress "stage" labels a job cycles through while running, per
 * Docs/API_REFERENCE.md §4. */
const MOCK_STAGES = ["encode", "stage1_denoise", "denoise", "decode"] as const;

const MOCK_TOTAL_STEPS = 8;

type MockJobStatus = "queued" | "running" | "completed" | "failed" | "cancelled";

interface MockJobRecord {
  id: string;
  request: Record<string, unknown>;
  createdAt: string;
  /** Incremented on every `GET /jobs/{id}`; drives the queued->running->
   * completed progression. Peeked (not incremented) elsewhere (list, busy
   * check, delete, download). */
  pollCount: number;
  /** Set at creation time (via magic prompt substrings) to make the job
   * settle on `failed`/`cancelled` instead of `completed`, for testing error
   * paths deterministically. */
  forcedTerminal?: "failed" | "cancelled";
  /** M6: set only for `/generate/chain` jobs, to `clips.length` from the
   * request — drives the `clip`/`clip_count` fields in `JobResponse`
   * (Docs/API_REFERENCE.md §6). `undefined` for plain `/generate` jobs, which
   * always report `clip: null, clip_count: null`. */
  numClips?: number;
  /** I4: mirrors the real server's `JobResponse.is_v2v` — true when this is a
   * chain job that carried a `source_video` spec at submit time. Set once at
   * creation from the request; the echoed `request` never carries
   * `source_video`, so this flag is the only signal (see `jobResponseBody`). */
  isV2V: boolean;
  /** I4: ISO timestamp of the last successful `POST /jobs/{id}/join`, or `null`
   * before any join has run. Stands in for the real server's file-existence
   * check for `joined.mp4` — drives `JobResponse.joined` and the
   * `GET /jobs/{id}/joined` 200-vs-404 route. */
  joinedAt: string | null;
  /** Alpha Gen 第 3 弾: set (empty) only for a `POST /generate/alpha` job, and
   * filled by `POST /jobs/{id}/alpha/rgba | chroma` with the thresholds each
   * output was made with. Stands in for the real server's `alpha_outputs.json`
   * plus the files' existence — drives `JobResponse.alpha`, `reused`, the
   * three `GET .../alpha/...` routes' 200-vs-404 and `backend.downloadVideo`'s
   * `kind: "rgba" | "chroma"`. `undefined` = not an Alpha Gen job. */
  alphaOutputs?: MockAlphaOutputs;
}

interface MockAlphaThresholds {
  transparent_threshold: number;
  opaque_threshold: number;
}

interface MockAlphaOutputs {
  rgba: MockAlphaThresholds | null;
  chroma: Record<string, MockAlphaThresholds>;
}

/** The eight fill colors `POST /jobs/{id}/alpha/chroma` accepts (names only —
 * the mock never paints anything). */
const MOCK_ALPHA_CHROMA_COLORS = ["white", "red", "yellow", "green", "aqua", "blue", "magenta", "black"];

/** A few bytes standing in for an mp4 / MOV body on the `GET .../alpha/...`
 * routes (the start of an `ftyp` box). */
const MOCK_VIDEO_BYTES = new Uint8Array([0, 0, 0, 24, 102, 116, 121, 112]);

interface DerivedJobFields {
  status: MockJobStatus;
  progress: number;
  currentStep: number | null;
  stage: string | null;
}

function isNonTerminal(status: MockJobStatus): boolean {
  return status === "queued" || status === "running";
}

/** Pure function: derives a job's current status/progress from its poll
 * count without mutating anything, so it can be reused for both the actual
 * polling endpoint (which increments first) and read-only peeks (list,
 * busy-check, delete, download). */
function deriveJobFields(pollCount: number, runningPolls: number, forcedTerminal?: "failed" | "cancelled"): DerivedJobFields {
  if (pollCount <= 1) {
    return { status: "queued", progress: 0, currentStep: null, stage: null };
  }
  const runningIndex = pollCount - 1; // 1..runningPolls while "running"
  if (runningIndex <= runningPolls) {
    const progress = runningIndex / runningPolls;
    const stageIdx = Math.min(MOCK_STAGES.length - 1, Math.floor(progress * MOCK_STAGES.length));
    return {
      status: "running",
      progress,
      currentStep: Math.round(progress * MOCK_TOTAL_STEPS),
      stage: MOCK_STAGES[stageIdx] ?? null,
    };
  }
  return {
    status: forcedTerminal ?? "completed",
    progress: 1,
    currentStep: forcedTerminal === "failed" ? Math.round(0.5 * MOCK_TOTAL_STEPS) : MOCK_TOTAL_STEPS,
    stage: null,
  };
}

/** M6: pure derivation of `clip`/`clip_count` (Docs/API_REFERENCE.md §6),
 * mirroring `deriveJobFields`'s progress formula so the two stay in lockstep
 * (clip N becomes "current" at the same poll where overall progress crosses
 * N/numClips). Returns `{clip: null, clip_count: null}` for a non-chain job
 * (`numClips` undefined) — the documented shape for `/generate` jobs. */
function deriveClipFields(
  pollCount: number,
  runningPolls: number,
  numClips: number | undefined,
): { clip: number | null; clip_count: number | null } {
  if (!numClips || numClips <= 0) return { clip: null, clip_count: null };
  if (pollCount <= 1) return { clip: 1, clip_count: numClips };
  const runningIndex = pollCount - 1;
  if (runningIndex <= runningPolls) {
    const progress = runningIndex / runningPolls;
    const clip = Math.min(numClips, 1 + Math.floor(progress * numClips));
    return { clip, clip_count: numClips };
  }
  return { clip: numClips, clip_count: numClips };
}

function nowIso(): string {
  return new Date().toISOString().replace(/\.\d+Z$/, "Z");
}

/** Lowercased extension (including the leading `.`) of a mock file name, or
 * `""` if there is none. Shared by `fs.listFiles`'s extension filter,
 * `fs.probeAudioDuration`'s `.wav` check, and `backend.downloadVideo`'s
 * `noClobber` stem/extension split. */
function extnameLower(name: string): string {
  const idx = name.lastIndexOf(".");
  return idx > 0 ? name.slice(idx).toLowerCase() : "";
}

/** Joins a mock folder path with a file name using a backslash, unless `dir`
 * already ends with a path separator. Mirrors the Windows-style paths used
 * throughout this mock (e.g. `C:\\Users\\mock\\...`). */
function joinMockPath(dir: string, name: string): string {
  const sep = dir.endsWith("\\") || dir.endsWith("/") ? "" : "\\";
  return `${dir}${sep}${name}`;
}

/** Contract v6 `backend.downloadVideo` `noClobber` support: returns
 * `desiredName` unchanged if no entry in `entries` already has that name,
 * otherwise appends `_2`, `_3`, ... to the name's stem until a free name is
 * found. Preserves the original casing of the extension (unlike
 * `extnameLower`, which is only used for case-insensitive comparisons). */
function dedupeFileName(entries: MockFsFileEntry[] | undefined, desiredName: string): string {
  const existingNames = new Set((entries ?? []).map((e) => e.name));
  if (!existingNames.has(desiredName)) return desiredName;
  const dotIdx = desiredName.lastIndexOf(".");
  const stem = dotIdx > 0 ? desiredName.slice(0, dotIdx) : desiredName;
  const ext = dotIdx > 0 ? desiredName.slice(dotIdx) : "";
  let n = 2;
  let candidate = `${stem}_${n}${ext}`;
  while (existingNames.has(candidate)) {
    n += 1;
    candidate = `${stem}_${n}${ext}`;
  }
  return candidate;
}

/** Builds the echoed `JobResponse.request` exactly as the real server does:
 * the whitelisted `GenerateRequest` field set only (never the raw submitted
 * body). This is the structural fix for the "test-green / device-invisible"
 * Join bug — the real `GET /jobs` runs each record through `to_clip_request`
 * (`api/models.py`), so a chain job's `source_video`/`source_audio`/`clips`/
 * `overlap_frames` never reach the response, and a chain job's per-clip
 * `GenerateRequest` also drops `loras`/`reference_video_id`/the IC-LoRA
 * strengths (`to_clip_request` doesn't forward them). Mirroring that here
 * keeps the mock honest so an `is_v2v`-based Join gate is exercised the same
 * way it behaves on a real server. */
function buildEchoedRequest(request: Record<string, unknown>): Record<string, unknown> {
  const str = (v: unknown, fallback: string): string => (typeof v === "string" ? v : fallback);
  const num = (v: unknown, fallback: number): number => (typeof v === "number" ? v : fallback);
  const clipsArr = Array.isArray(request.clips)
    ? (request.clips as Array<Record<string, unknown>>)
    : null;
  const isChain = clipsArr !== null;
  const clip0: Record<string, unknown> = clipsArr?.[0] ?? {};

  // Chain jobs echo clip-0's `to_clip_request(0)` GenerateRequest: prompt is
  // the chain-wide shared prompt exactly as submitted (a clip's own prompt is
  // appended to it only inside the job, never in the record); num_frames /
  // conditioning_images come from clip 0, crop is deferred to the final concat
  // (always null per-clip), and the IC-LoRA fields are NOT forwarded per-clip
  // (default []/null). Plain /generate jobs echo their own submitted
  // GenerateRequest fields, with server-only defaults filled in.
  const prompt = str(request.prompt, "");
  const numFrames = isChain ? num(clip0.num_frames, 49) : num(request.num_frames, 49);
  const conditioningImages = isChain
    ? (Array.isArray(clip0.conditioning_images) ? clip0.conditioning_images : [])
    : (Array.isArray(request.conditioning_images) ? request.conditioning_images : []);
  const cropOutput = isChain ? null : (request.crop_output ?? null);
  const loras = isChain ? [] : (Array.isArray(request.loras) ? request.loras : []);
  const referenceVideoId = isChain ? null : (request.reference_video_id ?? null);
  const condAttn = isChain ? null : (request.conditioning_attention_strength ?? null);
  const refStrength = isChain ? null : (request.reference_video_strength ?? null);

  return {
    prompt,
    negative_prompt: str(request.negative_prompt, ""),
    width: num(request.width, 512),
    height: num(request.height, 320),
    crop_output: cropOutput,
    num_frames: numFrames,
    frame_rate: num(request.frame_rate, 24.0),
    num_inference_steps: num(request.num_inference_steps, MOCK_TOTAL_STEPS),
    guidance_scale: num(request.guidance_scale, 1.0),
    seed: num(request.seed, -1),
    pipeline: str(request.pipeline, "distilled"),
    conditioning_images: conditioningImages,
    loras,
    reference_video_id: referenceVideoId,
    conditioning_attention_strength: condAttn,
    reference_video_strength: refStrength,
  };
}

function jobResponseBody(job: MockJobRecord, fields: DerivedJobFields, runningPolls: number): Record<string, unknown> {
  const request = job.request;
  const width = typeof request.width === "number" ? request.width : 512;
  const height = typeof request.height === "number" ? request.height : 320;
  // M6: a chain request has no top-level `num_frames` — sum the per-clip
  // `num_frames` instead, for a realistic-ish `result.duration_seconds`.
  const clipsArr = Array.isArray(request.clips) ? (request.clips as Array<{ num_frames?: unknown }>) : null;
  const chainTotalFrames = clipsArr
    ? clipsArr.reduce((sum, c) => sum + (typeof c.num_frames === "number" ? c.num_frames : 0), 0)
    : 0;
  const numFrames =
    chainTotalFrames > 0 ? chainTotalFrames : typeof request.num_frames === "number" ? request.num_frames : 49;
  const frameRate = typeof request.frame_rate === "number" ? request.frame_rate : 24.0;
  const seed = typeof request.seed === "number" ? request.seed : -1;
  const clipFields = deriveClipFields(job.pollCount, runningPolls, job.numClips);

  const echoedRequest = buildEchoedRequest(request);

  const base: Record<string, unknown> = {
    job_id: job.id,
    status: fields.status,
    progress: fields.progress,
    current_step: fields.currentStep,
    total_steps: MOCK_TOTAL_STEPS,
    stage: fields.stage,
    clip: clipFields.clip,
    clip_count: clipFields.clip_count,
    is_v2v: job.isV2V,
    joined: job.joinedAt != null,
    // Alpha Gen 第 3 弾: like the real server, only once the matte exists
    // (the job completed) and only for an Alpha Gen job; `null` otherwise.
    alpha:
      job.alphaOutputs !== undefined && fields.status === "completed"
        ? {
            rgba: job.alphaOutputs.rgba === null ? null : { ...job.alphaOutputs.rgba },
            chroma: Object.fromEntries(
              Object.entries(job.alphaOutputs.chroma).map(([color, t]) => [color, { ...t }]),
            ),
          }
        : null,
    created_at: job.createdAt,
    started_at: fields.status === "queued" ? null : job.createdAt,
    completed_at: fields.status === "completed" || fields.status === "failed" || fields.status === "cancelled" ? nowIso() : null,
    error:
      fields.status === "failed"
        ? "GENERATION_FAILED: mock bridge forced failure (prompt contained __MOCK_FAIL__)"
        : null,
    request: echoedRequest,
    result: null,
  };

  if (fields.status === "completed") {
    base.result = {
      video_url: `/api/v1/jobs/${job.id}/video`,
      duration_seconds: Math.round((numFrames / frameRate) * 1000) / 1000,
      resolution: `${width}x${height}`,
      file_size_bytes: 4_096 + numFrames * 512,
      generation_time_seconds: 0.24,
      seed_used: seed === -1 ? 1_000_000 + (job.id.length % 999) : seed,
      output_path: `outputs/${job.id}/output.mp4`,
      metadata_path: `outputs/${job.id}/metadata.json`,
    };
  }

  return base;
}

// --- contract v6 (batch A2V + fs bridge) virtual filesystem -----------------

/** A single entry in a `MockFs` folder — mirrors the shape `fs.listFiles`
 * reports (minus `path`, which is derived by joining the folder path the
 * entry lives under with `name`). */
export interface MockFsFileEntry {
  name: string;
  sizeBytes: number;
  mtimeMs: number;
  /** Wav header duration in seconds, for `fs.listFiles`'s
   * `withAudioDuration`/`fs.probeAudioDuration` fixtures. Only meaningful for
   * `.wav`-named entries; leave unset to simulate a `.wav` native fails to
   * read (both resolve `durationSec: 0`/`isWav: false` rather than erroring,
   * per contract). §1-107: `fs.probeMediaInfo` also returns it, for any
   * extension, ahead of `probeMediaInfoDurationSec`. */
  durationSec?: number;
}

/** Dev/test-only virtual filesystem backing the contract v6 `fs.*` mock
 * methods (`listFiles`/`probeAudioDuration`) and `backend.downloadVideo`'s
 * `destDir`/`noClobber` extension. Construct one with `createMockFs()` to
 * seed initial state and pass it via `MockBridgeOptions.fs`; because the mock
 * mutates the same object in place (e.g. registering each
 * `backend.downloadVideo` write), a test can inspect `folders`/`files`
 * afterward without re-querying the bridge. */
export interface MockFs {
  /** folderPath -> entries directly inside it (non-recursive, matching the
   * native contract). */
  folders: Map<string, MockFsFileEntry[]>;
  /** filePath -> UTF-8 text content. No current `fs.*` mock handler reads or
   * writes this map; kept as part of the virtual filesystem model for
   * callers (e.g. `backend.downloadVideo`'s `reuseIfPresent`) to seed and
   * inspect directly. */
  files: Map<string, string>;
}

/** Builds a `MockFs` from plain-object initial state, for concise test setup
 * (`createMockFs({ folders: { "C:\\in": [...] } })` instead of hand-building
 * `Map`s). */
export function createMockFs(init?: {
  folders?: Record<string, MockFsFileEntry[]>;
  files?: Record<string, string>;
}): MockFs {
  return {
    folders: new Map(Object.entries(init?.folders ?? {})),
    files: new Map(Object.entries(init?.files ?? {})),
  };
}

export interface MockBridgeOptions {
  /** Simulated round-trip latency in ms, applied to every call. Default 200. */
  delayMs?: number;
  /** Plugin version string reported by `ping`. */
  pluginVersion?: string;
  /** When true, `ping` rejects instead of resolving (simulates a dead/unreachable bridge). */
  failPing?: boolean;
  /** When true, `getEditInfo` rejects with NO_EDIT_HANDLE (simulates no open AviUtl2 project). */
  failEditInfo?: boolean;
  /** Overrides the returned edit info payload (merged over the default). */
  editInfo?: Partial<ResultOf<"getEditInfo">>;
  /** When true, every `backend.request` call rejects with BACKEND_UNREACHABLE
   * (simulates the backend HTTP server being down while the native bridge
   * itself is fine). */
  backendUnreachable?: boolean;
  /** Number of "running" polls a job spends before settling on a terminal
   * status. Default 2 (so: queued -> running -> running -> completed). */
  runningPollCount?: number;
  /** When true, `timeline.insertMedia` rejects with NO_EDIT_HANDLE. */
  failInsertMedia?: boolean;
  /** Initial base URL, returned by `backend.getBaseUrl`/`settings.get` until
   * changed via `settings.set` (contract v4, M7b). */
  baseUrl?: string;
  /** When set, `timeline.captureFrame` rejects with this code instead of
   * resolving (contract v3; M4 keyframe panel error-path tests). */
  failCaptureFrame?: "NO_EDIT_HANDLE" | "CAPTURE_FAILED";
  /** When set, `ui.pickFile` rejects with this code instead of resolving
   * (contract v3). `"CANCELLED"` simulates the user dismissing the dialog. */
  failPickFile?: "CANCELLED" | "DIALOG_FAILED";
  /** Overrides the `fileName` (and derived `filePath`) `ui.pickFile` resolves
   * with, when it isn't forced to fail. */
  pickFileName?: string;
  /** When set, `ui.makeThumbnail` rejects with this code instead of resolving
   * (contract v3). */
  failMakeThumbnail?: "FILE_NOT_FOUND" | "THUMBNAIL_FAILED";
  /** When set, `backend.uploadFile` rejects with this code instead of
   * resolving (contract v3). */
  failUploadFile?: "FILE_NOT_FOUND" | "BACKEND_UNREACHABLE" | "BACKEND_TIMEOUT";
  /** 素材（末尾）v2: the `frame_count` a MEASURED `/upload/video` answers with —
   * i.e. one whose query carried `max_frames` (the end-source / reference
   * slots). Defaults to 300. Set `null` to model a server that could not measure
   * the file at all, which is what pushes `useChainForm` onto its
   * duration-based fallback. Uploads WITHOUT `max_frames` always answer `null`
   * regardless of this option, mirroring the real endpoint. */
  uploadVideoFrameCount?: number | null;
  /** 素材（末尾）v2: the `fps` that accompanies {@link uploadVideoFrameCount},
   * under exactly the same conditions. Defaults to 24 (the generation rate), so
   * a default-config test's conversion is the identity. */
  uploadVideoFps?: number | null;
  /** Contract v5: when true, `timeline.getSelection` rejects with
   * NO_EDIT_HANDLE (no open AviUtl2 project). */
  failGetSelection?: boolean;
  /** Contract v5: overrides the returned selection snapshot (merged over the
   * default fixture). */
  selection?: Partial<ResultOf<"timeline.getSelection">>;
  /** Contract v5: when set, `timeline.cutoutRange` rejects with this code. */
  failCutoutRange?: "NO_EDIT_HANDLE" | "CUTOUT_FAILED";
  /** Contract v5: when set, `timeline.extractAudio` rejects with this code. */
  failExtractAudio?: "NO_EDIT_HANDLE" | "EXTRACT_FAILED";
  /** §3-4 #7/#18: overrides the thrown `BridgeError` message when
   * `failExtractAudio` is set, so a test can reproduce native's distinct
   * `EXTRACT_FAILED` reason strings ("…silent range" / "audio render failed at
   * frame N" / a setup failure) that the WebUI classifies into the silence /
   * timeout / generic failure notes. Defaults to the generic mock message. */
  extractAudioErrorMessage?: string;
  /** Contract v5: when true, the provisional-placeholder methods
   * (`insertProvisional`/`resolveProvisional`/`updateProvisionalText`) reject
   * with PROVISIONAL_FAILED. */
  failProvisional?: boolean;
  /** Contract v5: orphan placeholders `timeline.scanProvisionals` reports
   * (default: none). */
  provisionalOrphans?: Array<{ jobId: string; layer: number; frame: number }>;
  /** Contract v6: the virtual filesystem backing `fs.listFiles`/
   * `fs.probeAudioDuration` and `backend.downloadVideo`'s `destDir`/
   * `noClobber` extension. Defaults to a fresh empty `MockFs` when omitted —
   * pass one built with `createMockFs()` to seed initial folders/files. */
  fs?: MockFs;
  /** Contract v6: when set, `ui.pickFolder` rejects with this code instead of
   * resolving. `"CANCELLED"` simulates the user dismissing the dialog. */
  failPickFolder?: "CANCELLED" | "DIALOG_FAILED";
  /** Contract v6: overrides the `folderPath` `ui.pickFolder` resolves with,
   * when it isn't forced to fail. */
  pickFolderPath?: string;
  /** Test-determinism knob: when true, `backend.uploadFile` calls don't
   * resolve after `delayMs` like every other call does — they block
   * indefinitely until the test calls the returned bridge's
   * `releaseUploads()`. This lets a test observe the "uploading" in-flight
   * state deterministically (no real-timer race) instead of picking a
   * `delayMs` and hoping a `waitFor` lands inside the window. Every other
   * bridge call (including `ui.pickFile`, which normally precedes an upload)
   * keeps its ordinary `delayMs`-based timing. Defaults to false, in which
   * case `backend.uploadFile` behaves exactly as before this option existed. */
  holdUploads?: boolean;
  /** Contract v9: the `durationSec` `fs.probeMediaInfo` resolves with (for the
   * IC-LoRA/A2V source cards' `12.3s` readout). Omitted -> `0` (the "unknown"
   * value native reports when there's no edit handle / `get_media_info` fails).
   * `probeMediaInfoWidth`/`probeMediaInfoHeight` likewise default to `0`. */
  probeMediaInfoDurationSec?: number;
  probeMediaInfoWidth?: number;
  probeMediaInfoHeight?: number;
  /** Contract v15: the `fps` `fs.probeMediaInfo` resolves with (the raw rate,
   * e.g. `29.97`). Omitted -> `0`, native's "unknown". */
  probeMediaInfoFps?: number;
  /** Contract v7: when true, `requestWithFiles(..., "ui.resolveDroppedFiles", ...)`
   * rejects instead of resolving (simulates the native drop-resolution round
   * trip failing — `useFileDrop`'s `dnd.resolveFailed` error path). Resolving
   * to an empty `files: []` (the other failure shape `useFileDrop` must
   * handle) needs no option — it happens naturally when the dropped `files`
   * array itself is empty or contains no `.name`-bearing entries. */
  failResolveDroppedFiles?: boolean;
  /** V2V Join: the `source_normalized` flag `POST /jobs/{id}/join` returns
   * (default true, matching the previous fixed response). Set false to model a
   * join where the source needed no re-encode. */
  joinSourceNormalized?: boolean;
  /** V2V Join: the `source_fps` `POST /jobs/{id}/join` returns (default 24,
   * matching the previous fixed response). `null` models an unprobeable source. */
  joinSourceFps?: number | null;
  /** Alpha Gen 第 3 弾: when true, `POST /jobs/{id}/alpha/rgba | chroma`
   * answers 503 `ALPHA_OUTPUT_FAILED` (the server's ffmpeg failing) and records
   * nothing. */
  failAlphaOutput?: boolean;
  /** How much of the `LTX25` base model this fixture
   * server has on disk, which decides what picking it in the header dropdown
   * does. `"full"` (default) → a complete install, and the load succeeds.
   * `"partial"` → `present: true, installed: false`, so the WebUI does call
   * the server and gets a 422 `MODEL_FILE_MISSING` naming the first missing
   * category. `"none"` → `present: false`, so the WebUI short-circuits with
   * the `install-LTX25.bat` guidance and never issues a request. `LTX23` is
   * always fully installed. */
  ltx25Install?: "none" | "partial" | "full";
  /** How much of the `MiniMaxH3` base model this fixture
   * server has on disk — the same three states as {@link ltx25Install}, read
   * independently of it. `"full"` (default) → it loads. */
  h3Install?: "none" | "partial" | "full";
  /** Contract v12 (§3-54 物体追尾): the summary `timeline.trackObject`
   * resolves with, merged over the default (120 frames, 120 keyframes, no lost
   * ranges, 5s, not cancelled). `lostRanges` are AviUtl2 ABSOLUTE frame
   * numbers, exactly as native sends them (contract v12) — the WebUI displays
   * them verbatim. */
  trackObjectResult?: Partial<ResultOf<"timeline.trackObject">>;
  /** Contract v12: the `timeline.trackProgress` pushes `timeline.trackObject`
   * emits, in order, BEFORE it resolves. Emitting them from inside the handler
   * (rather than leaving the test to `emit()` them by hand) is what makes the
   * ordering real: in production the pushes always arrive while the promise is
   * still pending, and a panel that only worked when they arrived afterwards
   * would pass a hand-driven test and fail on the real bridge. Defaults to
   * none. */
  trackProgressFrames?: readonly TimelineTrackProgressData[];
  /** Contract v12: when set, `timeline.trackObject` rejects with this code
   * instead of resolving. Any string is allowed on purpose — the backend's own
   * codes (`TRACK_UNAVAILABLE`, …) reach this method too, and the panel's
   * "unknown code shown verbatim" path needs to be reachable from a test. */
  trackObjectError?: string;
  /** Contract v13 (台帳 §3-55 Inpainting): the summary
   * `timeline.renderMaskVideo` resolves with, merged over the default (a path
   * under the fixture's `masks\` folder at the project's own 1920×1080 and 121
   * frames). */
  renderMaskVideoResult?: Partial<ResultOf<"timeline.renderMaskVideo">>;
  /** Contract v13: the `timeline.maskProgress` pushes
   * `timeline.renderMaskVideo` emits, in order, BEFORE it resolves — emitted
   * from inside the handler for the same "the ordering is real" reason
   * {@link MockBridgeOptions.trackProgressFrames} is. Defaults to none. */
  maskProgressFrames?: readonly TimelineMaskProgressData[];
  /** Contract v13: when set, `timeline.renderMaskVideo` rejects with this code
   * instead of resolving. Any string is allowed, like
   * {@link MockBridgeOptions.trackObjectError} — the three native codes
   * (`MASK_BUSY`/`MASK_SEED_INVALID`/`MASK_FAILED`) each have their own
   * sentence in the panel, and everything else has to reach the generic one. */
  renderMaskVideoError?: string;
  /** 台帳 §1-77 B: when true, this fixture server behaves as if it were still
   * loading a model, so `POST /pipeline/unload` answers 409
   * `PIPELINE_LOADING` (after the `JOB_BUSY` check). `handlePipelineLoad`
   * finishes synchronously, so this flag is the only way to reproduce that
   * state. Defaults to false. */
  pipelineLoading?: boolean;
}

/** Contract v5 default `timeline.getSelection` snapshot — a single selected
 * video object spanning frames 0..120 on layer 1, with project rate/scale/
 * sampleRate matching `DEFAULT_EDIT_INFO` so frame<->time math lines up.
 * `mediaWidth`/`mediaHeight` carry the object's real resolution (a video here,
 * so a concrete 1920×1080); an audio/shape object would report `0` (unknown). */
const DEFAULT_SELECTION: ResultOf<"timeline.getSelection"> = {
  hasRange: true,
  rangeStart: 0,
  rangeEnd: 120,
  selected: [
    {
      layer: 1,
      frameStart: 0,
      frameEnd: 120,
      effectName: "動画ファイル",
      filePath: "C:\\Users\\mock\\Videos\\clip.mp4",
      objectName: "clip",
      textContent: null,
      mediaWidth: 1920,
      mediaHeight: 1080,
      mediaDurationSec: 0,
      // Contract v10 (§1-6). The defaults mirror native's: no playback range
      // read (so `decideSourceTrim` skips and the upload stays whole-file),
      // neutral speed, no loop, a single section. A test that wants a trim to
      // fire overrides these through `MockBridgeOptions.selection`.
      playbackStartSec: 0,
      playbackEndSec: 0,
      hasPlaybackRange: false,
      playbackSpeed: 1,
      loopPlay: false,
      sectionCount: 1,
      // Contract v11 (§3-13). 60 is deliberately neither the project fps (30,
      // `DEFAULT_EDIT_INFO.rate`) nor the config default (24) — a consumer
      // that reads the wrong one back cannot pass a test that checks for 60.
      mediaFps: 60,
    },
  ],
  cursorFrame: DEFAULT_EDIT_INFO.frame,
  cursorLayer: 1,
  rate: DEFAULT_EDIT_INFO.rate,
  scale: DEFAULT_EDIT_INFO.scale,
  sampleRate: DEFAULT_EDIT_INFO.sampleRate,
};

/** Dev/test-only extension of `NativeBridge`: `emit` lets a test drive a
 * native-initiated event (e.g. `timeline.menuInvoked`) through the same `on`
 * subscription path the real WebView2 bridge uses. */
export interface MockBridge extends NativeBridge {
  emit(event: string, data: unknown): void;
  /** Test-determinism knob paired with `MockBridgeOptions.holdUploads`:
   * resolves the pending `backend.uploadFile` gate, letting any in-flight
   * (and all future) upload calls proceed. A harmless no-op if
   * `holdUploads` wasn't set. */
  releaseUploads(): void;
}

/** 1x1 transparent PNG, base64-encoded — the mock's canned `ui.makeThumbnail`
 * output (real thumbnails come from native's WIC-based downscale; the mock
 * only needs to exercise the data-URL-shaped contract, not real pixels). */
/** 素材（末尾）: what a MEASURED `/upload/video` reports when a test doesn't say
 * otherwise — 300 frames at 24fps, i.e. a comfortable 12.5-second material.
 * Since the window-internal mode (2026-08-17) THERE IS NO BAND DERIVATION any
 * more: the anchor is a fixed 8 frames and the only length rule left is the
 * 9-frame minimum (8 + the causal VAE's primer). 300 stays because it is an
 * ordinary material that clears that minimum with room to spare, keeping the
 * out-of-the-box dev experience (drag a video onto the end card) the valid one. */
const DEFAULT_UPLOAD_VIDEO_FRAME_COUNT = 300;
const DEFAULT_UPLOAD_VIDEO_FPS = 24;

/** §3-164: the fixed `comment` `POST /utils/mp4-info` answers with — a small
 * metadata.json-shaped object, pretty-printed the way the backend's
 * `recipe_text` writes it (2-space indent). Exported so tests can assert the
 * textarea shows it verbatim. */
export const MOCK_MP4_INFO_COMMENT = JSON.stringify(
  {
    job_id: "mock-job-0001",
    mode: "t2v",
    request: {
      prompt: "a cat riding a skateboard",
      width: 768,
      height: 512,
      num_frames: 121,
      frame_rate: 24,
      seed: 42,
    },
    output: { path: "outputs/mock-job-0001/output.mp4" },
  },
  null,
  2,
);

const MOCK_THUMBNAIL_DATA_URL =
  "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";

/**
 * Dev-time stand-in for the native bridge, used when the app runs in a plain
 * browser (no `window.chrome.webview`), e.g. `npm run dev` or unit tests.
 * Mirrors contract v1/v2's success/error shapes but skips the postMessage
 * transport entirely — it resolves/rejects promises directly.
 *
 * `backend.request` is a self-contained fixture store (queued->running->
 * completed job simulation, `/status`/`/config` fixtures, a `JOB_BUSY` 409
 * while a job is in flight) — it never calls the real backend, so `npm run
 * dev` works with no backend process running at all.
 */
export function createMockBridge(options: MockBridgeOptions = {}): MockBridge {
  const delayMs = options.delayMs ?? 200;
  const pluginVersion = options.pluginVersion ?? "0.0.0-mock";
  const runningPolls = options.runningPollCount ?? 2;

  const jobs = new Map<string, MockJobRecord>();
  let activeJobId: string | null = null;
  let jobCounter = 0;
  /** Model management (S1): the NAME used by the last successful
   * `/pipeline/load` per category, mirroring `PipelineManager.active_models`
   * server-side. All-default until a `POST /pipeline/load` with a `models`
   * block succeeds. */
  const activeModels: Record<MockModelCategory, string> = {
    transformer: "default",
    text_encoder: "default",
    video_vae: "default",
    audio: "default",
  };
  /** Multi-engine (§3-97 P6): the base model the fixture pipeline is on,
   * mirroring `PipelineManager.active_base_model`. Only a SUCCESSFUL
   * `POST /pipeline/load` moves it — a refused load leaves it put, which is
   * what lets a test assert the WebUI's selection reverted to the base model
   * still loaded rather than to a coincidence. */
  let activeBaseModel: string = MOCK_DEFAULT_BASE_MODEL;
  /** The selection each base model last loaded, mirroring the server's
   * `state.json` (`services/runtime_state.py`). A base-model switch loads the
   * target's entry (all `"default"` when it has none), and `GET /models`
   * reports it as a non-active base model's `active`. */
  const rememberedModels: Record<string, Record<MockModelCategory, string>> = {};
  // Per base model, not per "everything that is not LTX 2.3": each base model
  // follows its own install knob.
  const presentByBase: Record<string, ReadonlySet<string>> = {
    LTX25: new Set<string>(MOCK_LTX25_PRESENT_CATEGORIES[options.ltx25Install ?? "full"]),
    MiniMaxH3: new Set<string>(MOCK_LTX25_PRESENT_CATEGORIES[options.h3Install ?? "full"]),
  };
  /** Whether `baseId`'s default file for `category` is on disk in this fixture.
   * `LTX23` is always fully installed; every other base model follows the
   * {@link MockBridgeOptions.ltx25Install} knob and `MiniMaxH3` its own
   * {@link MockBridgeOptions.h3Install}. `GET /models` and
   * `POST /pipeline/load` both read it, so what the list says is installed is
   * exactly what a load will find. */
  const isDefaultFilePresent = (baseId: string, category: MockModelCategory): boolean =>
    baseId === MOCK_DEFAULT_BASE_MODEL || (presentByBase[baseId]?.has(category) ?? false);
  /** Mutable backend URL, seeded from `options.baseUrl` — `settings.set`
   * (contract v4, M7b) updates this in place, and `backend.getBaseUrl`
   * reflects the current value so a saved settings change is immediately
   * visible to anything building a direct `<video src>`/`<img src>` URL. */
  let currentBaseUrl = options.baseUrl ?? "http://127.0.0.1:18620";
  /** Contract v6: virtual filesystem backing `fs.*`/`backend.downloadVideo`'s
   * `destDir`/`noClobber` extension. Defaults to a fresh empty `MockFs` when
   * `options.fs` is omitted. */
  const mockFs: MockFs = options.fs ?? createMockFs();

  const wait = (): Promise<void> =>
    new Promise((resolve) => setTimeout(resolve, delayMs));

  /** Test-determinism knob: when `options.holdUploads` is set, this promise
   * never settles on its own — only `releaseUploads()` (exposed on the
   * returned bridge, below) resolves it. `request()` awaits it instead of
   * `wait()` for `backend.uploadFile` calls specifically, so a test can hold
   * an upload open indefinitely rather than racing a real setTimeout. */
  let resolveUploadGate: (() => void) | null = null;
  const uploadGate: Promise<void> | null = options.holdUploads
    ? new Promise<void>((resolve) => {
        resolveUploadGate = resolve;
      })
    : null;

  async function handlePing(): Promise<ResultOf<"ping">> {
    if (options.failPing) {
      throw new BridgeError(
        "NO_EDIT_HANDLE",
        "Mock bridge: ping forced to fail (failPing option set)",
      );
    }
    return { pong: true, pluginVersion };
  }

  async function handleGetEditInfo(): Promise<ResultOf<"getEditInfo">> {
    if (options.failEditInfo) {
      throw new BridgeError(
        "NO_EDIT_HANDLE",
        "Mock bridge: no active AviUtl2 edit session",
      );
    }
    return { ...DEFAULT_EDIT_INFO, ...options.editInfo };
  }

  function handleStatus(): ResultOf<"backend.request"> {
    const active = activeJobId ? jobs.get(activeJobId) : undefined;
    const activeNonTerminal =
      active !== undefined && isNonTerminal(deriveJobFields(active.pollCount, runningPolls, active.forcedTerminal).status);

    let completed = 0;
    let failed = 0;
    for (const job of jobs.values()) {
      const status = deriveJobFields(job.pollCount, runningPolls, job.forcedTerminal).status;
      if (status === "completed") completed += 1;
      if (status === "failed" || status === "cancelled") failed += 1;
    }

    return {
      status: 200,
      body: {
        server: "running",
        version: "0.4.0-mock",
        host: "127.0.0.1",
        port: 18620,
        pipeline_loaded: true,
        pipeline_type: "distilled",
        // Multi-engine (§3-97 P6): the pipeline's own state machine
        // (`unloaded`/`loading`/`ready`/`running`/`error`). The fixture
        // pipeline is always loaded and its loads are instantaneous, so it
        // only ever reports the two settled states — a test that needs the
        // `loading` badge builds its own `/status` body.
        state: activeNonTerminal ? "running" : "ready",
        base_model: activeBaseModel,
        gpu: {
          available: true,
          name: "NVIDIA GeForce RTX 4070 Ti SUPER (mock)",
          vram_total_mb: 16375,
          vram_used_mb: 1288,
          vram_free_mb: 15087,
        },
        vram_optimization: {
          low_vram_mode: true,
          low_vram_profile: "16gb_safe",
          fp8_transformer: true,
          cpu_offload_text_encoder: true,
          vae_tiling: true,
          attention_tiling: false,
          block_swap: true,
          low_vram_disabled_required: false,
        },
        queue: {
          mode: "single_job_in_memory",
          pending: 0,
          running: activeNonTerminal ? 1 : 0,
          completed,
          failed,
        },
        // Acceleration capability block (backend §43, 2026-07-31). The mock
        // reports sage as AVAILABLE — that is the interesting state for the
        // UI (the Settings panel's sage button is selectable), and without it
        // here every unit test would only ever exercise the "unknown" branch
        // of `sageAvailability`. Tests that need the unavailable state
        // construct their own /status body.
        acceleration: {
          attention_backends: ["sdpa", "sage"],
          sage_available: true,
          // 裁定 113: reported AVAILABLE for `sage_available`'s reason — the
          // Settings panel's Spark-H3 button is selectable. Tests that need the
          // unavailable state construct their own /status body.
          spark_h3_available: true,
        },
        // Object-tracking capability block (§3-54, 2026-09-11). Reported as
        // AVAILABLE for the same reason `sage_available` is: that is the state
        // the UI actually does something in, and a fixture that always said
        // "not installed" would leave the Toolbox panel permanently greyed in
        // every test that renders the shell. There is no knob for the other
        // states here because nothing can reach one: `AppShell` polls `/status`
        // through the app-wide singleton client, not through an injected bridge
        // (`useServerStatus` takes neither), so a test that needs an
        // unavailable server stubs that singleton instead — see
        // `App.trackRoute.test.tsx`.
        tracking: { available: true },
        // Ruling 118 ④: whether each pi-H3 choice's file is installed — a
        // top-level block in the `tracking` shape. All four INSTALLED, for
        // `tracking`'s reason (every Fast VAE button selectable), and with no
        // knob for the same reason as above; the Settings panel's tests that
        // need a missing version hand the panel their own /status body.
        pi_h3: { available: { "4steps": true, "2steps": true, v15_4steps: true, v15_2steps: true } },
      },
    };
  }

  function handleConfig(): ResultOf<"backend.request"> {
    return { status: 200, body: MOCK_CONFIG_BODY };
  }

  function handleLoras(): ResultOf<"backend.request"> {
    // 台帳 §1-104: the real server scans a directory per base model (the
    // descriptor's `lora_dir`, else the config's) and says which. The fixture
    // keeps ONE list for every base model; only the reported directory moves.
    const activeFamily = MOCK_BASE_MODELS.find((b) => b.id === activeBaseModel)?.engine_family ?? "ltx";
    const loraDir = activeFamily === "h3" ? "models/MiniMaxH3/LoRA" : "models/LTX23/StyleLoRA";
    return { status: 200, body: { loras: MOCK_LORAS, lora_dir: loraDir } };
  }

  function handleLorasReload(): ResultOf<"backend.request"> {
    const styles = MOCK_LORAS.filter((l) => l.kind === "style").length;
    const controls = MOCK_LORAS.filter((l) => l.kind === "control").length;
    return { status: 200, body: { total: MOCK_LORAS.length, styles, controls } };
  }

  /** `GET /models` fixture (Docs/API_REFERENCE.md §3.5). Always rescans in
   * spirit (the fixture list is static, but `active` reflects whatever the
   * last successful `/pipeline/load` set), matching the real endpoint's
   * "rescans on every call" contract closely enough for UI testing. */
  function handleModels(): ResultOf<"backend.request"> {
    // Multi-engine (§3-97 P3a): the base-model layer is built first, and the
    // legacy top-level `categories` block is then set to the ACTIVE base
    // model's own block — which is exactly what it always was back when there
    // was only one base model, so a client that only knows the old shape (the
    // Gradio UI) keeps working unchanged.
    const base_models = MOCK_BASE_MODELS.map((base) => {
      const isActive = base.id === activeBaseModel;
      const isLtx23 = base.id === MOCK_DEFAULT_BASE_MODEL;
      const present = (category: MockModelCategory) => isDefaultFilePresent(base.id, category);
      const missing = MOCK_MODEL_CATEGORIES.filter((c) => !present(c));
      return {
        id: base.id,
        display_name: base.display_name,
        engine_family: base.engine_family,
        // §1-31: the selected transformer's weight class — only the ACTIVE
        // base model carries one, exactly like the real endpoint (every other
        // entry is `null`). The fixture's transformers are all Q4_K GGUFs.
        transformer_weight_class: isActive ? "4bit" : null,
        // §1-107: the real server judges the role from the file's SHA-256; the
        // fixture has no files, so it reads the selected transformer's NAME
        // (for eyeballing the notices during development). Active H3 only.
        transformer_role: isActive && base.engine_family === "h3" ? mockTransformerRole(activeModels.transformer) : null,
        // §1-286: the real server judges the quantisation kind from the
        // file's header; the fixture's only H3 transformer is the int8
        // default. Active H3 only, like the real endpoint.
        transformer_quant_class: isActive && base.engine_family === "h3" ? "int8" : null,
        active: isActive,
        installed: missing.length === 0,
        present: missing.length < MOCK_MODEL_CATEGORIES.length,
        missing_categories: missing,
        // The display order as an ARRAY, exactly as the real endpoint sends it
        // (api/models_registry.py). `shell/useModels.ts` renders by this and
        // not by the `categories` key order below — see its
        // `resolveCategoryOrder`.
        category_order: [...MOCK_MODEL_CATEGORIES],
        // §3-98 P5: additive, always present, `[]` where there is nothing to
        // report — matching the real endpoint, which emits the key for every
        // base model precisely so "absent" and "empty" stay different facts.
        unsupported_features: [...(MOCK_UNSUPPORTED_FEATURES[base.id] ?? [])],
        // The numeric rules, per engine family.
        constraints: MOCK_CONSTRAINTS_BY_FAMILY[base.engine_family] ?? null,
        categories: Object.fromEntries(
          MOCK_MODEL_CATEGORIES.map((category) => [
            category,
            {
              default: "default",
              // Only the active base model has a live selection; every other
              // one is listed at the selection it last loaded.
              active: isActive ? activeModels[category] : (rememberedModels[base.id]?.[category] ?? "default"),
              entries: isLtx23
                ? MOCK_MODEL_ENTRIES[category]
                : [
                    {
                      name: "default",
                      path: `models/${base.id}/${category}/default.gguf`,
                      is_default: true,
                      exists: present(category),
                      source: "config" as const,
                    },
                  ],
            },
          ]),
        ),
      };
    });

    const activeBlock = base_models.find((b) => b.active) ?? base_models[0];
    return {
      status: 200,
      body: { categories: activeBlock?.categories ?? {}, active_base_model: activeBaseModel, base_models },
    };
  }

  /** `POST /pipeline/load` fixture (Docs/API_REFERENCE.md §3.3,
   * `api/pipeline.py`'s `load_pipeline`). No/empty `models` block is the
   * legacy bodyless path (response omits `models`); a non-empty block
   * validates each category/name against the `GET /models` fixture
   * (`MODEL_NOT_FOUND` for an unknown category/name, `MODEL_FILE_MISSING` for
   * a registered name whose fixture entry has `exists: false`) before
   * committing it to `activeModels`, mirroring the server's fail-loud resolve.
   * Loading on either path while a job is active is a 409 `JOB_BUSY`, like
   * `handleGenerate`'s check (`context.job_store.has_active()` server-side;
   * the bodyless path too since 台帳 §3-280). A change of base model checks
   * the target's default files in category order (the first missing one is a
   * 422 `MODEL_FILE_MISSING`) and loads the target's last selection
   * (`rememberedModels`); categories the body names override it. */
  function handlePipelineLoad(body: object | undefined): ResultOf<"backend.request"> {
    const req = (body ?? {}) as Record<string, unknown>;
    const requested = (req.models ?? {}) as Record<string, string>;
    const requestedBase = typeof req.base_model === "string" ? req.base_model : undefined;
    const hasActiveJob = (): boolean => {
      const active = activeJobId ? jobs.get(activeJobId) : undefined;
      return (
        active !== undefined &&
        isNonTerminal(deriveJobFields(active.pollCount, runningPolls, active.forcedTerminal).status)
      );
    };

    if (Object.keys(requested).length === 0 && requestedBase === undefined) {
      // Legacy bodyless load: response shape unchanged, no `models` key, no
      // `base_model` key. Note the `base_model === undefined` half of the
      // condition — without it a `{base_model}`-only call (which is exactly
      // what the header dropdown sends) would be swallowed by this early
      // return and silently do nothing, the trap called out in
      // `Docs/MULTI_ENGINE_DESIGN.md` §5.5(a). The job guard comes first, as
      // on the server.
      if (hasActiveJob()) {
        return {
          status: 409,
          body: { error: { code: "JOB_BUSY", message: "cannot load while a job is running" } },
        };
      }
      return { status: 200, body: { pipeline_loaded: true, pipeline_type: "distilled", state: "ready" } };
    }

    // Unknown base model is rejected before the job guard, mirroring the
    // server's order (`api/pipeline.py` resolves the descriptor first).
    if (requestedBase !== undefined && !MOCK_BASE_MODELS.some((b) => b.id === requestedBase)) {
      return {
        status: 404,
        body: {
          error: {
            code: "MODEL_NOT_FOUND",
            message: `unknown model name '${requestedBase}' in category 'base_model'`,
            detail: `unknown base model; known: ${JSON.stringify(MOCK_BASE_MODELS.map((b) => b.id))}`,
          },
        },
      };
    }

    if (hasActiveJob()) {
      return {
        status: 409,
        body: { error: { code: "JOB_BUSY", message: "cannot swap models while a job is running" } },
      };
    }

    for (const [category, name] of Object.entries(requested)) {
      if (!(MOCK_MODEL_CATEGORIES as readonly string[]).includes(category)) {
        return {
          status: 404,
          body: { error: { code: "MODEL_NOT_FOUND", message: `unknown category '${category}'` } },
        };
      }
      const entries = MOCK_MODEL_ENTRIES[category as MockModelCategory];
      const entry = entries.find((e) => e.name === name);
      if (name !== "default" && !entry) {
        return {
          status: 404,
          body: { error: { code: "MODEL_NOT_FOUND", message: `unknown model name '${name}' in category '${category}'` } },
        };
      }
      if (entry && !entry.exists) {
        return {
          status: 422,
          body: {
            error: {
              code: "MODEL_FILE_MISSING",
              message: `registered model file for '${category}/${name}' is missing on disk`,
            },
          },
        };
      }
    }

    const effectiveBase = requestedBase ?? activeBaseModel;
    const baseChanged = effectiveBase !== activeBaseModel;

    if (baseChanged) {
      // A base-model change checks every category of the target, defaults
      // included, in category order, and the first default file missing on
      // disk ends the request — as `api/pipeline.py` does. Nothing is
      // committed, so `activeBaseModel` stays put and the WebUI reverts its
      // dropdown to the base model that really is loaded.
      const missing = MOCK_MODEL_CATEGORIES.find((category) => !isDefaultFilePresent(effectiveBase, category));
      if (missing !== undefined) {
        return {
          status: 422,
          body: {
            error: {
              code: "MODEL_FILE_MISSING",
              message: `registered model file for '${missing}/default' is missing on disk`,
              // The same path string `GET /models` publishes for this entry.
              detail: `registered model file missing: models/${effectiveBase}/${missing}/default.gguf`,
            },
          },
        };
      }
      // The selection does not carry over: another base model has its own
      // set of registered names. Remember where this one was left, and load
      // the target's last selection ("default" where it has none).
      rememberedModels[activeBaseModel] = { ...activeModels };
      const remembered = rememberedModels[effectiveBase];
      for (const category of MOCK_MODEL_CATEGORIES) activeModels[category] = remembered?.[category] ?? "default";
    }

    for (const [category, name] of Object.entries(requested)) {
      activeModels[category as MockModelCategory] = name;
    }
    activeBaseModel = effectiveBase;

    return {
      status: 200,
      body: {
        pipeline_loaded: true,
        pipeline_type: "distilled",
        state: "ready",
        base_model: activeBaseModel,
        models: { ...activeModels },
      },
    };
  }

  /** `POST /pipeline/unload` fixture (N4 "danger zone"). Reuses
   * `handlePipelineLoad`'s active-job guard verbatim — unloading out from
   * under a running job would be just as unsafe as swapping models under it
   * — then, when {@link MockBridgeOptions.pipelineLoading} is set, answers
   * 409 `PIPELINE_LOADING` with the server's own message/detail (台帳 §1-77
   * B), and otherwise always reports the engine as torn down. Stateless
   * beyond those two guards (no persisted "is it actually loaded right now"
   * flag exists in this fixture store — the loading state comes only from
   * the option, mirroring `handlePipelineLoad`'s own bodyless-path
   * simplicity). */
  function handlePipelineUnload(): ResultOf<"backend.request"> {
    if (activeJobId) {
      const active = jobs.get(activeJobId);
      if (active && isNonTerminal(deriveJobFields(active.pollCount, runningPolls, active.forcedTerminal).status)) {
        return {
          status: 409,
          body: { error: { code: "JOB_BUSY", message: "cannot unload the pipeline while a job is running" } },
        };
      }
    }

    if (options.pipelineLoading) {
      return {
        status: 409,
        body: {
          error: {
            code: "PIPELINE_LOADING",
            message: "The pipeline is already loading (モデルの読み込み中です)",
            detail: "現在モデルを読み込んでいます。完了までお待ちください。",
          },
        },
      };
    }

    return { status: 200, body: { pipeline_loaded: false, state: "unloaded" } };
  }

  /** §3-102: "the user actually asked for this" — the same NON-DEFAULT test the
   * real adapter's reject table applies. `null`/`undefined` never counts (the
   * WebUI sends the whole schema every time), an empty `loras` array does not
   * either, and `nag_enabled: false` is the NAG default rather than a request
   * for NAG. Everything else that is present IS a request. */
  function isChainFieldSet(value: unknown): boolean {
    if (value == null) return false;
    if (Array.isArray(value)) return value.length > 0;
    if (typeof value === "boolean") return value;
    if (typeof value === "string") return value.length > 0;
    return true;
  }

  /** §3-102: `api/errors.py`'s `feature_unsupported` envelope. The `message`
   * is reproduced verbatim (bilingual included): the WebUI shows the server's
   * own wording, so a fixture that paraphrased it would prove nothing. The
   * real `detail` differs per engine adapter (and between single and Chained),
   * so only the shape of its first sentence is copied here, with the active
   * base model's display name as the subject. */
  function featureUnsupported(feature: string, field: string): ResultOf<"backend.request"> {
    const displayName = MOCK_BASE_MODELS.find((b) => b.id === activeBaseModel)?.display_name ?? activeBaseModel;
    return {
      status: 422,
      body: {
        error: {
          code: "FEATURE_UNSUPPORTED",
          message: `'${feature}' is not supported by the selected base model (選択中のベースモデルでは使えない機能です)`,
          detail: `${displayName}は${feature}に対応していません(リクエストの${field}が既定値ではありません)。`,
        },
      },
    };
  }

  function validationError(loc: string, msg: string): ResultOf<"backend.request"> {
    return {
      status: 422,
      body: {
        error: {
          code: "VALIDATION_ERROR",
          message: "Request validation failed",
          detail: [{ loc: ["body", loc], msg, type: "value_error" }],
        },
      },
    };
  }

  function handleGenerate(body: object | undefined): ResultOf<"backend.request"> {
    if (activeJobId) {
      const active = jobs.get(activeJobId);
      if (active && isNonTerminal(deriveJobFields(active.pollCount, runningPolls, active.forcedTerminal).status)) {
        return {
          status: 409,
          body: { error: { code: "JOB_BUSY", message: "Another job is already running" } },
        };
      }
    }

    const req = (body ?? {}) as Record<string, unknown>;
    // The grid, the size multiple and the fps range are the ACTIVE base
    // model's (`MOCK_CONSTRAINTS_BY_FAMILY`), so the wording and limits below
    // follow whichever base model is loaded.
    const activeFamily = MOCK_BASE_MODELS.find((b) => b.id === activeBaseModel)?.engine_family ?? "ltx";
    // 台帳 §3-280: H3 rejects empty/whitespace-only prompts across every mode
    // (`/generate/alpha` already fails earlier with `FEATURE_UNSUPPORTED` on H3);
    // LTX allows `""` on Inpainting and keeps `" "` passing for `/generate/alpha`.
    const prompt = typeof req.prompt === "string" ? req.prompt : "";
    if (activeFamily === "h3") {
      if (prompt.trim().length < 1) {
        return validationError("prompt", "prompt must not be empty on MiniMax H3");
      }
    } else if (req.inpaint == null && prompt.length < 1) {
      return validationError("prompt", "String should have at least 1 character");
    }
    const rules = MOCK_CONSTRAINTS_BY_FAMILY[activeFamily] ?? MOCK_LTX_CONSTRAINTS;
    const dim = rules.dimension_multiple;
    const width = req.width;
    if (typeof width === "number" && (width % dim !== 0 || width < 256 || width > 4096)) {
      return validationError("width", `width must be a multiple of ${dim} in [256, 4096]`);
    }
    const height = req.height;
    if (typeof height === "number" && (height % dim !== 0 || height < 128 || height > 4096)) {
      return validationError("height", `height must be a multiple of ${dim} in [128, 4096]`);
    }
    const grid = rules.num_frames;
    const numFrames = req.num_frames;
    if (
      typeof numFrames === "number" &&
      ((numFrames - grid.offset) % grid.step !== 0 || numFrames < grid.min || numFrames > grid.max)
    ) {
      return validationError(
        "num_frames",
        `num_frames must be ${grid.step}n+${grid.offset} in [${grid.min}, ${grid.max}]`,
      );
    }
    const frameRate = req.frame_rate;
    if (typeof frameRate === "number" && (frameRate < rules.frame_rate.min || frameRate > rules.frame_rate.max)) {
      return validationError(
        "frame_rate",
        `frame_rate must be in [${rules.frame_rate.min}, ${rules.frame_rate.max}]`,
      );
    }
    if (rules.sampling) {
      const sampling = rules.sampling;
      const checks: [string, unknown, { min: number; max: number }][] = [
        ["num_inference_steps", req.num_inference_steps, sampling.num_inference_steps],
        ["shift_video", req.shift_video, sampling.shift_video],
        ["shift_audio", req.shift_audio, sampling.shift_audio],
      ];
      for (const [field, value, range] of checks) {
        if (typeof value === "number" && (value < range.min || value > range.max)) {
          return validationError(field, `${field} must be in [${range.min}, ${range.max}]`);
        }
      }
    }
    // NAG (2026-07-28): mirrors the real backend's 422 for "enabled but no
    // negative prompt" (`shell/nagSettings.ts`'s `isNagNegativeEmpty` is the
    // client-side pre-check for the same rule; this is the server-side echo).
    if (req.nag_enabled === true && String(req.negative_prompt ?? "").trim() === "") {
      return validationError("negative_prompt", "negative_prompt must not be empty when nag_enabled is true");
    }
    // A base model declaring `nag` refuses the NAG method and takes VSF.
    if ((MOCK_UNSUPPORTED_FEATURES[activeBaseModel] ?? []).includes("nag") && isNagMethodRequest(req)) {
      return featureUnsupported("nag", "nag_enabled");
    }

    // §1-107: LTX engines refuse `references` (the server's REJECT_TABLE row);
    // H3 checks the shape only and lets the body through (stored as sent).
    if (req.references != null) {
      if ((MOCK_UNSUPPORTED_FEATURES[activeBaseModel] ?? []).includes("references")) {
        return {
          status: 422,
          body: {
            error: {
              code: "FEATURE_UNSUPPORTED",
              message:
                "'references' is not supported by the selected base model (選択中のベースモデルでは使えない機能です)",
            },
          },
        };
      }
      const shapeError = mockReferencesShapeError(req.references);
      if (shapeError !== null) return validationError("references", shapeError);
    }

    // H3 A2V: LTX engines refuse `source_audio` on the single route (the
    // server's REJECT_TABLE row); H3 accepts it and lets the body through.
    if (req.source_audio != null && (MOCK_UNSUPPORTED_FEATURES[activeBaseModel] ?? []).includes("source_audio")) {
      return {
        status: 422,
        body: {
          error: {
            code: "FEATURE_UNSUPPORTED",
            message:
              "'source_audio' is not supported by the selected base model (選択中のベースモデルでは使えない機能です)",
            detail: "単発の A2V は MiniMax H3 専用です。LTX の A2V は Chained の音声で使えます。",
          },
        },
      };
    }
    // §1-126: the single route's `source_audio` shape (`{audio_id, strength}`,
    // `strength` optional like the real schema's default), through the chain
    // clip's checker: the single route never sends `offset_frames`, and one
    // that arrives anyway is only shape-checked. Length is not checked.
    if (req.source_audio != null) {
      const shapeError = mockClipSourceAudioShapeError(req.source_audio);
      if (shapeError !== null) return validationError("source_audio", shapeError);
    }

    // Ruling 107: pi-H3. LTX engines refuse any choice but "off" (the
    // server's REJECT_TABLE row); H3 refuses an explicit sampling value that
    // differs from the choice's (`prefill_request`, a VALIDATION_ERROR) and
    // fills an omitted one — the fixture only stores the body as sent, so the
    // fill has nothing to do here.
    const piH3 = req.pi_h3;
    if (piH3 != null && piH3 !== "off") {
      if ((MOCK_UNSUPPORTED_FEATURES[activeBaseModel] ?? []).includes("pi_h3")) {
        return {
          status: 422,
          body: {
            error: {
              code: "FEATURE_UNSUPPORTED",
              message: "'pi_h3' is not supported by the selected base model (選択中のベースモデルでは使えない機能です)",
              detail: "pi-H3 は MiniMax H3 専用です。LTX では使えません。",
            },
          },
        };
      }
      const choice = rules.pi_h3?.[piH3 as "4steps" | "2steps" | "v15_4steps" | "v15_2steps"];
      if (choice) {
        for (const field of ["num_inference_steps", "shift_video", "shift_audio"] as const) {
          const given = req[field];
          if (typeof given === "number" && given !== choice[field]) {
            // `request_validation_failed`'s shape: `loc ["body"]` (a model-level
            // ValueError), not a field location.
            return {
              status: 422,
              body: {
                error: {
                  code: "VALIDATION_ERROR",
                  message: "Request validation failed",
                  detail: [
                    {
                      loc: ["body"],
                      msg: `Value error, ${field}=${given} differs from the value pi_h3="${piH3}" uses (${field}=${choice[field]})`,
                      type: "value_error",
                    },
                  ],
                },
              },
            };
          }
        }
      }
    }

    // Sol-H3-VAE (2026-11-24): LTX engines refuse a `true` (the server's
    // REJECT_TABLE row); H3 refuses it together with a pi-H3 choice
    // (`prefill_request`, a VALIDATION_ERROR of the shape above).
    if (req.sol_vae === true) {
      if ((MOCK_UNSUPPORTED_FEATURES[activeBaseModel] ?? []).includes("sol_vae")) {
        return {
          status: 422,
          body: {
            error: {
              code: "FEATURE_UNSUPPORTED",
              message: "'sol_vae' is not supported by the selected base model (選択中のベースモデルでは使えない機能です)",
              detail: "Sol-H3-VAE は MiniMax H3 専用です。LTX では使えません。",
            },
          },
        };
      }
      if (piH3 != null && piH3 !== "off") {
        return {
          status: 422,
          body: {
            error: {
              code: "VALIDATION_ERROR",
              message: "Request validation failed",
              detail: [
                {
                  loc: ["body"],
                  msg: `Value error, pi_h3="${piH3}" と sol_vae=true は同時に指定できません。`,
                  type: "value_error",
                },
              ],
            },
          },
        };
      }
    }

    // 裁定 113: LTX engines refuse a `true` (the server's REJECT_TABLE row).
    if (req.spark_h3 === true && (MOCK_UNSUPPORTED_FEATURES[activeBaseModel] ?? []).includes("spark_h3")) {
      return {
        status: 422,
        body: {
          error: {
            code: "FEATURE_UNSUPPORTED",
            message: "'spark_h3' is not supported by the selected base model (選択中のベースモデルでは使えない機能です)",
            detail: "Spark-H3 は MiniMax H3 専用です。LTX では使えません。",
          },
        },
      };
    }

    // 台帳 §1-297: LTX engines refuse a `true` (the server's REJECT_TABLE row).
    if (
      req.keep_reference_latents === true &&
      (MOCK_UNSUPPORTED_FEATURES[activeBaseModel] ?? []).includes("keep_reference_latents")
    ) {
      return {
        status: 422,
        body: {
          error: {
            code: "FEATURE_UNSUPPORTED",
            message:
              "'keep_reference_latents' is not supported by the selected base model (選択中のベースモデルでは使えない機能です)",
            detail: "参照素材の符号化結果の保持（keep_reference_latents）は MiniMax H3 専用です。LTX では使えません。",
          },
        },
      };
    }

    // 台帳 §1-303: LTX engines refuse a `true` (the server's REJECT_TABLE row).
    if (
      req.te_combined_read === true &&
      (MOCK_UNSUPPORTED_FEATURES[activeBaseModel] ?? []).includes("te_combined_read")
    ) {
      return {
        status: 422,
        body: {
          error: {
            code: "FEATURE_UNSUPPORTED",
            message:
              "'te_combined_read' is not supported by the selected base model (選択中のベースモデルでは使えない機能です)",
            detail: "テキストエンコーダーのまとめ読み（te_combined_read）は MiniMax H3 専用です。LTX では使えません。",
          },
        },
      };
    }

    jobCounter += 1;
    const id = `mock-job-${jobCounter}-${Math.random().toString(36).slice(2, 8)}`;
    const forcedTerminal = prompt.includes("__MOCK_FAIL__")
      ? "failed"
      : prompt.includes("__MOCK_CANCEL__")
        ? "cancelled"
        : undefined;
    const record: MockJobRecord = {
      id,
      request: req,
      createdAt: nowIso(),
      pollCount: 0,
      isV2V: false,
      joinedAt: null,
      ...(forcedTerminal ? { forcedTerminal } : {}),
    };
    jobs.set(id, record);
    activeJobId = id;

    return { status: 202, body: { job_id: id, status: "queued", created_at: record.createdAt } };
  }

  /** Alpha Gen 第 2 弾: `POST /generate/alpha` fixture (Docs/API_REFERENCE.md
   * §5.5). The checks run in the server's order, as far as a fixture without a
   * real file can follow it: engine scope first (a base model other than
   * LTX 2.5 → 422 `FEATURE_UNSUPPORTED`, the server's `alpha_gen_unsupported`
   * envelope with `api/errors.py`'s `ALPHA_GEN_UNSUPPORTED_DETAIL`), then
   * the body (`reference_video_id` present, `num_frames` 8n+1 in [9, 145] →
   * 422 `VALIDATION_ERROR`). It then builds the SAME internal request the
   * server builds — the one-space prompt, the pinned `alpha-gen` LoRA at 1.0,
   * a 64-grid canvas (from the probe options when given) — and hands it to
   * {@link handleGenerate}, which needs a prompt and runs the shared busy
   * check and job bookkeeping. The fps comes from the probe options too
   * (rounded like the server's `floor(x + 0.5)`); the server measures it. */
  function handleGenerateAlpha(body: object | undefined): ResultOf<"backend.request"> {
    if ((MOCK_UNSUPPORTED_FEATURES[activeBaseModel] ?? []).includes("alpha_gen")) {
      return {
        status: 422,
        body: {
          error: {
            code: "FEATURE_UNSUPPORTED",
            message: "'alpha_gen' is not supported by the selected base model (選択中のベースモデルでは使えない機能です)",
            detail: "選択中のベースモデルは Alpha Gen に対応していません。ベースモデルに「LTX 2.5」を選んでください。",
          },
        },
      };
    }
    const req = (body ?? {}) as Record<string, unknown>;
    const referenceId = req.reference_video_id;
    if (typeof referenceId !== "string" || referenceId.length < 1) {
      return validationError("reference_video_id", "String should have at least 1 character");
    }
    const numFrames = req.num_frames;
    if (typeof numFrames !== "number" || (numFrames - 1) % 8 !== 0 || numFrames < 9 || numFrames > 145) {
      return validationError("num_frames", "num_frames must be 8n+1 (9-145)");
    }
    const ceil64 = (side: number): number => Math.ceil(side / 64) * 64;
    const width = (options.probeMediaInfoWidth ?? 0) > 0 ? ceil64(options.probeMediaInfoWidth ?? 0) : 1280;
    const height = (options.probeMediaInfoHeight ?? 0) > 0 ? ceil64(options.probeMediaInfoHeight ?? 0) : 768;
    const fps = options.probeMediaInfoFps ?? 0;
    const passThrough = Object.fromEntries(
      [
        "attention_backend",
        "block_swap_prefetch",
        "keep_resident",
        "keep_resident_embeddings",
        "fused_gguf_dequant_kernel",
      ]
        .filter((key) => key in req)
        .map((key) => [key, req[key]]),
    );
    const accepted = handleGenerate({
      prompt: " ",
      loras: [{ name: "alpha-gen", strength: 1.0 }],
      reference_video_id: referenceId,
      width,
      height,
      num_frames: numFrames,
      frame_rate: fps > 0 ? Math.floor(fps + 0.5) : 24,
      seed: typeof req.seed === "number" ? req.seed : -1,
      ...passThrough,
      alpha_gen: {
        window_start_sec: typeof req.window_start_sec === "number" ? req.window_start_sec : 0,
        one_stage: req.light_mode !== true,
      },
    });
    // Alpha Gen 第 3 弾: mark the new record as an Alpha Gen job (no exit
    // outputs yet).
    const acceptedId = (accepted.body as { job_id?: unknown } | null)?.job_id;
    const created = accepted.status === 202 && typeof acceptedId === "string" ? jobs.get(acceptedId) : undefined;
    if (created) created.alphaOutputs = { rgba: null, chroma: {} };
    return accepted;
  }

  /** Alpha Gen 第 3 弾: the checks `POST /jobs/{id}/alpha/rgba | chroma` and
   * the three `GET .../alpha/...` routes share — unknown job 404, not an Alpha
   * Gen job 422 `JOB_NOT_ALPHA`, not completed 409 `VIDEO_NOT_READY`. Returns
   * the record's outputs, or the error response. */
  function alphaOutputsOrError(jobId: string): { outputs: MockAlphaOutputs } | { error: ResultOf<"backend.request"> } {
    const job = jobs.get(jobId);
    if (!job) return { error: jobNotFound(jobId) };
    if (job.alphaOutputs === undefined) {
      return {
        error: {
          status: 422,
          body: { error: { code: "JOB_NOT_ALPHA", message: "job is not an Alpha Gen job (nothing to composite)" } },
        },
      };
    }
    if (deriveJobFields(job.pollCount, runningPolls, job.forcedTerminal).status !== "completed") {
      return { error: { status: 409, body: { error: { code: "VIDEO_NOT_READY", message: "Video is not ready yet" } } } };
    }
    return { outputs: job.alphaOutputs };
  }

  /** Alpha Gen 第 3 弾: `POST /jobs/{id}/alpha/rgba | chroma` fixture
   * (Docs/ALPHAGEN_DESIGN.md §10). Validates the thresholds the way
   * `AlphaThresholds` does (integers 0-255, transparent <= opaque; defaults
   * 7 / 248) and the color against the eight names, then records them —
   * `reused: true` when the same thresholds (and color) were already recorded,
   * as the server reuses the file. `failAlphaOutput` → 503. */
  function handleAlphaOutput(
    kind: "rgba" | "chroma",
    jobId: string,
    body: object | undefined,
  ): ResultOf<"backend.request"> {
    const found = alphaOutputsOrError(jobId);
    if ("error" in found) return found.error;
    const { outputs } = found;
    const req = (body ?? {}) as Record<string, unknown>;
    const transparent = req.transparent_threshold ?? 7;
    const opaque = req.opaque_threshold ?? 248;
    if (typeof transparent !== "number" || !Number.isInteger(transparent) || transparent < 0 || transparent > 255) {
      return validationError("transparent_threshold", "Input should be an integer between 0 and 255");
    }
    if (typeof opaque !== "number" || !Number.isInteger(opaque) || opaque < 0 || opaque > 255) {
      return validationError("opaque_threshold", "Input should be an integer between 0 and 255");
    }
    if (transparent > opaque) {
      return validationError("transparent_threshold", "transparent_threshold must be <= opaque_threshold");
    }
    const thresholds: MockAlphaThresholds = { transparent_threshold: transparent, opaque_threshold: opaque };
    let color: string | null = null;
    if (kind === "chroma") {
      if (typeof req.color !== "string" || !MOCK_ALPHA_CHROMA_COLORS.includes(req.color)) {
        return validationError("color", "Input should be one of the eight color names");
      }
      color = req.color;
    }
    if (options.failAlphaOutput) {
      return {
        status: 503,
        body: { error: { code: "ALPHA_OUTPUT_FAILED", message: "Alpha Gen output failed", detail: "mock: ffmpeg failed" } },
      };
    }
    const previous = color === null ? outputs.rgba : outputs.chroma[color];
    const reused =
      previous != null &&
      previous.transparent_threshold === thresholds.transparent_threshold &&
      previous.opaque_threshold === thresholds.opaque_threshold;
    if (color === null) outputs.rgba = thresholds;
    else outputs.chroma[color] = thresholds;
    return {
      status: 200,
      body: {
        job_id: jobId,
        kind,
        color,
        ...thresholds,
        path: color === null ? `outputs/${jobId}/rgba.mov` : `outputs/${jobId}/chroma_${color}.mp4`,
        reused,
      },
    };
  }

  /** Alpha Gen 第 3 弾: `GET /jobs/{id}/alpha/rgba | preview | chroma/{color}`
   * fixture. 200 with {@link MOCK_VIDEO_BYTES} once the output was made (the
   * preview is made with the MOV), else 404 `ALPHA_OUTPUT_NOT_READY`. */
  function handleGetAlphaOutput(jobId: string, color: string | null): ResultOf<"backend.request"> {
    const found = alphaOutputsOrError(jobId);
    if ("error" in found) return found.error;
    const made = color === null ? found.outputs.rgba !== null : found.outputs.chroma[color] !== undefined;
    if (!made) {
      return {
        status: 404,
        body: {
          error: {
            code: "ALPHA_OUTPUT_NOT_READY",
            message: "alpha output has not been created yet (POST /jobs/{job_id}/alpha/rgba or /alpha/chroma first)",
          },
        },
      };
    }
    return { status: 200, body: MOCK_VIDEO_BYTES };
  }

  /** M6: `POST /generate/chain` fixture (Docs/API_REFERENCE.md §3.13). Keeps
   * validation intentionally light (prompt + clip-count shape only) — the
   * WebUI's own client-side validation (`modes/chained/chainUtils.ts`) is what
   * the M6 task brief asks to unit-test in depth; this fixture only needs to
   * prove the 202/`num_clips` contract and drive a believable clip/clip_count
   * progression via `deriveClipFields` above. */
  function handleGenerateChain(body: object | undefined): ResultOf<"backend.request"> {
    if (activeJobId) {
      const active = jobs.get(activeJobId);
      if (active && isNonTerminal(deriveJobFields(active.pollCount, runningPolls, active.forcedTerminal).status)) {
        return {
          status: 409,
          body: { error: { code: "JOB_BUSY", message: "Another job is already running" } },
        };
      }
    }

    const req = (body ?? {}) as Record<string, unknown>;

    // §3-102: the engine-scope refusal, BEFORE any request validation — the
    // real server rejects an unsupported feature ahead of everything else, so
    // the user is never sent to fix a clip count on a request that could not
    // have run anyway. Driven by the ACTIVE base model's own declared list
    // (`MOCK_UNSUPPORTED_FEATURES`), never by a hard-coded base-model id —
    // which is what let LTX 2.3 join the mechanism with 台帳 §3-114
    // (2026-09-03) without a line changing here: until then 2.3 declared
    // nothing and this loop could not fire for it at all; now it declares
    // `keep_resident_embeddings` and the loop fires on that one field.
    const activeUnsupported = new Set(MOCK_UNSUPPORTED_FEATURES[activeBaseModel] ?? []);
    // A base model that declares `chain`
    // refuses the whole endpoint, like the real adapter's `reject_chain` —
    // decided by the declared list alone, as every row below is.
    if (activeUnsupported.has("chain")) return featureUnsupported("chain", "clips");
    for (const { field, feature, isSet } of MOCK_CHAIN_FEATURE_FIELDS) {
      if (!activeUnsupported.has(feature)) continue;
      // A row's own predicate when it has one, the shared "non-empty" test
      // otherwise. See the `isSet` field's own note: the shared predicate reads
      // any non-empty string as a request, which is right for an upload id and
      // wrong for an enum whose default is a word.
      const predicate: (value: unknown, req: Record<string, unknown>) => boolean = isSet ?? isChainFieldSet;
      if (!predicate(req[field], req)) continue;
      return featureUnsupported(feature, field);
    }

    const activeFamily = MOCK_BASE_MODELS.find((b) => b.id === activeBaseModel)?.engine_family ?? "ltx";
    const prompt = typeof req.prompt === "string" ? req.prompt : "";
    // 台帳 §3-280: on LTX, Retake allows an empty prompt (`""`); plain chains
    // still require at least 1 raw character (`"   "` passes). H3 checks each
    // clip's composed prompt below, mirroring `validate_chain`.
    if (activeFamily !== "h3" && req.retake == null && prompt.length < 1) {
      return validationError("prompt", "String should have at least 1 character");
    }
    const clips = Array.isArray(req.clips) ? req.clips : [];
    if (clips.length < 1 || clips.length > 24) {
      return validationError("clips", "clips must have between 1 and 24 items");
    }
    // §3-116: mirrors the real schema's clip-count exception list verbatim.
    // The source of truth is `api/models.py`'s `GenerateChainRequest` —
    // its clip-count-floor `model_validator` is a five-way `is None`
    // conjunction (all five `is None` AND `len(clips) < 2` -> reject), so any
    // ONE of these five being set makes a 1-clip chain legal: `source_video`
    // (the frozen source head IS the prior segment), `source_audio` (a single
    // clip is the whole timeline), `reference_video_id` (a 1-clip
    // reference-conditioned chain), `retake` (the single clip IS the window
    // being repaired), and `end_source` (a single clip is "a video that ends
    // with this", owner decision). This was previously out of sync here (only
    // source_video/source_audio were exempted) — see the 5-exception
    // table-driven test in mockBridge.test.ts.
    const hasSource =
      req.source_video != null ||
      req.source_audio != null ||
      req.retake != null ||
      req.reference_video_id != null ||
      req.end_source != null;
    if (!hasSource && clips.length < 2) {
      return validationError(
        "clips",
        "at least 2 clips are required when none of source_video/source_audio/retake/reference_video_id/end_source is set",
      );
    }
    // 台帳 §3-280: mirrors H3's `validate_chain` composed-prompt check.
    if (activeFamily === "h3") {
      const composePrompt = (rawClip: unknown): string => {
        const clipPrompt =
          rawClip && typeof rawClip === "object" && typeof (rawClip as { prompt?: unknown }).prompt === "string"
            ? (rawClip as { prompt: string }).prompt
            : "";
        return [prompt.trim(), clipPrompt.trim()].filter(Boolean).join(" ");
      };
      if (req.retake != null) {
        if (composePrompt(clips[0]).length < 1) {
          return validationError("prompt", "prompt must not be empty on MiniMax H3");
        }
      } else {
        for (const [i, clip] of clips.entries()) {
          if (composePrompt(clip).length < 1) {
            return validationError(`clips.${i}.prompt`, `clips[${i}]: prompt must not be empty on MiniMax H3`);
          }
        }
      }
    }
    // Sol-H3-VAE (2026-11-24): H3 refuses `sol_vae` together with a pi-H3
    // choice — the real `validate_chain` -> `prefill_request` check, after
    // the schema, with the single route's message and shape. (LTX refused
    // both fields in the loop above.)
    const chainPiH3 = req.pi_h3;
    if (req.sol_vae === true && chainPiH3 != null && chainPiH3 !== "off") {
      return {
        status: 422,
        body: {
          error: {
            code: "VALIDATION_ERROR",
            message: "Request validation failed",
            detail: [
              {
                loc: ["body"],
                msg: `Value error, pi_h3="${String(chainPiH3)}" と sol_vae=true は同時に指定できません。`,
                type: "value_error",
              },
            ],
          },
        },
      };
    }
    // §1-109: a clip's `references` (an engine that refuses them was answered
    // above) — the single route's shape check, per clip.
    for (const [i, clip] of clips.entries()) {
      const refs = (clip as { references?: unknown } | null)?.references;
      if (refs == null) continue;
      const shapeError = mockReferencesShapeError(refs);
      if (shapeError !== null) return validationError(`clips.${i}.references`, `clips[${i}]: ${shapeError}`);
    }
    // §1-120: a clip's `source_audio` (an engine that refuses it was answered
    // above) — shape per clip, then the schema's exclusivity with V2V.
    let firstClipSourceAudio: number | null = null;
    for (const [i, clip] of clips.entries()) {
      const spec = (clip as { source_audio?: unknown } | null)?.source_audio;
      if (spec == null) continue;
      if (firstClipSourceAudio === null) firstClipSourceAudio = i;
      const shapeError = mockClipSourceAudioShapeError(spec);
      if (shapeError !== null) return validationError(`clips.${i}.source_audio`, `clips[${i}]: ${shapeError}`);
    }
    if (firstClipSourceAudio !== null && req.source_video != null) {
      return validationError(
        "clips",
        `clips[${firstClipSourceAudio}].source_audio and source_video are mutually exclusive (A2V and V2V cannot be combined)`,
      );
    }
    // NAG (2026-07-28): mirrors the real backend's 422 for "enabled but no
    // negative prompt" (`shell/nagSettings.ts`'s `isNagNegativeEmpty` is the
    // client-side pre-check for the same rule; this is the server-side echo).
    if (req.nag_enabled === true && String(req.negative_prompt ?? "").trim() === "") {
      return validationError("negative_prompt", "negative_prompt must not be empty when nag_enabled is true");
    }

    jobCounter += 1;
    const id = `mock-chain-job-${jobCounter}-${Math.random().toString(36).slice(2, 8)}`;
    const forcedTerminal = prompt.includes("__MOCK_FAIL__")
      ? "failed"
      : prompt.includes("__MOCK_CANCEL__")
        ? "cancelled"
        : undefined;
    const record: MockJobRecord = {
      id,
      request: req,
      createdAt: nowIso(),
      pollCount: 0,
      numClips: clips.length,
      // V2V iff a source_video spec was submitted (mirrors the real server's
      // JobResponse.is_v2v derivation from the chain request). A2V (source_audio)
      // and plain multi-clip chains are not V2V.
      isV2V: req.source_video != null,
      joinedAt: null,
      ...(forcedTerminal ? { forcedTerminal } : {}),
    };
    jobs.set(id, record);
    activeJobId = id;

    return {
      status: 202,
      body: { job_id: id, status: "queued", created_at: record.createdAt, num_clips: clips.length },
    };
  }

  /** M6/I4: `POST /jobs/{id}/join` fixture (Docs/API_REFERENCE.md §3.17). A
   * 200 for any known job (the real backend's `422 JOB_NOT_JOINABLE` for a
   * non-V2V job isn't reproduced — the WebUI only ever shows the Join control
   * for an `is_v2v` job via `jobs/joinUtils.ts`). Records `joinedAt` so
   * subsequent `JobResponse.joined` reads and the `GET /jobs/{id}/joined` route
   * flip to "ready". Honors the I4 body fields (`source_tail_seconds` /
   * `handle_crossfade_ms`) and returns the I3 `JoinResponse` shape
   * (`trimmed_source_seconds` / `source_fps`); the trim value is a plausible
   * pseudo-computation from an assumed source length, not a real measurement. */
  function handleJoinJob(jobId: string, body: object | undefined): ResultOf<"backend.request"> {
    const job = jobs.get(jobId);
    if (!job) return jobNotFound(jobId);
    const req = (body ?? {}) as Record<string, unknown>;
    const sourceTailSeconds = typeof req.source_tail_seconds === "number" ? req.source_tail_seconds : 5.0;
    const crossfadeMs = typeof req.handle_crossfade_ms === "number" ? req.handle_crossfade_ms : 300;
    job.joinedAt = nowIso();
    // Pseudo tail-keep trim: pretend the source ran ~12s and we kept the last
    // `source_tail_seconds`, so the continuation begins at max(0, 12 - tail).
    const ASSUMED_SOURCE_SECONDS = 12.0;
    const trimmedSourceSeconds =
      sourceTailSeconds > 0
        ? Math.max(0, Math.round((ASSUMED_SOURCE_SECONDS - sourceTailSeconds) * 1000) / 1000)
        : 0;
    return {
      status: 200,
      body: {
        job_id: jobId,
        joined_path: `outputs/${jobId}/joined.mp4`,
        join_mode: crossfadeMs > 0 ? "handle_crossfade" : "hard_concat",
        source_normalized: options.joinSourceNormalized ?? true,
        trimmed_source_seconds: trimmedSourceSeconds,
        source_fps: options.joinSourceFps === undefined ? 24 : options.joinSourceFps,
      },
    };
  }

  /** I4: `GET /jobs/{id}/joined` fixture (Docs/API_REFERENCE.md §3.18,
   * `api/jobs.py`). 200 once a join has run (`joinedAt` set), else 404
   * `JOINED_NOT_READY`; 404 `JOB_NOT_FOUND` for an unknown job. Like
   * `GET /jobs/{id}/video`, the mock serves no bytes here (the WebUI reaches
   * the joined mp4 via a direct `<video src>` against the backend origin, and
   * downloads it through native `backend.downloadVideo({joined:true})`, never
   * through this proxy path) — only the status/shape are modelled. */
  function handleGetJoined(jobId: string): ResultOf<"backend.request"> {
    const job = jobs.get(jobId);
    if (!job) return jobNotFound(jobId);
    if (job.joinedAt == null) {
      return {
        status: 404,
        body: {
          error: {
            code: "JOINED_NOT_READY",
            message: `joined video has not been created yet (POST /jobs/${jobId}/join first)`,
          },
        },
      };
    }
    return { status: 200, body: null };
  }

  function jobNotFound(jobId: string): ResultOf<"backend.request"> {
    return { status: 404, body: { error: { code: "JOB_NOT_FOUND", message: `Unknown job_id "${jobId}"` } } };
  }

  function handleGetJob(jobId: string): ResultOf<"backend.request"> {
    const job = jobs.get(jobId);
    if (!job) return jobNotFound(jobId);

    job.pollCount += 1;
    const fields = deriveJobFields(job.pollCount, runningPolls, job.forcedTerminal);
    if (!isNonTerminal(fields.status) && activeJobId === job.id) {
      activeJobId = null;
    }
    return { status: 200, body: jobResponseBody(job, fields, runningPolls) };
  }

  function handleListJobs(): ResultOf<"backend.request"> {
    // GET /jobs returns a bare JSON array (Docs/API_REFERENCE.md §3.14), not
    // wrapped in an envelope object.
    //
    // Unlike the real backend (where job progress is driven by an actual
    // async worker, independent of who's polling), this fixture's
    // queued->running->completed progression is a stand-in driven entirely
    // by *how many times a job has been polled* (`pollCount`). M3's job
    // rail polls only this endpoint (never `GET /jobs/{id}`) so it can see
    // real progress on its own — without also running a redundant
    // per-job poll — this also advances each listed job's simulated clock,
    // exactly like `GET /jobs/{id}` does. This is additive: nothing in the
    // M1/M2 test suite calls `GET /jobs`, so existing `GET /jobs/{id}`-only
    // flows are unaffected.
    const body = Array.from(jobs.values()).map((job) => {
      job.pollCount += 1;
      const fields = deriveJobFields(job.pollCount, runningPolls, job.forcedTerminal);
      if (!isNonTerminal(fields.status) && activeJobId === job.id) {
        activeJobId = null;
      }
      return jobResponseBody(job, fields, runningPolls);
    });
    return { status: 200, body: body as unknown as object };
  }

  function handleDeleteJob(jobId: string): ResultOf<"backend.request"> {
    const job = jobs.get(jobId);
    if (!job) return jobNotFound(jobId);

    const fields = deriveJobFields(job.pollCount, runningPolls, job.forcedTerminal);
    if (isNonTerminal(fields.status)) {
      job.forcedTerminal = "cancelled";
      return { status: 200, body: { job_id: jobId, cancel_requested: true, status: fields.status } };
    }

    jobs.delete(jobId);
    if (activeJobId === jobId) activeJobId = null;
    return { status: 200, body: { job_id: jobId, deleted: true } };
  }

  /** §3-164 (2026-09-24): `POST /utils/mp4-info`. One fixed rule: a path
   * containing "nometa" models a video with no `comment` tag (`null`);
   * anything else answers with {@link MOCK_MP4_INFO_COMMENT}. */
  function handleMp4Info(body: unknown): ResultOf<"backend.request"> {
    const path = (body as { path?: unknown } | undefined)?.path;
    if (typeof path === "string" && path.includes("nometa")) {
      return { status: 200, body: { comment: null } };
    }
    return { status: 200, body: { comment: MOCK_MP4_INFO_COMMENT } };
  }

  /** §1-111: `POST /utils/prompt-tokens`. A rough stand-in for the real
   * tokenizers: whitespace-separated words, +1 start token for the LTX
   * families (H3 adds none). Clips are composed like the server does (both
   * trimmed, non-empty parts joined by one space). Never fails. */
  function handlePromptTokens(body: unknown): ResultOf<"backend.request"> {
    const req = (body ?? {}) as { prompt?: unknown; negative_prompt?: unknown; clips?: unknown };
    const activeFamily = MOCK_BASE_MODELS.find((b) => b.id === activeBaseModel)?.engine_family ?? "ltx";
    const bos = activeFamily === "h3" ? 0 : 1;
    const count = (text: string) => text.split(/\s+/).filter((w) => w.length > 0).length + bos;
    const shared = typeof req.prompt === "string" ? req.prompt : "";
    return {
      status: 200,
      body: {
        prompt: typeof req.prompt === "string" ? count(req.prompt) : null,
        negative_prompt: typeof req.negative_prompt === "string" ? count(req.negative_prompt) : null,
        clips: Array.isArray(req.clips)
          ? req.clips.map((own) =>
              count([shared.trim(), typeof own === "string" ? own.trim() : ""].filter((p) => p.length > 0).join(" ")),
            )
          : null,
      },
    };
  }

  const JOB_PATH = /^\/api\/v1\/jobs\/(?<id>[^/]+)$/;
  const JOB_JOIN_PATH = /^\/api\/v1\/jobs\/(?<id>[^/]+)\/join$/;
  const JOB_JOINED_PATH = /^\/api\/v1\/jobs\/(?<id>[^/]+)\/joined$/;
  const JOB_ALPHA_MAKE_PATH = /^\/api\/v1\/jobs\/(?<id>[^/]+)\/alpha\/(?<kind>rgba|chroma)$/;
  const JOB_ALPHA_FILE_PATH = /^\/api\/v1\/jobs\/(?<id>[^/]+)\/alpha\/(?:rgba|preview|chroma\/(?<color>[^/]+))$/;

  async function handleBackendRequest(params: ParamsOf<"backend.request">): Promise<ResultOf<"backend.request">> {
    if (options.backendUnreachable) {
      throw new BridgeError(
        "BACKEND_UNREACHABLE",
        "Mock bridge: backend forced unreachable (backendUnreachable option set)",
      );
    }

    const { method, path, body } = params;

    if (method === "GET" && path === "/api/v1/status") return handleStatus();
    if (method === "GET" && path === "/api/v1/config") return handleConfig();
    if (method === "POST" && path === "/api/v1/generate") return handleGenerate(body);
    if (method === "POST" && path === "/api/v1/generate/chain") return handleGenerateChain(body);
    if (method === "POST" && path === "/api/v1/generate/alpha") return handleGenerateAlpha(body);
    if (method === "GET" && path === "/api/v1/jobs") return handleListJobs();
    if (method === "GET" && path === "/api/v1/loras") return handleLoras();
    if (method === "POST" && path === "/api/v1/loras/reload") return handleLorasReload();
    if (method === "GET" && path === "/api/v1/models") return handleModels();
    if (method === "POST" && path === "/api/v1/pipeline/load") return handlePipelineLoad(body);
    if (method === "POST" && path === "/api/v1/pipeline/unload") return handlePipelineUnload();
    if (method === "POST" && path === "/api/v1/utils/mp4-info") return handleMp4Info(body);
    if (method === "POST" && path === "/api/v1/utils/prompt-tokens") return handlePromptTokens(body);

    const joinId = JOB_JOIN_PATH.exec(path)?.groups?.id;
    if (joinId && method === "POST") return handleJoinJob(joinId, body);

    const joinedId = JOB_JOINED_PATH.exec(path)?.groups?.id;
    if (joinedId && method === "GET") return handleGetJoined(joinedId);

    const alphaMake = JOB_ALPHA_MAKE_PATH.exec(path)?.groups;
    if (alphaMake?.id && method === "POST") {
      return handleAlphaOutput(alphaMake.kind === "chroma" ? "chroma" : "rgba", alphaMake.id, body);
    }
    const alphaFile = JOB_ALPHA_FILE_PATH.exec(path)?.groups;
    if (alphaFile?.id && method === "GET") return handleGetAlphaOutput(alphaFile.id, alphaFile.color ?? null);

    const jobId = JOB_PATH.exec(path)?.groups?.id;
    if (jobId && method === "GET") return handleGetJob(jobId);
    if (jobId && method === "DELETE") return handleDeleteJob(jobId);

    return {
      status: 404,
      body: { error: { code: "NOT_FOUND", message: `Mock bridge: no fixture for ${method} ${path}` } },
    };
  }

  async function handleDownloadVideo(params: ParamsOf<"backend.downloadVideo">): Promise<ResultOf<"backend.downloadVideo">> {
    const job = jobs.get(params.jobId);
    if (!job) {
      throw new BridgeError("DOWNLOAD_FAILED", `Mock bridge: unknown job_id "${params.jobId}"`);
    }
    const fields = deriveJobFields(job.pollCount, runningPolls, job.forcedTerminal);
    if (fields.status !== "completed") {
      throw new BridgeError(
        "DOWNLOAD_FAILED",
        `Mock bridge: job "${params.jobId}" is not completed (status=${fields.status})`,
      );
    }
    // Contract v16: `kind` (defaulting from `joined`) and `color`, checked the
    // way native's `ParseDownloadVideo` does.
    const kind = params.kind ?? (params.joined ? "joined" : "output");
    if (params.joined === true && kind !== "joined") {
      throw new BridgeError("BAD_REQUEST", "Mock bridge: joined:true conflicts with kind");
    }
    const color = params.color ?? "";
    if (kind === "chroma" && color === "") {
      throw new BridgeError("BAD_REQUEST", "Mock bridge: kind chroma needs a color");
    }
    // Checked whatever the kind (only used by chroma), like native.
    if (params.color !== undefined && !/^[a-z]+$/.test(params.color)) {
      throw new BridgeError("BAD_REQUEST", "Mock bridge: color must be [a-z]+");
    }
    // The server answers 404 for an Alpha Gen output not made yet; native
    // reports that as a failed download.
    if (
      (kind === "rgba" && job.alphaOutputs?.rgba == null) ||
      (kind === "chroma" && job.alphaOutputs?.chroma[color] === undefined)
    ) {
      throw new BridgeError("DOWNLOAD_FAILED", `Mock bridge: ${kind} output of "${params.jobId}" has not been made`);
    }
    const suffix = kind === "joined" ? "joined" : "output";
    // Contract v6: destDir/fileName/noClobber. Omitting all three reproduces
    // the exact pre-v6 path/behavior.
    const destDir = params.destDir ?? "C:\\Users\\mock\\AppData\\Local\\Temp\\Nz-Videomni";
    const defaultName =
      kind === "rgba"
        ? `${job.id}_rgba.mov`
        : kind === "chroma"
          ? `${job.id}_chroma_${color}.mp4`
          : `${job.id}-${suffix}.mp4`;
    const desiredName = params.fileName ?? defaultName;
    const sizeBytes = 4_096 + 512;
    const entries = mockFs.folders.get(destDir) ?? [];
    const finalName = params.noClobber ? dedupeFileName(entries, desiredName) : desiredName;
    const writtenEntry: MockFsFileEntry = { name: finalName, sizeBytes, mtimeMs: Date.now() };
    const existingIdx = entries.findIndex((e) => e.name === finalName);
    if (existingIdx >= 0) {
      // Non-noClobber re-download of the same name: simulate an overwrite in
      // place rather than a duplicate folder entry.
      entries[existingIdx] = writtenEntry;
    } else {
      entries.push(writtenEntry);
    }
    mockFs.folders.set(destDir, entries);
    return {
      filePath: joinMockPath(destDir, finalName),
      sizeBytes,
    };
  }

  async function handleInsertMedia(params: ParamsOf<"timeline.insertMedia">): Promise<ResultOf<"timeline.insertMedia">> {
    if (options.failInsertMedia) {
      throw new BridgeError(
        "NO_EDIT_HANDLE",
        "Mock bridge: insertMedia forced to fail (failInsertMedia option set)",
      );
    }
    return {
      inserted: true,
      layer: params.layer ?? 1,
      frame: params.frame ?? 0,
      usedFallback: false,
    };
  }

  /** Replace-insert (the 🎞 "place & replace"): when a provisional marker for
   * `jobId` is present in the table, remove it and report `mode:"replaced"` at
   * the marker's recorded position — modelling the finished media taking the
   * placeholder's slot (the marker disappears from `scanProvisionals`, and the
   * video lands where it was). When absent, behave like `insertMedia`
   * (`mode:"inserted"`, cursor fallback layer 1 / frame 0). `usedFallback` is
   * always false in the mock (here and in `insertMedia`): the collision ->
   * `layer_max+1` retreat (marker slot or cursor slot) is a real-device-only
   * path with no timeline geometry to model here. The
   * `provisionals` Map is declared lower down (function hoisting keeps this
   * closure valid). */
  async function handleInsertMediaForJob(
    params: ParamsOf<"timeline.insertMediaForJob">,
  ): Promise<ResultOf<"timeline.insertMediaForJob">> {
    if (options.failInsertMedia) {
      throw new BridgeError(
        "NO_EDIT_HANDLE",
        "Mock bridge: insertMediaForJob forced to fail (failInsertMedia option set)",
      );
    }
    const marker = provisionals.get(params.jobId);
    if (marker) {
      provisionals.delete(params.jobId);
      return { ok: true, mode: "replaced", layer: marker.layer, frame: marker.frame, usedFallback: false };
    }
    return { ok: true, mode: "inserted", layer: 1, frame: 0, usedFallback: false };
  }

  async function handleGetBaseUrl(): Promise<ResultOf<"backend.getBaseUrl">> {
    return { baseUrl: currentBaseUrl };
  }

  /** Strips a trailing slash so `${baseUrl}${API_PREFIX}/...` concatenation
   * (`api/client.ts`) never ends up with a doubled slash. */
  function normalizeBaseUrl(raw: string): string {
    return raw.trim().replace(/\/+$/, "");
  }

  async function handleSettingsGet(): Promise<ResultOf<"settings.get">> {
    return { baseUrl: currentBaseUrl };
  }

  /** `settings.set` (contract v4, M7b's connection-settings panel): omitting
   * `baseUrl` is a no-op read; an unparseable URL or a non-http(s) scheme
   * rejects with `BAD_REQUEST`, matching what the settings panel needs to
   * show inline (task brief: "BAD_REQUESTはインラインエラー表示"). */
  async function handleSettingsSet(params: ParamsOf<"settings.set">): Promise<ResultOf<"settings.set">> {
    if (params.baseUrl !== undefined) {
      const trimmed = params.baseUrl.trim();
      let parsed: URL;
      try {
        parsed = new URL(trimmed);
      } catch {
        throw new BridgeError("BAD_REQUEST", `Mock bridge: invalid backend URL "${params.baseUrl}"`);
      }
      if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
        throw new BridgeError("BAD_REQUEST", `Mock bridge: backend URL must be http(s) ("${params.baseUrl}")`);
      }
      currentBaseUrl = normalizeBaseUrl(trimmed);
    }
    return { baseUrl: currentBaseUrl };
  }

  let captureCounter = 0;

  async function handleCaptureFrame(
    params: ParamsOf<"timeline.captureFrame">,
  ): Promise<ResultOf<"timeline.captureFrame">> {
    if (options.failCaptureFrame) {
      throw new BridgeError(
        options.failCaptureFrame,
        `Mock bridge: timeline.captureFrame forced to fail (${options.failCaptureFrame})`,
      );
    }
    captureCounter += 1;
    const frame = params.frame ?? DEFAULT_EDIT_INFO.frame;
    const width = options.editInfo?.width ?? DEFAULT_EDIT_INFO.width;
    const height = options.editInfo?.height ?? DEFAULT_EDIT_INFO.height;
    return {
      filePath: `C:\\Users\\mock\\AppData\\Local\\Temp\\Nz-Videomni\\frame_${frame}_${captureCounter}.png`,
      width,
      height,
      frame,
    };
  }

  let pickFileCounter = 0;

  async function handlePickFile(params: ParamsOf<"ui.pickFile">): Promise<ResultOf<"ui.pickFile">> {
    if (options.failPickFile) {
      throw new BridgeError(
        options.failPickFile,
        options.failPickFile === "CANCELLED"
          ? "Mock bridge: ui.pickFile forced CANCELLED (user dismissed the dialog)"
          : "Mock bridge: ui.pickFile forced to fail (DIALOG_FAILED)",
      );
    }
    pickFileCounter += 1;
    // "imageOrVideo" (Chain's unified source-input picker) has no unambiguous
    // default extension when the caller doesn't override `pickFileName` —
    // default to an image ("png") like the plain "image" kind. Tests that need
    // deterministic image/video routing always pass `pickFileName` explicitly
    // (e.g. "clip.mp4") rather than relying on this default. "audioOrVideo"
    // (the audio cards' picker, 台帳 §1-113) defaults to the same file the plain
    // "audio" kind returns (`picked-audio-N.wav`), so the audio cards' tests
    // keep one fixture name whichever kind the card asks for.
    const nameKind = params.kind === "audioOrVideo" ? "audio" : params.kind;
    const ext = nameKind === "video" ? "mp4" : nameKind === "audio" ? "wav" : "png";
    const fileName = options.pickFileName ?? `picked-${nameKind}-${pickFileCounter}.${ext}`;
    return {
      filePath: `C:\\Users\\mock\\Pictures\\${fileName}`,
      fileName,
    };
  }

  async function handleMakeThumbnail(
    params: ParamsOf<"ui.makeThumbnail">,
  ): Promise<ResultOf<"ui.makeThumbnail">> {
    if (options.failMakeThumbnail) {
      throw new BridgeError(
        options.failMakeThumbnail,
        `Mock bridge: ui.makeThumbnail forced to fail (${options.failMakeThumbnail})`,
      );
    }
    const maxDim = params.maxDim ?? 256;
    return {
      dataUrl: MOCK_THUMBNAIL_DATA_URL,
      width: Math.min(1, maxDim),
      height: Math.min(1, maxDim),
      sourceWidth: 1,
      sourceHeight: 1,
    };
  }

  let uploadCounter = 0;

  /** Contract v10 (§1-6): did this upload actually ask for a range trim? Both
   * `trim_start_sec` AND `trim_duration_sec` must be present — the server
   * treats a lone parameter as "no trim requested" and passes the file
   * through untouched, so the mock does too. */
  function hasTrimQuery(query: Record<string, string> | undefined): boolean {
    if (!query) return false;
    return typeof query["trim_start_sec"] === "string" && typeof query["trim_duration_sec"] === "string";
  }

  /** Mirrors `POST /upload/{kind}`'s response shape (Docs/API_REFERENCE.md
   * §3.9-3.11) without touching the real mock backend process — the native
   * bridge's `backend.uploadFile` streams the file there itself; this fixture
   * stands in for that whole round trip so `npm run dev`/tests never need a
   * real file on disk. */
  function uploadResponseBody(
    kind: "image" | "video" | "audio",
    filePath: string,
    query?: Record<string, string> | undefined,
  ): Record<string, unknown> {
    const fileName = fileNameFromPathMock(filePath);
    uploadCounter += 1;
    const id = `mock-${kind}-${uploadCounter}`;
    if (kind === "image") {
      return {
        image_id: id,
        original_filename: fileName,
        stored_path: `uploads/${id}/input.png`,
        width: 512,
        height: 512,
        content_type: "image/png",
      };
    }
    if (kind === "video") {
      // 素材（末尾）v2 (2026-08-15): the real `/upload/video` measures the stored
      // file's frame count / fps ONLY for uploads that asked for a `max_frames`
      // cap (the end-source and reference slots) — a plain upload pays for no
      // extra probe and answers `null` for both. The mock mirrors exactly that
      // rule, so a test (and `npm run dev`) exercises the same two branches the
      // form has to handle: measured, and not measured.
      const measured = query !== undefined && "max_frames" in query;
      return {
        video_id: id,
        original_filename: fileName,
        stored_path: `uploads/${id}/input.mp4`,
        content_type: "video/mp4",
        size_bytes: 4_096,
        // Contract v10 (§1-6): the real `/upload/video` ALWAYS returns
        // `trimmed`, and sets it true only when both trim query parameters
        // arrived and the cut succeeded. The mock mirrors that: both keys
        // present -> `true`, anything else (no query, one key only) -> `false`.
        trimmed: hasTrimQuery(query),
        // `!== undefined` (not `??`): an EXPLICIT `null` is the "the server could
        // not measure it" case a test needs to be able to ask for, and `??`
        // would silently swap it back for the default.
        frame_count: measured
          ? options.uploadVideoFrameCount !== undefined
            ? options.uploadVideoFrameCount
            : DEFAULT_UPLOAD_VIDEO_FRAME_COUNT
          : null,
        fps: measured ? (options.uploadVideoFps !== undefined ? options.uploadVideoFps : DEFAULT_UPLOAD_VIDEO_FPS) : null,
      };
    }
    return {
      audio_id: id,
      original_filename: fileName,
      stored_path: `uploads/${id}/input.wav`,
      content_type: "audio/wav",
      size_bytes: 2_048,
    };
  }

  function fileNameFromPathMock(path: string): string {
    const idx = Math.max(path.lastIndexOf("/"), path.lastIndexOf("\\"));
    return idx >= 0 ? path.slice(idx + 1) : path;
  }

  async function handleUploadFile(params: ParamsOf<"backend.uploadFile">): Promise<ResultOf<"backend.uploadFile">> {
    if (options.failUploadFile) {
      throw new BridgeError(
        options.failUploadFile,
        `Mock bridge: backend.uploadFile forced to fail (${options.failUploadFile})`,
      );
    }
    return { status: 200, body: uploadResponseBody(params.kind, params.filePath, params.query) };
  }

  // --- contract v5 (timeline generation-AI bridge) --------------------------

  async function handleGetSelection(): Promise<ResultOf<"timeline.getSelection">> {
    if (options.failGetSelection) {
      throw new BridgeError("NO_EDIT_HANDLE", "Mock bridge: no active AviUtl2 edit session");
    }
    return { ...DEFAULT_SELECTION, ...options.selection };
  }

  let cutoutCounter = 0;

  async function handleCutoutRange(
    params: ParamsOf<"timeline.cutoutRange">,
  ): Promise<ResultOf<"timeline.cutoutRange">> {
    if (options.failCutoutRange) {
      throw new BridgeError(
        options.failCutoutRange,
        `Mock bridge: timeline.cutoutRange forced to fail (${options.failCutoutRange})`,
      );
    }
    cutoutCounter += 1;
    const width = options.editInfo?.width ?? DEFAULT_EDIT_INFO.width;
    const height = options.editInfo?.height ?? DEFAULT_EDIT_INFO.height;
    return {
      filePath: `C:\\Users\\mock\\AppData\\Local\\Temp\\Nz-Videomni\\cutout_${params.layer}_${params.frameStart}_${cutoutCounter}.mp4`,
      width,
      height,
      frameCount: params.frameCount,
      hasAudio: params.withAudio,
    };
  }

  let extractCounter = 0;

  async function handleExtractAudio(
    params: ParamsOf<"timeline.extractAudio">,
  ): Promise<ResultOf<"timeline.extractAudio">> {
    if (options.failExtractAudio) {
      throw new BridgeError(
        options.failExtractAudio,
        options.extractAudioErrorMessage ??
          `Mock bridge: timeline.extractAudio forced to fail (${options.failExtractAudio})`,
      );
    }
    extractCounter += 1;
    const rate = options.editInfo?.rate ?? DEFAULT_EDIT_INFO.rate;
    const scale = options.editInfo?.scale ?? DEFAULT_EDIT_INFO.scale;
    const sampleRate = options.editInfo?.sampleRate ?? DEFAULT_EDIT_INFO.sampleRate;
    const durationSec = Math.round((params.frameCount * (scale / rate)) * 1000) / 1000;
    return {
      filePath: `C:\\Users\\mock\\AppData\\Local\\Temp\\Nz-Videomni\\extract_${params.layer}_${params.frameStart}_${extractCounter}.wav`,
      durationSec,
      sampleRate,
      hasAudioStream: true,
    };
  }

  /** In-memory record of provisional placeholders, keyed by jobId, so
   * `resolveProvisional`/`updateProvisionalText`/`updateProvisionalReservation`
   * can report whether the placeholder is still present (drives
   * `mode`/`updated`/`deletedOld`). */
  const provisionals = new Map<string, { layer: number; frame: number; lengthFrames: number; text: string }>();

  /** The mock's stand-in for `EDIT_INFO.layer_max`, used by placement `"B"`
   * (same start, `layer_max+1`) and would-be collision fallbacks. */
  const MOCK_LAYER_MAX = 10;

  /** Mirrors native's length resolution: `numFrames`+`genFps` re-scaled to the
   * project fps (`round(numFrames * projectFps / genFps)`). */
  function resolveMockLength(p: { numFrames: number; genFps: number }): number {
    const rate = options.editInfo?.rate ?? DEFAULT_EDIT_INFO.rate;
    const scale = options.editInfo?.scale ?? DEFAULT_EDIT_INFO.scale;
    if (p.genFps > 0 && scale > 0) {
      const projectFps = rate / scale;
      return Math.max(1, Math.round((p.numFrames * projectFps) / p.genFps));
    }
    return Math.max(1, p.numFrames);
  }

  /** Mirrors native's placement resolution (spec §5-9): (A) directly after the
   * material (`materialFrameEnd` is inclusive, so the next free frame is `+1`),
   * (B) same start on `layer_max+1`, (C) the cursor position. */
  function resolveMockPlacement(p: {
    placement: "A" | "B" | "C";
    materialLayer?: number;
    materialFrameStart?: number;
    materialFrameEnd?: number;
    cursorLayer?: number;
    cursorFrame?: number;
  }): { layer: number; frame: number } {
    switch (p.placement) {
      case "A":
        return { layer: p.materialLayer ?? 0, frame: (p.materialFrameEnd ?? 0) + 1 };
      case "B":
        return { layer: MOCK_LAYER_MAX + 1, frame: p.materialFrameStart ?? 0 };
      case "C":
        return { layer: p.cursorLayer ?? 0, frame: p.cursorFrame ?? 0 };
    }
  }

  async function handleInsertProvisional(
    params: ParamsOf<"timeline.insertProvisional">,
  ): Promise<ResultOf<"timeline.insertProvisional">> {
    if (options.failProvisional) {
      throw new BridgeError("PROVISIONAL_FAILED", "Mock bridge: insertProvisional forced to fail");
    }
    // Length from numFrames+genFps, position from the placement system; native
    // resolves them identically.
    const lengthFrames = resolveMockLength(params);
    const pos = resolveMockPlacement(params);
    provisionals.set(params.jobId, {
      layer: pos.layer,
      frame: pos.frame,
      lengthFrames,
      text: params.displayText,
    });
    return {
      inserted: true,
      layer: pos.layer,
      frame: pos.frame,
      objectName: `provisional-${params.jobId}`,
      placedLayer: pos.layer,
      placedFrame: pos.frame,
      usedFallback: false,
    };
  }

  /** I3 (spec §5-3): atomic delete-old + create-new. Deletes the `oldJobId`
   * entry when present (empty `oldJobId` = create-only), then records the new
   * `newJobId` placeholder at the placement-resolved position. */
  async function handleUpdateProvisionalReservation(
    params: ParamsOf<"timeline.updateProvisionalReservation">,
  ): Promise<ResultOf<"timeline.updateProvisionalReservation">> {
    if (options.failProvisional) {
      throw new BridgeError("PROVISIONAL_FAILED", "Mock bridge: updateProvisionalReservation forced to fail");
    }
    let deletedOld = false;
    if (params.oldJobId && provisionals.has(params.oldJobId)) {
      provisionals.delete(params.oldJobId);
      deletedOld = true;
    }
    const lengthFrames = resolveMockLength(params);
    const pos = resolveMockPlacement(params);
    provisionals.set(params.newJobId, {
      layer: pos.layer,
      frame: pos.frame,
      lengthFrames,
      text: params.displayText,
    });
    return {
      ok: true,
      deletedOld,
      placedLayer: pos.layer,
      placedFrame: pos.frame,
      usedFallback: false,
    };
  }

  async function handleResolveProvisional(
    params: ParamsOf<"timeline.resolveProvisional">,
  ): Promise<ResultOf<"timeline.resolveProvisional">> {
    if (options.failProvisional) {
      throw new BridgeError("PROVISIONAL_FAILED", "Mock bridge: resolveProvisional forced to fail");
    }
    const existed = provisionals.delete(params.jobId);
    return {
      mode: existed ? "replaced" : "insertedReserved",
      layer: params.reservedLayer,
      frame: params.reservedFrame,
    };
  }

  async function handleUpdateProvisionalText(
    params: ParamsOf<"timeline.updateProvisionalText">,
  ): Promise<ResultOf<"timeline.updateProvisionalText">> {
    if (options.failProvisional) {
      throw new BridgeError("PROVISIONAL_FAILED", "Mock bridge: updateProvisionalText forced to fail");
    }
    const existing = provisionals.get(params.jobId);
    if (existing) existing.text = params.text;
    return { updated: existing !== undefined };
  }

  /** I13 (spec §5-10): the ✅ marker cleanup on a successful 🎞 insert. Removes
   * the `jobId` entry from the provisional table when present; a missing entry
   * is an idempotent no-op success (`deleted: false`). After this, a
   * `scanProvisionals` no longer reports the removed id — modelling the ✅
   * placeholder being deleted from the timeline. */
  async function handleDeleteProvisionalByJob(
    params: ParamsOf<"timeline.deleteProvisionalByJob">,
  ): Promise<ResultOf<"timeline.deleteProvisionalByJob">> {
    if (options.failProvisional) {
      throw new BridgeError("PROVISIONAL_FAILED", "Mock bridge: deleteProvisionalByJob forced to fail");
    }
    const deleted = provisionals.delete(params.jobId);
    return { ok: true, deleted };
  }

  async function handleScanProvisionals(): Promise<ResultOf<"timeline.scanProvisionals">> {
    // A faithful scan reports every NzVideomni-tagged object actually on the
    // timeline. Two sources contribute: (1) placeholders inserted this session
    // via `insertProvisional`/`updateProvisionalReservation` (the live
    // `provisionals` map), and (2) `options.provisionalOrphans` — placeholders
    // seeded as "survived a prior session's reload" (the mock never ran their
    // insert, so they only exist as seeded state). Merging both is what lets an
    // on-demand `reconcileFromTimeline` re-observe a still-present reservation
    // (keeping the seat `reserved` so a re-click MOVES it) while a seeded
    // job-bound orphan still restores `generating`. A `resolveProvisional` /
    // `updateProvisionalReservation` that deletes an id drops it from the live
    // map, so the scan stops reporting it — modelling a placeholder that was
    // removed from the timeline. Seeded orphans are filtered out if the live
    // map already carries the same id, so a re-inserted id isn't double-counted.
    const live = Array.from(provisionals.entries()).map(([jobId, p]) => ({
      jobId,
      layer: p.layer,
      frame: p.frame,
    }));
    const seeded = (options.provisionalOrphans ?? []).filter((o) => !provisionals.has(o.jobId));
    return { orphans: [...live, ...seeded] };
  }

  // --- contract v6 (batch A2V + fs bridge) -----------------------------

  let pickFolderCounter = 0;

  async function handlePickFolder(
    // `title` isn't reflected in the fixture — native only uses it to label
    // the dialog — but the param is still validated by the type system.
    _params: ParamsOf<"ui.pickFolder">,
  ): Promise<ResultOf<"ui.pickFolder">> {
    if (options.failPickFolder) {
      throw new BridgeError(
        options.failPickFolder,
        options.failPickFolder === "CANCELLED"
          ? "Mock bridge: ui.pickFolder forced CANCELLED (user dismissed the dialog)"
          : "Mock bridge: ui.pickFolder forced to fail (DIALOG_FAILED)",
      );
    }
    pickFolderCounter += 1;
    const folderPath = options.pickFolderPath ?? `C:\\Users\\mock\\Videos\\picked-folder-${pickFolderCounter}`;
    return { folderPath };
  }

  async function handleListFiles(params: ParamsOf<"fs.listFiles">): Promise<ResultOf<"fs.listFiles">> {
    const entries = mockFs.folders.get(params.folderPath) ?? [];
    const extFilter = params.extensions?.map((e) => e.toLowerCase());
    const filtered = extFilter ? entries.filter((e) => extFilter.includes(extnameLower(e.name))) : entries;
    const files = filtered.map((e) => {
      const isWav = extnameLower(e.name) === ".wav";
      const durationSec = params.withAudioDuration && isWav ? (e.durationSec ?? 0) : 0;
      return {
        name: e.name,
        path: joinMockPath(params.folderPath, e.name),
        sizeBytes: e.sizeBytes,
        mtimeMs: e.mtimeMs,
        durationSec,
      };
    });
    return { files };
  }

  /** Finds the `MockFs` entry backing `filePath` by scanning every folder for
   * a `name` that joins back to it. `fs.probeAudioDuration` is keyed by full
   * path (unlike `fs.listFiles`, which is scoped to one folder), so this scan
   * is the mock's stand-in for a real filesystem lookup. */
  function findMockFsEntry(filePath: string): MockFsFileEntry | undefined {
    for (const [folderPath, entries] of mockFs.folders) {
      for (const entry of entries) {
        if (joinMockPath(folderPath, entry.name) === filePath) return entry;
      }
    }
    return undefined;
  }

  async function handleProbeAudioDuration(
    params: ParamsOf<"fs.probeAudioDuration">,
  ): Promise<ResultOf<"fs.probeAudioDuration">> {
    const isWavExt = extnameLower(params.filePath) === ".wav";
    const entry = isWavExt ? findMockFsEntry(params.filePath) : undefined;
    if (!isWavExt || !entry || entry.durationSec === undefined) {
      return { durationSec: 0, isWav: false };
    }
    return { durationSec: entry.durationSec, isWav: true };
  }

  /** Contract v9: mirrors native's `fs.probeMediaInfo` — a best-effort probe
   * that never rejects for a bad/unreadable file. The values come straight
   * from `options.probeMediaInfoDurationSec`/`Width`/`Height` (all default
   * `0`, matching native's "unknown" response when there's no edit handle or
   * `get_media_info` fails). §1-107: a `MockFs` entry for the probed path
   * that carries `durationSec` overrides the duration (any extension), so a
   * test can give each clip its own length. */
  async function handleProbeMediaInfo(
    params: ParamsOf<"fs.probeMediaInfo">,
  ): Promise<ResultOf<"fs.probeMediaInfo">> {
    const entryDurationSec = findMockFsEntry(params.filePath)?.durationSec;
    return {
      durationSec: entryDurationSec ?? options.probeMediaInfoDurationSec ?? 0,
      width: options.probeMediaInfoWidth ?? 0,
      height: options.probeMediaInfoHeight ?? 0,
      fps: options.probeMediaInfoFps ?? 0,
    };
  }

  // --- contract v7 (drag-and-drop) -------------------------------------------

  /** Mirrors native's real contract (`bridge_core.cpp`'s
   * `ParseResolveDroppedFiles`/`MakeResolveDroppedFilesResult`): reads
   * `params.__droppedPaths` (a plain string array) and synthesizes one
   * `{filePath, fileName}` per non-empty string entry, in order, under a
   * fixed fake folder. A missing/malformed key, or a key whose array has no
   * usable string entries, simply excludes everything — never an error,
   * exactly like native's "nothing usable was dropped" case.
   *
   * This function is fed `params` (not a raw `files` array) on purpose: this
   * mock's `requestWithFiles` (below) populates `params.__droppedPaths`
   * itself, mirroring native's real `webview_host.cpp` injection, so this
   * handler exercises the EXACT SAME shape the real `ParseResolveDroppedFiles`
   * reads. An earlier version synthesized the result directly from the
   * `files` array, bypassing the injection step entirely — which is exactly
   * what let a real regression (native's own injection never firing for a
   * genuine drop, because it checked for a "__droppedPaths" substring BEFORE
   * checking whether any files were actually attached) slip past every webui
   * test: the mock's shortcut couldn't fail the same way the bypassed
   * injection did. */
  async function handleResolveDroppedFiles(params: unknown): Promise<ResultOf<"ui.resolveDroppedFiles">> {
    if (options.failResolveDroppedFiles) {
      throw new BridgeError(
        "BAD_REQUEST",
        "Mock bridge: ui.resolveDroppedFiles forced to fail (failResolveDroppedFiles option set)",
      );
    }
    const droppedPaths = (params as { __droppedPaths?: unknown } | null)?.__droppedPaths;
    const resolvedFiles = (Array.isArray(droppedPaths) ? droppedPaths : [])
      .filter((name): name is string => typeof name === "string" && name.length > 0)
      .map((name) => ({ filePath: joinMockPath("C:\\Users\\mock\\Downloads", name), fileName: name }));
    return { files: resolvedFiles };
  }

  /** Real event registry (contract v5): unlike M1/M2, the mock now routes
   * `on`/`emit` through a live handler map so tests (and `npm run dev` tooling)
   * can drive native-initiated events like `timeline.menuInvoked`. */
  const eventHandlers = new Map<string, Set<(data: unknown) => void>>();

  function emitEvent(event: string, data: unknown): void {
    const handlers = eventHandlers.get(event);
    if (!handlers) return;
    // Copy before iterating so a handler that unsubscribes mid-dispatch
    // doesn't disturb the walk.
    for (const handler of [...handlers]) handler(data);
  }

  /** Contract v12 (§3-54): whether a tracking run is in flight, so
   * `timeline.cancelTracking` can answer the truth (`false` = nothing was
   * running, which is an ordinary answer and not an error). */
  let trackRunning = false;

  async function handleTrackObject(): Promise<ResultOf<"timeline.trackObject">> {
    if (options.trackObjectError) {
      throw new BridgeError(
        options.trackObjectError,
        `Mock bridge: timeline.trackObject forced to fail (${options.trackObjectError})`,
      );
    }
    trackRunning = true;
    try {
      for (const push of options.trackProgressFrames ?? []) {
        emitEvent(TIMELINE_TRACK_PROGRESS_EVENT, push);
      }
      return {
        ok: true,
        frames: 120,
        keyframes: 120,
        lostRanges: [],
        elapsedMs: 5_000,
        cancelled: false,
        ...options.trackObjectResult,
      };
    } finally {
      trackRunning = false;
    }
  }

  /** Contract v13 (台帳 §3-55). The mirror of {@link handleTrackObject}, down
   * to emitting its progress pushes from INSIDE the handler so they land while
   * the promise is still pending — which is the only ordering production ever
   * produces.
   *
   * It shares `trackRunning`, and that is the point: native's slot is shared
   * (`MASK_BUSY` and `TRACK_BUSY` guard the same one), so the fixture must not
   * model two independent runs. */
  async function handleRenderMaskVideo(): Promise<ResultOf<"timeline.renderMaskVideo">> {
    if (options.renderMaskVideoError) {
      throw new BridgeError(
        options.renderMaskVideoError,
        `Mock bridge: timeline.renderMaskVideo forced to fail (${options.renderMaskVideoError})`,
      );
    }
    trackRunning = true;
    try {
      for (const push of options.maskProgressFrames ?? []) {
        emitEvent(TIMELINE_MASK_PROGRESS_EVENT, push);
      }
      return {
        // The real path shape (`%LOCALAPPDATA%\NzVideomni\masks\mask_….mp4`),
        // reproduced rather than invented: the WebUI hands it straight to
        // `backend.uploadFile`, so a test that asserts the upload call is
        // asserting this string.
        filePath: joinMockPath("C:\\Users\\mock\\AppData\\Local\\NzVideomni\\masks", "mask_0_121_0001.mp4"),
        // The PROJECT's resolution — the mask is a render of the scene, so it
        // matches `DEFAULT_EDIT_INFO` rather than any material's size.
        width: DEFAULT_EDIT_INFO.width,
        height: DEFAULT_EDIT_INFO.height,
        frameCount: 121,
        ...options.renderMaskVideoResult,
      };
    } finally {
      trackRunning = false;
    }
  }

  async function handleCancelTracking(): Promise<ResultOf<"timeline.cancelTracking">> {
    // Mirrors native: raising the flag is all this does. The mock's run is not
    // actually interruptible — a test that wants a cancelled OUTCOME says so
    // with `trackObjectResult: { cancelled: true }`, which is the same split
    // the real contract has (the stop signal and the run's own result are two
    // different answers).
    return { cancelled: trackRunning };
  }

  return {
    async request<M extends BridgeMethod>(
      method: M,
      params: ParamsOf<M>,
    ): Promise<ResultOf<M>> {
      if (method === "backend.uploadFile" && uploadGate) {
        await uploadGate;
      } else {
        await wait();
      }

      switch (method) {
        case "ping":
          return (await handlePing()) as ResultOf<M>;
        case "getEditInfo":
          return (await handleGetEditInfo()) as ResultOf<M>;
        case "backend.request":
          return (await handleBackendRequest(params as ParamsOf<"backend.request">)) as ResultOf<M>;
        case "backend.downloadVideo":
          return (await handleDownloadVideo(params as ParamsOf<"backend.downloadVideo">)) as ResultOf<M>;
        case "timeline.insertMedia":
          return (await handleInsertMedia(params as ParamsOf<"timeline.insertMedia">)) as ResultOf<M>;
        case "timeline.insertMediaForJob":
          return (await handleInsertMediaForJob(
            params as ParamsOf<"timeline.insertMediaForJob">,
          )) as ResultOf<M>;
        case "backend.getBaseUrl":
          return (await handleGetBaseUrl()) as ResultOf<M>;
        case "timeline.captureFrame":
          return (await handleCaptureFrame(params as ParamsOf<"timeline.captureFrame">)) as ResultOf<M>;
        case "ui.pickFile":
          return (await handlePickFile(params as ParamsOf<"ui.pickFile">)) as ResultOf<M>;
        case "ui.makeThumbnail":
          return (await handleMakeThumbnail(params as ParamsOf<"ui.makeThumbnail">)) as ResultOf<M>;
        case "backend.uploadFile":
          return (await handleUploadFile(params as ParamsOf<"backend.uploadFile">)) as ResultOf<M>;
        case "settings.get":
          return (await handleSettingsGet()) as ResultOf<M>;
        case "settings.set":
          return (await handleSettingsSet(params as ParamsOf<"settings.set">)) as ResultOf<M>;
        case "timeline.getSelection":
          return (await handleGetSelection()) as ResultOf<M>;
        case "timeline.cutoutRange":
          return (await handleCutoutRange(params as ParamsOf<"timeline.cutoutRange">)) as ResultOf<M>;
        case "timeline.extractAudio":
          return (await handleExtractAudio(params as ParamsOf<"timeline.extractAudio">)) as ResultOf<M>;
        case "timeline.insertProvisional":
          return (await handleInsertProvisional(params as ParamsOf<"timeline.insertProvisional">)) as ResultOf<M>;
        case "timeline.resolveProvisional":
          return (await handleResolveProvisional(params as ParamsOf<"timeline.resolveProvisional">)) as ResultOf<M>;
        case "timeline.updateProvisionalText":
          return (await handleUpdateProvisionalText(params as ParamsOf<"timeline.updateProvisionalText">)) as ResultOf<M>;
        case "timeline.updateProvisionalReservation":
          return (await handleUpdateProvisionalReservation(
            params as ParamsOf<"timeline.updateProvisionalReservation">,
          )) as ResultOf<M>;
        case "timeline.deleteProvisionalByJob":
          return (await handleDeleteProvisionalByJob(
            params as ParamsOf<"timeline.deleteProvisionalByJob">,
          )) as ResultOf<M>;
        case "timeline.scanProvisionals":
          return (await handleScanProvisionals()) as ResultOf<M>;
        case "ui.pickFolder":
          return (await handlePickFolder(params as ParamsOf<"ui.pickFolder">)) as ResultOf<M>;
        case "fs.listFiles":
          return (await handleListFiles(params as ParamsOf<"fs.listFiles">)) as ResultOf<M>;
        case "fs.probeAudioDuration":
          return (await handleProbeAudioDuration(params as ParamsOf<"fs.probeAudioDuration">)) as ResultOf<M>;
        case "fs.probeMediaInfo":
          return (await handleProbeMediaInfo(params as ParamsOf<"fs.probeMediaInfo">)) as ResultOf<M>;
        case "timeline.trackObject":
          return (await handleTrackObject()) as ResultOf<M>;
        case "timeline.cancelTracking":
          return (await handleCancelTracking()) as ResultOf<M>;
        case "timeline.renderMaskVideo":
          return (await handleRenderMaskVideo()) as ResultOf<M>;
        case "ui.resolveDroppedFiles":
          // Reached only if a caller uses plain `request()` instead of
          // `requestWithFiles()` — `params` carries no `__droppedPaths` key
          // in that case, so this mirrors native's own "no key" -> empty
          // result via the same handler `requestWithFiles` uses.
          return (await handleResolveDroppedFiles(params)) as ResultOf<M>;
        default:
          throw new BridgeError(
            "UNKNOWN_METHOD",
            `Mock bridge: unknown method "${String(method)}"`,
          );
      }
    },

    async requestWithFiles<M extends BridgeMethod>(
      method: M,
      params: ParamsOf<M>,
      files: unknown[],
    ): Promise<ResultOf<M>> {
      // Mirrors the real contract (webview_host.cpp's InjectDroppedPaths):
      // dropped files are merged into params.__droppedPaths BEFORE dispatch,
      // exactly like native force-injects them server-side — see
      // `handleResolveDroppedFiles`'s doc comment for why bypassing this step
      // (as an earlier version of this mock did) is exactly what let a real
      // native regression slip past every webui test.
      const droppedPaths = files
        .map((f) => (f as { name?: unknown } | null)?.name)
        .filter((name): name is string => typeof name === "string" && name.length > 0);
      const paramsWithDropped = { ...(params as Record<string, unknown>), __droppedPaths: droppedPaths };

      if (method === "ui.resolveDroppedFiles") {
        await wait();
        return (await handleResolveDroppedFiles(paramsWithDropped)) as ResultOf<M>;
      }
      // No other mock handler needs the attached files — fall back to the
      // ordinary dispatch (this delegates to `this.request`, so the caller
      // still gets its own `wait()`/dispatch behavior unchanged).
      return this.request(method, params);
    },

    on(event, handler) {
      let handlers = eventHandlers.get(event);
      if (!handlers) {
        handlers = new Set();
        eventHandlers.set(event, handlers);
      }
      handlers.add(handler);
      return () => {
        handlers?.delete(handler);
      };
    },

    emit(event, data) {
      emitEvent(event, data);
    },

    releaseUploads() {
      resolveUploadGate?.();
    },
  };
}
