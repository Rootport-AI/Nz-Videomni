/**
 * REST payload types for the LTX23 backend, transcribed from
 * Docs/API_REFERENCE.md. Kept separate from `bridge/types.ts` (the WebUI<->
 * native transport contract) — these describe the *body* that travels inside
 * a `backend.request` call, opaque to the bridge itself.
 *
 * Deliberately excluded from `GenerateRequest`/`GenerateChainRequest`
 * (Docs/API_REFERENCE.md §7, "UIに出してはいけない機能"): `guidance_scale`,
 * `pipeline`. The server fills its own defaults (distilled / CFG 1.0) when
 * these are omitted, and the WebUI must never expose controls for them.
 * `num_inference_steps` and the two shifts (`shift_video`/`shift_audio`) are
 * sent only to a base model whose `constraints.sampling` is non-null — Create
 * then shows them as sliders and sends all three on every request; otherwise
 * they are omitted and the server writes its own family default back.
 * `negative_prompt` was in this list too
 * until 2026-07-28, when NAG (Normalized Attention Guidance, backend commit
 * 2ae497b) made a negative prompt actually take effect without CFG — it is
 * now allowed, but ONLY alongside `nag_enabled`/`nag_scale`/`nag_tau`/
 * `nag_alpha`/`neg_method`/`vsf_scale` (see `shell/nagSettings.ts`'s
 * `nagRequestFields`, the single place that builds this set of 7); never
 * send `negative_prompt` on its own.
 *
 * Acceleration (2026-07-31, backend §43) follows the same additive rule:
 * `attention_backend` is built exclusively by `shell/accelerationSettings.ts`'s
 * `accelerationRequestFields` and is omitted entirely while the server default
 * (`"sage"`) is selected. Every sibling in that block follows the same rule and
 * every one of them is REAL as of 2026-08-05, when `vae_mode` — the last mock —
 * went live with backend §52. (`fused_gguf_dequant_gemm` used to sit beside
 * them; it was removed from both sides on 2026-08-04 and replaced by the REAL
 * `fused_gguf_dequant_kernel`.)
 */

export interface CropOutput {
  width: number;
  height: number;
}

/** One I2V conditioning keyframe (Docs/API_REFERENCE.md §5.1 and
 * `api/models.py`'s `ConditioningImage`). `image_id` comes from `POST /upload/image`'s
 * response. `frame_idx==0` is the leading frame (latent-replace); anything
 * greater is snapped by the server to the base model's keyframe grid
 * (`constraints.keyframes`: `(frame_idx-offset)//step*step+offset`, LTX's
 * 8n+1) and clamped to range — the WebUI may submit the user's natural value
 * and only needs to *preview* the snap client-side (see
 * `modes/single/keyframeUtils.ts`). `strength` is optional: omitted means "the
 * base model's default" (LTX fills 0.8 server-side), and an engine without a
 * keyframe strength (`keyframe_strength` in its `unsupported_features`)
 * refuses any value, so the WebUI omits the key there (`omitStrength`). `crf`
 * is intentionally omitted: never exposed by this WebUI (M4 scope). */
export interface ConditioningImage {
  image_id: string;
  frame_idx: number;
  strength?: number;
}

/** One LoRA reference (Docs/API_REFERENCE.md §5.3 `LoraSpec`,
 * `api/models.py`). `name` must be a server-registered LoRA name (see
 * `GET /loras`) — never a filesystem path; `/`, `\`, and `..` are rejected.
 * `strength` is 0.0-2.0 (the server answers 422 outside it), and is clamped
 * to that range client-side before it's ever sent (`lora/loraTags.ts`, parsed
 * from the shared prompt's `<lora:name:strength>` tags — this array is never
 * editable directly by the user). `0` applies nothing to the video. */
export interface LoraSpec {
  name: string;
  strength: number;
  /** 音声側の重み（0.0〜2.0、省略時は`strength`の映像側の重みに追従する）。
   * `0`は音声側の重みを一切適用しない（音声側のLoRA差分をスキップする）こと
   * を意味し、明示的に有効な値として送る必要がある — `undefined`/`null`と
   * `0`は区別される（`api/models.py`の`audio_strength: float | None`、
   * `ge=0.0, le=2.0`）。内部表現もsnake_caseのまま統一している（変換層を作
   * らない） — `lora/loraTags.ts`のプロンプトタグ第3位置引数
   * `<lora:name:映像強度:音声強度>`からパースされる。LTXでは音声の層に掛か
   * り、音声側の重み差分を持たないLoRAでは無効（no-op）。MiniMax H3では音声
   * の行に掛かる。 */
  audio_strength?: number;
}

/**
 * Outpainting（動画キャンバス拡張）の指定 —— 元動画の上下左右に何ピクセル
 * 描き足すか（設計方針書 `Docs/OUTPAINTING_DESIGN_NOTES.md`、台帳は
 * `Docs/PENDING_TASKS_CLOSED.md` §3-70（起票当時は§1-13））。
 *
 * The canvas-extension spec for `POST /generate` (Edit タブ / Outpainting).
 * All four pads are pixel counts >= 0, and at least one of them must be
 * positive. The server cross-checks them against the reference video itself
 * (ffprobe) and 422s on any mismatch, so the WebUI must send pads that satisfy:
 *
 *  - `width  - pad_left - pad_right  === 元動画の幅`
 *  - `height - pad_top  - pad_bottom === 元動画の高さ`
 *  - `width`/`height` are the EXTENDED canvas and must be multiples of 128
 *    (設計書 §3-7 — the existing reference-video rule, inherited as-is)
 *  - the kept region (i.e. the source video's own size) is at least 256px on
 *    both axes
 *
 * Server-side companions: `outpaint` requires `reference_video_id` plus exactly
 * one control-kind LoRA (`"in-outpainting"`) in `loras`, and is mutually
 * exclusive with both `conditioning_images` and `crop_output`.
 *
 * The 詰め方向 (alignment) the panel offers is NOT part of this contract — it is
 * a front-end convenience that folds down into these four numbers.
 */
export interface OutpaintSpec {
  pad_left: number;
  pad_right: number;
  pad_top: number;
  pad_bottom: number;
  /**
   * マスクブラー（ラプラシアン・ピラミッド合成の膨張段数）。stage 1 は半分の
   * 解像度、stage 2 は元の解像度で適用される。`api/models.py` の `OutpaintSpec`
   * が正本で、どちらも `0..15`、既定は 5 / 2（公式ワークフローの node 5266 /
   * 5226 と同じ値）。省略すればサーバー側の既定値がそのまま使われる。
   *
   * 実寸のなじみ幅（ピクセル）は `段数 × キャンバス長辺 ÷ 64` —— マスクを長辺
   * 64px まで縮めてから膨張させ、元解像度へ戻す実装だから。既定の 5 段は
   * 1920px 幅なら約 150px にあたる（`modes/edit/outpaintGeometry.featherWidthPx`）。
   */
  blend_dilation_stage1?: number;
  blend_dilation_stage2?: number;
  /** 元動画の音声をそのまま残すか。既定 `true`（サーバー側の既定値と同じ）。
   * §1-125: `constraints.outpaint` を配信するエンジン（MiniMax H3）では送らない
   * （明示すると 422。音声は {@link audio_strength} で指定する）。 */
  freeze_source_audio?: boolean;
  /**
   * §1-125: the source video's upload id (`POST /upload/video`) for an engine
   * that publishes `constraints.outpaint` (MiniMax H3). Exactly one of the
   * request's `reference_video_id` and this is sent: LTX keeps
   * `reference_video_id`（緑のキャンバス）, H3 sends this instead and no
   * control LoRA. LTX rejects this key with a 422.
   */
  source_video_id?: string;
  /**
   * §1-125: the source audio's Strength (`0..1`) for an engine that publishes
   * `constraints.outpaint` (MiniMax H3) — the same meaning as Retake's
   * `retake.audio_strength`. 省略時はサーバーが配信の既定を書き戻す。LTX では 422。
   */
  audio_strength?: number;
}

/**
 * Inpainting（マスクによる部分再生成）の指定 —— 対象動画のどこを、いつから
 * 描き替えるか（台帳 `Docs/PENDING_TASKS.md` §3-55、設計正本は
 * `Docs/INPAINTING_DESIGN.md`）。
 *
 * The masked-region regeneration spec for `POST /generate` (Edit タブ /
 * Inpainting)。{@link OutpaintSpec} の隣に置かれた**加算的**なフィールドで、
 * 送らなければ従来のリクエストと1バイトも変わらない。
 *
 * 送る値（長さの二重定義を置かないため、窓の長さは `num_frames` だけが正本）:
 *
 *  - `mask_video_id` —— `POST /upload/video` で得たID。白＝描き替える領域で、
 *    しきい値128の二値化は**受信側**が行う（H.264の縁に出る中間輝度を、送り手が
 *    先回りして解釈しない）。この動画はプラグインが部分フィルタから自動で作る
 *    もので、利用者には見せない（オーナー裁定 D7）。
 *  - `window_start_sec` —— **アップロード後ファイルの時間軸**での窓の開始秒。
 *    リボンのトリム分は差し引き済み（`useRetakeForm` の `retake.window_start_sec`
 *    とまったく同じ規約）。窓の長さは `num_frames` が唯一の正本。
 *
 * サーバー側の相方: `inpaint` は `reference_video_id` と制御系 LoRA
 * （`"in-outpainting"`）を要求し、`outpaint`・`conditioning_images`・
 * `crop_output` とは排他。`width`/`height` は**キャンバス**（＝素材の実寸を
 * 128の倍数へ切り上げたもの）で、余白はサーバーが素材の実寸から導出する
 * ——請求に余白は載せない。出力解像度は素材の実寸に戻される。
 *
 * 系統ごとの形（台帳 §1-124。{@link OutpaintSpec} と同じ分け方）:
 *  - LTX 形: 素材は `reference_video_id`、キャンバスは 128 の倍数、制御 LoRA 1 本、`blend_dilation_stage1`/`_stage2` を送り `source_video_id`・`audio_strength` は送らない。
 *  - H3 形: 素材は `inpaint.source_video_id`、キャンバスは 32 の倍数、LoRA なし、`blend_dilation_stage1`（なじませ）と `audio_strength` を送り `blend_dilation_stage2` は送らない。
 *
 */
export interface InpaintSpec {
  mask_video_id: string;
  /** 省略時はサーバー既定 0.0（窓は素材の先頭から）。 */
  window_start_sec?: number;
  /**
   * マスク周囲の「のりしろ」＝ブレンドの膨張段数。パネルの数値欄がそのまま
   * 載る値で、既定は 5 / 2（{@link OutpaintSpec} と同じ範囲 `0..15`）。
   *
   * 画角拡張と違い、**常に送る**（オーナー裁定 2026-09-15、台帳 §2-10 ①）——
   * ユーザーが 1 刻みで指定できる欄なので、省略してサーバー既定に落ちる経路を
   * 残すと「画面の数字と送った値が違う」状態が作れてしまう。
   *
   * 見えるなじみ幅は Inpainting では **stage 2** の値で決まる
   * （`VERIFICATION_LOG.md` §105.3 の実測: `r2 × 長辺 ÷ 64 ＋ 18px`）。
   */
  blend_dilation_stage1: number;
  /** LTX 形だけが送る（H3 は 1 段なのでサーバーが無視する）。 */
  blend_dilation_stage2?: number;
  /** §1-124 H3 形: 素材動画の `POST /upload/video` ID（LTX 形は
   * `GenerateRequest.reference_video_id` を使い、この欄は断られる）。 */
  source_video_id?: string;
  /** §1-124 H3 形: 素材音声の Strength（0..1）。LTX 形は断られる。 */
  audio_strength?: number;
}

/** §1-107: the MiniMax H3 transformer kinds the server can tell apart
 * ({@link BaseModelBlock.transformer_role}). */
export type TransformerRole = "fl2va" | "ref2va";

/** §1-286 / §1-292: the MiniMax H3 transformer quantisation kinds the server
 * reports ({@link BaseModelBlock.transformer_quant_class}), judged in this order
 * by the backend's `h3_format.quant_class`: a file whose body blocks have even
 * one unquantised layer is `"bf16_blocks"`, else one with a w4a8 layer is
 * `"w4a8"`, else one with an fp8 layer is `"fp8"`, else `"int8"`. */
export type TransformerQuantClass = "int8" | "fp8" | "w4a8" | "bf16_blocks";

/** §1-107: one Reference card in {@link GenerateRequest.references}. */
export interface ReferenceInputBody {
  kind: "picture" | "video" | "audio";
  /** The upload's `image_id` / `video_id` / `audio_id`, by `kind`. */
  id: string;
  /** The card number, 1-based (= the tag number, `<Picture 1>`). */
  slot: number;
  /** Seconds to use from the head of the clip. Only on a card truncated to
   * fit the per-kind total; otherwise omitted. */
  max_sec?: number;
}

/** Fields the WebUI is allowed to submit for a `/generate` call (M2 T2V scope,
 * extended by M4 for I2V, M5 for style LoRAs). Omitting `conditioning_images`
 * (or passing `[]`) is T2V; one or more entries is I2V, up to
 * `limits.max_conditioning_images` (Docs/API_REFERENCE.md §5.1). */
export interface GenerateRequest {
  prompt: string;
  width: number;
  height: number;
  crop_output?: CropOutput | null;
  num_frames: number;
  frame_rate: number;
  seed: number;
  /** The sampling step count. Sent ONLY while the loaded base model publishes
   * `constraints.sampling` (and then always, so the rule stays one rule);
   * otherwise omitted, and the server fills its own family default. Built
   * exclusively by `useGenerationForm`'s `toGenerateRequest`. */
  num_inference_steps?: number;
  /** The video-stream shift. Same "only while `constraints.sampling` exists,
   * then always" rule as {@link GenerateRequest.num_inference_steps}. */
  shift_video?: number;
  /** The audio-stream shift. Same rule as
   * {@link GenerateRequest.shift_video}. */
  shift_audio?: number;
  conditioning_images?: ConditioningImage[];
  /** Single-clip A2V: the `audio_id` from `POST /upload/audio` and the
   * Strength (0.0-1.0; 0.0 is the same as no source audio). Sent only while
   * the loaded base model publishes `constraints.source_audio` (MiniMax H3);
   * LTX's A2V goes through `/generate/chain` instead. */
  source_audio?: { audio_id: string; strength: number };
  /** §1-107 MiniMax H3 Ref2VA: the Reference cards that go into the
   * generation, pictures then videos then audios, each in card-number order
   * (`modes/single/referenceRules.ts`'s `buildReferenceBody`). Sent only on
   * H3 and never while an FL2VA transformer is loaded; LTX answers 422
   * `FEATURE_UNSUPPORTED`. Omitted when no card is used. */
  references?: ReferenceInputBody[];
  loras?: LoraSpec[];
  /** IC-LoRA (A3 "reference video") conditioning source: the `video_id`
   * returned by `POST /upload/video` for the selected reference clip
   * (Docs/API_REFERENCE.md §2, §7-3-A). Omitted for a plain T2V/I2V request;
   * the right-click `referenceVideo` flow sets it from the reference video
   * the user uploads in Create's IC-LoRA block. `GenerateChainRequest` grew
   * an analogous field 2026-07-11 (owner decision, alpha scope: clips=1
   * only) — see there. */
  reference_video_id?: string | null;
  /** 0.0-1.0; requires `loras` server-side (mirrors
   * `GenerateChainRequest.conditioning_attention_strength`). `null`/`undefined`
   * omits the field — `0` is a valid, distinct value that must still be sent. */
  conditioning_attention_strength?: number | null;
  /** 0.0-1.0; requires `loras` server-side (mirrors
   * `GenerateChainRequest.reference_video_strength`). Same `!= null` (not
   * truthy) omission rule as {@link GenerateRequest.conditioning_attention_strength}. */
  reference_video_strength?: number | null;
  /** NAG (2026-07-28, backend commit 2ae497b): additive contract, built
   * exclusively by `shell/nagSettings.ts`'s `nagRequestFields` and spread in
   * — omitted entirely when NAG is off, never sent individually. See that
   * module for the field meanings/defaults. */
  negative_prompt?: string;
  nag_enabled?: boolean;
  nag_scale?: number;
  nag_tau?: number;
  nag_alpha?: number;
  neg_method?: "nag" | "vsf";
  vsf_scale?: number;
  /** Acceleration (2026-07-31, backend §43): which attention implementation
   * the job runs with. Built exclusively by
   * `shell/accelerationSettings.ts`'s `accelerationRequestFields` and spread
   * in — omitted entirely while the server default (`"sage"`) is selected. */
  attention_backend?: "sdpa" | "sage";
  /** Acceleration (2026-08-01, backend §44): async block-swap prefetch. Built
   * exclusively by `shell/accelerationSettings.ts`'s `accelerationRequestFields`
   * and spread in — omitted entirely while the server default (`true`) is
   * selected. Unlike `attention_backend`, the output is bit-identical on/off. */
  block_swap_prefetch?: boolean;
  /** Acceleration (2026-08-02, backend §48): keep the models' CPU-side
   * skeleton resident between jobs. Built exclusively by
   * `shell/accelerationSettings.ts`'s `accelerationRequestFields` and spread
   * in — omitted entirely while the server default (`false`) is selected, so
   * unlike `block_swap_prefetch` this key only ever appears as `true`. The
   * output is bit-identical on/off; the cost is ~20GB of resident RAM. */
  keep_resident?: boolean;
  /** Acceleration (2026-08-04, backend §51): run the GGUF K-quant
   * dequantization as one fused Triton kernel. Built exclusively by
   * `shell/accelerationSettings.ts`'s `accelerationRequestFields` and spread
   * in — omitted entirely while the server default (`true`) is selected, so
   * this key only ever appears as `false`. The output is bit-identical on/off;
   * the backend falls back silently on any failure and records
   * `fused_gguf_dequant_kernel_used` in the job metadata. */
  fused_gguf_dequant_kernel?: boolean;
  /** Acceleration (2026-08-05, backend §52): which VAE decoder reconstructs
   * the video. `"prune_vaed"` picks PrunaVAED, the pruned decoder. Built
   * exclusively by `shell/accelerationSettings.ts`'s `accelerationRequestFields`
   * and spread in — omitted entirely while the server default (`"default"`) is
   * selected, so like `keep_resident` this key only ever appears as
   * `"prune_vaed"`. UNLIKE the three toggles above the output is NOT
   * bit-identical (it is a different decoder); the backend degrades per job to
   * the usual decoder and records `vae_mode_used` when the pruned weights are
   * missing. Unrelated to the server's existing `vae_tiling` VRAM option. */
  vae_mode?: "default" | "prune_vaed";
  /** Acceleration (2026-09-03, 台帳 §3-114): keep LTX 2.5's embeddings
   * processor (the part that shapes the text encoder's output before the
   * transformer sees it) resident between jobs. Built exclusively by
   * `shell/accelerationSettings.ts`'s `accelerationRequestFields` and spread
   * in — omitted entirely while the server default (`false`) is selected, so
   * like `keep_resident` this key only ever appears as `true`. The output is
   * bit-identical on/off; the cost is roughly 5GB of resident RAM, ON TOP OF
   * `keep_resident`'s (they are separate switches over separate objects). The
   * SCOPE runs the opposite way to every field above: the embeddings processor
   * is LTX 2.5's own component, so an `engine_family: "ltx"` (LTX 2.3) base
   * model publishes `keep_resident_embeddings` in its `unsupported_features`
   * and answers a `true` with a 422 — the first field LTX 2.3 has ever refused.
   * The backend records `keep_resident_embeddings_used` ("on"/"off" only —
   * there is no degrade path, so no `"on->off"`) in the job metadata. */
  keep_resident_embeddings?: boolean;
  /** Acceleration (2026-10-18, 台帳 §1-101): "VRAM 16GB mode" — MiniMax H3
   * only. Splits the denoiser's activations so the job fits in 16GB of VRAM;
   * precision is unchanged. Built exclusively by
   * `shell/accelerationSettings.ts`'s `accelerationRequestFields` and spread
   * in — omitted entirely while the server default (`true`, filled in by the
   * H3 server when absent) is selected, so this key only ever appears as
   * `false`. LTX 2.3 / 2.5 publish `vram16_mode` in `unsupported_features` and
   * answer a `true` with a 422. Mirrored on {@link GenerateChainRequest}
   * since §1-106 (MiniMax H3 chains). */
  vram16_mode?: boolean;
  /** Acceleration (2026-11-23, ruling 107): pi-H3 — MiniMax H3 only. Built
   * exclusively by `shell/accelerationSettings.ts`'s
   * `accelerationRequestFields` and spread in — omitted entirely while the
   * server default (`"off"`) is selected, so this key only ever appears as
   * `"4steps"` / `"2steps"` (pi-H3 v1.0) or `"v15_4steps"` / `"v15_2steps"`
   * (pi-H3 v1.5, ruling 118 ①). While it rides along, the three sampling values
   * are omitted (`modes/single/samplingValues.ts`'s `samplingRequestFields`)
   * and the server fills them with the choice's (`constraints.pi_h3`); an
   * explicit different value is a 422, and so is a choice whose file is not
   * installed (`MODEL_FILE_MISSING` when the file is absent; the header
   * check's 422 for a partial file below the size floor). LTX 2.3 / 2.5 publish `pi_h3` in
   * `unsupported_features` and 422 any other value than `"off"`. Mirrored on
   * {@link GenerateChainRequest}. */
  pi_h3?: "off" | "4steps" | "2steps" | "v15_4steps" | "v15_2steps";
  /** Acceleration (2026-11-24): Sol-H3-VAE — MiniMax H3 only. Decodes with
   * the lightweight distilled video decoder (the step count and shifts are
   * untouched; the pixels differ slightly). Built exclusively by
   * `shell/accelerationSettings.ts`'s `accelerationRequestFields` and spread
   * in — omitted entirely while the server default (`false`) is selected, so
   * this key only ever appears as `true`. Never together with a `pi_h3` other
   * than `"off"` (a 422). The server falls back to the standard decoder when
   * Sol cannot be used, and records it as `sol_vae_used` in metadata.json.
   * LTX 2.3 / 2.5 publish `sol_vae` in `unsupported_features` and 422 a
   * `true`. Mirrored on {@link GenerateChainRequest}. */
  sol_vae?: boolean;
  /** Acceleration (台帳 §1-297): keep reference latents resident — MiniMax H3
   * only. Keeps the encoded reference pictures / videos / audio in main memory
   * so the next generation with the same references (and the following clips
   * of a Chained job) skip their encoding; the output does not change. Built
   * exclusively by `shell/accelerationSettings.ts`'s
   * `accelerationRequestFields` and spread in — omitted entirely while the
   * server default (`false`) is selected, so this key only ever appears as
   * `true`. LTX 2.3 / 2.5 publish `keep_reference_latents` in
   * `unsupported_features` and 422 a `true`. Mirrored on
   * {@link GenerateChainRequest}. */
  keep_reference_latents?: boolean;
  /** Acceleration (台帳 §1-298): keep the text encoder's conditioning cached in
   * main memory — MiniMax H3, LTX 2.3 and LTX 2.5 (§1-299). Skips the text
   * encoder when the prompt and media are the same as last time; the output
   * does not change. Built exclusively by `shell/accelerationSettings.ts`'s
   * `accelerationRequestFields` and spread in — omitted entirely while the
   * server default (`false`) is selected, so this key only ever appears as
   * `true`. An older server that still refuses it on LTX publishes
   * `keep_text_conditioning` in `unsupported_features`. Mirrored on
   * {@link GenerateChainRequest}. */
  keep_text_conditioning?: boolean;
  /** Acceleration (裁定 113): Spark-H3, MiniMax H3's sparse attention, layered
   * on top of `attention_backend`. Built exclusively by
   * `shell/accelerationSettings.ts`'s `accelerationRequestFields` and spread in
   * — the three keys ride along together, only while it is on (so `spark_h3`
   * only ever appears as `true`), and none of them while it is off. LTX 2.3 /
   * 2.5 publish `spark_h3` in `unsupported_features` and 422 a `true`. Where
   * the environment cannot run it the server generates without it and records
   * `spark_h3_used: "on->off"`. Mirrored on {@link GenerateChainRequest}. */
  spark_h3?: boolean;
  /** 裁定 113: Spark-H3's full-attention ratio, 0.01-0.5 (the Settings
   * slider's whole percent / 100). Sent only with `spark_h3: true`. */
  spark_h3_topk_ratio?: number;
  /** 裁定 113: the steps of each clip that run full attention, 0-10. Sent only
   * with `spark_h3: true`. */
  spark_h3_full_steps?: number;
  /** Acceleration (台帳 §1-303): text encoder combined read — MiniMax H3 only.
   * When a job has more than one prompt (a negative prompt here), the text
   * encoder processes them in one load; the output does not change. Built
   * exclusively by `shell/accelerationSettings.ts`'s
   * `accelerationRequestFields` and spread in — omitted entirely while the
   * server default (`false`) is selected, so this key only ever appears as
   * `true`. LTX 2.3 / 2.5 publish `te_combined_read` in
   * `unsupported_features` and 422 a `true`. Mirrored on
   * {@link GenerateChainRequest}. */
  te_combined_read?: boolean;
  /** Output (§3-164, 2026-09-24): whether the finished output.mp4 (and a
   * later joined.mp4) gets the same JSON as metadata.json written into its
   * `comment` tag. Server default `true`, so `accelerationRequestFields` sends
   * this key only as `false`. */
  embed_mp4_metadata?: boolean;
  /** Dynamic Prompts: additive contract built exclusively by
   * `shell/dynamicPromptsSettings.ts`'s `dynamicPromptsRequestFields` and
   * spread in — omitted entirely while disabled. */
  dynamic_prompts_enabled?: boolean;
  dynamic_prompts_link_seed?: boolean;
  dynamic_prompts_write_template?: boolean;
  /** Outpainting (2026-08-09, 台帳 `Docs/PENDING_TASKS_CLOSED.md` §3-70, filed
   * as §1-13 at the time): the canvas-extension spec. Built
   * exclusively by `modes/edit/useOutpaintForm.ts` and omitted entirely by
   * every other caller, so an ordinary Create/Chain request stays byte-identical
   * to before. See {@link OutpaintSpec} for the constraints the WebUI must
   * satisfy before sending one. */
  outpaint?: OutpaintSpec | null;
  /** Inpainting (2026-09-14, 台帳 `Docs/PENDING_TASKS.md` §3-55): the masked-
   * region regeneration spec. Built exclusively by
   * `modes/edit/useInpaintForm.ts` and omitted entirely by every other caller,
   * so an ordinary Create/Chain/Outpainting request stays byte-identical to
   * before. See {@link InpaintSpec} for what the WebUI sends and what it
   * deliberately leaves to the server. */
  inpaint?: InpaintSpec | null;
}

export interface GenerateAcceptedResponse {
  job_id: string;
  status: "queued";
  created_at: string;
}

/** Body of `POST /generate/alpha` (Alpha Gen, LTX 2.5 only — the server's
 * `AlphaGenRequest`). The user touches only the source, the frame count and
 * the light-mode switch; the prompt, the LoRA, the canvas and the fps are the
 * server's (the matte keeps the source's own fps, which the server measures,
 * so there is no `frame_rate` here). The acceleration fields are the
 * `GenerateRequest` ones of the same name, passed through so a matte job keeps
 * the user's residency / acceleration settings. Answered with
 * {@link GenerateAcceptedResponse} (202). */
export interface AlphaGenRequestBody {
  reference_video_id: string;
  /** Where the window starts, in seconds on the UPLOADED file's own time axis
   * (0 when the upload was already trimmed to the window). */
  window_start_sec: number;
  /** 8n+1 in [9, 145]. */
  num_frames: number;
  seed: number;
  light_mode: boolean;
  attention_backend?: "sdpa" | "sage";
  block_swap_prefetch?: boolean;
  keep_resident?: boolean;
  keep_resident_embeddings?: boolean;
  fused_gguf_dequant_kernel?: boolean;
  /** 台帳 §1-299: the text encoder conditioning cache — same rule as
   * {@link GenerateRequest.keep_text_conditioning} (only ever sent as `true`). */
  keep_text_conditioning?: boolean;
}

/** One clip in a `/generate/chain` request (Docs/API_REFERENCE.md §5.2
 * `ChainClip`, `api/models.py`). `prompt` is appended after the chain-wide
 * common prompt for this clip's Stage-1 pass (the server trims both and joins
 * them with one space; omitted, empty or whitespace-only means "the shared
 * prompt alone"). Stage-2 uses the shared prompt alone. `conditioning_images`:
 * any clip, `frame_idx` counted from that clip's own first frame; on clips 2+
 * the frames carried over from the previous clip take no image. */
export interface ChainClip {
  prompt?: string;
  num_frames: number;
  conditioning_images?: ConditioningImage[];
  /** §1-109: this clip's own Reference cards (MiniMax H3 only; the same
   * element shape as {@link GenerateRequest.references}). Omitted when the
   * clip has none — LTX refuses any non-empty list with 422. */
  references?: ReferenceInputBody[];
  /** §1-120: this clip's own A2V source audio (MiniMax H3 only — published
   * through `constraints.chain.source_audio`). Placed after `references`.
   * Omitted when the clip declares no A2V. LTX refuses it with 422
   * `FEATURE_UNSUPPORTED` (feature `source_audio`); exclusive with
   * `source_video`. */
  source_audio?: ChainClipSourceAudio;
}

/** §1-120: one clip's A2V source audio on a MiniMax H3 chain. `offset_frames`
 * is the clip's start on the long audio (S_i, in pixel frames at the chain's
 * fps) when the slot holds the distributed long audio, 0 for an audio the user
 * put into the clip by hand. */
export interface ChainClipSourceAudio {
  audio_id: string;
  /** 0..1 (server default 0.5). */
  strength: number;
  /** Integer ≥ 0 (server default 0). */
  offset_frames: number;
}

/** V2V continuation source (Docs/API_REFERENCE.md §5.2 `SourceVideoSpec`).
 * `context_frames` follows the base model's rule: on LTX 8n+1 in
 * `[v2v_context_frames_min, v2v_context_frames_max]` and strictly less than
 * `clips[0].num_frames`; on MiniMax H3 one of the steps of
 * `constraints.chain.source_video.context_frames` (22 by default). */
export interface SourceVideoSpec {
  video_id: string;
  context_frames: number;
}

/**
 * §1-17 Retake（選択範囲の撮り直し）の指定。`GenerateChainRequest.retake` に
 * 載せると、`clips[0].num_frames` の長さの窓を素材の `window_start_sec` から
 * 切り出し、その**両端を凍結したまま中身だけ**を作り直す。
 *
 * のりしろを持たないのは意図的で、糊代（`head_px`/`tail_px`）は**送らない**
 * —— サーバ既定（頭25/尾24）に自動追随させるため。糊代は実測で較正された値で
 * あり、UI に出す価値のあるつまみではない（RangeBand が「触れない領域」として
 * 見せるだけ）。Stage-2 の窓はこの型ではなく `GenerateChainRequest.stage2_window`
 * で送る（既定 `"standard"` は省略）。窓は UI の全段（`standard`・
 * `high_resolution`・`w25`…`w61`）を選べ、Retake の窓の上限は
 * `8 * vTile - 7`（standard 169 … w61 481。窓はどの段でもタイル 1 枚）。
 * `stage2_window="full_length"` との併用はサーバが 422 で弾く（§1-19）。
 *
 * §1-123 MiniMax H3（`constraints.retake` を配信するエンジン）: 糊代はサーバーが
 * 頭尾とも 22 に固定し（やはり送らない）、窓は 17n+5・[73, 481]。Stage-2 は無く、
 * 音声は `regenerate_audio` の代わりに `audio_strength` で指定する。
 */
export interface RetakeSpec {
  /** `POST /upload/video` の `video_id`。 */
  video_id: string;
  /**
   * 窓の開始秒。**アップロードしたファイルの時間軸**で測る —— §1-6 のトリム付き
   * アップロードなら「切り出し後ファイルの先頭からの秒」であって、元ファイルの
   * 秒ではない。この変換（素材秒 − `decideSourceTrim` の `startSec`）は
   * `modes/edit/useRetakeForm.ts` の `buildRequest` が 1 箇所で行う。
   */
  window_start_sec: number;
  /** 音声も作り直すか。`false` なら元の波形をそのまま乗せ直す。省略時はサーバー既定
   * （`true`）。§1-123: `constraints.retake` を配信するエンジン（MiniMax H3）では
   * 送らない（`false` の明示は 422）。 */
  regenerate_audio?: boolean;
  /**
   * §1-123: 窓の真ん中の音声の Strength（0〜1。0＝作り直す、1＝元の波形のまま）。
   * `constraints.retake` を配信するエンジン（MiniMax H3）だけが受け、そのときは
   * `regenerate_audio` の代わりにこちらを送る。LTX は受けない（明示すると 422）。
   */
  audio_strength?: number;
}

/**
 * 素材（末尾）の指定。`GenerateChainRequest.end_source` に載せると、チェーン
 * 全体の**最後尾**が指定素材そのもので終わる動画を生成する（Retake と同じ
 * ハード凍結機構をチェーンの末尾へ適用する）。`video_id` / `image_id` は
 * ちょうど一方だけを送る（画像はバックエンドが静止動画化してから、動画と
 * 完全に同一の経路を通す）。
 *
 * サーバには**3 つのモード**があり、`clips` の本数だけで決まる
 * （`Docs/API_REFERENCE.md` §5.2）。**UI が使うのは窓内モードと逆順モードの
 * 2 つ**（旧方式は API 上は生き残っているが到達不能な死蔵経路）。
 *
 * - **窓内モード（クリップ 1 本）**: 凍結フレームは**クリップ自身の末尾**に置か
 *   れ、stage-1 の 1 つのデノイズ窓の中で素材へ到達する。**出力の長さは変わら
 *   ない**（`chainUtils.computeOutputFrames` の結果がそのまま配信尺）。
 * - **逆順モード（クリップ 2 本以上、2026-08-18・第2段階）**: 凍結フレームは
 *   タイムライン**最終クリップ自身の末尾**に置かれる点は窓内モードと同じ（何も
 *   継ぎ足さない）が、Stage-1 はタイムラインと**逆順**（末尾クリップから先頭
 *   クリップへ）に生成し、各セグメントの尾が次に生成する（タイムライン上は
 *   前の）セグメントの頭へキャリーされる。**出力の長さは窓内モードと同じ式**
 *   （`total_px == clips_total_px`）。`overlap_frames`（K_v）は 1 潜在まで許容
 *   （窓内モードは 2 以上を要求——`useChainForm` の `endSourceNeedsOverlap`）。
 * - **旧方式（内部区画方式）・非推奨・死蔵**: 帯をクリップ列の後ろへ継ぎ足す方式
 *   で、出力尺は「クリップ合計＋帯」になる。素材へクロスフェードで接続する既知
 *   の問題があり、UI からは到達できない（テスト／切り戻し専用の内部フラグ経由
 *   でのみ再現可能）。
 *
 * - **`context_frames` は 8 の倍数**（[8, 136]、既定 72）。冒頭 `SourceVideoSpec`
 *   の 8n+1 とは**非対称**で、これは因果 VAE の末尾グリッドがそうなっている
 *   ため（冒頭の +1 はキーフレーム、末尾側にはそれが無い）。UI は常に 8 を送る
 *   （`timeline/tailAlign.ts` の `END_SOURCE_CONTEXT_FRAMES`）。
 * - 素材からは `context_frames + 1` フレームが切り出され、その 1 枚目は因果 VAE
 *   のプライマとして消費される。つまり出力末尾に現れるのは素材の 2 フレーム目
 *   以降で、素材には最低 9 フレーム必要（`END_SOURCE_MIN_FRAMES`）。
 * - `retake` / `source_audio` / `reference_video_id` とは**排他**。
 *   クリップの `conditioning_images` とは併用可。
 * - `source_video`（冒頭動画）とは**クリップ本数を問わず併用可**（§3-90）。本数で
 *   サーバー側のモードが決まる: 1本なら窓内モード（`in_window`）＝クリップの内側で
 *   冒頭と末尾の両方を凍結する補間、2本以上なら `bridge`＝**全クリップを正順に
 *   生成し、最終クリップだけを頭（前クリップののりしろ）と尾（末尾素材の凍結
 *   フレーム）の両側で条件付けする**。冒頭動画が無く2本以上のときだけが従来の
 *   逆順生成（`reverse`）。
 */
export interface EndSourceSpec {
  /** `POST /upload/video` の `video_id`。`image_id` とはどちらか一方のみ。 */
  video_id?: string;
  /** `POST /upload/image` の `image_id`。`video_id` とはどちらか一方のみ。 */
  image_id?: string;
  /** 末尾を素材そのものにするフレーム数（8 の倍数、[8, 136]）＝錨の長さ。
   *
   * 窓内モード（2026-08-17）では**クリップの内側**の末尾フレームが凍結される
   * ので、この値は出力尺を伸ばさない。UI の設定項目ではなく、**常に 8 固定**を
   * 明示送信する（`timeline/tailAlign.ts` の `END_SOURCE_CONTEXT_FRAMES`。
   * 長い錨ほど素材へのクロスフェードが起きやすいという実機比較の結論）。 */
  context_frames: number;
  /** 錨の固定強度（[0, 1]、既定 1.0、バッチ1・2026-08-18）。1.0 ＝ハード凍結
   * （既定・従来と完全同値）で、下げると **Stage-1 だけ** マスク値が緩む
   * （`1.0 - strength`）。**Stage-2 は常にハード凍結**なので、`strength` の値に
   * かかわらず最終フレームは常に素材どおりになる——緩めているのは Stage-1 の
   * 途中経過（素材への「なじみ方」）だけ。`overlap_strength`（生成物同士の継ぎ
   * 目のブレンド）とは別物。UI は既定値でも常に明示送信する（`chainUtils.ts`
   * の `DEFAULT_END_SOURCE_STRENGTH`）。 */
  strength: number;
}

/** A2V source audio (Docs/API_REFERENCE.md §5.2). Mutually exclusive with
 * `source_video` — the WebUI enforces this by construction via the Chain
 * screen's sub-mode selector rather than validating it after the fact. */
export interface SourceAudioSpec {
  audio_id: string;
}

/** Fields the WebUI is allowed to submit for a `/generate/chain` call (M6
 * scope: clip chaining / V2V continuation / A2V; extended for style/control
 * IC-LoRAs and chunked upsampling). The backend started accepting `loras` on
 * chain requests 2026-07-03 and fully unblocked it (reference-video CONTROL
 * IC-LoRA too) 2026-07-11 — `<lora:name:strength>` tags found in the shared
 * prompt are parsed into the `loras` array and sent (the tag syntax itself is
 * never sent to the API; see `modes/chained/chainUtils.ts`). */
export interface GenerateChainRequest {
  prompt: string;
  width: number;
  height: number;
  crop_output?: CropOutput | null;
  frame_rate: number;
  seed: number;
  /** The seam blend (LTX). Omitted on a base model that publishes
   * `constraints.chain` (MiniMax H3), which ignores the two fields; always sent
   * otherwise. */
  overlap_frames?: number;
  overlap_strength?: number;
  /** How many PIXEL frames neighbouring clips share (MiniMax H3; one of the
   * steps of `constraints.chain.overlap_pixel_frames`, 22 by default). Sent only
   * while the loaded base model publishes `constraints.chain`, and then always:
   * LTX refuses it. */
  overlap_pixel_frames?: number;
  /** The three sampling values (§1-106). Same rule as
   * {@link GenerateRequest.num_inference_steps}: sent only while the loaded
   * base model publishes `constraints.sampling` (and then always), omitted
   * otherwise. */
  num_inference_steps?: number;
  shift_video?: number;
  shift_audio?: number;
  /** VRAM 16GB mode (§1-106): mirrors {@link GenerateRequest.vram16_mode} —
   * same single builder (`accelerationRequestFields`), same "sent only as
   * `false`" rule. */
  vram16_mode?: boolean;
  /** pi-H3 (ruling 107): mirrors {@link GenerateRequest.pi_h3} — same single
   * builder, same "never sent as `"off"`" rule, same five values (v1.5 since
   * ruling 118); one choice covers every clip (Chained, V2V, Retake). */
  pi_h3?: "off" | "4steps" | "2steps" | "v15_4steps" | "v15_2steps";
  /** Sol-H3-VAE (2026-11-24): mirrors {@link GenerateRequest.sol_vae} — same
   * single builder, same "sent only as `true`" rule; it covers the chain's one
   * decode (Chained, V2V, Retake). */
  sol_vae?: boolean;
  /** Keep reference latents resident (台帳 §1-297): mirrors
   * {@link GenerateRequest.keep_reference_latents} — same single builder, same
   * "sent only as `true`" rule; it lets the following clips reuse the encoded
   * references. */
  keep_reference_latents?: boolean;
  /** Keep the text encoder's conditioning cached (台帳 §1-298): mirrors
   * {@link GenerateRequest.keep_text_conditioning} — same single builder, same
   * "sent only as `true`" rule; it lets the clips of a Chained job and the next
   * job skip the text encoder. */
  keep_text_conditioning?: boolean;
  /** Spark-H3 (裁定 113): mirrors {@link GenerateRequest.spark_h3} and its two
   * values — same single builder, same "all three only while on" rule; the
   * step count restarts at 0 for every clip (Chained, V2V, Retake). */
  spark_h3?: boolean;
  spark_h3_topk_ratio?: number;
  spark_h3_full_steps?: number;
  /** Text encoder combined read (台帳 §1-303): mirrors
   * {@link GenerateRequest.te_combined_read} — same single builder, same
   * "sent only as `true`" rule; the prompts of every clip (and the negative
   * prompt) are processed in one text encoder load at the start of the chain. */
  te_combined_read?: boolean;
  clips: ChainClip[];
  source_video?: SourceVideoSpec | null;
  source_audio?: SourceAudioSpec | null;
  /** Style/character or control IC-LoRAs applied uniformly to every clip and
   * every stage of the chain (Docs/API_REFERENCE.md §5.2, `api/models.py`).
   * Same `LoraSpec` type/validation as `GenerateRequest.loras`; there are no
   * per-clip strengths in v1. Parsed from the shared prompt's
   * `<lora:name:strength>` tags, same as `GenerateRequest.loras` (see
   * `modes/chained/chainUtils.ts`). */
  loras?: LoraSpec[];
  /** Opt into temporal-chunk upsampling (halo overlap + CPU offload) instead
   * of one whole-timeline GPU upsample pass, trading time for a flat VRAM
   * ceiling so long/high-res chains fit in 16GB (Docs/API_REFERENCE.md §5.2,
   * `api/models.py`). Server default is `false` (the old
   * one-pass path, unchanged behavior) — the WebUI must always send this
   * field explicitly (WebUI default `true`); omitting it silently falls back
   * to the one-pass upsample path permanently. */
  chunked_upsample?: boolean;
  /** Stage-2 window preset (`api/models.py` `GenerateChainRequest.stage2_window`,
   * owner decision 2026-08-09). `"standard"` is the server default and the
   * frozen 22/18 tile geometry; `"high_resolution"` switches to 19/12, which
   * costs ~14% fewer attention tokens per stage-2 window and so keeps high
   * resolutions inside the comfortable budget
   * (`shell/tokenBudget.ts`'s `CHAIN_COMFORT_TOKEN_BUDGET`) instead of spilling.
   * `"w25"`…`"w61"` (§3-165) are the wider ladder `(v, v - 4)`: fewer seams,
   * heavier tile.
   *
   * Unlike `chunked_upsample` above, this is OMITTED at its default — the
   * ordinary optional-field treatment every other field on this interface gets,
   * so a chain that doesn't opt in sends a request byte-identical to before this
   * field existed. Named for the geometry, not a duration: the advance is a
   * latent-frame count, so its wall-clock length depends on `frame_rate` (the UI
   * renders the seconds).
   *
   * `"full_length"` (§1-19) is a THIRD preset — one stage-2 window covering the
   * whole clip in a single tile (61 video-latent frames = 481 pixel frames, no
   * seams). It requires exactly 1 clip plus `source_audio` (the server 422s
   * otherwise), so it is only ever sent by the Single and Batch A2V builders
   * (`modes/batch/buildA2vChainPayload.ts`) as a fixed literal — it is not a
   * choice the interactive Chain screen offers, which is why
   * `shell/tokenBudget.ts`'s `Stage2Window` union deliberately leaves it out
   * (`"w61"` is a different, ordinary multi-tile window). */
  stage2_window?:
    | "standard"
    | "high_resolution"
    | "full_length"
    | "w25"
    | "w28"
    | "w31"
    | "w34"
    | "w37"
    | "w40"
    | "w43"
    | "w46"
    | "w49"
    | "w52"
    | "w55"
    | "w58"
    | "w61";
  /** Reference-video CONTROL IC-LoRA conditioning source, mirroring
   * `GenerateRequest.reference_video_id`: the `video_id` from
   * `POST /upload/video`. Requires at least one entry in `loras`; mutually
   * exclusive with `source_video` (Docs/API_REFERENCE.md §5.2, `api/models.py`).
   *
   * §1-15 (2026-08-11): the old "the chain must be exactly 1 clip" limit is
   * GONE. ONE long reference video is sent for the WHOLE chain and the server
   * slices it per clip by FRAME NUMBER (`chain_math.video_segment_windows`),
   * injecting each clip's own window into its stage-1 pass. A reference shorter
   * than the chain is not an error: the clips it does not reach are generated
   * without one. The upload is capped at `MAX_CHAIN_TOTAL_FRAMES` (11544)
   * frames, which is exactly what a maximal chain can consume. */
  reference_video_id?: string | null;
  /** 0.0-1.0; requires `loras` (Docs/API_REFERENCE.md §5.2, mirrors
   * `GenerateRequest.conditioning_attention_strength`). */
  conditioning_attention_strength?: number | null;
  /** 0.0-1.0; requires `loras` (Docs/API_REFERENCE.md §5.2, mirrors
   * `GenerateRequest.reference_video_strength`). */
  reference_video_strength?: number | null;
  /** NAG (2026-07-28, backend commit 2ae497b): additive contract, built
   * exclusively by `shell/nagSettings.ts`'s `nagRequestFields` and spread in
   * — omitted entirely when NAG is off, never sent individually. See that
   * module for the field meanings/defaults. */
  negative_prompt?: string;
  nag_enabled?: boolean;
  nag_scale?: number;
  nag_tau?: number;
  nag_alpha?: number;
  neg_method?: "nag" | "vsf";
  vsf_scale?: number;
  /** Acceleration (2026-07-31, backend §43): mirrors
   * `GenerateRequest.attention_backend` — same single builder
   * (`shell/accelerationSettings.ts`'s `accelerationRequestFields`), same
   * "omitted while `sage`" rule. */
  attention_backend?: "sdpa" | "sage";
  /** Acceleration (2026-08-01, backend §44): mirrors
   * `GenerateRequest.block_swap_prefetch` — same single builder
   * (`shell/accelerationSettings.ts`'s `accelerationRequestFields`), same
   * "omitted while server default" rule. */
  block_swap_prefetch?: boolean;
  /** Acceleration (2026-08-02, backend §48): mirrors
   * `GenerateRequest.keep_resident` — same single builder
   * (`shell/accelerationSettings.ts`'s `accelerationRequestFields`), same
   * "omitted while server default (`false`)" rule. */
  keep_resident?: boolean;
  /** Acceleration (2026-08-04, backend §51): mirrors
   * `GenerateRequest.fused_gguf_dequant_kernel` — same single builder
   * (`shell/accelerationSettings.ts`'s `accelerationRequestFields`), same
   * "omitted while server default (`true`)" rule. */
  fused_gguf_dequant_kernel?: boolean;
  /** Acceleration (2026-08-05, backend §52): mirrors
   * `GenerateRequest.vae_mode` — same single builder
   * (`shell/accelerationSettings.ts`'s `accelerationRequestFields`), same
   * "omitted while server default (`"default"`)" rule. */
  vae_mode?: "default" | "prune_vaed";
  /** Acceleration (2026-09-03, 台帳 §3-114): mirrors
   * `GenerateRequest.keep_resident_embeddings` — same single builder
   * (`shell/accelerationSettings.ts`'s `accelerationRequestFields`), same
   * "omitted while server default (`false`)" rule, and the same LTX 2.3-side
   * 422 on a `true`. */
  keep_resident_embeddings?: boolean;
  /** Output (§3-164): mirrors `GenerateRequest.embed_mp4_metadata` — same
   * single builder, same "sent only as `false`" rule. */
  embed_mp4_metadata?: boolean;
  /** Dynamic Prompts: mirrors `GenerateRequest.dynamic_prompts_*` — same
   * single builder (`dynamicPromptsRequestFields`), omitted while disabled. */
  dynamic_prompts_enabled?: boolean;
  dynamic_prompts_link_seed?: boolean;
  dynamic_prompts_write_template?: boolean;
  /** §1-17 Retake（選択範囲の撮り直し）。指定すると `clips` はちょうど 1 本
   * （その `num_frames` が窓の長さ＝窓長の単一ソース）でなければならず、
   * `source_video`/`source_audio`/`reference_video_id` とは排他。
   * 省略時はこれまでと 1 バイトも変わらない普通の chain リクエスト。 */
  retake?: RetakeSpec | null;
  /** 素材（末尾）。指定するとチェーンの最後尾が素材そのもので終わる。
   * `retake`/`source_audio`/`reference_video_id` とは排他、`source_video` とは
   * クリップ 1 本のときのみ併用可（2 本以上は 422）。省略時はこれまでと
   * 1 バイトも変わらない（additive 契約）。詳細は {@link EndSourceSpec}。 */
  end_source?: EndSourceSpec | null;
  /** Latent anchor（台帳 §1-308、MiniMax H3 だけ）: 連結で濃くなっていく色調を
   * クリップ 1 の統計へ寄せる補正。キーが無ければオフ（API の既定）。操作パネルは
   * 既定オンで、`constraints.chain.latent_anchor` が配信されていて、チェックが
   * 入っていて、使える（pi-H3 がオフ・クリップ 2 本以上）ときだけ 6 項目すべてを
   * 付けて送る（V2V でも送る。裁定 120）。詳細は {@link LatentAnchorSpec}。 */
  latent_anchor?: LatentAnchorSpec | null;
}

/** `GenerateChainRequest.latent_anchor`（台帳 §1-308）。フレームは 1 始まりで
 * 端を含む。省略した項目はサーバーが既定値で埋めて `metadata.request` に書き戻す
 * （操作パネルは 6 項目とも送る）。範囲と衝突はサーバーが正本で、違反は 422
 * （`h3_chain_math.latent_anchor_violation`）。 */
export interface LatentAnchorSpec {
  /** 補正の強さ（0〜1、既定 1.0）。 */
  strength?: number;
  /** なじませ区間: 補正の強さが最大になるフレーム（[O+1, max(O+1, F−O)]、O は
   * クリップ間の重なり、F はクリップ 2 以降で最も短いクリップの長さ。
   * O+1 = ランプなし）。 */
  ramp_end_frame?: number;
  /** 色調の基準区間（クリップ 1 の中、17m+1 から 17 の倍数または最終フレームまで、
   * 51 フレーム以上。クリップ 1 が 56 フレーム未満なら全体だけ。V2V では、終わりは
   * 引き継いだフレームより後ろ）。 */
  anchor_start_frame?: number;
  anchor_end_frame?: number;
  /** 補正の上限・濃さ（整数 %、0〜100、既定 20）。 */
  cap_contrast_pct?: number;
  /** 補正の上限・色味（整数 %、0〜200、既定 100）。 */
  cap_color_pct?: number;
}

/** `POST /generate/chain`'s 202 response (Docs/API_REFERENCE.md §3.13) —
 * same shape as `GenerateAcceptedResponse` plus `num_clips`. */
export interface GenerateChainAcceptedResponse {
  job_id: string;
  status: "queued";
  created_at: string;
  num_clips: number;
}

/** `POST /jobs/{id}/join`'s optional body (Docs/API_REFERENCE.md §3.17). The
 * WebUI always sends `{}` (server defaults: `audio_smoothing=true`,
 * `handle_crossfade_ms=300`) — no UI control exposes these knobs in M6. */
export interface JoinRequestBody {
  audio_smoothing?: boolean;
  handle_crossfade_ms?: number;
  /** V2V tail-keep: keep only this many trailing seconds of the uploaded
   * source before concatenating the continuation (server default 5.0). `0`
   * explicitly joins the source at full length. Clamped `>= 0` server-side
   * (`JoinRequest.source_tail_seconds`, `api/models.py`). */
  source_tail_seconds?: number;
}

/** `POST /jobs/{id}/join`'s response (Docs/API_REFERENCE.md §3.17,
 * `api/models.py`). Only the fields the WebUI actually reads are
 * declared; the real response has more (omitted here, exactly like
 * `AppConfig` above). */
export interface JoinResponse {
  job_id: string;
  joined_path: string;
  join_mode: string;
  source_normalized: boolean;
  /** Seconds of the source dropped from its head by the tail-keep trim (=
   * source full duration - kept duration), i.e. the offset at which the
   * continuation begins in the joined timeline. `0.0` when no trim ran
   * (`source_tail_seconds=0`, or the source was already at/under that length).
   * (`JoinResponse.trimmed_source_seconds`, `api/models.py`). */
  trimmed_source_seconds: number;
  /** The source's measured fps (ffprobe). `null` when it could not be probed
   * (`JoinResponse.source_fps`, `api/models.py`). */
  source_fps: number | null;
}

/** Alpha Gen 第 3 弾（出口）: the fill colors `POST /jobs/{id}/alpha/chroma`
 * accepts (`AlphaChromaColor`, `api/models.py`). The hex values live on the
 * server only (Docs/ALPHAGEN_DESIGN.md §10.2); `jobs/alphaColors.ts` holds the
 * order the dropdown shows them in. */
export type AlphaChromaColor = "white" | "red" | "yellow" | "green" | "aqua" | "blue" | "magenta" | "black";

/** The matte levels the Alpha Gen exits apply before compositing
 * (`AlphaThresholds`, `api/models.py`; Docs/ALPHAGEN_DESIGN.md §10.1): at or
 * below `transparent_threshold` -> 0, at or above `opaque_threshold` -> 255,
 * linear in between. Both 0..255 integers with transparent <= opaque; the
 * server defaults are 7 / 248. Also the body of `POST /jobs/{id}/alpha/rgba`
 * (every field optional there). */
export interface AlphaThresholds {
  transparent_threshold: number;
  opaque_threshold: number;
}

/** `POST /jobs/{id}/alpha/chroma`'s body (`AlphaChromaRequest`). */
export interface AlphaChromaRequestBody extends AlphaThresholds {
  color: AlphaChromaColor;
}

/** `POST /jobs/{id}/alpha/rgba | chroma`'s synchronous 200
 * (`AlphaOutputResponse`, `api/models.py`). `reused` is true when the file
 * already existed with the same thresholds (and color) and nothing was made;
 * `color` is `null` for `rgba`. `path` is store-relative. */
export interface AlphaOutputResponse {
  job_id: string;
  kind: "rgba" | "chroma";
  color: string | null;
  transparent_threshold: number;
  opaque_threshold: number;
  path: string;
  reused: boolean;
}

/** `JobResponse.alpha` (`AlphaOutputsInfo`): the Alpha Gen exit outputs that
 * exist now and the thresholds each was made with. An entry is present only
 * when both the server's record and the file exist; `chroma` is keyed by
 * color name (one file per color). */
export interface AlphaOutputsInfo {
  rgba: AlphaThresholds | null;
  chroma: Record<string, AlphaThresholds>;
}

export type JobStatus = "queued" | "running" | "completed" | "failed" | "cancelled";

export interface JobResult {
  video_url: string;
  duration_seconds: number;
  resolution: string;
  file_size_bytes: number;
  generation_time_seconds: number;
  seed_used: number;
  output_path: string;
  metadata_path: string;
}

export interface JobResponse {
  job_id: string;
  status: JobStatus;
  progress: number | null;
  current_step: number | null;
  total_steps: number | null;
  stage: string | null;
  clip: number | null;
  clip_count: number | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  error: string | null;
  /** True when the job is a chain continuation of an uploaded source video
   * (it carried a `source_video` spec) — the only jobs `POST /jobs/{id}/join`
   * accepts, and the gate the WebUI uses to show the Join controls
   * (`jobs/joinUtils.ts`). The server derives this from the job's chain
   * request; it is NOT recoverable from {@link JobResponse.request}, which is
   * the whitelisted per-clip `GenerateRequest` and never carries
   * `source_video` (`JobResponse.is_v2v`, `services/job_store.py`). */
  is_v2v: boolean;
  /** True when a `joined.mp4` currently exists next to the job output (a join
   * has run and not been deleted); `false` otherwise (`JobResponse.joined`,
   * file-existence based, `services/job_store.py`). */
  joined: boolean;
  /** Alpha Gen 第 3 弾: `null` (or absent, from an older server) when the job
   * is not an Alpha Gen job (no `matte.mkv` next to its output); otherwise the
   * exit outputs that exist now (`{rgba: null, chroma: {}}` before any was
   * made). The gate for the job card's ✂🪣💾🔁 controls
   * (`jobs/AlphaControls.tsx`; `JobResponse.alpha`, `services/job_store.py`). */
  alpha?: AlphaOutputsInfo | null;
  /** Echoed per-clip `GenerateRequest` (`to_clip_request` server-side): the
   * fields of {@link GenerateRequest} plus the server-only ones
   * (negative_prompt/num_inference_steps/guidance_scale/pipeline) the WebUI
   * never renders. Chain-only fields (source_video/source_audio/clips/...) are
   * NOT present here — use {@link JobResponse.is_v2v} to detect a V2V job. */
  request: Record<string, unknown>;
  result: JobResult | null;
}

export interface DeleteJobResponse {
  job_id: string;
  /** Present when the job had already finished: record + output dir removed. */
  deleted?: boolean;
  /** Present when the job was still in flight: best-effort cancel requested,
   * it will settle on `cancelled` after the current step finishes. */
  cancel_requested?: boolean;
  status?: JobStatus;
}

export interface GpuInfo {
  available: boolean;
  name: string | null;
  vram_total_mb: number;
  vram_used_mb: number;
  vram_free_mb: number;
}

export interface QueueInfo {
  mode: string;
  pending: number;
  running: number;
  completed: number;
  failed: number;
}

export interface StatusResponse {
  server: string;
  version: string;
  host: string;
  port: number;
  pipeline_loaded: boolean;
  pipeline_type: string | null;
  gpu: GpuInfo;
  queue: QueueInfo;
  /** Optional (defensive): the pipeline's own state machine, one of
   * `"unloaded" | "loading" | "ready" | "running" | "error"`
   * (`services/pipeline_manager.py`'s `STATE_*` constants, surfaced by
   * `GET /status` since the multi-engine groundwork §3-97 P6). Typed as a bare
   * `string` on purpose — an unknown future value must not become a type
   * error, and every reader compares against a literal it knows.
   *
   * Why it exists: `pipeline_loaded` is `false` BOTH while nothing is loaded
   * and while a load is in flight, so before this field the WebUI could not
   * tell "idle" from "busy loading a base model" and showed the plain
   * "server online" badge for the several minutes a swap takes
   * (`Docs/MULTI_ENGINE_DESIGN.md` §5.5(b)/§6.5). `modes/single/useServerStatus.ts`
   * is the single reader; absent (older backend) simply means the old
   * behaviour, never an error. */
  state?: string;
  /** Optional (defensive): the id of the base model the pipeline is currently
   * on (`"LTX23"`, …), retained across an unload. Same additive/optional rule
   * as {@link StatusResponse.state}. `shell/useBaseModels.ts` drives the
   * header dropdown off `GET /models` instead (which carries the selectable
   * list too), so this is currently diagnostic/forward-compat only. */
  base_model?: string | null;
  /** Optional (defensive): the acceleration capability block (backend §43,
   * 2026-07-31). Absent from every backend older than that commit, so every
   * reader must treat it — and each field inside it — as optional and never
   * assume presence; `shell/accelerationSettings.ts`'s `sageAvailability` is
   * the single reader, and it maps "missing" to `null` ("unknown"), NOT to
   * `false`. Same optional-section shape as `AppConfig.model` below. Note
   * `StatusResponse` is itself only the part of `/status` this WebUI reads
   * (the real response also carries e.g. `vram_optimization`). */
  acceleration?: {
    /** Every backend this build knows sends `["sdpa", "sage"]`; the WebUI
     * renders its own fixed two buttons rather than driving them off this
     * list, so it is here for diagnostics/forward-compat only. */
    attention_backends?: string[];
    sage_available?: boolean;
    /** Optional (backend §44, 2026-08-01): whether the server is running with
     * block-swap prefetch available (same predicate as the real per-job
     * gate). Absent from every backend older than §44; treated as "unknown"
     * by `shell/accelerationSettings.ts`'s `blockSwapPrefetchAvailability`,
     * same as a missing `sage_available`. */
    block_swap_prefetch_available?: boolean;
    /** Optional (裁定 113): whether this environment can run Spark-H3 (the
     * worker's check once a model is loaded, the H3 environment's files
     * before that; always `false` on the server's mock backend). Absent from
     * every older backend; treated as "unknown" by
     * `shell/accelerationSettings.ts`'s `sparkH3Availability`, same as a
     * missing `sage_available`. */
    spark_h3_available?: boolean;
  };
  /** Optional (defensive): the object-tracking capability block (§3-54,
   * 2026-09-11). Absent from every backend older than that change — and, unlike
   * `acceleration`, absent is the EXPECTED state on most installs, because the
   * tracking module is an opt-in install (`install-UETrack.bat`) rather than
   * part of `setup.bat`.
   *
   * Only two fields, deliberately (`Docs/OBJECT_TRACKING_DESIGN.md` §4.5): the
   * panel has exactly two things to do — run, or explain why it cannot — so a
   * richer block would only be diagnostics nobody reads. `reason` is present
   * ONLY when `available` is false, and takes one of two values:
   *  - `"not installed"` — the `.venv-utils` python or the weights are missing;
   *  - `"worker failed"` — both are there but the worker would not start.
   * Typed as a bare `string` for the same forward-compat reason
   * {@link StatusResponse.state} is: an unknown future reason must not become a
   * type error. `AppShell` derives the panel's availability off this in one
   * line (the `sage_available` arrangement — one poll, read where it is used). */
  tracking?: {
    available: boolean;
    reason?: string;
  };
  /** Optional (defensive): whether each pi-H3 choice's file is installed
   * (ruling 118 ④) — `{available: {"4steps": bool, "2steps": bool,
   * "v15_4steps": bool, "v15_2steps": bool}}`, `true` when the file exists and
   * meets the size floor. A TOP-LEVEL block in the `tracking` shape, NOT inside
   * {@link StatusResponse.acceleration} (that block carries only the
   * environment's capabilities), and on `/status` rather than `GET /models`
   * because this poll repeats every 10 seconds, so an install while the app is
   * open reaches the panel on its own. Judged on every request, whichever base
   * model is loaded. Absent from every older backend; every field is treated as
   * optional, and "missing" means "unknown", never "not installed"; an explicit
   * `false` disables the choice in Settings and turns a stored one back to Off
   * — `shell/accelerationSettings.ts`'s `piH3ChoiceUnavailable` is the single
   * reader. */
  pi_h3?: {
    available?: Partial<Record<"4steps" | "2steps" | "v15_4steps" | "v15_2steps", boolean>>;
  };
}

export interface GenerationPreset {
  width: number;
  height: number;
  crop_output: CropOutput | null;
  num_frames: number;
}

export interface GenerationDefaults {
  width: number;
  height: number;
  crop_output: CropOutput | null;
  num_frames: number;
  frame_rate: number;
  seed: number;
}

export interface UploadLimits {
  max_image_size_mb: number;
  allowed_image_extensions: string[];
  max_video_size_mb: number;
  allowed_video_extensions: string[];
  max_audio_size_mb: number;
  allowed_audio_extensions: string[];
}

export interface AppLimits {
  max_width: number;
  max_height: number;
  max_num_frames: number;
  max_conditioning_images: number;
  phase1_max_concurrent_jobs: number;
  spill_free_frames: Record<string, number>;
  v2v_context_frames_default: number;
  v2v_context_frames_min: number;
  v2v_context_frames_max: number;
  /** §1-17 Retake の窓長の下限・上限（生成 fps 上の画素フレーム数、いずれも
   * 8n+1）。169 は「stage-2 のタイル1枚に収まる最大の画素フレーム数」という
   * 幾何そのもの（既定の窓 standard での値）で、73 は自由中間潜在が成立する最小窓
   * （`outputs/retake_spike/T1_RESULTS.md` C1 の実測）。サーバの
   * `LimitsConfig` に公開されている 2 定数だけを写しており、糊代（頭25/尾24）は
   * UI 非公開なのでここには出さない。
   *
   * 操作パネルの扱いは 2 つで異なる。下限はこの値を読み、読めないとき（古い
   * サーバ・`GET /config` 失敗）だけ `timeline/retakeWindow.ts` の
   * `RETAKE_WINDOW_MIN_PX` へ戻る。上限は §3-165 以降、操作パネルは読まない
   * （選んだ Stage-2 の窓から `retakeMaxWindowPx` で決まる。
   * `timeline/retakeWindow.ts` 参照）。 */
  retake_window_min_frames: number;
  retake_window_max_frames: number;
  /** 素材（末尾）の `end_source.context_frames` の既定値・下限・上限
   * （いずれも**8 の倍数**。既定 72／下限 8／上限 136）。冒頭の
   * `v2v_context_frames_*` が 8n+1 なのと非対称なのは、因果 VAE の末尾グリッド
   * がそうなっているため（{@link EndSourceSpec} 参照）。
   *
   * **UI はこの 3 つを読まない**。窓内モード（2026-08-17）の錨は素材にもサーバ
   * 既定にも依らない定数で、`timeline/tailAlign.ts` の
   * `END_SOURCE_CONTEXT_FRAMES = 8`（実機比較で決めた値）を常に明示送信する。
   * 既定 72 を種にする箇所も、上限 136 と突き合わせる箇所も存在しない。
   * フィールド自体はサーバ契約として残す。 */
  end_context_frames_default: number;
  end_context_frames_min: number;
  end_context_frames_max: number;
  /** stage-2 の 1 回分が快適に収まる注意トークン数の上限（トークン =
   * （幅//32）×（高さ//32）× 潜在フレーム数）。Chained 画面の解像度スライダーに
   * 引く目安線と、速度低下の注意書きの基準になる。サーバはこの値で何も判定
   * しない純粋な助言値で、VRAM 容量に応じて `config.yaml` で上下できる。
   *
   * **オプショナル**（この鍵を持たない古いサーバがあり得るため）。読む側は必ず
   * `shell/tokenBudget.ts` の `resolveChainComfortBudget` を通すこと——欠落・0・
   * 負・NaN のときは同ファイルのミラー定数 40,000 へ落ちる。生の値を直接
   * 参照してはならない。 */
  chain_comfort_token_budget?: number;
  /** Create（単発 `/generate`）1 発が快適に収まる注意トークン数の上限（トークン
   * = （幅//32）×（高さ//32）× 潜在フレーム数）。`chain_comfort_token_budget`
   * とは別軸——あちらは Chained のstage-2 1 窓、こちらは単発 1 パス全体。混同
   * しないこと。サーバはこの値で何も判定しない純粋な助言値。
   *
   * **表を持たない古いサーバ向けの互換値**（2026-08-31）。今のサーバは
   * {@link AppLimits.comfort_budgets} でエンジン系統×条件ごとの予算を配信し、
   * こちらのスカラ鍵は互換のために残っているだけ——`comfort_budgets` が無い
   * サーバに当たったとき、`shell/comfortTable.ts` の互換シムが
   * 「5つの高速化トグル（sage・block_swap_prefetch・keep_resident・
   * fused_gguf_dequant_kernel・vae_mode=prune_vaed）が全て on」のときだけ
   * この値を単発予算として採用する（＝2026-08-31 以前と完全に同じ挙動）。
   *
   * **オプショナル**（この鍵を持たない古いサーバ対応）。読む側は必ず
   * `shell/comfortTable.ts` の `resolveSingleComfortBudget` を通すこと
   * ——欠落・0・負・NaN のときは同ファイルのミラー定数 44,880 へ落ちる。生の
   * 値を直接参照してはならない。 */
  single_comfort_token_budget?: number;
  /** 快適上限マーカーの配信テーブル（2026-08-31）。エンジン系統 id
   * （`BaseModelBlock.engine_family`。`"ltx"`／`"ltx25"`／`"h3"`）→ そのエンジンの
   * プロファイル。将来のモデル追加・高速化トグル追加に**行の追加だけ**で
   * 対応するための骨格で、フロントは条件をハードコードしない。
   *
   * **読む側は必ず `shell/comfortTable.ts` の `resolveComfortRow`（行数の線は
   * `resolveSequenceRowsBudget`）を通すこと。**
   * 生の `rows` を自前で走査してはならない——実効の高速化設定への写像
   * （sage の3値・keepResident の畳み込み）と、不正値の正規化（予算が正の
   * 有限数でなければミラー定数／`spatial_factor` < 1 → 32／
   * `temporal_factor` < 1 → 8）は全てそこに1箇所だけある。
   *
   * **一致する行が無い（＝`resolveComfortRow` が `null`）のは異常ではなく
   * 正常な状態**で、呼び手はレガシーの {@link AppLimits.spill_free_frames}
   * へ落ちる（ただし表にその系統のプロファイル自体が無いときは、Create と
   * 右クリックの事前入力はマーカーを出さない。プロファイルが
   * {@link EngineComfortProfile.single_rows_budget} を持つ系統〔MiniMax H3〕は
   * その行数の線でマーカーを引き、レガシー表へは落ちない——どちらも
   * `comfortTable.singleLegacySpillTable`）。
   * とくに LTX 2.3 の 4bit と Q6_K の既定構成は**意図的に**行を持たない
   * （8bit 行は条件が種別だけなので、8bit なら既定構成でも一致する）：素の VAE
   * デコーダのせいで快適境界がトークン数に対して単調でなく（境界がデコードの
   * チャンク数増分 7→8／4→5／2→3 と一致する）、1本のトークン線では表せない
   * ため、`spill_free_frames` が正である。2026-08-31 の再測定は3解像度
   * （1280×768・1920×1088・2560×1472）が対象で、うち2つが動いた——
   * 512×320・960×576 は API 上限 481 で頭打ちのため測定対象外（据え置き）。
   * 「`ltx` に requires 空の行を足せば全構成で賢くなる」というのは誤り。
   *
   * **オプショナル**（この鍵を持たない古いサーバ対応）。欠落時は
   * `resolveComfortRow` の互換シムが働く——
   * {@link AppLimits.single_comfort_token_budget} の doc を参照。 */
  comfort_budgets?: Record<string, EngineComfortProfile>;
}

/** {@link EngineComfortProfile} の1行。上から順に、`requires` の**全鍵**が
 * 実効の高速化設定に一致した**最初の行**が採用される（`shell/comfortTable.ts`
 * の `resolveComfortRow`）。 */
export interface ComfortRow {
  /** サーバ語彙（リクエストのフィールド名）で書かれた適用条件。空 `{}` は
   * 「無条件」＝どの高速化設定でもこの行が当たる。フロントが知らない鍵を
   * 要求する行は**不一致**として扱われる（安全側）。
   *
   * 鍵 `weight_class`（`"4bit"`／`"8bit"`／`"q6k"`）は重みファイルの種別で、
   * 照合材料は `GET /models` の {@link BaseModelBlock.transformer_weight_class}
   * （第 9 弾・§1-31。配信される行はすべてこの鍵を持つ）——種別が分からない
   * あいだは材料に入らないので、種別つきの行は不一致＝落ち先へ進む。 */
  requires: Record<string, string | boolean>;
  /** Create（単発 `/generate`）1 発分の快適トークン予算。 */
  single_budget: number;
  /** Chained の stage-2 1 窓分の快適トークン予算。 */
  chain_budget: number;
  /** Alpha Gen（Edit タブ・1 段原寸）の快適トークン予算。軽量モードでは使わず
   * {@link single_budget} が効く。`null`／欠落 ＝ この行には Alpha Gen の線が無い
   * （操作パネルは線を出さない）。 */
  alpha_gen_budget?: number | null;
}

/** 1つのエンジン系統ぶんの快適予算プロファイル（{@link AppLimits.comfort_budgets}
 * の値）。係数は将来モデル用にサーバが持つ——現行の LTX 系はいずれも 32/8。 */
export interface EngineComfortProfile {
  /** 動画 VAE の空間圧縮率：`spatial_factor` × `spatial_factor` ピクセルが
   * 潜在1マス。現行は 32。 */
  spatial_factor: number;
  /** 潜在フレーム1つあたりの画素フレーム数（`8n+1` グリッドの `n` 係数）。
   * 現行は 8。 */
  temporal_factor: number;
  /** 上から順に評価される条件行。空配列は「このエンジンにトークンの賢い線は
   * 無い」という正当な状態で、Create はレガシー表へ落ちる——ただし
   * {@link single_rows_budget} が `null` でない系統（MiniMax H3）は落ちず、
   * 行数の線でマーカーを引く。 */
  rows: ComfortRow[];
  /** 画角拡張（Outpainting、Edit タブ）の快適トークン予算。**{@link rows} の外に
   * ある固定線**で、加速構成には連動しない（オーナー裁定 J1・2026-09-05）。
   *
   * `null`／欠落 ＝ **線が無い** ＝ クライアントは画角拡張の快適超過警告を
   * 一切出さない（未較正の系統に仮の数字を当てない）。読む側は必ず
   * `shell/outpaintBudget.ts` の `resolveOutpaintComfortBudget` を通すこと。
   *
   * 数値の正本はバックエンドの `Docs/COMFORT_LIMIT_TABLE.md` §9。 */
  outpaint_budget?: number | null;
  /** 台帳 §1-119: 単発（Single）の行数の線——DiT に入る総行数 S の上限
   * （MiniMax H3。超えると VRAM 不足で失敗する可能性がある）。連結（Chained）の
   * 各クリップにも同じ線を当てる（台帳 §1-276）。`null` でなければ
   * 「行数の線で表す系統」で、{@link rows} の照合もレガシー表への落ちも
   * 行わない。サーバは LTX のプロファイルにも `null` で配る。
   *
   * 読む側は必ず `shell/comfortTable.ts` の `resolveSequenceRowsBudget`／
   * `singleLegacySpillTable` を通すこと（Chained の各クリップも
   * `resolveSequenceRowsBudget` を読む）。数値の正本はバックエンドの
   * `Docs/COMFORT_LIMIT_TABLE.md` §17・§18。 */
  single_rows_budget?: number | null;
  /** 台帳 §1-286: 重みの形式の種類ごとの行数の線（鍵は
   * {@link TransformerQuantClass} の部分集合。LTX は `{}`）。鍵に無い種類・
   * 種類が `null` のときは {@link single_rows_budget} が既定値として効く。
   *
   * 読む側は必ず `shell/comfortTable.ts` の `resolveSequenceRowsBudget` を
   * 通すこと。数値の正本はバックエンドの `Docs/COMFORT_LIMIT_TABLE.md` §21・§22。
   * 古いバックエンドは鍵を送らない。 */
  single_rows_budget_by_quant_class?: Record<string, number> | null;
}

/** One entry of `AppConfig.model.ic_loras` (Docs/API_REFERENCE.md §3.2) — a
 * control IC-LoRA the server has registered, surfaced in Create's IC-LoRA
 * dropdown (N2, `modes/single/GenerationForm.tsx`). The real backend may send
 * either a bare path string (legacy) or this richer object; the WebUI only
 * ever reads the enclosing map's KEYS (the selectable name), never `path`/
 * `preprocess`, so both shapes are accepted by `AppConfig.model.ic_loras`'s
 * `string | IcLoraEntry` union below. */
export interface IcLoraEntry {
  path: string;
  preprocess: "none" | "canny" | "dwpose" | "depth";
}

/** Subset of `AppConfig.model_dump()` (`GET /config`) the WebUI reads.
 * The real response has additional sections (server/model/vram/output) that
 * the WebUI never needs and are omitted here. */
export interface AppConfig {
  generation_presets: Record<string, GenerationPreset>;
  generation_defaults: GenerationDefaults;
  limits: AppLimits;
  upload: UploadLimits;
  /** Optional (defensive): the real backend's `model` section carries more
   * than this — `ic_loras` is the only piece the WebUI reads (Create's
   * control-LoRA dropdown, N2). Absent from `FALLBACK_APP_CONFIG` and
   * possibly from older backends, so every reader must treat this as
   * optional (`config.model?.ic_loras ?? {}`), never assume presence. */
  model?: {
    ic_loras?: Record<string, string | IcLoraEntry>;
  };
  /** Optional (defensive): the real backend's `server` section carries more
   * than this — `api_key` is the only piece the WebUI reads (N13's
   * set/unset status badge, `shell/apiKeyStatus.ts`). Absent from
   * `FALLBACK_APP_CONFIG` and possibly from older backends, so every reader
   * must treat this as optional, never assume presence. The raw value must
   * never be rendered — only its presence/length (see `redactConfig.ts` for
   * the display-time redaction, and `apiKeyStatus.ts` for the presence
   * check). */
  server?: {
    api_key?: string | null;
  };
}

export interface BackendErrorDetail {
  loc: unknown[];
  msg: string;
  type: string;
}

export interface BackendErrorEnvelope {
  error: {
    code: string;
    message: string;
    job_id?: string;
    detail?: BackendErrorDetail[] | string;
  };
}

/** The model categories this WebUI knows how to render (Docs/API_REFERENCE.md
 * §3.3/§3.5, `services/model_registry.py`'s `CATEGORIES`). Since the
 * multi-engine groundwork (§3-97 P3a) the category SET is declared per base
 * model in its descriptor (`scripts/manifests/<base>.json`'s `categories`) and
 * the DISPLAY ORDER comes from the server response — see
 * `shell/useModels.ts`'s `categoryOrder`. This union is kept as the typed
 * shape of the per-category selection state. `transformer` is the
 * video-generation GGUF, `text_encoder` the Gemma GGUF, `video_vae`/`audio`
 * the safetensors VAE components (`audio` also carries the vocoder — see
 * `services/model_registry.py`'s module docstring). */
export type ModelCategory = "transformer" | "text_encoder" | "video_vae" | "audio";

/** The reserved NAME of the injected per-category default entry
 * (`services/model_registry.py` `DEFAULT_NAME`). Always present, always
 * selectable, never removed by a rescan. */
export const MODEL_DEFAULT_NAME = "default";

/** One row of a `GET /models` category listing (Docs/API_REFERENCE.md §3.5,
 * `services/model_registry.py` `ModelEntryInfo.as_dict`). `path` is a
 * display-only, project-relative path (or bare filename) — never an
 * absolute path outside the project; `name` is the only identifier ever sent
 * back in `PipelineLoadRequest.models`. `exists: false` means the entry is
 * registered (config or a previous scan) but its file is currently missing
 * on disk — still selectable (a load against it fails with
 * `MODEL_FILE_MISSING`), so the WebUI keeps it in the dropdown with a
 * "missing" annotation rather than hiding it. */
export interface ModelEntry {
  name: string;
  path: string;
  is_default: boolean;
  exists: boolean;
  source: "config" | "scan";
}

/** One category block of `GET /models`'s response (Docs/API_REFERENCE.md
 * §3.5). `active` is the NAME used by the last successful `/pipeline/load`
 * for this category (`"default"` until an explicit selection succeeds) —
 * retained even while the worker is unloaded (`pipeline_loaded` in
 * `StatusResponse` is a separate concern). `entries` is default-first, then
 * the rest sorted by name (server-side order; the WebUI must not re-sort). */
export interface ModelCategoryBlock {
  default: string;
  active: string;
  entries: ModelEntry[];
}

/** One entry of `GET /models`'s `base_models[]` — a declared BASE MODEL (the
 * unit the user picks in the header dropdown), with its own three-layer model
 * listing and its install state (`api/models_registry.py`'s `list_models`,
 * multi-engine groundwork §3-97 P3a; `Docs/MULTI_ENGINE_DESIGN.md` §5.1).
 *
 * `installed` vs `present` is the distinction the dropdown is built on:
 *  - `present: false` — not a single default file is on disk. Selecting it
 *    must NOT hit the API at all; the WebUI answers with the "run
 *    `install-<id>.bat`" guidance (`Docs/MULTI_ENGINE_DESIGN.md` §6.2 guard 2).
 *  - `present: true, installed: false` — a PARTIAL install (some categories
 *    still listed in `missing_categories`). Selecting it does go to the
 *    server, which fails loud with a specific reason.
 *  - `installed: true` — every category's default file is there.
 *
 * `categories` mirrors the top-level {@link ModelsResponse.categories} block
 * for THIS base model. For a base model that is not the active one, `active`
 * is the selection it last loaded (what a `base_model`-only switch tries
 * first), `"default"` where that name is no longer listed. The DISPLAY ORDER is
 * {@link BaseModelBlock.category_order}, never this object's key order — see
 * that field. */
export interface BaseModelBlock {
  /** Descriptor id — the value `PipelineLoadRequest.base_model` takes, and the
   * `<id>` in the `install-<id>.bat` guidance (e.g. `"LTX23"`, `"LTX25"`). */
  id: string;
  /** Human-facing label (e.g. `"LTX 2.3"`). The dropdown renders THIS, never
   * a hard-coded literal — adding a base model is a server-side descriptor
   * change only. */
  display_name: string;
  /** Inference-engine lineage (`"ltx"`, …). The server takes it from the base
   * model's descriptor (`scripts/manifests/<base>.json`), never from anything
   * the WebUI sends (`Docs/MULTI_ENGINE_DESIGN.md` §2.1).
   *
   * Since 2026-08-31 this is no longer purely diagnostic: it is the key into
   * {@link AppLimits.comfort_budgets}. NON-optional on the wire — a reader
   * that still writes `?? ""` is defending against a backend older than
   * §3-97, not against a normal response, and `""` is exactly what
   * `shell/comfortTable.ts`'s `resolveComfortRow` treats as "engine unknown"
   * (→ the compatibility shim, i.e. today's behaviour). */
  engine_family: string;
  /** The weight class of the transformer file this base model has SELECTED
   * (§1-31, 2026-10-06): `"4bit"` (Q4_K GGUF, w4a8), `"8bit"` (fp8,
   * fp8_scaled, int8, int8_convrot — mixed files count as 8bit), `"q6k"`
   * (Q6_K GGUF), or `null` when the server could not tell (Q8_0, bf16, an
   * unreadable file). The server judges it from the file's header.
   *
   * Only the ACTIVE base model carries a value; every other entry is `null`.
   * It is the `weight_class` key a served {@link ComfortRow.requires} is
   * matched against — read it through `shell/useBaseModels.ts`'s
   * `activeWeightClass`, which folds `null`/absent into `""` ("unknown": the
   * matcher then adds no `weight_class` and every typed row misses).
   *
   * Optional: a backend older than §1-31 omits the field. */
  transformer_weight_class?: string | null;
  /** §1-107: which MiniMax H3 transformer the ACTIVE base model has loaded,
   * judged from the whole file's SHA-256 against the descriptor:
   * `"fl2va"` (keyframe rows), `"ref2va"` (reference blocks), or `null` when
   * the file matches neither (a Hybrid, a renamed or third-party file) or
   * the base model is not active. Read it through `shell/useBaseModels.ts`'s
   * `activeTransformerRole`.
   *
   * Optional: a backend older than §1-107 omits the field. */
  transformer_role?: TransformerRole | null;
  /** §1-286: the quantisation kind of the MiniMax H3 transformer the ACTIVE
   * base model has SELECTED, judged from the file's safetensors header: one
   * of {@link TransformerQuantClass}, or `null` for an LTX base model, an
   * inactive one, or a file the server could not read. It picks the per-kind
   * line in
   * {@link EngineComfortProfile.single_rows_budget_by_quant_class} — read it
   * through `shell/useBaseModels.ts`'s `activeQuantClass`.
   *
   * Optional: a backend older than §1-286 omits the field. */
  transformer_quant_class?: TransformerQuantClass | null;
  active: boolean;
  installed: boolean;
  present: boolean;
  missing_categories: string[];
  /** The order to render this base model's category dropdowns in: the
   * descriptor's own declaration order (`scripts/manifests/<base>.json`),
   * published as an ARRAY on purpose.
   *
   * `categories` below carries the same order in its keys, but a JSON
   * OBJECT's key order does not reliably survive the trip to this WebUI: the
   * response reaches us through the AviUtl2 plugin's WebView2 message channel,
   * and on 2026-08-20 the Settings dropdowns rendered alphabetised
   * (audio / text_encoder / transformer / video_vae) from a response the
   * server had emitted in descriptor order. An array's element order has no
   * such ambiguity, so this — not `Object.keys(categories)` — is what
   * `shell/useModels.ts` renders by.
   *
   * Optional purely defensively: a backend older than this fix omits it, and
   * `resolveCategoryOrder` falls back rather than assuming presence. */
  category_order?: string[];
  /** Feature names this base model's ENGINE cannot run (§3-98 Phase 5; each
   * engine adapter's `UNSUPPORTED_FEATURES`, `services/engines/<family>/adapter.py`).
   * `[]` for a base model with no restrictions.
   *
   * The WebUI greys out the tabs and panels it RECOGNISES here and ignores the
   * rest; a name it has never heard of is not an error, just a feature this
   * build has no control for. Enforcement is always the server's: `POST
   * /generate` answers 422 `FEATURE_UNSUPPORTED` for anything that arrives
   * anyway (a page left open across a base-model switch, a script).
   *
   * Optional purely defensively: a backend older than §3-98 P5 omits it, and
   * "omitted" must read as "no restrictions", never as "everything is off".
   *
   * Read the live array, never a list in a comment: which names an engine
   * publishes is the server's fact, and the names this WebUI acts on are
   * `shell/featureScope.ts`'s `FEATURE_UI`. */
  unsupported_features?: string[];
  /** The numeric rules this base model's engine checks a `POST /generate`
   * against — the backend builds it from the engine adapter's own rule table,
   * the one place those rules live. The WebUI reads it for Create's frame
   * grid, size multiple, fps range and the sampling sliders; see
   * `shell/generationConstraints.ts`, which also holds the LTX values used
   * while it is absent.
   *
   * Optional purely defensively: a backend that predates the key omits it,
   * and "omitted" must read as "the LTX rules". */
  constraints?: BaseModelConstraints | null;
  categories: Record<string, ModelCategoryBlock>;
}

/** `BaseModelBlock.constraints.num_frames`: valid values are
 * `step * n + offset` within `[min, max]`. */
export interface NumFramesConstraint {
  step: number;
  offset: number;
  min: number;
  max: number;
}

/** An inclusive `[min, max]` range. `min === max` means "fixed at this value"
 * — the WebUI then disables the field and sends that value. */
export interface RangeConstraint {
  min: number;
  max: number;
}

/** One sampling slider's range, slider step and server default. */
export interface SamplingParamConstraint {
  min: number;
  max: number;
  step: number;
  default: number;
}

/** 台帳 §1-308: `constraints.chain.latent_anchor` as `GET /models` publishes it
 * (`services/engines/ltx/request_rules.py`'s `LatentAnchorLimits.as_dict`).
 * The three sliders are fixed ranges; the two clip-dependent settings publish
 * their rule only: `ramp_end_frame` runs from `min` to `F - max_margin` (never
 * below `min`), its `default` clamped into that range; the anchor window sits
 * on `step` frames of clip 1 (its end may also be the clip's last frame), is
 * at least `min_frames` long, and is the whole clip under `fixed_below`
 * frames. */
export interface LatentAnchorConstraint {
  strength: SamplingParamConstraint;
  cap_contrast_pct: SamplingParamConstraint;
  cap_color_pct: SamplingParamConstraint;
  ramp_end_frame: { min: number; default: number; max_margin: number };
  anchor_window: { step: number; min_frames: number; fixed_below: number };
  formula_version: number;
}

/** The three sampling sliders a non-distilled engine exposes. */
export interface SamplingConstraints {
  num_inference_steps: SamplingParamConstraint;
  shift_video: SamplingParamConstraint;
  shift_audio: SamplingParamConstraint;
}

/** `BaseModelBlock.constraints`. `sampling: null` means "this engine has no
 * user-facing sampling knobs" (LTX: distilled), and Create keeps the reserved
 * CFG row (`ReservedFields`) in place of the sliders. */
export interface BaseModelConstraints {
  num_frames: NumFramesConstraint;
  dimension_multiple: number;
  frame_rate: RangeConstraint;
  sampling: SamplingConstraints | null;
  /** Where a keyframe (`conditioning_images[].frame_idx > 0`) may sit: `0`,
   * and `offset + k * step` up to the last one that fits (LTX `8`/`1`, MiniMax
   * H3 `1`/`0` = any frame). Optional purely defensively: a backend that
   * predates the key omits it, and "omitted" reads as the LTX grid. */
  keyframes?: { step: number; offset: number };
  /** §1-111: the text encoder's prompt-token limit (LTX 1024; tokens past it
   * are cut silently). `null` = not confirmed for the engine (MiniMax H3). Optional
   * defensively like `keyframes`: omitted reads as "no limit known". */
  prompt_token_limit?: number | null;
  /** Single-clip A2V (the source audio rides on `/generate`): present only
   * for an engine that takes it (MiniMax H3), with the Strength slider's
   * range, step and default. Absent/`null` = A2V goes through `/generate/chain`
   * as before (LTX, or a backend that predates the key). */
  source_audio?: { strength: SamplingParamConstraint } | null;
  /** §1-107: the Ref2VA reference inputs' limits — per-kind slot
   * counts, the mixed-total cap, the per-kind total seconds of videos and of
   * audios, and the shortest clip before a warning. Present only for an
   * engine that takes references (MiniMax H3); absent/`null` = no Reference
   * accordion (LTX, or a backend that predates the key). */
  reference?: ReferenceConstraint | null;
  /** §1-106: present only for an engine whose clips share PIXEL frames
   * instead of a blended seam (MiniMax H3). Absent = the Chained screen keeps
   * its own seam-blend controls (LTX, or a backend that predates the key).
   * `overlap_frames` (22) is Retake's glue at both ends;
   * `overlap_pixel_frames` and `source_video.context_frames` are the ranges of
   * the clip overlap and of the frames carried over from a source video — a
   * backend that omits them runs both at `overlap_frames`. §1-120:
   * `source_audio` (MiniMax H3 only) opens the per-clip A2V of the chain (the
   * long-audio card's "distribute" mode) with its Strength slider's range,
   * step and default. */
  chain?: {
    overlap_frames: number;
    overlap_pixel_frames?: SamplingParamConstraint;
    source_video?: { context_frames: SamplingParamConstraint };
    source_audio?: { strength: SamplingParamConstraint } | null;
    /** 台帳 §1-308 (MiniMax H3 only): the latent anchor's rules
     * ({@link LatentAnchorConstraint}). Its presence alone shows the Chained
     * screen's Latent anchor accordion; absent = no accordion and the key is
     * never sent (LTX, or a backend that predates it). */
    latent_anchor?: LatentAnchorConstraint | null;
  } | null;
  /** §1-123: present only for an engine whose Retake takes a middle-audio
   * Strength (MiniMax H3), with the slider's range, step and default. Its
   * presence switches the Retake screen into that engine's shape (Strength
   * slider instead of the audio radio, no Stage-2 window). Absent/`null` =
   * the LTX Retake (or a backend that predates the key). */
  retake?: { audio_strength: SamplingParamConstraint } | null;
  /** §1-125: present only for an engine whose Outpainting fixes the source's
   * tokens instead of the In-Outpainting IC-LoRA (MiniMax H3), with the
   * source-audio Strength slider and the mask-blur (stage 1) slider's range,
   * step and default. Its presence switches the Outpainting screen into that
   * engine's shape. Absent/`null` = the LTX Outpainting (or a backend that
   * predates the key). */
  outpaint?: {
    audio_strength: SamplingParamConstraint;
    blend_dilation_stage1: SamplingParamConstraint;
  } | null;
  /** §1-124: present only for an engine whose Inpainting fixes the source's
   * tokens outside the mask instead of the In-Outpainting IC-LoRA (MiniMax
   * H3), with the source-audio Strength slider and the feather (stage 1)
   * slider's range, step and default. Its presence switches the Inpainting
   * screen into that engine's shape. Absent/`null` = the LTX Inpainting (or a
   * backend that predates the key). */
  inpaint?: {
    audio_strength: SamplingParamConstraint;
    blend_dilation_stage1: SamplingParamConstraint;
  } | null;
  /** Ruling 107 (2026-11-23): the sampling values each pi-H3 choice runs with
   * (`{"4steps": {num_inference_steps: 4, shift_video: 12, shift_audio: 3},
   * "2steps": {…}, "v15_4steps": {…}, "v15_2steps": {…}}` — the two v1.5
   * entries since ruling 118, 4/12/3 and 2/12/3 like v1.0's). Present only for
   * an engine that runs pi-H3 (MiniMax H3);
   * absent/`null` = no pi-H3 (LTX, or a backend that predates the key). The
   * screens show these numbers on the locked sliders and hold none of their
   * own (`shell/generationConstraints.ts` flattens it). Every choice is
   * published whether or not its file is installed — that is `GET /status`'s
   * {@link StatusResponse.pi_h3}. */
  pi_h3?: Partial<
    Record<"4steps" | "2steps" | "v15_4steps" | "v15_2steps", PiH3SamplingConstraint>
  > | null;
}

/** One `BaseModelConstraints.pi_h3` entry: the three sampling values a pi-H3
 * choice fixes. */
export interface PiH3SamplingConstraint {
  num_inference_steps: number;
  shift_video: number;
  shift_audio: number;
}

/** `BaseModelConstraints.reference`: the flat seven limits (supervisor ruling
 * Q1). The WebUI reads them camelCased as `ReferenceRules`
 * (`modes/single/referenceRules.ts`). */
export interface ReferenceConstraint {
  max_images: number;
  max_videos: number;
  max_audios: number;
  max_total: number;
  video_total_sec: number;
  audio_total_sec: number;
  clip_min_sec: number;
}

/** `GET /models`'s response (Docs/API_REFERENCE.md §3.5,
 * `api/models_registry.py`'s `list_models`). Rescans the model directories on
 * every call, so a newly downloaded file appears without a server restart —
 * refetching this is the WebUI's only "detect new models" action.
 *
 * `categories` is UNCHANGED and always describes the ACTIVE base model,
 * exactly as it always described the only one; the base-model layer was added
 * beside it (§3-97 P3a), never on top of it. Both new fields are optional here
 * purely defensively — a backend older than the multi-engine groundwork omits
 * them, and every reader must fall back rather than assume presence. */
export interface ModelsResponse {
  categories: Record<ModelCategory, ModelCategoryBlock>;
  /** Id of the base model `categories` describes. */
  active_base_model?: string;
  base_models?: BaseModelBlock[];
}

/** Optional body for `POST /pipeline/load` (Docs/API_REFERENCE.md §3.3,
 * `api/pipeline.py` `LoadPipelineRequest`). Omitting `models` (or the
 * whole body) keeps the legacy behavior byte-identical — the current active
 * selection reloads. A partial block only swaps the categories it names;
 * `MODEL_DEFAULT_NAME` means "use the config default", never a
 * client-supplied path (`/`, `\`, `..` are rejected server-side). */
export interface PipelineLoadRequest {
  models?: Partial<Record<ModelCategory, string>>;
  /** Multi-engine (§3-97 P6): switch the pipeline to this BASE MODEL id. Omit
   * to stay on the current one. Valid on its own — `{"base_model": "LTX25"}`
   * with no `models` block is the "just switch base models" call the header
   * dropdown makes, and the server resolves every category from that base's
   * descriptor defaults / remembered selection. Unknown id → 404
   * `MODEL_NOT_FOUND`. */
  base_model?: string;
}

/** `POST /pipeline/load`'s response (Docs/API_REFERENCE.md §3.3,
 * `api/pipeline.py`). `models` (the resulting active selection per
 * category) is present only when the request carried a non-empty `models`
 * block — the legacy bodyless path's response omits it, matching the
 * byte-identical golden-snapshot guarantee. */
export interface PipelineLoadResponse {
  pipeline_loaded: boolean;
  pipeline_type: string | null;
  state: string;
  models?: Record<ModelCategory, string>;
  /** Multi-engine (§3-97 P6): the base model the pipeline ended up on.
   * Present on exactly the same condition as `models` — the legacy bodyless
   * path's response still carries neither, preserving its byte-identical
   * golden snapshot. */
  base_model?: string;
}

/** `POST /pipeline/unload`'s response (N4 "danger zone": explicit engine
 * teardown, freeing VRAM without loading a replacement). Minimal shape —
 * mirrors the subset of `PipelineLoadResponse` the WebUI actually reads. */
export interface PipelineUnloadResponse {
  pipeline_loaded: boolean;
  state: string;
}

/** `POST /utils/mp4-info`'s response (§3-164, 2026-09-24). `comment` is the
 * mp4's global `comment` tag verbatim — for a video this app generated, the
 * same JSON as its metadata.json — or `null` when the file has none. Errors
 * use the usual envelope: `MEDIA_NOT_FOUND` (404), `MEDIA_UNREADABLE` (422),
 * `LOCAL_ONLY` (403). */
export interface Mp4InfoResponse {
  comment: string | null;
}

/** `POST /utils/prompt-tokens`'s request (§1-111). `prompt` is the shared
 * prompt AFTER `<lora:>` stripping; each `clips` item is a clip's own prompt as
 * sent (the server composes shared + own). Unsent fields come back `null`. */
export interface PromptTokensRequest {
  prompt: string;
  negative_prompt?: string;
  clips?: string[];
}

/** `POST /utils/prompt-tokens`'s response: always HTTP 200. Every field is
 * `null` when counting is impossible (or the field was not sent). */
export interface PromptTokensResponse {
  prompt: number | null;
  negative_prompt: number | null;
  clips: number[] | null;
}

/** One row from `GET /loras` (Docs/API_REFERENCE.md §3.6,
 * `services/lora_registry.py`). Deliberately excludes any filesystem
 * path — `name` is the only identifier the WebUI ever sees or sends back.
 * `kind` drives the Library screen's Style/Control tab split: `"style"`
 * needs no reference video and can be applied via a prompt tag; `"control"`
 * requires one (`reference_video_id`) and isn't wireable until M6. */
export interface LoraEntry {
  name: string;
  kind: "style" | "control";
  has_thumbnail: boolean;
  exists: boolean;
  source: string;
  /** §1-15 (chain reference video): the control adapter's frame PREPROCESS
   * kind (`"depth"`/`"canny"`/`"pose"`/… — `config.ic_loras[name].preprocess`
   * on the server, exposed through `services/lora_registry.py`'s `to_dict()`).
   *
   * OPTIONAL on purpose: the field is being added to `GET /loras` in parallel
   * with this feature, and an older server simply omits it. Every consumer must
   * treat "absent" as "unknown" and stay silent rather than guess — the Chain
   * form's `depthChainUnsupported` gate (which pre-empts the server's 422 for
   * depth-preprocess adapters on a multi-clip chain) does not fire at all
   * without it. */
  preprocess?: string | null;
  /** §1-15 (clip-wise IC-LoRA reference): the adapter's `reference_downscale_factor`
   * off its safetensors header (`services/lora_registry.py`'s `to_dict()`) —
   * union-control adapters are `2`, deblur is `1`. `null`/absent when the
   * header carries no such key (style LoRAs; a control entry whose header is
   * missing/unreadable) or the value is unparsable. Feeds
   * `shell/tokenBudget.ts`'s `chainStage1Tokens`' `refScale` so the Chain
   * screen's stage-1 comfort-budget warning (F5) can size itself BEFORE a job
   * is ever submitted, rather than only after a 422/OOM.
   *
   * OPTIONAL for the same reason as {@link preprocess} (the server that ships
   * alongside this feature always includes it, but an older server, and every
   * pre-existing test fixture that builds a `LoraEntry` by hand, omits it) —
   * every consumer must treat "absent" the same as "unknown"/`null`. */
  reference_downscale_factor?: number | null;
  /** 台帳 §1-104: `false` when the server judged the file's format not
   * loadable by the active base model's engine (the Library shows a
   * 非対応 badge; on MiniMax H3 the LoRA can still be selected and run).
   * OPTIONAL — an older server omits it; absent reads as "supported". */
  supported?: boolean;
  /** 台帳 §1-104: the server's reason for `supported === false`, shown as
   * the badge's tooltip. `null`/absent otherwise. */
  unsupported_reason?: string | null;
}

export interface LorasListResponse {
  loras: LoraEntry[];
  /** 台帳 §1-104: the directory this list was scanned from, relative to the
   * install (e.g. `"models/MiniMaxH3/LoRA"`) — it follows the active base
   * model. OPTIONAL — an older server omits it. */
  lora_dir?: string;
}

/** `POST /loras/reload`'s response (Docs/API_REFERENCE.md §3.7) — an
 * explicit rescan of `config.model.lora_dir`, for the Library screen's
 * "Reload" button. */
export interface LorasReloadResponse {
  total: number;
  styles: number;
  controls: number;
}
