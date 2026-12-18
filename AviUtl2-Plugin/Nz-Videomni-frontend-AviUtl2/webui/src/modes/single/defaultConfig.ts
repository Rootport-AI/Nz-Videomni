import type { AppConfig } from "../../api/types";

/**
 * Built-in fallback used when `GET /config` cannot be reached at all (e.g.
 * the backend is offline). Values transcribed from
 * Docs/API_REFERENCE.md §3.2 (`config.yaml` defaults) so the form still
 * behaves sanely — the UI must show a warning whenever this is in use,
 * since it may drift from the real server's configuration over time.
 */
export const FALLBACK_APP_CONFIG: AppConfig = {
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
    seed: -1,
  },
  limits: {
    max_width: 4096,
    max_height: 4096,
    max_num_frames: 481,
    max_conditioning_images: 10,
    phase1_max_concurrent_jobs: 1,
    // 2026-08-31 再測定・判定規則v3・LTX 2.3 既定構成（正本は
    // `Nz-Videomni/config.yaml` の `limits.spill_free_frames`）。
    spill_free_frames: {
      "512x320": 481,
      "960x576": 481,
      "1280x768": 273,
      "1920x1088": 161,
      "2560x1472": 81,
    },
    v2v_context_frames_default: 73,
    v2v_context_frames_min: 25,
    v2v_context_frames_max: 145,
    retake_window_min_frames: 73,
    retake_window_max_frames: 169,
    // 素材（末尾）。8の倍数・[8,136]・既定72（24fpsで3秒）。冒頭の
    // `v2v_context_frames_*` が 8n+1 なのと非対称なのは因果VAEの末尾グリッドの
    // ため（`api/types.ts` の `EndSourceSpec` 参照）。
    end_context_frames_default: 72,
    end_context_frames_min: 8,
    end_context_frames_max: 136,
    chain_comfort_token_budget: 40000,
    single_comfort_token_budget: 44880,
    // 快適上限マーカーの配信テーブル。正本はバックエンドのマニフェスト
    // `scripts/manifests/*.json` の `comfort`（値の根拠は
    // `Docs/COMFORT_LIMIT_TABLE.md` 第1節。`comfort` の無い系統はプロファイルが
    // 無く、マーカーを出さない。`h3` は `rows` を持たず行数の線
    // `single_rows_budget`（同 §17・§18）だけを持ち、レガシー表へは落ちない
    // ＝どちらも `shell/comfortTable.ts` の `singleLegacySpillTable`）；ここはオフラインフォールバック用の
    // ミラーで、`bridge/mockBridge.ts` の `MOCK_CONFIG_BODY.limits.comfort_budgets`
    // と同内容でなければならない。どの行も `requires.weight_class` を持つ
    // （種別が分からないあいだはどの行にも一致しない）。
    //
    // ⚠ `ltx` の 4bit と Q6_K に既定構成の行が無いのは意図。LTX 2.3 の既定構成は
    // 快適境界がトークン数に対して単調でなく（境界がデコードのチャンク数増分
    // 7→8／4→5／2→3 と一致）、1本のトークン線で表せないので、そこは上の
    // `spill_free_frames` が正である。「既定行を足せば全構成で賢くなる」は誤り。
    // 8bit 行は全on＝既定構成と実測済みなので条件が種別だけ。
    //
    // BE↔FE の数値一致は**自動では突き合わされない** —— バックエンドの
    // `tests/test_comfort_budgets.py` と、フロントの
    // `shell/outpaintBudget.test.ts` などが持つ**別々のリテラル**が守っている。
    // 値を動かすときは両方を直すこと（片方だけ直しても両者とも緑のままになる）。
    //
    // `outpaint_budget`（§3-135, 2026-09-05）は画角拡張の快適予算で、`rows` の
    // 外にある固定線（加速構成に連動しない・裁定J1）。未較正の系統では省略＝
    // 線なし＝警告を出さない。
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
  upload: {
    max_image_size_mb: 20,
    allowed_image_extensions: [".png", ".jpg", ".jpeg", ".webp"],
    max_video_size_mb: 200,
    allowed_video_extensions: [".mp4", ".mov", ".webm", ".mkv"],
    max_audio_size_mb: 200,
    allowed_audio_extensions: [".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".mp4", ".mov", ".webm", ".mkv"],
  },
};

export const MIN_WIDTH = 256;
export const MIN_HEIGHT = 128;
export const MIN_NUM_FRAMES = 9;
