"""i18n label table. English is the default. Labels are plain text (Gradio
labels do not render HTML), so hints are folded into the label text rather
than written as markup.
"""

from __future__ import annotations

_DEFAULT_LANG = "en"

LABELS: dict[str, dict[str, str]] = {
    "en": {
        # --- top common bar ---
        "btn_refresh": "Refresh",
        # --- status line words ---
        "st_pipeline": "Pipeline",
        "st_loaded": "loaded",
        "st_not_loaded": "not loaded",
        "st_free": "free",
        "st_lowvram": "Low-VRAM",
        "st_on": "ON",
        "st_off": "OFF",
        "st_queue": "Queue",
        "st_running": "running",
        "st_waiting": "waiting",
        "st_done": "done",
        "status_error": "status error: {err}",
        # --- tabs ---
        "tab_gen": "Generate",
        "tab_concat": "Clip Chain",
        "tab_jobs": "Jobs",
        "tab_mp4info": "MP4 Info",
        "tab_settings": "Settings",
        # --- MP4 Info tab ---
        "mp4info_lbl_file": "mp4 file",
        "mp4info_lbl_text": "Metadata (Generation conditions)",
        "mp4info_not_found": "No generation conditions were found.",
        # --- Settings: Output ---
        "output_section_title": "Metadata output",
        "output_lbl_embed_mp4_metadata": ("Write generation conditions into the "
                                          "generated mp4 as metadata"),
        "output_info_embed_mp4_metadata": ("Writes the same content as metadata.json "
                                           "into output.mp4 / joined.mp4 (the comment "
                                           "tag). The prompt is included as-is. "
                                           "Re-encoding the file removes it. On by "
                                           "default."),
        # --- Settings: Dynamic Prompts (the operation panel's Toolbox >
        # Prompts wording, webui/src/i18n/strings.ts ``toolbox.prompts``).
        # ``dp_note`` is a Markdown block, not the checkbox's ``info``: ``info``
        # turns ``__name__`` bold even inside backticks. ---
        "dp_section_title": "Dynamic prompts",
        "dp_lbl_enabled": "Dynamic prompts",
        "dp_note": ("Syntax: `{a|b|c}` inline choice, `{2::red|0.5::blue}` weights, "
                    "`{2$$ and $$a|b|c}` multi-pick, `__name__` or `__folder/name__` "
                    "wildcards, `#` comments, `\\{ \\} \\| \\\\ \\# \\_` escapes. "
                    "Place .txt or .yaml files under the wildcards/ folder in the "
                    "backend repository root (subfolders supported; saved edits "
                    "apply immediately without reloading)."),
        "dp_lbl_link_seed": "Link to generation seed",
        "dp_info_link_seed": ("When on, the same generation seed reproduces the same prompt "
                              "expansion. When off, each run expands independently even with "
                              "a fixed seed."),
        "dp_lbl_write_template": "Also record the original prompt in metadata",
        "dp_info_write_template": ("Records the pre-expansion template alongside the expanded "
                                   "prompt in metadata.json and mp4 metadata."),
        # --- header ---
        "app_subtitle": "Verification UI — thin client over the frozen REST API (/api/v1/*).",
        # --- shared prompt / negative prompt (above the tabs) ---
        "lbl_prompt": "Prompt (single generation & clip-chain shared base)",
        "ph_prompt": "A bustling downtown at dusk; crowds weave through the alleys as neon signs flicker on — like a scene from a movie trailer",
        "lbl_negative": "Negative prompt",
        "info_negative": "Editable while non-CFG Negative is on.",
        # --- NAG (Normalized Attention Guidance) accordion ---
        "nag_accordion": "Negative Prompt",
        "nag_note": ("Two non-CFG negative-prompt methods (MiniMax H3 has VSF "
                     "only), both working even though the distilled model "
                     "runs at CFG=1. NAG (Normalized "
                     "Attention Guidance) computes attention (the cross-attention "
                     "mechanism) twice and blends the result, so its compute "
                     "cost is roughly double. VSF (Value Sign Flip) mixes the "
                     "negative signal into a single attention pass instead, so "
                     "it adds almost no extra cost."),
        "nag_enable": "non-CFG Negative",
        "nag_lbl_method": "Method",
        "nag_method_nag": "NAG",
        "nag_method_vsf": "VSF",
        "nag_lbl_scale": "NAG scale",
        "nag_lbl_tau": "NAG tau (norm clamp)",
        "nag_lbl_alpha": "NAG alpha (blend)",
        "nag_msg_negative_required": "Enter a negative prompt, or turn off non-CFG Negative.",
        # --- VSF (Value Sign Flip) — 2nd non-CFG negative method: positive and
        # negative contexts are concatenated into ONE attention pass, and the
        # negative side's V (value) is sign-flipped and scaled by vsf_scale.
        "vsf_lbl_scale": "VSF scale",
        "vsf_lbl_scale_info": ("VSF (Value Sign Flip) strength. Wan-measured value: "
                               "1.7. Even 0 does not disable VSF — use the Method "
                               "selector or the non-CFG Negative checkbox to turn "
                               "it off."),
        # --- Acceleration (Settings tab): per-job speed options.
        # NOTE: the VAE selector is unrelated to the server's ``vae_tiling``
        # (a VRAM-saving tile split).
        "accel_section_title": "Acceleration",
        "accel_note": ("Speed options applied per generation job. They take "
                       "effect immediately — no restart needed."),
        "accel_lbl_fused_dequant": "Fused GGUF Dequantization Kernel",
        "accel_info_fused_dequant": ("Merges GGUF dequantization into a single "
                                     "kernel to speed up generation. The output "
                                     "is exactly the same (bit-for-bit identical "
                                     "for the same seed) — only the speed "
                                     "changes. Falls back to the previous "
                                     "implementation on its own when it cannot "
                                     "run."),
        "accel_lbl_attention": "Attention",
        "accel_info_attention": ("With sage attention, fine details of the "
                                 "output change even with the same seed "
                                 "(the numeric precision differs). "
                                 "Speed is about 1.2-1.6x."),
        "accel_lbl_vae": "VAE",
        "accel_info_vae": ("PrunaVAED is a pruned decoder that speeds up video "
                           "reconstruction. Output quality may be slightly reduced."),
        "accel_lbl_prefetch": "Block-swap prefetch",
        "accel_info_prefetch": ("Hides the CPU<->GPU weight-transfer time behind the "
                                "computation (block swap only). The output is "
                                "bit-identical to having it off — only the speed "
                                "changes. Roughly 10-13% faster; no effect when block "
                                "swap is disabled."),
        "accel_lbl_keep_resident": "Keep the model skeleton resident (cross-job cache)",
        # 文面はオーナー指定。実測の短縮幅とビット一致の但し書きは読み手には
        # 雑音なので落とし、メモリ常駐量を推奨要件のすぐ横に置いた。WebUI 側の
        # `accelKeepResidentNote` と同内容に揃えてある。
        "accel_info_keep_resident": ("64GB or more of memory recommended (it uses about "
                                     "20GB of main memory while resident; about 8GB on "
                                     "LTX 2.5, where only the text encoder is kept). "
                                     "MiniMax H3 keeps its DiT and VAE. "
                                     "Keeps the "
                                     "model's CPU-side skeleton between jobs, greatly "
                                     "shortening the preprocessing of the second and "
                                     "later generations. The output does not change."),
        # 文面は WebUI 側の `accelKeepResidentEmbeddingsLabel` /
        # `accelKeepResidentEmbeddingsNote` と同内容に揃えてある（片方だけ
        # 直すと同じ機能の説明が二通りになる）。ラベルがエンジン名を名乗って
        # いるのは、この行が LTX 2.3 では丸ごと消えるため——見えている読み手は
        # 2.5 に居ると分かり、見つからない読み手はラベルだけで理由が分かる。
        "accel_lbl_keep_resident_embeddings": ("Keep embeddings processor resident "
                                               "(LTX 2.5)"),
        "accel_info_keep_resident_embeddings": ("For LTX 2.5 only. Keeps the part that "
                                                "arranges the prompt's reading between "
                                                "jobs, shortening the preprocessing of "
                                                "the second and later generations. It "
                                                "holds about 5GB of main memory, on top "
                                                "of the model skeleton above. The output "
                                                "does not change. Off by default."),
        # VRAM 16GB mode (MiniMax H3 only; the row is hidden on LTX, whose
        # unsupported_features name vram16_mode). Same text as the WebUI's
        # note for the same row.
        "accel_lbl_vram16": "VRAM 16GB mode (MiniMax H3)",
        "accel_info_vram16": ("For MiniMax H3 only. Splits the denoising computation "
                              "so it fits in 16GB of VRAM. Precision is not changed."),
        # Fast VAE (MiniMax H3 only): the Settings radio (pi-H3 and
        # Sol-H3-VAE), its pi-H3 warning (the owner's wording, verbatim) and
        # the Generate tab's lock caption.
        "accel_lbl_pi_h3": "Fast VAE",
        # The pi-H3 versions that are not installed are left out of the radio
        # (裁定 118 ⑦), hence the sentence after the two pi-H3 ones.
        "accel_info_pi_h3": ("pi-H3(v1) 4s / 2s: generates with the 4-step / 2-step pi-H3 v1.0. "
                             "pi-H3(v1.5) 4s / 2s: generates with the 4-step / 2-step pi-H3 v1.5. "
                             "Versions that are not installed are not listed. "
                             "Add them with install-MiniMaxH3-pi-H3.bat. "
                             "Sol: a lightweight decoder (Sol-H3-VAE) speeds up generation. "
                             "Output quality may be slightly reduced. "
                             "When Sol cannot be used (e.g. the video is too long), the standard VAE is used instead."),
        # The warning is the red bold <strong> (styles.py .pi-h3-warning);
        # the sentence after it is in the plain text.
        "accel_warn_pi_h3": ("<strong>pi-H3 is not recommended when using Turbo LoRA or Turbo models.</strong> "
                             "Generation is faster, but video quality is reduced."),
        "cap_pi_h3_lock": "Fixed because pi-H3 is enabled in Settings",
        # Spark-H3 (MiniMax H3 only; the toggle and its two sliders are hidden
        # on LTX, whose unsupported_features name spark_h3). The label is the
        # technical name. Gradio sliders cannot carry markers, so the
        # recommended range is written in the ratio slider's info line.
        "accel_lbl_spark_h3": "Spark-H3",
        "accel_info_spark_h3": ('Has no effect when the total steps are at or below '
                                '"Full-attention steps", or on short videos.'),
        "accel_lbl_spark_h3_ratio": "Full-attention ratio",
        "accel_info_spark_h3_ratio": "Recommended range: 10–20%.",
        "accel_lbl_spark_h3_full_steps": "Full-attention steps",
        "accel_info_spark_h3_full_steps": ("For \"Full-attention steps\", about 20% of the total "
                                           "steps is a good guide "
                                           "(1 for 4 denoising steps, 2 for 8, 4 for 20)."),
        # The three Settings rows that ride as request flags (MiniMax H3:
        # the first and the third are hidden on LTX). Same text as the
        # WebUI's accelKeepReferenceLatents* / accelKeepTextConditioning* /
        # accelTeCombinedRead* (its notes, joined into one info line).
        "accel_lbl_keep_reference_latents": "Keep reference latents resident (MiniMax H3)",
        "accel_info_keep_reference_latents": (
            "64GB or more of main memory recommended. Keeps the encoded reference "
            "pictures, videos and audio in main memory, so the next generation with "
            "the same references and the following clips of a Chained job skip their "
            "encoding. The output does not change."),
        "accel_lbl_keep_text_conditioning": "Text encoder conditioning cache",
        "accel_info_keep_text_conditioning": (
            "Caches the conditioning the text encoder outputs and reuses it to speed "
            "up generation. 64GB or more of memory recommended (because the cache is "
            "kept in main memory. LTX: about 13 MB per entry; MiniMax H3: under 1 MB "
            "per entry for a prompt alone, several hundred MB with many references; "
            "held per clip in Chained)"),
        "accel_lbl_te_combined_read": "Text encoder combined read",
        "accel_info_te_combined_read": (
            "For a Chained job, the text encoder processes all clips together in one "
            "pass. ※ In Single too, when there is a negative prompt, the text "
            "encoder's usual two passes are combined into one. ※ With a long "
            "reference video, generation may become slower. (On an RTX 4070 Ti "
            "SUPER: reference videos of 8 seconds or longer) ※ Experimental: "
            "verified only on an RTX 4070 Ti SUPER."),
        # Single-generate A2V's Strength slider (MiniMax H3: shown while the
        # loaded base model publishes constraints.source_audio). Same text as
        # the WebUI's single.sourceAudio.strengthLabel / strengthHint.
        "a2v_lbl_strength": "Strength",
        "a2v_info_strength": (
            "The default is 0.5. 1.0 fixes the audio exactly as-is. Lowering it "
            "reduces fidelity to the audio and lets the model interpret it. 0.0 is "
            "the same as not using the audio. Below 1.0, the output audio is also "
            "regenerated by the model."),
        # The Reference (Ref2VA) accordion (MiniMax H3: shown while the loaded
        # base model publishes constraints.reference). The heading, Enable and
        # the row titles are English in both languages, as on the WebUI.
        "ref_accordion": "Reference",
        "ref_enable": "Enable",
        "ref_lbl_pictures": "Pictures",
        "ref_lbl_videos": "Videos",
        "ref_lbl_audios": "Audios",
        "ref_msg_uploading": "Uploading reference {i}/{n}…",
        # The notices under the Generate button (the WebUI's
        # single.reference.notices; referenceNotices decides which show).
        "ref_notice_fl2va": ("An FL2VA model is loaded. The references will be ignored. "
                             "Load a Ref2VA model or a Hybrid model."),
        "ref_notice_ref2va": ("A Ref2VA model is loaded. When no references are used, an "
                              "FL2VA model or a Hybrid model is more accurate."),
        "ref_notice_none": "There are no reference files.",
        # The comfort guide under the Generate button on a sequence-rows family
        # (MiniMax H3). "Comfort-limit guide" is the WebUI's comfortSectionTitle;
        # the second sentence its single.comfortWarningOutOfMemory, shown once
        # Frames is past the guide.
        "h3_comfort_line": "Comfort-limit guide: {frames} frames",
        "h3_comfort_over": "Beyond this point generation is expected to fail (out of VRAM).",
        # The same line on LTX (a token-line family) uses h3_comfort_line;
        # once Frames is past the guide, this follows it.
        "ltx_comfort_over": "Beyond this point generation still works but becomes much slower.",
        # --- MiniMax H3's chain tab (gradio_ui/h3_chain_ui.py; shown while the
        # loaded base model publishes constraints.chain). The Latent anchor and
        # start-source wording is the WebUI's (chained.latentAnchor,
        # chained.sourceInput, chained.clipReferenceA2vWindow).
        "tab_h3_chain": "Clip Chain (MiniMax H3)",
        "h3c_rule_line": ("Width and height: multiples of {m}. Each clip: {rule} frames. "
                          "Clip 1: {first}–{max} (from {first_video} with a start source "
                          "video); later clips: {later}–{max}. "
                          "Overlaps the neighbouring clip by {overlap}. "
                          "A start source video is continued from its last {context}."),
        "h3c_frames_secs": "{frames} frames ({secs}s)",
        "h3c_lbl_overlap": "Clip overlap",
        "h3c_lbl_context": "Context frames (source tail to continue from)",
        "h3c_lbl_width": "Width",
        "h3c_lbl_height": "Height",
        "h3c_lbl_start_video": "Start source (continue this video, V2V)",
        "h3c_cap_start": ("Generates a video that continues from the attached one. To start "
                          "from an image instead, place it on Clip 1 under \"Keyframe images\" "
                          "below. With a start source video, the first clip cannot take images."),
        "h3c_lbl_long_audio": "Long audio (Audio to video, distributed to the clips)",
        "h3c_cap_audio": ("The long audio goes to every clip that has no audio of its own, "
                          "from that clip's start on the audio. A clip's own audio is used "
                          "from its beginning. Each clip's Strength sets its audio strength. "
                          "A clip that uses audio sends no references."),
        "h3c_anchor_accordion": "Latent anchor",
        "h3c_anchor_enable": "Use Latent anchor",
        "h3c_anchor_info_enable": ("As more clips are chained, the colour tone can grow "
                                   "stronger. This corrects it."),
        "h3c_anchor_note_pi_h3": "Not available while pi-H3 is on.",
        "h3c_anchor_note_single": "Not available with a single clip.",
        "h3c_anchor_lbl_strength": "Correction strength",
        "h3c_anchor_info_strength": ("How closely to bring the colour tone to clip 1's. Higher "
                                     "strength may blur fine detail."),
        "h3c_anchor_lbl_ramp": "Blend-in span (end frame)",
        "h3c_anchor_info_ramp": ("The span until the correction reaches full strength. Prevents "
                                 "sudden colour-tone changes at the clip seams and blends them "
                                 "in naturally. 0: the default for these clips."),
        "h3c_anchor_lbl_start": "Colour reference range start (frame)",
        "h3c_anchor_info_start": ("The part of clip 1 the colour correction uses as its "
                                  "reference. 0: frame 1."),
        "h3c_anchor_lbl_end": "Colour reference range end (frame)",
        "h3c_anchor_info_end": "0: clip 1's last frame.",
        "h3c_anchor_lbl_cap_contrast": "Correction limits: Intensity",
        "h3c_anchor_info_cap_contrast": ("Keeps the contrast and saturation correction from "
                                         "going too far."),
        "h3c_anchor_lbl_cap_color": "Correction limits: Tint",
        "h3c_anchor_info_cap_color": ("Keeps the brightness and hue correction from going "
                                      "too far."),
        "h3c_cap_tags": ("Each clip's references are tagged per kind, in the order of the "
                         "files: `<Picture 1>`, `<Video 1>`, `<Audio 1>`…"),
        "h3c_lbl_frames": "Frames (17n+5)",
        "h3c_lbl_clip_audio": "Audio to video (this clip's own audio)",
        "h3c_comfort_line": "Clip {n} — comfort-limit guide: {frames} frames",
        "h3c_comfort_over": "Past the guide: clip {clips}",
        # --- MiniMax H3's Edit tab (gradio_ui/h3_edit_ui.py; shown while the
        # loaded base model publishes constraints.retake / outpaint /
        # inpaint). The wording is the WebUI's Edit screens' (edit.retake,
        # edit.outpainting, edit.inpainting) where they say the same thing.
        "tab_h3_edit": "Edit (MiniMax H3)",
        "h3e_retake_accordion": "Retake",
        "h3e_outpaint_accordion": "Outpainting",
        "h3e_inpaint_accordion": "Inpainting",
        "h3e_lbl_retake_video": "Video to retake",
        "h3e_lbl_retake_start": "Start of the section to retake (seconds)",
        "h3e_lbl_retake_frames": "Frames of the section to retake (17n+5)",
        "h3e_lbl_outpaint_video": "Source video",
        "h3e_lbl_inpaint_video": "Video to repaint",
        "h3e_lbl_inpaint_mask": "Mask video (white: repaint, black: keep)",
        "h3e_lbl_inpaint_start": "Where to start in the video (seconds)",
        "h3e_lbl_source_width": "Source video width (px)",
        "h3e_lbl_source_height": "Source video height (px)",
        "h3e_h_pads": "How much to add",
        "h3e_lbl_pad_left": "Left",
        "h3e_lbl_pad_right": "Right",
        "h3e_lbl_pad_top": "Top",
        "h3e_lbl_pad_bottom": "Bottom",
        "h3e_lbl_blend": "Mask blur",
        "h3e_lbl_audio_strength": "Audio Strength",
        "h3e_info_audio_strength": "0 regenerates the sound. 1 keeps the original sound.",
        # The panel's sub-tab name (edit.subTabs.retake): the panel's button
        # names a timeline selection this form does not have.
        "h3e_btn_retake": "Retake",
        "h3e_btn_outpaint": "Generate",
        "h3e_btn_inpaint": "Inpaint",
        "h3e_msg_video_required": "Please select the source video.",
        "h3e_msg_mask_required": "Please select the mask video.",
        "h3e_msg_uploading_mask": "Sending the mask…",
        # --- LTX's Edit tab (gradio_ui/ltx_edit_ui.py; each of Retake /
        # Outpainting / Inpainting shown while the loaded base model does NOT
        # publish its constraints key). The words the two Edit tabs share are
        # the h3e_* ones above; these are LTX's own (the WebUI's edit.retake,
        # edit.inpainting).
        "tab_ltx_edit": "Edit (LTX)",
        "lte_lbl_fps": "Frame rate (fps)",
        "lte_lbl_retake_frames": "Frames of the section to retake (8n+1)",
        "lte_note_retake_size": ("Keep the source video's aspect ratio: the source is scaled to "
                                 "this size and cropped at the centre."),
        "lte_chk_regenerate_audio": "Redo the sound too",
        "lte_info_regenerate_audio": "Off: picture only (keep the original sound).",
        "lte_lbl_stage2_window": "Stage-2 (upscale pass) length",
        "lte_info_stage2_window": ("Sets the longest section that can be retaken "
                                   "(standard: 169 frames)."),
        "lte_note_outpaint_source": ("The source video is used from its first frame. This form "
                                     "cannot cut out a later part: to extend one, cut it out "
                                     "beforehand."),
        "lte_note_inpaint_mask": ("The mask video must have the source video's resolution and "
                                  "be drawn at the frame rate above, from the start of the "
                                  "section; its first Frames frames are used."),
        "lte_lbl_blend_stage1": "Blend margin around the mask: Stage-1",
        "lte_lbl_blend_stage2": "Blend margin around the mask: Stage-2",
        # Its Alpha Gen area (gradio_ui/ltx_alpha.py; closed where the loaded
        # base model names alpha_gen). The WebUI's words (edit.alphaGen,
        # jobs.alpha) where it has them.
        "lta_accordion": "Alpha Gen (matte)",
        "lta_note_summary": ("Makes a black-and-white matte video from a video. White = keep, "
                             "black = transparent. The matte keeps the source video's frame "
                             "rate (the fps above is not used)."),
        "lta_lbl_video": "Source video",
        "lta_info_frames": "Recommended: 121 frames or fewer",
        "lta_chk_light_mode": "Light mode (faster, but the edges are less accurate)",
        "lta_btn_generate": "Make matte",
        "lta_h_exit": "From the finished Alpha Gen job in \"Job ID\":",
        "lta_lbl_transparent": "Transparent threshold",
        "lta_info_transparent": "At or below this value is fully transparent",
        "lta_lbl_opaque": "Opaque threshold",
        "lta_info_opaque": "At or above this value is fully opaque",
        "lta_btn_rgba": "Make the transparent video (ProRes 4444)",
        "lta_lbl_color": "Color",
        "lta_btn_chroma": "Make a chroma-key video filled with the chosen color",
        "lta_btn_matte": "Get the matte (matte.mkv)",
        "lta_lbl_preview": "Preview",
        "lta_lbl_file": "File to save",
        "lta_msg_no_job": "\"Job ID\" is empty. Make a matte first.",
        "lta_msg_making": "Making…",
        "lta_msg_rgba_done": ("Made the transparent video (thresholds {transparent} / {opaque}). "
                              "The preview shows it over a checkerboard; the MOV is in "
                              "\"File to save\"."),
        "lta_msg_chroma_done": ("Made the video filled with {color} "
                                "(thresholds {transparent} / {opaque})."),
        "lta_msg_matte_done": "The matte (matte.mkv) is in \"File to save\".",
        "lta_msg_failed": "Failed: {err}",
        # Batch Chained (MiniMax H3), inside the H3 chain tab
        # (gradio_ui/h3_batch_chain_ui.py). The words are the operation
        # panel's (strings.ts batchV2vRefLong) where it has them.
        "h3b_accordion": "Batch Chained: MiniMax H3",
        "h3b_note_material": ("This batch uses only the settings of the Clip Chain (MiniMax H3) "
                              "form above. The material attached there (start source, keyframe "
                              "images, references, audio) is not used: each row takes its own "
                              "from the folders below."),
        "h3b_note_table": ("Reference folders: one folder per row. **Clip** counts the checked "
                           "clips from the top — not the number on the checkbox (with Clip 2 "
                           "unchecked, Clip 3 is clip 2 here). **Kind** is Picture, Video or "
                           "Audio; **No.** is the tag number (Picture 2 → `<Picture 2>`). Rows "
                           "with an empty **Folder** are not used."),
        "h3b_lbl_start_dir": "Start source folder",
        "h3b_lbl_out_dir": "Output folder",
        "h3b_info_out_dir": ("Blank: a \"{folder name}_out\" folder next to the base folder (the "
                             "folder with the most files)."),
        "h3b_chk_joined": "Joined",
        "h3b_chk_follow": "Use the same reference files for the following clips",
        "h3b_lbl_ref_table": "Reference folders",
        "h3b_btn_scan": "Scan folders",
        "h3b_btn_start": "Start batch",
        "h3b_msg_scanned": "Rows: {rows} · Chained clips: {clips}",
        "h3b_msg_out_dir": "Output folder: {path}",
        "h3b_msg_out_dir_auto": "Output folder — Auto: {path}",
        "h3b_msg_started": "Batch started: {n} rows queued.",
        "h3b_msg_no_rows": "There are no rows to run.",
        "h3b_field_label": "Clip {n} {tag}",
        "h3b_msg_empty_field": "{label}: no files of a supported format. This field is not used.",
        "h3b_msg_all_empty": "None of the folders has files of a supported format.",
        "h3b_msg_no_material": ("This row has no material (neither a start source nor any "
                                "reference is assigned)."),
        "h3b_msg_fl2va": ("Load a Ref2VA model or a Hybrid model. The FL2VA model loaded now "
                          "cannot use Reference."),
        "h3b_msg_audio": ("An audio file is attached to the Clip Chain (MiniMax H3) form. This "
                          "batch does not use it — remove it."),
        "h3b_msg_bad_table": ("The reference folder table has rows that cannot be read: {rows}. "
                              "Clip and No. are whole numbers from 1, Kind is Picture, Video or "
                              "Audio, and a (Clip, Kind, No.) can appear only once."),
        "h3b_msg_join_failed": "Join failed: {err}",
        "h3b_col_name": "File name",
        "h3b_col_source": "Start source",
        "h3b_col_refs": "References",
        "h3b_col_result": "Output / error",
        # Batch i2v, inside the Generate tab (gradio_ui/ltx_batch_i2v_ui.py).
        # The folder, output and table words are the Batch Chained ones above.
        "bi2v_accordion": "Batch i2v (one video per image)",
        "bi2v_note": ("One video per image: each image directly in the image folder, in "
                      "file-name order, is sent to POST /generate with the Generate tab's values "
                      "at the time \"Start batch\" is pressed, as the keyframe at frame 0. Its "
                      "strength is that of the keyframe image with the smallest frame position "
                      "(0.8 without one; not sent on MiniMax H3). The keyframe images themselves, "
                      "the Audio-to-Video audio and the Reference files are not sent."),
        "bi2v_lbl_img_dir": "Image folder",
        "bi2v_info_out_dir": ("Blank: an \"{image folder name}_i2v_out\" folder next to the image "
                              "folder."),
        "bi2v_btn_scan": "Scan folder",
        "bi2v_msg_scanned": "Images: {n}",
        "bi2v_msg_no_images": ("The image folder has no image of a supported format ({exts}) "
                               "directly in it."),
        # Batch i2v-long, inside the Clip Chain tab (the same file). The four
        # refusals are the operation panel's (strings.ts batchI2vLong.blockReasons)
        # in this tab's words.
        "bi2vl_accordion": "Batch i2v-long (one chain per image)",
        "bi2vl_note": ("One chain per image: each image directly in the image folder, in "
                       "file-name order, is sent to POST /generate/chain with this tab's values "
                       "at the time \"Start batch\" is pressed, placed at the start of the first "
                       "clip at strength 1.0. This tab's keyframe images are not used. Start is "
                       "refused while the generation mode is V2V or A2V, a control adapter is "
                       "chosen, or an end source is attached."),
        "bi2vl_info_out_dir": ("Blank: an \"{image folder name}_i2vlong_out\" folder next to the "
                               "image folder."),
        "bi2vl_msg_v2v": ("The generation mode is V2V. This batch starts every chain from its "
                          "image and does not send the source video — set the mode to None."),
        "bi2vl_msg_a2v": ("The generation mode is A2V. This batch generates from images only and "
                          "does not send the audio — set the mode to None."),
        "bi2vl_msg_reference": ("A control adapter (IC-LoRA) is chosen. This batch generates from "
                                "images only and does not send the reference video — set the "
                                "adapter to None."),
        "bi2vl_msg_end_source": ("An end source is attached. This batch generates from images "
                                 "only and does not send the end material — remove it."),
        "lbl_qmode": "Quality mode",
        "qmode_fast": "Fast (distilled) — 8 steps / CFG 1.0",
        "qmode_hq": "High quality (two_stage_hq) — backend support pending",
        "warn_hq_unsupported": "High-quality mode is not available on this backend.",
        "lbl_preset": "Preset",
        "hint_preset": "Fetched automatically from the server /config",
        "lbl_width": "Width (multiple of 64)",
        "lbl_height": "Height (multiple of 64)",
        "chk_crop": "Crop output",
        "lbl_crop_w": "Crop width (min 32)",
        "lbl_crop_h": "Crop height (min 32)",
        "lbl_frames": "Frames (8n+1)",
        "lbl_fps": "Frame rate",
        "lbl_steps": "Steps",
        "lbl_cfg": "CFG scale",
        "cap_lock": "Fixed at 8 / 1.0 (distilled)",
        # Single tab, built from the loaded base model's GET /models
        # ``constraints`` (gradio_ui/constraints.py). For LTX they read exactly
        # like lbl_width / lbl_height / lbl_frames above.
        "lbl_width_rule": "Width (multiple of {m})",
        "lbl_height_rule": "Height (multiple of {m})",
        "lbl_frames_rule": "Frames ({rule})",
        "lbl_shift_video": "Shift (video)",
        "lbl_shift_audio": "Shift (audio)",
        "msg_bad_dimension_rule": "Width and height must be multiples of {m}.",
        "msg_bad_frames_rule": "Frames must be {rule} and between {min} and {max}.",
        "lbl_seed": "Seed (-1 = random)",
        # --- generate: keyframe accordion ---
        "lbl_kf_accordion": "Keyframe images (I2V conditioning, up to 10)",
        "lbl_kf_use": "Use",
        "lbl_kf_image": "Keyframe image",
        "lbl_kf_frame_pos0": "Frame position (0 = start frame)",
        "lbl_kf_frame_pos": "Frame position",
        "lbl_kf_strength": "Strength",
        "cap_kf_grid": "Frame positions are snapped server-side by the base model's rule "
                       "(LTX: 0 and 8n+1; MiniMax H3: any frame from 0 to the last).",
        "msg_kf_missing_image": "Slot {n}: enabled but no image selected.",
        "msg_kf_negative_frame": "Slot {n}: frame position must be 0 or greater.",
        "msg_uploading_keyframe": "Uploading keyframe {i}/{n}…",
        # --- generate: reference-video control (IC-LoRA) accordion ---
        "lbl_iclora_accordion": "Reference-video control (IC-LoRA)",
        "lbl_adapter": "Control adapter",
        "adapter_none": "None",
        "lbl_adapter_strength": "Adapter strength",
        "lbl_control_adherence": "Control adherence",
        "info_control_adherence": ("1.0 = follow the control signal (edges/skeleton) strictly; "
                                   "lower = interpret it more freely (recommended 0.5-0.7)."),
        "lbl_reference_strength": "Reference strength",
        "info_reference_strength": ("Usually keep at 1.0. Below 1.0 the reference video may pop "
                                    "or bleed through into the output (official warning)."),
        "lbl_ref_video": "Reference video (mp4/mov/webm/mkv, max 200 MB)",
        "note_ref128": ("When using a reference video, the output width and height must be "
                        "multiples of 128 (e.g. 1280×768); generation will not start otherwise."),
        "note_iclora_aspect": ("The reference video is simply resized to the output resolution, "
                               "so a mismatched aspect ratio will distort it (most noticeable "
                               "with Depth control)."),
        "note_iclora_depth": ("Depth control: the official recommendation is Control adherence "
                              "= 0.6. Keep Adapter strength at 1.0 — lowering it can make "
                              "the reference bleed through (these are two different sliders)."),
        "note_iclora_deblur": ("Deblur: write the prompt in two parts, e.g. \"Reference shows "
                               "<scene>, heavily out of focus with soft defocused blur and no "
                               "fine detail. Edited shows the same scene in sharp focus with "
                               "crisp detail and clean edges. DEBLUR <scene>. Subject identity, "
                               "framing, and background geometry are identical to the reference; "
                               "only focus and sharpness differ between reference and edited.\" "
                               "It removes defocus blur (out-of-focus shots), not motion blur. "
                               "The reference video is used for conditioning without "
                               "downscaling."),
        # --- generate: right column ---
        "btn_generate": "Generate",
        # Shown on generate_btn / chain_generate_btn while a
        # generation is in flight (button disabled for the duration).
        "btn_generating": "Generating...",
        "lbl_progress": "Progress",
        "lbl_jobid": "Job ID",
        "lbl_result": "Result",
        # --- generate: flow messages ---
        "msg_prompt_required": "Please enter a prompt.",
        "msg_upload_failed": "Upload failed: {err}",
        "msg_job_busy": "Another job is already running (409).",
        "msg_generate_failed": "generate failed: {err}",
        "msg_job_started": "Job started ({mode}): {job_id}",
        "msg_generating": "Generating… {pct:.0%} (step {step}/{total})",
        # Step-less variant (never print "step None/None") + phase labels
        # appended when the backend reports one.
        "msg_generating_pct": "Generating… {pct:.0%}",
        "stage_encoding": "Encoding",
        "stage_denoise_s1": "Denoising (stage 1)",
        "stage_denoise_s2": "Denoising (stage 2)",
        "stage_denoise": "Denoising",
        "stage_upsample": "Upsampling",
        "stage_decode": "Decoding",
        # Chain clip progress: appended while a chain job reports which clip
        # (stage-1 segment) it is working on, and to the completion line.
        "msg_clip_progress": "clip {clip}/{total}",
        "msg_all_clips_done": "all {n} clips processed",
        "msg_poll_failed": "polling failed: {err}",
        "msg_completing": "Completed. Fetching video…",
        "msg_completed": "Completed: {job_id}",
        "msg_failed": "{status}: {error}",
        "msg_timeout": "Timed out.",
        "msg_queued": "Queued — waiting for the worker… ({secs}s)",
        "msg_queued_stuck": ("Still queued after {secs}s. If it stays stuck, cancel it "
                             "from the Jobs tab and try again."),
        # --- generate: reference-video flow messages ---
        "msg_ref_video_required": "Please select a reference video for the control adapter.",
        "msg_ref_bad_extension": "Reference video type not allowed. Allowed: {exts}",
        "msg_ref_too_large": "Reference video exceeds the {limit} MB limit.",
        "msg_ref_resolution": ("Reference-video jobs require width and height divisible by 128 "
                               "(e.g. 1280×768). Adjust the size and retry."),
        "msg_uploading_ref": "Uploading reference video…",
        # --- shared API error-envelope hints, one line each, actionable ---
        "apierr_JOB_BUSY": "Another job is already running. Wait for it to finish, then retry.",
        # MP4 Info tab (POST /utils/mp4-info)
        "apierr_MEDIA_NOT_FOUND": "The file was not found on the server.",
        "apierr_MEDIA_UNREADABLE": "This video file could not be read.",
        "apierr_LOCAL_ONLY": "This operation is available only from the same PC as the server.",
        "apierr_UPLOAD_INVALID_TYPE": "Unsupported file type. Use an allowed image/video/audio format.",
        "apierr_UPLOAD_TOO_LARGE": "The file is too large. Reduce the file size and retry.",
        "apierr_IMAGE_NOT_FOUND": "The uploaded image was not found. Re-upload the keyframe image.",
        "apierr_REFERENCE_VIDEO_NOT_FOUND": ("The reference video was not found. Re-upload the "
                                             "reference video."),
        "apierr_LORA_NOT_FOUND": ("The LoRA was not found (it is not registered, or its "
                                  "file is missing)."),
        "apierr_LORA_PREPROCESS_CONFLICT": ("The selected adapters need conflicting preprocessing. "
                                            "Use one control adapter at a time."),
        "apierr_REFERENCE_RESOLUTION_INVALID": ("Reference-video jobs require width and height "
                                                "divisible by 128 (e.g. 1280×768)."),
        "apierr_JOB_NOT_FOUND": "Job not found. It may have already been deleted.",
        "apierr_VIDEO_NOT_READY": "The video is not ready yet. Wait until the job completes.",
        "apierr_PIPELINE_LOAD_FAILED": ("Failed to load the model pipeline. Check server VRAM / "
                                        "logs and retry."),
        "apierr_GPU_OOM": "Out of GPU memory. Reduce the resolution or frame count and retry.",
        "apierr_GENERATION_FAILED": "Generation failed on the server. Check the server logs.",
        "apierr_UNAUTHORIZED": "Authentication failed. Check the API key.",
        "apierr_VALIDATION_ERROR": "The request was rejected by validation. See the details below.",
        # --- clip chain tab ---
        "lbl_chain_preset": "Preset",
        "info_chain_preset": ("Automatically fills in the resolution and the "
                              "recommended (comfortable-limit) frame count for each clip."),
        # Stage-2 window dropdown. The option template's numbers are
        # computed by gradio_ui/comfort.py (same wording as the WebUI's
        # stage2Window.optionTemplate); {engine} is /models display_name.
        "lbl_stage2_window": "Stage-2 (upscale pass) clip length",
        "info_stage2_window": ("A longer clip length means fewer seams, but each segment is "
                               "heavier to process. Going above the resolution shown in the "
                               "option's label may slow generation down because of VRAM overflow."),
        "stage2_window_option": "{frames}f ({engine} {width}×{height})",
        "lbl_overlap": "Transition frames (overlap between clips, 1-8)",
        "lbl_overlap_strength": "Transition strength",
        "cap_crossfade": "Clips are joined with a cross-fade-like blend using these settings.",
        "chk_chunked_upsample": "Chunked upsample mode (for VRAM 16GB)",
        "h_clips": "Clip list",
        "lbl_clip_prompt": "Clip prompt",
        "ph_clip_prompt": "Appended to the shared prompt (blank = shared prompt only)",
        # The clips' keyframe images, on both chain tabs
        # (gradio_ui/chain_keyframes.py); the rows' other words are lbl_kf_*.
        "ckf_accordion": "Keyframe images (the start image goes here too)",
        "ckf_lbl_clip": "Clip",
        "ckf_note": ("One image per row. \"Clip\" is the number in the list below; \"Frame "
                     "position\" counts from 0 at the start of that clip. Later clips begin with "
                     "frames carried over from the previous clip, so 0 places the image right "
                     "after them."),
        "ckf_msg_clip_unused": "Keyframe image row {row}: Clip {clip} is not in use.",
        "cap_clip_count": "Enable 2 to 24 clips (1 to 24 with V2V, A2V or an end source).",
        "clip1": "Clip 1", "clip2": "Clip 2", "clip3": "Clip 3", "clip4": "Clip 4",
        "clip5": "Clip 5", "clip6": "Clip 6", "clip7": "Clip 7", "clip8": "Clip 8",
        "clip9": "Clip 9", "clip10": "Clip 10", "clip11": "Clip 11", "clip12": "Clip 12",
        "clip13": "Clip 13", "clip14": "Clip 14", "clip15": "Clip 15", "clip16": "Clip 16",
        "clip17": "Clip 17", "clip18": "Clip 18", "clip19": "Clip 19", "clip20": "Clip 20",
        "clip21": "Clip 21", "clip22": "Clip 22", "clip23": "Clip 23", "clip24": "Clip 24",
        # Live chain-duration readout under the "Clip list" heading. Not
        # label-registered (dynamic Markdown, like batch_maxdur_md);
        # re-formatted on its own lang_state.change listener.
        "chain_est": "**Estimated total:** ≈ {sec}s ({frames}f)",
        "chain_est_over": "**Estimated total:** ≈ {sec}s ({frames}f) — exceeds max {maxf}f",
        "chain_est_none": "—",
        "btn_concat": "Generate chain",
        # --- clip chain: flow / precheck messages ---
        "msg_bad_dimension": "Width and height must be multiples of 64.",
        "msg_size_limit": "Width/height exceed the server limit ({maxw}×{maxh}).",
        "msg_crop_range": "Crop size must be at least 32 and not exceed the generation size.",
        "msg_fps_range": "Frame rate must be between 1 and 60.",
        "msg_chain_clip_count": "Enable between 2 and 24 clips.",
        "msg_chain_bad_frames": "Clip {n}: frames must be 8n+1 and between 9 and 481.",
        "msg_chain_overlap_too_large": ("Transition frames ({kv}) must be smaller than the shortest "
                                        "enabled clip allows (max {maxkv})."),
        "msg_chain_total_frames": ("The chain timeline ({total} frames) exceeds the {cap}-frame cap. "
                                   "Reduce clip count or clip lengths."),
        "warn_chain_preset_total": ("The clip total ({total} frames) exceeds the chain's maximum "
                                    "length ({max} frames)."),
        "msg_chain_geometry": "The chain geometry is invalid: {err}",
        "msg_chain_started": "Chain job started ({n} clips): {job_id}",
        # --- clip chain: generation mode (the radio offers none / V2V / A2V) ---
        "v2v_mode_label": "Generation mode",
        "v2v_mode_none": "None (normal clip chain)",
        "v2v_mode_v2v": "V2V continuation — generate a continuation of an uploaded video",
        "v2v_mode_a2v": "A2V — generate the chain from an uploaded audio file",
        "v2v_cap_mode": ("\"None\" is the ordinary clip chain. V2V continues an uploaded video; "
                         "A2V generates the whole chain from one audio file."),
        # --- clip chain: A2V panel (long A2V: one audio under the whole chain) ---
        "chain_a2v_note": ("Each clip is assigned its own stretch of the audio automatically. "
                           "Set the clip lengths yourself: audio shorter than the chain is "
                           "refused by the server, and audio past the chain's end is not used."),
        # --- clip chain: end source accordion (GenerateChainRequest.end_source) ---
        "chain_end_accordion": "End source",
        "chain_end_lbl_file": "End source (video or image)",
        "chain_end_lbl_strength": "Material hold strength",
        "chain_end_info_strength": ("At 1.00 the video ends exactly on the material. Lower values "
                                    "loosen how it blends into the material (the last frame stays "
                                    "the material's, and so does the audio, at any strength)."),
        "chain_end_note": ("Generates a video that ends with the attached material (video or "
                           "image). The last 8 frames of the generated video are frozen onto the "
                           "start of the material (the video does not get longer)."),
        "chain_end_note_overlap": ("With 2 or more clips and no V2V source video, the AviUtl2 "
                                   "plug-in window sets the transition frames to 1 (2 when the "
                                   "audio overlap falls short at 1). Here the slider stays as "
                                   "you set it."),
        # --- clip chain: reference video (IC-LoRA) accordion; the controls
        # reuse the Generate tab's labels ---
        "chain_ref_note": ("The reference video runs under the whole chain. Use the same frame "
                           "rate for the reference and the generated video: the reference is "
                           "read frame by frame, not by seconds. Where the reference is shorter "
                           "than the chain, the rest is generated without it."),
        # --- clip chain: V2V panel ---
        "v2v_lbl_video": "Source video (mp4/mov/webm/mkv, max 200 MB)",
        "v2v_lbl_context": "Context frames (source tail to continue from, 8n+1)",
        # Usage guide shown in the V2V panel.
        "v2v_guide": ("**Getting good results with V2V**\n\n"
                      "This feature reads the tail end of the video you upload — the stretch set "
                      "by the context frame count — and generates what comes next, both picture "
                      "and sound. Write your prompt as a continuation of the *same* scene that "
                      "the original video is already showing. If you describe a different scene "
                      "instead, the content will lurch abruptly the moment the reference stretch "
                      "ends. Don't re-instruct any dialogue that has already been spoken in the "
                      "original video, or the character will say it a second time. If you want "
                      "the music to keep going, say so explicitly in the prompt — state that the "
                      "music continues. Finally, a larger context frame count makes the "
                      "generation more stable, so raise it as far as the length of your original "
                      "video allows."),
        "v2v_cap_panel": ("With V2V a single clip is enough (the frozen source tail acts as the "
                          "previous segment). The source video must have at least this many frames, "
                          "and clip 1 must be longer than the context so a new part remains. "
                          "The first clip cannot take keyframe images (the source occupies its "
                          "head). "
                          "The delivered video is the NEW part only, so its length is roughly "
                          "(total frames - context frames) / frame rate, in seconds."),
        "v2v_chk_join": "Also create a version joined to the source video (crossfade the audio seam)",
        # Crossfade length selector for the joined version.
        "v2v_lbl_crossfade": "Audio crossfade length at the join (ms)",
        "v2v_cap_join": ("In addition to the video of the newly generated portion alone, this also "
                         "exports a combined version joined to your original clip, with the audio "
                         "seam smoothed by a crossfade. Turn it off and the audio may sound like it "
                         "cuts out at the join."),
        "v2v_btn_join": "Create joined version",
        "v2v_lbl_joined": "Joined result (source + continuation)",
        # --- clip chain: V2V flow messages ---
        "v2v_msg_video_required": "Please select a source video for V2V continuation.",
        "v2v_msg_bad_extension": "Source video type not allowed. Allowed: {exts}",
        "v2v_msg_too_large": "Source video exceeds the {limit} MB limit.",
        "v2v_msg_bad_context": "Context frames must be 8n+1 between {mincf} and {maxcf}.",
        "v2v_msg_context_ge_clip": ("Context frames ({cf}) must be smaller than clip 1's frames "
                                    "({clip}) so a new part remains to generate."),
        "v2v_msg_image_conflict": ("V2V cannot take keyframe images on the first clip (the "
                                   "source tail occupies its head). Remove them and retry."),
        "v2v_msg_clip_count": "With V2V enable 1 to 24 clips.",
        "v2v_msg_uploading": "Uploading source video…",
        # --- clip chain: end source flow messages ---
        "chain_end_msg_clip_count": "With an end source enable 1 to 24 clips.",
        "chain_end_msg_bad_extension": "End source type not allowed. Allowed: {exts}",
        "chain_end_msg_uploading": "Uploading end source…",
        "v2v_msg_join_disabled": ("Joined-version creation is turned off. Enable the checkbox "
                                  "to create one."),
        "v2v_msg_no_job": "No completed chain job yet. Generate a V2V chain first.",
        "v2v_msg_joining": "Creating the joined version (server-side)…",
        "v2v_msg_join_done": "Joined version created ({mode}): {job_id}",
        "v2v_msg_join_failed": "Failed to create the joined version: {err}",
        # --- A2V audio: a2v_lbl_audio labels the audio field of the Generate
        # tab's Audio-to-Video accordion and of the Clip Chain tab's A2V panel ---
        "a2v_lbl_audio": "Source audio (wav/mp3/m4a/aac/flac/ogg, max 200 MB)",
        # --- A2V flow messages (the Generate-tab A2V flow and the chain
        # handler's A2V branch) ---
        "a2v_msg_audio_required": "Please select a source audio file for A2V.",
        "a2v_msg_bad_extension": "Audio type not allowed. Allowed: {exts}",
        "a2v_msg_too_large": "Audio exceeds the {limit} MB limit.",
        "a2v_msg_clip_count": "With A2V enable 1 to 24 clips.",
        "a2v_msg_uploading": "Uploading audio…",
        # Client-side length precheck (wav only): the attached audio is shorter
        # than the video timeline this Frames/Frame-rate setting produces, so the
        # server would reject it (422 SOURCE_AUDIO_TOO_SHORT). Caught before any
        # upload with the exact seconds needed vs. attached.
        "a2v_msg_too_short": ("The audio is too short. This setting ({frames} frames @ {fps} fps "
                              "= {video:.2f}s) needs at least {need:.2f}s of audio, but the "
                              "attached file is {have:.2f}s. Use longer audio or reduce the frames."),
        # Fired when attaching a .wav to the Generate-tab A2V audio
        # field auto-adjusts Frames to fit its measured duration.
        "a2v_msg_frames_adjusted": "Frames adjusted to {frames} to fit the {dur:.2f}s audio.",
        # --- generate: audio-to-video accordion (single generation) ---
        "gen_a2v_accordion": "Audio-to-Video (e.g. lip-sync)",
        "gen_a2v_note": ("When audio is attached, style LoRAs (<lora:...> tags) and keyframe images "
                         "can still be combined with it. On LTX 2.3 / LTX 2.5, the reference-video "
                         "control adapter (IC-LoRA, the dropdown above) can be combined as well."),
        # --- V2V/A2V + join API error-envelope hints ---
        "apierr_SOURCE_VIDEO_NOT_FOUND": ("The source video was not found on the server. "
                                          "Re-upload the source video."),
        "apierr_SOURCE_VIDEO_TOO_SHORT": ("The source video has fewer frames than the requested "
                                          "context. Reduce the context frames or use a longer video."),
        "apierr_SOURCE_AUDIO_NOT_FOUND": ("The source audio was not found on the server. "
                                          "Re-upload the audio file."),
        "apierr_SOURCE_AUDIO_TOO_SHORT": ("The audio is shorter than the video timeline. Use longer "
                                          "audio or fewer frames."),
        "apierr_LORA_DEPTH_CHAIN_UNSUPPORTED": ("A depth-type control adapter cannot be used on a chain "
                                                "of 2 or more clips (the depth preprocessor can't "
                                                "process a chain-length reference). Use pose/canny/"
                                                "deblur instead, or reduce the chain to a single clip."),
        "apierr_JOB_NOT_JOINABLE": ("This job is not a V2V continuation, so there is nothing to "
                                    "join it to."),
        "apierr_JOIN_FAILED": "Joining failed on the server. Check the server logs.",
        "apierr_JOINED_NOT_READY": "The joined version has not been created yet. Create it first.",
        # --- settings: interface section ---
        "h_ui": "Interface",
        "lbl_lang": "Language",
        "lbl_theme": "Theme",
        "opt_dark": "Dark",
        "opt_light": "Light",
        # --- jobs tab ---
        "btn_jobs_refresh": "Refresh list",
        "col_job_id": "Job ID",
        "col_status": "Status",
        "col_progress": "Progress",
        "col_created": "Created",
        "col_completed": "Completed",
        "col_error": "Error",
        "lbl_job_detail": "Selected job details",
        "lbl_done_video": "Completed video",
        "lbl_job_error": "Error",
        "btn_job_action": "Cancel / Delete",
        "msg_jobs_refresh_failed": "Failed to fetch the job list: {err}",
        "msg_job_select_failed": "Failed to load job details: {err}",
        "msg_no_job_selected": "Select a job in the list first.",
        "msg_job_cancel_requested": "Cancel requested: {job_id}",
        "msg_job_deleted": "Deleted: {job_id}",
        "msg_job_action_failed": "Operation failed: {err}",
        # --- settings tab ---
        "h_conn": "Connection",
        "lbl_base_url": "base_url",
        "badge_set": "Configured",
        "badge_unset": "Not set",
        "h_behavior": "Behavior",
        "lbl_poll": "Polling interval (s)",
        "lbl_timeout": "Timeout (min)",
        "h_server": "Server config (read-only)",
        "sum_config": "Raw /config JSON",
        "warn_config_load_failed": "Failed to load server settings: {err}. Retrying automatically…",
        "warn_config_retry_exhausted": ("Still unable to load server settings after {n} attempts: "
                                        "{err}. Use Refresh to try again."),
        "lbl_maxframes": "Comfortable frame-count limits by resolution (for VRAM 16GB, RAM 62GB)",
        "col_res": "Resolution",
        # The comfort table's columns (comfort.COMFORT_TABLE_COLUMNS), the
        # WebUI's settings.comfortColumn* headers.
        "comfort_col_ltx_default": "2.3 4-bit default",
        "comfort_col_ltx_4bit": "2.3 4-bit all on",
        "comfort_col_ltx_8bit": "2.3 8-bit",
        "comfort_col_ltx_q6k": "2.3 Q6_K all on",
        "comfort_col_ltx25_4bit": "2.5 4-bit",
        "comfort_col_ltx25_8bit": "2.5 8-bit",
        "comfort_col_ltx25_q6k": "2.5 Q6_K",
        "cap_over": "Exceeding these still works, but generation becomes much slower.",
        "h_danger": "Danger zone",
        "chk_danger": "Allow these operations",
        "btn_unload_confirm": "Unload model (with confirmation)",
        "btn_purge": "Delete all finished jobs",
        "msg_purge_done": "Deleted {n} finished job(s).",
        "msg_purge_failed": "Failed to delete jobs: {err}",
        # --- settings tab: model management (model_ prefix) ---
        "model_section_title": "Models",
        # The base-model (engine family) selector that sits above the four
        # category dropdowns — LTX 2.3 / LTX 2.5 etc.
        "model_base_label": "Base model",
        # "checkpoint", not the internal component name, and no engine name on
        # the text encoder (owner ruling — same wording as the AviUtl2 WebUI's
        # `webui/src/i18n/strings.ts`).
        "model_cat_transformer": "Video model (checkpoint)",
        "model_cat_text_encoder": "Text encoder",
        "model_cat_video_vae": "Video VAE",
        "model_cat_audio": "Audio model (audio VAE + vocoder)",
        "model_btn_refresh": "Refresh model list",
        "model_btn_load": "Load selected models",
        "model_missing": "file missing",
        "model_loading": ("Loading models… switching rebuilds the engine and can take "
                          "several minutes."),
        "model_load_ok": "Models loaded: {models}",
        "model_load_failed": "Model load failed:\n{err}",
        "model_fetch_failed": "Failed to fetch the model list: {err}",
        "model_hint": ("Selections apply when you press Load. 'default' is the stock "
                       "combination. Switching restarts the engine worker (a few "
                       "minutes). If a load fails, select 'default' everywhere and "
                       "Load again."),
        "apierr_MODEL_NOT_FOUND": ("Unknown model name. Refresh the model list and pick "
                                   "again."),
        "apierr_MODEL_FILE_MISSING": ("The model file is missing on disk. Re-download it "
                                      "or pick another model."),
        "apierr_MODEL_INCOMPATIBLE": ("The selected file is not a valid model for that "
                                      "slot. Pick another model."),
        # --- style / character LoRA tab ---
        "tab_style_lora": "Style LoRA",
        "style_gallery_label": "Style / character LoRAs",
        "style_reload_btn": "Reload LoRA list",
        "style_note": ("Click a LoRA below to append a <lora:name:1.0> token to the prompt "
                       "box above the tabs. Adjust the weight by editing the number in the "
                       "prompt "
                       "(0–2.0; 1.0 = the strength the LoRA was trained for). To change only the "
                       "audio, add one more number after it (e.g. <lora:name:1.0:0.5>). "
                       "The list follows the loaded base model; "
                       "a LoRA marked (unsupported) has an unsupported format and may "
                       "have no effect. Control LoRAs "
                       "(canny / pose / upscaler) are not shown here — use them from "
                       "\"Control adapter\" on the Generate tab."),
        "style_unsupported": "(unsupported)",
        "style_added": "Added to the prompt: {name}",
        "style_reload_done": ("LoRAs reloaded: {total} total ({styles} style, "
                              "{controls} control)."),
        "style_reload_failed": "Failed to reload LoRAs: {err}",
        "style_list_failed": "Failed to load the LoRA list: {err}",
        # --- prompt-embedded <lora:...> messages ---
        "lora_msg_unknown": ("Unknown LoRA name(s) in the prompt: {names}. Remove or fix the "
                             "<lora:...> token(s) and retry."),
        "lora_warn_weight_clamp": ("LoRA <{name}> weight {given} is out of range (0–2.0); "
                                   "clamped to {clamped}."),
        "lora_warn_audio_weight_clamp": ("LoRA <{name}> audio-side weight {given} is out of range "
                                         "(0–2.0); clamped to {clamped}."),
        "lora_msg_list_failed": ("Failed to look up the LoRA list for the <lora:...> tokens: "
                                 "{err}"),
        # --- Batch A2V ---
        "batch_accordion": "Batch A2V",
        "batch_enable": "Enable batch A2V",
        "batch_start": "Start a2v batch",
        # Shown on the Generate button while a batch run is in flight (both
        # languages use the same wording, per owner request).
        "batch_running": "Batching a2v...",
        "batch_add_replace": "Prompt mode",
        "batch_mode_add": "Add (append to common prompt)",
        "batch_mode_replace": "Replace (row replaces common)",
        "batch_wav_dir": "Audio folder path",
        "batch_img_dir": "Image folder path (optional)",
        "batch_out_mode": "Output location",
        "batch_out_auto": "Auto (beside audio folder)",
        "batch_out_custom": "Custom folder",
        "batch_out_dir": "Output folder path",
        "batch_set_audios": "Set audios",
        "batch_stop": "Stop batch",
        "batch_maxdur": "max duration: {frames}f ({secs:.1f}s)",
        "batch_frames_auto": ("Auto-computed per wav (batch enabled). This value is "
                              "also the batch's skip limit: a wav needing more "
                              "frames than this is skipped."),
        "batch_row_image": "Image for this row",
        "batch_copy_common": "Copy common prompt to this row",
        "batch_regen_row": "Regenerate this row",
        "batch_col_queue": "#",
        "batch_col_wav": "Audio",
        "batch_col_dur": "dur.",
        "batch_col_image": "Image",
        "batch_col_prompt": "Prompt",
        "batch_col_stat": "Status",
        "batch_col_output": "Output",
        "batch_stat_waiting": "Waiting",
        "batch_stat_generating": "Generating",
        "batch_stat_done": "Done",
        "batch_stat_failed": "Failed",
        "batch_stat_skip": "Skip",
        "batch_msg_no_common_image": ("The first keyframe image (slot 1, frame 0) is not set "
                                      "while some rows use \"Shared\". Set it in the Keyframe "
                                      "images section, or assign per-row images."),
        "batch_msg_already_running": "A batch is already running.",
        "batch_msg_started": "Batch started: {n} clips queued.",
        "batch_msg_stopped": "Batch stop requested. The current job may still finish.",
        "batch_msg_summary": "Done {done} / Failed {failed} / Skip {skip} / Waiting {waiting}",
        "batch_msg_csv_locked": ("Manifest CSV is locked (is it open in Excel?). Saved to "
                                 "autosave copy instead."),
        "batch_msg_no_wav": "No audio files found in the folder.",
        "batch_msg_wav_dir_invalid": "Audio folder path is invalid.",
        "batch_skip_overcap": "Over the frame limit",
        "batch_skip_wavonly": "Alpha supports .wav only",
        "batch_warn_spill": ("{n} row(s) exceed the comfortable limit for {res} ({frames}f); "
                             "generation may be slow."),
        "batch_warn_done_skip": ("{wav}: the rescan marked this row as Skip "
                                 "(reason={reason}), but it is already Done, so it "
                                 "stays in the list."),
        "batch_warn_done_missing": ("{wav}: the audio file was not found, but the row is "
                                    "Done, so it stays in the list."),
        "batch_msg_running_locked": "Table editing is locked while the batch is running.",
        "batch_msg_no_rows": "No rows to process (all done or skipped).",
        "batch_msg_wav_dir_missing": "Audio folder not found.",
        "batch_msg_regen_skip": ("This row is skipped ({reason}), so it cannot be "
                                 "regenerated from here. Raise Frames (or replace "
                                 "the file) and press \"Set audios\" again to bring "
                                 "it back."),
        "batch_msg_prompt_empty_add": ("Common prompt is empty. Enter it, or switch "
                                       "Prompt mode to Replace."),
        "batch_msg_prompt_rows_empty": ("Common prompt is empty and {n} row(s) have "
                                        "no prompt (Replace mode)."),
    },
    "ja": {
        # --- top common bar ---
        "btn_refresh": "状態更新",
        # --- status line words ---
        "st_pipeline": "パイプライン",
        "st_loaded": "読込済",
        "st_not_loaded": "未読込",
        "st_free": "空き",
        "st_lowvram": "省VRAM",
        "st_on": "ON",
        "st_off": "OFF",
        "st_queue": "キュー",
        "st_running": "実行中",
        "st_waiting": "待機",
        "st_done": "完了",
        "status_error": "状態取得エラー: {err}",
        # --- tabs ---
        "tab_gen": "生成",
        "tab_concat": "クリップ連結",
        "tab_jobs": "ジョブ",
        "tab_mp4info": "mp4 情報",
        "tab_settings": "設定",
        # --- mp4 情報タブ ---
        "mp4info_lbl_file": "mp4 ファイル",
        "mp4info_lbl_text": "メタデータ（生成条件）",
        "mp4info_not_found": "生成条件のメタデータが見つかりませんでした",
        # --- 設定: 出力 ---
        "output_section_title": "メタデータ出力",
        "output_lbl_embed_mp4_metadata": "生成したmp4に生成条件をメタデータとして書き込む",
        "output_info_embed_mp4_metadata": ("metadata.json と同じ内容を output.mp4／"
                                           "joined.mp4 のコメント欄（comment タグ）に"
                                           "書き込みます。プロンプトもそのまま入ります。"
                                           "再エンコードすると消えます。既定はオンです。"),
        # --- 設定: Dynamic Prompts（操作パネルの Toolbox > Prompts の文） ---
        "dp_section_title": "Dynamic prompts",
        "dp_lbl_enabled": "Dynamic prompts",
        "dp_note": ("基本記法: `{a|b|c}` 選択、`{2::red|0.5::blue}` 重み、"
                    "`{2$$ and $$a|b|c}` 複数選択、`__name__` / `__folder/name__` "
                    "ワイルドカード、`#` コメント、`\\{ \\} \\| \\\\ \\# \\_` エスケープ。"
                    "バックエンド直下の wildcards/ フォルダに .txt / .yaml ファイルを"
                    "配置します（サブフォルダ対応・保存するだけでリロード不要で即反映"
                    "されます）。"),
        "dp_lbl_link_seed": "シード連動",
        "dp_info_link_seed": ("オンにすると同じシードで同じ展開結果を再現します。オフのときは"
                              "シード固定でも生成ごとに別の展開になります。"),
        "dp_lbl_write_template": "メタデータに元のプロンプトも記録",
        "dp_info_write_template": ("展開後のプロンプトとあわせて、展開前のテンプレートも "
                                   "metadata.json と mp4 メタデータに記録します。"),
        # --- header ---
        "app_subtitle": "検証用UI — 凍結REST API (/api/v1/*) の薄いクライアント。",
        # --- shared prompt / negative prompt (above the tabs) ---
        "lbl_prompt": "プロンプト(単発生成・クリップ連結の共通ベース)",
        "ph_prompt": "夕暮れの賑やかな下町、行き交う人々、ネオンが灯りはじめる路地。映画のワンシーンのように——",
        "lbl_negative": "ネガティブプロンプト",
        "info_negative": "non-CFG Negative がオンのあいだ編集できます。",
        # --- NAG (Normalized Attention Guidance) アコーディオン ---
        "nag_accordion": "ネガティブプロンプト",
        "nag_note": ("非CFGのネガティブプロンプト方式が2つあります"
                     "（MiniMax H3 は VSF だけです）。蒸留モデルは "
                     "CFG=1 動作ですが、どちらも作用します。NAG（Normalized "
                     "Attention Guidance）はattention（注意機構）を2回計算して"
                     "ブレンドする方式で、計算コストが約2倍になります。VSF"
                     "（Value Sign Flip）は1回の計算に負の指示を混ぜ込む方式で、"
                     "追加コストはほとんどありません。"),
        "nag_enable": "non-CFG Negative",
        "nag_lbl_method": "方式",
        "nag_method_nag": "NAG",
        "nag_method_vsf": "VSF",
        "nag_lbl_scale": "NAG スケール",
        "nag_lbl_tau": "NAG tau（ノルム上限）",
        "nag_lbl_alpha": "NAG alpha（ブレンド）",
        "nag_msg_negative_required": "ネガティブプロンプトを入力するか、non-CFG Negative をオフにしてください。",
        # --- VSF（Value Sign Flip）— 非CFGネガティブの第2方式。正負のコンテキ
        # ストを連結して1回のattentionで処理し、負側のV（value）だけを符号反転
        # してvsf_scale倍する方式です。
        "vsf_lbl_scale": "VSFスケール",
        "vsf_lbl_scale_info": ("VSF（Value Sign Flip）の強さです。Wanでの実測値は"
                               "1.7。0にしても無効化にはなりません——無効化は「方式」"
                               "の切り替えか non-CFG Negative のチェックOFFで行って"
                               "ください。"),
        # --- Acceleration（設定タブ）: ジョブ単位の高速化設定。
        # 注意: ここのVAE選択は、サーバ側の vae_tiling（VRAM節約のためのタイル
        # 分割）とは無関係です。
        "accel_section_title": "生成の高速化",
        "accel_note": ("生成ジョブごとに適用される高速化の設定です。再起動は"
                       "不要で、次の生成からすぐに反映されます。"),
        "accel_lbl_fused_dequant": "GGUF逆量子化の1カーネル化",
        "accel_info_fused_dequant": ("逆量子化を1つのカーネルにまとめて生成を"
                                     "高速化します。出力は完全に一致します"
                                     "（同じシードならビット単位で同一）。速度"
                                     "だけが変わります。実行できない環境では"
                                     "自動的に従来の実装へ戻ります。"),
        "accel_lbl_attention": "Attention（注意機構）の実装",
        "accel_info_attention": ("sage attentionでは、同じシードでも生成結果の細部が変わります"
                                 "（数値精度が異なるため）。速度は約1.2〜1.6倍"),
        "accel_lbl_vae": "VAE（潜在表現と映像を相互変換する部品）",
        "accel_info_vae": ("枝刈り版（PrunaVAED）を選ぶと映像の復元が速くなります。"
                           "出力品質がわずかに低下する可能性があります。"),
        "accel_lbl_prefetch": "先読みblock swap",
        "accel_info_prefetch": ("重みをCPUとGPUのあいだで運ぶ時間を、計算の裏に隠します"
                                "（ブロック入れ替えを使っているときだけ効きます）。"
                                "生成結果はオフのときと完全に同一で、速度だけが変わります。"
                                "約10〜13%短縮。ブロック入れ替えが無効な設定では何も起きません。"),
        "accel_lbl_keep_resident": "モデル骨格の常駐（ジョブ間キャッシュ）",
        "accel_info_keep_resident": ("メモリ64GB以上を推奨（メインメモリを約20GB常駐で"
                                     "使用します。LTX 2.5では常駐するのが文章を読み取る"
                                     "部分だけなので約8GBです）。"
                                     "MiniMax H3ではDiTとVAEを保持します。"
                                     "モデルのCPU側骨格をジョブ間で保持し、"
                                     "2回目以降の生成の前処理を大幅に短縮します。"
                                     "生成結果は変わりません。"),
        "accel_lbl_keep_resident_embeddings": "Embeddings processorの常駐（LTX 2.5）",
        "accel_info_keep_resident_embeddings": ("LTX 2.5専用の項目です。"
                                                "文章の読み取り結果を整える部品を"
                                                "ジョブ間で保持し、2回目以降の生成の"
                                                "前処理を短縮します。"
                                                "メインメモリを約5GB常駐で使用します"
                                                "（上のモデル骨格の常駐とは別枠で、"
                                                "両方onにすると合算されます）。"
                                                "生成結果は変わりません。既定はoffです。"),
        "accel_lbl_vram16": "VRAM 16GB mode（MiniMax H3）",
        "accel_info_vram16": ("MiniMax H3 専用。ノイズ除去の計算を分割して "
                              "VRAM 16GB に収めます。精度は変えません。"),
        "accel_lbl_pi_h3": "Fast VAE",
        "accel_info_pi_h3": ("pi-H3(v1) 4s／2s: pi-H3 v1.0 の 4／2 ステップ版で生成します。"
                             "pi-H3(v1.5) 4s／2s: pi-H3 v1.5 の 4／2 ステップ版で生成します。"
                             "未導入の版は表示されません。install-MiniMaxH3-pi-H3.bat で追加できます。"
                             "Sol: 軽量化した復元処理（Sol-H3-VAE）で生成を高速化します。"
                             "出力品質がわずかに低下する可能性があります。"
                             "Solを使えない場合（動画が長すぎる等）には、代わりに通常のVAEが使われます。"),
        "accel_warn_pi_h3": ("<strong>pi-H3はTurbo LoRAやTurboモデルとの併用は非推奨です。</strong>"
                             "生成が高速になる代わりに、動画の品質は劣化します。"),
        "cap_pi_h3_lock": "Settings の pi-H3 が有効のため固定",
        "accel_lbl_spark_h3": "Spark-H3",
        "accel_info_spark_h3": ("総ステップ数が「フル演算するステップ数」以下のときと、"
                                "短い動画では効きません。"),
        "accel_lbl_spark_h3_ratio": "フルで演算する割合",
        "accel_info_spark_h3_ratio": "推奨の範囲は10〜20%です。",
        "accel_lbl_spark_h3_full_steps": "フル演算するステップ数",
        "accel_info_spark_h3_full_steps": ("フル演算するステップ数は、総ステップ数の 2 割が目安です"
                                           "（デノイズ4 stepsなら 1、8 stepsなら 2、"
                                           "20 stepsなら 4）"),
        "accel_lbl_keep_reference_latents": "参照素材の潜在の常駐（MiniMax H3）",
        "accel_info_keep_reference_latents": (
            "メインメモリ64GB以上を推奨。参照画像・参照動画・参照音声を符号化した結果を"
            "メインメモリに保持し、同じ参照素材を使う次の生成と、Chainedの後続クリップで"
            "符号化を省きます。生成結果は変わりません。"),
        "accel_lbl_keep_text_conditioning": "テキストエンコーダーの条件付けのキャッシュ",
        "accel_info_keep_text_conditioning": (
            "テキストエンコーダーの出力する条件付けをキャッシュして使い回すことで、"
            "生成を高速化します。メモリ64GB以上推奨（※キャッシュをメインメモリに置くため。"
            "LTX は 1 件 約 13MB。MiniMax H3 はプロンプトだけなら 1 件 1MB 未満、"
            "参照素材が多いと 1 件で数百 MB。Chained ではクリップごとに持ちます）"),
        "accel_lbl_te_combined_read": "テキストエンコーダーのまとめ読み",
        "accel_info_te_combined_read": (
            "Chainedのテキストエンコーダーの処理を、全クリップまとめて1回で処理します。"
            "※Singleでもネガティブプロンプトがある場合、通常は2回あるテキストエンコーダーの"
            "処理を1回にまとめます。"
            "※長い参照動画がある場合、生成が遅くなる可能性があります。"
            "（RTX 4070 ti SUPERの場合、8秒以上の参照動画）"
            "※実験的機能：RTX 4070 ti SUPERでのみ実機検証しています。"),
        "a2v_lbl_strength": "強さ",
        "a2v_info_strength": (
            "既定は 0.5 です。1.0 で音声をそのまま正確に固定します。下げると音声への忠実性が"
            "下がり、モデルの解釈が入ります。0.0 は音声を使わないのと同じです。1.0 未満では"
            "出力の音声もモデルが作り直したものになります。"),
        "ref_accordion": "Reference",
        "ref_enable": "Enable",
        "ref_lbl_pictures": "Pictures",
        "ref_lbl_videos": "Videos",
        "ref_lbl_audios": "Audios",
        "ref_msg_uploading": "参照素材をアップロード中… {i}/{n}",
        "ref_notice_fl2va": ("FL2VA モデルがロードされています。参照資料は無視されます。"
                             "Ref2VA モデルまたは Hybrid モデルをロードしてください。"),
        "ref_notice_ref2va": ("Ref2VA モデルがロードされています。参照資料を使わない場合、"
                              "FL2VA モデルまたは Hybrid モデルのほうが高精度です。"),
        "ref_notice_none": "参照ファイルがありません。",
        "h3_comfort_line": "快適上限の目安: {frames}フレーム",
        "h3_comfort_over": "VRAM不足で生成に失敗する可能性があります。",
        "ltx_comfort_over": "これを超えても生成は可能ですが、大幅に低速化します。",
        "tab_h3_chain": "クリップ連結（MiniMax H3）",
        "h3c_rule_line": ("幅と高さは {m} の倍数。各クリップは {rule} フレーム。"
                          "1 本目は {first}〜{max}（冒頭動画があるなら {first_video}〜）、"
                          "2 本目以降は {later}〜{max}。"
                          "隣のクリップと {overlap}重なります。"
                          "冒頭動画があるときは、その末尾の {context}を引き継ぎます。"),
        "h3c_frames_secs": "{frames}フレーム（{secs}秒）",
        "h3c_lbl_overlap": "クリップ間の重なり",
        "h3c_lbl_context": "引き継ぎフレーム数",
        "h3c_lbl_width": "幅",
        "h3c_lbl_height": "高さ",
        "h3c_lbl_start_video": "冒頭動画（続きを生成する・V2V）",
        "h3c_cap_start": ("入力した動画の続きを生成します。画像から始めるときは、下の「キーフレーム画像」で"
                          "クリップ1に画像を置いてください。冒頭動画があるときは、最初のクリップには"
                          "画像を置けません。"),
        "h3c_lbl_long_audio": "長い音声（音声から生成・各クリップに割り当て）",
        "h3c_cap_audio": ("長い音声は、自分の音声を持たないクリップへ、そのクリップの開始位置から"
                          "割り当てます。クリップ自身の音声は先頭から使います。音声の強さは各クリップの"
                          "「強さ」で指定します。音声を使うクリップでは参照素材は送られません。"),
        "h3c_anchor_accordion": "Latent anchor",
        "h3c_anchor_enable": "Latent anchor を使う",
        "h3c_anchor_info_enable": "連結クリップ数が増えると、色調が濃くなる場合があります。それを補正します。",
        "h3c_anchor_note_pi_h3": "pi-H3 がオンのときは使えません。",
        "h3c_anchor_note_single": "クリップが 1 つのときは使えません。",
        "h3c_anchor_lbl_strength": "補正の強さ",
        "h3c_anchor_info_strength": ("クリップ1の色調にどれだけ近づけるかを指定します。"
                                     "強度が上がると細部がボヤける場合があります。"),
        "h3c_anchor_lbl_ramp": "なじませ区間（終わりのフレーム）",
        "h3c_anchor_info_ramp": ("補正の強さが最大になるまでの区間を指定します。クリップの繋ぎ目での"
                                 "色調の急変を防ぎ、自然になじませます。0 ならクリップの長さに"
                                 "合わせた既定値です。"),
        "h3c_anchor_lbl_start": "色調の基準区間の開始（フレーム）",
        "h3c_anchor_info_start": ("クリップ1のうち、色調補正の基準にする区間を指定します。"
                                  "0 なら 1 フレーム目です。"),
        "h3c_anchor_lbl_end": "色調の基準区間の終点（フレーム）",
        "h3c_anchor_info_end": "0 ならクリップ1の最後のフレームです。",
        "h3c_anchor_lbl_cap_contrast": "補正の上限: 濃さ",
        "h3c_anchor_info_cap_contrast": "コントラスト・彩度の補正の効きすぎを防ぎます。",
        "h3c_anchor_lbl_cap_color": "補正の上限: 色味",
        "h3c_anchor_info_cap_color": "明るさ・色合いの補正の効きすぎを防ぎます。",
        "h3c_cap_tags": ("各クリップの参照素材の札は、種類ごとにファイルの並び順で付きます"
                         "（`<Picture 1>`・`<Video 1>`・`<Audio 1>`…）。"),
        "h3c_lbl_frames": "フレーム数 (17n+5)",
        "h3c_lbl_clip_audio": "音声から生成（このクリップ自身の音声）",
        "h3c_comfort_line": "クリップ{n} — 快適上限の目安: {frames}フレーム",
        "h3c_comfort_over": "目安を超えたクリップ: {clips}",
        "tab_h3_edit": "Edit（MiniMax H3）",
        "h3e_retake_accordion": "Retake（リテイク：撮り直し）",
        "h3e_outpaint_accordion": "Outpainting",
        "h3e_inpaint_accordion": "Inpainting（マスクによる部分再生成）",
        "h3e_lbl_retake_video": "撮り直す動画",
        "h3e_lbl_retake_start": "撮り直す区間の開始（秒）",
        "h3e_lbl_retake_frames": "撮り直す区間のフレーム数 (17n+5)",
        "h3e_lbl_outpaint_video": "元になる動画",
        "h3e_lbl_inpaint_video": "描き替える動画",
        "h3e_lbl_inpaint_mask": "マスク動画（白＝描き替える・黒＝そのまま）",
        "h3e_lbl_inpaint_start": "元動画の開始位置（秒）",
        "h3e_lbl_source_width": "元動画の幅（px）",
        "h3e_lbl_source_height": "元動画の高さ（px）",
        "h3e_h_pads": "描き足す量",
        "h3e_lbl_pad_left": "左",
        "h3e_lbl_pad_right": "右",
        "h3e_lbl_pad_top": "上",
        "h3e_lbl_pad_bottom": "下",
        "h3e_lbl_blend": "マスクブラー",
        "h3e_lbl_audio_strength": "音声の Strength",
        "h3e_info_audio_strength": "0 で音声を作り直し、1 で元の音声のままにします。",
        "h3e_btn_retake": "Retake",
        "h3e_btn_outpaint": "生成",
        "h3e_btn_inpaint": "Inpaintingを実行",
        "h3e_msg_video_required": "元動画を選択してください。",
        "h3e_msg_mask_required": "マスク動画を選択してください。",
        "h3e_msg_uploading_mask": "マスクを送信しています…",
        "tab_ltx_edit": "Edit（LTX）",
        "lte_lbl_fps": "フレームレート（fps）",
        "lte_lbl_retake_frames": "撮り直す区間のフレーム数 (8n+1)",
        "lte_note_retake_size": ("幅と高さは元動画と同じ縦横比にしてください。元動画はこの大きさに"
                                 "拡大縮小し、中央で切り抜きます。"),
        "lte_chk_regenerate_audio": "音声も撮り直す",
        "lte_info_regenerate_audio": "オフ: 映像のみ（音声は元のまま）。",
        "lte_lbl_stage2_window": "Stage-2（アップスケール工程）の長さ",
        "lte_info_stage2_window": "撮り直せる区間の長さの上限がこれで決まります（standard: 169フレーム）。",
        "lte_note_outpaint_source": ("元動画は先頭のフレームから使います。この画面では途中の区間を"
                                     "切り出せないので、途中の区間を広げたいときは、先に切り出した"
                                     "動画を使ってください。"),
        "lte_note_inpaint_mask": ("マスク動画は元動画と同じ解像度で、上のフレームレートで区間の先頭から"
                                  "描いてください。先頭からフレーム数の分だけを使います。"),
        "lte_lbl_blend_stage1": "マスク周囲の「のりしろ」: Stage-1",
        "lte_lbl_blend_stage2": "マスク周囲の「のりしろ」: Stage-2",
        "lta_accordion": "Alpha Gen（透過用マットの作成）",
        "lta_note_summary": ("動画から、背景を抜くための白黒のマット動画を作ります。白＝残す・黒＝透明。"
                             "マットのフレームレートは元動画のままです（上の fps は使いません）。"),
        "lta_lbl_video": "入力動画",
        "lta_info_frames": "推奨：121フレーム以下",
        "lta_chk_light_mode": "軽量モード（速いが、輪郭の精度は落ちる）",
        "lta_btn_generate": "マットを作成",
        "lta_h_exit": "「ジョブID」の欄の、完了した Alpha Gen のジョブから作ります:",
        "lta_lbl_transparent": "透過の閾値",
        "lta_info_transparent": "この値以下は完全に透明",
        "lta_lbl_opaque": "不透過の閾値",
        "lta_info_opaque": "この値以上は完全に不透明",
        "lta_btn_rgba": "背景透過動画（ProRes 4444）を作る",
        "lta_lbl_color": "色",
        "lta_btn_chroma": "選んだ色で背景を塗りつぶした動画を作る（クロマキー用）",
        "lta_btn_matte": "マット（matte.mkv）を取り出す",
        "lta_lbl_preview": "確認用の動画",
        "lta_lbl_file": "保存するファイル",
        "lta_msg_no_job": "「ジョブID」の欄が空です。先にマットを作成してください。",
        "lta_msg_making": "作成中…",
        "lta_msg_rgba_done": ("背景透過動画を作りました（閾値 {transparent} / {opaque}）。確認用の動画は"
                              "市松模様の上に重ねたもので、MOV は「保存するファイル」の欄にあります。"),
        "lta_msg_chroma_done": "{color} で背景を塗りつぶした動画を作りました（閾値 {transparent} / {opaque}）。",
        "lta_msg_matte_done": "マット（matte.mkv）は「保存するファイル」の欄にあります。",
        "lta_msg_failed": "失敗しました: {err}",
        "h3b_accordion": "バッチChained: MiniMax H3",
        "h3b_note_material": ("このバッチは、上のクリップ連結（MiniMax H3）の設定だけを使います。"
                              "そこに付けた素材（冒頭動画・キーフレーム画像・参照・音声）は使わず、"
                              "各行は下のフォルダの素材を使います。"),
        "h3b_note_table": ("参照素材フォルダ：1 行に 1 フォルダ。**Clip** は、チェックの入ったクリップを"
                           "上から数えた順番です（チェックの横の「クリップ N」の N とは限りません。"
                           "例: クリップ2 のチェックを外すと、クリップ3 がここでの 2 になります）。"
                           "**Kind** は Picture・Video・Audio のどれか、**No.** は札の"
                           "番号（Picture 2 → `<Picture 2>`）。**Folder** が空欄の行は使われません。"),
        "h3b_lbl_start_dir": "冒頭素材フォルダ",
        "h3b_lbl_out_dir": "出力フォルダ",
        "h3b_info_out_dir": "空欄なら、基準のフォルダ（ファイルが最も多いフォルダ）の隣の「フォルダ名_out」。",
        "h3b_chk_joined": "Joined",
        "h3b_chk_follow": "後続クリップにも同じ参照ファイルを入力",
        "h3b_lbl_ref_table": "参照素材フォルダ",
        "h3b_btn_scan": "フォルダをスキャン",
        "h3b_btn_start": "バッチを開始",
        "h3b_msg_scanned": "行数：{rows}・連結クリップ数：{clips}",
        "h3b_msg_out_dir": "出力フォルダ：{path}",
        "h3b_msg_out_dir_auto": "出力フォルダ — 自動: {path}",
        "h3b_msg_started": "バッチを開始しました: {n}行を投入します。",
        "h3b_msg_no_rows": "実行できる行がありません。",
        "h3b_field_label": "クリップ {n} {tag}",
        "h3b_msg_empty_field": "{label}：対応する形式のファイルがありません。この欄は使われません。",
        "h3b_msg_all_empty": "どのフォルダにも対応する形式のファイルがありません。",
        "h3b_msg_no_material": "この行には素材がありません（冒頭素材も参照も割り振られていません）。",
        "h3b_msg_fl2va": ("Ref2VA モデルまたは Hybrid モデルをロードしてください。現在ロードされている"
                          "FL2VA モデルでは、Referenceは使えません。"),
        "h3b_msg_audio": ("クリップ連結（MiniMax H3）に音声が設定されています。このバッチでは使わないので"
                          "外してください。"),
        "h3b_msg_bad_table": ("参照素材フォルダの表に読めない行があります: {rows}。Clip と No. は 1 以上の"
                              "整数、Kind は Picture・Video・Audio のどれかで、同じ（Clip, Kind, No.）は"
                              " 1 行だけにしてください。"),
        "h3b_msg_join_failed": "Join に失敗しました: {err}",
        "h3b_col_name": "ファイル名",
        "h3b_col_source": "冒頭素材",
        "h3b_col_refs": "参照素材",
        "h3b_col_result": "出力／エラー",
        "bi2v_accordion": "バッチi2v（画像1枚につき1本）",
        "bi2v_note": ("画像1枚につき1本：画像フォルダの直下の画像を、ファイル名の順に、「バッチを開始」を"
                      "押した時点の生成タブの値で POST /generate に送ります。画像はフレーム 0 の"
                      "キーフレームになります。強さは、フレーム位置がいちばん小さいキーフレーム画像の"
                      "強さです（無ければ 0.8。MiniMax H3 では送りません）。キーフレーム画像そのもの・"
                      "音声から動画生成の音声・Reference のファイルは送りません。"),
        "bi2v_lbl_img_dir": "画像フォルダ",
        "bi2v_info_out_dir": "空欄なら、画像フォルダの隣の「フォルダ名_i2v_out」。",
        "bi2v_btn_scan": "フォルダをスキャン",
        "bi2v_msg_scanned": "画像：{n}枚",
        "bi2v_msg_no_images": "画像フォルダの直下に、対応する形式（{exts}）の画像がありません。",
        "bi2vl_accordion": "バッチi2v-long（画像1枚につき連結1本）",
        "bi2vl_note": ("画像1枚につき連結1本：画像フォルダの直下の画像を、ファイル名の順に、「バッチを開始」を"
                       "押した時点のこのタブの値で POST /generate/chain に送ります。画像は最初のクリップの"
                       "先頭（強さ 1.0）に置かれ、このタブのキーフレーム画像は使いません。生成モードが"
                       " V2V か A2V のとき・制御アダプタを選んでいるとき・素材（末尾）が付いているときは"
                       "開始しません。"),
        "bi2vl_info_out_dir": "空欄なら、画像フォルダの隣の「フォルダ名_i2vlong_out」。",
        "bi2vl_msg_v2v": ("生成モードが V2V になっています。このバッチは各連結を画像から始め、元動画は"
                          "送りません。生成モードを「なし」にしてください。"),
        "bi2vl_msg_a2v": ("生成モードが A2V になっています。このバッチは画像だけから生成し、音声は"
                          "送りません。生成モードを「なし」にしてください。"),
        "bi2vl_msg_reference": ("制御アダプタ（IC-LoRA）が選ばれています。このバッチは画像だけから"
                                "生成し、参照動画は送りません。アダプタを「なし」にしてください。"),
        "bi2vl_msg_end_source": ("素材（末尾）が付いています。このバッチは画像だけから生成し、末尾の"
                                 "素材は送りません。外してください。"),
        "lbl_qmode": "品質モード",
        "qmode_fast": "高速 (distilled) — 8ステップ / CFG 1.0",
        "qmode_hq": "高品質 (two_stage_hq) — バックエンド未対応",
        "warn_hq_unsupported": "高品質モードはこのバックエンドでは使えません。",
        "lbl_preset": "プリセット",
        "hint_preset": "サーバの /config から自動取得",
        "lbl_width": "幅 (64の倍数)",
        "lbl_height": "高さ (64の倍数)",
        "chk_crop": "出力をクロップ",
        "lbl_crop_w": "クロップ幅 (32以上)",
        "lbl_crop_h": "クロップ高さ (32以上)",
        "lbl_frames": "フレーム数 (8n+1)",
        "lbl_fps": "フレームレート",
        "lbl_steps": "ステップ数",
        "lbl_cfg": "CFGスケール",
        "cap_lock": "8 / 1.0 に固定 (distilled)",
        "lbl_width_rule": "幅 ({m}の倍数)",
        "lbl_height_rule": "高さ ({m}の倍数)",
        "lbl_frames_rule": "フレーム数 ({rule})",
        "lbl_shift_video": "Shift（映像）",
        "lbl_shift_audio": "Shift（音声）",
        "msg_bad_dimension_rule": "幅と高さは{m}の倍数にしてください。",
        "msg_bad_frames_rule": "フレーム数は{rule}かつ{min}〜{max}にしてください。",
        "lbl_seed": "シード (-1 = ランダム)",
        # --- generate: keyframe accordion ---
        "lbl_kf_accordion": "キーフレーム画像 (I2V条件付け・最大10枚)",
        "lbl_kf_use": "使用",
        "lbl_kf_image": "キーフレーム画像",
        "lbl_kf_frame_pos0": "フレーム位置 (0 = 開始フレーム)",
        "lbl_kf_frame_pos": "フレーム位置",
        "lbl_kf_strength": "適用強度",
        "cap_kf_grid": "フレーム位置はサーバ側でベースモデルの規則に合わせられます"
                       "（LTX は 0 と 8n+1、MiniMax H3 は 0 から最後までの任意のフレーム）。",
        "msg_kf_missing_image": "スロット{n}: 有効ですが画像が選択されていません。",
        "msg_kf_negative_frame": "スロット{n}: フレーム位置は0以上にしてください。",
        "msg_uploading_keyframe": "キーフレームをアップロード中… {i}/{n}",
        # --- generate: reference-video control (IC-LoRA) accordion ---
        "lbl_iclora_accordion": "参照動画による制御 (IC-LoRA)",
        "lbl_adapter": "制御アダプタ",
        "adapter_none": "なし",
        "lbl_adapter_strength": "アダプタ強度",
        "lbl_control_adherence": "制御追従度",
        "info_control_adherence": ("1.0=制御信号（輪郭線・骨格）に厳密に従う。"
                                   "下げるほど自由に解釈します（推奨 0.5〜0.7）。"),
        "lbl_reference_strength": "参照強度",
        "info_reference_strength": ("通常は 1.0 のままにします。1.0 未満では参照映像が出力に"
                                    "滲み込む（bleed-through）ことがあります（公式の注意）。"),
        "lbl_ref_video": "参照動画 (mp4/mov/webm/mkv・最大200MB)",
        "note_ref128": ("参照動画を使う場合、出力の幅と高さは128の倍数にしてください"
                        "(例: 1280×768)。満たさない場合は生成を開始しません。"),
        "note_iclora_aspect": ("参照動画は出力解像度へ単純にリサイズされるため、アスペクト比が"
                               "異なると映像が歪みます（特にDepth controlで目立ちます）。"),
        "note_iclora_depth": ("Depth control: 公式推奨は制御追従度（control adherence）="
                              "0.6です。アダプタ強度（LoRA強度）は1.0のままにしてください——"
                              "下げると参照が滲み込みます（この2つは別のつまみです）。"),
        "note_iclora_deblur": ("Deblur: プロンプトは2段構成で書きます。例（公式モデルカードより）: "
                               "「Reference shows <場面の説明>, heavily out of focus with soft "
                               "defocused blur and no fine detail. Edited shows the same scene "
                               "in sharp focus with crisp detail and clean edges. DEBLUR "
                               "<場面の説明>. Subject identity, framing, and background geometry "
                               "are identical to the reference; only focus and sharpness differ "
                               "between reference and edited.」対象はデフォーカスぼけ（ピンぼけ）"
                               "のみで、モーションブラーには効きません。参照動画は縮小せずに"
                               "条件付けに使われます。"),
        # --- generate: right column ---
        "btn_generate": "生成",
        # generate_btn / chain_generate_btnの生成中に表示（ボタンは無効化）。
        "btn_generating": "生成中…",
        "lbl_progress": "進捗",
        "lbl_jobid": "ジョブID",
        "lbl_result": "結果",
        # --- generate: flow messages ---
        "msg_prompt_required": "プロンプトを入力してください。",
        "msg_upload_failed": "アップロード失敗: {err}",
        "msg_job_busy": "別のジョブが実行中です (409)。",
        "msg_generate_failed": "generate 失敗: {err}",
        "msg_job_started": "ジョブ開始 ({mode}): {job_id}",
        "msg_generating": "生成中… {pct:.0%} (step {step}/{total})",
        # step情報なしの表示("step None/None"を出さない)+ 工程名ラベル。
        "msg_generating_pct": "生成中… {pct:.0%}",
        "stage_encoding": "エンコード中",
        "stage_denoise_s1": "デノイズ中 (stage 1)",
        "stage_denoise_s2": "デノイズ中 (stage 2)",
        "stage_denoise": "デノイズ中",
        "stage_upsample": "アップサンプル中",
        "stage_decode": "デコード中",
        # クリップ連結の進捗: 何個目のクリップを処理中かを進捗行と完了行に添える。
        "msg_clip_progress": "クリップ {clip}/{total}",
        "msg_all_clips_done": "全{n}クリップ処理済み",
        "msg_poll_failed": "ポーリング失敗: {err}",
        "msg_completing": "完了。動画を取得中…",
        "msg_completed": "完了: {job_id}",
        "msg_failed": "{status}: {error}",
        "msg_timeout": "タイムアウト。",
        "msg_queued": "順番待ち — ワーカーの空きを待っています…（{secs}秒）",
        "msg_queued_stuck": ("{secs}秒たっても順番待ちのままです。"
                             "止まったままの場合は、ジョブタブからキャンセルして再試行してください。"),
        # --- generate: reference-video flow messages ---
        "msg_ref_video_required": "制御アダプタ用の参照動画を選択してください。",
        "msg_ref_bad_extension": "参照動画の形式が許可されていません。許可形式: {exts}",
        "msg_ref_too_large": "参照動画が上限 {limit} MB を超えています。",
        "msg_ref_resolution": ("参照動画を使う場合、幅と高さは128の倍数にしてください"
                               "(例: 1280×768)。サイズを調整して再試行してください。"),
        "msg_uploading_ref": "参照動画をアップロード中…",
        # --- shared API error-envelope hints, one line each, actionable ---
        "apierr_JOB_BUSY": "別のジョブが実行中です。終了を待ってから再試行してください。",
        # mp4 情報タブ（POST /utils/mp4-info）
        "apierr_MEDIA_NOT_FOUND": "サーバー上にそのファイルが見つかりませんでした",
        "apierr_MEDIA_UNREADABLE": "この動画ファイルを読めませんでした",
        "apierr_LOCAL_ONLY": "この操作はサーバーと同じ PC からだけ使えます",
        "apierr_UPLOAD_INVALID_TYPE": "対応していないファイル形式です。許可された画像/動画/音声の形式を使ってください。",
        "apierr_UPLOAD_TOO_LARGE": "ファイルが大きすぎます。サイズを小さくして再試行してください。",
        "apierr_IMAGE_NOT_FOUND": "アップロードした画像が見つかりません。キーフレーム画像を再アップロードしてください。",
        "apierr_REFERENCE_VIDEO_NOT_FOUND": "参照動画が見つかりません。参照動画を再アップロードしてください。",
        "apierr_LORA_NOT_FOUND": "LoRA が見つかりません（登録が無いか、ファイルがありません）。",
        "apierr_LORA_PREPROCESS_CONFLICT": "選択したアダプタの前処理が競合しています。制御アダプタは一度に1つにしてください。",
        "apierr_REFERENCE_RESOLUTION_INVALID": "参照動画のジョブは幅と高さを128の倍数にする必要があります(例: 1280×768)。",
        "apierr_JOB_NOT_FOUND": "ジョブが見つかりません。すでに削除された可能性があります。",
        "apierr_VIDEO_NOT_READY": "動画はまだ準備できていません。ジョブの完了を待ってください。",
        "apierr_PIPELINE_LOAD_FAILED": "モデルパイプラインの読み込みに失敗しました。サーバのVRAM/ログを確認して再試行してください。",
        "apierr_GPU_OOM": "GPUメモリが不足しています。解像度やフレーム数を減らして再試行してください。",
        "apierr_GENERATION_FAILED": "サーバ側で生成に失敗しました。サーバのログを確認してください。",
        "apierr_UNAUTHORIZED": "認証に失敗しました。APIキーを確認してください。",
        "apierr_VALIDATION_ERROR": "リクエストが検証で拒否されました。詳細は以下を参照してください。",
        # --- clip chain tab ---
        "lbl_chain_preset": "プリセット",
        "info_chain_preset": "解像度・各クリップの推奨フレーム数（快適上限）を自動入力します。",
        "lbl_stage2_window": "Stage-2（アップスケール工程）のクリップ長",
        "info_stage2_window": ("クリップ長が長いほど継ぎ目が減りますが、1回あたりの負荷が増えます。"
                               "ラベルの目安解像度を超えるとVRAM溢れで遅くなることがあります。"),
        "stage2_window_option": "{frames}f（{engine} {width}×{height}）",
        "lbl_overlap": "つなぎ目のフレーム数 (クリップ間のオーバーラップ・1〜8)",
        "lbl_overlap_strength": "つなぎ目の強さ",
        "cap_crossfade": "クリップ間はこの設定でクロスフェード的に接続されます。",
        # 意図的に英語固定（en側と同一文字列）。
        "chk_chunked_upsample": "Chunked upsample mode (for VRAM 16GB)",
        "h_clips": "クリップ一覧",
        "lbl_clip_prompt": "クリッププロンプト",
        "ph_clip_prompt": "共通プロンプトの後ろに追記（空欄なら共通のみ）",
        "ckf_accordion": "キーフレーム画像（開始画像もここ）",
        "ckf_lbl_clip": "クリップ",
        "ckf_note": ("1行に画像1枚です。「クリップ」は下の一覧の番号、「フレーム位置」はそのクリップの先頭を0とした"
                     "位置です。2本目以降の先頭は前のクリップから引き継ぐため、0にすると引き継ぎの直後に"
                     "置かれます。"),
        "ckf_msg_clip_unused": "キーフレーム画像の{row}行目: クリップ{clip}は使われていません。",
        "cap_clip_count": "有効にするクリップは2〜24個（V2V・A2V・素材（末尾）があるときは1〜24個）。",
        "clip1": "クリップ1", "clip2": "クリップ2", "clip3": "クリップ3", "clip4": "クリップ4",
        "clip5": "クリップ5", "clip6": "クリップ6", "clip7": "クリップ7", "clip8": "クリップ8",
        "clip9": "クリップ9", "clip10": "クリップ10", "clip11": "クリップ11", "clip12": "クリップ12",
        "clip13": "クリップ13", "clip14": "クリップ14", "clip15": "クリップ15", "clip16": "クリップ16",
        "clip17": "クリップ17", "clip18": "クリップ18", "clip19": "クリップ19", "clip20": "クリップ20",
        "clip21": "クリップ21", "clip22": "クリップ22", "clip23": "クリップ23", "clip24": "クリップ24",
        # 「Clip list」見出し直下の連結推計尺の表示。ラベル登録せず、
        # 専用の lang_state.change リスナーで再フォーマットする。
        "chain_est": "**推計合計:** 約 {sec}秒 ({frames}f)",
        "chain_est_over": "**推計合計:** 約 {sec}秒 ({frames}f) — 上限 {maxf}f を超過",
        "chain_est_none": "—",
        "btn_concat": "連結生成",
        # --- clip chain: flow / precheck messages ---
        "msg_bad_dimension": "幅と高さは64の倍数にしてください。",
        "msg_size_limit": "幅/高さがサーバの上限 ({maxw}×{maxh}) を超えています。",
        "msg_crop_range": "クロップサイズは32以上かつ生成サイズ以下にしてください。",
        "msg_fps_range": "フレームレートは1〜60の範囲にしてください。",
        "msg_chain_clip_count": "有効にするクリップは2〜24個にしてください。",
        "msg_chain_bad_frames": "クリップ{n}: フレーム数は8n+1かつ9〜481にしてください。",
        "msg_chain_overlap_too_large": "つなぎ目フレーム数 ({kv}) は最短クリップが許す値 (最大 {maxkv}) より小さくしてください。",
        "msg_chain_total_frames": "連結タイムライン ({total} フレーム) が上限 {cap} フレームを超えています。クリップ数か長さを減らしてください。",
        "warn_chain_preset_total": "クリップ合計 ({total} フレーム) がチェーンの最大長 ({max} フレーム) を超えています。",
        "msg_chain_geometry": "連結ジオメトリが不正です: {err}",
        "msg_chain_started": "連結ジョブ開始 ({n} クリップ): {job_id}",
        # --- clip chain: generation mode (the radio offers none / V2V / A2V) ---
        "v2v_mode_label": "生成モード",
        "v2v_mode_none": "なし（通常のクリップ連結）",
        "v2v_mode_v2v": "V2V継続 — アップロード動画の続きを生成",
        "v2v_mode_a2v": "A2V — アップロード音声から連結を生成",
        "v2v_cap_mode": "「なし」は従来どおりのクリップ連結です。V2Vはアップロード動画の続きを、A2Vは1本の音声から連結全体を生成します。",
        # --- clip chain: A2V panel (long A2V: one audio under the whole chain) ---
        "chain_a2v_note": ("各クリップには音声の担当区間が自動で割り当てられます。"
                           "クリップの長さはこの画面で決めてください。連結より短い音声はサーバーが断り、"
                           "連結の末尾より後ろの音声は使われません。"),
        # --- clip chain: end source accordion (GenerateChainRequest.end_source) ---
        "chain_end_accordion": "素材（末尾）",
        "chain_end_lbl_file": "素材（末尾）（動画または画像）",
        "chain_end_lbl_strength": "素材の固定強度",
        "chain_end_info_strength": ("1.00で素材のとおりに終わります。下げると素材へのなじみ方がゆるくなります"
                                    "（最終フレームは素材のまま・音声は強度によらず常に素材のままです）。"),
        "chain_end_note": ("入力された素材（動画または画像）で終わる動画を生成します。"
                           "生成される動画の末尾 8 フレームが、素材の冒頭で固定されます（動画の長さは変わりません）。"),
        "chain_end_note_overlap": ("V2Vの元動画なしで2クリップ以上を連結するとき、AviUtl2の操作パネルは"
                                   "つなぎ目のフレーム数を1（1では音声の重なりが足りなければ2）にします。"
                                   "この画面ではスライダーの値のまま送ります。"),
        # --- clip chain: reference video (IC-LoRA) accordion; the controls
        # reuse the Generate tab's labels ---
        "chain_ref_note": ("参照動画は連結全体に使われます。参照動画と生成動画のfpsは一致させることを推奨します"
                           "（参照動画は秒数ではなくフレーム単位で参照されるため）。"
                           "参照動画が連結より短い場合、足りない分は参照なしで生成されます。"),
        # --- clip chain: V2V panel ---
        "v2v_lbl_video": "元動画 (mp4/mov/webm/mkv・最大200MB)",
        "v2v_lbl_context": "引き継ぎフレーム数 (元動画の末尾から続きの手がかりにする長さ・8n+1)",
        # V2V パネルの使いこなしガイド。
        "v2v_guide": ("**V2Vを使いこなすには**\n\n"
                      "この機能は、アップロードした元動画の末尾（引き継ぎフレーム数で指定した長さの区間）を"
                      "モデルに読み取らせ、その続きの映像と音声を生成します。"
                      "プロンプトには、元動画がすでに映している場面と同じシーンの「続き」を書いてください。"
                      "別の新しいシーンを書いてしまうと、引き継ぎの区間が終わった瞬間に内容が急に飛んでしまう原因になります。"
                      "元動画の中ですでに話されたセリフは、プロンプトで改めて指示しないでください"
                      "（同じセリフをもう一度言い直してしまいます）。"
                      "音楽を続けたい場合は、音楽が続いていることをプロンプトにはっきり書いてください。"
                      "また、引き継ぎフレーム数は大きいほど生成が安定するので、"
                      "元動画の長さが許す範囲でできるだけ大きくするのがおすすめです。"),
        "v2v_cap_panel": ("V2Vではクリップ1個から生成できます（凍結された元動画の末尾が直前のセグメントの役割を果たします）。"
                          "元動画にはこのフレーム数以上の長さが必要で、クリップ1のフレーム数は引き継ぎフレーム数より大きくしてください"
                          "（続きとして生成する余地を残すため）。最初のクリップには、キーフレーム画像を置けません（先頭は元動画が占有します）。"
                          "出力される動画は新しく生成した部分のみで、長さはおおむね"
                          "（総フレーム数−引き継ぎフレーム数）÷フレームレート（秒）になります。"),
        "v2v_chk_join": "元動画と結合した完成版も作る（音声の継ぎ目をクロスフェード）",
        # 結合版のクロスフェード長セレクタ。
        "v2v_lbl_crossfade": "結合部の音声クロスフェード長 (ms)",
        "v2v_cap_join": ("新しく生成した部分だけの動画に加えて、元動画とつないだ完成版も書き出します。"
                         "つなぎ目の音の段差はクロスフェードで滑らかにします。"
                         "オフにすると、つなぎ目で音が途切れて聞こえることがあります。"),
        "v2v_btn_join": "結合版を作成",
        "v2v_lbl_joined": "結合版 (元動画+続き)",
        # --- clip chain: V2V flow messages ---
        "v2v_msg_video_required": "V2V継続に使う元動画を選択してください。",
        "v2v_msg_bad_extension": "元動画の形式が許可されていません。許可形式: {exts}",
        "v2v_msg_too_large": "元動画が上限 {limit} MB を超えています。",
        "v2v_msg_bad_context": "引き継ぎフレーム数は8n+1かつ{mincf}〜{maxcf}にしてください。",
        "v2v_msg_context_ge_clip": "引き継ぎフレーム数 ({cf}) はクリップ1のフレーム数 ({clip}) より小さくしてください（続きを生成する余地を残すため）。",
        "v2v_msg_image_conflict": "V2Vでは、最初のクリップにキーフレーム画像を置けません（先頭は元動画が占有します）。画像を外して再試行してください。",
        "v2v_msg_clip_count": "V2Vでは有効にするクリップは1〜24個にしてください。",
        "v2v_msg_uploading": "元動画をアップロード中…",
        # --- clip chain: end source flow messages ---
        "chain_end_msg_clip_count": "素材（末尾）があるときは、有効にするクリップは1〜24個にしてください。",
        "chain_end_msg_bad_extension": "素材（末尾）の形式が許可されていません。許可形式: {exts}",
        "chain_end_msg_uploading": "素材（末尾）をアップロード中…",
        "v2v_msg_join_disabled": "結合版の作成がオフになっています。チェックを入れると作成できます。",
        "v2v_msg_no_job": "完了した連結ジョブがまだありません。先にV2V連結を生成してください。",
        "v2v_msg_joining": "結合版を作成中（サーバー側処理）…",
        "v2v_msg_join_done": "結合版を作成しました ({mode}): {job_id}",
        "v2v_msg_join_failed": "結合版の作成に失敗しました: {err}",
        # --- A2V audio: a2v_lbl_audio labels the audio field of the Generate
        # tab's Audio-to-Video accordion and of the Clip Chain tab's A2V panel ---
        "a2v_lbl_audio": "元音声 (wav/mp3/m4a/aac/flac/ogg・最大200MB)",
        # --- A2V flow messages (the Generate-tab A2V flow and the chain
        # handler's A2V branch) ---
        "a2v_msg_audio_required": "A2Vに使う元音声を選択してください。",
        "a2v_msg_bad_extension": "音声の形式が許可されていません。許可形式: {exts}",
        "a2v_msg_too_large": "音声が上限 {limit} MB を超えています。",
        "a2v_msg_clip_count": "A2Vでは有効にするクリップは1〜24個にしてください。",
        "a2v_msg_uploading": "音声をアップロード中…",
        # クライアント側の長さ事前チェック（wavのみ）。この Frames/Frame rate 設定が
        # 生む動画尺に対して添付音声が短く、サーバーが 422 SOURCE_AUDIO_TOO_SHORT で
        # 拒否する条件。アップロード前に必要秒数と添付秒数を明示して弾く。
        "a2v_msg_too_short": ("音声が短すぎます。この設定（{frames}フレーム / {fps}fps = {video:.2f}秒）には "
                              "{need:.2f}秒以上の音声が必要ですが、添付は {have:.2f}秒です。"
                              "長い音声を使うか、フレーム数を減らしてください。"),
        # Generateタブの音声(A2V)欄にwavを添付すると、測定した長さに合わせて
        # Framesを自動調整したときに表示。
        "a2v_msg_frames_adjusted": "音声{dur:.2f}秒に合わせてフレーム数を{frames}に調整しました",
        # --- generate: audio-to-video accordion (single generation) ---
        "gen_a2v_accordion": "音声から動画生成（リップシンクなど）",
        "gen_a2v_note": ("音声を添付した場合でも、スタイルLoRA (<lora:...> 記法)・キーフレーム画像は"
                         "併用できます。LTX 2.3／LTX 2.5 では、参照動画による制御アダプタ "
                         "(IC-LoRA・上のドロップダウン) も併用できます。"),
        # --- V2V/A2V + join API error-envelope hints ---
        "apierr_SOURCE_VIDEO_NOT_FOUND": "元動画がサーバー上に見つかりません。元動画を再アップロードしてください。",
        "apierr_SOURCE_VIDEO_TOO_SHORT": "元動画のフレーム数が引き継ぎフレーム数に足りません。引き継ぎフレーム数を減らすか、長い動画を使ってください。",
        "apierr_SOURCE_AUDIO_NOT_FOUND": "元音声がサーバー上に見つかりません。音声を再アップロードしてください。",
        "apierr_SOURCE_AUDIO_TOO_SHORT": "音声が動画の長さに足りません。長い音声を使うか、フレーム数を減らしてください。",
        "apierr_LORA_DEPTH_CHAIN_UNSUPPORTED": "深度（depth）系の制御アダプタは、2つ以上のクリップを連結するチェーンでは使えません（深度の前処理はチェーン全体分の参照を扱えません）。pose/canny/deblurを使うか、クリップを1つにしてください。",
        "apierr_JOB_NOT_JOINABLE": "このジョブはV2V継続ではないため、結合する相手がありません。",
        "apierr_JOIN_FAILED": "サーバー側で結合に失敗しました。サーバーのログを確認してください。",
        "apierr_JOINED_NOT_READY": "結合版はまだ作成されていません。先に「結合版を作成」を実行してください。",
        # --- settings: interface section ---
        "h_ui": "表示",
        "lbl_lang": "言語 (Language)",
        "lbl_theme": "テーマ",
        "opt_dark": "ダーク",
        "opt_light": "ライト",
        # --- jobs tab ---
        "btn_jobs_refresh": "一覧を更新",
        "col_job_id": "ジョブID",
        "col_status": "状態",
        "col_progress": "進捗",
        "col_created": "作成",
        "col_completed": "完了",
        "col_error": "エラー",
        "lbl_job_detail": "選択したジョブの詳細",
        "lbl_done_video": "完了した動画",
        "lbl_job_error": "エラー",
        "btn_job_action": "キャンセル / 削除",
        "msg_jobs_refresh_failed": "ジョブ一覧の取得に失敗しました: {err}",
        "msg_job_select_failed": "ジョブ詳細の取得に失敗しました: {err}",
        "msg_no_job_selected": "先に一覧からジョブを選択してください。",
        "msg_job_cancel_requested": "キャンセルを要求しました: {job_id}",
        "msg_job_deleted": "削除しました: {job_id}",
        "msg_job_action_failed": "操作に失敗しました: {err}",
        # --- settings tab ---
        "h_conn": "接続情報",
        "lbl_base_url": "base_url",
        "badge_set": "設定済み",
        "badge_unset": "未設定",
        "h_behavior": "動作設定",
        "lbl_poll": "ポーリング間隔(秒)",
        "lbl_timeout": "タイムアウト(分)",
        "h_server": "サーバ設定(読み取り専用)",
        "sum_config": "生の /config JSON",
        "warn_config_load_failed": "サーバ設定の取得に失敗しました: {err}。自動的に再試行します…",
        "warn_config_retry_exhausted": "{n}回試行しましたがサーバ設定を取得できませんでした: {err}。更新ボタンで再試行してください。",
        "lbl_maxframes": "解像度別の快適フレーム数上限（VRAM 16GB・RAM 62GB環境での目安）",
        "col_res": "解像度",
        "comfort_col_ltx_default": "2.3 4bit 既定",
        "comfort_col_ltx_4bit": "2.3 4bit 全on",
        "comfort_col_ltx_8bit": "2.3 8bit",
        "comfort_col_ltx_q6k": "2.3 Q6_K 全on",
        "comfort_col_ltx25_4bit": "2.5 4bit",
        "comfort_col_ltx25_8bit": "2.5 8bit",
        "comfort_col_ltx25_q6k": "2.5 Q6_K",
        "cap_over": "これらを超えても生成は可能ですが、大幅に低速化します。",
        "h_danger": "危険な操作",
        "chk_danger": "これらの操作を許可する",
        "btn_unload_confirm": "モデル解放(確認付き)",
        "btn_purge": "終了済みジョブを全削除",
        "msg_purge_done": "終了済みジョブを {n} 件削除しました。",
        "msg_purge_failed": "ジョブの削除に失敗しました: {err}",
        # --- settings tab: model management (model_ prefix) ---
        "model_section_title": "モデル",
        "model_base_label": "ベースモデル",
        "model_cat_transformer": "動画モデル (checkpoint)",
        "model_cat_text_encoder": "テキストエンコーダ",
        "model_cat_video_vae": "動画VAE",
        "model_cat_audio": "音声モデル (音声VAE+ボコーダ)",
        "model_btn_refresh": "モデル一覧を更新",
        "model_btn_load": "選択したモデルを読込",
        "model_missing": "ファイルなし",
        "model_loading": "モデルを読込中… 切替はエンジンの再構築を伴うため数分かかることがあります。",
        "model_load_ok": "モデルを読み込みました: {models}",
        "model_load_failed": "モデルの読込に失敗しました:\n{err}",
        "model_fetch_failed": "モデル一覧の取得に失敗しました: {err}",
        "model_hint": ("選択は「読込」ボタンで反映されます。default は標準構成です。"
                       "切替はエンジンの再起動を伴い数分かかります。読込に失敗した場合は、"
                       "すべて default を選び直して再度読込してください。"),
        "apierr_MODEL_NOT_FOUND": "不明なモデル名です。モデル一覧を更新して選び直してください。",
        "apierr_MODEL_FILE_MISSING": "モデルファイルがディスク上に見つかりません。再ダウンロードするか別のモデルを選んでください。",
        "apierr_MODEL_INCOMPATIBLE": "選択したファイルはこの用途のモデルとして不正です。別のモデルを選んでください。",
        # --- style / character LoRA tab ---
        "tab_style_lora": "画風LoRA",
        "style_gallery_label": "画風・キャラクターLoRA",
        "style_reload_btn": "LoRA一覧を再読込",
        "style_note": ("下のLoRAをクリックすると、タブの上のプロンプト欄の末尾に <lora:名前:1.0> が"
                       "追加されます。重みはプロンプト内の数値を書き換えて調整します"
                       "（0〜2.0・1.0=そのLoRAが学習時に想定した強さ）。"
                       "音声だけ変えるときは、その後ろに数値をもう 1 つ足します（例: <lora:名前:1.0:0.5>）。"
                       "一覧は読み込み中のベースモデルに合わせて切り替わります。"
                       "（非対応）と付いたLoRAは形式が非対応で、効果がない可能性があります。"
                       "canny／pose／アップスケーラなどの制御LoRAはここには表示されません。"
                       "生成タブの「制御アダプタ」から使ってください。"),
        "style_unsupported": "(非対応)",
        "style_added": "プロンプトに追加しました: {name}",
        "style_reload_done": "LoRAを再読込しました: 合計{total}件（画風{styles}件・制御{controls}件）。",
        "style_reload_failed": "LoRAの再読込に失敗しました: {err}",
        "style_list_failed": "LoRA一覧の取得に失敗しました: {err}",
        # --- prompt-embedded <lora:...> messages ---
        "lora_msg_unknown": ("プロンプト内に未知のLoRA名があります: {names}。"
                             "<lora:...> の記述を修正するか削除して再試行してください。"),
        "lora_warn_weight_clamp": ("LoRA <{name}> の重み {given} が範囲外（0〜2.0）です。"
                                   "{clamped} に丸めました。"),
        "lora_warn_audio_weight_clamp": ("LoRA <{name}> の音声側の重み {given} が範囲外（0〜2.0）"
                                         "です。{clamped} に丸めました。"),
        "lora_msg_list_failed": "<lora:...> を解決するためのLoRA一覧取得に失敗しました: {err}",
        # --- Batch A2V ---
        "batch_accordion": "バッチA2V",
        "batch_enable": "バッチA2Vを有効化",
        "batch_start": "Start a2v batch",
        # バッチ実行中にGenerateボタンへ表示（両言語とも同一表記・オーナー指定）。
        "batch_running": "Batching a2v...",
        "batch_add_replace": "プロンプト合成モード",
        "batch_mode_add": "追記（共通プロンプトの末尾に追加）",
        "batch_mode_replace": "置換（行のプロンプトが共通を置き換え）",
        "batch_wav_dir": "音声フォルダのパス",
        "batch_img_dir": "画像フォルダのパス（任意）",
        "batch_out_mode": "出力先",
        "batch_out_auto": "自動（音声フォルダの隣）",
        "batch_out_custom": "フォルダを指定",
        "batch_out_dir": "出力フォルダのパス",
        "batch_set_audios": "音声を読み込む",
        "batch_stop": "バッチを停止",
        "batch_maxdur": "上限尺: {frames}f（{secs:.1f}秒）",
        "batch_frames_auto": ("wavごとに自動算出されます（バッチ有効中）。"
                              "この値はバッチの除外上限も兼ねており、"
                              "これを超えるフレーム数が必要なwavは除外されます。"),
        "batch_row_image": "この行の画像",
        "batch_copy_common": "共通プロンプトをこの行へコピー",
        "batch_regen_row": "この行を再生成",
        "batch_col_queue": "#",
        "batch_col_wav": "音声",
        "batch_col_dur": "尺",
        "batch_col_image": "画像",
        "batch_col_prompt": "プロンプト",
        "batch_col_stat": "状態",
        "batch_col_output": "出力",
        "batch_stat_waiting": "待機",
        "batch_stat_generating": "生成中",
        "batch_stat_done": "完了",
        "batch_stat_failed": "失敗",
        "batch_stat_skip": "除外",
        "batch_msg_no_common_image": ("共通キーフレーム画像の1枚目（スロット1・先頭フレーム）が"
                                      "未設定のまま、\"Shared\"指定の行があります。「キーフレーム画像」"
                                      "の1枚目を設定するか、行ごとに画像を指定してください。"),
        "batch_msg_already_running": "バッチは既に実行中です。",
        "batch_msg_started": "バッチを開始しました: {n}件を投入します。",
        "batch_msg_stopped": "バッチの停止を要求しました。実行中の1件は完了まで動く場合があります。",
        "batch_msg_summary": "完了 {done} / 失敗 {failed} / 除外 {skip} / 待機 {waiting}",
        "batch_msg_csv_locked": ("マニフェストCSVがロックされています（Excelで開いていませんか？）。"
                                 "退避コピーに保存しました。"),
        "batch_msg_no_wav": "フォルダに音声ファイルが見つかりません。",
        "batch_msg_wav_dir_invalid": "音声フォルダのパスが正しくありません。",
        "batch_skip_overcap": "フレーム上限超過",
        "batch_skip_wavonly": "α版は.wavのみ対応",
        "batch_warn_spill": ("{res}の快適上限（{frames}f）を超える行が{n}件あります。"
                             "生成が低速になる可能性があります。"),
        "batch_warn_done_skip": ("{wav}: 再スキャンでSkip判定 (理由={reason}) になりましたが、"
                                 "既にDoneのため一覧に保持します。"),
        "batch_warn_done_missing": ("{wav}: 音声ファイルが見つかりませんが、Done実績があるため"
                                    "一覧に残します。"),
        "batch_msg_running_locked": "バッチ実行中は表の編集はできません。",
        "batch_msg_no_rows": "実行対象の行がありません（全て完了済みまたは除外です）。",
        "batch_msg_wav_dir_missing": "音声フォルダが見つかりません。",
        "batch_msg_regen_skip": ("この行は除外されています（{reason}）。ここからは再生成できません。"
                                 "フレーム数を増やす（またはファイルを差し替える）うえで"
                                 "「音声を読み込む」をやり直すと復帰します。"),
        "batch_msg_prompt_empty_add": ("共通プロンプトが空です。入力するか、プロンプト合成モードを"
                                       "「置換」に切り替えてください。"),
        "batch_msg_prompt_rows_empty": ("共通プロンプトが空のまま、プロンプト未入力の行が{n}件あります"
                                        "（置換モード）。"),
    },
}


def L(key: str, lang: str = _DEFAULT_LANG) -> str:
    """Look up a user-visible string. Falls back to English, then to the key."""
    table = LABELS.get(lang, LABELS["en"])
    return table.get(key) or LABELS["en"].get(key, key)
