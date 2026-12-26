"""LTX's Clip Chain (``POST /generate/chain``) for the Gradio UI: the checks
before sending and the request body.

:func:`plan_ltx_chain` runs the tab's checks before sending and returns what
the request is made of; :func:`build_ltx_chain_payload` turns that, the upload
ids and the shared prompt's ``<lora:...>`` tags into the body. Both take
values only and call neither ``gr.*`` nor the API. The handler
(``handlers.make_chain_handler``) does the rest, in this order: the plan, the
chain-total check (``check_chain_total`` with the plan's ``"geometry"``; it
stays in ``handlers``, where the tests replace it), the ``<lora:...>`` tags
(``GET /loras``), the uploads, the body, the send and the wait.

``form`` holds the handler's parameters by their names (all but ``ui_lang``,
the two poll values and ``extras``) and the names of
:data:`CHAIN_EXTRA_DEFAULTS`; ``"slots"`` is the 24 clip slots as
``(enabled, prompt, frames)`` and ``"keyframes"`` the tab's keyframe images
(``chain_keyframes.read_chain_keyframes``).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

import chain_math
from ltx_client_math import END_SOURCE_CONTEXT_FRAMES

from .adapters import ADAPTER_NONE, _FALLBACK_MAX_VIDEO_MB, _FALLBACK_VIDEO_EXTS
from .chain_keyframes import conditioning_images, unused_clip_error
from .dynamic_prompts import dynamic_prompts_fields
from .h3_requests import settings_rows_body
from .handlers import (
    ATTENTION_BACKEND_DEFAULT,
    BLOCK_SWAP_PREFETCH_DEFAULT,
    EMBED_MP4_METADATA_DEFAULT,
    FUSED_GGUF_DEQUANT_KERNEL_DEFAULT,
    KEEP_RESIDENT_DEFAULT,
    KEEP_RESIDENT_EMBEDDINGS_DEFAULT,
    MODE_A2V,
    MODE_NONE,
    MODE_V2V,
    _combine_generate_loras,
    _snap_frame_rate,
    spark_h3_payload,
)
from .i18n import L, _DEFAULT_LANG
from .validation import MAX_CHAIN_TOTAL_PIXEL_FRAMES, check_v2v_context

# A2V source-audio precheck fallbacks used when /config is unavailable (only
# this flow's checks use them). The size mirrors the server default
# (config.py UploadConfig.max_audio_size_mb); the extensions stay audio-only on
# purpose, since the Gradio picker accepts audio files only (the server also
# takes video containers).
_FALLBACK_AUDIO_EXTS = [".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg"]
_FALLBACK_MAX_AUDIO_MB = 200
# The image types an end source is told apart by when /config is unavailable
# (config.py UploadConfig.allowed_image_extensions).
_FALLBACK_IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".webp"]

#: The ``max_frames`` the operation panel puts on the end source's video upload
#: (``modes/chained/useChainForm.ts``'s ``END_SOURCE_MAX_UPLOAD_FRAMES``).
END_SOURCE_MAX_UPLOAD_FRAMES = 685
#: The ``max_frames`` it puts on the reference video's upload: the longest chain,
#: 24 x 481 (``REFERENCE_MAX_FRAMES_QUERY``, the same file).
REFERENCE_MAX_UPLOAD_FRAMES = MAX_CHAIN_TOTAL_PIXEL_FRAMES

#: The tab's controls for the end source, the reference video (IC-LoRA) and
#: long A2V's audio, by name, with the values the tab opens with (at these the
#: body carries none of their keys). ui.py's ``chain_dispatch`` reads them, in
#: this order, off the end of its inputs and hands them to the handler as one
#: dict (``extras``); a name the dict leaves out takes its value here.
CHAIN_EXTRA_DEFAULTS: dict = {
    "src_audio": None,
    "end_source": None,
    "end_source_strength": 1.0,
    "ref_adapter": ADAPTER_NONE,
    "ref_adapter_strength": 1.0,
    "ref_control_adherence": 1.0,
    "ref_reference_strength": 1.0,
    "ref_video": None,
}


# --------------------------------------------------------------------------- #
# The checks before sending, and the plan
# --------------------------------------------------------------------------- #


def plan_ltx_chain(form: Mapping, lang: str = _DEFAULT_LANG
                   ) -> tuple[dict | None, str | None]:
    """The tab's checks before sending, in the tab's order, then what the
    request is made of. Returns ``(plan, None)``, or ``(None, message)`` with
    the localized message of the first check that fails::

        {"mode": MODE_NONE | MODE_V2V | MODE_A2V,
         "width", "height", "fps", "overlap_frames",
         "clips": [{"prompt", "num_frames",     # the slots whose Use is on
                    "keyframes"}],              # and each one's keyframe images
         "end_source": {"kind": "video" | "image", "path"} | None,
         "reference_video": path | None,        # while a control adapter is chosen
         "geometry": {"clip_frames", "fps", "overlap_frames",
                      "source_context_px", "stage2_window", "end_context_px"}}

    ``"geometry"`` is ``check_chain_total``'s arguments, for the check the
    handler runs next. ``mode`` other than V2V / A2V is read as
    :data:`MODE_NONE`. Which of the end source, the reference video and the
    sources go together is the server's to refuse (422)."""
    prompt = form["prompt"]
    negative_prompt = form["negative_prompt"]
    config = form["config"]
    mode = form["mode"] if form["mode"] in (MODE_V2V, MODE_A2V) else MODE_NONE
    end_source = form["end_source"] or None
    if not prompt or not prompt.strip():
        return None, L("msg_prompt_required", lang)

    # NAG (non-CFG Negative) precheck: enabled but no negative prompt to
    # apply -> reject (mirrors make_generate_handler).
    if form["nag_enabled"] and not (negative_prompt or "").strip():
        return None, L("nag_msg_negative_required", lang)

    try:
        w, h = int(form["width"]), int(form["height"])
    except (TypeError, ValueError):
        return None, L("msg_bad_dimension", lang)
    if w % 64 != 0 or h % 64 != 0:
        return None, L("msg_bad_dimension", lang)
    limits = (config or {}).get("limits") or {}
    max_w = limits.get("max_width", 1920)
    max_h = limits.get("max_height", 1088)
    if w > max_w or h > max_h:
        return None, L("msg_size_limit", lang).format(maxw=max_w, maxh=max_h)

    if form["crop_enabled"]:
        try:
            cw, ch = int(form["crop_w"]), int(form["crop_h"])
        except (TypeError, ValueError):
            cw = ch = 0
        if cw < 32 or ch < 32 or cw > w or ch > h:
            return None, L("msg_crop_range", lang)

    try:
        # Snap at the PARSE point, not just before the payload: every later
        # check has to see the same number the request will carry. In
        # particular the chain-total check the handler runs next
        # (check_chain_total -> compute_chain_layout, the arithmetic behind
        # the server's 422 for non-integer fps, VERIFICATION_LOG §91) would
        # otherwise reject an ordinary 29.97 clip list locally, before the
        # rounding at the payload could have saved it. float() stays on the
        # INSIDE so a missing or non-numeric value lands in the except below
        # (the Gradio field is ``gr.Number(precision=0)``, which delivers an
        # int or None).
        fps = _snap_frame_rate(float(form["frame_rate"]))
    except (TypeError, ValueError):
        return None, L("msg_fps_range", lang)
    if fps < 1.0 or fps > 60.0:
        return None, L("msg_fps_range", lang)

    enabled = [(number, p, nf) for number, (en, p, nf) in enumerate(form["slots"], start=1)
               if en]

    # Clip-count floor: a plain chain needs 2-24. One clip is enough with a
    # source video (V2V: its frozen tail IS the prior segment), one audio
    # file under the whole chain (long A2V; the server gives each clip its
    # stretch) or an end source (on one clip the material is the clip's own
    # tail), so those take 1-24.
    if mode == MODE_V2V:
        if not (1 <= len(enabled) <= 24):
            return None, L("v2v_msg_clip_count", lang)
    elif mode == MODE_A2V:
        if not (1 <= len(enabled) <= 24):
            return None, L("a2v_msg_clip_count", lang)
    elif end_source:
        if not (1 <= len(enabled) <= 24):
            return None, L("chain_end_msg_clip_count", lang)
    elif not (2 <= len(enabled) <= 24):
        return None, L("msg_chain_clip_count", lang)

    err = unused_clip_error(form["keyframes"], [number for number, _p, _nf in enabled], lang)
    if err is not None:
        return None, err

    # Per-clip num_frames: 8n+1 within [9, 481].
    clip_frames: list[int] = []
    for n, (_number, _p, nf) in enumerate(enabled, start=1):
        try:
            nf_i = int(nf)
        except (TypeError, ValueError):
            return None, L("msg_chain_bad_frames", lang).format(n=n)
        if nf_i < 9 or nf_i > 481 or (nf_i - 1) % 8 != 0:
            return None, L("msg_chain_bad_frames", lang).format(n=n)
        clip_frames.append(nf_i)

    # overlap_frames (K_v LATENT) must be < every clip's stage-1 latent-frame
    # count = (num_frames - 1)//8 + 1 (mirrors api/models.py).
    try:
        kv = int(form["overlap_frames"])
    except (TypeError, ValueError):
        kv = 3
    max_kv = min((nf - 1) // 8 + 1 for nf in clip_frames) - 1
    if kv < 1 or kv > max_kv:
        return None, L("msg_chain_overlap_too_large", lang).format(kv=kv, maxkv=max_kv)

    # --- V2V prechecks (mirrors the API's LTX checks: SourceVideoSpec's cap
    # + validate_ltx_chain) ---
    upload_cfg = (config or {}).get("upload") or {}
    if mode == MODE_V2V:
        src_video = form["src_video"]
        err = check_v2v_context(form["context_frames"], clip_frames[0], lang, config)
        if err is not None:
            return None, err
        if not src_video:
            return None, L("v2v_msg_video_required", lang)
        allowed_exts = upload_cfg.get("allowed_video_extensions") or _FALLBACK_VIDEO_EXTS
        ext = Path(str(src_video)).suffix.lower()
        if ext not in [e.lower() for e in allowed_exts]:
            return None, L("v2v_msg_bad_extension", lang).format(exts=", ".join(allowed_exts))
        max_mb = upload_cfg.get("max_video_size_mb")
        if max_mb is None:
            max_mb = _FALLBACK_MAX_VIDEO_MB
        try:
            size_mb = os.path.getsize(str(src_video)) / (1024 * 1024)
        except OSError:
            size_mb = 0.0
        if size_mb > max_mb:
            return None, L("v2v_msg_too_large", lang).format(limit=max_mb)
        # The frozen source tail occupies clip 0's head — a keyframe image on
        # it would conflict (server 422); reject before any upload.
        if any(keyframe["clip"] == enabled[0][0] for keyframe in form["keyframes"]):
            return None, L("v2v_msg_image_conflict", lang)

    # --- A2V prechecks ---
    if mode == MODE_A2V:
        src_audio = form["src_audio"]
        if not src_audio:
            return None, L("a2v_msg_audio_required", lang)
        allowed_audio = upload_cfg.get("allowed_audio_extensions") or _FALLBACK_AUDIO_EXTS
        ext = Path(str(src_audio)).suffix.lower()
        if ext not in [e.lower() for e in allowed_audio]:
            return None, L("a2v_msg_bad_extension", lang).format(exts=", ".join(allowed_audio))
        max_audio_mb = upload_cfg.get("max_audio_size_mb")
        if max_audio_mb is None:
            max_audio_mb = _FALLBACK_MAX_AUDIO_MB
        try:
            size_mb = os.path.getsize(str(src_audio)) / (1024 * 1024)
        except OSError:
            size_mb = 0.0
        if size_mb > max_audio_mb:
            return None, L("a2v_msg_too_large", lang).format(limit=max_audio_mb)

    # --- End source: a video or an image, told apart by its extension (the
    # two go to different upload stores and body keys) ---
    end = None
    if end_source:
        video_exts = upload_cfg.get("allowed_video_extensions") or _FALLBACK_VIDEO_EXTS
        image_exts = upload_cfg.get("allowed_image_extensions") or _FALLBACK_IMAGE_EXTS
        ext = Path(str(end_source)).suffix.lower()
        if ext in [e.lower() for e in video_exts]:
            end = {"kind": "video", "path": str(end_source)}
        elif ext in [e.lower() for e in image_exts]:
            end = {"kind": "image", "path": str(end_source)}
        else:
            return None, L("chain_end_msg_bad_extension", lang).format(
                exts=", ".join([*video_exts, *image_exts]))

    # --- Reference video (IC-LoRA) for the whole chain: the Generate tab's
    # checks, in its order (handlers.make_generate_handler 1b) ---
    reference_video = None
    adapter = form["ref_adapter"]
    if adapter and adapter != ADAPTER_NONE:
        ref_video = form["ref_video"]
        allowed_exts = upload_cfg.get("allowed_video_extensions") or _FALLBACK_VIDEO_EXTS
        max_mb = upload_cfg.get("max_video_size_mb")
        if max_mb is None:
            max_mb = _FALLBACK_MAX_VIDEO_MB
        if not ref_video:
            return None, L("msg_ref_video_required", lang)
        ext = Path(str(ref_video)).suffix.lower()
        if ext not in [e.lower() for e in allowed_exts]:
            return None, L("msg_ref_bad_extension", lang).format(exts=", ".join(allowed_exts))
        try:
            size_mb = os.path.getsize(str(ref_video)) / (1024 * 1024)
        except OSError:
            size_mb = 0.0
        if size_mb > max_mb:
            return None, L("msg_ref_too_large", lang).format(limit=max_mb)
        if w % 128 != 0 or h % 128 != 0:
            return None, L("msg_ref_resolution", lang)
        reference_video = str(ref_video)

    return {
        "mode": mode,
        "width": w,
        "height": h,
        "fps": fps,
        "overlap_frames": kv,
        "clips": [{"prompt": p, "num_frames": nf,
                   "keyframes": [k for k in form["keyframes"] if k["clip"] == number]}
                  for (number, p, _nf), nf in zip(enabled, clip_frames)],
        "end_source": end,
        "reference_video": reference_video,
        # Total-timeline geometry: same arithmetic as the API validator. For
        # V2V the frozen-head geometry (incl. the stage-2 tile-fit invariant)
        # and for an end source its frozen tail are forwarded so the precheck
        # matches the server's compute_chain_layout.
        "geometry": {
            "clip_frames": clip_frames,
            "fps": fps,
            "overlap_frames": kv,
            "source_context_px": int(form["context_frames"]) if mode == MODE_V2V else None,
            "stage2_window": form["stage2_window"] or None,
            "end_context_px": END_SOURCE_CONTEXT_FRAMES if end else None,
        },
    }, None


# --------------------------------------------------------------------------- #
# The body
# --------------------------------------------------------------------------- #


def build_ltx_chain_payload(form: Mapping, plan: Mapping, *, prompt, loras,
                            keyframe_ids=None, source_video_id=None,
                            source_audio_id=None, end_source_id=None,
                            reference_video_id=None) -> dict:
    """``POST /generate/chain``'s body. ``prompt`` / ``loras`` are the shared
    prompt with its ``<lora:...>`` tags taken out and those tags;
    ``keyframe_ids`` maps each keyframe image's file to its upload id;
    ``source_video_id`` / ``source_audio_id`` are the uploaded opening video
    (V2V) and audio (A2V); ``end_source_id`` / ``reference_video_id`` the
    uploaded end source (its ``video_id`` or ``image_id``) and reference
    video. Clips in slot order; a clip's prompt is left out when blank."""
    # The reference video's control adapter goes first in ``loras``, the tags
    # after it (the Generate tab's merge).
    if plan["reference_video"]:
        loras = _combine_generate_loras(True, form["ref_adapter"],
                                        form["ref_adapter_strength"], loras)
    crop_output = None
    if form["crop_enabled"] and int(form["crop_w"]) > 0 and int(form["crop_h"]) > 0:
        crop_output = {"width": int(form["crop_w"]), "height": int(form["crop_h"])}

    clips_payload: list[dict] = []
    for clip in plan["clips"]:
        entry: dict = {"num_frames": clip["num_frames"]}
        p = clip["prompt"]
        if p and str(p).strip():
            entry["prompt"] = p
        if clip["keyframes"]:
            entry["conditioning_images"] = conditioning_images(clip["keyframes"], keyframe_ids)
        clips_payload.append(entry)

    payload = {
        "prompt": prompt,
        "negative_prompt": form["negative_prompt"] or "",
        "width": plan["width"],
        "height": plan["height"],
        "crop_output": crop_output,
        "frame_rate": plan["fps"],
        "num_inference_steps": 8,
        "guidance_scale": 1.0,
        "seed": int(form["seed"]),
        "pipeline": "distilled",
        "overlap_frames": plan["overlap_frames"],
        "overlap_strength": float(form["overlap_strength"]),
        "chunked_upsample": bool(form["chunked_upsample"]),
        "clips": clips_payload,
    }
    # Chain LoRA: the SHARED prompt's <lora:...> style/character
    # adapters, applied uniformly across the chain. Key added ONLY when
    # non-empty, so a token-free chain payload carries no ``loras`` key.
    if loras:
        payload["loras"] = loras
    # Source keys: only present in their mode, so a mode="none"
    # request carries neither source_video nor source_audio (frozen-API
    # discipline mirrored client-side).
    if plan["mode"] == MODE_V2V:
        payload["source_video"] = {
            "video_id": source_video_id,
            "context_frames": int(form["context_frames"]),
        }
    elif plan["mode"] == MODE_A2V:
        payload["source_audio"] = {"audio_id": source_audio_id}
    # End source and reference video: each only while attached, after the
    # source keys (the operation panel's order, chainUtils.ts
    # buildChainRequest). The end source names its upload by kind and always
    # carries the panel's anchor (8) and its strength; the reference video's
    # two strengths ride only below 1.0, as on the Generate tab.
    end = plan["end_source"]
    if end:
        id_key = "video_id" if end["kind"] == "video" else "image_id"
        payload["end_source"] = {id_key: end_source_id,
                                 "context_frames": END_SOURCE_CONTEXT_FRAMES,
                                 "strength": float(form["end_source_strength"])}
    if plan["reference_video"]:
        payload["reference_video_id"] = reference_video_id
        if float(form["ref_control_adherence"]) < 1.0:
            payload["conditioning_attention_strength"] = float(form["ref_control_adherence"])
        if float(form["ref_reference_strength"]) < 1.0:
            payload["reference_video_strength"] = float(form["ref_reference_strength"])

    # NAG (additive): keys appended only when enabled, mirroring
    # build_a2v_chain_payload's discipline, so the NAG-off chain payload
    # carries none of the NAG/VSF keys.
    if form["nag_enabled"]:
        payload["nag_enabled"] = True
        payload["nag_scale"] = float(form["nag_scale"])
        payload["nag_tau"] = float(form["nag_tau"])
        payload["nag_alpha"] = float(form["nag_alpha"])
        payload["neg_method"] = form["neg_method"]
        payload["vsf_scale"] = float(form["vsf_scale"])

    # Acceleration (additive, conditional): appended AFTER the NAG/VSF block
    # and only for a non-default backend, mirroring the single-generate path
    # and build_a2v_chain_payload.
    if form["attention_backend"] != ATTENTION_BACKEND_DEFAULT:
        payload["attention_backend"] = form["attention_backend"]
    # Block-swap prefetch (additive, conditional): appended right after
    # attention_backend, only when it differs from BLOCK_SWAP_PREFETCH_DEFAULT,
    # mirroring the single-generate path and build_a2v_chain_payload (see
    # there for why "only when True" is unsafe when the server's own
    # default is on).
    if form["block_swap_prefetch"] != BLOCK_SWAP_PREFETCH_DEFAULT:
        payload["block_swap_prefetch"] = bool(form["block_swap_prefetch"])
    # keep-resident (additive, conditional): same rule, against
    # KEEP_RESIDENT_DEFAULT.
    if form["keep_resident"] != KEEP_RESIDENT_DEFAULT:
        payload["keep_resident"] = bool(form["keep_resident"])
    # fused GGUF dequantization kernel (additive, conditional): appended
    # after keep_resident, same rule, against
    # FUSED_GGUF_DEQUANT_KERNEL_DEFAULT.
    if form["fused_gguf_dequant_kernel"] != FUSED_GGUF_DEQUANT_KERNEL_DEFAULT:
        payload["fused_gguf_dequant_kernel"] = bool(form["fused_gguf_dequant_kernel"])
    # vae_mode (additive, conditional): appended after
    # fused_gguf_dequant_kernel, same rule. Default "default" never
    # changes (owner ruling 0-11, Docs/PRUNAVAED_WORKORDER.md §0), so the
    # key rides only when the pruned decoder (PrunaVAED, "prune_vaed") is
    # selected.
    if form["vae_mode"] != "default":
        payload["vae_mode"] = form["vae_mode"]
    # keep-resident embeddings (additive, conditional): appended after
    # vae_mode, same rule, against KEEP_RESIDENT_EMBEDDINGS_DEFAULT.
    if form["keep_resident_embeddings"] != KEEP_RESIDENT_EMBEDDINGS_DEFAULT:
        payload["keep_resident_embeddings"] = bool(form["keep_resident_embeddings"])
    # mp4 metadata embedding (additive, conditional): appended after
    # keep_resident_embeddings, same rule, against
    # EMBED_MP4_METADATA_DEFAULT.
    if form["embed_mp4_metadata"] != EMBED_MP4_METADATA_DEFAULT:
        payload["embed_mp4_metadata"] = bool(form["embed_mp4_metadata"])
    # Stage-2 window (additive, conditional; VERIFICATION_LOG §116):
    # appended last and omitted at the default, like the WebUI
    # (chainUtils.ts), so a chain that never touches the dropdown carries
    # no stage2_window key.
    stage2_window = form["stage2_window"]
    if stage2_window and stage2_window != chain_math.STAGE2_WINDOW_DEFAULT:
        payload["stage2_window"] = stage2_window
    # Spark-H3 (MiniMax H3, additive, conditional): appended after the
    # stage-2 window, the three keys only when on (spark_h3_payload).
    payload.update(spark_h3_payload(
        form["spark_h3"], form["spark_h3_ratio_percent"], form["spark_h3_full_steps"]))
    # Text encoder conditioning cache (additive, conditional): appended
    # last, only when on.
    payload.update(settings_rows_body(
        keep_text_conditioning=form["keep_text_conditioning"]))
    # Dynamic Prompts (additive, conditional): right after the Settings
    # keys, none of them while it is off.
    payload.update(dynamic_prompts_fields(
        form["dynamic_prompts_enabled"], form["dynamic_prompts_link_seed"],
        form["dynamic_prompts_write_template"]))
    return payload
