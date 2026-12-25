"""MiniMax H3 engine adapter — the app-side half of the ``engine_h3`` worker.

A SIBLING of :mod:`services.engines.ltx.adapter` and
:mod:`services.engines.ltx25.adapter`, built the way the 2.5 one is: the
app-side plumbing (the ``@@LTX@@`` JSON-lines protocol, the subprocess
spawn/read/kill loop, the progress-receipt loop, the synthetic mock backend) is
2.3's, reached through its override seams, and this module states only the
facts that are genuinely different:

* which venv and which ``python -m`` module the worker is (``engine_h3.worker``
  in ``.venv-engine-h3``, ``model.engine_python_h3``);
* which worker log file it writes;
* which load-payload field each model-management category feeds, plus the
  tokenizer folder (a descriptor ``assets`` entry, like 2.3's ``gemma_root``);
* the feature scope (the four tables below) and the numeric rules
  (:data:`REQUEST_RULES`: 17n+5 frames from 22, a 32 multiple, 24 fps fixed,
  1..50 steps, the two shifts, the keyframe grid (any frame 0..F-1: step 1 /
  offset 0, no strength), ``source_audio_strength`` (single-generate A2V), and ``flag_defaults``: VRAM 16GB mode on);
* the chain (``POST /generate/chain``, 裁定 84): its own four tables, the
  numeric check :func:`validate_chain` (the geometry is the repository-root
  ``h3_chain_math``, shared with the engine), the ``generate_chain`` worker op
  and the published ``constraints["chain"]`` (the overlap's and the input
  video context's choices, a clip's own A2V Strength and the latent anchor's
  rule, 台帳 §1-308).

THE THIRD FAMILY DOES NOT YET EARN THE GENERALISATIONS
Docs/MULTI_ENGINE_DESIGN.md §8.1 deferred to it (a generic runner, a shared
mock, a variable category set): ``H3Runner`` subclasses ``LTXRunner``, the mock
is 2.3's plus the A2V and reference records (``_MockBackendH3``); ``generate`` also forwards ``source_audio_path`` and ``reference_paths``, ``generate_chain`` also forwards ``clip_reference_paths`` and ``clip_source_audio_paths``, and the categories are the same four words.

THE WORKER PROTOCOL (Docs/MINIMAX_H3_DESIGN.md §8): ``load`` carries the four
paths, ``tokenizer_dir``, ``blocks_on_gpu``, ``attention_backend``,
``block_swap_prefetch`` and ``deterministic`` (no text-encoder knob: the text
encoder is read layer by layer straight from the file). ``generate`` carries the job, the
conditioning ``images`` (``{path, frame_idx}``; H3 has no strength), the
``loras`` (``{path, strength}``; always sent, ``[]`` = none), and the
per-job ``attention_backend`` / ``block_swap_prefetch`` (always sent: an absent
key would mean "the load value", not "off"), ``vram16_mode`` (always sent: the
worker's own default is off, the app's is on), ``source_audio``
(``{path, strength}``; single-generate A2V only — an absent key is "no source
audio"), ``references`` (``{kind, path, slot, max_sec?}``; Ref2VA only — an
absent key is "no references"), ``nag`` (``{negative_prompt, method,
vsf_scale}``; VSF only), ``pi_h3`` (``{steps, path}``, plus ``choice`` for
v1.5; a pi-H3 job only — an absent key is off), ``sol_vae`` (``{path}``; a
Sol-H3-VAE job only — an absent key is off), ``spark_h3`` (``{topk_ratio, full_steps}``; a Spark-H3
job only — an absent key is off), ``keep_reference_latents`` (the bool ``True``; only
when asked for — an absent key is off), ``keep_text_conditioning`` (the bool
``True``; only when asked for — an absent key is off), ``te_combined_read`` (the
bool ``True``; only when asked for — an absent key is off) and ``keep_resident`` (only when asked for — an
absent key is the release request, the LTX contract). The progress stages are LTX's single-stage
ones (``encode`` / ``stage1_denoise`` / ``decode``), read with
``one_stage=True``; the ``index`` of ``encode`` and of ``decode`` is the count of
completed steps (0 = started; ``_RealBackendH3._COMPLETED_COUNT_STAGES``);
the A2V audio encode is a step of ``encode`` (its own name,
``audio_encode``, is a phase in ``done.h3.phases`` only), and a stage name the
reader does not know holds the bar where it is.
``generate_chain`` carries the same keys minus ``num_frames`` / ``images`` /
``source_audio`` / ``references``, plus ``clips`` (``[{prompt, num_frames,
images?, references?, source_audio?}]``; a clip's ``images`` and ``references``
are the single op's shapes and ride only on a clip that has some — an
absent key is "none"), ``overlap_frames`` (the clip overlap; only when it is
not 22 — an absent key is 22) and, for a V2V chain, ``source`` (``{path,
context_frames}``, the input video's tail the app cut), and, for a latent
anchor chain (台帳 §1-308), ``latent_anchor`` (``{strength, ramp_end_frame,
anchor_start_frame, anchor_end_frame, cap_contrast_pct, cap_color_pct}``, every
value resolved by :func:`validate_chain`; after ``te_combined_read``, before
``keep_resident`` — an absent key is off);
its ``done`` is the generate one (``num_frames`` = the whole timeline) plus
``chain`` (with ``v2v`` for a V2V chain; with a latent anchor, ``h3.latent_anchor``
and, from clip 1 on, ``chain.clips[i].latent_anchor`` / ``raw_latents_sha256``),
and its progress events add ``outer_index`` / ``outer_total`` (the
clip) to ``encode`` and ``stage1_denoise``, read as the one-band chain
(``_read_chain_events(one_stage=True)``).

LIKE THE LTX ADAPTERS, THIS FILE NEVER IMPORTS torch. The engine lives only in
``.venv-engine-h3``; the app venv has none of it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import math
import os
from pathlib import Path
from typing import Callable

from PIL import Image

import h3_chain_math
import h3_lora_format
import h3_pih3_format
from api.errors import feature_unsupported, model_file_missing, model_incompatible
from api.models import (
    GenerateChainRequest,
    GenerateRequest,
    InpaintSpec,
    OutpaintSpec,
    VRAM16_MODE_DEFAULT_H3,
)
from config import AppConfig
from services import gpu_info, prompt_tokens, video_io
from services.engines.ltx.adapter import (
    GenerationOutcome,
    LTXRunner,
    ProgressCallback,
    _MockBackend,
    _RealBackend,
    resolve_seed,
)
from services.engines.ltx.request_rules import (
    FRAME_RATE_MAX,
    NUM_FRAMES_MAX,
    LatentAnchorLimits,
    ReferenceLimits,
    RequestRules,
    SamplingRange,
)
from services.lora_registry import ResolvedLora
from services.low_vram import safe_memory_cleanup

logger = logging.getLogger("h3.runner")

#: Model-management category -> the worker load-payload field it feeds. THE
#: SAME FOUR CATEGORY NAMES as both LTX families (the axes a user picks a file
#: on are a property of the product, and state.json is keyed by them); only the
#: payload fields are this worker's (engine_h3/worker.py ``_LOAD_FILE_FIELDS``).
SELECTION_FIELDS: dict[str, str] = {
    "transformer": "transformer_path",
    "text_encoder": "text_encoder_path",
    "video_vae": "video_vae_path",
    "audio": "audio_vae_path",
}

#: Fixed (non-selectable) descriptor assets: the Qwen3-VL tokenizer FOLDER.
#: A folder because the extra special tokens live only in
#: ``tokenizer_config.json`` (Docs/MINIMAX_H3_DESIGN.md §8 "tokenizer の渡し方"),
#: the same folder-asset form as 2.3's ``gemma_root``. ``_real_available``
#: checks it with ``.exists()``, which a folder satisfies.
REQUIRED_ASSETS: tuple[str, ...] = ("tokenizer_dir",)

#: Real / mock backend identifiers surfaced in metadata.json.
REAL_BACKEND_H3 = "minimax-h3"
MOCK_BACKEND_H3 = "mock-h3"

#: Worker load default for ``blocks_on_gpu`` (2.5's precedent, and the same
#: ``or`` rule: 0 in the setting means "unset"). ``GET /status``'s
#: ``block_swap_prefetch_available`` is computed app-side from the same setting.
DEFAULT_BLOCKS_ON_GPU = 8

# --------------------------------------------------------------------------- #
# numeric rules
# --------------------------------------------------------------------------- #

#: Frame grid: the video VAE's clip length 17 with 5 extra frames (``F = 17n +
#: 5``, ``T' = 5n + 2``; engine_h3/constants.py ``latent_frames``). ``n >= 1``:
#: F = 5 decodes poorly and is refused by the engine too (MIN_NUM_FRAMES = 22).
H3_FRAMES_STEP = 17
H3_FRAMES_OFFSET = 5
H3_FRAMES_MIN = 22
#: One DiT token = 32 px square (VAE 16 x patch 2).
H3_DIMENSION_MULTIPLE = 32
#: The model was trained at 24 fps only.
H3_FRAME_RATE = 24.0
#: The engine's own default (engine_h3/constants.py DEFAULT_STEPS); held once here,
#: agreement checked by test.
H3_DEFAULT_STEPS = 20
#: The largest 17n+5 count the schema ceiling allows (481 = 17*28+5).
H3_FRAMES_MAX = (NUM_FRAMES_MAX - H3_FRAMES_OFFSET) // H3_FRAMES_STEP * H3_FRAMES_STEP + H3_FRAMES_OFFSET

#: pi-H3 (``request.pi_h3``): each choice other than "off" -> the descriptor
#: ``assets`` key of its file (``models/MiniMaxH3/VAE/pi-H3/``, one file per
#: version and step count), ``pi_h3_<choice>_path`` for every choice of the
#: table ``h3_pih3_format.PI_H3_CHOICES`` (v1.0 and v1.5; Docs/MINIMAX_H3_DESIGN.md
#: 裁定 118 ②). Resolved like 2.3's PrunaVAED (``assets``, not a category: the
#: video VAE scan does not walk into the sub-folder).
PI_H3_ASSETS: dict[str, str] = {choice: f"pi_h3_{choice}_path" for choice in h3_pih3_format.PI_H3_CHOICES}

#: Sol-H3-VAE (``request.sol_vae``): the descriptor ``assets`` key of its file
#: (``models/MiniMaxH3/VAE/Sol/``). Resolved like pi-H3's, but never required:
#: a missing file is the engine's fallback to the stock video decoder
#: (``sol_vae_used="on->off"``), so nothing here checks that it exists.
SOL_VAE_ASSET = "sol_vae_path"

#: Spark-H3 (``request.spark_h3``): the mock backend's ``spark_h3_used``. The
#: mock runs no kernel (its ``/status`` reports ``spark_h3_available`` false),
#: so a Spark-H3 job finishes without it, as the real worker does where the
#: kit is unusable.
MOCK_SPARK_H3_USED = "on->off"


def sol_vae_path(config: AppConfig, descriptor) -> str:
    """The Sol-H3-VAE file's absolute path from ``descriptor``'s ``assets``
    (relative to ``model.models_dir``, as every descriptor path); ``""`` when
    there is no descriptor or it declares no such asset. Whether a file is
    there is not looked at here."""
    rel = descriptor.assets.get(SOL_VAE_ASSET) if descriptor is not None else None
    if not rel:
        return ""
    return str(config._abs((Path(config.model.models_dir) / rel).as_posix()))


def pi_h3_sampling(choice: str) -> dict[str, float]:
    """The sampling values a pi-H3 choice runs with: its step count and the
    two shifts. The numbers' source of truth is ``h3_pih3_format``
    (torch-free, shared with the worker); published per choice as
    ``constraints["pi_h3"]`` and written into the request by
    :func:`prefill_request`."""
    return {
        "num_inference_steps": int(h3_pih3_format.PI_H3_CHOICES[choice]),
        "shift_video": float(h3_pih3_format.PI_H3_SHIFT_VIDEO),
        "shift_audio": float(h3_pih3_format.PI_H3_SHIFT_AUDIO),
    }


def _choice_range(choices: tuple[int, ...], default: int) -> SamplingRange:
    """h3_chain_math's evenly spaced choices as a published range."""
    return SamplingRange(min=choices[0], max=choices[-1], step=choices[1] - choices[0], default=default)


#: This family's numeric rules (Docs/MINIMAX_H3_DESIGN.md §9). The sampling
#: defaults are the engine's own (engine_h3/constants.py: 20 Euler steps,
#: shifts 12 / 3 -- the official scheduler pair). They are copied here because
#: the server side does not import the ``engine_h3`` package (a boundary, not
#: an inability). The step default is held once in ``H3_DEFAULT_STEPS``, and
#: tests/test_engine_h3_adapter.py checks the copies agree with
#: engine_h3/constants.py.
REQUEST_RULES = RequestRules(
    frames_step=H3_FRAMES_STEP,
    frames_offset=H3_FRAMES_OFFSET,
    frames_min=H3_FRAMES_MIN,
    frames_max=H3_FRAMES_MAX,
    dimension_multiple=H3_DIMENSION_MULTIPLE,
    frame_rate_min=H3_FRAME_RATE,
    frame_rate_max=H3_FRAME_RATE,
    default_steps=H3_DEFAULT_STEPS,
    sampling={
        "num_inference_steps": SamplingRange(min=1, max=50, step=1, default=H3_DEFAULT_STEPS),
        "shift_video": SamplingRange(min=1, max=20, step=0.1, default=12),
        "shift_audio": SamplingRange(min=1, max=20, step=0.1, default=3),
    },
    # vram16_mode's None means "this family's default" (裁定 44: on for H3).
    flag_defaults={"vram16_mode": VRAM16_MODE_DEFAULT_H3},
    # A keyframe may sit on any frame 0..F-1 (the RoPE time coordinate is the
    # pixel frame, not bound to a latent frame). No keyframe strength: an
    # omitted one stays None (keyframe_strength_default left at None).
    keyframe_step=1,
    keyframe_offset=0,
    # Single-generate A2V (``request.source_audio.strength``): mask value
    # m = 1 - strength on every audio latent; 1.0 keeps the source audio as is.
    source_audio_strength=SamplingRange(min=0.0, max=1.0, step=0.05, default=0.5),
    # Ref2VA's limits, always published whatever weights are loaded; the counts
    # and slot ranges are also enforced (RequestRules.violation), the seconds
    # are not.
    reference=ReferenceLimits(
        max_images=9,
        max_videos=3,
        max_audios=3,
        max_total=12,
        video_total_sec=15.0,
        audio_total_sec=15.0,
        clip_min_sec=2.0,
    ),
    # The chain's overlap (裁定 84-3) and the input video's context, published
    # inside constraints["chain"]. The numbers' source of truth is h3_chain_math.
    chain_overlap_frames=h3_chain_math.H3_CHAIN_OVERLAP_FRAMES,
    chain_overlap_pixel_frames=_choice_range(
        h3_chain_math.H3_CHAIN_OVERLAP_CHOICES, h3_chain_math.H3_CHAIN_OVERLAP_FRAMES,
    ),
    chain_context_frames=_choice_range(
        h3_chain_math.H3_CHAIN_CONTEXT_CHOICES, h3_chain_math.H3_CHAIN_CONTEXT_FRAMES,
    ),
    # Retake's middle-audio Strength (``chain.retake.audio_strength``): mask
    # value 1 - s on the free middle's audio latents; 1.0 muxes the original
    # waveform back. Published as constraints["retake"]; an omitted value
    # becomes the default (validate_chain).
    retake_audio_strength=SamplingRange(min=0.0, max=1.0, step=0.05, default=0.5),
    # A chain clip's own A2V (``clips[i].source_audio.strength``, 台帳 §1-120):
    # mask value 1 - s on the clip's new audio rows (the chain always decodes).
    # Published as constraints["chain"]["source_audio"]: the operation panel's
    # signal to open the long audio's distribution.
    chain_source_audio_strength=SamplingRange(min=0.0, max=1.0, step=0.05, default=0.5),
    # The chain's latent anchor (``chain.latent_anchor``, 台帳 §1-308), published
    # as constraints["chain"]["latent_anchor"]: the operation panel shows its
    # accordion on it. Every number is h3_chain_math's (validate_chain checks
    # the same rule with h3_chain_math.latent_anchor_violation); the two
    # slider steps (0.1 and 1 %) are the screens' only.
    chain_latent_anchor=LatentAnchorLimits(
        strength=SamplingRange(
            min=0.0, max=1.0, step=0.1, default=h3_chain_math.LATENT_ANCHOR_DEFAULT_STRENGTH,
        ),
        cap_contrast_pct=SamplingRange(
            min=0, max=h3_chain_math.LATENT_ANCHOR_MAX_CAP_CONTRAST_PCT, step=1,
            default=h3_chain_math.LATENT_ANCHOR_DEFAULT_CAP_CONTRAST_PCT,
        ),
        cap_color_pct=SamplingRange(
            min=0, max=h3_chain_math.LATENT_ANCHOR_MAX_CAP_COLOR_PCT, step=1,
            default=h3_chain_math.LATENT_ANCHOR_DEFAULT_CAP_COLOR_PCT,
        ),
        ramp_min=h3_chain_math.LATENT_ANCHOR_RAMP_MIN_FRAME,
        ramp_default=h3_chain_math.LATENT_ANCHOR_DEFAULT_RAMP_END_FRAME,
        ramp_max_margin=h3_chain_math.H3_CHAIN_OVERLAP_FRAMES,
        window_step=h3_chain_math.LATENT_ANCHOR_WINDOW_STEP,
        window_min_frames=h3_chain_math.LATENT_ANCHOR_WINDOW_MIN_FRAMES,
        window_fixed_below=h3_chain_math.LATENT_ANCHOR_WINDOW_FIXED_BELOW,
        formula_version=h3_chain_math.LATENT_ANCHOR_FORMULA_VERSION,
    ),
    # Outpainting (台帳 §1-125), published together as constraints["outpaint"];
    # an omitted value becomes the default (validate_request). The source
    # audio's Strength has Retake's meaning (mask value 1 - s on the source's
    # audio latents; 1.0 muxes the original waveform). The feather reuses the
    # schema's ``blend_dilation_stage1`` (0..15) as a step count, turned into
    # pixels by :func:`_feather_px`; the default 1 is the 2026-11-10
    # gate's (Docs/VERIFICATION_LOG.md §205).
    outpaint_audio_strength=SamplingRange(min=0.0, max=1.0, step=0.05, default=0.5),
    outpaint_blend_dilation=SamplingRange(min=0, max=15, step=1, default=1),
    # Inpainting (台帳 §1-124), published together as constraints["inpaint"]
    # by the same rule and with the same values as Outpainting's pair: the
    # source audio's Strength (mask value 1 - s) and the feather
    # (``inpaint.blend_dilation_stage1`` as a step count, :func:`_feather_px`).
    inpaint_audio_strength=SamplingRange(min=0.0, max=1.0, step=0.05, default=0.5),
    inpaint_blend_dilation=SamplingRange(min=0, max=15, step=1, default=1),
    # pi-H3's sampling values per choice, published as constraints["pi_h3"]
    # so the screens hold no number of their own (:func:`pi_h3_sampling`).
    pi_h3={choice: pi_h3_sampling(choice) for choice in PI_H3_ASSETS},
)
assert H3_FRAME_RATE <= FRAME_RATE_MAX  # the schema ceiling must admit it

#: The seven special tokens the H3 text encoder adds to the Qwen3-VL
#: tokenizer.json, in id order (151669..). A copy of
#: ``engine_h3/text_encoder.py``'s ``EXTRA_SPECIAL_TOKENS`` (the server does not
#: import ``engine_h3``); tests/test_prompt_tokens.py checks it.
EXTRA_SPECIAL_TOKENS: tuple[str, ...] = (
    "<d>", "</d>", "<|cutoff|>", "<|lyrics_start|>", "<|lyrics_end|>", "<|caption_start|>", "<|caption_end|>",
)


def count_prompt_tokens(
    texts: list[str],
    *,
    assets: Callable[[str], Path],
    text_encoder: Callable[[], Path],
) -> list[int]:
    """Token count of each prompt as the H3 text encoder sees it.

    The Qwen3-VL tokenizer (``assets.tokenizer_dir``) plus
    :data:`EXTRA_SPECIAL_TOKENS`, no special tokens added and no stripping
    (an empty prompt is 0). The text only: an I2V image's tokens are not
    counted, and there is no confirmed limit (``prompt_token_limit`` stays
    ``None``). ``text_encoder`` is unused. Dispatched by
    ``services.engines.count_prompt_tokens``.
    """
    tokenizer = prompt_tokens.tokenizer_file(
        assets("tokenizer_dir") / "tokenizer.json", EXTRA_SPECIAL_TOKENS
    )
    return [len(e.ids) for e in tokenizer.encode_batch(list(texts), add_special_tokens=False)]

# --------------------------------------------------------------------------- #
# feature scope (the four-way classification of GenerateRequest's fields)
# --------------------------------------------------------------------------- #


def _keyframe_strength(r: GenerateRequest) -> bool:
    """A conditioning image sets a strength (H3 has none; omitted = ``None``)."""
    return any(ci.strength is not None for ci in r.conditioning_images)


#: The 422 half: ``(field, feature, is_non_default)``, first offender wins. Every
#: predicate tests "differs from the default" (for ``strength`` the default is
#: ``None``: the operation panel omits it when the family has none, and any
#: value is refused; ``nag_enabled`` is refused only with ``neg_method`` other
#: than ``"vsf"``), so a plain T2V / keyframe I2V request passes.
#:
#: ``conditioning_images`` and ``nag_enabled`` each appear ONCE here and are
#: also HONOURED: the keyframes (any frame, up to the schema's count cap) and
#: the VSF negative prompt are what this engine does with them, and these rows
#: refuse what it cannot (a strength; the NAG method). The audit test allows
#: exactly these overlaps.
REJECT_TABLE: tuple[tuple[str, str, Callable[[GenerateRequest], bool]], ...] = (
    ("reference_video_id", "reference_video", lambda r: r.reference_video_id is not None),
    ("nag_enabled", "nag", lambda r: r.nag_enabled and r.neg_method != "vsf"),
    ("pipeline", "two_stage_hq", lambda r: r.pipeline != "distilled"),
    ("guidance_scale", "guidance_scale", lambda r: r.guidance_scale != 1.0),
    ("alpha_gen", "alpha_gen", lambda r: r.alpha_gen is not None),
    ("vae_mode", "prune_vaed", lambda r: r.vae_mode != "default"),
    ("keep_resident_embeddings", "keep_resident_embeddings", lambda r: r.keep_resident_embeddings),
    ("conditioning_images", "keyframe_strength", _keyframe_strength),
)

#: The ignore-and-log half: a concept this engine does not have. Logged only
#: when the request sets a non-default value (2.5's discipline).
IGNORED_FIELDS: dict[str, str] = {
    "fused_gguf_dequant_kernel": "MiniMax H3 has no GGUF weights to dequantize",
}

#: Fields this engine ACTS ON: plain ``request.<field>`` reads in
#: :meth:`_RealBackendH3.generate`, except ``crop_output`` (the app-side ffmpeg
#: centre-crop of the finished mp4, as on LTX) and ``embed_mp4_metadata`` (the
#: app-side recipe embed, ``PipelineManager._embed_recipe``).
HONOURED_FIELDS: frozenset[str] = frozenset(
    {
        "prompt",
        "seed",
        "width",
        "height",
        "num_frames",
        "frame_rate",
        "num_inference_steps",
        "shift_video",
        "shift_audio",
        "conditioning_images",
        "loras",
        "keep_resident",
        "attention_backend",
        "block_swap_prefetch",
        "vram16_mode",
        # Single-generate A2V: the uploaded audio's path + strength reach the
        # worker as the ``source_audio`` payload key.
        "source_audio",
        # Ref2VA: the uploads' paths + kind / slot / max_sec reach the worker
        # as the ``references`` payload key.
        "references",
        # Outpainting (台帳 §1-125): the app-cut source's path, the four pads,
        # the audio Strength and the feather in pixels reach the worker as the
        # ``outpaint`` payload key (:func:`validate_request` holds the shape).
        "outpaint",
        # Inpainting (台帳 §1-124): the app-cut source's and mask's paths, the
        # audio Strength and the feather in pixels reach the worker as the
        # ``inpaint`` payload key (:func:`validate_request` holds the shape).
        "inpaint",
        # The VSF negative prompt: the ``nag`` payload key ({negative_prompt,
        # method, vsf_scale}); the NAG method is refused above.
        "nag_enabled",
        "negative_prompt",
        "neg_method",
        "vsf_scale",
        # pi-H3 (the low-step delta + DWD): the choice's step count and the
        # file's path (and, for v1.5, the choice) reach the worker as the
        # ``pi_h3`` payload key, only when it is not "off"
        # (:func:`prefill_request` holds the steps / shifts,
        # :func:`preflight_request` the file).
        "pi_h3",
        # Sol-H3-VAE (the distilled video decoder): the asset's path reaches
        # the worker as the ``sol_vae`` payload key, only when it is true
        # (:func:`prefill_request` refuses it with pi_h3).
        "sol_vae",
        # Spark-H3 (the sparse attention): the ratio and the full steps reach
        # the worker as the ``spark_h3`` payload key, only when it is true.
        "spark_h3",
        "spark_h3_topk_ratio",
        "spark_h3_full_steps",
        # keep_reference_latents: the worker's ``keep_reference_latents`` payload
        # key (the bool ``True``), only when it is true.
        "keep_reference_latents",
        # keep_text_conditioning: the worker's ``keep_text_conditioning`` payload
        # key (the bool ``True``), only when it is true.
        "keep_text_conditioning",
        # te_combined_read: the worker's ``te_combined_read`` payload key (the
        # bool ``True``), only when it is true.
        "te_combined_read",
        "crop_output",
        "embed_mp4_metadata",
        # Dynamic Prompts: app-side preprocessing before validation / runner dispatch.
        "dynamic_prompts_enabled",
        "dynamic_prompts_link_seed",
        "dynamic_prompts_write_template",
    }
)

#: ``field -> the field that governs it``: sub-parameters inert unless their
#: governor is non-default, and every governor here is in the reject table
#: above (``nag_enabled`` only for the NAG method: the NAG strengths are inert
#: under VSF). The two
#: IC-LoRA strengths are the REFERENCE VIDEO's (what they scale), so
#: ``reference_video_id`` governs them: sent with ``loras`` alone they are
#: inert here.
GOVERNED_FIELDS: dict[str, str] = {
    "nag_scale": "nag_enabled",
    "nag_tau": "nag_enabled",
    "nag_alpha": "nag_enabled",
    "conditioning_attention_strength": "reference_video_id",
    "reference_video_strength": "reference_video_id",
}

# --------------------------------------------------------------------------- #
# chain feature scope (the four-way classification of GenerateChainRequest)
# --------------------------------------------------------------------------- #
#
# The chain runs T2V, V2V (an input video's tail is clip 0's fixed
# head) and i2v (a clip's own key frames) clips (裁定 84; 台帳 §1-121), and a
# one-clip Retake (an input window's 22-frame head and tail are fixed; 台帳
# §1-123); the end source and the top-level audio source are refused (a
# clip's own ``source_audio`` rides in ``clips``), and so is a key
# frame's strength (H3 has none; a clip's own references, 裁定 87, ride inside
# ``clips``). The latent anchor (台帳 §1-308) corrects the later clips' colour
# creep on a chain of 2+ clips, V2V included (裁定 120), without a retake or
# pi-H3 (those conflicts are :func:`validate_chain`'s 422). The same four tables as the LTX 2.5 adapter's chain tables, held
# against ``GenerateChainRequest.model_fields`` by tests/test_engine_h3_adapter.py.


#: The 422 half: ``(field, feature, is_non_default)``, first offender wins, the
#: same "differs from the default" discipline as :data:`REJECT_TABLE`.
#: ``nag_enabled`` is refused only with ``neg_method`` other than "vsf" (the
#: single path's row): the VSF negative prompt rides the chain too, so it is
#: also HONOURED.
#: ``clips`` is also HONOURED (the prompts, lengths, per-clip key frames,
#: per-clip references and per-clip source audio): the audit allows exactly these two overlaps, as it
#: allows ``conditioning_images`` and ``nag_enabled`` on the single path.
#: Its ``clips`` row here refuses only a key frame's ``strength`` (the single
#: path's ``keyframe_strength``, same sentence), last so every other feature
#: is named first.
CHAIN_REJECT_TABLE: tuple[tuple[str, str, Callable[[GenerateChainRequest], bool]], ...] = (
    ("source_audio", "a2v", lambda r: r.source_audio is not None),
    ("end_source", "end_source", lambda r: r.end_source is not None),
    ("reference_video_id", "reference_video", lambda r: r.reference_video_id is not None),
    ("nag_enabled", "nag", lambda r: r.nag_enabled and r.neg_method != "vsf"),
    ("pipeline", "two_stage_hq", lambda r: r.pipeline != "distilled"),
    ("guidance_scale", "guidance_scale", lambda r: r.guidance_scale != 1.0),
    ("vae_mode", "prune_vaed", lambda r: r.vae_mode != "default"),
    ("keep_resident_embeddings", "keep_resident_embeddings", lambda r: r.keep_resident_embeddings),
    (
        "clips",
        "keyframe_strength",
        lambda r: any(ci.strength is not None for c in r.clips for ci in c.conditioning_images),
    ),
)

#: The ignore-and-log half: ignored, not refused, because their schema defaults
#: are LTX's values and an omitted field cannot be told from an explicit default.
CHAIN_IGNORED_FIELDS: dict[str, str] = {
    "overlap_frames": "MiniMax H3's chain overlap is overlap_pixel_frames",
    "overlap_strength": "MiniMax H3's chain fixes the overlap at strength 1.0",
    "stage2_window": "MiniMax H3's chain has no Stage 2",
    "chunked_upsample": "MiniMax H3's chain has no Stage-2 upsample",
    "fused_gguf_dequant_kernel": "MiniMax H3 has no GGUF weights to dequantize",
}

#: Fields the chain ACTS ON: ``chain.<field>`` reads in
#: :meth:`_RealBackendH3.generate_chain` (``prompt`` and ``clips`` become the
#: per-clip ``{prompt, num_frames[, images][, references]}`` list, ``prompt``
#: alone also the top-level ``prompt``; ``source_video`` becomes the top-level
#: ``source`` with the app-cut tail's path; ``overlap_pixel_frames`` becomes the
#: top-level ``overlap_frames``; ``retake`` becomes the top-level
#: ``retake`` with the app-cut window's path and the audio Strength;
#: ``loras`` arrive resolved as ``lora_paths``; ``nag_enabled`` /
#: ``negative_prompt`` / ``neg_method`` / ``vsf_scale`` become the top-level
#: ``nag`` key, only with ``nag_enabled``), except
#: ``crop_output`` (the app-side centre-crop) and ``embed_mp4_metadata`` (the
#: app-side recipe embed). ``clips`` also carries each clip's own
#: ``source_audio`` (a clip's A2V, 台帳 §1-120): it becomes that clip's
#: ``source_audio`` ``{path, strength, offset_frames}``; the top-level
#: ``source_audio`` stays refused (``a2v`` above). ``latent_anchor`` becomes
#: the top-level ``latent_anchor`` with the six settings
#: :func:`validate_chain` resolved (台帳 §1-308).
CHAIN_HONOURED_FIELDS: frozenset[str] = frozenset(
    {
        "prompt",
        "clips",
        "overlap_pixel_frames",
        "source_video",
        "retake",
        "seed",
        "width",
        "height",
        "frame_rate",
        "num_inference_steps",
        "shift_video",
        "shift_audio",
        "loras",
        "keep_resident",
        "attention_backend",
        "block_swap_prefetch",
        "vram16_mode",
        # The VSF negative prompt: the ``nag`` payload key ({negative_prompt,
        # method, vsf_scale}); the NAG method is refused above.
        "nag_enabled",
        "negative_prompt",
        "neg_method",
        "vsf_scale",
        # pi-H3: the single path's ``pi_h3`` payload key ({steps, path[, choice]}), only
        # when it is not "off" (validate_chain fills the steps / shifts).
        "pi_h3",
        # Sol-H3-VAE: the single path's ``sol_vae`` payload key ({path}), only
        # when it is true.
        "sol_vae",
        # Spark-H3: the single path's ``spark_h3`` payload key ({topk_ratio,
        # full_steps}), only when it is true.
        "spark_h3",
        "spark_h3_topk_ratio",
        "spark_h3_full_steps",
        # keep_reference_latents: the single path's payload key (``True``),
        # only when it is true.
        "keep_reference_latents",
        # keep_text_conditioning: the worker's ``keep_text_conditioning`` payload
        # key (the bool ``True``), only when it is true.
        "keep_text_conditioning",
        # te_combined_read: the single path's payload key (``True``), only when
        # it is true.
        "te_combined_read",
        # latent_anchor (台帳 §1-308): the chain-only ``latent_anchor`` payload
        # key (the six settings, :func:`validate_chain` resolves them), only
        # when the field is set.
        "latent_anchor",
        "crop_output",
        "embed_mp4_metadata",
        # Dynamic Prompts: app-side preprocessing before validation / runner dispatch.
        "dynamic_prompts_enabled",
        "dynamic_prompts_link_seed",
        "dynamic_prompts_write_template",
    }
)

#: ``field -> the field that governs it``: the single path's five, each inert
#: unless its governor is non-default, and every governor here is in
#: :data:`CHAIN_REJECT_TABLE` (``nag_enabled`` only for the NAG method: the
#: NAG strengths are inert under VSF).
CHAIN_GOVERNED_FIELDS: dict[str, str] = {
    "nag_scale": "nag_enabled",
    "nag_tau": "nag_enabled",
    "nag_alpha": "nag_enabled",
    "conditioning_attention_strength": "reference_video_id",
    "reference_video_strength": "reference_video_id",
}

#: Everything GET /models publishes as this engine's ``unsupported_features``:
#: the feature names of both reject tables (single, then the chain's new
#: ones: ``a2v``, ``end_source``),
#: plus ``fused_gguf_dequant_kernel`` and ``lora_audio_strength``. Derived, so a
#: refused feature is always published. Alpha Gen closes; the Edit
#: tab stays open with Retake (裁定 34, updated 2026-11-08), Outpainting
#: (台帳 §1-125: its row left the reject table, so ``outpaint`` is no longer
#: published; the operation panel's H3 form opens on ``constraints.outpaint``)
#: and Inpainting (台帳 §1-124: likewise, ``inpaint`` is no longer published;
#: the H3 form opens on ``constraints.inpaint``)
#: alive. ``a2v`` stays listed, but the operation panel reopens the Chained
#: audio panel and Batch A2V on H3 from ``constraints.chain.source_audio`` /
#: ``constraints.source_audio`` (spec §6.2b (f)).
#: ``fused_gguf_dequant_kernel`` is the one name here the server does NOT
#: refuse: it stays in :data:`IGNORED_FIELDS` (MiniMax H3 has no GGUF weights,
#: so a saved OFF must keep passing rather than 422), and is published only
#: so the UIs hide a control that can do nothing on this engine (台帳 §1-100).
#: ``lora_audio_strength`` is not refused either: H3 has no separate audio
#: strength for a LoRA, and ``services.engines.validate_for_family`` writes
#: every ``LoraSpec.audio_strength`` back to ``None`` (台帳 §1-104 裁定 4).
#: Nothing else — a name for a control that works here would close it.
UNSUPPORTED_FEATURES: tuple[str, ...] = tuple(
    dict.fromkeys(
        [feature for _field, feature, _pred in REJECT_TABLE]
        + [feature for _field, feature, _pred in CHAIN_REJECT_TABLE]
    )
) + ("fused_gguf_dequant_kernel", "lora_audio_strength")


def _h3_lora_verdict(header: dict) -> tuple[bool, str | None]:
    """GET /loras' "supported" for one file, from its safetensors header alone
    (``h3_lora_format.map_lora_keys``: the same key mapping the engine uses).
    Display only: an unsupported file still runs (裁定 2)."""
    tensors = {
        name: spec for name, spec in header.items()
        if name != "__metadata__" and isinstance(spec, dict)
    }
    keymap = h3_lora_format.map_lora_keys(
        tensors,
        shapes={
            name: spec["shape"] if isinstance(spec.get("shape"), list) else ()
            for name, spec in tensors.items()
        },
        dtypes={name: str(spec.get("dtype")) for name, spec in tensors.items()},
    )
    return keymap.supported, keymap.reason


#: The family's LoRA format judge (``services.engines.lora_verdict``).
LORA_VERDICT = _h3_lora_verdict


def _refusal_detail(field: str, feature: str) -> str:
    if feature == "keyframe_strength":
        return "MiniMax H3 にはキーフレームの強度がありません（strength は指定しないでください）。"
    if feature == "nag":
        return "MiniMax H3 のネガティブプロンプトは VSF 方式だけです（neg_method を \"vsf\" にしてください）。"
    return (
        f"MiniMax H3 は {feature} に対応していません"
        f"（リクエストの {field} が既定値ではありません）。"
    )


def reject_unsupported(request: GenerateRequest) -> None:
    """422 the first out-of-scope field of ``request`` (first offender wins)."""
    for field, feature, is_non_default in REJECT_TABLE:
        if is_non_default(request):
            raise feature_unsupported(feature, detail=_refusal_detail(field, feature))


def _chain_refusal_detail(field: str, feature: str) -> str:
    if feature in ("keyframe_strength", "nag"):
        # The single path's sentences: the same fact, the same words.
        return _refusal_detail(field, feature)
    return (
        f"MiniMax H3 の連結生成（Chained）は {feature} に対応していません"
        f"（リクエストの {field} が既定値ではありません）。"
    )


def reject_chain(request: GenerateChainRequest) -> None:
    """422 the first out-of-scope field of a chain ``request`` (first offender wins)."""
    for field, feature, is_non_default in CHAIN_REJECT_TABLE:
        if is_non_default(request):
            raise feature_unsupported(feature, detail=_chain_refusal_detail(field, feature))


class _ClipView:
    """One clip of a chain as :meth:`RequestRules.violation` reads a request:
    the chain's shared fields plus this clip's ``num_frames`` and its own
    ``references`` (empty for the request-wide check). A copy of only the
    fields ``violation`` reads; add one here if the rules ever read another."""

    def __init__(
        self, chain: GenerateChainRequest, num_frames: int, references: list | None = None
    ) -> None:
        self.width = chain.width
        self.height = chain.height
        self.num_frames = num_frames
        self.frame_rate = chain.frame_rate
        self.num_inference_steps = chain.num_inference_steps
        self.shift_video = chain.shift_video
        self.shift_audio = chain.shift_audio
        self.references: list = list(references) if references else []


def validate_chain(request: GenerateChainRequest) -> None:
    """This family's numeric rules for a chain; raises ``ValueError``. Writes the
    defaults back (steps when omitted per ``model_fields_set``, shifts, VRAM 16GB
    mode; with ``pi_h3`` the choice's steps / shifts first, :func:`prefill_request`),
    checks the request-wide fields once, then each clip's ``num_frames``
    and ``references`` counts / slots (``clips[i]: ``), then writes 22 back
    over an omitted ``overlap_pixel_frames`` (O) and an omitted
    ``context_frames`` (C) of the input video, then a retake's
    ``head_px`` / ``tail_px`` (22 written back when omitted; any other explicit
    value refused), ``regenerate_audio`` (false refused) and
    ``audio_strength`` (the published default written back when omitted), then
    the timeline (:func:`_chain_layout`: O and C among their choices, each clip
    long enough for its fixed head; a retake is exactly one clip of at least 73,
    with O 22), then snaps each clip's key frames as the single path does
    (``clips[i]: ``; from clip 1 on, the fixed head's O frames take none: a
    position inside them moves to O), then the latent anchor
    (:func:`_validate_latent_anchor`: its conflicts and ranges, its defaults
    written back).
    """
    if "num_inference_steps" not in request.model_fields_set:
        request.num_inference_steps = None
    # pi-H3's step count and shifts, after an unsent step count became None
    # and before the family defaults (the single path's order): an omitted
    # value becomes the choice's, an explicit other one is refused.
    prefill_request(request)
    REQUEST_RULES.fill_defaults(request)
    # The request-wide fields, checked once with a frame count on the grid, so
    # only they can fire and the message is the single path's.
    message = REQUEST_RULES.violation(_ClipView(request, REQUEST_RULES.frames_min))
    if message is not None:
        raise ValueError(message)
    # Each clip: with the request-wide fields already good, only its
    # num_frames and its own references (counts / slots) can fire here.
    for i, clip in enumerate(request.clips):
        message = REQUEST_RULES.violation(
            _ClipView(request, clip.num_frames, references=clip.references)
        )
        if message is not None:
            raise ValueError(f"clips[{i}]: {message}")
    if request.retake is not None:
        if not request.clip_prompt(0):
            raise ValueError("prompt must not be empty on MiniMax H3")
    else:
        for i in range(len(request.clips)):
            if not request.clip_prompt(i):
                if not request.prompt.strip():
                    raise ValueError("prompt must not be empty on MiniMax H3")
                raise ValueError(f"clips[{i}]: prompt must not be empty on MiniMax H3")
    # The overlap and the input video's context: omitted means 22 (written back,
    # so the app's tail cut and preflight run on it; the schema's own context
    # default is LTX's). _chain_layout refuses a value that is not a choice.
    if request.overlap_pixel_frames is None:
        request.overlap_pixel_frames = h3_chain_math.H3_CHAIN_OVERLAP_FRAMES
    source = request.source_video
    if source is not None and "context_frames" not in source.model_fields_set:
        source.context_frames = h3_chain_math.H3_CHAIN_CONTEXT_FRAMES
    # A retake's glue bands are fixed at 22 frames (omitted -> 22 written back,
    # explicit other -> refused). Its audio is the
    # middle's Strength, not regenerate_audio: an omitted Strength becomes the
    # published default.
    retake = request.retake
    if retake is not None:
        overlap = h3_chain_math.H3_CHAIN_OVERLAP_FRAMES
        for name in ("head_px", "tail_px"):
            if name not in retake.model_fields_set:
                setattr(retake, name, overlap)
            elif getattr(retake, name) != overlap:
                raise ValueError(
                    f"retake.{name} must be 22 on MiniMax H3; send 22 or omit it"
                )
        if not retake.regenerate_audio:
            raise ValueError(
                "retake.regenerate_audio=false is not accepted by MiniMax H3; "
                "use retake.audio_strength=1.0 to keep the original audio"
            )
        if retake.audio_strength is None:
            retake.audio_strength = REQUEST_RULES.retake_audio_strength.default
    _chain_layout(request)
    # After the layout: O is a number by now, and every clip from 1 on is longer
    # than its O-frame head, so O is always a frame of the clip.
    for i, clip in enumerate(request.clips):
        message = REQUEST_RULES.normalize_keyframes(
            clip.conditioning_images, clip.num_frames, where=f"clips[{i}]: ",
            lower=request.overlap_pixel_frames if i else 0,
        )
        if message is not None:
            raise ValueError(message)
    _validate_latent_anchor(request)
    for spec in request.loras:
        spec.audio_strength = None


def _chain_layout(request: GenerateChainRequest) -> h3_chain_math.H3ChainLayout:
    """The chain's geometry (``h3_chain_math``), after :func:`validate_chain`
    wrote the overlap and the context back; raises ``ValueError``."""
    source = request.source_video
    return h3_chain_math.compute_h3_chain_layout(
        [clip.num_frames for clip in request.clips],
        source_video=source is not None,
        retake=request.retake is not None,
        overlap_frames=request.overlap_pixel_frames,
        source_context_frames=(
            h3_chain_math.H3_CHAIN_CONTEXT_FRAMES if source is None else source.context_frames
        ),
    )


def _latent_anchor_settings(request: GenerateChainRequest) -> dict:
    """``request.latent_anchor``'s six settings with each None replaced by its
    default (``h3_chain_math.resolve_latent_anchor_defaults``, in
    ``LATENT_ANCHOR_FIELDS`` order); after :func:`validate_chain` they are the
    request's own values. ``request.latent_anchor`` must be set."""
    anchor = request.latent_anchor
    return h3_chain_math.resolve_latent_anchor_defaults(
        [clip.num_frames for clip in request.clips],
        overlap_frames=request.overlap_pixel_frames,
        **{name: getattr(anchor, name) for name in h3_chain_math.LATENT_ANCHOR_FIELDS},
    )


def _latent_anchor_typed(settings: dict) -> dict:
    """The settings as the worker reads them: ``strength`` a float, the rest ints."""
    return {name: float(v) if name == "strength" else int(v) for name, v in settings.items()}


def _validate_latent_anchor(request: GenerateChainRequest) -> None:
    """The latent anchor (台帳 §1-308); raises ``ValueError``. None = off,
    nothing to check.

    The defaults first (:func:`_latent_anchor_settings`), then
    ``h3_chain_math.latent_anchor_violation`` (the engine's ``_check_spec``
    runs it again): a retake, pi-H3 (any choice other than "off") and a
    single clip, in that order, then the ranges (the ramp's
    ``[O + 1, max(O + 1, F - O)]``; the window's 17-frame grid and 51-frame least
    length, ``[1, F1]`` alone when clip 0 is under 56 frames, its end past an
    input video's context; the caps). Its English message is the 422's. On
    success every value is written back into ``request.latent_anchor``, so
    ``metadata.request`` records what was used.
    """
    anchor = request.latent_anchor
    if anchor is None:
        return
    settings = _latent_anchor_settings(request)
    message = h3_chain_math.latent_anchor_violation(
        [clip.num_frames for clip in request.clips],
        settings,
        retake=request.retake is not None,
        pi_h3=request.pi_h3 != "off",
        overlap_frames=request.overlap_pixel_frames,
        source_context_frames=None if request.source_video is None else request.source_video.context_frames,
    )
    if message is not None:
        raise ValueError(message)
    for name, value in settings.items():
        setattr(anchor, name, value)


def validate_request(request: GenerateRequest) -> None:
    """This family's rules for a single request's ``outpaint`` (台帳 §1-125)
    and ``inpaint`` (台帳 §1-124, :func:`_validate_inpaint`); raises
    ``ValueError``. Called by ``services.engines.validate_for_family``
    after the numeric rules, so it never sees a chain clip (``_ClipView``).

    The ``inpaint`` half runs first; after it, nothing to do without
    ``outpaint``. With it: the source must come as
    ``outpaint.source_video_id`` (an LTX-shaped ``reference_video_id`` was
    already refused as ``reference_video`` by :func:`reject_unsupported`; this
    is the backstop); ``source_audio`` (A2V) and ``references`` (Ref2VA) are
    refused (the source video already decides the picture and the sound; the
    schema refuses ``conditioning_images``); an EXPLICIT
    ``freeze_source_audio`` is refused, true or false (``model_fields_set``:
    the Strength says it, and either value would mean something other than
    the default 0.5); an omitted ``blend_dilation_stage1`` / ``audio_strength``
    becomes the published default (``constraints.outpaint``); a
    ``blend_dilation_stage2`` other than the schema default is ignored with one
    log line (H3 has one stage; a nested field, so :func:`_log_ignored` cannot
    name it).
    """
    if not request.prompt.strip():
        raise ValueError("prompt must not be empty on MiniMax H3")
    _validate_inpaint(request)
    op = request.outpaint
    if op is None:
        return
    if op.source_video_id is None:
        raise ValueError(
            "outpaint.source_video_id is required on MiniMax H3 "
            "(send the source video there, not as reference_video_id)"
        )
    if request.source_audio is not None:
        raise ValueError(
            "outpaint and source_audio are mutually exclusive on MiniMax H3 "
            "(the source video already fixes the audio)"
        )
    if request.references:
        raise ValueError(
            "outpaint and references are mutually exclusive on MiniMax H3 "
            "(the source video already fixes the frame content)"
        )
    if "freeze_source_audio" in op.model_fields_set:
        raise ValueError(
            "outpaint.freeze_source_audio is not accepted by MiniMax H3; "
            "use outpaint.audio_strength (1.0 keeps the original audio, 0 generates it)"
        )
    if "blend_dilation_stage1" not in op.model_fields_set:
        op.blend_dilation_stage1 = int(REQUEST_RULES.outpaint_blend_dilation.default)
    if op.audio_strength is None:
        op.audio_strength = float(REQUEST_RULES.outpaint_audio_strength.default)
    stage2_default = OutpaintSpec.model_fields["blend_dilation_stage2"].default
    if op.blend_dilation_stage2 != stage2_default:
        logger.info(
            "MiniMax H3 ignores outpaint.blend_dilation_stage2=%r (MiniMax H3's "
            "Outpainting has one stage; the feather is blend_dilation_stage1)",
            op.blend_dilation_stage2,
        )


def _validate_inpaint(request: GenerateRequest) -> None:
    """:func:`validate_request`'s ``inpaint`` half (台帳 §1-124), in the
    Outpainting half's shape.

    Nothing to do without ``inpaint``. With it: the source must come as
    ``inpaint.source_video_id`` (an LTX-shaped ``reference_video_id`` was
    already refused as ``reference_video`` by :func:`reject_unsupported`; this
    is the backstop behind the API's validator); ``source_audio`` (A2V),
    ``references`` / ``reference_video_id``, ``outpaint`` and
    ``conditioning_images`` are refused (the source video already decides the
    picture and the sound); an omitted ``blend_dilation_stage1`` /
    ``audio_strength`` becomes the published default (``constraints.inpaint``;
    the schema's own stage-1 default 5 is LTX's); a ``blend_dilation_stage2``
    other than the schema default is ignored with one log line (H3 has one
    stage). ``window_start_sec`` passes through: the app cuts the window with
    it.
    """
    ipx = request.inpaint
    if ipx is None:
        return
    if ipx.source_video_id is None:
        raise ValueError(
            "inpaint.source_video_id is required on MiniMax H3 "
            "(send the source video there, not as reference_video_id)"
        )
    if request.source_audio is not None:
        raise ValueError(
            "inpaint and source_audio are mutually exclusive on MiniMax H3 "
            "(the source video already fixes the audio)"
        )
    if request.references or request.reference_video_id is not None:
        raise ValueError(
            "inpaint and references are mutually exclusive on MiniMax H3 "
            "(the source video already fixes the frame content)"
        )
    if request.outpaint is not None:
        raise ValueError("inpaint and outpaint are mutually exclusive on MiniMax H3")
    if request.conditioning_images:
        raise ValueError(
            "inpaint and conditioning_images are mutually exclusive on MiniMax H3 "
            "(the source video already fixes the frame content)"
        )
    if "blend_dilation_stage1" not in ipx.model_fields_set:
        ipx.blend_dilation_stage1 = int(REQUEST_RULES.inpaint_blend_dilation.default)
    if ipx.audio_strength is None:
        ipx.audio_strength = float(REQUEST_RULES.inpaint_audio_strength.default)
    stage2_default = InpaintSpec.model_fields["blend_dilation_stage2"].default
    if ipx.blend_dilation_stage2 != stage2_default:
        logger.info(
            "MiniMax H3 ignores inpaint.blend_dilation_stage2=%r (MiniMax H3's "
            "Inpainting has one stage; the feather is blend_dilation_stage1)",
            ipx.blend_dilation_stage2,
        )


def prefill_request(request: GenerateRequest) -> None:
    """pi-H3's step count and shifts, before the family defaults; raises
    ``ValueError``. Called by ``services.engines.validate_for_family`` ahead of
    ``REQUEST_RULES.fill_defaults``, so an omitted value becomes the choice's
    (:func:`pi_h3_sampling`) and not the plain default.

    Nothing to do with ``pi_h3="off"``. With a choice: each of
    ``num_inference_steps`` / ``shift_video`` / ``shift_audio`` left ``None``
    (omitted) is written with the choice's value; an explicit value that
    differs from it is refused, the message naming the field, the value sent,
    the choice and the choice's value.

    First, for every request: ``pi_h3`` other than "off" together with
    ``sol_vae`` true is refused (one decoder per job).
    """
    choice = request.pi_h3
    if choice != "off" and request.sol_vae:
        raise ValueError(f'pi_h3="{choice}" と sol_vae=true は同時に指定できません。')
    if choice == "off":
        return
    for name, value in pi_h3_sampling(choice).items():
        given = getattr(request, name)
        if given is None:
            setattr(request, name, int(value) if name == "num_inference_steps" else float(value))
        elif given != value:
            raise ValueError(
                f"{name}={given:g} differs from the value pi_h3=\"{choice}\" "
                f"uses ({name}={value:g})"
            )


#: How many of the pi-H3 / transformer match findings a refusal lists; the
#: rest is counted.
_PI_H3_FINDINGS_SHOWN = 5


def preflight_request(
    request: GenerateRequest | GenerateChainRequest,
    *,
    assets: Callable[[str], Path],
    transformer: Callable[[], Path | None],
) -> None:
    """pi-H3's file, checked before a job exists (``services.engines.preflight_request``,
    from api/generate.py and api/generate_chain.py: a single request or a
    chain — Chained, V2V, Retake — read through ``pi_h3`` only); raises 422.

    Nothing to do with ``pi_h3="off"``. With a choice: the descriptor's
    asset for it (:data:`PI_H3_ASSETS`) must be declared and be a file
    (``MODEL_FILE_MISSING``), and ``h3_pih3_format.model_problems`` against
    the selected transformer (``transformer()``: the file the pipeline holds
    or will load) must find nothing (``MODEL_INCOMPATIBLE``, the findings
    listed). A transformer that does not resolve (``None``) is not compared
    here; the engine compares again before it reads a weight. No fallback to
    the stock video VAE, and no Turbo-merged-weight test (VERIFICATION_LOG
    §223.3).
    """
    choice = request.pi_h3
    if choice == "off":
        return
    key = PI_H3_ASSETS[choice]
    try:
        path = Path(assets(key))
    except KeyError:
        raise model_file_missing(
            "pi_h3", choice,
            detail=f"このベースモデルの記述子に pi-H3 のファイル（assets.{key}）がありません。",
        ) from None
    if not path.is_file():
        raise model_file_missing(
            "pi_h3", choice,
            detail=f"pi-H3 のファイルがありません（{path.parent.name}/{path.name}）。",
        )
    dit = transformer()
    if dit is None:
        return
    findings = h3_pih3_format.model_problems(path, dit)
    if findings:
        shown = "；".join(findings[:_PI_H3_FINDINGS_SHOWN])
        rest = len(findings) - _PI_H3_FINDINGS_SHOWN
        raise model_incompatible(
            "pi_h3", choice,
            detail=(
                f"pi-H3 のファイル（{path.name}）と本体の重み（{Path(dit).name}）を照合しました: "
                f"{shown}" + (f"（ほか {rest} 件）" if rest > 0 else "")
            ),
        )


def _feather_px(r: int, width: int, height: int) -> int:
    """The paste-back feather in pixels: ``floor(r * max(W, H) / 64 + 0.5)``,
    ``r`` = ``blend_dilation_stage1`` of ``outpaint`` / ``inpaint``, ``W`` /
    ``H`` the canvas (``request.width`` / ``height``; for Inpainting the
    source rounded up to 32). Half rounds up, the operation panel's
    ``Math.round``; 1 step at a 1920 canvas = 30 px. The formula's one place
    on the server side; the worker takes the pixels."""
    return int(math.floor(int(r) * max(int(width), int(height)) / 64 + 0.5))


def _log_ignored(request, table: dict[str, str] | None = None) -> None:
    """ONE log line naming every ignored field this request actually set
    (``table``: :data:`IGNORED_FIELDS` for a single request, :data:`CHAIN_IGNORED_FIELDS`
    for a chain)."""
    fields = type(request).model_fields
    named = [
        f"{name}={getattr(request, name)!r} ({reason})"
        for name, reason in (IGNORED_FIELDS if table is None else table).items()
        if name in fields and getattr(request, name) != fields[name].default
    ]
    if named:
        logger.info("MiniMax H3 ignores %d requested field(s): %s", len(named), "; ".join(named))


def check_kv(category: str, name: str, kv: dict[str, str]) -> None:
    """Nothing to rule on: H3 is judged by its tensor-name fingerprint in the
    precheck (``h3_format.inspect_h3_dit`` / ``inspect_h3_te``), which returns
    no KV."""
    return None


#: Top-level facts of the worker's ``done`` event that ``metadata["h3"]``
#: gathers next to the worker's own ``h3`` block (phases, quant backends).
#: The worker's ``h3`` block is merged in flat, so its A2V record
#: (``done.h3.a2v``, A2V jobs only) arrives as ``outcome.h3["a2v"]`` and its
#: reference counts (``done.h3.references``, Ref2VA jobs only) as
#: ``outcome.h3["references"]``; ``PipelineManager._write_metadata`` lifts them
#: out into ``metadata["a2v"]`` / ``metadata["references"]``.
_DONE_FACTS = (
    "sampler",
    "num_inference_steps",
    "shift_video",
    "shift_audio",
    "images_used",
    "rss_peak_gib",
    "commit_gib",
    "commit_peak_gib",
    "seconds",
)


def _reference_payload(request: GenerateRequest, reference_paths: list[Path] | None) -> list[dict]:
    """``request.references`` with each upload's resolved path, as the worker
    takes them: ``{kind, path, slot}`` plus ``max_sec`` when the request set it.
    ``[]`` for a job without references. ``request`` is anything with
    ``references``: a single :class:`GenerateRequest` or one chain clip
    (:class:`ChainClip`, via :func:`_clip_reference_payloads`)."""
    paths = reference_paths or []
    if len(paths) != len(request.references):
        raise RuntimeError(
            f"MiniMax H3: {len(request.references)} reference(s) requested but "
            f"{len(paths)} resolved"
        )
    entries: list[dict] = []
    for ref, path in zip(request.references, paths):
        entry: dict = {"kind": ref.kind, "path": str(path), "slot": ref.slot}
        if ref.max_sec is not None:
            entry["max_sec"] = float(ref.max_sec)
        entries.append(entry)
    return entries


def _clip_image_payloads(
    chain: GenerateChainRequest, clip_conditioning_paths: list[list[Path]] | None
) -> list[list[dict]]:
    """Each clip's key frames with the resolved paths, as the worker takes them
    (the single op's ``{path, frame_idx}``); ``[]`` for a clip without any.
    ``clip_conditioning_paths`` is one path list per clip (``None`` = no clip
    has key frames); a count that does not match raises ``RuntimeError``."""
    if clip_conditioning_paths is None:
        clip_conditioning_paths = [[] for _ in chain.clips]
    wanted = [len(clip.conditioning_images) for clip in chain.clips]
    resolved = [len(paths) for paths in clip_conditioning_paths]
    if resolved != wanted:
        raise RuntimeError(f"MiniMax H3: {wanted} key frame(s) per clip but {resolved} resolved")
    return [
        [
            {"path": str(path), "frame_idx": image.frame_idx}
            for image, path in zip(clip.conditioning_images, paths)
        ]
        for clip, paths in zip(chain.clips, clip_conditioning_paths)
    ]


def _clip_reference_payloads(
    chain: GenerateChainRequest, clip_reference_paths: list[list[Path]] | None
) -> list[list[dict]]:
    """Each clip's ``references`` with the resolved paths, as the worker takes
    them (:func:`_reference_payload` per clip: ``{kind, path, slot}`` plus
    ``max_sec`` when the clip set it); ``[]`` for a clip without references.
    ``clip_reference_paths`` is one path list per clip (``None`` = no clip has
    references); a count that does not match raises ``RuntimeError``."""
    if clip_reference_paths is None:
        clip_reference_paths = [[] for _ in chain.clips]
    if len(clip_reference_paths) != len(chain.clips):
        raise RuntimeError(
            f"MiniMax H3: {len(chain.clips)} clip(s) in the chain but "
            f"{len(clip_reference_paths)} reference path list(s) resolved"
        )
    return [
        _reference_payload(clip, paths) if clip.references else []
        for clip, paths in zip(chain.clips, clip_reference_paths)
    ]


def _clip_source_audio_payloads(
    chain: GenerateChainRequest, clip_source_audio_paths: list[Path | None] | None
) -> list[dict | None]:
    """Each clip's own ``source_audio`` (台帳 §1-120) with the resolved path, as
    the worker takes it: ``{path, strength, offset_frames}``; ``None`` for a
    clip without one. ``clip_source_audio_paths`` is one path (or ``None``) per
    clip (``None`` = no clip has one); a count that does not match, or a clip
    with ``source_audio`` and no path, raises ``RuntimeError``."""
    if clip_source_audio_paths is None:
        clip_source_audio_paths = [None for _ in chain.clips]
    if len(clip_source_audio_paths) != len(chain.clips):
        raise RuntimeError(
            f"MiniMax H3: {len(chain.clips)} clip(s) in the chain but "
            f"{len(clip_source_audio_paths)} source audio path(s) resolved"
        )
    out: list[dict | None] = []
    for i, (clip, path) in enumerate(zip(chain.clips, clip_source_audio_paths)):
        spec = clip.source_audio
        if spec is None:
            out.append(None)
            continue
        if path is None:
            raise RuntimeError(f"MiniMax H3: clips[{i}].source_audio requested but its audio was not resolved")
        out.append({
            "path": str(path),
            "strength": float(spec.strength),
            "offset_frames": int(spec.offset_frames),
        })
    return out


def _reference_counts(request: GenerateRequest) -> dict[str, int]:
    """The worker's ``done.h3.references`` summary, counted from the request.
    ``request`` is anything with ``references``: a single
    :class:`GenerateRequest` or one chain clip (:class:`ChainClip`; the mock's
    ``done.chain.clips[i].references``)."""
    kinds = [ref.kind for ref in request.references]
    return {
        "pictures": kinds.count("picture"),
        "videos": kinds.count("video"),
        "audios": kinds.count("audio"),
    }


def _h3_block(event: dict) -> dict:
    block = {key: event[key] for key in _DONE_FACTS if key in event}
    inner = event.get("h3")
    if isinstance(inner, dict):
        block.update(inner)
    return block


# --------------------------------------------------------------------------- #
# backend
# --------------------------------------------------------------------------- #


class _RealBackendH3(_RealBackend):
    """The ``engine_h3.worker`` subprocess, driven through 2.3's process plumbing."""

    SELECTION_FIELDS = SELECTION_FIELDS
    REQUIRED_ASSETS = REQUIRED_ASSETS
    _WORKER_MODULE = "engine_h3.worker"
    _LOG_NAME = "h3_worker"
    #: Fixed, not configurable: the package ships in this repository.
    _ENGINE_DIR_VALUE = "./engine_h3"
    _ENGINE_PYTHON_LABEL = "engine_python_h3"
    #: H3's ``decode`` counts completed units too (0 = started), unlike LTX's.
    _COMPLETED_COUNT_STAGES = frozenset({"encode", "decode"})

    @classmethod
    def _engine_python_value(cls, config: AppConfig) -> str | None:
        return config.model.engine_python_h3

    # ------------------------------------------------------------------ load

    def _build_child_env(self, project_root: Path) -> dict[str, str]:
        """Minimal, like 2.5's: none of 2.3's ``LTX_*`` knobs (each names a
        code path inside ``engine/``); only the shared process hygiene."""
        env = dict(os.environ)
        env["TORCH_COMPILE_DISABLE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env.pop("PYTHONPATH", None)
        env["PYTHONPATH"] = str(project_root)
        return env

    def _log_load_start(self, engine_python: str, engine_dir: Path, payload: dict) -> None:
        logger.info(
            "Loading pipeline (REAL engine_h3 worker). python=%s engine_dir=%s "
            "blocks_on_gpu=%s deterministic=%s",
            engine_python,
            engine_dir,
            payload["blocks_on_gpu"],
            payload["deterministic"],
        )

    def _build_load_payload(self, selection: dict[str, str] | None = None) -> dict:
        """The ``{"op": "load"}`` payload engine_h3's worker expects (pure).

        Key set AND order are pinned by the golden test in
        tests/test_engine_h3_adapter.py. ``attention_backend`` /
        ``block_swap_prefetch`` here are only the worker's defaults: every
        generate carries its own.
        """
        selection = selection or {}
        swapped = {
            field: (
                str(selection[category])
                if selection.get(category)
                else self._require_default_file(category)
            )
            for category, field in self.SELECTION_FIELDS.items()
        }
        return {
            "op": "load",
            "transformer_path": swapped["transformer_path"],
            "text_encoder_path": swapped["text_encoder_path"],
            "video_vae_path": swapped["video_vae_path"],
            "audio_vae_path": swapped["audio_vae_path"],
            "tokenizer_dir": self._require_asset("tokenizer_dir"),
            "blocks_on_gpu": self.low_vram.block_swap_blocks_on_gpu or DEFAULT_BLOCKS_ON_GPU,
            "attention_backend": GenerateRequest.model_fields["attention_backend"].default,
            "block_swap_prefetch": GenerateRequest.model_fields["block_swap_prefetch"].default,
            # cuDNN algorithm selection pinned, so a same-seed rerun is
            # bit-identical (2.5's precedent).
            "deterministic": True,
        }

    # -------------------------------------------------------------- generate

    def _pi_h3_payload(self, choice: str) -> dict:
        """The ``pi_h3`` payload key of a pi-H3 job (single or chain):
        ``{"steps": the choice's step count, "path": the file's absolute
        path}``, plus ``"choice"`` only for a choice that is not the v1.0
        one of its step count (``h3_pih3_format.choice_for_steps``, which the
        worker reads an absent ``choice`` as): a v1.0 payload stays today's
        (the additive contract; Docs/MINIMAX_H3_DESIGN.md 裁定 118 ③). The path
        is the descriptor's asset (the PrunaVAED route) and must exist: the
        API checked it, this is the backstop."""
        steps = int(h3_pih3_format.PI_H3_CHOICES[choice])
        payload = {"steps": steps, "path": self._require_asset(PI_H3_ASSETS[choice])}
        if choice != h3_pih3_format.choice_for_steps(steps):
            payload["choice"] = choice
        return payload

    def _sol_vae_payload(self) -> dict:
        """The ``sol_vae`` payload key of a Sol-H3-VAE job (single or chain):
        ``{"path": the file's absolute path}`` (:func:`sol_vae_path`; ``""``
        when the descriptor declares none). The file is not required: the
        worker decodes with the stock video decoder when it is not there."""
        return {"path": sol_vae_path(self.config, self.descriptor)}

    def generate(
        self,
        request: GenerateRequest,
        output_dir: Path,
        progress_callback: ProgressCallback | None = None,
        conditioning_image_paths: list[Path] | None = None,
        lora_paths: list[ResolvedLora] | None = None,
        reference_video_path: Path | None = None,
        seed: int | None = None,
        outpaint_source_path: Path | None = None,
        inpaint_source_path: Path | None = None,
        inpaint_mask_path: Path | None = None,
        source_audio_path: Path | None = None,
        reference_paths: list[Path] | None = None,
    ) -> GenerationOutcome:
        """One T2V / keyframe I2V generation (keyframes on any frame 0..F-1),
        with the requested LoRAs and, for single-generate A2V, the source audio.

        ``source_audio_path`` is ``request.source_audio.audio_id`` resolved by
        the audio upload store (``PipelineManager.run_job``); ``None`` for every
        job without ``source_audio``.

        ``reference_paths`` is ``request.references`` resolved by each kind's
        upload store (``PipelineManager.run_job``), one path per entry in the
        same order; ``None`` for every job without references.

        ``lora_paths`` is ``request.loras`` resolved by the registry (same
        order); only path and strength reach the worker (``audio_strength`` is
        ``None`` here, written back by ``validate_for_family``).
        ``outpaint_source_path`` is the app's cut of
        ``request.outpaint.source_video_id`` (24 fps, exactly ``num_frames``
        frames; ``PipelineManager.run_job``); ``None`` for every job without
        ``outpaint``. It reaches the worker as ``outpaint.source_path`` with
        the four pads, the audio Strength and the feather in pixels
        (:func:`_feather_px`); the canvas is ``width`` / ``height``,
        so no ``canvas_*`` keys.

        ``inpaint_source_path`` / ``inpaint_mask_path`` are the app's cuts of
        ``request.inpaint.source_video_id`` (from ``window_start_sec``) and of
        ``request.inpaint.mask_video_id`` (from 0), both 24 fps and exactly
        ``num_frames`` frames, the mask not painted green
        (``PipelineManager.run_job``); ``None`` for every job without
        ``inpaint``. They reach the worker as ``inpaint.source_path`` /
        ``mask_path`` with the audio Strength and the feather in pixels; the
        canvas (the source rounded up to 32) is ``width`` / ``height``.

        ``reference_video_path`` is accepted for the shared signature and
        never arrives filled: the field that would produce it is refused by
        :func:`reject_unsupported` (re-checked here as the backstop).
        """
        if not self.loaded:
            self.load()

        reject_unsupported(request)
        _log_ignored(request)

        conditioning_image_paths = conditioning_image_paths or []
        mode = request.generation_mode

        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "output.mp4"
        seed = int(seed) if seed is not None else resolve_seed(request.seed)

        images: list[dict] = []
        if mode == "i2v" and conditioning_image_paths:
            images = [
                {"path": str(path), "frame_idx": ci.frame_idx}
                for ci, path in zip(request.conditioning_images, conditioning_image_paths)
            ]

        lora_paths = lora_paths or []
        if len(lora_paths) != len(request.loras):
            raise RuntimeError(
                f"MiniMax H3: {len(request.loras)} LoRA(s) requested but "
                f"{len(lora_paths)} resolved"
            )
        loras = [
            {"path": str(lp.path), "strength": float(lp.strength)}
            for lp in lora_paths
        ]

        # crop_output: the worker writes the full-size mp4 to a temp file and
        # the app's ffmpeg helper centre-crops it into output.mp4 (as on LTX).
        target = output_dir / "_full.mp4" if request.crop_output is not None else output_path

        source_audio: dict | None = None
        if request.source_audio is not None:
            if source_audio_path is None:
                raise RuntimeError(
                    "MiniMax H3: source_audio が指定されていますが、音声ファイルのパスが"
                    "解決されていません（アプリ側の不具合です）。"
                )
            source_audio = {
                "path": str(source_audio_path),
                "strength": float(request.source_audio.strength),
            }

        references = _reference_payload(request, reference_paths) if request.references else []

        outpaint: dict | None = None
        if request.outpaint is not None:
            if outpaint_source_path is None:
                raise RuntimeError(
                    "MiniMax H3: outpaint が指定されていますが、元動画の切り出しの"
                    "パスが解決されていません（アプリ側の不具合です）。"
                )
            op = request.outpaint
            outpaint = {
                "source_path": str(outpaint_source_path),
                "pad_left": int(op.pad_left),
                "pad_right": int(op.pad_right),
                "pad_top": int(op.pad_top),
                "pad_bottom": int(op.pad_bottom),
                "audio_strength": float(op.audio_strength),
                "feather_px": _feather_px(op.blend_dilation_stage1, request.width, request.height),
            }

        inpaint: dict | None = None
        if request.inpaint is not None:
            if inpaint_source_path is None or inpaint_mask_path is None:
                raise RuntimeError(
                    "MiniMax H3: inpaint が指定されていますが、元動画またはマスクの"
                    "切り出しのパスが解決されていません（アプリ側の不具合です）。"
                )
            ipx = request.inpaint
            inpaint = {
                "source_path": str(inpaint_source_path),
                "mask_path": str(inpaint_mask_path),
                "audio_strength": float(ipx.audio_strength),
                "feather_px": _feather_px(ipx.blend_dilation_stage1, request.width, request.height),
            }

        # pi_h3: the choice's step count and the file's absolute path (the
        # descriptor's asset, the PrunaVAED route; must exist — the API checked
        # it, this is the backstop), and the choice for v1.5 (_pi_h3_payload).
        # The step count and the shifts are already the choice's in the
        # request (prefill_request).
        pi_h3: dict | None = None
        if request.pi_h3 != "off":
            pi_h3 = self._pi_h3_payload(request.pi_h3)

        if progress_callback:
            progress_callback(None, None, 0.05)

        payload: dict = {
            "op": "generate",
            "prompt": request.prompt,
            "seed": seed,
            "width": request.width,
            "height": request.height,
            "num_frames": request.num_frames,
            "frame_rate": request.frame_rate,
            "num_inference_steps": request.num_inference_steps,
            "shift_video": request.shift_video,
            "shift_audio": request.shift_audio,
            "images": images,
            # ALWAYS sent ([] = no LoRA).
            "loras": loras,
            # Per-job, ALWAYS sent: an absent key would mean "the load value".
            "attention_backend": request.attention_backend,
            "block_swap_prefetch": bool(request.block_swap_prefetch),
            # The default's source of truth is REQUEST_RULES.flag_defaults
            # (VRAM16_MODE_DEFAULT_H3), which validate_for_family writes back,
            # so None is not expected here; if it ever arrives it still means on.
            "vram16_mode": request.vram16_mode is not False,
        }
        # source_audio: only for single-generate A2V (an absent key = none).
        if source_audio is not None:
            payload["source_audio"] = source_audio
        # references: only for a Ref2VA job (an absent key = none).
        if references:
            payload["references"] = references
        # outpaint: only for an Outpainting job (an absent key = none).
        if outpaint is not None:
            payload["outpaint"] = outpaint
        # inpaint: only for an Inpainting job (an absent key = none; never
        # together with outpaint, validate_request).
        if inpaint is not None:
            payload["inpaint"] = inpaint
        # nag: only for a VSF negative-prompt job (an absent key = none);
        # reject_unsupported has already held neg_method to "vsf".
        if request.nag_enabled:
            payload["nag"] = {
                "negative_prompt": request.negative_prompt,
                "method": request.neg_method,
                "vsf_scale": float(request.vsf_scale),
            }
        # pi_h3: only for a pi-H3 job (an absent key = off), {steps, path[, choice]}.
        if pi_h3 is not None:
            payload["pi_h3"] = pi_h3
        # sol_vae: only for a Sol-H3-VAE job (an absent key = off), {path}.
        if request.sol_vae:
            payload["sol_vae"] = self._sol_vae_payload()
        # spark_h3: only for a Spark-H3 job (an absent key = off),
        # {topk_ratio, full_steps}; the ratio as given, not rounded.
        if request.spark_h3:
            payload["spark_h3"] = {
                "topk_ratio": float(request.spark_h3_topk_ratio),
                "full_steps": int(request.spark_h3_full_steps),
            }
        # keep_reference_latents: only when true (an absent key = off).
        if request.keep_reference_latents:
            payload["keep_reference_latents"] = True
        # keep_text_conditioning: only when true (an absent key = off).
        if request.keep_text_conditioning:
            payload["keep_text_conditioning"] = True
        # te_combined_read: only when true (an absent key = off).
        if request.te_combined_read:
            payload["te_combined_read"] = True
        payload["output_path"] = str(target)
        # keep_resident: the LTX contract — the key rides only when True, and
        # an absent key IS the release request.
        if request.keep_resident:
            payload["keep_resident"] = True

        with self._lock:
            try:
                self._send(payload)
            except Exception as exc:
                raise RuntimeError("MiniMax H3 worker died: " + self._stderr_tail()) from exc
            event = self._read_worker_events(
                progress_callback, chain=False, prefix="generate", one_stage=True
            )

        kind = event.get("event")
        if kind == "error":
            raise RuntimeError(event.get("detail", "MiniMax H3 worker generation failed"))
        if kind != "done":
            raise RuntimeError(f"MiniMax H3 worker returned unexpected event: {event!r}")

        if request.crop_output is not None:
            video_io.crop_mp4(
                target,
                output_path,
                request.crop_output.width,
                request.crop_output.height,
            )
            target.unlink(missing_ok=True)

        if not output_path.exists() or output_path.stat().st_size <= 0:
            raise RuntimeError(f"MiniMax H3 worker produced no/empty output: {output_path}")

        if progress_callback:
            progress_callback(None, None, 0.90)
            progress_callback(None, None, 1.0)

        return GenerationOutcome(
            output_path=output_path,
            seed_used=event.get("seed_used", seed),
            peak_vram_mb=event.get("peak_vram_mb"),
            generation_mode=mode,
            backend=REAL_BACKEND_H3,
            attention_used=event.get("attention_used"),
            block_swap_prefetch_used=event.get("block_swap_prefetch_used"),
            keep_resident_used=event.get("keep_resident_used"),
            vram16_mode_used=event.get("vram16_mode_used"),
            # A pi-H3 job only (the choice, "4steps" ... "v15_2steps"); absent otherwise -> None.
            pi_h3_used=event.get("pi_h3_used"),
            # A Sol-H3-VAE job only ("on" / "on->off"); absent otherwise -> None.
            sol_vae_used=event.get("sol_vae_used"),
            # A Spark-H3 job only ("on" / "on->off"); absent otherwise -> None.
            spark_h3_used=event.get("spark_h3_used"),
            peak_vram_reserved_mb=event.get("peak_vram_reserved_mb"),
            h3=_h3_block(event),
        )

    def generate_chain(
        self,
        chain_request,
        output_dir: Path,
        progress_callback: ProgressCallback | None = None,
        clip_conditioning_paths: list[list[Path]] | None = None,
        source_tail_path: Path | None = None,
        source_context_frames: int | None = None,
        source_audio_path: Path | None = None,
        retake_window_path: Path | None = None,
        end_source_path: Path | None = None,
        end_source_context_frames: int | None = None,
        end_source_strength: float | None = None,
        lora_paths: list[ResolvedLora] | None = None,
        reference_video_path: Path | None = None,
        seed: int | None = None,
        clip_reference_paths: list[list[Path]] | None = None,
        clip_source_audio_paths: list[Path | None] | None = None,
    ) -> GenerationOutcome:
        """A T2V / V2V / i2v / Retake chain via the worker's ``generate_chain`` op
        (裁定 84; 台帳 §1-121, §1-123).

        ``clip_source_audio_paths`` (H3-only, 台帳 §1-120): each clip's own
        ``source_audio`` resolved by the audio store, one path or ``None`` per
        clip (``None`` = no clip has one); a clip with one carries
        ``source_audio`` ``{path, strength, offset_frames}`` after its
        ``references`` (:func:`_clip_source_audio_payloads`). The top-level
        keys are unchanged.

        THE CALL SHAPE IS LTX's thirteen keywords (``PipelineManager.run_chain_job``
        passes them to every runner) plus the H3-only ``clip_reference_paths``
        (:meth:`H3Runner.generate_chain`). Used: ``clip_conditioning_paths``,
        ``source_tail_path``, ``source_context_frames``, ``retake_window_path``,
        ``lora_paths``, ``seed`` and ``clip_reference_paths``; the other material keywords
        belong to chain shapes :func:`reject_chain` refuses (re-checked here as
        the backstop, before the load).

        ``clip_conditioning_paths`` is each clip's ``conditioning_images``
        resolved by the image store: one path list per clip, in the clip's
        request order (``None`` = no clip has any). ``source_tail_path`` is the input video's tail the app cut
        to ``source_context_frames`` (the request's own, 22 when omitted)
        frames; both are set only with ``source_video``.
        ``clip_reference_paths`` is each clip's ``references`` resolved by each
        kind's upload store (``PipelineManager.run_chain_job``): one path list
        per clip, in the clip's request order; ``None`` when no clip has
        references.

        The payload is the single ``generate`` one minus ``num_frames`` /
        ``images`` / ``source_audio`` / ``references``, plus ``clips``
        (``[{prompt, num_frames}]``; each prompt is the shared one with the
        clip's own appended, :meth:`GenerateChainRequest.clip_prompt`). A clip
        with key frames also carries ``images`` (the single op's
        ``{path, frame_idx}``); a clip with references also carries
        ``references`` (the single op's ``{kind, path, slot, max_sec?}``); a
        clip without any carries no such key. With an overlap other than 22 the
        payload also carries ``overlap_frames`` after ``clips``. With an input
        video it carries ``source`` (``{path, context_frames}``) after those;
        with a retake it carries ``retake`` (``{path, audio_strength}``; the
        app-cut window, :class:`PipelineManager`'s ``_retake_window.mp4``).
        ``nag`` rides only with ``nag_enabled``; :func:`reject_chain` has
        already held ``neg_method`` to "vsf". ``latent_anchor`` (台帳 §1-308;
        the six settings ``{strength, ramp_end_frame, anchor_start_frame,
        anchor_end_frame, cap_contrast_pct, cap_color_pct}``, resolved) rides
        only with ``chain.latent_anchor``, after ``te_combined_read`` and
        before ``keep_resident``; without it the payload is unchanged.
        Key set and order are pinned by ``GOLDEN_CHAIN_KEYS_H3`` (and its V2V,
        key-frame and Retake (``GOLDEN_CHAIN_KEYS_H3_RETAKE``) variants) in tests/test_engine_h3_adapter.py.
        """
        chain = chain_request
        reject_chain(chain)
        _log_ignored(chain, CHAIN_IGNORED_FIELDS)

        if not self.loaded:
            self.load()

        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "output.mp4"
        seed = int(seed) if seed is not None else resolve_seed(chain.seed)

        lora_paths = lora_paths or []
        if len(lora_paths) != len(chain.loras):
            raise RuntimeError(
                f"MiniMax H3: {len(chain.loras)} LoRA(s) requested but "
                f"{len(lora_paths)} resolved"
            )
        loras = [
            {"path": str(lp.path), "strength": float(lp.strength)}
            for lp in lora_paths
        ]
        clips = [
            {"prompt": chain.clip_prompt(i), "num_frames": chain.clips[i].num_frames}
            for i in range(len(chain.clips))
        ]
        # images: only on a clip that has key frames (an absent key = none).
        for entry, images in zip(clips, _clip_image_payloads(chain, clip_conditioning_paths)):
            if images:
                entry["images"] = images
        # references: only on a clip that has some (an absent key = none).
        for entry, references in zip(clips, _clip_reference_payloads(chain, clip_reference_paths)):
            if references:
                entry["references"] = references
        # source_audio: only on a clip that has its own (an absent key = none), last.
        for entry, audio in zip(clips, _clip_source_audio_payloads(chain, clip_source_audio_paths)):
            if audio is not None:
                entry["source_audio"] = audio
        if chain.source_video is not None and source_tail_path is None:
            raise RuntimeError("MiniMax H3: source_video requested but no source tail was cut")
        if chain.retake is not None and retake_window_path is None:
            raise RuntimeError("MiniMax H3: retake requested but no retake window was cut")

        # crop_output: the worker writes the full-size mp4 to a temp file and
        # the app's ffmpeg helper centre-crops it into output.mp4 (as on LTX).
        target = output_dir / "_full.mp4" if chain.crop_output is not None else output_path

        if progress_callback:
            progress_callback(None, None, 0.05)

        payload: dict = {
            "op": "generate_chain",
            # Not used by the worker (each clip's prompt is whole).
            "prompt": chain.shared_prompt(),
            "seed": seed,
            "width": chain.width,
            "height": chain.height,
            "frame_rate": chain.frame_rate,
            "num_inference_steps": chain.num_inference_steps,
            "shift_video": chain.shift_video,
            "shift_audio": chain.shift_audio,
            # ALWAYS sent ([] = no LoRA); applied to every clip.
            "loras": loras,
            # Per-job, ALWAYS sent: an absent key would mean "the load value".
            "attention_backend": chain.attention_backend,
            "block_swap_prefetch": bool(chain.block_swap_prefetch),
            # validate_chain writes the family default back, so None is not
            # expected here; if it ever arrives it still means on.
            "vram16_mode": chain.vram16_mode is not False,
            "output_path": str(target),
            "clips": clips,
        }
        # overlap_frames: only when it is not 22 (an absent key = 22).
        if chain.overlap_pixel_frames != h3_chain_math.H3_CHAIN_OVERLAP_FRAMES:
            payload["overlap_frames"] = int(chain.overlap_pixel_frames)
        # source: the input video's tail (V2V), only with one.
        if chain.source_video is not None:
            payload["source"] = {
                "path": str(source_tail_path),
                "context_frames": int(source_context_frames),
            }
        # retake: the app-cut window and the middle's audio Strength (written
        # back by validate_chain). The 22-frame bands are the geometry's, not
        # sent.
        if chain.retake is not None:
            payload["retake"] = {
                "path": str(retake_window_path),
                "audio_strength": float(chain.retake.audio_strength),
            }
        # nag: only for a VSF negative-prompt job (an absent key = none);
        # reject_chain has already held neg_method to "vsf".
        if chain.nag_enabled:
            payload["nag"] = {
                "negative_prompt": chain.negative_prompt,
                "method": chain.neg_method,
                "vsf_scale": float(chain.vsf_scale),
            }
        # pi_h3: only for a pi-H3 chain (an absent key = off), the single
        # op's {steps, path[, choice]}; the steps / shifts are already the choice's
        # (validate_chain).
        if chain.pi_h3 != "off":
            payload["pi_h3"] = self._pi_h3_payload(chain.pi_h3)
        # sol_vae: only for a Sol-H3-VAE chain (an absent key = off), the
        # single op's {path}.
        if chain.sol_vae:
            payload["sol_vae"] = self._sol_vae_payload()
        # spark_h3: only for a Spark-H3 chain (an absent key = off), the
        # single op's {topk_ratio, full_steps}; the worker counts the full
        # steps again in every clip.
        if chain.spark_h3:
            payload["spark_h3"] = {
                "topk_ratio": float(chain.spark_h3_topk_ratio),
                "full_steps": int(chain.spark_h3_full_steps),
            }
        # keep_reference_latents: only when true (an absent key = off).
        if chain.keep_reference_latents:
            payload["keep_reference_latents"] = True
        # keep_text_conditioning: only when true (an absent key = off).
        if chain.keep_text_conditioning:
            payload["keep_text_conditioning"] = True
        # te_combined_read: only when true (an absent key = off).
        if chain.te_combined_read:
            payload["te_combined_read"] = True
        # latent_anchor: only for a latent anchor chain (an absent key = off,
        # 台帳 §1-308), the six settings validate_chain resolved and wrote
        # back (resolved again here: the same values).
        if chain.latent_anchor is not None:
            payload["latent_anchor"] = _latent_anchor_typed(_latent_anchor_settings(chain))
        # keep_resident: the LTX contract — the key rides only when True, and
        # an absent key IS the release request.
        if chain.keep_resident:
            payload["keep_resident"] = True

        with self._lock:
            try:
                self._send(payload)
            except Exception as exc:
                raise RuntimeError("MiniMax H3 worker died: " + self._stderr_tail()) from exc
            event = self._read_chain_events(progress_callback, one_stage=True)

        kind = event.get("event")
        if kind == "error":
            raise RuntimeError(event.get("detail", "MiniMax H3 worker chain generation failed"))
        if kind != "done":
            raise RuntimeError(f"MiniMax H3 worker returned unexpected event: {event!r}")

        if chain.crop_output is not None:
            video_io.crop_mp4(
                target, output_path, chain.crop_output.width, chain.crop_output.height
            )
            target.unlink(missing_ok=True)

        if not output_path.exists() or output_path.stat().st_size <= 0:
            raise RuntimeError(f"MiniMax H3 worker produced no/empty chain output: {output_path}")

        if progress_callback:
            progress_callback(None, None, 1.0)

        h3_facts = _h3_block(event)
        return GenerationOutcome(
            output_path=output_path,
            seed_used=event.get("seed_used", seed),
            peak_vram_mb=event.get("peak_vram_mb"),
            generation_mode="chain",
            backend=REAL_BACKEND_H3,
            chain_metadata=_chain_metadata(event, h3_facts),
            attention_used=event.get("attention_used"),
            block_swap_prefetch_used=event.get("block_swap_prefetch_used"),
            keep_resident_used=event.get("keep_resident_used"),
            vram16_mode_used=event.get("vram16_mode_used"),
            # A pi-H3 chain only (the choice, "4steps" ... "v15_2steps"); absent otherwise -> None.
            pi_h3_used=event.get("pi_h3_used"),
            # A Sol-H3-VAE chain only ("on" / "on->off"); absent otherwise -> None.
            sol_vae_used=event.get("sol_vae_used"),
            # A Spark-H3 chain only ("on" / "on->off"); absent otherwise -> None.
            spark_h3_used=event.get("spark_h3_used"),
            peak_vram_reserved_mb=event.get("peak_vram_reserved_mb"),
            h3=h3_facts,
        )


#: ``done.chain`` keys copied into ``chain["h3"]`` too, so they reach
#: ``metadata["h3"]`` (``PipelineManager._write_chain_metadata`` relays only
#: the LTX-shaped keys of ``chain`` plus ``chain["h3"]``): the per-clip record
#: (``prompt_sha256`` / ``seconds`` / ``latents_sha256`` /
#: ``head_equals_prev_tail``, the GPU gates' evidence), the seeds, and the
#: audio geometry the seams were laid out with.
_CHAIN_FACTS_TO_H3 = ("clips", "seeds", "audio_latent_excess", "audio_drift_flags")

#: ``metadata.json``'s ``chain.architecture`` for an H3 chain (LTX's is
#: ``masked_av_latent_concat``, written by ``PipelineManager._write_chain_metadata``).
H3_CHAIN_ARCHITECTURE = "h3_masked_av_latent_carry"


def _chain_metadata(event: dict, h3_facts: dict) -> dict:
    """``done.chain`` as ``outcome.chain_metadata``, with the engine's ``h3``
    facts (:func:`_h3_block`: phases, LoRA report, shifts ...) merged under the
    chain's own ``chain.h3`` (overlap / inject / decode) and
    :data:`_CHAIN_FACTS_TO_H3`, so ``PipelineManager._write_chain_metadata``
    relays them all as ``metadata["h3"]`` (the ``chain_metadata["ltx25"]``
    route)."""
    chain = dict(event.get("chain") or {})
    inner = chain.get("h3")
    chain["h3"] = {
        **h3_facts,
        **{key: chain[key] for key in _CHAIN_FACTS_TO_H3 if key in chain},
        **(inner if isinstance(inner, dict) else {}),
    }
    # No stage 2: the metadata records no window (not the request's ignored
    # LTX default).
    chain.setdefault("stage2_window", None)
    # metadata.json's chain.architecture: H3 carries the previous clip's tail
    # latents over as fixed rows (裁定 84), not LTX's masked concat + stage 2.
    chain["architecture"] = H3_CHAIN_ARCHITECTURE
    return chain


def _mock_channels_used(channels: int | None) -> str | None:
    """The worker's ``channels_used`` word (engine_h3/source_audio.py) for an
    ffprobed channel count: mono is duplicated, three or more keep the first two."""
    if not channels:
        return None
    if channels == 1:
        return "mono->stereo"
    if channels == 2:
        return "stereo"
    return "first2"


def _mock_outpaint_record(request: GenerateRequest, source_path: Path | None) -> dict:
    """The mock's ``done.h3.outpaint``: the real worker's twelve keys
    (engine_h3/pipeline_h3.py) plus ``mock: true``. What the request decides
    (the canvas, the pads, the keep rectangle, the feather in pixels, the audio
    Strength) is filled in, ``source_had_audio`` comes from an ffprobe of the
    app's cut, ``audio_output`` follows the worker's rule from those two, and
    what only the engine computes (the 32-aligned box, the token counts, the
    encoded audio latents, the injection factor) is ``None``."""
    if source_path is None:
        raise RuntimeError(
            "MiniMax H3 (mock): outpaint が指定されていますが、元動画の切り出しの"
            "パスが解決されていません（アプリ側の不具合です）。"
        )
    op = request.outpaint
    strength = float(op.audio_strength)
    had_audio = video_io.has_audio_stream(Path(source_path))
    if strength == 1.0:
        audio_output = "original"
    elif strength > 0 and had_audio:
        audio_output = "decoded"
    else:
        audio_output = "generated"
    return {
        "canvas": [request.width, request.height],
        "pads": {"left": op.pad_left, "right": op.pad_right, "top": op.pad_top, "bottom": op.pad_bottom},
        "source": [
            request.width - op.pad_left - op.pad_right,
            request.height - op.pad_top - op.pad_bottom,
        ],
        "aligned": None,
        "fixed_tokens": None,
        "generated_tokens": None,
        "feather_px": _feather_px(op.blend_dilation_stage1, request.width, request.height),
        "audio_strength": strength,
        "source_had_audio": had_audio,
        "audio_latents_encoded": None,
        "audio_output": audio_output,
        "inject_clean": None,
        "mock": True,
    }


#: Copies of the engine's ``engine_h3/inpaint_h3.py`` ``MASK_RULE`` and
#: ``engine_h3/inpaint_geometry.py`` ``CHUNK_FRAMES`` for the mock's record
#: (the server side does not import the ``engine_h3`` package);
#: tests/test_engine_h3_adapter.py checks the copies agree.
INPAINT_MASK_RULE = (
    "赤 128 以上を白・32 画素のブロックに 1 画素でも白なら生成・17 枚の塊の和集合・"
    "潜在は塊ごとに 5 個で末尾 3 個を捨てる"
)
INPAINT_CHUNK_FRAMES = 17


def _mock_inpaint_record(
    request: GenerateRequest, source_path: Path | None, mask_path: Path | None
) -> dict:
    """The mock's ``done.h3.inpaint``: the real worker's keys
    (``engine_h3/inpaint_h3.py``'s ``inpaint_record``) plus ``mock: true``, by
    :func:`_mock_outpaint_record`'s rule. What the request and the app's cut
    decide (the canvas, the source size from an ffprobe of the cut, the
    right / bottom pads up to the 32 grid, the mask rule and the chunk length
    (the engine's constants), the feather in pixels, the audio Strength,
    ``source_had_audio`` and the ``audio_output`` that follows, and
    ``cropped_to`` = the source size ``[w, h]``) is filled in; what only the
    engine computes (the chunks, the latent frames, the token counts, the
    encoded audio latents, the injection factor, the self-check, the mask
    proof) is ``None``."""
    if source_path is None or mask_path is None:
        raise RuntimeError(
            "MiniMax H3 (mock): inpaint が指定されていますが、元動画またはマスクの"
            "切り出しのパスが解決されていません（アプリ側の不具合です）。"
        )
    ipx = request.inpaint
    strength = float(ipx.audio_strength)
    had_audio = video_io.has_audio_stream(Path(source_path))
    if strength == 1.0:
        audio_output = "original"
    elif strength > 0 and had_audio:
        audio_output = "decoded"
    else:
        audio_output = "generated"
    probed = video_io.probe_resolution(Path(source_path))
    if probed is None:
        raise RuntimeError(
            f"MiniMax H3 (mock): inpaint の元動画の解像度を読めません（{source_path}）。"
        )
    src_w, src_h = probed
    return {
        "canvas": [request.width, request.height],
        "pads": {"left": 0, "right": request.width - src_w, "top": 0, "bottom": request.height - src_h},
        "source": [src_w, src_h],
        "mask_rule": INPAINT_MASK_RULE,
        "chunk_frames": INPAINT_CHUNK_FRAMES,
        "chunks": None,
        "latent_frames": None,
        "fixed_tokens_total": None,
        "generated_tokens_total": None,
        "generated_per_latent_frame": None,
        "audio_strength": strength,
        "source_had_audio": had_audio,
        "audio_latents_encoded": None,
        "audio_output": audio_output,
        "feather_px": _feather_px(ipx.blend_dilation_stage1, request.width, request.height),
        "inject_clean": None,
        "self_check": None,
        "mask_proof": None,
        "cropped_to": [src_w, src_h],
        "mock": True,
    }


def _mock_pi_h3_record(request) -> dict:
    """The mock's ``done.h3.pi_h3``: what the request decides (the choice and
    its step count) plus ``mock: true``. Nothing the engine alone can tell
    (the delta's application, the DWD decode) is claimed. ``request`` is a
    single :class:`GenerateRequest` or a :class:`GenerateChainRequest`."""
    return {
        "choice": request.pi_h3,
        "steps": int(h3_pih3_format.PI_H3_CHOICES[request.pi_h3]),
        "mock": True,
    }


#: The statistics of the engine's per-clip latent anchor record
#: (``engine_h3/latent_anchor.py`` ``apply_latent_anchor``'s record, in its
#: order; tests/test_h3_latent_anchor_api.py reads them back from the source):
#: what only real latents can tell, ``None`` in the mock's record.
MOCK_LATENT_ANCHOR_CLIP_STATS: tuple[str, ...] = (
    "gain_raw_min", "gain_raw_max", "gain_min", "gain_max",
    "cap_hits_contrast", "cap_hits_color",
    "delta_ratio_raw_max", "delta_ratio_max",
    "mu", "sigma", "gain", "delta",
)


def _mock_latent_anchor_records(chain: GenerateChainRequest) -> tuple[dict, dict]:
    """The mock's latent anchor records (台帳 §1-308): ``(h3 record, per-clip
    record)``, the real engine's shapes (``engine_h3/chain_h3.py``) plus
    ``mock: true``. What the settings decide is given (the resolved settings,
    the window in frames and latents — with an input video the latents start
    past its context at the earliest, 裁定 120 — ``N``, ``applied``); the statistics
    (``mu0`` / ``sigma0``, every per-clip number) are ``None``: the mock never
    fabricates them (the pi-H3 precedent)."""
    settings = _latent_anchor_typed(_latent_anchor_settings(chain))
    geometry = h3_chain_math.latent_anchor_geometry(
        settings, overlap_frames=chain.overlap_pixel_frames,
        source_context_frames=None if chain.source_video is None else chain.source_video.context_frames,
    )
    whole = {
        "formula_version": h3_chain_math.LATENT_ANCHOR_FORMULA_VERSION,
        "settings": settings,
        "anchor_frames": [settings["anchor_start_frame"], settings["anchor_end_frame"]],
        "anchor_latents": [int(x) for x in geometry.anchor_latents],
        "mu0": None,
        "sigma0": None,
        "applied": h3_chain_math.latent_anchor_applies(settings),
        "mock": True,
    }
    clip = {
        "N": int(geometry.ramp_latents),
        "ramp_end_frame": settings["ramp_end_frame"],
        **{key: None for key in MOCK_LATENT_ANCHOR_CLIP_STATS},
        "mock": True,
    }
    return whole, clip


class _MockBackendH3(_MockBackend):
    """2.3's synthetic-clip mock plus the H3-only inputs: ``source_audio`` and
    ``references``.

    A job with references gets the same synthetic clip; the mock adds the
    ``references`` counts the real worker reports in ``done.h3.references``
    (``{"pictures", "videos", "audios"}``).

    An Outpainting job's clip is the shared mock's at the canvas size with the
    keep rectangle outlined (``request.outpaint``); the mock adds the
    ``outpaint`` record the real worker reports in ``done.h3.outpaint``
    (:func:`_mock_outpaint_record`), which lands in
    ``metadata["h3"]["outpaint"]``.

    An Inpainting job's clip is the shared mock's at the SOURCE size (the
    mask's ffprobed size, reconciled with the canvas on the 32 grid:
    :meth:`_inpaint_canvas_multiple`); the mock adds the ``inpaint`` record
    the real worker reports in ``done.h3.inpaint``
    (:func:`_mock_inpaint_record`), which ``PipelineManager`` merges with the
    app's provenance into ``metadata["inpaint"]``.

    The clip itself is the shared mock's. For an A2V job it adds the ``a2v``
    record the real worker reports in ``done.h3.a2v`` (so
    ``outcome.h3 == {"a2v": {...}}``, and a mock job's metadata carries an
    ``a2v`` block but no ``h3`` one). ``channels_used`` comes from an ffprobe of
    the upload; the latent-side keys the mock cannot know are ``None``. The mock
    does not mux audio (its mp4 is silent), so ``muxed_audio_samples`` is
    ``None``.

    A pi-H3 job (``request.pi_h3`` other than "off") gets the same clip; the
    mock echoes the choice as ``pi_h3_used`` and adds the ``pi_h3`` record
    (:func:`_mock_pi_h3_record`), which lands in ``metadata["h3"]["pi_h3"]``.

    A Sol-H3-VAE job (``request.sol_vae`` true) gets the same clip; the mock
    reports ``sol_vae_used`` "on" when the descriptor's asset names a file
    that is there (:func:`sol_vae_path`) and "on->off" otherwise (the size of
    the clip, which only the engine judges, is not looked at).

    A Spark-H3 job (``request.spark_h3`` true) gets the same clip; the mock
    always reports ``spark_h3_used`` "on->off" (:data:`MOCK_SPARK_H3_USED`:
    it runs no kernel, and its ``/status`` says ``spark_h3_available`` false).

    A latent anchor chain (``chain.latent_anchor``, 台帳 §1-308) gets the same
    clip; the mock adds the engine's records with ``None`` statistics and
    ``mock: true`` (:func:`_mock_latent_anchor_records`), which land in
    ``metadata["h3"]["latent_anchor"]`` and ``metadata["h3"]["clips"][i]``.
    """

    #: The base model whose ``assets`` a Sol-H3-VAE job's file comes from
    #: (:meth:`H3Runner._new_mock` sets it; None = no descriptor, "on->off").
    descriptor = None

    def _mock_sol_vae_used(self) -> str:
        path = sol_vae_path(self.config, self.descriptor)
        return "on" if path and Path(path).is_file() else "on->off"

    def _inpaint_canvas_multiple(self) -> int:
        """H3's inpaint canvas is the source rounded up to 32 (the shared
        mock's default is LTX's 128)."""
        return 32

    def generate(
        self,
        request: GenerateRequest,
        output_dir: Path,
        progress_callback: ProgressCallback | None = None,
        conditioning_image_paths: list[Path] | None = None,
        lora_paths: list[ResolvedLora] | None = None,
        reference_video_path: Path | None = None,
        seed: int | None = None,
        outpaint_source_path: Path | None = None,
        inpaint_source_path: Path | None = None,
        inpaint_mask_path: Path | None = None,
        source_audio_path: Path | None = None,
        reference_paths: list[Path] | None = None,
    ) -> GenerationOutcome:
        outcome = super().generate(
            request,
            output_dir=output_dir,
            progress_callback=progress_callback,
            conditioning_image_paths=conditioning_image_paths,
            lora_paths=lora_paths,
            reference_video_path=reference_video_path,
            seed=seed,
            outpaint_source_path=outpaint_source_path,
            inpaint_source_path=inpaint_source_path,
            inpaint_mask_path=inpaint_mask_path,
        )
        if request.references:
            _reference_payload(request, reference_paths)  # the same resolution check
            outcome = dataclasses.replace(
                outcome,
                h3={**(outcome.h3 or {}), "references": _reference_counts(request)},
            )
        if request.outpaint is not None:
            outcome = dataclasses.replace(
                outcome,
                h3={**(outcome.h3 or {}), "outpaint": _mock_outpaint_record(request, outpaint_source_path)},
            )
        if request.inpaint is not None:
            outcome = dataclasses.replace(
                outcome,
                h3={
                    **(outcome.h3 or {}),
                    "inpaint": _mock_inpaint_record(request, inpaint_source_path, inpaint_mask_path),
                },
            )
        if request.pi_h3 != "off":
            # The real worker's ``done.pi_h3_used`` echo, and a ``done.h3.pi_h3``
            # record of what the request decides (the choice and its step
            # count) with ``mock: true``; it lands in metadata["h3"]["pi_h3"].
            outcome = dataclasses.replace(
                outcome,
                pi_h3_used=request.pi_h3,
                h3={**(outcome.h3 or {}), "pi_h3": _mock_pi_h3_record(request)},
            )
        if request.sol_vae:
            outcome = dataclasses.replace(outcome, sol_vae_used=self._mock_sol_vae_used())
        if request.spark_h3:
            # The mock has no Spark-H3 kernel (its /status says unavailable).
            outcome = dataclasses.replace(outcome, spark_h3_used=MOCK_SPARK_H3_USED)
        if request.source_audio is None:
            return outcome
        if source_audio_path is None:
            raise RuntimeError(
                "MiniMax H3 (mock): source_audio が指定されていますが、音声ファイルの"
                "パスが解決されていません（アプリ側の不具合です）。"
            )
        strength = float(request.source_audio.strength)
        _sample_rate, channels = video_io.probe_audio_stream(Path(source_audio_path))
        a2v = {
            "mask_value": 1.0 - strength,
            "audio_latents": None,
            "required_samples": None,
            "encoded_samples": None,
            "channels_used": _mock_channels_used(channels),
            "resampler": None,
            "encoder_tensors": None,
            "audio_output": "original" if strength == 1.0 else "decoded",
            "muxed_audio_samples": None,
            "mock": True,
        }
        return dataclasses.replace(outcome, h3={**(outcome.h3 or {}), "a2v": a2v})

    def generate_chain(
        self,
        chain_request,
        output_dir: Path,
        progress_callback: ProgressCallback | None = None,
        clip_conditioning_paths: list[list[Path]] | None = None,
        source_tail_path: Path | None = None,
        source_context_frames: int | None = None,
        source_audio_path: Path | None = None,
        retake_window_path: Path | None = None,
        end_source_path: Path | None = None,
        end_source_context_frames: int | None = None,
        end_source_strength: float | None = None,
        lora_paths: list[ResolvedLora] | None = None,
        reference_video_path: Path | None = None,
        seed: int | None = None,
        clip_reference_paths: list[list[Path]] | None = None,
        clip_source_audio_paths: list[Path | None] | None = None,
    ) -> GenerationOutcome:
        """A synthetic H3 chain: ONE mp4 of the whole timeline (``F_total`` =
        the clips minus the overlap per seam, ``h3_chain_math``) and the layout as
        ``chain_metadata``, plus the chain's ``h3`` record (``mock: true``).
        Progress is ``stage1_denoise`` per clip with its ``clip`` /
        ``clip_count``, on the real chain's one band. With an input video the
        layout trims its context off the head, so the mp4 holds ``new_frames_px``
        frames, and ``chain.v2v`` carries the LTX mock's sixteen keys with a
        silent ``output_audio_handle.wav``; clip 0's first key frame (if any)
        is drawn as the start image, and ``images_used`` counts every clip's key
        frames. With a retake the mp4 is the whole window (F frames) and
        ``chain.retake`` carries the layout's eight keys plus the run's (the
        LTX mock's names, ``audio_strength`` for ``regenerate_audio``, no
        ``freeze_proof``). The other material keywords are accepted for the shared
        signature and ignored (the request fields behind them are refused by
        :func:`reject_chain`).
        ``clip_reference_paths`` gets the real backend's resolution check, and
        a clip with references records their counts as
        ``done.chain.clips[i].references`` (``{pictures, videos, audios}``), as
        the real worker does.
        ``clip_source_audio_paths`` gets the real backend's resolution check
        too, and a clip with its own source audio records
        ``done.chain.clips[i].a2v`` (台帳 §1-120) with what the geometry decides
        (``mask_value``, ``audio_latents``, ``fixed_head_latents``,
        ``start_sample``, ``required_samples``), ``channels_used`` from an
        ffprobe of the upload (once per file), ``None`` for what only a real
        encode can tell, ``audio_output: "decoded"`` and ``mock: true``.
        A latent anchor chain (``chain.latent_anchor``, 台帳 §1-308) records the
        engine's ``h3.latent_anchor`` and, from clip 1 on,
        ``done.chain.clips[i].latent_anchor`` / ``raw_latents_sha256``
        (:func:`_mock_latent_anchor_records`: the settings' facts, ``None``
        statistics, ``mock: true``); the clip itself is unchanged."""
        if not self._loaded:
            self.load()

        chain = chain_request
        clip_references = _clip_reference_payloads(chain, clip_reference_paths)
        clip_audios = _clip_source_audio_payloads(chain, clip_source_audio_paths)
        seed = int(seed) if seed is not None else resolve_seed(chain.seed)
        layout = _chain_layout(chain)
        gpu_info.reset_peak_vram()
        if progress_callback:
            progress_callback(None, None, 0.05)

        n_clips = layout.n_clips
        steps = int(chain.num_inference_steps)
        for i in range(n_clips):
            for step in range(1, steps + 1):
                if progress_callback:
                    frac = 0.05 + 0.85 * (i + step / steps) / n_clips
                    progress_callback(
                        step, steps, round(frac, 3), "stage1_denoise",
                        clip=i + 1, clip_count=n_clips,
                    )

        start_image: Image.Image | None = None
        if clip_conditioning_paths and clip_conditioning_paths[0]:
            start_image = Image.open(clip_conditioning_paths[0][0]).convert("RGB")
            start_image = start_image.resize((chain.width, chain.height))

        # The delivered length: the whole timeline, minus the input video's
        # trimmed head with a source (h3_chain_math's one subtraction).
        frames = self._render_chain_frames(
            width=chain.width, height=chain.height, n=layout.new_frames_px,
            seed=seed, start_image=start_image, progress_callback=progress_callback,
        )
        if progress_callback:
            progress_callback(None, None, 0.95, "decode")

        crop = None
        if chain.crop_output is not None:
            crop = (chain.crop_output.width, chain.crop_output.height)
        output_path = output_dir / "output.mp4"
        output_dir.mkdir(parents=True, exist_ok=True)
        video_io.encode_frames_to_mp4(
            frames, output_path, frame_rate=chain.frame_rate, crop=crop,
            keep_raw=self.config.output.keep_raw_frames, raw_dir=output_dir / "raw",
        )
        peak = gpu_info.peak_vram_mb()
        if progress_callback:
            progress_callback(None, None, 1.0)
        safe_memory_cleanup()

        # The real worker's ``done.chain`` shape: the layout, the seeds and the
        # per-clip record. What only real latents can tell (``latents_sha256``,
        # ``head_equals_prev_tail``) and the timings are None — the mock never
        # fabricates a passing proof (the retake / end-source precedent).
        done_chain = layout.to_dict()
        done_chain["seeds"] = [seed + i for i in range(n_clips)]
        done_chain["clips"] = [
            {
                "prompt_sha256": hashlib.sha256(chain.clip_prompt(i).encode("utf-8")).hexdigest(),
                "seconds": None,
                "latents_sha256": None,
                "head_equals_prev_tail": None,
            }
            for i in range(n_clips)
        ]
        for i, references in enumerate(clip_references):
            if references:
                done_chain["clips"][i]["references"] = _reference_counts(chain.clips[i])
        probed: dict[str, str | None] = {}
        for i, audio in enumerate(clip_audios):
            if audio is None:
                continue
            if audio["path"] not in probed:
                _sample_rate, channels = video_io.probe_audio_stream(Path(audio["path"]))
                probed[audio["path"]] = _mock_channels_used(channels)
            frames_i = int(layout.clip_frames[i])
            done_chain["clips"][i]["a2v"] = {
                "mask_value": 1.0 - float(audio["strength"]),
                "audio_latents": int(layout.clip_audio_latents[i]),
                "fixed_head_latents": int(layout.audio_overlap_latents[i - 1]) if i else 0,
                "start_sample": h3_chain_math.clip_audio_start_sample(int(audio["offset_frames"])),
                "required_samples": round(frames_i * h3_chain_math.H3_AUDIO_SAMPLE_RATE / int(chain.frame_rate)),
                "encoded_samples": None,
                "channels_used": probed[audio["path"]],
                "resampler": None,
                "encoder_tensors": None,
                "audio_output": "decoded",
                "mock": True,
            }
        v2v_layout = done_chain.pop("v2v", None)
        retake_layout = done_chain.pop("retake", None)
        done_chain["h3"] = {
            "overlap_frames": layout.overlap_frames,
            "inject_clean": 1.0,
            "decode": "once",
        }
        if chain.source_video is not None:
            # The worker's done.chain.v2v (after ``h3``, as the engine places
            # it): the layout's six keys plus the run's, the LTX mock's values.
            # No audio pipeline: nothing trimmed or faded, a SILENT handle.
            source_had_audio = bool(
                source_tail_path is not None and video_io.has_audio_stream(source_tail_path)
            )
            audio_handle_filename = self._write_placeholder_handle_wav(
                output_dir / "output_audio_handle.wav",
                total_frames=int(layout.total_frames),
                frame_rate=float(chain.frame_rate),
            )
            freeze_ka = int(layout.n_ctx_a) if source_had_audio else 0
            done_chain["v2v"] = {
                **v2v_layout,
                "context_frames": int(source_context_frames or layout.source_context_px),
                "freeze_ka": freeze_ka,
                "trimmed_px": int(layout.trim_px),
                "trimmed_audio_samples": 0,
                "audio_fade_in_samples": 0,
                "source_had_audio": source_had_audio,
                "audio_head_frozen": freeze_ka > 0,
                "decoded_frames_px": int(layout.total_frames),
                "audio_handle_filename": audio_handle_filename,
                "handle_context_seconds": round(int(layout.trim_px) / int(chain.frame_rate), 6),
            }
        if chain.retake is not None:
            # The worker's done.chain.retake: the layout's eight keys (nominal
            # n_tail_a) plus the run's, the LTX mock's names with audio_strength
            # in place of regenerate_audio. No freeze_proof: the mock has no
            # latents to prove a freeze with (the LTX mock's rule).
            strength = float(chain.retake.audio_strength)
            window_has_audio = bool(
                retake_window_path is not None
                and video_io.has_audio_stream(retake_window_path)
            )
            done_chain["retake"] = {
                **retake_layout,
                "audio_strength": strength,
                "source_had_audio": window_has_audio,
                "audio_frozen": bool(
                    window_has_audio
                    and (retake_layout["n_head_a"] > 0 or retake_layout["n_tail_a"] > 0)
                ),
                "muxed_original_waveform": bool(strength == 1.0 and window_has_audio),
                "decoded_frames_px": int(layout.total_frames),
            }
        images_used = sum(len(clip.conditioning_images) for clip in chain.clips)
        mock_facts: dict = {"mock": True, "images_used": images_used}
        # A pi-H3 chain: the single mock's ``pi_h3`` record (the real worker's
        # ``done.h3.pi_h3``, merged into ``chain.h3`` -> metadata["h3"]) and its
        # ``pi_h3_used`` echo.
        if chain.pi_h3 != "off":
            mock_facts["pi_h3"] = _mock_pi_h3_record(chain)
        # A latent anchor chain (台帳 §1-308): the real worker's
        # ``done.h3.latent_anchor`` (merged into ``chain.h3`` ->
        # metadata["h3"]["latent_anchor"]) and, from clip 1 on, each clip's
        # ``raw_latents_sha256`` (None, as the mock's ``latents_sha256``) and
        # ``latent_anchor``; the statistics are None.
        if chain.latent_anchor is not None:
            anchor_whole, anchor_clip = _mock_latent_anchor_records(chain)
            for record in done_chain["clips"][1:]:
                record["raw_latents_sha256"] = None
                record["latent_anchor"] = dict(anchor_clip)
            mock_facts["latent_anchor"] = anchor_whole
        chain_metadata = _chain_metadata({"chain": done_chain}, mock_facts)
        return GenerationOutcome(
            output_path=output_path,
            seed_used=seed,
            peak_vram_mb=peak,
            generation_mode="chain",
            backend=self.backend_label,
            chain_metadata=chain_metadata,
            pi_h3_used=chain.pi_h3 if chain.pi_h3 != "off" else None,
            sol_vae_used=self._mock_sol_vae_used() if chain.sol_vae else None,
            spark_h3_used=MOCK_SPARK_H3_USED if chain.spark_h3 else None,
        )


class H3Runner(LTXRunner):
    """Facade for the MiniMax H3 engine family (the class attributes are the
    only per-family facts; everything else is ``LTXRunner``'s, except
    :meth:`generate`, which also forwards the H3-only ``source_audio_path`` and
    ``reference_paths``, and :meth:`generate_chain`, which also forwards the
    H3-only ``clip_reference_paths``)."""

    _REAL_BACKEND_CLS = _RealBackendH3
    _MOCK_BACKEND_CLS = _MockBackendH3
    _MOCK_BACKEND_LABEL = MOCK_BACKEND_H3

    def _new_mock(self) -> _MockBackendH3:
        """2.3's mock construction plus the runner's descriptor as given (not
        read lazily here), for a Sol-H3-VAE job's ``sol_vae_used``."""
        mock = super()._new_mock()
        mock.descriptor = self._descriptor
        return mock

    def generate(
        self,
        request: GenerateRequest,
        output_dir: Path,
        progress_callback: ProgressCallback | None = None,
        conditioning_image_paths: list[Path] | None = None,
        lora_paths: list[ResolvedLora] | None = None,
        reference_video_path: Path | None = None,
        seed: int | None = None,
        outpaint_source_path: Path | None = None,
        inpaint_source_path: Path | None = None,
        inpaint_mask_path: Path | None = None,
        source_audio_path: Path | None = None,
        reference_paths: list[Path] | None = None,
    ) -> GenerationOutcome:
        """``LTXRunner.generate`` plus ``source_audio_path`` (single-generate
        A2V's resolved upload; ``None`` otherwise) and ``reference_paths``
        (Ref2VA's resolved uploads, one per ``request.references`` entry;
        ``None`` otherwise), passed to the backend."""
        if self._backend is None or not self._backend.loaded:
            self.load()
        assert self._backend is not None
        return self._backend.generate(
            request,
            output_dir=output_dir,
            progress_callback=progress_callback,
            conditioning_image_paths=conditioning_image_paths,
            lora_paths=lora_paths,
            reference_video_path=reference_video_path,
            seed=seed,
            outpaint_source_path=outpaint_source_path,
            inpaint_source_path=inpaint_source_path,
            inpaint_mask_path=inpaint_mask_path,
            source_audio_path=source_audio_path,
            reference_paths=reference_paths,
        )

    def generate_chain(
        self,
        chain_request,
        output_dir: Path,
        progress_callback: ProgressCallback | None = None,
        clip_conditioning_paths: list[list[Path]] | None = None,
        source_tail_path: Path | None = None,
        source_context_frames: int | None = None,
        source_audio_path: Path | None = None,
        retake_window_path: Path | None = None,
        end_source_path: Path | None = None,
        end_source_context_frames: int | None = None,
        end_source_strength: float | None = None,
        lora_paths: list[ResolvedLora] | None = None,
        reference_video_path: Path | None = None,
        seed: int | None = None,
        clip_reference_paths: list[list[Path]] | None = None,
        clip_source_audio_paths: list[Path | None] | None = None,
    ) -> GenerationOutcome:
        """``LTXRunner.generate_chain`` (the thirteen keywords every runner
        takes) plus ``clip_reference_paths`` (each clip's resolved Ref2VA
        uploads, one path list per clip in request order; ``None`` when no
        clip has references) and ``clip_source_audio_paths`` (each clip's own
        resolved source audio, one path or ``None`` per clip; ``None`` when no
        clip has one, 台帳 §1-120), passed to the backend. The thirteen-keyword
        contract of ``LTXRunner.generate_chain`` itself is unchanged:
        ``PipelineManager.run_chain_job`` adds each keyword only when a clip has
        references / its own source audio, and only an H3 chain can (both LTX
        families refuse ``clips[i].references`` and ``clips[i].source_audio``)."""
        if self._backend is None or not self._backend.loaded:
            self.load()
        assert self._backend is not None
        return self._backend.generate_chain(
            chain_request,
            output_dir=output_dir,
            progress_callback=progress_callback,
            clip_conditioning_paths=clip_conditioning_paths,
            source_tail_path=source_tail_path,
            source_context_frames=source_context_frames,
            source_audio_path=source_audio_path,
            retake_window_path=retake_window_path,
            end_source_path=end_source_path,
            end_source_context_frames=end_source_context_frames,
            end_source_strength=end_source_strength,
            lora_paths=lora_paths,
            reference_video_path=reference_video_path,
            seed=seed,
            clip_reference_paths=clip_reference_paths,
            clip_source_audio_paths=clip_source_audio_paths,
        )
