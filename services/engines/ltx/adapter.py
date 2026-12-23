"""LTX 2.3 pipeline adapter (engine family ``ltx``) — the only file that knows
about LTX 2.3 internals (spec §1.2, §4.4).

Two backends live behind one facade (:class:`LTXRunner`):

* ``_MockBackend`` — renders a short synthetic clip with PIL and encodes it to
  ``output.mp4`` with no GPU and no model weights. Used for tests and GPU-less
  development.
* ``_RealBackend`` — manages a persistent subprocess worker
  (``engine.worker``, launched as ``python -m engine.worker``) that runs
  inside the engine venv where the proven GGUF low-VRAM engine lives. It builds
  the model once, then serves jobs over a small JSON-lines protocol; the engine
  writes ``output.mp4`` directly to the shared output dir. This backend NEVER
  imports torch / ltx_* itself — those packages exist only in the engine venv,
  not the app venv.

Backend selection (``LTXRunner.load``):

* ``config.model.backend == "mock"`` -> always mock.
* ``config.model.backend == "real"`` -> always real (RuntimeError if the engine
  python / worker / model weights are unavailable).
* ``config.model.backend == "auto"`` (default) -> real when the engine python,
  worker script and all model paths exist, else mock.

IMPORTANT: torch / ltx_pipelines / ltx_core are NEVER imported in this file.
``import services.ltx_runner`` must keep working in the app ``.venv`` that has no
torch installed (the mock test path depends on this); the real backend defers
all engine work to the subprocess worker.

Everything outside this file — request schema, job layer, output layout — is
the same for both backends; they differ only in what ``GenerationOutcome``
reports: ``backend``, and the engine-reported fields (the ``*_used`` fields,
``peak_vram_reserved_mb``, ``inpaint``), which the mock leaves None.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw

import chain_math
from api.errors import feature_unsupported, lora_preprocess_conflict, model_incompatible
from api.models import (
    INPAINT_MIN_SOURCE_SIDE,
    GenerateChainRequest,
    GenerateRequest,
    round_up_128,
)
from config import AppConfig, log_file
from services import gpu_info, prompt_tokens, video_io
from services.base_models import BaseModelDescriptor, load_base_models
from services.engines.ltx.chain_rules import validate_ltx_chain
from services.engines.ltx.request_rules import LTX_REQUEST_RULES
from services.lora_registry import ResolvedLora
from services.low_vram import LowVramSettings, safe_memory_cleanup

logger = logging.getLogger("ltx.runner")

#: Model-management category -> the worker load-payload field it overrides.
#: THE mapping, not a copy of one: ``_RealBackend._build_load_payload`` reads
#: this dict to place both the descriptor's ``default_file`` and any selection
#: override, so a category that is not here cannot reach the worker at all.
#: Pinned to the base-model descriptor by a contract test (the descriptor's
#: category set must equal this key set), which is what keeps a new category in
#: a manifest from silently doing nothing.
SELECTION_FIELDS: dict[str, str] = {
    "transformer": "gguf_transformer_path",
    "text_encoder": "gguf_gemma_path",
    "video_vae": "component_video_vae_path",
    "audio": "component_audio_vae_path",
}

#: Fixed (non-selectable) descriptor assets this engine needs, in payload order.
#: ``component_video_vae_pruned_path`` is deliberately NOT here — it is optional
#: (see ``_build_load_payload``) while these three must exist.
REQUIRED_ASSETS: tuple[str, ...] = (
    "gemma_root",
    "spatial_upsampler_path",
    "component_text_projection_path",
)

#: LTX generation this adapter can actually run, as the first two segments of
#: the transformer's ``model_version`` (GGUF KV or safetensors ``__metadata__``;
#: "2.3.0" -> "2.3"). LTX 2.5 weights are
#: run by the sibling ``ltx25`` family; a 2.5 file chosen under a 2.3 base model
#: is refused by the dispatcher (``services.engines.check_kv``) before this
#: adapter is asked. Any other generation must fail loud at load time instead of
#: being handed to a worker that would mis-run it.
SUPPORTED_MODEL_VERSIONS: frozenset[str] = frozenset({"2.3"})

#: ``general.architecture`` value of every LTX weight file (2.3 and 2.5 alike).
LTX_ARCHITECTURE = "ltxv"


# --------------------------------------------------------------------------- #
# feature scope
# --------------------------------------------------------------------------- #

#: The 422 half of this engine's ``GenerateRequest`` field table: ``(field,
#: feature, is_non_default)`` — the SAME three-element shape the 2.5 adapter's
#: table has, so a reader comparing the two engines is comparing one form.
#:
#: THE DIRECTION IS THE OPPOSITE ONE, AND THAT IS WHY THIS TABLE EXISTS AT ALL.
#: ``keep_resident_embeddings`` names LTX 2.5's EmbeddingsProcessor — a
#: component 2.3's pipeline simply does not have — so here it is 2.3 that has to
#: say no.
#:
#: THE PREDICATE TESTS "DIFFERS FROM THE DEFAULT", exactly like every row of the
#: 2.5 table: the frontend sends the whole schema on every request, so refusing
#: a PRESENT field would make plain T2V impossible. The bare attribute read is
#: that test only while ``KEEP_RESIDENT_EMBEDDINGS_DEFAULT`` (api/models.py) is
#: falsy.
#:
#: TWO ROWS NOW, AND THE AUDIT CAME WITH THE SECOND ONE, as this comment used
#: to promise: from two rows on, "what does this engine do with field X" stops
#: being answerable by reading one tuple, so every ``GenerateRequest`` field now
#: has exactly one home in this table, :data:`IGNORED_FIELDS`,
#: :data:`HONOURED_FIELDS` or :data:`GOVERNED_FIELDS` — the 2.5 adapter's
#: four-way classification, held against ``GenerateRequest.model_fields`` by
#: tests/test_ltx_adapter_audit.py.
#:
#: The second row is ``alpha_gen`` (Alpha Gen, RGB video -> grey matte): the
#: ``alpha-gen`` IC-LoRA is trained for LTX 2.5, and the single full-size stage
#: it runs on is an engine25 driver. Same direction as the first row — a 2.5
#: thing 2.3 has to say no to — and the same predicate discipline: the field's
#: default is ``None``, so "is not None" IS "differs from the default".
REJECT_TABLE: tuple[tuple[str, str, Callable[[GenerateRequest], bool]], ...] = (
    ("keep_resident_embeddings", "keep_resident_embeddings",
     lambda r: r.keep_resident_embeddings),
    ("alpha_gen", "alpha_gen", lambda r: r.alpha_gen is not None),
    # MiniMax H3 only (VRAM 16GB mode). None (the family default) and False pass.
    ("vram16_mode", "vram16_mode", lambda r: r.vram16_mode is True),
    # MiniMax H3 only (single-generate A2V); LTX's A2V is the chain's
    # ``source_audio``. The field's default is None.
    ("source_audio", "source_audio", lambda r: r.source_audio is not None),
    # MiniMax H3 only (Ref2VA). The field's default is [].
    ("references", "references", lambda r: bool(r.references)),
    # MiniMax H3 only (the pi-H3 acceleration). The field's default is "off".
    ("pi_h3", "pi_h3", lambda r: r.pi_h3 != "off"),
    # MiniMax H3 only (the Sol-H3-VAE decoder). The field's default is False.
    ("sol_vae", "sol_vae", lambda r: r.sol_vae),
    # MiniMax H3 only (the Spark-H3 sparse attention). The field's default is
    # False; its two numbers are governed by it (:data:`GOVERNED_FIELDS`).
    ("spark_h3", "spark_h3", lambda r: r.spark_h3),
    # MiniMax H3 only (keeping the encoded reference latents). The field's
    # default is False.
    ("keep_reference_latents", "keep_reference_latents", lambda r: r.keep_reference_latents),
    # MiniMax H3 only (reading the text encoder once for several prompts). The
    # field's default is False.
    ("te_combined_read", "te_combined_read", lambda r: r.te_combined_read),
)

#: The 422 message for a feature that belongs to neither LTX: the generic one
#: below points at "the other LTX", which would be wrong here. Shared with the
#: 2.5 adapter's ``reject_unsupported``.
H3_ONLY_REFUSALS: dict[str, str] = {
    "vram16_mode": "VRAM 16GB mode は MiniMax H3 専用です。LTX では使えません。",
    "source_audio": "単発の A2V は MiniMax H3 専用です。LTX の A2V は Chained の音声で使えます。",
    "references": "参照素材（Ref2VA）は MiniMax H3 専用です。",
    "pi_h3": "pi-H3 は MiniMax H3 専用です。LTX では使えません。",
    "sol_vae": "Sol-H3-VAE は MiniMax H3 専用です。LTX では使えません。",
    "spark_h3": "Spark-H3 は MiniMax H3 専用です。LTX では使えません。",
    "keep_reference_latents": "参照素材の符号化結果の保持（keep_reference_latents）は MiniMax H3 専用です。LTX では使えません。",
    "te_combined_read": "テキストエンコーダーのまとめ読み（te_combined_read）は MiniMax H3 専用です。LTX では使えません。",
}

#: The chain twin of :data:`H3_ONLY_REFUSALS`, read by both LTX families'
#: ``reject_chain``: on the chain schema ``source_audio`` names a clip's own
#: A2V (``clips[i].source_audio``, 台帳 §1-120), so its sentence differs from
#: the single path's. The single ``reject_unsupported`` keeps the table above.
#: ``latent_anchor`` (台帳 §1-308) and ``overlap_pixel_frames`` are chain-only:
#: the single schema has no such field, so they have a sentence here and none above.
H3_ONLY_CHAIN_REFUSALS: dict[str, str] = {
    **H3_ONLY_REFUSALS,
    "source_audio": "クリップごとの A2V は MiniMax H3 専用です。LTX の A2V は Chained の音声で使えます。",
    "latent_anchor": "Latent anchor は MiniMax H3 専用です。LTX では使えません。",
    "overlap_pixel_frames": "クリップ間の重なり（overlap_pixel_frames）は MiniMax H3 専用です。LTX では使えません。",
}

#: The chain-only features both LTX families refuse (their ``CHAIN_REJECT_TABLE``
#: rows) WITHOUT publishing the name in ``unsupported_features``: the
#: operation panel shows their control only when the active base model
#: publishes ``constraints.chain.<feature>`` (MiniMax H3 alone does), so on LTX
#: the control is never drawn and the published lists stay as they were. The
#: invariant "every chain refusal is published" holds for the chain table minus
#: this set (tests/test_ltx25_adapter.py, tests/test_h3_chain_a2v_api.py).
#: Shared with the 2.5 adapter.
CHAIN_ONLY_CONSTRAINT_GATED: frozenset[str] = frozenset({"latent_anchor", "overlap_pixel_frames"})

#: The ignore half of the four-way classification: fields 2.3's
#: :meth:`_RealBackend.generate` never forwards to the worker, with the reason.
#: DECLARATIVE ONLY — unlike the 2.5 adapter's table, nothing logs these (adding
#: a log line would change a shipped engine's behaviour for an audit's sake).
#: Only the default case is pinned: ``pipeline="distilled"`` forces
#: ``guidance_scale == 1.0`` in this family's ``REQUEST_RULES``
#: (services/engines/ltx/request_rules.py), checked by
#: ``services.engines.validate_for_family``.
#: ``pipeline="two_stage_hq"`` (with any guidance_scale) passes validation and
#: is then silently ignored by 2.3.
IGNORED_FIELDS: dict[str, str] = {
    "guidance_scale": (
        "never sent to the worker; the distilled pipeline runs without "
        "classifier-free guidance"
    ),
    "pipeline": (
        "never sent to the worker; the pipeline kind comes from config "
        "(model.pipeline_type), not from the request"
    ),
    # MiniMax H3's schedule shifts (video / audio). LTX's schedule has no
    # such knob; the guidance_scale precedent — a concept this engine does not
    # have is ignored, not refused.
    "shift_video": "never sent to the worker; LTX's schedule has no shift knob",
    "shift_audio": "never sent to the worker; LTX's schedule has no shift knob",
}

#: Fields 2.3 ACTS ON. Most are plain ``request.<field>`` reads in
#: :meth:`_RealBackend.generate`'s payload builder; ``loras`` /
#: ``reference_video_id`` arrive as the orchestrator-resolved ``lora_paths`` /
#: ``reference_video_path`` keyword arguments; ``crop_output`` and
#: ``embed_mp4_metadata`` are app-side post-processing of the finished mp4
#: (``crop_output`` inside ``generate``, the recipe embed in
#: ``PipelineManager._embed_recipe``).
HONOURED_FIELDS: frozenset[str] = frozenset(
    {
        "prompt",
        "width",
        "height",
        "num_frames",
        "frame_rate",
        "seed",
        # Rides the payload as ``num_steps``.
        "num_inference_steps",
        "conditioning_images",
        "crop_output",
        "embed_mp4_metadata",
        # Dynamic Prompts: app-side preprocessing before validation / runner dispatch.
        "dynamic_prompts_enabled",
        "dynamic_prompts_link_seed",
        "dynamic_prompts_write_template",
        "loras",
        "reference_video_id",
        "conditioning_attention_strength",
        "reference_video_strength",
        "attention_backend",
        "block_swap_prefetch",
        "keep_resident",
        # Keeping the text encoder's conditioning between jobs; rides the payload
        # only when true (an absent key = off).
        "keep_text_conditioning",
        "fused_gguf_dequant_kernel",
        "vae_mode",
        "outpaint",
        "inpaint",
        # The non-CFG negative prompt (NAG / VSF), one feature in seven fields.
        "nag_enabled",
        "negative_prompt",
        "nag_scale",
        "nag_tau",
        "nag_alpha",
        "neg_method",
        "vsf_scale",
    }
)

#: ``field -> the field that governs it``: sub-parameters inert unless a
#: refused governor is non-default. The two Spark-H3 numbers (MiniMax H3's):
#: inert without ``spark_h3`` (refused above), so sent alone they pass.
GOVERNED_FIELDS: dict[str, str] = {
    "spark_h3_topk_ratio": "spark_h3",
    "spark_h3_full_steps": "spark_h3",
}

#: The chain schema's own table, same shape and same discipline as
#: :data:`REJECT_TABLE`. A SECOND table rather than a reuse of the first, for
#: the reason the 2.5 adapter keeps two: the two schemas are different objects,
#: and one table forced to serve both would need a per-schema exception list.
CHAIN_REJECT_TABLE: tuple[
    tuple[str, str, Callable[[GenerateChainRequest], bool]], ...
] = (
    ("keep_resident_embeddings", "keep_resident_embeddings",
     lambda r: r.keep_resident_embeddings),
    # MiniMax H3 only (VRAM 16GB mode), the single path's row on the chain
    # schema. None (the family default) and False pass.
    ("vram16_mode", "vram16_mode", lambda r: r.vram16_mode is True),
    # MiniMax H3 only (Ref2VA per clip). A clip's default is []. LAST, so the
    # existing first-offender order is unchanged; ``clips`` is also honoured
    # (the prompts, lengths and clip-0 images) — the same overlap LTX 2.5's
    # audit allows (2.3 has no such audit).
    ("clips", "references", lambda r: any(clip.references for clip in r.clips)),
    # MiniMax H3 only (a clip's own A2V, 台帳 §1-120). A clip's default is None.
    # LAST, for the same reason; the feature name is the single path's
    # ``source_audio`` (already published), the sentence the chain's
    # (:data:`H3_ONLY_CHAIN_REFUSALS`).
    ("clips", "source_audio", lambda r: any(clip.source_audio is not None for clip in r.clips)),
    # MiniMax H3 only (the pi-H3 acceleration), the single path's row on the
    # chain schema. The field's default is "off". LAST, for the same reason.
    ("pi_h3", "pi_h3", lambda r: r.pi_h3 != "off"),
    # MiniMax H3 only (the Sol-H3-VAE decoder), the single path's row on the
    # chain schema. The field's default is False. LAST, for the same reason.
    ("sol_vae", "sol_vae", lambda r: r.sol_vae),
    # MiniMax H3 only (the Spark-H3 sparse attention), the single path's row
    # on the chain schema. The field's default is False. LAST, for the same
    # reason.
    ("spark_h3", "spark_h3", lambda r: r.spark_h3),
    # MiniMax H3 only (keeping the encoded reference latents). The field's
    # default is False. LAST, for the same reason.
    ("keep_reference_latents", "keep_reference_latents", lambda r: r.keep_reference_latents),
    # MiniMax H3 only (reading the text encoder once for several prompts). The
    # field's default is False. LAST, for the same reason.
    ("te_combined_read", "te_combined_read", lambda r: r.te_combined_read),
    # MiniMax H3 only (the chain's latent anchor, 台帳 §1-308). The field's
    # default is None. LAST, for the same reason. Chain-only and gated by
    # ``constraints.chain.latent_anchor``, so its name is NOT published
    # (:data:`CHAIN_ONLY_CONSTRAINT_GATED`).
    ("latent_anchor", "latent_anchor", lambda r: r.latent_anchor is not None),
    # MiniMax H3 only (the clip overlap in pixel frames; LTX's is
    # ``overlap_frames``). The field's default is None. LAST, and not published,
    # as the row above.
    ("overlap_pixel_frames", "overlap_pixel_frames", lambda r: r.overlap_pixel_frames is not None),
)

#: Everything GET /models publishes as this engine's ``unsupported_features``.
#: DERIVED from :data:`REJECT_TABLE` rather than transcribed — the same
#: machinery the 2.5 adapter uses — so the published list and the 422 can never
#: disagree.
UNSUPPORTED_FEATURES: tuple[str, ...] = tuple(
    feature for _field, feature, _pred in REJECT_TABLE
)

#: This family's numeric request rules (8n+1, the 64 multiple, the distilled
#: 8 steps / CFG 1.0) — shared with LTX 2.5, so the table lives in its own
#: module. Applied by ``services.engines.validate_for_family`` and published by
#: ``GET /models`` as ``constraints``.
REQUEST_RULES = LTX_REQUEST_RULES

#: The chain twin: LTX's numeric rules for ``POST /generate/chain`` (shared with
#: LTX 2.5), applied by ``services.engines.validate_chain_for_family``.
validate_chain = validate_ltx_chain


def count_prompt_tokens(
    texts: list[str],
    *,
    assets: Callable[[str], Path],
    text_encoder: Callable[[], Path],
) -> list[int]:
    """Token count of each prompt as the LTX 2.3 text encoder sees it.

    The pinned ltx-core strips the prompt and lets the Gemma 3 tokenizer
    (``assets.gemma_root``) add its BOS, so the count includes the BOS (an
    empty prompt is 1). Compared with :data:`REQUEST_RULES`'
    ``prompt_token_limit``. ``text_encoder`` is unused (the tokenizer is a
    fixed asset). Dispatched by ``services.engines.count_prompt_tokens``.
    """
    tokenizer = prompt_tokens.tokenizer_file(assets("gemma_root") / "tokenizer.json")
    encodings = tokenizer.encode_batch([t.strip() for t in texts], add_special_tokens=True)
    return [len(e.ids) for e in encodings]


def reject_unsupported(request: GenerateRequest) -> None:
    """422 the first out-of-scope field of ``request``.

    The MIRROR IMAGE of :func:`services.engines.ltx25.adapter.reject_unsupported`,
    including the first-offender-wins rule: listing every offender would read as
    a to-do list when in practice one control was left on. Called from the API
    layer through :func:`services.engines.reject_unsupported`, so a refusal
    costs no worker round-trip and no job record.

    The message points the other way: it names LTX 2.5 as the base model to
    switch TO — except for a MiniMax H3 feature (:data:`H3_ONLY_REFUSALS`),
    which neither LTX runs.
    """
    for field, feature, is_non_default in REJECT_TABLE:
        if is_non_default(request):
            if feature in H3_ONLY_REFUSALS:
                raise feature_unsupported(feature, detail=H3_ONLY_REFUSALS[feature])
            raise feature_unsupported(
                feature,
                detail=(
                    f"LTX 2.3は{feature}に対応していません"
                    f"(リクエストの{field}が既定値ではありません)。"
                    "この機能を使うにはベースモデルに「LTX 2.5」を選んでください。"
                ),
            )


def reject_chain(request: GenerateChainRequest) -> None:
    """422 the first out-of-scope field of a chain ``request``.

    The chain twin of :func:`reject_unsupported`, with the same table discipline
    and the same first-offender rule; see :data:`CHAIN_REJECT_TABLE`. A MiniMax
    H3 feature gets its own message (:data:`H3_ONLY_CHAIN_REFUSALS`), as on the
    single path.
    """
    for field, feature, is_non_default in CHAIN_REJECT_TABLE:
        if is_non_default(request):
            if feature in H3_ONLY_CHAIN_REFUSALS:
                raise feature_unsupported(feature, detail=H3_ONLY_CHAIN_REFUSALS[feature])
            raise feature_unsupported(
                feature,
                detail=(
                    f"LTX 2.3の連結生成(Chained)は{feature}に対応していません"
                    f"(リクエストの{field}が既定値ではありません)。"
                    "この機能を使うにはベースモデルに「LTX 2.5」を選んでください。"
                ),
            )


def _minor_version(version: str) -> str:
    """``"2.5.0"`` -> ``"2.5"`` (the patch segment never selects an engine)."""
    return ".".join(version.strip().split(".")[:2])


def check_kv(category: str, name: str, kv: dict[str, str]) -> None:
    """Rule on the engine KV of a model about to be loaded (§2.2).

    ``kv`` is the GGUF header's KV for a ``.gguf``; for a quantized
    ``.safetensors`` transformer (accepted schemes:
    ``sft_quant_format.SCHEME_TABLE``) the precheck derives the same two keys
    from the ``__metadata__`` (``general.architecture`` = ``ltxv`` once the
    layout check passed, ``model_version`` verbatim), so one ruling covers both
    formats.

    The two-step contract, judged ONLY for the ``transformer`` category (the
    file that defines the generation; VAEs and text encoders carry no such
    stamp and are not gated here):

    1. ``general.architecture`` — the engine FAMILY. Anything other than
       ``ltxv`` is a different model lineage entirely and is refused (422).
    2. ``model_version`` — the LTX generation. Only
       :data:`SUPPORTED_MODEL_VERSIONS` can be run by this engine. The
       dispatcher (``services.engines.check_kv``) matches the file's
       generation against the chosen base model's family BEFORE this function
       is reached, so this branch is the backstop for a file whose family the
       dispatcher could not determine.

    A MISSING key is a WARNING, not a refusal: both keys are present in every
    file the project's own converter produces, but a hand-made or third-party
    GGUF (or a safetensors without ``__metadata__.model_version``) may lack them, and rejecting all of those would be a bigger regression
    than letting the engine's own loader have the last word (design §2.2).

    ``kv`` comes from ``services.model_registry.precheck_model_file`` — the
    header was already read there, so this function does no file I/O.
    """
    if category != "transformer":
        return
    architecture = (kv.get("general.architecture") or "").strip()
    if not architecture:
        logger.warning(
            "model '%s' declares no general.architecture in its header metadata; "
            "loading it anyway (the engine's own loader has the last word).",
            name,
        )
    elif architecture != LTX_ARCHITECTURE:
        raise model_incompatible(
            category,
            name,
            detail=(
                f"'{architecture}'系のモデルです。LTXエンジンは"
                f"'{LTX_ARCHITECTURE}'のみ扱えます。"
            ),
        )
    version = (kv.get("model_version") or "").strip()
    if not version:
        logger.warning(
            "model '%s' declares no model_version in its header metadata; loading "
            "it anyway (assuming it matches this engine's LTX generation).",
            name,
        )
        return
    if _minor_version(version) not in SUPPORTED_MODEL_VERSIONS:
        raise model_incompatible(
            category,
            name,
            detail=(
                f"このtransformerはltxv {version}です。LTX 2.3エンジンが扱えるのは"
                f"ltxv {'/'.join(sorted(SUPPORTED_MODEL_VERSIONS))}系のみです。"
            ),
        )


def resolve_seed(requested: int) -> int:
    """Resolve a request seed to the concrete value actually used.

    ``requested >= 0`` is used verbatim; a negative (``-1`` random) request draws
    a fresh 31-bit seed. This is the SINGLE resolution point shared by the
    backends and :class:`services.pipeline_manager.PipelineManager`, so the seed
    logged at job start is byte-identical to the seed the backend runs with.
    """
    return requested if requested >= 0 else random.randint(0, 2**31 - 1)

# Friendly labels for the coarse chain-progress stages the engine emits
# (worker.py _progress -> chain_pipeline progress("stage1"|"tile"|"decode")).
# ``index`` counts units (segments / tiles / encode steps; how each stage
# counts: ``_RealBackend._COMPLETED_COUNT_STAGES``), not denoise steps, so the
# reported rate is honestly "units/s" for that stage, not raw it/s.
_CHAIN_STAGE_LABELS: dict[str, tuple[str, str]] = {
    "stage1": ("stage-1 denoise", "segment"),
    "tile": ("stage-2 tiled upsample", "tile"),
    "decode": ("VAE decode", "step"),
    # Chain text-encode marker + per-step denoise stages emitted by the
    # worker's tqdm shim (engine/progress_shim.py).
    "encode": ("text encode", "step"),
    "stage1_denoise": ("stage-1 denoise", "step"),
    "stage2_denoise": ("stage-2 denoise", "step"),
    "denoise": ("denoise", "step"),
}

# Per-step denoise stages: their ``index`` is the 1-based count of
# COMPLETED steps (the tqdm shim emits AFTER each step). Their step/total pass
# straight through to the ProgressCallback. How the coarse stages count: see
# ``_RealBackend._COMPLETED_COUNT_STAGES``.
_STEP_STAGES = frozenset({"stage1_denoise", "stage2_denoise", "denoise"})

# Don't log every event — a denoise runs steps quickly and the stage-2 tile
# count can be large. Emit the first event of a stage, its final event, and at
# most one line per this interval in between.
_STAGE_LOG_MIN_INTERVAL_S = 2.0


def _log_stage_progress(
    prefix: str,
    label: str,
    unit: str,
    done: int,
    total: int,
    state: dict[str, dict],
    key: str,
    it_s: float | None = None,
) -> None:
    """Emit a rate-limited INFO line for one progress event.

    ``done`` is the number of COMPLETED units (see
    ``_RealBackend._COMPLETED_COUNT_STAGES``). ``state`` is caller-owned
    scratch (one dict per event-read loop) holding per-``key`` timing so
    throughput can be measured across events without a class attribute;
    events with an outer position key per segment/tile/clip so their timing
    (and the started line) resets each outer unit. ``it_s``
    (worker-measured steps/s, when present) wins over the locally computed
    arrival rate. Pure logging — never touches the numeric/progress path.
    """
    now = time.monotonic()
    st = state.get(key)
    if st is None:
        state[key] = {"t0": now, "last_t": now, "last_done": done}
        if total <= 1:
            logger.info("%s %s started", prefix, label)
        else:
            logger.info("%s %s started (%d %ss)", prefix, label, total, unit)
        return
    is_last = done >= total
    if not is_last and (now - st["last_t"]) < _STAGE_LOG_MIN_INTERVAL_S:
        return
    if it_s is not None:
        rate = float(it_s)
    else:
        dt = now - st["last_t"]
        dd = done - st["last_done"]
        rate = dd / dt if dt > 0 else 0.0
    elapsed = now - st["t0"]
    logger.info(
        "%s %s %d/%d %ss (%.2f %s/s, %.1fs elapsed)",
        prefix, label, done, total, unit, rate, unit, elapsed,
    )
    st["last_t"] = now
    st["last_done"] = done


def _progress_frac(
    stage: str | None,
    done: int,
    total: int,
    outer_index: int | None,
    outer_total: int | None,
    *,
    chain: bool,
    one_stage: bool = False,
) -> float | None:
    """Map one worker progress event to the coarse job fraction (0..1).

    Chain milestones: 0.05..0.50 stage 1, 0.50..0.90 stage 2, 0.95 decode;
    per-step events interpolate WITHIN those bands using the segment/tile
    position (``outer_index``/``outer_total``) the shim attaches, so the
    fraction moves every denoise step. Returns None for unknown stages (the
    caller keeps the last fraction — an unknown stage must never yank the bar
    around).

    ``one_stage`` (single generate): the job runs Stage 1 alone at full
    size (Alpha Gen's default), so there is no Stage-2 band to leave room for
    and ``stage1_denoise`` fills 0.06..0.90 instead of 0.06..0.50.

    ``one_stage`` on a chain (MiniMax H3's): one band, no Stage 2. Each clip's
    ``encode`` holds the bar at its clip's start (``0.05 + 0.85 *
    outer_index/outer_total``; H3's encode step count depends on the clip, so
    this branch does not read the step), ``stage1_denoise`` fills 0.05..0.90
    across all clips, and the one ``decode`` of the whole timeline moves it
    0.90..0.99 so a long decode does not look stalled.
    """
    step = done / total if total > 0 else 0.0
    if outer_total:
        try:
            outer_step = (int(outer_index or 0) + step) / int(outer_total)
        except (TypeError, ValueError):
            outer_step = step
    else:
        outer_step = step
    if chain and one_stage:
        if stage == "encode":
            if outer_total:
                try:
                    return 0.05 + 0.85 * (int(outer_index or 0) / int(outer_total))
                except (TypeError, ValueError):
                    pass
            return 0.05
        if stage == "stage1_denoise":
            return 0.05 + 0.85 * outer_step
        if stage == "decode":
            return 0.90 + 0.09 * step
        return None
    if chain:
        if stage == "encode":
            return 0.04
        if stage == "stage1":
            return 0.05 + 0.45 * step
        if stage == "stage1_denoise":
            return 0.05 + 0.45 * outer_step
        if stage == "tile":
            return 0.50 + 0.40 * step
        if stage == "stage2_denoise":
            return 0.50 + 0.40 * outer_step
        if stage == "decode":
            return 0.95
        return None
    # Single generate: 0.05 is emitted before dispatch and 0.90/1.0 after the
    # terminal done; the denoise steps fill the space between.
    if stage == "encode":
        return 0.06
    if stage == "stage1_denoise":
        return 0.06 + (0.84 if one_stage else 0.44) * step
    if stage == "stage2_denoise":
        return 0.50 + 0.35 * step
    return None


# (current_step, total_steps, progress 0..1[, stage]). ``stage`` names the
# pipeline phase of per-step events ("stage1_denoise" / "stage2_denoise" /
# "encode" / coarse chain stages); callbacks MUST declare it with a None
# default — the milestone calls of both backends pass only 3 args.
# Chain stage-1 events ADDITIONALLY pass ``clip=``/``clip_count=`` keywords
# (1-based clip position / clip total: from the worker's outer_index /
# outer_total on per-step events, from index / total on the coarse
# ``stage1`` event); they are only passed when known, so callbacks MUST
# declare them with None defaults too (all other events omit them).
ProgressCallback = Callable[..., None]

# Mock backend identifier surfaced in logs / status / metadata.
MOCK_BACKEND = "mock"
# Real backend identifier surfaced in metadata.
REAL_BACKEND = "ltx-distilled"


def _resolve_reference_preprocess(lora_paths: list[ResolvedLora]) -> str:
    """Derive the single control-preprocess kind for the one reference video
    from the resolved loras of a job.

    ``lora_paths`` entries are ``ResolvedLora`` (``path``, ``strength``,
    ``preprocess``, ``audio_strength``; see
    ``services.lora_registry.LoraRegistry.resolve``) — index access (``lp[2]``)
    so plain 3-tuples from test call sites are also accepted. All-``"none"``
    (reference-only adapters, or no loras) -> ``"none"``. Exactly one
    non-``"none"`` kind -> that kind. More than one distinct kind is a
    conflict: a single uploaded reference video can only be converted into ONE
    control signal, so this raises ``api.errors.lora_preprocess_conflict``
    -- the same check the API layer (``api/generate.py`` /
    ``api/generate_chain.py``) performs up front; this is the defensive
    re-check at the runner hop.
    """
    kinds = {lp[2] for lp in lora_paths if lp[2] != "none"}
    if len(kinds) > 1:
        raise lora_preprocess_conflict(sorted(kinds))
    return next(iter(kinds)) if kinds else "none"


def _lora_payload_entry(lp) -> dict:
    """One worker-payload lora dict: ``{"path", "strength"}`` plus
    ``"audio_strength"`` when the resolved entry carries one.

    Index access (``lp[0]``/``lp[1]``) + ``getattr(lp, "audio_strength", None)``
    so a plain 3-tuple (test call sites, no ``audio_strength`` field at all)
    also works — only a real ``ResolvedLora`` with a non-None
    ``audio_strength`` adds the key, so a no-audio job's lora dicts carry no
    ``audio_strength`` key at all.
    """
    entry = {"path": str(lp[0]), "strength": float(lp[1])}
    audio_strength = getattr(lp, "audio_strength", None)
    if audio_strength is not None:
        entry["audio_strength"] = float(audio_strength)
    return entry


@dataclass
class GenerationOutcome:
    output_path: Path
    seed_used: int
    peak_vram_mb: int | None
    generation_mode: str  # "t2v" | "i2v" | "chain"
    backend: str = MOCK_BACKEND
    # Masked AV-latent chain: junction pixel-frame indices + full geometry
    # (from chain_math / the engine). None for single-clip generate.
    chain_metadata: dict | None = None
    # Acceleration: the attention backend the engine ACTUALLY ran with
    # ("sdpa" | "sage" | "sage->sdpa" when it fell back). Reported by the
    # worker's terminal ``done`` event and carried to metadata.json exactly like
    # ``seed_used``, so "the request said sage" and "sage actually ran" can never
    # silently diverge (the fp8 "displayed but not applied" trap). None on the
    # mock backend and whenever the ``done`` event omits the key.
    attention_used: str | None = None
    # Acceleration: whether block-swap prefetch ACTUALLY ran ("off" | "on" |
    # "on->off" when it fell back to the synchronous path). Reported by the
    # worker's terminal ``done`` event and carried to metadata.json exactly like
    # ``attention_used``. None on the mock backend and whenever the ``done``
    # event omits the key.
    block_swap_prefetch_used: str | None = None
    # Acceleration: whether the cross-job CPU-skeleton cache ACTUALLY stayed
    # resident for this job ("off" | "on" | "on->off" when a worker-side guard
    # auto-downgraded it — see engine/worker.py's ``_resolve_keep_resident``).
    # Same relay discipline as ``block_swap_prefetch_used``: the worker's
    # terminal ``done`` event carries it into metadata.json, which is the ONLY
    # way to tell "the request asked for it" from "it actually ran" without
    # reading worker logs. None on the mock backend and whenever the ``done``
    # event omits the key.
    keep_resident_used: str | None = None
    # Acceleration, LTX 2.5 ONLY: whether the EmbeddingsProcessor's CPU
    # state dict actually stayed resident for this job ("off" | "on"; there is
    # no degrade path, so the third value ``keep_resident_used`` can take never
    # appears). Always None on THIS engine — 2.3's worker has no such key
    # because it has no such component, and None is the honest answer to a
    # question the engine was never asked. Same relay discipline otherwise.
    keep_resident_embeddings_used: str | None = None
    # Acceleration: whether the fused Triton GGUF dequantization kernel ACTUALLY
    # ran for this job ("off" | "on" | "on->off" when it was requested but never
    # applied — Triton unavailable, a kernel exception latched the fallback, the
    # first-call self-check mismatched, or no eligible tensor existed). Same
    # relay discipline as ``block_swap_prefetch_used``. None on the mock backend
    # and whenever the ``done`` event omits the key.
    fused_gguf_dequant_kernel_used: str | None = None
    # Acceleration: which video VAE decoder ACTUALLY ran for this job ("off" =
    # the stock decoder, "on" = the pruned PrunaVAED one, "on->off" when it was
    # requested but its weight file was absent so the stock decoder ran). Same
    # relay discipline as ``block_swap_prefetch_used``, but note this is the one
    # acceleration field whose "on" CHANGES THE PIXELS — which is exactly why
    # recording what actually ran matters here more than anywhere else. None on
    # the mock backend and whenever the ``done`` event omits the key.
    # LTX 2.5 only: the vocabulary differs there — the value is
    # the REAL NAME of the video VAE decoder that was loaded ("conv" / "diff"),
    # not a PrunaVAED on/off echo like the 2.3 description above.
    vae_mode_used: str | None = None
    # Acceleration, MiniMax H3 ONLY: whether the denoise ran in VRAM 16GB mode
    # ("off" | "on"). Same relay discipline as ``block_swap_prefetch_used``.
    # Always None on LTX (the field is refused there) and on the mock backend.
    vram16_mode_used: str | None = None
    # Acceleration, MiniMax H3 ONLY: which pi-H3 ran (the choice: "4steps" |
    # "2steps" for v1.0, "v15_4steps" | "v15_2steps" for v1.5),
    # reported by the worker's ``done`` event for a pi-H3 job only (the H3 mock
    # echoes the request's choice). None for every other job, and then
    # metadata.json carries no ``pi_h3_used`` key at all.
    pi_h3_used: str | None = None
    # Acceleration, MiniMax H3 ONLY: whether the Sol-H3-VAE decoder ran ("on")
    # or the job fell back to the stock video decoder because the file was not
    # there or the latents were above ``engine_h3/sol_vae.py``'s
    # ``MAX_LATENT_TOKENS`` ("on->off"), reported by the worker's ``done`` event for a
    # ``sol_vae`` job only (the H3 mock decides it from the asset's file). None
    # for every other job, and then metadata.json carries no ``sol_vae_used``.
    sol_vae_used: str | None = None
    # Acceleration, MiniMax H3 ONLY: whether Spark-H3 thinned any evaluation
    # ("on") or none ("on->off": the kit was unusable, the full steps covered
    # every step, or the sequence was short), reported by the worker's ``done``
    # event for a ``spark_h3`` job only (the H3 mock always says "on->off").
    # None for every other job, and then metadata.json carries no
    # ``spark_h3_used``.
    spark_h3_used: str | None = None
    # Acceleration: torch.cuda.max_memory_reserved() in MB, reported alongside
    # peak_vram_mb (which is max_memory_allocated-based and cannot see
    # allocator-reserved-but-unallocated growth from stream-separate pools).
    # Additive — does not replace peak_vram_mb. None on the mock backend and
    # whenever the ``done`` event omits the key.
    peak_vram_reserved_mb: int | None = None
    # LTX 2.5 only, single-job generation: the worker's own
    # engine25-specific facts (encode_fps/video_chunks/tiling/size_bytes/phases,
    # or an outpaint job's larger dict) — relayed verbatim into metadata.json.
    # A chain rides the same facts inside chain_metadata["ltx25"] instead, so
    # this field stays None there too. None on the mock backend and on LTX 2.3.
    ltx25: dict | None = None
    # Inpainting: the engine's own ``inpaint`` block — geometry,
    # blend settings, VRAM peaks, the audio record and ``mask_proof``. Relayed
    # verbatim from the worker's terminal ``done`` event and merged with the
    # app's provenance in ``pipeline_manager._write_metadata``.
    #
    # WHY THIS FIELD EXISTS WHEN OUTPAINTING HAS NO TWIN. Outpainting's engine
    # meta is deliberately not carried here: everything it says can also be
    # derived from the request, so the app writes its own record and the
    # relay would be redundant. Inpainting's cannot — ``mask_proof`` (how many
    # mask frames were decoded, what fraction of the canvas was white, what
    # fraction the dilation reached) is a measurement of a FILE, and it is the
    # only evidence that the mask reached the model at all. The mock backend
    # cannot fabricate it, which is the point.
    inpaint: dict | None = None
    # MiniMax H3 only: the worker's own facts (``h3`` = phases and quant
    # backends, plus the shifts and commit figures the adapter gathers from
    # the top level of its ``done`` event) — relayed into metadata.json as
    # ``metadata["h3"]``, the same route ``ltx25`` takes. None on LTX and on
    # the mock.
    h3: dict | None = None
    # LTX 2.3 only, ``keep_text_conditioning`` jobs only: the worker's own record
    # (``te_cache`` hit/miss per prompt, ``conditioning_sha256``) — relayed
    # verbatim from the ``done`` event's top level (a chain carries it inside
    # ``chain_metadata["ltx23"]`` instead) into metadata.json as
    # ``metadata["ltx23"]``. None for every other job; a chain's record
    # still reaches metadata.json's top level, from ``chain_metadata``.
    ltx23: dict | None = None


class LTXRunner:
    """Facade around the LTX pipeline; delegates to a mock or real backend.

    Public contract: ``LTXRunner(config, low_vram)``, properties
    ``loaded`` / ``pipeline_type``, methods ``load`` / ``unload`` /
    ``generate(...) -> GenerationOutcome``.

    ``descriptor`` (keyword) is the BASE MODEL this runner serves — where
    every fixed weight path comes from. The app injects the one it loaded at
    startup (``AppContext.base_models``); omitted, it is read lazily from
    ``config.manifest_dir`` so the standalone constructions (tests,
    outputs/ drivers) work without it. Switching base model at runtime is
    ``PipelineManager``'s job (``_point_runner_at``): within one engine family
    it calls :meth:`set_descriptor`; across families it builds a new runner of
    the target family's class.
    """

    # ------------------------------------------------------------------ seams
    # The three attributes below are THE override points a sibling engine
    # family subclasses this facade through; every one of them holds the
    # LTX 2.3 value here. The two backend classes are bound after both are
    # defined (they are declared further down this module) — see the
    # assignment block right after ``_RealBackend``.

    #: The real backend class this family spawns. Also the holder of
    #: :data:`REQUIRED_ASSETS` and of the engine-dir / engine-python resolution
    #: this facade's availability probe consults, so a family declares those
    #: facts ONCE, on its backend.
    _REAL_BACKEND_CLS: type
    #: The GPU-less backend class. LTX 2.5 deliberately REUSES 2.3's — a second
    #: synthetic-clip renderer would be a copy with nothing to say. Only the
    #: label below differs.
    _MOCK_BACKEND_CLS: type
    #: ``GenerationOutcome.backend`` the mock reports. The one thing that must
    #: differ per family, so a metadata.json says WHICH engine's mock ran.
    _MOCK_BACKEND_LABEL: str = MOCK_BACKEND

    def __init__(
        self,
        config: AppConfig,
        low_vram: LowVramSettings,
        descriptor: BaseModelDescriptor | None = None,
    ):
        self.config = config
        self.low_vram = low_vram
        self._descriptor = descriptor
        self._backend: _MockBackend | _RealBackend | None = None
        # Acceleration capability probe result (see ``sage_available``); None
        # until the first read, then cached for the process lifetime.
        self._sage_probe_cache: bool | None = None
        # The same for Spark-H3 (see ``spark_h3_available``).
        self._spark_h3_probe_cache: bool | None = None

    @property
    def descriptor(self) -> BaseModelDescriptor:
        """The base-model descriptor backing this runner.

        Resolved lazily (never in ``__init__``) so merely constructing a runner
        — which several capability probes do — reads no files: a caller that
        only asks ``sage_available`` must not fail because the manifests are
        unreadable. The lazy default is the FIRST declared descriptor, matching
        ``ModelRegistry.default_base_model``.
        """
        if self._descriptor is None:
            self._descriptor = next(iter(load_base_models(self.config.manifest_dir).values()))
        return self._descriptor

    def set_descriptor(self, descriptor: BaseModelDescriptor) -> None:
        """Point this runner at ANOTHER base model.

        The backend captured its descriptor when it was constructed
        (``_RealBackend.__init__``) and builds every weight path in its load
        payload from it, so re-pointing the runner has to DISCARD the backend,
        not just swap a field — otherwise the next load would send the old base
        model's paths. Dropping it also re-runs :meth:`_select_backend`, which
        is correct: whether the REAL stack is available is a question about the
        new base model's files, not the old one's.

        Any live pipeline is unloaded first (a base-model change is by
        definition a worker rebuild). Re-pointing at the base model already in
        effect is a cheap no-op — it must not tear down a loaded worker.
        """
        if self._descriptor is not None and self._descriptor.id == descriptor.id:
            self._descriptor = descriptor
            return
        self.unload()
        self._descriptor = descriptor
        self._backend = None

    @property
    def loaded(self) -> bool:
        return self._backend is not None and self._backend.loaded

    @property
    def pipeline_type(self) -> str:
        return self.config.model.pipeline_type

    # Not read anywhere in this repository. Exposes the active backend's
    # ``pipeline`` attribute, which both backends keep at None (the real
    # engine lives in the worker process).
    @property
    def pipeline(self):
        return getattr(self._backend, "pipeline", None)

    # ------------------------------------------------------------------ load

    def load(self, selection: dict[str, str] | None = None) -> None:
        """Load the pipeline. ``selection`` (model management) maps a category
        (services.model_registry.CATEGORIES) to an ABSOLUTE weight path; absent
        categories / a None selection use the base-model descriptor's
        ``default_file``, so the no-argument call loads the base model's
        defaults."""
        if self._backend is not None and self._backend.loaded:
            return
        if self._backend is None:
            self._backend = self._select_backend()
        self._backend.load(selection=selection)

    def unload(self) -> None:
        if self._backend is None:
            return
        self._backend.unload()

    # -------------------------------------------------------------- generate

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
    ) -> GenerationOutcome:
        """``outpaint_source_path``: the ORIGINAL uploaded video
        for an outpainting job. ``reference_video_path`` already points at the
        green-padded canvas pipeline_manager built from it; this second path is
        what the engine reads the frozen-guidance AUDIO from, because the canvas
        is deliberately written video-only (see ``video_io.pad_green_mp4``).
        ``None`` for every non-outpaint job.

        ``inpaint_source_path`` / ``inpaint_mask_path`` are the same idea one
        feature over: the CUT WINDOW (its audio, and the
        picture the restore falls back to) and the uploaded MASK video.
        ``reference_video_path`` already points at the green-FILLED canvas
        built from the two. Both are ``None`` for every non-inpaint job."""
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
        )

    def generate_chain(
        self,
        chain_request,
        output_dir: Path,
        progress_callback: ProgressCallback | None = None,
        clip0_conditioning_paths: list[Path] | None = None,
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
    ) -> GenerationOutcome:
        """Masked AV-latent clip chain -> ONE continuous output.mp4.

        ``source_tail_path`` / ``source_context_frames`` (V2V continuation):
        when set, the fps-correct source tail is frozen as clip-0's head and the
        delivered mp4 is the NEW part only (both backends).

        ``source_audio_path`` (A2V): when set, the uploaded audio is frozen as
        the chain's audio latent and its original waveform is muxed onto the
        output; the terminal ``chain.a2v`` sub-dict pins the contract.

        ``retake_window_path`` (retake / temporal inpainting): the app-cut
        window mp4 (frame-exact, CFR, at the request fps — the engine never cuts
        or resamples). The glue-band sizes and the regenerate_audio flag are NOT
        separate arguments: they ride on ``chain_request.retake``, the same
        convention ``stage2_window`` uses. None -> the payload carries no retake
        keys.

        ``end_source_path`` / ``end_source_context_frames`` (end source): the
        app-prepared ``_end_source.mp4`` (a cut video or a looped still — the
        engine only ever sees a video) plus the length of the tail band frozen
        from it. The file holds ``context_frames + 1`` frames: the extra leading
        frame is the causal VAE's primer and never reaches the output. In the
        API-reachable modes the end source does not change the delivered length
        (unlike the V2V head, nothing is trimmed). None -> the payload carries
        no end-source keys.

        Which of these inputs may be combined is decided by
        ``GenerateChainRequest``'s validator (api/models.py); this method does
        not re-check it.

        ``end_source_strength`` (0.0..1.0): softens ONLY stage 1's freeze of the
        band (stage 2 always hard-freezes regardless). None -> treated as 1.0,
        a hard freeze.

        ``lora_paths`` (style/character IC-LoRA): resolved ``ResolvedLora``
        (``path``, ``strength``, ``preprocess``, ``audio_strength``) entries
        applied uniformly across the whole chain (every clip / stage).
        Empty/None -> no loras (no ``loras`` key in the payload); the mock
        ignores them, the real backend forwards them to the worker.

        ``reference_video_path`` (reference-video CONTROL IC-LoRA): mirrors
        :meth:`generate`'s ``reference_video_path``. None -> no reference (no
        ``reference_video`` key in the payload); the mock ignores it, the real
        backend forwards it to the worker.
        """
        if self._backend is None or not self._backend.loaded:
            self.load()
        assert self._backend is not None
        return self._backend.generate_chain(
            chain_request,
            output_dir=output_dir,
            progress_callback=progress_callback,
            clip0_conditioning_paths=clip0_conditioning_paths,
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
        )

    # ----------------------------------------------------- backend selection

    def _select_backend(self) -> _MockBackend | _RealBackend:
        choice = (self.config.model.backend or "auto").strip().lower()
        if choice == "mock":
            logger.info("Backend forced to MOCK (model.backend=mock).")
            return self._new_mock()
        if choice == "real":
            if not self._real_available():
                raise RuntimeError(
                    "model.backend='real' but the real LTX stack is unavailable "
                    "(check torch+CUDA, ltx_pipelines install, and model paths)."
                )
            logger.info("Backend forced to REAL (model.backend=real).")
            return self._REAL_BACKEND_CLS(self.config, self.low_vram, self.descriptor)
        # auto
        if self._real_available():
            logger.info("Backend auto-selected: REAL.")
            return self._REAL_BACKEND_CLS(self.config, self.low_vram, self.descriptor)
        logger.info("Backend auto-selected: MOCK (real stack/model unavailable).")
        return self._new_mock()

    def _new_mock(self) -> _MockBackend:
        """The mock backend instance, labelled for THIS engine family."""
        return self._MOCK_BACKEND_CLS(
            self.config, self.low_vram, backend_label=self._MOCK_BACKEND_LABEL
        )

    def _real_available(self) -> bool:
        """True only if the engine python, worker script and every file the real
        GGUF + component-file path actually loads are present.

        WHICH files those are comes from the base-model descriptor: the
        ``default_file`` of every category it declares plus the required
        ``assets`` listed in :data:`REQUIRED_ASSETS`.
        ``component_video_vae_pruned_path`` is deliberately NOT gated — a job
        that asks for the pruned decoder downgrades to the stock one, so its
        absence must not demote the whole server to mock.

        The GGUF + component-file recipe never opens the bf16 monolith. The
        worker payload's ``checkpoint_path`` field is a hardcoded ``""`` (see
        ``_build_load_payload``) — the wheel's lazy builders receive it but the
        GGUF/component installs replace every loader — so there is no path here
        to gate. The (tokenizer-only ~40MB) ``gemma_root`` IS gated:
        DistilledPipeline is built with gemma_root=None so the wheel's weight
        glob is bypassed, but the engine still loads the tokenizer/processor
        module_ops from this dir, so a missing dir must fail fast in the app
        layer rather than crash deep in the encode path.

        A False answer is LOGGED WITH THE MISSING PATHS. This probe is the
        silent-mock-demotion trap: 'auto' falls back to the mock, generation
        keeps "working", and without this list nothing on screen says which
        file was the reason.

        Deliberately does NOT import torch / ltx_* (those live only in the engine
        venv, not the app venv). Any failure/missing is swallowed -> False (so
        'auto' falls back to mock and ``import services.ltx_runner`` stays safe
        in the torch-less app venv).
        """
        backend_cls = self._REAL_BACKEND_CLS
        try:
            descriptor = self.descriptor
            required: dict[str, str | None] = {
                backend_cls._ENGINE_PYTHON_LABEL: backend_cls._engine_python_value(self.config),
            }
            for category, spec in descriptor.categories.items():
                required[category] = (
                    self._models_path(spec.default_file) if spec.default_file else None
                )
            for asset in backend_cls.REQUIRED_ASSETS:
                value = descriptor.assets.get(asset)
                required[asset] = self._models_path(value) if value else None

            missing = [
                f"{label} (not declared by base model '{descriptor.id}')"
                if not path
                else f"{label}: {self.config._abs(path)}"
                for label, path in required.items()
                if not path or not self.config._abs(path).exists()
            ]
            engine_dir = backend_cls._engine_dir_value(self.config)
            if not engine_dir:
                missing.append("engine_dir (not configured)")
            else:
                worker = self.config._abs(engine_dir) / "worker.py"
                if not worker.exists():
                    missing.append(f"engine worker: {worker}")
            if missing:
                logger.warning(
                    "real backend unavailable — %d required file(s) missing: %s",
                    len(missing),
                    ", ".join(missing),
                )
                return False
            return True
        except Exception:
            logger.warning("real backend availability probe failed", exc_info=True)
            return False

    def _models_path(self, rel: str) -> str:
        """Descriptor-relative path -> a path ``config._abs`` can resolve.

        Same normalization as ``ModelRegistry._store_path``: descriptor paths
        are relative to ``model.models_dir``, never to the project root.
        """
        return (Path(self.config.model.models_dir) / rel).as_posix()

    # ------------------------------------------- acceleration (SageAttention)

    @property
    def sage_available(self) -> bool:
        """Pre-load capability probe: is SageAttention installed in the ENGINE venv?

        Same discipline as :meth:`_real_available` — a pure FILE-EXISTENCE check
        that NEVER imports anything. sageattention/triton live only in the engine
        venv (they pull in torch), so importing them here would break the
        torch-free app venv; and a failed import is not cached by Python, so the
        import route would also re-pay the cost on every ``GET /status`` poll.

        WINDOWS VENV LAYOUT is assumed, matching ``model.engine_python``'s own
        default (``./.venv-engine/Scripts/python.exe``): the interpreter's
        grandparent is the venv root and its packages live in
        ``<venv>/Lib/site-packages``. Both ``sageattention/`` and ``triton/`` are
        required — the sage kernels are Triton-backed, so sageattention alone is
        not usable.

        This answers "COULD sage run" before a worker exists. Once the worker is
        up, its own import-time probe (reported on the ``ready`` event) is
        authoritative — see ``_RealBackend.sage_available`` and
        ``PipelineManager.acceleration_status_block``.

        Evaluated ONCE and cached for the process lifetime: installing
        sageattention into the engine venv requires a server restart to take
        effect anyway, so the availability cannot change mid-process.
        """
        if self._sage_probe_cache is None:
            self._sage_probe_cache = self._probe_sage_files()
        return self._sage_probe_cache

    def _probe_sage_files(self) -> bool:
        try:
            engine_python = self._REAL_BACKEND_CLS._engine_python_value(self.config)
            if not engine_python:
                return False
            venv_root = self.config._abs(engine_python).parent.parent
            site_packages = venv_root / "Lib" / "site-packages"
            return (
                (site_packages / "sageattention").is_dir()
                and (site_packages / "triton").is_dir()
            )
        except Exception:
            return False

    @property
    def worker_sage_available(self) -> bool | None:
        """The LOADED worker's OWN sage probe result, or None when unknown.

        None means "no loaded worker has told us anything" — no backend, an
        unloaded/dead backend, the mock (which has no engine), or a worker whose
        ``ready`` event omits the ``sage_available`` field. Callers fall back to the
        file-existence :attr:`sage_available` in that case.
        """
        backend = self._backend
        if backend is None or not backend.loaded:
            return None
        value = getattr(backend, "sage_available", None)
        return None if value is None else bool(value)

    # ------------------------------------------- acceleration (Spark-H3)

    @property
    def spark_h3_available(self) -> bool:
        """Pre-load capability probe: is the Spark-H3 kit installed in the
        ENGINE venv? (MiniMax H3's; Docs/MINIMAX_H3_DESIGN.md §6.11.)

        The same discipline as :attr:`sage_available`: a pure FILE-EXISTENCE
        check of ``<venv>/Lib/site-packages/spark_h3_kitchen`` that never
        imports anything, evaluated once and cached for the process lifetime.
        The venv is this runner's engine's (an LTX runner's venv has no kit,
        so it answers False). Once the H3 worker is up, its own probe on the
        ``ready`` event is authoritative (:attr:`worker_spark_h3_available`).
        """
        if self._spark_h3_probe_cache is None:
            self._spark_h3_probe_cache = self._probe_spark_h3_files()
        return self._spark_h3_probe_cache

    def _probe_spark_h3_files(self) -> bool:
        try:
            engine_python = self._REAL_BACKEND_CLS._engine_python_value(self.config)
            if not engine_python:
                return False
            venv_root = self.config._abs(engine_python).parent.parent
            return (venv_root / "Lib" / "site-packages" / "spark_h3_kitchen").is_dir()
        except Exception:
            return False

    @property
    def worker_spark_h3_available(self) -> bool | None:
        """The LOADED worker's OWN Spark-H3 probe result, or None when unknown
        (no backend, an unloaded/dead backend, the mock, or a worker whose
        ``ready`` event omits ``spark_h3_available`` — every LTX worker).
        Callers fall back to the file-existence :attr:`spark_h3_available`."""
        backend = self._backend
        if backend is None or not backend.loaded:
            return None
        value = getattr(backend, "spark_h3_available", None)
        return None if value is None else bool(value)

    @property
    def is_mock(self) -> bool:
        """True when the mock backend is (or, before any load, would be) active.

        The mock has no engine at all, so it can never run sage regardless of
        what the engine venv contains. Before the first ``load()`` there is no
        backend instance yet, so the CONFIGURED choice decides; ``auto`` is
        deliberately not resolved here (resolving it means the full
        ``_real_available`` file sweep) — an auto install without the real stack
        also has no engine venv, so the file probe reports False anyway.
        """
        if isinstance(self._backend, self._MOCK_BACKEND_CLS):
            return True
        if self._backend is not None:
            return False
        return (self.config.model.backend or "auto").strip().lower() == "mock"


class _MockBackend:
    """Synthetic-clip backend (no GPU, no weights).

    SHARED BY EVERY ENGINE FAMILY. A synthetic gradient clip says
    nothing about which engine would have rendered it, so a second copy of this
    class for LTX 2.5 would be a copy with no content of its own. The ONE fact
    that must still differ is what ``GenerationOutcome.backend`` reports, so the
    label is a constructor argument (``backend_label``) rather than a hardcoded
    constant — an omitted argument falls back to :data:`MOCK_BACKEND`.
    """

    #: Class-level default for :attr:`backend_label`, so an instance built
    #: WITHOUT ``__init__`` (tests drive ``generate_chain`` on a hand-assembled
    #: ``__new__`` object) still reports :data:`MOCK_BACKEND` instead of
    #: raising. ``__init__`` shadows it per instance.
    backend_label: str = MOCK_BACKEND

    def __init__(
        self,
        config: AppConfig,
        low_vram: LowVramSettings,
        *,
        backend_label: str = MOCK_BACKEND,
    ):
        self.config = config
        self.low_vram = low_vram
        #: ``GenerationOutcome.backend`` of every clip this instance renders.
        self.backend_label = backend_label
        self.pipeline = None
        self._loaded = False
        # Model management (tests/observability): the selection passed to the
        # last actual load, and a load counter (a swap = unload + load bumps
        # it; a no-op does not). The mock has no weights to swap — it only
        # records that the selection plumbing reached the backend.
        self.last_selection: dict[str, str] | None = None
        self.load_calls = 0

    @property
    def loaded(self) -> bool:
        return self._loaded

    def load(self, selection: dict[str, str] | None = None) -> None:
        if self._loaded:
            return
        self.last_selection = dict(selection) if selection else None
        self.load_calls += 1
        logger.info(
            "Loading pipeline (MOCK). checkpoint=%s low_vram=%s fp8=%s cpu_offload_te=%s vae_tiling=%s",
            self.config.model.checkpoint_name,
            self.low_vram.low_vram_mode,
            self.low_vram.fp8_transformer,
            self.low_vram.cpu_offload_text_encoder,
            self.low_vram.vae_tiling,
        )
        self.pipeline = None
        self._loaded = True

    def unload(self) -> None:
        if not self._loaded:
            return
        logger.info("Unloading pipeline (MOCK).")
        self.pipeline = None
        self._loaded = False
        safe_memory_cleanup()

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
    ) -> GenerationOutcome:
        """Generate a synthetic video and return the outcome (output.mp4 + metrics).

        ``request.conditioning_images`` empty -> T2V; otherwise I2V, where the
        mock uses only the first resolved image path as the start frame and
        ignores the rest.

        ``lora_paths`` (:class:`ResolvedLora` entries) and
        ``reference_video_path`` (the IC-LoRA reference) are accepted and
        ignored so the full route completes GPU-free — the real weight patch
        (and the preprocess -> control-signal conversion) lives in the engine
        worker.

        ``outpaint_source_path`` is accepted and ignored for the same
        reason: the mock never opens a video. It does honour the outpaint
        GEOMETRY though — ``request.width``/``height`` are already the canvas, so
        the placeholder comes out at the extended size and ``_render_frames``
        outlines where the source footage would have gone.

        ``inpaint_source_path`` / ``inpaint_mask_path`` are accepted
        and ignored for the same reason, and the geometry is honoured the same
        way — but INVERTED. An inpaint job's delivered mp4 is at the SOURCE's
        resolution (the engine crops the green pad bands off before the encode),
        so the placeholder is rendered at the source size rather than the
        canvas size. That is what makes a mock run able to catch a geometry
        mistake before a real one does: if the app ever handed the canvas size
        down as the output size, the mock's output.mp4 would be the wrong shape
        and the end-to-end test would say so.
        """
        if not self._loaded:
            self.load()

        seed = int(seed) if seed is not None else resolve_seed(request.seed)
        mode = request.generation_mode
        conditioning_image_paths = conditioning_image_paths or []

        gpu_info.reset_peak_vram()
        if progress_callback:
            progress_callback(0, request.num_inference_steps, 0.05)

        # Inpainting: the mock renders at the DELIVERED size, which
        # for an inpaint job is the source's own resolution rather than the
        # canvas ``request.width``/``height`` names.
        #
        # THE SIZE IS RECONCILED, not read straight off a file. The mask
        # upload's header supplies the source side (ffprobe only, never a decode
        # — the mock's standing rule), the request supplies the canvas side, and
        # the two are checked against each other with the SAME rule the engine's
        # ``InpaintGeometry`` applies: the canvas is the source rounded up to the
        # 128 grid (:meth:`_inpaint_canvas_multiple`; MiniMax H3's mock: 32).
        # That is what makes a mock run able to catch a geometry
        # mistake — rendering at whatever the mask happens to be and then
        # asserting the output equals the mask would prove nothing.
        #
        # ``api.models.round_up_128`` rather than the engine's own: this module
        # is app-side, and the app venv and the engine venv never import each
        # other (see the note on ``OUTPAINT_MIN_KEEP_SIDE`` in api/models.py).
        # The two implementations are held against each other, over every size
        # this feature can see, in tests/test_inpaint_geometry.py.
        render_size: tuple[int, int] | None = None
        if request.inpaint is not None:
            render_size = self._inpaint_render_size(request, inpaint_mask_path)

        start_image: Image.Image | None = None
        if mode == "i2v" and conditioning_image_paths:
            start_image = Image.open(conditioning_image_paths[0]).convert("RGB")
            start_image = start_image.resize(render_size or (request.width, request.height))

        frames = self._render_frames(
            request=request,
            seed=seed,
            start_image=start_image,
            progress_callback=progress_callback,
            render_size=render_size,
        )

        if progress_callback:
            progress_callback(request.num_inference_steps, request.num_inference_steps, 0.90)

        crop = None
        if request.crop_output is not None:
            crop = (request.crop_output.width, request.crop_output.height)

        output_path = output_dir / "output.mp4"
        video_io.encode_frames_to_mp4(
            frames,
            output_path,
            frame_rate=request.frame_rate,
            crop=crop,
            keep_raw=self.config.output.keep_raw_frames,
            raw_dir=output_dir / "raw",
        )

        peak = gpu_info.peak_vram_mb()

        if progress_callback:
            progress_callback(request.num_inference_steps, request.num_inference_steps, 1.0)
        safe_memory_cleanup()

        return GenerationOutcome(
            output_path=output_path,
            seed_used=seed,
            peak_vram_mb=peak,
            generation_mode=mode,
            backend=self.backend_label,
        )

    def _inpaint_canvas_multiple(self) -> int:
        """The grid an inpaint canvas is the source rounded up to: LTX's 128
        (``api.models.round_up_128``). A family mock overrides it (MiniMax
        H3: 32)."""
        return 128

    def _inpaint_render_size(
        self, request: GenerateRequest, inpaint_mask_path: Path | None
    ) -> tuple[int, int]:
        """An inpaint job's render size: the mask's ffprobed size (the
        source's), reconciled with the request's canvas on
        :meth:`_inpaint_canvas_multiple`'s grid (see the comment at the call
        site in :meth:`generate`)."""
        if inpaint_mask_path is None:
            raise RuntimeError(
                "inpaint: the mask video path never reached the backend; the "
                "orchestrator must resolve inpaint.mask_video_id before the job"
            )
        probed = video_io.probe_resolution(Path(inpaint_mask_path))
        if probed is None:
            raise RuntimeError(
                f"inpaint: could not probe the mask video's resolution "
                f"({inpaint_mask_path}); the source size cannot be derived"
            )
        src_w, src_h = probed
        if src_w < INPAINT_MIN_SOURCE_SIDE or src_h < INPAINT_MIN_SOURCE_SIDE:
            raise RuntimeError(
                f"inpaint: the source is {src_w}x{src_h}, below the "
                f"{INPAINT_MIN_SOURCE_SIDE}px floor"
            )
        multiple = self._inpaint_canvas_multiple()
        if multiple == 128:
            canvas = (round_up_128(src_w), round_up_128(src_h))
        else:
            canvas = (-(-src_w // multiple) * multiple, -(-src_h // multiple) * multiple)
        if canvas != (request.width, request.height):
            raise RuntimeError(
                f"inpaint geometry mismatch: the source is {src_w}x{src_h}, "
                f"whose canvas is {canvas[0]}x{canvas[1]}, but the job asks "
                f"for {request.width}x{request.height}"
            )
        return probed

    def generate_chain(
        self,
        chain_request,
        output_dir: Path,
        progress_callback: ProgressCallback | None = None,
        clip0_conditioning_paths: list[Path] | None = None,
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
    ) -> GenerationOutcome:
        """Simulate a masked AV-latent chain: ONE synthetic mp4 of the delivered
        length + junction metadata (from :mod:`chain_math`). GPU-free;
        exercises the app-side orchestrator/metadata without model weights.

        ``lora_paths`` (style/character IC-LoRA) is accepted and ignored
        — the mock has no weights to patch; the real forward-time patch lives in
        the engine worker (mirrors :meth:`generate`).

        ``reference_video_path`` (reference-video CONTROL IC-LoRA) is likewise
        accepted and ignored — the mock has no weights to patch against the
        reference either.

        THE MOCK MP4'S LENGTH IS ALWAYS ``layout.new_frames_px`` (== ``total_px -
        trim_px``), for every chain shape — see the comment at the call site. So a
        V2V continuation is the NEW part only (matching the engine's context trim).
        An end source adds nothing to the length in the API-reachable modes (the
        band is the last clip's own tail); the API-unreachable
        ``internal_segment`` mode appends the band after the clips and makes the
        mp4 LONGER by exactly that band.

        V2V continuation (``source_tail_path`` / ``source_context_frames``): mirror
        the engine geometry via ``compute_chain_layout(source_context_px=...)`` —
        ``chain.v2v`` carries the same key set the real worker emits so pytest can
        pin the contract without a GPU. The mock has no audio pipeline, so the
        audio-sample numerics are reported as 0.
        """
        if not self._loaded:
            self.load()

        chain = chain_request
        seed = int(seed) if seed is not None else resolve_seed(chain.seed)
        # Stage-2 window preset: resolved HERE too, not just in the real
        # backend. The mock's junction metadata comes from the same
        # ``compute_chain_layout``, so omitting this would make every mock-backed
        # test pass with standard-window geometry no matter what the request
        # asked for — a silent false green on the whole feature.
        v_tile, v_adv = chain_math.resolve_stage2_window(
            getattr(chain, "stage2_window", None)
        )
        # Retake: resolved HERE too, for the same reason as the stage-2 window
        # above — the mock's geometry metadata comes from the same
        # compute_chain_layout, so omitting it would let every mock-backed test
        # pass with plain-chain geometry no matter what the request asked for.
        retake = getattr(chain, "retake", None)
        # End source: likewise resolved HERE — the frozen tail band is part of
        # the layout (its size, the derived end-source mode and, in the
        # API-unreachable ``internal_segment`` mode, a whole appended segment
        # with its own junction and length), so a mock that skipped it would
        # report a different geometry than the engine.
        end_source = getattr(chain, "end_source", None)
        layout = chain_math.compute_chain_layout(
            [c.num_frames for c in chain.clips], chain.frame_rate,
            kv=chain.overlap_frames,
            v_tile=v_tile, v_adv=v_adv,
            source_context_px=source_context_frames,
            retake_glue_px=(
                None if retake is None else (int(retake.head_px), int(retake.tail_px))
            ),
            end_context_px=end_source_context_frames,
        )
        gpu_info.reset_peak_vram()
        if progress_callback:
            progress_callback(None, None, 0.05)

        start_image: Image.Image | None = None
        clip0_conditioning_paths = clip0_conditioning_paths or []
        if chain.clips[0].conditioning_images and clip0_conditioning_paths:
            start_image = Image.open(clip0_conditioning_paths[0]).convert("RGB")
            start_image = start_image.resize((chain.width, chain.height))

        # The delivered length, for EVERY chain shape, is one expression:
        # ``total_px - trim_px``. ``chain_math`` already folds each feature into
        # one of those two terms, so there is nothing left to branch on here:
        #
        # * plain chain / retake — trim_px is 0 and total_px IS the deliverable
        #   (a retake's deliverable is its whole window);
        # * V2V — the frozen source head is trimmed off the FRONT, which is
        #   exactly trim_px;
        # * end source, "in_window" (ONE clip), "reverse" (2+ clips) and
        #   "bridge" (2+ clips with a start source) — the band is the LAST clip's
        #   own tail, so total_px IS the clips' total and the mp4 is exactly as
        #   long as the user asked for (under "bridge" the start source's head is
        #   trimmed by the same trim_px as any V2V, which the term above covers);
        # * end source, "internal_segment" mode (API-unreachable) — the band is a
        #   segment APPENDED after the user's clips, so total_px is already clips
        #   + band and the mp4 is correspondingly LONGER than the clips asked for.
        #
        # None of those is branched on here: chain_math folds the mode into
        # total_px, so the mock follows all of them automatically. That is also
        # the mock's own regression check — if it ever needs an ``if mode ==``,
        # the geometry has stopped being the single source of truth.
        #
        # ``layout.new_frames_px`` is that same subtraction, computed once in
        # chain_math so the validator, the mock and the engine cannot disagree.
        n_out = layout.new_frames_px
        frames = self._render_chain_frames(
            width=chain.width, height=chain.height, n=n_out,
            seed=seed, start_image=start_image, progress_callback=progress_callback,
        )
        if progress_callback:
            progress_callback(None, None, 0.90)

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

        chain_metadata = layout.to_dict()
        if source_context_frames is not None:
            source_had_audio = bool(
                source_tail_path is not None and video_io.has_audio_stream(source_tail_path)
            )
            # Mirror the worker's merged chain.v2v key set (engine done.chain.v2v):
            # geometry from ChainLayout + runtime fields. The mock has no audio
            # decode, so trimmed_audio_samples / audio_fade_in_samples are 0.
            # Placeholder audio-handle sidecar (synthetic SILENCE — the mock has no
            # audio pipeline). Mirrors the real engine's sidecar so pytest can pin
            # the contract (existence + metadata keys) without a GPU: the wav holds
            # `decoded_frames_px/frame_rate` seconds of 48kHz mono int16 zeros, with
            # the notional junction at `handle_context_seconds` = trim_px/frame_rate.
            handle_context_seconds = float(layout.trim_px) / float(chain.frame_rate)
            audio_handle_filename = self._write_placeholder_handle_wav(
                output_dir / "output_audio_handle.wav",
                total_frames=int(layout.total_px),
                frame_rate=float(chain.frame_rate),
            )
            v2v = dict(chain_metadata.get("v2v", {}))
            v2v.update({
                "context_frames": int(source_context_frames),
                "n_ctx_v": int(layout.n_ctx_v),
                "n_ctx_a": int(layout.n_ctx_a),
                "freeze_ka": int(layout.n_ctx_a) if source_had_audio else 0,
                "trimmed_px": int(layout.trim_px),
                "trimmed_audio_samples": 0,
                "audio_fade_in_samples": 0,
                "source_had_audio": source_had_audio,
                # Mock has no partial-availability audio decode: it either freezes
                # the full n_ctx_a (source has audio) or nothing (it doesn't), so
                # audio_head_frozen == source_had_audio here — but the key is kept
                # distinct to mirror the real engine's done-dict shape exactly.
                "audio_head_frozen": source_had_audio,
                "new_frames_px": int(layout.new_frames_px),
                "decoded_frames_px": int(layout.total_px),
                "v2v_context_junction_px": layout.v2v_context_junction_px,
                "audio_handle_filename": audio_handle_filename,
                "handle_context_seconds": round(handle_context_seconds, 6),
            })
            chain_metadata["v2v"] = v2v

        # Retake: mirror the engine's chain.retake sub-dict. The GEOMETRY half is
        # already there (ChainLayout.to_dict()); this adds the runtime half with
        # the SAME key set the real engine emits — with ONE deliberate exception:
        # ``freeze_proof`` is absent. That number can only be produced by looking
        # at real latents, and the mock has none; emitting 0.0 would fabricate a
        # passing proof of the one thing this feature actually has to prove. Tests
        # assert the difference in both directions.
        if retake is not None:
            window_has_audio = bool(
                retake_window_path is not None
                and video_io.has_audio_stream(retake_window_path)
            )
            rt = dict(chain_metadata.get("retake", {}))
            rt.update({
                "regenerate_audio": bool(retake.regenerate_audio),
                "source_had_audio": window_has_audio,
                # The mock freezes nothing, but it reports what the engine WOULD
                # have frozen, so the contract shape stays checkable: a band only
                # exists when there is audio to put in it.
                "audio_frozen": bool(
                    window_has_audio
                    and (rt.get("n_head_a", 0) > 0 or rt.get("n_tail_a", 0) > 0)
                ),
                "muxed_original_waveform": bool(
                    not retake.regenerate_audio and window_has_audio
                ),
                "decoded_frames_px": int(layout.total_px),
            })
            chain_metadata["retake"] = rt

        # End source: mirror the engine's chain.end_source sub-dict. The GEOMETRY
        # half is already there (ChainLayout.to_dict()); this adds the runtime
        # half — with the SAME deliberate exception retake makes: ``freeze_proof``
        # is absent. That number can only be produced by comparing real latents
        # before and after the denoise, and the mock has none; emitting 0.0 would
        # fabricate a passing proof of the one thing this feature actually has to
        # prove. Tests assert the difference in both directions.
        if end_source_context_frames is not None:
            es = dict(chain_metadata.get("end_source", {}))
            es.update({
                "kind": (
                    "image"
                    if end_source is not None and end_source.image_id is not None
                    else "video"
                ),
                "cut_path": str(end_source_path) if end_source_path else None,
                "decoded_frames_px": int(layout.total_px),
                # Contract passthrough only — the mock has no latents to soften,
                # so it reports what was asked for rather than any observed
                # effect (freeze_proof stays absent, same reasoning as above).
                "strength": (
                    1.0 if end_source_strength is None else float(end_source_strength)
                ),
            })
            chain_metadata["end_source"] = es

        # A2V: mirror the engine's chain.a2v sub-dict (geometry from ChainLayout +
        # a ffprobe of the uploaded audio). The mock does NOT decode/mux audio, so
        # the output mp4 has no audio — but the metadata contract (key set +
        # geometry) is pinned so pytest can assert it without a GPU. Source-less
        # and V2V paths never set it, so their metas carry no ``a2v`` key.
        if source_audio_path is not None:
            a_total = int(layout.a_total)
            sr, channels = video_io.probe_audio_stream(source_audio_path)
            duration = video_io.probe_duration(source_audio_path)
            sr = sr or 16000
            channels = channels or 2
            available = (
                round(duration * chain_math.AUDIO_LATENTS_PER_SEC)
                if duration is not None
                else a_total
            )
            n_mux = int(round(layout.total_px / float(chain.frame_rate) * sr))
            chain_metadata["a2v"] = {
                "source_audio_path": str(source_audio_path),
                "a_total": a_total,
                "encoded_audio_frames_available": int(available),
                "muxed_original_waveform": True,
                "vocoder_skipped": True,
                "muxed_audio_samples": n_mux,
                "audio_sampling_rate": int(sr),
                "audio_channels": int(channels),
            }

        return GenerationOutcome(
            output_path=output_path,
            seed_used=seed,
            peak_vram_mb=peak,
            generation_mode="chain",
            backend=self.backend_label,
            chain_metadata=chain_metadata,
        )

    def _render_chain_frames(
        self, *, width: int, height: int, n: int, seed: int,
        start_image: Image.Image | None, progress_callback: ProgressCallback | None,
    ) -> list[Image.Image]:
        """Cheap synthetic full-timeline clip (shifting gradient + moving ball)."""
        rng = random.Random(seed)
        base_hue = rng.randint(0, 359)
        ball_color = (rng.randint(120, 255), rng.randint(120, 255), rng.randint(120, 255))
        frames: list[Image.Image] = []
        for i in range(n):
            t = i / max(1, n - 1)
            if start_image is not None:
                frame = start_image.copy()
                zoom = 1.0 + 0.06 * t
                zw, zh = int(width * zoom), int(height * zoom)
                frame = frame.resize((zw, zh))
                left = int((zw - width) * (0.5 + 0.1 * math.sin(t * math.pi)))
                top = int((zh - height) * 0.5)
                frame = frame.crop((left, top, left + width, top + height))
            else:
                hue = (base_hue + int(t * 90)) % 360
                frame = _hue_gradient(width, height, hue)
            draw = ImageDraw.Draw(frame)
            cx = int(width * (0.15 + 0.7 * ((i * 5 % max(1, n)) / max(1, n))))
            cy = int(height * (0.5 + 0.3 * math.sin(t * 6 * math.pi)))
            r = max(6, min(width, height) // 12)
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=ball_color)
            frames.append(frame)
        return frames

    @staticmethod
    def _write_placeholder_handle_wav(
        path: Path, *, total_frames: int, frame_rate: float, sr: int = 48000
    ) -> str:
        """Write a synthetic-SILENCE 48kHz mono int16 wav standing in for the real
        engine's audio-handle sidecar (the mock has no audio decode). Length =
        ``total_frames / frame_rate`` seconds so the sample geometry (junction at
        trim_px/frame_rate) is plausible. Returns the basename for metadata."""
        import wave

        n_samples = int(round(total_frames / float(frame_rate) * sr))
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # int16
            wf.setframerate(sr)
            wf.writeframes(b"\x00\x00" * n_samples)
        return path.name

    # --------------------------------------------------------- mock renderer

    def _render_frames(
        self,
        request: GenerateRequest,
        seed: int,
        start_image: Image.Image | None,
        progress_callback: ProgressCallback | None,
        render_size: tuple[int, int] | None = None,
    ) -> list[Image.Image]:
        """Render a synthetic clip.

        ``render_size`` overrides ``request.width``/``height`` for the one case
        where the delivered mp4 is NOT the requested size: an inpaint job, whose
        width/height are the canvas and whose output is the source.
        ``None`` — every other job — keeps the request's own size.
        """
        rng = random.Random(seed)
        w, h = render_size or (request.width, request.height)
        n = request.num_frames
        steps = max(1, request.num_inference_steps)

        base_hue = rng.randint(0, 359)
        # a moving accent so the mock clip is visibly a video, not a still
        ball_color = (rng.randint(120, 255), rng.randint(120, 255), rng.randint(120, 255))

        frames: list[Image.Image] = []
        for i in range(n):
            t = i / max(1, n - 1)
            if start_image is not None:
                # I2V: start from the uploaded frame and add a subtle pan/zoom.
                frame = start_image.copy()
                zoom = 1.0 + 0.06 * t
                zw, zh = int(w * zoom), int(h * zoom)
                frame = frame.resize((zw, zh))
                left = int((zw - w) * (0.5 + 0.1 * math.sin(t * math.pi)))
                top = int((zh - h) * 0.5)
                frame = frame.crop((left, top, left + w, top + h))
            else:
                # T2V: a slowly shifting gradient background.
                hue = (base_hue + int(t * 60)) % 360
                frame = _hue_gradient(w, h, hue)

            draw = ImageDraw.Draw(frame)
            cx = int(w * (0.15 + 0.7 * t))
            cy = int(h * (0.5 + 0.3 * math.sin(t * 2 * math.pi)))
            r = max(6, min(w, h) // 12)
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=ball_color)
            # Outpainting: the clip is already the CANVAS size (width /
            # height ARE the canvas), so the only thing the placeholder has to
            # add is where the original footage would have sat — otherwise a
            # mock outpaint run is indistinguishable from a plain one and the
            # geometry could be wrong all the way to the real backend. The keep
            # rectangle is outlined in the sentinel green so the marker names
            # the feature it belongs to.
            if request.outpaint is not None:
                op = request.outpaint
                draw.rectangle(
                    [op.pad_left, op.pad_top, w - op.pad_right - 1, h - op.pad_bottom - 1],
                    outline=(102, 255, 0),
                    width=3,
                )
            # Inpainting: the same marker for the same reason, with
            # the geometry inverted. The frame IS the source rectangle here, so
            # the outline runs around the whole placeholder — it says "this clip
            # came out at the source size, not the canvas size", which is the
            # one geometric claim a mock CAN make. It deliberately does not draw
            # the mask's shape: the mock never opens a video, and inventing a
            # shape would be a lie that looks like evidence.
            if request.inpaint is not None:
                draw.rectangle([0, 0, w - 1, h - 1], outline=(102, 255, 0), width=3)
            frames.append(frame)

            # emulate diffusion step progress (0.10 -> 0.90 across steps)
            if progress_callback and n > 1:
                step = 1 + int(t * (steps - 1))
                progress = 0.10 + 0.80 * t
                progress_callback(step, steps, round(progress, 3))

        return frames


class _RealBackend:
    """Real low-VRAM backend (GGUF / quantized-safetensors weights) via a
    persistent subprocess worker.

    This class NEVER imports torch / ltx_* (they live only in the engine venv).
    It spawns ``engine.worker`` (``python -m engine.worker``) in the engine venv,
    loads the model once, and serves jobs over a JSON-lines protocol framed by
    the ``@@LTX@@`` prefix. The worker
    writes ``output.mp4`` directly to the shared output dir; only small control
    JSON crosses the pipe. ``self.pipeline`` is retained (always None) only for
    the back-compat ``LTXRunner.pipeline`` attribute.
    """

    # Protocol frame prefix; must match engine.worker.PREFIX.
    _PREFIX = "@@LTX@@"
    _LOAD_TIMEOUT_S = 600.0
    _SHUTDOWN_TIMEOUT_S = 30.0

    # ------------------------------------------------------------------ seams
    # Everything about this class that is a fact about the LTX 2.3 ENGINE
    # rather than about "how to talk to a worker subprocess" is named here, so
    # a sibling family (engine25, engine_h3) inherits the process plumbing — spawn,
    # frame, read, unload — and restates only these. Every value below is the
    # 2.3 one.

    #: Model-management category -> worker load-payload field. See the
    #: module-level :data:`SELECTION_FIELDS`, which this is THE binding of;
    #: ``_build_load_payload`` reads it through ``self`` (as the 2.5
    #: subclass's own builder does), so the mapping is never transcribed into
    #: a builder.
    SELECTION_FIELDS: dict[str, str] = SELECTION_FIELDS
    #: Fixed (non-selectable) descriptor assets this engine requires. Read
    #: through the backend CLASS by ``LTXRunner._real_available`` too, so a
    #: family declares its required assets exactly once.
    REQUIRED_ASSETS: tuple[str, ...] = REQUIRED_ASSETS
    #: ``python -m <this>`` — the worker entry point inside the engine venv.
    _WORKER_MODULE: str = "engine.worker"
    #: Name of this family's worker stderr log (see :func:`config.log_file`).
    #: Distinct per family on purpose: after a 2.3<->2.5 swap BOTH logs
    #: survive, so each engine's record stays checkable (the 2.3<->2.5
    #: round-trip check is recorded in Docs/VERIFICATION_LOG.md §69.15).
    _LOG_NAME: str = "ltx_worker"
    #: Fixed engine package directory for this family, or None to take
    #: ``config.model.engine_dir`` (2.3 keeps its configurable one).
    _ENGINE_DIR_VALUE: str | None = None
    #: The ``config.model`` key that names this family's interpreter — used
    #: verbatim in the "not configured / not found" messages, so an operator is
    #: told which key to fix.
    _ENGINE_PYTHON_LABEL: str = "engine_python"
    #: Coarse progress stages whose ``index`` this family's worker sends as the
    #: count of COMPLETED units (0 = the stage has started), so
    #: :meth:`_read_worker_events` uses it as ``done`` unchanged, for the log
    #: line and the progress fraction alike. Every other coarse stage is
    #: 0-based (unit index+1 has just completed) and becomes ``index + 1``.
    #: Every engine sends ``encode`` this way.
    _COMPLETED_COUNT_STAGES: frozenset[str] = frozenset({"encode"})

    @classmethod
    def _engine_python_value(cls, config: AppConfig) -> str | None:
        """The interpreter that runs THIS family's worker."""
        return config.model.engine_python

    @classmethod
    def _engine_dir_value(cls, config: AppConfig) -> str | None:
        """The engine package directory of THIS family."""
        return cls._ENGINE_DIR_VALUE or config.model.engine_dir

    def __init__(
        self,
        config: AppConfig,
        low_vram: LowVramSettings,
        descriptor: BaseModelDescriptor,
    ):
        self.config = config
        self.low_vram = low_vram
        #: The base model whose ``default_file``s and ``assets`` this worker is
        #: built from — the only source of fixed weight paths.
        self.descriptor = descriptor
        self.pipeline = None  # back-compat attribute; always None for this backend
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._log_path: Path | None = None
        # Acceleration: the worker's OWN import-time SageAttention probe, taken
        # from the ``ready`` event. None until a worker reports it (and again
        # after unload) — see LTXRunner.worker_sage_available.
        self.sage_available: bool | None = None
        # Acceleration, MiniMax H3 only: the worker's own Spark-H3 probe, taken
        # from the ``ready`` event the same way. LTX workers never send it, so
        # it stays None there — see LTXRunner.worker_spark_h3_available.
        self.spark_h3_available: bool | None = None

    @property
    def loaded(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    # --------------------------------------------------------------- helpers

    def _require_path(self, value: str | None, label: str) -> str:
        if not value:
            raise RuntimeError(f"model.{label} is not configured (required for the real backend).")
        resolved = self.config._abs(value)
        if not resolved.exists():
            raise RuntimeError(f"model.{label} not found: {resolved}")
        return str(resolved)

    def _models_path(self, rel: str) -> str:
        """Descriptor-relative path -> a path ``config._abs`` can resolve
        (mirrors ``ModelRegistry._store_path``: relative to ``models_dir``)."""
        return (Path(self.config.model.models_dir) / rel).as_posix()

    def _require_models_file(self, rel: str | None, label: str) -> str:
        """Absolute path of a descriptor-declared file, which MUST exist.

        Same fail-fast contract as :meth:`_require_path` (the config-sourced
        sibling), phrased against the base model: an undeclared or absent file
        stops the load here, in the app layer, instead of crashing the worker's
        native loader minutes later.
        """
        if not rel:
            raise RuntimeError(
                f"base model '{self.descriptor.id}' declares no {label} "
                "(required for the real backend)."
            )
        resolved = self.config._abs(self._models_path(rel))
        if not resolved.exists():
            raise RuntimeError(f"base model '{self.descriptor.id}' {label} not found: {resolved}")
        return str(resolved)

    def _require_asset(self, key: str) -> str:
        """Absolute path of a fixed (non-selectable) descriptor asset."""
        return self._require_models_file(self.descriptor.assets.get(key), f"asset '{key}'")

    def _require_default_file(self, category: str) -> str:
        """Absolute path of a category's descriptor ``default_file``."""
        spec = self.descriptor.categories.get(category)
        return self._require_models_file(
            spec.default_file if spec else None, f"default file for category '{category}'"
        )

    def _stderr_tail(self, n: int = 2000) -> str:
        """Best-effort tail of the worker stderr log (for error messages)."""
        if self._log_path is None:
            return ""
        try:
            data = self._log_path.read_text(encoding="utf-8", errors="replace")
            return data[-n:]
        except Exception:
            return ""

    def _send(self, msg: dict) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(msg, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()

    def _read_event(self, timeout: float | None = None) -> dict:
        """Block-read worker stdout until a framed ``@@LTX@@`` JSON line.

        Non-prefixed lines (library / tqdm noise that leaked to stdout) are
        ignored. EOF / dead process raises RuntimeError with the stderr tail.
        A timeout (when given) is enforced via a watchdog thread that kills the
        worker so the blocked readline returns.
        """
        assert self._proc is not None and self._proc.stdout is not None
        timer: threading.Timer | None = None
        timed_out = {"v": False}
        if timeout is not None:
            def _kill_on_timeout() -> None:
                timed_out["v"] = True
                self._kill()
            timer = threading.Timer(timeout, _kill_on_timeout)
            timer.daemon = True
            timer.start()
        try:
            for raw in self._proc.stdout:
                line = raw.strip()
                if not line.startswith(self._PREFIX):
                    # Non-protocol stdout (a stray library/tqdm print that escaped
                    # the worker's STDERR routing) is surfaced at DEBUG so it is
                    # recoverable when diagnosing a wedged worker, without flooding
                    # the default INFO console.
                    # Lazy %-formatting means no cost unless DEBUG is enabled, so
                    # even a tqdm bar spamming stdout stays cheap and quiet here.
                    if line:
                        logger.debug("ignored non-protocol worker stdout: %s", line)
                    continue

                try:
                    return json.loads(line[len(self._PREFIX):])
                except Exception:
                    continue
            # EOF on stdout -> process ended without a terminal event.
            if timed_out["v"]:
                raise RuntimeError(
                    f"LTX worker timed out after {timeout:.0f}s: {self._stderr_tail()}"
                )
            raise RuntimeError("LTX worker died: " + self._stderr_tail())
        finally:
            if timer is not None:
                timer.cancel()

    def _kill(self) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            proc.kill()
        except Exception:
            pass

    # ------------------------------------------------------------------ load

    def _build_load_payload(self, selection: dict[str, str] | None = None) -> dict:
        """Build the ``{"op": "load"}`` worker payload (pure — no process I/O).

        ``selection`` maps a model-management category to an ABSOLUTE weight
        path, already resolved + prechecked by the API layer. Categories absent
        from ``selection`` (or a ``None``/empty selection) resolve from the base
        model's ``default_file`` / ``assets``. The no-selection payload's key
        set AND insertion order are a contract, pinned by ``GOLDEN_PAYLOAD_KEYS``
        in tests/test_model_swap_load.py — do not reorder.

        Which category feeds which payload field is :data:`SELECTION_FIELDS`,
        read here rather than transcribed — there is no second table to drift.
        """
        selection = selection or {}
        model = self.config.model

        # checkpoint_path: hardcoded "". The GGUF + component-file path never
        # opens this string; it is forwarded only because DistilledPipeline
        # requires a non-None str so ModelLedger.build_model_builders()
        # populates the lazy builder objects that the GGUF/component re-sourcing
        # later overwrites via dataclasses.replace(). "" satisfies that
        # "not None" requirement.
        checkpoint_path = ""
        # gemma_root (tokenizer-only ~40MB) IS load-bearing: DistilledPipeline is
        # built with gemma_root=None so the wheel's weight glob (model*.safetensors)
        # is bypassed, but the engine loads the tokenizer/processor
        # module_ops from this dir (tokenizer.model + preprocessor_config.json), so a
        # missing dir must fail fast here rather than crash deep in the encode path.
        # Forwarded to the worker as a payload field.
        gemma_root = self._require_asset("gemma_root")

        upsampler_path = self._require_asset("spatial_upsampler_path")

        # Every SELECTABLE path in one pass, keyed by the payload field
        # SELECTION_FIELDS assigns to that category: an explicit selection wins,
        # otherwise the base model's own default_file. Reading the mapping here
        # (instead of transcribing it) is what makes the contract test between
        # SELECTION_FIELDS and the descriptor's category set meaningful — a
        # category missing from the mapping cannot reach the worker at all.
        # Component-file re-sourcing (video/audio VAE) rides the same route:
        # the standalone files always replace the monolith (checkpoint_path is
        # always ""), so they are load-bearing and always validated for
        # existence.
        swapped = {
            field: (
                str(selection[category])
                if selection.get(category)
                else self._require_default_file(category)
            )
            for category, field in self.SELECTION_FIELDS.items()
        }
        component_text_projection_path = self._require_asset("component_text_projection_path")
        # PrunaVAED (pruned video VAE decoder, ~690MB, decoder half only):
        # resolved but NOT required to exist — deliberately not via
        # _require_models_file and not in the real-backend availability probe.
        # It is read only by a job that asks for vae_mode="prune_vaed", and a
        # missing file downgrades THAT job to the stock decoder
        # (vae_mode_used="on->off") instead of preventing the whole server from
        # loading.
        #
        # It is also deliberately NOT a registry category: it sits in a
        # SUBDIRECTORY (VAE/prunavaed/) and its filename contains neither
        # "video" nor "audio", which is a double defence against the video_vae
        # name_hint scan (services/model_registry.py) — a decoder-only file
        # offered as the server-wide video VAE would break the encoder-side
        # builder, and the scan is non-recursive so the subdirectory is out of
        # reach anyway.
        pruned_rel = self.descriptor.assets.get("component_video_vae_pruned_path")
        component_video_vae_pruned_path = (
            str(self.config._abs(self._models_path(pruned_rel))) if pruned_rel else ""
        )

        payload = {
            "op": "load",
            "checkpoint_path": checkpoint_path,
            "gemma_root": gemma_root,
            "upsampler_path": upsampler_path,
            "gguf_transformer_path": swapped["gguf_transformer_path"],
            "gguf_gemma_path": swapped["gguf_gemma_path"],
            # Component-file paths (always used; the pipeline build fails when
            # the video/audio VAE or text-projection path is empty).
            "component_video_vae_path": swapped["component_video_vae_path"],
            "component_audio_vae_path": swapped["component_audio_vae_path"],
            "component_text_projection_path": component_text_projection_path,
            "component_video_vae_pruned_path": component_video_vae_pruned_path,
            "block_swap_blocks_on_gpu": self.low_vram.block_swap_blocks_on_gpu or 8,
            "vae_spatial_tile_size": int(self.low_vram.vae_spatial_tile_size),
            "vae_temporal_tile_size": int(self.low_vram.vae_temporal_tile_size),
        }
        # quantized safetensors transformer (schemes:
        # ``sft_quant_format.SCHEME_TABLE``): the selection still rides
        # SELECTION_FIELDS' "gguf_transformer_path", but the worker must not
        # hand a .safetensors to the GGUF loader. Blank that field and APPEND
        # one key, so a GGUF selection's payload keeps exactly the key set and
        # order of ``GOLDEN_PAYLOAD_KEYS`` (tests/test_model_swap_load.py).
        transformer_path = payload["gguf_transformer_path"]
        if transformer_path.lower().endswith(".safetensors"):
            payload["gguf_transformer_path"] = ""
            payload["safetensors_transformer_path"] = transformer_path
        return payload

    def _build_child_env(self, project_root: Path) -> dict[str, str]:
        """The worker subprocess's environment (a per-family override point).

        Inherit, force the compile knob, unbuffered IO, and set PYTHONPATH to
        the project root so the worker's ``engine.*`` package (and the
        venv-installed ltx_core/ltx_pipelines) resolve when launched as
        ``python -m engine.worker``.

        A sibling engine family overrides this WHOLE method rather than editing
        the dict afterwards: every ``LTX_*`` variable below is a 2.3 knob read
        by 2.3's worker, and inheriting them into another engine's process
        would be exactly the borrowed-assumption bug the separate engine exists
        to avoid.
        """
        env = dict(os.environ)
        env["TORCH_COMPILE_DISABLE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env.pop("PYTHONPATH", None)
        env["PYTHONPATH"] = str(project_root)
        # Keep-resident weights are a PER-JOB request field
        # (``GenerateRequest.keep_resident``) carried on the generate payload,
        # not an env var, so there is exactly one source of truth and the
        # setting can be flipped without a 60-90s worker reload. The worker
        # creates the pipeline with keep_resident_weights=False unconditionally
        # and arms/disarms the registry per job.
        # Sequential per-layer CPU offload of the GGUF Gemma during text-encode
        # (caps the ~15GB encode peak). Default: config.py's
        # ``vram.te_offload_text_encoder``; the worker reads this and keeps the
        # 48 Gemma decoder layers CPU-resident, streaming them to GPU per layer.
        # Compute stays on GPU (only PCIe transfer overhead).
        env["LTX_TE_OFFLOAD"] = "1" if self.low_vram.te_offload_text_encoder else "0"
        # Build the DiT (transformer) on CPU and move only non-block submodules to
        # GPU, removing the ~16.9GB load-time GPU spike. Default: config.py's
        # ``vram.dit_cpu_load``; the worker reads this and keeps the blocks
        # CPU-resident for block-swap streaming.
        env["LTX_DIT_CPU_LOAD"] = "1" if self.low_vram.dit_cpu_load else "0"
        return env

    def _log_load_start(self, engine_python: str, engine_dir: Path, payload: dict) -> None:
        """The one INFO line that opens a worker launch (a per-family override point).

        It quotes payload FIELDS, and a payload's fields are family-specific —
        which is why this is an override point rather than an inline call.
        """
        logger.info(
            "Loading pipeline (REAL worker). python=%s engine_dir=%s block_swap=%s ckpt=%s",
            engine_python,
            engine_dir,
            payload["block_swap_blocks_on_gpu"],
            payload["checkpoint_path"],
        )

    def load(self, selection: dict[str, str] | None = None) -> None:
        if self.loaded:
            return

        # Resolve + validate the engine python and worker script.
        engine_python = self._require_path(
            self._engine_python_value(self.config), self._ENGINE_PYTHON_LABEL
        )
        engine_dir_rel = self._engine_dir_value(self.config)
        if not engine_dir_rel:
            raise RuntimeError("model.engine_dir is not configured (required for the real backend).")
        engine_dir = self.config._abs(engine_dir_rel)
        if not engine_dir.exists():
            raise RuntimeError(f"model.engine_dir not found: {engine_dir}")
        worker = engine_dir / "worker.py"
        if not worker.exists():
            raise RuntimeError(f"LTX worker script not found: {worker}")
        # The worker is launched as `python -m engine.worker` from the project
        # root, so its `engine.*` imports resolve from there (`ltx_core` /
        # `ltx_pipelines` come from the engine venv).
        project_root = self.config._abs(".")

        # Full worker payload: validates the model paths and applies any
        # model-management selection overrides (with no selection and a GGUF
        # transformer, its key set and order match ``GOLDEN_PAYLOAD_KEYS`` in
        # tests/test_model_swap_load.py).
        payload = self._build_load_payload(selection)

        env = self._build_child_env(project_root)

        # stderr -> a log file (NOT a pipe; piping stderr risks a deadlock when
        # the worker emits lots of tqdm/log output while we block on stdout).
        log_dir = self.config.log_dir
        log_dir.mkdir(parents=True, exist_ok=True)
        self._log_path = log_file(log_dir, self._LOG_NAME)

        self._log_load_start(engine_python, engine_dir, payload)
        if selection:
            logger.info("Model-management overrides: %s", selection)

        log_fh = open(self._log_path, "a", encoding="utf-8")
        try:
            self._proc = subprocess.Popen(
                [engine_python, "-u", "-m", self._WORKER_MODULE],
                cwd=str(project_root),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log_fh,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env=env,
            )
        except Exception as exc:
            log_fh.close()
            self._proc = None
            raise RuntimeError(f"failed to launch LTX worker: {exc!r}") from exc

        try:
            self._send(payload)
            event = self._read_event(timeout=self._LOAD_TIMEOUT_S)
        except Exception:
            self._kill()
            self._proc = None
            raise

        kind = event.get("event")
        if kind == "ready":
            # Acceleration (additive): the worker's own SageAttention probe,
            # run inside the engine venv where the import can actually be
            # attempted. Absent from the ready event -> stays None and the app
            # falls back to LTXRunner's file-existence probe.
            raw_sage = event.get("sage_available")
            self.sage_available = None if raw_sage is None else bool(raw_sage)
            # The same for the MiniMax H3 worker's Spark-H3 probe (absent on
            # LTX workers -> None, and the app falls back to the file probe).
            raw_spark = event.get("spark_h3_available")
            self.spark_h3_available = None if raw_spark is None else bool(raw_spark)
            logger.info(
                "LTX worker ready. sage_available=%s spark_h3_available=%s",
                self.sage_available, self.spark_h3_available,
            )
            return
        if kind == "error":
            detail = event.get("detail", "")
            self._kill()
            self._proc = None
            raise RuntimeError(f"LTX worker failed to load: {detail}")
        # Unexpected terminal event.
        self._kill()
        self._proc = None
        raise RuntimeError(f"LTX worker returned unexpected event during load: {event!r}")

    def unload(self) -> None:
        proc = self._proc
        if proc is None:
            return
        logger.info("Unloading pipeline (REAL worker).")
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    self._send({"op": "shutdown"})
                except Exception:
                    pass
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            try:
                proc.wait(timeout=self._SHUTDOWN_TIMEOUT_S)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except Exception:
                    self._kill()
        finally:
            self._proc = None
            self.pipeline = None
            # The worker-reported capability dies with the worker: a later
            # /status must fall back to the file probe rather than keep quoting
            # a dead process (the engine venv may have changed meanwhile).
            self.sage_available = None
            self.spark_h3_available = None
            safe_memory_cleanup()

    # -------------------------------------------------------------- generate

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
    ) -> GenerationOutcome:
        if not self.loaded:
            self.load()

        conditioning_image_paths = conditioning_image_paths or []
        lora_paths = lora_paths or []
        mode = request.generation_mode

        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "output.mp4"

        # Resolve the seed IN THE PARENT so seed_used is deterministic regardless
        # of the worker. When the caller (pipeline_manager) already resolved it —
        # so it could log the real value at job start — that value is used as-is;
        # a direct caller that passes nothing gets it resolved here from
        # ``request.seed``.
        seed = int(seed) if seed is not None else resolve_seed(request.seed)

        # Image conditioning: multi-keyframe I2V. frame_idx is already snapped
        # onto the 8n+1 latent grid (0 kept as-is) and clamped, and an omitted
        # strength filled with 0.8, by LTX's ``REQUEST_RULES.normalize_keyframes``
        # (services/engines/ltx/request_rules.py; ``validate_for_family`` for a
        # single job, the chain schema's validator for a chain). cond_paths
        # are built by pipeline_manager in the same order as conditioning_images.
        # The engine's ImageConditioningInput has NO crf -> drop it.
        images: list[dict] = []
        if mode == "i2v" and conditioning_image_paths:
            images = [
                {"path": str(path), "frame_idx": ci.frame_idx, "strength": ci.strength}
                for ci, path in zip(request.conditioning_images, conditioning_image_paths)
            ]

        # crop_output: have the worker write the full-size mp4 to a temp file,
        # then center-crop into output.mp4 with the existing ffmpeg helper.
        if request.crop_output is not None:
            target = output_dir / "_full.mp4"
        else:
            target = output_path

        if progress_callback:
            progress_callback(None, None, 0.05)

        # IC-LoRA (forward-time weight patch). ``loras`` is the list of
        # ResolvedLora (adapter safetensors path, strength, preprocess,
        # audio_strength) resolved by the registry; empty list -> the worker
        # passes ic_loras=[] (explicit clean detach).
        # ``reference_video`` is the raw reference
        # (Pixel-Spatial-Upscaler: used as-is / Union-Control: converted to a
        # control signal by the worker per ``preprocess``). The reference
        # conditioning ``strength`` defaults to 1.0 (official guidance) but is
        # overridable per request via ``reference_video_strength``;
        # ``reference_video`` is None when the job has no reference video.
        # ``preprocess`` is derived from the job's loras -- a conflict (>1
        # distinct kind) is rejected up front by api/generate.py already, this is
        # the defensive re-check at the runner. When the request carries a
        # ``conditioning_attention_strength`` an ``attention_strength`` key is
        # spliced in (control-adherence override); otherwise the key is
        # entirely absent.
        loras_payload = [_lora_payload_entry(lp) for lp in lora_paths]
        preprocess = _resolve_reference_preprocess(lora_paths)
        if reference_video_path is not None:
            ref_strength = (
                1.0
                if request.reference_video_strength is None
                else float(request.reference_video_strength)
            )
            reference_payload = {
                "path": str(reference_video_path),
                "strength": ref_strength,
                "preprocess": preprocess,
            }
            if request.conditioning_attention_strength is not None:
                reference_payload["attention_strength"] = float(
                    request.conditioning_attention_strength
                )
        else:
            reference_payload = None

        payload: dict = {
            "op": "generate",
            "prompt": request.prompt,
            "seed": seed,
            "height": request.height,
            "width": request.width,
            "num_frames": request.num_frames,
            "frame_rate": request.frame_rate,
            "num_steps": request.num_inference_steps,
            "images": images,
            "loras": loras_payload,
            "reference_video": reference_payload,
            "output_path": str(target),
        }
        # NAG (additive): only present when enabled, so a non-NAG job's payload
        # carries no "nag" key at all (regression contract:
        # tests/test_ltx_runner_payload.py pins the default key set).
        if request.nag_enabled:
            payload["nag"] = {
                "negative_prompt": request.negative_prompt,
                "scale": float(request.nag_scale),
                "tau": float(request.nag_tau),
                "alpha": float(request.nag_alpha),
            }
            # VSF (additive, method switch): worker key is "method" (not
            # "neg_method") — scale/tau/alpha above stay unconditional since the
            # engine only reads them when method=="nag".
            payload["nag"]["method"] = request.neg_method
            payload["nag"]["vsf_scale"] = request.vsf_scale

        # Acceleration (additive): the attention backend is sent only when it is
        # not "sdpa", what an absent key means to the worker. The worker fails
        # loud on an unknown value and degrades sage -> sdpa when the import is
        # unavailable.
        if request.attention_backend != "sdpa":
            payload["attention_backend"] = request.attention_backend
        # block_swap_prefetch: sent only when True; its default follows
        # ``BLOCK_SWAP_PREFETCH_DEFAULT`` (api/models.py). An omitted key means
        # off on the worker side. The key set of a default job is pinned by
        # test_default_payload_key_set_is_unchanged_by_acceleration in
        # tests/test_ltx_runner_payload.py.
        if request.block_swap_prefetch:
            payload["block_swap_prefetch"] = True
        # keep_resident: same additive contract, sent only when True; its
        # default follows ``KEEP_RESIDENT_DEFAULT`` (api/models.py). An omitted
        # key on the worker side means off (which is additionally the explicit
        # trigger that FREES the cache). The key set of a default job is pinned
        # by test_default_payload_key_set_is_unchanged_by_acceleration in
        # tests/test_ltx_runner_payload.py.
        if request.keep_resident:
            payload["keep_resident"] = True
        # fused_gguf_dequant_kernel: sent only when True, exactly like
        # block_swap_prefetch above; its default follows
        # ``FUSED_GGUF_DEQUANT_KERNEL_DEFAULT`` (api/models.py), and the default
        # flip is recorded in Docs/VERIFICATION_LOG.md §51.5. An omitted key
        # means off on the worker side. The key set of a default job is pinned
        # by the same test as block_swap_prefetch above.
        if request.fused_gguf_dequant_kernel:
            payload["fused_gguf_dequant_kernel"] = True
        # keep_text_conditioning: sent only when True (an absent key = off, and
        # the explicit trigger that FREES the worker's kept conditioning).
        if request.keep_text_conditioning:
            payload["keep_text_conditioning"] = True
        # vae_mode: same additive contract, default "default" — so the key rides
        # ONLY on a job that explicitly asks for the pruned decoder, and a
        # default job's payload carries no vae_mode key. An environment without
        # the weight file still completes the job — the worker reports
        # vae_mode_used="on->off".
        if request.vae_mode != "default":
            payload["vae_mode"] = request.vae_mode
        # Outpainting: same additive contract — the key is absent from every
        # non-outpaint job. Its presence is ALSO the switch that routes the
        # worker to ``generate_outpaint`` instead of ``generate``, so it carries
        # the full geometry (the engine must rebuild the blend mask) rather than
        # a flag. ``reference_video.path`` above is already the green canvas;
        # the ``source_path`` here is the original upload, read only for audio.
        if request.outpaint is not None:
            op = request.outpaint
            payload["outpaint"] = {
                "source_path": str(outpaint_source_path) if outpaint_source_path else None,
                "canvas_width": request.width,
                "canvas_height": request.height,
                "pad_left": op.pad_left,
                "pad_right": op.pad_right,
                "pad_top": op.pad_top,
                "pad_bottom": op.pad_bottom,
                "blend_dilation_stage1": op.blend_dilation_stage1,
                "blend_dilation_stage2": op.blend_dilation_stage2,
                "freeze_source_audio": op.freeze_source_audio,
            }
        # Inpainting: the same additive contract, key for key — the block is
        # absent from every non-inpaint job, and its PRESENCE is what routes the
        # worker to ``generate_inpaint``. It carries the geometry because the
        # engine has to rebuild the canvas arithmetic, and the two FILE PATHS the
        # canvas cannot supply: the cut window (audio + the restore's fallback
        # picture) and the mask video itself. ``reference_video.path`` above is
        # already the green-filled canvas.
        #
        # Note what is NOT here: pads. The engine derives them from
        # ``canvas − source``, which is the same single-source-of-truth rule the
        # API enforces (see ``api.models.InpaintSpec``).
        if request.inpaint is not None:
            ip = request.inpaint
            # The source size is READ FROM THE FILE, not taken from the request,
            # for exactly the reason the request does not carry it: the file is
            # the only thing that can be checked. The cut window preserves the
            # upload's resolution (``cut_window_mp4`` never rescales), so this
            # is the same number the endpoint validated the canvas against.
            if inpaint_mask_path is None:
                raise RuntimeError(
                    "inpaint: the mask video path never reached the backend; "
                    "run_inpaint cannot decode a mask it was not given"
                )
            if inpaint_source_path is None:
                raise RuntimeError(
                    "inpaint: the cut window's path never reached the backend; "
                    "the source size and the frozen audio both come from it"
                )
            source_size = video_io.probe_resolution(Path(inpaint_source_path))
            if source_size is None:
                raise RuntimeError(
                    "inpaint: could not probe the cut window's resolution "
                    f"({inpaint_source_path})"
                )
            source_width, source_height = source_size
            payload["inpaint"] = {
                "source_path": str(inpaint_source_path) if inpaint_source_path else None,
                "mask_path": str(inpaint_mask_path) if inpaint_mask_path else None,
                "canvas_width": request.width,
                "canvas_height": request.height,
                "source_width": source_width,
                "source_height": source_height,
                "blend_dilation_stage1": ip.blend_dilation_stage1,
                "blend_dilation_stage2": ip.blend_dilation_stage2,
            }

        # Serialize the stdin/stdout exchange (single-job server, but be safe).
        # The worker streams per-step ``progress`` events during a single
        # generate too, so read through them with the same receipt loop as the
        # chain rather than a one-shot _read_event(), which would hand back the
        # first progress event and fail the job as an "unexpected event" below.
        with self._lock:
            try:
                self._send(payload)
            except Exception as exc:
                raise RuntimeError("LTX worker died: " + self._stderr_tail()) from exc
            event = self._read_worker_events(progress_callback, chain=False, prefix="generate")

        kind = event.get("event")
        if kind == "error":
            raise RuntimeError(event.get("detail", "LTX worker generation failed"))
        if kind != "done":
            raise RuntimeError(f"LTX worker returned unexpected event: {event!r}")

        if request.crop_output is not None:
            video_io.crop_mp4(
                target,
                output_path,
                request.crop_output.width,
                request.crop_output.height,
            )
            target.unlink(missing_ok=True)

        if not output_path.exists() or output_path.stat().st_size <= 0:
            raise RuntimeError(f"LTX worker produced no/empty output: {output_path}")

        if progress_callback:
            progress_callback(None, None, 0.90)
            progress_callback(None, None, 1.0)

        seed_used = event.get("seed_used", seed)
        peak_vram_mb = event.get("peak_vram_mb")

        return GenerationOutcome(
            output_path=output_path,
            seed_used=seed_used,
            peak_vram_mb=peak_vram_mb,
            generation_mode=mode,
            backend=REAL_BACKEND,
            # Acceleration: what the engine ACTUALLY ran with (same relay as
            # seed_used). None when the done event does not carry the field.
            attention_used=event.get("attention_used"),
            block_swap_prefetch_used=event.get("block_swap_prefetch_used"),
            keep_resident_used=event.get("keep_resident_used"),
            fused_gguf_dequant_kernel_used=event.get(
                "fused_gguf_dequant_kernel_used"
            ),
            vae_mode_used=event.get("vae_mode_used"),
            peak_vram_reserved_mb=event.get("peak_vram_reserved_mb"),
            # Inpainting: the engine's own block, relayed verbatim. Absent on
            # every other job, so ``None`` there — the same shape as every relay
            # above.
            inpaint=event.get("inpaint"),
            # keep_text_conditioning: the engine's own record, relayed verbatim.
            # Present only on a job that asked for it, so ``None`` otherwise.
            ltx23=event.get("ltx23"),
        )

    def generate_chain(
        self,
        chain_request,
        output_dir: Path,
        progress_callback: ProgressCallback | None = None,
        clip0_conditioning_paths: list[Path] | None = None,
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
    ) -> GenerationOutcome:
        """Masked AV-latent clip chain via the worker's ``generate_chain`` op.

        ONE worker invocation runs the whole chain (latents resident across
        segments) and writes ONE mp4. Progress events (per stage-1 segment, per
        stage-2 tile, decode) are streamed to ``progress_callback``; the terminal
        ``done`` carries peak VRAM + junction metadata.

        V2V continuation: when ``source_tail_path`` is set, an additive ``source``
        block ({path, context_frames}) is added to the worker payload (the app has
        already cut the fps-correct tail). The worker's ``done.chain`` then carries
        the ``v2v`` sub-dict, returned as-is in ``chain_metadata``.

        End source: when ``end_source_path`` is set, an additive ``end_source``
        block ({path, context_frames}) is added to the worker payload (the app has
        already cut or synthesised the ``context_frames + 1``-frame material). The
        worker's ``done.chain`` then carries the ``end_source`` sub-dict —
        including the ``freeze_proof`` only real latents can produce — returned
        as-is in ``chain_metadata``. ``end_source_strength`` rides on that same
        block ({path, context_frames, strength}); None -> 1.0, a hard stage-1
        freeze.

        Style/character IC-LoRA: when ``lora_paths`` is non-empty an additive
        ``loras`` block ([{path, strength[, audio_strength]}, ...]) is added to
        the worker payload (mirrors the single-generate ``loras_payload``). The
        strengths apply uniformly to every clip/stage. Absent for a no-lora
        chain; the worker clears any stale LoRA regardless.

        Reference-video CONTROL IC-LoRA (any clip count allowed by
        ``GenerateChainRequest.clips``, except a depth-preprocess adapter, which
        the API layer rejects on >1 clip with LORA_DEPTH_CHAIN_UNSUPPORTED):
        when
        ``reference_video_path`` is set an additive ``reference_video`` block
        ({path, strength, preprocess[, attention_strength]}) is added to the
        worker payload, mirroring the single-generate ``reference_payload`` (see
        :meth:`_RealBackend.generate`). ONE path is sent regardless of clip
        count -- the engine slices the single long reference into each stage-1
        segment's own window (chain_math.video_segment_windows); a reference
        shorter than the timeline just runs out (later segments generate
        without one). Absent when no reference video was requested.

        NAG (Normalized Attention Guidance, ADDITIVE/optional): when
        ``chain.nag_enabled`` an additive ``nag`` block ({negative_prompt, scale,
        tau, alpha}) is added to the worker payload, applying uniformly across
        every clip/stage. Absent for a non-NAG chain.
        """
        if not self.loaded:
            self.load()

        chain = chain_request
        clip0_conditioning_paths = clip0_conditioning_paths or []
        lora_paths = lora_paths or []
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "output.mp4"

        seed = int(seed) if seed is not None else resolve_seed(chain.seed)

        # Only clip 0 may carry conditioning images (validator enforces this).
        clip0_images: list[dict] = []
        if chain.clips[0].conditioning_images and clip0_conditioning_paths:
            clip0_images = [
                {"path": str(path), "frame_idx": ci.frame_idx, "strength": ci.strength}
                for ci, path in zip(chain.clips[0].conditioning_images, clip0_conditioning_paths)
            ]
        clips_payload = [
            {
                "prompt": chain.clip_prompt(i),
                "num_frames": chain.clips[i].num_frames,
                "images": clip0_images if i == 0 else [],
            }
            for i in range(len(chain.clips))
        ]

        target = (output_dir / "_full.mp4") if chain.crop_output is not None else output_path

        if progress_callback:
            progress_callback(None, None, 0.03)

        payload = {
            "op": "generate_chain",
            "prompt": chain.shared_prompt(),
            "width": chain.width,
            "height": chain.height,
            "frame_rate": chain.frame_rate,
            "num_steps": chain.num_inference_steps,
            "seed": seed,
            "overlap_frames": int(chain.overlap_frames),
            "overlap_strength": float(chain.overlap_strength),
            "chunked_upsample": bool(chain.chunked_upsample),
            "output_path": str(target),
            "clips": clips_payload,
        }
        # V2V continuation (additive): the app-cut fps-correct source tail. Absent
        # for a normal chain.
        if source_tail_path is not None and source_context_frames is not None:
            payload["source"] = {
                "path": str(source_tail_path),
                "context_frames": int(source_context_frames),
            }
        # A2V continuation (additive): the uploaded audio path, passed as-is (the
        # engine truncates to the timeline). Absent for a normal / V2V chain.
        if source_audio_path is not None:
            payload["audio_source"] = {"path": str(source_audio_path)}
        # Retake (additive): the app-cut window plus the glue geometry. The
        # ``is not None`` guard on BOTH the path and the request block is what
        # keeps a non-retake chain's payload free of a ``retake`` key
        # (tests/test_ltx_runner_payload.py pins the default chain key set).
        if retake_window_path is not None and getattr(chain, "retake", None) is not None:
            payload["retake"] = {
                "path": str(retake_window_path),
                "head_px": int(chain.retake.head_px),
                "tail_px": int(chain.retake.tail_px),
                "regenerate_audio": bool(chain.retake.regenerate_audio),
            }
        # End source (additive): the app-prepared tail material (a cut video or a
        # looped still — the engine sees only a video) plus the band length. The
        # ``is not None`` guard on BOTH values is what keeps a chain without an
        # end source free of an ``end_source`` key
        # (tests/test_ltx_runner_payload.py pins the default chain key set).
        if end_source_path is not None and end_source_context_frames is not None:
            payload["end_source"] = {
                "path": str(end_source_path),
                "context_frames": int(end_source_context_frames),
                "strength": (
                    1.0 if end_source_strength is None else float(end_source_strength)
                ),
            }
        # Style/character AND control IC-LoRA (additive): (path, strength[,
        # audio_strength]) per adapter, applied uniformly across the chain. Only
        # added when non-empty, so a no-lora chain carries no ``loras`` key (the
        # worker parses msg.get("loras", []) and clears stale LoRA either way).
        # ``preprocess`` is dropped here -- it is derived separately
        # below (via ``_resolve_reference_preprocess``) and only matters when a
        # reference video is also present, since a control adapter without one is
        # already rejected at the API layer (LORA_REQUIRES_REFERENCE).
        if lora_paths:
            payload["loras"] = [_lora_payload_entry(lp) for lp in lora_paths]
        # Reference-video CONTROL IC-LoRA (additive; any clip count allowed by
        # ``GenerateChainRequest.clips``, except a depth-preprocess adapter,
        # which the API layer rejects on >1 clip with
        # LORA_DEPTH_CHAIN_UNSUPPORTED): mirrors the single-generate
        # ``reference_payload`` (see :meth:`generate` above). Only added when a
        # reference video was requested, so a chain without one carries no
        # ``reference_video`` key.
        if reference_video_path is not None:
            ref_strength = (
                1.0
                if chain.reference_video_strength is None
                else float(chain.reference_video_strength)
            )
            reference_payload = {
                "path": str(reference_video_path),
                "strength": ref_strength,
                "preprocess": _resolve_reference_preprocess(lora_paths),
            }
            if chain.conditioning_attention_strength is not None:
                reference_payload["attention_strength"] = float(
                    chain.conditioning_attention_strength
                )
            payload["reference_video"] = reference_payload

        # NAG (additive): only present when enabled, so a non-NAG chain's payload
        # carries no ``nag`` key (regression contract:
        # tests/test_ltx_runner_payload.py pins the default key set).
        if chain.nag_enabled:
            payload["nag"] = {
                "negative_prompt": chain.negative_prompt,
                "scale": float(chain.nag_scale),
                "tau": float(chain.nag_tau),
                "alpha": float(chain.nag_alpha),
            }
            # VSF (additive, method switch): worker key is "method" (not
            # "neg_method") — scale/tau/alpha above stay unconditional since the
            # engine only reads them when method=="nag".
            payload["nag"]["method"] = chain.neg_method
            payload["nag"]["vsf_scale"] = chain.vsf_scale

        # Acceleration (additive): mirrors the single-generate block in
        # :meth:`generate` — an absent key is "sdpa".
        if chain.attention_backend != "sdpa":
            payload["attention_backend"] = chain.attention_backend
        # block_swap_prefetch: sent only when True; its default follows
        # ``BLOCK_SWAP_PREFETCH_DEFAULT`` (api/models.py). An omitted key means
        # off on the worker side. The key set of a default chain job is pinned
        # by test_default_payload_key_set_is_unchanged_by_acceleration in
        # tests/test_ltx_runner_payload.py.
        if chain.block_swap_prefetch:
            payload["block_swap_prefetch"] = True
        # keep_resident: mirrors the single-generate block — sent only when
        # True; its default follows ``KEEP_RESIDENT_DEFAULT`` (api/models.py),
        # and an omission means off/free-the-cache.
        if chain.keep_resident:
            payload["keep_resident"] = True
        # fused_gguf_dequant_kernel: mirrors the single-generate block (sent only
        # when True; its default follows ``FUSED_GGUF_DEQUANT_KERNEL_DEFAULT`` in
        # api/models.py).
        if chain.fused_gguf_dequant_kernel:
            payload["fused_gguf_dequant_kernel"] = True
        # keep_text_conditioning: mirrors the single-generate block (sent only
        # when True; an absent key = off). The worker's record of it rides back
        # inside the ``done`` event's ``chain`` dict as ``ltx23``.
        if chain.keep_text_conditioning:
            payload["keep_text_conditioning"] = True
        # vae_mode: mirrors the single-generate block (default "default", so the
        # key is sent only when the pruned decoder is explicitly asked for). One
        # value covers every clip and every stage of the chain.
        if chain.vae_mode != "default":
            payload["vae_mode"] = chain.vae_mode
        # stage2_window: additive — sent ONLY when the request differs from
        # chain_math.STAGE2_WINDOW_DEFAULT, so a default chain's worker payload
        # carries no ``stage2_window`` key (tests/test_ltx_runner_payload.py
        # pins the exact key set).
        if chain.stage2_window != chain_math.STAGE2_WINDOW_DEFAULT:
            payload["stage2_window"] = chain.stage2_window

        with self._lock:
            try:
                self._send(payload)
            except Exception as exc:
                raise RuntimeError("LTX worker died: " + self._stderr_tail()) from exc
            event = self._read_chain_events(progress_callback)

        kind = event.get("event")
        if kind == "error":
            raise RuntimeError(event.get("detail", "LTX worker chain generation failed"))
        if kind != "done":
            raise RuntimeError(f"LTX worker returned unexpected event: {event!r}")

        if chain.crop_output is not None:
            video_io.crop_mp4(target, output_path, chain.crop_output.width, chain.crop_output.height)
            target.unlink(missing_ok=True)

        if not output_path.exists() or output_path.stat().st_size <= 0:
            raise RuntimeError(f"LTX worker produced no/empty chain output: {output_path}")

        if progress_callback:
            progress_callback(None, None, 1.0)

        return GenerationOutcome(
            output_path=output_path,
            seed_used=event.get("seed_used", seed),
            peak_vram_mb=event.get("peak_vram_mb"),
            generation_mode="chain",
            backend=REAL_BACKEND,
            chain_metadata=event.get("chain"),
            # Acceleration: same relay as the single-generate path above.
            attention_used=event.get("attention_used"),
            block_swap_prefetch_used=event.get("block_swap_prefetch_used"),
            keep_resident_used=event.get("keep_resident_used"),
            fused_gguf_dequant_kernel_used=event.get(
                "fused_gguf_dequant_kernel_used"
            ),
            vae_mode_used=event.get("vae_mode_used"),
            peak_vram_reserved_mb=event.get("peak_vram_reserved_mb"),
        )

    def _read_chain_events(
        self, progress_callback: ProgressCallback | None, *, one_stage: bool = False
    ) -> dict:
        """Read framed events until a terminal ``done``/``error``; forward
        ``progress`` events to ``progress_callback`` and emit rate-limited INFO
        lines per stage. See :meth:`_read_worker_events`. ``one_stage`` selects
        the single-band chain progress (MiniMax H3's chain; :func:`_progress_frac`);
        the LTX chains' call is passed through exactly as before."""
        if one_stage:
            return self._read_worker_events(
                progress_callback, chain=True, prefix="chain", one_stage=True
            )
        return self._read_worker_events(progress_callback, chain=True, prefix="chain")

    def _read_worker_events(
        self,
        progress_callback: ProgressCallback | None,
        *,
        chain: bool,
        prefix: str,
        one_stage: bool = False,
    ) -> dict:
        """Shared event-receipt loop for ``generate`` and ``generate_chain``.

        Reads framed worker events until the first non-``progress`` event
        (``done``/``error``/anything unexpected) and returns it — the caller
        keeps its existing terminal-event validation. Each ``progress`` event:

        * per-step denoise stages (tqdm shim): step/total pass through to
          ``progress_callback(current_step, total_steps, frac, stage)``;
        * coarse stages (chain segment/tile/decode, encode): forwarded as
          ``(None, None, frac, stage)``;
        * chain stage-1 events (per-step ``stage1_denoise`` with a segment
          position, and the coarse per-segment ``stage1``) additionally pass
          ``clip=``/``clip_count=`` keywords (1-based clip being denoised /
          clip total) so the job store can surface "clip n/N" to the GUI. The
          keywords are only added when the position is known — every other
          event is called without them;
        * the fraction is monotone non-decreasing across the whole read (clamped
          against the last emitted value), and unknown stages never move it;
        * a rate-limited INFO line per stage — per segment / tile / clip,
          labelled ``[k/N]``, when the event carries an outer position — keeps
          the console readable (worker-measured it/s preferred when present).

        ``one_stage`` is passed through to :func:`_progress_frac` (a single
        full-size stage: the LTX 2.5 adapter sets it for Alpha Gen, the MiniMax
        H3 adapter for its generate and its chain).
        """
        stage_state: dict[str, dict] = {}
        last_frac = 0.0
        while True:
            event = self._read_event()
            if event.get("event") != "progress":
                return event
            stage = event.get("stage")
            idx = int(event.get("index", 0))
            total = max(1, int(event.get("total", 1)))
            outer_index = event.get("outer_index")
            outer_total = event.get("outer_total")
            it_s = event.get("it_s")
            is_step = stage in _STEP_STAGES
            done = idx if is_step or stage in self._COMPLETED_COUNT_STAGES else idx + 1

            label, unit = _CHAIN_STAGE_LABELS.get(stage or "", (stage or "?", "unit"))
            key = stage or ""
            if outer_index is not None and outer_total:
                # Per-segment/tile/clip timing + "started" line reset each outer unit.
                key = f"{stage}:{outer_index}"
                label = f"{label} [{int(outer_index) + 1}/{int(outer_total)}]"
            _log_stage_progress(prefix, label, unit, done, total, stage_state, key, it_s=it_s)

            frac = _progress_frac(
                stage, done, total, outer_index, outer_total,
                chain=chain, one_stage=one_stage,
            )
            if frac is None:
                frac = last_frac
            frac = max(last_frac, min(1.0, frac))
            last_frac = frac

            # Chain clip position (ADDITIVE): stage-1 events carry which clip
            # (= stage-1 segment) is being worked on. Per-step events name it
            # via the shim's outer position; the coarse per-segment event fires
            # when segment idx+1 has just completed. Keywords are only passed
            # when known, so non-stage-1 events are called without them
            # (callbacks declare clip/clip_count with None defaults).
            clip_kwargs: dict[str, int] = {}
            if chain:
                if stage == "stage1_denoise" and outer_total:
                    try:
                        clip_kwargs = {
                            "clip": int(outer_index or 0) + 1,
                            "clip_count": int(outer_total),
                        }
                    except (TypeError, ValueError):
                        clip_kwargs = {}
                elif stage == "stage1":
                    clip_kwargs = {"clip": min(idx + 1, total), "clip_count": total}

            if progress_callback:
                if is_step:
                    progress_callback(idx, total, round(frac, 3), stage, **clip_kwargs)
                else:
                    progress_callback(None, None, round(frac, 3), stage, **clip_kwargs)


# The facade's backend-class seams, bound now that both classes exist. Kept
# here rather than inside the class body because ``LTXRunner`` is declared
# FIRST (it is the file's public face) and Python evaluates a class body at
# definition time — a forward reference in the body would be a NameError.
# Declared (annotation-only) up in the class. Because the binding below sets
# them on LTXRunner itself, a subclass family inherits 2.3's value for any
# seam it does not bind, so a family binds its own ``_REAL_BACKEND_CLS``; the
# mock class may be shared (LTX25Runner and H3Runner bind both explicitly, the
# mock one to 2.3's ``_MockBackend``).
LTXRunner._REAL_BACKEND_CLS = _RealBackend
LTXRunner._MOCK_BACKEND_CLS = _MockBackend


def _hue_gradient(w: int, h: int, hue: int) -> Image.Image:
    """A cheap vertical gradient in a given hue (HSV-ish), as an RGB image."""
    from colorsys import hsv_to_rgb

    img = Image.new("RGB", (w, h))
    px = img.load()
    top = hsv_to_rgb(hue / 360.0, 0.55, 0.85)
    bot = hsv_to_rgb(hue / 360.0, 0.75, 0.35)
    for y in range(h):
        f = y / max(1, h - 1)
        r = int(255 * (top[0] * (1 - f) + bot[0] * f))
        g = int(255 * (top[1] * (1 - f) + bot[1] * f))
        b = int(255 * (top[2] * (1 - f) + bot[2] * f))
        for x in range(w):
            px[x, y] = (r, g, b)
    return img
