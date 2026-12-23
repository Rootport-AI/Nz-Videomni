"""POST /generate/chain — start a clip-concatenation chain job.

Additive to the frozen single-``/generate`` contract: a base prompt + a list of
clip specs are generated sequentially (each seeded from the previous clip's
carry latent) and concatenated into one continuous ``output.mp4``. Reuses the
single-job guard (busy -> 409).
"""

from __future__ import annotations

import random
import secrets
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends

from api.context import AppContext
from api.deps import get_context, require_auth
from api.errors import (
    APIError,
    dynamic_prompt_cycle,
    dynamic_prompt_empty,
    end_source_not_found,
    job_busy,
    lora_depth_chain_unsupported,
    lora_preprocess_conflict,
    lora_requires_reference,
    reference_requires_control_lora,
    reference_resolution_invalid,
    retake_video_not_found,
    source_audio_not_found,
    source_video_not_found,
)
from api.generate import (
    check_references_exist,
    preflight_engine_files,
    spawn_job_thread,
    validate_post_expansion_lora_deps,
    validate_post_strip_nag,
)
from api.models import GenerateChainRequest, GenerateChainResponse, compose_clip_prompt
from services import engines
from services.dynamic_prompts import (
    LazyWildcardStore,
    WildcardCycleError,
    expand_dynamic_prompt,
)
from services.lora_tags import (
    merge_and_dedupe_loras,
    parse_lora_prompt,
    strip_lora_tags_only,
)
from services.ltx_runner import resolve_seed

router = APIRouter()


@router.post(
    "/generate/chain",
    response_model=GenerateChainResponse,
    status_code=202,
    dependencies=[Depends(require_auth)],
)
def generate_chain(
    request: GenerateChainRequest,
    background_tasks: BackgroundTasks,
    context: AppContext = Depends(get_context),
) -> GenerateChainResponse:
    # ── Engine feature scope ────────────────────────────────────────────────
    # Chained, Retake, End source, V2V continuation and A2V are all shapes of
    # THIS request, and which of them an engine can serve is a FIELD-BY-FIELD
    # answer, not one blanket yes/no. Hence the body is passed. The fields each
    # engine refuses are listed in its adapter's ``CHAIN_REJECT_TABLE``. A
    # DEFAULT chain passes on every engine, because every predicate in those
    # tables tests "differs from the default".
    #
    # STAYS AHEAD OF THE UPLOAD LOOKUPS BELOW. "This engine cannot do that" is a
    # fact about the server; "that video does not exist" is a fact about the
    # request. Answering the second first would send the user to fix something
    # that is not the problem.
    family = context.pipeline_manager.active_engine_family
    engines.reject_chain(family, request)

    # ── Dynamic Prompts & <lora:...> preprocessing ──────────────────────────
    # Runs AFTER reject_chain and BEFORE validate_chain_for_family (mirroring
    # api/generate.py). Shared ``prompt`` is expanded once for the whole chain
    # (keeping Stage-2 alignment) and its ``<lora:...>`` tags merge into
    # ``request.loras``; per-clip prompts and ``negative_prompt`` expand
    # independently and only strip ``<lora:...>`` tags (not applied as LoRAs).
    resolved_seed: int | None = None
    dynamic_prompts_meta: dict[str, Any] | None = None
    if request.dynamic_prompts_enabled:
        resolved_seed = resolve_seed(request.seed)
        prompt_seed = (
            resolved_seed
            if request.dynamic_prompts_link_seed
            else secrets.randbelow(2**31)
        )
        rng = random.Random(prompt_seed)
        lazy_store = LazyWildcardStore(context.config.wildcards_dir)

        original_prompt = request.prompt
        original_negative = request.negative_prompt
        original_clip_prompts = [c.prompt for c in request.clips]

        try:
            expanded_prompt = expand_dynamic_prompt(
                original_prompt, lazy_store=lazy_store, rng=rng
            )
            expanded_clips = [
                expand_dynamic_prompt(cp, lazy_store=lazy_store, rng=rng)
                if cp
                else cp
                for cp in original_clip_prompts
            ]
            expanded_negative = (
                expand_dynamic_prompt(original_negative, lazy_store=lazy_store, rng=rng)
                if original_negative
                else original_negative
            )
        except WildcardCycleError as exc:
            raise dynamic_prompt_cycle(exc.cycle) from exc

        parsed = parse_lora_prompt(expanded_prompt)
        request.prompt = parsed.stripped_prompt
        request.loras = merge_and_dedupe_loras(request.loras, parsed.loras)
        for clip, expanded_clip in zip(request.clips, expanded_clips):
            if expanded_clip:
                clip.prompt = strip_lora_tags_only(expanded_clip)
            else:
                clip.prompt = expanded_clip
        if expanded_negative:
            request.negative_prompt = strip_lora_tags_only(expanded_negative)
        else:
            request.negative_prompt = expanded_negative

        if family == "h3":
            if any(
                compose_clip_prompt(original_prompt, orig_cp)
                and not compose_clip_prompt(request.prompt, c.prompt)
                for orig_cp, c in zip(original_clip_prompts, request.clips)
            ):
                raise dynamic_prompt_empty("prompt")
        elif (
            request.retake is None
            and any(compose_clip_prompt(original_prompt, cp) for cp in original_clip_prompts)
            and not any(compose_clip_prompt(request.prompt, c.prompt) for c in request.clips)
        ):
            raise dynamic_prompt_empty("prompt")

        validate_post_expansion_lora_deps(request)

        if request.dynamic_prompts_write_template:
            dynamic_prompts_meta = {
                "enabled": True,
                "seed_linked": request.dynamic_prompts_link_seed,
                "prompt_seed": prompt_seed,
                "prompt_template": original_prompt,
                "clip_prompt_templates": original_clip_prompts,
            }
            if original_negative:
                dynamic_prompts_meta["negative_prompt_template"] = original_negative
    else:
        for clip in request.clips:
            if clip.prompt:
                clip.prompt = strip_lora_tags_only(clip.prompt)
        if request.negative_prompt:
            request.negative_prompt = strip_lora_tags_only(request.negative_prompt)
        if request.loras:
            request.loras = merge_and_dedupe_loras(request.loras, [])

    validate_post_strip_nag(request)
    # The family's numeric rules (LTX: services/engines/ltx/chain_rules.py), in
    # a 422 of the pydantic shape. AFTER the feature scope (what the engine
    # cannot do comes first) and BEFORE the upload lookups (a malformed request
    # is answered without touching the stores). Also writes the family's
    # defaults back (MiniMax H3's steps / shifts / VRAM 16GB mode / overlap_pixel_frames /
    # source_video.context_frames), so the job record, the log and the adapter see numbers.
    engines.validate_chain_for_family(family, request)
    # The engine-side files the chain needs (MiniMax H3's pi-H3: the file is
    # there and matches the selected transformer), with the single path's
    # check, before a job exists. Chained, V2V and Retake all come through here.
    preflight_engine_files(context, request)

    # Validate clip-0 conditioning images exist up front (only clip 0 may carry
    # them; the model validator already enforces that).
    for ci in request.clips[0].conditioning_images:
        context.upload_store.path_for(ci.image_id)  # raises IMAGE_NOT_FOUND

    # Reference (Ref2VA, MiniMax H3): each clip's references must name uploads
    # of their own kind's store (404 REFERENCE_NOT_FOUND naming
    # clips[i].references[j]), before a job is reserved. A check only — the
    # job resolves the paths itself (run_chain_job, from the stored chain
    # request). An LTX engine never gets here (its CHAIN_REJECT_TABLE refused
    # the field above); the counts and slots were checked by
    # validate_chain_for_family.
    for clip_index, clip in enumerate(request.clips):
        check_references_exist(context, clip.references, clip_index=clip_index)

    # A clip's own A2V (MiniMax H3, 台帳 §1-120): every clip's audio_id must
    # resolve (404 naming clips[i].source_audio), then each distinct upload is
    # measured once and each clip's span checked (422 SOURCE_AUDIO_TOO_SHORT /
    # SOURCE_AUDIO_SILENT, the single A2V's codes) BEFORE a job is reserved. An
    # LTX engine never gets here (its CHAIN_REJECT_TABLE refused the field).
    if any(clip.source_audio is not None for clip in request.clips):
        for clip_index, clip in enumerate(request.clips):
            if clip.source_audio is None:
                continue
            try:
                context.audio_upload_store.path_for(clip.source_audio.audio_id)
            except APIError:
                raise source_audio_not_found(clip.source_audio.audio_id, clip_index=clip_index)
        context.pipeline_manager.preflight_chain_clip_source_audio(request.clips, request.frame_rate)

    # V2V continuation: resolve the source video (404) and preflight it (422 for
    # too-short) BEFORE reserving a job — same up-front-failure discipline as the
    # conditioning-image check above (precedent api/generate.py).
    if request.source_video is not None:
        try:
            context.video_upload_store.path_for(request.source_video.video_id)
        except APIError:
            raise source_video_not_found(request.source_video.video_id)
        context.pipeline_manager.preflight_source_video(
            request.source_video, request.frame_rate
        )

    # A2V: resolve the source audio (404) and preflight it (422 for too-short)
    # BEFORE reserving a job — same up-front-failure discipline as source_video.
    if request.source_audio is not None:
        try:
            context.audio_upload_store.path_for(request.source_audio.audio_id)
        except APIError:
            raise source_audio_not_found(request.source_audio.audio_id)
        context.pipeline_manager.preflight_source_audio(
            request.source_audio,
            [c.num_frames for c in request.clips],
            request.frame_rate,
            request.overlap_frames,
        )

    # Retake: resolve the source video (404) and preflight the window (422 when
    # it runs past the upload, or when the window's original audio is asked for
    # -- regenerate_audio=false on LTX, audio_strength > 0 on MiniMax H3 -- and
    # the upload is silent) BEFORE reserving a job — same up-front-failure
    # discipline as source_video/source_audio above. The window's GEOMETRY was
    # already settled by the family's chain validation; what is checked here is
    # only whether the uploaded material actually contains it.
    if request.retake is not None:
        try:
            context.video_upload_store.path_for(request.retake.video_id)
        except APIError:
            raise retake_video_not_found(request.retake.video_id)
        context.pipeline_manager.preflight_retake_window(
            request.retake, request.clips[0].num_frames, request.frame_rate
        )

    # End source: resolve the upload (404) and, for a VIDEO, preflight its length
    # (422 when it cannot supply context_frames + 1 frames) BEFORE reserving a
    # job — same up-front-failure discipline as the blocks above. The id resolves
    # against a DIFFERENT store depending on which kind was sent (the schema
    # guarantees exactly one of the two is set): videos live in the reference/
    # continuation video store, stills in the conditioning-image store. An image
    # needs no length check at all — it is looped to whatever length the band
    # asks for. The tail band's GEOMETRY was already settled by the schema +
    # chain_math; what is checked here is only whether the uploaded material
    # actually contains it.
    if request.end_source is not None:
        if request.end_source.video_id is not None:
            try:
                context.video_upload_store.path_for(request.end_source.video_id)
            except APIError:
                raise end_source_not_found(request.end_source.video_id)
            context.pipeline_manager.preflight_end_source(
                request.end_source, request.frame_rate
            )
        else:
            try:
                context.upload_store.path_for(request.end_source.image_id)
            except APIError:
                raise end_source_not_found(request.end_source.image_id)

    # Reference-video CONTROL IC-LoRA (ADDITIVE, on any clip count the schema
    # allows): validate the reference video up front, mirroring api/generate.py.
    if request.reference_video_id is not None:
        context.video_upload_store.path_for(request.reference_video_id)  # 404 if missing
        # CONTROL adapters declare reference_downscale_factor=2 (union-control
        # family) or 1 (deblur). Under factor 2 the reference is consumed at half
        # output resolution on the 64-grid, so width/height not divisible by 128
        # crashes the worker's VAE encode. The check is applied to every reference
        # request (merely conservative for factor 1, which needs only 64) --
        # mirrors api/generate.py.
        if request.width % 128 != 0 or request.height % 128 != 0:
            raise reference_resolution_invalid(request.width, request.height)

    # Style/character + reference-video CONTROL IC-LoRA (ADDITIVE): resolve every
    # requested adapter (404 unknown/missing) up front — same discipline as
    # api/generate.py — and inspect its kind:
    #   * a CONTROL adapter (union-control / pixel-spatial-upscaler) derives its
    #     conditioning from a reference video, on any clip count the schema
    #     allows: it needs the reference_video_id, exactly like the
    #     single-generate check (LORA_REQUIRES_REFERENCE);
    #   * a depth-preprocess CONTROL adapter is the one exception: it is
    #     rejected outright on a >1-clip chain (LORA_DEPTH_CHAIN_UNSUPPORTED) —
    #     the depth preprocessor (Video-Depth-Anything) is a whole-clip design
    #     that cannot process a chain-length reference; lifting this needs
    #     engine-side chunking of the depth preprocess;
    #   * conversely a reference video is ONLY consumable through a control
    #     adapter (its downscale factor comes from that adapter's metadata), so a
    #     reference + style-only chain is rejected here
    #     (REFERENCE_REQUIRES_CONTROL_LORA, mirrors api/generate.py);
    #   * a single reference video can only be turned into ONE control signal, so
    #     >1 distinct non-"none" preprocess kind is a conflict (mirrors
    #     api/generate.py).
    preprocess_kinds: set[str] = set()
    control_names: list[str] = []
    depth_names: list[str] = []
    for spec in request.loras:
        context.lora_registry.resolve(spec.name, spec.strength)  # 404 if unknown/missing
        entry = context.lora_registry.info(spec.name)
        if entry.kind == "control":
            control_names.append(spec.name)
        if entry.preprocess != "none":
            preprocess_kinds.add(entry.preprocess)
        if entry.preprocess == "depth":
            depth_names.append(spec.name)
    if depth_names and len(request.clips) > 1:
        raise lora_depth_chain_unsupported(depth_names)
    if control_names:
        if request.reference_video_id is None:
            raise lora_requires_reference(control_names)
    if request.reference_video_id is not None and not control_names:
        raise reference_requires_control_lora([spec.name for spec in request.loras])
    if len(preprocess_kinds) > 1:
        raise lora_preprocess_conflict(sorted(preprocess_kinds))

    # Loading guard: without this, a load in flight would still return 202 and
    # the job would only die later, inside the job thread, as GENERATION_FAILED.
    # Checked BEFORE the job-busy guard because loading is the stronger claim
    # (same order the frontend's status badge uses).
    context.pipeline_manager.reject_if_loading()

    # Single-job guard: atomically reserve, else 409 JOB_BUSY.
    job = context.job_store.create_chain_if_idle(
        request,
        resolved_seed=resolved_seed,
        dynamic_prompts_meta=dynamic_prompts_meta,
    )
    if job is None:
        raise job_busy()

    # Mock backend -> BackgroundTasks (preserves TestClient sync semantics the
    # suite relies on); real backend -> dedicated daemon thread so a long chain
    # job doesn't starve the polling GET /jobs / self-POSTs (see api/generate.py,
    # including the start-failure guard that fails the job instead of orphaning it).
    if (context.config.model.backend or "auto").strip().lower() == "mock":
        background_tasks.add_task(context.pipeline_manager.run_chain_job, job)
    else:
        spawn_job_thread(context.pipeline_manager.run_chain_job, job)

    return GenerateChainResponse(
        job_id=job.job_id,
        status=job.status,
        created_at=job.created_at,
        num_clips=len(request.clips),
    )
