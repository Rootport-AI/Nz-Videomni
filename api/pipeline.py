"""POST /pipeline/load and /pipeline/unload (spec §6.1 / §6.9).

Model management (additive): /pipeline/load accepts an OPTIONAL body with a
``models`` block mapping a category (GET /models) to a registered model NAME.
No body / no block loads the current active selection (at startup, the one
remembered in the runtime state file, or the defaults when there is none). A
selection differing from the live one forces a worker rebuild (unload ->
load); the same selection is a no-op. Swap failures do NOT fall back (design
ruling: Docs/MODEL_MANAGEMENT_DESIGN.md §9, item 1).

MULTI-ENGINE (Docs/MULTI_ENGINE_DESIGN.md §6.2): the body's ``base_model``
field is the OTHER axis. ``models`` picks a file WITHIN a base model;
``base_model`` picks the base model itself (LTX 2.3 / LTX 2.5 / ...), and the
two can arrive together or alone.

WHAT A BASE-MODEL CHANGE LOADS (Docs/MULTI_ENGINE_DESIGN.md §6.3). A category
the body does not name takes the TARGET base model's remembered selection (the
runtime state, written by that base model's last successful load), so
switching back returns to the weights last used there. A remembered name that
fails the checks below falls back to ``"default"`` with a WARNING; a name the
caller sent is refused as before. That fallback happens before anything is
loaded, so it is not the "no fallback" of §9 item 1, which is about the LOAD
failing: then nothing is retried, and the remembered selection that failed is
forgotten instead, so the next switch starts from the defaults.

WHY A BASE-MODEL CHANGE PRECHECKS EVERY CATEGORY, INCLUDING THE DEFAULTS. On
an unchanged base, a category on ``"default"`` is deliberately left out of the
selection: "no override" is what keeps an all-default load's worker payload
equal to the snapshot ``tests/test_model_swap_load.py`` fixes
(``test_load_payload_byte_identical_without_selection``). But when the base
model CHANGES, every default is a different file, and skipping it would hand
the engine the new base model's weights without ever having looked inside
them — which is exactly where the KV ruling (``services.engines.check_kv``:
does this file's engine FAMILY match the base model being selected, and can
that family run this generation?) has to fire. So a base change resolves,
prechecks and rules on every category the target base model's descriptor
declares, and passes them all as explicit paths.

The price (recorded in Docs/MODEL_MANAGEMENT_DESIGN.md §9): after a
base-model change the selection carries explicit paths even for
``"default"`` names, and a later body-less load reuses it, so its
payload has the same VALUES as an all-default one but not the same BYTES.
The NAMES stay ``"default"`` throughout, so nothing a client displays — nor
metadata.json — changes.
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, Body, Depends
from pydantic import BaseModel

from api.context import AppContext
from api.deps import get_context, require_auth
from api.errors import APIError, job_busy, model_not_found, pipeline_load_failed
from services import engines
from services.base_models import BaseModelDescriptor
from services.model_registry import DEFAULT_NAME, ModelRegistry, precheck_model_file

# The same logger as the startup restore of the remembered selection
# (api/context.py): both are about what state.json remembers.
logger = logging.getLogger("ltx.state")

router = APIRouter()


class LoadPipelineRequest(BaseModel):
    """Optional body for POST /pipeline/load (additive).

    ``models``: category -> registered NAME (never a filesystem path). Absent
    categories keep the current active selection while the base model stays
    the same, so a partial block only swaps what it names; after a base-model
    change they take that base model's remembered selection (``"default"``
    where nothing usable is remembered). A caller that wants a category's
    default after a change names ``"default"`` explicitly.

    ``base_model``: descriptor id from ``GET /models``' ``base_models[]``.
    Absent keeps the current base model, so a client that never sends it sees
    no change at all.
    """

    models: dict[str, str] | None = None
    base_model: str | None = None


@router.post("/pipeline/load", dependencies=[Depends(require_auth)])
def load_pipeline(
    body: LoadPipelineRequest | None = Body(default=None),
    context: AppContext = Depends(get_context),
) -> dict:
    pm = context.pipeline_manager
    requested = (body.models if body is not None else None) or {}
    requested_base = body.base_model if body is not None else None

    if not requested and requested_base is None:
        # Bodyless (or empty) load. The response carries no ``models`` key and
        # no ``base_model`` key, so a client that sends neither field sees only
        # the keys below (test_a_bodyless_load_is_unaffected_by_the_new_axis
        # fixes the key set).
        if context.job_store.has_active():
            raise job_busy(detail="cannot load while a job is running")
        pm.load()  # raises PIPELINE_LOAD_FAILED (503) / PIPELINE_LOADING (409)
        return {"pipeline_loaded": pm.loaded, "pipeline_type": pm.pipeline_type, "state": pm.state}

    registry = context.model_registry
    # Unknown base model -> 404 MODEL_NOT_FOUND, naming the known ids (the
    # registry's own _base_id raises exactly that). Done FIRST: which
    # categories are legal is a question about this base model, not about the
    # one that happens to be active.
    effective_base = requested_base if requested_base is not None else pm.active_base_model
    descriptor = registry.descriptor(effective_base)
    base_changed = effective_base != pm.active_base_model
    categories = tuple(descriptor.categories)

    for category, name in requested.items():
        if category not in categories:
            raise model_not_found(
                category,
                name,
                detail=(
                    f"unknown category for base model '{effective_base}'; "
                    f"known: {list(categories)}"
                ),
            )

    if context.job_store.has_active():
        raise job_busy(detail="cannot swap models while a job is running")

    registry.rescan()  # a just-downloaded file must be selectable without a restart

    # Effective NAME per category: requested wins. Otherwise, while the BASE
    # MODEL is unchanged, the current active name; after a base-model change,
    # the TARGET base model's remembered selection (empty when nothing is
    # remembered for it).
    # The current base model's names are never carried over: another base
    # model has another set of registered names.
    carried = (
        context.runtime_state.selection_for(effective_base)
        if base_changed
        else pm.active_models
    )
    effective = {c: requested.get(c, carried.get(c, DEFAULT_NAME)) for c in categories}
    # The categories whose name came from that memory. Only these fall back to
    # "default" when the name no longer passes the checks (the file was
    # deleted or replaced, or it was a config.yaml name, which only the ACTIVE
    # base model carries).
    from_memory = (
        {c for c, name in effective.items() if c not in requested and name != DEFAULT_NAME}
        if base_changed
        else set()
    )

    selection: dict[str, str] = {}
    for category in categories:
        name = effective[category]
        if name == DEFAULT_NAME and not base_changed:
            # "default" on the SAME base model means "no payload override",
            # which keeps an all-default load's worker payload equal to the
            # snapshot tests/test_model_swap_load.py fixes.
            continue
        try:
            path = _checked_path(registry, descriptor, effective_base, category, name)
        except APIError as exc:
            if category not in from_memory:
                raise
            logger.warning(
                "state.json の '%s' (%s, ベースモデル '%s') は使えないため default へ"
                "戻します (%s): %s",
                name,
                category,
                effective_base,
                exc.code,
                exc.detail or exc.message,
            )
            effective[category] = DEFAULT_NAME
            from_memory.discard(category)
            path = _checked_path(registry, descriptor, effective_base, category, DEFAULT_NAME)
        selection[category] = str(path)

    if pm.loaded and not base_changed and effective == pm.active_models:
        # Already live: do NOT restart the worker for an identical selection.
        return _response(pm)

    try:
        if pm.loaded:
            pm.reload(selection, effective, base_model=effective_base)  # forced rebuild
        else:
            pm.load(selection=selection, active_names=effective, base_model=effective_base)
    except APIError as exc:
        if not from_memory or exc.code != "PIPELINE_LOAD_FAILED":
            raise
        # The remembered combination itself failed to load. Nothing was
        # written (PipelineManager remembers on success only), so a switch
        # that names no weights — all the operating panel ever sends — would
        # retry the same combination forever. Forgetting it lets the next
        # switch start from the defaults.
        context.runtime_state.forget(effective_base)
        note = (
            f"覚えていた {descriptor.display_name} の重みの選択を消しました。"
            "もう一度切り替えると default で読み込みます。"
        )
        raise pipeline_load_failed(
            detail=f"{exc.detail} {note}" if exc.detail else note
        ) from exc
    return _response(pm)


def _checked_path(
    registry: ModelRegistry,
    descriptor: BaseModelDescriptor,
    base_model: str,
    category: str,
    name: str,
) -> Path:
    """Resolve ``name`` for one category of ``base_model`` and run the checks
    made before any worker is touched. Raises the first failure's
    ``APIError``: 404 MODEL_NOT_FOUND / 422 MODEL_FILE_MISSING (resolve),
    422 MODEL_INCOMPATIBLE (precheck, KV ruling)."""
    path = registry.resolve(category, name, base_model=base_model)
    # The category descriptor of the TARGET base model states which
    # extensions this category accepts, and the KV dict read on the way
    # back (from a GGUF header, or in the same keys from a quantized
    # safetensors transformer's header) is what the engine-generation
    # ruling judges on.
    kv = precheck_model_file(  # MODEL_INCOMPATIBLE (422)
        category,
        name,
        path,
        descriptor=descriptor.categories.get(category),
        engine_family=descriptor.engine_family,
    )
    # The KV ruling (Docs/MULTI_ENGINE_DESIGN.md §2.1 / §2.3). ``engines.check_kv``
    # first rules on WHICH ENGINE the file belongs to — the KV is the judge,
    # the chosen base model is what it is judged against — and refuses a
    # mismatch with a message naming the base model to pick instead. Only
    # then does the family's own adapter rule on architecture + generation.
    # The dispatcher imports adapters lazily, so this endpoint still pulls
    # in exactly one engine: the one being loaded.
    engines.check_kv(descriptor, category, name, kv)
    return path


def _response(pm) -> dict:
    return {
        "pipeline_loaded": pm.loaded,
        "pipeline_type": pm.pipeline_type,
        "state": pm.state,
        "base_model": pm.active_base_model,
        "models": dict(pm.active_models),
    }


@router.post("/pipeline/unload", dependencies=[Depends(require_auth)])
def unload_pipeline(context: AppContext = Depends(get_context)) -> dict:
    if context.job_store.has_active():
        raise job_busy(detail="cannot unload while a job is running")
    pm = context.pipeline_manager
    pm.unload()
    return {"pipeline_loaded": pm.loaded, "state": pm.state}
