"""Pipeline manager (spec §7.4).

Owns pipeline load/unload lifecycle, auto-load on first generation, OOM cleanup,
and runs a job to completion on a background thread: updates the JobRecord,
encodes the video (via the runner), and writes ``metadata.json`` (spec §6.6).
"""

from __future__ import annotations

import logging
import platform
import sys
import threading
import time
from pathlib import Path

import chain_math
import h3_chain_math
import h3_format
import h3_pih3_format
from api.errors import (
    APIError,
    end_source_too_short,
    gpu_oom,
    generation_failed,
    inpaint_window_out_of_range,
    pipeline_load_failed,
    pipeline_loading,
    retake_video_no_audio,
    retake_window_out_of_range,
    source_audio_silent,
    source_audio_too_short,
    source_video_too_short,
)
from api.models import (
    EndSourceSpec,
    InpaintSpec,
    JobResult,
    JobStatus,
    RetakeSpec,
    SingleSourceAudioSpec,
    SourceAudioSpec,
    SourceVideoSpec,
)
from config import AppConfig
from services import gpu_info, video_io
from services.audio_upload_store import AudioUploadStore
from services.base_models import BaseModelDescriptor
from services.engines import runner_class_for
from services.job_store import JobRecord, JobStore, now_iso
from services.low_vram import build_low_vram_settings, safe_memory_cleanup
from services.lora_registry import LoraRegistry
from services.ltx_runner import LTXRunner, resolve_seed
from services.recipe_paths import relativize_recipe_paths
from services.model_registry import CATEGORIES, DEFAULT_NAME, ModelRegistry
from services.runtime_state import RuntimeState
from services.upload_store import UploadStore
from services.video_upload_store import VideoUploadStore
from services.weight_identity import WeightIdentity, transformer_path

logger = logging.getLogger("ltx.pipeline")


def _peak_vram_suffix(peak_vram_mb) -> str:
    """`` peak_vram=NNNNMB`` for a truthy peak, else ``""`` (mock reports 0/None)."""
    try:
        peak = int(peak_vram_mb)
    except (TypeError, ValueError):
        return ""
    return f" peak_vram={peak}MB" if peak > 0 else ""


def _is_oom(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return "outofmemory" in name or "out of memory" in msg or "cuda oom" in msg


def _failure_reason(exc: BaseException) -> str:
    """The reason a failed job's ``error`` shows. ``str(APIError)`` is its message only.
    These two codes have a fixed message and put the reason in ``detail``; the other codes
    a job can raise name the reason in their message."""
    if isinstance(exc, APIError) and exc.detail:
        if exc.code == "GENERATION_FAILED":
            return exc.detail
        if exc.code == "PIPELINE_LOAD_FAILED":
            return f"{exc.message}: {exc.detail}"
    return str(exc)


# Console job-info logging (owner requirement): the operator watches the uvicorn
# console and needs to see, per job, the real seed, the base weight file, the
# LoRAs, and the prompt. These helpers build that one INFO line safely.
_PROMPT_LOG_MAX = 200


def _prompt_for_log(prompt: str, limit: int = _PROMPT_LOG_MAX) -> str:
    """One-line, length-capped rendering of a prompt for the console.

    The prompt is raw USER input, so newlines/tabs are escaped (log-injection
    safe — a crafted prompt can't forge extra log lines) and the text is capped
    at ``limit`` chars with an ellipsis so a very long prompt can't flood the
    console. ASCII-only punctuation is used so the line stays encodable on a
    legacy (cp932) console even when the prompt body itself is non-ASCII.
    """
    text = (
        (prompt or "")
        .replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    if len(text) > limit:
        text = text[:limit] + "..."
    return text


def _probe_source_audio(path: Path) -> dict:
    """ffprobe facts of an uploaded source audio, as metadata["a2v"]["source"]
    records them (each ``None`` when unmeasured)."""
    sample_rate, channels = video_io.probe_audio_stream(path)
    return {
        "duration_sec": video_io.probe_duration(path),
        "sample_rate": sample_rate,
        "channels": channels,
    }


def _loras_for_log(specs, resolved) -> str:
    """``name(strength=R)[, audio=A]`` per adapter, or ``none``.

    ``specs`` are the request ``LoraSpec``s (friendly NAME + strength);
    ``resolved`` are the registry ``ResolvedLora``s in the SAME order.
    ``LoraRegistry.resolve`` returns the requested strength untouched (no
    alpha/rank metadata multiplier), so requested and effective strength are
    the same number and only that one is printed. The ``audio=`` segment is
    appended only when the resolved audio_strength is not None (a
    video-axis-only job prints no ``audio=`` segment).
    """
    if not specs:
        return "none"
    parts: list[str] = []
    for i, spec in enumerate(specs):
        part = f"{spec.name}(strength={spec.strength:g})"
        audio_eff = resolved[i][3] if i < len(resolved) and len(resolved[i]) > 3 else None
        if audio_eff is not None:
            part += f", audio={float(audio_eff):g}"
        parts.append(part)
    return ", ".join(parts)


def _lora_metadata_entry(spec, registry: LoraRegistry) -> dict:
    """One ``ic_lora.loras[]`` row: ``name``/``strength``/``preprocess`` plus
    ``audio_strength`` — added only when the spec carries one, so a
    video-axis-only job's row has no ``audio_strength`` key.
    """
    entry = {
        "name": spec.name,
        "strength": spec.strength,
        "preprocess": registry.preprocess_for(spec.name),
    }
    audio_strength = getattr(spec, "audio_strength", None)
    if audio_strength is not None:
        entry["audio_strength"] = audio_strength
    return entry


class PipelineManager:
    STATE_UNLOADED = "unloaded"
    STATE_LOADING = "loading"
    STATE_READY = "ready"
    STATE_RUNNING = "running"
    STATE_ERROR = "error"

    def __init__(
        self,
        config: AppConfig,
        job_store: JobStore,
        upload_store: UploadStore,
        video_upload_store: VideoUploadStore | None = None,
        lora_registry: LoraRegistry | None = None,
        audio_upload_store: AudioUploadStore | None = None,
        descriptor: BaseModelDescriptor | None = None,
        runtime_state: RuntimeState | None = None,
        active_base_model: str | None = None,
        active_models: dict[str, str] | None = None,
        active_selection_paths: dict[str, str] | None = None,
        model_registry: ModelRegistry | None = None,
        weight_identity: WeightIdentity | None = None,
    ):
        self.config = config
        self.job_store = job_store
        self.upload_store = upload_store
        # Reference-video store + IC-LoRA name registry. Defaulted so
        # constructions that omit them (tests) work; the app always injects them.
        self.video_upload_store = video_upload_store or VideoUploadStore(config)
        # A2V: source-audio store. Defaulted like the video store so
        # constructions that omit it work; the app always injects it.
        self.audio_upload_store = audio_upload_store or AudioUploadStore(config)
        self.lora_registry = lora_registry or LoraRegistry(config)
        self.low_vram = build_low_vram_settings(config)
        # ``descriptor``: the base model this pipeline serves. The app injects
        # the descriptor of the active base model restored from the runtime
        # state; None lets the runner resolve it lazily from
        # config.manifest_dir (tests/tools). Read back through
        # ``self.runner.descriptor`` so there is ONE resolution rule, not two.
        #
        # WHICH RUNNER CLASS depends on the descriptor's engine family. A None
        # descriptor keeps ``LTXRunner``: resolving the family would mean
        # loading the manifests here, and constructing a manager is
        # deliberately free of file reads — the lazy default is the first
        # declared base model (manifest file order under config.manifest_dir),
        # which the shipped manifests make an ``ltx``-family one.
        runner_cls = LTXRunner if descriptor is None else runner_class_for(descriptor.engine_family)
        self.runner = runner_cls(config, self.low_vram, descriptor)
        # Server runtime state: the file that remembers the last active base
        # model + selection across restarts. Defaulted so constructions that
        # omit it (tests, tools) work; the app always injects the one it read
        # at startup. This manager writes it on a successful load/reload ONLY
        # — see :meth:`_remember`.
        self.runtime_state = runtime_state or RuntimeState(config.state_path)
        # The model registry, needed for exactly two things: looking up the
        # descriptor of a base model a load asks to switch TO, and publishing
        # the new active base back to it afterwards. None for the standalone
        # constructions (tests, outputs/ drivers) that never pass a
        # ``base_model`` — see :meth:`_apply_base_model`.
        self.model_registry = model_registry
        # The base model this pipeline currently serves. Injected by the app
        # from the runtime state; None here means "whatever the runner's
        # descriptor turns out to be", resolved LAZILY (see the property) so
        # constructing a manager reads no manifest file. The request-level
        # axis that CHANGES it is POST /pipeline/load's ``base_model``.
        self._active_base_model: str | None = active_base_model
        self.state = self.STATE_UNLOADED
        self._lock = threading.Lock()
        # Model management: the category NAME used by the last successful load
        # ("default" until an explicit selection succeeds). Read by GET /models;
        # retained while the worker is unloaded — load-state questions belong to
        # ``pipeline_loaded`` (design ruling §9-6). Never updated on a failed
        # swap-load (the previous successful selection stays authoritative).
        # ``active_models``: seeded from the runtime state when the app
        # injects one, so a restart resumes the operator's last combination
        # instead of reverting to the shipped defaults. Always spans the full
        # CATEGORIES set — a remembered name for a category this build does not
        # know is dropped, and a category the state never mentioned falls back
        # to "default", so the map's SHAPE is the same on every boot.
        self.active_models: dict[str, str] = {
            c: (active_models or {}).get(c, DEFAULT_NAME) for c in CATEGORIES
        }
        # The resolved ABSOLUTE paths behind active_models' non-default names
        # (empty while everything is default). A selection-less load() reuses
        # these, so auto-load-on-generate after an unload keeps the active
        # (possibly swapped) combination instead of silently reverting.
        #
        # SEEDED TOGETHER WITH ``active_models`` OR NOT AT ALL. The two are one
        # fact in two halves — the names a client sees and the files the worker
        # gets — and the app resolves the restored names to paths before
        # construction (AppContext._restore_selection) precisely so a restart
        # can never leave this half empty while the other half claims a
        # non-default selection.
        self._active_selection_paths: dict[str, str] = dict(active_selection_paths or {})
        # Hash cache that tells which known weight (descriptor
        # ``known_weights``) the loaded transformer is. Read ONCE here, next to
        # the state file; written by :meth:`_identify_transformer` and read by
        # GET /models (``transformer_role``).
        self.weight_identity = weight_identity or WeightIdentity.for_config(config)
        # The H3 transformer's weight kind (``h3_format.quant_class``: "int8" /
        # "fp8" / "w4a8" / "bf16_blocks"), or None (LTX, no file, unreadable header). Written by
        # :meth:`identify_quant_class` when the selection changes (a successful
        # load/reload, and once at startup for the restored one); read by
        # GET /models (``transformer_quant_class``). An unload keeps it, like
        # ``active_models``.
        self.transformer_quant_class: str | None = None

    # --------------------------------------------------------------- status

    @property
    def loaded(self) -> bool:
        return self.runner.loaded

    @property
    def active_base_model(self) -> str:
        """Id of the base model this pipeline serves.

        Read-only from the outside: it changes only through a SUCCESSFUL
        ``load``/``reload`` that named a different base model. Retained across
        an unload, exactly like ``active_models`` — "what is selected" and
        "what is loaded right now" are separate questions (design ruling §9-6).
        """
        if self._active_base_model is None:
            self._active_base_model = self.runner.descriptor.id
        return self._active_base_model

    @property
    def active_engine_family(self) -> str:
        """Engine family that would run a job submitted right now.

        Read from the RUNNER's descriptor, not from ``active_base_model``: the
        runner object is what actually holds the worker (``_point_runner_at``
        replaces it when a switch crosses families), so its descriptor is the
        engine that a job reaches — while ``active_base_model`` is a NAME the
        client asked for, which can legitimately be a step ahead of the runner
        during a load that has not committed yet.
        """
        return self.runner.descriptor.engine_family

    @property
    def pipeline_type(self) -> str:
        return self.runner.pipeline_type

    def vram_status_block(self) -> dict:
        return self.low_vram.status_block(
            low_vram_disabled_required=self.config.limits.low_vram_disabled_required
        )

    # Acceleration backends advertised by GET /status: the values
    # ``attention_backend`` accepts. ``vae_mode`` is deliberately NOT
    # advertised here — whether it can run depends on the pruned decoder file
    # at job time, not on the server environment, so a /status answer could
    # disagree with what a job gets (spec §6.5b).
    ATTENTION_BACKENDS = ["sdpa", "sage"]

    def acceleration_status_block(self) -> dict:
        """The ``acceleration`` block for GET /status.

        Sibling of :meth:`vram_status_block` (the FROZEN ``vram_optimization``
        block is untouched by this feature). This method is the single place the
        sage-availability TRUTH TABLE lives:

        =========================  ==========================================
        server state               ``sage_available``
        =========================  ==========================================
        mock backend               ``False`` (no engine exists at all)
        pipeline not loaded        engine-venv FILE probe
        pipeline loaded            the WORKER's own probe, authoritative (H3: a real sage call)
        load failed / unloaded     engine-venv FILE probe (no live worker)
        =========================  ==========================================

        The two probe routes are intentionally different answers to different
        questions: the file probe says "sage COULD be importable", the worker's
        says "sage IS importable in the process that would use it" (it catches
        a DLL/ABI failure the file probe cannot see). ``pipeline_loaded`` in the
        same /status payload already tells a client which route produced the
        value, so no extra ``sage_source`` field is exposed.

        ``spark_h3_available`` (MiniMax H3's Spark-H3, Docs/MINIMAX_H3_DESIGN.md
        §6.11) follows the SAME four-row table: the file probe is
        ``<the engine venv>/Lib/site-packages/spark_h3_kitchen``, the worker's
        is its ``ready`` event's ``spark_h3_available``. An LTX runner's venv
        has no kit and its worker sends no such key, so it reads False there.
        """
        return {
            "attention_backends": list(self.ATTENTION_BACKENDS),
            "sage_available": self._sage_available(),
            "spark_h3_available": self._spark_h3_available(),
            # Block-swap prefetch (VERIFICATION_LOG §44). Judged by the same
            # ``block_swap_blocks_on_gpu`` expression the load payload uses (see
            # _block_swap_prefetch_available), NOT the display-only
            # ``low_vram.block_swap`` bool — that bool is never read on the real
            # path, so it can disagree with what the worker is sent.
            "block_swap_prefetch_available": self._block_swap_prefetch_available(),
        }

    def _sage_available(self) -> bool:
        if self.runner.is_mock:
            return False
        worker_value = self.runner.worker_sage_available
        if worker_value is not None:
            return worker_value
        return self.runner.sage_available

    def _spark_h3_available(self) -> bool:
        if self.runner.is_mock:
            return False
        worker_value = self.runner.worker_spark_h3_available
        if worker_value is not None:
            return worker_value
        return self.runner.spark_h3_available

    def _block_swap_prefetch_available(self) -> bool:
        """True when the load payload asks the worker to keep a positive
        number of blocks on GPU.

        Uses the same ``self.low_vram.block_swap_blocks_on_gpu or 8`` expression
        as the LTX 2.3 load payload (``services/engines/ltx/adapter.py``'s
        ``_RealBackend._build_load_payload``); the LTX 2.5 adapter substitutes
        its own ``DEFAULT_BLOCKS_ON_GPU``. Whether the engine then swaps at all
        (it does not when the blocks on GPU cover every block) is not checked
        here.
        """
        if self.runner.is_mock:
            return False
        return int(self.low_vram.block_swap_blocks_on_gpu or 8) > 0

    def pi_h3_status_block(self) -> dict:
        """The top-level ``pi_h3`` block for GET /status: which pi-H3 versions are
        installed (Docs/MINIMAX_H3_DESIGN.md 裁定 118 ④).

        ``{"available": {choice: bool}}``, always every choice of
        ``h3_pih3_format.PI_H3_CHOICES``, in its order (``"off"`` is not one).
        A choice is True when the MiniMax H3 descriptor (engine family ``"h3"``)
        declares its asset (``services.engines.h3.adapter.PI_H3_ASSETS``,
        resolved with ``ModelRegistry.asset_path``) and that file is installed
        (``h3_pih3_format.file_installed``: a file of at least
        ``PI_H3_MIN_BYTES``, so a partly downloaded one is False).

        Judged PER REQUEST (a few ``stat`` calls per choice), so a version installed or
        removed while the server runs shows on the next poll. Independent of
        the base model selected or loaded, and the mock backend judges the same
        way (its submission check reads the real files too). No model registry,
        no H3 descriptor, or an asset the descriptor does not declare is False;
        this never raises.

        NOT part of :meth:`acceleration_status_block`: that block holds the
        environment's capabilities only, and whether a weight file is present
        is not one (spec §6.5b; ``vae_mode`` is left out of it likewise). It is
        a display hint: the authority is still the submission check's 422 (the
        adapter's ``preflight_request``): ``MODEL_FILE_MISSING`` when the file
        is absent, and the header comparison's 422 ``MODEL_INCOMPATIBLE`` for a
        partial file or one that does not fit the transformer.
        """
        choices = h3_pih3_format.PI_H3_CHOICES
        registry = self.model_registry
        h3_id = None
        if registry is not None:
            h3_id = next(
                (base_id for base_id, d in registry.base_models.items() if d.engine_family == "h3"),
                None,
            )
        if h3_id is None:
            return {"available": {choice: False for choice in choices}}
        # Imported here, not at module top: the engine layer imports an adapter
        # only when its family is asked for (services/engines/__init__.py).
        from services.engines.h3.adapter import PI_H3_ASSETS

        available: dict[str, bool] = {}
        for choice in choices:
            key = PI_H3_ASSETS[choice]
            try:
                path = registry.asset_path(key, base_model=h3_id)
            except Exception:
                # KeyError (an undeclared asset) is the usual case; anything
                # else (Path.resolve's RuntimeError on a symlink loop, a
                # ValueError on an embedded NUL) must not turn /status into a
                # 500 either.
                logger.debug("pi-H3 の資産（assets.%s）のパスを解決できませんでした", key, exc_info=True)
                available[choice] = False
                continue
            available[choice] = h3_pih3_format.file_installed(path)
        return {"available": available}

    def _base_model_name(self) -> str:
        """Filename of the transformer weight that would actually load.

        A model-management swap records the selected transformer path in
        ``_active_selection_paths``; otherwise the BASE MODEL's own
        ``default_file`` applies. Only the basename is surfaced (no path
        leak) so the operator can tell from the console which base weight a
        job ran on. Falls back to the configured ``checkpoint_name`` when the
        base model declares no transformer default.
        """
        path = self._active_selection_paths.get("transformer") or self._default_file("transformer")
        if path:
            return Path(path).name
        return self.config.model.checkpoint_name or "unknown"

    def _default_file(self, category: str) -> str | None:
        """The active base model's ``default_file`` for ``category`` (or None).

        ``models_dir``-relative, and used only for its BASENAME here — the
        console line and metadata.json want the file's name, never its path.
        """
        spec = self.runner.descriptor.categories.get(category)
        return spec.default_file if spec else None

    def _models_metadata_block(self) -> dict:
        """The ``models`` block of metadata.json.

        ``base_model`` is the descriptor id of the base model that ran (read
        from the runner's descriptor). ``selection`` is per category: the NAME
        the user sees plus the FILE that name resolved to. A category on
        ``"default"`` records the base model's ``default_file`` basename,
        which is what makes an old output reproducible after the default
        changes.
        """
        return {
            "base_model": self.runner.descriptor.id,
            "selection": {
                cat: {
                    "name": name,
                    "file": (
                        Path(p).name
                        if (p := self._active_selection_paths.get(cat) or self._default_file(cat))
                        else None
                    ),
                }
                for cat, name in self.active_models.items()
            },
        }

    # ------------------------------------------------------------ lifecycle

    def load(
        self,
        selection: dict[str, str] | None = None,
        active_names: dict[str, str] | None = None,
        base_model: str | None = None,
    ) -> None:
        """Load the pipeline (model management: optionally with overrides).

        ``selection`` maps a category to a resolved ABSOLUTE weight path;
        ``active_names`` is the matching category->NAME map recorded (on
        success only) for GET /models. Both default to None: a plain ``load()``
        reuses the last successful selection (on boot, the one restored from
        the runtime state), so auto-load-on-generate honors a previous swap.

        ``base_model`` switches the BASE MODEL this pipeline serves. None
        keeps the current one.
        """
        with self._lock:
            self._reject_while_loading()
            if self.runner.loaded:
                self.state = self.STATE_READY
                return
            self.state = self.STATE_LOADING
        rollback = None
        loaded = False
        cleaned = False
        try:
            if selection is None:
                selection = dict(self._active_selection_paths)
                active_names = dict(self.active_models)
            rollback = self._apply_base_model(base_model)
            self.runner.load(selection=selection or None)
            loaded = True
        except Exception as exc:
            cleaned = True
            self._rollback_and_cleanup(rollback, reason="load failure")
            logger.exception("Pipeline load failed")
            raise pipeline_load_failed(detail=str(exc)) from exc
        finally:
            # Only a BaseException (e.g. KeyboardInterrupt or SystemExit) that
            # bypassed ``except Exception`` reaches here with both flags False.
            # Run the same rollback + cleanup so LOADING is never left stuck;
            # the terminal state UNLOADED is written LAST inside cleanup (§1-279).
            if not loaded and not cleaned:
                self._rollback_and_cleanup(rollback, reason="interrupted load")
        try:
            # Keep STATE_LOADING through post-load publication and weight
            # identification; write the terminal state LAST under ``_lock``
            # (§1-279 / §3-280 (p)).
            if active_names:
                self.active_models = dict(active_names)
            self._active_selection_paths = dict(selection)
            self._remember()
            self._identify_transformer()
            self.identify_quant_class()
        finally:
            with self._lock:
                self.state = self.STATE_READY if self.runner.loaded else self.STATE_UNLOADED

    def reload(
        self,
        selection: dict[str, str],
        active_names: dict[str, str],
        base_model: str | None = None,
    ) -> None:
        """Swap-load (model management): force a worker rebuild with a new
        model selection.

        The worker builds its pipeline exactly once (engine/worker.py,
        engine25/worker.py) and ``load()`` early-returns while loaded, so a
        swap is unload (kill the subprocess) + load — never an in-place re-load
        op. On failure there is NO automatic fallback (design ruling §9-1): the
        pipeline stays unloaded, ``active_models`` keeps the previous
        successful selection, and the error tells the user how to recover.

        ``base_model``: see :meth:`load`. A base-model change is always a
        rebuild, so it necessarily comes through here or through a ``load`` of
        an unloaded pipeline.
        """
        with self._lock:
            self._reject_while_loading()
            self.state = self.STATE_LOADING
        rollback = None
        loaded = False
        cleaned = False
        try:
            self.runner.unload()
            rollback = self._apply_base_model(base_model)
            self.runner.load(selection=selection or None)
            loaded = True
        except Exception as exc:
            cleaned = True
            self._rollback_and_cleanup(rollback, reason="swap-load failure")
            logger.exception("Pipeline swap-load failed")
            raise pipeline_load_failed(
                detail=(
                    f"{exc} — the previous pipeline was unloaded and no fallback "
                    "was attempted; select the 'default' models and Load again "
                    "to recover."
                )
            ) from exc
        finally:
            # Same exit rule as :meth:`load`: clean up BaseException exits and
            # write the terminal state LAST inside cleanup (§1-279).
            if not loaded and not cleaned:
                self._rollback_and_cleanup(rollback, reason="interrupted swap-load")
        try:
            # Keep STATE_LOADING through post-load publication and weight
            # identification; write the terminal state LAST under ``_lock``
            # (§1-279 / §3-280 (p)).
            self.active_models = dict(active_names)
            self._active_selection_paths = dict(selection)
            self._remember()
            self._identify_transformer()
            self.identify_quant_class()
        finally:
            with self._lock:
                self.state = self.STATE_READY if self.runner.loaded else self.STATE_UNLOADED

    def unload(self) -> None:
        # One rule for the whole lifecycle: while a load is in flight, every
        # load/reload/unload is a 409 PIPELINE_LOADING. ``load``/``reload``
        # build the worker OUTSIDE the lock, so without this guard an unload
        # could land mid-load, flip the state to "unloaded" and let a second
        # load slip past the 409 into a second, overlapping worker build. No
        # escape hatch is needed: ``load``/``reload`` always leave LOADING in
        # their ``finally`` (with the same cleanup as a failed load), so the
        # state cannot get stuck there.
        with self._lock:
            self._reject_while_loading()
            self.runner.unload()
            self.state = self.STATE_UNLOADED

    def reject_if_loading(self) -> None:
        """409 if a load is already in flight (API-layer entry point).

        The judgment and the message stay owned by ``_reject_while_loading``;
        this method only does the locking. The load itself runs OUTSIDE the
        lock (see ``_reject_while_loading``), so this wait is trivial.
        """
        with self._lock:
            self._reject_while_loading()

    def _reject_while_loading(self) -> None:
        """409 if a load is already in flight. CALLED ONLY UNDER ``_lock``.

        The one guard every lifecycle call goes through — ``load``,
        ``reload`` and ``unload`` here, and the ``reject_if_loading`` check
        in front of generation. A model load takes minutes and runs OUTSIDE
        the lock (holding it for the whole load would make every one of those
        callers block for minutes instead of answering), so the in-flight
        window is wide and a second call arriving inside it is ordinary — a
        double-click on the frontend's Load button, or Unload pressed while
        loading. Letting a load through would start a second worker build on
        top of the first; letting an unload through would reopen this guard
        for exactly that second load.
        """
        if self.state == self.STATE_LOADING:
            raise pipeline_loading(
                detail="現在モデルを読み込んでいます。完了までお待ちください。"
            )

    def _apply_base_model(self, base_model: str | None):
        """Point the runner at ``base_model``; return the descriptor to roll
        back to, or None when nothing changed.

        Done BEFORE the load (the runner builds its payload from the
        descriptor) but rolled back if the load fails, so a failed switch does
        not leave the manager claiming a base model it never managed to load —
        the same discipline ``active_models`` follows (design ruling §9-1).
        """
        if base_model is None or base_model == self.active_base_model:
            return None
        if self.model_registry is None:
            raise RuntimeError(
                "a base-model switch needs the model registry; this "
                "PipelineManager was built without one"
            )
        previous = self.runner.descriptor
        self._point_runner_at(self.model_registry.descriptor(base_model))
        self._active_base_model = base_model
        logger.info("Base model switched to '%s'", base_model)
        return previous

    def _restore_base_model(self, rollback) -> None:
        if rollback is None:
            return
        self._point_runner_at(rollback)
        self._active_base_model = rollback.id

    def _point_runner_at(self, descriptor: BaseModelDescriptor) -> None:
        """Aim ``self.runner`` at ``descriptor`` — replacing the runner OBJECT
        when the engine family changes.

        WITHIN one family, ``set_descriptor`` is the whole story: it discards
        the backend (so the next load builds its payload from the new base
        model's paths) and unloads any live worker.

        ACROSS families it cannot be, because the runner class itself is the
        thing that differs — a different worker module, a different venv, a
        different load payload. Re-pointing an ``LTXRunner`` at an LTX 2.5
        descriptor would spawn the 2.3 worker on 2.5 weights.

        THE OLD WORKER IS SHUT DOWN FIRST, and this is the ONE place that can
        do it: the moment the old runner object is dropped, nothing holds a
        handle on its subprocess any more, and a stranded engine process keeps
        its VRAM. ``unload`` sends ``shutdown``, waits, then terminates and
        kills — so by the time it returns the process is gone whether or not it
        cooperated. Both the apply and the rollback path come through here, so
        a failed switch cannot leave two workers behind either.
        """
        target_cls = runner_class_for(descriptor.engine_family)
        # Exact type, not isinstance: LTX25Runner SUBCLASSES LTXRunner, so an
        # isinstance test would silently keep the 2.3 runner for a 2.5 switch.
        if type(self.runner) is target_cls:
            self.runner.set_descriptor(descriptor)
            return
        logger.info(
            "Engine family change: %s -> %s (unloading the previous worker first)",
            type(self.runner).__name__,
            target_cls.__name__,
        )
        self.runner.unload()
        if self.runner.loaded:  # pragma: no cover - unload's finally always clears it
            logger.error(
                "previous %s still reports loaded after unload; the old worker "
                "process may have survived the switch",
                type(self.runner).__name__,
            )
        self.runner = target_cls(self.config, self.low_vram, descriptor)

    def _remember(self) -> None:
        """Publish the combination that just loaded.

        Two destinations: the model REGISTRY (so ``GET /models`` and every
        base-less resolve follow the active base model from the next request
        on) and the STATE FILE (so the next start does).

        Called from the SUCCESS path of ``load``/``reload`` and nowhere else:

        * a FAILED load must not overwrite the last combination that worked —
          the whole point of the file is to come back to something loadable;
        * an UNLOAD must not either. Unloading is "free the VRAM", not "forget
          my choice" (``active_models`` survives it for the same reason), so a
          restart after an unload still resumes the last selection.

        :meth:`RuntimeState.save` never raises — a state file that cannot be
        written is a WARNING, not a failed load.
        """
        if self.model_registry is not None:
            self.model_registry.set_active_base_model(self.active_base_model)
        self.runtime_state.save(self.active_base_model, self.active_models)

    def _identify_transformer(self) -> None:
        """Hash the loaded transformer against the descriptor's
        ``known_weights`` (§1-107), so GET /models can report its role.

        SUCCESS PATH of ``load``/``reload`` only, synchronously: the first
        load of a file costs one full read (tens of seconds; minutes on an
        HDD), every later one is a cache hit. Base models without
        ``known_weights`` (LTX) skip it entirely. The path comes from
        :func:`transformer_path` — NOT from ``_active_selection_paths``, which
        does not carry a ``"default"`` selection. Any failure here is a
        WARNING: identification is a courtesy and never fails a load.
        """
        known = self.runner.descriptor.known_weights
        if not known or self.model_registry is None:
            return
        path = transformer_path(self.model_registry, self.active_base_model, self.active_models)
        if path is None:
            return
        try:
            role = self.weight_identity.identify(path, known)
        except Exception:
            logger.warning("重みの種別を判定できませんでした: %s", path, exc_info=True)
            return
        logger.info("Transformer weight role: %s (%s)", role, Path(path).name)

    def identify_quant_class(self) -> None:
        """Read the selected H3 transformer's header and record its weight
        kind (``h3_format.quant_class``), so GET /models can report
        ``transformer_quant_class`` (台帳 §1-286; the comfort marker picks
        its line by it).

        Called on the SUCCESS PATH of ``load``/``reload`` and once at startup
        for the restored selection (``AppContext``) — the only times the
        selection changes — so GET /models just reads the attribute. Header
        only (tens to hundreds of KB). Non-H3 base models, a manager without
        a model registry and an unresolvable file all record None. The path
        comes from :func:`transformer_path`, like
        :meth:`_identify_transformer`. Any failure here is a WARNING with
        None recorded: the kind is a courtesy and never fails a load.
        """
        self.transformer_quant_class = None
        if self.model_registry is None or self.active_engine_family != "h3":
            return
        path = transformer_path(self.model_registry, self.active_base_model, self.active_models)
        if path is None:
            return
        try:
            _, cfg = h3_format.inspect_h3_dit(str(path))
            self.transformer_quant_class = h3_format.quant_class(cfg)
        except Exception:
            logger.warning("重みの形式の種類を判定できませんでした: %s", path, exc_info=True)

    def _cleanup_after_error(self) -> None:
        try:
            try:
                self.runner.unload()
            except Exception:
                pass
            safe_memory_cleanup()
        finally:
            with self._lock:
                self.state = self.STATE_UNLOADED

    def _rollback_and_cleanup(self, rollback, *, reason: str) -> None:
        try:
            self._restore_base_model(rollback)
        except Exception:
            logger.exception("Failed to restore base model after %s", reason)
        finally:
            self._cleanup_after_error()

    # ------------------------------------------------------------- run job

    def run_job(self, job: JobRecord) -> None:
        """Run one generation job to terminal state. Intended for a worker thread."""
        # Race guard: promote queued -> running as a compare-and-set under the
        # store lock, mutually exclusive with DELETE's queued -> cancelled
        # transition (JobStore.cancel_if_queued). Exactly one side wins — a job
        # DELETE cancelled while queued can never be resurrected here, and once
        # this promotion lands DELETE falls back to best-effort cancel_requested.
        if not self.job_store.start_job(job):
            # Lost to a concurrent cancel (or a cancel_requested flag set while
            # still queued): finalize as cancelled if DELETE hasn't already.
            self.job_store.cancel_if_queued(job)
            logger.info("Job %s cancelled before dispatch", job.job_id)
            return

        job.progress = 0.05
        started = time.time()
        output_dir = self.config.output_dir / job.job_id
        output_dir.mkdir(parents=True, exist_ok=True)

        # Resolve the seed HERE (single source of truth) so the console shows the
        # value actually used even for a -1 (random) request; the same value is
        # handed to the runner below so the log and the render never disagree.
        # When Dynamic Prompts pre-resolved the seed at the endpoint, reuse it
        # without mutating request.seed (keeps request.seed == -1 in metadata).
        seed = (
            job.resolved_seed
            if job.resolved_seed is not None
            else resolve_seed(job.request.seed)
        )

        logger.info(
            "Job %s start mode=%s %dx%d frames=%d steps=%d fps=%g seed=%d",
            job.job_id,
            job.request.generation_mode,
            job.request.width,
            job.request.height,
            job.request.num_frames,
            job.request.num_inference_steps,
            job.request.frame_rate,
            seed,
        )

        try:
            if not self.runner.loaded:
                if not self.config.model.auto_load_on_generate:
                    raise pipeline_load_failed(detail="auto_load_on_generate is disabled")
                self.load()

            self.state = self.STATE_RUNNING

            cond_paths = [
                self.upload_store.path_for(ci.image_id)
                for ci in job.request.conditioning_images
            ]

            # IC-LoRA: resolve adapter names -> ``ResolvedLora`` (path, strength,
            # preprocess, audio_strength) via the registry and reference_video_id
            # -> path via the video store. The API layer already validated
            # existence + preprocess-kind conflicts (mirroring conditioning
            # images), so these re-resolve the same objects for the runner hop.
            lora_paths = [
                self.lora_registry.resolve(
                    spec.name, spec.strength, getattr(spec, "audio_strength", None)
                )
                for spec in job.request.loras
            ]
            reference_video_path = (
                self.video_upload_store.path_for(job.request.reference_video_id)
                if job.request.reference_video_id
                else None
            )

            # Single-generate A2V (MiniMax H3 only; an LTX family's REJECT_TABLE
            # refused ``source_audio`` before the job was created). The API
            # layer already checked the upload exists and is long enough; this
            # re-resolves it for the runner hop and records the app's side of
            # metadata["a2v"] (which upload, what strength, what ffprobe saw).
            runner_extra: dict = {}
            a2v_provenance = None
            if job.request.source_audio is not None:
                sa = job.request.source_audio
                source_audio_path = self.audio_upload_store.path_for(sa.audio_id)
                runner_extra["source_audio_path"] = source_audio_path
                a2v_provenance = {
                    "source_audio_id": sa.audio_id,
                    "strength": sa.strength,
                    "source": _probe_source_audio(source_audio_path),
                }

            # Reference (Ref2VA, MiniMax H3 only; an LTX family's REJECT_TABLE
            # refused ``references`` before the job was created). The API layer
            # already checked every upload exists; this re-resolves each one in
            # its kind's store for the runner hop (one path per entry, same
            # order) and records the app's side of metadata["references"].
            references_provenance = None
            if job.request.references:
                reference_stores = {
                    "picture": self.upload_store,
                    "video": self.video_upload_store,
                    "audio": self.audio_upload_store,
                }
                runner_extra["reference_paths"] = [
                    reference_stores[ref.kind].path_for(ref.id)
                    for ref in job.request.references
                ]
                references_provenance = [
                    {"kind": ref.kind, "slot": ref.slot, "id": ref.id, "max_sec": ref.max_sec}
                    for ref in job.request.references
                ]

            # Outpainting: build the green-padded canvas and hand THAT to
            # the runner as the reference video. Substituting the path here is
            # what keeps the whole IC-LoRA chain below untouched — the engine's
            # ``_resolve_ic_reference`` and ``_reference_conditioning_for_stage``
            # never learn that outpainting exists, they just encode whatever
            # reference they were given. The canvas lands next to the output (the
            # same place ``control_<preprocess>.mp4`` goes) rather than in
            # uploads/, which STORAGE_POLICY.md reserves for material the user
            # may delete at any time.
            #
            # MiniMax H3's shape (``outpaint.source_video_id``, 台帳 §1-125)
            # takes the first branch instead: no green canvas and no reference
            # video, the source is cut to the request's fps and exactly
            # ``num_frames`` frames (Retake's cutter, frame-exact or it fails)
            # and handed over as ``outpaint_source_path``. The branch is on the
            # request's shape, not the family: H3's rules require the field and
            # LTX's refuse it. The cut lands next to the output with the same
            # leading "_" as ``_retake_window.mp4``.
            outpaint_source_path = None
            if job.request.outpaint is not None and job.request.outpaint.source_video_id is not None:
                op = job.request.outpaint
                outpaint_source_path = output_dir / "_outpaint_source.mp4"
                video_io.cut_window_mp4(
                    self.video_upload_store.path_for(op.source_video_id),
                    outpaint_source_path,
                    0.0,
                    int(job.request.num_frames),
                    job.request.frame_rate,
                )
                logger.info(
                    "Job %s outpaint source cut %d frames @ %g fps, canvas %dx%d "
                    "pads l/r/t/b=%d/%d/%d/%d -> %s",
                    job.job_id, job.request.num_frames, job.request.frame_rate,
                    job.request.width, job.request.height,
                    op.pad_left, op.pad_right, op.pad_top, op.pad_bottom,
                    outpaint_source_path.name,
                )
            elif job.request.outpaint is not None:
                op = job.request.outpaint
                outpaint_source_path = reference_video_path
                canvas_path = output_dir / "outpaint_canvas.mp4"
                video_io.pad_green_mp4(
                    reference_video_path,
                    canvas_path,
                    canvas_width=job.request.width,
                    canvas_height=job.request.height,
                    pad_left=op.pad_left,
                    pad_top=op.pad_top,
                    frame_rate=job.request.frame_rate,
                    num_frames=job.request.num_frames,
                )
                reference_video_path = canvas_path
                logger.info(
                    "Job %s outpaint canvas %dx%d pads l/r/t/b=%d/%d/%d/%d -> %s",
                    job.job_id, job.request.width, job.request.height,
                    op.pad_left, op.pad_right, op.pad_top, op.pad_bottom,
                    canvas_path.name,
                )

            # Inpainting: cut the window out of the source, paint
            # the mask's white region green, pad to the canvas, and hand THAT to
            # the runner as the reference video. Substituting the path here is
            # what keeps the whole IC-LoRA chain below untouched, exactly as the
            # outpaint block above does — and for the same reason both
            # intermediates land next to the output rather than in uploads/,
            # which STORAGE_POLICY.md reserves for material the user may delete
            # at any time. The window and the canvas are kept deliberately: they
            # are the record of what went in to produce what came out.
            #
            # MiniMax H3's shape (``inpaint.source_video_id``, 台帳 §1-124)
            # takes the first branch instead, by the Outpainting rule above (on
            # the request's shape, not the family): no green canvas and no
            # reference video. The source is cut from ``window_start_sec`` and
            # the mask from 0 (it is drawn for the window), both through the
            # same fps filter to 24 fps and exactly ``num_frames`` frames
            # (frame-exact or it fails), and handed over as
            # ``inpaint_source_path`` / ``inpaint_mask_path``. The delivered
            # size is the source's own (the engine cuts the 32-grid pad off).
            inpaint_source_path = None
            inpaint_mask_path = None
            inpaint_source_size = None
            inpaint_provenance = None
            if job.request.inpaint is not None and job.request.inpaint.source_video_id is not None:
                ipx = job.request.inpaint
                upload_path = self.video_upload_store.path_for(ipx.source_video_id)
                mask_upload = self.video_upload_store.path_for(ipx.mask_video_id)
                source_size = video_io.probe_resolution(upload_path)
                if source_size is None:
                    raise generation_failed(
                        job_id=job.job_id,
                        detail=f"could not probe the resolution of {upload_path}",
                    )
                inpaint_source_size = source_size
                window_path = output_dir / "_inpaint_window.mp4"
                cut = video_io.cut_window_mp4(
                    upload_path,
                    window_path,
                    float(ipx.window_start_sec),
                    int(job.request.num_frames),
                    24.0,
                )
                mask_path = output_dir / "_inpaint_mask.mp4"
                mask_cut = video_io.cut_window_mp4(
                    mask_upload,
                    mask_path,
                    0.0,
                    int(job.request.num_frames),
                    24.0,
                )
                inpaint_source_path = window_path
                inpaint_mask_path = mask_path
                # The LTX branch's provenance below, with the mask's own cut
                # added (``mask_resampled`` / ``mask_written_frames``) and no
                # canvas (there is none). The source's width and height stay
                # out for the same reason: the engine's record carries them.
                inpaint_provenance = {
                    "source_video_id": ipx.source_video_id,
                    "mask_video_id": ipx.mask_video_id,
                    "source_fps": cut["source_fps"],
                    "mask_fps": mask_cut["source_fps"],
                    "resampled": cut["resampled"],
                    "mask_resampled": mask_cut["resampled"],
                    "window_start_sec": float(ipx.window_start_sec),
                    "window_start_frame": cut["start_frame"],
                    "window_written_frames": cut["written_frames"],
                    "mask_written_frames": mask_cut["written_frames"],
                    "window_has_audio": cut["has_audio"],
                }
                logger.info(
                    "Job %s inpaint (H3) window %.3fs +%df (start_frame=%d, resampled=%s, "
                    "mask resampled=%s) source %dx%d -> canvas %dx%d",
                    job.job_id, float(ipx.window_start_sec), job.request.num_frames,
                    cut["start_frame"], cut["resampled"], mask_cut["resampled"],
                    source_size[0], source_size[1],
                    job.request.width, job.request.height,
                )
            elif job.request.inpaint is not None:
                ipx = job.request.inpaint
                upload_path = reference_video_path
                mask_upload = self.video_upload_store.path_for(ipx.mask_video_id)
                source_size = video_io.probe_resolution(upload_path)
                if source_size is None:
                    raise generation_failed(
                        job_id=job.job_id,
                        detail=f"could not probe the resolution of {upload_path}",
                    )
                inpaint_source_size = source_size

                window_path = output_dir / "_inpaint_window.mp4"
                cut = video_io.cut_window_mp4(
                    upload_path,
                    window_path,
                    float(ipx.window_start_sec),
                    job.request.num_frames,
                    job.request.frame_rate,
                )
                canvas_path = output_dir / "inpaint_canvas.mp4"
                fill = video_io.fill_mask_green_mp4(
                    window_path,
                    mask_upload,
                    canvas_path,
                    canvas_width=job.request.width,
                    canvas_height=job.request.height,
                    frame_rate=job.request.frame_rate,
                    num_frames=job.request.num_frames,
                )
                # The ENGINE reads audio from the cut window, not from the whole
                # upload: the window is what the delivered clip covers, and the
                # canvas is written video-only on purpose.
                inpaint_source_path = window_path
                inpaint_mask_path = mask_upload
                reference_video_path = canvas_path
                # WHAT THE APP KNOWS AND THE ENGINE DOES NOT: which uploads this
                # job came from, what the material's own cadence was, where the
                # window was cut and how many frames each step actually wrote.
                #
                # DELIBERATELY NOT HERE: the source's width and height. They are
                # in the engine's ``geometry.as_dict()``, and ``_write_metadata``
                # merges the two dicts with the provenance LAST — so repeating
                # them here would let the app's copy silently overwrite the
                # engine's on every real job, and a disagreement between the two
                # (the one thing worth knowing) would become invisible. One fact,
                # one writer.
                inpaint_provenance = {
                    "source_video_id": job.request.reference_video_id,
                    "mask_video_id": ipx.mask_video_id,
                    "source_fps": cut["source_fps"],
                    "mask_fps": video_io.probe_fps(mask_upload),
                    "resampled": cut["resampled"],
                    "window_start_sec": float(ipx.window_start_sec),
                    "window_start_frame": cut["start_frame"],
                    "window_written_frames": cut["written_frames"],
                    "window_has_audio": cut["has_audio"],
                    "canvas_frames": fill["written_frames"],
                    "canvas_codec": fill["codec"],
                }
                logger.info(
                    "Job %s inpaint window %.3fs +%df (start_frame=%d, resampled=%s) "
                    "source %dx%d -> canvas %dx%d (%s, %d frames)",
                    job.job_id, float(ipx.window_start_sec), job.request.num_frames,
                    cut["start_frame"], cut["resampled"],
                    source_size[0], source_size[1],
                    job.request.width, job.request.height,
                    fill["codec"], fill["written_frames"],
                )

            # Alpha Gen (POST /generate/alpha builds this request; LTX 2.5
            # only). Cut the window, scale it to the working size the endpoint
            # chose (the source size, or in light mode the size fitted under
            # the single comfort budget), pad it black to the canvas on the
            # right/bottom, and hand THAT to the runner as the reference video --
            # the same path substitution the outpaint/inpaint blocks above use,
            # and for the same reason both intermediates land next to the output
            # (STORAGE_POLICY.md reserves uploads/ for material the user may
            # delete). Both are kept there. The window is also the material of
            # the Alpha Gen exit (services/alpha_output_manager.py composites it
            # with matte.mkv; without it POST /jobs/{id}/alpha/* answers 404 as
            # JOB_NOT_FOUND), so it must not be cleaned up.
            alpha_provenance = None
            alpha_source_size = None
            if job.request.alpha_gen is not None:
                ag = job.request.alpha_gen
                # The source's own fps, measured by the endpoint. The window is
                # cut and padded at it (no conversion) and the deliverables are
                # written at it; job.request.frame_rate is only the integer the
                # engine runs with (Docs/ALPHAGEN_DESIGN.md §23).
                if ag.source_fps is None or ag.output_fps is None:
                    raise generation_failed(
                        job_id=job.job_id,
                        detail="alpha_gen is missing the source fps (source_fps / output_fps)",
                    )
                window_path = output_dir / "_alpha_window.mp4"
                cut = video_io.cut_window_mp4(
                    reference_video_path,
                    window_path,
                    float(ag.window_start_sec),
                    job.request.num_frames,
                    ag.source_fps,
                )
                # The SOURCE size is measured on the cut window, not on the
                # upload: the window is what the matte is delivered against, so
                # its actual orientation is the one that has to match.
                source_size = video_io.probe_resolution(window_path)
                if source_size is None:
                    raise generation_failed(
                        job_id=job.job_id,
                        detail=f"could not probe the resolution of {window_path}",
                    )
                # Rotation metadata is not supported. ffmpeg applies a
                # display rotation when it cuts the window, while the endpoint
                # measured the upload's stored width/height; a rotated upload
                # therefore comes out with its sides swapped, and scaling it to
                # the working size would squash it. The endpoint's orientation
                # is the working size's (the aspect is kept); only a square
                # working size leaves it open, and then the upload is measured
                # again.
                if ag.working_width != ag.working_height:
                    measured = (ag.working_width, ag.working_height)
                else:
                    measured = video_io.probe_resolution(reference_video_path)
                if measured is not None and (
                    (measured[0] - measured[1]) * (source_size[0] - source_size[1]) < 0
                ):
                    raise generation_failed(
                        job_id=job.job_id,
                        detail=(
                            "回転情報つきの素材は未対応です。"
                            "縦横が入れ替わった動画を書き出してから入力してください。"
                        ),
                    )
                alpha_source_size = source_size
                work_w, work_h = ag.working_width, ag.working_height
                alpha_reference = output_dir / "alpha_reference.mp4"
                video_io.pad_green_mp4(
                    window_path,
                    alpha_reference,
                    canvas_width=job.request.width,
                    canvas_height=job.request.height,
                    pad_left=0,
                    pad_top=0,
                    frame_rate=cut["source_fps"],
                    num_frames=job.request.num_frames,
                    scale=(work_w, work_h),
                    color="black",
                )
                reference_video_path = alpha_reference
                canvas_tokens = (
                    (job.request.width // 32)
                    * (job.request.height // 32)
                    * chain_math.v_latent_frames(job.request.num_frames)
                )
                alpha_provenance = {
                    "mode": "one_stage" if ag.one_stage else "light",
                    "source_video_id": job.request.reference_video_id,
                    "source_width": source_size[0],
                    "source_height": source_size[1],
                    "source_fps": cut["source_fps"],
                    "output_fps": ag.output_fps,
                    "resampled": cut["resampled"],
                    "window_start_sec": float(ag.window_start_sec),
                    "window_start_frame": cut["start_frame"],
                    "window_written_frames": cut["written_frames"],
                    "working_width": work_w,
                    "working_height": work_h,
                    "canvas_width": job.request.width,
                    "canvas_height": job.request.height,
                    "pad_right": job.request.width - work_w,
                    "pad_bottom": job.request.height - work_h,
                    "scale": round(work_w / source_size[0], 6),
                    "budget_tokens": ag.budget_tokens,
                    "canvas_tokens": canvas_tokens,
                }
                logger.info(
                    "Job %s alpha_gen mode=%s window %.3fs +%df (start_frame=%d, "
                    "resampled=%s) source %dx%d -> working %dx%d -> canvas %dx%d "
                    "(tokens=%d, budget=%s)",
                    job.job_id, alpha_provenance["mode"], float(ag.window_start_sec),
                    job.request.num_frames, cut["start_frame"], cut["resampled"],
                    source_size[0], source_size[1], work_w, work_h,
                    job.request.width, job.request.height,
                    canvas_tokens, ag.budget_tokens,
                )

            # Console job-info line (owner requirement): base weight file + LoRAs
            # (name + strength, and the audio strength when one is set) + prompt,
            # so LoRA application is visible from the uvicorn console (the
            # worker's per-adapter attach line goes to the worker's own log file,
            # the adapter's ``_LOG_NAME``). A separate line: the start line above
            # keeps its own format (tests/test_logging.py reads its fields).
            logger.info(
                'Job %s base=%s loras=%s prompt="%s"',
                job.job_id,
                self._base_model_name(),
                _loras_for_log(job.request.loras, lora_paths),
                _prompt_for_log(job.request.prompt),
            )

            def on_progress(step, total, progress, stage=None, clip=None, clip_count=None):
                # clip/clip_count are part of the ProgressCallback contract but
                # only chain stage-1 events ever pass them — a single generate
                # has no clips, so they are accepted and ignored here.
                job.current_step = step
                job.total_steps = total
                job.stage = stage
                job.progress = progress

            outcome = self.runner.generate(
                job.request,
                output_dir=output_dir,
                progress_callback=on_progress,
                conditioning_image_paths=cond_paths,
                lora_paths=lora_paths,
                reference_video_path=reference_video_path,
                seed=seed,
                outpaint_source_path=outpaint_source_path,
                inpaint_source_path=inpaint_source_path,
                inpaint_mask_path=inpaint_mask_path,
                # Only when set: the LTX runners' generate has no such keyword.
                **runner_extra,
            )

            # Alpha Gen post-process: the engine wrote the padded CANVAS. Crop
            # the pad off, stretch back to the source size, and write the two
            # deliverables (output.mp4 preview + matte.mkv) in one ffmpeg run.
            # The engine's canvas file is deleted (in the one-stage mode it is
            # crf 0 and large; light mode's is the plain path's ordinary
            # encode); the window (the exit's compositing material) and the
            # reference stay.
            if alpha_provenance is not None:
                engine_mp4 = output_dir / "_alpha_engine.mp4"
                outcome.output_path.replace(engine_mp4)
                try:
                    finalized = video_io.finalize_alpha_matte(
                        engine_mp4,
                        crop=(alpha_provenance["working_width"], alpha_provenance["working_height"]),
                        target=alpha_source_size,
                        preview_mp4=output_dir / "output.mp4",
                        matte_mkv=output_dir / "matte.mkv",
                        output_fps=alpha_provenance["output_fps"],
                    )
                except Exception:
                    # No half-written deliverables and no engine canvas (large
                    # crf 0 in the one-stage mode) left behind on a failed
                    # post-process.
                    for leftover in ("matte.mkv", "output.mp4", "_alpha_engine.mp4"):
                        (output_dir / leftover).unlink(missing_ok=True)
                    raise
                engine_mp4.unlink(missing_ok=True)
                alpha_provenance["matte"] = "matte.mkv"
                alpha_provenance["matte_codec"] = finalized["matte_codec"]

            elapsed = time.time() - started
            result = self._finalize(
                job,
                outcome,
                output_dir,
                elapsed,
                delivered_size=inpaint_source_size or alpha_source_size,
                inpaint_provenance=inpaint_provenance,
                alpha_provenance=alpha_provenance,
                a2v_provenance=a2v_provenance,
                references_provenance=references_provenance,
            )

            if job.cancel_requested:
                job.status = JobStatus.cancelled
            else:
                job.status = JobStatus.completed
                job.result = result
            job.progress = 1.0
            job.completed_at = now_iso()
            self.state = self.STATE_READY
            logger.info(
                "Job %s done in %.1fs%s -> %s",
                job.job_id, elapsed, _peak_vram_suffix(outcome.peak_vram_mb), job.status.value,
            )

        except Exception as exc:
            # The terminal status is written LAST, after the clean-up (台帳 1-279):
            # status doubles as the admission guard (create_if_idle / has_active) and DELETE's test.
            oom = _is_oom(exc)
            if oom:
                err = gpu_oom(job_id=job.job_id, detail=str(exc))
                logger.error("Job %s OOM: %s", job.job_id, exc)
            else:
                err = generation_failed(job_id=job.job_id, detail=_failure_reason(exc))
                logger.exception("Job %s failed", job.job_id)
            try:
                if oom:
                    self._cleanup_after_error()
                else:
                    self.state = self.STATE_READY if self.runner.loaded else self.STATE_UNLOADED
            finally:
                job.error = f"{err.code}: {err.message} ({err.detail})" if err.detail else f"{err.code}: {err.message}"
                job.completed_at = now_iso()
                job.status = JobStatus.failed
        finally:
            safe_memory_cleanup()

    # --------------------------------------------------- V2V source preflight

    def preflight_source_video(
        self, source_video: SourceVideoSpec, request_frame_rate: float
    ) -> None:
        """Validate an uploaded V2V continuation source BEFORE a job is created.

        ffprobes the stored source for fps + frame count and rejects (422
        SOURCE_VIDEO_TOO_SHORT) when it cannot supply the requested
        ``context_frames`` tail after resampling to ``request_frame_rate``. The
        video_id is assumed already resolved (the endpoint 404s first). Geometry
        bounds are enforced before this runs: the ``v2v_context_frames_max`` cap
        by the schema, and the family's own rules by
        ``services.engines.validate_chain_for_family`` (on LTX: 8n+1, the
        ``v2v_context_frames_min`` floor, context < clip-0).
        """
        src_path = self.video_upload_store.path_for(source_video.video_id)
        n_src = video_io.frame_count(src_path)
        src_fps = video_io.probe_fps(src_path)
        # Frame count after resampling to the request fps. Exact for the no-resample
        # case; a duration-based estimate for the resample case (cut_tail_mp4 is the
        # frame-exact backstop, which raises if the resampled source is still short).
        if src_fps and abs(src_fps - float(request_frame_rate)) > 1e-3:
            effective = int(round(n_src * float(request_frame_rate) / src_fps))
        else:
            effective = n_src
        if effective < source_video.context_frames:
            raise source_video_too_short(
                detail=(
                    f"source has {n_src} frames @ {src_fps} fps "
                    f"(~{effective} @ {request_frame_rate} fps) < "
                    f"context_frames={source_video.context_frames}"
                )
            )

    # ----------------------------------------------------- end source preflight

    def preflight_end_source(
        self, end_source: EndSourceSpec, request_frame_rate: float
    ) -> None:
        """Validate an uploaded end source BEFORE a job is created.

        The mirror of :meth:`preflight_source_video`, with one difference that is
        the whole point of the feature's +1 primer: the material must supply
        ``context_frames + 1`` frames, not ``context_frames``. The causal video
        VAE spends the FIRST frame on its lone keyframe latent, which is not part
        of the frozen tail band, so a file exactly ``context_frames`` long would
        cut one frame short of a full band (422 END_SOURCE_TOO_SHORT).

        An IMAGE end source returns immediately: a still is looped to whatever
        length the band asks for, so there is nothing about its length to reject.
        The endpoint only calls this for a video anyway; the guard is here so the
        method is safe to call with either kind. The id is assumed already
        resolved (the endpoint 404s first), and the band's geometry (multiple of
        8, within the schema's ``end_context_frames_min``/``_max`` range,
        overlap >= 2 except in the ``reverse``/``bridge`` modes) is enforced by
        the schema and ``chain_math.compute_chain_layout``.

        THE ASYMMETRY WITH THE APP IS DELIBERATE. This check resamples with
        ``round`` and asks for ``context_frames + 1``; the app derives the band
        length from the server-measured frame count with a ``floor`` and one
        frame of slack, i.e. it is strictly MORE conservative. So on an
        app-driven request this never fires — it exists for the frame-exact case
        and for callers that pick ``context_frames`` themselves (the Gradio UI,
        scripts, a stale client). Do NOT "fix" the two into agreement: matching
        the app's rounding here would only move the boundary, and matching this
        one there would let the app propose bands the material cannot fill.
        """
        if end_source.video_id is None:
            return
        src_path = self.video_upload_store.path_for(end_source.video_id)
        n_src = video_io.frame_count(src_path)
        src_fps = video_io.probe_fps(src_path)
        # Frame count after resampling to the request fps — same estimate
        # preflight_source_video uses; video_io.cut_window_mp4's MEASURED count is
        # the frame-exact backstop.
        if src_fps and abs(src_fps - float(request_frame_rate)) > 1e-3:
            effective = int(round(n_src * float(request_frame_rate) / src_fps))
        else:
            effective = n_src
        required = int(end_source.context_frames) + 1
        if effective < required:
            raise end_source_too_short(
                detail=(
                    f"end source has {n_src} frames @ {src_fps} fps "
                    f"(~{effective} @ {request_frame_rate} fps) < "
                    f"context_frames={end_source.context_frames} + 1 primer frame "
                    f"= {required}"
                )
            )

    # ------------------------------------------------- retake window preflight

    def preflight_retake_window(
        self, retake: RetakeSpec, window_frames: int, request_frame_rate: float
    ) -> None:
        """Validate an uploaded retake source BEFORE a job is created.

        Two checks, both about the MATERIAL rather than the geometry (the window
        length, its grid and the glue bands were already settled by the
        family's chain validation):

        1. the window ``[window_start_sec, +window_frames)`` must fit inside the
           upload once resampled to ``request_frame_rate`` — same effective-frame
           estimate :meth:`preflight_source_video` uses, with
           ``video_io.cut_window_mp4``'s measured frame count as the frame-exact
           backstop;
        2. ``regenerate_audio=False`` (LTX) or ``audio_strength`` > 0 (MiniMax
           H3) asks for the window's own audio, which a silent upload cannot
           supply.

        The video_id is assumed already resolved (the endpoint 404s first).
        """
        src_path = self.video_upload_store.path_for(retake.video_id)
        n_src = video_io.frame_count(src_path)
        src_fps = video_io.probe_fps(src_path)
        if src_fps and abs(src_fps - float(request_frame_rate)) > 1e-3:
            effective = int(round(n_src * float(request_frame_rate) / src_fps))
        else:
            effective = n_src
        start_frame = round(float(retake.window_start_sec) * float(request_frame_rate))
        if start_frame + window_frames > effective:
            raise retake_window_out_of_range(
                detail=(
                    f"window starts at frame {start_frame} and needs "
                    f"{window_frames} frames, but the source has {n_src} frames "
                    f"@ {src_fps} fps (~{effective} @ {request_frame_rate} fps)"
                )
            )
        uses_original_audio = (
            not retake.regenerate_audio or (retake.audio_strength or 0) > 0
        )
        if uses_original_audio and not video_io.has_audio_stream(src_path):
            raise retake_video_no_audio(
                retake.video_id,
                detail=(
                    "the retake uses the window's ORIGINAL audio "
                    "(regenerate_audio=false or audio_strength > 0), "
                    f"but upload {retake.video_id} has no audio stream"
                )
            )

    # ------------------------------------------------ inpaint window preflight

    def preflight_inpaint_window(
        self,
        inpaint: InpaintSpec,
        source_video_id: str,
        window_frames: int,
        request_frame_rate: float,
    ) -> None:
        """Validate an inpaint window against the uploaded source BEFORE a job
        is created.

        THE MIRROR OF :meth:`preflight_retake_window`, minus its second check:
        inpainting never regenerates audio (the source window's own waveform is
        muxed back unconditionally), so there is no "you asked to keep audio
        this upload does not have" case. What is left is the window fitting the
        material once resampled to ``request_frame_rate`` — the same effective-
        frame estimate :meth:`preflight_source_video` uses, with
        ``video_io.cut_window_mp4``'s MEASURED frame count as the frame-exact
        backstop when the job actually runs.

        ``source_video_id`` is the request's ``reference_video_id`` — unlike
        retake, whose spec carries its own upload id, inpainting's source IS the
        reference video (the app substitutes the green canvas for it later), so
        the caller hands it in rather than the spec carrying it twice. It is
        assumed already resolved (the endpoint 404s first), and so is the mask
        (the endpoint checks its resolution and frame count before calling this).
        """
        detail = self._window_fit_detail(
            source_video_id, inpaint.window_start_sec, window_frames, request_frame_rate
        )
        if detail is not None:
            raise inpaint_window_out_of_range(detail=detail)

    def _window_fit_detail(
        self,
        source_video_id: str,
        window_start_sec: float,
        window_frames: int,
        request_frame_rate: float,
    ) -> str | None:
        """Does the window ``[window_start_sec, +window_frames)`` fit the upload
        once resampled to ``request_frame_rate``? ``None`` = it fits; otherwise
        the human-readable reason.

        Shared by inpainting (:meth:`preflight_inpaint_window`) and Alpha Gen
        (``api/generate_alpha.py``); each caller wraps the reason in its OWN
        error code. The effective-frame estimate is the one
        :meth:`preflight_source_video` uses, with ``video_io.cut_window_mp4``'s
        MEASURED frame count as the frame-exact backstop when the job runs.
        """
        src_path = self.video_upload_store.path_for(source_video_id)
        n_src = video_io.frame_count(src_path)
        src_fps = video_io.probe_fps(src_path)
        if src_fps and abs(src_fps - float(request_frame_rate)) > 1e-3:
            effective = int(round(n_src * float(request_frame_rate) / src_fps))
        else:
            effective = n_src
        start_frame = round(float(window_start_sec) * float(request_frame_rate))
        if start_frame + window_frames > effective:
            return (
                f"window starts at frame {start_frame} and needs "
                f"{window_frames} frames, but the source has {n_src} frames "
                f"@ {src_fps} fps (~{effective} @ {request_frame_rate} fps)"
            )
        return None

    # --------------------------------------------------- A2V source preflight

    def preflight_source_audio(
        self,
        source_audio: SourceAudioSpec,
        clip_frames: list[int],
        frame_rate: float,
        overlap_frames: int,
    ) -> None:
        """Validate an uploaded A2V source audio BEFORE a job is created.

        Resolves the ``audio_id`` (the endpoint 404s first) and ffprobes the
        stored file for an audio stream + duration. The chain timeline needs
        ``chain_math.audio_latents_required(...)`` audio-latent frames (rate:
        :data:`chain_math.AUDIO_LATENTS_PER_SEC`, the SINGLE SOURCE OF TRUTH the
        engine also encodes against); an upload whose duration VAE-encodes to
        fewer than that is rejected (422 SOURCE_AUDIO_TOO_SHORT). Video length is
        authoritative — audio is truncated, never padded (matches upstream a2vid
        and the engine's ``a2v_avail < a_total`` guard). No fps resample is done.

        Order: no audio stream (422 SOURCE_AUDIO_TOO_SHORT) → a digitally silent
        track, every sample zero (422 SOURCE_AUDIO_SILENT,
        ``video_io.audio_is_digitally_silent``; unmeasurable passes) → length.
        """
        src_path = self.audio_upload_store.path_for(source_audio.audio_id)
        required = chain_math.audio_latents_required(
            clip_frames, frame_rate, kv=overlap_frames
        )
        if not video_io.has_audio_stream(src_path):
            raise source_audio_too_short(
                detail=f"no decodable audio stream in upload {source_audio.audio_id}"
            )
        if video_io.audio_is_digitally_silent(src_path):
            raise source_audio_silent(
                detail=(
                    f"audio track of upload {source_audio.audio_id} is digitally "
                    "silent (all samples are zero)"
                )
            )
        duration = video_io.probe_duration(src_path)
        if duration is None:
            # ffprobe unavailable / unreadable duration: cannot verify length here.
            # The engine's a2v_avail < a_total guard is the frame-exact backstop.
            return
        available = round(duration * chain_math.AUDIO_LATENTS_PER_SEC)
        if available < required:
            raise source_audio_too_short(
                detail=(
                    f"audio is {duration:.3f}s (~{available} audio-latent frames) "
                    f"< required {required} frames for the {sum(clip_frames)}-frame "
                    f"timeline @ {frame_rate} fps"
                )
            )

    def preflight_single_source_audio(
        self,
        source_audio: SingleSourceAudioSpec,
        num_frames: int,
        frame_rate: float,
    ) -> dict:
        """Validate a single ``POST /generate``'s source audio (MiniMax H3 A2V)
        BEFORE a job is created.

        Resolves the ``audio_id`` (the endpoint 404s first) and ffprobes the
        stored file. Compared in seconds (the audio-latent geometry is the
        engine's, engine_h3/constants.py): the audio must last at least the
        video, ``num_frames / frame_rate``, with 1 ms of slack (the engine pads
        up to 32 samples). Video length is authoritative — longer audio is
        truncated, never padded. An unmeasurable duration is left to the
        engine's own length guard. Returns the ffprobe facts
        ``{"duration_sec", "sample_rate", "channels"}`` (each ``None`` when
        unmeasured). The chain's :meth:`preflight_source_audio` is separate.

        Order (same as the chain's): no audio stream (422
        SOURCE_AUDIO_TOO_SHORT) → a digitally silent track, every sample zero
        (422 SOURCE_AUDIO_SILENT, ``video_io.audio_is_digitally_silent``;
        unmeasurable passes) → length (422 SOURCE_AUDIO_TOO_SHORT).
        """
        facts = self._measure_h3_source_audio(source_audio.audio_id)
        duration = facts["duration_sec"]
        needed = num_frames / float(frame_rate)
        if duration is not None and duration + 0.001 < needed:
            raise source_audio_too_short(
                detail=(
                    f"音声が {duration:.3f} 秒しかありません。{num_frames} フレーム"
                    f"（{frame_rate:g} fps）の映像には {needed:.3f} 秒以上の音声が必要です。"
                )
            )
        return facts

    def _measure_h3_source_audio(self, audio_id: str, where: str = "") -> dict:
        """The MiniMax H3 A2V source audio's shared measurement: no audio stream
        (422 SOURCE_AUDIO_TOO_SHORT) → a digitally silent track (422
        SOURCE_AUDIO_SILENT; unmeasurable passes) → the ffprobe facts
        ``{"duration_sec", "sample_rate", "channels"}`` (each ``None`` when
        unmeasured). ``where`` is put in front of each detail (``""`` for a
        single ``/generate``, whose sentences are unchanged; ``clips[i].source_audio: ``
        for a chain clip's own A2V). The caller has already 404'd an unknown id."""
        src_path = self.audio_upload_store.path_for(audio_id)
        if not video_io.has_audio_stream(src_path):
            raise source_audio_too_short(
                detail=(
                    f"{where}アップロードされた音声（{audio_id}）に"
                    "読み取れる音声の流れがありません。"
                )
            )
        if video_io.audio_is_digitally_silent(src_path):
            raise source_audio_silent(
                detail=(
                    f"{where}アップロードされた音声（{audio_id}）の"
                    "音声トラックは無音です（全サンプルが 0）。"
                )
            )
        return _probe_source_audio(src_path)

    def preflight_chain_clip_source_audio(self, clips, frame_rate: float) -> dict[str, dict]:
        """Validate every chain clip's own source audio (MiniMax H3, 台帳 §1-120)
        BEFORE a job is created.

        ``clips`` are the request's :class:`ChainClip` list; the endpoint has
        already 404'd every unknown ``audio_id``. Each distinct id is measured
        ONCE (:meth:`_measure_h3_source_audio`, in the first clip's name that
        uses it: no stream / silent → 422). Then each clip needs the audio to
        reach its end: ``duration + 0.001 >= (clip_audio_start_sample(offset_frames)
        + round(num_frames * 32000 / frame_rate)) / 32000`` -- the engine's
        own start sample and sample count (the 1 ms is its 32-sample pad), so a
        request this passes the engine's length guard passes too. Otherwise 422
        SOURCE_AUDIO_TOO_SHORT with a ``clips[i].source_audio: `` detail. An
        unmeasurable duration is left to the engine's guard. Returns the facts
        per id.
        """
        facts_by_id: dict[str, dict] = {}
        for i, clip in enumerate(clips):
            spec = clip.source_audio
            if spec is None:
                continue
            where = f"clips[{i}].source_audio: "
            if spec.audio_id not in facts_by_id:
                facts_by_id[spec.audio_id] = self._measure_h3_source_audio(spec.audio_id, where)
            duration = facts_by_id[spec.audio_id]["duration_sec"]
            if duration is None:
                continue
            offset = int(spec.offset_frames)
            frames = int(clip.num_frames)
            end_samples = h3_chain_math.clip_audio_start_sample(offset) + round(
                frames * h3_chain_math.H3_AUDIO_SAMPLE_RATE / float(frame_rate)
            )
            needed = end_samples / h3_chain_math.H3_AUDIO_SAMPLE_RATE
            if duration + 0.001 < needed:
                raise source_audio_too_short(
                    detail=(
                        f"{where}音声が {duration:.3f} 秒しかありません。開始 {offset} フレームから "
                        f"{frames} フレーム（{frame_rate:g} fps）を使うには、{needed:.3f} 秒以上の"
                        "音声が必要です。"
                    )
                )
        return facts_by_id

    # -------------------------------------------------------- run chain job

    def run_chain_job(self, job: JobRecord) -> None:
        """Run a multi-clip chain to ONE continuous output.mp4.

        Masked AV-latent concatenation: the whole chain runs INSIDE ONE worker
        invocation (latents resident across segments) — per-segment stage-1 with
        AV carry+freeze, crossfade assembly, always-tiled stage-2, ONE VAE decode.
        Running the whole chain in one invocation is what lets every clip
        boundary be a latent crossfade rather than a hard cut between
        separately generated clips. Junction pixel-frame indices (segment seams
        AND stage-2 tile seams) are recorded in metadata for the review harness.

        Cancellation is best-effort, the same as a single generate (run_job):
        the chain is one atomic worker op and is not interrupted mid-run, but if
        cancel was requested by the time it finishes, the job ends ``cancelled``
        (its result is not handed out, though the file stays in
        ``outputs/<job_id>/``). A cancel that arrives while the job is still
        queued is handled by ``start_job`` and the job never dispatches.
        """
        chain = job.chain_request
        assert chain is not None, "run_chain_job requires job.chain_request"

        # Same lock-guarded queued -> running compare-and-set as run_job: DELETE's
        # queued -> cancelled transition and this promotion are mutually exclusive,
        # so a cancelled chain can never be resurrected into a running one.
        if not self.job_store.start_job(job):
            self.job_store.cancel_if_queued(job)
            logger.info("Chain job %s cancelled before dispatch", job.job_id)
            return

        job.progress = 0.02
        started = time.time()
        output_dir = self.config.output_dir / job.job_id
        output_dir.mkdir(parents=True, exist_ok=True)
        n = len(chain.clips)

        # Single seed resolution point (see run_job) — logged and handed to the
        # runner so the console value matches the render even for a -1 request.
        seed = (
            job.resolved_seed
            if job.resolved_seed is not None
            else resolve_seed(chain.seed)
        )

        # The overlap the engine will actually use. MiniMax H3 reads
        # overlap_pixel_frames (its validate_chain writes 22 over an omitted one)
        # and ignores the request's LTX-default overlap_frames /
        # overlap_strength; on LTX the field is always None.
        if chain.overlap_pixel_frames is not None:
            overlap = f"{chain.overlap_pixel_frames}f"
        else:
            overlap = f"{chain.overlap_frames}/{chain.overlap_strength:.2f}"
        logger.info(
            "Chain job %s start clips=%d %dx%d steps=%d fps=%g overlap=%s seed=%d",
            job.job_id, n, chain.width, chain.height,
            chain.num_inference_steps, chain.frame_rate,
            overlap, seed,
        )

        try:
            if not self.runner.loaded:
                if not self.config.model.auto_load_on_generate:
                    raise pipeline_load_failed(detail="auto_load_on_generate is disabled")
                self.load()
            self.state = self.STATE_RUNNING

            # Conditioning images: one path list per clip, each in the clip's
            # request order.
            clip_cond_paths = [
                [self.upload_store.path_for(ci.image_id) for ci in clip.conditioning_images]
                for clip in chain.clips
            ]

            # IC-LoRA adapters (style/character and control): resolve adapter
            # names -> ``ResolvedLora`` via the registry (mirrors run_job). The
            # endpoint already resolved every adapter and checked the control-
            # adapter/reference pairing, so this re-resolves the same adapters for
            # the runner hop. Empty list when the chain requested no loras.
            lora_paths = [
                self.lora_registry.resolve(
                    spec.name, spec.strength, getattr(spec, "audio_strength", None)
                )
                for spec in chain.loras
            ]

            # Reference-video CONTROL IC-LoRA: resolve reference_video_id -> path
            # via the video store, mirroring run_job (see above). The endpoint
            # already validated existence + the adapter-kind, depth-on-multi-clip
            # and preprocess-kind constraints, so this re-resolves the same path
            # for the runner hop. None when the chain requested no reference video.
            reference_video_path = (
                self.video_upload_store.path_for(chain.reference_video_id)
                if chain.reference_video_id else None
            )
            # Metadata provenance: the reference upload's actual measured
            # frame count, best-effort (an ffprobe failure here must not turn a
            # completed job into a 500 — the job already ran successfully with
            # whatever the engine itself decoded). Absent entirely when there is
            # no reference, so a non-reference chain's metadata is unaffected.
            reference_provenance = None
            if reference_video_path is not None:
                reference_provenance = {}
                try:
                    reference_provenance["reference_frames_available"] = (
                        video_io.frame_count(reference_video_path)
                    )
                except (video_io.FFmpegError, OSError):
                    pass

            # Reference (Ref2VA per clip, MiniMax H3 only; an LTX family's
            # CHAIN_REJECT_TABLE refused ``clips[i].references`` before the job
            # was created). The API layer only checked every upload exists;
            # this resolves each one in its kind's store for the runner hop
            # (one path list per clip, each in the clip's request order) and
            # records the app's side of metadata["references"] (per clip; None
            # for a clip without references). Only when some clip has
            # references: the keyword is H3Runner's alone, so a chain without
            # any calls every runner with the thirteen shared keywords.
            runner_extra: dict = {}
            references_provenance = None
            if any(clip.references for clip in chain.clips):
                reference_stores = {
                    "picture": self.upload_store,
                    "video": self.video_upload_store,
                    "audio": self.audio_upload_store,
                }
                runner_extra["clip_reference_paths"] = [
                    [reference_stores[ref.kind].path_for(ref.id) for ref in clip.references]
                    for clip in chain.clips
                ]
                references_provenance = [
                    [
                        {"kind": ref.kind, "slot": ref.slot, "id": ref.id, "max_sec": ref.max_sec}
                        for ref in clip.references
                    ] if clip.references else None
                    for clip in chain.clips
                ]
            # A clip's own A2V (MiniMax H3 only, 台帳 §1-120; both LTX families'
            # CHAIN_REJECT_TABLE refused ``clips[i].source_audio``). The API layer
            # checked every id exists and is long enough; this resolves each one
            # for the runner hop (one path or None per clip) and records the
            # app's side of metadata["a2v"]["clips"] (ffprobe once per id). Only
            # when some clip has one: the keyword is H3Runner's alone.
            clip_a2v_provenance = None
            if any(clip.source_audio is not None for clip in chain.clips):
                runner_extra["clip_source_audio_paths"] = [
                    self.audio_upload_store.path_for(clip.source_audio.audio_id)
                    if clip.source_audio is not None else None
                    for clip in chain.clips
                ]
                probed: dict[str, dict] = {}
                clip_a2v_provenance = []
                for clip, path in zip(chain.clips, runner_extra["clip_source_audio_paths"]):
                    spec = clip.source_audio
                    if spec is None:
                        clip_a2v_provenance.append(None)
                        continue
                    if spec.audio_id not in probed:
                        probed[spec.audio_id] = _probe_source_audio(path)
                    clip_a2v_provenance.append({
                        "source_audio_id": spec.audio_id,
                        "strength": float(spec.strength),
                        "offset_frames": int(spec.offset_frames),
                        "source": dict(probed[spec.audio_id]),
                    })

            # Console job-info line (owner requirement): base weight + LoRAs +
            # shared prompt (a clip's own prompt, where set, is appended to it for
            # that clip's stage 1; stage 2 uses it alone). Mirrors run_job so
            # LoRA application is visible from the uvicorn console.
            logger.info(
                'Chain job %s base=%s loras=%s prompt="%s"',
                job.job_id,
                self._base_model_name(),
                _loras_for_log(chain.loras, lora_paths),
                _prompt_for_log(chain.prompt),
            )

            # V2V continuation: cut the fps-correct source tail the engine needs
            # (last context_frames frames at the request fps; resampled if the
            # source fps differs). The engine does NOT resample. Provenance
            # (source_fps, resampled) is recorded in the v2v metadata block.
            source_tail_path = None
            source_context_frames = None
            v2v_provenance = None
            if chain.source_video is not None:
                src_path = self.video_upload_store.path_for(chain.source_video.video_id)
                source_context_frames = chain.source_video.context_frames
                source_tail_path = output_dir / "_source_tail.mp4"
                cut = video_io.cut_tail_mp4(
                    src_path, source_tail_path, source_context_frames, chain.frame_rate,
                )
                v2v_provenance = {
                    "source_video_id": chain.source_video.video_id,
                    "source_fps": cut["source_fps"],
                    "resampled": cut["resampled"],
                }

            # A2V: resolve the uploaded audio path (byte-passed to the engine as-is
            # — no cut/resample; the engine truncates to the timeline). Mutually
            # exclusive with source_video (validator enforces this), so only one of
            # source_tail_path / source_audio_path is ever set.
            source_audio_path = None
            a2v_provenance = None
            if chain.source_audio is not None:
                source_audio_path = self.audio_upload_store.path_for(
                    chain.source_audio.audio_id
                )
                a2v_provenance = {"source_audio_id": chain.source_audio.audio_id}

            # Retake: cut the window the engine consumes (frame-exact, CFR, at
            # the request fps; resampled if the upload's cadence differs). The
            # engine never cuts or resamples — same division of labour as the
            # V2V tail above. Provenance records WHERE the window came from so a
            # result can be traced back to the frames it was made of.
            retake_window_path = None
            retake_provenance = None
            if chain.retake is not None:
                rt_src = self.video_upload_store.path_for(chain.retake.video_id)
                retake_window_path = output_dir / "_retake_window.mp4"
                cut = video_io.cut_window_mp4(
                    rt_src, retake_window_path,
                    float(chain.retake.window_start_sec),
                    int(chain.clips[0].num_frames),
                    chain.frame_rate,
                )
                retake_provenance = {
                    "retake_video_id": chain.retake.video_id,
                    "source_fps": cut["source_fps"],
                    "resampled": cut["resampled"],
                    "window_start_sec": float(chain.retake.window_start_sec),
                    "window_start_frame": cut["start_frame"],
                    "written_frames": cut["written_frames"],
                    "upload_has_audio": cut["has_audio"],
                }

            # End source: prepare the ONE mp4 the engine freezes as the chain's
            # tail. Both kinds converge on the same file so the engine never
            # learns about images: a video is cut from its FRONT (the first
            # context_frames+1 frames — the mirror of the V2V tail cut, and the
            # "keep the head, drop the rest" truncation the owner specified for
            # over-long uploads), a still is looped to the same length. The +1 is
            # the causal VAE's primer frame: it is consumed as the lone keyframe
            # latent and never appears in the output, so the delivered mp4 ends
            # with the material's frames 1..context_frames.
            end_source_path = None
            end_source_context_frames = None
            end_source_provenance = None
            end_source_strength = None
            if chain.end_source is not None:
                end_source_context_frames = int(chain.end_source.context_frames)
                end_source_strength = float(chain.end_source.strength)
                cut_frames = end_source_context_frames + 1
                end_source_path = output_dir / "_end_source.mp4"
                if chain.end_source.video_id is not None:
                    es_src = self.video_upload_store.path_for(chain.end_source.video_id)
                    cut = video_io.cut_window_mp4(
                        es_src, end_source_path, 0.0, cut_frames, chain.frame_rate,
                    )
                    end_source_provenance = {
                        "kind": "video",
                        "end_source_video_id": chain.end_source.video_id,
                        "source_fps": cut["source_fps"],
                        "resampled": cut["resampled"],
                        "written_frames": cut["written_frames"],
                        "upload_has_audio": cut["has_audio"],
                    }
                else:
                    es_src = self.upload_store.path_for(chain.end_source.image_id)
                    still = video_io.still_image_mp4(
                        es_src, end_source_path, cut_frames, chain.frame_rate,
                    )
                    end_source_provenance = {
                        "kind": "image",
                        "end_source_image_id": chain.end_source.image_id,
                        "written_frames": still["written_frames"],
                        # Stated rather than omitted: the video branch above
                        # always publishes this key, so a consumer that reads it
                        # to decide "is there material audio to freeze?" would
                        # otherwise have to treat "absent" as an answer. A still
                        # has no audio, and :func:`video_io.still_image_mp4`
                        # writes none. The authoritative record of what the
                        # ENGINE did with it is ``end_source.audio_frozen``.
                        "upload_has_audio": False,
                    }

            def on_progress(step, total, progress, stage=None, clip=None, clip_count=None):
                job.current_step = step
                job.total_steps = total
                job.stage = stage
                # Clip position arrives only with chain stage-1 events; keep the
                # last known value through stage-2/decode so "clip N/N" persists
                # as "all clips are through stage 1".
                if clip is not None:
                    job.clip = clip
                    job.clip_count = clip_count
                job.progress = round(max(0.0, min(1.0, progress)), 3)

            outcome = self.runner.generate_chain(
                chain,
                output_dir=output_dir,
                progress_callback=on_progress,
                clip_conditioning_paths=clip_cond_paths,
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
                # Only when set: the LTX runners' generate_chain has no such
                # keyword (the run_job precedent).
                **runner_extra,
            )

            elapsed = time.time() - started
            meta = outcome.chain_metadata or {}
            total_frames = int(meta.get("total_px", 0))
            # DELIVERED frames, which is what ``output.duration_seconds``
            # describes. V2V hands back a shorter mp4 than the assembled
            # timeline because the frozen head is trimmed off, so the delivered
            # length is ``v2v.new_frames_px``. Every other chain (no V2V, retake,
            # end source alone, A2V) carries no ``v2v`` block at all and falls
            # back to ``total_px``. ``chain.total_frames`` in the metadata is the
            # assembled total.
            if "new_frames_px" in meta.get("v2v", {}):
                delivered_frames = int(meta["v2v"]["new_frames_px"])
            else:
                delivered_frames = total_frames
            duration = (
                round(delivered_frames / chain.frame_rate, 3)
                if delivered_frames else 0.0
            )
            if chain.crop_output is not None:
                resolution = f"{chain.crop_output.width}x{chain.crop_output.height}"
            else:
                resolution = f"{chain.width}x{chain.height}"
            output_path = outcome.output_path
            file_size = output_path.stat().st_size if output_path.exists() else 0

            metadata_path = output_dir / "metadata.json"
            if self.config.output.save_metadata_json:
                self._write_chain_metadata(
                    job=job, chain=chain, metadata_path=metadata_path,
                    output_path=output_path,
                    resolution=resolution, duration=duration, file_size=file_size,
                    elapsed=elapsed, seed_used=outcome.seed_used,
                    backend=outcome.backend or "mock",
                    peak_vram_mb=outcome.peak_vram_mb, total_frames=total_frames,
                    chain_meta=meta, v2v_provenance=v2v_provenance,
                    a2v_provenance=a2v_provenance,
                    retake_provenance=retake_provenance,
                    end_source_provenance=end_source_provenance,
                    reference_provenance=reference_provenance,
                    references_provenance=references_provenance,
                    clip_a2v_provenance=clip_a2v_provenance,
                    attention_used=outcome.attention_used,
                    block_swap_prefetch_used=outcome.block_swap_prefetch_used,
                    keep_resident_used=outcome.keep_resident_used,
                    keep_resident_embeddings_used=(
                        outcome.keep_resident_embeddings_used
                    ),
                    fused_gguf_dequant_kernel_used=(
                        outcome.fused_gguf_dequant_kernel_used
                    ),
                    vae_mode_used=outcome.vae_mode_used,
                    vram16_mode_used=outcome.vram16_mode_used,
                    peak_vram_reserved_mb=outcome.peak_vram_reserved_mb,
                    pi_h3_used=getattr(outcome, "pi_h3_used", None),
                    sol_vae_used=getattr(outcome, "sol_vae_used", None),
                    spark_h3_used=getattr(outcome, "spark_h3_used", None),
                )

            result = JobResult(
                video_url=f"/api/v1/jobs/{job.job_id}/video",
                duration_seconds=duration,
                resolution=resolution,
                file_size_bytes=file_size,
                generation_time_seconds=round(elapsed, 2),
                seed_used=outcome.seed_used,
                output_path=f"outputs/{job.job_id}/output.mp4",
                metadata_path=f"outputs/{job.job_id}/metadata.json",
            )

            if job.cancel_requested:
                job.status = JobStatus.cancelled
            else:
                job.status = JobStatus.completed
                job.result = result
            job.progress = 1.0
            job.completed_at = now_iso()
            self.state = self.STATE_READY
            logger.info(
                "Chain job %s done in %.1fs%s -> %s (frames=%d)",
                job.job_id, elapsed, _peak_vram_suffix(outcome.peak_vram_mb),
                job.status.value, total_frames,
            )

        except Exception as exc:
            # The terminal status is written LAST, after the clean-up (台帳 1-279):
            # status doubles as the admission guard (create_chain_if_idle / has_active) and DELETE's test.
            oom = _is_oom(exc)
            if oom:
                err = gpu_oom(job_id=job.job_id, detail=str(exc))
                logger.error("Chain job %s OOM: %s", job.job_id, exc)
            else:
                err = generation_failed(job_id=job.job_id, detail=_failure_reason(exc))
                logger.exception("Chain job %s failed", job.job_id)
            try:
                if oom:
                    self._cleanup_after_error()
                else:
                    self.state = self.STATE_READY if self.runner.loaded else self.STATE_UNLOADED
            finally:
                job.error = (
                    f"{err.code}: {err.message} ({err.detail})" if err.detail
                    else f"{err.code}: {err.message}"
                )
                job.completed_at = now_iso()
                job.status = JobStatus.failed
        finally:
            safe_memory_cleanup()

    def _write_chain_metadata(
        self, *, job, chain, metadata_path, output_path, resolution, duration, file_size,
        elapsed, seed_used, backend, peak_vram_mb, total_frames, chain_meta,
        v2v_provenance=None, a2v_provenance=None, retake_provenance=None,
        end_source_provenance=None,
        reference_provenance=None,
        references_provenance=None,
        attention_used=None,
        block_swap_prefetch_used=None, keep_resident_used=None,
        keep_resident_embeddings_used=None,
        fused_gguf_dequant_kernel_used=None, vae_mode_used=None,
        vram16_mode_used=None,
        peak_vram_reserved_mb=None,
        clip_a2v_provenance=None,
        pi_h3_used=None,
        sol_vae_used=None,
        spark_h3_used=None,
    ) -> None:
        cm = chain_meta or {}
        # The overlap and the stage-2 window as the ENGINE ran them: the chain
        # metadata's own values when it carries them (MiniMax H3's pixel-frame
        # overlap / 1.0 and no stage-2 window, where the request holds LTX's
        # ignored defaults; on real LTX the worker's ``done.chain`` carries the
        # overlap too, equal to the request's), else the request's (the LTX
        # mock's layout carries neither, nor does LTX carry a top-level window).
        overlap_frames = cm["overlap_frames"] if "overlap_frames" in cm else chain.overlap_frames
        overlap_strength = (
            cm["overlap_strength"] if "overlap_strength" in cm else chain.overlap_strength
        )
        stage2_window = (
            cm["stage2_window"] if "stage2_window" in cm
            else getattr(chain, "stage2_window", "standard")
        )
        # The architecture's name, the same rule: MiniMax H3's chain metadata
        # names its own; LTX's carries none and keeps the name below.
        architecture = cm.get("architecture", "masked_av_latent_concat")
        metadata = {
            "job_id": job.job_id,
            "created_at": job.created_at,
            "started_at": job.started_at,
            "completed_at": now_iso(),
            "status": "completed",
            "kind": "chain",
            "request": chain.model_dump(),
            "generation_mode": "chain",
            "seed_used": seed_used,
            # Acceleration: see the same keys in :meth:`_write_metadata`.
            "attention_used": attention_used,
            "block_swap_prefetch_used": block_swap_prefetch_used,
            "keep_resident_used": keep_resident_used,
            "keep_resident_embeddings_used": keep_resident_embeddings_used,
            "fused_gguf_dequant_kernel_used": fused_gguf_dequant_kernel_used,
            "vae_mode_used": vae_mode_used,
            # Acceleration, MiniMax H3 only: see the same key in
            # :meth:`_write_metadata`. Always null on LTX and on the mock.
            "vram16_mode_used": vram16_mode_used,
            "peak_vram_reserved_mb": peak_vram_reserved_mb,
            "generation_time_seconds": round(elapsed, 2),
            "backend": backend,
            "chain": {
                "num_clips": len(chain.clips),
                "architecture": architecture,
                "overlap_frames": overlap_frames,
                "overlap_strength": overlap_strength,
                "total_frames": total_frames,
                "clip_num_frames": [c.num_frames for c in chain.clips],
                # Junction pixel-frame indices (0-based last-frame-of-segment; the
                # boundary is J / J+1) for the review harness — segment seams AND
                # stage-2 tile seams, plus the ±1 spread that was actually probed.
                "segment_seam_junctions": cm.get("segment_seam_junctions", []),
                "tile_seam_junctions": cm.get("tile_seam_junctions", []),
                "all_junctions": cm.get("all_junctions", []),
                "video_tiles": cm.get("video_tiles", []),
                "n_tiles": cm.get("n_tiles"),
                # Stage-2 window: the preset NAME the request asked for plus the
                # geometry the engine actually laid out with (both backends
                # return chain_math.ChainLayout.to_dict(), which already carries
                # v_tile/kt_v). Recording both is what makes a GPU gate able to
                # prove the opt-in reached the engine.
                "stage2_window": stage2_window,
                "v_tile": cm.get("v_tile"),
                "kt_v": cm.get("kt_v"),
            },
            "output": {
                "path": f"outputs/{job.job_id}/output.mp4",
                "resolution": resolution,
                "duration_seconds": duration,
                "frame_rate": chain.frame_rate,
                "file_size_bytes": file_size,
            },
            "vram_optimization": self.low_vram.metadata_block(peak_vram_mb=peak_vram_mb),
            # Which base model and which model file actually backed this
            # generation, per category. See ``_models_metadata_block``.
            "models": self._models_metadata_block(),
            "environment": self._environment_block(),
        }
        # Acceleration, MiniMax H3 only: see the same key in
        # :meth:`_write_metadata` — present on a pi-H3 chain only, so every
        # other chain's metadata.json is unchanged.
        if pi_h3_used is not None:
            metadata["pi_h3_used"] = pi_h3_used
        # The same for Sol-H3-VAE: present on a sol_vae chain only.
        if sol_vae_used is not None:
            metadata["sol_vae_used"] = sol_vae_used
        # The same for Spark-H3: present on a spark_h3 chain only.
        if spark_h3_used is not None:
            metadata["spark_h3_used"] = spark_h3_used
        # V2V continuation (additive): only present when a source_video was used,
        # so a chain without one carries no ``v2v`` key. The engine's (or mock's)
        # chain.v2v sub-dict + the app-side provenance (source_video_id,
        # source_fps, resampled).
        v2v = cm.get("v2v")
        if v2v is not None:
            metadata["v2v"] = {**v2v, **(v2v_provenance or {})}
        # A2V continuation (additive): only present when a source_audio was used,
        # so a chain without one carries no ``a2v`` key. The engine's (or mock's)
        # chain.a2v sub-dict + the app-side provenance (source_audio_id).
        a2v = cm.get("a2v")
        if a2v is not None:
            metadata["a2v"] = {**a2v, **(a2v_provenance or {})}
        # Retake (additive): only present when a retake was requested, so a
        # chain without one carries no ``retake`` key. The engine's (or mock's)
        # chain.retake sub-dict — geometry + runtime (+ freeze_proof on LTX) — plus the
        # app-side provenance (which upload, which frames, resampled?).
        retake = cm.get("retake")
        if retake is not None:
            metadata["retake"] = {**retake, **(retake_provenance or {})}
        # End source (additive): only present when an end_source was requested,
        # so a chain without one carries no ``end_source`` key. The engine's (or
        # mock's) chain.end_source sub-dict — geometry + runtime (+ freeze_proof
        # from the real engine, which the mock deliberately never fabricates) —
        # plus the app-side provenance (which upload, which kind, how many frames
        # were actually cut/synthesised).
        end_source = cm.get("end_source")
        if end_source is not None:
            metadata["end_source"] = {**end_source, **(end_source_provenance or {})}
        # LTX 2.5 engine facts (additive): only present on an LTX 2.5 chain, so
        # a 2.3 (or mock) chain carries no ``ltx25`` key. The engine's own
        # ``chain["ltx25"]`` sub-dict, relayed verbatim — no app-side provenance
        # to merge in, unlike the blocks above.
        ltx25 = cm.get("ltx25")
        if ltx25 is not None:
            metadata["ltx25"] = ltx25
        # LTX 2.3 engine facts (additive, the same route): only present on a
        # ``keep_text_conditioning`` chain, so any other chain carries no
        # ``ltx23`` key. The engine's own ``chain["ltx23"]`` sub-dict, relayed
        # verbatim.
        ltx23 = cm.get("ltx23")
        if ltx23 is not None:
            metadata["ltx23"] = ltx23
        # MiniMax H3 engine facts (additive, the same route): only present on
        # an H3 chain. The adapter puts the engine's facts (phases, LoRA
        # report, shifts ...) and the chain's own (overlap, inject, one decode)
        # in ``chain["h3"]``; relayed verbatim.
        h3 = cm.get("h3")
        if h3 is not None:
            metadata["h3"] = h3
        # Reference (Ref2VA per clip, additive, MiniMax H3 only): one entry per
        # clip — the ENGINE's counts (``done.chain.clips[i].references``:
        # pictures, videos, audios) beside the APP's provenance under
        # ``inputs`` ([{kind, slot, id, max_sec}], the clip's request order),
        # the single path's shape — or None for a clip without references. A
        # chain where no clip has references carries no ``references`` key.
        # Not to be confused with ``reference_provenance`` (the IC-LoRA
        # reference video, ``ic_lora`` below).
        if references_provenance is not None:
            engine_clips = cm.get("clips") or []
            clip_blocks: list[dict | None] = []
            for i, inputs in enumerate(references_provenance):
                if inputs is None:
                    clip_blocks.append(None)
                    continue
                engine_clip = engine_clips[i] if i < len(engine_clips) else None
                engine_counts = (
                    engine_clip.get("references") if isinstance(engine_clip, dict) else None
                )
                clip_blocks.append({**(engine_counts or {}), "inputs": inputs})
            metadata["references"] = {"clips": clip_blocks}
        # A clip's own A2V (additive, MiniMax H3 only, 台帳 §1-120): one entry per
        # clip -- the ENGINE's record (``done.chain.clips[i].a2v``: mask_value,
        # audio_latents, fixed_head_latents, start_sample, required_samples,
        # encoded_samples, channels_used, resampler, encoder_tensors,
        # audio_output) merged with the APP's provenance (source_audio_id,
        # strength, offset_frames, source) -- or None for a clip without one. A
        # chain where no clip has one carries no such block. Not the LTX chain's
        # top-level ``a2v`` (``a2v_provenance`` above), which an H3 chain never
        # has (its CHAIN_REJECT_TABLE refuses the top-level source_audio).
        if clip_a2v_provenance is not None:
            engine_clips = cm.get("clips") or []
            a2v_blocks: list[dict | None] = []
            for i, provenance in enumerate(clip_a2v_provenance):
                if provenance is None:
                    a2v_blocks.append(None)
                    continue
                engine_clip = engine_clips[i] if i < len(engine_clips) else None
                engine_a2v = engine_clip.get("a2v") if isinstance(engine_clip, dict) else None
                a2v_blocks.append({**(engine_a2v or {}), **provenance})
            metadata["a2v"] = {"clips": a2v_blocks}
        # Clip-wise IC-LoRA reference (additive): only present when a reference
        # video was actually used, so a normal (or style-loras-only) chain
        # carries no ``ic_lora`` key. Mirrors _write_metadata's single-generate
        # ``ic_lora`` block (same ``loras``/``reference_video_id``/
        # conditioning_attention_strength/reference_video_strength shape), plus
        # the geometry that block has no equivalent for: WHICH slice of the one
        # long reference lands on each stage-1 segment. The mock backend ignores
        # the reference entirely, so this is the only way a real-device gate can
        # confirm "clip i actually got the right window" without eyeballing the
        # video.
        if chain.reference_video_id:
            ic_lora_block: dict = {
                "loras": [
                    _lora_metadata_entry(spec, self.lora_registry) for spec in chain.loras
                ],
                "reference_video_id": chain.reference_video_id,
            }
            if chain.conditioning_attention_strength is not None:
                ic_lora_block["conditioning_attention_strength"] = (
                    chain.conditioning_attention_strength
                )
            if chain.reference_video_strength is not None:
                ic_lora_block["reference_video_strength"] = chain.reference_video_strength
            # Per-clip reference windows: chain_math.video_segment_windows is a
            # pure function of clip_frames/fps/kv, all echoed verbatim on the
            # request, so recomputing it here (rather than threading the
            # engine's internal ChainLayout through the runner boundary) is
            # guaranteed to match what the engine actually sliced with
            # (engine/pipeline/chain_pipeline.py, engine25/chain25.py).
            # Reference is mutually exclusive with source_video/retake at the
            # API layer (api/models.py), so the plain layout (no
            # source_context_px/retake_glue_px) is always the right one here.
            try:
                layout = chain_math.compute_chain_layout(
                    [c.num_frames for c in chain.clips], chain.frame_rate,
                    kv=chain.overlap_frames,
                )
            except ValueError:
                # A geometrically impossible request would have 422'd at the API
                # layer before generation ever ran, so this recomputation cannot
                # actually fail for a job that got this far -- guarded anyway so
                # a metadata write is never what turns a finished job into a 500.
                pass
            else:
                windows = chain_math.video_segment_windows(layout)
                ic_lora_block["reference_segment_windows"] = [list(w) for w in windows]
                # The reference frame count the windows need in full (the last
                # window's end + 1 — see video_segment_windows's own docstring).
                # Compared against reference_provenance's measured
                # reference_frames_available, this is what tells a reviewer
                # whether every clip got its reference or the upload ran out
                # partway (owner-confirmed behaviour: not an error, later
                # segments just generate unconditioned).
                ic_lora_block["reference_frames_needed"] = layout.total_px
            if reference_provenance:
                ic_lora_block.update(reference_provenance)
            metadata["ic_lora"] = ic_lora_block
        if job.dynamic_prompts_meta is not None:
            metadata["dynamic_prompts"] = job.dynamic_prompts_meta
        # Store-relative paths (no absolute local path in the recipe). Applied
        # here, after every optional block has been added.
        metadata = relativize_recipe_paths(
            metadata,
            output_dir=self.config.output_dir,
            upload_dir=self.config.upload_dir,
        )
        video_io.save_metadata(metadata_path, metadata)
        if chain.embed_mp4_metadata:
            self._embed_recipe(output_path, metadata)

    # ------------------------------------------------------------ finalize

    def _finalize(
        self,
        job: JobRecord,
        outcome,
        output_dir: Path,
        elapsed: float,
        *,
        delivered_size: tuple[int, int] | None = None,
        inpaint_provenance: dict | None = None,
        alpha_provenance: dict | None = None,
        a2v_provenance: dict | None = None,
        references_provenance: list[dict] | None = None,
    ) -> JobResult:
        req = job.request
        if delivered_size is not None:
            # Inpainting / Alpha Gen: ``width``/``height`` are the CANVAS, and
            # the pad bands are cut off again before delivery (by the engine
            # for inpainting, by the app's post-process for Alpha Gen), so the
            # delivered mp4 is at the SOURCE's own resolution. Reporting the
            # canvas here would put a size in the job result and in
            # metadata.json that no file on disk actually has.
            res_w, res_h = delivered_size
        elif req.crop_output is not None:
            res_w, res_h = req.crop_output.width, req.crop_output.height
        else:
            res_w, res_h = req.width, req.height
        resolution = f"{res_w}x{res_h}"
        duration = round(req.num_frames / req.frame_rate, 3)
        file_size = outcome.output_path.stat().st_size if outcome.output_path.exists() else 0

        metadata_path = output_dir / "metadata.json"
        if self.config.output.save_metadata_json:
            self._write_metadata(
                job=job,
                outcome=outcome,
                metadata_path=metadata_path,
                resolution=resolution,
                duration=duration,
                file_size=file_size,
                elapsed=elapsed,
                inpaint_provenance=inpaint_provenance,
                alpha_provenance=alpha_provenance,
                a2v_provenance=a2v_provenance,
                references_provenance=references_provenance,
            )

        return JobResult(
            video_url=f"/api/v1/jobs/{job.job_id}/video",
            duration_seconds=duration,
            resolution=resolution,
            file_size_bytes=file_size,
            generation_time_seconds=round(elapsed, 2),
            seed_used=outcome.seed_used,
            output_path=f"outputs/{job.job_id}/output.mp4",
            metadata_path=f"outputs/{job.job_id}/metadata.json",
        )

    def _write_metadata(
        self, *, job, outcome, metadata_path, resolution, duration, file_size, elapsed,
        inpaint_provenance=None, alpha_provenance=None, a2v_provenance=None,
        references_provenance=None,
    ) -> None:
        req = job.request
        metadata = {
            "job_id": job.job_id,
            "created_at": job.created_at,
            "started_at": job.started_at,
            "completed_at": now_iso(),
            "status": "completed",
            "request": req.model_dump(),
            "generation_mode": outcome.generation_mode,
            "seed_used": outcome.seed_used,
            # Acceleration: the attention backend the engine ACTUALLY ran with
            # ("sdpa" | "sage" | "sage->sdpa"), reported by the worker's done
            # event. Unconditional like seed_used — an always-present key is the
            # point: it makes "the request asked for sage but sdpa ran" visible
            # instead of inferable only from logs. None on the mock backend.
            "attention_used": outcome.attention_used,
            # Acceleration: whether block-swap prefetch ACTUALLY ran ("off" |
            # "on" | "on->off"), same relay discipline as attention_used above.
            "block_swap_prefetch_used": outcome.block_swap_prefetch_used,
            # Acceleration: whether the cross-job CPU-skeleton cache actually
            # stayed resident ("off" | "on" | "on->off"), same relay discipline
            # again. This is the ONLY machine-readable place a worker-side
            # auto-downgrade (see engine/worker._resolve_keep_resident) becomes
            # visible — the real-device gate judges on this field, not on logs.
            "keep_resident_used": outcome.keep_resident_used,
            # Acceleration, MiniMax H3 only: whether the denoise ran in VRAM
            # 16GB mode ("off" | "on"), same relay discipline again. Always null
            # on LTX (refused there) and on the mock backend.
            "vram16_mode_used": outcome.vram16_mode_used,
            # Acceleration, LTX 2.5 only: whether the
            # EmbeddingsProcessor's CPU state dict actually stayed resident
            # ("off" | "on" — no degrade path, so never "on->off"). Same relay
            # discipline again, and the same reason it is a field rather than an
            # inference: the real-device gate judges on this, not on logs. Always
            # null on LTX 2.3, whose worker has no such component to report on.
            "keep_resident_embeddings_used": outcome.keep_resident_embeddings_used,
            # Acceleration: whether the fused Triton GGUF dequantization kernel
            # actually ran ("off" | "on" | "on->off"), same relay discipline
            # again. "on->off" means the job asked for it but it never applied
            # (Triton missing, kernel exception latched, self-check mismatch, or
            # no eligible tensor) — the real-device gate judges on this field.
            "fused_gguf_dequant_kernel_used": (
                outcome.fused_gguf_dequant_kernel_used
            ),
            # Acceleration: which video VAE decoder actually ran. On LTX 2.3 the
            # PrunaVAED echo ("off" = stock, "on" = pruned PrunaVAED, "on->off" =
            # asked for but the weight file was missing) — the field that also
            # documents WHY two runs with the same seed can differ in fine detail,
            # since the pruned decoder is not bit-identical. On LTX 2.5 the name of
            # the decoder the checkpoint built ("diff" | "conv"). Same relay
            # discipline again.
            "vae_mode_used": outcome.vae_mode_used,
            # torch.cuda.max_memory_reserved()-based, additive alongside the
            # vram_optimization block's peak_vram_mb (max_memory_allocated-
            # based) — this feature's VRAM-risk signal (§44).
            "peak_vram_reserved_mb": outcome.peak_vram_reserved_mb,
            "generation_time_seconds": round(elapsed, 2),
            "backend": outcome.backend,
            "output": {
                "path": f"outputs/{job.job_id}/output.mp4",
                "resolution": resolution,
                "duration_seconds": duration,
                "frame_rate": req.frame_rate,
                "file_size_bytes": file_size,
            },
            "vram_optimization": self.low_vram.metadata_block(peak_vram_mb=outcome.peak_vram_mb),
            # The same block as _write_chain_metadata writes — see
            # ``_models_metadata_block``.
            "models": self._models_metadata_block(),
            "environment": self._environment_block(),
        }
        # Acceleration, MiniMax H3 only: which pi-H3 actually ran (the choice:
        # "4steps" | "2steps" | "v15_4steps" | "v15_2steps"), the worker's
        # ``done`` echo (the mock's echo of the request). Unlike the
        # unconditional ``*_used`` keys above it is present on a pi-H3 job
        # only, so every other job's metadata.json is unchanged.
        # The engine's own record rides ``metadata["h3"]["pi_h3"]``.
        pi_h3_used = getattr(outcome, "pi_h3_used", None)
        if pi_h3_used is not None:
            metadata["pi_h3_used"] = pi_h3_used
        # Acceleration, MiniMax H3 only: whether Sol-H3-VAE decoded ("on") or
        # the stock video decoder did ("on->off": no file, or the clip too
        # large), the worker's ``done`` (the mock's from the asset's file).
        # Present on a sol_vae job only, as ``pi_h3_used``; the engine's own
        # record rides ``metadata["h3"]["sol_vae"]``.
        sol_vae_used = getattr(outcome, "sol_vae_used", None)
        if sol_vae_used is not None:
            metadata["sol_vae_used"] = sol_vae_used
        # Acceleration, MiniMax H3 only: whether Spark-H3 thinned any evaluation
        # ("on") or none ("on->off": the kit unusable, the full steps covering
        # every step, or a short sequence), the worker's ``done`` (the mock's is
        # always "on->off"). Present on a spark_h3 job only, as ``sol_vae_used``;
        # the engine's own record rides ``metadata["h3"]["spark_h3"]``.
        spark_h3_used = getattr(outcome, "spark_h3_used", None)
        if spark_h3_used is not None:
            metadata["spark_h3_used"] = spark_h3_used
        # IC-LoRA: additive block, only present for lora jobs, so non-lora
        # metadata carries no ``ic_lora`` key. (``loras``/``reference_video_id``
        # also appear inside the frozen-additive ``request`` dump.)
        if req.loras:
            metadata["ic_lora"] = {
                # Each ``loras[]`` row carries ``preprocess`` (control-signal
                # kind per adapter) next to ``name``/``strength`` — see
                # ``_lora_metadata_entry``.
                "loras": [_lora_metadata_entry(spec, self.lora_registry) for spec in req.loras],
                "reference_video_id": req.reference_video_id,
            }
            # Control-adjustability overrides: recorded only when the request
            # sets them, so a lora job that omits them carries no such key in
            # its ic_lora block.
            if req.conditioning_attention_strength is not None:
                metadata["ic_lora"]["conditioning_attention_strength"] = (
                    req.conditioning_attention_strength
                )
            if req.reference_video_strength is not None:
                metadata["ic_lora"]["reference_video_strength"] = (
                    req.reference_video_strength
                )
        # LTX 2.5 engine facts (additive): only present on an LTX 2.5 single
        # generation, so a 2.3 (or mock) job carries no ``ltx25`` key.
        if outcome.ltx25 is not None:
            metadata["ltx25"] = outcome.ltx25
        # LTX 2.3 engine facts (additive): only present on a
        # ``keep_text_conditioning`` job (single, Outpainting, Inpainting), so
        # any other job carries no ``ltx23`` key. Relayed verbatim.
        if getattr(outcome, "ltx23", None) is not None:
            metadata["ltx23"] = outcome.ltx23
        # MiniMax H3 engine facts (additive, the ``ltx25`` precedent): only
        # present on a real H3 generation, so an LTX (or mock) job carries no
        # ``h3`` key. An A2V job's engine record (``done.h3.a2v``) is lifted out
        # into ``metadata["a2v"]`` below, and ``h3`` is written only if anything
        # is left (a mock A2V job has nothing else). A job without ``a2v``
        # writes ``outcome.h3`` exactly as before.
        # A Ref2VA job's reference counts (``done.h3.references``) are lifted
        # out the same way, into ``metadata["references"]``.
        h3_facts = outcome.h3
        a2v_engine = None
        if h3_facts is not None and "a2v" in h3_facts:
            h3_facts = dict(h3_facts)
            a2v_engine = h3_facts.pop("a2v")
            if not h3_facts:
                h3_facts = None
        references_engine = None
        if h3_facts is not None and "references" in h3_facts:
            h3_facts = dict(h3_facts)
            references_engine = h3_facts.pop("references")
            if not h3_facts:
                h3_facts = None
        # An Inpainting job's engine record (``done.h3.inpaint``, 台帳 §1-124)
        # is lifted out the same way, into ``metadata["inpaint"]`` below.
        inpaint_engine = None
        if h3_facts is not None and "inpaint" in h3_facts:
            h3_facts = dict(h3_facts)
            inpaint_engine = h3_facts.pop("inpaint")
            if not h3_facts:
                h3_facts = None
        if h3_facts is not None:
            metadata["h3"] = h3_facts
        # Single-generate A2V (additive, MiniMax H3 only): the ENGINE's record
        # (mask_value, audio_latents, required_samples, encoded_samples,
        # channels_used, resampler, encoder_tensors, audio_output,
        # muxed_audio_samples; ``mock`` on the mock backend) merged with the
        # APP's provenance (source_audio_id, strength, source{duration_sec,
        # sample_rate, channels}) — the inpaint precedent below. The two key
        # sets are disjoint by construction, so neither side overwrites the
        # other.
        if a2v_provenance is not None or a2v_engine is not None:
            metadata["a2v"] = {
                **(a2v_engine or {}),
                **(a2v_provenance or {}),
            }
        # Reference (Ref2VA, additive, MiniMax H3 only): the ENGINE's counts
        # (pictures, videos, audios) beside the APP's provenance under
        # ``inputs`` ([{kind, slot, id, max_sec}], the request's order). A job
        # without references carries no ``references`` key.
        if references_provenance is not None or references_engine is not None:
            metadata["references"] = {
                **(references_engine or {}),
                "inputs": references_provenance or [],
            }
        # Inpainting (additive): only present when an inpaint was requested, so
        # every other job carries no ``inpaint`` key.
        # The ENGINE's own block (geometry, blend settings, VRAM peaks, the
        # audio record and ``mask_proof``) merged with the APP's provenance
        # (which upload, which mask, which frames, was the source resampled) —
        # the same two-source shape ``_write_chain_metadata`` uses for retake.
        # The LTX mock backend reports no engine block, so a mock job's ``inpaint``
        # is the provenance alone, which is exactly the honest answer.
        # MiniMax H3's engine block arrives as ``done.h3.inpaint`` (lifted out
        # above; the H3 mock reports one with ``mock: true``); its key set and
        # the H3 provenance's are disjoint, so neither side overwrites the
        # other.
        if inpaint_provenance is not None or outcome.inpaint is not None or inpaint_engine is not None:
            metadata["inpaint"] = {
                **(outcome.inpaint or {}),
                **(inpaint_engine or {}),
                **(inpaint_provenance or {}),
            }
        # Alpha Gen (additive): only present on a POST /generate/alpha job. The
        # app's own record of the source, window, working size, canvas and the
        # two deliverables (the engine reports no alpha block). NOTE:
        # ``generation_mode`` above says "t2v" for these jobs (it only looks at
        # conditioning images); ``alpha_gen.mode`` is the authoritative mode.
        if alpha_provenance is not None:
            metadata["alpha_gen"] = alpha_provenance
        if job.dynamic_prompts_meta is not None:
            metadata["dynamic_prompts"] = job.dynamic_prompts_meta
        # Store-relative paths (no absolute local path in the recipe). Applied
        # here, after every optional block has been added.
        metadata = relativize_recipe_paths(
            metadata,
            output_dir=self.config.output_dir,
            upload_dir=self.config.upload_dir,
        )
        video_io.save_metadata(metadata_path, metadata)
        if req.embed_mp4_metadata:
            self._embed_recipe(outcome.output_path, metadata)

    @staticmethod
    def _embed_recipe(output_path: Path, metadata: dict) -> None:
        """Embed the recipe (the metadata.json text) as the mp4 ``comment`` tag.

        Best effort (:func:`video_io.try_embed_comment_tag`): a failure is
        logged and the untouched mp4 is kept, so the job still completes.
        ``file_size_bytes`` in the recipe is the size before this rewrite (the
        recipe cannot contain its own final size).
        """
        video_io.try_embed_comment_tag(output_path, video_io.recipe_text(metadata))

    def _environment_block(self) -> dict:
        torch_version = None
        cuda_version = None
        try:
            import torch  # type: ignore

            torch_version = torch.__version__
            cuda_version = getattr(torch.version, "cuda", None)
        except Exception:
            pass
        gpu = gpu_info.get_gpu_info()
        return {
            "python": platform.python_version(),
            "torch": torch_version,
            "cuda": cuda_version,
            "gpu": gpu.get("name"),
            "platform": sys.platform,
        }
