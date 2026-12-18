"""The LTX 2.5 two-stage generation pipeline, assembled around engine25's own loaders.

What this module is
-------------------
Two halves cannot come from the official packages on a 16 GB card -- a
transformer stage that loads the transformer checkpoint (``.gguf`` or
``.safetensors``), keeps it on the CPU and pages 48 blocks through a small GPU
window, and a Gemma 4 text encoder that does the same for its 48 layers. This
module is the assembly: it constructs the OFFICIAL :class:`DistilledPipeline`,
substitutes those two components, and exposes one ``generate`` call that
writes an mp4.

Everything the official code can still do, it still does. The video VAE, the
audio VAE, the spatial upsampler and the image conditioner are plain
``safetensors`` and are built by the stock loaders with no involvement from
engine25 at all. The denoising loops, the conditioning maths, the two-stage
schedule, the mp4 muxing -- all official, unchanged.

The three substitutions
-----------------------
1. ``pipeline.stage`` -> :class:`Ltx25ProgressStage` (a
   :class:`~engine25.gguf_transformer.Ltx25DiffusionStage` that also reports
   per-step progress). The stock stage builds the whole 14.7 GB checkpoint
   straight onto the GPU; ours does not.
2. ``pipeline.prompt_encoder`` -> :class:`Ltx25PromptEncoder`. This is a
   SUBCLASS of the official ``PromptEncoder`` constructed through its public
   ``text_encoder_builder=`` parameter, so the encode/enhance/process
   choreography is the official one. Only the two builders behind it are ours.
3. ``pipeline.use_ancestral_sampler = True``. ``DistilledPipeline``
   resolves that flag by reading ``model_version`` out of the transformer file
   with ``safe_open`` -- a memory map, which this product never takes on a
   multi-GB checkpoint (and which a ``.gguf`` cannot satisfy at all). So the
   pipeline is constructed inside ``ancestral_detection_skipped()``, which
   skips that probe, and the flag is then set explicitly: this
   engine loads LTX 2.5 checkpoints only (``model_version=2.5.0``, past the
   ancestral sampler's threshold), so the correct answer is known; it is
   asserted here rather than hoped for, and republished on the ``ready`` event
   so the app can see which sampler the process actually holds.

Why the prompt encoder needed only a subclass
---------------------------------------------
Because of the assets-only ``.safetensors`` (``engine25.assets_export``). The
official ``PromptEncoder.__init__`` reads the tokenizer/config/processor
sidecars from ``model_paths.text_encoder()`` before any builder is consulted;
pointing that at the assets-only file satisfies all of it. What remains is
purely "where do the weights come from", and the official class already has a
``text_encoder_builder=`` parameter for exactly that. The one thing it has no
parameter for is the EmbeddingsProcessor builder, which is why
:class:`Ltx25PromptEncoder` assigns ``_embeddings_processor_builder`` -- one
private attribute, checked for existence first so a rename fails loudly instead
of leaving the official (safetensors-reading) builder quietly in place.

The generation contract
-----------------------
:meth:`Ltx25Pipeline.generate` takes a prompt, width/height (multiples of
``RESOLUTION_DIVISOR``), ``num_frames`` (8n+1), frame rate, seed, zero or
more conditioning images (T2V / I2V), and the job's LoRAs and IC-LoRA
reference video (see its docstring). Request fields this engine accepts but
does not act on (:data:`IGNORED_FIELDS`) are IGNORED WITH A LOG LINE, never
silently: the distilled 2.5 model runs the fixed distilled sigma schedule
(its shape is checked at startup by ``ltxcore_compat.verify()``) with no
classifier-free guidance, so a step count or a CFG scale has nothing to
attach to. ``negative_prompt`` is not on that list: a CFG-free model
cannot be pushed away from an unconditional prediction, but it can be argued
with inside the single pass it does run, which is what NAG and VSF do (see
:meth:`Ltx25Pipeline.set_nag_job` and ``engine25/neg_prompt25.py``).
``crop_output`` does not appear here at all, by
design: it is an ffmpeg post-process the app already performs on the finished
mp4 (see ``services/engines/ltx/adapter.py``), engine-independent in both
engines.

The acceleration knobs that DO apply are not generation parameters and are not
on ``generate``'s signature: they are per-job state on a resident worker
process, armed by :meth:`Ltx25Pipeline.set_acceleration_job` before the job and
disarmed in its ``finally``. There are five: the fused Triton GGUF
dequantization kernels (which work here because this engine's GGUF weights --
the text encoder, and the transformer when it is a ``.gguf`` -- dequantize
through 2.3's ``engine.gguf.quant_service``),
asynchronous block-swap prefetching (which the diffusion stage re-arms on every
transformer build -- see ``Ltx25DiffusionStage.set_block_swap_prefetch``),
``keep_resident``, which retains the Gemma 4 text encoder's state dict
between jobs instead of re-reading it from the GGUF every time,
``keep_resident_embeddings``, which does the same for the EmbeddingsProcessor
(the measured sizes of both retentions are in Docs/VERIFICATION_LOG.md §76
and §92), and ``attention_backend``, which swaps every transformer block's
attention kernel for SageAttention (2.3's
``engine.transformer.sage_attention_service``, imported unchanged -- the two
engines' attention contracts are identical). The two keep-resident knobs are
the odd ones out twice over: each is its own request, off by default
(``KEEP_RESIDENT_DEFAULT`` / ``KEEP_RESIDENT_EMBEDDINGS_DEFAULT`` in
``api/models.py``) because each costs resident RAM, and their state
deliberately OUTLIVES the job that armed it -- see :func:`_swap_keep_resident`.
``attention_backend`` changes the OUTPUT: sage is a quantized kernel, so a
sage job and an sdpa job at one seed differ in fine detail, which is why sdpa
is the default backend and why the job echoes back what it really ran on
(:meth:`Ltx25Pipeline.attention_used`).

One more per-job knob sits beside those five and is a different kind of thing:
:meth:`Ltx25Pipeline.set_nag_job` arms the job's non-CFG negative prompt (NAG or
VSF). It is armed and reset in the same place and by the same discipline, but it
is not an acceleration knob -- it changes what the model computes, on purpose,
which is why it has its own method rather than another argument to
``set_acceleration_job``.

``keep_text_conditioning`` (台帳 §1-299) is armed the same way, after the
negative prompt: :meth:`Ltx25Pipeline.set_text_conditioning_job` /
:meth:`Ltx25Pipeline.end_text_conditioning_job`. A job that asks for it keeps
the prompt encoder's whole result for its bundle (every string handed to the
one official encode, the negative prompt last -- :func:`text_conditioning_bundle`)
in main memory, and the next job with the same bundle skips the encode; a job
that does not ask drops everything kept and runs the official encode untouched.

Determinism
-----------
Same seed, same file. The video half gets there on its own -- two runs at one
seed produce a bit-identical video stream -- but the audio vocoder does not: its
transposed convolutions reduce with atomics, so three decodes of ONE fixed
latent give three different waveforms. :func:`enable_deterministic_convolutions`
(the constructor's ``deterministic`` flag) pins cuDNN and closes that
gap. See its docstring for the measurement and the cost.

fps rounding
------------
``frame_rate`` stays a float everywhere the model sees it -- RoPE positions and
the audio/video latent grids are built from it, and rounding there is what
makes long clips drift out of sync. It is rounded exactly once, at the mp4
encode, because the container wants an integer rate.
"""

from __future__ import annotations

import gc
import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

from engine.gguf import dequant_triton
# The text encoder's conditioning kept between jobs (keep_text_conditioning,
# 台帳 §1-299): the cache keeper and the copy/hash helpers the three engines share.
from engine.ref_latent_cache import RefLatentCache
from engine.te_conditioning import device_copy, host_copy, tensor_sha256
# SHARED WITH LTX 2.3, imported rather than reimplemented: 2.5's attention
# contract is 2.3's to the letter (flat (B, S, H*D) q/k/v, head dims 128/64, six
# attention modules per block), so a second copy could only drift. The module's
# own imports are stdlib + torch, so this costs nothing at import time and works
# in a venv with no sageattention wheel -- the wheel is imported lazily, on
# first use (``probe_sage()``, which the worker calls at load, or the first
# job that asks for sage).
from engine.transformer.sage_attention_service import SageAttentionService, SageState
from engine25 import assets_export
# The non-CFG negative-prompt patch (NAG / VSF). ``NagState``/``NagParams``/
# ``VsfParams`` are 2.3's own classes, re-exported by engine25's module -- see
# its docstring on why the algebra is shared and only the replacement
# ``Attention.forward`` is 2.5's own.
from engine25.neg_prompt25 import NagParams, NagState, NegPromptService, VsfParams
from engine25.gguf_gemma4 import (
    build_embeddings_processor_builder,
    build_text_encoder_builder,
)
from engine25.gguf_transformer import (
    Ltx25DiffusionStage,
    _move_module_tree,
    _rss_bytes,
    _Vram,
)
from engine25.ltxcore_compat import (
    AUTO_TILING,
    DISTILLED_SIGMAS,
    STAGE_2_DISTILLED_SIGMAS,
    AllocatorTrimStrategy,
    AudioConditioner,
    AutoTiling,
    DistilledPipeline,
    ImageConditioningInput,
    ModelPaths,
    OffloadMode,
    PromptEncoder,
    TilingConfig,
    VideoPixelShape,
    ancestral_detection_skipped,
    as_path_list,
    cleanup_memory,
    encode_video,
    ensure_tiling_config,
    get_video_chunks_number,
    is_diffusion_video_vae,
    tiling_scale_factors_for_vae,
    verify,
)
from engine25.reference25 import (
    reference_patch,
    resolve_reference_downscale_factor,
)

logger = logging.getLogger(__name__)

#: The sampler this engine reports on ``ready``. Not a preference: 2.5 distilled
#: was trained with the ancestral (SDE) Euler stage-1 sampler, and the official
#: pipeline's ``ANCESTRAL_SAMPLER_SINCE_VERSION`` threshold puts 2.5 on the
#: ancestral side.
SAMPLER_NAME = "euler_ancestral"

#: Blocks of the 48 that stay resident on the GPU, for the self-tests and
#: direct callers that name no count. A worker started by the app gets
#: ``blocks_on_gpu`` in its load payload, defaulted by ``DEFAULT_BLOCKS_ON_GPU``
#: in ``services/engines/ltx25/adapter.py``. The documented 16 GB fallback
#: ladder (spec §6.10 (e)) walks this count down, and every rung is a
#: constructor argument rather than an edit.
DEFAULT_BLOCKS_ON_GPU = 8

#: Gemma layers kept resident. 0 = every layer is streamed. The text encoder
#: runs to completion before the first transformer build, so its residency does
#: not compete with the diffusion peak -- but it does compete with nothing being
#: gained, either: at 0 the encode still takes seconds, so 0 is simply free.
DEFAULT_TE_LAYERS_ON_GPU = 0

#: Resolution divisor the two-stage pipeline requires (stage 1 runs at half).
RESOLUTION_DIVISOR = 64

#: Temporal grid of the causal video VAE: frame counts must be ``8n + 1``.
FRAME_GRID = 8

#: Progress stage names. Deliberately the SAME strings the 2.3 worker emits, so
#: the app-side receipt loop (``_CHAIN_STAGE_LABELS`` / ``_progress_frac`` in
#: services/engines/ltx/adapter.py) maps them without a new branch.
STAGE_ENCODE = "encode"
STAGE_1_DENOISE = "stage1_denoise"
STAGE_2_DENOISE = "stage2_denoise"
STAGE_DECODE = "decode"

#: ``(stage_index -> progress stage name)`` for the denoise loops. The stage
#: object is called twice per job by ``DistilledPipeline.__call__`` and is given
#: no other way to know which call it is on, so the invocation counter (reset
#: per job) is what names them -- the same inference the 2.3 worker's shim makes.
_DENOISE_STAGE_NAMES = {1: STAGE_1_DENOISE, 2: STAGE_2_DENOISE}

#: ``progress(stage, index, total, *, outer_index=None, outer_total=None)``.
#: ``index`` is the number of completed steps for the denoise stages and for
#: ``encode`` (0 = started), and 0-based for ``decode`` (``done - 1``: chunk
#: index+1 has just completed), matching what the app's receipt loop
#: (``_RealBackend._read_worker_events``) assumes for each name.
#:
#: The two keyword-only arguments are the chain's position (which clip, which
#: tile) and are the SAME pair the 2.3 worker emits from
#: ``engine/worker.py``'s progress shim. They are optional, and every caller
#: that does not need them is called with THREE POSITIONAL ARGUMENTS -- a
#: single-generation job never passes them, so its ``progress`` events carry
#: no ``outer_*`` keys and a three-argument receiver works unmodified.
#: Without them the app's chain receipt loop cannot tell step 3-of-8 of clip 1
#: from step 3-of-8 of clip 2, and the job fraction rewinds at every clip.
ProgressCallback = Callable[..., None]


class Ltx25PipelineError(RuntimeError):
    """The LTX 2.5 pipeline could not be assembled or run."""


def enable_deterministic_convolutions() -> dict[str, bool]:
    """Pin cuDNN to deterministic convolution algorithms. Returns the previous state.

    MEASURED, not precautionary. With the stock settings, decoding one fixed
    audio latent three times in a single process yields three different
    waveforms: the audio VAE's vocoder runs ``F.conv_transpose1d`` and
    ``nn.ConvTranspose1d``, whose cuDNN algorithms reduce with atomics, so the
    summation order varies run to run. The video half is unaffected -- same-seed
    runs already produce a bit-identical video stream -- which is exactly why
    this is worth naming precisely: without it the mp4 differs on every run
    *because of the audio track alone*, and the whole same-seed-same-file
    contract the app is built around (job SHAs, regression gates) would be false
    for the 2.5 engine while looking like a model problem.

    Turning ``benchmark`` off as well is part of the same statement: benchmark
    mode picks an algorithm by timing it, so it can select a different one on a
    warm machine than on a cold one.

    Cost: cuDNN loses the freedom to pick the fastest algorithm for the VAE
    convolutions. The measured speed cost is recorded in
    Docs/VERIFICATION_LOG.md §69.18; the pin stays a constructor flag rather
    than a constant so that it can be switched off.
    """
    previous = {
        "deterministic": bool(torch.backends.cudnn.deterministic),
        "benchmark": bool(torch.backends.cudnn.benchmark),
    }
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return previous


# ---------------------------------------------------------------------------
# Request / result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelFiles:
    """The five files one loaded LTX 2.5 model is made of.

    ``text_encoder`` is the text-encoder **GGUF**, not the assets-only export:
    the export is derived from it (and regenerated when stale) inside
    :meth:`Ltx25Pipeline.__init__`, so callers hand over the weights and the
    engine owns the derived file. ``text_encoder_assets`` overrides that
    location for a deployment that keeps the two apart.
    """

    transformer: str
    text_encoder: str
    video_vae: str
    audio_vae: str
    spatial_upsampler: str
    text_encoder_assets: str | None = None

    def missing(self) -> list[str]:
        """Names of the required files that are not on disk."""
        return [
            name
            for name in ("transformer", "text_encoder", "video_vae", "audio_vae", "spatial_upsampler")
            if not Path(getattr(self, name)).is_file()
        ]


@dataclass(frozen=True)
class GenerationResult:
    """What one ``generate`` produced, plus the measurements the gates want."""

    output_path: str
    seed: int
    width: int
    height: int
    num_frames: int
    frame_rate: float
    encode_fps: int
    num_images: int
    size_bytes: int
    seconds: float
    phases: dict[str, dict[str, Any]] = field(default_factory=dict)
    peak_allocated_gib: float | None = None
    peak_reserved_gib: float | None = None
    rss_peak_gib: float | None = None
    video_chunks: int = 1
    tiling: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "output_path": self.output_path,
            "seed": self.seed,
            "width": self.width,
            "height": self.height,
            "num_frames": self.num_frames,
            "frame_rate": self.frame_rate,
            "encode_fps": self.encode_fps,
            "num_images": self.num_images,
            "size_bytes": self.size_bytes,
            "seconds": round(self.seconds, 2),
            "video_chunks": self.video_chunks,
            "tiling": self.tiling,
            "peak_allocated_gib": self.peak_allocated_gib,
            "peak_reserved_gib": self.peak_reserved_gib,
            "rss_peak_gib": self.rss_peak_gib,
            "phases": self.phases,
        }


# ---------------------------------------------------------------------------
# Component substitutions
# ---------------------------------------------------------------------------


class _GpuPlacedBuilder:
    """Wraps an engine25 CPU builder so the built model ends up on *device*.

    :class:`~engine25.gguf_transformer.Ltx25CpuModelBuilder` deliberately ignores
    the requested device: for the 14.7 GB transformer, placement is a selective
    operation the stage performs. The EmbeddingsProcessor is the opposite case --
    a multi-GiB model (the measured size of the state dict it loads is in
    Docs/VERIFICATION_LOG.md §92) that has to sit wholly on the GPU because the
    hidden states it consumes are already there -- so this puts the move back.

    A wrapper rather than a subclass because the builder is produced by
    :func:`engine25.gguf_gemma4.build_embeddings_processor_builder`, which owns
    the (four-way) configuration of that builder; re-deriving it here to change
    one line would duplicate the part most likely to drift. Only ``build`` is
    intercepted; everything else is delegated, so ``with_*``/``model_config``
    still work if a caller needs them -- and so, through ``__getattr__``, do
    ``registry`` / ``model_path`` / ``model_sd_ops``, which is the whole reason
    keep_resident (embeddings) can key its release off this wrapper instead of
    having to reach past it for the builder inside.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def build(self, device: torch.device | None = None, dtype: torch.dtype | None = None, **kwargs: Any) -> Any:
        model = self._inner.build(device=device, dtype=dtype, **kwargs)
        if device is not None:
            moved = _move_module_tree(model, device, skip=set())
            logger.info("EmbeddingsProcessor: moved %d tensors to %s", moved, device)
        return model

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _CountingDenoiser:
    """Passes a denoiser through, counting the steps that flow past it.

    Both official denoising loops -- ``euler_denoising_loop`` and the ancestral
    driver -- call ``denoiser(transformer, video_state, audio_state, sigmas,
    step_idx)`` exactly once per step and drive their progress bar off a plain
    ``tqdm``. Wrapping the denoiser is therefore an exact step counter that
    needs no patching of tqdm, no global state, and no assumption about the
    loop's internals beyond its documented call contract. (This is why the 2.3
    ``progress_shim`` is not ported: there is a legitimate seam here and
    the 2.3 shim's tqdm swap exists only because the 2.3 wheel has none.)
    """

    def __init__(self, inner: Any, total: int, report: Callable[[int, int], None]) -> None:
        self._inner = inner
        self._total = max(1, int(total))
        self._report = report
        self._done = 0

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        result = self._inner(*args, **kwargs)
        self._done += 1
        try:
            self._report(self._done, self._total)
        except Exception as exc:  # noqa: BLE001 -- progress must never fail a job
            logger.warning("progress report failed (ignored): %r", exc)
        return result


class Ltx25ProgressStage(Ltx25DiffusionStage):
    """engine25's diffusion stage, plus per-step progress and per-stage timing.

    Overrides ``__call__`` only to wrap the ``denoiser`` argument and to time the
    call; the whole body is then ``super().__call__``, i.e. the official
    build-denoise-free sequence with engine25's builder underneath it.

    ``begin_job()`` resets the invocation counter. The counter is what turns two
    identical calls into ``stage1_denoise`` and ``stage2_denoise``: the stage is
    not told which one it is on, and inferring it from the sigma count would
    couple the naming to a schedule length that is a property of the checkpoint.

    A CHAIN calls this stage many more than twice -- once per stage-1 clip and
    once per stage-2 tile -- so the invocation counter cannot name those calls.
    :meth:`announce` is the seam: the caller says what the next call is, and the
    counter is used only when it has not. ``begin_job()`` clears any
    announcement, so a job that never announces (the single-generation path)
    is named by the counter alone: ``stage1_denoise`` / ``stage2_denoise`` +
    ``21_`` / ``22_``.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.progress: ProgressCallback | None = None
        self.vram: _Vram | None = None
        self._invocation = 0
        self._announced: tuple[str | None, str | None, int | None, int | None] = (None, None, None, None)

    def begin_job(self) -> None:
        """Reset the invocation counter AND any announcement. Call once per job.

        ``super()`` first, always: the base stage's ``begin_job`` releases the
        previous job's IC-LoRA attachment, and a path that reset only the
        progress counters would leave that teardown to chance.
        """
        super().begin_job()
        self._invocation = 0
        self._announced = (None, None, None, None)

    def announce(
        self,
        stage_name: str | None = None,
        *,
        vram_phase: str | None = None,
        outer_index: int | None = None,
        outer_total: int | None = None,
    ) -> None:
        """Name the NEXT ``__call__`` explicitly (consumed once).

        ``stage_name`` is the progress stage the per-step events carry,
        ``vram_phase`` the key the per-phase peak is recorded under, and
        ``outer_index`` / ``outer_total`` the chain position forwarded to the
        progress callback as keyword arguments. Consumed by the next call and
        reset afterwards, so a stray announcement cannot leak into a later job's
        naming -- the failure mode would be silent, and a mislabelled phase in
        ``done`` is exactly the sort of number a gate would then read wrong.
        """
        self._announced = (stage_name, vram_phase, outer_index, outer_total)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self._invocation += 1
        stage_name, vram_phase, outer_index, outer_total = self._announced
        self._announced = (None, None, None, None)
        name = stage_name or _DENOISE_STAGE_NAMES.get(self._invocation, "denoise")
        phase = vram_phase or f"2{self._invocation}_{name}"

        # ``denoiser`` and ``sigmas`` are the first two parameters, so a caller
        # may pass either by position or by keyword; both are handled rather
        # than assumed, since the official pipeline's call style is not part of
        # any contract engine25 can hold it to.
        denoiser = kwargs["denoiser"] if "denoiser" in kwargs else (args[0] if args else None)
        sigmas = kwargs["sigmas"] if "sigmas" in kwargs else (args[1] if len(args) > 1 else None)
        if self.progress is not None and denoiser is not None and sigmas is not None:
            progress = self.progress

            def report(
                done: int,
                total: int,
                _name: str = name,
                _outer_index: int | None = outer_index,
                _outer_total: int | None = outer_total,
            ) -> None:
                # THREE POSITIONAL ARGUMENTS when there is no chain position:
                # the single-generation receipt path (and any three-argument
                # receiver) gets a plain ``(stage, index, total)`` call, and the
                # chain position rides as keyword arguments only when there is one.
                if _outer_index is None and _outer_total is None:
                    progress(_name, done, total)
                else:
                    progress(_name, done, total, outer_index=_outer_index, outer_total=_outer_total)

            counting = _CountingDenoiser(denoiser, len(sigmas) - 1, report)
            if "denoiser" in kwargs:
                kwargs["denoiser"] = counting
            else:
                args = (counting, *args[1:])

        if self.vram is not None:
            self.vram.reset()
        started = time.perf_counter()
        try:
            return super().__call__(*args, **kwargs)
        finally:
            # Denoise is over and the official ``gpu_model`` contract has already
            # disposed the transformer, so give the prefetch arena back NOW rather
            # than at the end of the job. The window is not cyclic: it drains to a
            # single block, and that last block's arena -- 207.9 MB on this
            # checkpoint -- is otherwise held by the engine's own ``_state`` while
            # the spatial upsampler and the VAE decode run. ``dispose()`` cannot
            # reach it; only this call can. MEASURED at 320x192x25: 229.1 MB still
            # allocated at the end of denoise without this line, 21.2 MB with it.
            #
            # Safe against the disposed model, and silently so:
            # ``PrefetchEngine._release`` re-points module slots at the CPU masters
            # and SKIPS the parameter slots ``dispose()`` left on
            # ``device="meta"`` instead of raising on the first one, so the loop
            # runs to completion and no "release of block N failed" warning is
            # logged. Completing it matters beyond the log line: the IC-LoRA /
            # Style-LoRA A/B buffers are ``persistent=False``, so ``dispose()``
            # never metas them and they sit BEHIND those parameter slots -- a
            # loop that aborted would leave them viewing the arena (~208 MB
            # carried into the upsampler on a LoRA job) until the next build's
            # ``detach_ic_loras``. They are restored here, and the arena comes
            # back immediately when ``teardown()`` clears ``_state``. The same
            # holds on the exception path, where ``_state`` can still hold several
            # blocks: every one of them is restored, not just the first.
            self.teardown_block_swap_prefetch()
            if self.vram is not None:
                self.vram.record(phase, time.perf_counter() - started)


def text_conditioning_bundle(prompts: Sequence[str], negative_prompt: str | None = None) -> tuple:
    """The bundle: the whole list one official encode is handed, as an ordered tuple.

    THE KEY OF THE HELD CONDITIONING (``keep_text_conditioning``, 台帳 §1-299), and
    the ONE place it is built: :meth:`Ltx25Pipeline.set_text_conditioning_job`
    (which bundle this job keeps) and :meth:`Ltx25PromptEncoder._encode_bundle`
    (which bundle it looks up) both call this. ``negative_prompt`` is None for a
    job without NAG / VSF (``tuple(prompts)``); with one it is appended LAST,
    which is the list ``_call_with_negative`` hands the official encode.

    Why the whole bundle and not one entry per string: MEASURED on the GPU
    (2026-11-25), one bundle encoded twice gives the same values, but the same
    string encoded inside bundles of different sizes does not. So a per-string
    cache would change the generation; a per-bundle one cannot.
    """
    if negative_prompt is None:
        return tuple(prompts)
    return (*prompts, negative_prompt)


def _conditioning_sha256(output: Any) -> dict[str, str | None]:
    """``{"video", "audio", "mask"}`` SHA-256s of one held ``EmbeddingsProcessorOutput``
    (a None tensor -- ``audio_encoding`` may be one -- is None), computed in place."""
    def digest(t: Any) -> str | None:
        return None if t is None else tensor_sha256(t)

    return {
        "video": digest(output.video_encoding),
        "audio": digest(output.audio_encoding),
        "mask": digest(output.attention_mask),
    }


class Ltx25PromptEncoder(PromptEncoder):
    """The official prompt encoder, fed by engine25's two ``gguf_gemma4`` builders.

    The text encoder goes in through the public ``text_encoder_builder=``
    parameter. The EmbeddingsProcessor has no such parameter, so its builder is
    assigned onto ``_embeddings_processor_builder`` -- verified to exist first,
    because a silent rename upstream would leave the official (safetensors)
    builder in place and the failure would surface much later as a
    FileNotFoundError on the assets-only file, which has no weights in it.
    """

    def __init__(
        self,
        model_paths: ModelPaths,
        dtype: torch.dtype,
        device: torch.device,
        *,
        text_encoder_builder: Any,
        embeddings_processor_builder: Any,
        neg_state_provider: Callable[[], NagState] | None = None,
        te_cache_provider: Callable[[], RefLatentCache | None] | None = None,
        alloc_trim_strategy: AllocatorTrimStrategy = AllocatorTrimStrategy.TRIM,
    ) -> None:
        super().__init__(
            model_paths,
            dtype,
            device,
            text_encoder_builder=text_encoder_builder,
            alloc_trim_strategy=alloc_trim_strategy,
        )
        if not hasattr(self, "_embeddings_processor_builder"):
            raise Ltx25PipelineError(
                "PromptEncoder no longer has an `_embeddings_processor_builder` attribute; "
                "engine25 cannot route the EmbeddingsProcessor at the GGUF pair without it."
            )
        self._embeddings_processor_builder = embeddings_processor_builder
        self.progress: ProgressCallback | None = None
        self.vram: _Vram | None = None
        #: The job's NAG/VSF state, read through a CLOSURE on every call rather
        #: than captured by value -- one long-lived encoder, many jobs, and the
        #: same pattern the sage service uses on this engine. ``None`` is a real
        #: and supported state (a direct library user): it means
        #: "never encode a negative prompt", which is what :meth:`__call__`
        #: falls back to.
        self._neg_state_provider = neg_state_provider
        #: The held conditioning (``keep_text_conditioning``, 台帳 §1-299), read
        #: through a closure on every call like the NAG state: the cache while
        #: the CURRENT job keeps conditioning, None otherwise (and None for a
        #: direct library user) -- None means the official encode, untouched.
        self._te_cache_provider = te_cache_provider
        #: What the last encode of a job that keeps conditioning looked up:
        #: ``{"te_cache": "hit" | "miss", "conditioning_sha256": [...]}``. Set
        #: only on that path; cleared by ``Ltx25Pipeline.set_text_conditioning_job``.
        self.te_cache_report: dict | None = None
        #: The tokenizer the last :meth:`_build_text_encoder` produced, kept
        #: because the VSF slice needs it AFTER the encoder itself has been
        #: freed -- and, on a held-conditioning hit, in a job that never built
        #: the encoder at all. See :meth:`_build_text_encoder`.
        self._tokenizer: Any = None

    # -- sub-phase timers ----------------------------------------------------
    #
    # ``10_prompt_encode`` is one number for three very different pieces of
    # work: building the Gemma 4 text encoder, running the encode, and
    # building the embeddings processor. These two overrides split the two
    # BUILDS out of it so the split is measured instead of assumed -- the
    # encode's own cost is then the parent minus these two.
    #
    # Both official methods take no arguments (asserted by
    # ``ltxcore_compat.verify``), so wrapping them is a plain ``super()`` call
    # with a clock around it and changes nothing about what gets built. They
    # deliberately do NOT call ``self.vram.reset()``: a reset here would zero
    # CUDA's peak counters inside the parent's window and make
    # ``10_prompt_encode`` understate the peak it exists to report. The
    # sub-phases therefore read the same running peak the parent will, which is
    # what "the peak so far, at this point in the window" means.

    def _build_text_encoder(self) -> Any:
        """Official build, timed as ``10a_te_build`` (inside ``10_prompt_encode``).

        ALSO WHERE THE TOKENIZER IS STASHED, and this is the only place it can
        be: the official ``__call__`` builds the encoder inside a ``with`` block
        and frees it before returning, so by the time the VSF slice needs the
        prompt's real token count the encoder object is gone. What is kept is
        the tokenizer alone -- vocabulary, no weights -- and it is REPLACED on
        every build, so it can never go stale: the encoder is rebuilt on every
        job that runs the official encode, and the tokenizer that comes with it
        is the one that produced those embeddings.

        A job that HITS the held conditioning (``keep_text_conditioning``,
        台帳 §1-299) builds no encoder, and uses the tokenizer kept from an
        earlier job. That one is never None there: an entry is only ever put
        by an official encode on this same encoder object, which built the
        text encoder (and so passed through here) first; and every build reads
        the same tokenizer files, so it tokenizes the same way.
        """
        started = time.perf_counter()
        try:
            encoder = super()._build_text_encoder()
            self._tokenizer = getattr(encoder, "tokenizer", None)
            return encoder
        finally:
            if self.vram is not None:
                self.vram.record("10a_te_build", time.perf_counter() - started)

    def _build_embeddings_processor(self) -> Any:
        """Official build, timed as ``10b_ep_build`` (inside ``10_prompt_encode``)."""
        started = time.perf_counter()
        try:
            return super()._build_embeddings_processor()
        finally:
            if self.vram is not None:
                self.vram.record("10b_ep_build", time.perf_counter() - started)

    def __call__(self, prompts: list[str], **kwargs: Any) -> Any:
        """The official encode, plus this job's negative prompt when it has one.

        THE BRANCH IS THE POINT. A job that did not ask for a negative prompt
        hands :meth:`_encode_bundle` the caller's own list, and a job that did
        not ask to keep conditioning either takes that helper's FIRST return --
        ``super().__call__(encode_list, **kwargs)``, where ``encode_list`` IS the
        caller's own list object: the official call with the caller's own
        arguments -- so its encode is not merely equivalent to
        the official one, it is the same code path. Routing every job through
        the negative-prompt helper and having it no-op would not give a
        non-NAG job that guarantee.

        The progress pair and ``10_prompt_encode`` are emitted the same way on
        every path, a held-conditioning hit included (its seconds are then
        near zero, and ``10a_te_build`` / ``10b_ep_build`` do not appear,
        because nothing is built).
        """
        if self.progress is not None:
            self.progress(STAGE_ENCODE, 0, 1)
        if self.vram is not None:
            self.vram.reset()
        started = time.perf_counter()
        try:
            state = None if self._neg_state_provider is None else self._neg_state_provider()
            if state is None or not state.requested:
                return self._encode_bundle(prompts, None, **kwargs)
            return self._call_with_negative(state, prompts, **kwargs)
        finally:
            if self.vram is not None:
                self.vram.record("10_prompt_encode", time.perf_counter() - started)
            if self.progress is not None:
                self.progress(STAGE_ENCODE, 1, 1)

    def _encode_bundle(self, prompts: list[str], negative_prompt: str | None, **kwargs: Any) -> Any:
        """The official encode of ``prompts`` (+ ``negative_prompt`` last, when
        given), or the held conditioning of that same bundle.

        The ONE place both encode paths (:meth:`__call__` and
        :meth:`_call_with_negative`) reach the official ``super().__call__``.

        * OFF -- this job does not keep conditioning (the provider gives None),
          or ``enhance_first_prompt`` is asked for (it rewrites ``prompts[0]``,
          so the strings handed in are not what is encoded): the official
          encode, with today's list and the caller's own arguments, and nothing
          else.
        * ON, miss: the same official call, ONCE, on the same list; a main
          memory copy of its whole result (one ``EmbeddingsProcessorOutput``
          per string) is put, and the official result itself is returned.
        * ON, hit: no official call -- so neither the text encoder nor the
          embeddings processor is built -- and a NEW list of NEW copies on the
          held device (same type, same dtypes, the mask included) is returned,
          so the caller's ``pop`` / ``.view`` / VSF slice can never reach the
          held values.

        The key is ``(text_conditioning_bundle(prompts, negative_prompt), ())``.
        The other kwargs (``enhance_prompt_image`` / ``_seed`` /
        ``_static_cache``) only act when ``enhance_first_prompt`` is true, so
        they are not part of it.
        """
        encode_list = prompts if negative_prompt is None else [*prompts, negative_prompt]
        cache = None if self._te_cache_provider is None else self._te_cache_provider()
        if cache is None or kwargs.get("enhance_first_prompt"):
            return super().__call__(encode_list, **kwargs)

        key = (text_conditioning_bundle(prompts, negative_prompt), ())
        held = cache.get(key)
        if held is None:
            outputs = super().__call__(encode_list, **kwargs)
            device = next(
                (t.device for out in outputs for t in out if isinstance(t, torch.Tensor)),
                self._device,
            )
            held = (host_copy(outputs), device)
            cache.put(key, held)
            status, result = "miss", outputs
        else:
            values, device = held
            status, result = "hit", device_copy(values, device)
        self.te_cache_report = {
            "te_cache": status,
            "conditioning_sha256": [_conditioning_sha256(out) for out in held[0]],
        }
        logger.info("text conditioning cache: %s (%d string(s) in the bundle)", status, len(key[0]))
        return result

    def _call_with_negative(self, state: NagState, prompts: list[str], **kwargs: Any) -> Any:
        """Encode the negative prompt in the SAME Gemma pass, then slice it off.

        ONE EXTRA LIST ENTRY, AT THE END. The official encoder tokenizes every
        prompt to the same fixed length and stacks them into a single ``[N, L]``
        batch, so appending costs one more row through Gemma and one
        more row through the connectors -- not a second model load, which is the
        expensive part. Appending at the END rather than the front matters for
        one reason: ``enhance_first_prompt`` rewrites ``prompts[0]``, and the
        negative prompt must never be the one that gets enhanced. (2.5 never
        enables it, but the ordering costs nothing to get right.)

        THE TAIL IS SLICED OFF BEFORE RETURNING, and a caller that somehow got
        the unsliced list would not limp along: ``DistilledPipeline.__call__``
        unpacks the result as ``(ctx_p,) = ...`` and ``chain25`` zips it against
        its prompt list with ``strict=True``. Both fail immediately and loudly.

        The reshape below is ``TransformerArgsPreprocessor._prepare_context``'s,
        and deliberately only its tail: that method is ``caption_projection``
        (None on this engine's 22B checkpoints -- the projection lives in the
        text encoder) followed by ``context.view(batch, -1, x.shape[-1])``. So
        the negative context reaches attn2 at exactly the representation stage
        the positive one does, and ``NegPromptService.install`` refuses the job
        outright if a future checkpoint ever brings the projection back.
        """
        params = state.params
        assert params is not None  # implied by state.requested at the call site
        outputs = list(self._encode_bundle(prompts, params.negative_prompt, **kwargs))
        if len(outputs) != len(prompts) + 1:
            raise Ltx25PipelineError(
                f"the prompt encoder returned {len(outputs)} outputs for "
                f"{len(prompts) + 1} prompts, so the negative prompt cannot be "
                "separated from the positive ones."
            )
        negative = outputs.pop()

        video_ctx = negative.video_encoding
        audio_ctx = negative.audio_encoding
        if video_ctx is None or audio_ctx is None:
            raise Ltx25PipelineError(
                "the negative prompt encoded to a missing video or audio "
                "context; this engine's AV transformer needs both."
            )
        video_ctx = video_ctx.view(video_ctx.shape[0], -1, video_ctx.shape[-1])
        audio_ctx = audio_ctx.view(audio_ctx.shape[0], -1, audio_ctx.shape[-1])

        if isinstance(params, VsfParams):
            n_real = self._real_token_count(params.negative_prompt, video_ctx, audio_ctx)
            video_ctx = video_ctx[:, :n_real, :]
            audio_ctx = audio_ctx[:, :n_real, :]

        state.set_contexts(video_ctx, audio_ctx)
        logger.info(
            "negative prompt encoded alongside %d positive prompt(s): "
            "video=%s audio=%s (method=%s)",
            len(prompts),
            tuple(int(d) for d in video_ctx.shape),
            tuple(int(d) for d in audio_ctx.shape),
            "vsf" if isinstance(params, VsfParams) else "nag",
        )
        return outputs

    def _real_token_count(
        self, prompt: str, video_ctx: torch.Tensor, audio_ctx: torch.Tensor
    ) -> int:
        """How many of the encoded tokens are the prompt's OWN. VSF only.

        WHY THE FRONT OF THE SEQUENCE IS THE RIGHT SLICE ON THIS ENGINE:
        ``EmbeddingsProcessor.create_embeddings`` runs every feature tensor
        through ``_compute_right_pad_order`` before the connectors see it -- a
        STABLE descending sort of the binary mask, i.e. "valid tokens first,
        pads after, relative order preserved". The real tokens are therefore at
        the FRONT by construction. 2.3 gets the same guarantee from a re-pack
        INSIDE the connector; on 2.5 it happens one layer up, which is why this
        docstring cites the 2.5 source rather than restating 2.3's.

        WHY VSF NEEDS IT AND NAG DOES NOT: VSF concatenates the negative
        keys/values into ONE shared softmax and NEGATES the negative values. The
        tail of the encoded sequence is not padding -- it is the connector's
        learned register embeddings, real trained data -- so sign-flipping it
        would inject a large, prompt-independent repulsion. NAG combines two
        SEPARATE attention outputs and is unharmed, which is why it keeps the
        full context.

        Fail-loud rather than guess: an absent tokenizer, or a count that does
        not fit the encoded length, means the encode and the count came from
        different places.
        """
        tokenizer = self._tokenizer
        if tokenizer is None:
            raise Ltx25PipelineError(
                "VSF needs the negative prompt's real token count, but no "
                "tokenizer was captured from the text-encoder build. Slicing is "
                "a correctness requirement for VSF (see this method's "
                "docstring), so this fails rather than silently sign-flipping "
                "learned register embeddings."
            )
        pairs = tokenizer.tokenize_with_weights(prompt)["gemma"]
        n_real = int(sum(int(weight) for _token, weight in pairs))
        seq_len = int(min(video_ctx.shape[1], audio_ctx.shape[1]))
        if n_real <= 0 or n_real > seq_len:
            raise Ltx25PipelineError(
                f"the tokenizer reports {n_real} real tokens for a negative "
                f"context of length {seq_len} -- expected 0 < N <= seq_len. "
                "Refusing to guess."
            )
        return n_real


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_geometry(width: int, height: int, num_frames: int) -> None:
    """Reject a geometry the pipeline cannot run (one-stage or two-stage).

    The app validates the same three rules at the API boundary
    (``api/models.py``), so this is the worker-side backstop for a payload that
    reached the engine another way -- and, on the selftest CLI, the only check
    there is. Stated as three separate branches rather than one compound
    condition so the message names exactly what is wrong.
    """
    if width % RESOLUTION_DIVISOR or height % RESOLUTION_DIVISOR:
        raise Ltx25PipelineError(
            f"{width}x{height} is not a multiple of {RESOLUTION_DIVISOR}. The pipeline works on a "
            f"{RESOLUTION_DIVISOR}-pixel grid, so both sides must divide by {RESOLUTION_DIVISOR}."
        )
    if width <= 0 or height <= 0:
        raise Ltx25PipelineError(f"width and height must be positive, got {width}x{height}")
    if num_frames < 1 or (num_frames - 1) % FRAME_GRID:
        raise Ltx25PipelineError(
            f"num_frames={num_frames} is not on the causal VAE's temporal grid; it must be "
            f"{FRAME_GRID}n + 1 (9, 17, 25, ... 121, ...)."
        )


#: Request fields this engine accepts but does not act on, and why. Logged
#: (once per generate, only for the ones actually present) rather than
#: rejected, so a default-valued field in the payload is never a hard error.
#: The app's adapter keeps its own ``IGNORED_FIELDS`` and does not forward
#: those fields in the generate payload, so this list is what the selftest
#: CLI and direct callers meet. Non-default values of the fields this engine
#: refuses become a 422 at the API layer (``REJECT_TABLE`` in
#: ``services/engines/ltx25/adapter.py``); this list is the set that is safe
#: to drop on the floor whatever the value.
IGNORED_FIELDS: dict[str, str] = {
    # ``negative_prompt`` / ``neg_method`` / ``vsf_scale`` are not on this list:
    # the request's negative prompt is encoded alongside the positive one and
    # its cross-attention contribution is real (see
    # :meth:`Ltx25Pipeline.set_nag_job` and ``engine25/neg_prompt25.py``).
    # Listing them would make the worker log "ignored" for the three fields the
    # feature is made of.
    "guidance_scale": "2.5 distilled runs without classifier-free guidance",
    "num_steps": "the distilled schedule has a fixed step count",
    "num_inference_steps": "the distilled schedule has a fixed step count",
    # ``attention_backend`` is not on this list: it is ACTED ON (see
    # :meth:`Ltx25Pipeline.set_acceleration_job`) and echoed back on ``done`` as
    # ``attention_used``, so listing it would make the worker log "ignored" for
    # the one field whose whole point is that it is obeyed.
    "vae_mode": (
        "the LTX 2.5 engine's video VAE is set by the loaded video VAE file, "
        "not by this field"
    ),
}


# ---------------------------------------------------------------------------
# keep_resident: a builder's state dict between jobs
# ---------------------------------------------------------------------------
#
# The TRANSFORMER keeps its weights in its registry between jobs (the load's
# ``cache_weights``). The Gemma 4 text encoder's own registry is built with
# ``cache_weights=False`` (``gguf_gemma4.build_text_encoder_builder``), so its
# state dict (resident size: VERIFICATION_LOG §76) is re-read from the GGUF on
# every single job. This function is the switch for that, and the reason the
# ``keep_resident`` field is acted on.
#
# TWO REGISTRIES, ONE FUNCTION. The EmbeddingsProcessor sits behind the very same
# arrangement -- ``gguf_gemma4.build_embeddings_processor_builder`` also defaults
# to ``cache_weights=False``, so its state dict (resident size: VERIFICATION_LOG
# §92) is re-read job after job
# too -- and gets its own switch (``keep_resident_embeddings``) rather than
# riding on the first one, because the two cost different amounts of RAM and the
# machine that can afford one may not be able to afford both. The only thing that
# differs between them is the KEY: the text encoder's builder has a single path,
# while the EmbeddingsProcessor's spans TWO files (the transformer file leads;
# the text-encoder GGUF supplies the four projection tensors), so its
# ``model_path`` is a tuple. ``as_path_list`` -- the same normalisation
# ``load_state_dict`` runs on the way IN -- is what makes one ``pop`` fit both.
#
# NAME SHARED WITH 2.3, IMPLEMENTATION NOT. 2.3's ``keep_resident`` retains the
# skeletons of every sub-model behind a two-argument call that returns a tuple
# and carries two internal guards (both degrade the request to off when
# main-memory copies would double up). Each of these is one registry holding
# one state dict, with no degradation path at all -- neither 2.5 component
# takes a LoRA and both are loaded with ``assign=True``, so nothing mutates the
# retained tensors in place.
# The CONTRACT is 2.3's verbatim (absent key means off, no end-of-job reset, an
# echo on ``done``); the code behind it is unrelated.


def _swap_keep_resident(registry: Any, builder: Any, enabled: bool, *, label: str) -> int | None:
    """Turn one builder's weight cache on or off. Returns bytes released.

    **Never raises.** It is called from :meth:`Ltx25Pipeline.set_acceleration_job`,
    which sits OUTSIDE the worker's try/finally so that nothing between the arm
    and the reset can throw -- and unlike the knobs that are pure assignments,
    this one is not: the OFF path drops a multi-gigabyte state dict, which is
    I/O-shaped work (frees, and a collector pass). An exception here would skip
    the reset and leak the job's request into the next one on a resident worker,
    so it is logged and swallowed instead. A failed swap costs speed or RAM, never
    correctness: both settings produce the same weights and the same video.

    ``registry.add`` is the ONLY method that reads ``_cache_weights``, so turning
    the flag ON takes effect at the next build with nothing else to do. Turning
    it OFF does NOT: ``get`` never looks at the flag, so an already-cached state
    dict would keep being served (and keep being held) forever. The OFF path
    therefore has to ``pop`` the entry out by hand, with the same key ``add``
    used -- which is why the builder is needed here and not just the registry.
    ``as_path_list`` is what makes that key right for BOTH callers: the text
    encoder's ``model_path`` is one path, the EmbeddingsProcessor's is a tuple of
    two, and the normalisation is exactly what ``load_state_dict`` applies on the
    way in.

    ``label`` names the component in the two log lines and carries its RAM
    estimate with it (the ``label=`` arguments in
    :meth:`Ltx25Pipeline.set_acceleration_job`), so the OFF line reads as the
    estimate next to the bytes actually given back -- a released 0.00 GiB under a
    label promising more is a visible symptom rather than a silent one. Keyword-
    only and without a default: two components share this function, and a caller
    that forgot to say which one would write the other one's name into the log.

    Returns the number of bytes released (0 when nothing was cached), or None if
    the swap did not run.
    """
    if registry is None or builder is None:
        # Before the pipeline finished building, or after :meth:`close`.
        return None
    try:
        registry._cache_weights = enabled
        if enabled:
            logger.info(
                "keep-resident ON: the %s state dict will be retained between jobs "
                "(that much resident RAM; the next job skips its rebuild)",
                label,
            )
            return 0
        state_dict = registry.pop(as_path_list(builder.model_path), builder.model_sd_ops)
        # ``del`` is what frees it: this is the last reference to the state dict
        # once the registry has let go, so the tensors are gone at this line.
        # ``gc.collect()`` is insurance for reference CYCLES only (a released
        # StateDict is not known to participate in any) -- it is not the
        # mechanism.
        # Both run BEFORE the log line so that the line is a statement about
        # memory already given back, not about memory that is about to be.
        size = state_dict.size if state_dict is not None else 0
        del state_dict
        gc.collect()
        logger.info(
            "keep-resident OFF: released %.2f GiB of retained %s weights "
            "(the next job rebuilds them from the weights)",
            size / 2**30, label,
        )
        return size
    except Exception:  # pragma: no cover -- never-raise discipline
        logger.exception(
            "keep-resident swap of the %s to %s failed; continuing",
            label, "on" if enabled else "off",
        )
        return None


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------


class Ltx25Pipeline:
    """One loaded LTX 2.5 model, ready to generate.

    Construction is cheap and does no I/O worth naming: the assets-only
    text-encoder file (no weights) is refreshed if stale, the official pipeline
    object is built -- every one of its component builders is lazy, so no
    checkpoint is opened -- and the two engine25 components are substituted in.
    The time for the whole of it is in the measurement records. Weights arrive
    on the first :meth:`generate`, and every model except the state dicts the
    registries retain (the transformer's, and the text encoder's /
    EmbeddingsProcessor's under ``keep_resident`` / ``keep_resident_embeddings``)
    is freed again before that call returns.
    """

    def __init__(
        self,
        files: ModelFiles,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
        blocks_on_gpu: int = DEFAULT_BLOCKS_ON_GPU,
        te_layers_on_gpu: int = DEFAULT_TE_LAYERS_ON_GPU,
        cache_weights: bool = True,
        deterministic: bool = True,
        progress: ProgressCallback | None = None,
    ) -> None:
        verify()

        missing = files.missing()
        if missing:
            raise FileNotFoundError(
                "LTX 2.5 model files are missing: "
                + ", ".join(f"{name}={getattr(files, name)}" for name in missing)
            )

        self.files = files
        self.device = device or _default_device()
        self.dtype = dtype
        self.blocks_on_gpu = int(blocks_on_gpu)
        self.te_layers_on_gpu = int(te_layers_on_gpu)
        self.cache_weights = bool(cache_weights)
        self.deterministic = bool(deterministic)
        self.progress = progress
        self.vram = _Vram(self.device)
        self.build_report: dict[str, Any] = {}

        # -- per-job acceleration state ---------------------------------------
        # Armed by :meth:`set_acceleration_job` at the worker's entry point and
        # cleared by :meth:`reset_acceleration_job` in its ``finally``; the
        # ``generate`` / ``run_chain`` signatures carry none of the knobs, so a
        # caller that never arms anything (the spike scripts under ``outputs/``,
        # a direct library user) gets every knob un-armed, which is the safe
        # default.
        #
        # The fused and prefetch halves live in different places, exactly as
        # they do in 2.3:
        #
        # * the fused GGUF dequantization kernels have NO state here at all --
        #   it is MODULE globals in ``engine/gguf/dequant_triton``, because the
        #   dequantization call sites are plain functions deep inside the GGUF
        #   loaders with no pipeline handle to reach. This class only forwards
        #   arm/reset and reads the finished job's verdict back out.
        # * block-swap prefetch keeps the request here because the flag has to
        #   be re-applied to the block-swap service on every transformer build,
        #   which is the diffusion stage's job -- so this class holds the request
        #   and the finished job's verdict, and the stage holds the tally.
        # * keep_resident is a THIRD shape again: its state is a flag on a
        #   registry object that lives inside the text-encoder builder, so this
        #   class holds the two handles it needs to reach it (set just after the
        #   builder is constructed, below), the CURRENT setting -- which, unlike
        #   the prefetch and fused requests, SURVIVES the end of the job because
        #   the retained weights are the feature -- and the requested/used pair
        #   the echo is folded from.
        # * keep_resident_embeddings is that THIRD shape a second time, on the
        #   EmbeddingsProcessor's builder (whose registry is likewise built with
        #   ``cache_weights=False``). Five attributes of its own rather than a
        #   branch inside the text encoder's, because the two components are
        #   retained independently: two handles, two settings, two echoes -- and
        #   one mechanism, :func:`_swap_keep_resident`, told apart by a label.
        self._block_swap_prefetch_requested = False
        self._block_swap_prefetch_used = "off"
        self._te_builder: Any = None
        self._te_registry: Any = None
        self._keep_resident_enabled = False
        self._keep_resident_requested = False
        self._keep_resident_used = "off"
        self._ep_builder: Any = None
        self._ep_registry: Any = None
        self._keep_resident_embeddings_enabled = False
        self._keep_resident_embeddings_requested = False
        self._keep_resident_embeddings_used = "off"
        # * SageAttention is a FOURTH shape: the request, the per-call kernel
        #   latch and the finished job's echo all live in ONE object shared with
        #   2.3 (``SageState``), which the diffusion stage's service reads
        #   through a closure on every transformer build. This class owns the
        #   object and its arm/reset; the stage owns the wrapping. Held here
        #   rather than on the stage because the stage is rebuilt-into many
        #   times per job and the kernel latch has to outlive every one of those
        #   builds -- a chain that lost its latch between segments would retry a
        #   kernel already known to be broken, once per segment.
        self._sage = SageState()
        # * the non-CFG negative prompt (NAG / VSF) is a FIFTH shape, and the
        #   only per-job knob that changes what the model COMPUTES rather than
        #   how fast it computes it. Its state is one ``NagState`` -- 2.3's own
        #   class -- read by TWO closures: the prompt encoder's, which fills in
        #   the encoded negative contexts, and the diffusion stage's service,
        #   which patches the 96 text cross-attention forwards on every build.
        #   Held here, like the sage state, because the stage is rebuilt-into
        #   many times per job and the encoded contexts have to outlive every
        #   one of those builds.
        self._nag = NagState()
        # * the held text conditioning (``keep_text_conditioning``, 台帳 §1-299)
        #   is a SIXTH shape: a cache that OUTLIVES the job (that is the
        #   feature), plus a per-job "this job keeps conditioning" mark the
        #   prompt encoder reads through a closure. One bundle per entry -- see
        #   :func:`text_conditioning_bundle`. :meth:`close` leaves it alone.
        self._te_conditioning = RefLatentCache()
        self._te_on = False

        started = time.perf_counter()
        self.vram.reset()

        if self.deterministic:
            previous = enable_deterministic_convolutions()
            logger.info("cuDNN pinned to deterministic convolutions (was %s)", previous)
        self.build_report["deterministic"] = self.deterministic

        # -- the assets-only text encoder the official code reads -------------
        export = assets_export.ensure_assets_only(files.text_encoder, files.text_encoder_assets)
        self.assets_path = str(export.path)
        self.build_report["assets_export"] = export.as_dict()

        # -- the official pipeline --------------------------------------------
        # duration_head_path stays None: the split 2.5 pack has no DurationHead
        # file, so `DurationPredictor.from_checkpoint(None, ...)` returns None
        # and `require_num_frames_source` insists on an explicit num_frames --
        # which ``generate`` always supplies (a required argument). AutoDuration
        # is out of scope.
        model_paths = ModelPaths.from_split(
            transformer_path=files.transformer,
            text_encoder_path=self.assets_path,
            video_vae_path=files.video_vae,
            audio_vae_path=files.audio_vae,
            duration_head_path=None,
        )
        # `loras=[]` is passed explicitly because it is a REQUIRED positional
        # parameter with no default -- and because LoRAs do not go through the
        # official pipeline here: the diffusion stage attaches them per job
        # (``Ltx25DiffusionStage.set_loras``).
        # offload_mode=NONE: the official OffloadMode paths are a *different*
        # streaming implementation (StreamingModelBuilder) that would fight
        # engine25's block-swap window for the same GPU budget.
        #
        # ancestral_detection_skipped: the constructor's `model_version` probe
        # would `safe_open` (memory-map) the transformer file; skipped, and the
        # sampler is set explicitly just below.
        with ancestral_detection_skipped():
            pipeline = DistilledPipeline(
                model_paths=model_paths,
                spatial_upsampler_path=files.spatial_upsampler,
                loras=[],
                device=self.device,
                registry=None,
                offload_mode=OffloadMode.NONE,
            )

        # -- the ancestral sampler --------------------------------------------
        # Not detected (the probe was skipped above); set here, then asserted,
        # because a silent downgrade to deterministic Euler is a different
        # generation and would be invisible in the output.
        detected = None
        pipeline.use_ancestral_sampler = True
        if not pipeline.use_ancestral_sampler:  # pragma: no cover -- property-shadowing guard
            raise Ltx25PipelineError(
                "use_ancestral_sampler did not stick after assignment; DistilledPipeline turned it "
                "into a read-only property and engine25 can no longer select the 2.5 sampler."
            )
        logger.info(
            "use_ancestral_sampler: forced True (sampler=%s). The official model_version "
            "probe is skipped (it would memory-map the transformer file); an LTX 2.5 "
            "checkpoint always takes the ancestral sampler.",
            SAMPLER_NAME,
        )
        self.build_report["use_ancestral_sampler"] = {"detected": detected, "forced": True}

        # -- substitution 1: the diffusion stage -------------------------------
        # The transformer file's extension picks the loader: a quantized (fp8 /
        # int8) safetensors or the GGUF. Same arguments
        # either way.
        from_file = (
            Ltx25ProgressStage.from_safetensors
            if Path(files.transformer).suffix.lower() == ".safetensors"
            else Ltx25ProgressStage.from_gguf
        )
        stage = from_file(
            files.transformer,
            device=self.device,
            dtype=self.dtype,
            blocks_on_gpu=self.blocks_on_gpu,
            cache_weights=self.cache_weights,
        )
        stage.vram = self.vram
        pipeline.stage = stage
        self.stage = stage
        # Attached AFTER construction rather than passed to the factory
        # (``from_gguf`` / ``from_safetensors``): the
        # service needs a handle on the per-job ``SageState`` this class owns,
        # and the state has to be reachable through a CLOSURE (not captured by
        # value) so one long-lived service always sees the CURRENT job -- the
        # same ``lambda: self._sage`` the 2.3 pipeline uses. Post-construction
        # assignment is safe on this stage: ``with_*`` clones it with
        # ``copy.copy`` (the attribute rides along), chain25 drives this very
        # instance, and a stage built any other way simply has ``None`` there.
        stage._sage_service = SageAttentionService(lambda: self._sage)
        # Same post-construction attachment, same closure, same reason: one
        # long-lived service that always sees the CURRENT job's request. The
        # stage strips and re-installs on every transformer build (see
        # ``Ltx25DiffusionStage._ensure_neg_installed``), which is what a reused
        # model shell requires.
        stage._neg_service = NegPromptService(lambda: self._nag)

        # -- substitution 2: the prompt encoder --------------------------------
        # The transformer file (GGUF or quantized safetensors) leads the EmbeddingsProcessor's path list: the
        # official configurator reads `config.transformer` and
        # `gemma_source_checkpoint` from path[0], and only the four
        # `text_embedding_projection.*` tensors come from the TE side.
        text_encoder_builder = build_text_encoder_builder(
            files.text_encoder,
            device=self.device,
            assets_path=self.assets_path,
            layers_on_gpu=self.te_layers_on_gpu,
        )
        # The two handles ``keep_resident`` needs, taken HERE rather than fished
        # out of ``self.prompt_encoder`` later: the builder's private registry is
        # created inside the factory above (``cache_weights=False``, which is the
        # OFF this class starts in), the builder is its only user, and the pair
        # is what ``_swap_keep_resident`` keys the state dict with. Both are
        # dropped in :meth:`close` -- see the note there.
        self._te_builder = text_encoder_builder
        self._te_registry = text_encoder_builder.registry
        embeddings_builder = _GpuPlacedBuilder(
            build_embeddings_processor_builder(
                files.text_encoder,
                files.transformer,
                assets_path=self.assets_path,
            )
        )
        # The same two handles for the second registry, and kept as the WRAPPER
        # rather than the builder inside it: ``_GpuPlacedBuilder.__getattr__``
        # forwards ``registry`` / ``model_path`` / ``model_sd_ops``, so unwrapping
        # would buy nothing and would hide the fact that the placement wrapper is
        # on the keep-resident path too. ``model_path`` here is the TWO-file tuple
        # this builder spans, which is what ``_swap_keep_resident`` normalises
        # through ``as_path_list``. Both are dropped in :meth:`close`.
        self._ep_builder = embeddings_builder
        self._ep_registry = embeddings_builder.registry
        prompt_encoder = Ltx25PromptEncoder(
            model_paths,
            self.dtype,
            self.device,
            text_encoder_builder=text_encoder_builder,
            embeddings_processor_builder=embeddings_builder,
            # The other half of the negative-prompt wiring: the encoder fills the
            # state the stage's service reads. Passed as a closure for the same
            # reason the service gets one -- this object outlives every job.
            neg_state_provider=lambda: self._nag,
            # The held conditioning, by the same closure and for the same
            # reason: only while the CURRENT job keeps it, None otherwise.
            te_cache_provider=lambda: self._te_conditioning if self._te_on else None,
        )
        prompt_encoder.vram = self.vram
        pipeline.prompt_encoder = prompt_encoder
        self.prompt_encoder = prompt_encoder

        # -- addition: the audio ENCODER's lifecycle block ---------------------
        # ``DistilledPipeline`` has an image conditioner (video encoder) and an
        # audio DECODER, but no audio encoder: nothing in a plain generation ever
        # turns a waveform into a latent. V2V and A2V both do, so the chain needs
        # the block the official A2V pipeline uses -- same class, same arguments
        # ``DistilledPipeline`` would have passed (``registry=None`` gives it the
        # private ``cache_models=True, cache_weights=False`` registry the other
        # conditioners get).
        #
        # Constructed unconditionally and eagerly, with no lazy wrapper: the
        # constructor only builds a ``Builder``, opens no file and touches no
        # GPU (``ltxcore_compat.verify`` pins that signature). The encoder
        # itself is built and freed inside ``audio_conditioner(fn)``, so a chain
        # with neither a source video nor a source audio never loads it -- which
        # is what a lazy mechanism would have bought, for the price of a
        # mechanism.
        self.audio_conditioner = AudioConditioner(
            files.audio_vae, self.dtype, self.device, registry=None
        )

        self.pipeline = pipeline
        self.vram.record("00_pipeline_build", time.perf_counter() - started)
        self.build_report["device"] = str(self.device)
        self.build_report["blocks_on_gpu"] = self.blocks_on_gpu
        self.build_report["te_layers_on_gpu"] = self.te_layers_on_gpu
        self.build_report["cache_weights"] = self.cache_weights
        self.build_report["sampler"] = SAMPLER_NAME
        # Which VAE decoder this checkpoint builds -- "diff" (the
        # DiT-based diffusion decoder) or "conv" (the plain convolutional one).
        # ``VideoDecoder.__init__`` calls the same function on the same path to
        # pick its own internals, but does not keep the answer anywhere reachable
        # afterwards. It is a load-time fact of the checkpoint, not a per-job
        # decision, so it is read once here and stored as an attribute -- not
        # recomputed as a method on every job.
        self.video_vae_kind = "diff" if is_diffusion_video_vae(self.files.video_vae) else "conv"
        self.build_report["video_vae_kind"] = self.video_vae_kind
        self.build_report["stage_1_steps"] = int(DISTILLED_SIGMAS.numel()) - 1
        self.build_report["stage_2_steps"] = int(STAGE_2_DISTILLED_SIGMAS.numel()) - 1
        if self.device.type == "cuda":
            props = torch.cuda.get_device_properties(self.device)
            self.build_report["gpu"] = {"name": props.name, "total_gib": round(props.total_memory / 2**30, 2)}
        logger.info(
            "LTX 2.5 pipeline ready on %s (sampler=%s, %d + %d steps, blocks_on_gpu=%d)",
            self.device, SAMPLER_NAME,
            self.build_report["stage_1_steps"], self.build_report["stage_2_steps"], self.blocks_on_gpu,
        )

    # -- generation ----------------------------------------------------------

    @property
    def sampler(self) -> str:
        return SAMPLER_NAME

    # -- acceleration knobs (per job) ----------------------------------------

    def set_acceleration_job(
        self,
        *,
        block_swap_prefetch: bool,
        fused_gguf_dequant_kernel: bool,
        keep_resident: bool,
        keep_resident_embeddings: bool,
        attention_backend: str,
    ) -> None:
        """Arm this job's five acceleration knobs.

        Called by the worker BEFORE the try block that runs the job, and paired
        with :meth:`reset_acceleration_job` in that block's ``finally``. The
        first two are per-JOB state on a resident worker process, so an arm
        without a matching reset would leak one job's request into the next one.

        ``keep_resident`` is an ASYMMETRIC one and deliberately so: the reset
        does not turn it off, because the retained text-encoder weights (their
        measured size is in VERIFICATION_LOG §76)
        ARE the feature -- they have to outlive the job that asked for them or
        there is nothing for the next job to hit. What the reset does is freeze
        the echo. The setting therefore changes only here, and only when the new
        request differs from what is already in force (2.3's rule verbatim: a
        job that does not send the key is asking for the weights to be RELEASED,
        which is why a missing key is a real instruction and not a no-op).

        ``keep_resident_embeddings`` IS THE SECOND ASYMMETRIC KNOB, and the same
        one: same never-raise swap, same no-op guard, same "a missing key means
        release", pointed at the EmbeddingsProcessor's registry (measured in
        VERIFICATION_LOG §92) rather
        than the text encoder's. Two switches rather than one because the two
        retentions cost different amounts of RAM and are worth buying separately
        -- a machine that can hold one may not be able to hold both. They are
        independent in every direction: either order, either combination, and
        neither one's swap can disturb the other's registry.

        The ordering constraint is on the fused half and it is not negotiable:
        the flag has to be armed **before the transformer is built**, because the
        build is where the GGUF weights are dequantized. Arming it after
        ``generate`` had started would leave the whole first build on the eager
        path and only catch a later rebuild. Same argument in 2.3
        (``engine/pipeline/fast_video_pipeline.py``'s entry points), for the same
        reason; ``set_job`` itself only assigns module globals -- no import, no
        CUDA -- so THAT half cannot fail, and the call ORDER is what makes the
        arrangement safe rather than any exception handling.

        The prefetch half has the SAME ordering constraint, for the same reason:
        the block-swap service reads its flag inside ``install()``, and install
        happens during the build. Handing it to the stage is likewise nothing but
        assignments -- the resources are created later, by the build -- so it
        cannot fail either.

        **The two keep-resident halves CAN**, which is the one place this method
        departs from "it is all assignments". Switching either off pops a
        multi-gigabyte state dict out of a registry and drops it: real work, not
        an assignment. :func:`_swap_keep_resident` is therefore never-raise (it
        logs and swallows), which restores the property the arm/reset pairing
        outside this class depends on -- **this method still cannot fail** --
        without pretending that what it does is trivial. Their ordering
        constraint runs the same direction as the other two, for a smaller
        reason: the swaps happen before the prompt encode builds either
        component, so a job that asked for a release runs on the freed footprint
        instead of paying for it only at the end.

        ``attention_backend`` ("sdpa" / "sage") has NO DEFAULT on purpose: every
        caller states its choice, so a new entry point cannot silently inherit
        one. Its ordering constraint is the strictest of the five -- the wrappers
        are installed during the transformer build, and ``install()`` reads
        ``state.requested`` at that moment, so an arm after the build would
        produce a job that asked for sage and ran entirely on SDPA while
        reporting "sage". Like the two flag knobs it cannot fail:
        ``SageState.set_backend`` degrades an unrecognised value to "sdpa"
        rather than raising, because the fail-loud gate for unknown values
        belongs at the protocol edge (``engine25.worker._resolve_attention``),
        where refusing the job is still possible; raising HERE would skip the
        matching reset and leak the request into the next job.
        """
        # FIRST, and before anything that could conceivably fail: everything
        # below this line is an assignment or a never-raise call, and the sage
        # request is the one whose arm/reset pairing spans the whole job.
        self._sage.set_backend(attention_backend)
        self._block_swap_prefetch_requested = bool(block_swap_prefetch)
        stage = getattr(self, "stage", None)
        if stage is not None:
            stage.set_block_swap_prefetch(self._block_swap_prefetch_requested)
        dequant_triton.set_job(bool(fused_gguf_dequant_kernel))

        keep_resident = bool(keep_resident)
        self._keep_resident_requested = keep_resident
        # The no-op guard is what makes this cheap to call on every job: the
        # common case is a run of identical requests, and re-arming the setting
        # that is already in force must NOT pop (and so destroy) the cache the
        # last job just filled. Only a CHANGE touches the registry.
        if keep_resident != self._keep_resident_enabled:
            _swap_keep_resident(
                self._te_registry, self._te_builder, keep_resident,
                label="text encoder (~7.7 GiB)",
            )
            self._keep_resident_enabled = keep_resident

        keep_resident_embeddings = bool(keep_resident_embeddings)
        self._keep_resident_embeddings_requested = keep_resident_embeddings
        # The second registry, guarded the same way and for the same reason. The
        # two guards are separate because the two settings are: a job that turns
        # one on and leaves the other alone must not pop the cache the other one
        # is holding.
        if keep_resident_embeddings != self._keep_resident_embeddings_enabled:
            _swap_keep_resident(
                self._ep_registry, self._ep_builder, keep_resident_embeddings,
                label="embeddings processor (~4.6 GiB)",
            )
            self._keep_resident_embeddings_enabled = keep_resident_embeddings

    def set_nag_job(self, nag: "NagParams | VsfParams | None") -> None:
        """Arm (or clear, with ``None``) this job's non-CFG negative prompt.

        ONE ASSIGNMENT, and deliberately a SEPARATE method from
        :meth:`set_acceleration_job` rather than one more argument to it. The
        acceleration knobs' contract is "these knobs do not change the output"
        (``attention_backend`` is the acknowledged exception, as the module
        docstring says); a negative prompt changes it on purpose, and folding
        the two together would make one docstring have to say both things.

        CALLED ON EVERY JOB, ``None`` INCLUDED. That is what gives stale-clear
        semantics on a resident worker: ``NagState.set_params`` drops any
        previously encoded contexts along with the params, so a NAG job followed
        by a plain one cannot leak the prior negative prompt -- and a caller
        that armed params but never encoded them hits ``install``'s
        "requested but not ready" ``RuntimeError`` instead of silently reusing a
        stale encoding.

        THE ORDERING CONSTRAINT is the strictest in this class, and it is the
        reason this sits OUTSIDE the worker's try block like the acceleration
        arm does: the negative prompt has to be encoded during the prompt
        encode, which happens before the first transformer build, and the
        service reads ``state.requested`` at build time. Arming after
        ``generate`` had started would produce a job that asked for a negative
        prompt, ran without one, and said nothing.

        **This method cannot fail** -- it is a single attribute write through
        ``NagState.set_params`` -- which is what keeps the arm/reset pairing
        outside this class safe. The fail-loud gate for an unknown METHOD name
        lives at the protocol edge (``engine25.worker._resolve_nag``), where
        refusing the job is still possible.
        """
        self._nag.set_params(nag)

    def reset_nag_job(self) -> None:
        """End-of-job counterpart: drop the request and the encoded contexts.

        **Never raises** (three attribute writes inside ``NagState.reset``), for
        the same reason :meth:`reset_acceleration_job` must not: it runs in the
        worker's ``finally``, where an exception would replace the job's real
        error with this one.

        SYMMETRIC, unlike ``keep_resident``: nothing here is worth keeping. The
        encoded contexts are two tensors sized to ONE job's negative prompt, and
        holding them past the job would both leak VRAM on a resident worker and
        risk the next job's build finding a populated state it never asked for.
        """
        self._nag.reset()

    def set_text_conditioning_job(self, on: bool, prompts: Sequence[str]) -> None:
        """Start this job's held text conditioning (``keep_text_conditioning``, 台帳 §1-299).

        Called AFTER :meth:`set_nag_job` -- the bundle ends with the job's
        negative prompt when it has one -- with the strings the job hands the
        prompt encoder, in the order it hands them. OFF: everything held is
        dropped and the encoder runs the official encode untouched. ON: every
        bundle but this job's is dropped, and the encoder looks this one up.
        A ``prompts`` that disagrees with what the encoder is actually handed
        only costs the hit (the lookup is keyed by what was handed), never a
        wrong value. Paired with :meth:`end_text_conditioning_job`.
        """
        self._te_on = False
        self.prompt_encoder.te_cache_report = None
        if not on:
            self._te_conditioning.begin(set())
            return
        params = self._nag.params
        negative = None if params is None else params.negative_prompt
        self._te_conditioning.begin({text_conditioning_bundle(prompts, negative)})
        self._te_on = True

    def end_text_conditioning_job(self, ok: bool) -> None:
        """End of the job: a job that ended well keeps only what it used, a failed
        one drops what it put (``RefLatentCache.end``); the ON mark always goes.

        **Never raises**: it runs in the worker's ``finally``."""
        try:
            self._te_conditioning.end(bool(ok))
        except Exception:  # pragma: no cover -- never-raise discipline
            logger.exception("text conditioning cache end failed; continuing")
        finally:
            self._te_on = False

    def text_conditioning_report(self) -> dict | None:
        """The last job's ``{"te_cache", "conditioning_sha256"}`` when it kept
        conditioning (and encoded), else None. Read after the job's end."""
        return self.prompt_encoder.te_cache_report

    def reset_acceleration_job(self) -> None:
        """End-of-job counterpart: freeze the verdicts and disarm.

        **This method never raises.** It runs in the worker's ``finally``, so an
        exception here would replace the job's real error with this one -- and on
        a failed job it is precisely the paths that already went wrong that this
        has to clean up. The two halves therefore get their own try/except: a
        failure to tear down prefetch must not leave the fused kernels armed for
        the next job, and vice versa.

        ``self.stage is None`` (after :meth:`close`, or before the pipeline
        finished building) takes its own branch inside the prefetch handler
        rather than raising: a reset arriving after the pipeline was closed is
        a shutdown race, not a bug worth failing on.

        The keep-resident third is DELIBERATELY ASYMMETRIC and needs no handler
        of its own, because it undoes nothing: the four plain lines below freeze
        the two echoes and clear the two requests, and the retained weights stay
        exactly where they are. Releasing them here would destroy the feature --
        the point of keep-resident is that the NEXT job finds them still there --
        and the release instead happens at the next :meth:`set_acceleration_job`
        that asks for it. Nothing here can raise, so the never-raise contract
        above is untouched. The embeddings pair is written out beside the text
        encoder's rather than folded into a loop: two lines each, and a loop over
        two attribute names would be harder to read than the thing it replaced.

        A job that failed BEFORE the text encoder (or the EmbeddingsProcessor)
        was ever built still echoes "on" if it asked for it (the request is what
        the echo reports, exactly as in 2.3) -- but a failed job emits no ``done``
        at all, so that echo never leaves the process.

        The sage third is the one that has to run FIRST, before anything that
        could raise or return early: ``SageState.reset`` snapshots
        ``attention_used`` and only then clears the request, so it is both the
        leak guard for the next job and the ONLY record of what the finished job
        ran on. It cannot raise (four attribute writes), which is why it needs
        no handler of its own.
        """
        self._sage.reset()
        self._keep_resident_used = "on" if self._keep_resident_requested else "off"
        self._keep_resident_requested = False
        self._keep_resident_embeddings_used = (
            "on" if self._keep_resident_embeddings_requested else "off"
        )
        self._keep_resident_embeddings_requested = False
        try:
            # Verdict FIRST, teardown second: the tally the verdict reads is
            # per-job state on the stage, and disarming clears it.
            stage = getattr(self, "stage", None)
            if stage is None:
                # After :meth:`close`, or before the pipeline finished building.
                # A job that asked for prefetching and never reached a build got
                # a degradation, not a clean "off" -- 2.3's rule verbatim
                # (``engine/pipeline/fast_video_pipeline.py``).
                self._block_swap_prefetch_used = (
                    "on->off" if self._block_swap_prefetch_requested else "off"
                )
            else:
                self._block_swap_prefetch_used = stage.block_swap_prefetch_verdict()
                # The job owns the arenas, the CPU masters and the events;
                # releasing them here rather than at the next build is what keeps
                # the finished transformer from being pinned alive between jobs.
                stage.teardown_block_swap_prefetch()
                stage.set_block_swap_prefetch(False)
        except Exception:  # pragma: no cover -- never-raise discipline
            logger.exception("block-swap prefetch reset failed; continuing")
        finally:
            self._block_swap_prefetch_requested = False
        try:
            # The verdict ("off" / "on" / "on->off") is computed INSIDE
            # ``reset_job`` from the request, the exception latch and the number
            # of tensors actually dequantized on Triton -- a job that asked for
            # the kernels but dequantized nothing eligible is a degradation, same
            # as a latch. Which is why the verdict has to be read AFTER this.
            dequant_triton.reset_job()
        except Exception:  # pragma: no cover -- never-raise discipline
            logger.exception("fused GGUF dequant reset failed; continuing")

    def block_swap_prefetch_used(self) -> str:
        """What the last finished job's block swap actually did: "off", "on", or
        "on->off" (asked for, but degraded to the synchronous path).

        Like :meth:`fused_gguf_dequant_kernel_used`, this is the snapshot taken
        by :meth:`reset_acceleration_job` -- folded there from the diffusion
        stage's per-build tally, because a job builds the transformer many times
        and "on" has to mean every one of those builds ran accelerated.
        """
        return self._block_swap_prefetch_used

    def fused_gguf_dequant_kernel_used(self) -> str:
        """What the last finished job's GGUF dequantization actually did: "off",
        "on", or "on->off" (asked for, but fell back to the eager PyTorch path).

        This is the snapshot taken by :meth:`reset_acceleration_job`, not live
        state, so it is only meaningful after a job has finished.
        """
        return dequant_triton.last_used()

    def keep_resident_used(self) -> str:
        """What the last finished job's text-encoder residency actually did:
        "off" or "on".

        The echo CONTRACT is 2.3's three-valued one ("off" / "on" / "on->off"),
        and the app relays whatever arrives; this engine simply has no third
        value to emit. 2.3's "on->off" is its automatic degradation (the
        auto-off guards in ``engine.worker._resolve_keep_resident``), and none
        of those mechanisms exist here: 2.5's text encoder takes no LoRA
        and is loaded with ``assign=True``, so there is nothing that could force
        a retained state dict to be dropped mid-job. The value is the REQUEST,
        frozen at :meth:`reset_acceleration_job`, because with no degradation
        path the request is also the outcome.
        """
        return self._keep_resident_used

    def keep_resident_embeddings_used(self) -> str:
        """What the last finished job's EmbeddingsProcessor residency actually
        did: "off" or "on".

        The same two-of-three story as :meth:`keep_resident_used` above, for the
        same reason: the echo CONTRACT is 2.3's three-valued one ("off" / "on" /
        "on->off"), and this engine has no third value to emit because it has no
        degradation path -- the EmbeddingsProcessor takes no LoRA either, and is
        loaded onto a shell the same way. The value is the REQUEST, frozen at
        :meth:`reset_acceleration_job`.
        """
        return self._keep_resident_embeddings_used

    def attention_used(self) -> str:
        """What the last finished job's attention actually ran on: "sdpa",
        "sage", or "sage->sdpa" (sage was requested, but a kernel call raised
        and latched the rest of the job onto SDPA).

        Read by the worker AFTER the job returns, which is why it reports the
        snapshot ``SageState.reset()`` took rather than the live state --
        :meth:`reset_acceleration_job` has already cleared that. Same name, same
        three values and the same read-after-reset discipline as 2.3's
        ``LTXFastVideoPipeline.attention_used``, so the app relays one field from
        one code path per engine.

        Unlike :meth:`keep_resident_used` above, this engine really can emit all
        three values: the degradation here is the sage kernel raising mid-job,
        which is a property of the kernel and the tensors rather than of either
        engine's plumbing.
        """
        return self._sage.last_attention_used

    def generate(  # noqa: PLR0913
        self,
        *,
        prompt: str,
        seed: int,
        width: int,
        height: int,
        num_frames: int,
        frame_rate: float,
        output_path: str,
        images: Sequence[ImageConditioningInput] = (),
        tiling_config: TilingConfig | AutoTiling | None = AUTO_TILING,
        ic_loras: Sequence[tuple] | None = None,
        ic_reference: tuple[str, float] | None = None,
        ic_attention_strength: float = 1.0,
        ignored: dict[str, Any] | None = None,
    ) -> GenerationResult:
        """Run one two-stage generation and write ``output_path`` as an mp4.

        ``images`` empty -> T2V; one or more entries -> I2V (the official image
        conditioner re-compresses each at the CRF the checkpoint declares and
        encodes it into the stage-1 and stage-2 latents).

        ``ic_loras`` is the job's adapters as ``(path, strength[, audio_strength])``
        -- Style LoRAs and IC-LoRAs alike, since nothing about the attach
        distinguishes them. It is passed on EVERY call, including as ``None``,
        because that is what clears the previous job's adapters (see
        ``Ltx25DiffusionStage.set_loras``).

        ``ic_reference`` is the IC-LoRA's reference video as ``(path, strength)``.
        It requires ``ic_loras``: the reference's spatial downscale factor lives
        in the LoRA's own metadata and nowhere else. The reference is appended to
        STAGE 1 only. ``ic_attention_strength`` (0..1, default 1.0) relaxes how
        strongly the reference tokens drive self-attention; at 1.0 no wrapper is
        applied at all.

        ``ignored`` is the subset of the request this engine drops; it is logged
        here so a job's log names every knob that had no effect, rather than
        leaving the caller to infer it from the absence of a difference.
        """
        validate_geometry(width, height, num_frames)
        _log_ignored(ignored)

        images = list(images)
        encode_fps = int(round(frame_rate))
        if encode_fps < 1:
            raise Ltx25PipelineError(f"frame_rate={frame_rate} rounds to {encode_fps} fps")

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        lora_entries = list(ic_loras or [])
        # The downscale factor is resolved BEFORE any model is built: it is a
        # header read, and getting "this LoRA declares no reference factor" as a
        # failure two minutes into a job would be a poor trade.
        reference_factor = resolve_reference_downscale_factor(lora_entries, ic_reference)

        logger.info(
            "generate %dx%d / %d frames @ %.3f fps (encode %d fps) seed=%d images=%d "
            "loras=%d reference=%s -> %s",
            width, height, num_frames, frame_rate, encode_fps, seed, len(images),
            len(lora_entries),
            "no" if ic_reference is None
            else f"{Path(ic_reference[0]).name} strength={ic_reference[1]:.3f} "
                 f"factor={reference_factor} attn={float(ic_attention_strength):.3f}",
            out,
        )

        # set_loras BEFORE begin_job, and unconditionally: begin_job releases the
        # PREVIOUS job's attachment, and a job that asks for no adapter must clear
        # rather than inherit one.
        self.stage.set_loras(lora_entries)
        self.stage.begin_job()
        self.stage.progress = self.progress
        self.prompt_encoder.progress = self.progress
        self.vram.phases.clear()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        # The reference patch receives only images/height/width/video_encoder/
        # dtype/device/color_space, so the tiling config the factor-1 encode needs
        # has to be resolved here and closed over. Same call the pipeline makes
        # internally (distilled.py) -- FULL resolution and the whole frame count,
        # because it is the DECODE's chunking, reused.
        resolved_reference_tiling = None
        if ic_reference is not None:
            resolved_reference_tiling = ensure_tiling_config(
                tiling_config,
                scale_factors=tiling_scale_factors_for_vae(self.pipeline.video_decoder.checkpoint_path),
                video_shape=VideoPixelShape(1, num_frames, height, width, frame_rate),
                vae_checkpoint_path=self.pipeline.video_decoder.checkpoint_path,
                diffvae_optimization=self.pipeline.video_decoder.diffvae_optimization,
                device=self.device,
            )

        started = time.perf_counter()
        with torch.no_grad(), reference_patch(
            ic_reference=ic_reference,
            factor=reference_factor,
            attention_strength=float(ic_attention_strength),
            full_height=height,
            num_frames=num_frames,
            tiling_config=resolved_reference_tiling,
            vram=self.vram,
        ) as reference_receipts:
            video, audio, resolved_frames, resolved_tiling = self.pipeline(
                prompt=prompt,
                seed=seed,
                height=height,
                width=width,
                # float on purpose (see "fps rounding" in the module docstring):
                # every latent grid and RoPE position downstream is built from
                # this value.
                frame_rate=frame_rate,
                images=images,
                num_frames=num_frames,
                tiling_config=tiling_config,
                stage_1_sigmas=DISTILLED_SIGMAS,
                stage_2_sigmas=STAGE_2_DISTILLED_SIGMAS,
            )

            chunks = get_video_chunks_number(resolved_frames, resolved_tiling)
            self.vram.reset()
            encode_started = time.perf_counter()
            encode_video(
                video=self._with_decode_progress(video, chunks),
                fps=encode_fps,
                audio=audio,
                output_path=str(out),
                video_chunks_number=chunks,
            )
            self.vram.record("30_decode_encode", time.perf_counter() - encode_started)
        if reference_receipts:
            logger.info("IC-LoRA reference receipts: %s", reference_receipts)

        seconds = time.perf_counter() - started

        if not out.is_file() or out.stat().st_size <= 0:
            raise Ltx25PipelineError(f"the pipeline produced no/empty output: {out}")

        # The transformer's retained state dict survives on purpose
        # (cache_weights); everything else this job allocated does not. The
        # explicit gc pass is needed because the block-swap closures form
        # reference cycles that plain refcounting cannot reclaim.
        del video, audio
        gc.collect()
        cleanup_memory()

        # The job's RESTING footprint: host RSS after the collector has run and
        # before anything of the next job is built. It is a marker, not an
        # interval -- nothing is being timed, so the seconds are 0.0 and the
        # entry exists purely for its ``rss_gib``. Recorded here rather than
        # after ``GenerationResult`` so it lands in ``phases`` and travels on
        # the ``done`` event with the rest.
        self.vram.record("40_job_end", 0.0)

        result = GenerationResult(
            output_path=str(out),
            seed=seed,
            width=width,
            height=height,
            num_frames=resolved_frames,
            frame_rate=frame_rate,
            encode_fps=encode_fps,
            num_images=len(images),
            size_bytes=out.stat().st_size,
            seconds=seconds,
            phases=dict(self.vram.phases),
            video_chunks=chunks,
            tiling=None if resolved_tiling is None else repr(resolved_tiling),
            **_peaks(self.vram, self.device),
        )
        logger.info(
            "GENERATED_OK %.1fs peak_allocated=%sGiB peak_reserved=%sGiB rss_peak=%sGiB -> %s",
            result.seconds, result.peak_allocated_gib, result.peak_reserved_gib,
            result.rss_peak_gib, result.output_path,
        )
        return result

    def _with_decode_progress(self, video: Iterator[torch.Tensor], chunks: int) -> Iterator[torch.Tensor]:
        """Report VAE-decode progress as the encoder pulls chunks off the iterator.

        The decode is lazy -- ``VideoDecoder.__call__`` returns a generator and
        the model is only freed once it is exhausted -- so counting here is
        counting the decode itself, not a re-walk of finished work.
        """
        if self.progress is None:
            return video

        def counted() -> Iterator[torch.Tensor]:
            done = 0
            for chunk in video:
                yield chunk
                done += 1
                assert self.progress is not None
                self.progress(STAGE_DECODE, done - 1, max(1, chunks))

        return counted()

    # -- teardown ------------------------------------------------------------

    def close(self) -> None:
        """Drop the retained weights and free the CUDA cache. Idempotent."""
        self.pipeline = None  # type: ignore[assignment]
        self.stage = None  # type: ignore[assignment]
        self.prompt_encoder = None  # type: ignore[assignment]
        # The keep-resident handles have to go too, or a close() taken while the
        # feature was ON would leave the retained text-encoder weights (measured
        # size: Docs/VERIFICATION_LOG.md §76) alive for as long as this object
        # is: the three lines above drop every path to the builder EXCEPT these,
        # and the registry holds the state dict directly. Dropping the handles
        # is enough -- no pop is needed and none is wanted, because the
        # collector below frees the registry itself. Setting the flag back to
        # False keeps the state honest if the object is somehow reused.
        self._te_builder = None
        self._te_registry = None
        self._keep_resident_enabled = False
        # The EmbeddingsProcessor's pair goes with them, for symmetry rather than
        # for leak prevention: this worker calls ``sys.exit(0)`` right after
        # ``close()``, so the process takes the retained weights with it either
        # way. Leaving one component's handles behind while dropping the other's
        # would be the kind of asymmetry a later reader has to stop and explain.
        self._ep_builder = None
        self._ep_registry = None
        self._keep_resident_embeddings_enabled = False
        # The negative prompt's encoded contexts are two live tensors on the
        # GPU. Nothing above reaches them -- the state is owned by this object,
        # not by the stage or the encoder -- so the collector below would keep
        # them alive for as long as this object is. Never raises, so it is safe
        # in a teardown that is otherwise best-effort.
        self.reset_nag_job()
        gc.collect()
        try:
            cleanup_memory()
        except Exception:  # pragma: no cover -- teardown is best effort
            pass


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _default_device() -> torch.device:
    if not torch.cuda.is_available():
        raise Ltx25PipelineError(
            "no CUDA device is available. The LTX 2.5 engine has no CPU path: "
            "a 22B transformer would not finish on the CPU."
        )
    return torch.device("cuda", torch.cuda.current_device())


def _log_ignored(ignored: dict[str, Any] | None) -> None:
    """Name every field this job carried that the engine did not act on."""
    if not ignored:
        return
    for name, value in sorted(ignored.items()):
        reason = IGNORED_FIELDS.get(name, "not read by the LTX 2.5 engine")
        logger.info("ignoring %s=%r -- %s", name, value, reason)


def _peaks(vram: _Vram, device: torch.device) -> dict[str, float | None]:
    """Highest per-phase peaks of a finished job.

    Per-phase maxima rather than a single global reading: the phases are reset
    around each other precisely so a transformer build and an aggregate
    projection of very different sizes can be told apart, and a global peak
    would report only the larger and hide which phase owns it.
    """
    rss_values = [entry.get("rss_gib") or 0.0 for entry in vram.phases.values()]
    rss_now = _rss_bytes()
    if rss_now is not None:
        rss_values.append(rss_now / 2**30)
    out: dict[str, float | None] = {
        "rss_peak_gib": round(max(rss_values), 2) if rss_values else None,
        "peak_allocated_gib": None,
        "peak_reserved_gib": None,
    }
    if device.type == "cuda" and vram.phases:
        out["peak_allocated_gib"] = max(
            entry.get("peak_allocated_gib", 0.0) for entry in vram.phases.values()
        )
        out["peak_reserved_gib"] = max(
            entry.get("peak_reserved_gib", 0.0) for entry in vram.phases.values()
        )
    return out


def image_conditionings(entries: Sequence[dict]) -> list[ImageConditioningInput]:
    """Turn the worker payload's ``images`` list into official conditioning inputs.

    ``crf`` is left unset (None) unless the caller names it: the official
    ``ImageConditioner.resolve_crf`` then fills in the value THIS checkpoint was
    trained against, which is a per-generation property and not something the
    app should be guessing.
    """
    conditionings = []
    for entry in entries:
        path = str(entry["path"])
        if not Path(path).is_file():
            raise FileNotFoundError(f"conditioning image not found: {path}")
        crf = entry.get("crf")
        conditionings.append(
            ImageConditioningInput(
                path=path,
                frame_idx=int(entry.get("frame_idx", 0)),
                strength=float(entry.get("strength", 1.0)),
                crf=None if crf is None else int(crf),
            )
        )
    return conditionings
