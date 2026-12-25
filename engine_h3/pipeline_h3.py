"""MiniMax H3 T2V / I2V / A2V pipeline: encode -> denoise -> decode, one stage at a time.

Ported in part from DiffSynth-Studio (Apache-2.0), commit 4e34969:
  diffsynth/pipelines/minimax_h3_audio_video.py
    (the noise initializer 245-250, the two-schedule loop 184-198, the per-row
     timesteps and their ``unique`` index 1011-1021)
Copyright (c) the DiffSynth-Studio authors. Licensed under the Apache License,
Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). Changes: T2V, the
keyframe I2V and A2V (the per-row mask is engine_h3/denoise_mask.py, not DiffSynth's) (the condition rows: KeyframeEncoder 440-467, the
packed layout 651-709, the per-row timesteps 1019); no CFG (H3 is guidance-distilled: one forward per step); no padding rows; the
noise is drawn in float32 from one CPU generator (video, then audio); the
model's output is used in its own direction (x0 = x + sigma v, no negation);
every stage builds its model on meta, reads its weights from the file, and
frees it (or, under ``keep_resident``, parks it on the CPU) before the next
stage starts, so the stages' peaks do not stack.

Stages (``progress`` names are the app's shared vocabulary):

1. ``encode``: the Qwen3-VL text tower (:class:`H3TextEncoder`), built on
   meta and read layer by layer straight from the file onto the GPU during its
   one forward (no layer is kept in main memory); released before the DiT is built.
   A job with any key frame adds the key frames' video VAE encode as a 4th
   step of the same progress stage (``image_encode`` in the phases; see I2V
   below) -- also when no key frame goes to the vision tower.
2. ``stage1_denoise``: the DiT. Everything but ``blocks`` goes to the GPU; the
   50 blocks stay on the CPU and ``BlockSwapService`` pages them in (with the
   prefetch engine when asked). That is also what puts each int8 weight AND
   its scale on the GPU before the block's forward -- ``comfy_kitchen``'s CUDA
   backend refuses a CPU weight, and with triton / eager disabled the call
   would raise rather than silently run slowly.
   Each step: video rows and audio rows get their own t = 1 - sigma (the
   job's ``shift_video`` / ``shift_audio``, same step index); text rows share
   the video t and the I2V condition rows carry ``max(t_video, 0.999)``; the
   distinct values (at most 3 without a mask) are numbered with ``torch.unique``
   (fewer when values coincide, e.g. M = 1 at step 0 of a T2V job, where both
   sigmas are 1) and each row's AdaLN row is ``number * 3 + modality``.
   VRAM 16GB mode (``vram16_mode``, ``engine_h3.lowvram``; Docs/MINIMAX_H3_DESIGN.md
   §6.5): the activations are cut into head groups and row chunks, the
   allocator is capped for the denoise (the cap is derived at run time from
   ``mem_get_info``), the swap window is at most 4 blocks, and the token
   refiner and ``condition_proj`` leave the GPU after ``refine_text`` (to the
   CPU for a kept DiT, to meta otherwise). Off, this stage is as described above.
3. ``decode``: the video VAE's decoder, then the audio VAE, then the mp4.

A2V (``source_audio``, Docs/MINIMAX_H3_DESIGN.md §3.1, 台帳 §1-103): the source
waveform is read (32 kHz, 2 channels; ``engine_h3.source_audio``) before the
text encoder; after it (and after any key frame) the audio VAE's encoder,
built for this job only in float32 (``audio_encode`` in the phases, one more
step of the ``encode`` stage), turns it into the clean audio latents. The
denoise keeps them through a per-row mask of value ``m = 1 - strength``
(``engine_h3.denoise_mask``; strength 0 = no mask, nothing encoded). At
strength 1.0 the decode skips the audio VAE and muxes the source waveform
itself; below 1.0 the generated audio latents are decoded as usual.

I2V (Docs/MINIMAX_H3_DESIGN.md §3): the key frames (any pixel frames 0..F-1,
sorted by frame) are put onto the canvas (cover + centre crop,
``engine_h3.image_cond``) before anything is loaded; the text encoder sees the
first (frame 0) and the last (frame F-1) through its vision tower, as
``<Picture 1>``, ``<Picture 2>`` in that order (a middle key frame only gets
condition rows); after the text encoder is gone the video VAE's encoder
(float32, built for this job only) turns each into one latent frame, i.e. one
block of ``grid`` condition rows per key frame, ``[text | cond | audio |
video]``. Those rows are mixed once with noise drawn AFTER the video and audio
noise (one ``[grid, 96]`` draw shared by every block:
``0.999 * clean + 0.001 * noise``), carry t = max(t_video, 0.999) and the
RoPE time of their pixel frame (``engine_h3.rope.keyframe_t``), and are
handed to the DiT unchanged at every step.

Ref2VA (``references``, 台帳 §1-107, plan §3.1): picture / video / audio
references are read on the CPU before the text encoder (``engine_h3.reference``,
``engine_h3.source_audio``), always in the order pictures, videos, audios, each
by slot. The text encoder presents them as ``<Picture n>`` / ``<Video n>`` /
``<Audio n>`` (n = the slot); with any reference the key frames no longer go
to the vision tower (they keep their condition rows, as ComfyUI's AddGuide).
After the key frames' encode, one more ``encode`` step (``reference_encode`` in
the phases) turns them into clean rows with the same video encoder (built once)
and, for audio, the audio VAE's encoder. In the DiT they sit between the
condition rows and the audio rows, ``[text | cond | ref_video | ref_audio |
audio | video]``; the picture / video rows are mixed once with noise drawn
after the condition rows' and carry t = max(t_video, 0.999), the audio rows
are clean and carry t = 1.0. A job without references is the same as before.
With ``keep_reference_latents`` (台帳 §1-297) the encoded reference rows are kept
in main memory for the next job (``engine_h3.ref_latent_cache``; the media are
still read, the video encoder is still built).
With ``keep_text_conditioning`` (台帳 §1-298) the text encoder's conditioning is
kept the same way, positive and negative apart (a second ``RefLatentCache``,
keyed by what the text encoder reads; a job whose inputs are all held builds no
text encoder).

Keeping models between jobs (``keep_resident``, Docs/MINIMAX_H3_DESIGN.md §4): at the end of
a job that asks for it, the DiT (all of it on the CPU, block swap wrappers
stripped), the video decoder and the audio VAE (both moved to the CPU) are
kept; nothing stays on the GPU. A job without the key reuses what is kept and
releases it at its end; a failed job releases it at once.

Inference is wrapped in ``torch.no_grad()`` only -- never the inference-mode context
(the block swap and the prefetch engine rebind ``.data`` on tensors, which an
inference tensor refuses; Docs/MULTI_ENGINE_DESIGN.md §5.8).
"""

from __future__ import annotations

import gc
import logging
import math
import os
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass

import torch

import h3_format
import sft_quant_format
from engine.te_conditioning import tensor_sha256  # noqa: F401  (also used as pipeline_h3.tensor_sha256)
from engine_h3 import ref_latent_cache as RC
from engine_h3.constants import (
    ATTENTION_BACKENDS,
    AUDIO_HOP,
    AUDIO_SAMPLE_RATE,
    DEFAULT_SHIFT_AUDIO,
    DEFAULT_SHIFT_VIDEO,
    DEFAULT_STEPS,
    FRAME_RATE,
    KEYFRAME_NOISE_AUG,
    MODALITY_AUDIO,
    MODALITY_VIDEO,
    REF_AUDIO_TIME,
    REFERENCE_KINDS,
    SPATIAL_FACTOR,
    VAE_SPATIAL,
    VRAM16_CAP_MARGIN_MIB,
    audio_latents,
    latent_frames,
)
from engine_h3.scheduler import euler_step, pi_h3_sigma_schedule, sigma_schedule

logger = logging.getLogger(__name__)

#: Smallest frame count the video VAE decodes: n = 1 of 17n + 5 (T' = 7, one
#: decode window). F = 5 (n = 0, T' = 2) passes the 17n+5 rule but leaves the
#: decoder no window, so it is refused BEFORE the text encoder and the DiT run.
MIN_NUM_FRAMES = 22


@dataclass
class H3Paths:
    transformer: str
    text_encoder: str
    video_vae: str
    audio_vae: str
    tokenizer_dir: str


@dataclass
class H3LoadOptions:
    """Load-time knobs (one value per worker process).

    * ``blocks_on_gpu``: DiT blocks kept on the GPU by the block swap window.
      ``<= 0`` or ``>= 50`` means NO swapping: the whole DiT (19.5 GiB) goes to
      the GPU and ``block_swap_prefetch_used`` is ``"off"``.
    * ``deterministic``: sets cuDNN's deterministic / no-benchmark flags. Only
      the convolutions use cuDNN: the VAEs (the decode, and the I2V key frames'
      encode) and the vision tower's patch embedding (``Conv3d``), which is read
      only when a key frame at frame 0 or F-1 goes to the text encoder's
      image-reading part (a middle-only job reads no vision tower, as in T2V); the
      DiT and the text tower have none for it to act on.
    """

    blocks_on_gpu: int = 8
    attention_backend: str = "sdpa"
    block_swap_prefetch: bool = True
    deterministic: bool = False


@dataclass(frozen=True)
class H3ImageInput:
    """One conditioning image: a file and the pixel frame it pins (0 .. num_frames-1)."""

    path: str
    frame_idx: int = 0


@dataclass(frozen=True)
class H3LoraInput:
    """One LoRA file and its strength (engine_h3.lora; 台帳 §1-104).

    ``audio_strength``: the strength on the audio rows (the audio and the audio
    references); ``None`` = ``strength`` there too.
    """

    path: str
    strength: float = 1.0
    audio_strength: float | None = None


@dataclass(frozen=True)
class H3AudioInput:
    """The A2V source audio: a file and how strongly its latents are kept (台帳 §1-103).

    ``strength`` 0..1: the audio rows' mask value is ``1 - strength`` (1.0 = kept
    as is and the file's waveform goes into the mp4; 0.0 = no effect).
    """

    path: str
    strength: float = 0.5


@dataclass(frozen=True)
class H3ReferenceInput:
    """One Ref2VA reference (台帳 §1-107): a file, its kind and its card number.

    ``kind``: ``"picture"`` / ``"video"`` / ``"audio"``. ``slot``: the n of
    ``<Picture n>`` / ``<Video n>`` / ``<Audio n>`` (1 or more, distinct per
    kind). ``max_sec``: cut a video / audio reference to at most this many
    seconds (None = only the official 15 s cap; ignored for a picture).
    """

    kind: str
    path: str
    slot: int
    max_sec: float | None = None


@dataclass(frozen=True)
class H3OutpaintInput:
    """Outpainting (台帳 §1-125): the cut source video, the pads and the two knobs.

    The canvas is the request's ``width`` x ``height``; the source sits at
    ``(pad_left, pad_top)`` and its size is the canvas minus the pads (checked
    against the decoded frames). ``pad_*``: pixels added on each side (0 or
    more, at least one above 0; any integer, the 32-aligned box is the
    engine's). ``audio_strength`` 0..1: the source audio rows' mask value is
    ``1 - audio_strength`` (Retake's meaning; 1.0 = the source waveform goes
    into the mp4, 0.0 = free audio). ``feather_px``: the paste-back's blend band
    in pixels (0 = a hard paste). 設計正本 ``MINIMAX_H3_DESIGN.md`` §3.1・§3.4、
    計画 §2.2〜§2.3。
    """

    path: str
    pad_left: int = 0
    pad_right: int = 0
    pad_top: int = 0
    pad_bottom: int = 0
    audio_strength: float = 0.5
    feather_px: int = 0


@dataclass(frozen=True)
class H3InpaintInput:
    """Inpainting (台帳 §1-124): the cut source video, the cut mask video and the two knobs.

    The canvas is the request's ``width`` x ``height``: the source's size
    rounded up to 32 on both axes (``inpaint_geometry.compute_inpaint_geometry``;
    the source sits at the top-left, the right / bottom gaps of 0-31 px are
    mirrored, and the mp4 is cut back to the source size). ``mask_path``: the
    app's cut of the mask video, exactly ``num_frames`` frames at the source's
    size (red >= 128 = white = redrawn). ``audio_strength`` / ``feather_px``:
    Outpainting's meaning (``feather_px`` is the blend band outward from the
    mask's blocks). 記録簿 ``VERIFICATION_LOG.md`` §208。
    """

    path: str
    mask_path: str
    audio_strength: float = 0.5
    feather_px: int = 0


@dataclass(frozen=True)
class H3PiH3Input:
    """pi-H3 (VERIFICATION_LOG §223; ``engine_h3.pi_h3`` / ``engine_h3.dwd``): the step count, the file and the choice.

    ``steps``: 4 or 2 (``h3_pih3_format.PI_H3_STEPS``); the job's
    ``num_inference_steps`` must equal it. ``path``: the pi-H3 file of that
    choice. ``choice``: a key of ``h3_pih3_format.PI_H3_VARIANTS`` whose step
    count is ``steps``; None = the v1.0 choice of ``steps``
    (``choice_for_steps``), as before v1.5 (Docs/MINIMAX_H3_DESIGN.md 裁定 118 ③;
    :func:`pi_h3_choice`).
    """

    steps: int
    path: str
    choice: str | None = None


@dataclass(frozen=True)
class H3SolVaeInput:
    """Sol-H3-VAE (``engine_h3.sol_vae``): the decoder file. ``path`` may be empty or
    name no file: the job then decodes with the stock video decoder (:func:`sol_start`)."""

    path: str


@dataclass(frozen=True)
class H3SparkInput:
    """Spark-H3 (``engine_h3.spark_h3``; Docs/MINIMAX_H3_DESIGN.md §6.11): the job's two values.

    ``topk_ratio``: handed to the author's ``ComfySparkConfig`` as given (its range is
    the author's: a ValueError when the clip's ``SparkClip`` is made). ``full_steps``:
    how many first steps of each clip are computed densely, an integer of 0 or more
    (:func:`validate_request`).
    """

    topk_ratio: float
    full_steps: int


def ordered_references(refs) -> list:
    """The references in the order the engine uses everywhere: pictures, videos,
    then audios, each kind by ascending ``slot`` (stable)."""
    return sorted(refs or (), key=lambda r: (REFERENCE_KINDS.index(str(r.kind)), int(r.slot)))


def reference_identities(requests, on: bool) -> set:
    """What a job hands to the reference latents' ``begin``: the identities
    (``ref_latent_cache.media_identity``) of every reference of ``requests`` (a
    chain: all its clips), or an empty set when ``on`` is false. A file that
    cannot be stat'ed is left out (its read refuses it later)."""
    out: set = set()
    if not on:
        return out
    for req in requests:
        for ref in req.references or ():
            try:
                out.add(RC.media_identity(ref.kind, ref.path))
            except OSError:
                pass
    return out


# The text encoder's conditioning kept between jobs (keep_text_conditioning, 台帳 §1-298):
# a second ``RefLatentCache``. A key is ``(head, tail)``: the head is known before
# anything is read (what ``begin`` takes), the tail after the read. Only what the
# text encoder reads goes in.

#: The text encoder read report's numbers a held conditioning keeps for its job's record.
TE_COUNT_FIELDS = ("tokens", "vision_tokens", "vision_tokens_per_image", "references")


def _te_counts(read_report: dict) -> dict:
    """The :data:`TE_COUNT_FIELDS` of a read report (those it has), as they are."""
    return {k: read_report[k] for k in TE_COUNT_FIELDS if k in read_report}


@dataclass(frozen=True)
class H3TextItem:
    """Another clip's text encoder input for a combined read (``te_combined_read``,
    台帳 1-303 方向 B; ``H3Pipeline._encode``'s ``others``): its prompt, the vision
    tower's images, its references (``RefMedia``) and its conditioning key (None =
    not looked up, as a job without ``keep_text_conditioning``)."""

    prompt: str
    images: tuple = ()
    refs: tuple = ()
    key: tuple | None = None


@dataclass(frozen=True)
class H3PreparedText:
    """A clip's conditioning made by an earlier clip's combined read (``_encode``'s
    ``prepared``): ``hidden`` ``[L, 5120]`` bf16 and ``tags`` ``[L]`` long, both on the
    CPU; ``te_read`` the record its ``encode`` entry gets; ``te_cache`` ``"hit"`` /
    ``"miss"`` (None: it had no key, it was not looked up)."""

    hidden: torch.Tensor
    tags: torch.Tensor
    te_read: dict
    te_cache: str | None = None


def te_key_frames(req) -> list:
    """The key frames whose canvases go to the text encoder, in ascending frame
    order: the first and the last frame only (裁定 59), none in a job with
    references (ComfyUI's AddGuide). The one rule of the job's encode and of the
    conditioning keys."""
    if req.references:
        return []
    last = int(req.num_frames) - 1
    return [img for img in sorted(req.images or (), key=lambda img: int(img.frame_idx))
            if int(img.frame_idx) in (0, last)]


def te_frame_identities(frames) -> list | None:
    """``media_identity`` of each of ``frames`` (:func:`te_key_frames`), or None when one cannot be stat'ed."""
    try:
        return [RC.media_identity("key_frame", img.path) for img in frames]
    except OSError:
        return None


def te_positive_head(req, ref_ids, frame_ids) -> tuple:
    """The positive conditioning key's head: the prompt as given, the references
    in :func:`ordered_references` order (a picture / video by kind, slot and
    identity; an audio by kind and slot only, the text encoder reads its card
    alone), the key frames' identities (``frame_ids``, of :func:`te_key_frames`)
    and, only with any of those, the canvas size. ``ref_ids``: one identity per
    reference in that order (None for an audio)."""
    parts = tuple(
        (str(r.kind), int(r.slot)) if str(r.kind) == "audio" else (str(r.kind), int(r.slot), ident)
        for r, ident in zip(ordered_references(req.references), ref_ids)
    )
    size = (int(req.width), int(req.height)) if frame_ids else None
    return ("positive", str(req.prompt), parts, tuple(frame_ids), size)


def te_negative_key(negative_prompt: str) -> tuple:
    """The negative conditioning key: the text as given (no tail)."""
    return (("negative", str(negative_prompt)), ())


def te_positive_key(req, media: list[dict], frame_ids) -> tuple | None:
    """The positive conditioning key of a job whose references are read
    (``H3Pipeline._read_references`` with ``keep_text_conditioning``, so each
    picture / video item has ``te_identity``) and whose key frames were stat'ed
    (``frame_ids``). The tail: each picture's resized ``(w, h)`` and each video's
    used frames. None when any identity is missing (the job is not cached)."""
    if frame_ids is None:
        return None
    ids, tail = [], []
    for item in media:
        if item["kind"] == "audio":
            ids.append(None)
            continue
        ident = item.get("te_identity")
        if ident is None:
            return None
        ids.append(ident)
        info = item["info"]
        tail.append(tuple(int(v) for v in info["size"]) if item["kind"] == "picture" else int(info["used_frames"]))
    return (te_positive_head(req, ids, frame_ids), tuple(tail))


def text_conditioning_heads(requests, on: bool) -> set:
    """What a job hands to the conditioning's ``begin``: the positive head of
    every request (a chain: all its clips) whose files can be stat'ed, and the
    negative key's head of each with a negative prompt; empty when ``on`` is false."""
    out: set = set()
    if not on:
        return out
    for req in requests:
        frame_ids = te_frame_identities(te_key_frames(req))
        try:
            ref_ids = [None if str(r.kind) == "audio" else RC.media_identity(str(r.kind), r.path)
                       for r in ordered_references(req.references)]
        except OSError:
            ref_ids = None
        if frame_ids is not None and ref_ids is not None:
            out.add(te_positive_head(req, ref_ids, frame_ids))
        if str(req.negative_prompt).strip():
            out.add(te_negative_key(req.negative_prompt)[0])
    return out


@dataclass
class H3GenerateRequest:
    prompt: str
    seed: int
    width: int
    height: int
    num_frames: int
    output_path: str
    frame_rate: int = FRAME_RATE
    num_inference_steps: int = DEFAULT_STEPS
    shift_video: float = DEFAULT_SHIFT_VIDEO
    shift_audio: float = DEFAULT_SHIFT_AUDIO
    #: 0 images = T2V; 1 or more (distinct frames 0 .. num_frames-1, any order) = I2V.
    images: tuple[H3ImageInput, ...] = ()
    #: Keep the DiT / video decoder / audio VAE (on the CPU) for the next job.
    keep_resident: bool = False
    #: Per job; ``None`` = the load-time value.
    attention_backend: str | None = None
    block_swap_prefetch: bool | None = None
    #: VRAM 16GB mode (engine_h3.lowvram, 台帳 §1-101). The worker's default is off;
    #: the app's default (on for H3) is filled in by its adapter, which always sends it.
    vram16_mode: bool = False
    #: LoRA files applied to the DiT for this job only (engine_h3.lora); () = none.
    loras: tuple[H3LoraInput, ...] = ()
    #: A2V (台帳 §1-103): the source audio; ``None`` = T2V / I2V as before.
    source_audio: H3AudioInput | None = None
    #: Ref2VA (台帳 §1-107): the reference media; () = no reference rows (as before).
    references: tuple[H3ReferenceInput, ...] = ()
    #: VSF (台帳 §1-127): the negative prompt; "" = none (as before).
    negative_prompt: str = ""
    #: VSF: the negative rows' V are multiplied by ``-vsf_scale`` (0..10).
    vsf_scale: float = 1.5
    #: Outpainting (台帳 §1-125): the source video and its pads; ``None`` = as before.
    outpaint: H3OutpaintInput | None = None
    #: Inpainting (台帳 §1-124): the source and mask videos; ``None`` = as before.
    inpaint: H3InpaintInput | None = None
    #: pi-H3 (VERIFICATION_LOG §223): ``None`` = as before (the sigma list, the
    #: initial state, the DiT and the decode of every other job are unchanged).
    pi_h3: H3PiH3Input | None = None
    #: Sol-H3-VAE: ``None`` = as before (the decode of every other job is unchanged).
    sol_vae: H3SolVaeInput | None = None
    #: Keep the references' encoded latents for the next job (engine_h3.ref_latent_cache,
    #: 台帳 §1-297); off = nothing is kept and the job's record is unchanged.
    keep_reference_latents: bool = False
    #: Keep the text encoder's conditioning (positive and negative apart) for the next
    #: job (台帳 §1-298); off = the encode and the record as before.
    keep_text_conditioning: bool = False
    #: The text encoder's combined read (台帳 1-303 方向 B): the prompts of the job (a
    #: chain's clips, the negative prompt) through one read of the weights; the values
    #: are the same. Off = the encode and the record as before.
    te_combined_read: bool = False
    #: Spark-H3 (Docs/MINIMAX_H3_DESIGN.md §6.11): ``None`` = as before (the attention,
    #: the DiT's calls and the record of every other job are unchanged).
    spark_h3: H3SparkInput | None = None


# --------------------------------------------------------------------------- #
# pure helpers (CPU-testable)
# --------------------------------------------------------------------------- #

def pi_h3_choice(pi: H3PiH3Input) -> str:
    """The pi-H3 choice a job runs: ``pi.choice``, or (None) the v1.0 choice of
    ``pi.steps`` (``h3_pih3_format.choice_for_steps``, with its ValueError)."""
    import h3_pih3_format as PF  # noqa: PLC0415

    return pi.choice if pi.choice is not None else PF.choice_for_steps(pi.steps)


def validate_request(req: H3GenerateRequest, *, dit_path: str | None = None) -> None:
    """The request's own constraints, refused in Japanese before anything is loaded.

    ``dit_path`` (a pi-H3 job only): the DiT file the pi-H3 file is matched
    against by name and shape (``h3_pih3_format.model_problems``); None checks
    the pi-H3 file alone."""
    if not str(req.prompt).strip():
        raise ValueError("プロンプトが空です（MiniMax H3 は文章の条件づけが必須です）")
    w, h = int(req.width), int(req.height)
    if w <= 0 or h <= 0 or w % SPATIAL_FACTOR or h % SPATIAL_FACTOR:
        raise ValueError(f"幅と高さは 32 の倍数にしてください（{w}×{h}）")
    latent_frames(int(req.num_frames))  # raises the 17n+5 message
    if int(req.num_frames) < MIN_NUM_FRAMES:
        raise ValueError(
            f"フレーム数は {MIN_NUM_FRAMES} 以上の 17n+5 にしてください（{req.num_frames}。"
            "5 フレームは映像 VAE が復号できません）"
        )
    if float(req.frame_rate) != FRAME_RATE:
        raise ValueError(f"フレームレートは {FRAME_RATE}fps 固定です（{req.frame_rate}）")
    if int(req.num_inference_steps) < 1:
        raise ValueError(f"ステップ数は 1 以上にしてください（{req.num_inference_steps}）")
    if not float(req.shift_video) > 0 or not float(req.shift_audio) > 0:
        raise ValueError(f"shift は正の値にしてください（映像 {req.shift_video}・音声 {req.shift_audio}）")
    last = int(req.num_frames) - 1
    seen: set[int] = set()
    for img in tuple(req.images or ()):
        n = int(img.frame_idx)
        if not 0 <= n <= last:
            raise ValueError(f"キーフレームの位置は 0〜{last} にしてください（frame_idx={img.frame_idx}）")
        if n in seen:
            raise ValueError(f"キーフレームの位置が重複しています（frame_idx={n}）")
        seen.add(n)
        if not str(img.path or "").strip():
            raise ValueError(f"キーフレームの画像のパスが空です（frame_idx={n}）")
    if req.attention_backend is not None and req.attention_backend not in ATTENTION_BACKENDS:
        raise ValueError(f"attention_backend は {ATTENTION_BACKENDS} のどれかです（{req.attention_backend!r}）")
    loras = tuple(req.loras or ())
    if loras:
        from engine_h3.lora import inspect_lora_file  # noqa: PLC0415

        for lora in loras:
            if not str(lora.path or "").strip():
                raise ValueError("LoRA のファイルのパスが空です")
            strengths = [("強度", lora.strength)]
            if lora.audio_strength is not None:
                strengths.append(("音声の強度", lora.audio_strength))
            for what, value in strengths:
                try:
                    s = float(value)
                except (TypeError, ValueError):
                    raise ValueError(f"LoRA の{what}は数値で渡してください（{value!r}）") from None
                if not (math.isfinite(s) and s >= 0):
                    raise ValueError(f"LoRA の{what}は 0 以上の値にしてください（{value}）")
            # The header only: a missing or broken file is refused here, before
            # the text encoder runs (the keys themselves never refuse a job).
            inspect_lora_file(lora.path)
    pi = req.pi_h3
    if pi is not None and req.sol_vae is not None:
        raise ValueError("pi-H3 と Sol-H3-VAE は同時に指定できません")
    if pi is not None:
        import h3_pih3_format as PF  # noqa: PLC0415

        steps = pi.steps
        if pi.choice is not None:
            # A choice sent (v1.5): one of the table, of this step count.
            variant = PF.PI_H3_VARIANTS.get(pi.choice) if isinstance(pi.choice, str) else None
            if variant is None:
                raise ValueError(f"pi-H3 の選択は {'・'.join(PF.PI_H3_VARIANTS)} のどれかです（{pi.choice!r}）")
            if isinstance(steps, bool) or not isinstance(steps, int) or steps != variant.steps:
                raise ValueError(f"pi-H3 の {pi.choice} の steps が {steps!r} です（{variant.steps} のはず）")
        choice = pi_h3_choice(pi)   # None: the v1.0 choice of 4 or 2, else its ValueError
        if int(req.num_inference_steps) != steps:
            raise ValueError(
                f"pi-H3 の {choice} の要求のステップ数が {req.num_inference_steps} です（{steps} のはず）"
            )
        # The headers only, still before the text encoder (as the LoRA above).
        problems = PF.file_problems(pi.path) if dit_path is None else PF.model_problems(pi.path, dit_path)
        if problems:
            where = "" if dit_path is None else f"と本体の重み（{os.path.basename(str(dit_path))}）"
            raise ValueError(
                f"pi-H3 のファイル（{os.path.basename(str(pi.path))}）{where}の照合で、"
                f"合わない所が {len(problems)} か所ありました: " + "；".join(problems[:5])
                + (f"；ほか {len(problems) - 5} か所" if len(problems) > 5 else "")
            )
    spark = req.spark_h3
    if spark is not None:
        # Only the step count here; the ratio's range is the author's ComfySparkConfig's.
        full = spark.full_steps
        if isinstance(full, bool) or not isinstance(full, int) or full < 0:
            raise ValueError(f"Spark-H3 のフル演算するステップ数は 0 以上の整数にしてください（{full!r}）")
    audio = req.source_audio
    if audio is not None:
        if not str(audio.path or "").strip():
            raise ValueError("音声のファイルのパスが空です")
        if not os.path.isfile(str(audio.path)):
            raise ValueError(f"音声のファイルが見つかりません（{audio.path}）")
        try:
            s = float(audio.strength)
        except (TypeError, ValueError):
            raise ValueError(f"音声の強度は数値で渡してください（{audio.strength!r}）") from None
        if not (math.isfinite(s) and 0.0 <= s <= 1.0):
            raise ValueError(f"音声の強度は 0〜1 にしてください（{audio.strength}）")
    seen_slots: set[tuple[str, int]] = set()
    for ref in tuple(req.references or ()):
        kind = ref.kind
        if kind not in REFERENCE_KINDS:
            raise ValueError(f"参照の種類は picture／video／audio のどれかです（{kind!r}）")
        slot = ref.slot
        if isinstance(slot, bool) or not isinstance(slot, int):
            raise ValueError(f"参照の番号は整数で渡してください（{kind} {slot!r}）")
        if slot < 1:
            raise ValueError(f"参照の番号は 1 以上にしてください（{kind} {slot}）")
        if (kind, slot) in seen_slots:
            raise ValueError(f"参照の番号が重複しています（{kind} {slot}）")
        seen_slots.add((kind, slot))
        if not str(ref.path or "").strip():
            raise ValueError(f"参照のファイルのパスが空です（{kind} {slot}）")
        if not os.path.isfile(str(ref.path)):
            raise ValueError(f"参照のファイルが見つかりません（{kind} {slot}: {ref.path}）")
        if ref.max_sec is not None:
            sec = ref.max_sec
            if isinstance(sec, bool) or not isinstance(sec, (int, float)) or not (math.isfinite(sec) and sec > 0):
                raise ValueError(f"参照の切り詰めの秒数は正の有限の値にしてください（{kind} {slot}: {sec!r}）")
    try:
        vsf_scale = float(req.vsf_scale)
    except (TypeError, ValueError):
        raise ValueError(f"VSF の強さは数値で渡してください（{req.vsf_scale!r}）") from None
    if not (math.isfinite(vsf_scale) and 0.0 <= vsf_scale <= 10.0):
        raise ValueError(f"VSF の強さは 0〜10 にしてください（{req.vsf_scale}）")
    op = req.outpaint
    if op is not None:
        # The 32-aligned box is checked by outpaint_geometry.compute_outpaint_geometry
        # in generate(); here only the block's own values (計画 §6.1).
        if not str(op.path or "").strip():
            raise ValueError("Outpainting の元動画のパスが空です")
        if not os.path.isfile(str(op.path)):
            raise ValueError(f"Outpainting の元動画が見つかりません（{op.path}）")
        pads = {"pad_left": op.pad_left, "pad_right": op.pad_right,
                "pad_top": op.pad_top, "pad_bottom": op.pad_bottom}
        for name, v in pads.items():
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"Outpainting の {name} は整数で渡してください（{v!r}）")
            if v < 0:
                raise ValueError(f"Outpainting の {name} は 0 以上にしてください（{v}）")
        if sum(pads.values()) <= 0:
            raise ValueError("Outpainting の pad の合計は 1 以上にしてください（4 辺とも 0 です）")
        try:
            a = float(op.audio_strength)
        except (TypeError, ValueError):
            raise ValueError(f"Outpainting の音声の強度は数値で渡してください（{op.audio_strength!r}）") from None
        if not (math.isfinite(a) and 0.0 <= a <= 1.0):
            raise ValueError(f"Outpainting の音声の強度は 0〜1 にしてください（{op.audio_strength}）")
        f = op.feather_px
        if isinstance(f, bool) or not isinstance(f, int) or f < 0:
            raise ValueError(f"Outpainting のなじませ幅は 0 以上の整数にしてください（{f!r}）")
        # The source video decides both the picture and the sound: no key frames,
        # no A2V audio, no references with it (計画 §2.4 の補足「併用の排他」。
        # the app's H3 rules refuse these first; this is the engine's backstop).
        if tuple(req.images or ()):
            raise ValueError("Outpainting はキーフレームの画像と併用できません")
        if req.source_audio is not None:
            raise ValueError("Outpainting は音声からの生成（A2V）と併用できません（音声は元動画のものを使います）")
        if tuple(req.references or ()):
            raise ValueError("Outpainting は参照（Ref2VA）と併用できません")
    ip = req.inpaint
    if ip is not None:
        # The canvas (the source rounded up to 32) is checked by
        # inpaint_geometry.compute_inpaint_geometry in generate(); here only the
        # block's own values and the exclusions.
        if op is not None:
            raise ValueError("Inpainting は Outpainting と併用できません")
        for label, p in (("元動画", ip.path), ("マスク動画", ip.mask_path)):
            if not str(p or "").strip():
                raise ValueError(f"Inpainting の{label}のパスが空です")
            if not os.path.isfile(str(p)):
                raise ValueError(f"Inpainting の{label}が見つかりません（{p}）")
        try:
            a = float(ip.audio_strength)
        except (TypeError, ValueError):
            raise ValueError(f"Inpainting の音声の強度は数値で渡してください（{ip.audio_strength!r}）") from None
        if not (math.isfinite(a) and 0.0 <= a <= 1.0):
            raise ValueError(f"Inpainting の音声の強度は 0〜1 にしてください（{ip.audio_strength}）")
        f = ip.feather_px
        if isinstance(f, bool) or not isinstance(f, int) or f < 0:
            raise ValueError(f"Inpainting のなじませ幅は 0 以上の整数にしてください（{f!r}）")
        if tuple(req.images or ()):
            raise ValueError("Inpainting はキーフレームの画像と併用できません")
        if req.source_audio is not None:
            raise ValueError("Inpainting は音声からの生成（A2V）と併用できません（音声は元動画のものを使います）")
        if tuple(req.references or ()):
            raise ValueError("Inpainting は参照（Ref2VA）と併用できません")


def sol_start(req: H3GenerateRequest, device) -> dict | None:
    """Sol-H3-VAE's decision at the job's start (once, after :func:`validate_request` and
    before the text encoder; the decode follows it whatever happens to the file meanwhile).

    None for a job without ``sol_vae``. Else ``{"path", "fallback"}``: ``fallback`` is
    ``sol_vae.file_fallback``'s reason when there is no file (the stock video decoder then
    decodes and the job completes), None when the file is there and fits. A file that is
    there but does not fit (``sol_vae.file_problems``, the header only) refuses the job, and
    so does, on a CUDA device, a comfy-kitchen without ``rms_rope_split_half_``. The size
    of the clip is judged at the decode's entry (``sol_vae.size_fallback``)."""
    sol = req.sol_vae
    if sol is None:
        return None
    from engine_h3 import sol_vae as SV  # noqa: PLC0415

    reason = SV.file_fallback(sol.path)
    if reason is not None:
        return {"path": sol.path, "fallback": reason}
    problems = SV.file_problems(sol.path)
    if problems:
        raise ValueError(
            f"Sol-H3-VAE のファイル（{os.path.basename(str(sol.path))}）の照合で、"
            f"合わない所が {len(problems)} か所ありました: " + "；".join(problems[:5])
            + (f"；ほか {len(problems) - 5} か所" if len(problems) > 5 else "")
        )
    if torch.device(device).type == "cuda":
        problem = SV.kitchen_problem()
        if problem is not None:
            raise ValueError(problem)
    return {"path": sol.path, "fallback": None}


def sol_record(entry: dict) -> tuple[str, dict]:
    """``(sol_vae_used, h3.sol_vae)`` of a ``sol_vae`` job from its decode record: "on" with
    ``entry["sol"]`` when Sol decoded, "on->off" with ``entry["sol_fallback"]`` (the reason)
    when the stock video decoder did."""
    if entry.get("vae_source") == "sol":
        return "on", {"used": "on", **entry.get("sol", {})}
    return "on->off", {"used": "on->off", **entry.get("sol_fallback", {})}


#: ``h3.spark_h3.reason`` of a job whose process cannot run Spark-H3 (``spark_h3.probe``).
SPARK_UNAVAILABLE = "unavailable"


def spark_start(req: H3GenerateRequest) -> dict | None:
    """Spark-H3's decision at the job's start (once, after :func:`validate_request` and before
    the text encoder; the :func:`sol_start` idiom).

    None for a job without ``spark_h3`` (``engine_h3.spark_h3`` is then not imported). Else
    ``{"topk_ratio", "full_steps", "unavailable"}``: ``unavailable`` is ``spark_h3.probe()``'s
    reason (the job then runs without Spark-H3, every clip's attention as before, and its
    record says "on->off"), None when this process can run it (each clip's ``_denoise``
    then makes its ``SparkClip``)."""
    sp = req.spark_h3
    if sp is None:
        return None
    from engine_h3 import spark_h3 as SPK  # noqa: PLC0415

    return {"topk_ratio": sp.topk_ratio, "full_steps": sp.full_steps, "unavailable": SPK.probe()}


def _spark_clip_teardown(clip, log) -> dict:
    """A clip's ``SparkClip`` at the end of its denoise: ``record()`` first, then ``close()``.
    Neither raises out of here (the ``finally`` of ``_denoise`` must reach its other
    teardown, and a teardown never fails a job): a failure is logged. When the record
    cannot be taken, what the clip knows without its controller stands in for it:
    ``sparse_evaluations``, ``reason`` (as ``record()`` gives it) and ``record_error``
    (no ``kernel_calls``: the kernel's count is the controller's)."""
    try:
        rec = clip.record()
    except Exception as exc:  # noqa: BLE001 -- teardown must never fail a job
        log(f"denoise: Spark-H3 record failed (ignored): {exc!r}")
        n = int(clip.sparse_evaluations)
        rec = {"sparse_evaluations": n, "reason": None if n else clip.reason(), "record_error": repr(exc)}
    try:
        clip.close()
    except Exception as exc:  # noqa: BLE001 -- teardown must never fail a job
        log(f"denoise: Spark-H3 close failed (ignored): {exc!r}")
    return rec


#: The keys of a clip's own size and run (``SparkClip.record()``) that a chain's whole
#: ``h3.spark_h3`` leaves to ``chain.clips[i].spark_h3``.
SPARK_CLIP_FACTS = ("steps", "sequence_tokens", "video_tokens", "grid", "backend", "record_error")


def spark_record(start: dict, clips: list[dict], *, whole_chain: bool = False) -> tuple[str, dict]:
    """``(spark_h3_used, h3.spark_h3)`` of a ``spark_h3`` job: a single job (``clips`` its one
    clip), one clip of a chain (``chain.clips[i].spark_h3``) or, with ``whole_chain``, a whole
    chain (``h3.spark_h3``).

    ``start``: :func:`spark_start`'s; ``clips``: each clip's ``SparkClip.record()`` (or what
    :func:`_spark_clip_teardown` gave in its place; not read when ``start`` says unavailable).
    "on" when any clip ran a sparse evaluation, else "on->off". The record: ``used``, the
    settings (``topk_ratio``, ``full_steps``, ``min_tokens``, ``kitchen_version``), the clip's
    own facts (not for ``whole_chain``: :data:`SPARK_CLIP_FACTS` differ per clip), the counts
    ``sparse_evaluations`` and ``kernel_calls`` summed over ``clips`` (``kernel_calls`` None
    when a clip's record could not be taken), and, for "on->off" only, ``reason``:
    :data:`SPARK_UNAVAILABLE` (with ``detail``, the probe's reason) or the first clip's
    (``spark_h3.FALLBACK_FEW_STEPS`` / ``FALLBACK_SHORT_SEQUENCE``)."""
    from engine_h3 import spark_h3 as SPK  # noqa: PLC0415

    out = {"used": "on->off", "topk_ratio": start["topk_ratio"], "full_steps": start["full_steps"],
           "min_tokens": SPK.MIN_TOKENS, "kitchen_version": SPK.kitchen_version()}
    if start["unavailable"] is not None:
        return "on->off", {**out, "reason": SPARK_UNAVAILABLE, "detail": start["unavailable"]}
    sparse = sum(int(c["sparse_evaluations"]) for c in clips)
    used = "on" if sparse else "on->off"
    out["used"] = used
    if not whole_chain:
        out.update({k: v for k, v in clips[0].items() if k != "reason"})
    calls = [c.get("kernel_calls") for c in clips]
    out["sparse_evaluations"] = sparse
    out["kernel_calls"] = None if None in calls else sum(int(c) for c in calls)
    if not sparse:
        out["reason"] = clips[0]["reason"]
    return used, out


def require_fp32_matmul() -> None:
    """Refuse a process whose float32 matmuls may run in TF32 (the LoRA path adds in f32).

    On torch 2.13 the default ``torch.backends.cuda.matmul.fp32_precision`` is
    "none" (= inherit from ``torch.backends.fp32_precision``, itself "none"), so
    the legacy flags are the effective ones: ``allow_tf32`` False and
    ``get_float32_matmul_precision()`` "highest". Nothing in this engine sets
    them; this only fails loud if something did.
    """
    matmul = torch.backends.cuda.matmul
    allow_tf32 = matmul.allow_tf32
    precision = torch.get_float32_matmul_precision()
    fp32 = getattr(matmul, "fp32_precision", None)
    if allow_tf32 is not False or precision != "highest" or (fp32 is not None and fp32 not in ("ieee", "none")):
        raise RuntimeError(
            "FP32 の行列積が TF32 に落ちる設定になっています（LoRA の FP32 加算が保証できません）: "
            f"allow_tf32={allow_tf32!r}・float32_matmul_precision={precision!r}・"
            f"cuda.matmul.fp32_precision={fp32!r}"
        )


def pin_cublas_workspace(device: torch.device) -> None:
    """One tiny matmul before anything else is on the GPU, so the cuBLAS workspace
    (taken from the caching allocator on the first GEMM and kept for the process)
    gets its own 20MiB segment instead of pinning the text encoder's 1.4GiB one
    (VERIFICATION_LOG §194.11). CPU: nothing to do."""
    if device.type != "cuda":
        return
    a = torch.ones((8, 8), dtype=torch.float32, device=device)
    torch.mm(a, a)
    del a


def time_rows(
    layout, t_video: float, t_audio: float, device=None, *,
    audio_t: torch.Tensor | None = None, video_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row t -> ``(t_unique [M] f32, time_index [S] long)``.

    Text and video rows carry the video t, audio rows the audio t, the
    condition rows (I2V) ``max(t_video, 0.999)`` (DiffSynth
    pipelines/minimax_h3_audio_video.py:1006-1021). ``unique`` sorts, so the
    numbering is by value, as in the reference; T2V has no condition rows, so
    only the video and audio values are numbered.

    ``audio_t`` / ``video_t``: per-row times of a masked stream
    (``engine_h3.denoise_mask.masked_row_times``, rows in sequence order) that
    replace that stream's value; the text rows keep the video t. None (the
    default) leaves the rows as above. The condition rows are set last either way.

    Ref2VA (台帳 §1-107): the picture / video reference rows carry
    ``max(t_video, 0.999)`` like the condition rows, the audio reference rows
    ``REF_AUDIO_TIME`` (1.0). A job without references has both ranges empty
    and gets the numbers above unchanged.
    """
    t = torch.full((layout.total,), float(t_video), dtype=torch.float32, device=device)
    t[layout.audio] = float(t_audio)
    if audio_t is not None:
        t[layout.audio] = audio_t.to(device=t.device, dtype=torch.float32)
    if video_t is not None:
        t[layout.video] = video_t.to(device=t.device, dtype=torch.float32)
    t[layout.cond] = max(float(t_video), KEYFRAME_NOISE_AUG)
    if layout.ref_video.stop > layout.ref_video.start:
        t[layout.ref_video] = max(float(t_video), KEYFRAME_NOISE_AUG)
    if layout.ref_audio.stop > layout.ref_audio.start:
        t[layout.ref_audio] = REF_AUDIO_TIME
    t_unique, time_index = torch.unique(t, sorted=True, return_inverse=True)
    return t_unique, time_index.to(torch.long)


def noisy_condition(cond_clean: torch.Tensor, frame_rows: int, generator: torch.Generator, device=None) -> torch.Tensor:
    """The condition rows handed to the DiT: ``0.999 * clean + 0.001 * noise``.

    ``cond_clean`` is K blocks of ``frame_rows`` rows (one per key frame). The
    noise is ONE ``[frame_rows, 96]`` draw from ``generator`` (the job's third
    draw, after the video and the audio noise), repeated for every block -- all
    key frames share it, as in DiffSynth and ComfyUI; with K = 1 this is the
    same draw and the same values as the first-frame-only engine.
    """
    blocks, rem = divmod(int(cond_clean.shape[0]), int(frame_rows))
    if rem or blocks < 1:
        raise RuntimeError(f"condition rows {list(cond_clean.shape)} are not whole blocks of {frame_rows}")
    noise = torch.randn((int(frame_rows), int(cond_clean.shape[1])), generator=generator, dtype=torch.float32)
    noise = noise.to(device if device is not None else cond_clean.device).repeat(blocks, 1)
    clean = cond_clean.to(noise.device, torch.float32)
    return KEYFRAME_NOISE_AUG * clean + (1.0 - KEYFRAME_NOISE_AUG) * noise


def encode_steps(*, has_cond: bool, has_audio: bool, has_refs: bool = False, has_neg: bool = False) -> int:
    """The ``encode`` stage's step count: the text encoder's 3 (4 with a negative
    prompt, VSF), then one for the key frames' VAE encode (any key frame), one
    for the references' encode (Ref2VA) and one for the source audio's encode
    (A2V), in that order."""
    return 3 + int(bool(has_neg)) + int(bool(has_cond)) + int(bool(has_refs)) + int(bool(has_audio))


def modality_rows(layout, text_tags: torch.Tensor) -> torch.Tensor:
    """[S] long: the TE's tags on the text rows, 2 on audio and audio reference rows,
    0 on cond, picture / video reference and video rows."""
    m = torch.full((layout.total,), MODALITY_VIDEO, dtype=torch.long, device=text_tags.device)
    m[layout.text] = text_tags.to(torch.long)
    m[layout.audio] = MODALITY_AUDIO
    m[layout.ref_audio] = MODALITY_AUDIO
    return m


def dit_key_map_for(cfg) -> Callable[[str], str | None]:
    """File name -> H3DiT state-dict key: strip the prefix, drop unknown names."""
    prefix = cfg.prefix
    unknown = set(cfg.unknown)

    def key_map(name: str) -> str | None:
        if not name.startswith(prefix):
            return None
        stripped = name[len(prefix):]
        if stripped in unknown:
            return None
        return stripped

    return key_map


# --------------------------------------------------------------------------- #
# measurements
# --------------------------------------------------------------------------- #

def _gib(n) -> float | None:
    return None if n is None else round(n / 2**30, 2)


def _mem_gib() -> dict:
    """Process memory in GiB: ``rss`` / ``rss_peak`` (working set) and ``commit`` /
    ``commit_peak`` (private commit = PagefileUsage). Empty when unavailable.

    The commit is the better answer to "does this process really hold that
    much memory": the working set can look small after the OS trims it, and
    can stay high while the allocator keeps freed regions.
    psutil when present, else the Win32 counters through ctypes.
    """
    try:
        import psutil  # noqa: PLC0415

        info = psutil.Process().memory_info()
        return {
            "rss": _gib(info.rss),
            "rss_peak": _gib(getattr(info, "peak_wset", None)),
            "commit": _gib(getattr(info, "pagefile", None)),
            "commit_peak": _gib(getattr(info, "peak_pagefile", None)),
        }
    except Exception:  # noqa: BLE001
        pass
    try:
        import ctypes  # noqa: PLC0415
        from ctypes import wintypes  # noqa: PLC0415

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        # Declared types are required: without them the pseudo-handle (-1) is
        # passed as a 32-bit int on x64 and the call fails.
        get_proc = ctypes.windll.kernel32.GetCurrentProcess
        get_proc.restype = wintypes.HANDLE
        get_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
        get_info.restype = wintypes.BOOL
        if not get_info(get_proc(), ctypes.byref(pmc), pmc.cb):
            return {}
        return {
            "rss": _gib(pmc.WorkingSetSize),
            "rss_peak": _gib(pmc.PeakWorkingSetSize),
            "commit": _gib(pmc.PagefileUsage),
            "commit_peak": _gib(pmc.PeakPagefileUsage),
        }
    except Exception:  # noqa: BLE001 -- not Windows, or no psapi: just omit
        return {}


class _Phases:
    """Per-stage seconds, RSS and VRAM peaks for the ``done`` event's ``h3.phases``."""

    def __init__(self, cuda: bool) -> None:
        self.cuda = cuda
        self.data: dict[str, dict] = {}
        self.peak_alloc_mib = 0
        self.peak_reserved_mib = 0

    def mark(self, phase: str, label: str) -> None:
        mem = _mem_gib()
        entry = self.data.setdefault(phase, {})
        for key in ("rss", "commit"):
            if mem.get(key) is not None:
                entry[f"{key}_{label}_gib"] = mem[key]

    @contextmanager
    def phase(self, name: str):
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        entry = self.data.setdefault(name, {})
        try:
            yield entry
        finally:
            entry["seconds"] = round(time.perf_counter() - started, 2)
            mem = _mem_gib()
            for key, name in (
                ("rss", "rss_end_gib"), ("rss_peak", "rss_process_peak_gib"),
                ("commit", "commit_end_gib"), ("commit_peak", "commit_process_peak_gib"),
            ):
                if mem.get(key) is not None:
                    entry[name] = mem[key]
            if self.cuda:
                alloc = int(round(torch.cuda.max_memory_allocated() / 2**20))
                reserved = int(round(torch.cuda.max_memory_reserved() / 2**20))
                entry["peak_vram_mb"] = alloc
                entry["peak_vram_reserved_mb"] = reserved
                self.peak_alloc_mib = max(self.peak_alloc_mib, alloc)
                self.peak_reserved_mib = max(self.peak_reserved_mib, reserved)


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _vram16_release(dev: torch.device) -> None:
    """VRAM 16GB mode on: hand the wholly free segments left by the large float32
    temporaries back to the GPU (MINIMAX_H3_DESIGN.md §6.5)."""
    if dev.type == "cuda":
        torch.cuda.empty_cache()


#: VRAM 16GB mode: the allocator counters recorded as differences over the denoise.
_VRAM16_COUNTERS = ("num_alloc_retries", "num_ooms")

#: VRAM 16GB mode's message for a CUDA OOM (裁定 47). Keeps "CUDA out of memory" so
#: the app classifies it as GPU_OOM; the advice rides in the error's ``detail``,
#: which the app folds into the job's ``error`` (``GPU_OOM: ... (detail)``).
VRAM16_OOM_MESSAGE = (
    "VRAM 16GB mode でも GPU メモリが足りません (CUDA out of memory)。"
    "解像度かフレーム数を下げるか、VRAM 16GB mode を切ってください"
)


def _cuda_index(device) -> int:
    """The device as an integer index: ``set_per_process_memory_fraction`` refuses a
    ``torch.device("cuda")`` without one (the pipeline's device usually has none)."""
    d = torch.device(device)
    return d.index if d.index is not None else torch.cuda.current_device()


def _vram16_counters(device) -> dict:
    stats = torch.cuda.memory_stats(device)
    return {key: int(stats.get(key, 0)) for key in _VRAM16_COUNTERS}


# --------------------------------------------------------------------------- #
# the pipeline
# --------------------------------------------------------------------------- #

class H3Pipeline:
    sampler = "euler"

    def __init__(
        self,
        paths: H3Paths,
        options: H3LoadOptions,
        *,
        device,
        progress: Callable[[str, int, int], None],
        log: Callable[[str], None],
    ) -> None:
        self.paths = paths
        self.options = options
        self.device = torch.device(device)
        self._progress = progress
        self._log = log
        self._dit_header = None
        self._dit_cfg = None
        #: ONE resident BlockSwapService per process, as engine25's stage keeps:
        #: its pinned staging pool (2 slots of the largest block, 371.1 MiB each:
        #: VERIFICATION_LOG §168.6) and transfer stream survive the
        #: per-job teardown. Rebuilding the pool every job is what the pool's
        #: own docstring warns against (block_swap_prefetch.py:234-243).
        self._swap_service = None
        #: What ``keep_resident`` kept from the previous job (Docs/MINIMAX_H3_DESIGN.md §4):
        #: ``{"dit", "cfg", "decoder", "audio_vae"}``, every tensor on the CPU, or None.
        self._resident: dict | None = None
        #: The references' encoded latents (``keep_reference_latents``, 台帳 §1-297): apart
        #: from ``_resident``, so ``release_resident()`` / ``close()`` never touch them.
        self._ref_latents = RC.RefLatentCache()
        #: The text encoder's conditioning (``keep_text_conditioning``, 台帳 §1-298), apart
        #: from both of the above: ``(hidden, tags, counts)`` / ``(negative hidden, counts)``.
        self._te_conditioning = RC.RefLatentCache()
        self.quant_backends: dict = {}
        self.build_report: dict = {}
        #: The fp8 path chosen at load from the GPU generation ("scaled" / "dequant";
        #: quant_linear.fp8_mode_for), handed to every DiT build.
        self._fp8_mode = "scaled"

    # -- load: checks only, no weights ------------------------------------------

    def load(self) -> dict:
        p = self.paths
        h3_format.check_model_paths(
            files={
                "transformer_path": p.transformer, "text_encoder_path": p.text_encoder,
                "video_vae_path": p.video_vae, "audio_vae_path": p.audio_vae,
            },
            dirs={"tokenizer_dir": p.tokenizer_dir},
        )
        if self.options.attention_backend not in ATTENTION_BACKENDS:
            raise ValueError(
                f"attention_backend は {ATTENTION_BACKENDS} のどれかです（{self.options.attention_backend!r}）"
            )

        dit_header, dit_cfg = h3_format.inspect_h3_dit(p.transformer)
        if dit_cfg.unknown:
            self._log(
                f"WARNING the DiT file has {len(dit_cfg.unknown)} tensor(s) this engine does not know; "
                f"they will be dropped: {', '.join(dit_cfg.unknown[:10])}"
            )
        _te_header, te_cfg = h3_format.inspect_h3_te(p.text_encoder)
        vv = sft_quant_format.read_header(p.video_vae)
        av = sft_quant_format.read_header(p.audio_vae)

        # Needs CUDA: fail the load here, not on the first quantized call of a job.
        from engine_h3.quant_linear import (  # noqa: PLC0415
            fp8_mode_for,
            require_cuda_quant,
            require_w4a8_capability,
            shared_quant_status,
        )

        dit_formats = sorted({q.format for q in dit_cfg.quant.values()})
        # (0, 0) without CUDA: require_cuda_quant then refuses with its own reason first.
        capability = tuple(torch.cuda.get_device_capability(self.device)) if torch.cuda.is_available() else (0, 0)
        fp8_mode = fp8_mode_for(capability)
        backends = require_cuda_quant(dit_formats, fp8_mode=fp8_mode)
        if h3_format.W4A8 in dit_formats:
            require_w4a8_capability(capability)
        if h3_format.FP8 in dit_formats:
            self._log_fp8(dit_cfg, fp8_mode, capability)
        shared, why = shared_quant_status()
        if shared:
            self._log("int8 / w4a8: qkv quantization shared across head groups (comfy-kitchen internals found)")
        else:
            self._log(f"int8 / w4a8: qkv quantization NOT shared ({why}); "
                      "VRAM 16GB mode quantizes the qkv input once per head-group slice, as before")
        require_fp32_matmul()
        pin_cublas_workspace(self.device)

        if self.options.deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        self._dit_header, self._dit_cfg = dit_header, dit_cfg
        self._fp8_mode = fp8_mode
        self.quant_backends = backends
        self.build_report = {
            "dit": {
                "prefix": dit_cfg.prefix,
                "num_layers": dit_cfg.num_layers,
                "hidden_size": dit_cfg.hidden_size,
                "heads": dit_cfg.num_heads,
                "adaln_grid": dit_cfg.adaln_grid,
                "adaln_rank": dit_cfg.adaln_rank,
                "quant_layers": len(dit_cfg.quant),
                "quant_layers_by_format": {f: sum(q.format == f for q in dit_cfg.quant.values()) for f in dit_formats},
                "fp8_mode": fp8_mode if h3_format.FP8 in dit_formats else None,
                "quant_specs": sorted({
                    f"{q.format}/convrot={q.convrot}/g{q.convrot_groupsize}"
                    + ("" if q.group_size is None else f"/G{q.group_size}")
                    for q in dit_cfg.quant.values()
                }),
                "unknown": list(dit_cfg.unknown),
            },
            "text_encoder": {
                "num_layers": te_cfg.num_layers,
                "int8_layers": len(te_cfg.quant),
                "has_visual": te_cfg.has_visual,
                "metadata": te_cfg.metadata,
            },
            "video_vae_tensors": len(vv.tensors),
            "audio_vae_tensors": len(av.tensors),
            "options": {
                "blocks_on_gpu": self.options.blocks_on_gpu,
                "attention_backend": self.options.attention_backend,
                "block_swap_prefetch": self.options.block_swap_prefetch,
                "deterministic": self.options.deterministic,
            },
            "quant_backends": _backend_summary(backends),
            "device": str(self.device),
        }
        return self.build_report

    def _log_fp8(self, dit_cfg, fp8_mode: str, capability: tuple[int, int]) -> None:
        """The fp8 path chosen at load, and how many scaled layers run with input scale 1.0."""
        fp8 = [q for q in dit_cfg.quant.values() if q.format == h3_format.FP8]
        full = sum(q.full_precision for q in fp8)
        self._log(f"fp8: {len(fp8)} layer(s), path '{fp8_mode}' (compute capability {capability[0]}.{capability[1]}); "
                  f"{full} marked full_precision_matrix_mult run dequantized")
        no_scale = sum(not q.full_precision and not q.has_input_scale for q in fp8)
        if fp8_mode == "scaled" and no_scale:
            self._log(f"WARNING fp8: {no_scale} layer(s) have no input_scale; their input is quantized "
                      "with scale 1.0, as ComfyUI does (values past 448 saturate)")

    # -- generate -----------------------------------------------------------------

    def generate(self, req: H3GenerateRequest) -> dict:
        if self._dit_cfg is None:
            raise RuntimeError("generate before load")
        keep = bool(req.keep_resident)
        started = time.perf_counter()
        phases = _Phases(cuda=self.device.type == "cuda")
        ok = False
        lora_report: list[dict] = []
        vsf_report: dict = {}
        a2v: dict = {}
        references_summary: dict | None = None
        outpaint_record: dict = {}
        inpaint_rec: dict = {}
        pi = req.pi_h3
        pi_record: dict = {}
        spark = None
        spark_clip_record: dict = {}   # Spark-H3: the clip's SparkClip.record(), filled by _denoise
        try:
            # Inside the try: a job refused here is a failed job and releases
            # what is kept, like any other. Still before the text encoder, so a
            # bad request or image never costs a text-encoder read.
            # ``dit_path``: a pi-H3 job's file is matched against this DiT's header
            # (only that job reads it).
            validate_request(req, dit_path=self.paths.transformer)
            # The reference latents kept from earlier jobs: only this job's files stay.
            self._ref_latents.begin(reference_identities([req], bool(req.keep_reference_latents)))
            # The conditioning kept from earlier jobs (台帳 §1-298): only this job's inputs stay.
            keep_te = bool(req.keep_text_conditioning)
            self._te_conditioning.begin(text_conditioning_heads([req], keep_te))
            # Sol-H3-VAE: decided once here (None for every other job).
            sol = sol_start(req, self.device)
            # Spark-H3: decided once here (None for every other job).
            spark = spark_start(req)
            if spark is not None and spark["unavailable"] is not None:
                self._log("spark_h3: not available in this process, the job runs without it "
                          "(the reason is in h3.spark_h3.detail)")
            # Ascending frame order (stable): the condition rows and the vision
            # tower's pictures follow it (first frame then last frame, as in the
            # official FL2VA).
            images = sorted(req.images or (), key=lambda img: int(img.frame_idx))
            cond_frame_idx = [int(img.frame_idx) for img in images]
            canvases: list = []
            source_size: list[list[int]] = []
            # The key frames the text encoder reads (none with references); for the
            # conditioning's key their files are stat'ed before they are read.
            te_frames = {int(img.frame_idx) for img in te_key_frames(req)}
            frame_ids = te_frame_identities(te_key_frames(req)) if keep_te else None
            if images:
                from engine_h3.image_cond import load_canvas_image  # noqa: PLC0415

                for img in images:
                    canvas, size = load_canvas_image(img.path, int(req.width), int(req.height))
                    canvases.append(canvas)
                    source_size.append([int(size[0]), int(size[1])])
            # Only the first and the last frame go to the vision tower; a middle
            # key frame gets condition rows only (MINIMAX_H3_DESIGN 裁定 59, §3).
            # With any reference the key frames go to the DiT only (condition
            # rows), never to the vision tower (ComfyUI's AddGuide): te_key_frames.
            vision_images = [c for n, c in zip(cond_frame_idx, canvases) if n in te_frames]
            # Ref2VA: the reference media are read here, before the text
            # encoder, in the engine's one order (pictures, videos, audios; each
            # by slot).
            ref_media = self._read_references(req)
            # A2V: the source waveform is read here, still before the text
            # encoder, so a short or unreadable file costs no model read.
            source = req.source_audio
            wave = None
            strength = 0.0
            a_lat = audio_latents(int(req.num_frames))
            if source is not None:
                from engine_h3.source_audio import load_source_waveform  # noqa: PLC0415

                strength = float(source.strength)
                required = round(int(req.num_frames) * AUDIO_SAMPLE_RATE / int(req.frame_rate))
                wave, wave_info = load_source_waveform(
                    source.path, keep_samples=required, read_samples=a_lat * AUDIO_HOP + AUDIO_SAMPLE_RATE,
                )
                a2v.update({
                    "mask_value": 1.0 - strength,
                    "audio_latents": int(a_lat),
                    "required_samples": int(required),
                    "encoded_samples": 0,
                    "channels_used": wave_info.get("channels_used"),
                    "resampler": wave_info.get("resampler"),
                    "encoder_tensors": None,
                })
            # Strength 0 is mask value 1 everywhere: no effect, so nothing is encoded.
            encode_audio = wave is not None and strength > 0.0
            # Outpainting (台帳 §1-125): the cut source video (and its audio by the
            # Retake rule) is read here too, before the text encoder; the geometry
            # checks the decoded size against the canvas minus the pads.
            # Inpainting (台帳 §1-124) shares the source read, its encode and the
            # fixed tokens (``path`` / ``audio_strength`` / ``feather_px`` are the
            # same names); its geometry, the mask's token values, the paste-back
            # and the cut back to the source size are its own.
            op = req.outpaint or req.inpaint
            ip = req.inpaint
            op_frames = op_wave = op_geom = None
            ip_chunk_blocks = ip_values_np = ip_proof = ip_values = None
            op_strength = 0.0
            if op is not None:
                from engine_h3 import outpaint_h3 as OH  # noqa: PLC0415
                from engine_h3.outpaint_geometry import compute_outpaint_geometry  # noqa: PLC0415

                op_strength = float(op.audio_strength)
                op_frames, op_wave, op_info = OH.read_outpaint_source(
                    op.path, int(req.num_frames), int(req.frame_rate), op_strength, log=self._log,
                )
            if ip is not None:
                from engine_h3 import inpaint_h3 as IH  # noqa: PLC0415
                from engine_h3.inpaint_geometry import (  # noqa: PLC0415
                    chunk_block_masks,
                    compute_inpaint_geometry,
                    token_values_from_chunks,
                )

                src_w, src_h = op_info["source_size"]
                op_geom = compute_inpaint_geometry(src_w, src_h, int(req.width), int(req.height))
                blocks, ip_proof = IH.read_inpaint_mask(ip.mask_path, int(req.num_frames), (src_w, src_h), op_geom)
                ip_chunk_blocks = chunk_block_masks(blocks, int(req.num_frames))
                del blocks
                ip_values_np = token_values_from_chunks(ip_chunk_blocks, latent_frames(int(req.num_frames)))
                g = op_geom
                self._log(
                    f"inpaint: canvas {g.canvas_w}x{g.canvas_h} source {g.source_w}x{g.source_h} "
                    f"pads R{g.pad_right} B{g.pad_bottom} chunks={int(ip_chunk_blocks.shape[0])} "
                    f"mask frames={ip_proof['decoded_frames']} white_ratio={ip_proof['white_ratio']:.5f} "
                    f"feather={int(ip.feather_px)}px"
                )
            elif op is not None:
                op_geom = compute_outpaint_geometry(
                    op_info["source_size"][0], op_info["source_size"][1], int(req.width), int(req.height),
                    op.pad_left, op.pad_right, op.pad_top, op.pad_bottom,
                )
                g = op_geom
                outpaint_record.update({
                    "canvas": [g.canvas_w, g.canvas_h],
                    "pads": {"left": g.pad_left, "right": g.pad_right, "top": g.pad_top, "bottom": g.pad_bottom},
                    "source": [g.source_w, g.source_h],
                    "aligned": [g.x0, g.y0, g.x1, g.y1],
                    "fixed_tokens": int(g.fixed_count),
                    "generated_tokens": int(g.generated_count),
                    "feather_px": int(op.feather_px),
                    "audio_strength": op_strength,
                    "source_had_audio": bool(op_info["source_had_audio"]),
                    "audio_latents_encoded": 0,
                    "audio_output": None,
                    "inject_clean": float(OH.OUTPAINT_INJECT_CLEAN),
                })
                self._log(
                    f"outpaint: canvas {g.canvas_w}x{g.canvas_h} pads L{g.pad_left} R{g.pad_right} "
                    f"T{g.pad_top} B{g.pad_bottom} source {g.source_w}x{g.source_h} "
                    f"aligned [{g.x0},{g.y0})-[{g.x1},{g.y1}) tokens fixed={g.fixed_count} "
                    f"generated={g.generated_count} feather={int(op.feather_px)}px"
                )
            # The key frames' VAE step also counts the Outpainting source's encode
            # (they never meet in one job), as the chain counts a retake window.
            has_cond = bool(canvases) or op is not None
            # VSF (台帳 §1-127): a negative prompt adds one text encoder forward.
            has_neg = bool(req.negative_prompt.strip())
            encode_total = encode_steps(
                has_cond=has_cond, has_audio=encode_audio, has_refs=bool(ref_media), has_neg=has_neg,
            )
            negative_hidden = None
            # Only a VSF job passes the key: every other job's call is the same as before.
            neg_kw = {"negative_prompt": req.negative_prompt} if has_neg else {}
            # Only a keep_text_conditioning job passes the keys (台帳 §1-298), the same way.
            te_kw = {"te_keys": (
                te_positive_key(req, ref_media, frame_ids),
                te_negative_key(req.negative_prompt) if has_neg else None,
            )} if keep_te else {}
            # Only a te_combined_read job with a negative prompt passes ``others`` (台帳 1-303
            # 方向 B): one prompt alone has nothing to combine, and every other call is as before.
            combined_kw = {"others": ()} if req.te_combined_read and has_neg else {}
            with torch.no_grad():
                with phases.phase("encode") as entry:
                    encoded = self._encode(
                        req.prompt, phases, images=vision_images, has_cond=has_cond,
                        has_audio=encode_audio, refs=self._te_references(ref_media), **neg_kw, **te_kw,
                        **combined_kw,
                    )
                    if combined_kw:
                        encoded = encoded[:-1]   # no other clip: its prepared list is empty
                    if has_neg:
                        text_hidden, text_tags, negative_hidden = encoded
                    else:
                        text_hidden, text_tags = encoded
                    del encoded
                    entry["text_tokens"] = int(text_hidden.shape[0])
                    if has_neg:
                        entry["negative_tokens"] = int(negative_hidden.shape[0])
                cond_clean = None
                ref_rows = None
                # ONE video encoder for the key frames and the picture / video
                # references: built by the first of the two phases that needs it,
                # dropped once the references are encoded. Without a visual
                # reference ``_encode_image`` builds and drops its own, as before.
                visual_refs = any(m["kind"] != "audio" for m in ref_media)
                video_enc = None
                if canvases:
                    with phases.phase("image_encode") as entry:
                        if visual_refs:
                            video_enc = self._build_video_encoder()
                        cond_clean = self._encode_image(canvases, entry, 4 + int(has_neg), encode_total, enc=video_enc)
                        entry["vision_tokens"] = int(phases.data["encode"].get("te_read", {}).get("vision_tokens", 0))
                        entry["canvas"] = [int(req.width), int(req.height)]
                        entry["source_size"] = source_size
                del canvases, vision_images
                if ref_media:
                    with phases.phase("reference_encode") as entry:
                        if visual_refs and video_enc is None:
                            video_enc = self._build_video_encoder()
                        te_refs = phases.data["encode"].get("te_read", {}).get("references", [])
                        index = 3 + int(bool(cond_clean is not None)) + 1 + int(has_neg)
                        ref_rows = self._encode_references(ref_media, entry, index, encode_total, video_enc, te_refs)
                        video_enc = None
                        _free_cuda()
                    del ref_media
                    counts = {kind: sum(1 for s, _r in ref_rows if s.kind == kind) for kind in REFERENCE_KINDS}
                    references_summary = {
                        "pictures": counts["picture"], "videos": counts["video"], "audios": counts["audio"],
                    }
                audio_fix = None
                if encode_audio:
                    with phases.phase("audio_encode") as entry:
                        clean_audio = self._encode_audio(wave, a_lat, entry, encode_total, encode_total)
                    a2v["encoded_samples"] = entry["encoded_samples"]
                    a2v["encoder_tensors"] = entry["encoder_tensors"]
                    audio_fix = (clean_audio, torch.full((a_lat,), 1.0 - strength, dtype=torch.float32))
                    del clean_audio
                video_fix = None
                op_te_a = 0
                if op is not None:
                    # The source alone at the 32-aligned box (the gaps mirrored), placed
                    # on the canvas latent; its tokens inside the kept rectangle are fixed.
                    from engine_h3.outpaint_geometry import aligned_frames  # noqa: PLC0415

                    with phases.phase("source_encode") as entry:
                        entry["source_size"] = [op_geom.source_w, op_geom.source_h]
                        entry["aligned"] = [op_geom.x0, op_geom.y0, op_geom.x1, op_geom.y1]
                        aligned_u8 = aligned_frames(op_frames, op_geom)
                        clean_bbox, clean_op_a = self._encode_source_tail(
                            aligned_u8, op_wave, entry, 4 + int(has_neg), encode_total,
                        )
                        del aligned_u8
                    video_fix, audio_fix = OH.outpaint_fix(
                        clean_bbox, clean_op_a, op_geom, op_strength, latent_frames(int(req.num_frames)), a_lat,
                    )
                    if ip is not None:
                        # The geometry's values (the gaps' tokens generated) maxed with the mask's.
                        video_fix = IH.apply_inpaint_tokens(video_fix, ip_values_np)
                        ip_values = video_fix[1]
                        ip_values_np = None
                    op_te_a = 0 if clean_op_a is None else int(clean_op_a.shape[2])
                    del clean_bbox, clean_op_a
                    if ip is None:
                        outpaint_record["audio_latents_encoded"] = op_te_a
                    if op_wave is not None and op_strength < 1.0:
                        op_wave = None   # kept only to be muxed at strength 1.0
                    if ip is None:
                        self._log(
                            "outpaint: fixed rows from the source video "
                            f"({op_geom.fixed_count} tokens x {latent_frames(int(req.num_frames))} latent frames; "
                            f"audio_strength={op_strength}, audio latents encoded {op_te_a})"
                        )
                    else:
                        self._log(
                            "inpaint: fixed rows from the source video "
                            f"(fixed {int((ip_values == 0).sum())} / generated {int((ip_values == 1).sum())} tokens "
                            f"over {int(ip_values.shape[0])} latent frames; "
                            f"audio_strength={op_strength}, audio latents encoded {op_te_a})"
                        )
                # Only an Outpainting job passes the keys: every other job's call is the same as before.
                op_kw = (
                    {"video_fix": video_fix, "video_inject_clean": float(OH.OUTPAINT_INJECT_CLEAN)}
                    if op is not None else {}
                )
                # Only a pi-H3 job passes the keys (the same way).
                pi_capture: dict = {}
                pi_kw = {"pi_capture": pi_capture, "pi_record": pi_record} if pi is not None else {}
                # Only a Spark-H3 job passes the keys (the same way).
                spark_kw = {"spark": spark, "spark_clip_record": spark_clip_record} if spark is not None else {}
                with phases.phase("denoise") as entry:
                    video_lat, audio_lat, prefetch_used = self._denoise(
                        req, text_hidden, text_tags, phases, entry,
                        cond_clean=cond_clean, cond_frame_idx=cond_frame_idx, keep=keep,
                        lora_report=lora_report, audio_fix=audio_fix, refs=ref_rows,
                        negative_hidden=negative_hidden, vsf_scale=float(req.vsf_scale), vsf_report=vsf_report,
                        **op_kw, **pi_kw, **spark_kw,
                    )
                if op is not None:
                    OH.check_outpaint_fixed(video_lat, video_fix, audio_lat, audio_fix, op_strength, op_te_a)
                del text_hidden, text_tags, cond_clean, audio_fix, ref_rows, negative_hidden, video_fix, op_kw
                _free_cuda()
                composite_kw: dict = {}
                if op is not None:
                    from engine_h3.outpaint_geometry import composite, feather_weights  # noqa: PLC0415

                    weights = feather_weights(op_geom, int(op.feather_px)) if ip is None else None

                    def paste_back(frames_t: torch.Tensor) -> torch.Tensor:
                        # The decoded CPU uint8 tensor, written in place through numpy.
                        frames_t = frames_t.contiguous()
                        if ip is None:
                            composite(frames_t.numpy(), op_frames, weights, op_geom)
                        else:
                            from engine_h3.inpaint_geometry import compose_inpaint  # noqa: PLC0415

                            compose_inpaint(frames_t.numpy(), op_frames, ip_chunk_blocks, op_geom, int(op.feather_px))
                        return frames_t

                    composite_kw = {"composite": paste_back}
                    if ip is not None:
                        # Inpainting: the canvas is cut back to the source size after the paste-back.
                        composite_kw["crop_to"] = (op_geom.source_h, op_geom.source_w)
                if pi is not None:
                    # pi-H3: the frames come from the DWD head (never the video decoder).
                    composite_kw["dwd"] = {"path": pi.path, "features": pi_capture.pop("features")}
                if sol is not None:
                    # Sol-H3-VAE: the start's decision; only such a job passes the key.
                    composite_kw["sol"] = sol
                del pi_capture
                with phases.phase("decode") as entry:
                    # Strength 1.0 keeps the audio latents as they are: the mp4
                    # gets the source waveform itself, not its decoded copy.
                    source_wave = wave if (wave is not None and strength == 1.0) else None
                    if op is not None:
                        source_wave = op_wave if op_strength == 1.0 else None
                    size_bytes = self._decode(
                        req, video_lat, audio_lat, entry, keep=keep, source_wave=source_wave, **composite_kw,
                    )
                    if source is not None:
                        # Only for an A2V job: every other job's decode record is unchanged.
                        entry["audio_output"] = "original" if source_wave is not None else "decoded"
                        a2v["audio_output"] = entry["audio_output"]
                        a2v["muxed_audio_samples"] = entry.get("audio_samples")
                    if op is not None:
                        op_audio_output = (
                            "original" if source_wave is not None else "decoded" if op_te_a > 0 else "generated"
                        )
                        if ip is None:
                            outpaint_record["audio_output"] = op_audio_output
                        else:
                            from engine_h3.inpaint_geometry import chunk_ranges  # noqa: PLC0415

                            # The self-check passed before the decode (check_outpaint_fixed).
                            inpaint_rec = IH.inpaint_record(
                                op_geom, ip_values, chunks=chunk_ranges(int(req.num_frames)),
                                audio_strength=op_strength, source_had_audio=bool(op_info["source_had_audio"]),
                                audio_latents_encoded=op_te_a, audio_output=op_audio_output,
                                feather_px=int(op.feather_px), inject_clean=float(OH.OUTPAINT_INJECT_CLEAN),
                                mask_proof=ip_proof, cropped_to=entry.get("cropped_to"),
                            )
                    del source_wave
                    if pi is not None:
                        pi_record["dwd"] = {
                            "chunks": len(entry.get("dwd", {}).get("chunks", [])),
                            "seconds": entry.get("dwd", {}).get("seconds"),
                        }
                # The source pixels are held until the paste-back is done.
                del video_lat, audio_lat, wave, op_frames, op_wave, composite_kw, ip_chunk_blocks, ip_values
            ok = True
        finally:
            # First, so a raise below cannot skip it.
            self._ref_latents.end(ok)
            self._te_conditioning.end(ok)
            if not (ok and keep):
                # No key (the LTX contract: kept only while the key is true), or a
                # failed job: whatever is kept goes now.
                self.release_resident()
            # Also after a failed job: the VRAM it reserved would otherwise stay
            # cached until the next job's encode, competing with AviUtl2's preview.
            _free_cuda()
        mem = _mem_gib()
        h3 = {"phases": phases.data, "quant_backends": _backend_summary(self.quant_backends)}
        if req.loras:
            h3["loras"] = lora_report   # only for a LoRA job: the LoRA-off payload is unchanged
        if req.source_audio is not None:
            h3["a2v"] = a2v             # only for an A2V job, the same way
        if references_summary is not None:
            h3["references"] = references_summary   # only for a Ref2VA job, the same way
        if req.negative_prompt.strip():
            h3["vsf"] = vsf_report      # only for a VSF job, the same way
        if req.outpaint is not None:
            h3["outpaint"] = outpaint_record   # only for an Outpainting job, the same way
        if req.inpaint is not None:
            h3["inpaint"] = inpaint_rec        # only for an Inpainting job, the same way
        extra: dict = {}
        if pi is not None:
            h3["pi_h3"] = pi_record             # only for a pi-H3 job, the same way
            extra["pi_h3_used"] = pi_record.get("choice")
        if req.sol_vae is not None:
            # only for a sol_vae job, the same way
            extra["sol_vae_used"], h3["sol_vae"] = sol_record(phases.data.get("decode", {}))
        if spark is not None:
            # only for a spark_h3 job, the same way
            extra["spark_h3_used"], h3["spark_h3"] = spark_record(spark, [spark_clip_record])
        return {
            "seed_used": int(req.seed),
            "sampler": self.sampler,
            "num_inference_steps": int(req.num_inference_steps),
            "shift_video": float(req.shift_video),
            "shift_audio": float(req.shift_audio),
            "peak_vram_mb": phases.peak_alloc_mib if phases.cuda else None,
            "peak_vram_reserved_mb": phases.peak_reserved_mib if phases.cuda else None,
            "rss_peak_gib": mem.get("rss_peak"),
            "commit_gib": mem.get("commit"),
            "commit_peak_gib": mem.get("commit_peak"),
            "seconds": round(time.perf_counter() - started, 2),
            "num_frames": int(req.num_frames),
            "frame_rate": int(req.frame_rate),
            "width": int(req.width),
            "height": int(req.height),
            "size_bytes": int(size_bytes),
            "attention_used": self._attention_for(req),
            "block_swap_prefetch_used": prefetch_used,
            "keep_resident_used": "on" if keep else "off",
            "vram16_mode_used": "on" if req.vram16_mode else "off",
            "images_used": len(req.images or ()),
            **extra,
            "h3": h3,
        }

    def _attention_for(self, req: H3GenerateRequest) -> str:
        return req.attention_backend or self.options.attention_backend

    def _prefetch_for(self, req: H3GenerateRequest | None) -> bool:
        if req is None or req.block_swap_prefetch is None:
            return bool(self.options.block_swap_prefetch)
        return bool(req.block_swap_prefetch)

    # -- stage 1: encode ---------------------------------------------------------

    def _encode(
        self, prompt: str, phases: _Phases, images=(), *, has_cond: bool, has_audio: bool = False,
        refs=None, negative_prompt: str | None = None, te_keys=None, others=None, prepared=None,
    ) -> tuple[torch.Tensor, ...]:
        """The text encoder's one forward (two with a negative prompt).
        ``images``: the canvases the vision tower reads (the first / last key
        frame); ``has_cond``: whether the job has any key frame at all;
        ``has_audio``: whether it encodes a source audio (A2V); ``refs``: the
        Ref2VA references as the text encoder takes them (``RefMedia``, in
        presentation order; None / empty = none, and then the encoder is called
        exactly as before). Together they decide the stage's step count.

        ``negative_prompt`` (VSF, 台帳 §1-127): None = none, and the result is
        ``(hidden, tags)`` as before; otherwise a second forward on the text
        alone (no image, no reference) follows the positive one and the result
        is ``(hidden, tags, negative_hidden)``. Its read report is kept under
        ``te_read_negative``; ``te_read`` stays the positive forward's.

        ``te_keys`` (``keep_text_conditioning``, 台帳 §1-298; only such a job
        passes it): ``(positive key or None, negative key or None)``. Each side
        with a key is looked up in the held conditioning first; only a side that
        misses goes through the text encoder (none missing: the encoder is
        neither built nor loaded) and is put there as it is handed over. The
        progress lines are the same either way. A hit side's ``te_read`` /
        ``te_read_negative`` carries the held numbers only (:data:`TE_COUNT_FIELDS`);
        the encode record gains ``te_cache`` and ``conditioning_sha256``.

        The result is returned on the CPU, so no text encoder tensor stays in a
        GPU segment; the denoise moves it with ``.to(dev)`` when it uses it.

        ``others`` / ``prepared`` (``te_combined_read``, 台帳 1-303 方向 B; only such a
        job passes one of them, see :meth:`_encode_combined`): ``others`` a sequence of
        :class:`H3TextItem` (the chain's later clips; empty for a single job), and the
        result gains a last element, the list of :class:`H3PreparedText` for them in
        that order; ``prepared`` an :class:`H3PreparedText` made by clip 0's call, and
        the result is ``(hidden, tags)`` as before."""
        if others is not None or prepared is not None:
            return self._encode_combined(
                prompt, phases, images, has_cond=has_cond, has_audio=has_audio, refs=refs,
                negative_prompt=negative_prompt, te_keys=te_keys, others=others, prepared=prepared,
            )
        from engine_h3.text_encoder import H3TextEncoder  # noqa: PLC0415

        images = list(images)
        refs = list(refs or ())
        # A job with any key frame adds a further step to the same stage: the
        # key frames' VAE encode (also when none of them goes to the vision
        # tower, so a middle-only job never shows 3/3 then 4/4); a Ref2VA job
        # adds one for the references' encode, an A2V job one more after it,
        # the source audio's encode.
        has_neg = negative_prompt is not None
        neg_hidden = None
        pos_key, neg_key = te_keys if te_keys is not None else (None, None)
        held = None if pos_key is None else self._te_conditioning.get(pos_key)
        neg_held = None if neg_key is None else self._te_conditioning.get(neg_key)
        record = phases.data["encode"]
        run_te = held is None or (has_neg and neg_held is None)
        if run_te:
            te = H3TextEncoder(self.paths.text_encoder, self.paths.tokenizer_dir, device=self.device)
        total = encode_steps(has_cond=has_cond, has_audio=has_audio, has_refs=bool(refs), has_neg=has_neg)
        self._progress("encode", 0, total)
        if run_te:
            try:
                info = te.load()
                record["te"] = info
                phases.mark("encode", "after_load")
                self._progress("encode", 1, total)
                if held is not None:
                    hidden, tags, counts = held
                    record["te_read"] = dict(counts)
                else:
                    if refs:
                        hidden, tags = te.encode(prompt, images=images, refs=refs)
                    else:
                        hidden, tags = te.encode(prompt, images=images)
                    hidden, tags = hidden.to("cpu"), tags.to("cpu")
                    record["te_read"] = te.read_report
                    if pos_key is not None:
                        self._te_conditioning.put(pos_key, (hidden, tags, _te_counts(te.read_report)))
                self._progress("encode", 2, total)
                if has_neg:
                    if neg_held is not None:
                        neg_hidden, counts = neg_held
                        record["te_read_negative"] = dict(counts)
                    else:
                        neg_hidden, _ = te.encode(negative_prompt)
                        neg_hidden = neg_hidden.to("cpu")
                        record["te_read_negative"] = te.read_report
                        if neg_key is not None:
                            self._te_conditioning.put(neg_key, (neg_hidden, _te_counts(te.read_report)))
                    self._progress("encode", 3, total)
            finally:
                te.release()
                del te
                _free_cuda()
            phases.mark("encode", "after_release")
        else:
            # Every side held: no text encoder at all; the same progress lines.
            hidden, tags, counts = held
            record["te_read"] = dict(counts)
            self._progress("encode", 1, total)
            self._progress("encode", 2, total)
            if has_neg:
                neg_hidden, counts = neg_held
                record["te_read_negative"] = dict(counts)
                self._progress("encode", 3, total)
        if te_keys is not None:
            # A side without a key was never looked up: no entry for it (as latent_cache).
            record["te_cache"] = {}
            if pos_key is not None:
                record["te_cache"]["positive"] = "miss" if held is None else "hit"
            record["conditioning_sha256"] = {"positive": tensor_sha256(hidden), "tags": tensor_sha256(tags)}
            if has_neg:
                if neg_key is not None:
                    record["te_cache"]["negative"] = "miss" if neg_held is None else "hit"
                record["conditioning_sha256"]["negative"] = tensor_sha256(neg_hidden)
        self._progress("encode", 3 + int(has_neg), total)
        self._log(
            f"encode: {hidden.shape[0]} text tokens"
            + (f" (with {len(images)} key frame vision block(s))" if images else "")
            + (f" (with {len(refs)} reference(s))" if refs else "")
            + (f" (negative prompt: {neg_hidden.shape[0]} tokens)" if has_neg else "")
            + (f" (conditioning cache: {record['te_cache']})" if te_keys is not None else "")
        )
        if has_neg:
            return hidden, tags, neg_hidden
        return hidden, tags

    def _encode_combined(
        self, prompt: str, phases: _Phases, images, *, has_cond: bool, has_audio: bool, refs,
        negative_prompt: str | None, te_keys, others, prepared,
    ) -> tuple:
        """:meth:`_encode` with ``te_combined_read`` (台帳 1-303 方向 B).

        ``others`` given (clip 0 of a chain; ``()`` for a single job): the items are
        this call's positive, then ``others``, then the negative. Each item with a key
        is looked up in the held conditioning (a key already seen in this call is
        computed once, the later ones are ``"hit"``); the rest go through the text
        encoder: two or more in one ``encode_many``, one through ``encode`` (as before),
        none: no text encoder at all. What misses is put as :meth:`_encode` puts it.
        ``te_read`` / ``te_read_negative``: ``encode``'s read report as before, or the
        numbers only (:data:`TE_COUNT_FIELDS`) for a held item and for an
        ``encode_many`` item; ``te_combined`` (only after ``encode_many``) carries the
        read, its seconds, the prefetch's numbers and the share decision by clip number (0 = this call's
        positive, ``i`` = ``others[i - 1]``; the negative is counted in ``items``
        only). The progress lines are :meth:`_encode`'s.

        ``prepared`` given (a later clip): no text encoder and no lookup; the held
        values and their record, with the progress lines of a held job.
        """
        from engine_h3.text_encoder import H3TextEncoder  # noqa: PLC0415

        images = list(images)
        refs = list(refs or ())
        has_neg = negative_prompt is not None
        record = phases.data["encode"]
        total = encode_steps(has_cond=has_cond, has_audio=has_audio, has_refs=bool(refs), has_neg=has_neg)
        pos_key, neg_key = te_keys if te_keys is not None else (None, None)
        neg_hidden = None
        if prepared is not None:
            if others is not None or has_neg:
                raise RuntimeError("H3 encode: prepared conditioning comes without others and a negative prompt")
            self._progress("encode", 0, total)
            hidden, tags = prepared.hidden, prepared.tags
            record["te_read"] = dict(prepared.te_read)
            self._progress("encode", 1, total)
            self._progress("encode", 2, total)
            pos_state = prepared.te_cache
            neg_state = None
            prepared_out = None
        else:
            # (kind, prompt, images, refs, key) per item: this call's positive, the others, the negative.
            entries = [("positive", prompt, images, refs, pos_key)]
            entries += [("positive", o.prompt, list(o.images), list(o.refs), o.key) for o in others]
            if has_neg:
                entries.append(("negative", negative_prompt, [], [], neg_key))
            values: list = [None] * len(entries)   # (hidden, tags or None, counts)
            reads: list = [None] * len(entries)    # the te_read record of each
            states: list = [None] * len(entries)   # "hit" / "miss" (None: no key)
            compute: list[int] = []
            first: dict = {}
            dup: dict[int, int] = {}
            for idx, (kind, _p, _im, _rf, key) in enumerate(entries):
                if key is not None:
                    if key in first:              # the same key again: computed (or held) once
                        dup[idx] = first[key]
                        states[idx] = "hit"
                        continue
                    first[key] = idx
                    held = self._te_conditioning.get(key)
                    if held is not None:
                        values[idx] = (held[0], held[1], held[2]) if kind == "positive" else (held[0], None, held[1])
                        reads[idx] = dict(values[idx][2])
                        states[idx] = "hit"
                        continue
                    states[idx] = "miss"
                compute.append(idx)
            te_report = None
            if compute:
                te = H3TextEncoder(self.paths.text_encoder, self.paths.tokenizer_dir, device=self.device)
            self._progress("encode", 0, total)
            if compute:
                try:
                    info = te.load()
                    record["te"] = info
                    phases.mark("encode", "after_load")
                    self._progress("encode", 1, total)
                    if len(compute) >= 2:
                        outs, counts, te_report = te.encode_many(
                            [(entries[i][1], entries[i][2], entries[i][3]) for i in compute],
                        )
                        for i, (h, t), c in zip(compute, outs, counts):
                            values[i] = (h, t if entries[i][0] == "positive" else None, _te_counts(c))
                            reads[i] = _te_counts(c)
                        del outs, counts
                    else:
                        i = compute[0]
                        kind, p, im, rf, _key = entries[i]
                        if kind == "negative":
                            h, t = te.encode(p)
                            h, t = h.to("cpu"), None
                        else:
                            h, t = te.encode(p, images=im, refs=rf) if rf else te.encode(p, images=im)
                            h, t = h.to("cpu"), t.to("cpu")
                        values[i] = (h, t, _te_counts(te.read_report))
                        reads[i] = te.read_report
                        del h, t
                    for i in compute:
                        key = entries[i][4]
                        if key is not None:
                            h, t, c = values[i]
                            self._te_conditioning.put(key, (h, t, c) if entries[i][0] == "positive" else (h, c))
                    self._progress("encode", 2, total)
                    if has_neg:
                        self._progress("encode", 3, total)
                finally:
                    te.release()
                    del te
                    _free_cuda()
                phases.mark("encode", "after_release")
            else:
                # Every item held: no text encoder at all; the same progress lines.
                self._progress("encode", 1, total)
                self._progress("encode", 2, total)
                if has_neg:
                    self._progress("encode", 3, total)
            for i, j in dup.items():
                values[i] = values[j]
                reads[i] = dict(values[j][2])
            hidden, tags = values[0][0], values[0][1]
            record["te_read"] = reads[0]
            if has_neg:
                neg_hidden = values[-1][0]
                record["te_read_negative"] = reads[-1]
            if te_report is not None:
                # Positions in the encode_many call -> clip numbers (the negative has none).
                clip_of = {pos: i for pos, i in enumerate(compute) if entries[i][0] == "positive"}
                record["te_combined"] = {
                    "items": int(te_report["items"]),
                    "read_gib": te_report["read_gib"],
                    "read_seconds": te_report["read_seconds"],
                    "layers_read": te_report["layers_read"],
                    "prefetch_layers": te_report["prefetch_layers"],
                    "prefetch_wait_seconds": te_report["prefetch_wait_seconds"],
                    "prefetch_bg_read_seconds": te_report["prefetch_bg_read_seconds"],
                    "encode_seconds": te_report["encode_seconds"],
                    "shared": [
                        {"reference_rows": int(g["reference_rows"]),
                         "clips": [clip_of[k] for k in g["items"] if k in clip_of]}
                        for g in te_report["shared"]
                    ],
                    "not_shared": [
                        {"clip": clip_of[e["item"]], "reason": e["reason"]}
                        for e in te_report["not_shared"] if e["item"] in clip_of
                    ],
                }
            pos_state = states[0]
            neg_state = states[-1] if has_neg else None
            n_others = len(entries) - 1 - int(has_neg)
            prepared_out = [
                H3PreparedText(values[i][0], values[i][1], reads[i], states[i]) for i in range(1, 1 + n_others)
            ]
            del values, reads
        if te_keys is not None:
            # A side without a key was never looked up: no entry for it (as _encode).
            record["te_cache"] = {}
            if pos_state is not None:
                record["te_cache"]["positive"] = pos_state
            record["conditioning_sha256"] = {"positive": tensor_sha256(hidden), "tags": tensor_sha256(tags)}
            if has_neg:
                if neg_state is not None:
                    record["te_cache"]["negative"] = neg_state
                record["conditioning_sha256"]["negative"] = tensor_sha256(neg_hidden)
        self._progress("encode", 3 + int(has_neg), total)
        self._log(
            f"encode: {hidden.shape[0]} text tokens"
            + (f" (with {len(images)} key frame vision block(s))" if images else "")
            + (f" (with {len(refs)} reference(s))" if refs else "")
            + (f" (negative prompt: {neg_hidden.shape[0]} tokens)" if has_neg else "")
            + (f" (conditioning cache: {record['te_cache']})" if te_keys is not None else "")
            + (f" (combined read: {record['te_combined']['items']} prompts)" if "te_combined" in record else "")
        )
        result = (hidden, tags, neg_hidden) if has_neg else (hidden, tags)
        if others is None:
            return result
        return (*result, prepared_out)

    def _build_video_encoder(self):
        """The video VAE's encoder, built for this job only in float32 (never kept)."""
        from engine_h3.video_vae import H3VideoEncoder  # noqa: PLC0415

        return H3VideoEncoder.from_file(self.paths.video_vae, device=self.device, dtype=torch.float32)

    def _encode_image(self, images, entry: dict, index: int, total: int, enc=None) -> torch.Tensor:
        """The key frames (in order) -> their clean condition rows ``[K * grid, 96]``
        float32 on the device, one block of ``grid`` rows per key frame.

        The video VAE's encoder is built once for this job only, in float32,
        encodes the frames one at a time, and is dropped before the DiT is
        built -- it is never kept. ``enc``: an encoder the caller built and
        will drop (shared with the Ref2VA references); None builds one here and
        drops it before returning. ``index`` / ``total``: this step of the
        ``encode`` stage and the stage's step count.
        """
        from engine_h3.dit import patchify_video  # noqa: PLC0415
        from engine_h3.image_cond import canvas_to_tensor  # noqa: PLC0415

        blocks: list[torch.Tensor] = []
        own = enc is None
        if own:
            enc = self._build_video_encoder()
        try:
            for image in images:
                z = enc.encode(canvas_to_tensor(image).to(self.device), tiled=True)   # [1, 24, 1, H/16, W/16] f32
                if tuple(z.shape[:3]) != (1, 24, 1):
                    raise RuntimeError(f"image encode: unexpected latent shape {list(z.shape)}")
                blocks.append(patchify_video(z.float()))
                entry["latent_shape"] = [int(v) for v in z.shape]
                del z
        finally:
            del enc
            if own:
                _free_cuda()
        rows = torch.cat(blocks, dim=0)
        self._progress("encode", index, total)
        return rows

    # -- Ref2VA references (台帳 §1-107) ------------------------------------------

    def _read_references(self, req: H3GenerateRequest) -> list[dict]:
        """Read every reference's media on the CPU, before any model is loaded.

        Returns one dict per reference in :func:`ordered_references` order:
        ``{"kind", "slot", "info"}`` plus ``image`` ([1, 3, 1, h, w] f32, picture),
        ``frames`` (uint8 [F, h, w, 3]) and ``pairs`` (video), or ``wave``
        ([2, N] f32 at 32 kHz, audio). A file that cannot be used is refused
        here with a Japanese ``ValueError``.

        ``keep_reference_latents`` (台帳 §1-297): each item also gets ``key``,
        the reference latents' key ``(identity, extent)``; the identity is
        stat'ed BEFORE the file is read (a file replaced while it is read is
        then held under its old identity), the extent is what was read (a
        picture's resized ``(w, h)``, a video's used frames, an audio's
        samples). A file that cannot be stat'ed gets no key.

        ``keep_text_conditioning`` (台帳 §1-298): each picture / video item also
        gets ``te_identity``, its identity stat'ed at the same point (None when
        it cannot be); apart from ``key``, whose rule is unchanged
        (``te_positive_key`` builds the conditioning's key from it).
        """
        refs = ordered_references(req.references)
        if not refs:
            return []
        from engine_h3.reference import (  # noqa: PLC0415
            REF_CLIP_MAX_SEC,
            load_reference_image,
            qwen_pairs,
            read_reference_video,
        )

        keep_latents = bool(req.keep_reference_latents)
        keep_te = bool(req.keep_text_conditioning)
        media: list[dict] = []
        for ref in refs:
            kind, slot = str(ref.kind), int(ref.slot)
            item: dict = {"kind": kind, "slot": slot}
            identity = None
            te_wants = keep_te and kind != "audio"   # an audio's card is all the text encoder reads
            if keep_latents or te_wants:
                try:
                    identity = RC.media_identity(kind, ref.path)
                except OSError:
                    identity = None
            if te_wants:
                item["te_identity"] = identity
            if kind == "picture":
                item["image"], item["info"] = load_reference_image(ref.path, int(req.width), int(req.height))
            elif kind == "video":
                frames, info = read_reference_video(ref.path, num_frames=int(req.num_frames), max_sec=ref.max_sec)
                item["frames"], item["info"] = frames, info
                item["pairs"] = tuple(qwen_pairs(frames))
            else:
                from engine_h3.source_audio import load_source_waveform  # noqa: PLC0415

                sec = REF_CLIP_MAX_SEC if ref.max_sec is None else min(float(ref.max_sec), REF_CLIP_MAX_SEC)
                read = max(1, int(sec * AUDIO_SAMPLE_RATE))
                wave, info = load_source_waveform(ref.path, keep_samples=1, read_samples=read)
                if int(wave.shape[-1]) < AUDIO_HOP:
                    raise ValueError(
                        f"参照音声が短すぎます（{int(wave.shape[-1])} サンプル。"
                        f"{AUDIO_HOP} サンプル（0.025 秒）以上が必要です）: {ref.path}"
                    )
                item["wave"], item["info"] = wave, info
            if keep_latents and identity is not None:
                if kind == "picture":
                    extent = tuple(int(v) for v in item["info"]["size"])
                elif kind == "video":
                    extent = int(item["info"]["used_frames"])
                else:
                    extent = int(item["wave"].shape[-1])
                item["key"] = (identity, extent)
            media.append(item)
        return media

    @staticmethod
    def _te_references(media: list[dict]) -> list:
        """The read references as the text encoder takes them (``RefMedia``, same order)."""
        if not media:
            return []
        from engine_h3.text_encoder import RefMedia  # noqa: PLC0415

        out = []
        for item in media:
            if item["kind"] == "picture":
                out.append(RefMedia("picture", item["slot"], image=item["image"]))
            elif item["kind"] == "video":
                out.append(RefMedia("video", item["slot"], pairs=item["pairs"]))
            else:
                out.append(RefMedia("audio", item["slot"]))
        return out

    def _encode_references(
        self, media: list[dict], entry: dict, index: int, total: int, video_enc, te_refs=(),
    ) -> list:
        """The references -> ``[(RefShape, clean rows f32 on the CPU)]`` in the same order.

        Picture: one latent frame through the key frames' path ``[1, 24, 1, lh, lw]``;
        video: ``encode_clips`` (17 frames at a time to the device); both
        patchified like video rows. Audio: the audio VAE's encoder (built once
        here for this job only, float32, dropped before returning), cut to
        ``rt = ceil(samples / 800)`` latents, packed like audio rows.
        ``video_enc``: the job's one video encoder (the caller drops it); None
        when there is no picture / video reference. ``te_refs``: the text
        encoder's per-reference report (``vision_tokens``). Writes
        ``entry["references"]``: one record per reference.

        An item with a ``key`` (``keep_reference_latents``, 台帳 §1-297) is
        looked up in the reference latents first: a hit hands over the held
        ``(RefShape, rows)`` as they are (nothing is encoded; the record is
        filled from the read media and the held shape); a miss is encoded as
        above and the very value handed over is put there once its rows are
        checked. Its record gains ``latent_cache`` ("hit" / "miss").
        """
        from engine_h3.dit import audio_to_rows, patchify_video  # noqa: PLC0415
        from engine_h3.rope import RefShape  # noqa: PLC0415

        tokens = {(r.get("kind"), int(r.get("slot", 0))): r.get("vision_tokens") for r in te_refs or ()}
        records: list[dict] = []
        out: list = []
        audio_enc = None
        try:
            for item in media:
                started = time.perf_counter()
                kind, slot, info = item["kind"], item["slot"], item["info"]
                record: dict = {"kind": kind, "slot": slot}
                key = item.get("key")
                held = None if key is None else self._ref_latents.get(key)
                if held is not None:
                    shape, rows = held
                elif kind == "picture":
                    z = video_enc.encode(item["image"].to(self.device), tiled=True)   # [1, 24, 1, lh, lw]
                    if z.dim() != 5 or tuple(z.shape[:3]) != (1, 24, 1):
                        raise RuntimeError(f"reference encode: unexpected picture latent shape {list(z.shape)}")
                    shape = RefShape.picture(int(z.shape[3]), int(z.shape[4]))
                    rows = patchify_video(z.float()).cpu()
                    del z
                elif kind == "video":
                    z = video_enc.encode_clips(item["frames"], device=self.device, tiled=True)   # [1, 24, vt, lh, lw]
                    if z.dim() != 5 or tuple(z.shape[:2]) != (1, 24):
                        raise RuntimeError(f"reference encode: unexpected video latent shape {list(z.shape)}")
                    shape = RefShape.video(int(z.shape[2]), int(z.shape[3]), int(z.shape[4]))
                    rows = patchify_video(z.float()).cpu()
                    del z
                else:
                    if audio_enc is None:
                        from engine_h3.audio_vae import H3AudioEncoder  # noqa: PLC0415

                        audio_enc = H3AudioEncoder.from_file(self.paths.audio_vae, device=self.device)
                    wave = item["wave"]
                    rt = math.ceil(int(wave.shape[-1]) / AUDIO_HOP)   # >= 1: _read_references refused < 800 samples
                    z = audio_enc.encode(wave.to(device=self.device, dtype=torch.float32))
                    if z.dim() != 3 or tuple(z.shape[:2]) != (2, 32) or int(z.shape[2]) < rt:
                        raise RuntimeError(f"reference encode: unexpected audio latent shape {list(z.shape)} for {rt} latents")
                    shape = RefShape.audio(rt)
                    rows = audio_to_rows(z[:, :, :rt].to(torch.float32)).cpu()
                    del z
                # The record: from the read media and the shape (encoded now or held).
                if kind == "picture":
                    record.update({
                        "source_size": list(info["source_size"]), "size": list(info["size"]),
                        "vision_tokens": tokens.get((kind, slot)),
                    })
                elif kind == "video":
                    record.update({
                        "source_frames": int(info["source_frames"]), "used_frames": int(info["used_frames"]),
                        "latent_t": int(shape.vt), "pairs": len(item["pairs"]),
                    })
                else:
                    record.update({"samples": int(item["wave"].shape[-1]), "latent_t": int(shape.rt)})
                if held is None:
                    shape.check()
                    if int(rows.shape[0]) != shape.rows:
                        raise RuntimeError(f"reference encode: {rows.shape[0]} rows for {shape}")
                    value = (shape, rows.to(torch.float32).contiguous())
                    if key is not None:
                        self._ref_latents.put(key, value)
                else:
                    value = held
                record["rows"] = int(value[1].shape[0])
                record["seconds"] = round(time.perf_counter() - started, 2)
                if key is not None:
                    record["latent_cache"] = "miss" if held is None else "hit"
                records.append(record)
                out.append(value)
        finally:
            del audio_enc
            entry["references"] = records
        self._progress("encode", index, total)
        return out

    def _encode_audio(self, wave: torch.Tensor, a_lat: int, entry: dict, index: int, total: int) -> torch.Tensor:
        """The source waveform ``[2, N]`` float32 (32 kHz) -> its clean audio latents
        ``[2, 32, a_lat]`` float32 on the device (A2V, 台帳 §1-103).

        The first ``min(N, a_lat * 800 + 32000)`` samples are encoded (about one
        second past the video: the encoder's attention is causal, so only the
        convolutions' receptive field looks ahead) and the latents are cut to
        ``a_lat``. Same manners as :meth:`_encode_image`: the audio VAE's
        encoder is built for this job only, in float32, encodes once, and is
        dropped before the DiT is built -- it is never kept. ``index`` /
        ``total``: this step of the ``encode`` stage and the stage's step count.
        """
        from engine_h3.audio_vae import H3AudioEncoder  # noqa: PLC0415

        samples = min(int(wave.shape[-1]), int(a_lat) * AUDIO_HOP + AUDIO_SAMPLE_RATE)
        enc = H3AudioEncoder.from_file(self.paths.audio_vae, device=self.device)
        try:
            report = getattr(enc, "load_report", None)
            entry["encoder_tensors"] = None if report is None else int(report.loaded)
            z = enc.encode(wave[:, :samples].to(device=self.device, dtype=torch.float32))
        finally:
            del enc
            _free_cuda()
        if z.dim() != 3 or tuple(z.shape[:2]) != (2, 32) or int(z.shape[2]) < int(a_lat):
            raise RuntimeError(f"audio encode: unexpected latent shape {list(z.shape)} for {a_lat} latents")
        clean = z[:, :, :int(a_lat)].to(torch.float32).contiguous()
        entry["encoded_samples"] = int(samples)
        entry["latent_shape"] = [int(v) for v in z.shape]
        del z
        self._progress("encode", index, total)
        return clean

    # -- the chain's input video (video-to-video, 台帳 §1-121) --------------------

    def _encode_source_tail(
        self, frames_u8, wave: torch.Tensor | None, entry: dict, index: int, total: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The chain's input video tail -> its clean latents on the CPU, float32:
        ``(video [1, 24, T', lh, lw], audio [2, 32, freeze_ka] or None)``.

        ``frames_u8``: CPU uint8 ``[F, H, W, 3]`` already on the canvas
        (``engine_h3.source_tail.read_source_tail``); ``wave``: its waveform
        ``[2, N]`` at 32 kHz, or None when the file has no audio. The video goes
        through a video encoder built for this step only (``encode_clips``, one
        17-frame clip at a time on the device), dropped before returning, as
        the key frames' encoder. The audio: ``freeze_ka = min(round(F * 5/3),
        N // 800)`` latents through :meth:`_encode_audio` -- the floor on
        purpose, because the audio encoder pads the right end with zeros and a
        latent past the last whole hop would freeze partly silent audio. No
        audio, or less than one hop of it, gives None (the audio is generated
        freely). One step of the ``encode`` stage (``index`` of ``total``).
        Writes ``frames_read``, ``canvas``, ``latent_shape``,
        ``source_had_audio``, ``freeze_ka`` and ``encoded_samples`` into ``entry``.
        """
        num_frames = int(frames_u8.shape[0])
        enc = self._build_video_encoder()
        try:
            z = enc.encode_clips(frames_u8, device=self.device, tiled=True)   # [1, 24, T', lh, lw] f32
            want = (1, 24, latent_frames(num_frames))
            if z.dim() != 5 or tuple(z.shape[:3]) != want:
                raise RuntimeError(f"source encode: unexpected video latent shape {list(z.shape)}, expected {list(want)}")
            video = z.to(torch.float32).cpu().contiguous()
            entry["latent_shape"] = [int(v) for v in z.shape]
            del z
        finally:
            del enc
            _free_cuda()
        freeze_ka = 0 if wave is None else min(audio_latents(num_frames), int(wave.shape[-1]) // AUDIO_HOP)
        audio = None
        encoded_samples = 0
        if freeze_ka > 0:
            audio_entry: dict = {}
            audio = self._encode_audio(wave, freeze_ka, audio_entry, index, total).to(torch.float32).cpu().contiguous()
            encoded_samples = int(audio_entry["encoded_samples"])
        else:
            self._progress("encode", index, total)
        entry["frames_read"] = num_frames
        entry["canvas"] = [int(frames_u8.shape[2]), int(frames_u8.shape[1])]
        entry["source_had_audio"] = wave is not None
        entry["freeze_ka"] = int(freeze_ka)
        entry["encoded_samples"] = encoded_samples
        return video, audio

    # -- stage 2: denoise (progress ``stage1_denoise``) --------------------------

    def _build_dit(self, entry: dict):
        from engine.sft_quant.sft_reader import TORCH_DTYPES  # noqa: PLC0415
        from engine_h3.dit import H3DiT  # noqa: PLC0415
        from engine_h3.quant_linear import swap_in_int8_linears  # noqa: PLC0415
        from engine_h3.sft_load import load_streaming  # noqa: PLC0415

        # Re-read the header: the file may have been replaced since load, and
        # the offsets must be the ones of the file about to be streamed.
        header, cfg = h3_format.inspect_h3_dit(self.paths.transformer)
        self._dit_header, self._dit_cfg = header, cfg

        def bias_dtype_of(name: str) -> torch.dtype:
            info = header.tensors.get(f"{cfg.prefix}{name}.bias")
            return TORCH_DTYPES.get(info.dtype, torch.bfloat16) if info is not None else torch.bfloat16

        with torch.device("meta"):
            dit = H3DiT(cfg)
            swapped = swap_in_int8_linears(dit, cfg.quant, bias_dtype_of=bias_dtype_of, fp8_mode=self._fp8_mode)
        report = load_streaming(dit, self.paths.transformer, header, key_map=dit_key_map_for(cfg))
        # assign=True kept the file's dtypes; bring the non-island tensors to
        # the dtypes the forward expects (a no-op on the official file).
        dit.normalize_dtypes()
        dit.requires_grad_(False)
        dit.eval()
        entry["dit"] = {
            "quant_linears": swapped,
            "loaded_tensors": report.loaded,
            "loaded_gib": round(report.bytes / 2**30, 2),
            "read_seconds": report.seconds,
        }
        return dit, cfg

    @staticmethod
    def _unpatch_block_swap(dit) -> int:
        """Put every block's original ``forward`` back and drop the swap marker.

        ``BlockSwapService.release_installed()`` only lets go of its reference;
        the wrappers stay on the blocks, and installing again on the same DiT
        would wrap a wrapper (the synchronous path saves the CURRENT forward as
        the "original") or drive a torn-down prefetch engine. Same idea as LTX
        2.5's ``_unpatch_block_swap`` (engine25/gguf_transformer.py:1149-1177):
        touches no tensor, only the Python attribute and the shared module's
        own marker (imported, not changed).
        """
        from engine.transformer.block_swap_service import _BLOCK_SWAP_ATTR  # noqa: PLC0415

        cleaned = 0
        for block in dit.blocks:
            original = getattr(block, _BLOCK_SWAP_ATTR, None)
            if original is None:
                continue
            block.forward = original  # type: ignore[method-assign]
            delattr(block, _BLOCK_SWAP_ATTR)
            cleaned += 1
        return cleaned

    def _place_dit(
        self, dit, prefetch: bool | None = None, blocks_on_gpu: int | None = None
    ) -> tuple[object | None, str]:
        """Non-block tensors to the GPU; blocks stay on the CPU behind the swap service.

        Mirrors ``engine25/gguf_transformer.py:_place_transformer``: the blocks
        are skipped by module id, the service gets ``prefetch_requested`` BEFORE
        ``install`` (which reads it), and ``hold_arenas=True``: the ring is
        dropped by ``teardown_prefetch`` in ``_denoise``'s finally, before the
        decode, so it never sits under a peak outside the denoise (off, the
        peak is inside the denoise, as LTX 2.5's is; with VRAM 16GB mode on,
        the decode allocates more than the denoise, VERIFICATION_LOG §169.5).
        Any wrapper a
        kept DiT still wears is stripped first, so a job never wraps twice
        whatever the previous job's prefetch setting was.

        ``blocks_on_gpu``: this job's swap window (None = the load value). It is
        written to the one resident service before every ``install`` (which
        reads it), so a job's window never leaks into the next job.
        """
        from engine.transformer.block_swap_service import BlockSwapService  # noqa: PLC0415
        from engine_h3.sft_load import move_module_tree  # noqa: PLC0415

        self._unpatch_block_swap(dit)
        blocks = list(dit.blocks)
        n = int(self.options.blocks_on_gpu if blocks_on_gpu is None else blocks_on_gpu)
        if n <= 0 or n >= len(blocks):
            moved = move_module_tree(dit, self.device, skip=set())
            self._log(f"denoise: full residency ({moved} tensors to {self.device}; blocks_on_gpu={n})")
            return None, "off"
        skip = {id(m) for block in blocks for m in block.modules()}
        moved = move_module_tree(dit, self.device, skip=skip)
        self._log(f"denoise: {moved} non-block tensors to {self.device}; {len(blocks)} blocks stay on CPU")
        if self._swap_service is None:
            self._swap_service = BlockSwapService(blocks_on_gpu=n, device=self.device, hold_arenas=True)
        service = self._swap_service
        service.blocks_on_gpu = n
        service.prefetch_requested = bool(self.options.block_swap_prefetch if prefetch is None else prefetch)
        service.install(dit)
        return service, str(service.last_prefetch_used or "off")

    @staticmethod
    def _evict_text_modules(dit, keep: bool) -> str:
        """VRAM 16GB mode: the token refiner and ``condition_proj`` leave the GPU after ``refine_text``.

        Neither runs again in this job. A job that keeps the DiT parks them on
        the CPU (``_park_dit`` would anyway); any other job drops them to meta,
        since its DiT is released at the end of the job.
        """
        from engine_h3.sft_load import drop_to_meta, move_module_tree  # noqa: PLC0415

        modules = (dit.token_refiner, dit.condition_proj)
        if keep:
            for module in modules:
                move_module_tree(module, torch.device("cpu"), skip=set())
            return "cpu"
        for module in modules:
            drop_to_meta(module)
        return "meta"

    @staticmethod
    def _vram16_begin(dev, n_load: int, dit):
        """VRAM 16GB mode's set-up at the head of the denoise (before ``_place_dit``).

        Returns ``(plan, record, counters0, cap_set, blocks_on_gpu)``: the split
        plan, the ``h3.phases.denoise.vram16`` record, the allocator counters
        before the denoise (None off CUDA), whether the cap was set, and the
        job's swap window. On CUDA the allocator is capped (it binds this
        process only, 裁定 47); ``_vram16_finish`` lifts it.
        """
        from engine_h3.lowvram import Vram16Plan, blocks_on_gpu_for, derive_memory_cap  # noqa: PLC0415
        from engine_h3.quant_linear import shared_quant_status  # noqa: PLC0415

        plan = Vram16Plan()
        n_blocks = blocks_on_gpu_for(n_load, num_blocks=len(dit.blocks))
        record = {
            "cap_fraction": None, "cap_mib": None, "blocks_on_gpu": n_blocks,
            "head_group": plan.head_group, "row_chunk": plan.row_chunk,
            "qkv_quant_shared": shared_quant_status()[0],
        }
        counters0 = None
        cap_set = False
        if dev.type == "cuda":
            index = _cuda_index(dev)
            free, total = torch.cuda.mem_get_info(index)
            fraction = derive_memory_cap(free, total, torch.cuda.memory_reserved(index), VRAM16_CAP_MARGIN_MIB * 2**20)
            counters0 = _vram16_counters(index)
            torch.cuda.set_per_process_memory_fraction(fraction, index)
            cap_set = True
            record["cap_fraction"] = round(fraction, 4)
            record["cap_mib"] = int(fraction * total / 2**20)
        return plan, record, counters0, cap_set, n_blocks

    def _vram16_finish(self, dev, cap_set: bool, counters0: dict | None, record: dict) -> None:
        """Lift the allocator cap and record the counters. Never raises (it runs in a finally)."""
        try:
            index = _cuda_index(dev)
            if cap_set:
                torch.cuda.set_per_process_memory_fraction(1.0, index)
            if counters0 is not None:
                now = _vram16_counters(index)
                for key in _VRAM16_COUNTERS:
                    record[key] = now[key] - counters0[key]
                peak = torch.cuda.memory_stats(index).get("inactive_split_bytes.all.peak")
                record["inactive_split_peak_mib"] = None if peak is None else int(round(peak / 2**20))
        except Exception as exc:  # noqa: BLE001 -- must not mask the job's own outcome
            self._log(f"VRAM 16GB mode: lifting the cap / reading the counters failed (ignored): {exc!r}")

    def _park_dit(self, dit) -> int:
        """Everything of a kept DiT back on the CPU, wrappers stripped.

        The prefetch teardown has already pointed the blocks at their CPU
        masters; the synchronous path leaves the last window's blocks on the
        GPU, and the non-block tensors are on the GPU either way -- so every
        tensor not on the CPU is moved. Returns how many were moved.
        """
        from engine_h3.sft_load import move_module_tree  # noqa: PLC0415

        moved = move_module_tree(dit, torch.device("cpu"), skip=set())
        self._unpatch_block_swap(dit)
        return moved

    def _denoise(
        self, req, text_hidden, text_tags, phases: _Phases, entry: dict,
        cond_clean=None, cond_frame_idx=(), keep=False, lora_report=None,
        audio_fix=None, video_fix=None, refs=None, video_inject_clean: float | None = None,
        negative_hidden=None, vsf_scale: float = 1.5, vsf_report: dict | None = None,
        pi_capture: dict | None = None, pi_record: dict | None = None,
        spark: dict | None = None, spark_clip_record: dict | None = None,
    ):
        """The step loop. ``audio_fix`` / ``video_fix``: ``(clean latent, mask
        values)`` for a stream whose rows are (partly) kept
        (``engine_h3.denoise_mask``; Docs/MINIMAX_H3_DESIGN.md §3.1): one value
        per audio latent; for the video one per latent frame ``[T']`` or one per
        token ``[T', gh, gw]`` (Outpainting, 台帳 §1-125; the shape is checked by
        ``denoise_mask.video_mask``). None = generated as usual. The masks are built after the noise is drawn
        (the video mask reuses the initial video noise), so the draws and their
        order do not depend on them. ``video_inject_clean``: the video mask's
        ``inject_clean`` (None = its default 0.999; the H3 chain passes 1.0,
        裁定 84-2).

        ``refs`` (Ref2VA, 台帳 §1-107): ``[(RefShape, clean rows)]`` in
        :func:`ordered_references` order (pictures, videos, then audios); None /
        empty = no reference rows, and the job is the same as before. The
        picture / video rows form ``ref_video`` and get ``0.999 * clean + 0.001 *
        noise`` with one draw per reference AFTER the video, audio and condition
        draws; the audio rows form ``ref_audio`` and are not mixed. Both go to
        the DiT unchanged at every step.

        ``negative_hidden`` (VSF, 台帳 §1-127): the negative prompt's text
        encoder rows (None = none, and the job is the same as before). They are
        refined on their own and appended to the text rows, ``[positive (L_pos) |
        negative (n)]``, tagged as text; every block multiplies their V by
        ``-vsf_scale``. ``vsf_report``: filled with ``rows`` / ``scale`` and the
        step-0 measurement ``m_neg`` / ``m_text`` (``engine_h3.vsf.H3VsfProbe``).

        pi-H3 (``req.pi_h3``, VERIFICATION_LOG §223; None = none, and the job
        is the same as before): the choice is :func:`pi_h3_choice`'s (the
        version included). A kept DiT is reused only when it carries the
        same choice (``pi_h3.applied_tag``; otherwise it is dropped and the DiT
        is built again -- there is no undo), a built one gets the file's
        non-LoRA part (``pi_h3.apply_adapter``) right after ``_build_dit``; the
        file's LoRA pairs go after the job's own LoRA as one more file at
        strength 1.0 (``lora_report`` keeps the job's own only); the sigma
        lists are ``pi_h3_sigma_schedule``'s with the choice's values
        (``h3_pih3_format.PI_H3_VARIANTS``); the initial state is
        ``pi_h3.initial_state`` (after the masks); the last evaluation hands
        the DWD head's inputs to ``pi_capture["features"]``
        (``dwd.DWDFeatures``, on the CPU). ``pi_record``: filled with the
        choice, the file, the adapter's record, the LoRA's and the initial
        state's.

        Spark-H3 (``spark``: :func:`spark_start`'s, None = none, and the job is
        the same as before): when the process can run it, the clip's
        ``spark_h3.SparkClip`` is made once the layout and the coordinates
        exist, each evaluation hands ``for_evaluation(i)`` to the DiT
        (``spark=``; None = the dense sdpa / sage), and it is closed first thing
        in the ``finally`` (before the decode, also after a failure), its
        ``record()`` going to ``spark_clip_record``. A chain calls this per clip, so
        each clip makes its own and counts its steps from 0."""
        from engine_h3.denoise_mask import (  # noqa: PLC0415
            AUDIO_TIME_CAP,
            VIDEO_TIME_CAP,
            audio_mask,
            dit_input,
            finish,
            masked_row_times,
            state_velocity,
            video_mask,
        )
        from engine_h3.dit import (  # noqa: PLC0415
            H3SeqLayout,
            audio_to_rows,
            patchify_video,
            rows_to_audio,
            unpatchify_video,
        )
        from engine_h3.rope import build_coords, rope_tables  # noqa: PLC0415
        from engine_h3.vsf import H3Vsf, H3VsfProbe, probe_query_rows  # noqa: PLC0415

        dev = self.device
        steps = int(req.num_inference_steps)
        t_lat = latent_frames(int(req.num_frames))
        a_lat = audio_latents(int(req.num_frames))
        gh, gw = int(req.height) // SPATIAL_FACTOR, int(req.width) // SPATIAL_FACTOR
        lh, lw = int(req.height) // VAE_SPATIAL, int(req.width) // VAE_SPATIAL
        cond_frame_idx = [int(n) for n in cond_frame_idx]
        cond_rows_n = len(cond_frame_idx) * gh * gw
        actual = None if cond_clean is None else tuple(cond_clean.shape)
        if actual != ((cond_rows_n, 4 * 24) if cond_rows_n else None):
            raise RuntimeError(
                f"denoise: condition rows {None if actual is None else list(actual)}, "
                f"expected [{cond_rows_n}, 96] for key frames {cond_frame_idx}"
            )
        refs = list(refs or ())
        ref_video_clean = [rows for shape, rows in refs if shape.kind != "audio"]
        ref_audio_clean = [rows for shape, rows in refs if shape.kind == "audio"]
        for shape, rows in refs:
            shape.check()
            if tuple(rows.shape) != (shape.rows, (4 * 24) if shape.kind != "audio" else 32):
                raise RuntimeError(f"denoise: reference rows {list(rows.shape)} do not match {shape}")
        ref_video_n = sum(int(rows.shape[0]) for rows in ref_video_clean)
        ref_audio_n = sum(int(rows.shape[0]) for rows in ref_audio_clean)

        pi = req.pi_h3
        pi_choice = pi_variant = None
        if pi is not None:
            import h3_pih3_format as _PF  # noqa: PLC0415
            from engine_h3 import pi_h3 as _PI  # noqa: PLC0415

            # The choice (the version included) is the resident DiT's tag, the
            # adapter's, the record's and the sigma lists' (裁定 118 ③).
            pi_choice = pi_h3_choice(pi)
            pi_variant = _PF.PI_H3_VARIANTS[pi_choice]
        resident = self._resident
        if resident is not None and "dit" in resident:
            from engine_h3.pi_h3 import applied_tag  # noqa: PLC0415

            kept_tag = applied_tag(resident["dit"])
            if kept_tag != pi_choice:
                # The kept DiT carries another pi-H3 (or none where one is asked,
                # or one where none is): it is dropped and built again.
                self._log(f"denoise: the kept DiT carries pi-H3 {kept_tag!r}, this job asks {pi_choice!r}; rebuilt")
                self._resident.pop("dit", None)
                self._resident.pop("cfg", None)
                gc.collect()
                resident = None
                if pi_record is not None:
                    pi_record["resident_dropped"] = kept_tag
        if resident is not None:
            dit, cfg = resident["dit"], resident["cfg"]
            entry["dit_source"] = "resident"
        else:
            dit, cfg = self._build_dit(entry)
            entry["dit_source"] = "file"
            if pi is not None:
                adapter = _PI.apply_adapter(dit, pi.path, pi_choice, log=self._log)
                if pi_record is not None:
                    pi_record["adapter"] = adapter
        if pi is not None and pi_record is not None:
            pi_record.update({"choice": pi_choice, "steps": int(pi.steps), "file": os.path.basename(str(pi.path)),
                              "dit_source": entry["dit_source"]})
        phases.mark("denoise", "after_load")
        service = None
        prefetch_used = "off"
        ok = False
        n_blocks = int(self.options.blocks_on_gpu)
        vram16 = vram16_entry = counters0 = None
        cap_set = False
        spark_clip = None
        try:
            if req.loras:
                # Attached on the CPU before the placement, so the block swap
                # (its prefetch plan packs every buffer of a block) carries A / B
                # with their block. The file objects go once attached.
                from engine_h3 import lora as _lora  # noqa: PLC0415

                files = [(_lora.load_lora_file(item.path), float(item.strength), item.audio_strength)
                         for item in req.loras]
                report = _lora.attach(dit, files)
                del files
                if lora_report is not None:
                    lora_report.extend(report)
                self._log("denoise: LoRA " + ", ".join(
                    f"{r['name']} x{r['strength']}"
                    + (f"（音声 x{r['audio_strength']}）"
                       if r.get("audio_strength", r["strength"]) != r["strength"] else "")
                    + f" ({r['pairs_applied']} pairs, {len(r['skipped'])} skipped)"
                    for r in report))
            if pi is not None:
                # pi-H3's blocks 0-45 pairs: the product's LoRA path, after the
                # job's own LoRA, at strength 1.0 (its other keys are skipped by
                # the LoRA reader as one record). Detached in the finally below
                # with every other LoRA.
                from engine_h3 import lora as _lora  # noqa: PLC0415

                pi_lora = _lora.attach(dit, [(_lora.load_lora_file(pi.path), 1.0)])[0]
                if pi_record is not None:
                    pi_record["lora"] = {"pairs_applied": pi_lora["pairs_applied"], "dtype": pi_lora["dtype"],
                                         "skipped": pi_lora["skipped"]}
                self._log(f"denoise: pi-H3 LoRA {pi_lora['name']} x1.0 ({pi_lora['pairs_applied']} pairs, "
                          f"{len(pi_lora['skipped'])} skipped)")
            if req.vram16_mode:
                vram16, vram16_entry, counters0, cap_set, n_blocks = self._vram16_begin(dev, n_blocks, dit)
            service, prefetch_used = self._place_dit(dit, prefetch=self._prefetch_for(req), blocks_on_gpu=n_blocks)
            phases.mark("denoise", "after_place")

            text_refined = dit.refine_text(text_hidden.to(dev))
            # VSF: the negative rows are refined on their own (before VRAM 16GB
            # mode evicts the text modules) and appended to the text rows as text.
            L_pos = int(text_refined.shape[0])
            n_neg = 0 if negative_hidden is None else int(negative_hidden.shape[0])
            if n_neg:
                neg_refined = dit.refine_text(negative_hidden.to(dev))
                text_refined = torch.cat([text_refined, neg_refined])
                del neg_refined
                text_tags = torch.cat([text_tags, torch.ones(n_neg, dtype=torch.long, device=text_tags.device)])
            if vram16 is not None:
                vram16_entry["text_modules"] = self._evict_text_modules(dit, keep)
            L = int(text_refined.shape[0])
            layout = H3SeqLayout.make(
                text_rows=L, cond_rows=cond_rows_n, audio_rows=2 * a_lat, video_rows=t_lat * gh * gw,
                ref_video_rows=ref_video_n, ref_audio_rows=ref_audio_n,
            )
            coords = build_coords(
                text_len=L, latent_frames=t_lat, grid_h=gh, grid_w=gw, audio_latents=a_lat,
                cond_frame_idx=cond_frame_idx, refs=[shape for shape, _rows in refs],
            )
            rope_cos, rope_sin = rope_tables(coords, dit.rope_inv_freq)
            rope_cos, rope_sin = rope_cos.to(dev), rope_sin.to(dev)
            if spark is not None and spark["unavailable"] is None:
                # Spark-H3: this clip's state, closed first in the finally below.
                from engine_h3 import spark_h3 as _SPK  # noqa: PLC0415

                spark_clip = _SPK.SparkClip(
                    layout, (t_lat, gh, gw), steps=steps, topk_ratio=spark["topk_ratio"],
                    full_steps=spark["full_steps"], device=dev, coords=coords,
                )
                self._log(f"denoise: Spark-H3 topk_ratio={spark['topk_ratio']} full_steps={spark['full_steps']} "
                          f"sequence={layout.total} (min {_SPK.MIN_TOKENS}) steps={steps}")
            modality = modality_rows(layout, text_tags.to(dev))
            vsf = H3Vsf(slice(L_pos, L), float(vsf_scale)) if n_neg else None
            vsf_probe = (
                H3VsfProbe(probe_query_rows(layout.video), neg_rows=vsf.rows, text_rows=slice(0, L_pos))
                if vsf is not None else None
            )

            # Noise: ONE CPU generator, float32, video first then audio (the
            # draw order is part of what "same seed" means for this engine).
            # The condition rows' noise comes THIRD (one block's worth, shared by
            # every key frame), so T2V draws only the first two and its noise
            # does not depend on I2V being supported.
            gen = torch.Generator(device="cpu").manual_seed(int(req.seed))
            video = torch.randn((1, cfg.latents_dim, t_lat, lh, lw), generator=gen, dtype=torch.float32).to(dev)
            audio = torch.randn((2, cfg.audio_latents_dim, a_lat), generator=gen, dtype=torch.float32).to(dev)
            cond = None
            if cond_clean is not None:
                cond = noisy_condition(cond_clean, gh * gw, gen, device=dev)
            # Ref2VA: one draw per picture / video reference, in row order, after
            # the three draws above (a job without references draws nothing more).
            # The audio references are handed over clean.
            ref_kw: dict = {}
            if refs:
                ref_kw["ref_video_rows"] = (
                    torch.cat([noisy_condition(rows, int(rows.shape[0]), gen, device=dev) for rows in ref_video_clean])
                    if ref_video_clean else None
                )
                ref_kw["ref_audio_rows"] = (
                    torch.cat(ref_audio_clean).to(device=dev, dtype=torch.float32) if ref_audio_clean else None
                )
            del ref_video_clean, ref_audio_clean
            # Per-row masks (A2V / V2A): built from what was drawn above, no new draw.
            am = vm = None
            if audio_fix is not None:
                clean_a = audio_fix[0]
                if tuple(clean_a.shape) != tuple(audio.shape):
                    raise RuntimeError(f"denoise: clean audio {list(clean_a.shape)}, expected {list(audio.shape)}")
                am = audio_mask(clean_a.to(dev), audio_fix[1])
            if video_fix is not None:
                clean_v = video_fix[0]
                if tuple(clean_v.shape) != tuple(video.shape):
                    raise RuntimeError(f"denoise: clean video {list(clean_v.shape)}, expected {list(video.shape)}")
                vm = video_mask(
                    clean_v.to(dev), video_fix[1], grid=gh * gw, noise=video, inject_clean=video_inject_clean,
                )

            if pi is None:
                sig_v = sigma_schedule(steps, float(req.shift_video))
                sig_a = sigma_schedule(steps, float(req.shift_audio))
            else:
                # pi-H3: its own sigma lists (the choice's values), and the initial
                # state scaled by the first sigma after the masks were built (no new draw).
                pi_sched = {"max_raw_t": pi_variant.max_raw_t,
                            "final_step_size_scale": pi_variant.final_step_size_scale}
                sig_v = pi_h3_sigma_schedule(steps, float(req.shift_video), **pi_sched)
                sig_a = pi_h3_sigma_schedule(steps, float(req.shift_audio), **pi_sched)
                video = _PI.initial_state(video, vm, float(sig_v[0]))
                audio = _PI.initial_state(audio, am, float(sig_a[0]))
                if pi_record is not None:
                    pi_record["initial_state"] = {
                        "sigma0_video": float(sig_v[0]), "sigma0_audio": float(sig_a[0]),
                        "partial_rows": {
                            name: (0 if mask is None else int(((mask.rows > 0) & (mask.rows < 1)).sum()))
                            for name, mask in (("video", vm), ("audio", am))
                        },
                    }
                    pi_record["sigmas"] = {"video": [float(s) for s in sig_v], "audio": [float(s) for s in sig_a]}
            entry["sequence"] = {
                "text": L, "cond": cond_rows_n, "audio": 2 * a_lat, "video": t_lat * gh * gw,
                "total": layout.total, "latent_frames": t_lat, "audio_latents": a_lat, "grid": [gh, gw],
            }
            if refs:
                # Only for a Ref2VA job: every other job's sequence record is unchanged.
                entry["sequence"]["ref_video"] = ref_video_n
                entry["sequence"]["ref_audio"] = ref_audio_n
            if n_neg:
                # Only for a VSF job; "text" above counts the negative rows too.
                entry["sequence"]["negative"] = n_neg
            m_per_step: list[int] = []
            attention = self._attention_for(req)
            self._progress("stage1_denoise", 0, steps)
            for i in range(steps):
                t_v = 1.0 - float(sig_v[i])
                t_a = 1.0 - float(sig_a[i])
                t_unique, time_index = time_rows(
                    layout, t_v, t_a, device=dev,
                    audio_t=None if am is None else masked_row_times(t_a, float(sig_a[i]), am.rows, AUDIO_TIME_CAP),
                    video_t=None if vm is None else masked_row_times(t_v, float(sig_v[i]), vm.rows, VIDEO_TIME_CAP),
                )
                m_per_step.append(int(t_unique.numel()))
                # The condition rows (and the reference rows) go in unchanged at
                # every step (they are not part of the denoised state, so nothing
                # ever updates them).
                tokens = dit.embed_rows(
                    text_refined, audio_to_rows(dit_input(audio, am)), patchify_video(dit_input(video, vm)),
                    cond_rows=cond, **ref_kw, vram16=vram16,
                )
                if vram16 is not None:
                    _vram16_release(dev)
                box = None
                if vram16 is not None:
                    # Handed over in a box: no name here keeps the embedding alive.
                    box, tokens = [tokens], None
                # pi-H3: the last evaluation hands over the DWD head's inputs (only then the key).
                cap_kw = {"capture": {}} if (pi is not None and i == steps - 1) else {}
                # Spark-H3: only such a job passes the key (None = this evaluation is dense).
                spark_kw = {"spark": spark_clip.for_evaluation(i)} if spark_clip is not None else {}
                v_video_rows, v_audio_rows = dit(
                    tokens,
                    layout=layout,
                    t_unique=t_unique,
                    time_index=time_index,
                    modality=modality,
                    rope_cos=rope_cos,
                    rope_sin=rope_sin,
                    attention_backend=attention,
                    vram16=vram16,
                    tokens_box=box,
                    vsf=vsf,
                    vsf_probe=vsf_probe if i == 0 else None,
                    **cap_kw,
                    **spark_kw,
                )
                del tokens
                if cap_kw:
                    from engine_h3.dwd import DWDFeatures  # noqa: PLC0415

                    cap = cap_kw.pop("capture")
                    if pi_capture is not None:
                        pi_capture["features"] = DWDFeatures(
                            hidden=cap["hidden"], t_emb=cap["t_emb"], time_index=cap["time_index"],
                            grid=(t_lat, gh, gw),
                        )
                    del cap
                if vsf_probe is not None and i == 0:
                    measured = vsf_probe.result()
                    vsf_probe = None
                    logger.info(
                        "H3 VSF: rows=[%d,%d) scale=%s m_neg=%.6f m_text=%.6f",
                        L_pos, L, float(vsf_scale), measured["m_neg"], measured["m_text"],
                    )
                    if vsf_report is not None:
                        vsf_report.update({
                            "rows": [L_pos, L], "scale": float(vsf_scale),
                            "m_neg": measured["m_neg"], "m_text": measured["m_text"],
                        })
                if vram16 is not None:
                    _vram16_release(dev)
                v_video = unpatchify_video(v_video_rows.to(dev), t_lat, gh, gw)
                v_audio = rows_to_audio(v_audio_rows.to(dev), a_lat)
                v_video = state_velocity(v_video, video, vm, float(sig_v[i]))
                v_audio = state_velocity(v_audio, audio, am, float(sig_a[i]))
                video = euler_step(video, v_video, float(sig_v[i]), float(sig_v[i + 1]))
                audio = euler_step(audio, v_audio, float(sig_a[i]), float(sig_a[i + 1]))
                del v_video_rows, v_audio_rows, v_video, v_audio
                self._progress("stage1_denoise", i + 1, steps)
            entry["m_per_step"] = m_per_step
            entry["block_swap_prefetch_used"] = prefetch_used
            # The kept (m = 0) rows end as their clean latent exactly.
            audio = finish(audio, am)
            video = finish(video, vm)
            if am is not None or vm is not None:
                # Only for a masked job: the payload of every other job is unchanged.
                entry["mask"] = {
                    name: {"rows": int(mask.rows.numel()), "min": float(mask.rows.min()), "max": float(mask.rows.max())}
                    for name, mask in (("audio", am), ("video", vm)) if mask is not None
                }
                if vm is not None and video_inject_clean is not None:
                    # Only when the caller chose the coefficient (the chain): the
                    # video record of every other job, and the audio record, are unchanged.
                    entry["mask"]["video"]["inject_clean"] = float(video_inject_clean)
            if not (torch.isfinite(video).all() and torch.isfinite(audio).all()):
                raise RuntimeError("denoise: 潜在に NaN／Inf が出ました（数値が発散しています）")
            ok = True
            return video, audio, prefetch_used
        except torch.OutOfMemoryError as exc:
            if vram16 is None:
                raise
            raise RuntimeError(VRAM16_OOM_MESSAGE) from exc
        finally:
            # Spark-H3 first: nothing of the clip's state may outlive the denoise (the decode's VRAM).
            # The record is taken before the close. Neither may fail the job or skip the
            # teardown below (a failure is logged and the job goes on).
            if spark_clip is not None:
                clip_record = _spark_clip_teardown(spark_clip, self._log)
                if spark_clip_record is not None:
                    spark_clip_record.update(clip_record)
                self._log(f"denoise: Spark-H3 sparse evaluations {clip_record['sparse_evaluations']}/{steps} "
                          f"kernel calls {clip_record.get('kernel_calls')} reason={clip_record['reason']}")
                spark_clip = None
            if vram16_entry is not None:
                self._vram16_finish(dev, cap_set, counters0, vram16_entry)
                entry["vram16"] = vram16_entry
            if service is not None:
                try:
                    service.teardown_prefetch()
                except Exception as exc:  # noqa: BLE001 -- teardown must never fail a job
                    self._log(f"block swap prefetch teardown failed (ignored): {exc!r}")
                service.release_installed()
            # LoRA off the DiT, unconditionally (a no-op without LoRA), so a kept
            # DiT never carries this job's LoRA into the next one. ORDER: after
            # teardown_prefetch, whose ``_release`` writes ``mod._buffers[name]``
            # back BY NAME -- detaching first would put the A / B buffers back
            # (Docs/MINIMAX_H3_DESIGN.md §6.6). Before ``_park_dit``, so they are
            # not moved for nothing.
            from engine_h3 import lora as _lora  # noqa: PLC0415

            _lora.detach(dit)
            if ok and keep:
                entry["dit_parked_tensors"] = self._park_dit(dit)
                self._resident = {**(self._resident or {}), "dit": dit, "cfg": cfg}
            elif self._resident is not None:
                self._resident.pop("dit", None)
                self._resident.pop("cfg", None)
            del dit
            service = None
            _free_cuda()
            phases.mark("denoise", "after_release")

    # -- stage 3: decode ---------------------------------------------------------

    def _decode(
        self, req, video_lat: torch.Tensor, audio_lat: torch.Tensor, entry: dict, keep=False, source_wave=None,
        *, trim_head: int = 0, handle_path: str | None = None, composite=None,
        crop_to: tuple[int, int] | None = None, dwd: dict | None = None, sol: dict | None = None,
    ) -> int:
        """Video decoder, audio VAE, mp4. ``source_wave`` (A2V at strength 1.0):
        the source waveform ``[2, N]`` float32 goes into the mp4 instead of the
        decoded audio, and the audio VAE is neither built nor touched (a kept
        one stays as it is).

        ``trim_head`` (the chain's video-to-video, 台帳 §1-121): the first
        ``trim_head`` decoded frames and their audio are cut off before the mp4
        is written (``media_out.cut_head``; ``req.num_frames`` is still the
        decoded timeline's length). The untrimmed audio, cut to the timeline,
        is first written to ``handle_path`` as a 16-bit wav (the JOIN's audio
        handle); a failure there is logged and leaves ``entry["audio_handle"]``
        None, never fails the job. 0 (the default) = as before.

        ``composite`` (Outpainting, 台帳 §1-125): a function applied to the
        decoded frames (the CPU uint8 ``[F, H, W, 3]`` tensor ``vae.decode``
        returns whole) right after the frame count check and before the audio;
        it returns frames of the same shape (the source pixels pasted back,
        計画 §6.1 の置き場の判断 2). None (the default) = as before.

        ``crop_to`` (Inpainting, 台帳 §1-124): ``(h, w)``; after ``composite``
        the frames are cut to their top-left ``h`` x ``w`` (the source size) before
        the audio and the mp4, and ``entry["cropped_to"]`` records ``[w, h]``.
        None (the default) = as before.

        ``dwd`` (pi-H3, ``engine_h3.dwd``): ``{"path", "features"}`` -- the
        frames come from the DWD head read from the pi-H3 file for this decode
        only (``dwd.DWDDecoder``; the head is never kept), from the last
        evaluation's ``dwd.DWDFeatures``; ``video_lat`` is not decoded and the
        video decoder is neither built nor touched (a kept one stays as it is).
        ``entry["dwd"]`` records the head's read and its chunks. Everything
        after the frames is the same. None (the default) = as before.

        ``sol`` (Sol-H3-VAE, ``engine_h3.sol_vae``): :func:`sol_start`'s
        ``{"path", "fallback"}``. Without a start fallback, the latents
        themselves are judged here (``sol_vae.size_fallback``: a clip above
        ``max_latent_tokens`` of its picture size is too large); when neither stops
        it, the frames come from the Sol decoder read for this decode only
        (never kept; a kept video decoder stays as it is, on the CPU), with
        ``entry["vae_source"] = "sol"`` and ``entry["sol"]`` (the read, the
        latent tokens, the non-finite count, the seconds). Otherwise the stock
        video decoder decodes as before and ``entry["sol_fallback"]`` records
        the reason. Everything after the frames is the same. None (the
        default) = as before."""
        from engine_h3.audio_vae import H3AudioVAE  # noqa: PLC0415
        from engine_h3.media_out import audio_keep_samples, write_mp4  # noqa: PLC0415
        from engine_h3.video_vae import H3VideoDecoder  # noqa: PLC0415

        resident = self._resident or {}
        self._progress("decode", 0, 3)
        sol_use = False
        if sol is not None:
            from engine_h3 import sol_vae as SV  # noqa: PLC0415

            tokens = SV.latent_tokens(video_lat.shape)
            reason = sol["fallback"] or SV.size_fallback(video_lat.shape)
            if reason is None:
                sol_use = True
            else:
                entry["sol_fallback"] = {"reason": reason, "latent_tokens": tokens,
                                         "max_latent_tokens": SV.max_latent_tokens(video_lat.shape)}
        if dwd is not None:
            from engine_h3.dwd import DWDDecoder  # noqa: PLC0415

            entry["vae_source"] = "dwd"
            started = time.perf_counter()
            dec = DWDDecoder.from_file(dwd["path"], device=self.device)
            try:
                frames = dec.decode(dwd.pop("features"))
                entry["dwd"] = {"head": dec.load_report, "chunks": dec.chunks,
                                "seconds": round(time.perf_counter() - started, 2)}
            finally:
                del dec
                _free_cuda()
        elif sol_use:
            entry["vae_source"] = "sol"
            started = time.perf_counter()
            dec = SV.SolDecoder.from_file(sol["path"], device=self.device)
            try:
                # CPU uint8 [F, H, W, 3], as the video decoder returns it.
                frames = dec.decode(video_lat)
                entry["sol"] = {"decoder": dec.load_report, "latent_tokens": dec.last_stats["latent_tokens"],
                                "nonfinite_pixels": dec.last_stats["nonfinite_pixels"],
                                "seconds": round(time.perf_counter() - started, 2)}
            finally:
                del dec
                _free_cuda()
        else:
            vae = resident.get("decoder")
            entry["vae_source"] = "resident" if vae is not None else "file"
            if vae is None:
                vae = H3VideoDecoder.from_file(self.paths.video_vae, device=self.device, dtype=torch.bfloat16)
            else:
                vae.to(self.device)
            try:
                # CPU uint8 [F, H, W, 3], converted window by window (video_vae, "Decode output").
                frames = vae.decode(video_lat, tiled=True)
            finally:
                if keep:
                    vae.to("cpu")
                    self._resident = {**(self._resident or {}), "decoder": vae}
                elif self._resident is not None:
                    self._resident.pop("decoder", None)
                del vae
                _free_cuda()
        if int(frames.shape[0]) != int(req.num_frames):
            raise RuntimeError(f"decode: {frames.shape[0]} frames decoded, {req.num_frames} expected")
        if composite is not None:
            shape = tuple(frames.shape)
            frames = composite(frames)
            if tuple(frames.shape) != shape:
                raise RuntimeError(f"decode: composite returned {list(frames.shape)}, expected {list(shape)}")
        if crop_to is not None:
            crop_h, crop_w = int(crop_to[0]), int(crop_to[1])
            if not (0 < crop_h <= int(frames.shape[1]) and 0 < crop_w <= int(frames.shape[2])):
                raise RuntimeError(f"decode: crop_to {crop_w}x{crop_h} does not fit {list(frames.shape)}")
            frames = frames[:, :crop_h, :crop_w].contiguous()
            entry["cropped_to"] = [crop_w, crop_h]
        self._progress("decode", 1, 3)

        if source_wave is not None:
            wav = source_wave
            entry["audio_vae_source"] = "skipped"
        else:
            avae = resident.get("audio_vae")
            if avae is None:
                avae = H3AudioVAE.from_file(self.paths.audio_vae, device=self.device)
            else:
                avae.to(self.device)
            try:
                wav = avae.decode(audio_lat).float().cpu()
            finally:
                if keep:
                    avae.to("cpu")
                    self._resident = {**(self._resident or {}), "audio_vae": avae}
                elif self._resident is not None:
                    self._resident.pop("audio_vae", None)
                del avae
                _free_cuda()
        self._progress("decode", 2, 3)

        wav_samples = int(wav.shape[-1])
        if trim_head > 0:
            from engine_h3.media_out import cut_head, write_wav_pcm16  # noqa: PLC0415

            decoded_frames = int(frames.shape[0])
            frames, wav_full, wav, trim_info = cut_head(
                frames, wav, trim_frames=int(trim_head), num_frames=decoded_frames, fps=int(req.frame_rate),
                sr=AUDIO_SAMPLE_RATE,
            )
            handle = None
            if handle_path is not None:
                try:
                    write_wav_pcm16(str(handle_path), wav_full, AUDIO_SAMPLE_RATE)
                    handle = os.path.basename(str(handle_path))
                except Exception as exc:  # noqa: BLE001 -- the handle never fails the job (the LTX rule)
                    self._log(f"decode: audio handle not written (ignored; JOIN falls back to a plain fade): {exc!r}")
            del wav_full
            # Only for a trimmed decode: every other job's decode record is unchanged.
            entry["decoded_frames"] = decoded_frames
            entry["trimmed_frames"] = int(trim_info["trimmed_px"])
            entry["trimmed_audio_samples"] = int(trim_info["trimmed_audio_samples"])
            entry["audio_fade_in_samples"] = int(trim_info["audio_fade_in_samples"])
            entry["audio_handle"] = handle

        # write_mp4 creates the output folder (one place for that).
        size = write_mp4(str(req.output_path), frames, fps=int(req.frame_rate), audio=wav, sample_rate=AUDIO_SAMPLE_RATE)
        # What the mp4 holds: write_mp4 cuts the audio to the video's length,
        # round(F * 32000 / 24), and never pads; the decoder gives up to 1/3 of a
        # latent more or less on a single clip, 2/3 on a chain.
        entry["audio_samples"] = int(audio_keep_samples(
            int(wav.shape[-1]), num_frames=int(frames.shape[0]), fps=int(req.frame_rate), sample_rate=AUDIO_SAMPLE_RATE,
        ))
        if source_wave is None:
            entry["audio_samples_decoded"] = wav_samples
        else:
            entry["audio_samples_source"] = wav_samples
        entry["frames"] = int(frames.shape[0])
        self._progress("decode", 3, 3)
        return size

    def release_resident(self) -> None:
        """Let go of whatever ``keep_resident`` kept (all on the CPU; nothing to move).

        Public: the worker also calls it when a job fails before ``generate``
        is reached (a malformed message), so every failed job releases.
        """
        if self._resident is None:
            return
        self._resident = None
        gc.collect()

    @property
    def resident_parts(self) -> list[str]:
        """What is kept right now (for the log and the gate)."""
        return sorted(k for k in (self._resident or {}) if k != "cfg")

    def close(self) -> None:
        self.release_resident()
        svc, self._swap_service = self._swap_service, None
        if svc is not None:
            try:
                svc.teardown_prefetch()
            except Exception:  # noqa: BLE001 -- teardown is best effort
                pass
            svc.release_installed()
        _free_cuda()


def _backend_summary(backends: dict) -> dict:
    """``list_backends()`` reduced to what the log and ``done`` need (JSON-safe)."""
    out = {}
    for name, info in (backends or {}).items():
        if isinstance(info, dict):
            out[name] = {
                "available": bool(info.get("available")),
                "disabled": bool(info.get("disabled")),
                "int8_linear": "int8_linear" in (info.get("capabilities") or []),
                "w4a8_int8_linear": "w4a8_int8_linear" in (info.get("capabilities") or []),
                "quantize_per_tensor_fp8": "quantize_per_tensor_fp8" in (info.get("capabilities") or []),
            }
        else:
            out[name] = str(info)
    return out
