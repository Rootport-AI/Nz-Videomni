"""MiniMax H3 chain: several clips joined by carrying latents over (台帳 §1-106).

A clip may carry its own Ref2VA references (台帳 §1-109): they go through the
single job's reference stage for that clip only; a clip without any runs as before.
It may also carry its own A2V source audio (台帳 §1-120): the single A2V job's
per-row mask on the clip's new audio rows, its fixed head unchanged.

Video-to-video and a start image (台帳 §1-121): an input video's last C
frames (cut by the app, ``H3ChainSpec.source``) are encoded and become clip
0's fixed head as a previous clip's tail would (裁定 84-5 keeps the head's
source replaceable; C is its own choice, not the clips' overlap); the decoded
timeline then loses those C frames and their audio, and the untrimmed audio is kept as the JOIN's handle wav.
Any clip may carry key frames (``H3ChainClipSpec.images``), handled as in a
single I2V job and next to the clip's fixed head; on clip 0 they and ``source``
are exclusive.

Retake (台帳 §1-123): one clip that IS a window of an input video
(``H3ChainSpec.retake``, cut by the app). The whole window is encoded; its
first and last 22 frames are fixed rows (video and audio), the middle is
redrawn, its audio held toward the original by ``audio_strength`` (mask value
``1 - s``), and the whole window is decoded (strength 1.0 muxes the original
waveform). Exclusive with ``source``, key frames and references.

The mechanism is Docs/MINIMAX_H3_DESIGN.md §3.3 (Retake: §3.4); the geometry is
``h3_chain_math`` at the repository root, shared with the app. Each clip's
fixed head is self-checked against the previous tail with ``torch.equal``.

``keep_resident`` means what it means for one job: kept after a successful
job that asks for it, released otherwise (and after any failure).

pi-H3 (``base.pi_h3``, VERIFICATION_LOG §223; Docs/MINIMAX_H3_DESIGN.md 裁定 107):
every clip's denoise is the single job's pi-H3 denoise (its sigma lists,
initial state, internal LoRA and resident tag) and hands over its last
evaluation's video rows (``dwd.DWDFeatures``, CPU bf16). From clip 1 on, the
fixed head's rows (overlap latents x grid) are dropped and the rest joined in
time (:func:`join_dwd_features`; a V2V clip 0 keeps its head, which the decode
trims; a retake is one clip, kept whole); the joined rows go to the single
job's DWD decode once (``dwd.plan_chunks`` splits them). The video latents are
still carried, joined and checked as before; they are not decoded. Without
pi-H3 the chain is unchanged.

Sol-H3-VAE (``base.sol_vae``): decided once at the start
(``pipeline_h3.sol_start``) and handed to the single job's ``_decode`` with
the joined latents, which judges their size; without it the chain is unchanged.

Spark-H3 (``base.spark_h3``, Docs/MINIMAX_H3_DESIGN.md §6.11): decided once at
the start (``pipeline_h3.spark_start``); every clip's ``_denoise`` makes and
closes its own ``SparkClip`` (its dense steps counted from 0). The records come
from ``pipeline_h3.spark_record``: ``chain.clips[i].spark_h3`` per clip and
``h3.spark_h3`` for the chain. Without it the chain is unchanged.

Latent anchor (``H3ChainSpec.latent_anchor``, 台帳 §1-308): clip 0's anchor
statistics are taken from its latents right after their shape check; from clip 1
on, the new latents ``[k:T')`` are corrected (``engine_h3.latent_anchor``) after
the fixed head's self-check and before the clip's record, so the joined latents
(the decode) and the next clip's fixed head both get the corrected tensor. The
records are ``chain.clips[i].latent_anchor`` / ``raw_latents_sha256`` (i >= 1)
and ``h3.latent_anchor``. Without it the chain is unchanged.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from engine_h3 import latent_anchor as LA
from engine_h3 import pipeline_h3 as P
from h3_chain_math import (
    H3_AUDIO_SAMPLES_PER_FRAME,
    H3_CHAIN_CONTEXT_FRAMES,
    H3_CHAIN_OVERLAP_FRAMES,
    LATENT_ANCHOR_FIELDS,
    LATENT_ANCHOR_FORMULA_VERSION,
    H3ChainLayout,
    clip_audio_start_sample,
    compute_h3_chain_layout,
    latent_anchor_applies,
    latent_anchor_geometry,
    latent_anchor_violation,
    resolve_latent_anchor_defaults,
)

#: The video fixed rows' injection coefficient (裁定 84-2: the latents themselves).
CHAIN_INJECT_CLEAN = 1.0


@dataclass(frozen=True)
class H3ChainClipAudio:
    """A clip's own A2V source audio (台帳 §1-120): the file, its strength (0..1;
    the A2V rows' mask value is ``1 - strength``) and ``offset_frames``, the
    clip's start on the audio's timeline in frames (the waveform is read from
    sample :func:`h3_chain_math.clip_audio_start_sample` of it)."""

    path: str
    strength: float
    offset_frames: int = 0


@dataclass(frozen=True)
class H3ChainClipSpec:
    """One clip: its whole prompt, its frame count, its own Ref2VA references
    (台帳 §1-109; empty = none), its own key frames (台帳 §1-121; ``frame_idx``
    from the clip's first frame; empty = none) and its own A2V source audio
    (台帳 §1-120; None = none)."""

    prompt: str
    num_frames: int
    references: tuple[P.H3ReferenceInput, ...] = ()
    images: tuple[P.H3ImageInput, ...] = ()
    source_audio: H3ChainClipAudio | None = None


@dataclass(frozen=True)
class H3ChainSource:
    """The input video of a video-to-video chain (台帳 §1-121): the app's cut of
    its last ``context_frames`` (C) frames at 24 fps (with its audio, if any)."""

    path: str
    context_frames: int


@dataclass(frozen=True)
class H3ChainRetake:
    """The window of a retake (台帳 §1-123): the app's cut of the input video's
    window at 24 fps (with its audio, if any), exactly the one clip's frames.
    ``audio_strength`` (0..1): how much the free middle's audio keeps the
    original (mask value ``1 - s``); 1.0 also muxes the original waveform."""

    path: str
    audio_strength: float


@dataclass(frozen=True)
class H3ChainLatentAnchor:
    """The latent anchor's settings (台帳 §1-308), as sent: 1-based pixel frames,
    inclusive. None = the default (``h3_chain_math.resolve_latent_anchor_defaults``,
    which needs the clips' lengths); the range is the chain's ``_check_spec``."""

    strength: float | None = None
    ramp_end_frame: int | None = None
    anchor_start_frame: int | None = None
    anchor_end_frame: int | None = None
    cap_contrast_pct: int | None = None
    cap_color_pct: int | None = None


@dataclass
class H3ChainSpec:
    """``base``: the settings every clip shares; its ``prompt`` / ``num_frames``
    / ``seed`` are replaced per clip and its ``output_path`` is the chain's mp4.
    ``base`` carries no images, source audio or references (a clip's key frames
    and references are its own, ``H3ChainClipSpec``). ``source``: the input
    video whose tail is clip 0's fixed head (None = the chain starts from text,
    or from clip 0's key frames). ``retake``: the window whose head and tail
    are fixed and whose middle is redrawn (None = no retake; one clip only).
    ``latent_anchor``: the colour-creep correction's settings (None = off).
    ``overlap_frames``: the clips' overlap in frames (O)."""

    base: P.H3GenerateRequest
    clips: tuple[H3ChainClipSpec, ...]
    seed: int
    source: H3ChainSource | None = None
    retake: H3ChainRetake | None = None
    latent_anchor: H3ChainLatentAnchor | None = None
    overlap_frames: int = H3_CHAIN_OVERLAP_FRAMES


def _sha_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def latents_sha256(t: torch.Tensor) -> str:
    """The latents' fingerprint: CPU float32 contiguous bytes (c_chain.py's ``_sha_tensor``)."""
    return hashlib.sha256(t.detach().to(torch.float32).cpu().contiguous().numpy().tobytes()).hexdigest()


def carry_fix(prev_video: torch.Tensor, prev_audio: torch.Tensor | None, t_lat: int, a_lat: int, k: int, ka: int):
    """``(video_fix, audio_fix)`` for a clip of ``t_lat`` video / ``a_lat`` audio latents.

    The head is ``prev_video[:, :, -k:]`` / ``prev_audio[:, :, -ka:]`` at mask
    value 0, the rest generated (value 1; its clean part is zero and unused).
    Where the tail comes from is the caller's: the previous clip's video
    latents and the concatenated audio, or the input video's encoded tail
    (裁定 84-5 keeps the source replaceable). ``prev_audio`` None (an input
    video without audio) gives ``audio_fix`` None: the audio is generated
    freely. CPU float32.
    """
    shape_v = tuple(prev_video.shape[:2]) + (int(t_lat),) + tuple(prev_video.shape[3:])
    clean_v = torch.zeros(shape_v, dtype=torch.float32)
    if k > 0:
        clean_v[:, :, :k] = prev_video[:, :, -k:].to(torch.float32)
    per_v = [0.0] * k + [1.0] * (int(t_lat) - k)
    if prev_audio is None:
        return (clean_v, per_v), None
    shape_a = tuple(prev_audio.shape[:2]) + (int(a_lat),)
    clean_a = torch.zeros(shape_a, dtype=torch.float32)
    if ka > 0:
        clean_a[:, :, :ka] = prev_audio[:, :, -ka:].to(torch.float32)
    per_a = [0.0] * ka + [1.0] * (int(a_lat) - ka)
    return (clean_v, per_v), (clean_a, per_a)


def retake_fix(clean_v: torch.Tensor, clean_a: torch.Tensor | None, layout: H3ChainLayout, s: float):
    """``(video_fix, audio_fix)`` for a retake window (台帳 §1-123).

    ``clean_v``: the window's encoded video ``[1, 24, T', lh, lw]``; its first
    and last ``retake_n_head_v`` / ``retake_n_tail_v`` latents are fixed (value
    0), the middle generated (1). ``clean_a``: the window's encoded audio
    ``[2, 32, te_a]`` (``te_a`` = what the encoder returned, at most the
    clip's ``A``), or None (no audio: ``audio_fix`` None, generated freely).
    The audio's clean is ``[2, 32, A]``, zero past ``te_a``; its values are 0
    on the head ``[0, h_a)``, ``1 - s`` on the middle ``[h_a, ts_a)``, 0 on the
    tail ``[ts_a, te_a)`` and 1 on ``[te_a, A)`` (the latents the encoder did
    not return: always free). Each range is cut at ``te_a``, so a short audio
    freezes only what was read. CPU float32.
    """
    t_lat = int(layout.clip_latent_frames[0])
    a_lat = int(layout.clip_audio_latents[0])
    head_v, tail_v = int(layout.retake_n_head_v), int(layout.retake_n_tail_v)
    per_v = [0.0] * head_v + [1.0] * (t_lat - head_v - tail_v) + [0.0] * tail_v
    video_fix = (clean_v.to(torch.float32).contiguous(), per_v)
    if clean_a is None:
        return video_fix, None
    te_a = int(clean_a.shape[2])
    full_a = torch.zeros(tuple(clean_a.shape[:2]) + (a_lat,), dtype=torch.float32)
    full_a[:, :, :te_a] = clean_a.to(torch.float32)
    h_a = min(int(layout.retake_n_head_a), te_a)
    ts_a = min(int(layout.retake_audio_tail_start), te_a)
    middle = 1.0 - float(s)
    per_a = [0.0] * h_a + [middle] * (ts_a - h_a) + [0.0] * (te_a - ts_a) + [1.0] * (a_lat - te_a)
    return video_fix, (full_a, per_a)


def clip_audio_a2v_fix(carried, clean_a2v: torch.Tensor, ka: int, s: float):
    """``audio_fix`` for a clip with its own A2V source audio (台帳 §1-120).

    ``carried``: the audio half of :func:`carry_fix`, ``(clean_a, per_a)`` for
    a clip with a fixed head, or None (clip 0: no head). ``clean_a2v``: the
    clip's source audio encoded, ``[2, 32, A]``. The clean is the carried head
    ``clean_a[:, :, :ka]`` followed by ``clean_a2v[:, :, ka:]`` (just
    ``clean_a2v`` without a head); the values are 0 on the head (fixed, as
    before) and ``1 - s`` on the rest (the single A2V job's value). Not called
    at ``s = 0`` (nothing is encoded, as in a single job). CPU float32.
    Raises ValueError on a shape mismatch.
    """
    if clean_a2v.dim() != 3:
        raise ValueError(f"clip A2V: clean audio must be [channels, 32, A] ({list(clean_a2v.shape)})")
    a_lat = int(clean_a2v.shape[2])
    ka = int(ka)
    if not 0 <= ka <= a_lat:
        raise ValueError(f"clip A2V: fixed head ka={ka} out of [0, {a_lat}]")
    a2v = clean_a2v.to(torch.float32)
    if carried is None:
        if ka:
            raise ValueError(f"clip A2V: fixed head ka={ka} without a carried audio head")
        clean = a2v.contiguous()
    else:
        head = carried[0]
        if tuple(head.shape) != tuple(a2v.shape) or len(carried[1]) != a_lat:
            raise ValueError(
                f"clip A2V: carried audio {list(head.shape)} / {len(carried[1])} values, "
                f"expected {list(a2v.shape)}"
            )
        clean = a2v.contiguous() if ka == 0 else torch.cat(
            [head[:, :, :ka].to(torch.float32), a2v[:, :, ka:]], dim=2,
        ).contiguous()
    per_a = [0.0] * ka + [1.0 - float(s)] * (a_lat - ka)
    return clean, per_a


def join_dwd_features(feats: list, drop_latents: list[int]):
    """The clips' last-evaluation rows joined in time: one ``dwd.DWDFeatures``.

    ``feats[i]``: clip i's ``DWDFeatures`` (grid ``(T'_i, gh, gw)``, rows
    t -> h -> w); ``drop_latents[i]``: how many of its first latents to drop
    (the fixed head of a clip that continues the previous one: the overlap
    latents; 0 for clip 0). Clip i's time numbers index its own ``t_emb``; the
    joined ``t_emb`` is every clip's stacked in order, so each clip's numbers
    are moved by the rows of the ``t_emb`` before it (the experiment's join,
    VERIFICATION_LOG §223.7). Every clip must share ``(gh, gw)``.
    """
    from engine_h3.dwd import DWDFeatures  # noqa: PLC0415

    if not feats or len(feats) != len(drop_latents):
        raise ValueError(f"DWD join: {len(feats)} clips, {len(drop_latents)} drop counts")
    gh, gw = int(feats[0].grid[1]), int(feats[0].grid[2])
    hw = gh * gw
    hidden, index, emb = [], [], []
    latents, offset = 0, 0
    for i, (f, d) in enumerate(zip(feats, drop_latents)):
        t_i, d = int(f.grid[0]), int(d)
        if (int(f.grid[1]), int(f.grid[2])) != (gh, gw) or int(f.hidden.shape[0]) != t_i * hw:
            raise RuntimeError(f"DWD join: clip {i + 1} rows {list(f.hidden.shape)} / grid {list(f.grid)}")
        if not 0 <= d < t_i:
            raise RuntimeError(f"DWD join: clip {i + 1} drops {d} of {t_i} latents")
        rows = d * hw
        hidden.append(f.hidden[rows:])
        index.append(f.time_index[rows:].to(torch.long) + offset)
        emb.append(f.t_emb)
        latents += t_i - d
        offset += int(f.t_emb.shape[0])
    return DWDFeatures(hidden=torch.cat(hidden), t_emb=torch.cat(emb), time_index=torch.cat(index),
                       grid=(latents, gh, gw))


def clip_requests(spec: H3ChainSpec) -> list[P.H3GenerateRequest]:
    """Clip i's request: ``base`` with its prompt, frames, references, key frames,
    ``seed + i`` and ``keep_resident=True``."""
    return [
        dataclasses.replace(
            spec.base, prompt=clip.prompt, num_frames=int(clip.num_frames), seed=int(spec.seed) + i,
            keep_resident=True, references=tuple(clip.references), images=tuple(clip.images),
        )
        for i, clip in enumerate(spec.clips)
    ]


def _check_spec(spec: H3ChainSpec) -> None:
    """The chain's own shape, refused in Japanese before anything is read or loaded."""
    base = spec.base
    if base.images or base.source_audio is not None or base.references:
        raise ValueError(
            "連結の共通設定（base）にはキーフレーム・音声・参照は付けられません"
            "（キーフレーム・音声・参照はクリップごとに付けます）"
        )
    if base.outpaint is not None:
        # 台帳 §1-125: Outpainting is a single job only (its chain is 台帳 §3-59).
        raise ValueError("Outpainting は連結では使えません（単発の生成で使います）")
    for i, clip in enumerate(spec.clips):
        _check_clip_audio(spec, i, clip.source_audio)
    retake = spec.retake
    if retake is not None:
        if spec.source is not None:
            raise ValueError("Retake と入力動画の続き（V2V）は同時には使えません")
        if len(spec.clips) != 1:
            raise ValueError(f"Retake のクリップは 1 本です（{len(spec.clips)} 本）")
        if spec.clips[0].images:
            raise ValueError("Retake とクリップ 0 のキーフレームは同時には使えません")
        if spec.clips[0].references:
            raise ValueError("Retake と参照（Ref2VA）は同時には使えません")
        s = retake.audio_strength
        if isinstance(s, bool) or not isinstance(s, (int, float)) or not (math.isfinite(s) and 0.0 <= s <= 1.0):
            raise ValueError(f"Retake の audio_strength は 0〜1 の数値で渡してください（{s!r}）")
    source = spec.source
    if source is not None:
        if spec.clips and spec.clips[0].images:
            raise ValueError("入力動画の続き（V2V）とクリップ 0 のキーフレームは同時には使えません")
    _check_latent_anchor(spec)


def _layout(spec: H3ChainSpec) -> H3ChainLayout:
    """The chain's geometry (its ValueErrors are the refusals of the counts, O and C)."""
    source = spec.source
    return compute_h3_chain_layout(
        [c.num_frames for c in spec.clips], source_video=source is not None, retake=spec.retake is not None,
        overlap_frames=spec.overlap_frames,
        source_context_frames=H3_CHAIN_CONTEXT_FRAMES if source is None else source.context_frames,
    )


def _latent_anchor_settings(spec: H3ChainSpec) -> dict:
    """The latent anchor's settings with the defaults filled in (``LATENT_ANCHOR_FIELDS`` order)."""
    anchor = spec.latent_anchor
    return resolve_latent_anchor_defaults(
        [c.num_frames for c in spec.clips], overlap_frames=spec.overlap_frames,
        **{name: getattr(anchor, name) for name in LATENT_ANCHOR_FIELDS},
    )


def _check_latent_anchor(spec: H3ChainSpec) -> None:
    """The app's check again (``h3_chain_math.latent_anchor_violation``, English): a
    retake, pi-H3 or a single clip, then the ranges. As in the app, the layout's own
    refusals come first. None = off, nothing to check."""
    if spec.latent_anchor is None:
        return
    _layout(spec)
    problem = latent_anchor_violation(
        [c.num_frames for c in spec.clips], _latent_anchor_settings(spec), retake=spec.retake is not None,
        pi_h3=spec.base.pi_h3 is not None, overlap_frames=spec.overlap_frames,
        source_context_frames=None if spec.source is None else spec.source.context_frames,
    )
    if problem is not None:
        raise ValueError(problem)


def _check_clip_audio(spec: H3ChainSpec, i: int, audio: H3ChainClipAudio | None) -> None:
    """A clip's own A2V source audio (台帳 §1-120), in the single job's wording
    (``validate_request``) with the clip's index. None = nothing to check."""
    if audio is None:
        return
    if spec.source is not None:
        raise ValueError(f"クリップの音声（A2V）と入力動画の続き（V2V）は同時には使えません（clips[{i}]）")
    if spec.retake is not None:
        raise ValueError(f"クリップの音声（A2V）と Retake は同時には使えません（clips[{i}]）")
    if not str(audio.path or "").strip():
        raise ValueError(f"音声のファイルのパスが空です（clips[{i}]）")
    if not os.path.isfile(str(audio.path)):
        raise ValueError(f"音声のファイルが見つかりません（clips[{i}]: {audio.path}）")
    s = audio.strength
    if isinstance(s, bool) or not isinstance(s, (int, float)) or not (math.isfinite(s) and 0.0 <= s <= 1.0):
        raise ValueError(f"音声の強度は 0〜1 にしてください（clips[{i}]: {s!r}）")
    o = audio.offset_frames
    if isinstance(o, bool) or not isinstance(o, int) or o < 0:
        raise ValueError(f"音声の開始フレーム（offset_frames）は 0 以上の整数にしてください（clips[{i}]: {o!r}）")


def _load_key_frames(req: P.H3GenerateRequest):
    """A clip's key frames as a single I2V job reads them (``H3Pipeline.generate``):
    ``(canvases, frame indices, source sizes)``, in ascending frame order."""
    images = sorted(req.images or (), key=lambda img: int(img.frame_idx))
    cond_frame_idx = [int(img.frame_idx) for img in images]
    canvases: list = []
    source_size: list[list[int]] = []
    if images:
        from engine_h3.image_cond import load_canvas_image  # noqa: PLC0415

        for img in images:
            canvas, size = load_canvas_image(img.path, int(req.width), int(req.height))
            canvases.append(canvas)
            source_size.append([int(size[0]), int(size[1])])
    return canvases, cond_frame_idx, source_size


def _combined_text_items(pipe: P.H3Pipeline, requests, keep_te: bool) -> list:
    """The later clips' text encoder inputs for clip 0's combined read (te_combined_read,
    台帳 1-303 方向 B), in clip order: each clip's key frames that go to the vision tower
    (``te_key_frames``) and its references, read as its own turn reads them (a file that
    cannot be used is refused here, with its path), the references kept only as the text
    encoder takes them (``RefMedia``; a video's frames and an audio's waveform go at
    once), and its conditioning key (``keep_te`` only)."""
    items = []
    for req in requests:
        frames = P.te_key_frames(req)
        frame_ids = P.te_frame_identities(frames) if keep_te else None   # before the files are read
        images, _idx, _size = _load_key_frames(dataclasses.replace(req, images=tuple(frames)))
        media = pipe._read_references(req)
        key = P.te_positive_key(req, media, frame_ids) if keep_te else None
        items.append(P.H3TextItem(
            prompt=req.prompt, images=tuple(images), refs=tuple(pipe._te_references(media)), key=key,
        ))
        del media
    return items


def _read_retake_window(retake: H3ChainRetake, base: P.H3GenerateRequest, layout: H3ChainLayout, log):
    """The retake window, read on the CPU before any model: ``(frames, wave, info)``.

    ``frames``: exactly the window's F frames on the canvas. ``wave``: its
    audio, ``[2, N]`` at 32 kHz with ``N`` at most ``round(F * 4000/3)``, or
    None without an audio track. Below strength 1.0 whatever is read is used
    (``keep_samples=1``; a track without a single sample is generated freely,
    as for video-to-video); at 1.0 the original waveform is muxed, so the whole
    window's audio is required (a shorter one fails). A file without audio and
    a strength above 0 is refused (the app's preflight should have).
    """
    from engine_h3.source_tail import has_audio_stream, read_source_tail  # noqa: PLC0415

    window = int(layout.retake_window_px)
    s = float(retake.audio_strength)
    frames, info = read_source_tail(retake.path, int(base.width), int(base.height), window)
    if not has_audio_stream(retake.path):
        if s > 0.0:
            raise RuntimeError(
                f"Retake: audio_strength={s} には窓の音声が必要ですが、"
                f"入力動画に音声トラックがありません: {retake.path}"
            )
        return frames, None, info
    from engine_h3.source_audio import load_source_waveform  # noqa: PLC0415

    samples = int(round(window * H3_AUDIO_SAMPLES_PER_FRAME))
    if s == 1.0:
        wave, _wave_info = load_source_waveform(retake.path, keep_samples=samples, read_samples=samples)
        return frames, wave, info
    try:
        wave, _wave_info = load_source_waveform(retake.path, keep_samples=1, read_samples=samples)
    except ValueError as exc:
        log(f"chain: retake window audio not usable, generating audio freely ({exc})")
        wave = None
    return frames, wave, info


def _check_retake_fixed(video, audio, video_fix, audio_fix, layout: H3ChainLayout, te_a: int) -> None:
    """Self-check: the window's fixed head and tail come back as its clean latents
    bit for bit (denoise_mask.finish puts the m = 0 rows back); a mismatch fails
    the job (no record key: passing is not stopping). ``te_a``: the encoded
    audio latents (the audio ranges are cut there, as in :func:`retake_fix`)."""
    clean_v = video_fix[0]
    head_v, tail_v = int(layout.retake_n_head_v), int(layout.retake_n_tail_v)
    ok = bool(torch.equal(video[:, :, :head_v], clean_v[:, :, :head_v])) and bool(
        torch.equal(video[:, :, -tail_v:], clean_v[:, :, -tail_v:])
    )
    if ok and audio_fix is not None:
        clean_a = audio_fix[0]
        h_a = min(int(layout.retake_n_head_a), te_a)
        ts_a = min(int(layout.retake_audio_tail_start), te_a)
        ok = bool(torch.equal(audio[:, :, :h_a], clean_a[:, :, :h_a]))
        if ok and te_a > ts_a:
            ok = bool(torch.equal(audio[:, :, ts_a:te_a], clean_a[:, :, ts_a:te_a]))
    if not ok:
        raise RuntimeError("chain: the retake window's fixed head / tail is not the input video's")


def run_chain_h3(
    pipe: P.H3Pipeline,
    spec: H3ChainSpec,
    progress: Callable[..., None],
    log: Callable[[str], None],
) -> dict:
    """Run the chain on a loaded ``pipe`` and write ``spec.base.output_path``.

    ``progress(stage, index, total, *, outer_index=None, outer_total=None)``:
    the clip's stages carry ``outer_index`` = the clip (0-based) and
    ``outer_total`` = the clip count; the decode's progress goes through the
    pipeline's original ``_progress``, with no outer position. Returns the
    single job's ``done`` fields (``num_frames`` = the timeline's) plus ``chain``.

    A clip with references runs the single job's reference steps (``generate``
    without key frames): read before its text encoder, encoded after it in a
    ``reference_encode`` phase by a video encoder built for this clip only, and
    handed to its denoise next to the fixed head. With ``keep_reference_latents``
    (台帳 §1-297) the chain is one job of the reference latents: ``begin`` with
    every clip's files after the checks, ``end`` in the outer ``finally``, so a
    later clip reuses what an earlier clip (or an earlier job) encoded.

    With ``spec.source`` (video-to-video) the input video's tail is read on the
    CPU before anything else, encoded in clip 0's ``source_encode`` phase (the
    ``encode`` stage's 4th step) and becomes clip 0's fixed head; the decode
    trims it off and writes ``<stem>_audio_handle.wav``, and ``chain`` gains
    ``v2v``. A clip's key frames (``images``) run the single I2V job's steps:
    read before its text encoder, the first / last frame to the vision tower
    (none with references; 裁定 59), encoded in an ``image_encode`` phase.

    With ``spec.retake`` the window is read on the CPU before anything else,
    encoded in clip 0's ``source_encode`` phase, fixed at its head and tail
    (:func:`retake_fix`, self-checked bit for bit after the denoise) and
    decoded whole (``trim_head=0``); ``chain`` gains ``retake``.

    With ``spec.base.negative_prompt`` (VSF, 台帳 §1-127) clip 0's text encoder
    also encodes the negative prompt (one more ``encode`` step, before the key
    frames' or the input video's), every clip's denoise uses those hidden
    states, and each clip record gains ``vsf`` (the single job's ``h3.vsf``).

    A clip with its own source audio (``H3ChainClipSpec.source_audio``, 台帳
    §1-120) reads its waveform on the CPU before its text encoder, from sample
    ``clip_audio_start_sample(offset_frames)`` (an audio latent boundary), and
    above strength 0 encodes it in an ``audio_encode`` phase (the ``encode``
    stage's last step, after the references); its new audio rows take the
    value ``1 - strength`` (:func:`clip_audio_a2v_fix`), its fixed head stays
    the previous tail. The clip record gains ``a2v``; the chain always decodes
    its audio (no original waveform is muxed).
    """
    if pipe._dit_cfg is None:
        raise RuntimeError("generate before load")
    base = spec.base
    keep = bool(base.keep_resident)
    started = time.perf_counter()
    cuda = pipe.device.type == "cuda"
    ok = False
    lora_report: list[dict] = []
    clip_phases: list[P._Phases] = []
    clip_records: list[dict] = []
    decode_phases = P._Phases(cuda=cuda)
    prefetch_used = "off"
    size_bytes = 0
    layout: H3ChainLayout | None = None
    source = spec.source
    v2v_runtime: dict = {}
    retake = spec.retake
    retake_runtime: dict = {}
    # te_combined_read (台帳 1-303 方向 B): the later clips' text encoder inputs while clip 0's
    # encode runs, and the conditioning it made for them, the inputs let go after clip 0's
    # encode, each conditioning at its clip's turn; held here only (never on ``pipe``), emptied
    # in the ``finally``.
    te_others: list = []
    te_prepared: list = []
    combined = bool(base.te_combined_read)
    # Latent anchor (台帳 §1-308): the resolved settings, their latents, clip 0's statistics.
    anchor = spec.latent_anchor
    anchor_settings: dict | None = None
    anchor_geo = None
    anchor_mu0 = anchor_sigma0 = None
    try:
        _check_spec(spec)
        layout = _layout(spec)
        if anchor is not None:
            anchor_settings = _latent_anchor_settings(spec)
            anchor_geo = latent_anchor_geometry(
                anchor_settings, overlap_frames=layout.overlap_frames,
                source_context_frames=layout.source_context_px,
            )
            log(f"chain: latent anchor {anchor_settings} N={anchor_geo.ramp_latents} "
                f"anchor_latents={list(anchor_geo.anchor_latents)} applied={latent_anchor_applies(anchor_settings)}")
        requests = clip_requests(spec)
        pi = base.pi_h3
        # ``dit_path``: a pi-H3 chain's file is matched against this DiT's header
        # (only such a chain reads it), as in a single job.
        for req in requests:
            P.validate_request(req, dit_path=pipe.paths.transformer)
        # The reference latents kept from earlier jobs: only the files of this chain's clips stay.
        pipe._ref_latents.begin(P.reference_identities(requests, bool(base.keep_reference_latents)))
        # The conditioning kept from earlier jobs (台帳 §1-298): only the inputs of this chain's clips stay.
        keep_te = bool(base.keep_text_conditioning)
        pipe._te_conditioning.begin(P.text_conditioning_heads(requests, keep_te))
        # Sol-H3-VAE: decided once for the chain's one decode (None without sol_vae).
        sol = P.sol_start(base, pipe.device)
        # Spark-H3: decided once for the chain; each clip's _denoise makes and closes its own state.
        spark = P.spark_start(base)
        if spark is not None and spark["unavailable"] is not None:
            log("chain: spark_h3 not available in this process, the chain runs without it "
                "(the reason is in h3.spark_h3.detail)")
        spark_clip_records: list[dict] = []
        pi_feats: list = []         # pi-H3: each clip's last-evaluation rows (CPU)
        pi_drop: list[int] = []     # pi-H3: how many of each clip's first latents are dropped
        pi_clip_records: list[dict] = []
        # VSF (台帳 §1-127): every clip inherits the base's negative prompt; it is
        # encoded once, on clip 0, and its hidden states are reused by every clip.
        has_neg = bool(base.negative_prompt.strip())
        negative_hidden = None
        n = len(requests)
        k = layout.overlap_latents
        video_cat = audio_cat = prev_video = None
        src_frames = src_wave = src_info = None
        if source is not None:
            # The input video's tail, read on the CPU before any model (a bad file
            # costs no text-encoder read); its audio only when it has some.
            from engine_h3.source_tail import has_audio_stream, read_source_tail  # noqa: PLC0415

            src_frames, src_info = read_source_tail(
                source.path, int(base.width), int(base.height), int(layout.source_context_px),
            )
            if has_audio_stream(source.path):
                from engine_h3.source_audio import load_source_waveform  # noqa: PLC0415

                try:
                    src_wave, _wave_info = load_source_waveform(
                        source.path, keep_samples=1, read_samples=int(layout.n_ctx_a) * P.AUDIO_HOP,
                    )
                except ValueError as exc:
                    # An audio track that ends before the context window has no samples
                    # to freeze: generate the audio freely, as for a file without audio.
                    src_wave = None
                    log(f"chain: input video audio not usable, generating audio freely ({exc})")
            v2v_runtime["source_had_audio"] = src_wave is not None
        retake_fixed = None
        if retake is not None:
            # The retake window, read on the CPU before any model, as the V2V tail.
            src_frames, src_wave, src_info = _read_retake_window(retake, base, layout, log)
            retake_runtime["source_had_audio"] = src_wave is not None
            retake_runtime["muxed_original_waveform"] = float(retake.audio_strength) == 1.0 and src_wave is not None
        for i, req in enumerate(requests):
            has_neg_i = has_neg and i == 0   # the negative's text encoder forward: clip 0 only
            from_source = i == 0 and source is not None
            from_retake = i == 0 and retake is not None
            ka = layout.audio_overlap_latents[i - 1] if i else 0   # clip 0 with a source: set by its encode
            P._free_cuda()
            phases = P._Phases(cuda=cuda)
            clip_phases.append(phases)
            video_fix = audio_fix = None
            if i:
                video_fix, audio_fix = carry_fix(
                    prev_video, audio_cat, layout.clip_latent_frames[i], layout.clip_audio_latents[i], k, ka,
                )
            log(f"chain: clip {i + 1}/{n} seed={req.seed} frames={req.num_frames} "
                + (f"fixed head k={k} ka={ka}" if i else
                   "fixed head from the input video" if from_source else
                   f"retake: fixed head and tail from the input video's window "
                   f"(audio_strength={float(retake.audio_strength)})" if from_retake else "no fixed head"))
            original_progress = pipe._progress
            pipe._progress = functools.partial(progress, outer_index=i, outer_total=n)
            try:
                with torch.no_grad():
                    # Key frames (台帳 §1-121): read on the CPU before the
                    # text encoder, as in a single I2V job. Only the first and the last
                    # frame go to the vision tower (裁定 59); none with references
                    # (P.te_key_frames). For the conditioning's key (台帳 §1-298) their
                    # files are stat'ed before they are read.
                    te_frames = {int(img.frame_idx) for img in P.te_key_frames(req)}
                    frame_ids = P.te_frame_identities(P.te_key_frames(req)) if keep_te else None
                    canvases, cond_frame_idx, source_size = _load_key_frames(req)
                    vision_images = [c for m, c in zip(cond_frame_idx, canvases) if m in te_frames]
                    # Ref2VA (台帳 §1-109): the clip's references are read on the CPU
                    # before its text encoder, as in a single job; none = as before.
                    media = pipe._read_references(req)
                    # The clip's own A2V source audio (台帳 §1-120): read on the CPU
                    # before its text encoder, as in a single A2V job, from the audio
                    # latent boundary of its offset; none = as before.
                    clip_audio = spec.clips[i].source_audio
                    wave = None
                    clip_a2v: dict | None = None
                    s_i = 0.0
                    if clip_audio is not None:
                        from engine_h3.source_audio import load_source_waveform  # noqa: PLC0415

                        s_i = float(clip_audio.strength)
                        a_lat_i = int(layout.clip_audio_latents[i])
                        start = clip_audio_start_sample(int(clip_audio.offset_frames))
                        required = round(int(req.num_frames) * P.AUDIO_SAMPLE_RATE / int(req.frame_rate))
                        wave, wave_info = load_source_waveform(
                            clip_audio.path, keep_samples=required,
                            read_samples=a_lat_i * P.AUDIO_HOP + P.AUDIO_SAMPLE_RATE, start_samples=start,
                        )
                        clip_a2v = {
                            "mask_value": 1.0 - s_i,
                            "audio_latents": a_lat_i,
                            "fixed_head_latents": int(ka),
                            "start_sample": int(start),
                            "required_samples": int(required),
                            "encoded_samples": 0,
                            "channels_used": wave_info.get("channels_used"),
                            "resampler": wave_info.get("resampler"),
                            "encoder_tensors": None,
                            "audio_output": "decoded",   # a chain always decodes (no original waveform muxed)
                        }
                    # Strength 0 is mask value 1 on every new row: no effect, so nothing is encoded.
                    encode_audio_i = wave is not None and s_i > 0.0
                    if not encode_audio_i:
                        wave = None
                    # The key frames' VAE step (4th of the encode stage, 5th after clip 0's negative) also counts the
                    # input video's encode (V2V or a retake window); they never meet in one clip.
                    has_cond = bool(canvases) or from_source or from_retake
                    encode_total = P.encode_steps(
                        has_cond=has_cond, has_audio=encode_audio_i, has_refs=bool(media), has_neg=has_neg_i,
                    )
                    # Only clip 0 of a VSF chain passes the key: every other call is the same as before.
                    neg_kw = {"negative_prompt": req.negative_prompt} if has_neg_i else {}
                    # Only an A2V clip passes has_audio: every other call is the same as before.
                    audio_kw = {"has_audio": True} if encode_audio_i else {}
                    # Only a keep_text_conditioning chain passes the keys (台帳 §1-298); the
                    # negative's only on clip 0, where it is encoded.
                    te_kw = {"te_keys": (
                        P.te_positive_key(req, media, frame_ids),
                        P.te_negative_key(req.negative_prompt) if has_neg_i else None,
                    )} if keep_te else {}
                    # Only a te_combined_read chain passes ``others`` (clip 0: every later clip's
                    # text encoder input, read here, before clip 0's encode) or ``prepared``
                    # (a later clip: what clip 0's call made for it) (台帳 1-303 方向 B).
                    combined_kw: dict = {}
                    if combined and i == 0:
                        te_others[:] = _combined_text_items(pipe, requests[1:], keep_te)
                        combined_kw = {"others": tuple(te_others)}
                    elif combined:
                        combined_kw = {"prepared": te_prepared[i]}
                        te_prepared[i] = None
                    with phases.phase("encode") as entry:
                        encoded = pipe._encode(
                            req.prompt, phases, images=vision_images, has_cond=has_cond,
                            refs=pipe._te_references(media), **neg_kw, **audio_kw, **te_kw, **combined_kw,
                        )
                        if "others" in combined_kw:
                            te_prepared[:] = [None, *encoded[-1]]
                            encoded = encoded[:-1]
                            te_others.clear()   # the later clips' references: read again at their turn
                        combined_kw = None
                        if has_neg_i:
                            hidden, tags, negative_hidden = encoded
                        else:
                            hidden, tags = encoded
                        del encoded
                        entry["text_tokens"] = int(hidden.shape[0])
                        if has_neg_i:
                            entry["negative_tokens"] = int(negative_hidden.shape[0])
                    cond_clean = None
                    if canvases:
                        with phases.phase("image_encode") as entry:
                            cond_clean = pipe._encode_image(canvases, entry, 4 + int(has_neg_i), encode_total)
                            entry["vision_tokens"] = int(phases.data["encode"].get("te_read", {}).get("vision_tokens", 0))
                            entry["canvas"] = [int(req.width), int(req.height)]
                            entry["source_size"] = source_size
                    del canvases, vision_images
                    if from_source:
                        with phases.phase("source_encode") as entry:
                            entry["source_size"] = src_info["source_size"]
                            src_video, src_audio = pipe._encode_source_tail(
                                src_frames, src_wave, entry, 4 + int(has_neg_i), encode_total,
                            )
                            ka = int(entry["freeze_ka"])
                        src_frames = src_wave = None
                        v2v_runtime["freeze_ka"] = ka
                        # The input video's tail is clip 0's fixed head, as a previous clip's
                        # (its own length n_ctx_v, not the seams' k).
                        prev_video, audio_cat = src_video, src_audio
                        video_fix, audio_fix = carry_fix(
                            prev_video, audio_cat, layout.clip_latent_frames[0], layout.clip_audio_latents[0],
                            layout.n_ctx_v, ka,
                        )
                        del src_video, src_audio
                    if from_retake:
                        with phases.phase("source_encode") as entry:
                            entry["source_size"] = src_info["source_size"]
                            src_video, src_audio = pipe._encode_source_tail(
                                src_frames, src_wave, entry, 4 + int(has_neg_i), encode_total,
                            )
                        src_frames = None
                        if not retake_runtime["muxed_original_waveform"]:
                            src_wave = None   # kept only to be muxed at strength 1.0
                        te_a = 0 if src_audio is None else int(src_audio.shape[2])
                        video_fix, audio_fix = retake_fix(src_video, src_audio, layout, float(retake.audio_strength))
                        retake_fixed = (video_fix, audio_fix, te_a)
                        retake_runtime["te_a"] = te_a
                        retake_runtime["audio_frozen"] = audio_fix is not None and any(v == 0.0 for v in audio_fix[1])
                        del src_video, src_audio
                    ref_rows = None
                    ref_counts = None
                    if media:
                        with phases.phase("reference_encode") as entry:
                            # This clip's own video encoder (only for a picture / video
                            # reference), dropped once its references are encoded.
                            enc = pipe._build_video_encoder() if any(m["kind"] != "audio" for m in media) else None
                            te_refs = phases.data["encode"].get("te_read", {}).get("references", [])
                            # The references' step is the stage's last, or the one before
                            # the clip's source audio (an A2V clip, 台帳 §1-120).
                            ref_rows = pipe._encode_references(
                                media, entry, encode_total - int(encode_audio_i), encode_total, enc, te_refs,
                            )
                            enc = None
                            P._free_cuda()
                        media = None   # encoded: drop the read media before the denoise, as a single job
                        counts = {kind: sum(1 for s, _r in ref_rows if s.kind == kind) for kind in P.REFERENCE_KINDS}
                        ref_counts = {"pictures": counts["picture"], "videos": counts["video"], "audios": counts["audio"]}
                    if encode_audio_i:
                        # The clip's source audio: the stage's last step, after the references
                        # (the single A2V job's order); its encoder is built and dropped here.
                        with phases.phase("audio_encode") as entry:
                            clean_a2v = pipe._encode_audio(
                                wave, int(layout.clip_audio_latents[i]), entry, encode_total, encode_total,
                            ).cpu()
                        clip_a2v["encoded_samples"] = entry["encoded_samples"]
                        clip_a2v["encoder_tensors"] = entry["encoder_tensors"]
                        carried = audio_fix
                        audio_fix = clip_audio_a2v_fix(carried, clean_a2v, ka, s_i)
                        del clean_a2v, carried
                    wave = None
                    # The clip's own VSF report (the single job's ``h3.vsf``), only for a VSF chain.
                    clip_vsf: dict | None = {} if has_neg else None
                    # Only a pi-H3 chain passes the keys: every other call is the same as before.
                    pi_capture: dict = {}
                    pi_record: dict = {}
                    pi_den_kw = {"pi_capture": pi_capture, "pi_record": pi_record} if pi is not None else {}
                    # Only a Spark-H3 chain passes the keys (the same way).
                    spark_rec: dict = {}
                    spark_den_kw = {"spark": spark, "spark_clip_record": spark_rec} if spark is not None else {}
                    with phases.phase("denoise") as entry:
                        video, audio, prefetch_used = pipe._denoise(
                            req, hidden, tags, phases, entry,
                            cond_clean=cond_clean, cond_frame_idx=cond_frame_idx, keep=True,
                            lora_report=lora_report if i == 0 else None,
                            video_fix=video_fix, audio_fix=audio_fix, refs=ref_rows,
                            video_inject_clean=CHAIN_INJECT_CLEAN,
                            negative_hidden=negative_hidden if has_neg else None,
                            vsf_scale=float(req.vsf_scale), vsf_report=clip_vsf, **pi_den_kw, **spark_den_kw,
                        )
                    if spark is not None:
                        spark_clip_records.append(spark_rec)
                    video, audio = video.cpu(), audio.cpu()
                    if pi is not None:
                        pi_feats.append(pi_capture.pop("features"))
                        # From clip 1 on the fixed head is the previous clip's tail: dropped.
                        pi_drop.append(k if i else 0)
                        pi_clip_records.append(pi_record)
                    del pi_capture, pi_den_kw
            finally:
                pipe._progress = original_progress
            del hidden, tags, video_fix, audio_fix, media, ref_rows, cond_clean
            P._free_cuda()
            if int(video.shape[2]) != layout.clip_latent_frames[i] or int(audio.shape[2]) != layout.clip_audio_latents[i]:
                raise RuntimeError(
                    f"chain: clip {i + 1} latents {list(video.shape)} / {list(audio.shape)}, expected "
                    f"{layout.clip_latent_frames[i]} video / {layout.clip_audio_latents[i]} audio latents"
                )
            if anchor is not None and i == 0:
                # Clip 0's anchor statistics, from its own latents (never corrected).
                anchor_mu0, anchor_sigma0 = LA.anchor_stats(video, *anchor_geo.anchor_latents)
            head_equal = None
            if i or from_source:
                # Self-check: the fixed head must come back as the previous tail (or the
                # input video's) bit for bit (denoise_mask.finish puts the m = 0 rows
                # back to their clean latents).
                head_v = layout.n_ctx_v if from_source else k
                head_equal = bool(torch.equal(video[:, :, :head_v], prev_video[:, :, -head_v:])) and (
                    ka == 0 or bool(torch.equal(audio[:, :, :ka], audio_cat[:, :, -ka:]))
                )
                if not head_equal:
                    tail = "the input video's tail" if from_source else "the previous clip's tail"
                    raise RuntimeError(f"chain: clip {i + 1}'s fixed head is not {tail}")
            if from_retake:
                _check_retake_fixed(video, audio, retake_fixed[0], retake_fixed[1], layout, retake_fixed[2])
                retake_fixed = None
            anchor_record = raw_video_sha = None
            if anchor is not None and i:
                # From here on ``video`` is the corrected clip: its record, the joined
                # latents and the next clip's fixed head all take it ([0:k] untouched).
                raw_video_sha = latents_sha256(video)
                video, stats = LA.apply_latent_anchor(
                    video, anchor_mu0, anchor_sigma0, strength=float(anchor_settings["strength"]),
                    ramp_latents=anchor_geo.ramp_latents, cap_contrast_pct=int(anchor_settings["cap_contrast_pct"]),
                    cap_color_pct=int(anchor_settings["cap_color_pct"]), frozen=k,
                )
                anchor_record = {"N": int(anchor_geo.ramp_latents),
                                 "ramp_end_frame": int(anchor_settings["ramp_end_frame"]), **stats}
                log(f"chain: latent anchor clip {i + 1}: gain [{stats['gain_min']:.4f}, {stats['gain_max']:.4f}] "
                    f"(before the cap [{stats['gain_raw_min']:.4f}, {stats['gain_raw_max']:.4f}]) "
                    f"cap hits contrast={stats['cap_hits_contrast']} color={stats['cap_hits_color']}")
                del stats
            seconds = {"encode": phases.data.get("encode", {}).get("seconds")}
            for name in ("image_encode", "source_encode"):
                if name in phases.data:   # only for a clip with key frames / the input video
                    seconds[name] = phases.data[name].get("seconds")
            if ref_counts is not None:
                seconds["reference_encode"] = phases.data.get("reference_encode", {}).get("seconds")
            if "audio_encode" in phases.data:   # only for a clip whose own source audio was encoded
                seconds["audio_encode"] = phases.data["audio_encode"].get("seconds")
            seconds["denoise"] = phases.data.get("denoise", {}).get("seconds")
            record = {
                "prompt_sha256": _sha_text(req.prompt),
                "seconds": seconds,
                "latents_sha256": {"video": latents_sha256(video), "audio": latents_sha256(audio)},
                "head_equals_prev_tail": head_equal,
            }
            if ref_counts is not None:
                record["references"] = ref_counts   # only for a clip with references
            if clip_a2v is not None:
                record["a2v"] = clip_a2v   # only for a clip with its own source audio (台帳 §1-120)
            if has_neg:
                record["vsf"] = clip_vsf   # only for a VSF chain: the single job's h3.vsf
            if pi is not None:
                # Only for a pi-H3 chain: the clip's own part of the single job's h3.pi_h3.
                pr = pi_clip_records[i]
                record["pi_h3"] = {
                    "dit_source": pr.get("dit_source"),
                    "initial_state": pr.get("initial_state"),
                    "hidden_rows": int(pi_feats[i].hidden.shape[0]),
                    "dropped_head_latents": int(pi_drop[i]),
                }
            if spark is not None:
                # Only for a Spark-H3 chain: the clip's own h3.spark_h3 (the single job's function).
                record["spark_h3"] = P.spark_record(spark, [spark_clip_records[i]])[1]
            if anchor_record is not None:
                # Only for a latent anchor chain, from clip 1 on: ``latents_sha256`` above is
                # the corrected clip's, this the denoise's own (the video only: the audio is not corrected).
                record["raw_latents_sha256"] = {"video": raw_video_sha}
                record["latent_anchor"] = anchor_record
            clip_records.append(record)
            if i == 0:
                video_cat, audio_cat = video, audio   # with a source: its head is already in it
            else:
                video_cat = torch.cat([video_cat, video[:, :, k:]], dim=2)
                audio_cat = torch.cat([audio_cat, audio[:, :, ka:]], dim=2)
            prev_video = video
            del video, audio
        if int(video_cat.shape[2]) != layout.total_latent_frames or int(audio_cat.shape[2]) != layout.total_audio_latents:
            raise RuntimeError(
                f"chain: concatenated latents {list(video_cat.shape)} / {list(audio_cat.shape)}, expected "
                f"{layout.total_latent_frames} video / {layout.total_audio_latents} audio latents"
            )
        decode_kw: dict = {}
        if sol is not None:
            # Only a sol_vae chain passes the key (the size is judged on the joined latents).
            decode_kw["sol"] = sol
        if pi is not None:
            # The clips' rows joined (heads dropped from clip 1 on), checked as the latents are.
            joined = join_dwd_features(pi_feats, pi_drop)
            pi_feats = None
            t_join = int(joined.grid[0])
            if t_join != layout.total_latent_frames or (t_join - 2) % 5:
                raise RuntimeError(
                    f"chain: joined DWD rows of {t_join} latents, expected {layout.total_latent_frames} (5n+2)"
                )
            decode_kw["dwd"] = {"path": pi.path, "features": joined}
            del joined
        del prev_video, negative_hidden   # the negative's hidden states, reused by every clip
        if not keep:
            # As a single job without the key: its denoise drops the DiT before
            # the decode; every clip here kept it (keep=True), so let it go now.
            pipe.release_resident()
        P._free_cuda()
        out_req = dataclasses.replace(base, num_frames=layout.total_frames, output_path=base.output_path)
        with torch.no_grad():
            with decode_phases.phase("decode") as entry:
                # The decoders compute on the latents' device: hand them over on the pipeline's.
                if retake is not None:
                    # A retake: the whole window, no trim, no audio handle or fade; at
                    # strength 1.0 the original waveform goes into the mp4.
                    size_bytes = pipe._decode(
                        out_req, video_cat.to(pipe.device), audio_cat.to(pipe.device), entry, keep=keep,
                        source_wave=src_wave if retake_runtime["muxed_original_waveform"] else None, trim_head=0,
                        **decode_kw,
                    )
                    src_wave = None
                elif source is None:
                    size_bytes = pipe._decode(
                        out_req, video_cat.to(pipe.device), audio_cat.to(pipe.device), entry, keep=keep,
                        **decode_kw,
                    )
                else:
                    # Video-to-video: the input video's context frames are cut off the
                    # mp4, and the untrimmed audio is kept beside it for the JOIN.
                    out = Path(str(base.output_path))
                    size_bytes = pipe._decode(
                        out_req, video_cat.to(pipe.device), audio_cat.to(pipe.device), entry, keep=keep,
                        trim_head=int(layout.trim_px), handle_path=str(out.with_name(out.stem + "_audio_handle.wav")),
                        **decode_kw,
                    )
        del video_cat, audio_cat, decode_kw
        ok = True
    finally:
        te_others.clear()
        te_prepared.clear()
        # First, so a raise below cannot skip it; a clip that failed fails the whole chain.
        pipe._ref_latents.end(ok)
        pipe._te_conditioning.end(ok)
        if not (ok and keep):
            pipe.release_resident()
        P._free_cuda()
    mem = P._mem_gib()
    all_phases = clip_phases + [decode_phases]
    h3 = {
        "phases": {"clips": [p.data for p in clip_phases], "decode": decode_phases.data.get("decode", {})},
        "quant_backends": P._backend_summary(pipe.quant_backends),
    }
    if base.loras:
        h3["loras"] = lora_report   # clip 0's: every clip attaches the same files
    extra: dict = {}
    if base.pi_h3 is not None:
        # Only for a pi-H3 chain: clip 0's h3.pi_h3 (every clip runs the same file;
        # each clip's own part is in chain.clips[i].pi_h3) and the one decode's DWD.
        dec_dwd = decode_phases.data.get("decode", {}).get("dwd", {})
        h3["pi_h3"] = {**pi_clip_records[0],
                       "dwd": {"chunks": len(dec_dwd.get("chunks", [])), "seconds": dec_dwd.get("seconds")}}
        extra["pi_h3_used"] = pi_clip_records[0].get("choice")
    if base.sol_vae is not None:
        # Only for a sol_vae chain: the one decode's record, as a single job's.
        extra["sol_vae_used"], h3["sol_vae"] = P.sol_record(decode_phases.data.get("decode", {}))
    if base.spark_h3 is not None:
        # Only for a Spark-H3 chain: "on" when any clip ran a sparse evaluation; each clip's
        # own value is in chain.clips[i].spark_h3.
        extra["spark_h3_used"], h3["spark_h3"] = P.spark_record(spark, spark_clip_records, whole_chain=True)
    if anchor is not None:
        # Only for a latent anchor chain (metadata h3.latent_anchor); each clip's own
        # values are in chain.clips[i].latent_anchor (i >= 1).
        h3["latent_anchor"] = {
            "formula_version": LATENT_ANCHOR_FORMULA_VERSION,
            "settings": {name: float(v) if name == "strength" else int(v) for name, v in anchor_settings.items()},
            "anchor_frames": [int(anchor_settings["anchor_start_frame"]), int(anchor_settings["anchor_end_frame"])],
            "anchor_latents": [int(x) for x in anchor_geo.anchor_latents],
            "mu0": LA.as_floats(anchor_mu0),
            "sigma0": LA.as_floats(anchor_sigma0),
            "applied": latent_anchor_applies(anchor_settings),
        }
    chain = layout.to_dict()
    v2v_layout = chain.pop("v2v", None)
    retake_layout = chain.pop("retake", None)
    chain.update({
        "seeds": [int(spec.seed) + i for i in range(len(spec.clips))],
        "clips": clip_records,
        "h3": {"overlap_frames": layout.overlap_frames, "inject_clean": CHAIN_INJECT_CLEAN, "decode": "once"},
    })
    if source is not None:
        # Only with an input video, last: a plain chain's block is unchanged. The
        # layout's six keys plus the run's, the LTX chain's sixteen.
        dec = decode_phases.data.get("decode", {})
        freeze_ka = int(v2v_runtime["freeze_ka"])
        chain["v2v"] = {
            **v2v_layout,
            "context_frames": int(source.context_frames),
            "freeze_ka": freeze_ka,
            "trimmed_px": int(dec["trimmed_frames"]),
            "trimmed_audio_samples": int(dec["trimmed_audio_samples"]),
            "audio_fade_in_samples": int(dec["audio_fade_in_samples"]),
            "source_had_audio": bool(v2v_runtime["source_had_audio"]),
            "audio_head_frozen": freeze_ka > 0,
            "decoded_frames_px": int(dec["decoded_frames"]),
            "audio_handle_filename": dec["audio_handle"],
            "handle_context_seconds": round(int(layout.trim_px) / int(base.frame_rate), 6),
        }
    if retake is not None:
        # Only for a retake, last: the layout's eight keys (n_tail_a the run's,
        # from the encoded audio) plus the run's, the LTX retake's names with
        # audio_strength in place of regenerate_audio.
        dec = decode_phases.data.get("decode", {})
        te_a = int(retake_runtime["te_a"])
        chain["retake"] = {
            **retake_layout,
            "n_tail_a": max(0, te_a - int(layout.retake_audio_tail_start)),
            "audio_strength": float(retake.audio_strength),
            "source_had_audio": bool(retake_runtime["source_had_audio"]),
            "audio_frozen": bool(retake_runtime["audio_frozen"]),
            "muxed_original_waveform": bool(retake_runtime["muxed_original_waveform"]),
            "decoded_frames_px": int(dec["frames"]),
        }
    return {
        "seed_used": int(spec.seed),
        "sampler": pipe.sampler,
        "num_inference_steps": int(base.num_inference_steps),
        "shift_video": float(base.shift_video),
        "shift_audio": float(base.shift_audio),
        "peak_vram_mb": max(p.peak_alloc_mib for p in all_phases) if cuda else None,
        "peak_vram_reserved_mb": max(p.peak_reserved_mib for p in all_phases) if cuda else None,
        "rss_peak_gib": mem.get("rss_peak"),
        "commit_gib": mem.get("commit"),
        "commit_peak_gib": mem.get("commit_peak"),
        "seconds": round(time.perf_counter() - started, 2),
        "num_frames": int(layout.total_frames),
        "frame_rate": int(base.frame_rate),
        "width": int(base.width),
        "height": int(base.height),
        "size_bytes": int(size_bytes),
        "attention_used": pipe._attention_for(base),
        "block_swap_prefetch_used": prefetch_used,
        "keep_resident_used": "on" if keep else "off",
        "vram16_mode_used": "on" if base.vram16_mode else "off",
        "images_used": sum(len(c.images) for c in spec.clips),
        **extra,
        "h3": h3,
        "chain": chain,
    }
