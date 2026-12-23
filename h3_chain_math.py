"""MiniMax H3 chain (clip concatenation) geometry -- torch-free.

The H3 counterpart of ``chain_math.py``: the frame / latent bookkeeping of a
chain whose clips carry the previous clip's last latents over as their fixed
head (Docs/MINIMAX_H3_DESIGN.md 裁定 84; measured in VERIFICATION_LOG §183).
Lives at the repository root, next to ``chain_math.py`` / ``h3_format.py``, because the app
process (torch-less ``.venv``) needs it for the request check and the mock,
and the server side does not import the ``engine_h3`` package (a boundary).
The engine (``engine_h3.chain_h3``) lays out its clips from the same function.

Clip i has ``F_i = 17 a_i + 5`` frames, ``T'_i = 5 a_i + 2`` video latent
frames and ``A_i = round(F_i * 5/3)`` audio latents (40 per second at 24 fps).
The overlap ``O`` is one of :data:`H3_CHAIN_OVERLAP_CHOICES` frames (22 when
not chosen); ``O = 17m + 5`` frames are ``k = 5m + 2`` video latent frames.
Clip i >= 1 starts at frame ``S_i`` of the timeline (``S_1 = F_0 - O``,
``S_i = S_{i-1} + F_{i-1} - O``) and its new content starts at
``J_i = S_i + O``. Its fixed head is the previous clip's last ``k`` video
latents and the CONCATENATED audio's last ``ka_i = A_acc - round(S_i * 5/3)``
audio latents (``A_acc`` = the concatenated audio's actual length so far).
Concatenation: video ``cat(prev, cur[:, :, k:])``, audio
``cat(prev, cur[:, :, ka_i:])``.

The audio of a seam lands on a latent boundary only when ``S_i * 5/3`` is an
integer (``S_i`` a multiple of 3); otherwise it is placed up to 1/3 latent
off, and the concatenated audio can end one latent longer or shorter than
``round(F_total * 5/3)`` (``audio_latent_excess`` in -1..+1; the mp4 writer
cuts or keeps the audio at the video's length). Both are accepted and
recorded (裁定 84-6); ``audio_drift_flags`` tells the UI which seams drift.

Video-to-video (``source_video=True``, 台帳 §1-121): the tail of an input
video, ``C`` frames (one of :data:`H3_CHAIN_CONTEXT_CHOICES`, 22 when not
chosen; independent of ``O``), is clip 0's fixed head. It lies wholly inside
clip 0, so it adds no frame to the timeline: ``S_i``, ``J_i``, ``ka_i``, the
drift flags, the totals and the junctions are those of the same clips without
it, all on the timeline BEFORE the ``C`` context frames are trimmed off the
delivered mp4 (the LTX chain's convention). The layout then also carries the
LTX chain's V2V fields (``source_context_px`` ... ``new_frames_px``), and only
then ``to_dict()`` appends them as ``"v2v"``. With a source a chain may have a
single clip, and clip 0 needs new frames past its head (``C + 17``, as a later
clip's ``O + 17``).

Retake (``retake=True``, 台帳 §1-123): the one clip IS a window cut out of an
input video, and only its middle is redrawn. The window's first and last 22
frames (always 22, whatever ``O`` can be; 7 video latents each, indices
``[0, 7)`` and ``[T' - 7, T')``) are fixed rows; the free middle is ``T' - 14`` latents, so the window needs
``F >= 73``. The audio's fixed head is ``h_a = floor(22 * 5/3)`` (36) latents,
its fixed tail starts at ``ts_a = ceil((F - 22) * 5/3)`` and ends (exclusive)
where the encoder's output does, ``min(A, samples // 800)`` (a latent holding
the right zero padding stays free); the layout carries the nominal end from
``round(F * 4000/3)`` samples, the engine uses what it actually reads. The
window has no seam: the rest is a one-clip chain (``total_px`` = F). The layout
then also carries the LTX chain's retake fields (``window_px`` ...
``free_middle_px``), and only then ``to_dict()`` appends them as ``"retake"``.

Latent anchor (台帳 §1-308; the spike and the owner's design:
Docs/Outputs-archive/h3-latent-anchor-spike-2026-12-08/README.md 「設計の決定」):
clip i >= 1's new latents ``[k:T')`` are pulled per channel toward clip 0's
statistics over an anchor window, ramped in from the seam. This module holds
its frame / latent bookkeeping (``h3_latent_of_frame`` ... ``latent_anchor_geometry``),
shared by the app's request check, the mock and the engine; the correction
itself is ``engine_h3.latent_anchor`` (torch). The settings are 1-based pixel
frames, inclusive; the latents are computed here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

#: The overlap in pixel frames when the request does not choose one, and the
#: choices (each ``17m + 5``, evenly spaced: published as min / max / step). A retake's fixed head and tail are always the 22.
H3_CHAIN_OVERLAP_FRAMES = 22
H3_CHAIN_OVERLAP_CHOICES = (5, 22, 39)
#: The same for the frames an input video hands over to clip 0 (V2V).
H3_CHAIN_CONTEXT_FRAMES = 22
H3_CHAIN_CONTEXT_CHOICES = (22, 39, 56, 73)
#: The fixed rows' strength (裁定 84-1: fixed at 1.0, not a setting).
H3_CHAIN_OVERLAP_STRENGTH = 1.0
#: The clip count a chain accepts (the same range as the LTX chain).
H3_CHAIN_MIN_CLIPS = 2
H3_CHAIN_MAX_CLIPS = 24
#: The timeline's frame ceiling: the LTX chain's ``MAX_CHAIN_TOTAL_PIXEL_FRAMES``
#: (api/models.py; 24 * 481 = 11,544), held here because this module is
#: imported where ``api`` is not (agreement checked by test).
H3_CHAIN_MAX_TOTAL_FRAMES = 24 * 481

#: The H3 frame grid (17n+5) and the engine's shortest clip (engine_h3: 22).
_FRAMES_STEP = 17
_FRAMES_OFFSET = 5
_MIN_FIRST_FRAMES = 22
#: Video latent frames per grid step, and the audio latents per frame (40 / 24).
_LATENTS_PER_STEP = 5
_AUDIO_PER_FRAME = Fraction(5, 3)


def _latent_frames(frames: int) -> int:
    """``17a+5`` pixel frames -> ``5a+2`` video latent frames (the caller checked the grid)."""
    return (frames - _FRAMES_OFFSET) // _FRAMES_STEP * _LATENTS_PER_STEP + 2


def _audio_latents(frames: int) -> int:
    """``round(F * 5/3)``, exact (a third never ties). Equals engine_h3.constants.audio_latents."""
    return round(Fraction(frames) * _AUDIO_PER_FRAME)


#: The default overlap in video latent frames (7).
H3_CHAIN_OVERLAP_LATENTS = _latent_frames(H3_CHAIN_OVERLAP_FRAMES)
#: The clip count a chain with an input video accepts (one clip continues it).
H3_CHAIN_MIN_CLIPS_WITH_SOURCE = 1
#: The shortest retake window: 17 * 4 + 5, the least 17n+5 count that leaves a
#: free middle of 8 video latents past the fixed head (7) and tail (7). The
#: LTX retake's minimum is also 73, from its own grid (a different reason).
#: 操作パネルはこの値を `config.limits.retake_window_min_frames`（LTX の 73）で読んでいるので、変えるときは両方を見る。
H3_RETAKE_MIN_FRAMES = 73
#: The audio sample rate (engine_h3/constants.py AUDIO_SAMPLE_RATE; the app side
#: does not import engine_h3, agreement checked by test).
H3_AUDIO_SAMPLE_RATE = 32000
#: Audio samples per audio latent at 32 kHz (40 latents per second), and per frame (32000 / 24).
H3_AUDIO_SAMPLES_PER_LATENT = 800
H3_AUDIO_SAMPLES_PER_FRAME = Fraction(4000, 3)


def clip_audio_start_sample(offset_frames: int) -> int:
    """The 32 kHz sample a chain clip's own audio (per-clip A2V) starts at.

    ``offset_frames`` is the clip's start on the audio's timeline in frames
    (the UI's distribution sends ``S_i``; a hand-picked audio sends 0). The
    start is put on an AUDIO LATENT boundary, ``round(O * 5/3) * 800``: clip
    i's latent 0 sits at the concatenated audio's latent ``round(S_i * 5/3)``
    (``compute_h3_chain_layout``), so reading from there keeps the A2V rows
    sample-continuous with the fixed head (the previous clip's tail). The
    offset to the video is at most 1/3 latent, the drift a chain already
    accepts (裁定 84-6). The app's preflight and the engine both call this.
    """
    if isinstance(offset_frames, bool) or not isinstance(offset_frames, int) or offset_frames < 0:
        raise ValueError(f"offset_frames must be an integer >= 0 ({offset_frames!r})")
    return _audio_latents(offset_frames) * H3_AUDIO_SAMPLES_PER_LATENT


@dataclass(frozen=True)
class H3ChainLayout:
    """The resolved geometry of one H3 chain. Per-seam lists have one entry per
    clip i >= 1 (index 0 = the seam into clip 1); per-clip lists one per clip."""

    clip_frames: list[int]              # F_i
    clip_latent_frames: list[int]       # T'_i
    clip_audio_latents: list[int]       # A_i
    seam_start_frames: list[int]        # S_i: clip i's first frame on the timeline
    seam_new_frames: list[int]          # J_i = S_i + overlap: clip i's first new frame
    audio_overlap_latents: list[int]    # ka_i: the audio head clip i keeps
    total_frames: int                   # F_total
    total_latent_frames: int            # T'_total
    total_audio_latents: int            # the concatenated audio's actual length
    audio_latents_expected: int         # round(F_total * 5/3)
    audio_latent_excess: int            # actual - expected, in -1..+1
    audio_place_error_latents: list[float]   # |round(S_i*5/3) - S_i*5/3| per seam
    audio_head_shift_latents: list[float]    # round(S_i*5/3) - S_i*5/3 per seam (signed)
    audio_drift_flags: list[bool]       # per clip: its seam's audio is off a latent boundary (clip 0: False)
    overlap_frames: int                 # O
    overlap_latents: int                # k
    overlap_strength: float = H3_CHAIN_OVERLAP_STRENGTH
    # The LTX metadata writer's junction keys, same meaning: 0-based last frame
    # before the new content (the boundary is J / J+1), and the +-1 spread.
    segment_seam_junctions: list[int] = field(default_factory=list)
    all_junctions: list[int] = field(default_factory=list)
    # Video-to-video (an input video's tail is clip 0's fixed head), the LTX
    # chain layout's fields with the same meaning; None / 0 without a source,
    # where ``new_frames_px`` is simply the whole timeline.
    source_context_px: int | None = None      # the context frames, C
    n_ctx_v: int = 0                          # their video latent frames
    n_ctx_a: int = 0                          # their audio latents, round(C * 5/3)
    trim_px: int = 0                          # frames trimmed off the front of the mp4
    v2v_context_junction_px: int | None = None   # last context frame (the boundary is it / +1)
    new_frames_px: int = 0                    # frames delivered (after the trim)
    # Retake (the window's head and tail are fixed, the middle is redrawn), the
    # LTX chain layout's retake keys with the same meaning; None / 0 without it.
    retake_window_px: int | None = None       # the window, F (the whole one clip)
    retake_head_px: int = 0                   # the fixed head frames (22)
    retake_tail_px: int = 0                   # the fixed tail frames (22)
    retake_n_head_v: int = 0                  # their video latents: [0, 7)
    retake_n_tail_v: int = 0                  # ... and [T' - 7, T')
    retake_n_head_a: int = 0                  # the audio head, floor(22 * 5/3) (36)
    retake_n_tail_a: int = 0                  # the audio tail, nominal: max(0, te_a - ts_a),
    #                                           te_a = min(A, round(F * 4000/3) // 800), exclusive
    # Not in to_dict(): the audio tail's first latent for the engine and the mock.
    retake_audio_tail_start: int = 0          # ts_a = ceil((F - 22) * 5/3)

    @property
    def n_clips(self) -> int:
        return len(self.clip_frames)

    def to_dict(self) -> dict:
        out = {
            # The keys services/pipeline_manager.py reads from an LTX layout, same meaning.
            "total_px": self.total_frames,
            "segment_seam_junctions": list(self.segment_seam_junctions),
            "tile_seam_junctions": [],
            "all_junctions": list(self.all_junctions),
            "n_tiles": 0,
            "overlap_frames": self.overlap_frames,
            "overlap_strength": self.overlap_strength,
            # H3's own.
            "clip_frames": list(self.clip_frames),
            "clip_latent_frames": list(self.clip_latent_frames),
            "clip_audio_latents": list(self.clip_audio_latents),
            "overlap_latents": self.overlap_latents,
            "seam_start_frames": list(self.seam_start_frames),
            "seam_new_frames": list(self.seam_new_frames),
            "audio_overlap_latents": list(self.audio_overlap_latents),
            "total_latent_frames": self.total_latent_frames,
            "total_audio_latents": self.total_audio_latents,
            "audio_latents_expected": self.audio_latents_expected,
            "audio_latent_excess": self.audio_latent_excess,
            "audio_place_error_latents": list(self.audio_place_error_latents),
            "audio_head_shift_latents": list(self.audio_head_shift_latents),
            "audio_drift_flags": list(self.audio_drift_flags),
        }
        if self.source_context_px is not None:
            # Only with an input video: a plain chain's dict is unchanged.
            out["v2v"] = {
                "source_context_px": self.source_context_px,
                "n_ctx_v": self.n_ctx_v,
                "n_ctx_a": self.n_ctx_a,
                "trim_px": self.trim_px,
                "v2v_context_junction_px": self.v2v_context_junction_px,
                "new_frames_px": self.new_frames_px,
            }
        if self.retake_window_px is not None:
            # Only for a retake: a plain chain's dict is unchanged.
            out["retake"] = {
                "window_px": self.retake_window_px,
                "head_px": self.retake_head_px,
                "tail_px": self.retake_tail_px,
                "n_head_v": self.retake_n_head_v,
                "n_tail_v": self.retake_n_tail_v,
                "n_head_a": self.retake_n_head_a,
                "n_tail_a": self.retake_n_tail_a,
                # The PIXEL-domain span that is redrawn, [head_px, window_px - tail_px)
                # (the LTX chain's 2-list).
                "free_middle_px": [self.retake_head_px, self.retake_window_px - self.retake_tail_px],
            }
        return out


def _check_clip_frames(clip_frames, overlap: int, context: int | None, retake: bool) -> list[int]:
    """``context``: the input video's frames, or None without one."""
    frames = list(clip_frames)
    n = len(frames)
    least_clips = H3_CHAIN_MIN_CLIPS_WITH_SOURCE if (context is not None or retake) else H3_CHAIN_MIN_CLIPS
    if not least_clips <= n <= H3_CHAIN_MAX_CLIPS:
        raise ValueError(f"chain needs {least_clips}..{H3_CHAIN_MAX_CLIPS} clips (got {n})")
    out: list[int] = []
    for i, f in enumerate(frames):
        if isinstance(f, bool) or not isinstance(f, int):
            raise ValueError(f"clips[{i}]: num_frames must be an integer ({f!r})")
        if f < _FRAMES_OFFSET or (f - _FRAMES_OFFSET) % _FRAMES_STEP:
            raise ValueError(f"clips[{i}]: num_frames must be 17n+5")
        # A clip with a fixed head (every clip i >= 1, and clip 0 with a source) needs
        # one grid step past it; clip 0 without one must hold the head it hands over.
        if i > 0:
            least, why = overlap + _FRAMES_STEP, f" (overlap {overlap} + one grid step)"
        elif context is not None:
            least, why = context + _FRAMES_STEP, f" (source context {context} + one grid step)"
        else:
            least, why = max(_MIN_FIRST_FRAMES, overlap), ""
        if f < least:
            raise ValueError(f"clips[{i}]: num_frames must be at least {least}{why}")
        out.append(f)
    return out


def _spread(junctions: list[int], total: int) -> list[int]:
    """The junctions with their +-1 neighbours, inside the timeline (chain_math's rule)."""
    out: set[int] = set()
    for j in junctions:
        out.update((j - 1, j, j + 1))
    return sorted(x for x in out if 0 <= x < total - 1)


def compute_h3_chain_layout(
    clip_frames, *, source_video: bool = False, retake: bool = False,
    overlap_frames: int = H3_CHAIN_OVERLAP_FRAMES, source_context_frames: int = H3_CHAIN_CONTEXT_FRAMES,
) -> H3ChainLayout:
    """The chain's geometry for ``clip_frames`` (one 17n+5 count per clip, 2..24 clips).

    Raises ValueError (English, the 422 message; a clip's is prefixed with
    ``clips[i]: ``) for an ``overlap_frames`` (O) or ``source_context_frames``
    (C) that is not one of the choices (the one place they are checked), a
    count off the grid, ``clips[0]`` shorter than ``max(22, O)`` frames, a
    later clip shorter than ``O + 17`` frames (it would have no new latent
    frame past its fixed head), a clip count outside 2..24 or a timeline
    longer than 11,544 frames.

    ``source_video``: an input video's C-frame tail is clip 0's fixed head
    (module docstring): 1..24 clips, ``clips[0]`` at least ``C + 17`` frames,
    and the V2V fields are filled. Everything else is the same as without it
    (C is not read then).

    ``retake``: the one clip is a window of an input video whose head and tail
    are fixed (module docstring): exactly one clip of at least 73 frames, not
    together with ``source_video`` or an O other than 22, and the retake
    fields are filled. Everything else is the same as a one-clip chain.
    """
    if retake and source_video:
        raise ValueError("retake cannot be combined with an input video (source_video)")
    if overlap_frames not in H3_CHAIN_OVERLAP_CHOICES:
        raise ValueError(
            f"overlap_pixel_frames must be one of {', '.join(map(str, H3_CHAIN_OVERLAP_CHOICES))} ({overlap_frames!r})"
        )
    if source_video and source_context_frames not in H3_CHAIN_CONTEXT_CHOICES:
        raise ValueError(
            "source_video.context_frames must be one of "
            f"{', '.join(map(str, H3_CHAIN_CONTEXT_CHOICES))} on MiniMax H3 ({source_context_frames!r})"
        )
    if retake and overlap_frames != H3_CHAIN_OVERLAP_FRAMES:
        raise ValueError(
            f"overlap_pixel_frames must be {H3_CHAIN_OVERLAP_FRAMES} with a retake "
            f"(its fixed head and tail; got {overlap_frames})"
        )
    frames = _check_clip_frames(
        clip_frames, overlap_frames, source_context_frames if source_video else None, retake,
    )
    if retake:
        if len(frames) != 1:
            raise ValueError(f"retake needs exactly 1 clip (got {len(frames)})")
        if frames[0] < H3_RETAKE_MIN_FRAMES:
            raise ValueError(
                f"clips[0]: retake window ({frames[0]}) must be at least {H3_RETAKE_MIN_FRAMES} frames "
                f"(head {H3_CHAIN_OVERLAP_FRAMES} + tail {H3_CHAIN_OVERLAP_FRAMES} + a free middle)"
            )
    overlap, k = overlap_frames, _latent_frames(overlap_frames)
    total = sum(frames) - overlap * (len(frames) - 1)
    if total > H3_CHAIN_MAX_TOTAL_FRAMES:
        raise ValueError(
            f"total frames {total} exceed the cap {H3_CHAIN_MAX_TOTAL_FRAMES} (reduce clip count or lengths)"
        )
    t_lat = [_latent_frames(f) for f in frames]
    a_lat = [_audio_latents(f) for f in frames]
    starts: list[int] = []
    news: list[int] = []
    ka: list[int] = []
    shift: list[float] = []
    a_acc = a_lat[0]
    start_frame = 0
    for i in range(1, len(frames)):
        start_frame += frames[i - 1] - overlap
        exact = Fraction(start_frame) * _AUDIO_PER_FRAME
        place = round(exact)
        ka_i = a_acc - place
        if not 0 <= ka_i <= a_lat[i]:
            # No 17n+5 input reaches this (the head is about O * 5/3 latents).
            raise AssertionError(f"audio overlap ka={ka_i} out of [0, {a_lat[i]}] at S={start_frame}")
        starts.append(start_frame)
        news.append(start_frame + overlap)
        ka.append(ka_i)
        shift.append(float(place - exact))
        a_acc += a_lat[i] - ka_i
    t_total = t_lat[0] + sum(t - k for t in t_lat[1:])
    if t_total != _latent_frames(total):
        raise AssertionError(f"T'_total {t_total} != latent_frames({total})")
    expected = _audio_latents(total)
    junctions = [j - 1 for j in news]
    v2v: dict = {"new_frames_px": total}
    if source_video:
        context = source_context_frames
        v2v = {
            "source_context_px": context,
            "n_ctx_v": _latent_frames(context),
            "n_ctx_a": _audio_latents(context),
            "trim_px": context,
            "v2v_context_junction_px": context - 1,
            "new_frames_px": total - context,
        }
    rt: dict = {}
    if retake:
        window = frames[0]
        tail_start = math.ceil(Fraction(window - overlap) * _AUDIO_PER_FRAME)
        samples = round(window * H3_AUDIO_SAMPLES_PER_FRAME)   # a third never ties
        tail_end = min(a_lat[0], samples // H3_AUDIO_SAMPLES_PER_LATENT)
        rt = {
            "retake_window_px": window,
            "retake_head_px": overlap,
            "retake_tail_px": overlap,
            "retake_n_head_v": k,
            "retake_n_tail_v": k,
            "retake_n_head_a": math.floor(Fraction(overlap) * _AUDIO_PER_FRAME),
            "retake_n_tail_a": max(0, tail_end - tail_start),
            "retake_audio_tail_start": tail_start,
        }
    return H3ChainLayout(
        clip_frames=frames,
        clip_latent_frames=t_lat,
        clip_audio_latents=a_lat,
        seam_start_frames=starts,
        seam_new_frames=news,
        audio_overlap_latents=ka,
        total_frames=total,
        total_latent_frames=t_total,
        total_audio_latents=a_acc,
        audio_latents_expected=expected,
        audio_latent_excess=a_acc - expected,
        audio_place_error_latents=[abs(x) for x in shift],
        audio_head_shift_latents=shift,
        audio_drift_flags=[False] + [x != 0.0 for x in shift],
        overlap_frames=overlap,
        overlap_latents=k,
        segment_seam_junctions=junctions,
        all_junctions=_spread(junctions, total),
        **v2v,
        **rt,
    )


# --------------------------------------------------------------------------- #
# Latent anchor (台帳 §1-308): frames <-> latents, the settings' ranges and defaults
# --------------------------------------------------------------------------- #

#: The correction's formula version (``h3.latent_anchor.formula_version``): mean-centred,
#: the caps on the target before the strength, a ramp from weight 0 (the spike README's
#: 「式の変更」). A change of the formula is a new version.
LATENT_ANCHOR_FORMULA_VERSION = 1
#: The settings' keys, in the request's order (1-based pixel frames, inclusive).
LATENT_ANCHOR_FIELDS = (
    "strength", "ramp_end_frame", "anchor_start_frame", "anchor_end_frame", "cap_contrast_pct", "cap_color_pct",
)
#: The owner's defaults. 70 is latent 21's first frame (N = 14, the spike's Z14),
#: so the default ramp needs no rounding.
LATENT_ANCHOR_DEFAULT_STRENGTH = 1.0
LATENT_ANCHOR_DEFAULT_RAMP_END_FRAME = 70
LATENT_ANCHOR_DEFAULT_CAP_CONTRAST_PCT = 20
LATENT_ANCHOR_DEFAULT_CAP_COLOR_PCT = 100
#: The caps' upper ends (integer percent from 0).
LATENT_ANCHOR_MAX_CAP_CONTRAST_PCT = 100
LATENT_ANCHOR_MAX_CAP_COLOR_PCT = 200
#: The ramp's least end at the default overlap: a later clip's first new frame (O + 1 = 23), i.e. no ramp.
LATENT_ANCHOR_RAMP_MIN_FRAME = H3_CHAIN_OVERLAP_FRAMES + 1
#: The anchor window's grid (one latent block: 17 frames = 5 latents), its least
#: length, and the clip 0 length below which only the whole clip is taken (the
#: least 17n+5 count that holds 51 frames).
LATENT_ANCHOR_WINDOW_STEP = _FRAMES_STEP
LATENT_ANCHOR_WINDOW_MIN_FRAMES = 51
LATENT_ANCHOR_WINDOW_FIXED_BELOW = 56

#: Pixel frames per video latent in a 17-frame block past its first frame (16 / 4).
_FRAMES_PER_LATENT = (_FRAMES_STEP - 1) // (_LATENTS_PER_STEP - 1)


def _whole(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be an integer >= 0 ({value!r})")
    return value


def _not_int(value) -> bool:
    return isinstance(value, bool) or not isinstance(value, int)


def h3_latent_of_frame(frame: int) -> int:
    """The video latent holding 0-based pixel frame ``frame``.

    A 17-frame block ``b`` is 5 latents: its first frame alone, then four of 4
    frames each. With ``pos = frame % 17``: ``5b`` at ``pos = 0``, else
    ``5b + 1 + (pos - 1) // 4``. A 17a+5 clip's last frame is latent ``5a + 1``.
    """
    b, pos = divmod(_whole(frame, "frame"), _FRAMES_STEP)
    base = _LATENTS_PER_STEP * b
    return base if pos == 0 else base + 1 + (pos - 1) // _FRAMES_PER_LATENT


def h3_latent_first_frame(latent: int) -> int:
    """The first 0-based pixel frame of video latent ``latent`` (``17b`` for
    ``latent = 5b``, else ``17b + 1 + 4 (r - 1)`` for ``latent = 5b + r``)."""
    b, r = divmod(_whole(latent, "latent"), _LATENTS_PER_STEP)
    base = _FRAMES_STEP * b
    return base if r == 0 else base + 1 + _FRAMES_PER_LATENT * (r - 1)


def _anchor_clip_frames(clip_frames) -> list[int]:
    frames = list(clip_frames)
    if not frames:
        raise ValueError("latent_anchor needs at least one clip")
    return frames


def latent_anchor_ramp_basis(clip_frames) -> int:
    """F: the shortest clip from ``clips[1]`` on, or ``clips[0]``'s length for one clip."""
    frames = _anchor_clip_frames(clip_frames)
    return min(frames[1:]) if len(frames) > 1 else frames[0]


def latent_anchor_ramp_range(clip_frames, overlap_frames: int = H3_CHAIN_OVERLAP_FRAMES) -> tuple[int, int]:
    """``ramp_end_frame``'s range ``(O + 1, max(O + 1, F - O))``, 1-based and inclusive
    (O = ``overlap_frames``).

    Up to F - O every later clip's last O frames (the k latents the next clip
    takes over) stay at full strength, so the ramp never changes what is handed over.
    """
    lo = overlap_frames + 1
    return lo, max(lo, latent_anchor_ramp_basis(clip_frames) - overlap_frames)


def latent_anchor_window_stops(first_frames: int) -> list[int]:
    """The anchor window's boundaries on ``clips[0]`` (``F1`` frames): ``[0, 17, ..., 17a, F1]``.

    A window ``[start, end]`` (1-based, inclusive) runs from one boundary + 1 to a
    later one: ``start`` is 17m + 1, ``end`` a multiple of 17 or ``F1`` (the last
    step is 5 frames), and it is at least 51 frames long. Below 56 frames only the
    whole clip, ``[1, F1]``, is taken (:func:`latent_anchor_violation`). On the 17
    grid a window covers whole 5-latent blocks.
    """
    f1 = _whole(first_frames, "first_frames")
    if f1 < 1:
        raise ValueError(f"first_frames must be at least 1 ({f1})")
    return list(range(0, f1, LATENT_ANCHOR_WINDOW_STEP)) + [f1]


def resolve_latent_anchor_defaults(
    clip_frames, *, overlap_frames: int = H3_CHAIN_OVERLAP_FRAMES,
    strength=None, ramp_end_frame=None, anchor_start_frame=None, anchor_end_frame=None,
    cap_contrast_pct=None, cap_color_pct=None,
) -> dict:
    """The settings with each None replaced by its default, in ``LATENT_ANCHOR_FIELDS`` order.

    Defaults: ``strength`` 1.0; ``ramp_end_frame`` 70, clamped into
    :func:`latent_anchor_ramp_range`; the window ``clips[0]``'s whole
    length, ``anchor_start_frame`` 1 and ``anchor_end_frame`` ``F1`` (each on its
    own); the caps 20 / 100. A value given is returned as it is (the check is
    :func:`latent_anchor_violation`).
    """
    frames = _anchor_clip_frames(clip_frames)
    lo, hi = latent_anchor_ramp_range(frames, overlap_frames)
    ramp = max(lo, min(LATENT_ANCHOR_DEFAULT_RAMP_END_FRAME, hi))
    given = {
        "strength": strength, "ramp_end_frame": ramp_end_frame, "anchor_start_frame": anchor_start_frame,
        "anchor_end_frame": anchor_end_frame, "cap_contrast_pct": cap_contrast_pct, "cap_color_pct": cap_color_pct,
    }
    defaults = {
        "strength": LATENT_ANCHOR_DEFAULT_STRENGTH, "ramp_end_frame": ramp, "anchor_start_frame": 1,
        "anchor_end_frame": frames[0], "cap_contrast_pct": LATENT_ANCHOR_DEFAULT_CAP_CONTRAST_PCT,
        "cap_color_pct": LATENT_ANCHOR_DEFAULT_CAP_COLOR_PCT,
    }
    return {name: defaults[name] if given[name] is None else given[name] for name in LATENT_ANCHOR_FIELDS}


def latent_anchor_violation(
    clip_frames, settings, *, retake: bool = False, pi_h3: bool = False,
    overlap_frames: int = H3_CHAIN_OVERLAP_FRAMES, source_context_frames: int | None = None,
) -> str | None:
    """Why the latent anchor cannot run, or None. English: the 422 message.

    ``settings``: the six keys, resolved (:func:`resolve_latent_anchor_defaults`).
    The conflicts first, in this order: a retake, pi-H3 (its decode reads the
    denoiser's rows, not the latents, so a correction would not show) and a
    single clip; then the values in ``LATENT_ANCHOR_FIELDS`` order. With an
    input video (``source_context_frames`` = C, None without one) the window
    must end past its C frames: they are not the DiT's, and
    :func:`latent_anchor_geometry` leaves them out of the statistics. The app's
    ``validate_chain`` (after ``compute_h3_chain_layout``) and the engine's
    ``_check_spec`` both use it.
    """
    frames = _anchor_clip_frames(clip_frames)
    if retake:
        return "latent_anchor cannot be combined with retake"
    if pi_h3:
        return "latent_anchor cannot be combined with pi-H3 (its decode does not read the corrected latents)"
    if len(frames) < 2:
        return f"latent_anchor needs at least 2 clips (got {len(frames)})"
    s = settings.get("strength")
    if isinstance(s, bool) or not isinstance(s, (int, float)) or not (math.isfinite(s) and 0.0 <= s <= 1.0):
        return f"latent_anchor.strength must be a number in 0..1 ({s!r})"
    lo, hi = latent_anchor_ramp_range(frames, overlap_frames)
    r = settings.get("ramp_end_frame")
    if _not_int(r) or not lo <= r <= hi:
        return (
            f"latent_anchor.ramp_end_frame must be an integer in {lo}..{hi} ({r!r}; the upper end is F - "
            f"{overlap_frames}, F = {latent_anchor_ramp_basis(frames)} frames, the shortest clip from clips[1] on)"
        )
    f1 = frames[0]
    start, end = settings.get("anchor_start_frame"), settings.get("anchor_end_frame")
    if _not_int(start) or _not_int(end):
        return f"latent_anchor.anchor_start_frame / anchor_end_frame must be integers ({start!r}, {end!r})"
    step, least = LATENT_ANCHOR_WINDOW_STEP, LATENT_ANCHOR_WINDOW_MIN_FRAMES
    if f1 < LATENT_ANCHOR_WINDOW_FIXED_BELOW:
        if (start, end) != (1, f1):
            return (
                f"latent_anchor: clips[0] has {f1} frames (under {LATENT_ANCHOR_WINDOW_FIXED_BELOW}), so the anchor "
                f"window must be all of it, 1..{f1} (got {start}..{end})"
            )
    else:
        if not (1 <= start <= f1 and (start - 1) % step == 0):
            return (
                f"latent_anchor.anchor_start_frame must be {step}m+1 (1, {step + 1}, {2 * step + 1}, ...) "
                f"inside clips[0]'s {f1} frames ({start})"
            )
        if not (1 <= end <= f1 and (end % step == 0 or end == f1)):
            return (
                f"latent_anchor.anchor_end_frame must be a multiple of {step} or clips[0]'s last frame "
                f"{f1} ({end})"
            )
        if end - start + 1 < least:
            return (
                f"latent_anchor: the anchor window {start}..{end} is {end - start + 1} frames, "
                f"at least {least} are needed"
            )
        if source_context_frames is not None and end <= source_context_frames:
            return (
                f"latent_anchor.anchor_end_frame must be past the input video's {source_context_frames} "
                f"context frames ({end})"
            )
    for name, top in (("cap_contrast_pct", LATENT_ANCHOR_MAX_CAP_CONTRAST_PCT),
                      ("cap_color_pct", LATENT_ANCHOR_MAX_CAP_COLOR_PCT)):
        v = settings.get(name)
        if _not_int(v) or not 0 <= v <= top:
            return f"latent_anchor.{name} must be an integer in 0..{top} ({v!r})"
    return None


def latent_anchor_applies(settings) -> bool:
    """False when the correction is the identity: strength 0, or both caps 0 %
    (the request is still honoured and recorded with ``applied: false``)."""
    return float(settings["strength"]) > 0.0 and (
        int(settings["cap_contrast_pct"]) > 0 or int(settings["cap_color_pct"]) > 0
    )


@dataclass(frozen=True)
class LatentAnchorGeometry:
    """The settings in video latents (:func:`latent_anchor_geometry`)."""

    ramp_latents: int                 # N: the ramp's latents past the fixed head (0 = no ramp)
    anchor_latents: tuple[int, int]   # clips[0]'s anchor window, inclusive


def latent_anchor_geometry(
    settings, *, overlap_frames: int = H3_CHAIN_OVERLAP_FRAMES, source_context_frames: int | None = None,
) -> LatentAnchorGeometry:
    """``N = latent(ramp_end_frame - 1) - k`` (k = the seams' ``overlap_frames`` in
    latents) and the window's latents ``[latent(start - 1), latent(end - 1)]``
    (inclusive) for valid, resolved ``settings`` (at an overlap of 22, 23 gives
    N = 0 and 70 gives 14; the default window of a 243-frame clip 0 is ``[0, 71]``).

    ``source_context_frames`` (V2V, None without an input video;
    Docs/MINIMAX_H3_DESIGN.md 裁定 120): clip 0's first latents are the input
    video's C encoded frames, not the DiT's, so the window starts past them:
    ``[max(first, latents(C)), last]`` (at C = 22 the default 243-frame window
    is ``[7, 71]``). It is never empty: :func:`latent_anchor_violation` refuses
    a window that ends within the C frames. N is unchanged."""
    ramp = int(settings["ramp_end_frame"])
    n = h3_latent_of_frame(ramp - 1) - _latent_frames(overlap_frames)
    if n < 0:
        raise ValueError(f"latent_anchor.ramp_end_frame {ramp} is before the first new frame")
    first = h3_latent_of_frame(int(settings["anchor_start_frame"]) - 1)
    last = h3_latent_of_frame(int(settings["anchor_end_frame"]) - 1)
    if source_context_frames is not None:
        first = max(first, _latent_frames(source_context_frames))
    return LatentAnchorGeometry(ramp_latents=n, anchor_latents=(first, last))
