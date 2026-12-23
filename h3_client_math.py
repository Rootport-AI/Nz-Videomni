"""MiniMax H3 arithmetic shared by the Gradio UI and the MCP server -- pure, torch-free.

The client-side counterparts of the operation panel's H3 helpers, ported so
``gradio_ui`` and ``mcp_server`` compute the same frame counts, clip starts and
comfort markers as the panel:

* the single-generate A2V fit (``suggest_frames_for_single_audio``,
  ``audio_covers_frames``);
* where each clip of a chain starts on the timeline
  (``clip_start_frames``, the ``S_i`` a distributed long audio is offset by);
* the DiT sequence rows and the comfort marker (``h3_sequence_rows``,
  ``h3_comfort_frames``).

The canonical descriptions of the numbers are the TypeScript sources each
function names and, for the chain, ``h3_chain_math.compute_h3_chain_layout``;
``tests/test_h3_client_math.py`` pins this module to expectations copied from
the panel's tests and to the server's layout. Imports: the standard library only
(``h3_chain_math`` is allowed), so neither client pulls in ``gradio`` or the
server through it. Nothing here refuses a request: an invalid input is
computed through or answered with ``None``, and the server's 422 decides.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from typing import Literal, NamedTuple

# --------------------------------------------------------------------------- #
# Single-generate A2V (webui/src/modes/single/audioFit.ts)
# --------------------------------------------------------------------------- #

#: Absorbs float noise in ``seconds * fps`` (e.g. ``0.29 * 100 = 28.999...``);
#: shared by both functions so a suggested count always passes the check.
_FRAME_EPSILON = 1e-6


def suggest_frames_for_single_audio(seconds: float, fps: float, grid: Mapping[str, float]) -> int:
    """The largest grid count within ``[grid["min"], grid["max"]]`` that ``seconds`` of audio cover.

    Port of ``webui/src/modes/single/audioFit.ts``'s ``suggestFramesForSingleAudio``.
    ``grid`` has the keys of the served ``constraints.num_frames``
    (``step``, ``offset``, ``min``, ``max``); ``grid["max"]`` may be
    ``math.inf`` (the batch's uncapped count). Audio shorter than the minimum
    gives the minimum, which :func:`audio_covers_frames` then flags.
    """
    covered = min(math.floor(seconds * fps + _FRAME_EPSILON), grid["max"])
    n = math.floor((covered - grid["offset"]) / grid["step"])
    return max(grid["min"], n * grid["step"] + grid["offset"])


def audio_covers_frames(seconds: float, num_frames: int, fps: float) -> bool:
    """Whether ``seconds`` of audio cover ``num_frames`` at ``fps`` (``num_frames / fps <= seconds``).

    Port of ``webui/src/modes/single/audioFit.ts``'s ``singleAudioPrecheck``.
    """
    return num_frames <= seconds * fps + _FRAME_EPSILON


# --------------------------------------------------------------------------- #
# Chain (webui/src/modes/chained/chainUtils.ts)
# --------------------------------------------------------------------------- #


def clip_start_frames(clip_frames: Sequence[int], overlap: int) -> list[int]:
    """Each clip's first frame on the timeline: ``S_0 = 0``, ``S_i = S_(i-1) + F_(i-1) - overlap``.

    Port of ``webui/src/modes/chained/chainUtils.ts``'s ``clipStartFrames``
    (``[0] + h3_chain_math.compute_h3_chain_layout(...).seam_start_frames``).
    ``overlap`` is the chain's ``overlap_pixel_frames`` (when not chosen, the
    served ``constraints.chain.overlap_frames``). One entry per clip; an invalid
    list is computed through, not refused.
    """
    starts: list[int] = []
    start = 0
    for frames in clip_frames:
        starts.append(start)
        start += frames - overlap
    return starts


# --------------------------------------------------------------------------- #
# Sequence rows and the comfort marker (webui/src/shell/h3SequenceRows.ts)
# --------------------------------------------------------------------------- #

#: Pixels per latent cell on each axis.
_CELL = 32
#: The ``num_frames`` grid 17n+5 (the served ``constraints.num_frames``).
_CLIP = 17
_OFFSET = 5
#: H3's fixed frame rate, and the generated audio's latents per second.
_FPS = 24
_AUDIO_LATENTS_PER_SEC = 40
#: Text-encoder rows a picture adds beyond its cell count.
_IMAGE_TEXT_EXTRA = 8
#: DiT rows per latent frame of a reference video (exact for a 16:9 clip).
_REF_VIDEO_ROWS_PER_LATENT = 1008
#: The longest reference video the server reads, in frames.
_REF_VIDEO_MAX_FRAMES = 362
#: The longest reference clip in seconds; also the length assumed when unknown.
_REF_CLIP_MAX_SEC = 15
#: A reference video goes to the text encoder one frame in this many.
_REF_TE_FRAME_STRIDE = 12
#: Text-encoder rows of a reference's label (an upper bound).
_REF_LABEL_TOKENS = 6
#: Text-encoder rows per encoded frame pair of a reference video beyond its image rows.
_REF_VIDEO_PAIR_TEXT_EXTRA = 9


class H3Reference(NamedTuple):
    """One Reference card that rides the generation (``H3SequenceReference``)."""

    kind: Literal["image", "video", "audio"]
    #: Seconds actually used; ``None`` for an image, or when unknown (counted as 15).
    seconds: float | None = None


class H3SequenceRows(NamedTuple):
    """S broken into its parts (rows); ``text`` leaves out the prompt's own tokens."""

    video: int
    cond: int
    audio: int
    ref: int
    text: int
    total: int


def _js_round(x: float) -> int:
    """JavaScript's ``Math.round`` (a half rounds up, toward +inf; Python's ``round`` rounds to even)."""
    whole = math.floor(x)
    return whole + 1 if x - whole >= 0.5 else whole


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _latent_frames(frames: int) -> int:
    return (frames - _OFFSET) // _CLIP * 5 + 2


def _floor_to_grid(frames: float) -> int:
    if frames <= _OFFSET:
        return _OFFSET
    return _OFFSET + math.floor((frames - _OFFSET) / _CLIP) * _CLIP


def _ceil_to_grid(frames: float) -> int:
    if frames <= _OFFSET:
        return _OFFSET
    return _OFFSET + math.ceil((frames - _OFFSET) / _CLIP) * _CLIP


def _frames_for_seconds(seconds: float) -> int:
    return _ceil_to_grid(_js_round(seconds * _FPS))


def _cell_count(width: float, height: float) -> int:
    """Latent cells of the size (0 for a size that is not a finite number)."""
    try:
        w, h = float(width), float(height)
    except (TypeError, ValueError):
        return 0
    if not (math.isfinite(w) and math.isfinite(h)):
        return 0
    return math.floor(w / _CELL) * math.floor(h / _CELL)


def h3_sequence_rows(
    width: float,
    height: float,
    num_frames: int,
    *,
    keyframe_count: int = 0,
    references: Iterable[H3Reference] = (),
) -> H3SequenceRows | None:
    """S for the composition at ``num_frames``; ``None`` off the 17n+5 grid or below one cell.

    Port of ``webui/src/shell/h3SequenceRows.ts``'s ``h3SequenceRows``
    (``keyframe_count=0, references=()`` is its ``H3_NO_CONDITIONING``).
    """
    if isinstance(num_frames, bool) or not isinstance(num_frames, (int, float)):
        return None
    if not float(num_frames).is_integer():
        return None
    frames = int(num_frames)
    if frames < _OFFSET or (frames - _OFFSET) % _CLIP:
        return None
    cells = _cell_count(width, height)
    if cells < 1:
        return None
    references = list(references)

    video = _latent_frames(frames) * cells
    cond = keyframe_count * cells
    audio = 2 * round(Fraction(frames * _AUDIO_LATENTS_PER_SEC, _FPS))  # never a tie (.0 / .333 / .667)

    ref = 0
    text = min(keyframe_count, 2) * (cells + _IMAGE_TEXT_EXTRA) if not references else 0
    for reference in references:
        seconds = _REF_CLIP_MAX_SEC if reference.seconds is None else reference.seconds
        if reference.kind == "image":
            ref += cells
            text += cells + _IMAGE_TEXT_EXTRA
        elif reference.kind == "video":
            ref_frames = _floor_to_grid(min(frames, _frames_for_seconds(seconds), _REF_VIDEO_MAX_FRAMES))
            ref += _latent_frames(ref_frames) * _REF_VIDEO_ROWS_PER_LATENT
            pairs = _ceil_div(_ceil_div(ref_frames, _REF_TE_FRAME_STRIDE), 2)
            text += _REF_LABEL_TOKENS + pairs * (_REF_VIDEO_ROWS_PER_LATENT + _REF_VIDEO_PAIR_TEXT_EXTRA)
        else:
            ref += 2 * math.ceil(min(seconds, _REF_CLIP_MAX_SEC) * _AUDIO_LATENTS_PER_SEC)
            text += _REF_LABEL_TOKENS

    return H3SequenceRows(video, cond, audio, ref, text, video + cond + audio + ref + text)


def h3_comfort_frames(
    width: float,
    height: float,
    *,
    budget: float,
    min_frames: float,
    max_frames: float,
    keyframe_count: int = 0,
    references: Iterable[H3Reference] = (),
) -> int | None:
    """The comfort marker: the largest 17n+5 count in ``[min_frames, max_frames]`` whose S fits ``budget``.

    Port of ``webui/src/shell/h3SequenceRows.ts``'s ``h3ComfortFrames``.
    ``budget`` is the served line (``single_rows_budget``). When nothing fits,
    the smallest grid value not below ``min_frames``; ``None`` below one cell.
    """
    references = list(references)
    floor = _ceil_to_grid(min_frames)
    if h3_sequence_rows(width, height, floor, keyframe_count=keyframe_count, references=references) is None:
        return None
    frames = _floor_to_grid(max_frames)
    while frames >= floor:
        rows = h3_sequence_rows(width, height, frames, keyframe_count=keyframe_count, references=references)
        if rows is not None and rows.total <= budget:
            return frames
        frames -= _CLIP
    return floor
