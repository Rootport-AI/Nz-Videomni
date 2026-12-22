"""h3_client_math: the MiniMax H3 arithmetic the Gradio UI and the MCP server share.

The tables copy the operation panel's test expectations as of b485f614, before
their cleanup of 2026-12-22 (``webui/src/`` =
``AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/webui/src/``):

* ``modes/single/audioFit.test.ts`` -- the single-generate A2V fit;
* ``modes/chained/chainUtils.test.ts`` (``clipStartFrames``) and
  ``modes/chained/h3ChainAudio.test.ts`` -- the clip starts and the hand-put
  audio check;
* ``shell/h3SequenceRows.test.ts`` -- the sequence rows and the comfort marker.

The clip starts are also swept against the server's own layout
(``h3_chain_math.compute_h3_chain_layout``: ``[0] + seam_start_frames``).
Pure arithmetic: no client, no server, no worker.
"""

from __future__ import annotations

import itertools
import math
import random

import pytest

from h3_chain_math import H3_CHAIN_MAX_CLIPS, H3_CHAIN_OVERLAP_FRAMES, compute_h3_chain_layout
from h3_client_math import (
    H3Reference,
    H3SequenceRows,
    audio_covers_frames,
    clip_start_frames,
    h3_comfort_frames,
    h3_sequence_rows,
    suggest_frames_for_single_audio,
)

#: MiniMax H3's served grid (17n+5, 22..481) -- audioFit.test.ts's H3_GRID.
H3_GRID = {"step": 17, "offset": 5, "min": 22, "max": 481}
#: Every 17n+5 count the API admits, and the floor of a clip after the first (39).
GRID_VALUES = list(range(22, 482, 17))
LATER_VALUES = [f for f in GRID_VALUES if f >= 39]


# --------------------------------------------------------------------------- #
# Single-generate A2V (modes/single/audioFit.test.ts)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("seconds", "fps", "expected"),
    [
        pytest.param(3.886, 24, 90, id="3.886s-93-frames-worth-to-90"),
        pytest.param(3.75, 24, 90, id="exact-grid-fit-kept"),
        pytest.param(0.5, 24, 22, id="shorter-than-min-gives-min"),
        pytest.param(60, 24, 481, id="longer-than-max-is-capped"),
    ],
)
def test_suggest_frames_for_single_audio(seconds, fps, expected):
    assert suggest_frames_for_single_audio(seconds, fps, H3_GRID) == expected


def test_suggestion_passes_the_check_unless_below_the_minimum():
    # audioFit.test.ts: `for (let sec = 1; sec <= 20; sec += 0.137)` -- the same float steps.
    sec = 1.0
    while sec <= 20:
        frames = suggest_frames_for_single_audio(sec, 24, H3_GRID)
        assert audio_covers_frames(sec, frames, 24), f"sec={sec}"
        sec += 0.137
    assert not audio_covers_frames(0.5, suggest_frames_for_single_audio(0.5, 24, H3_GRID), 24)


def test_suggestion_without_a_ceiling_is_an_int():
    # The batch's uncapped count (useBatchForm.ts's rawFramesFor: max = +Infinity):
    # 60 s at 24 fps = 1,440 frames' worth -> 17 * 84 + 5 = 1,433.
    frames = suggest_frames_for_single_audio(60, 24, {**H3_GRID, "max": math.inf})
    assert frames == 1433
    assert isinstance(frames, int)


@pytest.mark.parametrize(
    ("seconds", "num_frames", "fps", "expected"),
    [
        # audioFit.test.ts
        pytest.param(3.75, 90, 24, True, id="exactly-as-long"),
        pytest.param(3.74, 90, 24, False, id="a-hair-short"),
        pytest.param(4, 90, 24, True, id="longer"),
        # h3ChainAudio.test.ts clipA2vTooShort "hand" / h3ChainAudio reasons (a 5 s audio put in by hand)
        pytest.param(5, 226, 24, False, id="hand-5s-226-too-short"),
        pytest.param(5, 120, 24, True, id="hand-5s-120-covers"),
        pytest.param(5, 90, 24, True, id="hand-5s-90-covers"),
    ],
)
def test_audio_covers_frames(seconds, num_frames, fps, expected):
    assert audio_covers_frames(seconds, num_frames, fps) is expected


# --------------------------------------------------------------------------- #
# Clip starts (modes/chained/chainUtils.test.ts, h3ChainAudio.test.ts, the server's layout)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("lengths", "overlap", "starts"),
    [
        # chainUtils.test.ts's fixed-overlap table (clipStartFrames)
        pytest.param([124, 124, 124], 22, [0, 102, 204], id="C0-C3"),
        pytest.param([124, 124, 124], 5, [0, 119, 238], id="C4"),
        pytest.param([124, 124, 124], 39, [0, 85, 170], id="C5"),
        pytest.param([22, 39, 39], 22, [0, 0, 17], id="22+39+39"),
        pytest.param([141, 124], 22, [0, 119], id="141+124"),
        pytest.param([124, 141], 22, [0, 102], id="124+141"),
        pytest.param([141, 107], 22, [0, 119], id="141+107"),
        pytest.param([141], 22, [0], id="single-clip"),
        pytest.param([], 22, [], id="no-clips"),
        # h3ChainAudio.test.ts: clip 2 of [226, 226] starts at 204, clip 3 at 408
        pytest.param([226, 226], 22, [0, 204], id="h3ChainAudio-start-204"),
        pytest.param([226, 226, 226], 22, [0, 204, 408], id="h3ChainAudio-start-408"),
    ],
)
def test_clip_start_frames_table(lengths, overlap, starts):
    assert clip_start_frames(lengths, overlap) == starts


@pytest.mark.parametrize(
    ("lengths", "audio_frames", "unused_frames"),
    [
        # h3ChainAudio.test.ts planH3AudioDistribution: the plan's clips and its
        # unusedFrames -- the last clip ends where the unused audio begins.
        pytest.param([226, 226], 430, 0, id="already-fits-430"),
        pytest.param([226, 226], 431, 1, id="already-fits-431"),
        pytest.param([226, 226, 226, 107], 720, 1, id="extended-720"),
        pytest.param([226] * 24, 7200, 7200 - (430 + 22 * 204), id="capped-at-24-clips"),
    ],
)
def test_clip_start_frames_end_where_the_distribution_plan_says(lengths, audio_frames, unused_frames):
    starts = clip_start_frames(lengths, 22)
    assert starts[-1] + lengths[-1] == audio_frames - unused_frames


@pytest.mark.parametrize(
    ("lengths", "overlap", "starts"),
    [
        pytest.param([100, 50], 22, [0, 78], id="off-grid"),
        pytest.param([22, 22, 22], 22, [0, 0, 0], id="later-clips-too-short"),
        pytest.param([10, 5], 22, [0, -12], id="shorter-than-the-overlap"),
        pytest.param([39] * 25, 22, [17 * i for i in range(25)], id="25-clips"),
    ],
)
def test_clip_start_frames_computes_an_invalid_list_through(lengths, overlap, starts):
    # The server refuses these (422); the client only computes.
    assert clip_start_frames(lengths, overlap) == starts


def _server_starts(lengths, *, source_video=False):
    return [0] + compute_h3_chain_layout(lengths, source_video=source_video).seam_start_frames


def test_clip_start_frames_match_the_server_two_and_three_clips():
    for first in GRID_VALUES:
        for second in LATER_VALUES:
            lengths = [first, second]
            assert clip_start_frames(lengths, H3_CHAIN_OVERLAP_FRAMES) == _server_starts(lengths), lengths
            for third in LATER_VALUES:
                lengths = [first, second, third]
                assert clip_start_frames(lengths, H3_CHAIN_OVERLAP_FRAMES) == _server_starts(lengths), lengths


def test_clip_start_frames_match_the_server_longer_chains():
    rng = random.Random(20261217)
    for n_clips in range(4, H3_CHAIN_MAX_CLIPS + 1):
        for _ in range(40):
            lengths = [rng.choice(GRID_VALUES)] + [rng.choice(LATER_VALUES) for _ in range(n_clips - 1)]
            assert clip_start_frames(lengths, H3_CHAIN_OVERLAP_FRAMES) == _server_starts(lengths), lengths


def test_clip_start_frames_match_the_server_with_a_source_video():
    # With an input video the layout's starts are those of the same clips without it.
    for lengths in itertools.chain(([f] for f in LATER_VALUES), itertools.product(LATER_VALUES, LATER_VALUES)):
        lengths = list(lengths)
        assert clip_start_frames(lengths, H3_CHAIN_OVERLAP_FRAMES) == _server_starts(lengths, source_video=True)


# --------------------------------------------------------------------------- #
# Sequence rows and the comfort marker (shell/h3SequenceRows.test.ts)
# --------------------------------------------------------------------------- #

#: The served line (``single_rows_budget``): r1080_362's measured S.
BUDGET = 219516
MIN_FRAMES = 22
MAX_FRAMES = 481


def video(seconds):
    return H3Reference("video", seconds)


def audio(seconds):
    return H3Reference("audio", seconds)


IMAGE = H3Reference("image", None)
NINE_IMAGES = [IMAGE] * 9


def rows(width, height, keyframes, references, frames):
    return h3_sequence_rows(width, height, frames, keyframe_count=keyframes, references=references)


def comfort(width, height, keyframes=0, references=(), *, budget=BUDGET, min_frames=MIN_FRAMES, max_frames=MAX_FRAMES):
    return h3_comfort_frames(
        width,
        height,
        budget=budget,
        min_frames=min_frames,
        max_frames=max_frames,
        keyframe_count=keyframes,
        references=references,
    )


@pytest.mark.parametrize(
    ("width", "height", "keyframes", "references", "frames", "expected"),
    [
        # (video, cond, audio, ref, text, total)
        pytest.param(1920, 1088, 1, [], 345, (208080, 2040, 1150, 0, 2048, 213318), id="s1080_345"),
        pytest.param(2560, 1472, 1, [], 192, (209760, 3680, 640, 0, 3688, 217768), id="s1440_192"),
        pytest.param(1280, 768, 1, [], 481, (136320, 960, 1604, 0, 968, 139852), id="s720_481"),
        pytest.param(1920, 1088, 0, [], 362, (218280, 0, 1206, 0, 0, 219486), id="r1080_362"),
        pytest.param(1280, 768, 0, [video(14.375)], 345, (97920, 0, 1150, 102816, 15261, 217147), id="v720_345_15s"),
        pytest.param(1280, 768, 0, [video(14.375)], 379, (107520, 0, 1264, 102816, 15261, 226861), id="v720_379_15s"),
        pytest.param(1920, 1088, 0, NINE_IMAGES, 243, (146880, 0, 810, 18360, 18432, 184482), id="i1080_243_p9"),
    ],
)
def test_h3_sequence_rows_measured_vectors(width, height, keyframes, references, frames, expected):
    assert rows(width, height, keyframes, references, frames) == H3SequenceRows(*expected)


def test_h3_sequence_rows_measured_totals():
    # "+30" is the calibration prompt's 30 tokens, which the module does not count.
    assert rows(1920, 1088, 0, [], 362).total + 30 == BUDGET
    v345 = rows(1280, 768, 0, [video(14.375)], 345)
    assert v345.total - v345.text == 217167 - 15281
    assert v345.text >= 15251
    v379 = rows(1280, 768, 0, [video(14.375)], 379)
    assert v379.total - v379.text == 226881 - 15281


@pytest.mark.parametrize(
    ("width", "height", "keyframes", "references", "frames", "field", "expected"),
    [
        pytest.param(1280, 768, 0, [video(15)], 379, "ref", 107856, id="15s-video-at-379-ref"),
        pytest.param(1280, 768, 0, [video(15)], 379, "text", 16278, id="15s-video-at-379-text"),
        pytest.param(1920, 1088, 1, [IMAGE], 345, "text", 2048, id="keyframe-text-dropped-with-image"),
        pytest.param(1920, 1088, 1, [audio(5)], 345, "text", 6, id="keyframe-text-dropped-with-audio"),
        pytest.param(1920, 1088, 3, [], 345, "cond", 3 * 2040, id="three-keyframes-cond"),
        pytest.param(1920, 1088, 3, [], 345, "text", 2 * (2040 + 8), id="at-most-two-keyframes-in-text"),
        pytest.param(1280, 768, 0, [audio(15)], 345, "ref", 1200, id="audio-15s-ref"),
        pytest.param(1280, 768, 0, [audio(15)], 345, "text", 6, id="audio-15s-text"),
        pytest.param(1280, 768, 0, [audio(None)], 345, "ref", 1200, id="audio-unknown-ref"),
        pytest.param(1280, 768, 0, [audio(None)], 345, "text", 6, id="audio-unknown-text"),
        pytest.param(1280, 768, 0, [audio(20)], 345, "ref", 1200, id="audio-20s-ref"),
        pytest.param(1280, 768, 0, [audio(20)], 345, "text", 6, id="audio-20s-text"),
        pytest.param(1280, 768, 0, [audio(2.5)], 345, "ref", 200, id="audio-2.5s-ref"),
    ],
)
def test_h3_sequence_rows_counting_rules(width, height, keyframes, references, frames, field, expected):
    assert getattr(rows(width, height, keyframes, references, frames), field) == expected


def test_h3_sequence_rows_unknown_video_counts_as_15s():
    assert rows(1280, 768, 0, [video(None)], 379) == rows(1280, 768, 0, [video(15)], 379)


@pytest.mark.parametrize(
    ("width", "height", "frames"),
    [
        pytest.param(1920, 1088, 344, id="off-grid-344"),
        pytest.param(1920, 1088, 361, id="off-grid-361"),
        pytest.param(0, 1088, 345, id="zero-width"),
        pytest.param(1920, 0, 345, id="zero-height"),
    ],
)
def test_h3_sequence_rows_none_off_the_grid_and_below_one_cell(width, height, frames):
    assert rows(width, height, 0, [], frames) is None


@pytest.mark.parametrize(
    ("width", "height", "keyframes", "references", "max_frames", "budget", "expected"),
    [
        pytest.param(1920, 1088, 1, [], MAX_FRAMES, BUDGET, 345, id="1080-K1-345"),
        pytest.param(2560, 1472, 1, [], MAX_FRAMES, BUDGET, 192, id="1440-K1-192"),
        pytest.param(1280, 768, 1, [], MAX_FRAMES, BUDGET, 481, id="720-K1-ceiling"),
        pytest.param(1280, 768, 0, [], MAX_FRAMES, BUDGET, 481, id="720-K0-ceiling"),
        pytest.param(1280, 768, 0, [video(15)], MAX_FRAMES, BUDGET, 345, id="720-15s-video-345"),
        pytest.param(1920, 1088, 0, [], MAX_FRAMES, BUDGET, 362, id="1080-K0-362"),
        pytest.param(1920, 1088, 0, NINE_IMAGES, MAX_FRAMES, BUDGET, 294, id="1080-nine-pictures-294"),
        pytest.param(1920, 1088, 0, NINE_IMAGES, 294, BUDGET, 294, id="starts-from-max-frames"),
        pytest.param(1920, 1088, 0, [], MAX_FRAMES, 1, 22, id="nothing-fits-gives-the-floor"),
        pytest.param(0, 1088, 0, [], MAX_FRAMES, BUDGET, None, id="below-one-cell"),
    ],
)
def test_h3_comfort_frames(width, height, keyframes, references, max_frames, budget, expected):
    assert comfort(width, height, keyframes, references, budget=budget, max_frames=max_frames) == expected


@pytest.mark.parametrize(
    ("width", "height", "keyframes", "references", "frames", "total"),
    [
        pytest.param(1920, 1088, 1, [], 362, 223574, id="1080-K1-362-over"),
        pytest.param(2560, 1472, 1, [], 209, 236224, id="1440-K1-209-over"),
        pytest.param(1280, 768, 0, [video(15)], 362, 228060, id="720-15s-video-362-over"),
    ],
)
def test_h3_comfort_frames_next_step_up_is_over_the_line(width, height, keyframes, references, frames, total):
    assert rows(width, height, keyframes, references, frames).total == total


def test_h3_comfort_frames_defaults_are_no_conditioning():
    # H3_NO_CONDITIONING: no keyframes and no Reference cards.
    assert h3_comfort_frames(1920, 1088, budget=BUDGET, min_frames=MIN_FRAMES, max_frames=MAX_FRAMES) == 362


@pytest.mark.parametrize(("width", "height"), [(1280, 768), (1920, 1088), (2560, 1472)])
@pytest.mark.parametrize("added", [IMAGE, video(5), video(15), audio(10)], ids=["image", "video5", "video15", "audio10"])
def test_h3_comfort_frames_never_rise_when_a_card_is_added(width, height, added):
    # K=0: with a keyframe, the first card also drops the keyframes' text rows.
    base = comfort(width, height)
    with_one = comfort(width, height, 0, [added])
    with_two = comfort(width, height, 0, [added, added])
    assert with_one <= base
    assert with_two <= with_one
