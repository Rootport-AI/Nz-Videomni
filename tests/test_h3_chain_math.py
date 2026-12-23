"""h3_chain_math: the MiniMax H3 chain's geometry (台帳 §1-106, Docs/MINIMAX_H3_DESIGN.md 裁定 84).

torch-free: runs in the app venv (``pytest tests/test_h3_chain_math.py``) and in
``.venv-engine-h3`` through ``scripts/run_h3_pytest.py``. The expected values
are VERIFICATION_LOG §183.8 (the measured chain) and hand-computed rows; the
sweeps port the measurement script's self-check 1-2
(Docs/Outputs-archive/h3-chain-2026-10-29/c_chain.py ``selfcheck``) to the
product's overlaps and to clips of different lengths.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

import h3_chain_math as M
from h3_chain_math import compute_h3_chain_layout

GRID = list(range(22, 482, 17))   # every 17n+5 count the API admits (22..481)


def _latent_frames(f: int) -> int:
    return (f - 5) // 17 * 5 + 2


def _round53(n: int) -> int:
    return round(Fraction(5 * n, 3))


# --------------------------------------------------------------------------- #
# expected values
# --------------------------------------------------------------------------- #

#: (clip frames, S, J, ka, F_total, T'_total, concatenated A, round(F_total*5/3), excess, signed shift)
EXPECTED = [
    # VERIFICATION_LOG §183.8, conditions C0-C3 (overlap 22, 124 x 3)
    ([124, 124, 124], [102, 204], [124, 226], [37, 37], 328, 97, 547, 547, 0, [0.0, 0.0]),
    # the shortest chain: clip 1 = 22 (all of it is the next clip's head), then 39s
    ([22, 39, 39], [0, 17], [22, 39], [37, 37], 56, 17, 93, 93, 0, [0.0, -1 / 3]),
    # the audio ends one latent SHORT of round(F_total*5/3) (excess -1)
    ([141, 107], [119], [141], [37], 226, 67, 376, 377, -1, [-1 / 3]),
]


@pytest.mark.parametrize("frames, S, J, ka, f_total, t_total, a_cat, a_exp, excess, shift", EXPECTED)
def test_expected_rows(frames, S, J, ka, f_total, t_total, a_cat, a_exp, excess, shift):
    lay = compute_h3_chain_layout(frames)
    assert lay.clip_frames == frames
    assert lay.clip_latent_frames == [_latent_frames(f) for f in frames]
    assert lay.clip_audio_latents == [_round53(f) for f in frames]
    assert (lay.overlap_frames, lay.overlap_latents, lay.overlap_strength) == (22, 7, 1.0)
    assert lay.seam_start_frames == S and lay.seam_new_frames == J and lay.audio_overlap_latents == ka
    assert (lay.total_frames, lay.total_latent_frames) == (f_total, t_total)
    assert (lay.total_audio_latents, lay.audio_latents_expected, lay.audio_latent_excess) == (a_cat, a_exp, excess)
    assert all(abs(x - y) < 1e-12 for x, y in zip(lay.audio_head_shift_latents, shift, strict=True))
    assert lay.audio_place_error_latents == [abs(x) for x in lay.audio_head_shift_latents]
    assert lay.audio_drift_flags == [False] + [x != 0.0 for x in shift]
    assert lay.segment_seam_junctions == [j - 1 for j in J]


def test_constants():
    assert M.H3_CHAIN_OVERLAP_FRAMES == 22 and M.H3_CHAIN_OVERLAP_LATENTS == 7
    assert M.H3_CHAIN_OVERLAP_STRENGTH == 1.0
    assert M.H3_CHAIN_OVERLAP_CHOICES == (5, 22, 39)
    assert M.H3_CHAIN_CONTEXT_FRAMES == 22 and M.H3_CHAIN_CONTEXT_CHOICES == (22, 39, 56, 73)
    assert (M.H3_CHAIN_MIN_CLIPS, M.H3_CHAIN_MAX_CLIPS) == (2, 24)
    assert M.H3_CHAIN_MAX_TOTAL_FRAMES == 11544


def test_total_cap_is_the_ltx_chain_cap():
    models = pytest.importorskip("api.models")
    assert M.H3_CHAIN_MAX_TOTAL_FRAMES == models.MAX_CHAIN_TOTAL_PIXEL_FRAMES


def test_audio_rounding_is_the_engine_constants():
    constants = pytest.importorskip("engine_h3.constants")
    assert all(M._audio_latents(n) == constants.audio_latents(n) for n in range(0, 3000))
    assert all(M._latent_frames(f) == constants.latent_frames(f) for f in range(5, 3000, 17))
    assert M.H3_CHAIN_OVERLAP_LATENTS == constants.latent_frames(22)


def test_to_dict_carries_the_ltx_metadata_keys():
    lay = compute_h3_chain_layout([22, 39, 39])
    d = lay.to_dict()
    assert d["total_px"] == 56
    assert d["segment_seam_junctions"] == [21, 38]
    assert d["all_junctions"] == [20, 21, 22, 37, 38, 39]
    assert d["tile_seam_junctions"] == [] and d["n_tiles"] == 0
    assert d["overlap_frames"] == 22 and d["overlap_strength"] == 1.0
    assert d["audio_drift_flags"] == [False, False, True]
    assert d["audio_latent_excess"] == 0
    assert set(d) >= {
        "clip_frames", "clip_latent_frames", "clip_audio_latents", "overlap_latents", "seam_start_frames",
        "seam_new_frames", "audio_overlap_latents", "total_latent_frames", "total_audio_latents",
        "audio_latents_expected", "audio_place_error_latents", "audio_head_shift_latents",
    }
    import json

    assert json.loads(json.dumps(d)) == d     # JSON-safe as it is


def test_all_junctions_stay_inside_the_timeline():
    # The last junction's +1 neighbour may not reach the last frame (chain_math's rule).
    lay = compute_h3_chain_layout([124, 39])
    assert lay.total_frames == 141 and lay.segment_seam_junctions == [123]
    assert lay.all_junctions == [122, 123, 124]
    assert all(0 <= j < lay.total_frames - 1 for j in lay.all_junctions)


#: Overlap O -> (k, S, ka, F_total, T'_total, concatenated A, excess) of 124 x 3, then the least
#: clips[0] without a source and the least later clip.
BY_OVERLAP = {
    5: (2, [119, 238], [9, 8], 362, 107, 604, 1, 22, 22),
    22: (7, [102, 204], [37, 37], 328, 97, 547, 0, 22, 39),
    39: (12, [85, 170], [65, 66], 294, 87, 490, 0, 39, 56),
}
#: Context C -> (its video latents, its audio latents, the least clips[0] with a source).
BY_CONTEXT = {22: (7, 37, 39), 39: (12, 65, 56), 56: (17, 93, 73), 73: (22, 122, 90)}


@pytest.mark.parametrize("context", BY_CONTEXT)
@pytest.mark.parametrize("overlap", BY_OVERLAP)
def test_overlap_and_context_combinations(overlap, context):
    k, starts, ka, total, t_total, a_cat, excess, first_least, next_least = BY_OVERLAP[overlap]
    n_ctx_v, n_ctx_a, source_least = BY_CONTEXT[context]
    kw = {"overlap_frames": overlap, "source_context_frames": context}
    plain = compute_h3_chain_layout([124] * 3, overlap_frames=overlap)
    v2v = compute_h3_chain_layout([124] * 3, source_video=True, **kw)
    d = v2v.to_dict()
    # The context touches the v2v block only; the overlap everything else.
    assert d.pop("v2v") == {"source_context_px": context, "n_ctx_v": n_ctx_v, "n_ctx_a": n_ctx_a, "trim_px": context,
                            "v2v_context_junction_px": context - 1, "new_frames_px": total - context}
    assert d == plain.to_dict()
    assert (plain.overlap_frames, plain.overlap_latents, plain.seam_start_frames, plain.audio_overlap_latents) == (
        overlap, k, starts, ka)
    assert plain.seam_new_frames == [s + overlap for s in starts]
    assert (plain.total_frames, plain.total_latent_frames, plain.total_audio_latents, plain.audio_latent_excess) == (
        total, t_total, a_cat, excess)
    # The least lengths: accepted, and one grid step less is refused by that clip's name.
    for source, first in ((False, first_least), (True, source_least)):
        compute_h3_chain_layout([first, next_least], source_video=source, **kw)
        with pytest.raises(ValueError, match=rf"^clips\[0\]: num_frames must be at least {first}\b"):
            compute_h3_chain_layout([first - 17, next_least], source_video=source, **kw)
        with pytest.raises(ValueError, match=rf"^clips\[1\]: num_frames must be at least {next_least} \(overlap {overlap} "):
            compute_h3_chain_layout([first, next_least - 17], source_video=source, **kw)


@pytest.mark.parametrize("kw, match", [
    ({"overlap_frames": 21}, r"^overlap_pixel_frames must be one of 5, 22, 39 \(21\)$"),
    ({"overlap_frames": 56}, r"^overlap_pixel_frames must be one of 5, 22, 39 \(56\)$"),
    ({"overlap_frames": 0}, r"^overlap_pixel_frames must be one of "),
    ({"source_video": True, "source_context_frames": 5},
     r"^source_video\.context_frames must be one of 22, 39, 56, 73 on MiniMax H3 \(5\)$"),
    ({"source_video": True, "source_context_frames": 90}, r"^source_video\.context_frames must be one of "),
    ({"retake": True, "overlap_frames": 39}, r"^overlap_pixel_frames must be 22 with a retake "),
])
def test_overlap_and_context_refusals(kw, match):
    with pytest.raises(ValueError, match=match):
        compute_h3_chain_layout([124] if kw.get("retake") else [124, 124], **kw)


# --------------------------------------------------------------------------- #
# sweeps (c_chain.py selfcheck 1-2, at the product's overlaps)
# --------------------------------------------------------------------------- #

def _reference(frames: list[int], overlap: int) -> dict:
    """An independent restatement: S_i = sum(F[:i]) - O i; the audio concatenated latent by latent."""
    a_lat = [_round53(f) for f in frames]
    starts = [sum(frames[:i]) - overlap * i for i in range(1, len(frames))]
    concat = a_lat[0]
    ka = []
    for i, s in enumerate(starts, start=1):
        ka.append(concat - _round53(s))
        concat += a_lat[i] - ka[-1]
    return {"S": starts, "ka": ka, "concat": concat}


def _invariants(frames: list[int], overlap: int = 22) -> list[str]:
    lay = compute_h3_chain_layout(frames, overlap_frames=overlap)
    ref = _reference(frames, overlap)
    bad = []
    total = sum(frames) - overlap * (len(frames) - 1)
    checks = {
        "S": lay.seam_start_frames == ref["S"],
        "ka": lay.audio_overlap_latents == ref["ka"],
        "concat": lay.total_audio_latents == ref["concat"],
        "J-S": all(j - s == overlap for s, j in zip(lay.seam_start_frames, lay.seam_new_frames, strict=True)),
        "total": lay.total_frames == total,
        "T'": lay.total_latent_frames == _latent_frames(total),
        "ka range": all(0 <= x <= a for x, a in zip(lay.audio_overlap_latents, lay.clip_audio_latents[1:])),
        "excess": abs(lay.audio_latent_excess) <= 1,
        "shift": all(abs(x) <= 1 / 3 + 1e-12 for x in lay.audio_head_shift_latents),
        "flags": lay.audio_drift_flags == [False] + [s % 3 != 0 for s in lay.seam_start_frames],
        "concat sum": lay.total_audio_latents
        == lay.clip_audio_latents[0] + sum(a - x for a, x in zip(lay.clip_audio_latents[1:], lay.audio_overlap_latents)),
    }
    bad += [name for name, good in checks.items() if not good]
    return bad


def test_sweep_equal_lengths():
    failures, excess = [], {}
    for f in GRID:
        for n in range(2, 7):
            if f < 39:
                with pytest.raises(ValueError):
                    compute_h3_chain_layout([f] * n)
                continue
            bad = _invariants([f] * n)
            if bad:
                failures.append((f, n, bad))
            e = compute_h3_chain_layout([f] * n).audio_latent_excess
            excess[e] = excess.get(e, 0) + 1
    assert not failures, failures[:5]
    assert set(excess) <= {-1, 0, 1}


@pytest.mark.parametrize("overlap", M.H3_CHAIN_OVERLAP_CHOICES)
def test_sweep_mixed_lengths(overlap):
    failures, excess = [], set()
    least = overlap + 17
    for f0 in (f for f in GRID if f >= overlap):
        for f1 in (f for f in GRID if f >= least):
            for frames in ([f0, f1], [f0, f1, least], [f0, least, f1]):
                bad = _invariants(frames, overlap)
                if bad:
                    failures.append((frames, bad))
                excess.add(compute_h3_chain_layout(frames, overlap_frames=overlap).audio_latent_excess)
    assert not failures, failures[:5]
    assert excess == {-1, 0, 1}       # both rounding directions occur and are accepted


# --------------------------------------------------------------------------- #
# refusals
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("frames, match", [
    ([124], r"^chain needs 2\.\.24 clips \(got 1\)$"),
    ([124] * 25, r"^chain needs 2\.\.24 clips \(got 25\)$"),
    ([], r"^chain needs 2\.\.24 clips \(got 0\)$"),
    ([123, 124], r"^clips\[0\]: num_frames must be 17n\+5$"),
    ([124, 125], r"^clips\[1\]: num_frames must be 17n\+5$"),
    ([5, 124], r"^clips\[0\]: num_frames must be at least 22$"),
    ([124, 22], r"^clips\[1\]: num_frames must be at least 39 \(overlap 22 \+ one grid step\)$"),
    ([124, 39, 22], r"^clips\[2\]: num_frames must be at least 39 "),
    ([124.0, 124], r"^clips\[0\]: num_frames must be an integer"),
    ([True, 124], r"^clips\[0\]: num_frames must be an integer"),
    ([3915, 3915, 3915], r"^total frames 11701 exceed the cap 11544 \(reduce clip count or lengths\)$"),
    ([5768, 5802], r"^total frames 11548 exceed the cap 11544 "),
])
def test_refusals(frames, match):
    with pytest.raises(ValueError, match=match):
        compute_h3_chain_layout(frames)


def test_the_cap_is_inclusive_of_the_largest_grid_total():
    # 11,531 = 17 * 678 + 5 is the longest 17n+5 timeline under the cap.
    lay = compute_h3_chain_layout([5768, 5785])
    assert lay.total_frames == 11531
    assert compute_h3_chain_layout([481] * 24).total_frames == 481 * 24 - 22 * 23


# --------------------------------------------------------------------------- #
# video-to-video: an input video's tail as clip 0's fixed head (台帳 §1-121)
# --------------------------------------------------------------------------- #

V2V_KEYS = ["source_context_px", "n_ctx_v", "n_ctx_a", "trim_px", "v2v_context_junction_px", "new_frames_px"]


def test_v2v_adds_no_frame_and_only_the_v2v_block():
    for frames in ([56, 39], [124, 124, 124], [141, 107], [39, 39, 39]):
        plain = compute_h3_chain_layout(frames)
        v2v = compute_h3_chain_layout(frames, source_video=True)
        d = v2v.to_dict()
        block = d.pop("v2v")
        assert d == plain.to_dict()                        # the same geometry, the same key order
        assert list(block) == V2V_KEYS
        assert block == {"source_context_px": 22, "n_ctx_v": 7, "n_ctx_a": 37, "trim_px": 22,
                         "v2v_context_junction_px": 21, "new_frames_px": plain.total_frames - 22}
        assert v2v.new_frames_px == plain.total_frames - 22


def test_plain_layout_has_no_v2v_block():
    lay = compute_h3_chain_layout([124, 39])
    assert "v2v" not in lay.to_dict() and list(lay.to_dict())[-1] == "audio_drift_flags"
    assert (lay.source_context_px, lay.n_ctx_v, lay.n_ctx_a, lay.trim_px, lay.v2v_context_junction_px) == (
        None, 0, 0, 0, None)
    assert lay.new_frames_px == lay.total_frames == 141


def test_v2v_single_clip():
    lay = compute_h3_chain_layout([39], source_video=True)
    assert (lay.total_frames, lay.total_latent_frames, lay.total_audio_latents) == (39, 12, 65)
    assert lay.seam_start_frames == [] and lay.segment_seam_junctions == [] and lay.all_junctions == []
    assert lay.audio_drift_flags == [False]
    assert lay.to_dict()["v2v"]["new_frames_px"] == 17
    with pytest.raises(ValueError, match=r"^chain needs 2\.\.24 clips \(got 1\)$"):
        compute_h3_chain_layout([39])                      # without a source: still refused


@pytest.mark.parametrize("frames, match", [
    ([22, 39], r"^clips\[0\]: num_frames must be at least 39 \(source context 22 \+ one grid step\)$"),
    ([22], r"^clips\[0\]: num_frames must be at least 39 \(source context 22 "),
    ([], r"^chain needs 1\.\.24 clips \(got 0\)$"),
    ([124] * 25, r"^chain needs 1\.\.24 clips \(got 25\)$"),
    ([39, 22], r"^clips\[1\]: num_frames must be at least 39 \(overlap 22 \+ one grid step\)$"),
    ([40, 39], r"^clips\[0\]: num_frames must be 17n\+5$"),
])
def test_v2v_refusals(frames, match):
    with pytest.raises(ValueError, match=match):
        compute_h3_chain_layout(frames, source_video=True)


def test_v2v_clip_0_at_39_is_accepted():
    assert compute_h3_chain_layout([39, 39], source_video=True).total_frames == 56
    assert compute_h3_chain_layout([22, 39]).total_frames == 39   # without a source 22 stays fine


# --------------------------------------------------------------------------- #
# retake: the one clip is an input video's window, its head and tail fixed (台帳 §1-123)
# --------------------------------------------------------------------------- #

RETAKE_KEYS = ["window_px", "head_px", "tail_px", "n_head_v", "n_tail_v", "n_head_a", "n_tail_a", "free_middle_px"]


def test_retake_min_frames_constant():
    # 17 * 4 + 5: T' = 22 latents, 22 - 7 - 7 = 8 left free.
    assert M.H3_RETAKE_MIN_FRAMES == 73 == 17 * 4 + 5
    assert _latent_frames(M.H3_RETAKE_MIN_FRAMES) - 2 * M.H3_CHAIN_OVERLAP_LATENTS == 8
    assert _latent_frames(M.H3_RETAKE_MIN_FRAMES - 17) - 2 * M.H3_CHAIN_OVERLAP_LATENTS == 3


#: (F, T', A, ts_a = ceil((F-22)*5/3), te_a nominal = min(A, round(F*4000/3)//800), the "retake" block)
RETAKE_EXPECTED = [
    # T' = 22, A = round(121.67) = 122, ts_a = ceil(51*5/3) = 85,
    # round(97333.3) = 97333 // 800 = 121 (latent 121 holds the right zero padding)
    (73, 22, 122, 85, 121, {"window_px": 73, "head_px": 22, "tail_px": 22, "n_head_v": 7, "n_tail_v": 7,
                            "n_head_a": 36, "n_tail_a": 36, "free_middle_px": [22, 51]}),
    # T' = 37, A = round(206.67) = 207, ts_a = ceil(102*5/3) = 170, 165333 // 800 = 206
    (124, 37, 207, 170, 206, {"window_px": 124, "head_px": 22, "tail_px": 22, "n_head_v": 7, "n_tail_v": 7,
                              "n_head_a": 36, "n_tail_a": 36, "free_middle_px": [22, 102]}),
    # T' = 142, A = round(801.67) = 802, ts_a = ceil(459*5/3) = 765, 641333 // 800 = 801
    (481, 142, 802, 765, 801, {"window_px": 481, "head_px": 22, "tail_px": 22, "n_head_v": 7, "n_tail_v": 7,
                               "n_head_a": 36, "n_tail_a": 36, "free_middle_px": [22, 459]}),
]


@pytest.mark.parametrize("f, t_lat, a_lat, ts_a, te_a, block", RETAKE_EXPECTED)
def test_retake_expected_rows(f, t_lat, a_lat, ts_a, te_a, block):
    lay = compute_h3_chain_layout([f], retake=True)
    assert lay.clip_latent_frames == [t_lat] and lay.clip_audio_latents == [a_lat]
    assert lay.total_frames == f and lay.to_dict()["total_px"] == f
    assert (lay.retake_audio_tail_start, lay.retake_audio_tail_start + lay.retake_n_tail_a) == (ts_a, te_a)
    d = lay.to_dict()
    assert list(d["retake"]) == RETAKE_KEYS
    assert d["retake"] == block
    # the free video middle, in latents: T' - 14
    assert t_lat - d["retake"]["n_head_v"] - d["retake"]["n_tail_v"] == t_lat - 14


def test_retake_audio_tail_end_with_and_without_a_padded_latent():
    # F = 73: 73 * 5/3 = 121.67, A = 122 but the samples cover only 121 whole
    # latents, so one latent (121) holds the right zero padding and stays free.
    # te_a (the tail's exclusive end) is ts_a + n_tail_a.
    lay = compute_h3_chain_layout([73], retake=True)
    assert (lay.clip_audio_latents[0], lay.retake_audio_tail_start + lay.retake_n_tail_a) == (122, 121)
    # F = 90 (17*5+5, a multiple of 3): 90 * 4000/3 = 120,000 = 800 * 150 = 800 * A exactly,
    # no padded latent, the tail runs to A.
    assert 90 * 4000 % 3 == 0 and 90 * 4000 // 3 % 800 == 0
    lay = compute_h3_chain_layout([90], retake=True)
    assert (lay.clip_audio_latents[0], lay.retake_audio_tail_start + lay.retake_n_tail_a) == (150, 150)
    assert lay.retake_audio_tail_start == 114 and lay.to_dict()["retake"]["n_tail_a"] == 36
    # Over the whole grid: te_a is A or A - 1, and A - 1 exactly when 5F/3 has a fraction of 2/3 (F = 1 mod 3).
    for f in GRID:
        if f < M.H3_RETAKE_MIN_FRAMES:
            continue
        lay = compute_h3_chain_layout([f], retake=True)
        a = lay.clip_audio_latents[0]
        te = min(a, round(Fraction(f * 4000, 3)) // 800)
        assert te == a - (1 if f % 3 == 1 else 0)
        assert lay.retake_audio_tail_start == -(-(f - 22) * 5 // 3)
        assert lay.retake_n_tail_a == max(0, te - lay.retake_audio_tail_start)


def test_retake_is_a_one_clip_chain_plus_the_retake_block():
    for f in (73, 124, 481):
        d = compute_h3_chain_layout([f], retake=True).to_dict()
        d.pop("retake")
        # The one-clip geometry is what a single-clip V2V layout carries without its block.
        ref = compute_h3_chain_layout([f], source_video=True).to_dict()
        ref.pop("v2v")
        assert d == ref and list(d) == list(ref)
        assert d["segment_seam_junctions"] == [] and d["all_junctions"] == []


def test_plain_and_v2v_layouts_have_no_retake_block():
    for frames, sv in (([73, 56], False), ([124, 124, 124], False), ([124], True), ([56, 39], True)):
        lay = compute_h3_chain_layout(frames, source_video=sv)
        assert "retake" not in lay.to_dict()
        assert lay.retake_window_px is None
        assert (lay.retake_audio_tail_start, lay.retake_n_tail_a) == (0, 0)


@pytest.mark.parametrize("frames, match", [
    ([56], r"^clips\[0\]: retake window \(56\) must be at least 73 frames \(head 22 \+ tail 22 \+ a free middle\)$"),
    ([22], r"^clips\[0\]: retake window \(22\) must be at least 73 frames "),
    ([74], r"^clips\[0\]: num_frames must be 17n\+5$"),
    ([124, 124], r"^retake needs exactly 1 clip \(got 2\)$"),
    ([], r"^chain needs 1\.\.24 clips \(got 0\)$"),
])
def test_retake_refusals(frames, match):
    with pytest.raises(ValueError, match=match):
        compute_h3_chain_layout(frames, retake=True)


def test_retake_with_source_video_is_refused():
    with pytest.raises(ValueError, match=r"^retake cannot be combined with an input video \(source_video\)$"):
        compute_h3_chain_layout([124], source_video=True, retake=True)


# --------------------------------------------------------------------------- #
# latent anchor: frames <-> latents, the settings' ranges and defaults (台帳 §1-308)
# --------------------------------------------------------------------------- #

def _latents_by_block(frames: int) -> list[int]:
    """An independent restatement: each 17-frame block is [1 frame] + 4 x [4 frames], cut at ``frames``."""
    seq: list[int] = []
    latent = 0
    while len(seq) < frames:
        seq.append(latent)
        latent += 1
        for _ in range(4):
            seq.extend([latent] * 4)
            latent += 1
    return seq[:frames]


def test_latent_of_frame_brute_force():
    for a in range(1, 31):
        f = 17 * a + 5
        want = _latents_by_block(f)
        got = [M.h3_latent_of_frame(x) for x in range(f)]
        assert got == want, a
        assert got[-1] == 5 * a + 1 == _latent_frames(f) - 1
        assert sorted(set(got)) == list(range(5 * a + 2))
        for j in range(5 * a + 2):
            first = M.h3_latent_first_frame(j)
            assert first == want.index(j) and M.h3_latent_of_frame(first) == j
            assert first == 0 or M.h3_latent_of_frame(first - 1) == j - 1


@pytest.mark.parametrize("bad", [-1, 1.0, True, None, "3"])
def test_latent_mapping_refuses_non_integers(bad):
    with pytest.raises(ValueError, match="integer >= 0"):
        M.h3_latent_of_frame(bad)
    with pytest.raises(ValueError, match="integer >= 0"):
        M.h3_latent_first_frame(bad)


#: Spot values (0-based frame -> latent), the TS mirror's too.
FRAME_TO_LATENT = [
    (0, 0), (1, 1), (4, 1), (5, 2), (16, 4), (17, 5), (18, 6), (21, 6), (22, 7), (25, 7), (26, 8),
    (34, 10), (35, 11), (68, 20), (69, 21), (220, 64), (238, 70), (242, 71), (458, 134), (480, 141),
]
#: Spot values (latent -> its first 0-based frame).
LATENT_TO_FIRST_FRAME = [(0, 0), (1, 1), (2, 5), (4, 13), (5, 17), (6, 18), (7, 22), (14, 47), (21, 69), (71, 239)]


def test_latent_mapping_spot_values():
    assert [(f, M.h3_latent_of_frame(f)) for f, _ in FRAME_TO_LATENT] == FRAME_TO_LATENT
    assert [(j, M.h3_latent_first_frame(j)) for j, _ in LATENT_TO_FIRST_FRAME] == LATENT_TO_FIRST_FRAME


#: The shared table (frontend Docs/DEVLOG.md §194.5 (a): the WebUI's TS mirror checks the same rows). For a
#: chain whose every clip has ``frames`` frames (so ``frames`` is both F1 = clips[0] and F = the
#: shortest later clip): T', ``ramp_end_frame``'s range, its default, N at the default and at the
#: upper end, the anchor window's stops, whether the window is fixed to the whole clip (F1 < 56),
#: the count of windows the check accepts, and the default window in frames and in latents.
LATENT_ANCHOR_TABLE = [
    {"frames": 22, "latents": 7, "ramp_range": [23, 23], "ramp_default": 23, "n_default": 0, "n_max": 0,
     "stops": [0, 17, 22], "window_fixed": True, "windows": 1,
     "window_default": [1, 22], "window_latents": [0, 6]},
    {"frames": 39, "latents": 12, "ramp_range": [23, 23], "ramp_default": 23, "n_default": 0, "n_max": 0,
     "stops": [0, 17, 34, 39], "window_fixed": True, "windows": 1,
     "window_default": [1, 39], "window_latents": [0, 11]},
    {"frames": 56, "latents": 17, "ramp_range": [23, 34], "ramp_default": 34, "n_default": 2, "n_max": 2,
     "stops": [0, 17, 34, 51, 56], "window_fixed": False, "windows": 2,
     "window_default": [1, 56], "window_latents": [0, 16]},
    {"frames": 73, "latents": 22, "ramp_range": [23, 51], "ramp_default": 51, "n_default": 7, "n_max": 7,
     "stops": [0, 17, 34, 51, 68, 73], "window_fixed": False, "windows": 5,
     "window_default": [1, 73], "window_latents": [0, 21]},
    {"frames": 243, "latents": 72, "ramp_range": [23, 221], "ramp_default": 70, "n_default": 14, "n_max": 57,
     "stops": [0, 17, 34, 51, 68, 85, 102, 119, 136, 153, 170, 187, 204, 221, 238, 243],
     "window_fixed": False, "windows": 90, "window_default": [1, 243], "window_latents": [0, 71]},
    {"frames": 481, "latents": 142, "ramp_range": [23, 459], "ramp_default": 70, "n_default": 14, "n_max": 127,
     "stops": [0, 17, 34, 51, 68, 85, 102, 119, 136, 153, 170, 187, 204, 221, 238, 255, 272, 289, 306, 323,
               340, 357, 374, 391, 408, 425, 442, 459, 476, 481],
     "window_fixed": False, "windows": 377, "window_default": [1, 481], "window_latents": [0, 141]},
]


def _accepted_windows(f1: int, context: int | None = None) -> list[tuple[int, int]]:
    frames = [f1, f1]
    base = M.resolve_latent_anchor_defaults(frames)
    return [(s, e) for s in range(-1, f1 + 3) for e in range(-1, f1 + 3)
            if M.latent_anchor_violation(frames, {**base, "anchor_start_frame": s, "anchor_end_frame": e},
                                         source_context_frames=context) is None]


@pytest.mark.parametrize("row", LATENT_ANCHOR_TABLE, ids=lambda r: str(r["frames"]))
def test_latent_anchor_shared_table(row):
    f = row["frames"]
    frames = [f, f]
    assert _latent_frames(f) == row["latents"]
    assert list(M.latent_anchor_ramp_range(frames)) == row["ramp_range"]
    settings = M.resolve_latent_anchor_defaults(frames)
    assert settings["ramp_end_frame"] == row["ramp_default"]
    assert M.latent_anchor_geometry(settings).ramp_latents == row["n_default"]
    top = {**settings, "ramp_end_frame": row["ramp_range"][1]}
    assert M.latent_anchor_geometry(top).ramp_latents == row["n_max"]
    assert M.latent_anchor_window_stops(f) == row["stops"]
    assert (f < M.LATENT_ANCHOR_WINDOW_FIXED_BELOW) is row["window_fixed"]
    assert [settings["anchor_start_frame"], settings["anchor_end_frame"]] == row["window_default"]
    assert list(M.latent_anchor_geometry(settings).anchor_latents) == row["window_latents"]
    assert row["window_latents"][1] == row["latents"] - 1
    if f <= 243:   # 481 frames: 230,000 checks, too slow for the table's sake (its count is the stops rule's)
        assert len(_accepted_windows(f)) == row["windows"]
    stops = row["stops"]
    by_stops = 1 if row["window_fixed"] else sum(
        1 for i, s in enumerate(stops) for e in stops[i + 1:] if e - s >= M.LATENT_ANCHOR_WINDOW_MIN_FRAMES)
    assert by_stops == row["windows"]
    # The defaults pass the check (with 2 clips, no conflict).
    assert M.latent_anchor_violation(frames, settings) is None


@pytest.mark.parametrize("frames, overlap, want, default, n", [
    ([243, 39], 22, (23, 23), 23, 0), ([243, 56], 22, (23, 34), 34, 2), ([243, 243], 22, (23, 221), 70, 14),
    ([22, 39], 22, (23, 23), 23, 0), ([39, 243, 56, 243], 22, (23, 34), 34, 2),
    # one clip: clips[0] is F
    ([22], 22, (23, 23), 23, 0), ([39], 22, (23, 23), 23, 0), ([56], 22, (23, 34), 34, 2),
    ([243], 22, (23, 221), 70, 14),
    # the other overlaps: O + 1 .. F - O, the default 70 clamped into it, N counted from the head's end
    ([243, 243], 5, (6, 238), 70, 19), ([243, 22], 5, (6, 17), 17, 2), ([243, 39], 5, (6, 34), 34, 7),
    ([243, 243], 39, (40, 204), 70, 9), ([243, 56], 39, (40, 40), 40, 0), ([243, 73], 39, (40, 40), 40, 0),
])
def test_ramp_range_takes_the_shortest_later_clip(frames, overlap, want, default, n):
    assert M.latent_anchor_ramp_range(frames, overlap) == want
    lo, hi = want
    base = M.resolve_latent_anchor_defaults(frames, overlap_frames=overlap)
    assert base["ramp_end_frame"] == default
    geometry = [M.latent_anchor_geometry({**base, "ramp_end_frame": r}, overlap_frames=overlap) for r in (default, lo)]
    assert [g.ramp_latents for g in geometry] == [n, 0]
    if len(frames) > 1:
        accepted = [r for r in range(0, max(frames) + 2)
                    if M.latent_anchor_violation(frames, {**base, "ramp_end_frame": r}, overlap_frames=overlap) is None]
        assert accepted == list(range(lo, hi + 1))


@pytest.mark.parametrize("f1, windows", [
    (22, [(1, 22)]),
    (39, [(1, 39)]),
    (56, [(1, 51), (1, 56)]),
])
def test_window_stops_and_accepted_windows_at_22_39_56(f1, windows):
    assert _accepted_windows(f1) == windows


def test_window_stops_and_accepted_windows_at_243():
    stops = M.latent_anchor_window_stops(243)
    assert stops == list(range(0, 239, 17)) + [243] and stops[-2:] == [238, 243]
    accepted = _accepted_windows(243)
    want = [(s + 1, e) for i, s in enumerate(stops) for e in stops[i + 1:] if e - s >= 51]
    assert sorted(accepted) == sorted(want) and len(accepted) == 90
    assert all((s - 1) % 17 == 0 and (e % 17 == 0 or e == 243) and e - s + 1 >= 51 for s, e in accepted)
    assert (1, 243) in accepted and (1, 51) in accepted and (188, 243) in accepted and (205, 243) not in accepted


def test_window_latents_are_whole_blocks():
    for f1 in (56, 73, 243, 481):
        stops = M.latent_anchor_window_stops(f1)
        for s in stops[:-1]:
            for e in stops[1:]:
                if e - s < 51:
                    continue
                geo = M.latent_anchor_geometry({"ramp_end_frame": 23, "anchor_start_frame": s + 1,
                                                "anchor_end_frame": e})
                first, last = geo.anchor_latents
                assert first == 5 * (s // 17)
                assert last == (_latent_frames(f1) - 1 if e == f1 else 5 * (e // 17) - 1)


def test_geometry_examples():
    g = M.latent_anchor_geometry
    assert g({"ramp_end_frame": 23, "anchor_start_frame": 1, "anchor_end_frame": 243}).ramp_latents == 0
    assert g({"ramp_end_frame": 26, "anchor_start_frame": 1, "anchor_end_frame": 243}).ramp_latents == 0
    assert g({"ramp_end_frame": 27, "anchor_start_frame": 1, "anchor_end_frame": 243}).ramp_latents == 1
    assert g({"ramp_end_frame": 70, "anchor_start_frame": 1, "anchor_end_frame": 243}).ramp_latents == 14
    assert g({"ramp_end_frame": 221, "anchor_start_frame": 1, "anchor_end_frame": 243}).ramp_latents == 57
    assert g({"ramp_end_frame": 70, "anchor_start_frame": 18, "anchor_end_frame": 68}).anchor_latents == (5, 19)
    with pytest.raises(ValueError, match="before the first new frame"):
        g({"ramp_end_frame": 22, "anchor_start_frame": 1, "anchor_end_frame": 243})


@pytest.mark.parametrize("window, f1, context, plain, v2v", [
    ((1, 243), 243, 22, (0, 71), (7, 71)),
    ((18, 68), 243, 22, (5, 19), (7, 19)),
    ((35, 243), 243, 22, (10, 71), (10, 71)),   # already past the input video's 7 latents: unchanged
    ((1, 51), 243, 22, (0, 14), (7, 14)),       # frames 23..51 (29 frames): may be under 51, no new rule
    ((1, 39), 39, 22, (0, 11), (7, 11)),        # the shortest: a V2V clip 0 of 39 frames, the whole clip
    ((1, 243), 243, 73, (0, 71), (22, 71)),
    ((35, 85), 243, 73, (10, 24), (22, 24)),    # the least window past 73 context frames
    ((1, 51), 243, 39, (0, 14), (12, 14)),
])
def test_geometry_with_an_input_video_starts_past_its_context(window, f1, context, plain, v2v):
    """V2V (Docs/MINIMAX_H3_DESIGN.md 裁定 120): clip 0's first latents are the input video's
    encoded tail, so the window's latents start past them; the end and N are unchanged,
    and without an input video nothing changes."""
    start, end = window
    settings = {**M.resolve_latent_anchor_defaults([f1, f1]), "anchor_start_frame": start, "anchor_end_frame": end}
    assert M.latent_anchor_violation([f1, f1], settings, source_context_frames=context) is None
    plain_geo = M.latent_anchor_geometry(settings)
    v2v_geo = M.latent_anchor_geometry(settings, source_context_frames=context)
    assert plain_geo.anchor_latents == plain
    assert v2v_geo.anchor_latents == v2v
    assert v2v_geo.ramp_latents == plain_geo.ramp_latents


@pytest.mark.parametrize("f1, context", [(39, 22), (56, 22), (56, 39), (73, 22), (73, 56), (90, 73), (243, 73)])
def test_geometry_with_an_input_video_is_never_empty(f1, context):
    """The windows accepted with an input video are those that end past its frames, and each
    keeps at least one latent past the input video's."""
    accepted = _accepted_windows(f1, context)
    assert accepted == [(s, e) for s, e in _accepted_windows(f1) if e > context]
    for start, end in accepted:
        first, last = M.latent_anchor_geometry(
            {"ramp_end_frame": 23, "anchor_start_frame": start, "anchor_end_frame": end},
            source_context_frames=context,
        ).anchor_latents
        assert BY_CONTEXT[context][0] <= first <= last, (start, end)


def test_resolve_defaults_fills_only_what_is_none():
    d = M.resolve_latent_anchor_defaults([243] * 6)
    assert d == {"strength": 1.0, "ramp_end_frame": 70, "anchor_start_frame": 1, "anchor_end_frame": 243,
                 "cap_contrast_pct": 20, "cap_color_pct": 100}
    assert tuple(d) == M.LATENT_ANCHOR_FIELDS
    given = M.resolve_latent_anchor_defaults([124, 56], strength=0.5, anchor_start_frame=18, cap_color_pct=0)
    assert given == {"strength": 0.5, "ramp_end_frame": 34, "anchor_start_frame": 18, "anchor_end_frame": 124,
                     "cap_contrast_pct": 20, "cap_color_pct": 0}
    # A value given is kept as it is (the check is latent_anchor_violation's).
    assert M.resolve_latent_anchor_defaults([124, 56], ramp_end_frame=999)["ramp_end_frame"] == 999
    assert M.resolve_latent_anchor_defaults([39, 39])["ramp_end_frame"] == 23
    assert M.resolve_latent_anchor_defaults([124, 92])["ramp_end_frame"] == 70


def test_applies():
    d = M.resolve_latent_anchor_defaults([124, 124])
    assert M.latent_anchor_applies(d)
    assert not M.latent_anchor_applies({**d, "strength": 0.0})
    assert not M.latent_anchor_applies({**d, "cap_contrast_pct": 0, "cap_color_pct": 0})
    assert M.latent_anchor_applies({**d, "cap_contrast_pct": 0})
    assert M.latent_anchor_applies({**d, "cap_color_pct": 0})


def test_latent_anchor_constants():
    assert M.LATENT_ANCHOR_FORMULA_VERSION == 1
    assert M.LATENT_ANCHOR_FIELDS == (
        "strength", "ramp_end_frame", "anchor_start_frame", "anchor_end_frame", "cap_contrast_pct", "cap_color_pct")
    assert M.LATENT_ANCHOR_RAMP_MIN_FRAME == 23 == M.H3_CHAIN_OVERLAP_FRAMES + 1
    # 70 is latent 21's first frame: the default needs no rounding.
    assert M.h3_latent_first_frame(21) + 1 == M.LATENT_ANCHOR_DEFAULT_RAMP_END_FRAME == 70
    assert (M.LATENT_ANCHOR_WINDOW_STEP, M.LATENT_ANCHOR_WINDOW_MIN_FRAMES, M.LATENT_ANCHOR_WINDOW_FIXED_BELOW) == (
        17, 51, 56)
    # 56 is the least 17n+5 count that holds a 51-frame window.
    assert min(f for f in GRID if f >= M.LATENT_ANCHOR_WINDOW_MIN_FRAMES) == 56


def test_module_stays_torch_free():
    import ast

    tree = ast.parse(open(M.__file__, encoding="utf-8").read())
    names = {a.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for a in node.names}
    names |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    assert names <= {"__future__", "math", "dataclasses", "fractions"}, names


_OK = {"strength": 1.0, "ramp_end_frame": 70, "anchor_start_frame": 1, "anchor_end_frame": 243,
       "cap_contrast_pct": 20, "cap_color_pct": 100}


@pytest.mark.parametrize("frames, settings, flags, match", [
    # the conflicts, in their order: retake, pi-H3, a single clip (an input video is none: 裁定 120)
    ([124], {}, {"retake": True, "pi_h3": True},
     r"^latent_anchor cannot be combined with retake$"),
    ([243, 243], {}, {"pi_h3": True}, r"pi-H3"),
    ([124], {}, {"pi_h3": True},
     r"^latent_anchor cannot be combined with pi-H3 \(its decode does not read the corrected latents\)$"),
    ([243], {}, {}, r"^latent_anchor needs at least 2 clips \(got 1\)$"),
    # a conflict comes before a value out of range
    ([243, 243], {"strength": 2.0, "ramp_end_frame": 1}, {"pi_h3": True}, r"pi-H3"),
    # the values, in the request's order
    ([243, 243], {"strength": 1.1}, {}, r"^latent_anchor\.strength must be a number in 0\.\.1 \(1\.1\)$"),
    ([243, 243], {"strength": -0.1}, {}, r"strength must be a number in 0\.\.1"),
    ([243, 243], {"strength": float("nan")}, {}, r"strength must be a number in 0\.\.1"),
    ([243, 243], {"strength": True}, {}, r"strength must be a number in 0\.\.1"),
    ([243, 243], {"strength": "1"}, {}, r"strength must be a number in 0\.\.1"),
    ([243, 243], {"strength": 2.0, "ramp_end_frame": 1}, {}, r"strength"),
    ([243, 243], {"ramp_end_frame": 22}, {},
     r"^latent_anchor\.ramp_end_frame must be an integer in 23\.\.221 \(22; the upper end is F - 22, "
     r"F = 243 frames, the shortest clip from clips\[1\] on\)$"),
    ([243, 243], {"ramp_end_frame": 222}, {}, r"in 23\.\.221 \(222;"),
    ([243, 56], {"ramp_end_frame": 35}, {}, r"in 23\.\.34 \(35; .* F = 56 frames"),
    ([243, 39], {"ramp_end_frame": 24}, {}, r"in 23\.\.23 \(24;"),
    ([243, 243], {"ramp_end_frame": 70.0}, {}, r"ramp_end_frame must be an integer"),
    ([243, 243], {"anchor_start_frame": None}, {},
     r"^latent_anchor\.anchor_start_frame / anchor_end_frame must be integers \(None, 243\)$"),
    ([243, 243], {"anchor_start_frame": 2}, {},
     r"^latent_anchor\.anchor_start_frame must be 17m\+1 \(1, 18, 35, \.\.\.\) inside clips\[0\]'s 243 frames \(2\)$"),
    ([243, 243], {"anchor_start_frame": 0}, {}, r"anchor_start_frame must be 17m\+1"),
    ([243, 243], {"anchor_start_frame": 239, "anchor_end_frame": 243}, {}, r"at least 51"),
    ([243, 243], {"anchor_end_frame": 242}, {},
     r"^latent_anchor\.anchor_end_frame must be a multiple of 17 or clips\[0\]'s last frame 243 \(242\)$"),
    ([243, 243], {"anchor_end_frame": 255}, {}, r"anchor_end_frame must be a multiple of 17"),
    ([243, 243], {"anchor_start_frame": 18, "anchor_end_frame": 51}, {},
     r"^latent_anchor: the anchor window 18\.\.51 is 34 frames, at least 51 are needed$"),
    ([243, 243], {"anchor_start_frame": 69, "anchor_end_frame": 68}, {}, r"is 0 frames, at least 51"),
    ([39, 243], {"anchor_end_frame": 34}, {},
     r"^latent_anchor: clips\[0\] has 39 frames \(under 56\), so the anchor window must be all of it, "
     r"1\.\.39 \(got 1\.\.34\)$"),
    ([22, 39], {"anchor_end_frame": 243}, {}, r"clips\[0\] has 22 frames \(under 56\).*1\.\.22 \(got 1\.\.243\)"),
    ([243, 243], {"anchor_end_frame": 68}, {"source_context_frames": 73},
     r"^latent_anchor\.anchor_end_frame must be past the input video's 73 context frames \(68\)$"),
    ([243, 243], {"ramp_end_frame": 39}, {"overlap_frames": 39}, r"in 40\.\.204 \(39; the upper end is F - 39, F = 243 "),
    ([243, 243], {"cap_contrast_pct": 101}, {},
     r"^latent_anchor\.cap_contrast_pct must be an integer in 0\.\.100 \(101\)$"),
    ([243, 243], {"cap_contrast_pct": -1}, {}, r"cap_contrast_pct must be an integer in 0\.\.100"),
    ([243, 243], {"cap_contrast_pct": 20.0}, {}, r"cap_contrast_pct must be an integer"),
    ([243, 243], {"cap_color_pct": 201}, {},
     r"^latent_anchor\.cap_color_pct must be an integer in 0\.\.200 \(201\)$"),
    ([243, 243], {"cap_color_pct": True}, {}, r"cap_color_pct must be an integer"),
])
def test_latent_anchor_violation_messages(frames, settings, flags, match):
    full = M.resolve_latent_anchor_defaults(frames)
    full.update(settings)
    if "anchor_end_frame" not in settings and frames[0] == 243:
        full["anchor_end_frame"] = 243
    problem = M.latent_anchor_violation(frames, full, **flags)
    assert problem is not None
    import re

    assert re.search(match, problem), problem


@pytest.mark.parametrize("frames, settings", [
    ([243, 243], {}),
    ([243, 243], {"strength": 0.0, "cap_contrast_pct": 0, "cap_color_pct": 0}),   # the identity is accepted
    ([243, 243], {"strength": 1, "cap_contrast_pct": 100, "cap_color_pct": 200}),
    ([243, 243], {"ramp_end_frame": 23}),
    ([243, 243], {"ramp_end_frame": 221}),
    ([243, 243], {"anchor_start_frame": 188, "anchor_end_frame": 243}),
    ([243, 243], {"anchor_start_frame": 18, "anchor_end_frame": 68}),
    ([39, 39], {"anchor_start_frame": 1, "anchor_end_frame": 39}),
    ([56, 39], {"anchor_end_frame": 51}),
])
def test_latent_anchor_violation_accepts(frames, settings):
    full = {**M.resolve_latent_anchor_defaults(frames), **settings}
    assert M.latent_anchor_violation(frames, full) is None
