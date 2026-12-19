"""F2 (G3 gate) per-step denoise progress tests.

Two GPU-free layers:

* engine/progress_shim.py — the tqdm stand-in the worker installs into the
  wheel's samplers module. Pure Python (no torch / ltx_*), so the app venv can
  drive it directly: pass-through iteration, per-step emission, phase
  inference, and the emit-failure fail-safe.
* services/ltx_runner.py — the worker-event receipt loop: the single-generate
  path now ACCEPTS progress events (it used to RuntimeError on them), step and
  total pass through to the progress callback, and the job fraction is
  monotone non-decreasing across coarse + per-step event interleavings.
"""

from __future__ import annotations

import itertools
import logging
import re
import types

import pytest

from engine import progress_shim
from services.engines.h3.adapter import _RealBackendH3
from services.engines.ltx import adapter as ltx_adapter
from services.engines.ltx.adapter import _progress_frac
from services.engines.ltx25.adapter import _RealBackend25
from services.ltx_runner import _RealBackend


@pytest.fixture(autouse=True)
def _reset_shim_state():
    """The shim coordinates phase via module globals; leave them clean."""
    yield
    progress_shim.set_emitter(None)
    progress_shim.end_op()


def _capture_emitter(sink: list):
    def emit(**fields):
        sink.append(fields)

    return emit


# ------------------------------------------------------------ tqdm shim (engine)


def test_shim_yields_items_unchanged_and_emits_per_step():
    emitted: list[dict] = []
    progress_shim.set_emitter(_capture_emitter(emitted))
    progress_shim.set_phase("stage1_denoise", outer_index=1, outer_total=3)

    items = ["a", "b", "c"]
    out = list(progress_shim.TqdmShim(items))

    assert out == items  # observation only — the wheel sees its own items
    assert [e["index"] for e in emitted] == [1, 2, 3]  # 1-based completed count
    assert all(e["total"] == 3 for e in emitted)
    assert all(e["stage"] == "stage1_denoise" for e in emitted)
    assert all(e["outer_index"] == 1 and e["outer_total"] == 3 for e in emitted)
    # it_s is the cumulative steps/s (may be None only if the clock stalls).
    assert all(("it_s" in e) for e in emitted)


def test_shim_single_op_infers_stage1_then_stage2():
    emitted: list[dict] = []
    progress_shim.set_emitter(_capture_emitter(emitted))
    progress_shim.begin_single_op()

    list(progress_shim.TqdmShim(range(8)))   # wheel loop #1 -> stage 1
    list(progress_shim.TqdmShim(range(3)))   # wheel loop #2 -> stage 2
    list(progress_shim.TqdmShim(range(2)))   # unexpected extra loop -> generic

    stages = [e["stage"] for e in emitted]
    assert stages[:8] == ["stage1_denoise"] * 8
    assert stages[8:11] == ["stage2_denoise"] * 3
    assert stages[11:] == ["denoise"] * 2
    assert [e["outer_index"] for e in emitted] == [None] * 13


def test_shim_survives_broken_emitter():
    def broken(**fields):
        raise RuntimeError("emit pipe broke")

    progress_shim.set_emitter(broken)
    progress_shim.set_phase("stage1_denoise")
    # Generation must not be interrupted by observation failures.
    assert list(progress_shim.TqdmShim([1, 2, 3])) == [1, 2, 3]


def test_shim_without_emitter_is_a_plain_wrapper():
    progress_shim.set_emitter(None)
    assert list(progress_shim.TqdmShim(iter([1, 2]))) == [1, 2]  # no len() needed
    assert len(progress_shim.TqdmShim([1, 2, 3])) == 3


# --------------------------------------- runner event-receipt loop (_RealBackend)


def _backend_with_events(
    events: list[dict], cls: type[_RealBackend] = _RealBackend
) -> _RealBackend:
    it = iter(events)
    be = cls.__new__(cls)
    be._read_event = lambda timeout=None: next(it)  # type: ignore[attr-defined]
    return be


@pytest.fixture
def stage_lines(monkeypatch, caplog):
    """Every progress event logs a line (no 2 s thinning) on a clock that
    advances 1 s per reading, so a rate is never 0/0; returns a function that
    gives the ``ltx.runner`` INFO lines so far."""
    ticks = itertools.count()
    monkeypatch.setattr(ltx_adapter, "_STAGE_LOG_MIN_INTERVAL_S", 0.0)
    monkeypatch.setattr(
        ltx_adapter, "time", types.SimpleNamespace(monotonic=lambda: float(next(ticks)))
    )
    caplog.set_level(logging.INFO, logger="ltx.runner")
    return lambda: [r.getMessage() for r in caplog.records if r.name == "ltx.runner"]


_COUNT = re.compile(r"(\d+)/(\d+)")


def _assert_counts_within_totals(lines: list[str]) -> None:
    """No ``n/N`` in a stage line has n past N, and no rate is negative."""
    assert lines
    for line in lines:
        for n, total in _COUNT.findall(line):
            assert int(n) <= int(total), line
        assert "(-" not in line, line


def test_single_generate_loop_accepts_step_progress_and_returns_done():
    """The old one-shot read turned the first progress event into a job
    failure; the receipt loop forwards step/total and returns the terminal."""
    events = [
        {"event": "progress", "stage": "stage1_denoise", "index": 1, "total": 8, "it_s": 0.5},
        {"event": "progress", "stage": "stage1_denoise", "index": 8, "total": 8, "it_s": 0.5},
        {"event": "progress", "stage": "stage2_denoise", "index": 3, "total": 3, "it_s": 0.4},
        {"event": "done", "seed_used": 1, "peak_vram_mb": 1000},
    ]
    calls: list[tuple] = []
    be = _backend_with_events(events)

    result = be._read_worker_events(
        lambda step, total, frac, stage=None: calls.append((step, total, frac, stage)),
        chain=False,
        prefix="generate",
    )

    assert result["event"] == "done"
    assert [(c[0], c[1]) for c in calls] == [(1, 8), (8, 8), (3, 3)]  # step passthrough
    assert [c[3] for c in calls] == ["stage1_denoise", "stage1_denoise", "stage2_denoise"]
    fracs = [c[2] for c in calls]
    assert fracs == sorted(fracs)  # monotone
    assert fracs[-1] <= 0.85 < 0.90  # stays below the post-done 0.90 milestone


def test_one_stage_generate_fills_the_bar_to_090_with_stage1_steps():
    """Alpha Gen's single full-size stage has no Stage-2 band: with
    ``one_stage=True`` the eight Stage-1 steps run 0.06 -> 0.90 (8/8 lands on
    the post-done 0.90 milestone) instead of stopping at 0.50."""
    events = [
        {"event": "progress", "stage": "encode", "index": 0, "total": 1},
        *[
            {"event": "progress", "stage": "stage1_denoise", "index": i, "total": 8}
            for i in range(1, 9)
        ],
        {"event": "done", "seed_used": 1, "peak_vram_mb": 1000},
    ]
    calls: list[tuple] = []
    be = _backend_with_events(events)

    result = be._read_worker_events(
        lambda step, total, frac, stage=None: calls.append((step, total, frac, stage)),
        chain=False,
        prefix="generate",
        one_stage=True,
    )

    assert result["event"] == "done"
    fracs = [c[2] for c in calls]
    assert fracs == sorted(fracs)  # monotone
    assert len(set(fracs[1:])) == 8  # every step moves the bar
    assert fracs[0] == 0.06
    assert fracs[-1] == pytest.approx(0.90)
    # A stage this map does not know keeps the last fraction (None).
    assert _progress_frac("decode", 1, 1, None, None, chain=False, one_stage=True) is None


def test_two_stage_generate_bands_are_unchanged_by_one_stage_default():
    """The ordinary two-stage generate (and Alpha Gen's light mode) keeps its
    bands: Stage 1 ends at 0.50, Stage 2 at 0.85."""
    assert _progress_frac("stage1_denoise", 8, 8, None, None, chain=False) == pytest.approx(0.50)
    assert _progress_frac(
        "stage1_denoise", 8, 8, None, None, chain=False, one_stage=False
    ) == pytest.approx(0.50)
    assert _progress_frac("stage2_denoise", 3, 3, None, None, chain=False) == pytest.approx(0.85)


def test_h3_generate_logs_encode_and_decode_counts_up_to_their_totals(stage_lines):
    """MiniMax H3's worker sends ``encode`` and ``decode`` as completed counts
    (0 = started; engine_h3/pipeline_h3.py): with a negative prompt and one
    conditioning item the encode runs 0..5 of 5, the decode 0..3 of 3. The
    log counts them as sent, so no line reads 6/5 or 4/3."""
    events = [
        *[{"event": "progress", "stage": "encode", "index": i, "total": 5} for i in range(6)],
        *[
            {"event": "progress", "stage": "stage1_denoise", "index": i, "total": 4}
            for i in range(5)
        ],
        *[{"event": "progress", "stage": "decode", "index": i, "total": 3} for i in range(4)],
        {"event": "done", "seed_used": 1, "peak_vram_mb": 1000},
    ]
    be = _backend_with_events(events, _RealBackendH3)

    result = be._read_worker_events(
        lambda step, total, frac, stage=None: None,
        chain=False,
        prefix="generate",
        one_stage=True,
    )

    assert result["event"] == "done"
    lines = stage_lines()
    _assert_counts_within_totals(lines)
    joined = "\n".join(lines)
    assert "generate text encode started (5 steps)" in joined
    assert "generate text encode 5/5 steps" in joined
    assert "generate VAE decode started (3 steps)" in joined
    assert "generate VAE decode 3/3 steps" in joined


def test_ltx25_generate_logs_encode_as_one_of_one(stage_lines):
    """LTX 2.5 sends ``encode`` as (0, 1) then (1, 1) (engine25/pipeline25.py)
    and its decode 0-based (``done - 1``): the log reads 1/1, not 2/1, and the
    decode still counts ``index + 1``."""
    events = [
        {"event": "progress", "stage": "encode", "index": 0, "total": 1},
        {"event": "progress", "stage": "encode", "index": 1, "total": 1},
        {"event": "progress", "stage": "stage1_denoise", "index": 8, "total": 8},
        {"event": "progress", "stage": "decode", "index": 0, "total": 2},
        {"event": "progress", "stage": "decode", "index": 1, "total": 2},
        {"event": "done", "seed_used": 1, "peak_vram_mb": 1000},
    ]
    be = _backend_with_events(events, _RealBackend25)

    result = be._read_worker_events(
        lambda step, total, frac, stage=None: None, chain=False, prefix="generate"
    )

    assert result["event"] == "done"
    lines = stage_lines()
    _assert_counts_within_totals(lines)
    joined = "\n".join(lines)
    assert "generate text encode started" in joined
    assert "generate text encode 1/1 steps" in joined
    assert "2/1" not in joined
    assert "generate VAE decode started (2 steps)" in joined
    assert "generate VAE decode 2/2 steps" in joined


def test_one_stage_chain_is_one_band_clip_by_clip(stage_lines):
    """MiniMax H3's chain (台帳 §1-106, 裁定 85): no Stage-2 band. Each clip's
    encode (0..4 of 4 for clip 0 with a negative prompt, 0..3 of 3 for the
    later clips) holds the bar at its clip's start and logs under its own
    ``[k/N]`` label, the clips' denoise steps fill 0.05 -> 0.90 without going
    back, the one decode of the timeline (0..3 of 3) moves it 0.90 -> 0.99,
    and the denoise events carry the clip position."""
    n, steps = 3, 4
    events = []
    for clip in range(n):
        enc_total = 4 if clip == 0 else 3
        events += [
            {"event": "progress", "stage": "encode", "index": i, "total": enc_total,
             "outer_index": clip, "outer_total": n}
            for i in range(enc_total + 1)
        ]
        events += [
            {"event": "progress", "stage": "stage1_denoise", "index": i, "total": steps,
             "outer_index": clip, "outer_total": n}
            for i in range(1, steps + 1)
        ]
    events += [{"event": "progress", "stage": "decode", "index": i, "total": 3} for i in range(4)]
    events.append({"event": "done", "seed_used": 1, "peak_vram_mb": 1000})
    calls: list[tuple] = []
    be = _backend_with_events(events, _RealBackendH3)

    result = be._read_chain_events(
        lambda step, total, frac, stage=None, **kw: calls.append((frac, stage, kw)),
        one_stage=True,
    )

    assert result["event"] == "done"
    fracs = [c[0] for c in calls]
    assert fracs == sorted(fracs)  # monotone across clips
    encode = [c[0] for c in calls if c[1] == "encode"]
    assert encode[:5] == [0.05] * 5  # clip 0's encode does not move the bar
    assert encode[5:9] == [pytest.approx(0.05 + 0.85 / 3, abs=1e-3)] * 4
    denoise = [c for c in calls if c[1] == "stage1_denoise"]
    assert len({c[0] for c in denoise}) == n * steps  # every step moves the bar
    assert denoise[-1][0] == pytest.approx(0.90)
    assert [c[2] for c in denoise[:steps]] == [{"clip": 1, "clip_count": 3}] * steps
    assert denoise[-1][2] == {"clip": 3, "clip_count": 3}
    decode = [c[0] for c in calls if c[1] == "decode"]
    assert decode == pytest.approx([0.90, 0.93, 0.96, 0.99])

    lines = stage_lines()
    _assert_counts_within_totals(lines)
    joined = "\n".join(lines)
    assert "chain text encode [1/3] started (4 steps)" in joined
    assert "chain text encode [2/3] started (3 steps)" in joined
    assert "chain text encode [3/3] 3/3 steps" in joined
    assert "chain VAE decode 3/3 steps" in joined


def test_two_stage_chain_bands_are_unchanged_by_one_stage_default():
    """LTX's chain (``one_stage=False``) keeps its bands."""
    assert _progress_frac("encode", 1, 4, 0, 3, chain=True) == 0.04
    assert _progress_frac("stage1_denoise", 8, 8, 2, 3, chain=True) == pytest.approx(0.50)
    assert _progress_frac("stage2_denoise", 8, 8, 0, 1, chain=True) == pytest.approx(0.90)
    assert _progress_frac("decode", 1, 4, None, None, chain=True) == 0.95
    assert _progress_frac("tile", 1, 2, None, None, chain=True, one_stage=True) is None


def test_single_generate_loop_returns_error_terminal():
    be = _backend_with_events(
        [
            {"event": "progress", "stage": "stage1_denoise", "index": 1, "total": 8},
            {"event": "error", "detail": "boom"},
        ]
    )
    result = be._read_worker_events(lambda *a: None, chain=False, prefix="generate")
    assert result == {"event": "error", "detail": "boom"}


def test_single_generate_loop_returns_unexpected_event_for_caller_check():
    """Non-progress, non-terminal events surface to the caller unchanged (the
    existing 'unexpected event' RuntimeError in generate() still fires)."""
    be = _backend_with_events([{"event": "ready"}])
    result = be._read_worker_events(lambda *a: None, chain=False, prefix="generate")
    assert result == {"event": "ready"}


def test_chain_interleaved_step_and_coarse_progress_is_monotone(caplog):
    """Chain: per-step shim events interleave with the coarse per-segment /
    per-tile events; fractions never regress and land on the historical coarse
    milestones (0.275/0.5 for stage1 seg 1/2, 0.9 for last tile, 0.95 decode)."""
    events = [
        {"event": "progress", "stage": "encode", "index": 0, "total": 1},
        # segment 0/2 per-step, then its coarse completion event
        {"event": "progress", "stage": "stage1_denoise", "index": 4, "total": 8,
         "outer_index": 0, "outer_total": 2, "it_s": 0.5},
        {"event": "progress", "stage": "stage1_denoise", "index": 8, "total": 8,
         "outer_index": 0, "outer_total": 2, "it_s": 0.5},
        {"event": "progress", "stage": "stage1", "index": 0, "total": 2},
        # segment 1/2
        {"event": "progress", "stage": "stage1_denoise", "index": 8, "total": 8,
         "outer_index": 1, "outer_total": 2, "it_s": 0.5},
        {"event": "progress", "stage": "stage1", "index": 1, "total": 2},
        # tile 0/1
        {"event": "progress", "stage": "stage2_denoise", "index": 1, "total": 3,
         "outer_index": 0, "outer_total": 1, "it_s": 0.4},
        {"event": "progress", "stage": "stage2_denoise", "index": 3, "total": 3,
         "outer_index": 0, "outer_total": 1, "it_s": 0.4},
        {"event": "progress", "stage": "tile", "index": 0, "total": 1},
        {"event": "progress", "stage": "decode", "index": 0, "total": 1},
        {"event": "done", "seed_used": 7},
    ]
    calls: list[tuple] = []
    be = _backend_with_events(events)

    with caplog.at_level(logging.INFO, logger="ltx.runner"):
        result = be._read_chain_events(
            # clip/clip_count arrive with chain stage-1 events (additive
            # contract; asserted in the dedicated clip-position test below).
            lambda step, total, frac, stage=None, clip=None, clip_count=None:
                calls.append((step, total, frac, stage))
        )

    assert result["event"] == "done"
    fracs = [c[2] for c in calls]
    assert fracs == sorted(fracs), fracs
    by_stage = {}
    for step, total, frac, stage in calls:
        by_stage.setdefault(stage, []).append((step, total, frac))
    # per-step events pass step/total through; coarse events keep (None, None).
    assert by_stage["stage1_denoise"][0][:2] == (4, 8)
    assert by_stage["stage1"] == [(None, None, 0.275), (None, None, 0.5)]
    assert by_stage["tile"] == [(None, None, 0.9)]
    assert by_stage["decode"] == [(None, None, 0.95)]
    # segment interpolation: seg 0 step 4/8 -> 0.05 + 0.45 * (0.5 / 2) = 0.1625
    assert by_stage["stage1_denoise"][0][2] == pytest.approx(0.163, abs=1e-3)
    # encode maps just above the 0.03 dispatch fraction
    assert by_stage["encode"] == [(None, None, 0.04)]

    joined = "\n".join(
        rec.getMessage() for rec in caplog.records if rec.name == "ltx.runner"
    )
    assert "chain text encode started" in joined
    assert "chain stage-1 denoise [1/2] started (8 steps)" in joined
    assert "chain stage-1 denoise [1/2] 8/8 steps" in joined
    assert "chain stage-2 denoise [1/1] 3/3 steps" in joined


def test_unknown_stage_never_moves_the_fraction():
    events = [
        {"event": "progress", "stage": "tile", "index": 0, "total": 2},   # 0.7
        {"event": "progress", "stage": "mystery", "index": 0, "total": 1},
        {"event": "progress", "stage": "tile", "index": 1, "total": 2},   # 0.9
        {"event": "done"},
    ]
    fracs: list[float] = []
    be = _backend_with_events(events)
    be._read_worker_events(
        lambda step, total, frac, stage=None: fracs.append(frac),
        chain=True,
        prefix="chain",
    )
    assert fracs == [0.7, 0.7, 0.9]  # unknown stage repeats the last fraction


# ------------------------------------------------- F3: stage plumbing (additive)


def test_job_record_stage_reaches_job_response():
    from api.models import GenerateRequest
    from services.job_store import JobRecord

    rec = JobRecord("jid", GenerateRequest(prompt="x"))
    assert rec.to_response().stage is None  # additive default: absent -> None
    rec.stage = "stage1_denoise"
    assert rec.to_response().stage == "stage1_denoise"


# ------------------------------------ chain clip position plumbing (additive)


def test_chain_clip_position_reaches_callback_only_for_stage1_events():
    """Chain stage-1 events (per-step with a segment position + the coarse
    per-segment event) pass clip=/clip_count= keywords; every other event keeps
    its old call shape (recorded here as clip None)."""
    events = [
        {"event": "progress", "stage": "encode", "index": 0, "total": 1},
        {"event": "progress", "stage": "stage1_denoise", "index": 4, "total": 8,
         "outer_index": 0, "outer_total": 2, "it_s": 0.5},
        {"event": "progress", "stage": "stage1", "index": 0, "total": 2},
        {"event": "progress", "stage": "stage1_denoise", "index": 8, "total": 8,
         "outer_index": 1, "outer_total": 2, "it_s": 0.5},
        {"event": "progress", "stage": "stage1", "index": 1, "total": 2},
        # stage-2 outer position is a TILE, not a clip -- must stay clip-less.
        {"event": "progress", "stage": "stage2_denoise", "index": 3, "total": 3,
         "outer_index": 0, "outer_total": 1, "it_s": 0.4},
        {"event": "progress", "stage": "tile", "index": 0, "total": 1},
        {"event": "progress", "stage": "decode", "index": 0, "total": 1},
        {"event": "done", "seed_used": 7},
    ]
    calls: list[tuple] = []
    be = _backend_with_events(events)

    be._read_chain_events(
        lambda step, total, frac, stage=None, clip=None, clip_count=None:
            calls.append((stage, clip, clip_count))
    )

    assert calls == [
        ("encode", None, None),
        ("stage1_denoise", 1, 2),  # denoising clip 1 of 2
        ("stage1", 1, 2),          # clip 1 complete
        ("stage1_denoise", 2, 2),  # denoising clip 2 of 2
        ("stage1", 2, 2),          # clip 2 complete
        ("stage2_denoise", None, None),
        ("tile", None, None),
        ("decode", None, None),
    ]


def test_single_generate_never_passes_clip_position():
    events = [
        {"event": "progress", "stage": "stage1_denoise", "index": 4, "total": 8},
        {"event": "done", "seed_used": 1},
    ]
    kwargs_seen: list[dict] = []
    be = _backend_with_events(events)
    be._read_worker_events(
        lambda step, total, frac, stage=None, **kw: kwargs_seen.append(kw),
        chain=False,
        prefix="generate",
    )
    assert kwargs_seen == [{}]  # no clip keywords outside chain stage 1


def test_job_record_clip_reaches_job_response():
    from api.models import GenerateRequest
    from services.job_store import JobRecord

    rec = JobRecord("jid", GenerateRequest(prompt="x"))
    resp = rec.to_response()
    assert resp.clip is None and resp.clip_count is None  # additive default
    rec.clip, rec.clip_count = 2, 3
    resp = rec.to_response()
    assert resp.clip == 2 and resp.clip_count == 3
