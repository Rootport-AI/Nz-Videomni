"""Contract + parity tests for mcp_server/batch_planning.py and
mcp_server/tools/batch.py (W6).

The frame-suggestion arithmetic (``suggest_frames_for_audio``) is a literal
copy of ``gradio_ui.handlers.suggest_frames_for_audio`` -- that module imports
``gradio`` at package-init time, which ``mcp_server`` must never do (plan D2 /
module docstring). This is pinned by an exhaustive comparison against the real
thing below, as are ``raw_frame_count`` / ``over_frame_limit`` against
``gradio_ui.manifest`` (normal domain only); the row-scan conventions mirror
``gradio_ui.manifest.scan_wav_folder``.
"""

from __future__ import annotations

import os
import struct
import time
import wave
from pathlib import Path

import anyio
import httpx
import pytest
from mcp.server.fastmcp.exceptions import ToolError

from mcp_server import batch_planning
from mcp_server.client import BackendClient, set_client
from mcp_server.settings import Settings
from mcp_server.tools import batch

_DURATIONS = (0.1, 0.5, 1, 2, 3, 5, 6, 10, 19, 20, 30)
_FPS_VALUES = (24, 30, 23.976, 60)


def _make_wav(path: Path, *, seconds: float = 2.0, sr: int = 16000, channels: int = 1) -> Path:
    n = int(round(seconds * sr))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(struct.pack("<%dh" % (n * channels), *([0] * (n * channels))))
    return path


# --------------------------------------------------------------------- parity


def test_suggest_frames_for_audio_matches_gradio_ui_handlers_exhaustively():
    from gradio_ui.handlers import suggest_frames_for_audio as reference

    for dur in _DURATIONS:
        for fps in _FPS_VALUES:
            expected = reference(dur, fps)
            actual = batch_planning.suggest_frames_for_audio(dur, fps)
            assert actual == expected, (dur, fps, expected, actual)


# Normal domain only (fps > 0, max_frames >= 1): outside it the copies differ
# on purpose (batch_planning.raw_frame_count's docstring, PENDING_TASKS_CLOSED.md §3-191).
_PARITY_FPS = (24, 30, 23.976, 60, 29.97)
_PARITY_MAX_FRAMES = (9, 49, 481, 9999)


def test_raw_frame_count_matches_gradio_ui_manifest_exhaustively():
    from gradio_ui.manifest import raw_frame_count as reference

    for dur in _DURATIONS:
        for fps in _PARITY_FPS:
            expected = reference(dur, fps)
            actual = batch_planning.raw_frame_count(dur, fps)
            assert actual == expected, (dur, fps, expected, actual)


def test_over_frame_limit_matches_gradio_ui_manifest_exhaustively():
    from gradio_ui.manifest import over_frame_limit as reference

    for dur in _DURATIONS:
        for fps in _PARITY_FPS:
            for max_frames in _PARITY_MAX_FRAMES:
                expected = reference(dur, fps, max_frames)
                actual = batch_planning.over_frame_limit(dur, fps, max_frames)
                assert actual == expected, (dur, fps, max_frames, expected, actual)


def test_suggest_frames_for_audio_always_8n_plus_1_in_range():
    for dur in _DURATIONS:
        for fps in _FPS_VALUES:
            nf = batch_planning.suggest_frames_for_audio(dur, fps)
            assert 9 <= nf <= 481
            assert (nf - 1) % 8 == 0


# ------------------------------------------------------------------ plan_rows


def test_plan_rows_sorts_by_mtime_ascending(tmp_path):
    a = _make_wav(tmp_path / "a.wav")
    b = _make_wav(tmp_path / "b.wav")
    now = time.time()
    os.utime(a, (now - 10, now - 10))
    os.utime(b, (now - 100, now - 100))

    rows = batch_planning.plan_rows(tmp_path, 24.0)

    assert [r["filename"] for r in rows] == ["b.wav", "a.wav"]
    assert [r["index"] for r in rows] == [1, 2]


def test_plan_rows_non_wav_visible_skip_row(tmp_path):
    (tmp_path / "song.mp3").write_bytes(b"\x00\x01\x02\x03")

    rows = batch_planning.plan_rows(tmp_path, 24.0)

    assert len(rows) == 1
    assert rows[0]["filename"] == "song.mp3"
    assert rows[0]["skip_reason"] == "wav-only-alpha"
    assert rows[0]["suggested_num_frames"] is None
    assert rows[0]["duration_seconds"] == 0.0


def test_plan_rows_reserved_filenames_and_tmp_excluded(tmp_path):
    _make_wav(tmp_path / "voice.wav")
    (tmp_path / "batch_a2v_manifest.csv").write_text("queue,wav\n", encoding="utf-8")
    (tmp_path / "batch_a2v_manifest.autosave.csv").write_text("queue,wav\n", encoding="utf-8")
    (tmp_path / "scratch.wav.tmp").write_bytes(b"\x00")

    rows = batch_planning.plan_rows(tmp_path, 24.0)

    assert [r["filename"] for r in rows] == ["voice.wav"]


def test_plan_rows_long_wav_over_cap_skip(tmp_path):
    _make_wav(tmp_path / "long.wav", seconds=30.0)

    rows = batch_planning.plan_rows(tmp_path, 24.0)

    assert rows[0]["skip_reason"] == "over-cap"
    assert rows[0]["suggested_num_frames"] is None
    assert rows[0]["duration_seconds"] > 0


def test_plan_rows_max_frames_over_hard_cap_clamped_to_481(tmp_path):
    # A raw frame count just over the hard cap (481) must still be Skipped
    # even when the caller passes max_frames=9999 -- over_frame_limit() must
    # clamp to min(max_frames, 481) internally (mirrors
    # gradio_ui/manifest.py::over_frame_limit; DURATION values above the
    # server's hard cap are not a valid escape hatch).
    _make_wav(tmp_path / "long.wav", seconds=30.0)

    rows = batch_planning.plan_rows(tmp_path, 24.0, max_frames=9999)

    assert rows[0]["skip_reason"] == "over-cap"
    assert rows[0]["suggested_num_frames"] is None


def test_plan_rows_plannable_row_has_suggested_frames(tmp_path):
    _make_wav(tmp_path / "short.wav", seconds=2.0)

    rows = batch_planning.plan_rows(tmp_path, 24.0)

    assert rows[0]["skip_reason"] == ""
    assert rows[0]["suggested_num_frames"] is not None
    assert (rows[0]["suggested_num_frames"] - 1) % 8 == 0


def test_plan_rows_image_same_stem_match(tmp_path):
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()
    _make_wav(wav_dir / "clip01.wav")

    img_dir = tmp_path / "images"
    img_dir.mkdir()
    (img_dir / "clip01.png").write_bytes(b"\x89PNG\r\n")
    (img_dir / "other.png").write_bytes(b"\x89PNG\r\n")

    rows = batch_planning.plan_rows(wav_dir, 24.0, img_dir)

    assert rows[0]["image_path"] == str(img_dir / "clip01.png")


def test_plan_rows_image_none_when_no_match_or_no_dir(tmp_path):
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()
    _make_wav(wav_dir / "clip01.wav")

    rows_no_dir = batch_planning.plan_rows(wav_dir, 24.0)
    assert rows_no_dir[0]["image_path"] is None

    img_dir = tmp_path / "images"
    img_dir.mkdir()
    (img_dir / "unrelated.png").write_bytes(b"\x89PNG\r\n")
    rows_no_match = batch_planning.plan_rows(wav_dir, 24.0, img_dir)
    assert rows_no_match[0]["image_path"] is None


# ------------------------------------------------------------- plan_a2v_batch


@pytest.fixture(autouse=True)
def _reset_client():
    set_client(None)
    yield
    set_client(None)


def test_plan_a2v_batch_works_with_no_backend_and_says_it_planned_the_ltx_shape(tmp_path):
    # No backend to reach (a real socket to a port nothing listens on): the
    # plan still comes back, in the LTX shape, with a note saying /models was
    # not read.
    set_client(_unreachable_client(tmp_path))
    _make_wav(tmp_path / "a.wav", seconds=2.0)

    result = anyio.run(batch.plan_a2v_batch, str(tmp_path), 24.0)

    assert result["fps"] == 24.0
    assert result["wav_dir"] == str(tmp_path)
    assert result["counts"] == {"total": 1, "plannable": 1, "skipped": 0}
    assert result["rows"][0]["filename"] == "a.wav"
    assert "next_steps" in result and result["next_steps"]
    assert result["target"] == "submit_chain"
    assert result["num_frames_grid"] == {"step": 8, "offset": 1, "min": 9, "max": 481}
    assert result["rows"] == batch_planning.plan_rows(tmp_path, 24.0)
    assert "GET /models" in result["note"] and "LTX" in result["note"]
    assert "読め" not in result["note"]   # what was found, not a claim it was unread


def test_plan_a2v_batch_counts_mixed_rows(tmp_path):
    set_client(_unreachable_client(tmp_path))  # plan_a2v_batch reads GET /models: never a live backend
    _make_wav(tmp_path / "ok.wav", seconds=2.0)
    (tmp_path / "bad.mp3").write_bytes(b"\x00")
    _make_wav(tmp_path / "toolong.wav", seconds=30.0)

    result = anyio.run(batch.plan_a2v_batch, str(tmp_path), 24.0)

    assert result["counts"] == {"total": 3, "plannable": 1, "skipped": 2}


def test_plan_a2v_batch_missing_wav_dir_raises():
    with pytest.raises(ToolError) as exc_info:
        anyio.run(batch.plan_a2v_batch, "S:/does-not-exist-xyz-mcp-test", 24.0)

    assert "WAV_DIR_NOT_FOUND" in str(exc_info.value)


def test_plan_a2v_batch_missing_image_dir_raises(tmp_path):
    _make_wav(tmp_path / "a.wav", seconds=2.0)

    with pytest.raises(ToolError) as exc_info:
        anyio.run(batch.plan_a2v_batch, str(tmp_path), 24.0, "S:/no-such-image-dir-xyz")

    assert "IMAGE_DIR_NOT_FOUND" in str(exc_info.value)


# ------------------------------------------- the send target from GET /models
#
# plan_a2v_batch reads GET /models once: a base model serving
# constraints.source_audio (MiniMax H3) gets the single-generate A2V plan on its
# own grid and frame rate (the operation panel's useBatchForm.ts H3 branch);
# anything else, or a listing that cannot be read, the LTX plan as before.

#: MiniMax H3's served num_frames grid (17n+5, 22..481).
_H3_GRID = {"step": 17, "offset": 5, "min": 22, "max": 481}


def _unreachable_client(tmp_path: Path) -> BackendClient:
    """A real-socket client to a port nothing listens on (no backend at all)."""
    return BackendClient(Settings(base_url="http://127.0.0.1:1", api_key=None, output_dir=tmp_path))


def _models_client(captured: dict, models) -> BackendClient:
    """GET /models -> ``models`` (None = an error envelope); counts the calls."""
    captured.setdefault("calls", [])

    def handler(request: httpx.Request) -> httpx.Response:
        captured["calls"].append((request.method, request.url.path.removeprefix("/api/v1")))
        if models is None:
            return httpx.Response(500, json={"error": {"code": "INTERNAL", "message": "boom"}})
        return httpx.Response(200, json=models)

    settings = Settings(base_url="http://testserver", api_key=None, output_dir=Path("."))
    return BackendClient(settings, transport=httpx.MockTransport(handler))


def _listing(constraints: dict) -> dict:
    return {"base_models": [{"id": "Active", "active": True, "constraints": constraints}]}


def _h3_listing() -> dict:
    from services.engines.h3 import adapter as h3

    return _listing(h3.REQUEST_RULES.constraints())


def _ltx_listing() -> dict:
    from services.engines.ltx.request_rules import LTX_REQUEST_RULES

    return _listing(LTX_REQUEST_RULES.constraints())


def test_plan_rows_on_the_h3_grid(tmp_path):
    _make_wav(tmp_path / "a_short.wav", seconds=0.5)
    _make_wav(tmp_path / "b_two.wav", seconds=2.0)
    _make_wav(tmp_path / "c_five.wav", seconds=5.0)
    _make_wav(tmp_path / "d_long.wav", seconds=30.0)
    (tmp_path / "e.mp3").write_bytes(b"\x00")
    now = time.time()
    for i, name in enumerate(("a_short.wav", "b_two.wav", "c_five.wav", "d_long.wav", "e.mp3")):
        os.utime(tmp_path / name, (now - 100 + i, now - 100 + i))

    rows = batch_planning.plan_rows(tmp_path, 24.0, grid=_H3_GRID)

    # The largest 17n+5 the audio covers at 24 fps (h3_client_math), never under
    # 22 (a too-short audio is the server's 422, as on the panel); 30 s is past
    # 481 uncapped (719) -> over-cap; the mp3 cannot be measured.
    assert [(r["filename"], r["suggested_num_frames"], r["skip_reason"]) for r in rows] == [
        ("a_short.wav", 22, ""),
        ("b_two.wav", 39, ""),
        ("c_five.wav", 107, ""),
        ("d_long.wav", None, "over-cap"),
        ("e.mp3", None, "wav-only-alpha"),
    ]
    # max_frames caps the uncapped count (107 > 100), and never past the grid's max.
    capped = batch_planning.plan_rows(tmp_path, 24.0, max_frames=100, grid=_H3_GRID)
    assert capped[2]["skip_reason"] == "over-cap"
    assert batch_planning.plan_rows(tmp_path, 24.0, max_frames=9999, grid=_H3_GRID)[3]["skip_reason"] == (
        "over-cap"
    )


def test_plan_rows_on_the_h3_grid_is_the_shared_modules_arithmetic(tmp_path):
    import h3_client_math

    for dur in _DURATIONS:
        wav_dir = tmp_path / f"d{dur}"
        wav_dir.mkdir()
        _make_wav(wav_dir / "x.wav", seconds=dur)
        (row,) = batch_planning.plan_rows(wav_dir, 24.0, grid=_H3_GRID)
        measured = row["duration_seconds"]
        raw = h3_client_math.suggest_frames_for_single_audio(measured, 24.0, {**_H3_GRID, "max": float("inf")})
        if raw > 481:
            assert row["skip_reason"] == "over-cap", dur
        else:
            assert row["suggested_num_frames"] == h3_client_math.suggest_frames_for_single_audio(
                measured, 24.0, _H3_GRID), dur
            assert (row["suggested_num_frames"] - 5) % 17 == 0, dur


def test_plan_a2v_batch_on_h3_plans_submit_generate(tmp_path):
    _make_wav(tmp_path / "a.wav", seconds=2.0)
    captured: dict = {}
    set_client(_models_client(captured, _h3_listing()))

    # The given fps is put into the served frame_rate (24 fixed on H3).
    result = anyio.run(batch.plan_a2v_batch, str(tmp_path), 30.0)

    assert captured["calls"] == [("GET", "/models")]
    assert result["target"] == "submit_generate"
    assert result["num_frames_grid"] == _H3_GRID
    assert result["fps"] == 24.0
    assert result["rows"][0]["suggested_num_frames"] == 39
    assert result["rows"] == batch_planning.plan_rows(tmp_path, 24.0, grid=_H3_GRID)
    assert "submit_generate(" in result["next_steps"] and "source_audio_id=audio_id" in result["next_steps"]
    assert "submit_chain(" not in result["next_steps"]
    assert "note" not in result


def test_plan_a2v_batch_on_ltx_plans_submit_chain_as_before(tmp_path):
    _make_wav(tmp_path / "a.wav", seconds=2.0)
    captured: dict = {}
    set_client(_models_client(captured, _ltx_listing()))

    result = anyio.run(batch.plan_a2v_batch, str(tmp_path), 30.0)

    assert captured["calls"] == [("GET", "/models")]
    assert result["target"] == "submit_chain"
    assert result["num_frames_grid"] == {"step": 8, "offset": 1, "min": 9, "max": 481}
    assert result["fps"] == 30.0
    assert result["rows"] == batch_planning.plan_rows(tmp_path, 30.0)
    assert result["next_steps"] == batch._NEXT_STEPS
    assert "frame_rate=fps" in result["next_steps"]  # the plan's fps reaches the chain's frame_rate
    assert "note" not in result


def test_plan_a2v_batch_with_an_unreadable_listing_plans_the_ltx_shape_with_a_note(tmp_path):
    _make_wav(tmp_path / "a.wav", seconds=2.0)
    captured: dict = {}
    set_client(_models_client(captured, None))

    result = anyio.run(batch.plan_a2v_batch, str(tmp_path), 24.0)

    assert captured["calls"] == [("GET", "/models")]
    assert result["target"] == "submit_chain"
    assert result["rows"] == batch_planning.plan_rows(tmp_path, 24.0)
    assert "GET /models" in result["note"]


def test_plan_a2v_batch_checks_the_folders_before_reading_the_listing(tmp_path):
    captured: dict = {}
    set_client(_models_client(captured, _h3_listing()))
    with pytest.raises(ToolError):
        anyio.run(batch.plan_a2v_batch, "S:/does-not-exist-xyz-mcp-test", 24.0)
    assert captured["calls"] == []


def test_plan_a2v_batch_through_the_real_app_on_h3(three_family_client, tmp_path):
    client = three_family_client
    assert client.post("/api/v1/pipeline/load", json={"base_model": "MiniMaxH3"}).status_code == 200
    settings = Settings(base_url="http://testserver", api_key=None, output_dir=tmp_path)
    set_client(BackendClient(settings, transport=httpx.ASGITransport(app=client.app)))
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()
    _make_wav(wav_dir / "a.wav", seconds=5.0)

    result = anyio.run(batch.plan_a2v_batch, str(wav_dir), 24.0)

    assert (result["target"], result["fps"]) == ("submit_generate", 24.0)
    assert result["num_frames_grid"] == _H3_GRID
    assert result["rows"][0]["suggested_num_frames"] == 107
