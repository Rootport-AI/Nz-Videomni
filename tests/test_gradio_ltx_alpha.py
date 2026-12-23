"""Gradio catch-up on LTX (台帳 1-316), stage 4: Alpha Gen in the LTX Edit tab.

``gradio_ui/ltx_alpha.py`` builds ``POST /generate/alpha``'s body the way the
operation panel's Alpha Gen panel does (``useAlphaGenForm.ts``), with the
source uploaded whole, the start sent as ``window_start_sec`` and the tab's
seed; its three exits call ``POST /jobs/{id}/alpha/rgba``, ``POST
/jobs/{id}/alpha/chroma`` and ``GET /jobs/{id}/matte`` as the job card's
controls do (``AlphaControls.tsx``), on the tab's Job ID.
``gradio_ui/ltx_edit_ui.py`` places the area as the tab's fourth accordion,
closed by ``feature_scope.py``'s ``alpha_gen`` row (LTX 2.3 and MiniMax H3 name
the feature).

Each expected body names the TypeScript test it is copied from (tests and line
numbers as of b485f614, before the panel's test cleanup of 2026-12-22).
MockTransport for the bodies and the exits; a local fixture (LTX 2.3 and LTX
2.5 on the mock backend with ``alpha-gen`` registered:
tests/test_generate_alpha_api.py's ``_build``) for the acceptance;
``three_family_client`` for the gating. No GPU.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import get_args

import gradio as gr
import httpx
import pytest

from api.models import (
    ALPHA_CHROMA_COLORS as SERVER_CHROMA_COLORS,
    AlphaChromaColor,
    AlphaChromaRequest,
    AlphaGenRequest,
    AlphaRgbaRequest,
    AlphaThresholds,
)
from gradio_ui import build_ui
from gradio_ui.api_client import ApiClient
from gradio_ui.constraints import LTX_CONSTRAINTS
from gradio_ui.feature_scope import FEATURE_UI, GATED_CONTROLS, RESET_VALUES, hidden_controls
from gradio_ui.formatting import format_api_error
from gradio_ui.generation_shared import GENERATION_SETTINGS_FIELDS, NAG_FIELDS, TAIL_LENGTH
from gradio_ui.i18n import LABELS
from gradio_ui.ltx_alpha import (
    ALPHA_CHROMA_COLOR_DEFAULT,
    ALPHA_CHROMA_COLORS,
    ALPHA_FRAMES_DEFAULT,
    ALPHA_FRAMES_MAX,
    ALPHA_FRAMES_MIN,
    ALPHA_SETTINGS_KEYS,
    LTX_ALPHA_COMMON_FIELDS,
    LTX_ALPHA_FIELDS,
    OPAQUE_THRESHOLD_DEFAULT,
    TRANSPARENT_THRESHOLD_DEFAULT,
    build_ltx_alpha_payload,
    make_ltx_alpha_chroma_handler,
    make_ltx_alpha_handler,
    make_ltx_alpha_matte_handler,
    make_ltx_alpha_rgba_handler,
    read_ltx_alpha_form,
)
from test_gradio_h3_edit import H3_SCOPE, NAG, NO_WEIGHTS, SETTINGS
from test_gradio_h3_edit import _components_under, _dep
from test_gradio_h3_edit import _file as _stub_file
from test_gradio_h3_scope import _activate_h3, _demo_against, _gated
from test_inpaint_api import _write_source_mp4

_BASE = "http://testserver"
_HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not on PATH")

LTX23_SCOPE = {"engine_family": "ltx", "constraints": LTX_CONSTRAINTS}
LTX25_SCOPE = {"engine_family": "ltx25", "constraints": LTX_CONSTRAINTS}

#: The tab's seed at its default, and the area's controls at theirs (the video
#: is filled per test).
COMMON = {"seed": -1}
AREA = {"video": None, "start_sec": 0, "frames": 81, "light_mode": False}
#: The panel's body with every Settings value at its default
#: (useAlphaGenForm.test.tsx 289-295).
DEFAULT_BODY = {"reference_video_id": "vid-1", "window_start_sec": 0, "num_frames": 81,
                "seed": -1, "light_mode": False}


def _values(*, common=None, area=None, nag=None, settings=None, scope=LTX25_SCOPE,
            weights=NO_WEIGHTS, lang="en") -> list:
    """The generate wiring's values, built from the name constants."""
    c = {**COMMON, **(common or {})}
    a = {**AREA, **(area or {})}
    n = {**NAG, **(nag or {})}
    s = {**SETTINGS, **(settings or {})}
    return ([c[k] for k in LTX_ALPHA_COMMON_FIELDS]
            + [a[k] for k in LTX_ALPHA_FIELDS]
            + [n[k] for k in NAG_FIELDS]
            + [scope, weights, lang, 0.01, 1]
            + [s[k] for k in GENERATION_SETTINGS_FIELDS])


def _body(**kw) -> dict:
    return build_ltx_alpha_payload(read_ltx_alpha_form(_values(**kw)), "vid-1")


# ------------------------------------------------- 1. the body is the panel's ---


def test_1_the_default_body_is_the_panels():
    body = _body()
    assert body == DEFAULT_BODY
    assert list(body) == list(DEFAULT_BODY)
    assert "frame_rate" not in body
    AlphaGenRequest.model_validate(body)


def test_1_only_the_six_pass_through_settings_ride_off_their_defaults():
    # useAlphaGenForm.test.tsx 446-474: keep_resident at its default, vae_mode
    # and embed_mp4_metadata are not keys of the endpoint.
    body = _body(settings={"attention_backend": "sdpa", "block_swap_prefetch": False,
                           "keep_resident": False, "fused_gguf_dequant_kernel": False,
                           "vae_mode": "prune_vaed", "keep_resident_embeddings": True,
                           "embed_mp4_metadata": False})
    assert body == {**DEFAULT_BODY, "attention_backend": "sdpa", "block_swap_prefetch": False,
                    "keep_resident_embeddings": True, "fused_gguf_dequant_kernel": False}
    # useAlphaGenForm.test.tsx 429-443: the conditioning cache only when on.
    assert _body(settings={"keep_text_conditioning": True})["keep_text_conditioning"] is True
    assert "keep_text_conditioning" not in _body(settings={"keep_text_conditioning": False})
    # All six on: the panel's order, which is the endpoint's.
    body = _body(settings={"attention_backend": "sdpa", "block_swap_prefetch": False,
                           "keep_resident": True, "keep_resident_embeddings": True,
                           "fused_gguf_dequant_kernel": False, "keep_text_conditioning": True})
    assert list(body)[len(DEFAULT_BODY):] == list(ALPHA_SETTINGS_KEYS)
    assert list(AlphaGenRequest.model_fields)[len(DEFAULT_BODY):] == list(ALPHA_SETTINGS_KEYS)
    AlphaGenRequest.model_validate(body)


def test_1_no_other_key_rides():
    """The MiniMax H3 controls, the Dynamic Prompts boxes and Negative take no
    part (the endpoint has no such field)."""
    body = _body(settings={"vram16_mode": False, "spark_h3": True, "keep_reference_latents": True,
                           "te_combined_read": True, "dynamic_prompts_enabled": True,
                           "vae_mode": "prune_vaed", "embed_mp4_metadata": False},
                 nag={"nag_enabled": True})
    assert body == DEFAULT_BODY
    assert set(_body(settings={"attention_backend": "sdpa"})) <= set(AlphaGenRequest.model_fields)


def test_1_the_window_the_seed_and_light_mode_ride_as_typed():
    # useAlphaGenForm.test.tsx 351-365: the whole file goes up and the start
    # rides as window_start_sec. The tab's seed is sent (the panel sends -1).
    body = _body(common={"seed": 1234},
                 area={"start_sec": 2.5, "frames": 145, "light_mode": True})
    assert body == {"reference_video_id": "vid-1", "window_start_sec": 2.5, "num_frames": 145,
                    "seed": 1234, "light_mode": True}
    AlphaGenRequest.model_validate(body)
    # Unreadable values: the start from the head, the seed random, the frame
    # count 0 for the server's 422.
    body = _body(common={"seed": None}, area={"start_sec": None, "frames": None})
    assert (body["window_start_sec"], body["seed"], body["num_frames"]) == (0.0, -1, 0)


def test_1_the_constants_are_the_servers_and_the_panels():
    field = AlphaGenRequest.model_fields["num_frames"]
    bounds = {type(m).__name__: m for m in field.metadata}
    assert (bounds["Ge"].ge, bounds["Le"].le) == (ALPHA_FRAMES_MIN, ALPHA_FRAMES_MAX) == (9, 145)
    assert ALPHA_FRAMES_DEFAULT == 81 and (ALPHA_FRAMES_DEFAULT - 1) % 8 == 0
    assert (TRANSPARENT_THRESHOLD_DEFAULT, OPAQUE_THRESHOLD_DEFAULT) == (
        AlphaThresholds.model_fields["transparent_threshold"].default,
        AlphaThresholds.model_fields["opaque_threshold"].default) == (7, 248)
    # jobs/alphaColors.ts: the order shown and the default.
    assert ALPHA_CHROMA_COLORS == tuple(SERVER_CHROMA_COLORS) == (
        "white", "red", "yellow", "green", "aqua", "blue", "magenta", "black")
    assert set(ALPHA_CHROMA_COLORS) == set(get_args(AlphaChromaColor))
    assert ALPHA_CHROMA_COLOR_DEFAULT == "green"


# --------------------------------------------------------------- 2. the send ---


def _generate_api(captured: dict, *, status: int = 202, error=None) -> ApiClient:
    """The upload answers ``vid-1`` and records its query; the send is
    recorded and answered ``status``; a 202 job is completed on the first
    poll and its video is a few bytes."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        captured.setdefault("calls", []).append((request.method, path))
        if path.endswith("/upload/video"):
            captured.setdefault("uploads", []).append(dict(request.url.params))
            return httpx.Response(200, json={"video_id": "vid-1"})
        if path.endswith("/generate/alpha"):
            captured["body"] = json.loads(request.content)
            if status >= 400:
                return httpx.Response(status, json=error or {})
            return httpx.Response(status, json={"job_id": "job-1", "status": "queued"})
        if path.endswith("/jobs/job-1"):
            return httpx.Response(200, json={"job_id": "job-1", "status": "completed"})
        if path.endswith("/jobs/job-1/video"):
            return httpx.Response(200, content=b"matte-preview")
        return httpx.Response(404, json={})

    return ApiClient(_BASE, client=httpx.Client(transport=httpx.MockTransport(handler)))


def _run(api, values) -> list:
    return list(make_ltx_alpha_handler(api)(*values))


def test_2_the_source_goes_up_whole_and_the_job_runs_to_its_preview(tmp_path):
    captured: dict = {}
    src = _stub_file(tmp_path / "src.mp4")
    out = _run(_generate_api(captured), _values(area={"video": src, "start_sec": 2.5}))
    en = LABELS["en"]
    # No max_frames and no trim: the server cuts from window_start_sec.
    assert captured["uploads"] == [{}]
    assert captured["body"] == {**DEFAULT_BODY, "window_start_sec": 2.5}
    assert [c for c in captured["calls"] if c[0] == "POST"] == [
        ("POST", "/api/v1/upload/video"), ("POST", "/api/v1/generate/alpha")]
    assert out[0] == (en["v2v_msg_uploading"], "", None)
    assert out[1] == (en["msg_job_started"].format(mode="Alpha Gen", job_id="job-1"),
                      "job-1", None)
    last_line, job_id, video = out[-1]
    assert last_line.startswith("Completed") and job_id == "job-1"
    assert Path(video).read_bytes() == b"matte-preview"


def test_2_negative_on_without_text_does_not_stop_it(tmp_path):
    """Alpha Gen sends no negative prompt, so the Negative accordion's own
    check (the other areas') is not its."""
    captured: dict = {}
    src = _stub_file(tmp_path / "src.mp4")
    _run(_generate_api(captured, status=409),
         _values(area={"video": src}, nag={"nag_enabled": True, "negative_prompt": "  "}))
    assert captured["body"] == DEFAULT_BODY


def test_2_a_missing_source_sends_and_uploads_nothing():
    captured: dict = {}
    with pytest.warns(UserWarning):
        out = _run(_generate_api(captured), _values())
    assert out == [(LABELS["en"]["h3e_msg_video_required"], "", None)]
    assert "calls" not in captured


def test_2_busy_and_a_refusal_are_the_servers_lines(tmp_path):
    src = _stub_file(tmp_path / "src.mp4")
    out = _run(_generate_api({}, status=409), _values(area={"video": src}))
    assert out[-1] == (LABELS["en"]["msg_job_busy"], "", None)
    error = {"error": {"code": "FEATURE_UNSUPPORTED", "message": "Feature unsupported",
                       "detail": "Alpha Gen runs on LTX 2.5 only."}}
    out = _run(_generate_api({}, status=422, error=error), _values(area={"video": src}))
    assert out[-1] == (format_api_error(error, "en"), "", None)
    assert len(out) == 2


# --------------------------------------------------------------- 3. the exits ---


def _answer(kind: str, body: dict) -> dict:
    """``AlphaOutputResponse`` for ``body``."""
    return {"job_id": "job-1", "kind": kind, "color": body.get("color"),
            "transparent_threshold": body["transparent_threshold"],
            "opaque_threshold": body["opaque_threshold"],
            "path": f"outputs/job-1/{kind}", "reused": False}


def _exit_api(captured: dict, *, post_error=None, get_error=None,
              raise_on_post: bool = False) -> ApiClient:
    """A POST answers ``_answer`` (or ``post_error`` with 422), a GET answers
    its own path as the file's bytes (or ``get_error`` with 404). Every call,
    every body and every POST's read timeout is recorded."""

    def handler(request: httpx.Request) -> httpx.Response:
        method, path = request.method, request.url.path
        captured.setdefault("calls", []).append((method, path))
        if method == "POST":
            if raise_on_post:
                raise httpx.ConnectError("refused", request=request)
            body = json.loads(request.content)
            captured.setdefault("bodies", []).append(body)
            captured.setdefault("timeouts", []).append(request.extensions["timeout"]["read"])
            if post_error is not None:
                return httpx.Response(422, json=post_error)
            return httpx.Response(200, json=_answer(path.rsplit("/", 1)[-1], body))
        if get_error is not None:
            return httpx.Response(404, json=get_error)
        return httpx.Response(200, content=path.encode())

    return ApiClient(_BASE, client=httpx.Client(transport=httpx.MockTransport(handler)))


_JOB = "/api/v1/jobs/job-1"


def test_3_the_transparent_video_posts_the_thresholds_then_fetches_both_files():
    captured: dict = {}
    out = list(make_ltx_alpha_rgba_handler(_exit_api(captured))("job-1", 7, 248, "en"))
    # AlphaControls.test.tsx 155: the default thresholds.
    assert captured["bodies"] == [{"transparent_threshold": 7, "opaque_threshold": 248}]
    AlphaRgbaRequest.model_validate(captured["bodies"][0])
    assert captured["calls"] == [("POST", f"{_JOB}/alpha/rgba"), ("GET", f"{_JOB}/alpha/preview"),
                                 ("GET", f"{_JOB}/alpha/rgba")]
    assert captured["timeouts"] == [120]
    en = LABELS["en"]
    assert out[0] == (en["lta_msg_making"], None, None)
    line, preview, mov = out[-1]
    assert line == en["lta_msg_rgba_done"].format(transparent=7, opaque=248)
    assert Path(preview).suffix == ".mp4" and Path(mov).suffix == ".mov"
    assert Path(preview).read_bytes() == f"{_JOB}/alpha/preview".encode()
    assert Path(mov).read_bytes() == f"{_JOB}/alpha/rgba".encode()
    # AlphaControls.test.tsx 181: a moved threshold.
    captured = {}
    list(make_ltx_alpha_rgba_handler(_exit_api(captured))(" job-1 ", 20, 248.0, "en"))
    assert captured["bodies"] == [{"transparent_threshold": 20, "opaque_threshold": 248}]


def test_3_the_fill_posts_the_color_then_fetches_its_mp4():
    captured: dict = {}
    out = list(make_ltx_alpha_chroma_handler(_exit_api(captured))("job-1", "green", 7, 248, "ja"))
    # AlphaControls.test.tsx 220-224: the color first, then the thresholds.
    assert captured["bodies"] == [{"color": "green", "transparent_threshold": 7,
                                   "opaque_threshold": 248}]
    assert list(captured["bodies"][0]) == ["color", "transparent_threshold", "opaque_threshold"]
    AlphaChromaRequest.model_validate(captured["bodies"][0])
    assert captured["calls"] == [("POST", f"{_JOB}/alpha/chroma"),
                                 ("GET", f"{_JOB}/alpha/chroma/green")]
    assert captured["timeouts"] == [120]
    line, preview, file = out[-1]
    assert line == LABELS["ja"]["lta_msg_chroma_done"].format(color="green", transparent=7,
                                                              opaque=248)
    assert preview == file and Path(file).suffix == ".mp4"
    assert Path(file).read_bytes() == f"{_JOB}/alpha/chroma/green".encode()
    # AlphaControls.test.tsx 248-252: another color and thresholds.
    captured = {}
    list(make_ltx_alpha_chroma_handler(_exit_api(captured))("job-1", "blue", 0, 255, "en"))
    assert captured["bodies"] == [{"color": "blue", "transparent_threshold": 0,
                                   "opaque_threshold": 255}]


def test_3_the_matte_is_one_download_and_empties_the_preview():
    captured: dict = {}
    line, preview, mkv = make_ltx_alpha_matte_handler(_exit_api(captured))("job-1", "en")
    assert captured["calls"] == [("GET", f"{_JOB}/matte")]
    assert line == LABELS["en"]["lta_msg_matte_done"]
    # The last exit's checkerboard or fill does not stay beside the matte.
    assert preview is None
    assert Path(mkv).suffix == ".mkv" and Path(mkv).read_bytes() == f"{_JOB}/matte".encode()


@pytest.mark.parametrize("job_id", [None, "", "   "])
def test_3_an_empty_job_id_calls_nothing(job_id):
    expected = LABELS["en"]["lta_msg_no_job"]
    captured: dict = {}
    api = _exit_api(captured)
    with pytest.warns(UserWarning):
        assert list(make_ltx_alpha_rgba_handler(api)(job_id, 7, 248, "en")) == [
            (expected, None, None)]
        assert list(make_ltx_alpha_chroma_handler(api)(job_id, "green", 7, 248, "en")) == [
            (expected, None, None)]
        assert make_ltx_alpha_matte_handler(api)(job_id, "en") == (expected, None, None)
    assert "calls" not in captured


def test_3_the_servers_refusals_are_shown_as_they_are():
    not_alpha = {"error": {"code": "JOB_NOT_ALPHA", "message": "Not an Alpha Gen job",
                           "detail": "job-1 is not an Alpha Gen job."}}
    captured: dict = {}
    out = list(make_ltx_alpha_rgba_handler(_exit_api(captured, post_error=not_alpha))(
        "job-1", 7, 248, "en"))
    assert out[-1] == (format_api_error(not_alpha, "en"), None, None)
    assert [c[0] for c in captured["calls"]] == ["POST"]          # no download
    out = list(make_ltx_alpha_chroma_handler(_exit_api({}, post_error=not_alpha))(
        "job-1", "green", 7, 248, "en"))
    assert out[-1] == (format_api_error(not_alpha, "en"), None, None)
    # A download's error status: its envelope, not the exception text.
    not_ready = {"error": {"code": "VIDEO_NOT_READY", "message": "Video not ready"}}
    assert make_ltx_alpha_matte_handler(_exit_api({}, get_error=not_ready))("job-1", "en") == (
        format_api_error(not_ready, "en"), None, None)
    out = list(make_ltx_alpha_rgba_handler(_exit_api({}, get_error=not_ready))(
        "job-1", 7, 248, "en"))
    assert out[-1] == (format_api_error(not_ready, "en"), None, None)
    # No answer at all: the exception.
    out = list(make_ltx_alpha_rgba_handler(_exit_api({}, raise_on_post=True))(
        "job-1", 7, 248, "en"))
    assert out[-1][0].startswith(LABELS["en"]["lta_msg_failed"].format(err=""))


# ------------------------------------------------- 4. accepted by the server ---


@pytest.fixture()
def ltx_alpha_client(tmp_path):
    """LTX 2.3 and LTX 2.5 on the mock backend with the ``alpha-gen`` adapter
    registered (the shared fixtures register none): the world of
    tests/test_generate_alpha_api.py's ``alpha_client``. Starts on LTX 2.5."""
    from fastapi.testclient import TestClient

    from test_generate_alpha_api import _activate_25, _build

    app = _build(tmp_path)
    with TestClient(app) as client:
        client.app_context = app.state.context  # type: ignore[attr-defined]
        _activate_25(client)
        yield client


@needs_ffmpeg
def test_4_ltx25_takes_the_matte_and_the_three_exits_answer(ltx_alpha_client, tmp_path):
    client = ltx_alpha_client
    src = tmp_path / "src.mp4"
    _write_source_mp4(src, 320, 256, 33, fps=24)
    api = ApiClient(_BASE, client=client)
    out = _run(api, _values(common={"seed": 1234},
                            area={"video": str(src), "start_sec": 0.5, "frames": 9}))
    assert out[-1][0].startswith("Completed"), out[-1]
    job_id = out[-1][1]
    job = client.get(f"/api/v1/jobs/{job_id}").json()
    assert job["matte"] is True
    request = job["request"]
    assert (request["num_frames"], request["seed"]) == (9, 1234)
    assert request["alpha_gen"]["window_start_sec"] == 0.5
    job_dir = client.app_context.config.output_dir / job_id
    meta = json.loads((job_dir / "metadata.json").read_text("utf-8"))
    assert meta["alpha_gen"]["window_start_frame"] == 12          # 0.5 s at 24 fps
    assert Path(out[-1][2]).read_bytes() == (job_dir / "output.mp4").read_bytes()

    line, preview, mov = list(make_ltx_alpha_rgba_handler(api)(job_id, 7, 248, "en"))[-1]
    assert line == LABELS["en"]["lta_msg_rgba_done"].format(transparent=7, opaque=248)
    assert Path(mov).read_bytes() == (job_dir / "rgba.mov").read_bytes()
    assert Path(preview).read_bytes() == (job_dir / "alpha_preview.mp4").read_bytes()
    line, video, file = list(make_ltx_alpha_chroma_handler(api)(
        job_id, "magenta", 0, 255, "en"))[-1]
    assert line.startswith("Made the video filled with magenta"), line
    assert Path(file).read_bytes() == (job_dir / "chroma_magenta.mp4").read_bytes()
    line, preview, mkv = make_ltx_alpha_matte_handler(api)(job_id, "en")
    assert preview is None and Path(mkv).read_bytes() == (job_dir / "matte.mkv").read_bytes()


@needs_ffmpeg
def test_4_ltx23_refuses_it_and_no_job_is_made(ltx_alpha_client, tmp_path):
    client = ltx_alpha_client
    r = client.post("/api/v1/pipeline/load", json={"base_model": "LTX23"})
    assert r.status_code == 200, r.text
    src = tmp_path / "src.mp4"
    _write_source_mp4(src, 320, 256, 9, fps=24)
    before = len(client.get("/api/v1/jobs").json())
    out = _run(ApiClient(_BASE, client=client),
               _values(scope=LTX23_SCOPE, area={"video": str(src), "frames": 9}))
    assert out[-1][1] == "" and "FEATURE_UNSUPPORTED" in out[-1][0], out[-1]
    assert len(client.get("/api/v1/jobs").json()) == before
    # An exit on a job that is not Alpha Gen's: the server's refusal.
    line, preview, mkv = make_ltx_alpha_matte_handler(ApiClient(_BASE, client=client))(
        "nope", "en")
    assert preview is None and mkv is None and line == format_api_error(client.get(
        "/api/v1/jobs/nope/matte").json(), "en")


# --------------------------------------------------- 5. closed off LTX 2.5 ---


def test_5_the_feature_row_closes_the_area_and_writes_no_value():
    assert FEATURE_UI["alpha_gen"] == ("ltx_alpha_accordion",)
    assert RESET_VALUES["ltx_alpha_accordion"] is None
    assert hidden_controls(["alpha_gen"]) == {"ltx_alpha_accordion"}
    demo = build_ui(_BASE, api_key=None)
    outputs = list(_dep(demo, "refresh_model_dropdowns").outputs)
    by_control = dict(zip(GATED_CONTROLS, outputs[-len(GATED_CONTROLS):]))
    assert by_control["ltx_alpha_accordion"] is demo.ltx_edit.alpha.accordion


def test_5_ltx23_and_h3_hide_it_and_ltx25_shows_it(three_family_client):
    demo = _demo_against(three_family_client)
    shown = {"__type__": "update", "visible": True}
    hidden = {"__type__": "update", "visible": False}
    updates = demo.refresh_model_dropdowns("en", warn=False)      # LTX 2.3
    assert _gated(updates, "ltx_alpha_accordion") == hidden
    r = three_family_client.post("/api/v1/pipeline/load", json={"base_model": "LTX25"})
    assert r.status_code == 200, r.text
    assert _gated(demo.refresh_model_dropdowns("en", warn=False), "ltx_alpha_accordion") == shown
    _activate_h3(three_family_client)
    assert _gated(demo.refresh_model_dropdowns("en", warn=False), "ltx_alpha_accordion") == hidden
    # The tab's own scope wiring is as it was (the three areas only).
    e = demo.ltx_edit
    assert list(_dep(demo, "ltx_edit_on_scope").outputs) == [
        e.tab, e.accordions["retake"], e.accordions["outpaint"], e.accordions["inpaint"]]
    assert list(e.fns["on_scope"](H3_SCOPE))[0] == hidden


# --------------------------------------------------- 6. the area's structure ---


def test_6_the_area_is_the_tabs_fourth_with_the_panels_defaults():
    demo = build_ui(_BASE, api_key=None)
    e = demo.ltx_edit
    a = e.alpha
    accordions = [b for b in _components_under(e.tab) if isinstance(b, gr.Accordion)]
    assert accordions == [e.accordions["retake"], e.accordions["outpaint"],
                          e.accordions["inpaint"], a.accordion]
    assert a.accordion.visible is not False                       # built shown
    under = _components_under(a.accordion)
    for control in (*a.fields.values(), a.button, a.transparent, a.opaque, a.color,
                    a.rgba_button, a.chroma_button, a.matte_button, a.message, a.preview,
                    a.file):
        assert control in under
    frames = a.fields["frames"]
    assert (frames.minimum, frames.maximum, frames.step, frames.value) == (9, 145, 8, 81)
    assert a.fields["start_sec"].value == 0 and a.fields["light_mode"].value is False
    assert (a.transparent.minimum, a.transparent.maximum, a.transparent.value) == (0, 255, 7)
    assert (a.opaque.minimum, a.opaque.maximum, a.opaque.value) == (0, 255, 248)
    assert [v for _l, v in a.color.choices] == list(ALPHA_CHROMA_COLORS)
    assert a.color.value == "green"
    assert a.file.interactive is False


def test_6_the_generate_wiring_takes_the_tabs_seed_and_writes_the_tabs_outputs():
    demo = build_ui(_BASE, api_key=None)
    e = demo.ltx_edit
    dep = _dep(demo, "ltx_alpha_generate")
    ins = list(dep.inputs)
    n_own = len(LTX_ALPHA_COMMON_FIELDS) + len(LTX_ALPHA_FIELDS)
    assert len(ins) == n_own + TAIL_LENGTH == 35
    assert ins[:n_own] == e.alpha_inputs()
    assert ins[0] is e.common["seed"]
    assert ins[n_own:] == list(_dep(demo, "ltx_edit_retake_generate").inputs)[-TAIL_LENGTH:]
    assert list(dep.outputs) == [e.progress, e.job, e.video]
    assert e.fns["generate_alpha"] is dep.fn
    # The button greys out, runs, comes back.
    btn = e.alpha.button
    start = next(d for d in demo.fns.values()
                 if any(t[0] == btn._id and t[1] == "click" for t in d.targets))
    assert list(start.outputs) == [btn]
    assert next(d for d in demo.fns.values() if d.trigger_after == start._id) is dep
    restore = next(d for d in demo.fns.values() if d.trigger_after == dep._id)
    assert list(restore.outputs) == [btn]
    assert restore.fn("ja")["value"] == LABELS["ja"]["lta_btn_generate"]


def test_6_the_exits_read_the_tabs_job_id():
    demo = build_ui(_BASE, api_key=None)
    e = demo.ltx_edit
    a = e.alpha
    lang_state = list(_dep(demo, "ltx_edit_retake_generate").inputs)[-TAIL_LENGTH:][
        len(NAG_FIELDS) + 2]
    assert isinstance(lang_state, gr.State)
    for name, button, inputs, outputs in (
            ("ltx_alpha_make_rgba", a.rgba_button, [e.job, a.transparent, a.opaque],
             [a.message, a.preview, a.file]),
            ("ltx_alpha_make_chroma", a.chroma_button, [e.job, a.color, a.transparent, a.opaque],
             [a.message, a.preview, a.file]),
            ("ltx_alpha_get_matte", a.matte_button, [e.job],
             [a.message, a.preview, a.file])):
        dep = _dep(demo, name)
        assert dep.targets == [(button._id, "click")], name
        assert list(dep.inputs) == [*inputs, lang_state], name
        assert list(dep.outputs) == outputs, name
    assert (e.fns["alpha_rgba"].__name__, e.fns["alpha_chroma"].__name__,
            e.fns["alpha_matte"].__name__) == ("ltx_alpha_make_rgba", "ltx_alpha_make_chroma",
                                               "ltx_alpha_get_matte")


def test_6_its_wirings_write_only_the_tab_and_no_load_is_added():
    demo = build_ui(_BASE, api_key=None)
    e = demo.ltx_edit
    tab_ids = {e.tab._id} | {b._id for b in _components_under(e.tab)}
    deps = [d for d in demo.fns.values()
            if getattr(d.fn, "__name__", "").startswith("ltx_alpha_")]
    assert sorted(d.fn.__name__ for d in deps) == [
        "ltx_alpha_generate", "ltx_alpha_get_matte", "ltx_alpha_make_chroma",
        "ltx_alpha_make_rgba"]
    for dep in deps:
        assert {x._id for x in dep.outputs} <= tab_ids, dep.fn.__name__
    # ui.py's four page-load events, no more (VERIFICATION_LOG §35).
    assert sum(1 for d in demo.fns.values() if any(t[1] == "load" for t in d.targets)) == 4


# ------------------------------------------------------- 7. language switch ---


_NEW_KEYS = (
    "lta_accordion", "lta_note_summary", "lta_lbl_video", "lta_info_frames",
    "lta_chk_light_mode", "lta_btn_generate", "lta_h_exit", "lta_lbl_transparent",
    "lta_info_transparent", "lta_lbl_opaque", "lta_info_opaque", "lta_btn_rgba",
    "lta_lbl_color", "lta_btn_chroma", "lta_btn_matte", "lta_lbl_preview", "lta_lbl_file",
    "lta_msg_no_job", "lta_msg_making", "lta_msg_rgba_done", "lta_msg_chroma_done",
    "lta_msg_matte_done", "lta_msg_failed",
)


def test_7_the_new_keys_exist_and_the_switch_relabels_the_area():
    for key in _NEW_KEYS:
        assert LABELS["en"].get(key) and LABELS["ja"].get(key), key
    for lang in ("en", "ja"):
        LABELS[lang]["lta_msg_rgba_done"].format(transparent=7, opaque=248)
        LABELS[lang]["lta_msg_chroma_done"].format(color="green", transparent=7, opaque=248)
    demo = build_ui(_BASE, api_key=None)
    updates = demo.switch_language("ja", {}, None)
    assert len(updates) == len(demo.label_registry) + 2 == len(demo.lang_switch_outputs)
    idx = next(i for i, (comp, _key, _attr) in enumerate(demo.label_registry)
               if comp is demo.ltx_edit.alpha.accordion)
    assert updates[idx]["label"] == "Alpha Gen（透過用マットの作成）"
    # The panel's words (strings.ts edit.alphaGen / jobs.alpha).
    ja = LABELS["ja"]
    assert (ja["lta_btn_generate"], ja["lta_chk_light_mode"]) == (
        "マットを作成", "軽量モード（速いが、輪郭の精度は落ちる）")
    assert (ja["lta_lbl_transparent"], ja["lta_lbl_opaque"]) == ("透過の閾値", "不透過の閾値")
