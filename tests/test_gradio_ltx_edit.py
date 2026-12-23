"""Gradio catch-up on LTX (台帳 1-316), stage 3: the Gradio UI's LTX Edit tab.

``gradio_ui/ltx_edit.py`` builds the Retake (``POST /generate/chain``),
Outpainting and Inpainting (``POST /generate``) bodies the way the operation
panel's Edit screens do on their LTX branch (``useRetakeForm.ts``,
``useOutpaintForm.ts``, ``useInpaintForm.ts``); ``gradio_ui/ltx_edit_ui.py``
places and wires the tab, the reverse of MiniMax H3's Edit tab. The source
video's size and the frame count are typed in (plan A, ruling 7), the mask is
cut to its first ``num_frames`` frames on upload, the seven Negative fields
ride while Negative is on, and Outpainting's prompt tags ride after the pinned
control LoRA (ruling 8).

Each expected body names the TypeScript test it is copied from (tests and line
numbers as of 7c7e2cd7, within a few lines, before the panel's test cleanup of
2026-12-22). MockTransport for the bodies; a local fixture (LTX 2.3 and
LTX 2.5 on the mock backend with ``in-outpainting`` registered, the pattern of
tests/test_inpaint_api.py's ``inpaint_client``) for the acceptance. No GPU.
"""

from __future__ import annotations

import json
import math
import shutil

import gradio as gr
import httpx
import pytest

from api.models import GenerateChainRequest, GenerateRequest
from gradio_ui import build_ui
from gradio_ui.api_client import ApiClient
from gradio_ui.comfort import stage2_window_choices_for
from gradio_ui.constraints import LTX_CONSTRAINTS, normalize_constraints
from gradio_ui.generation_shared import (
    GENERATION_SETTINGS_FIELDS,
    NAG_FIELDS,
    TAIL_LENGTH,
    generation_settings_fields,
)
from gradio_ui.h3_edit import EDIT_KINDS
from gradio_ui.i18n import LABELS
from gradio_ui.ltx_edit import (
    LTX_EDIT_COMMON_FIELDS,
    LTX_EDIT_FIELDS,
    build_ltx_edit_payload,
    ltx_edit_uploads,
    ltx_inpaint_canvas,
    ltx_inpaint_guide,
    ltx_outpaint_guide,
    make_ltx_edit_handler,
    read_ltx_edit_form,
    resolve_outpaint_comfort_budget,
)
from test_gradio_h3_edit import H3, H3_SCOPE, NAG, NAG_KEYS, NO_WEIGHTS, SETTINGS
from test_gradio_h3_edit import _components_under, _dep
from test_gradio_h3_edit import _file as _stub_file
from test_inpaint_api import _control_safetensors, _write_mask_mp4, _write_source_mp4
from test_outpaint_api import _write_test_mp4
from test_retake_api import _upload_window_source

_BASE = "http://testserver"
_HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not on PATH")

LTX23_SCOPE = {"engine_family": "ltx", "constraints": LTX_CONSTRAINTS}
LTX25_SCOPE = {"engine_family": "ltx25", "constraints": LTX_CONSTRAINTS}

#: The tab's shared values: the panel's seed of useRetakeForm.test.tsx 411 and
#: the 24 fps of the Retake and Outpainting tests.
COMMON = {"prompt": "a cat", "seed": 1234, "fps": 24}
#: Each area's values at the TS tests' choices (the file fields are filled per test).
AREA = {
    # useRetakeForm.test.tsx 408-449: 1280x768, a 113-frame window from 2.0 s.
    "retake": {"video": None, "width": 1280, "height": 768, "start_sec": 2.0, "frames": 113,
               "regenerate_audio": True, "stage2_window": "standard"},
    # OutpaintingPanel.test.tsx 508-552: a 1265x720, 8 s source; pads 7 / 8 /
    # 24 / 24; 185 frames; the mask blur at its default 5.
    "outpaint": {"video": None, "source_width": 1265, "source_height": 720, "frames": 185,
                 "pad_left": 7, "pad_right": 8, "pad_top": 24, "pad_bottom": 24, "blend": 5},
    # useInpaintForm.test.tsx 477-505: a 1920x1080 video, 241 frames, the
    # window from 3.333 s, the blend margins at their defaults 5 / 2.
    "inpaint": {"video": None, "mask": None, "source_width": 1920, "source_height": 1080,
                "frames": 241, "start_sec": 3.333, "blend_stage1": 5, "blend_stage2": 2},
}
#: The MiniMax H3 Settings controls at the values feature_scope resets them to
#: on LTX (test_gradio_h3_edit's SETTINGS already is: vram16 on, Fast VAE off,
#: Spark-H3 off, the two H3 rows off).
LTX_SETTINGS = dict(SETTINGS)


def _values(kind, *, common=None, area=None, nag=None, settings=None, scope=LTX23_SCOPE,
            weights=NO_WEIGHTS, lang="en") -> list:
    """The ``kind`` area's generate wiring values, built from the name constants."""
    c = {**COMMON, **(common or {})}
    a = {**AREA[kind], **(area or {})}
    n = {**NAG, **(nag or {})}
    s = {**LTX_SETTINGS, **(settings or {})}
    return ([c[k] for k in LTX_EDIT_COMMON_FIELDS]
            + [a[k] for k in LTX_EDIT_FIELDS[kind]]
            + [n[k] for k in NAG_FIELDS]
            + [scope, weights, lang, 0.01, 1]
            + [s[k] for k in GENERATION_SETTINGS_FIELDS])


def _form(kind, **kw) -> dict:
    return read_ltx_edit_form(kind, _values(kind, **kw))


def _body(kind, **kw) -> dict:
    """The body for these values, the source's id ``vid`` and the mask's ``mask``."""
    form = _form(kind, **kw)
    return build_ltx_edit_payload(kind, form, {"video": "vid", "mask": "mask"},
                                  prompt=form["prompt"], loras=[])


def _capture_api(captured: dict, *, status: int = 409,
                 loras=("style-a", "Pixar_Toon")) -> ApiClient:
    """Video uploads answer ``vid-1``, ``vid-2``… in order and record their
    query; a generate send is recorded and answered ``status`` (409 by
    default: the handler stops before polling)."""
    count = {"video": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/upload/video"):
            count["video"] += 1
            captured.setdefault("uploads", []).append(dict(request.url.params))
            return httpx.Response(200, json={"video_id": f"vid-{count['video']}"})
        if path.endswith("/loras"):
            captured.setdefault("lora_reads", []).append(path)
            return httpx.Response(200, json={"loras": [{"name": n} for n in loras]})
        if path.endswith("/generate") or path.endswith("/generate/chain"):
            captured.setdefault("paths", []).append(path)
            captured["body"] = json.loads(request.content)
            return httpx.Response(status, json={"job_id": "job-1"})
        return httpx.Response(404, json={})

    return ApiClient(_BASE, client=httpx.Client(transport=httpx.MockTransport(handler)))


def _files(kind, tmp_path) -> dict:
    files = {"video": _stub_file(tmp_path / "src.mp4")}
    if kind == "inpaint":
        files["mask"] = _stub_file(tmp_path / "mask.mp4")
    return files


def _run(api, kind, values) -> list:
    return list(make_ltx_edit_handler(api, kind)(*values))


def _send(kind, tmp_path, *, area=None, **kw) -> dict:
    captured: dict = {}
    _run(_capture_api(captured), kind,
         _values(kind, area={**_files(kind, tmp_path), **(area or {})}, **kw))
    return captured


_FIXED = {"name": "in-outpainting", "strength": 1.0}


# ------------------------------------------------ 1. the bodies are the panel's ---


def test_1_the_retake_body_is_the_panels(tmp_path):
    captured = _send("retake", tmp_path)
    assert captured["paths"] == ["/api/v1/generate/chain"]
    assert captured["uploads"] == [{}]              # the source whole
    body = captured["body"]
    # useRetakeForm.test.tsx 414-425 (1280x768, 24 fps, seed 1234, the glue
    # 3 / 0.5, the window as clips[0], regenerate_audio on) and 445-449
    # (window_start_sec 2).
    assert body == {
        "prompt": "a cat", "width": 1280, "height": 768, "frame_rate": 24, "seed": 1234,
        "overlap_frames": 3, "overlap_strength": 0.5, "clips": [{"num_frames": 113}],
        "retake": {"video_id": "vid-1", "window_start_sec": 2.0, "regenerate_audio": True},
    }
    # useRetakeForm.ts buildRequest's order (the LTX branch).
    assert list(body) == ["prompt", "width", "height", "frame_rate", "seed", "overlap_frames",
                          "overlap_strength", "clips", "retake"]
    # useRetakeForm.test.tsx 427-432, 498-500: no stage2_window at the default,
    # no head/tail, no chunked_upsample, no source_video, no loras without a tag;
    # LTX sends no sampling.
    for key in ("stage2_window", "chunked_upsample", "source_video", "loras",
                "num_inference_steps", "shift_video", "shift_audio"):
        assert key not in body, key
    for key in ("head_px", "tail_px", "audio_strength"):
        assert key not in body["retake"], key
    GenerateChainRequest.model_validate(body)


def test_1_the_retake_moved_values_ride():
    # useRetakeForm.test.tsx 436-444: a non-default Stage-2 window rides,
    # right after clips.
    body = _body("retake", area={"stage2_window": "high_resolution"})
    assert body["stage2_window"] == "high_resolution"
    assert list(body)[list(body).index("clips") + 1] == "stage2_window"
    # 471-477: "picture only".
    assert _body("retake", area={"regenerate_audio": False})["retake"]["regenerate_audio"] is False


def test_1_the_retake_prompt_tags_become_loras(tmp_path):
    # useRetakeForm.test.tsx 482-489: the tag leaves the prompt and rides as
    # loras right after it.
    body = _send("retake", tmp_path, common={"prompt": "a cat <lora:Pixar_Toon:0.8>"})["body"]
    assert body["prompt"] == "a cat"
    assert body["loras"] == [{"name": "Pixar_Toon", "strength": 0.8}]
    assert list(body)[:2] == ["prompt", "loras"]


def test_1_the_outpaint_body_is_the_panels(tmp_path):
    captured = _send("outpaint", tmp_path, common={"prompt": "a wide city street"})
    assert captured["paths"] == ["/api/v1/generate"]
    assert captured["uploads"] == [{}]
    body = captured["body"]
    # OutpaintingPanel.test.tsx 527-551: the canvas 1280x768, 185 frames, the
    # pinned LoRA, the reference video, the four pads and freeze_source_audio;
    # no blend keys at the default (toEqual).
    assert body == {
        "prompt": "a wide city street", "width": 1280, "height": 768, "num_frames": 185,
        "frame_rate": 24, "seed": 1234, "reference_video_id": "vid-1", "loras": [_FIXED],
        "outpaint": {"pad_left": 7, "pad_right": 8, "pad_top": 24, "pad_bottom": 24,
                     "freeze_source_audio": True},
    }
    # useOutpaintForm.ts buildRequest's order (the LTX branch).
    assert list(body) == ["prompt", "width", "height", "num_frames", "frame_rate", "seed",
                          "reference_video_id", "loras", "outpaint"]
    # 548-550: neither conditioning_images nor crop_output.
    assert not {"conditioning_images", "crop_output"} & set(body)
    GenerateRequest.model_validate(body)


def test_1_the_outpaint_blend_off_the_default_sends_both_stages():
    # OutpaintingPanel.test.tsx 1093-1121: 10 -> 10 / 4, before freeze.
    out = _body("outpaint", area={"blend": 10})["outpaint"]
    assert out == {"pad_left": 7, "pad_right": 8, "pad_top": 24, "pad_bottom": 24,
                   "blend_dilation_stage1": 10, "blend_dilation_stage2": 4,
                   "freeze_source_audio": True}
    # outpaintGeometry.test.ts 239-247: 0 -> 0 / 0, 1 -> 1 / 1, 15 -> 15 / 6.
    for blend, stage2 in ((0, 0), (1, 1), (15, 6)):
        out = _body("outpaint", area={"blend": blend})["outpaint"]
        assert (out["blend_dilation_stage1"], out["blend_dilation_stage2"]) == (blend, stage2)


def test_1_the_outpaint_prompt_tags_ride_after_the_pinned_lora(tmp_path):
    """Plan A ruling 8: the prompt's tags are taken out and ride after the
    pinned control LoRA, matching Inpainting and the panel's LTX Outpainting
    (§3-280 (t))."""
    body = _send("outpaint", tmp_path,
                 common={"prompt": "a wide city street <lora:Pixar_Toon:0.8>"})["body"]
    assert body["prompt"] == "a wide city street"
    assert body["loras"] == [_FIXED, {"name": "Pixar_Toon", "strength": 0.8}]


def test_1_the_inpaint_body_is_the_panels(tmp_path):
    captured = _send("inpaint", tmp_path,
                     common={"prompt": "a quiet street <lora:style-a:0.7>", "fps": 30})
    assert captured["paths"] == ["/api/v1/generate"]
    # The source whole first, then the mask cut to its first num_frames frames.
    assert captured["uploads"] == [{}, {"max_frames": "241"}]
    body = captured["body"]
    # useInpaintForm.test.tsx 482-504: the 128 canvas 1920x1152, 241 frames,
    # 30 fps, the reference video, the pinned LoRA first and the tag's after
    # it, inpaint's four keys with both blend margins at their defaults.
    assert body == {
        "prompt": "a quiet street", "width": 1920, "height": 1152, "num_frames": 241,
        "frame_rate": 30, "seed": 1234, "reference_video_id": "vid-1",
        "loras": [_FIXED, {"name": "style-a", "strength": 0.7}],
        "inpaint": {"mask_video_id": "vid-2", "window_start_sec": 3.333,
                    "blend_dilation_stage1": 5, "blend_dilation_stage2": 2},
    }
    # useInpaintForm.ts buildRequest's order (the LTX branch).
    assert list(body) == ["prompt", "width", "height", "num_frames", "frame_rate", "seed",
                          "reference_video_id", "loras", "inpaint"]
    assert list(body["inpaint"]) == ["mask_video_id", "window_start_sec",
                                     "blend_dilation_stage1", "blend_dilation_stage2"]
    GenerateRequest.model_validate(body)


def test_1_the_inpaint_moved_values_ride_and_a_tag_free_prompt_sends_the_pin_alone():
    # useInpaintForm.test.tsx 626-636: 0 / 7.
    body = _body("inpaint", area={"blend_stage1": 0, "blend_stage2": 7})
    assert (body["inpaint"]["blend_dilation_stage1"],
            body["inpaint"]["blend_dilation_stage2"]) == (0, 7)
    assert body["loras"] == [_FIXED]


# ------------------------------------------------------- 2. the moved values ---


def test_2_a_tag_free_prompt_reads_no_lora_list(tmp_path):
    for kind in EDIT_KINDS:
        captured = _send(kind, tmp_path)
        assert "lora_reads" not in captured, kind
    assert "loras" not in _send("retake", tmp_path)["body"]


def test_2_unreadable_values_are_sent_as_the_one_rule_says():
    """Blank numbers: sizes, frames and the fps 0 (the server's 422 judges
    them), the seed -1, the start 0; an unreadable blend takes the default."""
    body = _body("retake", common={"seed": None, "fps": None},
                 area={"width": None, "start_sec": None, "frames": None})
    assert (body["seed"], body["frame_rate"], body["width"], body["clips"]) == (
        -1, 0, 0, [{"num_frames": 0}])
    assert body["retake"]["window_start_sec"] == 0.0
    body = _body("outpaint", area={"source_width": None, "source_height": None,
                                   "pad_left": None, "blend": None})
    assert (body["width"], body["height"]) == (8, 48)           # the pads alone
    assert body["outpaint"]["pad_left"] == 0
    assert "blend_dilation_stage1" not in body["outpaint"]      # the default
    body = _body("inpaint", area={"source_width": None, "source_height": 0, "start_sec": None,
                                  "blend_stage1": None, "blend_stage2": None})
    assert (body["width"], body["height"]) == (0, 0)
    assert body["inpaint"]["window_start_sec"] == 0.0
    assert (body["inpaint"]["blend_dilation_stage1"],
            body["inpaint"]["blend_dilation_stage2"]) == (5, 2)


def test_2_the_fps_is_snapped_to_a_whole_number():
    # The panel sends the project fps snapped to an integer (snapFrameRate).
    assert _body("retake", common={"fps": 29.97})["frame_rate"] == 30


# ------------------------------- 3. the Negative fields ride only with NAG on ---


@pytest.mark.parametrize("kind", EDIT_KINDS)
def test_3_the_negative_fields_ride_only_with_nag_on(kind, tmp_path):
    """The panel's ``nagRequestFields`` (台帳 3-317; useRetakeForm.test.tsx
    599-627, OutpaintingPanel.test.tsx 938-1004, useInpaintForm.test.tsx
    554-583): all seven on the body's top level while on, after the area's
    block and before the Settings fields; none while off."""
    off = _send(kind, tmp_path)["body"]
    assert not set(NAG_KEYS) & set(off)
    body = _send(kind, tmp_path, nag={"nag_enabled": True, "negative_prompt": "blurry, watermark",
                                      "nag_scale": 9.0, "nag_tau": 3.0, "nag_alpha": 0.5,
                                      "vsf_scale": 2.5},
                 settings={"attention_backend": "sdpa"})["body"]
    assert {k: body[k] for k in NAG_KEYS} == {
        "negative_prompt": "blurry, watermark", "nag_enabled": True, "nag_scale": 9.0,
        "nag_tau": 3.0, "nag_alpha": 0.5, "neg_method": "vsf", "vsf_scale": 2.5}
    assert list(body)[-9:] == [kind, *NAG_KEYS, "attention_backend"]
    assert not set(NAG_KEYS) & set(body[kind])
    # Off, the body is the same as with nothing set.
    assert _send(kind, tmp_path, nag={"nag_enabled": False, "negative_prompt": "x"})["body"] == off
    (GenerateChainRequest if kind == "retake" else GenerateRequest).model_validate(body)


# ----------------------------------------------------- 4. the Settings keys ---


@pytest.mark.parametrize("kind", EDIT_KINDS)
def test_4_the_settings_keys_are_generation_settings_fields_and_no_h3_key_rides(kind):
    """The panel's ``accelerationRequestFields`` and
    ``dynamicPromptsRequestFields``, as every Gradio send makes them
    (``generation_settings_fields``), at the end of the body. The MiniMax H3 controls
    sit at their LTX reset values (feature_scope), so none of their keys
    rides."""
    assert not {"attention_backend", "vram16_mode", "pi_h3", "sol_vae", "spark_h3",
                "keep_reference_latents", "te_combined_read",
                "dynamic_prompts_enabled"} & set(_body(kind))
    s = {**LTX_SETTINGS, "attention_backend": "sdpa", "keep_resident": True,
         "vae_mode": "prune_vaed", "keep_resident_embeddings": True,
         "embed_mp4_metadata": False, "keep_text_conditioning": True,
         "dynamic_prompts_enabled": True}
    body = _body(kind, settings=s)
    expected = generation_settings_fields(LTX_CONSTRAINTS, s)
    assert {"attention_backend", "vae_mode", "dynamic_prompts_enabled"} <= set(expected)
    assert not {"vram16_mode", "pi_h3", "sol_vae", "spark_h3"} & set(expected)
    assert list(body)[-len(expected):] == list(expected)
    assert {k: body[k] for k in expected} == expected


# ------------------------------------------------- 5. the canvas and uploads ---


def test_5_the_inpaint_canvas_is_the_panels():
    # inpaintWindow.test.ts 145-158 (roundUpTo128).
    assert [ltx_inpaint_canvas(px, px)[0] for px in (1920, 1080, 768, 1)] == [1920, 1152, 768, 128]
    assert [ltx_inpaint_canvas(px, 1)[0] for px in (0, -10, math.nan, None, "")] == [0] * 5
    # useInpaintForm.test.tsx 269-271: 1920x1080 -> 1920x1152.
    assert ltx_inpaint_canvas(1920, 1080) == (1920, 1152)


def test_5_the_uploads_are_the_source_then_the_mask_cut_to_the_frames():
    assert ltx_edit_uploads("retake", _form("retake", area={"video": "a.mp4"})) == [
        ("video", "a.mp4", None)]
    assert ltx_edit_uploads("inpaint", _form("inpaint", area={"video": "a.mp4", "mask": "m.mp4"})) \
        == [("video", "a.mp4", None), ("mask", "m.mp4", 241)]
    # A blank frame count: the mask goes up whole and the server judges.
    assert ltx_edit_uploads("inpaint", _form("inpaint", area={
        "video": "a.mp4", "mask": "m.mp4", "frames": None}))[1] == ("mask", "m.mp4", None)
    assert ltx_edit_uploads("outpaint", _form("outpaint")) == []


def test_5_the_api_client_sends_max_frames_only_when_given(tmp_path):
    captured: dict = {}
    api = _capture_api(captured)
    path = _stub_file(tmp_path / "v.mp4")
    assert api.upload_video(path) == "vid-1"
    assert api.upload_video(path, max_frames=9) == "vid-2"
    assert captured["uploads"] == [{}, {"max_frames": "9"}]


# --------------------------------------------------------- 6. the prechecks ---


@pytest.mark.parametrize("kind,case", [
    ("outpaint", "empty_prompt"),
    *((k, "nag_without_text") for k in EDIT_KINDS),
    *((k, "no_video") for k in EDIT_KINDS),
    ("inpaint", "no_mask"),
    *((k, "unknown_lora") for k in EDIT_KINDS),
])
def test_6_the_prechecks_send_and_upload_nothing(tmp_path, kind, case):
    area = _files(kind, tmp_path)
    common = {}
    nag = None
    if case == "empty_prompt":
        common["prompt"] = "   "
        expected = LABELS["en"]["msg_prompt_required"]
    elif case == "nag_without_text":
        nag = {"nag_enabled": True, "negative_prompt": "  "}
        expected = LABELS["en"]["nag_msg_negative_required"]
    elif case == "no_video":
        area["video"] = None
        expected = LABELS["en"]["h3e_msg_video_required"]
    elif case == "no_mask":
        area["mask"] = None
        expected = LABELS["en"]["h3e_msg_mask_required"]
    else:
        common["prompt"] = "a cat <lora:nope:1.0>"
        expected = LABELS["en"]["lora_msg_unknown"].format(names="nope")
    captured: dict = {}
    with pytest.warns(UserWarning):
        out = _run(_capture_api(captured), kind,
                   _values(kind, common=common, area=area, nag=nag))
    assert out == [(expected, "", None)]
    assert "uploads" not in captured and "body" not in captured


@pytest.mark.parametrize("raw_prompt", ("", None))
def test_6_outpaint_rejects_empty_and_none_prompt(tmp_path, raw_prompt):
    captured: dict = {}
    with pytest.warns(UserWarning):
        out = _run(_capture_api(captured), "outpaint",
                   _values("outpaint", common={"prompt": raw_prompt},
                           area=_files("outpaint", tmp_path)))
    assert out == [(LABELS["en"]["msg_prompt_required"], "", None)]
    assert "uploads" not in captured and "body" not in captured


@pytest.mark.parametrize("kind", ("retake", "inpaint"))
@pytest.mark.parametrize("raw_prompt", ("", None))
def test_6_retake_and_inpaint_allow_empty_and_none_prompt_as_empty_string(
    tmp_path, kind, raw_prompt
):
    captured = _send(kind, tmp_path, common={"prompt": raw_prompt})
    assert captured["body"]["prompt"] == ""
    if kind == "retake":
        assert captured["paths"] == ["/api/v1/generate/chain"]
        assert captured["uploads"] == [{}]
        GenerateChainRequest.model_validate(captured["body"])
    else:
        assert captured["paths"] == ["/api/v1/generate"]
        assert captured["uploads"] == [{}, {"max_frames": "241"}]
        GenerateRequest.model_validate(captured["body"])


def test_6_the_progress_lines_and_a_refusal_are_the_servers(tmp_path):
    captured: dict = {}
    api = _capture_api(captured, status=422)
    out = _run(api, "inpaint", _values("inpaint", area=_files("inpaint", tmp_path)))
    en = LABELS["en"]
    assert [line for line, _j, _v in out[:2]] == [en["v2v_msg_uploading"],
                                                  en["h3e_msg_uploading_mask"]]
    assert out[-1][1] == "" and len(out) == 3
    out = _run(_capture_api({}), "retake", _values("retake", area=_files("retake", tmp_path)))
    assert out[-1] == (en["msg_job_busy"], "", None)


# ------------------------------------------------ 7. accepted by the server ---


@pytest.fixture()
def ltx_edit_client(tmp_path):
    """LTX 2.3 and LTX 2.5 on the mock backend with the in-outpainting control
    adapter registered (the shared fixtures register none; the pattern is
    tests/test_inpaint_api.py's ``inpaint_client``). Starts on LTX 2.3."""
    import main
    import yaml
    from conftest import (
        _make_args,
        base_model_descriptor,
        build_model_layout,
        write_gguf_with_kv,
        write_model_file,
    )
    from fastapi.testclient import TestClient

    ltx23 = base_model_descriptor()
    ltx25 = base_model_descriptor("LTX25")
    ltx25["display_name"] = "LTX 2.5"
    ltx25["engine_family"] = "ltx25"
    fragment = build_model_layout(tmp_path, [ltx23, ltx25])
    models_dir = tmp_path / "models"
    for category, spec in ltx25["categories"].items():
        target = models_dir / spec["default_file"]
        if category == "transformer":
            write_gguf_with_kv(target, **{"general.architecture": "ltxv", "model_version": "2.5.0"})
        else:
            write_model_file(target)
    write_gguf_with_kv(
        models_dir / ltx23["categories"]["transformer"]["default_file"],
        **{"general.architecture": "ltxv", "model_version": "2.3.0"},
    )
    lora = tmp_path / "in-outpainting.safetensors"
    _control_safetensors(lora)

    cfg = {
        "server": {"log_dir": (tmp_path / "logs").as_posix()},
        "model": {"backend": "mock", **fragment, "ic_loras": {"in-outpainting": lora.as_posix()}},
        "output": {"dir": (tmp_path / "outputs").as_posix()},
        "upload": {"dir": (tmp_path / "uploads").as_posix()},
        "state_file": (tmp_path / "state.json").as_posix(),
        "tracking": {"backend": "mock"},
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    app = main.build_app(_make_args(cfg_path.as_posix()))
    with TestClient(app) as client:
        client.app_context = app.state.context  # type: ignore[attr-defined]
        yield client


def _load(client, base_model: str) -> dict:
    """Load ``base_model`` and return its scope as the model refresh fills it."""
    r = client.post("/api/v1/pipeline/load", json={"base_model": base_model})
    assert r.status_code == 200, r.text
    listing = client.get("/api/v1/models").json()
    entry = next(b for b in listing["base_models"] if b["id"] == base_model)
    return {"engine_family": entry["engine_family"],
            "constraints": normalize_constraints(entry["constraints"])}


def _metadata(client, job_id: str) -> dict:
    out = client.app_context.config.output_dir / job_id / "metadata.json"
    return json.loads(out.read_text("utf-8"))


def _accepted(client, scope, kind, **kw):
    api = ApiClient(_BASE, client=client)
    out = _run(api, kind, _values(kind, scope=scope, **kw))
    assert out[-1][0].startswith("Completed"), out[-1]
    job_id = next(job for _msg, job, _v in reversed(out) if job)
    return job_id, _metadata(client, job_id)


#: The LTX25 rows are the suite's representatives of the whole app taking a
#: Retake, an Outpainting and an Inpainting on LTX 2.5: keep them.
_BASE_MODELS = ("LTX23", "LTX25")


@needs_ffmpeg
@pytest.mark.parametrize("base_model", _BASE_MODELS)
def test_7_the_server_takes_the_retake(ltx_edit_client, tmp_path, base_model):
    scope = _load(ltx_edit_client, base_model)
    folder = tmp_path / "src"
    folder.mkdir()
    _upload_window_source(ltx_edit_client, folder)          # 384x256, 337 frames, 24 fps
    src = str(folder / "retake_src.mp4")
    _job_id, meta = _accepted(ltx_edit_client, scope, "retake",
                              area={"video": src, "width": 384, "height": 256, "frames": 121})
    request = meta["request"]
    assert [c["num_frames"] for c in request["clips"]] == [121]
    assert (request["overlap_frames"], request["overlap_strength"]) == (3, 0.5)
    assert request["retake"]["window_start_sec"] == 2.0
    assert request["retake"]["regenerate_audio"] is True
    assert meta["retake"]["window_px"] == 121
    assert meta["retake"]["window_start_frame"] == 48


@needs_ffmpeg
@pytest.mark.parametrize("base_model", _BASE_MODELS)
def test_7_the_server_takes_the_outpaint(ltx_edit_client, tmp_path, base_model):
    scope = _load(ltx_edit_client, base_model)
    src = tmp_path / "src.mp4"
    _write_test_mp4(src, 512, 256, 33)                       # tests/test_outpaint_api.py's
    _job_id, meta = _accepted(
        ltx_edit_client, scope, "outpaint",
        common={"prompt": "a wide suburban kitchen"},
        area={"video": str(src), "source_width": 512, "source_height": 256, "frames": 25,
              "pad_left": 128, "pad_right": 128, "pad_top": 64, "pad_bottom": 64,
              "blend": 3})
    request = meta["request"]
    assert (request["width"], request["height"], request["num_frames"]) == (768, 384, 25)
    assert [lora["name"] for lora in request["loras"]] == ["in-outpainting"]
    assert request["outpaint"]["freeze_source_audio"] is True
    assert (request["outpaint"]["blend_dilation_stage1"],
            request["outpaint"]["blend_dilation_stage2"]) == (3, 1)


@needs_ffmpeg
@pytest.mark.parametrize("base_model", _BASE_MODELS)
def test_7_the_server_takes_the_inpaint_with_a_longer_mask_cut_on_upload(
        ltx_edit_client, tmp_path, base_model):
    """The server wants exactly num_frames mask frames; a longer mask is cut
    to them by the upload's max_frames."""
    scope = _load(ltx_edit_client, base_model)
    src = tmp_path / "src.mp4"
    _write_source_mp4(src, 320, 256, 25)
    mask = tmp_path / "mask.mp4"
    _write_mask_mp4(mask, 320, 256, 25)
    _job_id, meta = _accepted(
        ltx_edit_client, scope, "inpaint",
        common={"prompt": "a clean wall"},
        area={"video": str(src), "mask": str(mask), "source_width": 320, "source_height": 256,
              "frames": 9, "start_sec": 0.0, "blend_stage2": 3},
        nag={"nag_enabled": True, "negative_prompt": "blurry"})
    request = meta["request"]
    assert (request["width"], request["height"], request["num_frames"]) == (384, 256, 9)
    assert [lora["name"] for lora in request["loras"]] == ["in-outpainting"]
    assert request["reference_video_id"] != request["inpaint"]["mask_video_id"]
    assert (request["inpaint"]["blend_dilation_stage1"],
            request["inpaint"]["blend_dilation_stage2"]) == (5, 3)
    assert (request["nag_enabled"], request["negative_prompt"]) == (True, "blurry")


@needs_ffmpeg
def test_7_a_typed_size_that_is_not_the_sources_is_the_servers_422(ltx_edit_client, tmp_path):
    """The typed size is not checked here: the server's 422 sentence is shown."""
    scope = _load(ltx_edit_client, "LTX23")
    src = tmp_path / "src.mp4"
    _write_test_mp4(src, 512, 256, 33)
    api = ApiClient(_BASE, client=ltx_edit_client)
    before = len(ltx_edit_client.get("/api/v1/jobs").json())
    # 384 typed for a 512-wide source: the canvas 640x384 is on the grid, so the
    # server's cross-check is what refuses it.
    out = _run(api, "outpaint", _values(
        "outpaint", scope=scope,
        area={"video": str(src), "source_width": 384, "source_height": 256, "frames": 25,
              "pad_left": 128, "pad_right": 128, "pad_top": 64, "pad_bottom": 64}))
    assert out[-1][1] == ""
    assert "keep region 384x256, reference video 512x256" in out[-1][0], out[-1]
    assert len(ltx_edit_client.get("/api/v1/jobs").json()) == before


# ---------------------------------------------------- 8. the tab's structure ---


def test_8_the_tab_and_its_areas_are_the_reverse_of_h3s():
    demo = build_ui(_BASE, api_key=None)
    e = demo.ltx_edit
    # Built shown: the scope State starts on the LTX rules.
    assert e.tab.visible is not False
    assert all(e.accordions[k].visible is not False for k in EDIT_KINDS)
    assert (e.fields["retake"]["width"].value, e.fields["retake"]["height"].value) == (1280, 704)
    assert [e.fields[k]["frames"].value for k in EDIT_KINDS] == [121, 121, 121]
    assert (e.common["seed"].value, e.common["fps"].value) == (-1, 24)
    assert e.common["fps"].precision == 0
    assert e.fields["retake"]["regenerate_audio"].value is True
    assert e.fields["retake"]["stage2_window"].value == "standard"
    assert e.fields["outpaint"]["blend"].value == 5
    assert (e.fields["inpaint"]["blend_stage1"].value,
            e.fields["inpaint"]["blend_stage2"].value) == (5, 2)
    assert e.fields["outpaint"]["source_width"].value is None

    shown = {"__type__": "update", "visible": True}
    hidden = {"__type__": "update", "visible": False}
    # LTX 2.3 / 2.5: the tab and the three areas show.
    for scope in (LTX23_SCOPE, LTX25_SCOPE):
        assert list(e.fns["on_scope"](scope)) == [shown] * 4
    # MiniMax H3 (all three keys served): all hide -- the H3 Edit tab shows.
    assert list(e.fns["on_scope"](H3_SCOPE)) == [hidden] * 4
    assert demo.h3_edit.fns["on_scope"](H3_SCOPE)[0] == shown
    assert demo.h3_edit.fns["on_scope"](LTX23_SCOPE)[0] == hidden
    # Each area on its own key.
    only_outpaint = {**H3_SCOPE, "constraints": {k: v for k, v in H3.items()
                                                 if k not in ("retake", "inpaint")}}
    assert list(e.fns["on_scope"](only_outpaint)) == [shown, shown, hidden, shown]
    # Wired on the scope State, progress hidden.
    dep = _dep(demo, "ltx_edit_on_scope")
    assert dep.show_progress == "hidden"
    assert list(dep.outputs) == [e.tab, *(e.accordions[k] for k in EDIT_KINDS)]
    scope_state = list(dep.inputs)[0]
    assert dep.targets == [(scope_state._id, "change")]
    assert scope_state is list(_dep(demo, "h3_edit_on_scope").inputs)[0]


@pytest.mark.parametrize("kind", EDIT_KINDS)
def test_8_the_generate_wiring_takes_the_values_by_the_name_constants(kind):
    demo = build_ui(_BASE, api_key=None)
    e = demo.ltx_edit
    dep = _dep(demo, f"ltx_edit_{kind}_generate")
    ins = list(dep.inputs)
    n_own = len(LTX_EDIT_COMMON_FIELDS) - 1 + len(LTX_EDIT_FIELDS[kind])
    assert len(ins) == 1 + n_own + TAIL_LENGTH == {"retake": 40, "outpaint": 42,
                                                   "inpaint": 41}[kind]
    assert ins[0].label == LABELS["en"]["lbl_prompt"]
    assert ins[1:1 + n_own] == e.own_inputs(kind)
    assert ins[1:3] == [e.common["seed"], e.common["fps"]]
    # The tail is the H3 screens' (the same GenerationShared).
    h3 = _dep(demo, f"h3_edit_{kind}_generate")
    assert ins[1 + n_own:] == list(h3.inputs)[-TAIL_LENGTH:]
    assert list(dep.outputs) == [e.progress, e.job, e.video]
    # The button greys out, runs, comes back.
    btn = e.buttons[kind]
    start = next(d for d in demo.fns.values()
                 if any(t[0] == btn._id and t[1] == "click" for t in d.targets))
    assert next(d for d in demo.fns.values() if d.trigger_after == start._id) is dep
    restore = next(d for d in demo.fns.values() if d.trigger_after == dep._id)
    assert list(restore.outputs) == [btn]
    assert restore.fn("en")["value"] == LABELS["en"][f"h3e_btn_{kind}"]


@pytest.mark.parametrize("kind,n_own_triggers", [("outpaint", 3 + 4), ("inpaint", 3)])
def test_8_one_guide_wiring_per_area_hidden_and_always_last(kind, n_own_triggers):
    """Outpainting's and Inpainting's comfort guides: one wiring each, on the
    source size, the frames (and Outpainting's pads), the config, the scope
    and the language."""
    demo = build_ui(_BASE, api_key=None)
    e = demo.ltx_edit
    gen = _dep(demo, f"ltx_edit_{kind}_generate")
    dep = _dep(demo, f"ltx_edit_on_{kind}_guide")
    assert dep.show_progress == "hidden" and dep.trigger_mode == "always_last"
    assert list(dep.inputs)[:-2] == list(gen.inputs)
    assert isinstance(list(dep.inputs)[-2], gr.State)
    assert list(dep.inputs)[-1].label == LABELS["en"]["lbl_lang"]
    assert list(dep.outputs) == [getattr(e, f"{kind}_guide_md")]
    own = e.fields[kind]
    assert dep.targets[:3] == [(own[name]._id, "change")
                               for name in ("source_width", "source_height", "frames")]
    assert all(event == "change" for _id, event in dep.targets)
    assert len(dep.targets) == n_own_triggers + 3


def test_8_retakes_stage2_choices_are_the_chain_tabs():
    """One relabel wiring on the same triggers and inputs as the Clip Chain
    tab's, whose choices it returns for the same values."""
    demo = build_ui(_BASE, api_key=None)
    e = demo.ltx_edit
    dep = _dep(demo, "ltx_edit_relabel_stage2_window")
    chain = _dep(demo, "relabel_stage2_window")
    assert list(dep.inputs) == list(chain.inputs)
    assert sorted(dep.targets) == sorted(chain.targets)
    assert dep.show_progress == "hidden"
    assert list(dep.outputs) == [e.fields["retake"]["stage2_window"]]
    dd = e.fields["retake"]["stage2_window"]
    chain_dd = list(chain.outputs)[0]
    assert dd.choices == chain_dd.choices and dd is not chain_dd
    engine = {"engine_family": "ltx25", "engine_label": "LTX 2.5", "weight_class": "",
              "sage_available": True, "prefetch_available": True}
    args = ("ja", {}, engine, "sage", True, True, True, "prune_vaed", True)
    assert dep.fn(*args)["choices"] == chain.fn(*args)["choices"] == \
        stage2_window_choices_for(*args)
    assert e.fns["relabel_stage2_window"] is dep.fn


def test_8_the_tabs_wirings_write_only_the_tab_and_no_load_is_added():
    demo = build_ui(_BASE, api_key=None)
    e = demo.ltx_edit
    tab_ids = {e.tab._id} | {b._id for b in _components_under(e.tab)}
    deps = [d for d in demo.fns.values()
            if getattr(d.fn, "__name__", "").startswith("ltx_edit_")]
    assert sorted(d.fn.__name__ for d in deps) == [
        "ltx_edit_inpaint_generate", "ltx_edit_on_inpaint_guide",
        "ltx_edit_on_outpaint_guide", "ltx_edit_on_scope", "ltx_edit_outpaint_generate",
        "ltx_edit_relabel_stage2_window", "ltx_edit_retake_generate"]
    for dep in deps:
        assert {x._id for x in dep.outputs} <= tab_ids, dep.fn.__name__
    # The buttons' grey-out steps write only their own button (the restore
    # steps: test_8_the_generate_wiring_takes_the_values_by_the_name_constants).
    for btn in e.buttons.values():
        start = next(d for d in demo.fns.values()
                     if any(t[0] == btn._id and t[1] == "click" for t in d.targets))
        assert list(start.outputs) == [btn]
    # ui.py's four page-load events, no more (VERIFICATION_LOG §35).
    assert sum(1 for d in demo.fns.values() if any(t[1] == "load" for t in d.targets)) == 4


def test_8_the_other_tabs_are_as_they_were():
    demo = build_ui(_BASE, api_key=None)
    edit_ids = {demo.ltx_edit.tab._id} | {b._id for b in _components_under(demo.ltx_edit.tab)}
    en = LABELS["en"]
    # The LTX Clip Chain tab: its component tree and its dispatch's 122 inputs
    # (with the eighteen components and eight inputs of 台帳 1-316 の A の段 5b
    # and the fifteen components of the 段 6b's Batch i2v-long accordion).
    (ltx_chain_tab,) = [b for b in demo.blocks.values()
                        if isinstance(b, gr.Tab) and b.label == en["tab_concat"]]
    assert len(_components_under(ltx_chain_tab)) == 223
    chain = _dep(demo, "chain_dispatch")
    assert len(chain.inputs) == 122
    # MiniMax H3's Edit tab: its component tree and its three generate wirings.
    assert len(_components_under(demo.h3_edit.tab)) == 62
    h3_edit_ids = {b._id for b in _components_under(demo.h3_edit.tab)}
    assert not edit_ids & h3_edit_ids
    for kind, n in (("retake", 41), ("outpaint", 45), ("inpaint", 43)):
        assert len(_dep(demo, f"h3_edit_{kind}_generate").inputs) == n
    h3_chain = _dep(demo, "h3_chain_generate")
    assert len(h3_chain.inputs) == 244
    dispatch = next(d for d in demo.fns.values() if getattr(d.fn, "__name__", "") == "dispatch")
    for dep in (chain, h3_chain, dispatch,
                *(_dep(demo, f"h3_edit_{k}_generate") for k in EDIT_KINDS)):
        assert not edit_ids & {x._id for x in dep.inputs}
    # The tab sits right before MiniMax H3's Edit tab.
    tabs = [c.label for c in demo.blocks.values() if isinstance(c, gr.Tab)]
    assert tabs[tabs.index(en["tab_ltx_edit"]) + 1] == en["tab_h3_edit"]


# ------------------------------------ 9. Outpainting's and Inpainting's guides ---


def _limits(**profiles) -> dict:
    return {"max_num_frames": 481, "comfort_budgets": {
        family: {"spatial_factor": 32, "temporal_factor": 8, "rows": [], **profile}
        for family, profile in profiles.items()}}


#: The served lines (scripts/manifests/10-ltx23.json, 20-ltx25.json).
SERVED = _limits(ltx={"outpaint_budget": 42240}, ltx25={"outpaint_budget": 46080},
                 h3={"outpaint_budget": None, "single_rows_budget": 219516})


def test_9_the_outpaint_line_is_the_panels():
    # outpaintBudget.test.ts.
    assert resolve_outpaint_comfort_budget(SERVED, "ltx") == 42240
    assert resolve_outpaint_comfort_budget(SERVED, "ltx25") == 46080
    for family in ("", None, "wan", "LTX25", "h3"):
        assert resolve_outpaint_comfort_budget(SERVED, family) is None, family
    for value in (None, 0, -1, math.nan, True, "42240"):
        assert resolve_outpaint_comfort_budget(_limits(ltx={"outpaint_budget": value}),
                                               "ltx") is None, value
    assert resolve_outpaint_comfort_budget(_limits(ltx={}), "ltx") is None
    assert resolve_outpaint_comfort_budget({"max_num_frames": 481}, "ltx") is None
    assert resolve_outpaint_comfort_budget(None, "ltx") is None
    assert resolve_outpaint_comfort_budget(_limits(wan={"outpaint_budget": 12345}),
                                           "wan") == 12345


def test_9_outpaintings_guide_is_the_line_at_the_canvas():
    cfg = {"limits": SERVED}
    # 1265x720 + 7/8/24/24 -> 1280x768: 40 x 24 cells; 42240 / 960 = 44 latent
    # frames -> 345; 46080 / 960 = 48 -> 377 (comfortFramesForBudget).
    assert ltx_outpaint_guide(_form("outpaint"), cfg, "en") == "Comfort-limit guide: 345 frames"
    assert ltx_outpaint_guide(_form("outpaint", scope=LTX25_SCOPE), cfg, "en") == \
        "Comfort-limit guide: 377 frames"
    # Past it: LTX's warning (slower, not failing).
    assert ltx_outpaint_guide(_form("outpaint", area={"frames": 353}), cfg, "ja") == (
        "快適上限の目安: 345フレーム — **これを超えても生成は可能ですが、大幅に低速化します。**")
    # The source size not typed yet, MiniMax H3 (the area hidden), an unknown
    # family, no config: no line.
    assert ltx_outpaint_guide(_form("outpaint", area={"source_height": None}), cfg) == ""
    assert ltx_outpaint_guide(_form("outpaint", scope=H3_SCOPE), cfg) == ""
    assert ltx_outpaint_guide(_form("outpaint", scope={**LTX23_SCOPE, "engine_family": ""}),
                              cfg) == ""
    assert ltx_outpaint_guide(_form("outpaint"), {}) == ""
    # The wired function reads the generate values, the config and the language.
    demo = build_ui(_BASE, api_key=None)
    fn = demo.ltx_edit.fns["on_outpaint_guide"]
    assert fn(*_values("outpaint"), cfg, "en") == "Comfort-limit guide: 345 frames"


def test_9_inpaintings_guide_is_the_same_line_at_the_128_canvas():
    cfg = {"limits": SERVED}
    # 1920x1080 -> 1920x1152: 60 x 36 cells; 42240 / 2160 -> 19 -> 145;
    # 46080 / 2160 -> 21 -> 161. Frames 241 is past both.
    over = " — **Beyond this point generation still works but becomes much slower.**"
    assert ltx_inpaint_guide(_form("inpaint"), cfg, "en") == \
        "Comfort-limit guide: 145 frames" + over
    assert ltx_inpaint_guide(_form("inpaint", scope=LTX25_SCOPE, area={"frames": 161}),
                             cfg, "en") == "Comfort-limit guide: 161 frames"
    # A small canvas: clamped to the panel's field maximum 481.
    assert ltx_inpaint_guide(_form("inpaint", area={"source_width": 320,
                                                    "source_height": 256, "frames": 9}),
                             cfg, "en") == "Comfort-limit guide: 481 frames"
    assert ltx_inpaint_guide(_form("inpaint", area={"source_width": None}), cfg) == ""
    assert ltx_inpaint_guide(_form("inpaint", scope=H3_SCOPE), cfg) == ""
    assert ltx_inpaint_guide(_form("inpaint"), {"limits": _limits(ltx={})}) == ""
    demo = build_ui(_BASE, api_key=None)
    fn = demo.ltx_edit.fns["on_inpaint_guide"]
    assert fn(*_values("inpaint", area={"frames": 145}), cfg, "en") == \
        "Comfort-limit guide: 145 frames"


# ------------------------------------------------------ 10. language switch ---


_NEW_KEYS = (
    "tab_ltx_edit", "lte_lbl_fps", "lte_note_retake_size", "lte_chk_regenerate_audio",
    "lte_info_regenerate_audio", "lte_lbl_stage2_window", "lte_info_stage2_window",
    "lte_note_outpaint_source", "lte_note_inpaint_mask", "lte_lbl_blend_stage1",
    "lte_lbl_blend_stage2",
)


def test_10_the_language_switch_keeps_its_arity_and_the_new_keys_exist():
    demo = build_ui(_BASE, api_key=None)
    updates = demo.switch_language("ja", {}, None)
    assert len(updates) == len(demo.label_registry) + 2 == len(demo.lang_switch_outputs)
    for key in _NEW_KEYS:
        assert LABELS["en"].get(key) and LABELS["ja"].get(key), key
    idx = next(i for i, (comp, _key, _attr) in enumerate(demo.label_registry)
               if comp is demo.ltx_edit.tab)
    assert updates[idx]["label"] == "Edit（LTX）"
    # The labels other tests find their control by stay unique.
    en = LABELS["en"]
    assert en["lte_lbl_fps"] != en["lbl_fps"]
    assert en["lte_lbl_stage2_window"] != en["lbl_stage2_window"]
    # The panel's words (strings.ts edit.retake / edit.inpainting).
    assert LABELS["ja"]["lte_info_regenerate_audio"] == "オフ: 映像のみ（音声は元のまま）。"
    assert LABELS["ja"]["lte_lbl_blend_stage1"] == "マスク周囲の「のりしろ」: Stage-1"
