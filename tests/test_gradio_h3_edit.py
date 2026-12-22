"""MiniMax H3 catch-up, stage 4: the Gradio UI's MiniMax H3 Edit tab.

``gradio_ui/h3_edit.py`` builds the Retake (``POST /generate/chain``),
Outpainting and Inpainting (``POST /generate``) bodies the way the operation
panel's Edit screens do on their H3 branch (``useRetakeForm.ts``,
``useOutpaintForm.ts``, ``useInpaintForm.ts``); ``gradio_ui/h3_edit_ui.py``
places and wires the tab. The source video's size and the frame count are typed
in (owner ruling 2026-12-17: Gradio cannot measure the video), and the seven
Negative fields ride while Negative is on.

Each expected body names the TypeScript test it is copied from (tests and line
numbers as of 15b53ee0, before the panel's test cleanup of 2026-12-22).
MockTransport for the bodies; ``three_family_client`` (the mock backend's real
routes, MiniMax H3 via ``POST /pipeline/load``) for the acceptance. No GPU.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import gradio as gr
import httpx
import pytest

import h3_client_math
from api.models import GenerateChainRequest, GenerateRequest
from gradio_ui import build_ui
from gradio_ui.api_client import ApiClient
from gradio_ui.constraints import LTX_CONSTRAINTS, normalize_constraints
from gradio_ui.generation_shared import (
    GENERATION_SETTINGS_FIELDS,
    NAG_FIELDS,
    TAIL_LENGTH,
    generation_settings_fields,
)
from gradio_ui.h3_edit import (
    EDIT_KINDS,
    H3_EDIT_COMMON_FIELDS,
    H3_EDIT_FIELDS,
    INPAINT_GUIDE_FRAMES,
    build_h3_edit_payload,
    edit_uploads,
    inpaint_canvas,
    inpaint_guide,
    make_h3_edit_handler,
    outpaint_canvas,
    outpaint_guide,
    read_h3_edit_form,
    round_up_32,
)
from gradio_ui.i18n import LABELS
from test_engine_h3_adapter import _activate
from test_h3_inpaint_api import _mask as _inpaint_mask
from test_h3_inpaint_api import _upload as _inpaint_upload
from test_h3_outpaint_api import _upload as _outpaint_upload
from test_retake_api import _upload_window_source

_BASE = "http://testserver"
_HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not on PATH")

_SPEC_STRENGTH = {"min": 0.0, "max": 1.0, "step": 0.05, "default": 0.5}
_SPEC_BLEND = {"min": 0, "max": 15, "step": 1, "default": 1}

#: The served MiniMax H3 constraints (the TS tests' H3 blocks: useRetakeForm.test.tsx
#: 832-843, OutpaintingPanel.h3.test.tsx 41-55, useInpaintForm.h3.test.tsx 30-50)
#: plus one pi-H3 choice.
H3 = normalize_constraints({
    "num_frames": {"step": 17, "offset": 5, "min": 22, "max": 481},
    "dimension_multiple": 32,
    "frame_rate": {"min": 24, "max": 24},
    "sampling": {
        "num_inference_steps": {"min": 1, "max": 50, "step": 1, "default": 20},
        "shift_video": {"min": 1, "max": 20, "step": 0.1, "default": 12},
        "shift_audio": {"min": 1, "max": 20, "step": 0.1, "default": 3},
    },
    "pi_h3": {"4steps": {"num_inference_steps": 4, "shift_video": 12.0, "shift_audio": 3.0}},
    "chain": {"overlap_frames": 22},
    "retake": {"audio_strength": _SPEC_STRENGTH},
    "outpaint": {"audio_strength": _SPEC_STRENGTH, "blend_dilation_stage1": _SPEC_BLEND},
    "inpaint": {"audio_strength": _SPEC_STRENGTH, "blend_dilation_stage1": _SPEC_BLEND},
})
H3_SCOPE = {"engine_family": "h3", "constraints": H3}
LTX_SCOPE = {"engine_family": "ltx", "constraints": LTX_CONSTRAINTS}
NO_WEIGHTS = {"transformer_role": None, "transformer_quant_class": None}

#: The tab's shared values: the panel's seed of useRetakeForm.test.tsx 411 and
#: the served sampling defaults.
COMMON = {"prompt": "a cat", "seed": 1234, "steps": 20, "shift_video": 12.0, "shift_audio": 3.0}
#: Each area's values at the TS tests' choices (the file fields are filled per test).
AREA = {
    # useRetakeForm.test.tsx 408-449 (1280x768 material, window from 2.0 s)
    # and 876-888 (MiniMax H3: the 5.0 s selection is a 107-frame window).
    "retake": {"video": None, "width": 1280, "height": 768, "start_sec": 2.0, "frames": 107,
               "audio_strength": 0.5},
    # OutpaintingPanel.h3.test.tsx 224-255 (a 1280x720, 8 s source; pads
    # 12 / 20 / 0 / 48; 192 frames).
    "outpaint": {"video": None, "source_width": 1280, "source_height": 720, "frames": 192,
                 "pad_left": 12, "pad_right": 20, "pad_top": 0, "pad_bottom": 48,
                 "audio_strength": 0.5, "blend": 1},
    # useInpaintForm.h3.test.tsx 272-299 (a 1920x1080 video, 209 frames, the
    # window from 3.333 s).
    "inpaint": {"video": None, "mask": None, "source_width": 1920, "source_height": 1080,
                "frames": 209, "start_sec": 3.333, "audio_strength": 0.5, "blend": 1},
}
NAG = {"negative_prompt": "blurry, low quality, distorted", "nag_enabled": False,
       "nag_scale": 11.0, "nag_tau": 2.5, "nag_alpha": 0.25, "neg_method": "vsf",
       "vsf_scale": 1.5}
SETTINGS = {"attention_backend": "sdpa", "block_swap_prefetch": True, "keep_resident": False,
            "fused_gguf_dequant_kernel": True, "vae_mode": "default",
            "keep_resident_embeddings": False, "embed_mp4_metadata": True,
            "vram16_mode": True, "fast_vae": "off", "spark_h3": False,
            "spark_h3_ratio_percent": 20, "spark_h3_full_steps": 2,
            "keep_reference_latents": False, "keep_text_conditioning": False,
            "te_combined_read": False,
            # Dynamic Prompts (stage 6), at the server defaults: off.
            "dynamic_prompts_enabled": False, "dynamic_prompts_link_seed": False,
            "dynamic_prompts_write_template": True}
SAMPLING_KEYS = ("num_inference_steps", "shift_video", "shift_audio")
NAG_KEYS = ("negative_prompt", "nag_enabled", "nag_scale", "nag_tau", "nag_alpha",
            "neg_method", "vsf_scale")
#: The Settings rows' three checkboxes (the original intent of
#: test_gradio_h3_scope's rows test: they are inputs of the guide wirings too,
#: never their triggers).
ROW_KEYS = ("accel_lbl_keep_reference_latents", "accel_lbl_keep_text_conditioning",
            "accel_lbl_te_combined_read")


def _values(kind, *, common=None, area=None, nag=None, settings=None, scope=H3_SCOPE,
            weights=NO_WEIGHTS, lang="en") -> list:
    """The ``kind`` area's generate wiring values, built from the name constants."""
    c = {**COMMON, **(common or {})}
    a = {**AREA[kind], **(area or {})}
    n = {**NAG, **(nag or {})}
    s = {**SETTINGS, **(settings or {})}
    return ([c[k] for k in H3_EDIT_COMMON_FIELDS]
            + [a[k] for k in H3_EDIT_FIELDS[kind]]
            + [n[k] for k in NAG_FIELDS]
            + [scope, weights, lang, 0.01, 1]
            + [s[k] for k in GENERATION_SETTINGS_FIELDS])


def _form(kind, **kw) -> dict:
    return read_h3_edit_form(kind, _values(kind, **kw))


def _body(kind, **kw) -> dict:
    """The body for these values, the source's id ``vid`` and the mask's ``mask``."""
    form = _form(kind, **kw)
    return build_h3_edit_payload(kind, form, {"video": "vid", "mask": "mask"},
                                 prompt=form["prompt"], loras=[])


def _capture_api(captured: dict, *, status: int = 409,
                 loras=("style-a", "Pixar_Toon")) -> ApiClient:
    """Video uploads answer ``vid-1``, ``vid-2``… in order; a generate send is
    recorded and answered ``status`` (409 by default: the handler stops before
    polling)."""
    count = {"video": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/upload/video"):
            count["video"] += 1
            captured.setdefault("uploads", []).append("video")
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


def _file(path) -> str:
    """A few bytes at ``path`` (the MockTransport never reads them)."""
    Path(path).write_bytes(b"\x00" * 16)
    return str(path)


def _files(kind, tmp_path) -> dict:
    files = {"video": _file(tmp_path / "src.mp4")}
    if kind == "inpaint":
        files["mask"] = _file(tmp_path / "mask.mp4")
    return files


def _run(api, kind, values) -> list:
    return list(make_h3_edit_handler(api, kind)(*values))


def _send(kind, tmp_path, *, area=None, **kw) -> dict:
    captured: dict = {}
    _run(_capture_api(captured), kind,
         _values(kind, area={**_files(kind, tmp_path), **(area or {})}, **kw))
    return captured


# ------------------------------------------------ 1. the bodies are the panel's ---


def test_1_the_retake_body_is_the_panels(tmp_path):
    captured = _send("retake", tmp_path)
    assert captured["paths"] == ["/api/v1/generate/chain"]
    assert captured["uploads"] == ["video"]
    body = captured["body"]
    # useRetakeForm.test.tsx 414-425 (1280x768, 24 fps, seed 1234, the window as
    # clips[0]) and 445-449 (window_start_sec 2); 876-895 (MiniMax H3: 107
    # frames, the three sampling values, retake.audio_strength 0.5).
    assert body == {
        "prompt": "a cat", "width": 1280, "height": 768, "frame_rate": 24, "seed": 1234,
        "clips": [{"num_frames": 107}],
        "num_inference_steps": 20, "shift_video": 12.0, "shift_audio": 3.0,
        "retake": {"video_id": "vid-1", "window_start_sec": 2.0, "audio_strength": 0.5},
    }
    # useRetakeForm.ts buildRequest's order.
    assert list(body) == ["prompt", "width", "height", "frame_rate", "seed", "clips",
                          *SAMPLING_KEYS, "retake"]
    # useRetakeForm.test.tsx 889-894: no glue, Stage-2, regenerate_audio, head/tail.
    for key in ("overlap_frames", "overlap_strength", "stage2_window", "chunked_upsample",
                "source_video", "loras"):
        assert key not in body, key
    for key in ("regenerate_audio", "head_px", "tail_px"):
        assert key not in body["retake"], key
    GenerateChainRequest.model_validate(body)


def test_1_the_outpaint_body_is_the_panels(tmp_path):
    captured = _send("outpaint", tmp_path,
                     common={"prompt": "a wide street <lora:Pixar_Toon:0.8>"})
    assert captured["paths"] == ["/api/v1/generate"]
    assert captured["uploads"] == ["video"]
    body = captured["body"]
    # OutpaintingPanel.h3.test.tsx 233-254: the canvas 1312x768, 192 frames,
    # 24 fps, the sampling, outpaint's seven keys, the tag's LoRA.
    assert body == {
        "prompt": "a wide street", "loras": [{"name": "Pixar_Toon", "strength": 0.8}],
        "width": 1312, "height": 768, "num_frames": 192, "frame_rate": 24, "seed": 1234,
        "num_inference_steps": 20, "shift_video": 12.0, "shift_audio": 3.0,
        "outpaint": {"pad_left": 12, "pad_right": 20, "pad_top": 0, "pad_bottom": 48,
                     "source_video_id": "vid-1", "audio_strength": 0.5,
                     "blend_dilation_stage1": 1},
    }
    # useOutpaintForm.ts buildRequest's order (the H3 branch).
    assert list(body) == ["prompt", "loras", "width", "height", "num_frames", "frame_rate",
                          "seed", *SAMPLING_KEYS, "outpaint"]
    assert list(body["outpaint"]) == ["pad_left", "pad_right", "pad_top", "pad_bottom",
                                      "source_video_id", "audio_strength",
                                      "blend_dilation_stage1"]
    # OutpaintingPanel.h3.test.tsx 255, 273-274: no reference video, no pinned
    # in-outpainting, no stage 2, no freeze.
    assert "reference_video_id" not in body
    assert not {"blend_dilation_stage2", "freeze_source_audio"} & set(body["outpaint"])
    GenerateRequest.model_validate(body)


def test_1_the_inpaint_body_is_the_panels(tmp_path):
    captured = _send("inpaint", tmp_path,
                     common={"prompt": "a quiet street <lora:style-a:0.7>"})
    assert captured["paths"] == ["/api/v1/generate"]
    # The source first, then the mask.
    assert captured["uploads"] == ["video", "video"]
    body = captured["body"]
    # useInpaintForm.h3.test.tsx 277-297: the 32 canvas 1920x1088, 209 frames,
    # 24 fps, the sampling, inpaint's five keys, the tag's LoRA.
    assert body == {
        "prompt": "a quiet street", "loras": [{"name": "style-a", "strength": 0.7}],
        "width": 1920, "height": 1088, "num_frames": 209, "frame_rate": 24, "seed": 1234,
        "num_inference_steps": 20, "shift_video": 12.0, "shift_audio": 3.0,
        "inpaint": {"mask_video_id": "vid-2", "source_video_id": "vid-1",
                    "window_start_sec": 3.333, "audio_strength": 0.5,
                    "blend_dilation_stage1": 1},
    }
    assert list(body) == ["prompt", "loras", "width", "height", "num_frames", "frame_rate",
                          "seed", *SAMPLING_KEYS, "inpaint"]
    assert list(body["inpaint"]) == ["mask_video_id", "source_video_id", "window_start_sec",
                                     "audio_strength", "blend_dilation_stage1"]
    assert "reference_video_id" not in body
    GenerateRequest.model_validate(body)


def test_1_the_loras_third_number_is_the_known_difference(tmp_path):
    """The TS tests' tag ``<lora:Pixar_Toon:0.8:0.3>`` (OutpaintingPanel.h3.test.tsx
    226 / 254): the panel drops the audio strength on MiniMax H3; the Gradio
    tag parser keeps it (MINIMAX_H3_DESIGN.md §6.14, the known differences; the
    server writes it to null on H3)."""
    body = _send("outpaint", tmp_path,
                 common={"prompt": "a wide street <lora:Pixar_Toon:0.8:0.3>"})["body"]
    assert body["loras"] == [{"name": "Pixar_Toon", "strength": 0.8, "audio_strength": 0.3}]


# ------------------------------------------------------- 2. the moved values ---


def test_2_the_moved_values_ride():
    # useRetakeForm.test.tsx 987-997: Strength 0.25, steps 30.4 -> 30.
    body = _body("retake", common={"steps": 30.4}, area={"audio_strength": 0.25})
    assert body["retake"]["audio_strength"] == 0.25
    assert body["num_inference_steps"] == 30
    # OutpaintingPanel.h3.test.tsx 258-275: the mask blur 5 is not left out
    # (LTX's "leave the default out" is not H3's), Strength 0.8.
    out = _body("outpaint", area={"blend": 5, "audio_strength": 0.8})["outpaint"]
    assert (out["blend_dilation_stage1"], out["audio_strength"]) == (5, 0.8)
    assert _body("outpaint")["outpaint"]["blend_dilation_stage1"] == 1
    # useInpaintForm.h3.test.tsx 310-322.
    body = _body("inpaint", common={"steps": 30}, area={"blend": 5, "audio_strength": 0.8})
    assert (body["inpaint"]["blend_dilation_stage1"], body["inpaint"]["audio_strength"]) == (5, 0.8)
    assert body["num_inference_steps"] == 30


def test_2_a_tag_free_prompt_sends_no_loras_and_reads_no_list(tmp_path):
    # useInpaintForm.h3.test.tsx 301-307.
    for kind in EDIT_KINDS:
        captured = _send(kind, tmp_path)
        assert "loras" not in captured["body"], kind
        assert "lora_reads" not in captured, kind


def test_2_unreadable_values_are_sent_as_the_one_rule_says():
    """Blank numbers: sizes and frames 0 (the server's 422 judges them), the
    seed -1, the start 0; an unreadable slider takes the served default."""
    body = _body("retake", common={"seed": None},
                 area={"width": None, "start_sec": None, "frames": None,
                       "audio_strength": None})
    assert (body["seed"], body["width"], body["clips"]) == (-1, 0, [{"num_frames": 0}])
    assert body["retake"] == {"video_id": "vid", "window_start_sec": 0.0, "audio_strength": 0.5}
    body = _body("outpaint", area={"source_width": None, "source_height": None,
                                   "pad_left": None, "blend": None})
    assert (body["width"], body["height"]) == (20, 48)          # the pads alone
    assert (body["outpaint"]["pad_left"], body["outpaint"]["blend_dilation_stage1"]) == (0, 1)
    body = _body("inpaint", area={"source_width": None, "source_height": 0, "start_sec": None})
    assert (body["width"], body["height"]) == (0, 0)
    assert body["inpaint"]["window_start_sec"] == 0.0


# ------------------------------- 3. the Negative fields ride only with NAG on ---


@pytest.mark.parametrize("kind", EDIT_KINDS)
def test_3_the_negative_fields_ride_only_with_nag_on(kind, tmp_path):
    """The panel's ``nagRequestFields`` (the chain tab's ``negative_prompt_fields``):
    all seven on the body's top level while on, after the area's block and
    before the Settings fields; none while off."""
    assert not set(NAG_KEYS) & set(_send(kind, tmp_path)["body"])
    body = _send(kind, tmp_path, nag={"nag_enabled": True, "negative_prompt": "blurry",
                                      "vsf_scale": 2.0},
                 settings={"attention_backend": "sage"})["body"]
    assert {k: body[k] for k in NAG_KEYS} == {
        "negative_prompt": "blurry", "nag_enabled": True, "nag_scale": 11.0, "nag_tau": 2.5,
        "nag_alpha": 0.25, "neg_method": "vsf", "vsf_scale": 2.0}
    assert list(body)[-9:] == [kind, *NAG_KEYS, "attention_backend"]
    assert not set(NAG_KEYS) & set(body[kind])
    (GenerateChainRequest if kind == "retake" else GenerateRequest).model_validate(body)


# --------------------------------------------- 4. pi-H3 and the Settings keys ---


@pytest.mark.parametrize("kind", EDIT_KINDS)
def test_4_pi_h3_sends_its_choice_instead_of_the_sampling(kind):
    # useRetakeForm.test.tsx 927-935, OutpaintingPanel.h3.test.tsx 423-438,
    # useInpaintForm.h3.test.tsx 349-359.
    body = _body(kind, settings={"fast_vae": "4steps"})
    assert body["pi_h3"] == "4steps"
    assert not set(SAMPLING_KEYS) & set(body)
    # off: no pi_h3, the three values (useRetakeForm.test.tsx 949-955).
    body = _body(kind)
    assert "pi_h3" not in body
    assert {k: body[k] for k in SAMPLING_KEYS} == {"num_inference_steps": 20,
                                                  "shift_video": 12.0, "shift_audio": 3.0}


@pytest.mark.parametrize("kind", EDIT_KINDS)
def test_4_the_settings_keys_are_generation_settings_fields(kind):
    """The panel's ``accelerationRequestFields``, as every Gradio H3 send makes
    them (``generation_settings_fields``, pinned against ``build_generate_payload`` by
    test_gradio_h3_chain.py's test 9), at the end of the body."""
    assert not {"vram16_mode", "spark_h3", "keep_reference_latents", "keep_text_conditioning",
                "te_combined_read", "attention_backend", "sol_vae"} & set(_body(kind))
    s = {**SETTINGS, "vram16_mode": False, "fast_vae": "sol", "spark_h3": True,
         "spark_h3_ratio_percent": 13, "spark_h3_full_steps": 1,
         "keep_reference_latents": True, "keep_text_conditioning": True,
         "te_combined_read": True, "attention_backend": "sage"}
    body = _body(kind, settings=s)
    expected = generation_settings_fields(H3, s)
    assert expected["vram16_mode"] is False and expected["sol_vae"] is True
    assert list(body)[-len(expected):] == list(expected)
    assert {k: body[k] for k in expected} == expected


# ------------------------------------------------------------- 5. the canvas ---


def test_5_the_canvas_is_the_panels():
    # outpaintGeometry.test.ts 24-28.
    assert outpaint_canvas(1265, 720, {"pad_left": 7, "pad_right": 8, "pad_top": 24,
                                       "pad_bottom": 24}) == (1280, 768)
    # inpaintWindow.test.ts 171-183.
    assert [round_up_32(px) for px in (768, 1080, 1)] == [768, 1088, 32]
    assert [round_up_32(px) for px in (0, -10, math.nan, None, "")] == [0, 0, 0, 0, 0]
    # useInpaintForm.h3.test.tsx 159: 1920x1080 -> 1920x1088.
    assert inpaint_canvas(1920, 1080) == (1920, 1088)


def test_5_the_uploads_are_the_source_then_the_mask():
    assert edit_uploads("retake", _form("retake", area={"video": "a.mp4"})) == [("video", "a.mp4")]
    assert edit_uploads("inpaint", _form("inpaint", area={"video": "a.mp4", "mask": "m.mp4"})) \
        == [("video", "a.mp4"), ("mask", "m.mp4")]
    assert edit_uploads("outpaint", _form("outpaint")) == []


# --------------------------------------------------------- 6. the prechecks ---


@pytest.mark.parametrize("kind,case", [
    *((k, "empty_prompt") for k in EDIT_KINDS),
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


def _h3_scope(client) -> dict:
    listing = client.get("/api/v1/models").json()
    entry = next(b for b in listing["base_models"] if b["id"] == "MiniMaxH3")
    return {"engine_family": entry["engine_family"],
            "constraints": normalize_constraints(entry["constraints"])}


def _made(helper, client, folder: Path, **kw) -> str:
    """The mp4 an existing test's helper makes (in its own folder, so the one
    file there is it); the helper's own upload is left unused."""
    folder.mkdir()
    helper(client, folder, **kw)
    (path,) = folder.glob("*.mp4")
    return str(path)


def _metadata(client, job_id: str) -> dict:
    out = client.app_context.config.output_dir / job_id / "metadata.json"
    return json.loads(out.read_text("utf-8"))


def _accepted(client, kind, **kw):
    api = ApiClient(_BASE, client=client)
    out = _run(api, kind, _values(kind, scope=_h3_scope(client), **kw))
    assert out[-1][0].startswith("Completed"), out[-1]
    job_id = next(job for _msg, job, _v in reversed(out) if job)
    return job_id, _metadata(client, job_id)


@needs_ffmpeg
def test_7_the_server_takes_the_retake(three_family_client, tmp_path):
    _activate(three_family_client, "MiniMaxH3")
    src = _made(_upload_window_source, three_family_client, tmp_path / "src")  # 384x256
    job_id, meta = _accepted(three_family_client, "retake",
                             area={"video": src, "width": 384, "height": 256, "frames": 124})
    request = meta["request"]
    assert [c["num_frames"] for c in request["clips"]] == [124]
    assert request["retake"]["audio_strength"] == 0.5
    assert request["retake"]["window_start_sec"] == 2.0
    assert (request["retake"]["head_px"], request["retake"]["tail_px"]) == (22, 22)
    assert request["retake"]["regenerate_audio"] is True        # the default, not sent
    assert meta["retake"]["window_px"] == 124
    assert meta["retake"]["window_start_frame"] == 48


@needs_ffmpeg
def test_7_the_server_takes_the_outpaint(three_family_client, tmp_path):
    _activate(three_family_client, "MiniMaxH3")
    src = _made(_outpaint_upload, three_family_client, tmp_path / "src")      # 512x256
    job_id, meta = _accepted(
        three_family_client, "outpaint",
        area={"video": src, "source_width": 512, "source_height": 256, "frames": 39,
              "pad_left": 64, "pad_right": 64, "pad_top": 64, "pad_bottom": 64})
    request = meta["request"]
    assert (request["width"], request["height"], request["num_frames"]) == (640, 384, 39)
    assert request["outpaint"]["blend_dilation_stage1"] == 1
    record = meta["h3"]["outpaint"]
    assert record["canvas"] == [640, 384] and record["source"] == [512, 256]
    assert record["audio_strength"] == 0.5


@needs_ffmpeg
def test_7_the_server_takes_the_inpaint(three_family_client, tmp_path):
    _activate(three_family_client, "MiniMaxH3")
    src = _made(_inpaint_upload, three_family_client, tmp_path / "src")       # 304x272
    mask = _made(_inpaint_mask, three_family_client, tmp_path / "mask")
    job_id, meta = _accepted(
        three_family_client, "inpaint",
        area={"video": src, "mask": mask, "source_width": 304, "source_height": 272,
              "frames": 39, "start_sec": 0.5})
    request = meta["request"]
    assert (request["width"], request["height"]) == (320, 288)
    record = meta["inpaint"]
    assert record["window_start_sec"] == 0.5 and record["window_start_frame"] == 12
    assert record["source_video_id"] != record["mask_video_id"]
    assert record["window_written_frames"] == record["mask_written_frames"] == 39


@needs_ffmpeg
def test_7_a_typed_size_that_is_not_the_sources_is_the_servers_422(three_family_client, tmp_path):
    """The typed size is not checked here: the server's 422 sentence is shown."""
    _activate(three_family_client, "MiniMaxH3")
    src = _made(_outpaint_upload, three_family_client, tmp_path / "src")      # 512x256
    api = ApiClient(_BASE, client=three_family_client)
    before = len(three_family_client.get("/api/v1/jobs").json())
    # 448 typed for a 512-wide source: the canvas 576x384 is on the grid, so the
    # server's cross-check is what refuses it.
    out = _run(api, "outpaint", _values(
        "outpaint", scope=_h3_scope(three_family_client),
        area={"video": src, "source_width": 448, "source_height": 256, "frames": 39,
              "pad_left": 64, "pad_right": 64, "pad_top": 64, "pad_bottom": 64}))
    assert out[-1][1] == ""
    assert "keep region 448x256, reference video 512x256" in out[-1][0], out[-1]
    assert len(three_family_client.get("/api/v1/jobs").json()) == before


# --------------------------------------------------------- 8. LTX refuses it ---


@pytest.mark.parametrize("kind,area,reason", [
    ("retake", {}, "retake.audio_strength is only accepted by MiniMax H3"),
    # A canvas and a length on LTX's grids (1280x768, 8n+1), so the H3 field
    # is what is refused.
    ("outpaint", {"pad_left": 0, "pad_right": 0, "pad_top": 24, "pad_bottom": 24,
                  "frames": 121},
     "outpaint.source_video_id is only accepted by MiniMax H3"),
    ("inpaint", {}, "inpaint.source_video_id is only accepted by MiniMax H3"),
])
def test_8_ltx_refuses_the_h3_edit(three_family_client, tmp_path, kind, area, reason):
    """A page still holding the H3 scope while the server is on LTX 2.3: the
    server's 422 sentence as it is, no job."""
    api = ApiClient(_BASE, client=three_family_client)
    before = len(three_family_client.get("/api/v1/jobs").json())
    out = _run(api, kind, _values(kind, area={**_files(kind, tmp_path), **area}))
    assert out[-1][1] == ""
    assert out[-1][0].startswith(LABELS["en"]["apierr_VALIDATION_ERROR"]), out[-1][0]
    assert reason in out[-1][0], out[-1][0]
    assert len(three_family_client.get("/api/v1/jobs").json()) == before


# ---------------------------------------------------- 9. the tab's structure ---


def _components_under(block) -> list:
    out = []
    for child in getattr(block, "children", []) or []:
        out.append(child)
        out.extend(_components_under(child))
    return out


def _dep(demo, name):
    (dep,) = [d for d in demo.fns.values() if getattr(d.fn, "__name__", "") == name]
    return dep


def _checkbox(demo, key):
    return next(c for c in demo.blocks.values()
                if isinstance(c, gr.Checkbox) and c.label == LABELS["en"][key])


def test_9_the_tab_and_its_areas_follow_their_keys():
    demo = build_ui(_BASE, api_key=None)
    e = demo.h3_edit
    assert e.tab.visible is False
    assert [e.accordions[k].visible for k in EDIT_KINDS] == [False, False, False]
    assert (e.fields["retake"]["width"].value, e.fields["retake"]["height"].value) == (1280, 704)
    assert [e.fields[k]["frames"].value for k in EDIT_KINDS] == [124, 124, 124]
    assert e.fields["outpaint"]["source_width"].value is None

    tab, *areas, width, height = e.fns["on_scope"](H3_SCOPE)[:6]
    sliders = e.fns["on_scope"](H3_SCOPE)[6:]
    assert tab["visible"] is True
    assert [a["visible"] for a in areas] == [True, True, True]
    assert width["step"] == height["step"] == 32
    strength = {"__type__": "update", "minimum": 0.0, "maximum": 1.0, "step": 0.05, "value": 0.5}
    blend = {"__type__": "update", "minimum": 0, "maximum": 15, "step": 1, "value": 1}
    assert list(sliders) == [strength, strength, blend, strength, blend]
    # Each area on its own key.
    only_outpaint = {**H3_SCOPE, "constraints": {k: v for k, v in H3.items()
                                                 if k not in ("retake", "inpaint")}}
    out = e.fns["on_scope"](only_outpaint)
    assert out[0]["visible"] is True
    assert [a["visible"] for a in out[1:4]] == [False, True, False]
    assert out[4] == out[5] == {"__type__": "update"}
    assert out[6] == {"__type__": "update"} and out[7] == strength
    # LTX: the tab and the areas hide, nothing else is written.
    ltx = e.fns["on_scope"](LTX_SCOPE)
    assert ltx[0] == {"__type__": "update", "visible": False}
    assert all(u == {"__type__": "update", "visible": False} for u in ltx[1:4])
    assert all(u == {"__type__": "update"} for u in ltx[4:])
    assert len(ltx) == 1 + 3 + 2 + 5


@pytest.mark.parametrize("kind", EDIT_KINDS)
def test_9_the_generate_wiring_takes_the_values_by_the_name_constants(kind):
    demo = build_ui(_BASE, api_key=None)
    e = demo.h3_edit
    dep = _dep(demo, f"h3_edit_{kind}_generate")
    ins = list(dep.inputs)
    n_own = len(H3_EDIT_COMMON_FIELDS) - 1 + len(H3_EDIT_FIELDS[kind])
    assert len(ins) == 1 + n_own + TAIL_LENGTH == {"retake": 41, "outpaint": 45,
                                                   "inpaint": 43}[kind]
    assert ins[0].label == LABELS["en"]["lbl_prompt"]
    assert ins[1:1 + n_own] == e.own_inputs(kind)
    assert ins[1:5] == [e.common["seed"], e.sampling.steps, e.sampling.shift_video,
                        e.sampling.shift_audio]
    # The tail is the chain tab's (the same GenerationShared).
    chain = _dep(demo, "h3_chain_generate")
    assert ins[1 + n_own:] == list(chain.inputs)[-TAIL_LENGTH:]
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
def test_9_one_guide_wiring_per_area_hidden_and_always_last_and_not_on_the_rows(
        kind, n_own_triggers):
    """Outpainting's and Inpainting's comfort guides: one wiring each, on the
    source size, the frames (and Outpainting's pads), the config, the two
    States and the language."""
    demo = build_ui(_BASE, api_key=None)
    e = demo.h3_edit
    gen = _dep(demo, f"h3_edit_{kind}_generate")
    dep = _dep(demo, f"h3_edit_on_{kind}_guide")
    assert dep.show_progress == "hidden" and dep.trigger_mode == "always_last"
    assert list(dep.inputs)[:-2] == list(gen.inputs)
    assert isinstance(list(dep.inputs)[-2], gr.State)
    assert list(dep.inputs)[-1].label == LABELS["en"]["lbl_lang"]
    assert list(dep.outputs) == [getattr(e, f"{kind}_guide_md")]
    own = e.fields[kind]
    assert dep.targets[:3] == [(own[name]._id, "change")
                               for name in ("source_width", "source_height", "frames")]
    assert all(event == "change" for _id, event in dep.targets)
    assert len(dep.targets) == n_own_triggers + 4
    # The Settings rows are the guide's inputs too, never its triggers.
    triggers = {block_id for block_id, _event in dep.targets}
    for key in ROW_KEYS:
        box = _checkbox(demo, key)
        assert box in list(gen.inputs), key
        assert box._id not in triggers, key


def test_9_every_scope_wiring_of_the_tab_hides_its_progress_and_no_load_is_added():
    demo = build_ui(_BASE, api_key=None)
    e = demo.h3_edit
    scope_state = list(_dep(demo, "h3_edit_on_scope").inputs)[0]
    tab_ids = {b._id for b in _components_under(e.tab)}
    wired = [d for d in demo.fns.values()
             if any(t[0] == scope_state._id for t in d.targets)
             and {x._id for x in d.outputs} & tab_ids]
    assert sorted(d.fn.__name__ for d in wired) == [
        "h3_edit_on_inpaint_guide", "h3_edit_on_outpaint_guide", "h3_edit_on_scope",
        "sampling_row_updates"]
    assert all(d.show_progress == "hidden" for d in wired)
    # The tab's own sampling row: two lock wirings (scope, Fast VAE radio).
    rows = [d for d in demo.fns.values() if getattr(d.fn, "__name__", "") == "sampling_row_updates"
            and list(d.outputs)[0] is e.sampling.steps]
    assert len(rows) == 2 and all(d.show_progress == "hidden" for d in rows)
    # ui.py's four page-load events, no more (VERIFICATION_LOG §35).
    assert sum(1 for d in demo.fns.values() if any(t[1] == "load" for t in d.targets)) == 4


def test_9_the_other_tabs_are_as_they_were():
    demo = build_ui(_BASE, api_key=None)
    edit_ids = {demo.h3_edit.tab._id} | {b._id for b in _components_under(demo.h3_edit.tab)}
    # The LTX Clip Chain's dispatch and the H3 chain's generate: the same
    # inputs as before (plus the three Dynamic Prompts checkboxes of stage 6
    # and the eight controls of 台帳 1-316 の A の段 5b), none of them on the
    # Edit tab.
    chain = _dep(demo, "chain_dispatch")
    assert len(chain.inputs) == 122
    h3_chain = _dep(demo, "h3_chain_generate")
    assert len(h3_chain.inputs) == 242
    dispatch = next(d for d in demo.fns.values() if getattr(d.fn, "__name__", "") == "dispatch")
    for dep in (chain, h3_chain, dispatch):
        assert not edit_ids & {x._id for x in dep.inputs}
    # The Edit tab's wirings write only the Edit tab's controls.
    names = {"h3_edit_on_scope", "h3_edit_on_outpaint_guide", "h3_edit_on_inpaint_guide",
             *(f"h3_edit_{k}_generate" for k in EDIT_KINDS)}
    for dep in [d for d in demo.fns.values() if getattr(d.fn, "__name__", "") in names]:
        assert {x._id for x in dep.outputs} <= edit_ids, dep.fn.__name__


# ------------------------------------ 10. Outpainting's and Inpainting's guides ---


def test_10_outpaintings_guide_is_singles_marker_at_the_canvas():
    limits = {"max_num_frames": 481, "comfort_budgets": {"h3": {
        "spatial_factor": 32, "temporal_factor": 8, "rows": [], "single_rows_budget": 219516}}}
    cfg = {"limits": limits}
    # A 1920x1088 canvas with no conditioning: 362 frames (test_gradio_h3_chain's
    # bare clip at 1920x1088), the panel's h3ComfortFrames(canvas, budget, 22, ...).
    area = {"source_width": 1856, "source_height": 1024, "pad_left": 32, "pad_right": 32,
            "pad_top": 32, "pad_bottom": 32, "frames": 345}
    expected = h3_client_math.h3_comfort_frames(1920, 1088, budget=219516, min_frames=22,
                                                max_frames=481)
    assert expected == 362
    assert outpaint_guide(_form("outpaint", area=area), cfg, "en") == \
        "Comfort-limit guide: 362 frames"
    assert outpaint_guide(_form("outpaint", area={**area, "frames": 379}), cfg, "ja") == (
        "快適上限の目安: 362フレーム — **VRAM不足で生成に失敗する可能性があります。**")
    # The source size not typed yet, LTX, no rows line: no line.
    assert outpaint_guide(_form("outpaint", area={**area, "source_width": None}), cfg) == ""
    assert outpaint_guide(_form("outpaint", area=area, scope=LTX_SCOPE), cfg) == ""
    assert outpaint_guide(_form("outpaint", area=area), {}) == ""
    # The wired function reads the generate values, the config and the language.
    demo = build_ui(_BASE, api_key=None)
    fn = demo.h3_edit.fns["on_outpaint_guide"]
    assert fn(*_values("outpaint", area=area), cfg, "en") == "Comfort-limit guide: 362 frames"


def test_10_inpaintings_guide_is_singles_marker_at_the_32_canvas_within_22_345():
    """useInpaintForm.h3.test.tsx 428-437: h3ComfortFrames(the 32 canvas with
    no conditioning, the rows line, 22, 345) -- the panel's frames field
    (inpaintWindow.ts H3_INPAINT_FRAMES_MIN / MAX), not the served grid."""
    limits = {"max_num_frames": 481, "comfort_budgets": {"h3": {
        "spatial_factor": 32, "temporal_factor": 8, "rows": [], "single_rows_budget": 219516}}}
    cfg = {"limits": limits}
    # 1920x1080 -> the canvas 1920x1088: 362 bare over the served grid, but
    # the panel's field stops at 345.
    area = {"source_width": 1920, "source_height": 1080, "frames": 209}
    assert inpaint_canvas(1920, 1080) == (1920, 1088)
    assert h3_client_math.h3_comfort_frames(1920, 1088, budget=219516, min_frames=22,
                                            max_frames=481) == 362
    assert INPAINT_GUIDE_FRAMES == {"min": 22, "max": 345}
    expected = h3_client_math.h3_comfort_frames(1920, 1088, budget=219516, min_frames=22,
                                                max_frames=345)
    assert expected == 345
    assert inpaint_guide(_form("inpaint", area=area), cfg, "en") == \
        "Comfort-limit guide: 345 frames"
    # A larger canvas, where the line falls inside the field: 2560x1440 (on the
    # 32 grid already).
    big = {"source_width": 2560, "source_height": 1440, "frames": 481}
    big_frames = h3_client_math.h3_comfort_frames(2560, 1440, budget=219516, min_frames=22,
                                                  max_frames=345)
    assert big_frames is not None and big_frames < 345
    assert inpaint_guide(_form("inpaint", area=big), cfg, "ja") == (
        f"快適上限の目安: {big_frames}フレーム — **VRAM不足で生成に失敗する可能性があります。**")
    # The size not typed yet (the canvas unknown), LTX, no rows line: no line.
    assert inpaint_guide(_form("inpaint", area={**area, "source_height": None}), cfg) == ""
    assert inpaint_guide(_form("inpaint", area=area, scope=LTX_SCOPE), cfg) == ""
    assert inpaint_guide(_form("inpaint", area=area), {}) == ""
    # The wired function reads the generate values, the config and the language.
    demo = build_ui(_BASE, api_key=None)
    fn = demo.h3_edit.fns["on_inpaint_guide"]
    assert fn(*_values("inpaint", area=area), cfg, "en") == "Comfort-limit guide: 345 frames"


# ------------------------------------------------------ 11. language switch ---


_NEW_KEYS = (
    "tab_h3_edit", "h3e_retake_accordion", "h3e_outpaint_accordion", "h3e_inpaint_accordion",
    "h3e_lbl_retake_video", "h3e_lbl_retake_start", "h3e_lbl_retake_frames",
    "h3e_lbl_outpaint_video", "h3e_lbl_inpaint_video", "h3e_lbl_inpaint_mask",
    "h3e_lbl_inpaint_start", "h3e_lbl_source_width", "h3e_lbl_source_height", "h3e_h_pads",
    "h3e_lbl_pad_left", "h3e_lbl_pad_right", "h3e_lbl_pad_top", "h3e_lbl_pad_bottom",
    "h3e_lbl_blend", "h3e_lbl_audio_strength", "h3e_info_audio_strength", "h3e_btn_retake",
    "h3e_btn_outpaint", "h3e_btn_inpaint", "h3e_msg_video_required", "h3e_msg_mask_required",
    "h3e_msg_uploading_mask",
)


def test_11_the_language_switch_keeps_its_arity_and_the_new_keys_exist():
    demo = build_ui(_BASE, api_key=None)
    updates = demo.switch_language("ja", {}, None)
    assert len(updates) == len(demo.label_registry) + 2 == len(demo.lang_switch_outputs)
    for key in _NEW_KEYS:
        assert LABELS["en"].get(key) and LABELS["ja"].get(key), key
    idx = next(i for i, (comp, _key, _attr) in enumerate(demo.label_registry)
               if comp is demo.h3_edit.tab)
    assert updates[idx]["label"] == "Edit（MiniMax H3）"
    # The panel's words (strings.ts edit.*).
    assert LABELS["en"]["h3e_info_audio_strength"] == (
        "0 regenerates the sound. 1 keeps the original sound.")
    assert LABELS["ja"]["h3e_lbl_audio_strength"] == "音声の Strength"
    assert LABELS["ja"]["h3e_btn_inpaint"] == "Inpaintingを実行"
    # Retake's button is the panel's sub-tab name (edit.subTabs.retake): this
    # form has no timeline selection for the panel's button text to name.
    assert LABELS["en"]["h3e_btn_retake"] == LABELS["ja"]["h3e_btn_retake"] == "Retake"
