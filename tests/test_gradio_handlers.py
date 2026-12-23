"""Unit tests for the Gradio UI handlers.

These never touch the server: ApiClient is fed an ``httpx.MockTransport`` so we
can assert on the exact request paths/headers/JSON it emits, and drive the
yield-based generate flow without a live backend.
"""

from __future__ import annotations

import json
import re
import string
import struct
import warnings
import wave

import httpx
import pytest

from api import models as api_models
from gradio_ui import (
    ADAPTER_NONE,
    PRESETS,
    ApiClient,
    apply_preset,
    build_adapter_choices,
    build_jobs_rows,
    build_preset_choices,
    build_ui,
    check_chain_total,
    delete_finished_jobs,
    format_api_error,
    format_job_error,
    format_status,
    handlers,
    make_chain_handler,
    make_generate_handler,
    pick_default_preset,
)
from gradio_ui.handlers import (
    CONFIG_RETRY_MAX_ATTEMPTS,
    _format_running_progress,
    _resolve_poll,
    _snap_frame_rate,
    a2v_audio_change_handler,
    build_a2v_chain_payload,
    make_mp4_info_handler,
    spark_h3_payload,
    suggest_frames_for_audio,
)
from gradio_ui.i18n import LABELS, L
from gradio_ui.presets import KF_MAX_SLOTS


def _make_client(handler, *, api_key: str | None = "secret") -> ApiClient:
    transport = httpx.MockTransport(handler)
    hc = httpx.Client(transport=transport)
    return ApiClient("http://test", api_key=api_key, client=hc)


def _record(answer: httpx.Response | None = None):
    """``(api, calls)`` of a mock server. ``calls`` gets each request as
    ``(method, path under /api/v1, JSON body)``, an upload with its file name
    in place of the body. A request without the key is a 401; an upload answers
    ``id:<file name>``; /loras lists one style LoRA; anything else answers
    ``answer`` (default: the job ``job-1``)."""
    calls: list[tuple] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/api/v1")
        if path.startswith("/upload/"):
            name = re.search(rb'filename="([^"]+)"', request.content)[1].decode()
            calls.append((request.method, path, name))
        else:
            calls.append((request.method, path, json.loads(request.content or "null")))
        if request.headers.get("authorization") != "Bearer secret":
            return httpx.Response(401, json={})
        if path.startswith("/upload/"):
            return httpx.Response(200, json={f"{path.rsplit('/', 1)[-1]}_id": f"id:{name}"})
        if path == "/loras":
            return httpx.Response(200, json={"loras": [{"name": "neon-city", "kind": "style"}]})
        return answer or httpx.Response(200, json={"job_id": "job-1"})

    return _make_client(handler), calls


@pytest.fixture()
def media(tmp_path, monkeypatch):
    """The working folder holds a small file of each kind, so that a table row
    can name one. ``voice.wav`` has no readable length: the A2V length check
    leaves it to the server."""
    for name in ("a.png", "b.png", "c.png", "ref.mp4", "ref.txt", "voice.wav", "clip.mp3"):
        (tmp_path / name).write_bytes(b"RIFF....WAVEfmt ")
    monkeypatch.chdir(tmp_path)


def _real_wav(path, seconds, sr=16000):
    """Write a real (readable) mono 16-bit PCM wav of ``seconds`` at ``path``."""
    n = int(seconds * sr)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(struct.pack("<%dh" % n, *([0] * n)))
    return str(path)


# --------------------------------------------------------------------------- #
# ApiClient: path, method, auth header, multipart, returned value.
# --------------------------------------------------------------------------- #
_ANSWER = {"server": "running", "image_id": "img-42", "video_id": "vid-43", "audio_id": "aud-44"}


@pytest.mark.parametrize("name, args, method, path, result", [pytest.param(*row, id=row[0]) for row in [
    ("get_status", (), "GET", "/status", _ANSWER),
    ("get_config", (), "GET", "/config", _ANSWER),
    ("load_pipeline", (), "POST", "/pipeline/load", _ANSWER),
    ("unload_pipeline", (), "POST", "/pipeline/unload", _ANSWER),
    ("list_jobs", (), "GET", "/jobs", _ANSWER),
    ("get_job", ("abc123",), "GET", "/jobs/abc123", _ANSWER),
    ("delete_job", ("j9",), "DELETE", "/jobs/j9", _ANSWER),
    ("upload_image", ("a.png",), "POST", "/upload/image", "img-42"),
    ("upload_video", ("ref.mp4",), "POST", "/upload/video", "vid-43"),
    ("upload_audio", ("voice.wav",), "POST", "/upload/audio", "aud-44"),
]])
def test_each_api_call_goes_to_its_path_with_the_key(media, name, args, method, path, result):
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_ANSWER)

    assert getattr(_make_client(handler), name)(*args) == result
    (request,) = requests
    assert (request.method, str(request.url)) == (method, f"http://test/api/v1{path}")
    assert request.headers["authorization"] == "Bearer secret"
    multipart = request.headers.get("content-type", "").startswith("multipart/")
    assert multipart is name.startswith("upload_")


# --------------------------------------------------------------------------- #
# format_status: pure formatter against a fake /status body.
# --------------------------------------------------------------------------- #
def test_format_status_english():
    line = format_status({
        "server": "running",
        "version": "0.4.0",
        "pipeline_loaded": True,
        "pipeline_type": "distilled",
        "gpu": {"name": "RTX 4080", "vram_free_mb": 9812, "vram_total_mb": 16376},
        "vram_optimization": {"low_vram_mode": True, "low_vram_profile": "16gb_safe"},
        "queue": {"mode": "single_job_in_memory", "pending": 1, "running": 0, "completed": 3,
                  "failed": 0},
    })
    assert "server=running v0.4.0" in line
    assert "Pipeline: loaded (distilled)" in line
    assert "RTX 4080" in line
    assert "free 9812 / 16376 MB" in line
    assert "Low-VRAM: ON (profile=16gb_safe)" in line
    assert "Queue: running 0 / waiting 1 / done 3" in line


def test_format_status_not_loaded_and_no_queue():
    line = format_status({
        "server": "running", "version": "0.4.0", "pipeline_loaded": False,
        "gpu": {"name": None, "vram_free_mb": 0, "vram_total_mb": 0},
        "vram_optimization": {"low_vram_mode": False, "low_vram_profile": "default"},
    })
    assert "Pipeline: not loaded" in line
    assert "Low-VRAM: OFF" in line
    assert "Queue" not in line  # omitted when absent


# --------------------------------------------------------------------------- #
# The four sends ("routes") and the body each makes of the same values: the
# Generate tab's single request, its A2V (LTX: a one-clip chain), Clip Chain,
# and the single request on MiniMax H3's constraints (_ROUTES below).
# --------------------------------------------------------------------------- #
def _until_started(gen):
    """Every yield up to the started job (the poll loop, with its 1s sleeps,
    never runs), or all of them when the send is refused."""
    outs = []
    for out in gen:
        outs.append(out)
        if out[1]:
            gen.close()
            break
    return outs


def _kf_args(*slots):
    """The keyframe grid: (enabled, image_path, frame_idx, strength) tuples,
    KF_MAX_SLOTS long; the slots left out are disabled and empty."""
    filled = list(slots) + [(False, None, 0, 0.8)] * (KF_MAX_SLOTS - len(slots))
    return filled[:KF_MAX_SLOTS]


def _generate(api, prompt="A calm river", negative="blurry", slots=(), width=512, height=320,
              crop=(False, 0, 0), frames=49, fps=24.0, seed=7, adapter=(), **kw):
    """The Generate tab's send. ``adapter``: the positional values after the
    seed (name, strength, control adherence, reference strength, video, config)."""
    return _until_started(make_generate_handler(api)(
        prompt, negative, _kf_args(*slots), width, height, *crop, frames, fps, seed,
        *adapter, **kw))


def _chain_args(prompt="A calm river", negative="blurry", width=512, height=320,
                crop=(False, 0, 0), fps=24.0, seed=7, overlap=2, overlap_strength=0.4,
                clips=(("Clip one override", 121), ("", 129)), start=(None, 0.8)):
    """Clip Chain's positional values: the 24 fixed slots flattened, the ones
    past ``clips`` ((prompt, frames) each) disabled; ``start`` is slot 1's
    image and strength."""
    slots = [[True, *c] for c in clips] + [[False, "", 121]] * (24 - len(clips))
    slots[0] = [*slots[0], *start]
    return [prompt, negative, width, height, *crop, fps, seed, overlap, overlap_strength,
            *(v for slot in slots for v in slot)]


_CHAIN_VALUES = ("prompt", "negative", "width", "height", "crop", "fps", "seed", "overlap",
                 "overlap_strength", "clips", "start")


def _chain(api, **kw):
    """Clip Chain's send: ``_chain_args``' values by name, the rest as keywords."""
    values = {k: kw.pop(k) for k in _CHAIN_VALUES if k in kw}
    return _until_started(make_chain_handler(api)(*_chain_args(**values), **kw))


#: /config-style constraints of MiniMax H3 (sampling sliders + the pi-H3 values).
_H3_PI_CONSTRAINTS = {
    "num_frames": {"step": 17, "offset": 5, "min": 22, "max": 481},
    "dimension_multiple": 32,
    "frame_rate": {"min": 24, "max": 24},
    "sampling": {
        "num_inference_steps": {"min": 1, "max": 50, "step": 1, "default": 20},
        "shift_video": {"min": 1, "max": 20, "step": 0.1, "default": 12},
        "shift_audio": {"min": 1, "max": 20, "step": 0.1, "default": 3},
    },
    "pi_h3": {
        "4steps": {"num_inference_steps": 4, "shift_video": 12.0, "shift_audio": 3.0},
        "2steps": {"num_inference_steps": 2, "shift_video": 12.0, "shift_audio": 3.0},
        "v15_4steps": {"num_inference_steps": 4, "shift_video": 12.0, "shift_audio": 3.0},
        "v15_2steps": {"num_inference_steps": 2, "shift_video": 12.0, "shift_audio": 3.0},
    },
}
_H3_VALUES = {"width": 640, "height": 384, "frames": 124, "constraints": _H3_PI_CONSTRAINTS,
              "num_inference_steps": 6, "shift_video": 11.0, "shift_audio": 2.5}

# No step count in the LTX single body: the server writes the family's own.
_SINGLE_BODY = {
    "prompt": "A calm river", "negative_prompt": "blurry", "width": 512, "height": 320,
    "crop_output": None, "num_frames": 49, "frame_rate": 24.0, "guidance_scale": 1.0,
    "seed": 7, "pipeline": "distilled", "conditioning_images": [],
}
_H3_BODY = {**_SINGLE_BODY, "width": 640, "height": 384, "num_frames": 124,
            "num_inference_steps": 6, "shift_video": 11.0, "shift_audio": 2.5}
_A2V_HEAD = {
    "prompt": "A calm river", "negative_prompt": "blurry", "width": 512, "height": 320,
    "crop_output": None, "frame_rate": 24.0, "num_inference_steps": 8, "guidance_scale": 1.0,
    "seed": 7, "pipeline": "distilled", "overlap_frames": 3, "overlap_strength": 0.5,
    "clips": [{"num_frames": 49}], "source_audio": {"audio_id": "id:voice.wav"},
}
_A2V_BODY = {**_A2V_HEAD, "stage2_window": "full_length"}
# A blank clip prompt is left out; the clips keep the slots' order.
_CHAIN_BODY = {
    "prompt": "A calm river", "negative_prompt": "blurry", "width": 512, "height": 320,
    "crop_output": None, "frame_rate": 24.0, "num_inference_steps": 8, "guidance_scale": 1.0,
    "seed": 7, "pipeline": "distilled", "overlap_frames": 2, "overlap_strength": 0.4,
    "chunked_upsample": False,
    "clips": [{"num_frames": 121, "prompt": "Clip one override"}, {"num_frames": 129}],
}

#: route -> (send, its own arguments, path, the body at the defaults)
_ROUTES = {
    "single": (_generate, {}, "/generate", _SINGLE_BODY),
    "a2v": (_generate, {"src_audio": "voice.wav"}, "/generate/chain", _A2V_BODY),
    "chain": (_chain, {}, "/generate/chain", _CHAIN_BODY),
    "h3": (_generate, _H3_VALUES, "/generate", _H3_BODY),
}
_LTX_ROUTES = ("single", "a2v", "chain")


def _send(route, answer=None, **kw):
    """``(yields, calls)`` of one send."""
    api, calls = _record(answer)
    send, own, _path, _body = _ROUTES[route]
    return send(api, **{**own, **kw}), calls


def _sent(route, **kw) -> dict:
    """The body of one send."""
    _outs, calls = _send(route, **kw)
    method, path, body = calls[-1]
    assert (method, path) == ("POST", _ROUTES[route][2])
    return body


def _text(body: dict) -> str:
    """The body as text: comparing it also compares the keys' order and tells
    ``true`` from 1 and 24.0 from 24."""
    return json.dumps(body, indent=1)


@pytest.mark.parametrize("route, uploads, started", [
    ("single", [], "Job started (t2v): job-1"),
    ("a2v", [("POST", "/upload/audio", "voice.wav")], "Job started (a2v): job-1"),
    ("chain", [], "Chain job started (2 clips): job-1"),
    ("h3", [], "Job started (t2v): job-1"),
], ids=["single", "a2v", "chain", "h3"])
def test_the_request_at_the_defaults(media, route, uploads, started):
    outs, calls = _send(route)
    _send_fn, _own, path, body = _ROUTES[route]
    assert calls[:-1] == uploads
    assert calls[-1][:2] == ("POST", path) and _text(calls[-1][2]) == _text(body)
    assert outs[-1] == (started, "job-1", None)


# --------------------------------------------------------------------------- #
# The settings, on every route: each route names every setting on lines of its
# own, so a setting missing from one of them shows only in that route's row.
# --------------------------------------------------------------------------- #
_NAG = {"nag_enabled": True, "nag_scale": 9.0, "nag_tau": 3.0, "nag_alpha": 0.4,
        "neg_method": "vsf", "vsf_scale": 2.0}
_SPARK = {"spark_h3": True, "spark_h3_ratio_percent": 10, "spark_h3_full_steps": 1}

#: setting -> (what the tab passes, the keys it puts in the body, a value that
#: leaves the body as it is). In the order of the keys in the body.
_SETTINGS = {
    "crop": ({"crop": (True, 448, 256)}, {"crop_output": {"width": 448, "height": 256}},
             {"crop": (False, 448, 256)}),
    "frame_rate": ({"fps": 29.97}, {"frame_rate": 30.0}, {"fps": 23.976}),
    "nag": (_NAG, _NAG, {**_NAG, "nag_enabled": False}),
    "attention_backend": ({"attention_backend": "sdpa"}, {"attention_backend": "sdpa"},
                          {"attention_backend": "sage"}),
    "block_swap_prefetch": ({"block_swap_prefetch": False}, {"block_swap_prefetch": False},
                            {"block_swap_prefetch": True}),
    "keep_resident": ({"keep_resident": True}, {"keep_resident": True},
                      {"keep_resident": False}),
    "fused_gguf_dequant_kernel": ({"fused_gguf_dequant_kernel": False},
                                  {"fused_gguf_dequant_kernel": False},
                                  {"fused_gguf_dequant_kernel": True}),
    "vae_mode": ({"vae_mode": "prune_vaed"}, {"vae_mode": "prune_vaed"},
                 {"vae_mode": "default"}),
    "keep_resident_embeddings": ({"keep_resident_embeddings": True},
                                 {"keep_resident_embeddings": True},
                                 {"keep_resident_embeddings": False}),
    "embed_mp4_metadata": ({"embed_mp4_metadata": False}, {"embed_mp4_metadata": False},
                           {"embed_mp4_metadata": True}),
    # MiniMax H3's single request only.
    "vram16_mode": ({"vram16_mode": False}, {"vram16_mode": False}, {"vram16_mode": True}),
    "sol_vae": ({"sol_vae": True}, {"sol_vae": True}, {"sol_vae": False}),
    # The ratio slider's percent is sent divided by 100.
    "spark_h3": (_SPARK, {"spark_h3": True, "spark_h3_topk_ratio": 0.1, "spark_h3_full_steps": 1},
                 {**_SPARK, "spark_h3": False}),
}
_H3_SETTINGS = ("vram16_mode", "sol_vae", "spark_h3")
_LTX_SETTINGS = tuple(s for s in _SETTINGS if s not in ("vram16_mode", "sol_vae"))


@pytest.mark.parametrize("route, setting", [
    *((route, setting) for route in _LTX_ROUTES for setting in _LTX_SETTINGS),
    *(("h3", setting) for setting in _H3_SETTINGS),
])
def test_a_setting_adds_its_keys_last_and_nothing_at_its_default(media, route, setting):
    args, keys, unset = _SETTINGS[setting]
    body = _ROUTES[route][3]
    assert _text(_sent(route, **args)) == _text({**body, **keys})
    assert _text(_sent(route, **unset)) == _text(body)


@pytest.mark.parametrize("route, settings", [
    *(pytest.param(route, _LTX_SETTINGS, id=route) for route in _LTX_ROUTES),
    pytest.param("h3", _H3_SETTINGS, id="h3")])
def test_all_settings_at_once_keep_the_order_of_the_table(media, route, settings):
    args = {k: v for s in settings for k, v in _SETTINGS[s][0].items()}
    keys = {k: v for s in settings for k, v in _SETTINGS[s][1].items()}
    assert _text(_sent(route, **args)) == _text({**_ROUTES[route][3], **keys})


@pytest.mark.parametrize("choice", ["4steps", "2steps", "v15_4steps", "v15_2steps"])
def test_generate_handler_pi_h3_sends_the_choice_last_and_no_sampling(choice):
    expected = {k: v for k, v in _H3_BODY.items()
                if k not in ("num_inference_steps", "shift_video", "shift_audio")}
    assert _text(_sent("h3", pi_h3=choice, vram16_mode=False)) == _text(
        {**expected, "vram16_mode": False, "pi_h3": choice})


@pytest.mark.parametrize("route, choice", [
    ("h3", "off"), ("single", "4steps"), ("single", "v15_4steps")])
def test_pi_h3_off_or_not_served_leaves_the_request_as_it_is(route, choice):
    assert _sent(route, pi_h3=choice) == _ROUTES[route][3]


def test_spark_h3_payload_is_empty_when_off_and_three_keys_when_on():
    assert spark_h3_payload(False, 13, 1) == {}
    assert spark_h3_payload(True, 20, 2) == {
        "spark_h3": True, "spark_h3_topk_ratio": 0.2, "spark_h3_full_steps": 2}
    # A slider may hand over a float; the percent is divided, not rounded.
    out = spark_h3_payload(True, 13.0, 0.0)
    assert out["spark_h3_topk_ratio"] == 0.13 and out["spark_h3_full_steps"] == 0
    assert isinstance(out["spark_h3_full_steps"], int)


@pytest.mark.parametrize("name, value", [
    ("ATTENTION_BACKEND_DEFAULT", "sage"),
    ("BLOCK_SWAP_PREFETCH_DEFAULT", True),
    ("KEEP_RESIDENT_DEFAULT", False),
    ("FUSED_GGUF_DEQUANT_KERNEL_DEFAULT", True),
    ("KEEP_RESIDENT_EMBEDDINGS_DEFAULT", False),
    ("EMBED_MP4_METADATA_DEFAULT", True),
    ("VRAM16_MODE_DEFAULT_H3", True),
])
def test_the_default_constants_mirror_the_apis(name, value):
    # "Send only what differs from the default" breaks when the two part.
    assert getattr(handlers, name) == value
    assert getattr(api_models, name) == value


# --------------------------------------------------------------------------- #
# Keyframes, control adapter, prompt LoRA tags.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("route, mode", [("single", "i2v"), ("a2v", "a2v")])
def test_generate_multi_keyframe_uploads_in_slot_order(media, route, mode):
    outs, calls = _send(route, slots=[
        (True, "a.png", 0, 0.8), (False, "ref.txt", 8, 0.5),  # filled but disabled: skipped
        (True, "b.png", 32, 0.6), (True, "c.png", 64, 0.4)])
    assert [c for c in calls if c[1] == "/upload/image"] == [
        ("POST", "/upload/image", name) for name in ("a.png", "b.png", "c.png")]
    # The default strength (0.8) is left out: MiniMax H3 refuses any strength.
    images = [{"image_id": "id:a.png", "frame_idx": 0},
              {"image_id": "id:b.png", "frame_idx": 32, "strength": 0.6},
              {"image_id": "id:c.png", "frame_idx": 64, "strength": 0.4}]
    assert calls[-1][2] == {**_ROUTES[route][3], **(
        {"conditioning_images": images} if route == "single"
        else {"clips": [{"num_frames": 49, "conditioning_images": images}]})}
    assert [n in out[0] for n, out in zip(("1/3", "2/3", "3/3"), outs)] == [True] * 3
    assert f"({mode})" in outs[-1][0]


def test_chain_clip0_conditioning_present_only_when_image_set(media):
    outs, calls = _send("chain", start=("a.png", 0.65))
    assert calls[:-1] == [("POST", "/upload/image", "a.png")]
    assert calls[-1][2] == {**_CHAIN_BODY, "clips": [
        {"num_frames": 121, "prompt": "Clip one override",
         "conditioning_images": [{"image_id": "id:a.png", "frame_idx": 0, "strength": 0.65}]},
        {"num_frames": 129}]}


@pytest.mark.parametrize("route", ["single", "a2v"])
@pytest.mark.parametrize("adapter, control, reference, keys", [
    ("canny-control", 1.0, 1.0,
     {"loras": [{"name": "canny-control", "strength": 1.5}], "reference_video_id": "id:ref.mp4"}),
    ("canny-control", 0.6, 0.7,
     {"loras": [{"name": "canny-control", "strength": 1.5}], "reference_video_id": "id:ref.mp4",
      "conditioning_attention_strength": 0.6, "reference_video_strength": 0.7}),
    (ADAPTER_NONE, 0.6, 0.7, {}),
], ids=["strengths_at_1", "strengths_below_1", "no_adapter"])
def test_the_adapter_sends_its_video_and_the_strengths_below_1(
        media, route, adapter, control, reference, keys):
    _outs, calls = _send(route, width=1280, height=768,
                         adapter=(adapter, 1.5, control, reference, "ref.mp4", {}))
    assert [c for c in calls if c[1] == "/upload/video"] == (
        [("POST", "/upload/video", "ref.mp4")] if keys else [])
    assert _text(calls[-1][2]) == _text(
        {**_ROUTES[route][3], "width": 1280, "height": 768, **keys})


@pytest.mark.parametrize("route", _LTX_ROUTES)
def test_a_prompt_lora_tag_is_taken_out_and_sent(media, route):
    _outs, calls = _send(route, prompt="a city <lora:neon-city:0.7> at dusk")
    assert calls[0] == ("GET", "/loras", None)
    assert _text(calls[-1][2]) == _text({
        **_ROUTES[route][3], "prompt": "a city at dusk",
        "loras": [{"name": "neon-city", "strength": 0.7}]})


@pytest.mark.parametrize("route", _LTX_ROUTES)
def test_a_missing_negative_prompt_is_sent_empty(media, route):
    assert _sent(route, negative=None) == {**_ROUTES[route][3], "negative_prompt": ""}


def test_chain_per_clip_prompt_lora_is_preserved():
    _outs, calls = _send("chain", clips=[("hero <lora:foo:1.0>", 121), ("", 129)])
    assert calls == [("POST", "/generate/chain", {**_CHAIN_BODY, "clips": [
        {"num_frames": 121, "prompt": "hero <lora:foo:1.0>"}, {"num_frames": 129}]})]


# --------------------------------------------------------------------------- #
# Refusals: before any call, by the server, by a failed upload.
# --------------------------------------------------------------------------- #
def _canny(video, config=None):
    return ("canny-control", 1.0, 1.0, 1.0, video, config)


@pytest.mark.parametrize("args, key, values", [
    pytest.param({"prompt": "   "}, "msg_prompt_required", {}, id="empty_prompt"),
    pytest.param({"prompt": "", "ui_lang": "ja"}, "msg_prompt_required", {}, id="japanese"),
    pytest.param({"negative": "   ", "nag_enabled": True}, "nag_msg_negative_required", {},
                 id="nag_without_negative"),
    pytest.param({"slots": [(True, None, 0, 0.8)]}, "msg_kf_missing_image", {"n": 1},
                 id="keyframe_without_image"),
    pytest.param({"slots": [(False, None, 0, 0.8), (True, "a.png", -1, 0.8)]},
                 "msg_kf_negative_frame", {"n": 2}, id="keyframe_before_the_start"),
    pytest.param({"adapter": _canny(None)}, "msg_ref_video_required", {},
                 id="adapter_without_video"),
    pytest.param({"adapter": _canny("ref.txt")}, "msg_ref_bad_extension",
                 {"exts": ".mp4, .mov, .webm, .mkv"}, id="adapter_with_a_text_file"),
    pytest.param({"adapter": _canny("ref.mp4", {"upload": {"max_video_size_mb": 0}})},
                 "msg_ref_too_large", {"limit": 0}, id="adapter_video_too_large"),
    pytest.param({"adapter": _canny("ref.mp4"), "height": 704}, "msg_ref_resolution", {},
                 id="adapter_off_the_128_grid"),
])
def test_generate_refuses_before_any_call(media, args, key, values):
    outs, calls = _send("single", **{"width": 1280, "height": 768, **args})
    message = LABELS[args.get("ui_lang", "en")][key].format(**values)
    assert outs == [(message, "", None)]
    assert calls == []


def test_chain_empty_prompt_fires_toast_warning_zero_calls(monkeypatch):
    # The progress textbox alone was missed by a real user ("the button does
    # nothing"): a refusal is a toast with the same text as well.
    toasts: list[str] = []
    monkeypatch.setattr(handlers.gr, "Warning", lambda message, *a, **kw: toasts.append(message))
    outs, calls = _send("chain", prompt="")
    assert calls == []
    assert [out[1:] for out in outs] == [("", None)]
    assert toasts == [outs[0][0]]


def test_chain_unknown_shared_prompt_lora_aborts_zero_calls():
    outs, calls = _send("chain", prompt="a city <lora:missing:0.7> at dusk")
    assert calls == [("GET", "/loras", None)]
    assert outs[-1][1:] == ("", None) and "missing" in outs[-1][0]


@pytest.mark.parametrize("route", _LTX_ROUTES)
@pytest.mark.parametrize("status, body, text", [
    pytest.param(409, {"error": {"code": "JOB_BUSY"}}, "409", id="409"),
    pytest.param(422, {"error": {"code": "VALIDATION_ERROR", "message": "bad",
                     "detail": [{"loc": ["body", "clips", 0, "num_frames"],
                                 "msg": "must be 8n+1", "type": "value_error"}]}},
     "body.clips.0.num_frames: must be 8n+1", id="422"),
])
def test_the_servers_refusal_is_shown(media, route, status, body, text):
    outs, _calls = _send(route, answer=httpx.Response(status, json=body))
    assert text in outs[-1][0]
    assert outs[-1][1:] == ("", None)


def test_generate_a2v_upload_failure_reports_error_zero_generate_chain(media):
    paths = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return httpx.Response(500, json={"error": "boom"})

    outs = _generate(_make_client(handler), src_audio="voice.wav")
    assert paths == ["/api/v1/upload/audio"]  # upload failed -> generate/chain never called
    assert outs[-1][1:] == ("", None)


def test_generate_a2v_precheck_uses_snapped_fps(tmp_path):
    """The A2V length check rounds the fps as the request does. 97 frames on a
    3.32s wav (83 audio latents): 29.4 fps would need 82, but the request
    carries 29, which needs 84 (3.36s)."""
    outs, calls = _send("a2v", frames=97, fps=29.4,
                        src_audio=_real_wav(tmp_path / "edge.wav", 3.32))
    assert calls == []
    assert [out[1:] for out in outs] == [("", None)]
    assert "29.0 fps" in outs[0][0] and "3.36" in outs[0][0] and "3.32" in outs[0][0]


# --------------------------------------------------------------------------- #
# build_a2v_chain_payload called directly (the batch runner does): what the
# Generate tab does not pass, and every key at once.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("args, tail", [
    pytest.param({"conditioning_images": [], "loras": [], "use_adapter": False},
                 {"stage2_window": "full_length"}, id="empty_options"),
    # The Gradio fields may hand over text.
    pytest.param({"num_frames": "49", "width": "512", "height": "320", "frame_rate": "23.976",
                  "seed": "7"}, {"stage2_window": "full_length"}, id="numbers_as_text"),
    # Left out it adds no key, and False is sent too.
    pytest.param({"chunked_upsample": True},
                 {"chunked_upsample": True, "stage2_window": "full_length"}, id="chunked_on"),
    pytest.param({"chunked_upsample": False},
                 {"chunked_upsample": False, "stage2_window": "full_length"}, id="chunked_off"),
    pytest.param({"spark_h3": True},
                 {"stage2_window": "full_length", "spark_h3": True, "spark_h3_topk_ratio": 0.2,
                  "spark_h3_full_steps": 2}, id="spark_h3_sliders_untouched"),
    pytest.param(
        {**_NAG, **_SPARK, "chunked_upsample": True,
         "loras": [{"name": "canny", "strength": 0.9}], "use_adapter": True,
         "reference_video_id": "vid-2", "control_adherence": 0.5, "reference_strength": 0.25,
         "attention_backend": "sdpa", "block_swap_prefetch": False, "keep_resident": True,
         "fused_gguf_dequant_kernel": False, "vae_mode": "prune_vaed",
         "keep_resident_embeddings": True, "embed_mp4_metadata": False},
        {"chunked_upsample": True, "stage2_window": "full_length",
         "loras": [{"name": "canny", "strength": 0.9}], "reference_video_id": "vid-2",
         "conditioning_attention_strength": 0.5, "reference_video_strength": 0.25,
         "nag_enabled": True, "nag_scale": 9.0, "nag_tau": 3.0, "nag_alpha": 0.4,
         "neg_method": "vsf", "vsf_scale": 2.0, "attention_backend": "sdpa",
         "block_swap_prefetch": False, "keep_resident": True,
         "fused_gguf_dequant_kernel": False, "vae_mode": "prune_vaed",
         "keep_resident_embeddings": True, "embed_mp4_metadata": False,
         "spark_h3": True, "spark_h3_topk_ratio": 0.1, "spark_h3_full_steps": 1},
        id="every_key_in_order"),
])
def test_build_a2v_chain_payload(args, tail):
    payload = build_a2v_chain_payload(**{
        "audio_id": "id:voice.wav", "num_frames": 49, "prompt": "A calm river",
        "negative_prompt": "blurry", "width": 512, "height": 320, "crop_output": None,
        "frame_rate": 24.0, "seed": 7, **args})
    assert _text(payload) == _text({**_A2V_HEAD, **tail})


def test_chain_payload_chunked_upsample_flag():
    assert _text(_sent("chain", chunked_upsample=True)) == _text(
        {**_CHAIN_BODY, "chunked_upsample": True})


# --------------------------------------------------------------------------- #
# Dynamic presets (/config generation_presets).
# --------------------------------------------------------------------------- #
_SMOKE_TEST = {"width": 384, "height": 256, "crop_output": None, "num_frames": 17}
_PRESET_CONFIG = {"generation_presets": {
    "smoke_test": _SMOKE_TEST,
    "standard_720p": {"width": 1280, "height": 768,
                      "crop_output": {"width": 1280, "height": 720}, "num_frames": 257},
}}


def test_build_preset_choices_from_server_config():
    assert build_preset_choices(_PRESET_CONFIG) == [
        ("smoke_test (384×256, 17f)", "smoke_test"),
        ("standard_720p (1280×768 → 1280×720, 257f)", "standard_720p")]


def test_build_preset_choices_falls_back_when_config_empty():
    assert build_preset_choices({}) == [(name, name) for name in PRESETS]


def test_pick_default_preset_prefers_standard_720p_else_the_first():
    assert pick_default_preset(_PRESET_CONFIG) == "standard_720p"
    assert pick_default_preset({"generation_presets": {"smoke_test": _SMOKE_TEST}}) == "smoke_test"


@pytest.mark.parametrize("name, values, crop_shown", [
    ("standard_720p", (1280, 768, 257, True, 1280, 720), True),
    ("smoke_test", (384, 256, 17, False, 0, 0), False),
])
def test_apply_preset_from_server_config(name, values, crop_shown):
    *applied, crop_row_update = apply_preset(name, _PRESET_CONFIG)
    assert tuple(applied) == values
    assert crop_row_update["visible"] is crop_shown


# --------------------------------------------------------------------------- #
# format_api_error (the shared error envelope) and build_adapter_choices.
# --------------------------------------------------------------------------- #
def test_format_api_error_validation_list_renders_loc_msg():
    msg = format_api_error({"error": {
        "code": "VALIDATION_ERROR", "message": "Request validation failed",
        "detail": [
            {"loc": ["body", "width"], "msg": "width must be a multiple of 64",
             "type": "value_error"},
            {"loc": ["body", "num_frames"], "msg": "num_frames must be 8n+1",
             "type": "value_error"},
        ]}})
    assert "body.width: width must be a multiple of 64" in msg
    assert "body.num_frames: num_frames must be 8n+1" in msg


def test_format_api_error_falls_back_to_the_raw_text():
    # An unknown code has no hint; a body that is not JSON is shown as it is.
    msg = format_api_error({"error": {"code": "SOMETHING_WEIRD", "message": "boom"}})
    assert "SOMETHING_WEIRD" in msg
    assert format_api_error("upstream 502 bad gateway") == "upstream 502 bad gateway"


def test_build_adapter_choices_from_config_with_unknown_key():
    choices = build_adapter_choices({"model": {"ic_loras": {
        "pixel-spatial-upscaler-x2": "path",
        "canny-control": {"path": "x", "preprocess": "canny"},
        "pose-control": {"path": "y", "preprocess": "dwpose"},
        "my-custom-adapter": "z",
    }}})
    assert [value for _label, value in choices] == [
        ADAPTER_NONE, "pixel-spatial-upscaler-x2", "canny-control", "pose-control",
        "my-custom-adapter"]
    labels = {value: label for label, value in choices}
    assert labels["canny-control"] == "Canny edge control (canny-control)"
    assert labels["my-custom-adapter"] == "my-custom-adapter"  # unknown shown as-is


# --------------------------------------------------------------------------- #
# Jobs tab: rows, error text, "delete all finished jobs".
# --------------------------------------------------------------------------- #
def test_build_jobs_rows_columns_and_formatting():
    assert build_jobs_rows([
        {"job_id": "a3f8", "status": "completed", "progress": 1.0,
         "created_at": "2026-07-04T14:22:07", "completed_at": "2026-07-04T14:25:41",
         "error": None},
        {"job_id": "b7d1", "status": "running", "progress": 0.62,
         "created_at": "2026-07-04T14:31:55", "completed_at": None, "error": None},
        # failed -> progress dash + error CODE summary.
        {"job_id": "c0e4", "status": "failed", "progress": 0.0,
         "created_at": "2026-07-04T13:58:40", "completed_at": "2026-07-04T13:59:10",
         "error": "GPU_OOM: CUDA out of memory (detail)"},
    ]) == [
        ["a3f8", "completed", "100%", "2026-07-04T14:22:07", "2026-07-04T14:25:41", ""],
        ["b7d1", "running", "62%", "2026-07-04T14:31:55", "", ""],
        ["c0e4", "failed", "—", "2026-07-04T13:58:40", "2026-07-04T13:59:10", "GPU_OOM"],
    ]


def test_build_jobs_rows_handles_missing_and_empty():
    assert build_jobs_rows([]) == []
    assert build_jobs_rows(None) == []
    rows = build_jobs_rows([{"job_id": "x", "status": "queued", "progress": None}])
    assert rows[0][2] == "—"  # no progress -> dash


def test_format_job_error():
    msg = format_job_error("GPU_OOM: CUDA out of memory (detail)")
    assert "Out of GPU memory" in msg            # the code's hint
    assert "CUDA out of memory (detail)" in msg  # raw server text kept
    raw = "SOMETHING_WEIRD: unexpected failure"
    assert format_job_error(raw) == raw          # unknown code: as it is
    assert format_job_error(None) == ""
    assert format_job_error("") == ""


def test_delete_finished_jobs_only_terminal_states():
    deleted = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/jobs"):
            return httpx.Response(200, json=[
                {"job_id": "done1", "status": "completed"},
                {"job_id": "run1", "status": "running"},
                {"job_id": "fail1", "status": "failed"},
                {"job_id": "queue1", "status": "queued"},
                {"job_id": "cancel1", "status": "cancelled"},
            ])
        if request.method == "DELETE":
            deleted.append(request.url.path.rsplit("/", 1)[-1])
            return httpx.Response(200, json={"job_id": "x", "deleted": True})
        return httpx.Response(404, json={})

    msg = delete_finished_jobs(_make_client(handler))
    # running + queued are active -> never deleted.
    assert sorted(deleted) == ["cancel1", "done1", "fail1"]
    assert "3" in msg


def test_delete_finished_jobs_list_failure_localized():
    api, calls = _record(httpx.Response(500, json={"error": {"code": "X"}}))
    assert "失敗" in delete_finished_jobs(api, lang="ja")
    assert calls == [("GET", "/jobs", None)]


# --------------------------------------------------------------------------- #
# The poll loop and its progress line.
# --------------------------------------------------------------------------- #
def _poll(monkeypatch, *jobs, **kw):
    """``(yields, sleeps)`` of the poll loop on job ``j1`` fed these answers in
    turn; the finished video answers 404."""
    sleeps: list[float] = []
    monkeypatch.setattr(handlers.time, "sleep", sleeps.append)
    answers = iter(jobs)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/jobs/j1/video":
            return httpx.Response(404)
        return httpx.Response(200, json=next(answers))

    return list(handlers._poll_job_until_done(_make_client(handler), "j1", "en", **kw)), sleeps


def test_resolve_poll_defaults_and_custom():
    assert _resolve_poll(None, None) == (1.0, 7200.0)
    assert _resolve_poll(0.5, 2) == (0.5, 120.0)
    # non-positive / invalid inputs fall back to the 1s / 120min defaults.
    assert _resolve_poll(0, 0) == (1.0, 7200.0)
    assert _resolve_poll(-1, -1) == (1.0, 7200.0)
    assert _resolve_poll("x", "y") == (1.0, 7200.0)


def test_poll_respects_the_interval_and_the_timeout(monkeypatch):
    running = {"status": "running", "progress": 0.5}
    outs, sleeps = _poll(monkeypatch, *[running] * 9, interval=0.25, timeout_s=1)
    assert sleeps == [0.25] * 4
    assert outs == [("Generating… 50%", "j1", None)] * 4 + [("Timed out.", "j1", None)]


def test_poll_queued_emits_waiting_then_stuck(monkeypatch):
    # The wording turns into the "stuck" hint at QUEUED_WARN_SECONDS; the poll
    # itself goes on until the job completes.
    monkeypatch.setattr(handlers, "QUEUED_WARN_SECONDS", 3)
    outs, _sleeps = _poll(monkeypatch, *[{"status": "queued"}] * 5, {"status": "completed"},
                          interval=1.0, timeout_s=60)
    assert [out[0] for out in outs[:5]] == [
        *(L("msg_queued", "en").format(secs=s) for s in (1, 2)),
        *(L("msg_queued_stuck", "en").format(secs=s) for s in (3, 4, 5))]
    assert outs[-1] == ("Completed: j1", "j1", None)


def test_poll_loop_completion_notes_all_clips_processed(monkeypatch):
    outs, _sleeps = _poll(
        monkeypatch,
        {"status": "running", "progress": 0.3, "current_step": 4, "total_steps": 8,
         "stage": "stage1_denoise", "clip": 2, "clip_count": 2},
        {"status": "completed", "clip_count": 2})
    assert "clip 2/2" in outs[0][0]
    assert outs[1:] == [("Completed. Fetching video…", "j1", None),
                        ("Completed: j1 — all 2 clips processed", "j1", None)]


@pytest.mark.parametrize("status", ["failed", "cancelled"])
def test_poll_loop_stops_on_a_failed_or_cancelled_job_with_its_error(monkeypatch, status):
    outs, _sleeps = _poll(monkeypatch, *[{"status": status, "error": "X: boom"}] * 3)
    assert outs == [(f"{status}: X: boom", "j1", None)]


@pytest.mark.parametrize("job, en, ja", [
    pytest.param({"progress": 0.42}, "Generating… 42%", "生成中… 42%", id="percent_only"),
    pytest.param({"progress": 0.375, "current_step": 3, "total_steps": 8},
                 "Generating… 38% (step 3/8)", "生成中… 38% (step 3/8)", id="steps"),
    pytest.param({"progress": 0.5, "current_step": None, "total_steps": None,
                  "stage": "mystery_stage"},
                 "Generating… 50%", "生成中… 50%", id="unknown_stage"),
    # The server sends encode, tile and decode without a step count.
    pytest.param({"progress": 0.03, "current_step": None, "total_steps": None,
                  "stage": "encode"},
                 "Generating… 3% — Encoding", "生成中… 3% — エンコード中",
                 id="stage_without_steps"),
    pytest.param({"progress": 0.2, "current_step": 3, "total_steps": 8,
                  "stage": "stage1_denoise", "clip": 1, "clip_count": 2},
                 "Generating… 20% (step 3/8) — Denoising (stage 1) — clip 1/2",
                 "生成中… 20% (step 3/8) — デノイズ中 (stage 1) — クリップ 1/2", id="clip"),
])
def test_running_progress_line(job, en, ja):
    assert _format_running_progress(job, "en") == en
    assert _format_running_progress(job, "ja") == ja


@pytest.mark.parametrize("stage, en, ja", [
    ("encode", "Encoding", "エンコード中"),
    ("stage1_denoise", "Denoising (stage 1)", "デノイズ中 (stage 1)"),
    ("stage1", "Denoising (stage 1)", "デノイズ中 (stage 1)"),
    ("stage2_denoise", "Denoising (stage 2)", "デノイズ中 (stage 2)"),
    ("tile", "Upsampling", "アップサンプル中"),
    ("decode", "Decoding", "デコード中"),
], ids=["encode", "stage1_denoise", "stage1", "stage2_denoise", "tile", "decode"])
def test_running_progress_stage_labels(stage, en, ja):
    job = {"progress": 0.5, "current_step": 4, "total_steps": 8, "stage": stage}
    assert _format_running_progress(job, "en").endswith(f" — {en}")
    assert _format_running_progress(job, "ja").endswith(f" — {ja}")


# --------------------------------------------------------------------------- #
# The built UI: label registry, language switch, /config on load and on retry.
# build_ui exposes the closures wired to the events, and demo.api is the client
# they call.
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def built_ui():
    return build_ui("http://127.0.0.1:8000", api_key=None)


@pytest.fixture()
def demo(built_ui, monkeypatch):
    """The UI, with ``demo.serve(handler)`` putting a mock server behind it."""
    def serve(handler):
        monkeypatch.setattr(built_ui.api, "_client",
                            httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(built_ui, "serve", serve, raising=False)
    return built_ui


def test_build_ui_constructs_and_registers_labels(demo):
    assert len(demo.label_registry) > 0
    for _component, key, _attr in demo.label_registry:
        assert key in LABELS["en"], f"missing en label for {key}"
        assert key in LABELS["ja"], f"missing ja label for {key}"


def test_language_switch_returns_update_per_registry_entry(demo):
    updates = demo.switch_language("ja", {})
    # One update per registry entry + 2 extra header-only Dataframes.
    assert len(updates) == len(demo.label_registry) + 2
    assert len(updates) == len(demo.lang_switch_outputs)
    assert any(u.get("label") == "生成" or u.get("value") == "生成" for u in updates)
    assert updates[-2]["headers"][0] == "ジョブID"
    assert updates[-1]["headers"] == ["解像度", "2.3 4bit 既定", "2.3 4bit 全on", "2.3 8bit",
                                      "2.3 Q6_K 全on", "2.5 4bit", "2.5 8bit", "2.5 Q6_K"]


def _serve_config(demo, frames: dict):
    demo.serve(lambda request: httpx.Response(200, json={
        "generation_presets": {}, "limits": {"spill_free_frames": frames}}))


def test_on_page_load_success_populates_and_disables_timer(demo):
    _serve_config(demo, {"512x320": 49})
    # The Settings comfort table is built for the loaded family (an LTX one
    # here; none is drawn while the family is unknown).
    (_status, cfg, _preset_upd, _adapter_upd, server_json_upd, spill_upd,
     timer_upd) = demo.on_page_load({}, "en", {"engine_family": "ltx"})

    assert cfg["limits"]["spill_free_frames"]["512x320"] == 49
    assert len(spill_upd["value"]) == 6
    assert spill_upd["value"][0][:2] == ["512x320", "49"]
    assert server_json_upd["value"] == cfg
    assert timer_upd["active"] is False  # success -> timer stays off


def test_on_page_load_failure_warns_keeps_state_and_arms_timer(demo):
    demo.serve(lambda request: httpx.Response(500, json={"error": "server not ready"}))
    stale_cfg = {"limits": {"spill_free_frames": {"stale": 1}}}
    with pytest.warns(UserWarning):
        (_status, cfg, preset_upd, adapter_upd, server_json_upd, spill_upd,
         timer_upd) = demo.on_page_load(stale_cfg, "en")

    # The state already held is NOT replaced with {} (a plain gr.update()
    # carries no "value"/"choices" key, so nothing changes).
    assert cfg is stale_cfg
    assert "choices" not in preset_upd
    assert "choices" not in adapter_upd
    assert "value" not in server_json_upd
    assert "value" not in spill_upd
    assert timer_upd["active"] is True  # failure -> retry timer armed


def test_on_config_retry_success_repopulates_and_stops_timer(demo):
    _serve_config(demo, {"1280x768": 257})
    (cfg, preset_upd, adapter_upd, server_json_upd, spill_upd,
     next_attempt, timer_upd) = demo.on_config_retry({}, 1, "en", {"engine_family": "ltx"})

    assert cfg["limits"]["spill_free_frames"]["1280x768"] == 257
    assert server_json_upd["value"] == cfg
    assert len(spill_upd["value"]) == 6
    assert spill_upd["value"][3][:2] == ["1280x768", "257"]
    assert "choices" in preset_upd
    assert "choices" in adapter_upd
    assert next_attempt == 1
    assert timer_upd["active"] is False


def test_on_config_retry_dead_backend_no_op_until_exhausted(demo):
    def dead(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    demo.serve(dead)
    stale_cfg = {"limits": {"spill_free_frames": {"stale": 1}}}

    # Not yet exhausted -> no-op on config/table, timer stays armed, no warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        (cfg, preset_upd, adapter_upd, server_json_upd, spill_upd,
         next_attempt, timer_upd) = demo.on_config_retry(stale_cfg, 0, "en")
    assert cfg is stale_cfg
    assert "choices" not in preset_upd and "choices" not in adapter_upd
    assert "value" not in server_json_upd and "value" not in spill_upd
    assert next_attempt == 1
    assert timer_upd["active"] is True

    # Exhausted -> stop retrying + a warning that points at the button.
    with pytest.warns(UserWarning, match="Use Refresh"):
        (*_rest, last_attempt, timer_upd_final) = demo.on_config_retry(
            stale_cfg, CONFIG_RETRY_MAX_ATTEMPTS - 1, "en")
    assert last_attempt == CONFIG_RETRY_MAX_ATTEMPTS
    assert timer_upd_final["active"] is False


def test_every_writer_of_the_status_line_words_it_in_the_ui_language(demo):
    demo.serve(lambda request: httpx.Response(200, json={}))
    (page_load,) = [f for f in demo.fns.values() if f.fn is demo.on_page_load]
    status_line, lang_state = page_load.outputs[0], page_load.inputs[1]
    lang_dd = next(c for c, key, _a in demo.label_registry if key == "lbl_lang")
    writers = [f for f in demo.fns.values() if status_line in f.outputs]
    assert sorted(f.fn.__name__ for f in writers) == [
        "on_page_load", "refresh_status", "refresh_status", "unload_model"]
    # On a switch: last (the page runs the flows one after another), from the dropdown.
    switch = [f for f in demo.fns.values() if (lang_dd._id, "change") in f.targets][-1]
    assert switch in writers and list(switch.inputs) == [lang_dd]
    for flow in writers:
        out = flow.fn(*("ja" if c in (lang_dd, lang_state) else None for c in flow.inputs))
        text = out if isinstance(out, str) else out[0]
        assert "パイプライン: 未読込" in text, flow.fn.__name__


def test_reading_config_keeps_the_adapters_none_in_the_ui_language(demo):
    _serve_config(demo, {})
    updates = [demo.on_page_load({}, "ja")[3], demo.on_config_retry({}, 1, "ja")[2],
               demo.on_refresh_config({}, "ja")[4]]
    assert [u["choices"][0] for u in updates] == [("なし", ADAPTER_NONE)] * 3


# --------------------------------------------------------------------------- #
# A2V audio length -> Frames.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seconds, fps, frames", [
    (5.0, 24.0, 113),    # ((floor(120) - 1) // 8) * 8 + 1
    (2.0, 24.0, 41),
    (30.0, 24.0, 481),   # 713 by the formula; the server's ceiling
    (0.1, 24.0, 9),      # the floor
    (6.0, None, 137),    # no usable fps: 24
    (6.0, 0, 137),
    (6.0, "not-a-number", 137),
])
def test_suggest_frames_for_audio(seconds, fps, frames):
    assert suggest_frames_for_audio(seconds, fps) == frames


def test_suggest_frames_for_audio_result_always_on_8n_plus_1_grid():
    for dur in (0.1, 0.5, 1.0, 2.0, 3.7, 5.0, 9.9, 17.3, 30.0, 60.0):
        nf = suggest_frames_for_audio(dur, 24.0)
        assert 9 <= nf <= 481
        assert (nf - 1) % 8 == 0


@pytest.mark.parametrize("fps, frames", [(24.0, 41), (30.0, 57), (None, 41)])
def test_a2v_audio_change_handler_follows_the_fps(tmp_path, fps, frames):
    # An emptied FPS field (None) counts as 24.
    wav = _real_wav(tmp_path / "two.wav", 2.0)
    assert a2v_audio_change_handler(wav, fps, "en")["value"] == frames


@pytest.mark.parametrize("path", ["clip.mp3", None, "voice.wav"])
def test_an_audio_without_a_readable_length_leaves_frames_alone(media, path):
    assert "value" not in a2v_audio_change_handler(path, 24.0, "en")


# --------------------------------------------------------------------------- #
# Frame-rate snapping. The rounding rule floor(x + 0.5) is shared with webui's
# modes/single/paramUtils.ts::snapFrameRate and
# mcp_server/tools/generate.py::_snap_frame_rate, but the OUT-OF-RANGE behaviour
# is NOT: webui clamps into [1, 60] while Gradio (like MCP) passes the value
# through so the server's Field(ge=1.0, le=60.0) answers 422. Do not turn these
# into a three-way parity suite.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("given, expected", [
    (29.97, 30.0),   # NTSC
    (23.976, 24.0),  # film-over-NTSC
    (59.94, 60.0),
    # Exact .5 rounds UP like JavaScript's Math.round; Python's own round()
    # would answer 24.0 / 26.0 here (banker's rounding).
    (24.5, 25.0),
    (25.5, 26.0),
    (24.0, 24.0),    # already integral -- identity
    (1.0, 1.0),      # inclusive lower bound
    (60.0, 60.0),    # inclusive upper bound
])
def test_snap_frame_rate_rounds_inside_the_server_range(given, expected):
    assert _snap_frame_rate(given) == expected


@pytest.mark.parametrize("given", [120.0, 0.0, -5.0, 60.4, 0.9, float("inf")])
def test_snap_frame_rate_passes_out_of_range_through(given):
    assert _snap_frame_rate(given) == given


def test_chain_29_97_clears_the_geometry_precheck_and_sends_30():
    # [257, 257] at 29.97 fails chain_math's stage-2 audio re-assembly check;
    # the fps is rounded before the local check, not only in the body.
    assert check_chain_total([257, 257], 29.97, 3) is not None  # ground truth
    assert check_chain_total([257, 257], 30.0, 3) is None

    outs, calls = _send("chain", fps=29.97, overlap=3, clips=[("", 257), ("", 257)])
    assert outs[-1][1] == "job-1"  # a job really started (no local reject)
    assert calls[-1][2]["frame_rate"] == 30.0


# --------------------------------------------------------------------------- #
# MP4 Info: ApiClient.mp4_info + make_mp4_info_handler.
# --------------------------------------------------------------------------- #
def _mp4_info(status: int, body: dict):
    api, calls = _record(httpx.Response(status, json=body))
    return make_mp4_info_handler(api), calls


def test_mp4_info_found_returns_comment_as_is():
    comment = '{\n  "job_id": "abc",\n  "prompt": "a cat"\n}'
    mp4_info, calls = _mp4_info(200, {"comment": comment})
    assert mp4_info("C:/tmp/output.mp4") == comment
    assert calls == [("POST", "/utils/mp4-info", {"path": "C:/tmp/output.mp4"})]


def test_mp4_info_null_comment_returns_not_found_message():
    mp4_info, _calls = _mp4_info(200, {"comment": None})
    assert mp4_info("/tmp/x.mp4") == LABELS["en"]["mp4info_not_found"]
    assert mp4_info("/tmp/x.mp4", "ja") == "生成条件のメタデータが見つかりませんでした"


def test_mp4_info_cleared_file_returns_empty_without_request():
    mp4_info, calls = _mp4_info(200, {"comment": "x"})
    assert mp4_info(None) == ""
    assert calls == []


@pytest.mark.parametrize("status, code, detail", [
    (404, "MEDIA_NOT_FOUND", None),
    (422, "MEDIA_UNREADABLE", None),
    (403, "LOCAL_ONLY", None),
    (422, "MEDIA_UNREADABLE", "moov atom not found"),  # added on a line of its own
])
def test_mp4_info_error_returns_localized_hint(status, code, detail):
    error = {"code": code, "message": "server text", **({"detail": detail} if detail else {})}
    mp4_info, _calls = _mp4_info(status, {"error": error})
    for lang in ("en", "ja"):
        assert mp4_info("/tmp/x.mp4", lang) == "\n".join(
            filter(None, [LABELS[lang][f"apierr_{code}"], detail]))


def test_mp4_info_transport_error_returns_exception_text():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    assert make_mp4_info_handler(_make_client(handler))("/tmp/x.mp4") == "connection refused"


# --------------------------------------------------------------------------- #
# The texts (i18n.LABELS).
# --------------------------------------------------------------------------- #
def _fields(text: str) -> set[str]:
    """The names of a text's ``{...}`` fields."""
    return {name for _lit, name, _spec, _conv in string.Formatter().parse(text) if name is not None}


def test_the_two_languages_have_the_same_keys_and_fields():
    en, ja = LABELS["en"], LABELS["ja"]
    assert set(en) == set(ja)
    assert [k for k in en if not en[k].strip() or not ja[k].strip()] == []
    # In these three the braces are part of a folder's name as shown, not a field.
    shown = {"h3b_info_out_dir", "bi2v_info_out_dir", "bi2vl_info_out_dir"}
    assert [k for k in en if k not in shown and _fields(en[k]) != _fields(ja[k])] == []


@pytest.mark.parametrize("lang, pi_h3_warning, pi_h3_lock, pi_h3_not_installed", [
    ("en",
     "<strong>pi-H3 is not recommended when using Turbo LoRA or Turbo models.</strong> "
     "Generation is faster, but video quality is reduced.",
     "Fixed because pi-H3 is enabled in Settings",
     "Versions that are not installed are not listed. "
     "Add them with install-MiniMaxH3-pi-H3.bat."),
    ("ja",
     "<strong>pi-H3はTurbo LoRAやTurboモデルとの併用は非推奨です。</strong>"
     "生成が高速になる代わりに、動画の品質は劣化します。",
     "Settings の pi-H3 が有効のため固定",
     "未導入の版は表示されません。install-MiniMaxH3-pi-H3.bat で追加できます。"),
], ids=["en", "ja"])
def test_the_texts_the_owner_worded(lang, pi_h3_warning, pi_h3_lock, pi_h3_not_installed):
    labels = LABELS[lang]
    assert labels["accel_warn_pi_h3"] == pi_h3_warning
    assert labels["cap_pi_h3_lock"] == pi_h3_lock
    assert pi_h3_not_installed in labels["accel_info_pi_h3"]
    # The memory guidance stands in for a guard: nothing stops the option.
    assert "64GB" in labels["accel_info_keep_resident"]
