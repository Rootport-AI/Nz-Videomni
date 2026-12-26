"""Gradio catch-up on LTX (台帳 1-316), stage 5b: the LTX Clip Chain tab's
end source (``end_source``), reference video (IC-LoRA) and long A2V.

``gradio_ui/ltx_chain.py`` plans and builds the three the way the operation
panel's Chained screen does (``modes/chained/chainUtils.ts``'s
``buildChainRequest``); ui.py's ``chain_dispatch`` hands the tab's new
controls to the handler as one dict (``extras``). Gradio's LTX chain body
always carries keys the panel's does not, so each body is compared in two
parts: the new keys with the panel's test (``chainUtils.test.ts``), the rest
with the body the tab sent before. MockTransport for the bodies; a local
fixture (LTX 2.3 and LTX 2.5 on the mock backend with one control adapter
registered) for the acceptance. No GPU. The panel's tests named here are as of
b485f614, before their cleanup of 2026-12-22.
"""

from __future__ import annotations

import json
import shutil
import struct
import wave

import gradio as gr
import httpx
import pytest
from PIL import Image

from gradio_ui import build_ui
from gradio_ui.adapters import ADAPTER_NONE, build_adapter_choices
from gradio_ui.api_client import ApiClient
from gradio_ui.handlers import MODE_A2V, MODE_V2V, make_chain_handler
from gradio_ui.i18n import LABELS
from gradio_ui.ltx_chain import (
    CHAIN_EXTRA_DEFAULTS,
    END_SOURCE_MAX_UPLOAD_FRAMES,
    REFERENCE_MAX_UPLOAD_FRAMES,
    plan_ltx_chain,
)
from gradio_ui.validation import check_chain_total
from test_gradio_h3_chain import LTX_KEYFRAME_DEFAULTS
from test_gradio_h3_single import _chain_args_ui
from test_gradio_ltx_chain import _form, _handler_call, _values
from test_gradio_ltx_edit import _load, _metadata
from test_inpaint_api import _control_safetensors

_BASE = "http://testserver"
_HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not on PATH")
EN = LABELS["en"]

#: The keyword values the tab's chain_dispatch forwards before its extras
#: block, at the tab's defaults (tests/test_gradio_h3_single.py's).
_TRAILING_DEFAULTS = ["sage", True, False, True, "default", False, True, "standard",
                      False, 20, 2, False, False, False, True]

#: The ids the operation panel's tests use (chainUtils.test.ts): the mock
#: upload hands them out by store, the video ones by the upload's max_frames.
_IDS = {"image": "img-9", "audio": "aud-1",
        END_SOURCE_MAX_UPLOAD_FRAMES: "vid-9", REFERENCE_MAX_UPLOAD_FRAMES: "ref-vid-1"}

#: chainUtils.test.ts "sends image_id (and no video_id) for an image end source".
PANEL_END_IMAGE = {"image_id": "img-9", "context_frames": 8, "strength": 1.0}
#: chainUtils.test.ts "sends a softened strength unchanged": the video id and
#: strength 0.5. The panel's test feeds context_frames 72; what the panel sends
#: is its constant anchor, 8 (timeline/tailAlign.ts END_SOURCE_CONTEXT_FRAMES).
PANEL_END_VIDEO_SOFT = {"video_id": "vid-9", "context_frames": 8, "strength": 0.5}
#: chainUtils.test.ts "attaches reference_video_id and the two strength fields
#: when present".
PANEL_REFERENCE = {"loras": [{"name": "control-lora", "strength": 1.0}],
                   "reference_video_id": "ref-vid-1",
                   "conditioning_attention_strength": 0.7,
                   "reference_video_strength": 0.3}
#: chainUtils.test.ts "attaches source_audio as { audio_id } when given".
PANEL_AUDIO = {"source_audio": {"audio_id": "aud-1"}}


def _file(tmp_path, name: str) -> str:
    path = tmp_path / name
    path.write_bytes(b"\x00" * 1024)
    return str(path)


def _api(requests: list, *, status: int = 409) -> ApiClient:
    """Records ``(path, query, body)`` (the JSON body of /generate/chain only);
    uploads answer :data:`_IDS`; the send answers ``status``."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        query = dict(request.url.params)
        body = json.loads(request.content) if path.endswith("/generate/chain") else None
        requests.append((path, query, body))
        if path.endswith("/loras"):
            return httpx.Response(200, json={"loras": [{"name": "style-a"}]})
        if path.endswith("/upload/video"):
            vid = _IDS.get(int(query["max_frames"]) if "max_frames" in query else None, "video-1")
            return httpx.Response(200, json={"video_id": vid})
        if "/upload/" in path:
            kind = path.rsplit("/", 1)[-1]
            return httpx.Response(200, json={f"{kind}_id": _IDS[kind]})
        return httpx.Response(status, json={"job_id": "job-1"})

    return ApiClient(_BASE, client=httpx.Client(transport=httpx.MockTransport(handler)))


def _run(values: dict, extras=None, **kwargs):
    """``(yields, requests)`` of one handler run with ``extras``."""
    requests: list = []
    args, kw = _handler_call(values)
    if extras is not None:
        kw["extras"] = extras
    yields = list(make_chain_handler(_api(requests))(*args, **kw, **kwargs))
    return yields, requests


def _sent(values: dict, extras=None) -> tuple[dict, list]:
    """The body sent and the paths called before it."""
    _yields, requests = _run(values, extras)
    assert requests and requests[-1][0].endswith("/generate/chain"), requests
    return requests[-1][2], [(p.rsplit("/", 1)[-1], q) for p, q, _b in requests[:-1]]


def _split(body: dict, new_keys) -> tuple[dict, dict]:
    """``body`` as (its new keys, the rest in order)."""
    return ({k: body[k] for k in new_keys if k in body},
            {k: v for k, v in body.items() if k not in new_keys})


# ------------------------------------------- 1. nothing added: the same bytes ---


def _raw(fn_args, **kw) -> bytes:
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.setdefault("paths", []).append(request.url.path)
        captured["raw"] = request.content
        return httpx.Response(409, json={})

    api = ApiClient(_BASE, client=httpx.Client(transport=httpx.MockTransport(handler)))
    list(make_chain_handler(api)(*fn_args, **kw))
    assert captured["paths"] == ["/api/v1/generate/chain"]
    return captured["raw"]


def test_1_the_tab_at_its_defaults_sends_the_bytes_it_always_sent():
    """§9 の 2: the comparison is the handler called directly, as the tab
    called it before; the tab's chain_dispatch with the extras block and the
    keyframe rows at their defaults, and the handler with an empty or a
    defaults-only dict, send the same bytes."""
    before = _raw(_chain_args_ui(), attention_backend="sage", block_swap_prefetch=True,
                  keep_resident=False, fused_gguf_dequant_kernel=True, vae_mode="default",
                  keep_resident_embeddings=False, embed_mp4_metadata=True,
                  stage2_window="standard", spark_h3=False, spark_h3_ratio_percent=20,
                  spark_h3_full_steps=2)
    demo = build_ui(_BASE, api_key=None)
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["raw"] = request.content
        return httpx.Response(409, json={})

    demo.api._client = httpx.Client(transport=httpx.MockTransport(handler))
    list(demo.chain_dispatch(*_chain_args_ui(), *_TRAILING_DEFAULTS,
                             *CHAIN_EXTRA_DEFAULTS.values(), *LTX_KEYFRAME_DEFAULTS))
    assert captured["raw"] == before
    for extras in ({}, dict(CHAIN_EXTRA_DEFAULTS)):
        assert _raw(_chain_args_ui(), stage2_window="standard", extras=extras) == before


@pytest.mark.parametrize("mode", [MODE_V2V, MODE_A2V])
def test_1_v2v_and_one_clip_a2v_send_the_bytes_they_always_sent(tmp_path, mode):
    """The tab's audio arrives in the dict as ``src_audio``, in place of the
    positional parameter: the same body as the positional call."""
    if mode == MODE_V2V:
        values = _values(clips=[{}], mode=MODE_V2V, src_video=_file(tmp_path, "src.mp4"))
        extras = dict(CHAIN_EXTRA_DEFAULTS)
    else:
        audio = _file(tmp_path, "a.wav")
        values = _values(clips=[{}], mode=MODE_A2V, src_audio=audio)
        extras = {**CHAIN_EXTRA_DEFAULTS, "src_audio": audio}
    before, before_calls = _sent(values)
    values_tab = dict(values, src_audio=None)
    after, after_calls = _sent(values_tab, extras)
    assert after == before and after_calls == before_calls


# ----------------------------------------------------------- 2. end source ---


def test_2_an_image_end_source_is_the_panels(tmp_path):
    values = _values()
    baseline, _ = _sent(values)
    body, calls = _sent(values, {"end_source": _file(tmp_path, "end.png")})
    assert calls == [("image", {})]
    new, rest = _split(body, ["end_source"])
    assert new == {"end_source": PANEL_END_IMAGE}
    assert rest == baseline and list(rest) == list(baseline)
    assert list(body)[-1] == "end_source"


def test_2_a_video_end_source_is_the_panels_and_its_upload_is_capped(tmp_path):
    values = _values()
    baseline, _ = _sent(values)
    body, calls = _sent(values, {"end_source": _file(tmp_path, "end.MOV"),
                                 "end_source_strength": 0.5})
    assert calls == [("video", {"max_frames": "685"})]
    new, rest = _split(body, ["end_source"])
    assert new == {"end_source": PANEL_END_VIDEO_SOFT}
    assert rest == baseline


def test_2_one_clip_is_enough_with_an_end_source(tmp_path):
    end = {"end_source": _file(tmp_path, "end.png")}
    body, _ = _sent(_values(clips=[{}]), end)
    assert [c["num_frames"] for c in body["clips"]] == [121]
    for values, extras, key in ((_values(clips=[]), end, "chain_end_msg_clip_count"),
                                (_values(clips=[{}]), None, "msg_chain_clip_count")):
        yields, requests = _run(values, extras)
        assert yields == [(EN[key], "", None)] and requests == []


def test_2_the_geometry_check_runs_the_servers_8_frame_tail(tmp_path):
    """One clip with a 1-frame overlap, and a last clip too short for the tail:
    compute_chain_layout's own refusals, before any call."""
    end = {"end_source": _file(tmp_path, "end.png")}
    for clips, kv in (([121], 1), ([25, 25], 3)):
        expected = check_chain_total(clips, 24.0, kv, "en", end_context_px=8)
        assert expected and expected.startswith(EN["msg_chain_geometry"].split("{")[0])
        values = _values(clips=[{"frames": f} for f in clips], overlap_frames=kv)
        plan, err = plan_ltx_chain({**_form(values), **end})
        assert err is None and plan["geometry"]["end_context_px"] == 8
        yields, requests = _run(values, end)
        assert yields == [(expected, "", None)] and requests == []
    # The same 2 clips without the end source pass the check.
    assert check_chain_total([25, 25], 24.0, 3, "en") is None


def test_2_the_type_is_told_by_the_extension(tmp_path):
    yields, requests = _run(_values(), {"end_source": _file(tmp_path, "end.txt")})
    exts = ".mp4, .mov, .webm, .mkv, .png, .jpg, .jpeg, .webp"
    assert yields == [(EN["chain_end_msg_bad_extension"].format(exts=exts), "", None)]
    assert requests == []
    # /config's lists decide when served.
    config = {"upload": {"allowed_image_extensions": [".bmp"],
                         "allowed_video_extensions": [".mp4"]}}
    plan, err = plan_ltx_chain({**_form(_values(config=config)),
                                "end_source": _file(tmp_path, "end.BMP")})
    assert err is None and plan["end_source"]["kind"] == "image"


# ------------------------------------------------------- 3. reference video ---


def _ref(tmp_path, **over) -> dict:
    return {"ref_adapter": "control-lora", "ref_adapter_strength": 1.0,
            "ref_control_adherence": 0.7, "ref_reference_strength": 0.3,
            "ref_video": _file(tmp_path, "ref.mp4"), **over}


def test_3_the_reference_body_is_the_panels_and_its_upload_is_capped(tmp_path):
    values = _values()
    baseline, _ = _sent(values)
    body, calls = _sent(values, _ref(tmp_path))
    assert calls == [("video", {"max_frames": "11544"})]
    new, rest = _split(body, list(PANEL_REFERENCE))
    assert new == PANEL_REFERENCE
    assert rest == baseline and list(rest) == list(baseline)


def test_3_the_two_strengths_ride_below_1_only_as_on_the_generate_tab(tmp_path):
    values = _values()
    at_one, _ = _sent(values, _ref(tmp_path, ref_control_adherence=1.0,
                                   ref_reference_strength=1.0))
    assert "conditioning_attention_strength" not in at_one
    assert "reference_video_strength" not in at_one
    at_zero, _ = _sent(values, _ref(tmp_path, ref_control_adherence=0.0,
                                    ref_reference_strength=0.0))
    assert (at_zero["conditioning_attention_strength"],
            at_zero["reference_video_strength"]) == (0.0, 0.0)


def test_3_the_adapter_goes_first_then_the_prompt_tags(tmp_path):
    body, calls = _sent(_values(prompt="a <lora:style-a:0.7> b"),
                        _ref(tmp_path, ref_adapter_strength=0.8))
    assert body["loras"] == [{"name": "control-lora", "strength": 0.8},
                             {"name": "style-a", "strength": 0.7}]
    assert [c[0] for c in calls] == ["loras", "video"]


def test_3_no_adapter_sends_nothing_of_it(tmp_path):
    values = _values()
    baseline, _ = _sent(values)
    body, calls = _sent(values, _ref(tmp_path, ref_adapter=ADAPTER_NONE))
    assert body == baseline and calls == []


@pytest.mark.parametrize("case", ["no_video", "bad_extension", "too_large", "off_128"])
def test_3_the_generate_tabs_checks_refuse_before_any_call(tmp_path, case):
    values, extras = _values(), _ref(tmp_path)
    if case == "no_video":
        extras["ref_video"] = None
        expected = EN["msg_ref_video_required"]
    elif case == "bad_extension":
        extras["ref_video"] = _file(tmp_path, "ref.gif")
        expected = EN["msg_ref_bad_extension"].format(exts=".mp4, .mov, .webm, .mkv")
    elif case == "too_large":
        values = _values(config={"upload": {"max_video_size_mb": 0}})
        expected = EN["msg_ref_too_large"].format(limit=0)
    else:
        values = _values(width=1344)          # on the 64 grid, off the 128 one
        expected = EN["msg_ref_resolution"]
    yields, requests = _run(values, extras)
    assert yields == [(expected, "", None)] and requests == []


# ------------------------------------------------------------- 4. long A2V ---


def test_4_long_a2v_is_the_panels(tmp_path):
    clips = [{"frames": 121}, {"frames": 97}]
    baseline, _ = _sent(_values(clips=clips))
    body, calls = _sent(_values(clips=clips, mode=MODE_A2V),
                        {"src_audio": _file(tmp_path, "voice.wav")})
    assert calls == [("audio", {})]
    new, rest = _split(body, ["source_audio"])
    assert new == PANEL_AUDIO
    assert rest == baseline and list(rest) == list(baseline)


def test_4_a2v_takes_1_to_24_clips(tmp_path):
    audio = {"src_audio": _file(tmp_path, "voice.wav")}
    for n in (1, 24):
        body, _ = _sent(_values(clips=[{}] * n, mode=MODE_A2V), audio)
        assert len(body["clips"]) == n and body["source_audio"] == {"audio_id": "aud-1"}
    yields, requests = _run(_values(clips=[], mode=MODE_A2V), audio)
    assert yields == [(EN["a2v_msg_clip_count"], "", None)] and requests == []


# ------------------------------------- 5. the combinations are the server's ---


@pytest.mark.parametrize("case", ["end_and_audio", "end_and_reference", "reference_and_v2v"])
def test_5_a_combination_is_sent_for_the_server_to_judge(tmp_path, case):
    """§9 の 15: no check before sending; the server refuses each with 422."""
    end = {"end_source": _file(tmp_path, "end.png")}
    if case == "end_and_audio":
        values = _values(mode=MODE_A2V)
        extras, keys = {**end, "src_audio": _file(tmp_path, "a.wav")}, ["end_source",
                                                                          "source_audio"]
    elif case == "end_and_reference":
        values = _values()
        extras, keys = {**end, **_ref(tmp_path)}, ["end_source", "reference_video_id"]
    else:
        values = _values(clips=[{}], mode=MODE_V2V, src_video=_file(tmp_path, "src.mp4"))
        extras, keys = _ref(tmp_path), ["source_video", "reference_video_id"]
    body, _calls = _sent(values, extras)
    assert all(k in body for k in keys)


# -------------------------------------------------------------- 6. the tab ---


def _components_under(block) -> list:
    out = []
    for child in getattr(block, "children", []) or []:
        out.append(child)
        out.extend(_components_under(child))
    return out


def _dep(demo, name):
    (dep,) = [d for d in demo.fns.values() if getattr(d.fn, "__name__", "") == name]
    return dep


def test_6_the_controls_open_at_the_defaults_and_close_the_chain_inputs():
    demo = build_ui(_BASE, api_key=None)
    extras = demo.ltx_chain_extras
    assert list(extras) == list(CHAIN_EXTRA_DEFAULTS)
    assert {name: c.value for name, c in extras.items()} == CHAIN_EXTRA_DEFAULTS
    # Only the keyframe rows follow the block.
    rows = demo.ltx_chain_keyframes.inputs()
    assert list(_dep(demo, "chain_dispatch").inputs)[-len(extras) - len(rows):] == [
        *extras.values(), *rows]
    (tab,) = [b for b in demo.blocks.values()
              if isinstance(b, gr.Tab) and b.label == EN["tab_concat"]]
    under = {b._id for b in _components_under(tab)}
    assert all(c._id in under for c in extras.values())
    assert list(extras["src_audio"].file_types) == ["audio"]
    assert list(extras["end_source"].file_types) == ["video", "image"]
    assert list(extras["ref_video"].file_types) == ["video"]
    assert extras["ref_video"].interactive is False
    s = extras["end_source_strength"]
    assert (s.minimum, s.maximum, s.step) == (0.0, 1.0, 0.05)


def test_6_chain_dispatch_hands_the_block_over_by_name(tmp_path):
    demo = build_ui(_BASE, api_key=None)
    requests: list = []
    demo.api._client = _api(requests)._client
    block = {**CHAIN_EXTRA_DEFAULTS, "end_source": _file(tmp_path, "end.png"),
             "end_source_strength": 0.5, **_ref(tmp_path)}
    list(demo.chain_dispatch(*_chain_args_ui(), *_TRAILING_DEFAULTS, *block.values(),
                             *LTX_KEYFRAME_DEFAULTS))
    body = requests[-1][2]
    assert body["end_source"] == {"image_id": "img-9", "context_frames": 8, "strength": 0.5}
    assert {k: body[k] for k in PANEL_REFERENCE} == PANEL_REFERENCE


def test_6_the_mode_radio_shows_the_a2v_panel():
    demo = build_ui(_BASE, api_key=None)
    on = demo.on_chain_mode_change
    assert [u["visible"] for u in on("a2v")[:2]] == [False, False]
    assert on("a2v")[2]["visible"] is True
    assert on("v2v")[2]["visible"] is False and on("none")[2]["visible"] is False
    dep = _dep(demo, "on_chain_mode_change")
    group = dep.outputs[2]
    assert isinstance(group, gr.Group) and group.visible is False
    assert demo.ltx_chain_extras["src_audio"]._id in {b._id for b in _components_under(group)}


def test_6_the_adapter_choices_follow_config_and_language():
    demo = build_ui(_BASE, api_key=None)
    adapter = demo.ltx_chain_extras["ref_adapter"]
    cfg = {"model": {"ic_loras": {"canny-control": "a", "in-outpainting": "b",
                                  "alpha-gen": "c"}}}
    assert demo.on_chain_adapter_choices(cfg, "ja")["choices"] == [
        (LABELS["ja"]["adapter_none"], ADAPTER_NONE),
        ("Canny edge control (canny-control)", "canny-control")]
    # /config: one listener on config_state writes the choices (no page load added).
    (dep,) = [d for d in demo.fns.values()
              if getattr(d.fn, "__name__", "") == "on_chain_adapter_choices"]
    config_state = _dep(demo, "on_page_load").outputs[1]       # on_page_load writes it
    assert isinstance(config_state, gr.State)
    assert list(dep.outputs) == [adapter]
    assert [tuple(t) for t in dep.targets] == [(config_state._id, "change")]
    assert dep.inputs[0] is config_state
    assert sum(1 for d in demo.fns.values() if any(t[1] == "load" for t in d.targets)) == 4
    # The language switch rebuilds them with the Generate tab's.
    updates = demo.switch_language("ja", cfg)
    idx = next(i for i, (c, _k, a) in enumerate(demo.label_registry)
               if c is adapter and a == "label")
    assert updates[idx]["choices"][0] == (LABELS["ja"]["adapter_none"], ADAPTER_NONE)
    assert "in-outpainting" not in [v for _l, v in updates[idx]["choices"]]
    # The video input follows the adapter (the Generate tab's on_adapter_change).
    (ref_dep,) = [d for d in demo.fns.values()
                  if getattr(d.fn, "__name__", "") == "on_adapter_change"
                  and list(d.inputs) == [adapter]]
    assert list(ref_dep.outputs) == [demo.ltx_chain_extras["ref_video"]]


def test_6_in_outpainting_is_left_out_of_the_adapter_lists():
    """判断 11: the Generate tab's list (and this tab's, the same function)."""
    cfg = {"model": {"ic_loras": {"canny-control": "a", "in-outpainting": "b",
                                  "my-custom": "c"}}}
    assert [v for _l, v in build_adapter_choices(cfg)] == [
        ADAPTER_NONE, "canny-control", "my-custom"]


def test_6_the_new_words_exist_in_both_languages():
    keys = ["v2v_mode_a2v", "chain_a2v_note", "chain_end_accordion", "chain_end_lbl_file",
            "chain_end_lbl_strength", "chain_end_info_strength", "chain_end_note",
            "chain_end_note_overlap", "chain_ref_note", "chain_end_msg_clip_count",
            "chain_end_msg_bad_extension", "chain_end_msg_uploading"]
    for lang in ("en", "ja"):
        for key in keys:
            assert LABELS[lang].get(key), (lang, key)
    # The tab's A2V is no longer sent to the plug-in window.
    assert "AviUtl2" not in EN["v2v_cap_mode"] and "AviUtl2" not in EN["a2v_msg_clip_count"]


# --------------------------------------------- 7. the server takes them ---


@pytest.fixture()
def chain_extras_client(tmp_path):
    """LTX 2.3 and LTX 2.5 on the mock backend with one control adapter
    (``test-control``) registered for the reference video (the shared
    fixtures register none; the pattern of tests/test_gradio_ltx_edit.py's
    ``ltx_edit_client``). Starts on LTX 2.3."""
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
    lora = tmp_path / "test-control.safetensors"
    _control_safetensors(lora)

    cfg = {
        "server": {"log_dir": (tmp_path / "logs").as_posix()},
        "model": {"backend": "mock", **fragment, "ic_loras": {"test-control": lora.as_posix()}},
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


def _mp4(path, n_frames, size=(384, 256)) -> str:
    from services import video_io

    frames = [Image.new("RGB", size, (i * 8 % 256, 90, 160)) for i in range(n_frames)]
    video_io.encode_frames_to_mp4(frames, path, frame_rate=24)
    return str(path)


def _png(path) -> str:
    Image.new("RGB", (384, 256), (40, 120, 200)).save(path)
    return str(path)


def _wav_file(path, seconds: float) -> str:
    n = int(round(seconds * 16000))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(struct.pack("<%dh" % n,
                                  *[1000 if (i // 40) % 2 == 0 else -1000 for i in range(n)]))
    return str(path)


def _accepted(client, values: dict, extras: dict) -> dict:
    """Run the handler against the app; the request the job recorded."""
    api = ApiClient(_BASE, client=client)
    args, kw = _handler_call(values)
    out = list(make_chain_handler(api)(*args, **kw, extras=extras,
                                       poll_interval=0.01, poll_timeout_min=1))
    assert out[-1][0].startswith("Completed"), out[-1]
    job_id = next(job for _msg, job, _v in reversed(out) if job)
    return _metadata(client, job_id)


#: The LTX25 rows are the suite's representatives of the whole app taking a
#: chain's end source, reference video and long audio on LTX 2.5: keep them.
_BASE_MODELS = ("LTX23", "LTX25")
_SIZE = {"width": 384, "height": 256}


@needs_ffmpeg
@pytest.mark.parametrize("base_model", _BASE_MODELS)
def test_7_the_server_takes_an_image_end_source_on_one_clip(chain_extras_client, tmp_path,
                                                             base_model):
    _load(chain_extras_client, base_model)
    meta = _accepted(chain_extras_client, _values(clips=[{"frames": 49}], **_SIZE),
                     {"end_source": _png(tmp_path / "end.png")})
    end = meta["request"]["end_source"]
    assert (end["context_frames"], end["strength"], end["video_id"]) == (8, 1.0, None)
    assert end["image_id"]
    assert meta["end_source"]["mode"] == "in_window"


@needs_ffmpeg
@pytest.mark.parametrize("base_model", _BASE_MODELS)
def test_7_the_server_takes_a_video_end_source_on_two_clips(chain_extras_client, tmp_path,
                                                            base_model):
    _load(chain_extras_client, base_model)
    meta = _accepted(chain_extras_client,
                     _values(clips=[{"frames": 49}, {"frames": 49}], **_SIZE),
                     {"end_source": _mp4(tmp_path / "end.mp4", 25),
                      "end_source_strength": 0.5})
    end = meta["request"]["end_source"]
    assert (end["context_frames"], end["strength"], end["image_id"]) == (8, 0.5, None)
    assert meta["end_source"]["mode"] == "reverse"


@needs_ffmpeg
@pytest.mark.parametrize("base_model", _BASE_MODELS)
def test_7_the_server_takes_a_reference_video_on_two_clips(chain_extras_client, tmp_path,
                                                           base_model):
    _load(chain_extras_client, base_model)
    meta = _accepted(chain_extras_client,
                     _values(clips=[{"frames": 49}, {"frames": 49}], **_SIZE),
                     {"ref_adapter": "test-control", "ref_control_adherence": 0.6,
                      "ref_video": _mp4(tmp_path / "ref.mp4", 97)})
    request = meta["request"]
    assert request["reference_video_id"]
    assert [(lora["name"], lora["strength"]) for lora in request["loras"]] == [
        ("test-control", 1.0)]
    assert request["conditioning_attention_strength"] == 0.6


@needs_ffmpeg
@pytest.mark.parametrize("base_model", _BASE_MODELS)
def test_7_the_server_takes_long_a2v_on_two_clips(chain_extras_client, tmp_path, base_model):
    _load(chain_extras_client, base_model)
    meta = _accepted(chain_extras_client,
                     _values(clips=[{"frames": 49}, {"frames": 49}], mode=MODE_A2V, **_SIZE),
                     {"src_audio": _wav_file(tmp_path / "voice.wav", 5.0)})
    request = meta["request"]
    assert request["source_audio"]["audio_id"]
    assert [c["num_frames"] for c in request["clips"]] == [49, 49]
