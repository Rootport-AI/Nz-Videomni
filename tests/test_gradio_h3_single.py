"""MiniMax H3 catch-up, stage 2: the Generate tab's single sends.

* single-generate A2V on ``POST /generate`` (``source_audio:{audio_id,
  strength}``) -- the operation panel's ``SingleScreen.tsx`` route;
* Ref2VA (``references``) -- ``referenceRules.ts``' ``buildReferenceBody`` /
  ``referenceNotices`` ported to ``gradio_ui/h3_requests.py``;
* the three Settings rows on every send (the conditioning cache on LTX too);
* the comfort guide under the Generate button (``resolveSequenceRowsBudget``
  + ``h3_client_math.h3_comfort_frames``).

The bodies are pinned whole. The panel's own body for the same choices leaves
out five keys the Gradio single send has always carried at the server's
defaults (``negative_prompt`` "", ``crop_output`` null, ``guidance_scale`` 1.0,
``pipeline`` "distilled", ``conditioning_images`` []); the tests pin both the
whole Gradio body and that the server reads it as the panel's.

The panel's tests named here are as of b485f614, before their cleanup of
2026-12-22.

MockTransport for the bodies; ``three_family_client`` (the mock backend's real
routes, H3 via ``POST /pipeline/load``) for the acceptance. No GPU.
"""

from __future__ import annotations

import json
import math
import struct
import wave

import gradio as gr
import httpx
import pytest

from gradio_ui import build_ui
from gradio_ui.adapters import ADAPTER_NONE
from gradio_ui.api_client import ApiClient
from gradio_ui.comfort import (
    resolve_sequence_rows_budget,
    single_comfort_frames,
    single_comfort_text,
)
from gradio_ui.constraints import LTX_CONSTRAINTS, normalize_constraints
from gradio_ui.h3_requests import (
    build_reference_body,
    reference_files,
    reference_notices,
    reference_tag,
    reference_tag_line,
    references_sent,
    sequence_references,
)
from gradio_ui.handlers import (
    a2v_audio_change_handler,
    build_a2v_chain_payload,
    make_chain_handler,
    make_generate_handler,
    suggest_frames_for_audio,
)
from gradio_ui.i18n import LABELS
from gradio_ui.ltx_chain import CHAIN_EXTRA_DEFAULTS
from gradio_ui.presets import KF_MAX_SLOTS

import h3_client_math
from test_gradio_h3_chain import (
    LTX_KEYFRAME_DEFAULTS,
    _generate_lines,
    _image_states,
    _lang_state,
    _live,
)

_BASE = "http://testserver"

H3 = normalize_constraints({
    "num_frames": {"step": 17, "offset": 5, "min": 22, "max": 481},
    "dimension_multiple": 32,
    "frame_rate": {"min": 24, "max": 24},
    "sampling": {
        "num_inference_steps": {"min": 1, "max": 50, "step": 1, "default": 20},
        "shift_video": {"min": 1, "max": 20, "step": 0.1, "default": 12},
        "shift_audio": {"min": 1, "max": 20, "step": 0.1, "default": 3},
    },
    "source_audio": {"strength": {"min": 0.0, "max": 1.0, "step": 0.05, "default": 0.5}},
    "reference": {"max_images": 9, "max_videos": 3, "max_audios": 3, "max_total": 12,
                  "video_total_sec": 15.0, "audio_total_sec": 15.0, "clip_min_sec": 2.0},
    "chain": {"overlap_frames": 22},
})
H3_SCOPE = {"engine_family": "h3", "constraints": H3}
LTX_SCOPE = {"engine_family": "ltx", "constraints": LTX_CONSTRAINTS}
NO_WEIGHTS = {"transformer_role": None, "transformer_quant_class": None}

#: The keys the Gradio single body always carries, at the server's defaults.
GRADIO_DEFAULTS = {"negative_prompt": "", "crop_output": None, "guidance_scale": 1.0,
                   "pipeline": "distilled", "conditioning_images": []}


def _wav(path, seconds: float, sr: int = 16000):
    n = int(round(seconds * sr))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(struct.pack("<%dh" % n, *[1000 if (i // 40) % 2 == 0 else -1000
                                                for i in range(n)]))
    return str(path)


def _kf_args():
    return [(False, None, 0, 0.8)] * KF_MAX_SLOTS


def _capture_api(captured: dict, *, status: int = 409) -> ApiClient:
    """Uploads answer ids numbered per store; a generate send is recorded and
    answered ``status`` (409 by default: the handler stops before polling)."""
    counters = {"image": 0, "video": 0, "audio": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        for kind in counters:
            if path.endswith(f"/upload/{kind}"):
                counters[kind] += 1
                captured.setdefault("uploads", []).append(kind)
                return httpx.Response(200, json={f"{kind}_id": f"{kind[:3]}-{counters[kind]}"})
        if path.endswith("/generate") or path.endswith("/generate/chain"):
            captured.setdefault("paths", []).append(path)
            captured["body"] = json.loads(request.content)
            return httpx.Response(status, json={"job_id": "job-1"})
        return httpx.Response(404, json={})

    return ApiClient(_BASE, client=httpx.Client(transport=httpx.MockTransport(handler)))


def _run(api, *, src_audio=None, constraints=H3, frames=124, **kw):
    generate = make_generate_handler(api)
    kw.setdefault("num_inference_steps", 20)
    kw.setdefault("shift_video", 12.0)
    kw.setdefault("shift_audio", 3.0)
    return list(generate("a cat", "", _kf_args(), 640, 384, False, 0, 0, frames, 24, 42,
                         ADAPTER_NONE, 1.0, 1.0, 1.0, None, {}, "en", 0.01, 1, src_audio,
                         constraints=constraints, **kw))


# ------------------------------------------------------ single A2V on H3 ---


def test_h3_a2v_body_is_the_panels_plus_the_gradio_defaults(tmp_path):
    captured: dict = {}
    _run(_capture_api(captured), src_audio=_wav(tmp_path / "v.wav", 6.0),
         source_audio_strength=0.65)
    assert captured["paths"] == ["/api/v1/generate"]
    # The operation panel's body for the same choices (toGenerateRequest +
    # source_audio, SingleScreen.tsx).
    panel = {"prompt": "a cat", "width": 640, "height": 384, "num_frames": 124,
             "frame_rate": 24, "seed": 42, "num_inference_steps": 20,
             "shift_video": 12, "shift_audio": 3,
             "source_audio": {"audio_id": "aud-1", "strength": 0.65}}
    assert captured["body"] == {**panel, **GRADIO_DEFAULTS}
    # The panel's own check (SingleScreen.sourceAudio.test.tsx): no chain-only key.
    for key in ("clips", "stage2_window", "overlap_frames", "overlap_strength",
                "chunked_upsample"):
        assert key not in captured["body"], key
    # The five extra keys are the server's defaults: it reads both bodies alike.
    from api.models import GenerateRequest

    assert (GenerateRequest.model_validate(captured["body"]).model_dump()
            == GenerateRequest.model_validate(panel).model_dump())


def test_an_unreadable_strength_falls_back_to_the_served_default(tmp_path):
    captured: dict = {}
    _run(_capture_api(captured), src_audio=_wav(tmp_path / "v.wav", 6.0),
         source_audio_strength=None)
    assert captured["body"]["source_audio"] == {"audio_id": "aud-1", "strength": 0.5}


def test_pi_h3_locks_the_sampling_on_the_a2v_send_too(tmp_path):
    captured: dict = {}
    locked = dict(H3, pi_h3={"4steps": {"num_inference_steps": 4, "shift_video": 12.0,
                                        "shift_audio": 3.0}})
    _run(_capture_api(captured), src_audio=_wav(tmp_path / "v.wav", 6.0),
         constraints=locked, pi_h3="4steps", source_audio_strength=0.5)
    body = captured["body"]
    assert body["pi_h3"] == "4steps"
    assert not {"num_inference_steps", "shift_video", "shift_audio"} & set(body)
    assert body["source_audio"] == {"audio_id": "aud-1", "strength": 0.5}


def test_a_too_short_wav_is_refused_on_plain_time_with_zero_calls(tmp_path):
    # 22 frames at 24 fps need 0.917 s (the server's own example).
    captured: dict = {}
    out = _run(_capture_api(captured), src_audio=_wav(tmp_path / "s.wav", 0.5), frames=22)
    assert "uploads" not in captured and "body" not in captured
    assert out[-1][0] == LABELS["en"]["a2v_msg_too_short"].format(
        frames=22, fps=24.0, video=22 / 24, need=22 / 24, have=0.5)
    # 1.0 s covers it: sent.
    captured = {}
    _run(_capture_api(captured), src_audio=_wav(tmp_path / "ok.wav", 1.0), frames=22)
    assert captured["body"]["num_frames"] == 22
    assert h3_client_math.audio_covers_frames(1.0, 22, 24) is True


def test_ltx_keeps_its_chain_route(tmp_path):
    captured: dict = {}
    generate = make_generate_handler(_capture_api(captured))
    list(generate("a cat", "", _kf_args(), 512, 320, False, 0, 0, 49, 24, 42,
                  ADAPTER_NONE, 1.0, 1.0, 1.0, None, {}, "en", 0.01, 1,
                  _wav(tmp_path / "v.wav", 6.0), source_audio_strength=0.65))
    assert captured["paths"] == ["/api/v1/generate/chain"]
    body = captured["body"]
    assert body["source_audio"] == {"audio_id": "aud-1"}
    assert body == build_a2v_chain_payload(
        audio_id="aud-1", num_frames=49, prompt="a cat", negative_prompt="",
        width=512, height=320, crop_output=None, frame_rate=24, seed=42,
        conditioning_images=[], loras=[])


def test_the_wav_suggestion_lands_on_the_served_grid(tmp_path):
    # The panel's audioFit / useBatchForm.h3 figures: 5 s -> 107, 2 s -> 39,
    # 3.886 s -> 90 (17n+5 at 24 fps).
    for seconds, frames in ((5.0, 107), (2.0, 39), (3.886, 90)):
        upd = a2v_audio_change_handler(_wav(tmp_path / f"{seconds}.wav", seconds),
                                       24, "en", H3_SCOPE)
        assert upd["value"] == frames, seconds
    # LTX (or no scope): the LTX suggestion, as before.
    wav = _wav(tmp_path / "ltx.wav", 5.0)
    assert a2v_audio_change_handler(wav, 24, "en", LTX_SCOPE)["value"] == \
        suggest_frames_for_audio(5.0, 24)
    assert a2v_audio_change_handler(wav, 24, "en")["value"] == suggest_frames_for_audio(5.0, 24)


def test_the_a2v_wiring_hands_the_scope_to_the_suggestion():
    demo = build_ui(_BASE, api_key=None)
    dep = next(d for d in demo.fns.values() if d.fn is a2v_audio_change_handler)
    ins = list(dep.inputs)
    assert isinstance(ins[-1], gr.State) and ins[-1].value == {
        "engine_family": "", "constraints": LTX_CONSTRAINTS}   # gen_scope_state
    assert isinstance(ins[0], gr.File) and ins[0].file_types == ["audio"]
    # .upload: the field's .change starts the live lines, and may start one
    # always_last wiring only.
    assert [tuple(target) for target in dep.targets] == [(ins[0]._id, "upload")]
    assert dep.trigger_mode == "always_last"
    assert [out.elem_id for out in dep.outputs] == ["gen_num_frames"]


# ---------------------------------------------------------- Ref2VA rules ---


def test_reference_body_order_is_kind_then_card_number():
    # referenceRules.test.ts' order case, without max_sec (the 15-second cut
    # is not ported).
    uploaded = [("audio", 2, "audio-2"), ("video", 2, "video-2"), ("picture", 4, "picture-4"),
                ("video", 1, "video-1"), ("picture", 1, "picture-1")]
    assert build_reference_body(uploaded) == [
        {"kind": "picture", "id": "picture-1", "slot": 1},
        {"kind": "picture", "id": "picture-4", "slot": 4},
        {"kind": "video", "id": "video-1", "slot": 1},
        {"kind": "video", "id": "video-2", "slot": 2},
        {"kind": "audio", "id": "audio-2", "slot": 2},
    ]


def test_references_go_out_only_on_h3_with_enable_without_fl2va_or_a2v():
    # referenceRules.test.ts: empty off H3, with FL2VA loaded and with Enable
    # off; a Hybrid / unknown file (null) and Ref2VA send. A2V is exclusive.
    assert references_sent(H3, True, None, False) is True
    assert references_sent(H3, True, "ref2va", False) is True
    assert references_sent(H3, True, "fl2va", False) is False
    assert references_sent(H3, False, "ref2va", False) is False
    assert references_sent(H3, True, None, True) is False
    assert references_sent(LTX_CONSTRAINTS, True, None, False) is False


def test_reference_notices_table():
    # referenceRules.test.ts, case for case.
    n = reference_notices
    assert n("fl2va", True, False, 2) == ["fl2vaLoaded"]
    assert n("fl2va", True, False, 0) == ["fl2vaLoaded", "noReferences"]
    assert n("fl2va", False, False, 0) == []
    assert n("ref2va", False, False, 0) == ["ref2vaLoaded"]
    assert n("ref2va", True, False, 1) == []
    assert n("ref2va", True, False, 0) == ["noReferences"]
    assert n("fl2va", True, True, 0) == []
    assert n(None, True, True, 0) == []
    assert n(None, True, False, 0) == ["noReferences"]
    assert n(None, False, False, 0) == []


def test_tags_and_the_tag_line():
    assert [reference_tag(k, 1) for k in ("picture", "video", "audio")] == [
        "<Picture 1>", "<Video 1>", "<Audio 1>"]
    files = reference_files(["C:/a/cat.png", "C:/a/dog.png"], "C:/b/walk.mp4", None)
    assert files == [("picture", 1, "C:/a/cat.png"), ("picture", 2, "C:/a/dog.png"),
                     ("video", 1, "C:/b/walk.mp4")]
    assert reference_tag_line(files) == (
        "`<Picture 1>` cat.png · `<Picture 2>` dog.png · `<Video 1>` walk.mp4")
    assert reference_tag_line([]) == ""
    assert [r.kind for r in sequence_references(files)] == ["image", "image", "video"]
    assert all(r.seconds is None for r in sequence_references(files))


def _ref_files(tmp_path):
    from PIL import Image

    pics = []
    for name in ("cat.png", "dog.png"):
        Image.new("RGB", (64, 48), (40, 120, 200)).save(tmp_path / name)
        pics.append(str(tmp_path / name))
    (tmp_path / "walk.mp4").write_bytes(b"\x00" * 16)
    return pics, [str(tmp_path / "walk.mp4")], [_wav(tmp_path / "voice.wav", 3.0)]


def test_the_reference_send_uploads_each_store_and_names_each_card(tmp_path):
    pics, vids, auds = _ref_files(tmp_path)
    captured: dict = {}
    _run(_capture_api(captured), reference_enabled=True, reference_pictures=pics,
         reference_videos=vids, reference_audios=auds)
    assert captured["uploads"] == ["image", "image", "video", "audio"]
    body = captured["body"]
    assert body["references"] == [
        {"kind": "picture", "id": "ima-1", "slot": 1},
        {"kind": "picture", "id": "ima-2", "slot": 2},
        {"kind": "video", "id": "vid-1", "slot": 1},
        {"kind": "audio", "id": "aud-1", "slot": 1},
    ]
    assert "source_audio" not in body
    assert body == {"prompt": "a cat", "width": 640, "height": 384, "num_frames": 124,
                    "frame_rate": 24.0, "seed": 42, "num_inference_steps": 20,
                    "shift_video": 12.0, "shift_audio": 3.0,
                    "references": body["references"], **GRADIO_DEFAULTS}


@pytest.mark.parametrize("case", ["fl2va", "enable_off", "a2v", "ltx"])
def test_no_reference_is_uploaded_or_sent(tmp_path, case):
    pics, vids, auds = _ref_files(tmp_path)
    captured: dict = {}
    kw = dict(reference_enabled=case != "enable_off", reference_pictures=pics,
              reference_videos=vids, reference_audios=auds,
              transformer_role="fl2va" if case == "fl2va" else "ref2va")
    if case == "a2v":
        _run(_capture_api(captured), src_audio=_wav(tmp_path / "a2v.wav", 6.0), **kw)
        assert captured["uploads"] == ["audio"]            # the A2V audio only
        assert "source_audio" in captured["body"]
    elif case == "ltx":
        generate = make_generate_handler(_capture_api(captured))
        list(generate("a cat", "", _kf_args(), 512, 320, False, 0, 0, 49, 24, 42,
                      ADAPTER_NONE, 1.0, 1.0, 1.0, None, {}, "en", 0.01, 1, None, **kw))
        assert "uploads" not in captured
    else:
        _run(_capture_api(captured), **kw)
        assert "uploads" not in captured
    assert "references" not in captured["body"]


def test_the_notices_under_generate_in_both_languages():
    demo = build_ui(_BASE, api_key=None)
    fl2va = {"transformer_role": "fl2va", "transformer_quant_class": None}
    upd = demo.on_gen_ref_notices(H3_SCOPE, fl2va, True, None, None, None, None, "en")
    assert upd == {"__type__": "update", "visible": True,
                   "value": LABELS["en"]["ref_notice_fl2va"] + "\n\n"
                   + LABELS["en"]["ref_notice_none"]}
    # The operation panel's wording (strings.ts single.reference.notices).
    assert LABELS["en"]["ref_notice_fl2va"] == (
        "An FL2VA model is loaded. The references will be ignored. "
        "Load a Ref2VA model or a Hybrid model.")
    assert LABELS["ja"]["ref_notice_ref2va"] == (
        "Ref2VA モデルがロードされています。参照資料を使わない場合、"
        "FL2VA モデルまたは Hybrid モデルのほうが高精度です。")
    ref2va = {"transformer_role": "ref2va", "transformer_quant_class": None}
    upd = demo.on_gen_ref_notices(H3_SCOPE, ref2va, False, None, None, None, None, "ja")
    assert upd["value"] == LABELS["ja"]["ref_notice_ref2va"] and upd["visible"] is True
    # A used card: nothing to say. A2V: no notice either.
    assert demo.on_gen_ref_notices(H3_SCOPE, ref2va, True, None, ["a.png"], None, None,
                                   "en")["visible"] is False
    assert demo.on_gen_ref_notices(H3_SCOPE, fl2va, True, "a.wav", None, None, None,
                                   "en")["visible"] is False
    # LTX: no Reference, no notice.
    assert demo.on_gen_ref_notices(LTX_SCOPE, fl2va, True, None, None, None, None,
                                   "en") == {"__type__": "update", "value": "", "visible": False}
    assert demo.on_ref_tags(["C:/x/a.png"], None, None)["value"] == "`<Picture 1>` a.png"


def _scope_and_weights(demo) -> list:
    """The States the model refresh fills: the scope and the loaded weights."""
    refresh = next(d for d in demo.fns.values()
                   if getattr(d.fn, "__name__", "") == "refresh_model_dropdowns")
    return list(refresh.outputs)[6:8]


def test_the_reference_accordion_and_its_wiring():
    demo = build_ui(_BASE, api_key=None)
    en = LABELS["en"]
    files = {c.label: c for c in demo.blocks.values() if isinstance(c, gr.File)}
    for key, types in (("ref_lbl_pictures", ["image"]), ("ref_lbl_videos", ["video"]),
                       ("ref_lbl_audios", ["audio"])):
        f = files[en[key]]
        assert (f.file_count, f.type, list(f.file_types)) == ("multiple", "filepath", types)
    # The A2V audio input is still the first audio-only file of the page.
    first_audio = next(c for c in demo.blocks.values()
                       if isinstance(c, gr.File) and c.file_types == ["audio"])
    assert first_audio.label == en["a2v_lbl_audio"]
    # The notices read each field for what it is, and follow it.
    *_guides, notices = _generate_lines(demo)
    dep, call = _live(demo, notices)
    scope, weights = _scope_and_weights(demo)
    # Other tabs have fields of these labels too: the Generate tab's come first.
    enable, a2v, pics, vids, auds = (
        next(c for c in demo.blocks.values() if getattr(c, "label", None) == en[key])
        for key in ("ref_enable", "a2v_lbl_audio", "ref_lbl_pictures", "ref_lbl_videos",
                    "ref_lbl_audios"))
    assert {(c._id, "change") for c in (scope, weights, _lang_state(demo), enable, a2v, pics,
                                        vids, auds)} <= set(dep.targets)
    ref2va = {"transformer_role": "ref2va", "transformer_quant_class": None}
    on = {scope: H3_SCOPE, weights: ref2va, enable: True}
    assert call(on) == {"__type__": "update", "value": en["ref_notice_none"], "visible": True}
    assert call({**on, enable: False})["value"] == en["ref_notice_ref2va"]
    for given in ({pics: ["a.png"]}, {vids: ["b.mp4"]}, {auds: ["c.wav"]}, {a2v: "d.wav"}):
        assert call({**on, **given})["visible"] is False
    # The tag line sits under the three inputs.
    tags = auds.parent.children[auds.parent.children.index(auds) + 1]
    tag_dep, tag_line = _live(demo, tags)
    assert {(c._id, "change") for c in (pics, vids, auds)} <= set(tag_dep.targets)
    assert tag_line({pics: ["p/a.png"], vids: ["b.mp4"], auds: ["c.wav"]})["value"] == (
        "`<Picture 1>` a.png · `<Video 1>` b.mp4 · `<Audio 1>` c.wav")


def test_dispatch_forwards_the_h3_values_to_generate(monkeypatch):
    import gradio_ui.ui as ui_mod

    seen = []
    real = ui_mod.make_generate_handler

    def spy_factory(api):
        def gen(*a, **k):
            seen.append({key: k[key] for key in (
                "source_audio_strength", "transformer_role", "reference_enabled",
                "reference_pictures", "reference_videos", "reference_audios",
                "keep_reference_latents", "keep_text_conditioning", "te_combined_read")})
            yield ("", "", None)
        return gen

    monkeypatch.setattr(ui_mod, "make_generate_handler", spy_factory)
    demo = build_ui(_BASE, api_key=None)
    monkeypatch.setattr(ui_mod, "make_generate_handler", real)
    dep = next(d for d in demo.fns.values() if getattr(d.fn, "__name__", "") == "dispatch")
    args = [
        "p", "", 640, 384, False, 0, 0, 124, 24.0, -1, "none", 1.0, 1.0, 1.0, None, {},
        "en", 1.0, 60.0, None, False, [], "", "same", "", "add", "", True, H3_SCOPE,
        20, 12.0, 3.0, True, "off", False, 20, 2,
        0.65, {"transformer_role": "ref2va", "transformer_quant_class": "int8"},
        True, ["a.png"], ["b.mp4"], ["c.wav"], True, True, True,
        False, False, True,     # the Dynamic Prompts checkboxes (stage 6), off
        False, 11.0, 2.5, 0.25, "vsf", 1.0, "sage", True, False, True, "default",
        False, True,
    ]
    assert len(args) == 62
    list(dep.fn(*args))
    assert seen == [{"source_audio_strength": 0.65, "transformer_role": "ref2va",
                     "reference_enabled": True, "reference_pictures": ["a.png"],
                     "reference_videos": ["b.mp4"], "reference_audios": ["c.wav"],
                     "keep_reference_latents": True, "keep_text_conditioning": True,
                     "te_combined_read": True}]
    # The wiring: the nine right after the Spark-H3 controls.
    en = LABELS["en"]
    labels = [getattr(c, "label", None) for c in dep.inputs]
    i = labels.index(en["accel_lbl_spark_h3_full_steps"])
    assert labels[i + 1] == en["a2v_lbl_strength"]
    assert isinstance(list(dep.inputs)[i + 2], gr.State)
    assert labels[i + 3:i + 10] == [
        en["ref_enable"], en["ref_lbl_pictures"], en["ref_lbl_videos"], en["ref_lbl_audios"],
        en["accel_lbl_keep_reference_latents"], en["accel_lbl_keep_text_conditioning"],
        en["accel_lbl_te_combined_read"]]


# ------------------------------------------------------ the Settings rows ---


def test_the_rows_ride_each_send_only_when_on(tmp_path):
    # H3 /generate: all three.
    captured: dict = {}
    _run(_capture_api(captured), keep_reference_latents=True, keep_text_conditioning=True,
         te_combined_read=True)
    assert list(captured["body"])[-3:] == ["keep_reference_latents", "keep_text_conditioning",
                                           "te_combined_read"]
    assert all(captured["body"][k] is True for k in list(captured["body"])[-3:])
    # Off: none of the keys.
    captured = {}
    _run(_capture_api(captured))
    assert not {"keep_reference_latents", "keep_text_conditioning",
                "te_combined_read"} & set(captured["body"])


def test_the_conditioning_cache_rides_every_ltx_send_and_changes_nothing_else(tmp_path):
    def ltx_single(**kw):
        captured: dict = {}
        generate = make_generate_handler(_capture_api(captured))
        list(generate("a cat", "", _kf_args(), 512, 320, False, 0, 0, 49, 24, 42,
                      ADAPTER_NONE, 1.0, 1.0, 1.0, None, {}, "en", 0.01, 1,
                      kw.pop("src_audio", None), **kw))
        return captured["body"]

    off, on = ltx_single(), ltx_single(keep_text_conditioning=True)
    assert on == {**off, "keep_text_conditioning": True}
    assert list(on)[-1] == "keep_text_conditioning"
    wav = _wav(tmp_path / "v.wav", 6.0)
    off, on = ltx_single(src_audio=wav), ltx_single(src_audio=wav, keep_text_conditioning=True)
    assert on == {**off, "keep_text_conditioning": True}
    assert list(on)[-1] == "keep_text_conditioning"

    # The Clip Chain handler (keyword).
    def chain(**kw):
        captured: dict = {}
        chain_h = make_chain_handler(_capture_api(captured))
        slots = [True, "", 121] * 2 + [False, "", 121] * 22
        list(chain_h("a cat", "", 1280, 768, False, 0, 0, 24, 42, 3, 0.5, *slots,
                     {}, "en", 0.01, 1, **kw))
        return captured["body"]

    off, on = chain(), chain(keep_text_conditioning=True)
    assert on == {**off, "keep_text_conditioning": True}
    assert list(on)[-1] == "keep_text_conditioning"


def _chain_args_ui():
    """The Clip Chain tab's wired inputs up to (not including) the trailing
    keyword block, for an ordinary 2-clip LTX chain: the handler's positional
    parameters minus ``src_audio`` (ui.py does not wire it positionally)."""
    args = ["Base prompt", "", 1280, 768, False, 0, 0, 24.0, -1, 3, 0.5]
    for i in range(24):
        args.extend([i < 2, "", 121])
    args.extend([None, None, None, None, "none", None, 73, False,
                 False, 11.0, 2.5, 0.25, "nag", 1.5])
    return args


def _raw_chain_body(fn, *args, **kw) -> bytes:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["raw"] = request.content
        return httpx.Response(409, json={})

    api = ApiClient(_BASE, client=httpx.Client(transport=httpx.MockTransport(handler)))
    list(fn(api)(*args, **kw))
    return captured["raw"]


#: The 2-clip LTX chain's body as the Clip Chain tab has always sent it with
#: every Settings value at its default (the conditioning cache off).
LTX_CHAIN_BODY = {
    "prompt": "Base prompt", "negative_prompt": "", "width": 1280, "height": 768,
    "crop_output": None, "frame_rate": 24.0, "num_inference_steps": 8,
    "guidance_scale": 1.0, "seed": -1, "pipeline": "distilled", "overlap_frames": 3,
    "overlap_strength": 0.5, "chunked_upsample": False,
    "clips": [{"num_frames": 121}, {"num_frames": 121}],
}


def test_the_clip_chain_tab_sends_the_cache_only_when_on_and_is_otherwise_byte_identical():
    """ui.py's chain_dispatch takes 15 trailing values now (the cache, then
    the three Dynamic Prompts checkboxes of stage 6, here at their defaults),
    then the tab's extras block (台帳 1-316 の A の段 5b, at its defaults) and
    its keyframe rows (without an image).
    Off: the bytes on the wire are those of the handler called without the
    new keyword -- the call the tab made before -- and the body is the pinned
    one. On: the same body plus ``keep_text_conditioning`` last."""
    defaults = ["sage", True, False, True, "default", False, True, "standard",
                False, 20, 2]

    def via_tab(cache):
        def factory(api):
            demo = build_ui(_BASE, api_key=None)
            demo.api._client = api._client
            return demo.chain_dispatch
        return _raw_chain_body(factory, *_chain_args_ui(), *defaults, cache,
                               False, False, True, *CHAIN_EXTRA_DEFAULTS.values(),
                               *LTX_KEYFRAME_DEFAULTS)

    before = _raw_chain_body(
        make_chain_handler, *_chain_args_ui(),
        attention_backend="sage", block_swap_prefetch=True, keep_resident=False,
        fused_gguf_dequant_kernel=True, vae_mode="default",
        keep_resident_embeddings=False, embed_mp4_metadata=True,
        stage2_window="standard", spark_h3=False, spark_h3_ratio_percent=20,
        spark_h3_full_steps=2)
    off = via_tab(False)
    assert off == before
    assert json.loads(off) == LTX_CHAIN_BODY
    on = json.loads(via_tab(True))
    assert on == {**LTX_CHAIN_BODY, "keep_text_conditioning": True}
    assert list(on)[-1] == "keep_text_conditioning"


# ------------------------------------------------------- the comfort guide ---

LIMITS = {
    "max_num_frames": 481,
    "comfort_budgets": {
        "ltx": {"spatial_factor": 32, "temporal_factor": 8, "rows": [{}],
                "single_rows_budget": None},
        "ltx25": {"spatial_factor": 32, "temporal_factor": 8, "rows": [{}],
                  "single_rows_budget": None},
        "h3": {"spatial_factor": 32, "temporal_factor": 8, "rows": [],
               "single_rows_budget": 219516,
               "single_rows_budget_by_quant_class": {"w4a8": 203092}},
    },
}


def _with_h3(**profile):
    return {**LIMITS, "comfort_budgets": {**LIMITS["comfort_budgets"], "h3": {
        "spatial_factor": 32, "temporal_factor": 8, "rows": [], **profile}}}


def test_the_rows_line_table():
    # comfortTable.test.ts' resolveSequenceRowsBudget cases.
    assert resolve_sequence_rows_budget(LIMITS, "h3") == 219516
    for family in ("ltx", "ltx25", "wan", "", None, "constructor"):
        assert resolve_sequence_rows_budget(LIMITS, family) is None, family
    assert resolve_sequence_rows_budget({"max_num_frames": 481}, "h3") is None
    for bad in (0, -1, math.nan):
        assert resolve_sequence_rows_budget(_with_h3(single_rows_budget=bad), "h3") is None
    assert resolve_sequence_rows_budget(LIMITS, "h3", "w4a8") == 203092
    for kind in ("int8", "fp8", None):
        assert resolve_sequence_rows_budget(LIMITS, "h3", kind) == 219516
    for bad in (0, -1, math.nan, math.inf):
        assert resolve_sequence_rows_budget(
            _with_h3(single_rows_budget=219516,
                     single_rows_budget_by_quant_class={"w4a8": bad}), "h3", "w4a8") == 219516
    for by_class in (None, {}):
        assert resolve_sequence_rows_budget(
            _with_h3(single_rows_budget=219516, single_rows_budget_by_quant_class=by_class),
            "h3", "w4a8") == 219516
    assert resolve_sequence_rows_budget(_with_h3(single_rows_budget=219516), "h3",
                                        "w4a8") == 219516
    for family in ("ltx", "ltx25", "wan", "", None):
        for kind in ("int8", "fp8", "w4a8", None):
            assert resolve_sequence_rows_budget(LIMITS, family, kind) is None


def test_the_guide_frames_match_the_panels_markers():
    grid = H3["num_frames"]
    one_kf = single_comfort_frames(LIMITS, "h3", None, 1920, 1088, grid, keyframe_count=1)
    assert one_kf == 345                                     # 362 would be 223,574
    assert single_comfort_frames(LIMITS, "h3", None, 1920, 1088, grid) == 362
    video = sequence_references([("video", 1, "v.mp4")])     # unknown length = 15 s
    assert single_comfort_frames(LIMITS, "h3", None, 1280, 768, grid, references=video) == 345
    nine = sequence_references([("picture", i, f"{i}.png") for i in range(1, 10)])
    assert single_comfort_frames(LIMITS, "h3", None, 1920, 1088, grid, references=nine) == 294
    assert single_comfort_frames(_with_h3(single_rows_budget=1), "h3", None, 1920, 1088,
                                 grid) == 22
    assert single_comfort_frames(LIMITS, "h3", None, 0, 1088, grid) is None
    assert single_comfort_frames(LIMITS, "ltx", None, 1920, 1088, grid) is None
    # The per-kind line.
    assert single_comfort_frames(LIMITS, "h3", "w4a8", 1920, 1088, grid) == \
        h3_client_math.h3_comfort_frames(1920, 1088, budget=203092, min_frames=22,
                                         max_frames=481)


def test_the_guide_line_in_both_languages():
    assert single_comfort_text(362, 345, "en") == "Comfort-limit guide: 362 frames"
    assert single_comfort_text(362, 379, "en") == (
        "Comfort-limit guide: 362 frames — **Beyond this point generation is expected "
        "to fail (out of VRAM).**")
    assert single_comfort_text(362, 379, "ja") == (
        "快適上限の目安: 362フレーム — **VRAM不足で生成に失敗する可能性があります。**")
    assert single_comfort_text(362, "", "en") == "Comfort-limit guide: 362 frames"


def test_the_guide_follows_size_keyframes_and_the_cards_that_are_sent():
    demo = build_ui(_BASE, api_key=None)
    cfg = {"limits": LIMITS}
    no_kf = [False, None] * KF_MAX_SLOTS
    one_kf = [True, "k.png"] + [False, None] * (KF_MAX_SLOTS - 1)

    def guide(w, h, nf, scope=H3_SCOPE, weights=NO_WEIGHTS, enable=False, vids=None,
              a2v=None, kf=no_kf, lang="en"):
        return demo.on_gen_comfort(w, h, nf, cfg, scope, weights, lang, enable,
                                   None, vids, None, a2v, *kf)

    assert guide(1920, 1088, 345)["value"] == "Comfort-limit guide: 362 frames"
    assert guide(1920, 1088, 345, kf=one_kf)["value"] == "Comfort-limit guide: 345 frames"
    assert "VRAM" in guide(1920, 1088, 379)["value"]
    # A sent video card counts; FL2VA, Enable off or an A2V audio do not send it.
    assert guide(1280, 768, 345, enable=True, vids=["v.mp4"])["value"].endswith(" 345 frames")
    fl2va = {"transformer_role": "fl2va", "transformer_quant_class": None}
    assert guide(1280, 768, 345, enable=True, vids=["v.mp4"], weights=fl2va)["value"] \
        .endswith(" 481 frames")
    assert guide(1280, 768, 345, enable=True, vids=["v.mp4"], a2v="a.wav")["value"] \
        .endswith(" 481 frames")
    # The weights' kind picks the per-kind line.
    w4a8 = {"transformer_role": None, "transformer_quant_class": "w4a8"}
    assert guide(1920, 1088, 22, weights=w4a8)["value"] == "Comfort-limit guide: {} frames" \
        .format(h3_client_math.h3_comfort_frames(1920, 1088, budget=203092, min_frames=22,
                                                 max_frames=481))
    # LTX: hidden (LTX's guide is its own comfort-limit line, on_gen_ltx_comfort).
    assert guide(1280, 768, 49, scope=LTX_SCOPE) == {"__type__": "update", "value": "",
                                                     "visible": False}
    # The wiring: shown near the Generate button, recomputed on size / frames.
    en = LABELS["en"]
    dep, call = _live(demo, _generate_lines(demo)[0])
    size = [next(c for c in dep.inputs if getattr(c, "elem_id", None) == name)
            for name in ("gen_width", "gen_height", "gen_num_frames")]
    config = next(c for c in dep.inputs if isinstance(c, gr.State) and c.value == {})
    dispatch = next(d for d in demo.fns.values() if getattr(d.fn, "__name__", "") == "dispatch")
    slots = list(dispatch.inputs)[-4 * KF_MAX_SLOTS:]
    uses, images = slots[::4], _image_states(demo, slots[1::4])
    enable, a2v, *cards = (
        next(c for c in demo.blocks.values() if getattr(c, "label", None) == en[key])
        for key in ("ref_enable", "a2v_lbl_audio", "ref_lbl_pictures", "ref_lbl_videos",
                    "ref_lbl_audios"))
    inputs = [*size, config, *_scope_and_weights(demo), _lang_state(demo), enable, *cards, a2v,
              *(c for pair in zip(uses, images) for c in pair)]
    assert len(set(inputs)) == 12 + 2 * KF_MAX_SLOTS
    assert set(inputs) <= set(dep.inputs)
    assert {(c._id, "change") for c in inputs} <= set(dep.targets)
    # Each value arrives as the argument it is.
    for values in ((1920, 1088, 379, cfg, H3_SCOPE, w4a8, "ja", True, ["a.png"], None, None, None,
                    *no_kf),
                   (1920, 1088, 345, cfg, H3_SCOPE, NO_WEIGHTS, "en", False, None, ["v.mp4"],
                    ["a.wav"], None, *no_kf[:-2], True, "k.png"),
                   (1280, 768, 345, cfg, H3_SCOPE, NO_WEIGHTS, "en", True, None, ["v.mp4"], None,
                    None, *no_kf),
                   (1280, 768, 345, cfg, H3_SCOPE, NO_WEIGHTS, "en", True, None, ["v.mp4"], None,
                    "a.wav", *no_kf)):
        assert call(dict(zip(inputs, values))) == demo.on_gen_comfort(*values)
    assert en["h3_comfort_line"] == "Comfort-limit guide: {frames} frames"


# ----------------------------------------- acceptance by the server (mock) ---


def _activate_h3(client) -> None:
    r = client.post("/api/v1/pipeline/load", json={"base_model": "MiniMaxH3"})
    assert r.status_code == 200, r.text


def _metadata(client, job_id: str) -> dict:
    out = client.app_context.config.output_dir / job_id / "metadata.json"
    return json.loads(out.read_text(encoding="utf-8"))


def _served_h3(client) -> dict:
    listing = client.get("/api/v1/models").json()
    return normalize_constraints(next(b for b in listing["base_models"]
                                      if b["id"] == "MiniMaxH3")["constraints"])


def _job_id(out):
    return next(job for _msg, job, _v in reversed(out) if job)


def test_the_server_takes_the_h3_a2v_send(three_family_client, tmp_path):
    _activate_h3(three_family_client)
    api = ApiClient(_BASE, client=three_family_client)
    out = _run(api, src_audio=_wav(tmp_path / "v.wav", 2.0), constraints=_served_h3(
        three_family_client), frames=22, source_audio_strength=0.65)
    assert out[-1][0].startswith("Completed"), out[-1]
    a2v = _metadata(three_family_client, _job_id(out))["a2v"]
    assert a2v["strength"] == 0.65 and a2v["source_audio_id"]


def test_the_server_takes_the_h3_reference_send(three_family_client, tmp_path):
    _activate_h3(three_family_client)
    pics, _vids, _auds = _ref_files(tmp_path)
    api = ApiClient(_BASE, client=three_family_client)
    out = _run(api, constraints=_served_h3(three_family_client), frames=22,
               reference_enabled=True, reference_pictures=pics,
               keep_reference_latents=True, keep_text_conditioning=True,
               te_combined_read=True)
    assert out[-1][0].startswith("Completed"), out[-1]
    meta = _metadata(three_family_client, _job_id(out))
    assert "references" in meta


def test_ltx_refuses_the_h3_sends(three_family_client, tmp_path):
    """A page still holding the H3 scope while the server is on LTX 2.3: the
    server answers 422 and no job is created."""
    api = ApiClient(_BASE, client=three_family_client)
    before = len(three_family_client.get("/api/v1/jobs").json())
    out = _run(api, src_audio=_wav(tmp_path / "v.wav", 6.0), frames=73,
               source_audio_strength=0.5)
    assert out[-1][1] == "" and "FEATURE_UNSUPPORTED" in out[-1][0]
    assert "'source_audio'" in out[-1][0]
    pics, _vids, _auds = _ref_files(tmp_path)
    out = _run(api, frames=73, reference_enabled=True, reference_pictures=pics)
    assert out[-1][1] == "" and "FEATURE_UNSUPPORTED" in out[-1][0]
    assert "'references'" in out[-1][0]
    assert len(three_family_client.get("/api/v1/jobs").json()) == before
