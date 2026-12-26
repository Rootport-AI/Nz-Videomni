"""MiniMax H3 catch-up, stage 3: the Gradio UI's MiniMax H3 chain tab.

``gradio_ui/h3_chain.py`` builds ``POST /generate/chain``'s body the way the
operation panel does for the same choices (``chainUtils.ts``' fixed-overlap
``buildChainRequest`` plus ``ChainedScreen.tsx``' per-clip ``references`` /
``source_audio``); ``gradio_ui/h3_chain_ui.py`` places and wires the tab;
``gradio_ui/generation_shared.py`` hands over the controls outside it.

Each expected body names the TypeScript test it is copied from (tests and line
numbers as of b485f614, before the panel's test cleanup of 2026-12-22).
MockTransport for the bodies; ``three_family_client`` (the mock backend's real
routes, MiniMax H3 via ``POST /pipeline/load``) for the acceptance. No GPU.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import gradio as gr
import httpx
import pytest

import h3_chain_math
from api.models import GenerateChainRequest
from gradio_ui import build_ui
from gradio_ui.api_client import ApiClient
from gradio_ui.chain_keyframes import CKF_FIELDS_H3, CKF_FIELDS_LTX, CKF_ROWS
from gradio_ui.constraints import LTX_CONSTRAINTS, normalize_constraints
from gradio_ui.generation_shared import (
    GENERATION_SETTINGS_FIELDS,
    NAG_FIELDS,
    TAIL_LENGTH,
    generation_settings_fields,
    h3_sampling_fields,
    negative_prompt_fields,
)
from gradio_ui.h3_chain import (
    H3_CHAIN_HEAD_FIELDS,
    H3_CHAIN_SLOT_FIELDS,
    build_h3_chain_payload,
    chain_summary,
    chain_uploads,
    latent_anchor_body,
    make_h3_chain_handler,
    plan_h3_chain,
    read_h3_chain_form,
)
from gradio_ui.handlers import build_generate_payload, make_join_handler
from gradio_ui.i18n import LABELS
from gradio_ui.presets import CHAIN_MAX_CLIPS, CHAIN_MIN_OPEN
from test_h3_a2v_api import _wav
from test_h3_chain_a2v_api import FRAMES, STARTS, _activate, _metadata
from test_h3_ref_api import _make_mp4, _need_ffmpeg

_BASE = "http://testserver"

#: The served MiniMax H3 constraints (tests/test_engine_h3_adapter.py's
#: H3_CONSTRAINTS, the parts this tab reads) plus one pi-H3 choice.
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
    "source_audio": {"strength": {"min": 0.0, "max": 1.0, "step": 0.05, "default": 0.5}},
    "chain": {
        "overlap_frames": 22,
        "overlap_pixel_frames": {"min": 5, "max": 39, "step": 17, "default": 22},
        "source_video": {"context_frames": {"min": 22, "max": 73, "step": 17, "default": 22}},
        "source_audio": {"strength": {"min": 0.0, "max": 1.0, "step": 0.05, "default": 0.5}},
        "latent_anchor": {
            "strength": {"min": 0.0, "max": 1.0, "step": 0.1, "default": 1.0},
            "cap_contrast_pct": {"min": 0, "max": 100, "step": 1, "default": 20},
            "cap_color_pct": {"min": 0, "max": 200, "step": 1, "default": 100},
            "ramp_end_frame": {"min": 23, "default": 70, "max_margin": 22},
            "anchor_window": {"step": 17, "min_frames": 51, "fixed_below": 56},
            "formula_version": 1,
        },
    },
    "reference": {"max_images": 9, "max_videos": 3, "max_audios": 3, "max_total": 12,
                  "video_total_sec": 15.0, "audio_total_sec": 15.0, "clip_min_sec": 2.0},
})
H3_SCOPE = {"engine_family": "h3", "constraints": H3}
LTX_SCOPE = {"engine_family": "ltx", "constraints": LTX_CONSTRAINTS}
NO_WEIGHTS = {"transformer_role": None, "transformer_quant_class": None}
FL2VA = {"transformer_role": "fl2va", "transformer_quant_class": None}

#: The screen at its start (two clips of 124 frames, 640x384, seed 42). The
#: Latent anchor's three frame fields start at 0 (h3_chain_ui.py).
HEAD = {
    "prompt": "a cat", "width": 640, "height": 384, "crop_enabled": False, "crop_w": 0,
    "crop_h": 0, "seed": 42, "steps": 8, "shift_video": 12.0, "shift_audio": 3.0,
    "overlap_pixel_frames": 22,
    "start_video": None, "context_frames": 22, "long_audio": None,
    "anchor_enabled": True, "anchor_strength": 1.0, "anchor_ramp_end": 0,
    "anchor_start": 0, "anchor_end": 0, "anchor_cap_contrast": 20,
    "anchor_cap_color": 100,
}
SLOT_OFF = {"enabled": False, "prompt": "", "frames": 124, "pictures": None, "videos": None,
            "audios": None, "audio": None, "strength": 0.5}
NAG = {"negative_prompt": "blurry, low quality, distorted", "nag_enabled": False,
       "nag_scale": 11.0, "nag_tau": 2.5, "nag_alpha": 0.25, "neg_method": "vsf",
       "vsf_scale": 1.5}
SETTINGS = {"attention_backend": "sage", "block_swap_prefetch": True, "keep_resident": False,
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


def _ckf_values(fields, keyframes=()) -> list:
    """A chain tab's keyframe rows, flat. ``keyframes`` fills the rows from row
    1 by field name; the rest is what the rows open with (row N on clip N)."""
    rows = [{"clip": n, "image": None, "frame": 0, "strength": 0.8}
            for n in range(1, CKF_ROWS + 1)]
    for row, given in zip(rows, keyframes):
        row.update(given)
    return [row[k] for row in rows for k in fields]


#: The LTX tab's rows as they open: chain_dispatch()'s last values.
LTX_KEYFRAME_DEFAULTS = _ckf_values(CKF_FIELDS_LTX)


def _values(*, head=None, slots=None, keyframes=(), nag=None, settings=None, scope=H3_SCOPE,
            weights=NO_WEIGHTS, lang="en") -> list:
    """The generate wiring's values, built from the name constants. ``slots``
    lists the used slots from slot 1 (each Use on unless it says otherwise);
    the rest are off. ``keyframes`` fills the keyframe rows
    (:func:`_ckf_values`)."""
    h = {**HEAD, **(head or {})}
    used = [{**SLOT_OFF, "enabled": True, **s} for s in (slots if slots is not None else [{}, {}])]
    every = used + [dict(SLOT_OFF) for _ in range(CHAIN_MAX_CLIPS - len(used))]
    n = {**NAG, **(nag or {})}
    s = {**SETTINGS, **(settings or {})}
    return ([h[k] for k in H3_CHAIN_HEAD_FIELDS]
            + [slot[k] for slot in every for k in H3_CHAIN_SLOT_FIELDS]
            + _ckf_values(CKF_FIELDS_H3, keyframes)
            + [n[k] for k in NAG_FIELDS]
            + [scope, weights, lang, 0.01, 1]
            + [s[k] for k in GENERATION_SETTINGS_FIELDS])


def _form(**kw) -> dict:
    return read_h3_chain_form(_values(**kw))


def _body(**kw) -> dict:
    """The body for these values, with each upload pair's id ``<kind>:<path>``."""
    form = _form(**kw)
    plan = plan_h3_chain(form)
    ids = {pair: f"{pair[0]}:{pair[1]}" for pair in chain_uploads(plan)}
    return build_h3_chain_payload(form, plan, ids, prompt=form["prompt"], loras=[])


def _capture_api(captured: dict, *, status: int = 409, loras=("style-a",)) -> ApiClient:
    """Uploads answer ids numbered per store; a chain send is recorded and
    answered ``status`` (409 by default: the handler stops before polling)."""
    counters = {"image": 0, "video": 0, "audio": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        for kind in counters:
            if path.endswith(f"/upload/{kind}"):
                counters[kind] += 1
                captured.setdefault("uploads", []).append(kind)
                return httpx.Response(200, json={f"{kind}_id": f"{kind[:3]}-{counters[kind]}"})
        if path.endswith("/loras"):
            captured.setdefault("lora_reads", []).append(path)
            return httpx.Response(200, json={"loras": [{"name": n} for n in loras]})
        if path.endswith("/generate") or path.endswith("/generate/chain"):
            captured.setdefault("paths", []).append(path)
            captured["body"] = json.loads(request.content)
            return httpx.Response(status, json={"job_id": "job-1"})
        return httpx.Response(404, json={})

    return ApiClient(_BASE, client=httpx.Client(transport=httpx.MockTransport(handler)))


def _run(api, values) -> list:
    return list(make_h3_chain_handler(api)(*values))


def _send(**kw) -> dict:
    captured: dict = {}
    _run(_capture_api(captured), _values(**kw))
    return captured


def _file(path) -> str:
    """A few bytes at ``path`` (the MockTransport never reads them)."""
    Path(path).write_bytes(b"\x00" * 16)
    return str(path)


def _png(path):
    from PIL import Image

    Image.new("RGB", (64, 48), (40, 120, 200)).save(path)
    return str(path)


#: The Latent anchor for two 124-frame clips at the served defaults
#: (latentAnchor.ts' resolveLatentAnchorDefaults: ramp max(23, min(70, 124 - 22))).
ANCHOR_124 = {"strength": 1.0, "ramp_end_frame": 70, "anchor_start_frame": 1,
              "anchor_end_frame": 124, "cap_contrast_pct": 20, "cap_color_pct": 100}


# ------------------------------------------------------------ 1. the T2V body ---


def test_1_the_t2v_body_is_the_panels():
    captured = _send(head={"steps": 8.4})
    assert captured["paths"] == ["/api/v1/generate/chain"]
    body = captured["body"]
    # chainUtils.test.ts (fixed-overlap mode: 640x384, 24 fps, seed 42,
    # 124 + 124, the three sampling values) and useChainForm.h3.test.ts
    # (steps 8.4 -> 8); the Latent anchor last, all six in the server's order
    # (chainUtils.test.ts), at the defaults a fresh form sends
    # (latentAnchor.test.ts).
    assert body == {
        "prompt": "a cat", "width": 640, "height": 384, "frame_rate": 24, "seed": 42,
        "num_inference_steps": 8, "shift_video": 12.0, "shift_audio": 3.0,
        "overlap_pixel_frames": 22,
        "clips": [{"num_frames": 124}, {"num_frames": 124}],
        "latent_anchor": ANCHOR_124,
    }
    assert list(body) == ["prompt", "width", "height", "frame_rate", "seed",
                          *SAMPLING_KEYS, "overlap_pixel_frames", "clips", "latent_anchor"]
    assert list(body["latent_anchor"]) == list(h3_chain_math.LATENT_ANCHOR_FIELDS)
    # None of the LTX seam fields (useChainForm.h3.test.ts) nor the Gradio
    # single body's default keys.
    for key in ("overlap_frames", "overlap_strength", "chunked_upsample", "stage2_window",
                "negative_prompt", "guidance_scale", "pipeline", "crop_output",
                "source_audio", "loras"):
        assert key not in body, key
    # The server's schema takes it as it is.
    GenerateChainRequest.model_validate(body)


def test_1_a_clip_prompt_rides_only_when_not_blank_and_crop_only_when_both_are_set():
    body = _body(slots=[{"prompt": "  "}, {"prompt": "turns left"}],
                 head={"crop_enabled": True, "crop_w": 600, "crop_h": 360})
    # chainUtils.ts buildChainRequest: a blank clip prompt is left out.
    assert body["clips"] == [{"num_frames": 124}, {"num_frames": 124, "prompt": "turns left"}]
    assert body["crop_output"] == {"width": 600, "height": 360}
    assert "crop_output" not in _body(head={"crop_enabled": True, "crop_w": 0, "crop_h": 360})
    assert "crop_output" not in _body(head={"crop_enabled": False, "crop_w": 600, "crop_h": 360})


# -------------------------------------------------------- 2. the start video ---


@pytest.mark.parametrize("context, overlap", [(22, 22), (73, 39)])
def test_2_an_opening_video_sends_the_two_radios_values(tmp_path, context, overlap):
    captured = _send(head={"start_video": _file(tmp_path / "src.mp4"),
                           "context_frames": context, "overlap_pixel_frames": overlap},
                     slots=[{"frames": 90}])
    body = captured["body"]
    assert captured["uploads"] == ["video"]
    # useChainForm.h3.test.ts: {video_id, context_frames}, no
    # opening image; one clip is a body of its own.
    assert body["source_video"] == {"video_id": "vid-1", "context_frames": context}
    assert body["overlap_pixel_frames"] == overlap
    assert body["clips"] == [{"num_frames": 90}]
    assert "latent_anchor" not in body                    # one clip
    GenerateChainRequest.model_validate(body)


# -------------------------------------------------------- 3. the start image ---


def test_3_the_opening_image_rides_on_clip_0_without_a_strength(tmp_path):
    captured = _send(keyframes=[{"image": _png(tmp_path / "start.png")}])
    body = captured["body"]
    assert captured["uploads"] == ["image"]
    # useChainForm.h3.test.ts: frame_idx 0, no strength key.
    assert body["clips"][0] == {"num_frames": 124,
                                "conditioning_images": [{"image_id": "ima-1", "frame_idx": 0}]}
    assert body["clips"][1] == {"num_frames": 124}
    assert "source_video" not in body


# --------------------------------------------------------- 4. the references ---


def test_4_each_clip_sends_its_references_and_a_file_is_uploaded_once(tmp_path):
    a, b = _png(tmp_path / "a.png"), _png(tmp_path / "b.png")
    video, voice = _file(tmp_path / "v.mp4"), _file(tmp_path / "r.wav")
    captured = _send(slots=[{"pictures": [a, b], "videos": [video], "audios": [voice]},
                            {"pictures": [a]}])
    # The same picture on two clips: one upload, one id.
    assert captured["uploads"] == ["image", "image", "video", "audio"]
    clips = captured["body"]["clips"]
    # referenceRules.ts buildReferenceBody: pictures, videos, audios, by card
    # number (ChainedScreen.references.test.tsx for a later clip's own body).
    assert clips[0]["references"] == [
        {"kind": "picture", "id": "ima-1", "slot": 1},
        {"kind": "picture", "id": "ima-2", "slot": 2},
        {"kind": "video", "id": "vid-1", "slot": 1},
        {"kind": "audio", "id": "aud-1", "slot": 1},
    ]
    assert clips[1] == {"num_frames": 124,
                        "references": [{"kind": "picture", "id": "ima-1", "slot": 1}]}
    assert "references" not in captured["body"]           # per clip only


# ------------------------------------------------------- 5. the audio per clip ---


def test_5_the_long_audio_goes_to_every_clip_at_its_start(tmp_path):
    long = _file(tmp_path / "long.wav")
    body = _send(head={"long_audio": long}, slots=[{"frames": f} for f in FRAMES])["body"]
    # h3ChainAudio.test.ts (offset_frames = S_i) and
    # ChainedScreen.h3Audio.test.tsx (no top-level source_audio, the
    # same id on every clip, source_audio last); S_i of [124, 124, 124] is
    # [0, 102, 204] (tests/test_h3_chain_a2v_api.py STARTS).
    assert [c["source_audio"] for c in body["clips"]] == [
        {"audio_id": "aud-1", "strength": 0.5, "offset_frames": s} for s in STARTS]
    assert all(list(c)[-1] == "source_audio" for c in body["clips"])
    assert "source_audio" not in body


@pytest.mark.parametrize("overlap, starts", [(5, [0, 119, 238]), (39, [0, 85, 170])])
def test_5_the_clip_starts_follow_the_overlap_not_the_carried_over_frames(overlap, starts):
    body = _body(head={"long_audio": "long.wav", "context_frames": 73,
                       "overlap_pixel_frames": overlap}, slots=[{}, {}, {}])
    assert [c["source_audio"]["offset_frames"] for c in body["clips"]] == starts


def test_5_a_clips_own_audio_is_used_from_its_start_and_each_clip_has_its_strength(tmp_path):
    long, own = _file(tmp_path / "long.wav"), _file(tmp_path / "own.wav")
    captured = _send(head={"long_audio": long},
                     slots=[{"frames": 124, "strength": 0.3},
                            {"frames": 124, "audio": own, "strength": 0.6},
                            {"frames": 124, "strength": 0.9}])
    # The long audio is uploaded once.
    assert captured["uploads"] == ["audio", "audio"]
    # h3ChainAudio.test.ts (a hand-put audio: offset_frames 0);
    # each clip its own Strength (ChainedScreen.h3Audio.test.tsx
    # sends the per-clip value).
    assert [c["source_audio"] for c in captured["body"]["clips"]] == [
        {"audio_id": "aud-1", "strength": 0.3, "offset_frames": 0},
        {"audio_id": "aud-2", "strength": 0.6, "offset_frames": 0},
        {"audio_id": "aud-1", "strength": 0.9, "offset_frames": 204},
    ]
    # Without a long audio only the clip with its own audio has one.
    clips = _body(slots=[{}, {"audio": own, "strength": 0.6}])["clips"]
    assert "source_audio" not in clips[0]
    assert clips[1]["source_audio"] == {"audio_id": f"audio:{own}", "strength": 0.6,
                                        "offset_frames": 0}


def test_5_an_unreadable_strength_takes_the_served_default(tmp_path):
    clips = _body(slots=[{"audio": str(tmp_path / "a.wav"), "strength": None}, {}])["clips"]
    assert clips[0]["source_audio"]["strength"] == 0.5


# ----------------------------------------- 6. the two "no references" rules ---


def test_6_fl2va_sends_no_references_but_keeps_the_audio(tmp_path):
    a = _png(tmp_path / "a.png")
    voice = _file(tmp_path / "v.wav")
    captured = _send(weights=FL2VA, slots=[{"pictures": [a], "audio": voice}, {"pictures": [a]}])
    # ChainedScreen.references.test.tsx (FL2VA sends no references);
    # A2V works there (ChainedScreen.tsx: "FL2VA included").
    assert captured["uploads"] == ["audio"]
    clips = captured["body"]["clips"]
    assert all("references" not in c for c in clips)
    assert clips[0]["source_audio"]["audio_id"] == "aud-1"


def test_6_a_clip_with_audio_sends_no_references_the_others_do(tmp_path):
    a = _png(tmp_path / "a.png")
    own = _file(tmp_path / "own.wav")
    captured = _send(slots=[{"pictures": [a], "audio": own}, {"pictures": [a]}])
    clips = captured["body"]["clips"]
    # ChainedScreen.h3Audio.test.tsx (a clip's other cards are not sent
    # while its Audio to video is declared).
    assert "references" not in clips[0] and "source_audio" in clips[0]
    assert clips[1]["references"] == [{"kind": "picture", "id": "ima-1", "slot": 1}]
    # A long audio reaches every clip: no clip sends references, none is uploaded.
    captured = _send(head={"long_audio": own}, slots=[{"pictures": [a]}, {"pictures": [a]}])
    assert captured["uploads"] == ["audio"]
    assert all("references" not in c for c in captured["body"]["clips"])


# ------------------------------------------------------- 7. the Latent anchor ---


@pytest.mark.parametrize("served,checked,pi_h3,clips,video",
                         list(itertools.product((True, False), repeat=5)))
def test_7_the_latent_anchor_rides_only_while_it_applies(served, checked, pi_h3, clips, video):
    c = H3 if served else {**H3, "chain": {k: v for k, v in H3["chain"].items()
                                            if k != "latent_anchor"}}
    body = _body(scope={"engine_family": "h3", "constraints": c},
                 head={"anchor_enabled": checked, "start_video": "s.mp4" if video else None},
                 settings={"fast_vae": "4steps" if pi_h3 else "off"},
                 slots=[{}, {}] if clips else [{}])
    # useChainForm.ts' latentAnchor: published, checked and usable (pi-H3 off,
    # 2+ clips; latentAnchor.ts latentAnchorUnavailableReason). A source video
    # is no reason (裁定 120).
    assert ("latent_anchor" in body) == (served and checked and not pi_h3 and clips)


@pytest.mark.parametrize("blank", [None, "", 0, 0.0])
@pytest.mark.parametrize("overlap", h3_chain_math.H3_CHAIN_OVERLAP_CHOICES)
@pytest.mark.parametrize("frames", [[243, 243], [124, 56], [124, 73], [39, 124, 56]])
def test_7_blank_fields_take_the_servers_defaults(frames, overlap, blank):
    # 0 too: Gradio's Number writes 0 into an empty field once it is drawn.
    body = _body(head={"anchor_ramp_end": blank, "anchor_start": blank, "anchor_end": blank,
                       "overlap_pixel_frames": overlap},
                 slots=[{"frames": f} for f in frames])
    # latentAnchor.test.ts / the backend's LATENT_ANCHOR_TABLE.
    assert body["latent_anchor"] == h3_chain_math.resolve_latent_anchor_defaults(
        frames, overlap_frames=overlap)


def test_7_typed_values_are_sent_as_they_are():
    body = _body(head={"anchor_strength": 0.4, "anchor_ramp_end": 74, "anchor_start": 18,
                       "anchor_end": 102, "anchor_cap_contrast": 0, "anchor_cap_color": 150})
    assert body["latent_anchor"] == {"strength": 0.4, "ramp_end_frame": 74,
                                     "anchor_start_frame": 18, "anchor_end_frame": 102,
                                     "cap_contrast_pct": 0, "cap_color_pct": 150}
    # The identity settings too (chainUtils.test.ts).
    zero = _body(head={"anchor_strength": 0.0, "anchor_cap_contrast": 0,
                       "anchor_cap_color": 0})["latent_anchor"]
    assert (zero["strength"], zero["cap_contrast_pct"], zero["cap_color_pct"]) == (0.0, 0, 0)
    form = _form(head={"anchor_end": 102})
    assert latent_anchor_body(form, [124]) is None        # one clip


# ------------------------------------------------ 8. pi-H3, Settings, Negative ---


def test_8_pi_h3_sends_its_choice_instead_of_the_sampling():
    body = _body(settings={"fast_vae": "4steps"})
    assert body["pi_h3"] == "4steps"
    assert not set(SAMPLING_KEYS) & set(body)
    assert "latent_anchor" not in body
    # Sol is not pi-H3: the sampling rides, and so does sol_vae.
    body = _body(settings={"fast_vae": "sol"})
    assert body["sol_vae"] is True and "pi_h3" not in body
    assert {k: body[k] for k in SAMPLING_KEYS} == {"num_inference_steps": 8,
                                                  "shift_video": 12.0, "shift_audio": 3.0}


def test_8_the_settings_keys_ride_only_off_their_defaults():
    assert not {"vram16_mode", "spark_h3", "keep_reference_latents", "keep_text_conditioning",
                "te_combined_read", "attention_backend", "sol_vae"} & set(_body())
    body = _body(settings={"vram16_mode": False, "spark_h3": True,
                           "spark_h3_ratio_percent": 13, "spark_h3_full_steps": 1,
                           "keep_reference_latents": True, "keep_text_conditioning": True,
                           "te_combined_read": True, "attention_backend": "sdpa"})
    assert body["vram16_mode"] is False
    assert (body["spark_h3"], body["spark_h3_topk_ratio"], body["spark_h3_full_steps"]) == (
        True, 0.13, 1)
    assert body["keep_reference_latents"] is body["keep_text_conditioning"] \
        is body["te_combined_read"] is True
    assert body["attention_backend"] == "sdpa"


def test_8_the_negative_fields_ride_only_with_nag_on():
    assert not set(NAG_KEYS) & set(_body())
    body = _body(nag={"nag_enabled": True, "negative_prompt": "blurry", "vsf_scale": 2.0})
    # nagSettings.ts nagRequestFields: all seven while on.
    assert {k: body[k] for k in NAG_KEYS} == {
        "negative_prompt": "blurry", "nag_enabled": True, "nag_scale": 11.0, "nag_tau": 2.5,
        "nag_alpha": 0.25, "neg_method": "vsf", "vsf_scale": 2.0}
    assert negative_prompt_fields({**NAG, "nag_enabled": False}) == {}


# ------------------------------------------- 9. the Settings keys do not drift ---


@pytest.mark.parametrize("settings", [
    {},
    {"vram16_mode": False, "fast_vae": "4steps"},
    {"fast_vae": "sol", "spark_h3": True, "spark_h3_ratio_percent": 7, "spark_h3_full_steps": 3},
    {"attention_backend": "sdpa", "block_swap_prefetch": False, "keep_resident": True,
     "fused_gguf_dequant_kernel": False, "vae_mode": "prune_vaed",
     "keep_resident_embeddings": True, "embed_mp4_metadata": False},
    {"keep_reference_latents": True, "keep_text_conditioning": True, "te_combined_read": True,
     "fast_vae": "v15_2steps"},
])
def test_9_the_settings_and_sampling_keys_are_build_generate_payloads(settings):
    s = {**SETTINGS, **settings}
    ours = {**h3_sampling_fields(H3, s, 8, 12.0, 3.0), **generation_settings_fields(H3, s)}
    # The way ui.py's dispatch() hands the same values to build_generate_payload.
    pi_h3 = s["fast_vae"] if s["fast_vae"] not in ("off", "sol") else "off"
    gp = build_generate_payload(
        prompt="p", negative_prompt="", width=640, height=384, crop_output=None,
        num_frames=124, frame_rate=24, seed=1, conditioning_images=[], constraints=H3,
        num_inference_steps=8, shift_video=12.0, shift_audio=3.0,
        attention_backend=s["attention_backend"], block_swap_prefetch=s["block_swap_prefetch"],
        keep_resident=s["keep_resident"], fused_gguf_dequant_kernel=s["fused_gguf_dequant_kernel"],
        vae_mode=s["vae_mode"], keep_resident_embeddings=bool(s["keep_resident_embeddings"]),
        embed_mp4_metadata=bool(s["embed_mp4_metadata"]), vram16_mode=bool(s["vram16_mode"]),
        pi_h3=pi_h3, sol_vae=s["fast_vae"] == "sol", spark_h3=bool(s["spark_h3"]),
        spark_h3_ratio_percent=s["spark_h3_ratio_percent"],
        spark_h3_full_steps=s["spark_h3_full_steps"],
        keep_reference_latents=s["keep_reference_latents"],
        keep_text_conditioning=s["keep_text_conditioning"],
        te_combined_read=s["te_combined_read"])
    base = {"prompt", "negative_prompt", "width", "height", "crop_output", "num_frames",
            "frame_rate", "guidance_scale", "seed", "pipeline", "conditioning_images"}
    theirs = {k: v for k, v in gp.items() if k not in base}
    assert ours == theirs
    assert list(ours) == list(theirs)


# --------------------------------------------------------- 10. the prechecks ---


@pytest.mark.parametrize("case", ["empty_prompt", "nag_without_text", "unknown_lora"])
def test_10_the_prechecks_send_and_upload_nothing(tmp_path, case):
    kw = {"head": {"long_audio": str(tmp_path / "l.wav")},
          "keyframes": [{"image": _png(tmp_path / "s.png")}],
          "slots": [{"pictures": [_png(tmp_path / "a.png")]}, {}]}
    if case == "empty_prompt":
        kw["head"]["prompt"] = "   "
        expected = LABELS["en"]["msg_prompt_required"]
    elif case == "nag_without_text":
        kw["nag"] = {"nag_enabled": True, "negative_prompt": "  "}
        expected = LABELS["en"]["nag_msg_negative_required"]
    else:
        kw["head"]["prompt"] = "a cat <lora:nope:1.0>"
        expected = LABELS["en"]["lora_msg_unknown"].format(names="nope")
    captured: dict = {}
    with pytest.warns(UserWarning):
        out = _run(_capture_api(captured), _values(**kw))
    assert out == [(expected, "", None)]
    assert "uploads" not in captured and "body" not in captured


def test_10_a_known_lora_tag_is_taken_out_of_the_prompt():
    captured = _send(head={"prompt": "a cat <lora:style-a:0.8>"})
    assert captured["body"]["prompt"] == "a cat"
    assert captured["body"]["loras"] == [{"name": "style-a", "strength": 0.8}]
    # A tag-free prompt reads no LoRA list.
    assert "lora_reads" not in _send()


# ------------------------------------------------ 11. accepted by the server ---


def _h3_scope(client) -> dict:
    listing = client.get("/api/v1/models").json()
    entry = next(b for b in listing["base_models"] if b["id"] == "MiniMaxH3")
    return {"engine_family": entry["engine_family"],
            "constraints": normalize_constraints(entry["constraints"])}


def _accepted(client, **kw):
    api = ApiClient(_BASE, client=client)
    out = _run(api, _values(scope=_h3_scope(client), **kw))
    assert out[-1][0].startswith("Completed"), out[-1]
    job_id = next(job for _msg, job, _v in reversed(out) if job)
    return api, job_id, _metadata(client, job_id)


def test_11_the_server_takes_the_t2v_chain(three_family_client):
    _activate(three_family_client, "MiniMaxH3")
    _api, _job, meta = _accepted(three_family_client, slots=[{"frames": 22}, {"frames": 39}])
    request = meta["request"]
    assert [c["num_frames"] for c in request["clips"]] == [22, 39]
    # The anchor on the defaults of [22, 39]: ramp 23, the whole of clip 1.
    assert request["latent_anchor"] == h3_chain_math.resolve_latent_anchor_defaults([22, 39])


def test_11_the_server_takes_the_opening_video_and_joins_it(three_family_client, tmp_path):
    _need_ffmpeg()
    _activate(three_family_client, "MiniMaxH3")
    src = _make_mp4(tmp_path / "src.mp4", audio="sine", seconds=3.0)
    api, job_id, meta = _accepted(three_family_client, head={"start_video": str(src)},
                                  slots=[{"frames": 56}, {"frames": 39}])
    assert meta["request"]["source_video"]["context_frames"] == 22
    assert meta["v2v"]["context_frames"] == 22
    out = list(make_join_handler(api)(job_id, True, 300, "en"))
    assert out[-1][0].startswith("Joined version created"), out[-1]
    assert out[-1][1]


def test_11_the_server_takes_the_two_radios_last_choices(three_family_client, tmp_path):
    _need_ffmpeg()
    _activate(three_family_client, "MiniMaxH3")
    src = _make_mp4(tmp_path / "src.mp4", audio="sine", seconds=4.0)
    _api, _job, meta = _accepted(
        three_family_client,
        head={"start_video": str(src), "context_frames": 73, "overlap_pixel_frames": 39},
        slots=[{"frames": 90}, {"frames": 56}])
    assert meta["request"]["overlap_pixel_frames"] == 39
    assert meta["request"]["source_video"]["context_frames"] == 73
    assert meta["v2v"]["context_frames"] == 73
    # The anchor on the defaults of [90, 56] with 39 overlapping: no ramp.
    assert meta["request"]["latent_anchor"]["ramp_end_frame"] == 40


def test_11_the_server_takes_the_anchor_frame_fields_at_0(three_family_client, tmp_path):
    """台帳 1-318's second chain: an opening video, two 56-frame clips and the
    three frame fields at 0, the way the drawn screen shows them."""
    _need_ffmpeg()
    _activate(three_family_client, "MiniMaxH3")
    src = _make_mp4(tmp_path / "src.mp4", audio="sine", seconds=3.0)
    _api, _job, meta = _accepted(three_family_client,
                                 head={"start_video": str(src), "anchor_ramp_end": 0,
                                       "anchor_start": 0, "anchor_end": 0},
                                 slots=[{"frames": 56}, {"frames": 56}])
    # The anchor on the defaults of [56, 56]: ramp 34, the whole of clip 1.
    assert meta["request"]["latent_anchor"] == h3_chain_math.resolve_latent_anchor_defaults(
        [56, 56])


def test_11_the_server_takes_the_opening_image(three_family_client, tmp_path):
    _activate(three_family_client, "MiniMaxH3")
    _api, _job, meta = _accepted(three_family_client,
                                 keyframes=[{"image": _png(tmp_path / "start.png")}],
                                 slots=[{"frames": 22}, {"frames": 39}])
    (image,) = meta["request"]["clips"][0]["conditioning_images"]
    assert image["frame_idx"] == 0 and image["image_id"]


def test_11_the_server_takes_the_references(three_family_client, tmp_path):
    _need_ffmpeg()
    _activate(three_family_client, "MiniMaxH3")
    a, b = _png(tmp_path / "a.png"), _png(tmp_path / "b.png")
    voice = str(_wav(tmp_path / "ref.wav", 3.0))
    _api, _job, meta = _accepted(three_family_client,
                                 slots=[{"frames": 22, "pictures": [a]},
                                        {"frames": 39, "pictures": [a, b], "audios": [voice]}])
    first, second = meta["request"]["clips"]
    assert [(r["kind"], r["slot"]) for r in first["references"]] == [("picture", 1)]
    assert [(r["kind"], r["slot"]) for r in second["references"]] == [
        ("picture", 1), ("picture", 2), ("audio", 1)]
    assert first["references"][0]["id"] == second["references"][0]["id"]


def test_11_the_server_takes_each_clips_audio(three_family_client, tmp_path):
    _activate(three_family_client, "MiniMaxH3")
    long = str(_wav(tmp_path / "long.wav", 15.0))
    own = str(_wav(tmp_path / "own.wav", 6.0))
    _api, _job, meta = _accepted(
        three_family_client, head={"long_audio": long},
        slots=[{"frames": FRAMES[0], "strength": 0.5},
               {"frames": FRAMES[1], "audio": own, "strength": 0.75},
               {"frames": FRAMES[2], "strength": 1.0}])
    blocks = meta["a2v"]["clips"]
    assert [b["offset_frames"] for b in blocks] == [0, 0, STARTS[2]]
    assert [b["strength"] for b in blocks] == [0.5, 0.75, 1.0]
    ids = [b["source_audio_id"] for b in blocks]
    assert ids[0] == ids[2] != ids[1]


# --------------------------------------------------------- 12. LTX refuses it ---


def test_12_ltx_refuses_the_h3_chain(three_family_client):
    """A page still holding the H3 scope while the server is on LTX 2.3: 422,
    no job."""
    api = ApiClient(_BASE, client=three_family_client)
    before = len(three_family_client.get("/api/v1/jobs").json())
    out = _run(api, _values())
    assert out[-1][1] == ""
    assert "FEATURE_UNSUPPORTED" in out[-1][0] or "VALIDATION" in out[-1][0], out[-1][0]
    assert len(three_family_client.get("/api/v1/jobs").json()) == before


# ---------------------------------------------------- 13. the tab's structure ---


def _components_under(block) -> list:
    out = []
    for child in getattr(block, "children", []) or []:
        out.append(child)
        out.extend(_components_under(child))
    return out


def _dep(demo, name):
    (dep,) = [d for d in demo.fns.values() if getattr(d.fn, "__name__", "") == name]
    return dep


def _live(demo, *outputs):
    """The one live wiring (``always_last``, its progress hidden) that writes
    ``outputs`` -- one wiring may write other lines too
    (``generation_shared.wire_together``) -- and a call that takes its values by
    component (as built when left out) and answers with the updates of
    ``outputs`` alone."""
    (dep,) = [d for d in demo.fns.values()
              if d.trigger_mode == "always_last" and d.show_progress == "hidden"
              and set(outputs) <= set(d.outputs)]

    def call(values: dict):
        assert set(values) <= set(dep.inputs)
        sent = dep.fn(*(values.get(c, c.value) for c in dep.inputs))
        updates = dict(zip(dep.outputs, sent))
        return updates[outputs[0]] if len(outputs) == 1 else [updates[c] for c in outputs]

    return dep, call


def _lang_state(demo):
    """The State the language dropdown is copied to."""
    lang = next(c for c, key, _attr in demo.label_registry if key == "lbl_lang")
    (copy,) = [d for d in demo.fns.values() if (lang._id, "change") in d.targets]
    (state,) = copy.outputs
    assert isinstance(state, gr.State)
    return state


def _generate_lines(demo) -> list:
    """The three lines under the Generate button: MiniMax H3's comfort guide,
    LTX's, and the Reference notices."""
    button = next(c for c, key, _attr in demo.label_registry if key == "btn_generate")
    lines = button.parent.children[1:4]
    assert all(isinstance(c, gr.Markdown) and c.visible is False for c in lines)
    return lines


def _image_states(demo, images) -> list:
    """The States ``generation_shared.image_states`` copies ``images`` to."""
    (copy,) = [d for d in demo.fns.values() if list(d.inputs) == images]
    assert sorted(copy.targets) == sorted((c._id, "change") for c in images)
    assert copy.preprocess is False
    return list(copy.outputs)


def test_13_the_tab_is_hidden_until_the_chain_key_and_shapes_itself_from_it():
    demo = build_ui(_BASE, api_key=None)
    c = demo.h3_chain
    assert c.tab.visible == "hidden"
    assert c.anchor_accordion.visible is False and c.join_group.visible is False
    assert [s["enabled"].value for s in c.slots] == [True, True] + [False] * 22
    assert [g.visible for g in c.slot_groups] == [True] + [False] * 22
    assert [s["frames"].value for s in c.slots] == [124] * CHAIN_MAX_CLIPS
    assert (c.fields["width"].value, c.fields["height"].value) == (1280, 704)

    tab, width, height, overlap, context, *rest = c.fns["on_scope"](H3_SCOPE)
    strengths, (accordion, strength, cap_contrast, cap_color) = rest[:24], rest[24:]
    # Two radios of the served frame counts, each with its seconds; the
    # built choices hold the same values, so 22 is valid before H3 loads.
    assert overlap == {"__type__": "update", "value": 22, "choices": [
        ("5 frames (0.21s)", 5), ("22 frames (0.92s)", 22), ("39 frames (1.63s)", 39)]}
    assert context == {"__type__": "update", "value": 22, "choices": [
        ("22 frames (0.92s)", 22), ("39 frames (1.63s)", 39), ("56 frames (2.33s)", 56),
        ("73 frames (3.04s)", 73)]}
    for update, name in ((overlap, "overlap_pixel_frames"), (context, "context_frames")):
        radio = c.fields[name]
        assert isinstance(radio, gr.Radio) and radio.value == 22
        assert [v for _label, v in radio.choices] == [v for _label, v in update["choices"]]
    assert c.fns["on_scope"](H3_SCOPE, "ja")[3]["choices"][1] == ("22フレーム（0.92秒）", 22)
    assert list(_dep(demo, "h3_chain_on_scope").outputs)[3:5] == [
        c.fields["overlap_pixel_frames"], c.fields["context_frames"]]
    assert _dep(demo, "h3_chain_on_scope").inputs[1] is _lang_state(demo)
    assert tab["visible"] is True
    assert width["step"] == height["step"] == 32
    assert all(u == {"__type__": "update", "minimum": 0.0, "maximum": 1.0, "step": 0.05,
                     "value": 0.5} for u in strengths)
    assert accordion["visible"] is True
    assert (strength["minimum"], strength["maximum"], strength["value"]) == (0.0, 1.0, 1.0)
    assert (cap_contrast["maximum"], cap_contrast["value"]) == (100, 20)
    assert (cap_color["maximum"], cap_color["value"]) == (200, 100)
    # LTX: the tab hides, nothing else is written.
    ltx = c.fns["on_scope"](LTX_SCOPE)
    assert ltx[0] == {"__type__": "update", "visible": False}
    assert all(u == {"__type__": "update"} for u in ltx[1:])
    assert len(ltx) == len(c.fns["on_scope"](H3_SCOPE)) == 1 + 4 + 24 + 4


def test_13_the_generate_wiring_takes_the_values_by_the_name_constants():
    demo = build_ui(_BASE, api_key=None)
    c = demo.h3_chain
    dep = _dep(demo, "h3_chain_generate")
    ins = list(dep.inputs)
    n_own = (len(H3_CHAIN_HEAD_FIELDS) - 1 + len(H3_CHAIN_SLOT_FIELDS) * CHAIN_MAX_CLIPS
             + len(CKF_FIELDS_H3) * CKF_ROWS)
    assert len(ins) == 1 + n_own + TAIL_LENGTH == 315
    en = LABELS["en"]
    assert ins[0].label == en["lbl_prompt"]
    assert ins[1:1 + n_own] == c.own_inputs()
    assert ins[1:len(H3_CHAIN_HEAD_FIELDS)] == [c.fields[k] for k in H3_CHAIN_HEAD_FIELDS[1:]]
    tail = ins[1 + n_own:]
    assert [getattr(x, "label", None) for x in tail[:len(NAG_FIELDS)]] == [
        en["lbl_negative"], en["nag_enable"], en["nag_lbl_scale"], en["nag_lbl_tau"],
        en["nag_lbl_alpha"], en["nag_lbl_method"], en["vsf_lbl_scale"]]
    assert all(isinstance(x, gr.State) for x in tail[7:10])
    assert [x.label for x in tail[10:12]] == [en["lbl_poll"], en["lbl_timeout"]]
    assert [x.label for x in tail[12:]] == [
        en["accel_lbl_attention"], en["accel_lbl_prefetch"], en["accel_lbl_keep_resident"],
        en["accel_lbl_fused_dequant"], en["accel_lbl_vae"],
        en["accel_lbl_keep_resident_embeddings"], en["output_lbl_embed_mp4_metadata"],
        en["accel_lbl_vram16"], en["accel_lbl_pi_h3"], en["accel_lbl_spark_h3"],
        en["accel_lbl_spark_h3_ratio"], en["accel_lbl_spark_h3_full_steps"],
        en["accel_lbl_keep_reference_latents"], en["accel_lbl_keep_text_conditioning"],
        en["accel_lbl_te_combined_read"],
        # The three Dynamic Prompts checkboxes (stage 6).
        en["dp_lbl_enabled"], en["dp_lbl_link_seed"], en["dp_lbl_write_template"]]
    assert list(dep.outputs) == [c.progress, c.job, c.video]
    # The button greys out, runs, comes back (the LTX tab's three steps).
    start = next(d for d in demo.fns.values()
                 if any(t[0] == c.generate_btn._id and t[1] == "click" for t in d.targets))
    assert next(d for d in demo.fns.values() if d.trigger_after == start._id) is dep
    join = next(d for d in demo.fns.values()
                if any(t[0] == c.join_btn._id for t in d.targets))
    assert list(join.inputs)[:3] == [c.job, c.join_chk, c.join_crossfade]


COMFORT_CFG = {"limits": {"max_num_frames": 481, "comfort_budgets": {"h3": {
    "spatial_factor": 32, "temporal_factor": 8, "rows": [], "single_rows_budget": 219516}}}}


def test_13_one_summary_wiring_hidden_and_always_last():
    demo = build_ui(_BASE, api_key=None)
    c = demo.h3_chain
    gen = _dep(demo, "h3_chain_generate")
    lines = [c.rule_md, c.guide_md, c.tags_md, c.notice_md, c.anchor_note_md]
    dep, call = _live(demo, *lines)
    # The generate wiring's values (each keyframe image as its State; the
    # language is one of them), then the config.
    images = [row["image"] for row in c.keyframes.rows]
    copies = dict(zip(images, _image_states(demo, images)))
    *values, config = dep.inputs
    assert values == [copies.get(x, x) for x in gen.inputs]
    assert isinstance(config, gr.State) and config.value == {}
    assert _lang_state(demo) in values
    # The Join panel rides along (it follows the opening video).
    assert list(dep.outputs) == [*lines, c.join_group]
    assert dep.targets[0] == (c.fields["width"]._id, "change")
    assert {(x._id, "change") for x in (c.fields["overlap_pixel_frames"],
                                        c.fields["context_frames"], c.fields["start_video"],
                                        *copies.values(), config, _lang_state(demo))} \
        <= set(dep.targets)
    assert all(event == "change" for _id, event in dep.targets)
    assert len(dep.targets) == 6 + 24 * 6 + 24 * 2 + 5
    # Each value reaches its own line.
    kw = {"head": {"width": 1920, "height": 1088}, "keyframes": [{"image": "s.png"}],
          "slots": [{"frames": 379}, {"frames": 362, "pictures": ["C:/x/cat.png"]}],
          "lang": "ja"}
    form = _form(**kw)
    sent = {**dict(zip(values, _values(**kw))), config: COMFORT_CFG}
    assert call(sent) == list(chain_summary(form, plan_h3_chain(form), COMFORT_CFG, "ja"))
    _live_too, join = _live(demo, c.join_group)
    assert join({c.fields["start_video"]: "v.mp4"})["visible"] is True
    assert join({})["visible"] is False


def test_13_the_settings_rows_do_not_trigger_the_summary_wiring():
    """The three Settings rows ride the chain's generate wiring, and its
    summary wiring reads them (it takes the generate wiring's values), but none
    of them triggers the summary: the comfort guide does not depend on them --
    the intent test_gradio_h3_scope's rows test kept for the Generate tab's
    comfort and relabel wirings, kept here on the chain tab's side."""
    demo = build_ui(_BASE, api_key=None)
    en = LABELS["en"]
    dep, _call = _live(demo, demo.h3_chain.rule_md)
    triggers = {block_id for block_id, _event in dep.targets}
    for key in ("accel_lbl_keep_reference_latents", "accel_lbl_keep_text_conditioning",
                "accel_lbl_te_combined_read"):
        box = next(c for c in demo.blocks.values()
                   if isinstance(c, gr.Checkbox) and c.label == en[key])
        assert box in list(dep.inputs), key
        assert box._id not in triggers, key


def test_13_every_scope_wiring_of_the_tab_hides_its_progress_and_no_load_is_added():
    demo = build_ui(_BASE, api_key=None)
    steps = demo.h3_chain.sampling.steps
    scope_state = list(_dep(demo, "h3_chain_on_scope").inputs)[0]
    # together: the live lines (generation_shared.wire_together).
    tab_fns = {"h3_chain_on_scope", "together", "sampling_row_updates"}

    def on_this_tab(d) -> bool:
        # sampling_row_updates also wires the H3 Edit tab's own sampling row
        # (tests/test_gradio_h3_edit.py), together the Generate tab's lines;
        # keep this tab's (its steps slider, its rule line).
        return (getattr(d.fn, "__name__", "") == "h3_chain_on_scope"
                or list(d.outputs)[0] in (steps, demo.h3_chain.rule_md))

    wired = [d for d in demo.fns.values()
             if getattr(d.fn, "__name__", "") in tab_fns
             and any(t[0] == scope_state._id for t in d.targets) and on_this_tab(d)]
    assert sorted(d.fn.__name__ for d in wired) == sorted(tab_fns)
    assert all(d.show_progress == "hidden" for d in wired)
    # The pi-H3 radio's lock wiring too.
    assert len([d for d in demo.fns.values()
                if getattr(d.fn, "__name__", "") == "sampling_row_updates"
                and on_this_tab(d)]) == 2
    # ui.py's four page-load events, no more (VERIFICATION_LOG §35).
    assert sum(1 for d in demo.fns.values() if any(t[1] == "load" for t in d.targets)) == 4


def test_13_the_plus_and_minus_buttons_and_the_small_wirings():
    demo = build_ui(_BASE, api_key=None)
    c = demo.h3_chain
    out = c.fns["step_plus"](CHAIN_MIN_OPEN)
    assert out[0] == 3
    groups, uses = out[1:24], out[24:47]
    assert [g["visible"] for g in groups] == [True, True] + [False] * 21
    assert uses[1] == {"__type__": "update", "value": True}     # slot 3 newly shown, used
    assert out[-1] == {"__type__": "update", "value": "3/24"}
    out = c.fns["step_minus"](3)
    assert out[0] == 2 and out[24 + 1] == {"__type__": "update", "value": False}
    assert c.fns["on_start_video"]("x.mp4") == {"__type__": "update", "visible": True}
    assert c.fns["on_start_video"](None) == {"__type__": "update", "visible": False}
    assert c.fns["on_crop"](True) == {"__type__": "update", "visible": True}


def test_13_the_lines_under_the_controls(tmp_path):
    cfg = COMFORT_CFG

    def lines(**kw):
        form = _form(**kw)
        return chain_summary(form, plan_h3_chain(form), cfg, kw.get("lang", "en"))

    big = {"head": {"width": 1920, "height": 1088}, "keyframes": [{"image": "s.png"}]}
    rule, guide, tags, notice, note = lines(
        **big, slots=[{"frames": 379}, {"frames": 362, "pictures": ["C:/x/cat.png"]}])
    assert rule == ("Width and height: multiples of 32. Each clip: 17n+5 frames. "
                    "Clip 1: 22–481 (from 39 with a start source video); later clips: 39–481. "
                    "Overlaps the neighbouring clip by 22 frames (0.92s). "
                    "A start source video is continued from its last 22 frames (0.92s).")
    # The two radios' values, each in its place; a half of 0.01 s rounds up.
    rule = lines(head={"overlap_pixel_frames": 39, "context_frames": 73}, lang="ja")[0]
    assert rule == ("幅と高さは 32 の倍数。各クリップは 17n+5 フレーム。"
                    "1 本目は 39〜481（冒頭動画があるなら 90〜）、2 本目以降は 56〜481。"
                    "隣のクリップと 39フレーム（1.63秒）重なります。"
                    "冒頭動画があるときは、その末尾の 73フレーム（3.04秒）を引き継ぎます。")
    # Single's marker per clip (ChainedScreen.tsx clipSequenceInputs; the
    # numbers are test_gradio_h3_single's panel markers at 1920x1088): clip 1
    # with the opening image 345, clip 2 with its sent picture 345 (362 bare).
    assert guide == ("Clip 1 — comfort-limit guide: 345 frames\n\n"
                     "Clip 2 — comfort-limit guide: 345 frames\n\n"
                     "Past the guide: clip 1, 2 — **Beyond this point generation is "
                     "expected to fail (out of VRAM).**")
    assert tags == "Clip 2: `<Picture 1>` cat.png"
    assert notice == "" and note == ""
    # FL2VA sends no picture: clip 2's guide is the bare 362; the tag line stays.
    _r, guide, tags, _n, _a = lines(
        **big, weights=FL2VA,
        slots=[{"frames": 345}, {"frames": 362, "pictures": ["C:/x/cat.png"]}])
    assert guide == ("Clip 1 — comfort-limit guide: 345 frames\n\n"
                     "Clip 2 — comfort-limit guide: 362 frames")
    assert tags == "Clip 2: `<Picture 1>` cat.png"
    # One clip: the anchor's reason; FL2VA with references: the notice.
    _r, _g, _t, notice, note = lines(slots=[{"pictures": ["C:/x/cat.png"]}], weights=FL2VA)
    assert note == LABELS["en"]["h3c_anchor_note_single"]
    assert notice == LABELS["en"]["ref_notice_fl2va"]
    _r, _g, _t, _n, note = lines(settings={"fast_vae": "4steps"}, slots=[{}], lang="ja")
    assert note == LABELS["ja"]["h3c_anchor_note_pi_h3"]
    # LTX: nothing.
    assert lines(scope=LTX_SCOPE) == ("", "", "", "", "")
    # No rows line: no guide.
    form = _form()
    assert chain_summary(form, plan_h3_chain(form), {}, "en")[1] == ""


def test_13_the_rule_line_gives_the_shortest_clips_the_server_accepts():
    def least(index, **kw):
        """The shortest clip ``index`` next to a 481-frame one."""
        for frames in range(5, 482, 17):
            clips = [481, 481]
            clips[index] = frames
            try:
                h3_chain_math.compute_h3_chain_layout(clips, **kw)
            except ValueError:
                continue
            return frames

    for overlap, context in itertools.product(h3_chain_math.H3_CHAIN_OVERLAP_CHOICES,
                                              h3_chain_math.H3_CHAIN_CONTEXT_CHOICES):
        form = _form(head={"overlap_pixel_frames": overlap, "context_frames": context})
        rule = chain_summary(form, plan_h3_chain(form), {}, "en")[0]
        first = least(0, overlap_frames=overlap)
        first_video = least(0, overlap_frames=overlap, source_video=True,
                            source_context_frames=context)
        later = least(1, overlap_frames=overlap)
        assert (f"Clip 1: {first}–481 (from {first_video} with a start source video); "
                f"later clips: {later}–481.") in rule, (overlap, context)


# ------------------------------------------------------ 14. language switch ---


_NEW_KEYS = (
    "tab_h3_chain", "h3c_rule_line", "h3c_frames_secs", "h3c_lbl_overlap", "h3c_lbl_context",
    "h3c_lbl_width", "h3c_lbl_height",
    "h3c_lbl_start_video", "h3c_cap_start", "h3c_lbl_long_audio",
    "h3c_cap_audio", "h3c_anchor_accordion", "h3c_anchor_enable", "h3c_anchor_info_enable",
    "h3c_anchor_note_pi_h3", "h3c_anchor_note_single", "h3c_anchor_lbl_strength",
    "h3c_anchor_info_strength", "h3c_anchor_lbl_ramp", "h3c_anchor_info_ramp",
    "h3c_anchor_lbl_start", "h3c_anchor_info_start", "h3c_anchor_lbl_end",
    "h3c_anchor_info_end", "h3c_anchor_lbl_cap_contrast", "h3c_anchor_info_cap_contrast",
    "h3c_anchor_lbl_cap_color", "h3c_anchor_info_cap_color", "h3c_cap_tags",
    "h3c_lbl_frames", "h3c_lbl_clip_audio", "h3c_comfort_line", "h3c_comfort_over",
    # The keyframe images, on both chain tabs.
    "ckf_accordion", "ckf_lbl_clip", "ckf_note", "ckf_msg_clip_unused",
)


def test_14_the_language_switch_keeps_its_arity_and_the_new_keys_exist():
    demo = build_ui(_BASE, api_key=None)
    updates = demo.switch_language("ja", {}, None)
    assert len(updates) == len(demo.label_registry) + 2 == len(demo.lang_switch_outputs)
    for key in _NEW_KEYS:
        assert LABELS["en"].get(key) and LABELS["ja"].get(key), key
    idx = next(i for i, (comp, key, attr) in enumerate(demo.label_registry)
               if comp is demo.h3_chain.tab)
    assert updates[idx]["label"] == "クリップ連結（MiniMax H3）"
    # The Latent anchor's words are the panel's (strings.ts chained.latentAnchor).
    assert LABELS["en"]["h3c_anchor_note_pi_h3"] == "Not available while pi-H3 is on."
    assert LABELS["ja"]["h3c_anchor_note_single"] == "クリップが 1 つのときは使えません。"


def test_14_the_language_switch_relabels_the_frame_radios_and_keeps_their_values():
    demo = build_ui(_BASE, api_key=None)
    fields = demo.h3_chain.fields
    at = {name: next(i for i, (comp, _key, _attr) in enumerate(demo.label_registry)
                     if comp is fields[name])
          for name in ("overlap_pixel_frames", "context_frames")}
    h3 = demo.switch_language("ja", {}, H3_SCOPE)
    assert h3[at["overlap_pixel_frames"]] == {
        "__type__": "update", "label": "クリップ間の重なり", "choices": [
            ("5フレーム（0.21秒）", 5), ("22フレーム（0.92秒）", 22), ("39フレーム（1.63秒）", 39)]}
    assert h3[at["context_frames"]] == {
        "__type__": "update", "label": "引き継ぎフレーム数", "choices": [
            ("22フレーム（0.92秒）", 22), ("39フレーム（1.63秒）", 39),
            ("56フレーム（2.33秒）", 56), ("73フレーム（3.04秒）", 73)]}
    # LTX serves no choices: the labels alone.
    ltx = demo.switch_language("ja", {}, LTX_SCOPE)
    assert ltx[at["overlap_pixel_frames"]] == {"__type__": "update", "label": "クリップ間の重なり"}
    assert ltx[at["context_frames"]] == {"__type__": "update", "label": "引き継ぎフレーム数"}


# ---------------------------------------------- 15. the LTX Clip Chain is as it was ---


#: The LTX Clip Chain tab's components, (type, English label) in tree order,
#: taken from the build before the H3 chain tab existed (dev d0c8c8b2), with
#: the A2V panel, the end source and the reference video of 台帳 1-316 の A
#: の段 5b (:data:`_LTX_5B`) after the V2V panel.
_LTX_HEAD = [
    ("Row", None), ("Column", None), ("Form", None), ("Radio", "Generation mode"),
    ("Markdown", None), ("Group", None),
    ("File", "Source video (mp4/mov/webm/mkv, max 200 MB)"), ("Form", None),
    ("Slider", "Context frames (source tail to continue from, 8n+1)"), ("Markdown", None),
    ("Markdown", None), ("Form", None),
    ("Checkbox", "Also create a version joined to the source video (crossfade the audio seam)"),
    ("Dropdown", "Audio crossfade length at the join (ms)"), ("Markdown", None),
]
_LTX_5B = [
    ("Group", None), ("File", "Source audio (wav/mp3/m4a/aac/flac/ogg, max 200 MB)"),
    ("Markdown", None),
    ("Accordion", "End source"), ("File", "End source (video or image)"), ("Form", None),
    ("Slider", "Material hold strength"), ("Markdown", None), ("Markdown", None),
    ("Accordion", "Reference-video control (IC-LoRA)"), ("Form", None),
    ("Dropdown", "Control adapter"), ("Slider", "Adapter strength"),
    ("Slider", "Control adherence"), ("Slider", "Reference strength"),
    ("File", "Reference video (mp4/mov/webm/mkv, max 200 MB)"), ("Markdown", None),
    ("Markdown", None),
]
_LTX_SHARED = [
    ("Form", None),
    ("Radio", "Quality mode"), ("Dropdown", "Preset"), ("Markdown", None), ("Row", None),
    ("Form", None), ("Number", "Width (multiple of 64)"), ("Number", "Height (multiple of 64)"),
    ("Form", None), ("Checkbox", "Crop output"), ("Row", None), ("Form", None),
    ("Number", "Crop width (min 32)"), ("Number", "Crop height (min 32)"), ("Row", None),
    ("Form", None), ("Number", "Frame rate"), ("Slider", "Steps"), ("Slider", "CFG scale"),
    ("Markdown", None), ("Form", None), ("Number", "Seed (-1 = random)"), ("Row", None),
    ("Form", None), ("Slider", "Transition frames (overlap between clips, 1-8)"),
    ("Slider", "Transition strength"), ("Markdown", None), ("Form", None),
    ("Checkbox", "Chunked upsample mode (for VRAM 16GB)"),
    ("Dropdown", "Stage-2 (upscale pass) clip length"), ("State", None),
]
#: The keyframe images' accordion (gradio_ui/chain_keyframes.py), then the
#: clip list's own head.
_LTX_KEYFRAMES = [
    ("Accordion", "Keyframe images (the start image goes here too)"),
    *[("Row", None), ("Form", None), ("Dropdown", "Clip"), ("Image", "Keyframe image"),
      ("Form", None), ("Number", "Frame position"), ("Slider", "Strength")] * CKF_ROWS,
    ("State", None), ("Row", None), ("Button", None), ("Button", None), ("Markdown", None),
    ("Markdown", None), ("Markdown", None),
    ("State", None), ("Markdown", None), ("Markdown", None),
]
_LTX_TAIL = [
    ("Row", None), ("Button", None), ("Button", None), ("Markdown", None), ("Markdown", None),
    ("Column", None), ("Button", None), ("Form", None), ("Textbox", "Progress"),
    ("Textbox", "Job ID"), ("Video", "Result"), ("Group", None), ("Button", None),
    ("Textbox", ""), ("Video", "Joined result (source + continuation)"),
]
#: Batch i2v-long's accordion (台帳 1-316 の A の段 6b), full width under the
#: tab's two columns.
_LTX_BATCH_I2V_LONG = [
    ("Accordion", "Batch i2v-long (one chain per image)"), ("Markdown", None), ("Row", None),
    ("Form", None), ("Textbox", "Image folder"), ("Textbox", "Output folder"), ("Row", None),
    ("Button", None), ("Button", None), ("Button", None), ("Markdown", None), ("Markdown", None),
    ("Dataframe", None), ("State", None), ("Timer", None),
]


def _ltx_slot(n: int) -> list:
    return [("Group", None), ("Form", None), ("Checkbox", f"Clip {n}"),
            ("Textbox", "Clip prompt"), ("Number", "Frames (8n+1)")]


def test_15_the_ltx_clip_chain_tab_and_its_wiring_are_unchanged():
    demo = build_ui(_BASE, api_key=None)
    en = LABELS["en"]
    (ltx_tab,) = [b for b in demo.blocks.values()
                  if isinstance(b, gr.Tab) and b.label == en["tab_concat"]]
    tree = [(type(b).__name__, getattr(b, "label", None)) for b in _components_under(ltx_tab)]
    expected = (_LTX_HEAD + _LTX_5B + _LTX_SHARED + _LTX_KEYFRAMES
                + [x for n in range(1, CHAIN_MAX_CLIPS + 1) for x in _ltx_slot(n)] + _LTX_TAIL
                + _LTX_BATCH_I2V_LONG)
    assert len(expected) == 393
    assert tree == expected
    # chain_dispatch: the tab's controls with the keyframe rows, and the shared
    # settings; none of them on the H3 tab.
    chain = _dep(demo, "chain_dispatch")
    assert len(chain.inputs) == 216
    h3_ids = {b._id for b in _components_under(demo.h3_chain.tab)}
    assert not h3_ids & {x._id for x in chain.inputs}
    # The H3 tab's wirings never write an LTX tab control.
    ltx_ids = {b._id for b in _components_under(ltx_tab)}
    live, _call = _live(demo, demo.h3_chain.rule_md, demo.h3_chain.join_group)
    assert not ltx_ids & {x._id for x in live.outputs}
    for name in ("h3_chain_generate", "h3_chain_on_scope",
                 "sampling_row_updates", "h3_chain_step", "h3_chain_on_crop"):
        for dep in [d for d in demo.fns.values() if getattr(d.fn, "__name__", "") == name]:
            assert not ltx_ids & {x._id for x in dep.outputs}, name
