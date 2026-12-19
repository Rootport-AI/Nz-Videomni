"""LTX's Clip Chain split into values in, values out (gradio_ui/ltx_chain.py,
台帳 1-316 の A の段 5a): :func:`plan_ltx_chain` and
:func:`build_ltx_chain_payload` called directly give what the Clip Chain
handler (``make_chain_handler``) refuses and sends for the same values.
MockTransport only (no server, no GPU).
"""

from __future__ import annotations

import json

import httpx
import pytest

from gradio_ui import handlers
from gradio_ui.api_client import ApiClient
from gradio_ui.dynamic_prompts import (
    DYNAMIC_PROMPTS_ENABLED_DEFAULT,
    DYNAMIC_PROMPTS_LINK_SEED_DEFAULT,
    DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT,
)
from gradio_ui.handlers import (
    BLOCK_SWAP_PREFETCH_DEFAULT,
    EMBED_MP4_METADATA_DEFAULT,
    FUSED_GGUF_DEQUANT_KERNEL_DEFAULT,
    KEEP_RESIDENT_DEFAULT,
    KEEP_RESIDENT_EMBEDDINGS_DEFAULT,
    MODE_A2V,
    MODE_NONE,
    MODE_V2V,
    SPARK_H3_FULL_STEPS_DEFAULT,
    SPARK_H3_RATIO_PERCENT_DEFAULT,
    make_chain_handler,
    parse_prompt_loras,
)
from gradio_ui.ltx_chain import CHAIN_EXTRA_DEFAULTS, build_ltx_chain_payload, plan_ltx_chain

#: The handler's parameters before the 24 slots, in order.
_HEAD = ("prompt", "negative_prompt", "width", "height", "crop_enabled", "crop_w",
         "crop_h", "frame_rate", "seed", "overlap_frames", "overlap_strength")

#: The handler's parameters after the 24 slots that reach the request (all
#: passed as keywords), with the handler's defaults.
_TAIL_DEFAULTS = {
    "config": None,
    "mode": MODE_NONE, "src_video": None, "context_frames": 73,
    "chunked_upsample": False,
    "nag_enabled": False, "nag_scale": 11.0, "nag_tau": 2.5, "nag_alpha": 0.25,
    "neg_method": "nag", "vsf_scale": 1.5,
    "src_audio": None,
    "attention_backend": "sdpa",
    "block_swap_prefetch": BLOCK_SWAP_PREFETCH_DEFAULT,
    "keep_resident": KEEP_RESIDENT_DEFAULT,
    "fused_gguf_dequant_kernel": FUSED_GGUF_DEQUANT_KERNEL_DEFAULT,
    "vae_mode": "default",
    "keep_resident_embeddings": KEEP_RESIDENT_EMBEDDINGS_DEFAULT,
    "embed_mp4_metadata": EMBED_MP4_METADATA_DEFAULT,
    "stage2_window": None,
    "spark_h3": False,
    "spark_h3_ratio_percent": SPARK_H3_RATIO_PERCENT_DEFAULT,
    "spark_h3_full_steps": SPARK_H3_FULL_STEPS_DEFAULT,
    "keep_text_conditioning": False,
    "dynamic_prompts_enabled": DYNAMIC_PROMPTS_ENABLED_DEFAULT,
    "dynamic_prompts_link_seed": DYNAMIC_PROMPTS_LINK_SEED_DEFAULT,
    "dynamic_prompts_write_template": DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT,
}

_KNOWN_LORAS = ["style-a", "Style-B"]


def _values(clips=None, **overrides) -> dict:
    """One set of the tab's values by name. ``clips``: one dict per enabled
    slot from slot 1 (``prompt``, ``frames``; slot 1 also ``image``,
    ``strength``)."""
    values = {"prompt": "Base prompt", "negative_prompt": "", "width": 1280, "height": 768,
              "crop_enabled": False, "crop_w": 0, "crop_h": 0, "frame_rate": 24.0,
              "seed": -1, "overlap_frames": 3, "overlap_strength": 0.5,
              **_TAIL_DEFAULTS}
    values.update(overrides)
    clips = [{}, {}] if clips is None else clips
    slots = []
    for i in range(24):
        spec = clips[i] if i < len(clips) else None
        enabled = spec is not None
        spec = spec or {}
        slots.append((enabled, spec.get("prompt", ""), spec.get("frames", 121),
                      spec.get("image") if i == 0 else None,
                      spec.get("strength", 0.8) if i == 0 else None))
    values["slots"] = slots
    return values


def _form(values: dict) -> dict:
    """``ltx_chain``'s ``form`` for these values (the tab's end source,
    reference video and A2V controls at their defaults)."""
    return {**CHAIN_EXTRA_DEFAULTS,
            **{name: values[name] for name in (*_HEAD, "slots", *_TAIL_DEFAULTS)}}


def _handler_call(values: dict):
    """The handler's positional arguments and keywords for these values."""
    args = [values[name] for name in _HEAD]
    for i, (enabled, prompt, frames, image, strength) in enumerate(values["slots"]):
        args.extend([enabled, prompt, frames, image, strength] if i == 0
                    else [enabled, prompt, frames])
    return args, {name: values[name] for name in _TAIL_DEFAULTS}


def _run_handler(values: dict):
    """``(yields, requests)`` of one handler run; ``requests`` is
    ``(method, path, query, body)`` with the JSON body of /generate/chain only.
    The send is answered 409 so nothing is polled."""
    requests: list[tuple] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = request.content if path.endswith("/generate/chain") else None
        requests.append((request.method, path, str(request.url.query), body))
        if path.endswith("/loras"):
            return httpx.Response(200, json={"loras": [{"name": n} for n in _KNOWN_LORAS]})
        if "/upload/" in path:
            kind = path.rsplit("/", 1)[-1]
            return httpx.Response(200, json={f"{kind}_id": f"{kind}-1"})
        return httpx.Response(409, json={})

    api = ApiClient("http://test", api_key=None,
                    client=httpx.Client(transport=httpx.MockTransport(handler)))
    args, kwargs = _handler_call(values)
    yields = list(make_chain_handler(api)(*args, **kwargs))
    return yields, requests


def _direct_body(values: dict) -> bytes:
    """The body from ltx_chain called directly, encoded as httpx sends it,
    with the ids the mock upload hands out."""
    form = _form(values)
    plan, err = plan_ltx_chain(form)
    assert err is None
    prompt, loras = form["prompt"], []
    if "<lora:" in prompt.lower():
        prompt, loras, lora_err = parse_prompt_loras(
            prompt, _KNOWN_LORAS, skip_dynamic_variants=bool(form["dynamic_prompts_enabled"]))
        assert lora_err is None
    conditioning = []
    if plan["start_image"]:
        conditioning = [{"image_id": "image-1", "frame_idx": 0,
                         "strength": float(plan["start_image_strength"])}]
    payload = build_ltx_chain_payload(
        form, plan, prompt=prompt, loras=loras, conditioning=conditioning,
        source_video_id="video-1" if plan["mode"] == MODE_V2V else None,
        source_audio_id="audio-1" if plan["mode"] == MODE_A2V else None)
    return httpx.Request("POST", "http://test", json=payload).content


def _file(tmp_path, name: str) -> str:
    path = tmp_path / name
    path.write_bytes(b"\x00" * 1024)
    return str(path)


# --------------------------------------------------------------------------- #
# The body: the same bytes as the handler's
# --------------------------------------------------------------------------- #


def test_the_plain_two_clip_body_is_the_handlers_and_the_pinned_one():
    values = _values()
    _yields, requests = _run_handler(values)
    sent = requests[-1][3]
    assert _direct_body(values) == sent
    assert json.loads(sent) == {
        "prompt": "Base prompt", "negative_prompt": "", "width": 1280, "height": 768,
        "crop_output": None, "frame_rate": 24.0, "num_inference_steps": 8,
        "guidance_scale": 1.0, "seed": -1, "pipeline": "distilled", "overlap_frames": 3,
        "overlap_strength": 0.5, "chunked_upsample": False,
        "clips": [{"num_frames": 121}, {"num_frames": 121}],
    }


@pytest.mark.parametrize("case", [
    "start_image_and_clip_prompts", "v2v", "a2v", "every_optional_key", "loras_and_crop",
])
def test_the_body_is_the_handlers_for_each_kind_of_chain(tmp_path, case):
    if case == "start_image_and_clip_prompts":
        values = _values(clips=[
            {"prompt": "first", "image": _file(tmp_path, "start.png"), "strength": 0.5},
            {"prompt": "  "}, {"prompt": "third", "frames": 97}])
    elif case == "v2v":
        values = _values(clips=[{"frames": 121}], mode=MODE_V2V,
                         src_video=_file(tmp_path, "src.mp4"), context_frames=73)
    elif case == "a2v":
        values = _values(clips=[{"frames": 121}], mode=MODE_A2V,
                         src_audio=_file(tmp_path, "a.wav"))
    elif case == "every_optional_key":
        values = _values(
            negative_prompt="neg", nag_enabled=True, nag_scale=5, nag_tau=1, nag_alpha=0.5,
            neg_method="vsf", vsf_scale=2, chunked_upsample=True,
            attention_backend="sage", block_swap_prefetch=not BLOCK_SWAP_PREFETCH_DEFAULT,
            keep_resident=not KEEP_RESIDENT_DEFAULT,
            fused_gguf_dequant_kernel=not FUSED_GGUF_DEQUANT_KERNEL_DEFAULT,
            vae_mode="prune_vaed", keep_resident_embeddings=not KEEP_RESIDENT_EMBEDDINGS_DEFAULT,
            embed_mp4_metadata=not EMBED_MP4_METADATA_DEFAULT, stage2_window="w46",
            spark_h3=True, spark_h3_ratio_percent=35, spark_h3_full_steps=4,
            keep_text_conditioning=True, dynamic_prompts_enabled=True,
            dynamic_prompts_link_seed=True, dynamic_prompts_write_template=False,
            frame_rate=29.97, seed=42)
    else:
        values = _values(prompt="a <lora:style-a:0.7> b <LORA:style-b:1.5:0.2>",
                         crop_enabled=True, crop_w=640, crop_h=512)
    _yields, requests = _run_handler(values)
    assert requests[-1][1].endswith("/generate/chain")
    assert _direct_body(values) == requests[-1][3]


# --------------------------------------------------------------------------- #
# The plan: the same refusals, before any call
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("overrides", [
    {"prompt": "  "},
    {"nag_enabled": True, "negative_prompt": " "},
    {"width": 1000},
    {"width": 2048},
    {"crop_enabled": True, "crop_w": 16, "crop_h": 512},
    {"frame_rate": 61},
    {"clips": [{}]},
    {"clips": [{}, {"frames": 122}]},
    {"overlap_frames": 100},
    {"mode": MODE_V2V, "clips": [{}], "src_video": None},
    {"mode": MODE_V2V, "clips": [{}], "context_frames": 72},
    {"mode": MODE_A2V, "clips": [{}], "src_audio": None},
    {"mode": MODE_A2V, "clips": []},
])
def test_a_refusal_is_the_handlers_message_and_nothing_is_called(overrides):
    values = _values(**overrides)
    plan, err = plan_ltx_chain(_form(values))
    assert plan is None and err
    yields, requests = _run_handler(values)
    assert yields == [(err, "", None)]
    assert requests == []


def test_the_plan_reads_the_values_the_body_and_the_geometry_check_use(tmp_path):
    values = _values(clips=[{"prompt": "p", "frames": "121"}, {}, {"frames": 97.0}],
                     frame_rate=29.97, overlap_frames="2", stage2_window="")
    plan, err = plan_ltx_chain(_form(values))
    assert err is None
    assert plan["mode"] == MODE_NONE
    assert (plan["width"], plan["height"], plan["fps"], plan["overlap_frames"]) == (1280, 768, 30.0, 2)
    assert plan["clips"] == [{"prompt": "p", "num_frames": 121},
                             {"prompt": "", "num_frames": 121},
                             {"prompt": "", "num_frames": 97}]
    assert (plan["start_image"], plan["start_image_strength"]) == (None, 0.8)
    assert plan["geometry"] == {"clip_frames": [121, 121, 97], "fps": 30.0, "overlap_frames": 2,
                                "source_context_px": None, "stage2_window": None,
                                "end_context_px": None}

    v2v = _values(clips=[{}], mode=MODE_V2V, src_video=_file(tmp_path, "src.mp4"),
                  context_frames="73", stage2_window="w46")
    plan, err = plan_ltx_chain(_form(v2v))
    assert err is None
    assert plan["mode"] == MODE_V2V
    assert plan["geometry"]["source_context_px"] == 73
    assert plan["geometry"]["stage2_window"] == "w46"

    plan, err = plan_ltx_chain(_form(_values(mode="something else")))
    assert err is None and plan["mode"] == MODE_NONE


def test_the_handler_runs_check_chain_total_with_the_plans_geometry(tmp_path, monkeypatch):
    seen = []

    def spy(clip_frames, fps, overlap_frames, lang, **kwargs):
        seen.append(((clip_frames, fps, overlap_frames), kwargs))
        return "stop here"

    monkeypatch.setattr(handlers, "check_chain_total", spy)
    values = _values(clips=[{}, {"frames": 97}], mode=MODE_V2V,
                     src_video=_file(tmp_path, "src.mp4"), stage2_window="w46")
    plan, _err = plan_ltx_chain(_form(values))
    yields, requests = _run_handler(values)
    g = plan["geometry"]
    assert seen == [((g["clip_frames"], g["fps"], g["overlap_frames"]),
                     {"source_context_px": g["source_context_px"],
                      "stage2_window": g["stage2_window"],
                      "end_context_px": g["end_context_px"]})]
    assert yields == [("stop here", "", None)]
    assert requests == []
