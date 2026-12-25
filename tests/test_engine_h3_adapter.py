"""MiniMax H3 engine adapter — scope, numeric rules, payloads, HTTP (第 2 弾 2b).

Named ``test_engine_h3_adapter`` (not ``test_h3_*``) on purpose: the
``test_h3_*`` files are the engine worker's own suites, run in the engine venv.
This one runs in the app venv, like every other adapter test.

Pinned here, none of it needing a GPU or a weight file:

1. the four-way audit of ``GenerateRequest`` against the adapter's tables
   (``conditioning_images`` and ``nag_enabled`` are the fields that are both
   honoured and refused — key frames on any frame run, a strength does not;
   the VSF negative prompt runs, the NAG method does not; on the chain path
   ``clips`` and ``nag_enabled`` are, the same way);
2. the refusals and ``UNSUPPORTED_FEATURES`` (both reject tables' names +
   ``fused_gguf_dequant_kernel`` + ``lora_audio_strength``);
3. the numeric rules and the ``constraints`` block GET /models publishes, for
   H3 and for LTX (the two JSON blocks of the stage-2 plan §3.3, verbatim);
4. the worker payloads: ``load`` (golden, no ``te_layers_on_gpu``) and
   ``generate`` (golden, ``images`` without strength, ``loras`` always sent
   without ``audio_strength``, per-job acceleration, ``keep_resident`` only
   when asked) and the ``done`` -> outcome relay;
5. HTTP on three families (``three_family_client`` in conftest.py): GET /models,
   the switch to H3 (the H3 header precheck runs on every default file), mock
   T2V and I2V, the 422s, and the precheck refusing an LTX file.
"""

from __future__ import annotations

import inspect
import json
import struct
import threading
import types
from pathlib import Path

import pytest

from api.errors import APIError
from api.models import GenerateChainRequest, GenerateRequest
from config import AppConfig
from engine_h3 import constants as C
from services import engines
from services.base_models import BaseModelDescriptor, CategoryDescriptor
from services.engines.h3 import adapter as h3
from services.engines.ltx import request_rules as ltx_rules
from services.low_vram import build_low_vram_settings

PROMPT = "a lighthouse on a cliff at dusk, waves below"
_LORAS = [{"name": "style-a", "strength": 1.0}]
_IMG = {"image_id": "img-1", "frame_idx": 0}


def _request(**overrides) -> GenerateRequest:
    body = {"prompt": PROMPT, "width": 640, "height": 384, "num_frames": 124}
    body.update(overrides)
    return GenerateRequest(**body)


# --------------------------------------------------------------------------- #
# 1) the audit
# --------------------------------------------------------------------------- #

_CLASSIFICATIONS = {
    "422 (REJECT_TABLE)": lambda: {f for f, _feat, _p in h3.REJECT_TABLE},
    "ignored (IGNORED_FIELDS)": lambda: set(h3.IGNORED_FIELDS),
    "honoured (HONOURED_FIELDS)": lambda: set(h3.HONOURED_FIELDS),
    "governed by another field (GOVERNED_FIELDS)": lambda: set(h3.GOVERNED_FIELDS),
}

#: The fields allowed in two tables: honoured AND refused in part
#: (``conditioning_images``: the key frames run, a strength does not;
#: ``nag_enabled``: the VSF method runs, the NAG method does not).
_ALLOWED_OVERLAP = {"conditioning_images", "nag_enabled"}


def test_the_four_tables_together_are_exactly_the_schema():
    classified: set[str] = set()
    for produce in _CLASSIFICATIONS.values():
        classified |= produce()
    fields = set(GenerateRequest.model_fields)
    assert not fields - classified, (
        "GenerateRequest gained field(s) the MiniMax H3 adapter says nothing about: "
        f"{sorted(fields - classified)}"
    )
    assert not classified - fields, f"unknown field(s): {sorted(classified - fields)}"


def test_the_four_tables_overlap_only_on_the_allowed_fields():
    seen: dict[str, str] = {}
    overlaps: set[str] = set()
    for label, produce in _CLASSIFICATIONS.items():
        for field in produce():
            if field in seen:
                overlaps.add(field)
            seen[field] = label
    assert overlaps == _ALLOWED_OVERLAP
    refused = {f for f, _feat, _p in h3.REJECT_TABLE}
    assert _ALLOWED_OVERLAP <= refused & set(h3.HONOURED_FIELDS)


def test_every_governor_is_itself_refused():
    refused = {f for f, _feat, _p in h3.REJECT_TABLE}
    for field, governor in h3.GOVERNED_FIELDS.items():
        assert governor in refused, f"{field} is governed by {governor}, which is not refused"


def test_honoured_fields_are_read_by_generate():
    source = inspect.getsource(h3._RealBackendH3.generate)
    for field in h3.HONOURED_FIELDS - {
        "embed_mp4_metadata",
        "dynamic_prompts_enabled",
        "dynamic_prompts_link_seed",
        "dynamic_prompts_write_template",
    }:
        assert f"request.{field}" in source, f"{field} is declared honoured but never read"


def test_ignored_fields_are_really_not_read_by_generate():
    source = inspect.getsource(h3._RealBackendH3.generate)
    for field in h3.IGNORED_FIELDS:
        assert f"request.{field}" not in source


# --------------------------------------------------------------------------- #
# 2) the refusals
# --------------------------------------------------------------------------- #

#: One VALID request per reject-table row (keyed by FEATURE: one field has two).
REQUEST_OVERRIDES_H3: dict[str, dict] = {
    "reference_video": {"reference_video_id": "vid-1", "loras": _LORAS},
    "nag": {"nag_enabled": True, "negative_prompt": "blurry"},
    "two_stage_hq": {"pipeline": "two_stage_hq"},
    "guidance_scale": {"guidance_scale": 3.0},
    "alpha_gen": {
        "alpha_gen": {"working_width": 512, "working_height": 384},
        "reference_video_id": "vid-1",
        "loras": _LORAS,
        "width": 512,
        "height": 384,
    },
    "prune_vaed": {"vae_mode": "prune_vaed"},
    "keep_resident_embeddings": {"keep_resident_embeddings": True},
    # 0.8 is LTX's default and still refused: H3 has no strength at all.
    "keyframe_strength": {"conditioning_images": [{**_IMG, "strength": 0.8}]},
}


def test_the_fixture_covers_every_refusal():
    assert set(REQUEST_OVERRIDES_H3) == {feat for _f, feat, _p in h3.REJECT_TABLE}


@pytest.mark.parametrize("feature", list(REQUEST_OVERRIDES_H3))
def test_every_refusal_raises_feature_unsupported_naming_h3(feature):
    request = _request(**REQUEST_OVERRIDES_H3[feature])
    # The row itself fires; the 422 names the FIRST row that fires (an
    # outpaint, an inpaint ... carry their schema companion
    # ``reference_video_id``, which is refused before them; their ``loras`` is
    # accepted on H3).
    fired = [feat for _f, feat, pred in h3.REJECT_TABLE if pred(request)]
    assert feature in fired
    with pytest.raises(APIError) as ei:
        h3.reject_unsupported(request)
    err = ei.value
    assert err.code == "FEATURE_UNSUPPORTED" and err.status_code == 422
    assert f"'{fired[0]}'" in err.message
    assert err.detail.startswith("MiniMax H3 ")


def test_keyframe_strength_message_says_h3_has_none():
    with pytest.raises(APIError) as ei:
        h3.reject_unsupported(_request(conditioning_images=[{"image_id": "a", "frame_idx": 17, "strength": 0.5}]))
    assert ei.value.detail == "MiniMax H3 にはキーフレームの強度がありません（strength は指定しないでください）。"


def test_vsf_negative_prompt_is_accepted():
    h3.reject_unsupported(_request(nag_enabled=True, negative_prompt="blurry", neg_method="vsf"))


@pytest.mark.parametrize("method", [{"neg_method": "nag"}, {}], ids=["explicit-nag", "default"])
def test_nag_method_is_refused_as_nag(method):
    request = _request(nag_enabled=True, negative_prompt="blurry", **method)
    assert request.neg_method == "nag"
    with pytest.raises(APIError) as ei:
        h3.reject_unsupported(request)
    err = ei.value
    assert err.code == "FEATURE_UNSUPPORTED" and err.status_code == 422
    assert "'nag'" in err.message
    assert err.detail.startswith(
        "MiniMax H3 のネガティブプロンプトは VSF 方式だけです（neg_method を \"vsf\" にしてください）"
    )


def test_t2v_and_keyframe_i2v_are_accepted():
    h3.reject_unsupported(_request())
    h3.reject_unsupported(_request(conditioning_images=[_IMG]))
    # Several key frames, the last frame and a middle one: no refusal.
    h3.reject_unsupported(_request(conditioning_images=[
        _IMG, {"image_id": "img-2", "frame_idx": 60}, {"image_id": "img-3", "frame_idx": 123},
    ]))


def test_unsupported_features_is_both_reject_tables_plus_fused_kernel():
    # 台帳 §1-106: ``chain`` is no longer published (the Chained tab opens);
    # the chain shapes H3 does not run are named one by one instead. 台帳
    # §1-121: ``v2v`` and ``chain_start_image`` are no longer among them (the
    # chain runs an input video and the clips' key frames); the chain's
    # ``keyframe_strength`` row is the single path's name, listed once. 台帳
    # §1-123: ``retake`` is no longer among them (the chain runs a Retake).
    # 台帳 §1-125: nor is ``outpaint`` (the single path runs Outpainting).
    # 台帳 §1-124: nor is ``inpaint`` (the single path runs Inpainting).
    assert h3.UNSUPPORTED_FEATURES == (
        "reference_video",
        "nag",
        "two_stage_hq",
        "guidance_scale",
        "alpha_gen",
        "prune_vaed",
        "keep_resident_embeddings",
        "keyframe_strength",
        "a2v",
        "end_source",
        "fused_gguf_dequant_kernel",
        "lora_audio_strength",
    )
    assert engines.unsupported_features("h3") == h3.UNSUPPORTED_FEATURES


def test_loras_are_accepted_and_lora_audio_strength_is_published_not_refused():
    # 台帳 §1-104: H3 runs LoRAs; it has no separate audio strength, which is
    # normalised away rather than refused.
    assert "loras" in h3.HONOURED_FIELDS
    assert "loras" not in {feature for _field, feature, _pred in h3.REJECT_TABLE}
    assert "lora_audio_strength" not in {feature for _field, feature, _pred in h3.REJECT_TABLE}
    h3.reject_unsupported(_request(loras=[{"name": "style-a", "strength": 0.7, "audio_strength": 0.0}]))


def test_validate_for_family_nulls_lora_audio_strength_on_h3_only():
    req = _validated(loras=[
        {"name": "a", "strength": 0.7, "audio_strength": 0.0},
        {"name": "b", "audio_strength": 1.5},
    ])
    assert [(s.name, s.strength, s.audio_strength) for s in req.loras] == [("a", 0.7, None), ("b", 1.0, None)]
    ltx = GenerateRequest(prompt=PROMPT, loras=[{"name": "a", "audio_strength": 0.0}])
    engines.validate_for_family("ltx", ltx)
    assert ltx.loras[0].audio_strength == 0.0  # LTX keeps it


def test_lora_verdict_dispatch():
    assert engines.lora_verdict("h3") is h3.LORA_VERDICT
    assert engines.lora_verdict("ltx") is None
    assert engines.lora_verdict("ltx25") is None


def test_h3_lora_verdict_reads_the_header():
    header = {
        "__metadata__": {"ss_network_dim": "16"},
        "lora_unet_blocks_0_attn_qkv_proj.lora_down.weight": {"dtype": "F32", "shape": [16, 5376], "data_offsets": [0, 0]},
        "lora_unet_blocks_0_attn_qkv_proj.lora_up.weight": {"dtype": "F32", "shape": [21504, 16], "data_offsets": [0, 0]},
    }
    assert h3.LORA_VERDICT(header) == (True, None)
    header["blocks.0.norm1.lora_A.weight"] = {"dtype": "F32", "shape": [16, 5376], "data_offsets": [0, 0]}
    supported, reason = h3.LORA_VERDICT(header)
    assert supported is False and reason


def test_fused_kernel_is_published_but_ignored_not_refused():
    # Published so the UIs hide the Settings row, yet never a 422: a saved OFF
    # must keep passing on H3 (台帳 §1-100).
    assert "fused_gguf_dequant_kernel" in h3.UNSUPPORTED_FEATURES
    # The name is both a request field and a feature name; neither column has it.
    assert "fused_gguf_dequant_kernel" not in {field for field, _feature, _pred in h3.REJECT_TABLE}
    assert "fused_gguf_dequant_kernel" not in {feature for _field, feature, _pred in h3.REJECT_TABLE}
    assert "fused_gguf_dequant_kernel" in h3.IGNORED_FIELDS
    h3.reject_unsupported(_request(fused_gguf_dequant_kernel=False))


def test_a_plain_t2v_chain_is_not_refused():
    # 台帳 §1-106: the chain endpoint is open on H3 (T2V clips); the shapes it
    # does not run are refused field by field (section 6 below).
    engines.reject_chain("h3", _chain())
    assert "chain" not in h3.UNSUPPORTED_FEATURES


def test_registration():
    assert engines.FAMILY_BY_ID["h3"] == ("services.engines.h3.adapter", "H3Runner")
    assert engines.FAMILY_DISPLAY["h3"] == "MiniMax H3"
    assert "h3" not in engines.FAMILY_BY_KV.values()
    assert engines.runner_class_for("h3") is h3.H3Runner
    # H3 owns a mock backend subclass (it adds the A2V mock job) of the LTX one.
    assert h3.H3Runner._MOCK_BACKEND_CLS is h3._MockBackendH3
    assert issubclass(h3.H3Runner._MOCK_BACKEND_CLS, engines.runner_class_for("ltx")._MOCK_BACKEND_CLS)


# --------------------------------------------------------------------------- #
# 3) numeric rules and constraints
# --------------------------------------------------------------------------- #

H3_CONSTRAINTS = {
    "num_frames": {"step": 17, "offset": 5, "min": 22, "max": 481},
    "dimension_multiple": 32,
    "frame_rate": {"min": 24, "max": 24},
    "sampling": {
        "num_inference_steps": {"min": 1, "max": 50, "step": 1, "default": 20},
        "shift_video": {"min": 1, "max": 20, "step": 0.1, "default": 12},
        "shift_audio": {"min": 1, "max": 20, "step": 0.1, "default": 3},
    },
    "keyframes": {"step": 1, "offset": 0},
    "source_audio": {"strength": {"min": 0.0, "max": 1.0, "step": 0.05, "default": 0.5}},
    # The chain (台帳 §1-106, 裁定 84-3). H3 only: LTX has no key.
    # ``overlap_frames``: the default overlap; the choices of the overlap and of
    # an input video's context are ``overlap_pixel_frames`` / ``source_video``.
    # ``source_audio``: a chain clip's own A2V Strength (台帳 §1-120).
    # ``latent_anchor``: the colour-creep correction's rule (台帳 §1-308).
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
    "prompt_token_limit": None,
    "reference": {
        "max_images": 9,
        "max_videos": 3,
        "max_audios": 3,
        "max_total": 12,
        "video_total_sec": 15.0,
        "audio_total_sec": 15.0,
        "clip_min_sec": 2.0,
    },
    # Retake's middle-audio Strength (台帳 §1-123). H3 only: LTX has no key.
    "retake": {"audio_strength": {"min": 0.0, "max": 1.0, "step": 0.05, "default": 0.5}},
    # Outpainting's audio Strength and feather steps (台帳 §1-125). H3 only.
    "outpaint": {
        "audio_strength": {"min": 0.0, "max": 1.0, "step": 0.05, "default": 0.5},
        "blend_dilation_stage1": {"min": 0, "max": 15, "step": 1, "default": 1},
    },
    # Inpainting's audio Strength and feather steps (台帳 §1-124), the same
    # pair and values. H3 only: LTX has no key.
    "inpaint": {
        "audio_strength": {"min": 0.0, "max": 1.0, "step": 0.05, "default": 0.5},
        "blend_dilation_stage1": {"min": 0, "max": 15, "step": 1, "default": 1},
    },
    # pi-H3's sampling values per choice (v1.0, then v1.5). H3 only: LTX has no key.
    "pi_h3": {
        "4steps": {"num_inference_steps": 4, "shift_video": 12.0, "shift_audio": 3.0},
        "2steps": {"num_inference_steps": 2, "shift_video": 12.0, "shift_audio": 3.0},
        "v15_4steps": {"num_inference_steps": 4, "shift_video": 12.0, "shift_audio": 3.0},
        "v15_2steps": {"num_inference_steps": 2, "shift_video": 12.0, "shift_audio": 3.0},
    },
}
LTX_CONSTRAINTS = {
    "num_frames": {"step": 8, "offset": 1, "min": 9, "max": 481},
    "dimension_multiple": 64,
    "frame_rate": {"min": 1, "max": 60},
    "sampling": None,
    "keyframes": {"step": 8, "offset": 1},
    "prompt_token_limit": 1024,
}


def test_constraints_blocks_are_the_plans_json():
    assert engines.request_constraints("h3") == H3_CONSTRAINTS
    assert engines.request_constraints("ltx") == LTX_CONSTRAINTS
    assert engines.request_constraints("ltx25") == LTX_CONSTRAINTS
    json.dumps(H3_CONSTRAINTS)  # serialisable as published


def test_schema_bounds_read_the_rules_constants():
    fields = GenerateRequest.model_fields
    meta = {type(m).__name__: m for m in fields["num_frames"].metadata}
    assert meta["Ge"].ge == ltx_rules.NUM_FRAMES_MIN and meta["Le"].le == ltx_rules.NUM_FRAMES_MAX
    meta = {type(m).__name__: m for m in fields["frame_rate"].metadata}
    assert meta["Ge"].ge == ltx_rules.FRAME_RATE_MIN and meta["Le"].le == ltx_rules.FRAME_RATE_MAX
    assert fields["num_inference_steps"].default is None
    assert fields["shift_video"].default is None and fields["shift_audio"].default is None


def test_h3_defaults_are_written_back():
    req = _request()
    engines.validate_for_family("h3", req)
    assert (req.num_inference_steps, req.shift_video, req.shift_audio) == (20, 12.0, 3.0)
    assert isinstance(req.num_inference_steps, int)
    assert req.vram16_mode is True  # 裁定 44: on by default on H3 (flag_defaults)


def test_default_steps_is_held_once_and_agrees_with_the_engine_constants():
    """台帳 §1-102 ③: one step default in the adapter, equal to the engine's; the shift defaults also match the engine's."""
    rules = h3.REQUEST_RULES
    assert rules.default_steps == rules.sampling["num_inference_steps"].default == h3.H3_DEFAULT_STEPS
    assert h3.H3_DEFAULT_STEPS == C.DEFAULT_STEPS
    assert rules.sampling["shift_video"].default == C.DEFAULT_SHIFT_VIDEO
    assert rules.sampling["shift_audio"].default == C.DEFAULT_SHIFT_AUDIO


def test_vram16_mode_default_is_none_and_an_explicit_false_is_kept():
    from api.models import VRAM16_MODE_DEFAULT_H3

    assert GenerateRequest.model_fields["vram16_mode"].default is None
    assert h3.REQUEST_RULES.flag_defaults == {"vram16_mode": VRAM16_MODE_DEFAULT_H3}
    assert "vram16_mode" not in json.dumps(engines.request_constraints("h3"))
    req = _request(vram16_mode=False)
    engines.validate_for_family("h3", req)
    assert req.vram16_mode is False


def test_ltx_defaults_are_written_back_and_shifts_stay_none():
    req = GenerateRequest(prompt=PROMPT)
    engines.validate_for_family("ltx", req)
    assert req.num_inference_steps == 8
    assert req.shift_video is None and req.shift_audio is None
    assert req.vram16_mode is None  # LTX declares no flag default


def test_explicit_values_are_kept():
    req = _request(num_inference_steps=30, shift_video=5.5, shift_audio=2.0)
    engines.validate_for_family("h3", req)
    assert (req.num_inference_steps, req.shift_video, req.shift_audio) == (30, 5.5, 2.0)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"width": 650}, "width must be a multiple of 32"),
        ({"height": 400}, "height must be a multiple of 32"),
        ({"num_frames": 121}, "num_frames must be 17n+5"),
        ({"num_frames": 22 - 17}, None),  # 5 is below the schema's 9 -> pydantic
        ({"frame_rate": 30.0}, "frame_rate must be 24"),
        ({"num_inference_steps": 60}, "num_inference_steps must be between 1 and 50"),
        ({"shift_video": 25.0}, "shift_video must be between 1 and 20"),
        ({"shift_audio": 0.5}, "shift_audio must be between 1 and 20"),
    ],
)
def test_h3_violations(overrides, message):
    if message is None:
        with pytest.raises(ValueError):
            _request(**overrides)
        return
    with pytest.raises(APIError) as ei:
        engines.validate_for_family("h3", _request(**overrides))
    err = ei.value
    assert err.code == "VALIDATION_ERROR" and err.status_code == 422
    assert err.message == "Request validation failed"
    assert err.detail == [{"loc": ["body"], "msg": f"Value error, {message}", "type": "value_error"}]


def test_h3_frame_counts_on_the_grid_pass():
    for frames in (22, 124, 192, 243, 345, 481):
        engines.validate_for_family("h3", _request(num_frames=frames))


# --------------------------------------------------------------------------- #
# 4) worker payloads
# --------------------------------------------------------------------------- #


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def _category(name: str, default_file: Path) -> CategoryDescriptor:
    return CategoryDescriptor(
        name=name, scan=(str(default_file.parent),), extensions=(".safetensors",),
        default_file=str(default_file),
    )


@pytest.fixture()
def h3_paths(tmp_path):
    m = tmp_path / "m"
    paths = {
        "tr": _touch(m / "Weights" / "dit.safetensors"),
        "te": _touch(m / "TextEncoder" / "te.safetensors"),
        "vv": _touch(m / "VAE" / "minimax_h3_video_vae.safetensors"),
        "av": _touch(m / "VAE" / "minimax_h3_audio_vae.safetensors"),
        "tok": m / "TextEncoder" / "qwen3vl_tokenizer",
    }
    paths["tok"].mkdir(parents=True)
    descriptor = BaseModelDescriptor(
        id="H3FIXTURE",
        display_name="MiniMax H3 fixture",
        engine_family="h3",
        categories={
            "transformer": _category("transformer", paths["tr"]),
            "text_encoder": _category("text_encoder", paths["te"]),
            "video_vae": _category("video_vae", paths["vv"]),
            "audio": _category("audio", paths["av"]),
        },
        assets={"tokenizer_dir": str(paths["tok"])},
    )
    cfg = AppConfig.model_validate({"model": {"backend": "mock"}})
    return cfg, paths, descriptor


GOLDEN_LOAD_KEYS_H3 = [
    "op",
    "transformer_path",
    "text_encoder_path",
    "video_vae_path",
    "audio_vae_path",
    "tokenizer_dir",
    "blocks_on_gpu",
    "attention_backend",
    "block_swap_prefetch",
    "deterministic",
]


def test_load_payload_golden(h3_paths):
    cfg, paths, descriptor = h3_paths
    backend = h3._RealBackendH3(cfg, build_low_vram_settings(cfg), descriptor)
    payload = backend._build_load_payload(None)
    assert list(payload) == GOLDEN_LOAD_KEYS_H3
    assert payload == {
        "op": "load",
        "transformer_path": str(paths["tr"]),
        "text_encoder_path": str(paths["te"]),
        "video_vae_path": str(paths["vv"]),
        "audio_vae_path": str(paths["av"]),
        "tokenizer_dir": str(paths["tok"]),
        "blocks_on_gpu": 8,
        "attention_backend": "sage",
        "block_swap_prefetch": True,
        "deterministic": True,
    }
    assert "te_layers_on_gpu" not in payload


def test_load_payload_selection_overrides_a_category(h3_paths, tmp_path):
    cfg, _paths, descriptor = h3_paths
    other = _touch(tmp_path / "other_dit.safetensors")
    backend = h3._RealBackendH3(cfg, build_low_vram_settings(cfg), descriptor)
    assert backend._build_load_payload({"transformer": str(other)})["transformer_path"] == str(other)


def test_backend_identity():
    assert h3._RealBackendH3._WORKER_MODULE == "engine_h3.worker"
    assert h3._RealBackendH3._ENGINE_DIR_VALUE == "./engine_h3"
    assert h3._RealBackendH3._ENGINE_PYTHON_LABEL == "engine_python_h3"
    cfg = AppConfig.model_validate({"model": {}})
    assert cfg.model.engine_python_h3 == "./.venv-engine-h3/Scripts/python.exe"
    assert h3.REQUIRED_ASSETS == ("tokenizer_dir",)
    assert h3.DEFAULT_BLOCKS_ON_GPU == 8


DONE_EVENT = {
    "event": "done",
    "seed_used": 42,
    "sampler": "euler",
    "num_inference_steps": 20,
    "shift_video": 12.0,
    "shift_audio": 3.0,
    "peak_vram_mb": 9000,
    "peak_vram_reserved_mb": 9500,
    "rss_peak_gib": 29.1,
    "commit_gib": 30.0,
    "commit_peak_gib": 40.2,
    "seconds": 300.5,
    "attention_used": "sdpa",
    "block_swap_prefetch_used": "on",
    "keep_resident_used": "on",
    "vram16_mode_used": "on",
    "images_used": 1,
    "h3": {"phases": {"encode": 1.0}, "quant_backends": ["cuda"]},
}


def _capturing_backend(captured: list[dict], event: dict | None = None) -> h3._RealBackendH3:
    be = h3._RealBackendH3.__new__(h3._RealBackendH3)
    be._proc = types.SimpleNamespace(poll=lambda: None)  # type: ignore[attr-defined]
    be._lock = threading.Lock()

    def _send(msg: dict) -> None:
        captured.append(msg)
        out = Path(msg["output_path"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"\x00" * 16)

    be._send = _send  # type: ignore[attr-defined]
    calls: list[dict] = []

    def _read(cb, *, chain, prefix, one_stage=False):
        calls.append({"chain": chain, "prefix": prefix, "one_stage": one_stage})
        return dict(event or DONE_EVENT)

    be._read_worker_events = _read  # type: ignore[attr-defined]
    be.read_calls = calls  # type: ignore[attr-defined]
    return be


GOLDEN_GENERATE_KEYS_H3 = [
    "op",
    "prompt",
    "seed",
    "width",
    "height",
    "num_frames",
    "frame_rate",
    "num_inference_steps",
    "shift_video",
    "shift_audio",
    "images",
    "loras",
    "attention_backend",
    "block_swap_prefetch",
    "vram16_mode",
    "output_path",
]


def _validated(**overrides) -> GenerateRequest:
    req = _request(**overrides)
    engines.validate_for_family("h3", req)
    return req


def test_generate_payload_t2v_golden(tmp_path):
    captured: list[dict] = []
    be = _capturing_backend(captured)
    outcome = be.generate(_validated(), tmp_path / "job", seed=42)
    (payload,) = captured
    assert list(payload) == GOLDEN_GENERATE_KEYS_H3
    assert payload["num_inference_steps"] == 20
    assert (payload["shift_video"], payload["shift_audio"]) == (12.0, 3.0)
    assert payload["images"] == []
    assert payload["loras"] == []  # always sent
    assert payload["attention_backend"] == "sage"
    assert payload["block_swap_prefetch"] is True
    assert payload["vram16_mode"] is True  # the H3 default, sent every job
    assert "keep_resident" not in payload  # absent = the release request
    assert be.read_calls == [{"chain": False, "prefix": "generate", "one_stage": True}]
    assert outcome.backend == h3.REAL_BACKEND_H3
    assert outcome.keep_resident_used == "on"
    assert outcome.vram16_mode_used == "on"
    assert outcome.h3 == {
        "sampler": "euler",
        "num_inference_steps": 20,
        "shift_video": 12.0,
        "shift_audio": 3.0,
        "images_used": 1,
        "rss_peak_gib": 29.1,
        "commit_gib": 30.0,
        "commit_peak_gib": 40.2,
        "seconds": 300.5,
        "phases": {"encode": 1.0},
        "quant_backends": ["cuda"],
    }


def test_generate_payload_i2v_keep_resident_and_per_job_acceleration(tmp_path):
    captured: list[dict] = []
    be = _capturing_backend(captured)
    image = tmp_path / "first.png"
    image.write_bytes(b"png")
    req = _validated(
        conditioning_images=[_IMG],
        keep_resident=True,
        attention_backend="sage",
        block_swap_prefetch=False,
        vram16_mode=False,
    )
    be.generate(req, tmp_path / "job", conditioning_image_paths=[image], seed=1)
    (payload,) = captured
    assert payload["images"] == [{"path": str(image), "frame_idx": 0}]  # no strength
    assert payload["attention_backend"] == "sage"
    assert payload["block_swap_prefetch"] is False  # sent, not omitted
    assert payload["vram16_mode"] is False  # sent, not omitted
    assert list(payload)[-1] == "keep_resident" and payload["keep_resident"] is True


def test_generate_payload_sends_every_key_frame_with_its_position(tmp_path):
    captured: list[dict] = []
    be = _capturing_backend(captured)
    paths = []
    for name in ("a.png", "b.png", "c.png"):
        (tmp_path / name).write_bytes(b"png")
        paths.append(tmp_path / name)
    req = _validated(conditioning_images=[
        _IMG, {"image_id": "img-2", "frame_idx": 123}, {"image_id": "img-3", "frame_idx": 60},
    ])
    be.generate(req, tmp_path / "job", conditioning_image_paths=paths, seed=1)
    (payload,) = captured
    # In request order (the engine sorts), each with its frame, no strength.
    assert payload["images"] == [
        {"path": str(paths[0]), "frame_idx": 0},
        {"path": str(paths[1]), "frame_idx": 123},
        {"path": str(paths[2]), "frame_idx": 60},
    ]


def test_generate_payload_sends_loras_with_path_and_strength_only(tmp_path):
    from services.lora_registry import ResolvedLora  # noqa: PLC0415

    captured: list[dict] = []
    be = _capturing_backend(captured)
    req = _validated(loras=[
        {"name": "turbo", "strength": 1.0, "audio_strength": 0.0},
        {"name": "style", "strength": 0.6},
    ])
    resolved = [
        ResolvedLora(tmp_path / "turbo.safetensors", 1.0, "none", None),
        ResolvedLora(tmp_path / "style.safetensors", 0.6, "none", None),
    ]
    be.generate(req, tmp_path / "job", lora_paths=resolved, seed=1)
    (payload,) = captured
    assert payload["loras"] == [
        {"path": str(tmp_path / "turbo.safetensors"), "strength": 1.0},
        {"path": str(tmp_path / "style.safetensors"), "strength": 0.6},
    ]


def test_generate_refuses_a_lora_count_mismatch(tmp_path):
    be = _capturing_backend([])
    with pytest.raises(RuntimeError, match="LoRA"):
        be.generate(_validated(loras=_LORAS), tmp_path / "job", lora_paths=[], seed=1)


def test_generate_crops_on_the_app_side(tmp_path, monkeypatch):
    captured: list[dict] = []
    crops: list[tuple] = []

    def _crop(src, dst, w, h):
        crops.append((Path(src).name, w, h))
        Path(dst).write_bytes(b"\x00" * 8)

    monkeypatch.setattr(h3.video_io, "crop_mp4", _crop)
    be = _capturing_backend(captured)
    out = be.generate(_validated(crop_output={"width": 600, "height": 360}), tmp_path / "job", seed=1)
    assert Path(captured[0]["output_path"]).name == "_full.mp4"
    assert crops == [("_full.mp4", 600, 360)]
    assert out.output_path.name == "output.mp4"


def test_generate_refuses_as_the_backstop(tmp_path):
    be = _capturing_backend([])
    with pytest.raises(APIError):
        be.generate(_validated(nag_enabled=True, negative_prompt="x"), tmp_path / "job", seed=1)


def test_generate_payload_sends_the_vsf_negative_prompt(tmp_path):
    captured: list[dict] = []
    be = _capturing_backend(captured)
    req = _validated(
        nag_enabled=True, negative_prompt="black hair, cars", neg_method="vsf", vsf_scale=3,
        nag_scale=7.0, nag_tau=2.0, nag_alpha=0.5,
    )
    be.generate(req, tmp_path / "job", seed=1)
    (payload,) = captured
    # Before output_path, like the other optional job keys.
    keys = list(payload)
    assert keys.index("nag") == keys.index("output_path") - 1
    # Only the three VSF keys: the NAG strengths are inert under VSF.
    assert payload["nag"] == {"negative_prompt": "black hair, cars", "method": "vsf", "vsf_scale": 3.0}
    assert isinstance(payload["nag"]["vsf_scale"], float)


def test_generate_payload_has_no_nag_key_without_nag_enabled(tmp_path):
    captured: list[dict] = []
    be = _capturing_backend(captured)
    be.generate(_validated(negative_prompt="blurry", neg_method="vsf"), tmp_path / "job", seed=1)
    (payload,) = captured
    assert "nag" not in payload
    assert list(payload) == GOLDEN_GENERATE_KEYS_H3


# --- Outpainting (台帳 §1-125) ---------------------------------------------- #

#: Canvas 640x384, keep 512x256 (the schema's 256 floor on the short side).
_OP_PADS = {"pad_left": 64, "pad_right": 64, "pad_top": 64, "pad_bottom": 64}


def _outpaint(**over) -> dict:
    return {"source_video_id": "vid-1", **_OP_PADS, **over}


def test_validate_request_writes_the_outpaint_defaults_back():
    req = _validated(outpaint=_outpaint())
    assert req.outpaint.blend_dilation_stage1 == 1
    assert req.outpaint.audio_strength == 0.5
    # explicit values are kept, a 5 included (the LTX default is not H3's)
    req = _validated(outpaint=_outpaint(blend_dilation_stage1=5, audio_strength=0.0))
    assert (req.outpaint.blend_dilation_stage1, req.outpaint.audio_strength) == (5, 0.0)
    # nothing happens without outpaint
    req = _validated()
    assert req.outpaint is None


@pytest.mark.parametrize(
    "overrides, message",
    [
        (
            {"outpaint": _outpaint(freeze_source_audio=True)},
            "outpaint.freeze_source_audio is not accepted by MiniMax H3",
        ),
        (
            {"outpaint": _outpaint(freeze_source_audio=False)},
            "outpaint.freeze_source_audio is not accepted by MiniMax H3",
        ),
        (
            {"outpaint": _outpaint(), "source_audio": {"audio_id": "aud-1"}},
            "outpaint and source_audio are mutually exclusive on MiniMax H3",
        ),
        (
            {"outpaint": _outpaint(), "references": [{"kind": "picture", "id": "img-1", "slot": 1}]},
            "outpaint and references are mutually exclusive on MiniMax H3",
        ),
    ],
)
def test_validate_request_outpaint_refusals(overrides, message):
    req = _request(**overrides)
    with pytest.raises(APIError) as ei:
        engines.validate_for_family("h3", req)
    assert ei.value.code == "VALIDATION_ERROR" and ei.value.status_code == 422
    assert message in str(ei.value.detail)


def test_validate_request_needs_the_source_video_id_as_the_backstop():
    # Unreachable over HTTP (the schema wants one of the two routes and
    # reject_unsupported refuses reference_video_id first); held directly.
    req = _request(outpaint=_outpaint(), reference_video_id=None)
    req.outpaint.source_video_id = None
    with pytest.raises(ValueError, match="outpaint.source_video_id is required on MiniMax H3"):
        h3.validate_request(req)


def test_validate_request_logs_an_ignored_stage2(caplog):
    with caplog.at_level("INFO", logger="h3.runner"):
        _validated(outpaint=_outpaint())
        assert "blend_dilation_stage2" not in caplog.text  # the schema default is silent
        _validated(outpaint=_outpaint(blend_dilation_stage2=7))
    assert "MiniMax H3 ignores outpaint.blend_dilation_stage2=7" in caplog.text


def test_generate_payload_sends_the_outpaint_block(tmp_path):
    captured: list[dict] = []
    be = _capturing_backend(captured)
    src = tmp_path / "_outpaint_source.mp4"
    req = _validated(
        outpaint=_outpaint(pad_left=13, pad_right=115, blend_dilation_stage2=7), num_frames=124
    )
    be.generate(req, tmp_path / "job", outpaint_source_path=src, seed=1)
    (payload,) = captured
    keys = list(payload)
    assert keys.index("outpaint") == keys.index("output_path") - 1
    # 1 step at a 640 long side: floor(1 * 640 / 64 + 0.5) = 10 px. No canvas_*
    # (width / height are the canvas), no stage 2, no freeze_source_audio.
    assert payload["outpaint"] == {
        "source_path": str(src),
        "pad_left": 13,
        "pad_right": 115,
        "pad_top": 64,
        "pad_bottom": 64,
        "audio_strength": 0.5,
        "feather_px": 10,
    }
    assert isinstance(payload["outpaint"]["audio_strength"], float)
    assert (payload["width"], payload["height"]) == (640, 384)


@pytest.mark.parametrize(
    "steps, width, height, expected",
    [(0, 640, 384, 0), (1, 1920, 1088, 30), (3, 1920, 1088, 90), (15, 1920, 1088, 450),
     # 1 * 1312 / 64 = 20.5: half rounds up (the operation panel's Math.round)
     (1, 1312, 768, 21)],
)
def test_outpaint_feather_px_is_steps_times_the_long_side_over_64(steps, width, height, expected):
    pads = {"pad_left": 64, "pad_right": 64, "pad_top": 64, "pad_bottom": 64}
    req = _validated(
        width=width, height=height,
        outpaint={"source_video_id": "v", **pads, "blend_dilation_stage1": steps},
    )
    assert h3._feather_px(req.outpaint.blend_dilation_stage1, req.width, req.height) == expected


def test_generate_outpaint_needs_the_cut_source(tmp_path):
    be = _capturing_backend([])
    with pytest.raises(RuntimeError, match="outpaint"):
        be.generate(_validated(outpaint=_outpaint()), tmp_path / "job", seed=1)


# --- Inpainting (台帳 §1-124) ----------------------------------------------- #


def _inpaint(**over) -> dict:
    return {"source_video_id": "vid-1", "mask_video_id": "mask-1", **over}


def test_validate_request_writes_the_inpaint_defaults_back():
    req = _validated(inpaint=_inpaint())
    # 1, not the schema's 5 (LTX's Stage-1 default): H3's published default.
    assert req.inpaint.blend_dilation_stage1 == 1
    assert req.inpaint.audio_strength == 0.5
    # explicit values are kept, a 5 included
    req = _validated(inpaint=_inpaint(blend_dilation_stage1=5, audio_strength=0.0))
    assert (req.inpaint.blend_dilation_stage1, req.inpaint.audio_strength) == (5, 0.0)
    # the window start passes through (the app cuts with it)
    req = _validated(inpaint=_inpaint(window_start_sec=2.5))
    assert req.inpaint.window_start_sec == 2.5
    # nothing happens without inpaint
    req = _validated()
    assert req.inpaint is None


@pytest.mark.parametrize(
    "overrides, message",
    [
        (
            {"inpaint": _inpaint(), "source_audio": {"audio_id": "aud-1"}},
            "inpaint and source_audio are mutually exclusive on MiniMax H3",
        ),
        (
            {"inpaint": _inpaint(), "references": [{"kind": "picture", "id": "img-1", "slot": 1}]},
            "inpaint and references are mutually exclusive on MiniMax H3",
        ),
    ],
)
def test_validate_request_inpaint_refusals(overrides, message):
    req = _request(**overrides)
    with pytest.raises(APIError) as ei:
        engines.validate_for_family("h3", req)
    assert ei.value.code == "VALIDATION_ERROR" and ei.value.status_code == 422
    assert message in str(ei.value.detail)


def test_validate_request_refuses_inpaint_with_outpaint_or_keyframes_as_the_backstop():
    from api.models import OutpaintSpec  # noqa: PLC0415

    # Unreachable over HTTP (the schema refuses inpaint + outpaint and inpaint
    # + conditioning_images first); held directly on a request built past it.
    req = _request(inpaint=_inpaint())
    req.outpaint = OutpaintSpec(**_outpaint())
    with pytest.raises(ValueError, match="inpaint and outpaint are mutually exclusive on MiniMax H3"):
        h3.validate_request(req)
    req = _request(inpaint=_inpaint())
    req.conditioning_images = _request(conditioning_images=[_IMG]).conditioning_images
    with pytest.raises(ValueError, match="inpaint and conditioning_images are mutually exclusive"):
        h3.validate_request(req)


def test_validate_request_needs_the_inpaint_source_video_id_as_the_backstop():
    req = _request(inpaint=_inpaint())
    req.inpaint.source_video_id = None
    with pytest.raises(ValueError, match="inpaint.source_video_id is required on MiniMax H3"):
        h3.validate_request(req)


def test_ltx_shaped_inpaint_is_refused_as_reference_video():
    req = _request(inpaint={"mask_video_id": "mask-1"}, reference_video_id="vid-1", loras=_LORAS,
                   width=768, height=512)
    with pytest.raises(APIError) as ei:
        h3.reject_unsupported(req)
    assert ei.value.code == "FEATURE_UNSUPPORTED"
    assert "'reference_video'" in ei.value.message


def test_validate_request_logs_an_ignored_inpaint_stage2(caplog):
    with caplog.at_level("INFO", logger="h3.runner"):
        _validated(inpaint=_inpaint())
        assert "blend_dilation_stage2" not in caplog.text  # the schema default is silent
        _validated(inpaint=_inpaint(blend_dilation_stage2=7))
    assert "MiniMax H3 ignores inpaint.blend_dilation_stage2=7" in caplog.text


@pytest.mark.parametrize(
    "width, height, expected", [(1280, 768, 20), (1920, 1088, 30)],
)
def test_generate_payload_sends_the_inpaint_block(tmp_path, width, height, expected):
    captured: list[dict] = []
    be = _capturing_backend(captured)
    src = tmp_path / "_inpaint_window.mp4"
    mask = tmp_path / "_inpaint_mask.mp4"
    req = _validated(
        inpaint=_inpaint(blend_dilation_stage2=7, window_start_sec=1.0),
        width=width, height=height, num_frames=124,
    )
    be.generate(req, tmp_path / "job", inpaint_source_path=src, inpaint_mask_path=mask, seed=1)
    (payload,) = captured
    keys = list(payload)
    assert keys.index("inpaint") == keys.index("output_path") - 1
    assert "outpaint" not in payload
    # 1 step: floor(1 * max(W, H) / 64 + 0.5). No stage 2, no window start
    # (the app has already cut the window), no canvas_* (width / height are
    # the canvas).
    assert payload["inpaint"] == {
        "source_path": str(src),
        "mask_path": str(mask),
        "audio_strength": 0.5,
        "feather_px": expected,
    }
    assert isinstance(payload["inpaint"]["audio_strength"], float)
    assert (payload["width"], payload["height"]) == (width, height)


def test_generate_inpaint_needs_both_cuts(tmp_path):
    be = _capturing_backend([])
    req = _validated(inpaint=_inpaint())
    with pytest.raises(RuntimeError, match="inpaint"):
        be.generate(req, tmp_path / "job", seed=1)
    with pytest.raises(RuntimeError, match="inpaint"):
        be.generate(req, tmp_path / "job", inpaint_source_path=tmp_path / "s.mp4", seed=1)


def test_inpaint_constraints_are_published_on_h3_only():
    assert h3.REQUEST_RULES.constraints()["inpaint"] == {
        "audio_strength": {"min": 0.0, "max": 1.0, "step": 0.05, "default": 0.5},
        "blend_dilation_stage1": {"min": 0, "max": 15, "step": 1, "default": 1},
    }
    assert "inpaint" not in engines.request_constraints("ltx")
    assert "inpaint" not in engines.request_constraints("ltx25")


@pytest.mark.parametrize(
    "inpaint, message",
    [
        ({"mask_video_id": "mask-1", "source_video_id": "vid-1"},
         "inpaint.source_video_id is only accepted by MiniMax H3"),
        ({"mask_video_id": "mask-1", "audio_strength": 0.5},
         "inpaint.audio_strength is only accepted by MiniMax H3"),
    ],
)
@pytest.mark.parametrize("family", ["ltx", "ltx25"])
def test_ltx_refuses_the_h3_inpaint_fields(family, inpaint, message):
    body = {"inpaint": inpaint, "width": 768, "height": 512}
    if "source_video_id" not in inpaint:
        body.update(reference_video_id="vid-1", loras=_LORAS)
    req = GenerateRequest(prompt=PROMPT, num_frames=121, **body)
    with pytest.raises(APIError) as ei:
        engines.validate_for_family(family, req)
    assert message in str(ei.value.detail)


def _ffmpeg_clip(path: Path, size: str, frames: int, *, audio: bool = False) -> None:
    import shutil  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not on PATH")
    cmd = [shutil.which("ffmpeg"), "-y", "-v", "error", "-f", "lavfi",
           "-i", f"testsrc2=size={size}:rate=24:duration=3"]
    if audio:
        cmd += ["-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-shortest"]
    cmd += ["-frames:v", str(frames), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True, capture_output=True)


def test_mock_inpaint_renders_at_the_source_size_on_the_32_grid(tmp_path):
    """The shared mock's reconciliation on H3's grid: a 304x272 source has
    the 32-grid canvas 320x288 (LTX's 128 grid would say 384x384), and the
    record carries the right / bottom pads up to it."""
    src = tmp_path / "_inpaint_window.mp4"
    mask = tmp_path / "_inpaint_mask.mp4"
    _ffmpeg_clip(src, "304x272", 22)
    _ffmpeg_clip(mask, "304x272", 22)
    be = h3._MockBackendH3.__new__(h3._MockBackendH3)
    assert be._inpaint_canvas_multiple() == 32
    req = _validated(inpaint=_inpaint(), width=320, height=288, num_frames=22)
    assert be._inpaint_render_size(req, mask) == (304, 272)
    bad = _validated(inpaint=_inpaint(), width=384, height=384, num_frames=22)
    with pytest.raises(RuntimeError, match="inpaint geometry mismatch"):
        be._inpaint_render_size(bad, mask)
    record = h3._mock_inpaint_record(req, src, mask)
    assert record["canvas"] == [320, 288] and record["source"] == [304, 272]
    assert record["pads"] == {"left": 0, "right": 16, "top": 0, "bottom": 16}
    assert record["feather_px"] == 5  # floor(1 * 320 / 64 + 0.5)
    assert record["audio_strength"] == 0.5
    assert record["source_had_audio"] is False and record["audio_output"] == "generated"
    assert record["mock"] is True
    assert record["mask_rule"] == h3.INPAINT_MASK_RULE and record["chunk_frames"] == 17
    assert record["cropped_to"] == [304, 272]
    assert set(record) == {
        "canvas", "pads", "source", "mask_rule", "chunk_frames", "chunks", "latent_frames",
        "fixed_tokens_total", "generated_tokens_total", "generated_per_latent_frame",
        "audio_strength", "source_had_audio", "audio_latents_encoded", "audio_output",
        "feather_px", "inject_clean", "self_check", "mask_proof", "cropped_to", "mock",
    }


def test_mock_inpaint_constants_are_the_engines():
    """The adapter's copies of the engine's MASK_RULE / CHUNK_FRAMES (read
    from the engine sources with ``ast``: no engine import on the app side)."""
    import ast  # noqa: PLC0415

    root = Path(__file__).resolve().parents[1] / "engine_h3"

    def _const(file: str, name: str):
        tree = ast.parse((root / file).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in node.targets
            ):
                return ast.literal_eval(node.value)
        raise AssertionError(f"{name} not found in {file}")

    assert h3.INPAINT_MASK_RULE == _const("inpaint_h3.py", "MASK_RULE")
    assert h3.INPAINT_CHUNK_FRAMES == _const("inpaint_geometry.py", "CHUNK_FRAMES")


def test_ltx_mock_keeps_the_128_grid():
    from services.engines.ltx.adapter import _MockBackend  # noqa: PLC0415

    assert _MockBackend.__new__(_MockBackend)._inpaint_canvas_multiple() == 128


# --------------------------------------------------------------------------- #
# 5) HTTP, three families
# --------------------------------------------------------------------------- #


def _activate(client, base_model: str) -> None:
    r = client.post("/api/v1/pipeline/load", json={"base_model": base_model})
    assert r.status_code == 200, r.text
    assert client.app_context.pipeline_manager.active_base_model == base_model


def _base(client, base_id: str) -> dict:
    listing = client.get("/api/v1/models").json()
    return next(b for b in listing["base_models"] if b["id"] == base_id)


def test_models_lists_h3_with_constraints(three_family_client):
    h3_entry = _base(three_family_client, "MiniMaxH3")
    assert h3_entry["engine_family"] == "h3"
    assert h3_entry["display_name"] == "MiniMax H3"
    assert h3_entry["installed"] is True
    assert h3_entry["constraints"] == H3_CONSTRAINTS
    assert h3_entry["unsupported_features"] == list(h3.UNSUPPORTED_FEATURES)
    assert h3_entry["category_order"] == ["transformer", "text_encoder", "video_vae", "audio"]
    assert _base(three_family_client, "LTX23")["constraints"] == LTX_CONSTRAINTS
    assert _base(three_family_client, "LTX25")["constraints"] == LTX_CONSTRAINTS
    # VRAM 16GB mode: open on H3, closed on both LTX.
    assert "vram16_mode" not in h3_entry["unsupported_features"]
    assert "vram16_mode" in _base(three_family_client, "LTX23")["unsupported_features"]
    assert "vram16_mode" in _base(three_family_client, "LTX25")["unsupported_features"]
    # Fused GGUF Dequantization Kernel: hidden on H3 only (台帳 §1-100).
    assert "fused_gguf_dequant_kernel" in h3_entry["unsupported_features"]
    assert "fused_gguf_dequant_kernel" not in _base(three_family_client, "LTX23")["unsupported_features"]


def test_switch_to_h3_runs_the_h3_precheck_and_weight_class_is_null(three_family_client):
    _activate(three_family_client, "MiniMaxH3")
    assert three_family_client.app_context.pipeline_manager.active_engine_family == "h3"
    assert _base(three_family_client, "MiniMaxH3")["transformer_weight_class"] is None
    limits = three_family_client.get("/api/v1/config").json()["limits"]
    # The synthetic descriptor (conftest) carries no ``comfort``, unlike the shipped one.
    assert "h3" not in (limits.get("comfort_budgets") or {})


def _metadata(client, job_id: str) -> dict:
    ctx = client.app_context
    return json.loads((ctx.config.output_dir / job_id / "metadata.json").read_text(encoding="utf-8"))


def test_mock_t2v_over_http(three_family_client):
    _activate(three_family_client, "MiniMaxH3")
    r = three_family_client.post(
        "/api/v1/generate",
        json={"prompt": PROMPT, "width": 640, "height": 384, "num_frames": 124},
    )
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    assert three_family_client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "completed"
    meta = _metadata(three_family_client, job_id)
    assert meta["backend"] == h3.MOCK_BACKEND_H3
    assert meta["request"]["num_inference_steps"] == 20
    assert (meta["request"]["shift_video"], meta["request"]["shift_audio"]) == (12.0, 3.0)
    assert meta["request"]["vram16_mode"] is True  # the H3 default, written back
    assert meta["vram16_mode_used"] is None  # the mock reports no engine facts
    assert "h3" not in meta  # the mock reports no engine facts


def test_mock_i2v_over_http(three_family_client, png_bytes):
    _activate(three_family_client, "MiniMaxH3")
    up = three_family_client.post(
        "/api/v1/upload/image", files={"file": ("first.png", png_bytes, "image/png")}
    )
    image_id = up.json()["image_id"]
    r = three_family_client.post(
        "/api/v1/generate",
        json={
            "prompt": PROMPT,
            "width": 640,
            "height": 384,
            "num_frames": 22,
            "num_inference_steps": 4,
            "shift_video": 6.0,
            # The first frame and a position past the end (snapped to F-1 = 21).
            "conditioning_images": [
                {"image_id": image_id, "frame_idx": 0},
                {"image_id": image_id, "frame_idx": 30},
            ],
        },
    )
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    assert three_family_client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "completed"
    meta = _metadata(three_family_client, job_id)
    assert meta["generation_mode"] == "i2v"
    assert meta["request"]["num_inference_steps"] == 4
    assert (meta["request"]["shift_video"], meta["request"]["shift_audio"]) == (6.0, 3.0)
    # The positions actually used, and no strength (H3 has none: null, not 1.0).
    assert [ci["frame_idx"] for ci in meta["request"]["conditioning_images"]] == [0, 21]
    assert [ci["strength"] for ci in meta["request"]["conditioning_images"]] == [None, None]


@pytest.mark.parametrize(
    "overrides, msg",
    [
        ({"num_frames": 49}, "Value error, num_frames must be 17n+5"),
        ({"frame_rate": 30.0}, "Value error, frame_rate must be 24"),
        ({"num_inference_steps": 60}, "Value error, num_inference_steps must be between 1 and 50"),
        ({"width": 650}, "Value error, width must be a multiple of 32"),
    ],
)
def test_h3_numeric_422_over_http(three_family_client, overrides, msg):
    _activate(three_family_client, "MiniMaxH3")
    body = {"prompt": PROMPT, "width": 640, "height": 384, "num_frames": 124, **overrides}
    r = three_family_client.post("/api/v1/generate", json=body)
    assert r.status_code == 422, r.text
    assert r.json() == {
        "error": {
            "code": "VALIDATION_ERROR",
            "message": "Request validation failed",
            "detail": [{"loc": ["body"], "msg": msg, "type": "value_error"}],
        }
    }


@pytest.mark.parametrize("feature", ["nag", "keyframe_strength", "reference_video"])
def test_h3_refuses_over_http_before_any_lookup(three_family_client, feature):
    _activate(three_family_client, "MiniMaxH3")
    before = len(three_family_client.get("/api/v1/jobs").json())
    body = {"prompt": PROMPT, "width": 640, "height": 384, "num_frames": 124}
    body.update(REQUEST_OVERRIDES_H3[feature])
    r = three_family_client.post("/api/v1/generate", json=body)
    assert r.status_code == 422, r.text
    error = r.json()["error"]
    assert error["code"] == "FEATURE_UNSUPPORTED"
    assert error["detail"].startswith("MiniMax H3 ")
    assert len(three_family_client.get("/api/v1/jobs").json()) == before


def test_h3_accepts_a_vsf_negative_prompt_over_http(three_family_client):
    _activate(three_family_client, "MiniMaxH3")
    body = {
        "prompt": PROMPT, "width": 640, "height": 384, "num_frames": 124,
        "nag_enabled": True, "negative_prompt": "blurry", "neg_method": "vsf",
    }
    r = three_family_client.post("/api/v1/generate", json=body)
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    assert three_family_client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "completed"


def test_h3_accepts_a_vsf_negative_prompt_on_a_chain_over_http(three_family_client):
    _activate(three_family_client, "MiniMaxH3")
    body = {
        "prompt": PROMPT, "width": 640, "height": 384,
        "clips": [{"num_frames": 124}, {"num_frames": 124}, {"num_frames": 124}],
        "nag_enabled": True, "negative_prompt": "blurry", "neg_method": "vsf",
    }
    r = three_family_client.post("/api/v1/generate/chain", json=body)
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    assert three_family_client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "completed"


def _write_h3_lora(path: Path, *, foreign: bool = False) -> Path:
    """A header-only H3 LoRA (kohya underscore names); ``foreign`` adds an
    AdaLN key no H3 target maps (listed as unsupported)."""
    header = {
        "lora_unet_blocks_0_attn_qkv_proj.lora_down.weight": {"dtype": "F32", "shape": [16, 5376], "data_offsets": [0, 0]},
        "lora_unet_blocks_0_attn_qkv_proj.lora_up.weight": {"dtype": "F32", "shape": [21504, 16], "data_offsets": [0, 0]},
    }
    if foreign:
        header["blocks.0.adaLN_modulation.1.lora_A.weight"] = {"dtype": "F32", "shape": [16, 5376], "data_offsets": [0, 0]}
    blob = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + bytes(8))
    return path


def _h3_lora_dir(client) -> Path:
    return Path(client.app_context.config.model.models_dir) / "MiniMaxH3" / "LoRA"


def test_h3_accepts_loras_over_http(three_family_client):
    _write_h3_lora(_h3_lora_dir(three_family_client) / "style-a.safetensors")
    _write_h3_lora(_h3_lora_dir(three_family_client) / "odd.safetensors", foreign=True)
    _activate(three_family_client, "MiniMaxH3")
    r = three_family_client.post(
        "/api/v1/generate",
        json={
            "prompt": PROMPT, "width": 640, "height": 384, "num_frames": 124,
            # An unsupported-format file still runs (display only), and the
            # audio strength is normalised away (no 422).
            "loras": [
                {"name": "style-a", "strength": 0.8, "audio_strength": 0.0},
                {"name": "odd", "strength": 1.0},
            ],
        },
    )
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    assert three_family_client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "completed"
    meta = _metadata(three_family_client, job_id)
    assert [(lo["name"], lo["strength"], lo["audio_strength"]) for lo in meta["request"]["loras"]] == [
        ("style-a", 0.8, None),
        ("odd", 1.0, None),
    ]


def test_h3_unknown_lora_is_404_over_http(three_family_client):
    _activate(three_family_client, "MiniMaxH3")
    r = three_family_client.post(
        "/api/v1/generate",
        json={"prompt": PROMPT, "width": 640, "height": 384, "num_frames": 124, "loras": _LORAS},
    )
    assert r.status_code == 404, r.text
    assert r.json()["error"]["code"] == "LORA_NOT_FOUND"


def test_get_loras_follows_the_base_model(three_family_client, tmp_path):
    from services.lora_registry import make_scope  # noqa: PLC0415

    # The LTX side scans a tmp folder, never the owner's models/LTX23/StyleLoRA.
    ltx_dir = tmp_path / "ltx_loras"
    ltx_dir.mkdir()
    three_family_client.app_context.config.model.lora_dir = ltx_dir.as_posix()
    _write_h3_lora(_h3_lora_dir(three_family_client) / "style-a.safetensors")
    _write_h3_lora(_h3_lora_dir(three_family_client) / "odd.safetensors", foreign=True)
    _activate(three_family_client, "MiniMaxH3")
    body = three_family_client.get("/api/v1/loras").json()
    assert body["lora_dir"] == _h3_lora_dir(three_family_client).as_posix()  # tmp: absolute
    rows = {row["name"]: row for row in body["loras"]}
    assert set(rows) == {"style-a", "odd"}
    assert rows["style-a"]["supported"] is True and rows["style-a"]["unsupported_reason"] is None
    assert rows["odd"]["supported"] is False and rows["odd"]["unsupported_reason"]
    _activate(three_family_client, "LTX23")
    body = three_family_client.get("/api/v1/loras").json()
    # Back on LTX: config.model.lora_dir (here the tmp folder).
    assert body["lora_dir"] == make_scope("ltx", ltx_dir, include_config=True).lora_dir_display
    assert not {"style-a", "odd"} & {row["name"] for row in body["loras"]}


def test_h3_accepts_a_chain_start_image_over_http(three_family_client, png_bytes):
    """台帳 §1-121: clip 0's key frames run on H3 (no ``chain_start_image``
    refusal any more); LTX's 49-frame clips are still a numeric 422."""
    _activate(three_family_client, "MiniMaxH3")
    up = three_family_client.post(
        "/api/v1/upload/image", files={"file": ("first.png", png_bytes, "image/png")}
    )
    image_id = up.json()["image_id"]
    r = three_family_client.post(
        "/api/v1/generate/chain",
        json={
            "prompt": PROMPT,
            "width": 640,
            "height": 384,
            "clips": [
                {"num_frames": 124, "conditioning_images": [{"image_id": image_id, "frame_idx": 0}]},
                {"num_frames": 124},
            ],
        },
    )
    assert r.status_code == 202, r.text
    r = three_family_client.post(
        "/api/v1/generate/chain",
        json={"prompt": PROMPT, "clips": [{"num_frames": 49}, {"num_frames": 49}]},
    )
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "VALIDATION_ERROR"


def test_h3_refuses_a_chain_key_frame_strength_over_http(three_family_client):
    """A key frame's strength is refused as FEATURE_UNSUPPORTED before the image
    lookup (the id does not exist), with the single path's sentence."""
    _activate(three_family_client, "MiniMaxH3")
    r = three_family_client.post(
        "/api/v1/generate/chain",
        json={
            "prompt": PROMPT,
            "width": 640,
            "height": 384,
            "clips": [
                {
                    "num_frames": 124,
                    "conditioning_images": [{"image_id": "nope", "frame_idx": 0, "strength": 0.8}],
                },
                {"num_frames": 124},
            ],
        },
    )
    assert r.status_code == 422, r.text
    error = r.json()["error"]
    assert error["code"] == "FEATURE_UNSUPPORTED"
    assert "'keyframe_strength'" in error["message"]
    assert error["detail"] == h3._refusal_detail("clips", "keyframe_strength")
    assert error["detail"] == "MiniMax H3 にはキーフレームの強度がありません（strength は指定しないでください）。"


def test_ltx_request_shapes_still_pass_on_ltx_after_h3(three_family_client):
    """A round trip H3 -> LTX 2.3: the LTX rules are back (8n+1), steps 8."""
    _activate(three_family_client, "MiniMaxH3")
    _activate(three_family_client, "LTX23")
    r = three_family_client.post(
        "/api/v1/generate", json={"prompt": PROMPT, "width": 672, "height": 384, "num_frames": 124}
    )
    assert r.status_code == 422
    assert r.json()["error"]["detail"][0]["msg"] == "Value error, width must be a multiple of 64"
    r = three_family_client.post(
        "/api/v1/generate", json={"prompt": PROMPT, "width": 640, "height": 384, "num_frames": 124}
    )
    assert r.json()["error"]["detail"][0]["msg"] == "Value error, num_frames must be 8n+1"
    r = three_family_client.post("/api/v1/generate", json={"prompt": PROMPT, "num_frames": 49})
    assert r.status_code == 202, r.text
    meta = _metadata(three_family_client, r.json()["job_id"])
    assert meta["request"]["num_inference_steps"] == 8


def test_precheck_refuses_an_ltx_safetensors_as_the_h3_transformer(three_family_client):
    """A non-H3 safetensors selected as the H3 transformer is MODEL_INCOMPATIBLE
    (the H3FormatError is converted, not a 500)."""
    _activate(three_family_client, "MiniMaxH3")
    models_dir = Path(three_family_client.app_context.config.model.models_dir)
    stray = models_dir / "MiniMaxH3" / "Weights" / "not_h3.safetensors"
    stray.write_bytes(
        (lambda head: len(head).to_bytes(8, "little") + head)(
            json.dumps(
                {"transformer_blocks.0.attn.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}
            ).encode()
        )
        + b"\x00\x00"
    )
    r = three_family_client.post(
        "/api/v1/pipeline/load",
        json={"base_model": "MiniMaxH3", "models": {"transformer": "not_h3"}},
    )
    assert r.status_code == 422, r.text
    error = r.json()["error"]
    assert error["code"] == "MODEL_INCOMPATIBLE"
    assert error["detail"] == "MiniMax H3 の重みファイルとして使えません"


@pytest.mark.parametrize("fmt", ["fp8", "fp8_full", "fp8_noinput", "w4a8", {"fmt": "w4a8", "g": 4, "codebook": False}])
def test_precheck_accepts_fp8_and_w4a8_h3_transformers(three_family_client, fmt):
    """台帳 §1-283: a small fp8 / w4a8 H3 DiT passes the H3 precheck and loads (mock)."""
    from test_h3_format import WIDE, _dit_tensors, _write  # noqa: PLC0415

    _activate(three_family_client, "MiniMaxH3")
    models_dir = Path(three_family_client.app_context.config.model.models_dir)
    t = _dit_tensors(layers=2, refiner=1, fmt_of=lambda layer: fmt if layer.startswith("blocks.") else None, **WIDE)
    _write(models_dir / "MiniMaxH3" / "Weights" / "small_quant.safetensors", t)
    r = three_family_client.post(
        "/api/v1/pipeline/load",
        json={"base_model": "MiniMaxH3", "models": {"transformer": "small_quant"}},
    )
    assert r.status_code == 200, r.text


def test_precheck_refuses_an_unsupported_h3_quant_with_its_reason(three_family_client):
    """A marker this engine cannot run (nvfp4) is MODEL_INCOMPATIBLE with the Japanese reason."""
    from test_h3_format import _dit_tensors, _write  # noqa: PLC0415

    _activate(three_family_client, "MiniMaxH3")
    models_dir = Path(three_family_client.app_context.config.model.models_dir)
    _write(models_dir / "MiniMaxH3" / "Weights" / "nvfp4.safetensors", _dit_tensors(), marker={"format": "nvfp4"})
    r = three_family_client.post(
        "/api/v1/pipeline/load",
        json={"base_model": "MiniMaxH3", "models": {"transformer": "nvfp4"}},
    )
    assert r.status_code == 422, r.text
    error = r.json()["error"]
    assert error["code"] == "MODEL_INCOMPATIBLE"
    assert "format='nvfp4'" in error["detail"]


def test_mock_outpaint_over_http_records_h3_outpaint(three_family_client, tmp_path):
    """The mock end to end: the app cuts the source, the mock records
    ``h3.outpaint`` and pipeline_manager leaves it inside ``metadata["h3"]``."""
    import shutil  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not on PATH")
    src = tmp_path / "op_src.mp4"
    subprocess.run(
        [shutil.which("ffmpeg"), "-y", "-v", "error", "-f", "lavfi",
         "-i", "testsrc2=size=512x256:rate=24:duration=2", "-frames:v", "39",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src)],
        check=True, capture_output=True,
    )
    _activate(three_family_client, "MiniMaxH3")
    up = three_family_client.post(
        "/api/v1/upload/video", files={"file": ("src.mp4", src.read_bytes(), "video/mp4")}
    )
    assert up.status_code == 200, up.text
    vid = up.json()["video_id"]
    r = three_family_client.post(
        "/api/v1/generate",
        json={
            "prompt": PROMPT, "width": 640, "height": 384, "num_frames": 39,
            "outpaint": {"source_video_id": vid, **_OP_PADS, "audio_strength": 0.0},
        },
    )
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    assert three_family_client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "completed"
    meta = _metadata(three_family_client, job_id)
    record = meta["h3"]["outpaint"]
    assert record["canvas"] == [640, 384] and record["source"] == [512, 256]
    assert record["feather_px"] == 10 and record["audio_strength"] == 0.0
    assert record["mock"] is True
    assert meta["request"]["outpaint"]["blend_dilation_stage1"] == 1  # written back
    assert "outpaint" not in meta  # inside h3, not lifted to the top level


def test_h3_block_reaches_metadata_json(three_family_client):
    """The ``outcome.h3`` -> ``metadata["h3"]`` wiring (pipeline_manager), end to
    end on the mock: the outcome is decorated after the mock runs, exactly as
    the LTX 2.5 twin of this test does (tests/test_ltx25_api_guard.py)."""
    _activate(three_family_client, "MiniMaxH3")
    pm = three_family_client.app_context.pipeline_manager
    orig = pm.runner.generate
    block = {"num_inference_steps": 20, "shift_video": 12.0, "phases": {"decode": 1.0}}

    def wrapped(*a, **k):
        outcome = orig(*a, **k)
        outcome.h3 = dict(block)
        return outcome

    pm.runner.generate = wrapped  # type: ignore[method-assign]
    r = three_family_client.post(
        "/api/v1/generate", json={"prompt": PROMPT, "width": 640, "height": 384, "num_frames": 124}
    )
    assert r.status_code == 202, r.text
    meta = _metadata(three_family_client, r.json()["job_id"])
    assert meta["h3"] == block


def test_vram16_oom_guidance_reaches_the_job_error_as_gpu_oom(three_family_client):
    """裁定 47 (a): the engine's VRAM 16GB mode OOM is a RuntimeError whose text
    carries the guidance and "CUDA out of memory"; the app's ``_is_oom`` must
    classify it as ``GPU_OOM`` (503) and keep the guidance in the detail. The
    exception is raised from a wrapped runner, as in the test above."""
    from api.errors import gpu_oom
    from api.models import JobStatus
    from services.pipeline_manager import _is_oom

    guidance = (
        "VRAM 16GB mode でも GPU メモリが足りません (CUDA out of memory)。"
        "解像度かフレーム数を下げるか、VRAM 16GB mode を切ってください"
    )
    exc = RuntimeError(guidance)
    assert _is_oom(exc)
    err = gpu_oom(job_id="j", detail=str(exc))
    assert (err.code, err.status_code) == ("GPU_OOM", 503)
    assert "VRAM 16GB mode を切ってください" in err.detail

    _activate(three_family_client, "MiniMaxH3")
    pm = three_family_client.app_context.pipeline_manager

    def boom(*a, **k):
        raise RuntimeError(guidance)

    pm.runner.generate = boom  # type: ignore[method-assign]
    r = three_family_client.post(
        "/api/v1/generate", json={"prompt": PROMPT, "width": 640, "height": 384, "num_frames": 124}
    )
    assert r.status_code == 202, r.text
    job = three_family_client.app_context.job_store.get(r.json()["job_id"])
    assert job.status == JobStatus.failed
    assert job.error.startswith("GPU_OOM:")
    assert "解像度かフレーム数を下げるか、VRAM 16GB mode を切ってください" in job.error


# --------------------------------------------------------------------------- #
# 6) the chain (台帳 §1-106, 裁定 84): scope, numeric rules, payload, HTTP
# --------------------------------------------------------------------------- #

import h3_chain_math  # noqa: E402  (the repository-root geometry, torch-free)


def _chain(**overrides) -> GenerateChainRequest:
    body: dict = {
        "prompt": PROMPT,
        "width": 640,
        "height": 384,
        "clips": [{"num_frames": 124}, {"num_frames": 124, "prompt": "waves crash"}, {"num_frames": 124}],
    }
    body.update(overrides)
    return GenerateChainRequest(**body)


def _validated_chain(**overrides) -> GenerateChainRequest:
    chain = _chain(**overrides)
    engines.validate_chain_for_family("h3", chain)
    return chain


_CHAIN_CLASSIFICATIONS = {
    "422 (CHAIN_REJECT_TABLE)": lambda: {f for f, _feat, _p in h3.CHAIN_REJECT_TABLE},
    "ignored (CHAIN_IGNORED_FIELDS)": lambda: set(h3.CHAIN_IGNORED_FIELDS),
    "honoured (CHAIN_HONOURED_FIELDS)": lambda: set(h3.CHAIN_HONOURED_FIELDS),
    "governed (CHAIN_GOVERNED_FIELDS)": lambda: set(h3.CHAIN_GOVERNED_FIELDS),
}

#: The chain fields allowed in two tables: honoured AND refused in part
#: (``clips``: the prompts, lengths, key frames and references run, a
#: key frame's strength does not; ``nag_enabled``: the VSF method runs, the NAG
#: method does not).
_ALLOWED_CHAIN_OVERLAP = {"clips", "nag_enabled"}


def test_the_four_chain_tables_together_are_exactly_the_chain_schema():
    classified: set[str] = set()
    for produce in _CHAIN_CLASSIFICATIONS.values():
        classified |= produce()
    fields = set(GenerateChainRequest.model_fields)
    assert not fields - classified, (
        "GenerateChainRequest gained field(s) the MiniMax H3 adapter says nothing "
        f"about: {sorted(fields - classified)}"
    )
    assert not classified - fields, f"unknown field(s): {sorted(classified - fields)}"


def test_the_four_chain_tables_overlap_only_on_the_allowed_fields():
    seen: dict[str, str] = {}
    overlaps: set[str] = set()
    for label, produce in _CHAIN_CLASSIFICATIONS.items():
        for field in produce():
            if field in seen:
                overlaps.add(field)
            seen[field] = label
    assert overlaps == _ALLOWED_CHAIN_OVERLAP
    refused = {f for f, _feat, _p in h3.CHAIN_REJECT_TABLE}
    assert _ALLOWED_CHAIN_OVERLAP <= refused & set(h3.CHAIN_HONOURED_FIELDS)


def test_every_chain_governor_is_itself_refused():
    refused = {f for f, _feat, _p in h3.CHAIN_REJECT_TABLE}
    for field, governor in h3.CHAIN_GOVERNED_FIELDS.items():
        assert governor in refused, f"{field} is governed by {governor}, which is not refused"


def test_chain_honoured_fields_are_read_by_generate_chain():
    source = inspect.getsource(h3._RealBackendH3.generate_chain)
    # ``prompt`` is read through shared_prompt() / clip_prompt(i).
    for field in h3.CHAIN_HONOURED_FIELDS - {
        "embed_mp4_metadata",
        "prompt",
        "dynamic_prompts_enabled",
        "dynamic_prompts_link_seed",
        "dynamic_prompts_write_template",
    }:
        assert f"chain.{field}" in source, f"{field} is declared honoured but never read"
    assert "chain.shared_prompt()" in source and "chain.clip_prompt(i)" in source


def test_chain_ignored_fields_are_really_not_read_by_generate_chain():
    source = inspect.getsource(h3._RealBackendH3.generate_chain)
    for field in h3.CHAIN_IGNORED_FIELDS:
        assert f"chain.{field}" not in source


#: One request per chain reject-table row (keyed by FEATURE).
CHAIN_OVERRIDES_H3: dict[str, dict] = {
    "a2v": {"source_audio": {"audio_id": "aud-1"}},
    "end_source": {"end_source": {"video_id": "vid-1", "context_frames": 72}},
    "reference_video": {"reference_video_id": "vid-1", "loras": _LORAS},
    "nag": {"nag_enabled": True, "negative_prompt": "blurry"},
    "two_stage_hq": {"pipeline": "two_stage_hq"},
    "guidance_scale": {"guidance_scale": 3.0},
    "prune_vaed": {"vae_mode": "prune_vaed"},
    "keep_resident_embeddings": {"keep_resident_embeddings": True},
    "keyframe_strength": {
        "clips": [
            {"num_frames": 124, "conditioning_images": [{**_IMG, "strength": 0.5}]},
            {"num_frames": 124},
        ]
    },
}


def test_the_chain_fixture_covers_every_chain_refusal():
    assert set(CHAIN_OVERRIDES_H3) == {feat for _f, feat, _p in h3.CHAIN_REJECT_TABLE}


@pytest.mark.parametrize("feature", list(CHAIN_OVERRIDES_H3))
def test_every_chain_refusal_raises_feature_unsupported_naming_h3(feature):
    chain = _chain(**CHAIN_OVERRIDES_H3[feature])
    fired = [feat for _f, feat, pred in h3.CHAIN_REJECT_TABLE if pred(chain)]
    assert fired == [feature]
    with pytest.raises(APIError) as ei:
        engines.reject_chain("h3", chain)
    assert ei.value.code == "FEATURE_UNSUPPORTED"
    assert f"'{feature}'" in ei.value.message
    assert "MiniMax H3" in ei.value.detail


def test_chain_accepts_a_vsf_negative_prompt():
    engines.reject_chain("h3", _chain(nag_enabled=True, negative_prompt="blurry", neg_method="vsf"))


@pytest.mark.parametrize("method", [{"neg_method": "nag"}, {}], ids=["explicit-nag", "default"])
def test_chain_nag_method_is_refused_as_nag(method):
    chain = _chain(nag_enabled=True, negative_prompt="blurry", **method)
    assert chain.neg_method == "nag"
    with pytest.raises(APIError) as ei:
        engines.reject_chain("h3", chain)
    err = ei.value
    assert err.code == "FEATURE_UNSUPPORTED" and err.status_code == 422
    assert "'nag'" in err.message
    # The single path's sentence: the same fact, the same words.
    assert err.detail == h3._refusal_detail("nag_enabled", "nag")


def test_every_chain_refusal_is_published():
    """A name the 422 uses must be in ``unsupported_features``, or a control
    stays open that always fails."""
    assert {feat for _f, feat, _p in h3.CHAIN_REJECT_TABLE} <= set(h3.UNSUPPORTED_FEATURES)
    assert {feat for _f, feat, _p in h3.REJECT_TABLE} <= set(h3.UNSUPPORTED_FEATURES)


def test_chain_defaults_are_written_back():
    chain = _validated_chain()
    assert (chain.num_inference_steps, chain.shift_video, chain.shift_audio) == (20, 12.0, 3.0)
    assert isinstance(chain.num_inference_steps, int)
    assert chain.vram16_mode is True
    # The schema default stays LTX's 8 (LTX's payload and stored request).
    assert GenerateChainRequest.model_fields["num_inference_steps"].default == 8


def test_chain_explicit_values_are_kept_including_an_explicit_8():
    chain = _validated_chain(num_inference_steps=8, shift_video=5.5, shift_audio=2.0, vram16_mode=False)
    assert (chain.num_inference_steps, chain.shift_video, chain.shift_audio) == (8, 5.5, 2.0)
    assert chain.vram16_mode is False


def test_chain_lora_audio_strength_is_nulled():
    chain = _validated_chain(loras=[{"name": "turbo", "strength": 1.0, "audio_strength": 0.0}])
    assert chain.loras[0].audio_strength is None


def test_chain_constraints_publish_the_geometrys_choices():
    chain = engines.request_constraints("h3")["chain"]
    assert chain["overlap_frames"] == h3_chain_math.H3_CHAIN_OVERLAP_FRAMES
    for published, choices in (
        (chain["overlap_pixel_frames"], h3_chain_math.H3_CHAIN_OVERLAP_CHOICES),
        (chain["source_video"]["context_frames"], h3_chain_math.H3_CHAIN_CONTEXT_CHOICES),
    ):
        assert tuple(range(published["min"], published["max"] + 1, published["step"])) == choices
    assert "chain" not in engines.request_constraints("ltx")
    assert "chain" not in engines.request_constraints("ltx25")


@pytest.mark.parametrize(
    "overrides, message",
    [
        # Request-wide fields: once, with the single path's message.
        ({"width": 650}, "width must be a multiple of 32"),
        ({"height": 400}, "height must be a multiple of 32"),
        ({"frame_rate": 30.0}, "frame_rate must be 24"),
        ({"num_inference_steps": 60}, "num_inference_steps must be between 1 and 50"),
        ({"shift_video": 25.0}, "shift_video must be between 1 and 20"),
        ({"shift_audio": 0.5}, "shift_audio must be between 1 and 20"),
        # A clip's own num_frames: prefixed with the clip.
        (
            {"clips": [{"num_frames": 124}, {"num_frames": 121}]},
            "clips[1]: num_frames must be 17n+5",
        ),
        # The timeline (h3_chain_math): clip 2 onward needs a new latent past the overlap.
        # (The total cap 11,544 is out of reach here: 24 clips x 481 frames = 11,038.)
        (
            {"clips": [{"num_frames": 124}, {"num_frames": 22}]},
            "clips[1]: num_frames must be at least 39 (overlap 22 + one grid step)",
        ),
        # A clip-length violation and a request-wide one together: the
        # request-wide one comes first.
        (
            {"clips": [{"num_frames": 124}, {"num_frames": 121}], "width": 650},
            "width must be a multiple of 32",
        ),
    ],
)
def test_chain_violations(overrides, message):
    with pytest.raises(APIError) as ei:
        _validated_chain(**overrides)
    err = ei.value
    assert err.code == "VALIDATION_ERROR" and err.status_code == 422
    assert err.detail == [{"loc": ["body"], "msg": f"Value error, {message}", "type": "value_error"}]


def test_chain_clip_two_onward_needs_39_frames():
    with pytest.raises(APIError) as ei:
        _validated_chain(clips=[{"num_frames": 124}, {"num_frames": 22}])
    assert ei.value.code == "VALIDATION_ERROR"
    assert "at least 39 " in ei.value.detail[0]["msg"]
    _validated_chain(clips=[{"num_frames": 22}, {"num_frames": 39}, {"num_frames": 39}])


def test_chain_cap_is_the_ltx_cap():
    from api.models import MAX_CHAIN_TOTAL_PIXEL_FRAMES

    assert h3_chain_math.H3_CHAIN_MAX_TOTAL_FRAMES == MAX_CHAIN_TOTAL_PIXEL_FRAMES


GOLDEN_CHAIN_KEYS_H3 = [
    "op",
    "prompt",
    "seed",
    "width",
    "height",
    "frame_rate",
    "num_inference_steps",
    "shift_video",
    "shift_audio",
    "loras",
    "attention_backend",
    "block_swap_prefetch",
    "vram16_mode",
    "output_path",
    "clips",
]

CHAIN_DONE_EVENT = {
    **DONE_EVENT,
    "num_frames": 328,
    "h3": {"phases": {"clips": [{"encode": 1.0}], "decode": {"seconds": 2.0}}, "loras": []},
    "chain": {
        **h3_chain_math.compute_h3_chain_layout([124, 124, 124]).to_dict(),
        "seeds": [42, 43, 44],
        "clips": [
            {
                "prompt_sha256": "ab" * 32,
                "seconds": {"encode": 1.0, "denoise": 100.0},
                "latents_sha256": {"video": "cd" * 32, "audio": "ef" * 32},
                "head_equals_prev_tail": i > 0 or None,
            }
            for i in range(3)
        ],
        "h3": {"overlap_frames": 22, "inject_clean": 1.0, "decode": "once"},
    },
}


def test_generate_chain_payload_golden(tmp_path):
    captured: list[dict] = []
    be = _capturing_backend(captured, CHAIN_DONE_EVENT)
    be.generate_chain(_validated_chain(), tmp_path / "job", seed=42)
    payload = captured[0]
    assert list(payload) == GOLDEN_CHAIN_KEYS_H3
    assert payload["op"] == "generate_chain"
    assert payload["prompt"] == PROMPT
    # Each clip's prompt is the shared one with the clip's own appended (§1-110).
    assert payload["clips"] == [
        {"prompt": PROMPT, "num_frames": 124},
        {"prompt": f"{PROMPT} waves crash", "num_frames": 124},
        {"prompt": PROMPT, "num_frames": 124},
    ]
    assert (payload["num_inference_steps"], payload["shift_video"], payload["shift_audio"]) == (20, 12.0, 3.0)
    assert payload["vram16_mode"] is True
    assert payload["loras"] == []
    for absent in ("num_frames", "images", "source_audio", "references", "keep_resident"):
        assert absent not in payload
    assert be.read_calls == [{"chain": True, "prefix": "chain", "one_stage": True}]


def test_generate_chain_payload_keep_resident_and_loras(tmp_path):
    captured: list[dict] = []
    be = _capturing_backend(captured, CHAIN_DONE_EVENT)
    lora = types.SimpleNamespace(path=tmp_path / "turbo.safetensors", strength=1.0, audio_strength=None)
    be.generate_chain(
        _validated_chain(keep_resident=True, loras=[{"name": "turbo", "strength": 1.0}]),
        tmp_path / "job", seed=42, lora_paths=[lora],
    )
    payload = captured[0]
    assert list(payload) == GOLDEN_CHAIN_KEYS_H3 + ["keep_resident"]
    assert payload["loras"] == [{"path": str(tmp_path / "turbo.safetensors"), "strength": 1.0}]


#: The V2V payload: the plain golden plus the input video's tail after ``clips``.
GOLDEN_CHAIN_KEYS_H3_V2V = GOLDEN_CHAIN_KEYS_H3 + ["source"]


def test_generate_chain_payload_v2v_golden(tmp_path):
    captured: list[dict] = []
    be = _capturing_backend(captured, CHAIN_DONE_EVENT)
    chain = _validated_chain(
        source_video={"video_id": "vid-1"},
        clips=[{"num_frames": 56}, {"num_frames": 39}],
    )
    tail = tmp_path / "job" / "_source_tail.mp4"
    be.generate_chain(
        chain, tmp_path / "job", seed=42,
        source_tail_path=tail, source_context_frames=chain.source_video.context_frames,
    )
    payload = captured[0]
    assert list(payload) == GOLDEN_CHAIN_KEYS_H3_V2V
    assert payload["source"] == {"path": str(tail), "context_frames": 22}
    assert all(list(clip) == ["prompt", "num_frames"] for clip in payload["clips"])
    # keep_resident still rides after it, only when True.
    captured.clear()
    be.generate_chain(
        _validated_chain(source_video={"video_id": "vid-1"}, keep_resident=True,
                         clips=[{"num_frames": 56}, {"num_frames": 39}]),
        tmp_path / "job", seed=42, source_tail_path=tail, source_context_frames=22,
    )
    assert list(captured[0]) == GOLDEN_CHAIN_KEYS_H3_V2V + ["keep_resident"]


def test_generate_chain_payload_sends_the_chosen_overlap_and_context(tmp_path):
    """``overlap_frames`` rides only when it is not 22; ``source`` carries the request's own context."""
    captured: list[dict] = []
    be = _capturing_backend(captured, CHAIN_DONE_EVENT)

    def payload(**overrides) -> dict:
        captured.clear()
        chain = _validated_chain(**overrides)
        source = chain.source_video
        be.generate_chain(
            chain, tmp_path / "job", seed=42,
            source_tail_path=None if source is None else tmp_path / "tail.mp4",
            source_context_frames=None if source is None else source.context_frames,
        )
        return captured[0]

    sent = payload(overlap_pixel_frames=39, source_video={"video_id": "vid-1", "context_frames": 73})
    assert list(sent) == GOLDEN_CHAIN_KEYS_H3 + ["overlap_frames", "source"]
    assert sent["overlap_frames"] == 39 and sent["source"]["context_frames"] == 73
    assert payload(overlap_pixel_frames=5)["overlap_frames"] == 5
    assert payload(overlap_pixel_frames=22) == payload()


def test_generate_chain_v2v_needs_the_cut_tail(tmp_path):
    captured: list[dict] = []
    be = _capturing_backend(captured, CHAIN_DONE_EVENT)
    chain = _validated_chain(source_video={"video_id": "vid-1"}, clips=[{"num_frames": 39}])
    with pytest.raises(RuntimeError, match="no source tail"):
        be.generate_chain(chain, tmp_path / "job", seed=1, source_context_frames=22)
    assert captured == []


#: The Retake payload (台帳 §1-123): the plain golden plus the app-cut window
#: and the middle's audio Strength after ``clips``; the 22-frame bands are not sent.
GOLDEN_CHAIN_KEYS_H3_RETAKE = GOLDEN_CHAIN_KEYS_H3 + ["retake"]


def _retake_chain(**retake):
    return _validated_chain(
        clips=[{"num_frames": 124}],
        retake={"video_id": "vid-1", "window_start_sec": 0.0, **retake},
    )


def test_generate_chain_payload_retake_golden(tmp_path):
    captured: list[dict] = []
    be = _capturing_backend(captured, CHAIN_DONE_EVENT)
    window = tmp_path / "job" / "_retake_window.mp4"
    be.generate_chain(_retake_chain(audio_strength=0.25), tmp_path / "job", seed=42,
                      retake_window_path=window)
    payload = captured[0]
    assert list(payload) == GOLDEN_CHAIN_KEYS_H3_RETAKE
    assert payload["retake"] == {"path": str(window), "audio_strength": 0.25}
    assert payload["clips"] == [{"prompt": PROMPT, "num_frames": 124}]
    # An omitted Strength rides as the published default.
    captured.clear()
    be.generate_chain(_retake_chain(), tmp_path / "job", seed=42, retake_window_path=window)
    assert captured[0]["retake"] == {"path": str(window), "audio_strength": 0.5}


def test_generate_chain_retake_needs_the_cut_window(tmp_path):
    captured: list[dict] = []
    be = _capturing_backend(captured, CHAIN_DONE_EVENT)
    with pytest.raises(RuntimeError, match="no retake window"):
        be.generate_chain(_retake_chain(), tmp_path / "job", seed=1)
    assert captured == []


def test_generate_chain_payload_sends_the_vsf_negative_prompt(tmp_path):
    """The single path's ``nag`` block (台帳 §1-127), after ``clips`` / ``source`` /
    ``retake`` and before ``keep_resident``; only with ``nag_enabled``."""
    captured: list[dict] = []
    be = _capturing_backend(captured, CHAIN_DONE_EVENT)
    vsf = {"nag_enabled": True, "negative_prompt": "blurry", "neg_method": "vsf", "vsf_scale": 3}
    be.generate_chain(_validated_chain(**vsf), tmp_path / "job", seed=42)
    payload = captured[0]
    assert list(payload) == GOLDEN_CHAIN_KEYS_H3 + ["nag"]
    assert payload["nag"] == {"negative_prompt": "blurry", "method": "vsf", "vsf_scale": 3.0}
    assert isinstance(payload["nag"]["vsf_scale"], float)
    # keep_resident still rides last, only when True.
    captured.clear()
    be.generate_chain(_validated_chain(keep_resident=True, **vsf), tmp_path / "job", seed=42)
    assert list(captured[0]) == GOLDEN_CHAIN_KEYS_H3 + ["nag", "keep_resident"]
    # A retake carries it the same way (clip 0 is the retake's one clip).
    captured.clear()
    window = tmp_path / "job" / "_retake_window.mp4"
    chain = _validated_chain(
        clips=[{"num_frames": 124}],
        retake={"video_id": "vid-1", "window_start_sec": 0.0},
        **vsf,
    )
    be.generate_chain(chain, tmp_path / "job", seed=42, retake_window_path=window)
    assert list(captured[0]) == GOLDEN_CHAIN_KEYS_H3_RETAKE + ["nag"]
    assert captured[0]["nag"] == {"negative_prompt": "blurry", "method": "vsf", "vsf_scale": 3.0}
    # A negative prompt without nag_enabled is inert: no key.
    captured.clear()
    be.generate_chain(_validated_chain(negative_prompt="blurry"), tmp_path / "job", seed=42)
    assert list(captured[0]) == GOLDEN_CHAIN_KEYS_H3


def test_validate_chain_retake_writes_the_h3_defaults_back():
    chain = _retake_chain()
    assert (chain.retake.head_px, chain.retake.tail_px) == (22, 22)
    assert chain.retake.audio_strength == h3.REQUEST_RULES.retake_audio_strength.default == 0.5
    assert _retake_chain(head_px=22, tail_px=22, audio_strength=1.0).retake.audio_strength == 1.0


@pytest.mark.parametrize(
    "retake, message",
    [
        ({"head_px": 25}, "retake.head_px must be 22 on MiniMax H3"),
        ({"tail_px": 24}, "retake.tail_px must be 22 on MiniMax H3"),
        ({"regenerate_audio": False}, "use retake.audio_strength=1.0 to keep the original audio"),
    ],
)
def test_validate_chain_retake_refusals(retake, message):
    with pytest.raises(APIError) as ei:
        _retake_chain(**retake)
    assert ei.value.status_code == 422
    assert message in ei.value.detail[0]["msg"]


def test_generate_chain_payload_clip0_images_golden(tmp_path):
    captured: list[dict] = []
    be = _capturing_backend(captured, CHAIN_DONE_EVENT)
    first, middle = tmp_path / "first.png", tmp_path / "middle.png"
    chain = _validated_chain(
        clips=[
            {
                "num_frames": 124,
                "conditioning_images": [
                    {"image_id": "img-1", "frame_idx": 0},
                    {"image_id": "img-2", "frame_idx": 60},
                ],
                "references": [{"kind": "picture", "id": "img-3", "slot": 1}],
            },
            {"num_frames": 124},
        ]
    )
    pic = tmp_path / "pic.png"
    be.generate_chain(
        chain, tmp_path / "job", seed=42,
        clip_conditioning_paths=[[first, middle], []], clip_reference_paths=[[pic], []],
    )
    payload = captured[0]
    assert list(payload) == GOLDEN_CHAIN_KEYS_H3
    clip0, clip1 = payload["clips"]
    assert list(clip0) == ["prompt", "num_frames", "images", "references"]
    assert clip0["images"] == [
        {"path": str(first), "frame_idx": 0},
        {"path": str(middle), "frame_idx": 60},
    ]
    assert list(clip1) == ["prompt", "num_frames"]


@pytest.mark.parametrize("overlap, first_frame", [(None, 22), (39, 39)])
def test_generate_chain_payload_images_on_a_later_clip(tmp_path, overlap, first_frame):
    # A position in the overlap, 0 included, moves to the frame after it; the
    # overlap is the resolved one when the request leaves it out.
    captured: list[dict] = []
    be = _capturing_backend(captured, CHAIN_DONE_EVENT)
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    chain = _validated_chain(
        overlap_pixel_frames=overlap,
        clips=[
            {"num_frames": 124},
            {"num_frames": 124, "conditioning_images": [_IMG, {"image_id": "img-2", "frame_idx": 500}]},
        ],
    )
    be.generate_chain(chain, tmp_path / "job", seed=42, clip_conditioning_paths=[[], [a, b]])
    clip0, clip1 = captured[0]["clips"]
    assert list(clip0) == ["prompt", "num_frames"]
    assert clip1["images"] == [{"path": str(a), "frame_idx": first_frame}, {"path": str(b), "frame_idx": 123}]


def test_chain_key_frames_are_snapped_as_on_the_single_path():
    # H3's grid is every frame: a position past the end becomes F-1, and two
    # images on one position are refused with the clip's prefix.
    chain = _validated_chain(
        clips=[
            {"num_frames": 124, "conditioning_images": [_IMG, {"image_id": "img-2", "frame_idx": 500}]},
            {"num_frames": 124},
        ]
    )
    assert [ci.frame_idx for ci in chain.clips[0].conditioning_images] == [0, 123]
    assert [ci.strength for ci in chain.clips[0].conditioning_images] == [None, None]
    with pytest.raises(APIError) as ei:
        _validated_chain(
            clips=[
                {"num_frames": 124, "conditioning_images": [_IMG, {"image_id": "img-2", "frame_idx": 0}]},
                {"num_frames": 124},
            ]
        )
    assert ei.value.detail[0]["msg"] == (
        "Value error, clips[0]: two conditioning images at frame_idx 0 "
        "(the start frame can only be set once)"
    )


@pytest.mark.parametrize("overlap, context", [(39, 22), (22, 39)])
def test_chain_overlap_and_context_are_kept(overlap, context):
    chain = _validated_chain(
        overlap_pixel_frames=overlap, source_video={"video_id": "vid-1", "context_frames": context}
    )
    assert (chain.overlap_pixel_frames, chain.source_video.context_frames) == (overlap, context)


@pytest.mark.parametrize("source", [None, {"video_id": "vid-1"}])
def test_chain_overlap_and_context_omitted_are_22(source):
    chain = _validated_chain(source_video=source)
    assert chain.overlap_pixel_frames == 22
    assert source is None or chain.source_video.context_frames == 22


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"overlap_pixel_frames": 21}, "overlap_pixel_frames must be one of 5, 22, 39 (21)"),
        (
            {"source_video": {"video_id": "vid-1", "context_frames": 21}},
            "source_video.context_frames must be one of 22, 39, 56, 73 on MiniMax H3 (21)",
        ),
        (
            {"overlap_pixel_frames": 39, "clips": [{"num_frames": 124}],
             "retake": {"video_id": "vid-1", "window_start_sec": 0.0}},
            "overlap_pixel_frames must be 22 with a retake (its fixed head and tail; got 39)",
        ),
        # A clip must reach past its fixed head: the context's on clip 0, the overlap's from clip 1 on.
        (
            {"source_video": {"video_id": "vid-1"}, "clips": [{"num_frames": 22}]},
            "clips[0]: num_frames must be at least 39 (source context 22 + one grid step)",
        ),
        (
            {"source_video": {"video_id": "vid-1", "context_frames": 73}, "clips": [{"num_frames": 73}]},
            "clips[0]: num_frames must be at least 90 (source context 73 + one grid step)",
        ),
        (
            {"overlap_pixel_frames": 39, "clips": [{"num_frames": 39}, {"num_frames": 39}]},
            "clips[1]: num_frames must be at least 56 (overlap 39 + one grid step)",
        ),
    ],
)
def test_chain_overlap_and_context_refusals(overrides, message):
    with pytest.raises(APIError) as ei:
        _validated_chain(**overrides)
    assert ei.value.code == "VALIDATION_ERROR"
    assert ei.value.detail == [{"loc": ["body"], "msg": f"Value error, {message}", "type": "value_error"}]


_V2V_LAYOUT = h3_chain_math.compute_h3_chain_layout([56, 39], source_video=True)

#: The worker's ``done`` for a V2V chain: ``chain.v2v`` (the LTX chain's sixteen
#: keys) after ``h3``, as engine_h3/chain_h3.py places it.
CHAIN_DONE_EVENT_V2V = {
    **DONE_EVENT,
    "num_frames": _V2V_LAYOUT.total_frames,
    "h3": {"phases": {"clips": [{"encode": 1.0}], "decode": {"seconds": 2.0}}, "loras": []},
    "chain": {
        **{k: v for k, v in _V2V_LAYOUT.to_dict().items() if k != "v2v"},
        "seeds": [42, 43],
        "clips": [
            {"prompt_sha256": "ab" * 32, "seconds": None, "latents_sha256": None,
             "head_equals_prev_tail": True}
            for _ in range(2)
        ],
        "h3": {"overlap_frames": 22, "inject_clean": 1.0, "decode": "once"},
        "v2v": {
            **_V2V_LAYOUT.to_dict()["v2v"],
            "context_frames": 22,
            "freeze_ka": 37,
            "trimmed_px": 22,
            "trimmed_audio_samples": 29333,
            "audio_fade_in_samples": 960,
            "source_had_audio": True,
            "audio_head_frozen": True,
            "decoded_frames_px": _V2V_LAYOUT.total_frames,
            "audio_handle_filename": "output_audio_handle.wav",
            "handle_context_seconds": round(22 / 24, 6),
        },
    },
}


def test_generate_chain_relays_the_v2v_block(tmp_path):
    be = _capturing_backend([], CHAIN_DONE_EVENT_V2V)
    chain = _validated_chain(
        source_video={"video_id": "vid-1"}, clips=[{"num_frames": 56}, {"num_frames": 39}]
    )
    out = be.generate_chain(
        chain, tmp_path / "job", seed=42,
        source_tail_path=tmp_path / "tail.mp4", source_context_frames=22,
    )
    cm = out.chain_metadata
    assert cm["v2v"] == CHAIN_DONE_EVENT_V2V["chain"]["v2v"]
    assert len(cm["v2v"]) == 16
    assert cm["v2v"]["new_frames_px"] == _V2V_LAYOUT.total_frames - 22
    assert cm["architecture"] == h3.H3_CHAIN_ARCHITECTURE


def test_generate_chain_relays_the_done_event(tmp_path):
    be = _capturing_backend([], CHAIN_DONE_EVENT)
    out = be.generate_chain(_validated_chain(), tmp_path / "job", seed=42)
    assert out.generation_mode == "chain"
    assert out.backend == h3.REAL_BACKEND_H3
    assert out.vram16_mode_used == "on"
    assert out.attention_used == "sdpa"
    cm = out.chain_metadata
    assert cm["total_px"] == 328
    assert cm["overlap_frames"] == 22 and cm["overlap_strength"] == 1.0
    assert cm["stage2_window"] is None
    # The engine's facts and the chain's own, both under chain["h3"].
    assert cm["h3"]["inject_clean"] == 1.0 and cm["h3"]["decode"] == "once"
    assert cm["h3"]["phases"] == CHAIN_DONE_EVENT["h3"]["phases"]
    assert cm["h3"]["num_inference_steps"] == 20
    # The GPU gates' evidence rides chain["h3"] -> metadata["h3"].
    assert cm["h3"]["clips"] == CHAIN_DONE_EVENT["chain"]["clips"]
    assert cm["h3"]["seeds"] == [42, 43, 44]
    assert cm["h3"]["audio_latent_excess"] == CHAIN_DONE_EVENT["chain"]["audio_latent_excess"]
    assert cm["h3"]["audio_drift_flags"] == CHAIN_DONE_EVENT["chain"]["audio_drift_flags"]
    assert out.h3["phases"] == CHAIN_DONE_EVENT["h3"]["phases"]


def test_generate_chain_crops_on_the_app_side(tmp_path, monkeypatch):
    captured: list[dict] = []
    crops: list[tuple] = []

    def _crop(src, dst, w, h):
        crops.append((Path(src).name, w, h))
        Path(dst).write_bytes(b"\x00" * 8)

    monkeypatch.setattr(h3.video_io, "crop_mp4", _crop)
    be = _capturing_backend(captured, CHAIN_DONE_EVENT)
    out = be.generate_chain(
        _validated_chain(crop_output={"width": 600, "height": 360}), tmp_path / "job", seed=1
    )
    assert Path(captured[0]["output_path"]).name == "_full.mp4"
    assert crops == [("_full.mp4", 600, 360)]
    assert out.output_path.name == "output.mp4"


def test_generate_chain_refuses_as_the_backstop(tmp_path):
    captured: list[dict] = []
    be = _capturing_backend(captured, CHAIN_DONE_EVENT)
    with pytest.raises(APIError):
        be.generate_chain(_chain(nag_enabled=True, negative_prompt="x"), tmp_path / "job", seed=1)
    assert captured == []


def test_mock_chain_over_http(three_family_client):
    """裁定 84 on the mock: 3 clips of 124 -> one 328-frame mp4, H3's geometry
    in metadata, and the bar walking clip by clip on one band."""
    _activate(three_family_client, "MiniMaxH3")
    pm = three_family_client.app_context.pipeline_manager
    orig = pm.runner.generate_chain
    events: list[tuple] = []

    def wrapped(*a, **k):
        inner = k["progress_callback"]

        def cb(step, total, frac, stage=None, **kw):
            events.append((frac, stage, kw.get("clip"), kw.get("clip_count")))
            inner(step, total, frac, stage, **kw)

        k["progress_callback"] = cb
        return orig(*a, **k)

    pm.runner.generate_chain = wrapped  # type: ignore[method-assign]
    r = three_family_client.post(
        "/api/v1/generate/chain",
        json={
            "prompt": PROMPT,
            "width": 640,
            "height": 384,
            "clips": [{"num_frames": 124}, {"num_frames": 124}, {"num_frames": 124}],
        },
    )
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    job = three_family_client.get(f"/api/v1/jobs/{job_id}").json()
    assert job["status"] == "completed", job
    assert (job["clip"], job["clip_count"]) == (3, 3)

    fracs = [e[0] for e in events]
    assert fracs == sorted(fracs) and fracs[-1] == 1.0
    assert {e[2] for e in events if e[1] == "stage1_denoise"} == {1, 2, 3}
    assert {e[3] for e in events if e[1] == "stage1_denoise"} == {3}

    meta = _metadata(three_family_client, job_id)
    assert meta["backend"] == h3.MOCK_BACKEND_H3
    assert meta["request"]["num_inference_steps"] == 20
    assert meta["request"]["vram16_mode"] is True
    assert meta["chain"]["overlap_frames"] == 22
    assert meta["chain"]["overlap_strength"] == 1.0
    assert meta["chain"]["stage2_window"] is None
    assert meta["chain"]["architecture"] == "h3_masked_av_latent_carry"
    assert meta["chain"]["total_frames"] == 3 * 124 - 2 * 22
    assert meta["chain"]["segment_seam_junctions"] == [123, 225]
    assert meta["h3"]["mock"] is True and meta["h3"]["decode"] == "once"
    # The GPU gates' evidence reaches metadata.json (the mock fabricates no proof).
    assert meta["h3"]["seeds"] == [meta["seed_used"] + i for i in range(3)]
    assert [c["latents_sha256"] for c in meta["h3"]["clips"]] == [None, None, None]
    assert [c["head_equals_prev_tail"] for c in meta["h3"]["clips"]] == [None, None, None]
    assert len({c["prompt_sha256"] for c in meta["h3"]["clips"]}) == 1  # one shared prompt
    assert meta["h3"]["audio_latent_excess"] == h3_chain_math.compute_h3_chain_layout(
        [124, 124, 124]
    ).audio_latent_excess
    assert meta["h3"]["audio_drift_flags"] == [False, False, False]
    assert meta["output"]["duration_seconds"] == round(328 / 24.0, 3)


def test_ltx_chain_metadata_is_unchanged_after_h3(three_family_client):
    """The writer prefers the chain metadata's own overlap / window only when
    it carries them; an LTX mock chain still records the request's."""
    _activate(three_family_client, "MiniMaxH3")
    _activate(three_family_client, "LTX23")
    r = three_family_client.post(
        "/api/v1/generate/chain",
        json={
            "prompt": PROMPT, "width": 384, "height": 256, "overlap_frames": 2,
            "clips": [{"num_frames": 25}, {"num_frames": 25}],
        },
    )
    assert r.status_code == 202, r.text
    meta = _metadata(three_family_client, r.json()["job_id"])
    assert (meta["chain"]["overlap_frames"], meta["chain"]["overlap_strength"]) == (2, 0.5)
    assert meta["chain"]["stage2_window"] == "standard"
    assert meta["chain"]["architecture"] == "masked_av_latent_concat"
    assert meta["request"]["num_inference_steps"] == 8
    # The three H3 fields ride along as null keys (additive).
    assert meta["request"]["vram16_mode"] is None
    assert meta["request"]["shift_video"] is None and meta["request"]["shift_audio"] is None
    assert "h3" not in meta
