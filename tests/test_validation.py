"""Request validation: the schema bounds and defaults, each family's numeric
rules, the keyframe grid, and which modes take an empty prompt (spec 18.2)."""

from __future__ import annotations

import json
import shutil

import pytest
import yaml
from PIL import Image
from pydantic import ValidationError

from api.models import (
    ConditioningImage,
    EndSourceSpec,
    GenerateChainRequest,
    GenerateRequest,
    SourceVideoSpec,
)
from config import MAX_CONDITIONING_IMAGES, LimitsConfig, load_config
from services import video_io
from services.engines import validate_for_family
from services.engines.h3.adapter import REQUEST_RULES as H3_RULES
from services.engines.ltx.request_rules import LTX_REQUEST_RULES

#: The smallest valid body of each schema.
MINIMAL = {
    GenerateRequest: {"prompt": "test"},
    GenerateChainRequest: {"prompt": "test", "clips": [{"num_frames": 25}, {"num_frames": 25}]},
}
both_schemas = pytest.mark.parametrize("model", list(MINIMAL), ids=["single", "chain"])


def _activate(client, base_model: str) -> None:
    r = client.post("/api/v1/pipeline/load", json={"base_model": base_model})
    assert r.status_code == 200, r.text


def _metadata(client, response) -> dict:
    """The metadata.json of the job ``response`` started, once it completed."""
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    assert client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "completed"
    path = client.app_context.config.output_dir / job_id / "metadata.json"
    return json.loads(path.read_text(encoding="utf-8"))


# ─────────────────────────────────────────────────────────────────────────────
# Schema defaults, and the chain's copy into the per-clip request
# ─────────────────────────────────────────────────────────────────────────────

#: The clients send a field only when it differs from the default, so a moved
#: default would silently run a job with another setting.
DEFAULTS = {
    "nag_enabled": False,
    "nag_scale": 11.0,
    "nag_tau": 2.5,
    "nag_alpha": 0.25,
    "neg_method": "nag",
    "vsf_scale": 1.5,
    "attention_backend": "sage",
    "block_swap_prefetch": True,
    "fused_gguf_dequant_kernel": True,
    "vae_mode": "default",
    "embed_mp4_metadata": True,
    "vram16_mode": None,
    "keep_resident": False,
    "keep_resident_embeddings": False,
    "keep_reference_latents": False,
    "keep_text_conditioning": False,
    "te_combined_read": False,
}


def _settings(request: GenerateRequest | GenerateChainRequest) -> dict:
    return {field: getattr(request, field) for field in DEFAULTS}


@both_schemas
def test_an_omitted_setting_is_the_default(model):
    assert _settings(model(**MINIMAL[model])) == DEFAULTS


@pytest.mark.parametrize(
    "field, value",
    [
        ("attention_backend", "sdpa"),
        ("block_swap_prefetch", False),
        ("fused_gguf_dequant_kernel", False),
        ("vae_mode", "prune_vaed"),
        ("embed_mp4_metadata", False),
        ("vram16_mode", False),
        ("keep_resident", True),
        ("keep_resident_embeddings", True),
        ("keep_reference_latents", True),
        ("keep_text_conditioning", True),
        ("te_combined_read", True),
    ],
)
def test_the_chain_copies_each_setting_into_the_clip_request(field, value):
    """The copy is the job's stored request: a dropped field fails nothing and
    the record claims the default. NAG / VSF: tests/test_chain.py."""
    chain = GenerateChainRequest(**MINIMAL[GenerateChainRequest], **{field: value})
    assert _settings(chain.to_clip_request(0)) == {**DEFAULTS, field: value}


# ─────────────────────────────────────────────────────────────────────────────
# Schema bounds
# ─────────────────────────────────────────────────────────────────────────────


def _keyframes(count: int) -> list[dict]:
    return [{"image_id": f"image-{i}", "frame_idx": i * 8} for i in range(count)]


def _refusal(model, sent: dict) -> list[tuple]:
    with pytest.raises(ValidationError) as excinfo:
        model(**MINIMAL[model], **sent)
    return [(e["loc"], e["msg"]) for e in excinfo.value.errors()]


@pytest.mark.parametrize(
    "sent",
    [
        pytest.param({"num_frames": 481}, id="481_frames"),  # 20 s at 24 fps
        pytest.param({"num_frames": 121, "conditioning_images": _keyframes(10)}, id="10_images"),
    ],
)
def test_exactly_the_cap_is_accepted_on_ltx(sent):
    validate_for_family("ltx", GenerateRequest(**MINIMAL[GenerateRequest], **sent))  # no raise


@pytest.mark.parametrize(
    "sent, loc, message",
    [
        pytest.param(
            {"num_frames": 489}, ("num_frames",), "Input should be less than or equal to 481",
            id="489_frames",
        ),
        pytest.param(
            {"num_frames": 121, "conditioning_images": _keyframes(11)}, (),
            "Value error, at most 10 conditioning images are supported",
            id="11_images",
        ),
    ],
)
def test_one_step_over_the_cap_is_refused(sent, loc, message):
    assert _refusal(GenerateRequest, sent) == [(loc, message)]


@both_schemas
@pytest.mark.parametrize(
    "field, value, bound",
    [
        ("nag_scale", 0.5, "greater than or equal to 1"),
        ("nag_tau", 0.5, "greater than or equal to 1"),
        ("nag_alpha", 1.5, "less than or equal to 1"),
        ("vsf_scale", -0.1, "greater than or equal to 0"),
        ("vsf_scale", 10.1, "less than or equal to 10"),
    ],
    ids=["nag_scale", "nag_tau", "nag_alpha", "vsf_scale_low", "vsf_scale_high"],
)
def test_the_negative_prompt_knobs_have_a_range(model, field, value, bound):
    assert _refusal(model, {field: value}) == [((field,), f"Input should be {bound}")]


# ─────────────────────────────────────────────────────────────────────────────
# LTX's numeric rules through POST /generate: a 422 shaped exactly like pydantic's
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("base_model", ["LTX23", "LTX25"])
@pytest.mark.parametrize(
    "sent, message",
    [
        # 544 and 288 are multiples of 32 but not of 64.
        pytest.param({"width": 544}, "width must be a multiple of 64", id="width"),
        pytest.param({"height": 288}, "height must be a multiple of 64", id="height"),
        pytest.param({"num_frames": 120}, "num_frames must be 8n+1", id="num_frames"),
        pytest.param(
            {"num_inference_steps": 20}, "distilled pipeline requires num_inference_steps=8", id="steps"
        ),
        pytest.param(
            {"guidance_scale": 3.0}, "distilled pipeline requires guidance_scale=1.0", id="cfg"
        ),
        # The schema's own rule, for the shape the ones above have to match.
        pytest.param(
            {"crop_output": {"width": 600, "height": 300}}, "crop_output.width must be <= width", id="crop"
        ),
    ],
)
def test_the_ltx_422_body_is_pinned(two_family_client, base_model, sent, message):
    _activate(two_family_client, base_model)
    r = two_family_client.post("/api/v1/generate", json={"prompt": "test", **sent})
    assert r.status_code == 422
    assert r.json() == {
        "error": {
            "code": "VALIDATION_ERROR",
            "message": "Request validation failed",
            "detail": [{"loc": ["body"], "msg": f"Value error, {message}", "type": "value_error"}],
        }
    }


def test_feature_scope_now_answers_before_the_numeric_rules_on_ltx25(two_family_client):
    """A body that breaks both (two_stage_hq, not 8n+1) hears about the feature."""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate",
        json={"prompt": "test", "num_frames": 50, "pipeline": "two_stage_hq"},
    )
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "FEATURE_UNSUPPORTED"


@pytest.mark.parametrize("base_model", ["LTX23", "LTX25"])
def test_omitted_steps_are_recorded_as_8_on_ltx(two_family_client, base_model):
    _activate(two_family_client, base_model)
    r = two_family_client.post("/api/v1/generate", json={"prompt": "test", "num_frames": 17})
    meta = _metadata(two_family_client, r)
    assert meta["request"]["num_inference_steps"] == 8
    assert meta["request"]["shift_video"] is None and meta["request"]["shift_audio"] is None
    assert "h3" not in meta


# ─────────────────────────────────────────────────────────────────────────────
# Keyframes: each family's grid, duplicates and default strength
# ─────────────────────────────────────────────────────────────────────────────


def _images(*frames: int, strength: float | None = None) -> list[ConditioningImage]:
    return [
        ConditioningImage(image_id=f"i{k}", frame_idx=f, strength=strength)
        for k, f in enumerate(frames)
    ]


def test_conditioning_images_snapping_into_the_same_frame_rejected(client):
    """The duplicate rule reaches the endpoint, before the image ids are looked up."""
    r = client.post(
        "/api/v1/generate",
        json={
            "prompt": "test",
            "conditioning_images": [
                {"image_id": "image-a", "frame_idx": 10},
                {"image_id": "image-b", "frame_idx": 12},
            ],
        },
    )
    assert r.status_code == 422
    assert "frame_idx 10 and 12 both snap to frame 9" in r.text


def test_frame_idx_snap_and_clamp_math():
    # frame_idx 0 stays 0 (latent-replace start frame). Every other keyframe
    # snaps to the 8n+1 latent-frame-START grid via (f-1)//8*8+1, then clamps to
    # [1, num_frames-8] (ComfyUI LTXVAddGuide.get_latent_index). Hand-verified.
    def snapped(idx: int, num_frames: int = 49) -> int:
        images = _images(idx)
        assert LTX_REQUEST_RULES.normalize_keyframes(images, num_frames) is None
        return images[0].frame_idx

    assert snapped(0) == 0  # start frame, unchanged (latent-replace path)
    assert snapped(1) == 1  # (0)//8*8+1
    assert snapped(8) == 1  # (7)//8*8+1 -> last-latent-start below 8
    assert snapped(10) == 9  # (9)//8*8+1
    assert snapped(16) == 9  # (15)//8*8+1
    assert snapped(24) == 17  # (23)//8*8+1
    assert snapped(48) == 41  # (47)//8*8+1 = last start pixel for num_frames=49
    assert snapped(100, num_frames=49) == 41  # snap 97 clamped to num_frames-8=41
    assert snapped(100, num_frames=9) == 1  # F=9: the first and the last grid point are both 1


def test_ltx_normalize_keyframes_duplicate_messages():
    assert LTX_REQUEST_RULES.normalize_keyframes(_images(10, 12), 49) == (
        "conditioning_images: frame_idx 10 and 12 both snap to frame 9 (positions must be distinct)"
    )
    assert LTX_REQUEST_RULES.normalize_keyframes(_images(0, 0), 49) == (
        "two conditioning images at frame_idx 0 (the start frame can only be set once)"
    )
    assert LTX_REQUEST_RULES.normalize_keyframes(_images(10, 12), 49, where="clips[0]: ").startswith(
        "clips[0]: conditioning_images: frame_idx 10 and 12"
    )
    # Behind a carried-over head there is no start frame to name.
    assert LTX_REQUEST_RULES.normalize_keyframes(_images(0, 0), 49, lower=17) == (
        "conditioning_images: frame_idx 0 and 0 both snap to frame 17 (positions must be distinct)"
    )


@pytest.mark.parametrize(
    "rules, num_frames, lower, raws, expected",
    [
        (LTX_REQUEST_RULES, 49, 17, (0, 1, 16, 17, 24, 25, 100), (17, 17, 17, 17, 17, 25, 41)),
        # The shortest clip a 3-latent overlap leaves: its last position is the first one too.
        (LTX_REQUEST_RULES, 25, 17, (0, 24), (17, 17)),
        (H3_RULES, 39, 22, (0, 21, 22, 23, 38, 500), (22, 22, 22, 23, 38, 38)),
    ],
    ids=["ltx", "ltx_shortest", "h3"],
)
def test_normalize_keyframes_behind_a_carried_over_head(rules, num_frames, lower, raws, expected):
    snapped = []
    for raw in raws:
        images = _images(raw)
        assert rules.normalize_keyframes(images, num_frames, lower=lower) is None
        snapped.append(images[0].frame_idx)
    assert tuple(snapped) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [(0, 0), (1, 1), (5, 5), (60, 60), (122, 122), (123, 123), (124, 123), (500, 123)],
)
def test_h3_normalize_keyframes_any_frame_up_to_the_last(raw, expected):
    # H3 (step 1, offset 0): every frame 0..F-1 stays as sent; F and above
    # become F-1 (F = 124 here).
    images = _images(raw)
    assert H3_RULES.normalize_keyframes(images, 124) is None
    assert images[0].frame_idx == expected


def test_keyframes_snap_in_validate_for_family_not_in_the_schema():
    req = GenerateRequest(prompt="test", conditioning_images=_images(5))
    assert req.conditioning_images[0].frame_idx == 5
    validate_for_family("ltx", req)
    assert req.conditioning_images[0].frame_idx == 1


def test_omitted_strength_is_the_family_default():
    ltx = GenerateRequest(prompt="test", conditioning_images=_images(0, 24))
    assert [ci.strength for ci in ltx.conditioning_images] == [None, None]
    validate_for_family("ltx", ltx)
    assert [ci.strength for ci in ltx.conditioning_images] == [0.8, 0.8]

    explicit = GenerateRequest(prompt="test", conditioning_images=_images(0, strength=0.5))
    validate_for_family("ltx", explicit)
    assert explicit.conditioning_images[0].strength == 0.5

    h3 = GenerateRequest(
        prompt="x", width=640, height=384, num_frames=124, conditioning_images=_images(0, 123)
    )
    validate_for_family("h3", h3)
    assert [ci.strength for ci in h3.conditioning_images] == [None, None]
    assert [ci.frame_idx for ci in h3.conditioning_images] == [0, 123]


# ─────────────────────────────────────────────────────────────────────────────
# The limits GET /config publishes, against config.yaml
# ─────────────────────────────────────────────────────────────────────────────


def test_config_publishes_the_keyframe_cap(client):
    # The clients build their keyframe UI from GET /config, so the cap they see
    # must BE the contract constant.
    r = client.get("/api/v1/config")
    assert r.status_code == 200
    published = r.json()["limits"]["max_conditioning_images"]
    assert published == MAX_CONDITIONING_IMAGES == 10


def test_stale_config_max_conditioning_images_is_ignored():
    """利用者の config.yaml は git 管理外で git pull しても更新されないため、
    そこに残った古い 5 が読まれない（computed_field が常に勝つ）ことを確かめる。
    """
    limits = LimitsConfig.model_validate({"max_conditioning_images": 5})
    assert limits.max_conditioning_images == MAX_CONDITIONING_IMAGES


def test_config_yaml_context_frame_caps_change_only_the_published_value(tmp_path):
    """config.yaml の V2V・素材（末尾）の上限は配信値だけを変え、サーバーの検査は
    config.py の既定値（api/models.py の _LIMITS_DEFAULTS）で行う。
    """
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"limits": {"end_context_frames_max": 144, "v2v_context_frames_max": 153}}),
        encoding="utf-8",
    )
    limits = load_config(cfg_path).limits
    assert (limits.end_context_frames_max, limits.v2v_context_frames_max) == (144, 153)
    with pytest.raises(ValueError, match="<= 136"):
        EndSourceSpec(video_id="vid", context_frames=144)
    with pytest.raises(ValueError, match="<= 145"):
        SourceVideoSpec(video_id="vid", context_frames=153)


# ─────────────────────────────────────────────────────────────────────────────
# Empty prompt: LTX's Inpainting and Retake take "", every other LTX mode and
# every MiniMax H3 mode refuse it
# ─────────────────────────────────────────────────────────────────────────────


def _register_in_outpainting_lora(client, tmp_path) -> None:
    from test_inpaint_api import _control_safetensors

    lora_path = tmp_path / "in-outpainting.safetensors"
    _control_safetensors(lora_path)
    registry = client.app_context.lora_registry
    registry.registry["in-outpainting"] = lora_path.as_posix()
    registry.rescan()


def _upload_test_mp4(client, path, *, frames: int) -> str:
    video_io.encode_frames_to_mp4(
        [Image.new("RGB", (320, 256), (40, 120, 180))] * frames, path, frame_rate=24.0
    )
    r = client.post(
        "/api/v1/upload/video", files={"file": (path.name, path.read_bytes(), "video/mp4")}
    )
    assert r.status_code == 200, r.text
    return r.json()["video_id"]


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not on PATH",
)
@pytest.mark.parametrize("base_model", ["LTX23", "LTX25"])
def test_ltx_inpaint_and_retake_accept_empty_prompt_and_keep_nag_guard(
    two_family_client, tmp_path, base_model
):
    client = two_family_client
    _activate(client, base_model)
    _register_in_outpainting_lora(client, tmp_path)
    src_id = _upload_test_mp4(client, tmp_path / "src.mp4", frames=73)
    mask_id = _upload_test_mp4(client, tmp_path / "mask.mp4", frames=9)
    inpaint = {
        "prompt": "", "width": 384, "height": 256, "num_frames": 9,
        "reference_video_id": src_id,
        "loras": [{"name": "in-outpainting", "strength": 1.0}],
        "inpaint": {"mask_video_id": mask_id, "window_start_sec": 0.0},
    }
    retake = {
        "prompt": "", "width": 256, "height": 128,
        "clips": [{"num_frames": 73}],  # the shortest window a retake takes
        "retake": {"video_id": src_id, "window_start_sec": 0.0, "regenerate_audio": True},
    }
    for path, model, body in (
        ("generate", GenerateRequest, inpaint),
        ("generate/chain", GenerateChainRequest, retake),
    ):
        meta = _metadata(client, client.post(f"/api/v1/{path}", json=body))
        assert meta["request"]["prompt"] == "", path
        # NAG still needs its negative_prompt, and only that.
        for negative in ("", "   "):
            r = client.post(
                f"/api/v1/{path}", json={**body, "nag_enabled": True, "negative_prompt": negative}
            )
            assert r.status_code == 422, path
            assert "nag_enabled requires a non-empty negative_prompt" in r.text
        model(**body, nag_enabled=True, negative_prompt="blurry")  # no raise


@pytest.mark.parametrize(
    "path, body",
    [
        pytest.param("generate", {}, id="t2v"),
        pytest.param(
            "generate",
            {
                "width": 768, "height": 384, "num_frames": 25,
                "reference_video_id": "vid",
                "loras": [{"name": "in-outpainting", "strength": 1.0}],
                "outpaint": {"pad_left": 128, "pad_right": 128, "pad_top": 64, "pad_bottom": 64},
            },
            id="outpaint",
        ),
        pytest.param("generate/chain", {"clips": [{"num_frames": 25}, {"num_frames": 25}]}, id="chain"),
    ],
)
def test_ltx_t2v_outpaint_and_normal_chain_reject_empty_prompt(client, path, body):
    r = client.post(f"/api/v1/{path}", json={**body, "prompt": ""})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "VALIDATION_ERROR"
    assert "prompt must not be empty" in r.text


#: mode -> (endpoint, body, whether the schema itself lets "" through).
H3_MODES = {
    "t2v": ("generate", {"width": 256, "height": 160, "num_frames": 22}, False),
    "outpaint": (
        "generate",
        {
            "width": 384, "height": 320, "num_frames": 22,
            "outpaint": {
                "pad_left": 64, "pad_right": 64, "pad_top": 32, "pad_bottom": 32,
                "source_video_id": "vid",
            },
        },
        False,
    ),
    "inpaint": (
        "generate",
        {
            "width": 320, "height": 288, "num_frames": 22,
            "inpaint": {"source_video_id": "vid", "mask_video_id": "mask"},
        },
        True,
    ),
    "chain": (
        "generate/chain",
        {"width": 256, "height": 160, "clips": [{"num_frames": 22}, {"num_frames": 39}]},
        False,
    ),
    # The shared prompt is empty: a clip's own prompt does not save the others.
    "chain_with_one_clip_prompt": (
        "generate/chain",
        {
            "width": 256, "height": 160,
            "clips": [{"num_frames": 22, "prompt": "a cat"}, {"num_frames": 39}],
        },
        False,
    ),
    "retake": (
        "generate/chain",
        {
            "width": 256, "height": 160, "clips": [{"num_frames": 73}],
            "retake": {"video_id": "vid", "window_start_sec": 0.0},
        },
        True,
    ),
}


@pytest.mark.parametrize("bad_prompt", ["", "   "], ids=["empty", "blank"])
def test_h3_rejects_empty_and_whitespace_prompt_across_all_modes(three_family_client, bad_prompt):
    _activate(three_family_client, "MiniMaxH3")
    for mode, (path, body, schema_passes) in H3_MODES.items():
        r = three_family_client.post(f"/api/v1/{path}", json={**body, "prompt": bad_prompt})
        assert r.status_code == 422, (mode, r.text)
        assert r.json()["error"]["code"] == "VALIDATION_ERROR", mode
        # The schema refuses "" alone; what it lets through is the H3 rule's.
        whose = " on MiniMax H3" if schema_passes or bad_prompt else ""
        assert f"prompt must not be empty{whose}" in r.text, mode
    assert three_family_client.get("/api/v1/jobs").json() == []
