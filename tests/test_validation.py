"""GenerateRequest validation (spec 18.2)."""

from __future__ import annotations

import json as _json

import pytest as _pytest


BASE = {
    "prompt": "test",
    "num_inference_steps": 8,
    "guidance_scale": 1.0,
    "pipeline": "distilled",
}


def test_width_not_multiple_of_64(client):
    # 544 is a multiple of 32 but NOT 64 -> rejected (two-stage distilled needs ÷64).
    r = client.post("/api/v1/generate", json={**BASE, "width": 544, "height": 512, "num_frames": 121})
    assert r.status_code == 422
    assert "multiple of 64" in r.text


def test_height_not_multiple_of_64(client):
    # 288 (the old minimal height) is ÷32 but not ÷64 -> rejected.
    r = client.post("/api/v1/generate", json={**BASE, "width": 512, "height": 288, "num_frames": 49})
    assert r.status_code == 422
    assert "multiple of 64" in r.text


def test_num_frames_not_8n_plus_1(client):
    r = client.post("/api/v1/generate", json={**BASE, "width": 960, "height": 576, "num_frames": 120})
    assert r.status_code == 422
    assert "8n+1" in r.text


def test_num_frames_at_cap_accepted(client):
    # 481 = 8*60+1 = 20s@24fps: new cap, 8n+1 -> accepted (202, async job).
    r = client.post("/api/v1/generate", json={**BASE, "width": 512, "height": 320, "num_frames": 481})
    assert r.status_code == 202


def test_num_frames_above_cap_rejected(client):
    # 489 = 8*61+1: valid 8n+1 but > 481 cap -> rejected by the le= bound.
    r = client.post("/api/v1/generate", json={**BASE, "width": 512, "height": 320, "num_frames": 489})
    assert r.status_code == 422


def test_num_frames_within_cap_but_not_8n_plus_1_rejected(client):
    # 480 <= 481 cap but not 8n+1 -> still rejected.
    r = client.post("/api/v1/generate", json={**BASE, "width": 512, "height": 320, "num_frames": 480})
    assert r.status_code == 422
    assert "8n+1" in r.text


# ─────────────────────────────────────────────────────────────────────────────
# MiniMax H3 第 2 弾 (2b): the three LTX rules (÷64, 8n+1, distilled 8 steps /
# CFG 1.0) moved from the pydantic validator to LTX's REQUEST_RULES, applied by
# services.engines.validate_for_family after the feature scope. The 422 must be
# the one pydantic used to produce, byte for byte — code, message, and a
# ``detail`` list of one ``{loc: ["body"], msg: "Value error, ...", type:
# "value_error"}`` — and an omitted step count must still record 8.
# ─────────────────────────────────────────────────────────────────────────────

def _value_error(msg: str) -> dict:
    return {
        "error": {
            "code": "VALIDATION_ERROR",
            "message": "Request validation failed",
            "detail": [{"loc": ["body"], "msg": f"Value error, {msg}", "type": "value_error"}],
        }
    }


_MOVED_RULES = [
    ({"width": 544, "height": 512, "num_frames": 121}, "width must be a multiple of 64"),
    ({"width": 512, "height": 288, "num_frames": 49}, "height must be a multiple of 64"),
    ({"width": 960, "height": 576, "num_frames": 120}, "num_frames must be 8n+1"),
    (
        {"width": 512, "height": 320, "num_frames": 49, "num_inference_steps": 20},
        "distilled pipeline requires num_inference_steps=8",
    ),
    (
        {"width": 512, "height": 320, "num_frames": 49, "guidance_scale": 3.0},
        "distilled pipeline requires guidance_scale=1.0",
    ),
]


@_pytest.mark.parametrize("body, msg", _MOVED_RULES)
def test_moved_ltx_rules_keep_the_pydantic_422_on_ltx23(client, body, msg):
    r = client.post("/api/v1/generate", json={"prompt": "test", **body})
    assert r.status_code == 422
    assert r.json() == _value_error(msg)


def test_the_moved_422_has_the_shape_of_a_pydantic_one(client):
    """A rule that STAYED in the schema (crop_output) answers in the very same
    shape — the moved ones are indistinguishable from it."""
    r = client.post(
        "/api/v1/generate",
        json={"prompt": "test", "width": 512, "height": 320, "crop_output": {"width": 600, "height": 300}},
    )
    assert r.status_code == 422
    assert r.json() == _value_error("crop_output.width must be <= width")


def _activate(client, base_model: str) -> None:
    r = client.post("/api/v1/pipeline/load", json={"base_model": base_model})
    assert r.status_code == 200, r.text


@_pytest.mark.parametrize("body, msg", _MOVED_RULES)
def test_moved_ltx_rules_keep_the_pydantic_422_on_ltx25(two_family_client, body, msg):
    _activate(two_family_client, "LTX25")
    r = two_family_client.post("/api/v1/generate", json={"prompt": "test", **body})
    assert r.status_code == 422
    assert r.json() == _value_error(msg)


def test_feature_scope_now_answers_before_the_numeric_rules_on_ltx25(two_family_client):
    """The recorded order change: LTX 2.5 with two_stage_hq AND an 8n+1
    violation used to be VALIDATION_ERROR (pydantic ran first); the numeric
    rules now run after the feature scope, so it is FEATURE_UNSUPPORTED."""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate",
        json={"prompt": "test", "num_frames": 50, "pipeline": "two_stage_hq"},
    )
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "FEATURE_UNSUPPORTED"


@_pytest.mark.parametrize("base_model", ["LTX23", "LTX25"])
def test_omitted_steps_are_recorded_as_8_on_ltx(two_family_client, base_model):
    _activate(two_family_client, base_model)
    r = two_family_client.post("/api/v1/generate", json={"prompt": "test", "num_frames": 17})
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    assert two_family_client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "completed"
    ctx = two_family_client.app_context
    meta = _json.loads((ctx.config.output_dir / job_id / "metadata.json").read_text(encoding="utf-8"))
    assert meta["request"]["num_inference_steps"] == 8
    assert meta["request"]["shift_video"] is None and meta["request"]["shift_audio"] is None
    assert "h3" not in meta


def test_the_schema_alone_no_longer_judges_the_ltx_grid():
    """GenerateRequest itself accepts a 17n+5 / ÷32 body: the grid is the
    family's, checked once the family is known."""
    from api.models import GenerateRequest

    req = GenerateRequest(prompt="test", width=640, height=384, num_frames=124)
    assert req.num_inference_steps is None


def test_too_many_conditioning_images(client):
    # ELEVEN images (all otherwise valid) exceeds the cap of 10 -> rejected.
    r = client.post(
        "/api/v1/generate",
        json={
            **BASE,
            "width": 512,
            "height": 320,
            "num_frames": 49,
            "conditioning_images": [
                {"image_id": f"image-{i}", "frame_idx": i * 8, "strength": 0.8}
                for i in range(11)
            ],
        },
    )
    assert r.status_code == 422
    assert "at most 10" in r.text


def _upload(client, png_bytes) -> str:
    up = client.post("/api/v1/upload/image", files={"file": ("k.png", png_bytes, "image/png")})
    assert up.status_code == 200, up.text
    return up.json()["image_id"]


def test_five_conditioning_images_accepted(client, png_bytes):
    # Exactly 5 keyframes at 0,8,16,24,32 (real uploaded images) -> accepted (202).
    ids = [_upload(client, png_bytes) for _ in range(5)]
    r = client.post(
        "/api/v1/generate",
        json={
            **BASE,
            "width": 512,
            "height": 320,
            "num_frames": 49,
            "conditioning_images": [
                {"image_id": iid, "frame_idx": i * 8, "strength": 0.8}
                for i, iid in enumerate(ids)
            ],
        },
    )
    assert r.status_code == 202


def test_ten_conditioning_images_accepted(client, png_bytes):
    # The cap itself: 10 keyframes at 0,8,16,...,72 (real uploaded images).
    # They snap to 0,1,9,...,65 -- all distinct, all inside num_frames=121.
    ids = [_upload(client, png_bytes) for _ in range(10)]
    r = client.post(
        "/api/v1/generate",
        json={
            **BASE,
            "width": 512,
            "height": 320,
            "num_frames": 121,
            "conditioning_images": [
                {"image_id": iid, "frame_idx": i * 8, "strength": 0.8}
                for i, iid in enumerate(ids)
            ],
        },
    )
    assert r.status_code == 202, r.text


def test_conditioning_images_snapping_into_the_same_frame_rejected(client):
    # 10 and 12 both snap to frame 9 -> two keyframes would land on one latent
    # position. Rejected structurally, BEFORE the image ids are looked up (so
    # dummy ids are enough here).
    r = client.post(
        "/api/v1/generate",
        json={
            **BASE,
            "width": 512,
            "height": 320,
            "num_frames": 49,
            "conditioning_images": [
                {"image_id": "image-a", "frame_idx": 10, "strength": 0.8},
                {"image_id": "image-b", "frame_idx": 12, "strength": 0.8},
            ],
        },
    )
    assert r.status_code == 422
    assert "frame_idx 10 and 12 both snap to frame 9" in r.text


def test_two_conditioning_images_at_frame_zero_rejected(client):
    # frame_idx 0 is the start frame (latent-replace path); it can only be
    # claimed once, so a second 0 is its own message.
    r = client.post(
        "/api/v1/generate",
        json={
            **BASE,
            "width": 512,
            "height": 320,
            "num_frames": 49,
            "conditioning_images": [
                {"image_id": "image-a", "frame_idx": 0, "strength": 0.8},
                {"image_id": "image-b", "frame_idx": 0, "strength": 0.8},
            ],
        },
    )
    assert r.status_code == 422
    assert "two conditioning images at frame_idx 0" in r.text


def test_distinct_snapped_positions_still_accepted(client, png_bytes):
    # False-positive guard for the duplicate check: 9 and 17 are already on the
    # grid and stay distinct after snapping -> accepted.
    ids = [_upload(client, png_bytes) for _ in range(2)]
    r = client.post(
        "/api/v1/generate",
        json={
            **BASE,
            "width": 512,
            "height": 320,
            "num_frames": 49,
            "conditioning_images": [
                {"image_id": ids[0], "frame_idx": 9, "strength": 0.8},
                {"image_id": ids[1], "frame_idx": 17, "strength": 0.8},
            ],
        },
    )
    assert r.status_code == 202, r.text


def test_multi_keyframe_accepted(client, png_bytes):
    # 3 keyframes at 0,24,48 (all on-grid, in range for num_frames=49) -> accepted.
    ids = [_upload(client, png_bytes) for _ in range(3)]
    r = client.post(
        "/api/v1/generate",
        json={
            **BASE,
            "width": 512,
            "height": 320,
            "num_frames": 49,
            "conditioning_images": [
                {"image_id": ids[0], "frame_idx": 0, "strength": 0.8},
                {"image_id": ids[1], "frame_idx": 24, "strength": 0.8},
                {"image_id": ids[2], "frame_idx": 48, "strength": 0.8},
            ],
        },
    )
    assert r.status_code == 202


def test_frame_idx_nonzero_accepted_and_snapped(client, png_bytes):
    # A single image with a non-zero, off-grid frame_idx is now ACCEPTED
    # (server snaps it to the 8n+1 latent-frame-start grid) rather than rejected.
    iid = _upload(client, png_bytes)
    r = client.post(
        "/api/v1/generate",
        json={
            **BASE,
            "width": 512,
            "height": 320,
            "num_frames": 49,
            "conditioning_images": [{"image_id": iid, "frame_idx": 10, "strength": 0.8}],
        },
    )
    assert r.status_code == 202


def test_frame_idx_snap_and_clamp_math():
    # Pure unit test of the official snap+clamp math (LTX's REQUEST_RULES), no
    # HTTP layer. frame_idx 0 stays 0 (latent-replace start frame). Every other
    # keyframe snaps to the 8n+1 latent-frame-START grid via (f-1)//8*8+1, then
    # clamps to [1, num_frames-8] (num_frames=49 -> last start = 41). Matches
    # ComfyUI LTXVAddGuide.get_latent_index. Each value hand-verified.
    from api.models import ConditioningImage
    from services.engines.ltx.request_rules import LTX_REQUEST_RULES

    def snapped(idx: int, num_frames: int = 49) -> int:
        images = [ConditioningImage(image_id="a", frame_idx=idx, strength=0.8)]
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


def _images(*frames: int, strength: float | None = None):
    from api.models import ConditioningImage

    return [ConditioningImage(image_id=f"i{k}", frame_idx=f, strength=strength) for k, f in enumerate(frames)]


def test_ltx_normalize_keyframes_duplicate_messages():
    from services.engines.ltx.request_rules import LTX_REQUEST_RULES

    assert LTX_REQUEST_RULES.normalize_keyframes(_images(10, 12), 49) == (
        "conditioning_images: frame_idx 10 and 12 both snap to frame 9 (positions must be distinct)"
    )
    assert LTX_REQUEST_RULES.normalize_keyframes(_images(0, 0), 49) == (
        "two conditioning images at frame_idx 0 (the start frame can only be set once)"
    )
    assert LTX_REQUEST_RULES.normalize_keyframes(_images(10, 12), 49, where="clips[0]: ").startswith(
        "clips[0]: conditioning_images: frame_idx 10 and 12"
    )


@_pytest.mark.parametrize(
    "raw, expected",
    [(0, 0), (1, 1), (5, 5), (60, 60), (122, 122), (123, 123), (124, 123), (500, 123)],
)
def test_h3_normalize_keyframes_any_frame_up_to_the_last(raw, expected):
    # H3 (step 1, offset 0): every frame 0..F-1 stays as sent; F and above
    # become F-1 (F = 124 here).
    from services.engines.h3.adapter import REQUEST_RULES as H3_RULES

    images = _images(raw)
    assert H3_RULES.normalize_keyframes(images, 124) is None
    assert images[0].frame_idx == expected


def test_h3_normalize_keyframes_duplicate_messages():
    from services.engines.h3.adapter import REQUEST_RULES as H3_RULES

    assert H3_RULES.normalize_keyframes(_images(123, 200), 124) == (
        "conditioning_images: frame_idx 123 and 200 both snap to frame 123 (positions must be distinct)"
    )
    assert H3_RULES.normalize_keyframes(_images(0, 0), 124) == (
        "two conditioning images at frame_idx 0 (the start frame can only be set once)"
    )


def test_keyframes_snap_in_validate_for_family_not_in_the_schema():
    from api.models import GenerateRequest
    from services.engines import validate_for_family

    req = GenerateRequest(**BASE, width=512, height=320, num_frames=49, conditioning_images=_images(5))
    assert req.conditioning_images[0].frame_idx == 5  # the schema no longer snaps
    validate_for_family("ltx", req)
    assert req.conditioning_images[0].frame_idx == 1


def test_validate_for_family_snaps_after_the_numeric_rules():
    # The frame grid is judged first: a bad num_frames is named, not a snap.
    from api.models import GenerateRequest
    from services.engines import validate_for_family

    req = GenerateRequest(**BASE, width=512, height=320, num_frames=50, conditioning_images=_images(10, 12))
    with _pytest.raises(Exception) as excinfo:
        validate_for_family("ltx", req)
    assert "num_frames must be 8n+1" in str(excinfo.value.detail)


def test_omitted_strength_is_the_family_default():
    from api.models import GenerateRequest
    from services.engines import validate_for_family

    ltx = GenerateRequest(**BASE, width=512, height=320, num_frames=49, conditioning_images=_images(0, 24))
    assert [ci.strength for ci in ltx.conditioning_images] == [None, None]
    validate_for_family("ltx", ltx)
    assert [ci.strength for ci in ltx.conditioning_images] == [0.8, 0.8]

    explicit = GenerateRequest(
        **BASE, width=512, height=320, num_frames=49, conditioning_images=_images(0, strength=0.5)
    )
    validate_for_family("ltx", explicit)
    assert explicit.conditioning_images[0].strength == 0.5

    h3 = GenerateRequest(
        prompt="x", width=640, height=384, num_frames=124, frame_rate=24.0,
        conditioning_images=_images(0, 123),
    )
    validate_for_family("h3", h3)
    assert [ci.strength for ci in h3.conditioning_images] == [None, None]
    assert [ci.frame_idx for ci in h3.conditioning_images] == [0, 123]


def test_chain_clip0_omitted_strength_is_filled_with_08():
    from api.models import GenerateChainRequest
    from services.engines import validate_chain_for_family

    req = GenerateChainRequest(
        prompt="x", width=384, height=256, overlap_frames=2,
        clips=[
            {"num_frames": 49, "conditioning_images": [{"image_id": "a", "frame_idx": 10}]},
            {"num_frames": 25},
        ],
    )
    # LTX's chain rules snap and fill (api/generate_chain.py calls this).
    validate_chain_for_family("ltx", req)
    image = req.clips[0].conditioning_images[0]
    assert (image.frame_idx, image.strength) == (9, 0.8)


def test_distilled_requires_8_steps(client):
    r = client.post(
        "/api/v1/generate",
        json={**BASE, "width": 512, "height": 320, "num_frames": 49, "num_inference_steps": 20},
    )
    assert r.status_code == 422
    assert "num_inference_steps=8" in r.text


# ─────────────────────────────────────────────────────────────────────────────
# NAG (Normalized Attention Guidance) — GenerateRequest / GenerateChainRequest.
# ─────────────────────────────────────────────────────────────────────────────

CHAIN_BASE = {
    "prompt": "a serene mountain lake at dawn",
    "width": 384,
    "height": 256,
    "frame_rate": 24.0,
    "num_inference_steps": 8,
    "guidance_scale": 1.0,
    "pipeline": "distilled",
    "overlap_frames": 2,
    "overlap_strength": 0.5,
    "clips": [{"num_frames": 25}, {"num_frames": 25}],
}


def test_nag_enabled_requires_nonempty_negative_generate(client):
    r = client.post(
        "/api/v1/generate",
        json={**BASE, "width": 512, "height": 320, "num_frames": 49,
              "nag_enabled": True, "negative_prompt": ""},
    )
    assert r.status_code == 422
    assert "nag_enabled requires a non-empty negative_prompt" in r.text


def test_nag_enabled_requires_nonempty_negative_generate_whitespace_only(client):
    r = client.post(
        "/api/v1/generate",
        json={**BASE, "width": 512, "height": 320, "num_frames": 49,
              "nag_enabled": True, "negative_prompt": "   "},
    )
    assert r.status_code == 422
    assert "nag_enabled requires a non-empty negative_prompt" in r.text


def test_nag_enabled_requires_nonempty_negative_chain(client):
    r = client.post(
        "/api/v1/generate/chain",
        json={**CHAIN_BASE, "nag_enabled": True, "negative_prompt": ""},
    )
    assert r.status_code == 422
    assert "nag_enabled requires a non-empty negative_prompt" in r.text


def test_nag_enabled_requires_nonempty_negative_chain_whitespace_only(client):
    r = client.post(
        "/api/v1/generate/chain",
        json={**CHAIN_BASE, "nag_enabled": True, "negative_prompt": "   "},
    )
    assert r.status_code == 422
    assert "nag_enabled requires a non-empty negative_prompt" in r.text


def test_nag_enabled_with_negative_prompt_accepted_and_defaults():
    from api.models import GenerateRequest

    req = GenerateRequest(
        prompt="x", width=512, height=320, num_frames=49,
        num_inference_steps=8, guidance_scale=1.0, pipeline="distilled",
        nag_enabled=True, negative_prompt="blurry, low quality",
    )
    assert req.nag_enabled is True
    assert req.nag_scale == 11.0
    assert req.nag_tau == 2.5
    assert req.nag_alpha == 0.25


def test_nag_enabled_with_negative_prompt_accepted_and_defaults_chain():
    from api.models import GenerateChainRequest

    req = GenerateChainRequest(
        **{**CHAIN_BASE, "nag_enabled": True, "negative_prompt": "blurry, low quality"}
    )
    assert req.nag_enabled is True
    assert req.nag_scale == 11.0
    assert req.nag_tau == 2.5
    assert req.nag_alpha == 0.25


def test_nag_scale_out_of_range_rejected(client):
    r = client.post(
        "/api/v1/generate",
        json={**BASE, "width": 512, "height": 320, "num_frames": 49,
              "negative_prompt": "x", "nag_scale": 0.5},
    )
    assert r.status_code == 422


def test_nag_tau_out_of_range_rejected(client):
    r = client.post(
        "/api/v1/generate",
        json={**BASE, "width": 512, "height": 320, "num_frames": 49,
              "negative_prompt": "x", "nag_tau": 0.5},
    )
    assert r.status_code == 422


def test_nag_alpha_out_of_range_rejected(client):
    r = client.post(
        "/api/v1/generate",
        json={**BASE, "width": 512, "height": 320, "num_frames": 49,
              "negative_prompt": "x", "nag_alpha": 1.5},
    )
    assert r.status_code == 422


def test_nag_fields_omitted_defaults_disabled(client):
    # Regression guard: a request that omits every nag field is unaffected.
    r = client.post(
        "/api/v1/generate",
        json={**BASE, "width": 512, "height": 320, "num_frames": 49},
    )
    assert r.status_code == 202
    from api.models import GenerateRequest

    req = GenerateRequest(
        prompt="x", width=512, height=320, num_frames=49,
        num_inference_steps=8, guidance_scale=1.0, pipeline="distilled",
    )
    assert req.nag_enabled is False


def test_negative_prompt_over_2000_chars_accepted(client):
    r = client.post(
        "/api/v1/generate",
        json={**BASE, "width": 512, "height": 320, "num_frames": 49,
              "negative_prompt": "x" * 2001},
    )
    assert r.status_code == 202, r.text


def test_negative_prompt_over_2000_chars_accepted_chain(client):
    r = client.post(
        "/api/v1/generate/chain",
        json={**CHAIN_BASE, "negative_prompt": "x" * 2001},
    )
    assert r.status_code == 202, r.text


def test_prompt_over_2000_chars_accepted(client):
    r = client.post(
        "/api/v1/generate",
        json={**BASE, "width": 512, "height": 320, "num_frames": 49,
              "prompt": "x" * 2001},
    )
    assert r.status_code == 202, r.text


def test_empty_prompt_rejected(client):
    r = client.post(
        "/api/v1/generate",
        json={**BASE, "width": 512, "height": 320, "num_frames": 49,
              "prompt": ""},
    )
    assert r.status_code == 422


# ─────────────────────────────────────────────────────────────────────────────
# VSF (Value Sign Flip, arXiv:2508.10931) — GenerateRequest / GenerateChainRequest.
# ─────────────────────────────────────────────────────────────────────────────


def test_neg_method_invalid_value_rejected_generate(client):
    r = client.post(
        "/api/v1/generate",
        json={**BASE, "width": 512, "height": 320, "num_frames": 49,
              "neg_method": "not-a-method"},
    )
    assert r.status_code == 422


def test_neg_method_invalid_value_rejected_chain(client):
    r = client.post(
        "/api/v1/generate/chain",
        json={**CHAIN_BASE, "neg_method": "not-a-method"},
    )
    assert r.status_code == 422


def test_vsf_scale_out_of_range_rejected_generate(client):
    r = client.post(
        "/api/v1/generate",
        json={**BASE, "width": 512, "height": 320, "num_frames": 49,
              "vsf_scale": -0.1},
    )
    assert r.status_code == 422


def test_vsf_scale_above_cap_rejected_generate(client):
    r = client.post(
        "/api/v1/generate",
        json={**BASE, "width": 512, "height": 320, "num_frames": 49,
              "vsf_scale": 10.1},
    )
    assert r.status_code == 422


def test_vsf_scale_out_of_range_rejected_chain(client):
    r = client.post(
        "/api/v1/generate/chain",
        json={**CHAIN_BASE, "vsf_scale": -0.1},
    )
    assert r.status_code == 422


def test_vsf_scale_above_cap_rejected_chain(client):
    r = client.post(
        "/api/v1/generate/chain",
        json={**CHAIN_BASE, "vsf_scale": 10.1},
    )
    assert r.status_code == 422


def test_neg_method_vsf_requires_nonempty_negative_generate(client):
    # neg_method="vsf" is also covered by the shared nag_enabled validator
    # (nag_enabled is the non-CFG-negative master toggle for both methods).
    r = client.post(
        "/api/v1/generate",
        json={**BASE, "width": 512, "height": 320, "num_frames": 49,
              "nag_enabled": True, "negative_prompt": "", "neg_method": "vsf"},
    )
    assert r.status_code == 422
    assert "nag_enabled requires a non-empty negative_prompt" in r.text


def test_neg_method_vsf_requires_nonempty_negative_chain(client):
    r = client.post(
        "/api/v1/generate/chain",
        json={**CHAIN_BASE, "nag_enabled": True, "negative_prompt": "",
              "neg_method": "vsf"},
    )
    assert r.status_code == 422
    assert "nag_enabled requires a non-empty negative_prompt" in r.text


def test_vsf_fields_default_values_generate():
    from api.models import GenerateRequest

    req = GenerateRequest(
        prompt="x", width=512, height=320, num_frames=49,
        num_inference_steps=8, guidance_scale=1.0, pipeline="distilled",
    )
    assert req.neg_method == "nag"
    assert req.vsf_scale == 1.5


def test_vsf_fields_default_values_chain():
    from api.models import GenerateChainRequest

    req = GenerateChainRequest(**CHAIN_BASE)
    assert req.neg_method == "nag"
    assert req.vsf_scale == 1.5


def test_vsf_fields_accepted_generate():
    from api.models import GenerateRequest

    req = GenerateRequest(
        prompt="x", width=512, height=320, num_frames=49,
        num_inference_steps=8, guidance_scale=1.0, pipeline="distilled",
        nag_enabled=True, negative_prompt="blurry, low quality",
        neg_method="vsf", vsf_scale=1.7,
    )
    assert req.neg_method == "vsf"
    assert req.vsf_scale == 1.7


# ─────────────────────────────────────────────────────────────────────────────
# Acceleration — attention_backend / block_swap_prefetch /
# fused_gguf_dequant_kernel / vae_mode. All four are implemented; vae_mode was
# the last mock and became real on 2026-08-05 (PrunaVAED,
# Docs/PENDING_TASKS_CLOSED.md §3-66, filed as §3-50 at the time). Only its
# DEFAULT is special: permanently "default", because the pruned decoder changes
# the picture.
# ─────────────────────────────────────────────────────────────────────────────


def test_acceleration_fields_default_values_generate():
    from api.models import GenerateRequest

    req = GenerateRequest(
        prompt="x", width=512, height=320, num_frames=49,
        num_inference_steps=8, guidance_scale=1.0, pipeline="distilled",
    )
    assert req.attention_backend == "sdpa"
    # S4 (2026-08-01): default flipped True once the real-device gate
    # (bit-exact output + VRAM headroom, G1-G7) passed.
    assert req.block_swap_prefetch is True
    # §1-11 (2026-08-04): default flipped True once the real-device gates
    # G1-G8 passed (bit-identical output, ~17.5% faster) and the owner approved
    # -- the same "gate green -> default on" step block_swap_prefetch took.
    assert req.fused_gguf_dequant_kernel is True
    assert req.vae_mode == "default"
    # VRAM 16GB mode (MiniMax H3 only): the schema default is None (= the
    # family's default, written back by validate_for_family on H3 only).
    assert req.vram16_mode is None


def test_vram16_mode_is_on_both_schemas_and_type_checked(client):
    from api.models import VRAM16_MODE_DEFAULT_H3, GenerateChainRequest

    assert VRAM16_MODE_DEFAULT_H3 is True
    # The chain schema carries the field in the same shape (H3's chain runs it,
    # 台帳 §1-106); the schema default is None (= the family's default), and
    # the stored per-clip record transcribes it.
    assert GenerateChainRequest.model_fields["vram16_mode"].default is None
    assert GenerateChainRequest(**CHAIN_BASE).to_clip_request(0).vram16_mode is None
    assert (
        GenerateChainRequest(**CHAIN_BASE, vram16_mode=False).to_clip_request(0).vram16_mode
        is False
    )
    # On an LTX chain: omission and false pass; true is refused (H3 only).
    r = client.post("/api/v1/generate/chain", json={**CHAIN_BASE, "vram16_mode": False})
    assert r.status_code == 202, r.text
    r = client.post("/api/v1/generate/chain", json={**CHAIN_BASE, "vram16_mode": True})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "FEATURE_UNSUPPORTED"
    # On LTX: false (and omission) pass; a non-bool is a pydantic 422.
    body = {**BASE, "width": 512, "height": 320, "num_frames": 49}
    assert client.post("/api/v1/generate", json={**body, "vram16_mode": False}).status_code == 202
    r = client.post("/api/v1/generate", json={**body, "vram16_mode": "not-a-bool"})
    assert r.status_code == 422


def test_acceleration_fields_default_values_chain():
    from api.models import GenerateChainRequest

    req = GenerateChainRequest(**CHAIN_BASE)
    assert req.attention_backend == "sdpa"
    assert req.block_swap_prefetch is True
    assert req.fused_gguf_dequant_kernel is True
    assert req.vae_mode == "default"


def test_acceleration_fields_accepted_generate(client):
    # All four at non-default values are ACCEPTED (no validator gates them —
    # sage availability is a runtime capability, not a request constraint: an
    # engine without sage degrades to sdpa rather than rejecting the job).
    # block_swap_prefetch=True is likewise accepted regardless of whether block
    # swap is actually configured server-side — it silently no-ops there.
    r = client.post(
        "/api/v1/generate",
        json={**BASE, "width": 512, "height": 320, "num_frames": 49,
              "attention_backend": "sage", "block_swap_prefetch": True,
              "fused_gguf_dequant_kernel": True,
              "vae_mode": "prune_vaed"},
    )
    assert r.status_code == 202, r.text


def test_acceleration_fields_accepted_chain(client):
    r = client.post(
        "/api/v1/generate/chain",
        json={**CHAIN_BASE, "attention_backend": "sage",
              "block_swap_prefetch": True,
              "fused_gguf_dequant_kernel": True, "vae_mode": "prune_vaed"},
    )
    assert r.status_code == 202, r.text


def test_attention_backend_invalid_value_rejected_generate(client):
    r = client.post(
        "/api/v1/generate",
        json={**BASE, "width": 512, "height": 320, "num_frames": 49,
              "attention_backend": "flash"},
    )
    assert r.status_code == 422


def test_attention_backend_invalid_value_rejected_chain(client):
    r = client.post(
        "/api/v1/generate/chain",
        json={**CHAIN_BASE, "attention_backend": "flash"},
    )
    assert r.status_code == 422


def test_block_swap_prefetch_invalid_value_rejected_generate(client):
    r = client.post(
        "/api/v1/generate",
        json={**BASE, "width": 512, "height": 320, "num_frames": 49,
              "block_swap_prefetch": "not-a-bool"},
    )
    assert r.status_code == 422


def test_block_swap_prefetch_invalid_value_rejected_chain(client):
    r = client.post(
        "/api/v1/generate/chain",
        json={**CHAIN_BASE, "block_swap_prefetch": "not-a-bool"},
    )
    assert r.status_code == 422


def test_vae_mode_invalid_value_rejected_generate(client):
    r = client.post(
        "/api/v1/generate",
        json={**BASE, "width": 512, "height": 320, "num_frames": 49,
              "vae_mode": "not-a-mode"},
    )
    assert r.status_code == 422


def test_chain_to_clip_request_transcribes_acceleration_fields():
    # DIRECT guard for the to_clip_request transcription (the LIVE path
    # job_store.create_chain_if_idle uses to build JobRecord.request). Unlike the
    # nag fields, an omission here does NOT fail validation -- it silently
    # degrades a chain job's stored request to the sdpa/default values, so GET
    # /jobs and metadata.json would mis-report what was asked for. Only this
    # direct check can catch it.
    from api.models import GenerateChainRequest

    model = GenerateChainRequest(**{
        **CHAIN_BASE,
        "attention_backend": "sage",
        "block_swap_prefetch": True,
        "fused_gguf_dequant_kernel": True,
        "vae_mode": "prune_vaed",
    })
    clip0 = model.to_clip_request(0)
    assert clip0.attention_backend == "sage"
    assert clip0.block_swap_prefetch is True
    assert clip0.fused_gguf_dequant_kernel is True
    assert clip0.vae_mode == "prune_vaed"

    # ...and the default chain transcribes the defaults (no accidental flip).
    plain = GenerateChainRequest(**CHAIN_BASE).to_clip_request(0)
    assert plain.attention_backend == "sdpa"
    assert plain.block_swap_prefetch is True
    assert plain.fused_gguf_dequant_kernel is True
    assert plain.vae_mode == "default"


def test_chain_to_clip_request_transcribes_embed_mp4_metadata():
    # 台帳 §3-164: the same silent-drop hazard as the acceleration fields above.
    # Without the transcription a chain job's stored request would claim the
    # default (True) for a chain that opted out.
    from api.models import GenerateChainRequest

    off = GenerateChainRequest(**{**CHAIN_BASE, "embed_mp4_metadata": False})
    assert off.to_clip_request(0).embed_mp4_metadata is False
    plain = GenerateChainRequest(**CHAIN_BASE)
    assert plain.to_clip_request(0).embed_mp4_metadata is True


# ─────────────────────────────────────────────────────────────────────────────
# keep_resident (cross-job CPU-skeleton cache, §48)
# ─────────────────────────────────────────────────────────────────────────────


def test_keep_resident_defaults_off_and_is_accepted(client):
    from api.models import (
        KEEP_RESIDENT_DEFAULT,
        GenerateChainRequest,
        GenerateRequest,
    )

    # The default is OFF on BOTH models -- the opposite direction from
    # block_swap_prefetch, which is the single easiest thing to get backwards
    # when copying that feature's wiring.
    assert KEEP_RESIDENT_DEFAULT is False
    req = GenerateRequest(
        prompt="x", width=512, height=320, num_frames=49,
        num_inference_steps=8, guidance_scale=1.0, pipeline="distilled",
    )
    assert req.keep_resident is False
    assert GenerateChainRequest(**CHAIN_BASE).keep_resident is False

    # Accepted at both endpoints with no availability gate: whether ~20GB of
    # main memory is a good idea is a property of the user's machine, not of
    # the request, so the server never rejects it (and /status does not
    # advertise it either).
    r = client.post(
        "/api/v1/generate",
        json={**BASE, "width": 512, "height": 320, "num_frames": 49,
              "keep_resident": True},
    )
    assert r.status_code == 202, r.text
    r = client.post(
        "/api/v1/generate/chain",
        json={**CHAIN_BASE, "keep_resident": True},
    )
    assert r.status_code == 202, r.text

    # A non-bool is still a 422 (pydantic), like block_swap_prefetch.
    r = client.post(
        "/api/v1/generate",
        json={**BASE, "width": 512, "height": 320, "num_frames": 49,
              "keep_resident": "not-a-bool"},
    )
    assert r.status_code == 422


def test_chain_to_clip_request_transcribes_keep_resident():
    # Same trap as the acceleration fields above: an omission here does NOT
    # fail validation, it just makes a chain job's stored request (GET /jobs,
    # metadata.json) claim keep_resident=False for a run that asked for True.
    from api.models import GenerateChainRequest

    model = GenerateChainRequest(**{**CHAIN_BASE, "keep_resident": True})
    assert model.to_clip_request(0).keep_resident is True
    assert GenerateChainRequest(**CHAIN_BASE).to_clip_request(0).keep_resident is False


def test_chain_to_clip_request_transcribes_keep_resident_embeddings():
    # §3-114. The same trap as every acceleration field above -- an omission
    # here does not fail validation, it just makes a chain job's stored request
    # (GET /jobs, metadata.json) claim False for a run that asked for True.
    #
    # AND ONE EXTRA REASON HERE: this field is the one a 422 can hang on. The
    # stored per-clip request is what a reader consults to explain why a chain
    # was refused on LTX 2.3, so a dropped transcription would leave the record
    # contradicting the rejection.
    from api.models import GenerateChainRequest

    model = GenerateChainRequest(**{**CHAIN_BASE, "keep_resident_embeddings": True})
    assert model.to_clip_request(0).keep_resident_embeddings is True
    plain = GenerateChainRequest(**CHAIN_BASE).to_clip_request(0)
    assert plain.keep_resident_embeddings is False


# ─────────────────────────────────────────────────────────────────────────────
# EndSourceSpec (end source — the chain's LAST frames come from an upload).
# Schema-level only; the geometry cross-checks (does the band fit the final clip
# / the last stage-2 tile?) live in chain_math and are covered by
# tests/test_end_source_chain.py.
# ─────────────────────────────────────────────────────────────────────────────


def test_end_source_spec_defaults_to_72_context_frames():
    from api.models import EndSourceSpec

    spec = EndSourceSpec(video_id="vid")
    assert spec.context_frames == 72
    assert spec.image_id is None


def test_end_source_spec_accepts_an_image_id_instead():
    from api.models import EndSourceSpec

    spec = EndSourceSpec(image_id="img", context_frames=8)
    assert spec.video_id is None
    assert spec.context_frames == 8


def test_end_source_spec_rejects_both_ids():
    import pytest
    from api.models import EndSourceSpec

    with pytest.raises(ValueError, match="exactly one of video_id / image_id"):
        EndSourceSpec(video_id="vid", image_id="img")


def test_end_source_spec_rejects_neither_id():
    import pytest
    from api.models import EndSourceSpec

    with pytest.raises(ValueError, match="exactly one of video_id / image_id"):
        EndSourceSpec()


def test_end_source_spec_rejects_non_multiple_of_8():
    # The tail grid is a MULTIPLE of 8, not the head grid's 8n+1: 73 is a legal
    # head span and an illegal tail span, which is exactly the confusion this
    # check exists to catch.
    import pytest
    from api.models import EndSourceSpec

    with pytest.raises(ValueError, match="multiple of 8"):
        EndSourceSpec(video_id="vid", context_frames=73)


def test_end_source_spec_enforces_the_published_bounds():
    import pytest
    from api.models import EndSourceSpec
    from config import LimitsConfig

    limits = LimitsConfig()
    with pytest.raises(ValueError, match=f">= {limits.end_context_frames_min}"):
        EndSourceSpec(video_id="vid", context_frames=4)
    with pytest.raises(ValueError, match=f"<= {limits.end_context_frames_max}"):
        EndSourceSpec(video_id="vid", context_frames=144)
    # Both ends of the published range are themselves legal.
    assert EndSourceSpec(video_id="v", context_frames=8).context_frames == 8
    assert EndSourceSpec(video_id="v", context_frames=136).context_frames == 136


def test_chain_to_clip_request_does_not_transcribe_end_source():
    # Deliberate, following the retake / source_video precedent: GenerateRequest
    # has no counterpart to drop it into, and the authoritative copy lives on
    # JobRecord.chain_request (plus metadata["request"] via model_dump).
    from api.models import GenerateChainRequest

    model = GenerateChainRequest(**{
        **CHAIN_BASE,
        "clips": [{"num_frames": 25}, {"num_frames": 41}],
        "end_source": {"video_id": "vid", "context_frames": 24},
    })
    assert model.end_source is not None
    assert not hasattr(model.to_clip_request(0), "end_source")


def test_config_publishes_the_keyframe_cap(client):
    # GET /config is what the clients build their keyframe UI from, so the cap
    # they see must BE the contract constant.
    from config import MAX_CONDITIONING_IMAGES

    r = client.get("/api/v1/config")
    assert r.status_code == 200
    published = r.json()["limits"]["max_conditioning_images"]
    assert published == MAX_CONDITIONING_IMAGES == 10


def test_stale_config_max_conditioning_images_is_ignored():
    """利用者の config.yaml は git 管理外で git pull しても更新されないため、
    そこに残った古い 5 が読まれない（computed_field が常に勝つ）ことを確かめる。
    """
    from config import LimitsConfig, MAX_CONDITIONING_IMAGES

    limits = LimitsConfig.model_validate({"max_conditioning_images": 5})
    assert limits.max_conditioning_images == MAX_CONDITIONING_IMAGES


def test_config_yaml_context_frame_caps_change_only_the_published_value(tmp_path):
    """config.yaml の V2V・素材（末尾）の上限は配信値だけを変え、サーバーの検査は
    config.py の既定値（api/models.py の _LIMITS_DEFAULTS）で行う（台帳 §1-34）。
    """
    import pytest
    import yaml

    from api.models import EndSourceSpec, SourceVideoSpec
    from config import LimitsConfig, load_config

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"limits": {"end_context_frames_max": 144, "v2v_context_frames_max": 153}}),
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    # The published values follow config.yaml ...
    assert cfg.limits.end_context_frames_max == 144
    assert cfg.limits.v2v_context_frames_max == 153
    # ... while the server-side checks keep the config.py defaults as the cap.
    defaults = LimitsConfig()
    with pytest.raises(ValueError, match=f"<= {defaults.end_context_frames_max}"):
        EndSourceSpec(video_id="vid", context_frames=144)
    with pytest.raises(ValueError, match=f"<= {defaults.v2v_context_frames_max}"):
        SourceVideoSpec(video_id="vid", context_frames=153)


def test_defaults_without_config_yaml_match_the_shipped_example(tmp_path):
    """config.yaml が無いときの既定値が配布値と同じであること（台帳 §1-67）。"""
    from config import load_config

    cfg = load_config(tmp_path / "no-such-config.yaml")
    assert cfg.model.checkpoint_name == "ltx-2.3-22b-distilled-1.1"


# ─────────────────────────────────────────────────────────────────────────────
# Edit empty-prompt unification (§3-280 (r)):
#   * LTX 2.3 / 2.5: Inpainting and Retake allow prompt="" (NAG still requires
#     non-empty negative_prompt); Outpainting / T2V / normal Chain reject "".
#   * MiniMax H3: ALL modes (T2V / Outpainting / Inpainting / Chain / Retake)
#     reject "" and whitespace-only ("   ") with 422 VALIDATION_ERROR.
# ─────────────────────────────────────────────────────────────────────────────


def _register_in_outpainting_lora(client, tmp_path) -> None:
    from test_inpaint_api import _control_safetensors

    lora_path = tmp_path / "in-outpainting.safetensors"
    _control_safetensors(lora_path)
    ctx = client.app_context
    ctx.lora_registry.registry["in-outpainting"] = lora_path.as_posix()
    ctx.lora_registry.rescan()


def _upload_test_mp4(client, tmp_path, name: str, *, width: int, height: int, frames: int) -> str:
    from PIL import Image

    from services import video_io

    path = tmp_path / name
    imgs = [Image.new("RGB", (width, height), (40, 120, 180)) for _ in range(frames)]
    video_io.encode_frames_to_mp4(imgs, path, frame_rate=24.0)
    resp = client.post(
        "/api/v1/upload/video",
        files={"file": (name, path.read_bytes(), "video/mp4")},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["video_id"]


@_pytest.mark.parametrize("base_model", ["LTX23", "LTX25"])
def test_ltx_inpaint_and_retake_accept_empty_prompt_and_keep_nag_guard(
    two_family_client, tmp_path, base_model
):
    import shutil

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        _pytest.skip("ffmpeg/ffprobe not on PATH")

    _activate(two_family_client, base_model)
    _register_in_outpainting_lora(two_family_client, tmp_path)
    src_id = _upload_test_mp4(two_family_client, tmp_path, "src.mp4", width=320, height=256, frames=73)
    mask_id = _upload_test_mp4(two_family_client, tmp_path, "mask.mp4", width=320, height=256, frames=9)

    inpaint_body = {
        **BASE,
        "prompt": "",
        "width": 384,
        "height": 256,
        "num_frames": 9,
        "frame_rate": 24.0,
        "reference_video_id": src_id,
        "loras": [{"name": "in-outpainting", "strength": 1.0}],
        "inpaint": {"mask_video_id": mask_id, "window_start_sec": 0.0},
    }
    r_ip = two_family_client.post("/api/v1/generate", json=inpaint_body)
    assert r_ip.status_code == 202, r_ip.text
    job_id = r_ip.json()["job_id"]
    meta = _json.loads(
        (two_family_client.app_context.config.output_dir / job_id / "metadata.json").read_text(
            encoding="utf-8"
        )
    )
    assert meta["request"]["prompt"] == ""

    # NAG enabled + empty negative_prompt is still 422 even when prompt="" is allowed.
    for bad_neg in ("", "   "):
        r_nag_bad = two_family_client.post(
            "/api/v1/generate",
            json={**inpaint_body, "nag_enabled": True, "negative_prompt": bad_neg},
        )
        assert r_nag_bad.status_code == 422
        assert "nag_enabled requires a non-empty negative_prompt" in r_nag_bad.text

    r_ip_nag_ok = two_family_client.post(
        "/api/v1/generate",
        json={**inpaint_body, "nag_enabled": True, "negative_prompt": "blurry"},
    )
    assert r_ip_nag_ok.status_code == 202, r_ip_nag_ok.text

    retake_body = {
        **CHAIN_BASE,
        "prompt": "",
        "clips": [{"num_frames": 73}],
        "retake": {"video_id": src_id, "window_start_sec": 0.0, "regenerate_audio": True},
    }
    r_rt = two_family_client.post("/api/v1/generate/chain", json=retake_body)
    assert r_rt.status_code == 202, r_rt.text
    rt_job_id = r_rt.json()["job_id"]
    rt_meta = _json.loads(
        (two_family_client.app_context.config.output_dir / rt_job_id / "metadata.json").read_text(
            encoding="utf-8"
        )
    )
    assert rt_meta["request"]["prompt"] == ""

    for bad_neg in ("", "   "):
        r_rt_nag_bad = two_family_client.post(
            "/api/v1/generate/chain",
            json={**retake_body, "nag_enabled": True, "negative_prompt": bad_neg},
        )
        assert r_rt_nag_bad.status_code == 422
        assert "nag_enabled requires a non-empty negative_prompt" in r_rt_nag_bad.text

    r_rt_nag_ok = two_family_client.post(
        "/api/v1/generate/chain",
        json={**retake_body, "nag_enabled": True, "negative_prompt": "blurry"},
    )
    assert r_rt_nag_ok.status_code == 202, r_rt_nag_ok.text


def test_ltx_t2v_outpaint_and_normal_chain_reject_empty_prompt(client):
    r_t2v = client.post(
        "/api/v1/generate",
        json={**BASE, "prompt": "", "width": 512, "height": 320, "num_frames": 49},
    )
    assert r_t2v.status_code == 422
    assert r_t2v.json()["error"]["code"] == "VALIDATION_ERROR"
    assert "prompt must not be empty" in r_t2v.text

    r_outpaint = client.post(
        "/api/v1/generate",
        json={
            **BASE,
            "prompt": "",
            "width": 768,
            "height": 384,
            "num_frames": 25,
            "reference_video_id": "vid",
            "loras": [{"name": "in-outpainting", "strength": 1.0}],
            "outpaint": {"pad_left": 128, "pad_right": 128, "pad_top": 64, "pad_bottom": 64},
        },
    )
    assert r_outpaint.status_code == 422
    assert r_outpaint.json()["error"]["code"] == "VALIDATION_ERROR"
    assert "prompt must not be empty" in r_outpaint.text

    r_chain = client.post(
        "/api/v1/generate/chain",
        json={**CHAIN_BASE, "prompt": ""},
    )
    assert r_chain.status_code == 422
    assert r_chain.json()["error"]["code"] == "VALIDATION_ERROR"
    assert "prompt must not be empty" in r_chain.text


@_pytest.mark.parametrize("bad_prompt", ["", "   "])
def test_h3_rejects_empty_and_whitespace_prompt_across_all_modes(three_family_client, bad_prompt):
    _activate(three_family_client, "MiniMaxH3")
    before = len(three_family_client.get("/api/v1/jobs").json())

    # T2V
    r_t2v = three_family_client.post(
        "/api/v1/generate",
        json={"prompt": bad_prompt, "width": 256, "height": 160, "num_frames": 22, "frame_rate": 24.0},
    )
    assert r_t2v.status_code == 422, r_t2v.text
    assert r_t2v.json()["error"]["code"] == "VALIDATION_ERROR"

    # Outpainting
    r_op = three_family_client.post(
        "/api/v1/generate",
        json={
            "prompt": bad_prompt,
            "width": 384,
            "height": 320,
            "num_frames": 22,
            "frame_rate": 24.0,
            "outpaint": {
                "pad_left": 64,
                "pad_right": 64,
                "pad_top": 32,
                "pad_bottom": 32,
                "source_video_id": "vid",
            },
        },
    )
    assert r_op.status_code == 422, r_op.text
    assert r_op.json()["error"]["code"] == "VALIDATION_ERROR"

    # Inpainting (schema allows "" when inpaint is set; H3 validate_request must refuse both "" and "   ")
    r_ip = three_family_client.post(
        "/api/v1/generate",
        json={
            "prompt": bad_prompt,
            "width": 320,
            "height": 288,
            "num_frames": 22,
            "frame_rate": 24.0,
            "inpaint": {"source_video_id": "vid", "mask_video_id": "mask"},
        },
    )
    assert r_ip.status_code == 422, r_ip.text
    assert r_ip.json()["error"]["code"] == "VALIDATION_ERROR"
    assert "prompt must not be empty on MiniMax H3" in r_ip.text

    # Normal Chain
    r_chain = three_family_client.post(
        "/api/v1/generate/chain",
        json={
            "prompt": bad_prompt,
            "width": 256,
            "height": 160,
            "frame_rate": 24.0,
            "clips": [{"num_frames": 22}, {"num_frames": 39}],
        },
    )
    assert r_chain.status_code == 422, r_chain.text
    assert r_chain.json()["error"]["code"] == "VALIDATION_ERROR"

    # Retake (schema allows "" when retake is set; H3 validate_chain must refuse both "" and "   ")
    r_retake = three_family_client.post(
        "/api/v1/generate/chain",
        json={
            "prompt": bad_prompt,
            "width": 256,
            "height": 160,
            "frame_rate": 24.0,
            "clips": [{"num_frames": 73}],
            "retake": {"video_id": "vid", "window_start_sec": 0.0},
        },
    )
    assert r_retake.status_code == 422, r_retake.text
    assert r_retake.json()["error"]["code"] == "VALIDATION_ERROR"
    assert "prompt must not be empty on MiniMax H3" in r_retake.text

    assert len(three_family_client.get("/api/v1/jobs").json()) == before


def test_h3_chain_rejects_clip_with_empty_effective_prompt(three_family_client):
    _activate(three_family_client, "MiniMaxH3")
    r = three_family_client.post(
        "/api/v1/generate/chain",
        json={
            "prompt": "   ",
            "width": 256,
            "height": 160,
            "frame_rate": 24.0,
            "clips": [{"num_frames": 22, "prompt": "a cat"}, {"num_frames": 39}],
        },
    )
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "VALIDATION_ERROR"
    assert "prompt must not be empty on MiniMax H3" in r.text
