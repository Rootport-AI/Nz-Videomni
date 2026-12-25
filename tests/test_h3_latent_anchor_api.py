"""MiniMax H3's chain latent anchor on the app side (台帳 §1-308): the request
field (``LatentAnchorSpec``, API default off), the published rule
(``constraints.chain.latent_anchor``), ``validate_chain``'s 422s and the
defaults it writes back (so ``metadata.request`` records what was used), the
worker payload (the key rides only when on, after ``te_combined_read`` and
before ``keep_resident``), the mock's records (the engine's shapes, ``None``
statistics, ``mock: true``) and both LTX families' refusal (FEATURE_UNSUPPORTED,
never published: ``CHAIN_ONLY_CONSTRAINT_GATED``). The correction itself is the
engine's (tests/test_h3_latent_anchor.py, tests/test_h3_chain.py); the shared
geometry is tests/test_h3_chain_math.py's.
"""

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

import h3_chain_math
from api.errors import APIError
from api.models import GenerateChainRequest, GenerateRequest, LatentAnchorSpec
from services import engines, video_io
from services.engines.h3 import adapter as h3
from services.engines.ltx import adapter as ltx23
from services.engines.ltx25 import adapter as ltx25
from test_engine_h3_adapter import (
    CHAIN_DONE_EVENT,
    GOLDEN_CHAIN_KEYS_H3,
    PROMPT,
    _activate,
    _capturing_backend,
    _chain,
    _metadata,
    _validated_chain,
)

FIELD = "latent_anchor"
LTX_DETAIL = "Latent anchor は MiniMax H3 専用です。LTX では使えません。"
ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine_h3"

#: The default request of the E0 run (VERIFICATION_LOG.md §249.4): six clips of 243 frames.
SIX_243 = [{"num_frames": 243}] * 6
#: ... and the six settings validate_chain resolves for it.
SIX_243_SETTINGS = {
    "strength": 1.0,
    "ramp_end_frame": 70,
    "anchor_start_frame": 1,
    "anchor_end_frame": 243,
    "cap_contrast_pct": 20,
    "cap_color_pct": 100,
}

#: The published rule, as GET /models returns it for MiniMax H3.
PUBLISHED = {
    "strength": {"min": 0.0, "max": 1.0, "step": 0.1, "default": 1.0},
    "cap_contrast_pct": {"min": 0, "max": 100, "step": 1, "default": 20},
    "cap_color_pct": {"min": 0, "max": 200, "step": 1, "default": 100},
    "ramp_end_frame": {"min": 23, "default": 70, "max_margin": 22},
    "anchor_window": {"step": 17, "min_frames": 51, "fixed_below": 56},
    "formula_version": 1,
}

#: A small mock chain for the HTTP tests: clips 73 + 56 (F = 56: the ramp's
#: default is 56 - 22 = 34, N = 2; the window is clip 0's 73 frames, latents 0..21).
HTTP_BODY = {"prompt": PROMPT, "width": 256, "height": 160}
HTTP_CLIPS = [{"num_frames": 73}, {"num_frames": 56, "prompt": "waves crash"}]


def _post_chain(client, **extra):
    return client.post("/api/v1/generate/chain", json={**HTTP_BODY, "clips": HTTP_CLIPS, **extra})


def _job_count(client) -> int:
    return len(client.get("/api/v1/jobs").json())


def _refusal(chain: GenerateChainRequest) -> str:
    """The 422 message ``validate_chain_for_family`` gives ``chain`` (``Value error, `` stripped)."""
    with pytest.raises(APIError) as ei:
        engines.validate_chain_for_family("h3", chain)
    err = ei.value
    assert err.code == "VALIDATION_ERROR" and err.status_code == 422
    (entry,) = err.detail
    assert entry["loc"] == ["body"] and entry["type"] == "value_error"
    assert entry["msg"].startswith("Value error, ")
    return entry["msg"][len("Value error, "):]


# --------------------------------------------------------------------------- #
# the schema
# --------------------------------------------------------------------------- #


def test_the_api_default_is_off():
    assert GenerateChainRequest.model_fields[FIELD].default is None
    assert _chain().latent_anchor is None
    assert FIELD not in GenerateRequest.model_fields  # chain-only


def test_the_spec_is_the_six_settings_all_optional():
    assert tuple(LatentAnchorSpec.model_fields) == h3_chain_math.LATENT_ANCHOR_FIELDS
    spec = LatentAnchorSpec()
    assert all(getattr(spec, name) is None for name in h3_chain_math.LATENT_ANCHOR_FIELDS)


@pytest.mark.parametrize(
    "spec",
    [
        {"strength": 1.5},
        {"strength": -0.1},
        {"ramp_end_frame": 0},
        {"anchor_start_frame": 0},
        {"anchor_end_frame": 0},
        {"cap_contrast_pct": 101},
        {"cap_contrast_pct": -1},
        {"cap_color_pct": 201},
        {"cap_color_pct": -1},
        {"cap_contrast_pct": 20.5},
    ],
)
def test_the_static_bounds_are_the_schemas(spec):
    with pytest.raises(ValidationError):
        _chain(latent_anchor=spec)


def test_the_cap_bounds_are_h3_chain_maths():
    LatentAnchorSpec(
        cap_contrast_pct=h3_chain_math.LATENT_ANCHOR_MAX_CAP_CONTRAST_PCT,
        cap_color_pct=h3_chain_math.LATENT_ANCHOR_MAX_CAP_COLOR_PCT,
        strength=0.0,
    )  # no raise
    assert (h3_chain_math.LATENT_ANCHOR_MAX_CAP_CONTRAST_PCT, h3_chain_math.LATENT_ANCHOR_MAX_CAP_COLOR_PCT) == (
        100, 200,
    )


def test_to_clip_request_does_not_carry_it():
    chain = _validated_chain(latent_anchor={})
    assert not hasattr(chain.to_clip_request(0), FIELD)


# --------------------------------------------------------------------------- #
# the tables and the published rule
# --------------------------------------------------------------------------- #


def test_h3_honours_it_and_does_not_publish_it():
    assert FIELD in h3.CHAIN_HONOURED_FIELDS
    assert FIELD not in {f for f, _feat, _p in h3.CHAIN_REJECT_TABLE}
    assert FIELD not in h3.CHAIN_IGNORED_FIELDS and FIELD not in h3.CHAIN_GOVERNED_FIELDS
    assert FIELD not in h3.UNSUPPORTED_FEATURES
    h3.reject_chain(_chain(latent_anchor={}))  # no raise


def test_constraints_publish_the_rule_for_h3_only():
    chain = engines.request_constraints("h3")["chain"]
    assert chain["latent_anchor"] == PUBLISHED
    assert list(chain) == ["overlap_frames", "overlap_pixel_frames", "source_video", "source_audio", "latent_anchor"]
    assert "chain" not in engines.request_constraints("ltx")
    assert "chain" not in engines.request_constraints("ltx25")


def test_the_published_numbers_are_h3_chain_maths():
    block = engines.request_constraints("h3")["chain"]["latent_anchor"]
    assert block["strength"]["default"] == h3_chain_math.LATENT_ANCHOR_DEFAULT_STRENGTH
    assert block["cap_contrast_pct"]["max"] == h3_chain_math.LATENT_ANCHOR_MAX_CAP_CONTRAST_PCT
    assert block["cap_contrast_pct"]["default"] == h3_chain_math.LATENT_ANCHOR_DEFAULT_CAP_CONTRAST_PCT
    assert block["cap_color_pct"]["max"] == h3_chain_math.LATENT_ANCHOR_MAX_CAP_COLOR_PCT
    assert block["cap_color_pct"]["default"] == h3_chain_math.LATENT_ANCHOR_DEFAULT_CAP_COLOR_PCT
    assert block["ramp_end_frame"] == {
        "min": h3_chain_math.LATENT_ANCHOR_RAMP_MIN_FRAME,
        "default": h3_chain_math.LATENT_ANCHOR_DEFAULT_RAMP_END_FRAME,
        "max_margin": h3_chain_math.H3_CHAIN_OVERLAP_FRAMES,
    }
    assert block["anchor_window"] == {
        "step": h3_chain_math.LATENT_ANCHOR_WINDOW_STEP,
        "min_frames": h3_chain_math.LATENT_ANCHOR_WINDOW_MIN_FRAMES,
        "fixed_below": h3_chain_math.LATENT_ANCHOR_WINDOW_FIXED_BELOW,
    }
    assert block["formula_version"] == h3_chain_math.LATENT_ANCHOR_FORMULA_VERSION
    # The published rule reproduces latent_anchor_ramp_range on a few lengths.
    for frames in ([22, 39], [124, 39, 124], [243] * 6, [56]):
        lo, hi = h3_chain_math.latent_anchor_ramp_range(frames)
        f = h3_chain_math.latent_anchor_ramp_basis(frames)
        rule = block["ramp_end_frame"]
        assert (lo, hi) == (rule["min"], max(rule["min"], f - rule["max_margin"]))


def test_models_publishes_it_for_h3_and_leaves_the_ltx_lists_alone(three_family_client):
    listing = three_family_client.get("/api/v1/models").json()
    by_id = {b["id"]: b for b in listing["base_models"]}
    assert by_id["MiniMaxH3"]["constraints"]["chain"]["latent_anchor"] == PUBLISHED
    for base in ("MiniMaxH3", "LTX23", "LTX25"):
        assert FIELD not in by_id[base]["unsupported_features"], base
    for base, adapter in (("LTX23", ltx23), ("LTX25", ltx25)):
        assert "chain" not in by_id[base]["constraints"]
        assert by_id[base]["unsupported_features"] == list(adapter.UNSUPPORTED_FEATURES)
        assert len(adapter.UNSUPPORTED_FEATURES) == 10


# --------------------------------------------------------------------------- #
# validate_chain: the defaults written back
# --------------------------------------------------------------------------- #


def test_the_defaults_are_written_back_for_six_243():
    chain = _validated_chain(clips=SIX_243, latent_anchor={})
    assert chain.latent_anchor.model_dump() == SIX_243_SETTINGS
    assert chain.model_dump()[FIELD] == SIX_243_SETTINGS


def test_a_given_value_is_kept_and_the_rest_written_back():
    chain = _validated_chain(latent_anchor={"strength": 0.5, "cap_color_pct": 0})
    assert chain.latent_anchor.model_dump() == {
        "strength": 0.5, "ramp_end_frame": 70, "anchor_start_frame": 1, "anchor_end_frame": 124,
        "cap_contrast_pct": 20, "cap_color_pct": 0,
    }


@pytest.mark.parametrize(
    ("clips", "ramp", "window"),
    [
        # F = the shortest clip from clips[1] on: 39 -> no ramp (23 only).
        ([124, 39, 124], 23, (1, 124)),
        # F = 56: 56 - 22 = 34 (below 70).
        ([73, 56], 34, (1, 73)),
        # clip 0 under 56 frames: the whole clip is the window.
        ([22, 124], 70, (1, 22)),
        ([39, 124], 70, (1, 39)),
        ([56, 124], 70, (1, 56)),
    ],
)
def test_the_clip_dependent_defaults(clips, ramp, window):
    chain = _validated_chain(clips=[{"num_frames": f} for f in clips], latent_anchor={})
    assert chain.latent_anchor.ramp_end_frame == ramp
    assert (chain.latent_anchor.anchor_start_frame, chain.latent_anchor.anchor_end_frame) == window


def test_off_writes_nothing_back():
    chain = _validated_chain()
    assert chain.latent_anchor is None
    assert chain.model_dump()[FIELD] is None


# --------------------------------------------------------------------------- #
# validate_chain: the 422s
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("clips", "spec", "message"),
    [
        # clips[0] of 22 / 39 frames: only [1, F1].
        ([22, 124], {"anchor_end_frame": 17},
         "latent_anchor: clips[0] has 22 frames (under 56), so the anchor window must be all of it, 1..22 (got 1..17)"),
        ([39, 124], {"anchor_end_frame": 34},
         "latent_anchor: clips[0] has 39 frames (under 56), so the anchor window must be all of it, 1..39 (got 1..34)"),
        # clips[0] of 56 frames: the grid and the least length hold.
        ([56, 124], {"anchor_start_frame": 18},
         "latent_anchor: the anchor window 18..56 is 39 frames, at least 51 are needed"),
        ([56, 124], {"anchor_start_frame": 2},
         "latent_anchor.anchor_start_frame must be 17m+1 (1, 18, 35, ...) inside clips[0]'s 56 frames (2)"),
        ([56, 124], {"anchor_end_frame": 52},
         "latent_anchor.anchor_end_frame must be a multiple of 17 or clips[0]'s last frame 56 (52)"),
        # The shortest later clip of 39 frames: the ramp is 23 only.
        ([124, 39, 124], {"ramp_end_frame": 24},
         "latent_anchor.ramp_end_frame must be an integer in 23..23 (24; the upper end is F - 22, "
         "F = 39 frames, the shortest clip from clips[1] on)"),
        ([243] * 6, {"ramp_end_frame": 222},
         "latent_anchor.ramp_end_frame must be an integer in 23..221 (222; the upper end is F - 22, "
         "F = 243 frames, the shortest clip from clips[1] on)"),
        ([243] * 6, {"ramp_end_frame": 22},
         "latent_anchor.ramp_end_frame must be an integer in 23..221 (22; the upper end is F - 22, "
         "F = 243 frames, the shortest clip from clips[1] on)"),
    ],
)
def test_the_ranges_are_422(clips, spec, message):
    chain = _chain(clips=[{"num_frames": f} for f in clips], latent_anchor=spec)
    assert _refusal(chain) == message
    # The same text as the shared rule (the engine's _check_spec runs it too).
    settings = h3_chain_math.resolve_latent_anchor_defaults(clips, **spec)
    assert h3_chain_math.latent_anchor_violation(clips, settings) == message


@pytest.mark.parametrize(
    ("clips", "spec"),
    [
        ([56, 124], {"anchor_start_frame": 1, "anchor_end_frame": 51}),
        ([22, 124], {"anchor_start_frame": 1, "anchor_end_frame": 22}),
        ([243] * 6, {"ramp_end_frame": 221, "anchor_start_frame": 18, "anchor_end_frame": 238}),
        ([243] * 6, {"ramp_end_frame": 23, "anchor_start_frame": 103, "anchor_end_frame": 243}),
        ([124, 39, 124], {"ramp_end_frame": 23}),
        ([124, 124], {"strength": 0.0, "cap_contrast_pct": 0, "cap_color_pct": 0}),
    ],
)
def test_the_edges_are_accepted(clips, spec):
    chain = _validated_chain(clips=[{"num_frames": f} for f in clips], latent_anchor=spec)
    for name, value in spec.items():
        assert getattr(chain.latent_anchor, name) == value


V2V_73 = {"source_video": {"video_id": "v", "context_frames": 73}}


@pytest.mark.parametrize(
    ("overrides", "spec", "message"),
    [
        # The ramp's range is the overlap's.
        ({"overlap_pixel_frames": 39}, {"ramp_end_frame": 39},
         "latent_anchor.ramp_end_frame must be an integer in 40..204 (39; the upper end is F - 39, "
         "F = 243 frames, the shortest clip from clips[1] on)"),
        ({"overlap_pixel_frames": 5}, {"ramp_end_frame": 239},
         "latent_anchor.ramp_end_frame must be an integer in 6..238 (239; the upper end is F - 5, "
         "F = 243 frames, the shortest clip from clips[1] on)"),
        # The window must end past the input video's frames.
        (V2V_73, {"anchor_end_frame": 68},
         "latent_anchor.anchor_end_frame must be past the input video's 73 context frames (68)"),
    ],
)
def test_the_overlap_and_the_context_bound_the_ranges(overrides, spec, message):
    assert _refusal(_chain(clips=SIX_243, latent_anchor=spec, **overrides)) == message


def test_the_overlap_and_the_context_edges_are_accepted():
    chain = _validated_chain(clips=SIX_243, overlap_pixel_frames=39, **V2V_73,
                             latent_anchor={"ramp_end_frame": 40, "anchor_end_frame": 85})
    assert (chain.latent_anchor.ramp_end_frame, chain.latent_anchor.anchor_end_frame) == (40, 85)


@pytest.mark.parametrize(
    ("chain", "message"),
    [
        # retake first (with pi-H3 too; one clip, so before the single clip).
        (lambda: _chain(clips=[{"num_frames": 124}], retake={"video_id": "v", "window_start_sec": 0.0},
                        pi_h3="4steps", latent_anchor={"ramp_end_frame": 5}),
         "latent_anchor cannot be combined with retake"),
        # then pi-H3 (before any range; an input video is no conflict, 裁定 120).
        (lambda: _chain(pi_h3="4steps", latent_anchor={"ramp_end_frame": 5}),
         "latent_anchor cannot be combined with pi-H3 (its decode does not read the corrected latents)"),
        # pi-H3 on a one-clip V2V chain: before the single clip.
        (lambda: _chain(clips=[{"num_frames": 39}], source_video={"video_id": "v", "context_frames": 22},
                        pi_h3="4steps", latent_anchor={"ramp_end_frame": 5}),
         "latent_anchor cannot be combined with pi-H3 (its decode does not read the corrected latents)"),
    ],
    ids=["retake", "pi_h3", "pi_h3_v2v_one_clip"],
)
def test_the_conflicts_are_422_in_order(chain, message):
    assert _refusal(chain()) == message


def test_a_v2v_single_clip_reaches_the_rule():
    """With an input video a chain may have one clip (the layout accepts it), so the
    rule's third conflict (a single clip) is the 422 the API now gives (裁定 120)."""
    chain = _chain(clips=[{"num_frames": 39}], source_video={"video_id": "v", "context_frames": 22},
                   latent_anchor={})
    assert _refusal(chain) == "latent_anchor needs at least 2 clips (got 1)"


def test_a_plain_single_clip_never_reaches_the_rule():
    """A plain one-clip chain never reaches the rule's third conflict (a single
    clip) through ``validate_chain``: the schema refuses it, and the layout
    (``compute_h3_chain_layout``, before the anchor's check, as in the
    engine's ``_check_spec``) refuses one built around it. Of the other
    one-clip shapes, a retake is refused as its own conflict above, and an
    input video reaches the rule (``test_a_v2v_single_clip_reaches_the_rule``;
    裁定 120). The rule's own text is the shared one's."""
    with pytest.raises(ValidationError, match="chain requires at least 2 clips"):
        _chain(clips=[{"num_frames": 124}], latent_anchor={})
    chain = _chain(clips=[{"num_frames": 124}, {"num_frames": 124}], pi_h3="4steps", latent_anchor={})
    chain.clips = chain.clips[:1]
    assert _refusal(chain) == "chain needs 2..24 clips (got 1)"
    settings = h3_chain_math.resolve_latent_anchor_defaults([124])
    assert h3_chain_math.latent_anchor_violation([124], settings) == "latent_anchor needs at least 2 clips (got 1)"
    assert h3_chain_math.latent_anchor_violation([124], settings, pi_h3=True).startswith(
        "latent_anchor cannot be combined with pi-H3"
    )


def test_a_refusal_writes_nothing_back():
    chain = _chain(clips=[{"num_frames": 124}, {"num_frames": 39}], latent_anchor={"ramp_end_frame": 24})
    _refusal(chain)
    assert chain.latent_anchor.model_dump() == {
        "strength": None, "ramp_end_frame": 24, "anchor_start_frame": None, "anchor_end_frame": None,
        "cap_contrast_pct": None, "cap_color_pct": None,
    }


def test_off_with_pi_h3_or_a_retake_still_passes():
    _validated_chain(pi_h3="4steps")
    _validated_chain(clips=[{"num_frames": 124}], retake={"video_id": "v", "window_start_sec": 0.0})


def test_http_422_before_any_job_or_upload(three_family_client):
    _activate(three_family_client, "MiniMaxH3")
    before = _job_count(three_family_client)
    cases = [
        ({"latent_anchor": {"ramp_end_frame": 35}},
         "latent_anchor.ramp_end_frame must be an integer in 23..34 (35; the upper end is F - 22, "
         "F = 56 frames, the shortest clip from clips[1] on)"),
        ({"latent_anchor": {}, "pi_h3": "4steps"},
         "latent_anchor cannot be combined with pi-H3 (its decode does not read the corrected latents)"),
        # The upload id does not exist: the 422 comes before the 404.
        ({"latent_anchor": {}, "clips": [{"num_frames": 124}],
          "retake": {"video_id": "nope", "window_start_sec": 0.0}},
         "latent_anchor cannot be combined with retake"),
    ]
    for extra, message in cases:
        r = _post_chain(three_family_client, **extra)
        assert r.status_code == 422, r.text
        error = r.json()["error"]
        assert error["code"] == "VALIDATION_ERROR"
        assert error["detail"][0]["msg"] == f"Value error, {message}"
    assert _job_count(three_family_client) == before


# --------------------------------------------------------------------------- #
# the worker payload
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("overrides", [{}, {FIELD: None}], ids=["omitted", "null"])
def test_off_payload_has_no_key(tmp_path, overrides):
    captured: list[dict] = []
    be = _capturing_backend(captured, CHAIN_DONE_EVENT)
    be.generate_chain(_validated_chain(**overrides), tmp_path / "job", seed=42)
    assert list(captured[-1]) == GOLDEN_CHAIN_KEYS_H3
    assert FIELD not in captured[-1]


def test_on_payload_for_six_243(tmp_path):
    captured: list[dict] = []
    be = _capturing_backend(captured, CHAIN_DONE_EVENT)
    be.generate_chain(_validated_chain(clips=SIX_243, latent_anchor={}), tmp_path / "job", seed=42)
    (payload,) = captured
    assert list(payload) == GOLDEN_CHAIN_KEYS_H3 + [FIELD]
    assert payload[FIELD] == SIX_243_SETTINGS
    assert list(payload[FIELD]) == list(h3_chain_math.LATENT_ANCHOR_FIELDS)
    assert isinstance(payload[FIELD]["strength"], float)
    assert all(type(payload[FIELD][k]) is int for k in h3_chain_math.LATENT_ANCHOR_FIELDS[1:])
    # The rest of the payload is the off one.
    captured.clear()
    be.generate_chain(_validated_chain(clips=SIX_243), tmp_path / "job", seed=42)
    assert {k: v for k, v in payload.items() if k != FIELD} == captured[0]


def test_on_payload_sits_after_te_combined_read_and_before_keep_resident(tmp_path):
    captured: list[dict] = []
    be = _capturing_backend(captured, CHAIN_DONE_EVENT)
    be.generate_chain(
        _validated_chain(
            latent_anchor={"strength": 0.7, "ramp_end_frame": 23}, keep_reference_latents=True,
            keep_text_conditioning=True, te_combined_read=True, keep_resident=True,
        ),
        tmp_path / "job", seed=42,
    )
    (payload,) = captured
    assert list(payload) == GOLDEN_CHAIN_KEYS_H3 + [
        "keep_reference_latents", "keep_text_conditioning", "te_combined_read", FIELD, "keep_resident",
    ]
    assert payload[FIELD] == {
        "strength": 0.7, "ramp_end_frame": 23, "anchor_start_frame": 1, "anchor_end_frame": 124,
        "cap_contrast_pct": 20, "cap_color_pct": 100,
    }


def test_on_payload_with_key_frames_on_clip_0(tmp_path):
    captured: list[dict] = []
    be = _capturing_backend(captured, CHAIN_DONE_EVENT)
    chain = _validated_chain(
        clips=[{"num_frames": 124, "conditioning_images": [{"image_id": "img-1", "frame_idx": 0}]},
               {"num_frames": 124}],
        latent_anchor={},
    )
    be.generate_chain(chain, tmp_path / "job", seed=42, clip_conditioning_paths=[[tmp_path / "a.png"], []])
    assert list(captured[0]) == GOLDEN_CHAIN_KEYS_H3 + [FIELD]


# --------------------------------------------------------------------------- #
# the mock's records
# --------------------------------------------------------------------------- #


def _source_dict_keys(path: Path, predicate) -> list[str]:
    """The string keys of the first dict literal assigned where ``predicate(target)`` holds."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            if any(predicate(t) for t in node.targets):
                return [k.value for k in node.value.keys if isinstance(k, ast.Constant)]
    raise AssertionError(f"no such dict in {path.name}")


def _is_name(name: str):
    return lambda t: isinstance(t, ast.Name) and t.id == name


def _is_subscript(owner: str, key: str):
    return lambda t: (
        isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == owner
        and isinstance(t.slice, ast.Constant) and t.slice.value == key
    )


def test_the_mock_records_are_the_engines_shapes():
    """Read from the engine sources with ``ast`` (no engine import on the app side)."""
    stats = _source_dict_keys(ENGINE_DIR / "latent_anchor.py", _is_name("record"))
    assert tuple(stats) == h3.MOCK_LATENT_ANCHOR_CLIP_STATS
    clip_head = _source_dict_keys(ENGINE_DIR / "chain_h3.py", _is_name("anchor_record"))
    whole = _source_dict_keys(ENGINE_DIR / "chain_h3.py", _is_subscript("h3", "latent_anchor"))
    mock_whole, mock_clip = h3._mock_latent_anchor_records(_validated_chain(latent_anchor={}))
    assert list(mock_clip) == clip_head + list(stats) + ["mock"]
    assert list(mock_whole) == whole + ["mock"]
    # The per-clip keys the engine sets on a clip record.
    source = (ENGINE_DIR / "chain_h3.py").read_text(encoding="utf-8")
    assert 'record["raw_latents_sha256"] = {"video": raw_video_sha}' in source
    assert 'record["latent_anchor"] = anchor_record' in source


def test_the_mock_records_for_six_243():
    whole, clip = h3._mock_latent_anchor_records(_validated_chain(clips=SIX_243, latent_anchor={}))
    assert whole == {
        "formula_version": 1,
        "settings": SIX_243_SETTINGS,
        "anchor_frames": [1, 243],
        "anchor_latents": [0, 71],
        "mu0": None,
        "sigma0": None,
        "applied": True,
        "mock": True,
    }
    assert clip == {
        "N": 14, "ramp_end_frame": 70, **{k: None for k in h3.MOCK_LATENT_ANCHOR_CLIP_STATS}, "mock": True,
    }


@pytest.mark.parametrize(("overlap", "context", "first", "n"), [(22, 22, 7, 14), (39, 73, 22, 9)])
def test_the_mock_records_on_v2v_start_the_latents_past_the_context(overlap, context, first, n):
    """V2V (裁定 120): as the engine's, the window's latents skip the input video's
    encoded ones, and N counts from the overlap's end; ``settings`` and
    ``anchor_frames`` stay the resolved values."""
    chain = _validated_chain(clips=SIX_243, source_video={"video_id": "v", "context_frames": context},
                             overlap_pixel_frames=overlap, latent_anchor={})
    whole, clip = h3._mock_latent_anchor_records(chain)
    assert whole["anchor_latents"] == [first, 71]
    assert whole["anchor_frames"] == [1, 243]
    assert whole["settings"] == SIX_243_SETTINGS == chain.latent_anchor.model_dump()
    assert clip["N"] == n


@pytest.mark.parametrize(
    "spec", [{"strength": 0.0}, {"cap_contrast_pct": 0, "cap_color_pct": 0}], ids=["strength_0", "caps_0"],
)
def test_the_identity_is_recorded_as_not_applied(spec):
    whole, _clip = h3._mock_latent_anchor_records(_validated_chain(latent_anchor=spec))
    assert whole["applied"] is False


def test_mock_chain_over_http_records_it(three_family_client):
    _activate(three_family_client, "MiniMaxH3")
    r = _post_chain(three_family_client, latent_anchor={"strength": 0.8})
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    assert three_family_client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "completed"
    meta = _metadata(three_family_client, job_id)
    settings = {
        "strength": 0.8, "ramp_end_frame": 34, "anchor_start_frame": 1, "anchor_end_frame": 73,
        "cap_contrast_pct": 20, "cap_color_pct": 100,
    }
    # metadata.request: what was used (the defaults written back).
    assert meta["request"][FIELD] == settings
    assert meta["h3"][FIELD] == {
        "formula_version": 1, "settings": settings, "anchor_frames": [1, 73], "anchor_latents": [0, 21],
        "mu0": None, "sigma0": None, "applied": True, "mock": True,
    }
    clips = meta["h3"]["clips"]
    assert len(clips) == 2
    assert FIELD not in clips[0] and "raw_latents_sha256" not in clips[0]
    assert clips[1]["raw_latents_sha256"] is None and clips[1]["latents_sha256"] is None
    assert clips[1][FIELD] == {
        "N": 2, "ramp_end_frame": 34, **{k: None for k in h3.MOCK_LATENT_ANCHOR_CLIP_STATS}, "mock": True,
    }
    # The mp4's recipe is the same metadata (embed_mp4_metadata is on by default).
    if shutil.which("ffprobe"):
        mp4 = three_family_client.app_context.config.output_dir / job_id / "output.mp4"
        recipe = json.loads(video_io.probe_comment_tag(mp4))
        assert recipe["request"][FIELD] == settings


def test_mock_chain_off_over_http_records_null(three_family_client):
    _activate(three_family_client, "MiniMaxH3")
    r = _post_chain(three_family_client)
    assert r.status_code == 202, r.text
    meta = _metadata(three_family_client, r.json()["job_id"])
    assert FIELD in meta["request"] and meta["request"][FIELD] is None
    assert FIELD not in meta["h3"]
    assert all(FIELD not in c and "raw_latents_sha256" not in c for c in meta["h3"]["clips"])


# --------------------------------------------------------------------------- #
# LTX refuses it, without publishing it
# --------------------------------------------------------------------------- #


#: The chain-only fields LTX refuses without publishing them, in the table's order (last).
GATED_FIELDS = {
    FIELD: ({}, LTX_DETAIL),
    "overlap_pixel_frames": (22, "クリップ間の重なり（overlap_pixel_frames）は MiniMax H3 専用です。LTX では使えません。"),
}


@pytest.mark.parametrize("field", GATED_FIELDS)
@pytest.mark.parametrize("adapter", [ltx23, ltx25], ids=["ltx23", "ltx25"])
def test_ltx_refuses_with_the_h3_only_sentence(adapter, field):
    value, detail = GATED_FIELDS[field]
    with pytest.raises(APIError) as ei:
        adapter.reject_chain(_chain(**{field: value}))
    assert ei.value.code == "FEATURE_UNSUPPORTED" and ei.value.status_code == 422
    assert ei.value.detail == detail == ltx23.H3_ONLY_CHAIN_REFUSALS[field]
    assert f"'{field}'" in ei.value.message
    adapter.reject_chain(_chain())  # off (None) is not refused
    # Chain-only (the single table has none) and not published.
    assert field not in {feat for _f, feat, _p in adapter.REJECT_TABLE}
    assert field not in ltx23.H3_ONLY_REFUSALS
    assert field not in adapter.UNSUPPORTED_FEATURES
    assert len(adapter.UNSUPPORTED_FEATURES) == 10


@pytest.mark.parametrize("adapter", [ltx23, ltx25], ids=["ltx23", "ltx25"])
def test_the_gated_rows_are_the_last_chain_rows(adapter):
    assert [row[:2] for row in adapter.CHAIN_REJECT_TABLE[-2:]] == [(f, f) for f in GATED_FIELDS]
    assert adapter.CHAIN_ONLY_CONSTRAINT_GATED == frozenset(GATED_FIELDS)


def test_the_gated_set_is_one_object():
    assert ltx25.CHAIN_ONLY_CONSTRAINT_GATED is ltx23.CHAIN_ONLY_CONSTRAINT_GATED


@pytest.mark.parametrize("base_model", ["LTX23", "LTX25"])
def test_ltx_refuses_over_http(three_family_client, base_model):
    _activate(three_family_client, base_model)
    before = _job_count(three_family_client)
    body = {"prompt": PROMPT, "clips": [{"num_frames": 25}, {"num_frames": 25}]}
    r = three_family_client.post("/api/v1/generate/chain", json={**body, FIELD: {"strength": 0.5}})
    assert r.status_code == 422, r.text
    error = r.json()["error"]
    assert error["code"] == "FEATURE_UNSUPPORTED"
    assert error["detail"] == LTX_DETAIL
    assert _job_count(three_family_client) == before


def test_an_ltx_chain_records_null(three_family_client):
    """Every chain job's ``metadata.request`` carries the field, null when off
    (LTX included; the expected change of 台帳 §1-308)."""
    _activate(three_family_client, "LTX23")
    r = three_family_client.post(
        "/api/v1/generate/chain",
        json={"prompt": PROMPT, "width": 384, "height": 256, "clips": [{"num_frames": 25}, {"num_frames": 25}],
              FIELD: None},
    )
    assert r.status_code == 202, r.text
    meta = _metadata(three_family_client, r.json()["job_id"])
    assert FIELD in meta["request"] and meta["request"][FIELD] is None
