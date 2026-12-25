"""What both LTX adapters send to their worker, and what they relay back. Torch-free.

LTX 2.3 and LTX 2.5 build all of this in separate product code, single and chain
again apart, so every row runs once per path: ``ltx23-generate`` and so on. A row
that names fewer paths is a knob the others do not have.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from services import video_io
from services.engines.ltx import adapter as ltx23
from services.engines.ltx.adapter import GenerationOutcome
from services.engines.ltx25 import adapter as ltx25
from services.lora_registry import ResolvedLora
from test_ltx25_adapter import (
    PLAIN_PAYLOAD_25,
    PROMPT,
    _capturing_backend,
    _chain_request,
    _request,
    assert_same_wire,
)

SINGLE = ["ltx23-generate", "ltx25-generate"]
CHAIN = ["ltx23-generate_chain", "ltx25-generate_chain"]
LTX23 = ["ltx23-generate", "ltx23-generate_chain"]
LTX25 = ["ltx25-generate", "ltx25-generate_chain"]
ALL = SINGLE + CHAIN

#: The request behind the plain payloads: no scalar is at its default.
_SCALARS = {"width": 640, "height": 384, "frame_rate": 25.0, "seed": 123, "num_inference_steps": 11}
PLAIN_REQUEST = {
    "generate": {**_SCALARS, "num_frames": 33},
    "generate_chain": {
        **_SCALARS,
        "overlap_frames": 3,
        "overlap_strength": 0.25,
        "clips": [{"num_frames": 33}, {"num_frames": 41}],
    },
}
#: The plain payloads in wire order, without the three keys a default job adds.
PLAIN_PAYLOAD = {
    "ltx23-generate": {
        "op": "generate",
        "prompt": PROMPT,
        "seed": 123,
        "height": 384,
        "width": 640,
        "num_frames": 33,
        "frame_rate": 25.0,
        "num_steps": 11,
        "images": [],
        "loras": [],
        "reference_video": None,
        "output_path": None,  # filled in per test
    },
    # The two chain ops are one contract.
    "ltx23-generate_chain": PLAIN_PAYLOAD_25["generate_chain"],
    "ltx25-generate": PLAIN_PAYLOAD_25["generate"],
    "ltx25-generate_chain": PLAIN_PAYLOAD_25["generate_chain"],
}
_CHAIN_MATERIAL = "source audio_source retake end_source loras reference_video"
#: Every key a job can add, in the order the adapter appends them.
ADDED_KEYS = {
    "ltx23-generate": (
        "nag attention_backend block_swap_prefetch keep_resident fused_gguf_dequant_kernel "
        "keep_text_conditioning vae_mode outpaint inpaint"
    ),
    "ltx23-generate_chain": (
        f"{_CHAIN_MATERIAL} nag attention_backend block_swap_prefetch keep_resident "
        "fused_gguf_dequant_kernel keep_text_conditioning vae_mode stage2_window"
    ),
    "ltx25-generate": (
        "block_swap_prefetch fused_gguf_dequant_kernel keep_resident attention_backend "
        "outpaint inpaint alpha_gen nag keep_resident_embeddings keep_text_conditioning"
    ),
    "ltx25-generate_chain": (
        f"{_CHAIN_MATERIAL} stage2_window block_swap_prefetch fused_gguf_dequant_kernel "
        "keep_resident attention_backend nag keep_resident_embeddings keep_text_conditioning"
    ),
}
_NO_KEY = "(no key)"


def _run(
    path, out, overrides=None, material=None, event=None, asked=None
) -> tuple[list[dict], GenerationOutcome]:
    family, op = path.split("-")
    cls = {"ltx23": ltx23._RealBackend, "ltx25": ltx25._RealBackend25}[family]
    build = {"generate": _request, "generate_chain": _chain_request}[op]
    sent: list[dict] = []
    request = build(**{**PLAIN_REQUEST[op], **(overrides or {})})
    be = _capturing_backend(sent, event, cls, asked)
    return sent, getattr(be, op)(request, out, **(material or {}))


def _check_payload(path, out, overrides=None, material=None, changes=None) -> None:
    """The whole payload is the plain one plus ``changes``, in wire order."""
    [payload], _outcome = _run(path, out, overrides, material)
    expected = PLAIN_PAYLOAD[path] | {
        "output_path": str(out / "output.mp4"),
        "attention_backend": "sage",
        "block_swap_prefetch": True,
        "fused_gguf_dequant_kernel": True,
    }
    if "clips" in (overrides or {}):
        expected["clips"] = [
            {"prompt": PROMPT, "num_frames": clip["num_frames"], "images": []}
            for clip in overrides["clips"]
        ]
    expected |= changes or {}
    order = [*PLAIN_PAYLOAD[path], *ADDED_KEYS[path].split()]
    keys = sorted((k for k in expected if expected[k] != _NO_KEY), key=order.index)
    assert_same_wire(payload, {k: expected[k] for k in keys})


def _per_path(rows: list[tuple]) -> list:
    return [
        pytest.param(path, *row, id=f"{path}-{name}")
        for name, paths, *row in rows
        for path in paths
    ]


@pytest.mark.parametrize("path", ALL)
def test_default_payload_key_set_is_unchanged_by_acceleration(path, tmp_path):
    """A plain job's whole payload. The only knobs in it are the three whose default is on."""
    _check_payload(path, tmp_path)


# --------------------------------------------------------------------------- #
# knobs: a key rides only when it is not what an absent key means to the worker
# --------------------------------------------------------------------------- #

_NAG = {
    "nag_enabled": True,
    "negative_prompt": "blurry, low quality",
    "nag_scale": 7.5,
    "nag_tau": 3.5,
    "nag_alpha": 0.5,
    "vsf_scale": 3.0,
}
_NAG_BLOCK = {
    "negative_prompt": "blurry, low quality",
    "scale": 7.5,
    "tau": 3.5,
    "alpha": 0.5,
    "method": "nag",
    "vsf_scale": 3.0,
}
_SHARED_KNOBS = {"keep_resident": True, "keep_text_conditioning": True}
_NO_PREFETCH = {"block_swap_prefetch": _NO_KEY}
_NO_FUSED = {"fused_gguf_dequant_kernel": _NO_KEY}

#: (name, paths, request overrides, changes to the plain payload)
KNOBS = [
    # The frontend sends the whole schema, so a default arrives spelt out.
    ("defaults_spelt_out", ALL, {
        "block_swap_prefetch": True, "fused_gguf_dequant_kernel": True, "keep_resident": False,
        "keep_resident_embeddings": False, "attention_backend": "sage", "vae_mode": "default",
        "nag_enabled": False, "negative_prompt": "", "nag_scale": 11.0, "nag_tau": 2.5,
        "nag_alpha": 0.25, "neg_method": "nag", "vsf_scale": 1.5,
    }, {}),
    ("blocks_spelt_out_none", SINGLE, {"outpaint": None, "inpaint": None, "alpha_gen": None}, {}),
    ("prefetch_off", ALL, {"block_swap_prefetch": False}, _NO_PREFETCH),
    ("fused_kernel_off", ALL, {"fused_gguf_dequant_kernel": False}, _NO_FUSED),
    ("both_off", ALL, {"block_swap_prefetch": False, "fused_gguf_dequant_kernel": False},
     _NO_PREFETCH | _NO_FUSED),
    ("keep_resident", ALL, {"keep_resident": True}, {"keep_resident": True}),
    ("keep_resident_embeddings", LTX25,
     {"keep_resident_embeddings": True}, {"keep_resident_embeddings": True}),
    ("attention_backend", ALL, {"attention_backend": "sdpa"}, {"attention_backend": _NO_KEY}),
    ("vae_mode", LTX23, {"vae_mode": "prune_vaed"}, {"vae_mode": "prune_vaed"}),
    ("nag", ALL, _NAG, {"nag": _NAG_BLOCK}),
    ("nag_off_text_kept", ALL, {**_NAG, "nag_enabled": False}, {}),
    ("vsf", ALL, {**_NAG, "neg_method": "vsf"}, {"nag": {**_NAG_BLOCK, "method": "vsf"}}),
    ("chunked_upsample", CHAIN, {"chunked_upsample": True}, {"chunked_upsample": True}),
    ("stage2_window", CHAIN,
     {"stage2_window": "high_resolution"}, {"stage2_window": "high_resolution"}),
    ("all_on", LTX23, {**_NAG, **_SHARED_KNOBS, "vae_mode": "prune_vaed"},
     {"nag": _NAG_BLOCK, **_SHARED_KNOBS, "vae_mode": "prune_vaed"}),
    ("all_on", LTX25, {**_NAG, **_SHARED_KNOBS, "keep_resident_embeddings": True},
     {"nag": _NAG_BLOCK, **_SHARED_KNOBS, "keep_resident_embeddings": True}),
]


@pytest.mark.parametrize("path, overrides, changes", _per_path(KNOBS))
def test_a_knob_changes_only_its_own_key(path, overrides, changes, tmp_path):
    _check_payload(path, tmp_path, overrides, None, changes)


# --------------------------------------------------------------------------- #
# material: files the orchestrator prepared, passed as keyword arguments
# --------------------------------------------------------------------------- #

_KEYFRAMES = [
    {"image_id": "img-1", "frame_idx": 8, "strength": 0.9},
    {"image_id": "img-2", "frame_idx": 24, "strength": 0.4},
]
_KEYFRAME_PATHS = [Path("a.png"), Path("b.png")]
_KEYFRAME_BLOCK = [
    {"path": "a.png", "frame_idx": 8, "strength": 0.9},
    {"path": "b.png", "frame_idx": 24, "strength": 0.4},
]
_REFERENCE = {"reference_video_id": "vid-1", "loras": [{"name": "control"}]}
_REFERENCE_PATHS = {
    "lora_paths": [(Path("control.safetensors"), 1.0, "canny")],
    "reference_video_path": Path("ref.mp4"),
}
_CONTROL_LORA = {"loras": [{"path": "control.safetensors", "strength": 1.0}]}
_REFERENCE_BLOCKS = {
    **_CONTROL_LORA,
    "reference_video": {"path": "ref.mp4", "strength": 1.0, "preprocess": "canny"},
}
_INPAINT = {
    **_REFERENCE,
    "inpaint": {"mask_video_id": "m", "blend_dilation_stage1": 12, "blend_dilation_stage2": 3},
}
_INPAINT_PATHS = {
    **_REFERENCE_PATHS,
    "inpaint_source_path": Path("window.mp4"),
    "inpaint_mask_path": Path("mask.mp4"),
}
_ALPHA = {**_REFERENCE, "alpha_gen": {"working_width": 630, "working_height": 380}}
_ALPHA_LIGHT = {**_REFERENCE, "alpha_gen": {**_ALPHA["alpha_gen"], "one_stage": False}}
_V2V = {"source_video": {"video_id": "vid-1", "context_frames": 25}}
_V2V_PATHS = {"source_tail_path": Path("tail.mp4"), "source_context_frames": 25}
_V2V_BLOCK = {"source": {"path": "tail.mp4", "context_frames": 25}}
_AUDIO = {"source_audio": {"audio_id": "aud-1"}}
_AUDIO_PATH = {"source_audio_path": Path("voice.wav")}
_AUDIO_BLOCK = {"audio_source": {"path": "voice.wav"}}
_RETAKE = {
    "clips": [{"num_frames": 73}],
    "retake": {"video_id": "vid-1", "window_start_sec": 1.5},
}
_RETAKE_PATH = {"retake_window_path": Path("window.mp4")}
_END = {"end_source": {"video_id": "vid-2", "context_frames": 24}}
_END_PATHS = {"end_source_path": Path("end.mp4"), "end_source_context_frames": 24}
_END_BLOCK = {"end_source": {"path": "end.mp4", "context_frames": 24, "strength": 1.0}}

#: (name, paths, request overrides, keyword arguments, changes to the plain payload)
MATERIAL = [
    ("keyframes", SINGLE, {"conditioning_images": _KEYFRAMES},
     {"conditioning_image_paths": _KEYFRAME_PATHS}, {"images": _KEYFRAME_BLOCK}),
    # Stage 2 gets the trimmed shared prompt; a clip's stage 1 adds the clip's own.
    ("clip_prompts_and_keyframes", CHAIN,
     {"prompt": "  a harbour \n", "clips": [
         {"num_frames": 33, "prompt": " gulls overhead\n", "conditioning_images": _KEYFRAMES},
         {"num_frames": 41}]},
     {"clip_conditioning_paths": [_KEYFRAME_PATHS, []]},
     {"prompt": "a harbour", "clips": [
         {"prompt": "a harbour gulls overhead", "num_frames": 33, "images": _KEYFRAME_BLOCK},
         {"prompt": "a harbour", "num_frames": 41, "images": []}]}),
    ("keyframes_on_a_later_clip", CHAIN,
     {"clips": [
         {"num_frames": 33, "conditioning_images": _KEYFRAMES[:1]},
         {"num_frames": 41, "conditioning_images": _KEYFRAMES[1:]}]},
     {"clip_conditioning_paths": [_KEYFRAME_PATHS[:1], _KEYFRAME_PATHS[1:]]},
     {"clips": [
         {"prompt": PROMPT, "num_frames": 33, "images": _KEYFRAME_BLOCK[:1]},
         {"prompt": PROMPT, "num_frames": 41, "images": _KEYFRAME_BLOCK[1:]}]}),
    # ``audio_strength`` rides only when the adapter has one, and 0 is one.
    ("loras", ALL, {"loras": [{"name": "style"}]},
     {"lora_paths": [
         (Path("plain.safetensors"), 0.6, "none"),
         ResolvedLora(Path("muted.safetensors"), 0.7, "none", 0.0),
         ResolvedLora(Path("voiced.safetensors"), 0.8, "none", 0.4)]},
     {"loras": [
         {"path": "plain.safetensors", "strength": 0.6},
         {"path": "muted.safetensors", "strength": 0.7, "audio_strength": 0.0},
         {"path": "voiced.safetensors", "strength": 0.8, "audio_strength": 0.4}]}),
    ("no_loras", ALL, {}, {"lora_paths": []}, {}),
    ("reference", ALL, _REFERENCE, _REFERENCE_PATHS, _REFERENCE_BLOCKS),
    ("reference_strengths", ALL,
     {**_REFERENCE, "reference_video_strength": 0.8, "conditioning_attention_strength": 0.6},
     {**_REFERENCE_PATHS, "lora_paths": [(Path("control.safetensors"), 1.0, "depth")]},
     {**_CONTROL_LORA, "reference_video": {
         "path": "ref.mp4", "strength": 0.8, "preprocess": "depth", "attention_strength": 0.6}}),
    ("outpaint", SINGLE,
     {**_REFERENCE, "outpaint": {
         "pad_left": 64, "pad_right": 128, "pad_top": 32, "pad_bottom": 96,
         "blend_dilation_stage1": 12, "blend_dilation_stage2": 3, "freeze_source_audio": False}},
     {**_REFERENCE_PATHS, "outpaint_source_path": Path("upload.mp4")},
     {**_REFERENCE_BLOCKS, "outpaint": {
         "source_path": "upload.mp4", "canvas_width": 640, "canvas_height": 384,
         "pad_left": 64, "pad_right": 128, "pad_top": 32, "pad_bottom": 96,
         "blend_dilation_stage1": 12, "blend_dilation_stage2": 3, "freeze_source_audio": False}}),
    ("inpaint", SINGLE, _INPAINT, _INPAINT_PATHS,
     {**_REFERENCE_BLOCKS, "inpaint": {
         "source_path": "window.mp4", "mask_path": "mask.mp4",
         "canvas_width": 640, "canvas_height": 384, "source_width": 600, "source_height": 370,
         "blend_dilation_stage1": 12, "blend_dilation_stage2": 3}}),
    ("alpha_gen", ["ltx25-generate"], _ALPHA, _REFERENCE_PATHS,
     {**_REFERENCE_BLOCKS, "alpha_gen": {"mode": "one_stage"}}),
    # The light mode is the ordinary two-stage job with the reference attached.
    ("alpha_gen_light", ["ltx25-generate"], _ALPHA_LIGHT, _REFERENCE_PATHS, _REFERENCE_BLOCKS),
    ("v2v", CHAIN, _V2V, _V2V_PATHS, _V2V_BLOCK),
    ("a2v", CHAIN, _AUDIO, _AUDIO_PATH, _AUDIO_BLOCK),
    ("a2v_full_length", CHAIN,
     {**_AUDIO, "clips": [{"num_frames": 121}], "stage2_window": "full_length"},
     _AUDIO_PATH, {**_AUDIO_BLOCK, "stage2_window": "full_length"}),
    ("a2v_three_clips", CHAIN,
     {**_AUDIO, "clips": [{"num_frames": 121}, {"num_frames": 97}, {"num_frames": 73}]},
     _AUDIO_PATH, _AUDIO_BLOCK),
    ("retake", CHAIN, _RETAKE, _RETAKE_PATH, {"retake": {
        "path": "window.mp4", "head_px": 25, "tail_px": 24, "regenerate_audio": True}}),
    ("retake_glue_and_audio", CHAIN,
     {**_RETAKE, "retake": {
         **_RETAKE["retake"], "head_px": 33, "tail_px": 32, "regenerate_audio": False}},
     _RETAKE_PATH, {"retake": {
         "path": "window.mp4", "head_px": 33, "tail_px": 32, "regenerate_audio": False}}),
    ("end_source", CHAIN, _END, _END_PATHS, _END_BLOCK),
    ("end_source_strength", CHAIN, _END, {**_END_PATHS, "end_source_strength": 0.7},
     {"end_source": {**_END_BLOCK["end_source"], "strength": 0.7}}),
    ("v2v_and_end_source", CHAIN, {**_V2V, **_END}, {**_V2V_PATHS, **_END_PATHS},
     {**_V2V_BLOCK, **_END_BLOCK}),
    # Half of a pair adds nothing.
    ("v2v_path_only", CHAIN, _V2V, {"source_tail_path": Path("tail.mp4")}, {}),
    ("v2v_frames_only", CHAIN, _V2V, {"source_context_frames": 25}, {}),
    ("retake_path_only", CHAIN, {}, _RETAKE_PATH, {}),
    ("retake_request_only", CHAIN, _RETAKE, {}, {}),
    ("end_source_path_only", CHAIN, _END, {"end_source_path": Path("end.mp4")}, {}),
    ("end_source_frames_only", CHAIN, _END, {"end_source_context_frames": 24}, {}),
]


@pytest.fixture()
def only_the_window_has_a_size(monkeypatch):
    """The inpaint block takes the source size from the cut window, not the canvas."""
    sizes = {"window.mp4": (600, 370)}
    monkeypatch.setattr(video_io, "probe_resolution", lambda path: sizes.get(str(path)))


@pytest.mark.parametrize("path, overrides, material, changes", _per_path(MATERIAL))
def test_material_adds_only_its_own_block(
    path, overrides, material, changes, tmp_path, only_the_window_has_a_size
):
    _check_payload(path, tmp_path, overrides, material, changes)


@pytest.mark.parametrize("path", SINGLE)
@pytest.mark.parametrize(
    "missing, message",
    [
        ({"inpaint_mask_path": None}, "mask video path never reached"),
        ({"inpaint_source_path": None}, "cut window's path never reached"),
        ({"inpaint_source_path": Path("broken.mp4")}, "could not probe the cut window"),
    ],
    ids=["no_mask", "no_window", "unreadable_window"],
)
def test_an_inpaint_job_without_its_material_stops(
    path, missing, message, tmp_path, only_the_window_has_a_size
):
    with pytest.raises(RuntimeError, match=message):
        _run(path, tmp_path, _INPAINT, {**_INPAINT_PATHS, **missing})
    assert not (tmp_path / "output.mp4").exists()  # nothing was sent


@pytest.mark.parametrize("path", ALL)
def test_crop_output_is_an_app_side_post_process(path, tmp_path, monkeypatch):
    """The worker writes the full frame to ``_full.mp4``; the app crops it afterwards."""
    cropped: list[tuple] = []

    def _crop(src, dst, width, height):
        cropped.append((Path(src), Path(dst), width, height))
        Path(dst).write_bytes(b"x")

    monkeypatch.setattr(video_io, "crop_mp4", _crop)
    [payload], _outcome = _run(path, tmp_path, {"crop_output": {"width": 600, "height": 370}})
    assert payload["output_path"] == str(tmp_path / "_full.mp4")
    assert cropped == [(tmp_path / "_full.mp4", tmp_path / "output.mp4", 600, 370)]


_AS_SINGLE = {"chain": False, "prefix": "generate"}
_AS_CHAIN = {"chain": True, "prefix": "chain"}


@pytest.mark.parametrize("path, overrides, reading", _per_path([
    ("single", ["ltx23-generate"], {}, _AS_SINGLE),
    ("single", ["ltx25-generate"], {}, {**_AS_SINGLE, "one_stage": False}),
    ("alpha_gen", ["ltx25-generate"], _ALPHA, {**_AS_SINGLE, "one_stage": True}),
    ("alpha_gen_light", ["ltx25-generate"], _ALPHA_LIGHT, {**_AS_SINGLE, "one_stage": False}),
    ("chain", CHAIN, {}, _AS_CHAIN),
]))
def test_each_job_reads_its_progress_as_what_it_is(path, overrides, reading, tmp_path):
    """The progress bar's fraction depends on it: only Alpha Gen's one-stage mode
    has a single full-size stage."""
    asked: list[dict] = []
    _run(path, tmp_path, overrides, asked=asked)
    assert asked == [reading]


# --------------------------------------------------------------------------- #
# the outcome: the worker's ``done`` event, relayed for metadata.json
# --------------------------------------------------------------------------- #

#: A different value under every name, so a relay that reads its neighbour fails.
_REPORT = {
    "seed_used": 4242,
    "peak_vram_mb": 7001,
    "peak_vram_reserved_mb": 8002,
    "attention_used": "sage->sdpa",
    "block_swap_prefetch_used": "on->off",
    "fused_gguf_dequant_kernel_used": "on",
    "keep_resident_used": "off",
    "vae_mode_used": "conv",
}
_EMBEDDINGS = {"keep_resident_embeddings_used": "kept"}
_LTX23_REPORT, _LTX25_REPORT = {"te_cache": "hit"}, {"encode_fps": 24}
_INPAINT_REPORT = {"mask_proof": {"decoded_frames": 25}}
_CHAIN_REPORT = {"num_clips": 2, "ltx25": {"stage1_eta": 1.0}}
_DONE = {
    "event": "done", **_REPORT, **_EMBEDDINGS,
    "ltx23": _LTX23_REPORT, "ltx25": _LTX25_REPORT, "inpaint": _INPAINT_REPORT,
    "chain": _CHAIN_REPORT,
}
#: What the outcome says about the path itself, then what only that path relays.
_IDENTITY = {
    "ltx23-generate": {"generation_mode": "t2v", "backend": "ltx-distilled"},
    "ltx23-generate_chain": {"generation_mode": "chain", "backend": "ltx-distilled"},
    "ltx25-generate": {"generation_mode": "t2v", "backend": "ltx25-distilled"},
    "ltx25-generate_chain": {"generation_mode": "chain", "backend": "ltx25-distilled"},
}
_RELAYED = {
    "ltx23-generate": {"ltx23": _LTX23_REPORT, "inpaint": _INPAINT_REPORT},
    "ltx23-generate_chain": {"chain_metadata": _CHAIN_REPORT},
    "ltx25-generate": {**_EMBEDDINGS, "ltx25": _LTX25_REPORT, "inpaint": _INPAINT_REPORT},
    # A chain's LTX 2.5 facts stay inside ``chain_metadata``.
    "ltx25-generate_chain": {**_EMBEDDINGS, "chain_metadata": _CHAIN_REPORT},
}


@pytest.mark.parametrize("path", ALL)
def test_the_outcome_relays_every_report_verbatim(path, tmp_path):
    _sent, outcome = _run(path, tmp_path, event=_DONE)
    assert outcome == GenerationOutcome(
        output_path=tmp_path / "output.mp4", **_REPORT, **_IDENTITY[path], **_RELAYED[path]
    )


@pytest.mark.parametrize("path", ALL)
def test_a_silent_worker_leaves_every_report_none(path, tmp_path):
    """"Not reported" stays None; only the seed falls back to the request's."""
    _sent, outcome = _run(path, tmp_path, event={"event": "done"})
    assert outcome == GenerationOutcome(
        output_path=tmp_path / "output.mp4", seed_used=123, peak_vram_mb=None, **_IDENTITY[path]
    )
