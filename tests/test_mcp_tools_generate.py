"""Contract tests for mcp_server/tools/uploads.py and tools/generate.py.

Two doubles, as in test_mcp_tools_system.py:
  * ``_client_for_app`` -- the real mock-backend FastAPI app over
    ``httpx.ASGITransport``, for a few round trips per tool.
  * ``_capture_handler`` on ``httpx.MockTransport`` -- records which HTTP calls
    happen and the JSON body a tool POSTs. The server drops keys it does not know
    without a word, so ``_assert_server_fields`` also looks every sent key up in
    the server's request model.
"""

from __future__ import annotations

import functools
import json
import math
import shutil
import struct
import subprocess
import wave
from pathlib import Path
from typing import get_args

import anyio
import httpx
import pytest
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import BaseModel

import h3_chain_math
from api.models import (
    AlphaGenRequest,
    ChainClip,
    ChainClipSourceAudioSpec,
    ConditioningImage,
    GenerateChainRequest,
    GenerateRequest,
    LoraSpec,
    ReferenceInput,
)
from mcp_server.client import BackendClient, set_client
from mcp_server.params import (
    ChainClipArg,
    ChainClipSourceAudioArg,
    ConditioningImageArg,
    LoraArg,
    ReferenceArg,
)
from mcp_server.server import build_server
from mcp_server.settings import Settings
from mcp_server.tools import generate, jobs, outputs, uploads


def _client_for_app(app, output_dir: Path) -> BackendClient:
    transport = httpx.ASGITransport(app=app)
    settings = Settings(base_url="http://testserver", api_key=None, output_dir=output_dir)
    return BackendClient(settings, transport=transport)


def _client_for_handler(handler, output_dir: Path = Path(".")) -> BackendClient:
    settings = Settings(base_url="http://testserver", api_key=None, output_dir=output_dir)
    return BackendClient(settings, transport=httpx.MockTransport(handler))


@pytest.fixture(autouse=True)
def _reset_client():
    set_client(None)
    yield
    set_client(None)


# ---- GET /models answers and the capturing handler ---------------------------


def _listing(active_constraints: dict) -> dict:
    """A GET /models answer whose active base model serves ``active_constraints``;
    the inactive entry serves every key the tools look for and must not count."""
    every_key = {
        "outpaint": {}, "inpaint": {},
        "chain": {"overlap_frames": 5, "source_audio": {}, "latent_anchor": {}},
    }
    return {
        "base_models": [
            {"id": "Inactive", "active": False, "constraints": every_key},
            {"id": "Active", "active": True, "constraints": active_constraints},
        ]
    }


def _h3_listing() -> dict:
    return _listing({
        "dimension_multiple": 32,
        "outpaint": {"audio_strength": {"default": 0.5}},
        "inpaint": {"audio_strength": {"default": 0.5}},
        "chain": {
            "overlap_frames": 22,
            "source_audio": {"strength": {"default": 0.5}},
            "latent_anchor": {"strength": {"default": 1.0}},
        },
    })


def _ltx_listing() -> dict:
    return _listing({"dimension_multiple": 64, "sampling": None})


def _capture_handler(captured: dict, models):
    """GET -> ``models`` (a dict: 200; None: an error envelope; an exception:
    raised from the transport), POST -> 202.

    Every request lands in ``captured["calls"]`` as ``(method, path)``: the tools
    swallow any exception of GET /models, so a handler that raises proves nothing.
    The POST is kept as ``captured["raw"]`` and, parsed, ``captured["body"]``.
    """
    captured["calls"] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured["calls"].append((request.method, request.url.path.removeprefix("/api/v1")))
        if request.method == "GET":
            if isinstance(models, BaseException):
                raise models
            if models is None:
                return httpx.Response(500, json={"error": {"code": "INTERNAL", "message": "boom"}})
            return httpx.Response(200, json=models)
        captured["raw"] = request.content
        captured["body"] = json.loads(request.content)
        return httpx.Response(202, json={
            "job_id": "j1", "status": "queued", "created_at": "t",
            "num_clips": len(captured["body"].get("clips", [])),
        })

    return handler


#: Per tool: the arguments every call below starts from, and the body they make.
_BASE_ARGS = {
    "submit_generate": {"prompt": "a prompt"},
    "submit_chain": {
        "prompt": "a prompt",
        "clips": [ChainClipArg(num_frames=25), ChainClipArg(num_frames=33)],
    },
    "submit_alpha_gen": {"reference_video_id": "vid", "num_frames": 9},
}
_BASE_BODY = {
    "submit_generate": {
        "prompt": "a prompt", "width": 512, "height": 320, "num_frames": 49,
        "frame_rate": 24.0, "seed": -1,
    },
    "submit_chain": {
        "prompt": "a prompt", "width": 512, "height": 320, "frame_rate": 24.0, "seed": -1,
        "overlap_frames": 3, "overlap_strength": 0.5,
        "clips": [{"num_frames": 25}, {"num_frames": 33}], "chunked_upsample": True,
    },
    "submit_alpha_gen": {
        "reference_video_id": "vid", "num_frames": 9, "window_start_sec": 0.0, "seed": -1,
        "light_mode": False,
    },
}
_SERVER_MODEL = {
    "submit_generate": GenerateRequest,
    "submit_chain": GenerateChainRequest,
    "submit_alpha_gen": AlphaGenRequest,
}


def _submit(tool: str, models, **kwargs) -> tuple[dict, dict]:
    """Runs ``tool`` with its base arguments and ``kwargs``; ``(captured, result)``."""
    captured: dict = {}
    set_client(_client_for_handler(_capture_handler(captured, models)))
    call = functools.partial(getattr(generate, tool), **{**_BASE_ARGS[tool], **kwargs})
    return captured, anyio.run(call)


def _refusal(tool: str, models, **kwargs) -> tuple[str, list]:
    """The ToolError's text and the HTTP calls made before it."""
    captured: dict = {}
    set_client(_client_for_handler(_capture_handler(captured, models)))
    call = functools.partial(getattr(generate, tool), **{**_BASE_ARGS[tool], **kwargs})
    with pytest.raises(ToolError) as exc_info:
        anyio.run(call)
    return str(exc_info.value), captured["calls"]


def _model_in(annotation):
    """The pydantic model inside ``X``, ``X | None`` or ``list[X]``, else None."""
    args = get_args(annotation)
    if args:
        return next(filter(None, map(_model_in, args)), None)
    is_model = isinstance(annotation, type) and issubclass(annotation, BaseModel)
    return annotation if is_model else None


def _assert_server_fields(model: type[BaseModel], body: dict) -> None:
    """Every key of ``body``, nested ones included, is a field of the server's model."""
    for key, value in body.items():
        assert key in model.model_fields, f"{model.__name__} has no field {key!r}"
        nested = _model_in(model.model_fields[key].annotation)
        if nested is not None:
            for item in value if isinstance(value, list) else [value]:
                _assert_server_fields(nested, item)


def _assert_adds(tool: str, models, kwargs: dict, added: dict) -> tuple[dict, dict]:
    """``kwargs`` change the base body by exactly ``added``, in fields the server has."""
    captured, result = _submit(tool, models, **kwargs)
    assert captured["body"] == {**_BASE_BODY[tool], **added}
    _assert_server_fields(_SERVER_MODEL[tool], captured["body"])
    return captured, result


# ---- media for the real-app tests --------------------------------------------


def _need_ffprobe():
    if shutil.which("ffprobe") is None or shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg / ffprobe not on PATH")


def _make_av_mp4(path: Path, seconds: float = 3.0) -> Path:
    """A tiny 24 fps mp4 with a 440 Hz audio track."""
    from services import video_io

    cmd = [
        video_io.ffmpeg_path(), "-y", "-f", "lavfi", "-i", "color=c=red:s=64x64:r=24",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", f"{seconds:g}",
        "-c:a", "aac", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return path


def _make_wav(path: Path, *, seconds: float, sr: int = 16000) -> Path:
    """A mono 16-bit square wave (the server refuses a silent file)."""
    n = int(round(seconds * sr))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(struct.pack("<%dh" % n, *[1000 if (i // 40) % 2 == 0 else -1000 for i in range(n)]))
    return path


def _metadata_of(output_dir: Path, job_id: str) -> dict:
    return json.loads((output_dir / job_id / "metadata.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------- uploads ---


def test_upload_image_happy_path_via_mcp_app(mcp_app, tmp_path, png_bytes):
    app, output_dir = mcp_app
    set_client(_client_for_app(app, output_dir))

    img_path = tmp_path / "photo.png"
    img_path.write_bytes(png_bytes)

    result = anyio.run(uploads.upload_image, str(img_path))

    assert result["image_id"]
    assert result["stored_path"].endswith("/input.png")
    assert result["width"] == 64
    assert result["height"] == 48


@pytest.mark.parametrize(
    ("tool", "filename", "exists", "code"),
    [
        pytest.param(uploads.upload_image, "gone.png", False, "FILE_NOT_FOUND", id="missing_file"),
        # An extension another tool takes: each tool must read its own list.
        pytest.param(uploads.upload_image, "a.mp4", True, "UPLOAD_INVALID_TYPE", id="image"),
        pytest.param(uploads.upload_video, "a.wav", True, "UPLOAD_INVALID_TYPE", id="video"),
        pytest.param(uploads.upload_audio, "a.png", True, "UPLOAD_INVALID_TYPE", id="audio"),
    ],
)
def test_upload_precheck_refuses_before_any_http_call(tmp_path, tool, filename, exists, code):
    captured: dict = {}
    set_client(_client_for_handler(_capture_handler(captured, None)))
    path = tmp_path / filename
    if exists:
        path.write_bytes(b"x")

    with pytest.raises(ToolError) as exc_info:
        anyio.run(tool, str(path))

    assert str(exc_info.value).startswith(f"{code}: ")
    assert captured["calls"] == []


def test_upload_video_trim_rides_on_the_query_only_when_given(tmp_path):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["params"] = dict(request.url.params)
        return httpx.Response(200, json={"video_id": "v-1"})

    set_client(_client_for_handler(handler))
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fake\x00")

    anyio.run(functools.partial(
        uploads.upload_video, str(clip), trim_start_sec=1.5, trim_duration_sec=2.0))
    assert captured["params"] == {"trim_start_sec": "1.5", "trim_duration_sec": "2.0"}
    anyio.run(functools.partial(
        uploads.upload_video, str(clip), max_frames=49, trim_start_sec=0.0, trim_duration_sec=2.0))
    assert captured["params"] == {"max_frames": "49", "trim_start_sec": "0.0", "trim_duration_sec": "2.0"}
    # Omitted: no query at all.
    anyio.run(uploads.upload_video, str(clip))
    assert captured["params"] == {}


def test_upload_video_trim_through_the_real_app(mcp_app, tmp_path):
    # The names are the server's own query parameters: the upload comes back cut.
    _need_ffprobe()
    app, output_dir = mcp_app
    set_client(_client_for_app(app, output_dir))
    clip = _make_av_mp4(tmp_path / "clip.mp4", seconds=2.0)

    whole = anyio.run(functools.partial(uploads.upload_video, str(clip), max_frames=100000))
    cut = anyio.run(functools.partial(
        uploads.upload_video, str(clip), max_frames=100000, trim_start_sec=0.5, trim_duration_sec=0.5))

    assert whole["trimmed"] is False
    assert cut["trimmed"] is True
    assert 0 < cut["frame_count"] < whole["frame_count"]


# ---- the argument lists against the server's models ----------------------------


@pytest.mark.parametrize(
    ("tool", "required", "own_defaults", "free_text", "hidden"),
    [
        pytest.param(
            "submit_generate", {"prompt"}, {"references": None},
            {"attention_backend", "neg_method"}, {"pipeline", "guidance_scale", "crf"},
            id="submit_generate",
        ),
        # chunked_upsample follows the operation panel; the API's 8 steps are LTX's.
        pytest.param(
            "submit_chain", {"prompt", "clips"}, {"chunked_upsample": True, "num_inference_steps": None},
            {"attention_backend", "neg_method"}, {"pipeline", "guidance_scale", "crf"},
            id="submit_chain",
        ),
        pytest.param(
            "submit_alpha_gen", {"reference_video_id", "num_frames"}, {}, set(), {"frame_rate"},
            id="submit_alpha_gen",
        ),
    ],
)
def test_arguments_carry_the_servers_defaults_and_choices(tool, required, own_defaults, free_text, hidden):
    """Every argument named like a server field has its default, choices and plain
    type, but for ``own_defaults`` (on purpose) and ``free_text`` (no choices)."""

    async def _run():
        return await build_server().list_tools()

    schema = next(t for t in anyio.run(_run) if t.name == tool).inputSchema
    server = _SERVER_MODEL[tool].model_json_schema()
    args, fields = schema["properties"], server["properties"]
    assert set(schema["required"]) == set(server["required"]) == required
    assert hidden.isdisjoint(args)
    for name in args.keys() & fields.keys():
        mine, theirs = args[name], fields[name]
        assert mine.get("default") == own_defaults.get(name, theirs.get("default")), name
        assert mine.get("enum") == (None if name in free_text else theirs.get("enum")), name
        assert mine.get("type") in (None, theirs.get("type")), name


@pytest.mark.parametrize(
    ("arg_model", "server_model", "own_defaults", "hidden"),
    [
        pytest.param(ReferenceArg, ReferenceInput, {}, set(), id="reference"),
        pytest.param(LoraArg, LoraSpec, {}, set(), id="lora"),
        pytest.param(ConditioningImageArg, ConditioningImage, {}, {"crf"}, id="conditioning_image"),
        # None = not sent (the server's own 0.5 and 0).
        pytest.param(
            ChainClipSourceAudioArg, ChainClipSourceAudioSpec, {"strength": None, "offset_frames": None},
            set(), id="clip_source_audio",
        ),
        pytest.param(
            ChainClipArg, ChainClip, {"conditioning_images": None, "references": None}, set(), id="clip",
        ),
    ],
)
def test_argument_models_match_the_server_models(arg_model, server_model, own_defaults, hidden):
    assert set(arg_model.model_fields) == set(server_model.model_fields) - hidden
    for name, field in arg_model.model_fields.items():
        theirs = server_model.model_fields[name]
        assert field.is_required() == theirs.is_required(), name
        assert field.default == own_defaults.get(name, theirs.default), name


# ------------------------------------------------------------ the bodies ---


def test_submit_generate_payload_contract_defaults_only():
    captured, result = _submit("submit_generate", _ltx_listing())
    assert captured["body"] == _BASE_BODY["submit_generate"]
    assert captured["calls"] == [("POST", "/generate")]   # GET /models is not read
    assert result == {
        "job_id": "j1", "status": "queued", "created_at": "t", "next": "wait_for_job(job_id) を呼ぶ",
    }


def test_submit_alpha_gen_payload_contract_defaults_only():
    # No fps travels: the server measures the source and keeps its fps.
    captured, result = _submit("submit_alpha_gen", _ltx_listing())
    assert captured["body"] == _BASE_BODY["submit_alpha_gen"]
    assert captured["calls"] == [("POST", "/generate/alpha")]
    assert result == {
        "job_id": "j1", "status": "queued", "created_at": "t", "next": "wait_for_job(job_id) を呼ぶ",
    }


#: Arguments that ride under their own name: a value off the default, falsy where
#: the argument is optional (0 and False must reach the server too).
_ACCELERATION = {
    "attention_backend": "sdpa", "block_swap_prefetch": False, "fused_gguf_dequant_kernel": False,
    "keep_resident": True, "keep_resident_embeddings": True, "keep_text_conditioning": True,
}
_GENERATE_AND_CHAIN = {
    **_ACCELERATION,
    "width": 640, "height": 384, "seed": 7,
    "vae_mode": "prune_vaed", "embed_mp4_metadata": False,
    "num_inference_steps": 0, "shift_video": 0.0, "shift_audio": 0.0,
    "vram16_mode": False, "pi_h3": "v15_4steps", "sol_vae": True,
    "keep_reference_latents": True, "te_combined_read": True,
    "reference_video_id": "v-ref",
    "conditioning_attention_strength": 0.0, "reference_video_strength": 0.0,
}
_ONE_KEY_ARGUMENTS = {
    "submit_generate": {**_GENERATE_AND_CHAIN, "num_frames": 73},
    "submit_chain": {
        **_GENERATE_AND_CHAIN,
        "overlap_frames": 5, "overlap_strength": 0.3, "overlap_pixel_frames": 39,
        "chunked_upsample": False, "stage2_window": "w46",
    },
    "submit_alpha_gen": {**_ACCELERATION, "window_start_sec": 1.5, "seed": 42, "light_mode": True},
}


@pytest.mark.parametrize(
    ("tool", "name", "value"),
    [(tool, name, value) for tool, table in _ONE_KEY_ARGUMENTS.items() for name, value in table.items()],
)
def test_one_argument_changes_exactly_its_own_key(tool, name, value):
    _assert_adds(tool, _ltx_listing(), {name: value}, {name: value})


#: latent_anchor's nested object with every other argument left alone.
_LATENT_ANCHOR_DEFAULT_BODY = {"strength": 1.0, "cap_contrast_pct": 20, "cap_color_pct": 100}

#: (id, arguments, keys added), for submit_generate and submit_chain alike.
_SHARED_ROWS = [
    ("empty_prompt", {"prompt": ""}, {"prompt": ""}),
    ("crop", {"crop_width": 500, "crop_height": 300}, {"crop_output": {"width": 500, "height": 300}}),
    # Rounded half up to an integer inside the server's range, left alone outside it.
    ("frame_rate_rounded", {"frame_rate": 29.97}, {"frame_rate": 30.0}),
    ("frame_rate_out_of_range", {"frame_rate": 120.0}, {"frame_rate": 120.0}),
    (
        "nag",
        {"negative_prompt": "blurry", "nag_enabled": True, "nag_scale": 7.0, "nag_tau": 3.5, "nag_alpha": 0.4},
        {"negative_prompt": "blurry", "nag_enabled": True, "nag_scale": 7.0, "nag_tau": 3.5,
         "nag_alpha": 0.4, "neg_method": "nag", "vsf_scale": 1.5},
    ),
    (
        "vsf",
        {"negative_prompt": "blurry", "nag_enabled": True, "neg_method": "vsf", "vsf_scale": 3.0},
        {"negative_prompt": "blurry", "nag_enabled": True, "nag_scale": 11.0, "nag_tau": 2.5,
         "nag_alpha": 0.25, "neg_method": "vsf", "vsf_scale": 3.0},
    ),
    (
        "loras",
        {"loras": [LoraArg(name="style-x", strength=0.8, audio_strength=0.0), LoraArg(name="style-y")]},
        {"loras": [{"name": "style-x", "strength": 0.8, "audio_strength": 0.0},
                   {"name": "style-y", "strength": 1.0}]},
    ),
    ("spark_h3_off", {"spark_h3": False, "spark_h3_topk_ratio": 0.1, "spark_h3_full_steps": 1}, {}),
    (
        "spark_h3_defaults", {"spark_h3": True},
        {"spark_h3": True, "spark_h3_topk_ratio": 0.2, "spark_h3_full_steps": 2},
    ),
    (
        "spark_h3_given", {"spark_h3": True, "spark_h3_topk_ratio": 0.13, "spark_h3_full_steps": 0},
        {"spark_h3": True, "spark_h3_topk_ratio": 0.13, "spark_h3_full_steps": 0},
    ),
    # The operation panel's table (webui/src/shell/dynamicPromptsSettings.test.ts).
    (
        "dynamic_prompts_off",
        {"dynamic_prompts_link_seed": True, "dynamic_prompts_write_template": False}, {},
    ),
    ("dynamic_prompts_on", {"dynamic_prompts_enabled": True}, {"dynamic_prompts_enabled": True}),
    (
        "dynamic_prompts_link_seed", {"dynamic_prompts_enabled": True, "dynamic_prompts_link_seed": True},
        {"dynamic_prompts_enabled": True, "dynamic_prompts_link_seed": True},
    ),
    (
        "dynamic_prompts_no_template",
        {"dynamic_prompts_enabled": True, "dynamic_prompts_write_template": False},
        {"dynamic_prompts_enabled": True, "dynamic_prompts_write_template": False},
    ),
]
_GENERATE_ROWS = [
    (
        "conditioning_images",
        {"conditioning_images": [ConditioningImageArg(image_id="img-1", strength=0.9),
                                 ConditioningImageArg(image_id="img-2", frame_idx=33)]},
        {"conditioning_images": [{"image_id": "img-1", "frame_idx": 0, "strength": 0.9},
                                 {"image_id": "img-2", "frame_idx": 33, "strength": None}]},
    ),
    (
        "references",
        {"references": [ReferenceArg(kind="picture", id="img-1", slot=1),
                        ReferenceArg(kind="video", id="vid-1", slot=2, max_sec=6.5)]},
        {"references": [{"kind": "picture", "id": "img-1", "slot": 1},
                        {"kind": "video", "id": "vid-1", "slot": 2, "max_sec": 6.5}]},
    ),
    ("no_references", {"references": []}, {}),
    ("source_audio", {"source_audio_id": "aud-1"}, {"source_audio": {"audio_id": "aud-1"}}),
    (
        "source_audio_strength_0", {"source_audio_id": "aud-1", "source_audio_strength": 0.0},
        {"source_audio": {"audio_id": "aud-1", "strength": 0.0}},
    ),
    # An empty id is sent for the server to refuse, never dropped.
    ("empty_reference_video", {"reference_video_id": ""}, {"reference_video_id": ""}),
]
_CHAIN_ROWS = [
    # Omitted, the context is the family's own (LTX 73, H3 22).
    ("source_video", {"source_video_id": "v-src"}, {"source_video": {"video_id": "v-src"}}),
    (
        "source_video_context_0", {"source_video_id": "v-src", "source_video_context_frames": 0},
        {"source_video": {"video_id": "v-src", "context_frames": 0}},
    ),
    ("source_audio", {"source_audio_id": "aud-1"}, {"source_audio": {"audio_id": "aud-1"}}),
    # The context defaults to the operation panel's 8, not the API's 72.
    (
        "end_source_video", {"end_source_video_id": "v-end"},
        {"end_source": {"video_id": "v-end", "context_frames": 8, "strength": 1.0}},
    ),
    (
        "end_source_video_given",
        {"end_source_video_id": "v-end", "end_source_context_frames": 24, "end_source_strength": 0.4},
        {"end_source": {"video_id": "v-end", "context_frames": 24, "strength": 0.4}},
    ),
    (
        "end_source_image_given",
        {"end_source_image_id": "i-end", "end_source_context_frames": 16, "end_source_strength": 0.0},
        {"end_source": {"image_id": "i-end", "context_frames": 16, "strength": 0.0}},
    ),
    (
        "retake", {"retake_video_id": "v-re", "retake_window_start_sec": 2.5},
        {"retake": {"video_id": "v-re", "window_start_sec": 2.5, "regenerate_audio": True}},
    ),
    (
        "retake_given",
        {"retake_video_id": "v-re", "retake_window_start_sec": 0.0, "retake_head_px": 33,
         "retake_tail_px": 32, "retake_regenerate_audio": False, "retake_audio_strength": 0.6},
        {"retake": {"video_id": "v-re", "window_start_sec": 0.0, "head_px": 33, "tail_px": 32,
                    "regenerate_audio": False, "audio_strength": 0.6}},
    ),
    ("latent_anchor", {"latent_anchor": True}, {"latent_anchor": _LATENT_ANCHOR_DEFAULT_BODY}),
    (
        "latent_anchor_given",
        {"latent_anchor": True, "latent_anchor_strength": 0.4, "latent_anchor_ramp_end_frame": 70,
         "latent_anchor_start_frame": 18, "latent_anchor_end_frame": 124,
         "latent_anchor_cap_contrast_pct": 0, "latent_anchor_cap_color_pct": 200},
        {"latent_anchor": {"strength": 0.4, "cap_contrast_pct": 0, "cap_color_pct": 200,
                           "ramp_end_frame": 70, "anchor_start_frame": 18, "anchor_end_frame": 124}},
    ),
    (
        "latent_anchor_start_0", {"latent_anchor": True, "latent_anchor_start_frame": 0},
        {"latent_anchor": {**_LATENT_ANCHOR_DEFAULT_BODY, "anchor_start_frame": 0}},
    ),
    # An empty id is sent for the server to refuse, never dropped.
    ("empty_reference_video", {"reference_video_id": ""}, {"reference_video_id": ""}),
    ("empty_source_video", {"source_video_id": ""}, {"source_video": {"video_id": ""}}),
    ("empty_source_audio", {"source_audio_id": ""}, {"source_audio": {"audio_id": ""}}),
    (
        "empty_end_source_video", {"end_source_video_id": ""},
        {"end_source": {"video_id": "", "context_frames": 8, "strength": 1.0}},
    ),
    (
        "empty_end_source_image", {"end_source_image_id": ""},
        {"end_source": {"image_id": "", "context_frames": 8, "strength": 1.0}},
    ),
    (
        "empty_retake", {"retake_video_id": ""},
        {"retake": {"video_id": "", "window_start_sec": None, "regenerate_audio": True}},
    ),
]


@pytest.mark.parametrize(
    ("tool", "kwargs", "added"),
    [
        pytest.param(tool, kwargs, added, id=f"{tool}-{name}")
        for tool, rows in (("submit_generate", _SHARED_ROWS + _GENERATE_ROWS),
                           ("submit_chain", _SHARED_ROWS + _CHAIN_ROWS))
        for name, kwargs, added in rows
    ],
)
def test_arguments_change_exactly_these_keys(tool, kwargs, added):
    _assert_adds(tool, _ltx_listing(), kwargs, added)


def test_latent_anchor_defaults_are_the_servers():
    assert _LATENT_ANCHOR_DEFAULT_BODY == {
        "strength": h3_chain_math.LATENT_ANCHOR_DEFAULT_STRENGTH,
        "cap_contrast_pct": h3_chain_math.LATENT_ANCHOR_DEFAULT_CAP_CONTRAST_PCT,
        "cap_color_pct": h3_chain_math.LATENT_ANCHOR_DEFAULT_CAP_COLOR_PCT,
    }


@pytest.mark.parametrize(
    ("clip", "expected"),
    [
        pytest.param({}, {}, id="num_frames_only"),
        pytest.param(
            {"prompt": "go", "conditioning_images": [
                ConditioningImageArg(image_id="img-1", strength=0.9),
                ConditioningImageArg(image_id="img-2", frame_idx=17)]},
            {"prompt": "go", "conditioning_images": [
                {"image_id": "img-1", "frame_idx": 0, "strength": 0.9},
                {"image_id": "img-2", "frame_idx": 17, "strength": None}]},
            id="prompt_and_images",
        ),
        pytest.param(
            {"references": [ReferenceArg(kind="picture", id="img-1", slot=1),
                            ReferenceArg(kind="audio", id="aud-1", slot=2, max_sec=3.0)]},
            {"references": [{"kind": "picture", "id": "img-1", "slot": 1},
                            {"kind": "audio", "id": "aud-1", "slot": 2, "max_sec": 3.0}]},
            id="references",
        ),
        pytest.param(
            {"source_audio": ChainClipSourceAudioArg(audio_id="a")}, {"source_audio": {"audio_id": "a"}},
            id="source_audio",
        ),
        pytest.param(
            {"source_audio": ChainClipSourceAudioArg(audio_id="a", strength=0.0, offset_frames=0)},
            {"source_audio": {"audio_id": "a", "strength": 0.0, "offset_frames": 0}},
            id="source_audio_zeros",
        ),
    ],
)
def test_serialize_chain_clip(clip, expected):
    body = generate._serialize_chain_clip(ChainClipArg(num_frames=124, **clip))
    assert body == {"num_frames": 124, **expected}
    _assert_server_fields(ChainClip, body)


# The rounding is the operation panel's (Math.round), but not its clamp: out of
# range passes through for the server's 422 instead of running on another value.
@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (29.97, 30.0), (59.94, 60.0), (24.3, 24.0),
        (24.5, 25.0), (25.5, 26.0),   # half up; Python's round() would give 24 and 26
        (1.0, 1.0), (60.0, 60.0),
        (0.9, 0.9), (60.4, 60.4), (-5.0, -5.0), (math.inf, math.inf), (math.nan, math.nan),
    ],
)
def test_snap_frame_rate(given, expected):
    assert generate._snap_frame_rate(given) == pytest.approx(expected, abs=0, rel=0, nan_ok=True)


# ---- whole bodies, byte for byte -----------------------------------------------


@pytest.mark.parametrize(
    ("models", "kwargs", "golden"),
    [
        pytest.param(
            _h3_listing(),
            dict(width=1280, height=736, num_frames=73, reference_video_id="v-src",
                 inpaint_mask_video_id="v-mask"),
            b'{"prompt":"a prompt","width":1280,"height":736,"num_frames":73,"frame_rate":24.0,"seed":-1,'
            b'"inpaint":{"mask_video_id":"v-mask","source_video_id":"v-src","window_start_sec":0.0}}',
            id="h3_inpaint",
        ),
        pytest.param(
            _h3_listing(),
            dict(width=1280, height=736, num_frames=73, seed=7,
                 loras=[LoraArg(name="turbo", strength=1.0)], reference_video_id="v-src",
                 inpaint_mask_video_id="v-mask", inpaint_audio_strength=0.0,
                 inpaint_blend_dilation_stage1=0, inpaint_window_start_sec=1.5,
                 negative_prompt="blur", nag_enabled=True, neg_method="vsf"),
            b'{"prompt":"a prompt","negative_prompt":"blur","width":1280,"height":736,"num_frames":73,'
            b'"frame_rate":24.0,"seed":7,"nag_enabled":true,"nag_scale":11.0,"nag_tau":2.5,'
            b'"nag_alpha":0.25,"neg_method":"vsf","vsf_scale":1.5,'
            b'"loras":[{"name":"turbo","strength":1.0}],'
            b'"inpaint":{"mask_video_id":"v-mask","source_video_id":"v-src","window_start_sec":1.5,'
            b'"audio_strength":0.0,"blend_dilation_stage1":0}}',
            id="h3_inpaint_given",
        ),
        pytest.param(
            _ltx_listing(),
            dict(width=1280, height=768, reference_video_id="v-1", outpaint_pad_left=128,
                 outpaint_pad_right=128),
            b'{"prompt":"a prompt","width":1280,"height":768,"num_frames":49,"frame_rate":24.0,"seed":-1,'
            b'"reference_video_id":"v-1","outpaint":{"pad_left":128,"pad_right":128,"pad_top":0,'
            b'"pad_bottom":0},"loras":[{"name":"in-outpainting","strength":1.0}]}',
            id="ltx_outpaint",
        ),
        # Stage 2 follows stage 1 at 5:2; the LoRA goes after the caller's own.
        pytest.param(
            _ltx_listing(),
            dict(width=1280, height=768, seed=7, loras=[LoraArg(name="Pixar_Toon", strength=0.6)],
                 reference_video_id="v-1", outpaint_pad_bottom=128, outpaint_blend_dilation_stage1=8,
                 outpaint_freeze_source_audio=False),
            b'{"prompt":"a prompt","width":1280,"height":768,"num_frames":49,"frame_rate":24.0,"seed":7,'
            b'"loras":[{"name":"Pixar_Toon","strength":0.6},{"name":"in-outpainting","strength":1.0}],'
            b'"reference_video_id":"v-1","outpaint":{"pad_left":0,"pad_right":0,"pad_top":0,'
            b'"pad_bottom":128,"blend_dilation_stage1":8,"blend_dilation_stage2":3,'
            b'"freeze_source_audio":false}}',
            id="ltx_outpaint_given",
        ),
    ],
)
def test_h3_inpaint_and_ltx_outpaint_bodies_are_byte_identical_to_the_ones_before(models, kwargs, golden):
    captured, _ = _submit("submit_generate", models, **kwargs)
    assert captured["raw"] == golden
    _assert_server_fields(GenerateRequest, json.loads(golden))


@pytest.mark.parametrize(
    ("kwargs", "golden", "gets"),
    [
        # latent_anchor omitted on two clips: GET /models is read and serves no key.
        pytest.param(
            dict(clips=[ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)]),
            b'{"prompt":"a prompt","width":512,"height":320,"frame_rate":24.0,"seed":-1,'
            b'"overlap_frames":3,"overlap_strength":0.5,"clips":[{"num_frames":25},{"num_frames":25}],'
            b'"chunked_upsample":true}',
            1, id="defaults",
        ),
        pytest.param(
            dict(clips=[ChainClipArg(num_frames=97, prompt="go")], negative_prompt="blur",
                 nag_enabled=True, loras=[LoraArg(name="style", strength=0.7)], stage2_window="w31",
                 seed=7, source_video_id="v-src", source_video_context_frames=73),
            b'{"prompt":"a prompt","negative_prompt":"blur","width":512,"height":320,"frame_rate":24.0,'
            b'"seed":7,"nag_enabled":true,"nag_scale":11.0,"nag_tau":2.5,"nag_alpha":0.25,'
            b'"neg_method":"nag","vsf_scale":1.5,"stage2_window":"w31","overlap_frames":3,'
            b'"overlap_strength":0.5,"clips":[{"num_frames":97,"prompt":"go"}],'
            b'"source_video":{"video_id":"v-src","context_frames":73},'
            b'"loras":[{"name":"style","strength":0.7}],"chunked_upsample":true}',
            0, id="v2v",
        ),
        pytest.param(
            dict(clips=[ChainClipArg(num_frames=49), ChainClipArg(num_frames=49)], source_audio_id="aud-1"),
            b'{"prompt":"a prompt","width":512,"height":320,"frame_rate":24.0,"seed":-1,'
            b'"overlap_frames":3,"overlap_strength":0.5,"clips":[{"num_frames":49},{"num_frames":49}],'
            b'"source_audio":{"audio_id":"aud-1"},"chunked_upsample":true}',
            1, id="a2v",
        ),
    ],
)
def test_ltx_chain_bodies_are_byte_identical_to_the_ones_before_the_catch_up(kwargs, golden, gets):
    captured, result = _submit("submit_chain", _ltx_listing(), **kwargs)
    assert captured["raw"] == golden
    _assert_server_fields(GenerateChainRequest, json.loads(golden))
    assert captured["calls"] == [("GET", "/models")] * gets + [("POST", "/generate/chain")]
    assert "note" not in result


# ---- Outpainting / Inpainting: the shape follows the listing ---------------------

_IN_OUTPAINTING = {"name": "in-outpainting", "strength": 1.0}
_STYLE = LoraArg(name="Pixar_Toon", strength=0.6)
_OWN_CONTROL = LoraArg(name="in-outpainting", strength=0.7)


@pytest.mark.parametrize(
    ("models", "kwargs", "added"),
    [
        # LTX: the source stays in reference_video_id and the control LoRA is added
        # unless one of that name is there, whatever its strength.
        pytest.param(
            _ltx_listing(), {"outpaint_pad_bottom": 128, "loras": [_OWN_CONTROL]},
            {"reference_video_id": "v-src",
             "outpaint": {"pad_left": 0, "pad_right": 0, "pad_top": 0, "pad_bottom": 128},
             "loras": [{"name": "in-outpainting", "strength": 0.7}]},
            id="ltx-outpaint-own_control_lora",
        ),
        pytest.param(
            _ltx_listing(),
            {"outpaint_pad_left": 64, "outpaint_blend_dilation_stage1": 5, "outpaint_freeze_source_audio": True},
            {"reference_video_id": "v-src",
             "outpaint": {"pad_left": 64, "pad_right": 0, "pad_top": 0, "pad_bottom": 0},
             "loras": [_IN_OUTPAINTING]},
            id="ltx-outpaint-explicit_defaults_are_not_sent",
        ),
        # H3's field, sent for the LTX server to refuse.
        pytest.param(
            _ltx_listing(), {"outpaint_pad_top": 64, "outpaint_audio_strength": 0.0},
            {"reference_video_id": "v-src",
             "outpaint": {"pad_left": 0, "pad_right": 0, "pad_top": 64, "pad_bottom": 0, "audio_strength": 0.0},
             "loras": [_IN_OUTPAINTING]},
            id="ltx-outpaint-audio_strength",
        ),
        pytest.param(
            None, {"outpaint_pad_right": 128},
            {"reference_video_id": "v-src",
             "outpaint": {"pad_left": 0, "pad_right": 128, "pad_top": 0, "pad_bottom": 0},
             "loras": [_IN_OUTPAINTING]},
            id="unreadable-outpaint",
        ),
        # A negative pad is sent for the server to refuse, whatever the four add up to.
        pytest.param(
            _ltx_listing(),
            {"outpaint_pad_left": -96, "outpaint_pad_right": 64, "outpaint_pad_top": 32,
             "outpaint_audio_strength": 0.5},
            {"reference_video_id": "v-src",
             "outpaint": {"pad_left": -96, "pad_right": 64, "pad_top": 32, "pad_bottom": 0, "audio_strength": 0.5},
             "loras": [_IN_OUTPAINTING]},
            id="ltx-outpaint-negative_pad_sum_zero",
        ),
        pytest.param(
            _h3_listing(), {"outpaint_pad_bottom": -64},
            {"outpaint": {"pad_left": 0, "pad_right": 0, "pad_top": 0, "pad_bottom": -64,
                          "source_video_id": "v-src"}},
            id="h3-outpaint-negative_pad_alone",
        ),
        # MiniMax H3: the source moves into the nest, no LoRA, no stage 2.
        pytest.param(
            _h3_listing(),
            {"outpaint_pad_left": 320, "outpaint_pad_right": 288, "outpaint_pad_top": 184,
             "outpaint_pad_bottom": 152},
            {"outpaint": {"pad_left": 320, "pad_right": 288, "pad_top": 184, "pad_bottom": 152,
                          "source_video_id": "v-src"}},
            id="h3-outpaint",
        ),
        pytest.param(
            _h3_listing(),
            {"outpaint_pad_left": 320, "outpaint_blend_dilation_stage1": 5, "outpaint_audio_strength": 0.0,
             "loras": [LoraArg(name="turbo", strength=0.9)]},
            {"outpaint": {"pad_left": 320, "pad_right": 0, "pad_top": 0, "pad_bottom": 0,
                          "source_video_id": "v-src", "blend_dilation_stage1": 5, "audio_strength": 0.0},
             "loras": [{"name": "turbo", "strength": 0.9}]},
            id="h3-outpaint-given",
        ),
        # LTX's field, sent for the H3 server to refuse, True as well as False.
        *(
            pytest.param(
                _h3_listing(), {"outpaint_pad_left": 320, "outpaint_freeze_source_audio": freeze},
                {"outpaint": {"pad_left": 320, "pad_right": 0, "pad_top": 0, "pad_bottom": 0,
                              "source_video_id": "v-src", "freeze_source_audio": freeze}},
                id=f"h3-outpaint-freeze_{freeze}",
            )
            for freeze in (True, False)
        ),
        # Without constraints.inpaint -- LTX, no such key, unreadable -- the LTX shape.
        *(
            pytest.param(
                models, {"inpaint_mask_video_id": "v-mask"},
                {"reference_video_id": "v-src", "loras": [_IN_OUTPAINTING],
                 "inpaint": {"mask_video_id": "v-mask", "window_start_sec": 0.0}},
                id=name,
            )
            for name, models in (("ltx-inpaint", _ltx_listing()), ("unreadable-inpaint", None),
                                 ("outpaint_key_only-inpaint", _listing({"outpaint": {"audio_strength": {}}})))
        ),
        # The LoRA goes first here; stage 2 is its own value, not a follower.
        pytest.param(
            _ltx_listing(),
            {"inpaint_mask_video_id": "v-mask", "inpaint_audio_strength": 0.5, "inpaint_window_start_sec": 1.5,
             "inpaint_blend_dilation_stage1": 3, "inpaint_blend_dilation_stage2": 4,
             "loras": [_STYLE]},
            {"reference_video_id": "v-src",
             "loras": [_IN_OUTPAINTING, {"name": "Pixar_Toon", "strength": 0.6}],
             "inpaint": {"mask_video_id": "v-mask", "window_start_sec": 1.5, "blend_dilation_stage1": 3,
                         "blend_dilation_stage2": 4, "audio_strength": 0.5}},
            id="ltx-inpaint-given",
        ),
        pytest.param(
            _ltx_listing(), {"inpaint_mask_video_id": "v-mask", "loras": [_STYLE, _OWN_CONTROL]},
            {"reference_video_id": "v-src",
             "loras": [{"name": "Pixar_Toon", "strength": 0.6}, {"name": "in-outpainting", "strength": 0.7}],
             "inpaint": {"mask_video_id": "v-mask", "window_start_sec": 0.0}},
            id="ltx-inpaint-own_control_lora",
        ),
        pytest.param(
            _h3_listing(), {"inpaint_mask_video_id": "v-mask", "inpaint_blend_dilation_stage2": 2},
            {"inpaint": {"mask_video_id": "v-mask", "source_video_id": "v-src", "window_start_sec": 0.0,
                         "blend_dilation_stage2": 2}},
            id="h3-inpaint-stage2",
        ),
    ],
)
def test_outpaint_and_inpaint_bodies_follow_the_listing(models, kwargs, added):
    captured, _ = _assert_adds("submit_generate", models, {"reference_video_id": "v-src", **kwargs}, added)
    assert captured["calls"] == [("GET", "/models"), ("POST", "/generate")]


# ---- refused before the POST ---------------------------------------------------


@pytest.mark.parametrize(
    ("tool", "kwargs", "code"),
    [
        pytest.param(tool, kwargs, code, id=f"{tool}-{'-'.join(kwargs)}")
        for tool, code, cases in (
            ("submit_generate", "CROP_SIZE_INCOMPLETE", [{"crop_width": 100}]),
            ("submit_chain", "CROP_SIZE_INCOMPLETE", [{"crop_width": 100}]),
            ("submit_generate", "SOURCE_AUDIO_ID_REQUIRED", [{"source_audio_strength": 0.0}]),
            ("submit_chain", "SOURCE_AUDIO_ID_REQUIRED", [{"source_audio_strength": 0.0}]),
            ("submit_chain", "SOURCE_VIDEO_ID_REQUIRED", [{"source_video_context_frames": 0}]),
            ("submit_chain", "END_SOURCE_ID_REQUIRED",
             [{"end_source_context_frames": 16}, {"end_source_strength": 0.0}]),
            ("submit_chain", "SOURCE_XOR_VIOLATION", [{"source_video_id": "v", "source_audio_id": "a"}]),
            ("submit_chain", "END_SOURCE_XOR_VIOLATION",
             [{"end_source_video_id": "v", "end_source_image_id": "i"}]),
            ("submit_chain", "RETAKE_WINDOW_START_REQUIRED", [{"retake_video_id": "v"}]),
            ("submit_chain", "RETAKE_ARGS_WITHOUT_VIDEO_ID",
             [{"retake_window_start_sec": 0.0}, {"retake_head_px": 33}, {"retake_tail_px": 32},
              {"retake_regenerate_audio": False}, {"retake_audio_strength": 0.0}]),
            # Even LTX's own defaults: without a pad they would be dropped just the same.
            ("submit_generate", "OUTPAINT_PADS_ALL_ZERO",
             [{"outpaint_blend_dilation_stage1": 5}, {"outpaint_freeze_source_audio": True},
              {"outpaint_audio_strength": 0.0}]),
            ("submit_generate", "INPAINT_MASK_REQUIRED",
             [{"inpaint_audio_strength": 0.0}, {"inpaint_blend_dilation_stage1": 0},
              {"inpaint_window_start_sec": 0.0}, {"inpaint_blend_dilation_stage2": 0}]),
            ("submit_generate", "INPAINT_SOURCE_REQUIRED", [{"inpaint_mask_video_id": "m"}]),
            ("submit_generate", "INPAINT_OUTPAINT_CONFLICT",
             [{"inpaint_mask_video_id": "m", "outpaint_pad_left": 128, "reference_video_id": "v"},
              {"inpaint_mask_video_id": "m", "outpaint_pad_top": -64, "reference_video_id": "v"}]),
        )
        for kwargs in cases
    ],
)
def test_unusable_arguments_are_refused_before_any_http_call(tool, kwargs, code):
    message, calls = _refusal(tool, _h3_listing(), **kwargs)
    assert message.startswith(f"{code}: ")
    assert calls == []


@pytest.mark.parametrize(
    ("models", "found"),
    [
        pytest.param(
            _ltx_listing(), "list_models の有効なベースモデルの constraints.chain.source_audio がありません",
            id="no_key",
        ),
        pytest.param(
            None, "GET /models から有効なベースモデルの constraints.chain.source_audio を確かめられませんでした",
            id="unreadable",
        ),
    ],
)
def test_source_audio_strength_without_the_served_key_is_refused_before_the_post(models, found):
    message, calls = _refusal("submit_chain", models, source_audio_id="aud", source_audio_strength=0.5)
    assert message.startswith("SOURCE_AUDIO_STRENGTH_NOT_SENT: ")
    assert found in message
    # Only what was found: no family named, no cause guessed, no claim it was unread.
    for guess in ("LTX", "非対応", "MiniMax", "読め"):
        assert guess not in message, guess
    assert calls == [("GET", "/models")]


# ---- latent_anchor: omitted / True / False --------------------------------------

_ONE_CLIP = [ChainClipArg(num_frames=124)]


@pytest.mark.parametrize(
    ("models", "kwargs", "added", "gets", "note"),
    [
        # Omitted, it follows the operation panel: sent when the listing serves
        # constraints.chain.latent_anchor, pi-H3 is off and there are two clips.
        pytest.param(_h3_listing(), {}, {"latent_anchor": _LATENT_ANCHOR_DEFAULT_BODY}, 1, False, id="omitted-h3"),
        pytest.param(
            _h3_listing(), {"clips": _ONE_CLIP}, {"clips": [{"num_frames": 124}]}, 0, False,
            id="omitted-h3_one_clip",
        ),
        pytest.param(_h3_listing(), {"pi_h3": "4steps"}, {"pi_h3": "4steps"}, 0, False, id="omitted-h3_pi_h3"),
        pytest.param(_ltx_listing(), {}, {}, 1, False, id="omitted-ltx"),
        pytest.param(None, {}, {}, 1, True, id="omitted-unreadable"),
        pytest.param(
            _h3_listing(), {"latent_anchor": True, "pi_h3": "4steps"},
            {"pi_h3": "4steps", "latent_anchor": _LATENT_ANCHOR_DEFAULT_BODY}, 0, False, id="true-h3_pi_h3",
        ),
        # True is sent even for one clip: refusing it is the server's 422.
        pytest.param(
            _h3_listing(), {"latent_anchor": True, "clips": _ONE_CLIP},
            {"clips": [{"num_frames": 124}], "latent_anchor": _LATENT_ANCHOR_DEFAULT_BODY}, 0, False,
            id="true-h3_one_clip",
        ),
        pytest.param(
            _h3_listing(), {"latent_anchor": False, "latent_anchor_strength": 0.3}, {}, 0, False, id="false-h3",
        ),
    ],
)
def test_latent_anchor_three_values(models, kwargs, added, gets, note):
    captured, result = _assert_adds("submit_chain", models, kwargs, added)
    assert captured["calls"] == [("GET", "/models")] * gets + [("POST", "/generate/chain")]
    assert ("note" in result) is note


@pytest.mark.parametrize(
    "models",
    [
        pytest.param(None, id="envelope"),   # a ToolError
        pytest.param(httpx.ReadTimeout("slow"), id="read_timeout"),   # passes the client untranslated
        pytest.param(ValueError("not a transport error"), id="other_exception"),
        pytest.param({"unexpected": True}, id="no_base_models"),
        pytest.param({"base_models": [{"id": "H3", "active": False, "constraints": {}}]}, id="no_active"),
    ],
)
def test_an_unreadable_listing_never_fails_the_chain(models):
    captured, result = _assert_adds("submit_chain", models, {}, {})
    assert captured["calls"] == [("GET", "/models"), ("POST", "/generate/chain")]
    assert result["job_id"] == "j1"
    # The job is already registered; the note says so and states only what was found.
    assert result["note"].startswith("このジョブは Latent anchor なしで登録しました")
    assert "latent_anchor=True" in result["note"]
    assert "GET /models" in result["note"] and "読め" not in result["note"]
    # The top-level audio stays top-level (the LTX shape).
    captured, _ = _assert_adds(
        "submit_chain", models, {"source_audio_id": "aud", "latent_anchor": False},
        {"source_audio": {"audio_id": "aud"}})
    assert captured["calls"] == [("GET", "/models"), ("POST", "/generate/chain")]


# ---- the top-level audio is distributed to the clips on H3 ------------------------


@pytest.mark.parametrize(
    ("overlap", "starts"),
    [
        # Each start is the previous one + 124 - the overlap: the served 22 when omitted.
        ({}, (0, 102, 204)),
        ({"overlap_pixel_frames": 39}, (0, 85, 170)),
        ({"overlap_pixel_frames": 5}, (0, 119, 238)),
    ],
)
def test_the_top_level_audio_is_distributed_to_the_clips_on_h3(overlap, starts):
    clips = [ChainClipArg(num_frames=124)] * 3
    captured, _ = _assert_adds(
        "submit_chain", _h3_listing(),
        {"clips": clips, "source_audio_id": "long", "latent_anchor": False, **overlap},
        {**overlap, "clips": [{"num_frames": 124, "source_audio": {"audio_id": "long", "offset_frames": start}}
                              for start in starts]})
    assert captured["calls"] == [("GET", "/models"), ("POST", "/generate/chain")]
    # With a strength, every distributed clip carries it.
    _assert_adds(
        "submit_chain", _h3_listing(),
        {"clips": clips, "source_audio_id": "long", "source_audio_strength": 0.7, "latent_anchor": False, **overlap},
        {**overlap,
         "clips": [{"num_frames": 124, "source_audio": {"audio_id": "long", "strength": 0.7, "offset_frames": start}}
                   for start in starts]})


def test_a_clips_own_audio_wins_over_the_distribution_and_the_listing_is_read_once():
    own = ChainClipSourceAudioArg(audio_id="own", strength=1.0)
    # latent_anchor omitted as well: still one read, shared by both decisions.
    captured, result = _assert_adds(
        "submit_chain", _h3_listing(),
        {"source_audio_id": "long", "clips": [
            ChainClipArg(num_frames=73), ChainClipArg(num_frames=56, source_audio=own),
            ChainClipArg(num_frames=39)]},
        {"latent_anchor": _LATENT_ANCHOR_DEFAULT_BODY, "clips": [
            {"num_frames": 73, "source_audio": {"audio_id": "long", "offset_frames": 0}},
            {"num_frames": 56, "source_audio": {"audio_id": "own", "strength": 1.0}},
            {"num_frames": 39, "source_audio": {"audio_id": "long", "offset_frames": 73 - 22 + 56 - 22}}]})
    assert captured["calls"] == [("GET", "/models"), ("POST", "/generate/chain")]
    assert "note" not in result


# ---- through the real app (the mock backend) -------------------------------------


def test_submit_generate_minimal_t2v_completes(mcp_app):
    app, output_dir = mcp_app
    set_client(_client_for_app(app, output_dir))

    result = anyio.run(generate.submit_generate, "A red ball rolling on a white floor")

    assert result["job_id"]
    # The response is built when the job is registered; the mock backend then runs
    # it inside the same request, so job_status sees it completed at once.
    assert result["status"] == "queued"
    assert result["next"] == "wait_for_job(job_id) を呼ぶ"

    status = anyio.run(jobs.job_status, result["job_id"])
    assert status["status"] == "completed"
    assert status["result"]["seed_used"] is not None


def test_submit_generate_width_not_multiple_of_64_surfaces_validation_error(mcp_app):
    app, output_dir = mcp_app
    set_client(_client_for_app(app, output_dir))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(functools.partial(generate.submit_generate, "p", width=500))

    assert "VALIDATION_ERROR" in str(exc_info.value)
    # The server's detail is a list here; the reason in it must reach the caller.
    assert "width must be a multiple of 64" in str(exc_info.value)


def test_ltx_inpaint_through_the_real_app(two_family_client, tmp_path):
    """The LTX shape is accepted; a longer mask is cut to num_frames by
    upload_video's max_frames (the server wants exactly num_frames)."""
    _need_ffprobe()
    from test_inpaint_api import _control_safetensors, _write_mask_mp4, _write_source_mp4

    client = two_family_client
    context = client.app_context
    control = tmp_path / "in-outpainting.safetensors"
    _control_safetensors(control)
    context.lora_registry.registry["in-outpainting"] = control.as_posix()
    context.lora_registry.rescan()
    set_client(_client_for_app(client.app, context.config.output_dir))
    # A 320x256 source: the canvas is 384x256 (each side rounded up to 128).
    source = tmp_path / "src.mp4"
    _write_source_mp4(source, 320, 256, 25)
    mask = tmp_path / "mask.mp4"
    _write_mask_mp4(mask, 320, 256, 25)
    source_id = anyio.run(uploads.upload_video, str(source))["video_id"]
    mask_upload = anyio.run(functools.partial(uploads.upload_video, str(mask), max_frames=9))
    assert mask_upload["trimmed"] is True and mask_upload["frame_count"] == 9

    submitted = anyio.run(functools.partial(
        generate.submit_generate, "a clean wall", width=384, height=256, num_frames=9,
        reference_video_id=source_id, inpaint_mask_video_id=mask_upload["video_id"],
        inpaint_blend_dilation_stage2=3,
    ))

    assert client.get(f"/api/v1/jobs/{submitted['job_id']}").json()["status"] == "completed"
    request = _metadata_of(context.config.output_dir, submitted["job_id"])["request"]
    assert request["reference_video_id"] == source_id
    assert [lora["name"] for lora in request["loras"]] == ["in-outpainting"]
    assert request["inpaint"]["mask_video_id"] == mask_upload["video_id"]
    assert request["inpaint"]["window_start_sec"] == 0.0
    assert request["inpaint"]["blend_dilation_stage1"] == 5  # the server's default (the panel's)
    assert request["inpaint"]["blend_dilation_stage2"] == 3


def test_h3_v2v_chain_with_the_defaults_through_the_real_app(three_family_client, tmp_path):
    """Omitted context frames and latent anchor: H3 writes back 22, and the
    anchor goes out by the panel's rule (two clips, pi-H3 off)."""
    _need_ffprobe()
    client = three_family_client
    output_dir = client.app_context.config.output_dir
    assert client.post("/api/v1/pipeline/load", json={"base_model": "MiniMaxH3"}).status_code == 200
    set_client(_client_for_app(client.app, output_dir))
    video_id = anyio.run(uploads.upload_video, str(_make_av_mp4(tmp_path / "src.mp4")))["video_id"]
    submitted = anyio.run(functools.partial(
        generate.submit_chain, "a lighthouse", [ChainClipArg(num_frames=56), ChainClipArg(num_frames=39)],
        width=256, height=160, source_video_id=video_id,
    ))
    assert "note" not in submitted
    meta = _metadata_of(output_dir, submitted["job_id"])
    assert meta["request"]["source_video"]["context_frames"] == 22
    assert meta["request"]["latent_anchor"] == {
        "strength": 1.0, "ramp_end_frame": 23, "anchor_start_frame": 1, "anchor_end_frame": 56,
        "cap_contrast_pct": 20, "cap_color_pct": 100,
    }
    assert client.get(f"/api/v1/jobs/{submitted['job_id']}").json()["status"] == "completed"


def test_h3_distributed_audio_vram16_and_dynamic_prompts_through_the_real_app(
    three_family_client, tmp_path
):
    _need_ffprobe()
    client = three_family_client
    output_dir = client.app_context.config.output_dir
    assert client.post("/api/v1/pipeline/load", json={"base_model": "MiniMaxH3"}).status_code == 200
    set_client(_client_for_app(client.app, output_dir))
    audio_id = anyio.run(uploads.upload_audio, str(_make_wav(tmp_path / "long.wav", seconds=15.0)))["audio_id"]
    template = "a {red|blue} lighthouse"
    submitted = anyio.run(functools.partial(
        generate.submit_chain, template, [ChainClipArg(num_frames=124)] * 3,
        width=256, height=160, source_audio_id=audio_id, vram16_mode=False,
        dynamic_prompts_enabled=True, dynamic_prompts_link_seed=True, seed=11,
    ))
    meta = _metadata_of(output_dir, submitted["job_id"])
    request = meta["request"]
    assert request.get("source_audio") is None
    assert [clip["source_audio"] for clip in request["clips"]] == [
        {"audio_id": audio_id, "strength": 0.5, "offset_frames": start} for start in (0, 102, 204)
    ]
    assert [(c["source_audio_id"], c["offset_frames"]) for c in meta["a2v"]["clips"]] == [
        (audio_id, 0), (audio_id, 102), (audio_id, 204),
    ]
    assert request["vram16_mode"] is False
    assert "latent_anchor" in request and request["latent_anchor"] is not None
    assert meta["dynamic_prompts"]["prompt_template"] == template
    assert meta["dynamic_prompts"]["seed_linked"] is True
    assert request["prompt"] in ("a red lighthouse", "a blue lighthouse")


def test_ltx_through_the_real_app_keeps_its_chain_and_refuses_the_h3_parts(three_family_client, tmp_path):
    """LTX 2.3 (the fixture's start): an omitted latent anchor sends nothing; a
    clip's own audio is the server's 422; a strength for the top-level audio is
    refused before the POST."""
    client = three_family_client
    output_dir = client.app_context.config.output_dir
    set_client(_client_for_app(client.app, output_dir))
    jobs_before = len(client.get("/api/v1/jobs").json())
    ltx_clips = [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)]
    submitted = anyio.run(functools.partial(
        generate.submit_chain, "a lighthouse", ltx_clips, width=384, height=256))
    assert submitted["num_clips"] == 2
    assert submitted["next"] == "wait_for_job(job_id) を呼ぶ"
    assert "note" not in submitted
    assert _metadata_of(output_dir, submitted["job_id"])["request"].get("latent_anchor") is None
    with pytest.raises(ToolError) as exc_info:
        anyio.run(functools.partial(
            generate.submit_chain, "a lighthouse",
            [ChainClipArg(num_frames=25, source_audio=ChainClipSourceAudioArg(audio_id="a")),
             ChainClipArg(num_frames=25)],
            width=384, height=256, latent_anchor=False,
        ))
    assert "FEATURE_UNSUPPORTED" in str(exc_info.value)
    with pytest.raises(ToolError) as exc_info:
        anyio.run(functools.partial(
            generate.submit_chain, "a lighthouse", ltx_clips, width=384, height=256,
            source_audio_id="aud", source_audio_strength=0.5,
        ))
    assert "SOURCE_AUDIO_STRENGTH_NOT_SENT" in str(exc_info.value)
    assert len(client.get("/api/v1/jobs").json()) == jobs_before + 1


# ---- Alpha Gen's matte -------------------------------------------------------------


def test_submit_alpha_gen_runs_to_matte_via_asgi(tmp_path):
    """upload -> submit_alpha_gen -> (mock completes) -> get_job_matte_path ->
    save_job_video(which="matte"), through the real app on ASGITransport."""
    _need_ffprobe()
    from fastapi.testclient import TestClient

    from test_generate_alpha_api import _build, _write_source

    app = _build(tmp_path)
    output_dir = tmp_path / "outputs"
    with TestClient(app) as tc:
        loaded = tc.post("/api/v1/pipeline/load", json={"base_model": "LTX25"})
        assert loaded.status_code == 200, loaded.text
        src = tmp_path / "src.mkv"
        _write_source(src, 320, 256)
        set_client(_client_for_app(app, output_dir))
        video_id = anyio.run(uploads.upload_video, str(src))["video_id"]

        submitted = anyio.run(generate.submit_alpha_gen, video_id, 9)
        job_id = submitted["job_id"]
        assert submitted["status"] == "queued"

        status = anyio.run(jobs.job_status, job_id)
        assert status["status"] == "completed", status

        matte = anyio.run(outputs.get_job_matte_path, job_id)
        assert matte["exists"] is True
        assert matte["matte"] is True
        assert matte["status"] == "completed"
        assert "note" not in matte
        assert Path(matte["path"]) == output_dir / job_id / "matte.mkv"

        dest = tmp_path / "saved"
        saved = anyio.run(
            functools.partial(outputs.save_job_video, job_id, str(dest), which="matte")
        )
        assert Path(saved["saved_path"]) == dest / f"{job_id}_matte.mkv"
        assert Path(saved["source_path"]) == output_dir / job_id / "matte.mkv"
        assert saved["size_bytes"] > 0


def test_get_job_matte_path_not_completed_has_note(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/jobs/j1"
        return httpx.Response(200, json={"job_id": "j1", "status": "running", "matte": False})

    set_client(_client_for_handler(handler, tmp_path))

    result = anyio.run(outputs.get_job_matte_path, "j1")
    assert result["path"] == str(tmp_path / "j1" / "matte.mkv")
    assert result["exists"] is False
    assert result["size_bytes"] is None
    assert result["matte"] is False
    assert "note" in result
