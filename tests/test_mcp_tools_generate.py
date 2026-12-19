"""Contract tests for mcp_server/tools/uploads.py and tools/generate.py (W2).

Same two-double pattern as test_mcp_tools_system.py:
  * ``_client_for_app`` -- the real mock-backend FastAPI app via
    ``httpx.ASGITransport`` (the ``mcp_app`` fixture), for happy-path /
    server-round-trip behavior (upload succeeds, a T2V job actually
    completes, a malformed request really gets a 422 from the backend).
  * ``httpx.MockTransport`` with a hand-written handler, for asserting
    exactly which HTTP calls happen (or don't) and for capturing the exact
    JSON body submit_generate sends (the payload contract: no None/empty
    keys, no hidden fields).
"""

from __future__ import annotations

import functools
import json
import struct
import wave
from pathlib import Path

import anyio
import httpx
import pytest
from mcp.server.fastmcp.exceptions import ToolError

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
from mcp_server.tools import generate, jobs, uploads


def _client_for_app(app, output_dir: Path) -> BackendClient:
    transport = httpx.ASGITransport(app=app)
    settings = Settings(base_url="http://testserver", api_key=None, output_dir=output_dir)
    return BackendClient(settings, transport=transport)


def _client_for_handler(handler) -> BackendClient:
    settings = Settings(base_url="http://testserver", api_key=None, output_dir=Path("."))
    return BackendClient(settings, transport=httpx.MockTransport(handler))


@pytest.fixture(autouse=True)
def _reset_client():
    set_client(None)
    yield
    set_client(None)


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


def test_upload_image_file_not_found():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no HTTP call expected, got {request.method} {request.url.path}")

    set_client(_client_for_handler(handler))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(uploads.upload_image, "S:/does/not/exist.png")

    assert "FILE_NOT_FOUND" in str(exc_info.value)


def test_upload_image_wrong_extension_precheck_makes_no_http_call(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no HTTP call expected, got {request.method} {request.url.path}")

    set_client(_client_for_handler(handler))

    bad = tmp_path / "notes.txt"
    bad.write_text("hello")

    with pytest.raises(ToolError) as exc_info:
        anyio.run(uploads.upload_image, str(bad))

    assert "UPLOAD_INVALID_TYPE" in str(exc_info.value)


def test_upload_video_wrong_extension_precheck_makes_no_http_call(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no HTTP call expected, got {request.method} {request.url.path}")

    set_client(_client_for_handler(handler))

    bad = tmp_path / "clip.txt"
    bad.write_text("hello")

    with pytest.raises(ToolError) as exc_info:
        anyio.run(uploads.upload_video, str(bad))

    assert "UPLOAD_INVALID_TYPE" in str(exc_info.value)


def test_upload_audio_wrong_extension_precheck_makes_no_http_call(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no HTTP call expected, got {request.method} {request.url.path}")

    set_client(_client_for_handler(handler))

    bad = tmp_path / "song.txt"
    bad.write_text("hello")

    with pytest.raises(ToolError) as exc_info:
        anyio.run(uploads.upload_audio, str(bad))

    assert "UPLOAD_INVALID_TYPE" in str(exc_info.value)


# ------------------------------------------------------------ submit_generate


def test_submit_generate_minimal_t2v_completes(mcp_app):
    app, output_dir = mcp_app
    set_client(_client_for_app(app, output_dir))

    result = anyio.run(generate.submit_generate, "A red ball rolling on a white floor")

    assert result["job_id"]
    # POST /generate's response body is built at job-creation time (before the
    # background task runs), so it always reports "queued" here -- mirrors
    # GenerateResponse's contract (see api/generate.py). The mock backend still
    # runs the job to completion synchronously inside that same request/response
    # cycle (BackgroundTasks execute before the ASGI call returns), so a
    # follow-up job_status immediately sees "completed".
    assert result["status"] == "queued"
    assert result["next"] == "wait_for_job(job_id) を呼ぶ"

    status = anyio.run(jobs.job_status, result["job_id"])
    assert status["status"] == "completed"
    assert status["result"]["seed_used"] is not None


def test_submit_generate_payload_contract_defaults_only():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202, json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z"}
        )

    set_client(_client_for_handler(handler))

    anyio.run(generate.submit_generate, "a prompt")

    body = captured["body"]
    assert set(body.keys()) == {"prompt", "width", "height", "num_frames", "frame_rate", "seed"}
    assert "negative_prompt" not in body
    assert "nag_enabled" not in body
    assert "crop_output" not in body
    assert "conditioning_images" not in body
    assert "loras" not in body
    assert "reference_video_id" not in body
    # Docs/PENDING_TASKS_CLOSED.md §3-122 (closed 2026-09-01): the outpaint nest
    # rides only on a non-zero pad, so a defaults-only call's body is
    # byte-identical to what it was before the six outpaint_* arguments existed.
    assert "outpaint" not in body


def test_submit_generate_with_nag_and_conditioning_images_includes_them():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202, json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z"}
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        generate.submit_generate,
        "a prompt",
        "blurry",  # negative_prompt
        True,  # nag_enabled
        11.0, 2.5, 0.25,
        512, 320,
        None, None,
        49, 24.0, -1,
        [ConditioningImageArg(image_id="img-1", frame_idx=0, strength=0.9),
         ConditioningImageArg(image_id="img-2", frame_idx=33)],
    )

    body = captured["body"]
    assert body["negative_prompt"] == "blurry"
    assert body["nag_enabled"] is True
    assert body["nag_scale"] == 11.0
    # An explicit strength is sent as given; an omitted one goes out as null
    # (the server writes the family's default back -- LTX 0.8, none for H3).
    assert body["conditioning_images"] == [
        {"image_id": "img-1", "frame_idx": 0, "strength": 0.9},
        {"image_id": "img-2", "frame_idx": 33, "strength": None},
    ]


def test_submit_generate_with_vsf_fields_includes_them():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202, json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z"}
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            negative_prompt="blurry",
            nag_enabled=True,
            neg_method="vsf",
            vsf_scale=3.0,
        )
    )

    body = captured["body"]
    assert body["neg_method"] == "vsf"
    assert body["vsf_scale"] == 3.0


def test_submit_generate_nag_enabled_defaults_vsf_fields_to_nag():
    # nag_enabled=True with neg_method/vsf_scale omitted -> the
    # neg_method="nag"/vsf_scale=1.5 defaults still ride along
    # in the payload (mirrors the always-sent-inside-the-if-block contract).
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202, json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z"}
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            negative_prompt="blurry",
            nag_enabled=True,
        )
    )

    body = captured["body"]
    assert body["neg_method"] == "nag"
    assert body["vsf_scale"] == 1.5


def test_submit_generate_loras_without_audio_strength_omits_key():
    # WP4: LoraArg.model_dump(exclude_none=True) -- omitting audio_strength on
    # the client side must not put an "audio_strength" key in the loras
    # payload entries (backward-compat: audio side follows strength).
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202, json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z"}
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            loras=[LoraArg(name="style-x", strength=0.8)],
        )
    )

    body = captured["body"]
    assert body["loras"] == [{"name": "style-x", "strength": 0.8}]
    assert "audio_strength" not in body["loras"][0]


def test_submit_generate_loras_with_audio_strength_zero_included():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202, json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z"}
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            loras=[LoraArg(name="style-x", strength=0.8, audio_strength=0.0)],
        )
    )

    body = captured["body"]
    assert body["loras"] == [{"name": "style-x", "strength": 0.8, "audio_strength": 0.0}]


def test_submit_generate_sage_attention_backend_included_in_body():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202, json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z"}
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            attention_backend="sage",
        )
    )

    body = captured["body"]
    assert body["attention_backend"] == "sage"


def test_submit_generate_payload_contract_defaults_only_key_set_unchanged_with_default_attention_backend():
    # Guards D2's byte-identical contract: leaving attention_backend at its
    # "sdpa" default must not add a key to the payload (trip-wire alongside
    # the existing exact-match assertion at line ~165).
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202, json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z"}
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            attention_backend="sdpa",
        )
    )

    body = captured["body"]
    assert set(body.keys()) == {"prompt", "width", "height", "num_frames", "frame_rate", "seed"}
    assert "attention_backend" not in body


def test_submit_generate_block_swap_prefetch_off_included_in_body():
    # S4 (2026-08-01): BLOCK_SWAP_PREFETCH_DEFAULT flipped to True (real-device
    # gate G1-G7 passed), so it is now the OFF (False) call that diverges from
    # the default and reaches the wire — mirrors gradio_ui/handlers.py's
    # discipline (backend §44 / WORKORDER §8.8).
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202, json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z"}
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            block_swap_prefetch=False,
        )
    )

    body = captured["body"]
    assert body["block_swap_prefetch"] is False


def test_submit_generate_payload_contract_defaults_only_key_set_unchanged_with_default_block_swap_prefetch():
    # Explicitly passing the default (True, post-S4) must be indistinguishable
    # from omitting it.
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202, json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z"}
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            block_swap_prefetch=True,
        )
    )

    body = captured["body"]
    assert set(body.keys()) == {"prompt", "width", "height", "num_frames", "frame_rate", "seed"}
    assert "block_swap_prefetch" not in body


def test_submit_generate_keep_resident_on_included_in_body():
    # keep_resident's default is OFF (§48), so — unlike block_swap_prefetch
    # right above — it is the ON call that diverges from the default and
    # reaches the wire. Same rule, opposite direction.
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202, json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z"}
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            keep_resident=True,
        )
    )

    body = captured["body"]
    assert body["keep_resident"] is True

    # ...and the default (False) is indistinguishable from omitting it.
    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            keep_resident=False,
        )
    )
    body = captured["body"]
    assert set(body.keys()) == {"prompt", "width", "height", "num_frames", "frame_rate", "seed"}


def test_submit_generate_keep_resident_embeddings_on_included_in_body():
    # §3-114. Same "differs from the server's own default" rule and the same
    # direction as keep_resident above (default OFF -> the ON call is the one
    # that reaches the wire), over a DIFFERENT object -- so both keys can ride
    # at once and neither replaces the other.
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202, json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z"}
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            keep_resident_embeddings=True,
        )
    )
    assert captured["body"]["keep_resident_embeddings"] is True
    assert "keep_resident" not in captured["body"], "the two switches are independent"

    # Both on: two keys, not one.
    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            keep_resident=True,
            keep_resident_embeddings=True,
        )
    )
    assert captured["body"]["keep_resident"] is True
    assert captured["body"]["keep_resident_embeddings"] is True

    # ...and the default (False) is indistinguishable from omitting it.
    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            keep_resident_embeddings=False,
        )
    )
    body = captured["body"]
    assert set(body.keys()) == {"prompt", "width", "height", "num_frames", "frame_rate", "seed"}


def test_submit_generate_fused_dequant_off_included_in_body():
    # fused_gguf_dequant_kernel (§1-11): default ON since 2026-08-04 (§51), so
    # the OFF call is the one that reaches the wire. Sent LAST of the
    # Acceleration keys, so the default body's key set stays frozen.
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202, json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z"}
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            fused_gguf_dequant_kernel=False,
        )
    )

    body = captured["body"]
    assert body["fused_gguf_dequant_kernel"] is False

    # ...and the default (True) is indistinguishable from omitting it.
    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            fused_gguf_dequant_kernel=True,
        )
    )
    body = captured["body"]
    assert set(body.keys()) == {"prompt", "width", "height", "num_frames", "frame_rate", "seed"}


def test_submit_generate_vae_mode_prune_vaed_included_in_body():
    # vae_mode (PrunaVAED, Docs/PENDING_TASKS_CLOSED.md §3-66, filed as §3-50
    # at the time): exposed to MCP on 2026-08-05 once the
    # real-device gates G1-G7 passed (owner ruling 0-8; before that the tool
    # deliberately hid it because the field was a mock). Default is "default"
    # and it is PERMANENT (0-11) -- so the "prune_vaed" call is the one that
    # reaches the wire, appended after fused_gguf_dequant_kernel so the default
    # body's key set stays frozen.
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202, json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z"}
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            vae_mode="prune_vaed",
        )
    )

    body = captured["body"]
    assert body["vae_mode"] == "prune_vaed"

    # ...and the default ("default") is indistinguishable from omitting it.
    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            vae_mode="default",
        )
    )
    body = captured["body"]
    assert set(body.keys()) == {"prompt", "width", "height", "num_frames", "frame_rate", "seed"}


def test_submit_generate_input_schema_exposes_vae_mode_enum():
    # G9 (§9 of PRUNAVAED_WORKORDER.md): the schema must carry vae_mode with
    # exactly the two API literals and a "default" default -- an agent reads
    # only the schema to learn the switch exists.
    async def _run():
        mcp = build_server()
        return await mcp.list_tools()

    tools = anyio.run(_run)
    tool = next(t for t in tools if t.name == "submit_generate")
    prop = tool.inputSchema["properties"]["vae_mode"]
    assert prop["enum"] == ["default", "prune_vaed"]
    assert prop["default"] == "default"


def test_submit_generate_crop_single_sided_raises_before_any_http_call():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no HTTP call expected, got {request.method} {request.url.path}")

    set_client(_client_for_handler(handler))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(generate.submit_generate, "p", "", False, 11.0, 2.5, 0.25, 512, 320, 100, None)

    assert "CROP_SIZE_INCOMPLETE" in str(exc_info.value)


def test_submit_generate_nag_enabled_and_empty_negative_prompt_surfaces_validation_error(mcp_app):
    app, output_dir = mcp_app
    set_client(_client_for_app(app, output_dir))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(generate.submit_generate, "p", "", True)  # nag_enabled=True, negative_prompt=""

    assert "VALIDATION_ERROR" in str(exc_info.value)


def test_submit_generate_width_not_multiple_of_64_surfaces_validation_error(mcp_app):
    app, output_dir = mcp_app
    set_client(_client_for_app(app, output_dir))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(
            generate.submit_generate,
            "p", "", False, 11.0, 2.5, 0.25,
            500,  # width, not a multiple of 64
        )

    assert "VALIDATION_ERROR" in str(exc_info.value)


def test_submit_generate_input_schema_has_no_hidden_fields():
    # num_inference_steps is no longer hidden on submit_generate: MiniMax H3
    # takes it (with the two shifts) as an optional argument -- see
    # test_submit_generate_input_schema_exposes_optional_sampling_fields.
    async def _run():
        mcp = build_server()
        return await mcp.list_tools()

    tools = anyio.run(_run)
    tool = next(t for t in tools if t.name == "submit_generate")
    props = set(tool.inputSchema.get("properties", {}))
    for hidden in ("pipeline", "guidance_scale", "crf"):
        assert hidden not in props, f"hidden field {hidden!r} leaked into submit_generate schema"


def test_submit_generate_input_schema_exposes_optional_sampling_fields():
    async def _run():
        mcp = build_server()
        return await mcp.list_tools()

    tools = anyio.run(_run)
    tool = next(t for t in tools if t.name == "submit_generate")
    props = tool.inputSchema.get("properties", {})
    required = set(tool.inputSchema.get("required", []))
    for name in ("num_inference_steps", "shift_video", "shift_audio"):
        assert name in props, f"{name!r} missing from submit_generate schema"
        assert name not in required
        assert props[name].get("default") is None


def _sampling_capture_handler(captured: dict):
    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(202, json={"job_id": "j1", "status": "queued",
                                         "created_at": "t"})
    return handler


def test_submit_generate_omits_sampling_fields_when_not_given():
    captured: dict = {}
    set_client(_client_for_handler(_sampling_capture_handler(captured)))
    anyio.run(functools.partial(generate.submit_generate, "p"))
    for name in ("num_inference_steps", "shift_video", "shift_audio"):
        assert name not in captured["body"]


def test_submit_generate_sends_sampling_fields_when_given():
    captured: dict = {}
    set_client(_client_for_handler(_sampling_capture_handler(captured)))
    anyio.run(functools.partial(
        generate.submit_generate, "p", width=640, height=384, num_frames=124,
        num_inference_steps=20, shift_video=12.5, shift_audio=3.0))
    body = captured["body"]
    assert body["num_inference_steps"] == 20
    assert body["shift_video"] == 12.5
    assert body["shift_audio"] == 3.0
    assert body["num_frames"] == 124


def test_submit_generate_input_schema_exposes_optional_vram16_mode():
    # MiniMax H3's VRAM 16GB mode (D28): optional, default None (= the base
    # model's own default, on for H3), on submit_generate and (since the catch-up
    # to the operation panel) on submit_chain too.
    async def _run():
        mcp = build_server()
        return await mcp.list_tools()

    tools = anyio.run(_run)
    for name in ("submit_generate", "submit_chain"):
        tool = next(t for t in tools if t.name == name)
        props = tool.inputSchema.get("properties", {})
        assert "vram16_mode" in props, name
        assert "vram16_mode" not in set(tool.inputSchema.get("required", [])), name
        assert props["vram16_mode"].get("default") is None, name


def test_submit_generate_vram16_mode_sent_only_when_given():
    captured: dict = {}
    set_client(_client_for_handler(_sampling_capture_handler(captured)))
    anyio.run(functools.partial(generate.submit_generate, "p"))
    assert "vram16_mode" not in captured["body"]
    anyio.run(functools.partial(generate.submit_generate, "p", vram16_mode=False))
    assert captured["body"]["vram16_mode"] is False
    anyio.run(functools.partial(generate.submit_generate, "p", vram16_mode=True))
    assert captured["body"]["vram16_mode"] is True


def test_both_tools_expose_pi_h3_as_an_optional_enum_defaulting_to_off():
    # MiniMax H3's pi-H3: the five API literals (v1.0's "4steps"/"2steps" and
    # v1.5's "v15_*", D47), default "off", not required, on submit_generate AND
    # submit_chain.
    async def _run():
        return await build_server().list_tools()

    tools = {t.name: t for t in anyio.run(_run)}
    for name in ("submit_generate", "submit_chain"):
        schema = tools[name].inputSchema
        prop = schema["properties"]["pi_h3"]
        assert prop["enum"] == ["off", "4steps", "2steps", "v15_4steps", "v15_2steps"], name
        assert prop["default"] == "off", name
        assert "pi_h3" not in set(schema.get("required", [])), name
        description = tools[name].description
        for needle in ("v15_4steps", "install-MiniMaxH3-pi-H3.bat", "pi_h3.available"):
            assert needle in description, (name, needle)


def test_submit_generate_pi_h3_sent_only_when_not_off_and_no_sampling_invented():
    captured: dict = {}
    set_client(_client_for_handler(_sampling_capture_handler(captured)))
    anyio.run(functools.partial(generate.submit_generate, "p"))
    assert "pi_h3" not in captured["body"]
    anyio.run(functools.partial(generate.submit_generate, "p", pi_h3="off"))
    assert "pi_h3" not in captured["body"]
    anyio.run(functools.partial(
        generate.submit_generate, "p", width=640, height=384, num_frames=124, pi_h3="4steps"))
    body = captured["body"]
    assert body["pi_h3"] == "4steps"
    for name in ("num_inference_steps", "shift_video", "shift_audio"):
        assert name not in body


def test_submit_generate_sends_a_pi_h3_v15_choice_as_is():
    # pi-H3 v1.5 (D47): the value rides verbatim, with no client-side check of
    # whether that version is installed (no GET /status before the POST; the
    # server's 422 is the source of truth).
    captured: dict = {}
    seen: list[tuple[str, str]] = []
    capture = _sampling_capture_handler(captured)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        return capture(request)

    set_client(_client_for_handler(handler))
    anyio.run(functools.partial(
        generate.submit_generate, "p", width=640, height=384, num_frames=124,
        pi_h3="v15_4steps"))
    assert [method for method, _ in seen] == ["POST"]
    body = captured["body"]
    assert body["pi_h3"] == "v15_4steps"
    for name in ("num_inference_steps", "shift_video", "shift_audio"):
        assert name not in body


def test_submit_chain_pi_h3_sent_only_when_not_off():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(202, json={"job_id": "j1", "status": "queued",
                                         "created_at": "t", "num_clips": 2})

    set_client(_client_for_handler(handler))
    clips = [ChainClipArg(num_frames=124), ChainClipArg(num_frames=124)]
    anyio.run(generate.submit_chain, "p", clips)
    assert "pi_h3" not in captured["body"]
    anyio.run(functools.partial(generate.submit_chain, "p", clips, pi_h3="2steps"))
    body = captured["body"]
    assert body["pi_h3"] == "2steps"
    for name in ("num_inference_steps", "shift_video", "shift_audio"):
        assert name not in body


def test_submit_chain_sends_a_pi_h3_v15_choice_as_is():
    # Same as submit_generate (D47): the v1.5 value rides verbatim, no pre-check.
    captured: dict = {}
    seen: list[tuple[str, str]] = []
    capture = _chain_capture_handler(captured)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        return capture(request)

    set_client(_client_for_handler(handler))
    anyio.run(functools.partial(
        generate.submit_chain, "p", _chain_sampling_clips(), pi_h3="v15_4steps"))
    assert [method for method, _ in seen] == ["POST"]
    body = captured["body"]
    assert body["pi_h3"] == "v15_4steps"
    for name in ("num_inference_steps", "shift_video", "shift_audio"):
        assert name not in body


def test_submit_chain_input_schema_exposes_optional_sampling_fields():
    async def _run():
        mcp = build_server()
        return await mcp.list_tools()

    tools = anyio.run(_run)
    tool = next(t for t in tools if t.name == "submit_chain")
    props = tool.inputSchema.get("properties", {})
    required = set(tool.inputSchema.get("required", []))
    for name in ("num_inference_steps", "shift_video", "shift_audio"):
        assert name in props, f"{name!r} missing from submit_chain schema"
        assert name not in required
        assert props[name].get("default") is None


def _chain_sampling_clips():
    return [ChainClipArg(num_frames=124), ChainClipArg(num_frames=124)]


def _chain_capture_handler(captured: dict):
    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(202, json={"job_id": "j1", "status": "queued",
                                         "created_at": "t", "num_clips": 2})
    return handler


def test_submit_chain_omits_sampling_fields_when_not_given():
    captured: dict = {}
    set_client(_client_for_handler(_chain_capture_handler(captured)))
    anyio.run(generate.submit_chain, "p", _chain_sampling_clips())
    for name in ("num_inference_steps", "shift_video", "shift_audio"):
        assert name not in captured["body"]


def test_submit_chain_sends_sampling_fields_when_given():
    captured: dict = {}
    set_client(_client_for_handler(_chain_capture_handler(captured)))
    anyio.run(functools.partial(
        generate.submit_chain, "p", _chain_sampling_clips(),
        num_inference_steps=4, shift_video=12.5, shift_audio=3.0))
    body = captured["body"]
    assert body["num_inference_steps"] == 4
    assert body["shift_video"] == 12.5
    assert body["shift_audio"] == 3.0


def test_submit_chain_sends_zero_sampling_values_instead_of_dropping_them():
    # 0 is falsy but is a given value: it must reach the server (whose 422 is
    # the source of truth), not be silently dropped.
    captured: dict = {}
    set_client(_client_for_handler(_chain_capture_handler(captured)))
    anyio.run(functools.partial(
        generate.submit_chain, "p", _chain_sampling_clips(),
        num_inference_steps=0, shift_video=0.0, shift_audio=0.0))
    body = captured["body"]
    assert body["num_inference_steps"] == 0
    assert body["shift_video"] == 0.0
    assert body["shift_audio"] == 0.0


def test_pi_h3_argument_default_matches_the_server():
    from api.models import GenerateChainRequest, GenerateRequest

    async def _run():
        return await build_server().list_tools()

    tools = {t.name: t for t in anyio.run(_run)}
    for name in ("submit_generate", "submit_chain"):
        assert tools[name].inputSchema["properties"]["pi_h3"]["default"] == "off"
    assert GenerateRequest.model_fields["pi_h3"].default == "off"
    assert GenerateChainRequest.model_fields["pi_h3"].default == "off"


def test_both_tools_expose_sol_vae_as_an_optional_bool_defaulting_to_the_server():
    from api.models import GenerateChainRequest, GenerateRequest

    async def _run():
        return await build_server().list_tools()

    tools = {t.name: t for t in anyio.run(_run)}
    for name in ("submit_generate", "submit_chain"):
        schema = tools[name].inputSchema
        prop = schema["properties"]["sol_vae"]
        assert prop["type"] == "boolean" and prop["default"] is False, name
        assert "sol_vae" not in set(schema.get("required", [])), name
        assert "on->off" in tools[name].description, name
    assert GenerateRequest.model_fields["sol_vae"].default is False
    assert GenerateChainRequest.model_fields["sol_vae"].default is False


def test_sol_vae_sent_only_when_true():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(202, json={"job_id": "j1", "status": "queued",
                                         "created_at": "t", "num_clips": 2})

    set_client(_client_for_handler(handler))
    anyio.run(functools.partial(generate.submit_generate, "p"))
    assert "sol_vae" not in captured["body"]
    anyio.run(functools.partial(generate.submit_generate, "p", width=640, height=384, num_frames=124,
                                sol_vae=True))
    body = captured["body"]
    assert body["sol_vae"] is True and "pi_h3" not in body
    for name in ("num_inference_steps", "shift_video", "shift_audio"):
        assert name not in body
    clips = [ChainClipArg(num_frames=124), ChainClipArg(num_frames=124)]
    anyio.run(generate.submit_chain, "p", clips)
    assert "sol_vae" not in captured["body"]
    anyio.run(functools.partial(generate.submit_chain, "p", clips, sol_vae=True))
    assert captured["body"]["sol_vae"] is True


# --------------------------------------------------------------- submit_chain


def _make_wav(path: Path, *, seconds: float = 3.0, sr: int = 16000, channels: int = 1) -> Path:
    """Same tiny silent-PCM wav fixture as tests/test_a2v_chain.py."""
    n = int(round(seconds * sr))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(struct.pack("<%dh" % (n * channels), *[1000 if (i // 40) % 2 == 0 else -1000 for i in range(n * channels)]))
    return path


def test_submit_chain_source_xor_violation_raises_before_any_http_call():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no HTTP call expected, got {request.method} {request.url.path}")

    set_client(_client_for_handler(handler))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(
            generate.submit_chain,
            "p",
            [ChainClipArg(num_frames=49)],
            "", False, 11.0, 2.5, 0.25,
            512, 320, None, None,
            24.0, -1, 3, 0.5,
            "video-1",  # source_video_id
            73,
            "audio-1",  # source_audio_id
        )

    assert "SOURCE_XOR_VIOLATION" in str(exc_info.value)


def test_submit_chain_end_source_xor_violation_raises_before_any_http_call():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no HTTP call expected, got {request.method} {request.url.path}")

    set_client(_client_for_handler(handler))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(
            functools.partial(
                generate.submit_chain,
                "p",
                [ChainClipArg(num_frames=169)],
                end_source_video_id="video-1",
                end_source_image_id="image-1",
            )
        )

    assert "END_SOURCE_XOR_VIOLATION" in str(exc_info.value)


def test_submit_chain_crop_single_sided_raises_before_any_http_call():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no HTTP call expected, got {request.method} {request.url.path}")

    set_client(_client_for_handler(handler))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(
            generate.submit_chain,
            "p",
            [ChainClipArg(num_frames=49), ChainClipArg(num_frames=49)],
            "", False, 11.0, 2.5, 0.25,
            512, 320, 100, None,  # crop_width set, crop_height omitted
        )

    assert "CROP_SIZE_INCOMPLETE" in str(exc_info.value)


def test_submit_chain_payload_contract_defaults_only_and_chunked_upsample_always_sent():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 2},
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        generate.submit_chain,
        "a prompt",
        [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)],
    )

    body = captured["body"]
    assert set(body.keys()) == {
        "prompt", "width", "height", "frame_rate", "seed",
        "overlap_frames", "overlap_strength", "clips", "chunked_upsample",
    }
    assert body["chunked_upsample"] is True  # panel default, always sent explicitly
    assert body["clips"] == [{"num_frames": 25}, {"num_frames": 25}]
    assert "negative_prompt" not in body
    assert "nag_enabled" not in body
    assert "crop_output" not in body
    assert "source_video" not in body
    assert "source_audio" not in body
    assert "loras" not in body
    assert "reference_video_id" not in body
    assert "end_source" not in body
    # Docs/PENDING_TASKS_CLOSED.md §3-115 (closed 2026-09-01): the retake nest
    # rides only on retake_video_id, so a defaults-only call's body is
    # byte-identical to what it was before the retake_* arguments existed.
    assert "retake" not in body


def test_submit_chain_end_source_video_id_included_in_body():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 1},
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=169)],
            end_source_video_id="v-1",
            end_source_context_frames=24,
        )
    )

    body = captured["body"]
    assert body["end_source"] == {"video_id": "v-1", "context_frames": 24, "strength": 1.0}


def test_submit_chain_end_source_strength_included_in_body():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 1},
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=169)],
            end_source_video_id="v-1",
            end_source_context_frames=24,
            end_source_strength=0.4,
        )
    )

    body = captured["body"]
    assert body["end_source"] == {"video_id": "v-1", "context_frames": 24, "strength": 0.4}


def test_submit_chain_end_source_strength_included_for_image_id_too():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 1},
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=169)],
            end_source_image_id="i-1",
            end_source_context_frames=8,
            end_source_strength=0.0,
        )
    )

    body = captured["body"]
    assert body["end_source"] == {"image_id": "i-1", "context_frames": 8, "strength": 0.0}


def test_submit_chain_input_schema_exposes_end_source_strength():
    async def _run():
        mcp = build_server()
        return await mcp.list_tools()

    tools = anyio.run(_run)
    tool = next(t for t in tools if t.name == "submit_chain")
    prop = tool.inputSchema["properties"]["end_source_strength"]
    assert prop["default"] == 1.0


def test_submit_chain_end_source_context_frames_defaults_to_the_panels_8():
    # The operation panel always sends 8 (webui/src/timeline/tailAlign.ts); an
    # omitted value sends the same, not the API's contract default (72).
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 1},
        )

    set_client(_client_for_handler(handler))

    clips = [ChainClipArg(num_frames=169)]
    anyio.run(functools.partial(generate.submit_chain, "a prompt", clips, end_source_video_id="v-1"))
    assert captured["body"]["end_source"] == {"video_id": "v-1", "context_frames": 8, "strength": 1.0}
    anyio.run(functools.partial(generate.submit_chain, "a prompt", clips, end_source_image_id="i-1"))
    assert captured["body"]["end_source"] == {"image_id": "i-1", "context_frames": 8, "strength": 1.0}

    async def _run():
        return await build_server().list_tools()

    tool = next(t for t in anyio.run(_run) if t.name == "submit_chain")
    assert tool.inputSchema["properties"]["end_source_context_frames"]["default"] == 8


def test_submit_chain_loras_without_audio_strength_omits_key():
    # WP4: same exclude_none=True contract as submit_generate.
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 2},
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)],
            loras=[LoraArg(name="style-x", strength=0.8)],
        )
    )

    body = captured["body"]
    assert body["loras"] == [{"name": "style-x", "strength": 0.8}]
    assert "audio_strength" not in body["loras"][0]


def test_submit_chain_loras_with_audio_strength_zero_included():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 2},
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)],
            loras=[LoraArg(name="style-x", strength=0.8, audio_strength=0.0)],
        )
    )

    body = captured["body"]
    assert body["loras"] == [{"name": "style-x", "strength": 0.8, "audio_strength": 0.0}]


def test_submit_chain_sage_attention_backend_included_in_body():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 2},
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)],
            attention_backend="sage",
        )
    )

    body = captured["body"]
    assert body["attention_backend"] == "sage"


def test_submit_chain_payload_contract_key_set_unchanged_with_default_attention_backend():
    # Guards D2's byte-identical contract: leaving attention_backend at its
    # "sdpa" default must not add a key to the payload (trip-wire alongside
    # the existing exact-match assertion at line ~382).
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 2},
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)],
            attention_backend="sdpa",
        )
    )

    body = captured["body"]
    assert set(body.keys()) == {
        "prompt", "width", "height", "frame_rate", "seed",
        "overlap_frames", "overlap_strength", "clips", "chunked_upsample",
    }
    assert "attention_backend" not in body


def test_submit_chain_block_swap_prefetch_off_included_in_body():
    # S4 (2026-08-01): BLOCK_SWAP_PREFETCH_DEFAULT flipped to True, so it is
    # now the OFF (False) call that diverges from the default and reaches the
    # wire — mirrors test_submit_chain_sage_attention_backend_included_in_body
    # (backend §44 / WORKORDER §8.8).
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 2},
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)],
            block_swap_prefetch=False,
        )
    )

    body = captured["body"]
    assert body["block_swap_prefetch"] is False


def test_submit_chain_keep_resident_on_included_in_body():
    # Default OFF (§48) -> the ON call is the one that reaches the wire, and
    # the default call must leave the frozen chain key set untouched.
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 2},
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)],
            keep_resident=True,
        )
    )
    assert captured["body"]["keep_resident"] is True

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)],
            keep_resident=False,
        )
    )
    assert set(captured["body"].keys()) == {
        "prompt", "width", "height", "frame_rate", "seed",
        "overlap_frames", "overlap_strength", "clips", "chunked_upsample",
    }


def test_submit_chain_keep_resident_embeddings_on_included_in_body():
    # §3-114, the chain twin: default OFF -> only the ON call reaches the wire,
    # and the default call must leave the frozen chain key set untouched.
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 2},
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)],
            keep_resident_embeddings=True,
        )
    )
    assert captured["body"]["keep_resident_embeddings"] is True
    assert "keep_resident" not in captured["body"], "the two switches are independent"

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)],
            keep_resident_embeddings=False,
        )
    )
    assert set(captured["body"].keys()) == {
        "prompt", "width", "height", "frame_rate", "seed",
        "overlap_frames", "overlap_strength", "clips", "chunked_upsample",
    }


def test_submit_chain_fused_dequant_off_included_in_body():
    # §1-11, default ON since 2026-08-04 (§51) -> only the OFF call reaches the
    # wire; the default call must leave the frozen chain key set untouched.
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 2},
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)],
            fused_gguf_dequant_kernel=False,
        )
    )
    assert captured["body"]["fused_gguf_dequant_kernel"] is False

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)],
            fused_gguf_dequant_kernel=True,
        )
    )
    assert set(captured["body"].keys()) == {
        "prompt", "width", "height", "frame_rate", "seed",
        "overlap_frames", "overlap_strength", "clips", "chunked_upsample",
    }


def test_submit_chain_vae_mode_prune_vaed_included_in_body():
    # PrunaVAED (Docs/PENDING_TASKS_CLOSED.md §3-66, filed as §3-50 at the
    # time): same rule and same direction as submit_generate above. In a
    # chain one vae_mode applies to every clip and every stage
    # (GenerateChainRequest.vae_mode).
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 2},
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)],
            vae_mode="prune_vaed",
        )
    )
    assert captured["body"]["vae_mode"] == "prune_vaed"

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)],
            vae_mode="default",
        )
    )
    assert set(captured["body"].keys()) == {
        "prompt", "width", "height", "frame_rate", "seed",
        "overlap_frames", "overlap_strength", "clips", "chunked_upsample",
    }


def test_submit_chain_input_schema_exposes_vae_mode_enum():
    # G9: same schema contract as submit_generate.
    async def _run():
        mcp = build_server()
        return await mcp.list_tools()

    tools = anyio.run(_run)
    tool = next(t for t in tools if t.name == "submit_chain")
    prop = tool.inputSchema["properties"]["vae_mode"]
    assert prop["enum"] == ["default", "prune_vaed"]
    assert prop["default"] == "default"


# ---------- stage2_window (§3-165 追補: MCP submit_chain に stage2_window) ---


# The chain-body capture helper is the shared _capture_chain_body defined
# further down (§3-164 section; one clip). Resolved at call time.


def test_submit_chain_stage2_window_non_default_is_sent():
    body = _capture_chain_body(stage2_window="w46")
    assert body["stage2_window"] == "w46"


@pytest.mark.parametrize("kwargs", [{}, {"stage2_window": "standard"}])
def test_submit_chain_stage2_window_default_is_omitted_and_key_set_unchanged(kwargs):
    # Omitting it and passing the server default must be indistinguishable:
    # same rule as vae_mode (sent only when it differs from "standard").
    body = _capture_chain_body(**kwargs)
    assert "stage2_window" not in body
    assert set(body.keys()) == {
        "prompt", "width", "height", "frame_rate", "seed",
        "overlap_frames", "overlap_strength", "clips", "chunked_upsample",
    }


def test_submit_chain_input_schema_stage2_window_enum_matches_presets():
    # Parity: the Literal in submit_chain is written out statically, so a
    # change to chain_math.STAGE2_WINDOW_PRESETS must fail here rather than
    # drift silently.
    import chain_math

    async def _run():
        mcp = build_server()
        return await mcp.list_tools()

    tools = anyio.run(_run)
    tool = next(t for t in tools if t.name == "submit_chain")
    prop = tool.inputSchema["properties"]["stage2_window"]
    assert len(prop["enum"]) == 16
    assert set(prop["enum"]) == set(chain_math.STAGE2_WINDOW_PRESETS)
    assert prop["default"] == "standard"


def test_submit_chain_payload_contract_key_set_unchanged_with_default_block_swap_prefetch():
    # Explicitly passing the default (True, post-S4) must be indistinguishable
    # from omitting it.
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 2},
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)],
            block_swap_prefetch=True,
        )
    )

    body = captured["body"]
    assert set(body.keys()) == {
        "prompt", "width", "height", "frame_rate", "seed",
        "overlap_frames", "overlap_strength", "clips", "chunked_upsample",
    }
    assert "block_swap_prefetch" not in body


def test_submit_chain_chunked_upsample_false_is_sent_explicitly():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 2},
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        generate.submit_chain,
        "a prompt",
        [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)],
        "", False, 11.0, 2.5, 0.25,
        512, 320, None, None,
        24.0, -1, 3, 0.5,
        None, 73, None, None, None, None, None,
        False,  # chunked_upsample
    )

    assert captured["body"]["chunked_upsample"] is False


def test_submit_chain_nag_and_clip_prompt_and_conditioning_images_included():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 2},
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        generate.submit_chain,
        "base prompt",
        [
            ChainClipArg(
                prompt="clip0 override",
                num_frames=25,
                conditioning_images=[ConditioningImageArg(image_id="img-1", frame_idx=0, strength=0.9),
                                     ConditioningImageArg(image_id="img-2", frame_idx=17)],
            ),
            ChainClipArg(num_frames=25),
        ],
        "blurry",  # negative_prompt
        True,  # nag_enabled
    )

    body = captured["body"]
    assert body["negative_prompt"] == "blurry"
    assert body["nag_enabled"] is True
    assert body["nag_scale"] == 11.0
    assert body["clips"][0]["prompt"] == "clip0 override"
    assert body["clips"][0]["conditioning_images"] == [
        {"image_id": "img-1", "frame_idx": 0, "strength": 0.9},
        {"image_id": "img-2", "frame_idx": 17, "strength": None},
    ]
    assert "prompt" not in body["clips"][1]
    assert "conditioning_images" not in body["clips"][1]


def test_submit_chain_with_vsf_fields_includes_them():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 2},
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)],
            negative_prompt="blurry",
            nag_enabled=True,
            neg_method="vsf",
            vsf_scale=3.0,
        )
    )

    body = captured["body"]
    assert body["neg_method"] == "vsf"
    assert body["vsf_scale"] == 3.0


def test_submit_chain_nag_enabled_defaults_vsf_fields_to_nag():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 2},
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)],
            negative_prompt="blurry",
            nag_enabled=True,
        )
    )

    body = captured["body"]
    assert body["neg_method"] == "nag"
    assert body["vsf_scale"] == 1.5


def test_submit_chain_input_schema_has_no_hidden_fields():
    async def _run():
        mcp = build_server()
        return await mcp.list_tools()

    tools = anyio.run(_run)
    tool = next(t for t in tools if t.name == "submit_chain")
    props = set(tool.inputSchema.get("properties", {}))
    for hidden in ("pipeline", "guidance_scale", "crf"):
        assert hidden not in props, f"hidden field {hidden!r} leaked into submit_chain schema"


def test_submit_chain_no_source_two_clip_chain_completes_via_mcp_app(mcp_app):
    app, output_dir = mcp_app
    set_client(_client_for_app(app, output_dir))

    result = anyio.run(
        generate.submit_chain,
        "a bustling town square at dusk",
        [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)],
    )

    assert result["job_id"]
    assert result["num_clips"] == 2
    assert result["next"] == "wait_for_job(job_id) を呼ぶ"

    status = anyio.run(jobs.job_status, result["job_id"])
    assert status["status"] == "completed"


def test_submit_chain_a2v_single_clip_happy_path_via_mcp_app(mcp_app, tmp_path):
    app, output_dir = mcp_app
    set_client(_client_for_app(app, output_dir))

    wav_path = _make_wav(tmp_path / "voice.wav", seconds=3.0, sr=16000, channels=1)
    upload = anyio.run(uploads.upload_audio, str(wav_path))
    audio_id = upload["audio_id"]

    result = anyio.run(
        generate.submit_chain,
        "a bustling town square at dusk, a woman speaking",
        [ChainClipArg(num_frames=49)],
        "", False, 11.0, 2.5, 0.25,
        384, 256, None, None,
        24.0, -1, 3, 0.5,
        None, 73,
        audio_id,  # source_audio_id
    )

    assert result["num_clips"] == 1
    job_id = result["job_id"]

    status = anyio.run(jobs.job_status, job_id)
    assert status["status"] == "completed", status


# ---------------- retake (Docs/PENDING_TASKS_CLOSED.md §3-115, closed 2026-09-01)
#
# The six retake_* arguments were appended to submit_chain's signature (the
# same "append at the tail" discipline D13-D16 used for end source), so every
# existing positional-argument call above keeps working untouched. The nest they
# build (RetakeSpec in api/models.py) carries video_id / window_start_sec /
# regenerate_audio always; head_px / tail_px / audio_strength only when given.


def test_submit_chain_retake_body_exact():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 1},
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=121)],
            retake_video_id="v-1",
            retake_window_start_sec=2.5,
        )
    )

    body = captured["body"]
    # head_px / tail_px / audio_strength are omitted unless given (the server
    # picks per-family defaults: LTX 25/24, H3 22).
    assert body["retake"] == {
        "video_id": "v-1",
        "window_start_sec": 2.5,
        "regenerate_audio": True,
    }
    for key in ("head_px", "tail_px", "audio_strength"):
        assert key not in body["retake"]
    # The window length has exactly one source: clips[0].num_frames.
    assert body["clips"] == [{"num_frames": 121}]


def test_submit_chain_retake_non_default_glue_and_audio_in_body():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 1},
        )

    set_client(_client_for_handler(handler))

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=73)],
            retake_video_id="v-2",
            retake_window_start_sec=0.0,
            retake_head_px=33,  # 8n+1
            retake_tail_px=32,  # multiple of 8
            retake_regenerate_audio=False,
            retake_audio_strength=0.5,
        )
    )

    assert captured["body"]["retake"] == {
        "video_id": "v-2",
        "window_start_sec": 0.0,
        "head_px": 33,
        "tail_px": 32,
        "regenerate_audio": False,
        "audio_strength": 0.5,
    }


def test_submit_chain_retake_without_window_start_raises_before_any_http_call():
    # Owner ruling (2026-09-01): window_start_sec has NO default, so a forgotten
    # one must not silently become 0.0 and retake the wrong part of the footage.
    # Same "a specification silently turns into something else" category as
    # CROP_SIZE_INCOMPLETE.
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no HTTP call expected, got {request.method} {request.url.path}")

    set_client(_client_for_handler(handler))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(
            functools.partial(
                generate.submit_chain,
                "a prompt",
                [ChainClipArg(num_frames=121)],
                retake_video_id="v-1",
            )
        )

    assert "RETAKE_WINDOW_START_REQUIRED" in str(exc_info.value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"retake_window_start_sec": 1.0},
        {"retake_head_px": 33},
        {"retake_tail_px": 32},
        {"retake_regenerate_audio": False},
        {"retake_audio_strength": 0.5},
    ],
)
def test_submit_chain_retake_helper_args_without_video_id_raise_before_any_http_call(kwargs):
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no HTTP call expected, got {request.method} {request.url.path}")

    set_client(_client_for_handler(handler))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(
            functools.partial(
                generate.submit_chain,
                "a prompt",
                [ChainClipArg(num_frames=49), ChainClipArg(num_frames=49)],
                **kwargs,
            )
        )

    assert "RETAKE_ARGS_WITHOUT_VIDEO_ID" in str(exc_info.value)


def test_submit_chain_input_schema_exposes_retake_arguments():
    async def _run():
        mcp = build_server()
        return await mcp.list_tools()

    tools = anyio.run(_run)
    tool = next(t for t in tools if t.name == "submit_chain")
    props = tool.inputSchema["properties"]
    for name in (
        "retake_video_id",
        "retake_window_start_sec",
        "retake_head_px",
        "retake_tail_px",
        "retake_regenerate_audio",
        "retake_audio_strength",
    ):
        assert name in props, f"{name} missing from submit_chain schema"
    # Optional with an explicit null default (None = the family's own value),
    # not merely a missing default.
    for name in ("retake_head_px", "retake_tail_px", "retake_audio_strength"):
        assert "default" in props[name] and props[name]["default"] is None, name
        assert name not in tool.inputSchema.get("required", []), name
    assert props["retake_regenerate_audio"]["default"] is True
    # No usable default for the window start (owner ruling): the schema must not
    # advertise a 0.0 an agent would read as "fine to omit".
    assert props["retake_window_start_sec"].get("default") is None


# -------------- outpaint (Docs/PENDING_TASKS_CLOSED.md §3-122, closed 2026-09-01)
#
# Since D35 (Docs/MCP_SERVER_DESIGN.md) submit_generate reads GET /models before
# an outpaint POST and picks the body shape by whether the ACTIVE base model
# publishes ``constraints.outpaint`` (MiniMax H3 does, LTX does not). The handler
# below answers both paths; the LTX listing is the default so the D20 tests keep
# asserting the pre-D35 body byte for byte.

_LTX_MODELS_LISTING = {
    "active_base_model": "LTX23",
    "base_models": [
        {"id": "LTX23", "active": True, "constraints": {"dimension_multiple": 64}},
        # An inactive H3 entry must not switch the shape.
        {
            "id": "MiniMaxH3",
            "active": False,
            "constraints": {"outpaint": {"audio_strength": {"default": 0.5}}},
        },
    ],
}

_H3_MODELS_LISTING = {
    "active_base_model": "MiniMaxH3",
    "base_models": [
        {"id": "LTX23", "active": False, "constraints": {"dimension_multiple": 64}},
        {
            "id": "MiniMaxH3",
            "active": True,
            "constraints": {
                "dimension_multiple": 32,
                "outpaint": {
                    "audio_strength": {"min": 0, "max": 1, "step": 0.05, "default": 0.5},
                    "blend_dilation_stage1": {"min": 0, "max": 15, "step": 1, "default": 1},
                },
            },
        },
    ],
}


def _outpaint_handler(captured: dict, models: dict | None = _LTX_MODELS_LISTING):
    """GET /models -> ``models`` (None = an error envelope), POST /generate -> 202.

    Records the POST body in ``captured["body"]`` and counts the /models reads in
    ``captured["models_calls"]``.
    """
    captured.setdefault("models_calls", 0)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/models"):
            captured["models_calls"] += 1
            if models is None:
                return httpx.Response(500, json={"error": {"code": "INTERNAL", "message": "boom"}})
            return httpx.Response(200, json=models)
        assert request.method == "POST" and request.url.path.endswith("/generate"), (
            request.method,
            request.url.path,
        )
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202, json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z"}
        )

    return handler


def test_submit_generate_outpaint_body_default_blend_omits_both_keys():
    captured: dict = {}
    set_client(_client_for_handler(_outpaint_handler(captured)))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            width=1280,
            height=768,
            num_frames=49,
            reference_video_id="v-1",
            outpaint_pad_left=128,
            outpaint_pad_right=128,
        )
    )

    body = captured["body"]
    # blend_dilation_* omitted at the default (5) -- the same backward-compat
    # discipline the panel's useOutpaintForm.ts follows; freeze_source_audio
    # omitted at its own default (True).
    assert body["outpaint"] == {
        "pad_left": 128,
        "pad_right": 128,
        "pad_top": 0,
        "pad_bottom": 0,
    }


def test_submit_generate_outpaint_non_default_blend_follows_5_to_2():
    captured: dict = {}
    set_client(_client_for_handler(_outpaint_handler(captured)))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            width=1280,
            height=768,
            reference_video_id="v-1",
            outpaint_pad_top=64,
            outpaint_blend_dilation_stage1=8,
            outpaint_freeze_source_audio=False,
        )
    )

    body = captured["body"]
    # round(8 * 2 / 5) == round(3.2) == 3 -- the port of outpaintGeometry.ts's
    # stage2FromStage1, which the panel is the source of truth for.
    assert body["outpaint"] == {
        "pad_left": 0,
        "pad_right": 0,
        "pad_top": 64,
        "pad_bottom": 0,
        "blend_dilation_stage1": 8,
        "blend_dilation_stage2": 3,
        "freeze_source_audio": False,
    }


@pytest.mark.parametrize(
    "stage1,expected_stage2",
    [(0, 0), (1, 1), (2, 1), (3, 1), (4, 2), (6, 2), (7, 3), (8, 3), (10, 4), (15, 6)],
)
def test_outpaint_stage2_from_stage1_matches_the_panel_formula(stage1, expected_stage2):
    # Python's round() is banker's rounding and JavaScript's Math.round() is
    # half-up, but r*2/5 never lands on a .5 for an integer r, so the port is
    # exact over the whole 0-15 range the API accepts.
    assert generate._outpaint_stage2_from_stage1(stage1) == expected_stage2


def test_submit_generate_all_pads_zero_sends_no_outpaint_key():
    captured: dict = {}
    set_client(_client_for_handler(_outpaint_handler(captured)))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            outpaint_pad_left=0,
            outpaint_pad_right=0,
            outpaint_pad_top=0,
            outpaint_pad_bottom=0,
        )
    )

    body = captured["body"]
    assert "outpaint" not in body
    assert "loras" not in body  # ...and no LoRA is injected either
    assert captured["models_calls"] == 0  # no outpaint -> no family lookup
    assert set(body.keys()) == {"prompt", "width", "height", "num_frames", "frame_rate", "seed"}


def test_submit_generate_outpaint_auto_injects_the_in_outpainting_lora():
    # Owner ruling (2026-09-01): the panel pins this LoRA, the server requires
    # exactly one preprocess-free control adapter alongside `outpaint`, and an
    # agent that forgets it only ever sees a 422. So the tool adds it.
    captured: dict = {}
    set_client(_client_for_handler(_outpaint_handler(captured)))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            width=1280,
            height=768,
            reference_video_id="v-1",
            outpaint_pad_bottom=128,
        )
    )

    assert captured["body"]["loras"] == [{"name": "in-outpainting", "strength": 1.0}]

    # An unrelated style LoRA is kept, with the control adapter appended.
    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            width=1280,
            height=768,
            loras=[LoraArg(name="Pixar_Toon", strength=0.6)],
            reference_video_id="v-1",
            outpaint_pad_bottom=128,
        )
    )

    assert captured["body"]["loras"] == [
        {"name": "Pixar_Toon", "strength": 0.6},
        {"name": "in-outpainting", "strength": 1.0},
    ]


def test_submit_generate_outpaint_does_not_duplicate_an_existing_in_outpainting_lora():
    # Match on NAME ONLY: a caller who deliberately dialled the strength down to
    # 0.7 keeps that value rather than getting a second 1.0 entry beside it.
    captured: dict = {}
    set_client(_client_for_handler(_outpaint_handler(captured)))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            width=1280,
            height=768,
            loras=[LoraArg(name="in-outpainting", strength=0.7)],
            reference_video_id="v-1",
            outpaint_pad_bottom=128,
        )
    )

    assert captured["body"]["loras"] == [{"name": "in-outpainting", "strength": 0.7}]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"outpaint_blend_dilation_stage1": 8},
        # D35: compared against None, so even the LTX default values are refused
        # when no pad is set (they would be silently dropped just the same).
        {"outpaint_blend_dilation_stage1": 5},
        {"outpaint_freeze_source_audio": False},
        {"outpaint_freeze_source_audio": True},
        {"outpaint_audio_strength": 0.5},
        {"outpaint_audio_strength": 0.0},
    ],
)
def test_submit_generate_outpaint_helper_args_with_zero_pads_raise_before_any_http_call(kwargs):
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no HTTP call expected, got {request.method} {request.url.path}")

    set_client(_client_for_handler(handler))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(functools.partial(generate.submit_generate, "a prompt", **kwargs))

    assert "OUTPAINT_PADS_ALL_ZERO" in str(exc_info.value)


def test_submit_generate_outpaint_ltx_explicit_default_blend_and_freeze_keep_the_d20_body():
    # LTX: an explicit 5 / True is the pre-D35 default -- the body must be the
    # same bytes as when both are omitted (and the LoRA is still injected).
    captured: dict = {}
    set_client(_client_for_handler(_outpaint_handler(captured)))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            width=1280,
            height=768,
            reference_video_id="v-1",
            outpaint_pad_left=128,
            outpaint_pad_right=128,
            outpaint_blend_dilation_stage1=5,
            outpaint_freeze_source_audio=True,
        )
    )

    body = captured["body"]
    assert captured["models_calls"] == 1
    assert body["reference_video_id"] == "v-1"
    assert body["outpaint"] == {"pad_left": 128, "pad_right": 128, "pad_top": 0, "pad_bottom": 0}
    assert body["loras"] == [{"name": "in-outpainting", "strength": 1.0}]


def test_submit_generate_outpaint_ltx_forwards_audio_strength_for_the_server_to_refuse():
    # Not silently dropped: the LTX server answers 422 (use freeze_source_audio).
    captured: dict = {}
    set_client(_client_for_handler(_outpaint_handler(captured)))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            width=1280,
            height=768,
            reference_video_id="v-1",
            outpaint_pad_top=64,
            outpaint_audio_strength=0.5,
        )
    )

    assert captured["body"]["outpaint"]["audio_strength"] == 0.5
    assert captured["body"]["reference_video_id"] == "v-1"


def test_submit_generate_outpaint_h3_body_defaults_omit_helper_keys():
    captured: dict = {}
    set_client(_client_for_handler(_outpaint_handler(captured, _H3_MODELS_LISTING)))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            width=1920,
            height=1088,
            num_frames=73,
            reference_video_id="v-1",
            outpaint_pad_left=320,
            outpaint_pad_right=320,
            outpaint_pad_top=184,
            outpaint_pad_bottom=184,
        )
    )

    body = captured["body"]
    assert captured["models_calls"] == 1
    # The source video moves into outpaint.source_video_id; no reference video,
    # no in-outpainting LoRA, no stage 2, and the helper keys are absent so the
    # server writes back the family defaults.
    assert "reference_video_id" not in body
    assert "loras" not in body
    assert body["outpaint"] == {
        "pad_left": 320,
        "pad_right": 320,
        "pad_top": 184,
        "pad_bottom": 184,
        "source_video_id": "v-1",
    }


def test_submit_generate_outpaint_h3_body_sends_given_helper_keys_and_keeps_user_loras():
    captured: dict = {}
    set_client(_client_for_handler(_outpaint_handler(captured, _H3_MODELS_LISTING)))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            width=1920,
            height=1088,
            num_frames=73,
            loras=[LoraArg(name="turbo", strength=1.0)],
            reference_video_id="v-1",
            outpaint_pad_left=320,
            outpaint_pad_right=320,
            # 5 is sent on H3 (the LTX "5 means omit" rule would let the server
            # write back its own default instead of what was asked for).
            outpaint_blend_dilation_stage1=5,
            outpaint_audio_strength=0.0,
        )
    )

    body = captured["body"]
    assert "reference_video_id" not in body
    assert body["loras"] == [{"name": "turbo", "strength": 1.0}]
    assert body["outpaint"] == {
        "pad_left": 320,
        "pad_right": 320,
        "pad_top": 0,
        "pad_bottom": 0,
        "source_video_id": "v-1",
        "blend_dilation_stage1": 5,
        "audio_strength": 0.0,
    }
    assert "blend_dilation_stage2" not in body["outpaint"]


@pytest.mark.parametrize("freeze", [True, False])
def test_submit_generate_outpaint_h3_forwards_freeze_source_audio_for_the_server_to_refuse(freeze):
    # H3 answers 422 to an explicit freeze_source_audio; the tool must not drop it.
    captured: dict = {}
    set_client(_client_for_handler(_outpaint_handler(captured, _H3_MODELS_LISTING)))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            width=1920,
            height=1088,
            reference_video_id="v-1",
            outpaint_pad_left=320,
            outpaint_freeze_source_audio=freeze,
        )
    )

    assert captured["body"]["outpaint"]["freeze_source_audio"] is freeze


@pytest.mark.parametrize(
    "models",
    [
        None,  # GET /models answers an error envelope
        {"unexpected": True},  # no base_models
        {"base_models": [{"id": "LTX23", "active": False}]},  # no active base model
    ],
)
def test_submit_generate_outpaint_unreadable_models_falls_back_to_the_ltx_shape(models):
    captured: dict = {}
    set_client(_client_for_handler(_outpaint_handler(captured, models)))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            width=1280,
            height=768,
            reference_video_id="v-1",
            outpaint_pad_bottom=128,
        )
    )

    body = captured["body"]
    assert captured["models_calls"] == 1
    assert body["reference_video_id"] == "v-1"
    assert body["outpaint"] == {"pad_left": 0, "pad_right": 0, "pad_top": 0, "pad_bottom": 128}
    assert body["loras"] == [{"name": "in-outpainting", "strength": 1.0}]


def test_submit_generate_input_schema_exposes_outpaint_arguments():
    async def _run():
        mcp = build_server()
        return await mcp.list_tools()

    tools = anyio.run(_run)
    tool = next(t for t in tools if t.name == "submit_generate")
    props = tool.inputSchema["properties"]
    for name in (
        "outpaint_pad_left",
        "outpaint_pad_right",
        "outpaint_pad_top",
        "outpaint_pad_bottom",
        "outpaint_blend_dilation_stage1",
        "outpaint_freeze_source_audio",
        "outpaint_audio_strength",
    ):
        assert name in props, f"{name} missing from submit_generate schema"
    assert props["outpaint_pad_left"]["default"] == 0
    # D35: the three helper arguments default to None (= not sent; the server
    # writes back each family's own default).
    for name in (
        "outpaint_blend_dilation_stage1",
        "outpaint_freeze_source_audio",
        "outpaint_audio_strength",
    ):
        assert props[name].get("default") is None, name
        assert name not in tool.inputSchema.get("required", []), name
    # blend_dilation_stage2 is DERIVED (5:2), never an argument -- exposing it
    # would give the ratio a second source of truth.
    assert "outpaint_blend_dilation_stage2" not in props


# -------------- inpaint (MiniMax H3: Docs/PENDING_TASKS_CLOSED.md §1-124; LTX: 台帳 1-316)
#
# Like outpaint, the shape is picked by whether the ACTIVE base model publishes
# ``constraints.inpaint`` (H3 does, LTX does not). Without the key -- LTX, or
# GET /models unreadable -- the tool sends the LTX shape of the operation panel's
# useInpaintForm.ts: reference_video_id kept, in-outpainting first in loras.

_H3_INPAINT_MODELS_LISTING = {
    "active_base_model": "MiniMaxH3",
    "base_models": [
        {"id": "LTX23", "active": False, "constraints": {"dimension_multiple": 64}},
        {
            "id": "MiniMaxH3",
            "active": True,
            "constraints": {
                "dimension_multiple": 32,
                "outpaint": {
                    "audio_strength": {"min": 0, "max": 1, "step": 0.05, "default": 0.5},
                    "blend_dilation_stage1": {"min": 0, "max": 15, "step": 1, "default": 1},
                },
                "inpaint": {
                    "audio_strength": {"min": 0, "max": 1, "step": 0.05, "default": 0.5},
                    "blend_dilation_stage1": {"min": 0, "max": 15, "step": 1, "default": 1},
                },
            },
        },
    ],
}


def test_submit_generate_inpaint_h3_moves_the_source_into_inpaint_and_defaults_window_start():
    captured: dict = {}
    set_client(_client_for_handler(_outpaint_handler(captured, _H3_INPAINT_MODELS_LISTING)))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            width=1280,
            height=736,
            num_frames=73,
            frame_rate=24.0,
            reference_video_id="v-src",
            inpaint_mask_video_id="v-mask",
        )
    )

    body = captured["body"]
    assert captured["models_calls"] == 1
    assert "reference_video_id" not in body
    assert "outpaint" not in body
    assert "loras" not in body
    assert body["width"] == 1280 and body["height"] == 736 and body["num_frames"] == 73
    # Helper keys absent (the server writes back the family defaults);
    # window_start_sec is always sent, 0.0 when omitted.
    assert body["inpaint"] == {
        "mask_video_id": "v-mask",
        "source_video_id": "v-src",
        "window_start_sec": 0.0,
    }


def test_submit_generate_inpaint_h3_sends_given_helper_keys():
    captured: dict = {}
    set_client(_client_for_handler(_outpaint_handler(captured, _H3_INPAINT_MODELS_LISTING)))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            width=1280,
            height=736,
            num_frames=73,
            loras=[LoraArg(name="turbo", strength=1.0)],
            reference_video_id="v-src",
            inpaint_mask_video_id="v-mask",
            inpaint_audio_strength=0.0,
            inpaint_blend_dilation_stage1=0,
            inpaint_window_start_sec=1.5,
        )
    )

    body = captured["body"]
    assert "reference_video_id" not in body
    assert body["loras"] == [{"name": "turbo", "strength": 1.0}]
    assert body["inpaint"] == {
        "mask_video_id": "v-mask",
        "source_video_id": "v-src",
        "window_start_sec": 1.5,
        "audio_strength": 0.0,
        "blend_dilation_stage1": 0,
    }
    assert "blend_dilation_stage2" not in body["inpaint"]


@pytest.mark.parametrize(
    "models",
    [
        _LTX_MODELS_LISTING,  # LTX active (no constraints.inpaint)
        _H3_MODELS_LISTING,  # an H3 listing without constraints.inpaint
        None,  # GET /models answers an error envelope
    ],
)
def test_submit_generate_inpaint_without_constraints_inpaint_sends_the_ltx_shape(models):
    # Helper keys omitted: only window_start_sec (0.0) rides in the nest; the
    # server writes back its blend defaults 5 / 2 (the panel's own defaults).
    captured: dict = {}
    set_client(_client_for_handler(_outpaint_handler(captured, models)))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            width=1280,
            height=768,
            reference_video_id="v-src",
            inpaint_mask_video_id="v-mask",
        )
    )

    assert captured["models_calls"] == 1
    assert captured["body"] == {
        "prompt": "a prompt",
        "width": 1280,
        "height": 768,
        "num_frames": 49,
        "frame_rate": 24.0,
        "seed": -1,
        "reference_video_id": "v-src",
        "inpaint": {"mask_video_id": "v-mask", "window_start_sec": 0.0},
        "loras": [{"name": "in-outpainting", "strength": 1.0}],
    }


def test_submit_generate_inpaint_ltx_sends_every_given_key_and_puts_the_lora_first():
    # Stage 2 is its own value (4, not stage 1's 5:2 follower 1); audio_strength
    # is H3's field and goes out for the LTX server to refuse, never dropped.
    captured: dict = {}
    set_client(_client_for_handler(_outpaint_handler(captured)))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            width=1280,
            height=768,
            num_frames=97,
            loras=[LoraArg(name="Pixar_Toon", strength=0.6)],
            reference_video_id="v-src",
            inpaint_mask_video_id="v-mask",
            inpaint_audio_strength=0.5,
            inpaint_blend_dilation_stage1=3,
            inpaint_window_start_sec=1.5,
            inpaint_blend_dilation_stage2=4,
        )
    )

    body = captured["body"]
    assert body["reference_video_id"] == "v-src"
    # useInpaintForm.ts: [{in-outpainting, 1.0}, ...the tag LoRAs].
    assert body["loras"] == [
        {"name": "in-outpainting", "strength": 1.0},
        {"name": "Pixar_Toon", "strength": 0.6},
    ]
    assert body["inpaint"] == {
        "mask_video_id": "v-mask",
        "window_start_sec": 1.5,
        "blend_dilation_stage1": 3,
        "blend_dilation_stage2": 4,
        "audio_strength": 0.5,
    }


def test_submit_generate_inpaint_ltx_keeps_an_existing_in_outpainting_lora_where_it_is():
    # Name match only, as for outpaint: the caller's strength and position stay.
    captured: dict = {}
    set_client(_client_for_handler(_outpaint_handler(captured)))
    loras = [LoraArg(name="Pixar_Toon", strength=0.6), LoraArg(name="in-outpainting", strength=0.7)]

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            width=1280,
            height=768,
            loras=loras,
            reference_video_id="v-src",
            inpaint_mask_video_id="v-mask",
        )
    )

    assert captured["body"]["loras"] == [
        {"name": "Pixar_Toon", "strength": 0.6},
        {"name": "in-outpainting", "strength": 0.7},
    ]


def test_submit_generate_inpaint_h3_forwards_stage2_for_the_server_to_ignore():
    captured: dict = {}
    set_client(_client_for_handler(_outpaint_handler(captured, _H3_INPAINT_MODELS_LISTING)))

    anyio.run(
        functools.partial(
            generate.submit_generate,
            "a prompt",
            width=1280,
            height=736,
            num_frames=73,
            reference_video_id="v-src",
            inpaint_mask_video_id="v-mask",
            inpaint_blend_dilation_stage2=2,
        )
    )

    assert captured["body"]["inpaint"] == {
        "mask_video_id": "v-mask",
        "source_video_id": "v-src",
        "window_start_sec": 0.0,
        "blend_dilation_stage2": 2,
    }


#: submit_generate's bodies, byte for byte as the code before the LTX inpaint
#: (台帳 1-316) sent them (captured from that code): MiniMax H3's inpaint and
#: LTX's outpaint must not move.
_H3_INPAINT_GOLDEN_DEFAULTS = (
    b'{"prompt":"a prompt","width":1280,"height":736,"num_frames":73,"frame_rate":24.0,"seed":-1,'
    b'"inpaint":{"mask_video_id":"v-mask","source_video_id":"v-src","window_start_sec":0.0}}'
)
_H3_INPAINT_GOLDEN_HELPERS = (
    b'{"prompt":"a prompt","negative_prompt":"blur","width":1280,"height":736,"num_frames":73,'
    b'"frame_rate":24.0,"seed":7,"nag_enabled":true,"nag_scale":11.0,"nag_tau":2.5,'
    b'"nag_alpha":0.25,"neg_method":"vsf","vsf_scale":1.5,'
    b'"loras":[{"name":"turbo","strength":1.0}],'
    b'"inpaint":{"mask_video_id":"v-mask","source_video_id":"v-src","window_start_sec":1.5,'
    b'"audio_strength":0.0,"blend_dilation_stage1":0}}'
)
_LTX_OUTPAINT_GOLDEN_DEFAULTS = (
    b'{"prompt":"a prompt","width":1280,"height":768,"num_frames":49,"frame_rate":24.0,"seed":-1,'
    b'"reference_video_id":"v-1","outpaint":{"pad_left":128,"pad_right":128,"pad_top":0,'
    b'"pad_bottom":0},"loras":[{"name":"in-outpainting","strength":1.0}]}'
)
_LTX_OUTPAINT_GOLDEN_BLEND_STYLE = (
    b'{"prompt":"a prompt","width":1280,"height":768,"num_frames":49,"frame_rate":24.0,"seed":7,'
    b'"loras":[{"name":"Pixar_Toon","strength":0.6},{"name":"in-outpainting","strength":1.0}],'
    b'"reference_video_id":"v-1","outpaint":{"pad_left":0,"pad_right":0,"pad_top":0,'
    b'"pad_bottom":128,"blend_dilation_stage1":8,"blend_dilation_stage2":3,'
    b'"freeze_source_audio":false}}'
)


def _raw_generate_body(models: dict, **kwargs) -> bytes:
    """The raw bytes submit_generate POSTs, with GET /models answered by ``models``."""
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json=models)
        captured["raw"] = request.content
        return httpx.Response(
            202, json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z"}
        )

    set_client(_client_for_handler(handler))
    anyio.run(functools.partial(generate.submit_generate, "a prompt", **kwargs))
    return captured["raw"]


def test_h3_inpaint_and_ltx_outpaint_bodies_are_byte_identical_to_the_ones_before():
    assert _raw_generate_body(
        _H3_INPAINT_MODELS_LISTING, width=1280, height=736, num_frames=73,
        reference_video_id="v-src", inpaint_mask_video_id="v-mask",
    ) == _H3_INPAINT_GOLDEN_DEFAULTS
    assert _raw_generate_body(
        _H3_INPAINT_MODELS_LISTING, width=1280, height=736, num_frames=73, seed=7,
        loras=[LoraArg(name="turbo", strength=1.0)], reference_video_id="v-src",
        inpaint_mask_video_id="v-mask", inpaint_audio_strength=0.0,
        inpaint_blend_dilation_stage1=0, inpaint_window_start_sec=1.5,
        negative_prompt="blur", nag_enabled=True, neg_method="vsf",
    ) == _H3_INPAINT_GOLDEN_HELPERS
    assert _raw_generate_body(
        _LTX_MODELS_LISTING, width=1280, height=768, reference_video_id="v-1",
        outpaint_pad_left=128, outpaint_pad_right=128,
    ) == _LTX_OUTPAINT_GOLDEN_DEFAULTS
    assert _raw_generate_body(
        _LTX_MODELS_LISTING, width=1280, height=768, seed=7,
        loras=[LoraArg(name="Pixar_Toon", strength=0.6)], reference_video_id="v-1",
        outpaint_pad_bottom=128, outpaint_blend_dilation_stage1=8,
        outpaint_freeze_source_audio=False,
    ) == _LTX_OUTPAINT_GOLDEN_BLEND_STYLE


def _no_http_handler(request: httpx.Request) -> httpx.Response:
    raise AssertionError(f"no HTTP call expected, got {request.method} {request.url.path}")


def test_submit_generate_inpaint_with_outpaint_raises_before_any_http_call():
    set_client(_client_for_handler(_no_http_handler))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(
            functools.partial(
                generate.submit_generate,
                "a prompt",
                width=1280,
                height=736,
                reference_video_id="v-src",
                inpaint_mask_video_id="v-mask",
                outpaint_pad_left=128,
            )
        )

    assert "INPAINT_OUTPAINT_CONFLICT" in str(exc_info.value)


def test_submit_generate_inpaint_without_source_raises_before_any_http_call():
    set_client(_client_for_handler(_no_http_handler))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(
            functools.partial(
                generate.submit_generate,
                "a prompt",
                width=1280,
                height=736,
                inpaint_mask_video_id="v-mask",
            )
        )

    assert "INPAINT_SOURCE_REQUIRED" in str(exc_info.value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"inpaint_audio_strength": 0.5},
        {"inpaint_blend_dilation_stage1": 2},
        {"inpaint_window_start_sec": 0.0},
        {"inpaint_blend_dilation_stage2": 2},
    ],
)
def test_submit_generate_inpaint_helper_args_without_mask_raise_before_any_http_call(kwargs):
    set_client(_client_for_handler(_no_http_handler))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(
            functools.partial(
                generate.submit_generate, "a prompt", reference_video_id="v-src", **kwargs
            )
        )

    assert "INPAINT_MASK_REQUIRED" in str(exc_info.value)


def test_submit_generate_input_schema_exposes_inpaint_arguments():
    async def _run():
        mcp = build_server()
        return await mcp.list_tools()

    tools = anyio.run(_run)
    tool = next(t for t in tools if t.name == "submit_generate")
    props = tool.inputSchema["properties"]
    for name in (
        "inpaint_mask_video_id",
        "inpaint_audio_strength",
        "inpaint_blend_dilation_stage1",
        "inpaint_window_start_sec",
        "inpaint_blend_dilation_stage2",
    ):
        assert name in props, f"{name} missing from submit_generate schema"
        assert props[name].get("default") is None, name
        assert name not in tool.inputSchema.get("required", []), name
    # LTX's stage 2 is the newest argument, so it is the last one (D49); the
    # source video stays on reference_video_id.
    assert list(props)[-1] == "inpaint_blend_dilation_stage2"
    assert "inpaint_source_video_id" not in props


@pytest.fixture()
def ltx_inpaint_client(tmp_path):
    """LTX 2.3 and LTX 2.5 on the mock backend with the in-outpainting control
    adapter registered (the shared fixtures register none; the pattern is
    tests/test_inpaint_api.py's ``inpaint_client``). Starts on LTX 2.3."""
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
    from test_inpaint_api import _control_safetensors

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
    lora = tmp_path / "in-outpainting.safetensors"
    _control_safetensors(lora)

    cfg = {
        "server": {"log_dir": (tmp_path / "logs").as_posix()},
        "model": {"backend": "mock", **fragment, "ic_loras": {"in-outpainting": lora.as_posix()}},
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


@pytest.mark.parametrize("base_model", ["LTX23", "LTX25"])
def test_ltx_inpaint_through_the_real_app(ltx_inpaint_client, tmp_path, base_model):
    """Both LTX families take the LTX shape; a longer mask is cut to num_frames
    by upload_video's max_frames (the server wants exactly num_frames)."""
    _need_ffprobe()
    from test_inpaint_api import _write_mask_mp4, _write_source_mp4

    client = ltx_inpaint_client
    output_dir = client.app_context.config.output_dir
    loaded = client.post("/api/v1/pipeline/load", json={"base_model": base_model})
    assert loaded.status_code == 200, loaded.text
    set_client(_client_for_app(client.app, output_dir))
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
    request = _metadata_of(output_dir, submitted["job_id"])["request"]
    assert request["reference_video_id"] == source_id
    assert [lora["name"] for lora in request["loras"]] == ["in-outpainting"]
    assert request["inpaint"]["mask_video_id"] == mask_upload["video_id"]
    assert request["inpaint"]["window_start_sec"] == 0.0
    assert request["inpaint"]["blend_dilation_stage1"] == 5  # the server's default (the panel's)
    assert request["inpaint"]["blend_dilation_stage2"] == 3


def test_descriptions_and_instructions_drop_the_ltx_inpaint_refusal_and_the_72():
    from mcp_server.server import INSTRUCTIONS

    async def _run():
        return await build_server().list_tools()

    tools = {t.name: t for t in anyio.run(_run)}
    instructions = "".join(INSTRUCTIONS.split())
    generate_description = "".join(tools["submit_generate"].description.split())
    chain_description = "".join(tools["submit_chain"].description.split())
    for stale in ("MCPでは未対応", "既定の72"):
        assert stale not in instructions, stale
    assert "MCPでは未対応" not in generate_description
    assert "既定の72" not in chain_description
    assert "LTX2.3/LTX2.5/MiniMaxH3で使えます（元動画のIDはreference_video_id" in instructions


# ---- upload_video max_frames (Docs/PENDING_TASKS_CLOSED.md §3-122 companion)


def test_upload_video_max_frames_rides_on_the_query_and_returns_measurements(tmp_path):
    # api/uploads.py's upload_video declares max_frames as a Query parameter,
    # and it doubles as the "please measure this" opt-in (frame_count / fps
    # come back only when it is sent) -- which is how an agent works out a
    # retake window's start second without leaving MCP.
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["params"] = dict(request.url.params)
        return httpx.Response(
            200,
            json={
                "video_id": "v-1",
                "original_filename": "clip.mp4",
                "stored_path": "videos/v-1/input.mp4",
                "content_type": "video/mp4",
                "size_bytes": 5,
                "trimmed": False,
                "frame_count": 480,
                "fps": 24.0,
            },
        )

    set_client(_client_for_handler(handler))

    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fake\x00")

    result = anyio.run(functools.partial(uploads.upload_video, str(clip), max_frames=100000))

    assert captured["path"].endswith("/upload/video")
    assert captured["params"] == {"max_frames": "100000"}
    assert result["frame_count"] == 480
    assert result["fps"] == 24.0


def test_upload_video_without_max_frames_sends_no_query_at_all(tmp_path):
    # Tripwire: an ordinary upload's request line must stay byte-identical to
    # what it was before max_frames existed.
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["params"] = dict(request.url.params)
        return httpx.Response(
            200,
            json={
                "video_id": "v-1",
                "original_filename": "clip.mp4",
                "stored_path": "videos/v-1/input.mp4",
                "content_type": "video/mp4",
                "size_bytes": 5,
                "trimmed": False,
                "frame_count": None,
                "fps": None,
            },
        )

    set_client(_client_for_handler(handler))

    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fake\x00")

    result = anyio.run(uploads.upload_video, str(clip))

    assert captured["params"] == {}
    assert result["frame_count"] is None
    assert result["fps"] is None


def test_upload_video_input_schema_exposes_max_frames():
    async def _run():
        mcp = build_server()
        return await mcp.list_tools()

    tools = anyio.run(_run)
    tool = next(t for t in tools if t.name == "upload_video")
    assert "max_frames" in tool.inputSchema["properties"]


# ---- upload_video trim (台帳 1-316: the server's trim_start_sec / trim_duration_sec)


def test_upload_video_trim_rides_on_the_query_only_when_given(tmp_path):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["params"] = dict(request.url.params)
        return httpx.Response(
            200,
            json={
                "video_id": "v-1",
                "original_filename": "clip.mp4",
                "stored_path": "videos/v-1/input.mp4",
                "content_type": "video/mp4",
                "size_bytes": 5,
                "trimmed": True,
                "frame_count": None,
                "fps": None,
            },
        )

    set_client(_client_for_handler(handler))
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fake\x00")

    anyio.run(functools.partial(
        uploads.upload_video, str(clip), trim_start_sec=1.5, trim_duration_sec=2.0))
    assert captured["params"] == {"trim_start_sec": "1.5", "trim_duration_sec": "2.0"}
    anyio.run(functools.partial(
        uploads.upload_video, str(clip), max_frames=49, trim_start_sec=0.0, trim_duration_sec=2.0))
    assert captured["params"] == {"max_frames": "49", "trim_start_sec": "0.0", "trim_duration_sec": "2.0"}
    # Omitted: no query at all, as before the two arguments existed.
    anyio.run(uploads.upload_video, str(clip))
    assert captured["params"] == {}


def test_upload_video_input_schema_exposes_the_trim_window():
    async def _run():
        return await build_server().list_tools()

    tool = next(t for t in anyio.run(_run) if t.name == "upload_video")
    props = tool.inputSchema["properties"]
    for name in ("trim_start_sec", "trim_duration_sec"):
        assert props[name].get("default") is None, name
        assert name not in tool.inputSchema.get("required", []), name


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


# ---- frame-rate snapping (台帳 §3-71 / §3-72) --------------------------------
# The rounding rule floor(x + 0.5) is shared with webui's
# modes/single/paramUtils.ts::snapFrameRate and gradio_ui/handlers.py's
# _snap_frame_rate, but the OUT-OF-RANGE behaviour is deliberately NOT shared:
# webui clamps into [1, 60], while MCP passes the value through untouched so the
# server's own Field(ge=1.0, le=60.0) answers 422 instead of a GPU job running on
# an argument the caller never meant. Don't "fix" these tests into a parity suite.


@pytest.mark.parametrize(
    "given,expected",
    [
        (29.97, 30.0),   # NTSC
        (23.976, 24.0),  # film-over-NTSC
        (59.94, 60.0),   # NTSC 60 -- still inside the range, so still rounded
        # An exact .5 rounds UP, matching JavaScript's Math.round. Python's own
        # round() would give 24.0 and 26.0 here (banker's rounding), which is
        # precisely why the implementation uses math.floor(x + 0.5).
        (24.5, 25.0),
        (25.5, 26.0),
        (24.0, 24.0),    # already integral -- identity
        (1.0, 1.0),      # inclusive lower bound
        (60.0, 60.0),    # inclusive upper bound
    ],
)
def test_snap_frame_rate_rounds_inside_the_server_range(given, expected):
    assert generate._snap_frame_rate(given) == expected


@pytest.mark.parametrize("given", [120.0, 0.0, -5.0, 60.4, 0.9, float("nan"), float("inf")])
def test_snap_frame_rate_passes_out_of_range_and_non_finite_through(given):
    got = generate._snap_frame_rate(given)
    if got != got:  # NaN
        assert given != given
    else:
        assert got == given


def _fps_capture_handler(captured: dict, *, chain: bool = False):
    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        payload = {"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z"}
        if chain:
            payload["num_clips"] = 2
        return httpx.Response(202, json=payload)

    return handler


@pytest.mark.parametrize(
    "given,expected",
    [(29.97, 30.0), (23.976, 24.0), (120.0, 120.0), (0.0, 0.0)],
)
def test_submit_generate_snaps_frame_rate_in_payload(given, expected):
    captured: dict = {}
    set_client(_client_for_handler(_fps_capture_handler(captured)))

    anyio.run(functools.partial(generate.submit_generate, "a prompt", frame_rate=given))

    assert captured["body"]["frame_rate"] == expected


@pytest.mark.parametrize(
    "given,expected",
    [(29.97, 30.0), (23.976, 24.0), (120.0, 120.0), (0.0, 0.0)],
)
def test_submit_chain_snaps_frame_rate_in_payload(given, expected):
    captured: dict = {}
    set_client(_client_for_handler(_fps_capture_handler(captured, chain=True)))

    anyio.run(
        functools.partial(
            generate.submit_chain,
            "a prompt",
            [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)],
            frame_rate=given,
        )
    )

    assert captured["body"]["frame_rate"] == expected


# ------------------------------------------- embed_mp4_metadata (台帳 §3-164)


def _capture_generate_body(**kwargs) -> dict:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202, json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z"}
        )

    set_client(_client_for_handler(handler))
    anyio.run(functools.partial(generate.submit_generate, "a prompt", **kwargs))
    return captured["body"]


def _capture_chain_body(**kwargs) -> dict:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 1},
        )

    set_client(_client_for_handler(handler))
    anyio.run(
        functools.partial(
            generate.submit_chain, "a prompt", [ChainClipArg(num_frames=25)], **kwargs
        )
    )
    return captured["body"]


def test_submit_generate_embed_mp4_metadata_sent_only_when_off():
    # Default True: omitted and an explicit default are both off the wire.
    assert "embed_mp4_metadata" not in _capture_generate_body()
    assert "embed_mp4_metadata" not in _capture_generate_body(embed_mp4_metadata=True)
    assert _capture_generate_body(embed_mp4_metadata=False)["embed_mp4_metadata"] is False


def test_submit_chain_embed_mp4_metadata_sent_only_when_off():
    assert "embed_mp4_metadata" not in _capture_chain_body()
    assert "embed_mp4_metadata" not in _capture_chain_body(embed_mp4_metadata=True)
    assert _capture_chain_body(embed_mp4_metadata=False)["embed_mp4_metadata"] is False


def test_submit_generate_source_audio_absent_by_default():
    # Byte-identical to today's payload: no source_audio key at all.
    assert "source_audio" not in _capture_generate_body()


def test_submit_generate_source_audio_omits_strength_when_not_given():
    # The default belongs to the server; the MCP does not invent it.
    body = _capture_generate_body(source_audio_id="aud1")
    assert body["source_audio"] == {"audio_id": "aud1"}


def test_submit_generate_source_audio_explicit_strength_passes_through():
    body = _capture_generate_body(source_audio_id="aud1", source_audio_strength=0.5)
    assert body["source_audio"] == {"audio_id": "aud1", "strength": 0.5}
    # Strength 0.0 is a real value, not "omitted".
    body = _capture_generate_body(source_audio_id="aud1", source_audio_strength=0.0)
    assert body["source_audio"]["strength"] == 0.0


def test_submit_generate_source_audio_strength_only_raises_before_http():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no HTTP call expected")

    set_client(_client_for_handler(handler))
    with pytest.raises(ToolError) as exc_info:
        anyio.run(
            functools.partial(
                generate.submit_generate, "a prompt", source_audio_strength=0.5
            )
        )
    assert "source_audio_id" in str(exc_info.value)


def test_embed_mp4_metadata_argument_default_matches_the_server():
    from api.models import EMBED_MP4_METADATA_DEFAULT, GenerateChainRequest, GenerateRequest

    async def _run():
        return await build_server().list_tools()

    tools = {t.name: t for t in anyio.run(_run)}
    for name in ("submit_generate", "submit_chain"):
        prop = tools[name].inputSchema["properties"]["embed_mp4_metadata"]
        assert prop["default"] is EMBED_MP4_METADATA_DEFAULT
    assert GenerateRequest.model_fields["embed_mp4_metadata"].default is EMBED_MP4_METADATA_DEFAULT
    assert GenerateChainRequest.model_fields["embed_mp4_metadata"].default is EMBED_MP4_METADATA_DEFAULT


# ------------------------------------------------------------ submit_alpha_gen
#
# Alpha Gen (台帳 §1-83 第 1 弾). The server-side world with the ``alpha-gen``
# adapter registered and LTX 2.5 active is built by tests/test_generate_alpha_api.py
# (``_build``); it is reused here rather than copied.


def _capture_alpha_body(**kwargs) -> tuple[str, dict]:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202, json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z"}
        )

    set_client(_client_for_handler(handler))
    result = anyio.run(
        functools.partial(
            generate.submit_alpha_gen,
            kwargs.pop("reference_video_id", "vid"),
            kwargs.pop("num_frames", 9),
            **kwargs,
        )
    )
    assert result == {
        "job_id": "j1",
        "status": "queued",
        "created_at": "2026-01-01T00:00:00Z",
        "next": "wait_for_job(job_id) を呼ぶ",
    }
    return captured["path"], captured["body"]


def test_submit_alpha_gen_payload_contract_defaults_only():
    path, body = _capture_alpha_body()
    assert path == "/api/v1/generate/alpha"
    assert body == {
        "reference_video_id": "vid",
        "num_frames": 9,
        "window_start_sec": 0.0,
        "seed": -1,
        "light_mode": False,
    }
    # No fps travels: the server measures the source and keeps its fps
    # (Docs/ALPHAGEN_DESIGN.md §9.2 / §23).
    assert "frame_rate" not in body


def test_submit_alpha_gen_pass_through_sent_only_when_not_default():
    from api.models import (
        BLOCK_SWAP_PREFETCH_DEFAULT,
        FUSED_GGUF_DEQUANT_KERNEL_DEFAULT,
        KEEP_RESIDENT_DEFAULT,
        KEEP_RESIDENT_EMBEDDINGS_DEFAULT,
    )

    _, body = _capture_alpha_body(
        attention_backend="sage",
        block_swap_prefetch=not BLOCK_SWAP_PREFETCH_DEFAULT,
        fused_gguf_dequant_kernel=not FUSED_GGUF_DEQUANT_KERNEL_DEFAULT,
        keep_resident=not KEEP_RESIDENT_DEFAULT,
        keep_resident_embeddings=not KEEP_RESIDENT_EMBEDDINGS_DEFAULT,
        keep_text_conditioning=True,
        light_mode=True,
        window_start_sec=1.5,
        seed=42,
    )
    assert body["attention_backend"] == "sage"
    assert body["block_swap_prefetch"] is (not BLOCK_SWAP_PREFETCH_DEFAULT)
    assert body["fused_gguf_dequant_kernel"] is (not FUSED_GGUF_DEQUANT_KERNEL_DEFAULT)
    assert body["keep_resident"] is (not KEEP_RESIDENT_DEFAULT)
    assert body["keep_resident_embeddings"] is (not KEEP_RESIDENT_EMBEDDINGS_DEFAULT)
    assert body["keep_text_conditioning"] is True
    assert body["light_mode"] is True
    assert body["window_start_sec"] == 1.5
    assert body["seed"] == 42


def test_submit_alpha_gen_argument_defaults_match_the_server():
    from api.models import AlphaGenRequest

    async def _run():
        return await build_server().list_tools()

    tool = next(t for t in anyio.run(_run) if t.name == "submit_alpha_gen")
    props = tool.inputSchema["properties"]
    for name in (
        "window_start_sec", "seed", "light_mode", "attention_backend",
        "block_swap_prefetch", "fused_gguf_dequant_kernel", "keep_resident",
        "keep_resident_embeddings", "keep_text_conditioning",
    ):
        assert props[name]["default"] == AlphaGenRequest.model_fields[name].default, name
    assert set(tool.inputSchema.get("required", [])) == {
        "reference_video_id", "num_frames",
    }
    assert "frame_rate" not in props


def test_submit_alpha_gen_on_ltx23_surfaces_feature_unsupported(mcp_app):
    app, output_dir = mcp_app
    set_client(_client_for_app(app, output_dir))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(generate.submit_alpha_gen, "no-such-upload", 9)

    assert "FEATURE_UNSUPPORTED" in str(exc_info.value)


@pytest.mark.skipif(
    __import__("shutil").which("ffmpeg") is None or __import__("shutil").which("ffprobe") is None,
    reason="Alpha Gen measures the source and builds/finalizes with ffmpeg",
)
def test_submit_alpha_gen_runs_to_matte_via_asgi(tmp_path):
    """upload -> submit_alpha_gen -> (mock completes) -> get_job_matte_path ->
    save_job_video(which="matte"), through the real app on ASGITransport."""
    from fastapi.testclient import TestClient

    from mcp_server.tools import outputs
    from test_generate_alpha_api import _build, _write_source

    app = _build(tmp_path)
    output_dir = tmp_path / "outputs"
    with TestClient(app) as tc:
        loaded = tc.post("/api/v1/pipeline/load", json={"base_model": "LTX25"})
        assert loaded.status_code == 200, loaded.text
        src = tmp_path / "src.mkv"
        _write_source(src, 320, 256)
        with src.open("rb") as fh:
            up = tc.post("/api/v1/upload/video", files={"file": (src.name, fh, "video/x-matroska")})
        assert up.status_code == 200, up.text
        vid = up.json()["video_id"]

        set_client(_client_for_app(app, output_dir))
        submitted = anyio.run(generate.submit_alpha_gen, vid, 9)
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
    from mcp_server.tools import outputs

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/jobs/j1"
        return httpx.Response(200, json={"job_id": "j1", "status": "running", "matte": False})

    settings = Settings(base_url="http://testserver", api_key=None, output_dir=tmp_path)
    set_client(BackendClient(settings, transport=httpx.MockTransport(handler)))

    result = anyio.run(outputs.get_job_matte_path, "j1")
    assert result["path"] == str(tmp_path / "j1" / "matte.mkv")
    assert result["exists"] is False
    assert result["size_bytes"] is None
    assert result["matte"] is False
    assert "note" in result


def test_save_job_video_which_matte_missing_source_raises(tmp_path):
    from mcp_server.tools import outputs

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no HTTP call expected, got {request.method} {request.url.path}")

    settings = Settings(base_url="http://testserver", api_key=None, output_dir=tmp_path)
    set_client(BackendClient(settings, transport=httpx.MockTransport(handler)))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(
            functools.partial(outputs.save_job_video, "j1", str(tmp_path / "d"), which="matte")
        )
    assert "VIDEO_NOT_FOUND" in str(exc_info.value)


# ------------------------------------------- references (Ref2VA, MiniMax H3)


def test_submit_generate_references_are_sent_as_given_and_omitted_by_default():
    assert "references" not in _capture_generate_body()
    assert "references" not in _capture_generate_body(references=[])

    body = _capture_generate_body(
        references=[
            ReferenceArg(kind="picture", id="img-1", slot=1),
            ReferenceArg(kind="video", id="vid-1", slot=2, max_sec=6.5),
            ReferenceArg(kind="audio", id="aud-1", slot=1),
        ]
    )
    assert body["references"] == [
        {"kind": "picture", "id": "img-1", "slot": 1},
        {"kind": "video", "id": "vid-1", "slot": 2, "max_sec": 6.5},
        {"kind": "audio", "id": "aud-1", "slot": 1},
    ]


def test_submit_chain_references_are_per_clip_and_the_same_id_can_repeat():
    ref = ReferenceArg(kind="picture", id="img-same", slot=1)
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            202,
            json={"job_id": "j1", "status": "queued", "created_at": "2026-01-01T00:00:00Z", "num_clips": 3},
        )

    set_client(_client_for_handler(handler))
    anyio.run(
        generate.submit_chain,
        "a prompt",
        [
            ChainClipArg(num_frames=124, references=[ref]),
            ChainClipArg(num_frames=124),
            ChainClipArg(
                num_frames=124,
                references=[ref, ReferenceArg(kind="audio", id="aud-1", slot=1, max_sec=3.0)],
            ),
        ],
    )
    body = captured["body"]
    clips = body["clips"]
    assert clips[0]["references"] == [{"kind": "picture", "id": "img-same", "slot": 1}]
    assert "references" not in clips[1]
    assert clips[2]["references"] == [
        {"kind": "picture", "id": "img-same", "slot": 1},
        {"kind": "audio", "id": "aud-1", "slot": 1, "max_sec": 3.0},
    ]
    assert "references" not in body


def test_reference_arg_fields_match_the_server_reference_input():
    from api.models import ReferenceInput

    assert list(ReferenceArg.model_fields) == list(ReferenceInput.model_fields)
    for name, server_field in ReferenceInput.model_fields.items():
        assert ReferenceArg.model_fields[name].is_required() == server_field.is_required(), name
        assert ReferenceArg.model_fields[name].default == server_field.default, name
    assert "references" in ChainClipArg.model_fields
    assert ChainClipArg.model_fields["references"].default is None


def test_both_tools_expose_keep_reference_latents_as_an_optional_bool_defaulting_to_the_server():
    from api.models import GenerateChainRequest, GenerateRequest

    async def _run():
        return await build_server().list_tools()

    tools = {t.name: t for t in anyio.run(_run)}
    for name in ("submit_generate", "submit_chain"):
        schema = tools[name].inputSchema
        prop = schema["properties"]["keep_reference_latents"]
        assert prop["type"] == "boolean" and prop["default"] is False, name
        assert "keep_reference_latents" not in set(schema.get("required", [])), name
        assert "64GB" in tools[name].description or "64 GB" in tools[name].description, name
    assert GenerateRequest.model_fields["keep_reference_latents"].default is False
    assert GenerateChainRequest.model_fields["keep_reference_latents"].default is False


def test_keep_reference_latents_sent_only_when_true():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(202, json={"job_id": "j1", "status": "queued",
                                         "created_at": "t", "num_clips": 2})

    set_client(_client_for_handler(handler))
    anyio.run(functools.partial(generate.submit_generate, "p"))
    assert "keep_reference_latents" not in captured["body"]
    anyio.run(functools.partial(generate.submit_generate, "p", keep_reference_latents=False))
    assert "keep_reference_latents" not in captured["body"]
    anyio.run(functools.partial(generate.submit_generate, "p", keep_reference_latents=True))
    assert captured["body"]["keep_reference_latents"] is True
    clips = [ChainClipArg(num_frames=124), ChainClipArg(num_frames=124)]
    anyio.run(generate.submit_chain, "p", clips)
    assert "keep_reference_latents" not in captured["body"]
    anyio.run(functools.partial(generate.submit_chain, "p", clips, keep_reference_latents=True))
    assert captured["body"]["keep_reference_latents"] is True


#: ``submit_chain``'s Latent anchor arguments (D46), appended after
#: ``te_combined_read`` (only the catch-up's arguments follow them).
_LATENT_ANCHOR_ARGS = (
    "latent_anchor",
    "latent_anchor_strength",
    "latent_anchor_ramp_end_frame",
    "latent_anchor_start_frame",
    "latent_anchor_end_frame",
    "latent_anchor_cap_contrast_pct",
    "latent_anchor_cap_color_pct",
)


#: The arguments the catch-up to the operation panel appended at the very end of
#: each tool (after te_combined_read on submit_generate, after the Latent anchor
#: block on submit_chain).
_CATCH_UP_TAIL_ARGS = {
    "submit_generate": (
        "dynamic_prompts_enabled", "dynamic_prompts_link_seed", "dynamic_prompts_write_template",
    ),
    "submit_chain": (
        "vram16_mode",
        "dynamic_prompts_enabled", "dynamic_prompts_link_seed", "dynamic_prompts_write_template",
        "source_audio_strength",
    ),
}

#: The argument the LTX catch-up (台帳 1-316) appended after those, on submit_generate.
_LTX_CATCH_UP_TAIL_ARG = "inpaint_blend_dilation_stage2"


def _before_latent_anchor(name: str, properties) -> list[str]:
    """The tool's argument names up to ``te_combined_read``: the LTX catch-up's
    and the catch-up's trailing arguments, then ``submit_chain``'s Latent anchor
    block (D46), are checked to be the end and cut off, so the positions counted
    from the end below are the ones they were (``submit_generate`` has no such
    block)."""
    names = list(properties)
    if name == "submit_generate":
        assert names[-1] == _LTX_CATCH_UP_TAIL_ARG, names[-4:]
        names = names[:-1]
    tail = _CATCH_UP_TAIL_ARGS[name]
    assert tuple(names[-len(tail):]) == tail, names[-12:]
    names = names[: -len(tail)]
    if name == "submit_chain":
        assert tuple(names[-len(_LATENT_ANCHOR_ARGS):]) == _LATENT_ANCHOR_ARGS, names[-10:]
        return names[: -len(_LATENT_ANCHOR_ARGS)]
    assert not set(_LATENT_ANCHOR_ARGS) & set(names), name
    return names


def test_both_tools_expose_keep_text_conditioning_as_an_optional_bool_defaulting_to_the_server():
    from api.models import GenerateChainRequest, GenerateRequest

    async def _run():
        return await build_server().list_tools()

    tools = {t.name: t for t in anyio.run(_run)}
    for name in ("submit_generate", "submit_chain"):
        schema = tools[name].inputSchema
        prop = schema["properties"]["keep_text_conditioning"]
        assert prop["type"] == "boolean" and prop["default"] is False, name
        assert "keep_text_conditioning" not in set(schema.get("required", [])), name
        # Appended at the end, so no earlier call's positional order moves;
        # only the three Spark-H3 arguments (D44) and te_combined_read come
        # after it (then the blocks _before_latent_anchor cuts off).
        assert _before_latent_anchor(name, schema["properties"])[-5] == "keep_text_conditioning", name
    assert GenerateRequest.model_fields["keep_text_conditioning"].default is False
    assert GenerateChainRequest.model_fields["keep_text_conditioning"].default is False


def test_keep_text_conditioning_sent_only_when_true():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(202, json={"job_id": "j1", "status": "queued",
                                         "created_at": "t", "num_clips": 2})

    set_client(_client_for_handler(handler))
    anyio.run(functools.partial(generate.submit_generate, "p"))
    assert "keep_text_conditioning" not in captured["body"]
    anyio.run(functools.partial(generate.submit_generate, "p", keep_text_conditioning=False))
    assert "keep_text_conditioning" not in captured["body"]
    anyio.run(functools.partial(generate.submit_generate, "p", keep_text_conditioning=True))
    assert captured["body"]["keep_text_conditioning"] is True
    assert "keep_reference_latents" not in captured["body"]
    clips = [ChainClipArg(num_frames=124), ChainClipArg(num_frames=124)]
    anyio.run(generate.submit_chain, "p", clips)
    assert "keep_text_conditioning" not in captured["body"]
    anyio.run(functools.partial(generate.submit_chain, "p", clips, keep_text_conditioning=True))
    assert captured["body"]["keep_text_conditioning"] is True
    anyio.run(functools.partial(
        generate.submit_chain, "p", clips, keep_text_conditioning=True, keep_reference_latents=True))
    assert captured["body"]["keep_text_conditioning"] is True
    assert captured["body"]["keep_reference_latents"] is True


# --------------------------------------------------------------------------- #
# Spark-H3 (MiniMax H3, D44): spark_h3 + its two numbers, the three arguments
# before te_combined_read in both tools; the three keys ride together, only
# when True.
# --------------------------------------------------------------------------- #
_SPARK_KEYS = ("spark_h3", "spark_h3_topk_ratio", "spark_h3_full_steps")


def test_both_tools_expose_the_spark_h3_arguments_with_the_server_defaults():
    from api.models import GenerateChainRequest, GenerateRequest

    async def _run():
        return await build_server().list_tools()

    tools = {t.name: t for t in anyio.run(_run)}
    for name in ("submit_generate", "submit_chain"):
        schema = tools[name].inputSchema
        # Appended at the end when they came; only te_combined_read comes after
        # (then the blocks _before_latent_anchor cuts off).
        assert _before_latent_anchor(name, schema["properties"])[-4:-1] == list(_SPARK_KEYS), name
        assert not set(_SPARK_KEYS) & set(schema.get("required", [])), name
        props = schema["properties"]
        assert props["spark_h3"]["type"] == "boolean" and props["spark_h3"]["default"] is False
        assert props["spark_h3_topk_ratio"]["type"] == "number"
        assert props["spark_h3_full_steps"]["type"] == "integer"
        description = tools[name].description
        for needle in ("spark_h3_used", "spark_h3_available", "FEATURE_UNSUPPORTED"):
            assert needle in description, (name, needle)
        for model in (GenerateRequest, GenerateChainRequest):
            for key in _SPARK_KEYS:
                assert props[key]["default"] == model.model_fields[key].default, (name, key)


def test_spark_h3_keys_ride_together_only_when_true():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(202, json={"job_id": "j1", "status": "queued",
                                         "created_at": "t", "num_clips": 2})

    set_client(_client_for_handler(handler))
    clips = [ChainClipArg(num_frames=124), ChainClipArg(num_frames=124)]
    for tool, args in ((generate.submit_generate, ("p",)),
                       (generate.submit_chain, ("p", clips))):
        anyio.run(functools.partial(tool, *args))
        baseline = captured["body"]
        assert not set(_SPARK_KEYS) & set(baseline)
        # False with non-default numbers: still nothing, the same body as today.
        anyio.run(functools.partial(tool, *args, spark_h3=False,
                                    spark_h3_topk_ratio=0.1, spark_h3_full_steps=1))
        assert captured["body"] == baseline
        anyio.run(functools.partial(tool, *args, spark_h3=True))
        assert {k: captured["body"][k] for k in _SPARK_KEYS} == {
            "spark_h3": True, "spark_h3_topk_ratio": 0.2, "spark_h3_full_steps": 2}
        anyio.run(functools.partial(tool, *args, spark_h3=True,
                                    spark_h3_topk_ratio=0.13, spark_h3_full_steps=0))
        body = captured["body"]
        assert (body["spark_h3_topk_ratio"], body["spark_h3_full_steps"]) == (0.13, 0)
        # Everything else is the off body unchanged.
        assert {k: v for k, v in body.items() if k not in _SPARK_KEYS} == baseline


def test_instructions_mention_spark_h3():
    from mcp_server.server import INSTRUCTIONS

    for needle in ("spark_h3", "spark_h3_used", "spark_h3_available"):
        assert needle in INSTRUCTIONS, needle


# --------------------------------------------------------------------------- #
# te_combined_read (MiniMax H3, 台帳 1-303): the key rides only when True.
# --------------------------------------------------------------------------- #


def test_both_tools_expose_te_combined_read_last_as_an_optional_bool_defaulting_to_the_server():
    from api.models import GenerateChainRequest, GenerateRequest

    async def _run():
        return await build_server().list_tools()

    tools = {t.name: t for t in anyio.run(_run)}
    for name in ("submit_generate", "submit_chain"):
        schema = tools[name].inputSchema
        prop = schema["properties"]["te_combined_read"]
        assert prop["type"] == "boolean" and prop["default"] is False, name
        assert "te_combined_read" not in set(schema.get("required", [])), name
        # Appended at the end, so no earlier call's positional order moves
        # (only the blocks _before_latent_anchor cuts off came after it).
        assert _before_latent_anchor(name, schema["properties"])[-1] == "te_combined_read", name
        description = tools[name].description
        for needle in ("te_combined_read", "RTX 4070 Ti SUPER", "FEATURE_UNSUPPORTED"):
            assert needle in description, (name, needle)
    assert GenerateRequest.model_fields["te_combined_read"].default is False
    assert GenerateChainRequest.model_fields["te_combined_read"].default is False


def test_te_combined_read_sent_only_when_true():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(202, json={"job_id": "j1", "status": "queued",
                                         "created_at": "t", "num_clips": 2})

    set_client(_client_for_handler(handler))
    clips = [ChainClipArg(num_frames=124), ChainClipArg(num_frames=124)]
    for tool, args in ((generate.submit_generate, ("p",)),
                       (generate.submit_chain, ("p", clips))):
        anyio.run(functools.partial(tool, *args))
        baseline = captured["body"]
        assert "te_combined_read" not in baseline
        anyio.run(functools.partial(tool, *args, te_combined_read=False))
        assert captured["body"] == baseline
        anyio.run(functools.partial(tool, *args, te_combined_read=True))
        body = captured["body"]
        assert body["te_combined_read"] is True
        # Everything else is the off body unchanged.
        assert {k: v for k, v in body.items() if k != "te_combined_read"} == baseline


def test_instructions_mention_te_combined_read():
    from mcp_server.server import INSTRUCTIONS

    assert "te_combined_read" in INSTRUCTIONS
    assert "te_combined_read=true" in INSTRUCTIONS   # the LTX 2.5 refusal lists


# --------------------------------------------------------------------------- #
# Latent anchor (MiniMax H3, D46, 台帳 §1-308): seven submit_chain arguments
# after te_combined_read. True always sends the nested object, False never,
# None follows the panel's rule (the catch-up section below); the three frames
# ride only when given.
# The two body tests here answer GET /models with the LTX listing
# (_chain_models_handler and _ltx_listing, defined in the catch-up section): the
# active base model serves no constraints.chain.latent_anchor, so None sends
# nothing in them.
# --------------------------------------------------------------------------- #

#: The nested object for latent_anchor=True with every other argument left alone.
_LATENT_ANCHOR_DEFAULT_BODY = {"strength": 1.0, "cap_contrast_pct": 20, "cap_color_pct": 100}


def test_submit_chain_exposes_the_latent_anchor_arguments_last_with_their_defaults():
    import h3_chain_math

    async def _run():
        return await build_server().list_tools()

    tools = {t.name: t for t in anyio.run(_run)}
    schema = tools["submit_chain"].inputSchema
    props = schema["properties"]
    # Appended after te_combined_read (only the catch-up's arguments came after
    # them), none required.
    names = list(props)[: -len(_CATCH_UP_TAIL_ARGS["submit_chain"])]
    assert tuple(names[-len(_LATENT_ANCHOR_ARGS):]) == _LATENT_ANCHOR_ARGS
    assert names[-len(_LATENT_ANCHOR_ARGS) - 1] == "te_combined_read"
    assert not set(_LATENT_ANCHOR_ARGS) & set(schema.get("required", []))
    # Three values since the catch-up: None (the default, the panel's rule), True, False.
    assert props["latent_anchor"]["default"] is None
    assert {"type": "boolean"} in props["latent_anchor"]["anyOf"]
    assert props["latent_anchor_strength"]["type"] == "number"
    assert props["latent_anchor_strength"]["default"] == 1.0 == h3_chain_math.LATENT_ANCHOR_DEFAULT_STRENGTH
    for key in ("latent_anchor_ramp_end_frame", "latent_anchor_start_frame", "latent_anchor_end_frame"):
        assert props[key]["default"] is None, key
        assert {"type": "integer"} in props[key]["anyOf"], key
    assert props["latent_anchor_cap_contrast_pct"]["type"] == "integer"
    assert props["latent_anchor_cap_contrast_pct"]["default"] == 20
    assert props["latent_anchor_cap_color_pct"]["type"] == "integer"
    assert props["latent_anchor_cap_color_pct"]["default"] == 100
    assert (20, 100) == (
        h3_chain_math.LATENT_ANCHOR_DEFAULT_CAP_CONTRAST_PCT, h3_chain_math.LATENT_ANCHOR_DEFAULT_CAP_COLOR_PCT,
    )
    # Chain-only: a single generate has no later clips to correct.
    assert not set(_LATENT_ANCHOR_ARGS) & set(tools["submit_generate"].inputSchema["properties"])
    description = tools["submit_chain"].description
    for needle in (
        "latent_anchor", "FEATURE_UNSUPPORTED", "VALIDATION_ERROR", "constraints.chain.latent_anchor",
        "操作パネルの既定（オン）", "細部が少し甘く", "場面転換",
        *_LATENT_ANCHOR_ARGS,
    ):
        assert needle in description, needle


def test_latent_anchor_false_sends_none_of_its_keys():
    captured: dict = {}
    set_client(_client_for_handler(_chain_models_handler(captured, _ltx_listing())))
    clips = [ChainClipArg(num_frames=124), ChainClipArg(num_frames=124)]
    anyio.run(generate.submit_chain, "p", clips)
    # None read the listing, which serves no constraints.chain.latent_anchor.
    assert captured["calls"] == [("GET", "/models"), ("POST", "/generate/chain")]
    baseline = captured["body"]
    assert "latent_anchor" not in baseline
    for extra in (
        {"latent_anchor": False},
        # False with every other latent_anchor_* argument changed: still nothing.
        {"latent_anchor": False, "latent_anchor_strength": 0.3, "latent_anchor_ramp_end_frame": 23,
         "latent_anchor_start_frame": 18, "latent_anchor_end_frame": 102,
         "latent_anchor_cap_contrast_pct": 5, "latent_anchor_cap_color_pct": 0},
        {"latent_anchor_strength": 0.3, "latent_anchor_cap_color_pct": 0},
    ):
        anyio.run(functools.partial(generate.submit_chain, "p", clips, **extra))
        assert captured["body"] == baseline, extra
        assert not any(k.startswith("latent_anchor") for k in captured["body"]), extra


def test_latent_anchor_true_sends_the_nested_object_frames_only_when_given():
    captured: dict = {}
    set_client(_client_for_handler(_chain_models_handler(captured, _ltx_listing())))
    clips = [ChainClipArg(num_frames=124), ChainClipArg(num_frames=124)]
    anyio.run(generate.submit_chain, "p", clips)
    # The off body: None read the listing, which serves no constraints.chain.latent_anchor.
    assert captured["calls"] == [("GET", "/models"), ("POST", "/generate/chain")]
    baseline = captured["body"]
    cases = [
        ({}, _LATENT_ANCHOR_DEFAULT_BODY),
        ({"latent_anchor_ramp_end_frame": 23}, {**_LATENT_ANCHOR_DEFAULT_BODY, "ramp_end_frame": 23}),
        (
            {"latent_anchor_strength": 0.4, "latent_anchor_ramp_end_frame": 70,
             "latent_anchor_start_frame": 18, "latent_anchor_end_frame": 124,
             "latent_anchor_cap_contrast_pct": 0, "latent_anchor_cap_color_pct": 200},
            {"strength": 0.4, "cap_contrast_pct": 0, "cap_color_pct": 200,
             "ramp_end_frame": 70, "anchor_start_frame": 18, "anchor_end_frame": 124},
        ),
        # No truthiness test: 0 reaches the server (its 422 is the source of truth).
        ({"latent_anchor_start_frame": 0}, {**_LATENT_ANCHOR_DEFAULT_BODY, "anchor_start_frame": 0}),
        ({"latent_anchor_end_frame": 51}, {**_LATENT_ANCHOR_DEFAULT_BODY, "anchor_end_frame": 51}),
    ]
    for extra, expected in cases:
        anyio.run(functools.partial(generate.submit_chain, "p", clips, latent_anchor=True, **extra))
        body = captured["body"]
        assert body["latent_anchor"] == expected, extra
        # Everything else is the off body unchanged.
        assert {k: v for k, v in body.items() if k != "latent_anchor"} == baseline, extra


def test_latent_anchor_through_the_real_app(three_family_client, tmp_path):
    """MiniMax H3 (mock) takes the body and writes the defaults back into
    metadata.request; LTX refuses True with FEATURE_UNSUPPORTED; a conflict
    is the server's 422 VALIDATION_ERROR (no pre-check here)."""
    client = three_family_client
    output_dir = client.app_context.config.output_dir
    loaded = client.post("/api/v1/pipeline/load", json={"base_model": "MiniMaxH3"})
    assert loaded.status_code == 200, loaded.text
    set_client(_client_for_app(client.app, output_dir))
    clips = [ChainClipArg(num_frames=73), ChainClipArg(num_frames=56)]
    submitted = anyio.run(functools.partial(
        generate.submit_chain, "a lighthouse", clips, width=256, height=160,
        latent_anchor=True, latent_anchor_strength=0.5,
    ))
    meta = json.loads((output_dir / submitted["job_id"] / "metadata.json").read_text(encoding="utf-8"))
    assert meta["request"]["latent_anchor"] == {
        "strength": 0.5, "ramp_end_frame": 34, "anchor_start_frame": 1, "anchor_end_frame": 73,
        "cap_contrast_pct": 20, "cap_color_pct": 100,
    }
    assert meta["h3"]["latent_anchor"]["mock"] is True
    with pytest.raises(ToolError) as exc_info:
        anyio.run(functools.partial(
            generate.submit_chain, "a lighthouse", clips, width=256, height=160,
            latent_anchor=True, pi_h3="4steps",
        ))
    assert "VALIDATION_ERROR" in str(exc_info.value)
    loaded = client.post("/api/v1/pipeline/load", json={"base_model": "LTX23"})
    assert loaded.status_code == 200, loaded.text
    ltx_clips = [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)]
    with pytest.raises(ToolError) as exc_info:
        anyio.run(functools.partial(
            generate.submit_chain, "a lighthouse", ltx_clips, width=384, height=256, latent_anchor=True,
        ))
    assert "FEATURE_UNSUPPORTED" in str(exc_info.value)


def test_instructions_mention_latent_anchor():
    from mcp_server.server import INSTRUCTIONS

    for needle in ("latent_anchor", "constraints.chain.latent_anchor", "latent_anchor_strength",
                   "latent_anchor_cap_contrast_pct", "latent_anchor_cap_color_pct"):
        assert needle in INSTRUCTIONS, needle
    assert "latent_anchor=true" in INSTRUCTIONS   # the LTX 2.5 submit_chain refusal list


def test_list_models_describes_constraints_chain_latent_anchor():
    async def _run():
        return await build_server().list_tools()

    tools = {t.name: t for t in anyio.run(_run)}
    description = tools["list_models"].description
    for needle in ("``chain``", "``latent_anchor``", "max_margin", "anchor_window"):
        assert needle in description, needle


# --------------------------------------------------------------------------- #
# The catch-up to the operation panel (MiniMax H3): source_video_context_frames
# sent only when given, submit_chain's vram16_mode, Dynamic Prompts, the three
# values of latent_anchor, a clip's own A2V and the top-level audio distributed
# to the clips, and the two refusals before the POST.
# --------------------------------------------------------------------------- #


def _h3_constraints() -> dict:
    """The constraints MiniMax H3 serves on GET /models (the adapter's own rules)."""
    from services.engines.h3 import adapter as h3

    return h3.REQUEST_RULES.constraints()


def _ltx_constraints() -> dict:
    from services.engines.ltx.request_rules import LTX_REQUEST_RULES

    return LTX_REQUEST_RULES.constraints()


def _listing(active_constraints: dict) -> dict:
    """A GET /models answer whose active base model serves ``active_constraints``;
    an inactive entry serving every H3 key must not count."""
    return {
        "base_models": [
            {"id": "Inactive", "active": False, "constraints": _h3_constraints()},
            {"id": "Active", "active": True, "constraints": active_constraints},
        ]
    }


def _h3_listing() -> dict:
    return _listing(_h3_constraints())


def _ltx_listing() -> dict:
    return _listing(_ltx_constraints())


def _chain_models_handler(captured: dict, models):
    """GET /models -> ``models`` (a dict: 200; None: an error envelope; an
    exception instance: raised from the transport), POST /generate/chain -> 202.

    Every request lands in ``captured["calls"]`` as ``(method, path)`` (asserting
    inside the handler would not do for the GET: an unreadable listing, whatever
    the exception, is read as "no key"), the POST's raw bytes in
    ``captured["raw"]`` and its parsed body in ``captured["body"]``.
    """
    captured.setdefault("calls", [])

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
        return httpx.Response(202, json={"job_id": "j1", "status": "queued",
                                         "created_at": "t", "num_clips": 2})

    return handler


def _chain_with(models, *args, **kwargs) -> tuple[dict, dict]:
    """Runs submit_chain against ``_chain_models_handler``; ``(captured, result)``."""
    captured: dict = {}
    set_client(_client_for_handler(_chain_models_handler(captured, models)))
    result = anyio.run(functools.partial(generate.submit_chain, *args, **kwargs))
    return captured, result


def _gets(captured: dict) -> int:
    return sum(1 for method, _ in captured["calls"] if method == "GET")


# ---- the LTX bodies are the ones sent before the catch-up -------------------

#: submit_chain's bodies for the LTX calls below, byte for byte as the code before
#: the catch-up sent them (captured from that code with an LTX listing).
_LTX_GOLDEN_DEFAULTS = (
    b'{"prompt":"a prompt","width":512,"height":320,"frame_rate":24.0,"seed":-1,'
    b'"overlap_frames":3,"overlap_strength":0.5,"clips":[{"num_frames":25},{"num_frames":25}],'
    b'"chunked_upsample":true}'
)
_LTX_GOLDEN_V2V_73 = (
    b'{"prompt":"a prompt","negative_prompt":"blur","width":512,"height":320,"frame_rate":24.0,'
    b'"seed":7,"nag_enabled":true,"nag_scale":11.0,"nag_tau":2.5,"nag_alpha":0.25,'
    b'"neg_method":"nag","vsf_scale":1.5,"stage2_window":"w31","overlap_frames":3,'
    b'"overlap_strength":0.5,"clips":[{"num_frames":97,"prompt":"go"}],'
    b'"source_video":{"video_id":"v-src","context_frames":73},'
    b'"loras":[{"name":"style","strength":0.7}],"chunked_upsample":true}'
)
_LTX_GOLDEN_A2V = (
    b'{"prompt":"a prompt","width":512,"height":320,"frame_rate":24.0,"seed":-1,'
    b'"overlap_frames":3,"overlap_strength":0.5,"clips":[{"num_frames":49},{"num_frames":49}],'
    b'"source_audio":{"audio_id":"aud-1"},"chunked_upsample":true}'
)
_LTX_V2V_KWARGS = dict(
    negative_prompt="blur", nag_enabled=True, loras=[LoraArg(name="style", strength=0.7)],
    stage2_window="w31", seed=7, source_video_id="v-src",
)


def test_ltx_chain_bodies_are_byte_identical_to_the_ones_before_the_catch_up():
    # Defaults, two clips: latent_anchor (None) reads GET /models once, finds no
    # constraints.chain on LTX and sends the same bytes as before.
    captured, result = _chain_with(
        _ltx_listing(), "a prompt", [ChainClipArg(num_frames=25), ChainClipArg(num_frames=25)])
    assert captured["raw"] == _LTX_GOLDEN_DEFAULTS
    assert captured["calls"] == [("GET", "/models"), ("POST", "/generate/chain")]
    assert "note" not in result
    # V2V with context_frames=73 given explicitly: one clip, nothing to read.
    captured, _ = _chain_with(
        _ltx_listing(), "a prompt", [ChainClipArg(num_frames=97, prompt="go")],
        source_video_context_frames=73, **_LTX_V2V_KWARGS)
    assert captured["raw"] == _LTX_GOLDEN_V2V_73
    assert captured["calls"] == [("POST", "/generate/chain")]
    # A2V on LTX: the top-level audio as before (no constraints.chain.source_audio).
    captured, _ = _chain_with(
        _ltx_listing(), "a prompt", [ChainClipArg(num_frames=49), ChainClipArg(num_frames=49)],
        source_audio_id="aud-1")
    assert captured["raw"] == _LTX_GOLDEN_A2V
    assert _gets(captured) == 1


def test_source_video_context_frames_is_sent_only_when_given():
    # Omitted: the only difference from the golden is the missing key (LTX's
    # server default is 73; H3 writes back 22).
    captured, _ = _chain_with(
        _ltx_listing(), "a prompt", [ChainClipArg(num_frames=97, prompt="go")], **_LTX_V2V_KWARGS)
    body = captured["body"]
    assert body["source_video"] == {"video_id": "v-src"}
    golden = json.loads(_LTX_GOLDEN_V2V_73)
    golden["source_video"].pop("context_frames")
    assert body == golden
    # Any given value is sent as it is (the server's 422 judges it).
    for value in (22, 73, 0):
        captured, _ = _chain_with(
            _ltx_listing(), "a prompt", [ChainClipArg(num_frames=97)],
            source_video_id="v", source_video_context_frames=value)
        assert captured["body"]["source_video"] == {"video_id": "v", "context_frames": value}
    # No source video: no source_video key, whatever the argument.
    captured, _ = _chain_with(
        _ltx_listing(), "a prompt", [ChainClipArg(num_frames=97)], source_video_context_frames=73)
    assert "source_video" not in captured["body"]


def test_submit_chain_input_schema_context_frames_defaults_to_none():
    async def _run():
        return await build_server().list_tools()

    tools = {t.name: t for t in anyio.run(_run)}
    prop = tools["submit_chain"].inputSchema["properties"]["source_video_context_frames"]
    assert prop["default"] is None
    assert {"type": "integer"} in prop["anyOf"]


# ---- vram16_mode on submit_chain ---------------------------------------------


def test_submit_chain_vram16_mode_sent_only_when_given():
    clips = [ChainClipArg(num_frames=124), ChainClipArg(num_frames=124)]
    captured, _ = _chain_with(_ltx_listing(), "p", clips)
    baseline = captured["body"]
    assert "vram16_mode" not in baseline
    for value in (False, True):
        captured, _ = _chain_with(_ltx_listing(), "p", clips, vram16_mode=value)
        body = captured["body"]
        assert body["vram16_mode"] is value
        assert {k: v for k, v in body.items() if k != "vram16_mode"} == baseline


# ---- Dynamic Prompts ------------------------------------------------------------

#: The operation panel's dynamicPromptsRequestFields table
#: (webui/src/shell/dynamicPromptsSettings.test.ts), as (arguments, keys sent).
_DYNAMIC_PROMPTS_TABLE = [
    ({}, {}),
    # Disabled: nothing, even with both sub-options off their defaults.
    ({"dynamic_prompts_link_seed": True, "dynamic_prompts_write_template": False}, {}),
    ({"dynamic_prompts_enabled": True}, {"dynamic_prompts_enabled": True}),
    (
        {"dynamic_prompts_enabled": True, "dynamic_prompts_link_seed": True},
        {"dynamic_prompts_enabled": True, "dynamic_prompts_link_seed": True},
    ),
    (
        {"dynamic_prompts_enabled": True, "dynamic_prompts_write_template": False},
        {"dynamic_prompts_enabled": True, "dynamic_prompts_write_template": False},
    ),
    (
        {"dynamic_prompts_enabled": True, "dynamic_prompts_link_seed": True,
         "dynamic_prompts_write_template": False},
        {"dynamic_prompts_enabled": True, "dynamic_prompts_link_seed": True,
         "dynamic_prompts_write_template": False},
    ),
]
_DYNAMIC_PROMPTS_KEYS = (
    "dynamic_prompts_enabled", "dynamic_prompts_link_seed", "dynamic_prompts_write_template",
)


@pytest.mark.parametrize(("kwargs", "expected"), _DYNAMIC_PROMPTS_TABLE)
def test_dynamic_prompts_keys_follow_the_panel_on_both_tools(kwargs, expected):
    baseline = _capture_generate_body()
    body = _capture_generate_body(**kwargs)
    assert {k: v for k, v in body.items() if k in _DYNAMIC_PROMPTS_KEYS} == expected
    assert {k: v for k, v in body.items() if k not in _DYNAMIC_PROMPTS_KEYS} == baseline

    clips = [ChainClipArg(num_frames=124), ChainClipArg(num_frames=124)]
    captured, _ = _chain_with(_ltx_listing(), "p", clips)
    baseline = captured["body"]
    captured, _ = _chain_with(_ltx_listing(), "p", clips, **kwargs)
    body = captured["body"]
    assert {k: v for k, v in body.items() if k in _DYNAMIC_PROMPTS_KEYS} == expected
    assert {k: v for k, v in body.items() if k not in _DYNAMIC_PROMPTS_KEYS} == baseline


def test_dynamic_prompts_arguments_default_to_the_server():
    from api.models import (
        DYNAMIC_PROMPTS_ENABLED_DEFAULT,
        DYNAMIC_PROMPTS_LINK_SEED_DEFAULT,
        DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT,
        GenerateChainRequest,
        GenerateRequest,
    )

    async def _run():
        return await build_server().list_tools()

    tools = {t.name: t for t in anyio.run(_run)}
    defaults = dict(zip(_DYNAMIC_PROMPTS_KEYS, (
        DYNAMIC_PROMPTS_ENABLED_DEFAULT, DYNAMIC_PROMPTS_LINK_SEED_DEFAULT,
        DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT,
    )))
    for name, model in (("submit_generate", GenerateRequest), ("submit_chain", GenerateChainRequest)):
        schema = tools[name].inputSchema
        for key, default in defaults.items():
            assert schema["properties"][key]["type"] == "boolean", (name, key)
            assert schema["properties"][key]["default"] is default, (name, key)
            assert model.model_fields[key].default is default, (name, key)
            assert key not in set(schema.get("required", [])), (name, key)
    assert "DYNAMIC_PROMPT_CYCLE" in tools["submit_generate"].description


# ---- latent_anchor: None / True / False ---------------------------------------

_TWO_CLIPS = [ChainClipArg(num_frames=124), ChainClipArg(num_frames=124)]

#: (case, listing, clips, extra kwargs, {latent_anchor value: (sent, GETs, note)}).
#: None follows the panel (served constraints.chain.latent_anchor, pi-H3 off,
#: two clips or more); True always sends; False never.
_LATENT_ANCHOR_TABLE = [
    ("h3_two_clips", _h3_listing, _TWO_CLIPS, {},
     {None: (True, 1, False), True: (True, 0, False), False: (False, 0, False)}),
    ("h3_one_clip", _h3_listing, [ChainClipArg(num_frames=124)], {},
     {None: (False, 0, False), True: (True, 0, False), False: (False, 0, False)}),
    ("h3_pi_h3", _h3_listing, _TWO_CLIPS, {"pi_h3": "4steps"},
     {None: (False, 0, False), True: (True, 0, False), False: (False, 0, False)}),
    ("ltx_two_clips", _ltx_listing, _TWO_CLIPS, {},
     {None: (False, 1, False), True: (True, 0, False), False: (False, 0, False)}),
    ("unreadable_two_clips", lambda: None, _TWO_CLIPS, {},
     {None: (False, 1, True), True: (True, 0, False), False: (False, 0, False)}),
]


@pytest.mark.parametrize("value", [None, True, False])
@pytest.mark.parametrize(
    ("case", "listing", "clips", "extra", "expected"),
    _LATENT_ANCHOR_TABLE,
    ids=[row[0] for row in _LATENT_ANCHOR_TABLE],
)
def test_latent_anchor_three_values(case, listing, clips, extra, expected, value):
    kwargs = dict(extra)
    if value is not None:
        kwargs["latent_anchor"] = value
    captured, result = _chain_with(listing(), "p", clips, **kwargs)
    sent, gets, note = expected[value]
    body = captured["body"]
    assert ("latent_anchor" in body) is sent, case
    if sent:
        assert body["latent_anchor"] == _LATENT_ANCHOR_DEFAULT_BODY, case
    assert _gets(captured) == gets, case
    assert ("note" in result) is note, case
    if note:
        # The job is already registered; the note says so and states only what was found.
        assert result["note"].startswith("このジョブは Latent anchor なしで登録しました")
        assert "latent_anchor=True" in result["note"]
        assert "GET /models" in result["note"] and "読め" not in result["note"]


def test_latent_anchor_none_sends_the_given_values_when_usable():
    captured, _ = _chain_with(
        _h3_listing(), "p", _TWO_CLIPS,
        latent_anchor_strength=0.4, latent_anchor_ramp_end_frame=23, latent_anchor_cap_color_pct=0)
    assert captured["body"]["latent_anchor"] == {
        "strength": 0.4, "cap_contrast_pct": 20, "cap_color_pct": 0, "ramp_end_frame": 23,
    }


@pytest.mark.parametrize(
    "models",
    [
        None,  # an error envelope (ToolError)
        httpx.ConnectError("refused"),  # unreachable (ToolError BACKEND_UNREACHABLE)
        httpx.ReadTimeout("slow"),  # passes the client untranslated (not a ToolError)
        ValueError("not a transport error"),  # any other exception
        {"unexpected": True},  # no base_models
        {"base_models": [{"id": "MiniMaxH3", "active": False, "constraints": {}}]},  # no active one
    ],
    ids=["envelope", "connect_error", "read_timeout", "other_exception", "no_base_models",
         "no_active"],
)
def test_an_unreadable_listing_never_fails_the_chain(models):
    captured, result = _chain_with(models, "p", _TWO_CLIPS)
    assert captured["calls"] == [("GET", "/models"), ("POST", "/generate/chain")]
    assert "latent_anchor" not in captured["body"]
    assert result["job_id"] == "j1" and "latent_anchor=True" in result["note"]
    # The top-level audio stays top-level (the LTX shape), as before.
    captured, _ = _chain_with(models, "p", _TWO_CLIPS, source_audio_id="aud", latent_anchor=False)
    assert captured["body"]["source_audio"] == {"audio_id": "aud"}
    assert all("source_audio" not in clip for clip in captured["body"]["clips"])
    assert _gets(captured) == 1


# ---- a clip's own A2V and the top-level audio's distribution -----------------


def test_chain_clip_source_audio_arg_matches_the_server_spec():
    from api.models import ChainClipSourceAudioSpec

    assert list(ChainClipSourceAudioArg.model_fields) == list(ChainClipSourceAudioSpec.model_fields)
    assert ChainClipSourceAudioArg.model_fields["audio_id"].is_required()
    # None = not sent (the server's defaults, 0.5 and 0).
    assert ChainClipSourceAudioArg.model_fields["strength"].default is None
    assert ChainClipSourceAudioArg.model_fields["offset_frames"].default is None
    assert ChainClipArg.model_fields["source_audio"].default is None


def test_a_clips_own_source_audio_is_sent_without_its_none_fields():
    clips = [
        ChainClipArg(num_frames=124, source_audio=ChainClipSourceAudioArg(audio_id="a")),
        ChainClipArg(num_frames=124, source_audio=ChainClipSourceAudioArg(
            audio_id="b", strength=0.0, offset_frames=0)),
        ChainClipArg(num_frames=124),
    ]
    captured, _ = _chain_with(_h3_listing(), "p", clips, latent_anchor=False)
    assert [clip.get("source_audio") for clip in captured["body"]["clips"]] == [
        {"audio_id": "a"},
        {"audio_id": "b", "strength": 0.0, "offset_frames": 0},
        None,
    ]
    assert captured["calls"] == [("POST", "/generate/chain")]   # nothing to read


def test_the_top_level_audio_is_distributed_to_the_clips_on_h3():
    clips = [ChainClipArg(num_frames=124)] * 3
    captured, _ = _chain_with(_h3_listing(), "p", clips, source_audio_id="long", latent_anchor=False)
    body = captured["body"]
    assert "source_audio" not in body
    # S_i = S_(i-1) + F_(i-1) - 22 (the served constraints.chain.overlap_frames).
    assert [clip["source_audio"] for clip in body["clips"]] == [
        {"audio_id": "long", "offset_frames": 0},
        {"audio_id": "long", "offset_frames": 102},
        {"audio_id": "long", "offset_frames": 204},
    ]
    assert _gets(captured) == 1
    # With a strength, every distributed clip carries it.
    captured, _ = _chain_with(
        _h3_listing(), "p", clips, source_audio_id="long", source_audio_strength=0.7, latent_anchor=False)
    assert [clip["source_audio"] for clip in captured["body"]["clips"]] == [
        {"audio_id": "long", "strength": 0.7, "offset_frames": start} for start in (0, 102, 204)
    ]


def test_a_clips_own_audio_wins_over_the_distribution_and_the_listing_is_read_once():
    own = ChainClipSourceAudioArg(audio_id="own", strength=1.0)
    clips = [
        ChainClipArg(num_frames=73),
        ChainClipArg(num_frames=56, source_audio=own),
        ChainClipArg(num_frames=39),
    ]
    # latent_anchor omitted as well: still one read, shared by both decisions.
    captured, result = _chain_with(_h3_listing(), "p", clips, source_audio_id="long")
    body = captured["body"]
    assert [clip["source_audio"] for clip in body["clips"]] == [
        {"audio_id": "long", "offset_frames": 0},
        {"audio_id": "own", "strength": 1.0},
        {"audio_id": "long", "offset_frames": 73 - 22 + 56 - 22},
    ]
    assert "source_audio" not in body
    assert body["latent_anchor"] == _LATENT_ANCHOR_DEFAULT_BODY
    assert captured["calls"] == [("GET", "/models"), ("POST", "/generate/chain")]
    assert "note" not in result


def test_the_distribution_starts_are_the_shared_modules():
    import h3_client_math

    frames = [124, 39, 226, 56]
    clips = [ChainClipArg(num_frames=f) for f in frames]
    captured, _ = _chain_with(_h3_listing(), "p", clips, source_audio_id="long", latent_anchor=False)
    overlap = _h3_constraints()["chain"]["overlap_frames"]
    assert [clip["source_audio"]["offset_frames"] for clip in captured["body"]["clips"]] == (
        h3_client_math.clip_start_frames(frames, overlap)
    )


# ---- the two refusals before the POST ------------------------------------------


def test_source_audio_strength_without_an_id_is_refused_before_any_http_call():
    captured: dict = {}
    set_client(_client_for_handler(_chain_models_handler(captured, _h3_listing())))
    with pytest.raises(ToolError) as exc_info:
        anyio.run(functools.partial(
            generate.submit_chain, "p", _TWO_CLIPS, source_audio_strength=0.5))
    assert str(exc_info.value).startswith("SOURCE_AUDIO_ID_REQUIRED: ")
    assert captured["calls"] == []


@pytest.mark.parametrize(
    ("models", "found"),
    [
        (_ltx_listing(), "list_models の有効なベースモデルの constraints.chain.source_audio がありません"),
        (None, "GET /models から有効なベースモデルの constraints.chain.source_audio を確かめられませんでした"),
        (httpx.ConnectError("refused"),
         "GET /models から有効なベースモデルの constraints.chain.source_audio を確かめられませんでした"),
    ],
    ids=["no_key", "envelope", "unreachable"],
)
def test_source_audio_strength_without_the_served_key_is_refused_before_the_post(models, found):
    captured: dict = {}
    set_client(_client_for_handler(_chain_models_handler(captured, models)))
    with pytest.raises(ToolError) as exc_info:
        anyio.run(functools.partial(
            generate.submit_chain, "p", _TWO_CLIPS, source_audio_id="aud", source_audio_strength=0.5))
    message = str(exc_info.value)
    assert message.startswith("SOURCE_AUDIO_STRENGTH_NOT_SENT: ")
    assert found in message
    # Only what was found: no family named, no cause guessed, no claim it was unread.
    for guess in ("LTX", "非対応", "MiniMax", "読め"):
        assert guess not in message, guess
    assert captured["calls"] == [("GET", "/models")]


# ---- through the real app (the mock backend's three families) -----------------


def _need_ffprobe():
    import shutil

    if shutil.which("ffprobe") is None or shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg / ffprobe not on PATH")


def _make_av_mp4(path: Path, seconds: float = 3.0) -> Path:
    """A tiny 24 fps mp4 with a 440 Hz audio track."""
    import subprocess

    from services import video_io

    cmd = [
        video_io.ffmpeg_path(), "-y", "-f", "lavfi", "-i", "color=c=red:s=64x64:r=24",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", f"{seconds:g}",
        "-c:a", "aac", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return path


def _metadata_of(output_dir: Path, job_id: str) -> dict:
    return json.loads((output_dir / job_id / "metadata.json").read_text(encoding="utf-8"))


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


# ---- the descriptions name the new behaviour -----------------------------------


def test_descriptions_and_instructions_describe_the_catch_up():
    from mcp_server.server import INSTRUCTIONS

    async def _run():
        return await build_server().list_tools()

    tools = {t.name: t for t in anyio.run(_run)}
    chain = tools["submit_chain"].description
    for needle in ("source_audio_strength", "clips[i].source_audio", "offset_frames",
                   "constraints.chain.source_audio", "vram16_mode", "dynamic_prompts_enabled",
                   "note", "**2〜24件**", "SOURCE_AUDIO_TOO_SHORT", "ふつうは ``latent_anchor`` を省略"):
        assert needle in chain, needle
    # The old limits are gone.
    for stale in ("source_video_context_frames=22", "既定の 73 のままでは", "VRAM 16GB mode はこのツールに",
                  "MCP の既定は ``False``"):
        assert stale not in chain, stale
    for needle in ("dynamic_prompts_enabled", "clips[i].source_audio", "source_audio_strength"):
        assert needle in INSTRUCTIONS, needle
    for stale in ("source_video_context_frames=22", "クリップごとの A2V は API と", "MCP の既定は off"):
        assert stale not in INSTRUCTIONS, stale
    models = tools["list_models"].description
    assert "plan_a2v_batch" in models and "source_audio_strength" in models
    assert "MiniMax H3 の ``a2v`` は API の連結の" in models   # H3's a2v != submit_chain's source_audio_id


# --------------------------------------------------------------------------- #
# The instructions name every base model that refuses: keep_resident_embeddings
# (both tools) and Alpha Gen are refused off LTX 2.5, PrunaVAED off LTX 2.3 (the
# adapters' refusal tables). The text wraps mid-sentence, so the phrases are
# looked for with every whitespace removed.
# --------------------------------------------------------------------------- #


def test_instructions_name_every_base_model_that_refuses():
    from mcp_server.server import INSTRUCTIONS

    flat = "".join(INSTRUCTIONS.split())
    for needle in (
        "LTX2.5以外（LTX2.3・MiniMaxH3）を選んでいるときにtrueを送ると422FEATURE_UNSUPPORTED",
        "submit_chainでもLTX2.5専用で、LTX2.5以外（LTX2.3・MiniMaxH3）では422",
        'vae_modeの"prune_vaed"（PrunaVAED）が使えるのはLTX2.3だけで、'
        "LTX2.5とMiniMaxH3では422FEATURE_UNSUPPORTED",
        "**LTX2.5専用**で、LTX2.5以外（LTX2.3・MiniMaxH3）を選んでいるときは422FEATURE_UNSUPPORTED",
    ):
        assert needle in flat, needle
    # The two-family wording is gone.
    for stale in (
        "LTX2.3の側で使えない機能",
        "LTX2.3を選んでいるときにtrue",
        "LTX2.5専用で、LTX2.3では422",
        "**LTX2.5専用**で、LTX2.3を選んでいるときは422",
    ):
        assert stale not in flat, stale
