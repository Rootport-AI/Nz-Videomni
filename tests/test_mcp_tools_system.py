"""Contract tests for mcp_server/tools/system.py.

Two flavors of backend double, matching the plan's test-plan section:

* ``_client_for_app`` -- a real (mock-backend) FastAPI app reached through
  ``httpx.ASGITransport`` (via the ``mcp_app`` fixture). Used for the tools
  that just proxy a GET (get_config / list_models / list_loras): these check
  the REAL response shape survives the round trip.
* ``httpx.MockTransport`` with a hand-written handler. Used for
  ``load_pipeline``'s branches and ``unload_pipeline``'s error path, where the
  test needs to assert exactly which HTTP calls happened (or didn't) --
  something a real app can't tell us directly.

All tool functions are plain ``async def``, so they're driven with
``anyio.run`` directly (no new pytest plugin, per the plan).
"""

from __future__ import annotations

import json
from pathlib import Path

import anyio
import httpx
import pytest
from mcp.server.fastmcp.exceptions import ToolError

from mcp_server.client import BackendClient, set_client
from mcp_server.settings import Settings
from mcp_server.tools import system


def _client_for_app(app, output_dir: Path) -> BackendClient:
    transport = httpx.ASGITransport(app=app)
    settings = Settings(base_url="http://testserver", api_key=None, output_dir=output_dir)
    return BackendClient(settings, transport=transport)


def _client_for_handler(handler) -> BackendClient:
    settings = Settings(base_url="http://testserver", api_key=None, output_dir=Path("."))
    return BackendClient(settings, transport=httpx.MockTransport(handler))


@pytest.fixture(autouse=True)
def _reset_client():
    """Every test installs its own client; never leak one into the next test."""
    set_client(None)
    yield
    set_client(None)


# ----- real-backend-backed tools (get_config / list_models / list_loras) ---


def test_get_config_returns_limits(mcp_app):
    app, output_dir = mcp_app
    set_client(_client_for_app(app, output_dir))
    result = anyio.run(system.get_config)
    assert "limits" in result
    assert "max_num_frames" in result["limits"]


def test_list_models_has_four_categories(mcp_app):
    app, output_dir = mcp_app
    set_client(_client_for_app(app, output_dir))
    result = anyio.run(system.list_models)
    categories = result["categories"]
    assert set(categories) == {"transformer", "text_encoder", "video_vae", "audio"}
    for entry in categories.values():
        assert "active" in entry and "entries" in entry


def test_list_loras_ok(mcp_app):
    app, output_dir = mcp_app
    set_client(_client_for_app(app, output_dir))
    result = anyio.run(system.list_loras)
    assert "loras" in result
    assert isinstance(result["loras"], list)
    # 台帳 §1-104: the scanned directory and each row's verdict ride through.
    assert isinstance(result["lora_dir"], str)
    for row in result["loras"]:
        assert isinstance(row["supported"], bool)
        assert "unsupported_reason" in row


def test_list_loras_passes_the_family_fields_through():
    body = {
        "loras": [{"name": "odd", "kind": "style", "supported": False,
                   "unsupported_reason": "MiniMax H3 の LoRA として使えない可能性があります: x"}],
        "lora_dir": "models/MiniMaxH3/LoRA",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/loras")
        return httpx.Response(200, json=body)

    set_client(_client_for_handler(handler))
    assert anyio.run(system.list_loras) == body


# ----- load_pipeline branches (MockTransport: assert which calls happen) ---


def test_load_pipeline_no_op_when_already_loaded():
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        assert request.method == "GET", "no-op branch must not POST"
        return httpx.Response(
            200, json={"pipeline_loaded": True, "pipeline_type": "distilled"}
        )

    set_client(_client_for_handler(handler))
    result = anyio.run(system.load_pipeline, None, 45)

    assert result == {"no_op": True, "pipeline_loaded": True, "pipeline_type": "distilled"}
    assert calls == [("GET", "/api/v1/status")]


def test_load_pipeline_in_flight_skips_post_after_precheck():
    """models=None -> the pre-check GET still runs, but the in-flight guard
    stops it short of any POST (order per the plan: pre-check first, then
    in-flight)."""
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.method)
        assert request.method == "GET"
        return httpx.Response(200, json={"pipeline_loaded": False})

    client = _client_for_handler(handler)
    client.pipeline_load_in_flight = True
    set_client(client)

    result = anyio.run(system.load_pipeline, None, 45)

    assert result["in_flight"] is True
    assert result["started"] is False
    assert result["finished"] is False
    assert calls == ["GET"]


def test_load_pipeline_in_flight_with_explicit_models_makes_no_http_calls():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no HTTP call expected, got {request.method} {request.url.path}")

    client = _client_for_handler(handler)
    client.pipeline_load_in_flight = True
    set_client(client)

    result = anyio.run(system.load_pipeline, {"transformer": "some-name"}, 45)

    assert result["in_flight"] is True


def test_load_pipeline_read_timeout_returns_finished_false_not_an_exception():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"pipeline_loaded": False})
        raise httpx.ReadTimeout("simulated timeout", request=request)

    client = _client_for_handler(handler)
    set_client(client)

    result = anyio.run(system.load_pipeline, None, 45)

    assert result["started"] is True
    assert result["finished"] is False
    assert "hint" in result
    # in-flight flag must be cleared even on the timeout path (try/finally)
    assert client.pipeline_load_in_flight is False


def test_load_pipeline_clamps_wait_sec():
    seen_read_timeouts: list[float | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"pipeline_loaded": False})
        timeout_ext = request.extensions.get("timeout") or {}
        seen_read_timeouts.append(timeout_ext.get("read"))
        return httpx.Response(
            200, json={"pipeline_loaded": True, "pipeline_type": "distilled", "state": "loaded"}
        )

    client = _client_for_handler(handler)
    set_client(client)

    anyio.run(system.load_pipeline, None, 1)  # below min -> clamped to 5
    anyio.run(system.load_pipeline, None, 999)  # above max -> clamped to 45

    assert seen_read_timeouts == [5, 45]


def test_load_pipeline_without_arguments_job_busy_raises_tool_error_with_code():
    """No arguments and nothing loaded: the pre-check GET, then the bodyless
    POST, which the SERVER refuses mid-job; the envelope comes back as a
    ToolError naming the code."""
    calls: list[tuple[str, str]] = []
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "GET":
            return httpx.Response(200, json={"pipeline_loaded": False})
        bodies.append(json.loads(request.content))
        return httpx.Response(
            409,
            json={
                "error": {
                    "code": "JOB_BUSY",
                    "message": "A job is already running (the server runs one job at a time)",
                    "detail": "cannot load while a job is running",
                }
            },
        )

    set_client(_client_for_handler(handler))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(system.load_pipeline, None, 45)

    assert calls == [("GET", "/api/v1/status"), ("POST", "/api/v1/pipeline/load")]
    assert bodies == [{}]
    assert "JOB_BUSY" in str(exc_info.value)


# ----- unload_pipeline error translation -----------------------------------


def test_unload_pipeline_job_busy_raises_tool_error_with_code():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            409,
            json={
                "error": {
                    "code": "JOB_BUSY",
                    "message": "A job is already running (the server runs one job at a time)",
                    "detail": "cannot unload while a job is running",
                }
            },
        )

    set_client(_client_for_handler(handler))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(system.unload_pipeline)

    assert "JOB_BUSY" in str(exc_info.value)


# ----- base-model axis (§3-98 / D15): load_pipeline's base_model argument ---
#
# The MCP-specific contract is thin by design: the argument reaches the body,
# the no-op shortcut steps aside when it is given, and the base-model layer of
# GET /models comes back untouched. Everything else about a switch (which
# 409/422 a bad switch earns, what LTX 2.5 refuses) is the SERVER's contract
# and is already fixed by the API suites -- it is deliberately not restated
# here.


def test_load_pipeline_base_model_posts_without_the_status_precheck():
    """``base_model`` given -> the no-op shortcut is skipped entirely (there is
    no such thing as "already on it, do nothing" for a switch: only the server
    knows whether the requested base model is the live one), so no GET goes
    out and the body carries the id."""
    calls: list[tuple[str, str]] = []
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        assert request.method == "POST", "base_model must not take the no-op branch"
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "pipeline_loaded": True,
                "pipeline_type": "distilled",
                "state": "ready",
                "base_model": "LTX25",
                "models": {"transformer": "default"},
            },
        )

    set_client(_client_for_handler(handler))
    result = anyio.run(system.load_pipeline, None, 45, "LTX25")

    assert calls == [("POST", "/api/v1/pipeline/load")]
    assert bodies == [{"base_model": "LTX25"}]
    assert result["base_model"] == "LTX25"
    assert result["finished"] is True


def test_load_pipeline_models_and_base_model_travel_together():
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "pipeline_loaded": True,
                "pipeline_type": "distilled",
                "state": "ready",
                "base_model": "LTX25",
                "models": {"transformer": "alt"},
            },
        )

    set_client(_client_for_handler(handler))
    anyio.run(system.load_pipeline, {"transformer": "alt"}, 45, "LTX25")

    assert bodies == [{"models": {"transformer": "alt"}, "base_model": "LTX25"}]


def test_load_pipeline_base_model_job_busy_raises_tool_error_with_code():
    """A switch attempted mid-job is refused by the SERVER; the MCP side only
    has to let the envelope through as a ToolError naming the code."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            409,
            json={
                "error": {
                    "code": "JOB_BUSY",
                    "message": "A job is already running (the server runs one job at a time)",
                    "detail": "cannot swap models while a job is running",
                }
            },
        )

    set_client(_client_for_handler(handler))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(system.load_pipeline, None, 45, "LTX25")

    assert "JOB_BUSY" in str(exc_info.value)


def test_base_model_switch_and_listing_survive_the_round_trip(two_family_client, tmp_path):
    """Against a REAL (mock-backend) app with two base models: the switch is
    reflected in the response, and ``list_models`` hands back the base-model
    layer verbatim -- no projection, no reshaping, on the MCP side."""
    set_client(_client_for_app(two_family_client.app, tmp_path / "outputs"))

    loaded = anyio.run(system.load_pipeline, None, 45, "LTX25")
    assert loaded["base_model"] == "LTX25"
    assert loaded["finished"] is True

    models = anyio.run(system.list_models)
    assert models["active_base_model"] == "LTX25"
    by_id = {entry["id"]: entry for entry in models["base_models"]}
    assert set(by_id) == {"LTX23", "LTX25"}
    assert by_id["LTX25"]["active"] is True
    assert by_id["LTX23"]["active"] is False
    # The engine-capability layer is what makes the axis worth exposing.
    assert by_id["LTX25"]["unsupported_features"], "LTX 2.5 declares refusals"
    # §3-114: LTX 2.3 declares one of its own now, and it points the other way —
    # ``keep_resident_embeddings`` names a component only 2.5's pipeline has, so
    # 2.3 is the engine that has to refuse it. An empty list here again would
    # mean an MCP client could turn the knob on while 2.3 is active.
    # LTX AlphaGen 第 1 弾 added the second, same direction: ``alpha_gen`` (the
    # matte IC-LoRA is trained for 2.5). Order is the REJECT_TABLE's.
    # VRAM 16GB mode added the third: ``vram16_mode`` (MiniMax H3 only).
    # H3 single-generate A2V added the fourth: ``source_audio`` (H3 only; LTX
    # does A2V through the chain's source_audio). Ref2VA added the fifth:
    # ``references`` (H3 only). pi-H3 added the sixth: ``pi_h3`` (H3 only).
    # Sol-H3-VAE added the seventh: ``sol_vae`` (H3 only). Keeping the encoded
    # reference latents added the eighth: ``keep_reference_latents`` (H3 only).
    # Spark-H3 added ``spark_h3`` (H3 only), next to ``sol_vae``. Reading the
    # text encoder once for several prompts added ``te_combined_read`` (H3
    # only), last.
    assert by_id["LTX23"]["unsupported_features"] == [
        "keep_resident_embeddings",
        "alpha_gen",
        "vram16_mode",
        "source_audio",
        "references",
        "pi_h3",
        "sol_vae",
        "spark_h3",
        "keep_reference_latents",
        "te_combined_read",
    ]
