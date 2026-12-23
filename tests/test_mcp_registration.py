"""MCP tool registration contract.

Checks that stay true across waves: the tool NAME set (grown by later waves --
this module's EXPECTED_TOOLS is the running total, extended in place as
uploads/generate/jobs/outputs/batch land), every tool has a non-empty
description (an agent reads only the description to decide whether to call a
tool), and one end-to-end call through the real MCP protocol machinery
(``mcp.shared.memory.create_connected_server_and_client_session``) proving the
structured-output contract: a ``dict[str, Any]``-returning tool's result comes
back as-is in ``structuredContent`` -- NOT wrapped in ``{"result": ...}``
(plan's confirmed SDK behavior for FastMCP 1.28).
"""

from __future__ import annotations

from pathlib import Path

import anyio
import httpx
import pytest

import mcp.shared.memory as mcp_memory
from mcp_server.client import BackendClient, set_client
from mcp_server.server import build_server
from mcp_server.settings import Settings

# Final total (system 6 + uploads 3 + generate 3 + jobs 7 + outputs 7 +
# batch 1 = 27; outputs gained get_mp4_info with 台帳 §3-164, Alpha Gen
# (台帳 §1-83) added submit_alpha_gen and get_job_matte_path, and its exit
# (台帳 §3-229) added export_alpha_rgba and export_alpha_chroma). This is the
# one place the running total lives.
EXPECTED_TOOLS = {
    "backend_status",
    "get_config",
    "list_models",
    "load_pipeline",
    "unload_pipeline",
    "list_loras",
    "upload_image",
    "upload_video",
    "upload_audio",
    "submit_generate",
    "submit_chain",
    "submit_alpha_gen",
    "job_status",
    "list_jobs",
    "wait_for_job",
    "cancel_job",
    "delete_job",
    "purge_terminal_jobs",
    "join_job",
    "get_job_video_path",
    "get_joined_video_path",
    "get_job_matte_path",
    "export_alpha_rgba",
    "export_alpha_chroma",
    "save_job_video",
    "get_mp4_info",
    "plan_a2v_batch",
}


def test_tool_name_set_matches_expected():
    async def _run() -> set[str]:
        mcp = build_server()
        tools = await mcp.list_tools()
        return {t.name for t in tools}

    names = anyio.run(_run)
    assert names == EXPECTED_TOOLS


def test_every_tool_has_a_nonempty_description():
    async def _run():
        mcp = build_server()
        return await mcp.list_tools()

    tools = anyio.run(_run)
    assert tools, "expected at least one registered tool"
    for tool in tools:
        assert tool.description and tool.description.strip(), (
            f"tool {tool.name!r} has no description"
        )


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param({}, id="no_arguments"),
        # A placeholder argument to a tool that takes none is let through.
        pytest.param({"placeholder": ""}, id="placeholder"),
    ],
)
def test_backend_status_structured_content_not_wrapped_and_reachable_false(arguments):
    """No backend running -> reachable:false, and the dict comes back as the
    RAW structuredContent (not {"result": {...}})."""
    set_client(BackendClient(Settings(base_url="http://127.0.0.1:1", api_key=None, output_dir=Path("."))))

    async def _run():
        server = build_server()
        async with mcp_memory.create_connected_server_and_client_session(server) as session:
            return await session.call_tool("backend_status", arguments)

    try:
        result = anyio.run(_run)
    finally:
        set_client(None)

    assert result.isError is False
    content = result.structuredContent
    assert content is not None
    assert "result" not in content  # not wrapped
    assert content["reachable"] is False
    assert "base_url" in content
    assert "error" in content


def test_plan_a2v_batch_without_a_backend_answers_through_the_protocol(tmp_path):
    """plan_a2v_batch now reads GET /models; with nothing listening it still
    answers (not an error), in the LTX shape with a note, as raw structuredContent."""
    import struct
    import wave

    with wave.open(str(tmp_path / "a.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(struct.pack("<%dh" % 32000, *([0] * 32000)))
    set_client(BackendClient(Settings(base_url="http://127.0.0.1:1", api_key=None, output_dir=tmp_path)))

    async def _run():
        server = build_server()
        async with mcp_memory.create_connected_server_and_client_session(server) as session:
            return await session.call_tool("plan_a2v_batch", {"wav_dir": str(tmp_path)})

    try:
        result = anyio.run(_run)
    finally:
        set_client(None)

    assert result.isError is False
    content = result.structuredContent
    assert content is not None and "result" not in content
    assert content["target"] == "submit_chain"
    assert content["counts"] == {"total": 1, "plannable": 1, "skipped": 0}
    assert "GET /models" in content["note"]


@pytest.mark.parametrize(
    ("tool", "arguments", "expected"),
    [
        # The tool's own arguments: every wrong name is listed, the right ones are not.
        pytest.param(
            "submit_generate", {"prompt": "p", "frames": 49, "lora": []},
            "UNKNOWN_ARGUMENT: submit_generate に無い引数が指定されました: frames, lora（", id="submit_generate",
        ),
        # The nested types: the SDK's own text, which carries the wrong name.
        pytest.param(
            "submit_generate", {"prompt": "p", "loras": [{"name": "x", "weight": 0.5}]},
            "loras.0.weight", id="lora",
        ),
        pytest.param(
            "submit_generate", {"prompt": "p", "conditioning_images": [{"image_id": "i", "frame": 9}]},
            "conditioning_images.0.frame", id="conditioning_image",
        ),
        pytest.param(
            "submit_generate",
            {"prompt": "p", "references": [{"kind": "video", "id": "v", "slot": 1, "max_seconds": 3}]},
            "references.0.max_seconds", id="reference",
        ),
        pytest.param(
            "submit_chain", {"prompt": "p", "clips": [{"text": "go"}, {}]},
            "clips.0.text", id="clip",
        ),
        pytest.param(
            "submit_chain",
            {"prompt": "p", "clips": [{}, {"source_audio": {"audio_id": "a", "offset": 1}}]},
            "clips.1.source_audio.offset", id="clip_source_audio",
        ),
    ],
)
def test_an_unknown_argument_name_is_refused_before_any_http_call(tool, arguments, expected):
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(200, json={})

    set_client(BackendClient(
        Settings(base_url="http://testserver", api_key=None, output_dir=Path(".")),
        transport=httpx.MockTransport(handler),
    ))

    async def _run():
        async with mcp_memory.create_connected_server_and_client_session(build_server()) as session:
            return await session.call_tool(tool, arguments)

    try:
        result = anyio.run(_run)
    finally:
        set_client(None)

    assert result.isError is True
    assert expected in result.content[0].text
    assert calls == []
