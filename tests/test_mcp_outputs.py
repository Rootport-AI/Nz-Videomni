"""Contract tests for mcp_server/paths.py and mcp_server/tools/outputs.py (W5).

Same two-double pattern as the other mcp_server tool test modules: the real
mock-backend app via ``httpx.ASGITransport`` (``mcp_app`` fixture) for
happy-path/real-file behavior, and ``httpx.MockTransport`` with a hand-written
handler for asserting exactly which HTTP calls happen (or don't -- notably
``save_job_video`` must never call the backend at all).
"""

from __future__ import annotations

import functools
import json
import shutil
from pathlib import Path

import anyio
import httpx
import pytest
from mcp.server.fastmcp.exceptions import ToolError

from mcp_server.client import BackendClient, set_client
from mcp_server.paths import job_joined_path, job_output_path, unique_dest
from mcp_server.settings import Settings
from mcp_server.tools import generate, outputs


def _client_for_app(app, output_dir: Path) -> BackendClient:
    transport = httpx.ASGITransport(app=app)
    settings = Settings(base_url="http://testserver", api_key=None, output_dir=output_dir)
    return BackendClient(settings, transport=transport)


def _client_for_handler(handler, output_dir: Path) -> BackendClient:
    settings = Settings(base_url="http://testserver", api_key=None, output_dir=output_dir)
    return BackendClient(settings, transport=httpx.MockTransport(handler))


@pytest.fixture(autouse=True)
def _reset_client():
    set_client(None)
    yield
    set_client(None)


def _run_completed_job(app, output_dir: Path) -> str:
    set_client(_client_for_app(app, output_dir))
    result = anyio.run(generate.submit_generate, "a bustling town square at dusk")
    return result["job_id"]


# ------------------------------------------------------------------- paths.py


def test_job_output_path_and_joined_path_are_pure_path_arithmetic(tmp_path):
    assert job_output_path(tmp_path, "abc") == tmp_path / "abc" / "output.mp4"
    assert job_joined_path(tmp_path, "abc") == tmp_path / "abc" / "joined.mp4"
    # str input works the same as Path input.
    assert job_output_path(str(tmp_path), "abc") == tmp_path / "abc" / "output.mp4"


def test_unique_dest_no_collision_returns_filename_unchanged(tmp_path):
    assert unique_dest(tmp_path, "video.mp4") == tmp_path / "video.mp4"


def test_unique_dest_collision_suffixes_incrementally(tmp_path):
    (tmp_path / "video.mp4").write_bytes(b"1")
    assert unique_dest(tmp_path, "video.mp4") == tmp_path / "video_2.mp4"

    (tmp_path / "video_2.mp4").write_bytes(b"2")
    assert unique_dest(tmp_path, "video.mp4") == tmp_path / "video_3.mp4"


# ------------------------------------------------------------ get_job_video_path


def test_get_job_video_path_matches_real_output_dir_and_exists_true(mcp_app):
    app, output_dir = mcp_app
    job_id = _run_completed_job(app, output_dir)

    result = anyio.run(outputs.get_job_video_path, job_id)

    assert result["path"] == str(output_dir / job_id / "output.mp4")
    assert result["exists"] is True
    assert result["size_bytes"] > 0
    assert result["status"] == "completed"
    assert "note" not in result


def test_get_job_video_path_derives_from_settings_not_response(mcp_app, tmp_path):
    """Regression: even when the client is (mis)configured with a DIFFERENT
    output_dir than where the mock backend actually wrote files, the returned
    path is derived purely from client.output_dir -- never trusted from the
    job response."""
    app, real_output_dir = mcp_app
    job_id = _run_completed_job(app, real_output_dir)

    other_dir = tmp_path / "elsewhere"
    other_dir.mkdir()
    set_client(_client_for_app(app, other_dir))

    result = anyio.run(outputs.get_job_video_path, job_id)

    assert result["path"] == str(other_dir / job_id / "output.mp4")
    assert result["exists"] is False  # the real file lives under real_output_dir
    assert result["status"] == "completed"


def test_get_job_video_path_incomplete_job_exists_false_no_exception(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"job_id": "j1", "status": "running"})

    set_client(_client_for_handler(handler, tmp_path))

    result = anyio.run(outputs.get_job_video_path, "j1")

    assert result["exists"] is False
    assert result["size_bytes"] is None
    assert result["status"] == "running"
    assert "note" in result


# --------------------------------------------------------- get_joined_video_path


def test_get_joined_video_path_includes_joined_flag(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"job_id": "j1", "status": "completed", "joined": True})

    set_client(_client_for_handler(handler, tmp_path))

    result = anyio.run(outputs.get_joined_video_path, "j1")

    assert result["joined"] is True
    assert result["path"] == str(tmp_path / "j1" / "joined.mp4")
    assert "note" not in result


def test_get_joined_video_path_not_completed_has_note_and_joined_false(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"job_id": "j1", "status": "running", "joined": False})

    set_client(_client_for_handler(handler, tmp_path))

    result = anyio.run(outputs.get_joined_video_path, "j1")

    assert result["joined"] is False
    assert result["exists"] is False
    assert "note" in result


# -------------------------------------------------------------- save_job_video


def test_save_job_video_never_calls_the_backend(mcp_app, tmp_path):
    """save_job_video is a pure local copy -- no HTTP round trip at all."""
    app, output_dir = mcp_app
    job_id = _run_completed_job(app, output_dir)

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"save_job_video must not call the backend, got {request.url.path}")

    set_client(_client_for_handler(handler, output_dir))

    dest_dir = tmp_path / "saved"
    result = anyio.run(outputs.save_job_video, job_id, str(dest_dir))

    assert Path(result["saved_path"]) == dest_dir / f"{job_id}.mp4"
    assert Path(result["saved_path"]).exists()
    assert result["clobbered"] is False
    assert result["size_bytes"] > 0


def test_save_job_video_default_filename_and_mkdir_nested(mcp_app, tmp_path):
    app, output_dir = mcp_app
    job_id = _run_completed_job(app, output_dir)

    dest_dir = tmp_path / "saved" / "nested"  # does not exist yet
    result = anyio.run(outputs.save_job_video, job_id, str(dest_dir))

    saved = Path(result["saved_path"])
    assert saved == dest_dir / f"{job_id}.mp4"
    assert saved.exists()
    assert result["source_path"] == str(output_dir / job_id / "output.mp4")


def test_save_job_video_custom_filename(mcp_app, tmp_path):
    app, output_dir = mcp_app
    job_id = _run_completed_job(app, output_dir)

    result = anyio.run(outputs.save_job_video, job_id, str(tmp_path), "custom.mp4")

    assert Path(result["saved_path"]) == tmp_path / "custom.mp4"


def test_save_job_video_no_clobber_twice_suffixes(mcp_app, tmp_path):
    app, output_dir = mcp_app
    job_id = _run_completed_job(app, output_dir)
    dest_dir = tmp_path / "saved"

    first = anyio.run(outputs.save_job_video, job_id, str(dest_dir))
    second = anyio.run(outputs.save_job_video, job_id, str(dest_dir))

    assert Path(first["saved_path"]).name == f"{job_id}.mp4"
    assert Path(second["saved_path"]).name == f"{job_id}_2.mp4"
    assert first["clobbered"] is False
    assert second["clobbered"] is False


def test_save_job_video_no_clobber_false_overwrites(mcp_app, tmp_path):
    app, output_dir = mcp_app
    job_id = _run_completed_job(app, output_dir)
    dest_dir = tmp_path / "saved"

    first = anyio.run(outputs.save_job_video, job_id, str(dest_dir))
    second = anyio.run(outputs.save_job_video, job_id, str(dest_dir), None, False)

    assert first["saved_path"] == second["saved_path"]
    assert second["clobbered"] is True


def test_save_job_video_which_joined_missing_raises(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("save_job_video must not call the backend")

    set_client(_client_for_handler(handler, tmp_path))  # output_dir has no job folders at all

    with pytest.raises(ToolError) as exc_info:
        anyio.run(outputs.save_job_video, "no-such-job", str(tmp_path / "dest"), None, True, "joined")

    assert "VIDEO_NOT_FOUND" in str(exc_info.value)


def test_save_job_video_which_joined_succeeds_after_join(mcp_app, tmp_path):
    app, output_dir = mcp_app
    job_id = _run_completed_job(app, output_dir)

    # Simulate a completed join by writing joined.mp4 next to output.mp4 --
    # save_job_video only ever reads the local filesystem for the copy.
    joined_src = output_dir / job_id / "joined.mp4"
    joined_src.write_bytes(b"joined-bytes")

    result = anyio.run(
        outputs.save_job_video, job_id, str(tmp_path / "dest"), None, True, "joined"
    )

    assert Path(result["saved_path"]).name == f"{job_id}_joined.mp4"
    assert result["source_path"] == str(joined_src)


def test_save_job_video_invalid_which_raises(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("save_job_video must not call the backend")

    set_client(_client_for_handler(handler, tmp_path))

    with pytest.raises(ToolError):
        anyio.run(outputs.save_job_video, "j1", str(tmp_path / "dest"), None, True, "bogus")


# ---------------------------------------------------- get_mp4_info (台帳 §3-164)


def test_get_mp4_info_posts_the_path_and_returns_the_comment(tmp_path):
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"comment": "{\"job_id\": \"j1\"}"})

    set_client(_client_for_handler(handler, tmp_path))

    result = anyio.run(outputs.get_mp4_info, "C:/videos/a.mp4")

    assert seen == {
        "method": "POST",
        "path": "/api/v1/utils/mp4-info",
        "body": {"path": "C:/videos/a.mp4"},
    }
    assert result == {"path": "C:/videos/a.mp4", "comment": '{"job_id": "j1"}'}


def test_get_mp4_info_404_becomes_tool_error(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={"error": {"code": "MEDIA_NOT_FOUND", "message": "media file not found: x"}},
        )

    set_client(_client_for_handler(handler, tmp_path))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(outputs.get_mp4_info, "C:/videos/missing.mp4")

    assert "MEDIA_NOT_FOUND" in str(exc_info.value)


def test_get_mp4_info_reads_a_real_job_output_via_mcp_app(mcp_app):
    """End to end on the mock backend: the generated output.mp4 carries the
    metadata.json text, and the tool returns it."""
    from services import video_io

    app, output_dir = mcp_app
    job_id = _run_completed_job(app, output_dir)
    output = output_dir / job_id / "output.mp4"

    result = anyio.run(outputs.get_mp4_info, str(output))

    metadata = json.loads((output_dir / job_id / "metadata.json").read_text(encoding="utf-8"))
    assert result["comment"] == video_io.recipe_text(metadata)


# ------------------------------------------- Alpha Gen exit (台帳 §3-229)
#
# export_alpha_rgba / export_alpha_chroma only POST and hand the server's
# answer back with LOCAL absolute paths; every refusal is the server's (D26).
# save_job_video copies the three exit files with the GET routes' filenames.


def _alpha_answer(kind: str, body: dict) -> dict:
    """The server's AlphaOutputResponse for ``body`` (its ``path`` is store-relative)."""
    color = body.get("color")
    return {
        "job_id": "j1",
        "kind": kind,
        "color": color,
        "transparent_threshold": body["transparent_threshold"],
        "opaque_threshold": body["opaque_threshold"],
        "path": f"outputs/j1/{'rgba.mov' if kind == 'rgba' else f'chroma_{color}.mp4'}",
        "reused": False,
    }


def _capture_alpha_export(tool, tmp_path, *args, **kwargs) -> tuple[dict, dict]:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        kind = "rgba" if request.url.path.endswith("/rgba") else "chroma"
        return httpx.Response(200, json=_alpha_answer(kind, seen["body"]))

    set_client(_client_for_handler(handler, tmp_path))
    result = anyio.run(functools.partial(tool, *args, **kwargs))
    return seen, result


def test_alpha_exit_paths_are_the_servers_file_names(tmp_path):
    from api.models import ALPHA_CHROMA_COLORS
    from mcp_server.paths import job_alpha_chroma_path, job_alpha_preview_path, job_alpha_rgba_path
    from services.alpha_outputs_record import PREVIEW_FILENAME, RGBA_FILENAME, chroma_filename

    assert job_alpha_rgba_path(tmp_path, "abc") == tmp_path / "abc" / RGBA_FILENAME
    assert job_alpha_preview_path(str(tmp_path), "abc") == tmp_path / "abc" / PREVIEW_FILENAME
    for color in ALPHA_CHROMA_COLORS:
        assert job_alpha_chroma_path(tmp_path, "abc", color) == tmp_path / "abc" / chroma_filename(color)


def test_export_alpha_rgba_posts_the_default_thresholds_and_answers_local_paths(tmp_path):
    seen, result = _capture_alpha_export(outputs.export_alpha_rgba, tmp_path, "j1")

    assert seen == {
        "method": "POST",
        "path": "/api/v1/jobs/j1/alpha/rgba",
        "body": {"transparent_threshold": 7, "opaque_threshold": 248},
    }
    assert result == {
        "job_id": "j1",
        "kind": "rgba",
        "color": None,
        "transparent_threshold": 7,
        "opaque_threshold": 248,
        "path": str(tmp_path / "j1" / "rgba.mov"),          # not the server's store-relative path
        "preview_path": str(tmp_path / "j1" / "alpha_preview.mp4"),
        "reused": False,
        "finished": True,
    }


def test_export_alpha_rgba_sends_the_given_thresholds(tmp_path):
    seen, result = _capture_alpha_export(
        outputs.export_alpha_rgba, tmp_path, "j1", transparent_threshold=0, opaque_threshold=0
    )
    assert seen["body"] == {"transparent_threshold": 0, "opaque_threshold": 0}
    assert (result["transparent_threshold"], result["opaque_threshold"]) == (0, 0)


def test_export_alpha_chroma_posts_the_colour_and_answers_the_local_path(tmp_path):
    seen, result = _capture_alpha_export(
        outputs.export_alpha_chroma, tmp_path, "j1", "magenta", opaque_threshold=200
    )

    assert seen == {
        "method": "POST",
        "path": "/api/v1/jobs/j1/alpha/chroma",
        "body": {"color": "magenta", "transparent_threshold": 7, "opaque_threshold": 200},
    }
    assert result == {
        "job_id": "j1",
        "kind": "chroma",
        "color": "magenta",
        "transparent_threshold": 7,
        "opaque_threshold": 200,
        "path": str(tmp_path / "j1" / "chroma_magenta.mp4"),
        "reused": False,
        "finished": True,
    }


@pytest.mark.parametrize("tool, args", [
    (outputs.export_alpha_rgba, ("j1",)),
    (outputs.export_alpha_chroma, ("j1", "green")),
])
def test_export_alpha_read_timeout_returns_finished_false_not_an_exception(tmp_path, tool, args):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated timeout", request=request)

    set_client(_client_for_handler(handler, tmp_path))

    result = anyio.run(tool, *args)

    assert result["finished"] is False
    assert set(result) == {"finished", "hint"}
    assert "job_status の alpha" in result["hint"]


def test_export_alpha_server_refusal_becomes_tool_error(tmp_path):
    """No precheck of our own: the server's envelope comes back as a ToolError."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422,
            json={"error": {"code": "JOB_NOT_ALPHA", "message": "job is not an Alpha Gen job: j1"}},
        )

    set_client(_client_for_handler(handler, tmp_path))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(outputs.export_alpha_chroma, "j1", "green")
    assert "JOB_NOT_ALPHA" in str(exc_info.value)


def test_export_alpha_on_an_ordinary_job_is_refused_by_the_server(mcp_app):
    """End to end on the mock backend: a text-to-video job has no alpha_gen
    block, and the server (not the tool) says so."""
    app, output_dir = mcp_app
    job_id = _run_completed_job(app, output_dir)

    with pytest.raises(ToolError) as exc_info:
        anyio.run(outputs.export_alpha_rgba, job_id)
    assert "JOB_NOT_ALPHA" in str(exc_info.value)


def test_export_alpha_argument_defaults_and_choices_match_the_server():
    from api.models import ALPHA_CHROMA_COLORS, AlphaChromaRequest, AlphaRgbaRequest
    from mcp_server.server import build_server

    async def _run():
        return await build_server().list_tools()

    tools = {t.name: t for t in anyio.run(_run)}

    rgba = tools["export_alpha_rgba"].inputSchema
    chroma = tools["export_alpha_chroma"].inputSchema
    for schema, model in ((rgba, AlphaRgbaRequest), (chroma, AlphaChromaRequest)):
        for name in ("transparent_threshold", "opaque_threshold"):
            assert schema["properties"][name]["default"] == model.model_fields[name].default, name
    assert set(rgba.get("required", [])) == {"job_id"}
    assert set(chroma.get("required", [])) == {"job_id", "color"}
    assert chroma["properties"]["color"]["enum"] == list(ALPHA_CHROMA_COLORS)

    save = tools["save_job_video"].inputSchema["properties"]
    assert save["which"]["enum"] == ["output", "joined", "matte", "rgba", "alpha_preview", "chroma"]
    assert save["which"]["default"] == "output"
    color_enums = [s["enum"] for s in save["color"]["anyOf"] if "enum" in s]
    assert color_enums == [list(ALPHA_CHROMA_COLORS)]
    assert save["color"]["default"] is None


@pytest.mark.parametrize("which, color, source_name, saved_name", [
    ("rgba", None, "rgba.mov", "{job}_rgba.mov"),
    ("alpha_preview", None, "alpha_preview.mp4", "{job}_alpha_preview.mp4"),
    ("chroma", "aqua", "chroma_aqua.mp4", "{job}_chroma_aqua.mp4"),
])
def test_save_job_video_copies_the_alpha_exit_files_without_the_backend(
    tmp_path, which, color, source_name, saved_name
):
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"save_job_video must not call the backend, got {request.url.path}")

    output_dir = tmp_path / "outputs"
    (output_dir / "j1").mkdir(parents=True)
    (output_dir / "j1" / source_name).write_bytes(b"alpha-exit-bytes")
    set_client(_client_for_handler(handler, output_dir))

    result = anyio.run(
        functools.partial(outputs.save_job_video, "j1", str(tmp_path / "dest"), which=which, color=color)
    )

    assert Path(result["saved_path"]) == tmp_path / "dest" / saved_name.format(job="j1")
    assert result["source_path"] == str(output_dir / "j1" / source_name)
    assert result["size_bytes"] == len(b"alpha-exit-bytes")


def test_save_job_video_chroma_needs_a_colour_and_a_colour_needs_chroma(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("save_job_video must not call the backend")

    set_client(_client_for_handler(handler, tmp_path))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(functools.partial(outputs.save_job_video, "j1", str(tmp_path / "d"), which="chroma"))
    assert "CHROMA_COLOR_REQUIRED" in str(exc_info.value)

    with pytest.raises(ToolError) as exc_info:
        anyio.run(functools.partial(outputs.save_job_video, "j1", str(tmp_path / "d"), color="green"))
    assert "COLOR_WITHOUT_CHROMA" in str(exc_info.value)
    assert not (tmp_path / "d").exists()


@pytest.mark.parametrize("which, color, maker", [
    ("rgba", None, "rgba.mov は export_alpha_rgba が作ります"),
    ("alpha_preview", None, "alpha_preview.mp4 は export_alpha_rgba が作ります"),
    ("chroma", "red", "chroma_red.mp4 は export_alpha_chroma(color='red') が作ります"),
])
def test_save_job_video_missing_alpha_exit_file_names_its_maker(tmp_path, which, color, maker):
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("save_job_video must not call the backend")

    set_client(_client_for_handler(handler, tmp_path))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(
            functools.partial(outputs.save_job_video, "j1", str(tmp_path / "d"), which=which, color=color)
        )
    assert str(exc_info.value).startswith("VIDEO_NOT_FOUND: ")
    assert maker in str(exc_info.value)


def test_save_job_video_missing_message_is_unchanged_for_the_older_kinds(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("save_job_video must not call the backend")

    set_client(_client_for_handler(handler, tmp_path))

    with pytest.raises(ToolError) as exc_info:
        anyio.run(outputs.save_job_video, "j1", str(tmp_path / "d"), None, True, "joined")
    assert str(exc_info.value) == (
        f"VIDEO_NOT_FOUND: {tmp_path / 'j1' / 'joined.mp4'} が見つかりません "
        "(which=joined、ジョブが未完了・join 未実行・または matte は Alpha Gen のジョブにしか無い、"
        "のいずれかの可能性があります)"
    )


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="Alpha Gen and its exit measure, cut and composite with ffmpeg",
)
def test_alpha_exit_runs_end_to_end_via_asgi(tmp_path):
    """upload -> submit_alpha_gen -> export_alpha_rgba (made, then reused) ->
    export_alpha_chroma -> save_job_video of the three files, through the real
    app (mock backend, LTX 2.5 with ``alpha-gen`` registered) on ASGITransport."""
    from fastapi.testclient import TestClient

    from mcp_server.tools import jobs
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

        set_client(_client_for_app(app, output_dir))
        job_id = anyio.run(generate.submit_alpha_gen, up.json()["video_id"], 9)["job_id"]
        assert anyio.run(jobs.job_status, job_id)["status"] == "completed"

        made = anyio.run(outputs.export_alpha_rgba, job_id)
        assert made["finished"] is True and made["reused"] is False
        assert Path(made["path"]) == output_dir / job_id / "rgba.mov"
        assert Path(made["path"]).stat().st_size > 0
        assert Path(made["preview_path"]) == output_dir / job_id / "alpha_preview.mp4"
        assert Path(made["preview_path"]).stat().st_size > 0
        assert anyio.run(outputs.export_alpha_rgba, job_id)["reused"] is True

        chroma = anyio.run(outputs.export_alpha_chroma, job_id, "blue", 0, 255)
        assert chroma["finished"] is True and chroma["color"] == "blue"
        assert Path(chroma["path"]) == output_dir / job_id / "chroma_blue.mp4"
        assert Path(chroma["path"]).stat().st_size > 0

        alpha = anyio.run(jobs.job_status, job_id)["alpha"]
        assert alpha["rgba"] == {"transparent_threshold": 7, "opaque_threshold": 248}
        assert alpha["chroma"] == {"blue": {"transparent_threshold": 0, "opaque_threshold": 255}}

        dest = tmp_path / "saved"
        for which, color, name in (
            ("rgba", None, f"{job_id}_rgba.mov"),
            ("alpha_preview", None, f"{job_id}_alpha_preview.mp4"),
            ("chroma", "blue", f"{job_id}_chroma_blue.mp4"),
        ):
            saved = anyio.run(
                functools.partial(outputs.save_job_video, job_id, str(dest), which=which, color=color)
            )
            assert Path(saved["saved_path"]) == dest / name
            assert saved["size_bytes"] > 0
