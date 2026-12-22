"""Unit tests for the Batch A2V execution engine (gradio_ui/batch.py).

Driven fully offline: ApiClient is fed an ``httpx.MockTransport`` and the runner
is driven with ``sync=True`` so the whole batch runs inline — no live server, no
real thread scheduling, deterministic assertions on the emitted payloads, the
copied output files, and the CSV manifest.
"""

from __future__ import annotations

import json
import os
import threading
import time
import wave
from pathlib import Path

import httpx
import pytest

from gradio_ui.api_client import ApiClient
from gradio_ui.batch import (
    ROW_IMAGE_STRENGTH_DEFAULT,
    STATE_IDLE,
    BatchRunner,
    BatchSnapshot,
    compose_prompt,
    get_runner,
    prepare_batch_rows,
    rows_have_lora_tokens,
)
from gradio_ui.manifest import (
    IMAGE_SHARED,
    STAT_DONE,
    STAT_FAILED,
    STAT_GENERATING,
    STAT_SKIP,
    STAT_WAITING,
    BatchRow,
    read_manifest,
)


# --------------------------------------------------------------------------- #
# Fixtures / helpers.
# --------------------------------------------------------------------------- #
def _make_client(handler) -> ApiClient:
    hc = httpx.Client(transport=httpx.MockTransport(handler))
    return ApiClient("http://test", api_key="secret", client=hc)


def _write_wav(path: Path, seconds: float = 1.0, rate: int = 100) -> None:
    n = int(round(seconds * rate))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * n)


def _write_png(path: Path) -> str:
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n")
    return str(path)


def _snapshot(wav_dir: Path, out_dir: Path, **overrides) -> BatchSnapshot:
    kw = dict(
        wav_dir=str(wav_dir),
        out_dir=str(out_dir),
        prompt_common="base",
        negative="bad",
        prompt_mode="add",
        width=512,
        height=320,
        crop_output=None,
        frame_rate=24.0,
        seed=7,
        shared_images=[],
        use_adapter=False,
        ref_video_path=None,
        control_adherence=1.0,
        reference_strength=1.0,
        poll_interval=0.0,
        poll_timeout_s=30.0,
    )
    kw.update(overrides)
    return BatchSnapshot(**kw)


def _start(runner: BatchRunner, snap: BatchSnapshot, rows, api, *, known=(), **kwargs):
    """``BatchRunner.start`` preceded by the freeze ui.py's ``dispatch()`` always
    performs first: the runner sends ``row.send_prompt`` / ``row.loras`` verbatim,
    so raw rows would submit an empty prompt, a state the app cannot reach."""
    err = prepare_batch_rows(rows, snap.prompt_common, snap.prompt_mode, known)
    assert err is None, err
    return runner.start(snap, rows, api, **kwargs)


class _Server:
    """A tiny stateful mock of the REST API for the batch flow.

    upload/* -> ids, generate and generate/chain -> a fresh job id, jobs/{id} ->
    immediately ``completed`` (``failed`` for the ids in ``fail_jobs``),
    jobs/{id}/video -> mp4 bytes. ``payloads`` holds every (path, body) sent.
    """

    def __init__(self, fail_jobs=()):
        self.fail_jobs = set(fail_jobs)
        self.payloads = []
        self.image_uploads = 0
        self.audio_uploads = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/upload/audio"):
            self.audio_uploads += 1
            return httpx.Response(200, json={"audio_id": f"aud-{self.audio_uploads}"})
        if path.endswith("/upload/image"):
            self.image_uploads += 1
            return httpx.Response(200, json={"image_id": f"img-{self.image_uploads}"})
        if path.endswith(("/generate", "/generate/chain")):
            self.payloads.append((path, json.loads(request.content)))
            return httpx.Response(202, json={"job_id": f"job-{len(self.payloads)}"})
        if path.endswith("/video"):
            return httpx.Response(200, content=b"MP4DATA")
        if "/jobs/" in path:
            if path.rsplit("/jobs/", 1)[1] in self.fail_jobs:
                return httpx.Response(200, json={"status": "failed", "error": "boom"})
            return httpx.Response(200, json={"status": "completed"})
        return httpx.Response(404, json={"error": "unexpected"})


def _run_batch(tmp_path, rows, *, known=(), server=None, **snapshot):
    """Write a wav per row into ``wavs/`` and run the batch inline (outputs go to
    ``out/``): ``(server, started, reason)``. The runner always ends idle."""
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir(exist_ok=True)
    for row in rows:
        _write_wav(wav_dir / row.wav)
    server = server or _Server()
    runner = BatchRunner()
    started, reason = _start(runner, _snapshot(wav_dir, tmp_path / "out", **snapshot), rows,
                             _make_client(server.handler), known=known, sync=True)
    assert runner.state == STATE_IDLE
    return server, started, reason


def _rows(*specs) -> list[BatchRow]:
    """Build BatchRows from (wav, stat, image, prompt) tuples (all but the wav
    optional). ``image`` defaults to "" (pure audio-only A2V, no keyframe) —
    pass ``IMAGE_SHARED`` explicitly to exercise the shared-image path."""
    out = []
    for i, spec in enumerate(specs, start=1):
        wav, stat, image, prompt = spec + (STAT_WAITING, "", "")[len(spec) - 1:]
        out.append(BatchRow(queue=i, wav=wav, image=image, prompt=prompt,
                            stat=stat, frames=49))
    return out


def _wait_until(pred, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return False


# --------------------------------------------------------------------------- #
# compose_prompt (pure).
# --------------------------------------------------------------------------- #
def test_compose_prompt_add_and_replace_and_empty():
    assert compose_prompt("base", "extra", "add") == "base extra"
    assert compose_prompt("base", "extra", "replace") == "extra"
    assert compose_prompt("base", "", "add") == "base"          # empty row -> common
    assert compose_prompt("base", "   ", "replace") == "base"   # ws row -> common
    assert compose_prompt("", "only", "add") == "only"          # empty common
    assert compose_prompt("base", "extra", "unknown") == "base extra"  # default add


# --------------------------------------------------------------------------- #
# A run to its end: payloads, outputs, CSV, a failing row, a resume.
# --------------------------------------------------------------------------- #
def test_three_rows_all_done(tmp_path):
    rows = _rows(("a.wav", STAT_WAITING, IMAGE_SHARED, "smiling"),
                 ("b.wav", STAT_WAITING, IMAGE_SHARED, ""),
                 ("c.wav", STAT_WAITING, IMAGE_SHARED, "waving"))
    server, started, _ = _run_batch(
        tmp_path, rows, shared_images=[(_write_png(tmp_path / "kf.png"), 0, 0.8)])
    assert started is True
    assert [r.stat for r in rows] == [STAT_DONE, STAT_DONE, STAT_DONE]

    bodies = [body for _path, body in server.payloads]
    assert [b["prompt"] for b in bodies] == ["base smiling", "base", "base waving"]
    assert [b["source_audio"]["audio_id"] for b in bodies] == ["aud-1", "aud-2", "aud-3"]
    for b in bodies:
        assert b["clips"][0]["num_frames"] == 49
        # The shared image is uploaded once and its id reused by every row.
        assert b["clips"][0]["conditioning_images"] == [
            {"image_id": "img-1", "frame_idx": 0, "strength": 0.8}]
        assert (b["width"], b["height"], b["seed"]) == (512, 320, 7)

    # Output mp4s copied into out_dir under the wav basename.
    outputs = ["a.mp4", "b.mp4", "c.mp4"]
    assert [(tmp_path / "out" / name).read_bytes() for name in outputs] == [b"MP4DATA"] * 3
    assert [r.output for r in rows] == outputs
    disk = read_manifest(tmp_path / "wavs")
    assert [(r.stat, r.output) for r in disk] == [(STAT_DONE, name) for name in outputs]


def test_middle_row_failed_batch_continues(tmp_path):
    rows = _rows(("a.wav",), ("b.wav",), ("c.wav",))
    server, _, _ = _run_batch(tmp_path, rows, server=_Server(fail_jobs={"job-2"}))
    assert [r.stat for r in rows] == [STAT_DONE, STAT_FAILED, STAT_DONE]
    assert "boom" in rows[1].error
    assert len(server.payloads) == 3         # row 3 still submitted after the failure
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["a.mp4", "c.mp4"]


def test_resume_skips_done_and_skip_reruns_failed(tmp_path):
    rows = _rows(
        ("a.wav", STAT_DONE),         # already done -> skip
        ("b.wav", STAT_SKIP),         # skipped -> skip
        ("c.wav", STAT_FAILED),       # failed -> re-run
        ("d.wav", STAT_GENERATING),   # crash remnant -> re-run
    )
    rows[0].output = "a.mp4"
    server, _, _ = _run_batch(tmp_path, rows)
    assert (len(server.payloads), server.audio_uploads) == (2, 2)
    assert [r.stat for r in rows] == [STAT_DONE, STAT_SKIP, STAT_DONE, STAT_DONE]
    assert rows[0].output == "a.mp4"         # the finished row is untouched


def test_completed_temp_video_is_removed(tmp_path, monkeypatch):
    # An overnight run must not leave one temp mp4 per row behind.
    fetched = []
    real_fetch = ApiClient.fetch_video

    def spy(self, job_id):
        fetched.append(real_fetch(self, job_id))
        return fetched[-1]

    monkeypatch.setattr(ApiClient, "fetch_video", spy)
    rows = _rows(("a.wav",))
    _run_batch(tmp_path, rows)
    assert rows[0].stat == STAT_DONE
    assert (tmp_path / "out" / "a.mp4").read_bytes() == b"MP4DATA"
    assert len(fetched) == 1 and not os.path.exists(fetched[0])


# --------------------------------------------------------------------------- #
# One run at a time.
# --------------------------------------------------------------------------- #
def test_double_start_guard(tmp_path):
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()
    _write_wav(wav_dir / "a.wav")
    release = threading.Event()
    server = _Server()

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if "/jobs/" in path and not path.endswith("/video") and not release.is_set():
            return httpx.Response(200, json={"status": "running"})
        return server.handler(request)

    api = _make_client(handler)
    snap = _snapshot(wav_dir, tmp_path / "out", poll_interval=0.01)
    rows = _rows(("a.wav",))

    runner = BatchRunner()
    started, _ = _start(runner, snap, rows, api, sync=False)  # background thread
    assert started is True
    assert _wait_until(lambda: runner.state == "running")

    again, reason = _start(runner, snap, _rows(("a.wav",)), api)
    assert again is False
    assert "running" in reason

    release.set()
    assert _wait_until(lambda: runner.state == STATE_IDLE)
    assert rows[0].stat == STAT_DONE


def test_get_runner_is_singleton():
    # Start and Stop each ask for it: two runners would leave Stop stopping nothing.
    assert get_runner() is get_runner()


# --------------------------------------------------------------------------- #
# Start-time checks. A rejected start touches neither the rows nor the CSV.
# --------------------------------------------------------------------------- #
def _manifest_exists(tmp_path) -> bool:
    return (tmp_path / "wavs" / "batch_a2v_manifest.csv").exists()


def test_start_rejects_shared_row_when_only_non_first_slot_set(tmp_path):
    """A shared keyframe past frame 0 is not a "first keyframe": a Shared-image
    row still blocks the start."""
    rows = _rows(("a.wav", STAT_WAITING, IMAGE_SHARED))
    server, started, reason = _run_batch(
        tmp_path, rows, shared_images=[(_write_png(tmp_path / "kf.png"), 5, 0.8)])
    assert started is False
    assert "shared" in reason.lower()
    assert (server.payloads, server.image_uploads) == ([], 0)
    assert rows[0].stat == STAT_WAITING
    assert not _manifest_exists(tmp_path)


def test_start_rejects_missing_wav_dir_and_no_targets(tmp_path):
    api = _make_client(_Server().handler)
    snap = _snapshot(tmp_path / "does_not_exist", tmp_path / "out")
    ok, reason = _start(BatchRunner(), snap, _rows(("a.wav",)), api, sync=True)
    assert ok is False and "not found" in reason

    # The folder exists but every row is finished.
    _, ok, reason = _run_batch(tmp_path, _rows(("a.wav", STAT_DONE), ("b.wav", STAT_SKIP)))
    assert ok is False and "no rows" in reason


@pytest.mark.parametrize("common, mode, prompts, reason, sent", [
    pytest.param("", "add", [""], "prompt-empty-add", [], id="add-empty-common"),
    pytest.param("", "replace", ["hello", "world"], "completed",
                 [("hello", None), ("world", None)], id="replace-every-row-has-one"),
    pytest.param("   ", "replace", ["hi", "", "   "], "prompt-rows-empty:2", [],
                 id="replace-two-rows-empty"),
    # A prompt of nothing but tags is empty once parsed: every row would be a 422.
    pytest.param("<lora:A:0.8>", "add", [""], "prompt-empty-add", [], id="add-tag-only-common"),
    pytest.param("<lora:A:0.8>", "replace", ["a cat", "<lora:B:0.5>"], "prompt-rows-empty:1", [],
                 id="replace-tag-only-row"),
    pytest.param("a cat <lora:A:0.8>", "add", [""], "completed",
                 [("a cat", [{"name": "A", "strength": 0.8}])], id="add-tag-beside-text"),
])
def test_start_prompt_check(tmp_path, common, mode, prompts, reason, sent):
    """``sent``: the (prompt, loras) of each submitted row; empty when blocked."""
    rows = _rows(*[(f"{i}.wav", STAT_WAITING, "", p) for i, p in enumerate(prompts)])
    server, started, got = _run_batch(tmp_path, rows, known=("A", "B"),
                                      prompt_common=common, prompt_mode=mode)
    assert (started, got) == (bool(sent), reason)
    assert [(b["prompt"], b.get("loras")) for _path, b in server.payloads] == sent
    assert {r.stat for r in rows} == {STAT_DONE if sent else STAT_WAITING}
    assert _manifest_exists(tmp_path) is bool(sent)


@pytest.mark.parametrize("settings, ok_seconds, ok_frames, long_seconds", [
    pytest.param({}, 1.0, 17, 25.0, id="hard-cap-481"),
    pytest.param({"num_frames": 257}, 1.0, 17, 15.0, id="generate-tab-frames-257"),
    # At 24 fps these would be 65 frames and a row that still fits.
    pytest.param({"frame_rate": 30.0}, 3.0, 89, 17.0, id="at-the-snapshots-30fps"),
])
def test_start_rejudges_every_row_length(tmp_path, settings, ok_seconds, ok_frames, long_seconds):
    """A row now over the cap becomes Skip and is not sent; the others' stale frame
    counts are recomputed from the audio length and are what gets sent."""
    rows = [BatchRow(queue=1, wav="ok.wav", duration_s=ok_seconds, image="", frames=99),
            BatchRow(queue=2, wav="long.wav", duration_s=long_seconds, image="", frames=481)]
    server, started, _ = _run_batch(tmp_path, rows, **settings)
    assert started is True
    ((_path, body),) = server.payloads
    assert body["clips"][0]["num_frames"] == ok_frames
    assert server.audio_uploads == 1
    for seen in (rows, read_manifest(tmp_path / "wavs")):
        assert [(r.wav, r.stat, r.skip_reason) for r in seen] == [
            ("ok.wav", STAT_DONE, ""), ("long.wav", STAT_SKIP, "over-cap")]
        assert seen[0].frames == ok_frames


# --------------------------------------------------------------------------- #
# A row's own image: a frame-0 keyframe at the LEADING shared keyframe's strength
# (lowest frame_idx), or the app-wide default when there is none.
# --------------------------------------------------------------------------- #
def test_individual_image_attaches_frame0_at_the_shared_strength(tmp_path):
    _write_png(tmp_path / "wavs" / "face.png")       # no img_dir: looked up beside the wavs
    # The leading keyframe is listed LAST, so a slot-order reading would pick 0.9.
    server, _, _ = _run_batch(
        tmp_path, _rows(("a.wav", STAT_WAITING, "face.png", "hi")),
        shared_images=[(_write_png(tmp_path / "kf_late.png"), 24, 0.9),
                       (_write_png(tmp_path / "kf_first.png"), 0, 0.55)])
    assert server.payloads[0][1]["clips"][0]["conditioning_images"] == [
        {"image_id": "img-1", "frame_idx": 0, "strength": 0.55}]


def test_individual_image_resolved_from_separate_img_dir(tmp_path):
    _write_png(tmp_path / "imgs" / "face.png")
    rows = _rows(("a.wav", STAT_WAITING, "face.png", "hi"))
    server, started, _ = _run_batch(tmp_path, rows, img_dir=str(tmp_path / "imgs"))
    assert started is True
    assert rows[0].stat == STAT_DONE         # found, not FileNotFoundError -> Failed
    assert server.image_uploads == 1
    assert server.payloads[0][1]["clips"][0]["conditioning_images"] == [
        {"image_id": "img-1", "frame_idx": 0, "strength": ROW_IMAGE_STRENGTH_DEFAULT}]


# --------------------------------------------------------------------------- #
# BatchSnapshot -> the row's body. The snapshot is the only path from the
# Settings tab into a batch row, so a dropped line would leave an overnight run
# on the default while the screen says otherwise.
# --------------------------------------------------------------------------- #
#: One audio-only row with every setting at its default, on LTX's chain route.
_LTX_BODY = {
    "prompt": "base", "negative_prompt": "bad", "width": 512, "height": 320,
    "crop_output": None, "frame_rate": 24.0, "num_inference_steps": 8,
    "guidance_scale": 1.0, "seed": 7, "pipeline": "distilled",
    "overlap_frames": 3, "overlap_strength": 0.5, "clips": [{"num_frames": 49}],
    "source_audio": {"audio_id": "aud-1"}, "chunked_upsample": True,
    "stage2_window": "full_length",
}
#: What sends a run to POST /generate (MiniMax H3) and the values it adds.
_H3_SNAPSHOT = {
    "constraints": {
        "num_frames": {"step": 17, "offset": 5, "min": 22, "max": 481},
        "dimension_multiple": 32,
        "sampling": {
            "num_inference_steps": {"min": 1, "max": 50, "step": 1, "default": 20},
            "shift_video": {"min": 1, "max": 20, "step": 0.1, "default": 12},
            "shift_audio": {"min": 1, "max": 20, "step": 0.1, "default": 3},
        },
        "source_audio": {"strength": {"min": 0.0, "max": 1.0, "step": 0.05, "default": 0.5}},
    },
    "num_inference_steps": 11, "shift_video": 9.0, "shift_audio": 4.0,
    "source_audio_strength": 0.65,
}
_H3_BODY = {
    "prompt": "base", "negative_prompt": "bad", "width": 512, "height": 320,
    "crop_output": None, "num_frames": 49, "frame_rate": 24.0, "guidance_scale": 1.0,
    "seed": 7, "pipeline": "distilled", "conditioning_images": [],
    "num_inference_steps": 11, "shift_video": 9.0, "shift_audio": 4.0,
    "source_audio": {"audio_id": "aud-1", "strength": 0.65},
}


@pytest.mark.parametrize("route, path, body", [
    pytest.param({}, "/api/v1/generate/chain", _LTX_BODY, id="ltx"),
    pytest.param(_H3_SNAPSHOT, "/api/v1/generate", _H3_BODY, id="h3"),
])
@pytest.mark.parametrize("settings, added", [
    pytest.param({}, {}, id="defaults"),
    pytest.param({"nag_enabled": True, "nag_scale": 9.0, "nag_tau": 3.0, "nag_alpha": 0.4,
                  "vsf_scale": 2.5},
                 {"nag_enabled": True, "nag_scale": 9.0, "nag_tau": 3.0, "nag_alpha": 0.4,
                  "neg_method": "nag", "vsf_scale": 2.5}, id="nag"),
    pytest.param({"nag_enabled": True, "neg_method": "vsf", "vsf_scale": 2.0},
                 {"nag_enabled": True, "nag_scale": 11.0, "nag_tau": 2.5, "nag_alpha": 0.25,
                  "neg_method": "vsf", "vsf_scale": 2.0}, id="vsf"),
    pytest.param({"attention_backend": "sage"}, {"attention_backend": "sage"}, id="sage"),
    pytest.param({"block_swap_prefetch": False}, {"block_swap_prefetch": False},
                 id="prefetch-off"),
    pytest.param({"keep_resident": True}, {"keep_resident": True}, id="keep-resident"),
    pytest.param({"fused_gguf_dequant_kernel": False}, {"fused_gguf_dequant_kernel": False},
                 id="fused-dequant-off"),
    pytest.param({"vae_mode": "prune_vaed"}, {"vae_mode": "prune_vaed"}, id="vae"),
    pytest.param({"keep_resident_embeddings": True}, {"keep_resident_embeddings": True},
                 id="keep-resident-embeddings"),
    pytest.param({"embed_mp4_metadata": False}, {"embed_mp4_metadata": False},
                 id="mp4-metadata-off"),
    pytest.param({"spark_h3": True, "spark_h3_ratio_percent": 10, "spark_h3_full_steps": 1},
                 {"spark_h3": True, "spark_h3_topk_ratio": 0.1, "spark_h3_full_steps": 1},
                 id="spark-h3"),
    pytest.param({"spark_h3": False, "spark_h3_ratio_percent": 10, "spark_h3_full_steps": 1},
                 {}, id="spark-h3-off-sliders-moved"),
])
def test_snapshot_settings_reach_the_row_body(tmp_path, route, path, body, settings, added):
    """The whole body, on both routes: the changed setting's keys and nothing else."""
    server, started, reason = _run_batch(tmp_path, _rows(("a.wav",)), **route, **settings)
    assert started is True, reason
    assert server.payloads == [(path, {**body, **added})]


def test_unchecked_chunked_upsample_is_sent_as_false(tmp_path):
    # Always explicit: omitted, the server falls back to the slow one-pass upsample.
    server, _, _ = _run_batch(tmp_path, _rows(("a.wav",)), chunked_upsample=False)
    assert server.payloads == [("/api/v1/generate/chain", {**_LTX_BODY, "chunked_upsample": False})]


# --------------------------------------------------------------------------- #
# Per-row <lora:...> tags. ONE rule: the row sends the COMPOSED prompt, and that
# composed string is what the parser sees.
# --------------------------------------------------------------------------- #
_KNOWN_LORAS = ("A", "B")


def _prepared_row(common, row_prompt, mode, **kwargs) -> BatchRow:
    row = BatchRow(queue=1, wav="a.wav", prompt=row_prompt, image="", frames=49)
    err = prepare_batch_rows([row], common, mode, _KNOWN_LORAS, **kwargs)
    assert err is None, err
    return row


@pytest.mark.parametrize("common, prompt, mode, send_prompt, loras", [
    pytest.param("card <lora:A:0.6>", "row <lora:B:0.8>", "add", "card row",
                 [("A", 0.6), ("B", 0.8)], id="add-union"),
    pytest.param("card <lora:A:0.6>", "row <lora:A:1.2>", "add", "card row",
                 [("A", 1.2)], id="add-same-name-row-wins"),
    pytest.param("card <lora:A:0.6>", "row <lora:B:0.8>", "replace", "row",
                 [("B", 0.8)], id="replace-row-only"),
    pytest.param("card <lora:A:0.6>", "", "replace", "card",
                 [("A", 0.6)], id="replace-empty-row-takes-the-card"),
    pytest.param("card", "row", "add", "card row", [], id="no-tags"),
    pytest.param("<lora:A:0.6>", "", "add", "", [("A", 0.6)], id="tags-only-leaves-no-text"),
])
def test_row_tags_follow_the_composed_prompt(common, prompt, mode, send_prompt, loras):
    row = _prepared_row(common, prompt, mode)
    assert row.send_prompt == send_prompt
    assert row.loras == [{"name": name, "strength": strength} for name, strength in loras]
    assert row.prompt == prompt               # the user's cell is untouched


def test_row_with_a_reference_adapter_puts_the_control_lora_first():
    # A row carrying a reference_video_id and an EMPTY loras list is a 422, so
    # the control adapter is combined in even for a row with no tags.
    row = _prepared_row("card <lora:A:0.6>", "row <lora:B:0.8>", "add",
                        use_adapter=True, adapter="canny-control",
                        adapter_strength=0.7)
    assert row.loras[0] == {"name": "canny-control", "strength": 0.7}
    assert [entry["name"] for entry in row.loras] == ["canny-control", "A", "B"]

    plain = _prepared_row("card", "row", "add", use_adapter=True,
                          adapter="canny-control", adapter_strength=1.0)
    assert plain.loras == [{"name": "canny-control", "strength": 1.0}]


def test_row_with_an_unknown_tag_aborts_the_whole_dispatch():
    rows = _rows(("a.wav",), ("b.wav", STAT_WAITING, "", "<lora:nope>"))
    err = prepare_batch_rows(rows, "card", "add", _KNOWN_LORAS)
    assert err is not None and "nope" in err


def test_rows_have_lora_tokens_reads_the_composed_text():
    plain_row = _rows(("a.wav", STAT_WAITING, "", "row"))
    assert rows_have_lora_tokens(plain_row, "card <lora:A>", "add") is True
    # "replace" with a non-empty row prompt never shows the card's tags.
    assert rows_have_lora_tokens(plain_row, "card <lora:A>", "replace") is False
    tagged_row = _rows(("a.wav", STAT_WAITING, "", "<lora:B>"))
    assert rows_have_lora_tokens(tagged_row, "card", "replace") is True
    assert rows_have_lora_tokens(plain_row, "card", "add") is False


def test_a_finished_row_with_an_unknown_tag_does_not_block_the_dispatch():
    # Resume: a Done row is never submitted, so a since-deleted LoRA name in its
    # cell must not abort the run, and its freeze fields stay as they were.
    rows = _rows(("a.wav", STAT_DONE, "", "<lora:gone:1>"),
                 ("b.wav", STAT_WAITING, "", "row <lora:A:0.4>"))
    assert prepare_batch_rows(rows, "card", "add", _KNOWN_LORAS) is None
    assert (rows[0].send_prompt, rows[0].loras) == ("", [])
    assert (rows[1].send_prompt, rows[1].loras) == ("card row", [{"name": "A", "strength": 0.4}])


def test_row_loras_reach_the_payload(tmp_path):
    rows = _rows(("a.wav", STAT_WAITING, "", "row <lora:B:0.8>"),
                 ("b.wav", STAT_WAITING, "", "plain"))
    server, started, reason = _run_batch(tmp_path, rows, known=_KNOWN_LORAS,
                                         prompt_common="card <lora:A:0.6>")
    assert started is True, reason
    assert [(b["prompt"], b["loras"]) for _path, b in server.payloads] == [
        ("card row", [{"name": "A", "strength": 0.6}, {"name": "B", "strength": 0.8}]),
        ("card plain", [{"name": "A", "strength": 0.6}])]


def test_row_prompt_column_survives_a_run(tmp_path):
    # The composed text never goes into the CSV's prompt column: a rescan would
    # compose it a second time.
    rows = _rows(("a.wav", STAT_WAITING, "", "row <lora:A>"))
    _, started, reason = _run_batch(tmp_path, rows, known=_KNOWN_LORAS, prompt_common="card")
    assert started is True, reason
    assert rows[0].prompt == "row <lora:A>"
    assert read_manifest(tmp_path / "wavs")[0].prompt == "row <lora:A>"
