"""Gradio's LTX catch-up (台帳 1-316 の A), stage 6a: the Generate tab's
Batch i2v (one video per image).

``gradio_ui/ltx_batch_i2v.py`` scans the image folder and runs one
``POST /generate`` per image on a thread; ``gradio_ui/ltx_batch_i2v_ui.py``
places and wires the accordion inside the Generate tab. A row's body is the
Generate tab's single body with the row's image as its only keyframe.

The row bodies are pinned the way the plan's §9 ⑩ asks: the part the batch
adds (the row image's keyframe) equals the operation panel's expectation
(``webui/src/modes/batch/buildI2vGeneratePayload.test.ts``), and the rest
equals the Gradio Generate tab's own single body for the same controls, read
through the built UI's two wirings (``dispatch`` and this Start). MockTransport
for the runner; ``three_family_client`` (the mock backend's real routes) for
two rows run to the end on LTX 2.3, LTX 2.5 and MiniMax H3. Every run here is
``sync=True`` (no thread outlives a test). No GPU. The panel's tests named here
are as of b485f614, before their cleanup of 2026-12-22.
"""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path

import gradio as gr
import httpx
import pytest

import gradio_ui.batch as batch_module
from gradio_ui import build_ui
from gradio_ui.adapters import ADAPTER_NONE
from gradio_ui.api_client import ApiClient
from gradio_ui.constraints import normalize_constraints
from gradio_ui.generation_shared import GENERATION_SETTINGS_FIELDS, NAG_FIELDS, TAIL_LENGTH
from gradio_ui.handlers import build_generate_payload
from gradio_ui.i18n import LABELS
from gradio_ui.ltx_batch_i2v import (
    BATCH_I2V_FIELDS,
    GENERATE_FIELDS,
    KEYFRAME_VALUES,
    I2vBatchJob,
    ImageBatchRunner,
    ImageRow,
    build_i2v_row_payload,
    derive_out_dir,
    generate_body_kwargs,
    get_i2v_runner,
    make_batch_i2v_start,
    read_batch_i2v_form,
    resolve_out_dir,
    row_image_strength_for,
    scan_images,
    scan_lines,
    shared_keyframes,
)
from gradio_ui.ltx_batch_i2v_ui import image_rows_to_table, result_headers
from gradio_ui.manifest import STAT_DONE, STAT_FAILED, STAT_WAITING
from gradio_ui.presets import KF_MAX_SLOTS
from test_engine_h3_adapter import _activate
from test_gradio_h3_chain import (
    H3_SCOPE,
    LTX_SCOPE,
    NO_WEIGHTS,
    SETTINGS,
    _components_under,
    _dep,
    _lang_state,
    _png,
)

_BASE = "http://testserver"
EN, JA = LABELS["en"], LABELS["ja"]

UPLOAD = {"allowed_image_extensions": [".png", ".jpg", ".jpeg", ".webp"]}
CONFIG = {"upload": UPLOAD}

#: buildI2vGeneratePayload.test.ts' fixture values (768x512, 121 frames at
#: 30 fps, seed 42) and the Generate tab's other controls at their start.
GEN = {"width": 768, "height": 512, "crop_enabled": False, "crop_w": 0, "crop_h": 0,
       "num_frames": 121, "frame_rate": 30, "seed": 42, "steps": 8, "shift_video": 12.0,
       "shift_audio": 3.0, "adapter": ADAPTER_NONE, "adapter_strength": 1.0,
       "control_adherence": 1.0, "reference_strength": 1.0, "ref_video": None}
#: The shared Negative Prompt accordion at its start.
NAG_OFF = {"negative_prompt": "", "nag_enabled": False, "nag_scale": 11.0, "nag_tau": 2.5,
           "nag_alpha": 0.25, "neg_method": "nag", "vsf_scale": 1.5}
#: buildI2vGeneratePayload.test.ts' ENABLED_NAG.
ENABLED_NAG = {"negative_prompt": "blurry, low quality, distorted, watermark, text",
               "nag_enabled": True, "nag_scale": 11.0, "nag_tau": 2.5, "nag_alpha": 0.25,
               "neg_method": "nag", "vsf_scale": 1.5}
KF_OFF = (False, None, 0, 0.8)
PROMPT = "a cat riding a skateboard"
#: buildI2vGeneratePayload.test.ts' KEYFRAME: the part the batch adds.
KEYFRAME = {"image_id": "img-1", "frame_idx": 0, "strength": 0.8}


def _values(*, prompt=PROMPT, gen=None, keyframes=(), nag=None, settings=None,
            scope=LTX_SCOPE, img_dir="", out_dir="", config=CONFIG, lang="en") -> list:
    """The Start wiring's values, built from the name constants."""
    g = {**GEN, **(gen or {})}
    slots = list(keyframes) + [KF_OFF] * (KF_MAX_SLOTS - len(keyframes))
    n = {**NAG_OFF, **(nag or {})}
    s = {**SETTINGS, **(settings or {})}
    return ([prompt] + [g[k] for k in GENERATE_FIELDS]
            + [v for slot in slots for v in slot]
            + [n[k] for k in NAG_FIELDS]
            + [scope, NO_WEIGHTS, lang, 0.01, 1]
            + [s[k] for k in GENERATION_SETTINGS_FIELDS]
            + [str(img_dir), str(out_dir), config])


def _form(**kw) -> dict:
    return read_batch_i2v_form(_values(**kw))


def _dir(path: Path, *names: str) -> Path:
    """A folder with ``names`` (``.png`` files are real PNGs, the rest bytes)."""
    path.mkdir(parents=True, exist_ok=True)
    for name in names:
        if name.endswith(".png"):
            _png(path / name)
        else:
            (path / name).write_bytes(b"\x00" * 16)
    return path


# --- a MockTransport backend ------------------------------------------------ #


class _Server:
    """Uploads answer ids numbered per store (``img-1``, ``vid-1``...); a
    generate send (``/generate`` or ``/generate/chain``, its path in
    ``paths``) is recorded and answered 202 (``busy`` 409s first, or
    ``generate_status`` every time); a job polls as ``status``; the video is
    bytes naming the job."""

    _PREFIX = {"image": "img", "video": "vid"}

    def __init__(self, *, busy=0, generate_status=202, status="completed", fail_always=(),
                 loras=("style-a", "Pixar_Toon"), on_poll=None):
        self.busy = busy
        self.generate_status = generate_status
        self.status = status
        self.fail_always = set(fail_always)
        self.loras = loras
        self.on_poll = on_poll
        self.uploads: list[tuple[str, str]] = []
        self.sends: list[dict] = []
        self.paths: list[str] = []
        self.deletes: list[str] = []
        self.lora_reads = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        for store, prefix in self._PREFIX.items():
            if path.endswith(f"/upload/{store}"):
                found = re.search(rb'filename="([^"]+)"', request.read())
                name = found.group(1).decode() if found else ""
                if name in self.fail_always:
                    return httpx.Response(500, json={"error": {"code": "BOOM"}})
                self.uploads.append((store, name))
                n = sum(1 for s, _n in self.uploads if s == store)
                return httpx.Response(200, json={f"{store}_id": f"{prefix}-{n}"})
        if path.endswith("/loras"):
            self.lora_reads += 1
            return httpx.Response(200, json={"loras": [{"name": n} for n in self.loras]})
        if path.endswith("/generate") or path.endswith("/generate/chain"):
            self.paths.append(path)
            self.sends.append(json.loads(request.read()))
            if self.busy > 0:
                self.busy -= 1
                return httpx.Response(409, json={"error": {"code": "JOB_BUSY"}})
            return httpx.Response(self.generate_status, json={"job_id": f"job-{len(self.sends)}"})
        found = re.search(r"/jobs/([^/]+)(/\w+)?$", path)
        if found:
            job_id, tail = found.group(1), found.group(2)
            if tail == "/video":
                return httpx.Response(200, content=f"video {job_id}".encode())
            if request.method == "DELETE":
                self.deletes.append(job_id)
                return httpx.Response(200, json={"cancel_requested": True})
            if self.on_poll is not None:
                self.on_poll(job_id)
            status = self.status(job_id) if callable(self.status) else self.status
            return httpx.Response(200, json={"status": status, "error": "the engine broke"})
        return httpx.Response(404, json={})

    def api(self) -> ApiClient:
        return ApiClient(_BASE, client=httpx.Client(transport=httpx.MockTransport(self.handler)))


def _start(server: _Server, *, runner=None, **kw):
    """Start with these values and run to the end (``sync=True``):
    ``(lines, rows)``."""
    fn = make_batch_i2v_start(server.api(), runner=runner or ImageBatchRunner(), sync=True)
    lines, rows, lang = fn(*_values(**kw))
    assert lang == kw.get("lang", "en")
    return lines, rows


# ------------------------------ 1. the row body against the panel and Gradio ---


def _named(start_inputs: list) -> dict:
    """The Start wiring's inputs by name (``"nag:<field>"`` / ``"s:<field>"``
    for the tail's Negative and Settings controls)."""
    n_head = 1 + len(GENERATE_FIELDS)
    named = dict(zip(("prompt", *GENERATE_FIELDS), start_inputs[:n_head]))
    tail = start_inputs[n_head + KEYFRAME_VALUES:n_head + KEYFRAME_VALUES + TAIL_LENGTH]
    named.update(zip((f"nag:{k}" for k in NAG_FIELDS), tail[:len(NAG_FIELDS)]))
    named.update(zip(("scope", "weights", "lang", "poll_interval", "poll_timeout"),
                     tail[len(NAG_FIELDS):len(NAG_FIELDS) + 5]))
    named.update(zip((f"s:{k}" for k in GENERATION_SETTINGS_FIELDS), tail[len(NAG_FIELDS) + 5:]))
    named.update(zip(BATCH_I2V_FIELDS, start_inputs[-1 - len(BATCH_I2V_FIELDS):-1]))
    return named


def _ui_bodies(tmp_path, **overrides) -> tuple[dict, dict, list]:
    """The Generate tab's single body (``dispatch``, the batch off) and the
    batch's body for one image, both read off the same controls of the built
    UI. ``overrides`` sets controls by :func:`_named`'s names."""
    demo = build_ui(_BASE, api_key=None)
    start_dep, dispatch_dep = _dep(demo, "ltx_batch_i2v_start"), _dep(demo, "dispatch")
    named = _named(list(start_dep.inputs))
    # Every control at the value the page opens with, then the overrides.
    values = {id(c): getattr(c, "value", None)
              for c in [*start_dep.inputs, *dispatch_dep.inputs]}
    chosen = {"prompt": PROMPT, "poll_interval": 0.01,
              "img_dir": str(_dir(tmp_path / "imgs", "a.png")), "out_dir": str(tmp_path / "out"),
              **GEN, **overrides}
    for name, value in chosen.items():
        values[id(named[name])] = value

    single = _Server(generate_status=409)
    demo.api._client = single.api()._client
    list(dispatch_dep.fn(*[values[id(c)] for c in dispatch_dep.inputs]))
    batch = _Server()
    fn = make_batch_i2v_start(batch.api(), runner=ImageBatchRunner(), sync=True)
    lines, rows, _lang = fn(*[values[id(c)] for c in start_dep.inputs])
    assert [r.stat for r in rows] == [STAT_DONE], (lines, [r.error for r in rows])
    (single_body,) = single.sends
    (row_body,) = batch.sends
    return single_body, row_body, batch.uploads


def _without_keyframes(body: dict) -> str:
    return json.dumps({k: v for k, v in body.items() if k != "conditioning_images"})


_LORA_PROMPT = "a cat <lora:Pixar_Toon:1.5> riding a skateboard"
#: buildI2vGeneratePayload.test.ts' LORAS, CROP and the NAG / sage keys.
_LORAS = {"loras": [{"name": "Pixar_Toon", "strength": 1.5}]}
_NAG_KEYS = {k: v for k, v in ENABLED_NAG.items()}
_CASES = {
    # buildI2vGeneratePayload.test.ts' byte-equality cases ("Single
    # （toGenerateRequest）とのバイト等価"), each with the row's keyframe:
    # (the controls, the keys the case puts in the body).
    "plain": ({}, {"prompt": PROMPT}),
    "nag_on": ({f"nag:{k}": v for k, v in ENABLED_NAG.items()}, _NAG_KEYS),
    "sdpa": ({"s:attention_backend": "sdpa"}, {"attention_backend": "sdpa"}),
    "lora_tag": ({"prompt": _LORA_PROMPT}, {"prompt": "a cat riding a skateboard", **_LORAS}),
    "crop_on": ({"crop_enabled": True, "crop_w": 640, "crop_h": 384},
                {"crop_output": {"width": 640, "height": 384}}),
    "everything": ({"prompt": _LORA_PROMPT, "s:attention_backend": "sdpa",
                    **{f"nag:{k}": v for k, v in ENABLED_NAG.items()}},
                   {**_LORAS, **_NAG_KEYS, "attention_backend": "sdpa"}),
    "dynamic_prompts_on": ({"prompt": _LORA_PROMPT, "s:dynamic_prompts_enabled": True,
                            "s:dynamic_prompts_link_seed": True,
                            "s:dynamic_prompts_write_template": False},
                           {"dynamic_prompts_enabled": True, "dynamic_prompts_link_seed": True,
                            "dynamic_prompts_write_template": False}),
}


@pytest.mark.parametrize("case", list(_CASES))
def test_1_the_row_body_is_the_generate_tabs_body_with_the_panels_keyframe(tmp_path, case):
    controls, keys = _CASES[case]
    single, row, uploads = _ui_bodies(tmp_path, **controls)
    assert {k: row[k] for k in keys} == keys
    # The part the batch adds: the panel's KEYFRAME, at the place the Generate
    # tab's own body keeps its keyframes.
    assert single["conditioning_images"] == []
    assert row["conditioning_images"] == [KEYFRAME]
    assert list(row) == list(single)
    # The rest: the Generate tab's single body, byte for byte.
    assert _without_keyframes(row) == _without_keyframes(single)
    assert uploads == [("image", "a.png")]


def test_1_on_minimax_h3_the_row_image_rides_without_a_strength(tmp_path):
    """buildI2vGeneratePayload.test.ts §1-126: on MiniMax H3 the body is
    Create's own (its sampling values) and the keyframe has no strength
    (``omitImageStrength``), as on the batch A2V's rows there."""
    single, row, _uploads = _ui_bodies(tmp_path, scope=H3_SCOPE, num_frames=124,
                                       steps=20)
    assert row["conditioning_images"] == [{"image_id": "img-1", "frame_idx": 0}]
    assert [row[k] for k in ("num_inference_steps", "shift_video", "shift_audio")] == [
        20, 12.0, 3.0]
    assert list(row) == list(single)
    assert _without_keyframes(row) == _without_keyframes(single)


def test_1_the_body_arguments_are_every_generate_argument_but_the_four_per_send_ones():
    """A keyword ``build_generate_payload`` gains must be handed over here
    too, or say why not."""
    kwargs = generate_body_kwargs(_form(), prompt=PROMPT, loras=[])
    params = set(inspect.signature(build_generate_payload).parameters)
    assert params - set(kwargs) == {"conditioning_images", "reference_video_id",
                                    "references", "source_audio"}
    assert set(kwargs) <= params


# ------------------------------------------------- 2. the row image's strength ---


def test_2_the_strength_is_the_leading_keyframes_else_0_8():
    """BATCH_A2V_I2V_MODE §2.5 (useBatchForm.ts: the lowest frame position's
    card; batch.row_image_strength)."""
    assert row_image_strength_for(_form()) == 0.8
    keyframes = [(True, "a9.png", 9, 0.5), (True, "k3.png", 3, 0.3),
                 (False, "off.png", 0, 0.1), (True, None, 0, 0.2)]
    assert shared_keyframes(keyframes) == [("a9.png", 9, 0.5), ("k3.png", 3, 0.3)]
    assert row_image_strength_for(_form(keyframes=keyframes)) == 0.3
    # MiniMax H3 takes no keyframe strength.
    assert row_image_strength_for(_form(keyframes=keyframes, scope=H3_SCOPE)) is None


def test_2_the_keyframe_images_are_neither_uploaded_nor_sent(tmp_path):
    imgs = _dir(tmp_path / "imgs", "a.png")
    keyframes = [(True, str(_dir(tmp_path / "kf", "k.png") / "k.png"), 4, 0.35)]
    server = _Server()
    _lines, rows = _start(server, keyframes=keyframes, img_dir=imgs, out_dir=tmp_path / "o")
    assert rows[0].stat == STAT_DONE
    assert server.uploads == [("image", "a.png")]
    assert server.sends[0]["conditioning_images"] == [
        {"image_id": "img-1", "frame_idx": 0, "strength": 0.35}]


def test_2_the_row_body_builder():
    job = I2vBatchJob(body=generate_body_kwargs(_form(), prompt=PROMPT, loras=[]),
                      strength=None, reference_video=None, out_dir="o",
                      poll_interval=1.0, poll_timeout_s=60.0)
    body = build_i2v_row_payload(job, "img-7")
    assert body["conditioning_images"] == [{"image_id": "img-7", "frame_idx": 0}]
    assert "reference_video_id" not in body


# ------------------------------------------------------------------ 3. the scan ---


def test_3_the_images_directly_in_the_folder_in_the_panels_name_order(tmp_path):
    """manifestMerge.ts' scanImagesToBatchRows: the served extensions (any
    case), natural name order, no subfolder."""
    folder = _dir(tmp_path / "imgs", "img10.png", "img2.PNG", "b.jpg", "a.webp", "c.gif",
                  "notes.txt", "img1.png.tmp")
    _dir(folder / "sub", "inner.png")
    rows = scan_images(folder, CONFIG)
    assert [r.name for r in rows] == ["a.webp", "b.jpg", "img2.PNG", "img10.png"]
    assert [r.queue for r in rows] == [1, 2, 3, 4]
    assert rows[0].path == str(folder / "a.webp") and rows[0].stat == STAT_WAITING
    # Only what /config lists...
    assert [r.name for r in scan_images(folder, {"upload": {
        "allowed_image_extensions": [".gif"]}})] == ["c.gif"]
    # ...else the server's default list.
    assert [r.name for r in scan_images(folder, None)] == [r.name for r in rows]


def test_3_a_blank_or_missing_folder_has_no_rows(tmp_path):
    assert scan_images("", CONFIG) == []
    assert scan_images(tmp_path / "nowhere", CONFIG) == []


def test_3_the_scan_lines(tmp_path):
    folder = _dir(tmp_path / "imgs", "a.png", "b.png")
    rows = scan_images(folder, CONFIG)
    assert scan_lines(rows, str(folder), "", CONFIG) == [
        EN["bi2v_msg_scanned"].format(n=2),
        EN["h3b_msg_out_dir_auto"].format(path=f"`{folder}_i2v_out`")]
    assert scan_lines(rows, str(folder), " D:\\out ", CONFIG, "ja") == [
        JA["bi2v_msg_scanned"].format(n=2), JA["h3b_msg_out_dir"].format(path="`D:\\out`")]
    assert scan_lines([], "", "", CONFIG) == [
        EN["bi2v_msg_scanned"].format(n=0),
        EN["bi2v_msg_no_images"].format(exts=".png, .jpg, .jpeg, .webp")]


# ------------------------------------------------- 4. output names and folder ---


def test_4_the_output_folder():
    """useBatchForm.ts' deriveOutDir: the image folder's ``_i2v_out``
    sibling."""
    assert derive_out_dir("D:\\imgs\\") == "D:\\imgs_i2v_out"
    assert derive_out_dir("D:/imgs") == "D:/imgs_i2v_out"
    assert resolve_out_dir("", " D:\\imgs ") == ("D:\\imgs_i2v_out", True)
    assert resolve_out_dir(" D:\\o ", "D:\\imgs") == ("D:\\o", False)
    assert resolve_out_dir("", "") == (None, True)
    # Another image batch names its own sibling.
    assert resolve_out_dir("", "D:\\imgs", "_x_out") == ("D:\\imgs_x_out", True)


def test_4_each_image_is_saved_under_its_name_and_a_taken_name_gets_2(tmp_path):
    imgs = _dir(tmp_path / "imgs", "a.png", "b.jpg")
    _dir(tmp_path / "imgs_i2v_out", "a.mp4")
    server = _Server()
    lines, rows = _start(server, img_dir=imgs)
    assert [r.stat for r in rows] == [STAT_DONE, STAT_DONE]
    assert server.paths == ["/api/v1/generate"] * 2
    assert [r.output for r in rows] == ["a_2.mp4", "b.mp4"]
    out = tmp_path / "imgs_i2v_out"
    assert (out / "a_2.mp4").read_bytes() == b"video job-1"
    assert (out / "b.mp4").read_bytes() == b"video job-2"
    assert lines == [EN["bi2v_msg_scanned"].format(n=2),
                     EN["h3b_msg_out_dir_auto"].format(path=f"`{out}`"),
                     EN["batch_msg_started"].format(n=2)]


# ---------------------------------------------------- 5. Start's refusals ---


_REFUSALS = {
    "empty_prompt": ({"prompt": "   "}, "msg_prompt_required"),
    "negative_on_without_text": ({"nag": {"nag_enabled": True, "negative_prompt": " "}},
                                 "nag_msg_negative_required"),
    "size_off_the_grid": ({"gen": {"width": 500}}, None),
    "frames_off_the_grid": ({"gen": {"num_frames": 50}}, None),
    "adapter_without_reference_video": ({"gen": {"adapter": "ic-lora-depth"}},
                                        "msg_ref_video_required"),
    "unknown_lora_tag": ({"prompt": "a cat <lora:nope:1.0>"}, None),
    "nothing_but_tags": ({"prompt": "<lora:style-a:1.0>"}, "msg_prompt_required"),
}


@pytest.mark.parametrize("case", list(_REFUSALS))
def test_5_the_refusals_upload_and_send_nothing(tmp_path, case):
    kw, key = _REFUSALS[case]
    imgs = _dir(tmp_path / "imgs", "a.png")
    server = _Server()
    lines, rows = _start(server, img_dir=imgs, **kw)
    assert rows is None and len(lines) == 1
    if key is not None:
        assert lines == [EN[key]]
    assert server.uploads == [] and server.sends == []
    assert not (tmp_path / "imgs_i2v_out").exists()


def test_5_the_size_and_the_frames_are_judged_on_the_loaded_base_models_rule(tmp_path):
    imgs = _dir(tmp_path / "imgs", "a.png")
    lines, _rows = _start(_Server(), img_dir=imgs, gen={"width": 500})
    assert lines == [EN["msg_bad_dimension_rule"].format(m=64)]
    lines, _rows = _start(_Server(), img_dir=imgs, scope=H3_SCOPE, gen={"num_frames": 121})
    assert "17n+5" in lines[0]
    # 121 is on LTX's grid, 124 on MiniMax H3's.
    for scope, frames in ((LTX_SCOPE, 121), (H3_SCOPE, 124)):
        _lines, rows = _start(_Server(), img_dir=imgs, out_dir=tmp_path / str(frames),
                              scope=scope, gen={"num_frames": frames})
        assert rows[0].stat == STAT_DONE


def test_5_an_unknown_tag_reads_the_lora_list_once_and_says_which(tmp_path):
    imgs = _dir(tmp_path / "imgs", "a.png")
    server = _Server()
    lines, rows = _start(server, img_dir=imgs, prompt="a cat <lora:nope:1.0>")
    assert rows is None and server.lora_reads == 1 and "nope" in lines[0]


def test_5_a_folder_without_an_image_starts_nothing(tmp_path):
    imgs = _dir(tmp_path / "imgs", "notes.txt")
    server = _Server()
    lines, rows = _start(server, img_dir=imgs)
    assert rows == []
    assert lines[-1] == EN["bi2v_msg_no_images"].format(exts=".png, .jpg, .jpeg, .webp")
    assert server.uploads == [] and server.sends == []


def test_5_a_second_start_while_running_is_refused(tmp_path):
    runner = ImageBatchRunner()
    runner._state = "running"
    server = _Server()
    lines, rows = _start(server, runner=runner, img_dir=_dir(tmp_path / "imgs", "a.png"))
    assert rows is None and lines == [EN["batch_msg_already_running"]]
    assert server.uploads == [] and server.lora_reads == 0


# ------------------------------------------------------------ 6. the run ---


def test_6_three_409s_fail_the_row_and_two_are_retried(tmp_path, monkeypatch):
    """batchRunner.ts / batch.py: 409 (JOB_BUSY) is sent again up to 3 times."""
    monkeypatch.setattr(batch_module, "_JOB_BUSY_BACKOFF_S", 0.0)
    imgs = _dir(tmp_path / "imgs", "a.png")
    server = _Server(busy=3)
    _lines, rows = _start(server, img_dir=imgs)
    assert len(server.sends) == 3
    assert (rows[0].stat, rows[0].error) == (STAT_FAILED, "server busy (409) after retries")
    server = _Server(busy=2)
    _lines, rows = _start(server, img_dir=imgs)
    assert len(server.sends) == 3 and rows[0].stat == STAT_DONE


def test_6_an_upload_failure_and_a_failed_job_fail_only_their_row(tmp_path):
    imgs = _dir(tmp_path / "imgs", "a.png", "b.png", "c.png")
    # Row 1 sends nothing, so row 2's job is job-1.
    server = _Server(fail_always={"a.png"},
                     status=lambda job_id: "failed" if job_id == "job-1" else "completed")
    _lines, rows = _start(server, img_dir=imgs)
    assert [r.stat for r in rows] == [STAT_FAILED, STAT_FAILED, STAT_DONE]
    assert "500" in rows[0].error
    assert rows[1].error == "the engine broke"
    assert len(server.sends) == 2


def test_6_stop_sends_no_further_row(tmp_path):
    """The batch A2V's stop (``BatchRunner.request_stop``): no further row,
    the job in flight cancelled; a cancelled job goes back to Waiting."""
    imgs = _dir(tmp_path / "imgs", "a.png", "b.png")
    runner = ImageBatchRunner()
    server = _Server(status="cancelled", on_poll=lambda _job: runner.request_stop())
    _lines, rows = _start(server, runner=runner, img_dir=imgs)
    assert [r.stat for r in rows] == [STAT_WAITING, STAT_WAITING]
    assert len(server.sends) == 1 and server.deletes == ["job-1"]
    assert runner.state == "idle"


def test_6_the_control_adapter_and_its_video_ride_every_row_uploaded_once(tmp_path):
    imgs = _dir(tmp_path / "imgs", "a.png", "b.png")
    ref = _dir(tmp_path / "ref", "ref.mp4") / "ref.mp4"
    server = _Server()
    _lines, rows = _start(server, img_dir=imgs, gen={
        "adapter": "ic-lora-depth", "adapter_strength": 0.7, "ref_video": str(ref),
        "control_adherence": 0.5}, prompt="a cat <lora:style-a:0.6>")
    assert [r.stat for r in rows] == [STAT_DONE, STAT_DONE]
    assert server.uploads == [("image", "a.png"), ("video", "ref.mp4"), ("image", "b.png")]
    assert server.lora_reads == 1
    for n, body in enumerate(server.sends, start=1):
        assert body["reference_video_id"] == "vid-1"
        assert body["loras"] == [{"name": "ic-lora-depth", "strength": 0.7},
                                 {"name": "style-a", "strength": 0.6}]
        assert body["conditioning_attention_strength"] == 0.5
        assert body["conditioning_images"] == [
            {"image_id": f"img-{n}", "frame_idx": 0, "strength": 0.8}]


def test_6_every_row_takes_the_values_frozen_at_start(tmp_path):
    imgs = _dir(tmp_path / "imgs", "a.png", "b.png")
    server = _Server()
    _start(server, img_dir=imgs, gen={"seed": 7, "width": 640, "height": 384})
    first, second = server.sends
    assert {k: v for k, v in first.items() if k != "conditioning_images"} == {
        k: v for k, v in second.items() if k != "conditioning_images"}
    assert (first["seed"], first["width"], first["height"]) == (7, 640, 384)


# ------------------------------------------- 7. two rows on the mock app ---


def _scope(client, base_id: str) -> dict:
    listing = client.get("/api/v1/models").json()
    entry = next(b for b in listing["base_models"] if b["id"] == base_id)
    return {"engine_family": entry["engine_family"],
            "constraints": normalize_constraints(entry["constraints"])}


@pytest.mark.parametrize("base_model, frames, strength", [
    ("LTX23", 9, 0.8), ("LTX25", 9, 0.8), ("MiniMaxH3", 22, None)])
def test_7_two_images_run_to_the_end(three_family_client, tmp_path, base_model, frames,
                                     strength):
    if base_model != "LTX23":
        _activate(three_family_client, base_model)
    imgs = _dir(tmp_path / "imgs", "b.png", "a.png")
    out = tmp_path / "out"
    config = three_family_client.get("/api/v1/config").json()
    api = ApiClient(_BASE, client=three_family_client)
    fn = make_batch_i2v_start(api, runner=ImageBatchRunner(), sync=True)
    lines, rows, _lang = fn(*_values(
        prompt="a cat", gen={"width": 512, "height": 320, "num_frames": frames,
                             "frame_rate": 24},
        scope=_scope(three_family_client, base_model), img_dir=imgs, out_dir=out,
        config=config))
    assert [r.stat for r in rows] == [STAT_DONE, STAT_DONE], [r.error for r in rows]
    assert lines[-1] == EN["batch_msg_started"].format(n=2)
    assert sorted(p.name for p in out.iterdir()) == ["a.mp4", "b.mp4"]

    server_out = three_family_client.app_context.config.output_dir
    requests = [json.loads(p.read_text(encoding="utf-8"))["request"]
                for p in server_out.glob("*/metadata.json")]
    assert len(requests) == 2
    for request in requests:
        (keyframe,) = request["conditioning_images"]
        assert keyframe["frame_idx"] == 0 and keyframe["image_id"]
        assert keyframe.get("strength") == strength
        assert request["num_frames"] == frames and not request.get("source_audio")
    assert len({r["conditioning_images"][0]["image_id"] for r in requests}) == 2


# ------------------------------------------------ 8. the screen's structure ---


def test_8_the_accordion_sits_under_the_batch_a2v_one_and_shows_on_every_base_model():
    demo = build_ui(_BASE, api_key=None)
    b = demo.ltx_batch_i2v
    (gen_tab,) = [t for t in demo.blocks.values()
                  if isinstance(t, gr.Tab) and t.label == EN["tab_gen"]]
    accordions = [c for c in _components_under(gen_tab) if isinstance(c, gr.Accordion)]
    i = accordions.index(b.accordion)
    assert accordions[i - 1].label == EN["batch_accordion"]
    assert b.accordion.visible is not False and b.accordion.open is False
    # No wiring shows or hides it (MiniMax H3 runs it too): only the language
    # switch writes it, its label.
    assert [getattr(d.fn, "__name__", "") for d in demo.fns.values()
            if b.accordion in list(d.outputs)] == ["switch_language"]
    assert b.timer.active is False
    assert b.result_table.interactive is False
    assert b.result_table.column_count == (4, "fixed")
    assert list(b.fields) == list(BATCH_I2V_FIELDS)


def test_8_the_start_wiring_reads_the_generate_tabs_controls_and_the_shared_tail():
    demo = build_ui(_BASE, api_key=None)
    b = demo.ltx_batch_i2v
    start = _dep(demo, "ltx_batch_i2v_start")
    ins = list(start.inputs)
    n_head = 1 + len(GENERATE_FIELDS)
    assert len(ins) == n_head + KEYFRAME_VALUES + TAIL_LENGTH + len(BATCH_I2V_FIELDS) + 1 == 90
    dispatch = list(_dep(demo, "dispatch").inputs)
    # The prompt and the Generate tab's controls are dispatch()'s, the keyframe
    # slots its trailing run in order; each control is the Generate tab's.
    assert all(any(c is d for d in dispatch) for c in ins[:n_head])
    assert ins[n_head:n_head + KEYFRAME_VALUES] == dispatch[-KEYFRAME_VALUES:]
    (gen_tab,) = [t for t in demo.blocks.values()
                  if isinstance(t, gr.Tab) and t.label == EN["tab_gen"]]
    under = {id(c) for c in _components_under(gen_tab)}
    named = _named(ins)
    labels = {"width": "lbl_width", "height": "lbl_height", "crop_enabled": "chk_crop",
              "crop_w": "lbl_crop_w", "crop_h": "lbl_crop_h", "num_frames": "lbl_frames",
              "frame_rate": "lbl_fps", "seed": "lbl_seed", "steps": "lbl_steps",
              "shift_video": "lbl_shift_video", "shift_audio": "lbl_shift_audio",
              "adapter": "lbl_adapter", "adapter_strength": "lbl_adapter_strength",
              "control_adherence": "lbl_control_adherence",
              "reference_strength": "lbl_reference_strength", "ref_video": "lbl_ref_video"}
    for name in GENERATE_FIELDS:
        assert named[name].label == EN[labels[name]], name
        assert id(named[name]) in under, name
    # The tail every GenerationShared wiring takes (LTX's Edit tab's, the same objects).
    tail = ins[n_head + KEYFRAME_VALUES:n_head + KEYFRAME_VALUES + TAIL_LENGTH]
    assert tail == list(_dep(demo, "ltx_edit_retake_generate").inputs)[-TAIL_LENGTH:]
    assert ins[-3:-1] == b.own_inputs() and isinstance(ins[-1], gr.State)
    assert list(start.outputs) == [b.status_md, b.summary_md, b.result_table, b.rows_state,
                                   b.timer]


def test_8_dispatch_and_the_batch_a2v_are_left_as_they_were():
    demo = build_ui(_BASE, api_key=None)
    b = demo.ltx_batch_i2v
    dispatch = list(_dep(demo, "dispatch").inputs)
    # 62 values and the keyframe slots (tests/test_gradio_dynamic_prompts.py's
    # _dispatch_args), none of them the batch's.
    assert len(dispatch) == 62 + KEYFRAME_VALUES
    own = {id(c) for c in [*b.own_inputs(), b.rows_state]}
    assert not own & {id(c) for c in dispatch}


def test_8_the_other_wirings():
    demo = build_ui(_BASE, api_key=None)
    b = demo.ltx_batch_i2v
    start = list(_dep(demo, "ltx_batch_i2v_start").inputs)
    scan = _dep(demo, "ltx_batch_i2v_scan")
    assert list(scan.inputs)[:3] == [*b.own_inputs(), start[-1]]
    assert list(scan.inputs)[-1] is _lang_state(demo)
    assert list(scan.outputs) == [b.status_md, b.summary_md, b.result_table, b.rows_state]
    stop = _dep(demo, "ltx_batch_i2v_stop")
    assert stop.targets == [(b.stop_btn._id, "click")] and list(stop.outputs) == []
    tick = _dep(demo, "ltx_batch_i2v_tick")
    assert tick.targets == [(b.timer._id, "tick")]
    assert list(tick.outputs) == [b.summary_md, b.result_table, b.rows_state, b.timer]
    on_lang = _dep(demo, "ltx_batch_i2v_on_lang")
    assert on_lang.show_progress == "hidden"
    assert list(on_lang.outputs) == [b.summary_md, b.result_table]
    # No page load is added (ui.py's four, VERIFICATION_LOG §35).
    assert sum(1 for d in demo.fns.values() if any(t[1] == "load" for t in d.targets)) == 4
    # The batch's wirings write only the batch's own outputs.
    own = {id(c) for c in (b.status_md, b.summary_md, b.result_table, b.rows_state, b.timer)}
    for name in ("ltx_batch_i2v_scan", "ltx_batch_i2v_start", "ltx_batch_i2v_tick",
                 "ltx_batch_i2v_on_lang"):
        assert {id(c) for c in _dep(demo, name).outputs} <= own, name


def test_8_scan_previews_the_rows_and_the_timer_stops_on_an_idle_runner(tmp_path):
    imgs = _dir(tmp_path / "imgs", "b.png", "a.png")
    demo = build_ui(_BASE, api_key=None)
    status, summary, table, rows = demo.ltx_batch_i2v.fns["scan"](str(imgs), "", CONFIG, "en")
    assert status["value"] == "\n\n".join([
        EN["bi2v_msg_scanned"].format(n=2),
        EN["h3b_msg_out_dir_auto"].format(path=f"`{imgs}_i2v_out`")])
    assert summary["value"] == EN["batch_msg_summary"].format(done=0, failed=0, skip=0,
                                                              waiting=2)
    assert table["value"] == [[1, "a.png", "⚪ Waiting", ""], [2, "b.png", "⚪ Waiting", ""]]
    assert [r.name for r in rows] == ["a.png", "b.png"]
    assert get_i2v_runner().state == "idle"
    *_ignored, timer = demo.ltx_batch_i2v.fns["tick"]("en")
    assert timer == {"__type__": "update", "active": False}


# ------------------------------------------------------------ 9. language ---


_NEW_KEYS = ("bi2v_accordion", "bi2v_note", "bi2v_lbl_img_dir", "bi2v_info_out_dir",
             "bi2v_btn_scan", "bi2v_msg_scanned", "bi2v_msg_no_images")


def test_9_the_language_switch_keeps_its_arity_and_the_new_keys_exist():
    demo = build_ui(_BASE, api_key=None)
    updates = demo.switch_language("ja", {}, None)
    assert len(updates) == len(demo.label_registry) + 2 == len(demo.lang_switch_outputs)
    for key in _NEW_KEYS:
        assert EN.get(key) and JA.get(key), key
    idx = next(i for i, (comp, _key, _attr) in enumerate(demo.label_registry)
               if comp is demo.ltx_batch_i2v.accordion)
    assert updates[idx]["label"] == JA["bi2v_accordion"] == "バッチi2v（画像1枚につき1本）"
    # Gradio renders ``info`` as Markdown: no angle brackets that would go as a tag.
    for lang in (EN, JA):
        assert "<" not in lang["bi2v_info_out_dir"] and ">" not in lang["bi2v_info_out_dir"]


def test_9_the_table_and_the_count_line_follow_the_language():
    demo = build_ui(_BASE, api_key=None)
    rows = [ImageRow(queue=1, name="a.png", path="D:\\i\\a.png", stat=STAT_DONE,
                     output="a.mp4"),
            ImageRow(queue=2, name="b.png", path="D:\\i\\b.png", stat=STAT_FAILED,
                     error="generate 422: x")]
    summary, table = demo.ltx_batch_i2v.fns["on_lang"]("ja", rows)
    assert table["headers"] == result_headers("ja") == ["#", "ファイル名", "状態", "出力／エラー"]
    assert table["value"] == image_rows_to_table(rows, "ja") == [
        [1, "a.png", "✅ 完了", "a.mp4"], [2, "b.png", "❌ 失敗", "generate 422: x"]]
    assert summary["value"] == JA["batch_msg_summary"].format(done=1, failed=1, skip=0,
                                                              waiting=0)
