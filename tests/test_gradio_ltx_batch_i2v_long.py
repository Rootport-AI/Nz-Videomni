"""Gradio's LTX catch-up (台帳 1-316 の A), stage 6b: the LTX Clip Chain tab's
Batch i2v-long (one chain per image).

``gradio_ui/ltx_batch_i2v.py`` runs one ``POST /generate/chain`` per image of
the folder on a thread (the scan, the rows and the runner of stage 6a);
``gradio_ui/ltx_batch_i2v_ui.py`` places and wires the accordion under the
Clip Chain tab's two columns. A row's body is the tab's body
(``ltx_chain.build_ltx_chain_payload``) with the row's image as clip 0's only
keyframe.

The row bodies are pinned the way the plan's §9 ⑩ asks: the part the batch
replaces (clip 0's keyframe) equals the operation panel's expectation
(``webui/src/modes/batch-i2v-long/buildI2vLongPayload.test.ts``), and the rest
equals the tab's own body for the same controls, read through the built UI's
two wirings (``chain_dispatch`` and this Start). MockTransport for the runner;
``three_family_client`` (the mock backend's real routes) for two rows run to
the end on LTX 2.3 and LTX 2.5. Every run here is ``sync=True``. No GPU. The
panel's tests named here are as of b485f614, before their cleanup of 2026-12-22.
"""

from __future__ import annotations

import json

import gradio as gr
import pytest

import gradio_ui.batch as batch_module
import gradio_ui.ltx_batch_i2v as i2v_module
from gradio_ui import build_ui
from gradio_ui.adapters import ADAPTER_NONE
from gradio_ui.api_client import ApiClient
from gradio_ui.generation_shared import GENERATION_SETTINGS_FIELDS, NAG_FIELDS, TAIL_LENGTH
from gradio_ui.handlers import MODE_A2V, MODE_NONE, MODE_V2V
from gradio_ui.i18n import LABELS
from gradio_ui.ltx_batch_i2v import (
    BATCH_I2V_FIELDS,
    CHAIN_SLOT_VALUES,
    CHAIN_TAB_FIELDS,
    I2vLongBatchJob,
    ImageBatchRunner,
    build_i2v_long_row_payload,
    get_i2v_long_runner,
    get_i2v_runner,
    i2v_long_material_error,
    make_batch_i2v_long_start,
    read_batch_i2v_long_form,
)
from gradio_ui.ltx_chain import CHAIN_EXTRA_DEFAULTS
from gradio_ui.manifest import STAT_DONE, STAT_FAILED, STAT_WAITING
from gradio_ui.presets import CHAIN_MAX_CLIPS
from test_engine_h3_adapter import _activate
from test_gradio_h3_chain import (
    LTX_SCOPE,
    NO_WEIGHTS,
    SETTINGS,
    _components_under,
    _dep,
    _lang_state,
)
from test_gradio_ltx_batch_i2v import CONFIG, ENABLED_NAG, NAG_OFF, _dir, _Server

_BASE = "http://testserver"
EN, JA = LABELS["en"], LABELS["ja"]
PROMPT = "a cat"

#: buildI2vLongPayload.test.ts' fixture values (768x512 at 24 fps, seed 42,
#: overlap 3 / 0.5, chunked upsample on) and the tab's other controls at
#: their start.
TAB = {"width": 768, "height": 512, "crop_enabled": False, "crop_w": 0, "crop_h": 0,
       "frame_rate": 24, "seed": 42, "overlap_frames": 3, "overlap_strength": 0.5,
       "mode": MODE_NONE, "src_video": None, "context_frames": 73, "chunked_upsample": True,
       "stage2_window": "standard"}
CLIP_OFF = {"enabled": False, "prompt": "", "frames": 121}
#: buildRowPayload's image: frame 0, strength 1.0.
ROW_IMAGE = {"image_id": "img-1", "frame_idx": 0, "strength": 1.0}


def _values(*, prompt=PROMPT, tab=None, clips=({}, {}), extras=None, nag=None, settings=None,
            img_dir="", out_dir="", config=CONFIG, lang="en") -> list:
    """The Start wiring's values, built from the name constants. ``clips``
    lists the used slots from slot 1 (each Use on); the rest are off."""
    t = {**TAB, **(tab or {})}
    used = [{**CLIP_OFF, "enabled": True, **c} for c in clips]
    every = used + [dict(CLIP_OFF) for _ in range(CHAIN_MAX_CLIPS - len(used))]
    flat = [c[k] for c in every for k in ("enabled", "prompt", "frames")]
    x = {**CHAIN_EXTRA_DEFAULTS, **(extras or {})}
    n = {**NAG_OFF, **(nag or {})}
    s = {**SETTINGS, **(settings or {})}
    return ([prompt] + [t[k] for k in CHAIN_TAB_FIELDS] + flat
            + [x[k] for k in CHAIN_EXTRA_DEFAULTS]
            + [n[k] for k in NAG_FIELDS]
            + [LTX_SCOPE, NO_WEIGHTS, lang, 0.01, 1]
            + [s[k] for k in GENERATION_SETTINGS_FIELDS]
            + [str(img_dir), str(out_dir), config])


def _start(server: _Server, *, runner=None, **kw):
    """Start with these values and run to the end (``sync=True``):
    ``(lines, rows)``."""
    fn = make_batch_i2v_long_start(server.api(), runner=runner or ImageBatchRunner(),
                                   sync=True)
    lines, rows, lang = fn(*_values(**kw))
    assert lang == kw.get("lang", "en")
    return lines, rows


def _file(path, data: bytes = b"\x00" * 16) -> str:
    path.write_bytes(data)
    return str(path)


# --------------------------- 1. the row body against the panel and the tab ---


_SLOT_NAMES = [f"c{n}_{k}" for n in range(1, CHAIN_MAX_CLIPS + 1)
               for k in ("enabled", "prompt", "frames")]


def _named(start_inputs: list) -> dict:
    """The Start wiring's inputs by name (``"x:<name>"`` for the tab's
    CHAIN_EXTRA_DEFAULTS controls, ``"nag:<field>"`` / ``"s:<field>"`` for the
    tail's Negative and Settings controls)."""
    n_head = 1 + len(CHAIN_TAB_FIELDS)
    named = dict(zip(("prompt", *CHAIN_TAB_FIELDS), start_inputs[:n_head]))
    named.update(zip(_SLOT_NAMES, start_inputs[n_head:n_head + CHAIN_SLOT_VALUES]))
    rest = start_inputs[n_head + CHAIN_SLOT_VALUES:]
    n_extra = len(CHAIN_EXTRA_DEFAULTS)
    named.update(zip((f"x:{k}" for k in CHAIN_EXTRA_DEFAULTS), rest[:n_extra]))
    tail = rest[n_extra:n_extra + TAIL_LENGTH]
    named.update(zip((f"nag:{k}" for k in NAG_FIELDS), tail[:len(NAG_FIELDS)]))
    named.update(zip(("scope", "weights", "lang", "poll_interval", "poll_timeout"),
                     tail[len(NAG_FIELDS):len(NAG_FIELDS) + 5]))
    named.update(zip((f"s:{k}" for k in GENERATION_SETTINGS_FIELDS), tail[len(NAG_FIELDS) + 5:]))
    named.update(zip(BATCH_I2V_FIELDS, start_inputs[-1 - len(BATCH_I2V_FIELDS):-1]))
    return named


def _ui_bodies(tmp_path, **overrides) -> tuple[dict, dict, list, list]:
    """The Clip Chain tab's body (``chain_dispatch``) and the batch's body for
    one image, both read off the same controls of the built UI, and each
    side's uploads. ``overrides`` sets controls by :func:`_named`'s names, and
    the tab's first keyframe row by ``"ckf:<field>"``."""
    demo = build_ui(_BASE, api_key=None)
    start_dep, chain_dep = _dep(demo, "ltx_batch_i2v_long_start"), _dep(demo, "chain_dispatch")
    named = {**_named(list(start_dep.inputs)),
             **{f"ckf:{k}": c for k, c in demo.ltx_chain_keyframes.rows[0].items()}}
    # Every control at the value the page opens with, then the overrides.
    values = {id(c): getattr(c, "value", None) for c in [*start_dep.inputs, *chain_dep.inputs]}
    chosen = {"prompt": PROMPT, "poll_interval": 0.01,
              "img_dir": str(_dir(tmp_path / "imgs", "a.png")), "out_dir": str(tmp_path / "out"),
              **{k: v for k, v in TAB.items() if k in named}, **overrides}
    for name, value in chosen.items():
        values[id(named[name])] = value

    tab = _Server(generate_status=409)
    demo.api._client = tab.api()._client
    list(chain_dep.fn(*[values[id(c)] for c in chain_dep.inputs]))
    batch = _Server()
    fn = make_batch_i2v_long_start(batch.api(), runner=ImageBatchRunner(), sync=True)
    lines, rows, _lang = fn(*[values[id(c)] for c in start_dep.inputs])
    assert [r.stat for r in rows] == [STAT_DONE], (lines, [r.error for r in rows])
    (tab_body,) = tab.sends
    (row_body,) = batch.sends
    assert batch.paths == ["/api/v1/generate/chain"]
    return tab_body, row_body, tab.uploads, batch.uploads


def _without_clip0_keyframe(body: dict) -> str:
    clips = [dict(c) for c in body["clips"]]
    clips[0].pop("conditioning_images", None)
    return json.dumps({**body, "clips": clips})


_LORA_PROMPT = "a cat <lora:Pixar_Toon:1.5> riding a skateboard"
_LORAS = {"loras": [{"name": "Pixar_Toon", "strength": 1.5}]}
_NAG_KEYS = dict(ENABLED_NAG)
_CASES = {
    # buildI2vLongPayload.test.ts: everything but clip 0's image passes through
    # (the size, fps, seed, overlap, chunked upsample, NAG / VSF, the
    # acceleration, the crop, the LoRAs, the clips' own prompts and frames):
    # (the controls, the keys the case puts in the body).
    "plain": ({}, {"prompt": PROMPT, "width": 768, "height": 512, "seed": 42,
                   "overlap_frames": 3, "overlap_strength": 0.5, "chunked_upsample": True}),
    "nag_on": ({f"nag:{k}": v for k, v in ENABLED_NAG.items()}, _NAG_KEYS),
    "vsf": ({f"nag:{k}": v for k, v in {**ENABLED_NAG, "neg_method": "vsf"}.items()},
            {"neg_method": "vsf", "vsf_scale": 1.5}),
    "sdpa": ({"s:attention_backend": "sdpa"}, {"attention_backend": "sdpa"}),
    "lora_tag": ({"prompt": _LORA_PROMPT}, {"prompt": "a cat riding a skateboard", **_LORAS}),
    "crop_on": ({"crop_enabled": True, "crop_w": 704, "crop_h": 480},
                {"crop_output": {"width": 704, "height": 480}}),
    "three_clips_with_their_prompts": (
        {"c1_prompt": "opening", "c2_prompt": "clip 1 own prompt", "c3_enabled": True,
         "c3_frames": 97},
        {"clips": [{"num_frames": 121, "prompt": "opening", "conditioning_images": [ROW_IMAGE]},
                   {"num_frames": 121, "prompt": "clip 1 own prompt"},
                   {"num_frames": 97}]}),
    "seed_overlap_chunked_window": (
        {"seed": 7, "overlap_frames": 2, "overlap_strength": 0.3, "chunked_upsample": False,
         "stage2_window": "high_resolution"},
        {"seed": 7, "overlap_frames": 2, "overlap_strength": 0.3, "chunked_upsample": False,
         "stage2_window": "high_resolution"}),
    "dynamic_prompts_on": ({"prompt": _LORA_PROMPT, "s:dynamic_prompts_enabled": True,
                            "s:dynamic_prompts_link_seed": True,
                            "s:dynamic_prompts_write_template": False},
                           {"dynamic_prompts_enabled": True, "dynamic_prompts_link_seed": True,
                            "dynamic_prompts_write_template": False}),
}


@pytest.mark.parametrize("case", list(_CASES))
def test_1_the_row_body_is_the_tabs_body_with_the_panels_clip0_image(tmp_path, case):
    controls, keys = _CASES[case]
    tab, row, tab_uploads, uploads = _ui_bodies(tmp_path, **controls)
    assert {k: row[k] for k in keys} == keys
    # The part the batch replaces: clip 0's one keyframe, last in clip 0
    # (buildRowPayload: frame 0, strength 1.0; clips 1.. without one).
    assert "conditioning_images" not in tab["clips"][0]
    assert row["clips"][0]["conditioning_images"] == [ROW_IMAGE]
    assert list(row["clips"][0])[-1] == "conditioning_images"
    assert all("conditioning_images" not in c for c in row["clips"][1:])
    # The rest: the tab's body, byte for byte.
    assert list(row) == list(tab)
    assert _without_clip0_keyframe(row) == json.dumps(tab)
    assert tab_uploads == [] and uploads == [("image", "a.png")]


def test_1_the_tabs_start_image_is_neither_uploaded_nor_sent(tmp_path):
    """useBatchI2vLongForm's note startFrameIgnored: the row's image takes
    the place of the tab's image on Clip 1."""
    start = _file(tmp_path / "start.png")
    tab, row, tab_uploads, uploads = _ui_bodies(
        tmp_path, **{"ckf:image": start, "ckf:strength": 0.6})
    assert tab_uploads == [("image", "start.png")]
    assert tab["clips"][0]["conditioning_images"] == [
        {"image_id": "img-1", "frame_idx": 0, "strength": 0.6}]
    assert uploads == [("image", "a.png")]
    assert row["clips"][0]["conditioning_images"] == [ROW_IMAGE]
    assert _without_clip0_keyframe(row) == _without_clip0_keyframe(tab)


def test_1_the_row_builder_leaves_the_template_as_it_was():
    """buildRowPayload: copy on write, the same template for every row."""
    template = {"prompt": "a cat", "clips": [{"num_frames": 121}, {"num_frames": 121}],
                "seed": -1}
    first = build_i2v_long_row_payload(template, "img-1")
    second = build_i2v_long_row_payload(template, "img-2")
    assert template == {"prompt": "a cat", "clips": [{"num_frames": 121}, {"num_frames": 121}],
                        "seed": -1}
    assert first["clips"][0]["conditioning_images"][0]["image_id"] == "img-1"
    assert second["clips"][0]["conditioning_images"][0]["image_id"] == "img-2"
    assert first["clips"][1] is template["clips"][1]
    assert list(first) == list(template)
    job = I2vLongBatchJob(template=template, out_dir="o", poll_interval=1.0, poll_timeout_s=60.0)
    calls = []
    body, on_generate = job.request(i2v_module.ImageRow(queue=1, name="a.png", path="P\\a.png"),
                                    lambda kind, path: calls.append((kind, path)) or "img-5")
    assert calls == [("image", "P\\a.png")] and on_generate is False
    assert body["clips"][0]["conditioning_images"] == [
        {"image_id": "img-5", "frame_idx": 0, "strength": 1.0}]


def test_1_the_form_is_the_chain_handlers():
    """read_batch_i2v_long_form makes the form handlers.make_chain_handler
    makes: the slots as three-value tuples, no keyframe image, the extras by
    name, the Settings values coerced as chain_dispatch coerces them."""
    form = read_batch_i2v_long_form(_values(
        clips=[{"prompt": "p1"}, {"frames": 97}],
        extras={"end_source_strength": 0.4},
        settings={"spark_h3": 1, "keep_text_conditioning": 1, "dynamic_prompts_enabled": 1}))
    chain = form["chain"]
    assert chain["slots"][0] == (True, "p1", 121)
    assert chain["slots"][1] == (True, "", 97)
    assert chain["slots"][2] == (False, "", 121)
    assert len(chain["slots"]) == CHAIN_MAX_CLIPS and chain["keyframes"] == []
    assert chain["end_source_strength"] == 0.4 and chain["ref_adapter"] == ADAPTER_NONE
    assert chain["spark_h3"] is True and chain["keep_text_conditioning"] is True
    assert chain["dynamic_prompts_enabled"] is True
    assert chain["config"] == CONFIG and form["config"] == CONFIG
    assert chain["negative_prompt"] == NAG_OFF["negative_prompt"]
    assert form["img_dir"] == "" and form["lang"] == "en"


# ------------------------------------------------ 2. the tab's own material ---


_MATERIAL = {
    # useBatchI2vLongForm.ts' sourceVideoAttached / sourceAudioAttached /
    # referenceVideoAttached / endSourceAttached, judged on the controls that
    # put the material in the tab's body.
    "v2v_with_a_video": ({"tab": {"mode": MODE_V2V, "src_video": "v.mp4"}}, "bi2vl_msg_v2v"),
    "v2v_without_a_video": ({"tab": {"mode": MODE_V2V}}, "bi2vl_msg_v2v"),
    "a2v_with_an_audio": ({"tab": {"mode": MODE_A2V}, "extras": {"src_audio": "a.wav"}},
                          "bi2vl_msg_a2v"),
    "a2v_without_an_audio": ({"tab": {"mode": MODE_A2V}}, "bi2vl_msg_a2v"),
    "adapter_with_a_video": ({"extras": {"ref_adapter": "ic-lora-depth",
                                         "ref_video": "r.mp4"}}, "bi2vl_msg_reference"),
    "adapter_without_a_video": ({"extras": {"ref_adapter": "ic-lora-depth"}},
                                "bi2vl_msg_reference"),
    "end_source": ({"extras": {"end_source": "end.png"}}, "bi2vl_msg_end_source"),
}


@pytest.mark.parametrize("case", list(_MATERIAL))
def test_2_the_tabs_material_refuses_the_start_with_no_call(tmp_path, case):
    kw, key = _MATERIAL[case]
    imgs = _dir(tmp_path / "imgs", "a.png")
    server = _Server()
    lines, rows = _start(server, img_dir=imgs, **kw)
    assert rows is None and lines == [EN[key]]
    assert server.uploads == [] and server.sends == [] and server.lora_reads == 0


def test_2_files_the_tab_would_not_send_do_not_refuse_and_are_not_sent(tmp_path):
    """A source video with the mode on None, an audio with the mode on None,
    a reference video with the adapter on None: the tab's body carries none
    of them, so neither does a row's."""
    imgs = _dir(tmp_path / "imgs", "a.png")
    server = _Server()
    _lines, rows = _start(server, img_dir=imgs, tab={"src_video": _file(tmp_path / "v.mp4")},
                          extras={"src_audio": _file(tmp_path / "a.wav"),
                                  "ref_video": _file(tmp_path / "r.mp4")})
    assert [r.stat for r in rows] == [STAT_DONE]
    assert server.uploads == [("image", "a.png")]
    (body,) = server.sends
    for key in ("source_video", "source_audio", "reference_video_id", "end_source"):
        assert key not in body, key


def test_2_the_material_judgment_reads_the_ltx_chain_form():
    chain = read_batch_i2v_long_form(_values())["chain"]
    assert i2v_long_material_error(chain) is None
    assert i2v_long_material_error({**chain, "mode": MODE_V2V}, "ja") == JA["bi2vl_msg_v2v"]
    assert i2v_long_material_error({**chain, "ref_adapter": ""}) is None


# --------------------------------------------- 3. the tab's checks refuse ---


_TAB_CHECKS = {
    "one_clip": ({"clips": [{}]}, EN["msg_chain_clip_count"]),
    "empty_prompt": ({"prompt": "  "}, EN["msg_prompt_required"]),
    "negative_on_without_text": ({"nag": {"nag_enabled": True, "negative_prompt": ""}},
                                 EN["nag_msg_negative_required"]),
    "size_off_the_grid": ({"tab": {"width": 500}}, EN["msg_bad_dimension"]),
    "frames_off_the_grid": ({"clips": [{"frames": 120}, {}]},
                            EN["msg_chain_bad_frames"].format(n=1)),
    "nothing_but_tags": ({"prompt": "<lora:style-a:1.0>"}, EN["msg_prompt_required"]),
}


@pytest.mark.parametrize("case", list(_TAB_CHECKS))
def test_3_the_tabs_checks_refuse_the_start_with_no_upload_or_send(tmp_path, case):
    kw, message = _TAB_CHECKS[case]
    imgs = _dir(tmp_path / "imgs", "a.png")
    server = _Server()
    lines, rows = _start(server, img_dir=imgs, **kw)
    assert rows is None and lines == [message]
    assert server.uploads == [] and server.sends == []


def test_3_the_chain_total_check_runs_on_the_plans_geometry(tmp_path, monkeypatch):
    seen = []

    def refuse(clip_frames, fps, overlap_frames, lang, **kw):
        seen.append((clip_frames, fps, overlap_frames, lang, kw))
        return "too long"

    monkeypatch.setattr(i2v_module, "check_chain_total", refuse)
    imgs = _dir(tmp_path / "imgs", "a.png")
    server = _Server()
    lines, rows = _start(server, img_dir=imgs, clips=[{}, {"frames": 97}],
                         tab={"stage2_window": "w25"})
    assert rows is None and lines == ["too long"]
    assert seen == [([121, 97], 24.0, 3, "en", {"source_context_px": None,
                                                "stage2_window": "w25",
                                                "end_context_px": None})]
    assert server.uploads == [] and server.sends == []


def test_3_an_unknown_tag_reads_the_lora_list_once_and_says_which(tmp_path):
    imgs = _dir(tmp_path / "imgs", "a.png")
    server = _Server()
    lines, rows = _start(server, img_dir=imgs, prompt="a cat <lora:nope:1.0>")
    assert rows is None and server.lora_reads == 1 and "nope" in lines[0]
    assert server.uploads == [] and server.sends == []


def test_3_a_folder_without_an_image_and_a_running_batch_start_nothing(tmp_path):
    server = _Server()
    lines, rows = _start(server, img_dir=_dir(tmp_path / "imgs", "notes.txt"))
    assert rows == [] and lines[-1] == EN["bi2v_msg_no_images"].format(
        exts=".png, .jpg, .jpeg, .webp")
    runner = ImageBatchRunner()
    runner._state = "running"
    lines, rows = _start(server, runner=runner, img_dir=_dir(tmp_path / "i2", "a.png"))
    assert rows is None and lines == [EN["batch_msg_already_running"]]
    assert server.uploads == [] and server.sends == [] and server.lora_reads == 0


# ------------------------------------------------------------ 4. the run ---


def test_4_each_image_is_one_chain_saved_under_its_name(tmp_path):
    imgs = _dir(tmp_path / "imgs", "b.png", "a.png")
    _dir(tmp_path / "imgs_i2vlong_out", "a.mp4")
    server = _Server()
    lines, rows = _start(server, img_dir=imgs, prompt="a cat <lora:style-a:0.6>")
    assert [r.stat for r in rows] == [STAT_DONE, STAT_DONE]
    assert server.paths == ["/api/v1/generate/chain"] * 2
    assert server.uploads == [("image", "a.png"), ("image", "b.png")]
    assert server.lora_reads == 1
    first, second = server.sends
    assert first["clips"][0]["conditioning_images"] == [ROW_IMAGE]
    assert second["clips"][0]["conditioning_images"] == [{**ROW_IMAGE, "image_id": "img-2"}]
    assert _without_clip0_keyframe(first) == _without_clip0_keyframe(second)
    assert first["loras"] == [{"name": "style-a", "strength": 0.6}]
    out = tmp_path / "imgs_i2vlong_out"
    assert [r.output for r in rows] == ["a_2.mp4", "b.mp4"]
    assert (out / "a_2.mp4").read_bytes() == b"video job-1"
    assert lines == [EN["bi2v_msg_scanned"].format(n=2),
                     EN["h3b_msg_out_dir_auto"].format(path=f"`{out}`"),
                     EN["batch_msg_started"].format(n=2)]


def test_4_three_409s_fail_the_row_and_two_are_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(batch_module, "_JOB_BUSY_BACKOFF_S", 0.0)
    imgs = _dir(tmp_path / "imgs", "a.png")
    server = _Server(busy=3)
    _lines, rows = _start(server, img_dir=imgs)
    assert len(server.sends) == 3
    assert (rows[0].stat, rows[0].error) == (STAT_FAILED, "server busy (409) after retries")
    server = _Server(busy=2)
    _lines, rows = _start(server, img_dir=imgs)
    assert len(server.sends) == 3 and rows[0].stat == STAT_DONE


def test_4_stop_cancels_the_job_in_flight_and_sends_no_further_row(tmp_path):
    """The batch A2V's stop (the panel lets the row in flight finish: the
    known difference, as on MiniMax H3's Batch Chained)."""
    imgs = _dir(tmp_path / "imgs", "a.png", "b.png")
    runner = ImageBatchRunner()
    server = _Server(status="cancelled", on_poll=lambda _job: runner.request_stop())
    _lines, rows = _start(server, runner=runner, img_dir=imgs)
    assert [r.stat for r in rows] == [STAT_WAITING, STAT_WAITING]
    assert len(server.sends) == 1 and server.deletes == ["job-1"]


def test_4_the_two_batches_have_their_own_runners():
    assert get_i2v_long_runner() is get_i2v_long_runner()
    assert get_i2v_long_runner() is not get_i2v_runner()


# ------------------------------------------- 5. two rows on the mock app ---


@pytest.mark.parametrize("base_model", ["LTX23", "LTX25"])
def test_5_two_images_run_to_the_end_as_two_clip_chains(three_family_client, tmp_path,
                                                         base_model):
    if base_model != "LTX23":
        _activate(three_family_client, base_model)
    imgs = _dir(tmp_path / "imgs", "b.png", "a.png")
    out = tmp_path / "out"
    config = three_family_client.get("/api/v1/config").json()
    api = ApiClient(_BASE, client=three_family_client)
    fn = make_batch_i2v_long_start(api, runner=ImageBatchRunner(), sync=True)
    lines, rows, _lang = fn(*_values(tab={"width": 384, "height": 256},
                                     clips=[{"frames": 49}, {"frames": 49}],
                                     img_dir=imgs, out_dir=out, config=config))
    assert [r.stat for r in rows] == [STAT_DONE, STAT_DONE], [r.error for r in rows]
    assert lines[-1] == EN["batch_msg_started"].format(n=2)
    assert sorted(p.name for p in out.iterdir()) == ["a.mp4", "b.mp4"]

    server_out = three_family_client.app_context.config.output_dir
    requests = [json.loads(p.read_text(encoding="utf-8"))["request"]
                for p in server_out.glob("*/metadata.json")]
    assert len(requests) == 2
    for request in requests:
        assert [c["num_frames"] for c in request["clips"]] == [49, 49]
        (keyframe,) = request["clips"][0]["conditioning_images"]
        assert (keyframe["frame_idx"], keyframe["strength"]) == (0, 1.0)
        assert not request["clips"][1].get("conditioning_images")
        for key in ("source_video", "source_audio", "reference_video_id", "end_source"):
            assert not request.get(key), key
    assert len({r["clips"][0]["conditioning_images"][0]["image_id"] for r in requests}) == 2


# ------------------------------------------------ 6. the screen's structure ---


def _chain_tab(demo):
    (tab,) = [b for b in demo.blocks.values()
              if isinstance(b, gr.Tab) and b.label == EN["tab_concat"]]
    return tab


def test_6_the_accordion_sits_under_the_chain_tabs_two_columns():
    demo = build_ui(_BASE, api_key=None)
    b = demo.ltx_batch_i2v_long
    tab = _chain_tab(demo)
    assert [type(x).__name__ for x in tab.children] == ["Row", "Accordion"]
    assert tab.children[1] is b.accordion
    assert b.accordion.visible is not False and b.accordion.open is False
    # Only the language switch writes it (its label); the tab's own
    # visibility follows the loaded base model.
    assert [getattr(d.fn, "__name__", "") for d in demo.fns.values()
            if b.accordion in list(d.outputs)] == ["switch_language"]
    assert b.timer.active is False and b.result_table.column_count == (4, "fixed")
    assert demo.ltx_batch_i2v_long is not demo.ltx_batch_i2v


def test_6_the_start_wiring_reads_the_tabs_controls_and_the_shared_tail():
    demo = build_ui(_BASE, api_key=None)
    b = demo.ltx_batch_i2v_long
    ins = list(_dep(demo, "ltx_batch_i2v_long_start").inputs)
    n_head = 1 + len(CHAIN_TAB_FIELDS)
    n_extra = len(CHAIN_EXTRA_DEFAULTS)
    assert len(ins) == (n_head + CHAIN_SLOT_VALUES + n_extra + TAIL_LENGTH
                        + len(BATCH_I2V_FIELDS) + 1) == 128
    chain = list(_dep(demo, "chain_dispatch").inputs)
    # The prompt and the tab's controls are chain_dispatch()'s; its clip slots
    # in order; its extras block, which only the keyframe rows follow in
    # chain_dispatch()'s inputs. The rows are not read.
    assert all(any(c is d for d in chain) for c in ins[:n_head])
    assert ins[n_head:n_head + CHAIN_SLOT_VALUES] == chain[11:11 + CHAIN_SLOT_VALUES]
    rest = ins[n_head + CHAIN_SLOT_VALUES:]
    rows = demo.ltx_chain_keyframes.inputs()
    assert rest[:n_extra] == chain[-n_extra - len(rows):-len(rows)]
    assert not {id(c) for c in rows} & {id(c) for c in ins}
    named = _named(ins)
    labels = {"width": "lbl_width", "height": "lbl_height", "crop_enabled": "chk_crop",
              "crop_w": "lbl_crop_w", "crop_h": "lbl_crop_h", "frame_rate": "lbl_fps",
              "seed": "lbl_seed", "overlap_frames": "lbl_overlap",
              "overlap_strength": "lbl_overlap_strength", "mode": "v2v_mode_label",
              "src_video": "v2v_lbl_video", "context_frames": "v2v_lbl_context",
              "chunked_upsample": "chk_chunked_upsample", "stage2_window": "lbl_stage2_window"}
    under = {id(c) for c in _components_under(_chain_tab(demo))}
    for name in CHAIN_TAB_FIELDS:
        assert named[name].label == EN[labels[name]], name
        assert id(named[name]) in under, name
    # The tail every GenerationShared wiring takes (the same objects).
    assert rest[n_extra:n_extra + TAIL_LENGTH] == list(
        _dep(demo, "ltx_edit_retake_generate").inputs)[-TAIL_LENGTH:]
    assert ins[-3:-1] == b.own_inputs() and isinstance(ins[-1], gr.State)
    assert list(_dep(demo, "ltx_batch_i2v_long_start").outputs) == [
        b.status_md, b.summary_md, b.result_table, b.rows_state, b.timer]


def test_6_chain_dispatch_is_left_as_it_was():
    demo = build_ui(_BASE, api_key=None)
    b = demo.ltx_batch_i2v_long
    chain = list(_dep(demo, "chain_dispatch").inputs)
    assert len(chain) == 216
    own = {id(c) for c in [*b.own_inputs(), b.rows_state]}
    assert not own & {id(c) for c in chain}


def test_6_the_other_wirings():
    demo = build_ui(_BASE, api_key=None)
    b = demo.ltx_batch_i2v_long
    start = list(_dep(demo, "ltx_batch_i2v_long_start").inputs)
    scan = _dep(demo, "ltx_batch_i2v_long_scan")
    assert list(scan.inputs)[:3] == [*b.own_inputs(), start[-1]]
    assert list(scan.inputs)[-1] is _lang_state(demo)
    assert list(scan.outputs) == [b.status_md, b.summary_md, b.result_table, b.rows_state]
    stop = _dep(demo, "ltx_batch_i2v_long_stop")
    assert stop.targets == [(b.stop_btn._id, "click")] and list(stop.outputs) == []
    tick = _dep(demo, "ltx_batch_i2v_long_tick")
    assert tick.targets == [(b.timer._id, "tick")]
    on_lang = _dep(demo, "ltx_batch_i2v_long_on_lang")
    assert on_lang.show_progress == "hidden"
    assert sum(1 for d in demo.fns.values() if any(t[1] == "load" for t in d.targets)) == 4
    own = {id(c) for c in (b.status_md, b.summary_md, b.result_table, b.rows_state, b.timer)}
    for name in ("ltx_batch_i2v_long_scan", "ltx_batch_i2v_long_start",
                 "ltx_batch_i2v_long_tick", "ltx_batch_i2v_long_on_lang"):
        assert {id(c) for c in _dep(demo, name).outputs} <= own, name


def test_6_scan_previews_the_rows_with_the_i2vlong_out_folder(tmp_path):
    imgs = _dir(tmp_path / "imgs", "b.png", "a.png")
    demo = build_ui(_BASE, api_key=None)
    status, _summary, table, rows = demo.ltx_batch_i2v_long.fns["scan"](str(imgs), "", CONFIG,
                                                                        "en")
    assert status["value"] == "\n\n".join([
        EN["bi2v_msg_scanned"].format(n=2),
        EN["h3b_msg_out_dir_auto"].format(path=f"`{imgs}_i2vlong_out`")])
    assert table["value"] == [[1, "a.png", "⚪ Waiting", ""], [2, "b.png", "⚪ Waiting", ""]]
    assert [r.name for r in rows] == ["a.png", "b.png"]


# ------------------------------------------------------------ 7. language ---


_NEW_KEYS = ("bi2vl_accordion", "bi2vl_note", "bi2vl_info_out_dir", "bi2vl_msg_v2v",
             "bi2vl_msg_a2v", "bi2vl_msg_reference", "bi2vl_msg_end_source")


def test_7_the_language_switch_keeps_its_arity_and_the_new_keys_exist():
    demo = build_ui(_BASE, api_key=None)
    updates = demo.switch_language("ja", {}, None)
    assert len(updates) == len(demo.label_registry) + 2 == len(demo.lang_switch_outputs)
    for key in _NEW_KEYS:
        assert EN.get(key) and JA.get(key), key
    idx = next(i for i, (comp, _key, _attr) in enumerate(demo.label_registry)
               if comp is demo.ltx_batch_i2v_long.accordion)
    assert updates[idx]["label"] == JA["bi2vl_accordion"] == "バッチi2v-long（画像1枚につき連結1本）"
    for lang in (EN, JA):
        assert "<" not in lang["bi2vl_info_out_dir"] and ">" not in lang["bi2vl_info_out_dir"]
