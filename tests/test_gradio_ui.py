"""The Gradio UI: the mount on /ui, and the Blocks graph ``build_ui()`` makes
(control defaults, wiring order, language switching, what ``dispatch()`` hands on).

conftest.py sets LTX_DISABLE_GRADIO=1 for every other test, so this file is the
one that mounts the UI. Mock backend, no GPU, no models.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import re
from collections import Counter

import gradio as gr
import pytest
import yaml
from fastapi.testclient import TestClient
from gradio.state_holder import SessionState

import gradio_ui.ui as ui_mod
import main
from gradio_ui import build_ui
from gradio_ui.generation_shared import wire_together
from gradio_ui.i18n import LABELS
from gradio_ui.ltx_chain import CHAIN_EXTRA_DEFAULTS
from gradio_ui.presets import CHAIN_MAX_CLIPS, KF_MAX_SLOTS
from test_gradio_h3_chain import LTX_KEYFRAME_DEFAULTS

_BASE = "http://127.0.0.1:8000"
_EN, _JA = LABELS["en"], LABELS["ja"]


# --------------------------------------------------------------------------- #
# The mounted app.
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def gradio_client(tmp_path_factory):
    """conftest's ``client``, but with the Gradio UI mounted; one app for this file."""
    root = tmp_path_factory.mktemp("gradio_app")
    cfg = {
        "server": {"log_dir": (root / "logs").as_posix()},
        "model": {"backend": "mock"},
        "output": {"dir": (root / "outputs").as_posix()},
        "upload": {"dir": (root / "uploads").as_posix()},
        # In tmp like every other writable location, never the repository's own.
        "state_file": (root / "state.json").as_posix(),
    }
    cfg_path = root / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("LTX_DISABLE_GRADIO", raising=False)
        app = main.build_app(argparse.Namespace(
            listen=False, port=None, api_key=None, allow_all_cors=False,
            config=cfg_path.as_posix(), te_offload=None, dit_cpu_load=None))
    # The context manager runs the app's shutdown, which stops Gradio's threads.
    with TestClient(app) as c:
        yield c


def test_ui_mounts_and_serves_html(gradio_client):
    # /ui (no trailing slash) 307-redirects to /ui/; the client follows it.
    r = gradio_client.get("/ui")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "Nz-Videomni" in r.text


def test_root_redirects_to_ui_when_mounted(gradio_client):
    r = gradio_client.get("/", follow_redirects=False)
    assert r.status_code == 307
    assert r.headers["location"] == "/ui"


# --------------------------------------------------------------------------- #
# The Blocks graph, read off build_ui() directly (no server).
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def demo():
    """One build for the whole file: READ ONLY. A test that swaps anything inside
    the UI builds its own (see ``press_generate``)."""
    return build_ui(_BASE, api_key=None)


def _one(demo, cls, key):
    """The only ``cls`` component labelled with ``key``'s English text."""
    found = [c for c in demo.blocks.values() if isinstance(c, cls) and c.label == _EN[key]]
    assert len(found) == 1, f"expected exactly one {key}, got {len(found)}"
    return found[0]


def _name(flow) -> str:
    return getattr(flow.fn, "__name__", "")


def _flows(demo, *names):
    return [f for f in demo.fns.values() if _name(f) in names]


def _functions(flow) -> list:
    """What a flow runs: its function, or the parts of a ``wire_together`` one."""
    if _name(flow) != "together":
        return [flow.fn]
    return [part[0] for part in inspect.getclosurevars(flow.fn).nonlocals["parts"]]


def _readers(demo, component):
    """The sorted function names of every flow that takes ``component`` as an input."""
    return sorted(_name(f) for f in demo.fns.values() if component in f.inputs)


def _lang_state(demo):
    state = list(_flows(demo, "dispatch")[0].inputs)[16]   # dispatch()'s lang_v
    assert isinstance(state, gr.State)
    return state


@pytest.mark.parametrize("cls, key, built", [
    pytest.param(gr.Slider, "nag_lbl_scale",
                 {"minimum": 1.0, "maximum": 20.0, "value": 11.0}, id="nag-scale"),
    pytest.param(gr.Slider, "nag_lbl_tau",
                 {"minimum": 1.0, "maximum": 10.0, "value": 2.5}, id="nag-tau"),
    pytest.param(gr.Slider, "nag_lbl_alpha",
                 {"minimum": 0.0, "maximum": 1.0, "value": 0.25}, id="nag-alpha"),
    pytest.param(gr.Slider, "vsf_lbl_scale",
                 {"minimum": 0, "maximum": 10, "value": 1.5}, id="vsf-scale"),
    pytest.param(gr.Radio, "accel_lbl_attention",
                 {"choices": [("sdpa", "sdpa"), ("sage attention", "sage")], "value": "sage"},
                 id="attention"),
    pytest.param(gr.Radio, "accel_lbl_vae",
                 {"choices": [("Default", "default"), ("PrunaVAED", "prune_vaed")],
                  "value": "default"}, id="vae"),
    pytest.param(gr.Checkbox, "accel_lbl_prefetch", {"value": True}, id="prefetch"),
    pytest.param(gr.Checkbox, "accel_lbl_keep_resident", {"value": False}, id="keep-resident"),
    pytest.param(gr.Checkbox, "accel_lbl_fused_dequant", {"value": True}, id="fused-dequant"),
    pytest.param(gr.Checkbox, "output_lbl_embed_mp4_metadata", {"value": True}, id="mp4-metadata"),
    # Built hidden: the first GET /models decides whether the family has them.
    pytest.param(gr.Checkbox, "accel_lbl_keep_resident_embeddings",
                 {"value": False, "visible": False}, id="keep-resident-embeddings"),
    pytest.param(gr.Checkbox, "accel_lbl_spark_h3",
                 {"value": False, "visible": False}, id="spark-h3"),
    pytest.param(gr.Slider, "accel_lbl_spark_h3_ratio",
                 {"minimum": 1, "maximum": 50, "step": 1, "value": 20, "visible": False},
                 id="spark-h3-ratio"),
    pytest.param(gr.Slider, "accel_lbl_spark_h3_full_steps",
                 {"minimum": 0, "maximum": 10, "step": 1, "value": 2, "visible": False},
                 id="spark-h3-full-steps"),
])
def test_settings_controls_as_built(demo, cls, key, built):
    """The value a job runs with when nobody touches the control, and its range."""
    control = _one(demo, cls, key)
    assert {name: getattr(control, name) for name in built} == built
    assert control.interactive is not False


@pytest.mark.parametrize("texts", [
    pytest.param({"value": "btn_generate"}, id="generate-button"),
    pytest.param({"label": "nag_lbl_method"}, id="nag-method"),
    pytest.param({"label": "vsf_lbl_scale", "info": "vsf_lbl_scale_info"}, id="vsf-scale"),
    pytest.param({"value": "accel_section_title"}, id="acceleration-title"),
    pytest.param({"label": "accel_lbl_attention", "info": "accel_info_attention"}, id="attention"),
    pytest.param({"label": "accel_lbl_vae", "info": "accel_info_vae"}, id="vae"),
    pytest.param({"label": "accel_lbl_prefetch", "info": "accel_info_prefetch"}, id="prefetch"),
    pytest.param({"label": "accel_lbl_keep_resident", "info": "accel_info_keep_resident"},
                 id="keep-resident"),
    pytest.param({"label": "accel_lbl_fused_dequant", "info": "accel_info_fused_dequant"},
                 id="fused-dequant"),
    pytest.param({"label": "accel_lbl_keep_resident_embeddings",
                  "info": "accel_info_keep_resident_embeddings"}, id="keep-resident-embeddings"),
    pytest.param({"value": "output_section_title"}, id="output-title"),
    pytest.param({"label": "output_lbl_embed_mp4_metadata",
                  "info": "output_info_embed_mp4_metadata"}, id="mp4-metadata"),
    pytest.param({"label": "accel_lbl_pi_h3", "info": "accel_info_pi_h3"}, id="fast-vae"),
    pytest.param({"value": "accel_warn_pi_h3"}, id="pi-h3-warning"),
    pytest.param({"value": "cap_pi_h3_lock"}, id="pi-h3-lock-caption"),
    pytest.param({"label": "accel_lbl_spark_h3", "info": "accel_info_spark_h3"}, id="spark-h3"),
    pytest.param({"label": "accel_lbl_spark_h3_ratio", "info": "accel_info_spark_h3_ratio"},
                 id="spark-h3-ratio"),
    pytest.param({"label": "accel_lbl_spark_h3_full_steps",
                  "info": "accel_info_spark_h3_full_steps"}, id="spark-h3-full-steps"),
])
def test_control_texts_are_english_at_build_and_japanese_after_the_switch(demo, texts):
    """Each text sits on the control it belongs to, and switching never touches
    ``interactive`` (a button greyed out by a running generation stays so)."""
    updates = demo.switch_language("ja", {})
    components = []
    for attr, key in texts.items():
        i, component = next((i, c) for i, (c, k, a) in enumerate(demo.label_registry)
                            if (k, a) == (key, attr))
        heading = "### " if key.endswith("_section_title") else ""
        assert getattr(component, attr) == heading + _EN[key]
        assert updates[i][attr] == heading + _JA[key]
        assert "interactive" not in updates[i]
        components.append(component)
    assert all(c is components[0] for c in components)


def test_switching_to_the_language_of_the_build_changes_no_text(demo):
    updates = demo.switch_language("en", {})
    assert [(key, attr) for (c, key, attr), update in zip(demo.label_registry, updates)
            if update[attr] != getattr(c, attr)] == []


def test_every_translated_text_on_the_page_is_switched(demo):
    """A text built with ``L()`` but not ``reg()``istered would stay English."""
    switched = {(c._id, attr) for c, _key, attr in demo.label_registry}
    texts = set(_EN.values())
    assert [(attr, text) for c in demo.blocks.values()
            for attr in ("label", "info", "placeholder", "value")
            if isinstance(text := getattr(c, attr, None), str)
            and text.removeprefix("### ") in texts
            and (c._id, attr) not in switched] == []


def test_no_info_text_turns_bold_or_italic(demo):
    """Gradio's ``info`` applies these patterns everywhere, inside backticks too:
    ``__name__`` shows as a bold "name". Such a text goes in a ``gr.Markdown``."""
    emphasis = re.compile(r"\*\*.+?\*\*|__.+?__|\*.+?\*|(?<!\w)_.+?_(?!\w)", re.ASCII)
    keys = {key for _c, key, attr in demo.label_registry if attr == "info"}
    keys.add("batch_frames_auto")  # an event puts it in, not the build
    texts = {labels[key] for labels in LABELS.values() for key in keys}
    texts |= {c.info for c in demo.blocks.values() if isinstance(getattr(c, "info", None), str)}
    assert [text for text in texts if emphasis.search(text)] == []


def test_language_switch_translates_the_nag_method_choices(demo):
    i = next(i for i, (_c, k, _a) in enumerate(demo.label_registry) if k == "nag_lbl_method")
    assert demo.switch_language("ja", {})[i]["choices"] == [
        (_JA["nag_method_nag"], "nag"), (_JA["nag_method_vsf"], "vsf")]


def test_chunked_upsample_checkboxes_default_on(demo):
    # The Clip Chain tab's and the batch accordion's: off would silently run the
    # slow one-pass upsample.
    boxes = [c for c in demo.blocks.values()
             if isinstance(c, gr.Checkbox) and c.label == _EN["chk_chunked_upsample"]]
    assert [b.value for b in boxes] == [True, True]


# --------------------------------------------------------------------------- #
# Number fields: a server-side minimum raises on a half-typed value ("Value 8 is
# less than minimum value 64"), so the limits live in the page's own JS.
# --------------------------------------------------------------------------- #
def test_dimension_frame_numbers_have_no_server_minimum_but_carry_elem_id(demo):
    by_id = {c.elem_id: c for c in demo.blocks.values()
             if isinstance(c, gr.Number) and getattr(c, "elem_id", None)}
    steps = {"gen_width": 64, "gen_height": 64, "chain_width": 64, "chain_height": 64,
             "gen_num_frames": 8, **{f"chain_c{i}_frames": 8 for i in range(1, 25)}}
    for elem_id, step in steps.items():
        assert (by_id[elem_id].minimum, by_id[elem_id].step) == (None, step), elem_id


def test_every_fps_number_is_integer_only_but_keeps_no_server_bounds(demo):
    # A non-integer fps breaks the chain's audio re-assembly check and drifts long
    # clips out of sync, and the live readouts take this field raw.
    fps_numbers = [c for c in demo.blocks.values()
                   if isinstance(c, gr.Number) and c.label == _EN["lbl_fps"]]
    assert len(fps_numbers) == 2, "expected the Generate tab's and the Chain tab's fps fields"
    for c in fps_numbers:
        assert c.precision == 0
        assert c.value == 24 and isinstance(c.value, int)
        assert c.minimum is None and c.maximum is None


def test_the_page_takes_a_fields_step_base_from_its_step_and_its_label(demo):
    # One hook for the whole page, set up on load.
    (hook,) = [f for f in demo.fns.values() if f.js == ui_mod._NUMBER_STEP_BASE_JS]
    assert hook.fn is None and [event for _block, event in hook.targets] == ["load"]
    assert r"/n\+(\d+)/" in hook.js
    by_id = {getattr(c, "elem_id", None): c for c in demo.blocks.values()}
    for elem_id, first in (("gen_width", 64), ("gen_height", 64), ("chain_width", 64),
                           ("chain_height", 64), ("gen_num_frames", 9),
                           ("chain_c1_frames", 9), ("chain_c8_frames", 9)):
        offset = re.search(r"n\+(\d+)", by_id[elem_id].label)
        assert by_id[elem_id].step + (int(offset[1]) if offset else 0) == first, elem_id


def test_a_number_that_steps_by_a_frame_grid_names_it_in_both_languages(demo):
    offsets = {8: 1, 17: 5}             # LTX's 8n+1, MiniMax H3's 17n+5
    seen = set()
    for c, key, _attr in demo.label_registry:
        if not isinstance(c, gr.Number) or (c.step or 1) == 1:
            continue
        seen.add((key, c.step))
        for lang in ("en", "ja"):
            grid = re.search(r"(\d+)n\+(\d+)", LABELS[lang][key])
            named = grid and (int(grid[1]), int(grid[2]))
            assert named == ((c.step, offsets[c.step]) if c.step in offsets else None), (key, lang)
    assert {("lbl_frames", 8), ("lte_lbl_retake_frames", 8), ("h3c_lbl_frames", 17),
            ("h3e_lbl_retake_frames", 17)} <= seen


# --------------------------------------------------------------------------- #
# The two generate buttons: disable + relabel -> generate -> restore.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("key, generate_fn, restore_args", [
    pytest.param("btn_generate", "dispatch", (False,), id="generate"),   # False: batch mode off
    pytest.param("btn_concat", "chain_dispatch", (), id="clip-chain"),
])
def test_generate_button_is_disabled_then_restored_to_its_own_label(
        demo, key, generate_fn, restore_args):
    button = next(c for c, k, a in demo.label_registry if (k, a) == (key, "value"))
    start = next(f for f in _flows(demo, "on_generate_btn_start")
                 if button._id in [t[0] for t in f.targets])
    middle = next(f for f in demo.fns.values() if f.trigger_after == start._id)
    end = next(f for f in demo.fns.values() if f.trigger_after == middle._id)
    assert _name(middle) == generate_fn and len(middle.outputs) == 3
    assert list(start.outputs) == list(end.outputs) == [button]
    assert not end.trigger_only_on_success      # a generation that raises still restores it

    update = start.fn("en")
    assert (update["interactive"], update["value"]) == (False, _EN["btn_generating"])
    for lang in ("en", "ja"):
        update = end.fn(*restore_args, lang)
        assert (update["interactive"], update["value"]) == (True, LABELS[lang][key])


# --------------------------------------------------------------------------- #
# The batch accordion.
# --------------------------------------------------------------------------- #
def test_batch_regen_refuses_skip_row(demo, tmp_path):
    from gradio_ui.manifest import STAT_DONE, STAT_SKIP, STAT_WAITING, BatchRow

    # "over-481f" is the reason code of older manifests ("over-cap" today); the
    # refusal message must still be able to word it.
    skip_rows = [BatchRow(queue=1, wav="a.wav", stat=STAT_SKIP, skip_reason="over-481f")]
    upd, out_rows = demo.on_batch_regen(0, skip_rows, str(tmp_path), "en")
    assert out_rows[0].stat == STAT_SKIP         # NOT promoted to Waiting
    assert "value" not in upd                    # table left as-is (no re-render)

    done_rows = [BatchRow(queue=1, wav="a.wav", stat=STAT_DONE)]
    upd, out_rows = demo.on_batch_regen(0, done_rows, str(tmp_path), "en")
    assert out_rows[0].stat == STAT_WAITING
    assert "value" in upd


@pytest.mark.parametrize("selected, note", [
    pytest.param(0, "フレーム上限超過 / disk full", id="selected"),
    pytest.param(None, "", id="none-selected"),
    pytest.param(1, "", id="row-gone"),
])
def test_language_switch_rewrites_the_selected_batch_rows_note(demo, selected, note):
    from gradio_ui.manifest import STAT_SKIP, BatchRow

    (switch,), (select,) = _flows(demo, "on_batch_lang_switch"), _flows(demo, "on_batch_row_select")
    row_index, _image, row_note = select.outputs
    assert list(switch.inputs) == [_lang_state(demo), select.inputs[0], row_index]
    assert switch.outputs[2] is row_note
    rows = [BatchRow(queue=1, wav="a.wav", stat=STAT_SKIP, skip_reason="over-cap",
                     error="disk full")]
    assert switch.fn("ja", rows, selected)[2]["value"] == note


@pytest.mark.parametrize("lang", ["en", "ja"])
def test_batch_prompt_foolproof_reason_codes_localize(lang):
    assert ui_mod._batch_start_reason("prompt-empty-add", lang) == \
        LABELS[lang]["batch_msg_prompt_empty_add"]
    out = ui_mod._batch_start_reason("prompt-rows-empty:3", lang)
    assert out == LABELS[lang]["batch_msg_prompt_rows_empty"].format(n="3")
    assert "3" in out


# --------------------------------------------------------------------------- #
# Wiring order. Gradio hands ``inputs`` over by POSITION, so a reordered input
# raises nothing: every value arrives under the wrong name.
# --------------------------------------------------------------------------- #
#: The flows of the other tabs that take every Settings control too, but read
#: them back by NAME (generation_shared.read_tail). In sorted order; each flow's
#: own order is pinned by its tab's test file.
_BY_NAME_FLOWS = (
    "h3_batch_chain_start", "h3_chain_generate",
    "h3_edit_inpaint_generate", "h3_edit_on_inpaint_guide", "h3_edit_on_outpaint_guide",
    "h3_edit_outpaint_generate", "h3_edit_retake_generate",
    "ltx_alpha_generate", "ltx_batch_i2v_long_start", "ltx_batch_i2v_start",
    "ltx_edit_inpaint_generate", "ltx_edit_on_inpaint_guide", "ltx_edit_on_outpaint_guide",
    "ltx_edit_outpaint_generate", "ltx_edit_retake_generate",
    "together",                         # MiniMax H3's chain: its live lines
)


def test_generate_and_chain_trailing_inputs_order_is_locked(demo):
    """The NAG, Acceleration and Output controls close both generate flows in one
    order; ``chain_dispatch`` peels them off with NEGATIVE indices.

    What follows them differs and is stripped first: the keyframe quads on the
    Generate flow (``dispatch(*kf_flat)``), and on the Chain flow the stage-2
    window, Spark-H3 x3, the conditioning cache, Dynamic Prompts x3, the tab's
    own extras and its keyframe rows.
    """
    shared = [
        _one(demo, gr.Checkbox, "nag_enable"),
        _one(demo, gr.Slider, "nag_lbl_scale"),
        _one(demo, gr.Slider, "nag_lbl_tau"),
        _one(demo, gr.Slider, "nag_lbl_alpha"),
        _one(demo, gr.Radio, "nag_lbl_method"),
        _one(demo, gr.Slider, "vsf_lbl_scale"),
        _one(demo, gr.Radio, "accel_lbl_attention"),
        _one(demo, gr.Checkbox, "accel_lbl_prefetch"),
        _one(demo, gr.Checkbox, "accel_lbl_keep_resident"),
        _one(demo, gr.Checkbox, "accel_lbl_fused_dequant"),
        _one(demo, gr.Radio, "accel_lbl_vae"),
        _one(demo, gr.Checkbox, "accel_lbl_keep_resident_embeddings"),
        _one(demo, gr.Checkbox, "output_lbl_embed_mp4_metadata"),
    ]
    assert _readers(demo, shared[-1]) == ["chain_dispatch", "dispatch", *_BY_NAME_FLOWS]
    (generate,), (chain,) = _flows(demo, "dispatch"), _flows(demo, "chain_dispatch")
    assert list(generate.inputs)[:-4 * KF_MAX_SLOTS][-13:] == shared
    after = 8 + len(CHAIN_EXTRA_DEFAULTS) + len(LTX_KEYFRAME_DEFAULTS)
    assert list(chain.inputs)[:-after][-13:] == shared


def test_generate_click_trailing_inputs_are_the_keyframe_slot_quads(demo):
    # dispatch() rebundles its trailing *kf_flat into 4-tuples of these.
    tail = list(_flows(demo, "dispatch")[0].inputs)[-4 * KF_MAX_SLOTS:]
    assert [type(c) for c in tail] == [gr.Checkbox, gr.Image, gr.Number, gr.Slider] * KF_MAX_SLOTS


def test_generate_keyframe_buttons_write_only_the_row_that_changes(demo):
    # The outputs: the open count, rows 2-10, their Use boxes, −, ＋, the counter.
    uses = list(_flows(demo, "dispatch")[0].inputs)[-4 * KF_MAX_SLOTS:][4::4]
    plus, minus = [f.fn for f in demo.fns.values() if list(f.outputs)[KF_MAX_SLOTS:-3] == uses]

    def written(step, count):
        rows = step(count)[1:KF_MAX_SLOTS]
        return {n: u["visible"] for n, u in enumerate(rows, start=2) if u != gr.update()}

    for count in range(1, KF_MAX_SLOTS):
        assert written(plus, count) == {count + 1: True}
        assert written(minus, count + 1) == {count + 1: False}


def test_spark_h3_controls_are_wired_into_generate_and_chain(demo):
    parts = [_one(demo, gr.Checkbox, "accel_lbl_spark_h3"),
             _one(demo, gr.Slider, "accel_lbl_spark_h3_ratio"),
             _one(demo, gr.Slider, "accel_lbl_spark_h3_full_steps")]
    for c in parts:
        assert _readers(demo, c) == ["chain_dispatch", "dispatch", *_BY_NAME_FLOWS]
    # Generate: right after the Fast VAE radio. Chain: ahead of the conditioning
    # cache and the three Dynamic Prompts checkboxes.
    ins = list(_flows(demo, "dispatch")[0].inputs)
    i = ins.index(_one(demo, gr.Radio, "accel_lbl_pi_h3"))
    assert ins[i + 1:i + 4] == parts
    chain_ins = list(_flows(demo, "chain_dispatch")[0].inputs)
    own = len(CHAIN_EXTRA_DEFAULTS) + len(LTX_KEYFRAME_DEFAULTS)
    assert chain_ins[:-own][-7:-4] == parts


def test_vram16_checkbox_default_hidden_and_wired_into_generate_and_the_h3_flows(demo):
    # MiniMax H3's: not an input of LTX's Chain flow.
    box = _one(demo, gr.Checkbox, "accel_lbl_vram16")
    assert box.value is True and box.visible is False
    assert box.info == _EN["accel_info_vram16"]
    assert _readers(demo, box) == ["dispatch", *_BY_NAME_FLOWS]
    ins = list(_flows(demo, "dispatch")[0].inputs)
    shift_audio = next(c for c in demo.blocks.values()
                       if isinstance(c, gr.Slider) and c.label == _EN["lbl_shift_audio"])
    assert ins[ins.index(shift_audio) + 1] is box


def test_mp4_info_tab_file_is_wired_to_handler_and_textbox(demo):
    file_in = _one(demo, gr.File, "mp4info_lbl_file")
    assert (file_in.type, file_in.file_count, list(file_in.file_types)) == (
        "filepath", "single", ["video"])
    text_out = _one(demo, gr.Textbox, "mp4info_lbl_text")
    assert text_out.lines == 24 and text_out.interactive is False
    # No copy button (select-and-copy only).
    assert not getattr(text_out, "buttons", None)
    assert not getattr(text_out, "show_copy_button", False)
    (flow,) = [f for f in demo.fns.values() if file_in in f.inputs]
    assert _name(flow) == "mp4_info"
    assert list(flow.inputs)[0] is file_in
    assert list(flow.outputs) == [text_out]
    assert "change" in [t[1] for t in flow.targets]


def test_on_qmode_change_warns_in_the_ui_language(demo, monkeypatch):
    # High quality is not supported: the pick is told so and put back.
    flows = _flows(demo, "on_qmode_change")
    assert len(flows) == 2      # the Generate tab's and the Clip Chain tab's
    for flow in flows:
        assert list(flow.inputs)[-1] is _lang_state(demo)
    shown = []
    monkeypatch.setattr(gr, "Warning", lambda msg, *a, **k: shown.append(msg))
    upd = flows[0].fn("two_stage_hq", "ja")
    assert shown == [_JA["warn_hq_unsupported"]]
    assert _JA["warn_hq_unsupported"] != _EN["warn_hq_unsupported"]
    assert upd["value"] == "distilled"


# --------------------------------------------------------------------------- #
# Fast VAE (MiniMax H3): one radio for Sol-H3-VAE and pi-H3.
# --------------------------------------------------------------------------- #
def _pi_h3_parts(demo):
    warning, caption = (next(c for c, k, _a in demo.label_registry if k == key)
                        for key in ("accel_warn_pi_h3", "cap_pi_h3_lock"))
    return _one(demo, gr.Radio, "accel_lbl_pi_h3"), warning, caption


def test_fast_vae_radio_six_choices_hidden_and_wired_into_generate_and_model_refresh(demo):
    radio, warning, caption = _pi_h3_parts(demo)
    # Built with all six, in the operation panel's order and labels; the model
    # refresh drops the versions that are not installed.
    assert radio.label == "Fast VAE"
    assert radio.choices == [("Off", "off"), ("Sol", "sol"),
                             ("pi-H3(v1) 4s", "4steps"), ("pi-H3(v1) 2s", "2steps"),
                             ("pi-H3(v1.5) 4s", "v15_4steps"),
                             ("pi-H3(v1.5) 2s", "v15_2steps")]
    assert radio.value == "off" and radio.visible is False
    assert warning.visible is False and "pi-h3-warning" in (warning.elem_classes or [])
    assert caption.visible is False
    # Not LTX's Chain flow. Besides the sends: the wirings that lock the sampling
    # sliders, its copy to a State (the lambda), and the three model refreshes,
    # which put it back to "off" when its version is filtered out.
    refreshes = ("refresh_model_dropdowns", "refresh_model_dropdowns_quiet")
    assert _readers(demo, radio) == sorted([
        "<lambda>", "dispatch", *_BY_NAME_FLOWS, "on_gen_scope_change", "on_pi_h3_change",
        "refresh_model_dropdowns", *["refresh_model_dropdowns_quiet"] * 2,
        *["sampling_row_updates"] * 4])
    refresh_flows = _flows(demo, *refreshes)
    assert len(refresh_flows) == 3
    for flow in refresh_flows:      # the handler's (lang, fast_vae) positionals
        assert [c._id for c in flow.inputs] == [_lang_state(demo)._id, radio._id], _name(flow)
    ins = list(_flows(demo, "dispatch")[0].inputs)
    assert ins[ins.index(_one(demo, gr.Checkbox, "accel_lbl_vram16")) + 1] is radio


def test_pi_h3_radio_change_outputs_only_the_sliders_caption_and_warning(demo):
    _radio, warning, caption = _pi_h3_parts(demo)
    (flow,) = _flows(demo, "on_pi_h3_change")
    # The Generate tab's sliders, as the scope-change wiring names them.
    steps, _cfg, shift_video, shift_audio = list(
        _flows(demo, "on_gen_scope_change")[0].outputs)[:4]
    assert steps.label == _EN["lbl_steps"] and shift_audio.label == _EN["lbl_shift_audio"]
    assert list(flow.outputs) == [steps, shift_video, shift_audio, caption, warning]
    scope = {"engine_family": "h3", "constraints": {
        "sampling": {
            "num_inference_steps": {"min": 1, "max": 50, "step": 1, "default": 20},
            "shift_video": {"min": 1, "max": 20, "step": 0.1, "default": 12},
            "shift_audio": {"min": 1, "max": 20, "step": 0.1, "default": 3},
        },
        "pi_h3": {"4steps": {"num_inference_steps": 4, "shift_video": 12.0, "shift_audio": 3.0}},
    }}
    # (steps, sliders movable, caption and warning shown); Sol locks nothing.
    for choice, want in (("4steps", (4, False, True)), ("off", (20, True, False)),
                         ("sol", (20, True, False))):
        steps_u, _sv, _sa, cap_u, warn_u = flow.fn(choice, scope)
        assert (steps_u["value"], steps_u["interactive"], cap_u["visible"]) == want, choice
        assert warn_u["visible"] is cap_u["visible"]


# --------------------------------------------------------------------------- #
# dispatch(): the value on screen -> generate()'s keyword / BatchSnapshot's field.
# --------------------------------------------------------------------------- #
#: What both routes are handed while every control is as built.
_SETTINGS_AS_BUILT = {
    "nag_enabled": False, "nag_scale": 11.0, "nag_tau": 2.5, "nag_alpha": 0.25,
    "neg_method": "nag", "vsf_scale": 1.5,
    "attention_backend": "sage", "block_swap_prefetch": True, "keep_resident": False,
    "fused_gguf_dequant_kernel": True, "vae_mode": "default",
    "keep_resident_embeddings": False, "embed_mp4_metadata": True,
    "vram16_mode": True, "pi_h3": "off", "sol_vae": False,
    "spark_h3": False, "spark_h3_ratio_percent": 20, "spark_h3_full_steps": 2,
    "keep_reference_latents": False, "keep_text_conditioning": False, "te_combined_read": False,
}


@pytest.fixture(scope="module")
def press_generate():
    """Run the Generate click with some controls changed (by label key) and return
    what it handed on. A build of its own: ``generate()`` and the batch runner in
    it only record."""
    from gradio_ui.manifest import BatchRow

    seen = {}

    def recording_generate(_api):
        def generate(*_args, **settings):
            seen.update(settings)
            yield "", "", None
        return generate

    class RecordingRunner:
        def start(self, snapshot, _rows, _api):
            seen.update(vars(snapshot))
            return False, "recorded"

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ui_mod, "make_generate_handler", recording_generate)
        own = build_ui(_BASE, api_key=None)
    flow = _flows(own, "dispatch")[0]
    rows_at = list(inspect.signature(flow.fn).parameters).index("batch_rows_v")

    def press(controls, *, batch):
        if batch:
            controls = {**controls, "batch_enable": True, "batch_wav_dir": "wavs"}
        by_label = {_EN[key]: value for key, value in controls.items()}
        values = [by_label.get(getattr(c, "label", None), c.value) for c in flow.inputs]
        values[rows_at] = [BatchRow(queue=1, wav="a.wav", frames=49)] if batch else []
        seen.clear()
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(ui_mod, "get_runner", RecordingRunner)
            list(flow.fn(*values))
        return dict(seen)

    return press


@pytest.mark.parametrize("batch", [False, True], ids=["generate", "batch"])
@pytest.mark.parametrize("controls, handed", [
    pytest.param({}, {}, id="as-built"),
    pytest.param({"nag_enable": True, "nag_lbl_scale": 9.0, "nag_lbl_tau": 3.5,
                  "nag_lbl_alpha": 0.4, "nag_lbl_method": "vsf", "vsf_lbl_scale": 2.0},
                 {"nag_enabled": True, "nag_scale": 9.0, "nag_tau": 3.5,
                  "nag_alpha": 0.4, "neg_method": "vsf", "vsf_scale": 2.0}, id="nag"),
    pytest.param({"accel_lbl_attention": "sdpa"}, {"attention_backend": "sdpa"}, id="sdpa"),
    pytest.param({"accel_lbl_prefetch": False}, {"block_swap_prefetch": False}, id="prefetch-off"),
    pytest.param({"accel_lbl_keep_resident": True}, {"keep_resident": True}, id="keep-resident"),
    pytest.param({"accel_lbl_fused_dequant": False}, {"fused_gguf_dequant_kernel": False},
                 id="fused-dequant-off"),
    pytest.param({"accel_lbl_vae": "prune_vaed"}, {"vae_mode": "prune_vaed"}, id="vae"),
    pytest.param({"accel_lbl_keep_resident_embeddings": True}, {"keep_resident_embeddings": True},
                 id="keep-resident-embeddings"),
    pytest.param({"output_lbl_embed_mp4_metadata": False}, {"embed_mp4_metadata": False},
                 id="mp4-metadata-off"),
    pytest.param({"accel_lbl_vram16": False}, {"vram16_mode": False}, id="vram16-off"),
    pytest.param({"accel_lbl_keep_reference_latents": True}, {"keep_reference_latents": True},
                 id="keep-reference-latents"),
    pytest.param({"accel_lbl_keep_text_conditioning": True}, {"keep_text_conditioning": True},
                 id="keep-text-conditioning"),
    pytest.param({"accel_lbl_te_combined_read": True}, {"te_combined_read": True},
                 id="te-combined-read"),
    pytest.param({"accel_lbl_spark_h3": True, "accel_lbl_spark_h3_ratio": 13,
                  "accel_lbl_spark_h3_full_steps": 1},
                 {"spark_h3": True, "spark_h3_ratio_percent": 13, "spark_h3_full_steps": 1},
                 id="spark-h3"),
    # The Fast VAE radio is split into two fields; a cleared radio means off.
    pytest.param({"accel_lbl_pi_h3": "4steps"}, {"pi_h3": "4steps"}, id="pi-h3-v1-4s"),
    pytest.param({"accel_lbl_pi_h3": "2steps"}, {"pi_h3": "2steps"}, id="pi-h3-v1-2s"),
    pytest.param({"accel_lbl_pi_h3": "v15_4steps"}, {"pi_h3": "v15_4steps"}, id="pi-h3-v15-4s"),
    pytest.param({"accel_lbl_pi_h3": "v15_2steps"}, {"pi_h3": "v15_2steps"}, id="pi-h3-v15-2s"),
    pytest.param({"accel_lbl_pi_h3": "sol"}, {"sol_vae": True}, id="sol"),
    pytest.param({"accel_lbl_pi_h3": None}, {}, id="fast-vae-cleared"),
])
def test_dispatch_hands_each_setting_on_under_its_own_name(press_generate, controls, handed, batch):
    """Every field is compared, so a value handed on under another name shows."""
    seen = press_generate(controls, batch=batch)
    assert {name: seen[name] for name in _SETTINGS_AS_BUILT} == {**_SETTINGS_AS_BUILT, **handed}


def test_the_batch_accordions_chunked_upsample_box_reaches_the_snapshot(press_generate):
    for on in (True, False):
        seen = press_generate({"chk_chunked_upsample": on}, batch=True)
        assert seen["chunked_upsample"] is on


# --------------------------------------------------------------------------- #
# How much a page load, a preset or an edit starts.
# --------------------------------------------------------------------------- #
def test_the_clip_list_refreshes_the_estimate_on_the_users_edits_only(demo):
    # The preset and the ± buttons write these too, and refresh it themselves.
    slots = list(_flows(demo, "chain_dispatch")[0].inputs)[11:11 + 3 * CHAIN_MAX_CLIPS]
    (estimate,) = _flows(demo, "on_chain_estimate")[0].outputs
    wired = [(target, f.trigger_mode) for f in demo.fns.values() if estimate in f.outputs
             for target in f.targets]
    for c in (*slots[0::3], *slots[2::3]):             # the Use boxes, the frames
        # always_last: the last of several quick edits is the one that counts.
        assert [(event, mode) for (block_id, event), mode in wired if block_id == c._id] == [
            ("input", "always_last")], c.label


def test_wirings_a_state_change_starts_skip_the_queue(demo):
    states = {c._id for c in demo.blocks.values() if isinstance(c, gr.State)}
    started = [f for f in demo.fns.values() if any(i in states for i, _event in f.targets)]
    assert started and all(f.queue is False for f in started)
    # What an unqueued run drops: the change of a State it writes, and a toast.
    for f in started:
        assert not [c for c in f.outputs if isinstance(c, gr.State)], _name(f)
        for fn in _functions(f):
            assert not {"Warning", "Info"} & set(fn.__code__.co_names), fn.__name__


def test_a_controls_event_starts_one_always_last_wiring_at_most(demo):
    # Two keep each other running (generation_shared.wire_together); a State's
    # change is free of this.
    started = Counter(target for f in demo.fns.values() if f.trigger_mode == "always_last"
                      for target in f.targets
                      if not isinstance(demo.blocks.get(target[0]), gr.State))
    assert started
    assert [(demo.blocks[block_id].label, event)
            for (block_id, event), n in started.items() if n > 1] == []


def test_wire_together_hands_each_part_its_own_inputs_and_outputs():
    with gr.Blocks() as page:
        a, b, c = gr.Number(), gr.Number(), gr.Number()
        x, y, z = gr.Markdown(), gr.Markdown(), gr.Markdown()
        wire_together([a.change, b.change],
                      (lambda first, second: first - second, [b, a], x),
                      (lambda first, second, third: (second, first * third), [a, b, c], [y, z]))
    (flow,) = page.fns.values()
    assert flow.targets == [(a._id, "change"), (b._id, "change")]
    assert flow.trigger_mode == "always_last" and list(flow.outputs) == [x, y, z]
    values = {a: 2, b: 7, c: 5}
    assert flow.fn(*(values[c] for c in flow.inputs)) == (5, 7, 10)


def test_no_live_wiring_opens_a_picture(demo):
    # One gr.Image cannot open fails every line of the wiring
    # (generation_shared.image_states).
    live = [f for f in demo.fns.values() if f.trigger_mode == "always_last" and f.preprocess]
    assert live
    assert [_name(f) for f in live if any(isinstance(c, gr.Image) for c in f.inputs)] == []


def test_the_language_dropdown_starts_its_copy_to_the_state_only(demo):
    lang_dd = _one(demo, gr.Dropdown, "lbl_lang")
    (copy,) = [f for f in demo.fns.values() if (lang_dd._id, "change") in f.targets]
    assert list(copy.outputs) == [_lang_state(demo)]
    assert [f for f in demo.fns.values() if lang_dd in f.inputs] == [copy]


# --------------------------------------------------------------------------- #
# How a part is hidden and shown.
# --------------------------------------------------------------------------- #
def test_a_part_told_to_hide_is_sent_the_class_that_hides_it(demo):
    assert re.search(r"\.nz-hidden \{\s*display: none !important;", ui_mod.CUSTOM_CSS)
    silent = (gr.State, gr.Timer)       # nothing of theirs is on the page
    left = {c for f in demo.fns.values() for c in f.outputs if not isinstance(c, silent)}
    # Every part once: the widest flows first, the ones with nothing new left out.
    for flow in sorted(demo.fns.values(), key=lambda f: -len(f.outputs)):
        if left.isdisjoint(flow.outputs):
            continue
        left -= set(flow.outputs)
        for shown in (True, False):
            told = [gr.skip() if isinstance(c, silent) else gr.update(visible=shown)
                    for c in flow.outputs]
            sent = asyncio.run(demo.postprocess_data(
                flow, told if len(told) > 1 else told[0], SessionState(demo)))
            for c, update in zip(flow.outputs, sent):
                if isinstance(c, silent):
                    continue
                if isinstance(c, gr.Tab):       # a tab's button has no class
                    assert update["visible"] is shown and "elem_classes" not in update
                    continue
                assert update.get("visible") is (True if shown else None), _name(flow)
                assert update["elem_classes"] == [
                    *c.elem_classes, *([] if shown else ["nz-hidden"])], _name(flow)


def test_the_tabs_of_a_base_model_are_built_hidden(demo):
    tabs = {key: c.visible for c, key, _attr in demo.label_registry if isinstance(c, gr.Tab)}
    assert {key: visible for key, visible in tabs.items() if visible is not True} == dict.fromkeys(
        ("tab_concat", "tab_ltx_edit", "tab_h3_chain", "tab_h3_edit"), "hidden")
