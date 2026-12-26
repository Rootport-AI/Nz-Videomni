"""The keyframe images of the two chain tabs (gradio_ui/chain_keyframes.py):
the LTX Clip Chain and the MiniMax H3 chain.

The bodies are read off the built UI's own generate wirings. The body without
an image and the one with an image at the start of clip 1 are pinned whole in
test_gradio_h3_single.py and test_gradio_handlers.py (LTX) and in
test_gradio_h3_chain.py (MiniMax H3); here the images go on several clips.
MockTransport for the bodies; ``three_family_client`` (the mock backend's real
routes) for the acceptance. No GPU.
"""

from __future__ import annotations

import json
import re

import gradio as gr
import httpx
import pytest
from gradio.data_classes import ImageData
from PIL import Image

import test_gradio_h3_batch_chain as h3bc
from gradio_ui import build_ui
from gradio_ui.api_client import ApiClient
from gradio_ui.chain_keyframes import CKF_FIELDS_LTX, CKF_ROWS, read_chain_keyframes
from gradio_ui.h3_chain import chain_summary, plan_h3_chain
from gradio_ui.handlers import MODE_V2V, make_chain_handler
from gradio_ui.i18n import LABELS
from gradio_ui.ltx_chain import plan_ltx_chain
from gradio_ui.presets import CHAIN_MAX_CLIPS, KF_MAX_SLOTS
from test_gradio_h3_chain import (
    H3_SCOPE,
    _accepted,
    _activate,
    _ckf_values,
    _dep,
    _file,
    _form,
    _metadata,
    _png,
)
from test_gradio_ltx_batch_i2v_long import ROW_IMAGE, _ui_bodies
from test_gradio_ltx_chain import _form as _ltx_form
from test_gradio_ltx_chain import _handler_call
from test_gradio_ltx_chain import _values as _ltx_values

_BASE = "http://testserver"
EN = LABELS["en"]
_CLIP_LABELS = [EN[f"clip{n}"] for n in range(1, CHAIN_MAX_CLIPS + 1)]


@pytest.fixture(scope="module")
def demo():
    return build_ui(_BASE, api_key=None)


def _keyframes_of(demo, family):
    return demo.ltx_chain_keyframes if family == "ltx" else demo.h3_chain.keyframes


def _press(demo, family, rows=(), clips=(1, 2)) -> tuple[list, list, dict | None]:
    """The tab's generate button with ``rows`` in the keyframe rows (from row 1,
    by field name) and only ``clips`` in use, every other control as the page
    opens it: ``(yields, uploaded file names, body)``. An upload answers
    ``id:<file name>``, the send 409."""
    dep = _dep(demo, "chain_dispatch" if family == "ltx" else "h3_chain_generate")
    values = {c._id: getattr(c, "value", None) for c in dep.inputs}
    values[dep.inputs[0]._id] = "a cat"
    for c in dep.inputs:
        if isinstance(c, gr.Checkbox) and c.label in _CLIP_LABELS:
            values[c._id] = _CLIP_LABELS.index(c.label) + 1 in clips
    for controls, row in zip(_keyframes_of(demo, family).rows, rows):
        values.update({c._id: row[name] for name, c in controls.items() if name in row})
    if family == "h3":
        scope = next(c for c in dep.inputs if isinstance(c, gr.State))
        values[scope._id] = H3_SCOPE
    uploads, bodies = [], []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/upload/image"):
            name = re.search(rb'filename="([^"]+)"', request.read()).group(1).decode()
            uploads.append(name)
            return httpx.Response(200, json={"image_id": f"id:{name}"})
        bodies.append(json.loads(request.read()))
        return httpx.Response(409, json={})

    demo.api._client = httpx.Client(transport=httpx.MockTransport(handler))
    yields = list(dep.fn(*[values[c._id] for c in dep.inputs]))
    return yields, uploads, bodies[0] if bodies else None


# ------------------------------------------------------- 1. where they go ---


@pytest.mark.parametrize("family", ["ltx", "h3"])
def test_1_each_image_goes_on_its_clip_in_row_order_and_a_file_goes_up_once(
        demo, tmp_path, family):
    a, b = _png(tmp_path / "a.png"), _png(tmp_path / "b.png")
    # Clip 2 is off, so Clip 3 is the request's second clip. Row 2 has no image.
    clips = (1, 3, 4)
    yields, uploads, body = _press(demo, family, [
        {"clip": 3, "image": b, "frame": 40, "strength": 0.5},
        {"clip": 3},
        {"clip": 1, "image": a},
        {"clip": 3, "image": a, "frame": None, "strength": None},
    ], clips)

    def keyframe(name, frame, strength):
        # MiniMax H3 has no keyframe strength.
        return {"image_id": f"id:{name}", "frame_idx": frame,
                **({"strength": strength} if family == "ltx" else {})}

    assert [c.pop("conditioning_images", None) for c in body["clips"]] == [
        [keyframe("a.png", 0, 0.8)],
        [keyframe("b.png", 40, 0.5), keyframe("a.png", 0, 0.8)],
        None]
    # By clip, then by row; a.png once for its two rows.
    assert uploads == ["a.png", "b.png"]
    assert [y[0] for y in yields[:2]] == [
        EN["msg_uploading_keyframe"].format(i=i, n=2) for i in (1, 2)]
    # The rest is the body without an image.
    _yields, none, plain = _press(demo, family, (), clips)
    assert none == [] and json.dumps(body) == json.dumps(plain)


# ------------------------------------------------- 2. taken by the server ---


@pytest.mark.parametrize("base_model, first_new", [("LTX23", 17), ("LTX25", 17),
                                                   ("MiniMaxH3", 22)])
def test_2_position_0_of_clip_2_lands_after_the_carried_over_frames(
        three_family_client, tmp_path, base_model, first_new):
    client = three_family_client
    if base_model != "LTX23":
        _activate(client, base_model)
    rows = [{"image": _png(tmp_path / "a.png")}, {"image": _png(tmp_path / "b.png")}]
    if base_model == "MiniMaxH3":
        _api, _job, meta = _accepted(client, keyframes=rows,
                                     slots=[{"frames": 56}, {"frames": 56}])
    else:
        args, kw = _handler_call(_ltx_values(
            clips=[{"frames": 49}, {"frames": 49}], width=384, height=256,
            keyframes=read_chain_keyframes(_ckf_values(CKF_FIELDS_LTX, rows), CKF_FIELDS_LTX)))
        out = list(make_chain_handler(ApiClient(_BASE, client=client))(
            *args, **kw, poll_interval=0.01))
        assert out[-1][0].startswith("Completed"), out[-1]
        meta = _metadata(client, out[-1][1])
    images = [c["conditioning_images"] for c in meta["request"]["clips"]]
    assert [[i["frame_idx"] for i in clip] for clip in images] == [[0], [first_new]]
    assert images[0][0]["image_id"] != images[1][0]["image_id"]


# ------------------------------------------------- 3. refused on the page ---


@pytest.mark.parametrize("family", ["ltx", "h3"])
def test_3_an_image_on_a_clip_not_in_use_is_refused_and_nothing_is_sent(demo, tmp_path, family):
    image = _png(tmp_path / "a.png")
    with pytest.warns(UserWarning):
        yields, uploads, body = _press(demo, family, [
            {"clip": 1, "image": image}, {}, {"clip": 5, "image": image}])
    assert yields == [(EN["ckf_msg_clip_unused"].format(row=3, clip=5), "", None)]
    assert uploads == [] and body is None


def test_3_ltx_v2v_refuses_an_image_on_the_first_clip_in_use_only(tmp_path):
    def plan(clip):
        values = _ltx_values(
            clips=[{}, {}, {}], mode=MODE_V2V, src_video=_file(tmp_path / "src.mp4"),
            keyframes=[{"row": 1, "clip": clip, "path": "a.png", "frame": 0, "strength": 0.8}])
        values["slots"][0] = (False, "", 121)          # Clip 2 is the first in use
        return plan_ltx_chain(_ltx_form(values))

    assert plan(2) == (None, EN["v2v_msg_image_conflict"])
    planned, err = plan(3)
    assert err is None
    assert [[k["clip"] for k in c["keyframes"]] for c in planned["clips"]] == [[], [3]]


# ----------------------------------------------------- 4. the ± buttons ---


@pytest.mark.parametrize("family", ["ltx", "h3"])
def test_4_minus_takes_the_hidden_rows_image_out(demo, family):
    c = _keyframes_of(demo, family)
    (dep,) = [d for d in demo.fns.values() if (c.minus_btn._id, "click") in d.targets]
    images = [row["image"] for row in c.rows[1:]]
    assert list(dep.outputs) == [c.open_count, *c.extra_rows, *images, c.minus_btn,
                                 c.plus_btn, c.counter_md]
    assert [r.visible for r in c.extra_rows] == [False] * (CKF_ROWS - 1)
    assert [row["clip"].value for row in c.rows] == list(range(1, CKF_ROWS + 1))
    assert all(row["frame"].minimum is None for row in c.rows)

    keep = {"__type__": "update"}

    def step(name, count):
        """(the new count, the rows and images written by row number, the
        buttons and the counter)"""
        new_count, *out = c.fns[name](count)
        rows, pictures, rest = out[:CKF_ROWS - 1], out[CKF_ROWS - 1:-3], out[-3:]
        assert len(pictures) == CKF_ROWS - 1
        return (new_count,
                {n: u["visible"] for n, u in enumerate(rows, start=2) if u != keep},
                {n: u["value"] for n, u in enumerate(pictures, start=2) if u != keep},
                [u.get("interactive", u.get("value")) for u in rest])

    # Only the row that changes is written.
    assert step("step_plus", 2) == (3, {3: True}, {}, [True, True, f"3/{CKF_ROWS}"])
    assert step("step_minus", 3) == (2, {3: False}, {3: None}, [True, True, f"2/{CKF_ROWS}"])
    assert step("step_minus", 2) == (1, {2: False}, {2: None}, [False, True, f"1/{CKF_ROWS}"])
    # The last row: ＋ greys out.
    assert step("step_plus", 23) == (24, {24: True}, {}, [True, False, "24/24"])


# ------------------------------------------- 5. MiniMax H3's comfort guide ---


def test_5_the_h3_guide_counts_each_clips_own_images():
    cfg = {"limits": {"max_num_frames": 481, "comfort_budgets": {"h3": {
        "spatial_factor": 32, "temporal_factor": 8, "rows": [], "single_rows_budget": 219516}}}}

    def guide(rows=(), **head):
        form = _form(head={"width": 1920, "height": 1088, **head}, keyframes=rows)
        text = chain_summary(form, plan_h3_chain(form), cfg, "en")[1]
        return [int(n) for n in re.findall(r"guide: (\d+) frames", text)]

    on_1, on_2 = {"clip": 1, "image": "a.png"}, {"clip": 2, "image": "b.png"}
    assert guide() == [362, 362]
    assert guide([on_2]) == [362, 345]
    assert guide([on_2] * 4) == [362, 328]
    # With an opening video the first clip takes no image.
    assert guide([on_1, on_2]) == [345, 345]
    assert guide([on_1, on_2], start_video="s.mp4") == [362, 345]


# ------------------------------------------------------- 6. the batches ---


def test_6_batch_i2v_long_sends_only_its_own_image(tmp_path):
    start = _png(tmp_path / "start.png")
    tab, row, tab_uploads, uploads = _ui_bodies(tmp_path, **{"ckf:clip": 2, "ckf:image": start})
    assert tab_uploads == [("image", "start.png")] and uploads == [("image", "a.png")]
    assert [c.get("conditioning_images") for c in tab["clips"]] == [
        None, [{"image_id": "img-1", "frame_idx": 0, "strength": 0.8}]]
    assert [c.get("conditioning_images") for c in row["clips"]] == [[ROW_IMAGE], None]


def test_6_h3_batch_chained_sends_only_its_own_image(tmp_path):
    """Nor does an image on a clip that is not in use (Clip 5) stop the batch."""
    server = h3bc._Server()
    screen = _png(tmp_path / "screen.png")
    _lines, rows = h3bc._start(
        server, h3bc._batch(h3bc._dir(tmp_path / "in", "r.png")),
        keyframes=[{"clip": n, "image": screen} for n in (1, 2, 5)])
    assert [r.stat for r in rows] == [h3bc.STAT_DONE], [r.error for r in rows]
    assert server.uploads == [("image", "r.png")]
    (body,) = server.sends
    assert [c.get("conditioning_images") for c in body["clips"]] == [
        [{"image_id": "ima-1", "frame_idx": 0}], None]


# ------------------------------------------------- 7. the file as it is ---


def test_7_the_page_hands_a_keyframe_image_over_as_the_file_it_is(demo, tmp_path):
    """The Generate tab's rows and both chain tabs': an image that is not RGB
    is not re-encoded."""
    source = tmp_path / "cmyk.jpg"
    Image.new("CMYK", (32, 32), (10, 80, 120, 30)).save(source)
    pictures = [c for c in demo.blocks.values()
                if isinstance(c, gr.Image) and c.label == EN["lbl_kf_image"]]
    assert len(pictures) == KF_MAX_SLOTS + 2 * CKF_ROWS
    for picture in pictures:
        sent = picture.preprocess(ImageData(path=str(source), orig_name="cmyk.jpg"))
        with open(sent, "rb") as f:
            assert f.read() == source.read_bytes()
