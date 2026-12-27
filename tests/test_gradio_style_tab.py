"""Style LoRA tab (S2): gallery build from GET /loras (style-only), reload, and
the gallery-select -> prompt append. Mock transport only; the demo closures are
exposed on the Blocks (mirrors demo.on_page_load) so they run without a server.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from gradio_ui import build_style_gallery, build_ui, style_lora_names
from gradio_ui.api_client import ApiClient
from gradio_ui.i18n import LABELS
from test_gradio_h3_chain import _lang_state

BASE = "http://127.0.0.1:8000"

_LORAS = [
    {"name": "neon-city", "kind": "style", "has_thumbnail": True,
     "exists": True, "source": "scan"},
    {"name": "portrait", "kind": "style", "has_thumbnail": False,
     "exists": True, "source": "scan"},
    {"name": "canny-control", "kind": "control", "has_thumbnail": False,
     "exists": True, "source": "config"},
]


# --------------------------------------------------------------------------- #
# Pure builders.
# --------------------------------------------------------------------------- #
def test_build_style_gallery_style_only_with_thumbnail_and_placeholder():
    items = build_style_gallery(_LORAS, BASE)
    # Control lora is filtered out; two style entries remain, in order.
    assert len(items) == 2
    (img0, cap0), (img1, cap1) = items
    assert cap0 == "neon-city" and cap1 == "portrait"
    assert img0 == f"{BASE}/api/v1/loras/neon-city/thumbnail"
    assert isinstance(img1, np.ndarray)  # placeholder for no-thumbnail entry


def test_style_lora_names_matches_gallery_order():
    assert style_lora_names(_LORAS) == ["neon-city", "portrait"]


def test_build_style_gallery_strips_trailing_slash_in_base():
    items = build_style_gallery(
        [{"name": "neon-city", "kind": "style", "has_thumbnail": True}],
        "http://x:1/")
    assert items[0][0] == "http://x:1/api/v1/loras/neon-city/thumbnail"


def test_build_style_gallery_empty_and_none():
    assert build_style_gallery([], BASE) == []
    assert build_style_gallery(None, BASE) == []


# --------------------------------------------------------------------------- #
# Demo closures over a mock transport.
# --------------------------------------------------------------------------- #
def _mock_demo(handler):
    demo = build_ui(BASE, api_key=None)
    demo.api._client = httpx.Client(transport=httpx.MockTransport(handler))
    return demo


def test_load_style_gallery_builds_from_list():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/loras"
        return httpx.Response(200, json={"loras": _LORAS})

    demo = _mock_demo(handler)
    gallery_update, loras = demo.load_style_gallery("en", [])
    assert loras == _LORAS
    value = gallery_update["value"]
    assert [cap for _img, cap in value] == ["neon-city", "portrait"]


def test_on_style_reload_calls_reload_then_list():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.url.path.endswith("/loras/reload"):
            return httpx.Response(200, json={"total": 3, "styles": 2, "controls": 1})
        return httpx.Response(200, json={"loras": _LORAS})

    demo = _mock_demo(handler)
    gallery_update, loras = demo.on_style_reload("en", [])
    assert ("POST", "/api/v1/loras/reload") in seen
    assert ("GET", "/api/v1/loras") in seen
    assert loras == _LORAS
    assert [cap for _img, cap in gallery_update["value"]] == ["neon-city", "portrait"]


def test_on_style_reload_keeps_state_on_failure():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"code": "BOOM"}})

    demo = _mock_demo(handler)
    _gallery_update, loras = demo.on_style_reload("en", _LORAS)
    assert loras is _LORAS  # unchanged on failure


def test_on_style_select_appends_token_to_prompt():
    demo = build_ui(BASE, api_key=None)
    evt = SimpleNamespace(index=1)
    upd = demo.on_style_select("a scene", _LORAS, "en", evt)
    assert upd["value"] == "a scene <lora:portrait:1.0>"


def test_on_style_select_from_empty_prompt():
    demo = build_ui(BASE, api_key=None)
    evt = SimpleNamespace(index=0)
    upd = demo.on_style_select("", _LORAS, "en", evt)
    assert upd["value"] == "<lora:neon-city:1.0>"


def test_on_style_select_out_of_range_is_noop():
    demo = build_ui(BASE, api_key=None)
    evt = SimpleNamespace(index=5)
    upd = demo.on_style_select("keep", _LORAS, "en", evt)
    # gr.update() with no value change -> no "value" key set.
    assert upd.get("value") is None


# --------------------------------------------------------------------------- #
# i18n coverage + language switch registration.
# --------------------------------------------------------------------------- #
def test_style_i18n_keys_present_both_langs():
    keys = ["tab_style_lora", "style_gallery_label", "style_reload_btn",
            "style_note", "style_added", "style_reload_done",
            "style_reload_failed", "style_list_failed",
            "lora_msg_unknown", "lora_warn_weight_clamp", "lora_msg_list_failed"]
    for k in keys:
        assert LABELS["en"].get(k), f"missing EN: {k}"
        assert LABELS["ja"].get(k), f"missing JA: {k}"


def test_style_note_is_registered_for_language_switch():
    demo = build_ui(BASE, api_key=None)
    updates = demo.switch_language("ja", None)
    note_ja = LABELS["ja"]["style_note"]
    assert any(u.get("value") == note_ja for u in updates)


# --------------------------------------------------------------------------- #
# 台帳 §1-104: the family-scoped list (unsupported caption, refresh on Load).
# --------------------------------------------------------------------------- #
_WITH_UNSUPPORTED = [
    {"name": "turbo", "kind": "style", "has_thumbnail": False, "supported": True},
    {"name": "odd", "kind": "style", "has_thumbnail": False, "supported": False,
     "unsupported_reason": "x"},
    # An older server sends no "supported": not marked.
    {"name": "legacy", "kind": "style", "has_thumbnail": False},
]


@pytest.mark.parametrize("lang, mark", [("en", "(unsupported)"), ("ja", "(非対応)")])
def test_unsupported_entries_are_marked_in_the_language_of_the_page(lang, mark):
    demo = _mock_demo(lambda request: httpx.Response(
        200, json={"loras": _WITH_UNSUPPORTED, "total": 3, "styles": 3, "controls": 0}))
    marked = ["turbo", f"odd {mark}", "legacy"]
    for build in (demo.load_style_gallery, demo.on_style_reload):
        gallery_update, loras = build(lang, [])
        assert [cap for _img, cap in gallery_update["value"]] == marked
    # The names stay bare (they are what the prompt token carries).
    assert style_lora_names(loras) == ["turbo", "odd", "legacy"]


def test_a_language_switch_rewrites_the_captions_without_a_request():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected request: {request.url.path}")

    demo = _mock_demo(handler)
    gallery = next(c for c, key, _attr in demo.label_registry if key == "style_gallery_label")
    lang_state = _lang_state(demo)
    (switch,) = [f for f in demo.fns.values() if list(f.outputs) == [gallery]
                 and (lang_state._id, "change") in f.targets]
    select = next(f for f in demo.fns.values() if (gallery._id, "select") in f.targets)
    # The list is the one a click on the gallery reads.
    assert list(switch.inputs) == [lang_state, select.inputs[1]]
    for lang, mark in (("ja", "(非対応)"), ("en", "(unsupported)")):
        captions = [cap for _img, cap in switch.fn(lang, _WITH_UNSUPPORTED)["value"]]
        assert captions == ["turbo", f"odd {mark}", "legacy"]


def test_model_load_chain_refreshes_the_style_gallery():
    import gradio as gr

    demo = build_ui(BASE, api_key=None)
    gallery = next(c for c in demo.blocks.values()
                   if isinstance(c, gr.Gallery)
                   and c.label == LABELS["en"]["style_gallery_label"])
    load_btn = next(c for c in demo.blocks.values()
                    if isinstance(c, gr.Button) and c.value == LABELS["en"]["model_btn_load"])
    fns = {dep._id: dep for dep in demo.fns.values()}
    chained = [dep for dep in fns.values()
               if dep.trigger_after is not None
               and any(out is gallery for out in dep.outputs)]
    assert len(chained) == 1
    # Walk the .then chain back to its root: the Load button's click.
    root = chained[0]
    while root.trigger_after is not None:
        root = fns[root.trigger_after]
    assert any(t[0] == load_btn._id and t[1] == "click" for t in root.targets)


def test_style_note_shows_how_to_change_only_the_audio():
    assert "<lora:name:1.0>" in LABELS["en"]["style_note"]
    assert "<lora:name:1.0:0.5>" in LABELS["en"]["style_note"]
    assert "<lora:名前:1.0>" in LABELS["ja"]["style_note"]
    assert "<lora:名前:1.0:0.5>" in LABELS["ja"]["style_note"]
