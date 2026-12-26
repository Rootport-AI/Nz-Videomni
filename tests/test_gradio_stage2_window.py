"""Clip Chain tab: the stage-2 window dropdown (§3-165).

Covers gradio_ui/comfort.py (window list, budget resolution, recommended size,
labels — pinned against the numbers the WebUI's
``shell/tokenBudget.ts`` gives), the chain payload's ``stage2_window`` key,
and the ui.py wiring whose argument layout the new input changed
(``chain_dispatch`` / ``on_chain_estimate`` / ``_make_chain_step`` /
``refresh_model_dropdowns``). MockTransport only — no server, no GPU.
"""

from __future__ import annotations

import json

import gradio as gr
import httpx
import pytest

import chain_math
from gradio_ui import build_ui
from gradio_ui.api_client import ApiClient
from gradio_ui.comfort import (
    STAGE2_WINDOW_CHOICES,
    build_stage2_window_choices,
    chain_comfort_size_16x9,
    effective_acceleration_fields,
    engine_info_from_models,
    resolve_chain_budget,
    stage2_window_choices_for,
    stage2_window_option_label,
    status_availability,
    weight_class_from_models,
)
from gradio_ui.handlers import make_chain_handler
from gradio_ui.i18n import LABELS
from gradio_ui.ltx_chain import CHAIN_EXTRA_DEFAULTS
from gradio_ui.presets import CHAIN_MAX_CLIPS, apply_chain_preset, chain_preset_warning
from test_gradio_h3_chain import LTX_KEYFRAME_DEFAULTS, _dep, _lang_state, _live

_BASE = "http://127.0.0.1:8000"

_ORDER = ["standard", "high_resolution", "w25", "w28", "w31", "w34", "w37",
          "w40", "w43", "w46", "w49", "w52", "w55", "w58", "w61"]

# Recommended 16:9 size per window at the 40,000 fallback, the former LTX 2.5
# budget 44,880 (the table of Docs/COMFORT_LIMIT_TABLE.md section 12.2) and the
# six served chain budgets (grid 64; section 1.1).
# Source: the WebUI's chainComfortSize16x9 (shell/tokenBudget.ts) re-computed
# in node for every point (40,000 / 44,880: 2026-09-25; the six served
# budgets: 2026-10-06) -- NOT this module's own output. The w25/w46/w61 rows
# at 40,000 and 44,880 are also the ones tokenBudget.test.ts pins.
_SIZES = {
    40000: {
        "standard": (1792, 1024), "high_resolution": (1920, 1088), "w25": (1664, 960),
        "w28": (1600, 896), "w31": (1472, 896), "w34": (1408, 832),
        "w37": (1344, 768), "w40": (1344, 704), "w43": (1280, 704),
        "w46": (1216, 704), "w49": (1216, 640), "w52": (1152, 640),
        "w55": (1088, 640), "w58": (1088, 640), "w61": (1088, 576),
    },
    44880: {
        "standard": (1920, 1088), "high_resolution": (2048, 1152), "w25": (1792, 1024),
        "w28": (1664, 960), "w31": (1600, 896), "w34": (1536, 832),
        "w37": (1472, 832), "w40": (1408, 768), "w43": (1344, 768),
        "w46": (1280, 768), "w49": (1280, 704), "w52": (1216, 704),
        "w55": (1216, 640), "w58": (1152, 640), "w61": (1152, 640),
    },
    32384: {
        "standard": (1600, 896), "high_resolution": (1728, 960), "w25": (1472, 896),
        "w28": (1408, 832), "w31": (1344, 768), "w34": (1280, 704),
        "w37": (1216, 704), "w40": (1152, 704), "w43": (1152, 640),
        "w46": (1088, 640), "w49": (1088, 576), "w52": (1024, 576),
        "w55": (1024, 576), "w58": (960, 576), "w61": (960, 512),
    },
    42240: {
        "standard": (1856, 1024), "high_resolution": (1984, 1088), "w25": (1728, 960),
        "w28": (1600, 960), "w31": (1536, 896), "w34": (1472, 832),
        "w37": (1408, 768), "w40": (1344, 768), "w43": (1280, 768),
        "w46": (1280, 704), "w49": (1216, 704), "w52": (1152, 704),
        "w55": (1152, 640), "w58": (1088, 640), "w61": (1088, 640),
    },
    40832: {
        "standard": (1792, 1024), "high_resolution": (1920, 1088), "w25": (1664, 960),
        "w28": (1600, 896), "w31": (1536, 832), "w34": (1472, 832),
        "w37": (1408, 768), "w40": (1344, 768), "w43": (1280, 704),
        "w46": (1216, 704), "w49": (1216, 640), "w52": (1152, 640),
        "w55": (1152, 640), "w58": (1088, 640), "w61": (1088, 576),
    },
    46376: {
        "standard": (1920, 1088), "high_resolution": (2048, 1216), "w25": (1792, 1024),
        "w28": (1728, 960), "w31": (1600, 896), "w34": (1536, 896),
        "w37": (1472, 832), "w40": (1408, 832), "w43": (1344, 768),
        "w46": (1344, 768), "w49": (1280, 704), "w52": (1216, 704),
        "w55": (1216, 704), "w58": (1152, 704), "w61": (1152, 640),
    },
    39424: {
        "standard": (1792, 1024), "high_resolution": (1920, 1088), "w25": (1664, 960),
        "w28": (1600, 896), "w31": (1472, 832), "w34": (1408, 832),
        "w37": (1344, 768), "w40": (1280, 768), "w43": (1280, 704),
        "w46": (1216, 704), "w49": (1152, 704), "w52": (1152, 640),
        "w55": (1088, 640), "w58": (1088, 576), "w61": (1024, 640),
    },
    43648: {
        "standard": (1856, 1088), "high_resolution": (1984, 1152), "w25": (1728, 1024),
        "w28": (1664, 896), "w31": (1600, 896), "w34": (1472, 832),
        "w37": (1408, 832), "w40": (1408, 768), "w43": (1344, 768),
        "w46": (1280, 704), "w49": (1216, 704), "w52": (1216, 704),
        "w55": (1152, 704), "w58": (1152, 640), "w61": (1088, 640),
    },
}

_LTX_ALL_ON = {
    "attention_backend": "sage", "block_swap_prefetch": True,
    "keep_resident": True, "fused_gguf_dequant_kernel": True,
    "vae_mode": "prune_vaed",
}

# A copy of the served table (the manifests' ``comfort`` blocks,
# scripts/manifests/10-ltx23.json / 20-ltx25.json; Docs/COMFORT_LIMIT_TABLE.md
# section 1.1) -- only the fields the resolver reads. Every row names a weight
# class; the ltx 4bit and q6k rows also need all five acceleration settings on.
_LIMITS = {
    "chain_comfort_token_budget": 40000,
    "comfort_budgets": {
        "ltx": {"rows": [
            {"requires": {"weight_class": "4bit", **_LTX_ALL_ON},
             "single_budget": 42840, "chain_budget": 42240},
            {"requires": {"weight_class": "8bit"},
             "single_budget": 32640, "chain_budget": 32384},
            {"requires": {"weight_class": "q6k", **_LTX_ALL_ON},
             "single_budget": 43200, "chain_budget": 40832},
        ]},
        "ltx25": {"rows": [
            {"requires": {"weight_class": "4bit"},
             "single_budget": 46920, "chain_budget": 46376},
            {"requires": {"weight_class": "8bit"},
             "single_budget": 38760, "chain_budget": 39424},
            {"requires": {"weight_class": "q6k"},
             "single_budget": 43344, "chain_budget": 43648},
        ]},
    },
}


def _fields(attention="sage", prefetch=True, keep=True, fused=True,
            vae="prune_vaed", kre=False, sage=None, prefetch_avail=None,
            weight_class=None):
    """The match fields as stage2_window_choices_for builds them: the six
    effective acceleration settings, plus ``weight_class`` when it is known."""
    fields = effective_acceleration_fields(attention, prefetch, keep, fused, vae, kre,
                                           sage_available=sage,
                                           prefetch_available=prefetch_avail)
    if weight_class:
        fields["weight_class"] = weight_class
    return fields


# --------------------------------------------------------------------------- #
# Window list
# --------------------------------------------------------------------------- #
def test_choices_are_the_chain_math_table_minus_full_length_in_order():
    assert list(STAGE2_WINDOW_CHOICES) == _ORDER
    assert "full_length" not in STAGE2_WINDOW_CHOICES
    assert list(STAGE2_WINDOW_CHOICES) == [
        n for n in chain_math.STAGE2_WINDOW_PRESETS if n != "full_length"]
    values = [v for _label, v in build_stage2_window_choices("en")]
    assert values == _ORDER


def test_dropdown_is_built_with_15_choices_and_standard_default():
    demo = build_ui(_BASE, api_key=None)
    dds = [c for c in demo.blocks.values()
           if isinstance(c, gr.Dropdown) and c.label == LABELS["en"]["lbl_stage2_window"]]
    assert len(dds) == 1
    dd = dds[0]
    assert dd.value == "standard"
    assert [v for _l, v in dd.choices] == _ORDER
    # Built before any /models: no engine name, the 40,000 fallback.
    assert dd.choices[0][0] == "22f (1792×1024)"
    assert dd.info == LABELS["en"]["info_stage2_window"]


# --------------------------------------------------------------------------- #
# Recommended size + label (must equal the WebUI)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("budget", sorted(_SIZES))
@pytest.mark.parametrize("window", _ORDER)
def test_recommended_size_matches_the_webui(budget, window):
    assert chain_comfort_size_16x9(window, budget) == _SIZES[budget][window]


@pytest.mark.parametrize("budget", sorted(_SIZES))
@pytest.mark.parametrize("window", _ORDER)
def test_label_matches_the_webui_template(budget, window):
    w, h = _SIZES[budget][window]
    frames = chain_math.STAGE2_WINDOW_PRESETS[window][0]
    assert stage2_window_option_label(
        window, LABELS["en"]["stage2_window_option"], "LTX 2.5", budget,
    ) == f"{frames}f (LTX 2.5 {w}×{h})"
    assert stage2_window_option_label(
        window, LABELS["ja"]["stage2_window_option"], "LTX 2.3", budget,
    ) == f"{frames}f（LTX 2.3 {w}×{h}）"


def test_label_representative_values():
    en = LABELS["en"]["stage2_window_option"]
    ja = LABELS["ja"]["stage2_window_option"]
    assert stage2_window_option_label("w46", ja, "LTX 2.5", 46376) == "46f（LTX 2.5 1344×768）"
    assert stage2_window_option_label("w46", en, "LTX 2.3", 40000) == "46f (LTX 2.3 1216×704)"
    assert stage2_window_option_label("w46", en, "LTX 2.3", 32384) == "46f (LTX 2.3 1088×640)"
    assert stage2_window_option_label("w61", en, "LTX 2.3", 40000) == "61f (LTX 2.3 1088×576)"
    assert stage2_window_option_label("w61", en, "LTX 2.5", 46376) == "61f (LTX 2.5 1152×640)"
    assert stage2_window_option_label("standard", en, "LTX 2.3", 40000) == "22f (LTX 2.3 1792×1024)"
    assert stage2_window_option_label("standard", en, "LTX 2.3", 42240) == "22f (LTX 2.3 1856×1024)"
    assert stage2_window_option_label("standard", en, "LTX 2.5", 46376) == "22f (LTX 2.5 1920×1088)"


def test_label_without_engine_drops_the_engine_placeholder():
    assert stage2_window_option_label(
        "w46", LABELS["en"]["stage2_window_option"], "", 40000) == "46f (1216×704)"
    assert stage2_window_option_label(
        "w46", LABELS["ja"]["stage2_window_option"], "", 40000) == "46f（1216×704）"


def test_label_is_frames_only_when_no_size_fits():
    # A budget too small for even one 64px step -> width or height 0.
    assert stage2_window_option_label(
        "w61", LABELS["en"]["stage2_window_option"], "LTX 2.5", 100) == "61f"


# --------------------------------------------------------------------------- #
# Budget resolution (comfortTable.resolveComfortRow + the ?? fallback)
# --------------------------------------------------------------------------- #
def test_budget_first_matching_row():
    # ltx: 4bit and q6k need all five on; 8bit matches on the weight class alone.
    assert resolve_chain_budget(_LIMITS, "ltx", _fields(weight_class="4bit")) == 42240
    assert resolve_chain_budget(_LIMITS, "ltx", _fields(weight_class="q6k")) == 40832
    assert resolve_chain_budget(_LIMITS, "ltx", _fields(weight_class="8bit")) == 32384
    assert resolve_chain_budget(
        _LIMITS, "ltx", _fields(attention="sdpa", vae="default", weight_class="8bit")) == 32384
    # ltx25: every row is the weight class alone.
    for weight_class, budget in (("4bit", 46376), ("8bit", 39424), ("q6k", 43648)):
        assert resolve_chain_budget(
            _LIMITS, "ltx25", _fields(attention="sdpa", weight_class=weight_class)) == budget


def test_budget_no_matching_row_falls_back_to_scalar():
    # ltx 4bit / q6k with an acceleration setting off: no row (the default
    # configuration has no row) -> the scalar.
    assert resolve_chain_budget(
        _LIMITS, "ltx", _fields(vae="default", weight_class="4bit")) == 40000
    assert resolve_chain_budget(
        _LIMITS, "ltx", _fields(vae="default", weight_class="q6k")) == 40000
    limits = dict(_LIMITS, chain_comfort_token_budget=38000)
    assert resolve_chain_budget(
        limits, "ltx", _fields(vae="default", weight_class="4bit")) == 38000


def test_budget_unknown_weight_class_falls_back_to_scalar():
    # No weight class in the match fields (the server could not tell, or an
    # older server): every row names one, so none matches -- even all-on.
    for family in ("ltx", "ltx25"):
        assert resolve_chain_budget(_LIMITS, family, _fields()) == 40000
        assert resolve_chain_budget(_LIMITS, family, _fields(attention="sdpa")) == 40000
    # An unknown weight class name does not match either.
    assert resolve_chain_budget(_LIMITS, "ltx25", _fields(weight_class="q8")) == 40000


def test_budget_unknown_engine_or_no_table_falls_back_to_scalar():
    limits = dict(_LIMITS, chain_comfort_token_budget=38000)
    assert resolve_chain_budget(limits, "", _fields()) == 38000
    assert resolve_chain_budget(limits, "other_engine", _fields()) == 38000
    assert resolve_chain_budget({"chain_comfort_token_budget": 38000}, "ltx25",
                                _fields()) == 38000


def test_budget_unusable_numbers_fall_back_to_40000():
    assert resolve_chain_budget(None, "ltx", _fields()) == 40000
    assert resolve_chain_budget({"chain_comfort_token_budget": 0}, "ltx", _fields()) == 40000
    limits = {"comfort_budgets": {"ltx25": {"rows": [{"requires": {}, "chain_budget": -1}]}}}
    assert resolve_chain_budget(limits, "ltx25", _fields()) == 40000


def test_budget_sage_availability_is_folded_in():
    # sage chosen but the server says it is not installed -> runs as sdpa ->
    # the all-on row no longer matches.
    assert resolve_chain_budget(
        _LIMITS, "ltx", _fields(sage=False, weight_class="4bit")) == 40000
    # unknown (no /status yet) counts as available.
    assert resolve_chain_budget(
        _LIMITS, "ltx", _fields(sage=None, weight_class="4bit")) == 42240
    assert resolve_chain_budget(
        _LIMITS, "ltx", _fields(sage=True, weight_class="4bit")) == 42240


def test_keep_resident_is_folded_off_without_prefetch():
    assert _fields(prefetch=False)["keep_resident"] is False
    assert _fields(prefetch_avail=False)["keep_resident"] is False
    assert _fields(prefetch_avail=None)["keep_resident"] is True
    assert resolve_chain_budget(
        _LIMITS, "ltx", _fields(prefetch_avail=False, weight_class="4bit")) == 40000


def test_engine_and_status_readers():
    models = {"active_base_model": "LTX25", "base_models": [
        {"id": "LTX23", "engine_family": "ltx", "display_name": "LTX 2.3"},
        {"id": "LTX25", "engine_family": "ltx25", "display_name": "LTX 2.5"},
    ]}
    assert engine_info_from_models(models) == ("ltx25", "LTX 2.5")
    assert engine_info_from_models({}) == ("", "")
    assert engine_info_from_models(None) == ("", "")
    assert status_availability({"acceleration": {
        "sage_available": False, "block_swap_prefetch_available": True}}) == (False, True)
    assert status_availability({}) == (None, None)


def test_weight_class_reader():
    models = {"active_base_model": "LTX23", "base_models": [
        {"id": "LTX23", "engine_family": "ltx", "transformer_weight_class": "8bit"},
        {"id": "LTX25", "engine_family": "ltx25", "transformer_weight_class": None},
    ]}
    # The active base model's value.
    assert weight_class_from_models(models) == "8bit"
    # null from the server (could not tell) -> "".
    assert weight_class_from_models(dict(models, active_base_model="LTX25")) == ""
    # No entry for the active base model / no active base / no response -> "".
    assert weight_class_from_models(dict(models, active_base_model="LTX99")) == ""
    assert weight_class_from_models(dict(models, active_base_model="")) == ""
    assert weight_class_from_models({}) == ""
    assert weight_class_from_models(None) == ""
    # An older server without the field -> "".
    assert weight_class_from_models({"active_base_model": "LTX23", "base_models": [
        {"id": "LTX23", "engine_family": "ltx"}]}) == ""


def _labels(lang, state, *accel):
    return dict((v, lab) for lab, v in stage2_window_choices_for(
        lang, {"limits": _LIMITS}, state, *accel))


def test_choices_for_follow_engine_weight_class_and_acceleration():
    all_on = ("sage", True, True, True, "prune_vaed", False)
    default = ("sage", True, False, True, "default", False)
    ltx25 = {"engine_family": "ltx25", "engine_label": "LTX 2.5"}
    ltx = {"engine_family": "ltx", "engine_label": "LTX 2.3"}
    # LTX 2.5 4bit (46,376) with the default configuration.
    labels = _labels("ja", dict(ltx25, weight_class="4bit"), *default)
    assert labels["w46"] == "46f（LTX 2.5 1344×768）"
    # LTX 2.3 4bit all-on -> 42,240; 8bit -> 32,384 whatever the settings.
    labels = _labels("en", dict(ltx, weight_class="4bit"), *all_on)
    assert labels["w46"] == "46f (LTX 2.3 1280×704)"
    assert labels["w61"] == "61f (LTX 2.3 1088×640)"
    labels = _labels("en", dict(ltx, weight_class="8bit"), *default)
    assert labels["w46"] == "46f (LTX 2.3 1088×640)"
    # LTX 2.3 4bit with the default VAE, or no weight class at all -> the
    # 40,000 scalar.
    for state, accel in ((dict(ltx, weight_class="4bit"), default),
                         (dict(ltx, weight_class=""), all_on),
                         (ltx, all_on)):
        labels = _labels("en", state, *accel)
        assert labels["w46"] == "46f (LTX 2.3 1216×704)"
        assert labels["w61"] == "61f (LTX 2.3 1088×576)"


# --------------------------------------------------------------------------- #
# Payload
# --------------------------------------------------------------------------- #
def _chain_args(clips=2):
    args = ["Base prompt", "", 1280, 768, False, 0, 0, 24.0, -1, 3, 0.5]
    for i in range(24):
        args.extend([i < clips, "", 121])
    args.extend([None, None, None, None, "none", None, 73, False,
                 False, 11.0, 2.5, 0.25, "nag", 1.5, None])
    return args


def _capture_chain(**kwargs):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(409, json={"error": "busy"})

    api = ApiClient("http://test", api_key=None,
                    client=httpx.Client(transport=httpx.MockTransport(handler)))
    list(make_chain_handler(api)(*_chain_args(), **kwargs))
    return captured


def test_payload_omits_the_default_window():
    assert "stage2_window" not in _capture_chain()
    assert "stage2_window" not in _capture_chain(stage2_window="standard")
    assert "stage2_window" not in _capture_chain(stage2_window=None)


def test_payload_carries_a_non_default_window_last():
    captured = _capture_chain(stage2_window="w46")
    assert captured["stage2_window"] == "w46"
    assert list(captured)[-1] == "stage2_window"
    assert _capture_chain(stage2_window="high_resolution")["stage2_window"] == "high_resolution"


def test_precheck_receives_the_selected_window(monkeypatch):
    # The handler forwards the window to check_chain_total as a KEYWORD after
    # lang (validation.py's argument-order note), so the precheck runs the
    # geometry the request will carry.
    import gradio_ui.handlers as handlers
    seen = {}

    def fake_check(clip_frames, fps, kv, lang, **kwargs):
        seen.update(kwargs)
        return "stop here"

    monkeypatch.setattr(handlers, "check_chain_total", fake_check)
    api = ApiClient("http://test", api_key=None, client=httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(500))))
    list(make_chain_handler(api)(*_chain_args(), stage2_window="w46"))
    assert seen["stage2_window"] == "w46"


# --------------------------------------------------------------------------- #
# Presets (stage2_window as a keyword after lang)
# --------------------------------------------------------------------------- #
def test_apply_chain_preset_and_warning_accept_the_window():
    cfg = {"generation_presets": {"huge": {"width": 999, "height": 999, "num_frames": 1000}}}
    full = apply_chain_preset("huge", cfg, enabled_flags=[True] * 24, lang="en",
                              stage2_window="w46")
    assert len(full) == 6 + CHAIN_MAX_CLIPS + 1
    warn = chain_preset_warning("huge", cfg, enabled_flags=[True] * 24, lang="en",
                                stage2_window="w46")
    assert warn == full[-1]
    assert warn["visible"] is True


# --------------------------------------------------------------------------- #
# ui.py wiring
# --------------------------------------------------------------------------- #
def _dropdown(demo):
    return next(c for c in demo.blocks.values()
                if isinstance(c, gr.Dropdown)
                and c.label == LABELS["en"]["lbl_stage2_window"])


def test_chain_stage2_window_is_the_last_chain_input():
    demo = build_ui(_BASE, api_key=None)
    dd = _dropdown(demo)
    deps = [d for d in demo.fns.values()
            if getattr(d.fn, "__name__", "") == "chain_dispatch"]
    assert len(deps) == 1
    # Without the tab's extras block (the end source, reference video and
    # A2V controls) and its keyframe rows, taken off the end first.
    ins = list(deps[0].inputs)[:-len(CHAIN_EXTRA_DEFAULTS) - len(LTX_KEYFRAME_DEFAULTS)]
    # The last chain-only input; only the three Spark-H3 controls, the
    # "Text encoder conditioning cache" checkbox and the three Dynamic
    # Prompts checkboxes (appended after it) follow.
    assert ins[-8] is dd
    assert ins[-9].label == LABELS["en"]["output_lbl_embed_mp4_metadata"]
    assert [c.label for c in ins[-7:]] == [
        LABELS["en"]["accel_lbl_spark_h3"], LABELS["en"]["accel_lbl_spark_h3_ratio"],
        LABELS["en"]["accel_lbl_spark_h3_full_steps"],
        LABELS["en"]["accel_lbl_keep_text_conditioning"],
        LABELS["en"]["dp_lbl_enabled"], LABELS["en"]["dp_lbl_link_seed"],
        LABELS["en"]["dp_lbl_write_template"]]


def test_chain_dispatch_forwards_the_trailing_values_as_keywords():
    demo = build_ui(_BASE, api_key=None)
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(409, json={"error": "busy"})

    demo.api._client = httpx.Client(transport=httpx.MockTransport(handler))
    # _chain_args minus the positional src_audio (ui.py does not wire it
    # positionally), then
    # the 15 keyword-forwarded trailing values in wiring order (the
    # "Text encoder conditioning cache" checkbox, off here, then the three
    # Dynamic Prompts checkboxes at the server's defaults), then the tab's
    # extras block and keyframe rows at their defaults.
    args = _chain_args()[:-1] + ["sdpa", False, True, False, "prune_vaed", True,
                                 False, "w61", True, 13, 1, False, False, False, True,
                                 *CHAIN_EXTRA_DEFAULTS.values(), *LTX_KEYFRAME_DEFAULTS]
    list(demo.chain_dispatch(*args))
    assert captured["spark_h3"] is True
    assert captured["spark_h3_topk_ratio"] == 0.13
    assert captured["spark_h3_full_steps"] == 1
    assert captured["attention_backend"] == "sdpa"
    assert captured["block_swap_prefetch"] is False
    assert captured["keep_resident"] is True
    assert captured["fused_gguf_dequant_kernel"] is False
    assert captured["vae_mode"] == "prune_vaed"
    assert captured["keep_resident_embeddings"] is True
    assert captured["embed_mp4_metadata"] is False
    assert captured["stage2_window"] == "w61"
    assert "keep_text_conditioning" not in captured


def test_chain_estimate_and_step_take_the_window_before_the_slots():
    demo = build_ui(_BASE, api_key=None)
    dd = _dropdown(demo)
    enabled = [True, True] + [False] * (CHAIN_MAX_CLIPS - 2)
    frames = [121] * CHAIN_MAX_CLIPS
    for window in ("standard", "w61"):
        out = demo.on_chain_estimate(2, "en", 24, 3, window, *enabled, *frames)
        assert out["value"]
    step = demo.make_chain_step(+1)(2, "en", 24, 3, "w46", *enabled, *frames)
    assert step[0] == 3
    # Every estimate / step wiring feeds the window at position 4 (right
    # before the 24 enabled flags + 24 frame counts).
    wired = [dep for dep in demo.fns.values()
             if getattr(dep.fn, "__name__", "") in ("on_chain_estimate", "handler")
             and len(dep.inputs) == 5 + 2 * CHAIN_MAX_CLIPS]
    # 48 slot fields + fps + overlap + preset .then + language switch for the
    # estimate, and the two ± buttons (the window's own wiring is
    # test_window_change_refreshes_estimate_and_preset_warning's).
    assert len(wired) >= 2 * CHAIN_MAX_CLIPS + 2
    assert {getattr(d.fn, "__name__", "") for d in wired} == {"on_chain_estimate", "handler"}
    for dep in wired:
        assert dep.inputs[4] is dd


def test_window_preset_warning_handler_runs():
    # Regression: the handler must call the presets FUNCTION, not the
    # same-named gr.Markdown inside build_ui ("'Markdown' object is not
    # callable").
    demo = build_ui(_BASE, api_key=None)
    out = demo.on_chain_window_preset_warning(
        "none", {}, *[True] * CHAIN_MAX_CLIPS, 24.0, 3, "en", "w46")
    assert isinstance(out, dict) and out.get("__type__") == "update"
    assert "visible" in out


def test_window_change_refreshes_estimate_and_preset_warning():
    demo = build_ui(_BASE, api_key=None)
    dd = _dropdown(demo)
    estimate = next(d for d in demo.fns.values()
                    if getattr(d.fn, "__name__", "") == "on_chain_estimate")
    (line,) = estimate.outputs
    warning = list(_dep(demo, "on_chain_preset_change").outputs)[-1]
    (dep,) = [d for d in demo.fns.values() if (dd._id, "change") in d.targets]
    live, call = _live(demo, line, warning)
    assert dep is live
    # Both from the values on the screen, with the window that was picked.
    fps = estimate.inputs[2]
    cfg = {"limits": _LIMITS}
    preset, config, *_rest = live.inputs[len(estimate.inputs):]
    sent = {dd: "w61", fps: 30, _lang_state(demo): "ja", config: cfg}
    got_line, got_warning = call(sent)
    assert got_line == demo.on_chain_estimate(
        *(sent.get(c, c.value) for c in estimate.inputs))
    enabled = [c.value for c in estimate.inputs[5:5 + CHAIN_MAX_CLIPS]]
    assert got_warning == demo.on_chain_window_preset_warning(
        preset.value, cfg, *enabled, 30, 3, "ja", "w61")


def test_labels_are_rebuilt_on_engine_config_accel_and_language_changes():
    demo = build_ui(_BASE, api_key=None)
    # ONE wiring, on config_state + chain_engine_state + the 6 acceleration
    # controls + lang_state (the batch A2V scan takes the same ones).
    dep, call = _live(demo, _dropdown(demo))
    *_own, config, lang, _scope, engine, a1, a2, a3, a4, a5, a6 = _dep(
        demo, "on_batch_set_audios").inputs
    assert lang is _lang_state(demo)
    inputs = [lang, config, engine, a1, a2, a3, a4, a5, a6]
    assert {(c._id, "change") for c in inputs} <= set(dep.targets)
    values = ("ja", {"limits": _LIMITS},
              {"engine_family": "ltx25", "engine_label": "LTX 2.5", "weight_class": "4bit"},
              "sage", True, False, True, "default", False)
    upd = call(dict(zip(inputs, values)))
    assert upd == demo.relabel_stage2_window(*values)
    assert dict((v, lab) for lab, v in upd["choices"])["w46"] == "46f（LTX 2.5 1344×768）"


def test_refresh_model_dropdowns_fills_the_engine_state():
    demo = build_ui(_BASE, api_key=None)
    models = {"active_base_model": "LTX25", "base_models": [
        {"id": "LTX23", "engine_family": "ltx", "display_name": "LTX 2.3", "active": False,
         "transformer_weight_class": None},
        {"id": "LTX25", "engine_family": "ltx25", "display_name": "LTX 2.5", "active": True,
         "transformer_weight_class": "8bit"},
    ]}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/status"):
            return httpx.Response(200, json={"acceleration": {
                "sage_available": False, "block_swap_prefetch_available": True}})
        return httpx.Response(200, json=models)

    demo.api._client = httpx.Client(transport=httpx.MockTransport(handler))
    updates = demo.refresh_model_dropdowns("en", warn=False)
    state = updates[5]   # base + 4 categories, then the engine State
    assert state == {"engine_family": "ltx25", "engine_label": "LTX 2.5",
                     "weight_class": "8bit",
                     "sage_available": False, "prefetch_available": True}
