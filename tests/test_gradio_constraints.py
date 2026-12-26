"""The Generate tab reads the loaded base model's GET /models ``constraints``
(MiniMax H3 stage 2, PLAN §3.3 / §3.6): sampling sliders, the shape precheck,
the width / height / frames labels and the LTX comfort guide. A server that
sends no ``constraints`` reads as the LTX rules, so LTX is unchanged.
MockTransport only -- no server, no GPU.
"""

from __future__ import annotations

import json
import re

import gradio as gr
import httpx

from gradio_ui.api_client import ApiClient
from gradio_ui.comfort import effective_acceleration_fields, single_ltx_comfort_frames
from gradio_ui.constraints import (
    LTX_CONSTRAINTS,
    active_scope,
    comfort_table_missing,
    field_labels,
    frame_rule,
    normalize_constraints,
    sampling_payload,
    single_scope_updates,
    single_shape_error,
)
from gradio_ui.handlers import make_generate_handler
from gradio_ui.i18n import LABELS
from gradio_ui.presets import KF_MAX_SLOTS
from gradio_ui.ui import build_spill_rows, build_ui

#: The H3 block exactly as PLAN §3.3 fixes it.
H3_CONSTRAINTS = {
    "num_frames": {"step": 17, "offset": 5, "min": 22, "max": 481},
    "dimension_multiple": 32,
    "frame_rate": {"min": 24, "max": 24},
    "sampling": {
        "num_inference_steps": {"min": 1, "max": 50, "step": 1, "default": 20},
        "shift_video": {"min": 1, "max": 20, "step": 0.1, "default": 12},
        "shift_audio": {"min": 1, "max": 20, "step": 0.1, "default": 3},
    },
}

LTX_SERVED = {
    "num_frames": {"step": 8, "offset": 1, "min": 9, "max": 481},
    "dimension_multiple": 64,
    "frame_rate": {"min": 1, "max": 60},
    "sampling": None,
}


def _models(active: str, *, with_constraints: bool = True) -> dict:
    entries = [
        {"id": "LTX23", "engine_family": "ltx", "display_name": "LTX 2.3",
         "constraints": LTX_SERVED},
        {"id": "MiniMaxH3", "engine_family": "h3", "display_name": "MiniMax H3",
         "constraints": H3_CONSTRAINTS},
    ]
    base_models = []
    for e in entries:
        e = dict(e, active=(e["id"] == active), unsupported_features=[])
        if not with_constraints:
            e.pop("constraints")
        base_models.append(e)
    return {"active_base_model": active, "base_models": base_models}


def _kf_args():
    return [(False, None, 0, 0.8)] * KF_MAX_SLOTS


def _capture_api(captured: dict) -> ApiClient:
    def handler(request: httpx.Request) -> httpx.Response:
        captured["calls"] = captured.get("calls", 0) + 1
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"job_id": "job-1"})
    return ApiClient("http://test", api_key=None,
                     client=httpx.Client(transport=httpx.MockTransport(handler)))


def _first(gen):
    first = next(gen)
    gen.close()
    return first


# ------------------------------------------------------------- reading ---


def test_no_constraints_reads_as_ltx():
    assert normalize_constraints(None) == LTX_CONSTRAINTS
    scope = active_scope(_models("LTX23", with_constraints=False))
    assert scope == {"engine_family": "ltx", "constraints": LTX_CONSTRAINTS}
    # Before the first GET /models: unknown family, LTX rules.
    assert active_scope(None)["engine_family"] == ""
    assert active_scope({})["constraints"] == LTX_CONSTRAINTS


def test_active_scope_reads_the_loaded_base_model():
    scope = active_scope(_models("MiniMaxH3"))
    assert scope["engine_family"] == "h3"
    assert scope["constraints"] == H3_CONSTRAINTS
    assert active_scope(_models("LTX23"))["constraints"] == LTX_SERVED


def test_incomplete_sampling_is_no_sliders():
    raw = dict(H3_CONSTRAINTS, sampling={"num_inference_steps":
                                         H3_CONSTRAINTS["sampling"]["num_inference_steps"]})
    assert normalize_constraints(raw)["sampling"] is None


def test_ltx_labels_are_the_static_strings():
    for lang in ("en", "ja"):
        labels = field_labels(LTX_CONSTRAINTS, lang)
        assert labels == {"width": LABELS[lang]["lbl_width"],
                          "height": LABELS[lang]["lbl_height"],
                          "frames": LABELS[lang]["lbl_frames"]}


def test_h3_labels_follow_the_grid():
    assert frame_rule(H3_CONSTRAINTS) == "17n+5"
    labels = field_labels(H3_CONSTRAINTS, "ja")
    assert labels["frames"] == "フレーム数 (17n+5)"
    assert labels["width"] == "幅 (32の倍数)"
    assert field_labels(H3_CONSTRAINTS, "en")["frames"] == "Frames (17n+5)"


# ------------------------------------------------------------ precheck ---


def test_shape_precheck_ltx_unchanged():
    assert single_shape_error(512, 320, 49, LTX_CONSTRAINTS) is None
    assert single_shape_error(500, 320, 49, LTX_CONSTRAINTS) is not None
    assert single_shape_error(512, 320, 50, LTX_CONSTRAINTS) is not None
    assert single_shape_error(512, 320, 489, LTX_CONSTRAINTS) is not None
    # 32 is not enough for LTX.
    assert single_shape_error(544, 320, 49, LTX_CONSTRAINTS) is not None


def test_shape_precheck_h3():
    assert single_shape_error(640, 384, 124, H3_CONSTRAINTS) is None
    assert single_shape_error(544, 352, 22, H3_CONSTRAINTS) is None
    # 49 (the LTX default) is not 17n+5; 5 is on the grid but below the min.
    assert single_shape_error(640, 384, 49, H3_CONSTRAINTS) is not None
    assert single_shape_error(640, 384, 5, H3_CONSTRAINTS) is not None
    assert single_shape_error(650, 384, 124, H3_CONSTRAINTS) is not None
    msg = single_shape_error(640, 384, 49, H3_CONSTRAINTS, "en")
    assert "17n+5" in msg and "22" in msg and "481" in msg


# ------------------------------------------------------------- payload ---


def test_sampling_payload():
    # No sliders: nothing is sent (the server writes the family default back).
    assert sampling_payload(LTX_CONSTRAINTS, 30, 5.0, 5.0) == {}
    assert sampling_payload(H3_CONSTRAINTS, 25.0, 10.5, 2.0) == {
        "num_inference_steps": 25, "shift_video": 10.5, "shift_audio": 2.0}
    # Unreadable slider values fall back to the served defaults.
    assert sampling_payload(H3_CONSTRAINTS, None, None, None) == {
        "num_inference_steps": 20, "shift_video": 12.0, "shift_audio": 3.0}


def test_generate_ltx_payload_carries_no_sampling_keys():
    captured: dict = {}
    generate = make_generate_handler(_capture_api(captured))
    _first(generate("p", "", _kf_args(), 512, 320, False, 0, 0, 49, 24.0, -1,
                    num_inference_steps=30, shift_video=5.0, shift_audio=5.0))
    body = captured["body"]
    assert "num_inference_steps" not in body
    assert body["guidance_scale"] == 1.0
    assert "shift_video" not in body and "shift_audio" not in body


def test_generate_with_a_stale_ltx_scope_sends_no_step_count():
    # Code review 2b, M-2: another client switched the server to H3 and this
    # page still holds the LTX scope. 73 frames at 512x320 passes both grids
    # (8n+1 and 17n+5); no fixed 8 may ride along, so the server applies the
    # loaded family's own default instead of silently running 8 steps.
    captured: dict = {}
    generate = make_generate_handler(_capture_api(captured))
    _first(generate("p", "", _kf_args(), 512, 320, False, 0, 0, 73, 24.0, -1))
    assert "num_inference_steps" not in captured["body"]


def test_generate_h3_payload_carries_the_three_sliders():
    captured: dict = {}
    generate = make_generate_handler(_capture_api(captured))
    _first(generate("p", "", _kf_args(), 640, 384, False, 0, 0, 124, 24.0, 42,
                    constraints=H3_CONSTRAINTS,
                    num_inference_steps=20, shift_video=12.0, shift_audio=3.0))
    body = captured["body"]
    assert body["num_frames"] == 124
    assert body["num_inference_steps"] == 20
    assert body["shift_video"] == 12.0
    assert body["shift_audio"] == 3.0


def test_generate_h3_precheck_rejects_ltx_grid_with_zero_calls():
    captured: dict = {}
    generate = make_generate_handler(_capture_api(captured))
    out = list(generate("p", "", _kf_args(), 640, 384, False, 0, 0, 49, 24.0, -1,
                        constraints=H3_CONSTRAINTS))
    assert captured.get("calls", 0) == 0
    assert len(out) == 1 and out[0][1] == "" and out[0][2] is None
    assert "17n+5" in out[0][0]


# ---------------------------------------------------------- UI updates ---


def test_scope_updates_h3_turns_the_sliders_live():
    steps, cfg, sv, sa, cap, w, h, nf = single_scope_updates(H3_CONSTRAINTS, "en")
    assert steps["interactive"] is True and steps["value"] == 20
    assert (steps["minimum"], steps["maximum"], steps["step"]) == (1, 50, 1)
    assert cfg["visible"] is False and cap["visible"] is False
    assert sv["visible"] is True and sv["value"] == 12 and sv["step"] == 0.1
    assert sa["visible"] is True and sa["value"] == 3
    assert nf["label"] == "Frames (17n+5)" and nf["step"] == 17
    assert w["step"] == 32 and h["step"] == 32


def test_scope_updates_ltx_is_the_fixed_look():
    steps, cfg, sv, sa, cap, w, h, nf = single_scope_updates(LTX_CONSTRAINTS, "en")
    assert steps["interactive"] is False and steps["value"] == 8
    assert cfg["visible"] is True and cap["visible"] is True
    assert sv["visible"] is False and sa["visible"] is False
    assert nf["label"] == LABELS["en"]["lbl_frames"] and nf["step"] == 8
    assert w["label"] == LABELS["en"]["lbl_width"] and w["step"] == 64


_DEFAULT_ACCEL = effective_acceleration_fields("sage", True, False, True, "default", False)


def _ltx_comfort(cfg, family):
    """The Generate tab's LTX comfort guide at 1280x768 (None = hidden)."""
    return single_ltx_comfort_frames(cfg["limits"], family, "", _DEFAULT_ACCEL,
                                     1280, 768, LTX_SERVED["num_frames"])


def test_ltx_comfort_guide_hidden_for_a_family_without_a_comfort_table():
    cfg = {"limits": {"spill_free_frames": {"1280x768": 257},
                      "comfort_budgets": {"ltx": {"rows": [{}]}}}}
    assert comfort_table_missing(cfg, "h3") is True
    assert comfort_table_missing(cfg, "ltx") is False
    # Unknown family / no comfort_budgets served: the LTX behaviour stays.
    assert comfort_table_missing(cfg, "") is False
    assert comfort_table_missing({"limits": {}}, "h3") is False
    # The empty row matches (no requires) and its missing budget falls back
    # to 44,880: 40*24 cells at 1280x768 -> n = 46 -> 8*45+1.
    assert _ltx_comfort(cfg, "ltx") == 361
    assert _ltx_comfort(cfg, "h3") is None


def test_ltx_comfort_guide_hidden_for_a_rows_line_family():
    # Without ``rows``, and as served (``model_dump`` fills ``rows: []``).
    for h3_profile in (
        {"single_rows_budget": 219516},
        {"spatial_factor": 32, "temporal_factor": 8, "rows": [],
         "outpaint_budget": None, "single_rows_budget": 219516},
    ):
        cfg = {"limits": {"spill_free_frames": {"1280x768": 257},
                          "comfort_budgets": {"h3": h3_profile}}}
        assert comfort_table_missing(cfg, "h3") is True
        assert _ltx_comfort(cfg, "h3") is None
        assert build_spill_rows(cfg, "h3") == []


def _is_ltx_table(rows, legacy_1280x768="257") -> bool:
    """The Settings comfort table for an LTX family: six rows of a resolution
    and seven cells, 1280x768 fourth with its spill_free_frames value first."""
    return (len(rows) == 6 and all(len(row) == 8 for row in rows)
            and rows[3][:2] == ["1280x768", legacy_1280x768])


def test_ltx_profile_served_with_a_null_rows_line_keeps_the_comfort_guide():
    """The server serves ``single_rows_budget: None`` on the LTX profiles too:
    the judgment is on the value, not on the key."""
    cfg = {"limits": {"spill_free_frames": {"1280x768": 257},
                      "comfort_budgets": {"ltx": {"rows": [{}], "single_rows_budget": None}}}}
    assert comfort_table_missing(cfg, "ltx") is False
    assert _ltx_comfort(cfg, "ltx") == 361
    assert _is_ltx_table(build_spill_rows(cfg, "ltx"))


# --------------------------------------------------------------- wiring ---


def _demo_with_models(models_json):
    demo = build_ui("http://127.0.0.1:8000", api_key=None)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/status"):
            return httpx.Response(200, json={})
        return httpx.Response(200, json=models_json)

    demo.api._client = httpx.Client(transport=httpx.MockTransport(handler))
    return demo


def test_refresh_fills_the_generate_scope_state():
    demo = _demo_with_models(_models("MiniMaxH3"))
    updates = demo.refresh_model_dropdowns("en", warn=False)
    scope = updates[6]   # base + 4 categories + engine State, then this one
    assert scope == {"engine_family": "h3", "constraints": H3_CONSTRAINTS}


def test_switch_language_keeps_the_h3_frames_label():
    demo = build_ui("http://127.0.0.1:8000", api_key=None)
    registry = demo.label_registry
    updates = demo.switch_language(
        "ja", {}, {"engine_family": "h3", "constraints": H3_CONSTRAINTS})
    frames_idx = next(i for i, (c, k, a) in enumerate(registry)
                      if k == "lbl_frames" and a == "label"
                      and getattr(c, "elem_id", None) == "gen_num_frames")
    assert updates[frames_idx]["label"] == "フレーム数 (17n+5)"
    # Without a scope (and for the Chain tab's own frame fields) the static
    # LTX label stays.
    updates = demo.switch_language("ja", {})
    assert updates[frames_idx]["label"] == LABELS["ja"]["lbl_frames"]


def test_scope_change_is_wired_to_the_sliders_and_the_labels_name_each_grid():
    demo = build_ui("http://127.0.0.1:8000", api_key=None)
    dep = next(d for d in demo.fns.values()
               if getattr(d.fn, "__name__", "") == "on_gen_scope_change")
    labels = [getattr(c, "label", None) for c in dep.outputs]
    for key in ("lbl_steps", "lbl_cfg", "lbl_shift_video", "lbl_shift_audio"):
        assert LABELS["en"][key] in labels
    assert any(isinstance(c, gr.Number) and c.elem_id == "gen_num_frames"
               for c in dep.outputs)
    # The page takes a field's step base from its step and the "n+<offset>" its
    # label names (ui.py _NUMBER_STEP_BASE_JS): the first value of the grid.
    outputs = list(dep.outputs)
    for lang in ("en", "ja"):
        for constraints in (LTX_CONSTRAINTS, H3_CONSTRAINTS):
            updates = dep.fn({"engine_family": "", "constraints": constraints}, lang, "off")
            for elem_id, first in (("gen_width", constraints["dimension_multiple"]),
                                   ("gen_height", constraints["dimension_multiple"]),
                                   ("gen_num_frames", constraints["num_frames"]["min"])):
                field = next(c for c in outputs if getattr(c, "elem_id", None) == elem_id)
                update = updates[outputs.index(field)]
                offset = re.search(r"n\+(\d+)", update["label"])
                assert update["step"] + (int(offset[1]) if offset else 0) == first


def test_dispatch_hands_scope_and_sliders_to_generate():
    demo = build_ui("http://127.0.0.1:8000", api_key=None)
    dep = next(d for d in demo.fns.values()
               if getattr(d.fn, "__name__", "") == "dispatch")
    ins = list(dep.inputs)
    labels = [getattr(c, "label", None) for c in ins]
    i_steps = labels.index(LABELS["en"]["lbl_steps"])
    assert isinstance(ins[i_steps - 1], gr.State)          # gen_scope_state
    assert labels[i_steps + 1] == LABELS["en"]["lbl_shift_video"]
    assert labels[i_steps + 2] == LABELS["en"]["lbl_shift_audio"]


# ----------------------------------------- Settings comfort-limit table ---


def test_settings_spill_table_follows_the_comfort_table():
    from gradio_ui.ui import build_spill_rows

    cfg = {"limits": {"spill_free_frames": {"1280x768": 257},
                      "comfort_budgets": {"ltx": {"rows": [{}]}}}}
    assert _is_ltx_table(build_spill_rows(cfg, "ltx"))
    # Both LTX families see the same table.
    assert build_spill_rows(cfg, "ltx25") == build_spill_rows(cfg, "ltx")
    assert build_spill_rows(cfg, "h3") == []
    # Unknown family / no family argument: no table, as in the WebUI
    # (comfortDisplayTableFor("") is null).
    assert build_spill_rows(cfg) == []
    assert build_spill_rows(cfg, "") == []


_SPILL_CFG = {"limits": {"spill_free_frames": {"1280x768": 257},
                         "comfort_budgets": {"ltx": {"rows": [{}]}}}}
_H3_SCOPE = {"engine_family": "h3", "constraints": H3_CONSTRAINTS}
_LTX_SCOPE = {"engine_family": "ltx", "constraints": LTX_SERVED}


def _config_demo():
    demo = build_ui("http://127.0.0.1:8000", api_key=None)
    demo.api._client = httpx.Client(transport=httpx.MockTransport(
        lambda _req: httpx.Response(200, json=_SPILL_CFG)))
    return demo


def test_config_fetch_builds_the_settings_table_for_the_loaded_family():
    # The comfort table is the 6th output of on_page_load, the 5th of
    # on_config_retry and the 3rd of on_refresh_config.
    demo = _config_demo()
    assert demo.on_page_load({}, "en", _H3_SCOPE)[5]["value"] == []
    assert _is_ltx_table(demo.on_page_load({}, "en", _LTX_SCOPE)[5]["value"])
    # No scope (before the first GET /models): no table, as in the WebUI.
    assert demo.on_page_load({}, "en")[5]["value"] == []
    assert demo.on_config_retry({}, 1, "en", _H3_SCOPE)[4]["value"] == []
    assert _is_ltx_table(demo.on_config_retry({}, 1, "en", _LTX_SCOPE)[4]["value"])
    assert demo.on_refresh_config({}, "en", _H3_SCOPE)[2]["value"] == []
    assert _is_ltx_table(demo.on_refresh_config({}, "en", _LTX_SCOPE)[2]["value"])


def test_base_model_change_rebuilds_the_settings_table():
    demo = build_ui("http://127.0.0.1:8000", api_key=None)
    dep = next(d for d in demo.fns.values()
               if getattr(d.fn, "__name__", "") == "_spill_table_for_scope")
    assert dep.fn(_SPILL_CFG, _H3_SCOPE)["value"] == []
    assert _is_ltx_table(dep.fn(_SPILL_CFG, _LTX_SCOPE)["value"])
    # Rebuilt on a change of the held config as well as of the loaded base
    # model, so the page load's /config and /models fetches end on the right
    # table whichever lands last.
    config_state, scope_state = dep.inputs
    assert isinstance(config_state, gr.State) and config_state.value == {}
    assert isinstance(scope_state, gr.State) and scope_state.value["engine_family"] == ""
    assert sorted(tuple(t) for t in dep.targets) == sorted([(config_state._id, "change"),
                                                           (scope_state._id, "change")])


# -------------------------------------------------------------- pi-H3 ---

from gradio_ui.constraints import (  # noqa: E402
    pi_h3_locked_values,
    pi_h3_sampling_updates,
)

#: The pi_h3 block as the server serves it (services/engines/h3/adapter.py's
#: pi_h3_sampling): no "off" key; v1.0 and v1.5 (裁定 118 ①).
PI_H3_SERVED = {
    "4steps": {"num_inference_steps": 4, "shift_video": 12.0, "shift_audio": 3.0},
    "2steps": {"num_inference_steps": 2, "shift_video": 12.0, "shift_audio": 3.0},
    "v15_4steps": {"num_inference_steps": 4, "shift_video": 12.0, "shift_audio": 3.0},
    "v15_2steps": {"num_inference_steps": 2, "shift_video": 12.0, "shift_audio": 3.0},
}
H3_WITH_PI = dict(H3_CONSTRAINTS, pi_h3=PI_H3_SERVED)


def test_normalize_keeps_a_well_formed_pi_h3_block():
    # All four served choices (v1.0 and v1.5) are kept.
    assert normalize_constraints(H3_WITH_PI)["pi_h3"] == PI_H3_SERVED
    assert set(normalize_constraints(H3_WITH_PI)["pi_h3"]) == {
        "4steps", "2steps", "v15_4steps", "v15_2steps"}
    # Without the block, the result is today's (no key at all).
    assert "pi_h3" not in normalize_constraints(H3_CONSTRAINTS)
    assert normalize_constraints(H3_CONSTRAINTS) == H3_CONSTRAINTS
    assert "pi_h3" not in normalize_constraints(LTX_SERVED)


def test_normalize_drops_a_broken_pi_h3_block():
    for broken in (
        None, [], "4steps", {},
        {"4steps": {"num_inference_steps": 4, "shift_video": 12.0}},   # a value missing
        {"4steps": {"num_inference_steps": "4", "shift_video": 12.0, "shift_audio": 3.0}},
        {"4steps": None},
        {"off": {"num_inference_steps": 20, "shift_video": 12.0, "shift_audio": 3.0}},
    ):
        assert "pi_h3" not in normalize_constraints(dict(H3_CONSTRAINTS, pi_h3=broken)), broken
    # A broken entry beside a good one: only the good one stays.
    mixed = dict(H3_CONSTRAINTS, pi_h3={"4steps": PI_H3_SERVED["4steps"],
                                        "2steps": {"num_inference_steps": 2}})
    assert normalize_constraints(mixed)["pi_h3"] == {"4steps": PI_H3_SERVED["4steps"]}
    mixed = dict(H3_CONSTRAINTS, pi_h3={**PI_H3_SERVED,
                                        "v15_2steps": {"num_inference_steps": 2}})
    assert normalize_constraints(mixed)["pi_h3"] == {
        k: v for k, v in PI_H3_SERVED.items() if k != "v15_2steps"}


def test_split_fast_vae():
    from gradio_ui.constraints import split_fast_vae

    assert split_fast_vae("off") == ("off", False)
    assert split_fast_vae("4steps") == ("4steps", False)
    assert split_fast_vae("2steps") == ("2steps", False)
    assert split_fast_vae("v15_4steps") == ("v15_4steps", False)
    assert split_fast_vae("v15_2steps") == ("v15_2steps", False)
    assert split_fast_vae("sol") == ("off", True)
    assert split_fast_vae(None) == split_fast_vae("") == ("off", False)
    # An unknown value is not a pi-H3 choice.
    assert split_fast_vae("v20_4steps") == ("off", False)


def test_pi_h3_choices_match_the_server_table():
    # gradio_ui talks to the server over HTTP only; this test (not the UI)
    # ties its copy to the one source of truth, h3_pih3_format (torch-free).
    import h3_pih3_format
    from gradio_ui.constraints import PI_H3_CHOICES

    assert PI_H3_CHOICES == tuple(h3_pih3_format.PI_H3_CHOICES)


def test_fast_vae_choices_drop_only_the_versions_reported_false():
    from gradio_ui.constraints import FAST_VAE_CHOICES, fast_vae_choices

    every = [("Off", "off"), ("Sol", "sol"),
             ("pi-H3(v1) 4s", "4steps"), ("pi-H3(v1) 2s", "2steps"),
             ("pi-H3(v1.5) 4s", "v15_4steps"), ("pi-H3(v1.5) 2s", "v15_2steps")]
    assert list(FAST_VAE_CHOICES) == every
    # Unknown (no status, an older server without the block): all six.
    assert fast_vae_choices(None) == every
    assert fast_vae_choices({}) == every
    # All installed: all six.
    assert fast_vae_choices({c: True for c in ("4steps", "2steps", "v15_4steps",
                                               "v15_2steps")}) == every
    # v1.5 not installed: its two choices drop, the order of the rest stays.
    assert fast_vae_choices({"4steps": True, "2steps": True,
                             "v15_4steps": False, "v15_2steps": False}) == every[:4]
    # Only an explicit False drops: a missing entry keeps its choice.
    assert fast_vae_choices({"2steps": False}) == [
        c for c in every if c[1] != "2steps"]
    # Nothing installed: Off and Sol always stay.
    assert fast_vae_choices({c: False for c in ("4steps", "2steps", "v15_4steps",
                                                "v15_2steps", "off", "sol")}) == every[:2]


def test_pi_h3_availability_reads_the_status_block():
    from gradio_ui.comfort import pi_h3_availability

    status = {"pi_h3": {"available": {"4steps": True, "2steps": True,
                                      "v15_4steps": False, "v15_2steps": False}},
              "acceleration": {"sage_available": True}}
    assert pi_h3_availability(status) == {"4steps": True, "2steps": True,
                                          "v15_4steps": False, "v15_2steps": False}
    # Missing / unreadable: unknown (an older server has no block).
    for body in (None, {}, [], "x", {"pi_h3": None}, {"pi_h3": []},
                 {"pi_h3": {}}, {"pi_h3": {"available": None}},
                 {"pi_h3": {"available": ["4steps"]}},
                 # Not under acceleration: that is not where it is served.
                 {"acceleration": {"pi_h3": {"available": {"4steps": False}}}}):
        assert pi_h3_availability(body) is None, body
    # A non-bool entry is left out (unknown for that choice).
    assert pi_h3_availability({"pi_h3": {"available": {
        "4steps": "false", "2steps": None, "v15_4steps": 0, "v15_2steps": False}}}) == {
        "v15_2steps": False}


def test_pi_h3_locked_values_judgment():
    assert pi_h3_locked_values(H3_WITH_PI, "4steps") == PI_H3_SERVED["4steps"]
    assert pi_h3_locked_values(H3_WITH_PI, "2steps") == PI_H3_SERVED["2steps"]
    assert pi_h3_locked_values(H3_WITH_PI, "v15_4steps") == PI_H3_SERVED["v15_4steps"]
    assert pi_h3_locked_values(H3_WITH_PI, "v15_2steps") == PI_H3_SERVED["v15_2steps"]
    assert pi_h3_locked_values(H3_WITH_PI, "off") is None
    # LTX (no sampling), a block without the choice, no block: nothing locks.
    assert pi_h3_locked_values(dict(LTX_SERVED, pi_h3=PI_H3_SERVED), "4steps") is None
    assert pi_h3_locked_values(dict(H3_CONSTRAINTS, pi_h3={"4steps": PI_H3_SERVED["4steps"]}),
                               "2steps") is None
    assert pi_h3_locked_values(H3_CONSTRAINTS, "4steps") is None
    assert pi_h3_locked_values(None, "4steps") is None


def test_pi_h3_sampling_updates_lock_and_release():
    steps, sv, sa, cap = pi_h3_sampling_updates(H3_WITH_PI, "4steps")
    assert [(u["value"], u["interactive"]) for u in (steps, sv, sa)] == [
        (4, False), (12.0, False), (3.0, False)]
    assert cap["visible"] is True
    steps, sv, sa, cap = pi_h3_sampling_updates(H3_WITH_PI, "2steps")
    assert [(u["value"], u["interactive"]) for u in (steps, sv, sa)] == [
        (2, False), (12.0, False), (3.0, False)]
    # v1.5 locks the same way, at its own served values (4/12/3, 2/12/3).
    for choice, n in (("v15_4steps", 4), ("v15_2steps", 2)):
        steps, sv, sa, cap = pi_h3_sampling_updates(H3_WITH_PI, choice)
        assert [(u["value"], u["interactive"]) for u in (steps, sv, sa)] == [
            (n, False), (12.0, False), (3.0, False)], choice
        assert cap["visible"] is True, choice
    # off: the served defaults, movable again.
    steps, sv, sa, cap = pi_h3_sampling_updates(H3_WITH_PI, "off")
    assert [(u["value"], u["interactive"]) for u in (steps, sv, sa)] == [
        (20, True), (12, True), (3, True)]
    assert cap["visible"] is False
    # LTX / no block for the choice: not locked (LTX keeps its fixed look).
    steps, sv, sa, cap = pi_h3_sampling_updates(LTX_SERVED, "4steps")
    assert (steps["value"], steps["interactive"]) == (8, False)
    assert sv["visible"] is False and sa["visible"] is False and cap["visible"] is False
    steps, _sv, _sa, cap = pi_h3_sampling_updates(H3_CONSTRAINTS, "4steps")
    assert (steps["value"], steps["interactive"]) == (20, True) and cap["visible"] is False


def test_scope_updates_keep_the_lock_and_their_eight_elements():
    updates = single_scope_updates(H3_WITH_PI, "en", "4steps")
    assert len(updates) == 8
    steps, cfg, sv, sa, cap, _w, _h, nf = updates
    assert (steps["value"], steps["interactive"]) == (4, False)
    assert (sv["value"], sa["value"]) == (12.0, 3.0) and sv["interactive"] is False
    assert cfg["visible"] is False and cap["visible"] is False
    assert nf["step"] == 17
    # Off (the default argument) is today's result.
    assert single_scope_updates(H3_WITH_PI, "en") == single_scope_updates(H3_CONSTRAINTS, "en")
    assert len(single_scope_updates(LTX_SERVED, "en", "4steps")) == 8
    assert single_scope_updates(LTX_SERVED, "en", "4steps") == single_scope_updates(LTX_SERVED, "en")
