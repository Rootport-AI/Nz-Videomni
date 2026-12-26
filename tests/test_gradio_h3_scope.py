"""MiniMax H3 catch-up, stage 2: what the Gradio UI shows and closes for the
loaded base model.

* ``constraints.py`` passes the H3-only keys through; the weight kind
  (``transformer_role``) is NOT part of a scope (a State of its own);
* the parts that follow the scope (the LTX Clip Chain tab, the A2V Strength
  slider, the Reference accordion) are decided by the keys alone;
* the closed parts (台帳 3-243: the reference-video accordion and its adapter,
  the NAG method) and the three Settings rows, gated by the server's
  ``unsupported_features``.

Driven against the mock backend's real ``GET /models`` through
``three_family_client`` (``POST /pipeline/load {"base_model": "MiniMaxH3"}``)
and against hand-written blocks. No GPU, no real model files.
"""

from __future__ import annotations

import gradio as gr

from gradio_ui import build_ui
from gradio_ui.adapters import ADAPTER_NONE
from gradio_ui.constraints import (
    LTX_CONSTRAINTS,
    active_scope,
    normalize_constraints,
)
from gradio_ui.feature_scope import (
    FEATURE_UI,
    GATED_CONTROLS,
    RESET_VALUES,
    hidden_controls,
)
from gradio_ui.h3_requests import (
    H3_CONSTRAINT_KEYS,
    source_audio_strength_spec,
    takes,
    weights_from_models,
)
from gradio_ui.i18n import LABELS
from gradio_ui.ltx_chain import CHAIN_EXTRA_DEFAULTS
from test_gradio_h3_chain import LTX_KEYFRAME_DEFAULTS, _generate_lines, _live

_BASE = "http://testserver"

#: The H3-only blocks as the server publishes them (RequestRules.constraints).
H3_PARTS = {
    "source_audio": {"strength": {"min": 0.0, "max": 1.0, "step": 0.05, "default": 0.5}},
    "reference": {"max_images": 9, "max_videos": 3, "max_audios": 3, "max_total": 12,
                  "video_total_sec": 15.0, "audio_total_sec": 15.0, "clip_min_sec": 2.0},
    "chain": {"overlap_frames": 22,
              "source_audio": {"strength": {"min": 0.0, "max": 1.0, "step": 0.05,
                                            "default": 0.5}}},
    "retake": {"audio_strength": {"min": 0.0, "max": 1.0, "step": 0.05, "default": 0.5}},
    "outpaint": {"audio_strength": {"min": 0.0, "max": 1.0, "step": 0.05, "default": 0.5},
                 "blend_dilation_stage1": {"min": 0, "max": 15, "step": 1, "default": 1}},
    "inpaint": {"audio_strength": {"min": 0.0, "max": 1.0, "step": 0.05, "default": 0.5},
                "blend_dilation_stage1": {"min": 0, "max": 15, "step": 1, "default": 1}},
}
H3_BASE = {
    "num_frames": {"step": 17, "offset": 5, "min": 22, "max": 481},
    "dimension_multiple": 32,
    "frame_rate": {"min": 24, "max": 24},
    "sampling": {
        "num_inference_steps": {"min": 1, "max": 50, "step": 1, "default": 20},
        "shift_video": {"min": 1, "max": 20, "step": 0.1, "default": 12},
        "shift_audio": {"min": 1, "max": 20, "step": 0.1, "default": 3},
    },
}


def _h3_scope(**parts) -> dict:
    return {"engine_family": "h3", "constraints": {**H3_BASE, **parts}}


def _activate_h3(client) -> None:
    r = client.post("/api/v1/pipeline/load", json={"base_model": "MiniMaxH3"})
    assert r.status_code == 200, r.text


def _demo_against(client):
    demo = build_ui(_BASE, api_key=None)
    demo.api._client = client
    return demo


def _gated(updates, control):
    tail = updates[-len(GATED_CONTROLS):]
    return tail[GATED_CONTROLS.index(control)]


def _dep(demo, name):
    return next(d for d in demo.fns.values() if getattr(d.fn, "__name__", "") == name)


# ------------------------------------------------------- passing the keys ---


def test_normalize_passes_every_h3_key_and_ltx_reads_as_before():
    assert H3_CONSTRAINT_KEYS == ("source_audio", "chain", "reference", "retake",
                                  "outpaint", "inpaint")
    out = normalize_constraints({**H3_BASE, **H3_PARTS})
    for key in H3_CONSTRAINT_KEYS:
        assert out[key] == H3_PARTS[key], key
        assert out[key] is not H3_PARTS[key]          # a copy, not the served dict
    # keyframes / prompt_token_limit are LTX's too: still not carried.
    out = normalize_constraints({**H3_BASE, "keyframes": {"step": 1, "offset": 0},
                                 "prompt_token_limit": None})
    assert "keyframes" not in out and "prompt_token_limit" not in out
    # LTX publishes none of them: the block reads exactly as before.
    assert normalize_constraints(LTX_CONSTRAINTS) == LTX_CONSTRAINTS


def test_a_broken_key_adds_nothing():
    for broken in (None, [], "x", 1):
        out = normalize_constraints({**H3_BASE, "chain": broken, "reference": broken})
        assert "chain" not in out and "reference" not in out
    # source_audio is kept only with a complete Strength slider (the slider reads it).
    for strength in (None, {}, {"min": 0, "max": 1, "step": 0.05}, {"min": "0", "max": 1,
                                                                    "step": 0.05, "default": 0.5}):
        assert "source_audio" not in normalize_constraints(
            {**H3_BASE, "source_audio": {"strength": strength}})


def test_takes_is_the_key_and_nothing_else():
    c = normalize_constraints({**H3_BASE, **H3_PARTS})
    for key in H3_CONSTRAINT_KEYS:
        assert takes(c, key)
        assert not takes(LTX_CONSTRAINTS, key)
    assert not takes(None, "source_audio")
    assert source_audio_strength_spec(c) == H3_PARTS["source_audio"]["strength"]
    assert source_audio_strength_spec(LTX_CONSTRAINTS) is None


def test_the_scope_carries_no_weight_kind_and_the_weights_have_their_own_reader():
    models = {"base_models": [
        {"id": "LTX23", "active": False, "engine_family": "ltx"},
        {"id": "MiniMaxH3", "active": True, "engine_family": "h3",
         "constraints": {**H3_BASE, **H3_PARTS},
         "transformer_role": "fl2va", "transformer_quant_class": "int8"},
    ]}
    scope = active_scope(models)
    assert set(scope) == {"engine_family", "constraints"}
    assert "transformer_role" not in scope["constraints"]
    assert weights_from_models(models) == {"transformer_role": "fl2va",
                                           "transformer_quant_class": "int8"}
    # Unknown (no active entry, a null / non-string value): None for each.
    assert weights_from_models(None) == {"transformer_role": None,
                                         "transformer_quant_class": None}
    models["base_models"][1].update(transformer_role=None, transformer_quant_class=3)
    assert weights_from_models(models) == {"transformer_role": None,
                                           "transformer_quant_class": None}


def test_the_served_h3_scope_reaches_gen_scope_state(three_family_client):
    """Over the mock backend's real GET /models: the H3 scope carries the six
    keys; the LTX scope none of them."""
    demo = _demo_against(three_family_client)
    ltx_scope = demo.refresh_model_dropdowns("en", warn=False)[6]
    assert not any(takes(ltx_scope["constraints"], k) for k in H3_CONSTRAINT_KEYS)
    _activate_h3(three_family_client)
    scope = demo.refresh_model_dropdowns("en", warn=False)[6]
    assert scope["engine_family"] == "h3"
    assert set(scope) == {"engine_family", "constraints"}
    for key in H3_CONSTRAINT_KEYS:
        assert takes(scope["constraints"], key), key
    # The weights' kind is the refresh's own output (gen_weights_state, right
    # after the scope), read from the same body: the active entry's
    # transformer_role / transformer_quant_class as served.
    active = next(b for b in three_family_client.get("/api/v1/models").json()["base_models"]
                  if b["active"])
    weights = demo.refresh_model_dropdowns("en", warn=False)[7]
    assert weights == {"transformer_role": active["transformer_role"],
                       "transformer_quant_class": active["transformer_quant_class"]}
    assert weights["transformer_quant_class"] == "int8"


# ---------------------------------------------- parts that follow the scope ---


def test_scope_parts_on_h3_and_on_ltx():
    demo = build_ui(_BASE, api_key=None)
    tab, strength, ref = demo.on_gen_scope_h3(_h3_scope(**H3_PARTS))
    assert tab["visible"] is False                 # H3 has its own chain
    assert strength == {"__type__": "update", "visible": True, "minimum": 0.0,
                        "maximum": 1.0, "step": 0.05, "value": 0.5}
    assert ref["visible"] is True
    tab, strength, ref = demo.on_gen_scope_h3({"engine_family": "ltx",
                                               "constraints": LTX_CONSTRAINTS})
    assert tab["visible"] is True
    assert strength == {"__type__": "update", "visible": False}
    assert ref["visible"] is False
    # Each part on its own key: a chain without single A2V / references.
    tab, strength, ref = demo.on_gen_scope_h3(_h3_scope(chain=H3_PARTS["chain"]))
    assert (tab["visible"], strength["visible"], ref["visible"]) == (False, False, False)
    # Before the first GET /models (the default scope): the LTX look.
    assert demo.on_gen_scope_h3(None)[0]["visible"] is True


def test_scope_parts_are_wired_on_the_scope_change_without_a_new_page_load():
    demo = build_ui(_BASE, api_key=None)
    en = LABELS["en"]
    dep = _dep(demo, "on_gen_scope_h3")
    assert "change" in [t[1] for t in dep.targets]
    tab, slider, accordion = dep.outputs
    assert isinstance(tab, gr.Tab) and tab.label == en["tab_concat"]
    assert isinstance(slider, gr.Slider) and slider.label == en["a2v_lbl_strength"]
    assert isinstance(accordion, gr.Accordion) and accordion.label == en["ref_accordion"]
    assert dep.show_progress == "hidden"
    # Built hidden; the scope change shows them.
    assert slider.visible is False and accordion.visible is False
    # The page-load events are the four there were (no demo.load added).
    loads = sorted(getattr(d.fn, "__name__", None) or "js-only"
                   for d in demo.fns.values() if "load" in [t[1] for t in d.targets])
    assert loads == ["<lambda>", "js-only", "on_page_load", "refresh_model_dropdowns_quiet"]


def _h3_models(role, quant) -> dict:
    """One H3 base model, active, with the given weights (the same scope)."""
    return {"active_base_model": "MiniMaxH3", "base_models": [
        {"id": "LTX23", "active": False, "engine_family": "ltx",
         "display_name": "LTX 2.3", "unsupported_features": []},
        {"id": "MiniMaxH3", "active": True, "engine_family": "h3",
         "display_name": "MiniMax H3", "constraints": {**H3_BASE, **H3_PARTS},
         "unsupported_features": [], "transformer_role": role,
         "transformer_quant_class": quant},
    ]}


def test_a_weight_swap_within_h3_reaches_the_weights_state():
    """FL2VA/int8 loaded, then Ref2VA/w4a8 within the same H3 (the scope does
    not change): each refresh -- the post-Load re-pull, the Refresh button,
    the page load all run it -- hands the NEW weights to gen_weights_state
    from the same GET /models body (one read per refresh)."""
    import httpx

    served = [_h3_models("fl2va", "int8"), _h3_models("ref2va", "w4a8")]
    reads = []

    def handler(request):
        if request.url.path.endswith("/status"):
            return httpx.Response(200, json={})
        reads.append(request.url.path)
        return httpx.Response(200, json=served[0])

    demo = build_ui(_BASE, api_key=None)
    demo.api._client = httpx.Client(transport=httpx.MockTransport(handler))
    first = demo.refresh_model_dropdowns("en", warn=False)
    assert first[7] == {"transformer_role": "fl2va", "transformer_quant_class": "int8"}
    served.pop(0)
    second = demo.refresh_model_dropdowns("en", warn=False)
    assert second[7] == {"transformer_role": "ref2va", "transformer_quant_class": "w4a8"}
    assert first[6] == second[6]                  # the scope is the same
    assert reads == ["/api/v1/models", "/api/v1/models"]


def test_every_refresh_wiring_writes_the_weights_state_and_nothing_else_does():
    demo = build_ui(_BASE, api_key=None)
    refreshes = [d for d in demo.fns.values()
                 if getattr(d.fn, "__name__", "") in ("refresh_model_dropdowns",
                                                      "refresh_model_dropdowns_quiet")]
    assert len(refreshes) == 3                    # Refresh button, page load, post-Load
    outputs = list(refreshes[0].outputs)
    scope_state = list(_dep(demo, "on_gen_scope_h3").inputs)[0]
    weights_state = outputs[7]
    assert outputs[6] is scope_state
    assert isinstance(weights_state, gr.State)
    assert weights_state.value == {"transformer_role": None, "transformer_quant_class": None}
    for dep in refreshes:
        assert list(dep.outputs)[7] is weights_state
    writers = sorted(getattr(d.fn, "__name__", "") for d in demo.fns.values()
                     if weights_state in getattr(d, "outputs", []))
    assert writers == ["refresh_model_dropdowns", "refresh_model_dropdowns_quiet",
                       "refresh_model_dropdowns_quiet"]
    # The H3 handlers read it (dispatch; the two "together", the live lines: the
    # Generate tab's notices and comfort guide, and the H3 chain tab's summary;
    # the H3 chain tab's generate wiring and its Batch Chained Start;
    # the H3 Edit tab's three generate wirings and the Inpainting and
    # Outpainting guides; the LTX Edit tab's same five and its Alpha Gen
    # generate wiring, the Clip Chain tab's Batch i2v-long Start and the
    # Generate tab's Batch i2v Start, through the same GenerationShared tail).
    readers = sorted(getattr(d.fn, "__name__", "") for d in demo.fns.values()
                     if weights_state in getattr(d, "inputs", []))
    assert readers == ["dispatch", "h3_batch_chain_start", "h3_chain_generate",
                       "h3_edit_inpaint_generate", "h3_edit_on_inpaint_guide",
                       "h3_edit_on_outpaint_guide", "h3_edit_outpaint_generate",
                       "h3_edit_retake_generate", "ltx_alpha_generate",
                       "ltx_batch_i2v_long_start", "ltx_batch_i2v_start",
                       "ltx_edit_inpaint_generate",
                       "ltx_edit_on_inpaint_guide",
                       "ltx_edit_on_outpaint_guide", "ltx_edit_outpaint_generate",
                       "ltx_edit_retake_generate", "together", "together"]
    comfort, _ltx_comfort, notices = _generate_lines(demo)
    for line in (comfort, notices, demo.h3_chain.guide_md, demo.h3_chain.notice_md):
        assert weights_state in _live(demo, line)[0].inputs


def test_a_failed_refresh_leaves_the_weights_state_as_it_is():
    import httpx

    demo = build_ui(_BASE, api_key=None)

    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    demo.api._client = httpx.Client(transport=httpx.MockTransport(handler))
    assert demo.refresh_model_dropdowns("en", warn=False)[7] == {"__type__": "update"}


# ------------------------------------------------------------ closed parts ---


def test_feature_table_closes_the_reference_video_the_nag_method_and_two_rows():
    assert FEATURE_UI["reference_video"] == ("gen_iclora_accordion", "gen_iclora_adapter")
    assert FEATURE_UI["nag"] == ("nag_method",)
    assert FEATURE_UI["keep_reference_latents"] == ("accel_keep_reference_latents",)
    assert FEATURE_UI["te_combined_read"] == ("accel_te_combined_read",)
    # The accordion has no value; the adapter goes back to "None"; the NAG
    # method to VSF (the documented exception); the two rows to off.
    assert RESET_VALUES["gen_iclora_accordion"] is None
    assert RESET_VALUES["gen_iclora_adapter"] == ADAPTER_NONE
    assert RESET_VALUES["nag_method"] == "vsf"
    assert RESET_VALUES["accel_keep_reference_latents"] is False
    assert RESET_VALUES["accel_te_combined_read"] is False
    # The conditioning cache is not gated (every family takes it).
    assert "accel_keep_text_conditioning" not in GATED_CONTROLS
    # The Style LoRA tab is not closed: nothing maps to it.
    assert not any("style" in c for c in GATED_CONTROLS)


def test_h3_closes_them_and_ltx_opens_them_over_the_real_models_listing(three_family_client):
    demo = _demo_against(three_family_client)
    updates = demo.refresh_model_dropdowns("en", warn=False)      # LTX 2.3
    for control in ("gen_iclora_accordion", "gen_iclora_adapter", "nag_method"):
        assert _gated(updates, control) == {"__type__": "update", "visible": True}, control
    for control in ("accel_keep_reference_latents", "accel_te_combined_read"):
        assert _gated(updates, control) == {"__type__": "update", "visible": False,
                                            "value": False}, control
    _activate_h3(three_family_client)
    updates = demo.refresh_model_dropdowns("en", warn=False)      # MiniMax H3
    # The accordion: hidden, no value written.
    assert _gated(updates, "gen_iclora_accordion") == {"__type__": "update", "visible": False}
    assert _gated(updates, "gen_iclora_adapter") == {"__type__": "update", "visible": False,
                                                     "value": ADAPTER_NONE}
    assert _gated(updates, "nag_method") == {"__type__": "update", "visible": False,
                                             "value": "vsf"}
    for control in ("accel_keep_reference_latents", "accel_te_combined_read"):
        assert _gated(updates, control) == {"__type__": "update", "visible": True}, control
    assert hidden_controls(["reference_video", "nag"]) == {
        "gen_iclora_accordion", "gen_iclora_adapter", "nag_method"}


def test_the_gated_components_are_the_ones_on_screen():
    """The refresh's gated tail points at the reference-video accordion, the
    adapter dropdown, the NAG method radio and the two Settings rows."""
    demo = build_ui(_BASE, api_key=None)
    en = LABELS["en"]
    outputs = list(_dep(demo, "refresh_model_dropdowns").outputs)
    tail = outputs[-len(GATED_CONTROLS):]
    by_control = dict(zip(GATED_CONTROLS, tail))
    assert isinstance(by_control["gen_iclora_accordion"], gr.Accordion)
    assert by_control["gen_iclora_accordion"].label == en["lbl_iclora_accordion"]
    assert isinstance(by_control["gen_iclora_adapter"], gr.Dropdown)
    assert by_control["gen_iclora_adapter"].label == en["lbl_adapter"]
    assert isinstance(by_control["nag_method"], gr.Radio)
    assert by_control["nag_method"].label == en["nag_lbl_method"]
    assert by_control["accel_keep_reference_latents"].label == en["accel_lbl_keep_reference_latents"]
    assert by_control["accel_te_combined_read"].label == en["accel_lbl_te_combined_read"]
    # The adapter's reset value fires its own .change, which greys out and
    # clears the reference video (unchanged handler).
    assert demo.on_adapter_change(ADAPTER_NONE) == {"__type__": "update",
                                                   "interactive": False, "value": None}
    # The hidden NAG method radio on "vsf" shows the VSF group.
    assert [u["visible"] for u in demo.on_nag_method_change("vsf")] == [False, True]


# ------------------------------------------------------- the Settings rows ---


def test_the_three_settings_rows_in_the_panels_words():
    demo = build_ui(_BASE, api_key=None)
    en, ja = LABELS["en"], LABELS["ja"]
    boxes = {c.label: c for c in demo.blocks.values() if isinstance(c, gr.Checkbox)}
    ref = boxes[en["accel_lbl_keep_reference_latents"]]
    cond = boxes[en["accel_lbl_keep_text_conditioning"]]
    comb = boxes[en["accel_lbl_te_combined_read"]]
    # Off by default; the H3-only rows are built hidden, the cache row shown.
    assert (ref.value, cond.value, comb.value) == (False, False, False)
    assert (ref.visible, cond.visible, comb.visible) == (False, True, False)
    # The operation panel's labels (webui/src/i18n/strings.ts), both languages.
    assert en["accel_lbl_keep_reference_latents"] == "Keep reference latents resident (MiniMax H3)"
    assert en["accel_lbl_keep_text_conditioning"] == "Text encoder conditioning cache"
    assert en["accel_lbl_te_combined_read"] == "Text encoder combined read"
    assert ja["accel_lbl_keep_reference_latents"] == "参照素材の潜在の常駐（MiniMax H3）"
    assert ja["accel_lbl_keep_text_conditioning"] == "テキストエンコーダーの条件付けのキャッシュ"
    assert ja["accel_lbl_te_combined_read"] == "テキストエンコーダーのまとめ読み"
    assert ja["accel_info_keep_reference_latents"] == (
        "メインメモリ64GB以上を推奨。参照画像・参照動画・参照音声を符号化した結果を"
        "メインメモリに保持し、同じ参照素材を使う次の生成と、Chainedの後続クリップで"
        "符号化を省きます。生成結果は変わりません。")
    assert en["accel_info_keep_text_conditioning"].startswith(
        "Caches the conditioning the text encoder outputs and reuses it to speed up generation.")
    # Language switch re-labels them.
    registry = demo.label_registry
    updates = demo.switch_language("ja", {})
    for key in ("accel_lbl_keep_reference_latents", "accel_lbl_keep_text_conditioning",
                "accel_lbl_te_combined_read"):
        idx = next(i for i, (_c, k, a) in enumerate(registry) if k == key and a == "label")
        assert updates[idx]["label"] == ja[key]


def test_the_rows_ride_the_generate_flows_and_the_h3_summary_and_guide_wirings():
    demo = build_ui(_BASE, api_key=None)
    en = LABELS["en"]
    # The H3-only rows: the Generate flow (single, A2V, the A2V batch).
    # The conditioning cache: the Clip Chain flow too (LTX takes it).
    # All three: the H3 chain tab's generate wiring, and its summary ("together"),
    # which takes the same values as the generate wiring (its comfort guide
    # does not read the rows); likewise the H3 Edit tab's three generate
    # wirings and the Inpainting and Outpainting guides, and the chain tab's
    # Batch Chained Start; and the LTX Edit tab's same five and its Alpha Gen
    # generate wiring, the Clip Chain tab's Batch i2v-long Start and the
    # Generate tab's Batch i2v Start, through the same GenerationShared tail. None of
    # the summaries is triggered by the rows (test_gradio_h3_chain.py /
    # test_gradio_h3_edit.py / test_gradio_ltx_edit.py).
    h3_chain = ["h3_batch_chain_start", "h3_chain_generate",
                "h3_edit_inpaint_generate", "h3_edit_on_inpaint_guide",
                "h3_edit_on_outpaint_guide", "h3_edit_outpaint_generate",
                "h3_edit_retake_generate", "ltx_alpha_generate", "ltx_batch_i2v_long_start",
                "ltx_batch_i2v_start",
                "ltx_edit_inpaint_generate", "ltx_edit_on_inpaint_guide",
                "ltx_edit_on_outpaint_guide", "ltx_edit_outpaint_generate",
                "ltx_edit_retake_generate", "together"]
    for key, flows in (("accel_lbl_keep_reference_latents", ["dispatch", *h3_chain]),
                       ("accel_lbl_keep_text_conditioning",
                        ["chain_dispatch", "dispatch", *h3_chain]),
                       ("accel_lbl_te_combined_read", ["dispatch", *h3_chain])):
        box = next(c for c in demo.blocks.values()
                   if isinstance(c, gr.Checkbox) and c.label == en[key])
        names = sorted(getattr(d.fn, "__name__", "") for d in demo.fns.values()
                       if box in getattr(d, "inputs", []))
        assert names == flows, (key, names)
    chain = next(d for d in demo.fns.values()
                 if getattr(d.fn, "__name__", "") == "chain_dispatch")
    # The Clip Chain flow's last Settings row; only the three Dynamic Prompts
    # checkboxes (stage 6) follow it, then the tab's extras block (台帳 1-316
    # の A の段 5b) and its keyframe rows.
    ins = list(chain.inputs)[:-len(CHAIN_EXTRA_DEFAULTS) - len(LTX_KEYFRAME_DEFAULTS)]
    assert ins[-4].label == en["accel_lbl_keep_text_conditioning"]


def test_new_i18n_keys_exist_in_both_languages():
    keys = ("accel_lbl_keep_reference_latents", "accel_info_keep_reference_latents",
            "accel_lbl_keep_text_conditioning", "accel_info_keep_text_conditioning",
            "accel_lbl_te_combined_read", "accel_info_te_combined_read",
            "a2v_lbl_strength", "a2v_info_strength", "ref_accordion", "ref_enable",
            "ref_lbl_pictures", "ref_lbl_videos", "ref_lbl_audios", "ref_msg_uploading",
            "ref_notice_fl2va", "ref_notice_ref2va", "ref_notice_none",
            "h3_comfort_line", "h3_comfort_over")
    for key in keys:
        assert LABELS["en"].get(key) and LABELS["ja"].get(key), key
