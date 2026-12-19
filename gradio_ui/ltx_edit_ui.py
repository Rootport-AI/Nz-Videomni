"""LTX's Edit tab: its controls (:func:`build_ltx_edit_tab`, called inside
``gr.Tabs()`` right before MiniMax H3's Edit tab) and their wiring
(:func:`wire_ltx_edit`, called in ``ui.py``'s events section).

The tab and its three areas (accordions) are the reverse of MiniMax H3's Edit
tab: each area is shown while the loaded base model does NOT publish its
``constraints`` key (``retake`` / ``outpaint`` / ``inpaint``; LTX publishes
none of them), so the two tabs swap exactly. Built shown, as the scope State
starts on the LTX rules. One seed and one fps serve the three areas, as do the
outputs (progress, job id, video); each area has its own generate button. No
``demo.load`` of its own: everything follows the States the model refresh
fills.

Static labels go through ``reg`` (the language switch re-stamps them). The
dynamic texts (Retake's Stage-2 choices, Outpainting's and Inpainting's comfort
guides) are rebuilt by one ``gr.on`` each that also listens to the language
dropdown.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import gradio as gr

from ltx_client_math import DEFAULT_BLEND_DILATION_STAGE1, DEFAULT_BLEND_DILATION_STAGE2

from .comfort import STAGE2_WINDOW_DEFAULT, build_stage2_window_choices, stage2_window_choices_for
from .constraints import LTX_CONSTRAINTS, scope_constraints
from .h3_edit import EDIT_KINDS, PAD_FIELDS
from .h3_requests import takes
from .h3_shared import H3_SETTINGS_FIELDS, H3Shared
from .i18n import L, _DEFAULT_LANG
from .ltx_edit import (
    LTX_EDIT_FIELDS,
    ltx_inpaint_guide,
    ltx_outpaint_guide,
    make_ltx_edit_handler,
    read_ltx_edit_form,
)

#: The default frame count of the three areas (an 8n+1 value; the server
#: judges the grid, the window bounds and the source's length).
_DEFAULT_FRAMES = 121

#: Each area's accordion label key and generate button key (MiniMax H3's Edit
#: tab's words: the areas are the same operations).
_ACCORDION_KEYS = {"retake": "h3e_retake_accordion", "outpaint": "h3e_outpaint_accordion",
                   "inpaint": "h3e_inpaint_accordion"}
BUTTON_KEYS = {"retake": "h3e_btn_retake", "outpaint": "h3e_btn_outpaint",
               "inpaint": "h3e_btn_inpaint"}

#: The Settings controls the Stage-2 choices' labels depend on, in
#: ``comfort.stage2_window_choices_for``'s order.
_ACCEL_FIELDS: tuple[str, ...] = ("attention_backend", "block_swap_prefetch", "keep_resident",
                                  "fused_gguf_dequant_kernel", "vae_mode",
                                  "keep_resident_embeddings")


@dataclass
class LtxEditControls:
    """What :func:`build_ltx_edit_tab` placed. ``common`` maps the tab's
    ``seed`` / ``fps`` to their controls; ``fields[kind]`` maps every
    :data:`LTX_EDIT_FIELDS` name of that area to its control."""

    tab: gr.Tab
    common: dict
    accordions: dict
    fields: dict
    buttons: dict
    #: Outpainting's and Inpainting's comfort-limit lines.
    outpaint_guide_md: gr.Markdown
    inpaint_guide_md: gr.Markdown
    progress: gr.Textbox
    job: gr.Textbox
    video: gr.Video
    #: The wired functions by role (filled by :func:`wire_ltx_edit`; tests
    #: call them directly).
    fns: dict[str, Callable] = field(default_factory=dict)

    def own_inputs(self, kind: str) -> list:
        """The ``kind`` area's controls in wiring order: the tab's seed and
        fps, then the area's fields."""
        return ([self.common["seed"], self.common["fps"]]
                + [self.fields[kind][name] for name in LTX_EDIT_FIELDS[kind]])


def _video(reg, key: str):
    return reg(gr.File(label=L(key), type="filepath", file_count="single",
                       file_types=["video"]), key)


def _number(reg, key: str, value, precision=0, step=1):
    # No ``minimum``: the Generate tab's note on the width Number (a live
    # .change would trip on every keystroke); the server's 422 judges values.
    return reg(gr.Number(value=value, label=L(key), precision=precision, step=step), key)


def _note(reg, key: str):
    return reg(gr.Markdown(L(key), elem_classes=["note"]), key, "value")


def _dilation(reg, key: str, value):
    # The server's range (OutpaintSpec / InpaintSpec: 0-15 steps).
    return reg(gr.Slider(0, 15, value=value, step=1, label=L(key)), key)


def build_ltx_edit_tab(reg) -> LtxEditControls:
    """Place the tab and its controls (inside ``gr.Tabs()``)."""
    common: dict = {}
    fields: dict = {kind: {} for kind in EDIT_KINDS}
    accordions: dict = {}
    buttons: dict = {}
    with gr.Tab(L("tab_ltx_edit")) as tab:
        reg(tab, "tab_ltx_edit", "label")
        with gr.Row():
            # LEFT: the shared seed and fps, then the three areas.
            with gr.Column(scale=3):
                with gr.Row():
                    common["seed"] = _number(reg, "lbl_seed", -1)
                    common["fps"] = _number(reg, "lte_lbl_fps", 24)

                # Retake (POST /generate/chain's retake).
                f = fields["retake"]
                with gr.Accordion(L(_ACCORDION_KEYS["retake"]), open=True) as accordions["retake"]:
                    reg(accordions["retake"], _ACCORDION_KEYS["retake"], "label")
                    f["video"] = _video(reg, "h3e_lbl_retake_video")
                    with gr.Row():
                        grid = LTX_CONSTRAINTS["dimension_multiple"]
                        f["width"] = _number(reg, "h3c_lbl_width", 1280, step=grid)
                        f["height"] = _number(reg, "h3c_lbl_height", 704, step=grid)
                    _note(reg, "lte_note_retake_size")
                    with gr.Row():
                        f["start_sec"] = _number(reg, "h3e_lbl_retake_start", 0, precision=None)
                        f["frames"] = _number(reg, "h3e_lbl_retake_frames", _DEFAULT_FRAMES)
                    f["regenerate_audio"] = reg(gr.Checkbox(
                        value=True, label=L("lte_chk_regenerate_audio"),
                        info=L("lte_info_regenerate_audio")), "lte_chk_regenerate_audio")
                    reg(f["regenerate_audio"], "lte_info_regenerate_audio", "info")
                    # The chain tab's choices; their labels are rebuilt on the
                    # loaded engine (see wire_ltx_edit).
                    f["stage2_window"] = reg(gr.Dropdown(
                        choices=build_stage2_window_choices(), value=STAGE2_WINDOW_DEFAULT,
                        label=L("lte_lbl_stage2_window"), info=L("lte_info_stage2_window"),
                    ), "lte_lbl_stage2_window")
                    reg(f["stage2_window"], "lte_info_stage2_window", "info")
                    buttons["retake"] = reg(gr.Button(L(BUTTON_KEYS["retake"]),
                                                      variant="primary"),
                                            BUTTON_KEYS["retake"], "value")

                # Outpainting (POST /generate's outpaint).
                f = fields["outpaint"]
                with gr.Accordion(L(_ACCORDION_KEYS["outpaint"]),
                                  open=True) as accordions["outpaint"]:
                    reg(accordions["outpaint"], _ACCORDION_KEYS["outpaint"], "label")
                    f["video"] = _video(reg, "h3e_lbl_outpaint_video")
                    _note(reg, "lte_note_outpaint_source")
                    with gr.Row():
                        f["source_width"] = _number(reg, "h3e_lbl_source_width", None)
                        f["source_height"] = _number(reg, "h3e_lbl_source_height", None)
                        f["frames"] = _number(reg, "h3c_lbl_frames", _DEFAULT_FRAMES)
                    reg(gr.Markdown(L("h3e_h_pads")), "h3e_h_pads", "value")
                    with gr.Row():
                        for name, key in zip(PAD_FIELDS, ("h3e_lbl_pad_left", "h3e_lbl_pad_right",
                                                          "h3e_lbl_pad_top",
                                                          "h3e_lbl_pad_bottom")):
                            f[name] = _number(reg, key, 0)
                    f["blend"] = _dilation(reg, "h3e_lbl_blend", DEFAULT_BLEND_DILATION_STAGE1)
                    buttons["outpaint"] = reg(gr.Button(L(BUTTON_KEYS["outpaint"]),
                                                        variant="primary"),
                                              BUTTON_KEYS["outpaint"], "value")
                    outpaint_guide_md = gr.Markdown("", elem_classes=["note"])

                # Inpainting (POST /generate's inpaint).
                f = fields["inpaint"]
                with gr.Accordion(L(_ACCORDION_KEYS["inpaint"]),
                                  open=True) as accordions["inpaint"]:
                    reg(accordions["inpaint"], _ACCORDION_KEYS["inpaint"], "label")
                    with gr.Row():
                        f["video"] = _video(reg, "h3e_lbl_inpaint_video")
                        f["mask"] = _video(reg, "h3e_lbl_inpaint_mask")
                    _note(reg, "lte_note_inpaint_mask")
                    with gr.Row():
                        f["source_width"] = _number(reg, "h3e_lbl_source_width", None)
                        f["source_height"] = _number(reg, "h3e_lbl_source_height", None)
                        f["frames"] = _number(reg, "h3c_lbl_frames", _DEFAULT_FRAMES)
                    f["start_sec"] = _number(reg, "h3e_lbl_inpaint_start", 0, precision=None)
                    with gr.Row():
                        f["blend_stage1"] = _dilation(reg, "lte_lbl_blend_stage1",
                                                      DEFAULT_BLEND_DILATION_STAGE1)
                        f["blend_stage2"] = _dilation(reg, "lte_lbl_blend_stage2",
                                                      DEFAULT_BLEND_DILATION_STAGE2)
                    buttons["inpaint"] = reg(gr.Button(L(BUTTON_KEYS["inpaint"]),
                                                       variant="primary"),
                                             BUTTON_KEYS["inpaint"], "value")
                    inpaint_guide_md = gr.Markdown("", elem_classes=["note"])

            # RIGHT: the outputs the three areas share.
            with gr.Column(scale=2):
                progress = reg(gr.Textbox(label=L("lbl_progress"), interactive=False),
                               "lbl_progress")
                job = reg(gr.Textbox(label=L("lbl_jobid"), interactive=False), "lbl_jobid")
                video = reg(gr.Video(label=L("lbl_result")), "lbl_result")

    return LtxEditControls(
        tab=tab, common=common, accordions=accordions, fields=fields, buttons=buttons,
        outpaint_guide_md=outpaint_guide_md, inpaint_guide_md=inpaint_guide_md,
        progress=progress, job=job, video=video)


def wire_ltx_edit(controls: LtxEditControls, shared: H3Shared,
                  chain_engine_state: gr.State) -> None:
    """Wire the tab. ``chain_engine_state`` is the LTX Clip Chain tab's engine
    State (``ui.py``), which Retake's Stage-2 choices are labelled from, as the
    chain tab's are. Every wiring a State drives hides its progress
    (VERIFICATION_LOG §35)."""
    c = controls
    accel = dict(zip(H3_SETTINGS_FIELDS, shared.settings))
    accel_inputs = [accel[name] for name in _ACCEL_FIELDS]

    # 1) The loaded base model: the tab and the three accordions, each shown
    #    while its constraints key is NOT served.
    def ltx_edit_on_scope(scope_v):
        cons = scope_constraints(scope_v)
        shown = {kind: not takes(cons, kind) for kind in EDIT_KINDS}
        return (gr.update(visible=any(shown.values())),
                *(gr.update(visible=shown[kind]) for kind in EDIT_KINDS))

    shared.gen_scope_state.change(
        ltx_edit_on_scope, inputs=shared.gen_scope_state,
        outputs=[c.tab, *(c.accordions[kind] for kind in EDIT_KINDS)],
        show_progress="hidden")

    # 2) Retake's Stage-2 choices: the chain tab's labels for the loaded
    #    engine, the served limits, the acceleration values and the language
    #    (the values are window names, so the selection is kept).
    def ltx_edit_relabel_stage2_window(lang, config, engine_state, *accel_values):
        return gr.update(choices=stage2_window_choices_for(
            lang, config, engine_state, *accel_values))

    gr.on(
        triggers=[shared.config_state.change, chain_engine_state.change,
                  *(control.change for control in accel_inputs), shared.lang_dd.change],
        fn=ltx_edit_relabel_stage2_window,
        inputs=[shared.lang_dd, shared.config_state, chain_engine_state, *accel_inputs],
        outputs=c.fields["retake"]["stage2_window"], show_progress="hidden")

    # 3-4) Outpainting's and Inpainting's comfort guides, each from the same
    #      values its generate button sends.
    def gen_inputs(kind: str) -> list:
        return [shared.prompt, *c.own_inputs(kind), *shared.tail_inputs()]

    def ltx_edit_on_outpaint_guide(*values):
        config_v, lang_v = values[-2], values[-1]
        form = read_ltx_edit_form("outpaint", values[:-2])
        return ltx_outpaint_guide(form, config_v, lang_v or _DEFAULT_LANG)

    def ltx_edit_on_inpaint_guide(*values):
        config_v, lang_v = values[-2], values[-1]
        form = read_ltx_edit_form("inpaint", values[:-2])
        return ltx_inpaint_guide(form, config_v, lang_v or _DEFAULT_LANG)

    shared_triggers = [shared.config_state.change, shared.gen_scope_state.change,
                       shared.lang_dd.change]
    out = c.fields["outpaint"]
    gr.on(triggers=[out["source_width"].change, out["source_height"].change,
                    out["frames"].change, *(out[name].change for name in PAD_FIELDS),
                    *shared_triggers],
          fn=ltx_edit_on_outpaint_guide,
          inputs=[*gen_inputs("outpaint"), shared.config_state, shared.lang_dd],
          outputs=c.outpaint_guide_md, show_progress="hidden", trigger_mode="always_last")
    inp = c.fields["inpaint"]
    gr.on(triggers=[inp["source_width"].change, inp["source_height"].change,
                    inp["frames"].change, *shared_triggers],
          fn=ltx_edit_on_inpaint_guide,
          inputs=[*gen_inputs("inpaint"), shared.config_state, shared.lang_dd],
          outputs=c.inpaint_guide_md, show_progress="hidden", trigger_mode="always_last")

    # 5-7) Generate, one button per area: grey the button out, run, put it
    #      back (the chain tab's three steps); the outputs are the tab's.
    for kind in EDIT_KINDS:
        generate = make_ltx_edit_handler(shared.api, kind)
        btn = c.buttons[kind]
        btn.click(
            shared.on_generate_btn_start, inputs=shared.lang_state, outputs=btn,
        ).then(
            generate, inputs=gen_inputs(kind), outputs=[c.progress, c.job, c.video],
        ).then(
            shared.make_generate_btn_restore(BUTTON_KEYS[kind]),
            inputs=shared.lang_state, outputs=btn,
        )
        c.fns[f"generate_{kind}"] = generate

    c.fns.update({"on_scope": ltx_edit_on_scope,
                  "relabel_stage2_window": ltx_edit_relabel_stage2_window,
                  "on_outpaint_guide": ltx_edit_on_outpaint_guide,
                  "on_inpaint_guide": ltx_edit_on_inpaint_guide})
