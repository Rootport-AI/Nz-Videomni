"""MiniMax H3's Edit tab: its controls (:func:`build_h3_edit_tab`, called
inside ``gr.Tabs()`` right after the H3 chain tab) and their wiring
(:func:`wire_h3_edit`, called in ``ui.py``'s events section).

The tab is built hidden and shown while the loaded base model publishes any of
``constraints.retake`` / ``outpaint`` / ``inpaint`` (MiniMax H3); inside it the
three areas are accordions, each shown on its own key. One seed and one
sampling row serve the three areas, as do the outputs (progress, job id,
video); each area has its own generate button. No ``demo.load`` of its own:
everything follows the ``gen_scope_state`` the model refresh fills.

Static labels go through ``reg`` (the language switch re-stamps them). The
dynamic lines (Outpainting's and Inpainting's comfort guides) are rebuilt by
one ``gr.on`` each that also follows the language.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import gradio as gr

from .constraints import scope_constraints
from .generation_shared import (
    TAB_HIDDEN,
    GenerationShared,
    SamplingRow,
    build_sampling_row,
    wire_sampling_row,
)
from .h3_edit import (
    EDIT_KINDS,
    H3_EDIT_FIELDS,
    PAD_FIELDS,
    edit_slider_spec,
    inpaint_guide,
    make_h3_edit_handler,
    outpaint_guide,
    read_h3_edit_form,
)
from .h3_requests import takes
from .i18n import L, _DEFAULT_LANG

#: The default frame count of the three areas (a 17n+5 value; the server
#: judges the grid and the source's length).
_DEFAULT_FRAMES = 124

#: Each area's accordion label key and generate button key.
_ACCORDION_KEYS = {"retake": "h3e_retake_accordion", "outpaint": "h3e_outpaint_accordion",
                   "inpaint": "h3e_inpaint_accordion"}
BUTTON_KEYS = {"retake": "h3e_btn_retake", "outpaint": "h3e_btn_outpaint",
               "inpaint": "h3e_btn_inpaint"}


@dataclass
class H3EditControls:
    """What :func:`build_h3_edit_tab` placed. ``common`` maps the tab's
    ``seed`` / ``steps`` / ``shift_video`` / ``shift_audio`` to their
    controls; ``fields[kind]`` maps every :data:`H3_EDIT_FIELDS` name of that
    area to its control."""

    tab: gr.Tab
    common: dict
    sampling: SamplingRow
    accordions: dict
    fields: dict
    buttons: dict
    #: Outpainting's and Inpainting's comfort-limit lines.
    outpaint_guide_md: gr.Markdown
    inpaint_guide_md: gr.Markdown
    progress: gr.Textbox
    job: gr.Textbox
    video: gr.Video
    #: The wired functions by role (filled by :func:`wire_h3_edit`; tests
    #: call them directly).
    fns: dict[str, Callable] = field(default_factory=dict)

    def own_inputs(self, kind: str) -> list:
        """The ``kind`` area's controls in wiring order: the tab's seed and
        sampling row, then the area's fields."""
        return ([self.common[name] for name in ("seed", "steps", "shift_video", "shift_audio")]
                + [self.fields[kind][name] for name in H3_EDIT_FIELDS[kind]])


def _video(reg, key: str):
    return reg(gr.File(label=L(key), type="filepath", file_count="single",
                       file_types=["video"]), key)


def _number(reg, key: str, value, precision=0, step=1):
    # No ``minimum``: the Generate tab's note on the width Number (a live
    # .change would trip on every keystroke); the server's 422 judges values.
    return reg(gr.Number(value=value, label=L(key), precision=precision, step=step), key)


def _audio_strength(reg):
    # The served range and default (constraints.<kind>.audio_strength) are put
    # in on the scope change; placeholders until then.
    slider = reg(gr.Slider(0.0, 1.0, value=0.5, step=0.05, label=L("h3e_lbl_audio_strength"),
                           info=L("h3e_info_audio_strength")), "h3e_lbl_audio_strength")
    reg(slider, "h3e_info_audio_strength", "info")
    return slider


def _blend(reg):
    # The served range and default (constraints.<kind>.blend_dilation_stage1).
    return reg(gr.Slider(0, 15, value=1, step=1, label=L("h3e_lbl_blend")), "h3e_lbl_blend")


def build_h3_edit_tab(reg) -> H3EditControls:
    """Place the tab and its controls (inside ``gr.Tabs()``)."""
    common: dict = {}
    fields: dict = {kind: {} for kind in EDIT_KINDS}
    accordions: dict = {}
    buttons: dict = {}
    with gr.Tab(L("tab_h3_edit"), visible=TAB_HIDDEN) as tab:
        reg(tab, "tab_h3_edit", "label")
        with gr.Row():
            # LEFT: the shared seed and sampling, then the three areas.
            with gr.Column(scale=3):
                common["seed"] = reg(gr.Number(value=-1, label=L("lbl_seed"), precision=0),
                                     "lbl_seed")
                sampling = build_sampling_row(reg)
                common["steps"] = sampling.steps
                common["shift_video"] = sampling.shift_video
                common["shift_audio"] = sampling.shift_audio

                # Retake (POST /generate/chain's retake).
                f = fields["retake"]
                with gr.Accordion(L(_ACCORDION_KEYS["retake"]), open=True,
                                  visible=False) as accordions["retake"]:
                    reg(accordions["retake"], _ACCORDION_KEYS["retake"], "label")
                    f["video"] = _video(reg, "h3e_lbl_retake_video")
                    with gr.Row():
                        f["width"] = _number(reg, "h3c_lbl_width", 1280)
                        f["height"] = _number(reg, "h3c_lbl_height", 704)
                    with gr.Row():
                        f["start_sec"] = _number(reg, "h3e_lbl_retake_start", 0, precision=None)
                        f["frames"] = _number(reg, "h3e_lbl_retake_frames", _DEFAULT_FRAMES, step=17)
                    f["audio_strength"] = _audio_strength(reg)
                    buttons["retake"] = reg(gr.Button(L(BUTTON_KEYS["retake"]),
                                                      variant="primary"),
                                            BUTTON_KEYS["retake"], "value")

                # Outpainting (POST /generate's outpaint).
                f = fields["outpaint"]
                with gr.Accordion(L(_ACCORDION_KEYS["outpaint"]), open=True,
                                  visible=False) as accordions["outpaint"]:
                    reg(accordions["outpaint"], _ACCORDION_KEYS["outpaint"], "label")
                    f["video"] = _video(reg, "h3e_lbl_outpaint_video")
                    with gr.Row():
                        f["source_width"] = _number(reg, "h3e_lbl_source_width", None)
                        f["source_height"] = _number(reg, "h3e_lbl_source_height", None)
                        f["frames"] = _number(reg, "h3c_lbl_frames", _DEFAULT_FRAMES, step=17)
                    reg(gr.Markdown(L("h3e_h_pads")), "h3e_h_pads", "value")
                    with gr.Row():
                        for name, key in zip(PAD_FIELDS, ("h3e_lbl_pad_left", "h3e_lbl_pad_right",
                                                          "h3e_lbl_pad_top",
                                                          "h3e_lbl_pad_bottom")):
                            f[name] = _number(reg, key, 0)
                    f["blend"] = _blend(reg)
                    f["audio_strength"] = _audio_strength(reg)
                    buttons["outpaint"] = reg(gr.Button(L(BUTTON_KEYS["outpaint"]),
                                                        variant="primary"),
                                              BUTTON_KEYS["outpaint"], "value")
                    outpaint_guide_md = gr.Markdown("", elem_classes=["note"])

                # Inpainting (POST /generate's inpaint).
                f = fields["inpaint"]
                with gr.Accordion(L(_ACCORDION_KEYS["inpaint"]), open=True,
                                  visible=False) as accordions["inpaint"]:
                    reg(accordions["inpaint"], _ACCORDION_KEYS["inpaint"], "label")
                    with gr.Row():
                        f["video"] = _video(reg, "h3e_lbl_inpaint_video")
                        f["mask"] = _video(reg, "h3e_lbl_inpaint_mask")
                    with gr.Row():
                        f["source_width"] = _number(reg, "h3e_lbl_source_width", None)
                        f["source_height"] = _number(reg, "h3e_lbl_source_height", None)
                        f["frames"] = _number(reg, "h3c_lbl_frames", _DEFAULT_FRAMES, step=17)
                    f["start_sec"] = _number(reg, "h3e_lbl_inpaint_start", 0, precision=None)
                    f["blend"] = _blend(reg)
                    f["audio_strength"] = _audio_strength(reg)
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

    return H3EditControls(
        tab=tab, common=common, sampling=sampling, accordions=accordions, fields=fields,
        buttons=buttons, outpaint_guide_md=outpaint_guide_md,
        inpaint_guide_md=inpaint_guide_md, progress=progress, job=job, video=video)


def _slider_update(spec) -> dict:
    """A served ``{min, max, step, default}`` slider as an update (no change
    when none is served)."""
    if not isinstance(spec, Mapping):
        return gr.update()
    return gr.update(minimum=spec["min"], maximum=spec["max"], step=spec["step"],
                     value=spec["default"])


#: The sliders the scope change puts the served range and default into, in
#: output order: ``(kind, field name, constraints name)``.
_SERVED_SLIDERS: tuple[tuple[str, str, str], ...] = (
    ("retake", "audio_strength", "audio_strength"),
    ("outpaint", "audio_strength", "audio_strength"),
    ("outpaint", "blend", "blend_dilation_stage1"),
    ("inpaint", "audio_strength", "audio_strength"),
    ("inpaint", "blend", "blend_dilation_stage1"),
)


def wire_h3_edit(controls: H3EditControls, shared: GenerationShared) -> None:
    """Wire the tab. Every wiring the scope State drives hides its progress
    (VERIFICATION_LOG §35)."""
    c = controls
    retake = c.fields["retake"]

    # 1) The loaded base model: the tab, the three accordions, Retake's size
    #    step and the served sliders.
    def h3_edit_on_scope(scope_v):
        cons = scope_constraints(scope_v)
        shown = {kind: takes(cons, kind) for kind in EDIT_KINDS}
        step = (gr.update(step=cons["dimension_multiple"]) if shown["retake"]
                else gr.update())
        return (gr.update(visible=any(shown.values())),
                *(gr.update(visible=shown[kind]) for kind in EDIT_KINDS),
                step, step,
                *(_slider_update(edit_slider_spec(cons, kind, served)) if shown[kind]
                  else gr.update() for kind, _name, served in _SERVED_SLIDERS))

    shared.gen_scope_state.change(
        h3_edit_on_scope, inputs=shared.gen_scope_state,
        outputs=[c.tab, *(c.accordions[kind] for kind in EDIT_KINDS),
                 retake["width"], retake["height"],
                 *(c.fields[kind][name] for kind, name, _served in _SERVED_SLIDERS)],
        show_progress="hidden")

    # 2-3) The sampling row (the scope and the Fast VAE radio).
    wire_sampling_row(c.sampling, shared)

    # 4-5) Outpainting's and Inpainting's comfort guides, each from the same
    #      values its generate button sends.
    def gen_inputs(kind: str) -> list:
        return [shared.prompt, *c.own_inputs(kind), *shared.tail_inputs()]

    def h3_edit_on_outpaint_guide(*values):
        config_v, lang_v = values[-2], values[-1]
        form = read_h3_edit_form("outpaint", values[:-2])
        return outpaint_guide(form, config_v, lang_v or _DEFAULT_LANG)

    def h3_edit_on_inpaint_guide(*values):
        config_v, lang_v = values[-2], values[-1]
        form = read_h3_edit_form("inpaint", values[:-2])
        return inpaint_guide(form, config_v, lang_v or _DEFAULT_LANG)

    shared_triggers = [shared.config_state.change, shared.gen_scope_state.change,
                       shared.gen_weights_state.change, shared.lang_state.change]
    out = c.fields["outpaint"]
    gr.on(triggers=[out["source_width"].change, out["source_height"].change,
                    out["frames"].change, *(out[name].change for name in PAD_FIELDS),
                    *shared_triggers],
          fn=h3_edit_on_outpaint_guide,
          inputs=[*gen_inputs("outpaint"), shared.config_state, shared.lang_state],
          outputs=c.outpaint_guide_md, show_progress="hidden", trigger_mode="always_last")
    inp = c.fields["inpaint"]
    gr.on(triggers=[inp["source_width"].change, inp["source_height"].change,
                    inp["frames"].change, *shared_triggers],
          fn=h3_edit_on_inpaint_guide,
          inputs=[*gen_inputs("inpaint"), shared.config_state, shared.lang_state],
          outputs=c.inpaint_guide_md, show_progress="hidden", trigger_mode="always_last")

    # 6-8) Generate, one button per area: grey the button out, run, put it
    #      back (the chain tab's three steps); the outputs are the tab's.
    for kind in EDIT_KINDS:
        generate = make_h3_edit_handler(shared.api, kind)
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

    c.fns.update({"on_scope": h3_edit_on_scope, "on_outpaint_guide": h3_edit_on_outpaint_guide,
                  "on_inpaint_guide": h3_edit_on_inpaint_guide})
