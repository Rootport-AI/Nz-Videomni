"""MiniMax H3's chain tab: its controls (:func:`build_h3_chain_tab`, called
inside ``gr.Tabs()`` right after the LTX Clip Chain tab) and their wiring
(:func:`wire_h3_chain`, called in ``ui.py``'s events section).

The tab is built hidden and shown only while the loaded base model publishes
``constraints.chain`` (MiniMax H3); the LTX Clip Chain tab is hidden on the
same key by ``ui.py``'s ``on_gen_scope_h3``. Neither touches the other's
controls. 24 fixed clip slots, as on the LTX tab (the ± buttons show and hide
slots 2-24); no ``demo.load`` of its own: everything follows the
``gen_scope_state`` the model refresh fills.

Static labels go through ``reg`` (the language switch re-stamps them). The
dynamic lines (the rule, the comfort guide, the tags, the Reference notices,
the Latent anchor's reason) are rebuilt by one wiring that also follows the
language.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import gradio as gr

from .chain_keyframes import (
    CKF_FIELDS_H3,
    ChainKeyframeControls,
    build_chain_keyframes,
    wire_chain_keyframes,
)
from .constraints import scope_constraints
from .generation_shared import (
    TAB_HIDDEN,
    GenerationShared,
    SamplingRow,
    build_sampling_row,
    image_states,
    wire_sampling_row,
    wire_together,
)
from .h3_batch_chain_ui import H3BatchChainControls, build_h3_batch_chain
from .h3_chain import (
    H3_CHAIN_HEAD_FIELDS,
    H3_CHAIN_SLOT_FIELDS,
    chain_audio_strength_spec,
    chain_summary,
    context_spec,
    frame_choices,
    latent_anchor_rules,
    make_h3_chain_handler,
    overlap_spec,
    plan_h3_chain,
    read_h3_chain_form,
)
from .h3_requests import takes
from .handlers import make_join_handler
from .i18n import L, _DEFAULT_LANG
from .presets import CHAIN_MAX_CLIPS, CHAIN_MIN_OPEN, slot_step_state

#: The clips' default length (a 17n+5 value; the server judges the grid).
_DEFAULT_CLIP_FRAMES = 124


@dataclass
class H3ChainControls:
    """What :func:`build_h3_chain_tab` placed. ``fields`` maps every
    :data:`H3_CHAIN_HEAD_FIELDS` name but ``prompt`` to its control,
    ``slots`` holds one dict per slot (:data:`H3_CHAIN_SLOT_FIELDS`),
    ``keyframes`` the clips' keyframe images (chain_keyframes.py)."""

    tab: gr.Tab
    fields: dict
    slots: list
    #: Slots 2-24's groups (the ± buttons show and hide them).
    slot_groups: list
    keyframes: ChainKeyframeControls
    sampling: SamplingRow
    open_count: gr.State
    plus_btn: gr.Button
    minus_btn: gr.Button
    counter_md: gr.Markdown
    crop_row: gr.Row
    anchor_accordion: gr.Accordion
    rule_md: gr.Markdown
    guide_md: gr.Markdown
    tags_md: gr.Markdown
    notice_md: gr.Markdown
    anchor_note_md: gr.Markdown
    generate_btn: gr.Button
    progress: gr.Textbox
    job: gr.Textbox
    video: gr.Video
    join_group: gr.Group
    join_chk: gr.Checkbox
    join_crossfade: gr.Dropdown
    join_btn: gr.Button
    join_msg: gr.Textbox
    joined_video: gr.Video
    #: The Batch Chained accordion under the two columns (h3_batch_chain_ui.py).
    batch: H3BatchChainControls
    #: The wired functions by role (filled by :func:`wire_h3_chain`; tests
    #: call them directly).
    fns: dict[str, Callable] = field(default_factory=dict)

    def own_inputs(self) -> list:
        """The screen's controls in wiring order: the head fields, every slot's
        fields, then the keyframe images' rows."""
        return ([self.fields[name] for name in H3_CHAIN_HEAD_FIELDS[1:]]
                + [slot[name] for slot in self.slots for name in H3_CHAIN_SLOT_FIELDS]
                + self.keyframes.inputs())


def build_h3_chain_tab(reg) -> H3ChainControls:
    """Place the tab and its controls (inside ``gr.Tabs()``)."""
    fields: dict = {}
    slots: list[dict] = []
    slot_groups: list = []
    with gr.Tab(L("tab_h3_chain"), visible=TAB_HIDDEN) as tab:
        reg(tab, "tab_h3_chain", "label")
        with gr.Row():
            # LEFT: the shared values, the opening video, the long audio, the
            # Latent anchor, the keyframe images and the clips.
            with gr.Column(scale=3):
                rule_md = gr.Markdown("", elem_classes=["note"])
                with gr.Row():
                    # No ``minimum``: the Generate tab's note on the width
                    # Number (a live .change would trip on every keystroke).
                    fields["width"] = reg(gr.Number(value=1280, label=L("h3c_lbl_width"),
                                                    precision=0), "h3c_lbl_width")
                    fields["height"] = reg(gr.Number(value=704, label=L("h3c_lbl_height"),
                                                     precision=0), "h3c_lbl_height")
                fields["crop_enabled"] = reg(gr.Checkbox(value=False, label=L("chk_crop")),
                                             "chk_crop")
                with gr.Row(visible=False) as crop_row:
                    fields["crop_w"] = reg(gr.Number(value=0, label=L("lbl_crop_w"),
                                                     precision=0), "lbl_crop_w")
                    fields["crop_h"] = reg(gr.Number(value=0, label=L("lbl_crop_h"),
                                                     precision=0), "lbl_crop_h")
                fields["seed"] = reg(gr.Number(value=-1, label=L("lbl_seed"), precision=0),
                                     "lbl_seed")
                sampling = build_sampling_row(reg)
                fields["steps"] = sampling.steps
                fields["shift_video"] = sampling.shift_video
                fields["shift_audio"] = sampling.shift_audio
                # The scope change puts the served choices, with their seconds,
                # into this radio and the carried-over frames one below. These
                # placeholders hold the value: a radio's value outside its
                # choices fails every event that reads it, on LTX too.
                fields["overlap_pixel_frames"] = reg(gr.Radio(
                    [5, 22, 39], value=22, label=L("h3c_lbl_overlap")), "h3c_lbl_overlap")

                fields["start_video"] = reg(gr.File(
                    label=L("h3c_lbl_start_video"), type="filepath",
                    file_count="single", file_types=["video"]), "h3c_lbl_start_video")
                fields["context_frames"] = reg(gr.Radio(
                    [22, 39, 56, 73], value=22, label=L("h3c_lbl_context")),
                    "h3c_lbl_context")
                reg(gr.Markdown(L("h3c_cap_start"), elem_classes=["note"]),
                    "h3c_cap_start", "value")
                fields["long_audio"] = reg(gr.File(
                    label=L("h3c_lbl_long_audio"), type="filepath",
                    file_count="single", file_types=["audio"]), "h3c_lbl_long_audio")
                reg(gr.Markdown(L("h3c_cap_audio"), elem_classes=["note"]),
                    "h3c_cap_audio", "value")

                # Latent anchor: shown while the base model serves its rule
                # (constraints.chain.latent_anchor). The numbers here are
                # placeholders until then; the frame fields start at 0, the
                # value Gradio's Number shows for an empty field once drawn,
                # and 0 (or blank) takes the served defaults for the clips
                # (h3_chain.latent_anchor_body).
                with gr.Accordion(L("h3c_anchor_accordion"), open=False,
                                  visible=False) as anchor_accordion:
                    reg(anchor_accordion, "h3c_anchor_accordion", "label")
                    anchor_note_md = gr.Markdown("", elem_classes=["spill-warning"])
                    fields["anchor_enabled"] = reg(gr.Checkbox(
                        value=True, label=L("h3c_anchor_enable"),
                        info=L("h3c_anchor_info_enable")), "h3c_anchor_enable")
                    reg(fields["anchor_enabled"], "h3c_anchor_info_enable", "info")
                    fields["anchor_strength"] = reg(gr.Slider(
                        0.0, 1.0, value=1.0, step=0.1, label=L("h3c_anchor_lbl_strength"),
                        info=L("h3c_anchor_info_strength")), "h3c_anchor_lbl_strength")
                    reg(fields["anchor_strength"], "h3c_anchor_info_strength", "info")
                    fields["anchor_ramp_end"] = reg(gr.Number(
                        value=0, precision=0, label=L("h3c_anchor_lbl_ramp"),
                        info=L("h3c_anchor_info_ramp")), "h3c_anchor_lbl_ramp")
                    reg(fields["anchor_ramp_end"], "h3c_anchor_info_ramp", "info")
                    with gr.Row():
                        fields["anchor_start"] = reg(gr.Number(
                            value=0, precision=0, label=L("h3c_anchor_lbl_start"),
                            info=L("h3c_anchor_info_start")), "h3c_anchor_lbl_start")
                        reg(fields["anchor_start"], "h3c_anchor_info_start", "info")
                        fields["anchor_end"] = reg(gr.Number(
                            value=0, precision=0, label=L("h3c_anchor_lbl_end"),
                            info=L("h3c_anchor_info_end")), "h3c_anchor_lbl_end")
                        reg(fields["anchor_end"], "h3c_anchor_info_end", "info")
                    with gr.Row():
                        fields["anchor_cap_contrast"] = reg(gr.Slider(
                            0, 100, value=20, step=1, label=L("h3c_anchor_lbl_cap_contrast"),
                            info=L("h3c_anchor_info_cap_contrast")),
                            "h3c_anchor_lbl_cap_contrast")
                        reg(fields["anchor_cap_contrast"], "h3c_anchor_info_cap_contrast", "info")
                        fields["anchor_cap_color"] = reg(gr.Slider(
                            0, 200, value=100, step=1, label=L("h3c_anchor_lbl_cap_color"),
                            info=L("h3c_anchor_info_cap_color")),
                            "h3c_anchor_lbl_cap_color")
                        reg(fields["anchor_cap_color"], "h3c_anchor_info_cap_color", "info")

                keyframes = build_chain_keyframes(reg, CKF_FIELDS_H3)

                # The clips: CHAIN_MAX_CLIPS fixed slots, the first
                # CHAIN_MIN_OPEN shown and used at start.
                reg(gr.Markdown(f"### {L('h_clips')}"), "h_clips", "value")
                reg(gr.Markdown(L("h3c_cap_tags"), elem_classes=["note"]),
                    "h3c_cap_tags", "value")
                tags_md = gr.Markdown("", elem_classes=["note"])
                open_count = gr.State(CHAIN_MIN_OPEN)
                for number in range(1, CHAIN_MAX_CLIPS + 1):
                    with gr.Group(visible=number <= CHAIN_MIN_OPEN) as group:
                        slot: dict = {}
                        slot["enabled"] = reg(gr.Checkbox(
                            value=number <= CHAIN_MIN_OPEN, label=L(f"clip{number}")),
                            f"clip{number}")
                        slot["prompt"] = reg(gr.Textbox(
                            label=L("lbl_clip_prompt"), placeholder=L("ph_clip_prompt")),
                            "lbl_clip_prompt")
                        reg(slot["prompt"], "ph_clip_prompt", "placeholder")
                        slot["frames"] = reg(gr.Number(
                            value=_DEFAULT_CLIP_FRAMES, label=L("h3c_lbl_frames"),
                            precision=0, step=17), "h3c_lbl_frames")
                        with gr.Row():
                            slot["pictures"] = reg(gr.File(
                                label=L("ref_lbl_pictures"), type="filepath",
                                file_count="multiple", file_types=["image"]),
                                "ref_lbl_pictures")
                            slot["videos"] = reg(gr.File(
                                label=L("ref_lbl_videos"), type="filepath",
                                file_count="multiple", file_types=["video"]),
                                "ref_lbl_videos")
                            slot["audios"] = reg(gr.File(
                                label=L("ref_lbl_audios"), type="filepath",
                                file_count="multiple", file_types=["audio"]),
                                "ref_lbl_audios")
                        with gr.Row():
                            slot["audio"] = reg(gr.File(
                                label=L("h3c_lbl_clip_audio"), type="filepath",
                                file_count="single", file_types=["audio"]),
                                "h3c_lbl_clip_audio")
                            # The served range and default
                            # (constraints.chain.source_audio.strength) are
                            # put in on the scope change; placeholders until then.
                            slot["strength"] = reg(gr.Slider(
                                0.0, 1.0, value=0.5, step=0.05, label=L("a2v_lbl_strength"),
                                info=L("a2v_info_strength")), "a2v_lbl_strength")
                            reg(slot["strength"], "a2v_info_strength", "info")
                    slots.append(slot)
                    if number > 1:
                        slot_groups.append(group)
                # ± buttons (symbols only, not registered) and the n/max
                # counter, as on the LTX Clip Chain tab.
                with gr.Row():
                    plus_btn = gr.Button("＋", scale=0)
                    minus_btn = gr.Button("−", scale=0, interactive=False)
                    counter_md = gr.Markdown(f"{CHAIN_MIN_OPEN}/{CHAIN_MAX_CLIPS}")

            # RIGHT: generate -> the guide and notices -> outputs -> Join.
            with gr.Column(scale=2):
                generate_btn = reg(gr.Button(L("btn_concat"), variant="primary"),
                                   "btn_concat", "value")
                guide_md = gr.Markdown("", elem_classes=["note"])
                notice_md = gr.Markdown("", elem_classes=["spill-warning"])
                progress = reg(gr.Textbox(label=L("lbl_progress"), interactive=False),
                               "lbl_progress")
                job = reg(gr.Textbox(label=L("lbl_jobid"), interactive=False), "lbl_jobid")
                video = reg(gr.Video(label=L("lbl_result")), "lbl_result")
                # Join onto the opening video (POST /jobs/{id}/join), shown
                # while an opening video is attached -- the LTX tab's panel.
                with gr.Group(visible=False) as join_group:
                    join_chk = reg(gr.Checkbox(value=True, label=L("v2v_chk_join")),
                                   "v2v_chk_join")
                    join_crossfade = reg(gr.Dropdown(
                        choices=[("150 ms", 150), ("300 ms", 300), ("500 ms", 500)],
                        value=300, label=L("v2v_lbl_crossfade")), "v2v_lbl_crossfade")
                    reg(gr.Markdown(L("v2v_cap_join"), elem_classes=["note"]),
                        "v2v_cap_join", "value")
                    join_btn = reg(gr.Button(L("v2v_btn_join")), "v2v_btn_join", "value")
                    join_msg = gr.Textbox(label="", show_label=False, interactive=False,
                                          container=False)
                    joined_video = reg(gr.Video(label=L("v2v_lbl_joined")), "v2v_lbl_joined")

        # Batch Chained, full width under the two columns.
        batch = build_h3_batch_chain(reg)

    return H3ChainControls(
        tab=tab, fields=fields, slots=slots, slot_groups=slot_groups, keyframes=keyframes,
        sampling=sampling, open_count=open_count, plus_btn=plus_btn, minus_btn=minus_btn,
        counter_md=counter_md, crop_row=crop_row, anchor_accordion=anchor_accordion,
        rule_md=rule_md, guide_md=guide_md, tags_md=tags_md, notice_md=notice_md,
        anchor_note_md=anchor_note_md, generate_btn=generate_btn, progress=progress,
        job=job, video=video, join_group=join_group, join_chk=join_chk,
        join_crossfade=join_crossfade, join_btn=join_btn, join_msg=join_msg,
        joined_video=joined_video, batch=batch)


def _slider_update(spec) -> dict:
    """A served ``{min, max, step, default}`` slider as an update (no change
    when none is served)."""
    if not isinstance(spec, Mapping):
        return gr.update()
    return gr.update(minimum=spec["min"], maximum=spec["max"], step=spec["step"],
                     value=spec["default"])


def _frames_radio_update(spec, constraints: Mapping, lang: str) -> dict:
    """Served frame counts as a radio update: the choices and the default (no
    change when none is served)."""
    if spec is None:
        return gr.update()
    return gr.update(choices=frame_choices(spec, constraints, lang), value=spec["default"])


def wire_h3_chain(controls: H3ChainControls, shared: GenerationShared) -> None:
    """Wire the tab. Every wiring the scope State drives hides its progress
    (VERIFICATION_LOG §35)."""
    c = controls
    strengths = [slot["strength"] for slot in c.slots]
    f = c.fields

    # 1) The loaded base model: the tab, the size step, the overlap and
    #    carried-over frames radios, the A2V Strength sliders and the Latent
    #    anchor's accordion and sliders.
    def h3_chain_on_scope(scope_v, lang_v=_DEFAULT_LANG):
        cons = scope_constraints(scope_v)
        if not takes(cons, "chain"):
            return (gr.update(visible=False),
                    *(gr.update() for _ in range(4 + len(strengths) + 4)))
        lang = lang_v or _DEFAULT_LANG
        m = cons["dimension_multiple"]
        rules = latent_anchor_rules(cons)
        strength_u = _slider_update(chain_audio_strength_spec(cons))
        return (gr.update(visible=True),
                gr.update(step=m), gr.update(step=m),
                _frames_radio_update(overlap_spec(cons), cons, lang),
                _frames_radio_update(context_spec(cons), cons, lang),
                *(strength_u for _ in strengths),
                gr.update(visible=rules is not None),
                _slider_update(rules.get("strength") if rules else None),
                _slider_update(rules.get("cap_contrast_pct") if rules else None),
                _slider_update(rules.get("cap_color_pct") if rules else None))

    shared.gen_scope_state.change(
        h3_chain_on_scope, inputs=[shared.gen_scope_state, shared.lang_state],
        outputs=[c.tab, f["width"], f["height"],
                 f["overlap_pixel_frames"], f["context_frames"], *strengths,
                 c.anchor_accordion, f["anchor_strength"],
                 f["anchor_cap_contrast"], f["anchor_cap_color"]],
        show_progress="hidden")

    # 2-3) The sampling row (the scope and the Fast VAE radio).
    wire_sampling_row(c.sampling, shared)

    # 4) The dynamic lines, from the same values the generate button sends (of
    #    a keyframe image they only ask whether there is one: image_states).
    gen_inputs = [shared.prompt, *c.own_inputs(), *shared.tail_inputs()]
    images = [row["image"] for row in c.keyframes.rows]
    copies = dict(zip(images, image_states(images)))

    def h3_chain_on_summary(*values):
        config_v, lang_v = values[-2], values[-1]
        form = read_h3_chain_form(values[:-2])
        return chain_summary(form, plan_h3_chain(form), config_v, lang_v or _DEFAULT_LANG)

    triggers = [f["width"].change, f["height"].change,
                f["overlap_pixel_frames"].change, f["context_frames"].change,
                f["start_video"].change, f["long_audio"].change,
                *(slot["enabled"].change for slot in c.slots),
                *(slot["frames"].change for slot in c.slots),
                *(slot[kind].change for slot in c.slots
                  for kind in ("pictures", "videos", "audios")),
                *(slot["audio"].change for slot in c.slots),
                *(row["clip"].change for row in c.keyframes.rows),
                *(copy.change for copy in copies.values()),
                shared.config_state.change, shared.gen_scope_state.change,
                shared.gen_weights_state.change, shared.fast_vae_state.change,
                shared.lang_state.change]

    # The Join panel follows the opening video, whose change starts the lines.
    def h3_chain_on_start_video(path):
        return gr.update(visible=bool(path))

    wire_together(
        triggers,
        (h3_chain_on_summary,
         [*(copies.get(c_, c_) for c_ in gen_inputs), shared.config_state, shared.lang_state],
         [c.rule_md, c.guide_md, c.tags_md, c.notice_md, c.anchor_note_md]),
        (h3_chain_on_start_video, f["start_video"], c.join_group))

    # 5-6) ± buttons: the open count, slots 2-24's groups and Use boxes (a
    #      newly shown slot is used, a hidden one is not), the buttons' grey
    #      out and the counter -- the LTX tab's rule (presets.slot_step_state).
    #      The keyframe images have their own pair.
    extra_use = [slot["enabled"] for slot in c.slots[1:]]

    def make_step(delta):
        def h3_chain_step(count):
            new_count, states, minus_on, plus_on, counter = slot_step_state(
                count, delta, CHAIN_MIN_OPEN, CHAIN_MAX_CLIPS, enable_new=True)
            groups = [gr.update(visible=vis) for vis, _use in states]
            uses = [gr.update() if use is None else gr.update(value=use)
                    for _vis, use in states]
            return (new_count, *groups, *uses, gr.update(interactive=minus_on),
                    gr.update(interactive=plus_on), gr.update(value=counter))
        return h3_chain_step

    step_outputs = [c.open_count, *c.slot_groups, *extra_use, c.minus_btn, c.plus_btn,
                    c.counter_md]
    step_plus, step_minus = make_step(+1), make_step(-1)
    c.plus_btn.click(step_plus, inputs=c.open_count, outputs=step_outputs)
    c.minus_btn.click(step_minus, inputs=c.open_count, outputs=step_outputs)
    wire_chain_keyframes(c.keyframes)

    # 7) The crop size row follows its checkbox.
    def h3_chain_on_crop(enabled):
        return gr.update(visible=bool(enabled))

    f["crop_enabled"].change(h3_chain_on_crop, inputs=f["crop_enabled"],
                             outputs=c.crop_row)

    # 8) Generate: grey the button out, run, put it back (the LTX tab's chain).
    generate = make_h3_chain_handler(shared.api)
    c.generate_btn.click(
        shared.on_generate_btn_start, inputs=shared.lang_state, outputs=c.generate_btn,
    ).then(
        generate, inputs=gen_inputs, outputs=[c.progress, c.job, c.video],
    ).then(
        shared.make_generate_btn_restore("btn_concat"),
        inputs=shared.lang_state, outputs=c.generate_btn,
    )

    # 9) Join (the LTX tab's handler).
    join = make_join_handler(shared.api)
    c.join_btn.click(join, inputs=[c.job, c.join_chk, c.join_crossfade, shared.lang_state],
                     outputs=[c.join_msg, c.joined_video])

    c.fns.update({"on_scope": h3_chain_on_scope, "on_summary": h3_chain_on_summary,
                  "step_plus": step_plus, "step_minus": step_minus,
                  "on_crop": h3_chain_on_crop, "on_start_video": h3_chain_on_start_video,
                  "generate": generate, "join": join})
