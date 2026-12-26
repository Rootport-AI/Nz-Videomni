"""The keyframe images of a chain, shared by the LTX Clip Chain tab and the
MiniMax H3 chain tab: the accordion above the clip list
(:func:`build_chain_keyframes`, :func:`wire_chain_keyframes`) and what its
values become (:func:`read_chain_keyframes`, :func:`unused_clip_error`,
:func:`keyframe_paths`, :func:`conditioning_images`).

One row is one image with the clip it goes on, its frame position in that clip
and, on LTX, its strength; a row without an image sends nothing. The server
moves a position to one the clip can take and refuses two images on one frame,
more than ten on a clip and one on the first clip next to an opening video.
Refused here is only what the request would not show: an image on a clip that
is not in use.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import gradio as gr

from .i18n import L, _DEFAULT_LANG
from .presets import CHAIN_MAX_CLIPS, KF_MIN_OPEN, KF_STRENGTH_DEFAULT, slot_step_state

#: The rows: one image on every clip of the longest chain.
CKF_ROWS = CHAIN_MAX_CLIPS

#: One row's values in wiring order. MiniMax H3 has no keyframe strength.
CKF_FIELDS_LTX: tuple[str, ...] = ("clip", "image", "frame", "strength")
CKF_FIELDS_H3: tuple[str, ...] = ("clip", "image", "frame")


# --------------------------------------------------------------------------- #
# The controls
# --------------------------------------------------------------------------- #


@dataclass
class ChainKeyframeControls:
    """What :func:`build_chain_keyframes` placed. ``rows`` holds one dict per
    row (``fields``' names to its controls)."""

    fields: tuple[str, ...]
    rows: list
    #: Rows 2-24 themselves (the ± buttons show and hide them).
    extra_rows: list
    open_count: gr.State
    plus_btn: gr.Button
    minus_btn: gr.Button
    counter_md: gr.Markdown
    #: The wired functions by role (filled by :func:`wire_chain_keyframes`).
    fns: dict[str, Callable] = field(default_factory=dict)

    def inputs(self) -> list:
        """Every row's controls, flat, in row order
        (:func:`read_chain_keyframes` reads their values back)."""
        return [row[name] for row in self.rows for name in self.fields]


def build_chain_keyframes(reg, fields: tuple[str, ...]) -> ChainKeyframeControls:
    """Place the accordion and its rows (the first shown). A row's clip starts
    at the row's own number."""
    rows: list[dict] = []
    extra_rows: list = []
    with gr.Accordion(L("ckf_accordion"), open=False) as accordion:
        reg(accordion, "ckf_accordion", "label")
        for number in range(1, CKF_ROWS + 1):
            with gr.Row(visible=number <= KF_MIN_OPEN) as row_block:
                row: dict = {}
                row["clip"] = reg(gr.Dropdown(
                    choices=list(range(1, CHAIN_MAX_CLIPS + 1)), value=number,
                    label=L("ckf_lbl_clip")), "ckf_lbl_clip")
                # image_mode=None: the file goes up as it is.
                row["image"] = reg(gr.Image(label=L("lbl_kf_image"), type="filepath",
                                            image_mode=None), "lbl_kf_image")
                # No ``minimum``: a value below it fails every wiring that
                # reads this Number, the H3 tab's live lines among them.
                row["frame"] = reg(gr.Number(value=0, label=L("lbl_kf_frame_pos"),
                                             precision=0), "lbl_kf_frame_pos")
                if "strength" in fields:
                    row["strength"] = reg(gr.Slider(
                        0.0, 1.0, value=KF_STRENGTH_DEFAULT, step=0.05,
                        label=L("lbl_kf_strength")), "lbl_kf_strength")
            rows.append(row)
            if number > KF_MIN_OPEN:
                extra_rows.append(row_block)
        open_count = gr.State(KF_MIN_OPEN)
        with gr.Row():
            plus_btn = gr.Button("＋", scale=0)
            minus_btn = gr.Button("−", scale=0, interactive=False)
            counter_md = gr.Markdown(f"{KF_MIN_OPEN}/{CKF_ROWS}")
        reg(gr.Markdown(L("ckf_note"), elem_classes=["note"]), "ckf_note", "value")
        if fields is CKF_FIELDS_LTX:
            # LTX's grid (0 and 8n+1); MiniMax H3 takes any frame.
            reg(gr.Markdown(L("cap_kf_grid"), elem_classes=["note"]), "cap_kf_grid", "value")
    return ChainKeyframeControls(
        fields=fields, rows=rows, extra_rows=extra_rows, open_count=open_count,
        plus_btn=plus_btn, minus_btn=minus_btn, counter_md=counter_md)


def wire_chain_keyframes(controls: ChainKeyframeControls) -> None:
    """Wire the ± buttons (``presets.slot_step_state``). A hidden row loses its
    image, so only the images on the screen are sent. Only the row that changes
    is written: the page keeps an update to a row it has not drawn yet and
    applies it after drawing it, so a "hidden" sent early would hide the row
    when its turn comes."""
    c = controls

    def make_step(delta):
        def chain_keyframes_step(count):
            new_count, states, minus_on, plus_on, counter = slot_step_state(
                count, delta, KF_MIN_OPEN, CKF_ROWS)
            rows, images = [], []
            for number, (visible, _use) in enumerate(states, start=KF_MIN_OPEN + 1):
                changed = visible != (number <= count)
                rows.append(gr.update(visible=visible) if changed else gr.update())
                images.append(gr.update(value=None) if changed and not visible else gr.update())
            return (new_count, *rows, *images, gr.update(interactive=minus_on),
                    gr.update(interactive=plus_on), gr.update(value=counter))
        return chain_keyframes_step

    outputs = [c.open_count, *c.extra_rows, *(row["image"] for row in c.rows[KF_MIN_OPEN:]),
               c.minus_btn, c.plus_btn, c.counter_md]
    step_plus, step_minus = make_step(+1), make_step(-1)
    c.plus_btn.click(step_plus, inputs=c.open_count, outputs=outputs)
    c.minus_btn.click(step_minus, inputs=c.open_count, outputs=outputs)
    c.fns.update({"step_plus": step_plus, "step_minus": step_minus})


# --------------------------------------------------------------------------- #
# The values
# --------------------------------------------------------------------------- #


def read_chain_keyframes(flat: Sequence, fields: tuple[str, ...]) -> list[dict]:
    """The rows with an image, in row order, from
    :meth:`ChainKeyframeControls.inputs`' values: ``{"row", "clip", "path",
    "frame"}`` and, with it among ``fields``, ``"strength"``. ``row`` and
    ``clip`` count from 1 (the clip list's numbers); an empty position is 0."""
    out: list[dict] = []
    for row in range(CKF_ROWS):
        values = dict(zip(fields, flat[row * len(fields):(row + 1) * len(fields)]))
        if not values["image"]:
            continue
        keyframe = {"row": row + 1, "clip": values["clip"], "path": str(values["image"]),
                    "frame": int(values["frame"] or 0)}
        if "strength" in fields:
            strength = values["strength"]
            keyframe["strength"] = KF_STRENGTH_DEFAULT if strength is None else float(strength)
        out.append(keyframe)
    return out


def unused_clip_error(keyframes: Iterable[Mapping], used: Collection[int],
                      lang: str = _DEFAULT_LANG) -> str | None:
    """The first keyframe whose clip is not one of ``used`` (the numbers of the
    clips in use), in words; ``None`` without one."""
    for keyframe in keyframes:
        if keyframe["clip"] not in used:
            return L("ckf_msg_clip_unused", lang).format(row=keyframe["row"],
                                                         clip=keyframe["clip"])
    return None


def keyframe_paths(clips: Iterable[Mapping]) -> list[str]:
    """The files of the plan's clips (each clip's ``"keyframes"``), each once,
    in clip order, then row order: the upload order."""
    return list(dict.fromkeys(keyframe["path"] for clip in clips
                              for keyframe in clip["keyframes"]))


def conditioning_images(keyframes: Iterable[Mapping], ids: Mapping[str, str]) -> list[dict]:
    """One clip's ``conditioning_images``; ``ids`` maps each file to its upload
    id. ``strength`` rides where the row has one."""
    return [{"image_id": ids[keyframe["path"]], "frame_idx": keyframe["frame"],
             **({"strength": keyframe["strength"]} if "strength" in keyframe else {})}
            for keyframe in keyframes]
