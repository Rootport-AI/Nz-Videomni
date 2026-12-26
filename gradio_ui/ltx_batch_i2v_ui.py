"""The image-folder batches' controls and wiring: the Generate tab's "Batch
i2v" (one video per image; :func:`build_ltx_batch_i2v`, called inside the
Generate tab's left column under the batch A2V accordion, and
:func:`wire_ltx_batch_i2v`) and the LTX Clip Chain tab's "Batch i2v-long" (one
chain per image; :func:`build_ltx_batch_i2v_long`, called full width under
that tab's two columns, and :func:`wire_ltx_batch_i2v_long`). The two wire
functions are called in ``ui.py``'s events section once the shared controls
exist.

Both accordions have the same controls and the same five wirings, named
``ltx_batch_i2v_*`` and ``ltx_batch_i2v_long_*``. Batch i2v is shown on every
base model (MiniMax H3 too: the same body, without the keyframe strength);
Batch i2v-long follows its tab, which MiniMax H3 hides. Each runs its rows on
its own runner's thread (``ltx_batch_i2v.get_i2v_runner()`` /
``get_i2v_long_runner()``); a ``gr.Timer`` reads them back while it runs. No
``demo.load`` of their own.

Static labels go through ``reg``. The result table's headings and cells and
the count line follow the language on their own wiring (the batch
A2V's ``on_batch_lang_switch`` way), so ``switch_language``'s outputs do not
grow.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import gradio as gr

from .batch import STATE_IDLE
from .generation_shared import GenerationShared
from .h3_batch_chain_ui import _stat_cell, chain_summary_text
from .i18n import L, _DEFAULT_LANG
from .ltx_batch_i2v import (
    BATCH_I2V_FIELDS,
    CHAIN_TAB_FIELDS,
    GENERATE_FIELDS,
    I2V_LONG_OUT_SUFFIX,
    ImageRow,
    get_i2v_long_runner,
    get_i2v_runner,
    make_batch_i2v_long_start,
    make_batch_i2v_scan,
    make_batch_i2v_start,
)
from .ltx_chain import CHAIN_EXTRA_DEFAULTS
from .manifest import STAT_DONE


@dataclass
class BatchI2vControls:
    """What :func:`build_ltx_batch_i2v` / :func:`build_ltx_batch_i2v_long`
    placed. ``fields`` maps every :data:`ltx_batch_i2v.BATCH_I2V_FIELDS` name
    to its control."""

    accordion: gr.Accordion
    fields: dict
    scan_btn: gr.Button
    start_btn: gr.Button
    stop_btn: gr.Button
    status_md: gr.Markdown
    summary_md: gr.Markdown
    result_table: gr.Dataframe
    #: The rows the result table shows (the language switch redraws them).
    rows_state: gr.State
    timer: gr.Timer
    #: The wired functions by role (filled by the wire functions).
    fns: dict[str, Callable] = field(default_factory=dict)

    def own_inputs(self) -> list:
        """The batch's controls in :data:`BATCH_I2V_FIELDS` order."""
        return [self.fields[name] for name in BATCH_I2V_FIELDS]


def result_headers(lang: str = _DEFAULT_LANG) -> list[str]:
    return [L("batch_col_queue", lang), L("h3b_col_name", lang), L("batch_col_stat", lang),
            L("h3b_col_result", lang)]


def image_rows_to_table(rows: Sequence[ImageRow], lang: str = _DEFAULT_LANG) -> list[list]:
    """The result table's rows: number, image name, status, output (Done) or
    the error."""
    return [[row.queue, row.name, _stat_cell(row.stat, lang),
             row.output if row.stat == STAT_DONE else row.error] for row in rows]


def _build(reg, accordion_key: str, note_key: str, out_info_key: str) -> BatchI2vControls:
    fields: dict = {}
    with gr.Accordion(L(accordion_key), open=False) as accordion:
        reg(accordion, accordion_key, "label")
        reg(gr.Markdown(L(note_key), elem_classes=["note"]), note_key, "value")
        with gr.Row():
            fields["img_dir"] = reg(gr.Textbox(label=L("bi2v_lbl_img_dir")),
                                    "bi2v_lbl_img_dir")
            fields["out_dir"] = reg(gr.Textbox(label=L("h3b_lbl_out_dir"),
                                               info=L(out_info_key)), "h3b_lbl_out_dir")
            reg(fields["out_dir"], out_info_key, "info")
        with gr.Row():
            scan_btn = reg(gr.Button(L("bi2v_btn_scan")), "bi2v_btn_scan", "value")
            start_btn = reg(gr.Button(L("h3b_btn_start"), variant="primary"),
                            "h3b_btn_start", "value")
            stop_btn = reg(gr.Button(L("batch_stop"), variant="stop"), "batch_stop", "value")
        status_md = gr.Markdown("", elem_classes=["note"])
        summary_md = gr.Markdown("")
        result_table = gr.Dataframe(
            headers=result_headers("en"), datatype="str", column_count=(4, "fixed"),
            interactive=False, wrap=True, max_height=360, value=[])
        rows_state = gr.State([])
        timer = gr.Timer(2.0, active=False)
    return BatchI2vControls(
        accordion=accordion, fields=fields, scan_btn=scan_btn, start_btn=start_btn,
        stop_btn=stop_btn, status_md=status_md, summary_md=summary_md,
        result_table=result_table, rows_state=rows_state, timer=timer)


def build_ltx_batch_i2v(reg) -> BatchI2vControls:
    """Place Batch i2v's accordion and its controls (inside the Generate tab)."""
    return _build(reg, "bi2v_accordion", "bi2v_note", "bi2v_info_out_dir")


def build_ltx_batch_i2v_long(reg) -> BatchI2vControls:
    """Place Batch i2v-long's accordion and its controls (inside the LTX Clip
    Chain tab)."""
    return _build(reg, "bi2vl_accordion", "bi2vl_note", "bi2vl_info_out_dir")


def _view(lines, rows, lang: str) -> tuple:
    """``(status, summary, table, rows_state)``; the last three untouched when
    ``rows`` is ``None`` (refused before the scan)."""
    status = gr.update(value="\n\n".join(lines))
    if rows is None:
        return status, gr.update(), gr.update(), gr.update()
    return (status, gr.update(value=chain_summary_text(rows, lang)),
            gr.update(value=image_rows_to_table(rows, lang)), rows)


def _named(fn: Callable, name: str) -> Callable:
    fn.__name__ = fn.__qualname__ = name
    return fn


def _wire(b: BatchI2vControls, shared: GenerationShared, *, prefix: str, start_inputs: list,
          scan: Callable, start: Callable, get_runner: Callable) -> None:
    """The five wirings of an image-folder batch, their functions named
    ``{prefix}_scan`` / ``_start`` / ``_stop`` / ``_tick`` / ``_on_lang``."""

    # 1) Scan: a preview of the rows (Start scans again).
    def scan_rows(*values):
        lines, rows, lang = scan(*values)
        return _view(lines, rows, lang)

    b.scan_btn.click(_named(scan_rows, f"{prefix}_scan"),
                     inputs=[*b.own_inputs(), shared.config_state, shared.lang_state],
                     outputs=[b.status_md, b.summary_md, b.result_table, b.rows_state])

    # 2) Start: the tab's values frozen, the scan, the thread; the timer runs
    #    while the runner does.
    def start_rows(*values):
        lines, rows, lang = start(*values)
        active = get_runner().state != STATE_IDLE
        return (*_view(lines, rows, lang), gr.update(active=active))

    b.start_btn.click(
        _named(start_rows, f"{prefix}_start"), inputs=start_inputs,
        outputs=[b.status_md, b.summary_md, b.result_table, b.rows_state, b.timer])

    # 3) Stop: no further row is sent; the current job is cancelled (the
    #    batch A2V's stop).
    def stop_rows(lang):
        get_runner().request_stop()
        gr.Info(L("batch_msg_stopped", lang))

    b.stop_btn.click(_named(stop_rows, f"{prefix}_stop"), inputs=shared.lang_state,
                     outputs=None)

    # 4) The timer: the runner's rows into the table; it stops itself once
    #    the runner is idle (the last state stays shown).
    def tick(lang):
        runner = get_runner()
        rows = runner.snapshot_rows()
        lang = lang or _DEFAULT_LANG
        return (gr.update(value=chain_summary_text(rows, lang)),
                gr.update(value=image_rows_to_table(rows, lang)), rows,
                gr.update(active=runner.state != STATE_IDLE))

    b.timer.tick(_named(tick, f"{prefix}_tick"), inputs=shared.lang_state,
                 outputs=[b.summary_md, b.result_table, b.rows_state, b.timer])

    # 5) The language: the table's headings and cells, the count line.
    def on_lang(lang, rows):
        lang = lang or _DEFAULT_LANG
        rows = rows or []
        return (gr.update(value=chain_summary_text(rows, lang)),
                gr.update(headers=result_headers(lang), value=image_rows_to_table(rows, lang)))

    shared.lang_state.change(_named(on_lang, f"{prefix}_on_lang"),
                             inputs=[shared.lang_state, b.rows_state],
                             outputs=[b.summary_md, b.result_table], show_progress="hidden")

    b.fns.update({"scan": scan_rows, "start": start_rows, "stop": stop_rows, "tick": tick,
                  "on_lang": on_lang})


def wire_ltx_batch_i2v(controls: BatchI2vControls, shared: GenerationShared,
                       generate: Mapping, keyframes: Sequence) -> None:
    """Wire Batch i2v. ``generate`` maps every
    :data:`ltx_batch_i2v.GENERATE_FIELDS` name to its Generate tab control;
    ``keyframes`` is the Generate tab's keyframe slots, flat, in slot order
    (``ui.py``'s ``kf_inputs``)."""
    _wire(controls, shared, prefix="ltx_batch_i2v",
          start_inputs=[shared.prompt, *(generate[name] for name in GENERATE_FIELDS),
                        *keyframes, *shared.tail_inputs(), *controls.own_inputs(),
                        shared.config_state],
          scan=make_batch_i2v_scan(), start=make_batch_i2v_start(shared.api),
          get_runner=get_i2v_runner)


def wire_ltx_batch_i2v_long(controls: BatchI2vControls, shared: GenerationShared,
                            chain: Mapping, slots: Sequence, extras: Mapping) -> None:
    """Wire Batch i2v-long. ``chain`` maps every
    :data:`ltx_batch_i2v.CHAIN_TAB_FIELDS` name to its Clip Chain tab control;
    ``slots`` is the tab's clip slots, flat, in slot order (``ui.py``'s
    ``chain_clip_inputs``); ``extras`` maps every ``CHAIN_EXTRA_DEFAULTS`` name
    to its control (``ui.py``'s ``chain_extra_controls``)."""
    _wire(controls, shared, prefix="ltx_batch_i2v_long",
          start_inputs=[shared.prompt, *(chain[name] for name in CHAIN_TAB_FIELDS), *slots,
                        *(extras[name] for name in CHAIN_EXTRA_DEFAULTS),
                        *shared.tail_inputs(), *controls.own_inputs(), shared.config_state],
          scan=make_batch_i2v_scan(I2V_LONG_OUT_SUFFIX),
          start=make_batch_i2v_long_start(shared.api), get_runner=get_i2v_long_runner)
