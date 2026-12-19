"""The Generate tab's "Batch i2v" (one video per image): its controls
(:func:`build_ltx_batch_i2v`, called inside the Generate tab's left column
under the batch A2V accordion) and their wiring (:func:`wire_ltx_batch_i2v`,
called in ``ui.py``'s events section once the shared controls exist).

Shown on every base model (MiniMax H3 too: the same body, without the
keyframe strength). The rows run on ``ltx_batch_i2v.get_i2v_runner()``'s
thread; a ``gr.Timer`` reads them back while it runs. No ``demo.load`` of its
own.

Static labels go through ``reg``. The result table's headings and cells and
the count line follow the language dropdown on their own wiring (the batch
A2V's ``on_batch_lang_switch`` way), so ``switch_language``'s outputs do not
grow.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import gradio as gr

from .batch import STATE_IDLE
from .h3_batch_chain_ui import _stat_cell, chain_summary_text
from .h3_shared import H3Shared
from .i18n import L, _DEFAULT_LANG
from .ltx_batch_i2v import (
    BATCH_I2V_FIELDS,
    GENERATE_FIELDS,
    ImageRow,
    get_i2v_runner,
    make_batch_i2v_scan,
    make_batch_i2v_start,
)
from .manifest import STAT_DONE


@dataclass
class BatchI2vControls:
    """What :func:`build_ltx_batch_i2v` placed. ``fields`` maps every
    :data:`ltx_batch_i2v.BATCH_I2V_FIELDS` name to its control."""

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
    #: The wired functions by role (filled by :func:`wire_ltx_batch_i2v`).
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


def build_ltx_batch_i2v(reg) -> BatchI2vControls:
    """Place the accordion and its controls (inside the Generate tab)."""
    fields: dict = {}
    with gr.Accordion(L("bi2v_accordion"), open=False) as accordion:
        reg(accordion, "bi2v_accordion", "label")
        reg(gr.Markdown(L("bi2v_note"), elem_classes=["note"]), "bi2v_note", "value")
        with gr.Row():
            fields["img_dir"] = reg(gr.Textbox(label=L("bi2v_lbl_img_dir")),
                                    "bi2v_lbl_img_dir")
            fields["out_dir"] = reg(gr.Textbox(label=L("h3b_lbl_out_dir"),
                                               info=L("bi2v_info_out_dir")), "h3b_lbl_out_dir")
            reg(fields["out_dir"], "bi2v_info_out_dir", "info")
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


def _view(lines, rows, lang: str) -> tuple:
    """``(status, summary, table, rows_state)``; the last three untouched when
    ``rows`` is ``None`` (refused before the scan)."""
    status = gr.update(value="\n\n".join(lines))
    if rows is None:
        return status, gr.update(), gr.update(), gr.update()
    return (status, gr.update(value=chain_summary_text(rows, lang)),
            gr.update(value=image_rows_to_table(rows, lang)), rows)


def wire_ltx_batch_i2v(controls: BatchI2vControls, shared: H3Shared,
                       generate: Mapping, keyframes: Sequence) -> None:
    """Wire the accordion. ``generate`` maps every
    :data:`ltx_batch_i2v.GENERATE_FIELDS` name to its Generate tab control;
    ``keyframes`` is the Generate tab's keyframe slots, flat, in slot order
    (``ui.py``'s ``kf_inputs``)."""
    b = controls

    # 1) Scan: a preview of the rows (Start scans again).
    scan = make_batch_i2v_scan()

    def ltx_batch_i2v_scan(*values):
        lines, rows, lang = scan(*values)
        return _view(lines, rows, lang)

    b.scan_btn.click(ltx_batch_i2v_scan,
                     inputs=[*b.own_inputs(), shared.config_state, shared.lang_dd],
                     outputs=[b.status_md, b.summary_md, b.result_table, b.rows_state])

    # 2) Start: the Generate tab's values frozen, the scan, the thread; the
    #    timer runs while the runner does.
    start = make_batch_i2v_start(shared.api)

    def ltx_batch_i2v_start(*values):
        lines, rows, lang = start(*values)
        active = get_i2v_runner().state != STATE_IDLE
        return (*_view(lines, rows, lang), gr.update(active=active))

    b.start_btn.click(
        ltx_batch_i2v_start,
        inputs=[shared.prompt, *(generate[name] for name in GENERATE_FIELDS), *keyframes,
                *shared.tail_inputs(), *b.own_inputs(), shared.config_state],
        outputs=[b.status_md, b.summary_md, b.result_table, b.rows_state, b.timer])

    # 3) Stop: no further row is sent; the current job is cancelled (the
    #    batch A2V's stop).
    def ltx_batch_i2v_stop(lang):
        get_i2v_runner().request_stop()
        gr.Info(L("batch_msg_stopped", lang))

    b.stop_btn.click(ltx_batch_i2v_stop, inputs=shared.lang_state, outputs=None)

    # 4) The timer: the runner's rows into the table; it stops itself once
    #    the runner is idle (the last state stays shown).
    def ltx_batch_i2v_tick(lang):
        runner = get_i2v_runner()
        rows = runner.snapshot_rows()
        lang = lang or _DEFAULT_LANG
        return (gr.update(value=chain_summary_text(rows, lang)),
                gr.update(value=image_rows_to_table(rows, lang)), rows,
                gr.update(active=runner.state != STATE_IDLE))

    b.timer.tick(ltx_batch_i2v_tick, inputs=shared.lang_dd,
                 outputs=[b.summary_md, b.result_table, b.rows_state, b.timer])

    # 5) The language: the table's headings and cells, the count line.
    def ltx_batch_i2v_on_lang(lang, rows):
        lang = lang or _DEFAULT_LANG
        rows = rows or []
        return (gr.update(value=chain_summary_text(rows, lang)),
                gr.update(headers=result_headers(lang), value=image_rows_to_table(rows, lang)))

    shared.lang_dd.change(ltx_batch_i2v_on_lang, inputs=[shared.lang_dd, b.rows_state],
                          outputs=[b.summary_md, b.result_table], show_progress="hidden")

    b.fns.update({"scan": ltx_batch_i2v_scan, "start": ltx_batch_i2v_start,
                  "stop": ltx_batch_i2v_stop, "tick": ltx_batch_i2v_tick,
                  "on_lang": ltx_batch_i2v_on_lang})
