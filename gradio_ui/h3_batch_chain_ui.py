"""MiniMax H3's batch chain ("Batch Chained"): its controls
(:func:`build_h3_batch_chain`, called inside the H3 chain tab under its two
columns) and their wiring (:func:`wire_h3_batch_chain`, called in ``ui.py``'s
events section right after the chain tab's).

The accordion is built hidden and shown while the loaded base model publishes
``constraints.reference`` (MiniMax H3). The rows run on
``h3_batch_chain.get_chain_runner()``'s thread; a ``gr.Timer`` reads them back
while it runs. No ``demo.load`` of its own.

Static labels go through ``reg``. The result table's headings and cells and
the count line follow the language on their own wiring (the batch
A2V's ``on_batch_lang_switch`` way), so ``switch_language``'s outputs do not
grow.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import gradio as gr

from .batch import STATE_IDLE
from .constraints import scope_constraints
from .generation_shared import GenerationShared
from .h3_batch_chain import (
    H3_BATCH_FIELDS,
    SKIP_NO_MATERIAL,
    ChainRow,
    get_chain_runner,
    make_h3_batch_chain_scan,
    make_h3_batch_chain_start,
)
from .h3_requests import reference_tag, takes
from .i18n import L, _DEFAULT_LANG
from .manifest import STAT_DONE, STAT_FAILED, STAT_GENERATING, STAT_SKIP, STAT_WAITING

if TYPE_CHECKING:
    from .h3_chain_ui import H3ChainControls

#: The reference folder table's headings: fixed English, explained by the note.
REF_TABLE_HEADERS = ["Clip", "Kind", "No.", "Folder"]
#: The empty rows the table starts with.
REF_TABLE_ROWS = 8

#: The status cell (the batch A2V table's icons and words).
_STAT_DISPLAY = {
    STAT_WAITING: ("⚪", "batch_stat_waiting"),
    STAT_GENERATING: ("⏳", "batch_stat_generating"),
    STAT_DONE: ("✅", "batch_stat_done"),
    STAT_FAILED: ("❌", "batch_stat_failed"),
    STAT_SKIP: ("⛔", "batch_stat_skip"),
}
#: The start source cell's icons (the panel's *2V column: v2v / i2v).
_SOURCE_ICON = {"video": "🎬", "image": "🖼️"}


@dataclass
class H3BatchChainControls:
    """What :func:`build_h3_batch_chain` placed. ``fields`` maps every
    :data:`H3_BATCH_FIELDS` name to its control."""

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
    #: The wired functions by role (filled by :func:`wire_h3_batch_chain`).
    fns: dict[str, Callable] = field(default_factory=dict)

    def own_inputs(self) -> list:
        """The batch's controls in :data:`H3_BATCH_FIELDS` order."""
        return [self.fields[name] for name in H3_BATCH_FIELDS]


def result_headers(lang: str = _DEFAULT_LANG) -> list[str]:
    return [L("batch_col_queue", lang), L("h3b_col_name", lang), L("h3b_col_source", lang),
            L("h3b_col_refs", lang), L("batch_col_stat", lang), L("h3b_col_result", lang)]


def _stat_cell(stat: str, lang: str) -> str:
    icon, key = _STAT_DISPLAY.get(stat, ("", None))
    return f"{icon} {L(key, lang) if key else stat}".strip()


def _refs_cell(row: ChainRow, lang: str) -> str:
    """``Clip 2: Picture 1: a.png, Audio 1: v.wav; Clip 3: ...`` (tags without
    the angle brackets)."""
    parts = []
    for i, clip_refs in enumerate(row.refs):
        if clip_refs:
            files = ", ".join(f"{reference_tag(kind, number)[1:-1]}: {os.path.basename(path)}"
                              for kind, number, path in clip_refs)
            parts.append(f"{L(f'clip{i + 1}', lang)}: {files}")
    return "; ".join(parts)


def chain_rows_to_table(rows: Sequence[ChainRow], lang: str = _DEFAULT_LANG) -> list[list]:
    """The result table's rows: number, file name, start source, references,
    status, output (Done) or the reason."""
    table: list[list] = []
    for row in rows:
        source = ""
        if row.source_kind in _SOURCE_ICON and row.source_path:
            source = f"{_SOURCE_ICON[row.source_kind]} {os.path.basename(row.source_path)}"
        if row.stat == STAT_DONE:
            result = row.output
        elif row.error == SKIP_NO_MATERIAL:
            result = L("h3b_msg_no_material", lang)
        else:
            result = row.error
        table.append([row.queue, row.name, source, _refs_cell(row, lang),
                      _stat_cell(row.stat, lang), result])
    return table


def chain_summary_text(rows: Sequence[ChainRow], lang: str = _DEFAULT_LANG) -> str:
    """The count line (``batch_msg_summary``); ``""`` with no rows."""
    if not rows:
        return ""
    counts = {stat: sum(1 for r in rows if r.stat == stat)
              for stat in (STAT_DONE, STAT_FAILED, STAT_SKIP, STAT_WAITING)}
    return L("batch_msg_summary", lang).format(
        done=counts[STAT_DONE], failed=counts[STAT_FAILED], skip=counts[STAT_SKIP],
        waiting=counts[STAT_WAITING])


def build_h3_batch_chain(reg) -> H3BatchChainControls:
    """Place the accordion and its controls (inside the H3 chain tab)."""
    fields: dict = {}
    with gr.Accordion(L("h3b_accordion"), open=False, visible=False) as accordion:
        reg(accordion, "h3b_accordion", "label")
        reg(gr.Markdown(L("h3b_note_material"), elem_classes=["note"]),
            "h3b_note_material", "value")
        with gr.Row():
            fields["start_dir"] = reg(gr.Textbox(label=L("h3b_lbl_start_dir")),
                                      "h3b_lbl_start_dir")
            fields["out_dir"] = reg(gr.Textbox(label=L("h3b_lbl_out_dir"),
                                               info=L("h3b_info_out_dir")), "h3b_lbl_out_dir")
            reg(fields["out_dir"], "h3b_info_out_dir", "info")
        with gr.Row():
            fields["joined"] = reg(gr.Checkbox(value=True, label=L("h3b_chk_joined")),
                                   "h3b_chk_joined")
            fields["follow"] = reg(gr.Checkbox(value=True, label=L("h3b_chk_follow")),
                                   "h3b_chk_follow")
        reg(gr.Markdown(L("h3b_note_table"), elem_classes=["note"]), "h3b_note_table", "value")
        fields["ref_table"] = reg(gr.Dataframe(
            headers=list(REF_TABLE_HEADERS), datatype="str", column_count=(4, "fixed"),
            type="array", interactive=True, label=L("h3b_lbl_ref_table"),
            value=[["", "", "", ""] for _ in range(REF_TABLE_ROWS)]), "h3b_lbl_ref_table")
        with gr.Row():
            scan_btn = reg(gr.Button(L("h3b_btn_scan")), "h3b_btn_scan", "value")
            start_btn = reg(gr.Button(L("h3b_btn_start"), variant="primary"),
                            "h3b_btn_start", "value")
            stop_btn = reg(gr.Button(L("batch_stop"), variant="stop"), "batch_stop", "value")
        status_md = gr.Markdown("", elem_classes=["note"])
        summary_md = gr.Markdown("")
        result_table = gr.Dataframe(
            headers=result_headers("en"), datatype="str", column_count=(6, "fixed"),
            interactive=False, wrap=True, max_height=360, value=[])
        rows_state = gr.State([])
        timer = gr.Timer(2.0, active=False)
    return H3BatchChainControls(
        accordion=accordion, fields=fields, scan_btn=scan_btn, start_btn=start_btn,
        stop_btn=stop_btn, status_md=status_md, summary_md=summary_md,
        result_table=result_table, rows_state=rows_state, timer=timer)


def _view(lines, rows, lang: str) -> tuple:
    """``(status, summary, table, rows_state)``; the last three untouched when
    ``rows`` is ``None`` (refused before any scan)."""
    status = gr.update(value="\n\n".join(lines))
    if rows is None:
        return status, gr.update(), gr.update(), gr.update()
    return (status, gr.update(value=chain_summary_text(rows, lang)),
            gr.update(value=chain_rows_to_table(rows, lang)), rows)


def wire_h3_batch_chain(chain_controls: H3ChainControls, shared: GenerationShared) -> None:
    """Wire the accordion. The scope wiring hides its progress
    (VERIFICATION_LOG §35)."""
    b = chain_controls.batch

    # 1) The loaded base model: the accordion.
    def h3_batch_chain_on_scope(scope_v):
        return gr.update(visible=takes(scope_constraints(scope_v), "reference"))

    shared.gen_scope_state.change(h3_batch_chain_on_scope, inputs=shared.gen_scope_state,
                                  outputs=b.accordion, show_progress="hidden")

    # 2) Scan: a preview of the rows (Start scans again).
    scan = make_h3_batch_chain_scan()

    def h3_batch_chain_scan(*values):
        lines, rows, lang = scan(*values)
        return _view(lines, rows, lang)

    uses = [slot["enabled"] for slot in chain_controls.slots]
    b.scan_btn.click(h3_batch_chain_scan,
                     inputs=[*b.own_inputs(), *uses, shared.config_state, shared.lang_state],
                     outputs=[b.status_md, b.summary_md, b.result_table, b.rows_state])

    # 3) Start: the chain tab's values frozen, the scan, the thread; the timer
    #    runs while the runner does.
    start = make_h3_batch_chain_start(shared.api)

    def h3_batch_chain_start(*values):
        lines, rows, lang = start(*values)
        active = get_chain_runner().state != STATE_IDLE
        return (*_view(lines, rows, lang), gr.update(active=active))

    b.start_btn.click(
        h3_batch_chain_start,
        inputs=[shared.prompt, *chain_controls.own_inputs(), *shared.tail_inputs(),
                *b.own_inputs(), shared.config_state],
        outputs=[b.status_md, b.summary_md, b.result_table, b.rows_state, b.timer])

    # 4) Stop: no further row is sent; the current job is cancelled (the
    #    batch A2V's stop).
    def h3_batch_chain_stop(lang):
        get_chain_runner().request_stop()
        gr.Info(L("batch_msg_stopped", lang))

    b.stop_btn.click(h3_batch_chain_stop, inputs=shared.lang_state, outputs=None)

    # 5) The timer: the runner's rows into the table; it stops itself once
    #    the runner is idle (the last state stays shown).
    def h3_batch_chain_tick(lang):
        runner = get_chain_runner()
        rows = runner.snapshot_rows()
        lang = lang or _DEFAULT_LANG
        return (gr.update(value=chain_summary_text(rows, lang)),
                gr.update(value=chain_rows_to_table(rows, lang)), rows,
                gr.update(active=runner.state != STATE_IDLE))

    b.timer.tick(h3_batch_chain_tick, inputs=shared.lang_state,
                 outputs=[b.summary_md, b.result_table, b.rows_state, b.timer])

    # 6) The language: the table's headings and cells, the count line.
    def h3_batch_chain_on_lang(lang, rows):
        lang = lang or _DEFAULT_LANG
        rows = rows or []
        return (gr.update(value=chain_summary_text(rows, lang)),
                gr.update(headers=result_headers(lang), value=chain_rows_to_table(rows, lang)))

    shared.lang_state.change(h3_batch_chain_on_lang, inputs=[shared.lang_state, b.rows_state],
                             outputs=[b.summary_md, b.result_table], show_progress="hidden")

    b.fns.update({"on_scope": h3_batch_chain_on_scope, "scan": h3_batch_chain_scan,
                  "start": h3_batch_chain_start, "stop": h3_batch_chain_stop,
                  "tick": h3_batch_chain_tick, "on_lang": h3_batch_chain_on_lang})
