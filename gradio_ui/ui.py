"""UI assembly: ``build_ui()`` assembles the top common bar, the shared
prompt / Negative Prompt (NAG) area above the tabs, and gr.Tabs (Generate /
Clip Chain / Clip Chain (MiniMax H3) / Edit (LTX) / Edit (MiniMax H3) / Style
LoRA / Jobs / MP4 Info / Settings).
"""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr

from .adapters import ADAPTER_NONE, build_adapter_choices
from .adapters import (
    MODEL_CATEGORIES,
    MODEL_DEFAULT,
    active_base_model,
    active_unsupported_features,
    build_base_model_choices,
    build_model_choices,
    build_style_gallery,
    model_active_value,
    style_lora_names,
)
from .api_client import ApiClient
from .dynamic_prompts import (
    DYNAMIC_PROMPTS_ENABLED_DEFAULT,
    DYNAMIC_PROMPTS_LINK_SEED_DEFAULT,
    DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT,
)
from .formatting import (
    build_jobs_rows,
    format_job_error,
    format_status,
    jobs_table_headers,
)
from .handlers import (
    ATTENTION_BACKEND_DEFAULT,
    BLOCK_SWAP_PREFETCH_DEFAULT,
    EMBED_MP4_METADATA_DEFAULT,
    FUSED_GGUF_DEQUANT_KERNEL_DEFAULT,
    KEEP_RESIDENT_DEFAULT,
    KEEP_RESIDENT_EMBEDDINGS_DEFAULT,
    SPARK_H3_FULL_STEPS_DEFAULT,
    SPARK_H3_RATIO_PERCENT_DEFAULT,
    VRAM16_MODE_DEFAULT_H3,
    a2v_audio_change_handler,
    delete_finished_jobs,
    fetch_config_safe,
    make_chain_handler,
    make_generate_handler,
    make_join_handler,
    make_mp4_info_handler,
    on_config_retry_tick,
)
from .handlers import fetch_models_safe, load_selected_models
from .handlers import (
    _resolve_fps,
    _resolve_poll,
    suggest_frames_for_audio,
)
from .ltx_chain import CHAIN_EXTRA_DEFAULTS
from .chain_keyframes import (
    CKF_FIELDS_LTX,
    build_chain_keyframes,
    read_chain_keyframes,
    wire_chain_keyframes,
)
from . import manifest as batch_manifest
from .batch import (
    BatchSnapshot,
    STATE_IDLE,
    get_runner,
    prepare_batch_rows,
    rows_have_lora_tokens,
    scan_wav_folder_h3,
)
from .h3_requests import (
    NOTICE_FL2VA,
    NOTICE_NONE,
    NOTICE_REF2VA,
    reference_files,
    reference_notices,
    reference_tag_line,
    references_sent,
    sequence_references,
    source_audio_strength_spec,
    takes,
    weights_from_models,
)
from .feature_scope import GATED_CONTROLS, RESET_VALUES, hidden_controls
from .generation_shared import GenerationShared
from .h3_batch_chain_ui import wire_h3_batch_chain
from .h3_chain import context_spec, frame_choices, overlap_spec
from .h3_chain_ui import build_h3_chain_tab, wire_h3_chain
from .h3_edit_ui import build_h3_edit_tab, wire_h3_edit
from .ltx_batch_i2v_ui import (
    build_ltx_batch_i2v,
    build_ltx_batch_i2v_long,
    wire_ltx_batch_i2v,
    wire_ltx_batch_i2v_long,
)
from .ltx_edit_ui import build_ltx_edit_tab, wire_ltx_edit
from .manifest import (
    IMAGE_SHARED,
    MAX_FRAMES,
    STAT_DONE,
    STAT_FAILED,
    STAT_GENERATING,
    STAT_SKIP,
    STAT_WAITING,
)
from .i18n import L
from .presets import (
    CHAIN_MAX_CLIPS,
    CHAIN_MIN_OPEN,
    KF_MAX_SLOTS,
    KF_MIN_OPEN,
    KF_STRENGTH_DEFAULT,
    PRESETS,
    apply_chain_preset,
    apply_preset,
    build_preset_choices,
    # Aliased: build_ui has a gr.Markdown named ``chain_preset_warning``
    # (the warning's display), which would shadow the function.
    chain_preset_warning as compute_chain_preset_warning,
    compute_chain_duration_label,
    format_duration_label,
    pick_default_preset,
    slot_step_state,
)
from .styles import CUSTOM_CSS
from .constraints import (
    FAST_VAE_CHOICES,
    LTX_CONSTRAINTS,
    PI_H3_OFF,
    active_scope,
    default_scope,
    fast_vae_choices,
    field_labels,
    pi_h3_sampling_updates,
    scope_constraints,
    single_scope_updates,
    split_fast_vae,
)
from .comfort import (
    COMFORT_TABLE_COLUMNS,
    STAGE2_WINDOW_DEFAULT,
    build_stage2_window_choices,
    comfort_table_rows,
    effective_acceleration_fields,
    engine_info_from_models,
    pi_h3_availability,
    single_comfort_frames,
    single_comfort_text,
    single_ltx_comfort_frames,
    stage2_window_choices_for,
    status_availability,
    weight_class_from_models,
)

#: The Reference notice codes (h3_requests.reference_notices) -> i18n keys.
_REF_NOTICE_KEYS = {NOTICE_FL2VA: "ref_notice_fl2va",
                    NOTICE_REF2VA: "ref_notice_ref2va",
                    NOTICE_NONE: "ref_notice_none"}


#: Client-side re-application of the HTML ``min`` attribute (the browser's
#: arrow-key step-snap base) of the Generate tab's width / height / frames
#: Numbers after the loaded base model's constraints changed. ``min`` is not a
#: server-side prop on purpose (see the width Number's note in build_ui), so it
#: is read back from what the label already shows: the multiple in the
#: width / height label, ``step`` + ``offset`` (the first grid value) from the
#: ``<step>n+<offset>`` in the frames label. Labels and grid come from one
#: place (gradio_ui/constraints.field_labels), so they cannot disagree.
_GEN_MIN_FROM_LABELS_JS = r"""() => {
    const labelOf = (id) => {
        const el = document.getElementById(id);
        const span = el && el.querySelector('[data-testid="block-info"]');
        return span ? span.textContent || '' : '';
    };
    const setMin = (id, v) => {
        const el = document.getElementById(id);
        const inp = el && el.querySelector('input');
        if (inp && Number.isFinite(v)) inp.setAttribute('min', String(v));
    };
    try {
        ['gen_width', 'gen_height'].forEach((id) => {
            const m = labelOf(id).match(/(\d+)/);
            if (m) setMin(id, parseInt(m[1], 10));
        });
        const g = labelOf('gen_num_frames').match(/(\d+)n\+(\d+)/);
        if (g) setMin('gen_num_frames', parseInt(g[1], 10) + parseInt(g[2], 10));
    } catch (e) { /* cosmetic only: the precheck and the server still guard */ }
}"""


def build_spill_rows(config: dict | None,
                     engine_family: str | None = None) -> list[list]:
    """Rows for the Settings comfort-limit table: the WebUI's six resolutions
    x seven columns (:func:`gradio_ui.comfort.comfort_table_rows`) from the
    /config limits, for the loaded engine family (``engine_family``, from GET
    /models). Empty unless that family is an LTX one -- also while it is
    unknown (``None`` / ``""``), as in the WebUI."""
    return comfort_table_rows((config or {}).get("limits"), engine_family)


def spill_table_headers(lang: str) -> list[str]:
    """The Settings comfort-limit table's headers: the resolution, then one
    per :data:`gradio_ui.comfort.COMFORT_TABLE_COLUMNS`."""
    return [L("col_res", lang), *(L(key, lang) for key, _source in COMFORT_TABLE_COLUMNS)]


# --------------------------------------------------------------------------- #
# Batch A2V — pure display/formatting helpers. Kept module-level here (not in
# batch.py) so the UI wiring below stays terse; none of them touch Gradio
# state, so they are trivially reusable + testable.
# --------------------------------------------------------------------------- #
# Image extensions offered in the per-row image dropdown (mirrors the Generate
# tab's gr.Image filepath input's practical set).
_BATCH_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")

# Initial per-column widths for the 7-column batch table (gr.Dataframe
# ``column_widths``, supported in Gradio 6.19). FIXED PIXEL widths (not
# percentages): with pixels the compiled Dataframe frontend (Gradio 6.19)
# sizes the header table to the SUM of the column widths, so once that sum
# (here 1270px) exceeds the accordion's width the ``.table-wrap`` container
# (``overflow-x:auto`` in the compiled Dataframe CSS) shows a HORIZONTAL
# SCROLLBAR instead of squeezing every column. A percentage list, by
# contrast, is always resolved as a fraction of the viewport width so it can
# never overflow — it shrinks the Prompt column rather than scrolling.
# ``wrap=True`` is set, so the 480px Prompt column is always clickable and
# only text longer than 480px wraps inside its own cell.
# Columns: # / Audio / dur. / Image / Prompt / Status / Output.
_BATCH_COL_WIDTHS = ["50px", "220px", "70px", "140px", "480px", "90px", "220px"]

# Row-status -> (emoji, i18n key). The emoji is theme-independent (no CSS
# colouring, which is fragile across Gradio themes); the label localizes.
_BATCH_STAT_DISPLAY = {
    STAT_WAITING: ("⚪", "batch_stat_waiting"),      # white circle
    STAT_GENERATING: ("⏳", "batch_stat_generating"),  # hourglass
    STAT_DONE: ("✅", "batch_stat_done"),            # check mark
    STAT_FAILED: ("❌", "batch_stat_failed"),        # cross mark
    STAT_SKIP: ("⛔", "batch_stat_skip"),            # no-entry
}

# scan_wav_folder's skip_reason strings -> localized i18n key. "over-481f" is
# a skip code no GUI writes but a manifest may carry
# (Docs/BATCH_A2V_CSV_SPEC.md §3 lists it as a synonym of "over-cap"), so it
# maps to the same label as "over-cap" instead of falling through as a raw
# string.
_BATCH_SKIP_KEY = {
    "over-cap": "batch_skip_overcap",
    "over-481f": "batch_skip_overcap",
    "wav-only-alpha": "batch_skip_wavonly",
}


def _batch_stat_cell(stat: str, lang: str) -> str:
    emoji, key = _BATCH_STAT_DISPLAY.get(stat, ("", None))
    label = L(key, lang) if key else stat
    return f"{emoji} {label}".strip()


def batch_rows_to_table(rows, lang: str) -> list[list]:
    """Render a list[BatchRow] into the 7-column Dataframe value
    (queue# / Audio / Duration / Image / Prompt / Status / Output)."""
    table: list[list] = []
    for r in rows:
        dur = f"{r.duration_s:.2f}s" if r.duration_s else ""
        table.append([
            r.queue, r.wav, dur, r.image or IMAGE_SHARED, r.prompt,
            _batch_stat_cell(r.stat, lang), r.output,
        ])
    return table


def batch_table_headers(lang: str) -> list[str]:
    return [L("batch_col_queue", lang), L("batch_col_wav", lang),
            L("batch_col_dur", lang), L("batch_col_image", lang),
            L("batch_col_prompt", lang), L("batch_col_stat", lang),
            L("batch_col_output", lang)]


def batch_summary_text(rows, lang: str) -> str:
    counts = {STAT_DONE: 0, STAT_FAILED: 0, STAT_SKIP: 0, STAT_WAITING: 0,
              STAT_GENERATING: 0}
    for r in rows:
        if r.stat in counts:
            counts[r.stat] += 1
    return L("batch_msg_summary", lang).format(
        done=counts[STAT_DONE], failed=counts[STAT_FAILED],
        skip=counts[STAT_SKIP], waiting=counts[STAT_WAITING])


_UNSET = object()

#: Default six acceleration values in :func:`effective_acceleration_fields`
#: order, used when a caller invokes :func:`batch_maxdur_text` /
#: :func:`_ltx_comfort_frames_for` without live UI acceleration inputs.
_DEFAULT_ACCEL_VALUES = (
    ATTENTION_BACKEND_DEFAULT,
    BLOCK_SWAP_PREFETCH_DEFAULT,
    KEEP_RESIDENT_DEFAULT,
    FUSED_GGUF_DEQUANT_KERNEL_DEFAULT,
    "default",
    KEEP_RESIDENT_EMBEDDINGS_DEFAULT,
)


def _ltx_comfort_frames_for(
    width, height, config, engine_family: str | None = None,
    engine_state: dict | None = None, accel_values=None,
    frames_grid: dict | None = None,
) -> int | None:
    """Resolve the comfortable LTX frame ceiling for ``width`` x ``height``
    under the active ``engine_state`` and six acceleration values, via
    :func:`effective_acceleration_fields` + :func:`single_ltx_comfort_frames`.
    Shared by the Generate tab's LTX comfort line and Batch A2V's readout and
    spill warning."""
    state = engine_state or {}
    accel = accel_values if accel_values else _DEFAULT_ACCEL_VALUES
    fields = effective_acceleration_fields(
        *accel,
        sage_available=state.get("sage_available"),
        prefetch_available=state.get("prefetch_available"),
    )
    grid = frames_grid if frames_grid is not None else LTX_CONSTRAINTS["num_frames"]
    family = (engine_family if engine_family is not None
              else (state.get("engine_family") or ""))
    return single_ltx_comfort_frames(
        (config or {}).get("limits"),
        family,
        state.get("weight_class") or "",
        fields,
        width,
        height,
        grid,
    )


def batch_maxdur_text(
    width, height, fps, config, lang: str,
    engine_family: str | None = None,
    *,
    engine_state: dict | None = None,
    accel_values=None,
    frames_grid: dict | None = None,
    threshold=_UNSET,
) -> str:
    """The ``batch_maxdur`` line ("max duration: <MAX_FRAMES>f (Ns)"), plus
    the comfortable frame ceiling for the CURRENT resolution, engine and
    acceleration settings when LTX's comfort calculation produces one
    (:func:`_ltx_comfort_frames_for` / :func:`single_ltx_comfort_frames`).

    Left out for a loaded engine family without an LTX comfort table or with a
    rows line (MiniMax H3). Callers that already computed ``threshold`` may
    pass it directly to avoid recomputing it."""
    fps_v = _resolve_fps(fps)
    txt = L("batch_maxdur", lang).format(frames=MAX_FRAMES, secs=MAX_FRAMES / fps_v)
    if threshold is _UNSET:
        thr = _ltx_comfort_frames_for(
            width, height, config, engine_family,
            engine_state=engine_state, accel_values=accel_values,
            frames_grid=frames_grid,
        )
    else:
        thr = threshold
    if isinstance(thr, int) and not isinstance(thr, bool) and thr > 0:
        if not (isinstance(width, bool) or isinstance(height, bool)):
            try:
                w, h = int(width), int(height)
            except (TypeError, ValueError, OverflowError):
                return txt
            if w > 0 and h > 0:
                txt = f"{txt} — {w}x{h}: {thr}f"
    return txt


def batch_image_choices(img_dir) -> list[str]:
    """Dropdown choices for the per-row image: the "Shared" sentinel first,
    then every image file in ``img_dir`` (by name). Empty / missing folder ->
    just the sentinel."""
    choices = [IMAGE_SHARED]
    if img_dir:
        try:
            p = Path(str(img_dir))
            if p.is_dir():
                for f in sorted(p.iterdir()):
                    if f.is_file() and f.suffix.lower() in _BATCH_IMAGE_EXTS:
                        choices.append(f.name)
        except OSError:
            pass
    return choices


def batch_row_info_text(row, lang: str) -> str:
    """The lower edit-panel status line for the selected row: localized
    skip-reason + any error message."""
    parts: list[str] = []
    if row.skip_reason:
        key = _BATCH_SKIP_KEY.get(row.skip_reason)
        parts.append(L(key, lang) if key else row.skip_reason)
    if row.error:
        parts.append(row.error)
    return " / ".join(parts)


def _batch_start_reason(msg: str, lang: str) -> str:
    """Map BatchRunner.start()'s internal reason codes onto the localized
    batch_msg_* text where one exists; otherwise pass it through."""
    if msg.startswith("shared keyframe"):
        return L("batch_msg_no_common_image", lang)
    if msg.startswith("batch already running"):
        return L("batch_msg_already_running", lang)
    if msg.startswith("no rows to process"):
        return L("batch_msg_no_rows", lang)
    if msg.startswith("wav folder not found"):
        return L("batch_msg_wav_dir_missing", lang)
    # Foolproof preflight (empty common prompt).
    if msg == "prompt-empty-add":
        return L("batch_msg_prompt_empty_add", lang)
    if msg.startswith("prompt-rows-empty:"):
        n = msg.split(":", 1)[1]
        return L("batch_msg_prompt_rows_empty", lang).format(n=n)
    return msg


def build_ui(base_url: str, api_key: str | None = None) -> gr.Blocks:
    api = ApiClient(base_url, api_key=api_key)
    generate = make_generate_handler(api)
    chain_generate = make_chain_handler(api)
    chain_join = make_join_handler(api)
    mp4_info = make_mp4_info_handler(api)

    # Component registry: (component, label_key, attr). switch_language
    # iterates this to implement live language switching. attr is the
    # gr.update field to set.
    registry: list[tuple[object, str, str]] = []

    def reg(component, key: str, attr: str = "label"):
        registry.append((component, key, attr))
        return component

    # --- top-bar handlers ---
    def refresh_status(lang: str = "en") -> str:
        try:
            return format_status(api.get_status(), lang)
        except Exception as exc:
            return L("status_error", lang).format(err=exc)

    def unload_model(lang: str = "en") -> str:
        try:
            api.unload_pipeline()
        except Exception as exc:
            return L("status_error", lang).format(err=exc)
        return refresh_status(lang)

    def _family(scope) -> str | None:
        """The loaded engine family held in a gen_scope_state value."""
        return (scope or {}).get("engine_family") if isinstance(scope, dict) else None

    # ``scope`` (gen_scope_state, the LAST input of each config wiring) is the
    # loaded family the Settings comfort-limit table is built for
    # (build_spill_rows: LTX's table, empty for any other family and while the
    # family is unknown, ``None`` included).
    def on_page_load(current_cfg, lang, scope=None):
        status = refresh_status(lang)
        cfg, err = fetch_config_safe(api, lang)
        if err is not None:
            # Single fetch failed (races server startup, transient error, ...).
            # Surface it instead of silently clobbering with {} forever, keep
            # whatever config_state already held, and arm the retry timer so
            # a single missed fetch never strands the session.
            gr.Warning(err)
            return (status, current_cfg, gr.update(), gr.update(),
                    gr.update(), gr.update(), gr.update(active=True))
        preset_update = gr.update(choices=build_preset_choices(cfg),
                                  value=pick_default_preset(cfg))
        # Rebuild the adapter choices from /config model.ic_loras; keep the
        # current value (ADAPTER_NONE "None", which is always the first choice).
        adapter_update = gr.update(choices=build_adapter_choices(cfg, lang))
        # Settings: populate the raw-config viewer + comfort-limit table.
        # NOTE: chain_preset choices are NOT returned here -- they are refreshed
        # by a dedicated config_state.change listener (see events) so this
        # closure keeps its exact return arity (frozen by test_gradio_handlers).
        return (status, cfg, preset_update, adapter_update,
                gr.update(value=cfg),
                gr.update(value=build_spill_rows(cfg, _family(scope))),
                gr.update(active=False))

    def on_config_retry(current_cfg, attempt, lang, scope=None):
        # One tick of the Settings-tab auto-retry gr.Timer, armed by
        # on_page_load (or a previous tick) after a failed /config fetch.
        # Keeps retrying until success or CONFIG_RETRY_MAX_ATTEMPTS, then
        # disables itself either way (success: silently; exhausted: with a
        # final gr.Warning pointing at the manual Refresh button).
        cfg, err, next_attempt, keep_retrying = on_config_retry_tick(api, attempt, lang)
        if err is not None:
            if not keep_retrying:
                gr.Warning(err)
            return (current_cfg, gr.update(), gr.update(), gr.update(), gr.update(),
                    next_attempt, gr.update(active=keep_retrying))
        return (cfg,
                gr.update(choices=build_preset_choices(cfg), value=pick_default_preset(cfg)),
                gr.update(choices=build_adapter_choices(cfg, lang)),
                gr.update(value=cfg),
                gr.update(value=build_spill_rows(cfg, _family(scope))),
                next_attempt, gr.update(active=False))

    def on_refresh_config(current_cfg, lang, scope=None):
        # Top-bar Refresh also refreshes the Settings config viewer + comfort
        # table and rebuilds preset/adapter choices. On fetch failure everything is
        # left as-is (only the status line, refreshed separately, changes) and
        # a gr.Warning surfaces the failure instead of clobbering good state.
        cfg, err = fetch_config_safe(api, lang)
        if err is not None:
            gr.Warning(err)
            return current_cfg, gr.update(), gr.update(), gr.update(), gr.update()
        return (cfg,
                gr.update(value=cfg),
                gr.update(value=build_spill_rows(cfg, _family(scope))),
                gr.update(choices=build_preset_choices(cfg)),
                gr.update(choices=build_adapter_choices(cfg, lang)))

    def on_qmode_change(value: str, lang: str = "en"):
        # two_stage_hq is not consumed by the backend (the LTX 2.3 engine,
        # services/engines/ltx/adapter.py, ignores pipeline/guidance_scale;
        # LTX 2.5 rejects it via REJECT_TABLE / CHAIN_REJECT_TABLE). Revert to
        # distilled and warn.
        if value == "two_stage_hq":
            gr.Warning(L("warn_hq_unsupported", lang))
            return gr.update(value="distilled")
        return gr.update()

    def on_crop_toggle(enabled: bool):
        return gr.update(visible=bool(enabled))

    # Grey out + relabel generate_btn / chain_generate_btn while a
    # generation is in flight, via a .click(start).then(dispatch).then(restore)
    # chain — the restore step runs unconditionally (gradio's default .then()
    # semantics: "regardless of success or failure" of the preceding step),
    # so a failed/raising generation still re-enables the button. The button's
    # normal label lives in the language-switch registry (reg(..., "value"));
    # make_generate_btn_restore looks it up by ``label_key`` (btn_concat for
    # chain_generate_btn), while generate_btn restores through the batch-aware
    # ``_restore`` wired with its own click chain (btn_generate / batch_start).
    def on_generate_btn_start(lang):
        return gr.update(interactive=False, value=L("btn_generating", lang))

    def make_generate_btn_restore(label_key: str):
        def _restore(lang):
            return gr.update(interactive=True, value=L(label_key, lang))
        return _restore

    with gr.Blocks(title="Nz-Videomni") as demo:
        # CUSTOM_CSS wiring. NOTE: gr.Blocks(css=...) is deprecated in Gradio 6
        # AND, because the app is mounted via gr.mount_gradio_app() (main.py)
        # rather than launched, mount_gradio_app unconditionally overwrites
        # blocks.css (routes.py: ``blocks.css = css or ""``) -- so a constructor
        # css= would be silently dropped. Injecting the stylesheet as an in-tree
        # gr.HTML <style> block is the mount-safe equivalent: it lives in the
        # component config and is applied on the page regardless of the mount
        # path, with no deprecation warning.
        gr.HTML(f"<style>{CUSTOM_CSS}</style>", padding=False)
        # /config is fetched on page load and stashed here for the handlers
        # that read it (presets, limits, ic_loras, etc.).
        config_state = gr.State({})
        # {"engine_family", "constraints"} of the LOADED base model, from
        # GET /models (gradio_ui/constraints.py). Refilled by every
        # refresh_model_dropdowns run; its .change re-shapes the Generate
        # tab (sampling sliders, labels, comfort guides). Starts as the LTX
        # rules, so the tab shows the LTX look until GET /models says
        # otherwise.
        gen_scope_state = gr.State(default_scope())
        # {"transformer_role", "transformer_quant_class"} of the LOADED base
        # model (h3_requests.weights_from_models): which known weight the
        # selected transformer is (FL2VA sends no Reference cards) and the
        # kind of its weights (the comfort guide's per-kind line). Kept out
        # of gen_scope_state on purpose: swapping weights within one base
        # model must not re-shape (and reset) the Generate tab. Refilled by
        # every refresh_model_dropdowns run (the Refresh button, the page
        # load and the post-Load re-pull), from the same GET /models body.
        # Starts unknown (None, None).
        gen_weights_state = gr.State(weights_from_models(None))
        # Current UI language. Fed as a runtime input to the generate/chain
        # handlers so flow messages localize, and updated by the Language switch.
        lang_state = gr.State("en")
        # Settings /config auto-retry: counts failed attempts since
        # the timer was armed; the timer itself starts inactive and is only
        # switched on by on_page_load / on_config_retry after a fetch failure.
        config_retry_state = gr.State(0)
        config_retry_timer = gr.Timer(3.0, active=False)

        gr.Markdown("# Nz-Videomni")
        reg(gr.Markdown(L("app_subtitle")), "app_subtitle", "value")

        # ---- top common bar (always visible) ----
        with gr.Row():
            status_box = gr.Textbox(
                label="", value="", interactive=False, show_label=False,
                container=False, scale=4, elem_classes=["status-line"],
            )
            refresh_btn = reg(gr.Button(L("btn_refresh"), scale=0), "btn_refresh", "value")

        # ---- unified draft prompt (always visible, above the tabs) ----
        # Single source of truth for the Generate and Clip Chain flows and the
        # H3 screens (GenerationShared.prompt): wired DIRECTLY into each generate click
        # (no hidden mirror to copy from, so no copy-order race / stale value).
        # Style-LoRA thumbnails append their <lora:...> token here too, so a
        # selection is visible from whichever tab the user is on.
        prompt = reg(gr.Textbox(label=L("lbl_prompt"), lines=3,
                                placeholder=L("ph_prompt")), "lbl_prompt")
        reg(prompt, "ph_prompt", "placeholder")

        # ---- shared Negative Prompt / NAG accordion (always visible, above the
        # tabs) ----
        # The NAG block (nag_enabled, method NAG or VSF) is the ONLY way a
        # negative prompt has any effect: the distilled model is frozen at
        # CFG=1, so a plain negative_prompt is otherwise a no-op. One negative
        # prompt is shared by Generate / Clip Chain / Batch A2V and the H3
        # chain screens (GenerationShared.nag; same rationale as the shared prompt box
        # above), so this accordion sits outside gr.Tabs() rather than being
        # duplicated per tab.
        with gr.Accordion(L("nag_accordion"), open=False) as nag_accordion:
            reg(nag_accordion, "nag_accordion", "label")
            reg(gr.Markdown(L("nag_note"), elem_classes=["note"]), "nag_note", "value")
            negative = reg(gr.Textbox(label=L("lbl_negative"),
                                      value="blurry, low quality, distorted",
                                      interactive=False,
                                      info=L("info_negative"),
                                      elem_classes=["negative-greyed"]),
                           "lbl_negative")
            reg(negative, "info_negative", "info")
            nag_enabled = reg(gr.Checkbox(value=False, label=L("nag_enable")), "nag_enable")
            # Two non-CFG-negative methods: NAG (attention run twice, blended)
            # and VSF (Value Sign Flip -- positive/negative contexts concatenated
            # into ONE attention pass, negative V sign-flipped). Each method's
            # parameter group is shown/hidden by on_nag_method_change below.
            nag_method = reg(gr.Radio(
                choices=[(L("nag_method_nag"), "nag"), (L("nag_method_vsf"), "vsf")],
                value="nag", label=L("nag_lbl_method"),
            ), "nag_lbl_method")
            with gr.Group(elem_classes=["nag-group"]) as nag_group:
                with gr.Row():
                    nag_scale = reg(gr.Slider(1.0, 20.0, value=11.0, step=0.5,
                                              label=L("nag_lbl_scale")), "nag_lbl_scale")
                    nag_tau = reg(gr.Slider(1.0, 10.0, value=2.5, step=0.05,
                                            label=L("nag_lbl_tau")), "nag_lbl_tau")
                    nag_alpha = reg(gr.Slider(0.0, 1.0, value=0.25, step=0.01,
                                              label=L("nag_lbl_alpha")), "nag_lbl_alpha")
            with gr.Group(visible=False, elem_classes=["vsf-group"]) as vsf_group:
                vsf_scale = reg(gr.Slider(
                    0, 10, value=1.5, step=0.1, label=L("vsf_lbl_scale"),
                    info=L("vsf_lbl_scale_info"),
                ), "vsf_lbl_scale")
                reg(vsf_scale, "vsf_lbl_scale_info", "info")

        with gr.Tabs():
            # ============================ Generate ============================
            with gr.Tab(L("tab_gen")) as tab_gen:
                reg(tab_gen, "tab_gen", "label")
                with gr.Row():
                    # LEFT: inputs
                    with gr.Column(scale=3):
                        # Prompt lives in the shared draft box above the tabs.
                        # Negative prompt / NAG live in the shared accordion
                        # above gr.Tabs() (see ``negative`` there).

                        # quality mode (on_qmode_change reverts a two_stage_hq pick to
                        # distilled with a warning)
                        qmode = reg(gr.Radio(
                            choices=[(L("qmode_fast"), "distilled"),
                                     (L("qmode_hq"), "two_stage_hq")],
                            value="distilled", label=L("lbl_qmode"),
                        ), "lbl_qmode")

                        preset = reg(gr.Dropdown(list(PRESETS.keys()), value="minimal",
                                                 label=L("lbl_preset"), info=L("hint_preset")),
                                     "lbl_preset")
                        reg(preset, "hint_preset", "info")
                        with gr.Row():
                            # NOTE: no server-side ``minimum=`` here. A live
                            # .change listener (duration/comfort) preprocesses the
                            # value on every keystroke, and Gradio's Number
                            # preprocess raises "Value N is less than minimum" for
                            # any in-progress sub-minimum digit (e.g. "8" while
                            # typing "80"), surfacing as a queue/join error. The
                            # min is re-applied CLIENT-SIDE only, as the HTML input
                            # ``min`` attribute (arrow-key step-snap base), by the
                            # demo.load(js=...) hook below — keyed off elem_id.
                            width = reg(gr.Number(value=512, label=L("lbl_width"), precision=0,
                                                  step=64, elem_id="gen_width"),
                                        "lbl_width")
                            height = reg(gr.Number(value=320, label=L("lbl_height"), precision=0,
                                                   step=64, elem_id="gen_height"),
                                         "lbl_height")

                        crop_enabled = reg(gr.Checkbox(value=False, label=L("chk_crop")), "chk_crop")
                        with gr.Row(visible=False) as crop_row:
                            crop_w = reg(gr.Number(value=0, label=L("lbl_crop_w"), precision=0),
                                         "lbl_crop_w")
                            crop_h = reg(gr.Number(value=0, label=L("lbl_crop_h"), precision=0),
                                         "lbl_crop_h")

                        # Frames / Duration / Frame-rate merged into ONE panel:
                        # gr.Group fuses its children's block chrome (border /
                        # shadow / radius all collapse to 0 on Gradio's
                        # BaseForm wrapper) into a single card -- the exact
                        # same technique already used for the Clip Chain slot
                        # panels below, just horizontal here via Row+Column
                        # instead of the slots' vertical stacking. Duration
                        # itself carries no input: a bold "Duration" heading
                        # (not i18n-registered) sits
                        # above the accent-coloured "N.NNs" readout, centred
                        # in a narrower middle column so it reads as a
                        # standout summary rather than a third input field.
                        with gr.Group(elem_classes=["duration-panel"]):
                            with gr.Row():
                                with gr.Column(scale=3, min_width=0):
                                    # minimum omitted server-side (see width note);
                                    # client-side min applied via demo.load(js=_min_attr_js).
                                    num_frames = reg(gr.Number(
                                        value=49, label=L("lbl_frames"), precision=0,
                                        step=8, elem_id="gen_num_frames"), "lbl_frames")
                                with gr.Column(scale=2, min_width=0,
                                               elem_classes=["duration-col"]):
                                    gr.Markdown("**Duration**",
                                               elem_classes=["duration-heading"])
                                    # Live "N.NNs" readout derived from frames / fps.
                                    duration_md = gr.Markdown(
                                        format_duration_label(49, 24.0),
                                        elem_classes=["duration-line"])
                                with gr.Column(scale=3, min_width=0):
                                    # precision=0 is a real defence, not cosmetics
                                    # (VERIFICATION_LOG §91 — see handlers._snap_frame_rate):
                                    # it makes Gradio hand every downstream consumer a
                                    # whole number, including the live duration and batch
                                    # max-duration readouts and the A2V length precheck, which
                                    # read the raw field rather than the snapped payload.
                                    # minimum/maximum stay omitted server-side for the
                                    # same reason as the width field above.
                                    frame_rate = reg(gr.Number(
                                        value=24, label=L("lbl_fps"), precision=0), "lbl_fps")

                        # Steps / CFG are decorative (fixed at 8 / 1.0) on a
                        # base model without sampling sliders (LTX distilled).
                        # On one whose GET /models constraints carry
                        # ``sampling`` (MiniMax H3), gen_scope_state.change
                        # turns Steps live, hides CFG + the "fixed" caption
                        # and shows the two Shift sliders; their values then
                        # ride on the request (dispatch -> generate).
                        with gr.Row():
                            steps = reg(gr.Slider(1, 50, value=8, step=1, label=L("lbl_steps"),
                                                  interactive=False), "lbl_steps")
                            cfg = reg(gr.Slider(1.0, 12.0, value=1.0, step=0.1, label=L("lbl_cfg"),
                                                interactive=False), "lbl_cfg")
                            shift_video = reg(gr.Slider(1.0, 20.0, value=12.0, step=0.1,
                                                        label=L("lbl_shift_video"),
                                                        visible=False), "lbl_shift_video")
                            shift_audio = reg(gr.Slider(1.0, 20.0, value=3.0, step=0.1,
                                                        label=L("lbl_shift_audio"),
                                                        visible=False), "lbl_shift_audio")
                        cap_lock = reg(gr.Markdown(L("cap_lock")), "cap_lock", "value")
                        # Shown only while the Settings pi-H3 radio locks the
                        # three sliders (constraints.pi_h3_sampling_updates).
                        cap_pi_h3_lock = reg(gr.Markdown(L("cap_pi_h3_lock"), visible=False),
                                             "cap_pi_h3_lock", "value")

                        seed = reg(gr.Number(value=-1, label=L("lbl_seed"), precision=0), "lbl_seed")

                        # accordion: KF_MAX_SLOTS fixed keyframe slots (I2V
                        # multi-keyframe conditioning; the ceiling is the server's
                        # MAX_CONDITIONING_IMAGES, re-exported by presets.py). Slot 1
                        # suggests "start frame (0)"; the remaining slots are plain
                        # "frame position" slots, all defaulting to 0 (the server snaps
                        # each position by the loaded base model's rule: LTX 0 and
                        # 8n+1, MiniMax H3 any frame 0..F-1).
                        kf_slots: list[tuple[object, object, object, object]] = []
                        kf_extra_rows: list[object] = []
                        # Collapsible keyframe grid: slot 1 always visible (the
                        # start frame / batch-A2V required reference), the rest
                        # start hidden and the ± buttons grow/shrink the count.
                        # State is server-side (Gradio has no live-visibility read).
                        kf_open_count = gr.State(KF_MIN_OPEN)
                        with gr.Accordion(L("lbl_kf_accordion"), open=False) as kf_accordion:
                            reg(kf_accordion, "lbl_kf_accordion", "label")
                            for _slot_i in range(1, KF_MAX_SLOTS + 1):
                                frame_key = "lbl_kf_frame_pos0" if _slot_i == 1 else "lbl_kf_frame_pos"
                                with gr.Row(visible=(_slot_i == 1)) as kf_row:
                                    kf_enabled = reg(gr.Checkbox(value=False, label=L("lbl_kf_use")),
                                                     "lbl_kf_use")
                                    # image_mode=None: the file goes up as it is.
                                    kf_image = reg(gr.Image(label=L("lbl_kf_image"), type="filepath",
                                                            image_mode=None), "lbl_kf_image")
                                    kf_frame = reg(gr.Number(value=0, label=L(frame_key), precision=0,
                                                             minimum=0), frame_key)
                                    kf_strength = reg(gr.Slider(0.0, 1.0, value=KF_STRENGTH_DEFAULT,
                                                               step=0.05,
                                                               label=L("lbl_kf_strength")),
                                                     "lbl_kf_strength")
                                kf_slots.append((kf_enabled, kf_image, kf_frame, kf_strength))
                                if _slot_i > 1:
                                    kf_extra_rows.append(kf_row)
                            # ± buttons (symbols only, i18n non-registered) grow /
                            # shrink the visible keyframe rows (min KF_MIN_OPEN, max
                            # KF_MAX_SLOTS). "−" also unchecks a hidden row's Use box
                            # and greys out at the floor (the startup state, hence
                            # interactive=False here); "＋" greys out at the
                            # KF_MAX_SLOTS ceiling. Owner-requested order: ＋ left,
                            # − right, plus a language-independent "n/KF_MAX_SLOTS"
                            # counter (digits only -> not i18n-registered) on the
                            # same row.
                            with gr.Row():
                                kf_plus_btn = gr.Button("＋", scale=0)
                                kf_minus_btn = gr.Button("−", scale=0,
                                                         interactive=False)
                                kf_counter_md = gr.Markdown(
                                    f"{KF_MIN_OPEN}/{KF_MAX_SLOTS}")
                            reg(gr.Markdown(L("cap_kf_grid")), "cap_kf_grid", "value")

                        # accordion: reference-video control (IC-LoRA). The
                        # adapter Dropdown's choices are rebuilt on page load
                        # from /config model.ic_loras (static list is the
                        # offline fallback). gr.File(type="filepath") gives a
                        # reliable local path for arbitrary containers
                        # (.mp4/.mov/.webm/.mkv), unlike gr.Video which may
                        # re-encode/preview.
                        with gr.Accordion(L("lbl_iclora_accordion"), open=False) as iclora_accordion:
                            reg(iclora_accordion, "lbl_iclora_accordion", "label")
                            adapter = reg(gr.Dropdown(
                                choices=build_adapter_choices(None),
                                value=ADAPTER_NONE, label=L("lbl_adapter"),
                            ), "lbl_adapter")
                            adapter_strength = reg(gr.Slider(
                                0.0, 2.0, value=1.0, step=0.05,
                                label=L("lbl_adapter_strength"),
                            ), "lbl_adapter_strength")
                            control_adherence = reg(gr.Slider(
                                0.0, 1.0, value=1.0, step=0.05,
                                label=L("lbl_control_adherence"),
                                info=L("info_control_adherence"),
                            ), "lbl_control_adherence")
                            reg(control_adherence, "info_control_adherence", "info")
                            reference_strength_slider = reg(gr.Slider(
                                0.0, 1.0, value=1.0, step=0.05,
                                label=L("lbl_reference_strength"),
                                info=L("info_reference_strength"),
                            ), "lbl_reference_strength")
                            reg(reference_strength_slider, "info_reference_strength", "info")
                            ref_video = reg(gr.File(
                                label=L("lbl_ref_video"), type="filepath",
                                file_count="single", file_types=["video"],
                                # The default adapter is ADAPTER_NONE ("None"), so
                                # the reference-video input starts greyed out; it is
                                # re-enabled by on_adapter_change when a real
                                # (control) adapter is selected.
                                interactive=False,
                            ), "lbl_ref_video")
                            reg(gr.Markdown(L("note_ref128"),
                                            elem_classes=["note"]), "note_ref128", "value")
                            # Static hints for the depth-control and deblur control adapters.
                            # No adapter-conditional show/hide mechanism exists
                            # (only ref_video's enabled state tracks the selection via
                            # on_adapter_change), so these stay always-visible notes like
                            # note_ref128 above rather than adding a new UI mechanism.
                            reg(gr.Markdown(L("note_iclora_aspect"),
                                            elem_classes=["note"]), "note_iclora_aspect", "value")
                            reg(gr.Markdown(L("note_iclora_depth"),
                                            elem_classes=["note"]), "note_iclora_depth", "value")
                            reg(gr.Markdown(L("note_iclora_deblur"),
                                            elem_classes=["note"]), "note_iclora_deblur", "value")

                        # accordion: Audio-to-Video. Attaching an audio
                        # file routes generate() down the A2V path (src_audio,
                        # the handler's last positional input). Style LoRAs
                        # (<lora:> tokens), keyframe images, AND the
                        # reference-video CONTROL adapter above (dropdown +
                        # ref_video) can all combine with audio -- on LTX this
                        # handler always sends a single-clip chain, and a chain
                        # accepts a reference_video_id on any clip count the
                        # ``clips`` field allows (owner decision; VERIFICATION_LOG
                        # §57). All three are wired
                        # into the chain payload below (``loras`` +
                        # ``reference_video_id`` / strength keys).
                        with gr.Accordion(L("gen_a2v_accordion"), open=False) as gen_a2v_accordion:
                            reg(gen_a2v_accordion, "gen_a2v_accordion", "label")
                            reg(gr.Markdown(L("gen_a2v_note"), elem_classes=["note"]),
                                "gen_a2v_note", "value")
                            gen_a2v_audio = reg(gr.File(
                                label=L("a2v_lbl_audio"), type="filepath",
                                file_count="single", file_types=["audio"],
                            ), "a2v_lbl_audio")
                            # Single-generate A2V's Strength (MiniMax H3):
                            # shown, with the served range and default
                            # (constraints.source_audio.strength), only while
                            # the loaded base model takes A2V on POST
                            # /generate (on_gen_scope_h3); the numbers here are
                            # placeholders until then. The batch A2V sends
                            # the same value on every row.
                            gen_a2v_strength = reg(gr.Slider(
                                0.0, 1.0, value=0.5, step=0.05,
                                label=L("a2v_lbl_strength"),
                                info=L("a2v_info_strength"), visible=False,
                            ), "a2v_lbl_strength")
                            reg(gen_a2v_strength, "a2v_info_strength", "info")

                        # accordion: Reference (Ref2VA, MiniMax H3). Shown only
                        # while the loaded base model publishes
                        # constraints.reference (on_gen_scope_h3). One
                        # multi-file input per kind: a file's position is its
                        # card number, the tag line below pairs each
                        # <Picture n> / <Video n> / <Audio n> with its file
                        # name. Nothing is sent while Enable is off, an FL2VA
                        # transformer is loaded or A2V audio is attached
                        # (h3_requests.references_sent).
                        with gr.Accordion(L("ref_accordion"), open=False,
                                          visible=False) as ref_accordion:
                            reg(ref_accordion, "ref_accordion", "label")
                            ref_enable = reg(gr.Checkbox(
                                value=False, label=L("ref_enable")), "ref_enable")
                            ref_pictures = reg(gr.File(
                                label=L("ref_lbl_pictures"), type="filepath",
                                file_count="multiple", file_types=["image"],
                            ), "ref_lbl_pictures")
                            ref_videos = reg(gr.File(
                                label=L("ref_lbl_videos"), type="filepath",
                                file_count="multiple", file_types=["video"],
                            ), "ref_lbl_videos")
                            ref_audios = reg(gr.File(
                                label=L("ref_lbl_audios"), type="filepath",
                                file_count="multiple", file_types=["audio"],
                            ), "ref_lbl_audios")
                            ref_tags_md = gr.Markdown("", elem_classes=["note"])

                        # accordion: Batch A2V. A wav folder -> CSV
                        # manifest -> a queue table the in-process BatchRunner
                        # (batch.py) drives one clip at a time for unattended
                        # overnight runs. The heavy lifting (scan/merge/CSV,
                        # payload, execution) lives in manifest.py / batch.py;
                        # this accordion is only the wiring + a Timer that reads
                        # the runner's state back on a tick.
                        # Runtime state (not visible components):
                        #   batch_rows_state — the canonical list[BatchRow]
                        #   batch_sel_state  — the selected row index (edit panel)
                        #   batch_timer      — polls the runner while it runs
                        batch_rows_state = gr.State([])
                        batch_sel_state = gr.State(None)
                        batch_timer = gr.Timer(2.0, active=False)
                        with gr.Accordion(L("batch_accordion"), open=False) as batch_accordion:
                            reg(batch_accordion, "batch_accordion", "label")
                            # Enable panel — the batch toggle, the source folder
                            # paths, and the output-location controls, fused into
                            # one card (gr.Group) so they read as the "set up the
                            # batch" section.
                            with gr.Group():
                                batch_enable = reg(gr.Checkbox(
                                    value=False, label=L("batch_enable")), "batch_enable")
                                batch_wav_dir = reg(gr.Textbox(
                                    label=L("batch_wav_dir")), "batch_wav_dir")
                                batch_img_dir = reg(gr.Textbox(
                                    label=L("batch_img_dir")), "batch_img_dir")
                                batch_out_mode = reg(gr.Radio(
                                    choices=[(L("batch_out_auto"), "auto"),
                                             (L("batch_out_custom"), "custom")],
                                    value="auto", label=L("batch_out_mode"),
                                ), "batch_out_mode")
                                batch_out_dir = reg(gr.Textbox(
                                    label=L("batch_out_dir"), visible=False),
                                    "batch_out_dir")
                            # Prompt mode sits just above "Set audios".
                            batch_add_replace = reg(gr.Radio(
                                choices=[(L("batch_mode_add"), "add"),
                                         (L("batch_mode_replace"), "replace")],
                                value="add", label=L("batch_add_replace"),
                            ), "batch_add_replace")
                            # The batch's own chunked-upsample switch, default
                            # ON like the plugin's. The Clip Chain tab has its
                            # own checkbox for the same request field, so the
                            # i18n key is REUSED here -- reg() is a list, so a
                            # key may be registered more than once (lbl_qmode
                            # is the precedent).
                            batch_chunked_upsample = reg(gr.Checkbox(
                                value=True, label=L("chk_chunked_upsample")),
                                "chk_chunked_upsample")
                            batch_set_btn = reg(gr.Button(L("batch_set_audios")),
                                                "batch_set_audios", "value")
                            # Info readouts sit between "Set audios" and the
                            # table: the max-duration line and the live batch
                            # summary, side by side (owner feedback — they read
                            # as the batch's headline numbers above the queue).
                            with gr.Row():
                                batch_maxdur_md = gr.Markdown(
                                    batch_maxdur_text(512, 320, 24.0, None, "en"),
                                    elem_classes=["note"])
                                batch_summary_md = gr.Markdown("")
                            batch_table = gr.Dataframe(
                                headers=batch_table_headers("en"),
                                datatype="str", column_count=(7, "fixed"),
                                interactive=True,
                                static_columns=[0, 1, 2, 3, 5, 6],
                                wrap=True, max_height=360, value=[],
                                column_widths=_BATCH_COL_WIDTHS,
                            )
                            # lower edit panel — acts on the selected row.
                            with gr.Group():
                                batch_img_dd = reg(gr.Dropdown(
                                    choices=[IMAGE_SHARED], value=IMAGE_SHARED,
                                    label=L("batch_row_image")), "batch_row_image")
                                batch_row_info_md = gr.Markdown(
                                    "", elem_classes=["note"])
                            batch_copy_common_btn = reg(gr.Button(
                                L("batch_copy_common")), "batch_copy_common", "value")
                            batch_regen_btn = reg(gr.Button(
                                L("batch_regen_row")), "batch_regen_row", "value")
                            batch_stop_btn = reg(gr.Button(
                                L("batch_stop"), variant="stop"), "batch_stop", "value")

                        # accordion: Batch i2v (one video per image), wired
                        # with the shared controls further down
                        # (gradio_ui/ltx_batch_i2v_ui.py).
                        batch_i2v_controls = build_ltx_batch_i2v(reg)

                    # RIGHT: action panel (Generate first) -> progress -> job id -> video
                    with gr.Column(scale=2):
                        generate_btn = reg(gr.Button(L("btn_generate"), variant="primary"),
                                           "btn_generate", "value")
                        # The comfort guide on a sequence-rows family (MiniMax
                        # H3): one line with the frame count whose rows fit
                        # the served line at this size and composition, plus
                        # the panel's warning once Frames is past it
                        # (on_gen_comfort). Hidden on LTX, whose guide is the
                        # next line.
                        gen_comfort_md = gr.Markdown("", visible=False,
                                                     elem_classes=["note"])
                        # The comfort guide on LTX (on_gen_ltx_comfort): the
                        # same one line from the served token budget of the
                        # acceleration settings and weight class in force, else
                        # the spill_free_frames table. Hidden on MiniMax H3.
                        gen_ltx_comfort_md = gr.Markdown("", visible=False,
                                                         elem_classes=["note"])
                        # The Reference notices (h3_requests.reference_notices,
                        # the operation panel's notices under Generate): shown
                        # only while the base model takes references.
                        gen_ref_notice_md = gr.Markdown("", visible=False,
                                                        elem_classes=["spill-warning"])
                        progress_box = reg(gr.Textbox(label=L("lbl_progress"), interactive=False),
                                           "lbl_progress")
                        job_box = reg(gr.Textbox(label=L("lbl_jobid"), interactive=False), "lbl_jobid")
                        video_out = reg(gr.Video(label=L("lbl_result")), "lbl_result")

            # =========================== Clip Chain ==========================
            # One continuous masked AV-latent timeline (POST /generate/chain):
            # shared params + join (overlap) params, the keyframe images and
            # CHAIN_MAX_CLIPS FIXED clip slots on the left, and the action
            # panel / output trio on the right.
            with gr.Tab(L("tab_concat")) as tab_concat:
                reg(tab_concat, "tab_concat", "label")
                chain_clip_slots: list[tuple] = []
                with gr.Row():
                    # LEFT: shared + join params + keyframe images + clip list
                    with gr.Column(scale=3):
                        # ---- generation mode (none / V2V / A2V) ----
                        # ONE radio picks the mode, so a Clip Chain request never
                        # pairs source_video with source_audio (the API's 422).
                        # Each mode's panel is shown only while selected.
                        chain_mode = reg(gr.Radio(
                            choices=[(L("v2v_mode_none"), "none"),
                                     (L("v2v_mode_v2v"), "v2v"),
                                     (L("v2v_mode_a2v"), "a2v")],
                            value="none", label=L("v2v_mode_label"),
                        ), "v2v_mode_label")
                        reg(gr.Markdown(L("v2v_cap_mode"), elem_classes=["note"]),
                            "v2v_cap_mode", "value")

                        # ---- V2V panel (visible in v2v mode only) ----
                        # gr.File(type="filepath") for the source video — same
                        # rationale as the IC-LoRA reference video (reliable
                        # local path, no gr.Video preview re-encode).
                        with gr.Group(visible=False) as v2v_group:
                            v2v_video = reg(gr.File(
                                label=L("v2v_lbl_video"), type="filepath",
                                file_count="single", file_types=["video"],
                            ), "v2v_lbl_video")
                            # 8n+1 grid: start 25, step 8 -> 25, 33, ... 145
                            # (the static max mirrors the server default
                            # limits.v2v_context_frames_max; the precheck uses
                            # the live /config value).
                            v2v_context = reg(gr.Slider(
                                25, 145, value=73, step=8,
                                label=L("v2v_lbl_context"),
                            ), "v2v_lbl_context")
                            # V2V usage guide.
                            reg(gr.Markdown(L("v2v_guide"), elem_classes=["note"]),
                                "v2v_guide", "value")
                            reg(gr.Markdown(L("v2v_cap_panel"), elem_classes=["note"]),
                                "v2v_cap_panel", "value")
                            v2v_join_chk = reg(gr.Checkbox(value=True,
                                                           label=L("v2v_chk_join")),
                                               "v2v_chk_join")
                            # Crossfade length for the joined version
                            # (JoinRequest.handle_crossfade_ms; the default matches that
                            # field's server default).
                            v2v_crossfade = reg(gr.Dropdown(
                                choices=[("150 ms", 150), ("300 ms", 300),
                                         ("500 ms", 500)],
                                value=300, label=L("v2v_lbl_crossfade"),
                            ), "v2v_lbl_crossfade")
                            reg(gr.Markdown(L("v2v_cap_join"), elem_classes=["note"]),
                                "v2v_cap_join", "value")

                        # ---- A2V panel (visible in a2v mode only): long A2V,
                        # one audio file under the whole chain
                        # (GenerateChainRequest.source_audio; the server gives
                        # each clip its stretch). The clip lengths stay the
                        # user's (no fit to the audio's length). ----
                        with gr.Group(visible=False) as chain_a2v_group:
                            chain_audio = reg(gr.File(
                                label=L("a2v_lbl_audio"), type="filepath",
                                file_count="single", file_types=["audio"],
                            ), "a2v_lbl_audio")
                            reg(gr.Markdown(L("chain_a2v_note"), elem_classes=["note"]),
                                "chain_a2v_note", "value")

                        # ---- End source (GenerateChainRequest.end_source):
                        # one video or image the chain ends on; the anchor is
                        # the operation panel's fixed 8 frames (no control). ----
                        with gr.Accordion(L("chain_end_accordion"),
                                          open=False) as chain_end_accordion:
                            reg(chain_end_accordion, "chain_end_accordion", "label")
                            chain_end_source = reg(gr.File(
                                label=L("chain_end_lbl_file"), type="filepath",
                                file_count="single", file_types=["video", "image"],
                            ), "chain_end_lbl_file")
                            chain_end_strength = reg(gr.Slider(
                                0.0, 1.0, value=1.0, step=0.05,
                                label=L("chain_end_lbl_strength"),
                                info=L("chain_end_info_strength"),
                            ), "chain_end_lbl_strength")
                            reg(chain_end_strength, "chain_end_info_strength", "info")
                            reg(gr.Markdown(L("chain_end_note"), elem_classes=["note"]),
                                "chain_end_note", "value")
                            reg(gr.Markdown(L("chain_end_note_overlap"),
                                            elem_classes=["note"]),
                                "chain_end_note_overlap", "value")

                        # ---- Reference video (IC-LoRA) for the whole chain:
                        # the Generate tab's controls and rules (the adapter
                        # choices follow /config and the language like the
                        # Generate tab's; see the events below). ----
                        with gr.Accordion(L("lbl_iclora_accordion"),
                                          open=False) as chain_ref_accordion:
                            reg(chain_ref_accordion, "lbl_iclora_accordion", "label")
                            chain_ref_adapter = reg(gr.Dropdown(
                                choices=build_adapter_choices(None),
                                value=ADAPTER_NONE, label=L("lbl_adapter"),
                            ), "lbl_adapter")
                            chain_ref_adapter_strength = reg(gr.Slider(
                                0.0, 2.0, value=1.0, step=0.05,
                                label=L("lbl_adapter_strength"),
                            ), "lbl_adapter_strength")
                            chain_ref_control_adherence = reg(gr.Slider(
                                0.0, 1.0, value=1.0, step=0.05,
                                label=L("lbl_control_adherence"),
                                info=L("info_control_adherence"),
                            ), "lbl_control_adherence")
                            reg(chain_ref_control_adherence, "info_control_adherence", "info")
                            chain_ref_reference_strength = reg(gr.Slider(
                                0.0, 1.0, value=1.0, step=0.05,
                                label=L("lbl_reference_strength"),
                                info=L("info_reference_strength"),
                            ), "lbl_reference_strength")
                            reg(chain_ref_reference_strength, "info_reference_strength", "info")
                            chain_ref_video = reg(gr.File(
                                label=L("lbl_ref_video"), type="filepath",
                                file_count="single", file_types=["video"],
                                interactive=False,
                            ), "lbl_ref_video")
                            reg(gr.Markdown(L("note_ref128"), elem_classes=["note"]),
                                "note_ref128", "value")
                            reg(gr.Markdown(L("chain_ref_note"), elem_classes=["note"]),
                                "chain_ref_note", "value")

                        # The tab's added controls by ltx_chain.CHAIN_EXTRA_DEFAULTS'
                        # names: chain_dispatch reads them off the end of its
                        # inputs in that order.
                        chain_extra_controls = {
                            "src_audio": chain_audio,
                            "end_source": chain_end_source,
                            "end_source_strength": chain_end_strength,
                            "ref_adapter": chain_ref_adapter,
                            "ref_adapter_strength": chain_ref_adapter_strength,
                            "ref_control_adherence": chain_ref_control_adherence,
                            "ref_reference_strength": chain_ref_reference_strength,
                            "ref_video": chain_ref_video,
                        }

                        # Shared prompt lives in the draft box above the tabs
                        # (it is the common base for every clip). Negative
                        # prompt / NAG live in the shared accordion above
                        # gr.Tabs() (see ``negative`` there) -- this tab reuses
                        # that SAME component.
                        chain_qmode = reg(gr.Radio(
                            choices=[(L("qmode_fast"), "distilled"),
                                     (L("qmode_hq"), "two_stage_hq")],
                            value="distilled", label=L("lbl_qmode"),
                        ), "lbl_qmode")
                        # Chain preset: fills resolution/crop + a recommended
                        # per-clip length into all CHAIN_MAX_CLIPS slots
                        # (apply_chain_preset).
                        chain_preset = reg(gr.Dropdown(
                            list(PRESETS.keys()), value="minimal",
                            label=L("lbl_chain_preset"), info=L("info_chain_preset"),
                        ), "lbl_chain_preset")
                        reg(chain_preset, "info_chain_preset", "info")
                        chain_preset_warning = gr.Markdown(
                            "", visible=False, elem_classes=["spill-warning"])
                        with gr.Row():
                            # minimum omitted server-side (see Generate width note);
                            # client min=64 applied via demo.load(js=...).
                            chain_width = reg(gr.Number(value=1280, label=L("lbl_width"),
                                                        precision=0, step=64,
                                                        elem_id="chain_width"),
                                              "lbl_width")
                            chain_height = reg(gr.Number(value=768, label=L("lbl_height"),
                                                         precision=0, step=64,
                                                         elem_id="chain_height"),
                                               "lbl_height")
                        chain_crop_enabled = reg(gr.Checkbox(value=False, label=L("chk_crop")),
                                                 "chk_crop")
                        with gr.Row(visible=False) as chain_crop_row:
                            chain_crop_w = reg(gr.Number(value=0, label=L("lbl_crop_w"),
                                                         precision=0), "lbl_crop_w")
                            chain_crop_h = reg(gr.Number(value=0, label=L("lbl_crop_h"),
                                                         precision=0), "lbl_crop_h")
                        with gr.Row():
                            # precision=0: same real defence as the Generate tab's
                            # fps field (see the note there, handlers._snap_frame_rate
                            # and VERIFICATION_LOG §91). Here it also guards
                            # the live chain estimate
                            # (presets.compute_chain_duration_label), which reads this
                            # field raw. minimum/maximum stay omitted server-side (see
                            # the Generate width note).
                            chain_fps = reg(gr.Number(value=24, label=L("lbl_fps"),
                                                      precision=0), "lbl_fps")
                            chain_steps = reg(gr.Slider(1, 50, value=8, step=1, label=L("lbl_steps"),
                                                        interactive=False), "lbl_steps")
                            chain_cfg = reg(gr.Slider(1.0, 12.0, value=1.0, step=0.1,
                                                      label=L("lbl_cfg"), interactive=False),
                                            "lbl_cfg")
                        reg(gr.Markdown(L("cap_lock")), "cap_lock", "value")
                        chain_seed = reg(gr.Number(value=-1, label=L("lbl_seed"), precision=0),
                                         "lbl_seed")

                        # join (overlap) params — the cross-fade-like blend.
                        with gr.Row():
                            chain_overlap = reg(gr.Slider(1, 8, value=3, step=1,
                                                          label=L("lbl_overlap")), "lbl_overlap")
                            chain_overlap_strength = reg(gr.Slider(
                                0.0, 1.0, value=0.5, step=0.05, label=L("lbl_overlap_strength"),
                            ), "lbl_overlap_strength")
                        reg(gr.Markdown(L("cap_crossfade")), "cap_crossfade", "value")

                        # Default ON (owner decision after the real-GPU 4-clip run:
                        # complete, seam-free, 9311MB peak; implementation summary of
                        # Docs/CHUNKED_UPSAMPLE_WORKORDER.md). UI-side default only —
                        # a client that omits the flag gets the API model's own
                        # GenerateChainRequest.chunked_upsample default; Gradio always
                        # sends the checkbox's actual value explicitly.
                        chain_chunked_upsample = reg(
                            gr.Checkbox(value=True, label=L("chk_chunked_upsample")),
                            "chk_chunked_upsample",
                        )

                        # Stage-2 window: the choices are
                        # gradio_ui.comfort.STAGE2_WINDOW_CHOICES (the
                        # chain_math table minus "full_length"). Each label
                        # quotes the loaded engine and its recommended 16:9
                        # size at the comfort budget that applies to the
                        # Settings-tab acceleration values; the labels are
                        # rebuilt by relabel_stage2_window (see events) from
                        # chain_engine_state, which refresh_model_dropdowns
                        # fills from GET /models + GET /status. Built here with
                        # the no-engine / chain_math.CHAIN_COMFORT_TOKEN_BUDGET
                        # fallback.
                        chain_stage2_window = reg(gr.Dropdown(
                            choices=build_stage2_window_choices(),
                            value=STAGE2_WINDOW_DEFAULT,
                            label=L("lbl_stage2_window"),
                            info=L("info_stage2_window"),
                        ), "lbl_stage2_window")
                        reg(chain_stage2_window, "info_stage2_window", "info")
                        # {"engine_family", "engine_label", "weight_class",
                        #  "sage_available", "prefetch_available"} of the
                        #  ACTIVE base model.
                        chain_engine_state = gr.State({})

                        # accordion: the clips' keyframe images
                        # (gradio_ui/chain_keyframes.py).
                        chain_keyframe_controls = build_chain_keyframes(reg, CKF_FIELDS_LTX)

                        # clip list: CHAIN_MAX_CLIPS fixed slots (the first
                        # CHAIN_MIN_OPEN shown by default; the ± buttons grow/shrink
                        # the visible count). The open count lives in a gr.State
                        # because Gradio does not expose a component's live
                        # visibility to the server.
                        chain_open_count = gr.State(CHAIN_MIN_OPEN)
                        reg(gr.Markdown(f"### {L('h_clips')}"), "h_clips", "value")
                        # Estimated total duration for the enabled clips. NOT
                        # label-registered (dynamic Markdown, like batch_maxdur_md);
                        # a dedicated lang_dd.change listener re-formats it.
                        chain_duration_md = gr.Markdown(
                            compute_chain_duration_label(
                                [True, True] + [False] * (CHAIN_MAX_CLIPS - 2),
                                [121] * CHAIN_MAX_CLIPS, 24.0, 3, "en"))
                        # Each slot is wrapped in a gr.Group so the ± buttons
                        # can hide/show slots 2..CHAIN_MAX_CLIPS non-destructively
                        # (gr.update(visible=...) keeps the field values). The
                        # first CHAIN_MIN_OPEN groups are visible at startup.
                        chain_extra_groups: list[object] = []
                        for _slot_i in range(1, CHAIN_MAX_CLIPS + 1):
                            clip_key = f"clip{_slot_i}"
                            _slot_open = _slot_i <= CHAIN_MIN_OPEN
                            with gr.Group(visible=_slot_open) as chain_slot_group:
                                cN_enabled = reg(gr.Checkbox(value=_slot_open,
                                                             label=L(clip_key)), clip_key)
                                cN_prompt = reg(gr.Textbox(label=L("lbl_clip_prompt"),
                                                           placeholder=L("ph_clip_prompt")),
                                                "lbl_clip_prompt")
                                reg(cN_prompt, "ph_clip_prompt", "placeholder")
                                cN_frames = reg(gr.Number(value=121, label=L("lbl_frames"),
                                                          precision=0, step=8,
                                                          elem_id=f"chain_c{_slot_i}_frames"),
                                                "lbl_frames")
                            chain_clip_slots.append((cN_enabled, cN_prompt, cN_frames))
                            if _slot_i > 1:
                                chain_extra_groups.append(chain_slot_group)
                        # ± buttons (symbols only, i18n non-registered): grow /
                        # shrink the visible clip count (CHAIN_MIN_OPEN to
                        # CHAIN_MAX_CLIPS). "＋" also checks the newly-revealed
                        # slot's Use box on (owner request) and greys out at the
                        # ceiling; "−" unchecks the newly-hidden slots' Use box so
                        # they are never submitted (the handler collects every
                        # ENABLED slot regardless of visibility) and greys out at
                        # the floor (the startup state, hence interactive=False
                        # here). Owner-requested order: ＋ left, − right, plus an
                        # "n/CHAIN_MAX_CLIPS" counter (digits only -> not
                        # i18n-registered) — all mirroring the keyframe grid.
                        with gr.Row():
                            chain_plus_btn = gr.Button("＋", scale=0)
                            chain_minus_btn = gr.Button("−", scale=0,
                                                        interactive=False)
                            chain_counter_md = gr.Markdown(
                                f"{CHAIN_MIN_OPEN}/{CHAIN_MAX_CLIPS}")
                        reg(gr.Markdown(L("cap_clip_count")), "cap_clip_count", "value")

                    # RIGHT: action panel (Generate chain first) -> outputs
                    with gr.Column(scale=2):
                        chain_generate_btn = reg(gr.Button(L("btn_concat"), variant="primary"),
                                                 "btn_concat", "value")
                        chain_progress = reg(gr.Textbox(label=L("lbl_progress"), interactive=False),
                                             "lbl_progress")
                        chain_job = reg(gr.Textbox(label=L("lbl_jobid"), interactive=False),
                                        "lbl_jobid")
                        chain_video = reg(gr.Video(label=L("lbl_result")), "lbl_result")

                        # V2V-only: server-side join of the completed
                        # continuation back onto the source video
                        # (POST /jobs/{id}/join). Shown in v2v mode only.
                        with gr.Group(visible=False) as v2v_join_panel:
                            v2v_join_btn = reg(gr.Button(L("v2v_btn_join")),
                                               "v2v_btn_join", "value")
                            v2v_join_msg = gr.Textbox(label="", show_label=False,
                                                      interactive=False, container=False)
                            chain_joined_video = reg(gr.Video(label=L("v2v_lbl_joined")),
                                                     "v2v_lbl_joined")

                # accordion: Batch i2v-long (one chain per image), full width
                # under the tab's two columns, wired with the shared controls
                # further down (gradio_ui/ltx_batch_i2v_ui.py).
                batch_i2v_long_controls = build_ltx_batch_i2v_long(reg)

            # ===================== Clip Chain (MiniMax H3) ====================
            # Shown only while the loaded base model publishes
            # constraints.chain (gradio_ui/h3_chain_ui.py; wired below).
            h3_chain_controls = build_h3_chain_tab(reg)

            # ============================ Edit (LTX) ==========================
            # Retake / Outpainting / Inpainting, each shown while the loaded
            # base model does NOT publish its constraints key: the reverse of
            # the H3 Edit tab next to it (gradio_ui/ltx_edit_ui.py; wired below).
            # Alpha Gen, the fourth area, is gated by feature_scope.py's
            # alpha_gen row (_gated_components below).
            ltx_edit_controls = build_ltx_edit_tab(reg)

            # ======================== Edit (MiniMax H3) =======================
            # Retake / Outpainting / Inpainting, shown while the loaded base
            # model publishes constraints.retake / outpaint / inpaint
            # (gradio_ui/h3_edit_ui.py; wired below).
            h3_edit_controls = build_h3_edit_tab(reg)

            # =========================== Style LoRA ==========================
            # Style/character LoRA browser. GET /loras -> gallery of the
            # kind=="style" adapters only (thumbnails served by the API);
            # selecting one appends a <lora:name:1.0> token to the shared
            # prompt above the tabs. Control LoRAs (the IC-LoRA adapters, e.g.
            # canny/pose/upscaler) are NOT shown here — they stay in the
            # Generate tab's reference-video adapter field.
            with gr.Tab(L("tab_style_lora")) as tab_style_lora:
                reg(tab_style_lora, "tab_style_lora", "label")
                # Style-LoRA names parallel to the gallery order, so a gallery
                # select index resolves 1:1 to a name (mirrors jobs_ids_state).
                style_names_state = gr.State([])
                reg(gr.Markdown(L("style_note"), elem_classes=["note"]),
                    "style_note", "value")
                style_reload_btn = reg(gr.Button(L("style_reload_btn")),
                                       "style_reload_btn", "value")
                style_gallery = gr.Gallery(
                    label=L("style_gallery_label"), columns=4, height="auto",
                    show_label=True, interactive=False, value=[],
                )
                reg(style_gallery, "style_gallery_label", "label")

            # ============================== Jobs =============================
            # GET /jobs list -> Dataframe; row select -> GET /jobs/{id} detail +
            # (completed) video + (failed) localized error; [Cancel / Delete] ->
            # DELETE /jobs/{id} (cancel if active, delete if terminal).
            with gr.Tab(L("tab_jobs")) as tab_jobs:
                reg(tab_jobs, "tab_jobs", "label")
                # Row order mirrors jobs_table; used to resolve a selected row
                # index -> job id (the Dataframe select event gives an index).
                jobs_ids_state = gr.State([])
                selected_job_state = gr.State(None)

                jobs_refresh_btn = reg(gr.Button(L("btn_jobs_refresh")),
                                       "btn_jobs_refresh", "value")
                jobs_table = gr.Dataframe(
                    headers=jobs_table_headers("en"),
                    datatype="str", column_count=(6, "fixed"),
                    interactive=False, wrap=True, value=[],
                )
                job_detail_json = reg(gr.JSON(label=L("lbl_job_detail")),
                                      "lbl_job_detail", "label")
                job_error_box = reg(gr.Textbox(label=L("lbl_job_error"),
                                               interactive=False, visible=False,
                                               lines=3),
                                    "lbl_job_error")
                job_video = reg(gr.Video(label=L("lbl_done_video")),
                                "lbl_done_video")
                with gr.Row():
                    job_action_btn = reg(gr.Button(L("btn_job_action"),
                                                   variant="stop"),
                                         "btn_job_action", "value")
                    job_action_msg = gr.Textbox(label="", show_label=False,
                                                interactive=False, container=False)

            # ============================ MP4 Info ===========================
            # Drop an mp4 -> POST /utils/mp4-info with the server-local
            # path Gradio's upload cache hands over -> the ``comment`` tag
            # (the same JSON as metadata.json) shown as-is. Read-only textbox;
            # no copy button (select-and-copy, owner ruling).
            with gr.Tab(L("tab_mp4info")) as tab_mp4info:
                reg(tab_mp4info, "tab_mp4info", "label")
                with gr.Row():
                    with gr.Column():
                        mp4info_file = reg(gr.File(
                            label=L("mp4info_lbl_file"), type="filepath",
                            file_count="single", file_types=["video"]),
                            "mp4info_lbl_file")
                    with gr.Column():
                        mp4info_text = reg(gr.Textbox(
                            label=L("mp4info_lbl_text"), lines=24,
                            interactive=False),
                            "mp4info_lbl_text")

            # ============================ Settings ===========================
            with gr.Tab(L("tab_settings")) as tab_settings:
                reg(tab_settings, "tab_settings", "label")

                # ---- Interface (language + theme) ----
                reg(gr.Markdown(f"### {L('h_ui')}"), "h_ui", "value")
                with gr.Row():
                    lang_dd = reg(gr.Dropdown(
                        choices=[("English", "en"), ("日本語", "ja")],
                        value="en", label=L("lbl_lang"),
                    ), "lbl_lang")
                    theme_dd = reg(gr.Dropdown(
                        choices=[(L("opt_dark"), "dark"), (L("opt_light"), "light")],
                        value="dark", label=L("lbl_theme"),
                    ), "lbl_theme")

                # ---- Connection (base_url + api-key badge; both build-time) ----
                reg(gr.Markdown(f"### {L('h_conn')}"), "h_conn", "value")
                base_url_box = reg(gr.Textbox(value=base_url, label=L("lbl_base_url"),
                                              interactive=False, buttons=["copy"],
                                              elem_classes=["base-url-box"]), "lbl_base_url")
                api_badge = reg(
                    gr.Markdown(L("badge_set") if api_key else L("badge_unset")),
                    "badge_set" if api_key else "badge_unset", "value",
                )

                # ---- Behavior (poll cadence -> generate/chain handlers) ----
                reg(gr.Markdown(f"### {L('h_behavior')}"), "h_behavior", "value")
                with gr.Row():
                    poll_interval = reg(gr.Number(value=1.0, label=L("lbl_poll"),
                                                  minimum=0.1), "lbl_poll")
                    poll_timeout = reg(gr.Number(value=120, label=L("lbl_timeout"),
                                                 precision=0, minimum=1), "lbl_timeout")

                # ---- Acceleration (per-job speed options; no restart) ----
                # NOTE: the VAE selector is unrelated to the server's vae_tiling
                # (a VRAM-saving tile split).
                reg(gr.Markdown(f"### {L('accel_section_title')}"),
                    "accel_section_title", "value")
                reg(gr.Markdown(L("accel_note"), elem_classes=["note"]),
                    "accel_note", "value")
                # GGUF逆量子化の Triton 1カーネル化のつまみ。
                # Triton の有無ではゲートしない（attention と同じ理由
                # ＝サーバが Triton 不在・例外・自己検証不一致のいずれでも黙って
                # 従来実装へ降格するので、二つ目の真理の源を作らない）。
                # ただし系統が fused_gguf_dequant_kernel を unsupported_features
                # に載せたときは、隠して既定値へ戻す（feature_scope.py を参照）。
                accel_fused_dequant = reg(gr.Checkbox(
                    value=FUSED_GGUF_DEQUANT_KERNEL_DEFAULT,
                    label=L("accel_lbl_fused_dequant"),
                    info=L("accel_info_fused_dequant"),
                ), "accel_lbl_fused_dequant")
                reg(accel_fused_dequant, "accel_info_fused_dequant", "info")
                # The radio's VALUES are the API literals ("sdpa"/"sage"); the
                # displayed choice strings are deliberately fixed, untranslated
                # text so switch_language needs no extra branch (only the label
                # and the info line are registered for translation).
                # Availability is NOT gated here: this UI ships with the server,
                # so it runs on the machine that has (or has not) SageAttention
                # installed, and the API degrades a sage request to sdpa on its
                # own — a client-side lockout would only add a second, drifting
                # source of truth.
                attention_backend = reg(gr.Radio(
                    choices=[("sdpa", "sdpa"), ("sage attention", "sage")],
                    value=ATTENTION_BACKEND_DEFAULT, label=L("accel_lbl_attention"),
                    info=L("accel_info_attention"),
                ), "accel_lbl_attention")
                reg(attention_backend, "accel_info_attention", "info")
                # Spark-H3 (MiniMax H3 only; Docs/MINIMAX_H3_DESIGN.md §6.11):
                # right under the attention radio, as on the operation panel.
                # Gated like VRAM 16GB mode below -- built INVISIBLE, shown by
                # refresh_model_dropdowns when the ACTIVE base model does not
                # name ``spark_h3`` (both LTX families do), hidden + reset
                # otherwise (feature_scope.py). The two sliders are shown
                # whenever the toggle is, on or off (no show/hide by the
                # toggle). Availability (/status spark_h3_available) is NOT
                # gated here, for the attention radio's reason: the server
                # runs the job without Spark-H3 and records "on->off".
                # Wired into every flow that sends attention_backend (single,
                # A2V, batch and chain): see dispatch() / chain_dispatch().
                accel_spark_h3 = reg(gr.Checkbox(
                    value=False,
                    label=L("accel_lbl_spark_h3"),
                    info=L("accel_info_spark_h3"),
                    visible=False,
                ), "accel_lbl_spark_h3")
                reg(accel_spark_h3, "accel_info_spark_h3", "info")
                accel_spark_h3_ratio = reg(gr.Slider(
                    minimum=1, maximum=50, step=1,
                    value=SPARK_H3_RATIO_PERCENT_DEFAULT,
                    label=L("accel_lbl_spark_h3_ratio"),
                    info=L("accel_info_spark_h3_ratio"),
                    visible=False,
                ), "accel_lbl_spark_h3_ratio")
                reg(accel_spark_h3_ratio, "accel_info_spark_h3_ratio", "info")
                accel_spark_h3_full_steps = reg(gr.Slider(
                    minimum=0, maximum=10, step=1,
                    value=SPARK_H3_FULL_STEPS_DEFAULT,
                    label=L("accel_lbl_spark_h3_full_steps"),
                    info=L("accel_info_spark_h3_full_steps"),
                    visible=False,
                ), "accel_lbl_spark_h3_full_steps")
                reg(accel_spark_h3_full_steps, "accel_info_spark_h3_full_steps", "info")
                # 利用可否は API 側が黙って no-op にするのでクライアント側で
                # ゲートしない（attention と同じ理由。すぐ上の attention_backend
                # の注釈を参照）。
                accel_prefetch = reg(gr.Checkbox(
                    value=BLOCK_SWAP_PREFETCH_DEFAULT, label=L("accel_lbl_prefetch"),
                    info=L("accel_info_prefetch"),
                ), "accel_lbl_prefetch")
                reg(accel_prefetch, "accel_info_prefetch", "info")
                # ここもクライアント側でゲートしない
                # （利用可否ではなく「積んでいるメモリ量しだい」で、サーバから
                # は判定できない。既定値は KEEP_RESIDENT_DEFAULT のまま説明文で
                # 「64GB以上推奨」と伝え、判断はユーザーに委ねる方針＝オーナー確定）。
                accel_keep_resident = reg(gr.Checkbox(
                    value=KEEP_RESIDENT_DEFAULT, label=L("accel_lbl_keep_resident"),
                    info=L("accel_info_keep_resident"),
                ), "accel_lbl_keep_resident")
                reg(accel_keep_resident, "accel_info_keep_resident", "info")
                # keep-resident embeddings (LTX 2.5): an INDEPENDENT switch —
                # it has no precondition on the keep-resident checkbox above or
                # on the prefetch one, so nothing here greys it out. Created
                # INVISIBLE on purpose: LTX 2.3 has no embeddings processor and
                # names the field in its ``unsupported_features``, and which base
                # model is active is unknown until the first /models pull, so the
                # row must not flash into view before it — refresh_model_dropdowns
                # below shows it once the ACTIVE base model says it is
                # supported (and hides + resets it again when it is not, via
                # gradio_ui/feature_scope.py). Screen position and wiring
                # position are deliberately different: it sits here, under the
                # skeleton-residency checkbox and above the VAE radio to match
                # the AviUtl2 panel, while the Acceleration INPUT lists append
                # it at their very end (see dispatch()/chain_dispatch()).
                accel_keep_resident_embeddings = reg(gr.Checkbox(
                    value=KEEP_RESIDENT_EMBEDDINGS_DEFAULT,
                    label=L("accel_lbl_keep_resident_embeddings"),
                    info=L("accel_info_keep_resident_embeddings"),
                    visible=False,
                ), "accel_lbl_keep_resident_embeddings")
                reg(accel_keep_resident_embeddings,
                    "accel_info_keep_resident_embeddings", "info")
                # VRAM 16GB mode (MiniMax H3 only): gated exactly like the
                # checkbox above -- built INVISIBLE, shown by
                # refresh_model_dropdowns once the ACTIVE base model does not
                # name ``vram16_mode`` in its unsupported_features (both LTX
                # families do), hidden + reset otherwise (feature_scope.py).
                # Wired into dispatch() (single, and the A2V batch's POST
                # /generate route; ahead of the trailing Acceleration block
                # shared with the Chain flow) and the H3 screens
                # (GenerationShared.settings); not into LTX's chain_dispatch().
                accel_vram16 = reg(gr.Checkbox(
                    value=VRAM16_MODE_DEFAULT_H3,
                    label=L("accel_lbl_vram16"),
                    info=L("accel_info_vram16"),
                    visible=False,
                ), "accel_lbl_vram16")
                reg(accel_vram16, "accel_info_vram16", "info")
                # Display name "PrunaVAED" is the product's correct name
                # (Docs/PRUNAVAED_WORKORDER.md §6.1); the API literal value
                # "prune_vaed" is an external contract and is not renamed.
                # PrunaVAED (VERIFICATION_LOG §52): pruned video-VAE
                # decoder. Wired the same way as attention_backend/
                # accel_prefetch/accel_keep_resident/accel_fused_dequant above
                # -- see dispatch()/chain_dispatch() below for how the selected
                # value reaches vae_mode in the request payload (single, chain
                # AND batch, via handlers.py / batch.py's BatchSnapshot).
                accel_vae = reg(gr.Radio(
                    choices=[("Default", "default"), ("PrunaVAED", "prune_vaed")],
                    value="default",
                    label=L("accel_lbl_vae"),
                    info=L("accel_info_vae"),
                ), "accel_lbl_vae")
                reg(accel_vae, "accel_info_vae", "info")
                # pi-H3 (MiniMax H3 only): gated like VRAM 16GB mode above --
                # built INVISIBLE, shown by refresh_model_dropdowns when the
                # ACTIVE base model does not name ``pi_h3`` (both LTX families
                # do), hidden + reset to "off" otherwise (feature_scope.py).
                # Wired into dispatch() (single, and the A2V batch's POST
                # /generate route; right after accel_vram16) and the H3 screens
                # (GenerationShared.settings); not into LTX's chain_dispatch(). While a
                # choice is on, the Generate tab's steps / shift sliders show
                # the server's constraints.pi_h3 values, locked, and are not sent
                # (constraints.pi_h3_locked_values). The warning below it is not
                # gated (a gated control's value is rewritten on reset); its
                # visibility follows the radio's .change.
                # "Fast VAE": the same radio also carries Sol-H3-VAE ("sol"),
                # split into ``pi_h3`` / ``sol_vae`` at one place
                # (constraints.split_fast_vae: dispatch() and the radio's
                # .change); what follows reads the pi-H3 value as before.
                # Built with all six choices (constraints.FAST_VAE_CHOICES:
                # pi-H3 v1.0 and v1.5); every refresh_model_dropdowns run
                # that shows the radio drops the pi-H3 versions GET /status
                # reports as not installed and puts the value back to "off"
                # when the current one is dropped (裁定 118 ⑦).
                accel_pi_h3 = reg(gr.Radio(
                    choices=list(FAST_VAE_CHOICES),
                    value="off",
                    label=L("accel_lbl_pi_h3"),
                    info=L("accel_info_pi_h3"),
                    visible=False,
                ), "accel_lbl_pi_h3")
                reg(accel_pi_h3, "accel_info_pi_h3", "info")
                accel_pi_h3_warning = reg(gr.Markdown(
                    L("accel_warn_pi_h3"), visible=False,
                    elem_classes=["pi-h3-warning"]), "accel_warn_pi_h3", "value")
                # The three Settings rows that ride as request flags, in the
                # operation panel's order. "Keep reference latents resident"
                # and "Text encoder combined read" are MiniMax H3's: built
                # INVISIBLE and gated like VRAM 16GB mode (shown by
                # refresh_model_dropdowns when the ACTIVE base model does not
                # name them, hidden + reset to off otherwise;
                # feature_scope.py). "Text encoder conditioning cache" is taken
                # by every family, so it is always shown and rides on every
                # send (dispatch(), chain_dispatch() and the H3 screens'
                # GenerationShared.settings; each key only when on). None of the three
                # choices is saved.
                accel_keep_reference_latents = reg(gr.Checkbox(
                    value=False,
                    label=L("accel_lbl_keep_reference_latents"),
                    info=L("accel_info_keep_reference_latents"),
                    visible=False,
                ), "accel_lbl_keep_reference_latents")
                reg(accel_keep_reference_latents,
                    "accel_info_keep_reference_latents", "info")
                accel_keep_text_conditioning = reg(gr.Checkbox(
                    value=False,
                    label=L("accel_lbl_keep_text_conditioning"),
                    info=L("accel_info_keep_text_conditioning"),
                ), "accel_lbl_keep_text_conditioning")
                reg(accel_keep_text_conditioning,
                    "accel_info_keep_text_conditioning", "info")
                accel_te_combined_read = reg(gr.Checkbox(
                    value=False,
                    label=L("accel_lbl_te_combined_read"),
                    info=L("accel_info_te_combined_read"),
                    visible=False,
                ), "accel_lbl_te_combined_read")
                reg(accel_te_combined_read, "accel_info_te_combined_read", "info")

                # ---- Output (generation conditions in the mp4) ----
                # Not an acceleration option, but a per-job request field
                # carried the same way (request field, sent only when it
                # differs from the server default) -- see dispatch()/
                # chain_dispatch() and BatchSnapshot for the wiring.
                reg(gr.Markdown(f"### {L('output_section_title')}"),
                    "output_section_title", "value")
                output_embed_mp4_metadata = reg(gr.Checkbox(
                    value=EMBED_MP4_METADATA_DEFAULT,
                    label=L("output_lbl_embed_mp4_metadata"),
                    info=L("output_info_embed_mp4_metadata"),
                ), "output_lbl_embed_mp4_metadata")
                reg(output_embed_mp4_metadata,
                    "output_info_embed_mp4_metadata", "info")

                # ---- Dynamic Prompts (the server expands {a|b} / __name__) ----
                # The operation panel's Toolbox > Prompts: the switch and its
                # two options, at the server's defaults (off / off / on), with
                # the panel's wording. Every family and every send takes them
                # (dispatch(), chain_dispatch() and the H3 screens through
                # GenerationShared.settings); the keys ride only while the switch is on
                # (dynamic_prompts.dynamic_prompts_fields), and while it is on
                # the prompt's dynamic <lora:...> tags stay in the text for the
                # server (handlers.parse_prompt_loras). Not gated by the base
                # model, and the choice is not saved.
                reg(gr.Markdown(f"### {L('dp_section_title')}"),
                    "dp_section_title", "value")
                dp_enabled = reg(gr.Checkbox(
                    value=DYNAMIC_PROMPTS_ENABLED_DEFAULT,
                    label=L("dp_lbl_enabled"),
                ), "dp_lbl_enabled")
                # latex_delimiters=[]: the text has a literal "$$ and $$".
                reg(gr.Markdown(L("dp_note"), elem_classes=["note"],
                                latex_delimiters=[]),
                    "dp_note", "value")
                dp_link_seed = reg(gr.Checkbox(
                    value=DYNAMIC_PROMPTS_LINK_SEED_DEFAULT,
                    label=L("dp_lbl_link_seed"),
                    info=L("dp_info_link_seed"),
                ), "dp_lbl_link_seed")
                reg(dp_link_seed, "dp_info_link_seed", "info")
                dp_write_template = reg(gr.Checkbox(
                    value=DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT,
                    label=L("dp_lbl_write_template"),
                    info=L("dp_info_write_template"),
                ), "dp_lbl_write_template")
                reg(dp_write_template, "dp_info_write_template", "info")

                # ---- Server config viewer (raw /config + comfort-limit table) ----
                reg(gr.Markdown(f"### {L('h_server')}"), "h_server", "value")
                with gr.Accordion(L("sum_config"), open=False) as config_accordion:
                    reg(config_accordion, "sum_config", "label")
                    server_config_json = gr.JSON(value={})
                reg(gr.Markdown(L("lbl_maxframes")), "lbl_maxframes", "value")
                # The WebUI's table: six resolutions x seven columns
                # (build_spill_rows; empty unless an LTX model is loaded).
                spill_table = gr.Dataframe(
                    headers=spill_table_headers("en"),
                    datatype="str",
                    column_count=(1 + len(COMFORT_TABLE_COLUMNS), "fixed"),
                    interactive=False, value=[],
                )
                reg(gr.Markdown(L("cap_over"), elem_classes=["note"]), "cap_over", "value")

                # ---- Models (model management: per-category dropdowns) ----
                # Independent section (parent ruling): it shares NO closure or
                # outputs with on_page_load / on_refresh_config — it registers
                # its own event listeners below.
                reg(gr.Markdown(f"### {L('model_section_title')}"),
                    "model_section_title", "value")
                # Base model (multi-engine axis; VERIFICATION_LOG §85).
                # Choices come from GET /models' base_models[] — label =
                # display_name, value = id — and the value doubles as the
                # "which base model is active" readout (refresh_model_dropdowns
                # re-selects active_base_model). The labels are
                # language-independent, so switch_language only has to
                # re-stamp this component's own label.
                model_base_dd = reg(gr.Dropdown(
                    choices=[], value=None, label=L("model_base_label")),
                    "model_base_label")
                with gr.Row():
                    model_dd_transformer = reg(gr.Dropdown(
                        choices=[(MODEL_DEFAULT, MODEL_DEFAULT)], value=MODEL_DEFAULT,
                        label=L("model_cat_transformer")), "model_cat_transformer")
                    model_dd_text_encoder = reg(gr.Dropdown(
                        choices=[(MODEL_DEFAULT, MODEL_DEFAULT)], value=MODEL_DEFAULT,
                        label=L("model_cat_text_encoder")), "model_cat_text_encoder")
                with gr.Row():
                    model_dd_video_vae = reg(gr.Dropdown(
                        choices=[(MODEL_DEFAULT, MODEL_DEFAULT)], value=MODEL_DEFAULT,
                        label=L("model_cat_video_vae")), "model_cat_video_vae")
                    model_dd_audio = reg(gr.Dropdown(
                        choices=[(MODEL_DEFAULT, MODEL_DEFAULT)], value=MODEL_DEFAULT,
                        label=L("model_cat_audio")), "model_cat_audio")
                with gr.Row():
                    model_refresh_btn = reg(gr.Button(L("model_btn_refresh")),
                                            "model_btn_refresh", "value")
                    model_load_btn = reg(gr.Button(L("model_btn_load"),
                                                   variant="primary"),
                                         "model_btn_load", "value")
                model_status_box = gr.Textbox(label="", show_label=False,
                                              interactive=False, container=False)
                reg(gr.Markdown(L("model_hint"), elem_classes=["note"]),
                    "model_hint", "value")

                # ---- Danger zone (gated by a confirmation checkbox) ----
                reg(gr.Markdown(f"### {L('h_danger')}"), "h_danger", "value")
                danger_chk = reg(gr.Checkbox(value=False, label=L("chk_danger")),
                                 "chk_danger")
                with gr.Row():
                    unload_confirm_btn = reg(gr.Button(L("btn_unload_confirm"),
                                                       interactive=False),
                                             "btn_unload_confirm", "value")
                    purge_btn = reg(gr.Button(L("btn_purge"), variant="stop",
                                              interactive=False),
                                    "btn_purge", "value")
                purge_msg = gr.Textbox(label="", show_label=False,
                                       interactive=False, container=False)

        # ---- events ----
        refresh_btn.click(refresh_status, inputs=lang_state, outputs=status_box)
        # Top-bar Refresh also refreshes the Settings config viewer + comfort
        # table. The table is LTX's: the three /config wirings take
        # gen_scope_state as their last input and build it for the loaded
        # family (build_spill_rows); a change of the held config or of the
        # loaded base model rebuilds it from both (below), so the page load's
        # two fetches (/config and /models) end on the right table whichever
        # lands last.
        def _spill_table_for_scope(cfg_v, scope_v):
            return gr.update(value=build_spill_rows(cfg_v, _family(scope_v)))

        refresh_btn.click(
            on_refresh_config, inputs=[config_state, lang_state, gen_scope_state],
            outputs=[config_state, server_config_json, spill_table, preset, adapter],
        )

        # Settings /config auto-retry: ticks at config_retry_timer's interval
        # while active, calling on_config_retry, which disables the timer on
        # success (or once CONFIG_RETRY_MAX_ATTEMPTS is exhausted).
        config_retry_timer.tick(
            on_config_retry, inputs=[config_state, config_retry_state, lang_state,
                                     gen_scope_state],
            outputs=[config_state, preset, adapter, server_config_json, spill_table,
                     config_retry_state, config_retry_timer],
        )

        # chain_preset choices mirror the Generate preset, but are refreshed via
        # this dedicated config_state.change listener rather than folded into the
        # shared on_page_load / on_config_retry / on_refresh_config returns --
        # those closures' return arity must stay fixed (test_gradio_handlers
        # unpacks the on_page_load and on_config_retry returns by position).
        # config_state is updated by every one of those paths, so this single
        # listener covers page-load, refresh and retry uniformly.
        config_state.change(
            lambda cfg: gr.update(choices=build_preset_choices(cfg),
                                  value=pick_default_preset(cfg)),
            inputs=config_state, outputs=chain_preset,
        )

        # The comfort guides follow the new size through their own
        # width / height / frames listeners.
        preset.change(
            apply_preset,
            inputs=[preset, config_state],
            outputs=[width, height, num_frames, crop_enabled, crop_w, crop_h,
                     crop_row],
        ).then(
            format_duration_label, inputs=[num_frames, frame_rate],
            outputs=duration_md,
        )

        # Live duration readout: recompute on any frames/fps edit.
        for _dctrl in (num_frames, frame_rate):
            _dctrl.change(format_duration_label, inputs=[num_frames, frame_rate],
                          outputs=duration_md)
        qmode.change(on_qmode_change, inputs=[qmode, lang_state], outputs=qmode)
        crop_enabled.change(on_crop_toggle, inputs=crop_enabled, outputs=crop_row)

        # The loaded base model's constraints changed (a refresh / Load picked
        # up another base model): re-shape the sampling sliders and the
        # width / height / frames labels, then re-apply the HTML ``min``
        # step-snap base of the three Numbers client-side from their new
        # labels (see _min_attr_js below for why ``min`` is not a server-side
        # prop). The comfort guides listen to gen_scope_state themselves.
        # The Settings pi-H3 radio is an input so a reload onto another H3
        # weight keeps the sliders locked while a choice is on.
        def on_gen_scope_change(scope_v, lang_v, pi_h3_v):
            pi_h3_v, _sol = split_fast_vae(pi_h3_v)
            return single_scope_updates(scope_constraints(scope_v), lang_v,
                                        pi_h3_v)

        gen_scope_state.change(
            on_gen_scope_change,
            inputs=[gen_scope_state, lang_state, accel_pi_h3],
            outputs=[steps, cfg, shift_video, shift_audio, cap_lock,
                     width, height, num_frames],
            show_progress="hidden",
        ).then(None, js=_GEN_MIN_FROM_LABELS_JS)

        # pi-H3 radio: the three sampling sliders (locked at the choice's
        # served values, or back to the scope's own look / defaults), the lock
        # caption, and the warning (shown while a pi-H3 choice is on; Sol is
        # split off first, so it locks nothing and shows no warning). Nothing
        # else on the Generate tab is touched.
        def on_pi_h3_change(pi_h3_v, scope_v):
            pi_h3_v, _sol = split_fast_vae(pi_h3_v)
            return pi_h3_sampling_updates(scope_constraints(scope_v), pi_h3_v) + (
                gr.update(visible=pi_h3_v not in (None, "", PI_H3_OFF)),)

        accel_pi_h3.change(
            on_pi_h3_change,
            inputs=[accel_pi_h3, gen_scope_state],
            outputs=[steps, shift_video, shift_audio, cap_pi_h3_lock,
                     accel_pi_h3_warning],
            show_progress="hidden",
        )
        gr.on(
            triggers=[config_state.change, gen_scope_state.change],
            fn=_spill_table_for_scope, inputs=[config_state, gen_scope_state],
            outputs=spill_table, show_progress="hidden",
        )

        # ---- MiniMax H3 parts that follow the loaded base model ----
        # Each is shown on the key its constraints publish
        # (h3_requests.takes), never on an engine name: the LTX Clip Chain tab
        # is hidden while the model has its own chain (constraints.chain), the
        # A2V Strength slider shows the served range and default while it
        # takes A2V on POST /generate (constraints.source_audio), and the
        # Reference accordion shows while it takes references
        # (constraints.reference). Hiding them writes no value: the handlers
        # read the same keys before sending anything.
        def on_gen_scope_h3(scope_v):
            c = scope_constraints(scope_v)
            spec = source_audio_strength_spec(c)
            if spec is None:
                strength_u = gr.update(visible=False)
            else:
                strength_u = gr.update(visible=True, minimum=spec["min"],
                                       maximum=spec["max"], step=spec["step"],
                                       value=spec["default"])
            return (gr.update(visible=not takes(c, "chain")), strength_u,
                    gr.update(visible=takes(c, "reference")))

        gen_scope_state.change(
            on_gen_scope_h3, inputs=gen_scope_state,
            outputs=[tab_concat, gen_a2v_strength, ref_accordion],
            show_progress="hidden",
        )

        # The tag line under the Reference inputs: each file's tag
        # (<Picture n> / <Video n> / <Audio n>, n = its position) and name.
        def on_ref_tags(pics, vids, auds):
            return gr.update(value=reference_tag_line(
                reference_files(pics, vids, auds)))

        gr.on(
            triggers=[ref_pictures.change, ref_videos.change, ref_audios.change],
            fn=on_ref_tags, inputs=[ref_pictures, ref_videos, ref_audios],
            outputs=ref_tags_md, show_progress="hidden",
        )

        # The Reference notices under the Generate button (the operation
        # panel's referenceNotices), while the base model takes references.
        # The language is read from lang_dd itself (see relabel_stage2_window
        # below for why).
        def on_gen_ref_notices(scope_v, weights_v, enable_v, a2v_audio_v,
                               pics, vids, auds, lang):
            c = scope_constraints(scope_v)
            if not takes(c, "reference"):
                return gr.update(value="", visible=False)
            a2v_active = bool(a2v_audio_v)
            used = (len(reference_files(pics, vids, auds))
                    if enable_v and not a2v_active else 0)
            codes = reference_notices((weights_v or {}).get("transformer_role"),
                                      bool(enable_v), a2v_active, used)
            if not codes:
                return gr.update(value="", visible=False)
            return gr.update(value="\n\n".join(L(_REF_NOTICE_KEYS[code], lang)
                                               for code in codes), visible=True)

        gr.on(
            triggers=[gen_scope_state.change, gen_weights_state.change,
                      lang_dd.change, ref_enable.change, ref_pictures.change,
                      ref_videos.change, ref_audios.change, gen_a2v_audio.change],
            fn=on_gen_ref_notices,
            inputs=[gen_scope_state, gen_weights_state, ref_enable, gen_a2v_audio,
                    ref_pictures, ref_videos, ref_audios, lang_dd],
            outputs=gen_ref_notice_md, show_progress="hidden",
        )

        # The comfort guide under the Generate button on a sequence-rows family
        # (MiniMax H3): comfort.single_comfort_frames at this size, with the
        # keyframe images that ride and the Reference cards that are sent
        # (h3_requests.references_sent) -- the operation panel's Duration
        # marker, as one line. Hidden when the family has no rows line (LTX).
        kf_pairs = [c for slot in kf_slots for c in (slot[0], slot[1])]

        def on_gen_comfort(w, h, nf, cfg_v, scope_v, weights_v, lang,
                           enable_v, pics, vids, auds, a2v_audio_v, *kf_flat_pairs):
            c = scope_constraints(scope_v)
            weights_v = weights_v or {}
            keyframe_count = sum(1 for i in range(0, len(kf_flat_pairs), 2)
                                 if kf_flat_pairs[i] and kf_flat_pairs[i + 1])
            files = (reference_files(pics, vids, auds)
                     if references_sent(c, enable_v,
                                        weights_v.get("transformer_role"),
                                        bool(a2v_audio_v)) else [])
            frames = single_comfort_frames(
                (cfg_v or {}).get("limits"), _family(scope_v) or "",
                weights_v.get("transformer_quant_class"), w, h, c["num_frames"],
                keyframe_count=keyframe_count,
                references=sequence_references(files))
            if frames is None:
                return gr.update(value="", visible=False)
            return gr.update(value=single_comfort_text(frames, nf, lang), visible=True)

        gr.on(
            triggers=[width.change, height.change, num_frames.change,
                      config_state.change, gen_scope_state.change,
                      gen_weights_state.change, lang_dd.change, ref_enable.change,
                      ref_pictures.change, ref_videos.change, ref_audios.change,
                      gen_a2v_audio.change, *(c.change for c in kf_pairs)],
            fn=on_gen_comfort,
            inputs=[width, height, num_frames, config_state, gen_scope_state,
                    gen_weights_state, lang_dd, ref_enable, ref_pictures,
                    ref_videos, ref_audios, gen_a2v_audio, *kf_pairs],
            outputs=gen_comfort_md, show_progress="hidden",
        )

        # Theme: pure-frontend toggle (no backend round-trip). Matches the mount
        # site's dark-default js.
        theme_dd.change(
            None, inputs=theme_dd, outputs=None,
            js="(v) => { document.body.classList.toggle('light', v === 'light'); "
               "document.body.classList.toggle('dark', v === 'dark'); }",
        )

        kf_inputs: list[object] = []
        for kf_enabled, kf_image, kf_frame, kf_strength in kf_slots:
            kf_inputs.extend([kf_enabled, kf_image, kf_frame, kf_strength])

        # A control adapter needs a reference video; "None" (ADAPTER_NONE) and any
        # empty/unset selection do not. Grey out (and CLEAR any uploaded file on)
        # the reference-video input unless a real adapter is chosen, so the field's
        # enabled state matches what the handler actually consumes (handlers.py
        # use_adapter check). Clearing the value on de-select avoids a stale video
        # lingering behind a greyed-out control.
        def on_adapter_change(adapter_value):
            if not adapter_value or adapter_value == ADAPTER_NONE:
                return gr.update(interactive=False, value=None)
            return gr.update(interactive=True)

        # NAG (non-CFG Negative): the shared negative-prompt textbox is
        # interactive ONLY while the checkbox is on (CSS's .negative-greyed
        # selectors key off the disabled/readonly state, so no extra CSS
        # follow-up is needed here).
        def on_nag_enable_toggle(enabled):
            return gr.update(interactive=bool(enabled))

        # Method choice ("nag" / "vsf") toggles which parameter group is shown:
        # each method's group is mutually exclusive (only one non-CFG negative
        # method runs per job).
        def on_nag_method_change(method):
            is_vsf = method == "vsf"
            return gr.update(visible=not is_vsf), gr.update(visible=is_vsf)

        # ---- Generate button dispatch (single vs. batch A2V) ----
        # The middle stage of the Generate button's click chain. When batch A2V
        # is OFF it delegates verbatim to the ``generate`` handler (same
        # values, same 3 outputs). When ON it instead snapshots the whole
        # Generate tab into a BatchSnapshot and hands it to the in-process
        # BatchRunner, then returns immediately (the run proceeds on a daemon
        # thread; the batch_timer below reflects its progress). The batch
        # inputs come after the single-path scalar positionals so each of
        # those maps to the same generate() argument, and a NEW batch input
        # goes at the end of that batch run rather than after the Acceleration
        # block (whose trailing order is pinned by tests/test_gradio_ui.py).
        # *kf_flat: the keyframe quads, wired as the TAIL of inputs (see generate_btn.click below).
        def dispatch(prompt_v, negative_v,
                     width_v, height_v, crop_en_v, crop_w_v, crop_h_v,
                     num_frames_v, frame_rate_v, seed_v,
                     adapter_v, adapter_strength_v, control_adherence_v,
                     reference_strength_v, ref_video_v, config_v,
                     lang_v, poll_interval_v, poll_timeout_v, gen_a2v_audio_v,
                     batch_enable_v, batch_rows_v, batch_wav_dir_v,
                     batch_out_mode_v, batch_out_dir_v, batch_add_replace_v,
                     batch_img_dir_v, batch_chunked_upsample_v,
                     gen_scope_v, steps_v, shift_video_v, shift_audio_v,
                     accel_vram16_v, accel_pi_h3_v,
                     accel_spark_h3_v, accel_spark_h3_ratio_v,
                     accel_spark_h3_full_steps_v,
                     gen_a2v_strength_v, gen_weights_v,
                     ref_enable_v, ref_pictures_v, ref_videos_v, ref_audios_v,
                     accel_keep_reference_latents_v,
                     accel_keep_text_conditioning_v, accel_te_combined_read_v,
                     dp_enabled_v, dp_link_seed_v, dp_write_template_v,
                     nag_enabled_v, nag_scale_v, nag_tau_v, nag_alpha_v,
                     nag_method_v, vsf_scale_v, attention_backend_v, accel_prefetch_v,
                     accel_keep_resident_v, accel_fused_dequant_v, accel_vae_v,
                     accel_keep_resident_embeddings_v,
                     output_embed_mp4_metadata_v,
                     *kf_flat):
            kf_slot_values = [tuple(kf_flat[i:i + 4])
                              for i in range(0, len(kf_flat), 4)]
            if not batch_enable_v:
                # Single-generation path: straight delegation (these
                # positionals ARE the generate() signature, with the whole
                # keyframe grid handed over as the single ``kf_slots`` list in
                # third position); nag_*/neg_method/vsf_* and the
                # Acceleration/Output fields are passed as keywords since they
                # sit at the end of generate()'s signature. The Fast VAE radio
                # is split into its two fields here (the one place).
                pi_h3_v, sol_vae_v = split_fast_vae(accel_pi_h3_v)
                yield from generate(
                    prompt_v, negative_v, kf_slot_values,
                    width_v, height_v, crop_en_v, crop_w_v, crop_h_v,
                    num_frames_v, frame_rate_v, seed_v,
                    adapter_v, adapter_strength_v, control_adherence_v,
                    reference_strength_v, ref_video_v, config_v,
                    lang_v, poll_interval_v, poll_timeout_v, gen_a2v_audio_v,
                    nag_enabled=nag_enabled_v, nag_scale=nag_scale_v,
                    nag_tau=nag_tau_v, nag_alpha=nag_alpha_v,
                    neg_method=nag_method_v, vsf_scale=vsf_scale_v,
                    attention_backend=attention_backend_v,
                    block_swap_prefetch=accel_prefetch_v,
                    keep_resident=accel_keep_resident_v,
                    fused_gguf_dequant_kernel=accel_fused_dequant_v,
                    vae_mode=accel_vae_v,
                    keep_resident_embeddings=bool(
                        accel_keep_resident_embeddings_v),
                    embed_mp4_metadata=bool(output_embed_mp4_metadata_v),
                    constraints=scope_constraints(gen_scope_v),
                    num_inference_steps=steps_v, shift_video=shift_video_v,
                    shift_audio=shift_audio_v,
                    vram16_mode=bool(accel_vram16_v),
                    pi_h3=pi_h3_v, sol_vae=sol_vae_v,
                    spark_h3=bool(accel_spark_h3_v),
                    spark_h3_ratio_percent=accel_spark_h3_ratio_v,
                    spark_h3_full_steps=accel_spark_h3_full_steps_v,
                    source_audio_strength=gen_a2v_strength_v,
                    transformer_role=(gen_weights_v or {}).get("transformer_role"),
                    reference_enabled=bool(ref_enable_v),
                    reference_pictures=ref_pictures_v,
                    reference_videos=ref_videos_v,
                    reference_audios=ref_audios_v,
                    keep_reference_latents=bool(accel_keep_reference_latents_v),
                    keep_text_conditioning=bool(accel_keep_text_conditioning_v),
                    te_combined_read=bool(accel_te_combined_read_v),
                    dynamic_prompts_enabled=bool(dp_enabled_v),
                    dynamic_prompts_link_seed=bool(dp_link_seed_v),
                    dynamic_prompts_write_template=bool(dp_write_template_v))
                return

            rows = batch_rows_v or []
            if not rows:
                yield L("batch_msg_no_wav", lang_v), "", None
                return

            # The loaded base model decides the route: with
            # constraints.source_audio (MiniMax H3) every row goes to POST
            # /generate on that model's grid and size multiple
            # (batch.generate_route); otherwise the LTX chain route below.
            constraints_v = scope_constraints(gen_scope_v)
            on_generate = takes(constraints_v, "source_audio")
            try:
                width_i, height_i = int(width_v), int(height_v)
                seed_i = int(seed_v)
                fps_f = float(frame_rate_v) if frame_rate_v else 24.0
            except (TypeError, ValueError):
                yield L("msg_bad_dimension", lang_v), "", None
                return
            if on_generate:
                multiple = constraints_v["dimension_multiple"]
                if width_i % multiple != 0 or height_i % multiple != 0:
                    yield L("msg_bad_dimension_rule", lang_v).format(m=multiple), "", None
                    return
            elif width_i % 64 != 0 or height_i % 64 != 0:
                yield L("msg_bad_dimension", lang_v), "", None
                return

            # NAG precheck (owner requirement): non-CFG Negative enabled but the
            # shared negative prompt is empty -> reject with zero API calls,
            # same yield-shape as the "no wav rows" check above (the message
            # goes to the progress textbox only; no gr.Warning toast here).
            if nag_enabled_v and not (negative_v or "").strip():
                yield L("nag_msg_negative_required", lang_v), "", None
                return

            # --- <lora:...> tokens: parsed PER ROW, here on the UI thread.
            # The text a row sends is the card prompt and the row prompt
            # composed per the add/replace mode, so that composed string is
            # what goes through the same parser the Generate tab uses (see
            # batch.prepare_batch_rows). Doing it here rather than in the
            # runner is what keeps the known-name list, the UI language and
            # gr.Warning reachable; the runner only forwards the result. ---
            prompt_mode_v = batch_add_replace_v or "add"
            use_adapter_v = bool(adapter_v) and adapter_v != ADAPTER_NONE
            known: list = []
            if rows_have_lora_tokens(rows, prompt_v, prompt_mode_v):
                try:
                    lora_list = api.list_loras()
                except Exception as exc:
                    yield L("lora_msg_list_failed", lang_v).format(err=exc), "", None
                    return
                known = [e.get("name") for e in (lora_list or [])
                         if isinstance(e, dict) and e.get("name")]
            lora_err = prepare_batch_rows(
                rows, prompt_v, prompt_mode_v, known, lang_v,
                use_adapter=use_adapter_v, adapter=adapter_v,
                adapter_strength=adapter_strength_v,
                skip_dynamic_variants=bool(dp_enabled_v))
            if lora_err is not None:
                yield lora_err, "", None
                return

            # crop_output — identical arithmetic to the generate handler's path.
            crop_output = None
            try:
                if crop_en_v and int(crop_w_v) > 0 and int(crop_h_v) > 0:
                    crop_output = {"width": int(crop_w_v), "height": int(crop_h_v)}
            except (TypeError, ValueError):
                crop_output = None

            # shared keyframe images (common i2v slots) -> (path, frame, strength),
            # collected the same way the generate handler builds ``to_upload``.
            shared_images: list[tuple] = []
            for en, img, fr, st in kf_slot_values:
                if en and img:
                    try:
                        shared_images.append((img, int(fr or 0), float(st)))
                    except (TypeError, ValueError):
                        continue

            interval, timeout_s = _resolve_poll(poll_interval_v, poll_timeout_v)
            out_dir = str(batch_manifest.resolve_output_dir(
                batch_wav_dir_v, batch_out_mode_v, batch_out_dir_v))

            snapshot = BatchSnapshot(
                wav_dir=batch_wav_dir_v,
                out_dir=out_dir,
                img_dir=batch_img_dir_v or "",
                prompt_common=prompt_v,
                negative=negative_v or "",
                prompt_mode=prompt_mode_v,
                width=width_i,
                height=height_i,
                crop_output=crop_output,
                frame_rate=fps_f,
                seed=seed_i,
                shared_images=shared_images,
                use_adapter=use_adapter_v,
                ref_video_path=ref_video_v,
                control_adherence=control_adherence_v,
                reference_strength=reference_strength_v,
                poll_interval=interval,
                poll_timeout_s=timeout_s,
                nag_enabled=bool(nag_enabled_v),
                nag_scale=float(nag_scale_v),
                nag_tau=float(nag_tau_v),
                nag_alpha=float(nag_alpha_v),
                neg_method=nag_method_v,
                vsf_scale=float(vsf_scale_v),
                # Acceleration: the batch runner builds its payloads from THIS
                # snapshot, not from handler args — without this line an
                # overnight batch would silently stay at the default.
                attention_backend=attention_backend_v or ATTENTION_BACKEND_DEFAULT,
                block_swap_prefetch=bool(accel_prefetch_v),
                keep_resident=bool(accel_keep_resident_v),
                fused_gguf_dequant_kernel=bool(accel_fused_dequant_v),
                # The batch's own checkbox, sent explicitly either way (the
                # Generate tab's single a2v send is untouched by this).
                chunked_upsample=bool(batch_chunked_upsample_v),
                vae_mode=accel_vae_v or "default",
                keep_resident_embeddings=bool(accel_keep_resident_embeddings_v),
                # Output: same reason as the Acceleration fields --
                # the runner reads the snapshot, so an unfilled field would
                # silently stay at the default.
                embed_mp4_metadata=bool(output_embed_mp4_metadata_v),
                # Skip ceiling for the start-time re-judgment — the SAME value
                # the Set audios scan used, so a Start never re-judges against
                # a different cap than the table the user is looking at.
                num_frames=int(num_frames_v or MAX_FRAMES),
                # Spark-H3 (MiniMax H3): same reason as the Acceleration
                # fields above -- the runner reads the snapshot.
                spark_h3=bool(accel_spark_h3_v),
                spark_h3_ratio_percent=accel_spark_h3_ratio_v,
                spark_h3_full_steps=accel_spark_h3_full_steps_v,
                # The loaded base model (it decides the route) and, for the
                # POST /generate route (MiniMax H3), what the Generate tab's
                # single send carries: the sampling sliders, the Settings
                # rows and the A2V Strength -- frozen here like the rest.
                constraints=constraints_v,
                num_inference_steps=steps_v,
                shift_video=shift_video_v,
                shift_audio=shift_audio_v,
                vram16_mode=bool(accel_vram16_v),
                pi_h3=split_fast_vae(accel_pi_h3_v)[0],
                sol_vae=split_fast_vae(accel_pi_h3_v)[1],
                source_audio_strength=gen_a2v_strength_v,
                keep_reference_latents=bool(accel_keep_reference_latents_v),
                # Both routes (LTX takes it too).
                keep_text_conditioning=bool(accel_keep_text_conditioning_v),
                te_combined_read=bool(accel_te_combined_read_v),
                # Dynamic Prompts: both routes, frozen like the rest.
                dynamic_prompts_enabled=bool(dp_enabled_v),
                dynamic_prompts_link_seed=bool(dp_link_seed_v),
                dynamic_prompts_write_template=bool(dp_write_template_v),
            )

            ok, msg = get_runner().start(snapshot, rows, api)
            if ok:
                n = len([r for r in rows if r.stat in
                         (STAT_WAITING, STAT_FAILED, STAT_GENERATING)])
                yield L("batch_msg_started", lang_v).format(n=n), "", None
            else:
                yield _batch_start_reason(msg, lang_v), "", None

        # Batch-aware restore for stage 3: while batch mode is on AND the runner
        # actually took off (running/stopping), the button stays disabled and
        # shows "Batching a2v..." so the run is visibly in progress; the
        # batch_timer tick below restores it to "Start a2v batch" once the runner
        # returns to idle. Otherwise (batch off, or a start that failed and left
        # the runner idle) it re-enables to the appropriate normal label.
        def _restore(enable, lang):
            if enable and get_runner().state != STATE_IDLE:
                return gr.update(interactive=False, value=L("batch_running", lang))
            key = "batch_start" if enable else "btn_generate"
            return gr.update(interactive=True, value=L(key, lang))

        def arm_batch_timer():
            # Only tick the batch table while a run is actually in flight.
            return gr.update(active=(get_runner().state != STATE_IDLE))

        generate_btn.click(
            on_generate_btn_start, inputs=lang_state, outputs=generate_btn,
        ).then(
            dispatch,
            # nag_enabled/nag_scale/nag_tau/nag_alpha, then nag_method/
            # vsf_scale, then the Acceleration attention selector, the
            # block-swap prefetch checkbox, the keep-resident checkbox, the
            # fused-dequant checkbox, the VAE radio (PrunaVAED) AND the
            # keep-resident-embeddings checkbox, then the Output
            # embed-mp4-metadata checkbox, come after every other scalar
            # positional (matching dispatch()'s signature order, which places
            # them after batch_chunked_upsample_v).
            inputs=[prompt, negative, width, height,
                    crop_enabled, crop_w, crop_h, num_frames, frame_rate, seed,
                    adapter, adapter_strength, control_adherence,
                    reference_strength_slider, ref_video, config_state,
                    lang_state, poll_interval, poll_timeout, gen_a2v_audio,
                    batch_enable, batch_rows_state, batch_wav_dir,
                    batch_out_mode, batch_out_dir, batch_add_replace,
                    batch_img_dir, batch_chunked_upsample,
                    # The loaded base model's constraints + the sampling
                    # sliders (read only when the constraints carry
                    # ``sampling``). Placed before the NAG block so the
                    # trailing order shared with the Chain flow is unchanged.
                    gen_scope_state, steps, shift_video, shift_audio,
                    # VRAM 16GB mode (MiniMax H3; not the Chain flow): here
                    # for the same reason as the sliders above. pi-H3
                    # (MiniMax H3) right after it, for the same reason.
                    accel_vram16, accel_pi_h3,
                    # Spark-H3 (MiniMax H3): the toggle and its two sliders,
                    # here for the same reason (the Chain flow appends them
                    # after its stage-2 window instead).
                    accel_spark_h3, accel_spark_h3_ratio,
                    accel_spark_h3_full_steps,
                    # MiniMax H3 (single, A2V and the A2V batch): the A2V
                    # Strength, the loaded weights' kind, the Reference
                    # accordion (Enable + its three inputs) and the three
                    # Settings rows -- here for the same reason (ahead of the
                    # NAG block, so the trailing order shared with the Chain
                    # flow is unchanged).
                    gen_a2v_strength, gen_weights_state,
                    ref_enable, ref_pictures, ref_videos, ref_audios,
                    accel_keep_reference_latents, accel_keep_text_conditioning,
                    accel_te_combined_read,
                    # Dynamic Prompts (every family; single, A2V and the A2V
                    # batch): here for the same reason (ahead of the NAG block).
                    dp_enabled, dp_link_seed, dp_write_template,
                    nag_enabled, nag_scale, nag_tau, nag_alpha,
                    nag_method, vsf_scale, attention_backend, accel_prefetch,
                    accel_keep_resident, accel_fused_dequant, accel_vae,
                    accel_keep_resident_embeddings,
                    output_embed_mp4_metadata,
                    # Nothing may be appended after this: dispatch()'s *kf_flat
                    # swallows everything from here to the end of the list.
                    *kf_inputs],
            outputs=[progress_box, job_box, video_out],
        ).then(
            _restore, inputs=[batch_enable, lang_state], outputs=generate_btn,
        ).then(
            arm_batch_timer, outputs=batch_timer,
        )

        # Enable/disable (and clear) the reference-video input to track the adapter
        # selection (control adapter -> enabled; None/unset -> greyed out + cleared).
        adapter.change(on_adapter_change, inputs=adapter, outputs=ref_video)

        # NAG: checkbox toggles the shared negative textbox's editability;
        # the method radio ("nag"/"vsf") shows/hides that method's own
        # parameter group.
        nag_enabled.change(on_nag_enable_toggle, inputs=nag_enabled, outputs=negative)
        nag_method.change(on_nag_method_change, inputs=nag_method,
                          outputs=[nag_group, vsf_group])

        # Attaching a .wav to the A2V audio field auto-adjusts
        # Frames to fit its measured duration (non-wav / unreadable / cleared
        # attachments are a no-op). num_frames' OWN .change listeners (Duration
        # readout, comfort guides) fire on this programmatic
        # update too (gradio's .change semantics do not distinguish a
        # user edit from a value set by another event's output), so no extra
        # wiring is needed here to keep those in sync.
        # The loaded base model's scope is the last input: on one that takes
        # A2V on POST /generate (MiniMax H3) the suggestion lands on ITS grid.
        gen_a2v_audio.change(
            a2v_audio_change_handler,
            inputs=[gen_a2v_audio, frame_rate, lang_state, gen_scope_state],
            outputs=[num_frames],
        )

        # ---- Batch A2V events ----
        # Enabling batch mode repurposes the Generate button ("Start a2v batch")
        # and freezes the single-shot audio + Frames inputs (per-wav Frames are
        # auto-computed on scan). switch_language re-stamps generate_btn to its
        # plain label, so a dedicated lang listener below re-applies these while
        # enabled (switch_language's signature and output arity stay as they
        # are; test_gradio_handlers pins the arity).
        def on_batch_enable_toggle(enable, lang):
            if enable:
                return (gr.update(value=L("batch_start", lang)),
                        gr.update(interactive=False),
                        gr.update(interactive=False,
                                  info=L("batch_frames_auto", lang)))
            return (gr.update(value=L("btn_generate", lang)),
                    gr.update(interactive=True),
                    gr.update(interactive=True, info=""))

        batch_enable.change(
            on_batch_enable_toggle, inputs=[batch_enable, lang_state],
            outputs=[generate_btn, gen_a2v_audio, num_frames],
        )

        # Custom output folder textbox visible only in "custom" mode.
        batch_out_mode.change(
            lambda m: gr.update(visible=(m == "custom")),
            inputs=batch_out_mode, outputs=batch_out_dir,
        )

        # The six acceleration controls in effective_acceleration_fields()
        # order; shared by Batch A2V (max-duration readout & Set audios), the
        # Clip Chain stage-2 window labels, and the Generate tab's LTX comfort
        # guide.
        _accel_inputs = [attention_backend, accel_prefetch, accel_keep_resident,
                         accel_fused_dequant, accel_vae,
                         accel_keep_resident_embeddings]

        # Live "max duration" readout tracks resolution / fps / config /
        # loaded base model / engine state / language / acceleration settings
        # via ONE gr.on listener (independent of the Duration / comfort
        # listeners). Its LTX comfort ceiling is left out for a rows-line
        # family (MiniMax H3), as on the Generate tab. The language is read
        # from lang_dd directly so language switches take effect immediately.
        def on_batch_maxdur(width_v, height_v, fps_v, config_v, scope_v, lang,
                            engine_v=None, *accel_values):
            return gr.update(value=batch_maxdur_text(
                width_v, height_v, fps_v, config_v, lang, _family(scope_v),
                engine_state=engine_v,
                accel_values=accel_values or None,
                frames_grid=scope_constraints(scope_v)["num_frames"],
            ))

        gr.on(
            triggers=[width.change, height.change, frame_rate.change,
                      config_state.change, gen_scope_state.change,
                      chain_engine_state.change, lang_dd.change,
                      *(c.change for c in _accel_inputs)],
            fn=on_batch_maxdur,
            inputs=[width, height, frame_rate, config_state, gen_scope_state,
                    lang_dd, chain_engine_state, *_accel_inputs],
            outputs=batch_maxdur_md,
            show_progress="hidden",
        )

        # "Set audios": scan the wav folder, merge over any existing manifest,
        # persist the CSV, and (re)build the table + image dropdown + summary.
        # ``num_frames_v`` is the Generate tab's frame count: it doubles as the
        # batch's Skip ceiling (effective cap = min(num_frames, MAX_FRAMES), the
        # same rule the WebView2 frontend uses), so a row over it is excluded
        # here and comes back on the next Set audios once the value is raised.
        # New rows drop the selection: kept, the image dropdown's own .change
        # (back to Shared below) would overwrite the image of the row there.
        def on_batch_set_audios(wav_dir, img_dir, width_v, height_v, fps_v,
                                num_frames_v, config_v, lang, scope=None,
                                engine_state=None, *accel_values):
            # Locked while a run is in flight: re-scanning would rewrite the CSV
            # the runner owns and desync the displayed rows from its state. Leave
            # the table, rows-state, dropdown, maxdur, summary and selection untouched
            # (bare gr.update() -> the State keeps its current value, see
            # postprocess_data's stateful branch: an update with no "value").
            if get_runner().state != STATE_IDLE:
                gr.Warning(L("batch_msg_running_locked", lang))
                return (gr.update(), gr.update(), gr.update(),
                        gr.update(), gr.update(), gr.update(), gr.update())
            if not wav_dir or not os.path.isdir(str(wav_dir)):
                gr.Warning(L("batch_msg_wav_dir_invalid", lang))
                return (gr.update(value=[]), [],
                        gr.update(choices=[IMAGE_SHARED], value=IMAGE_SHARED),
                        gr.update(), gr.update(value=""),
                        None, gr.update(value=""))
            fps = _resolve_fps(fps_v)
            # ``scope`` (gen_scope_state): on a base model that takes A2V on
            # POST /generate (MiniMax H3) the rows are sized on ITS grid
            # (batch.scan_wav_folder_h3); otherwise the LTX scan as before.
            constraints_v = scope_constraints(scope)
            if takes(constraints_v, "source_audio"):
                scanned = scan_wav_folder_h3(
                    wav_dir, fps, constraints_v["num_frames"],
                    max_frames=num_frames_v)
            else:
                scanned = batch_manifest.scan_wav_folder(
                    wav_dir, fps, frames_for=suggest_frames_for_audio,
                    max_frames=num_frames_v)
            if not scanned:
                gr.Warning(L("batch_msg_no_wav", lang))
            existing = batch_manifest.read_manifest(wav_dir)
            rows, warnings = batch_manifest.merge_rows(existing, scanned)
            res = batch_manifest.write_manifest_atomic(wav_dir, rows)
            if res.locked:
                gr.Warning(L("batch_msg_csv_locked", lang))
            for w in warnings:
                gr.Warning(w)
            # spill (comfortable-limit) advisory — count of over-threshold rows.
            # Same comfort calculation as the Generate tab's LTX guide
            # (_ltx_comfort_frames_for / single_ltx_comfort_frames): matched
            # comfort_budgets row, else nearest-area spill_free_frames; None
            # for a rows-line family (MiniMax H3) or missing table.
            threshold = _ltx_comfort_frames_for(
                width_v, height_v, config_v, _family(scope),
                engine_state=engine_state,
                accel_values=accel_values or None,
                frames_grid=constraints_v["num_frames"],
            )
            spill = batch_manifest.compute_spill_warnings(
                rows, width_v, height_v, threshold)
            if spill:
                gr.Warning(L("batch_warn_spill", lang).format(
                    n=len(spill), res=f"{int(width_v)}x{int(height_v)}",
                    frames=threshold))
            maxdur = batch_maxdur_text(
                width_v, height_v, fps_v, config_v, lang, _family(scope),
                threshold=threshold)
            return (gr.update(value=batch_rows_to_table(rows, lang)), rows,
                    gr.update(choices=batch_image_choices(img_dir),
                              value=IMAGE_SHARED),
                    gr.update(value=maxdur),
                    gr.update(value=batch_summary_text(rows, lang)),
                    None, gr.update(value=""))

        batch_set_btn.click(
            on_batch_set_audios,
            inputs=[batch_wav_dir, batch_img_dir, width, height, frame_rate,
                    num_frames, config_state, lang_state, gen_scope_state,
                    chain_engine_state, *_accel_inputs],
            outputs=[batch_table, batch_rows_state, batch_img_dd,
                     batch_maxdur_md, batch_summary_md,
                     batch_sel_state, batch_row_info_md],
        )

        # Prompt-column (idx 4) inline edits. Any other column is reverted (the
        # table is re-rendered from the canonical rows); edits are refused while
        # a run is in flight.
        def on_batch_prompt_edit(rows, wav_dir, lang, evt: gr.EditData):
            rows = rows or []
            if get_runner().state != STATE_IDLE:
                gr.Warning(L("batch_msg_running_locked", lang))
                return gr.update(value=batch_rows_to_table(rows, lang)), rows
            index = evt.index
            row_i = index[0] if isinstance(index, (list, tuple)) else index
            col_i = index[1] if isinstance(index, (list, tuple)) and len(index) > 1 else None
            if col_i != 4 or row_i is None or row_i >= len(rows):
                return gr.update(value=batch_rows_to_table(rows, lang)), rows
            rows[row_i].prompt = evt.value or ""
            res = batch_manifest.write_manifest_atomic(wav_dir, rows)
            if res.locked:
                gr.Warning(L("batch_msg_csv_locked", lang))
            return gr.update(value=batch_rows_to_table(rows, lang)), rows

        batch_table.edit(
            on_batch_prompt_edit,
            inputs=[batch_rows_state, batch_wav_dir, lang_state],
            outputs=[batch_table, batch_rows_state],
        )

        # Row select -> load the edit panel (image dropdown + info line).
        def on_batch_row_select(rows, lang, evt: gr.SelectData):
            rows = rows or []
            idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
            if idx is None or idx >= len(rows):
                return None, gr.update(), gr.update(value="")
            row = rows[idx]
            return (idx, gr.update(value=row.image or IMAGE_SHARED),
                    gr.update(value=batch_row_info_text(row, lang)))

        batch_table.select(
            on_batch_row_select, inputs=[batch_rows_state, lang_state],
            outputs=[batch_sel_state, batch_img_dd, batch_row_info_md],
        )

        # Per-row image assignment (edit panel dropdown).
        def on_batch_img_change(sel_idx, image_name, rows, wav_dir, lang):
            rows = rows or []
            if sel_idx is None or sel_idx >= len(rows):
                return gr.update(), rows
            new_image = image_name or IMAGE_SHARED
            # No-op when the value did not actually change (this .change also
            # fires when row-select programmatically loads the dropdown), so a
            # mere selection neither rewrites the CSV nor warns during a run.
            if rows[sel_idx].image == new_image:
                return gr.update(), rows
            if get_runner().state != STATE_IDLE:
                gr.Warning(L("batch_msg_running_locked", lang))
                return gr.update(), rows
            rows[sel_idx].image = new_image
            res = batch_manifest.write_manifest_atomic(wav_dir, rows)
            if res.locked:
                gr.Warning(L("batch_msg_csv_locked", lang))
            return gr.update(value=batch_rows_to_table(rows, lang)), rows

        batch_img_dd.change(
            on_batch_img_change,
            inputs=[batch_sel_state, batch_img_dd, batch_rows_state,
                    batch_wav_dir, lang_state],
            outputs=[batch_table, batch_rows_state],
        )

        # Copy the common prompt into the selected row.
        def on_batch_copy_common(sel_idx, common_prompt, rows, wav_dir, lang):
            rows = rows or []
            if get_runner().state != STATE_IDLE:
                gr.Warning(L("batch_msg_running_locked", lang))
                return gr.update(), rows
            if sel_idx is None or sel_idx >= len(rows):
                return gr.update(), rows
            rows[sel_idx].prompt = common_prompt or ""
            res = batch_manifest.write_manifest_atomic(wav_dir, rows)
            if res.locked:
                gr.Warning(L("batch_msg_csv_locked", lang))
            return gr.update(value=batch_rows_to_table(rows, lang)), rows

        batch_copy_common_btn.click(
            on_batch_copy_common,
            inputs=[batch_sel_state, prompt, batch_rows_state, batch_wav_dir,
                    lang_state],
            outputs=[batch_table, batch_rows_state],
        )

        # Re-queue the selected row (stat -> Waiting; output/error untouched).
        # A Skip row is still refused here: this button only flips a stat, and
        # a Skip is a judgment about the row's LENGTH ("over-cap" against the
        # Generate tab's frame count, or a non-wav file), which re-queueing
        # alone cannot change. The way back is to raise Frames (or replace
        # the file) and press "Set audios" again — the rescan clears the Skip
        # (manifest.merge_rows Rule 1) — so the warning says exactly that.
        def on_batch_regen(sel_idx, rows, wav_dir, lang):
            rows = rows or []
            if get_runner().state != STATE_IDLE:
                gr.Warning(L("batch_msg_running_locked", lang))
                return gr.update(), rows
            if sel_idx is None or sel_idx >= len(rows):
                return gr.update(), rows
            if rows[sel_idx].stat == STAT_SKIP:
                raw = rows[sel_idx].skip_reason
                reason = L(_BATCH_SKIP_KEY[raw], lang) if raw in _BATCH_SKIP_KEY \
                    else (raw or "")
                gr.Warning(L("batch_msg_regen_skip", lang).format(reason=reason))
                return gr.update(), rows
            rows[sel_idx].stat = STAT_WAITING
            res = batch_manifest.write_manifest_atomic(wav_dir, rows)
            if res.locked:
                gr.Warning(L("batch_msg_csv_locked", lang))
            return gr.update(value=batch_rows_to_table(rows, lang)), rows

        batch_regen_btn.click(
            on_batch_regen,
            inputs=[batch_sel_state, batch_rows_state, batch_wav_dir, lang_state],
            outputs=[batch_table, batch_rows_state],
        )

        # Stop button: ask the runner to halt (no further rows are submitted; an
        # in-flight row whose job gets cancelled rewinds to Waiting).
        def on_batch_stop(lang):
            get_runner().request_stop()
            gr.Info(L("batch_msg_stopped", lang))

        batch_stop_btn.click(on_batch_stop, inputs=lang_state, outputs=None)

        # Timer tick: mirror the runner's live rows + summary into the table and
        # self-disable once the runner is idle (final state stays displayed).
        # It also drives the Generate button's label back: while the run is in
        # flight the button stays "Batching a2v..."/disabled, and on the tick
        # where the runner has returned to idle it is restored to
        # "Start a2v batch"/enabled (enable + lang come from the inputs). With
        # batch mode off the button is left untouched (bare gr.update()).
        def on_batch_tick(enable, lang):
            runner = get_runner()
            rows = runner.snapshot_rows()
            active = runner.state != STATE_IDLE
            if not enable:
                btn = gr.update()
            elif active:
                btn = gr.update(interactive=False, value=L("batch_running", lang))
            else:
                btn = gr.update(interactive=True, value=L("batch_start", lang))
            return (gr.update(value=batch_rows_to_table(rows, lang)),
                    gr.update(value=batch_summary_text(rows, lang)),
                    rows, gr.update(active=active), btn)

        batch_timer.tick(
            on_batch_tick, inputs=[batch_enable, lang_state],
            outputs=[batch_table, batch_summary_md, batch_rows_state, batch_timer,
                     generate_btn],
        )

        # Language switch for the batch table headers + rendered rows/summary
        # + the selected row's note.
        # Kept as a SEPARATE lang listener (not folded into switch_language)
        # because test_gradio_handlers pins switch_language's output arity to
        # len(registry)+2; this adds no extra registry/extra outputs.
        def on_batch_lang_switch(lang, rows, sel_idx=None):
            rows = rows or []
            selected = sel_idx is not None and sel_idx < len(rows)
            return (gr.update(headers=batch_table_headers(lang),
                              value=batch_rows_to_table(rows, lang)),
                    gr.update(value=batch_summary_text(rows, lang)),
                    gr.update(value=batch_row_info_text(rows[sel_idx], lang)
                              if selected else ""))

        # Re-apply the batch-enabled overrides after switch_language resets the
        # Generate button to its plain label (only while batch mode is on).
        def on_batch_reapply_enable(enable, lang):
            if not enable:
                return gr.update(), gr.update(), gr.update()
            return (gr.update(value=L("batch_start", lang)),
                    gr.update(interactive=False),
                    gr.update(interactive=False, info=L("batch_frames_auto", lang)))

        # ---- Clip Chain events ----
        # Reuse the SAME quality-mode revert + crop-toggle handlers as Generate.
        chain_qmode.change(on_qmode_change, inputs=[chain_qmode, lang_state],
                           outputs=chain_qmode)
        chain_crop_enabled.change(on_crop_toggle, inputs=chain_crop_enabled,
                                  outputs=chain_crop_row)

        # Chain preset: the 24 slot Checkbox values feed enabled_flags (count of
        # enabled slots -> total-timeline warning); all 24 frame Numbers receive
        # the recommended per-clip length. apply_chain_preset takes enabled_flags
        # as ONE list, so a thin wrapper gathers the checkbox values.
        chain_enabled_boxes = [_slot[0] for _slot in chain_clip_slots]
        chain_frame_nums = [_slot[2] for _slot in chain_clip_slots]

        def on_chain_preset_change(name, config, *rest):
            # rest = 24 enabled flags + fps + overlap + lang + stage-2 window.
            enabled_flags = list(rest[:CHAIN_MAX_CLIPS])
            fps, overlap, lang, window = rest[CHAIN_MAX_CLIPS:CHAIN_MAX_CLIPS + 4]
            return apply_chain_preset(
                name, config, enabled_flags=enabled_flags,
                fps=fps, overlap_frames=overlap, lang=lang,
                stage2_window=window,
            )

        def on_chain_window_preset_warning(name, config, *rest):
            # Same inputs as on_chain_preset_change, but only the warning is
            # re-evaluated (the window changed; the fields are left alone).
            enabled_flags = list(rest[:CHAIN_MAX_CLIPS])
            fps, overlap, lang, window = rest[CHAIN_MAX_CLIPS:CHAIN_MAX_CLIPS + 4]
            return compute_chain_preset_warning(
                name, config, enabled_flags=enabled_flags,
                fps=fps, overlap_frames=overlap, lang=lang,
                stage2_window=window,
            )

        # ---- Chain clip-count estimate (live duration readout) ----
        # ONE common handler recomputes chain_duration_md from the enabled slots.
        # It masks the enabled flags by chain_open_count so a hidden-but-checked
        # slot (which the ± handler keeps off anyway) can never inflate the
        # estimate. Wired to every trigger below AND re-run on lang switch so the
        # readout never keeps a stale-language string.
        # The stage-2 window sits BEFORE the variable-length run (the enabled
        # flags + frames are sliced by fixed position after it).
        chain_est_inputs = [chain_open_count, lang_state, chain_fps, chain_overlap,
                            chain_stage2_window,
                            *chain_enabled_boxes, *chain_frame_nums]

        def on_chain_estimate(open_count, lang, fps, overlap, window,
                              *enabled_and_frames):
            enabled = list(enabled_and_frames[:CHAIN_MAX_CLIPS])
            frames = list(enabled_and_frames[CHAIN_MAX_CLIPS:2 * CHAIN_MAX_CLIPS])
            try:
                oc = int(open_count)
            except (TypeError, ValueError):
                oc = CHAIN_MAX_CLIPS
            masked = [bool(e) and (i < oc) for i, e in enumerate(enabled)]
            return gr.update(value=compute_chain_duration_label(
                masked, frames, fps, overlap, lang, stage2_window=window))

        chain_preset_inputs = [chain_preset, config_state, *chain_enabled_boxes,
                               chain_fps, chain_overlap, lang_state,
                               chain_stage2_window]
        chain_preset.change(
            on_chain_preset_change,
            inputs=chain_preset_inputs,
            outputs=[chain_width, chain_height, chain_crop_enabled,
                     chain_crop_w, chain_crop_h, chain_crop_row,
                     *chain_frame_nums, chain_preset_warning],
        ).then(
            # Preset rewrites every frame Number; this .then is the only refresh
            # of the estimate after it (the Numbers' wiring follows user edits).
            on_chain_estimate, inputs=chain_est_inputs, outputs=chain_duration_md,
        )

        # Every enabled/frames/fps/overlap/window edit refreshes the estimate
        # live. The Use boxes and frames follow the user's edits only (.input):
        # the preset and the ± buttons write them too, and refresh the estimate
        # themselves, once instead of once per control. always_last: with
        # .input's default ("once"), an edit made during a run is dropped, and
        # fast typing leaves the estimate on an earlier value.
        for _event in (*(_ctrl.input for _ctrl in (*chain_enabled_boxes, *chain_frame_nums)),
                       chain_fps.change, chain_overlap.change, chain_stage2_window.change):
            _event(on_chain_estimate, inputs=chain_est_inputs, outputs=chain_duration_md,
                   trigger_mode="always_last")
        # A window change also re-evaluates the preset's chain-total warning
        # (the layout geometry depends on the window).
        chain_stage2_window.change(
            on_chain_window_preset_warning, inputs=chain_preset_inputs,
            outputs=chain_preset_warning,
        )

        # ---- Clip Chain ± buttons (grow/shrink the visible clip count) ----
        # chain_extra_* cover slots 2..24 (slot 1 is always visible); the ±
        # handler returns, atomically: the new open count, the 23 group
        # visibility updates, the 23 Use-box updates (forced ON for slots newly
        # revealed by "＋" — owner request —, forced OFF when hidden, no-op for
        # slots that merely stay visible so a hand-unchecked box is respected),
        # the −/＋ buttons' grey-out flags, the "n/max" counter text and the
        # refreshed estimate.
        chain_extra_use = chain_enabled_boxes[1:]

        def _make_chain_step(delta):
            def handler(count, lang, fps, overlap, window, *enabled_and_frames):
                enabled = list(enabled_and_frames[:CHAIN_MAX_CLIPS])
                frames = list(enabled_and_frames[CHAIN_MAX_CLIPS:2 * CHAIN_MAX_CLIPS])
                new_count, states, minus_on, plus_on, counter = slot_step_state(
                    count, delta, CHAIN_MIN_OPEN, CHAIN_MAX_CLIPS, enable_new=True)
                group_updates = [gr.update(visible=vis) for vis, _use in states]
                use_updates = [gr.update() if use is None else gr.update(value=use)
                               for _vis, use in states]
                # Estimate reflects the POST-step state: slot 1 always in; slot i
                # (2..24) counts with its post-update Use value (a hidden slot's
                # use is False, a newly-revealed one's is True).
                masked = [bool(enabled[0])]
                for idx, (vis, use) in enumerate(states):
                    eff = enabled[idx + 1] if use is None else use
                    masked.append(bool(eff) and vis)
                est = gr.update(value=compute_chain_duration_label(
                    masked, frames, fps, overlap, lang, stage2_window=window))
                return (new_count, *group_updates, *use_updates,
                        gr.update(interactive=minus_on),
                        gr.update(interactive=plus_on),
                        gr.update(value=counter), est)
            return handler

        _chain_step_inputs = [chain_open_count, lang_state, chain_fps, chain_overlap,
                              chain_stage2_window,
                              *chain_enabled_boxes, *chain_frame_nums]
        _chain_step_outputs = [chain_open_count, *chain_extra_groups,
                               *chain_extra_use, chain_minus_btn, chain_plus_btn,
                               chain_counter_md, chain_duration_md]
        chain_plus_btn.click(_make_chain_step(+1), inputs=_chain_step_inputs,
                             outputs=_chain_step_outputs)
        chain_minus_btn.click(_make_chain_step(-1), inputs=_chain_step_inputs,
                              outputs=_chain_step_outputs)

        # ---- Keyframe ± buttons (grow/shrink the visible keyframe rows) ----
        # slot_step_state (pure, presets.py, shared with the Clip Chain) carries
        # the whole semantic transition: row visibility + Use-off for hidden rows
        # (NO auto-enable — owner asked for that on the Clip Chain only), the
        # −/＋ buttons' grey-out-at-floor/-ceiling flags, and the "n/KF_MAX_SLOTS" counter
        # text. Everything is returned in ONE handler so the update is atomic.
        kf_extra_use = [_slot[0] for _slot in kf_slots[1:]]

        def _make_kf_step(delta):
            def handler(count):
                new_count, states, minus_on, plus_on, counter = slot_step_state(
                    count, delta, KF_MIN_OPEN, KF_MAX_SLOTS)
                # Only the row that changes: see chain_keyframes.wire_chain_keyframes.
                row_updates = [gr.update(visible=vis) if vis != (i <= count) else gr.update()
                               for i, (vis, _use) in enumerate(states, start=2)]
                use_updates = [gr.update() if use is None else gr.update(value=use)
                               for _vis, use in states]
                return (new_count, *row_updates, *use_updates,
                        gr.update(interactive=minus_on),
                        gr.update(interactive=plus_on), gr.update(value=counter))
            return handler

        _kf_step_outputs = [kf_open_count, *kf_extra_rows, *kf_extra_use,
                            kf_minus_btn, kf_plus_btn, kf_counter_md]
        kf_plus_btn.click(_make_kf_step(+1), inputs=kf_open_count,
                          outputs=_kf_step_outputs)
        kf_minus_btn.click(_make_kf_step(-1), inputs=kf_open_count,
                           outputs=_kf_step_outputs)

        # ---- Clip Chain keyframe images: the ± buttons ----
        wire_chain_keyframes(chain_keyframe_controls)

        chain_clip_inputs: list[object] = []
        for _slot in chain_clip_slots:
            chain_clip_inputs.extend(_slot)

        # Acceleration: the attention selector, the block-swap prefetch
        # checkbox, the keep-resident checkbox, the fused-dequant checkbox, the
        # VAE radio (PrunaVAED, VERIFICATION_LOG §52) AND the
        # keep-resident-embeddings checkbox are
        # APPENDED near the end of the chain inputs list below, in that
        # order (attention_backend, accel_prefetch, accel_keep_resident,
        # accel_fused_dequant, accel_vae, accel_keep_resident_embeddings),
        # followed by the Output embed-mp4-metadata checkbox, the
        # chain-only stage-2 window dropdown, the MiniMax H3 Spark-H3 toggle
        # and its two sliders, the Settings row "Text encoder conditioning
        # cache" (every family takes it; the key rides only when it is on)
        # and the three Dynamic Prompts checkboxes (every family; the
        # keys ride only while the switch is on).
        # generate_chain keeps
        # ``src_audio`` as its last POSITIONAL parameter (not wired
        # positionally from this tab, and relied on positionally by
        # tests/test_gradio_v2v_a2v.py's _chain_args), so these trailing values
        # cannot be delivered positionally -- this thin wrapper peels them off
        # and forwards them as KEYWORDS, the same discipline the Generate tab's
        # dispatch() uses.
        # NOTE: every negative index below is tied to the LENGTH of that
        # trailing block. Appending one more Acceleration input means shifting
        # ALL of them (and the ``args[:-N]`` slice) by one -- a silent
        # mis-wiring otherwise. tests/test_gradio_ui.py locks the order.
        # AFTER that block come the tab's end source, reference video and
        # long-A2V audio controls (chain_extra_controls, in
        # CHAIN_EXTRA_DEFAULTS' order), then its keyframe images' rows: both
        # are taken off the end first -- the rows read into one list
        # (``keyframes``), the controls by name into ONE dict (``extras``) --
        # so the indices above keep their meaning on what remains.
        chain_extra_inputs = [chain_extra_controls[name] for name in CHAIN_EXTRA_DEFAULTS]
        chain_keyframe_inputs = chain_keyframe_controls.inputs()

        def chain_dispatch(*args):
            n_keyframe = len(chain_keyframe_inputs)
            keyframes = read_chain_keyframes(args[-n_keyframe:], CKF_FIELDS_LTX)
            args = args[:-n_keyframe]
            n_extra = len(CHAIN_EXTRA_DEFAULTS)
            extras = dict(zip(CHAIN_EXTRA_DEFAULTS, args[-n_extra:]))
            args = args[:-n_extra]
            yield from chain_generate(*args[:-15],
                                      attention_backend=args[-15],
                                      block_swap_prefetch=args[-14],
                                      keep_resident=args[-13],
                                      fused_gguf_dequant_kernel=args[-12],
                                      vae_mode=args[-11],
                                      keep_resident_embeddings=args[-10],
                                      embed_mp4_metadata=args[-9],
                                      stage2_window=args[-8],
                                      spark_h3=bool(args[-7]),
                                      spark_h3_ratio_percent=args[-6],
                                      spark_h3_full_steps=args[-5],
                                      keep_text_conditioning=bool(args[-4]),
                                      dynamic_prompts_enabled=bool(args[-3]),
                                      dynamic_prompts_link_seed=bool(args[-2]),
                                      dynamic_prompts_write_template=bool(args[-1]),
                                      extras=extras, keyframes=keyframes)

        chain_generate_btn.click(
            on_generate_btn_start, inputs=lang_state, outputs=chain_generate_btn,
        ).then(
            chain_dispatch,
            # Positional-order contract with make_chain_handler.generate_chain
            # (handlers.py): this list stops at ``chunked_upsample`` -- the
            # function's remaining trailing params (nag_enabled, nag_scale,
            # nag_tau, nag_alpha, neg_method, vsf_scale, src_audio)
            # are appended right after it in inputs=[...] below, matching the
            # signature's declared order exactly (chunked_upsample -> nag x4
            # -> neg_method/vsf_scale -> src_audio). ``src_audio``
            # itself is left off here and keeps its None default: the tab's
            # audio field rides in the trailing ``extras`` block instead.
            # The Acceleration attention selector, the block-swap prefetch
            # checkbox, the keep-resident checkbox, the fused-dequant checkbox,
            # the VAE radio (PrunaVAED, VERIFICATION_LOG §52) AND the
            # keep-resident-embeddings checkbox, then the Output
            # embed-mp4-metadata checkbox, then the stage-2 window
            # dropdown, then the Spark-H3 toggle and its two sliders, then the
            # "Text encoder conditioning cache" checkbox, then the three
            # Dynamic Prompts checkboxes, are APPENDED (in that order) and
            # reach the handler as keywords via chain_dispatch above; the
            # tab's extras block and its keyframe images' rows close the list.
            inputs=[prompt, negative, chain_width, chain_height,
                    chain_crop_enabled, chain_crop_w, chain_crop_h, chain_fps, chain_seed,
                    chain_overlap, chain_overlap_strength,
                    *chain_clip_inputs, config_state,
                    lang_state, poll_interval, poll_timeout,
                    chain_mode, v2v_video, v2v_context, chain_chunked_upsample,
                    nag_enabled, nag_scale, nag_tau, nag_alpha,
                    nag_method, vsf_scale, attention_backend, accel_prefetch,
                    accel_keep_resident, accel_fused_dequant, accel_vae,
                    accel_keep_resident_embeddings, output_embed_mp4_metadata,
                    chain_stage2_window,
                    accel_spark_h3, accel_spark_h3_ratio,
                    accel_spark_h3_full_steps,
                    accel_keep_text_conditioning,
                    dp_enabled, dp_link_seed, dp_write_template,
                    *chain_extra_inputs, *chain_keyframe_inputs],
            outputs=[chain_progress, chain_job, chain_video],
        ).then(
            make_generate_btn_restore("btn_concat"),
            inputs=lang_state, outputs=chain_generate_btn,
        )

        # MP4 Info tab: a new / cleared file re-reads the comment tag
        # (a cleared File passes None, which the handler turns into "").
        mp4info_file.change(
            mp4_info, inputs=[mp4info_file, lang_state], outputs=mp4info_text,
        )

        # ---- V2V / A2V mode switching ----
        # The V2V panel + join panel are visible in v2v mode only, the A2V panel
        # in a2v mode only.
        def on_chain_mode_change(mode):
            is_v2v = mode == "v2v"
            return (gr.update(visible=is_v2v), gr.update(visible=is_v2v),
                    gr.update(visible=mode == "a2v"))

        chain_mode.change(on_chain_mode_change, inputs=chain_mode,
                          outputs=[v2v_group, v2v_join_panel, chain_a2v_group])

        # ---- Clip Chain reference video (IC-LoRA) ----
        # The Generate tab's rules: the video input is greyed out and cleared
        # unless a real adapter is chosen, and the adapter choices are rebuilt
        # whenever /config is read (page load, refresh, retry all land in
        # config_state; on_page_load's return arity is pinned, hence this
        # listener) and on a language switch (switch_language).
        chain_ref_adapter.change(on_adapter_change, inputs=chain_ref_adapter,
                                 outputs=chain_ref_video)

        def on_chain_adapter_choices(cfg, lang):
            return gr.update(choices=build_adapter_choices(cfg, lang))

        config_state.change(on_chain_adapter_choices, inputs=[config_state, lang_state],
                            outputs=chain_ref_adapter, show_progress="hidden")

        # ---- V2V join ("Create joined version") ----
        # Hangs off the finished chain job id shown in chain_job; the checkbox
        # is the two-way "create the smoothed joined version / don't" switch
        # (the GUI only ever requests the server's default smoothed join).
        v2v_join_btn.click(
            chain_join,
            inputs=[chain_job, v2v_join_chk, v2v_crossfade, lang_state],
            outputs=[v2v_join_msg, chain_joined_video],
        )

        # ---- Clip Chain (MiniMax H3) ----
        # The controls outside the tab its wiring reads (gradio_ui/generation_shared.py).
        generation_shared = GenerationShared(
            api=api, prompt=prompt,
            nag=(negative, nag_enabled, nag_scale, nag_tau, nag_alpha, nag_method,
                 vsf_scale),
            config_state=config_state, gen_scope_state=gen_scope_state,
            gen_weights_state=gen_weights_state, lang_state=lang_state,
            lang_dd=lang_dd, poll_interval=poll_interval, poll_timeout=poll_timeout,
            fast_vae=accel_pi_h3,
            settings=(attention_backend, accel_prefetch, accel_keep_resident,
                      accel_fused_dequant, accel_vae, accel_keep_resident_embeddings,
                      output_embed_mp4_metadata, accel_vram16, accel_pi_h3,
                      accel_spark_h3, accel_spark_h3_ratio, accel_spark_h3_full_steps,
                      accel_keep_reference_latents, accel_keep_text_conditioning,
                      accel_te_combined_read,
                      dp_enabled, dp_link_seed, dp_write_template),
            on_generate_btn_start=on_generate_btn_start,
            make_generate_btn_restore=make_generate_btn_restore,
        )
        wire_h3_chain(h3_chain_controls, generation_shared)
        # ---- Batch Chained (MiniMax H3), inside the H3 chain tab ----
        wire_h3_batch_chain(h3_chain_controls, generation_shared)
        # ---- Edit (MiniMax H3) ----
        wire_h3_edit(h3_edit_controls, generation_shared)
        # ---- Edit (LTX): the same shared controls, and the Clip Chain tab's
        # engine State for Retake's Stage-2 labels ----
        wire_ltx_edit(ltx_edit_controls, generation_shared, chain_engine_state)
        # ---- Batch i2v (Generate tab): the same shared controls, the
        # Generate tab's values by name and its keyframe slots ----
        wire_ltx_batch_i2v(
            batch_i2v_controls, generation_shared,
            generate={"width": width, "height": height, "crop_enabled": crop_enabled,
                      "crop_w": crop_w, "crop_h": crop_h, "num_frames": num_frames,
                      "frame_rate": frame_rate, "seed": seed, "steps": steps,
                      "shift_video": shift_video, "shift_audio": shift_audio,
                      "adapter": adapter, "adapter_strength": adapter_strength,
                      "control_adherence": control_adherence,
                      "reference_strength": reference_strength_slider,
                      "ref_video": ref_video},
            keyframes=kf_inputs)
        # ---- Batch i2v-long (Clip Chain tab): the same shared controls, the
        # tab's values by name, its clip slots and its end source / reference
        # video / long-A2V controls ----
        wire_ltx_batch_i2v_long(
            batch_i2v_long_controls, generation_shared,
            chain={"width": chain_width, "height": chain_height,
                   "crop_enabled": chain_crop_enabled, "crop_w": chain_crop_w,
                   "crop_h": chain_crop_h, "frame_rate": chain_fps, "seed": chain_seed,
                   "overlap_frames": chain_overlap,
                   "overlap_strength": chain_overlap_strength, "mode": chain_mode,
                   "src_video": v2v_video, "context_frames": v2v_context,
                   "chunked_upsample": chain_chunked_upsample,
                   "stage2_window": chain_stage2_window},
            slots=chain_clip_inputs, extras=chain_extra_controls)

        # ---- Jobs tab events ----
        def on_jobs_refresh(lang):
            try:
                jobs = api.list_jobs()
            except Exception as exc:
                gr.Warning(L("msg_jobs_refresh_failed", lang).format(err=exc))
                return gr.update(), []
            ids = [j.get("job_id", "") for j in jobs if isinstance(j, dict)]
            return gr.update(value=build_jobs_rows(jobs, lang)), ids

        def on_job_select(job_ids, lang, evt: gr.SelectData):
            # Dataframe.select gives evt.index == (row, col); resolve the row to a
            # job id via the parallel jobs_ids_state captured on the last refresh.
            idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
            if not job_ids or idx is None or idx >= len(job_ids):
                return (gr.update(), None, gr.update(value=None),
                        gr.update(value="", visible=False))
            job_id = job_ids[idx]
            try:
                job = api.get_job(job_id)
            except Exception as exc:
                gr.Warning(L("msg_job_select_failed", lang).format(err=exc))
                return (gr.update(), job_id, gr.update(value=None),
                        gr.update(value="", visible=False))
            status = job.get("status")
            video = None
            if status == "completed":
                try:
                    video = api.fetch_video(job_id)
                except Exception:
                    video = None
            if status == "failed":
                err_update = gr.update(value=format_job_error(job.get("error"), lang),
                                       visible=True)
            else:
                err_update = gr.update(value="", visible=False)
            return gr.update(value=job), job_id, gr.update(value=video), err_update

        def on_job_action(job_id, lang):
            if not job_id:
                return L("msg_no_job_selected", lang)
            try:
                resp = api.delete_job(job_id)
            except Exception as exc:
                return L("msg_job_action_failed", lang).format(err=exc)
            if resp.get("cancel_requested"):
                return L("msg_job_cancel_requested", lang).format(job_id=job_id)
            if resp.get("deleted"):
                return L("msg_job_deleted", lang).format(job_id=job_id)
            return str(resp)

        jobs_refresh_btn.click(on_jobs_refresh, inputs=lang_state,
                               outputs=[jobs_table, jobs_ids_state])
        jobs_table.select(on_job_select, inputs=[jobs_ids_state, lang_state],
                          outputs=[job_detail_json, selected_job_state,
                                   job_video, job_error_box])
        job_action_btn.click(on_job_action, inputs=[selected_job_state, lang_state],
                             outputs=job_action_msg)

        # ---- Settings: danger zone ----
        def on_danger_toggle(enabled):
            upd = gr.update(interactive=bool(enabled))
            return upd, upd

        danger_chk.change(on_danger_toggle, inputs=danger_chk,
                          outputs=[unload_confirm_btn, purge_btn])
        unload_confirm_btn.click(unload_model, inputs=lang_state, outputs=status_box)
        purge_btn.click(lambda lang: delete_finished_jobs(api, lang),
                        inputs=lang_state, outputs=purge_msg)

        # ---- Settings: language switch (the big one) ----
        # Iterate the label registry and return one gr.update per registered
        # component. Components with language-dependent CHOICES (quality radios,
        # theme dropdown, adapter dropdown) fold a ``choices`` rebuild into the
        # SAME update (values unchanged) so they never appear twice in outputs.
        # Two components carry language-dependent Dataframe HEADERS (jobs /
        # comfort table) and are not label-registered, so they are appended as
        # explicit extras.
        lang_switch_extras = [jobs_table, spill_table]
        # The Generate tab's Numbers whose label follows gen_scope_state.
        _scope_labelled = {id(width): "width", id(height): "height",
                           id(num_frames): "frames"}
        # The H3 chain tab's frame-count radios, whose choices are the loaded
        # base model's (LTX serves none: the choices stay as they are).
        _h3_frame_radios = {
            id(h3_chain_controls.fields["overlap_pixel_frames"]): overlap_spec,
            id(h3_chain_controls.fields["context_frames"]): context_spec}
        lang_switch_outputs = [c for c, _k, _a in registry] + lang_switch_extras

        def switch_language(lang, config, scope=None):
            qmode_choices = [(L("qmode_fast", lang), "distilled"),
                             (L("qmode_hq", lang), "two_stage_hq")]
            theme_choices = [(L("opt_dark", lang), "dark"),
                             (L("opt_light", lang), "light")]
            mode_choices = [(L("v2v_mode_none", lang), "none"),
                            (L("v2v_mode_v2v", lang), "v2v"),
                            (L("v2v_mode_a2v", lang), "a2v")]
            batch_mode_choices = [(L("batch_mode_add", lang), "add"),
                                  (L("batch_mode_replace", lang), "replace")]
            batch_out_choices = [(L("batch_out_auto", lang), "auto"),
                                 (L("batch_out_custom", lang), "custom")]
            nag_method_choices = [(L("nag_method_nag", lang), "nag"),
                                  (L("nag_method_vsf", lang), "vsf")]
            adapter_choices = build_adapter_choices(config, lang)
            updates = []
            for component, key, attr in registry:
                text = L(key, lang)
                # LABELS holds a heading without the "### " it is built with.
                if isinstance(component, gr.Markdown) and component.value.startswith("### "):
                    text = f"### {text}"
                kwargs = {attr: text}
                if component is qmode or component is chain_qmode:
                    kwargs["choices"] = qmode_choices
                elif component is theme_dd:
                    kwargs["choices"] = theme_choices
                elif component is chain_mode:
                    kwargs["choices"] = mode_choices
                elif component is adapter or component is chain_ref_adapter:
                    kwargs["choices"] = adapter_choices
                elif component is batch_add_replace:
                    kwargs["choices"] = batch_mode_choices
                elif component is batch_out_mode:
                    kwargs["choices"] = batch_out_choices
                elif component is nag_method:
                    kwargs["choices"] = nag_method_choices
                elif id(component) in _h3_frame_radios:
                    cons = scope_constraints(scope)
                    spec = _h3_frame_radios[id(component)](cons)
                    if spec is not None:
                        kwargs["choices"] = frame_choices(spec, cons, lang)
                elif id(component) in _scope_labelled and attr == "label":
                    # Width / height / frames labels carry the loaded base
                    # model's grid (LTX: the static lbl_* strings).
                    kwargs[attr] = field_labels(scope_constraints(scope),
                                                lang)[_scope_labelled[id(component)]]
                updates.append(gr.update(**kwargs))
            updates.append(gr.update(headers=jobs_table_headers(lang)))
            updates.append(gr.update(headers=spill_table_headers(lang)))
            return updates

        lang_dd.change(
            switch_language, inputs=[lang_dd, config_state, gen_scope_state],
            outputs=lang_switch_outputs,
        ).then(
            # Re-apply the batch overrides AFTER switch_language resets the
            # Generate button to its plain label (no-op unless batch is on).
            on_batch_reapply_enable, inputs=[batch_enable, lang_dd],
            outputs=[generate_btn, gen_a2v_audio, num_frames],
        )
        lang_dd.change(lambda v: v, inputs=lang_dd, outputs=lang_state)
        # Batch table headers + rendered rows/summary + row note localize too.
        lang_dd.change(on_batch_lang_switch,
                       inputs=[lang_dd, batch_rows_state, batch_sel_state],
                       outputs=[batch_table, batch_summary_md, batch_row_info_md])
        # chain_duration_md is dynamic (not label-registered), so re-format it on
        # language switch; otherwise the old-language estimate string lingers.
        lang_dd.change(on_chain_estimate, inputs=chain_est_inputs,
                       outputs=chain_duration_md)

        # show_progress="hidden": startup background config fetches must not
        # spawn per-component status trackers -- with several simultaneous
        # demo.load events, Gradio 6.19's client can leave a tracker pending
        # forever, and its pointer-events:auto overlay steals clicks from
        # components in collapsed accordions / inactive tabs.
        demo.load(on_page_load, inputs=[config_state, lang_state, gen_scope_state],
                  outputs=[status_box, config_state, preset, adapter,
                           server_config_json, spill_table, config_retry_timer],
                  show_progress="hidden")

        # ---- Client-side HTML ``min`` attributes (bug fix) ----
        # The width/height/frames Numbers carry NO server-side ``minimum`` (an
        # in-progress sub-minimum keystroke -- e.g. "8" while typing "80" -- would
        # otherwise raise "Value 8 is less than minimum value 64" inside Gradio's
        # Number preprocess on every live duration/comfort .change listener, which
        # surfaced as the reported queue/join errors). The ``min`` attribute is
        # still wanted on the rendered <input> purely as the browser's arrow-key /
        # spinner step-snap BASE (width/height -> 64n; frames -> 8n+1, i.e. base
        # 9), so re-apply it CLIENT-SIDE on page load, keyed off each Number's
        # elem_id. This is a fn=None load event whose ONLY effect is the js (the
        # same pattern as theme_dd.change's js= toggle) -- no server round-trip,
        # no outputs, so it cannot re-introduce the preprocess bound check.
        _frame_min_ids = "['gen_num_frames', " + ", ".join(
            f"'chain_c{_i}_frames'" for _i in range(1, CHAIN_MAX_CLIPS + 1)) + "]"
        _min_attr_js = """() => {
            const setMin = (id, v) => {
                const el = document.getElementById(id);
                if (!el) return;
                const inp = el.querySelector('input');
                if (inp) inp.setAttribute('min', v);
            };
            ['gen_width', 'gen_height', 'chain_width', 'chain_height']
                .forEach((id) => setMin(id, '64'));
            __FRAME_IDS__
                .forEach((id) => setMin(id, '9'));
        }""".replace("__FRAME_IDS__", _frame_min_ids)
        demo.load(None, js=_min_attr_js)

        # ---- Settings: model management (INDEPENDENT listeners) ----
        # Parent ruling: the Models section does not ride on the shared
        # on_page_load / on_refresh_config closures above — it registers its
        # own page-load hook (gr.Blocks allows several) and its own Refresh
        # button.
        model_dds = [model_dd_transformer, model_dd_text_encoder,
                     model_dd_video_vae, model_dd_audio]
        # The base dropdown is the FIRST output of refresh_model_dropdowns; the
        # four category dropdowns follow in MODEL_CATEGORIES order.
        model_all_dds = [model_base_dd, *model_dds]
        # ...and after them, the controls the active base model's
        # ``unsupported_features`` can close. Gradio lists outputs component by
        # component, so gating a control needs its component here as well as
        # its row in gradio_ui/feature_scope.py -- hence a REGISTRY keyed by
        # control id, with the output list derived from GATED_CONTROLS: a
        # control named in the table with no component registered here raises
        # a KeyError while the UI is being built, instead of quietly dropping
        # out of the refresh. ONE constant then feeds all three wirings of
        # refresh_model_dropdowns (the Refresh button, the page load and the
        # post-Load re-pull) plus its own error path.
        _gated_components = {
            "accel_vae": accel_vae,
            "accel_keep_resident_embeddings": accel_keep_resident_embeddings,
            "accel_vram16": accel_vram16,
            "accel_pi_h3": accel_pi_h3,
            "accel_spark_h3": accel_spark_h3,
            "accel_spark_h3_ratio": accel_spark_h3_ratio,
            "accel_spark_h3_full_steps": accel_spark_h3_full_steps,
            "accel_fused_dequant": accel_fused_dequant,
            # Each keyframe slot's strength slider, as kf_strength_<slot>.
            **{f"kf_strength_{slot_n}": slot[3]
               for slot_n, slot in enumerate(kf_slots, start=1)},
            # The reference-video (IC-LoRA) accordion and its adapter dropdown.
            "gen_iclora_accordion": iclora_accordion,
            "gen_iclora_adapter": adapter,
            # The shared Negative Prompt accordion's NAG / VSF method radio.
            "nag_method": nag_method,
            "accel_keep_reference_latents": accel_keep_reference_latents,
            "accel_te_combined_read": accel_te_combined_read,
            # The LTX Edit tab's Alpha Gen area (gradio_ui/ltx_edit_ui.py).
            "ltx_alpha_accordion": ltx_edit_controls.alpha.accordion,
        }
        # chain_engine_state sits between the category dropdowns and
        # the gated controls, so the gated updates stay the TAIL.
        # gen_scope_state (the loaded base model's constraints for the
        # Generate tab) follows it, likewise ahead of the gated tail, and
        # after it gen_weights_state (the loaded transformer's weight kind,
        # read from the SAME /models body: a weight swap within one base model
        # changes only this one, so every refresh -- the Refresh button, the
        # page load and the post-Load re-pull -- writes it).
        model_refresh_outputs = [
            *model_all_dds,
            chain_engine_state,
            gen_scope_state,
            gen_weights_state,
            *(_gated_components[control] for control in GATED_CONTROLS),
        ]

        def _base_model_update(models_json):
            """gr.update for the base-model dropdown: its choices plus the
            active base pre-selected. A server that sends no ``base_models``
            leaves the dropdown exactly as it is (bare update)."""
            choices = build_base_model_choices(models_json)
            if not choices:
                return gr.update()
            ids = [value for _label, value in choices]
            active = active_base_model(models_json)
            return gr.update(choices=choices,
                             value=active if active in ids else ids[0])

        def _fetch_status():
            """The ONE ``GET /status`` of a model refresh, shared by the Clip
            Chain engine State and the Fast VAE radio; ``None`` when the fetch
            fails or the body is not a dict (= unknown)."""
            try:
                status_json = api.get_status()
            except Exception:
                return None
            return status_json if isinstance(status_json, dict) else None

        def _chain_engine_state(models_json, status_json):
            """The Clip Chain tab's engine State: the ACTIVE base
            model's engine family + display name + transformer weight class
            from /models, plus sage /
            prefetch availability from /status (``None`` = unknown, e.g. the
            status fetch failed — counted as available, like the WebUI)."""
            family, label = engine_info_from_models(models_json)
            sage, prefetch = status_availability(status_json)
            return {"engine_family": family, "engine_label": label,
                    "weight_class": weight_class_from_models(models_json),
                    "sage_available": sage, "prefetch_available": prefetch}

        def _fast_vae_shown_update(status_json, fast_vae):
            """The shown Fast VAE radio's update: the choices without the
            pi-H3 versions /status reports as not installed (all of them when
            the status or its ``pi_h3`` block cannot be read), and -- only
            when the CURRENT value ``fast_vae`` is one of the dropped ones --
            the value back to "off" (Gradio refuses a value outside the
            choices). Otherwise no value is written. ``None`` (no value
            handed in) writes none either."""
            choices = fast_vae_choices(pi_h3_availability(status_json))
            if fast_vae is not None and fast_vae not in {v for _l, v in choices}:
                return gr.update(visible=True, choices=choices, value=PI_H3_OFF)
            return gr.update(visible=True, choices=choices)

        def refresh_model_dropdowns(lang, fast_vae=None, *, warn: bool = True):
            """Every /models-pulling event (the Refresh button, the page load
            and the post-Load re-pull). ``fast_vae`` is the Fast VAE radio's
            current value (an input of all three wirings), needed to put it
            back to "off" when its pi-H3 version drops out of the choices."""
            models_json, err = fetch_models_safe(api, lang)
            if err is not None:
                # Silent on page load (a dead server already warns via the
                # /config path); the explicit Refresh button does warn.
                if warn:
                    gr.Warning(err)
                return tuple(gr.update() for _ in model_refresh_outputs)
            # The top-level ``categories`` block always describes the
            # ACTIVE base model, so the four category dropdowns read it
            # verbatim (no base_model argument) — a refresh always shows what
            # the pipeline is actually on.
            #
            # Feature scope: the LOADED base model's unsupported_features hide
            # the controls that would 422 or be ignored on it.
            # Hiding alone is not enough — an invisible Gradio component
            # still sends its value — so a hidden control is reset to the
            # server default at the same time.
            hidden = hidden_controls(active_unsupported_features(models_json))
            status_json = _fetch_status()

            def gated_update(control):
                if control in hidden:
                    # A block without a value (RESET_VALUES None) is only
                    # hidden (feature_scope.py).
                    if RESET_VALUES[control] is None:
                        return gr.update(visible=False)
                    return gr.update(visible=False, value=RESET_VALUES[control])
                if control == "accel_pi_h3":
                    return _fast_vae_shown_update(status_json, fast_vae)
                return gr.update(visible=True)

            return (_base_model_update(models_json),) + tuple(
                gr.update(choices=build_model_choices(models_json, cat, lang),
                          value=model_active_value(models_json, cat))
                for cat in MODEL_CATEGORIES
            ) + (_chain_engine_state(models_json, status_json),
                 active_scope(models_json),
                 weights_from_models(models_json)) + tuple(
                gated_update(control) for control in GATED_CONTROLS
            )

        def refresh_model_dropdowns_quiet(lang, fast_vae=None):
            """refresh_model_dropdowns without the failure toast: the page
            load and the post-Load re-pull."""
            return refresh_model_dropdowns(lang, fast_vae, warn=False)

        # The Fast VAE radio is an input of all three wirings (its current
        # value decides whether a filtered refresh puts it back to "off").
        model_refresh_btn.click(refresh_model_dropdowns,
                                inputs=[lang_state, accel_pi_h3],
                                outputs=model_refresh_outputs)

        # ---- Clip Chain stage-2 window labels ----
        # The labels depend on the language, the served limits, the loaded
        # engine (chain_engine_state, refilled by every refresh_model_dropdowns
        # run — the Refresh button, page load and the post-Load re-pull) and
        # the six acceleration values (_accel_inputs, defined above), so each
        # of those re-runs this one pure rebuild (the values are window names
        # and never change, so the selection is kept).
        def relabel_stage2_window(lang, config, engine_state, *accel_values):
            return gr.update(choices=stage2_window_choices_for(
                lang, config, engine_state, *accel_values))

        # ONE listener for every trigger. The language is read from lang_dd
        # itself (lang_state is only synced by lang_dd's own .change listener,
        # which may not have run yet on a language switch; lang_dd always
        # holds the current language).
        gr.on(
            triggers=[config_state.change, chain_engine_state.change,
                      *(c.change for c in _accel_inputs), lang_dd.change],
            fn=relabel_stage2_window,
            inputs=[lang_dd, config_state, chain_engine_state, *_accel_inputs],
            outputs=chain_stage2_window, show_progress="hidden",
        )

        # ---- The Generate tab's comfort guide on LTX ----
        # The operation panel's Duration marker as one line under the Generate
        # button (comfort.single_ltx_comfort_frames): the row of the loaded
        # family's served table for the six acceleration values and the
        # transformer's weight class (chain_engine_state, with the sage /
        # prefetch availability), else the spill_free_frames table. Hidden on
        # a family the LTX tables do not apply to (MiniMax H3 has
        # on_gen_comfort). The language is read from lang_dd (see above).
        def on_gen_ltx_comfort(w, h, nf, cfg_v, scope_v, engine_v, lang, *accel_values):
            frames = _ltx_comfort_frames_for(
                w, h, cfg_v, _family(scope_v) or "",
                engine_state=engine_v,
                accel_values=accel_values or None,
                frames_grid=scope_constraints(scope_v)["num_frames"],
            )
            if frames is None:
                return gr.update(value="", visible=False)
            return gr.update(value=single_comfort_text(frames, nf, lang,
                                                       over_key="ltx_comfort_over"),
                             visible=True)

        gr.on(
            triggers=[width.change, height.change, num_frames.change,
                      config_state.change, gen_scope_state.change,
                      chain_engine_state.change, lang_dd.change,
                      *(c.change for c in _accel_inputs)],
            fn=on_gen_ltx_comfort,
            inputs=[width, height, num_frames, config_state, gen_scope_state,
                    chain_engine_state, lang_dd, *_accel_inputs],
            outputs=gen_ltx_comfort_md, show_progress="hidden",
        )
        # The status line, by GET /status. Keep it the LAST lang_dd.change: the
        # page runs them one after another, so a slow answer holds back the rest.
        lang_dd.change(refresh_status, inputs=lang_dd, outputs=status_box)

        # show_progress="hidden": same rationale as on_page_load's show_progress.
        demo.load(refresh_model_dropdowns_quiet,
                  inputs=[lang_state, accel_pi_h3], outputs=model_refresh_outputs,
                  show_progress="hidden")

        def on_base_model_change(base_id, lang):
            """Re-fill the four category dropdowns from the SELECTED base
            model's own listing (``base_models[].categories``), so the user
            picks parts of the base model they are about to load rather than
            of the one still loaded. Each dropdown starts on that listing's
            ``active``: for a base model that is not loaded, the weights it
            last loaded. Nothing is loaded here — the Load button sends the
            selection.

            Wired to ``.input`` (user edits only), never ``.change``: a
            programmatic ``gr.update(value=...)`` from refresh / page load /
            the post-Load re-pull also fires ``.change``, which would mean a
            second /models fetch on every page load and a warning toast while
            the server is down."""
            models_json, err = fetch_models_safe(api, lang)
            if err is not None:
                # User-initiated (like Refresh), so a failure is worth a toast.
                gr.Warning(err)
                return tuple(gr.update() for _ in MODEL_CATEGORIES)
            return tuple(
                gr.update(
                    choices=build_model_choices(models_json, cat, lang,
                                                base_model=base_id),
                    value=model_active_value(models_json, cat,
                                             base_model=base_id))
                for cat in MODEL_CATEGORIES
            )

        model_base_dd.input(on_base_model_change,
                            inputs=[model_base_dd, lang_state],
                            outputs=model_dds)


        def on_model_load_start(lang):
            # Disable the button + show the "takes minutes" notice while the
            # blocking POST runs (model load is synchronous, not a polled job).
            return gr.update(interactive=False), L("model_loading", lang)

        def on_model_load(tr, te, vv, au, base_id, lang):
            return load_selected_models(api, tr, te, vv, au, lang,
                                        base_model=base_id)

        model_load_btn.click(
            on_model_load_start, inputs=lang_state,
            outputs=[model_load_btn, model_status_box],
        ).then(
            on_model_load, inputs=[*model_dds, model_base_dd, lang_state],
            outputs=model_status_box,
        ).then(
            lambda: gr.update(interactive=True), outputs=model_load_btn,
        ).then(
            # Re-pull /models so the dropdowns reflect the new active marks —
            # and so the newly loaded base model's feature scope reaches the
            # gated controls (this is the event that actually changes it).
            refresh_model_dropdowns_quiet,
            inputs=[lang_state, accel_pi_h3], outputs=model_refresh_outputs,
        ).then(
            # GET /loras follows the selected base model's family (台帳
            # §1-104), so a switch must not leave the old family's gallery.
            lambda lang, names: load_style_gallery(lang, names, warn=False),
            inputs=[lang_state, style_names_state],
            outputs=[style_gallery, style_names_state],
        )

        # ---- Style LoRA tab events (INDEPENDENT listeners) ----
        # Same shape as the Models section: its own page-load hook + Refresh
        # button, no shared closure/outputs with the other tabs.
        def load_style_gallery(lang, current_names, warn: bool = True):
            try:
                loras = api.list_loras()
            except Exception as exc:
                if warn:
                    gr.Warning(L("style_list_failed", lang).format(err=exc))
                return gr.update(), current_names
            return (gr.update(value=build_style_gallery(loras, base_url)),
                    style_lora_names(loras))

        def on_style_reload(lang, current_names):
            # POST /loras/reload (explicit rescan) -> re-list -> rebuild gallery +
            # count toast. On failure the gallery/names are left as-is.
            try:
                counts = api.reload_loras()
            except Exception as exc:
                gr.Warning(L("style_reload_failed", lang).format(err=exc))
                return gr.update(), current_names
            try:
                loras = api.list_loras()
            except Exception as exc:
                gr.Warning(L("style_list_failed", lang).format(err=exc))
                return gr.update(), current_names
            gr.Info(L("style_reload_done", lang).format(
                total=counts.get("total", 0), styles=counts.get("styles", 0),
                controls=counts.get("controls", 0)))
            return (gr.update(value=build_style_gallery(loras, base_url)),
                    style_lora_names(loras))

        def on_style_select(prompt_val, names, lang, evt: gr.SelectData):
            # Gallery.select gives evt.index (the selected tile index); resolve
            # it to a name via style_names_state and APPEND a <lora:name:1.0>
            # token to the shared prompt above the tabs (existing value
            # preserved). No audio number: the audio side follows the weight the
            # user edits.
            idx = evt.index
            if isinstance(idx, (list, tuple)):
                idx = idx[0] if idx else None
            if idx is None or not names or idx >= len(names):
                return gr.update()
            name = names[idx]
            token = f"<lora:{name}:1.0>"
            base = prompt_val or ""
            new_prompt = f"{base.rstrip()} {token}" if base.strip() else token
            gr.Info(L("style_added", lang).format(name=name))
            return gr.update(value=new_prompt)

        style_reload_btn.click(on_style_reload,
                               inputs=[lang_state, style_names_state],
                               outputs=[style_gallery, style_names_state])
        style_gallery.select(on_style_select,
                             inputs=[prompt, style_names_state, lang_state],
                             outputs=prompt)
        # show_progress="hidden": same rationale as on_page_load's show_progress.
        demo.load(lambda lang, names: load_style_gallery(lang, names, warn=False),
                  inputs=[lang_state, style_names_state],
                  outputs=[style_gallery, style_names_state],
                  show_progress="hidden")

    # Wirings a State's change starts (most of them run on a page load or a
    # model switch) skip the queue: the page then rewrites the status of every
    # control used so far 3 times per run, not 5. They must write no State and
    # show no gr.Warning / gr.Info: an unqueued run drops both.
    for wiring in demo.fns.values():
        if any(isinstance(demo.blocks.get(block_id), gr.State) for block_id, _event in wiring.targets):
            wiring.queue = False

    # Expose the registry + language-switch fn for tests.
    demo.label_registry = registry  # type: ignore[attr-defined]
    demo.switch_language = switch_language  # type: ignore[attr-defined]
    demo.lang_switch_outputs = lang_switch_outputs  # type: ignore[attr-defined]
    # Expose the ApiClient + config-fetch closures for tests (mirrors the
    # switch_language exposure above): lets a test swap in a mock transport
    # and drive on_page_load / on_config_retry directly, matching how the
    # Blocks graph actually wires them, without a live server.
    demo.api = api  # type: ignore[attr-defined]
    demo.on_page_load = on_page_load  # type: ignore[attr-defined]
    demo.on_config_retry = on_config_retry  # type: ignore[attr-defined]
    demo.on_refresh_config = on_refresh_config  # type: ignore[attr-defined]
    # Style LoRA closures: let a test drive the gallery load / reload /
    # select paths against a mock transport without a live server.
    demo.load_style_gallery = load_style_gallery  # type: ignore[attr-defined]
    demo.on_style_reload = on_style_reload  # type: ignore[attr-defined]
    demo.on_style_select = on_style_select  # type: ignore[attr-defined]
    # Adapter -> reference-video enable/disable closure: lets a test drive the
    # greying logic directly (mirrors the on_page_load / on_style_select exposure).
    demo.on_adapter_change = on_adapter_change  # type: ignore[attr-defined]
    # Batch Regenerate closure: lets a test drive the Skip-row refusal
    # directly without a live event round-trip.
    demo.on_batch_regen = on_batch_regen  # type: ignore[attr-defined]
    # NAG (non-CFG Negative) toggle / method-fallback closures: lets a test
    # drive them directly (mirrors the on_adapter_change exposure above).
    demo.on_nag_enable_toggle = on_nag_enable_toggle  # type: ignore[attr-defined]
    demo.on_nag_method_change = on_nag_method_change  # type: ignore[attr-defined]
    # Models-section closures (base-model dropdown): the refresh that fills
    # base + 4 category dropdowns, and the base-model .input handler.
    demo.refresh_model_dropdowns = refresh_model_dropdowns  # type: ignore[attr-defined]
    demo.on_base_model_change = on_base_model_change  # type: ignore[attr-defined]
    # Clip Chain stage-2 window: the label rebuild + the closures that take
    # the window among their arguments.
    demo.relabel_stage2_window = relabel_stage2_window  # type: ignore[attr-defined]
    demo.on_chain_estimate = on_chain_estimate  # type: ignore[attr-defined]
    demo.make_chain_step = _make_chain_step  # type: ignore[attr-defined]
    demo.chain_dispatch = chain_dispatch  # type: ignore[attr-defined]
    demo.on_chain_window_preset_warning = on_chain_window_preset_warning  # type: ignore[attr-defined]
    # Clip Chain: the end source / reference video / long-A2V controls by
    # name, the keyframe images' controls, the mode switch and the
    # adapter-choice rebuild.
    demo.ltx_chain_extras = chain_extra_controls  # type: ignore[attr-defined]
    demo.ltx_chain_keyframes = chain_keyframe_controls  # type: ignore[attr-defined]
    demo.on_chain_mode_change = on_chain_mode_change  # type: ignore[attr-defined]
    demo.on_chain_adapter_choices = on_chain_adapter_choices  # type: ignore[attr-defined]
    # "Set audios" closure: lets a test drive the scan/merge/write path with an
    # explicit frame cap without a live event round-trip.
    demo.on_batch_set_audios = on_batch_set_audios  # type: ignore[attr-defined]
    # MiniMax H3 closures: the scope-driven parts, the Reference tag line and
    # notices and the comfort guide.
    demo.on_gen_scope_h3 = on_gen_scope_h3  # type: ignore[attr-defined]
    demo.on_ref_tags = on_ref_tags  # type: ignore[attr-defined]
    demo.on_gen_ref_notices = on_gen_ref_notices  # type: ignore[attr-defined]
    demo.on_gen_comfort = on_gen_comfort  # type: ignore[attr-defined]
    # The Generate tab's comfort guide on LTX.
    demo.on_gen_ltx_comfort = on_gen_ltx_comfort  # type: ignore[attr-defined]
    # MiniMax H3's chain tab: its controls and wired functions.
    demo.h3_chain = h3_chain_controls  # type: ignore[attr-defined]
    # MiniMax H3's Batch Chained accordion: its controls and wired functions.
    demo.h3_batch_chain = h3_chain_controls.batch  # type: ignore[attr-defined]
    # MiniMax H3's Edit tab: its controls and wired functions.
    demo.h3_edit = h3_edit_controls  # type: ignore[attr-defined]
    # LTX's Edit tab: its controls and wired functions.
    demo.ltx_edit = ltx_edit_controls  # type: ignore[attr-defined]
    # The Generate tab's Batch i2v accordion: its controls and wired functions.
    demo.ltx_batch_i2v = batch_i2v_controls  # type: ignore[attr-defined]
    # The LTX Clip Chain tab's Batch i2v-long accordion, the same way.
    demo.ltx_batch_i2v_long = batch_i2v_long_controls  # type: ignore[attr-defined]
    return demo
