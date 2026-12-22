"""Stage-2 window dropdown for the Clip Chain tab: the window names,
the chain comfort budget that applies to the current engine + acceleration
settings, and the option labels built from it. Also the ``GET /status``
readers the model refresh shares (:func:`status_availability`,
:func:`pi_h3_availability`).

Every rule here is a port of the WebUI, so the two GUIs show the same label for
the same inputs (tests/test_gradio_stage2_window.py pins the numbers):

* the effective acceleration fields -> ``shell/accelerationSettings.ts``
  (``effectiveAcceleration`` + ``effectiveAccelerationFields``), plus the
  active transformer's ``weight_class`` when it is known (``resolveComfortRow``'s
  ``weightClass`` argument);
* the budget -> ``shell/comfortTable.ts`` ``resolveComfortRow`` followed by the
  ``?? resolveChainComfortBudget(limits.chain_comfort_token_budget)`` fallback
  in ``modes/chained/useChainForm.ts``;
* the recommended 16:9 size and the label -> ``shell/tokenBudget.ts``
  (``chainComfortAxisMax`` / ``chainComfortSize16x9`` /
  ``stage2WindowOptionLabel``).

The window table itself is NOT copied: the names and ``v_tile`` values are read
from ``chain_math.STAGE2_WINDOW_PRESETS`` (the single source of truth), minus
``full_length``, which is the fixed A2V wire value and never a choice.

Also the Generate tab's comfort guide for a sequence-rows family (MiniMax H3,
台帳 §1-119): the line is ``shell/comfortTable.ts``' ``resolveSequenceRowsBudget``
(:func:`resolve_sequence_rows_budget`) and the frame count is
``h3_client_math.h3_comfort_frames`` (:func:`single_comfort_frames`).

And the LTX comfort guide (a token-line family): the Generate tab's line
(:func:`single_ltx_comfort_frames`, the Duration marker of
``modes/single/useGenerationForm.ts``) and the Settings tab's table
(:func:`comfort_table_rows`, ``shell/comfortDisplayTable.ts``), built from
``shell/comfortTable.ts``' ``resolveComfortRow`` (:func:`resolve_comfort_row`)
and ``comfortFramesForBudget`` (:func:`comfort_frames_for_budget`), and
``modes/single/spillUtils.ts``' ``resolveSpillFreeFrames``
(:func:`resolve_spill_free_frames`). tests/test_gradio_ltx_comfort.py pins them
to numbers copied from the WebUI's tests.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import chain_math
import h3_client_math
from config import LimitsConfig

from .constraints import LTX_CONSTRAINTS, comfort_table_missing
from .i18n import L, _DEFAULT_LANG

#: The selectable windows, in ``chain_math.STAGE2_WINDOW_PRESETS`` table order.
STAGE2_WINDOW_CHOICES: tuple[str, ...] = tuple(
    name for name in chain_math.STAGE2_WINDOW_PRESETS
    if name != chain_math.STAGE2_WINDOW_FULL_LENGTH
)

#: The dropdown's default value (the payload omits the key at this value).
STAGE2_WINDOW_DEFAULT = chain_math.STAGE2_WINDOW_DEFAULT

#: The slider grid the Chain tab's width/height step on. This tab has no
#: reference-video input, so it is always the WebUI's plain 64 grid.
GUIDE_GRID_DEFAULT = 64

_VAE_SPATIAL_FACTOR = 32


def _usable_budget(published, fallback: int) -> int:
    """A served budget, or ``fallback`` when it is not a positive finite number
    (missing / 0 / negative / NaN / not a number) — the WebUI's guard."""
    if isinstance(published, bool) or not isinstance(published, (int, float)):
        return fallback
    if not math.isfinite(published) or published <= 0:
        return fallback
    return published


def effective_acceleration_fields(attention_backend, block_swap_prefetch,
                                  keep_resident, fused_gguf_dequant_kernel,
                                  vae_mode, keep_resident_embeddings,
                                  sage_available=None,
                                  prefetch_available=None) -> dict:
    """The six acceleration settings as they would EFFECTIVELY run, in the
    server's request vocabulary — what a ``comfort_budgets`` row's ``requires``
    is matched against.

    ``sage_available`` / ``prefetch_available`` are ``GET /status``
    ``acceleration.sage_available`` / ``block_swap_prefetch_available``;
    ``None`` (unknown) counts as available, only an explicit ``False``
    demotes. keep-resident only counts while prefetch is effectively on (the
    backend folds the other combination back off)."""
    prefetch_on = bool(block_swap_prefetch) and prefetch_available is not False
    return {
        "attention_backend": ("sage" if attention_backend == "sage"
                              and sage_available is not False else "sdpa"),
        "block_swap_prefetch": bool(block_swap_prefetch),
        "keep_resident": bool(keep_resident) and prefetch_on,
        "fused_gguf_dequant_kernel": bool(fused_gguf_dequant_kernel),
        "vae_mode": vae_mode or "default",
        "keep_resident_embeddings": bool(keep_resident_embeddings),
    }


def _matches_requires(requires: dict, fields: dict) -> bool:
    """Every ``requires`` key present in ``fields`` AND equal (an unknown key
    never matches — the safe side)."""
    for key, want in (requires or {}).items():
        if key not in fields or fields[key] != want:
            return False
    return True


def resolve_chain_budget(limits: dict | None, engine_family: str | None,
                         accel_fields: dict) -> int:
    """The chain stage-2 comfort budget (tokens per window) for this engine and
    these EFFECTIVE acceleration fields (:func:`effective_acceleration_fields`).

    ``limits.comfort_budgets[engine_family].rows`` is scanned top-down and the
    first row whose ``requires`` all match gives ``chain_budget``
    (``chain_math.CHAIN_COMFORT_TOKEN_BUDGET`` if that number is unusable). No
    table, an unknown engine (``""`` — before the first ``GET /models``), an
    engine without a profile, or no matching row all fall back to
    ``limits.chain_comfort_token_budget`` (``CHAIN_COMFORT_TOKEN_BUDGET`` again
    if that is unusable too)."""
    limits = limits or {}
    scalar = _usable_budget(limits.get("chain_comfort_token_budget"),
                            chain_math.CHAIN_COMFORT_TOKEN_BUDGET)
    table = limits.get("comfort_budgets")
    if not table or not engine_family:
        return scalar
    profile = table.get(engine_family)
    if not profile:
        return scalar
    for row in profile.get("rows") or []:
        if not row:
            continue
        if _matches_requires(row.get("requires") or {}, accel_fields):
            return _usable_budget(row.get("chain_budget"),
                                  chain_math.CHAIN_COMFORT_TOKEN_BUDGET)
    return scalar


def _v_tile(window: str) -> int:
    return chain_math.STAGE2_WINDOW_PRESETS[window][0]


def _floor_to_grid(value: float, grid: int) -> int:
    return int(math.floor(value / grid) * grid)


def chain_comfort_axis_max(other: int, window: str, budget: int,
                           grid: int = GUIDE_GRID_DEFAULT) -> int:
    """Largest value for ONE axis that keeps a ``window`` stage-2 tile inside
    ``budget`` while the other axis is ``other`` px, floored onto ``grid``
    (0 when ``other`` is below one 32px cell)."""
    other_cells = int(other) // _VAE_SPATIAL_FACTOR
    if other_cells < 1:
        return 0
    cells = int(budget // (_v_tile(window) * other_cells))
    return _floor_to_grid(_VAE_SPATIAL_FACTOR * cells, grid)


def chain_comfort_size_16x9(window: str, budget: int,
                            grid: int = GUIDE_GRID_DEFAULT) -> tuple[int, int]:
    """The recommended roughly-16:9 ``(width, height)`` for ``window`` at
    ``budget``: width from ``sqrt(floor(budget / v_tile) * 1024 * 16 / 9)``
    floored onto ``grid``, height = :func:`chain_comfort_axis_max` of it."""
    cells = int(budget // _v_tile(window))
    width = _floor_to_grid(math.sqrt(cells * 1024 * 16 / 9), grid)
    return width, chain_comfort_axis_max(width, window, budget, grid)


def stage2_window_option_label(window: str, template: str, engine_label: str,
                               budget: int, grid: int = GUIDE_GRID_DEFAULT) -> str:
    """``template`` with ``{frames}``/``{engine}``/``{width}``/``{height}``
    filled. Just ``"{frames}f"`` when no size fits the budget; the
    ``"{engine} "`` placeholder (with its space) is dropped while the engine
    name is unknown."""
    frames = str(_v_tile(window))
    width, height = chain_comfort_size_16x9(window, budget, grid)
    if width <= 0 or height <= 0:
        return f"{frames}f"
    if not engine_label:
        template = template.replace("{engine} ", "", 1)
    return (template.replace("{frames}", frames, 1)
            .replace("{engine}", engine_label, 1)
            .replace("{width}", str(width), 1)
            .replace("{height}", str(height), 1))


def build_stage2_window_choices(lang: str = _DEFAULT_LANG, engine_label: str = "",
                                budget: int | None = None) -> list[tuple[str, str]]:
    """Dropdown ``choices`` ``[(label, window_name), ...]`` over
    :data:`STAGE2_WINDOW_CHOICES`. ``budget=None`` ->
    ``chain_math.CHAIN_COMFORT_TOKEN_BUDGET``."""
    if budget is None:
        budget = chain_math.CHAIN_COMFORT_TOKEN_BUDGET
    template = L("stage2_window_option", lang)
    return [(stage2_window_option_label(name, template, engine_label, budget), name)
            for name in STAGE2_WINDOW_CHOICES]


def engine_info_from_models(models_json: dict | None) -> tuple[str, str]:
    """``(engine_family, display_name)`` of the ACTIVE base model from a
    ``GET /models`` response (``("", "")`` when it cannot be told)."""
    root = models_json or {}
    active = root.get("active_base_model") or ""
    if not active:
        return "", ""
    for entry in root.get("base_models") or []:
        if isinstance(entry, dict) and entry.get("id") == active:
            return (entry.get("engine_family") or "",
                    entry.get("display_name") or "")
    return "", ""


def weight_class_from_models(models_json: dict | None) -> str:
    """The ``transformer_weight_class`` (``"4bit"`` / ``"8bit"`` / ``"q6k"``)
    of the ACTIVE base model from a ``GET /models`` response — what a
    ``comfort_budgets`` row's ``requires.weight_class`` is matched against.
    ``""`` when it cannot be told (no active base, no such entry, ``null``
    from the server, an older server without the field): rows that name a
    weight class then never match and the scalar fallback applies."""
    root = models_json or {}
    active = root.get("active_base_model") or ""
    if not active:
        return ""
    for entry in root.get("base_models") or []:
        if isinstance(entry, dict) and entry.get("id") == active:
            value = entry.get("transformer_weight_class")
            return value if isinstance(value, str) else ""
    return ""


def status_availability(status_json: dict | None) -> tuple[bool | None, bool | None]:
    """``(sage_available, block_swap_prefetch_available)`` from a ``GET
    /status`` body; ``None`` for a missing / non-bool flag (= unknown)."""
    accel = (status_json or {}).get("acceleration") or {}
    sage = accel.get("sage_available")
    prefetch = accel.get("block_swap_prefetch_available")
    return (sage if isinstance(sage, bool) else None,
            prefetch if isinstance(prefetch, bool) else None)


def pi_h3_availability(status_json: dict | None) -> dict[str, bool] | None:
    """``{choice: installed}`` from a ``GET /status`` body's top-level
    ``pi_h3.available`` block (MiniMax H3 pi-H3, 裁定 118 ④). ``None`` when the
    body or the block is missing or not a dict (an older server, a failed
    fetch) = unknown; an entry that is not a bool is left out (unknown for
    that choice)."""
    block = status_json.get("pi_h3") if isinstance(status_json, dict) else None
    available = block.get("available") if isinstance(block, dict) else None
    if not isinstance(available, dict):
        return None
    return {choice: value for choice, value in available.items()
            if isinstance(choice, str) and isinstance(value, bool)}


def _usable_rows_budget(value) -> float | None:
    """A served rows line is usable only as a positive finite number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) and value > 0 else None


def resolve_sequence_rows_budget(limits: Mapping | None, engine_family: str | None,
                                 quant_class: str | None = None) -> float | None:
    """The sequence-rows line (S, the DiT's total rows) of ``engine_family``'s
    served profile -- port of ``shell/comfortTable.ts``' ``resolveSequenceRowsBudget``.

    ``limits.comfort_budgets[engine_family].single_rows_budget`` as a positive
    finite number; ``None`` with no table, an unknown family (``""`` before the
    first ``GET /models``), a missing profile, a ``null`` value (every LTX
    profile is served with ``single_rows_budget: null``) or an unusable one.
    ``quant_class`` (``GET /models``' ``transformer_quant_class``) picks the
    profile's per-kind line ``single_rows_budget_by_quant_class[quant_class]``
    when that is usable; anything else falls back to ``single_rows_budget``."""
    table = (limits or {}).get("comfort_budgets")
    if not isinstance(table, Mapping) or not engine_family:
        return None
    profile = table.get(engine_family)
    if not isinstance(profile, Mapping):
        return None
    if quant_class:
        by_class = profile.get("single_rows_budget_by_quant_class")
        if isinstance(by_class, Mapping) and quant_class in by_class:
            per_class = _usable_rows_budget(by_class[quant_class])
            if per_class is not None:
                return per_class
    return _usable_rows_budget(profile.get("single_rows_budget"))


def single_comfort_frames(limits: Mapping | None, engine_family: str | None,
                          quant_class: str | None, width, height,
                          frames_grid: Mapping, *, keyframe_count: int = 0,
                          references: Iterable[h3_client_math.H3Reference] = ()) -> int | None:
    """The Generate tab's comfort guide on a sequence-rows family: the largest
    frame count on the grid whose rows fit the served line
    (``h3_client_math.h3_comfort_frames``), the operation panel's Duration
    marker. ``None`` when the family has no rows line (LTX) or the size is
    below one latent cell.

    ``frames_grid`` is the served ``constraints.num_frames``; its ``min`` /
    ``max`` bound the search, the max further capped by ``limits.
    max_num_frames`` (``frameLimitsFor``). ``keyframe_count`` is the number of
    keyframe images that ride and ``references`` the Reference cards that are
    sent (``h3_requests.sequence_references``)."""
    budget = resolve_sequence_rows_budget(limits, engine_family, quant_class)
    if budget is None:
        return None
    max_frames = frames_grid["max"]
    config_max = _usable_rows_budget((limits or {}).get("max_num_frames"))
    if config_max is not None:
        max_frames = min(max_frames, config_max)
    return h3_client_math.h3_comfort_frames(
        width, height, budget=budget, min_frames=frames_grid["min"],
        max_frames=max(frames_grid["min"], max_frames),
        keyframe_count=keyframe_count, references=references)


def single_comfort_text(frames: int, num_frames, lang: str = _DEFAULT_LANG,
                        over_key: str = "h3_comfort_over") -> str:
    """The one line under the Generate button: the guide's frame count, and,
    once Frames is past it, the warning ``over_key`` names -- by default the
    operation panel's warning for the rows line (generation is expected to
    fail out of VRAM, not merely slow down); LTX passes ``ltx_comfort_over``
    (generation still works, only much slower)."""
    text = L("h3_comfort_line", lang).format(frames=frames)
    try:
        over = int(num_frames) > frames
    except (TypeError, ValueError):
        over = False
    if over:
        text = f"{text} — **{L(over_key, lang)}**"
    return text


# --------------------------------------------------------------------------- #
# LTX's comfort guide (a token-line family)
# --------------------------------------------------------------------------- #
#: The single budget a row (or the compatibility shim) falls back to when the
#: served number is unusable: ``config.LimitsConfig``'s own default
#: (``comfortTable.ts``' ``SINGLE_COMFORT_TOKEN_BUDGET`` mirrors the same).
SINGLE_COMFORT_TOKEN_BUDGET: int = LimitsConfig.model_fields[
    "single_comfort_token_budget"].default

_DEFAULT_TEMPORAL_FACTOR = 8

#: The compatibility shim's one row (``comfortTable.ts``'
#: ``COMPAT_SHIM_REQUIRES``): with no served table, or while the engine family
#: is unknown, the two scalar budgets apply when all five toggles are on.
_COMPAT_SHIM_REQUIRES = {
    "attention_backend": "sage",
    "block_swap_prefetch": True,
    "keep_resident": True,
    "fused_gguf_dequant_kernel": True,
    "vae_mode": "prune_vaed",
}


@dataclass(frozen=True)
class ComfortRow:
    """The row :func:`resolve_comfort_row` settled on, normalised
    (``comfortTable.ts``' ``ResolvedComfortRow``). ``row_index`` is ``-1`` for
    the compatibility shim."""

    single_budget: float
    chain_budget: float
    alpha_gen_budget: float | None
    spatial_factor: float
    temporal_factor: float
    row_index: int


def _usable_factor(value, default: int):
    """A served factor of at least 1, else ``default``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return value if value >= 1 else default


def resolve_comfort_row(limits: Mapping | None, engine_family: str | None,
                        accel_fields: Mapping, weight_class: str = "") -> ComfortRow | None:
    """The comfort row for this engine family and these EFFECTIVE acceleration
    fields (:func:`effective_acceleration_fields`), or ``None`` -- port of
    ``shell/comfortTable.ts``' ``resolveComfortRow``.

    ``weight_class`` (``GET /models``' ``transformer_weight_class``) joins the
    match fields when known. No served table, or an unknown family (``""``):
    the compatibility shim (``row_index`` -1), whose budgets are the two
    scalar keys. A table without a profile for the family: ``None``.
    Otherwise the first row whose ``requires`` all match; each unusable number
    falls back on its own."""
    fields = dict(accel_fields)
    if weight_class:
        fields["weight_class"] = weight_class
    limits = limits or {}
    table = limits.get("comfort_budgets")
    if not isinstance(table, Mapping) or not engine_family:
        if not _matches_requires(_COMPAT_SHIM_REQUIRES, fields):
            return None
        return ComfortRow(
            single_budget=_usable_budget(limits.get("single_comfort_token_budget"),
                                         SINGLE_COMFORT_TOKEN_BUDGET),
            chain_budget=_usable_budget(limits.get("chain_comfort_token_budget"),
                                        chain_math.CHAIN_COMFORT_TOKEN_BUDGET),
            alpha_gen_budget=None,
            spatial_factor=_VAE_SPATIAL_FACTOR,
            temporal_factor=_DEFAULT_TEMPORAL_FACTOR,
            row_index=-1,
        )
    profile = table.get(engine_family)
    if not isinstance(profile, Mapping):
        return None
    for index, row in enumerate(profile.get("rows") or []):
        if not isinstance(row, Mapping):
            continue
        if not _matches_requires(row.get("requires") or {}, fields):
            continue
        return ComfortRow(
            single_budget=_usable_budget(row.get("single_budget"),
                                         SINGLE_COMFORT_TOKEN_BUDGET),
            chain_budget=_usable_budget(row.get("chain_budget"),
                                        chain_math.CHAIN_COMFORT_TOKEN_BUDGET),
            alpha_gen_budget=_usable_rows_budget(row.get("alpha_gen_budget")),
            spatial_factor=_usable_factor(profile.get("spatial_factor"),
                                          _VAE_SPATIAL_FACTOR),
            temporal_factor=_usable_factor(profile.get("temporal_factor"),
                                           _DEFAULT_TEMPORAL_FACTOR),
            row_index=index,
        )
    return None


def comfort_frames_for_budget(width, height, budget, min_frames, max_frames,
                              spatial_factor, temporal_factor) -> int | None:
    """The comfortable frame count at ``width`` x ``height`` for a token
    ``budget`` -- port of ``shell/comfortTable.ts``' ``comfortFramesForBudget``:
    ``cells = floor(w/sf) * floor(h/sf)``, ``n = floor(budget/cells)``,
    ``tf*(n-1)+1`` clamped into ``[min_frames, max_frames]``. ``None`` when
    the size is below one cell."""
    cells = (math.floor(width / spatial_factor)
             * math.floor(height / spatial_factor))
    if cells < 1:
        return None
    n_latent_max = math.floor(budget / cells)
    frames = temporal_factor * (n_latent_max - 1) + 1
    return int(min(max_frames, max(min_frames, frames)))


_RESOLUTION_KEY = re.compile(r"([0-9]+)x([0-9]+)")


def resolve_spill_free_frames(spill_free_frames: Mapping | None, width: int,
                              height: int):
    """``limits.spill_free_frames`` at ``width`` x ``height`` -- port of
    ``modes/single/spillUtils.ts``' ``resolveSpillFreeFrames``: the exact
    ``"WxH"`` key, else the key whose pixel area is nearest (the first one on a
    tie). ``None`` when the table has no ``"WxH"`` key."""
    table = spill_free_frames or {}
    exact = f"{width}x{height}"
    if exact in table:
        return table[exact]
    target = width * height
    best_key, best_diff = None, math.inf
    for key in table:
        match = _RESOLUTION_KEY.fullmatch(key) if isinstance(key, str) else None
        if match is None:
            continue
        diff = abs(int(match[1]) * int(match[2]) - target)
        if diff < best_diff:
            best_key, best_diff = key, diff
    return None if best_key is None else table[best_key]


def single_ltx_comfort_frames(limits: Mapping | None, engine_family: str | None,
                              weight_class: str, accel_fields: Mapping, width,
                              height, frames_grid: Mapping) -> int | None:
    """The Generate tab's comfort guide on a token-line family (LTX), the
    operation panel's Duration marker (``useGenerationForm.ts``): the matched
    row's single budget at this size (:func:`resolve_comfort_row` +
    :func:`comfort_frames_for_budget`), else ``limits.spill_free_frames``
    (:func:`resolve_spill_free_frames`).

    ``None`` for a family the LTX tables do not apply to
    (:func:`gradio_ui.constraints.comfort_table_missing`: no profile, or a
    rows-line family, whose guide is :func:`single_comfort_frames`), for an
    unreadable or non-positive size, or when neither gives a number.
    ``frames_grid`` is the served ``constraints.num_frames``; its ``min`` /
    ``max`` bound the count, the max further capped by ``limits.max_num_frames``."""
    limits = limits or {}
    if comfort_table_missing({"limits": limits}, engine_family):
        return None
    if isinstance(width, bool) or isinstance(height, bool):
        return None
    try:
        w, h = int(width), int(height)
    except (TypeError, ValueError, OverflowError):
        return None
    if w <= 0 or h <= 0:
        return None
    max_frames = frames_grid["max"]
    config_max = _usable_rows_budget(limits.get("max_num_frames"))
    if config_max is not None:
        max_frames = min(max_frames, config_max)
    row = resolve_comfort_row(limits, engine_family, accel_fields, weight_class)
    if row is not None:
        frames = comfort_frames_for_budget(
            w, h, row.single_budget, frames_grid["min"],
            max(frames_grid["min"], max_frames), row.spatial_factor,
            row.temporal_factor)
        if frames is not None:
            return frames
    return resolve_spill_free_frames(limits.get("spill_free_frames"), w, h)


#: The Settings comfort table's rows (``comfortDisplayTable.ts``' LTX table):
#: six sizes, spelled as the ``spill_free_frames`` keys.
COMFORT_TABLE_ROWS: tuple[str, ...] = (
    "512x320", "960x576", "896x1152", "1280x768", "1920x1088", "2560x1472")

#: Its columns, ``(header i18n key, source)``: ``None`` is the legacy table
#: (``spill_free_frames`` as served), ``(engine_family, weight_class)`` the
#: single budget of that family's row for that weight class with every
#: acceleration toggle on.
COMFORT_TABLE_COLUMNS: tuple[tuple[str, tuple[str, str] | None], ...] = (
    ("comfort_col_ltx_default", None),
    ("comfort_col_ltx_4bit", ("ltx", "4bit")),
    ("comfort_col_ltx_8bit", ("ltx", "8bit")),
    ("comfort_col_ltx_q6k", ("ltx", "q6k")),
    ("comfort_col_ltx25_4bit", ("ltx25", "4bit")),
    ("comfort_col_ltx25_8bit", ("ltx25", "8bit")),
    ("comfort_col_ltx25_q6k", ("ltx25", "q6k")),
)

#: The families the table is shown for (``COMFORT_TABLE_BY_ENGINE_FAMILY``);
#: none for any other family, nor while it is unknown.
COMFORT_TABLE_FAMILIES = frozenset({"ltx", "ltx25"})

#: The text of a cell without a number.
COMFORT_TABLE_DASH = "—"


def resolve_comfort_cell(limits: Mapping | None, resolution_key: str,
                         source: tuple[str, str] | None) -> int | None:
    """One cell of the table -- port of ``comfortDisplayTable.ts``'
    ``resolveComfortCell``. ``None`` = no number (shown as a dash). A budget
    column is bounded like the Generate tab's line: at least the LTX minimum
    frame count, at most ``limits.max_num_frames``."""
    limits = limits or {}
    if source is None:
        return (limits.get("spill_free_frames") or {}).get(resolution_key)
    family, weight_class = source
    all_on = effective_acceleration_fields("sage", True, True, True, "prune_vaed",
                                           False, sage_available=True)
    row = resolve_comfort_row(limits, family, all_on, weight_class)
    if row is None:
        return None
    width, height = (int(text) for text in resolution_key.split("x"))
    max_frames = _usable_rows_budget(limits.get("max_num_frames"))
    if max_frames is None:
        max_frames = LTX_CONSTRAINTS["num_frames"]["max"]
    return comfort_frames_for_budget(
        width, height, row.single_budget, LTX_CONSTRAINTS["num_frames"]["min"],
        max_frames, row.spatial_factor, row.temporal_factor)


def comfort_table_rows(limits: Mapping | None, engine_family: str | None) -> list[list[str]]:
    """The Settings table's value: one ``[resolution, cell, ...]`` row per
    :data:`COMFORT_TABLE_ROWS`, empty unless ``engine_family`` is in
    :data:`COMFORT_TABLE_FAMILIES`."""
    if engine_family not in COMFORT_TABLE_FAMILIES:
        return []
    rows = []
    for key in COMFORT_TABLE_ROWS:
        cells = (resolve_comfort_cell(limits, key, source)
                 for _label, source in COMFORT_TABLE_COLUMNS)
        rows.append([key, *(COMFORT_TABLE_DASH if cell is None else str(cell)
                            for cell in cells)])
    return rows


def stage2_window_choices_for(lang, config, engine_state, attention_backend,
                              block_swap_prefetch, keep_resident,
                              fused_gguf_dequant_kernel, vae_mode,
                              keep_resident_embeddings) -> list[tuple[str, str]]:
    """The whole chain from the Gradio inputs to the dropdown ``choices``:
    ``engine_state`` is the tab's ``{"engine_family", "engine_label",
    "weight_class", "sage_available", "prefetch_available"}`` State (filled
    from ``GET /models`` + ``GET /status``), ``config`` the ``/config`` dict
    and the six acceleration values are the Settings tab's controls. A known
    ``weight_class`` joins the match fields; an empty one is left out, so a
    row that names a weight class does not match (the WebUI's rule)."""
    state = engine_state or {}
    fields = effective_acceleration_fields(
        attention_backend, block_swap_prefetch, keep_resident,
        fused_gguf_dequant_kernel, vae_mode, keep_resident_embeddings,
        sage_available=state.get("sage_available"),
        prefetch_available=state.get("prefetch_available"),
    )
    weight_class = state.get("weight_class") or ""
    if weight_class:
        fields["weight_class"] = weight_class
    budget = resolve_chain_budget((config or {}).get("limits"),
                                  state.get("engine_family") or "", fields)
    return build_stage2_window_choices(lang, state.get("engine_label") or "", budget)
