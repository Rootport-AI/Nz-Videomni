"""The LTX comfort guide on the Gradio UI (台帳 §1-316 段 2): the Generate
tab's one line and the Settings tab's six-by-seven table.

The calculations are ports of the operation panel's
``shell/comfortTable.ts`` (``resolveComfortRow`` / ``comfortFramesForBudget``),
``modes/single/spillUtils.ts`` (``resolveSpillFreeFrames``) and
``shell/comfortDisplayTable.ts`` (the table), so the numbers below are the
expectations of the panel's own tests (``comfortTable.test.ts``,
``spillUtils.test.ts``, ``comfortDisplayTable.test.ts``; as of b485f614,
before their cleanup of 2026-12-22) over the same limits -- a copy of
``modes/single/defaultConfig.ts``' ``FALLBACK_APP_CONFIG.limits``. No HTTP, no
server, no GPU.
"""

from __future__ import annotations

import copy
import math

import gradio as gr
import pytest

from gradio_ui import build_ui
from gradio_ui.comfort import (
    COMFORT_TABLE_COLUMNS,
    COMFORT_TABLE_ROWS,
    ComfortRow,
    comfort_frames_for_budget,
    comfort_table_rows,
    effective_acceleration_fields,
    resolve_comfort_cell,
    resolve_comfort_row,
    resolve_spill_free_frames,
    single_ltx_comfort_frames,
)
from gradio_ui.i18n import LABELS
from test_gradio_h3_chain import _generate_lines, _lang_state, _live

_BASE = "http://127.0.0.1:8000"

_LTX_ALL_ON = {
    "attention_backend": "sage", "block_swap_prefetch": True,
    "keep_resident": True, "fused_gguf_dequant_kernel": True,
    "vae_mode": "prune_vaed",
}

#: ``FALLBACK_APP_CONFIG.limits`` (the backend's own defaults) -- the limits
#: the panel's tests run on.
LIMITS = {
    "max_num_frames": 481,
    "spill_free_frames": {"512x320": 481, "960x576": 481, "1280x768": 273,
                          "1920x1088": 161, "2560x1472": 81},
    "chain_comfort_token_budget": 40000,
    "single_comfort_token_budget": 44880,
    "comfort_budgets": {
        "ltx": {
            "spatial_factor": 32, "temporal_factor": 8,
            "rows": [
                {"requires": {"weight_class": "4bit", **_LTX_ALL_ON},
                 "single_budget": 42840, "chain_budget": 42240},
                {"requires": {"weight_class": "8bit"},
                 "single_budget": 32640, "chain_budget": 32384},
                {"requires": {"weight_class": "q6k", **_LTX_ALL_ON},
                 "single_budget": 43200, "chain_budget": 40832},
            ],
            "outpaint_budget": 42240,
        },
        "ltx25": {
            "spatial_factor": 32, "temporal_factor": 8,
            "rows": [
                {"requires": {"weight_class": "4bit"}, "single_budget": 46920,
                 "chain_budget": 46376, "alpha_gen_budget": 23460},
                {"requires": {"weight_class": "8bit"}, "single_budget": 38760,
                 "chain_budget": 39424, "alpha_gen_budget": 19380},
                {"requires": {"weight_class": "q6k"}, "single_budget": 43344,
                 "chain_budget": 43648, "alpha_gen_budget": 21672},
            ],
            "outpaint_budget": 46080,
        },
        "h3": {
            "spatial_factor": 32, "temporal_factor": 8, "rows": [],
            "single_rows_budget": 219516,
            "single_rows_budget_by_quant_class": {"w4a8": 203092, "bf16_blocks": 168234},
        },
    },
}


def limits_with(**overrides) -> dict:
    out = copy.deepcopy(LIMITS)
    out.update(overrides)
    return out


def limits_without_table(**overrides) -> dict:
    out = limits_with(**overrides)
    del out["comfort_budgets"]
    return out


#: The default acceleration settings (``ACCELERATION_DEFAULTS``).
DEFAULTS = ("sage", True, False, True, "default", False)
#: Every toggle on (the panel's ``allOn()``).
ALL_ON = ("sage", True, True, True, "prune_vaed", False)


def fields(accel=ALL_ON, sage=True, **changes):
    """The effective match fields for ``accel`` with ``changes`` applied by
    position name (attention / prefetch / keep / fused / vae)."""
    names = ("attention", "prefetch", "keep", "fused", "vae", "kre")
    values = dict(zip(names, accel))
    values.update(changes)
    return effective_acceleration_fields(*(values[n] for n in names),
                                         sage_available=sage)


def row(single, chain, alpha, index, sf=32, tf=8):
    return ComfortRow(single_budget=single, chain_budget=chain, alpha_gen_budget=alpha,
                      spatial_factor=sf, temporal_factor=tf, row_index=index)


# ------------------------------------------------- resolve_comfort_row ---
# comfortTable.test.ts "resolveComfortRow"


def test_ltx_4bit_row_with_every_toggle_on():
    assert resolve_comfort_row(LIMITS, "ltx", fields(), "4bit") == row(42840, 42240, None, 0)


def test_ltx_4bit_has_no_row_on_the_default_settings_or_with_one_toggle_off():
    assert resolve_comfort_row(LIMITS, "ltx", fields(DEFAULTS), "4bit") is None
    for change in ({"attention": "sdpa"}, {"prefetch": False}, {"keep": False},
                   {"fused": False}, {"vae": "default"}):
        assert resolve_comfort_row(LIMITS, "ltx", fields(**change), "4bit") is None, change


def test_unknown_sage_availability_matches_an_explicit_false_does_not():
    assert resolve_comfort_row(LIMITS, "ltx", fields(sage=None), "4bit").row_index == 0
    assert resolve_comfort_row(LIMITS, "ltx", fields(sage=False), "4bit") is None


def test_ltx_q6k_row_only_with_every_toggle_on():
    assert resolve_comfort_row(LIMITS, "ltx", fields(), "q6k") == row(43200, 40832, None, 2)
    assert resolve_comfort_row(LIMITS, "ltx", fields(DEFAULTS), "q6k") is None


def test_ltx_8bit_row_on_any_settings():
    for accel_fields in (fields(DEFAULTS, sage=False), fields(sage=False),
                         fields(sage=False, vae="default")):
        assert resolve_comfort_row(LIMITS, "ltx", accel_fields, "8bit") == \
            row(32640, 32384, None, 1)


@pytest.mark.parametrize("weight_class,expected", [
    ("4bit", (46920, 46376, 23460, 0)),
    ("8bit", (38760, 39424, 19380, 1)),
    ("q6k", (43344, 43648, 21672, 2)),
])
def test_each_ltx25_row_by_weight_class_alone(weight_class, expected):
    for accel_fields in (fields(DEFAULTS, sage=False), fields(sage=False),
                         fields(sage=False, vae="default")):
        assert resolve_comfort_row(LIMITS, "ltx25", accel_fields, weight_class) == \
            row(*expected)


def test_alpha_gen_budget_is_none_unless_a_positive_finite_number():
    def with_alpha(value, present=True):
        entry = {"requires": {}, "single_budget": 40000, "chain_budget": 40000}
        if present:
            entry["alpha_gen_budget"] = value
        return limits_with(comfort_budgets={"ltx25": {
            "spatial_factor": 32, "temporal_factor": 8, "rows": [entry]}})

    assert resolve_comfort_row(with_alpha(20000), "ltx25", fields()).alpha_gen_budget == 20000
    for bad in (None, 0, math.nan):
        assert resolve_comfort_row(with_alpha(bad), "ltx25", fields()).alpha_gen_budget is None
    assert resolve_comfort_row(with_alpha(None, present=False), "ltx25",
                               fields()).alpha_gen_budget is None


def test_no_typed_row_matches_while_the_weight_class_is_unknown_or_unlisted():
    for family in ("ltx", "ltx25"):
        assert resolve_comfort_row(LIMITS, family, fields(), "") is None
        assert resolve_comfort_row(LIMITS, family, fields()) is None
        assert resolve_comfort_row(LIMITS, family, fields(), "q8") is None


def test_a_class_free_row_still_matches_with_a_known_weight_class():
    limits = limits_with(comfort_budgets={"ltx": {
        "spatial_factor": 32, "temporal_factor": 8,
        "rows": [{"requires": {}, "single_budget": 30000, "chain_budget": 31000}]}})
    assert resolve_comfort_row(limits, "ltx", fields(), "8bit").row_index == 0
    assert resolve_comfort_row(limits, "ltx", fields(), "").row_index == 0


def test_no_row_for_a_family_without_a_profile_or_with_empty_rows():
    assert resolve_comfort_row(LIMITS, "wan", fields()) is None
    limits = limits_with(comfort_budgets={"ltx": {"spatial_factor": 32,
                                                  "temporal_factor": 8, "rows": []}})
    assert resolve_comfort_row(limits, "ltx", fields()) is None


def test_outpaint_budget_takes_no_part_in_row_matching():
    rows = [{"requires": {"vae_mode": "prune_vaed"}, "single_budget": 30000,
             "chain_budget": 31000}]
    without_line = limits_with(comfort_budgets={"ltx": {
        "spatial_factor": 32, "temporal_factor": 8, "rows": rows}})
    with_line = limits_with(comfort_budgets={"ltx": {
        "spatial_factor": 32, "temporal_factor": 8, "rows": rows, "outpaint_budget": 42240}})
    assert resolve_comfort_row(with_line, "ltx", fields()) == \
        resolve_comfort_row(without_line, "ltx", fields()) == row(30000, 31000, None, 0)
    assert resolve_comfort_row(with_line, "ltx", fields(vae="default")) is None
    line_only = limits_with(comfort_budgets={"ltx": {
        "spatial_factor": 32, "temporal_factor": 8, "rows": [], "outpaint_budget": 42240}})
    assert resolve_comfort_row(line_only, "ltx", fields()) is None


def test_the_first_matching_row_wins_and_an_unknown_key_never_matches():
    limits = limits_with(comfort_budgets={"ltx": {
        "spatial_factor": 32, "temporal_factor": 8, "rows": [
            {"requires": {"vae_mode": "prune_vaed"}, "single_budget": 10000,
             "chain_budget": 11000},
            {"requires": {}, "single_budget": 20000, "chain_budget": 21000},
        ]}})
    assert resolve_comfort_row(limits, "ltx", fields()) == row(10000, 11000, None, 0)
    assert resolve_comfort_row(limits, "ltx", fields(vae="default")).single_budget == 20000
    future = limits_with(comfort_budgets={"ltx": {
        "spatial_factor": 32, "temporal_factor": 8, "rows": [
            {"requires": {"some_future_toggle": True}, "single_budget": 10000,
             "chain_budget": 11000},
            {"requires": {}, "single_budget": 20000, "chain_budget": 21000},
        ]}})
    assert resolve_comfort_row(future, "ltx", fields()).row_index == 1


def _table_with(single, chain, sf=32, tf=8):
    return limits_with(comfort_budgets={"ltx": {
        "spatial_factor": sf, "temporal_factor": tf,
        "rows": [{"requires": {}, "single_budget": single, "chain_budget": chain}]}})


def test_unusable_numbers_are_normalised_one_by_one():
    for bad in (0, -1, math.nan):
        resolved = resolve_comfort_row(_table_with(bad, bad), "ltx", fields())
        assert (resolved.single_budget, resolved.chain_budget) == (44880, 40000)
    resolved = resolve_comfort_row(_table_with(30000, 0), "ltx", fields())
    assert (resolved.single_budget, resolved.chain_budget) == (30000, 40000)
    resolved = resolve_comfort_row(_table_with(44880, 40000, 0, 0), "ltx", fields())
    assert (resolved.spatial_factor, resolved.temporal_factor) == (32, 8)
    resolved = resolve_comfort_row(_table_with(44880, 40000, 16, 4), "ltx", fields())
    assert (resolved.spatial_factor, resolved.temporal_factor) == (16, 4)


def test_compatibility_shim_without_a_table_or_while_the_family_is_unknown():
    assert resolve_comfort_row(limits_without_table(), "ltx", fields()) == \
        row(44880, 40000, None, -1)
    assert resolve_comfort_row(limits_without_table(), "ltx", fields(keep=False)) is None
    assert resolve_comfort_row(limits_without_table(), "ltx", fields(DEFAULTS)) is None
    for family in ("", None):
        assert resolve_comfort_row(LIMITS, family, fields()).row_index == -1
    assert resolve_comfort_row(LIMITS, "", fields(vae="default")) is None
    # The weight class takes no part in the shim.
    assert resolve_comfort_row(LIMITS, "", fields(), "8bit").row_index == -1
    assert resolve_comfort_row(limits_without_table(), "ltx", fields(), "8bit").row_index == -1
    assert resolve_comfort_row(LIMITS, "", fields(DEFAULTS), "8bit") is None
    # Unusable scalar keys fall back to the mirrored constants.
    bare = limits_without_table()
    del bare["single_comfort_token_budget"], bare["chain_comfort_token_budget"]
    resolved = resolve_comfort_row(bare, "", fields())
    assert (resolved.single_budget, resolved.chain_budget) == (44880, 40000)


# ------------------------------------------- comfort_frames_for_budget ---
# comfortTable.test.ts "comfortFramesForBudget"


def _frames(w, h, budget=44880, sf=32, tf=8):
    return comfort_frames_for_budget(w, h, budget, 9, 481, sf, tf)


@pytest.mark.parametrize("w,h,expected", [
    (1920, 1088, 169), (1280, 768, 361), (768, 1280, 361), (2560, 1472, 89),
    (1472, 2560, 89), (1344, 768, 345), (1408, 768, 329), (1216, 704, 417),
    (320, 320, 481), (512, 320, 481), (8192, 8192, 9), (4096, 4096, 9),
])
def test_frames_for_budget_matches_the_webui(w, h, expected):
    assert _frames(w, h) == expected


def test_frames_for_budget_is_symmetric():
    for w, h in ((1920, 1088), (1280, 768), (2560, 1472), (1344, 768)):
        assert _frames(w, h) == _frames(h, w)


def test_frames_for_budget_below_one_cell_is_none():
    for w, h in ((0, 768), (1280, 0), (-64, 768)):
        assert _frames(w, h) is None


def test_frames_for_budget_honours_non_default_factors():
    assert _frames(1280, 768, sf=16) == 81
    assert _frames(1920, 1088, tf=4) == 85
    assert _frames(2560, 1472, tf=4) == 45


def test_frames_for_budget_stays_on_the_grid_across_a_sweep():
    sizes = [(256, 128), (320, 320), (512, 320), (640, 448), (768, 512), (960, 576),
             (1024, 640), (1152, 704), (1216, 704), (1280, 768), (1344, 768),
             (1408, 768), (1600, 896), (1792, 1024), (1920, 1088), (2048, 1152),
             (2304, 1344), (2560, 1472), (3072, 1728), (4096, 4096)]
    assert len(sizes) == 20
    for w, h in sizes:
        result = _frames(w, h)
        assert result is not None and (result - 1) % 8 == 0 and 9 <= result <= 481


# ------------------------------------------- resolve_spill_free_frames ---
# spillUtils.test.ts "resolveSpillFreeFrames"

SPILL_MAP = {"1280x768": 273, "1920x1088": 161, "2560x1472": 81}
SPILL_MAP_FULL = {"512x320": 481, "960x576": 481, "1280x768": 273,
                  "1920x1088": 161, "2560x1472": 81}


def test_spill_free_frames_exact_key():
    assert resolve_spill_free_frames(SPILL_MAP, 1280, 768) == 273
    assert resolve_spill_free_frames(SPILL_MAP, 1920, 1088) == 161
    assert resolve_spill_free_frames(SPILL_MAP, 2560, 1472) == 81
    assert resolve_spill_free_frames(SPILL_MAP_FULL, 512, 320) == 481
    assert resolve_spill_free_frames(SPILL_MAP_FULL, 960, 576) == 481


def test_spill_free_frames_nearest_area():
    assert resolve_spill_free_frames(SPILL_MAP, 512, 320) == 273
    assert resolve_spill_free_frames(SPILL_MAP, 1920, 1080) == 161
    assert resolve_spill_free_frames(SPILL_MAP, 3840, 2160) == 81


def test_spill_free_frames_area_tie_goes_to_the_first_key():
    # 1100x1000 is 100,000 px from both keys; spillUtils.ts keeps the first
    # one it meets (a strict "diff < bestDiff").
    assert resolve_spill_free_frames({"1000x1000": 100, "1200x1000": 200}, 1100, 1000) == 100
    assert resolve_spill_free_frames({"1200x1000": 200, "1000x1000": 100}, 1100, 1000) == 200


def test_spill_free_frames_empty_or_malformed():
    assert resolve_spill_free_frames({}, 512, 320) is None
    assert resolve_spill_free_frames(None, 512, 320) is None
    assert resolve_spill_free_frames({**SPILL_MAP, "not-a-resolution": 999}, 512, 320) == 273
    assert resolve_spill_free_frames({"foo": 1, "bar": 2}, 512, 320) is None


# ------------------------------------------------------ the Settings table ---
# comfortDisplayTable.test.ts

def _column(key):
    return dict(COMFORT_TABLE_COLUMNS)[key]


def test_both_ltx_families_get_the_same_table_and_others_none():
    assert comfort_table_rows(LIMITS, "ltx25") == comfort_table_rows(LIMITS, "ltx")
    for family in ("", None, "foo", "h3"):
        assert comfort_table_rows(LIMITS, family) == []


def test_cells_of_each_source():
    # The legacy column reads spill_free_frames as served; 896x1152 is absent.
    assert resolve_comfort_cell(LIMITS, "1280x768", None) == 273
    assert resolve_comfort_cell(LIMITS, "896x1152", None) is None
    # A budget column: the served 4bit line 42,840 with factors 32 / 8.
    ltx_4bit = ("ltx", "4bit")
    assert resolve_comfort_cell(LIMITS, "1280x768", ltx_4bit) == 345
    assert resolve_comfort_cell(LIMITS, "1920x1088", ltx_4bit) == 161
    assert resolve_comfort_cell(LIMITS, "2560x1472", ltx_4bit) == 81
    # Clamped to the served frame ceiling.
    assert resolve_comfort_cell(LIMITS, "512x320", ltx_4bit) == 481


def test_budget_cell_picks_its_row_by_requires_not_by_position():
    limits = limits_with(comfort_budgets={"ltx": {
        "spatial_factor": 32, "temporal_factor": 8, "rows": [
            {"requires": {"weight_class": "4bit", "attention_backend": "sdpa"},
             "single_budget": 10000, "chain_budget": 10000},
            {"requires": {"weight_class": "8bit"}, "single_budget": 11000,
             "chain_budget": 11000},
            {"requires": {"weight_class": "4bit", **_LTX_ALL_ON},
             "single_budget": 42840, "chain_budget": 42240},
        ]}})
    assert resolve_comfort_cell(limits, "1280x768", ("ltx", "4bit")) == 345


def test_budget_cell_without_a_family_profile_rows_or_a_class_row_is_none():
    assert resolve_comfort_cell(limits_with(comfort_budgets={}), "1280x768",
                                ("ltx", "4bit")) is None
    empty = limits_with(comfort_budgets={"ltx": {"spatial_factor": 32,
                                                 "temporal_factor": 8, "rows": []}})
    assert resolve_comfort_cell(empty, "1280x768", ("ltx", "4bit")) is None
    only_8bit = limits_with(comfort_budgets={"ltx": {
        "spatial_factor": 32, "temporal_factor": 8,
        "rows": [{"requires": {"weight_class": "8bit"}, "single_budget": 32640,
                  "chain_budget": 32384}]}})
    assert resolve_comfort_cell(only_8bit, "1280x768", ("ltx", "4bit")) is None
    # Every budget column of the shipped table, with an empty served table.
    for key, source in COMFORT_TABLE_COLUMNS[1:]:
        assert resolve_comfort_cell(limits_with(comfort_budgets={}), "1280x768",
                                    source) is None, key


def test_the_table_shape_is_the_webui_one():
    assert COMFORT_TABLE_ROWS == ("512x320", "960x576", "896x1152", "1280x768",
                                  "1920x1088", "2560x1472")
    assert COMFORT_TABLE_COLUMNS == (
        ("comfort_col_ltx_default", None),
        ("comfort_col_ltx_4bit", ("ltx", "4bit")),
        ("comfort_col_ltx_8bit", ("ltx", "8bit")),
        ("comfort_col_ltx_q6k", ("ltx", "q6k")),
        ("comfort_col_ltx25_4bit", ("ltx25", "4bit")),
        ("comfort_col_ltx25_8bit", ("ltx25", "8bit")),
        ("comfort_col_ltx25_q6k", ("ltx25", "q6k")),
    )


def test_each_served_line_at_1280x768_and_1920x1088():
    expected_1280 = {"comfort_col_ltx_8bit": 265, "comfort_col_ltx_4bit": 345,
                     "comfort_col_ltx_q6k": 353, "comfort_col_ltx25_8bit": 313,
                     "comfort_col_ltx25_4bit": 377, "comfort_col_ltx25_q6k": 353,
                     "comfort_col_ltx_default": 273}
    for key, frames in expected_1280.items():
        assert resolve_comfort_cell(LIMITS, "1280x768", _column(key)) == frames, key
    assert resolve_comfort_cell(LIMITS, "1920x1088", _column("comfort_col_ltx_8bit")) == 121
    assert resolve_comfort_cell(LIMITS, "1920x1088", _column("comfort_col_ltx25_8bit")) == 145


def test_the_whole_table_as_shown():
    # Every cell: floor(w/32)*floor(h/32) cells, n = floor(budget/cells),
    # 8*(n-1)+1 clamped into [9, 481]; the first column as served.
    assert comfort_table_rows(LIMITS, "ltx") == [
        ["512x320", "481", "481", "481", "481", "481", "481", "481"],
        ["960x576", "481", "481", "473", "481", "481", "481", "481"],
        ["896x1152", "—", "329", "249", "329", "361", "297", "337"],
        ["1280x768", "273", "345", "265", "353", "377", "313", "353"],
        ["1920x1088", "161", "161", "121", "161", "177", "145", "161"],
        ["2560x1472", "81", "81", "57", "81", "89", "73", "81"],
    ]


def test_settings_table_component_and_headers():
    demo = build_ui(_BASE, api_key=None)
    (table,) = [c for c in demo.lang_switch_outputs[-1:]]
    assert isinstance(table, gr.Dataframe)
    en = LABELS["en"]
    assert table.headers == [en["col_res"], "2.3 4-bit default", "2.3 4-bit all on",
                             "2.3 8-bit", "2.3 Q6_K all on", "2.5 4-bit", "2.5 8-bit",
                             "2.5 Q6_K"]
    assert demo.switch_language("en", {})[-1]["headers"] == table.headers


# ------------------------------------------------- the Generate tab's line ---

_GRID = {"step": 8, "offset": 1, "min": 9, "max": 481}


def _ltx_frames(family="ltx", weight_class="4bit", accel_fields=None, w=1280, h=768,
                limits=LIMITS, grid=_GRID):
    return single_ltx_comfort_frames(limits, family, weight_class,
                                     fields() if accel_fields is None else accel_fields,
                                     w, h, grid)


def test_line_takes_the_matched_row_else_the_legacy_table():
    # useGenerationForm.ts: the row's line when one matches...
    assert _ltx_frames() == 345
    assert _ltx_frames(weight_class="8bit", accel_fields=fields(DEFAULTS)) == 265
    assert _ltx_frames(family="ltx25", accel_fields=fields(DEFAULTS)) == 377
    # ...the spill_free_frames table otherwise (exact, then the nearest area).
    assert _ltx_frames(accel_fields=fields(DEFAULTS)) == 273
    assert _ltx_frames(accel_fields=fields(DEFAULTS), w=1344, h=768) == 273
    assert _ltx_frames(accel_fields=fields(DEFAULTS), w=1920, h=1080) == 161
    assert _ltx_frames(family="ltx25", weight_class="") == 273
    # Before GET /models names the family: the shim, then the legacy table.
    assert _ltx_frames(family="", weight_class="") == 361
    assert _ltx_frames(family="", weight_class="", accel_fields=fields(DEFAULTS)) == 273


def test_line_is_none_off_the_ltx_tables_or_without_an_answer():
    assert _ltx_frames(family="h3") is None
    assert _ltx_frames(family="wan") is None
    assert _ltx_frames(w=None) is None
    assert _ltx_frames(w="") is None
    no_legacy = limits_with(spill_free_frames={})
    assert _ltx_frames(accel_fields=fields(DEFAULTS), limits=no_legacy) is None
    assert _ltx_frames(limits=None, accel_fields=fields(DEFAULTS)) is None


@pytest.mark.parametrize("w,h", [
    (0, 768),
    (1280, 0),
    (0, 0),
    (-64, 768),
    (1280, -64),
    (-64, -64),
    (True, 768),
    (1280, False),
    (True, True),
    (False, False),
])
def test_line_is_none_for_non_positive_or_bool_dimensions(w, h):
    # Both matched-row (comfort_budgets) and fallback (spill_free_frames) paths
    # must return None for 0, negative (one or both), and bool dimensions.
    assert _ltx_frames(w=w, h=h) is None
    assert _ltx_frames(accel_fields=fields(DEFAULTS), w=w, h=h) is None


def test_line_is_bounded_by_the_grid_and_the_served_frame_ceiling():
    assert _ltx_frames(family="ltx25", w=512, h=320) == 481
    assert _ltx_frames(family="ltx25", w=512, h=320,
                       limits=limits_with(max_num_frames=241)) == 241
    assert _ltx_frames(family="ltx25", w=8192, h=8192) == 9


LTX_SCOPE = {"engine_family": "ltx", "constraints": {
    "num_frames": {"step": 8, "offset": 1, "min": 9, "max": 481},
    "dimension_multiple": 64, "frame_rate": {"min": 1, "max": 60}, "sampling": None}}
H3_SCOPE = {"engine_family": "h3", "constraints": {
    "num_frames": {"step": 17, "offset": 5, "min": 22, "max": 481},
    "dimension_multiple": 32, "frame_rate": {"min": 24, "max": 24},
    "sampling": {
        "num_inference_steps": {"min": 1, "max": 50, "step": 1, "default": 20},
        "shift_video": {"min": 1, "max": 20, "step": 0.1, "default": 12},
        "shift_audio": {"min": 1, "max": 20, "step": 0.1, "default": 3},
    }}}
ENGINE_4BIT = {"engine_family": "ltx", "engine_label": "LTX 2.3", "weight_class": "4bit",
               "sage_available": None, "prefetch_available": None}


@pytest.fixture(scope="module")
def demo():
    return build_ui(_BASE, api_key=None)


def _line(demo, w=1280, h=768, nf=345, scope=LTX_SCOPE, engine=ENGINE_4BIT, lang="en",
          accel=ALL_ON):
    return demo.on_gen_ltx_comfort(w, h, nf, {"limits": LIMITS}, scope, engine, lang, *accel)


def test_handler_shows_the_line_and_the_warning_past_it(demo):
    assert _line(demo) == {"__type__": "update", "value": "Comfort-limit guide: 345 frames",
                           "visible": True}
    assert _line(demo, nf=353)["value"] == (
        "Comfort-limit guide: 345 frames — **Beyond this point generation still works "
        "but becomes much slower.**")
    assert _line(demo, nf=353, lang="ja")["value"] == (
        "快適上限の目安: 345フレーム — **これを超えても生成は可能ですが、大幅に低速化します。**")
    # The acceleration settings and the weight class pick the row.
    assert _line(demo, nf=257, accel=DEFAULTS)["value"] == "Comfort-limit guide: 273 frames"
    assert _line(demo, nf=257, engine=dict(ENGINE_4BIT, weight_class="8bit"),
                 accel=DEFAULTS)["value"] == "Comfort-limit guide: 265 frames"


def test_handler_folds_the_server_availability_in(demo):
    # sage not installed -> runs as sdpa; prefetch unavailable -> keep-resident
    # off: either way the all-on 4bit row no longer matches.
    for engine in (dict(ENGINE_4BIT, sage_available=False),
                   dict(ENGINE_4BIT, prefetch_available=False)):
        assert _line(demo, nf=257, engine=engine)["value"] == "Comfort-limit guide: 273 frames"
    # Before GET /models / GET /status: the State is empty.
    assert _line(demo, engine={}, scope={"engine_family": "", "constraints":
                                         LTX_SCOPE["constraints"]})["value"] == \
        "Comfort-limit guide: 361 frames"


def test_handler_hides_the_line_on_h3_where_the_h3_line_shows(demo):
    hidden = {"__type__": "update", "value": "", "visible": False}
    assert _line(demo, scope=H3_SCOPE) == hidden
    no_kf = [False, None] * 10
    h3_args = (1280, 768, 345, {"limits": LIMITS})
    weights = {"transformer_role": None, "transformer_quant_class": None}
    # At most one of the two lines shows, on either family.
    for scope in (LTX_SCOPE, H3_SCOPE):
        shown = [_line(demo, scope=scope)["visible"],
                 demo.on_gen_comfort(*h3_args, scope, weights, "en", False, None, None,
                                     None, None, *no_kf)["visible"]]
        assert shown.count(True) == 1, scope["engine_family"]


def test_line_wiring(demo):
    en = LABELS["en"]
    # It sits right after the H3 line under the Generate button.
    h3_md, md, _notices = _generate_lines(demo)
    dep, call = _live(demo, h3_md, md)
    size = [next(c for c in dep.inputs if getattr(c, "elem_id", None) == name)
            for name in ("gen_width", "gen_height", "gen_num_frames")]
    config = next(c for c in dep.inputs if isinstance(c, gr.State) and c.value == {})
    engine, scope = next(d for d in demo.fns.values() if getattr(d.fn, "__name__", "")
                         == "refresh_model_dropdowns").outputs[5:7]
    # The six acceleration controls, in effective_acceleration_fields' order.
    accel = [next(c for c in dep.inputs if getattr(c, "label", None) == en[key]) for key in (
        "accel_lbl_attention", "accel_lbl_prefetch", "accel_lbl_keep_resident",
        "accel_lbl_fused_dequant", "accel_lbl_vae", "accel_lbl_keep_resident_embeddings")]
    inputs = [*size, config, scope, engine, _lang_state(demo), *accel]
    # Rerun on every input's change: size, frames, config, scope, engine,
    # language and the six controls, and what the wiring's other lines read.
    assert set(inputs) <= set(dep.inputs)
    assert set(dep.targets) == {(c._id, "change") for c in dep.inputs}
    # Each value arrives as the argument it is; the H3 line stays hidden.
    for lang, nf, values in (("en", 345, ALL_ON), ("ja", 353, ALL_ON), ("en", 257, DEFAULTS)):
        h3_line, line = call(dict(zip(inputs, (1280, 768, nf, {"limits": LIMITS}, LTX_SCOPE,
                                               ENGINE_4BIT, lang, *values))))
        assert line == _line(demo, nf=nf, lang=lang, accel=values) and line["visible"] is True
        assert h3_line["visible"] is False
    # The Duration readout comes first in the same wiring.
    fps = next(c for c in dep.inputs if getattr(c, "label", None) == en["lbl_fps"])
    _same_dep, seconds = _live(demo, dep.outputs[0])
    assert seconds({size[2]: 257, fps: 24}) == "10.71s"
