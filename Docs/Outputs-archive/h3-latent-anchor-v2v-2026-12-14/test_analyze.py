r"""``analyze`` の判定の決まり（計画 §1・§4.5・§4.6・§5.5）の CPU の試験。合成した数字だけを使う。

    .venv-engine-h3\Scripts\python.exe -I -B Docs\Outputs-archive\h3-latent-anchor-v2v-2026-12-14\test_analyze.py
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402
import v2v_common as VC  # noqa: E402


def _win(r_mu: float, r_sigma: float = 0.1, d_mu: float | None = None) -> dict:
    return {"R_mu": r_mu, "R_sigma": r_sigma, "D_mu": r_mu * 0.05 if d_mu is None else d_mu, "D_sigma": 0.001,
            "signed_mean_ln_sigma": -0.004, "n_over_ln1p2": 0, "D_sigma_spatial": 0.001}


def _meas(run: str, p2: dict, p1: dict, d2: float = 0.1, extra_paths: dict | None = None) -> dict:
    """p2 / p1: 窓 → R_mu（A_ref・A_blk・B6。H7・A_b0 は 0）。"""
    def path(rs: dict, rsig: dict | None = None) -> dict:
        wins = {w: _win(rs.get(w, 0.0), (rsig or {}).get(w, 0.1)) for w in VC.WINDOWS_A}
        return {"windows": wins, "d2_sim": {"R_mu": d2, "R_sigma": 0.2}}
    paths = {"P2": path(p2.get("mu", p2), p2.get("sigma")), "P1": path(p1)}
    for k, v in (extra_paths or {}).items():
        paths[k] = path(v)
    return {"run": run, "paths": paths, "d2_reference_dit_head": {"R_mu": 0.05}}


def _three(p2, p1, **kw):
    return {r: _meas(r, p2, p1, **kw) for r in VC.STAGE1_RUNS}


# --------------------------------------------------------------------------- #
# 小さな決まり
# --------------------------------------------------------------------------- #

def test_d2_verdict_edges_and_extra():
    assert A.d2_verdict(0.2499) == "include"
    assert A.d2_verdict(0.25) == "hold"
    assert A.d2_verdict(0.5) == "hold"
    assert A.d2_verdict(0.51) == "exclude"
    assert A.d2_verdict(0.3, extra=0.1) == "include"
    assert A.d2_verdict(0.55, extra=0.1) == "hold"
    assert A.d2_verdict(None) == "n/a"
    assert A.worst_d2("include", "hold") == "hold"
    assert A.worst_d2("include", "exclude", "hold") == "exclude"
    assert A.worst_d2("n/a", "include") == "include"


def test_surrogate_rule():
    assert A.surrogate_rule(0.1) == "use"
    assert A.surrogate_rule(0.25) == "use_with_error"
    assert A.surrogate_rule(0.5) == "use_with_error"
    assert A.surrogate_rule(0.6) == "stop"


def test_band():
    assert A.band([1.0, 2.0, 3.0], 0.5) == (-1.0, 5.0)        # w = 最大 − 最小 = 2
    lo, hi = A.band([1.0, 1.1, 1.2], 2.0)                       # w = 下限 2
    assert abs(lo - (-1.0)) < 1e-12 and abs(hi - 3.2) < 1e-12


def test_approach_and_sharp():
    assert A.approach(10.0, 12.0, 12.0, as_ratio=False) == 2.0          # C が S に一致: 近づいた
    assert abs(A.approach(12.0, 11.0, 10.0, as_ratio=True) - 0.1) < 1e-12
    assert A.approach(10.0, 8.0, 10.0, as_ratio=False) == -2.0          # 離れた
    assert abs(A.sharp_change(0.2, 0.18) - (-0.1)) < 1e-12


def test_d4_rule():
    assert A.d4_rule([0, 1, 2]) == "keep"
    assert A.d4_rule([0, 6, 1]) == "consult"
    assert A.d4_rule([3, 0, 0]) == "unspecified"
    assert A.d4_rule([]) == "n/a"


# --------------------------------------------------------------------------- #
# Stage a
# --------------------------------------------------------------------------- #

def test_stage_a_all_pass():
    res = A.stage_a_rules(_three({"A_ref": 0.1, "A_blk": 0.2, "B6": 0.15}, {"A_ref": 0.1}))
    assert res["main"]["verdict"] == "pass" and abs(res["main"]["R_mu_max"] - 0.2) < 1e-12
    assert res["D1_row"] == "A_pass" and res["cause"] is None
    assert res["surrogate"]["rule"] == "use" and res["surrogate"]["applied_error_u"] == 0.0
    assert res["stage2_continuations_allowed"] and not res["stage3_i_triggered"]
    assert res["triggers"] == []
    assert res["d2_stage1"]["verdict"] == "include"


def test_stage_a_h7_and_b0_do_not_count():
    m = _three({"A_ref": 0.1, "H7": 0.9, "A_b0": 0.9}, {})
    assert A.stage_a_rules(m)["main"]["verdict"] == "pass"


def test_stage_a_cut_only():
    m = _three({"B6": 0.3}, {"B6": 0.1})
    m["t2v_k0"]["paths"]["P2"]["windows"]["B6"]["R_mu"] = 0.4
    res = A.stage_a_rules(m)
    assert res["main"]["verdict"] == "hold" and res["cause"] == "cut_reencode"
    assert res["D1_row"] == "cut_only_pending_crf12"
    trig = [t for t in res["triggers"] if t.get("path") == "P2crf12"]
    assert trig and trig[0]["runs"] == ["t2v_k0"]
    # 追試が合格 → 範囲を CRF 12 で切る条件つきで合格扱い（D3b）
    m["t2v_k0"]["paths"]["P2crf12"] = {"windows": {w: _win(0.1) for w in VC.WINDOWS_A}, "d2_sim": {"R_mu": 0.1}}
    res = A.stage_a_rules(m)
    assert res["D1_row"] == "pass_with_crf12"
    assert not [t for t in res["triggers"] if t.get("path") == "P2crf12"]
    m["t2v_k0"]["paths"]["P2crf12"]["windows"]["A_ref"]["R_mu"] = 0.3
    assert A.stage_a_rules(m)["D1_row"] == "cut_only_crf12_failed"


def test_stage_a_hold_p1():
    res = A.stage_a_rules(_three({"A_ref": 0.4}, {"A_ref": 0.3}))
    assert res["D1_row"] == "hold_P1" and res["cause"] == "roundtrip_or_mp4"
    assert any(t.get("path") == "P0" for t in res["triggers"])
    assert res["stage3_i_triggered"]
    assert res["surrogate"]["rule"] == "use_with_error"
    # 誤差 = P1 の Dμ_rt の最大 / u（Dμ = 0.3 × 0.05）
    assert abs(res["surrogate"]["applied_error_u"] - 0.3 * 0.05 / VC.U) < 1e-12
    assert res["stage2_continuations_allowed"]


def test_stage_a_fail_p1():
    res = A.stage_a_rules(_three({"A_ref": 0.7}, {"A_blk": 0.6}))
    assert res["main"]["verdict"] == "fail" and res["D1_row"] == "fail_P1"
    assert res["surrogate"]["rule"] == "stop"
    assert not res["stage2_continuations_allowed"] and res["stage2_singles_allowed"]
    assert res["stage3_i_triggered"]


def test_stage_a_sigma_hold():
    p2 = {"mu": {"A_ref": 0.1}, "sigma": {"B6": 0.6}}
    res = A.stage_a_rules(_three(p2, {}))
    assert res["main"]["verdict"] == "pass" and res["main"]["sigma_hold"]
    assert res["D1_row"] == "sigma_hold" and res["stage3_i_triggered"]
    assert any(t.get("mode") == "dit" for t in res["triggers"])
    # Rσ がちょうど 0.5 は保留のきっかけにならない（「0.5 を超える」）
    res = A.stage_a_rules(_three({"mu": {"A_ref": 0.1}, "sigma": {"B6": 0.5}}, {}))
    assert not res["main"]["sigma_hold"]


def test_stage_a_p0_and_p0std_triggers():
    m = _three({"A_ref": 0.4}, {"A_ref": 0.3}, extra_paths={"P0": {"A_ref": 0.3}})
    res = A.stage_a_rules(m)
    assert not any(t.get("path") == "P0" for t in res["triggers"])     # もう測った
    assert any(t.get("path") == "P0std" and t["runs"] == ["v2_marine_k0"] for t in res["triggers"])


def test_stage_a_split_adds_atago():
    m = _three({"A_ref": 0.1}, {})
    m["t2v_k0"]["paths"]["P2"]["windows"]["A_ref"]["R_mu"] = 0.7
    res = A.stage_a_rules(m)
    assert res["split"]
    assert any(t.get("run") == VC.SPLIT_EXTRA_RUN for t in res["triggers"])
    # 合格と保留だけなら割れていない（文字どおり「合格」と「不合格」）
    m["t2v_k0"]["paths"]["P2"]["windows"]["A_ref"]["R_mu"] = 0.3
    assert not A.stage_a_rules(m)["split"]


def test_stage_a_p1pyav_from_stage0():
    res = A.stage_a_rules(_three({"A_ref": 0.1}, {}), {"verdict": {"p1pyav_triggered": True}})
    assert any(t.get("path") == "P1pyav" for t in res["triggers"])


def test_stage_a_d2():
    m = _three({"A_ref": 0.1}, {}, d2=0.3)
    m["s00_none"]["paths"]["P2"]["d2_sim"]["R_mu"] = 0.6
    res = A.stage_a_rules(m)
    assert res["d2_stage1"]["max"] == 0.6 and res["d2_stage1"]["verdict"] == "exclude"


# --------------------------------------------------------------------------- #
# Stage b
# --------------------------------------------------------------------------- #

def _mb(kind: str, cap: int, d2u: float) -> dict:
    return {"kind": kind, "what_if": {"n_contrast_cap": cap}, "d2": {"R_mu_u": d2u}}


def test_stage_b():
    items = {"cont_h3_takao": _mb("h3", 0, 0.1), "cont_h3_marine": _mb("h3", 2, 0.1), "cont_h3_atago": _mb("h3", 1, 0.1),
             "cont_ltx_takao": _mb("ltx", 4, 0.2), "cont_apex": _mb("apex", 9, 0.3),
             "cont_apex_noaccel": _mb("apex_noaccel", 9, 0.9)}
    a = {"surrogate": {"applied_error_u": 0.0}, "d2_stage1": {"max": 0.1}}
    res = A.stage_b_rules(items, a)
    assert res["D4"]["verdict"] == "keep"                        # H3 の対照だけで決める
    assert res["D2"]["stage2_max"] == 0.3 and res["D2"]["verdict"] == "hold"
    assert "cont_apex_noaccel" not in res["D2"]["stage2_per_item_u"]
    a["surrogate"]["applied_error_u"] = 0.1                      # 境目に誤差を足す
    assert A.stage_b_rules(items, a)["D2"]["stage2_verdict"] == "include"
    a["d2_stage1"]["max"] = 0.6                                  # Stage 1 の模擬が除く → 全体も除く
    assert A.stage_b_rules(items, a)["D2"]["verdict"] == "exclude"


# --------------------------------------------------------------------------- #
# Stage c
# --------------------------------------------------------------------------- #

def _sim(kind: str, n: dict, c: dict, s: dict) -> dict:
    return {"kind": kind, "N": n, "C": c, "S": s}


def _px(y, rms, chroma, sharp=0.2):
    return {"y_mean": y, "y_std": rms, "ok_chroma": chroma, "sharp": sharp}


def test_stage_c():
    S = _px(100.0, 50.0, 0.05)
    sims = {
        # 対照: 補正で素材へ少し近づく（e_Y = 1, 2, 3）
        "cont_h3_takao": _sim("h3", _px(103.0, 50.0, 0.05), _px(102.0, 50.0, 0.05), S),
        "cont_h3_marine": _sim("h3", _px(104.0, 50.0, 0.05), _px(102.0, 50.0, 0.05), S),
        "cont_h3_atago": _sim("h3", _px(105.0, 50.0, 0.05), _px(102.0, 50.0, 0.05), S),
        # 帯の中
        "cont_ltx_takao": _sim("ltx", _px(102.0, 50.0, 0.05), _px(101.0, 50.0, 0.05), S),
        # Y が帯の下端（1 − 2 = −1）より下: 補正で 4 離れる
        "cont_ltx_marine": _sim("ltx", _px(100.0, 50.0, 0.05), _px(104.0, 50.0, 0.05), S),
        # シャープネスが帯の外（−30%）
        "cont_ltx_atago": _sim("ltx", _px(102.0, 50.0, 0.05), _px(101.0, 50.0, 0.05, sharp=0.14), S),
        "cont_apex": _sim("apex", _px(102.0, 50.0, 0.05), _px(101.0, 50.0, 0.05), S),
        "cont_apex_noaccel": _sim("apex_noaccel", _px(100.0, 50.0, 0.05), _px(110.0, 50.0, 0.05), S),
    }
    res = A.stage_c_rules(sims)
    assert res["controls"] == ["cont_h3_atago", "cont_h3_marine", "cont_h3_takao"]
    lo, hi = res["bands_e"]["y_mean"]
    assert (lo, hi) == (-1.0, 5.0)                    # 最小 1・最大 3、w = 2
    assert res["materials"]["cont_ltx_takao"]["verdict"] == "not_hit"
    assert res["materials"]["cont_ltx_marine"]["verdict"] == "hold"
    assert res["materials"]["cont_ltx_marine"]["e_below_band"] == ["y_mean"]
    assert res["materials"]["cont_ltx_atago"]["s_outside_band"]
    assert res["type_conclusion"] == {"ltx": "owner_review", "apex": "not_hit"}
    assert res["owner_blind_review"] == ["cont_ltx_atago", "cont_ltx_marine"]
    assert not res["materials"]["cont_apex_noaccel"]["in_band_rule"]
    assert "cont_apex_noaccel" not in res["owner_blind_review"]
    assert res["owner_control_review"] == []
    assert A.d1_final({"D1_row": "A_pass"}, res).startswith("保留あり")


def test_stage_c_control_self_problem():
    S = _px(100.0, 50.0, 0.05)
    sims = {"cont_h3_takao": _sim("h3", _px(100.0, 50.0, 0.05), _px(103.0, 50.0, 0.05), S),   # e_Y = −3 < −2
            "cont_h3_marine": _sim("h3", _px(101.0, 50.0, 0.05), _px(100.0, 50.0, 0.05), S),
            "cont_h3_atago": _sim("h3", _px(101.0, 50.0, 0.05), _px(100.0, 50.0, 0.05), S),
            "cont_ltx_takao": _sim("ltx", _px(101.0, 50.0, 0.05), _px(100.0, 50.0, 0.05), S)}
    res = A.stage_c_rules(sims)
    assert res["owner_control_review"] == ["cont_h3_takao"]
    assert "源モードそのもの" in A.d1_final({"D1_row": "A_pass"}, res)


def test_d1_final_all_not_hit():
    c = {"type_conclusion": {"ltx": "not_hit", "apex": "not_hit"}, "owner_control_review": []}
    assert A.d1_final({"D1_row": "A_pass"}, c).startswith("方針どおり")
    assert "CRF 12" in A.d1_final({"D1_row": "pass_with_crf12"}, c)
    assert A.d1_final({"D1_row": "fail_P1", "D1_row_text": "x"}, c) == "x"


# --------------------------------------------------------------------------- #
# 2026-12-14 のレビューの指摘（1〜8）と境目
# --------------------------------------------------------------------------- #

def test_p2_pass_with_p1_hold_triggers_p0():                     # 指摘 1
    res = A.stage_a_rules(_three({"A_ref": 0.1}, {"A_ref": 0.3}))
    assert res["main"]["verdict"] == "pass" and res["P1"]["verdict"] == "hold"
    assert any(t.get("path") == "P0" and t["runs"] == list(VC.STAGE1_RUNS) for t in res["triggers"])
    assert res["D1_row"] == "A_pass" and res["stage3_i_triggered"]
    assert res["surrogate"]["rule"] == "use_with_error" and res["stage2_continuations_allowed"]


def test_p2_pass_with_p1_fail_is_fail_p1():                       # 指摘 1
    res = A.stage_a_rules(_three({"A_ref": 0.1}, {"A_ref": 0.6}))
    assert res["D1_row"] == "fail_P1" and res["stage3_i_triggered"]
    assert not res["stage2_continuations_allowed"] and res["stage2_singles_allowed"]
    assert any(t.get("path") == "P0" for t in res["triggers"])
    # P1 がちょうど 0.25 でも P0 を回す（「0.25 以上」）
    res = A.stage_a_rules(_three({"A_ref": 0.1}, {"A_ref": 0.25}))
    assert any(t.get("path") == "P0" for t in res["triggers"])
    res = A.stage_a_rules(_three({"A_ref": 0.1}, {"A_ref": 0.2499}))
    assert not any(t.get("path") == "P0" for t in res["triggers"]) and not res["stage3_i_triggered"]


def test_sigma_hold_picks_run_with_max_r_sigma():                  # 指摘 2
    m = _three({"A_ref": 0.1}, {})
    m["s00_none"]["paths"]["P2"]["windows"]["A_ref"]["R_mu"] = 0.2      # Rμ の最大は s00
    m["t2v_k0"]["paths"]["P2"]["windows"]["B6"]["R_sigma"] = 0.7        # Rσ の最大は t2v
    res = A.stage_a_rules(m)
    assert res["main"]["sigma_hold"] and res["main"]["R_sigma_at"][0] == "t2v_k0"
    t = [x for x in res["triggers"] if x.get("mode") == "dit"][0]
    assert t["runs"] == ["t2v_k0", "v2_marine_k0"]


def test_missing_core_run_is_incomplete():                         # 指摘 4
    m = _three({"A_ref": 0.1}, {})
    del m["t2v_k0"]
    res = A.stage_a_rules(m)
    assert not res["complete"] and res["main"]["verdict"] == "incomplete" and res["D1_row"] == "incomplete"
    assert not res["stage2_continuations_allowed"] and res["missing"] == ["t2v_k0"]
    m = _three({"A_ref": 0.1}, {})
    del m["s00_none"]["paths"]["P1"]
    assert A.stage_a_rules(m)["D1_row"] == "incomplete"
    assert A.d1_final(A.stage_a_rules(m), None) == A._ROW_TEXT["incomplete"]


def test_atago_not_in_maxima():                                    # 指摘 5
    m = _three({"A_ref": 0.1}, {"A_ref": 0.1}, d2=0.1)
    m[VC.SPLIT_EXTRA_RUN] = _meas(VC.SPLIT_EXTRA_RUN, {"A_ref": 0.9}, {"A_ref": 0.9}, d2=0.9)
    res = A.stage_a_rules(m)
    assert res["main"]["verdict"] == "pass" and res["P1"]["verdict"] == "pass"
    assert res["d2_stage1"]["max"] == 0.1 and VC.SPLIT_EXTRA_RUN not in res["d2_stage1"]["per_run"]
    assert abs(res["surrogate"]["error_u"] - 0.1 * 0.05 / VC.U) < 1e-12
    assert res["diagnostic"][VC.SPLIT_EXTRA_RUN]["P2"]["R_mu_max"] == 0.9
    assert res["diagnostic_runs"] == [VC.SPLIT_EXTRA_RUN]


def test_p2crf12_same_run_only():                                  # 指摘 6
    m = _three({"B6": 0.3}, {"B6": 0.1})
    m["t2v_k0"]["paths"]["P2"]["windows"]["B6"]["R_mu"] = 0.4          # 比が最大 = t2v
    m["s00_none"]["paths"]["P2crf12"] = {"windows": {w: _win(0.1) for w in VC.WINDOWS_A}, "d2_sim": {"R_mu": 0.1}}
    res = A.stage_a_rules(m)
    assert res["D1_row"] == "cut_only_pending_crf12" and "P2crf12" not in res
    assert [t["runs"] for t in res["triggers"] if t.get("path") == "P2crf12"] == [["t2v_k0"]]


def test_p2crf12_sigma_hold():                                     # 指摘 8
    m = _three({"B6": 0.3}, {"B6": 0.1})
    m["t2v_k0"]["paths"]["P2"]["windows"]["B6"]["R_mu"] = 0.4          # 比が最大 = t2v
    m["t2v_k0"]["paths"]["P2crf12"] = {"windows": {w: _win(0.1, r_sigma=0.6 if w == "A_blk" else 0.1)
                                                    for w in VC.WINDOWS_A}, "d2_sim": {"R_mu": 0.1}}
    res = A.stage_a_rules(m)
    assert res["P2crf12"]["sigma_hold"] and res["D1_row"] == "sigma_hold_crf12" and res["stage3_i_triggered"]
    assert any(t.get("mode") == "dit" and "t2v_k0" in t["runs"] for t in res["triggers"])
    m["t2v_k0"]["paths"]["P2crf12"]["windows"]["A_blk"]["R_sigma"] = 0.5       # ちょうど 0.5 は保留にしない
    assert A.stage_a_rules(m)["D1_row"] == "pass_with_crf12"


def test_p0std_at_boundary():
    m = _three({"A_ref": 0.4}, {"A_ref": 0.3}, extra_paths={"P0": {"A_ref": 0.3}, "P0std": {"A_ref": 0.25}})
    res = A.stage_a_rules(m)
    assert res["P0std"]["verdict"] == "hold" and res["P0std"]["sol_specific"] is False
    assert not any(t.get("path") == "P0std" for t in res["triggers"])
    m = _three({"A_ref": 0.4}, {"A_ref": 0.3}, extra_paths={"P0": {"A_ref": 0.3}, "P0std": {"A_ref": 0.2499}})
    assert A.stage_a_rules(m)["P0std"]["sol_specific"] is True


def test_read_path_shift_side_by_side():                           # 指摘 7（E2）
    m = _three({"A_ref": 0.1}, {"A_ref": 0.1}, extra_paths={"P1pyav": {"A_ref": 0.15}})
    for r in m:
        m[r]["paths"]["P1pyav"]["windows"]["A_ref"]["signed_mean_ln_sigma"] = -0.010
    sh = A.stage_a_rules(m)["read_path_shift"]
    assert set(sh) == set(VC.STAGE1_RUNS)
    x = sh["t2v_k0"]["A_ref"]
    assert abs(x["R_mu_diff"] - 0.05) < 1e-12 and abs(x["signed_ln_sigma_diff"] - (-0.006)) < 1e-12


def test_stage_b_notes_and_d4_count():                             # 指摘 4・7
    items = {"cont_h3_takao": _mb("h3", 0, 0.1), "cont_h3_marine": _mb("h3", 1, 0.1)}
    a = {"surrogate": {"rule": "use_with_error", "applied_error_u": 0.1}, "d2_stage1": {"max": 0.1},
         "p1_sigma_note": {"s00_none": {"A_ref": -0.01}}, "read_path_shift": {"x": {}}}
    res = A.stage_b_rules(items, a)
    assert res["D4"]["verdict"] == "incomplete"
    assert any("代わりの値の誤差が大きい" in n for n in res["notes"])
    assert res["p1_sigma_note"] == a["p1_sigma_note"] and res["read_path_shift"] == {"x": {}}
    assert A.d4_rule([0, 1]) == "incomplete" and A.d4_rule([7]) == "consult" and A.d4_rule([2, 2, 2]) == "keep"


def _ctrl_sims(e_y=(1.0, 2.0, 3.0), s_c=(0.5, 0.5, 0.5)):
    """H3 の対照 3 本。S の Y = 100、e_Y = N − 100（C = 100）。RMS・クロマは e = 0、s は sharp N=0.5 → C。"""
    S = _px(100.0, 100.0, 0.05)
    return {f"cont_h3_{i}": _sim("h3", _px(100.0 + ey, 100.0, 0.05, 0.5), _px(100.0, 100.0, 0.05, sc), S)
            for i, (ey, sc) in enumerate(zip(e_y, s_c))}


def test_band_edges_inclusive():
    sims = _ctrl_sims(s_c=(0.5, 0.53125, 0.5625))                 # s = 0, 0.0625, 0.125 → 帯 (−0.125, 0.25)
    S = _px(100.0, 100.0, 0.05)
    sims["cont_ltx_lo"] = _sim("ltx", _px(100.0, 100.0, 0.05, 0.5), _px(101.0, 100.0, 0.05, 0.625), S)   # e_Y = −1、s = 0.25
    sims["cont_ltx_hi"] = _sim("ltx", _px(100.0, 100.0, 0.05, 0.5), _px(100.0, 100.0, 0.05, 0.4375), S)  # s = −0.125
    res = A.stage_c_rules(sims)
    assert res["bands_e"]["y_mean"] == (-1.0, 5.0) and res["band_s"] == (-0.125, 0.25)
    assert res["e"]["cont_ltx_lo"]["y_mean"] == -1.0 and res["s"]["cont_ltx_lo"] == 0.25
    assert res["materials"]["cont_ltx_lo"]["verdict"] == "not_hit"       # 下端ちょうど・上端ちょうど
    assert res["materials"]["cont_ltx_hi"]["verdict"] == "not_hit"       # 下端ちょうど


def test_control_guard_at_exact_floor():
    S = _px(100.0, 50.0, 0.05)
    sims = {"cont_h3_a": _sim("h3", _px(100.0, 50.0, 0.05), _px(102.0, 50.0, 0.05), S),     # e_Y = −2（ちょうど）
            "cont_h3_b": _sim("h3", _px(100.0, 50.0, 0.05), _px(100.0, 52.5, 0.05), S),     # e_RMS = −0.05（ちょうど）
            "cont_h3_c": _sim("h3", _px(100.0, 50.0, 0.05), _px(102.0001, 50.0, 0.05), S)}  # e_Y < −2
    res = A.stage_c_rules(sims)
    assert res["e"]["cont_h3_b"]["y_std"] == -0.05
    assert res["owner_control_review"] == ["cont_h3_c"]


def test_y_floor_with_other_spreads():
    S = _px(100.0, 100.0, 0.05)
    sims = _ctrl_sims(e_y=(0.0, 3.0, 5.0))                          # 幅 5 > 下限 2 → 帯 (−5, 10)
    sims["cont_ltx_in"] = _sim("ltx", _px(100.0, 100.0, 0.05, 0.5), _px(104.5, 100.0, 0.05, 0.5), S)
    sims["cont_ltx_out"] = _sim("ltx", _px(100.0, 100.0, 0.05, 0.5), _px(105.5, 100.0, 0.05, 0.5), S)
    res = A.stage_c_rules(sims)
    assert res["bands_e"]["y_mean"] == (-5.0, 10.0)
    assert res["materials"]["cont_ltx_in"]["verdict"] == "not_hit"
    assert res["materials"]["cont_ltx_out"]["e_below_band"] == ["y_mean"]
    sims = _ctrl_sims(e_y=(1.0, 1.25, 1.5))                         # 幅 0.5 < 下限 2 → 帯 (−1, 3.5)
    sims["cont_ltx_in"] = _sim("ltx", _px(100.0, 100.0, 0.05, 0.5), _px(100.5, 100.0, 0.05, 0.5), S)
    sims["cont_ltx_out"] = _sim("ltx", _px(100.0, 100.0, 0.05, 0.5), _px(101.5, 100.0, 0.05, 0.5), S)
    res = A.stage_c_rules(sims)
    assert res["bands_e"]["y_mean"] == (-1.0, 3.5)
    assert res["materials"]["cont_ltx_in"]["verdict"] == "not_hit"
    assert res["materials"]["cont_ltx_out"]["verdict"] == "hold"


def test_ratio_floors_and_division_by_s():
    Sc = _px(100.0, 100.0, 0.05)
    # 対照: e_RMS = 0.01, 0.02, 0.03（S = 100）・e_クロマ = 0.01, 0.02, 0.03（S = 0.05）→ どちらも帯 (−0.04, 0.08)
    sims = {f"cont_h3_{i}": _sim("h3", _px(100.0, 100.0 + k, 0.05 + k * 0.0005, 0.5), _px(100.0, 100.0, 0.05, 0.5), Sc)
            for i, k in enumerate((1.0, 2.0, 3.0))}
    S2 = _px(100.0, 200.0, 0.08)                                     # 素材の S は 200（RMS）・0.08（クロマ）
    sims["cont_ltx_rms_in"] = _sim("ltx", _px(100.0, 200.0, 0.08, 0.5), _px(100.0, 207.0, 0.08, 0.5), S2)    # −0.035
    sims["cont_ltx_rms_out"] = _sim("ltx", _px(100.0, 200.0, 0.08, 0.5), _px(100.0, 209.0, 0.08, 0.5), S2)   # −0.045
    sims["cont_ltx_chr_in"] = _sim("ltx", _px(100.0, 200.0, 0.08, 0.5), _px(100.0, 200.0, 0.0828, 0.5), S2)  # −0.035
    sims["cont_ltx_chr_out"] = _sim("ltx", _px(100.0, 200.0, 0.08, 0.5), _px(100.0, 200.0, 0.0836, 0.5), S2)  # −0.045
    res = A.stage_c_rules(sims)
    for m in ("y_std", "ok_chroma"):
        lo, hi = res["bands_e"][m]
        assert abs(lo - (-0.04)) < 1e-9 and abs(hi - 0.08) < 1e-9, (m, lo, hi)
    assert abs(res["e"]["cont_ltx_rms_in"]["y_std"] - (-0.035)) < 1e-12        # S で割っている（割らなければ −7）
    assert res["materials"]["cont_ltx_rms_in"]["verdict"] == "not_hit"
    assert res["materials"]["cont_ltx_rms_out"]["e_below_band"] == ["y_std"]
    assert res["materials"]["cont_ltx_chr_in"]["verdict"] == "not_hit"
    assert res["materials"]["cont_ltx_chr_out"]["e_below_band"] == ["ok_chroma"]


def test_counts_in_stage_c_and_d1():                               # 指摘 3・4
    S = _px(100.0, 100.0, 0.05)
    ok = lambda kind: _sim(kind, _px(101.0, 100.0, 0.05, 0.5), _px(100.0, 100.0, 0.05, 0.5), S)  # noqa: E731
    sims = _ctrl_sims()
    sims.update({"cont_ltx_takao": ok("ltx"), "cont_ltx_marine": ok("ltx"), "cont_apex": ok("apex")})
    res = A.stage_c_rules(sims)                                     # LTX が 2 本
    assert res["type_conclusion"] == {"ltx": "incomplete", "apex": "not_hit"}
    d1 = A.d1_final({"D1_row": "A_pass"}, res)
    assert not d1.startswith("方針どおり") and "そろっていない" in d1
    sims["cont_ltx_atago"] = ok("ltx")
    del sims["cont_apex"]                                           # APEX が無い
    res = A.stage_c_rules(sims)
    assert res["type_conclusion"] == {"ltx": "not_hit", "apex": "n/a"}
    assert not A.d1_final({"D1_row": "A_pass"}, res).startswith("方針どおり")
    sims["cont_apex"] = ok("apex")
    assert A.d1_final({"D1_row": "A_pass"}, A.stage_c_rules(sims)).startswith("方針どおり")
    del sims["cont_h3_2"]                                           # 対照が 2 本 → 帯を作らない
    res = A.stage_c_rules(sims)
    assert "bands_e" not in res and res["type_conclusion"] == {"ltx": "incomplete", "apex": "incomplete"}
    assert all(j["verdict"] == "incomplete" for j in res["materials"].values())


def _run() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f()
            print(f"PASS {n}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL {n}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_run())
