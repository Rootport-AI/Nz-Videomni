r"""事前に登録した判定の決まり（計画 §1・§3.3・§4.5・§4.6・§5.5）を数字に当てる。CPU だけ。

リポジトリのルートから::

    .venv-engine-h3\Scripts\python.exe -I -B Docs\Outputs-archive\h3-latent-anchor-v2v-2026-12-14\analyze.py --stage a
    ... --stage b      # Stage 2 の測定（measure.py --stage b）のあと
    ... --stage c      # Stage 3 (ii)（c_simulate.py --mode enc）のあと。(i) があればそれも並べる

入力（すべて Docs/.../ の JSON）: stage0/readpath.json、stage1/measure_a_<run>.json、stage2/measure_b_<続き>.json・
requests/manifest.json、stage3/sim_enc_<続き>.json・sim_dit_<run>.json。
出力: stage1/analyze_a.json・summary_a.md、stage2/analyze_b.json・summary_b.md、stage3/analyze_c.json・summary_c.md。

判定の関数（``*_rules`` と小さな関数）は副作用が無く、``test_analyze.py`` が試す。境目の扱い（計画の表のとおり）:
比は 0.25 未満 = pass、0.25 以上 0.5 以下 = hold、0.5 を超える = fail。D2 も同じ（include / hold / exclude）。

本数の決まり（2026-12-14 のレビューの指摘 4・5 と監督の裁定）: Stage 1 の主判定・P1 の最大・誤差 u・D2 は
``STAGE1_RUNS`` の 3 本（P1・P2 がそろうこと）だけで取る。割れたときに足す v2_atago_k0 は最大に入れず、診断として別に
報告する。帯と D4 の keep は H3 の対照 3 本、LTX の結論は LTX 3 本が要る。足りなければ判定せず ``incomplete``。
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse  # noqa: E402
import glob  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2v_common as VC  # noqa: E402

S0 = VC.SMALL / "stage0"
S1 = VC.SMALL / "stage1"
S2 = VC.SMALL / "stage2"
S3 = VC.SMALL / "stage3"

#: §5.5 の帯の下限: Y はコード値 2、比のもの（RMS コントラスト・クロマ・シャープネスの変化）は 5%
FLOOR = {"y_mean": 2.0, "y_std": 0.05, "ok_chroma": 0.05}
S_FLOOR = 0.05
#: e_m の指標（Y はコード値、残りは S に対する比）
E_METRICS = ("y_mean", "y_std", "ok_chroma")
_ORDER = {"include": 0, "hold": 1, "exclude": 2}
INCOMPLETE = "incomplete"
#: 計画が名指しする本数
N_CONTROLS = 3
N_LTX = 3
N_APEX = 1
#: P0std を回す実行（§4.2）
P0STD_RUN = "v2_marine_k0"


# --------------------------------------------------------------------------- #
# 小さな決まり
# --------------------------------------------------------------------------- #

def ratio_verdict(r) -> str:
    return VC.ratio_verdict(r)


def d2_verdict(r, extra: float = 0.0) -> str:
    """§1 の D2: 比が 0.25 未満なら含める、0.25〜0.5 は保留、0.5 を超えたら除く。``extra`` は §4.5 の
    「D2 の境目に P1 の誤差（u で表した値）を足す」分（代わりの値を使う Stage 2 の値にだけ足す）。"""
    if r is None or not math.isfinite(float(r)):
        return "n/a"
    r = float(r)
    if r < VC.R_LO + extra:
        return "include"
    if r <= VC.R_HI + extra:
        return "hold"
    return "exclude"


def worst_d2(*verdicts: str) -> str:
    vs = [v for v in verdicts if v in _ORDER]
    return max(vs, key=lambda v: _ORDER[v]) if vs else "n/a"


def surrogate_rule(p1_max) -> str:
    """§4.5「Stage 2 での代わりの値」: P1 の Rμ の最大 → use / use_with_error / stop（§11.2: stop でも素材は作る）。"""
    v = ratio_verdict(p1_max)
    return {"pass": "use", "hold": "use_with_error", "fail": "stop"}.get(v, "n/a")


def band(values, floor: float) -> tuple[float, float]:
    """§5.5 の帯: w = max(最大 − 最小, 下限)、帯 = [最小 − w, 最大 + w]。"""
    vals = [float(v) for v in values]
    if not vals:
        raise ValueError("帯を作る値がありません")
    lo, hi = min(vals), max(vals)
    w = max(hi - lo, float(floor))
    return lo - w, hi + w


def approach(n: float, c: float, s: float, as_ratio: bool) -> float:
    """§5.5 の近づき e_m = |N − S| − |C − S|（正なら補正で素材に近づいた）。比のものは S で割る。"""
    e = abs(float(n) - float(s)) - abs(float(c) - float(s))
    return e / float(s) if as_ratio else e


def sharp_change(n: float, c: float) -> float:
    """§5.5 のシャープネスの変化 s = (C − N) / N。"""
    return (float(c) - float(n)) / float(n)


def d4_rule(cap_hits_h3: list[int], required: int = N_CONTROLS) -> str:
    """§5.5 の D4: H3 の対照の「補正したら」で、濃さの上限に当たるチャンネルが 3 本とも 2 以下なら keep。
    どれかが 6 以上なら consult。その間（最大が 3〜5）は計画に決まりが無い → unspecified（数字を添えてオーナーへ）。
    keep には対照が ``required`` 本要る。足りなければ consult（6 以上があれば）か incomplete。"""
    hits = [int(h) for h in cap_hits_h3]
    if any(h >= 6 for h in hits):
        return "consult"
    if len(hits) < required:
        return INCOMPLETE if hits else "n/a"
    if all(h <= 2 for h in hits):
        return "keep"
    return "unspecified"


def type_conclusion(verdicts: list[str], required: int) -> str:
    """種類ごとの結論（§5.5）: 保留が 1 本でもあればオーナーの目視。「当たらない」は ``required`` 本すべてが
    not_hit のときだけ。足りなければ incomplete（何も無ければ n/a）。"""
    if any(v == "hold" for v in verdicts):
        return "owner_review"
    if len(verdicts) >= required and all(v == "not_hit" for v in verdicts):
        return "not_hit"
    return INCOMPLETE if verdicts else "n/a"


# --------------------------------------------------------------------------- #
# Stage a（§4.5・§4.6・§1 の D1 の表）
# --------------------------------------------------------------------------- #

def _rmax(meas: dict, path: str, key: str = "R_mu", windows=VC.MAIN_WINDOWS, runs=None):
    runs = sorted(meas) if runs is None else runs
    vals = [(float(meas[r]["paths"][path]["windows"][w][key]), r, w)
            for r in runs if r in meas and path in meas[r].get("paths", {}) for w in windows]
    return max(vals) if vals else None


def read_path_shift(meas: dict) -> dict:
    """E2（§11.3、案 a）: 読み込みの道の違い（P1pyav − P1）を実行 × 主な窓ごとに並べる。報告だけ。

    Rμ・Rσ・符号つき ln σ の差（P1pyav − P1、どちらも DiT が相手）と、二つの enc 統計どうしの直接の差
    （P1 を ′ にした Dμ・Dσ と、1 クリップ分のずれで割った比）。"""
    out = {}
    for r in sorted(meas):
        ps = meas[r].get("paths", {})
        if "P1" not in ps or "P1pyav" not in ps:
            continue
        dmu, dsg = VC.DRIFT[r]["D_mu"], VC.DRIFT[r]["D_sigma"]
        row = {}
        for w in VC.MAIN_WINDOWS:
            a, b = ps["P1pyav"]["windows"][w], ps["P1"]["windows"][w]
            x = {"R_mu_P1": float(b["R_mu"]), "R_mu_P1pyav": float(a["R_mu"]),
                 "R_mu_diff": float(a["R_mu"]) - float(b["R_mu"]),
                 "R_sigma_diff": float(a["R_sigma"]) - float(b["R_sigma"]),
                 "signed_ln_sigma_diff": float(a["signed_mean_ln_sigma"]) - float(b["signed_mean_ln_sigma"])}
            if "enc_stats" in a and "enc_stats" in b:
                c = VC.compare(VC.stats_from_json(a["enc_stats"]), VC.stats_from_json(b["enc_stats"]))
                x.update(direct_D_mu=c["D_mu"], direct_R_mu=c["D_mu"] / dmu, direct_D_sigma=c["D_sigma"],
                         direct_R_sigma=c["D_sigma"] / dsg, direct_signed_mean_ln_sigma=c["signed_mean_ln_sigma"])
            row[w] = x
        out[r] = row
    return out


#: チャンネルの表の印（報告だけ、監督の指示 2026-12-14）: |Δμ/σ_dit| がこれを超えるチャンネル
CH_FLAG = 0.3
CH_WINDOWS = ("A_ref", "B6")


def channel_report(meas: dict) -> dict:
    """実行 × 経路 × 窓（A_ref・B6）ごとのチャンネル別の表（報告だけ。判定には使わない）:
    Δμ_c/σ_dit,c、Δμ_c（潜在の単位）、σ_dit,c、σ_enc,c、ln(σ_enc/σ_dit)。|Δμ/σ| > 0.3 に印。
    窓ごとに、印のチャンネルと符号がどの実行・経路でも繰り返すか（中身によらない偏りか）をまとめる。"""
    tables: dict = {}
    for r in sorted(meas):
        for p, pr in meas[r].get("paths", {}).items():
            for w in CH_WINDOWS:
                if w not in pr["windows"] or "enc_stats" not in pr["windows"][w] or w not in meas[r].get("dit_stats", {}):
                    continue
                e, d = pr["windows"][w]["enc_stats"], meas[r]["dit_stats"][w]
                rows = []
                for c in range(len(d["mu"])):
                    dm = float(e["mu"][c]) - float(d["mu"][c])
                    rows.append({"c": c, "dmu_over_sigma": dm / float(d["sigma"][c]), "dmu": dm,
                                 "sigma_dit": float(d["sigma"][c]), "sigma_enc": float(e["sigma"][c]),
                                 "ln_sigma_ratio": math.log(float(e["sigma"][c]) / float(d["sigma"][c])),
                                 "flag": abs(dm / float(d["sigma"][c])) > CH_FLAG})
                tables.setdefault(w, {}).setdefault(r, {})[p] = rows
    summary = {}
    for w, by_run in tables.items():
        combos = [(r, p, rows) for r, ps in by_run.items() for p, rows in ps.items()]
        if not combos:
            continue
        n_ch = len(combos[0][2])
        per_ch = []
        for c in range(n_ch):
            vals = [rows[c]["dmu_over_sigma"] for _, _, rows in combos]
            flags = sum(1 for _, _, rows in combos if rows[c]["flag"])
            per_ch.append({"c": c, "min": min(vals), "max": max(vals), "flagged_in": flags, "of": len(combos),
                           "same_sign_everywhere": all(v > 0 for v in vals) or all(v < 0 for v in vals)})
        always = [x["c"] for x in per_ch if x["flagged_in"] == len(combos)]
        summary[w] = {"combos": [f"{r}/{p}" for r, p, _ in combos], "per_channel": per_ch,
                      "flagged_in_every_combo": always,
                      "flagged_any": [x["c"] for x in per_ch if x["flagged_in"] > 0],
                      "flagged_every_combo_same_sign": [c for c in always if per_ch[c]["same_sign_everywhere"]]}
    return {"flag_threshold": CH_FLAG, "tables": tables, "summary": summary}


def channel_md(rep: dict) -> str:
    L = ["# チャンネル別の表（enc − DiT、報告だけ）", "",
         f"Δμ/σ = (μ_enc − μ_dit) / σ_dit。印 * は |Δμ/σ| > {rep['flag_threshold']}。ln σ = ln(σ_enc/σ_dit)。", ""]
    for w, s in rep["summary"].items():
        L += [f"## 窓 {w}: まとめ（{len(s['combos'])} 組: {', '.join(s['combos'])}）", "",
              f"- どの組でも印: {s['flagged_in_every_combo']}（そのうち符号もすべて同じ: {s['flagged_every_combo_same_sign']}）。",
              f"- どこかで印: {s['flagged_any']}。", "",
              "| c | Δμ/σ の最小 | 最大 | 印の数 | 符号がすべて同じ |", "|---|---|---|---|---|"]
        for x in s["per_channel"]:
            L.append(f"| {x['c']} | {x['min']:+.3f} | {x['max']:+.3f} | {x['flagged_in']}/{x['of']} | {x['same_sign_everywhere']} |")
        L.append("")
    for w, by_run in rep["tables"].items():
        for r, ps in by_run.items():
            for p, rows in ps.items():
                L += [f"### {w} / {r} / {p}", "", "| c | Δμ/σ_dit | Δμ | σ_dit | σ_enc | ln σ |", "|---|---|---|---|---|---|"]
                for x in rows:
                    L.append(f"| {x['c']}{' *' if x['flag'] else ''} | {x['dmu_over_sigma']:+.3f} | {x['dmu']:+.4f} | "
                             f"{x['sigma_dit']:.4f} | {x['sigma_enc']:.4f} | {x['ln_sigma_ratio']:+.4f} |")
                L.append("")
    return "\n".join(L)


def _run_summary(rec: dict) -> dict:
    """診断用（足した実行）: 経路ごとの主な窓の Rμ・Rσ の最大と D2。最大には入れない。"""
    out = {}
    for p, pr in rec.get("paths", {}).items():
        rm = max(float(pr["windows"][w]["R_mu"]) for w in VC.MAIN_WINDOWS)
        rs = max(float(pr["windows"][w]["R_sigma"]) for w in VC.MAIN_WINDOWS)
        out[p] = {"R_mu_max": rm, "R_sigma_max": rs, "verdict": ratio_verdict(rm),
                  "d2_R_mu": float((pr.get("d2_sim") or {}).get("R_mu", float("nan")))}
    return out


_ROW_TEXT = {
    "incomplete": "Stage 1 の 3 本（P1・P2）がそろっていない → 判定しない",
    "A_pass": "仮説A 合格。D1 は仮説B（Stage 3 (ii)）しだい",
    "sigma_hold": "Rμ は合格だが Rσ だけが 0.5 を超える → σ の保留。Stage 3 (i) で見え方を確かめ、オーナーが決める",
    "cut_only_pending_crf12": "P1 は合格、原因は切り出しの再エンコード → P2crf12 の追試待ち",
    "pass_with_crf12": "P2crf12 が合格 → 範囲を CRF 12 で切ることを条件に「合格」と同じ扱い（D3b）",
    "sigma_hold_crf12": "P2crf12 は Rμ で合格だが Rσ が 0.5 を超える → σ の保留（CRF 12 の条件つき）。"
                        "Stage 3 (i) で見え方を確かめ、オーナーが決める",
    "cut_only_crf12_failed": "P2crf12 も合格しない → オーナーに相談",
    "hold_P1": "P1 の Rμ が 0.25〜0.5 → P0 で原因を分け、Stage 3 (i) で見え方を確かめ、オーナーが決める",
    "fail_P1": "P1 でも Rμ が 0.5 を超える → 方針どおりには作らない。P0 と Stage 3 (i) を添えて代わりの案をオーナーへ。"
               "続きは作らない（素材は作る、§11.2）",
}


def stage_a_rules(meas: dict, stage0: dict | None = None) -> dict:
    """Stage 1 の数字 → 主判定・分解・条件つきの経路・D1 の表の行・Stage 2 の扱い・D2（H3 の模擬）。

    ``meas``: 実行名 → measure_a の JSON（``paths[経路].windows[窓].R_mu / R_sigma / D_mu``、``paths[経路].d2_sim``）。
    最大はすべて ``STAGE1_RUNS`` の 3 本だけで取る（足した実行は ``diagnostic`` に別に並べる）。"""
    core = list(VC.STAGE1_RUNS)
    extra_runs = sorted(r for r in meas if r not in core)
    missing = [r for r in core if r not in meas or "P1" not in meas[r].get("paths", {})
               or "P2" not in meas[r].get("paths", {})]
    out: dict = {"runs": sorted(meas), "core_runs": core, "diagnostic_runs": extra_runs, "missing": missing,
                 "triggers": [], "notes": [], "read_path_shift": read_path_shift(meas),
                 "diagnostic": {r: _run_summary(meas[r]) for r in extra_runs}}
    if missing:
        out.update(complete=False, D1_row="incomplete", D1_row_text=_ROW_TEXT["incomplete"],
                   main={"verdict": INCOMPLETE}, P1={"verdict": INCOMPLETE}, cause=None,
                   stage3_i_triggered=False, stage2_continuations_allowed=False, stage2_singles_allowed=True,
                   surrogate={"rule": "n/a", "error_u": None, "applied_error_u": 0.0},
                   d2_stage1={"per_run": {}, "max": None, "verdict": "n/a", "reference_dit_head": {}})
        out["notes"].append(f"Stage 1 の実行が足りない: {missing}")
        return out
    out["complete"] = True
    p2 = _rmax(meas, "P2", runs=core)
    p1 = _rmax(meas, "P1", runs=core)
    p2s = _rmax(meas, "P2", "R_sigma", runs=core)
    p1s = _rmax(meas, "P1", "R_sigma", runs=core)
    verdict = ratio_verdict(p2[0])
    p1v = ratio_verdict(p1[0])
    sigma_hold = verdict == "pass" and p2s[0] > VC.R_HI
    out["main"] = {"R_mu_max": p2[0], "at": [p2[1], p2[2]], "verdict": verdict,
                   "R_sigma_max": p2s[0], "R_sigma_at": [p2s[1], p2s[2]], "sigma_hold": sigma_hold}
    out["P1"] = {"R_mu_max": p1[0], "at": [p1[1], p1[2]], "verdict": p1v, "R_sigma_max": p1s[0],
                 "R_sigma_at": [p1s[1], p1s[2]]}
    # 実行ごと（3 本で結論が割れたら v2_atago_k0 を足す。§4.1: どれかが合格し、どれかが不合格）
    per_run = {r: ratio_verdict(max(float(meas[r]["paths"]["P2"]["windows"][w]["R_mu"]) for w in VC.MAIN_WINDOWS))
               for r in core}
    out["per_run_P2"] = per_run
    split = "pass" in per_run.values() and "fail" in per_run.values()
    out["split"] = split
    p1pyav_wanted = bool(stage0 is not None and (stage0.get("verdict") or {}).get("p1pyav_triggered"))
    if split and VC.SPLIT_EXTRA_RUN not in meas:
        out["triggers"].append({"what": "add_run", "run": VC.SPLIT_EXTRA_RUN,
                                "paths": ["P1", "P2"] + (["P1pyav"] if p1pyav_wanted else []),
                                "why": "3 本で結論が割れた（§4.1）。診断として別に報告し、最大には入れない（監督の裁定）"})
    if p1pyav_wanted:
        need = [r for r in core if "P1pyav" not in meas[r]["paths"]]
        if need:
            out["triggers"].append({"what": "path", "path": "P1pyav", "runs": need,
                                    "why": "Stage 0 で A−B の平均の差が 0.5 以上（§4.2）"})
    # P0（§4.2）: P1 の Rμ の最大が 0.25 以上なら、P2 の判定にかかわらず回す
    if p1[0] >= VC.R_LO:
        need = [r for r in core if "P0" not in meas[r]["paths"]]
        if need:
            out["triggers"].append({"what": "path", "path": "P0", "runs": need,
                                    "why": "P1 の Rμ の最大が 0.25 以上（§4.2）"})
    p0 = _rmax(meas, "P0", runs=core)
    if p0 is not None:
        out["P0"] = {"R_mu_max": p0[0], "at": [p0[1], p0[2]], "verdict": ratio_verdict(p0[0]),
                     "runs_measured": [r for r in core if "P0" in meas[r]["paths"]]}
        if p0[0] >= VC.R_LO and not (P0STD_RUN in meas and "P0std" in meas[P0STD_RUN]["paths"]):
            out["triggers"].append({"what": "path", "path": "P0std", "runs": [P0STD_RUN],
                                    "why": "P0 の Rμ の最大が 0.25 以上（§4.2）"})
    if P0STD_RUN in meas and "P0std" in meas[P0STD_RUN]["paths"]:
        p0s = _rmax(meas, "P0std", runs=[P0STD_RUN])
        out["P0std"] = {"R_mu_max": p0s[0], "at": [p0s[1], p0s[2]], "verdict": ratio_verdict(p0s[0])}
        if "P0" in meas[P0STD_RUN]["paths"]:
            p0r = _rmax(meas, "P0", runs=[P0STD_RUN])[0]
            out["P0std"]["P0_same_run_R_mu_max"] = p0r
            # Sol に特有か（§4.5）: 標準の復号器では合格まで下がり、Sol では下がらない
            out["P0std"]["sol_specific"] = ratio_verdict(p0s[0]) == "pass" and ratio_verdict(p0r) != "pass"
    g1 = {r: (meas[r]["paths"]["P0"].get("info") or {}).get("G1") for r in core if "P0" in meas[r]["paths"]}
    if g1:
        out["G1"] = g1
    # 分解（§4.5）と P2crf12（指摘 6: 指示と結果は同じ実行で見る）
    cause, crf, crf_sigma_hold = None, None, False
    if verdict in ("hold", "fail") and p1v == "pass":
        cause = "cut_reencode"
        run_c = p2[1]
        if "P2crf12" in meas[run_c]["paths"]:
            crf = _rmax(meas, "P2crf12", runs=[run_c])
            crfs = _rmax(meas, "P2crf12", "R_sigma", runs=[run_c])
            crf_sigma_hold = ratio_verdict(crf[0]) == "pass" and crfs[0] > VC.R_HI
            out["P2crf12"] = {"R_mu_max": crf[0], "at": [crf[1], crf[2]], "verdict": ratio_verdict(crf[0]),
                              "R_sigma_max": crfs[0], "sigma_hold": crf_sigma_hold}
        else:
            out["triggers"].append({"what": "path", "path": "P2crf12", "runs": [run_c],
                                    "why": "P1 は合格で P2 が保留・不合格（§4.5 の分解）"})
    elif p1v in ("hold", "fail"):
        cause = "roundtrip_or_mp4"
    out["cause"] = cause
    # D1 の表（§1）のどの行か。P1 が不合格なら P2 にかかわらず fail_P1（§11.2）
    if p1v == "fail":
        row = "fail_P1"
    elif verdict == "pass":
        row = "sigma_hold" if sigma_hold else "A_pass"
    elif cause == "cut_reencode":
        if crf is None:
            row = "cut_only_pending_crf12"
        elif ratio_verdict(crf[0]) == "pass":
            row = "sigma_hold_crf12" if crf_sigma_hold else "pass_with_crf12"
        else:
            row = "cut_only_crf12_failed"
    else:
        row = "hold_P1"
    out["D1_row"] = row
    out["D1_row_text"] = _ROW_TEXT[row]
    if verdict == "pass" and p1v == "hold":
        out["notes"].append("主判定（P2）は合格だが P1 の Rμ が 0.25 以上: P0 を回し、Stage 3 (i) で見え方を確かめる（§4.5）")
    # Stage 3 (i)（§6.1）: 補正の向け先は P2 の enc 統計なので、比が最大の実行を足す。σ の保留では Rσ が最大の実行
    s3_runs: set = set()
    why = []
    if sigma_hold:
        s3_runs |= {P0STD_RUN, p2s[1]}
        why.append("σ の保留（Rσ が最大の実行）")
    if crf_sigma_hold:
        s3_runs |= {P0STD_RUN, p2[1]}
        why.append("P2crf12 の σ の保留")
    if p1v in ("hold", "fail"):
        s3_runs |= {P0STD_RUN, p2[1]}
        why.append("原因が P1・P0（P1 の Rμ が 0.25 以上）")
    out["stage3_i_triggered"] = bool(s3_runs)
    if s3_runs:
        out["triggers"].append({"what": "c_simulate", "mode": "dit", "runs": sorted(s3_runs), "why": "、".join(why)})
    # Stage 2 での代わりの値（§4.5）と §11.2
    rule = surrogate_rule(p1[0])
    err_u = max(float(meas[r]["paths"]["P1"]["windows"][w]["D_mu"]) / VC.U for r in core for w in VC.MAIN_WINDOWS)
    out["surrogate"] = {"rule": rule, "error_u": err_u, "applied_error_u": err_u if rule == "use_with_error" else 0.0}
    out["stage2_continuations_allowed"] = rule in ("use", "use_with_error") and row != "fail_P1"
    out["stage2_singles_allowed"] = True   # §11.2: Stage 1 が不合格でも素材（Single 6 本）は作る
    if p1s[0] > VC.R_HI:
        out["p1_sigma_note"] = {r: {w: meas[r]["paths"]["P1"]["windows"][w]["signed_mean_ln_sigma"]
                                    for w in VC.MAIN_WINDOWS} for r in core}
        out["notes"].append("P1 の Rσ が 0.5 を超えた: Stage 2 の gain に P1 の符号つきの σ のずれを添える（§4.5）")
    # D2（§4.6、H3 の模擬）: 頭 = H7 の enc（P2）。3 本だけ
    d2 = {r: float(meas[r]["paths"]["P2"]["d2_sim"]["R_mu"]) for r in core}
    d2_ref = {r: float(meas[r]["d2_reference_dit_head"]["R_mu"]) for r in core if "d2_reference_dit_head" in meas[r]}
    m = max(d2.values())
    out["d2_stage1"] = {"per_run": d2, "max": m, "verdict": d2_verdict(m), "reference_dit_head": d2_ref}
    return out


# --------------------------------------------------------------------------- #
# Stage b（§5.4・§5.5 の D2・D4）
# --------------------------------------------------------------------------- #

def stage_b_rules(items: dict, a: dict | None) -> dict:
    """``items``: 続きの名前 → measure_b の JSON（``kind``・``what_if``・``d2``）。``a``: analyze_a.json。"""
    out: dict = {"notes": []}
    h3 = sorted(n for n, r in items.items() if r["kind"] == "h3")
    hits = {n: int(items[n]["what_if"]["n_contrast_cap"]) for n in h3}
    out["D4"] = {"h3_contrast_cap_hits": hits, "verdict": d4_rule(list(hits.values()))}
    if out["D4"]["verdict"] == "unspecified":
        out["notes"].append("D4: H3 の対照の上限に当たる数の最大が 3〜5（計画に決まりが無い帯）。数字を添えてオーナーへ")
    if out["D4"]["verdict"] == INCOMPLETE:
        out["notes"].append(f"D4: H3 の対照が {len(hits)} 本（{N_CONTROLS} 本要る）→ 判定しない")
    s2 = {n: float(r["d2"]["R_mu_u"]) for n, r in items.items() if r["kind"] != "apex_noaccel"}
    ctrl = {n: float(r["d2"]["R_mu_u"]) for n, r in items.items() if r["kind"] == "apex_noaccel"}
    sur = (a or {}).get("surrogate") or {}
    extra = float(sur.get("applied_error_u") or 0.0)
    if sur.get("rule") == "use_with_error":
        out["notes"].append(f"代わりの値の誤差が大きい（P1 の Rμ が 0.25〜0.5、§4.5）。D2 の境目に P1 の誤差 "
                            f"{extra:.3f} u を足した")
    s1 = ((a or {}).get("d2_stage1") or {}).get("max")
    m2 = max(s2.values()) if s2 else None
    v1, v2 = d2_verdict(s1), d2_verdict(m2, extra)
    out["D2"] = {"stage1_max": s1, "stage1_verdict": v1, "stage2_per_item_u": s2, "stage2_max": m2,
                 "stage2_extra_error_u": extra, "stage2_verdict": v2, "verdict": worst_d2(v1, v2),
                 "noaccel_control_u": ctrl}
    if (a or {}).get("p1_sigma_note"):
        out["p1_sigma_note"] = a["p1_sigma_note"]
    if (a or {}).get("read_path_shift"):
        out["read_path_shift"] = a["read_path_shift"]
    return out


# --------------------------------------------------------------------------- #
# Stage c（§5.5 の仮説B・§6.2）
# --------------------------------------------------------------------------- #

def stage_c_rules(sims: dict) -> dict:
    """``sims``: 続きの名前 → ``{"kind", "N": {指標}, "C": {指標}, "S": {指標}}``（指標は y_mean・y_std・ok_chroma・sharp）。

    H3 の対照（kind h3）3 本の e_m と s から帯を作り、LTX（ltx）と APEX（apex）を 1 本ずつ帯と比べる。
    高速化を切った APEX の対照（apex_noaccel）は帯に入れず、APEX の横に並べる（同じ帯と比べた値は参考）。
    対照が 3 本に足りなければ帯を作らず、どの素材も判定しない（incomplete）。"""
    e, s = {}, {}
    for n, x in sims.items():
        e[n] = {m: approach(x["N"][m], x["C"][m], x["S"][m], as_ratio=(m != "y_mean")) for m in E_METRICS}
        s[n] = sharp_change(x["N"]["sharp"], x["C"]["sharp"])
    controls = sorted(n for n, x in sims.items() if x["kind"] == "h3")
    out: dict = {"e": e, "s": s, "controls": controls, "notes": []}
    # 対照そのものが素材から離れる（どれかの e_m が下限を超えて負）→ 源モードそのものの問題（§5.5）
    out["control_self_problem"] = {c: [m for m in E_METRICS if e[c][m] < -FLOOR[m]] for c in controls}
    out["owner_control_review"] = sorted(c for c, ms in out["control_self_problem"].items() if ms)
    others = {n: x for n, x in sims.items() if x["kind"] != "h3"}
    if len(controls) < N_CONTROLS:
        out["notes"].append(f"H3 の対照が {len(controls)} 本（{N_CONTROLS} 本要る）: 帯を作らず、判定しない")
        out["materials"] = {n: {"kind": x["kind"], "verdict": INCOMPLETE, "in_band_rule": x["kind"] in ("ltx", "apex")}
                            for n, x in others.items()}
        out["type_conclusion"] = {"ltx": INCOMPLETE, "apex": INCOMPLETE}
        out["owner_blind_review"] = []
        return out
    bands = {m: band([e[c][m] for c in controls], FLOOR[m]) for m in E_METRICS}
    bs = band([s[c] for c in controls], S_FLOOR)
    out["bands_e"] = bands
    out["band_s"] = bs
    judged = {}
    for n, x in others.items():
        low = [m for m in E_METRICS if e[n][m] < bands[m][0]]
        s_out = not (bs[0] <= s[n] <= bs[1])
        judged[n] = {"kind": x["kind"], "e_below_band": low, "s_outside_band": s_out,
                     "verdict": "hold" if (low or s_out) else "not_hit",
                     "in_band_rule": x["kind"] in ("ltx", "apex")}
    out["materials"] = judged
    ltx = [j["verdict"] for j in judged.values() if j["kind"] == "ltx"]
    apex = [j["verdict"] for j in judged.values() if j["kind"] == "apex"]
    out["type_conclusion"] = {"ltx": type_conclusion(ltx, N_LTX), "apex": type_conclusion(apex, N_APEX)}
    for k, req in (("ltx", N_LTX), ("apex", N_APEX)):
        if out["type_conclusion"][k] in (INCOMPLETE, "n/a"):
            out["notes"].append(f"{k}: 素材が {len([j for j in judged.values() if j['kind'] == k])} 本（{req} 本要る）→ 結論を出さない")
    out["owner_blind_review"] = sorted(n for n, j in judged.items() if j["verdict"] == "hold" and j["in_band_rule"])
    if out["type_conclusion"]["apex"] == "owner_review":
        out["notes"].append("APEX は人物が画面から出ていくので、続きの中身が素材の局所の窓から変わる。e_m は負に寄りうる。"
                            "まず中身の変化を疑う（§11.1）")
    return out


def d1_final(a: dict | None, c: dict | None) -> str:
    """§1 の D1 の表（仮説A × 仮説B）。目視が要る所は「オーナー」と返す（数字だけで「当たる」とは決めない）。
    「方針どおりに作る」は LTX と APEX の結論がどちらも本当の判定（not_hit）のときだけ。"""
    if a is None:
        return "Stage 1 の解析がありません"
    row = a.get("D1_row")
    if row not in ("A_pass", "pass_with_crf12"):
        return a.get("D1_row_text", row)
    if c is None or "type_conclusion" not in c:
        return "仮説A 合格（" + row + "）。仮説B は Stage 3 (ii) 待ち"
    if c.get("owner_control_review"):
        return "H3 の対照そのものが素材から離れる → 源モードそのものの問題。対照の 2 本をオーナーが見て D1 を相談（§5.5）"
    tc = c["type_conclusion"]
    cond = "（範囲を CRF 12 で切る条件つき、D3b）" if row == "pass_with_crf12" else ""
    if tc.get("ltx") == "not_hit" and tc.get("apex") == "not_hit":
        return "方針どおりに作る（暫定。§7.1 の関門で確定）" + cond
    if "owner_review" in (tc.get("ltx"), tc.get("apex")):
        return ("保留あり → オーナーのブラインド目視: 問題なし → 方針どおり（暫定）／悪い → H3 の動画には方針どおり、"
                "当たった種類は D5 と注意書きをオーナーが決める" + cond)
    return f"仮説B の判定がそろっていない（LTX: {tc.get('ltx')}、APEX: {tc.get('apex')}）→ D1 は決めない"


# --------------------------------------------------------------------------- #
# 入出力
# --------------------------------------------------------------------------- #

def _f(v, nd=4) -> str:
    if v is None:
        return "—"
    if isinstance(v, (int,)) and not isinstance(v, bool):
        return str(v)
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def load_meas_a() -> dict:
    out = {}
    for p in sorted(glob.glob(str(S1 / "measure_a_*.json"))):
        rec = VC.read_json(Path(p))
        out[rec["run"]] = rec
    return out


def _shift_md(shift: dict) -> list[str]:
    L = ["| 実行 | 窓 | Rμ（P1） | Rμ（P1pyav） | Rμ の差 | Rσ の差 | 符号つき ln σ の差 | 直接の比 Rμ（′ = P1） | 直接の Dσ |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r, row in shift.items():
        for w, x in row.items():
            L.append(f"| {r} | {w} | {_f(x['R_mu_P1'], 3)} | {_f(x['R_mu_P1pyav'], 3)} | {_f(x['R_mu_diff'], 3)} | "
                     f"{_f(x['R_sigma_diff'], 3)} | {_f(x['signed_ln_sigma_diff'], 4)} | {_f(x.get('direct_R_mu'), 3)} | "
                     f"{_f(x.get('direct_D_sigma'))} |")
    return L


def do_a() -> int:
    meas = load_meas_a()
    if not meas:
        VC.log("analyze", "stage1/measure_a_*.json がありません")
        return 2
    s0p = S0 / "readpath.json"
    stage0 = VC.read_json(s0p) if s0p.is_file() else None
    res = stage_a_rules(meas, stage0)
    res["when"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    res["stage0_verdict"] = (stage0 or {}).get("verdict", {}).get("verdict")
    VC.write_json(S1 / "analyze_a.json", res)
    ch = channel_report(meas)
    VC.write_json(S1 / "channels.json", ch)
    (S1 / "channels.md").write_text(channel_md(ch), encoding="utf-8")
    L = ["# Stage 1（仮説A）の解析", "", f"- {res['when']}。主判定の実行: {', '.join(res['core_runs'])}。"
         f"診断だけの実行: {', '.join(res['diagnostic_runs']) or 'なし'}。"]
    if not res.get("complete"):
        L.append(f"- **判定しない**（{res['D1_row_text']}。足りない: {res['missing']}）。")
    else:
        L += [f"- **主判定**（3 本 × {{A_ref, A_blk, B6}} × P2 の Rμ の最大）: {_f(res['main']['R_mu_max'])} "
              f"（{res['main']['at'][0]} / {res['main']['at'][1]}）→ **{res['main']['verdict']}**。",
              f"- Rσ の最大（同じ範囲）: {_f(res['main']['R_sigma_max'])}（{res['main']['R_sigma_at'][0]}）。"
              f"σ の保留: {res['main']['sigma_hold']}。",
              f"- P1 の Rμ の最大: {_f(res['P1']['R_mu_max'])}（{res['P1']['at'][0]} / {res['P1']['at'][1]}）→ "
              f"{res['P1']['verdict']}。Rσ の最大 {_f(res['P1']['R_sigma_max'])}。原因の分解: {res['cause']}。",
              f"- D1 の表の行: **{res['D1_row']}** — {res['D1_row_text']}。",
              f"- Stage 2 の代わりの値: {res['surrogate']['rule']}（P1 の誤差 {_f(res['surrogate']['error_u'], 3)} u）。"
              f"続きを作ってよいか: {res['stage2_continuations_allowed']}。Stage 3 (i): {res['stage3_i_triggered']}。",
              f"- D2（H3 の模擬、頭 = H7 の enc・P2、3 本）: 最大 {_f(res['d2_stage1']['max'], 3)} → "
              f"{res['d2_stage1']['verdict']}。"]
    L.append(f"- Stage 0 の判定: {res['stage0_verdict']}。")
    if "P0" in res:
        L.append(f"- P0（往復そのもの、mp4 なし）: Rμ の最大 {_f(res['P0']['R_mu_max'], 3)}（{res['P0']['at'][0]} / "
                 f"{res['P0']['at'][1]}）→ {res['P0']['verdict']}。測った実行: {res['P0']['runs_measured']}。")
    if "P0std" in res:
        L.append(f"- P0std（標準の復号器、{P0STD_RUN}）: Rμ の最大 {_f(res['P0std']['R_mu_max'], 3)} → "
                 f"{res['P0std']['verdict']}（同じ実行の P0: {_f(res['P0std'].get('P0_same_run_R_mu_max'), 3)}。"
                 f"Sol に特有: {res['P0std'].get('sol_specific')}）。")
    if "P2crf12" in res:
        L.append(f"- P2crf12: Rμ の最大 {_f(res['P2crf12']['R_mu_max'], 3)} → {res['P2crf12']['verdict']}、"
                 f"Rσ の最大 {_f(res['P2crf12']['R_sigma_max'], 3)}（σ の保留 {res['P2crf12']['sigma_hold']}）。")
    for r, g in (res.get("G1") or {}).items():
        if g:
            L.append(f"- 関門 G1（{r}）: framemd5 一致 {g['framemd5_equal']}、食い違うフレーム {g['frames_mismatched']}、"
                     f"合格 {g['pass']}{'（' + g['note'] + '）' if g.get('note') else ''}。")
    L += [f"- {n}" for n in res["notes"]]
    for r, d in res.get("diagnostic", {}).items():
        L.append(f"- 診断（{r}、最大に入れない）: " + "、".join(
            f"{p} Rμ {_f(x['R_mu_max'], 3)}・Rσ {_f(x['R_sigma_max'], 3)}（{x['verdict']}）・D2 {_f(x['d2_R_mu'], 3)}"
            for p, x in d.items()))
    if res.get("read_path_shift"):
        L += ["", "## 読み込みの道の違い（P1pyav − P1、§11.3 の E2。報告だけ）", ""] + _shift_md(res["read_path_shift"])
    L.append("")
    if res["triggers"]:
        L += ["## 条件に当たった追加の作業", ""] + [f"- {t}" for t in res["triggers"]] + [""]
    L += ["## 実行 × 経路 × 窓", "", "| 実行 | 経路 | 窓 | Dμ_rt | Rμ | Dσ_rt | Rσ | 符号つき ln(σenc/σdit) | ln1.2 超 | Dσ(空間) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r, rec in sorted(meas.items()):
        for p, pr in rec.get("paths", {}).items():
            for w, c in pr["windows"].items():
                L.append(f"| {r} | {p} | {w} | {_f(c['D_mu'])} | {_f(c['R_mu'], 3)} | {_f(c['D_sigma'])} | "
                         f"{_f(c['R_sigma'], 3)} | {_f(c['signed_mean_ln_sigma'], 4)} | {c['n_over_ln1p2']} | "
                         f"{_f(c['D_sigma_spatial'])} |")
    L += ["", "## D2 の模擬（§4.6）", "", "| 実行 | 経路 | 頭 = enc の Rμ | Rσ | 参考: 頭 = DiT の Rμ |", "|---|---|---|---|---|"]
    for r, rec in sorted(meas.items()):
        for p, pr in rec.get("paths", {}).items():
            L.append(f"| {r} | {p} | {_f(pr['d2_sim']['R_mu'], 3)} | {_f(pr['d2_sim']['R_sigma'], 3)} | "
                     f"{_f(rec['d2_reference_dit_head']['R_mu'], 3)} |")
    L += ["", "## A_blk の位相ごとの σ（報告だけ）", "", "| 実行 | 経路 | enc/DiT（位相 0..4） | enc の位相/平均 | DiT の位相/平均 |",
          "|---|---|---|---|---|"]
    for r, rec in sorted(meas.items()):
        for p, pr in rec.get("paths", {}).items():
            ph = pr["phase_A_blk"]
            f3 = lambda d: " ".join(_f(d[k] if k in d else d[str(k)], 3) for k in range(5))  # noqa: E731
            L.append(f"| {r} | {p} | {f3(ph['enc_over_dit'])} | {f3(ph['enc_over_mean'])} | {f3(ph['dit_over_mean'])} |")
    (S1 / "summary_a.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    VC.log("analyze", f"stage a: main {res['main']['verdict']} row={res['D1_row']} triggers={len(res['triggers'])}")
    return 0


def do_b() -> int:
    items = {}
    for p in sorted(glob.glob(str(S2 / "measure_b_*.json"))):
        rec = VC.read_json(Path(p))
        items[rec["name"]] = rec
    if not items:
        VC.log("analyze", "stage2/measure_b_*.json がありません")
        return 2
    ap = S1 / "analyze_a.json"
    a = VC.read_json(ap) if ap.is_file() else None
    res = stage_b_rules(items, a)
    res["when"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    VC.write_json(S2 / "analyze_b.json", res)
    L = ["# Stage 2 の測定の解析（仮説B の材料・D2・D4）", "", f"- {res['when']}。",
         f"- D4: H3 の対照の濃さの上限に当たる数 {res['D4']['h3_contrast_cap_hits']} → **{res['D4']['verdict']}**。",
         f"- D2: Stage 1 の最大 {_f(res['D2']['stage1_max'], 3)}（{res['D2']['stage1_verdict']}）、Stage 2 の最大 "
         f"{_f(res['D2']['stage2_max'], 3)} u（境目に +{_f(res['D2']['stage2_extra_error_u'], 3)}、{res['D2']['stage2_verdict']}）"
         f" → **{res['D2']['verdict']}**。高速化なしの対照（最大に入れない）: {res['D2']['noaccel_control_u']}。", ""]
    L += [f"- {n}" for n in res["notes"]] + [""]
    if res.get("p1_sigma_note"):
        L += ["## P1 の符号つきの σ のずれ（P1 の Rσ が 0.5 を超えたので gain に添える、§4.5）", "",
              "| 実行 | 窓 | 符号つき ln(σenc/σdit) |", "|---|---|---|"]
        for r, row in res["p1_sigma_note"].items():
            for w, v in row.items():
                L.append(f"| {r} | {w} | {_f(v)} |")
        L.append("")
    if res.get("read_path_shift"):
        L += ["## 読み込みの道の違い（Stage 1 の P1pyav − P1、§11.3 の E2）", ""] + _shift_md(res["read_path_shift"]) + [""]
    L += ["## 補正したら何が起きるか（§5.4。基準 = 源モードの全体、続き = [7:72)）", "",
          "| 続き | 種類 | Dμ | Dσ | 濃さの上限に当たる | 色味の上限に当たる | gain > 1 の数 | 平均 ln gain | 符号つき ln σ |",
          "|---|---|---|---|---|---|---|---|---|"]
    for n, r in sorted(items.items()):
        w = r["what_if"]
        L.append(f"| {n} | {r['kind']} | {_f(w['D_mu'])} | {_f(w['D_sigma'])} | {w['n_contrast_cap']} | {w['n_color_cap']} | "
                 f"{w['n_gain_gt1']} | {_f(w['mean_ln_gain'])} | {_f(w['signed_mean_ln_sigma'])} |")
    L += ["", "## 局所の源と早い窓の続き（報告だけ）", "",
          "| 続き | 潜在 Dμ | 潜在 Dσ | Dσ(空間) | ΔY | ΔRMS | Δクロマ | Δシャープネス |", "|---|---|---|---|---|---|---|---|"]
    for n, r in sorted(items.items()):
        lv = r["local_vs_early"]
        px = lv["pixel_early_minus_local"]
        L.append(f"| {n} | {_f(lv['latent']['D_mu'])} | {_f(lv['latent']['D_sigma'])} | {_f(lv['latent']['D_sigma_spatial'])} | "
                 f"{_f(px['y_mean'], 2)} | {_f(px['y_std'], 2)} | {_f(px['ok_chroma'], 4)} | {_f(px['sharp'], 4)} |")
    L += ["", "## 自己確認（続きの [0:7) と基準の頭）と D2", "",
          "| 続き | Dμ | Dσ | 潜在の最大 |差| | 画素の平均 |差| | D2 の比（u） |", "|---|---|---|---|---|---|"]
    for n, r in sorted(items.items()):
        sc = r["self_check"]
        L.append(f"| {n} | {_f(sc['D_mu'])} | {_f(sc['D_sigma'])} | {_f(sc['max_abs_latent_diff'], 3)} | "
                 f"{_f(sc['mean_abs_pixel_diff_head22'], 3)} | {_f(r['d2']['R_mu_u'], 3)} |")
    (S2 / "summary_b.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    VC.log("analyze", f"stage b: D4={res['D4']['verdict']} D2={res['D2']['verdict']}")
    return 0


def do_c() -> int:
    sims = {}
    for p in sorted(glob.glob(str(S3 / "sim_enc_*.json"))):
        rec = VC.read_json(Path(p))
        sims[rec["name"]] = {"kind": rec["kind"], "N": rec["N"], "C": rec["C"], "S": rec["S"]}
    if not sims:
        VC.log("analyze", "stage3/sim_enc_*.json がありません")
        return 2
    res = stage_c_rules(sims)
    ap = S1 / "analyze_a.json"
    a = VC.read_json(ap) if ap.is_file() else None
    res["D1"] = d1_final(a, res)
    res["when"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    dits = {}
    for p in sorted(glob.glob(str(S3 / "sim_dit_*.json"))):
        rec = VC.read_json(Path(p))
        dits[rec["run"]] = rec.get("C_minus_N")
    res["stage3_i"] = dits
    VC.write_json(S3 / "analyze_c.json", res)
    L = ["# Stage 3 (ii) の解析（仮説B）", "", f"- {res['when']}。結果は暫定（§7.1 の関門で確定）。",
         f"- LTX: **{res['type_conclusion']['ltx']}**。APEX: **{res['type_conclusion']['apex']}**。",
         f"- オーナーのブラインド目視が要る素材: {res['owner_blind_review'] or 'なし'}。"
         f"対照の目視: {res['owner_control_review'] or 'なし'}。",
         f"- D1: {res['D1']}。", ""]
    L += [f"- {n}" for n in res["notes"]] + [""]
    if "bands_e" in res:
        L += ["## 帯（H3 の対照 " + ", ".join(res["controls"]) + "）", "",
              "| 指標 | 下端 | 上端 |", "|---|---|---|"]
        for m, (lo, hi) in res["bands_e"].items():
            L.append(f"| e_{m} | {_f(lo)} | {_f(hi)} |")
        L.append(f"| s（シャープネスの変化） | {_f(res['band_s'][0])} | {_f(res['band_s'][1])} |")
    L += ["", "## 素材ごと", "", "| 続き | 種類 | e_Y（コード値） | e_RMS（比） | e_クロマ（比） | s | 判定 |", "|---|---|---|---|---|---|---|"]
    for n in sorted(res["e"]):
        e = res["e"][n]
        v = (res.get("materials", {}).get(n) or {}).get("verdict", "対照")
        L.append(f"| {n} | {sims[n]['kind']} | {_f(e['y_mean'], 3)} | {_f(e['y_std'], 4)} | {_f(e['ok_chroma'], 4)} | "
                 f"{_f(res['s'][n], 4)} | {v} |")
    if dits:
        L += ["", "## Stage 3 (i)（DiT 潜在、C − N）", ""] + [f"- {r}: {d}" for r, d in dits.items()]
    (S3 / "summary_c.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    VC.log("analyze", f"stage c: ltx={res['type_conclusion']['ltx']} apex={res['type_conclusion']['apex']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("a", "b", "c"), required=True)
    args = ap.parse_args(argv)
    return {"a": do_a, "b": do_b, "c": do_c}[args.stage]()


if __name__ == "__main__":
    sys.exit(main())
