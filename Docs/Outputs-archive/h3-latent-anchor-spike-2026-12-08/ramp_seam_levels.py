r"""Latent anchor スパイク：ランプ追試の継ぎ目の比較（CPU のみ。``anchor_metrics.py`` の出力を読むだけ）。

計画（ランプ追試）の「指標」のうち、``anchor_metrics.py`` がそのままでは出さない 2 つを計算する。
``anchor_metrics.py`` は変更しない（``step_at`` / ``slope_at`` を import して使う）。

1. **正規化前の値と、U を共通の分母にした値**（``seam_steps.csv``）
   * 正規化前：``step``（[n−7,n) と [n,n+7) の直線の境界での差）と ``ramp_slope_N7`` / ``ramp_slope_N14``
     （[n, n+4N) の直線の傾き）。``anchor_metrics.py`` の ``seams.csv`` と同じ定義を frames_<label>.csv から
     計算し直し、``seams.csv`` の値と一致することを確かめる。基準（U）との差 ``*_minus_base`` も出す。
   * 共通の分母：基準（U）の内部の |段差|・|傾き| の p95。内部の位置は ``anchor_metrics.seam_metrics`` と同じ
     （各クリップの新規領域の中で窓が継ぎ目をまたがない位置）から、各継ぎ目 n の前後 ±(4N+7) フレーム
     （|p − n| ≤ 4N+7）を除いたもの。段差の分母は N=7・14 の両方、傾きの分母はその N で出す。
2. **継ぎ目ごとの前後の水準**（``seam_levels.csv``）
   * 前 = [n−7, n)、後 = [n+4N, n+4N+14)（N = 7, 14）の、Y 平均（y_mean）・OKLab クロマ（ok_chroma）・
     HSV 彩度（hsv_s）・y_std のフレーム平均と、差（後 − 前）。基準（U）の差との違い ``delta_minus_base`` も出す。
     （変化の総量が U と同じで、時間をかけて分散しただけであることを見るため。）

リポジトリのルートから（Git Bash）::

    PY=./.venv-engine-h3/Scripts/python.exe; D=Docs/Outputs-archive/h3-latent-anchor-spike-2026-12-08
    $PY -I $D/ramp_seam_levels.py --name ramp_atago      # metrics/ramp_atago/ を読み、同じフォルダに書く

既定のラベルは ``U,R7,R14,Z14,C14,k0``（最初が基準）。出力: ``seam_steps.csv``・``seam_levels.csv``・
``seam_levels.md``（``metrics/<name>/``）。
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import anchor_metrics as AM  # noqa: E402

SERIES = ("y_mean", "ok_chroma", "y_std")
LEVEL_SERIES = ("y_mean", "ok_chroma", "hsv_s", "y_std")
RAMP_N = AM.RAMP_N              # (7, 14)
HALF = AM.SEAM_HALF             # 7
BEFORE = 7
AFTER_LEN = 14


def read_frames(path: Path) -> dict[str, np.ndarray]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: np.asarray([float(r[k]) for r in rows], dtype=np.float64) for k in rows[0] if k != "frame"}


def interior_positions(regs, new_starts, F: int, excl: int, length: int | None) -> list[int]:
    """``anchor_metrics.seam_metrics`` の内部の位置（length=None は段差、整数は傾きの窓長）から、
    各継ぎ目の ±excl を除いたもの。"""
    out = []
    for a, b in regs:
        b = min(b, F)
        rng = range(a + HALF, b - HALF + 1) if length is None else range(a, b - length + 1)
        out += [p for p in rng if all(abs(p - n) > excl for n in new_starts)]
    return out


def p95(values) -> float | None:
    v = [x for x in values if x is not None and math.isfinite(x)]
    return float(np.percentile(v, 95)) if v else None


def mean_window(s: np.ndarray, a: int, b: int) -> float | None:
    if a < 0 or b > len(s) or a >= b:
        return None
    w = s[a:b]
    w = w[np.isfinite(w)]
    return float(w.mean()) if w.size else None


def _sub(a, b):
    return None if a is None or b is None else a - b


def _f(v, nd=3):
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{nd}f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ランプ追試：正規化前の段差・共通の分母・継ぎ目の前後の水準")
    ap.add_argument("--name", required=True, help="metrics/<name>/（anchor_metrics.py の出力）")
    ap.add_argument("--labels", default="U,R7,R14,Z14,C14,k0", help="最初が基準")
    ap.add_argument("--out-dir", help="書き出し先（既定は metrics/<name>/）")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    mdir = HERE / "metrics" / args.name
    out_dir = Path(args.out_dir) if args.out_dir else mdir
    out_dir.mkdir(parents=True, exist_ok=True)
    info = json.loads((mdir / "run_info.json").read_text(encoding="utf-8"))
    regs = [tuple(r) for r in info["regions"]]
    new_starts = [int(n) for n in info["new_starts"]]
    labels = [s.strip() for s in args.labels.split(",") if s.strip()]
    base = labels[0]
    cols = {lb: read_frames(mdir / f"frames_{lb}.csv") for lb in labels}
    F = len(cols[base]["y_mean"])
    seams_csv = {}
    with open(mdir / "seams.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            seams_csv[(r["label"], r["series"], int(r["seam"]))] = r

    # 共通の分母（基準の内部 p95、継ぎ目の ±(4N+7) を除く）
    denom = {}
    for key in SERIES:
        s = cols[base][key]
        for N in RAMP_N:
            excl = 4 * N + 7
            st = [AM.step_at(s, p) for p in interior_positions(regs, new_starts, F, excl, None)]
            sl = [AM.slope_at(s, p, 4 * N) for p in interior_positions(regs, new_starts, F, excl, 4 * N)]
            denom[(key, N)] = {"step_p95": p95([abs(v) for v in st if v is not None]),
                               "slope_p95": p95([abs(v) for v in sl if v is not None]),
                               "n_step_positions": len(st), "n_slope_positions": len(sl), "exclude_half": excl}

    steps, mism = [], []
    for key in SERIES:
        for lb in labels:
            s, sb = cols[lb][key], cols[base][key]
            for i, n in enumerate(new_starts):
                row = {"label": lb, "series": key, "seam": i + 1, "new_frame": n}
                st, stb = AM.step_at(s, n), AM.step_at(sb, n)
                row["step"] = st
                row["step_minus_base"] = _sub(st, stb)
                for N in RAMP_N:
                    d = denom[(key, N)]
                    row[f"step_normU_excl{d['exclude_half']}"] = (abs(st) / d["step_p95"]) if (st is not None and d["step_p95"]) else None
                for N in RAMP_N:
                    sl, slb = AM.slope_at(s, n, 4 * N), AM.slope_at(sb, n, 4 * N)
                    d = denom[(key, N)]
                    row[f"ramp_slope_N{N}"] = sl
                    row[f"ramp_slope_N{N}_minus_base"] = _sub(sl, slb)
                    row[f"ramp_slope_N{N}_normU"] = (abs(sl) / d["slope_p95"]) if (sl is not None and d["slope_p95"]) else None
                # seams.csv（anchor_metrics.py）の正規化前の値と同じであること
                ref = seams_csv.get((lb, key, i + 1))
                if ref is not None:
                    for k in ("step", "ramp_slope_N7", "ramp_slope_N14"):
                        a, b = row[k], (float(ref[k]) if ref[k] not in ("", None) else None)
                        if (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-9 * max(1.0, abs(b))):
                            mism.append(f"{lb}/{key}/seam{i + 1}/{k}: {a} vs {b}")
                else:
                    mism.append(f"seams.csv に {lb}/{key}/seam{i + 1} が無い")
                steps.append(row)

    levels = []
    for lb in labels:
        for i, n in enumerate(new_starts):
            for N in RAMP_N:
                row = {"label": lb, "seam": i + 1, "new_frame": n, "N": N,
                       "before": [n - BEFORE, n], "after": [n + 4 * N, n + 4 * N + AFTER_LEN]}
                for key in LEVEL_SERIES:
                    bf = mean_window(cols[lb][key], n - BEFORE, n)
                    af = mean_window(cols[lb][key], n + 4 * N, n + 4 * N + AFTER_LEN)
                    bb = mean_window(cols[base][key], n - BEFORE, n)
                    ab = mean_window(cols[base][key], n + 4 * N, n + 4 * N + AFTER_LEN)
                    row[f"{key}_before"], row[f"{key}_after"] = bf, af
                    row[f"{key}_delta"] = _sub(af, bf)
                    row[f"{key}_delta_minus_base"] = _sub(_sub(af, bf), _sub(ab, bb))
                levels.append(row)

    AM.write_csv(out_dir / "seam_steps.csv", steps)
    AM.write_csv(out_dir / "seam_levels.csv", [{**r, "before": f"{r['before'][0]}-{r['before'][1]}",
                                                "after": f"{r['after'][0]}-{r['after'][1]}"} for r in levels])
    md = [f"# ランプ追試の継ぎ目：{args.name}", "",
          f"基準 = {base}。定義は `ramp_seam_levels.py` の先頭。正規化した値は基準の内部 p95（継ぎ目の ±(4N+7) を除く）を共通の分母にした。",
          "", "## 共通の分母", "", "| series | N | 除外 ± | step p95 | slope p95 | 位置数（段差／傾き） |", "|---|---|---|---|---|---|"]
    for (key, N), d in denom.items():
        md.append(f"| {key} | {N} | {d['exclude_half']} | {_f(d['step_p95'], 4)} | {_f(d['slope_p95'], 4)} | "
                  f"{d['n_step_positions']} / {d['n_slope_positions']} |")
    for key in SERIES:
        md += ["", f"## 正規化前の段差と傾き（{key}）", "",
               "| label | seam | step | step − 基準 | slope N7 | slope N14 | step/U p95 (±63) |", "|---|---|---|---|---|---|---|"]
        for r in steps:
            if r["series"] == key:
                md.append(f"| {r['label']} | {r['seam']} | {_f(r['step'])} | {_f(r['step_minus_base'])} | "
                          f"{_f(r['ramp_slope_N7'], 4)} | {_f(r['ramp_slope_N14'], 4)} | {_f(r['step_normU_excl63'], 2)} |")
    md += ["", "## 継ぎ目の前後の水準（前 [n−7,n)、後 [n+4N, n+4N+14)）", "",
           "| label | seam | N | Y 前 | Y 後 | ΔY | ΔY − 基準 | クロマ 前 | クロマ 後 | Δクロマ − 基準 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in levels:
        md.append(f"| {r['label']} | {r['seam']} | {r['N']} | {_f(r['y_mean_before'], 2)} | {_f(r['y_mean_after'], 2)} | "
                  f"{_f(r['y_mean_delta'], 2)} | {_f(r['y_mean_delta_minus_base'], 2)} | {_f(r['ok_chroma_before'], 4)} | "
                  f"{_f(r['ok_chroma_after'], 4)} | {_f(r['ok_chroma_delta_minus_base'], 4)} |")
    md += ["", f"seams.csv との照合（正規化前の step・ramp_slope）：{'一致' if not mism else '不一致 ' + str(len(mism)) + ' 件'}"]
    md += [f"- {m}" for m in mism[:20]]
    (out_dir / "seam_levels.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "seam_levels_info.json").write_text(json.dumps(
        {"name": args.name, "labels": labels, "base": base, "new_starts": new_starts,
         "denominators": {f"{k}_N{N}": v for (k, N), v in denom.items()}, "seams_csv_mismatches": mism},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[ramp_levels] {out_dir}：seams.csv との照合 {'一致' if not mism else '不一致 ' + str(len(mism))}")
    return 0 if not mism else 1


if __name__ == "__main__":
    sys.exit(main())
