r"""Latent anchor 追試（2026-12-09）の冒頭指標：clip 0（Clip 1）の先頭ブロックの偏りを、保存した潜在から測る。CPU のみ。

計画: ``humble-scribbling-cupcake-...md``（「新規 anchor_headstats.py」）。GPU・モデルは使わない。統計は
``anchor_core`` の ``channel_stats`` / ``per_frame_stats`` / ``d_summary`` をそのまま使い、新しい統計の定義は作らない。
対象は clip 0 だけ（clip 1〜5 は既存の ``anchor_metrics.py`` で測る）。

リポジトリのルートから（Git Bash）::

    PY=./.venv-engine-h3/Scripts/python.exe; S=Docs/Outputs-archive/h3-latent-anchor-spike-2026-12-08/anchor_headstats.py
    B=outputs/h3-latent-anchor-spike-2026-12-08/runs
    $PY -I $S s00_none=$B/s00_none hr_s0_k0=$B/hr_s0_k0 hr_marine_k0=$B/hr_marine_k0   # [--name headstats]

引数は ``LABEL=DIR`` の並び。DIR は ``clip0_video.pt`` のあるフォルダ（outputs 側。相対パスはリポジトリのルートから）。
``Docs/.../runs/<DIR の名前>/run.json`` があれば、seed・参照・プロンプトの選択肢と clip 0 の潜在の sha を読む
（無くてもよい）。出力は ``Docs/Outputs-archive/h3-latent-anchor-spike-2026-12-08/metrics/<name>/``：
``summary.md``・``headstats.csv``（run ごと）・``headstats_frames.csv``（フレームごと）。

定義（R = [7:T']、T' = clip 0 の潜在フレーム数。μ・σ はチャンネル別で ``anchor_core.channel_stats``）:

* d(a, b) = mean_c |μ_a,c − μ_b,c| / σ_R,c。``anchor_core.d_summary`` の D_mu に σ0 = σ_R を渡したもの。
* **主指標 E** = d(W0, W1) / d(W1, W2)。W0 = [0:5]（最初のブロック）、W1 = [5:10]、W2 = [10:15]
  （5 枚の窓なので、5 フレーム周期の揺れの位相がそろう）。色が一定のペースで変わるだけなら E ≈ 1。
  **判断の基準（計画で T2V を見る前に決めたもの）**：E ≥ 2.0 → 特殊、E ≤ 1.5 → 特殊でない、その間 → 保留。
* 副指標 D_t（t = 0..16）= mean_c |μ_t,c − μ_R,c| / σ_R,c（μ_t はフレーム t の値、``anchor_core.per_frame_stats``）。
  位相別の比 ratio_t = D_t / median{ D_u : u ∈ R, u ≡ t (mod 5) }。
* 副指標 窓の D：[0:7]・[1:7]・[2:7]・[7:14]・[14:21]・[21:28] の (μ, σ) と (μ_R, σ_R) の ``d_summary``（Dμ・Dσ）。
* アンカー窓の影響：[0:T'] と [7:T'] の ``d_summary``（Dμ = mean_c |μ_full − μ_R| / σ_R、
  Dσ = mean_c |log(σ_full / σ_R)|）と、gain の比 σ_full,c / σ_R,c。gain = σ0 / σ_i なので、アンカーを [0:T'] に
  したときの clip i の gain は、どの clip でも [7:T'] のときの gain のこの倍になる（clip 0 だけで決まる）。
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

R_START = 7                                   # R = [7:T']（アンカー領域。anchor_core.ANCHOR_START と同じ値）
W0, W1, W2 = (0, 5), (5, 10), (10, 15)        # 主指標 E の窓
E_SPECIAL, E_NOT_SPECIAL = 2.0, 1.5           # 事前に決めた判断の基準
FRAME_TS = range(0, 17)                       # D_t と ratio_t を出すフレーム
WINDOWS = [(0, 7), (1, 7), (2, 7), (7, 14), (14, 21), (21, 28)]


def e_label(e: float | None) -> str:
    if e is None or not math.isfinite(e):
        return "—"
    if e >= E_SPECIAL:
        return "特殊"
    if e <= E_NOT_SPECIAL:
        return "特殊でない"
    return "保留"


def head_stats(v) -> dict:
    """clip 0 の潜在 ``[B, C, T', H, W]`` から、上の定義の値をすべて計算する。"""
    import anchor_core as AC  # noqa: PLC0415

    if v.ndim != 5:
        raise SystemExit(f"clip0_video.pt の形が [B, C, T, H, W] ではない: {tuple(v.shape)}")
    T = int(v.shape[2])
    if T < max(W2[1], WINDOWS[-1][1], max(FRAME_TS) + 1, R_START + 5):
        raise SystemExit(f"clip 0 の潜在フレーム数 {T} が短すぎる")
    mu_r, s_r = AC.channel_stats(v[:, :, R_START:])
    mu_r_l, s_r_l = mu_r.tolist(), s_r.tolist()

    def stats(a: int, b: int):
        m, s = AC.channel_stats(v[:, :, a:b])
        return m.tolist(), s.tolist()

    def d(a: tuple[int, int], b: tuple[int, int]) -> float | None:
        (ma, sa), (mb, _sb) = stats(*a), stats(*b)
        return AC.d_summary(ma, sa, mb, s_r_l)["D_mu"]   # mean_c |μ_a − μ_b| / σ_R

    d01, d12 = d(W0, W1), d(W1, W2)
    e = (d01 / d12) if (d01 is not None and d12) else None
    # フレームごと
    fm, fs = AC.per_frame_stats(v)            # [C, T]
    per_t = [AC.d_summary(fm[:, t].tolist(), fs[:, t].tolist(), mu_r_l, s_r_l) for t in range(T)]
    d_t = [p["D_mu"] for p in per_t]
    frames = []
    for t in FRAME_TS:
        ref = [d_t[u] for u in range(R_START, T) if u % 5 == t % 5 and d_t[u] is not None]
        med = statistics.median(ref) if ref else None
        frames.append({"t": t, "phase": t % 5, "D_mu": d_t[t], "D_sigma": per_t[t]["D_sigma"],
                       "phase_median_D_mu_in_R": med, "ratio": (d_t[t] / med) if (med and d_t[t] is not None) else None})
    # 窓
    wins = {}
    for a, b in WINDOWS:
        m, s = stats(a, b)
        wins[f"[{a}:{b}]"] = AC.d_summary(m, s, mu_r_l, s_r_l)
    # アンカー窓 [0:T'] 対 [7:T']
    m_full, s_full = stats(0, T)
    full = AC.d_summary(m_full, s_full, mu_r_l, s_r_l)
    ratio = [sf / sr for sf, sr in zip(s_full, s_r_l) if sr > 0]
    return {"T": T, "d_W0_W1": d01, "d_W1_W2": d12, "E": e, "E_label": e_label(e),
            "frames": frames, "windows": wins,
            "anchor_full_vs_R": {"D_mu": full["D_mu"], "D_sigma": full["D_sigma"],
                                 "gain_ratio_min": min(ratio), "gain_ratio_max": max(ratio),
                                 "gain_ratio_mean_absdev": sum(abs(r - 1) for r in ratio) / len(ratio),
                                 "gain_ratio_max_absdev": max(abs(r - 1) for r in ratio),
                                 "gain_ratio": ratio}}


def run_info(d: Path) -> dict:
    """``Docs/.../runs/<d の名前>/run.json`` から、表に出す条件と clip 0 の潜在の sha（無ければ空）。"""
    p = HERE / "runs" / d.name / "run.json"
    if not p.is_file():
        return {"run_json": None}
    run = json.loads(p.read_text(encoding="utf-8"))
    ov = run.get("overrides") or {}
    if "no_reference" in ov:
        ref = "なし（T2V）"
    elif "reference" in ov:
        ref = f"sha256 {ov['reference']['sha256'][:8]}…"
    else:
        ref = "基準（takao）"
    if "prompts_json" in ov:
        prompt = "prompts_json"
    elif "begins" in ov:
        prompt = ov["begins"]["option"]
    else:
        prompt = "基準（一文は全クリップ）"
    clips = (((run.get("result") or {}).get("chain") or {}).get("clips")) or []
    sha = (clips[0].get("latents_sha256") or {}).get("video") if clips else None
    return {"run_json": str(p.relative_to(REPO)), "mode": run.get("mode"), "k": run.get("k"), "seed": run.get("seed"),
            "seed_offset": run.get("seed_offset"), "size": [(run.get("chain_msg") or {}).get("width"),
                                                            (run.get("chain_msg") or {}).get("height")],
            "reference": ref, "prompt": prompt, "clip0_latents_video_sha256": sha, "error": run.get("error")}


def _f(v, nd=3):
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{nd}f}"


def summary_md(name: str, rows: list[dict], written_at: str, seconds: float) -> str:
    out = [f"# 冒頭ブロックの指標（clip 0 = Clip 1）：{name}", "", f"作成: {written_at}　所要: {seconds} s", "",
           "定義は `anchor_headstats.py` の先頭。R = [7:T']。d(a, b) = mean_c |μ_a − μ_b| / σ_R。",
           f"**判断の基準（事前に決めたもの）**：E ≥ {E_SPECIAL} → 特殊、E ≤ {E_NOT_SPECIAL} → 特殊でない、その間 → 保留。",
           "", "## 主指標 E = d(W0, W1) / d(W1, W2)（W0 = [0:5]、W1 = [5:10]、W2 = [10:15]）", "",
           "| label | 参照 | プロンプト | seed | T' | d(W0,W1) | d(W1,W2) | E | 判定 | clip 0 の複製 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        i = r["info"]
        out.append(f"| {r['label']} | {i.get('reference', '—')} | {i.get('prompt', '—')} | {i.get('seed', '—')} | "
                   f"{r['T']} | {_f(r['d_W0_W1'])} | {_f(r['d_W1_W2'])} | {_f(r['E'], 2)} | {r['E_label']} | "
                   f"{r['replicate_of'] or ''} |")
    out += ["", "「clip 0 の複製」：clip 0 の潜在の sha（run.json）が上の行と同じ run。独立の標本として数えない。", ""]
    out += ["## アンカー窓の影響（[0:T'] 対 [7:T']）", "",
            "gain 比 = σ[0:T'] / σ[7:T']（チャンネル別）。アンカーを [0:T'] にすると、各クリップの gain はこの倍になる。", "",
            "| label | Dμ | Dσ | gain 比 min | gain 比 max | mean \\|gain 比 − 1\\| | max \\|gain 比 − 1\\| |",
            "|---|---|---|---|---|---|---|"]
    for r in rows:
        a = r["anchor_full_vs_R"]
        out.append(f"| {r['label']} | {_f(a['D_mu'])} | {_f(a['D_sigma'])} | {_f(a['gain_ratio_min'], 4)} | "
                   f"{_f(a['gain_ratio_max'], 4)} | {_f(a['gain_ratio_mean_absdev'], 4)} | "
                   f"{_f(a['gain_ratio_max_absdev'], 4)} |")
    keys = [f"[{a}:{b}]" for a, b in WINDOWS]
    out += ["", "## 窓の D（R に対する Dμ / Dσ）", "", "| label | " + " | ".join(keys) + " |",
            "|---|" + "---|" * len(keys)]
    for r in rows:
        out.append(f"| {r['label']} | " + " | ".join(f"{_f(r['windows'][k]['D_mu'])} / {_f(r['windows'][k]['D_sigma'])}"
                                                    for k in keys) + " |")
    ts = list(FRAME_TS)
    for key, title in (("D_mu", "フレームごとの D_t（Dμ、R に対する）"),
                       ("ratio", "位相別の比 ratio_t = D_t / median{D_u : u ∈ R, u ≡ t (mod 5)}")):
        out += ["", f"## {title}", "", "| label | " + " | ".join(f"t={t}" for t in ts) + " |",
                "|---|" + "---|" * len(ts)]
        for r in rows:
            out.append(f"| {r['label']} | " + " | ".join(_f(f[key], 2 if key == "ratio" else 3)
                                                        for f in r["frames"]) + " |")
    out += ["", "## 入力", ""]
    for r in rows:
        out.append(f"- {r['label']}: `{r['dir']}`（run.json: {r['info'].get('run_json') or 'なし'}）")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Latent anchor 追試：clip 0 の冒頭ブロックの指標（CPU のみ）")
    ap.add_argument("runs", nargs="+", help="LABEL=DIR（DIR は clip0_video.pt のあるフォルダ）")
    ap.add_argument("--name", default="headstats", help="metrics/<name>/ に書く（既定 headstats）")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.name):
        print("--name は英数字・._-")
        return 2
    import torch  # noqa: PLC0415

    from anchor_metrics import write_csv  # noqa: PLC0415

    started = time.perf_counter()
    rows: list[dict] = []
    seen: dict[str, str] = {}
    for spec in args.runs:
        if "=" not in spec:
            print(f"LABEL=DIR の形ではない: {spec}")
            return 2
        lb, p = spec.split("=", 1)
        d = ((REPO / p) if not Path(p).is_absolute() else Path(p)).resolve()
        f = d / "clip0_video.pt"
        if not f.is_file():
            print(f"{f} がありません")
            return 2
        v = torch.load(f, map_location="cpu").to(torch.float32)
        st = head_stats(v)
        info = run_info(d)
        sha = info.get("clip0_latents_video_sha256")
        shown = str(d.relative_to(REPO)) if d.is_relative_to(REPO) else str(d)
        rows.append({"label": lb, "dir": shown, "info": info, "replicate_of": seen.get(sha) if sha else None, **st})
        if sha and sha not in seen:
            seen[sha] = lb
        print(f"[headstats] {lb}: T'={st['T']} E={_f(st['E'], 3)} ({st['E_label']})")
    out_dir = HERE / "metrics" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "headstats.csv", [
        {"label": r["label"], "dir": r["dir"], **{k: r["info"].get(k) for k in ("reference", "prompt", "mode", "k",
                                                                                "seed", "seed_offset", "size")},
         "clip0_latents_video_sha256": r["info"].get("clip0_latents_video_sha256"), "replicate_of": r["replicate_of"],
         "T": r["T"], "d_W0_W1": r["d_W0_W1"], "d_W1_W2": r["d_W1_W2"], "E": r["E"], "E_label": r["E_label"],
         **{f"win{k}_D_mu": w["D_mu"] for k, w in r["windows"].items()},
         **{f"win{k}_D_sigma": w["D_sigma"] for k, w in r["windows"].items()},
         **{f"anchor_full_vs_R_{k}": v for k, v in r["anchor_full_vs_R"].items()}} for r in rows])
    write_csv(out_dir / "headstats_frames.csv", [{"label": r["label"], **f} for r in rows for f in r["frames"]])
    seconds = round(time.perf_counter() - started, 1)
    (out_dir / "summary.md").write_text(summary_md(args.name, rows, time.strftime("%Y-%m-%dT%H:%M:%S%z"), seconds),
                                        encoding="utf-8")
    print(f"[headstats] 書き出し: {out_dir}（{seconds} s）")
    return 0


if __name__ == "__main__":
    # CPU のみ：スクリプトとして実行したときだけ GPU を隠す（torch を読む前）
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.exit(main())
