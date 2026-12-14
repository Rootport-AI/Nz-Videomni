r"""Stage 0（確認R）: 読み込みの色の行列の確認。CPU だけ（計画 §3.2・§3.3）。

リポジトリのルートから::

    .venv-engine-h3\Scripts\python.exe -I -B Docs\Outputs-archive\h3-latent-anchor-v2v-2026-12-14\r_readpath.py

対象（§3.2）:

* (a) H3 の出力: ``outputs/h3-latent-anchor-spike-2026-12-08/runs/v2_marine_k0/output.mp4``
* (b) 実写: ``uploads/H3-latent-anchor-spike/APEX-live.mp4``
* (c) LTX 2.5 の既存の出力 1 本（``outputs/*/metadata.json`` の ``models.base_model == "LTX25"`` の最新）

手順: ffprobe で元の印 → 本番の ``cut_tail_mp4(元, 出力, 22, 24.0)`` → 切ったファイルの印 → 22 フレームを
A（本番の PyAV の読み込み ``read_source_tail``、寸法そのまま）・B（ffmpeg で BT.709・limited を明示、スパイクの
``iter_frames``）・C（ffmpeg で BT.601 を明示）で読む。A−B の平均の差がどれかのチャンネルで 0.5 コード値以上のときだけ
D（PyAV で ``src_colorspace="ITU709"``・``src_color_range="MPEG"`` を明示）を足す。

出力: 数字は ``Docs/.../stage0/readpath.json``・``readpath.md``、切ったファイルは ``outputs/.../stage0/``（APEX 由来）。
判定（§3.3）: ``no_bug`` / ``bug`` / ``interp``（補間などの差 → Stage 1 で P1pyav を足す）。
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # CPU だけ（torch を import する前）

import glob  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2v_common as VC  # noqa: E402

import numpy as np  # noqa: E402

TAG = "r_readpath"
OUT_SMALL = VC.SMALL / "stage0"
OUT_BIG = VC.BIG / "stage0"
N = VC.OVERLAP_PX       # 22
#: 平均の差の境目（コード値、§3.3）
MEAN_DIFF_LIMIT = 0.5


def latest_ltx25_output() -> Path:
    best = None
    for p in glob.glob(str(VC.REPO / "outputs" / "*" / "metadata.json")):
        try:
            m = json.loads(Path(p).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (m.get("models") or {}).get("base_model") != "LTX25":
            continue
        mp4 = Path(p).parent / "output.mp4"
        if mp4.is_file() and (best is None or str(m.get("created_at")) > best[0]):
            best = (str(m.get("created_at")), mp4, m)
    if best is None:
        raise SystemExit("LTX 2.5 の出力が outputs/ に見つかりません")
    return best[1]


def read_pyav_explicit(path: Path) -> np.ndarray:
    """D: PyAV で BT.709・limited を明示して rgb24 にする（直し方の候補。§3.2 の 4）。"""
    import av  # noqa: PLC0415

    out = []
    with av.open(str(path)) as c:
        for frame in c.decode(c.streams.video[0]):
            out.append(frame.reformat(format="rgb24", src_colorspace="ITU709", src_color_range="MPEG")
                       .to_ndarray())
    return np.stack(out)


def diff_stats(x: np.ndarray, ref: np.ndarray) -> dict:
    """x − ref（int）の、チャンネルごとの平均の差と |差| の 99 パーセンタイル、全体の平均 |差|。"""
    d = x.astype(np.int16) - ref.astype(np.int16)
    ad = np.abs(d)
    return {
        "mean_diff_rgb": [float(d[..., c].mean()) for c in range(3)],
        "p99_absdiff_rgb": [float(np.percentile(ad[..., c], 99.0)) for c in range(3)],
        "p99_absdiff_all": float(np.percentile(ad, 99.0)),
        "mean_absdiff_all": float(ad.mean()),
        "max_absdiff_all": int(ad.max()),
    }


def tags(p: dict) -> dict:
    return {k: p[k] for k in ("color_space", "color_range", "color_primaries", "color_transfer")}


def run_one(key: str, src: Path) -> dict:
    t0 = time.perf_counter()
    p_src = VC.probe_video(src)
    cut = OUT_BIG / f"{key}_tail{N}.mp4"
    cut_info = VC.cut_tail(src, cut, N)
    p_cut = VC.probe_video(cut)
    w, h = p_cut["width"], p_cut["height"]
    if p_cut["frames"] != N:
        raise RuntimeError(f"{key}: 切ったファイルが {p_cut['frames']} フレーム（{N} のはず）")
    A = VC.read_production(cut, w, h, N)
    B = VC.read_709(cut)["frames"][(0, N)]
    C = np.stack(list(VC.iter_frames_matrix(cut, w, h, "bt601")))
    for name, arr in (("A", A), ("B", B), ("C", C)):
        if tuple(arr.shape) != (N, h, w, 3):
            raise RuntimeError(f"{key}: {name} の形 {arr.shape}")
    rec = {
        "key": key, "source": VC.rel(src), "source_probe": p_src, "cut": VC.rel(cut), "cut_probe": p_cut,
        "cut_info": cut_info,
        "tagged": p_src["color_space"] not in ("unknown", None, ""),
        "tags_kept": tags(p_cut)["color_space"] == tags(p_src)["color_space"]
        and tags(p_cut)["color_range"] == tags(p_src)["color_range"],
        "tags_source": tags(p_src), "tags_cut": tags(p_cut),
        "A_minus_B": diff_stats(A, B), "C_minus_B": diff_stats(C, B), "A_minus_C": diff_stats(A, C),
    }
    need_d = any(abs(v) >= MEAN_DIFF_LIMIT for v in rec["A_minus_B"]["mean_diff_rgb"])
    rec["D_read"] = need_d
    if need_d:
        D = read_pyav_explicit(cut)
        rec["D_minus_B"] = diff_stats(D, B)
        rec["A_minus_D"] = diff_stats(A, D)
    rec["seconds"] = round(time.perf_counter() - t0, 1)
    return rec


def verdict(files: list[dict]) -> dict:
    """§3.3 の表。上から順に当てる。

    * bug: 印のあるファイルのどれかで、切ると color_space か color_range の印が落ちる。または、どれかのファイルで
      A が C に近い（平均 |A−C| < 平均 |A−B|。BT.601 で読んでいる）。
    * no_bug: 印のあるファイルはすべて切ったあとも印が残り、A−B の平均の差がどのファイル・どのチャンネルも 0.5 未満。
    * interp: どちらでもない（平均の差は 0.5 以上だが、C ほどではない）→ Stage 1 の P1pyav。
    """
    dropped = [f["key"] for f in files if f["tagged"] and not f["tags_kept"]]
    like_601 = [f["key"] for f in files
                if f["A_minus_C"]["mean_absdiff_all"] < f["A_minus_B"]["mean_absdiff_all"]]
    max_mean = max(abs(v) for f in files for v in f["A_minus_B"]["mean_diff_rgb"])
    if dropped or like_601:
        v = "bug"
    elif max_mean < MEAN_DIFF_LIMIT:
        v = "no_bug"
    else:
        v = "interp"
    return {"verdict": v, "tags_dropped": dropped, "reads_like_bt601": like_601,
            "max_abs_mean_A_minus_B": max_mean, "untagged": [f["key"] for f in files if not f["tagged"]],
            "p1pyav_triggered": max_mean >= MEAN_DIFF_LIMIT,
            "D3a": {"no_bug": "直さない。印の無い入力は既知の限界として README に書く（台帳に載せるかはオーナー）",
                    "bug": "直す。この実験とは別の課題にし、源モードの実装より前に入れることを勧める（お伺い 5）",
                    "interp": "数字を残し、Stage 1 の P1pyav で潜在への影響を見る"}[v]}


def md(rec: dict) -> str:
    L = ["# Stage 0（確認R）: 読み込みの色の行列", "",
         f"- 実行: {rec['when']}。ffmpeg（tools）: `{rec['ffmpeg']}`。PyAV {rec['pyav']}（{rec['pyav_libs']}）。",
         f"- 判定: **{rec['verdict']['verdict']}**。D3a: {rec['verdict']['D3a']}。",
         f"- A−B の平均の差の最大（絶対値）: {rec['verdict']['max_abs_mean_A_minus_B']:.3f} コード値"
         f"（境目 {MEAN_DIFF_LIMIT}）。P1pyav: {'足す' if rec['verdict']['p1pyav_triggered'] else '足さない'}。",
         "", "| 対象 | 元の印（space / range / primaries / transfer） | 切ったあと | 印が残る | A−B 平均 (R, G, B) | "
         "|A−B| p99 | C−B 平均 (R, G, B) | |C−B| p99 | 平均 |A−B| | 平均 |A−C| | D |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for f in rec["files"]:
        ts, tc = f["tags_source"], f["tags_cut"]
        ab, cb = f["A_minus_B"], f["C_minus_B"]
        L.append(
            f"| {f['key']} | {ts['color_space']} / {ts['color_range']} / {ts['color_primaries']} / {ts['color_transfer']} "
            f"| {tc['color_space']} / {tc['color_range']} / {tc['color_primaries']} / {tc['color_transfer']} "
            f"| {'はい' if f['tags_kept'] else 'いいえ'} "
            f"| {', '.join(f'{v:+.3f}' for v in ab['mean_diff_rgb'])} | {ab['p99_absdiff_all']:.0f} "
            f"| {', '.join(f'{v:+.3f}' for v in cb['mean_diff_rgb'])} | {cb['p99_absdiff_all']:.0f} "
            f"| {ab['mean_absdiff_all']:.3f} | {f['A_minus_C']['mean_absdiff_all']:.3f} "
            f"| {'読んだ' if f['D_read'] else '—'} |")
    for f in rec["files"]:
        if f["D_read"]:
            db = f["D_minus_B"]
            L.append(f"- {f['key']} の D−B 平均: {', '.join(f'{v:+.3f}' for v in db['mean_diff_rgb'])}、"
                     f"|D−B| p99 {db['p99_absdiff_all']:.0f}")
    L += ["", "- A: 本番の `read_source_tail`（PyAV `to_image()`）。B: ffmpeg BT.709・limited 明示（bicubic・full_chroma_int）。"
          "C: 同じく BT.601 明示。D: PyAV で ITU709・MPEG を明示（A−B が 0.5 以上のときだけ）。",
          "- 対象 (c) の LTX 2.5 の出力は、アプリの `crop_output` で切り抜いた（ffmpeg で再エンコードした）もの。"
          "Stage 2 で LTX の素材を作ったら、そちらの印も ffprobe で見直す（§3.2）。", ""]
    return "\n".join(L)


def main() -> int:
    import av  # noqa: PLC0415

    VC.ensure_ffmpeg_path()
    targets = {
        "a_h3_v2_marine_k0": VC.SPIKE_BIG / "runs" / "v2_marine_k0" / "output.mp4",
        "b_apex_live": VC.UPLOADS / "APEX-live.mp4",
        "c_ltx25": latest_ltx25_output(),
    }
    for k, p in targets.items():
        if not p.is_file():
            VC.log(TAG, f"{k}: ファイルがありません: {p}")
            return 2
    files = []
    for k, p in targets.items():
        VC.log(TAG, f"{k}: {VC.rel(p)}")
        files.append(run_one(k, p))
        f = files[-1]
        VC.log(TAG, f"{k}: tags {f['tags_source']} -> {f['tags_cut']} kept={f['tags_kept']} "
                    f"A-B mean={['%.3f' % v for v in f['A_minus_B']['mean_diff_rgb']]} "
                    f"C-B mean={['%.3f' % v for v in f['C_minus_B']['mean_diff_rgb']]} ({f['seconds']} s)")
    rec = {"when": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "ffmpeg": VC.ffmpeg_version(), "pyav": av.__version__,
           "pyav_libs": {k: ".".join(str(x) for x in v) for k, v in av.library_versions.items()},
           "files": files}
    rec["verdict"] = verdict(files)
    VC.write_json(OUT_SMALL / "readpath.json", rec)
    (OUT_SMALL / "readpath.md").write_text(md(rec), encoding="utf-8")
    VC.log(TAG, f"verdict: {rec['verdict']['verdict']} max|mean(A-B)|={rec['verdict']['max_abs_mean_A_minus_B']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
