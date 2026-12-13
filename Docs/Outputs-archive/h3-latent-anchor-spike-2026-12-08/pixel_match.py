r"""Latent anchor スパイク（2026-12-08）の対照：ベースラインの mp4 を画素空間で clip 0 の色統計に合わせる。

計画「Stage 0」の ``pixel_match`` の対照動画（効果の上限の目安）。CPU のみ、GPU・モデルは使わない。
統計合わせの原理（平均・標準偏差を基準へ寄せる）は AdaIN 型と同じ考え方。comfy-h3md-director（AGPL）のコードはコピーしていない。

    PY=./.venv-engine-h3/Scripts/python.exe; S=Docs/Outputs-archive/h3-latent-anchor-spike-2026-12-08/pixel_match.py
    $PY -I $S                                  # ベースライン全体 → outputs/.../pixel_match/baseline_pm.mp4
    $PY -I $S --max-frames 300 --name _smoke   # 煙テスト

2 パス（どちらも ffmpeg のパイプでフレームを読み流す。全フレームは持たない）:

1. 各クリップの新規領域（anchor_metrics.regions と同じ幾何）について、OKLab の L の平均・標準偏差と、
   クロマ sqrt(a²+b²) の平均を、全画素・全フレームでまとめて求める。
2. clip i ≥ 1 の新規領域のフレームを ``L' = (L − μ_i)·σ_0/σ_i + μ_0``、``(a, b)' = (a, b)·C_0/C_i`` で変換し、
   sRGB に戻して 0..255 に丸める。clip 0 のフレームは変換しない。x264（crf 19・veryfast、BT.709・limited の
   変換とタグ。本番 ``engine_h3/media_out.py`` の設定に合わせた）で書き、元の音声をそのまま入れる（``-c:a copy``）。

記録: ``Docs/.../pixel_match/<name>.json``（クリップ別の統計・係数）。
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import anchor_metrics as AM  # noqa: E402

BASELINE = REPO / "outputs" / "5778d4e9-f350-47f7-8bcf-5c601b5bf932"
BIG = REPO / "outputs" / "h3-latent-anchor-spike-2026-12-08" / "pixel_match"
CRF, PRESET = 19, "veryfast"   # engine_h3/media_out.py の CRF / PRESET と同じ値


def region_of(f: int, regs) -> int:
    for i, (a, b) in enumerate(regs):
        if a <= f < b:
            return i
    return len(regs) - 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="pixel_match：画素空間の統計合わせ（対照）")
    ap.add_argument("--mp4", default=str(BASELINE / "output.mp4"))
    ap.add_argument("--clip-frames", help="省略時は基準 metadata の chain.clip_num_frames")
    ap.add_argument("--name", default="baseline_pm")
    ap.add_argument("--max-frames", type=int)
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.name):
        print("--name は英数字・._-")
        return 2
    started = time.perf_counter()
    mp4 = Path(args.mp4) if Path(args.mp4).is_absolute() else REPO / args.mp4
    clip_frames = ([int(v) for v in args.clip_frames.split(",")] if args.clip_frames else
                   json.loads((BASELINE / "metadata.json").read_text(encoding="utf-8"))["chain"]["clip_num_frames"])
    regs, _seams, _new = AM.regions(clip_frames)
    info = AM.probe(mp4)
    W, H = info["width"], info["height"]
    n = len(regs)
    s_L = np.zeros(n)
    s_L2 = np.zeros(n)
    s_C = np.zeros(n)
    cnt = np.zeros(n)
    # パス 1
    for f, rgb in enumerate(AM.iter_frames(mp4, W, H, args.max_frames)):
        lab = AM.srgb_to_oklab(rgb.astype(np.float32) / 255.0).astype(np.float64)
        i = region_of(f, regs)
        L = lab[..., 0]
        s_L[i] += L.sum()
        s_L2[i] += (L * L).sum()
        s_C[i] += np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2).sum()
        cnt[i] += L.size
    t1 = time.perf_counter() - started
    stats = []
    for i in range(n):
        if cnt[i] == 0:
            stats.append(None)
            continue
        mu = s_L[i] / cnt[i]
        sd = math.sqrt(max(0.0, s_L2[i] / cnt[i] - mu * mu))
        stats.append({"L_mean": mu, "L_std": sd, "chroma_mean": s_C[i] / cnt[i], "pixels": int(cnt[i])})
    ref = stats[0]
    coef = []
    for i, st in enumerate(stats):
        if st is None or i == 0:
            coef.append(None)
            continue
        coef.append({"L_scale": ref["L_std"] / st["L_std"], "chroma_scale": ref["chroma_mean"] / st["chroma_mean"]})
    # パス 2
    BIG.mkdir(parents=True, exist_ok=True)
    out = BIG / f"{args.name}.mp4"
    cmd = [str(AM.FFMPEG), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "24",
           "-i", "-", "-i", str(mp4), "-map", "0:v:0", "-map", "1:a:0?",
           "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+accurate_rnd+full_chroma_int,format=yuv420p",
           "-c:v", "libx264", "-crf", str(CRF), "-preset", PRESET,
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
           "-c:a", "copy", str(out)]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    written = 0
    clipped = np.zeros(n)
    try:
        for f, rgb in enumerate(AM.iter_frames(mp4, W, H, args.max_frames)):
            i = region_of(f, regs)
            if i == 0 or coef[i] is None:
                enc.stdin.write(rgb.tobytes())
            else:
                lab = AM.srgb_to_oklab(rgb.astype(np.float32) / 255.0)
                st, c = stats[i], coef[i]
                lab[..., 0] = (lab[..., 0] - st["L_mean"]) * c["L_scale"] + ref["L_mean"]
                lab[..., 1:] *= c["chroma_scale"]
                srgb = AM.oklab_to_srgb(lab) * 255.0
                clipped[i] += float(((srgb < -0.5) | (srgb > 255.5)).any(-1).mean())
                enc.stdin.write(np.clip(np.rint(srgb), 0, 255).astype(np.uint8).tobytes())
            written += 1
    finally:
        enc.stdin.close()
        enc.wait()
    if enc.returncode != 0:
        print(f"[pixel_match] ffmpeg が失敗しました（{enc.returncode}）")
        return 1
    seconds = round(time.perf_counter() - started, 1)
    rec = {"source": str(mp4), "output": str(out.relative_to(REPO)), "clip_frames": clip_frames, "regions": regs,
           "frames_written": written, "max_frames": args.max_frames, "stats": stats, "coefficients": coef,
           "mean_out_of_gamut_pixel_fraction": [(clipped[i] / max(1, (min(b, written) - a))) if i else None
                                                for i, (a, b) in enumerate(regs)],
           "seconds_pass1": round(t1, 1), "seconds": seconds, "peak_rss_mib": AM.peak_rss_mib(),
           "encoder": {"crf": CRF, "preset": PRESET, "audio": "copy"}}
    (HERE / "pixel_match").mkdir(parents=True, exist_ok=True)
    (HERE / "pixel_match" / f"{args.name}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1),
                                                            encoding="utf-8")
    print(f"[pixel_match] {written} frames → {out}（{seconds} s、pass1 {t1:.1f} s）")
    for i, (st, c) in enumerate(zip(stats, coef)):
        if st:
            print(f"  clip {i}: L {st['L_mean']:.4f}±{st['L_std']:.4f} C {st['chroma_mean']:.4f}"
                  + (f"  L_scale {c['L_scale']:.4f} chroma_scale {c['chroma_scale']:.4f}" if c else ""))
    return 0


if __name__ == "__main__":
    # CPU のみ：スクリプトとして実行したときだけ GPU を隠す（import では環境を変えない。torch.cuda に触れる前）
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.exit(main())
