r"""Latent anchor スパイク（2026-12-08）の指標：CPU のみ。mp4 をフレームごとに読み流して測る（全フレームを持たない）。

計画「指標」の定義どおり。GPU・モデルは使わない。リポジトリのルートから（Git Bash）::

    PY=./.venv-engine-h3/Scripts/python.exe; S=Docs/Outputs-archive/h3-latent-anchor-spike-2026-12-08/anchor_metrics.py
    $PY -I $S --name baseline --video base=outputs/5778d4e9-f350-47f7-8bcf-5c601b5bf932/output.mp4
    $PY -I $S --name s00 --video base=<基準 mp4> --video s00=<再生成 mp4> --latents s00=outputs/h3-latent-anchor-spike-2026-12-08/runs/s00_none
    $PY -I $S --name pair1 --clip-frames 243,243 --video k0=<...>.mp4 --video k075_N7=<...>.mp4   # Stage 1 の部分デコード

最初の ``--video`` を比較の基準（音声の差・summary の Δ）とする。出力は
``Docs/Outputs-archive/h3-latent-anchor-spike-2026-12-08/metrics/<name>/``：
``frames_<label>.csv``（フレーム別）、``clips.csv``（クリップ別の中央値）、``seams.csv``、``audio.csv``、
``latents.csv`` / ``latent_frames_<label>.csv``（``--latents`` があるとき）、``summary.md``、``run_info.json``。

定義（このファイルで決めたもの。計画に数値の指定がない所）:

* フレームは ffmpeg で rgb24 に変換して読む（``scale=in_color_matrix=bt709:in_range=tv`` を明示。本番の
  書き出し ``engine_h3/media_out.py`` は BT.709・limited で書いている）。
* 輝度 Y = Rec.709 の係数（0.2126, 0.7152, 0.0722）を 0..255 の RGB（ガンマのまま）に掛けた値。
  （``h3-sol-spike-2026-11-23/sol_metrics.py`` の ``luma`` を写し、係数だけ計画どおり 709 に替えた。）
* OKLab は sRGB を線形化してから（Björn Ottosson の行列）。クロマ = sqrt(a²+b²) の画素平均。色相角 = atan2(mean b, mean a)。
* HSV S = (max−min)/max の、V = max > 0.1 の画素の平均。
* シャープネス = 4 近傍ラプラシアンの分散 / var(Y)。
* 白飛び率 = Y ≥ 253 の画素の割合、黒つぶれ率 = Y ≤ 2 の割合（閾値はこのファイルの決め。全条件で同じ値）。
* クリップの新規領域（画素フレーム）: clip 0 = [0, 243)、clip i = [seam_new_frames[i-1], seam_new_frames[i])
  （``h3_chain_math.compute_h3_chain_layout`` の幾何。6×243 では継ぎ目 [242,463,684,905,1126]）。
* 継ぎ目①段差: 新規の最初のフレーム n について、[n−7, n) と [n, n+7) にそれぞれ直線を当てはめ、境界 n−0.5 での
  値の差（後 − 前）。系列は Y 平均・OKLab クロマ平均・RMS コントラスト。正規化はクリップ内部（窓が継ぎ目を
  またがない全位置）の |段差| の p95。
* 継ぎ目②ランプ区間の傾き: [n, n+4N) の直線の傾き（N = 7, 14 潜在 ≈ 4N 画素フレーム）。正規化は内部の同じ長さの
  窓の |傾き| の p95。
* ちらつき: ``jump_ratio``（``h3-chain-2026-10-29/analyze_chain.py`` の写し）を d(n) に。
* 音声: クリップの新規領域の標本 [round(a·sr/24), round(b·sr/24)) について RMS（dBFS）、スペクトル重心
  （2048 点・hop 1024・Hann の振幅重み付き平均）、LUFS（ffmpeg の ebur128、統合ラウドネス I）。
* 潜在: 各クリップの [7:72]（clip 0 はアンカー領域と同じ）のチャンネル別 μ/σ、``Dσ``・``Dμ``（anchor_core.d_summary）、
  空間 σ 版、clip 0 の前半 [7:39] 対 後半 [39:72] のずれ（内部の揺らぎ）、潜在フレーム別の統計と周期 5 の集計。
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import csv  # noqa: E402
import ctypes  # noqa: E402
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

FFMPEG = REPO / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe"
FFPROBE = REPO / "tools" / "ffmpeg" / "bin" / "ffprobe.exe"
BASELINE_META = REPO / "outputs" / "5778d4e9-f350-47f7-8bcf-5c601b5bf932" / "metadata.json"
FPS = 24
SEAM_HALF = 7            # ±2 潜在 ≈ ±7 画素フレーム
RAMP_N = (7, 14)         # ランプ区間の潜在フレーム数（Stage 1 の N）
CLIP_HI, CLIP_LO = 253.0, 2.0
LAT_START = 7            # 潜在の新規領域 / アンカー領域の開始
Y709 = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
# OKLab（Björn Ottosson, 2020）の行列
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]], dtype=np.float32)
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]], dtype=np.float32)
FRAME_KEYS = ["y_mean", "y_p1", "y_p99", "y_std", "ok_L", "ok_a", "ok_b", "ok_chroma", "hue_deg", "hsv_s",
              "sharp", "clip_hi", "clip_lo", "d"]


# --------------------------------------------------------------------------- #
# 読み込み
# --------------------------------------------------------------------------- #

def probe(mp4: Path) -> dict:
    """ffprobe で映像の幅・高さ・フレーム数、音声の有無と標本化周波数。"""
    r = subprocess.run([str(FFPROBE), "-v", "error", "-show_streams", "-of", "json", str(mp4)],
                       capture_output=True, text=True, check=True)
    streams = json.loads(r.stdout)["streams"]
    v = next(s for s in streams if s["codec_type"] == "video")
    a = next((s for s in streams if s["codec_type"] == "audio"), None)
    return {"width": int(v["width"]), "height": int(v["height"]), "nb_frames": int(v.get("nb_frames") or 0),
            "audio_rate": int(a["sample_rate"]) if a else None}


def iter_frames(mp4: Path, width: int, height: int, max_frames: int | None = None):
    """ffmpeg のパイプ（rgb24）からフレームを 1 枚ずつ ``uint8 [H, W, 3]`` で返す。

    ffmpeg の呼び出しは ``h3-pih3-gates-2026-11-23/seam_stats.py`` の形（tools/ffmpeg を直接呼ぶ）にならった。"""
    cmd = [str(FFMPEG), "-v", "error", "-i", str(mp4), "-map", "0:v:0",
           "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=bicubic+accurate_rnd+full_chroma_int",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    if max_frames:
        cmd[cmd.index("-f"):cmd.index("-f")] = ["-frames:v", str(int(max_frames))]
    n = width * height * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=n * 2)
    try:
        while True:
            buf = proc.stdout.read(n)
            if not buf:
                break
            if len(buf) != n:
                raise RuntimeError(f"ffmpeg: 半端なフレーム（{len(buf)} / {n} バイト）")
            yield np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)
    finally:
        proc.stdout.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        proc.wait()
        if proc.returncode not in (0, None) and not max_frames:
            raise RuntimeError(f"ffmpeg が失敗しました（{proc.returncode}）: {err[-500:]}")


def read_mp4_audio(path: Path) -> tuple[np.ndarray, int]:
    """The mp4's audio stream -> float32 [channels, N] and the sample rate (empty when no audio).

    写し：``Docs/Outputs-archive/h3-chain-2026-10-29/analyze_chain.py`` の ``read_mp4_audio``（変更なし）。"""
    import av

    chunks: list[np.ndarray] = []
    rate = 0
    with av.open(str(path)) as c:
        if not c.streams.audio:
            return np.zeros((2, 0), dtype=np.float32), 0
        stream = c.streams.audio[0]
        rate = int(stream.codec_context.sample_rate)
        for frame in c.decode(stream):
            arr = frame.to_ndarray()
            if frame.format.is_planar:
                chunks.append(arr.astype(np.float32))
            else:
                chunks.append(arr.reshape(-1, len(frame.layout.channels)).T.astype(np.float32))
    if not chunks:
        return np.zeros((2, 0), dtype=np.float32), rate
    return np.concatenate(chunks, axis=1), rate


# --------------------------------------------------------------------------- #
# フレーム別の指標
# --------------------------------------------------------------------------- #

def luma(rgb_u8: np.ndarray) -> np.ndarray:
    """uint8 [H, W, 3] -> float32 [H, W] on 0..255（Rec.709 係数）。

    写し：``h3-sol-spike-2026-11-23/sol_metrics.py`` の ``luma``（torch → numpy、係数を BT.601 から Rec.709 に）。"""
    return rgb_u8.astype(np.float32) @ Y709


def srgb_to_oklab(rgb01: np.ndarray) -> np.ndarray:
    """[..., 3] の sRGB（0..1）→ OKLab（L, a, b）。"""
    lin = np.where(rgb01 <= 0.04045, rgb01 / 12.92, ((rgb01 + 0.055) / 1.055) ** 2.4).astype(np.float32)
    lms = lin @ _M1.T
    return np.cbrt(lms) @ _M2.T


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """OKLab → sRGB（0..1 に切らない）。pixel_match で使う。"""
    lms_ = lab @ np.linalg.inv(_M2).T.astype(np.float32)
    lin = (lms_ ** 3) @ np.linalg.inv(_M1).T.astype(np.float32)
    lin = np.clip(lin, 0.0, None)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055).astype(np.float32)


def frame_metrics(rgb_u8: np.ndarray, y: np.ndarray) -> dict:
    rgb = rgb_u8.astype(np.float32) / 255.0
    lab = srgb_to_oklab(rgb)
    a, b = lab[..., 1], lab[..., 2]
    ma, mb = float(a.mean()), float(b.mean())
    v = rgb.max(-1)
    mn = rgb.min(-1)
    mask = v > 0.1
    s = np.where(mask, (v - mn) / np.maximum(v, 1e-6), 0.0)
    lap = (y[1:-1, :-2] + y[1:-1, 2:] + y[:-2, 1:-1] + y[2:, 1:-1] - 4.0 * y[1:-1, 1:-1])
    var_y = float(y.var())
    p1, p99 = np.percentile(y, [1.0, 99.0])
    return {
        "y_mean": float(y.mean()), "y_p1": float(p1), "y_p99": float(p99), "y_std": float(math.sqrt(var_y)),
        "ok_L": float(lab[..., 0].mean()), "ok_a": ma, "ok_b": mb,
        "ok_chroma": float(np.sqrt(a * a + b * b).mean()), "hue_deg": float(math.degrees(math.atan2(mb, ma))),
        "hsv_s": float(s[mask].mean()) if mask.any() else float("nan"),
        "sharp": float(lap.var()) / var_y if var_y > 0 else float("nan"),
        "clip_hi": float((y >= CLIP_HI).mean()), "clip_lo": float((y <= CLIP_LO).mean()),
    }


def video_frames(mp4: Path, max_frames: int | None = None) -> tuple[dict, dict]:
    info = probe(mp4)
    cols = {k: [] for k in FRAME_KEYS}
    prev = None
    for rgb in iter_frames(mp4, info["width"], info["height"], max_frames):
        y = luma(rgb)
        m = frame_metrics(rgb, y)
        m["d"] = float(np.abs(y - prev).mean()) if prev is not None else float("nan")
        prev = y
        for k in FRAME_KEYS:
            cols[k].append(m[k])
    info["frames_read"] = len(cols["y_mean"])
    return cols, info


# --------------------------------------------------------------------------- #
# クリップ・継ぎ目
# --------------------------------------------------------------------------- #

def regions(clip_frames: list[int]) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """(各クリップの新規領域 [a, b)、継ぎ目 = 前クリップの最後のフレーム、新規の最初のフレーム)。本番の幾何を使う。"""
    from h3_chain_math import compute_h3_chain_layout  # noqa: PLC0415

    lay = compute_h3_chain_layout(list(clip_frames))
    starts = [0] + list(lay.seam_new_frames)
    ends = list(lay.seam_new_frames) + [int(lay.total_frames)]
    return list(zip(starts, ends)), list(lay.segment_seam_junctions), list(lay.seam_new_frames)


def d_at(d: list, t: int) -> float | None:
    """d(t) for t = 1 .. F-1 (None outside).（写し：analyze_chain.py。d の添字 0 が t=1 の形に合わせる）"""
    return float(d[t - 1]) if 1 <= t <= len(d) else None


def jump_ratio(d: list, t: int, half: int = 12, exclude: int = 1) -> float | None:
    """d(t) / median of d over [t-half, t+half] without |u - t| <= exclude (None when undefined).

    写し：``Docs/Outputs-archive/h3-chain-2026-10-29/analyze_chain.py`` の ``jump_ratio``（変更なし）。"""
    here = d_at(d, t)
    if here is None:
        return None
    ref = [d_at(d, u) for u in range(t - half, t + half + 1) if abs(u - t) > exclude]
    ref = [v for v in ref if v is not None]
    if not ref:
        return None
    med = float(np.median(ref))
    return None if med <= 0 else here / med


def _fit(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
    """最小二乗の直線（傾き, 切片）。"""
    a, b = np.polyfit(xs.astype(np.float64), ys.astype(np.float64), 1)
    return float(a), float(b)


def step_at(series: np.ndarray, n: int, half: int = SEAM_HALF) -> float | None:
    """[n−half, n) と [n, n+half) の直線の、境界 n−0.5 での値の差（後 − 前）。"""
    if n - half < 0 or n + half > len(series):
        return None
    xb = np.arange(n - half, n)
    xa = np.arange(n, n + half)
    sb, ib = _fit(xb, series[n - half:n])
    sa, ia = _fit(xa, series[n:n + half])
    x = n - 0.5
    return (sa * x + ia) - (sb * x + ib)


def slope_at(series: np.ndarray, n: int, length: int) -> float | None:
    if n < 0 or n + length > len(series):
        return None
    return _fit(np.arange(n, n + length), series[n:n + length])[0]


def seam_metrics(cols: dict, regs: list[tuple[int, int]], new_starts: list[int]) -> list[dict]:
    d = cols["d"][1:]   # d の添字 0 = t=1（analyze_chain.py の形）
    out = []
    for key in ("y_mean", "ok_chroma", "y_std"):
        s = np.asarray(cols[key], dtype=np.float64)
        F = len(s)
        interior_steps, interior_slopes = [], {N: [] for N in RAMP_N}
        for a, b in regs:
            b = min(b, F)
            for p in range(a + SEAM_HALF, b - SEAM_HALF + 1):
                v = step_at(s, p)
                if v is not None:
                    interior_steps.append(abs(v))
            for N in RAMP_N:
                L = 4 * N
                for p in range(a, b - L + 1):
                    v = slope_at(s, p, L)
                    if v is not None:
                        interior_slopes[N].append(abs(v))
        p95_step = float(np.percentile(interior_steps, 95)) if interior_steps else None
        p95_slope = {N: (float(np.percentile(v, 95)) if v else None) for N, v in interior_slopes.items()}
        for i, n in enumerate(new_starts):
            if n >= F:
                continue
            st = step_at(s, n)
            row = {"series": key, "seam": i + 1, "new_frame": n, "step": st,
                   "step_norm": (abs(st) / p95_step) if (st is not None and p95_step) else None,
                   "interior_step_p95": p95_step,
                   "jump_ratio": jump_ratio(d, n) if key == "y_mean" else None}
            for N in RAMP_N:
                sl = slope_at(s, n, 4 * N)
                row[f"ramp_slope_N{N}"] = sl
                row[f"ramp_slope_N{N}_norm"] = (abs(sl) / p95_slope[N]) if (sl is not None and p95_slope[N]) else None
                row[f"interior_slope_N{N}_p95"] = p95_slope[N]
            out.append(row)
    return out


def clip_medians(cols: dict, regs: list[tuple[int, int]]) -> list[dict]:
    rows = []
    F = len(cols["y_mean"])
    for i, (a, b) in enumerate(regs):
        b = min(b, F)
        if a >= b:
            continue
        row = {"clip": i, "frames": [a, b]}
        for k in FRAME_KEYS:
            if k == "d":
                continue
            v = np.asarray(cols[k][a:b], dtype=np.float64)
            v = v[np.isfinite(v)]
            row[k] = float(np.median(v)) if v.size else None
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# 音声
# --------------------------------------------------------------------------- #

def lufs_ffmpeg(mp4: Path, a: int, b: int) -> float | None:
    """標本 [a, b) の統合ラウドネス（ffmpeg ebur128 の I）。"""
    r = subprocess.run([str(FFMPEG), "-hide_banner", "-nostats", "-i", str(mp4), "-map", "0:a:0", "-af",
                        f"atrim=start_sample={a}:end_sample={b},ebur128=framelog=quiet", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.findall(r"I:\s+(-?[\d.]+|-inf) LUFS", r.stderr)
    if not m:
        return None
    return None if m[-1] == "-inf" else float(m[-1])


def spectral_centroid(x: np.ndarray, sr: int, n: int = 2048, hop: int = 1024) -> float | None:
    if x.size < n:
        return None
    win = np.hanning(n).astype(np.float32)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    num = den = 0.0
    for s in range(0, x.size - n + 1, hop):
        mag = np.abs(np.fft.rfft(x[s:s + n] * win))
        num += float((mag * freqs).sum())
        den += float(mag.sum())
    return num / den if den > 0 else None


def audio_metrics(mp4: Path, regs: list[tuple[int, int]]) -> list[dict]:
    wav, sr = read_mp4_audio(mp4)
    if sr == 0 or wav.shape[1] == 0:
        return []
    mono = wav.mean(axis=0)
    rows = []
    for i, (a, b) in enumerate(regs):
        sa, sb = int(round(a * sr / FPS)), min(int(round(b * sr / FPS)), wav.shape[1])
        if sa >= sb:
            continue
        seg = wav[:, sa:sb]
        rms = float(np.sqrt((seg.astype(np.float64) ** 2).mean()))
        rows.append({"clip": i, "samples": [sa, sb], "rms_dbfs": 20 * math.log10(rms) if rms > 0 else None,
                     "spectral_centroid_hz": spectral_centroid(mono[sa:sb], sr),
                     "lufs": lufs_ffmpeg(mp4, sa, sb)})
    return rows


# --------------------------------------------------------------------------- #
# 潜在
# --------------------------------------------------------------------------- #

def latent_metrics(d: Path, label: str, out_dir: Path) -> list[dict]:
    import torch  # noqa: PLC0415

    import anchor_core as AC  # noqa: PLC0415

    files = sorted(d.glob("clip*_video.pt"), key=lambda p: int(re.findall(r"\d+", p.name)[0]))
    if not files:
        raise SystemExit(f"{d} に clip*_video.pt がありません")
    vids = [torch.load(f, map_location="cpu") for f in files]
    t0 = int(vids[0].shape[2])
    mu0, s0 = AC.channel_stats(vids[0][:, :, LAT_START:])
    sp0 = AC.spatial_sigma(vids[0][:, :, LAT_START:])
    half = LAT_START + (t0 - LAT_START) // 2
    m1, s1 = AC.channel_stats(vids[0][:, :, LAT_START:half])
    m2, s2 = AC.channel_stats(vids[0][:, :, half:])
    internal = AC.d_summary(m2.tolist(), s2.tolist(), m1.tolist(), s1.tolist())
    sp1, sp2 = AC.spatial_sigma(vids[0][:, :, LAT_START:half]), AC.spatial_sigma(vids[0][:, :, half:])
    internal_sp = AC.d_summary(m2.tolist(), sp2.tolist(), m1.tolist(), sp1.tolist())["D_sigma"]
    rows = []
    frame_rows = []
    glob_offset = 0
    for i, v in enumerate(vids):
        reg = v[:, :, LAT_START:]
        mu, s = AC.channel_stats(reg)
        sp = AC.spatial_sigma(reg)
        ds = AC.d_summary(mu.tolist(), s.tolist(), mu0.tolist(), s0.tolist())
        ds_sp = AC.d_summary(mu.tolist(), sp.tolist(), mu0.tolist(), sp0.tolist())["D_sigma"]
        g = (s0 / s).tolist()
        gsp = (sp0 / sp).tolist()
        rows.append({"label": label, "clip": i, "region": [LAT_START, int(v.shape[2])], **ds,
                     "D_sigma_spatial": ds_sp, "gain_min": min(g), "gain_max": max(g),
                     "gain_mean": sum(g) / len(g), "gain_spatial_mean": sum(gsp) / len(gsp),
                     "gain_overall_vs_spatial_max_absdiff": max(abs(a - b) for a, b in zip(g, gsp)),
                     "clip0_internal_D_sigma": internal["D_sigma"], "clip0_internal_D_mu": internal["D_mu"],
                     "clip0_internal_D_sigma_spatial": internal_sp,
                     "mu": mu.tolist(), "sigma": s.tolist(), "sigma_spatial": sp.tolist()})
        fm, fs = AC.per_frame_stats(v)
        start = 0 if i == 0 else LAT_START   # 連結後の時刻（clip ≥ 1 は凍結部を除く）
        for t in range(start, int(v.shape[2])):
            g_t = glob_offset + (t - start)
            for c in range(int(v.shape[1])):
                frame_rows.append([i, t, g_t, c, float(fm[c, t]), float(fs[c, t])])
        glob_offset += int(v.shape[2]) - start
    with open(out_dir / f"latent_frames_{label}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip", "t_local", "t_global", "channel", "mu", "sigma"])
        w.writerows(frame_rows)
    # 周期 5 の集計：フレーム σ（チャンネル平均）の、クリップ内平均からの比を t mod 5 ごとに
    arr = np.array(frame_rows, dtype=np.float64)
    period = {}
    for key, col in (("local", 1), ("global", 2)):
        res = {}
        for r in range(5):
            vals = []
            for i in range(len(vids)):
                sel = arr[(arr[:, 0] == i)]
                per_t = {}
                for row in sel:
                    per_t.setdefault(int(row[col]), []).append(row[5])
                means = {t: float(np.mean(v)) for t, v in per_t.items()}
                base = float(np.mean(list(means.values())))
                vals += [means[t] / base for t in means if t % 5 == r]
            res[r] = float(np.mean(vals)) if vals else None
        period[key] = res
    rows.append({"label": label, "period5_sigma_ratio": period})
    return rows


# --------------------------------------------------------------------------- #
# 書き出し
# --------------------------------------------------------------------------- #

def peak_rss_mib() -> float | None:
    """Windows：このプロセスのピーク作業セット（MiB）。"""
    try:
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        fn = ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
        if not fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return None
        return round(pmc.PeakWorkingSetSize / 2**20, 1)
    except Exception:  # noqa: BLE001
        return None


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def _f(v, nd=4):
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{nd}f}"


def run_records(specs: list[str]) -> list[dict]:
    """``--runs LABEL=<runs/<tag> の小さいフォルダ>``：run.json の clip 0 の latents_sha256・conditioning_sha256
    （``result.h3.phases.clips[0].encode.conditioning_sha256``）と、anchor_stats.json の clamp_hits
    （クリップ別、lo / hi。補正しないクリップは None）を読む。"""
    out = []
    for spec in specs:
        lb, p = spec.split("=", 1)
        d = (REPO / p) if not Path(p).is_absolute() else Path(p)
        run = json.loads((d / "run.json").read_text(encoding="utf-8"))
        clips = (((run.get("result") or {}).get("chain") or {}).get("clips")) or []
        ph = ((((run.get("result") or {}).get("h3") or {}).get("phases") or {}).get("clips")) or []
        cond0 = ((ph[0].get("encode") or {}).get("conditioning_sha256")) if ph else None
        st_path = d / "anchor_stats.json"
        st = json.loads(st_path.read_text(encoding="utf-8")) if st_path.is_file() else {}
        hits = []
        for c in st.get("clips") or []:
            g = c.get("correction")
            hits.append(None if g is None else [g.get("clamp_hits_lo", 0), g.get("clamp_hits_hi", 0)])
        out.append({"label": lb, "dir": str(d), "mode": run.get("mode"), "k": run.get("k"),
                    "seed": run.get("seed"), "error": run.get("error"),
                    "clip0_latents_sha256": clips[0].get("latents_sha256") if clips else None,
                    "clip0_conditioning_sha256": cond0,
                    "clamp_hits": hits})
    return out


def clip0_compare(runs: list[dict]) -> list[dict]:
    """``--runs`` のすべての組（a が先）で、clip 0 の latents_sha256（video・audio）と conditioning_sha256
    （positive・tags）が一致するか。先頭に前回の run（再現性の照合）を置いても、後ろの k0 対 k1 の組も並ぶ。"""
    out = []
    for x in range(len(runs)):
        for y in range(x + 1, len(runs)):
            a, b = runs[x], runs[y]
            la, lb_ = a["clip0_latents_sha256"] or {}, b["clip0_latents_sha256"] or {}
            ca, cb = a["clip0_conditioning_sha256"] or {}, b["clip0_conditioning_sha256"] or {}
            row = {"a": a["label"], "b": b["label"],
                   "latents_video": bool(la.get("video")) and la.get("video") == lb_.get("video"),
                   "latents_audio": bool(la.get("audio")) and la.get("audio") == lb_.get("audio"),
                   "conditioning_positive": bool(ca.get("positive")) and ca.get("positive") == cb.get("positive"),
                   "conditioning_tags": bool(ca.get("tags")) and ca.get("tags") == cb.get("tags")}
            row["all_match"] = all(row[k] for k in ("latents_video", "latents_audio", "conditioning_positive",
                                                    "conditioning_tags"))
            out.append(row)
    return out


def runs_md(runs: list[dict]) -> list[str]:
    out = ["## 実行の記録（--runs）", "",
           "| label | mode | k | seed | clip 0 latents video | clip 0 latents audio | clamp_hits lo+hi（clip 0..） "
           "| error |", "|---|---|---|---|---|---|---|---|"]
    for r in runs:
        sha = r["clip0_latents_sha256"] or {}
        hits = " ".join("—" if h is None else f"{h[0]}+{h[1]}" for h in r["clamp_hits"]) or "—"
        out.append(f"| {r['label']} | {r['mode']} | {r['k']} | {r['seed']} | {str(sha.get('video'))[:12]} | "
                   f"{str(sha.get('audio'))[:12]} | {hits} | {r['error'] or ''} |")
    out.append("")
    if len(runs) >= 2:
        for c in clip0_compare(runs):
            out.append(f"clip 0 の latents_sha256・conditioning_sha256 一致（{c['a']} 対 {c['b']}、clip 0 は補正しないので"
                       f"一致するはず）: video={c['latents_video']} audio={c['latents_audio']} "
                       f"cond.positive={c['conditioning_positive']} cond.tags={c['conditioning_tags']}"
                       + ("" if c["all_match"] else "　**不一致**"))
            out.append("")
    return out


def summary_md(name: str, labels: list[str], clips: dict, seams: dict, audio: dict, lat: list[dict],
               info: dict, runs: list[dict] | None = None) -> str:
    out = [f"# 指標の要約：{name}", "", f"作成: {info['written_at']}　所要: {info['seconds']} s　"
           f"ピーク作業セット: {info['peak_rss_mib']} MiB", ""]
    show = ["y_mean", "y_std", "y_p1", "y_p99", "ok_chroma", "hsv_s", "ok_a", "ok_b", "hue_deg", "sharp",
            "clip_hi", "clip_lo"]
    for lb in labels:
        out += [f"## 画素（クリップ別中央値）：{lb}", "",
                "| clip | frames | " + " | ".join(show) + " | Δchroma vs c0 | ΔRMS vs c0 | sharp / c0 |",
                "|---|---|" + "---|" * (len(show) + 3)]
        rows = clips[lb]
        c0 = rows[0] if rows else {}
        for r in rows:
            dc = (r["ok_chroma"] - c0["ok_chroma"]) if r.get("ok_chroma") is not None else None
            dr = (r["y_std"] - c0["y_std"]) if r.get("y_std") is not None else None
            sr = (r["sharp"] / c0["sharp"]) if (r.get("sharp") is not None and c0.get("sharp")) else None
            out.append(f"| {r['clip']} | {r['frames'][0]}–{r['frames'][1]} | "
                       + " | ".join(_f(r.get(k)) for k in show) + f" | {_f(dc)} | {_f(dr)} | {_f(sr, 3)} |")
        out.append("")
        out += [f"### 継ぎ目：{lb}", "", "| series | seam | new frame | step | step_norm | ramp N7 norm | "
                "ramp N14 norm | jump_ratio |", "|---|---|---|---|---|---|---|---|"]
        for r in seams[lb]:
            out.append(f"| {r['series']} | {r['seam']} | {r['new_frame']} | {_f(r['step'])} | {_f(r['step_norm'], 2)} | "
                       f"{_f(r['ramp_slope_N7_norm'], 2)} | {_f(r['ramp_slope_N14_norm'], 2)} | "
                       f"{_f(r['jump_ratio'], 2)} |")
        out.append("")
        if audio.get(lb):
            ref = {r["clip"]: r for r in audio.get(labels[0], [])}
            out += [f"### 音声：{lb}（Δ は {labels[0]} の同じクリップとの差）", "",
                    "| clip | LUFS | RMS dBFS | centroid Hz | ΔLUFS | ΔRMS dB | Δcentroid |", "|---|---|---|---|---|---|---|"]
            for r in audio[lb]:
                b = ref.get(r["clip"], {})

                def dd(k):
                    return (r[k] - b[k]) if (r.get(k) is not None and b.get(k) is not None) else None
                out.append(f"| {r['clip']} | {_f(r['lufs'], 2)} | {_f(r['rms_dbfs'], 2)} | "
                           f"{_f(r['spectral_centroid_hz'], 0)} | {_f(dd('lufs'), 2)} | {_f(dd('rms_dbfs'), 2)} | "
                           f"{_f(dd('spectral_centroid_hz'), 0)} |")
            out.append("")
    if lat:
        out += ["## 潜在（新規領域 [7:72]、基準 = clip 0 の [7:72]）", "",
                "| label | clip | Dσ | Dμ | Dσ(空間) | gain min | gain max | gain mean | gain(空間) mean | "
                "|g−g空間| max |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in lat:
            if "clip" not in r:
                continue
            out.append(f"| {r['label']} | {r['clip']} | {_f(r['D_sigma'])} | {_f(r['D_mu'])} | "
                       f"{_f(r['D_sigma_spatial'])} | {_f(r['gain_min'])} | {_f(r['gain_max'])} | "
                       f"{_f(r['gain_mean'])} | {_f(r['gain_spatial_mean'])} | "
                       f"{_f(r['gain_overall_vs_spatial_max_absdiff'])} |")
        for r in lat:
            if "clip" in r and r["clip"] == 0:
                out += ["", f"clip 0 内部の揺らぎ（{r['label']}、後半 [39:72] 対 前半 [7:39]）: "
                        f"Dσ={_f(r['clip0_internal_D_sigma'])} Dμ={_f(r['clip0_internal_D_mu'])} "
                        f"Dσ(空間)={_f(r['clip0_internal_D_sigma_spatial'])}"]
            if "period5_sigma_ratio" in r:
                out += ["", f"周期 5（{r['label']}、フレーム σ のクリップ平均比、t mod 5 = 0..4）: "
                        f"local={ {k: _f(v) for k, v in r['period5_sigma_ratio']['local'].items()} } "
                        f"global={ {k: _f(v) for k, v in r['period5_sigma_ratio']['global'].items()} }"]
        out.append("")
    if runs:
        out += runs_md(runs)
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Latent anchor スパイク：指標（CPU のみ）")
    ap.add_argument("--name", required=True, help="metrics/<name>/ に書く")
    ap.add_argument("--video", action="append", default=[], help="LABEL=mp4（最初が基準）")
    ap.add_argument("--latents", action="append", default=[], help="LABEL=clip*_video.pt のあるフォルダ")
    ap.add_argument("--clip-frames", help="例 243,243,243,243,243,243（省略時は基準 metadata の chain.clip_num_frames）")
    ap.add_argument("--max-frames", type=int, help="煙テスト用：先頭のフレーム数だけ読む")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--runs", action="append", default=[],
                    help="LABEL=runs/<tag>（run.json・anchor_stats.json のある小さいフォルダ）。clip 0 の latents・"
                         "conditioning の sha をすべての組で照合する（--video / --latents の基準とは無関係）")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.name):
        print("--name は英数字・._-")
        return 2
    started = time.perf_counter()
    if args.clip_frames:
        clip_frames = [int(v) for v in args.clip_frames.split(",")]
    else:
        clip_frames = json.loads(BASELINE_META.read_text(encoding="utf-8"))["chain"]["clip_num_frames"]
    regs, seams_px, new_starts = regions(clip_frames)
    out_dir = HERE / "metrics" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    labels, clips, seams, audio, probes = [], {}, {}, {}, {}
    for spec in args.video:
        lb, p = spec.split("=", 1)
        mp4 = (REPO / p) if not Path(p).is_absolute() else Path(p)
        t = time.perf_counter()
        cols, info = video_frames(mp4, args.max_frames)
        info["seconds_video"] = round(time.perf_counter() - t, 1)
        expect = regs[-1][1]
        if not args.max_frames and info["frames_read"] != expect:
            print(f"[metrics] 警告: {lb} のフレーム数 {info['frames_read']} が幾何の {expect} と違う")
        with open(out_dir / f"frames_{lb}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame"] + FRAME_KEYS)
            for i in range(info["frames_read"]):
                w.writerow([i] + [cols[k][i] for k in FRAME_KEYS])
        labels.append(lb)
        clips[lb] = clip_medians(cols, regs)
        seams[lb] = seam_metrics(cols, regs, new_starts)
        t = time.perf_counter()
        audio[lb] = [] if (args.no_audio or args.max_frames) else audio_metrics(mp4, regs)
        info["seconds_audio"] = round(time.perf_counter() - t, 1)
        probes[lb] = {"path": str(mp4), **info}
        print(f"[metrics] {lb}: {info['frames_read']} frames, video {info['seconds_video']} s, "
              f"audio {info['seconds_audio']} s")
    write_csv(out_dir / "clips.csv", [{"label": lb, **r} for lb in labels for r in clips[lb]])
    write_csv(out_dir / "seams.csv", [{"label": lb, **r} for lb in labels for r in seams[lb]])
    write_csv(out_dir / "audio.csv", [{"label": lb, **r} for lb in labels for r in audio[lb]])
    lat: list[dict] = []
    for spec in args.latents:
        lb, p = spec.split("=", 1)
        d = (REPO / p) if not Path(p).is_absolute() else Path(p)
        lat += latent_metrics(d, lb, out_dir)
    write_csv(out_dir / "latents.csv", [r for r in lat if "clip" in r])
    runs = run_records(args.runs)
    info = {"name": args.name, "clip_frames": clip_frames, "regions": regs, "seams_px": seams_px,
            "new_starts": new_starts, "videos": probes, "latents": args.latents,
            "seconds": round(time.perf_counter() - started, 1), "peak_rss_mib": peak_rss_mib(),
            "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "max_frames": args.max_frames, "runs": runs,
            "runs_clip0_compare": clip0_compare(runs)}
    (out_dir / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "summary.md").write_text(summary_md(args.name, labels, clips, seams, audio, lat, info, runs), encoding="utf-8")
    print(f"[metrics] 書き出し: {out_dir}（{info['seconds']} s、ピーク作業セット {info['peak_rss_mib']} MiB）")
    return 0


if __name__ == "__main__":
    # CPU のみ：スクリプトとして実行したときだけ GPU を隠す（import では環境を変えない。torch.cuda に触れる前）
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.exit(main())
