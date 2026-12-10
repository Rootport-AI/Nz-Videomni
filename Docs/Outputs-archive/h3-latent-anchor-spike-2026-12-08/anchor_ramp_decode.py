r"""Latent anchor スパイク：ランプ追試（デコードのみ、2026-12-10）。

計画 ``humble-scribbling-cupcake-of-39684354-...md``（「Latent anchor ランプ追試計画（デコードのみ）」）の
「スクリプト」「式」「関門」を実装する。本番コードは変更しない。既存のスパイクのスクリプトも変更しない
（``anchor_core.apply_correction`` と ``anchor_offline.concat`` / ``frames_of`` を import し、復号器の読み込みは
``anchor_offline.main()`` から写した）。

入力: ``outputs/h3-latent-anchor-spike-2026-12-08/runs/v2_{atago,takao,marine}_k1/clip{0..5}_video.pt``
（[1,24,72,72,56] fp32、mode a・k=1・N=0・clamp [0.86,1.19] で補正済み）と、同じ run の
``Docs/.../runs/v2_<組>_k1/anchor_stats.json``・``run.json``。

方式（tag）::

    U0  : 保存済みの潜在をそのまま連結（関門用）
    R7  : anchor_core のランプ N=7 （w_t = min(1,(t+1)/N)。t=N-1 で全開）
    R14 : 同 N=14
    Z14 : w_t = min(1, t/N)、x'_t = pre_t·(1+w_t(g−1)) + w_t·s   （h なし）
    C14 : x'_t = Z14_t + (1−w_t)·h、h = mean(pre[2:7]) − mean(pre[7:12])（チャンネル別）

    逆算 : pre[:,:,7:] = (saved[:,:,7:] − s)/g、pre[:,:,0:7] = saved[:,:,0:7]
           g = clips[i].correction.gain（クランプ後）、s = shift_at_k（fp32、[1,24,1,1,1]）
    全開の区間（R_N は [7+N−1:]、Z14・C14 は t ≥ N = [7+N:]）は保存値と 1e-5 以内の一致を assert し、保存値を写す
    （末尾と引き継ぎ部分を U とビット単位で同じにする。Z14 は計画に明記が無いが、C14 = Z14 + … の定義と
    事前検査 5 のために同じ扱いにした）。

リポジトリのルートから（Git Bash）::

    PY=./.venv-engine-h3/Scripts/python.exe; S=Docs/Outputs-archive/h3-latent-anchor-spike-2026-12-08/anchor_ramp_decode.py
    $PY -I $S --dry-run                                  # CPU：事前検査 1〜5（3 組 × 5 方式）
    $PY -I $S --audio-selftest --audio-check packets     # CPU：音声付けの経路と判定だけを試す
    $PY -I $S --gate-only --audio-check packets          # GPU：U0 を 3 本デコード → 関門（framemd5）
    $PY -I $S --gate-compare                             # CPU：関門の比較だけ（U0 の mp4 が既にあるとき）
    $PY -I $S --variants R7,R14,Z14,C14 --audio-check packets   # GPU：残り 12 本（関門の通過が ramp_run.json に必要）

    --audio-check（デコードでは必須）：strict = 計画どおり ffprobe の音声 start_time・duration の完全一致。
    packets = start_time 一致 + 音声パケット全件一致 + |Δduration_ts| < 1024。計画のコマンドの -c copy は、
    パケットが全件同一でも duration が 11 標本短く出る（CPU 試験、2026-12-10）ので strict は必ず外れる。

出力: 動画 ``outputs/.../ramp/<組>_<tag>/output.mp4``（k1 の音声を -c copy で付けたもの。潜在は保存しない）、
記録 ``Docs/.../ramp/ramp_run.json``（dry-run は ``ramp/ramp_dry_run.json``）。
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
DRY = "--dry-run" in sys.argv
CPU_ONLY = DRY or "--gate-compare" in sys.argv or "--audio-selftest" in sys.argv
if CPU_ONLY:
    # torch を import する前に GPU を隠す（計画「--dry-run」）
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import anchor_core as AC  # noqa: E402
import anchor_offline as AO  # noqa: E402

SPIKE = "h3-latent-anchor-spike-2026-12-08"
BIG = REPO / "outputs" / SPIKE
SMALL_RAMP = HERE / "ramp"
BIG_RAMP = BIG / "ramp"
FFMPEG = REPO / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe"
FFPROBE = REPO / "tools" / "ffmpeg" / "bin" / "ffprobe.exe"

PAIRS = ("atago", "takao", "marine")
#: tag → (方式, N)
VARIANTS = {"U0": ("U", 0), "R7": ("R", 7), "R14": ("R", 14), "Z14": ("Z", 14), "C14": ("C", 14)}
FZ = AC.ANCHOR_START            # 7（凍結長・新規領域の開始）
CLAMP = (0.86, 1.19)
N_CLIPS = 6
CLIP_SHAPE = [1, 24, 72, 72, 56]
N_NEW = 65
CONCAT_LATENTS = 397
EXPECT_FRAMES = 1348
FPS = 24
TOL = 1e-5
#: h の印：mean_c |h_c| がこの倍率 × mean_c |pre[7]−pre[6]| を超える継ぎ目（記録のみ。式は直さない）
H_FLAG_RATIO = 2.0
GATE_MAX_DY = 1


def log(msg: str) -> None:
    print(f"[anchor_ramp] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# 入力
# --------------------------------------------------------------------------- #

def latents_sha256(t: torch.Tensor) -> str:
    """写し：``engine_h3/chain_h3.py`` の ``latents_sha256``（CPU fp32 contiguous のバイト列）。"""
    return hashlib.sha256(t.detach().to(torch.float32).cpu().contiguous().numpy().tobytes()).hexdigest()


def k1_big(p: str) -> Path:
    return BIG / "runs" / f"v2_{p}_k1"


def k0_big(p: str) -> Path:
    return BIG / "runs" / f"v2_{p}_k0"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _vec(values) -> torch.Tensor:
    t = torch.tensor([float(v) for v in values], dtype=torch.float32)
    if t.numel() != 24:
        raise RuntimeError(f"チャンネル数 {t.numel()}（24 のはず）")
    return t.view(1, 24, 1, 1, 1)


def _maxdiff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.to(torch.float32) - b.to(torch.float32)).abs().max())


def load_pair(p: str) -> dict:
    """k1 の潜在・anchor_stats・run.json を読み、事前検査 1（sha と条件）を行う。"""
    stats = _json(HERE / "runs" / f"v2_{p}_k1" / "anchor_stats.json")
    run = _json(HERE / "runs" / f"v2_{p}_k1" / "run.json")
    run0 = _json(HERE / "runs" / f"v2_{p}_k0" / "run.json")
    problems: list[str] = []

    def need(cond: bool, what: str) -> None:
        if not cond:
            problems.append(what)

    need(stats.get("mode") == "a", f"mode={stats.get('mode')!r}（a のはず）")
    need(float(stats.get("k")) == 1.0, f"k={stats.get('k')}")
    need(int(stats.get("N")) == 0, f"N={stats.get('N')}")
    need([float(v) for v in stats.get("clamp") or []] == list(CLAMP), f"clamp={stats.get('clamp')}")
    need(int(stats.get("anchor_start")) == FZ, f"anchor_start={stats.get('anchor_start')}")
    need(run.get("mode") == "a" and float(run.get("k")) == 1.0 and int(run.get("N")) == 0,
         f"run.json mode/k/N = {run.get('mode')}/{run.get('k')}/{run.get('N')}")
    clips_rec = stats.get("clips") or []
    need(len(clips_rec) == N_CLIPS, f"anchor_stats の clips が {len(clips_rec)} 件")
    for i, c in enumerate(clips_rec):
        need(int(c.get("call")) == i, f"clip {i}: call={c.get('call')}")
        need(list(c.get("shape") or []) == CLIP_SHAPE, f"clip {i}: shape={c.get('shape')}")
        if i == 0:
            need(int(c.get("frozen")) == 0 and "anchor" in c, f"clip 0: frozen={c.get('frozen')} / anchor なし")
            continue
        cc = c.get("correction") or {}
        need(int(cc.get("frozen", -1)) == FZ and int(cc.get("n_new", -1)) == N_NEW,
             f"clip {i}: frozen={cc.get('frozen')} n_new={cc.get('n_new')}")
        need(float(cc.get("k", -1)) == 1.0 and int(cc.get("N", -1)) == 0, f"clip {i}: k={cc.get('k')} N={cc.get('N')}")
        w = cc.get("weights") or []
        need(len(w) == N_NEW and all(float(v) == 1.0 for v in w), f"clip {i}: 重みがすべて 1 ではない")
        need([float(v) for v in cc.get("clamp") or []] == list(CLAMP), f"clip {i}: clamp={cc.get('clamp')}")
    shas_run = [cl["latents_sha256"]["video"] for cl in run["result"]["chain"]["clips"]]
    shas0_run = [cl["latents_sha256"]["video"] for cl in run0["result"]["chain"]["clips"]]
    saved, shas = [], []
    for i in range(N_CLIPS):
        t = torch.load(k1_big(p) / f"clip{i}_video.pt", map_location="cpu")
        need(t.dtype == torch.float32 and list(t.shape) == CLIP_SHAPE, f"clip{i}_video.pt: {t.dtype} {list(t.shape)}")
        sh = latents_sha256(t)
        shas.append(sh)
        need(sh == shas_run[i], f"clip{i}_video.pt の sha {sh[:12]} が run.json {shas_run[i][:12]} と違う")
        saved.append(t)
    k0c1 = torch.load(k0_big(p) / "clip1_video.pt", map_location="cpu")
    sh0 = latents_sha256(k0c1)
    need(sh0 == shas0_run[1], f"k0 clip1_video.pt の sha {sh0[:12]} が k0 run.json {shas0_run[1][:12]} と違う")
    need(shas[0] == shas0_run[0], "k1 と k0 の clip 0 の sha が違う")
    anchor = stats["anchor"]
    need(list(anchor.get("region") or []) == [FZ, 72], f"anchor region={anchor.get('region')}")
    return {"pair": p, "stats": stats, "saved": saved, "k0_clip1": k0c1,
            "mu0": torch.tensor(anchor["mu0"], dtype=torch.float32),
            "sigma0": torch.tensor(anchor["sigma0"], dtype=torch.float32),
            "check1": {"pass": not problems, "problems": problems, "sha_k1": shas, "sha_k0_clip1": sh0,
                       "sha_k0_clip0_equals_k1": shas[0] == shas0_run[0]}}


# --------------------------------------------------------------------------- #
# 式
# --------------------------------------------------------------------------- #

def invert(saved: torch.Tensor, g: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    pre = saved.clone()
    pre[:, :, FZ:] = (saved[:, :, FZ:] - s) / g
    return pre


def ramp_R(pre: torch.Tensor, saved: torch.Tensor, mu0, sigma0, N: int) -> tuple[torch.Tensor, dict]:
    out, rec = AC.apply_correction(pre, FZ, mu0, sigma0, k=1.0, N=N, clamp=CLAMP)
    full = FZ + N - 1
    d_full = _maxdiff(out[:, :, full:], saved[:, :, full:])
    if not d_full <= TOL:
        raise AssertionError(f"R{N}: 全開の区間 [{full}:] が保存値と {d_full:.3e} 違う（> {TOL}）")
    if not torch.equal(out[:, :, :FZ], saved[:, :, :FZ]):
        raise AssertionError(f"R{N}: 凍結部が変わった")
    out[:, :, full:] = saved[:, :, full:]
    return out, {"full_from": full, "full_maxdiff": d_full, "weights_head": rec["weights"][:N + 1],
                 "gain_recomputed": rec["gain"]}


def _z_weights(N: int) -> torch.Tensor:
    t = torch.arange(N_NEW, dtype=torch.float32)
    return torch.clamp(t / float(N), max=1.0).view(1, 1, N_NEW, 1, 1)


def ramp_Z(pre, saved, g, s, N: int, h: torch.Tensor | None) -> tuple[torch.Tensor, dict]:
    """Z14（h=None）と C14（h あり）。t ≥ N（全開）は保存値と照合してから保存値を写す。"""
    w = _z_weights(N)
    new = pre[:, :, FZ:]
    z = new * (1.0 + w * (g - 1.0)) + w * s
    if h is not None:
        z = z + (1.0 - w) * h
    out = pre.clone()
    out[:, :, FZ:] = z
    full = FZ + N
    d_full = _maxdiff(out[:, :, full:], saved[:, :, full:])
    if not d_full <= TOL:
        raise AssertionError(f"{'C' if h is not None else 'Z'}{N}: 全開の区間 [{full}:] が保存値と {d_full:.3e} 違う")
    out[:, :, full:] = saved[:, :, full:]
    if not bool(torch.isfinite(out).all()):
        raise RuntimeError("NaN／Inf")
    return out, {"full_from": full, "full_maxdiff": d_full,
                 "weights_head": [float(v) for v in w.view(-1)[:N + 1].tolist()]}


def _cmean(x: torch.Tensor) -> torch.Tensor:
    """チャンネル別の平均（次元 0,2,3,4、float64 で集計して fp32 へ）。"""
    return x.to(torch.float64).mean(dim=(0, 2, 3, 4)).to(torch.float32)


def h_of(pre: torch.Tensor) -> torch.Tensor:
    return (_cmean(pre[:, :, 2:7]) - _cmean(pre[:, :, 7:12])).view(1, 24, 1, 1, 1)


def build_pair(P: dict, tags: list[str]) -> dict:
    """事前検査 2〜5 と、各方式の 6 クリップ（clip 0 は保存値のまま）。"""
    saved, stats = P["saved"], P["stats"]
    mu0, sigma0 = P["mu0"], P["sigma0"]
    pres, gs, ss = [saved[0]], [None], [None]
    c3, hrec, stat_d = [], [], []
    for i in range(1, N_CLIPS):
        cc = stats["clips"][i]["correction"]
        g, s = _vec(cc["gain"]), _vec(cc["shift_at_k"])
        pre = invert(saved[i], g, s)
        pres.append(pre)
        gs.append(g)
        ss.append(s)
        # 事前検査 3：U を apply_correction で掛け直した値と保存値
        u, _ = AC.apply_correction(pre, FZ, mu0, sigma0, k=1.0, N=0, clamp=CLAMP)
        c3.append(_maxdiff(u, saved[i]))
        del u
        # 参考：逆算した新規領域の統計と、記録の μ/σ（補正前）の差
        mu, sg = AC.channel_stats(pre[:, :, FZ:])
        stat_d.append({"clip": i, "mu_maxdiff": float((mu - torch.tensor(cc["mu"])).abs().max()),
                       "sigma_maxdiff": float((sg - torch.tensor(cc["sigma"])).abs().max())})
        # h の記録（継ぎ目 i = Clip i と Clip i+1 の間 = clip i の頭）
        h = h_of(pre).view(-1)
        d = (_cmean(pre[:, :, 7:8]) - _cmean(pre[:, :, 6:7])).view(-1)
        ah, as_, ad = h.abs(), s.view(-1).abs(), d.abs()
        ratio = float(ah.mean() / ad.mean()) if float(ad.mean()) > 0 else float("inf")
        hrec.append({"seam": i, "clip": i, "abs_h": [float(v) for v in ah], "abs_s": [float(v) for v in as_],
                     "abs_d76": [float(v) for v in ad], "h": [float(v) for v in h],
                     "mean_abs_h": float(ah.mean()), "mean_abs_s": float(as_.mean()), "mean_abs_d76": float(ad.mean()),
                     "ratio_mean_abs_h_over_d76": ratio,
                     "channels_abs_h_gt_ratio_x_d76": int((ah > H_FLAG_RATIO * ad).sum()),
                     "flag_motion": bool(ratio > H_FLAG_RATIO)})
    c2 = _maxdiff(pres[1], P["k0_clip1"])
    variants, c4, c5, notes = {}, {}, {}, {}
    for tag in tags:
        kind, N = VARIANTS[tag]
        clips = [saved[0]]
        info = []
        for i in range(1, N_CLIPS):
            if kind == "U":
                clips.append(saved[i])
                continue
            if kind == "R":
                v, r = ramp_R(pres[i], saved[i], mu0, sigma0, N)
            else:
                v, r = ramp_Z(pres[i], saved[i], gs[i], ss[i], N, h_of(pres[i]) if kind == "C" else None)
            r["clip"] = i
            r["ramp_maxdiff_vs_U"] = _maxdiff(v[:, :, FZ:r["full_from"]], saved[i][:, :, FZ:r["full_from"]])
            info.append(r)
            clips.append(v)
        if kind != "U":
            c4[tag] = {"max_full_maxdiff": max(r["full_maxdiff"] for r in info),
                       "per_clip": [{k: r[k] for k in ("clip", "full_from", "full_maxdiff", "ramp_maxdiff_vs_U")}
                                    for r in info],
                       "weights_head": info[0]["weights_head"]}
            notes[tag] = info
        # 事前検査 5：clip i[0:7] == clip i−1[65:72]（ビット単位）と、末尾が U と同じこと
        c5[tag] = {"head_equals_prev_tail": all(torch.equal(clips[i][:, :, 0:FZ], clips[i - 1][:, :, 72 - FZ:72])
                                                for i in range(1, N_CLIPS)),
                   "tail_equals_U": all(torch.equal(clips[i][:, :, 72 - FZ:], saved[i][:, :, 72 - FZ:])
                                        for i in range(N_CLIPS))}
        variants[tag] = clips
    return {"pres": pres, "variants": variants, "h": hrec,
            "check2": {"max_diff_inverted_clip1_vs_k0_clip1": c2, "pass": c2 <= TOL},
            "check3": {"max_diff_U_reapplied_vs_saved": c3, "max": max(c3), "pass": max(c3) <= TOL},
            "check4": {"per_variant": c4, "pass": all(v["max_full_maxdiff"] <= TOL for v in c4.values())},
            "check5": {"per_variant": c5, "pass": all(v["head_equals_prev_tail"] and v["tail_equals_U"]
                                                      for v in c5.values())},
            "inverted_stats_vs_recorded": stat_d}


def concat_variant(clips: list[torch.Tensor]) -> tuple[torch.Tensor, list[int]]:
    cat, starts = AO.concat(clips)
    if int(cat.shape[2]) != CONCAT_LATENTS:
        raise AssertionError(f"連結が {cat.shape[2]} 潜在（{CONCAT_LATENTS} のはず）")
    return cat, starts


def outside_ramp_equal(cat_v: torch.Tensor, cat_u: torch.Tensor, starts: list[int], N: int) -> bool:
    """ランプ区間 [start_i+7, start_i+7+N)（i ≥ 1）の外が U と完全に同じこと（参考の検査）。"""
    mask = torch.ones(int(cat_u.shape[2]), dtype=torch.bool)
    for st in starts[1:]:
        mask[st + FZ:st + FZ + N] = False
    return bool(torch.equal(cat_v[:, :, mask], cat_u[:, :, mask]))


# --------------------------------------------------------------------------- #
# ffmpeg
# --------------------------------------------------------------------------- #

def ffprobe_streams(mp4: Path) -> list[dict]:
    r = subprocess.run([str(FFPROBE), "-v", "error", "-show_streams", "-of", "json", str(mp4)],
                       capture_output=True, text=True, check=True)
    return json.loads(r.stdout)["streams"]


def _stream(streams: list[dict], kind: str) -> dict | None:
    return next((s for s in streams if s.get("codec_type") == kind), None)


def audio_packets_md5(mp4: Path) -> list[str]:
    """音声ストリームのパケットごとの (pts, dts, duration, size, md5)（-c copy -f framemd5）。"""
    r = subprocess.run([str(FFMPEG), "-v", "error", "-i", str(mp4), "-map", "0:a:0", "-c", "copy", "-f", "framemd5",
                        "-"], capture_output=True, text=True, check=True)
    return [ln for ln in r.stdout.splitlines() if ln and not ln.startswith("#")]


#: --audio-check の判定
#:   strict  : 計画どおり。ffprobe の音声 start_time と duration の文字列が k1 と完全一致
#:   packets : start_time が一致し、音声パケット（pts・dts・duration・size・md5）が全件一致し、
#:             |Δduration_ts| < 1 AAC フレーム（1024 標本）。2026-12-10 の CPU 試験で、計画のコマンドの
#:             -c copy はパケットが全件同一でも mp4 の duration が 11 標本（0.34 ms）短く出たため用意した。
AUDIO_CHECKS = ("strict", "packets")


def mux_audio(video_tmp: Path, k1_mp4: Path, out: Path, audio_check: str) -> dict:
    """映像だけの一時ファイルに k1 の音声を -c copy で付け、ffprobe で確かめてから output.mp4 へ改名する。"""
    if audio_check not in AUDIO_CHECKS:
        raise ValueError(f"audio_check={audio_check!r}")
    mux_tmp = out.with_name("output.mux.tmp.mp4")
    try:
        r = subprocess.run([str(FFMPEG), "-v", "error", "-y", "-i", str(video_tmp), "-i", str(k1_mp4),
                            "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", str(mux_tmp)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg（音声付け）が失敗: {r.stderr[-800:]}")
        got, ref = ffprobe_streams(mux_tmp), ffprobe_streams(k1_mp4)
        ga, ra, gv = _stream(got, "audio"), _stream(ref, "audio"), _stream(got, "video")
        if ga is None or ra is None or gv is None:
            raise RuntimeError("ffprobe: 映像または音声のストリームが無い")
        chk = {"audio_start_time": [ga.get("start_time"), ra.get("start_time")],
               "audio_duration": [ga.get("duration"), ra.get("duration")],
               "audio_duration_ts": [ga.get("duration_ts"), ra.get("duration_ts")],
               "audio_nb_frames": [ga.get("nb_frames"), ra.get("nb_frames")],
               "video_nb_frames": gv.get("nb_frames"), "audio_check": audio_check}
        strict_ok = ga.get("start_time") == ra.get("start_time") and ga.get("duration") == ra.get("duration")
        chk["strict_equal"] = strict_ok
        if audio_check == "strict":
            if not strict_ok:
                raise RuntimeError(f"音声の start_time / 長さが k1 と違う: {chk}")
        else:
            pa, pr = audio_packets_md5(mux_tmp), audio_packets_md5(k1_mp4)
            chk["audio_packets"] = [len(pa), len(pr)]
            chk["audio_packets_identical"] = pa == pr
            dts = abs(int(ga.get("duration_ts") or 0) - int(ra.get("duration_ts") or 0))
            if ga.get("start_time") != ra.get("start_time") or pa != pr or dts >= 1024:
                raise RuntimeError(f"音声が k1 と違う（packets 判定）: {chk}")
        if int(gv.get("nb_frames") or 0) != EXPECT_FRAMES:
            raise RuntimeError(f"映像のフレーム数 {gv.get('nb_frames')}（{EXPECT_FRAMES} のはず）")
        os.replace(mux_tmp, out)
        video_tmp.unlink()
        chk["pass"] = True
        return chk
    except BaseException:
        for f in (mux_tmp, video_tmp):
            try:
                f.unlink()
            except FileNotFoundError:
                pass
        raise


def framemd5(mp4: Path) -> list[str]:
    """映像ストリームのフレームごとの md5（ffmpeg -map 0:v:0 -f framemd5）。"""
    r = subprocess.run([str(FFMPEG), "-v", "error", "-i", str(mp4), "-map", "0:v:0", "-f", "framemd5", "-"],
                       capture_output=True, text=True, check=True)
    out = []
    for line in r.stdout.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",")]
        out.append(parts[-1])
    return out


def iter_y(mp4: Path, width: int, height: int):
    """yuv420p のまま（色変換なし）フレームを読み、Y 平面を uint8 [H, W] で返す。"""
    n = width * height * 3 // 2
    proc = subprocess.Popen([str(FFMPEG), "-v", "error", "-i", str(mp4), "-map", "0:v:0", "-f", "rawvideo",
                             "-pix_fmt", "yuv420p", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            bufsize=n * 2)
    try:
        while True:
            buf = proc.stdout.read(n)
            if not buf:
                break
            if len(buf) != n:
                raise RuntimeError("ffmpeg: 半端なフレーム")
            yield np.frombuffer(buf, dtype=np.uint8, count=width * height).reshape(height, width)
    finally:
        proc.stdout.close()
        proc.wait()


def max_abs_dy(a: Path, b: Path) -> dict:
    va = _stream(ffprobe_streams(a), "video")
    w, h = int(va["width"]), int(va["height"])
    worst, n, per = 0, 0, []
    for ya, yb in zip(iter_y(a, w, h), iter_y(b, w, h)):
        d = int(np.abs(ya.astype(np.int16) - yb.astype(np.int16)).max())
        per.append(d)
        worst = max(worst, d)
        n += 1
    return {"frames_compared": n, "max_abs_dY": worst, "frames_with_diff": int(sum(1 for v in per if v))}


def gate_compare(p: str) -> dict:
    u0 = BIG_RAMP / f"{p}_U0" / "output.mp4"
    ref = k1_big(p) / "output.mp4"
    if not u0.is_file():
        return {"pass": False, "error": f"{u0} がありません"}
    ma, mb = framemd5(u0), framemd5(ref)
    mism = [i for i, (x, y) in enumerate(zip(ma, mb)) if x != y]
    rec = {"u0": str(u0.relative_to(REPO)), "k1": str(ref.relative_to(REPO)), "frames_u0": len(ma),
           "frames_k1": len(mb), "framemd5_mismatches": len(mism), "first_mismatch": mism[0] if mism else None}
    if len(ma) == len(mb) == EXPECT_FRAMES and not mism:
        rec.update(result="framemd5 で全フレーム一致", pass_by="framemd5", **{"pass": True})
        return rec
    if len(ma) != len(mb) or len(ma) != EXPECT_FRAMES:
        rec.update(result="フレーム数が違う", **{"pass": False})
        return rec
    dy = max_abs_dy(u0, ref)
    rec["max_abs_dY"] = dy
    ok = dy["frames_compared"] == EXPECT_FRAMES and dy["max_abs_dY"] <= GATE_MAX_DY
    rec.update(result=(f"framemd5 は {len(mism)} フレーム不一致、最大 |ΔY| = {dy['max_abs_dY']} ≤ {GATE_MAX_DY} で通過"
                       if ok else f"最大 |ΔY| = {dy['max_abs_dY']} > {GATE_MAX_DY}：デコードの経路が本番と違う（比較は無効）"),
               pass_by="max_abs_dY" if ok else None, **{"pass": ok})
    return rec


# --------------------------------------------------------------------------- #
# 記録
# --------------------------------------------------------------------------- #

FORMULAS = {
    "inversion": "pre[:,:,7:] = (saved[:,:,7:] − s)/g ; pre[:,:,0:7] = saved[:,:,0:7] ; "
                 "g = clips[i].correction.gain（クランプ後）, s = shift_at_k（fp32, [1,24,1,1,1]）",
    "R_N": "AC.apply_correction(pre, 7, mu0, sigma0, k=1, N=N, clamp=[0.86,1.19])（w_t = min(1,(t+1)/N)）; "
           "[7+N−1:] は保存値と 1e-5 以内を assert して保存値を写す",
    "Z14": "w_t = min(1, t/N) ; x'_t = pre_t·(1+w_t(g−1)) + w_t·s ; t ≥ N は保存値と 1e-5 以内を assert して保存値を写す",
    "C14": "h = mean_c(pre[:,:,2:7]) − mean_c(pre[:,:,7:12]) ; x'_t = Z14_t + (1−w_t)·h ; t ≥ N は保存値を写す（k=1 でのみ定義）",
    "h_flag": f"mean_c|h| > {H_FLAG_RATIO} × mean_c|pre[7]−pre[6]| の継ぎ目に flag_motion（記録のみ）",
    "concat": "anchor_offline.concat：clip 0 全体 + 各クリップの [7:]（397 潜在 → 1348 フレーム）",
    "t": "t = 0..64 は新規領域の番号（潜在フレーム 7+t）。継ぎ目 i（1..5）は clip i の頭",
}


def load_record(path: Path) -> dict:
    if path.is_file():
        return _json(path)
    return {"plan": "humble-scribbling-cupcake-of-39684354-2201-4901-9d04-ea0c0774ac82.md（ランプ追試）",
            "formulas": FORMULAS, "variants": {k: {"kind": v[0], "N": v[1]} for k, v in VARIANTS.items()},
            "clamp": list(CLAMP), "tolerance": TOL, "pairs": {}, "decodes": {}, "gate": {}, "invocations": []}


def save_record(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def pair_summary(P: dict, B: dict) -> dict:
    return {"inputs_sha256_k1": P["check1"]["sha_k1"], "input_sha256_k0_clip1": P["check1"]["sha_k0_clip1"],
            "prechecks": {"1_sha_and_conditions": {k: v for k, v in P["check1"].items() if not k.startswith("sha_k")},
                          "2_inverted_clip1_vs_k0": B["check2"], "3_U_reapplied_vs_saved": B["check3"],
                          "4_full_strength_vs_saved": B["check4"], "5_head_equals_prev_tail": B["check5"],
                          "inverted_stats_vs_recorded": B["inverted_stats_vs_recorded"],
                          "outside_ramp_equals_U": B.get("outside_ramp_equal")},
            "h": B["h"], "flagged_seams": [r["seam"] for r in B["h"] if r["flag_motion"]]}


def all_pass(B: dict, P: dict) -> bool:
    return (P["check1"]["pass"] and B["check2"]["pass"] and B["check3"]["pass"] and B["check4"]["pass"]
            and B["check5"]["pass"] and all((B.get("outside_ramp_equal") or {}).values()))


def print_pair(p: str, P: dict, B: dict) -> None:
    log(f"[{p}] 1 sha・条件: {'OK' if P['check1']['pass'] else 'NG ' + '; '.join(P['check1']['problems'])}")
    log(f"[{p}] 2 逆算 clip1 対 k0 clip1 最大差 = {B['check2']['max_diff_inverted_clip1_vs_k0_clip1']:.3e}")
    log(f"[{p}] 3 U 掛け直し 対 保存値 最大差 = " + ", ".join(f"{v:.3e}" for v in B["check3"]["max_diff_U_reapplied_vs_saved"]))
    for tag, v in B["check4"]["per_variant"].items():
        log(f"[{p}] 4 {tag} 全開区間 最大差 = {v['max_full_maxdiff']:.3e}（clip 別 "
            + ", ".join(f"{r['full_maxdiff']:.2e}" for r in v["per_clip"]) + "）")
    for tag, v in B["check5"]["per_variant"].items():
        log(f"[{p}] 5 {tag} head==prev tail {v['head_equals_prev_tail']} tail==U {v['tail_equals_U']} "
            f"ランプ外==U {(B.get('outside_ramp_equal') or {}).get(tag)}")
    for r in B["h"]:
        log(f"[{p}] h 継ぎ目 {r['seam']}: mean|h| {r['mean_abs_h']:.4f} mean|s| {r['mean_abs_s']:.4f} "
            f"mean|pre7−pre6| {r['mean_abs_d76']:.4f} 比 {r['ratio_mean_abs_h_over_d76']:.2f} "
            f"ch(|h|>{H_FLAG_RATIO:g}|d|) {r['channels_abs_h_gt_ratio_x_d76']}/24"
            + ("  ← 印（動きの可能性）" if r["flag_motion"] else ""))


# --------------------------------------------------------------------------- #
# デコード（anchor_offline.main() から写した部分）
# --------------------------------------------------------------------------- #

def open_decoder(load_payload: Path, rec: dict):
    from anchor_run import sol_vae_path_from_manifest  # noqa: PLC0415
    from engine_h3 import pipeline_h3 as P  # noqa: PLC0415
    from engine_h3 import sol_vae as SV  # noqa: PLC0415

    msg = json.loads(Path(load_payload).read_text(encoding="utf-8"))
    d = P.H3LoadOptions()
    options = P.H3LoadOptions(blocks_on_gpu=int(msg.get("blocks_on_gpu", d.blocks_on_gpu)),
                              attention_backend=str(msg.get("attention_backend") or d.attention_backend),
                              block_swap_prefetch=bool(msg.get("block_swap_prefetch", d.block_swap_prefetch)),
                              deterministic=bool(msg.get("deterministic", d.deterministic)))
    paths = P.H3Paths(transformer=str(msg["transformer_path"]), text_encoder=str(msg["text_encoder_path"]),
                      video_vae=str(msg["video_vae_path"]), audio_vae=str(msg["audio_vae_path"]),
                      tokenizer_dir=str(msg["tokenizer_dir"]))
    device = torch.device("cuda")
    pipe = P.H3Pipeline(paths, options, device=device, progress=lambda *a, **k: None, log=log)
    rec["build_report"] = pipe.load()
    sol_path = sol_vae_path_from_manifest()
    problem = SV.file_fallback(sol_path) or (SV.file_problems(sol_path) or [None])[0] or SV.kitchen_problem()
    if problem:
        pipe.close()
        raise RuntimeError(f"Sol-H3-VAE が使えません: {problem}")
    t0 = time.perf_counter()
    dec = SV.SolDecoder.from_file(sol_path, device=device)
    rec["decoder"] = dec.load_report
    rec["sol_path"] = sol_path
    log(f"Sol decoder loaded in {time.perf_counter() - t0:.1f}s")
    return pipe, dec, device, P, SV


def audio_selftest(p: str, audio_check: str) -> dict:
    """GPU なしで音声付けの経路を試す：k1 の映像ストリームを -c copy で映像だけの一時ファイルにし、
    ``mux_audio`` に通す（出力は ``outputs/.../ramp/_selftest_<組>/``、最後に消す）。"""
    k1 = k1_big(p) / "output.mp4"
    d = BIG_RAMP / f"_selftest_{p}"
    d.mkdir(parents=True, exist_ok=True)
    vt, out = d / "video_only.tmp.mp4", d / "output.mp4"
    subprocess.run([str(FFMPEG), "-v", "error", "-y", "-i", str(k1), "-map", "0:v:0", "-c", "copy", str(vt)],
                   check=True, capture_output=True)
    try:
        r = mux_audio(vt, k1, out, audio_check)
        r["video_framemd5_equal"] = framemd5(out) == framemd5(k1)
        return r
    except Exception as exc:  # noqa: BLE001
        return {"pass": False, "error": str(exc)}
    finally:
        for f in (vt, out):
            try:
                f.unlink()
            except FileNotFoundError:
                pass
        try:
            d.rmdir()
        except OSError:
            pass


def decode_one(dec, device, P, SV, cat: torch.Tensor, out: Path, k1_mp4: Path, audio_check: str) -> dict:
    from engine_h3.media_out import write_mp4  # noqa: PLC0415

    if SV.size_fallback(cat.shape) is not None:
        raise RuntimeError(f"本番なら Sol から外れる大きさ: {SV.size_fallback(cat.shape)}")
    t = time.perf_counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    video_tmp = out.with_name("video_only.tmp.mp4")
    with torch.no_grad():
        frames = dec.decode(cat.to(device))   # タイル分割なし（中で fp16）。CPU uint8 [F, H, W, 3]
    try:
        if int(frames.shape[0]) != EXPECT_FRAMES:
            raise AssertionError(f"{out}: {frames.shape[0]} フレーム（{EXPECT_FRAMES} のはず）")
        nonfinite = dec.last_stats.get("nonfinite_pixels")
        write_mp4(str(video_tmp), frames, fps=FPS, audio=None)
    except BaseException:
        try:
            video_tmp.unlink()
        except FileNotFoundError:
            pass
        raise
    finally:
        del frames            # 1 本ごとに解放（CPU 上で約 4.2 GB）
        P._free_cuda()
    mux = mux_audio(video_tmp, k1_mp4, out, audio_check)
    return {"path": str(out.relative_to(REPO)), "frames": EXPECT_FRAMES, "nonfinite_pixels": nonfinite,
            "mux": mux, "seconds": round(time.perf_counter() - t, 1)}


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Latent anchor スパイク：ランプ追試（デコードのみ）")
    ap.add_argument("--pairs", default=",".join(PAIRS))
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--dry-run", action="store_true", help="CPU の事前検査 1〜5 だけ（GPU を隠す）")
    ap.add_argument("--gate-only", action="store_true", help="U0 だけをデコードし、関門（framemd5）を行う")
    ap.add_argument("--gate-compare", action="store_true", help="関門の比較だけ（既存の U0 の mp4。CPU）")
    ap.add_argument("--skip-gate-check", action="store_true",
                    help="U0 以外のデコードで ramp_run.json の関門の通過を要求しない（通常は使わない）")
    ap.add_argument("--load-payload", default=str(HERE / "load_payload.json"))
    ap.add_argument("--audio-check", choices=AUDIO_CHECKS,
                    help="音声付けの判定（デコードでは必須。strict = 計画どおりの ffprobe 完全一致、packets = 上の注記）")
    ap.add_argument("--audio-selftest", action="store_true",
                    help="CPU：k1 の映像を -c copy して音声付けの経路と判定だけを試す（--audio-check 必須）")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    pairs = [p.strip() for p in args.pairs.split(",") if p.strip()]
    tags = ["U0"] if args.gate_only else [t.strip() for t in args.variants.split(",") if t.strip()]
    bad = [p for p in pairs if p not in PAIRS] + [t for t in tags if t not in VARIANTS]
    if bad:
        log(f"不明な組・方式: {bad}")
        return 2
    rec_path = SMALL_RAMP / ("ramp_dry_run.json" if args.dry_run else "ramp_run.json")
    rec = load_record(rec_path)
    inv = {"argv": sys.argv[1:], "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "pairs": pairs, "tags": tags}
    rec.setdefault("invocations", []).append(inv)

    if args.audio_selftest:
        if not args.audio_check:
            log("--audio-selftest には --audio-check が必要です")
            return 2
        ok = True
        for p in pairs:
            r = audio_selftest(p, args.audio_check)
            ok &= bool(r.get("pass"))
            log(f"音声付けの試験 {p}（{args.audio_check}）: {json.dumps(r, ensure_ascii=False)}")
        return 0 if ok else 3

    if args.gate_compare:
        ok = True
        for p in pairs:
            g = gate_compare(p)
            rec["gate"][p] = g
            ok &= bool(g["pass"])
            log(f"関門 {p}: {g.get('result') or g.get('error')}")
        inv["result"] = "gate pass" if ok else "gate FAIL"
        save_record(rec_path, rec)
        return 0 if ok else 3

    if not args.dry_run:
        if not args.audio_check:
            log("デコードには --audio-check strict|packets が必要です（ramp/ の報告を参照）")
            return 2
        if not torch.cuda.is_available():
            log("CUDA が使えません")
            return 2
        if any(t != "U0" for t in tags) and not args.skip_gate_check:
            missing = [p for p in pairs if not (rec.get("gate", {}).get(p) or {}).get("pass")]
            if missing:
                log(f"関門を通過していない組: {missing}（先に --gate-only を実行する）")
                return 3

    from engine_h3 import dwd as _D  # noqa: F401,PLC0415  frames_of の import 確認
    if AO.frames_of(CONCAT_LATENTS) != EXPECT_FRAMES:
        log(f"frames_of({CONCAT_LATENTS}) = {AO.frames_of(CONCAT_LATENTS)}（{EXPECT_FRAMES} のはず）")
        return 1

    pipe = dec = device = P_ = SV = None
    code = 1
    try:
        for p in pairs:
            t0 = time.perf_counter()
            P = load_pair(p)
            B = build_pair(P, list(dict.fromkeys(["U0"] + tags)))
            cat_u, starts = concat_variant(B["variants"]["U0"])
            B["outside_ramp_equal"] = {}
            cats = {"U0": cat_u}
            for tag in tags:
                if tag == "U0":
                    continue
                cat_v, st_v = concat_variant(B["variants"][tag])
                if st_v != starts:
                    raise AssertionError(f"{p}_{tag}: 連結の開始が U と違う")
                B["outside_ramp_equal"][tag] = outside_ramp_equal(cat_v, cat_u, starts, VARIANTS[tag][1])
                cats[tag] = cat_v
            B["concat"] = {"latents": int(cat_u.shape[2]), "starts": starts, "frames": AO.frames_of(int(cat_u.shape[2]))}
            del B["pres"], B["variants"]
            P["saved"] = P["k0_clip1"] = None
            rec["pairs"][p] = {**pair_summary(P, B), "concat": B["concat"]}
            print_pair(p, P, B)
            log(f"[{p}] 連結 {B['concat']['latents']} 潜在 → {B['concat']['frames']} フレーム、開始 {starts}"
                f"（{time.perf_counter() - t0:.1f} s）")
            if not all_pass(B, P):
                inv["result"] = f"{p}: 事前検査で外れた"
                log(inv["result"])
                return 1
            save_record(rec_path, rec)
            if args.dry_run:
                for tag, c in cats.items():
                    log(f"[{p}] {tag}: 連結 {list(c.shape)}（dry-run はデコードしない）")
                del cats, cat_u
                continue
            if dec is None:
                pipe, dec, device, P_, SV = open_decoder(Path(args.load_payload), rec)
            k1_mp4 = k1_big(p) / "output.mp4"
            for tag in tags:
                out = BIG_RAMP / f"{p}_{tag}" / "output.mp4"
                log(f"[{p}] {tag}: デコード開始 → {out}")
                r = decode_one(dec, device, P_, SV, cats.pop(tag), out, k1_mp4, args.audio_check)
                r["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                rec["decodes"][f"{p}_{tag}"] = r
                save_record(rec_path, rec)
                log(f"[{p}] {tag}: {r['seconds']} s、音声 start {r['mux']['audio_start_time'][0]} "
                    f"長さ {r['mux']['audio_duration'][0]}（k1 と一致）")
            del cats, cat_u
            if args.gate_only:
                g = gate_compare(p)
                rec["gate"][p] = g
                save_record(rec_path, rec)
                log(f"関門 {p}: {g.get('result') or g.get('error')}")
                if not g["pass"]:
                    inv["result"] = f"関門で外れた（{p}）"
                    return 3
        inv["result"] = "ok"
        code = 0
    except BaseException as exc:  # noqa: BLE001
        inv["error"] = f"{type(exc).__name__}: {exc}"
        inv["traceback"] = traceback.format_exc()
        log(inv["error"])
    finally:
        inv["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        if pipe is not None:
            try:
                pipe.close()
            except Exception as exc:  # noqa: BLE001
                log(f"pipe.close failed (ignored): {exc!r}")
        save_record(rec_path, rec)
    if code == 0:
        log(f"完了（{'dry-run' if args.dry_run else 'decode'}）→ {rec_path}")
    return code


if __name__ == "__main__":
    sys.exit(main())
