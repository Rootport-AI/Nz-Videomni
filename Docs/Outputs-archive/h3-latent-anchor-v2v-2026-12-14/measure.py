r"""mp4 → 窓ごとの enc 潜在と統計（計画 §4・§5.3）。H3 の venv。GPU は符号化器だけ（復号器は読み込まない）。

リポジトリのルートから::

    PY=.venv-engine-h3\Scripts\python.exe; S=Docs\Outputs-archive\h3-latent-anchor-v2v-2026-12-14\measure.py
    %PY% -I -B %S% --stage a --dry-run                         # CPU: 関門 G0・窓・塊・時間の見積もり
    %PY% -I -B %S% --stage a                                   # GPU: Stage 1（既定 --runs 3 本 --paths P1,P2）
    %PY% -I -B %S% --stage a --runs v2_marine_k0 --paths P2crf12   # 条件つきの経路（analyze.py --stage a が指示）
    %PY% -I -B %S% --stage b [--dry-run] [--only cont_apex,...]    # GPU: Stage 2 の測定（§5.3）
    %PY% -I -B %S% --stage check --mp4 FILE --expect-frames N     # CPU: 機械的な壊れの検査（b_run.ps1 が呼ぶ。JSON を標準出力へ）

経路（§4.2）: P1 = 既存の output.mp4 を ffmpeg の BT.709 明示で読む。P2 = 本番の ``cut_tail_mp4``（全フレーム）→
本番の ``read_source_tail``。P2crf12 = P2 の切り出しを ``cut_window_mp4``（libx264 -crf 12）に替える。P1pyav = P1 の
読み込みを本番の PyAV（``read_source_tail``、切らずに）に替える。P0 = 連結した DiT 潜在を Sol で 1 回だけ復号し、
uint8 のまま符号化する（関門 G1 つき）。P0std = P0 の復号を標準の復号器に替える（条件に当たったので 2026-12-14 に書いた）。

符号化は本番の v2v と同じ形: ``H3VideoEncoder.from_file(映像 VAE, float32)`` の ``encode_clips(tiled=True)``。
GPU の段の前に: 18620 のバックエンドがモデルを読み込んでいないこと、``nvidia-smi`` が 1000 MiB 未満であることを確かめる
（外すのは b_run.ps1 か実行担当。ここでは外さない）。

出力: 数字 → ``Docs/.../stage1/measure_a_<run>.json``・``stage2/measure_b_<続き>.json``。潜在（.pt）・切った mp4・
フレームごとの CSV → ``outputs/h3-latent-anchor-v2v-2026-12-14/stage1|stage2/``。
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")


def _arg(name: str) -> str | None:
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv and sys.argv.index(name) + 1 < len(sys.argv) else None


CPU_ONLY = "--dry-run" in sys.argv or _arg("--stage") == "check"
if CPU_ONLY:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # torch を import する前に GPU を隠す

import argparse  # noqa: E402
import csv  # noqa: E402
import gc  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import types  # noqa: E402
import urllib.request  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2v_common as VC  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

TAG = "measure"
S1_SMALL = VC.SMALL / "stage1"
S1_BIG = VC.BIG / "stage1"
S2_SMALL = VC.SMALL / "stage2"
S2_BIG = VC.BIG / "stage2"
REQ_DIR = S2_SMALL / "requests"
JOBS_TSV = S2_SMALL / "jobs.tsv"
PATHS_ALL = ("P1", "P2", "P2crf12", "P1pyav", "P0", "P0std")
#: 1 塊 × 1 タイルあたりの符号化の秒数（計画 §4.8 の見積もりの値）
SEC_PER_CHUNK_TILE = 0.35
#: 切り出し・読み込みの余裕（計画 §4.8 の 1 本あたりの見込みから符号化の分を引いた値、分）
CUT_READ_ALLOWANCE_MIN = {"s00_none": 2.0}
CUT_READ_ALLOWANCE_MIN_DEFAULT = 3.0


# --------------------------------------------------------------------------- #
# 共通
# --------------------------------------------------------------------------- #

def gpu_used_mib() -> int | None:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30)
        vals = [int(x.strip()) for x in r.stdout.splitlines() if x.strip().isdigit()]
        return max(vals) if vals else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def backend_status() -> dict | None:
    try:
        with urllib.request.urlopen("http://127.0.0.1:18620/api/v1/status", timeout=5) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        return None


def gpu_precheck() -> None:
    """GPU の段の前の確認（計画 §4.8・§11.2）。外れたら止める（SystemExit 2）。"""
    st = backend_status()
    if st is not None and (st.get("pipeline_loaded") or st.get("state") not in ("unloaded", "idle", None)):
        raise SystemExit(f"バックエンドがモデルを読み込んでいます（state={st.get('state')} "
                         f"pipeline_loaded={st.get('pipeline_loaded')}）。POST /api/v1/pipeline/unload で外してから")
    used = gpu_used_mib()
    if used is None or used >= 1000:
        raise SystemExit(f"nvidia-smi の使用量が {used} MiB（1000 MiB 未満が必要）")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA が使えません")
    VC.log(TAG, f"GPU precheck: backend={'none' if st is None else st.get('state')} gpu_used={used} MiB")


def open_encoder(device):
    """本番の v2v と同じ符号化器: ``H3VideoEncoder.from_file(映像 VAE, float32)``（pipeline_h3._build_video_encoder）。"""
    from engine_h3.video_vae import H3VideoEncoder  # noqa: PLC0415

    t0 = time.perf_counter()
    enc = H3VideoEncoder.from_file(VC.video_vae_path(), device=device, dtype=torch.float32)
    VC.log(TAG, f"encoder loaded in {time.perf_counter() - t0:.1f}s ({VC.video_vae_path()})")
    return enc


def encode(enc, frames_u8: np.ndarray, device) -> torch.Tensor:
    """``uint8 [F, H, W, 3]`` → 正規化した事後平均 ``[1, 24, T', H/16, W/16]``（CPU float32）。本番と同じ ``tiled=True``。"""
    n = int(frames_u8.shape[0])
    with torch.no_grad():
        z = enc.encode_clips(torch.from_numpy(np.ascontiguousarray(frames_u8)), device=device, tiled=True)
    want = (1, 24, VC.encoded_latents(n), int(frames_u8.shape[1]) // 16, int(frames_u8.shape[2]) // 16)
    if tuple(z.shape) != want:
        raise RuntimeError(f"encode: 形 {tuple(z.shape)}（{want} のはず）")
    out = z.to(torch.float32).cpu().contiguous()
    del z
    free_cuda()
    return out


def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def tiles(width: int, height: int) -> int:
    """符号化器の空間のタイル数（``_H3VideoVAEBase.split_tiles`` を符号化器の既定の値で呼ぶ）。"""
    from engine_h3.video_vae import H3VideoEncoder  # noqa: PLC0415

    sig = inspect.signature(H3VideoEncoder.__init__).parameters
    ns = types.SimpleNamespace(tile_size=sig["tile_size"].default, tile_overlap_min=sig["tile_overlap_min"].default,
                               vae_ratio=math.prod(sig["space_down"].default))
    ny = len(H3VideoEncoder.split_tiles(ns, int(height))[0])
    nx = len(H3VideoEncoder.split_tiles(ns, int(width))[0])
    return ny * nx


def p0_stub(path: str) -> None:
    raise NotImplementedError(f"{path}: 知らない経路")


def read_segments_p0(path: str, run: str, clips: list[torch.Tensor], enc, device) -> tuple[dict, dict]:
    """P0 / P0std（§4.2）: 6 クリップの DiT 潜在を本番どおり連結し（Clip 1 + 各クリップの [7:]、397 個）、1 回だけ
    復号する。画素は uint8 のまま（mp4 を通さない）区間ごとに符号化する。

    P0 = Sol-H3-VAE（スパイクの生成と同じ復号器。本番の ``pipeline_h3._decode`` の Sol の分岐と同じ呼び方）。
    P0std = 標準の映像 VAE の復号器（bf16、``tiled=True``。本番の標準の分岐と同じ）。復号のあいだ符号化器は CPU に退避する。
    P0 だけ関門 G1（§4.7）: 本番の ``write_mp4``（音声なし）で書き、映像の framemd5 を ``output.mp4`` と全フレームで比べる。
    外れたらランプ追試の許容（最大 |ΔY| ≤ 1）で見る。それも外れたら P0 と P1 の差を「mp4 の影響」とは呼ばない（記録する）。
    framemd5 と |ΔY| はスパイクの ``anchor_ramp_decode.framemd5`` / ``max_abs_dy``。"""
    from engine_h3 import sol_vae as SV  # noqa: PLC0415

    cat = concat(clips)
    info: dict = {"path": path, "decoder": "sol" if path == "P0" else "std", "concat_latents": int(cat.shape[2]),
                  "latent_tokens": SV.latent_tokens(cat.shape), "max_latent_tokens": SV.MAX_LATENT_TOKENS}
    if path == "P0" and SV.size_fallback(cat.shape) is not None:
        raise RuntimeError(f"P0: 本番なら Sol から外れる大きさ（{info['latent_tokens']} トークン）")
    enc.to("cpu")
    free_cuda()
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            if path == "P0":
                sp = VC.sol_vae_path()
                problem = SV.file_fallback(sp) or (SV.file_problems(sp) or [None])[0] or SV.kitchen_problem()
                if problem:
                    raise RuntimeError(f"Sol-H3-VAE が使えません: {problem}")
                dec = SV.SolDecoder.from_file(sp, device=device)
                frames = dec.decode(cat.to(device))
                info["nonfinite_pixels"] = dec.last_stats.get("nonfinite_pixels")
                info["decoder_file"] = VC.rel(sp)
            else:
                from engine_h3.video_vae import H3VideoDecoder  # noqa: PLC0415

                dec = H3VideoDecoder.from_file(VC.video_vae_path(), device=device, dtype=torch.bfloat16)
                frames = dec.decode(cat.to(device), tiled=True)
                info["decoder_file"] = VC.rel(VC.video_vae_path())
            del dec
    finally:
        free_cuda()
        enc.to(device)
    info["decode_seconds"] = round(time.perf_counter() - t0, 1)
    if int(frames.shape[0]) != VC.TOTAL_PX:
        raise RuntimeError(f"{run} {path}: {frames.shape[0]} フレーム（{VC.TOTAL_PX} のはず）")
    if path == "P0":
        info["G1"] = gate_g1(run, frames)
    (ha, hb), (ta, tb) = VC.SEGMENTS_PX["head"], VC.SEGMENTS_PX["tail"]
    arr = frames.numpy()
    out = {"head": arr[ha:hb].copy(), "tail": arr[ta:tb].copy()}
    del frames, arr
    gc.collect()
    return out, info


def gate_g1(run: str, frames: torch.Tensor) -> dict:
    import anchor_ramp_decode as RD  # noqa: PLC0415

    from engine_h3.media_out import write_mp4  # noqa: PLC0415

    out = S1_BIG / run / "P0" / "p0_video.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_mp4(str(out), frames, fps=VC.FPS, audio=None)
    ref = run_dir(run) / "output.mp4"
    a, b = RD.framemd5(out), RD.framemd5(ref)
    rec = {"p0_mp4": VC.rel(out), "frames_p0": len(a), "frames_output": len(b), "framemd5_equal": a == b,
           "frames_mismatched": sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))}
    if a != b:
        rec["max_abs_dy"] = RD.max_abs_dy(out, ref)
        rec["within_ramp_tolerance"] = rec["max_abs_dy"]["max_abs_dY"] <= 1 and len(a) == len(b)
    rec["pass"] = bool(rec["framemd5_equal"] or rec.get("within_ramp_tolerance"))
    if not rec["pass"]:
        rec["note"] = "G1 が外れた: P0 と P1 の差を「mp4 の影響」とは呼ばない（§4.7）"
    VC.log(TAG, f"{run} G1: framemd5_equal={rec['framemd5_equal']} mismatched={rec['frames_mismatched']} pass={rec['pass']}")
    return rec


# --------------------------------------------------------------------------- #
# Stage 1（§4）
# --------------------------------------------------------------------------- #

def run_dir(run: str) -> Path:
    return VC.SPIKE_BIG / "runs" / run


def load_dit(run: str) -> list[torch.Tensor]:
    out = []
    for i in range(VC.N_CLIPS):
        p = run_dir(run) / f"clip{i}_video.pt"
        if not p.is_file():
            raise SystemExit(f"{run}: {p} がありません")
        out.append(torch.load(p, map_location="cpu").to(torch.float32))
    return out


def concat(clips: list[torch.Tensor]) -> torch.Tensor:
    """本番どおりの連結: Clip 1 + 各クリップの [7:]（chain_h3 の ``cat(prev, cur[:, :, k:])``）。"""
    return torch.cat([clips[0]] + [c[:, :, VC.K_FIXED:] for c in clips[1:]], dim=2)


def g0_check(run: str, clips: list[torch.Tensor]) -> dict:
    """関門 G0（§4.7）と、1 クリップ分のずれの計算し直し（§4.4、記録と小数 4 桁で一致）。"""
    W, H = VC.DRIFT[run]["size"]
    want = (1, 24, VC.CLIP_LAT, H // 16, W // 16)
    shapes = [list(c.shape) for c in clips]
    shapes_ok = all(tuple(c.shape) == want for c in clips)
    heads = [bool(torch.equal(clips[i][:, :, :VC.K_FIXED], clips[i - 1][:, :, -VC.K_FIXED:]))
             for i in range(1, len(clips))]
    cat = concat(clips)
    st1 = VC.stats(clips[1][:, :, VC.K_FIXED:VC.CLIP_LAT])
    st0 = VC.stats(clips[0][:, :, VC.K_FIXED:VC.CLIP_LAT])
    d = VC.compare(st1, st0)
    rec_mu, rec_sg = VC.DRIFT[run]["D_mu"], VC.DRIFT[run]["D_sigma"]
    drift_ok = round(d["D_mu"], 4) == round(rec_mu, 4) and round(d["D_sigma"], 4) == round(rec_sg, 4)
    mp4 = run_dir(run) / "output.mp4"
    pv = VC.probe_video(mp4) if mp4.is_file() else None
    mp4_ok = pv is not None and pv["frames"] == VC.TOTAL_PX and [pv["width"], pv["height"]] == [W, H]
    from engine_h3 import sol_vae as SV  # noqa: PLC0415

    tokens = SV.latent_tokens(cat.shape)
    rec = {
        "shapes": shapes, "shape_expected": list(want), "shapes_ok": shapes_ok,
        "heads_bit_equal": heads, "heads_ok": all(heads),
        "concat_latents": int(cat.shape[2]), "concat_ok": int(cat.shape[2]) == VC.CONCAT_LAT,
        "drift_recomputed": {"D_mu": d["D_mu"], "D_sigma": d["D_sigma"]},
        "drift_recorded": {"D_mu": rec_mu, "D_sigma": rec_sg}, "drift_match_4dp": drift_ok,
        "mp4": VC.rel(mp4), "mp4_probe": pv, "mp4_ok": mp4_ok,
        "p0_sol_tokens": tokens, "p0_sol_max": SV.MAX_LATENT_TOKENS,
        "p0_sol_inside": tokens <= SV.MAX_LATENT_TOKENS,
    }
    rec["pass"] = bool(shapes_ok and rec["heads_ok"] and rec["concat_ok"] and drift_ok and mp4_ok)
    return rec


def windows_table() -> dict:
    out = {}
    for name in VC.WINDOWS_A:
        ja, jb = VC.j_window(name)
        seg, a, b = VC.locate_j(ja, jb)
        out[name] = {"clip_local": list(VC.WINDOWS_A[name]), "J": [ja, jb], "pixels": list(VC.pixel_span(ja, jb)),
                     "segment": seg, "segment_slice": [a, b]}
    segs = {}
    for seg, (pa, pb) in VC.SEGMENTS_PX.items():
        n = pb - pa
        segs[seg] = {"pixels": [pa, pb], "frames": n, "chunks": VC.encode_chunks(n),
                     "latents": VC.encoded_latents(n), "J_start": VC.segment_latent_start(seg)}
    return {"windows": out, "segments": segs, "chunks_total": sum(s["chunks"] for s in segs.values())}


def read_segments(path: str, run: str, W: int, H: int) -> tuple[dict, dict]:
    """経路ごとの読み込み → ``{"head": uint8[243,H,W,3], "tail": uint8[226,H,W,3]}`` と記録。"""
    mp4 = run_dir(run) / "output.mp4"
    (ha, hb), (ta, tb) = VC.SEGMENTS_PX["head"], VC.SEGMENTS_PX["tail"]
    info: dict = {"path": path}
    if path == "P1":
        r = VC.read_709(mp4, [(ha, hb), (ta, tb)])
        info.update(read="ffmpeg BT.709 limited explicit (anchor_metrics.iter_frames)", frames_read=r["frames_read"])
        return {"head": r["frames"][(ha, hb)], "tail": r["frames"][(ta, tb)]}, info
    if path in ("P2", "P2crf12"):
        cut = S1_BIG / run / f"{path}_cut.mp4"
        if path == "P2":
            info["cut_info"] = VC.cut_tail(mp4, cut, VC.TOTAL_PX)
            info["cut"] = "services.video_io.cut_tail_mp4 (libx264 default)"
        else:
            info["cut_info"] = VC.cut_window_crf12(mp4, cut, VC.TOTAL_PX)
            info["cut"] = "services.video_io.cut_window_mp4 (libx264 -crf 12)"
        info["cut_probe"] = VC.probe_video(cut)
        src = cut
    elif path == "P1pyav":
        src = mp4
        info["cut"] = None
    else:
        p0_stub(path)
    arr = VC.read_production(src, W, H, VC.TOTAL_PX)
    info["read"] = "engine_h3.source_tail.read_source_tail (PyAV to_image, canvas = file size)"
    out = {"head": arr[ha:hb].copy(), "tail": arr[ta:tb].copy()}
    del arr
    gc.collect()
    return out, info


def stage_a_one(run: str, paths: list[str], enc, device, old: dict | None = None) -> dict:
    t_run = time.perf_counter()
    clips = load_dit(run)
    g0 = g0_check(run, clips)
    if not g0["pass"]:
        raise RuntimeError(f"{run}: G0 が外れました: {json.dumps(g0, ensure_ascii=False)[:800]}")
    W, H = VC.DRIFT[run]["size"]
    dmu, dsg = VC.DRIFT[run]["D_mu"], VC.DRIFT[run]["D_sigma"]
    cat = concat(clips)
    dit = {}
    for name in VC.WINDOWS_A:
        ja, jb = VC.j_window(name)
        dit[name] = VC.stats(cat[:, :, ja:jb])
    rest = clips[1][:, :, VC.K_FIXED:VC.CLIP_LAT]            # Clip 2 の [7:72)（DiT）
    st_rest = VC.stats(rest)
    head_dit = clips[1][:, :, :VC.K_FIXED]                   # Clip 2 の [0:7)（= Clip 1 の [65:72) の DiT）
    d2_ref = VC.compare(VC.stats(torch.cat([head_dit, rest], dim=2)), st_rest)
    rec = {"run": run, "size": [W, H], "drift_recorded": VC.DRIFT[run], "g0": g0,
           "dit_stats": {k: VC.stats_json(v) for k, v in dit.items()},
           "d2_reference_dit_head": {**d2_ref, "R_mu": d2_ref["D_mu"] / dmu, "R_sigma": d2_ref["D_sigma"] / dsg},
           "dit_phase_A_blk": VC.phase_sigma(cat[:, :, 5:70], 5)["per_phase_over_mean"],
           "paths": {}}
    for path in paths:
        t0 = time.perf_counter()
        if path in ("P0", "P0std"):
            frames, info = read_segments_p0(path, run, clips, enc, device)
        else:
            frames, info = read_segments(path, run, W, H)
        t_read = time.perf_counter() - t0
        enc_lat = {}
        for seg in ("head", "tail"):
            enc_lat[seg] = encode(enc, frames[seg], device)
            p = S1_BIG / run / path / f"enc_{seg}.pt"
            p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(enc_lat[seg], p)
        del frames
        gc.collect()
        wins = {}
        for name in VC.WINDOWS_A:
            seg, a, b = VC.locate_j(*VC.j_window(name))
            st = VC.stats(enc_lat[seg][:, :, a:b])
            c = VC.compare(st, dit[name])
            c["R_mu"] = c["D_mu"] / dmu
            c["R_sigma"] = c["D_sigma"] / dsg
            c["verdict_R_mu"] = VC.ratio_verdict(c["R_mu"])
            c["enc_stats"] = VC.stats_json(st)
            wins[name] = c
        # D2 の模擬（§4.6）: 頭 = H7 の enc 潜在、残り = Clip 2 の [7:72) の DiT 潜在
        head_enc = enc_lat["head"][:, :, 65:72]
        d2 = VC.compare(VC.stats(torch.cat([head_enc, rest], dim=2)), st_rest)
        d2.update(R_mu=d2["D_mu"] / dmu, R_sigma=d2["D_sigma"] / dsg)
        # A_blk の位相ごとの σ（報告だけ、§4.4）
        enc_ph = VC.phase_sigma(enc_lat["head"][:, :, 5:70], 5)
        dit_ph = VC.phase_sigma(cat[:, :, 5:70], 5)
        ratio_ph = {}
        for p in range(5):
            e = [v for i, v in enumerate(enc_ph["per_latent_sigma"]) if (5 + i) % 5 == p]
            g = [v for i, v in enumerate(dit_ph["per_latent_sigma"]) if (5 + i) % 5 == p]
            ratio_ph[p] = sum(a / b for a, b in zip(e, g)) / len(e)
        rec["paths"][path] = {
            "info": info, "windows": wins, "d2_sim": d2,
            "phase_A_blk": {"enc_over_mean": enc_ph["per_phase_over_mean"],
                            "dit_over_mean": dit_ph["per_phase_over_mean"], "enc_over_dit": ratio_ph},
            "enc_files": {s: VC.rel(S1_BIG / run / path / f"enc_{s}.pt") for s in ("head", "tail")},
            "seconds_read": round(t_read, 1), "seconds_total": round(time.perf_counter() - t0, 1),
        }
        VC.log(TAG, f"{run} {path}: R_mu " + " ".join(f"{k}={v['R_mu']:.3f}" for k, v in wins.items())
               + f" | D2 R_mu={d2['R_mu']:.3f} ({rec['paths'][path]['seconds_total']} s)")
        del enc_lat
        free_cuda()
        # 経路ごとに書き足す（途中で落ちても残る。先に測った経路は消さない）
        VC.write_json(S1_SMALL / f"measure_a_{run}.json", merge_a(old, rec))
    rec["seconds"] = round(time.perf_counter() - t_run, 1)
    return merge_a(old, rec)


def merge_a(old: dict | None, new: dict) -> dict:
    """先に測った経路（P1・P2 など）を残し、今回の経路を足す（同じ経路は今回の値で置き換える）。"""
    if not old:
        return new
    out = dict(new)
    out["paths"] = {**old.get("paths", {}), **new.get("paths", {})}
    return out


def stage_a(args) -> int:
    runs = [r.strip() for r in args.runs.split(",") if r.strip()]
    paths = [p.strip() for p in args.paths.split(",") if p.strip()]
    for r in runs:
        if r not in VC.DRIFT:
            VC.log(TAG, f"知らない実行: {r}（{list(VC.DRIFT)}）")
            return 2
    for p in paths:
        if p not in PATHS_ALL:
            VC.log(TAG, f"知らない経路: {p}（{PATHS_ALL}）")
            return 2
    if args.dry_run:
        return stage_a_dry(runs, paths)
    gpu_precheck()
    VC.ensure_ffmpeg_path()
    device = torch.device("cuda")
    enc = open_encoder(device)
    code = 0
    try:
        for run in runs:
            prev = S1_SMALL / f"measure_a_{run}.json"
            old = VC.read_json(prev) if prev.is_file() else None
            VC.write_json(prev, stage_a_one(run, paths, enc, device, old))
    except BaseException as exc:  # noqa: BLE001
        VC.log(TAG, f"失敗: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        code = 1
    finally:
        del enc
        free_cuda()
    return code


def stage_a_dry(runs: list[str], paths: list[str]) -> int:
    t0 = time.perf_counter()
    wt = windows_table()
    rec = {"when": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "runs": {}, "windows": wt, "paths": paths}
    ok = True
    for name, w in wt["windows"].items():
        VC.log(TAG, f"window {name}: J{w['J']} pixels {w['pixels'][0]}..{w['pixels'][1] - 1} "
                    f"-> {w['segment']}[{w['segment_slice'][0]}:{w['segment_slice'][1]}]")
    for seg, s in wt["segments"].items():
        VC.log(TAG, f"segment {seg}: pixels {s['pixels']} = {s['frames']} frames -> {s['chunks']} chunks, "
                    f"{s['latents']} latents (J {s['J_start']}..)")
    est_total = 0.0
    for run in runs:
        clips = load_dit(run)
        g0 = g0_check(run, clips)
        W, H = VC.DRIFT[run]["size"]
        nt = tiles(W, H)
        n_paths = len([p for p in paths if p not in ("P0", "P0std")])
        enc_min = wt["chunks_total"] * nt * SEC_PER_CHUNK_TILE * n_paths / 60.0
        allow = CUT_READ_ALLOWANCE_MIN.get(run, CUT_READ_ALLOWANCE_MIN_DEFAULT)
        est = enc_min + allow
        est_total += est
        # 主メモリの山（P2: 全フレームの uint8 と np.stack の写しが同時に居る）
        peak_gb = 2 * VC.TOTAL_PX * W * H * 3 / 1e9
        rec["runs"][run] = {"g0": g0, "tiles": nt, "encode_minutes": round(enc_min, 1),
                            "cut_read_allowance_minutes": allow, "estimate_minutes": round(est, 1),
                            "p2_host_ram_peak_gb_approx": round(peak_gb, 1)}
        ok = ok and g0["pass"]
        VC.log(TAG, f"{run}: G0 {'PASS' if g0['pass'] else 'FAIL'} shapes_ok={g0['shapes_ok']} heads_ok={g0['heads_ok']} "
                    f"concat={g0['concat_latents']} drift recomputed D_mu={g0['drift_recomputed']['D_mu']:.5f} "
                    f"D_sigma={g0['drift_recomputed']['D_sigma']:.5f} match={g0['drift_match_4dp']} mp4_ok={g0['mp4_ok']} "
                    f"| tiles={nt} est {est:.1f} min (encode {enc_min:.1f})")
        del clips
        gc.collect()
    rec["estimate_minutes_total"] = round(est_total, 1)
    rec["g0_pass"] = ok
    rec["seconds"] = round(time.perf_counter() - t0, 1)
    VC.write_json(S1_SMALL / "g0_dryrun.json", rec)
    VC.log(TAG, f"G0 {'PASS' if ok else 'FAIL'}; estimate {est_total:.1f} min GPU for {runs} x {paths}")
    return 0 if ok else 1


# --------------------------------------------------------------------------- #
# Stage 2（§5.3）
# --------------------------------------------------------------------------- #

def read_jobs_tsv() -> dict[str, dict]:
    """b_run.ps1 の jobs.tsv → 名前ごとの「採用した」行（completed かつ mech_ok=1 の最後の行）。"""
    if not JOBS_TSV.is_file():
        raise SystemExit(f"{JOBS_TSV} がありません（b_run.ps1 を先に）")
    out: dict[str, dict] = {}
    with open(JOBS_TSV, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row.get("status") == "completed" and str(row.get("mech_ok")) == "1":
                out[row["name"]] = row
    return out


def manifest() -> dict:
    p = REQ_DIR / "manifest.json"
    if not p.is_file():
        raise SystemExit(f"{p} がありません（b_requests.py を先に）")
    return VC.read_json(p)


def resolve_out(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else VC.REPO / q


def stage_b_plan(only: list[str] | None) -> list[dict]:
    man = manifest()
    jobs = read_jobs_tsv()
    plan = []
    for j in man["jobs"]:
        if j["phase"] != "continue" or (only and j["name"] not in only):
            continue
        cont = jobs.get(j["name"])
        if j.get("material_job"):
            mrow = jobs.get(j["material_job"])
            mat = resolve_out(mrow["output"]) if mrow else None
            mat_key = j["material_job"]
        else:
            mat = VC.REPO / j["material_file"]
            mat_key = Path(j["material_file"]).stem.replace("-", "_").lower()
        plan.append({"name": j["name"], "kind": j["kind"], "canvas": j["canvas"], "material_key": mat_key,
                     "material": mat, "cont": resolve_out(cont["output"]) if cont else None,
                     "cont_job": cont["job_id"] if cont else None})
    return plan


def measure_ref(key: str, mat: Path, W: int, H: int, enc, device) -> dict:
    """源モードの基準（§5.3 の 1）: 本番の cut_tail_mp4 で基準区間に切る → read_source_tail（キャンバス）→ 符号化。"""
    pv = VC.probe_video(mat)
    L_px = VC.source_window_px(pv["frames"])
    L = VC.encoded_latents(L_px)
    d = S2_BIG / "measure" / f"ref_{key}"
    cut = d / "ref_cut.mp4"
    cut_info = VC.cut_tail(mat, cut, L_px)
    frames = VC.read_production(cut, W, H, L_px)
    rows = VC.pixel_rows(frames)
    VC.write_rows_csv(d / "ref_pixels.csv", rows)
    tail22 = frames[-VC.OVERLAP_PX:].copy()
    z = encode(enc, frames, device)
    del frames
    gc.collect()
    torch.save(z, d / "enc_ref.pt")
    wins = VC.source_windows(L)
    st = {k: VC.stats(z[:, :, a:b]) for k, (a, b) in wins.items()}
    pix = {}
    for k, (a, b) in wins.items():
        pa, pb = VC.pixel_span(a, b)
        pix[k] = VC.pixel_mean(rows, pa, pb)
    rec = {"key": key, "material": VC.rel(mat), "material_probe": pv, "L_px": L_px, "L": L,
           "cut": VC.rel(cut), "cut_info": cut_info, "cut_probe": VC.probe_video(cut), "canvas": [W, H],
           "windows": {k: {"latents": list(v), "pixels_from_end": [L_px - VC.pixel_span(*v)[0],
                                                                   L_px - VC.pixel_span(*v)[1] + 1],
                           "stats": VC.stats_json(st[k]), "pixels": pix[k]} for k, v in wins.items()},
           "enc_file": VC.rel(d / "enc_ref.pt")}
    return {"rec": rec, "stats": st, "z_head": z[:, :, L - VC.K_FIXED:L].clone(), "tail22": tail22}


def stage_b_one(item: dict, ref: dict, enc, device) -> dict:
    from engine_h3.latent_anchor import apply_latent_anchor  # noqa: PLC0415

    W, H = item["canvas"]
    d = S2_BIG / "measure" / item["name"]
    head_cut = d / "head22_cut.mp4"
    head_info = VC.cut_tail(item["material"], head_cut, VC.OVERLAP_PX)
    head = VC.read_production(head_cut, W, H, VC.OVERLAP_PX)
    r = VC.read_709(item["cont"])
    new = r["frames"][(0, r["frames_read"])]
    if new is None or tuple(new.shape) != (VC.CONT_NEW_PX, H, W, 3):
        raise RuntimeError(f"{item['name']}: 続きの mp4 が {None if new is None else new.shape}（{VC.CONT_NEW_PX} フレーム "
                           f"{W}x{H} のはず）")
    timeline = np.concatenate([head, new], axis=0)
    rows = VC.pixel_rows(timeline)
    VC.write_rows_csv(d / "cont_pixels.csv", rows)
    z = encode(enc, timeline, device)
    torch.save(z, d / "enc_cont.pt")
    head_pix_absdiff = float(np.abs(head.astype(np.int16) - ref["tail22"].astype(np.int16)).mean())
    del timeline, new
    gc.collect()
    st = {k: VC.stats(z[:, :, a:b]) for k, (a, b) in VC.CONT_WINDOWS.items()}
    st["head7"] = VC.stats(z[:, :, :VC.K_FIXED])
    pix = {k: VC.pixel_mean(rows, *VC.pixel_span(a, b)) for k, (a, b) in VC.CONT_WINDOWS.items()}
    pix["full_on"] = VC.pixel_mean(rows, *VC.pixel_span(*VC.FULL_ON))
    ref_all, ref_local, ref_head = ref["stats"]["all"], ref["stats"]["local"], ref["stats"]["head"]
    # 補正したら何が起きるか（§5.4）: 本番の式の値。strength 0 で呼ぶと補正はせず record だけ返る
    settings = VC.HCM.resolve_latent_anchor_defaults([VC.CONT_PX])
    geo = VC.HCM.latent_anchor_geometry(settings)
    _same, record = apply_latent_anchor(z, ref_all["mu"], ref_all["sigma"], strength=0.0,
                                        ramp_latents=geo.ramp_latents, cap_contrast_pct=VC.CAP_CONTRAST_PCT,
                                        cap_color_pct=VC.CAP_COLOR_PCT, frozen=VC.K_FIXED)
    mu_c, s_c = st["new"]["mu"], st["new"]["sigma"]
    gain = (ref_all["sigma"] / s_c)
    delta = (ref_all["mu"] - mu_c) / ref_all["sigma"]
    lng = torch.log(gain)
    what_if = {
        **VC.compare(st["new"], ref_all),
        "n_contrast_cap": int((lng.abs() > VC.LN_CAP).sum()), "n_color_cap": int((delta.abs() > 1.0).sum()),
        "n_gain_gt1": int((gain > 1).sum()), "mean_ln_gain": float(lng.mean()),
        "gain": VC._fl(gain), "delta": VC._fl(delta),
        "record_cap_hits_contrast": record["cap_hits_contrast"], "record_cap_hits_color": record["cap_hits_color"],
        "record_gain_raw_min": record["gain_raw_min"], "record_gain_raw_max": record["gain_raw_max"],
        "record_delta_ratio_raw_max": record["delta_ratio_raw_max"],
        "settings": settings, "ramp_latents": geo.ramp_latents,
    }
    # 局所の源と早い窓の続き（報告だけ）
    rl = ref["rec"]["windows"]["local"]["pixels"]
    local_vs_early = {
        "latent": VC.compare(st["early"], ref_local),
        "pixel_early_minus_local": {k: pix["early"][k] - rl[k] for k in ("y_mean", "y_std", "ok_chroma", "hsv_s", "sharp")},
    }
    # 自己確認（§5.3 の 5）: 続きの [0:7) と基準の「頭」
    self_check = {**VC.compare(st["head7"], ref_head),
                  "max_abs_latent_diff": float((z[:, :, :VC.K_FIXED] - ref["z_head"]).abs().max()),
                  "mean_abs_pixel_diff_head22": head_pix_absdiff}
    # D2（§5.5 の D2）: 頭 7 個（enc）を含めた [0:72) と [7:72) の比。分母は単位 u
    d2 = VC.compare(VC.stats(z), st["new"])
    d2["R_mu_u"] = d2["D_mu"] / VC.U
    rec = {"name": item["name"], "kind": item["kind"], "canvas": [W, H], "cont": VC.rel(item["cont"]),
           "cont_job": item["cont_job"], "cont_probe": VC.probe_video(item["cont"]),
           "material_key": item["material_key"], "head_cut": VC.rel(head_cut), "head_cut_info": head_info,
           "ref": ref["rec"],
           "cont_windows": {k: {"latents": list(VC.CONT_WINDOWS[k]), "pixels": list(VC.pixel_span(*VC.CONT_WINDOWS[k])),
                                "stats": VC.stats_json(st[k]), "pix": pix[k]} for k in VC.CONT_WINDOWS},
           "cont_full_on_pix": pix["full_on"], "what_if": what_if, "local_vs_early": local_vs_early,
           "self_check": self_check, "d2": d2, "enc_file": VC.rel(d / "enc_cont.pt")}
    return rec


def stage_b(args) -> int:
    only = [x.strip() for x in args.only.split(",")] if args.only else None
    plan = stage_b_plan(only)
    missing = [p["name"] for p in plan if p["material"] is None or p["cont"] is None
               or not Path(p["material"]).is_file() or not Path(p["cont"]).is_file()]
    for p in plan:
        W, H = p["canvas"]
        VC.log(TAG, f"{p['name']}: kind={p['kind']} canvas={W}x{H} material={p['material']} cont={p['cont']}")
    if args.dry_run:
        VC.log(TAG, f"dry-run: {len(plan)} items, missing={missing}")
        return 0 if not missing else 1
    if missing:
        VC.log(TAG, f"入力が足りません: {missing}（測れるものだけ測る）")
    gpu_precheck()
    VC.ensure_ffmpeg_path()
    device = torch.device("cuda")
    enc = open_encoder(device)
    refs: dict[str, dict] = {}
    code = 0
    try:
        for p in plan:
            if p["name"] in missing:
                continue
            t0 = time.perf_counter()
            W, H = p["canvas"]
            rk = f"{p['material_key']}_{W}x{H}"
            if rk not in refs:
                refs[rk] = measure_ref(rk, Path(p["material"]), W, H, enc, device)
                VC.write_json(S2_SMALL / f"ref_{rk}.json", refs[rk]["rec"])
            rec = stage_b_one(p, refs[rk], enc, device)
            rec["seconds"] = round(time.perf_counter() - t0, 1)
            VC.write_json(S2_SMALL / f"measure_b_{p['name']}.json", rec)
            wi = rec["what_if"]
            VC.log(TAG, f"{p['name']}: what-if D_mu={wi['D_mu']:.4f} D_sigma={wi['D_sigma']:.4f} "
                        f"cap contrast={wi['n_contrast_cap']} color={wi['n_color_cap']} D2 R_u={rec['d2']['R_mu_u']:.3f} "
                        f"({rec['seconds']} s)")
            free_cuda()
    except BaseException as exc:  # noqa: BLE001
        VC.log(TAG, f"失敗: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        code = 1
    finally:
        del enc
        free_cuda()
    return code


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("a", "b", "check"), required=True)
    ap.add_argument("--runs", default=",".join(VC.STAGE1_RUNS))
    ap.add_argument("--paths", default="P1,P2")
    ap.add_argument("--only", default=None, help="stage b: 続きの名前（カンマ区切り）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mp4", default=None)
    ap.add_argument("--expect-frames", type=int, default=None)
    args = ap.parse_args(argv)
    if args.stage == "check":
        if not args.mp4 or args.expect_frames is None:
            VC.log(TAG, "--mp4 と --expect-frames が必要です")
            return 2
        VC.ensure_ffmpeg_path()
        try:
            res = VC.mechanical_check(args.mp4, args.expect_frames)
        except Exception as exc:  # noqa: BLE001
            res = {"mp4": args.mp4, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(res, ensure_ascii=True), flush=True)
        return 0
    if args.stage == "a":
        return stage_a(args)
    return stage_b(args)


if __name__ == "__main__":
    sys.exit(main())
