r"""Latent anchor スパイク（2026-12-08）Stage 1：保存した潜在に補正を当て、部分デコードだけ行う。

計画「Stage 1 オフラインで (k, N) を選ぶ」。本番コードは変更しない。補正の原理は AdaIN 型のチャンネル統計合わせ
（``anchor_core``）。comfy-h3md-director（AGPL）のコードはコピーしていない。

リポジトリのルートから（Git Bash）::

    PY=./.venv-engine-h3/Scripts/python.exe; S=Docs/Outputs-archive/h3-latent-anchor-spike-2026-12-08/anchor_offline.py
    $PY -I $S --dry-run --run-dir outputs/h3-latent-anchor-spike-2026-12-08/runs/s00_none     # CPU：組み立てだけ
    $PY -I $S --run-dir outputs/h3-latent-anchor-spike-2026-12-08/runs/s00_none --load-payload FILE   # GPU：20 デコード
    （忠実度の確認で文脈が要ると出たら）... --context-blocks 1 --tag stage1_ctx1

デコードの経路（本番の Sol-H3-VAE の復号と同じ部品）:

* ``H3Pipeline(...).load()`` を 1 回だけ呼ぶ（重みは読まない。ヘッダの検査・comfy-kitchen の int8 経路の固定・
  ``require_fp32_matmul``・cuBLAS の作業領域・cudnn の決定的設定。worker の ``_do_load`` と同じ H3Paths /
  H3LoadOptions の組み方）。本番の復号が動くときと同じプロセス状態にするため。
* ``sol_vae.SolDecoder.from_file``（本番 ``pipeline_h3._decode`` の Sol 分岐と同じ呼び方）を 1 回だけ読み、20 回使い回す。
* ``decode(latents)`` の CPU uint8 フレームを ``media_out.write_mp4`` で書く（本番と同じ x264 crf 19・BT.709）。
  **音声は付けない**（補正は映像だけで、音声 VAE を読まずに済ませるため。音声の指標は Stage 2 の通し生成で見る）。

ペア（clip a → clip b、b = a + 1）:

* 並び = clip a 全体（72 潜在、clip a ≥ 1 は凍結部込み）＋ 補正した clip b の [7:]（65 潜在）= 137 潜在 = 464 フレーム。
  連結後の潜在の開始は clip a の開始（pair 1 = 0、pair 5 = 260。どちらも 5 潜在ブロックの境界）。
* アンカー = clip a の [7:72]（pair 1 は clip 0、pair 5 は clip 4 の新規領域。計画どおり）。
* 条件 = k ∈ {0.5, 0.75, 1.0} × N ∈ {0, 7, 14} ＋ k=0 対照（N=0 は一様、N>0 はランプ）。クランプは既定で無し
  （ここで「1 クリップ分の gain」の実測範囲を記録し、クランプ幅を決める）。
* ``--context-blocks c``：前後に c ブロック（5 潜在）ずつ、補正しない通しの潜在を足してデコードし、その分の
  フレームを切り落とす（忠実度の確認で差が大きいときの手当て）。

忠実度の確認（k=0 対照）: 部分デコードの mp4 と通しの mp4（``--full-mp4``、既定は ``<run-dir>/output.mp4``）の
継ぎ目 ±7 フレームを比べ、Y 平均・OKLab クロマ平均の「段差」（anchor_metrics.step_at）の差が通しの段差の 10% を
超えたら ``needs_context`` を立てる（フレーム単位の |ΔY| の平均も記録）。

出力: 小さいもの ``Docs/.../offline/<tag>/offline.json``、mp4 は ``outputs/.../offline/<tag>/pair{p}_k{k}_N{N}.mp4``。
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
DRY = "--dry-run" in sys.argv
if DRY:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse  # noqa: E402
import json  # noqa: E402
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
import anchor_metrics as AM  # noqa: E402

SPIKE = "h3-latent-anchor-spike-2026-12-08"
BIG = REPO / "outputs" / SPIKE
BLOCK = 5
BLOCK_FRAMES = 17
K_GRID = (0.5, 0.75, 1.0)
N_GRID = (0, 7, 14)
FIDELITY_HALF = 7
FIDELITY_RATIO = 0.10


def log(msg: str) -> None:
    print(f"[anchor_offline] {msg}", file=sys.stderr, flush=True)


def conditions() -> list[tuple[float, int]]:
    return [(0.0, 0)] + [(k, N) for k in K_GRID for N in N_GRID]


def load_clips(run_dir: Path, synthetic: bool) -> list[torch.Tensor]:
    if synthetic:
        g = torch.Generator().manual_seed(0)
        vids = []
        prev = None
        for i in range(6):
            v = torch.randn((1, 24, 72, 50, 36), generator=g) * (1.0 + 0.05 * i)
            if prev is not None:
                v[:, :, :7] = prev[:, :, -7:]
            vids.append(v)
            prev = v
        return vids
    files = sorted(run_dir.glob("clip*_video.pt"), key=lambda p: int(p.stem[4:].split("_")[0]))
    if not files:
        raise SystemExit(f"{run_dir} に clip*_video.pt がありません（Stage 0.0 の mode none の出力）")
    return [torch.load(f, map_location="cpu") for f in files]


def concat(vids: list[torch.Tensor], k: int = AC.ANCHOR_START) -> tuple[torch.Tensor, list[int]]:
    """チェーンの ``video_cat`` と同じ連結（clip ≥ 1 は [k:]）と、各クリップ（凍結部込み）の連結後の開始。"""
    starts, total = [], 0
    for i, v in enumerate(vids):
        starts.append(0 if i == 0 else total - k)
        total += int(v.shape[2]) - (0 if i == 0 else k)
    cat = torch.cat([vids[0]] + [v[:, :, k:] for v in vids[1:]], dim=2)
    return cat, starts


def frames_of(t_lat: int) -> int:
    from engine_h3 import dwd as D  # noqa: PLC0415

    return int(sum(D.block_frames(int(t_lat))))


def build_pair(vids, starts, cat, a: int, k: float, N: int, clamp, ctx: int):
    """(デコードする潜在、切り落とす先頭フレーム数、ペアのフレーム数、連結後の開始フレーム、記録)。"""
    b = a + 1
    fz = AC.ANCHOR_START
    mu0, s0 = AC.channel_stats(vids[a][:, :, fz:])
    corrected, rec = AC.apply_correction(vids[b], fz, mu0, s0, k=k, N=N, clamp=clamp)
    if k == 0.0 and not torch.equal(corrected, vids[b]):
        raise RuntimeError("k=0 で恒等にならない")
    pair = torch.cat([vids[a], corrected[:, :, fz:]], dim=2)
    start = starts[a]
    if start % BLOCK:
        raise RuntimeError(f"pair {b}: 開始 {start} が 5 潜在ブロックの境界ではない（部分デコードの対応が崩れる）")
    end = start + int(pair.shape[2])
    pre = min(ctx * BLOCK, start)
    post = min(ctx * BLOCK, int(cat.shape[2]) - end)
    seq = torch.cat([cat[:, :, start - pre:start], pair, cat[:, :, end:end + post]], dim=2)
    pair_frames = frames_of(int(pair.shape[2]))
    rec.update({"pair": b, "anchor_clip": a, "latents": [start, end], "context_latents": [pre, post],
                "frame_offset": start // BLOCK * BLOCK_FRAMES, "pair_frames": pair_frames})
    return seq, pre // BLOCK * BLOCK_FRAMES, pair_frames, start // BLOCK * BLOCK_FRAMES, rec


def read_window(mp4: Path, lo: int, hi: int) -> np.ndarray:
    """mp4 のフレーム [lo, hi) の輝度（Rec.709）と OKLab クロマ平均を読む（必要な所までだけ読み流す）。"""
    info = AM.probe(mp4)
    ys, chs = [], []
    for i, rgb in enumerate(AM.iter_frames(mp4, info["width"], info["height"], max_frames=hi)):
        if i < lo:
            continue
        y = AM.luma(rgb)
        lab = AM.srgb_to_oklab(rgb.astype(np.float32) / 255.0)
        ys.append(y)
        chs.append(float(np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2).mean()))
    return np.stack(ys), np.asarray(chs)


def fidelity(partial: Path, full: Path, seam_new_local: int, offset: int) -> dict:
    """k=0 対照の部分デコードと通しの mp4 の、継ぎ目 ±7 フレームの比較。"""
    lo, hi = seam_new_local - FIDELITY_HALF, seam_new_local + FIDELITY_HALF
    yp, cp = read_window(partial, lo, hi)
    yf, cf = read_window(full, offset + lo, offset + hi)
    if yp.shape != yf.shape:
        return {"error": f"窓の形が違う {yp.shape} / {yf.shape}"}
    ym_p, ym_f = yp.mean(axis=(1, 2)), yf.mean(axis=(1, 2))
    n = FIDELITY_HALF
    st = {}
    for name, sp, sf in (("y_mean", ym_p, ym_f), ("ok_chroma", cp, cf)):
        step_p = AM.step_at(np.asarray(sp, dtype=np.float64), n, FIDELITY_HALF)
        step_f = AM.step_at(np.asarray(sf, dtype=np.float64), n, FIDELITY_HALF)
        diff = abs(step_p - step_f)
        st[name] = {"step_partial": step_p, "step_full": step_f, "abs_diff": diff,
                    "exceeds_10pct": bool(diff > FIDELITY_RATIO * abs(step_f))}
    return {"window_local": [lo, hi], "window_full": [offset + lo, offset + hi],
            "frame_mean_abs_dY": [float(v) for v in np.abs(yp - yf).mean(axis=(1, 2))],
            "max_abs_dYmean": float(np.abs(ym_p - ym_f).max()), "steps": st,
            "needs_context": any(v["exceeds_10pct"] for v in st.values())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Latent anchor スパイク Stage 1（部分デコード）")
    ap.add_argument("--run-dir", required=True, help="mode none の潜在（clip*_video.pt）のフォルダ")
    ap.add_argument("--load-payload", help="load メッセージの JSON（GPU 実行で必須）")
    ap.add_argument("--pairs", default="1,5")
    ap.add_argument("--clamp", help="lo,hi（既定は無し）")
    ap.add_argument("--context-blocks", type=int, default=0)
    ap.add_argument("--full-mp4", help="忠実度の確認に使う通しの mp4（既定 <run-dir>/output.mp4）")
    ap.add_argument("--tag", default="stage1")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    run_dir = (REPO / args.run_dir) if not Path(args.run_dir).is_absolute() else Path(args.run_dir)
    clamp = tuple(float(v) for v in args.clamp.split(",")) if args.clamp else None
    pairs = [int(p) for p in args.pairs.split(",")]
    synthetic = args.dry_run and not any(run_dir.glob("clip*_video.pt"))
    small = HERE / "offline" / (args.tag if not args.dry_run else "_dry_run")
    big = BIG / "offline" / args.tag
    vids = load_clips(run_dir, synthetic)
    cat, starts = concat(vids)
    from h3_chain_math import compute_h3_chain_layout  # noqa: PLC0415

    lay = compute_h3_chain_layout([frames_of(int(v.shape[2])) for v in vids])
    rec: dict = {"run_dir": str(run_dir), "synthetic_latents": synthetic, "pairs": pairs, "clamp": clamp,
                 "context_blocks": args.context_blocks, "conditions": conditions(), "starts": starts,
                 "concat_latents": int(cat.shape[2]), "seam_new_frames": list(lay.seam_new_frames),
                 "audio": "なし（映像だけを書き出す）", "items": []}
    jobs = []
    for p in pairs:
        a = p - 1
        for k, N in conditions():
            seq, trim, nfr, off, r = build_pair(vids, starts, cat, a, k, N, clamp, args.context_blocks)
            r["seam_new_local"] = int(lay.seam_new_frames[a]) - off
            r["file"] = f"pair{p}_k{k:g}_N{N}.mp4"
            jobs.append((seq, trim, nfr, r))
    if args.dry_run:
        for seq, trim, nfr, r in jobs:
            r.update(seq_shape=list(seq.shape), trim_frames=trim, decoded_frames=frames_of(int(seq.shape[2])))
            rec["items"].append({k: v for k, v in r.items() if k not in ("weights", "mu", "sigma", "mu_post",
                                                                         "sigma_post", "shift_at_k")})
        small.mkdir(parents=True, exist_ok=True)
        (small / "offline_dry_run.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        for it in rec["items"]:
            log(f"{it['file']}: latents {it['latents']} ctx {it['context_latents']} seq {it['seq_shape'][2]} "
                f"frames {it['pair_frames']} (+trim {it['trim_frames']}) seam_local {it['seam_new_local']} "
                f"gain_raw[min,max]=[{min(it['gain_raw']):.3f},{max(it['gain_raw']):.3f}]")
        log(f"dry-run: {len(jobs)} 条件（合成潜在={synthetic}）→ {small / 'offline_dry_run.json'}")
        return 0
    if not args.load_payload:
        log("--load-payload が必要です")
        return 2
    if not torch.cuda.is_available():
        log("CUDA が使えません")
        return 2
    from anchor_run import sol_vae_path_from_manifest  # noqa: PLC0415
    from engine_h3 import pipeline_h3 as P  # noqa: PLC0415
    from engine_h3 import sol_vae as SV  # noqa: PLC0415
    from engine_h3.media_out import write_mp4  # noqa: PLC0415

    msg = json.loads(Path(args.load_payload).read_text(encoding="utf-8"))
    d = P.H3LoadOptions()
    options = P.H3LoadOptions(blocks_on_gpu=int(msg.get("blocks_on_gpu", d.blocks_on_gpu)),
                              attention_backend=str(msg.get("attention_backend") or d.attention_backend),
                              block_swap_prefetch=bool(msg.get("block_swap_prefetch", d.block_swap_prefetch)),
                              deterministic=bool(msg.get("deterministic", d.deterministic)))
    paths = P.H3Paths(transformer=str(msg["transformer_path"]), text_encoder=str(msg["text_encoder_path"]),
                      video_vae=str(msg["video_vae_path"]), audio_vae=str(msg["audio_vae_path"]),
                      tokenizer_dir=str(msg["tokenizer_dir"]))
    device = torch.device("cuda")
    small.mkdir(parents=True, exist_ok=True)
    big.mkdir(parents=True, exist_ok=True)
    full_mp4 = Path(args.full_mp4) if args.full_mp4 else run_dir / "output.mp4"
    if not full_mp4.is_absolute():
        full_mp4 = REPO / full_mp4
    code = 1
    pipe = P.H3Pipeline(paths, options, device=device, progress=lambda *a, **k: None, log=log)
    try:
        rec["build_report"] = pipe.load()
        sol_path = sol_vae_path_from_manifest()
        problem = SV.file_fallback(sol_path) or (SV.file_problems(sol_path) or [None])[0] or SV.kitchen_problem()
        if problem:
            raise RuntimeError(f"Sol-H3-VAE が使えません: {problem}")
        t0 = time.perf_counter()
        dec = SV.SolDecoder.from_file(sol_path, device=device)
        rec["decoder"] = dec.load_report
        log(f"Sol decoder loaded in {time.perf_counter() - t0:.1f}s")
        for seq, trim, nfr, r in jobs:
            t = time.perf_counter()
            with torch.no_grad():
                frames = dec.decode(seq.to(device))
            frames = frames[trim:trim + nfr].contiguous()
            if int(frames.shape[0]) != nfr:
                raise RuntimeError(f"{r['file']}: {frames.shape[0]} フレーム（{nfr} のはず）")
            out = big / r["file"]
            write_mp4(str(out), frames, fps=24, audio=None)
            r.update(path=str(out.relative_to(REPO)), nonfinite_pixels=dec.last_stats.get("nonfinite_pixels"),
                     seconds=round(time.perf_counter() - t, 1))
            del frames
            P._free_cuda()
            if r["k"] == 0.0 and full_mp4.is_file():
                r["fidelity"] = fidelity(out, full_mp4, r["seam_new_local"], r["frame_offset"])
                log(f"{r['file']}: fidelity needs_context={r['fidelity'].get('needs_context')}")
            rec["items"].append(r)
            log(f"{r['file']}: {r['seconds']} s gain_raw[min,max]=[{min(r['gain_raw']):.4f},{max(r['gain_raw']):.4f}]")
            (small / "offline.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        g = [x for it in rec["items"] if it["k"] > 0 for x in it["gain_raw"]]
        rec["gain_raw_range_all"] = [min(g), max(g)] if g else None
        rec["needs_context"] = any((it.get("fidelity") or {}).get("needs_context") for it in rec["items"])
        code = 0
    except BaseException as exc:  # noqa: BLE001
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()
        log(rec["error"])
    finally:
        try:
            pipe.close()
        except Exception as exc:  # noqa: BLE001
            log(f"pipe.close failed (ignored): {exc!r}")
        (small / "offline.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
