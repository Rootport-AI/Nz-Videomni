r"""Stage 3: 復号だけの模擬（計画 §6）。H3 の venv、GPU（復号器だけ。DiT は読み込まない）。

リポジトリのルートから::

    PY=.venv-engine-h3\Scripts\python.exe; S=Docs\Outputs-archive\h3-latent-anchor-v2v-2026-12-14\c_simulate.py
    %PY% -I -B %S% --mode enc [--only cont_apex,...] [--dry-run]   # (ii) 仮説B の判定（必ず行う）
    %PY% -I -B %S% --mode dit [--runs v2_marine_k0,...] [--dry-run] # (i) 潜在の種類の違い（条件つき、§6.1）

どちらも本番の ``engine_h3.latent_anchor.apply_latent_anchor`` を既定の設定で当てる: 強さ 1、なじませ区間 70
（``h3_chain_math.resolve_latent_anchor_defaults([243])`` → ``latent_anchor_geometry`` で N = 14）、上限 20%・100%、固定 7。
比べる相手は同じ潜在を補正なしで同じ道で復号したもの（N）。

復号器（§11.1）: 高速化を切った APEX の対照（kind ``apex_noaccel``）だけ標準の映像 VAE の復号器
（``H3VideoDecoder``、bf16、``tiled=True``。本番の ``pipeline_h3._decode`` の標準の分岐と同じ）。ほかはすべて
Sol-H3-VAE（``sol_vae.SolDecoder``、本番の Sol の分岐と同じ）。

(ii) の入力: ``measure.py --stage b`` が保存した続きの enc 潜在（72 個）と、源モードの基準（全体）の統計。出すもの:
補正なし N・あり C の mp4（頭の 22 フレームを本番の ``media_out.cut_head`` で切る）、§5.5 の量の材料
（補正が全開の区間 [25:70)、画素 85〜237 の平均。復号した画素をそのまま測る）、ブラインドの写しと対応表。
(i) の入力: スパイクの DiT 潜在（clip0、72 個）と、同じ画素の [7:72) の P2 の enc 統計（measure.py --stage a が保存）。

出力: 数字 → ``Docs/.../stage3/sim_enc_<続き>.json``・``sim_dit_<run>.json``。mp4・対応表 → ``outputs/.../stage3/``
（ブラインドの写しは ``stage3/blind/``、対応表 ``stage3/blind_key.json`` は見る前に開かない）。
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
if "--dry-run" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse  # noqa: E402
import gc  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2v_common as VC  # noqa: E402

import torch  # noqa: E402

TAG = "c_simulate"
S3_SMALL = VC.SMALL / "stage3"
S3_BIG = VC.BIG / "stage3"
S2_SMALL = VC.SMALL / "stage2"
S2_BIG = VC.BIG / "stage2"
S1_BIG = VC.BIG / "stage1"
METRICS = ("y_mean", "y_std", "ok_chroma", "hue_deg", "hsv_s", "sharp", "clip_hi", "clip_lo")


def settings_and_n() -> tuple[dict, int]:
    """本番の既定（クリップ 1 本、243 フレーム）: 強さ 1・なじませ区間 70 → N = 14・上限 20 / 100。"""
    s = VC.HCM.resolve_latent_anchor_defaults([VC.CONT_PX])
    return s, VC.HCM.latent_anchor_geometry(s).ramp_latents


def correct(z: torch.Tensor, mu0: torch.Tensor, sigma0: torch.Tensor) -> tuple[torch.Tensor, dict]:
    from engine_h3.latent_anchor import apply_latent_anchor  # noqa: PLC0415

    s, n = settings_and_n()
    out, rec = apply_latent_anchor(z, mu0, sigma0, strength=float(s["strength"]), ramp_latents=n,
                                   cap_contrast_pct=int(s["cap_contrast_pct"]), cap_color_pct=int(s["cap_color_pct"]),
                                   frozen=VC.K_FIXED)
    rec["frozen_bit_equal"] = bool(torch.equal(out[:, :, :VC.K_FIXED], z[:, :, :VC.K_FIXED]))
    if not rec["frozen_bit_equal"]:
        raise RuntimeError("固定の頭 [0:7) が変わりました")
    rec["settings"] = s
    rec["ramp_latents"] = n
    # チャンネルごとの上限の前の値と、どの上限に当たったか（報告用。record の mu・sigma と向け先から計算し直す）
    mu = torch.tensor(rec["mu"])
    sg = torch.tensor(rec["sigma"])
    m0 = mu0.detach().to(torch.float32).reshape(-1).cpu()
    s0 = sigma0.detach().to(torch.float32).reshape(-1).cpu()
    p = int(s["cap_contrast_pct"]) / 100.0
    lim = int(s["cap_color_pct"]) / 100.0
    g_raw = s0 / sg
    d_ratio = (m0 - mu) / s0
    rec["target_mu"] = VC._fl(m0)
    rec["target_sigma"] = VC._fl(s0)
    rec["gain_raw"] = VC._fl(g_raw)
    rec["delta_ratio_raw"] = VC._fl(d_ratio)
    rec["contrast_cap_channels"] = [c for c in range(len(g_raw)) if g_raw[c] < 1 / (1 + p) or g_raw[c] > 1 + p]
    rec["color_cap_channels"] = [c for c in range(len(d_ratio)) if abs(float(d_ratio[c])) > lim]
    return out, rec


class Decoders:
    """Sol と標準の復号器を、使う分だけ 1 つずつ読み込む（同時に 2 つは持たない）。"""

    def __init__(self, device) -> None:
        self.device = device
        self.kind = None
        self.dec = None
        self.report: dict = {}

    def get(self, kind: str):
        if self.kind == kind:
            return self.dec
        self.close()
        t0 = time.perf_counter()
        if kind == "sol":
            from engine_h3 import sol_vae as SV  # noqa: PLC0415

            path = VC.sol_vae_path()
            problem = SV.file_fallback(path) or (SV.file_problems(path) or [None])[0] or SV.kitchen_problem()
            if problem:
                raise RuntimeError(f"Sol-H3-VAE が使えません: {problem}")
            self.dec = SV.SolDecoder.from_file(path, device=self.device)
            self.report[kind] = {"path": VC.rel(path), "load": self.dec.load_report}
        else:
            from engine_h3.video_vae import H3VideoDecoder  # noqa: PLC0415

            self.dec = H3VideoDecoder.from_file(VC.video_vae_path(), device=self.device, dtype=torch.bfloat16)
            self.report[kind] = {"path": VC.rel(VC.video_vae_path()), "dtype": "bfloat16", "tiled": True}
        self.kind = kind
        VC.log(TAG, f"decoder {kind} loaded in {time.perf_counter() - t0:.1f}s")
        return self.dec

    def decode(self, kind: str, z: torch.Tensor) -> tuple[torch.Tensor, dict]:
        dec = self.get(kind)
        t0 = time.perf_counter()
        info: dict = {"decoder": kind}
        with torch.no_grad():
            if kind == "sol":
                from engine_h3 import sol_vae as SV  # noqa: PLC0415

                if SV.size_fallback(z.shape) is not None:
                    raise RuntimeError(f"本番なら Sol から外れる大きさ: {SV.latent_tokens(z.shape)} トークン")
                frames = dec.decode(z.to(self.device))
                info["nonfinite_pixels"] = dec.last_stats.get("nonfinite_pixels")
            else:
                frames = dec.decode(z.to(self.device), tiled=True)
        info["seconds"] = round(time.perf_counter() - t0, 1)
        free_cuda()
        return frames, info

    def close(self) -> None:
        if self.dec is not None:
            del self.dec
            self.dec = None
            self.kind = None
            free_cuda()


def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def pix_window(frames: torch.Tensor) -> dict:
    """補正が全開の区間（潜在 [25, 70) → 画素 [85, 238)）の画素の指標の平均（復号した uint8 をそのまま測る）。"""
    a, b = VC.pixel_span(*VC.FULL_ON)
    rows = VC.pixel_rows(frames[a:b].numpy())
    return VC.pixel_mean(rows)


def write_video(frames: torch.Tensor, path: Path, trim_head: bool) -> int:
    """mp4 にする（音声なし）。``trim_head`` なら本番の ``media_out.cut_head`` で頭の 22 フレームを切る。"""
    from engine_h3 import constants as C  # noqa: PLC0415
    from engine_h3.media_out import cut_head, write_mp4  # noqa: PLC0415

    if trim_head:
        n = int(frames.shape[0])
        silent = torch.zeros(2, round(n * C.AUDIO_SAMPLE_RATE / VC.FPS), dtype=torch.float32)
        frames, _w, _n, _info = cut_head(frames, silent, trim_frames=VC.OVERLAP_PX, num_frames=n, fps=VC.FPS,
                                         sr=C.AUDIO_SAMPLE_RATE)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_mp4(str(path), frames.contiguous(), fps=VC.FPS, audio=None)
    return int(frames.shape[0])


def blind_copies(key_file: Path, blind_dir: Path, name: str, files: dict[str, Path]) -> dict:
    """N・C の写しを記号（X / Y、無作為）で ``blind_dir`` に置き、対応表に書き足す。"""
    labels = ["X", "Y"]
    random.SystemRandom().shuffle(labels)
    table = VC.read_json(key_file) if key_file.is_file() else {}
    entry = {}
    for lab, (which, src) in zip(labels, sorted(files.items())):
        dst = blind_dir / f"{name}_{lab}.mp4"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        entry[lab] = which
    table[name] = entry
    VC.write_json(key_file, table)
    return {"blind_files": sorted(VC.rel(blind_dir / f"{name}_{lab}.mp4") for lab in labels)}


# --------------------------------------------------------------------------- #
# (ii) enc
# --------------------------------------------------------------------------- #

def enc_items(only: list[str] | None) -> list[dict]:
    man = VC.read_json(S2_SMALL / "requests" / "manifest.json")
    items = []
    for j in man["jobs"]:
        if j["phase"] != "continue" or (only and j["name"] not in only):
            continue
        mb = S2_SMALL / f"measure_b_{j['name']}.json"
        items.append({"name": j["name"], "kind": j["kind"], "measure": mb,
                      "decoder": "std" if j["kind"] == "apex_noaccel" else "sol"})
    return items


def mode_enc(args, device) -> int:
    only = [x.strip() for x in args.only.split(",")] if args.only else None
    items = enc_items(only)
    for it in items:
        ok = it["measure"].is_file()
        VC.log(TAG, f"{it['name']}: kind={it['kind']} decoder={it['decoder']} measure_b={'ok' if ok else 'MISSING'}")
    s, n = settings_and_n()
    VC.log(TAG, f"settings {s} -> N={n}")
    if args.dry_run:
        return 0
    items = [it for it in items if it["measure"].is_file()]
    # 同じ復号器をまとめる（Sol を先に、標準を最後に）
    items.sort(key=lambda it: it["decoder"] != "sol")
    decs = Decoders(device)
    code = 0
    try:
        for it in items:
            t0 = time.perf_counter()
            mb = VC.read_json(it["measure"])
            z = torch.load(VC.REPO / mb["enc_file"], map_location="cpu").to(torch.float32)
            ref_z = torch.load(VC.REPO / mb["ref"]["enc_file"], map_location="cpu").to(torch.float32)
            a, b = mb["ref"]["windows"]["all"]["latents"]
            st = VC.stats(ref_z[:, :, a:b])
            js = VC.stats_from_json(mb["ref"]["windows"]["all"]["stats"])
            ref_check = float(max((st["mu"] - js["mu"]).abs().max(), (st["sigma"] - js["sigma"]).abs().max()))
            zc, rec = correct(z, st["mu"], st["sigma"])
            out = {"name": it["name"], "kind": it["kind"], "decoder": it["decoder"], "ref_stats_check_maxdiff": ref_check,
                   "record": rec, "S": mb["ref"]["windows"]["local"]["pixels"], "files": {}}
            d = S3_BIG / it["name"]
            vids = {}
            for which, lat in (("N", z), ("C", zc)):
                frames, info = decs.decode(it["decoder"], lat)
                if int(frames.shape[0]) != VC.CONT_PX:
                    raise RuntimeError(f"{it['name']} {which}: {frames.shape[0]} フレーム（{VC.CONT_PX} のはず）")
                out[which] = pix_window(frames)
                out[f"decode_{which}"] = info
                vids[which] = d / f"{which}.mp4"
                out["files"][which] = {"path": VC.rel(vids[which]),
                                       "frames": write_video(frames, vids[which], trim_head=True)}
                del frames
                gc.collect()
            out.update(blind_copies(S3_BIG / "blind_key.json", S3_BIG / "blind", it["name"], vids))
            out["C_minus_N"] = {m: out["C"][m] - out["N"][m] for m in METRICS}
            out["seconds"] = round(time.perf_counter() - t0, 1)
            VC.write_json(S3_SMALL / f"sim_enc_{it['name']}.json", out)
            VC.log(TAG, f"{it['name']}: C-N " + " ".join(f"{m}={v:+.4f}" for m, v in out["C_minus_N"].items())
                        + f" ({out['seconds']} s)")
    except BaseException as exc:  # noqa: BLE001
        VC.log(TAG, f"失敗: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        code = 1
    finally:
        decs.close()
    return code


# --------------------------------------------------------------------------- #
# (i) dit（条件つき）
# --------------------------------------------------------------------------- #

def mode_dit(args, device) -> int:
    runs = [r.strip() for r in args.runs.split(",") if r.strip()]
    todo = []
    for run in runs:
        dit = VC.SPIKE_BIG / "runs" / run / "clip0_video.pt"
        enc = S1_BIG / run / "P2" / "enc_head.pt"
        VC.log(TAG, f"{run}: dit={'ok' if dit.is_file() else 'MISSING'} P2 enc_head={'ok' if enc.is_file() else 'MISSING'}")
        if dit.is_file() and enc.is_file():
            todo.append((run, dit, enc))
    if args.dry_run:
        return 0 if len(todo) == len(runs) else 1
    decs = Decoders(device)
    code = 0
    try:
        for run, dit_p, enc_p in todo:
            t0 = time.perf_counter()
            z = torch.load(dit_p, map_location="cpu").to(torch.float32)
            target = VC.stats(torch.load(enc_p, map_location="cpu").to(torch.float32)[:, :, VC.K_FIXED:VC.CLIP_LAT])
            zc, rec = correct(z, target["mu"], target["sigma"])
            out = {"run": run, "decoder": "sol", "record": rec, "target": "P2 enc [7:72) of the same pixels",
                   "files": {}}
            d = S3_BIG / "dit" / run
            vids = {}
            for which, lat in (("N", z), ("C", zc)):
                frames, info = decs.decode("sol", lat)
                if int(frames.shape[0]) != VC.CLIP_PX:
                    raise RuntimeError(f"{run} {which}: {frames.shape[0]} フレーム")
                out[which] = pix_window(frames)
                out[f"decode_{which}"] = info
                vids[which] = d / f"{which}.mp4"
                out["files"][which] = {"path": VC.rel(vids[which]),
                                       "frames": write_video(frames, vids[which], trim_head=False)}
                del frames
                gc.collect()
            out.update(blind_copies(S3_BIG / "blind_key_dit.json", S3_BIG / "blind_dit", run, vids))
            out["C_minus_N"] = {m: out["C"][m] - out["N"][m] for m in METRICS}
            out["seconds"] = round(time.perf_counter() - t0, 1)
            VC.write_json(S3_SMALL / f"sim_dit_{run}.json", out)
            VC.log(TAG, f"{run}: C-N " + " ".join(f"{m}={v:+.4f}" for m, v in out["C_minus_N"].items()))
    except BaseException as exc:  # noqa: BLE001
        VC.log(TAG, f"失敗: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        code = 1
    finally:
        decs.close()
    return code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("enc", "dit"), required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--runs", default="v2_marine_k0")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    device = None
    if not args.dry_run:
        from measure import gpu_precheck  # noqa: PLC0415

        gpu_precheck()
        VC.ensure_ffmpeg_path()
        device = torch.device("cuda")
    return mode_enc(args, device) if args.mode == "enc" else mode_dit(args, device)


if __name__ == "__main__":
    sys.exit(main())
