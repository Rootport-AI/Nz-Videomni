r"""Latent anchor スパイク：ランプ追試の目視用（ブラインド）の写しと、継ぎ目の切り出し（CPU のみ）。

計画（ランプ追試）の「オーナーに見てもらうもの」:

* 通しの動画 5 本（U0・R7・R14・Z14・C14）に、組ごとにランダムな記号（A〜E）を付けた写しを作る。
  記号と方式の対応表は別のファイル（既定 ``Docs/.../ramp/blind_key.json``）に置き、判定の後に開ける。
  写しは ``shutil.copyfile``（更新時刻はコピーした時刻）で、記号の順に作る（時刻から方式が分からないように）。
* 主な継ぎ目について、前 3 秒から後 4 秒（新規の最初のフレーム n に対して [n−72, n+96)、168 フレーム）を
  切り出した短い動画を作る。``-c copy`` ではなく再エンコード（libx264 crf 18、yuv420p、trim フィルタで
  フレーム単位に切る）。画面の確認用なので音声は付けない。
  主な継ぎ目：atago 1・3、takao 3・4・5、marine 1〜5（継ぎ目 n は Clip n と n+1 の間）。
* ``ramp_run.json`` に h の印（flag_motion）がある継ぎ目は、``index.txt`` に「動きがある」と書き添える。

デコード（``anchor_ramp_decode.py``）が終わった後に実行する。リポジトリのルートから（Git Bash）::

    PY=./.venv-engine-h3/Scripts/python.exe; D=Docs/Outputs-archive/h3-latent-anchor-spike-2026-12-08
    $PY -I $D/ramp_blind_prep.py --dry-run     # 何を作るかの表示だけ（mp4 が無くても動く）
    $PY -I $D/ramp_blind_prep.py               # 写し・切り出し・対応表

出力: ``outputs/h3-latent-anchor-spike-2026-12-08/ramp/blind/<組>/<組>_<記号>.mp4``、
``.../blind/<組>/seam<n>_<組>_<記号>.mp4``、``.../blind/index.txt``（対応表は含まない）、対応表 ``--key``。
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SPIKE = "h3-latent-anchor-spike-2026-12-08"
FFMPEG = REPO / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe"
FFPROBE = REPO / "tools" / "ffmpeg" / "bin" / "ffprobe.exe"

PAIRS = ("atago", "takao", "marine")
TAGS = ("U0", "R7", "R14", "Z14", "C14")
LETTERS = ("A", "B", "C", "D", "E")
#: 主な継ぎ目（1..5）
SEAMS = {"atago": (1, 3), "takao": (3, 4, 5), "marine": (1, 2, 3, 4, 5)}
#: 継ぎ目 1..5 の新規の最初のフレーム（6 × 243 フレームの幾何。h3_chain_math で確かめる）
NEW_STARTS = (243, 464, 685, 906, 1127)
EXPECT_FRAMES = 1348
FPS = 24
PRE_S, POST_S = 3, 4


def log(msg: str) -> None:
    print(f"[ramp_blind] {msg}", file=sys.stderr, flush=True)


def nb_frames(mp4: Path) -> int | None:
    r = subprocess.run([str(FFPROBE), "-v", "error", "-select_streams", "v:0", "-count_packets",
                        "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(mp4)],
                       capture_output=True, text=True)
    try:
        return int(r.stdout.strip().split(",")[0])
    except ValueError:
        return None


def check_geometry() -> None:
    sys.path.insert(0, str(REPO))
    from h3_chain_math import compute_h3_chain_layout  # noqa: PLC0415

    got = tuple(int(v) for v in compute_h3_chain_layout([243] * 6).seam_new_frames)
    if got != NEW_STARTS:
        raise SystemExit(f"継ぎ目の幾何が想定と違う: {got}")


def cut_cmd(src: Path, dst: Path, a: int, b: int) -> list[str]:
    return [str(FFMPEG), "-v", "error", "-y", "-i", str(src), "-map", "0:v:0", "-an",
            "-vf", f"trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS",
            "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", "-r", str(FPS),
            "-movflags", "+faststart", str(dst)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ランプ追試：ブラインドの写しと継ぎ目の切り出し")
    ap.add_argument("--pairs", default=",".join(PAIRS))
    ap.add_argument("--src-root", default=str(REPO / "outputs" / SPIKE / "ramp"),
                    help="<組>_<tag>/output.mp4 のある所（試験用に差し替えられる）")
    ap.add_argument("--out-root", default=str(REPO / "outputs" / SPIKE / "ramp" / "blind"))
    ap.add_argument("--key", default=str(HERE / "ramp" / "blind_key.json"), help="対応表（判定の後に開ける）")
    ap.add_argument("--ramp-run", default=str(HERE / "ramp" / "ramp_run.json"), help="h の印を読む（無ければ省く）")
    ap.add_argument("--seed", type=int, help="記号の割り当ての乱数の種（既定は OS の乱数。試験用）")
    ap.add_argument("--force", action="store_true", help="既存の対応表を上書きする（通常は使わない）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    check_geometry()
    pairs = [p.strip() for p in args.pairs.split(",") if p.strip()]
    if any(p not in PAIRS for p in pairs):
        log(f"不明な組: {pairs}")
        return 2
    src_root, out_root, key_path = Path(args.src_root), Path(args.out_root), Path(args.key)
    flags: dict = {}
    rr = Path(args.ramp_run)
    if rr.is_file():
        rec = json.loads(rr.read_text(encoding="utf-8"))
        flags = {p: (rec.get("pairs", {}).get(p) or {}).get("flagged_seams") or [] for p in pairs}
    missing, bad = [], []
    for p in pairs:
        for t in TAGS:
            src = src_root / f"{p}_{t}" / "output.mp4"
            if not src.is_file():
                missing.append(str(src))
            elif not args.dry_run:
                n = nb_frames(src)
                if n != EXPECT_FRAMES:
                    bad.append(f"{src}: {n} フレーム")
    rng = random.Random(args.seed) if args.seed is not None else random.SystemRandom()
    key = {"written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "note": "判定の後に開ける", "pairs": {}}
    plan = []
    for p in pairs:
        letters = list(LETTERS)
        rng.shuffle(letters)
        mapping = dict(zip(letters, TAGS))           # 記号 → 方式
        key["pairs"][p] = dict(sorted(mapping.items()))
        for L in sorted(mapping):
            src = src_root / f"{p}_{mapping[L]}" / "output.mp4"
            plan.append(("copy", src, out_root / p / f"{p}_{L}.mp4", None))
        for s in SEAMS[p]:
            n = NEW_STARTS[s - 1]
            a, b = n - PRE_S * FPS, n + POST_S * FPS
            for L in sorted(mapping):
                src = src_root / f"{p}_{mapping[L]}" / "output.mp4"
                plan.append(("cut", src, out_root / p / f"seam{s}_{p}_{L}.mp4", (a, b)))
    index = [f"ランプ追試のブラインド比較（{key['written_at']}）。記号は組ごとにランダム。対応表は別ファイル。", ""]
    for p in pairs:
        index.append(f"[{p}] 通し：{', '.join(f'{p}_{L}.mp4' for L in LETTERS)}")
        for s in SEAMS[p]:
            n = NEW_STARTS[s - 1]
            note = "  ※ 動きがある（h の印）" if s in flags.get(p, []) else ""
            index.append(f"  継ぎ目 {s}（Clip {s}→{s + 1}、{n / FPS:.2f} 秒）：seam{s}_{p}_<記号>.mp4 = "
                         f"通しの {(n - PRE_S * FPS) / FPS:.2f}〜{(n + POST_S * FPS) / FPS:.2f} 秒（継ぎ目は切り出しの 3.00 秒）{note}")
        index.append("")
    if args.dry_run:
        for op, src, dst, ab in plan:
            log(f"(dry) {op} {src.relative_to(src_root) if src.is_relative_to(src_root) else src} → "
                f"{dst.relative_to(out_root) if dst.is_relative_to(out_root) else dst}" + (f" frames [{ab[0]},{ab[1]})" if ab else ""))
        log(f"(dry) 写し {sum(1 for x in plan if x[0] == 'copy')} 本、切り出し {sum(1 for x in plan if x[0] == 'cut')} 本、"
            f"対応表 → {key_path}（dry-run では書かない）")
        log("(dry) index.txt:\n" + "\n".join(index))
        if missing:
            log(f"(dry) まだ無い入力 {len(missing)} 本（デコードの後に実行する）")
        return 0
    if missing or bad:
        log(f"入力がそろっていない: 無い {missing} / フレーム数が違う {bad}")
        return 2
    if key_path.exists() and not args.force:
        log(f"対応表 {key_path} が既にあります（ブラインドを保つため上書きしない。--force で上書き）")
        return 2
    out_root.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    t0 = time.perf_counter()
    for op, src, dst, ab in plan:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if op == "copy":
            shutil.copyfile(src, dst)
        else:
            r = subprocess.run(cut_cmd(src, dst, ab[0], ab[1]), capture_output=True, text=True)
            if r.returncode != 0:
                log(f"ffmpeg が失敗: {dst}: {r.stderr[-500:]}")
                return 1
            n = nb_frames(dst)
            if n != ab[1] - ab[0]:
                log(f"{dst}: {n} フレーム（{ab[1] - ab[0]} のはず）")
                return 1
        log(f"{op}: {dst.relative_to(out_root)}")
    (out_root / "index.txt").write_text("\n".join(index) + "\n", encoding="utf-8")
    log(f"完了：{len(plan)} 本（{time.perf_counter() - t0:.0f} s）→ {out_root}、対応表 → {key_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
