r"""Latent anchor の v2v 拡張・往復実験（2026-12-14）の共通部品。

計画: ``latent-anchor-v2v-roundtrip-experiment-2026-12-14.md``（Claude の計画ファイル。リポジトリの外。v2、§11 を含む）。
本番コードもスパイクのコードも変えない。ここにあるのは、パス・窓の定義・読み込み・統計・画素の指標の「組み合わせ」だけで、
中身は import して使う:

* 統計: ``engine_h3.latent_anchor.channel_stats``（本番）、``anchor_core.d_summary`` / ``spatial_sigma`` /
  ``per_frame_stats``（スパイク）
* 画素の指標: ``anchor_metrics.luma`` / ``frame_metrics``、BT.709 明示の読み込み ``anchor_metrics.iter_frames``（スパイク）
* 本番の読み込み: ``engine_h3.source_tail.read_source_tail``、切り出し: ``services.video_io.cut_tail_mp4`` /
  ``cut_window_mp4``、潜在と画素フレームの対応: ``h3_chain_math.h3_latent_of_frame`` / ``h3_latent_first_frame``

import しても GPU には触れない（torch は import するが CUDA は初期化しない）。``ensure_ffmpeg_path()`` は
``tools\ffmpeg\bin`` を PATH の先頭に置く（``run.ps1`` と同じ。``cut_tail_mp4`` は ``shutil.which`` で探す）。

窓の書き方: ``[a, b)`` は潜在の番号（a を含み b を含まない）。J は 6 クリップを連結した通し番号。
コードのクリップ番号は 0〜5（計画の Clip 1〜6）。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if not (REPO / "engine_h3").is_dir():
    raise SystemExit(f"リポジトリのルートが見つかりません: {REPO}")
SPIKE_DOC = REPO / "Docs" / "Outputs-archive" / "h3-latent-anchor-spike-2026-12-08"
for _p in (str(SPIKE_DOC), str(REPO), str(HERE)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import h3_chain_math as HCM  # noqa: E402

EXP = "h3-latent-anchor-v2v-2026-12-14"
#: 潜在・mp4・フレームごとの CSV（git の追跡外）。APEX から作ったものはここ（と uploads/）の外へ出さない。
BIG = REPO / "outputs" / EXP
#: スクリプト・小さい JSON / MD（数字だけ）。
SMALL = HERE
SPIKE_BIG = REPO / "outputs" / "h3-latent-anchor-spike-2026-12-08"
UPLOADS = REPO / "uploads" / "H3-latent-anchor-spike"
FFBIN = REPO / "tools" / "ffmpeg" / "bin"
FFMPEG = FFBIN / "ffmpeg.exe"
FFPROBE = FFBIN / "ffprobe.exe"
MANIFEST_H3 = REPO / "scripts" / "manifests" / "40-minimaxh3.json"
CONFIG_YAML = REPO / "config.yaml"

FPS = 24
#: 固定の頭（重なり）: 22 画素フレーム = 7 潜在（h3_chain_math の値をそのまま使う）。
OVERLAP_PX = HCM.H3_CHAIN_OVERLAP_FRAMES
K_FIXED = HCM.H3_CHAIN_OVERLAP_LATENTS
#: スパイクの実行の形（6 クリップ × 243 フレーム）。
CLIP_PX = 243
CLIP_LAT = 72
N_CLIPS = 6
NEW_LAT = CLIP_LAT - K_FIXED            # 65
CONCAT_LAT = CLIP_LAT + NEW_LAT * (N_CLIPS - 1)   # 397
TOTAL_PX = CLIP_PX + (CLIP_PX - OVERLAP_PX) * (N_CLIPS - 1)   # 1348
#: encode_clips の塊（17 フレーム → 5 潜在、末尾の 3 潜在を捨てる）。engine_h3.constants と同じ値。
ENC_CHUNK_PX = 17
ENC_CHUNK_LAT = 5
ENC_DROP = 3

#: 比の境目（オーナーが承認したアンカーのずれの比と同じ）。0.25 未満 = 関係ない、0.25〜0.5 = 保留、0.5 超 = 効く。
R_LO, R_HI = 0.25, 0.5
#: 濃さの上限 20% / 色味の上限 100%（本番の既定）。
CAP_CONTRAST_PCT = HCM.LATENT_ANCHOR_DEFAULT_CAP_CONTRAST_PCT
CAP_COLOR_PCT = HCM.LATENT_ANCHOR_DEFAULT_CAP_COLOR_PCT
LN_CAP = math.log(1.0 + CAP_CONTRAST_PCT / 100.0)

#: 1 クリップ分のずれ（記録の値。計画 §2。atago は §4.1 で足すときのため、スパイクの metrics/v2_atago/summary.md の値）。
#: 定義: その実行の Clip 2 の [7:72) の DiT 統計と、Clip 1 の [7:72] の DiT 統計の Dμ・Dσ（′ = Clip 1）。
DRIFT = {
    "s00_none": {"D_mu": 0.0511, "D_sigma": 0.0170, "size": [576, 800],
                 "source": "spike metrics/s00/summary.md"},
    "v2_marine_k0": {"D_mu": 0.0800, "D_sigma": 0.0352, "size": [896, 1152],
                     "source": "spike metrics/v2_marine/summary.md"},
    "t2v_k0": {"D_mu": 0.0447, "D_sigma": 0.0247, "size": [896, 1152],
               "source": "spike metrics/t2v/summary.md"},
    "v2_atago_k0": {"D_mu": 0.2029, "D_sigma": 0.0424, "size": [896, 1152],
                    "source": "spike metrics/v2_atago/summary.md"},
}
STAGE1_RUNS = ("s00_none", "v2_marine_k0", "t2v_k0")
#: 3 本で結論が割れたら足す実行（計画 §4.1）。
SPLIT_EXTRA_RUN = "v2_atago_k0"
#: 単位 u（Stage 2 の D2 用、計画 §2）: 上の表で最も小さい Dμ（t2v）。
U = 0.0447

# --------------------------------------------------------------------------- #
# Stage 1 の窓（計画 §4.3）
# --------------------------------------------------------------------------- #

#: 名前 → (クリップ 0..5, クリップ内の潜在 [a, b))
WINDOWS_A = {
    "A_ref": (0, 0, 72),   # Clip 1 全体（本番の既定の基準区間）
    "A_blk": (0, 5, 70),   # 先頭ブロックと末尾の ab を除いた 13 ブロック
    "A_b0": (0, 0, 5),     # 先頭ブロック（参考）
    "B6": (5, 7, 72),      # Clip 6 の新しい部分（いちばん焼けた所）
    "H7": (0, 65, 72),     # Clip 1 の末尾 22 フレーム（D2 の模擬の頭）
}
#: 主判定に使う窓（§4.5）
MAIN_WINDOWS = ("A_ref", "A_blk", "B6")
#: 符号化する 2 か所（画素 [a, b)、通し番号）。どちらも 17n+5 フレーム。
SEGMENTS_PX = {"head": (0, 243), "tail": (1122, 1348)}


def j_of(clip: int, local: int) -> int:
    """クリップ ``clip``（0..5）の潜在 ``local`` の通し番号 J。clip ≥ 1 は ``local >= 7``（固定の頭は前のクリップのもの）。"""
    clip, local = int(clip), int(local)
    if clip == 0:
        if not 0 <= local <= CLIP_LAT:
            raise ValueError(f"clip 0 の潜在 {local}")
        return local
    if not K_FIXED <= local <= CLIP_LAT:
        raise ValueError(f"clip {clip} の新しい部分は [7, 72]（{local}）")
    return CLIP_LAT + NEW_LAT * (clip - 1) + (local - K_FIXED)


def j_window(name: str) -> tuple[int, int]:
    """窓 ``name`` の J の範囲 [a, b)。"""
    clip, a, b = WINDOWS_A[name]
    if clip == 0:
        return a, b
    return j_of(clip, a), j_of(clip, b)


def new_part_j(n: int) -> tuple[int, int]:
    """計画の Clip n（1-based、n ≥ 2）の新しい部分の J: [72+65(n−2), 72+65(n−1))。"""
    if n < 2:
        raise ValueError("n >= 2")
    return CLIP_LAT + NEW_LAT * (n - 2), CLIP_LAT + NEW_LAT * (n - 1)


def pixel_span(lat_a: int, lat_b: int) -> tuple[int, int]:
    """潜在 [a, b) が受け持つ画素フレーム [first(a), first(b))（調査ノート §19.2、h3_chain_math の対応）。"""
    return HCM.h3_latent_first_frame(int(lat_a)), HCM.h3_latent_first_frame(int(lat_b))


def encode_chunks(n_frames: int) -> int:
    """``encode_clips`` が符号化する 17 フレームの塊の数（最後のフレームで 17 の倍数まで埋める）。"""
    return -(-int(n_frames) // ENC_CHUNK_PX)


def encoded_latents(n_frames: int) -> int:
    """``encode_clips`` の出力の潜在の数: 塊 × 5 − 3。"""
    if int(n_frames) < 2:
        raise ValueError("encode_clips は 2 フレーム以上")
    return encode_chunks(n_frames) * ENC_CHUNK_LAT - ENC_DROP


def segment_latent_start(seg: str) -> int:
    """符号化する区間 ``seg`` の先頭の J（画素の先頭フレームが持つ潜在）。"""
    a, _ = SEGMENTS_PX[seg]
    return HCM.h3_latent_of_frame(a)


def locate_j(ja: int, jb: int) -> tuple[str, int, int]:
    """J の窓 [ja, jb) を、どちらの符号化区間の何番目 [a, b) で取れるかに直す。"""
    for seg, (pa, pb) in SEGMENTS_PX.items():
        s0 = segment_latent_start(seg)
        s1 = s0 + encoded_latents(pb - pa)
        if s0 <= ja and jb <= s1:
            return seg, ja - s0, jb - s0
    raise ValueError(f"J[{ja}:{jb}) はどの符号化区間にも入りません")


# --------------------------------------------------------------------------- #
# Stage 2 の窓（計画 §5.1・§5.3・§5.5）
# --------------------------------------------------------------------------- #

#: 源モードの基準区間の上限（既定の最大 20 秒 = 481 フレーム = 22 + 17×27）。
REF_MAX_PX = 481
#: 続き（クリップ 1 本）: 243 フレーム = 72 潜在。新しい部分は 221 フレーム。
CONT_PX = 243
CONT_NEW_PX = CONT_PX - OVERLAP_PX
#: 続きの窓（潜在 [a, b)）
CONT_WINDOWS = {"new": (7, 72), "early": (10, 25), "late": (55, 70)}
#: 補正が全開になる区間（潜在 [25, 70)、画素 85〜237）。Stage 3 の N と C の比べ。
FULL_ON = (25, 70)


def source_window_px(n_frames: int) -> int:
    """素材の源モードの基準区間（既定＝全体）の画素フレーム数: 22 + 17k ≤ min(n, 481) の最大。"""
    n = min(int(n_frames), REF_MAX_PX)
    if n < OVERLAP_PX + ENC_CHUNK_PX:
        raise ValueError(f"素材が短すぎます（{n_frames} フレーム）")
    return OVERLAP_PX + ENC_CHUNK_PX * ((n - OVERLAP_PX) // ENC_CHUNK_PX)


def source_windows(n_lat: int) -> dict[str, tuple[int, int]]:
    """基準の潜在 L（= 5k + 7）個に対する 3 つの窓: 全体・局所（[L−22, L−7)）・頭（末尾の 7 個）。"""
    L = int(n_lat)
    if (L - K_FIXED) % ENC_CHUNK_LAT or L < 22:
        raise ValueError(f"L = {L} は 5k+7（k ≥ 3）ではありません")
    return {"all": (0, L), "local": (L - 22, L - K_FIXED), "head": (L - K_FIXED, L)}


def ratio_verdict(r: float | None) -> str:
    """比の判定（§2・§4.5）: 0.25 未満 = pass、0.25〜0.5 = hold、0.5 を超える = fail。"""
    if r is None or not math.isfinite(float(r)):
        return "n/a"
    r = float(r)
    if r < R_LO:
        return "pass"
    if r <= R_HI:
        return "hold"
    return "fail"


# --------------------------------------------------------------------------- #
# 環境・パス
# --------------------------------------------------------------------------- #

def ensure_ffmpeg_path() -> None:
    """``tools\\ffmpeg\\bin`` を PATH の先頭に置く（run.ps1 と同じ）。"""
    ff = str(FFBIN)
    parts = os.environ.get("PATH", "").split(os.pathsep)
    if not parts or os.path.normcase(parts[0]) != os.path.normcase(ff):
        os.environ["PATH"] = ff + os.pathsep + os.environ.get("PATH", "")


def models_dir() -> Path:
    import yaml  # noqa: PLC0415

    cfg = yaml.safe_load(CONFIG_YAML.read_text(encoding="utf-8")) or {}
    return (REPO / (((cfg.get("model") or {}).get("models_dir")) or "./models")).resolve()


def video_vae_path() -> str:
    """H3 の既定の映像 VAE（記述子 40-minimaxh3.json の ``categories.video_vae.default_file``）。"""
    man = json.loads(MANIFEST_H3.read_text(encoding="utf-8-sig"))
    rel = man["categories"]["video_vae"]["default_file"]
    p = models_dir() / rel
    if not p.is_file():
        raise SystemExit(f"映像 VAE が見つかりません: {p}")
    return str(p)


def sol_vae_path() -> str:
    """Sol-H3-VAE（スパイクの ``anchor_run.sol_vae_path_from_manifest``、adapter の規則）。"""
    from anchor_run import sol_vae_path_from_manifest  # noqa: PLC0415

    p = sol_vae_path_from_manifest()
    if not p or not Path(p).is_file():
        raise SystemExit(f"Sol-H3-VAE が見つかりません: {p!r}")
    return p


def rel(p: Path | str) -> str:
    """リポジトリのルートからの相対パス（記録用）。"""
    try:
        return str(Path(p).resolve().relative_to(REPO)).replace("\\", "/")
    except ValueError:
        return str(p)


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_default(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"JSON にできません: {type(o)}")


def log(tag: str, msg: str) -> None:
    print(f"[{tag}] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# ffprobe / 読み込み
# --------------------------------------------------------------------------- #

def probe_video(mp4: Path | str) -> dict:
    """映像ストリームの寸法・フレーム数（数え上げ）・fps と、色の印（color_space ほか 4 つ）。"""
    r = subprocess.run([str(FFPROBE), "-v", "error", "-select_streams", "v:0", "-count_frames",
                        "-show_entries",
                        "stream=width,height,nb_read_frames,r_frame_rate,pix_fmt,color_space,color_range,"
                        "color_primaries,color_transfer",
                        "-of", "json", str(mp4)], capture_output=True, text=True, check=True,
                       encoding="utf-8", errors="replace")
    s = json.loads(r.stdout)["streams"][0]
    num, den = (s.get("r_frame_rate") or "0/1").split("/")
    return {"width": int(s["width"]), "height": int(s["height"]), "frames": int(s.get("nb_read_frames") or 0),
            "fps": float(num) / float(den) if float(den) else None, "pix_fmt": s.get("pix_fmt"),
            "color_space": s.get("color_space", "unknown"), "color_range": s.get("color_range", "unknown"),
            "color_primaries": s.get("color_primaries", "unknown"),
            "color_transfer": s.get("color_transfer", "unknown")}


def ffmpeg_version() -> str:
    r = subprocess.run([str(FFMPEG), "-version"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return (r.stdout.splitlines() or [""])[0]


def read_709(mp4: Path | str, ranges: list[tuple[int, int]] | None = None) -> dict:
    """ffmpeg で BT.709・limited を明示して読む（スパイクの ``anchor_metrics.iter_frames``）。

    ``ranges``（画素 [a, b) の並び）の分だけを ``uint8 [n, H, W, 3]`` で持つ（全部は持たない）。None は全フレーム。
    戻り値: ``{"frames": {(a, b): array}, "width", "height", "frames_read"}``。"""
    import anchor_metrics as AM  # noqa: PLC0415

    info = AM.probe(Path(mp4))
    w, h = info["width"], info["height"]
    want = list(ranges) if ranges is not None else None
    keep: dict[tuple[int, int], list] = {r: [] for r in (want or [])}
    everything: list = []
    n = 0
    for i, rgb in enumerate(AM.iter_frames(Path(mp4), w, h)):
        n += 1
        if want is None:
            everything.append(rgb)
            continue
        for (a, b) in want:
            if a <= i < b:
                keep[(a, b)].append(rgb)
    out = {"width": w, "height": h, "frames_read": n}
    if want is None:
        out["frames"] = {(0, n): np.stack(everything) if everything else None}
    else:
        out["frames"] = {r: (np.stack(v) if v else None) for r, v in keep.items()}
        for (a, b), arr in out["frames"].items():
            got = 0 if arr is None else int(arr.shape[0])
            if got != b - a:
                raise RuntimeError(f"{mp4}: 画素 [{a}, {b}) を {got} フレームしか読めませんでした（全体 {n}）")
    return out


def iter_frames_matrix(mp4: Path | str, width: int, height: int, matrix: str):
    """ffmpeg で YUV の行列 ``matrix``（bt709 / bt601 など）と limited を明示して rgb24 で読む（Stage 0 の C）。

    スパイクの ``iter_frames`` とフィルタの形を揃え（bicubic・accurate_rnd・full_chroma_int）、行列だけを変える。"""
    cmd = [str(FFMPEG), "-v", "error", "-i", str(mp4), "-map", "0:v:0",
           "-vf", f"scale=in_color_matrix={matrix}:in_range=tv:out_range=pc:flags=bicubic+accurate_rnd+full_chroma_int",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    n = int(width) * int(height) * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=n * 2)
    try:
        while True:
            buf = proc.stdout.read(n)
            if not buf:
                break
            if len(buf) != n:
                raise RuntimeError(f"ffmpeg: 半端なフレーム（{len(buf)} / {n} バイト）")
            yield np.frombuffer(buf, dtype=np.uint8).reshape(int(height), int(width), 3)
    finally:
        proc.stdout.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        proc.wait()
        if proc.returncode not in (0, None):
            raise RuntimeError(f"ffmpeg が失敗しました（{proc.returncode}）: {err[-500:]}")


def read_production(path: Path | str, width: int, height: int, frames: int) -> np.ndarray:
    """本番の読み込み（``engine_h3.source_tail.read_source_tail``: PyAV の ``to_image()`` → ``cover_crop``）。"""
    from engine_h3.source_tail import read_source_tail  # noqa: PLC0415

    arr, _info = read_source_tail(str(path), int(width), int(height), int(frames))
    return arr


def cut_tail(src: Path | str, out: Path | str, frames: int) -> dict:
    """本番の ``services.video_io.cut_tail_mp4(src, out, frames, 24.0)``（PATH の先頭に tools の ffmpeg）。"""
    ensure_ffmpeg_path()
    from services.video_io import cut_tail_mp4  # noqa: PLC0415

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    return cut_tail_mp4(Path(src), out, int(frames), float(FPS))


def cut_window_crf12(src: Path | str, out: Path | str, frames: int) -> dict:
    """P2crf12: 本番の ``services.video_io.cut_window_mp4(src, out, 0.0, frames, 24.0)``（libx264 -crf 12）。

    ``frames`` が素材の全フレームのとき、``cut_tail_mp4`` と同じ範囲（先頭から全部）を CRF 12 で切る。"""
    ensure_ffmpeg_path()
    from services.video_io import cut_window_mp4  # noqa: PLC0415

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    return cut_window_mp4(Path(src), out, 0.0, int(frames), float(FPS))


# --------------------------------------------------------------------------- #
# 統計
# --------------------------------------------------------------------------- #

def stats(x) -> dict:
    """``[1, 24, T, h, w]`` → ``{"mu", "sigma", "sigma_spatial"}``（torch の 1 次元 [24]、float32）。

    μ・σ は本番の ``engine_h3.latent_anchor.channel_stats``、空間 σ はスパイクの ``anchor_core.spatial_sigma``。"""
    import anchor_core as AC  # noqa: PLC0415
    from engine_h3.latent_anchor import channel_stats  # noqa: PLC0415

    mu, sigma = channel_stats(x)
    return {"mu": mu, "sigma": sigma, "sigma_spatial": AC.spatial_sigma(x)}


def _fl(t) -> list[float]:
    return [float(v) for v in t.detach().reshape(-1).tolist()] if hasattr(t, "detach") else [float(v) for v in t]


def compare(st: dict, ref: dict) -> dict:
    """``st`` の統計を ``ref``（′、比べる相手）と比べる。Dμ・Dσ はスパイクの ``anchor_core.d_summary``。

    ほかに: 符号つきの平均 ln(σ/σ′)、|ln(σ/σ′)| > ln 1.2 のチャンネル数、いちばんずれたチャンネル（μ と σ）、空間 σ 版の Dσ。"""
    import anchor_core as AC  # noqa: PLC0415

    mu, s, sp = _fl(st["mu"]), _fl(st["sigma"]), _fl(st["sigma_spatial"])
    mu0, s0, sp0 = _fl(ref["mu"]), _fl(ref["sigma"]), _fl(ref["sigma_spatial"])
    d = AC.d_summary(mu, s, mu0, s0)
    lnr = [math.log(a / b) if a > 0 and b > 0 else float("nan") for a, b in zip(s, s0)]
    dmu = [abs(a - b) / c if c > 0 else float("nan") for a, b, c in zip(mu, mu0, s0)]
    finite_ln = [v for v in lnr if math.isfinite(v)]
    wmu = max(range(len(dmu)), key=lambda c: dmu[c] if math.isfinite(dmu[c]) else -1.0)
    wsg = max(range(len(lnr)), key=lambda c: abs(lnr[c]) if math.isfinite(lnr[c]) else -1.0)
    return {
        "D_mu": d["D_mu"], "D_sigma": d["D_sigma"],
        "signed_mean_ln_sigma": sum(finite_ln) / len(finite_ln) if finite_ln else None,
        "n_over_ln1p2": sum(1 for v in finite_ln if abs(v) > LN_CAP),
        "worst_mu_channel": int(wmu), "worst_mu_value": dmu[wmu],
        "worst_sigma_channel": int(wsg), "worst_sigma_ln": lnr[wsg],
        "D_sigma_spatial": AC.d_summary(mu, sp, mu0, sp0)["D_sigma"],
    }


def stats_json(st: dict) -> dict:
    return {k: _fl(v) for k, v in st.items()}


def stats_from_json(d: dict) -> dict:
    import torch  # noqa: PLC0415

    return {k: torch.tensor(d[k], dtype=torch.float32) for k in ("mu", "sigma", "sigma_spatial") if k in d}


def phase_sigma(x, t0: int) -> dict:
    """周期 5 の手がかり（報告だけ）: 窓の各潜在の σ（24 チャンネルの平均）を位相 (t0+i) mod 5 ごとに平均し、
    窓の平均で割った値（スパイクの ``anchor_metrics`` の集計と同じ考え方）。``anchor_core.per_frame_stats`` を使う。"""
    import anchor_core as AC  # noqa: PLC0415

    _mu, sig = AC.per_frame_stats(x)                      # [C, T]
    per_t = sig.mean(dim=0).tolist()
    base = sum(per_t) / len(per_t)
    out = {}
    for p in range(5):
        vals = [v for i, v in enumerate(per_t) if (int(t0) + i) % 5 == p]
        out[p] = (sum(vals) / len(vals) / base) if vals else None
    return {"per_phase_over_mean": out, "per_latent_sigma": per_t}


# --------------------------------------------------------------------------- #
# 画素の指標（スパイクの anchor_metrics.frame_metrics をそのまま使う）
# --------------------------------------------------------------------------- #

PIX_KEYS = ("y_mean", "y_std", "ok_a", "ok_b", "ok_chroma", "hsv_s", "sharp", "clip_hi", "clip_lo")


def pixel_rows(frames_u8) -> list[dict]:
    """``uint8 [n, H, W, 3]`` → フレームごとの指標（``anchor_metrics.luma`` / ``frame_metrics``）。"""
    import anchor_metrics as AM  # noqa: PLC0415

    rows = []
    for rgb in frames_u8:
        rgb = np.asarray(rgb)
        m = AM.frame_metrics(rgb, AM.luma(rgb))
        rows.append({k: float(m[k]) for k in PIX_KEYS})
    return rows


def pixel_mean(rows: list[dict], a: int = 0, b: int | None = None) -> dict:
    """フレーム [a, b) の平均。色相は ok_a・ok_b の平均から（角度の平均はしない）。"""
    sel = rows[a:b]
    if not sel:
        raise ValueError("空の窓")
    out = {k: float(np.nanmean([r[k] for r in sel])) for k in PIX_KEYS}
    out["hue_deg"] = math.degrees(math.atan2(out["ok_b"], out["ok_a"]))
    out["n_frames"] = len(sel)
    return out


def write_rows_csv(path: Path, rows: list[dict], offset: int = 0) -> None:
    import csv  # noqa: PLC0415

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", *PIX_KEYS])
        for i, r in enumerate(rows):
            w.writerow([offset + i, *[r[k] for k in PIX_KEYS]])


# --------------------------------------------------------------------------- #
# 機械的な壊れの検査（計画 §11.2: ジョブの失敗・フレーム数の違い・真っ黒・固まったフレーム）
# --------------------------------------------------------------------------- #

#: 真っ黒: Y の平均 < 3 かつ Y の 99 パーセンタイル < 12（0..255、limited → full に直した値）。
BLACK_Y_MEAN, BLACK_Y_P99 = 3.0, 12.0
#: 固まった: 前のフレームと Y が完全に同じ（平均 |ΔY| = 0）組が 24 組（1 秒）以上続く。
FROZEN_RUN = 24


def mechanical_check(mp4: Path | str, expect_frames: int) -> dict:
    """mp4 を BT.709 明示で読み、フレーム数・真っ黒のフレーム数・完全に同じフレームの最長の連続を返す。

    ``ok`` は、フレーム数が ``expect_frames`` と一致し、真っ黒が 0、連続が ``FROZEN_RUN`` 未満、NaN なし。
    見た目の判断（ちらつきなど）はしない（数字だけ）。"""
    import anchor_metrics as AM  # noqa: PLC0415

    info = AM.probe(Path(mp4))
    n = black = run = longest = 0
    nonfinite = 0
    prev = None
    y_means = []
    for rgb in AM.iter_frames(Path(mp4), info["width"], info["height"]):
        y = AM.luma(rgb)
        ym = float(y.mean())
        if not math.isfinite(ym):
            nonfinite += 1
        p99 = float(np.percentile(y, 99.0))
        if ym < BLACK_Y_MEAN and p99 < BLACK_Y_P99:
            black += 1
        if prev is not None:
            if float(np.abs(y - prev).mean()) == 0.0:
                run += 1
                longest = max(longest, run)
            else:
                run = 0
        prev = y
        y_means.append(ym)
        n += 1
    ok = (n == int(expect_frames)) and black == 0 and longest < FROZEN_RUN and nonfinite == 0
    return {"mp4": rel(mp4), "width": info["width"], "height": info["height"], "frames": n,
            "expect_frames": int(expect_frames), "black_frames": black, "max_identical_run": longest,
            "nonfinite_frames": nonfinite, "y_mean_min": min(y_means) if y_means else None,
            "y_mean_max": max(y_means) if y_means else None, "ok": bool(ok)}
