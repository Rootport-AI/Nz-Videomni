r"""Latent anchor スパイク（2026-12-08）の中核：統計・補正関数・``_denoise`` ラッパー。

計画: ``humble-scribbling-cupcake-...md``（「補正の定義」「介入方法」）。本番コードは変更しない。

* 補正の原理は AdaIN 型のチャンネル統計合わせ（チャンネルごとの平均・標準偏差を基準へ寄せる）。
  comfy-h3md-director（AGPL）のコードは一切コピーしていない（原理のみ。実装はこのファイルで新規に書いた）。
* torch のみの純関数が中心。CPU でも GPU でも動く（``test_anchor_core.py`` は CPU で検査する）。

補正の定義（計画どおり）::

    統計   : fp32、次元 (0,2,3,4) のチャンネル別 μ/σ（母分散、correction=0）。新規領域全体で 1 回だけ計算。
    gain   = clamp(σ0/σ, lo, hi)          （clamp=None なら素通し）
    scale_t = 1 + w_t (gain - 1)
    shift_t = w_t (μ0 - μ·gain)
    x'     = x·scale_t + shift_t
    (a) N=0 : w_t = k（一様）
    (b) N>0 : w_t = k·min(1, (t+1)/N)   （t = 新規領域の先頭から数えた潜在フレーム番号 0, 1, ...）

アンカー（μ0, σ0）は clip 0 の潜在フレーム [7:72]（``ANCHOR_START`` 以降）。凍結部（先頭 7 フレーム）・
音声・clip 0 は変えない。参考として「フレームごとの空間 σ の中央値」版も計算する（報告のみ、補正には使わない）。
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path

import torch

#: アンカー領域の開始（clip 0 の潜在フレーム [7:72]）。後続クリップの凍結長（重なり 22 フレーム = 7 潜在）と同じ値。
ANCHOR_START = 7


# --------------------------------------------------------------------------- #
# 統計
# --------------------------------------------------------------------------- #

def channel_stats(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``[B, C, T, H, W]`` → チャンネル別 (μ, σ)（fp32、次元 (0,2,3,4)、母標準偏差）。"""
    if x.ndim != 5:
        raise ValueError(f"channel_stats: [B, C, T, H, W] を期待（{tuple(x.shape)}）")
    xf = x.detach().to(torch.float32)
    sigma, mu = torch.std_mean(xf, dim=(0, 2, 3, 4), correction=0)
    return mu, sigma


def spatial_sigma(x: torch.Tensor) -> torch.Tensor:
    """参考用の空間 σ：フレームごとの空間 σ（次元 (0,3,4)）の、フレーム方向の中央値（``quantile(0.5)``、補間あり）。

    全体 σ には時間方向の分散（腕の動きなど）が混ざるので、その混入を見るために並べて出す。補正には使わない。"""
    if x.ndim != 5:
        raise ValueError(f"spatial_sigma: [B, C, T, H, W] を期待（{tuple(x.shape)}）")
    per_frame = torch.std(x.detach().to(torch.float32), dim=(0, 3, 4), correction=0)   # [C, T]
    return torch.quantile(per_frame, 0.5, dim=1)


def per_frame_stats(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``[B, C, T, H, W]`` → 潜在フレームごとのチャンネル別 (μ, σ)、それぞれ ``[C, T]``（指標用）。"""
    sigma, mu = torch.std_mean(x.detach().to(torch.float32), dim=(0, 3, 4), correction=0)
    return mu, sigma


def ramp_weights(n_new: int, k: float, N: int) -> torch.Tensor:
    """新規領域の各潜在フレームの重み ``[n_new]``（fp32）。N=0 は一様 k、N>0 は ``k·min(1, (t+1)/N)``。"""
    if n_new < 0 or N < 0:
        raise ValueError(f"ramp_weights: n_new={n_new} N={N}")
    if N == 0:
        return torch.full((int(n_new),), float(k), dtype=torch.float32)
    t = torch.arange(int(n_new), dtype=torch.float32)
    return float(k) * torch.clamp((t + 1.0) / float(N), max=1.0)


def gains(mu: torch.Tensor, sigma: torch.Tensor, mu0: torch.Tensor, sigma0: torch.Tensor,
          clamp: tuple[float, float] | None) -> dict:
    """チャンネル別の gain（クランプ前後）とクランプ発動数。σ=0 のチャンネルは gain=1 とする（0 除算回避、記録する）。"""
    safe = sigma > 0
    raw = torch.where(safe, sigma0 / torch.where(safe, sigma, torch.ones_like(sigma)), torch.ones_like(sigma))
    if clamp is None:
        g = raw.clone()
        hits_lo = hits_hi = torch.zeros_like(raw, dtype=torch.bool)
    else:
        lo, hi = float(clamp[0]), float(clamp[1])
        if not (0 < lo <= hi):
            raise ValueError(f"clamp は 0 < lo <= hi で指定（{clamp}）")
        g = raw.clamp(lo, hi)
        hits_lo, hits_hi = raw < lo, raw > hi
    return {"gain_raw": raw, "gain": g, "clamp_hits_lo": int(hits_lo.sum()), "clamp_hits_hi": int(hits_hi.sum()),
            "zero_sigma_channels": int((~safe).sum())}


# --------------------------------------------------------------------------- #
# 補正
# --------------------------------------------------------------------------- #

def apply_correction(video: torch.Tensor, frozen: int, mu0: torch.Tensor, sigma0: torch.Tensor, *,
                     k: float, N: int, clamp: tuple[float, float] | None) -> tuple[torch.Tensor, dict]:
    """``video[:, :, frozen:]`` だけを補正した新しいテンソルと記録を返す（入力は変更しない）。

    凍結部 ``video[:, :, :frozen]`` はビット単位でそのまま（``clone`` の値）。統計は新規領域全体で 1 回だけ、
    fp32 で計算し、補正も fp32 で行ってから元の dtype に戻す。補正後に isfinite を検査し、失敗なら RuntimeError。"""
    if video.ndim != 5:
        raise ValueError(f"apply_correction: [B, C, T, H, W] を期待（{tuple(video.shape)}）")
    t_lat = int(video.shape[2])
    if not 0 <= frozen < t_lat:
        raise ValueError(f"apply_correction: frozen={frozen} / T={t_lat}")
    new = video[:, :, frozen:].to(torch.float32)
    n_new = int(new.shape[2])
    mu, sigma = channel_stats(new)
    sp = spatial_sigma(new)
    g = gains(mu, sigma, mu0.to(mu.device), sigma0.to(mu.device), clamp)
    gain = g["gain"]
    w = ramp_weights(n_new, k, N).to(mu.device)                                    # [T_new]
    # [C, T_new] の scale / shift
    scale = 1.0 + w[None, :] * (gain[:, None] - 1.0)
    shift = w[None, :] * (mu0.to(mu.device)[:, None] - (mu * gain)[:, None])
    corrected = new * scale[None, :, :, None, None] + shift[None, :, :, None, None]
    out = video.clone()
    out[:, :, frozen:] = corrected.to(video.dtype)
    finite = bool(torch.isfinite(out).all())
    if not finite:
        raise RuntimeError("anchor: 補正後の潜在に NaN／Inf が出ました")
    mu_post, sigma_post = channel_stats(out[:, :, frozen:])
    rec = {
        "frozen": int(frozen), "n_new": n_new, "k": float(k), "N": int(N),
        "clamp": None if clamp is None else [float(clamp[0]), float(clamp[1])],
        "mu": _l(mu), "sigma": _l(sigma), "sigma_spatial": _l(sp),
        "gain_raw": _l(g["gain_raw"]), "gain": _l(gain),
        "clamp_hits_lo": g["clamp_hits_lo"], "clamp_hits_hi": g["clamp_hits_hi"],
        "zero_sigma_channels": g["zero_sigma_channels"],
        # 重みが最大（= k）のときの shift（チャンネル別）
        "shift_at_k": _l(float(k) * (mu0.to(mu.device) - mu * gain)),
        "weights": _l(w),
        "mu_post": _l(mu_post), "sigma_post": _l(sigma_post),
        "isfinite_post": finite,
    }
    return out, rec


def would_be_record(video: torch.Tensor, frozen: int, mu0: torch.Tensor, sigma0: torch.Tensor,
                    sp0: torch.Tensor | None = None) -> dict:
    """mode none 用：補正はせず、新規領域の統計と「補正していたら」の gain（クランプなし）だけを記録する。"""
    new = video[:, :, frozen:].to(torch.float32)
    mu, sigma = channel_stats(new)
    sp = spatial_sigma(new)
    g = gains(mu, sigma, mu0.to(mu.device), sigma0.to(mu.device), None)
    rec = {"frozen": int(frozen), "n_new": int(new.shape[2]), "mu": _l(mu), "sigma": _l(sigma),
           "sigma_spatial": _l(sp), "gain_raw": _l(g["gain_raw"]), "isfinite": bool(torch.isfinite(video).all())}
    if sp0 is not None:
        rec["gain_spatial_raw"] = _l(sp0.to(sp.device) / sp)
    return rec


def frozen_from_video_fix(video_fix) -> int:
    """``video_fix`` のマスク値から凍結長を求める（None → 0）。先頭の 0.0 の連続数で、残りがすべて 1.0 であること。

    クリップ単位のマスク（1 潜在フレームに 1 値）だけを受け付ける（チェーンの ``carry_fix`` の形）。"""
    if video_fix is None:
        return 0
    per_v = list(video_fix[1])
    if any(isinstance(v, (list, tuple)) for v in per_v) or hasattr(per_v[0] if per_v else 0, "shape"):
        raise RuntimeError("anchor: video_fix のマスクがフレーム単位の値の並びではありません（想定外）")
    n = 0
    while n < len(per_v) and float(per_v[n]) == 0.0:
        n += 1
    if any(float(v) != 1.0 for v in per_v[n:]):
        raise RuntimeError(f"anchor: video_fix のマスクが「先頭 0・残り 1」の形ではありません: {per_v}")
    return n


def _l(t: torch.Tensor) -> list:
    return [float(v) for v in t.detach().to(torch.float32).cpu().reshape(-1).tolist()]


# --------------------------------------------------------------------------- #
# _denoise ラッパー（インスタンス単位）
# --------------------------------------------------------------------------- #

class DenoiseAnchor:
    """``pipe._denoise`` をインスタンス属性で包み、戻り値の ``video[:, :, frozen:]`` を補正する。

    * 呼び出し回数を数える（i 回目 = clip i）。clip 0 は ``video_fix`` が None（凍結長 0）であること、
      clip ≥ 1 は凍結長が ``expected_frozen``（= 7）であることを検査する（食い違えば RuntimeError で止める）。
    * clip 0：補正しない。アンカー統計を ``video[:, :, ANCHOR_START:]`` から fp32 で計算する。
    * clip ≥ 1：mode "a" / "b" なら補正済みの新しいテンソルを返す（凍結部はそのまま）。mode "none" は
      元のテンソルをそのまま返し、「補正していたら」の統計だけ記録する。
    * 音声と第 3 の戻り値（prefetch_used）は触らない。
    * ``dump_dir`` があれば、返すテンソル（= チェーンが使う値）を ``clip{i}_video.pt`` / ``clip{i}_audio.pt``
      （CPU fp32）として保存する。
    """

    def __init__(self, pipe, *, mode: str, k: float = 0.0, N: int = 0, clamp: tuple[float, float] | None = None,
                 dump_dir: Path | None = None, expected_frozen: int = ANCHOR_START,
                 log: Callable[[str], None] = print) -> None:
        if mode not in ("none", "a", "b"):
            raise ValueError(f"mode は none / a / b（{mode!r}）")
        if mode == "a" and N != 0:
            raise ValueError("mode a は N=0（一様補正）")
        if mode == "b" and N <= 0:
            raise ValueError("mode b は N>0（ランプ補正）")
        self.pipe = pipe
        self.mode, self.k, self.N, self.clamp = mode, float(k), int(N), clamp
        self.dump_dir = Path(dump_dir) if dump_dir is not None else None
        self.expected_frozen = int(expected_frozen)
        self.log = log
        self.calls = 0
        self.records: list[dict] = []
        self.anchor: dict | None = None
        self._mu0 = self._sigma0 = self._sp0 = None
        self._orig = None

    def install(self) -> None:
        if self._orig is not None:
            raise RuntimeError("anchor: すでに組み込み済み")
        self._orig = self.pipe._denoise       # 束縛メソッド
        self.pipe._denoise = self._wrapped    # インスタンス属性がクラスのメソッドより優先される

    def uninstall(self) -> None:
        if self._orig is not None:
            try:
                del self.pipe._denoise
            except AttributeError:
                pass
            self._orig = None

    def _wrapped(self, *args, **kwargs):
        i = self.calls
        self.calls += 1
        video, audio, prefetch_used = self._orig(*args, **kwargs)
        frozen = frozen_from_video_fix(kwargs.get("video_fix"))
        rec: dict = {"call": i, "shape": list(video.shape), "dtype": str(video.dtype), "frozen": frozen}
        if i == 0:
            if kwargs.get("video_fix") is not None or frozen != 0:
                raise RuntimeError(f"anchor: clip 0 に video_fix があります（凍結長 {frozen}）。想定外")
            t_lat = int(video.shape[2])
            if t_lat <= ANCHOR_START:
                raise RuntimeError(f"anchor: clip 0 の潜在フレーム数 {t_lat} がアンカー開始 {ANCHOR_START} 以下")
            region = video[:, :, ANCHOR_START:]
            self._mu0, self._sigma0 = channel_stats(region)
            self._sp0 = spatial_sigma(region)
            self.anchor = {"region": [ANCHOR_START, t_lat], "mu0": _l(self._mu0), "sigma0": _l(self._sigma0),
                           "sigma0_spatial": _l(self._sp0)}
            rec["anchor"] = self.anchor
            out = video
        else:
            if frozen != self.expected_frozen:
                raise RuntimeError(f"anchor: clip {i} の凍結長 {frozen} が想定 {self.expected_frozen} と違います")
            if self.mode == "none":
                rec["would_be"] = would_be_record(video, frozen, self._mu0, self._sigma0, self._sp0)
                out = video
            else:
                out, corr = apply_correction(video, frozen, self._mu0, self._sigma0,
                                             k=self.k, N=self.N, clamp=self.clamp)
                corr["gain_spatial_raw"] = _l(self._sp0.to(video.device)
                                              / spatial_sigma(video[:, :, frozen:]))
                rec["correction"] = corr
                # 凍結部が変わっていないこと（チェーンの頭一致検査の前提）
                rec["frozen_bit_equal"] = bool(torch.equal(out[:, :, :frozen], video[:, :, :frozen]))
                if not rec["frozen_bit_equal"]:
                    raise RuntimeError(f"anchor: clip {i} の凍結部が変わりました")
        if self.dump_dir is not None:
            self.dump_dir.mkdir(parents=True, exist_ok=True)
            torch.save(out.detach().to(torch.float32).cpu().contiguous(), self.dump_dir / f"clip{i}_video.pt")
            torch.save(audio.detach().to(torch.float32).cpu().contiguous(), self.dump_dir / f"clip{i}_audio.pt")
            rec["dumped"] = [f"clip{i}_video.pt", f"clip{i}_audio.pt"]
        self.records.append(rec)
        g = rec.get("correction") or rec.get("would_be") or {}
        if g:
            gr = g.get("gain_raw") or []
            self.log(f"anchor: clip {i} frozen={frozen} mode={self.mode} gain_raw[min,max]="
                     f"[{min(gr):.4f}, {max(gr):.4f}]" + (f" clamp_hits={g.get('clamp_hits_lo', 0)}+"
                                                         f"{g.get('clamp_hits_hi', 0)}" if 'gain' in g else ""))
        return out, audio, prefetch_used

    def summary(self) -> dict:
        return {"mode": self.mode, "k": self.k, "N": self.N,
                "clamp": None if self.clamp is None else list(self.clamp),
                "anchor_start": ANCHOR_START, "expected_frozen": self.expected_frozen,
                "calls": self.calls, "anchor": self.anchor, "clips": self.records}

    def write(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.summary(), ensure_ascii=False, indent=1), encoding="utf-8")


def d_summary(mu: list, sigma: list, mu0: list, sigma0: list) -> dict:
    """計画の要約指標：``Dσ = mean_c |log(σ_c/σ0_c)|``、``Dμ = mean_c |μ_c − μ0_c| / σ0_c``。"""
    ds = [abs(math.log(s / s0)) for s, s0 in zip(sigma, sigma0) if s > 0 and s0 > 0]
    dm = [abs(m - m0) / s0 for m, m0, s0 in zip(mu, mu0, sigma0) if s0 > 0]
    return {"D_sigma": sum(ds) / len(ds) if ds else None, "D_mu": sum(dm) / len(dm) if dm else None}
