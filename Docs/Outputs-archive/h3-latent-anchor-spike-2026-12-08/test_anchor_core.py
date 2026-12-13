r"""``anchor_core`` の最小 CPU テスト（計画「検証」）。GPU もモデルも使わない。

    .venv-engine-h3\Scripts\python.exe -I Docs\Outputs-archive\h3-latent-anchor-spike-2026-12-08\test_anchor_core.py

検査項目: k=0 で恒等 / k=1 で統計一致 / 凍結部・音声不変 / ランプの定義 / クランプ計数 / clip 0 不変、
ほかに mode none（素通し）と凍結長の照合。pytest でも実行できる（関数名 test_*）が、venv に無くても単体で動く。
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import anchor_core as AC  # noqa: E402

C, T, H, W = 24, 72, 5, 4


def _video(seed: int, scale: float = 1.0, offset: float = 0.0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    base = torch.randn((1, C, T, H, W), generator=g, dtype=torch.float32)
    ch_scale = torch.linspace(0.5, 2.0, C).view(1, C, 1, 1, 1) * scale
    ch_off = torch.linspace(-1.0, 1.0, C).view(1, C, 1, 1, 1) + offset
    return base * ch_scale + ch_off


def _anchor():
    return AC.channel_stats(_video(0)[:, :, AC.ANCHOR_START:])


def test_k0_identity():
    v = _video(1, scale=1.3, offset=0.2)
    mu0, s0 = _anchor()
    for N in (0, 7, 14):
        out, rec = AC.apply_correction(v, 7, mu0, s0, k=0.0, N=N, clamp=None)
        assert torch.equal(out, v), f"k=0 で恒等でない（N={N}）"
        assert rec["isfinite_post"]


def test_k1_stats_match():
    v = _video(2, scale=1.4, offset=0.3)
    mu0, s0 = _anchor()
    out, _rec = AC.apply_correction(v, 7, mu0, s0, k=1.0, N=0, clamp=None)
    mu, s = AC.channel_stats(out[:, :, 7:])
    assert torch.allclose(mu, mu0, atol=1e-4), (mu - mu0).abs().max()
    assert torch.allclose(s, s0, rtol=1e-4, atol=1e-5), (s - s0).abs().max()


def test_frozen_unchanged_and_input_untouched():
    v = _video(3, scale=0.8, offset=-0.4)
    keep = v.clone()
    mu0, s0 = _anchor()
    out, _ = AC.apply_correction(v, 7, mu0, s0, k=1.0, N=7, clamp=(0.5, 2.0))
    assert torch.equal(out[:, :, :7], v[:, :, :7]), "凍結部が変わった"
    assert torch.equal(v, keep), "入力テンソルが変更された"
    assert not torch.equal(out[:, :, 7:], v[:, :, 7:])


def test_ramp_definition():
    w = AC.ramp_weights(65, 0.75, 0)
    assert w.shape == (65,) and torch.all(w == 0.75)
    w = AC.ramp_weights(65, 1.0, 7)
    want = [min(1.0, (t + 1) / 7) for t in range(65)]
    assert torch.allclose(w, torch.tensor(want)), w[:10]
    assert float(w[6]) == 1.0 and abs(float(w[0]) - 1 / 7) < 1e-7
    w = AC.ramp_weights(65, 0.5, 14)
    assert abs(float(w[13]) - 0.5) < 1e-7 and abs(float(w[0]) - 0.5 / 14) < 1e-7
    # ランプ補正で、新規領域の先頭フレームは重みが小さい分だけ元に近い
    v = _video(4, scale=1.5)
    mu0, s0 = _anchor()
    out, rec = AC.apply_correction(v, 7, mu0, s0, k=1.0, N=14, clamp=None)
    d_first = (out[:, :, 7] - v[:, :, 7]).abs().mean()
    d_late = (out[:, :, 40] - v[:, :, 40]).abs().mean()
    assert d_first < d_late
    assert len(rec["weights"]) == 65


def test_clamp_counting():
    mu0, s0 = _anchor()
    v = _video(5)
    # チャンネル 0..3 を大きく、4..5 を小さくして gain をクランプ外へ
    v[:, 0:4, 7:] *= 10.0
    v[:, 4:6, 7:] *= 0.1
    _out, rec = AC.apply_correction(v, 7, mu0, s0, k=1.0, N=0, clamp=(0.8, 1.25))
    assert rec["clamp_hits_lo"] == 4, rec["clamp_hits_lo"]
    assert rec["clamp_hits_hi"] == 2, rec["clamp_hits_hi"]
    assert all(0.8 <= g <= 1.25 for g in rec["gain"])
    assert min(rec["gain_raw"]) < 0.8 and max(rec["gain_raw"]) > 1.25
    _out, rec = AC.apply_correction(v, 7, mu0, s0, k=1.0, N=0, clamp=None)
    assert rec["clamp_hits_lo"] == 0 and rec["clamp_hits_hi"] == 0


class _FakePipe:
    """``_denoise`` の戻り値 (video, audio, prefetch_used) を返すだけの偽パイプライン。"""

    def __init__(self, videos):
        self.videos = videos
        self.n = 0

    def _denoise(self, req, *args, video_fix=None, **kwargs):
        v = self.videos[self.n]
        self.n += 1
        audio = torch.full((2, 32, 405), float(self.n))
        return v.clone(), audio, "on"


def _carry(prev):
    """チェーンの carry_fix と同じ形の video_fix（先頭 7 フレームが前クリップの末尾、値 0、残り 1）。"""
    clean = torch.zeros_like(prev)
    clean[:, :, :7] = prev[:, :, -7:]
    return (clean, [0.0] * 7 + [1.0] * (T - 7))


def _run_fake(mode, k=1.0, N=0, clamp=None, dump_dir=None):
    videos = [_video(10), _video(11, scale=1.3, offset=0.2), _video(12, scale=1.6, offset=0.4)]
    pipe = _FakePipe(videos)
    an = AC.DenoiseAnchor(pipe, mode=mode, k=k, N=N, clamp=clamp, dump_dir=dump_dir, log=lambda m: None)
    an.install()
    outs = []
    prev = None
    for i in range(3):
        vf = None if i == 0 else _carry(prev)
        if i:
            # チェーンの頭一致の前提：凍結部は前クリップの末尾と同じ値（偽パイプラインの戻り値も合わせる）
            pipe.videos[i][:, :, :7] = prev[:, :, -7:]
        v, a, pf = pipe._denoise("req", "h", "t", video_fix=vf, keep=True)
        outs.append((v, a, pf))
        prev = v
    an.uninstall()
    return videos, outs, an


def test_wrapper_clip0_unchanged_audio_unchanged_and_frozen():
    videos, outs, an = _run_fake("a", k=1.0, N=0)
    assert an.calls == 3
    assert torch.equal(outs[0][0], videos[0]), "clip 0 が変わった"
    for i, (v, a, pf) in enumerate(outs):
        assert torch.equal(a, torch.full((2, 32, 405), float(i + 1))), "音声が変わった"
        assert pf == "on"
    # clip ≥ 1 の凍結部は前クリップ（補正済み）の末尾とビット一致
    for i in (1, 2):
        assert torch.equal(outs[i][0][:, :, :7], outs[i - 1][0][:, :, -7:])
        assert an.records[i]["frozen"] == 7 and an.records[i]["frozen_bit_equal"]
    mu0, s0 = AC.channel_stats(videos[0][:, :, AC.ANCHOR_START:])
    mu, s = AC.channel_stats(outs[2][0][:, :, 7:])
    assert torch.allclose(mu, mu0, atol=1e-4) and torch.allclose(s, s0, rtol=1e-4, atol=1e-5)


def test_wrapper_mode_none_passthrough_and_dump():
    import tempfile

    with tempfile.TemporaryDirectory(prefix="anchor_test_") as tmp:
        d = Path(tmp)
        videos, outs, an = _run_fake("none", dump_dir=d)
        for i in range(3):
            assert torch.equal(outs[i][0], videos[i])
            assert (d / f"clip{i}_video.pt").is_file() and (d / f"clip{i}_audio.pt").is_file()
            assert torch.equal(torch.load(d / f"clip{i}_video.pt"), videos[i])
        assert "would_be" in an.records[1] and len(an.records[1]["would_be"]["gain_raw"]) == C


def test_frozen_from_video_fix():
    assert AC.frozen_from_video_fix(None) == 0
    assert AC.frozen_from_video_fix((None, [0.0] * 7 + [1.0] * 65)) == 7
    try:
        AC.frozen_from_video_fix((None, [0.0] * 7 + [0.5] + [1.0] * 64))
    except RuntimeError:
        pass
    else:
        raise AssertionError("想定外のマスクを通した")


def test_wrapper_refuses_unexpected_frozen():
    videos = [_video(10), _video(11)]
    pipe = _FakePipe(videos)
    an = AC.DenoiseAnchor(pipe, mode="a", k=1.0, N=0, log=lambda m: None)
    an.install()
    pipe._denoise("req", video_fix=None)
    try:
        pipe._denoise("req", video_fix=(None, [0.0] * 6 + [1.0] * 66))
    except RuntimeError:
        pass
    else:
        raise AssertionError("凍結長 6 を通した")


def test_d_summary():
    r = AC.d_summary([1.0, 2.0], [2.0, 2.0], [1.0, 1.0], [1.0, 2.0])
    assert abs(r["D_sigma"] - (abs(torch.log(torch.tensor(2.0)).item()) + 0.0) / 2) < 1e-9
    assert abs(r["D_mu"] - (0.0 + 0.5) / 2) < 1e-9


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
