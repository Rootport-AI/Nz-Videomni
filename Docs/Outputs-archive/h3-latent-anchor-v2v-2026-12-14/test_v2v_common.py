r"""``v2v_common`` の小さな CPU の試験（計画 §8.2）: J の番号・窓・塊の計算・画素フレームの対応・統計の部品。

    .venv-engine-h3\Scripts\python.exe -I -B Docs\Outputs-archive\h3-latent-anchor-v2v-2026-12-14\test_v2v_common.py

GPU もモデルも使わない。pytest でも動く（関数名 test_*）が、venv に無くても単体で動く。
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import math  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2v_common as VC  # noqa: E402

import torch  # noqa: E402

from engine_h3.constants import latent_frames  # noqa: E402


def _rand(seed: int, t: int = 20, c: int = 24, h: int = 4, w: int = 3) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    base = torch.randn((1, c, t, h, w), generator=g, dtype=torch.float32)
    return base * torch.linspace(0.5, 2.0, c).view(1, c, 1, 1, 1) + torch.linspace(-1, 1, c).view(1, c, 1, 1, 1)


# --------------------------------------------------------------------------- #
# Stage 1 の幾何（§2・§4.3）
# --------------------------------------------------------------------------- #

def test_constants():
    assert (VC.OVERLAP_PX, VC.K_FIXED) == (22, 7)
    assert (VC.CLIP_LAT, VC.NEW_LAT, VC.CONCAT_LAT, VC.TOTAL_PX) == (72, 65, 397, 1348)
    assert latent_frames(VC.CLIP_PX) == VC.CLIP_LAT
    assert latent_frames(VC.TOTAL_PX) == VC.CONCAT_LAT


def test_j_numbering():
    assert VC.j_of(0, 0) == 0 and VC.j_of(0, 72) == 72
    assert VC.j_of(1, 7) == 72 and VC.j_of(1, 72) == 137
    assert VC.j_of(5, 7) == 332 and VC.j_of(5, 72) == 397
    for n in range(2, 7):     # 計画の Clip n の新しい部分 = J[72+65(n−2), 72+65(n−1))
        assert VC.new_part_j(n) == (VC.j_of(n - 1, 7), VC.j_of(n - 1, 72))
    assert VC.new_part_j(6) == (332, 397)
    try:
        VC.j_of(2, 3)
    except ValueError:
        pass
    else:
        raise AssertionError("clip ≥ 1 の固定の頭は J に無い")


def test_windows_j_and_pixels():
    want = {"A_ref": ((0, 72), (0, 243)), "A_blk": ((5, 70), (17, 238)), "A_b0": ((0, 5), (0, 17)),
            "B6": ((332, 397), (1127, 1348)), "H7": ((65, 72), (221, 243))}
    for name, (j, px) in want.items():
        assert VC.j_window(name) == j, name
        assert VC.pixel_span(*j) == px, (name, VC.pixel_span(*j))
    # 窓の長さが 5 の倍数（位相がそろう）: A_blk・B6
    for name in ("A_blk", "B6"):
        a, b = VC.j_window(name)
        assert (b - a) % 5 == 0


def test_segments_and_chunks():
    assert VC.encode_chunks(243) == 15 and VC.encoded_latents(243) == 72
    assert VC.encode_chunks(226) == 14 and VC.encoded_latents(226) == 67
    total = sum(VC.encode_chunks(b - a) for a, b in VC.SEGMENTS_PX.values())
    assert total == 29
    assert VC.segment_latent_start("head") == 0
    assert VC.segment_latent_start("tail") == 330
    # 末尾の区間は J の最後まで（67 個 = J[330:397)）
    assert VC.segment_latent_start("tail") + VC.encoded_latents(226) == VC.CONCAT_LAT
    for n in range(1, 29):
        f = 17 * n + 5
        assert VC.encoded_latents(f) == latent_frames(f), f


def test_locate_j():
    assert VC.locate_j(*VC.j_window("A_ref")) == ("head", 0, 72)
    assert VC.locate_j(*VC.j_window("A_blk")) == ("head", 5, 70)
    assert VC.locate_j(*VC.j_window("H7")) == ("head", 65, 72)
    assert VC.locate_j(*VC.j_window("B6")) == ("tail", 2, 67)
    try:
        VC.locate_j(100, 120)
    except ValueError:
        pass
    else:
        raise AssertionError("J[100:120) はどちらの区間にも無い")


def test_pixel_frames_match_research_notes():
    # 調査ノート §19.2 の表
    table = {0: 0, 1: 1, 4: 13, 5: 17, 6: 18, 7: 22, 10: 34, 12: 39}
    for t, f in table.items():
        assert VC.pixel_span(t, t + 1)[0] == f
    # 潜在 t の画素フレーム数: 'a' は 1、'b' は 4
    for t in range(0, 40):
        a, b = VC.pixel_span(t, t + 1)
        assert b - a == (1 if t % 5 == 0 else 4)


# --------------------------------------------------------------------------- #
# Stage 2 の幾何（§5.1・§5.3・§5.5）
# --------------------------------------------------------------------------- #

def test_source_window():
    assert VC.source_window_px(362) == 362 and VC.encoded_latents(362) == 107
    assert VC.source_window_px(241) == 226 and VC.encoded_latents(226) == 67
    assert VC.source_window_px(570) == 481 and VC.encoded_latents(481) == 142
    for L_px in (362, 226, 481):
        L = VC.encoded_latents(L_px)
        assert (L - 7) % 5 == 0
        w = VC.source_windows(L)
        assert w["all"] == (0, L) and w["head"] == (L - 7, L)
        pa, pb = VC.pixel_span(*w["local"])
        # 局所: 画素で末尾から 73〜23 フレーム目（§5.3 の 1）
        assert (L_px - pa, L_px - pb + 1) == (73, 23), (L_px, pa, pb)
        ha, hb = VC.pixel_span(*w["head"])
        assert (ha, hb) == (L_px - 22, L_px)


def test_cont_windows():
    assert VC.CONT_PX == 243 and VC.CONT_NEW_PX == 221
    assert VC.pixel_span(*VC.CONT_WINDOWS["new"]) == (22, 243)
    assert VC.pixel_span(*VC.CONT_WINDOWS["early"]) == (34, 85)     # 画素 34〜84
    assert VC.pixel_span(*VC.CONT_WINDOWS["late"]) == (187, 238)    # 画素 187〜237
    assert VC.pixel_span(*VC.FULL_ON) == (85, 238)                  # 画素 85〜237


def test_anchor_geometry_one_clip():
    s = VC.HCM.resolve_latent_anchor_defaults([VC.CONT_PX])
    assert s["strength"] == 1.0 and s["ramp_end_frame"] == 70
    assert (s["cap_contrast_pct"], s["cap_color_pct"]) == (20, 100)
    assert VC.HCM.latent_anchor_geometry(s).ramp_latents == 14


def test_ratio_verdict_edges():
    assert VC.ratio_verdict(0.0) == "pass"
    assert VC.ratio_verdict(0.2499) == "pass"
    assert VC.ratio_verdict(0.25) == "hold"
    assert VC.ratio_verdict(0.5) == "hold"
    assert VC.ratio_verdict(0.5001) == "fail"
    assert VC.ratio_verdict(None) == "n/a"
    assert VC.ratio_verdict(float("nan")) == "n/a"


# --------------------------------------------------------------------------- #
# 統計の部品
# --------------------------------------------------------------------------- #

def test_stats_equal_production_and_spike():
    import anchor_core as AC

    from engine_h3.latent_anchor import channel_stats

    x = _rand(1)
    st = VC.stats(x)
    mu, sg = channel_stats(x)
    mu2, sg2 = AC.channel_stats(x)
    assert torch.equal(st["mu"], mu) and torch.equal(st["sigma"], sg)
    assert torch.equal(mu, mu2) and torch.equal(sg, sg2)


def test_compare_identity_and_shift():
    x = _rand(2)
    st = VC.stats(x)
    c = VC.compare(st, st)
    assert c["D_mu"] == 0.0 and c["D_sigma"] == 0.0 and c["n_over_ln1p2"] == 0
    y = x.clone()
    y[:, 3] = y[:, 3] * 1.5          # チャンネル 3 の σ を 1.5 倍（ln 1.5 > ln 1.2）
    y[:, 7] = y[:, 7] + 2.0          # チャンネル 7 の μ を動かす
    c = VC.compare(VC.stats(y), st)
    assert c["n_over_ln1p2"] == 1 and c["worst_sigma_channel"] == 3
    assert abs(c["worst_sigma_ln"] - math.log(1.5)) < 1e-5
    assert c["worst_mu_channel"] == 7
    assert c["signed_mean_ln_sigma"] > 0
    # Dμ は ′（ref）の σ で割る: d_summary と同じ
    import anchor_core as AC
    d = AC.d_summary(VC._fl(VC.stats(y)["mu"]), VC._fl(VC.stats(y)["sigma"]), VC._fl(st["mu"]), VC._fl(st["sigma"]))
    assert abs(d["D_mu"] - c["D_mu"]) < 1e-12 and abs(d["D_sigma"] - c["D_sigma"]) < 1e-12


def test_stats_json_roundtrip():
    st = VC.stats(_rand(3))
    back = VC.stats_from_json(VC.stats_json(st))
    for k in ("mu", "sigma", "sigma_spatial"):
        assert torch.equal(back[k], st[k].to(torch.float32)), k


def test_phase_sigma_flat():
    x = torch.ones((1, 24, 15, 4, 3)) * torch.arange(4 * 3, dtype=torch.float32).view(1, 1, 1, 4, 3)
    ph = VC.phase_sigma(x, 5)["per_phase_over_mean"]
    assert all(abs(v - 1.0) < 1e-6 for v in ph.values())


def test_concat_like_production():
    import measure

    clips = []
    prev = None
    for i in range(6):
        c = torch.randn((1, 2, 72, 2, 2))
        if prev is not None:
            c[:, :, :7] = prev[:, :, -7:]
        clips.append(c)
        prev = c
    cat = measure.concat(clips)
    assert cat.shape[2] == 397
    for name in VC.WINDOWS_A:
        clip, a, b = VC.WINDOWS_A[name]
        ja, jb = VC.j_window(name)
        assert torch.equal(cat[:, :, ja:jb], clips[clip][:, :, a:b]), name


def test_pixel_mean_hue():
    rows = [{k: 1.0 for k in VC.PIX_KEYS} for _ in range(4)]
    for r in rows:
        r["ok_a"], r["ok_b"] = 0.0, 0.02
    m = VC.pixel_mean(rows)
    assert abs(m["hue_deg"] - 90.0) < 1e-9 and m["n_frames"] == 4


def _run() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f()
            print(f"PASS {n}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {n}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_run())
