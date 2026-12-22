"""engine_h3.latent_anchor: the H3 chain's colour-creep correction (台帳 §1-308).

Runs in ``.venv-engine-h3`` through the engine-venv runner::

    .venv-engine-h3/Scripts/python.exe scripts/run_h3_pytest.py tests/test_h3_latent_anchor.py

CPU only, no model. (1) The equivalence with the spike's formula, computed here
without the engine's code (``_spike_channel_stats``, ``_spike_correction``; source:
Docs/Outputs-archive/h3-latent-anchor-spike-2026-12-08/anchor_core.py in the
Nz-Videomni-Research repository): the anchor statistics bit for bit, the correction
to 1e-5 without the caps and with the spike's gain clamp (1/1.2, 1.2) = contrast
20 %; (2) the identity cases and what the caps mean; (3) the ramp (0 at latent 7,
1 at latent 7 + N, the spike README's Z14 weight table); (4) the fixed head bit for
bit, sigma = 0, NaN, bf16. In the app venv (no torch) the whole file is skipped.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from engine_h3 import latent_anchor as LA  # noqa: E402
from h3_chain_math import h3_latent_of_frame, latent_anchor_geometry  # noqa: E402

C, T, H, W = 24, 72, 4, 6


def _spike_channel_stats(x):
    """Per-channel ``(mu, sigma)``: float32, dims (0, 2, 3, 4), population standard deviation."""
    sigma, mu = torch.std_mean(x.to(torch.float32), dim=(0, 2, 3, 4), correction=0)
    return mu, sigma


def _spike_correction(video, frozen, mu0, sigma0, *, k, clamp):
    """The spike's uniform correction (N = 0): ``x' = x * scale + shift``, not centred on the
    mean as the engine's is. ``clamp`` bounds the gain (None = unbounded); every sigma > 0."""
    new = video[:, :, frozen:].to(torch.float32)
    mu, sigma = _spike_channel_stats(new)
    lo, hi = (0.0, float("inf")) if clamp is None else clamp
    raw = sigma0 / sigma
    gain = raw.clamp(lo, hi)
    scale = 1.0 + k * (gain - 1.0)
    shift = k * (mu0 - mu * gain)
    out = video.clone()
    out[:, :, frozen:] = new * scale.view(1, -1, 1, 1, 1) + shift.view(1, -1, 1, 1, 1)
    return out, {"mu": mu.tolist(), "sigma": sigma.tolist(), "gain": gain.tolist(),
                 "clamp_hits_lo": int((raw < lo).sum()), "clamp_hits_hi": int((raw > hi).sum())}


def _pair():
    """Two seed-0 randn clips (1, 24, 72, 4, 6), each channel scaled and shifted: clip 1's
    gain sigma0/sigma runs from about 1.43 (channel 0) to 0.71 (channel 23), inside the
    100 % contrast cap ([0.5, 2]) but past 20 % ([1/1.2, 1.2]); its |mu0 - mu| / sigma0
    stays at about 1 or less, inside the 200 % colour cap."""
    g = torch.Generator().manual_seed(0)
    a = torch.randn((1, C, T, H, W), generator=g)
    b = torch.randn((1, C, T, H, W), generator=g)
    c = torch.arange(C, dtype=torch.float32).view(1, C, 1, 1, 1)
    scale0 = 0.8 + 0.02 * c
    clip0 = a * scale0 + (0.05 * c - 0.5)
    clip1 = b * (scale0 * (0.7 + 0.7 * c / (C - 1))) + (0.3 - 0.03 * c)
    return clip0, clip1


def _apply(video, mu0, sigma0, *, k=1.0, n=0, contrast=20, color=100):
    return LA.apply_latent_anchor(video, mu0, sigma0, strength=k, ramp_latents=n,
                                  cap_contrast_pct=contrast, cap_color_pct=color)


# --------------------------------------------------------------------------- #
# the equivalence with the spike (Docs/MINIMAX_H3_DESIGN.md §6.13「式」)
# --------------------------------------------------------------------------- #

def test_anchor_stats_is_the_spikes_channel_stats():
    clip0, _clip1 = _pair()
    mu0, sigma0 = LA.anchor_stats(clip0, 7, 71)
    ref_mu, ref_sigma = _spike_channel_stats(clip0[:, :, 7:])
    assert torch.equal(mu0, ref_mu) and torch.equal(sigma0, ref_sigma)
    assert mu0.dtype == torch.float32 and tuple(mu0.shape) == (C,)
    # channel_stats itself is the spike's operation.
    mu, sigma = LA.channel_stats(clip0)
    ref_mu, ref_sigma = _spike_channel_stats(clip0)
    assert torch.equal(mu, ref_mu) and torch.equal(sigma, ref_sigma)


@pytest.mark.parametrize("k", [0.5, 1.0])
def test_uncapped_correction_is_the_spikes(k):
    """N = 0 and caps 100 / 200 (nothing hits them) = the spike's clamp=None."""
    clip0, clip1 = _pair()
    mu0, sigma0 = LA.anchor_stats(clip0, 7, 71)
    out, rec = _apply(clip1, mu0, sigma0, k=k, n=0, contrast=100, color=200)
    ref, ref_rec = _spike_correction(clip1, 7, mu0, sigma0, k=k, clamp=None)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5), (out - ref).abs().max()
    assert torch.equal(out[:, :, :7], ref[:, :, :7]) and torch.equal(out[:, :, :7], clip1[:, :, :7])
    assert rec["cap_hits_contrast"] == 0 and rec["cap_hits_color"] == 0
    assert torch.allclose(torch.tensor(rec["gain"]), torch.tensor(ref_rec["gain"]), atol=1e-6, rtol=1e-6)
    assert torch.allclose(torch.tensor(rec["mu"]), torch.tensor(ref_rec["mu"]))
    assert torch.allclose(torch.tensor(rec["sigma"]), torch.tensor(ref_rec["sigma"]))


@pytest.mark.parametrize("k", [0.5, 1.0])
def test_contrast_cap_20_is_the_spikes_clamp(k):
    """The spike's gain clamp (1/1.2, 1.2) = contrast 20 %; colour 200 % hits nothing."""
    clip0, clip1 = _pair()
    mu0, sigma0 = LA.anchor_stats(clip0, 7, 71)
    out, rec = _apply(clip1, mu0, sigma0, k=k, n=0, contrast=20, color=200)
    ref, ref_rec = _spike_correction(clip1, 7, mu0, sigma0, k=k, clamp=(1 / 1.2, 1.2))
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5), (out - ref).abs().max()
    assert torch.equal(out[:, :, :7], ref[:, :, :7])
    assert rec["cap_hits_color"] == 0
    hits = ref_rec["clamp_hits_lo"] + ref_rec["clamp_hits_hi"]
    assert rec["cap_hits_contrast"] == hits and hits > 0     # the cap is exercised
    assert rec["gain"] == pytest.approx(ref_rec["gain"], abs=1e-6)


# --------------------------------------------------------------------------- #
# identity and the caps
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("k, contrast, color", [(0.0, 20, 100), (0.0, 0, 0), (1.0, 0, 0), (0.5, 0, 0)])
def test_identity_returns_the_input_itself(k, contrast, color):
    clip0, clip1 = _pair()
    mu0, sigma0 = LA.anchor_stats(clip0, 0, 71)
    out, rec = _apply(clip1, mu0, sigma0, k=k, n=14, contrast=contrast, color=color)
    assert out is clip1
    # The record is still the clip's statistics (the same keys in every case).
    assert len(rec["mu"]) == len(rec["sigma"]) == len(rec["gain"]) == len(rec["delta"]) == C
    if contrast == 0 and color == 0:
        assert rec["cap_hits_contrast"] is None and rec["cap_hits_color"] is None
        assert rec["gain"] == [1.0] * C and rec["delta"] == [0.0] * C
    else:
        assert isinstance(rec["cap_hits_contrast"], int) and isinstance(rec["cap_hits_color"], int)


def test_full_strength_without_caps_reaches_the_anchor():
    clip0, clip1 = _pair()
    mu0, sigma0 = LA.anchor_stats(clip0, 0, 71)
    out, rec = _apply(clip1, mu0, sigma0, k=1.0, n=0, contrast=100, color=200)
    mu, sigma = LA.channel_stats(out[:, :, 7:])
    assert torch.allclose(mu, mu0, atol=1e-5) and torch.allclose(sigma, sigma0, rtol=1e-5, atol=1e-6)
    assert rec["cap_hits_contrast"] == 0 and rec["cap_hits_color"] == 0


def test_contrast_cap_zero_moves_only_the_mean():
    """Contrast 0 %: g = 1 (sigma unchanged); colour 200 %: the mean reaches mu0."""
    clip0, clip1 = _pair()
    mu0, sigma0 = LA.anchor_stats(clip0, 0, 71)
    out, rec = _apply(clip1, mu0, sigma0, k=1.0, n=0, contrast=0, color=200)
    assert rec["gain"] == [1.0] * C and rec["cap_hits_contrast"] is None and rec["cap_hits_color"] == 0
    mu_in, sigma_in = LA.channel_stats(clip1[:, :, 7:])
    mu, sigma = LA.channel_stats(out[:, :, 7:])
    assert torch.allclose(sigma, sigma_in, rtol=1e-5) and torch.allclose(mu, mu0, atol=1e-5)


def test_color_cap_zero_moves_only_the_spread():
    """Colour 0 %: delta = 0 (the mean stays the clip's own); contrast 100 %: sigma reaches sigma0."""
    clip0, clip1 = _pair()
    mu0, sigma0 = LA.anchor_stats(clip0, 0, 71)
    out, rec = _apply(clip1, mu0, sigma0, k=1.0, n=0, contrast=100, color=0)
    assert rec["delta"] == [0.0] * C and rec["cap_hits_color"] is None and rec["delta_ratio_max"] == 0.0
    mu_in, _sigma_in = LA.channel_stats(clip1[:, :, 7:])
    mu, sigma = LA.channel_stats(out[:, :, 7:])
    assert torch.allclose(mu, mu_in, atol=1e-5) and torch.allclose(sigma, sigma0, rtol=1e-5, atol=1e-6)


def test_caps_bound_the_target_before_the_strength():
    """gain in [1/(1+p), 1+p], |delta| <= L sigma0; the hits are the channels the caps changed."""
    clip0, clip1 = _pair()
    mu0, sigma0 = LA.anchor_stats(clip0, 0, 71)
    clip1 = clip1.clone()
    clip1[:, 0:3, 7:] *= 4.0                 # sigma too large: gain below 1/(1+p)
    clip1[:, 3:5, 7:] *= 0.2                 # too small: above 1+p
    clip1[:, 5:9, 7:] += 10.0                # the mean far off: |mu0 - mu| > L sigma0
    for k in (0.3, 1.0):
        _out, rec = _apply(clip1, mu0, sigma0, k=k, n=0, contrast=20, color=50)
        assert all(1 / 1.2 - 1e-6 <= g <= 1.2 + 1e-6 for g in rec["gain"])
        assert rec["gain_raw_min"] < 1 / 1.2 and rec["gain_raw_max"] > 1.2
        assert (rec["gain_min"], rec["gain_max"]) == pytest.approx((1 / 1.2, 1.2), abs=1e-6)
        assert all(abs(d) <= 0.5 * s + 1e-6 for d, s in zip(rec["delta"], sigma0.tolist()))
        assert rec["delta_ratio_max"] == pytest.approx(0.5, abs=1e-6) and rec["delta_ratio_raw_max"] > 5
        # The caps act on the target, so the counts do not depend on the strength.
        gain_raw = (sigma0 / LA.channel_stats(clip1[:, :, 7:])[1])
        want = int(((gain_raw < 1 / 1.2) | (gain_raw > 1.2)).sum())
        assert rec["cap_hits_contrast"] == want and want >= 5
        assert rec["cap_hits_color"] >= 4
    json.dumps(rec, allow_nan=False)        # JSON-safe as it is


# --------------------------------------------------------------------------- #
# the ramp
# --------------------------------------------------------------------------- #

#: The spike README's Z14 weight table (「重みの表」): t = j - 7, Clip 2's 1-based frames, the weight in %.
Z14 = [
    (0, 23, 26, 0), (1, 27, 30, 7), (2, 31, 34, 14), (3, 35, 35, 21), (4, 36, 39, 29), (5, 40, 43, 36),
    (6, 44, 47, 43), (7, 48, 51, 50), (8, 52, 52, 57), (9, 53, 56, 64), (10, 57, 60, 71), (11, 61, 64, 79),
    (12, 65, 68, 86), (13, 69, 69, 93), (14, 70, 73, 100),
]


def test_ramp_weights_from_zero_to_one():
    assert torch.equal(LA.ramp_weights(65, 0), torch.ones(65))
    w = LA.ramp_weights(65, 14)
    assert w.dtype == torch.float32 and tuple(w.shape) == (65,)
    assert float(w[0]) == 0.0 and float(w[14]) == 1.0 and bool((w[14:] == 1.0).all())
    assert float(w[13]) == pytest.approx(13 / 14)
    assert torch.allclose(w, torch.tensor([min(1.0, t / 14) for t in range(65)]))
    for n in (1, 2, 7, 57):
        w = LA.ramp_weights(65, n)
        assert float(w[0]) == 0.0 and float(w[n]) == 1.0 and (n == 1 or float(w[n - 1]) < 1.0)


def test_ramp_is_the_readme_z14_table():
    """The default ramp end 70 -> N = 14; latent 21 (frames 70-73) is the first at 100 %."""
    settings = {"ramp_end_frame": 70, "anchor_start_frame": 1, "anchor_end_frame": 243}
    n = latent_anchor_geometry(settings).ramp_latents
    assert n == 14
    w = LA.ramp_weights(65, n)
    for t, first, last, pct in Z14:
        assert {h3_latent_of_frame(f - 1) for f in range(first, last + 1)} == {7 + t}
        assert round(100 * float(w[t])) == pct, (t, float(w[t]))
    assert float(w[13]) < 1.0 and float(w[14]) == 1.0


def test_ramp_first_new_latent_is_untouched_and_full_rows_are_the_uniform_ones():
    clip0, clip1 = _pair()
    mu0, sigma0 = LA.anchor_stats(clip0, 0, 71)
    ramped, _ = _apply(clip1, mu0, sigma0, k=1.0, n=14)
    uniform, _ = _apply(clip1, mu0, sigma0, k=1.0, n=0)
    assert torch.equal(ramped[:, :, :8], clip1[:, :, :8])          # [0:7] and the weight-0 latent 7
    assert not torch.equal(ramped[:, :, 8], clip1[:, :, 8])
    assert torch.equal(ramped[:, :, 21:], uniform[:, :, 21:])       # weight 1 from latent 7 + N
    d = [float((ramped[:, :, j] - clip1[:, :, j]).abs().mean()) for j in range(7, 22)]
    assert d == sorted(d)                                          # the change grows with the weight


# --------------------------------------------------------------------------- #
# the fixed head, sigma = 0, NaN, bf16
# --------------------------------------------------------------------------- #

def test_fixed_head_bit_for_bit_and_input_untouched():
    clip0, clip1 = _pair()
    keep = clip1.clone()
    mu0, sigma0 = LA.anchor_stats(clip0, 0, 71)
    out, _ = _apply(clip1, mu0, sigma0, k=0.7, n=5, contrast=30, color=150)
    assert out is not clip1 and out.dtype == clip1.dtype and out.shape == clip1.shape
    assert torch.equal(out[:, :, :7], clip1[:, :, :7])
    assert torch.equal(clip1, keep)
    assert not torch.equal(out[:, :, 7:], clip1[:, :, 7:])


def test_zero_sigma_channel_has_gain_one():
    clip0, clip1 = _pair()
    clip1 = clip1.clone()
    clip1[:, 4, 7:] = 0.25                                         # this clip's channel 4 is flat
    clip0 = clip0.clone()
    clip0[:, 9] = -1.0                                             # the anchor's channel 9 is flat
    mu0, sigma0 = LA.anchor_stats(clip0, 0, 71)
    assert float(sigma0[9]) == 0.0
    out, rec = _apply(clip1, mu0, sigma0, k=1.0, n=0, contrast=50, color=100)
    assert rec["sigma"][4] == 0.0 and rec["gain"][4] == 1.0
    assert rec["delta"][9] == 0.0                                  # the colour cap is L * sigma0 = 0
    assert bool(torch.isfinite(out).all())
    assert torch.allclose(out[:, 4, 7:], torch.full_like(out[:, 4, 7:], 0.25 + rec["delta"][4]), atol=1e-6)
    # The ratio leaves the channel without a spread out (JSON-safe).
    assert rec["delta_ratio_raw_max"] is not None
    json.dumps(rec, allow_nan=False)


def test_non_finite_result_raises():
    clip0, clip1 = _pair()
    mu0, sigma0 = LA.anchor_stats(clip0, 0, 71)
    bad = clip1.clone()
    bad[0, 2, 30, 1, 1] = float("nan")
    with pytest.raises(RuntimeError, match="not finite"):
        _apply(bad, mu0, sigma0)
    nan_anchor = mu0.clone()
    nan_anchor[3] = float("nan")
    with pytest.raises(RuntimeError, match="not finite"):
        _apply(clip1, nan_anchor, sigma0)


def test_bf16_is_computed_in_fp32_and_cast_back():
    clip0, clip1 = _pair()
    mu0, sigma0 = LA.anchor_stats(clip0, 0, 71)
    low = clip1.to(torch.bfloat16)
    out, _ = _apply(low, mu0, sigma0, k=1.0, n=14)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out[:, :, :8], low[:, :, :8])               # the head and the weight-0 row, bit for bit
    ref, _ = _apply(low.to(torch.float32), mu0, sigma0, k=1.0, n=14)
    assert torch.equal(out, ref.to(torch.bfloat16))


def test_refusals():
    clip0, clip1 = _pair()
    mu0, sigma0 = LA.anchor_stats(clip0, 0, 71)
    with pytest.raises(ValueError, match="window"):
        LA.anchor_stats(clip0, 0, 72)
    with pytest.raises(ValueError, match="window"):
        LA.anchor_stats(clip0, 10, 9)
    with pytest.raises(ValueError, match="strength"):
        _apply(clip1, mu0, sigma0, k=1.5)
    with pytest.raises(ValueError, match="channels"):
        _apply(clip1, mu0[:8], sigma0[:8])
    with pytest.raises(ValueError, match=r"\[B, C, T, H, W\]"):
        LA.channel_stats(clip1[0])
