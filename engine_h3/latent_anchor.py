r"""Latent anchor: the H3 chain's per-channel colour-creep correction (台帳 §1-308).

The spike (Docs/Outputs-archive/h3-latent-anchor-spike-2026-12-08/, ``anchor_core.py``)
measured it on the GPU; the owner fixed the production formula there (README
「設計の決定」「式の変更」). Pure functions on torch, CPU float32: the chain hands
over each clip's latents on the CPU (``engine_h3.chain_h3.run_chain_h3``). The
frame / latent bookkeeping is ``h3_chain_math`` (torch-free, shared with the app).
The principle is AdaIN-style channel statistics matching; no code of the
AGPL comfy-h3md-director is used.

The formula (mean-centred; ``formula_version`` 1)::

    h            : the fixed head's latents (``frozen``, the clips' overlap)
    mu, sigma    : clip i's own UNCORRECTED new latents [h:T'], per channel
                   (dims (0, 2, 3, 4), population std, float32)
    mu0, sigma0  : clip 0's anchor window, the same statistics (:func:`anchor_stats`)
    p = cap_contrast_pct / 100,   L = cap_color_pct / 100
    g     = clamp(sigma0 / sigma, 1 / (1 + p), 1 + p)     (sigma <= 0: g = 1)
    delta = clamp(mu0 - mu, -L * sigma0, +L * sigma0)
    w_j   = 1 if N == 0 else min(1, (j - h) / N)          (j >= h)
    x'    = mu + (x - mu) (1 + k w_j (g - 1)) + k w_j delta

``[0:h]`` (the fixed head, the previous clip's tail) is never touched; a row of
weight 0 is copied as it is. Strength 0 or both caps 0 is the identity: the
input itself comes back.
"""

from __future__ import annotations

import math

import torch

from h3_chain_math import H3_CHAIN_OVERLAP_LATENTS


def channel_stats(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``[B, C, T, H, W]`` -> per-channel ``(mu, sigma)``, float32, over dims (0, 2, 3, 4),
    population standard deviation (the spike's ``anchor_core.channel_stats``, unchanged)."""
    if x.ndim != 5:
        raise ValueError(f"channel_stats: expected [B, C, T, H, W] ({tuple(x.shape)})")
    xf = x.detach().to(torch.float32)
    sigma, mu = torch.std_mean(xf, dim=(0, 2, 3, 4), correction=0)
    return mu, sigma


def anchor_stats(video: torch.Tensor, first: int, last: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(mu0, sigma0)`` of clip 0's anchor window: latents ``[first, last]`` (inclusive)."""
    if video.ndim != 5:
        raise ValueError(f"anchor_stats: expected [B, C, T, H, W] ({tuple(video.shape)})")
    t_lat = int(video.shape[2])
    first, last = int(first), int(last)
    if not 0 <= first <= last < t_lat:
        raise ValueError(f"anchor_stats: window [{first}, {last}] outside the clip's {t_lat} latents")
    return channel_stats(video[:, :, first:last + 1])


def ramp_weights(n_new: int, ramp_latents: int) -> torch.Tensor:
    """The new latents' weights ``[n_new]`` (float32; index ``t = j - h``): all 1 for
    ``N = 0``, else ``min(1, t / N)`` (0 at the first new latent, 1 from ``t = N``)."""
    n_new, n = int(n_new), int(ramp_latents)
    if n_new < 0 or n < 0:
        raise ValueError(f"ramp_weights: n_new={n_new} N={n}")
    if n == 0:
        return torch.ones(n_new, dtype=torch.float32)
    t = torch.arange(n_new, dtype=torch.float32)
    return torch.clamp(t / float(n), max=1.0)


def as_floats(t: torch.Tensor) -> list[float]:
    """A tensor's values as a flat list of Python floats (the records' JSON form)."""
    return [float(v) for v in t.detach().to(torch.float32).cpu().reshape(-1).tolist()]


def _ratio_max(delta: torch.Tensor, sigma0: torch.Tensor) -> float | None:
    """``max_c |delta_c| / sigma0_c`` over the channels with ``sigma0 > 0`` (None if there is none)."""
    safe = sigma0 > 0
    if not bool(safe.any()):
        return None
    return float((delta[safe].abs() / sigma0[safe]).max())


def apply_latent_anchor(
    video: torch.Tensor, mu0: torch.Tensor, sigma0: torch.Tensor, *, strength: float, ramp_latents: int,
    cap_contrast_pct: int, cap_color_pct: int, frozen: int = H3_CHAIN_OVERLAP_LATENTS,
) -> tuple[torch.Tensor, dict]:
    """Clip i's latents ``[B, C, T', H, W]`` corrected toward ``(mu0, sigma0)``, and the record.

    Returns ``(out, record)``. ``out`` is a new tensor of ``video``'s dtype whose
    ``[:, :, :frozen]`` and weight-0 rows are ``video``'s bit for bit (computed in
    float32, cast back); the input is not changed. Strength 0 or both caps 0 is the
    identity: ``out`` IS ``video``. A non-finite result raises RuntimeError.

    ``record`` (JSON-safe; the statistics are those of the uncorrected new latents,
    also in the identity case): ``gain_raw_min`` / ``gain_raw_max`` (sigma0 / sigma
    before the cap) and ``gain_min`` / ``gain_max`` (after it); ``cap_hits_contrast``
    / ``cap_hits_color``, the channels the cap changed (None when that cap is 0 %);
    ``delta_ratio_raw_max`` (``max |mu0 - mu| / sigma0``) and ``delta_ratio_max``
    (``max |delta| / sigma0``), over the channels with ``sigma0 > 0``; and the
    per-channel ``mu``, ``sigma``, ``gain`` and ``delta`` (after the caps, before
    the strength and the ramp).
    """
    if video.ndim != 5:
        raise ValueError(f"apply_latent_anchor: expected [B, C, T, H, W] ({tuple(video.shape)})")
    t_lat, channels = int(video.shape[2]), int(video.shape[1])
    frozen = int(frozen)
    if not 0 <= frozen < t_lat:
        raise ValueError(f"apply_latent_anchor: frozen={frozen} / T={t_lat}")
    k = float(strength)
    if not (math.isfinite(k) and 0.0 <= k <= 1.0):
        raise ValueError(f"apply_latent_anchor: strength {strength!r} outside 0..1")
    if int(cap_contrast_pct) < 0 or int(cap_color_pct) < 0:
        raise ValueError(f"apply_latent_anchor: caps {cap_contrast_pct!r} / {cap_color_pct!r} below 0")
    mu0 = mu0.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    sigma0 = sigma0.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    if int(mu0.numel()) != channels or int(sigma0.numel()) != channels:
        raise ValueError(f"apply_latent_anchor: anchor of {mu0.numel()} / {sigma0.numel()} channels, "
                         f"latents of {channels}")
    p = int(cap_contrast_pct) / 100.0
    lim = int(cap_color_pct) / 100.0

    new = video[:, :, frozen:].detach().to(device="cpu", dtype=torch.float32)
    mu, sigma = channel_stats(new)
    safe = sigma > 0
    ones = torch.ones_like(sigma)
    gain_raw = torch.where(safe, sigma0 / torch.where(safe, sigma, ones), ones)
    lo, hi = 1.0 / (1.0 + p), 1.0 + p
    gain = gain_raw.clamp(lo, hi)
    delta_raw = mu0 - mu
    bound = lim * sigma0
    delta = torch.maximum(torch.minimum(delta_raw, bound), -bound)
    record = {
        "gain_raw_min": float(gain_raw.min()), "gain_raw_max": float(gain_raw.max()),
        "gain_min": float(gain.min()), "gain_max": float(gain.max()),
        "cap_hits_contrast": None if int(cap_contrast_pct) == 0 else int(((gain_raw < lo) | (gain_raw > hi)).sum()),
        "cap_hits_color": None if int(cap_color_pct) == 0 else int((delta_raw.abs() > bound).sum()),
        "delta_ratio_raw_max": _ratio_max(delta_raw, sigma0),
        "delta_ratio_max": _ratio_max(delta, sigma0),
        "mu": as_floats(mu), "sigma": as_floats(sigma), "gain": as_floats(gain), "delta": as_floats(delta),
    }
    if k == 0.0 or (int(cap_contrast_pct) == 0 and int(cap_color_pct) == 0):
        return video, record

    kw = k * ramp_weights(t_lat - frozen, ramp_latents)          # [T' - frozen]
    # The weights only grow: the weight-0 rows (the ramp's first) are a prefix, kept as they are.
    skip = int((kw == 0).sum())
    kw = kw[skip:]
    scale = 1.0 + kw[None, :] * (gain[:, None] - 1.0)             # [C, T_active]
    shift = kw[None, :] * delta[:, None]                          # [C, T_active]
    m = mu[None, :, None, None, None]
    corrected = new[:, :, skip:] - m
    corrected.mul_(scale[None, :, :, None, None]).add_(m).add_(shift[None, :, :, None, None])
    out = video.detach().clone()
    out[:, :, frozen + skip:] = corrected.to(device=out.device, dtype=out.dtype)
    del new, corrected
    if not bool(torch.isfinite(out).all()):
        raise RuntimeError("latent anchor: the corrected latents are not finite (NaN / Inf)")
    return out, record
