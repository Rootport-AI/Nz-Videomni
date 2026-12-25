"""LTX 2.3 chain: which key frames each denoise of ``run_chain`` is conditioned on.

``run_chain`` is driven through stage 1 and stage 2 with every model faked out;
the fake conditioning helpers return ``(kind, image, frame_idx, height)``, so
the list a denoise receives says which image it got, as a REPLACE or as a
guide, where, and at which resolution. LTX 2.5's twin is
``tests/test_ltx25_chain_keyframes.py``.

Runs in the ENGINE venv, like ``tests/test_chain_reference_engine.py``:

  .venv-engine\\Scripts\\python.exe -m pytest tests\\test_chain_keyframes_engine.py ^
      -p no:cacheprovider --noconftest --rootdir .
"""

from __future__ import annotations

import sys
import types

import pytest

torch = pytest.importorskip("torch")

from chain_math import a_frames_for_px, v_latent_frames  # noqa: E402
from engine.api_types import ImageConditioningInput  # noqa: E402
from test_chain_reference_engine import _LTX_STUBS, _LenientShape, _Stop  # noqa: E402

FPS = 24.0


class _PixelShape:
    def __init__(self, _batch, frames, _height, _width, _fps):
        self.frames = frames


class _VideoShape:
    @staticmethod
    def from_pixel_shape(shape, **_kw):
        return types.SimpleNamespace(to_torch_shape=lambda: (1, 2, v_latent_frames(shape.frames), 1, 1))


class _AudioShape:
    @staticmethod
    def from_video_pixel_shape(shape):
        return types.SimpleNamespace(to_torch_shape=lambda: (1, 2, a_frames_for_px(shape.frames, FPS), 1))


def _recorder(kind):
    return lambda *, images, height, **_kw: [(kind, im.path, im.frame_idx, height) for im in images]


def _drive(monkeypatch, clip_images, *, reverse=False):
    """``(stage 1, stage 2)``: the conditionings of every denoise, in call order.

    Three 121-frame clips, a 3-latent overlap, the standard stage-2 window: the
    clips start at frames 0 / 104 / 208 of the timeline, and the tiles hold
    latents 0-21 / 18-39 / 36-41."""
    stubs = {name: dict(attrs) for name, attrs in _LTX_STUBS.items()}
    stubs["ltx_core.types"].update(
        VideoPixelShape=_PixelShape, VideoLatentShape=_VideoShape, AudioLatentShape=_AudioShape,
    )
    stubs["ltx_core.model.upsampler"] = {"upsample_video": lambda latent, *_a: latent}
    stubs["ltx_core.text_encoders.gemma"] = {
        "encode_text": lambda _te, prompts: [(object(), object()) for _ in prompts]
    }
    stubs["ltx_pipelines.utils.args"] = {"ImageConditioningInput": ImageConditioningInput}
    stubs["ltx_pipelines.utils.helpers"].update(
        image_conditionings_by_replacing_latent=_recorder("replace"),
        image_conditionings_by_adding_guiding_latent=_recorder("guide"),
    )
    for name, attrs in stubs.items():
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)

    import engine.pipeline.chain_pipeline as cp

    for name in ("reset_peak_memory_stats", "synchronize", "empty_cache"):
        monkeypatch.setattr(torch.cuda, name, lambda *a, **k: None)
    monkeypatch.setattr(cp, "default_tiling_config", lambda **k: object())
    # The end source's latents: one 8-frame band, no audio.
    band = torch.zeros((1, 2, 1, 1, 1))
    monkeypatch.setattr(cp, "_encode_end_source", lambda **_kw: (band, band, None, 0, "no_audio"))

    calls: list[list] = []

    def fake_denoise(*, output_shape, video_conditionings, **_kw):
        calls.append(list(video_conditionings))
        if len(calls) == 3 + 3:   # the last tile
            raise _Stop()
        return (
            types.SimpleNamespace(latent=torch.zeros(_VideoShape.from_pixel_shape(output_shape).to_torch_shape())),
            types.SimpleNamespace(
                latent=torch.zeros(_AudioShape.from_video_pixel_shape(output_shape).to_torch_shape())
            ),
        )

    monkeypatch.setattr(cp, "_denoise_av_with_carry", fake_denoise)
    pipe = types.SimpleNamespace(
        pipeline=types.SimpleNamespace(
            device="cpu",
            model_ledger=types.SimpleNamespace(
                text_encoder=object, video_encoder=object, transformer=object, spatial_upsampler=object,
            ),
            pipeline_components=types.SimpleNamespace(video_latent_channels=2, video_scale_factors=(8, 32, 32)),
        ),
        _vae_spatial_tile_size=0,
        _vae_temporal_tile_size=0,
        _nag=types.SimpleNamespace(requested=False),
        _keep_text_conditioning_job=False,
        _set_nag_job=lambda _nag: None,
        _set_ic_job=lambda *_a: None,
    )
    clips = [
        cp.ChainClipSpec(
            prompt=f"clip{i}", num_frames=121,
            images=[ImageConditioningInput(path, idx, 0.8) for path, idx in images],
        )
        for i, images in enumerate(clip_images)
    ]
    with pytest.raises(_Stop):
        cp.run_chain(
            pipe, clips=clips, stage2_prompt="shared", width=384, height=256, frame_rate=FPS,
            num_steps=8, seed=1, overlap_frames=3, overlap_strength=0.5, output_path="x.mp4",
            end_source=cp.EndSourceSpec(path="end.mp4", context_frames=8) if reverse else None,
        )
    return calls[:3], calls[3:]


#: Clip 0's start frame; clip 1's first placeable frame and frame 33, which is
#: frame 137 of the timeline and so latent 18, the second tile's first; two on clip 2.
_IMAGES = [[("a", 0)], [("b", 17), ("c", 33)], [("d", 49), ("e", 113)]]


@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reverse"])
def test_every_clips_key_frames_reach_its_segment_and_its_tiles(monkeypatch, reverse):
    stage1, stage2 = _drive(monkeypatch, _IMAGES, reverse=reverse)
    # Stage 1: each clip's own, counted from its own head. In reverse the last
    # clip is generated first.
    assert (stage1[::-1] if reverse else stage1) == [
        [("replace", "a", 0, 128)],
        [("guide", "b", 17, 128), ("guide", "c", 33, 128)],
        [("guide", "d", 49, 128), ("guide", "e", 113, 128)],
    ]
    # Stage 2: counted from the tile's head. "c" goes to the first tile only.
    assert stage2 == [
        [("replace", "a", 0, 256), ("guide", "b", 121, 256), ("guide", "c", 137, 256)],
        [("guide", "d", 113, 256)],
        [("guide", "e", 33, 256)],
    ]


@pytest.mark.parametrize("images", [[], [("a", 0), ("b", 41)]], ids=["none", "clip_0_only"])
def test_a_chain_without_later_key_frames(monkeypatch, images):
    stage1, stage2 = _drive(monkeypatch, [images, [], []])
    half, full = (
        [("replace", "a", 0, height), ("guide", "b", 41, height)] if images else [] for height in (128, 256)
    )
    assert stage1 == [half, [], []]
    assert stage2 == [full, [], []]
