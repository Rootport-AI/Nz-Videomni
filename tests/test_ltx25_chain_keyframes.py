"""LTX 2.5 chain: which key frames each denoise of ``run_chain`` is conditioned on.

LTX 2.3's twin is ``tests/test_chain_keyframes_engine.py`` (same chain, same
expected positions). ``run_chain`` is driven through stage 1 and stage 2 with
the pipeline's blocks faked out; the fake conditioning helpers return
``(kind, image, frame_idx, height, crf)``, and the band items in front of them
are kept as their class names.

Run with ``scripts/run_ltx25_pytest.py`` (``.venv-engine-ltx25``).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("ltx_core")

import torch  # noqa: E402
from ltx_core.types import SpatioTemporalScaleFactors  # noqa: E402

from chain_math import a_frames_for_px, v_latent_frames  # noqa: E402
from engine25 import chain25  # noqa: E402
from engine25.chain25 import ChainClipSpec, ChainSpec, EndSourceSpec  # noqa: E402
from engine25.ltxcore_compat import ImageConditioningInput, VideoLatentShape, VideoPixelShape  # noqa: E402

FPS = 24.0
BAND = "VideoConditionByMask"
CLEAR = "ClearKeyframesMask"


class _Stop(Exception):
    """Halts run_chain once the last stage-2 tile has been asked for."""


def _recorder(kind):
    return lambda *, images, height, **_kw: [(kind, im.path, im.frame_idx, height, im.crf) for im in images]


class _ImageConditioner:
    """One call = one build of the video encoder; the CRF is the checkpoint's."""

    def __init__(self):
        self.builds = 0

    def resolve_crf(self, images):
        return [im._replace(crf=29) for im in images]

    def __call__(self, fn):
        self.builds += 1
        return fn(object())


def _drive(monkeypatch, tmp_path, clip_images, *, reverse=False):
    """``(stage 1, stage 2, video encoder builds)``: every denoise's video
    conditionings, in call order.

    Three 121-frame clips, a 3-latent overlap, the standard stage-2 window: the
    clips start at frames 0 / 104 / 208 of the timeline, and the tiles hold
    latents 0-21 / 18-39 / 36-41."""
    monkeypatch.setattr(chain25, "ensure_tiling_config", lambda *_a, **_k: None)
    monkeypatch.setattr(chain25, "tiling_scale_factors_for_vae", lambda *_a, **_k: None)
    monkeypatch.setattr(chain25, "image_conditionings_by_replacing_latent", _recorder("replace"))
    monkeypatch.setattr(chain25, "image_conditionings_by_adding_guiding_latent", _recorder("guide"))
    monkeypatch.setattr(chain25, "_load_audio_stereo", lambda *_a: None)
    monkeypatch.setattr(
        chain25, "_encode_chain_prompts",
        lambda _enc, prompts, _shared: ([(object(), object()) for _ in prompts], (object(), object())),
    )
    calls: list[list] = []

    class _Stage:
        video_scale_factors = SpatioTemporalScaleFactors(time=8, height=32, width=32)

        def set_loras(self, _loras):
            pass

        def begin_job(self):
            pass

        def announce(self, *_a, **_k):
            pass

        def __call__(self, *, width, height, frames, fps, video, **_kw):
            calls.append([c if isinstance(c, tuple) else type(c).__name__ for c in video.conditionings])
            if len(calls) == 3 + 3:   # the last tile
                raise _Stop()
            shape = VideoPixelShape(1, frames, height, width, fps)
            latent = VideoLatentShape.from_pixel_shape(shape, scale_factors=self.video_scale_factors)
            return (
                SimpleNamespace(latent=torch.zeros(latent.to_torch_shape(), dtype=chain25.DTYPE)),
                SimpleNamespace(latent=torch.zeros((1, 8, a_frames_for_px(frames, fps), 16), dtype=chain25.DTYPE)),
            )

    def upsampler(latent):
        return latent.repeat_interleave(2, dim=3).repeat_interleave(2, dim=4)

    def end_latents(_encoder, **_kw):
        return tuple(torch.zeros((1, 128, 1, side, side)) for side in (1, 2))

    monkeypatch.setattr(chain25, "_encode_end_source_video", end_latents)
    image_conditioner = _ImageConditioner()
    pipeline = SimpleNamespace(
        pipeline=SimpleNamespace(
            video_decoder=SimpleNamespace(checkpoint_path="vae", diffvae_optimization=None),
            image_conditioner=image_conditioner,
            upsampler=upsampler,
        ),
        stage=_Stage(),
        device=torch.device("cpu"),
        dtype=chain25.DTYPE,
        vram=SimpleNamespace(phases={}, reset=lambda: None, record=lambda *_a: None),
        prompt_encoder=SimpleNamespace(progress=None),
    )
    spec = ChainSpec(
        prompt="shared",
        clips=[
            ChainClipSpec(
                prompt=f"clip{i}", num_frames=121,
                images=[ImageConditioningInput(path, idx, 0.8, None) for path, idx in images],
            )
            for i, images in enumerate(clip_images)
        ],
        width=64, height=64, frame_rate=FPS, seed=1, overlap_frames=3, overlap_strength=0.5,
        output_path=str(tmp_path / "x.mp4"),
    )
    with pytest.raises(_Stop):
        chain25.run_chain(
            pipeline, spec, end_source=EndSourceSpec(path="end.mp4", context_frames=8) if reverse else None,
        )
    return calls[:3], calls[3:], image_conditioner.builds


#: Clip 0's start frame; clip 1's first placeable frame and frame 33, which is
#: frame 137 of the timeline and so latent 18, the second tile's first; two on clip 2.
_IMAGES = [[("a", 0)], [("b", 17), ("c", 33)], [("d", 49), ("e", 113)]]


@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reverse"])
def test_every_clips_key_frames_reach_its_segment_and_its_tiles(monkeypatch, tmp_path, reverse):
    stage1, stage2, builds = _drive(monkeypatch, tmp_path, _IMAGES, reverse=reverse)
    assert builds == 1
    # Stage 1: each clip's own, counted from its own head, after the band items.
    # In reverse the last clip is generated first, and every band is a tail.
    bands = [[BAND]] * 3 if reverse else [[], [CLEAR, BAND], [CLEAR, BAND]]
    assert (stage1[::-1] if reverse else stage1) == [
        bands[0] + [("replace", "a", 0, 32, 29)],
        bands[1] + [("guide", "b", 17, 32, 29), ("guide", "c", 33, 32, 29)],
        bands[2] + [("guide", "d", 49, 32, 29), ("guide", "e", 113, 32, 29)],
    ]
    # Stage 2: counted from the tile's head. "c" goes to the first tile only.
    keyframes = [[c for c in conds if isinstance(c, tuple)] for conds in stage2]
    assert keyframes == [
        [("replace", "a", 0, 64, 29), ("guide", "b", 121, 64, 29), ("guide", "c", 137, 64, 29)],
        [("guide", "d", 113, 64, 29)],
        [("guide", "e", 33, 64, 29)],
    ]


@pytest.mark.parametrize(
    "clip_images, segments, tiles",
    [
        ([[], [], []], [[], [], []], [[], [], []]),
        (
            [[("a", 0), ("b", 41)], [], []],
            [[("replace", "a", 0), ("guide", "b", 41)], [], []],
            [[("replace", "a", 0), ("guide", "b", 41)], [], []],
        ),
        # "c" is frame 153 of the timeline, latent 20: inside the overlap of the first two tiles.
        (
            [[], [("b", 17), ("c", 49)], []],
            [[], [("guide", "b", 17), ("guide", "c", 49)], []],
            [[("guide", "b", 121), ("guide", "c", 153)], [("guide", "c", 9)], []],
        ),
    ],
    ids=["none", "clip_0_only", "clip_1_only"],
)
def test_key_frames_on_one_clip_at_most(monkeypatch, tmp_path, clip_images, segments, tiles):
    stage1, stage2, builds = _drive(monkeypatch, tmp_path, clip_images)
    assert builds == (1 if any(clip_images) else 0)
    bands = [[], [CLEAR, BAND], [CLEAR, BAND]]   # both stages: a carried head from the second on
    for calls, expected, height in ((stage1, segments, 32), (stage2, tiles, 64)):
        assert calls == [band + [(*item, height, 29) for item in items] for band, items in zip(bands, expected)]
