"""engine_h3.worker: the ``generate_chain`` op (台帳 §1-106, Docs/MINIMAX_H3_DESIGN.md 裁定 84).

Runs in ``.venv-engine-h3`` through the engine-venv runner::

    .venv-engine-h3/Scripts/python.exe scripts/run_h3_pytest.py tests/test_h3_worker_chain.py

CPU only, no model: the parsing, the shared settings, the ignored keys, the
progress line's chain fields and the ``done`` payload's keys (a pipeline whose
three stages are stubbed). The single job's goldens stay in tests/test_h3_engine.py.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from engine_h3 import worker  # noqa: E402
from engine_h3.chain_h3 import H3ChainClipSpec  # noqa: E402
from engine_h3.pipeline_h3 import H3LoraInput  # noqa: E402

CLIPS = [{"prompt": "a", "num_frames": 124}, {"prompt": "a b", "num_frames": 39}]
BASE = {"op": "generate_chain", "prompt": "a", "seed": 5, "width": 640, "height": 384, "frame_rate": 24,
        "output_path": "o.mp4", "clips": CLIPS}

#: The chain block's keys, in order (h3_chain_math.H3ChainLayout.to_dict(), then the run's).
GOLDEN_CHAIN_KEYS = [
    "total_px", "segment_seam_junctions", "tile_seam_junctions", "all_junctions", "n_tiles",
    "overlap_frames", "overlap_strength", "clip_frames", "clip_latent_frames", "clip_audio_latents",
    "overlap_latents", "seam_start_frames", "seam_new_frames", "audio_overlap_latents",
    "total_latent_frames", "total_audio_latents", "audio_latents_expected", "audio_latent_excess",
    "audio_place_error_latents", "audio_head_shift_latents", "audio_drift_flags",
    "seeds", "clips", "h3",
]
GOLDEN_CHAIN_CLIP_KEYS = ["prompt_sha256", "seconds", "latents_sha256", "head_equals_prev_tail"]


def test_chain_fields():
    assert worker._CHAIN_FIELDS == (
        worker._GENERATE_FIELDS - {"num_frames", "images", "source_audio", "references", "outpaint", "inpaint"}
    ) | {"clips", "source", "retake", "latent_anchor", "overlap_frames"}
    assert "nag" in worker._CHAIN_FIELDS   # the VSF negative prompt, read as the single job reads it (台帳 §1-127)
    assert worker._CHAIN_CLIP_FIELDS == frozenset({"prompt", "num_frames", "images", "references", "source_audio"})
    assert worker._SOURCE_FIELDS == frozenset({"path", "context_frames"})
    assert worker._RETAKE_FIELDS == frozenset({"path", "audio_strength"})
    assert "prompt" in worker._CHAIN_FIELDS and "loras" in worker._CHAIN_FIELDS
    # The latent anchor (台帳 §1-308) is a chain's only: a single job does not read it.
    assert "latent_anchor" not in worker._GENERATE_FIELDS
    assert worker._LATENT_ANCHOR_FIELDS == frozenset({
        "strength", "ramp_end_frame", "anchor_start_frame", "anchor_end_frame", "cap_contrast_pct", "cap_color_pct",
    })
    from h3_chain_math import LATENT_ANCHOR_FIELDS

    assert worker._LATENT_ANCHOR_FIELDS == frozenset(LATENT_ANCHOR_FIELDS)


def test_chain_clips_images_are_each_clips_own():
    from engine_h3.pipeline_h3 import H3ImageInput

    clips, ignored = worker._chain_clips({"clips": [
        {"prompt": "x", "num_frames": 56,
         "images": [{"path": "a.png", "frame_idx": 0}, {"path": "b.png", "frame_idx": 55, "strength": 1.0}]},
        {"prompt": "y", "num_frames": 39, "images": None},
    ]})
    assert clips[0].images == (H3ImageInput("a.png", 0), H3ImageInput("b.png", 55))
    assert clips[1].images == ()
    assert ignored == ["images[].strength"]


@pytest.mark.parametrize("bad", [
    {"prompt": "x", "num_frames": 56, "images": {"path": "a.png"}},
    {"prompt": "x", "num_frames": 56, "images": [{"frame_idx": 0}]},
])
def test_chain_clips_malformed_images_are_refused(bad):
    with pytest.raises(ValueError, match="images"):
        worker._chain_clips({"clips": [bad]})


def test_chain_source():
    from engine_h3.chain_h3 import H3ChainSource

    assert worker._chain_source({}) == (None, [])
    assert worker._chain_source({"source": None}) == (None, [])
    source, ignored = worker._chain_source({"source": {"path": "t.mp4", "context_frames": 22, "video_id": "v"}})
    assert source == H3ChainSource("t.mp4", 22) and ignored == ["video_id"]


@pytest.mark.parametrize("bad", [
    "t.mp4", ["t.mp4"], {"context_frames": 22}, {"path": "", "context_frames": 22},
    {"path": 3, "context_frames": 22}, {"path": "t.mp4"}, {"path": "t.mp4", "context_frames": "22"},
    {"path": "t.mp4", "context_frames": 22.0}, {"path": "t.mp4", "context_frames": True},
])
def test_chain_source_malformed_is_refused(bad):
    with pytest.raises(ValueError, match="source"):
        worker._chain_source({"source": bad})


def test_chain_retake():
    from engine_h3.chain_h3 import H3ChainRetake

    assert worker._chain_retake({}) == (None, [])
    assert worker._chain_retake({"retake": None}) == (None, [])
    retake, ignored = worker._chain_retake({"retake": {"path": "w.mp4", "audio_strength": 1, "head_px": 22,
                                                       "video_id": "v"}})
    assert retake == H3ChainRetake("w.mp4", 1.0) and isinstance(retake.audio_strength, float)
    assert ignored == ["head_px", "video_id"]
    # The range is the chain's: the worker only checks the shape.
    assert worker._chain_retake({"retake": {"path": "w.mp4", "audio_strength": 1.5}})[0].audio_strength == 1.5


@pytest.mark.parametrize("bad", [
    "w.mp4", ["w.mp4"], {"audio_strength": 0.5}, {"path": "", "audio_strength": 0.5},
    {"path": "  ", "audio_strength": 0.5}, {"path": 3, "audio_strength": 0.5}, {"path": "w.mp4"},
    {"path": "w.mp4", "audio_strength": "0.5"}, {"path": "w.mp4", "audio_strength": True},
    {"path": "w.mp4", "audio_strength": None},
])
def test_chain_retake_malformed_is_refused(bad):
    with pytest.raises(ValueError, match="retake"):
        worker._chain_retake({"retake": bad})


def test_chain_clips_valid_and_inner_keys_ignored():
    clips, ignored = worker._chain_clips({"clips": [{"prompt": "x", "num_frames": 124, "seed": 3, "image": "i"},
                                                    {"prompt": "y", "num_frames": 39}]})
    assert clips == [H3ChainClipSpec("x", 124), H3ChainClipSpec("y", 39)]
    assert ignored == ["image", "seed"]


def test_chain_clips_references_are_each_clips_own():
    from engine_h3.pipeline_h3 import H3ReferenceInput

    clips, ignored = worker._chain_clips({"clips": [
        {"prompt": "x", "num_frames": 124,
         "references": [{"kind": "picture", "path": "p.png", "slot": 1, "id": "u1"},
                        {"kind": "audio", "path": "a.wav", "slot": 2, "max_sec": 3}]},
        {"prompt": "y", "num_frames": 39, "references": None},
        {"prompt": "z", "num_frames": 39, "references": []},
    ]})
    assert clips[0].references == (H3ReferenceInput("picture", "p.png", 1), H3ReferenceInput("audio", "a.wav", 2, 3.0))
    assert clips[1].references == () and clips[2].references == ()
    assert ignored == ["references[].id"]


@pytest.mark.parametrize("bad", [
    {"prompt": "x", "num_frames": 124, "references": {"kind": "picture"}},
    {"prompt": "x", "num_frames": 124, "references": [{"kind": "picture", "slot": 1}]},
    {"prompt": "x", "num_frames": 124, "references": [{"kind": "picture", "path": "p.png", "slot": "1"}]},
    {"prompt": "x", "num_frames": 124, "references": [{"kind": "video", "path": "v.mp4", "slot": 1, "max_sec": True}]},
    {"prompt": "x", "num_frames": 124, "references": [{"kind": "video", "path": "v.mp4", "slot": 1, "max_sec": "3"}]},
    {"prompt": "x", "num_frames": 124,
     "references": [{"kind": "audio", "path": "a.wav", "slot": 1, "max_sec": float("nan")}]},
])
def test_chain_clips_malformed_references_are_refused(bad):
    with pytest.raises(ValueError, match="references"):
        worker._chain_clips({"clips": [bad]})


@pytest.mark.parametrize("bad", [
    None, "clips", {"prompt": "x"},
    ["x"],
    [{"num_frames": 124}],
    [{"prompt": 3, "num_frames": 124}],
    [{"prompt": "x"}],
    [{"prompt": "x", "num_frames": "124"}],
    [{"prompt": "x", "num_frames": 124.0}],
    [{"prompt": "x", "num_frames": True}],
])
def test_chain_clips_malformed_is_refused(bad):
    with pytest.raises(ValueError, match="clips"):
        worker._chain_clips({"clips": bad} if bad is not None else {})


def test_emit_progress_chain_fields_only_when_given(monkeypatch):
    lines = []
    monkeypatch.setattr(worker, "_emit", lambda event, **f: lines.append({"event": event, **f}))
    worker._emit_progress("encode", 1, 3)
    worker._emit_progress("stage1_denoise", 2, 20, outer_index=1, outer_total=3)
    assert lines[0] == {"event": "progress", "stage": "encode", "index": 1, "total": 3}
    assert lines[1] == {"event": "progress", "stage": "stage1_denoise", "index": 2, "total": 20,
                        "outer_index": 1, "outer_total": 3}


def _capture(monkeypatch, result=None):
    seen, logs, events = [], [], []

    def run(pipe, spec, progress, log):
        seen.append((spec, progress))
        return dict(result or {"attention_used": "x", "h3": {}})

    monkeypatch.setattr(worker, "_PIPE", object())
    monkeypatch.setattr(worker, "_ATTENTION", ("sdpa", False))
    monkeypatch.setattr(worker, "_log", logs.append)
    monkeypatch.setattr(worker, "_emit", lambda event, **f: events.append({"event": event, **f}))
    monkeypatch.setattr("engine_h3.chain_h3.run_chain_h3", run)
    return seen, logs, events


def test_do_generate_chain_builds_the_spec(monkeypatch):
    seen, logs, events = _capture(monkeypatch)
    msg = {**BASE, "num_inference_steps": 8, "shift_video": 10, "shift_audio": 2.5, "keep_resident": True,
           "block_swap_prefetch": False, "vram16_mode": True, "loras": [{"path": "t.safetensors", "strength": 0.8}]}
    worker._do_generate_chain(msg)
    spec, progress = seen[0]
    base = spec.base
    assert spec.seed == 5 and spec.clips == (H3ChainClipSpec("a", 124), H3ChainClipSpec("a b", 39))
    assert (base.width, base.height, base.frame_rate, base.output_path) == (640, 384, 24.0, "o.mp4")
    assert (base.num_inference_steps, base.shift_video, base.shift_audio) == (8, 10.0, 2.5)
    assert (base.keep_resident, base.block_swap_prefetch, base.vram16_mode) == (True, False, True)
    assert base.loras == (H3LoraInput("t.safetensors", 0.8),)
    assert base.images == () and base.source_audio is None and base.references == ()
    assert base.attention_backend == "sdpa"
    assert progress is worker._emit_progress
    assert events == [{"event": "done", "attention_used": "sdpa", "h3": {}}]
    assert not any("ignored keys" in line for line in logs)


def test_do_generate_chain_defaults_and_ignored_keys(monkeypatch):
    seen, logs, _events = _capture(monkeypatch)
    msg = {**BASE, "num_frames": 124, "images": [{"path": "a.png"}], "source_audio": {"path": "a.wav"},
           "references": [], "overlap_strength": 1.0, "clips": [{**CLIPS[0], "x": 1}, CLIPS[1]],
           "nag": {"negative_prompt": "x", "method": "vsf", "vsf_scale": 3.0}}
    worker._do_generate_chain(msg)
    base = seen[0][0].base
    assert (base.num_inference_steps, base.shift_video, base.shift_audio) == (20, 12.0, 3.0)
    assert (base.keep_resident, base.vram16_mode, base.loras) == (False, False, ())
    assert base.images == () and base.source_audio is None and base.references == ()
    assert (base.negative_prompt, base.vsf_scale) == ("x", 3.0)
    line = next(line for line in logs if line.startswith("generate_chain:"))
    assert "ignored keys: images, num_frames, overlap_strength, references, source_audio, clips[].x" in line


@pytest.mark.parametrize("sent, used", [({}, 22), ({"overlap_frames": None}, 22), ({"overlap_frames": 39}, 39)])
def test_do_generate_chain_reads_the_overlap(monkeypatch, sent, used):
    seen, logs, _events = _capture(monkeypatch)
    worker._do_generate_chain({**BASE, **sent})
    assert seen[0][0].overlap_frames == used
    line = next(line for line in logs if line.startswith("generate_chain:"))
    assert f"overlap={used} " in line and "ignored keys" not in line


@pytest.mark.parametrize("bad", ["39", 39.0, True])
def test_do_generate_chain_refuses_an_overlap_that_is_not_an_integer(monkeypatch, bad):
    seen, _logs, _events = _capture(monkeypatch)
    with pytest.raises(ValueError, match="overlap_frames は整数で"):
        worker._do_generate_chain({**BASE, "overlap_frames": bad})
    assert seen == []


def test_do_generate_chain_without_nag_has_no_negative_prompt(monkeypatch):
    seen, logs, _events = _capture(monkeypatch)
    worker._do_generate_chain(BASE)
    base = seen[0][0].base
    assert (base.negative_prompt, base.vsf_scale) == ("", 1.5)
    line = next(line for line in logs if line.startswith("generate_chain:"))
    assert "neg=off " in line and "neg=vsf" not in line


def test_do_generate_chain_reads_nag_as_the_single_job(monkeypatch):
    seen, logs, _events = _capture(monkeypatch)
    worker._do_generate_chain({**BASE, "nag": {"negative_prompt": "cars", "method": "vsf", "vsf_scale": 3, "y": 1}})
    base = seen[0][0].base
    assert (base.negative_prompt, base.vsf_scale) == ("cars", 3.0)
    line = next(line for line in logs if line.startswith("generate_chain:"))
    assert "neg=vsf(scale=3.0) " in line
    assert "ignored keys: nag.y" in line


def test_do_generate_chain_refuses_the_nag_method(monkeypatch):
    seen, _logs, _events = _capture(monkeypatch)
    with pytest.raises(ValueError, match="VSF 方式だけ"):
        worker._do_generate_chain({**BASE, "nag": {"negative_prompt": "cars", "method": "nag"}})
    assert seen == []


def test_do_generate_chain_passes_clip_references(monkeypatch):
    seen, logs, _events = _capture(monkeypatch)
    ref = {"kind": "picture", "path": "p.png", "slot": 1, "foo": 0}
    msg = {**BASE, "clips": [{**CLIPS[0], "references": [ref]}, CLIPS[1]], "references": [ref]}
    worker._do_generate_chain(msg)
    spec = seen[0][0]
    assert [len(c.references) for c in spec.clips] == [1, 0] and spec.clips[0].references[0].path == "p.png"
    assert spec.base.references == ()                    # the top-level references stay ignored
    line = next(line for line in logs if line.startswith("generate_chain:"))
    assert "ignored keys: references, clips[].references[].foo" in line


def test_chain_clip_source_audio_is_read_with_its_offset():
    from engine_h3.chain_h3 import H3ChainClipAudio

    assert worker._chain_clip_source_audio({}) == (None, [])
    assert worker._chain_clip_source_audio({"source_audio": None}) == (None, [])
    audio, ignored = worker._chain_clip_source_audio(
        {"source_audio": {"path": "v.wav", "strength": 1.0, "offset_frames": 102, "audio_id": "x"}}
    )
    assert audio == H3ChainClipAudio("v.wav", 1.0, 102)
    # offset_frames is read, not ignored; the rest of the unknown keys are.
    assert ignored == ["audio_id"]
    audio, ignored = worker._chain_clip_source_audio({"source_audio": {"path": "v.wav"}})
    assert audio == H3ChainClipAudio("v.wav", 0.5, 0) and ignored == []
    audio, _ignored = worker._chain_clip_source_audio({"source_audio": {"path": "v.wav", "offset_frames": None}})
    assert audio.offset_frames == 0


@pytest.mark.parametrize("bad, match", [
    ({"path": "v.wav", "offset_frames": -1}, "offset_frames"),
    ({"path": "v.wav", "offset_frames": True}, "offset_frames"),
    ({"path": "v.wav", "offset_frames": 1.5}, "offset_frames"),
    ({"path": "v.wav", "offset_frames": "3"}, "offset_frames"),
    ({"path": "", "offset_frames": 0}, "path"),
    ({"path": "v.wav", "strength": "x"}, "strength"),
    ([1], "オブジェクト"),
])
def test_chain_clip_source_audio_malformed_is_refused(bad, match):
    with pytest.raises(ValueError, match=match):
        worker._chain_clips({"clips": [{"prompt": "x", "num_frames": 124, "source_audio": bad}]})


def test_do_generate_chain_passes_clip_source_audio(monkeypatch):
    from engine_h3.chain_h3 import H3ChainClipAudio

    seen, logs, _events = _capture(monkeypatch)
    audio = {"path": "C:/x/voice.wav", "strength": 0.5, "offset_frames": 102, "foo": 1}
    msg = {**BASE, "clips": [CLIPS[0], {**CLIPS[1], "source_audio": audio}], "source_audio": {"path": "top.wav"}}
    worker._do_generate_chain(msg)
    spec = seen[0][0]
    assert [c.source_audio for c in spec.clips] == [None, H3ChainClipAudio("C:/x/voice.wav", 0.5, 102)]
    assert spec.base.source_audio is None                 # the top-level source_audio stays ignored
    line = next(line for line in logs if line.startswith("generate_chain:"))
    assert "a2v=[None, ('voice.wav', 0.5, 102)] " in line
    assert "ignored keys: source_audio, clips[].source_audio.foo" in line
    assert "offset_frames" not in line.split("ignored keys:")[1]


def test_do_generate_chain_without_clip_audio_logs_no_a2v(monkeypatch):
    seen, logs, _events = _capture(monkeypatch)
    worker._do_generate_chain(BASE)
    assert all(c.source_audio is None for c in seen[0][0].clips)
    line = next(line for line in logs if line.startswith("generate_chain:"))
    assert "a2v=" not in line


def test_do_generate_chain_passes_source_and_clip_images(monkeypatch):
    from engine_h3.chain_h3 import H3ChainSource

    seen, logs, _events = _capture(monkeypatch)
    msg = {**BASE, "clips": [{**CLIPS[0], "images": [{"path": "k.png", "frame_idx": 0, "strength": 1}]}, CLIPS[1]],
           "source": {"path": "in/tail.mp4", "context_frames": 22, "x": 1}}
    worker._do_generate_chain(msg)
    spec = seen[0][0]
    assert spec.source == H3ChainSource("in/tail.mp4", 22)
    assert [len(c.images) for c in spec.clips] == [1, 0] and spec.base.images == ()
    line = next(line for line in logs if line.startswith("generate_chain:"))
    assert "images=[1, 0] " in line and "source=('tail.mp4', 22) " in line
    assert "ignored keys: clips[].images[].strength, source.x" in line


def test_do_generate_chain_plain_has_no_source(monkeypatch):
    seen, logs, _events = _capture(monkeypatch)
    worker._do_generate_chain(BASE)
    assert seen[0][0].source is None and seen[0][0].retake is None
    line = next(line for line in logs if line.startswith("generate_chain:"))
    assert "source=" not in line and "images=" not in line and "retake=" not in line


def test_do_generate_chain_passes_retake(monkeypatch):
    """``retake`` becomes ``H3ChainSpec.retake``; reaching the shared settings through
    ``base_msg`` it changes nothing there (``_generate_request`` does not read it)."""
    from engine_h3.chain_h3 import H3ChainRetake

    seen, logs, _events = _capture(monkeypatch)
    msg = {**BASE, "clips": [CLIPS[0]], "retake": {"path": "in/_retake_window.mp4", "audio_strength": 0.5, "x": 1}}
    worker._do_generate_chain(msg)
    spec = seen[0][0]
    assert spec.retake == H3ChainRetake("in/_retake_window.mp4", 0.5) and spec.source is None
    seen_plain, _logs, _events = _capture(monkeypatch)
    worker._do_generate_chain({**BASE, "clips": [CLIPS[0]]})
    assert spec.base == seen_plain[0][0].base
    line = next(line for line in logs if line.startswith("generate_chain:"))
    assert "retake=('_retake_window.mp4', 0.5) " in line
    assert "ignored keys: retake.x" in line


def test_generate_request_ignores_retake():
    base_msg = {k: v for k, v in BASE.items() if k in worker._CHAIN_FIELDS}
    base_msg.update(prompt="a", num_frames=124)
    plain = worker._generate_request(dict(base_msg), images=(), loras=(), source_audio=None, references=())
    with_retake = worker._generate_request({**base_msg, "retake": {"path": "w.mp4", "audio_strength": 1.0}},
                                           images=(), loras=(), source_audio=None, references=())
    assert with_retake == plain


def test_chain_latent_anchor():
    from engine_h3.chain_h3 import H3ChainLatentAnchor

    assert worker._chain_latent_anchor({}) == (None, [])
    assert worker._chain_latent_anchor({"latent_anchor": None}) == (None, [])
    # Every key absent or null: each its default (resolved by the chain from the clips' lengths).
    assert worker._chain_latent_anchor({"latent_anchor": {}}) == (H3ChainLatentAnchor(), [])
    assert worker._chain_latent_anchor({"latent_anchor": {"strength": None, "ramp_end_frame": None}}) == (
        H3ChainLatentAnchor(), [])
    anchor, ignored = worker._chain_latent_anchor({"latent_anchor": {
        "strength": 1, "ramp_end_frame": 70, "anchor_start_frame": 18, "anchor_end_frame": 243,
        "cap_contrast_pct": 0, "cap_color_pct": 200, "enabled": True, "mock": 1,
    }})
    assert anchor == H3ChainLatentAnchor(1.0, 70, 18, 243, 0, 200) and isinstance(anchor.strength, float)
    assert ignored == ["enabled", "mock"]
    # The ranges are the chain's: the worker only checks the shape.
    assert worker._chain_latent_anchor({"latent_anchor": {"strength": 7, "ramp_end_frame": -3}})[0] == (
        H3ChainLatentAnchor(strength=7.0, ramp_end_frame=-3))


@pytest.mark.parametrize("bad, match", [
    ("on", "オブジェクト"), ([1], "オブジェクト"), (True, "オブジェクト"),
    ({"strength": "1"}, "strength"), ({"strength": True}, "strength"),
    ({"ramp_end_frame": 70.0}, "ramp_end_frame"), ({"ramp_end_frame": "70"}, "ramp_end_frame"),
    ({"anchor_start_frame": True}, "anchor_start_frame"), ({"anchor_end_frame": 243.0}, "anchor_end_frame"),
    ({"cap_contrast_pct": 20.5}, "cap_contrast_pct"), ({"cap_color_pct": False}, "cap_color_pct"),
])
def test_chain_latent_anchor_malformed_is_refused(bad, match):
    with pytest.raises(ValueError, match=f"latent_anchor.*{match}"):
        worker._chain_latent_anchor({"latent_anchor": bad})


def test_do_generate_chain_passes_latent_anchor(monkeypatch):
    """``latent_anchor`` becomes ``H3ChainSpec.latent_anchor``; reaching the shared settings through
    ``base_msg`` it changes nothing there (``_generate_request`` does not read it)."""
    from engine_h3.chain_h3 import H3ChainLatentAnchor

    seen, logs, _events = _capture(monkeypatch)
    msg = {**BASE, "latent_anchor": {"strength": 0.5, "ramp_end_frame": 23, "cap_contrast_pct": 20,
                                     "cap_color_pct": 100, "x": 1}}
    worker._do_generate_chain(msg)
    spec = seen[0][0]
    assert spec.latent_anchor == H3ChainLatentAnchor(0.5, 23, None, None, 20, 100)
    seen_plain, _logs, _events = _capture(monkeypatch)
    worker._do_generate_chain(BASE)
    assert spec.base == seen_plain[0][0].base and seen_plain[0][0].latent_anchor is None
    line = next(line for line in logs if line.startswith("generate_chain:"))
    assert "latent_anchor=(strength=0.5, ramp_end_frame=23, anchor_frames=[None, None], caps=20/100) " in line
    assert "ignored keys: latent_anchor.x" in line


def test_do_generate_chain_without_latent_anchor_logs_none(monkeypatch):
    seen, logs, _events = _capture(monkeypatch)
    worker._do_generate_chain({**BASE, "latent_anchor": None})
    assert seen[0][0].latent_anchor is None
    line = next(line for line in logs if line.startswith("generate_chain:"))
    assert "latent_anchor" not in line


def test_do_generate_chain_refuses_a_malformed_latent_anchor(monkeypatch):
    seen, _logs, _events = _capture(monkeypatch)
    with pytest.raises(ValueError, match="latent_anchor"):
        worker._do_generate_chain({**BASE, "latent_anchor": {"ramp_end_frame": 70.5}})
    assert seen == []


def test_generate_request_ignores_latent_anchor():
    base_msg = {k: v for k, v in BASE.items() if k in worker._CHAIN_FIELDS}
    base_msg.update(prompt="a", num_frames=124)
    plain = worker._generate_request(dict(base_msg), images=(), loras=(), source_audio=None, references=())
    with_anchor = worker._generate_request({**base_msg, "latent_anchor": {"strength": 1.0}},
                                           images=(), loras=(), source_audio=None, references=())
    assert with_anchor == plain


def test_single_job_ignores_latent_anchor(monkeypatch):
    """A single job has no chain: its ``latent_anchor`` is an ignored key, the request unchanged."""
    seen, logs, events = [], [], []

    class FakePipe:
        def generate(self, req):
            seen.append(req)
            return {"h3": {}}

    monkeypatch.setattr(worker, "_PIPE", FakePipe())
    monkeypatch.setattr(worker, "_ATTENTION", ("sdpa", False))
    monkeypatch.setattr(worker, "_log", logs.append)
    monkeypatch.setattr(worker, "_emit", lambda event, **f: events.append({"event": event, **f}))
    single = {"op": "generate", "prompt": "a", "seed": 5, "width": 640, "height": 384, "num_frames": 124,
              "frame_rate": 24, "output_path": "o.mp4"}
    worker._do_generate(single)
    worker._do_generate({**single, "latent_anchor": {"strength": 1.0, "ramp_end_frame": 70}})
    assert seen[0] == seen[1]
    lines = [line for line in logs if line.startswith("generate:")]
    assert "ignored keys" not in lines[0]
    assert lines[1].endswith("(ignored keys: latent_anchor)")
    assert events[0] == events[1] == {"event": "done", "h3": {}, "attention_used": "sdpa"}


def test_do_generate_chain_degraded_attention(monkeypatch):
    seen, _logs, events = _capture(monkeypatch)
    monkeypatch.setattr(worker, "_sage_usable", lambda: False)
    worker._do_generate_chain({**BASE, "attention_backend": "sage"})
    assert seen[0][0].base.attention_backend == "sdpa"
    assert events[0]["attention_used"] == "sage->sdpa"


def test_do_generate_chain_before_load(monkeypatch):
    monkeypatch.setattr(worker, "_PIPE", None)
    with pytest.raises(RuntimeError, match="before load"):
        worker._do_generate_chain(BASE)


def _golden_chain_run(monkeypatch, msg, *, source_audio=True):
    """``_do_generate_chain(msg)`` on a pipeline whose stages are stubs (the input
    video's reading and encode too); returns the ``done`` event."""
    import numpy as np

    from engine_h3 import pipeline_h3
    from engine_h3 import source_audio as SA
    from engine_h3 import source_tail as ST

    pipe = pipeline_h3.H3Pipeline(
        pipeline_h3.H3Paths("t", "te", "vv", "av", "tok"), pipeline_h3.H3LoadOptions(),
        device="cpu", progress=lambda *a, **k: None, log=lambda m: None,
    )
    pipe._dit_cfg = object()  # "loaded"

    def denoise(req, h, t, phases, entry, **kw):
        tl, al = pipeline_h3.latent_frames(req.num_frames), pipeline_h3.audio_latents(req.num_frames)
        video, audio = torch.zeros(1, 24, tl, 2, 2), torch.zeros(2, 32, al)
        return video, audio, "on"

    def decode(req, v, a, entry, **kw):
        entry["frames"] = req.num_frames - int(kw.get("trim_head") or 0)
        if kw.get("trim_head"):
            entry.update(decoded_frames=req.num_frames, trimmed_frames=kw["trim_head"], trimmed_audio_samples=29333,
                         audio_fade_in_samples=960, audio_handle="o_audio_handle.wav")
        return 1234

    def encode_source_tail(frames, wave, entry, index, total):
        n = int(frames.shape[0])
        freeze = 0 if wave is None else min(pipeline_h3.audio_latents(n), int(wave.shape[-1]) // 800)
        entry["freeze_ka"] = freeze
        return (torch.zeros(1, 24, pipeline_h3.latent_frames(n), 2, 2),
                (torch.zeros(2, 32, freeze) if freeze else None))

    monkeypatch.setattr(pipe, "_encode", lambda prompt, phases, **kw: (torch.zeros(3, 8), torch.ones(3, dtype=torch.long)))
    monkeypatch.setattr(pipe, "_denoise", denoise)
    monkeypatch.setattr(pipe, "_decode", decode)
    monkeypatch.setattr(pipe, "_encode_source_tail", encode_source_tail)
    monkeypatch.setattr(ST, "read_source_tail", lambda path, w, h, n: (np.zeros((n, h, w, 3), np.uint8),
                                                                        {"source_size": [w, h], "frames_read": n}))
    monkeypatch.setattr(ST, "has_audio_stream", lambda path: source_audio)
    monkeypatch.setattr(SA, "load_source_waveform", lambda path, **kw: (torch.zeros(2, 29333), {}))
    events = []
    monkeypatch.setattr(worker, "_PIPE", pipe)
    monkeypatch.setattr(worker, "_ATTENTION", ("sdpa", False))
    monkeypatch.setattr(worker, "_emit", lambda event, **f: events.append({"event": event, **f}))
    monkeypatch.setattr(worker, "_log", lambda m: None)
    worker._do_generate_chain(msg)
    return events[-1]


#: A video-to-video chain's v2v block (its keys, in order; the LTX chain's sixteen).
GOLDEN_V2V_KEYS = [
    "source_context_px", "n_ctx_v", "n_ctx_a", "trim_px", "v2v_context_junction_px", "new_frames_px",
    "context_frames", "freeze_ka", "trimmed_px", "trimmed_audio_samples", "audio_fade_in_samples",
    "source_had_audio", "audio_head_frozen", "decoded_frames_px", "audio_handle_filename", "handle_context_seconds",
]


def test_golden_chain_done_keys(monkeypatch):
    """The ``done`` of a chain: the single job's keys (tests/test_h3_engine.py's golden) plus ``chain``."""
    from test_h3_engine import GOLDEN_DONE_KEYS

    done = _golden_chain_run(monkeypatch, BASE)
    assert done["event"] == "done"
    assert list(done)[1:] == GOLDEN_DONE_KEYS + ["chain"]
    assert list(done["chain"]) == GOLDEN_CHAIN_KEYS
    assert [list(c) for c in done["chain"]["clips"]] == [GOLDEN_CHAIN_CLIP_KEYS] * 2
    assert done["num_frames"] == 124 + 39 - 22 and done["chain"]["total_px"] == 141
    assert done["chain"]["seeds"] == [5, 6]
    assert list(done["h3"]) == ["phases", "quant_backends"]
    assert set(done["h3"]["phases"]) == {"clips", "decode"}
    assert done["images_used"] == 0


def test_golden_chain_with_clip_audio_adds_a2v_to_that_clip_only(monkeypatch, tmp_path):
    from engine_h3 import pipeline_h3

    wav = tmp_path / "v.wav"
    wav.write_bytes(b"x")

    def encode_audio(self, wave, a_lat, entry, index, total):
        entry["encoded_samples"], entry["encoder_tensors"] = int(wave.shape[1]), 134
        return torch.zeros(2, 32, int(a_lat))

    monkeypatch.setattr(pipeline_h3.H3Pipeline, "_encode_audio", encode_audio)
    clips = [CLIPS[0], {**CLIPS[1], "source_audio": {"path": str(wav), "strength": 0.5, "offset_frames": 102}}]
    done = _golden_chain_run(monkeypatch, {**BASE, "clips": clips})
    assert list(done["chain"]) == GOLDEN_CHAIN_KEYS
    first, second = done["chain"]["clips"]
    assert list(first) == GOLDEN_CHAIN_CLIP_KEYS
    assert list(second) == GOLDEN_CHAIN_CLIP_KEYS + ["a2v"]
    assert list(second["a2v"]) == [
        "mask_value", "audio_latents", "fixed_head_latents", "start_sample", "required_samples",
        "encoded_samples", "channels_used", "resampler", "encoder_tensors", "audio_output",
    ]
    assert second["a2v"]["start_sample"] == 170 * 800 and second["a2v"]["audio_output"] == "decoded"
    assert list(second["seconds"]) == ["encode", "audio_encode", "denoise"]


@pytest.mark.parametrize("audio", [True, False])
def test_golden_v2v_chain_done_keys(monkeypatch, audio):
    """A video-to-video chain: the same keys, ``chain`` with ``v2v`` last (台帳 §1-121)."""
    from test_h3_engine import GOLDEN_DONE_KEYS

    clips = [{"prompt": "a", "num_frames": 56}, {"prompt": "b", "num_frames": 39}]
    done = _golden_chain_run(monkeypatch, {**BASE, "clips": clips,
                                           "source": {"path": "t.mp4", "context_frames": 22}}, source_audio=audio)
    assert list(done)[1:] == GOLDEN_DONE_KEYS + ["chain"]
    assert list(done["chain"]) == GOLDEN_CHAIN_KEYS + ["v2v"]
    assert [list(c) for c in done["chain"]["clips"]] == [GOLDEN_CHAIN_CLIP_KEYS] * 2
    assert done["num_frames"] == 73 and done["chain"]["total_px"] == 73
    v2v = done["chain"]["v2v"]
    assert list(v2v) == GOLDEN_V2V_KEYS
    assert (v2v["new_frames_px"], v2v["freeze_ka"], v2v["source_had_audio"]) == (51, 36 if audio else 0, audio)
    import json

    assert json.loads(json.dumps(done["chain"])) == done["chain"]


#: A retake's block: the layout's eight keys (the LTX retake's), then the run's.
GOLDEN_RETAKE_KEYS = [
    "window_px", "head_px", "tail_px", "n_head_v", "n_tail_v", "n_head_a", "n_tail_a", "free_middle_px",
    "audio_strength", "source_had_audio", "audio_frozen", "muxed_original_waveform", "decoded_frames_px",
]


@pytest.mark.parametrize("audio", [True, False])
def test_golden_retake_done_keys(monkeypatch, audio):
    """A retake: the same keys, ``chain`` with ``retake`` last (台帳 §1-123)."""
    from test_h3_engine import GOLDEN_DONE_KEYS

    msg = {**BASE, "clips": [CLIPS[0]], "retake": {"path": "w.mp4", "audio_strength": 0.0}}
    done = _golden_chain_run(monkeypatch, msg, source_audio=audio)
    assert list(done)[1:] == GOLDEN_DONE_KEYS + ["chain"]
    assert list(done["chain"]) == GOLDEN_CHAIN_KEYS + ["retake"]
    assert done["num_frames"] == 124 and done["chain"]["total_px"] == 124
    retake = done["chain"]["retake"]
    assert list(retake) == GOLDEN_RETAKE_KEYS
    assert (retake["window_px"], retake["free_middle_px"], retake["decoded_frames_px"]) == (124, [22, 102], 124)
    assert (retake["source_had_audio"], retake["audio_frozen"], retake["muxed_original_waveform"]) == (
        audio, audio, False)
    import json

    assert json.loads(json.dumps(done["chain"])) == done["chain"]


#: A latent anchor chain's blocks (台帳 §1-308): chain.clips[i].latent_anchor (i >= 1), h3.latent_anchor.
GOLDEN_ANCHOR_CLIP_KEYS = [
    "N", "ramp_end_frame", "gain_raw_min", "gain_raw_max", "gain_min", "gain_max",
    "cap_hits_contrast", "cap_hits_color", "delta_ratio_raw_max", "delta_ratio_max",
    "mu", "sigma", "gain", "delta",
]
GOLDEN_ANCHOR_KEYS = ["formula_version", "settings", "anchor_frames", "anchor_latents", "mu0", "sigma0", "applied"]


def test_golden_latent_anchor_chain_done_keys(monkeypatch):
    """With the latent anchor: the same top-level and chain keys; clips[i] (i >= 1) gain
    ``raw_latents_sha256`` and ``latent_anchor``, ``h3`` gains ``latent_anchor`` (last)."""
    import json

    from test_h3_engine import GOLDEN_DONE_KEYS

    done = _golden_chain_run(monkeypatch, {**BASE, "latent_anchor": {}})
    assert list(done)[1:] == GOLDEN_DONE_KEYS + ["chain"]
    assert list(done["chain"]) == GOLDEN_CHAIN_KEYS
    first, second = done["chain"]["clips"]
    assert list(first) == GOLDEN_CHAIN_CLIP_KEYS
    assert list(second) == GOLDEN_CHAIN_CLIP_KEYS + ["raw_latents_sha256", "latent_anchor"]
    assert list(second["raw_latents_sha256"]) == ["video"]
    assert list(second["latent_anchor"]) == GOLDEN_ANCHOR_CLIP_KEYS
    assert list(done["h3"]) == ["phases", "quant_backends", "latent_anchor"]
    anchor = done["h3"]["latent_anchor"]
    assert list(anchor) == GOLDEN_ANCHOR_KEYS
    # The clips are 124 + 39 frames: F = 39, so the ramp is 23 (N = 0); the window is clip 0 whole.
    assert anchor["settings"] == {"strength": 1.0, "ramp_end_frame": 23, "anchor_start_frame": 1,
                                  "anchor_end_frame": 124, "cap_contrast_pct": 20, "cap_color_pct": 100}
    assert (anchor["formula_version"], anchor["anchor_frames"], anchor["anchor_latents"], anchor["applied"]) == (
        1, [1, 124], [0, 36], True)
    assert len(anchor["mu0"]) == len(anchor["sigma0"]) == 24
    assert (second["latent_anchor"]["N"], second["latent_anchor"]["ramp_end_frame"]) == (0, 23)
    assert json.loads(json.dumps(done, allow_nan=False)) == done


def test_golden_chain_with_images_counts_them(monkeypatch, tmp_path):
    from PIL import Image

    path = tmp_path / "k.png"
    Image.new("RGB", (64, 64)).save(path)
    monkeypatch.setattr("engine_h3.pipeline_h3.H3Pipeline._encode_image",
                        lambda self, images, entry, index, total, enc=None: torch.zeros(len(images) * 4, 96))
    clips = [{**CLIPS[0], "images": [{"path": str(path), "frame_idx": 0}]}, CLIPS[1]]
    done = _golden_chain_run(monkeypatch, {**BASE, "clips": clips})
    assert done["images_used"] == 1 and list(done["chain"]) == GOLDEN_CHAIN_KEYS


def test_main_dispatches_generate_chain_and_survives_a_failure(monkeypatch):
    import io
    import json

    calls, events, released = [], [], []

    def fail(msg):
        calls.append(msg["op"])
        raise ValueError("bad chain")

    monkeypatch.setattr(worker, "_do_load", lambda msg: None)
    monkeypatch.setattr(worker, "_do_generate_chain", fail)
    monkeypatch.setattr(worker, "_release_after_failed_job", lambda: released.append(1))
    monkeypatch.setattr(worker, "_emit", lambda event, **f: events.append({"event": event, **f}))
    monkeypatch.setattr(worker, "_log", lambda m: None)
    monkeypatch.setattr(worker, "_shutdown", lambda: (_ for _ in ()).throw(SystemExit(0)))
    lines = [{"op": "load"}, {**BASE}, {"op": "shutdown"}]
    monkeypatch.setattr("sys.stdin", io.StringIO("".join(json.dumps(m) + "\n" for m in lines)))
    with pytest.raises(SystemExit):
        worker.main()
    assert calls == ["generate_chain"] and released == [1]
    assert events[0]["event"] == "error" and "bad chain" in events[0]["detail"]
