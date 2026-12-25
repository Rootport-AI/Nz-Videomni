"""engine_h3.chain_h3: the MiniMax H3 chain's orchestration (台帳 §1-106, Docs/MINIMAX_H3_DESIGN.md 裁定 84).

Runs in ``.venv-engine-h3`` through the engine-venv runner::

    .venv-engine-h3/Scripts/python.exe scripts/run_h3_pytest.py tests/test_h3_chain.py

CPU only, no weights. (1) a pipeline whose ``_encode`` / ``_denoise`` /
``_decode`` are stubs: the call order, the per-clip requests, the fixed heads,
the progress and the release (the measurement script's self-check 9,
Docs/Outputs-archive/h3-chain-2026-10-29/c_chain.py, ported); (2) the per-clip
Ref2VA references (台帳 §1-109) through the REAL ``_encode`` /
``_read_references`` / ``_encode_references`` with stand-in encoders
(tests/test_h3_engine.py's ``_ref_job``, as a chain); (3) the REAL ``_denoise``
on the tiny DiT of tests/test_h3_engine.py: the fixed rows end as the clean
latents bit for bit and are injected as the latents themselves, also next to
reference rows and key frames; (4) video-to-video and the clips' key frames
(台帳 §1-121) on the stubbed pipeline: the input video's latents as clip 0's
fixed head, the trimmed decode, the ``v2v`` block, the I2V steps of a clip with
key frames and the chain's refusals.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("comfy_kitchen")

from engine_h3 import chain_h3 as CH  # noqa: E402
from engine_h3 import pipeline_h3 as P  # noqa: E402
from h3_chain_math import compute_h3_chain_layout  # noqa: E402

CH_LAT, CH_AUD, LH, LW = 24, 32, 2, 3


def _base(**kw):
    fields = dict(prompt="common", seed=7, width=96, height=64, num_frames=124, output_path="out/chain.mp4",
                  num_inference_steps=4, keep_resident=False)
    fields.update(kw)
    return P.H3GenerateRequest(**fields)


def _spec(frames=(124, 124, 124), seed=42, overlap=22, **kw):
    clips = tuple(CH.H3ChainClipSpec(prompt=f"clip {i}", num_frames=f) for i, f in enumerate(frames))
    return CH.H3ChainSpec(base=_base(**kw), clips=clips, seed=seed, overlap_frames=overlap)


class _Recorder:
    """The stubs' shared log."""

    def __init__(self):
        self.calls: list[tuple] = []
        self.progress: list[tuple] = []
        self.released = 0
        self.negatives: list[str] = []   # the negative prompts the stubbed encode was given
        self.videos: list = []           # each stubbed denoise's video latents, as returned


def _drift(i: int):
    """Clip i's per-channel (scale, offset) for the latent anchor's stub (clip 0: none)."""
    c = torch.arange(CH_LAT, dtype=torch.float32).view(1, CH_LAT, 1, 1, 1)
    return 1.0 + 0.08 * i * (c + 1) / CH_LAT, 0.15 * i * ((c % 5) - 2.0)


def _stub_pipe(monkeypatch, rec: _Recorder, *, device="cpu", fail_at=None, break_head=False, drift=False):
    pipe = P.H3Pipeline(P.H3Paths("t", "te", "vv", "av", "tok"), P.H3LoadOptions(), device=device,
                        progress=lambda *a, **k: rec.progress.append(("pipe-original", a, k)), log=lambda m: None)
    pipe._dit_cfg = object()
    original_progress = pipe._progress

    def encode(prompt, phases, images=(), *, has_cond, has_audio=False, refs=None, negative_prompt=None):
        assert "encode" in phases.data           # called inside the "encode" phase
        rec.calls.append(("encode", prompt, tuple(images), has_cond))
        for i in range(4):
            pipe._progress("encode", i, 3)
        if negative_prompt is not None:
            rec.negatives.append(negative_prompt)
            return torch.zeros(3, 8), torch.ones(3, dtype=torch.long), torch.zeros(2, 8)
        return torch.zeros(3, 8), torch.ones(3, dtype=torch.long)

    def denoise(req, hidden, tags, phases, entry, **kw):
        index = sum(1 for c in rec.calls if c[0] == "denoise")
        rec.calls.append(("denoise", req, kw))
        if fail_at == index:
            raise RuntimeError("denoise failed")
        if kw.get("lora_report") is not None:
            kw["lora_report"].append({"name": "x.safetensors"})
        pipe._progress("stage1_denoise", 1, 1)
        t, a = P.latent_frames(req.num_frames), P.audio_latents(req.num_frames)
        g = torch.Generator().manual_seed(int(req.seed))
        video = torch.randn(1, CH_LAT, t, LH, LW, generator=g)
        audio = torch.randn(2, CH_AUD, a, generator=g)
        if drift:
            # Each later clip creeps per channel (the latent anchor's stub): scaled and shifted.
            scale, offset = _drift(index)
            video = video * scale + offset
        # What denoise_mask.finish does: the m == 0 rows come back as their clean latents
        # (wherever they are: a retake's tail too).
        for fix, out in ((kw.get("video_fix"), video), (kw.get("audio_fix"), audio)):
            if fix is not None:
                zero = [j for j, v in enumerate(fix[1]) if v == 0.0]
                out[:, :, zero] = fix[0][:, :, zero]
        if break_head and kw.get("video_fix") is not None:
            video[:, :, 0] += 1.0
        rec.videos.append(video.clone())
        return video, audio, "on"

    def decode(req, video, audio, entry, keep=False, source_wave=None, **kw):
        rec.calls.append(("decode", req, video, audio, keep, kw, source_wave))
        # What the real _decode records: the frames in the mp4.
        entry["frames"] = int(req.num_frames) - int(kw.get("trim_head") or 0)
        if kw.get("trim_head"):
            # What the real _decode records for a trimmed decode (tests/test_h3_source_tail.py).
            entry.update(decoded_frames=req.num_frames, trimmed_frames=kw["trim_head"], trimmed_audio_samples=29333,
                         audio_fade_in_samples=960, audio_handle="chain_audio_handle.wav")
        pipe._progress("decode", 3, 3)
        return 1234

    def release():
        rec.released += 1
        rec.calls.append(("release",))
        pipe._resident = None

    monkeypatch.setattr(pipe, "_encode", encode)
    monkeypatch.setattr(pipe, "_denoise", denoise)
    monkeypatch.setattr(pipe, "_decode", decode)
    monkeypatch.setattr(pipe, "release_resident", release)
    return pipe, original_progress


def _progress_into(rec):
    return lambda stage, index, total, **kw: rec.progress.append((stage, index, total, kw))


def test_clip_requests_replace_prompt_frames_seed_and_keep():
    spec = _spec(frames=(124, 39), seed=100, keep_resident=False)
    reqs = CH.clip_requests(spec)
    assert [(r.prompt, r.num_frames, r.seed, r.keep_resident) for r in reqs] == [
        ("clip 0", 124, 100, True), ("clip 1", 39, 101, True)]
    assert all(r.width == 96 and r.output_path == "out/chain.mp4" and r.num_inference_steps == 4 for r in reqs)
    assert all(r.references == () for r in reqs)


def test_clip_requests_carry_each_clips_own_references():
    ref = P.H3ReferenceInput("picture", "p.png", 1)
    spec = CH.H3ChainSpec(base=_base(), seed=1, clips=(
        CH.H3ChainClipSpec("a", 124, references=(ref,)), CH.H3ChainClipSpec("b", 39)))
    reqs = CH.clip_requests(spec)
    assert [r.references for r in reqs] == [(ref,), ()]
    assert spec.base.references == ()


def test_carry_fix_head_is_the_tail_and_the_rest_generated():
    pv = torch.randn(1, CH_LAT, 37, LH, LW)
    pa = torch.randn(2, CH_AUD, 377)
    (cv, per_v), (ca, per_a) = CH.carry_fix(pv, pa, 12, 65, 7, 37)
    assert tuple(cv.shape) == (1, CH_LAT, 12, LH, LW) and tuple(ca.shape) == (2, CH_AUD, 65)
    assert cv.dtype == torch.float32 and ca.dtype == torch.float32
    assert torch.equal(cv[:, :, :7], pv[:, :, -7:]) and bool((cv[:, :, 7:] == 0).all())
    assert torch.equal(ca[:, :, :37], pa[:, :, -37:]) and bool((ca[:, :, 37:] == 0).all())
    assert per_v == [0.0] * 7 + [1.0] * 5 and per_a == [0.0] * 37 + [1.0] * 28


def test_latents_sha256_is_the_scripts_formula():
    import hashlib

    t = torch.randn(1, 2, 3)
    assert CH.latents_sha256(t) == hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


#: Each overlap O on 124 x 3: its latents k, the audio latents each seam carries, and the
#: timeline's frames / video latents / audio latents.
@pytest.mark.parametrize("keep, overlap, k, kas, total, t_lat, a_lat", [
    (False, 22, 7, (37, 37), 328, 97, 547),
    (True, 22, 7, (37, 37), 328, 97, 547),
    (True, 5, 2, (9, 8), 362, 107, 604),
    (True, 39, 12, (65, 66), 294, 87, 490),
])
def test_run_chain_order_requests_heads_and_decode(monkeypatch, keep, overlap, k, kas, total, t_lat, a_lat):
    rec = _Recorder()
    pipe, original = _stub_pipe(monkeypatch, rec, device="meta")
    spec = _spec(frames=(124, 124, 124), seed=42, overlap=overlap, keep_resident=keep)
    done = CH.run_chain_h3(pipe, spec, _progress_into(rec), lambda m: None)
    layout = compute_h3_chain_layout([124, 124, 124], overlap_frames=overlap)

    kinds = [c[0] for c in rec.calls]
    # Without the key the kept DiT goes before the decode (as a single job's denoise drops
    # it), and the finally releases the rest after it; with the key nothing is released.
    tail = ["release", "decode", "release"] if not keep else ["decode"]
    assert kinds == ["encode", "denoise"] * 3 + tail
    enc = [c for c in rec.calls if c[0] == "encode"]
    assert [c[1] for c in enc] == ["clip 0", "clip 1", "clip 2"] and all(c[2] == () and c[3] is False for c in enc)
    den = [c for c in rec.calls if c[0] == "denoise"]
    assert [c[1].seed for c in den] == [42, 43, 44]
    assert all(c[2]["keep"] is True and c[2]["video_inject_clean"] == 1.0 for c in den)
    assert den[0][2]["video_fix"] is None and den[0][2]["audio_fix"] is None
    # LoRA report: clip 0's list only.
    assert isinstance(den[0][2]["lora_report"], list) and den[1][2]["lora_report"] is None
    # No negative prompt: no negative encode, no VSF input or report (台帳 §1-127).
    assert rec.negatives == []
    assert all(c[2]["negative_hidden"] is None and c[2]["vsf_report"] is None for c in den)

    # Clip i >= 1: the head is the previous clip's video tail and the concatenated audio's tail.
    outs = [(c[1].seed, P.latent_frames(c[1].num_frames), P.audio_latents(c[1].num_frames)) for c in den]
    regen = []
    for seed, t, a in outs:
        g = torch.Generator().manual_seed(seed)
        regen.append((torch.randn(1, CH_LAT, t, LH, LW, generator=g), torch.randn(2, CH_AUD, a, generator=g)))
    v0, a0 = regen[0]
    for i, ka in enumerate(kas, start=1):
        (cv, per_v), (ca, per_a) = den[i][2]["video_fix"], den[i][2]["audio_fix"]
        prev_v, prev_a = regen[i - 1]
        assert torch.equal(cv[:, :, :k], prev_v[:, :, -k:]) and bool((cv[:, :, k:] == 0).all())
        assert torch.equal(ca[:, :, :ka], prev_a[:, :, -ka:])
        assert per_v == [0.0] * k + [1.0] * (37 - k) and per_a == [0.0] * ka + [1.0] * (207 - ka)

    # Decode: once, the timeline's frame count, the latents on the pipeline's device.
    dec = next(c for c in rec.calls if c[0] == "decode")
    assert dec[1].num_frames == layout.total_frames == total and dec[1].output_path == "out/chain.mp4"
    assert dec[2].device == pipe.device and dec[3].device == pipe.device
    assert tuple(dec[2].shape) == (1, CH_LAT, t_lat, LH, LW) and tuple(dec[3].shape) == (2, CH_AUD, a_lat)
    assert dec[4] is keep and dec[5] == {}             # a plain chain: no trim, no handle

    # Progress: the clips' lines carry their position, the decode's none; the original is back.
    assert pipe._progress is original
    clip_lines = [p for p in rec.progress if p[0] in ("encode", "stage1_denoise")]
    assert {p[3]["outer_index"] for p in clip_lines} == {0, 1, 2} and all(p[3]["outer_total"] == 3 for p in clip_lines)
    assert [p for p in rec.progress if p[0] == "pipe-original"] == [("pipe-original", ("decode", 3, 3), {})]

    # Release: as for one job.
    assert rec.released == (0 if keep else 2)
    assert done["keep_resident_used"] == ("on" if keep else "off")

    # The done payload.
    assert done["num_frames"] == total and done["seed_used"] == 42 and done["size_bytes"] == 1234
    chain = done["chain"]
    assert {k: chain[k] for k in layout.to_dict()} == layout.to_dict()
    assert chain["seeds"] == [42, 43, 44]
    assert chain["h3"] == {"overlap_frames": overlap, "inject_clean": 1.0, "decode": "once"}
    assert [c["head_equals_prev_tail"] for c in chain["clips"]] == [None, True, True]
    assert chain["clips"][0]["latents_sha256"] == {"video": CH.latents_sha256(v0), "audio": CH.latents_sha256(a0)}
    assert all(set(c["seconds"]) == {"encode", "denoise"} for c in chain["clips"])
    assert all("vsf" not in c for c in chain["clips"])
    import hashlib

    assert chain["clips"][1]["prompt_sha256"] == hashlib.sha256(b"clip 1").hexdigest()
    assert len(done["h3"]["phases"]["clips"]) == 3 and "seconds" in done["h3"]["phases"]["decode"]
    assert "loras" not in done["h3"]       # a job without LoRA: as the single job's payload


def test_done_keys_are_the_single_jobs_plus_chain(monkeypatch):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    single = pipe.generate(_base())
    chain = CH.run_chain_h3(pipe, _spec(frames=(124, 39)), _progress_into(rec), lambda m: None)
    assert set(chain) == set(single) | {"chain"}
    assert chain["images_used"] == 0 and chain["vram16_mode_used"] == "off"


def test_lora_report_is_clip_0s(monkeypatch):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    spec = _spec(frames=(124, 39, 39), loras=(P.H3LoraInput(path="x.safetensors"),))
    monkeypatch.setattr(P, "validate_request", lambda req, **kw: None)   # no LoRA file on disk here
    done = CH.run_chain_h3(pipe, spec, _progress_into(rec), lambda m: None)
    assert done["h3"]["loras"] == [{"name": "x.safetensors"}]
    den = [c for c in rec.calls if c[0] == "denoise"]
    assert all(c[1].loras == spec.base.loras for c in den)     # every clip gets the LoRA


def test_failure_releases_and_restores_progress(monkeypatch):
    rec = _Recorder()
    pipe, original = _stub_pipe(monkeypatch, rec, fail_at=1)
    with pytest.raises(RuntimeError, match="denoise failed"):
        CH.run_chain_h3(pipe, _spec(keep_resident=True), _progress_into(rec), lambda m: None)
    assert pipe._progress is original
    assert rec.released == 1                       # a failed chain releases even with keep_resident
    assert not any(c[0] == "decode" for c in rec.calls)


def test_head_that_is_not_the_tail_is_refused(monkeypatch):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec, break_head=True)
    with pytest.raises(RuntimeError, match="fixed head"):
        CH.run_chain_h3(pipe, _spec(keep_resident=True), _progress_into(rec), lambda m: None)
    assert rec.released == 1


@pytest.mark.parametrize("frames, kw, match", [
    ((124, 22), {}, r"clips\[1\]: num_frames must be at least 39"),
    ((124, 39), {"overlap": 39}, r"clips\[1\]: num_frames must be at least 56"),
    ((124, 124), {"overlap": 21}, r"overlap_pixel_frames must be one of 5, 22, 39 \(21\)"),
    ((124,), {}, r"2\.\.24 clips"),
    ((124, 125), {}, "17n\\+5"),
    ((124, 124), {"images": (P.H3ImageInput(path="a.png"),)}, "共通設定"),
    ((124, 124), {"references": (P.H3ReferenceInput("picture", "p.png", 1),)}, "参照はクリップごと"),
    ((124, 124), {"width": 100}, "32 の倍数"),
])
def test_refused_before_any_stage(monkeypatch, frames, kw, match):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    with pytest.raises(ValueError, match=match):
        CH.run_chain_h3(pipe, _spec(frames=frames, keep_resident=True, **kw), _progress_into(rec), lambda m: None)
    assert rec.calls == [("release",)] and rec.released == 1   # no stage ran


# --------------------------------------------------------------------------- #
# per-clip references through the REAL reference steps (台帳 §1-109)
# --------------------------------------------------------------------------- #

def _ref_chain_job(monkeypatch, tmp_path, clip_refs, frames=(39, 39, 39), samples=2000, seen=None, decoded=None,
                   negative_prompt="", keep_reference_latents=False, shared_files=False, pipe=None, fail_clip=None,
                   keep_text_conditioning=False, prompts=None, clip_images=(), video_frames=None,
                   te_combined_read=False):
    """``run_chain_h3`` through the REAL ``_encode`` / ``_read_references`` /
    ``_te_references`` / ``_encode_references`` with a stand-in text encoder,
    video encoder, audio encoder and loader (``samples`` long) and video reader
    (as tests/test_h3_engine.py's ``_ref_job``); the denoise (keeping the fixed
    head) and the decode are stubs. 64 x 64. ``clip_refs``: per clip, ``(kind,
    slot, max_sec)`` entries. ``seen`` / ``decoded``: lists to record the denoise
    kwargs / the decode calls into (also readable after a failure).
    ``negative_prompt``: the base's (VSF); the stubbed denoise fills a given
    ``vsf_report`` with the clip's seed. ``keep_reference_latents``: the base's
    (台帳 §1-297). ``shared_files``: every clip's ``(kind, slot)`` names one file
    (the same upload on each card). ``pipe``: a pipeline of an earlier call, to
    run a second job on (its stand-ins stay). ``fail_clip``: the clip whose
    denoise raises. ``builds`` also counts ``video_encodes`` / ``audio_encodes``
    and holds the pipeline (``pipe``). ``keep_text_conditioning``: the base's
    (台帳 §1-298). ``prompts``: the clips' prompts (None = ``clip i``).
    ``clip_images``: per clip, its key frames as ``(frame_idx, path)`` (clips past its
    end have none); the stand-in's conditioning depends on them. ``video_frames``:
    None = the reader's fixed 22 frames; a number = a reference video that long,
    cut as the real reader cuts it (``min(length, num_frames)`` down to 17k + 5).
    ``te_combined_read``: the base's (台帳 1-303 方向 B); the stand-in's ``encode_many``
    records each call in ``builds["many"]`` (the ``te_calls`` entries of its items) and
    appends the items to ``te_calls`` as ``encode`` would; ``builds["te_built"]`` counts
    the text encoders built. Returns
    ``(done, te_calls, encode progress, denoise kwargs per clip, builds)``."""
    import numpy as np
    from PIL import Image
    from test_h3_engine import _a2v_fakes

    from engine_h3 import reference as RM
    from engine_h3 import text_encoder as TE
    from engine_h3 import video_vae as VV

    _wave, audio_calls = _a2v_fakes(monkeypatch, samples=samples)
    te_calls, progress = [], []
    seen = [] if seen is None else seen
    decoded = [] if decoded is None else decoded
    builds = {"video": 0, "video_encodes": 0, "audio_encodes": audio_calls["encode"], "many": [], "te_built": 0}

    class FakeTE:
        def __init__(self, *a, **k):
            builds["te_built"] += 1
            self.read_report = {}

        def encode_many(self, items):
            outs, counts = [], []
            first = len(te_calls)
            for prompt, images, refs in items:
                outs.append(self.encode(prompt, images, refs=refs or None))
                counts.append({k: v for k, v in self.read_report.items()})
            builds["many"].append(te_calls[first:])
            report = {"items": len(items), "read_gib": 1.0, "read_seconds": 0.5, "layers_read": 50,
                      "prefetch_layers": 50, "prefetch_wait_seconds": 0.1, "prefetch_bg_read_seconds": 4.2,
                      "encode_seconds": 1.5, "shared": [], "not_shared": []}
            return outs, counts, report

        def load(self):
            return {}

        def encode(self, prompt, images=(), *, refs=None):
            te_calls.append({"prompt": prompt, "images": len(images),
                             "refs": None if refs is None else [(r.kind, r.slot) for r in refs]})
            self.read_report = {"vision_tokens": 0}
            if refs is not None:
                self.read_report["references"] = [
                    {"kind": r.kind, "slot": r.slot, "vision_tokens": 5 * r.slot} for r in refs if r.kind == "picture"
                ]
            seen_pixels = float(sum(im.getpixel((0, 0))[0] for im in images))
            return torch.full((3, 8), seen_pixels), torch.ones(3, dtype=torch.long)

        def release(self):
            pass

    class FakeVideoEncoder:
        def encode(self, x, tiled=True):
            builds["video_encodes"] += 1
            return torch.zeros((1, 24, 1, x.shape[-2] // 16, x.shape[-1] // 16))

        def encode_clips(self, frames, *, device, tiled=True):
            builds["video_encodes"] += 1
            vt = (int(frames.shape[0]) - 5) // 17 * 5 + 2
            return torch.zeros((1, 24, vt, frames.shape[1] // 16, frames.shape[2] // 16))

    def build_video(cls, *a, **k):
        builds["video"] += 1
        return FakeVideoEncoder()

    def read_video(path, *, num_frames, max_sec=None):
        source, n = 24, 22
        if video_frames is not None:
            source = min(int(video_frames), int(num_frames))
            n = RM.video_frame_count(source)
        info = {"source_size": [64, 32], "size": [64, 32], "source_fps": 24.0, "source_frames": source, "used_frames": n}
        return np.zeros((n, 32, 64, 3), np.uint8), info

    monkeypatch.setattr(TE, "H3TextEncoder", FakeTE)
    monkeypatch.setattr(VV.H3VideoEncoder, "from_file", classmethod(build_video))
    monkeypatch.setattr(RM, "read_reference_video", read_video)
    if pipe is None:
        pipe = P.H3Pipeline(P.H3Paths("t", "te", "vv", "av", "tok"), P.H3LoadOptions(), device="cpu",
                            progress=lambda *a, **k: None, log=lambda m: None)
        pipe._dit_cfg = object()
    builds["pipe"] = pipe
    first_seen = len(seen)

    def denoise(req, h, t, phases, entry, **kw):
        seen.append(kw)
        if fail_clip is not None and len(seen) - first_seen - 1 == fail_clip:
            raise RuntimeError("denoise failed")
        if kw.get("vsf_report") is not None:
            kw["vsf_report"].update({"seed": int(req.seed)})
        video = torch.randn(1, CH_LAT, P.latent_frames(req.num_frames), LH, LW,
                            generator=torch.Generator().manual_seed(int(req.seed)))
        audio = torch.randn(2, CH_AUD, P.audio_latents(req.num_frames))
        for fix, out in ((kw.get("video_fix"), video), (kw.get("audio_fix"), audio)):
            if fix is not None:
                n = sum(1 for v in fix[1] if v == 0.0)
                out[:, :, :n] = fix[0][:, :, :n]
        return video, audio, "on"

    monkeypatch.setattr(pipe, "_denoise", denoise)
    monkeypatch.setattr(pipe, "_decode", lambda req, v, a, entry, **kw: decoded.append(req) or 1)
    monkeypatch.setattr(pipe, "release_resident", lambda: None)
    clips = []
    for i, (n, refs) in enumerate(zip(frames, clip_refs)):
        inputs = []
        for kind, slot, max_sec in refs:
            prefix = "" if shared_files else f"c{i}-"
            path = tmp_path / (f"{prefix}{kind}{slot}.png" if kind == "picture" else f"{prefix}{kind}{slot}.bin")
            if not path.exists():   # written once: the identity of a shared file stays
                if kind == "picture":
                    Image.new("RGB", (128, 64), (90,) * 3).save(path)
                else:
                    path.write_bytes(b"x")
            inputs.append(P.H3ReferenceInput(kind, str(path), slot, max_sec))
        images = tuple(P.H3ImageInput(str(p), f) for f, p in (clip_images[i] if i < len(clip_images) else ()))
        clips.append(CH.H3ChainClipSpec(f"clip {i}" if prompts is None else prompts[i], n,
                                        references=tuple(inputs), images=images))
    base = P.H3GenerateRequest(prompt="p", seed=1, width=64, height=64, num_frames=frames[0], output_path="o.mp4",
                               negative_prompt=negative_prompt, keep_reference_latents=keep_reference_latents,
                               keep_text_conditioning=keep_text_conditioning, te_combined_read=te_combined_read)
    done = CH.run_chain_h3(pipe, CH.H3ChainSpec(base=base, clips=tuple(clips), seed=1),
                           lambda stage, i, total, **kw: progress.append((stage, i, total, kw)), lambda m: None)
    return done, te_calls, [p for p in progress if p[0] == "encode"], seen, builds


def test_chain_clip_references_go_through_the_reference_steps(monkeypatch, tmp_path):
    """Clip 0: a video and a picture reference; clip 1: none (as before); clip 2: an
    audio reference only (no video encoder). Each clip's references reach its own
    text encoder and denoise, next to the fixed head, with the chain's coefficient."""
    clip_refs = [[("video", 1, None), ("picture", 1, None)], [], [("audio", 1, None)]]
    done, te_calls, progress, kw, builds = _ref_chain_job(monkeypatch, tmp_path, clip_refs)
    assert te_calls == [
        {"prompt": "clip 0", "images": 0, "refs": [("picture", 1), ("video", 1)]},
        {"prompt": "clip 1", "images": 0, "refs": None},          # the TE is called as before
        {"prompt": "clip 2", "images": 0, "refs": [("audio", 1)]},
    ]
    assert builds["video"] == 1                                   # clip 0's own; clip 2 has no visual reference
    assert [None if k["refs"] is None else [s.kind for s, _r in k["refs"]] for k in kw] == [
        ["picture", "video"], None, ["audio"]]
    assert all(k["video_inject_clean"] == CH.CHAIN_INJECT_CLEAN == 1.0 for k in kw)
    assert kw[0]["video_fix"] is None and kw[1]["video_fix"] is not None and kw[2]["video_fix"] is not None
    for k in kw:
        for shape, rows in k["refs"] or ():
            assert rows.device.type == "cpu" and rows.dtype == torch.float32 and rows.shape[0] == shape.rows
    # encode: 3 (TE) + 1 (references) = 4 steps for a clip with references, 3 without;
    # the reference step is the last one and carries the clip's position.
    for i, want in enumerate((4, 3, 4)):
        lines = [p for p in progress if p[3]["outer_index"] == i]
        assert {total for _s, _i, total, _k in lines} == {want} and lines[-1][1:3] == (want, want)
    phases = done["h3"]["phases"]["clips"]
    assert [list(p) for p in phases] == [
        ["encode", "reference_encode", "denoise"], ["encode", "denoise"], ["encode", "reference_encode", "denoise"]]
    assert [(r["kind"], r["slot"]) for r in phases[0]["reference_encode"]["references"]] == [("picture", 1), ("video", 1)]
    assert phases[0]["reference_encode"]["references"][0]["vision_tokens"] == 5
    assert [(r["kind"], r["slot"]) for r in phases[2]["reference_encode"]["references"]] == [("audio", 1)]
    clips = done["chain"]["clips"]
    assert [c.get("references") for c in clips] == [
        {"pictures": 1, "videos": 1, "audios": 0}, None, {"pictures": 0, "videos": 0, "audios": 1}]
    assert [list(c["seconds"]) for c in clips] == [
        ["encode", "reference_encode", "denoise"], ["encode", "denoise"], ["encode", "reference_encode", "denoise"]]
    assert list(clips[1]) == ["prompt_sha256", "seconds", "latents_sha256", "head_equals_prev_tail"]
    assert list(clips[0]) == list(clips[1]) + ["references"]
    assert [c["head_equals_prev_tail"] for c in clips] == [None, True, True]
    assert "references" not in done["h3"]                         # the counts are per clip only


def test_chain_without_references_is_as_before(monkeypatch, tmp_path):
    done, te_calls, progress, kw, builds = _ref_chain_job(monkeypatch, tmp_path, [[], []], frames=(124, 39))
    assert [c["refs"] for c in te_calls] == [None, None] and builds["video"] == 0
    assert all(k["refs"] is None for k in kw)
    assert {total for _s, _i, total, _k in progress} == {3}
    assert all(list(p) == ["encode", "denoise"] for p in done["h3"]["phases"]["clips"])
    assert all("references" not in c and set(c["seconds"]) == {"encode", "denoise"} for c in done["chain"]["clips"])


def test_chain_negative_prompt_is_encoded_once(monkeypatch, tmp_path):
    """VSF (台帳 §1-127): the negative prompt goes through the REAL ``_encode`` once,
    on clip 0 (one more encode step there), and every clip's denoise gets those
    hidden states and its own report."""
    done, te_calls, progress, kw, _builds = _ref_chain_job(
        monkeypatch, tmp_path, [[], []], frames=(124, 39), negative_prompt="cars",
    )
    assert [c["prompt"] for c in te_calls] == ["clip 0", "cars", "clip 1"]
    assert te_calls[1] == {"prompt": "cars", "images": 0, "refs": None}   # the negative forward: text only
    assert tuple(kw[0]["negative_hidden"].shape) == (3, 8)
    assert kw[1]["negative_hidden"] is kw[0]["negative_hidden"]           # reused, not encoded again
    assert all(k["vsf_scale"] == 1.5 for k in kw)
    assert isinstance(kw[0]["vsf_report"], dict) and kw[0]["vsf_report"] is not kw[1]["vsf_report"]
    for i, want in enumerate((4, 3)):
        lines = [p for p in progress if p[3]["outer_index"] == i]
        assert {total for _s, _i, total, _k in lines} == {want} and lines[-1][1:3] == (want, want)
    clips = done["chain"]["clips"]
    assert [c["vsf"] for c in clips] == [{"seed": 1}, {"seed": 2}]
    assert list(clips[1]) == ["prompt_sha256", "seconds", "latents_sha256", "head_equals_prev_tail", "vsf"]
    assert "vsf" not in done["h3"]                                        # the reports are per clip only
    phases = done["h3"]["phases"]["clips"]
    assert phases[0]["encode"]["negative_tokens"] == 3 and "te_read_negative" in phases[0]["encode"]
    assert "negative_tokens" not in phases[1]["encode"] and "te_read_negative" not in phases[1]["encode"]


def test_chain_clip_reference_failure_is_that_clips(monkeypatch, tmp_path):
    """A reference that cannot be used (an audio shorter than one latent) is refused
    at its own clip, not read ahead: clip 0 ran, nothing is decoded."""
    seen, decoded = [], []
    with pytest.raises(ValueError, match="参照音声が短すぎます"):
        _ref_chain_job(monkeypatch, tmp_path, [[], [("audio", 1, None)]], frames=(124, 39), samples=640,
                       seen=seen, decoded=decoded)
    assert len(seen) == 1 and seen[0]["refs"] is None     # only clip 0's denoise ran
    assert decoded == []


# --------------------------------------------------------------------------- #
# the text encoder's combined read (te_combined_read, 台帳 1-303 方向 B)
# --------------------------------------------------------------------------- #

def test_chain_combined_reads_every_clip_on_clip_0(monkeypatch, tmp_path):
    """On: one text encoder, on clip 0's turn, every clip's prompt and the negative in one
    ``encode_many``; the later clips get what it made (no text encoder, the same progress
    lines as off); the references are still read at each clip's turn for its encode."""
    clip_refs = [[("picture", 1, None)], [("picture", 1, None), ("audio", 1, None)], []]
    kw = dict(frames=(39, 39, 39), negative_prompt="cars")
    off, off_calls, off_progress, off_kw, _ob = _ref_chain_job(monkeypatch, tmp_path, clip_refs, **kw)
    done, te_calls, progress, den_kw, builds = _ref_chain_job(monkeypatch, tmp_path, clip_refs,
                                                             te_combined_read=True, **kw)
    assert builds["te_built"] == 1
    assert builds["many"] == [[
        {"prompt": "clip 0", "images": 0, "refs": [("picture", 1)]},
        {"prompt": "clip 1", "images": 0, "refs": [("picture", 1), ("audio", 1)]},
        {"prompt": "clip 2", "images": 0, "refs": None},
        {"prompt": "cars", "images": 0, "refs": None},
    ]]
    assert te_calls == builds["many"][0]
    assert progress == off_progress                                       # the same lines, clip by clip
    phases, off_phases = done["h3"]["phases"]["clips"], off["h3"]["phases"]["clips"]
    assert [list(p) for p in phases] == [list(p) for p in off_phases]
    enc = [p["encode"] for p in phases]
    assert "te" in enc[0] and all("te" not in e for e in enc[1:])
    assert enc[0]["te_combined"]["items"] == 4 and all("te_combined" not in e for e in enc[1:])
    assert set(enc[0]) - {"te_combined"} == set(off_phases[0]["encode"])
    # A later clip builds no text encoder: no "te" and no after_load / after_release marks.
    assert [set(e) for e in enc[1:]] == [{k for k in p["encode"] if k != "te" and "_after_" not in k}
                                         for p in off_phases[1:]]
    # te_read: the numbers only, the references' too (the reference step reads them)
    assert enc[1]["te_read"] == {"vision_tokens": 0, "references": [{"kind": "picture", "slot": 1, "vision_tokens": 5}]}
    assert phases[1]["reference_encode"]["references"][0]["vision_tokens"] == 5
    assert "te_read_negative" in enc[0] and "te_cache" not in enc[0]
    assert all(k["negative_hidden"] is den_kw[0]["negative_hidden"] for k in den_kw)
    assert [list(c["seconds"]) for c in done["chain"]["clips"]] == [list(c["seconds"]) for c in off["chain"]["clips"]]
    assert builds["video_encodes"] == _ob["video_encodes"]                # each clip's own reference step


def test_chain_combined_passes_others_then_prepared(monkeypatch, tmp_path):
    """On: clip 0's ``_encode`` gets ``others`` (the later clips), each later clip ``prepared``;
    off: neither (the calls of before)."""
    _done, _te, _p, _kw, builds = _ref_chain_job(monkeypatch, tmp_path, [[], []], frames=(39, 39))
    pipe = builds["pipe"]
    passed = []
    real = pipe._encode
    monkeypatch.setattr(pipe, "_encode", lambda *a, **k: passed.append(k) or real(*a, **k))
    _ref_chain_job(monkeypatch, tmp_path, [[], []], frames=(39, 39), pipe=pipe)
    assert [set(k) for k in passed] == [{"images", "has_cond", "refs"}] * 2
    del passed[:]
    _ref_chain_job(monkeypatch, tmp_path, [[], []], frames=(39, 39), pipe=pipe, te_combined_read=True)
    assert [set(k) for k in passed] == [{"images", "has_cond", "refs", "others"}, {"images", "has_cond", "refs", "prepared"}]
    (other,) = passed[0]["others"]
    assert isinstance(other, P.H3TextItem) and other.prompt == "clip 1" and other.key is None
    assert isinstance(passed[1]["prepared"], P.H3PreparedText) and passed[1]["prepared"].te_cache is None


def test_chain_combined_reads_the_references_ahead(monkeypatch, tmp_path):
    """On: a later clip's reference that cannot be used is refused before clip 0's text
    encoder (with its path): no denoise ran, no text encoder was built. Off it is that
    clip's (test_chain_clip_reference_failure_is_that_clips)."""
    seen, decoded = [], []
    with pytest.raises(ValueError, match="参照音声が短すぎます.*audio1.bin"):
        _ref_chain_job(monkeypatch, tmp_path, [[], [("audio", 1, None)]], frames=(124, 39), samples=640,
                       seen=seen, decoded=decoded, te_combined_read=True)
    assert seen == [] and decoded == []


def test_chain_combined_cache_off_keeps_nothing_also_after_a_failure(monkeypatch, tmp_path):
    """On, cache off: nothing is held after the chain, nor after one that fails on clip 1,
    and the next chain with the cache on misses everywhere."""
    _done, _te, _p, _kw, builds = _ref_chain_job(monkeypatch, tmp_path, [[], [], []], te_combined_read=True)
    pipe = builds["pipe"]
    assert len(pipe._te_conditioning) == 0
    with pytest.raises(RuntimeError, match="denoise failed"):
        _ref_chain_job(monkeypatch, tmp_path, [[], [], []], te_combined_read=True, fail_clip=1, pipe=pipe)
    assert len(pipe._te_conditioning) == 0
    done, _te, _p, _kw, _b = _ref_chain_job(monkeypatch, tmp_path, [[], [], []], te_combined_read=True, pipe=pipe,
                                            keep_text_conditioning=True)
    assert [p["encode"]["te_cache"] for p in done["h3"]["phases"]["clips"]] == [{"positive": "miss"}] * 3


# --------------------------------------------------------------------------- #
# the references' encoded latents kept across clips and jobs (keep_reference_latents, 台帳 §1-297)
# --------------------------------------------------------------------------- #

def _latent_cache(done):
    return [[r.get("latent_cache") for r in p.get("reference_encode", {}).get("references", [])]
            for p in done["h3"]["phases"]["clips"]]


def test_chain_later_clips_hit_the_first_clips_latents(monkeypatch, tmp_path):
    """The same files on every clip: clip 0 encodes them, clips 1 and 2 get its very
    rows (no encode; the video encoder is still built per clip)."""
    refs = [("picture", 1, None), ("video", 1, None), ("audio", 1, None)]
    done, _te, _progress, kw, builds = _ref_chain_job(
        monkeypatch, tmp_path, [refs] * 3, keep_reference_latents=True, shared_files=True,
    )
    assert _latent_cache(done) == [["miss"] * 3, ["hit"] * 3, ["hit"] * 3]
    assert builds["video_encodes"] == 2 and len(builds["audio_encodes"]) == 1
    assert builds["video"] == 3
    for k in kw[1:]:
        assert all(r is r0 for (_s, r), (_s0, r0) in zip(k["refs"], kw[0]["refs"]))
    assert len(builds["pipe"]._ref_latents) == 3
    clips = done["chain"]["clips"]
    assert [c["references"] for c in clips] == [{"pictures": 1, "videos": 1, "audios": 1}] * 3


def test_chain_off_encodes_every_clip_and_keeps_nothing(monkeypatch, tmp_path):
    refs = [("picture", 1, None), ("video", 1, None), ("audio", 1, None)]
    done, _te, _progress, _kw, builds = _ref_chain_job(monkeypatch, tmp_path, [refs] * 3, shared_files=True)
    assert _latent_cache(done) == [[None] * 3] * 3            # no latent_cache key at all
    assert builds["video_encodes"] == 6 and len(builds["audio_encodes"]) == 3
    assert len(builds["pipe"]._ref_latents) == 0


def test_chain_begin_names_every_clips_files(monkeypatch, tmp_path):
    """The next chain's ``begin`` takes the files of all its clips: a picture held by an
    earlier chain's clip 0 is a hit on this chain's clip 1."""
    _done, _te, _p, _kw, builds = _ref_chain_job(
        monkeypatch, tmp_path, [[("picture", 1, None)], []], frames=(39, 39),
        keep_reference_latents=True, shared_files=True,
    )
    pipe = builds["pipe"]
    done, _te, _p, _kw, builds = _ref_chain_job(
        monkeypatch, tmp_path, [[("video", 1, None)], [("picture", 1, None)]], frames=(39, 39),
        keep_reference_latents=True, shared_files=True, pipe=pipe,
    )
    assert _latent_cache(done) == [["miss"], ["hit"]] and builds["video_encodes"] == 1
    assert len(pipe._ref_latents) == 2


def test_chain_failed_clip_drops_what_the_chain_encoded(monkeypatch, tmp_path):
    """A chain that fails on clip 1 is a failed job: the audio its clip 0 encoded is
    dropped, the video an earlier chain left stays; the next chain encodes the audio again."""
    _done, _te, _p, _kw, builds = _ref_chain_job(
        monkeypatch, tmp_path, [[("video", 1, None)]] * 2, frames=(39, 39),
        keep_reference_latents=True, shared_files=True,
    )
    pipe = builds["pipe"]
    refs = [("video", 1, None), ("audio", 1, None)]
    seen = []
    with pytest.raises(RuntimeError, match="denoise failed"):
        _ref_chain_job(monkeypatch, tmp_path, [refs] * 2, frames=(39, 39), keep_reference_latents=True,
                       shared_files=True, pipe=pipe, fail_clip=1, seen=seen)
    assert len(seen) == 2 and len(pipe._ref_latents) == 1
    done, _te, _p, _kw, builds = _ref_chain_job(
        monkeypatch, tmp_path, [refs] * 2, frames=(39, 39), keep_reference_latents=True, shared_files=True, pipe=pipe,
    )
    assert _latent_cache(done) == [["hit", "miss"], ["hit", "hit"]]
    assert builds["video_encodes"] == 0 and len(builds["audio_encodes"]) == 1


# --------------------------------------------------------------------------- #
# the REAL denoise on the tiny DiT (tests/test_h3_engine.py)
# --------------------------------------------------------------------------- #

def test_real_denoise_fixed_rows_are_clean_and_injected_as_is(monkeypatch, tmp_path):
    from test_h3_engine import LAT, _clean_latents, _tiny_denoiser

    from engine_h3.dit import patchify_video

    dit, run = _tiny_denoiser(monkeypatch, tmp_path)
    _clean_a, clean_v = _clean_latents()
    seen_video = []
    real_embed = dit.embed_rows

    def embed(text_refined, audio_rows, video_rows, cond_rows=None, **kw):
        seen_video.append(video_rows.clone())
        return real_embed(text_refined, audio_rows, video_rows, cond_rows=cond_rows, **kw)

    monkeypatch.setattr(dit, "embed_rows", embed)
    per = [0.0, 0.0, 0.0] + [1.0] * 4
    video, _audio, entry = run(video_fix=(clean_v, per), video_inject_clean=1.0)
    # The initial video noise (first draw of seed 11), as the module's own expression at c = 1.0.
    noise = torch.randn((1, LAT, 7, 4, 4), generator=torch.Generator().manual_seed(11), dtype=torch.float32)
    inject = patchify_video(1.0 * clean_v + 0.0 * noise)
    assert len(seen_video) == 3
    for rows in seen_video:
        assert torch.equal(rows[:12], inject[:12])       # frames 0..2 x grid 4: the latents themselves
    assert torch.equal(video[:, :, :3], clean_v[:, :, :3])
    assert not torch.equal(video[:, :, 3], clean_v[:, :, 3])
    assert entry["mask"] == {"video": {"rows": 28, "min": 0.0, "max": 1.0, "inject_clean": 1.0}}


def test_real_denoise_inject_clean_one_keeps_the_time_cap(monkeypatch, tmp_path):
    """The coefficient changes the injected value only: the fixed rows still carry t = 0.999."""
    from test_h3_engine import _clean_latents, _tiny_denoiser

    _dit, run = _tiny_denoiser(monkeypatch, tmp_path)
    _clean_a, clean_v = _clean_latents()
    seen_t = []
    real_time_rows = P.time_rows

    def time_rows(layout, t_v, t_a, device=None, **kw):
        out = real_time_rows(layout, t_v, t_a, device=device, **kw)
        seen_t.append((layout, out[0][out[1]]))
        return out

    monkeypatch.setattr(P, "time_rows", time_rows)
    run(video_fix=(clean_v, [0.0, 0.0, 0.0] + [1.0] * 4), video_inject_clean=1.0)
    assert len(seen_t) == 3
    for layout, t in seen_t:
        assert t[layout.video][:12].tolist() == [float(torch.tensor(0.999))] * 12   # frames 0..2 x grid 4


@pytest.mark.parametrize("key_frames", [(), (22, 38)], ids=["no_key_frame", "key_frames"])
def test_real_denoise_in_a_chain_carries_the_tail(monkeypatch, tmp_path, key_frames):
    """Two clips (22 + 39 frames) through run_chain_h3 with the real denoise: clip 1's
    head is clip 0's whole latent bit for bit, and the decode gets the timeline. Clip
    1's own key frames are condition rows next to that head and leave it as it is."""
    from test_h3_engine import TEXT, _fake_int8, _tiny_pipe_and_dit

    _fake_int8(monkeypatch)
    pipe, dit = _tiny_pipe_and_dit(tmp_path)
    pipe._dit_cfg = dit.cfg
    pipe._resident = {"dit": dit, "cfg": dit.cfg}
    text = torch.randn(5, TEXT, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    decoded = []

    def encode(prompt, phases, images=(), *, has_cond, has_audio=False, refs=None):
        return text, torch.ones(5, dtype=torch.long)

    def decode(req, video, audio, entry, keep=False, source_wave=None):
        decoded.append((req.num_frames, video.clone(), audio.clone(), keep))
        return 1

    monkeypatch.setattr(pipe, "_encode", encode)
    monkeypatch.setattr(pipe, "_encode_image", lambda images, *_a, **_k: torch.ones(len(images) * 4, 96))
    monkeypatch.setattr(pipe, "_decode", decode)
    images = _key_frame_files(tmp_path, key_frames)
    spec = CH.H3ChainSpec(
        base=P.H3GenerateRequest(prompt="p", seed=0, width=64, height=64, num_frames=22, output_path="o.mp4",
                                 num_inference_steps=2, keep_resident=True),
        clips=(CH.H3ChainClipSpec("a", 22), CH.H3ChainClipSpec("b", 39, images=images)), seed=11,
    )
    done = CH.run_chain_h3(pipe, spec, lambda *a, **k: None, lambda m: None)
    assert [c["head_equals_prev_tail"] for c in done["chain"]["clips"]] == [None, True]
    assert [p["denoise"]["sequence"]["cond"] for p in done["h3"]["phases"]["clips"]] == [0, 4 * len(key_frames)]
    frames, video, audio, keep = decoded[0]
    assert frames == 39 and keep is True                  # 22 + 39 - 22
    assert video.shape[2] == 12 and audio.shape[2] == 65  # T'(39) = 12, all of clip 0 is clip 1's head
    assert done["h3"]["phases"]["clips"][1]["denoise"]["mask"]["video"]["inject_clean"] == 1.0
    assert pipe._resident is not None and "dit" in pipe._resident


def test_real_denoise_in_a_chain_with_a_negative_prompt(monkeypatch, tmp_path):
    """VSF (台帳 §1-127) through run_chain_h3 with the real denoise: the negative is
    encoded once, its rows are appended to every clip's text, every clip records
    its own report, and clip 1's head still comes back as clip 0's tail."""
    from test_h3_engine import TEXT, _fake_int8, _tiny_pipe_and_dit

    _fake_int8(monkeypatch)
    pipe, dit = _tiny_pipe_and_dit(tmp_path)
    pipe._dit_cfg = dit.cfg
    pipe._resident = {"dit": dit, "cfg": dit.cfg}
    text = torch.randn(5, TEXT, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    neg = torch.randn(3, TEXT, generator=torch.Generator().manual_seed(8)).to(torch.bfloat16)
    negatives = []

    def encode(prompt, phases, images=(), *, has_cond, has_audio=False, refs=None, negative_prompt=None):
        if negative_prompt is not None:
            negatives.append(negative_prompt)
            return text, torch.ones(5, dtype=torch.long), neg
        return text, torch.ones(5, dtype=torch.long)

    monkeypatch.setattr(pipe, "_encode", encode)
    monkeypatch.setattr(pipe, "_decode", lambda req, video, audio, entry, keep=False, source_wave=None: 1)
    spec = CH.H3ChainSpec(
        base=P.H3GenerateRequest(prompt="p", seed=0, width=64, height=64, num_frames=22, output_path="o.mp4",
                                 num_inference_steps=2, keep_resident=True, negative_prompt="cars", vsf_scale=3.0),
        clips=(CH.H3ChainClipSpec("a", 22), CH.H3ChainClipSpec("b", 39)), seed=11,
    )
    done = CH.run_chain_h3(pipe, spec, lambda *a, **k: None, lambda m: None)
    assert negatives == ["cars"]
    for p in done["h3"]["phases"]["clips"]:
        seq = p["denoise"]["sequence"]
        assert (seq["text"], seq["negative"]) == (5 + 3, 3)
    clips = done["chain"]["clips"]
    for c in clips:
        assert list(c["vsf"]) == ["rows", "scale", "m_neg", "m_text"]
        assert c["vsf"]["rows"] == [5, 8] and c["vsf"]["scale"] == 3.0
    assert [c["head_equals_prev_tail"] for c in clips] == [None, True]


def test_real_denoise_in_a_chain_with_references(monkeypatch, tmp_path):
    """Two clips with references (one of each kind, as ``_encode_references`` hands
    them over) through run_chain_h3 with the real denoise: the reference rows are in
    each clip's sequence, clip 1's head still comes back as clip 0's tail bit for
    bit with the chain's coefficient, and the references reach the latents."""
    from test_h3_engine import TEXT, _fake_int8, _tiny_pipe_and_dit, _tiny_refs

    _fake_int8(monkeypatch)
    pipe, dit = _tiny_pipe_and_dit(tmp_path)
    pipe._dit_cfg = dit.cfg
    pipe._resident = {"dit": dit, "cfg": dit.cfg}
    text = torch.randn(5, TEXT, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    calls = []

    def encode(prompt, phases, images=(), *, has_cond, has_audio=False, refs=None):
        return text, torch.ones(5, dtype=torch.long)

    def encode_references(media, entry, index, total, enc, te_refs=()):
        calls.append((len(media), index, total, enc is not None))
        entry["references"] = []
        return _tiny_refs()

    monkeypatch.setattr(pipe, "_encode", encode)
    monkeypatch.setattr(pipe, "_decode", lambda req, video, audio, entry, keep=False, source_wave=None: 1)
    monkeypatch.setattr(pipe, "_read_references", lambda req: [{"kind": r.kind} for r in req.references])
    monkeypatch.setattr(pipe, "_te_references", lambda media: [])
    monkeypatch.setattr(pipe, "_build_video_encoder", lambda: object())
    monkeypatch.setattr(pipe, "_encode_references", encode_references)
    refs = []
    for kind in ("picture", "video", "audio"):
        path = tmp_path / f"r.{kind}"
        path.write_bytes(b"x")
        refs.append(P.H3ReferenceInput(kind, str(path), 1))

    def run(with_refs):
        clip_refs = tuple(refs) if with_refs else ()
        spec = CH.H3ChainSpec(
            base=P.H3GenerateRequest(prompt="p", seed=0, width=64, height=64, num_frames=22, output_path="o.mp4",
                                     num_inference_steps=2, keep_resident=True),
            clips=(CH.H3ChainClipSpec("a", 22, references=clip_refs), CH.H3ChainClipSpec("b", 39, references=clip_refs)),
            seed=11,
        )
        return CH.run_chain_h3(pipe, spec, lambda *a, **k: None, lambda m: None)

    done = run(True)
    assert calls == [(3, 4, 4, True)] * 2
    clips = done["chain"]["clips"]
    assert [c["head_equals_prev_tail"] for c in clips] == [None, True]
    assert all(c["references"] == {"pictures": 1, "videos": 1, "audios": 1} for c in clips)
    for p in done["h3"]["phases"]["clips"]:
        seq = p["denoise"]["sequence"]
        assert (seq["ref_video"], seq["ref_audio"]) == (4, 6)
    assert done["h3"]["phases"]["clips"][1]["denoise"]["mask"]["video"]["inject_clean"] == 1.0
    plain = run(False)
    assert plain["chain"]["clips"][0]["latents_sha256"] != clips[0]["latents_sha256"]
    assert "ref_video" not in plain["h3"]["phases"]["clips"][0]["denoise"]["sequence"]


# --------------------------------------------------------------------------- #
# video-to-video and the clips' key frames (台帳 §1-121)
# --------------------------------------------------------------------------- #

SRC_SEED = 999


def _source_stubs(monkeypatch, pipe, rec, *, samples=29333, grid=(LH, LW)):
    """The input video's reading (``samples`` of audio; None = a file without audio)
    and ``_encode_source_tail`` as stubs. The stub's latents are seeded with
    SRC_SEED, on ``grid``; its ``freeze_ka`` is the real rule (tests/test_h3_source_tail.py)."""
    import numpy as np

    from engine_h3 import source_audio as SA
    from engine_h3 import source_tail as ST

    def read_tail(path, width, height, frames):
        rec.calls.append(("read_source", path, width, height, frames))
        return np.zeros((frames, height, width, 3), np.uint8), {"source_size": [1920, 1080], "frames_read": frames}

    def load_wave(path, *, keep_samples, read_samples):
        rec.calls.append(("read_source_audio", path, keep_samples, read_samples))
        return torch.zeros(2, samples), {}

    def encode_source_tail(frames, wave, entry, index, total):
        rec.calls.append(("source_encode", tuple(frames.shape), None if wave is None else int(wave.shape[-1]),
                          index, total))
        g = torch.Generator().manual_seed(SRC_SEED)
        context = int(frames.shape[0])
        video = torch.randn(1, CH_LAT, P.latent_frames(context), *grid, generator=g)
        freeze = 0 if wave is None else min(P.audio_latents(context), int(wave.shape[-1]) // 800)
        audio = torch.randn(2, CH_AUD, freeze, generator=g) if freeze else None
        rec.source_latents = (video, audio)
        entry.update(frames_read=int(frames.shape[0]), freeze_ka=freeze, source_had_audio=wave is not None)
        pipe._progress("encode", index, total)
        return video, audio

    monkeypatch.setattr(ST, "read_source_tail", read_tail)
    monkeypatch.setattr(ST, "has_audio_stream", lambda path: samples is not None)
    monkeypatch.setattr(SA, "load_source_waveform", load_wave)
    monkeypatch.setattr(pipe, "_encode_source_tail", encode_source_tail)


def _v2v_spec(frames=(56, 39), context=22, **kw):
    spec = _spec(frames=frames, **kw)
    spec.source = CH.H3ChainSource(path="in/tail.mp4", context_frames=context)
    return spec


#: The chain's v2v block: the layout's six keys, then the run's (the LTX chain's sixteen).
GOLDEN_V2V_KEYS = [
    "source_context_px", "n_ctx_v", "n_ctx_a", "trim_px", "v2v_context_junction_px", "new_frames_px",
    "context_frames", "freeze_ka", "trimmed_px", "trimmed_audio_samples", "audio_fade_in_samples",
    "source_had_audio", "audio_head_frozen", "decoded_frames_px", "audio_handle_filename", "handle_context_seconds",
]


def test_v2v_with_a_negative_prompt_counts_the_step_on_clip_0(monkeypatch):
    """VSF (台帳 §1-127): clip 0's negative encode is the 4th step, the input video's
    encode the 5th; clip 1 encodes no negative and has no extra step."""
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _source_stubs(monkeypatch, pipe, rec)
    done = CH.run_chain_h3(pipe, _v2v_spec(keep_resident=True, negative_prompt="cars"), _progress_into(rec),
                           lambda m: None)
    assert rec.negatives == ["cars"]
    src = [c for c in rec.calls if c[0] == "source_encode"]
    assert len(src) == 1 and src[0][3:] == (5, 5)
    clip0 = [p for p in rec.progress if p[0] == "encode" and p[3]["outer_index"] == 0]
    clip1 = [p for p in rec.progress if p[0] == "encode" and p[3]["outer_index"] == 1]
    assert clip0[-1][1:3] == (5, 5)
    assert {total for _s, _i, total, _k in clip1} == {3} and clip1[-1][1:3] == (3, 3)
    den = [c for c in rec.calls if c[0] == "denoise"]
    assert den[1][2]["negative_hidden"] is den[0][2]["negative_hidden"]
    assert [c["vsf"] for c in done["chain"]["clips"]] == [{}, {}]   # the stub fills no report
    assert [c["head_equals_prev_tail"] for c in done["chain"]["clips"]] == [True, True]


def test_carry_fix_without_audio_gives_no_audio_fix():
    pv = torch.randn(1, CH_LAT, 7, LH, LW)
    (cv, per_v), audio_fix = CH.carry_fix(pv, None, 17, 93, 7, 0)
    assert audio_fix is None
    assert torch.equal(cv[:, :, :7], pv) and per_v == [0.0] * 7 + [1.0] * 10


def test_v2v_source_is_clip_0s_fixed_head(monkeypatch):
    rec = _Recorder()
    pipe, original = _stub_pipe(monkeypatch, rec)
    _source_stubs(monkeypatch, pipe, rec)
    done = CH.run_chain_h3(pipe, _v2v_spec(keep_resident=True), _progress_into(rec), lambda m: None)
    layout = compute_h3_chain_layout([56, 39], source_video=True)

    kinds = [c[0] for c in rec.calls]
    # The tail (and its audio) is read before any model; its encode follows clip 0's text encoder.
    assert kinds == ["read_source", "read_source_audio", "encode", "source_encode", "denoise",
                     "encode", "denoise", "decode"]
    assert rec.calls[0] == ("read_source", "in/tail.mp4", 96, 64, 22)
    assert rec.calls[1] == ("read_source_audio", "in/tail.mp4", 1, 37 * 800)
    enc = [c for c in rec.calls if c[0] == "encode"]
    assert [c[3] for c in enc] == [True, False]              # clip 0 counts the VAE step
    assert rec.calls[3] == ("source_encode", (22, 64, 96, 3), 29333, 4, 4)

    # Clip 0's fixed head is the input video's latents: all 7 video, 36 audio (floor).
    src_v, src_a = rec.source_latents
    den = [c for c in rec.calls if c[0] == "denoise"]
    (cv0, per_v0), (ca0, per_a0) = den[0][2]["video_fix"], den[0][2]["audio_fix"]
    assert torch.equal(cv0[:, :, :7], src_v) and bool((cv0[:, :, 7:] == 0).all())
    assert torch.equal(ca0[:, :, :36], src_a) and bool((ca0[:, :, 36:] == 0).all())
    assert per_v0 == [0.0] * 7 + [1.0] * 10 and per_a0 == [0.0] * 36 + [1.0] * (93 - 36)
    assert den[0][2]["video_inject_clean"] == 1.0
    # Clip 1: as before, from clip 0's output.
    assert len([v for v in den[1][2]["video_fix"][1] if v == 0.0]) == 7
    assert [c["head_equals_prev_tail"] for c in done["chain"]["clips"]] == [True, True]

    # The decode: the whole timeline, trimmed by 22, with the handle beside the mp4.
    dec = next(c for c in rec.calls if c[0] == "decode")
    assert dec[1].num_frames == layout.total_frames == 73
    assert dec[5] == {"trim_head": 22, "handle_path": str(__import__("pathlib").Path("out/chain_audio_handle.wav"))}

    # Progress: clip 0's encode counts 4 steps, the source encode being the 4th.
    clip0 = [p for p in rec.progress if p[0] == "encode" and p[3]["outer_index"] == 0]
    clip1 = [p for p in rec.progress if p[0] == "encode" and p[3]["outer_index"] == 1]
    assert clip0[-1][1:3] == (4, 4) and clip1[-1][1:3] == (3, 3)
    assert pipe._progress is original

    # done: num_frames is the timeline's; chain = the plain keys, then v2v.
    assert done["num_frames"] == 73 and done["images_used"] == 0
    chain = done["chain"]
    plain = layout.to_dict()
    v2v_layout = plain.pop("v2v")
    assert list(chain) == list(plain) + ["seeds", "clips", "h3", "v2v"]
    assert {k: chain[k] for k in plain} == plain
    assert list(chain["v2v"]) == GOLDEN_V2V_KEYS
    assert chain["v2v"] == {
        **v2v_layout, "context_frames": 22, "freeze_ka": 36, "trimmed_px": 22, "trimmed_audio_samples": 29333,
        "audio_fade_in_samples": 960, "source_had_audio": True, "audio_head_frozen": True,
        "decoded_frames_px": 73, "audio_handle_filename": "chain_audio_handle.wav",
        "handle_context_seconds": round(22 / 24, 6),
    }
    assert v2v_layout == {"source_context_px": 22, "n_ctx_v": 7, "n_ctx_a": 37, "trim_px": 22,
                          "v2v_context_junction_px": 21, "new_frames_px": 51}
    assert list(chain["clips"][0]["seconds"]) == ["encode", "source_encode", "denoise"]
    assert list(chain["clips"][1]["seconds"]) == ["encode", "denoise"]
    assert list(done["h3"]["phases"]["clips"][0]) == ["encode", "source_encode", "denoise"]


@pytest.mark.parametrize("context, overlap, frames, samples, n_v, n_a, freeze, k, kas, total", [
    (73, 39, (90, 56, 56), 97333, 22, 122, 121, 12, (65, 65), 124),
    (22, 5, (39, 22, 22), 29333, 7, 37, 36, 2, (8, 9), 73),
])
def test_real_denoise_v2v_context_and_overlap_each_in_its_place(monkeypatch, tmp_path, context, overlap, frames, samples,
                                                                n_v, n_a, freeze, k, kas, total):
    """A context C unlike the overlap O, through run_chain_h3 with the REAL denoise on the tiny
    DiT: clip 0's fixed head is C long, every later clip's O; the trim, the handle and the
    records are C's."""
    from test_h3_engine import TEXT, _fake_int8, _tiny_pipe_and_dit

    _fake_int8(monkeypatch)
    pipe, dit = _tiny_pipe_and_dit(tmp_path)
    pipe._dit_cfg = dit.cfg
    pipe._resident = {"dit": dit, "cfg": dit.cfg}
    text = torch.randn(5, TEXT, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    rec = _Recorder()
    fixes, decoded = [], []
    real_denoise = pipe._denoise

    def encode(prompt, phases, images=(), *, has_cond, has_audio=False, refs=None):
        return text, torch.ones(5, dtype=torch.long)

    def denoise(*args, **kw):
        fixes.append((kw["video_fix"], kw["audio_fix"]))
        return real_denoise(*args, **kw)

    def decode(req, video, audio, entry, keep=False, source_wave=None, *, trim_head, handle_path):
        decoded.append((video.clone(), audio.clone(), trim_head, handle_path))
        entry.update(frames=req.num_frames - trim_head, decoded_frames=req.num_frames, trimmed_frames=trim_head,
                     trimmed_audio_samples=samples, audio_fade_in_samples=960, audio_handle="o_audio_handle.wav")
        return 1

    monkeypatch.setattr(pipe, "_encode", encode)
    monkeypatch.setattr(pipe, "_denoise", denoise)
    monkeypatch.setattr(pipe, "_decode", decode)
    _source_stubs(monkeypatch, pipe, rec, samples=samples, grid=(4, 4))
    spec = _v2v_spec(frames=frames, context=context, overlap=overlap, width=64, height=64, num_inference_steps=2,
                     keep_resident=True, output_path="o.mp4")
    done = CH.run_chain_h3(pipe, spec, lambda *a, **kw: None, lambda m: None)

    assert rec.calls[:2] == [("read_source", "in/tail.mp4", 64, 64, context),
                             ("read_source_audio", "in/tail.mp4", 1, n_a * 800)]
    src_v, src_a = rec.source_latents
    t_lat, a_lat = [P.latent_frames(f) for f in frames], [P.audio_latents(f) for f in frames]
    ((video, audio, trim, handle),) = decoded
    # Clip 0's head: the input video's C frames, in the fixed rows and in the output.
    (cv, per_v), (ca, per_a) = fixes[0]
    assert per_v == [0.0] * n_v + [1.0] * (t_lat[0] - n_v) and per_a == [0.0] * freeze + [1.0] * (a_lat[0] - freeze)
    assert torch.equal(cv[:, :, :n_v], src_v) and torch.equal(ca[:, :, :freeze], src_a)
    assert torch.equal(video[:, :, :n_v], src_v) and torch.equal(audio[:, :, :freeze], src_a)
    # Every later clip's head: the timeline's last O frames so far.
    at_v, at_a = t_lat[0], a_lat[0]
    for i, ka in enumerate(kas, start=1):
        (cv, per_v), (ca, per_a) = fixes[i]
        assert per_v == [0.0] * k + [1.0] * (t_lat[i] - k) and per_a == [0.0] * ka + [1.0] * (a_lat[i] - ka)
        assert torch.equal(cv[:, :, :k], video[:, :, at_v - k:at_v])
        assert torch.equal(ca[:, :, :ka], audio[:, :, at_a - ka:at_a])
        at_v, at_a = at_v + t_lat[i] - k, at_a + a_lat[i] - ka
    assert (video.shape[2], audio.shape[2]) == (at_v, at_a)
    # The trim, the handle and the records.
    assert trim == context and handle.endswith("o_audio_handle.wav")
    assert done["num_frames"] == total
    chain = done["chain"]
    assert [c["head_equals_prev_tail"] for c in chain["clips"]] == [True, True, True]
    assert (chain["overlap_frames"], chain["overlap_latents"], chain["audio_overlap_latents"]) == (overlap, k, list(kas))
    assert chain["h3"]["overlap_frames"] == overlap
    v2v = chain["v2v"]
    assert {name: v2v[name] for name in (
        "source_context_px", "n_ctx_v", "n_ctx_a", "trim_px", "new_frames_px", "context_frames", "freeze_ka",
        "trimmed_px", "decoded_frames_px", "handle_context_seconds",
    )} == {
        "source_context_px": context, "n_ctx_v": n_v, "n_ctx_a": n_a, "trim_px": context,
        "new_frames_px": total - context, "context_frames": context, "freeze_ka": freeze, "trimmed_px": context,
        "decoded_frames_px": total, "handle_context_seconds": round(context / 24, 6),
    }


def test_v2v_single_clip(monkeypatch):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _source_stubs(monkeypatch, pipe, rec)
    done = CH.run_chain_h3(pipe, _v2v_spec(frames=(39,)), _progress_into(rec), lambda m: None)
    assert done["num_frames"] == 39 and done["chain"]["v2v"]["new_frames_px"] == 17
    assert [c["head_equals_prev_tail"] for c in done["chain"]["clips"]] == [True]


@pytest.mark.parametrize("samples, freeze", [(None, 0), (500, 0), (20000, 25)])
def test_v2v_without_or_with_short_audio(monkeypatch, samples, freeze):
    """No audio stream: nothing read, no audio head (the audio is generated freely).
    Audio shorter than the context: only the whole hops are frozen (``freeze_ka`` < 37)."""
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _source_stubs(monkeypatch, pipe, rec, samples=samples)
    done = CH.run_chain_h3(pipe, _v2v_spec(), _progress_into(rec), lambda m: None)
    assert ("read_source_audio" in [c[0] for c in rec.calls]) == (samples is not None)
    den = [c for c in rec.calls if c[0] == "denoise"]
    if freeze:
        assert den[0][2]["audio_fix"][1] == [0.0] * freeze + [1.0] * (93 - freeze)
        assert torch.equal(den[0][2]["audio_fix"][0][:, :, :freeze], rec.source_latents[1])
    else:
        assert den[0][2]["audio_fix"] is None
    assert den[0][2]["video_fix"] is not None and den[1][2]["audio_fix"] is not None
    v2v = done["chain"]["v2v"]
    assert (v2v["freeze_ka"], v2v["audio_head_frozen"], v2v["source_had_audio"]) == (
        freeze, freeze > 0, samples is not None)
    assert [c["head_equals_prev_tail"] for c in done["chain"]["clips"]] == [True, True]


def test_v2v_audio_track_without_decodable_samples_is_generated_freely(monkeypatch):
    """An audio stream that yields no sample (it ends before the context window) is not
    a failure: the audio is generated freely, as for a file without audio."""
    from engine_h3 import source_audio as SA

    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _source_stubs(monkeypatch, pipe, rec)

    def no_samples(path, *, keep_samples, read_samples):
        raise ValueError("1 サンプルも読めませんでした")

    monkeypatch.setattr(SA, "load_source_waveform", no_samples)
    logs: list[str] = []
    done = CH.run_chain_h3(pipe, _v2v_spec(), _progress_into(rec), logs.append)
    den = [c for c in rec.calls if c[0] == "denoise"]
    assert den[0][2]["audio_fix"] is None and den[1][2]["audio_fix"] is not None
    v2v = done["chain"]["v2v"]
    assert v2v["source_had_audio"] is False and v2v["freeze_ka"] == 0 and v2v["audio_head_frozen"] is False
    assert any("generating audio freely" in m for m in logs)


def test_v2v_head_that_is_not_the_source_is_refused(monkeypatch):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec, break_head=True)
    _source_stubs(monkeypatch, pipe, rec)
    with pytest.raises(RuntimeError, match="input video's tail"):
        CH.run_chain_h3(pipe, _v2v_spec(), _progress_into(rec), lambda m: None)


def _key_frame_files(tmp_path, frames):
    from PIL import Image

    out = []
    for n in frames:
        path = tmp_path / f"k{n}.png"
        Image.new("RGB", (128, 64), (n % 256,) * 3).save(path)
        out.append(P.H3ImageInput(path=str(path), frame_idx=n))
    return tuple(out)


def _image_stub(monkeypatch, pipe, rec):
    def encode_image(images, entry, index, total, enc=None):
        rec.calls.append(("image_encode", [im.size for im in images], index, total))
        pipe._progress("encode", index, total)
        return torch.ones(len(images) * 4, 96)

    monkeypatch.setattr(pipe, "_encode_image", encode_image)


def test_i2v_clip_0_runs_the_single_jobs_key_frame_steps(monkeypatch, tmp_path):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _image_stub(monkeypatch, pipe, rec)
    images = _key_frame_files(tmp_path, (55, 0, 20))     # any order: sorted by frame
    spec = _spec(frames=(56, 39))
    spec.clips = (dataclasses_replace(spec.clips[0], images=images), spec.clips[1])
    done = CH.run_chain_h3(pipe, spec, _progress_into(rec), lambda m: None)
    kinds = [c[0] for c in rec.calls]
    assert kinds == ["encode", "image_encode", "denoise", "encode", "denoise", "release", "decode", "release"]
    enc = [c for c in rec.calls if c[0] == "encode"]
    assert len(enc[0][2]) == 2 and enc[0][3] is True      # the first and the last frame to the vision tower
    assert enc[1][2] == () and enc[1][3] is False
    assert rec.calls[1] == ("image_encode", [(96, 64)] * 3, 4, 4)
    den = [c for c in rec.calls if c[0] == "denoise"]
    assert den[0][2]["cond_frame_idx"] == [0, 20, 55] and den[0][2]["cond_clean"].shape == (12, 96)
    assert den[0][2]["video_fix"] is None
    assert den[1][2]["cond_clean"] is None and den[1][2]["cond_frame_idx"] == []
    assert done["images_used"] == 3
    clips = done["chain"]["clips"]
    assert list(clips[0]["seconds"]) == ["encode", "image_encode", "denoise"]
    assert [c["head_equals_prev_tail"] for c in clips] == [None, True]
    image_entry = done["h3"]["phases"]["clips"][0]["image_encode"]
    assert image_entry["canvas"] == [96, 64] and image_entry["source_size"] == [[128, 64]] * 3
    assert "v2v" not in done["chain"]
    dec = next(c for c in rec.calls if c[0] == "decode")
    assert dec[5] == {}


def test_i2v_on_a_later_clip_runs_its_steps_next_to_the_fixed_head(monkeypatch, tmp_path):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _image_stub(monkeypatch, pipe, rec)
    spec = _with_images(_spec(frames=(56, 39)), 1, tmp_path, frames=(22, 38))
    done = CH.run_chain_h3(pipe, spec, _progress_into(rec), lambda m: None)
    assert [c[0] for c in rec.calls] == [
        "encode", "denoise", "encode", "image_encode", "denoise", "release", "decode", "release"]
    enc = [c for c in rec.calls if c[0] == "encode"]
    assert [(len(c[2]), c[3]) for c in enc] == [(0, False), (1, True)]   # the last frame to the vision tower
    den = [c[2] for c in rec.calls if c[0] == "denoise"]
    assert [d["cond_frame_idx"] for d in den] == [[], [22, 38]]
    assert den[1]["cond_clean"].shape == (8, 96) and den[1]["video_fix"] is not None
    assert done["images_used"] == 2


def test_i2v_clip_0_with_references_sends_no_vision_images(monkeypatch, tmp_path):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _image_stub(monkeypatch, pipe, rec)
    monkeypatch.setattr(pipe, "_read_references", lambda req: [{"kind": "audio"}] if req.references else [])
    monkeypatch.setattr(pipe, "_te_references", lambda media: [])

    def encode_references(media, entry, index, total, enc, te_refs=()):
        rec.calls.append(("reference_encode", index, total))
        return []

    monkeypatch.setattr(pipe, "_encode_references", encode_references)
    ref_path = tmp_path / "a.wav"
    ref_path.write_bytes(b"x")
    spec = _spec(frames=(56, 39))
    spec.clips = (dataclasses_replace(spec.clips[0], images=_key_frame_files(tmp_path, (0, 55)),
                                      references=(P.H3ReferenceInput("audio", str(ref_path), 1),)), spec.clips[1])
    CH.run_chain_h3(pipe, spec, _progress_into(rec), lambda m: None)
    enc = [c for c in rec.calls if c[0] == "encode"]
    assert enc[0][2] == () and enc[0][3] is True
    assert [c for c in rec.calls if c[0] in ("image_encode", "reference_encode")] == [
        ("image_encode", [(96, 64)] * 2, 4, 5), ("reference_encode", 5, 5)]


def test_i2v_with_a_negative_prompt_counts_the_step_on_clip_0(monkeypatch, tmp_path):
    """VSF (台帳 §1-127): clip 0's negative encode is the 4th step, its key frames'
    encode the 5th; clip 1 encodes no negative and has no extra step."""
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _image_stub(monkeypatch, pipe, rec)
    spec = _spec(frames=(56, 39), negative_prompt="cars")
    spec.clips = (dataclasses_replace(spec.clips[0], images=_key_frame_files(tmp_path, (0, 55))), spec.clips[1])
    done = CH.run_chain_h3(pipe, spec, _progress_into(rec), lambda m: None)
    assert rec.negatives == ["cars"]
    img = [c for c in rec.calls if c[0] == "image_encode"]
    assert len(img) == 1 and img[0][2:] == (5, 5)
    clip0 = [p for p in rec.progress if p[0] == "encode" and p[3]["outer_index"] == 0]
    clip1 = [p for p in rec.progress if p[0] == "encode" and p[3]["outer_index"] == 1]
    assert clip0[-1][1:3] == (5, 5)
    assert {total for _s, _i, total, _k in clip1} == {3} and clip1[-1][1:3] == (3, 3)
    den = [c for c in rec.calls if c[0] == "denoise"]
    assert den[1][2]["negative_hidden"] is den[0][2]["negative_hidden"]
    assert [c["vsf"] for c in done["chain"]["clips"]] == [{}, {}]   # the stub fills no report


def dataclasses_replace(obj, **kw):
    import dataclasses

    return dataclasses.replace(obj, **kw)


def _with_images(spec, i, tmp_path, frames=(0,)):
    clips = list(spec.clips)
    clips[i] = dataclasses_replace(clips[i], images=_key_frame_files(tmp_path, frames))
    spec.clips = tuple(clips)
    return spec


@pytest.mark.parametrize("make, match", [
    (lambda tp: _with_images(_v2v_spec(), 0, tp), "同時には使えません"),
    (lambda tp: _v2v_spec(context=21), r"source_video\.context_frames must be one of 22, 39, 56, 73 .*\(21\)"),
    (lambda tp: _v2v_spec(frames=(22, 39)), r"clips\[0\]: num_frames must be at least 39 \(source context 22"),
    (lambda tp: _v2v_spec(frames=(73, 39), context=73), r"clips\[0\]: num_frames must be at least 90 \(source context 73"),
    (lambda tp: _v2v_spec(frames=()), r"chain needs 1\.\.24 clips \(got 0\)"),
    (lambda tp: _with_images(_spec(frames=(56, 39)), 0, tp, frames=(56,)), "0〜55"),
])
def test_v2v_and_i2v_refused_before_any_stage(monkeypatch, tmp_path, make, match):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _source_stubs(monkeypatch, pipe, rec)
    with pytest.raises(ValueError, match=match):
        CH.run_chain_h3(pipe, make(tmp_path), _progress_into(rec), lambda m: None)
    assert rec.calls == [("release",)]                   # nothing read, no stage ran


# --------------------------------------------------------------------------- #
# retake: the window's head and tail fixed, the middle redrawn (台帳 §1-123)
# --------------------------------------------------------------------------- #

#: A 124-frame window: T' = 37, A = 207, h_a = 36, ts_a = ceil(102 * 5/3) = 170,
#: N = round(124 * 4000/3) = 165333 samples, te_a (whole audio) = 165333 // 800 = 206.
RT_F, RT_T, RT_A, RT_HA, RT_TSA, RT_N, RT_TEA = 124, 37, 207, 36, 170, 165333, 206

#: The retake block: the layout's eight keys (the LTX retake's), then the run's.
GOLDEN_RETAKE_KEYS = [
    "window_px", "head_px", "tail_px", "n_head_v", "n_tail_v", "n_head_a", "n_tail_a", "free_middle_px",
    "audio_strength", "source_had_audio", "audio_frozen", "muxed_original_waveform", "decoded_frames_px",
]


def _retake_stubs(monkeypatch, pipe, rec, *, samples=RT_N):
    """The window's reading (``samples`` of audio; None = a file without audio) and
    ``_encode_source_tail`` as stubs. ``load_source_waveform`` keeps the real rule
    for ``keep_samples`` (a shortfall over 32 samples fails); the encode returns
    T'(F) video latents and ``min(A, N // 800)`` audio ones (the real rule),
    seeded with SRC_SEED."""
    import numpy as np

    from engine_h3 import source_audio as SA
    from engine_h3 import source_tail as ST

    def read_tail(path, width, height, frames):
        rec.calls.append(("read_source", path, width, height, frames))
        return np.zeros((frames, height, width, 3), np.uint8), {"source_size": [1920, 1080], "frames_read": frames}

    def load_wave(path, *, keep_samples, read_samples):
        rec.calls.append(("read_source_audio", path, keep_samples, read_samples))
        n = min(samples, read_samples)
        if n < keep_samples - 32:
            raise ValueError("音声が映像より短いです")
        rec.wave = torch.randn(2, max(n, keep_samples), generator=torch.Generator().manual_seed(5))
        return rec.wave, {}

    def encode_source_tail(frames, wave, entry, index, total):
        n = int(frames.shape[0])
        rec.calls.append(("source_encode", tuple(frames.shape), None if wave is None else int(wave.shape[-1]),
                          index, total))
        g = torch.Generator().manual_seed(SRC_SEED)
        video = torch.randn(1, CH_LAT, P.latent_frames(n), LH, LW, generator=g)
        freeze = 0 if wave is None else min(P.audio_latents(n), int(wave.shape[-1]) // 800)
        audio = torch.randn(2, CH_AUD, freeze, generator=g) if freeze else None
        rec.source_latents = (video, audio)
        entry.update(frames_read=n, freeze_ka=freeze, source_had_audio=wave is not None)
        pipe._progress("encode", index, total)
        return video, audio

    monkeypatch.setattr(ST, "read_source_tail", read_tail)
    monkeypatch.setattr(ST, "has_audio_stream", lambda path: samples is not None)
    monkeypatch.setattr(SA, "load_source_waveform", load_wave)
    monkeypatch.setattr(pipe, "_encode_source_tail", encode_source_tail)


def _retake_spec(frames=(RT_F,), s=0.0, **kw):
    spec = _spec(frames=frames, **kw)
    spec.retake = CH.H3ChainRetake(path="in/_retake_window.mp4", audio_strength=s)
    return spec


@pytest.mark.parametrize("s", [0.0, 0.5, 1.0])
def test_retake_fix_head_and_tail_fixed_middle_at_one_minus_s(s):
    layout = compute_h3_chain_layout([RT_F], retake=True)
    cv = torch.randn(1, CH_LAT, RT_T, LH, LW)
    ca = torch.randn(2, CH_AUD, RT_TEA)
    (fv, per_v), (fa, per_a) = CH.retake_fix(cv, ca, layout, s)
    assert torch.equal(fv, cv) and fv.dtype == torch.float32
    assert per_v == [0.0] * 7 + [1.0] * (RT_T - 14) + [0.0] * 7
    assert tuple(fa.shape) == (2, CH_AUD, RT_A) and fa.dtype == torch.float32
    assert torch.equal(fa[:, :, :RT_TEA], ca) and bool((fa[:, :, RT_TEA:] == 0).all())
    assert per_a == [0.0] * RT_HA + [1.0 - s] * (RT_TSA - RT_HA) + [0.0] * (RT_TEA - RT_TSA) + [1.0] * (RT_A - RT_TEA)
    assert per_a[-1] == 1.0                           # the latent holding the zero padding stays free


def test_retake_fix_without_audio_gives_no_audio_fix():
    layout = compute_h3_chain_layout([73], retake=True)
    (fv, per_v), audio_fix = CH.retake_fix(torch.randn(1, CH_LAT, 22, LH, LW), None, layout, 0.5)
    assert audio_fix is None and per_v == [0.0] * 7 + [1.0] * 8 + [0.0] * 7


@pytest.mark.parametrize("te_a", [100, RT_TSA, 20, 0])
def test_retake_fix_short_audio_freezes_what_was_read(te_a):
    """te_a <= ts_a: no fixed tail, [h_a, te_a) at 1 - s; te_a < h_a: the head is cut there too."""
    layout = compute_h3_chain_layout([RT_F], retake=True)
    _v, (fa, per_a) = CH.retake_fix(torch.randn(1, CH_LAT, RT_T, LH, LW), torch.randn(2, CH_AUD, te_a), layout, 0.5)
    h = min(RT_HA, te_a)
    assert per_a == [0.0] * h + [0.5] * (te_a - h) + [1.0] * (RT_A - te_a)
    assert len(per_a) == RT_A and tuple(fa.shape) == (2, CH_AUD, RT_A)


@pytest.mark.parametrize("s, keep_samples", [(0.0, 1), (0.5, 1), (1.0, RT_N)])
def test_retake_runs_the_window(monkeypatch, s, keep_samples):
    rec = _Recorder()
    pipe, original = _stub_pipe(monkeypatch, rec)
    _retake_stubs(monkeypatch, pipe, rec)
    logs: list[str] = []
    done = CH.run_chain_h3(pipe, _retake_spec(s=s), _progress_into(rec), logs.append)
    layout = compute_h3_chain_layout([RT_F], retake=True)

    kinds = [c[0] for c in rec.calls]
    # The window (and its audio) is read before any model; its encode follows the text encoder.
    assert kinds == ["read_source", "read_source_audio", "encode", "source_encode", "denoise",
                     "release", "decode", "release"]
    assert rec.calls[0] == ("read_source", "in/_retake_window.mp4", 96, 64, RT_F)
    assert rec.calls[1] == ("read_source_audio", "in/_retake_window.mp4", keep_samples, RT_N)
    enc = [c for c in rec.calls if c[0] == "encode"]
    assert enc[0][3] is True                                  # has_cond: the VAE step is counted
    assert rec.calls[3] == ("source_encode", (RT_F, 64, 96, 3), RT_N, 4, 4)

    # The fixed rows: the window's own latents at its head and tail.
    src_v, src_a = rec.source_latents
    den = next(c for c in rec.calls if c[0] == "denoise")
    (cv, per_v), (ca, per_a) = den[2]["video_fix"], den[2]["audio_fix"]
    assert torch.equal(cv, src_v) and per_v == [0.0] * 7 + [1.0] * (RT_T - 14) + [0.0] * 7
    assert torch.equal(ca[:, :, :RT_TEA], src_a)
    assert per_a == [0.0] * RT_HA + [1.0 - s] * (RT_TSA - RT_HA) + [0.0] * (RT_TEA - RT_TSA) + [1.0]
    assert den[2]["video_inject_clean"] == CH.CHAIN_INJECT_CLEAN == 1.0
    assert den[2]["cond_clean"] is None and den[2]["refs"] is None

    # Progress: clip 0's encode counts 4 steps, the window's encode being the 4th.
    # (The stubbed text encoder counts its own 3; the window's step gets encode_steps(has_cond=True).)
    lines = [p for p in rec.progress if p[0] == "encode"]
    assert lines[-1][1:3] == (4, 4) and lines[-1][3] == {"outer_index": 0, "outer_total": 1}
    assert pipe._progress is original

    # The decode: the whole window, untrimmed, the original waveform only at 1.0.
    dec = next(c for c in rec.calls if c[0] == "decode")
    assert dec[1].num_frames == RT_F and dec[5] == {"trim_head": 0}
    if s == 1.0:
        assert dec[6] is rec.wave
    else:
        assert dec[6] is None

    assert done["num_frames"] == RT_F
    chain = done["chain"]
    plain = layout.to_dict()
    retake_layout = plain.pop("retake")
    assert list(chain) == list(plain) + ["seeds", "clips", "h3", "retake"]
    assert {k: chain[k] for k in plain} == plain
    assert list(chain["retake"]) == GOLDEN_RETAKE_KEYS
    assert chain["retake"] == {
        **retake_layout, "n_tail_a": RT_TEA - RT_TSA, "audio_strength": s, "source_had_audio": True,
        "audio_frozen": True, "muxed_original_waveform": s == 1.0, "decoded_frames_px": RT_F,
    }
    assert retake_layout == {"window_px": 124, "head_px": 22, "tail_px": 22, "n_head_v": 7, "n_tail_v": 7,
                             "n_head_a": 36, "n_tail_a": 36, "free_middle_px": [22, 102]}
    assert "v2v" not in chain
    assert [c["head_equals_prev_tail"] for c in chain["clips"]] == [None]
    assert list(chain["clips"][0]["seconds"]) == ["encode", "source_encode", "denoise"]
    assert any("retake: fixed head and tail" in m for m in logs)


def test_retake_with_a_negative_prompt_counts_the_step(monkeypatch):
    """VSF (台帳 §1-127) on a retake: no code of its own, the window's encode is the
    5th step after the negative encode, and the one clip records its report."""
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _retake_stubs(monkeypatch, pipe, rec)
    done = CH.run_chain_h3(pipe, _retake_spec(s=0.5, negative_prompt="cars"), _progress_into(rec), lambda m: None)
    assert rec.negatives == ["cars"]
    assert rec.calls[3] == ("source_encode", (RT_F, 64, 96, 3), RT_N, 5, 5)
    lines = [p for p in rec.progress if p[0] == "encode"]
    assert lines[-1][1:3] == (5, 5)
    den = next(c for c in rec.calls if c[0] == "denoise")
    assert tuple(den[2]["negative_hidden"].shape) == (2, 8) and den[2]["vsf_report"] == {}
    assert done["chain"]["clips"][0]["vsf"] == {}


def test_retake_decoded_frames_are_the_decode_entrys(monkeypatch):
    """``decoded_frames_px`` is the decode's ``frames`` (``trim_head=0`` writes no ``decoded_frames``)."""
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _retake_stubs(monkeypatch, pipe, rec)
    real_decode = pipe._decode

    def decode(req, video, audio, entry, **kw):
        size = real_decode(req, video, audio, entry, **kw)
        entry["frames"] = 123
        assert "decoded_frames" not in entry
        return size

    monkeypatch.setattr(pipe, "_decode", decode)
    done = CH.run_chain_h3(pipe, _retake_spec(), _progress_into(rec), lambda m: None)
    assert done["chain"]["retake"]["decoded_frames_px"] == 123


def test_retake_without_audio_track_at_strength_zero(monkeypatch):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _retake_stubs(monkeypatch, pipe, rec, samples=None)
    done = CH.run_chain_h3(pipe, _retake_spec(s=0.0), _progress_into(rec), lambda m: None)
    assert "read_source_audio" not in [c[0] for c in rec.calls]
    den = next(c for c in rec.calls if c[0] == "denoise")
    assert den[2]["audio_fix"] is None and den[2]["video_fix"] is not None
    dec = next(c for c in rec.calls if c[0] == "decode")
    assert dec[6] is None
    retake = done["chain"]["retake"]
    assert (retake["source_had_audio"], retake["audio_frozen"], retake["muxed_original_waveform"]) == (
        False, False, False)
    assert retake["n_tail_a"] == 0


@pytest.mark.parametrize("s", [0.5, 1.0])
def test_retake_without_audio_track_above_zero_is_refused(monkeypatch, s):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _retake_stubs(monkeypatch, pipe, rec, samples=None)
    with pytest.raises(RuntimeError, match="音声トラックがありません"):
        CH.run_chain_h3(pipe, _retake_spec(s=s), _progress_into(rec), lambda m: None)
    assert [c[0] for c in rec.calls] == ["read_source", "release"]   # no model stage ran


def test_retake_short_audio_at_strength_one_fails(monkeypatch):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _retake_stubs(monkeypatch, pipe, rec, samples=100000)
    with pytest.raises(ValueError, match="音声が映像より短いです"):
        CH.run_chain_h3(pipe, _retake_spec(s=1.0), _progress_into(rec), lambda m: None)
    assert [c[0] for c in rec.calls] == ["read_source", "read_source_audio", "release"]


@pytest.mark.parametrize("samples, te_a", [(100000, 125), (150000, 187), (20000, 25)])
def test_retake_short_audio_below_one_freezes_what_was_read(monkeypatch, samples, te_a):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _retake_stubs(monkeypatch, pipe, rec, samples=samples)
    done = CH.run_chain_h3(pipe, _retake_spec(s=0.5), _progress_into(rec), lambda m: None)
    den = next(c for c in rec.calls if c[0] == "denoise")
    ca, per_a = den[2]["audio_fix"]
    h, ts = min(RT_HA, te_a), min(RT_TSA, te_a)
    assert per_a == [0.0] * h + [0.5] * (ts - h) + [0.0] * (te_a - ts) + [1.0] * (RT_A - te_a)
    assert torch.equal(ca[:, :, :te_a], rec.source_latents[1])
    assert done["chain"]["retake"]["n_tail_a"] == max(0, te_a - RT_TSA)
    assert done["chain"]["retake"]["audio_frozen"] is True


def test_retake_audio_track_without_samples_is_generated_freely(monkeypatch):
    from engine_h3 import source_audio as SA

    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _retake_stubs(monkeypatch, pipe, rec)

    def no_samples(path, *, keep_samples, read_samples):
        raise ValueError("1 サンプルも読めませんでした")

    monkeypatch.setattr(SA, "load_source_waveform", no_samples)
    logs: list[str] = []
    done = CH.run_chain_h3(pipe, _retake_spec(s=0.5), _progress_into(rec), logs.append)
    den = next(c for c in rec.calls if c[0] == "denoise")
    assert den[2]["audio_fix"] is None
    assert done["chain"]["retake"]["source_had_audio"] is False
    assert any("generating audio freely" in m for m in logs)


@pytest.mark.parametrize("where", ["video head", "video tail", "audio head", "audio tail"])
def test_retake_fixed_rows_that_are_not_the_window_are_refused(monkeypatch, where):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _retake_stubs(monkeypatch, pipe, rec)
    stub = pipe._denoise

    def broken(*a, **kw):
        video, audio, used = stub(*a, **kw)
        {"video head": lambda: video[:, :, 0].add_(1.0), "video tail": lambda: video[:, :, -1].add_(1.0),
         "audio head": lambda: audio[:, :, 0].add_(1.0), "audio tail": lambda: audio[:, :, RT_TEA - 1].add_(1.0)}[where]()
        return video, audio, used

    monkeypatch.setattr(pipe, "_denoise", broken)
    with pytest.raises(RuntimeError, match="retake window's fixed head / tail"):
        CH.run_chain_h3(pipe, _retake_spec(s=0.5, keep_resident=True), _progress_into(rec), lambda m: None)
    assert not any(c[0] == "decode" for c in rec.calls) and rec.released == 1


def test_retake_middle_changes_pass_the_self_check(monkeypatch):
    """Only the head and the tail are checked: the redrawn middle (and the audio past te_a) may differ."""
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _retake_stubs(monkeypatch, pipe, rec)
    stub = pipe._denoise

    def middle(*a, **kw):
        video, audio, used = stub(*a, **kw)
        video[:, :, 7:-7] += 1.0
        audio[:, :, RT_HA:RT_TSA] += 1.0
        audio[:, :, RT_TEA:] += 1.0
        return video, audio, used

    monkeypatch.setattr(pipe, "_denoise", middle)
    CH.run_chain_h3(pipe, _retake_spec(s=1.0), _progress_into(rec), lambda m: None)


@pytest.mark.parametrize("make, match", [
    (lambda tp: _with_source(_retake_spec()), "V2V"),
    (lambda tp: _retake_spec(frames=(RT_F, 39)), r"クリップは 1 本です（2 本）"),
    (lambda tp: _with_images(_retake_spec(), 0, tp), "キーフレーム"),
    (lambda tp: _with_refs(_retake_spec(), tp), "参照"),
    (lambda tp: _retake_spec(s=1.5), "0〜1"),
    (lambda tp: _retake_spec(s=-0.1), "0〜1"),
    (lambda tp: _retake_spec(s=float("nan")), "0〜1"),
    (lambda tp: _retake_spec(s=True), "0〜1"),
    (lambda tp: _retake_spec(frames=(56,)), "at least 73"),
    (lambda tp: _retake_spec(frames=(125,)), "17n\\+5"),
])
def test_retake_refused_before_any_stage(monkeypatch, tmp_path, make, match):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _retake_stubs(monkeypatch, pipe, rec)
    with pytest.raises(ValueError, match=match):
        CH.run_chain_h3(pipe, make(tmp_path), _progress_into(rec), lambda m: None)
    assert rec.calls == [("release",)]                   # nothing read, no stage ran


def _with_source(spec):
    spec.source = CH.H3ChainSource(path="in/tail.mp4", context_frames=22)
    return spec


def _with_refs(spec, tmp_path):
    path = tmp_path / "a.wav"
    path.write_bytes(b"x")
    spec.clips = (dataclasses_replace(spec.clips[0], references=(P.H3ReferenceInput("audio", str(path), 1),)),)
    return spec


def test_real_denoise_retake_keeps_head_and_tail(monkeypatch, tmp_path):
    """A 73-frame window through run_chain_h3 with the REAL denoise on the tiny DiT:
    the masks put the head and the tail back bit for bit (the self-check passes),
    the middle is redrawn, and the mask record carries the chain's coefficient."""
    from test_h3_engine import TEXT, _fake_int8, _tiny_pipe_and_dit

    _fake_int8(monkeypatch)
    pipe, dit = _tiny_pipe_and_dit(tmp_path)
    pipe._dit_cfg = dit.cfg
    pipe._resident = {"dit": dit, "cfg": dit.cfg}
    text = torch.randn(5, TEXT, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    rec = _Recorder()
    decoded = []

    def encode(prompt, phases, images=(), *, has_cond, has_audio=False, refs=None):
        return text, torch.ones(5, dtype=torch.long)

    def decode(req, video, audio, entry, keep=False, source_wave=None, **kw):
        decoded.append((video.clone(), audio.clone(), kw))
        entry["frames"] = int(req.num_frames)
        return 1

    monkeypatch.setattr(pipe, "_encode", encode)
    monkeypatch.setattr(pipe, "_decode", decode)
    _retake_stubs(monkeypatch, pipe, rec, samples=97333)
    # 64 x 64: the encode stub's latents must be the tiny DiT's grid (4 x 4 at 16 px).
    from engine_h3 import source_tail as ST

    real_encode = pipe._encode_source_tail

    def encode_window(frames, wave, entry, index, total):
        _v, audio = real_encode(frames, wave, entry, index, total)
        video = torch.randn(1, 24, P.latent_frames(int(frames.shape[0])), 4, 4,
                            generator=torch.Generator().manual_seed(SRC_SEED))
        rec.source_latents = (video, audio)
        return video, audio

    monkeypatch.setattr(pipe, "_encode_source_tail", encode_window)
    assert ST.has_audio_stream("x") is True
    spec = CH.H3ChainSpec(
        base=P.H3GenerateRequest(prompt="p", seed=0, width=64, height=64, num_frames=73, output_path="o.mp4",
                                 num_inference_steps=2, keep_resident=True),
        clips=(CH.H3ChainClipSpec("a", 73),), seed=11,
        retake=CH.H3ChainRetake(path="w.mp4", audio_strength=0.5),
    )
    done = CH.run_chain_h3(pipe, spec, lambda *a, **k: None, lambda m: None)
    video, audio, kw = decoded[0]
    src_v, src_a = rec.source_latents
    assert kw == {"trim_head": 0}
    assert tuple(video.shape) == (1, 24, 22, 4, 4) and tuple(audio.shape) == (2, 32, 122)
    assert torch.equal(video[:, :, :7], src_v[:, :, :7]) and torch.equal(video[:, :, -7:], src_v[:, :, -7:])
    assert not torch.equal(video[:, :, 7:-7], src_v[:, :, 7:-7])
    # te_a = min(122, 97333 // 800) = 121; h_a = 36, ts_a = ceil(51 * 5/3) = 85.
    assert int(src_a.shape[2]) == 121
    assert torch.equal(audio[:, :, :36], src_a[:, :, :36]) and torch.equal(audio[:, :, 85:121], src_a[:, :, 85:121])
    assert not torch.equal(audio[:, :, 36:85], src_a[:, :, 36:85])
    assert done["h3"]["phases"]["clips"][0]["denoise"]["mask"]["video"]["inject_clean"] == 1.0
    assert done["chain"]["retake"]["n_tail_a"] == 36


# --------------------------------------------------------------------------- #
# a clip's own A2V source audio (台帳 §1-120)
# --------------------------------------------------------------------------- #


def test_clip_audio_a2v_fix_without_a_head_is_the_a2v_latents():
    clean = torch.randn(2, CH_AUD, 65)
    out, per = CH.clip_audio_a2v_fix(None, clean, 0, 0.5)
    assert torch.equal(out, clean) and out.dtype == torch.float32
    assert per == [0.5] * 65


@pytest.mark.parametrize("s", [0.25, 1.0])
def test_clip_audio_a2v_fix_keeps_the_carried_head(s):
    pv, pa = torch.randn(1, CH_LAT, 37, LH, LW), torch.randn(2, CH_AUD, 377)
    _video_fix, carried = CH.carry_fix(pv, pa, 12, 65, 7, 37)
    clean = torch.randn(2, CH_AUD, 65)
    out, per = CH.clip_audio_a2v_fix(carried, clean, 37, s)
    assert torch.equal(out[:, :, :37], pa[:, :, -37:]) and torch.equal(out[:, :, 37:], clean[:, :, 37:])
    assert per == [0.0] * 37 + [1.0 - s] * 28


def test_clip_audio_a2v_fix_refuses_a_shape_mismatch():
    pv, pa = torch.randn(1, CH_LAT, 37, LH, LW), torch.randn(2, CH_AUD, 377)
    _video_fix, carried = CH.carry_fix(pv, pa, 12, 65, 7, 37)
    with pytest.raises(ValueError):
        CH.clip_audio_a2v_fix(carried, torch.randn(2, CH_AUD, 64), 37, 0.5)
    with pytest.raises(ValueError):
        CH.clip_audio_a2v_fix(None, torch.randn(2, CH_AUD, 65), 3, 0.5)
    with pytest.raises(ValueError):
        CH.clip_audio_a2v_fix(carried, torch.randn(2, CH_AUD, 65), 66, 0.5)
    with pytest.raises(ValueError):
        CH.clip_audio_a2v_fix(None, torch.randn(CH_AUD, 65), 0, 0.5)


def _a2v_stubs(monkeypatch, pipe, rec, *, samples=200000):
    """The clip audio's reading and ``_encode_audio`` as stubs (both logged into
    ``rec.calls``), and ``_encode`` wrapped to log whether ``has_audio`` was passed.
    The encoded latents are seeded with ``1000 + a_lat`` (``rec.a2v_latents``)."""
    from engine_h3 import source_audio as SA

    rec.a2v_latents = []
    rec.encode_kw = []
    stub_encode = pipe._encode

    def load_wave(path, *, keep_samples, read_samples, start_samples=0):
        rec.calls.append(("load", path, keep_samples, read_samples, start_samples))
        return torch.zeros(2, min(samples, read_samples)), {"channels_used": "stereo", "resampler": "pyav"}

    def encode(prompt, phases, images=(), **kw):
        rec.encode_kw.append(dict(kw))
        return stub_encode(prompt, phases, images, **kw)

    def encode_audio(wave, a_lat, entry, index, total):
        rec.calls.append(("audio_encode", int(a_lat), index, total))
        entry["encoded_samples"] = int(wave.shape[1])
        entry["encoder_tensors"] = 134
        z = torch.randn(2, CH_AUD, int(a_lat), generator=torch.Generator().manual_seed(1000 + int(a_lat)))
        rec.a2v_latents.append(z)
        return z

    monkeypatch.setattr(SA, "load_source_waveform", load_wave)
    monkeypatch.setattr(pipe, "_encode", encode)
    monkeypatch.setattr(pipe, "_encode_audio", encode_audio)


def _a2v_spec(tmp_path, frames, audios, **kw):
    """``audios[i]``: ``(strength, offset_frames)`` or None for clip i."""
    wav = tmp_path / "voice.wav"
    wav.write_bytes(b"x")
    clips = tuple(
        CH.H3ChainClipSpec(
            prompt=f"clip {i}", num_frames=f,
            source_audio=None if a is None else CH.H3ChainClipAudio(str(wav), a[0], a[1]),
        )
        for i, (f, a) in enumerate(zip(frames, audios))
    )
    return CH.H3ChainSpec(base=_base(**kw), clips=clips, seed=42), str(wav)


def test_clip_a2v_reads_before_the_text_encoder_and_encodes_last(monkeypatch, tmp_path):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _a2v_stubs(monkeypatch, pipe, rec)
    frames = (124, 124, 124, 124)
    # clip 0 s = 0.5 from 0; clip 1 none; clip 2 s = 0 (read, not encoded); clip 3 s = 1.0
    # from 305 (not a multiple of 3: latent round(508.33) = 508).
    spec, wav = _a2v_spec(tmp_path, frames, [(0.5, 0), None, (0.0, 204), (1.0, 305)], keep_resident=True)
    done = CH.run_chain_h3(pipe, spec, _progress_into(rec), lambda m: None)
    layout = compute_h3_chain_layout(list(frames))
    a_lat = layout.clip_audio_latents[0]
    keep = round(124 * 32000 / 24)
    read = a_lat * 800 + 32000

    kinds = [c[0] for c in rec.calls]
    assert kinds == [
        "load", "encode", "audio_encode", "denoise",
        "encode", "denoise",
        "load", "encode", "denoise",
        "load", "encode", "audio_encode", "denoise",
        "decode",
    ]
    loads = [c for c in rec.calls if c[0] == "load"]
    assert loads == [
        ("load", wav, keep, read, 0),
        ("load", wav, keep, read, 340 * 800),
        ("load", wav, keep, read, 508 * 800),
    ]
    # has_audio is passed only by a clip whose audio is encoded (strength > 0).
    assert ["has_audio" in kw for kw in rec.encode_kw] == [True, False, False, True]
    assert all(kw["has_audio"] is True for kw in rec.encode_kw if "has_audio" in kw)
    # The audio's step is the encode stage's last: 4 of 4 (3 + the audio).
    total = P.encode_steps(has_cond=False, has_audio=True)
    assert [c[2:] for c in rec.calls if c[0] == "audio_encode"] == [(total, total), (total, total)]

    den = [c for c in rec.calls if c[0] == "denoise"]
    # Clip 0: no head, every row 1 - s.
    clean0, per0 = den[0][2]["audio_fix"]
    assert torch.equal(clean0, rec.a2v_latents[0]) and per0 == [0.5] * a_lat
    # Clip 1: as before (carry_fix).
    assert den[1][2]["audio_fix"][1] == [0.0] * layout.audio_overlap_latents[0] + [1.0] * (
        a_lat - layout.audio_overlap_latents[0])
    # Clip 2 (s = 0): nothing encoded, the audio_fix is carry_fix's.
    ka2 = layout.audio_overlap_latents[1]
    assert den[2][2]["audio_fix"][1] == [0.0] * ka2 + [1.0] * (a_lat - ka2)
    assert bool((den[2][2]["audio_fix"][0][:, :, ka2:] == 0).all())
    # Clip 3 (s = 1): the head is the concatenated tail, the rest the A2V latents, all at 0.
    ka3 = layout.audio_overlap_latents[2]
    clean3, per3 = den[3][2]["audio_fix"]
    assert torch.equal(clean3[:, :, ka3:], rec.a2v_latents[1][:, :, ka3:])
    assert per3 == [0.0] * a_lat
    # The video fix and the self-check are unchanged.
    assert [c["head_equals_prev_tail"] for c in done["chain"]["clips"]] == [None, True, True, True]
    # The decode gets clip 3's A2V rows as they were (the stub's finish puts m = 0 rows back).
    dec = next(c for c in rec.calls if c[0] == "decode")
    assert torch.equal(dec[3][:, :, -(a_lat - ka3):], rec.a2v_latents[1][:, :, ka3:])
    assert dec[6] is None   # no original waveform is muxed

    records = done["chain"]["clips"]
    assert "a2v" not in records[1]
    assert records[0]["a2v"] == {
        "mask_value": 0.5, "audio_latents": a_lat, "fixed_head_latents": 0, "start_sample": 0,
        "required_samples": keep, "encoded_samples": read, "channels_used": "stereo", "resampler": "pyav",
        "encoder_tensors": 134, "audio_output": "decoded",
    }
    assert records[2]["a2v"]["encoded_samples"] == 0 and records[2]["a2v"]["encoder_tensors"] is None
    assert records[2]["a2v"]["mask_value"] == 1.0 and records[2]["a2v"]["fixed_head_latents"] == ka2
    assert records[3]["a2v"]["start_sample"] == 508 * 800 and records[3]["a2v"]["mask_value"] == 0.0
    assert [set(r["seconds"]) for r in records] == [
        {"encode", "audio_encode", "denoise"}, {"encode", "denoise"}, {"encode", "denoise"},
        {"encode", "audio_encode", "denoise"},
    ]


def test_a_chain_without_clip_audio_calls_as_before(monkeypatch, tmp_path):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _a2v_stubs(monkeypatch, pipe, rec)
    done = CH.run_chain_h3(pipe, _spec(frames=(124, 39), keep_resident=True), _progress_into(rec), lambda m: None)
    assert [c[0] for c in rec.calls] == ["encode", "denoise", "encode", "denoise", "decode"]
    assert rec.encode_kw == [{"has_cond": False, "refs": []}] * 2
    assert all("a2v" not in c and set(c["seconds"]) == {"encode", "denoise"} for c in done["chain"]["clips"])


def test_clip_a2v_with_references_numbers_the_reference_step_before_the_audio(monkeypatch, tmp_path):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _a2v_stubs(monkeypatch, pipe, rec)
    seen = []

    def encode_references(media, entry, index, total, enc, te_refs=()):
        seen.append((index, total))
        entry["references"] = []
        return []

    monkeypatch.setattr(pipe, "_read_references", lambda req: [{"kind": r.kind} for r in req.references])
    monkeypatch.setattr(pipe, "_te_references", lambda media: [])
    monkeypatch.setattr(pipe, "_encode_references", encode_references)
    ref_path = tmp_path / "r.wav"
    ref_path.write_bytes(b"x")
    ref = P.H3ReferenceInput("audio", str(ref_path), 1)
    spec, _wav = _a2v_spec(tmp_path, (124, 39), [(0.5, 0), None])
    spec = CH.H3ChainSpec(
        base=spec.base, seed=42,
        clips=(dataclasses_replace(spec.clips[0], references=(ref,)), dataclasses_replace(spec.clips[1], references=(ref,))),
    )
    CH.run_chain_h3(pipe, spec, _progress_into(rec), lambda m: None)
    with_audio = P.encode_steps(has_cond=False, has_audio=True, has_refs=True)
    without = P.encode_steps(has_cond=False, has_audio=False, has_refs=True)
    assert seen == [(with_audio - 1, with_audio), (without, without)]
    assert [c[2:] for c in rec.calls if c[0] == "audio_encode"] == [(with_audio, with_audio)]


@pytest.mark.parametrize("make, match", [
    (lambda s, tmp: dataclasses_replace(s, source=CH.H3ChainSource("src.mp4", 22)), "入力動画の続き"),
    (lambda s, tmp: dataclasses_replace(s, clips=s.clips[:1], retake=CH.H3ChainRetake("w.mp4", 0.5)), "Retake"),
    (lambda s, tmp: _with_clip_audio(s, CH.H3ChainClipAudio("", 0.5, 0)), "パスが空"),
    (lambda s, tmp: _with_clip_audio(s, CH.H3ChainClipAudio(str(tmp / "none.wav"), 0.5, 0)), "見つかりません"),
    (lambda s, tmp: _with_clip_audio(s, CH.H3ChainClipAudio(str(tmp / "voice.wav"), 1.5, 0)), "0〜1"),
    (lambda s, tmp: _with_clip_audio(s, CH.H3ChainClipAudio(str(tmp / "voice.wav"), True, 0)), "0〜1"),
    (lambda s, tmp: _with_clip_audio(s, CH.H3ChainClipAudio(str(tmp / "voice.wav"), 0.5, -1)), "offset_frames"),
    (lambda s, tmp: _with_clip_audio(s, CH.H3ChainClipAudio(str(tmp / "voice.wav"), 0.5, True)), "offset_frames"),
])
def test_clip_a2v_refused_before_any_stage(monkeypatch, tmp_path, make, match):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _a2v_stubs(monkeypatch, pipe, rec)
    spec, _wav = _a2v_spec(tmp_path, (124, 39), [(0.5, 0), None], keep_resident=True)
    with pytest.raises(ValueError, match=match):
        CH.run_chain_h3(pipe, make(spec, tmp_path), _progress_into(rec), lambda m: None)
    assert rec.calls == [("release",)]   # no stage ran, nothing was read


def _with_clip_audio(spec, audio):
    return dataclasses_replace(spec, clips=(dataclasses_replace(spec.clips[0], source_audio=audio),) + spec.clips[1:])


@pytest.mark.parametrize("s", [1.0, 0.5])
def test_real_denoise_in_a_chain_with_clip_audio(monkeypatch, tmp_path, s):
    """Two 39-frame clips (S_1 = 17, not a multiple of 3) with their own audio
    through run_chain_h3 with the REAL denoise and ``_encode_audio`` (a stand-in
    encoder): clip 1's head still comes back as the concatenated tail bit for bit,
    and at strength 1.0 every A2V row ends as its clean latent bit for bit."""
    import math
    import types

    from test_h3_engine import TEXT, _fake_int8, _tiny_pipe_and_dit

    from engine_h3 import audio_vae as AV
    from engine_h3 import source_audio as SA

    _fake_int8(monkeypatch)
    pipe, dit = _tiny_pipe_and_dit(tmp_path)
    pipe._dit_cfg = dit.cfg
    pipe._resident = {"dit": dit, "cfg": dit.cfg}
    text = torch.randn(5, TEXT, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    encoded = []
    decoded = []

    class FakeEncoder:
        load_report = types.SimpleNamespace(loaded=134)

        @classmethod
        def from_file(cls, path, *, device):
            return cls()

        def encode(self, w):
            z = torch.randn(2, 32, math.ceil(w.shape[-1] / 800), generator=torch.Generator().manual_seed(9 + len(encoded)))
            encoded.append(z)
            return z

    def encode(prompt, phases, images=(), *, has_cond, has_audio=False, refs=None):
        return text, torch.ones(5, dtype=torch.long)

    def decode(req, video, audio, entry, keep=False, source_wave=None):
        decoded.append(audio.clone())
        return 1

    monkeypatch.setattr(pipe, "_encode", encode)
    monkeypatch.setattr(pipe, "_decode", decode)
    monkeypatch.setattr(AV, "H3AudioEncoder", FakeEncoder, raising=False)
    monkeypatch.setattr(
        SA, "load_source_waveform",
        lambda path, *, keep_samples, read_samples, start_samples=0: (torch.zeros(2, read_samples), {}),
    )
    wav = tmp_path / "voice.wav"
    wav.write_bytes(b"x")
    layout = compute_h3_chain_layout([39, 39])
    assert layout.seam_start_frames == [17] and layout.audio_drift_flags == [False, True]
    spec = CH.H3ChainSpec(
        base=P.H3GenerateRequest(prompt="p", seed=0, width=64, height=64, num_frames=39, output_path="o.mp4",
                                 num_inference_steps=2, keep_resident=True),
        clips=(
            CH.H3ChainClipSpec("a", 39, source_audio=CH.H3ChainClipAudio(str(wav), s, 0)),
            CH.H3ChainClipSpec("b", 39, source_audio=CH.H3ChainClipAudio(str(wav), s, 17)),
        ),
        seed=11,
    )
    done = CH.run_chain_h3(pipe, spec, lambda *a, **k: None, lambda m: None)
    records = done["chain"]["clips"]
    assert [c["head_equals_prev_tail"] for c in records] == [None, True]
    assert records[1]["a2v"]["start_sample"] == 28 * 800   # round(17 * 5/3) = 28
    (audio,) = decoded
    a_lat, ka = layout.clip_audio_latents[1], layout.audio_overlap_latents[0]
    if s == 1.0:
        # Every row of clip 0 and every new row of clip 1 is its A2V clean latent.
        assert torch.equal(audio[:, :, :a_lat], encoded[0][:, :, :a_lat])
        assert torch.equal(audio[:, :, a_lat:], encoded[1][:, :, ka:a_lat])
    else:
        assert not torch.equal(audio[:, :, :a_lat], encoded[0][:, :, :a_lat])


# --------------------------------------------------------------------------- #
# latent anchor: clip 1 on corrected toward clip 0, in the output AND the hand-over (台帳 §1-308)
# --------------------------------------------------------------------------- #

#: A clip record's latent_anchor block (from clip 1 on), and the chain's h3.latent_anchor.
GOLDEN_ANCHOR_CLIP_KEYS = [
    "N", "ramp_end_frame", "gain_raw_min", "gain_raw_max", "gain_min", "gain_max",
    "cap_hits_contrast", "cap_hits_color", "delta_ratio_raw_max", "delta_ratio_max",
    "mu", "sigma", "gain", "delta",
]
GOLDEN_ANCHOR_KEYS = ["formula_version", "settings", "anchor_frames", "anchor_latents", "mu0", "sigma0", "applied"]
CLIP_KEYS = ["prompt_sha256", "seconds", "latents_sha256", "head_equals_prev_tail"]


def _with_anchor(spec, **kw):
    spec.latent_anchor = CH.H3ChainLatentAnchor(**kw)
    return spec


def _with_pi(spec):
    spec.base = dataclasses_replace(spec.base, pi_h3=P.H3PiH3Input(4, "m/pi4.safetensors"))
    return spec


def test_a_v15_chain_hands_its_choice_to_every_clip(monkeypatch):
    """pi-H3 v1.5 (Docs/MINIMAX_H3_DESIGN.md 裁定 118 ③): every clip's request carries the choice
    unchanged, passes the engine's check, and resolves to v15_4steps (not the v1.0 choice of its
    step count). What each clip's denoise then runs (the tag, the sigma lists starting at 1.0) is
    checked on the real denoise in test_h3_pih3_engine.py's
    test_real_pi_h3_v15_chain_runs_every_clip_on_the_choice."""
    import h3_pih3_format as PF

    pi = P.H3PiH3Input(4, "m/pi15_4.safetensors", "v15_4steps")
    spec = _spec(frames=(124, 39, 124))
    spec.base = dataclasses_replace(spec.base, pi_h3=pi)
    monkeypatch.setattr(PF, "model_problems", lambda pi_path, dit_path: [])
    reqs = CH.clip_requests(spec)
    for req in reqs:
        P.validate_request(req, dit_path="t")
    assert [r.pi_h3 for r in reqs] == [pi] * 3
    assert [P.pi_h3_choice(r.pi_h3) for r in reqs] == ["v15_4steps"] * 3


def _anchor_run(monkeypatch, spec):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec, drift=True)
    logs: list[str] = []
    done = CH.run_chain_h3(pipe, spec, _progress_into(rec), logs.append)
    return done, rec, logs


def _expected_clips(rec, settings, n, k=7):
    """Each clip as the chain should hand it on: clip 0 as denoised, later clips corrected
    from what their denoise returned (whose head is already the corrected previous tail)."""
    from engine_h3 import latent_anchor as LA

    raw = rec.videos
    first, last = (0, int(raw[0].shape[2]) - 1) if settings is None else settings
    mu0, sigma0 = LA.anchor_stats(raw[0], first, last)
    corrected = [raw[0]]
    for v in raw[1:]:
        out, _ = LA.apply_latent_anchor(v, mu0, sigma0, strength=1.0, ramp_latents=n, cap_contrast_pct=20,
                                        cap_color_pct=100, frozen=k)
        corrected.append(out)
    return corrected, (mu0, sigma0)


def test_latent_anchor_output_and_hand_over_take_the_corrected_clip(monkeypatch):
    import json

    from engine_h3 import latent_anchor as LA

    frames = (124, 124, 124)
    done, rec, logs = _anchor_run(monkeypatch, _with_anchor(_spec(frames=frames, keep_resident=True)))
    off, rec_off, _logs = _anchor_run(monkeypatch, _spec(frames=frames, keep_resident=True))
    # Defaults: F - 22 = 102, so the ramp ends at 70 (N = 14); the window is clip 0 whole, latents [0, 36].
    corrected, (mu0, sigma0) = _expected_clips(rec, (0, 36), 14)
    raw = rec.videos
    den = [c for c in rec.calls if c[0] == "denoise"]
    k = 7
    # The hand-over: clip 1's head is clip 0's tail (clip 0 is never corrected) ...
    assert torch.equal(den[1][2]["video_fix"][0][:, :, :k], raw[0][:, :, -k:])
    # ... and from clip 2 on the head is the CORRECTED previous tail, not the denoise's own.
    for i in range(1, len(frames) - 1):
        head = den[i + 1][2]["video_fix"][0][:, :, :k]
        assert torch.equal(head, corrected[i][:, :, -k:])
        assert not torch.equal(head, raw[i][:, :, -k:])
    # The output: the decode takes the corrected clips joined.
    dec = next(c for c in rec.calls if c[0] == "decode")
    joined = torch.cat([corrected[0]] + [v[:, :, k:] for v in corrected[1:]], dim=2)
    assert torch.equal(dec[2], joined)
    off_dec = next(c for c in rec_off.calls if c[0] == "decode")
    assert torch.equal(dec[3], off_dec[3])                       # the audio is not corrected
    for i in range(1, len(frames)):
        assert torch.equal(corrected[i][:, :, :k], raw[i][:, :, :k])   # the fixed head, bit for bit
        assert not torch.equal(corrected[i], raw[i])
    # The records.
    clips = done["chain"]["clips"]
    clips_off = off["chain"]["clips"]
    assert [c["head_equals_prev_tail"] for c in clips] == [None, True, True]
    assert [list(c) for c in clips] == [CLIP_KEYS] + [CLIP_KEYS + ["raw_latents_sha256", "latent_anchor"]] * 2
    for i, c in enumerate(clips):
        assert c["latents_sha256"]["video"] == CH.latents_sha256(corrected[i])
        assert c["latents_sha256"]["audio"] == clips_off[i]["latents_sha256"]["audio"]
        if i:
            assert c["raw_latents_sha256"] == {"video": CH.latents_sha256(raw[i])}
            assert c["latents_sha256"]["video"] != c["raw_latents_sha256"]["video"]
    # Clip 0 as without the anchor; clip 1's denoise is the off run's (the same head), so its raw sha is it.
    assert clips[0]["latents_sha256"] == clips_off[0]["latents_sha256"]
    assert clips[1]["raw_latents_sha256"]["video"] == clips_off[1]["latents_sha256"]["video"]
    assert clips[2]["raw_latents_sha256"]["video"] != clips_off[2]["latents_sha256"]["video"]
    for c in clips[1:]:
        block = c["latent_anchor"]
        assert list(block) == GOLDEN_ANCHOR_CLIP_KEYS
        assert (block["N"], block["ramp_end_frame"]) == (14, 70)
        assert all(len(block[name]) == CH_LAT for name in ("mu", "sigma", "gain", "delta"))
        assert all(1 / 1.2 - 1e-6 <= g <= 1.2 + 1e-6 for g in block["gain"])
        assert block["gain_raw_min"] <= block["gain_min"] <= block["gain_max"] <= block["gain_raw_max"]
        assert isinstance(block["cap_hits_contrast"], int) and isinstance(block["cap_hits_color"], int)
    assert clips[2]["latent_anchor"]["cap_hits_contrast"] > 0     # clip 2's drift passes the 20 % cap
    anchor = done["h3"]["latent_anchor"]
    assert list(done["h3"]) == ["phases", "quant_backends", "latent_anchor"]
    assert list(anchor) == GOLDEN_ANCHOR_KEYS
    assert anchor["formula_version"] == 1 and anchor["applied"] is True
    assert anchor["settings"] == {"strength": 1.0, "ramp_end_frame": 70, "anchor_start_frame": 1,
                                  "anchor_end_frame": 124, "cap_contrast_pct": 20, "cap_color_pct": 100}
    assert (anchor["anchor_frames"], anchor["anchor_latents"]) == ([1, 124], [0, 36])
    assert anchor["mu0"] == LA.as_floats(mu0) and anchor["sigma0"] == LA.as_floats(sigma0)
    assert json.loads(json.dumps(done["chain"], allow_nan=False)) == done["chain"]
    assert json.loads(json.dumps(anchor, allow_nan=False)) == anchor
    assert any(line.startswith("chain: latent anchor clip 2: gain [") for line in logs)
    # Off: no new key anywhere.
    assert [list(c) for c in clips_off] == [CLIP_KEYS] * 3
    assert list(off["h3"]) == ["phases", "quant_backends"]
    assert list(off["chain"]) == list(done["chain"])


def test_latent_anchor_window_and_ramp_settings_reach_the_correction(monkeypatch):
    """A window [18, 68] is latents [5, 19] of clip 0; a ramp end of 23 is N = 0 (no ramp)."""
    spec = _with_anchor(_spec(frames=(124, 124, 124), keep_resident=True),
                        ramp_end_frame=23, anchor_start_frame=18, anchor_end_frame=68)
    done, rec, _logs = _anchor_run(monkeypatch, spec)
    corrected, _stats = _expected_clips(rec, (5, 19), 0)
    dec = next(c for c in rec.calls if c[0] == "decode")
    assert torch.equal(dec[2], torch.cat([corrected[0]] + [v[:, :, 7:] for v in corrected[1:]], dim=2))
    anchor = done["h3"]["latent_anchor"]
    assert (anchor["anchor_frames"], anchor["anchor_latents"]) == ([18, 68], [5, 19])
    assert [c["latent_anchor"]["N"] for c in done["chain"]["clips"][1:]] == [0, 0]
    # N = 0: the first new latent is corrected too.
    assert not torch.equal(corrected[1][:, :, 7], rec.videos[1][:, :, 7])


#: ``end`` = the anchor window's last frame (None = the default, clip 0 whole); ``n_v`` = the
#: input video's latents; ``first, last`` = the latents mu0 / sigma0 are read from; ``n`` = the ramp.
@pytest.mark.parametrize("context, overlap, end, n_v, first, last, k, n", [
    (22, 22, None, 7, 7, 36, 7, 14),
    (73, 39, None, 22, 22, 36, 12, 9),
    (73, 22, 85, 22, 22, 24, 7, 14),
])
def test_latent_anchor_on_v2v_skips_the_input_videos_latents(monkeypatch, context, overlap, end, n_v, first, last, k, n):
    """V2V (Docs/MINIMAX_H3_DESIGN.md 裁定 120): clip 0's first latents are the input video's
    encoded tail, so mu0 / sigma0 come from the window's latents past them (the default window
    [1, 124] is latents [0, 36]); ``anchor_frames`` and ``settings`` stay the resolved values."""
    from engine_h3 import latent_anchor as LA

    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec, drift=True)
    _source_stubs(monkeypatch, pipe, rec)
    logs: list[str] = []
    spec = _v2v_spec(frames=(124, 124, 124), context=context, overlap=overlap, keep_resident=True)
    done = CH.run_chain_h3(pipe, _with_anchor(spec, anchor_end_frame=end), _progress_into(rec), logs.append)
    raw = rec.videos
    # Clip 0's head is the input video's latents, not the DiT's.
    assert torch.equal(raw[0][:, :, :n_v], rec.source_latents[0])
    mu0, sigma0 = LA.anchor_stats(raw[0], first, last)
    anchor = done["h3"]["latent_anchor"]
    assert list(anchor) == GOLDEN_ANCHOR_KEYS
    assert (anchor["anchor_frames"], anchor["anchor_latents"]) == ([1, end or 124], [first, last])
    assert anchor["settings"] == {"strength": 1.0, "ramp_end_frame": 70, "anchor_start_frame": 1,
                                  "anchor_end_frame": end or 124, "cap_contrast_pct": 20, "cap_color_pct": 100}
    assert anchor["mu0"] == LA.as_floats(mu0) and anchor["sigma0"] == LA.as_floats(sigma0)
    # The input video's latents would move it.
    assert anchor["mu0"] != LA.as_floats(LA.anchor_stats(raw[0], 0, last)[0])
    assert anchor["applied"] is True
    assert any(f"anchor_latents=[{first}, {last}]" in line for line in logs)
    # The correction took those statistics: the decode joins the clips corrected toward them.
    corrected, _stats = _expected_clips(rec, (first, last), n, k)
    dec = next(c for c in rec.calls if c[0] == "decode")
    assert torch.equal(dec[2], torch.cat([corrected[0]] + [v[:, :, k:] for v in corrected[1:]], dim=2))
    clips = done["chain"]["clips"]
    assert [c["head_equals_prev_tail"] for c in clips] == [True, True, True]
    assert [list(c) for c in clips][1:] == [CLIP_KEYS + ["raw_latents_sha256", "latent_anchor"]] * 2
    assert [c["latent_anchor"]["N"] for c in clips[1:]] == [n, n]


@pytest.mark.parametrize("kw", [{"strength": 0.0}, {"cap_contrast_pct": 0, "cap_color_pct": 0}])
def test_latent_anchor_identity_is_recorded_but_changes_nothing(monkeypatch, kw):
    frames = (124, 124, 124)
    done, rec, _logs = _anchor_run(monkeypatch, _with_anchor(_spec(frames=frames, keep_resident=True), **kw))
    off, rec_off, _logs = _anchor_run(monkeypatch, _spec(frames=frames, keep_resident=True))
    dec = next(c for c in rec.calls if c[0] == "decode")
    off_dec = next(c for c in rec_off.calls if c[0] == "decode")
    assert torch.equal(dec[2], off_dec[2]) and torch.equal(dec[3], off_dec[3])
    clips = done["chain"]["clips"]
    for c, c_off in zip(clips, off["chain"]["clips"]):
        assert c["latents_sha256"] == c_off["latents_sha256"]
    assert all(c["raw_latents_sha256"]["video"] == c["latents_sha256"]["video"] for c in clips[1:])
    anchor = done["h3"]["latent_anchor"]
    assert anchor["applied"] is False and anchor["settings"]["strength"] == kw.get("strength", 1.0)
    assert [list(c) for c in clips] == [CLIP_KEYS] + [CLIP_KEYS + ["raw_latents_sha256", "latent_anchor"]] * 2
    if "cap_color_pct" in kw:
        assert all(c["latent_anchor"]["cap_hits_contrast"] is None and c["latent_anchor"]["cap_hits_color"] is None
                   for c in clips[1:])


@pytest.mark.parametrize("make, match", [
    # the conflicts, in their order: retake, pi-H3 (a plain single clip is the layout's first; an input
    # video is no conflict, 裁定 120: test_latent_anchor_on_v2v_skips_the_input_videos_latents)
    (lambda: _with_anchor(_retake_spec()), r"^latent_anchor cannot be combined with retake$"),
    (lambda: _with_pi(_with_anchor(_retake_spec())), r"^latent_anchor cannot be combined with retake$"),
    (lambda: _with_pi(_with_anchor(_spec(frames=(124, 39)))), r"^latent_anchor cannot be combined with pi-H3"),
    (lambda: _with_anchor(_spec(frames=(124,))), r"^chain needs 2\.\.24 clips \(got 1\)$"),
    # the ranges
    (lambda: _with_anchor(_spec(frames=(124, 56)), ramp_end_frame=35), r"ramp_end_frame must be an integer in 23\.\.34"),
    (lambda: _with_anchor(_spec(frames=(124, 124)), anchor_start_frame=2), r"anchor_start_frame must be 17m\+1"),
    (lambda: _with_anchor(_spec(frames=(124, 124)), anchor_end_frame=50), r"anchor_end_frame must be a multiple of 17"),
    (lambda: _with_anchor(_spec(frames=(39, 39)), anchor_end_frame=34), r"clips\[0\] has 39 frames \(under 56\)"),
    (lambda: _with_anchor(_spec(frames=(124, 124), overlap=39), ramp_end_frame=39),
     r"ramp_end_frame must be an integer in 40\.\.85"),
    (lambda: _with_anchor(_v2v_spec(frames=(124, 124), context=73), anchor_end_frame=68),
     r"anchor_end_frame must be past the input video's 73 context frames \(68\)"),
    (lambda: _with_anchor(_spec(frames=(124, 124)), strength=1.5), r"strength must be a number in 0\.\.1"),
    (lambda: _with_anchor(_spec(frames=(124, 124)), cap_color_pct=201), r"cap_color_pct must be an integer in 0\.\.200"),
    # the layout's own refusals come first, as in the app
    (lambda: _with_anchor(_spec(frames=(124, 22)), ramp_end_frame=70), r"clips\[1\]: num_frames must be at least 39"),
])
def test_latent_anchor_refused_before_any_stage(monkeypatch, make, match):
    rec = _Recorder()
    pipe, _original = _stub_pipe(monkeypatch, rec)
    _source_stubs(monkeypatch, pipe, rec)
    spec = make()
    spec.base = dataclasses_replace(spec.base, keep_resident=True)
    with pytest.raises(ValueError, match=match):
        CH.run_chain_h3(pipe, spec, _progress_into(rec), lambda m: None)
    assert rec.calls == [("release",)]                   # nothing read, no stage ran


def test_latent_anchor_off_spec_is_none():
    assert _spec().latent_anchor is None
    assert CH.H3ChainLatentAnchor() == CH.H3ChainLatentAnchor(None, None, None, None, None, None)
