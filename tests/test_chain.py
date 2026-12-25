"""Generate-chain (clip-concatenation) tests through the REST API (mock backend).

The mock runner renders ONE synthetic full-timeline mp4 + junction metadata
(via chain_math), so the chain endpoint, job layer, and metadata are exercised
end-to-end without a GPU.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


BASE = {
    "prompt": "a serene mountain lake at dawn",
    "width": 384,
    "height": 256,
    "frame_rate": 24.0,
    "num_inference_steps": 8,
    "guidance_scale": 1.0,
    "seed": 123,
    "pipeline": "distilled",
    "overlap_frames": 2,
    "overlap_strength": 0.5,
}


def _run_chain(client, clips, **overrides):
    payload = {**BASE, "clips": clips, **overrides}
    r = client.post("/api/v1/generate/chain", json=payload)
    return r


def test_chain_2clip_completes_single_mp4(client):
    clips = [{"num_frames": 25}, {"num_frames": 25}]
    r = _run_chain(client, clips)
    assert r.status_code == 202, r.text
    body = r.json()
    assert body["num_clips"] == 2
    job_id = body["job_id"]

    jr = client.get(f"/api/v1/jobs/{job_id}")
    assert jr.status_code == 200
    job = jr.json()
    assert job["status"] == "completed", job

    ctx = client.app_context
    out = ctx.config.output_dir / job_id / "output.mp4"
    assert out.exists() and out.stat().st_size > 0

    vid = client.get(f"/api/v1/jobs/{job_id}/video")
    assert vid.status_code == 200
    assert vid.headers["content-type"] == "video/mp4"


def test_chain_3clip_completes(client):
    clips = [{"num_frames": 25}, {"num_frames": 17}, {"num_frames": 17}]
    r = _run_chain(client, clips)
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    job = client.get(f"/api/v1/jobs/{job_id}").json()
    assert job["status"] == "completed", job
    ctx = client.app_context
    meta = json.loads(
        (ctx.config.output_dir / job_id / "metadata.json").read_text(encoding="utf-8")
    )
    assert meta["kind"] == "chain"
    assert meta["chain"]["num_clips"] == 3
    assert meta["chain"]["clip_num_frames"] == [25, 17, 17]
    assert meta["chain"]["architecture"] == "masked_av_latent_concat"


def test_chain_junction_metadata_matches_chain_math(client):
    # Junction indices in metadata must equal the shared chain_math layout, and
    # every junction must be a valid 0-based frame index of the final mp4.
    import chain_math
    from services import video_io

    clips = [{"num_frames": 25}, {"num_frames": 25}, {"num_frames": 25}]
    r = _run_chain(client, clips)
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    job = client.get(f"/api/v1/jobs/{job_id}").json()
    assert job["status"] == "completed", job
    ctx = client.app_context
    meta = json.loads(
        (ctx.config.output_dir / job_id / "metadata.json").read_text(encoding="utf-8")
    )
    layout = chain_math.compute_chain_layout([25, 25, 25], 24.0, kv=BASE["overlap_frames"])
    ch = meta["chain"]
    assert ch["segment_seam_junctions"] == layout.segment_seam_junctions
    assert ch["tile_seam_junctions"] == layout.tile_seam_junctions
    assert ch["all_junctions"] == layout.all_junctions
    assert ch["total_frames"] == layout.total_px

    out = ctx.config.output_dir / job_id / "output.mp4"
    nf = video_io.frame_count(out)
    if nf is not None:
        assert nf == layout.total_px
        for j in layout.all_junctions:
            assert 0 <= j < nf - 1


def test_chain_prompt_propagation(client):
    # clip 0 has no prompt of its own (the shared one alone); clip 1's own
    # prompt is appended to the shared one.
    clips = [
        {"num_frames": 25},
        {"num_frames": 25, "prompt": "the camera pushes in on a red boat"},
    ]
    r = _run_chain(client, clips)
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    job = client.get(f"/api/v1/jobs/{job_id}").json()
    assert job["status"] == "completed", job
    ctx = client.app_context
    meta = json.loads(
        (ctx.config.output_dir / job_id / "metadata.json").read_text(encoding="utf-8")
    )
    req = meta["request"]
    # shared prompt stored; clip 1's own prompt preserved in the clip spec.
    assert req["prompt"] == BASE["prompt"]
    assert req["clips"][0]["prompt"] is None
    assert req["clips"][1]["prompt"] == "the camera pushes in on a red boat"
    # The job record (GET /jobs request) shows the shared prompt too.
    assert job["request"]["prompt"] == BASE["prompt"]

    # Confirm the stage-1 prompt of each clip directly on the model.
    from api.models import GenerateChainRequest

    model = GenerateChainRequest(**{**BASE, "clips": clips})
    assert model.clip_prompt(0) == BASE["prompt"]
    assert model.clip_prompt(1) == (
        "a serene mountain lake at dawn the camera pushes in on a red boat"
    )
    assert model.shared_prompt() == BASE["prompt"]


def test_chain_job_record_prompt_is_shared_even_when_clip0_has_its_own(client):
    # GET /jobs' request.prompt is the chain's shared prompt as sent (not
    # trimmed), never clip 0's stage-1 prompt.
    shared = "  a serene mountain lake at dawn \n"
    clips = [
        {"num_frames": 25, "prompt": "birds lift off the water"},
        {"num_frames": 25},
    ]
    r = _run_chain(client, clips, prompt=shared)
    assert r.status_code == 202, r.text
    job = client.get(f"/api/v1/jobs/{r.json()['job_id']}").json()
    assert job["status"] == "completed", job
    assert job["request"]["prompt"] == shared


def _chain_model(prompt, clip_prompts):
    from api.models import GenerateChainRequest

    clips = [
        {"num_frames": 25} if p is None else {"num_frames": 25, "prompt": p}
        for p in clip_prompts
    ]
    return GenerateChainRequest(**{**BASE, "prompt": prompt, "clips": clips})


def test_chain_clip_prompt_appends_the_clips_own_to_the_shared_prompt():
    model = _chain_model(
        "  a lake at dawn \n",
        [None, "", "   \n ", " mist rolls in\n", "line one\nline two"],
    )
    # No own prompt (absent / empty / whitespace-only) -> the shared one alone.
    assert model.clip_prompt(0) == "a lake at dawn"
    assert model.clip_prompt(1) == "a lake at dawn"
    assert model.clip_prompt(2) == "a lake at dawn"
    # Both ends trimmed, joined by exactly one space.
    assert model.clip_prompt(3) == "a lake at dawn mist rolls in"
    # Inner line breaks are kept.
    assert model.clip_prompt(4) == "a lake at dawn line one\nline two"


def test_chain_shared_prompt_is_trimmed_and_the_record_is_not():
    model = _chain_model("  a lake at dawn \n", ["birds lift off", None])
    assert model.shared_prompt() == "a lake at dawn"
    # The stored record keeps the shared prompt exactly as sent, even when
    # clip 0 has its own prompt.
    assert model.to_clip_request(0).prompt == "  a lake at dawn \n"


def test_chain_whitespace_only_shared_prompt_adds_no_leading_space(client):
    model = _chain_model("   ", ["birds lift off", None])
    assert model.shared_prompt() == ""
    assert model.clip_prompt(0) == "birds lift off"
    assert model.clip_prompt(1) == ""
    # ...and it is not a 422 (no check was added for it).
    r = _run_chain(
        client,
        [{"num_frames": 25, "prompt": "birds lift off"}, {"num_frames": 25}],
        prompt="   ",
    )
    assert r.status_code == 202, r.text


def test_chain_prompts_over_2000_chars_are_accepted(client):
    # No length cap: shared and per-clip prompts (Japanese, line breaks, emoji
    # mixed in) both exceed 2000 characters and the request is still accepted.
    unit = "\u6e56\u306e\u671d\u713c\u3051\nmist rolls in \U0001F305 "
    shared = unit * 200
    clip_prompt = unit * 200
    assert len(shared) > 2000 and len(clip_prompt) > 2000
    clips = [{"num_frames": 25}, {"num_frames": 25, "prompt": clip_prompt}]
    r = _run_chain(client, clips, prompt=shared)
    assert r.status_code == 202, r.text
    # The same request as a model: to_clip_request() (job-creation re-validation)
    # returns for every clip, carrying the shared prompt as sent.
    model = _chain_model(shared, [None, clip_prompt])
    for i in range(len(clips)):
        assert model.to_clip_request(i).prompt == shared


def test_chain_duration_matches_timeline(client):
    # Masked AV-latent chain: total timeline = chain_math geometry (sum of the
    # per-clip video latent frames minus the shared K_v overlaps, back to pixels).
    import chain_math

    clips = [{"num_frames": 25}, {"num_frames": 25}]
    r = _run_chain(client, clips)
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    job = client.get(f"/api/v1/jobs/{job_id}").json()
    assert job["status"] == "completed", job

    layout = chain_math.compute_chain_layout([25, 25], 24.0, kv=BASE["overlap_frames"])
    expected_dur = layout.total_px / 24.0
    assert abs(job["result"]["duration_seconds"] - expected_dur) < 0.01

    # ffprobe the actual mp4 duration to within ~2 frames.
    from services import video_io

    ctx = client.app_context
    out: Path = ctx.config.output_dir / job_id / "output.mp4"
    probed = video_io.probe_duration(out)
    if probed is not None:  # ffprobe present
        assert abs(probed - expected_dur) < (2.0 / 24.0)


def test_chain_with_nag_creates_job(client):
    # Exercises the job_store.create_chain_if_idle -> to_clip_request path: if
    # any nag field were missing from that transcription, clip 0's re-validated
    # GenerateRequest would 500 (nag_enabled True + empty negative_prompt fails
    # its own validator). Job meta request.nag_enabled must read back True.
    clips = [{"num_frames": 25}, {"num_frames": 25}]
    r = _run_chain(
        client, clips,
        nag_enabled=True, negative_prompt="blurry, low quality, distorted",
    )
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    job = client.get(f"/api/v1/jobs/{job_id}").json()
    assert job["status"] == "completed", job
    ctx = client.app_context
    meta = json.loads(
        (ctx.config.output_dir / job_id / "metadata.json").read_text(encoding="utf-8")
    )
    assert meta["request"]["nag_enabled"] is True
    assert meta["request"]["negative_prompt"] == "blurry, low quality, distorted"


def test_chain_to_clip_request_transcribes_nag_fields():
    # Direct regression guard for the to_clip_request transcription (the LIVE
    # path job_store.create_chain_if_idle uses to build JobRecord.request):
    # metadata.json's "request" is chain.model_dump() directly (unaffected by
    # to_clip_request), so it cannot catch an omission here -- this test checks
    # the transcription itself.
    from api.models import GenerateChainRequest

    clips = [{"num_frames": 25}, {"num_frames": 25}]
    model = GenerateChainRequest(**{
        **BASE, "clips": clips,
        "nag_enabled": True, "negative_prompt": "blurry, low quality",
        "nag_scale": 15.0, "nag_tau": 4.0, "nag_alpha": 0.5,
    })
    clip0 = model.to_clip_request(0)
    assert clip0.nag_enabled is True
    assert clip0.negative_prompt == "blurry, low quality"
    assert clip0.nag_scale == 15.0
    assert clip0.nag_tau == 4.0
    assert clip0.nag_alpha == 0.5


def test_chain_to_clip_request_transcribes_vsf_fields():
    # Same direct regression guard as test_chain_to_clip_request_transcribes_nag_fields,
    # for the VSF fields (neg_method/vsf_scale): an omission here would
    # make clip 0's re-validated GenerateRequest silently fall back to the
    # neg_method="nag" default instead of carrying the requested VSF settings.
    from api.models import GenerateChainRequest

    clips = [{"num_frames": 25}, {"num_frames": 25}]
    model = GenerateChainRequest(**{
        **BASE, "clips": clips,
        "nag_enabled": True, "negative_prompt": "blurry, low quality",
        "neg_method": "vsf", "vsf_scale": 3.0,
    })
    clip0 = model.to_clip_request(0)
    assert clip0.neg_method == "vsf"
    assert clip0.vsf_scale == 3.0


def test_chain_busy_returns_409(client):
    from api.models import GenerateRequest

    ctx = client.app_context
    active = GenerateRequest(prompt="busy", width=384, height=256, num_frames=17)
    ctx.job_store.create(active)  # queued -> active

    r = _run_chain(client, [{"num_frames": 25}, {"num_frames": 25}])
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "JOB_BUSY"


def test_chain_rejects_single_clip(client):
    r = _run_chain(client, [{"num_frames": 25}])
    assert r.status_code == 422


def test_chain_accepts_chunked_upsample_flag(client):
    # Opt-in chunked-upsample (ADDITIVE): a chain requesting it is accepted (202)
    # and the flag is recorded in the request metadata.
    clips = [{"num_frames": 25}, {"num_frames": 25}]
    r = _run_chain(client, clips, chunked_upsample=True)
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    job = client.get(f"/api/v1/jobs/{job_id}").json()
    assert job["status"] == "completed", job
    ctx = client.app_context
    meta = json.loads(
        (ctx.config.output_dir / job_id / "metadata.json").read_text(encoding="utf-8")
    )
    assert meta["request"]["chunked_upsample"] is True


def test_chain_chunked_upsample_defaults_false(client):
    # Omitting the flag keeps the existing one-pass path (default False) and still
    # completes exactly as before.
    clips = [{"num_frames": 25}, {"num_frames": 25}]
    r = _run_chain(client, clips)  # flag omitted
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    job = client.get(f"/api/v1/jobs/{job_id}").json()
    assert job["status"] == "completed", job
    ctx = client.app_context
    meta = json.loads(
        (ctx.config.output_dir / job_id / "metadata.json").read_text(encoding="utf-8")
    )
    assert meta["request"]["chunked_upsample"] is False


def test_chain_request_accepts_24_clips():
    # Upper clip-count bound (24-slot UI expansion): the model accepts a full
    # 24-clip chain (small clips stay well under MAX_CHAIN_TOTAL_PIXEL_FRAMES).
    from api.models import GenerateChainRequest

    clips = [{"num_frames": 25} for _ in range(24)]
    model = GenerateChainRequest(**{**BASE, "clips": clips})
    assert len(model.clips) == 24


def test_chain_request_rejects_25_clips():
    # One past the cap -> pydantic max_length validation error.
    import pytest
    from pydantic import ValidationError

    from api.models import GenerateChainRequest

    clips = [{"num_frames": 25} for _ in range(25)]
    with pytest.raises(ValidationError):
        GenerateChainRequest(**{**BASE, "clips": clips})


def test_chain_rejects_bad_frames(client):
    # 24 is not 8n+1.
    r = _run_chain(client, [{"num_frames": 25}, {"num_frames": 24}])
    assert r.status_code == 422
    assert "8n+1" in r.text


def test_chain_rejects_bad_resolution(client):
    r = _run_chain(client, [{"num_frames": 25}, {"num_frames": 25}], width=544)
    assert r.status_code == 422
    assert "multiple of 64" in r.text


def test_chain_rejects_empty_clip_list(client):
    r = _run_chain(client, [])
    assert r.status_code == 422


def test_chain_rejects_overlap_larger_than_clip(client):
    # overlap_frames must be < each non-first clip's stage-1 latent frames.
    # num_frames=9 -> stage1 = (9-1)//8+1 = 2 latent frames; overlap 8 >= 2.
    clips = [{"num_frames": 25}, {"num_frames": 9}]
    r = _run_chain(client, clips, overlap_frames=8)
    assert r.status_code == 422
    assert "overlap_frames" in r.text


@pytest.mark.parametrize("clip", [0, 1])
def test_chain_conditioning_image_missing_404(client, clip):
    clips = [{"num_frames": 25}, {"num_frames": 25}]
    clips[clip]["conditioning_images"] = [{"image_id": "nope", "frame_idx": 0, "strength": 0.8}]
    r = _run_chain(client, clips)
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "IMAGE_NOT_FOUND"


# Keyframe cap / grid on the chain path. The same count cap and LTX's
# RequestRules.normalize_keyframes as the single-shot endpoint, but prefixed
# with "clips[i]: ".


def _upload(client, png_bytes) -> str:
    up = client.post("/api/v1/upload/image", files={"file": ("k.png", png_bytes, "image/png")})
    assert up.status_code == 200, up.text
    return up.json()["image_id"]


def test_chain_rejects_too_many_conditioning_images(client):
    # ELEVEN images on clip 0 exceeds the cap of 10. The count is checked before
    # the ids are looked up, so dummy ids are enough.
    clips = [
        {"num_frames": 49, "conditioning_images": [
            {"image_id": f"image-{i}", "frame_idx": i * 8, "strength": 0.8}
            for i in range(11)
        ]},
        {"num_frames": 25},
    ]
    r = _run_chain(client, clips)
    assert r.status_code == 422
    assert "clips[0]: at most 10" in r.text


def test_chain_rejects_conditioning_images_snapping_into_the_same_frame(client):
    # 10 and 12 both snap to frame 9 -> rejected, and the message says which clip.
    clips = [
        {"num_frames": 49, "conditioning_images": [
            {"image_id": "image-a", "frame_idx": 10, "strength": 0.8},
            {"image_id": "image-b", "frame_idx": 12, "strength": 0.8},
        ]},
        {"num_frames": 25},
    ]
    r = _run_chain(client, clips)
    assert r.status_code == 422
    assert "clips[0]:" in r.text
    assert "both snap to frame 9" in r.text


def test_chain_accepts_ten_conditioning_images_on_clip0(client, png_bytes):
    # The cap itself, on the chain path: 10 real keyframes at 0,8,...,72 inside
    # a 121-frame clip 0 (snapping to 0,1,9,...,65).
    ids = [_upload(client, png_bytes) for _ in range(10)]
    clips = [
        {"num_frames": 121, "conditioning_images": [
            {"image_id": iid, "frame_idx": i * 8, "strength": 0.8}
            for i, iid in enumerate(ids)
        ]},
        {"num_frames": 25},
    ]
    r = _run_chain(client, clips)
    assert r.status_code == 202, r.text


def test_chain_key_frames_of_every_clip_reach_the_runner_and_the_record(client, png_bytes, monkeypatch):
    # The chain schema snaps every clip's keyframes with LTX's rules, which also
    # write the default strength back: metadata.json records 0.8, never null.
    # From clip 1 on, a position in the overlap (BASE's 2 latents = frames 0-8)
    # moves to the frame after it.
    a, b = _upload(client, png_bytes), _upload(client, png_bytes)
    clips = [
        {"num_frames": 49, "conditioning_images": [{"image_id": a, "frame_idx": 10}]},
        {"num_frames": 49, "conditioning_images": [{"image_id": b}, {"image_id": a, "frame_idx": 30}]},
    ]
    runner = client.app_context.pipeline_manager.runner
    real, calls = runner.generate_chain, []
    monkeypatch.setattr(runner, "generate_chain", lambda *args, **kw: calls.append(kw) or real(*args, **kw))
    r = _run_chain(client, clips)
    assert r.status_code == 202, r.text
    path_for = client.app_context.upload_store.path_for
    assert calls[0]["clip_conditioning_paths"] == [[path_for(a)], [path_for(b), path_for(a)]]
    job_id = r.json()["job_id"]
    assert client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "completed"
    meta = json.loads((client.app_context.config.output_dir / job_id / "metadata.json").read_text(encoding="utf-8"))
    assert [
        [(image["frame_idx"], image["strength"]) for image in clip["conditioning_images"]]
        for clip in meta["request"]["clips"]
    ] == [[(9, 0.8)], [(9, 0.8), (25, 0.8)]]


# ─────────────────────────────────────────────────────────────────────────────
# Unequal-length chains (regression for the stage-1 carry init-shape bug).
#
# The engine used to size segment i>0's init latents with ``zeros_like(prev)`` —
# the PREVIOUS segment's frame count — which crashed create_initial_state whenever
# consecutive clips had different num_frames (first surfaced by V2V e2e E2E-B,
# clips [145, 73]). The fix sizes the init tensors from the CURRENT segment's
# latent shape. Every prior chain test used uniform clip lengths, so it stayed
# latent. These tests pin unequal lengths as a first-class, accepted input.
# ─────────────────────────────────────────────────────────────────────────────


def test_chain_unequal_lengths_completes_and_matches_chain_math(client):
    # [145, 73] is the exact E2E-B repro geometry (minus source_video, which the
    # mock backend does not encode). Longer-then-shorter is the direction that
    # crashed: prev segment (145 -> 19 latent) larger than current (73 -> 10).
    import chain_math

    clips = [{"num_frames": 145}, {"num_frames": 73}]
    r = _run_chain(client, clips)
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    job = client.get(f"/api/v1/jobs/{job_id}").json()
    assert job["status"] == "completed", job

    ctx = client.app_context
    meta = json.loads(
        (ctx.config.output_dir / job_id / "metadata.json").read_text(encoding="utf-8")
    )
    layout = chain_math.compute_chain_layout([145, 73], 24.0, kv=BASE["overlap_frames"])
    ch = meta["chain"]
    assert ch["clip_num_frames"] == [145, 73]
    assert ch["total_frames"] == layout.total_px
    assert ch["segment_seam_junctions"] == layout.segment_seam_junctions
    assert ch["all_junctions"] == layout.all_junctions


def test_chain_unequal_lengths_shorter_then_longer(client):
    # [73, 145] — the reverse direction (Gate 2b geometry): current segment
    # larger than prev. Both directions must be accepted and complete.
    import chain_math

    clips = [{"num_frames": 73}, {"num_frames": 145}]
    r = _run_chain(client, clips)
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    job = client.get(f"/api/v1/jobs/{job_id}").json()
    assert job["status"] == "completed", job

    ctx = client.app_context
    meta = json.loads(
        (ctx.config.output_dir / job_id / "metadata.json").read_text(encoding="utf-8")
    )
    layout = chain_math.compute_chain_layout([73, 145], 24.0, kv=BASE["overlap_frames"])
    assert meta["chain"]["clip_num_frames"] == [73, 145]
    assert meta["chain"]["total_frames"] == layout.total_px


def test_chain_carry_always_fits_current_segment():
    """Invariant the engine stage-1 carry relies on: for every inter-clip join the
    frozen carry (K_v video / K_a audio latent frames, copied from the previous
    segment's tail into the current segment's head) fits inside BOTH adjacent
    segments' latent frame counts.

    The video half is guaranteed by the request/geometry guard
    (``overlap_frames < every clip's stage-1 latent frames``). The audio half has
    no separate validator; this test confirms the video guard + geometry implies
    ``ka_list[j] <= min(seg_audio[j], seg_audio[j+1])`` for a broad set of unequal
    configs (including the E2E-B repro and high-fps stress, where audio latent
    frames are scarcest). If this ever fails, an explicit ka guard belongs in
    chain_math (the geometry SoT), not the engine.
    """
    import chain_math

    configs = [
        ([145, 73], 24.0),
        ([73, 145], 24.0),
        ([145, 25, 73], 24.0),
        ([25, 145], 24.0),
        ([25, 33, 33, 33], 60.0),   # min-slack case from the exhaustive scan
        ([9, 9, 9], 60.0),          # shortest legal audio segments, high fps
        ([73, 73], 60.0),
    ]
    for clip_frames, fps in configs:
        for kv in range(1, 9):
            seg_lat = [chain_math.v_latent_frames(f) for f in clip_frames]
            if any(kv >= L for L in seg_lat):   # rejected by the video guard
                continue
            try:
                layout = chain_math.compute_chain_layout(clip_frames, fps, kv=kv)
            except ValueError:
                continue   # geometrically-degenerate config -> 422 before the engine

            for j, ka in enumerate(layout.ka_list):
                assert kv < layout.seg_latent[j] and kv < layout.seg_latent[j + 1], (
                    clip_frames, fps, kv, j, layout.seg_latent
                )
                limit = min(layout.seg_audio[j], layout.seg_audio[j + 1])
                assert ka <= limit, (clip_frames, fps, kv, j, ka, layout.seg_audio)


# --------------------------------------------------------------------------- #
# Characterization: the LTX chain 422 bodies (§1-106, 裁定 85)
#
# The LTX-only numeric checks of the chain schema moved out of the pydantic
# validator into services/engines/ltx/chain_rules.py (applied by
# ``services.engines.validate_chain_for_family`` right after ``reject_chain``).
# Each request below breaks exactly ONE rule, and the WHOLE 422 body (status,
# error.code, error.message, detail[].loc/msg/type) is pinned as it was before
# the move, on both LTX families. The ``kept_*`` rows are checks that stayed in
# the schema; they are pinned the same way.
# --------------------------------------------------------------------------- #

_CHAR_BASE = {
    "prompt": "a lake",
    "width": 384,
    "height": 256,
    "frame_rate": 24.0,
    "num_inference_steps": 8,
    "guidance_scale": 1.0,
    "seed": 1,
    "pipeline": "distilled",
    "overlap_frames": 2,
    "overlap_strength": 0.5,
    "clips": [{"num_frames": 25}, {"num_frames": 25}],
}

# Each case is (overrides, message) or (overrides, message, loc); loc defaults
# to ["body"] (a validator on the request itself).
_CHAR_CASES: dict[str, tuple] = {
    "width_64": ({"width": 352}, "width must be a multiple of 64"),
    "height_64": ({"height": 300}, "height must be a multiple of 64"),
    "distilled_steps": (
        {"num_inference_steps": 4},
        "distilled pipeline requires num_inference_steps=8",
    ),
    "distilled_cfg": ({"guidance_scale": 3.0}, "distilled pipeline requires guidance_scale=1.0"),
    "frames_8n1": (
        {"clips": [{"num_frames": 25}, {"num_frames": 24}]},
        "clips[1].num_frames must be 8n+1",
    ),
    "overlap_latents": (
        {"overlap_frames": 4},
        "overlap_frames (4) must be < clips[0] stage-1 latent frames (4)",
    ),
    "keyframe_two_at_zero": (
        {"clips": [
            {"num_frames": 25, "conditioning_images": [
                {"image_id": "a", "frame_idx": 0}, {"image_id": "b", "frame_idx": 0},
            ]},
            {"num_frames": 25},
        ]},
        "clips[0]: two conditioning images at frame_idx 0 (the start frame can only be set once)",
    ),
    "keyframe_snap_collision": (
        {"clips": [
            {"num_frames": 49, "conditioning_images": [
                {"image_id": "a", "frame_idx": 9}, {"image_id": "b", "frame_idx": 10},
            ]},
            {"num_frames": 25},
        ]},
        "clips[0]: conditioning_images: frame_idx 9 and 10 both snap to frame 9 "
        "(positions must be distinct)",
    ),
    "layout_retake_window": (
        {"clips": [{"num_frames": 49}], "retake": {"video_id": "v", "window_start_sec": 0.0}},
        "retake window (49) must be within [73, 169] for v_tile=22: the whole window is "
        "refined as ONE stage-2 tile (that is the only geometry the both-side freeze was "
        "validated under)",
    ),
    "layout_end_source": (
        {"end_source": {"video_id": "v", "context_frames": 72}},
        "end_context_px (72) leaves the LAST clip no free video latents between its two "
        "frozen ends: the frozen tail band (n_end_v=9) plus the のり代 at its head (K_v=2) "
        "already fill all 4 of that clip's stage-1 latent frames. With two or more clips "
        "the band is the last clip's OWN tail, so that clip must be at least 89 pixel "
        "frames long for this combination. Lengthen the last clip, shorten "
        "context_frames, or lower overlap_frames.",
    ),
    "kept_full_length_clips": (
        {"stage2_window": "full_length"},
        'stage2_window="full_length" requires exactly 1 clip (got 2): the window spans '
        "the WHOLE timeline as one stage-2 tile, which only fits inside the 481-frame "
        "per-clip ceiling when there is a single clip",
    ),
    "kept_v2v_window": (
        {
            "clips": [{"num_frames": 361}],
            "source_video": {"video_id": "v", "context_frames": 145},
            "stage2_window": "high_resolution",
        },
        "source_video.context_frames (145) must be <= 137 when "
        "stage2_window='high_resolution' (a longer frozen head would fill the whole "
        "first stage-2 window, leaving nothing to generate). Shorten context_frames or "
        "choose a wider stage2_window.",
    ),
    # source_video.context_frames (§3.2): the nested SourceVideoSpec checks
    # carry loc ["body", "source_video"]; the clip-0 comparison carries ["body"].
    "v2v_context_min": (
        {"source_video": {"video_id": "v", "context_frames": 17}},
        "source_video.context_frames must be >= 25",
        ["body", "source_video"],
    ),
    "kept_v2v_context_max": (
        {
            "clips": [{"num_frames": 169}, {"num_frames": 25}],
            "source_video": {"video_id": "v", "context_frames": 153},
        },
        "source_video.context_frames must be <= 145 "
        "(the cap is LimitsConfig.v2v_context_frames_max in config.py)",
        ["body", "source_video"],
    ),
    "v2v_context_8n1": (
        {
            "clips": [{"num_frames": 49}, {"num_frames": 25}],
            "source_video": {"video_id": "v", "context_frames": 30},
        },
        "source_video.context_frames must be 8n+1",
        ["body", "source_video"],
    ),
    "v2v_context_vs_clip0": (
        {"source_video": {"video_id": "v", "context_frames": 25}},
        "source_video.context_frames (25) must be < clips[0].num_frames (25) so a NEW "
        "tail remains to generate",
    ),
    "kept_crop": ({"crop_output": {"width": 400, "height": 200}}, "crop_output.width must be <= width"),
    "kept_clip_count": ({"clips": [{"num_frames": 25}]}, "chain requires at least 2 clips"),
    "kept_nag": ({"nag_enabled": True}, "nag_enabled requires a non-empty negative_prompt"),
    "two_keyframes_in_clip1s_overlap": (
        {"overlap_frames": 3, "clips": [
            {"num_frames": 25},
            {"num_frames": 49, "conditioning_images": [
                {"image_id": "a", "frame_idx": 0}, {"image_id": "b", "frame_idx": 9},
            ]},
        ]},
        "clips[1]: conditioning_images: frame_idx 0 and 9 both snap to frame 17 "
        "(positions must be distinct)",
    ),
}


@pytest.mark.parametrize("family", ["LTX23", "LTX25"])
@pytest.mark.parametrize("case", sorted(_CHAR_CASES))
def test_ltx_chain_422_body_is_pinned(three_family_client, family, case):
    client = three_family_client
    if family != "LTX23":
        r = client.post("/api/v1/pipeline/load", json={"base_model": family})
        assert r.status_code == 200, r.text
    overrides, message, *rest = _CHAR_CASES[case]
    loc = rest[0] if rest else ["body"]
    r = client.post("/api/v1/generate/chain", json={**_CHAR_BASE, **overrides})
    assert r.status_code == 422, r.text
    assert r.json() == {
        "error": {
            "code": "VALIDATION_ERROR",
            "message": "Request validation failed",
            "detail": [
                {"loc": loc, "msg": f"Value error, {message}", "type": "value_error"}
            ],
        }
    }
    # Nothing was reserved: a 422 never leaves a job behind.
    assert client.get("/api/v1/jobs").json() == []


@pytest.mark.parametrize("path, extra", [("generate", {"num_frames": 9}), ("generate/chain", {"clips": [{"num_frames": 25}, {"num_frames": 25}]})])
def test_crop_output_completes_and_the_result_says_the_cropped_size(client, path, extra):
    r = client.post(f"/api/v1/{path}", json={"prompt": "p", "width": 384, "height": 256, "crop_output": {"width": 256, "height": 192}, **extra})
    job = client.get(f"/api/v1/jobs/{r.json()['job_id']}").json()
    assert (job["status"], job["result"]["resolution"]) == ("completed", "256x192"), job
