"""REST API integration tests for Dynamic Prompts & ``<lora:...>`` handling
(mock backend, GPU-free)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from PIL import Image

from api.models import GenerateChainRequest
from config import PROJECT_ROOT, AppConfig, IcLoraEntry
from services import video_io

GEN_BASE = {
    "width": 512,
    "height": 384,
    "num_frames": 25,
    "frame_rate": 24.0,
    "num_inference_steps": 8,
    "guidance_scale": 1.0,
    "pipeline": "distilled",
}

CHAIN_BASE = {
    "width": 512,
    "height": 384,
    "frame_rate": 24.0,
    "num_inference_steps": 8,
    "guidance_scale": 1.0,
    "pipeline": "distilled",
    "overlap_frames": 2,
    "overlap_strength": 0.5,
}

_AB_TENSORS = {
    "diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight": [4, 8],
    "diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight": [8, 4],
}


def _write_safetensors(path: Path, metadata: dict | None = None) -> Path:
    header: dict = {}
    if metadata is not None:
        header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    for name, shape in _AB_TENSORS.items():
        header[name] = {"dtype": "F16", "shape": shape, "data_offsets": [0, 0]}
    blob = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)
        fh.write(b"\x00" * 16)
    return path


def _setup_wildcards(client, tmp_path: Path) -> Path:
    wc_dir = tmp_path / "wildcards"
    wc_dir.mkdir(parents=True, exist_ok=True)
    client.app_context.config.dynamic_prompts.wildcards_dir = wc_dir.as_posix()
    return wc_dir


def _setup_loras(client, tmp_path: Path) -> None:
    lora_dir = tmp_path / "loras"
    _write_safetensors(lora_dir / "styleA.safetensors")
    _write_safetensors(lora_dir / "styleB.safetensors")
    _write_safetensors(lora_dir / "styleC.safetensors")
    canny_path = _write_safetensors(
        lora_dir / "canny.safetensors",
        metadata={"reference_downscale_factor": "2"},
    )
    inpaint_path = _write_safetensors(
        lora_dir / "inpaint.safetensors",
        metadata={"reference_downscale_factor": "1"},
    )
    ctx = client.app_context
    ctx.config.model.lora_dir = lora_dir.as_posix()
    ctx.lora_registry.registry["canny-control"] = IcLoraEntry(
        path=canny_path.as_posix(),
        preprocess="canny",
    )
    ctx.lora_registry.registry["in-outpainting"] = inpaint_path.as_posix()
    ctx.lora_registry.rescan()


def _upload_video(client, tmp_path: Path, name: str, *, num_frames: int = 25, size=(512, 384)) -> str:
    mp4_path = tmp_path / name
    frames = [Image.new("RGB", size, (40, 120, 180)) for _ in range(num_frames)]
    video_io.encode_frames_to_mp4(frames, mp4_path, frame_rate=24.0)
    resp = client.post(
        "/api/v1/upload/video",
        files={"file": (name, mp4_path.read_bytes(), "video/mp4")},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["video_id"]


def _read_metadata(client, job_id: str) -> dict:
    job = client.get(f"/api/v1/jobs/{job_id}").json()
    assert job["status"] == "completed", job
    meta_path = client.app_context.config.output_dir / job_id / "metadata.json"
    return json.loads(meta_path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Config & schema transcription
# --------------------------------------------------------------------------- #


def test_config_exposes_dynamic_prompts_wildcards_dir(client):
    default_cfg = AppConfig()
    assert default_cfg.dynamic_prompts.wildcards_dir == "./wildcards"
    assert default_cfg.wildcards_dir == (PROJECT_ROOT / "wildcards").resolve()

    r = client.get("/api/v1/config")
    assert r.status_code == 200
    assert r.json()["dynamic_prompts"] == {"wildcards_dir": "./wildcards"}


def test_chain_to_clip_request_transcribes_dynamic_prompts_fields_and_empty_guard():
    model = GenerateChainRequest(
        **CHAIN_BASE,
        prompt="shared",
        clips=[{"num_frames": 25}, {"num_frames": 25}],
        dynamic_prompts_enabled=True,
        dynamic_prompts_link_seed=True,
        dynamic_prompts_write_template=False,
    )
    clip0 = model.to_clip_request(0)
    assert clip0.prompt == "shared"
    assert clip0.dynamic_prompts_enabled is True
    assert clip0.dynamic_prompts_link_seed is True
    assert clip0.dynamic_prompts_write_template is False

    # Whitespace-only shared prompt stays intact (existing contract)
    ws_model = GenerateChainRequest(
        **CHAIN_BASE,
        prompt="   ",
        clips=[{"num_frames": 25, "prompt": "clip 0"}, {"num_frames": 25}],
    )
    assert ws_model.to_clip_request(0).prompt == "   "

    # Mutated empty shared prompt after dynamic expansion falls back to " "
    # in to_clip_request(0) so GenerateRequest(min_length=1) never 500s.
    model.prompt = ""
    assert model.to_clip_request(0).prompt == " "
    assert model.shared_prompt() == ""


# --------------------------------------------------------------------------- #
# Single /generate: expansion, seed linking, metadata & MP4 embed
# --------------------------------------------------------------------------- #


def test_single_generate_dynamic_prompts_seed_linked_metadata_and_seed_minus_one(client, tmp_path):
    wc_dir = _setup_wildcards(client, tmp_path)
    (wc_dir / "mood.txt").write_text("calm\ndramatic\nserene\n", encoding="utf-8")

    r = client.post(
        "/api/v1/generate",
        json={
            **GEN_BASE,
            "prompt": "a __mood__ {harbour|forest} at {dawn|dusk}",
            "negative_prompt": "{blurry|noisy}",
            "seed": -1,
            "dynamic_prompts_enabled": True,
            "dynamic_prompts_link_seed": True,
            "dynamic_prompts_write_template": True,
        },
    )
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    meta = _read_metadata(client, job_id)

    # request.seed stays -1 while seed_used matches prompt_seed
    assert meta["request"]["seed"] == -1
    dp_meta = meta["dynamic_prompts"]
    assert dp_meta["enabled"] is True
    assert dp_meta["seed_linked"] is True
    assert dp_meta["prompt_seed"] == meta["seed_used"]
    assert dp_meta["prompt_template"] == "a __mood__ {harbour|forest} at {dawn|dusk}"
    assert dp_meta["negative_prompt_template"] == "{blurry|noisy}"

    # Expanded values stored on request
    assert "{" not in meta["request"]["prompt"] and "__" not in meta["request"]["prompt"]
    assert meta["request"]["negative_prompt"] in {"blurry", "noisy"}

    # MP4 comment automatically includes dynamic_prompts metadata
    out_mp4 = client.app_context.config.output_dir / job_id / "output.mp4"
    comment = video_io.probe_comment_tag(out_mp4)
    assert comment == video_io.recipe_text(meta)
    assert json.loads(comment)["dynamic_prompts"] == dp_meta


def test_single_generate_write_template_false_omits_dynamic_prompts_metadata(client, tmp_path):
    _setup_wildcards(client, tmp_path)
    r = client.post(
        "/api/v1/generate",
        json={
            **GEN_BASE,
            "prompt": "a {red|red} lighthouse",
            "seed": 42,
            "dynamic_prompts_enabled": True,
            "dynamic_prompts_write_template": False,
        },
    )
    assert r.status_code == 202, r.text
    meta = _read_metadata(client, r.json()["job_id"])
    assert meta["request"]["prompt"] == "a red lighthouse"
    assert "dynamic_prompts" not in meta


def test_single_generate_disabled_leaves_prompt_verbatim_and_omits_metadata(client):
    r = client.post(
        "/api/v1/generate",
        json={
            **GEN_BASE,
            "prompt": "a {red|blue} __mood__ lighthouse",
            "seed": 42,
            "dynamic_prompts_enabled": False,
        },
    )
    assert r.status_code == 202, r.text
    meta = _read_metadata(client, r.json()["job_id"])
    assert meta["request"]["prompt"] == "a {red|blue} __mood__ lighthouse"
    assert "dynamic_prompts" not in meta


def test_single_generate_seed_linking_reproducible_vs_unlinked(client, tmp_path, monkeypatch):
    _setup_wildcards(client, tmp_path)
    tpl = "{a|b|c|d|e|f|g|h|i|j} {1|2|3|4|5|6|7|8|9|0} {p|q|r|s|t|u|v|w|x|y} {k|l|m|n|o|z}"

    # Seed linked -> identical seed produces identical expansion
    r1 = client.post(
        "/api/v1/generate",
        json={**GEN_BASE, "prompt": tpl, "seed": 777, "dynamic_prompts_enabled": True, "dynamic_prompts_link_seed": True},
    )
    m1 = _read_metadata(client, r1.json()["job_id"])
    assert "negative_prompt_template" not in m1["dynamic_prompts"]
    r2 = client.post(
        "/api/v1/generate",
        json={**GEN_BASE, "prompt": tpl, "seed": 777, "dynamic_prompts_enabled": True, "dynamic_prompts_link_seed": True},
    )
    m2 = _read_metadata(client, r2.json()["job_id"])
    assert m1["request"]["prompt"] == m2["request"]["prompt"]
    assert m1["seed_used"] == m2["seed_used"] == 777

    # Unlinked -> fixed generation seed 777, independent prompt_seed each run
    seq = iter([101, 20202])
    monkeypatch.setattr("api.generate.secrets.randbelow", lambda _n: next(seq))
    u1 = client.post(
        "/api/v1/generate",
        json={**GEN_BASE, "prompt": tpl, "seed": 777, "dynamic_prompts_enabled": True, "dynamic_prompts_link_seed": False},
    )
    mu1 = _read_metadata(client, u1.json()["job_id"])
    u2 = client.post(
        "/api/v1/generate",
        json={**GEN_BASE, "prompt": tpl, "seed": 777, "dynamic_prompts_enabled": True, "dynamic_prompts_link_seed": False},
    )
    mu2 = _read_metadata(client, u2.json()["job_id"])
    assert mu1["seed_used"] == mu2["seed_used"] == 777
    assert mu1["dynamic_prompts"]["prompt_seed"] == 101
    assert mu2["dynamic_prompts"]["prompt_seed"] == 20202
    assert mu1["request"]["prompt"] != mu2["request"]["prompt"]


# --------------------------------------------------------------------------- #
# LoRA merge/dedupe, negative strip, NAG & Edit (C1 & C2)
# --------------------------------------------------------------------------- #


def test_single_generate_dynamic_lora_merge_dedupe_and_negative_strip(client, tmp_path):
    _setup_wildcards(client, tmp_path)
    _setup_loras(client, tmp_path)

    r = client.post(
        "/api/v1/generate",
        json={
            **GEN_BASE,
            "prompt": "a cat {<lora:styleA:0.9:0.2>|<lora:styleA:0.9:0.2>}",
            "negative_prompt": "blurry <lora:styleC:0.7>",
            "nag_enabled": True,
            "loras": [
                {"name": "styleA", "strength": 0.4},
                {"name": "styleB", "strength": 0.6},
            ],
            "dynamic_prompts_enabled": True,
        },
    )
    assert r.status_code == 202, r.text
    meta = _read_metadata(client, r.json()["job_id"])
    assert meta["request"]["prompt"] == "a cat"
    assert meta["request"]["negative_prompt"] == "blurry"
    # styleA updated at position 0 (first position preserved, last wins); styleC NOT applied
    assert meta["request"]["loras"] == [
        {"name": "styleA", "strength": 0.9, "audio_strength": 0.2},
        {"name": "styleB", "strength": 0.6, "audio_strength": None},
    ]


def test_single_generate_unknown_dynamic_lora_returns_404(client, tmp_path):
    _setup_wildcards(client, tmp_path)
    _setup_loras(client, tmp_path)

    r = client.post(
        "/api/v1/generate",
        json={
            **GEN_BASE,
            "prompt": "a cat {<lora:unknown-lora:0.8>|<lora:unknown-lora:0.8>}",
            "dynamic_prompts_enabled": True,
        },
    )
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "LORA_NOT_FOUND"


def test_single_generate_empty_after_expansion_and_nag_empty_on_and_off(client, tmp_path):
    _setup_wildcards(client, tmp_path)
    _setup_loras(client, tmp_path)

    # Prompt expanded to empty on normal T2V -> 422 DYNAMIC_PROMPT_EMPTY
    r_empty = client.post(
        "/api/v1/generate",
        json={**GEN_BASE, "prompt": "{|}", "dynamic_prompts_enabled": True},
    )
    assert r_empty.status_code == 422
    assert r_empty.json()["error"]["code"] == "DYNAMIC_PROMPT_EMPTY"

    # Prompt containing only a LoRA tag -> 422 DYNAMIC_PROMPT_EMPTY
    r_lora_only = client.post(
        "/api/v1/generate",
        json={**GEN_BASE, "prompt": "<lora:styleA:0.8>", "dynamic_prompts_enabled": True},
    )
    assert r_lora_only.status_code == 422
    assert r_lora_only.json()["error"]["code"] == "DYNAMIC_PROMPT_EMPTY"

    # NAG + negative_prompt expands to empty (ON) -> 422 DYNAMIC_PROMPT_EMPTY
    r_neg_on = client.post(
        "/api/v1/generate",
        json={
            **GEN_BASE,
            "prompt": "a cat",
            "nag_enabled": True,
            "negative_prompt": "{|}",
            "dynamic_prompts_enabled": True,
        },
    )
    assert r_neg_on.status_code == 422
    assert r_neg_on.json()["error"]["code"] == "DYNAMIC_PROMPT_EMPTY"

    # C2: NAG + negative_prompt stripped to empty when dynamic_prompts_enabled=False -> 422 (not 500)
    r_neg_off = client.post(
        "/api/v1/generate",
        json={
            **GEN_BASE,
            "prompt": "a cat",
            "nag_enabled": True,
            "negative_prompt": "<lora:styleA:0.8>",
            "dynamic_prompts_enabled": False,
        },
    )
    assert r_neg_off.status_code == 422
    assert r_neg_off.json()["error"]["code"] == "VALIDATION_ERROR"


def test_c1_dynamic_control_lora_with_reference_video_single_and_chain(client, tmp_path):
    _setup_wildcards(client, tmp_path)
    _setup_loras(client, tmp_path)
    vid_id = _upload_video(client, tmp_path, "ref.mp4", num_frames=25, size=(512, 384))

    # Single: dynamic control LoRA in prompt satisfies reference_video_id & control strengths
    r_ok = client.post(
        "/api/v1/generate",
        json={
            **GEN_BASE,
            "prompt": "a dancer {<lora:canny-control:1.0>|<lora:canny-control:1.0>}",
            "reference_video_id": vid_id,
            "conditioning_attention_strength": 0.8,
            "reference_video_strength": 0.9,
            "dynamic_prompts_enabled": True,
        },
    )
    assert r_ok.status_code == 202, r_ok.text
    meta = _read_metadata(client, r_ok.json()["job_id"])
    assert meta["request"]["prompt"] == "a dancer"
    assert [l["name"] for l in meta["request"]["loras"]] == ["canny-control"]

    # Single: no LoRA produced after expansion -> 422 VALIDATION_ERROR
    r_no_lora = client.post(
        "/api/v1/generate",
        json={
            **GEN_BASE,
            "prompt": "{cat|dog}",
            "reference_video_id": vid_id,
            "dynamic_prompts_enabled": True,
        },
    )
    assert r_no_lora.status_code == 422
    assert r_no_lora.json()["error"]["code"] == "VALIDATION_ERROR"

    # Single: conditioning_attention_strength / reference_video_strength with no LoRA -> 422
    for field in ("conditioning_attention_strength", "reference_video_strength"):
        r_str = client.post(
            "/api/v1/generate",
            json={**GEN_BASE, "prompt": "{cat|dog}", field: 0.7, "dynamic_prompts_enabled": True},
        )
        assert r_str.status_code == 422
        assert r_str.json()["error"]["code"] == "VALIDATION_ERROR"

    # Single OFF: reference_video_id with empty loras still rejected by Pydantic
    r_off = client.post(
        "/api/v1/generate",
        json={**GEN_BASE, "prompt": "a dancer", "reference_video_id": vid_id},
    )
    assert r_off.status_code == 422

    # Chain: dynamic control LoRA in shared prompt satisfies reference_video_id
    r_chain_ok = client.post(
        "/api/v1/generate/chain",
        json={
            **CHAIN_BASE,
            "prompt": "a dancer {<lora:canny-control:1.0>|<lora:canny-control:1.0>}",
            "clips": [{"num_frames": 25}, {"num_frames": 25}],
            "reference_video_id": vid_id,
            "dynamic_prompts_enabled": True,
        },
    )
    assert r_chain_ok.status_code == 202, r_chain_ok.text
    c_meta = _read_metadata(client, r_chain_ok.json()["job_id"])
    assert [l["name"] for l in c_meta["request"]["loras"]] == ["canny-control"]

    # Chain: no LoRA extracted -> 422 VALIDATION_ERROR
    r_chain_bad = client.post(
        "/api/v1/generate/chain",
        json={
            **CHAIN_BASE,
            "prompt": "{cat|dog}",
            "clips": [{"num_frames": 25}, {"num_frames": 25}],
            "reference_video_id": vid_id,
            "dynamic_prompts_enabled": True,
        },
    )
    assert r_chain_bad.status_code == 422
    assert r_chain_bad.json()["error"]["code"] == "VALIDATION_ERROR"


def test_c2_inpaint_allows_empty_prompt_after_dynamic_expansion(client, tmp_path):
    _setup_wildcards(client, tmp_path)
    _setup_loras(client, tmp_path)
    src_id = _upload_video(client, tmp_path, "src.mp4", num_frames=25, size=(512, 384))
    mask_id = _upload_video(client, tmp_path, "mask.mp4", num_frames=25, size=(512, 384))

    r = client.post(
        "/api/v1/generate",
        json={
            **GEN_BASE,
            "prompt": "<lora:in-outpainting:1.0>",
            "reference_video_id": src_id,
            "inpaint": {"mask_video_id": mask_id, "window_start_sec": 0.0},
            "dynamic_prompts_enabled": True,
        },
    )
    assert r.status_code == 202, r.text
    meta = _read_metadata(client, r.json()["job_id"])
    assert meta["request"]["prompt"] == ""
    assert [l["name"] for l in meta["request"]["loras"]] == ["in-outpainting"]


# --------------------------------------------------------------------------- #
# Wildcard cycles -> HTTP 422 DYNAMIC_PROMPT_CYCLE (zero jobs created)
# --------------------------------------------------------------------------- #


def test_wildcard_cycle_returns_422_on_single_and_chain(client, tmp_path):
    wc_dir = _setup_wildcards(client, tmp_path)
    (wc_dir / "a.txt").write_text("__b__\n", encoding="utf-8")
    (wc_dir / "b.txt").write_text("__a__\n", encoding="utf-8")
    (wc_dir / "loop.txt").write_text("__loop__\nok\n", encoding="utf-8")

    before = len(client.get("/api/v1/jobs").json())

    r1 = client.post(
        "/api/v1/generate",
        json={**GEN_BASE, "prompt": "__a__", "dynamic_prompts_enabled": True},
    )
    assert r1.status_code == 422
    assert r1.json()["error"]["code"] == "DYNAMIC_PROMPT_CYCLE"

    r2 = client.post(
        "/api/v1/generate",
        json={**GEN_BASE, "prompt": "{2$$__loop__}", "dynamic_prompts_enabled": True},
    )
    assert r2.status_code == 422
    assert r2.json()["error"]["code"] == "DYNAMIC_PROMPT_CYCLE"

    r3 = client.post(
        "/api/v1/generate/chain",
        json={
            **CHAIN_BASE,
            "prompt": "harbour",
            "clips": [{"num_frames": 25, "prompt": "__a__"}, {"num_frames": 25}],
            "dynamic_prompts_enabled": True,
        },
    )
    assert r3.status_code == 422
    assert r3.json()["error"]["code"] == "DYNAMIC_PROMPT_CYCLE"

    assert len(client.get("/api/v1/jobs").json()) == before


# --------------------------------------------------------------------------- #
# Chain /generate/chain: shared/clip/negative expansion, LoRA strip, Option A
# --------------------------------------------------------------------------- #


def test_chain_dynamic_prompts_shared_clip_negative_and_lora_rules(client, tmp_path):
    wc_dir = _setup_wildcards(client, tmp_path)
    _setup_loras(client, tmp_path)
    (wc_dir / "weather.txt").write_text("sunny\n", encoding="utf-8")

    r = client.post(
        "/api/v1/generate/chain",
        json={
            **CHAIN_BASE,
            "prompt": "__weather__ coast <lora:styleA:0.8>",
            "negative_prompt": "{blurry|blurry} <lora:styleC:0.5>",
            "nag_enabled": True,
            "seed": -1,
            "clips": [
                {"num_frames": 25, "prompt": "{waves|waves} <lora:styleB:0.9>"},
                {"num_frames": 25},
                {"num_frames": 25, "prompt": "{gulls|gulls}"},
            ],
            "dynamic_prompts_enabled": True,
            "dynamic_prompts_link_seed": True,
            "dynamic_prompts_write_template": True,
        },
    )
    assert r.status_code == 202, r.text
    meta = _read_metadata(client, r.json()["job_id"])

    assert meta["request"]["seed"] == -1
    assert meta["request"]["prompt"] == "sunny coast"
    assert meta["request"]["negative_prompt"] == "blurry"
    assert meta["request"]["clips"][0]["prompt"] == "waves"
    assert meta["request"]["clips"][1]["prompt"] is None
    assert meta["request"]["clips"][2]["prompt"] == "gulls"
    # Only shared prompt LoRA (styleA) applied; clip/negative LoRAs ignored & stripped
    assert meta["request"]["loras"] == [
        {"name": "styleA", "strength": 0.8, "audio_strength": None}
    ]
    assert meta["dynamic_prompts"] == {
        "enabled": True,
        "seed_linked": True,
        "prompt_seed": meta["seed_used"],
        "prompt_template": "__weather__ coast <lora:styleA:0.8>",
        "clip_prompt_templates": [
            "{waves|waves} <lora:styleB:0.9>",
            None,
            "{gulls|gulls}",
        ],
        "negative_prompt_template": "{blurry|blurry} <lora:styleC:0.5>",
    }


def test_chain_disabled_strips_clip_and_negative_loras_and_rejects_empty_nag(client, tmp_path):
    _setup_loras(client, tmp_path)

    # OFF: clip & negative LoRAs stripped, shared prompt untouched
    r = client.post(
        "/api/v1/generate/chain",
        json={
            **CHAIN_BASE,
            "prompt": "{literal|kept}",
            "negative_prompt": "artifacts <lora:styleB:0.7>",
            "nag_enabled": True,
            "clips": [
                {"num_frames": 25, "prompt": "scene one <lora:styleA:0.8>"},
                {"num_frames": 25},
            ],
            "dynamic_prompts_enabled": False,
        },
    )
    assert r.status_code == 202, r.text
    meta = _read_metadata(client, r.json()["job_id"])
    assert meta["request"]["prompt"] == "{literal|kept}"
    assert meta["request"]["clips"][0]["prompt"] == "scene one"
    assert meta["request"]["negative_prompt"] == "artifacts"
    assert meta["request"]["loras"] == []
    assert "dynamic_prompts" not in meta

    # C2: OFF + NAG with LoRA-only negative_prompt -> 422 (no 500 in to_clip_request(0))
    r_nag = client.post(
        "/api/v1/generate/chain",
        json={
            **CHAIN_BASE,
            "prompt": "a harbour",
            "negative_prompt": "<lora:styleA:0.8>",
            "nag_enabled": True,
            "clips": [{"num_frames": 25}, {"num_frames": 25}],
            "dynamic_prompts_enabled": False,
        },
    )
    assert r_nag.status_code == 422
    assert r_nag.json()["error"]["code"] == "VALIDATION_ERROR"


def test_chain_all_clips_empty_after_expansion_returns_422(client, tmp_path):
    _setup_wildcards(client, tmp_path)
    r = client.post(
        "/api/v1/generate/chain",
        json={
            **CHAIN_BASE,
            "prompt": "{|}",
            "clips": [{"num_frames": 25}, {"num_frames": 25}],
            "dynamic_prompts_enabled": True,
        },
    )
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "DYNAMIC_PROMPT_EMPTY"


def test_chain_shared_prompt_empty_after_lora_strip_with_nonempty_clips_succeeds(client, tmp_path):
    """Option A regression: shared prompt becomes ``""`` after expansion + LoRA
    stripping while per-clip prompts are non-empty -> must return 202 (not 500
    in ``to_clip_request(0)``) and record ``""`` in ``metadata["request"]["prompt"]``."""
    _setup_wildcards(client, tmp_path)
    _setup_loras(client, tmp_path)

    r = client.post(
        "/api/v1/generate/chain",
        json={
            **CHAIN_BASE,
            "prompt": "<lora:styleA:0.8>",
            "clips": [
                {"num_frames": 25, "prompt": "{cat|cat} walking"},
                {"num_frames": 25, "prompt": "{dog|dog} running"},
            ],
            "dynamic_prompts_enabled": True,
        },
    )
    assert r.status_code == 202, r.text
    meta = _read_metadata(client, r.json()["job_id"])
    assert meta["request"]["prompt"] == ""
    assert meta["request"]["clips"][0]["prompt"] == "cat walking"
    assert meta["request"]["clips"][1]["prompt"] == "dog running"
    assert meta["request"]["loras"] == [
        {"name": "styleA", "strength": 0.8, "audio_strength": None}
    ]


def test_chain_retake_empty_prompt_after_dynamic_expansion_succeeds(client, tmp_path):
    """Option A regression: Retake chain whose prompt expands to ``""`` must
    return 202 (not 422 and not 500 in ``to_clip_request(0)``)."""
    _setup_wildcards(client, tmp_path)
    vid_id = _upload_video(client, tmp_path, "retake_src.mp4", num_frames=73, size=(512, 384))

    r = client.post(
        "/api/v1/generate/chain",
        json={
            **CHAIN_BASE,
            "prompt": "{|}",
            "clips": [{"num_frames": 73}],
            "retake": {"video_id": vid_id, "window_start_sec": 0.0, "regenerate_audio": True},
            "dynamic_prompts_enabled": True,
        },
    )
    assert r.status_code == 202, r.text
    meta = _read_metadata(client, r.json()["job_id"])
    assert meta["request"]["prompt"] == ""


# --------------------------------------------------------------------------- #
# MiniMax H3 family compatibility (audio_strength cleared after dynamic LoRA)
# --------------------------------------------------------------------------- #


def test_h3_clears_audio_strength_on_dynamically_extracted_lora(three_family_client, tmp_path):
    r_load = three_family_client.post("/api/v1/pipeline/load", json={"base_model": "MiniMaxH3"})
    assert r_load.status_code == 200, r_load.text

    _setup_wildcards(three_family_client, tmp_path)
    ctx = three_family_client.app_context
    _write_safetensors(ctx.config.models_dir / "MiniMaxH3" / "LoRA" / "h3style.safetensors")
    ctx.lora_registry.rescan()

    r = three_family_client.post(
        "/api/v1/generate",
        json={
            "prompt": "harbour {<lora:h3style:0.8:0.5>|<lora:h3style:0.8:0.5>}",
            "width": 512,
            "height": 320,
            "num_frames": 22,
            "frame_rate": 24.0,
            "dynamic_prompts_enabled": True,
        },
    )
    assert r.status_code == 202, r.text
    meta = _read_metadata(three_family_client, r.json()["job_id"])
    assert meta["request"]["prompt"] == "harbour"
    assert meta["request"]["loras"] == [
        {"name": "h3style", "strength": 0.8, "audio_strength": None}
    ]


def test_h3_dynamic_prompts_empty_expansion_rejected_for_inpaint_retake_and_partial_chain(
    three_family_client, tmp_path
):
    r_load = three_family_client.post("/api/v1/pipeline/load", json={"base_model": "MiniMaxH3"})
    assert r_load.status_code == 200, r_load.text
    _setup_wildcards(three_family_client, tmp_path)
    before = len(three_family_client.get("/api/v1/jobs").json())

    # H3 Inpainting: dynamic prompt expands to empty -> 422 DYNAMIC_PROMPT_EMPTY
    r_ip = three_family_client.post(
        "/api/v1/generate",
        json={
            "prompt": "{|}",
            "width": 320,
            "height": 288,
            "num_frames": 22,
            "frame_rate": 24.0,
            "inpaint": {"source_video_id": "vid", "mask_video_id": "mask"},
            "dynamic_prompts_enabled": True,
        },
    )
    assert r_ip.status_code == 422, r_ip.text
    assert r_ip.json()["error"]["code"] == "DYNAMIC_PROMPT_EMPTY"

    # H3 Outpainting: dynamic prompt expands to empty -> 422 DYNAMIC_PROMPT_EMPTY
    r_op = three_family_client.post(
        "/api/v1/generate",
        json={
            "prompt": "{|}",
            "width": 384,
            "height": 320,
            "num_frames": 22,
            "frame_rate": 24.0,
            "outpaint": {
                "pad_left": 64,
                "pad_right": 64,
                "pad_top": 32,
                "pad_bottom": 32,
                "source_video_id": "vid",
            },
            "dynamic_prompts_enabled": True,
        },
    )
    assert r_op.status_code == 422, r_op.text
    assert r_op.json()["error"]["code"] == "DYNAMIC_PROMPT_EMPTY"

    # H3 Retake: dynamic prompt expands to empty -> 422 DYNAMIC_PROMPT_EMPTY
    r_rt = three_family_client.post(
        "/api/v1/generate/chain",
        json={
            "prompt": "{|}",
            "width": 256,
            "height": 160,
            "frame_rate": 24.0,
            "clips": [{"num_frames": 73}],
            "retake": {"video_id": "vid", "window_start_sec": 0.0},
            "dynamic_prompts_enabled": True,
        },
    )
    assert r_rt.status_code == 422, r_rt.text
    assert r_rt.json()["error"]["code"] == "DYNAMIC_PROMPT_EMPTY"

    # H3 multi-clip chain where only ONE clip becomes empty after expansion -> 422 DYNAMIC_PROMPT_EMPTY
    r_partial_shared = three_family_client.post(
        "/api/v1/generate/chain",
        json={
            "prompt": "{|}",
            "width": 256,
            "height": 160,
            "frame_rate": 24.0,
            "clips": [{"num_frames": 22, "prompt": "a cat"}, {"num_frames": 39}],
            "dynamic_prompts_enabled": True,
        },
    )
    assert r_partial_shared.status_code == 422, r_partial_shared.text
    assert r_partial_shared.json()["error"]["code"] == "DYNAMIC_PROMPT_EMPTY"

    r_partial_clip = three_family_client.post(
        "/api/v1/generate/chain",
        json={
            "prompt": "   ",
            "width": 256,
            "height": 160,
            "frame_rate": 24.0,
            "clips": [{"num_frames": 22, "prompt": "a cat"}, {"num_frames": 39, "prompt": "{|}"}],
            "dynamic_prompts_enabled": True,
        },
    )
    assert r_partial_clip.status_code == 422, r_partial_clip.text
    assert r_partial_clip.json()["error"]["code"] == "DYNAMIC_PROMPT_EMPTY"

    # H3 already-empty input with Dynamic Prompts ON -> 422 VALIDATION_ERROR (not DYNAMIC_PROMPT_EMPTY)
    for bad_prompt in ("", "   "):
        r_ip_raw = three_family_client.post(
            "/api/v1/generate",
            json={
                "prompt": bad_prompt,
                "width": 320,
                "height": 288,
                "num_frames": 22,
                "frame_rate": 24.0,
                "inpaint": {"source_video_id": "vid", "mask_video_id": "mask"},
                "dynamic_prompts_enabled": True,
            },
        )
        assert r_ip_raw.status_code == 422
        assert r_ip_raw.json()["error"]["code"] == "VALIDATION_ERROR"

        r_rt_raw = three_family_client.post(
            "/api/v1/generate/chain",
            json={
                "prompt": bad_prompt,
                "width": 256,
                "height": 160,
                "frame_rate": 24.0,
                "clips": [{"num_frames": 73}],
                "retake": {"video_id": "vid", "window_start_sec": 0.0},
                "dynamic_prompts_enabled": True,
            },
        )
        assert r_rt_raw.status_code == 422
        assert r_rt_raw.json()["error"]["code"] == "VALIDATION_ERROR"

    assert len(three_family_client.get("/api/v1/jobs").json()) == before


def test_ltx_outpaint_empty_after_dynamic_expansion_returns_422(client, tmp_path):
    _setup_wildcards(client, tmp_path)
    _setup_loras(client, tmp_path)
    r = client.post(
        "/api/v1/generate",
        json={
            **GEN_BASE,
            "prompt": "{|}",
            "width": 768,
            "height": 384,
            "reference_video_id": "vid",
            "loras": [{"name": "in-outpainting", "strength": 1.0}],
            "outpaint": {"pad_left": 128, "pad_right": 128, "pad_top": 64, "pad_bottom": 64},
            "dynamic_prompts_enabled": True,
        },
    )
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "DYNAMIC_PROMPT_EMPTY"
