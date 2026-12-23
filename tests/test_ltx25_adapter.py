"""LTX 2.5 engine adapter: load payload, feature scope and seams, without a GPU.

The generate and chain payloads of both LTX families are checked in
tests/test_ltx_runner_payload.py, which takes the plain LTX 2.5 payloads and the
fake worker from here (so does tests/test_ltx_keep_text_conditioning_api.py).
"""

from __future__ import annotations

import inspect
import json
import logging
import re
import threading
import types
from pathlib import Path

import pytest

from api.errors import APIError
from api.models import ChainClip, GenerateChainRequest, GenerateRequest
from config import AppConfig
from services.base_models import BaseModelDescriptor, CategoryDescriptor
from services.engines.ltx import adapter as ltx23
from services.engines.ltx25 import adapter as ltx25
from services.low_vram import build_low_vram_settings

PROMPT = "a quiet harbour at first light"

#: The plain payloads in wire order (JSON keeps insertion order, so an order
#: change is a byte change), for a request whose every scalar is off its default.
PLAIN_PAYLOAD_25 = {
    "generate": {
        "op": "generate",
        "prompt": PROMPT,
        "seed": 123,
        "width": 640,
        "height": 384,
        "num_frames": 33,
        "frame_rate": 25.0,
        "images": [],
        "loras": [],
        "reference_video": None,
        "output_path": None,  # filled in per test
    },
    "generate_chain": {
        "op": "generate_chain",
        "prompt": PROMPT,
        "width": 640,
        "height": 384,
        "frame_rate": 25.0,
        "num_steps": 11,
        "seed": 123,
        "overlap_frames": 3,
        "overlap_strength": 0.25,
        "chunked_upsample": False,
        "output_path": None,
        "clips": [
            {"prompt": PROMPT, "num_frames": 33, "images": []},
            {"prompt": PROMPT, "num_frames": 41, "images": []},
        ],
    },
}
GOLDEN_GENERATE_KEYS_25 = list(PLAIN_PAYLOAD_25["generate"])
GOLDEN_CHAIN_KEYS_25 = list(PLAIN_PAYLOAD_25["generate_chain"])
#: On by default, so a plain payload carries them, after the keys above.
GOLDEN_ACCEL_KEYS_25 = ["block_swap_prefetch", "fused_gguf_dequant_kernel", "attention_backend"]


def _request(**overrides) -> GenerateRequest:
    return GenerateRequest(**{"prompt": PROMPT, **overrides})


def _chain_request(**overrides) -> GenerateChainRequest:
    base: dict = {
        "prompt": PROMPT,
        "width": 512,
        "height": 320,
        "frame_rate": 24.0,
        "seed": 123,
        "overlap_frames": 2,
        "overlap_strength": 0.5,
        "clips": [{"num_frames": 25}, {"num_frames": 25}],
    }
    return GenerateChainRequest(**{**base, **overrides})


def _capturing_backend(
    captured: list[dict], event: dict | None = None, cls=ltx25._RealBackend25, asked=None
):
    """A real backend with no subprocess: every payload lands in ``captured``, a
    stub output is written, and the worker's answer is ``event``. ``asked``
    collects how the answer was read."""
    be = cls.__new__(cls)
    be._proc = types.SimpleNamespace(poll=lambda: None)  # looks loaded
    be._lock = threading.Lock()

    def _send(msg: dict) -> None:
        captured.append(msg)
        out = Path(msg["output_path"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"\x00" * 16)

    def _read(progress_callback, **how) -> dict:
        if asked is not None:
            asked.append(how)
        return dict(event or {"event": "done"})

    be._send, be._read_worker_events = _send, _read
    return be


_capturing_chain_backend = _capturing_backend


def assert_same_wire(payload: dict, expected: dict) -> None:
    assert payload == expected
    assert json.dumps(payload) == json.dumps(expected)  # key order, and True is not 1


# --------------------------------------------------------------------------- #
# 1) load payload and KV ruling
# --------------------------------------------------------------------------- #


@pytest.fixture()
def ltx25_paths(tmp_path):
    """A config and an LTX 2.5 base model whose every weight file exists (dummies)."""
    paths = {}
    for name in ("tr.gguf", "te.gguf", "vv.safetensors", "av.safetensors", "ups.safetensors"):
        path = paths[name.split(".")[0]] = tmp_path / "m" / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"x")

    def _category(name: str, path: Path) -> CategoryDescriptor:
        return CategoryDescriptor(
            name=name, scan=(str(path.parent),), extensions=(path.suffix,), default_file=str(path)
        )

    descriptor = BaseModelDescriptor(
        id="LTX25FIXTURE",
        display_name="LTX 2.5 fixture",
        engine_family="ltx25",
        categories={
            "transformer": _category("transformer", paths["tr"]),
            "text_encoder": _category("text_encoder", paths["te"]),
            "video_vae": _category("video_vae", paths["vv"]),
            "audio": _category("audio", paths["av"]),
        },
        assets={"spatial_upsampler_path": str(paths["ups"])},
    )
    return AppConfig.model_validate({"model": {"backend": "mock"}}), paths, descriptor


def _backend(cfg, descriptor) -> ltx25._RealBackend25:
    return ltx25._RealBackend25(cfg, build_low_vram_settings(cfg), descriptor)


def _golden_load(paths) -> dict:
    return {
        "op": "load",
        "transformer_path": str(paths["tr"]),
        "text_encoder_path": str(paths["te"]),
        "video_vae_path": str(paths["vv"]),
        "audio_vae_path": str(paths["av"]),
        "spatial_upsampler_path": str(paths["ups"]),
        "blocks_on_gpu": 8,
        "cache_weights": True,
        "deterministic": True,
    }


@pytest.mark.parametrize("selection", [None, {}], ids=["none", "empty"])
def test_load_payload_golden_without_selection(ltx25_paths, selection):
    cfg, paths, descriptor = ltx25_paths
    assert_same_wire(_backend(cfg, descriptor)._build_load_payload(selection), _golden_load(paths))


@pytest.mark.parametrize(
    "category, field",
    [
        ("transformer", "transformer_path"),
        ("text_encoder", "text_encoder_path"),
        ("video_vae", "video_vae_path"),
        ("audio", "audio_vae_path"),
    ],
)
def test_load_payload_selection_overrides_only_the_named_field(ltx25_paths, category, field):
    cfg, paths, descriptor = ltx25_paths
    payload = _backend(cfg, descriptor)._build_load_payload({category: "PICKED"})
    assert payload == _golden_load(paths) | {field: "PICKED"}


def test_load_payload_fails_loud_on_a_missing_asset(ltx25_paths):
    """An undeclared spatial upsampler stops the load here, not in the worker."""
    cfg, _paths, descriptor = ltx25_paths
    stripped = BaseModelDescriptor(
        id=descriptor.id,
        display_name=descriptor.display_name,
        engine_family=descriptor.engine_family,
        categories=descriptor.categories,
        assets={},
    )
    with pytest.raises(RuntimeError, match="spatial_upsampler_path"):
        _backend(cfg, stripped)._build_load_payload(None)


def test_check_kv_refuses_a_foreign_architecture():
    with pytest.raises(APIError) as ei:
        ltx25.check_kv("transformer", "wan", {"general.architecture": "wan"})
    assert "'wan'系のモデルです" in ei.value.detail


def test_check_kv_missing_keys_warn_but_pass(caplog):
    with caplog.at_level(logging.WARNING, logger="ltx25.runner"):
        ltx25.check_kv("transformer", "homebrew", {})
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 2


# --------------------------------------------------------------------------- #
# 2) feature scope: where every request field goes, single and chain
# --------------------------------------------------------------------------- #

_AS_MATERIAL = {"loras": "lora_paths", "reference_video_id": "reference_video_path"}

#: The adapter's tables for each op. ``read_as``: honoured fields the adapter
#: reads under another name, because the orchestrator hands over the resolved
#: file instead of the id (``prompt`` goes through the chain schema's helper).
SCOPE = {
    "generate": types.SimpleNamespace(
        model=GenerateRequest,
        build=_request,
        refuse=ltx25.reject_unsupported,
        rejects=ltx25.REJECT_TABLE,
        ignored=ltx25.IGNORED_FIELDS,
        log_table=None,
        honoured=ltx25.HONOURED_FIELDS,
        governed=ltx25.GOVERNED_FIELDS,
        shared={},
        arg="request",
        read_as=_AS_MATERIAL,
        ignored_but_recorded=set(),
    ),
    "generate_chain": types.SimpleNamespace(
        model=GenerateChainRequest,
        build=_chain_request,
        refuse=ltx25.reject_chain,
        rejects=ltx25.CHAIN_REJECT_TABLE,
        ignored=ltx25.CHAIN_IGNORED_FIELDS,
        log_table=ltx25.CHAIN_IGNORED_FIELDS,
        honoured=ltx25.CHAIN_HONOURED_FIELDS,
        governed=ltx25.CHAIN_GOVERNED_FIELDS,
        # A clip's MiniMax H3 inputs are refused through the field that holds them.
        shared={"clips": {"refused", "honoured"}},
        arg="chain",
        read_as={
            **_AS_MATERIAL,
            "prompt": "chain.clip_prompt",
            "source_video": "source_tail_path",
            "source_audio": "source_audio_path",
            "retake": "retake_window_path",
            "end_source": "end_source_path",
        },
        # ``num_steps`` rides for the metadata; the schedule is fixed.
        ignored_but_recorded={"num_inference_steps"},
    ),
}
both_ops = pytest.mark.parametrize("op", list(SCOPE))

_REFUSED_ON_BOTH = {
    "two_stage_hq": (
        {"pipeline": "two_stage_hq"}, "two_stage_hqに対応していません(リクエストのpipelineが"),
    "prune_vaed": (
        {"vae_mode": "prune_vaed"}, "prune_vaedに対応していません(リクエストのvae_modeが"),
    "vram16_mode": ({"vram16_mode": True}, "VRAM 16GB mode は MiniMax H3 専用です"),
    "pi_h3": ({"pi_h3": "4steps"}, "pi-H3 は MiniMax H3 専用です"),
    "sol_vae": ({"sol_vae": True}, "Sol-H3-VAE は MiniMax H3 専用です"),
    "spark_h3": ({"spark_h3": True}, "Spark-H3 は MiniMax H3 専用です"),
    "keep_reference_latents": (
        {"keep_reference_latents": True}, "（keep_reference_latents）は MiniMax H3 専用です"),
    "te_combined_read": (
        {"te_combined_read": True}, "（te_combined_read）は MiniMax H3 専用です"),
}
_PICTURE = {"kind": "picture", "id": "img-1", "slot": 1}
#: feature -> (the one field that asks for it, what the 422 says).
REFUSED = {
    "generate": {
        **_REFUSED_ON_BOTH,
        "source_audio": (
            {"source_audio": {"audio_id": "aud-1"}}, "単発の A2V は MiniMax H3 専用です"),
        "references": (
            {"references": [_PICTURE]}, "参照素材（Ref2VA）は MiniMax H3 専用です"),
    },
    "generate_chain": {
        **_REFUSED_ON_BOTH,
        "source_audio": (
            {"clips": [{"num_frames": 25}, {"num_frames": 25, "source_audio": {"audio_id": "a"}}]},
            "クリップごとの A2V は MiniMax H3 専用です"),
        "references": (
            {"clips": [{"num_frames": 25}, {"num_frames": 25, "references": [_PICTURE]}]},
            "参照素材（Ref2VA）は MiniMax H3 専用です"),
        "latent_anchor": ({"latent_anchor": {}}, "Latent anchor は MiniMax H3 専用です"),
        "overlap_pixel_frames": (
            {"overlap_pixel_frames": 22}, "クリップ間の重なり（overlap_pixel_frames）は MiniMax H3 専用です"),
    },
}


@pytest.mark.parametrize("op, feature", [(op, f) for op in REFUSED for f in REFUSED[op]])
def test_every_refused_field_is_a_422_that_says_where_to_go(op, feature):
    overrides, phrase = REFUSED[op][feature]
    with pytest.raises(APIError) as ei:
        SCOPE[op].refuse(SCOPE[op].build(**overrides))
    assert (ei.value.status_code, ei.value.code) == (422, "FEATURE_UNSUPPORTED")
    assert phrase in ei.value.detail
    # LTX 2.3 refuses the MiniMax H3 features too, so only the other two point there.
    assert ("LTX 2.3" in ei.value.detail) is (feature in ("two_stage_hq", "prune_vaed"))


@both_ops
def test_the_refused_rows_are_the_whole_reject_table(op):
    rows = {(next(iter(overrides)), feature) for feature, (overrides, _) in REFUSED[op].items()}
    assert {(field, feature) for field, feature, _pred in SCOPE[op].rejects} == rows


@both_ops
def test_vram16_mode_none_or_false_passes(op):
    for value in (None, False):
        SCOPE[op].refuse(SCOPE[op].build(vram16_mode=value))  # no raise


def test_the_backend_refuses_a_chain_before_loading(ltx25_paths):
    """The backend goes through the endpoint's own function, and does so before a
    worker is loaded (this one is not)."""
    cfg, _paths, descriptor = ltx25_paths
    request = _chain_request(vae_mode="prune_vaed")
    with pytest.raises(APIError) as endpoint_side:
        ltx25.reject_chain(request)
    with pytest.raises(APIError) as backend_side:
        _backend(cfg, descriptor).generate_chain(request, output_dir=None)
    assert backend_side.value.code == endpoint_side.value.code == "FEATURE_UNSUPPORTED"
    assert backend_side.value.detail == endpoint_side.value.detail


def test_the_published_limitations_are_exactly_these():
    """GET /models publishes these names, and the frontend greys controls by them.
    ``latent_anchor`` and ``overlap_pixel_frames`` are refused but not published:
    their controls are gated on ``constraints.chain.<name>`` instead."""
    assert ltx25.UNSUPPORTED_FEATURES == (
        "two_stage_hq", "prune_vaed", "vram16_mode", "source_audio", "references",
        "pi_h3", "sol_vae", "spark_h3", "keep_reference_latents", "te_combined_read",
    )
    gated = {"latent_anchor", "overlap_pixel_frames"}
    assert ltx25.CHAIN_ONLY_CONSTRAINT_GATED == gated
    assert set(REFUSED["generate_chain"]) - gated == set(ltx25.UNSUPPORTED_FEATURES)


@both_ops
def test_only_the_ignored_fields_a_request_set_are_logged(op, caplog):
    scope = SCOPE[op]
    caplog.set_level(logging.INFO, logger="ltx25.runner")
    ltx25._log_ignored(scope.build(), scope.log_table)
    ltx25._log_ignored(scope.build(num_inference_steps=8), scope.log_table)  # the family default
    assert caplog.messages == []

    ltx25._log_ignored(scope.build(guidance_scale=7.5, num_inference_steps=30), scope.log_table)
    [line] = caplog.messages
    assert "guidance_scale=7.5" in line and "num_inference_steps=30" in line
    assert "shift" not in line


@both_ops
def test_every_request_field_has_exactly_one_home(op):
    """Fails when a request field is added: decide which table it belongs to."""
    scope = SCOPE[op]
    homes: dict[str, set[str]] = {}
    for home, fields in {
        "refused": {field for field, _feature, _pred in scope.rejects},
        "ignored": scope.ignored,
        "honoured": scope.honoured,
        "governed": scope.governed,
    }.items():
        for field in fields:
            homes.setdefault(field, set()).add(home)
    assert set(homes) == set(scope.model.model_fields), (
        "put each new field in one of the reject / ignored / honoured / governed tables of "
        "services/engines/ltx25/adapter.py, and drop the ones the schema no longer has"
    )
    assert {field: home for field, home in homes.items() if len(home) > 1} == scope.shared


@both_ops
def test_every_governor_is_itself_refused(op):
    """A sub-parameter needs no ruling of its own only while its governor is a 422."""
    refused = {field for field, _feature, _pred in SCOPE[op].rejects}
    assert set(SCOPE[op].governed.values()) <= refused


#: Honoured outside the adapter: preprocessing and the finished mp4's recipe.
_APP_SIDE_HONOURED_FIELDS = {
    "embed_mp4_metadata",
    "dynamic_prompts_enabled",
    "dynamic_prompts_link_seed",
    "dynamic_prompts_write_template",
}


@both_ops
def test_honoured_fields_are_read_by_the_backend_and_ignored_ones_are_not(op):
    scope = SCOPE[op]
    source = inspect.getsource(getattr(ltx25._RealBackend25, op))

    def is_read(field: str) -> bool:
        needle = scope.read_as.get(field, f"{scope.arg}.{field}")
        return re.search(re.escape(needle) + r"\b", source) is not None

    assert {f for f in scope.honoured if not is_read(f)} == _APP_SIDE_HONOURED_FIELDS
    assert {f for f in scope.ignored if is_read(f)} == scope.ignored_but_recorded


def test_the_nested_chain_clip_fields_are_all_accounted_for():
    """The tables see ``clips`` as one field, so a new field inside a clip fails here."""
    assert set(ChainClip.model_fields) == {
        "prompt", "num_frames", "conditioning_images",  # in the payload
        "references", "source_audio",  # refused (MiniMax H3 only), so never read
    }
    source = inspect.getsource(ltx25._RealBackend25.generate_chain)
    assert "references" not in source
    assert "clip.source_audio" not in source and "clips[i].source_audio" not in source


# --------------------------------------------------------------------------- #
# 3) seams
# --------------------------------------------------------------------------- #


def test_the_family_seams():
    """``backend: auto`` probes these paths and assets: a wrong one is no error, just
    one warning and the mock. LTX 2.5 shares that mock, but not the worker log."""
    config = AppConfig()
    be23, be25 = ltx23._RealBackend, ltx25._RealBackend25
    assert be23._engine_python_value(config) == "./.venv-engine/Scripts/python.exe"
    assert be25._engine_python_value(config) == "./.venv-engine-ltx25/Scripts/python.exe"
    assert be25._engine_dir_value(config) == "./engine25"
    assert be25.REQUIRED_ASSETS == ("spatial_upsampler_path",)
    assert ltx25.LTX25Runner._MOCK_BACKEND_CLS is ltx23._MockBackend
    assert be25._LOG_NAME == "ltx25_worker"


def test_sage_availability_delegates_to_the_base_probe_on_the_2_5_venv(tmp_path):
    """The file probe must read LTX 2.5's own venv (LTX 2.3's is fully stocked
    here) and needs both packages; GET /status publishes it before a load."""
    from services.pipeline_manager import PipelineManager

    site23 = tmp_path / ".venv-engine" / "Lib" / "site-packages"
    site25 = tmp_path / ".venv-engine-ltx25" / "Lib" / "site-packages"
    for site in (site23, site25):
        site.mkdir(parents=True)
        (site.parents[1] / "Scripts").mkdir()
    (site23 / "sageattention").mkdir()
    (site23 / "triton").mkdir()

    cfg = AppConfig.model_validate({"model": {"backend": "real"}})
    cfg.model.engine_python = (site23.parents[1] / "Scripts" / "python.exe").as_posix()
    cfg.model.engine_python_ltx25 = (site25.parents[1] / "Scripts" / "python.exe").as_posix()
    descriptor = BaseModelDescriptor(
        id="LTX25", display_name="LTX 2.5", engine_family="ltx25",
        categories={"transformer": CategoryDescriptor("transformer", ("x",), (".gguf",))},
    )

    def _runner() -> ltx25.LTX25Runner:
        return ltx25.LTX25Runner(cfg, build_low_vram_settings(cfg), descriptor)

    assert _runner().sage_available is False
    (site25 / "sageattention").mkdir()
    assert _runner().sage_available is False
    (site25 / "triton").mkdir()
    runner = _runner()
    assert runner.sage_available is True
    assert runner.is_mock is False and runner.worker_sage_available is None
    assert PipelineManager._sage_available(types.SimpleNamespace(runner=runner)) is True


@pytest.mark.parametrize(
    "te_offload, dit_cpu_load, sent",
    [(True, False, ("1", "0")), (False, True, ("0", "1"))],
    ids=["text_encoder_only", "transformer_only"],
)
def test_2_3_child_env_carries_the_two_low_vram_switches(
    ltx25_paths, tmp_path, monkeypatch, te_offload, dit_cpu_load, sent
):
    """They are LTX 2.3's switches: the LTX 2.5 worker gets the project root only."""
    for name in ("LTX_TE_OFFLOAD", "LTX_DIT_CPU_LOAD"):
        monkeypatch.delenv(name, raising=False)
    cfg, _paths, descriptor = ltx25_paths
    cfg.vram.te_offload_text_encoder, cfg.vram.dit_cpu_load = te_offload, dit_cpu_load
    be23 = ltx23._RealBackend(cfg, build_low_vram_settings(cfg), descriptor)
    env = be23._build_child_env(tmp_path)
    assert (env["LTX_TE_OFFLOAD"], env["LTX_DIT_CPU_LOAD"]) == sent
    env25 = _backend(cfg, descriptor)._build_child_env(tmp_path)
    assert not {"LTX_TE_OFFLOAD", "LTX_DIT_CPU_LOAD"} & set(env25)
    assert env25["PYTHONPATH"] == str(tmp_path)
