"""Configuration loading for the Nz-Videomni backend.

Reads ``config.yaml`` into typed Pydantic models. This is the single source of
truth for server, model, VRAM, upload, limits and output settings (spec §11).

CLI overrides (``--port``, ``--api-key``, ``--allow-all-cors``,
``--te-offload``, ``--dit-cpu-load``) are applied in ``main.py``'s
``build_app`` on top of the loaded config; ``--listen`` picks the bind
host there without changing ``ServerConfig``.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, PositiveInt, computed_field

from chain_math import (
    CHAIN_COMFORT_TOKEN_BUDGET,
    RETAKE_WINDOW_MIN_PX,
    STAGE2_V_TILE,
    px_from_v_latent,
)

logger = logging.getLogger("ltx.config")

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

#: The date-time in this server launch's log file names, taken once at import,
#: so the server log and every worker log of one launch share it.
LOG_STAMP = time.strftime("%Y%m%d_%H%M%S")


def log_file(log_dir: Path, name: str) -> Path:
    """This launch's log file for *name* (``server``, ``h3_worker`` ...) under *log_dir*."""
    return log_dir / f"{name}_{LOG_STAMP}.log"


#: ``model:`` keys that no longer exist: the fixed default weight paths they
#: held live in the base-model descriptors (``scripts/manifests/*.json``, see
#: :mod:`services.base_models`).
#: Pydantic ignores unknown keys, so an old ``config.yaml`` still loads — but it
#: would load with its values SILENTLY IGNORED, which is exactly the kind of
#: quiet mismatch that can let a stale path demote the backend to mock. So
#: :func:`load_config` names each survivor once, at WARNING.
#:
#: ``scripts/install_ltx.ps1`` carries the same list (``$DeprecatedModelKeys``)
#: and DELETES those lines from an existing config.yaml, so re-running
#: setup.bat is what ends the warning for good. The warning stays here for the
#: environments that never re-run the installer; a contract test
#: (tests/test_base_model_contract.py) keeps the two lists identical.
DEPRECATED_MODEL_KEYS: tuple[str, ...] = (
    "gguf_transformer_path",
    "gguf_gemma_path",
    "component_video_vae_path",
    "component_audio_vae_path",
    "component_text_projection_path",
    "component_video_vae_pruned_path",
    "spatial_upsampler_path",
    "gemma_root",
)


class IcLoraEntry(BaseModel):
    """Dict-value form of an ``ic_loras`` registry entry.

    Adds a ``preprocess`` kind alongside the safetensors ``path`` so one
    adapter file (e.g. the Union-Control LoRA) can be exposed under several
    logical names that each imply a different raw-video -> control-signal
    conversion in the engine worker. Plain string registry values are also
    valid and are equivalent to ``preprocess="none"``.
    """

    path: str
    preprocess: Literal["none", "canny", "dwpose", "depth"] = "none"


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 18620
    allow_all_cors: bool = False
    api_key: str | None = None
    log_dir: str = "./logs"


class ModelConfig(BaseModel):
    checkpoint_name: str = "ltx-2.3-22b-distilled-1.1"
    pipeline_type: str = "distilled"
    auto_load_on_generate: bool = True

    # Runtime selection. ``backend`` is read by services/engines/ltx/adapter.py
    # (its module docstring has the auto / mock / real rules) and by the mock
    # checks in api/generate.py, api/generate_chain.py and api/generate_alpha.py.
    backend: str = "auto"  # "auto" | "mock" | "real"

    # There is no checkpoint-path setting: the worker payload's
    # ``checkpoint_path`` is a hardcoded "" in the engine adapter's
    # ``_build_load_payload`` (services/engines/ltx/adapter.py), which explains
    # why the pipeline needs the string but never opens it.

    # Fixed default weight paths are not config keys: the transformer / GGUF
    # Gemma / VAE / text-projection / spatial-upsampler / tokenizer paths live in
    # the BASE-MODEL DESCRIPTORS (scripts/manifests/*.json ->
    # services/base_models.py), as ``categories[].default_file`` and ``assets``.
    # A weight path is a property of a base model, not of this server, so a
    # second base model is a new JSON file rather than a second set of config
    # keys. See DEPRECATED_MODEL_KEYS above for what a leftover key in an old
    # config.yaml does (nothing, loudly). The config side keeps the two
    # DIRECTORIES below (manifest_dir / models_dir).

    # First-party engine package (project root ./engine). services/engines/ltx/
    # adapter.py checks for worker.py here, then launches
    # `python -m engine.worker` from the project root (PYTHONPATH = project root).
    engine_dir: str = "./engine"
    # Interpreter that runs the first-party engine worker (torch + cu128 + ltx_core
    # / ltx_pipelines + gguf). The dedicated ./.venv-engine, separate from the
    # app's torch-free ./.venv. Dependency snapshot: engine/venv-engine.freeze.txt.
    engine_python: str = "./.venv-engine/Scripts/python.exe"
    # Interpreter for the LTX 2.5 worker. A SECOND venv, not a second
    # setting for the same one: .venv-engine-ltx25 holds the official LTX-2
    # packages and a transformers major version that cannot coexist with 2.3's
    # in one environment (pins: engine25/venv-engine-ltx25.freeze.txt vs.
    # engine/venv-engine.freeze.txt) — that incompatibility is the whole reason
    # the 2.5 engine is a separate process tree. ``engine_dir`` has no 2.5 twin
    # because the engine25 package location is fixed (it ships in this
    # repository); only the interpreter is an installation detail an operator
    # may have to point elsewhere. Consumed by services/engines/ltx25/adapter.py.
    engine_python_ltx25: str = "./.venv-engine-ltx25/Scripts/python.exe"
    # Interpreter for the MiniMax H3 worker (``python -m engine_h3.worker``). A
    # THIRD venv for the same reason 2.5 has its own: .venv-engine-h3 holds
    # torch cu130, comfy-kitchen (the int8 kernels) and a transformers major
    # for Qwen3-VL that neither LTX venv can share (Docs/MINIMAX_H3_DESIGN.md
    # §10). Consumed by services/engines/h3/adapter.py.
    engine_python_h3: str = "./.venv-engine-h3/Scripts/python.exe"

    # IC-LoRA adapter registry. Maps a server-side adapter NAME (what the API
    # accepts in GenerateRequest.loras[].name — never a filesystem path) to
    # either a bare safetensors path (string form, implies preprocess="none") or
    # an IcLoraEntry (path + preprocess kind, for control adapters like
    # Union-Control that need a raw reference video converted to a control
    # signal before use). An unknown name is rejected (fail loud, no silent
    # skip); with this section absent/empty and no files in lora_dir, every
    # loras request is rejected.
    ic_loras: dict[str, str | IcLoraEntry] = Field(default_factory=dict)

    # Style / character LoRA directory. A drop-in folder scanned by
    # services.lora_registry.LoraRegistry: every ``*.safetensors`` here is
    # exposed under its filename stem as an additional selectable adapter WITHOUT
    # a config edit (mirrors the model-registry directory scan). config.model.ic_loras
    # stays authoritative — a scanned file whose stem (or on-disk path) collides
    # with a registered adapter yields to the registration. A ``<stem>.png`` next
    # to the weight file is served as its GUI thumbnail. Directory-scanned entries
    # are style adapters unless their safetensors metadata carries
    # ``reference_downscale_factor`` (then control). Absent/empty directory -> no
    # scan entries (fresh checkout tolerated).
    lora_dir: str = "./models/LTX23/StyleLoRA"

    # Model-management registries (Docs/MODEL_MANAGEMENT_DESIGN.md).
    # Category-scoped NAME -> path maps mirroring ic_loras: a server-side model
    # NAME (what GET /models lists and POST /pipeline/load accepts in its
    # optional ``models`` block — never a filesystem path) to a project-relative
    # (or absolute) weight file. Absent/empty sections are the norm:
    # services/model_registry.py always injects a "default" entry per category
    # from the base-model descriptor's ``default_file``, and directory scanning
    # discovers additional files in the existing layout without any config edit.
    transformers: dict[str, str] = Field(default_factory=dict)
    text_encoders: dict[str, str] = Field(default_factory=dict)
    video_vaes: dict[str, str] = Field(default_factory=dict)
    audio_models: dict[str, str] = Field(default_factory=dict)

    # Multi-engine foundation (Docs/MULTI_ENGINE_DESIGN.md §4/§5.1). The base
    # models this server knows about are declared by the JSON descriptors in
    # ``manifest_dir`` (services/base_models.py), and every path inside a
    # descriptor is relative to ``models_dir`` — the root of the model store.
    # Named models_dir (not checkpoint_dir): it is the directory the installer
    # populates, not a single checkpoint. Both are directories, not weight
    # files, and both stay in config: the installer and the server must agree
    # on WHERE to look, while WHAT to look for is declared by the descriptors.
    manifest_dir: str = "./scripts/manifests"
    models_dir: str = "./models"


class VramConfig(BaseModel):
    low_vram_mode: bool = True
    low_vram_profile: str = "16gb_safe"
    # fp8_transformer / cpu_offload_text_encoder: FROZEN API CONTRACT. Both are
    # emitted by services/low_vram.py (_STATUS_KEYS + metadata_block) into
    # GET /status and metadata.json, so they must NOT be removed. Neither is
    # propagated to the worker payload: fp8 is chosen at runtime by
    # device_supports_fp8 auto-detection, and CPU text-encode offload is driven
    # by the separate te_offload_text_encoder field (LTX_TE_OFFLOAD env) below.
    fp8_transformer: bool = True
    cpu_offload_text_encoder: bool = True
    # Sequential per-layer CPU offload of the GGUF Gemma during text-encode
    # (caps the ~15GB encode peak to ~a few GB; compute stays on GPU). Wired to
    # the real worker via LTX_TE_OFFLOAD. Default ON.
    te_offload_text_encoder: bool = True
    # Build the DiT (transformer) on CPU and move only non-block submodules to
    # GPU, eliminating the ~16.9GB load-time GPU spike. Wired to the real worker
    # via LTX_DIT_CPU_LOAD. Default ON.
    dit_cpu_load: bool = True
    vae_tiling: bool = True
    attention_tiling: bool = False
    block_swap: bool = False
    block_swap_blocks_on_gpu: int | None = None
    # VAE tiling sizes for the real GGUF engine (0 -> engine default, proven to
    # fit 16GB at small resolutions). Consumed by the subprocess worker.
    vae_spatial_tile_size: int = 0
    vae_temporal_tile_size: int = 0


class CropOutputPreset(BaseModel):
    width: int
    height: int


class GenerationPreset(BaseModel):
    width: int
    height: int
    crop_output: CropOutputPreset | None = None
    num_frames: int


class GenerationDefaults(BaseModel):
    width: int = 512
    height: int = 288
    crop_output: CropOutputPreset | None = None
    num_frames: int = 49
    frame_rate: float = 24.0
    num_inference_steps: int = 8
    guidance_scale: float = 1.0
    seed: int = -1
    pipeline: str = "distilled"
    conditioning_images: list[Any] = Field(default_factory=list)


class UploadConfig(BaseModel):
    dir: str = "./uploads"
    max_image_size_mb: int = 20
    allowed_image_extensions: list[str] = Field(
        default_factory=lambda: [".png", ".jpg", ".jpeg", ".webp"]
    )
    # Video upload (POST /upload/video): the IC-LoRA reference and the other
    # videos the services resolve (see services/video_upload_store.py). Stored
    # as received under uploads/videos/{video_id}/ unless a trim window or a
    # max_frames ceiling cuts it (VideoUploadStore.save); the engine's
    # ffmpeg-based video IO reads these containers.
    max_video_size_mb: int = 200
    allowed_video_extensions: list[str] = Field(
        default_factory=lambda: [".mp4", ".mov", ".webm", ".mkv"]
    )
    # Audio-to-video upload (A2V, POST /upload/audio). Stored as-is (no
    # re-encode) under uploads/audios/{audio_id}/; the engine's PyAV-based audio
    # decode (decode_audio_from_file) reads these containers. Video containers
    # (.mp4/.mov/.webm/.mkv) are accepted too: only their first audio stream is
    # used. Codec validity (and a video with no audio stream) is verified at
    # preflight (ffprobe), not on upload — only extension + size gate.
    max_audio_size_mb: int = 200
    allowed_audio_extensions: list[str] = Field(
        default_factory=lambda: [
            ".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg",
            ".mp4", ".mov", ".webm", ".mkv",
        ]
    )


class ComfortRow(BaseModel):
    """One comfort-budget row for a single engine family.

    ``requires`` is written in SERVER vocabulary — the same request field
    names a ``/generate`` acceleration toggle uses (``attention_backend``,
    ``block_swap_prefetch``, ``keep_resident``, ``fused_gguf_dequant_kernel``,
    ``vae_mode``, ...) — so a client builds its own "effective acceleration"
    dict in the same vocabulary and compares it key-for-key. A profile's
    ``rows`` are tried top-down; the FIRST row whose ``requires`` fully
    matches wins. No row matches -> the client falls back to the scalar keys
    outside this table (``spill_free_frames`` for a single request; the
    WebUI's Chained screen keeps ``chain_comfort_token_budget``), so a family
    with no rows at all, or none that match, is never left without a number.

    ``requires.weight_class`` (``"4bit"``/``"8bit"``/``"q6k"``) is the one key
    that is NOT a request field: the client takes it from
    ``GET /models``'s ``base_models[].transformer_weight_class`` (the class of
    the selected transformer file). Every shipped row carries it. The rows
    themselves live in the base-model manifests' ``comfort`` block
    (``scripts/manifests/*.json``; Docs/COMFORT_LIMIT_TABLE.md §1).
    """

    requires: dict[str, str | bool] = Field(default_factory=dict)
    single_budget: int
    chain_budget: int
    # AlphaGen（POST /generate/alpha）の 1 段原寸モード（軽量モード OFF）の快適上限トークン。
    # サーバーはこの値を読まない（OFF は縮小せず原寸で生成する。オーナー裁定 2026-10-14・
    # Docs/ALPHAGEN_DESIGN.md §24）。操作パネルが OFF の線の位置に使うだけ（台帳 §3-223 の較正対象）。
    # 暫定。ゲート 0（VERIFICATION_LOG §151）で 4bit について決めた「単発の線の半分」を
    # 種別ごとに当てた値（各行の値は、その行の種別の single_budget のちょうど半分）。
    # 較正は後日。既存方針（未較正なら None＝線なし）に対するオーナー裁定（2026-10-07）。
    # None は「線なし」（LTX 2.3 の行など）。
    alpha_gen_budget: int | None = None


class EngineComfortProfile(BaseModel):
    """The comfort-budget rows for one engine family
    (``services.engines.FAMILY_BY_ID`` — "ltx"/"ltx25" — is the id source of
    truth).

    ``spatial_factor``/``temporal_factor`` are LTX's token formula's divisors,
    same formula as ``chain_comfort_token_budget``/``single_comfort_token_budget``
    below: a token is (width // spatial_factor) * (height // spatial_factor)
    per temporal_factor latent frames. Carried per-profile (not a global
    constant) so a future model with a different latent compression ratio can
    override them without touching the client's formula. A rows-line family
    (``single_rows_budget`` set) does not use them.

    ``outpaint_budget`` is the Outpainting (Edit tab) comfort-token budget
    for this family — a fixed per-family line that deliberately does NOT
    vary with the acceleration configuration, and NOT a general rule:
    keeping the all-on-measured line for every configuration is a
    per-family ruling for the two shipped families (J1 —
    VERIFICATION_LOG §98.11 / Docs/COMFORT_LIMIT_TABLE.md §9.2),
    so when a new family is added, LEAVE THIS ``None`` until that family
    has been calibrated and has received its own ruling ("do not copy the
    precedent" is part of J1). ``None`` means "no outpaint line": on a
    token-line family the client then draws no outpaint comfort warning at
    all. A rows-line family (``single_rows_budget`` set; MiniMax H3) also
    keeps this ``None``: its Outpainting is a single generation at the canvas
    size, so the client marks it against ``single_rows_budget`` with the
    canvas's total rows instead (台帳 §1-125; the line itself is unchanged and
    is checked for Outpainting at the GPU gate before the panel ships).
    Advisory-only — the server never
    validates a request against it (unlike ``rows``, which the server also
    reads for Alpha Gen's light-mode shrink; see
    ``LimitsConfig.comfort_budgets``). Single source of truth for the
    numbers: Docs/COMFORT_LIMIT_TABLE.md §9.

    ``single_rows_budget`` is the sequence-rows line S of the Single tab and
    of each Chained (chained generation) clip (the total number of rows
    entering the DiT; MiniMax H3). When it is set (not
    ``None``), the family is a rows-line family: it carries no ``rows``, and
    the client neither matches LTX's rows nor falls back to
    ``spill_free_frames`` for it. Advisory-only — the server never reads it.
    The per-clip S uses the same formula as Single (the 2026-11-08
    calibration confirmed the boundary is the same step; VERIFICATION_LOG
    §199). The key is not renamed.
    Single source of truth for the value and the formula:
    Docs/COMFORT_LIMIT_TABLE.md §17 / §18 / §19 (per-clip inputs).

    ``single_rows_budget_by_quant_class`` overrides that line per H3 weight
    kind: the keys are the kind names (``h3_format.H3_QUANT_CLASSES``, matched
    against GET /models' ``transformer_quant_class``; ``build_comfort_budgets``
    refuses any other key), the values the line for that kind. A kind that is
    not a key, and a ``null`` kind, fall back to ``single_rows_budget``.
    Advisory-only — the server never reads it. Single source of truth for
    the values: Docs/COMFORT_LIMIT_TABLE.md §21.

    The profiles are not defined in code: each base-model manifest's
    ``comfort`` block (``scripts/manifests/*.json``) is validated against this
    model at startup by ``api/context.py``'s ``build_comfort_budgets``.
    pydantic's default ``extra='ignore'`` applies, so a manifest key that is
    not declared on this class is silently dropped and never reaches
    ``/config``: a new key must be added here.
    """

    spatial_factor: int = 32
    temporal_factor: int = 8
    rows: list[ComfortRow] = Field(default_factory=list)
    outpaint_budget: int | None = None
    single_rows_budget: int | None = Field(default=None, gt=0)
    single_rows_budget_by_quant_class: dict[str, PositiveInt] = Field(default_factory=dict)


# キーフレーム画像（conditioning_images）の枚数上限。設定項目ではなく契約定数で、
# 全系統（LTX 2.3 / 2.5 / MiniMax H3）に共通する。値は公式 LTX Desktop の
# LOCAL_MULTI_KEYFRAME_MAX_COUNT に揃える。
MAX_CONDITIONING_IMAGES = 10


class LimitsConfig(BaseModel):
    max_width: int = 1920
    max_height: int = 1088
    max_num_frames: int = 481

    @computed_field
    @property
    def max_conditioning_images(self) -> int:
        """入力項目ではない（config.yaml に書かれていても extra='ignore' で無視される）。"""
        return MAX_CONDITIONING_IMAGES

    phase1_max_concurrent_jobs: int = 1
    low_vram_disabled_required: bool = False
    # 解像度別 spill-free フレーム数（16GB 実測, Docs/RESOLUTION_DURATION_CAPABILITY.md §8.4）。API は 481f まで受けるが、
    # これを超えると shared へ溢れ ~2-4x 低速化（OOM せず）→ クライアント UI で警告する。
    # キーは "WxH" 生成サイズ文字列（client が引きやすい形式）。
    spill_free_frames: dict[str, int] = Field(default_factory=dict)
    # V2V continuation (POST /generate/chain source_video.context_frames). Bounds
    # advertised via /config so a UI can build the control. On LTX context_frames
    # is 8n+1 and the min is checked by services/engines/ltx/chain_rules.py; the
    # 145 max is a conservative cap checked by the schema (keeps the frozen head
    # inside one stage-2 tile — see api.models.SourceVideoSpec). Defaulted so a
    # config.yaml without these keys parses.
    v2v_context_frames_default: int = 73
    v2v_context_frames_min: int = 25
    v2v_context_frames_max: int = 145
    # End source (POST /generate/chain end_source.context_frames): how many
    # pixel frames at the very END of the chain come from the uploaded video /
    # still. Advertised via /config so a UI can build the control. A MULTIPLE OF
    # 8, not 8n+1 — a tail band is counted back from the end in whole latent
    # groups and never touches the causal VAE's lone keyframe latent (see
    # chain_math.v_tail_latents).
    #
    # THE CLIP COUNT AND THE PRESENCE OF A START SOURCE PICK THE GEOMETRY, AND
    # THE OUTPUT LENGTH DOES NOT CHANGE IN ANY OF THEM. ONE clip -> "in_window":
    # the band is the clip's OWN tail. TWO OR MORE without a source_video ->
    # "reverse": the band is the LAST clip's own tail and the clips are generated
    # last-to-first towards it. TWO OR MORE *with* a source_video -> "bridge":
    # the clips are generated forwards as usual and only the LAST one is
    # conditioned at both ends (のり代 at its head, the band at its tail), so the
    # chain fills the span between the two uploads. (chain_math also keeps an
    # "internal_segment" geometry, which appends the band and grows the output
    # by it; the API never selects it.)
    #
    # THE DEFAULT 72 IS THE CONTRACT'S DEFAULT, NOT A RECOMMENDED VALUE. The
    # real-run comparison settled on an 8-frame anchor (a longer band spends the
    # window re-rendering the material and costs the generator its invention),
    # and the frontend always sends context_frames=8 explicitly. Sources of
    # truth: VERIFICATION_LOG §61 and api.models.EndSourceSpec.
    #
    # 136 IS THE OPERATIONAL CEILING ON THE AUTOMATIC BAND LENGTH, NOT A
    # GEOMETRIC LIMIT. The band may span as many stage-2 tiles as it needs
    # (ChainLayout.end_tile_bands is the per-tile freeze plan), so no window
    # geometry bounds it. 136 == 17 latent frames ~= 5.67 s at 24 fps is simply
    # the edge of the measured region, kept so nobody ships an unvalidated one.
    # Raising it is an edit to this default (api/models.py validates against
    # LimitsConfig(), not config.yaml, which only changes the value /config
    # publishes) plus a real-run quality gate, and it applies
    # to every stage-2 window preset alike, so a client can trust
    # end_context_frames_max unconditionally (unlike retake_window_max_frames,
    # which really is preset-dependent). The geometry truth stays in chain_math.
    end_context_frames_default: int = 72
    end_context_frames_min: int = 8
    end_context_frames_max: int = 136
    # Retake window length (POST /generate/chain, clips[0].num_frames when a
    # ``retake`` block is present). Published via /config so a UI can bound its
    # window control. 8n+1 like every other frame count. THESE TWO PUBLISH THE
    # DEFAULT ("standard") STAGE-2 WINDOW'S NUMBERS: the max is
    # px_from_v_latent(STAGE2_V_TILE) == chain_math.retake_max_window_px(22) ==
    # 169, the largest window that still refines as ONE stage-2 window.
    #
    # The ceiling is NOT a constant across windows: retake is allowed with every
    # tiled stage2_window, and the real ceiling is retake_max_window_px(v_tile)
    # = 8*v_tile-7 (e.g. 145 for "high_resolution", 481 for "w61"). The server
    # enforces the per-preset bound in chain_math.compute_chain_layout (a longer
    # window is a 422 naming the concrete ceiling); a CLIENT that offers other
    # windows must mirror the same formula for its own slider bound rather than
    # trusting retake_window_max_frames unconditionally. The floor (73) is
    # preset-independent — it is a quality bound, not a geometric one. The
    # geometry truth stays in chain_math.
    retake_window_min_frames: int = RETAKE_WINDOW_MIN_PX
    retake_window_max_frames: int = px_from_v_latent(STAGE2_V_TILE)
    # Compatibility values (for clients that do not know the comfort_budgets
    # table below, and the fall-back when no row of that table matches).
    # PURELY CLIENT ADVICE: the server never consults either — no request is
    # rejected, clamped or altered by them. A token is
    # (width//32) * (height//32) * latent frame count.
    #
    # chain_comfort_token_budget: one stage-2 window of a chain. The default
    # mirrors chain_math.CHAIN_COMFORT_TOKEN_BUDGET.
    chain_comfort_token_budget: int = CHAIN_COMFORT_TOKEN_BUDGET
    # single_comfort_token_budget: one Create (single-shot `/generate`)
    # request — a different workload from a chain window, never to be
    # confused with it. Literal (no chain_math constant to mirror).
    single_comfort_token_budget: int = 44880
    # Comfort-budget TABLE, keyed by engine family id
    # (services.engines.FAMILY_BY_ID: "ltx"/"ltx25"). Advisory for the
    # clients, like the two values above, with ONE server-side reader: Alpha
    # Gen's light mode fits its working size under a row's ``single_budget``
    # (api/generate_alpha.py ``light_mode_budget``). No other request is
    # rejected, clamped or altered by it. Its source of truth is the base-model manifests'
    # ``comfort`` block (scripts/manifests/*.json); ``AppContext`` fills this
    # field at startup (api/context.py build_comfort_budgets). It can NOT be
    # overridden from config.yaml: load_config drops a ``comfort_budgets`` key
    # there with a WARNING. Calibration: Docs/COMFORT_LIMIT_TABLE.md §1.
    comfort_budgets: dict[str, EngineComfortProfile] = Field(default_factory=dict)


class OutputConfig(BaseModel):
    dir: str = "./outputs"
    save_metadata_json: bool = True
    keep_raw_frames: bool = False


class TrackingConfig(BaseModel):
    """Object tracking — the utility-AI module, NOT a base model.

    FOUR KEYS, AND THAT IS THE WHOLE SECTION. Everything else about tracking is
    a module constant in ``services/tracking_manager.py`` (``IDLE_TIMEOUT_S``,
    ``MAX_FRAME_BYTES``) or a plugin-side setting the server never sees (the
    lost threshold, smoothing, keyframe stride). A knob here would be a promise
    to support every value of it.

    This section is deliberately ABSENT from ``config.yaml.example``: tracking is
    an opt-in install (``install-UETrack.bat``) whose defaults are correct for
    every machine that ran it, so an operator has nothing to fill in.

    See Docs/OBJECT_TRACKING_DESIGN.md §6.4.
    """

    # "uetrack" (the real CPU worker) or "mock" (in-process fake, used by the
    # test suite and for wiring checks on a machine with no weights). Any other
    # value takes the real path — same loose typing as ``ModelConfig.backend``,
    # and a typo lands on the worker, which then reports itself as not
    # installed rather than failing the whole server at boot.
    backend: str = "uetrack"
    # Interpreter that runs `python -m tracking.worker`: the dedicated CPU-only
    # ./.venv-utils. A THIRD venv next to the two engine ones, for the same
    # reason they are separate from each other — CPU torch cannot share an
    # environment with the cu128 builds. Same shape as
    # ``ModelConfig.engine_python``; dependency snapshot:
    # tracking/venv-utils.freeze.txt.
    utils_python: str = "./.venv-utils/Scripts/python.exe"
    # Weight location, relative to ``model.models_dir`` — alongside
    # Preprocessors/, i.e. in the part of the model store that belongs to no
    # base model, because the tracker is not one.
    model_dir: str = "UETrack"
    checkpoint: str = "uetrack_base.safetensors"


class DynamicPromptsConfig(BaseModel):
    """Dynamic Prompts wildcard directory settings."""

    wildcards_dir: str = "./wildcards"


class AppConfig(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    vram: VramConfig = Field(default_factory=VramConfig)
    generation_presets: dict[str, GenerationPreset] = Field(default_factory=dict)
    generation_defaults: GenerationDefaults = Field(default_factory=GenerationDefaults)
    upload: UploadConfig = Field(default_factory=UploadConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    dynamic_prompts: DynamicPromptsConfig = Field(default_factory=DynamicPromptsConfig)

    # Server RUNTIME STATE file (services/runtime_state.py): the last
    # active base model + per-base category selection, so a restart resumes the
    # combination the operator had chosen. Top level rather than inside a
    # section because it belongs to no one subsystem — and it is a CACHE, not a
    # setting: deleting it is always safe. Project root by default, gitignored.
    state_file: str = "./state.json"

    # ----- convenience path helpers (always absolute, project-rooted) -----

    def _abs(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()

    @property
    def output_dir(self) -> Path:
        return self._abs(self.output.dir)

    @property
    def upload_dir(self) -> Path:
        return self._abs(self.upload.dir)

    @property
    def log_dir(self) -> Path:
        return self._abs(self.server.log_dir)

    @property
    def manifest_dir(self) -> Path:
        """Directory holding the base-model descriptors (scripts/manifests)."""
        return self._abs(self.model.manifest_dir)

    @property
    def models_dir(self) -> Path:
        """Root of the model store; descriptor paths are relative to it."""
        return self._abs(self.model.models_dir)

    @property
    def state_path(self) -> Path:
        """Absolute path of the runtime-state file (see :attr:`state_file`)."""
        return self._abs(self.state_file)

    @property
    def wildcards_dir(self) -> Path:
        """Directory holding Dynamic Prompts wildcard files (``.txt`` / ``.yaml`` / ``.yml``)."""
        return self._abs(self.dynamic_prompts.wildcards_dir)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load ``config.yaml`` into an :class:`AppConfig`.

    Missing file falls back to model defaults so the server can still boot.
    """
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        return AppConfig()
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    _warn_deprecated_model_keys(raw)
    _drop_comfort_budgets_override(raw)
    return AppConfig.model_validate(raw)


def _drop_comfort_budgets_override(raw: Any) -> None:
    """Drop ``limits.comfort_budgets`` from ``config.yaml``, with one WARNING.

    The table's source of truth is the base-model manifests' ``comfort`` block
    and ``AppContext`` overwrites the field at startup anyway, so a yaml value
    could never take effect. Dropping it here (rather than letting it be
    silently replaced later) names the ignored key on screen, the same way
    :func:`_warn_deprecated_model_keys` does for the moved ``model:`` keys.
    """
    limits = raw.get("limits") if isinstance(raw, dict) else None
    if not isinstance(limits, dict) or "comfort_budgets" not in limits:
        return
    limits.pop("comfort_budgets")
    logger.warning(
        "config.yaml の limits.comfort_budgets は廃止され、記述子(scripts/manifests)"
        "の comfort へ移りました。値は無視されます。"
    )


def _warn_deprecated_model_keys(raw: Any) -> None:
    """Name every ``model:`` key that moved into the base-model descriptors.

    Pydantic's default ``extra='ignore'`` means such a key is harmless — the
    file still loads and the server still starts. It is also invisible, which
    is the problem: the operator edits a path, nothing changes, and the reason
    is nowhere on screen. One WARNING per surviving key says where it went.
    """
    model = raw.get("model") if isinstance(raw, dict) else None
    if not isinstance(model, dict):
        return
    for key in DEPRECATED_MODEL_KEYS:
        if key in model:
            logger.warning(
                "config.yaml の model.%s は廃止され、記述子(scripts/manifests)側へ"
                "移りました。値は無視されます。",
                key,
            )
