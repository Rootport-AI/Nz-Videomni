"""Pydantic schemas — the external API contract (spec §6).

Conditioning accepts multiple keyframes (cap ``MAX_CONDITIONING_IMAGES``),
arbitrary ``frame_idx`` (snapped server-side onto the active family's keyframe
grid and clamped into range — LTX's is the official ``0``-or-``8n+1`` latent
grid), and per-item ``strength`` (omitted = the family's default).
``num_pixel_frames`` (multi-frame keyframe conditioning) is not part of the
request. LTX's numeric constraints are FROZEN as the final-form API so that
frontends (the AviUtl2 plugin, and any other client of the same API such as
a DaVinci Resolve script) do not break: ÷64 generation resolution, 8n+1 frame
counts, and the distilled 8-step / CFG=1.0 requirement. Do not relax those
rules without revisiting the spec.

For the single ``POST /generate`` those rules are not checked in
:class:`GenerateRequest` itself: they are a fact about the engine family,
so each adapter declares them as ``REQUEST_RULES`` (LTX's table is
services/engines/ltx/request_rules.py) and ``services.engines.validate_for_family``
applies them once the active family is known — with LTX's messages, in a 422
of the pydantic shape. ``POST /generate/chain`` follows the same route: the
chain schema keeps only the checks true of every family, and each adapter's
``validate_chain`` (LTX's is services/engines/ltx/chain_rules.py, MiniMax
H3's its own) is applied by ``services.engines.validate_chain_for_family``.

Resolution note: ``width``/``height`` are the *generation* size and must be a
multiple of **64** on LTX — the two-stage distilled pipeline generates stage-1
at half resolution then 2x-upsamples, so the requested size must be divisible
by 64 (``ltx_pipelines`` ``assert_resolution(is_two_stage=True)``). Any non-64
final display size (e.g. 960x540) is obtained via ``crop_output``.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, get_args

from pydantic import BaseModel, Field, field_validator, model_validator

from chain_math import ceil64
from config import LimitsConfig, MAX_CONDITIONING_IMAGES
from h3_chain_math import LATENT_ANCHOR_MAX_CAP_COLOR_PCT, LATENT_ANCHOR_MAX_CAP_CONTRAST_PCT
from services.engines.ltx.request_rules import (
    FRAME_RATE_MAX,
    FRAME_RATE_MIN,
    NUM_FRAMES_MAX,
    NUM_FRAMES_MIN,
)

# Pydantic-declared DEFAULTS only (no config.yaml file I/O) — the single place
# the V2V and end-source context_frames bounds are sourced from, so these
# validators judge by config.py's defaults. GET /config advertises the values
# read from config.yaml, so a config.yaml override of these keys changes what is
# advertised but not what is validated. See SourceVideoSpec.validate_context_frames,
# EndSourceSpec.validate_end_source and the LTX family's V2V checks
# (services/engines/ltx/chain_rules.py validate_ltx_chain, which reads the V2V
# minimum from here).
_LIMITS_DEFAULTS = LimitsConfig()

# Outpainting: the smallest keep-rectangle side we accept.
#
# The Laplacian-pyramid blend dilates its mask AFTER shrinking it to a 64px long
# side, so a radius of r pixels there costs ``r * canvas_long_side / 64`` real
# pixels — about 150px at a 1920px canvas with the official r=5. That dilation
# grows the *generated* region inward from every padded side, so a keep
# rectangle can be replaced by generated content even at 256: with bands on
# both the left and the right, a 256-wide keep rectangle on a 1920-wide canvas
# keeps 0 of its 256 columns at the stage-1 default r=5 (120 at the stage-2
# default r=2; 96 at r=5 on a 1024-wide canvas; 0 at r=2 on a 4096-wide one).
# 256 is therefore a flat floor that only stops the pathological case (a keep
# rectangle of a few dozen pixels); it is NOT a bound derived from the canvas
# size and the radius, and it does not guarantee that the kept pixels survive.
#
# ``engine/outpaint/canvas.py`` carries the same number as a defence-in-depth
# check. It is duplicated rather than shared because the app venv and the engine
# venv never import each other (services/engines/ltx/adapter.py's module
# docstring); the API is the enforcing layer, so drift can only ever make the
# engine stricter — a loud ValueError, never a silently wrong result.
OUTPAINT_MIN_KEEP_SIDE = 256

# Inpainting (``Docs/INPAINTING_DESIGN.md`` §6.2): the smallest side we accept
# for the SOURCE video.
#
# Numerically the same 256 as ``OUTPAINT_MIN_KEEP_SIDE`` above, and deliberately
# a DIFFERENT NAME with a different reason, because the two rules protect
# different things and could legitimately move apart. Outpainting's floor
# protects the KEPT rectangle from a mask dilation that eats inwards from the
# canvas edge. This one protects the CANVAS ITSELF: the canvas is the source
# rounded UP to a multiple of 128, and stage 1 runs at half of it through a VAE
# with a 32px patch stride — below 256 the stage-1 frame is 128px or less and
# the model has no context around the mask to work from at all.
#
# ``engine/inpaint/canvas.py`` carries the same number as a defence-in-depth
# check, duplicated rather than shared for the reason stated above: the app venv
# and the engine venv never import each other.
INPAINT_MIN_SOURCE_SIDE = 256

# The canvas grid. Both canvas sides must be multiples of 128. The video VAE's
# spatial stride is 32 in both engines and stage 1 runs at half the canvas
# size, which alone needs 64; 128 is the grid ``reference_resolution_invalid``
# already enforces for every reference-video job.
INPAINT_CANVAS_MULTIPLE = 128


def round_up_128(value: int) -> int:
    """Smallest multiple of :data:`INPAINT_CANVAS_MULTIPLE` that is >= ``value``.

    The app-side twin of ``engine.inpaint.canvas.round_up_128``. Duplicated for
    the reason ``INPAINT_MIN_SOURCE_SIDE`` is: the app venv and the engine venv
    never import each other. The API is the enforcing layer — it ffprobes the
    source and refuses a request whose canvas does not match — so drift could
    only ever make the engine stricter, where it surfaces as a loud ValueError
    rather than a silently wrong picture.

    >>> round_up_128(1280), round_up_128(1920), round_up_128(1080)
    (1280, 1920, 1152)
    """
    if value <= 0:
        raise ValueError(f"round_up_128 needs a positive size, got {value}")
    return -(-int(value) // INPAINT_CANVAS_MULTIPLE) * INPAINT_CANVAS_MULTIPLE


def round_up_32(value: int) -> int:
    """Smallest multiple of 32 that is >= ``value``: MiniMax H3's inpaint canvas
    (台帳 §1-124). H3 has no green canvas and no half-resolution stage 1, so its
    grid is the video VAE's own 32px spatial stride, not
    :data:`INPAINT_CANVAS_MULTIPLE`. The pad (0-31px on the right/bottom) is
    mirrored by the engine and cut off again after decode.

    >>> round_up_32(1280), round_up_32(1920), round_up_32(1080)
    (1280, 1920, 1088)
    """
    if value <= 0:
        raise ValueError(f"round_up_32 needs a positive size, got {value}")
    return -(-int(value) // 32) * 32

# attention_backend の既定値。3 つの要求（GenerateRequest・GenerateChainRequest・
# AlphaGenRequest）と mcp_server/tools/generate.py がこの定数を読む。
# gradio_ui/handlers.py は（HTTP 越しのクライアントなので）import せず同名の写しを
# 持ち、tests/test_gradio_handlers.py が一致を確かめる。操作パネルの写しは webui の
# shell/accelerationSettings.ts。クライアントはこの定数と違う値のときだけキーを送る。
ATTENTION_BACKEND_DEFAULT = "sage"

# block_swap_prefetch's own default (the real-device gate and the default-on
# decision are recorded in Docs/VERIFICATION_LOG.md §44). Named (unlike most
# Field defaults in this file) because it is the SINGLE SOURCE this module's
# two Field(...) defaults below both read, AND the value mcp_server/tools/
# generate.py imports directly (mcp_server already sits in the same process/
# repo as api/, same precedent as services/*.py's existing `from api.models
# import ...`). gradio_ui/handlers.py deliberately does NOT import this — it
# keeps its own mirrored constant (`BLOCK_SWAP_PREFETCH_DEFAULT`) with an
# explicit cross-reference comment instead, since gradio_ui talks to the
# backend purely over HTTP. If this value changes, update it here and move
# gradio_ui's mirror + mcp_server's import target in the same change.
BLOCK_SWAP_PREFETCH_DEFAULT = True

# keep_resident（モデル骨格のジョブ間常駐）の既定値。クライアントはこの定数と
# 違う値のときだけキーを送る（block_swap_prefetch と同じ扱い）。既定で有効に
# しないのはオーナー確定（メインメモリを大きく常駐で持つ機能を、メモリ量の
# 分からない環境で勝手に有効化しない。常駐量の実測は Docs/VERIFICATION_LOG.md
# §48）。名前付き定数にしている理由は BLOCK_SWAP_PREFETCH_DEFAULT と同じ：
# この2つの Field 既定と mcp_server/tools/generate.py の import 元を1箇所に
# 集約するため。gradio_ui/handlers.py は（HTTP越しのクライアントなので）
# import せず自前のミラー定数を持つ——変えるときは両方＋MCPを同じ変更で動かすこと。
KEEP_RESIDENT_DEFAULT = False

# keep_resident_embeddings（LTX 2.5 の埋め込み処理器のジョブ間常駐）の既定値。
# クライアントはこの定数と違う値のときだけキーを送る（上の定数と同じ扱い）。
# 名前付き定数にしている理由は上の2つと同じ：このファイルの2つの Field 既定と、
# mcp_server/tools/generate.py の import 元、そして gradio_ui/handlers.py の
# ミラー定数（Gradio は HTTP 越しのクライアントなので import せず自前で持つ）を
# 1箇所に集約するため——**変えるときは正本（ここ）＋gradio_ui のミラー＋MCP の
# import 元の3点を同じ変更で動かすこと**。
KEEP_RESIDENT_EMBEDDINGS_DEFAULT = False

# fused_gguf_dequant_kernel（GGUF 逆量子化の Triton 1カーネル化）の既定値。
# 実機ゲートと既定を有効にした判断は Docs/VERIFICATION_LOG.md §51。
# クライアントはこの定数と違う値のときだけキーを送る（block_swap_prefetch と
# 同じ扱い）。名前付き定数にしている理由は BLOCK_SWAP_PREFETCH_DEFAULT /
# KEEP_RESIDENT_DEFAULT と同じ：この2つの Field 既定と
# mcp_server/tools/generate.py の import 元を1箇所に集約するため。
# gradio_ui/handlers.py だけは（HTTP越しのクライアントなので）import せず自前の
# ミラー定数を持つ——**変えるときは正本（ここ）＋gradio_ui のミラー＋MCP の
# import 元の3点を同じ変更で動かすこと**。
FUSED_GGUF_DEQUANT_KERNEL_DEFAULT = True

# embed_mp4_metadata（完成した mp4 への生成条件の埋め込み）の既定値。
# A1111 の enable_pnginfo と同じく既定で書き込み、利用者が明示的に外す設計。
# クライアントはこの定数と違う値のときだけキーを送る（block_swap_prefetch と
# 同じ扱い）。名前付き定数にしている理由は上の定数群と同じ：このファイルの
# 2つの Field 既定と mcp_server/tools/generate.py の import 元を1箇所に集約する
# ため。gradio_ui/handlers.py は（HTTP越しのクライアントなので）import せず
# 自前のミラー定数を持つ——**変えるときは正本（ここ）＋gradio_ui のミラー＋
# MCP の import 元の3点を同じ変更で動かすこと**。
EMBED_MP4_METADATA_DEFAULT = True

# vram16_mode（MiniMax H3 の VRAM 16GB mode）の H3 での既定値（オーナー裁定 44:
# H3 では既定 on・off も選べる）。スキーマの Field 既定は None（＝系統の既定）で、
# この値は H3 アダプタの REQUEST_RULES.flag_defaults が validate_for_family で
# 書き戻す（H3 アダプタの flag_defaults がこの定数を読む）。名前付き定数に
# している理由は上の定数群と同じ：gradio_ui/handlers.py のミラー定数（Gradio は
# HTTP 越しのクライアントなので import せず自前で持つ）と、MCP の説明文
# （mcp_server/tools/generate.py。引数の既定は None＝送らないので値は import
# せず、説明文に「H3 では既定 on」と書く）を1箇所に集約するため——**変えるとき
# は正本（ここ）＋gradio_ui のミラー＋MCP の説明文の3点を同じ変更で動かすこと**。
# 操作パネルにも同じ値の写し（webui の shell/accelerationSettings.ts の
# VRAM16_MODE_SERVER_DEFAULT）があり、あわせて動かす。
VRAM16_MODE_DEFAULT_H3 = True

# Dynamic Prompts（全ベースモデル共通・アプリ層前処理）の既定値。
# クライアント（WebUI）はこの定数と違う値のときだけキーを送る。
DYNAMIC_PROMPTS_ENABLED_DEFAULT = False
DYNAMIC_PROMPTS_LINK_SEED_DEFAULT = False
DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT = True


class CropOutput(BaseModel):
    width: int = Field(..., ge=32)
    height: int = Field(..., ge=32)


class ConditioningImage(BaseModel):
    image_id: str
    frame_idx: int = Field(0, ge=0)
    # None = the family's default, written back by RequestRules.normalize_keyframes
    # (LTX: 0.8). A family without a keyframe strength (MiniMax H3) keeps None.
    strength: float | None = Field(None, ge=0.0, le=1.0)
    crf: int | None = None


class LoraSpec(BaseModel):
    """One IC-LoRA adapter reference.

    ``name`` is a SERVER-SIDE registered adapter name (resolved to a safetensors
    path via ``config.model.ic_loras`` registrations or files scanned from
    ``config.model.lora_dir``) — NOT a filesystem path. Path-like names
    (containing ``/``, ``\\`` or ``..``) are rejected so a client can never point
    the server at an arbitrary file. The bounds of ``strength`` are declared on
    its Field.
    """

    name: str = Field(..., min_length=1, max_length=200)
    strength: float = Field(1.0, gt=0.0, le=2.0)
    # audio_strength: 映像軸（strength）とは独立した音声軸の適用強度。省略
    # （None）なら音声側も strength に追従する。
    # 0 は音声側の重みを一切適用しない（=スキップ）——映像目的で訓練された
    # style LoRA の音声側差分が生成音声を壊す事例（雑音・音割れ）への対処。
    # strength と異なり 0 を許容する（gt=0.0 ではなく ge=0.0）。
    audio_strength: float | None = Field(None, ge=0.0, le=2.0)

    @model_validator(mode="after")
    def validate_name_is_not_a_path(self) -> "LoraSpec":
        if "/" in self.name or "\\" in self.name or ".." in self.name:
            raise ValueError(
                "lora name must be a registered adapter name, not a path "
                "(no '/', '\\' or '..')"
            )
        return self


class OutpaintSpec(BaseModel):
    """Canvas extension (outpainting). Reproduces the official Lightricks
    ``LTX-2.3_ICLoRA_Outpaint_Two_Stage_Distilled`` ComfyUI workflow.

    Geometry contract: ``GenerateRequest.width`` / ``height`` are the FINAL
    CANVAS, and the four pads are cut out of it — the keep rectangle is
    ``width - pad_left - pad_right`` by ``height - pad_top - pad_bottom`` and
    must equal the reference video's own resolution (the endpoint verifies this
    with ffprobe and rejects a mismatch). Deriving the canvas from the pads
    instead would give geometry two sources of truth, and the existing
    128-multiple rule already applies to ``width``/``height``, so the canvas is
    the natural place to anchor it. The source video is never resized.

    ``align_h`` / ``align_v`` are deliberately NOT part of this contract: the
    alignment choice is a UI affordance for *distributing* the pads, and pads do
    not determine an alignment uniquely, so the four numbers are both the more
    precise and the only necessary record.

    PER-FAMILY SHAPE (台帳 §1-125). The source video arrives by exactly one of
    two routes, and which one is the family's rule, not this schema's:

    * LTX 2.3 / 2.5: ``GenerateRequest.reference_video_id`` (the source becomes
      the green canvas the In-Outpainting IC-LoRA reads), with both blend
      dilations and ``freeze_source_audio``. ``source_video_id`` and
      ``audio_strength`` are refused (services/engines/ltx/request_rules.py).
    * MiniMax H3: ``source_video_id`` (the source's tokens are fixed and the
      rest is generated; no IC-LoRA, no green canvas), with
      ``blend_dilation_stage1`` as the paste-back's feather and
      ``audio_strength`` as the source audio's Strength. ``reference_video_id``
      is refused as ``reference_video``, an explicit ``freeze_source_audio`` is
      refused, ``blend_dilation_stage2`` is ignored (H3 has one stage), and an
      omitted ``blend_dilation_stage1`` / ``audio_strength`` becomes the
      published default (``constraints.outpaint``;
      services/engines/h3/adapter.py ``validate_request``).
    """

    pad_left: int = Field(0, ge=0, le=4096)
    pad_right: int = Field(0, ge=0, le=4096)
    pad_top: int = Field(0, ge=0, le=4096)
    pad_bottom: int = Field(0, ge=0, le=4096)

    # Laplacian-pyramid blend dilation for the two blends (after stage 1 at half
    # resolution, and after stage 2 at full resolution). The official workflow's
    # own values are 5 and 2 (nodes 5266 / 5226) and its note calls this "the
    # most important parameter".
    #
    # This IS surfaced in the UI. The AviUtl2 WebUI's Outpainting panel shows it
    # as a single "マスクブラー" (mask blur) slider over this very 0-15 stage-1
    # range, with stage 2 following at the workflow's own 5:2 ratio so the two
    # can never drift apart. Two things stay hidden behind that one control: the
    # numbers the user reads are the resulting band in full-resolution pixels
    # (the step count means nothing without a canvas size), and both keys are
    # omitted from the request entirely while they sit at these defaults — so a
    # server that predates the fields still accepts a default outpaint request.
    blend_dilation_stage1: int = Field(5, ge=0, le=15)
    blend_dilation_stage2: int = Field(2, ge=0, le=15)

    # Freeze the source video's own audio latent across both stages. The
    # official workflow does this and notes "Frozen audio helps guiding
    # outpainting to be consistent with the sounds in the video" (node 5392);
    # turning it off lets the model invent audio for the widened frame instead.
    freeze_source_audio: bool = True

    # MiniMax H3's source video: a ``POST /upload/video`` id. Its LTX
    # counterpart is ``GenerateRequest.reference_video_id``; exactly one of the
    # two carries the source (GenerateRequest's validator), and each family
    # refuses the other's. min_length=1: the same rule as
    # ``InpaintSpec.source_video_id``.
    source_video_id: str | None = Field(None, min_length=1)
    # MiniMax H3's source-audio Strength (Retake's meaning: 0 = free audio,
    # 1.0 = the original waveform). ``None`` = the family's default
    # (``constraints.outpaint.audio_strength.default``), written back by the
    # family's rules; LTX refuses the field (its switch is freeze_source_audio).
    audio_strength: float | None = Field(None, ge=0, le=1)

    @property
    def total_pad(self) -> int:
        return self.pad_left + self.pad_right + self.pad_top + self.pad_bottom


class InpaintSpec(BaseModel):
    """Masked partial regeneration (inpainting). Design canon:
    ``Docs/INPAINTING_DESIGN.md`` §6.

    Repaints the white region of a mask video inside an existing clip, using the
    same In-Outpainting IC-LoRA and the same two-stage green-canvas machinery
    outpainting uses — the geometry is what differs.

    GEOMETRY CONTRACT (LTX). ``GenerateRequest.width`` / ``height`` are the CANVAS:
    the source video's own resolution rounded UP to a multiple of 128. The
    source sits at the canvas' top-left (0, 0) and the right/bottom bands are
    sentinel green, cut off again losslessly at the end of the job.

    **The pads are NOT fields here, deliberately.** The server derives them by
    ffprobing the reference video (``canvas − source``), which means the source
    file is the single source of truth for its own size. A pad field would be a
    second one, checkable against nothing, and a client that computed it wrong
    would get a silently mis-framed canvas instead of a 422. The same reasoning
    is why the delivered resolution is the source's rather than a request field:
    there is nothing for a caller to get wrong.

    THE WINDOW IS TWO VALUES, exactly as retake's is: ``window_start_sec`` plus
    ``GenerateRequest.num_frames``. Length is not defined twice. The start is on
    the MATERIAL's timeline (an AviUtl2 ribbon trimmed off the front has already
    had its offset subtracted by the caller), and the server cuts the window out
    of the upload before anything else happens.

    PER-FAMILY SHAPE (台帳 §1-124). The source video arrives by exactly one of
    two routes, and which one is the family's rule, not this schema's — the
    same split ``OutpaintSpec`` uses:

    * LTX 2.3 / 2.5: ``GenerateRequest.reference_video_id``, a canvas that is
      the source rounded up to a multiple of 128 (the green canvas above), and
      exactly one control LoRA (the In-Outpainting IC-LoRA) to read it.
      ``source_video_id`` and ``audio_strength`` are refused.
    * MiniMax H3: ``inpaint.source_video_id``, a canvas that is the source
      rounded up to a multiple of 32 (``round_up_32``; no green canvas, no
      IC-LoRA), with ``blend_dilation_stage1`` as the paste-back's feather and
      ``audio_strength`` as the source audio's Strength.
      ``blend_dilation_stage2`` is ignored (H3 has one stage).
    """

    # The mask video from POST /upload/video. White (>= 128) marks the pixels to
    # repaint; the binarisation happens on the receiving side, twice — once in
    # the ffmpeg filtergraph that paints the canvas and once when the engine
    # decodes the mask for the blend — at the same threshold both times.
    mask_video_id: str = Field(..., min_length=1)

    # Where the window starts on the SOURCE MATERIAL's own timeline.
    window_start_sec: float = Field(0.0, ge=0.0)

    # Laplacian-pyramid blend dilation for the two blends, the same knob and the
    # same 0-15 range outpainting exposes (``OutpaintSpec``). The AviUtl2 panel
    # exposes both as integer fields ("Stage-1" / "Stage-2", defaults from the
    # panel's ``DEFAULT_BLEND_DILATION_STAGE1`` / ``_STAGE2``) and always sends
    # them; the defaults here stand for any other client. They exist as fields
    # so a sweep on real hardware can vary them without a code change.
    blend_dilation_stage1: int = Field(5, ge=0, le=15)
    blend_dilation_stage2: int = Field(2, ge=0, le=15)

    # MiniMax H3's source video: a ``POST /upload/video`` id. Its LTX
    # counterpart is ``GenerateRequest.reference_video_id``; exactly one of the
    # two carries the source (GenerateRequest's validator), and each family
    # refuses the other's. Same field, same meaning as ``OutpaintSpec``'s.
    # min_length=1: an empty string would pass the validator as the LTX shape
    # (falsy) yet take the H3 branch at the endpoint (``is not None``).
    source_video_id: str | None = Field(None, min_length=1)
    # MiniMax H3's source-audio Strength (0 = free audio, 1.0 = the original
    # waveform). ``None`` = the family's default, written back by the family's
    # rules; LTX refuses the field. Same as ``OutpaintSpec.audio_strength``.
    audio_strength: float | None = Field(None, ge=0, le=1)


class AlphaGenSpec(BaseModel):
    """Alpha Gen (RGB video -> grey alpha-matte video, LTX 2.5 only): the
    INTERNAL block ``POST /generate/alpha`` fills on the ``GenerateRequest`` it
    builds. Design canon: ``Docs/ALPHAGEN_DESIGN.md``.

    GEOMETRY CONTRACT. ``GenerateRequest.width`` / ``height`` are the CANVAS:
    the working size below rounded UP to a multiple of 64 (a factor-1 reference
    needs only the 64-grid). The source sits at the canvas' top-left and the
    right/bottom bands are black, cut off again before the matte is written at
    the source's own size. Only light mode shrinks the source (to fit the
    single comfort budget) and stretches the matte back; the default
    one-stage run keeps the source size (``budget_tokens`` None, and
    metadata.json's ``alpha_gen.scale`` 1.0 — beyond the comfort line it is
    only slower; owner ruling 2026-10-14,
    Docs/ALPHAGEN_DESIGN.md §24).

    **No file path and no source size here, deliberately** — the same rule as
    :class:`InpaintSpec`: the uploaded file is the single source of truth for
    its own size, and a request field cannot make the server read an arbitrary
    path.
    """

    # Where the window starts on the SOURCE MATERIAL's own timeline.
    window_start_sec: float = Field(0.0, ge=0.0)
    # True = the default single full-size stage (Stage-2 skipped); False = the
    # light mode, i.e. the existing two-stage path with the reference attached.
    one_stage: bool = True
    # The size the source is scaled to before padding (aspect kept, even
    # sides). Equal to the source size unless light mode shrank it.
    working_width: int = Field(..., ge=2)
    working_height: int = Field(..., ge=2)
    # The light-mode comfort budget (tokens; the row's ``single_budget``) the
    # working size was fitted under. None = the source was not scaled down:
    # always in the default one-stage run, and in light mode when the family
    # has no comfort value.
    budget_tokens: int | None = None
    # The source's own frame rate, measured by the endpoint with ffprobe (the
    # client never sends it). The window is cut and padded at this rate, so
    # there is no fps conversion (Docs/ALPHAGEN_DESIGN.md §9.2 / §23).
    # ``GenerateRequest.frame_rate`` carries the rounded integer the engine
    # runs with; this is the exact value. None only on a spec built by hand.
    source_fps: float | None = Field(None, gt=0)
    # The same rate as ffprobe's own rational string (e.g. "30000/1001"): the
    # deliverables are re-timed and written at exactly this rate, so a matte
    # lines up frame for frame with its source.
    output_fps: str | None = None


class AlphaGenRequest(BaseModel):
    """Body of ``POST /generate/alpha`` — the thin public face of Alpha Gen.

    The user touches only the input video, the window start, the frame count,
    the seed and the light-mode switch; the prompt, the LoRA and its
    strengths are fixed by the
    server. The fps is not a field: the matte keeps the source's own fps, which
    the server measures. The server measures the source, cuts the window,
    decides the working size and canvas, and builds the internal
    ``GenerateRequest`` (with :class:`AlphaGenSpec` in ``alpha_gen``).

    PASS-THROUGH FIELDS. The acceleration / residency fields below are copied
    from :class:`GenerateRequest` with the SAME names, types and defaults and
    are forwarded verbatim. They are not new knobs: on LTX 2.5 an absent
    ``keep_resident`` / ``keep_resident_embeddings`` key is the RELEASE request
    (``services/engines/ltx25/adapter.py``), so a matte job built from defaults
    would silently drop a user's residency setting. ``keep_text_conditioning``
    is the sixth: an absent key is the same release request for the text
    encoder's kept conditioning (LTX 2.5), so a matte job built from defaults
    would drop what the user keeps between jobs.
    """

    reference_video_id: str = Field(..., min_length=1)
    window_start_sec: float = Field(0.0, ge=0.0)
    num_frames: int = Field(..., ge=9, le=145)
    seed: int = -1
    light_mode: bool = False

    # ── pass-through (GenerateRequest's own fields, same name/type/default) ──
    attention_backend: Literal["sdpa", "sage"] = ATTENTION_BACKEND_DEFAULT
    block_swap_prefetch: bool = BLOCK_SWAP_PREFETCH_DEFAULT
    keep_resident: bool = KEEP_RESIDENT_DEFAULT
    keep_resident_embeddings: bool = KEEP_RESIDENT_EMBEDDINGS_DEFAULT
    fused_gguf_dequant_kernel: bool = FUSED_GGUF_DEQUANT_KERNEL_DEFAULT
    keep_text_conditioning: bool = False

    @field_validator("num_frames")
    @classmethod
    def validate_num_frames(cls, value: int) -> int:
        if (value - 1) % 8 != 0:
            raise ValueError("num_frames must be 8n+1 (9-145)")
        return value


class SingleSourceAudioSpec(BaseModel):
    """Single-generate audio-to-video source (optional, MiniMax H3 only).

    ``audio_id`` is an existing upload from POST /upload/audio. The uploaded
    waveform is encoded to audio latents that hold the generated audio to the
    source, so the video is driven to match it (lip-sync). ``strength`` is how
    hard: the engine's per-row audio mask is ``1 - strength`` (default 0.5; 1.0 freezes the
    source audio exactly and muxes the ORIGINAL waveform back; 0.0 has no
    effect). The owner's viewing found 1.0 gives rigid mouth motion, 0.5 natural.
    Video length is authoritative: the audio is cut to the clip, never padded,
    and a too-short upload is rejected up front (422 SOURCE_AUDIO_TOO_SHORT).

    A DIFFERENT TYPE from the chain's :class:`SourceAudioSpec` on purpose: the
    chain's spec has no strength (its audio is always hard-frozen) and stays
    exactly as it is. Both LTX families refuse this field (422
    FEATURE_UNSUPPORTED, pointing at the chain's ``source_audio``); which
    families take it is published as ``constraints["source_audio"]``.

    **No file path here, deliberately** — the same rule as
    :class:`InpaintSpec`: a request field cannot make the server read an
    arbitrary path.
    """

    audio_id: str = Field(..., min_length=1)
    strength: float = Field(0.5, ge=0.0, le=1.0)


class ChainClipSourceAudioSpec(SingleSourceAudioSpec):
    """One chain clip's own audio-to-video source (``ChainClip.source_audio``;
    optional, MiniMax H3 only, 台帳 §1-120).

    ``audio_id`` and ``strength`` mean what they mean for a single generate
    (:class:`SingleSourceAudioSpec`; the clip's new audio rows get the mask
    value ``1 - strength``, the fixed head stays the previous clip's tail), but
    the chain always decodes its audio: 1.0 does NOT mux the original waveform.
    ``offset_frames`` is the clip's start on that audio's timeline, in frames
    (the operation panel's distribution sends the clip's timeline start S_i
    and every clip names the same upload; a hand-picked audio sends 0). The
    engine reads from sample ``h3_chain_math.clip_audio_start_sample`` (an
    audio latent boundary); no upper bound here, the length is the preflight's
    (422 SOURCE_AUDIO_TOO_SHORT). Both LTX families refuse it (422
    FEATURE_UNSUPPORTED, feature ``source_audio``).
    """

    offset_frames: int = Field(0, ge=0)


class ReferenceInput(BaseModel):
    """One Reference (Ref2VA) input of a single generate or of one chain clip (``ChainClip.references``) (optional, MiniMax H3 only).

    ``id`` is an existing upload of the store ``kind`` names: an ``image_id``
    from POST /upload/image (``picture``), a ``video_id`` from POST
    /upload/video (``video``), an ``audio_id`` from POST /upload/audio
    (``audio``). ``slot`` is the card number on the operation panel (1-based,
    per kind); the prompt's tag for the material carries the same number.
    ``max_sec`` is how many seconds of a video / audio to use from its start
    (the panel sends it only for a card it cut short); a picture has no length
    and must leave it out.

    The counts and the slot ranges are the family's (``ReferenceLimits``,
    checked by ``RequestRules.violation``); both LTX families refuse the field
    (422 FEATURE_UNSUPPORTED).

    **No file path here, deliberately** -- the same rule as
    :class:`SingleSourceAudioSpec`: a request field cannot make the server
    read an arbitrary path.
    """

    kind: Literal["picture", "video", "audio"]
    id: str = Field(..., min_length=1)
    slot: int = Field(..., ge=1)
    max_sec: float | None = Field(None, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_picture_has_no_length(self) -> "ReferenceInput":
        if self.kind == "picture" and self.max_sec is not None:
            raise ValueError(
                "a picture reference takes no max_sec (only video and audio have a length)"
            )
        return self


class GenerateRequest(BaseModel):
    prompt: str = Field(...)
    negative_prompt: str = Field("")

    # NAG（Normalized Attention Guidance, arXiv:2505.21179）— CFG を使わない
    # ネガティブプロンプト手法。蒸留パイプラインは guidance_scale=1.0 固定
    # （CFG 2パス denoise は不可）のため、代わりに cross-attention の出力を
    # 正プロンプト出力と負プロンプト出力から外挿・正規化してブレンドする。1本の
    # negative_prompt が映像・音声どちらの text cross-attention にも効く。既定値
    # （下の nag_scale / nag_tau / nag_alpha の Field 既定）は kijai/ComfyUI-KJNodes
    # の LTX2_NAG 実装と同一。
    nag_enabled: bool = False
    nag_scale: float = Field(11.0, ge=1.0, le=20.0)
    nag_tau: float = Field(2.5, ge=1.0, le=10.0)
    nag_alpha: float = Field(0.25, ge=0.0, le=1.0)

    # VSF（Value Sign Flip, arXiv:2508.10931）— NAG と並ぶもう1つの非CFGネガティブ
    # プロンプト手法。正負のコンテキストを連結し1回の attention で処理、負側の
    # V（value）だけを −α倍する（NAGのような正規化・ゲートは無い）。排除力は
    # NAGより強く、正プロンプト忠実度はNAGが上——性格違いのため方式を選べる。
    # neg_method で NAG/VSF を切り替える（nag_enabled が非CFGネガの共通マスター
    # トグルで、両方式をカバーする）。
    neg_method: Literal["nag", "vsf"] = "nag"
    # vsf_scale（α）の既定はWan実測1.7に近い論文準拠値。上限は、8ステップ蒸留で
    # 大きな scale が収束崩壊した実機検証の記録に基づく（論文の実証レンジ相当）。
    # 既定と上限の値は下の Field が持つ。
    vsf_scale: float = Field(1.5, ge=0.0, le=10.0)

    # ─── Acceleration（生成高速化）— ADDITIVE/optional。各キーをワーカー
    # ペイロードへ載せる条件はエンジンのアダプタ（LTX 2.3 は
    # services/engines/ltx/adapter.py）が持ち、既定のリクエストが運ぶキーの集合は
    # tests/test_ltx_runner_payload.py の
    # test_default_payload_key_set_is_unchanged_by_acceleration が固定している。
    #
    # attention_backend: attention の実装を差し替える（既定は
    # ATTENTION_BACKEND_DEFAULT）。"sdpa" は PyTorch の
    # scaled_dot_product_attention、"sage" は SageAttention
    # （INT8/FP8 量子化 attention カーネル。版はエンジンの仮想環境の固定ファイル
    # が持つ。LTX 2.3 は engine/venv-engine.freeze.txt）。速度と VRAM の実測は
    # Docs/VERIFICATION_LOG.md §43。
    # 【重要】sage は数値精度が sdpa と異なるため、**同一シードでも生成結果の
    # 細部が変わる**（バグではなく仕様）。厳密な再現性が要る場合は sdpa を
    # 指定すること。実際に使われた backend は metadata.json の attention_used に
    # 記録される（「設定したのに効いていない」を検出するため）。
    # 使えない環境で "sage" を指定した場合はジョブを落とさず sdpa へ降格する
    # （速度最適化であって生成結果の正しさの前提ではないので、NAG のような
    # fail-loud とは規律を変えている）。利用可否は GET /status の
    # acceleration.sage_available で確認できる。
    attention_backend: Literal["sdpa", "sage"] = ATTENTION_BACKEND_DEFAULT

    # block_swap_prefetch: block swap（VRAM を節約するために transformer の
    # ブロックを CPU と GPU のあいだで出し入れする仕組み）の転送を、計算とは
    # 別の CUDA stream で先回りさせて待ち時間を隠す。あわせて GPU→CPU の
    # 退避コピーを行わない（重みは推論中に一切変化しないので、CPU 側の正本を
    # 保持して GPU 側は捨てるだけでよい）。短縮の実測は Docs/VERIFICATION_LOG.md §44。
    # 【重要】attention_backend と違い、**生成結果は変わらない**（転送の
    # 方式だけを変えるので、同一シードならビット単位で同一になる）。
    # block swap が組まれない構成（GPU に置くブロック数
    # vram.block_swap_blocks_on_gpu が全ブロック数以上）では黙って no-op になる。
    # 実際に効いたかどうかは metadata.json の block_swap_prefetch_used で確認できる。
    # 利用可否は GET /status の acceleration.block_swap_prefetch_available。
    # 既定は BLOCK_SWAP_PREFETCH_DEFAULT（既定を決めた実機ゲートの記録は
    # Docs/VERIFICATION_LOG.md §44）。off にすると同期スワップになる。
    block_swap_prefetch: bool = BLOCK_SWAP_PREFETCH_DEFAULT

    # keep_resident: モデルのCPU側「骨格」（各サブモデルの state_dict）を
    # ジョブ間で常駐させ、2回目以降の生成でディスクからの再マテリアライズを
    # 省く。wheel の StateDictRegistry をワーカーの ModelLedger に差し込む
    # 実装で、**生成結果は変わらない**（同一シードでのビット単位一致は
    # Docs/VERIFICATION_LOG.md §47.3）。効果は前処理（骨格の組み立て）の短縮で、
    # 実測は §47.3・§48。
    # 【重要】代償はメインメモリ：キャッシュ実体が常駐する（常駐量の実測は §48）。
    # **メモリ64GB以上を推奨**。足りない環境ではページアウトで denoise が逆に
    # 遅くなりうる。既定は KEEP_RESIDENT_DEFAULT（理由はその定数のコメント）。
    # ON→OFF→ON と戻した場合、OFF の時点でキャッシュを解放するので次の ON は
    # 全サブモデルの再ロードを1回だけ払い直す（仕様）。
    # 実際に効いたかどうかは metadata.json の keep_resident_used で確認できる
    # （"off" / "on" / "on->off"）。ワーカー側には安全ガードがあり、
    # 組み合わせによっては自動的に off へ降格する（engine/worker.py の
    # _resolve_keep_resident を参照）。GET /status には載せない（利用可否は
    # 環境依存ではなくメモリ量の問題で、サーバーからは判定できないため）。
    # 【エンジン差】上の実測・併用制限・自動降格はすべて LTX 2.3 のものである。
    # LTX 2.5（engine_family="ltx25"）でも効くが、**契約が同じだけで実装は別物**
    # ——2.3 が全サブモデルの骨格を抱えるのに対し、2.5 が常駐させるのは Gemma 4
    # テキストエンコーダの state dict ただ1つで、2本目以降のジョブが短くなる
    # （常駐量と短縮の実測は Docs/VERIFICATION_LOG.md §76）。2.5 側には併用の制限も
    # 自動降格も存在しないため、keep_resident_used は "on" / "off" の2値しか
    # 出ない（契約は3値のまま）。
    keep_resident: bool = KEEP_RESIDENT_DEFAULT

    # keep_resident_embeddings: LTX 2.5 の**埋め込み処理器**（プロンプトを読み
    # 取ったあとの内部表現を整える部品）の、CPU側 state dict ただ1本をジョブ間
    # で常駐させ、毎ジョブの GGUF 読み直しを省く。
    # 【重要】keep_resident と同じく、**生成結果は1バイトも変わらない**——
    # 同じ部品を作り直さずに使い回すだけなので、構築が速くなるだけである。
    # 代償はメインメモリの常駐（常駐量の実測の正本は Docs/VERIFICATION_LOG.md
    # §92）。LTX 2.5 の keep_resident（テキストエンコーダの state dict。常駐量は
    # §76）とは別々のスイッチで、併用したときのメインメモリ増分は**加算的**になる。
    # 実際に効いたかどうかは metadata.json の keep_resident_embeddings_used で
    # 確認できる（"on" / "off" の2値。2.5 側に自動降格の経路が無いため、
    # keep_resident と違って "on->off" は出ない）。GET /status には載せない
    # （keep_resident と同じ理由——利用可否は環境の能力ではなくメモリ量の
    # 問題で、サーバーからは判定できない）。
    # 【エンジン差】**向きがここまでのフィールドと逆である**。このフィールドが
    # 指す埋め込み処理器は LTX 2.5 にしか無い部品なので、非対応を宣言するのは
    # LTX 2.3 の側になる：engine_family="ltx" では unsupported_features に
    # keep_resident_embeddings が載り、true を送ると 422 FEATURE_UNSUPPORTED に
    # なる（断る表は services/engines/ltx/adapter.py の REJECT_TABLE・
    # CHAIN_REJECT_TABLE）。
    keep_resident_embeddings: bool = KEEP_RESIDENT_EMBEDDINGS_DEFAULT

    # fused_gguf_dequant_kernel: GGUF（K量子化 Q4_K/Q5_K/Q6_K）の逆量子化を
    # Triton の1カーネルに融合し、純 PyTorch 実装の多段テンソル演算を置き換える。
    # 逆量子化が1ジョブに占める時間の分解計測は Docs/VERIFICATION_LOG.md §50。
    # 【重要】block_swap_prefetch と同じく **生成結果は変わらない**（純 PyTorch
    # 実装とのビット一致を必須要件として実装・検証している）。Triton 不在・
    # カーネル例外・自己検証不一致のいずれでも黙って純 PyTorch 実装へ降格し、
    # 生成は落とさない。
    # 実際に効いたかどうかは metadata.json の fused_gguf_dequant_kernel_used で
    # 確認できる（"off" / "on" / "on->off"。"on->off" は「要求したが実際には
    # 適用されなかった」）。GET /status には載せない（keep_resident と同じ規律）。
    fused_gguf_dequant_kernel: bool = FUSED_GGUF_DEQUANT_KERNEL_DEFAULT

    # vae_mode: 映像VAE**デコーダ**の実装選択。"prune_vaed" は枝刈り版
    # （PrunaVAED）で、映像の復元が速くなる代わりに**出力品質がわずかに低下
    # する可能性がある**——そのため既定は恒久的に "default"（枝刈りしない
    # デコーダ）とする。既定と違うときだけワーカーへ送る加算的
    # コントラクトで、実際に何で復元したかは metadata.json の vae_mode_used
    # （LTX 2.3 では "off" / "on" / "on->off"）で確認できる。"on->off" は
    # 「枝刈りを頼んだが重みファイルが無かったので既定デコーダで完走した」。
    # LTX 2.5 は "prune_vaed" を断り（services/engines/ltx25/adapter.py の
    # REJECT_TABLE）、vae_mode_used には読み込んだデコーダの種類が入る。
    # GET /status には載せない（keep_resident と同じ規律——重みの有無は
    # 「環境の能力」とは性質が違う）。
    # 既存の vram.vae_tiling（VRAM 節約のためのタイル分割）とは**無関係**——
    # 名前が似ているだけで、こちらは VAE 実装そのものの差し替えを指す。
    # タイル設定はチャンネル幅に依存しないので枝刈り版でも一切変わらない。
    vae_mode: Literal["default", "prune_vaed"] = "default"

    # embed_mp4_metadata: 完成した output.mp4（と、この動画を結合した joined.mp4）
    # に、metadata.json と同じ JSON 文字列をコンテナの ``comment`` タグとして
    # 刻む。再多重化（再エンコード無し）で後付けする。埋め込みに
    # 失敗しても警告ログのみで、元の mp4 とジョブの完了は保たれる。mp4 を
    # 再エンコードするとタグは消える。読み出しは POST /utils/mp4-info。
    # false のときは何も刻まない（結合でも元動画のタグを引き継がない）。
    embed_mp4_metadata: bool = EMBED_MP4_METADATA_DEFAULT

    # Dynamic Prompts（全ベースモデル共通、アプリ層同期ハンドラで展開）。
    # enabled=True のときワイルドカード __name__ や {a|b} を展開し、本文から
    # <lora:...> を抽出して loras へマージする。link_seed=True なら生成シードに
    # 連動、write_template=True なら元テンプレートを metadata["dynamic_prompts"] に記録。
    dynamic_prompts_enabled: bool = DYNAMIC_PROMPTS_ENABLED_DEFAULT
    dynamic_prompts_link_seed: bool = DYNAMIC_PROMPTS_LINK_SEED_DEFAULT
    dynamic_prompts_write_template: bool = DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT

    # vram16_mode: MiniMax H3 の「VRAM 16GB mode」。ノイズ除去の予約と割り当てを
    # 物理 VRAM 16GB に収める経路へ切り替える（同じワーカーの中の切り替えで、
    # off は従来の経路に一切触れない。設計正本は Docs/MINIMAX_H3_DESIGN.md）。
    # None ＝「選択中の系統の既定値」。H3 では validate_for_family が
    # VRAM16_MODE_DEFAULT_H3（既定 on）を書き戻し、H3 アダプタは値を毎ジョブ送る。
    # 【エンジン差】H3 専用の機能で、LTX 2.3／2.5 は true を 422
    # FEATURE_UNSUPPORTED で断る（各アダプタの REJECT_TABLE）。None と false は通す。
    # 収まらないときはジョブを OOM で失敗させる（黙って共有メモリへ退避させない）。
    # 実際に効いたかどうかは metadata.json の vram16_mode_used で確認できる。
    # GET /status には載せない（keep_resident と同じ規律）。連結スキーマにも
    # 同じ形で置く（H3 の連結で効く。LTX の連結は true を断る）。
    vram16_mode: bool | None = Field(None)

    # pi_h3: MiniMax H3 の高速化 pi-H3（少ないステップで仕上がるように蒸留した
    # 差分を本体の重みに当て、動画VAE の復号器を使わずに隠れ状態から画素を出す
    # DWD〔Decoding Without a Decoder〕で復号する）。"4steps" / "2steps" は
    # pi-H3 v1.0、"v15_4steps" / "v15_2steps" は v1.5 の、ステップ数の選択で
    # （v1.0 と v1.5 は共存し、ジョブごとに選ぶ。Docs/MINIMAX_H3_DESIGN.md
    # 裁定 118）、既定は "off"（今日の生成と一切変わらない）。
    # 【重要】pi-H3 は**生成結果が変わる**（別の重みと別の復号器で作るため）。
    # 有効のときのステップ数と shift は選択で決まる: 省略された
    # num_inference_steps / shift_video / shift_audio は選択の値で埋まり
    # （値の正本は GET /models の constraints.pi_h3）、違う値を明示すると 422
    # で断る。重みのファイルは記述子の assets.pi_h3_<選択>_path
    # （models/MiniMaxH3/VAE/pi-H3/。取得は install-MiniMaxH3-pi-H3.bat）で、
    # 無いとき・読み込み中の本体の重みと名前や形が合わないときも受付で断る
    # （services/engines/h3/adapter.py の preflight_request）。標準の動画VAE への
    # 格下げはしない。既定と違うときだけワーカーへ送る加算的コントラクトで
    # （v1.5 のときだけ選択の鍵 choice も足す）、
    # 実際に効いたかどうかは metadata.json の pi_h3_used（選択の文字列）で確認できる
    # （pi-H3 のジョブだけに入る。off のジョブには無い）。
    # 【エンジン差】H3 専用の機能で、LTX 2.3／2.5 は "off" 以外を 422
    # FEATURE_UNSUPPORTED で断る（各アダプタの REJECT_TABLE）。
    # 連結スキーマにも同じ形で置く（GenerateChainRequest の同名フィールド）。
    # 選択ごとに導入されているか（ファイルがあり、大きさが下限
    # h3_pih3_format.PI_H3_MIN_BYTES 以上か）は、GET /status の最上位の
    # pi_h3.available に載せる（acceleration には入れない——重みの有無は
    # 「環境の能力」とは性質が違う。Docs/MINIMAX_H3_DESIGN.md 裁定 118 ④）。
    # これは表示の目安で、受付の 422（ファイルが無ければ MODEL_FILE_MISSING、
    # 途中まで・本体と合わないファイルはヘッダーの照合の 422
    # MODEL_INCOMPATIBLE）が正本である。
    pi_h3: Literal["off", "4steps", "2steps", "v15_4steps", "v15_2steps"] = "off"

    # sol_vae: MiniMax H3 の高速化 Sol-H3-VAE（動画VAE の復号器を 24 層に
    # 蒸留した軽量版で復号する）。既定の false は今日の生成と一切変わらない
    # （エンジンへの送り物も計算も同じ）。true のときは復号だけを差し替える
    # ので、ステップ数や shift は変えない。【重要】出力の画素は標準の復号器と
    # わずかに違う。重みのファイルは記述子の assets.sol_vae_path
    # （models/MiniMaxH3/VAE/Sol/）。重みが無い、または動画が大きすぎる
    # （復号器に渡る潜在のトークン数が engine_h3/sol_vae.py の
    # MAX_LATENT_TOKENS を超える）ときは、通常の VAE で復号し、
    # metadata.json の sol_vae_used が "on->off" になる（生成は完走する。
    # 受付では断らない）。ファイルはあるが形式が合わないときは、エンジンが
    # 生成の最初でジョブを失敗にする。
    # pi_h3 と同時には指定できない（"off" 以外と true の組は 422）。
    # 既定と違うときだけワーカーへ送る加算的コントラクトで、sol_vae_used は
    # true のジョブだけに入る（"on"＝Sol で復号した）。
    # 【エンジン差】H3 専用の機能で、LTX 2.3／2.5 は true を 422
    # FEATURE_UNSUPPORTED で断る（各アダプタの REJECT_TABLE）。
    # 連結スキーマにも同じ形で置く。GET /status には載せない（vae_mode と同じ規律）。
    sol_vae: bool = False

    # spark_h3: MiniMax H3 の高速化 Spark-H3（本体の注意の計算を間引く疎な注意。
    # 設計正本は Docs/MINIMAX_H3_DESIGN.md §6.11）。既定の false は今日の生成と
    # 一切変わらない（エンジンへの送り物も計算も同じ）。【重要】true のときは
    # 出力が変わる。attention_backend（sdpa／sage）に重ねて使い、最初の
    # spark_h3_full_steps ステップと、系列が短いジョブは間引かずに計算する。
    # 使えない環境（部品が無い・GPU の系統が合わない）で指定されても受付では
    # 断らず、Spark なしで完走し、metadata.json の spark_h3_used が "on->off"
    # になる。使えるかどうかは GET /status の acceleration.spark_h3_available。
    # true のときだけワーカーへ送る加算的コントラクトで、spark_h3_used は
    # true のジョブだけに入る（"on"＝間引いた評価があった）。
    # 【エンジン差】H3 専用の機能で、LTX 2.3／2.5 は true を 422
    # FEATURE_UNSUPPORTED で断る（各アダプタの REJECT_TABLE）。
    # 連結スキーマにも同じ形で置く。
    spark_h3: bool = False
    # spark_h3_topk_ratio: Spark-H3 の「フルで演算する割合」（0.01〜0.5）。
    # 丸めずにそのままエンジンへ渡す。spark_h3 が false のときは使わない
    # （LTX 2.3／2.5 でも、この欄だけでは断らない）。
    spark_h3_topk_ratio: float = Field(0.2, ge=0.01, le=0.5)
    # spark_h3_full_steps: Spark-H3 の「フル演算するステップ数」（0〜10）。
    # 最初のこの数のステップは間引かずに計算する（連結はクリップごとに数え直す）。
    # spark_h3 が false のときは使わない（spark_h3_topk_ratio と同じ扱い）。
    spark_h3_full_steps: int = Field(2, ge=0, le=10)

    # keep_reference_latents: MiniMax H3 の参照素材（Ref2VA の参照画像・参照動画・
    # 参照音声）を符号化した結果を、ワーカーのメインメモリに保持する。既定の
    # false は今日の生成と一切変わらない。true のときは、同じアップロードの
    # 参照素材を使う次の生成と連結の後ろのクリップで符号化を省く（生成結果は
    # 変わらない）。メインメモリ 64GB 以上を推奨。参照の無いジョブや false の
    # ジョブが来ると保持した分は消える。
    # true のときだけワーカーへ送る加算的コントラクト。【エンジン差】H3 専用で、
    # LTX 2.3／2.5 は true を 422 FEATURE_UNSUPPORTED で断る（各アダプタの
    # REJECT_TABLE）。連結スキーマにも同じ形で置く。GET /status には載せない
    # （sol_vae と同じ規律）。
    keep_reference_latents: bool = False

    # keep_text_conditioning: テキストエンコーダーの出力（条件付け）を、ワーカー
    # のメインメモリに保持する。MiniMax H3・LTX 2.3・LTX 2.5 で使える。既定の
    # false は今日の生成と一切変わらない。true のときは、入力が同じ次の生成と連結
    # のクリップで、テキストエンコーダーの段を省く（生成結果は変わらない）。
    # 当たる単位はエンジンごとに違う。MiniMax H3 は Positive（プロンプトとテキスト
    # エンコーダーが読む素材）と Negative を別々に持つ。LTX 2.3 は文字列ごと
    # （Positive と Negative で共用）。LTX 2.5 はそのジョブが渡す文字列の並びの
    # 全体が同じときだけ当たる。メインメモリを使う。false のジョブが来ると
    # 保持した分は消える。MiniMax H3 の keep_reference_latents とは別の機能で、
    # 同時に使える。
    # true のときだけワーカーへ送る加算的コントラクト（偽のときは鍵を足さない）。
    # 連結スキーマにも同じ形で置く。GET /status には載せない
    # （keep_reference_latents と同じ規律）。
    keep_text_conditioning: bool = False

    # te_combined_read: MiniMax H3 のテキストエンコーダーのまとめ読み。プロンプト
    # が複数あるとき（連結の各クリップ・ネガティブプロンプト）、テキスト
    # エンコーダーの 1 回の読み込みでまとめて処理する。既定の false は今日の生成と
    # 一切変わらない。true でも生成結果は変わらない。
    # true のときだけワーカーへ送る加算的コントラクト。【エンジン差】H3 専用で、
    # LTX 2.3／2.5 は true を 422 FEATURE_UNSUPPORTED で断る（各アダプタの
    # REJECT_TABLE）。連結スキーマにも同じ形で置く。GET /status には載せない
    # （keep_reference_latents と同じ規律）。
    te_combined_read: bool = False

    # 生成サイズ。倍数は選択中の系統の規約表（REQUEST_RULES。LTX は 64＝two-stage distilled、MiniMax H3 は 32）。最終表示サイズは crop_output で。
    width: int = Field(512, ge=256, le=4096)
    height: int = Field(320, ge=128, le=4096)

    # 最終MP4のクロップサイズ。None ならクロップしない。
    crop_output: CropOutput | None = None

    # 尺 cap は 20s(481f=8×60+1)@24fps まで許容。溢れ/低速/非実用は
    # クライアント UI 警告に委ねる（解像度別 spill-free は /config の
    # limits.spill_free_frames、実測の記録は Docs/COMFORT_LIMIT_TABLE.md）。
    # ここの上下限は「どの系統でも成り立つ外枠」。値の正本は
    # services/engines/ltx/request_rules.py の定数で、系統ごとのフレーム規約
    # （LTX は 8n+1、MiniMax H3 は 17n+5）・空間の倍数・fps は各アダプタの
    # REQUEST_RULES が持ち、services.engines.validate_for_family が検査する。
    num_frames: int = Field(49, ge=NUM_FRAMES_MIN, le=NUM_FRAMES_MAX)
    frame_rate: float = Field(24.0, ge=FRAME_RATE_MIN, le=FRAME_RATE_MAX)
    # None ＝「選択中の系統の既定値」。validate_for_family が系統の既定値
    # （各アダプタの REQUEST_RULES）を書き戻すので、ジョブの記録・ログ・
    # アダプタは常に整数を見る。le=100 は LTX 2.3 の two_stage_hq の外枠。
    num_inference_steps: int | None = Field(None, ge=1, le=100)
    # MiniMax H3 のスケジュールの shift（映像・音声）。None ＝系統の既定値
    # （REQUEST_RULES の sampling。LTX には概念が無く、None のまま無視される）。
    shift_video: float | None = Field(None, gt=0)
    shift_audio: float | None = Field(None, gt=0)
    guidance_scale: float = Field(1.0, ge=0.0, le=20.0)
    seed: int = -1
    pipeline: Literal["distilled", "two_stage_hq"] = "distilled"

    # 空配列なら T2V。1件以上なら I2V（マルチキーフレーム対応、cap ``MAX_CONDITIONING_IMAGES``）。
    # 各 frame_idx は系統が分かってから（services.engines.validate_for_family）
    # その系統の格子へスナップ＋範囲クランプされる（LTX は 0-or-8n+1）。
    conditioning_images: list[ConditioningImage] = Field(default_factory=list)

    # IC-LoRA / style-LoRA (ADDITIVE/optional). ``loras`` are registered adapter
    # names (resolved server-side, never paths). A CONTROL adapter (kind
    # "control" in services/lora_registry.py) requires a reference video; a
    # STYLE/character adapter does not — so the reference requirement is
    # enforced per-adapter-kind at the endpoint (api/generate.py), not as a
    # shape-only cross-validation here. The reverse still holds:
    # ``reference_video_id`` set => at least one lora (below).
    # ``reference_video_id`` is obtained from POST /upload/video.
    loras: list[LoraSpec] = Field(default_factory=list)
    reference_video_id: str | None = None

    # IC-LoRA control adjustability (ADDITIVE/optional). Both only apply to a
    # lora job (cross-validated below to require ``loras``).
    #
    # ``conditioning_attention_strength`` — control adherence: how strictly the
    # output follows the IC-LoRA control signal (canny edges / pose skeleton /
    # depth map).
    # Upstream name kept. None ⇒ omitted from the worker payload ⇒ the engine
    # builds no attention wrapper.
    conditioning_attention_strength: float | None = Field(None, ge=0.0, le=1.0)
    # ``reference_video_strength`` — the reference conditioning strength
    # (denoise_mask = 1 − s). Official guidance keeps this at 1.0; values < 1.0
    # can cause the reference to pop/bleed through into the output (official
    # tutorial warning) — exposed deliberately per user decision; when this is
    # None the runner emits strength=1.0.
    reference_video_strength: float | None = Field(None, ge=0.0, le=1.0)

    # Outpainting (ADDITIVE/optional). ``None`` ⇒ the worker payload carries no
    # ``outpaint`` key. See OutpaintSpec for the geometry contract.
    outpaint: OutpaintSpec | None = None

    # Inpainting (ADDITIVE/optional). ``None`` ⇒ the worker payload carries no
    # ``inpaint`` key. See InpaintSpec for the geometry contract.
    inpaint: InpaintSpec | None = None

    # Alpha Gen (ADDITIVE/optional, LTX 2.5 only). An INTERNAL block: only
    # ``POST /generate/alpha`` fills it, on the request it builds itself; a
    # ``POST /generate`` that carries it is refused with 422 ALPHA_GEN_INVALID.
    # ``None`` ⇒ the worker payload carries no ``alpha_gen`` key. See
    # AlphaGenSpec for the geometry contract.
    alpha_gen: AlphaGenSpec | None = None

    # Single-generate A2V (ADDITIVE/optional, MiniMax H3 only; both LTX
    # families answer 422 FEATURE_UNSUPPORTED). ``None`` ⇒ plain T2V / I2V and
    # the engine receives no audio. ``generation_mode`` stays t2v / i2v: whether
    # a job was A2V is told by metadata.json's ``a2v`` block. See
    # SingleSourceAudioSpec.
    source_audio: SingleSourceAudioSpec | None = None

    # Reference (Ref2VA) inputs (ADDITIVE/optional, MiniMax H3 only; both LTX
    # families answer 422 FEATURE_UNSUPPORTED). ``[]`` = none: the engine
    # receives no references. Sent pictures, videos, audios, each by card
    # number; ``slot``, not the position in the list, names the material.
    # See ReferenceInput.
    references: list[ReferenceInput] = []

    @model_validator(mode="after")
    def validate_ltx_constraints(self) -> "GenerateRequest":
        # The family-specific numeric rules (the spatial multiple, the frame
        # grid, the distilled 8 steps / CFG 1.0, where a keyframe may sit and
        # its default strength) are NOT checked here: which family runs the
        # request is unknown until the endpoint asks the pipeline. They are
        # each adapter's ``REQUEST_RULES``, applied by
        # ``services.engines.validate_for_family`` (api/generate.py), with the
        # same messages and a 422 of the same shape.
        if self.inpaint is None and len(self.prompt) < 1:
            raise ValueError("prompt must not be empty")
        if self.crop_output is not None:
            if self.crop_output.width > self.width:
                raise ValueError("crop_output.width must be <= width")
            if self.crop_output.height > self.height:
                raise ValueError("crop_output.height must be <= height")

        # Conditioning: multi-keyframe I2V — 枚数の上限だけ（系統に依らない）。
        # スナップと重複は系統の規則表（RequestRules.normalize_keyframes）。
        if len(self.conditioning_images) > MAX_CONDITIONING_IMAGES:
            raise ValueError(
                f"at most {MAX_CONDITIONING_IMAGES} conditioning images are supported"
            )

        # The IC-LoRA reference requirement is KIND-dependent and enforced at the
        # endpoint layer (api/generate.py), not here: a CONTROL adapter (kind
        # "control" in services/lora_registry.py) needs a reference video, but a
        # STYLE/character adapter does not — so "loras require reference_video_id"
        # cannot be decided from the request shape alone (it needs the registry's
        # per-adapter kind). The reverse still holds unconditionally: a reference
        # video only ever conditions a lora. When dynamic_prompts_enabled is True,
        # control LoRAs may arrive inside the prompt template and are extracted
        # after expansion, so these three checks are deferred to api/generate.py.
        if not self.dynamic_prompts_enabled:
            if self.reference_video_id and not self.loras:
                raise ValueError(
                    "reference_video_id requires at least one lora (the reference "
                    "video only conditions an IC-LoRA)"
                )
            # IC-LoRA control-adjustability fields only apply to a lora job.
            if self.conditioning_attention_strength is not None and not self.loras:
                raise ValueError(
                    "conditioning_attention_strength requires at least one lora "
                    "(it only adjusts an IC-LoRA control signal)"
                )
            if self.reference_video_strength is not None and not self.loras:
                raise ValueError(
                    "reference_video_strength requires at least one lora "
                    "(it only adjusts an IC-LoRA reference conditioning)"
                )
        if self.nag_enabled and not self.negative_prompt.strip():
            raise ValueError("nag_enabled requires a non-empty negative_prompt")

        # References: one material per (kind, slot). The counts and the slot
        # ranges are the family's (RequestRules.violation).
        seen_slots: set[tuple[str, int]] = set()
        for ref in self.references:
            if (ref.kind, ref.slot) in seen_slots:
                raise ValueError(
                    f"references has two {ref.kind} entries for slot {ref.slot} "
                    "(each card number appears once per kind)"
                )
            seen_slots.add((ref.kind, ref.slot))

        # ── Outpainting ───────────────────────────────────────────────────────
        # One flat check per rule (no nesting): every failure names exactly what
        # the caller got wrong.
        if self.outpaint is not None:
            op = self.outpaint
            if bool(self.reference_video_id) == bool(op.source_video_id):
                raise ValueError(
                    "outpaint requires exactly one of reference_video_id or "
                    "outpaint.source_video_id (the video whose canvas is being "
                    "extended; which one is the base model's rule)"
                )
            if op.total_pad == 0:
                raise ValueError(
                    "outpaint requires at least one non-zero pad (nothing would "
                    "be extended otherwise)"
                )
            if self.conditioning_images:
                raise ValueError(
                    "outpaint and conditioning_images are mutually exclusive "
                    "(the source video already fixes the frame content)"
                )
            if self.crop_output is not None:
                raise ValueError(
                    "outpaint and crop_output are mutually exclusive (cropping "
                    "the result would cut off the region that was just extended)"
                )
            keep_width = self.width - op.pad_left - op.pad_right
            keep_height = self.height - op.pad_top - op.pad_bottom
            if keep_width < OUTPAINT_MIN_KEEP_SIDE or keep_height < OUTPAINT_MIN_KEEP_SIDE:
                raise ValueError(
                    f"outpaint keep region {keep_width}x{keep_height} is smaller "
                    f"than {OUTPAINT_MIN_KEEP_SIDE}px on a side; the blend's mask "
                    "dilation reaches roughly a tenth of the canvas's long side "
                    "inward and would consume it entirely"
                )

        # ── Inpainting ────────────────────────────────────────────────────────
        # One flat check per rule, same discipline as the outpaint block above.
        # Everything that needs the file on disk (the source's real resolution,
        # the mask's resolution and frame count, the window fitting) lives at
        # the endpoint instead — see api/generate.py.
        if self.inpaint is not None:
            ip = self.inpaint
            if bool(self.reference_video_id) == bool(ip.source_video_id):
                raise ValueError(
                    "inpaint requires exactly one of reference_video_id or "
                    "inpaint.source_video_id (the video whose masked region is "
                    "being repainted; which one is the base model's rule)"
                )
            if self.outpaint is not None:
                raise ValueError(
                    "inpaint and outpaint are mutually exclusive (one repaints "
                    "inside the frame, the other invents a band around it)"
                )
            if self.conditioning_images:
                raise ValueError(
                    "inpaint and conditioning_images are mutually exclusive "
                    "(the source video already fixes the frame content)"
                )
            if self.crop_output is not None:
                raise ValueError(
                    "inpaint and crop_output are mutually exclusive (the result "
                    "is already cropped back to the source's own resolution)"
                )
            # The 128 grid is the LTX shape's (green canvas, half-resolution
            # stage 1). The H3 shape's 32 grid is checked at the endpoint
            # against the probed source (round_up_32), not here.
            if self.reference_video_id and self.width % INPAINT_CANVAS_MULTIPLE != 0:
                raise ValueError(
                    f"inpaint width must be a multiple of {INPAINT_CANVAS_MULTIPLE} "
                    "(it is the canvas: the source's width rounded up)"
                )
            if self.reference_video_id and self.height % INPAINT_CANVAS_MULTIPLE != 0:
                raise ValueError(
                    f"inpaint height must be a multiple of {INPAINT_CANVAS_MULTIPLE} "
                    "(it is the canvas: the source's height rounded up)"
                )

        # ── Alpha Gen ─────────────────────────────────────────────────────────
        # Shape-only rules; measuring the source and fitting the window happen
        # at POST /generate/alpha, which is the only producer of this block.
        if self.alpha_gen is not None:
            ag = self.alpha_gen
            if not self.reference_video_id:
                raise ValueError(
                    "alpha_gen requires reference_video_id (the video whose "
                    "matte is being generated)"
                )
            if (self.width, self.height) != (
                ceil64(ag.working_width),
                ceil64(ag.working_height),
            ):
                raise ValueError(
                    "alpha_gen width/height must equal the working size rounded "
                    "up to a multiple of 64 (it is the canvas)"
                )
        return self

    @property
    def generation_mode(self) -> Literal["t2v", "i2v"]:
        return "i2v" if self.conditioning_images else "t2v"


# Total-timeline pixel-frame cap. The masked AV-latent chain's stage-2 DECODE is
# always tiled, so that step stays VRAM-flat at any length. The UPSAMPLE step,
# however, runs over the WHOLE timeline in one GPU pass unless the request opts
# into ``chunked_upsample``, and that pass does not free its intermediate
# latents, so it carries a VRAM term that DOES grow with total length. This cap
# bounds that term: it is a sanity ceiling = 24 clips × 481f (the max clip count
# × the frozen per-clip cap), documented so a UI cannot request an unbounded
# timeline.
#
# It is charged on what the CLIPS assemble to (``ChainLayout.clips_total_px``),
# not on the delivered mp4 — see the comparison in GenerateChainRequest's
# validator. An end source's frozen band is never counted on top of the clips:
# in the reachable modes it is the last clip's own tail, and the API-unreachable
# ``internal_segment`` mode, which appends it, has it subtracted back out. So
# attaching one can never push a chain over this cap.
MAX_CHAIN_TOTAL_PIXEL_FRAMES = 24 * 481  # 11544


def compose_clip_prompt(shared: str, own: str | None) -> str:
    """A chain clip's Stage-1 prompt: the shared prompt + the clip's own.

    Both parts are trimmed at their ends (inner line breaks are kept) and
    the non-empty ones are joined with one space, so a clip without its own
    prompt (absent, empty or whitespace-only) gets the shared prompt alone,
    and a whitespace-only shared prompt adds no leading space. The one rule
    for :meth:`GenerateChainRequest.clip_prompt` and the prompt token counter
    (api/prompt_tokens.py).
    """
    parts = (shared.strip(), (own or "").strip())
    return " ".join(part for part in parts if part)


class ChainClip(BaseModel):
    """One clip in a generate-chain request.

    ``prompt`` is optional and is APPENDED to the chain's shared ``prompt`` for
    this clip's stage-1 segment (see :meth:`GenerateChainRequest.clip_prompt`);
    absent, empty or whitespace-only means the shared prompt alone. Stage 2
    refines the whole timeline with the shared prompt only.
    ``num_frames`` follows the active family's rules (8n+1 on LTX, 17n+5 on
    MiniMax H3; ``services.engines.validate_chain_for_family``). Only clip 0 may carry
    conditioning images (minimal I2V start / keyframes) — clips 1..N are the
    later segments of one continuous masked AV-latent timeline (they inherit
    continuity from the previous segment's frozen overlap latents, not images).
    ``references`` is the exception: ANY clip may carry its own Reference
    (Ref2VA) inputs (ADDITIVE/optional, MiniMax H3 only; both LTX families
    answer 422 FEATURE_UNSUPPORTED). They condition that clip's segment only
    (no reference is shared across clips); the counts and slot ranges are the
    family's, per clip. ``[]`` = none. See :class:`ReferenceInput`.
    ``source_audio`` is the clip's own audio-to-video source (ADDITIVE/optional,
    MiniMax H3 only, any clip; both LTX families answer 422
    FEATURE_UNSUPPORTED). ``None`` = none. See :class:`ChainClipSourceAudioSpec`.
    """

    prompt: str | None = Field(None)
    num_frames: int = Field(49, ge=9, le=481)
    conditioning_images: list[ConditioningImage] = Field(default_factory=list)
    references: list[ReferenceInput] = Field(default_factory=list)
    source_audio: ChainClipSourceAudioSpec | None = None


class SourceVideoSpec(BaseModel):
    """Video-to-video continuation source (optional).

    ``video_id`` is an existing upload from POST /upload/video (reuses the
    reference-video store). ``context_frames`` is the source *tail* span (pixel
    frames; 8n+1 on LTX, one of ``h3_chain_math.H3_CHAIN_CONTEXT_CHOICES`` on
    MiniMax H3, whose ``validate_chain`` writes 22 back over an omitted value)
    that is VAE-encoded and frozen as clip-0's head; the delivered
    mp4 is the NEW part only (the context is trimmed off the front server-side).

    Only the upper bound ``v2v_context_frames_max`` of
    :class:`config.LimitsConfig`'s defaults is checked here
    (``_LIMITS_DEFAULTS``, which does not read ``config.yaml``; ``GET /config``
    advertises the ``config.yaml`` values, so the two diverge if
    ``config.yaml`` overrides these keys). The lower bound
    ``v2v_context_frames_min``, the 8n+1 grid and
    ``context_frames < clips[0].num_frames`` are LTX's rules and live in
    ``services/engines/ltx/chain_rules.py`` ``validate_ltx_chain`` (their 422
    bodies are unchanged, pinned by tests/test_chain.py). The max is a conservative ceiling
    for the default stage-2 window, inside the HARD invariant enforced by
    :func:`chain_math.compute_chain_layout`: the frozen video head
    (``n_ctx_v = (context_frames-1)//8+1``) must fit inside stage-2 TILE 0
    (``v_tile`` latents of the chosen ``stage2_window``, i.e.
    ``chain_math.px_from_v_latent(v_tile)`` pixel frames) because the
    variant-B hard-freeze only covers tile 0 — ``compute_chain_layout`` raises
    ValueError if that invariant is ever violated. A narrower window can bind
    below the max; GenerateChainRequest's validator checks
    ``chain_math.stage2_max_context_px(v_tile)`` per request. Do NOT raise this
    cap without re-checking multi-tile freeze behaviour first.
    """

    video_id: str = Field(..., min_length=1)
    context_frames: int = Field(73)

    @model_validator(mode="after")
    def validate_context_frames(self) -> "SourceVideoSpec":
        cf = self.context_frames
        cf_max = _LIMITS_DEFAULTS.v2v_context_frames_max
        if cf > cf_max:
            raise ValueError(
                f"source_video.context_frames must be <= {cf_max} "
                "(the cap is LimitsConfig.v2v_context_frames_max in config.py)"
            )
        return self


class SourceAudioSpec(BaseModel):
    """Audio-to-video source (optional).

    ``audio_id`` is an existing upload from POST /upload/audio. The uploaded
    waveform is VAE-encoded to audio latents that are HARD-frozen (full length,
    mask_value=0) across the chain timeline, so the generated video is driven to
    match the audio (lip-sync) while the ORIGINAL waveform is muxed back onto the
    output (no vocoder). Video length is authoritative: the audio is truncated to
    the timeline, never padded — a too-short upload is rejected up front (422
    SOURCE_AUDIO_TOO_SHORT). No trimming controls are exposed (audio_start_time /
    audio_max_duration). ONE audio spans every clip of the chain (long A2V): the
    encoded latent covers the whole assembled timeline and
    ``chain_math.audio_segment_windows`` hands each stage-1 segment its own
    window on it. Mutually exclusive with ``source_video`` (A2V + V2V is out of
    scope), with ``retake`` (both would own the chain's audio latent) and with
    ``end_source`` (its band freezes the material's own audio).
    """

    audio_id: str = Field(..., min_length=1)


class RetakeSpec(BaseModel):
    """Retake — regenerate the MIDDLE of an existing clip (temporal inpainting).

    ``video_id`` is an existing upload from POST /upload/video. The server cuts
    the window ``[window_start_sec, window_start_sec + clips[0].num_frames)`` out
    of it (``video_io.cut_window_mp4``, frame-exact, resampled to ``frame_rate``
    if needed) and hands ONLY that window to the engine, which regenerates its
    middle while holding ``head_px`` frames at the front and ``tail_px`` frames at
    the back frozen through both stages (LTX; H3 has one stage). The delivered mp4 is the WHOLE window,
    untrimmed: the glue bands are the overlap material the timeline lays back
    over the original, which is what puts the quality seam at the window's outer
    edge instead of at the edit point.

    ``clips[0].num_frames`` is the SINGLE source for the window length — there is
    deliberately no second length field here to disagree with it. Its legal
    range and grid are the active family's (LTX: ``chain_math.compute_chain_layout``;
    MiniMax H3: ``h3_chain_math.compute_h3_chain_layout`` and the published
    ``constraints.num_frames``); ``config.limits.retake_window_min_frames`` /
    ``retake_window_max_frames``: the min (73) is shared with H3; the max is LTX's.

    The glue-band grids are family rules, checked by the family's chain
    validation, not here. LTX: ``head_px`` 8n+1 and ``tail_px`` a multiple of 8
    (the causal video VAE puts the two ends on different latent grids; checked
    by ``chain_math``); the 25/24 defaults are the calibrated recommendation
    from VERIFICATION_LOG §55.5. MiniMax H3: both bands are fixed at 22 frames;
    omit them and the adapter writes 22 back, any other
    explicit value is a 422.

    ``regenerate_audio`` (LTX) False keeps the window's ORIGINAL waveform and
    muxes it back verbatim (the vocoder is skipped). ``audio_strength`` (MiniMax
    H3 only, 0..1) pulls the middle's audio towards the original; 1.0 muxes the
    original waveform back. Omitted on MiniMax H3, the adapter writes back the
    published default (0.5), so a silent upload needs an explicit 0. A request that uses the original audio
    (``regenerate_audio`` False or ``audio_strength`` > 0) requires the upload
    to actually have an audio stream (422 up front if not). Each family rejects
    the other family's field when it is set to a non-default value.

    Mutually exclusive with ``source_video``, ``source_audio``,
    ``reference_video_id``, ``clips[0].conditioning_images``,
    ``clips[0].references`` and ``end_source`` — all of them want to own the
    ends of the one clip.
    """

    video_id: str = Field(..., min_length=1)
    window_start_sec: float = Field(..., ge=0.0)
    head_px: int = Field(25, ge=9)
    tail_px: int = Field(24, ge=8)
    regenerate_audio: bool = True
    audio_strength: float | None = Field(None, ge=0.0, le=1.0)


class LatentAnchorSpec(BaseModel):
    """Latent anchor — MiniMax H3's chain colour-creep correction (台帳 §1-308).

    From clip 2 on (``clips[1:]``), each clip's newly generated latents are
    pulled, per channel, toward the mean and standard deviation of clip 1's
    anchor window; the corrected latents are both the output and what the next
    clip takes over. The correction starts at strength 0 at the seam and ramps
    up to full strength at ``ramp_end_frame``.

    The whole object present = on; ``GenerateChainRequest.latent_anchor`` None
    (the API default) = off, and then nothing changes: no worker payload key, the
    chain as before. Every field is optional: None = the server default, and the
    family's chain validation (MiniMax H3's ``validate_chain``) writes the
    resolved value back, so ``metadata.request`` records what was used
    (``h3_chain_math.resolve_latent_anchor_defaults``).

    Frame fields are 1-based pixel frames, inclusive; the engine converts them
    to latents. ``strength`` 0..1 (default 1.0); ``ramp_end_frame`` the frame,
    counted from a clip's first frame, where the strength reaches its maximum
    (``O + 1`` = no ramp; default ``max(O + 1, min(70, F - O))``, O = the
    chain's ``overlap_pixel_frames``, F = the shortest clip from ``clips[1]``
    on); ``anchor_start_frame`` / ``anchor_end_frame`` clip 1's window the
    statistics come from (default the whole clip);
    ``cap_contrast_pct`` 0..100 (default 20) and ``cap_color_pct`` 0..200
    (default 100) bound how far the contrast / saturation and the brightness /
    hue may be corrected.

    Only the static bounds are checked here. The clip-dependent ranges (the
    ramp's ``[O + 1, max(O + 1, F - O)]``; the window's 17-frame grid, its least
    51 frames, ``[1, F1]`` alone when clip 1 is under 56 frames, its end past an
    input video's ``context_frames``) and the conflicts
    (a retake, pi-H3, a single clip) are the family's
    (``h3_chain_math.latent_anchor_violation``, 422 VALIDATION_ERROR). Both LTX
    families refuse the field (422 FEATURE_UNSUPPORTED).
    """

    strength: float | None = Field(None, ge=0.0, le=1.0)
    ramp_end_frame: int | None = Field(None, ge=1)
    anchor_start_frame: int | None = Field(None, ge=1)
    anchor_end_frame: int | None = Field(None, ge=1)
    cap_contrast_pct: int | None = Field(None, ge=0, le=LATENT_ANCHOR_MAX_CAP_CONTRAST_PCT)
    cap_color_pct: int | None = Field(None, ge=0, le=LATENT_ANCHOR_MAX_CAP_COLOR_PCT)


class EndSourceSpec(BaseModel):
    """End source — the chain ENDS with an uploaded video / still image.

    The mirror of :class:`SourceVideoSpec` at the other end of the timeline.
    Exactly ONE of ``video_id`` (an upload from POST /upload/video, the same
    store the continuation source uses) or ``image_id`` (POST /upload/image) is
    given; the app turns either into one ``_end_source.mp4`` — a still is looped
    into a silent video server-side — so the engine sees a SINGLE code path.
    Its frames are VAE-encoded and hard-frozen as the last ``context_frames``
    pixel frames of the whole chain, exactly the way a retake freezes its glue
    bands.

    THE CLIP COUNT AND ``source_video`` SELECT THE GEOMETRY. ``chain_math``
    decides it in one place and publishes it as the layout's (and the
    metadata's) ``end_source.mode``; no field of the request names it. IN EVERY
    CASE THE OUTPUT LENGTH IS THE CLIPS' OWN TOTAL — the band is always the LAST
    clip's own tail, never an addition to the timeline.

    ONE CLIP -> ``"in_window"``. The band is the clip's OWN last
    ``context_frames`` pixel frames, so THE OUTPUT LENGTH IS THE CLIP LENGTH,
    UNCHANGED: ``num_frames`` is the total, of which the last ``context_frames``
    are the material and the rest is newly generated. A one-clip chain is
    denoised by stage 1 as a SINGLE window, which is the point of the mode — the
    frozen band is inside the window every generated latent attends over, so the
    motion can steer towards the material over the whole clip. The band eats
    into the clip's own latents, so a clip with nothing left to generate once the
    band (and a ``source_video`` head, if any) is frozen is REJECTED by
    ``chain_math.compute_chain_layout`` with a 422 naming the clip length that
    would work. The upload must still hold ``context_frames + 1`` frames.

    TWO OR MORE CLIPS, NO ``source_video`` -> ``"reverse"``. THE SAME
    OUTPUT-LENGTH PROMISE, ON A CHAIN: ``num_frames`` still means what it says,
    the band is the LAST clip's own tail, and the delivered length is
    ``sum(clip frames) - overlaps`` exactly as it is without an end source. What
    changes is invisible from the request — stage 1 generates the clips LAST TO
    FIRST, each one freezing the next one's opening as its own ending, so the
    whole chain is generated towards the material instead of being crossfaded
    onto it at the end. ``overlap_strength`` governs those reverse seams exactly
    as it governs forward ones. One combination is refused in this mode; see the
    422 list below.

    TWO OR MORE CLIPS *WITH* A ``source_video`` -> ``"bridge"``. The chain fills
    the span between two uploads: it begins on the start source's tail (trimmed
    off the delivery, as on any V2V continuation) and ends on the end source's
    head. THE SCHEDULE IS AN ORDINARY FORWARD CHAIN'S — nothing is generated
    backwards — and the only segment that differs from a plain chain is the LAST
    one, which is conditioned at BOTH ends at once: its head by the ordinary
    ``overlap_frames`` のり代, its tail by the band. The output-length promise is
    unchanged (the clips' own total, minus the trimmed start-source head).

    WHAT ``bridge`` COSTS is inside that last clip: when the two uploads are far
    apart in content, the transition between them shows there as a crossfade or
    a morph. THAT IS ACCEPTED BEHAVIOUR (owner ruling), not a defect —
    the mode is for material that is already similar, e.g. two takes of the same
    scene with the span between them missing. The one guarantee is the 422 below:
    the last clip must have free latents BETWEEN its two frozen ends.

    ONE CLIP IS THE RECOMMENDED USAGE FOR ``end_source`` ALONE (owner ruling).
    ``reverse`` (two or more clips, no start source) IS ACCEPTED BUT
    NOT RECOMMENDED: real-run gates showed a systematic morph at clip seams and
    at the tail (just before the anchor), which is accepted as a spec-level
    trade-off rather than treated as a defect. See Docs/VERIFICATION_LOG.md
    §64.7 / §65.8.

    (A fourth mode, ``"internal_segment"``, in which the band is APPENDED and
    the delivered length grows by ``context_frames``, is kept in ``chain_math``
    behind a test/rollback override that no request reaches: a request that
    would fit its shape gets ``"reverse"``, so a caller's length prediction
    does not add the band.)

    ``context_frames`` is a MULTIPLE OF 8, not 8n+1. The two ends sit on
    DIFFERENT latent grids because the video VAE is causal: latent 0 is a lone
    keyframe covering pixel 0 only, so a HEAD band is 8n+1 while a TAIL band is
    whole groups of 8 counted back from the end and never touches that keyframe
    (``chain_math.v_tail_latents``). Bounded [``end_context_frames_min``,
    ``end_context_frames_max``] of :class:`config.LimitsConfig`'s defaults
    (``_LIMITS_DEFAULTS``, which does not read ``config.yaml``).

    8 IS THE RECOMMENDED VALUE, AND THE DEFAULT OF 72 IS NOT. 72 is what the
    contract defaults to; the real-run comparison in Docs/VERIFICATION_LOG.md
    §61 settled on an 8-frame anchor, because a longer band spends the
    denoising window re-rendering the material and costs the generator its
    invention. The frontend sends its own value explicitly
    (``END_SOURCE_CONTEXT_FRAMES`` in its ``timeline/tailAlign.ts``) rather
    than letting the default apply.

    ``end_context_frames_max`` IS AN OPERATIONAL CAP, NOT A GEOMETRIC ONE. The
    band is free to span several stage-2 tiles (``ChainLayout.end_tile_bands``
    is the per-tile freeze plan), so no window geometry limits it; the cap is
    simply where measurement stops, kept to avoid shipping an unvalidated
    region. Raising it is an edit to :class:`config.LimitsConfig` plus a
    real-run quality gate, not a geometry change. There is likewise NO
    per-window cross-check on the request.

    OVERLAP >= 2 IS REQUIRED IN ``in_window`` MODE, AND NOT IN ``reverse`` OR
    ``bridge``. The rule was written for the ``internal_segment`` geometry, whose
    extra segment cost one more audio crossfade and made ``overlap_frames == 1``
    marginal — an exhaustive sweep found every degenerate case confined to kv=1.
    Neither ``reverse`` nor ``bridge`` appends a segment, so both spend exactly
    the audio budget an end-source-less chain spends; kv=1 is in fact
    ``reverse``'s intended value (one shared latent per reverse seam).
    ``in_window`` keeps the rule as a conservative choice (widening the accepted
    range is a behaviour change nothing needs). The rejections live in
    ``chain_math.compute_chain_layout`` and surface as 422s with a message
    telling the caller what to change; they are not re-checked here.

    ``strength`` (0.0..1.0, default 1.0) SOFTENS ONLY STAGE 1. 1.0 is a hard
    freeze at stage 1 too (mask ``0.0``). Below 1.0 the stage-1 mask value
    for the tail becomes ``1.0 - strength`` instead of ``0.0``, so stage 1 is
    allowed to drift from the material by degrees rather than being pinned to
    it outright — ``overlap_strength`` is the analogous knob for the seam
    BETWEEN generated segments, this one is for the seam onto the MATERIAL
    itself. STAGE 2 ALWAYS HARD-FREEZES (mask 0.0) REGARDLESS OF ``strength``,
    so the delivered last frame is the material either way: in the returned
    ``freeze_proof``, ``s2_video_tail`` is therefore always 0.0, while
    ``s1_video_tail`` being non-zero is EXPECTED (not a bug) whenever
    ``strength < 1.0`` — see ``freeze_proof.s1_expected_zero``. IT IS A
    VIDEO-ONLY KNOB: the material's audio band is hard-frozen in both stages at
    every strength, so ``s1_audio_tail`` / ``s2_audio_tail`` are 0.0 regardless
    (and ``s1_expected_zero`` speaks for the video pair alone).

    THE +1 PRIMER: the app cuts (or synthesises) ``context_frames + 1`` frames,
    not ``context_frames``. The causal video VAE spends the material's FIRST
    frame on its lone keyframe latent, which is not part of the tail band — so
    frame 0 of the upload never appears in the output and the delivered mp4 ends
    with the upload's frames 1..context_frames.

    OUTPUT LENGTH — ONE ANSWER FOR EVERY REACHABLE MODE: ``total_px ==
    clips_total_px``, i.e. the length the same clips would have produced with no
    end source at all. Asking for one 169-frame clip with a 24-frame band yields
    a 169-frame mp4 whose last 24 frames are the material; asking for three
    169-frame clips at ``overlap_frames == 1`` yields the 505 frames those clips
    assemble to, of which the last 24 are the material. Nothing is TRIMMED
    either, which is the reverse of ``source_video``: that one cuts its frozen
    head OFF the delivered mp4.

    THE MATERIAL'S AUDIO COMES WITH IT. A video end source with an audio track
    has that track frozen over the band alongside the video — no field, no
    toggle; a still image (or a video with no audio) simply has none and the
    tail's audio is generated freely. ``strength`` governs the VIDEO band only:
    the audio band is hard-frozen at every strength.

    Mutually exclusive with ``retake`` (it already owns both ends of its one
    window), ``source_audio`` (a driving audio track owns the whole timeline's
    audio and would collide with the band's frozen audio) and
    ``reference_video_id`` (a control adapter's per-segment conditioning
    competes with the frozen band).

    THE 422 THAT BELONGS TO THE TWO MULTI-CLIP MODES (``reverse`` and
    ``bridge``, from ``chain_math.compute_chain_layout``): A LAST CLIP too short
    to hold ``overlap_frames + the band`` is refused, naming the clip length that
    would work. Below that there is nothing free between the clip's two spoken-
    for ends — under ``reverse`` the latents handed backwards would be the frozen
    material rather than newly generated content; under ``bridge`` the denoiser
    would have no latent of its own to make the transition in.

    ``source_video`` + ``end_source`` + TWO OR MORE CLIPS selects ``bridge``;
    on ONE clip the same pair is the interpolation case, ``in_window``.

    It may also be combined with ``clips[0].conditioning_images`` — those
    keyframes condition the TIMELINE's first clip, which in ``reverse`` mode is
    the one generated LAST — and there is deliberately NO collision check between
    a keyframe and the band (owner ruling). In ``reverse`` and ``bridge`` modes
    the band is in the LAST clip and the keyframes are in the FIRST, so with two
    or more clips they cannot meet at all. In ``in_window`` mode a keyframe past
    frame 0 can land inside the band: both then condition the generation, and the
    picture delivered there is the material.
    """

    video_id: str | None = Field(None, min_length=1)
    image_id: str | None = Field(None, min_length=1)
    context_frames: int = Field(72)
    strength: float = Field(1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_end_source(self) -> "EndSourceSpec":
        if (self.video_id is None) == (self.image_id is None):
            raise ValueError(
                "end_source requires exactly one of video_id / image_id "
                "(a still is turned into a video server-side, so the two are "
                "alternatives, never a pair)"
            )
        cf = self.context_frames
        cf_min = _LIMITS_DEFAULTS.end_context_frames_min
        cf_max = _LIMITS_DEFAULTS.end_context_frames_max
        if cf < cf_min:
            raise ValueError(f"end_source.context_frames must be >= {cf_min}")
        if cf > cf_max:
            raise ValueError(
                f"end_source.context_frames must be <= {cf_max} "
                "(the cap is LimitsConfig.end_context_frames_max in config.py "
                "— an operational cap on the measured range, not a geometric "
                "limit)"
            )
        if cf % 8 != 0:
            raise ValueError(
                "end_source.context_frames must be a multiple of 8 (a tail band "
                "is whole latent groups counted back from the end — the head "
                "grid's 8n+1 does not apply)"
            )
        return self


class GenerateChainRequest(BaseModel):
    """A chain of clips assembled into ONE continuous masked AV-latent timeline.

    Additive to the frozen single-``/generate`` contract. Shares
    width/height/seed/frame_rate/pipeline across clips; each clip's stage-1
    prompt is the global ``prompt`` with the clip's own prompt appended
    (:meth:`clip_prompt`), and stage 2 refines every tile with the global
    ``prompt`` alone (:meth:`shared_prompt`). The family's numeric rules are
    not checked here: LTX's (the same FROZEN ÷64 resolution, 8n+1 frames and
    distilled 8-step / CFG=1.0 as its ``REQUEST_RULES``) are
    services/engines/ltx/chain_rules.py, MiniMax H3's are its adapter's
    ``validate_chain``, both applied by
    ``services.engines.validate_chain_for_family`` once the active family is
    known. The architecture below is LTX's; MiniMax H3's chain carries the
    previous clip's last latents over as the next clip's fixed head instead
    (Docs/MINIMAX_H3_DESIGN.md 裁定 84).

    ARCHITECTURE: every clip is a stage-1 SEGMENT of one timeline;
    the segments are stage-1 generated with a video+audio latent tail carry over
    a ``overlap_frames`` (= K_v LATENT-frame) overlap, crossfaded into one latent,
    then refined in temporal tiles and decoded ONCE. There is no per-clip mp4 and
    no pixel-domain concat/trim — boundaries live inside the single decode, so
    the seams are continuous.
    """

    prompt: str = Field(...)
    negative_prompt: str = Field("")

    # NAG（Normalized Attention Guidance, arXiv:2505.21179）— CFG を使わない
    # ネガティブプロンプト手法。詳細は GenerateRequest の同名フィールドを参照。
    # チェーンでは全クリップ・全ステージ共通で1本の negative_prompt が効く。
    nag_enabled: bool = False
    nag_scale: float = Field(11.0, ge=1.0, le=20.0)
    nag_tau: float = Field(2.5, ge=1.0, le=10.0)
    nag_alpha: float = Field(0.25, ge=0.0, le=1.0)

    # VSF（Value Sign Flip, arXiv:2508.10931）— 詳細は GenerateRequest の同名
    # フィールドを参照。チェーンでは全クリップ・全ステージ共通で1本の設定が効く。
    neg_method: Literal["nag", "vsf"] = "nag"
    vsf_scale: float = Field(1.5, ge=0.0, le=10.0)

    # Acceleration（生成高速化）— 詳細は GenerateRequest の同名フィールドを参照。
    # チェーンでは全クリップ・全ステージ共通で1つの設定が効く。sage 有効時は
    # 同一シードでも生成結果の細部が変わる点、vae_mode="prune_vaed" も同様に
    # 絵が変わる点、vae_mode が既存 vae_tiling と無関係である点も、すべて
    # GenerateRequest と同じ。
    attention_backend: Literal["sdpa", "sage"] = ATTENTION_BACKEND_DEFAULT
    # block_swap_prefetch: 詳細は GenerateRequest の同名フィールドを参照。
    # 既定は BLOCK_SWAP_PREFETCH_DEFAULT。off にすると同期スワップになる。
    block_swap_prefetch: bool = BLOCK_SWAP_PREFETCH_DEFAULT
    # keep_resident: 詳細は GenerateRequest の同名フィールドを参照。既定は
    # KEEP_RESIDENT_DEFAULT（常駐するメインメモリ量の実測は LTX 2.3 が
    # VERIFICATION_LOG §48、テキストエンコーダを常駐させる LTX 2.5 が §76）。
    # チェーンでも1つの設定がチェーン全体に効く（骨格キャッシュはジョブ単位
    # ではなくワーカー単位）。LTX 2.5 でも同じで、構築はジョブあたり1回だけで
    # ある（§76）。
    keep_resident: bool = KEEP_RESIDENT_DEFAULT
    # keep_resident_embeddings: 詳細は GenerateRequest の同名フィールドを参照。
    # 既定は KEEP_RESIDENT_EMBEDDINGS_DEFAULT。チェーンでも1つの設定がチェーン
    # 全体に効き、埋め込み処理器の構築はジョブあたり1回である（したがって節約
    # されるのは「次のジョブの構築」であって、チェーンの内側ではない）。LTX 2.3
    # で 422 になる点も単発と同じ（連結で断る項目は
    # services/engines/ltx/adapter.py の CHAIN_REJECT_TABLE が正本）。
    keep_resident_embeddings: bool = KEEP_RESIDENT_EMBEDDINGS_DEFAULT
    # fused_gguf_dequant_kernel: 詳細は GenerateRequest の同名フィールドを参照。
    # 既定は FUSED_GGUF_DEQUANT_KERNEL_DEFAULT（GenerateRequest と同じ）。
    # チェーンでも1つの設定がチェーン全体に効く。
    fused_gguf_dequant_kernel: bool = FUSED_GGUF_DEQUANT_KERNEL_DEFAULT
    vae_mode: Literal["default", "prune_vaed"] = "default"
    # embed_mp4_metadata: 詳細は GenerateRequest の同名フィールドを参照。
    # 既定は EMBED_MP4_METADATA_DEFAULT。チェーンでは完成した連結動画
    # （output.mp4）に刻む。
    embed_mp4_metadata: bool = EMBED_MP4_METADATA_DEFAULT

    # Dynamic Prompts（全ベースモデル共通、アプリ層同期ハンドラで展開）。
    # enabled=True のときワイルドカード __name__ や {a|b} を展開し、本文から
    # <lora:...> を抽出して loras へマージする。link_seed=True なら生成シードに
    # 連動、write_template=True なら元テンプレートを metadata["dynamic_prompts"] に記録。
    dynamic_prompts_enabled: bool = DYNAMIC_PROMPTS_ENABLED_DEFAULT
    dynamic_prompts_link_seed: bool = DYNAMIC_PROMPTS_LINK_SEED_DEFAULT
    dynamic_prompts_write_template: bool = DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT
    # vram16_mode: 詳細は GenerateRequest の同名フィールドを参照。
    # H3 の validate_chain が既定値を書き戻す。
    vram16_mode: bool | None = Field(None)
    # pi_h3: 詳細は GenerateRequest の同名フィールドを参照（MiniMax H3 の
    # 高速化 pi-H3。既定 "off" は今日の連結と一切変わらない）。連結・V2V・
    # Retake の全クリップに 1 つの選択が効く。有効のとき、送られなかった
    # num_inference_steps と、省略された shift_video / shift_audio は選択の値で
    # 埋まり（H3 の validate_chain）、違う値を明示すると 422 で断る。ファイルの
    # 有無と本体の重みとの照合も単発と同じく受付で行う。LTX 2.3／2.5 は "off"
    # 以外を 422 FEATURE_UNSUPPORTED で断る（各アダプタの CHAIN_REJECT_TABLE）。
    # 実際に効いたかどうかは metadata.json の pi_h3_used（pi-H3 のジョブだけ）。
    pi_h3: Literal["off", "4steps", "2steps", "v15_4steps", "v15_2steps"] = "off"
    # sol_vae: 詳細は GenerateRequest の同名フィールドを参照（MiniMax H3 の
    # 高速化 Sol-H3-VAE。既定 false は今日の連結と一切変わらない）。連結・V2V・
    # Retake の 1 回の復号に効く（大きさはつないだあとの潜在で数える）。
    # pi_h3 と同時には指定できない。LTX 2.3／2.5 は
    # true を 422 FEATURE_UNSUPPORTED で断る（各アダプタの CHAIN_REJECT_TABLE）。
    # 実際に使えたかどうかは metadata.json の sol_vae_used（true のジョブだけ）。
    sol_vae: bool = False
    # spark_h3 / spark_h3_topk_ratio / spark_h3_full_steps: 詳細は
    # GenerateRequest の同名フィールドを参照（MiniMax H3 の高速化 Spark-H3。
    # 既定 false は今日の連結と一切変わらない）。連結・V2V・Retake の全クリップに
    # 1 つの指定が効き、フル演算のステップはクリップごとに数え直す。LTX 2.3／2.5
    # は spark_h3 の true を 422 FEATURE_UNSUPPORTED で断る（各アダプタの
    # CHAIN_REJECT_TABLE）。実際に効いたかどうかは metadata.json の
    # spark_h3_used（true のジョブだけ）。
    spark_h3: bool = False
    spark_h3_topk_ratio: float = Field(0.2, ge=0.01, le=0.5)
    spark_h3_full_steps: int = Field(2, ge=0, le=10)
    # keep_reference_latents: 詳細は GenerateRequest の同名フィールドを参照
    # （MiniMax H3 の参照素材の符号化結果の保持。既定 false は今日の連結と
    # 一切変わらない）。LTX 2.3／2.5 は true を 422 FEATURE_UNSUPPORTED で断る
    # （各アダプタの CHAIN_REJECT_TABLE）。
    keep_reference_latents: bool = False
    # keep_text_conditioning: 詳細は GenerateRequest の同名フィールドを参照
    # （テキストエンコーダーの条件付けの保持。MiniMax H3・LTX 2.3・LTX 2.5 で
    # 使える。既定 false は今日の連結と一切変わらない）。
    keep_text_conditioning: bool = False
    # te_combined_read: 詳細は GenerateRequest の同名フィールドを参照
    # （MiniMax H3 のテキストエンコーダーのまとめ読み。既定 false は今日の連結と
    # 一切変わらない）。LTX 2.3／2.5 は true を 422 FEATURE_UNSUPPORTED で断る
    # （各アダプタの CHAIN_REJECT_TABLE）。
    te_combined_read: bool = False

    width: int = Field(512, ge=256, le=4096)
    height: int = Field(320, ge=128, le=4096)
    crop_output: CropOutput | None = None

    frame_rate: float = Field(24.0, ge=1.0, le=60.0)
    # 既定 8 は LTX の蒸留の段数（LTX の送信本文と保存される request がこの値を
    # 持つ）。MiniMax H3 の validate_chain は、この欄が送られなかったこと
    # （model_fields_set に無いこと）を見て H3 の既定値を書き込む。
    num_inference_steps: int = Field(8, ge=1, le=100)
    # MiniMax H3 のスケジュールの shift（映像・音声）。GenerateRequest の同名
    # フィールドと同じ形。None ＝系統の既定値（H3 の validate_chain が書き戻す。
    # LTX には概念が無く、None のまま無視される）。
    shift_video: float | None = Field(None, gt=0)
    shift_audio: float | None = Field(None, gt=0)
    guidance_scale: float = Field(1.0, ge=0.0, le=20.0)
    seed: int = -1
    pipeline: Literal["distilled", "two_stage_hq"] = "distilled"

    # Continuity: overlap = K_v LATENT frames shared between consecutive
    # stage-1 segments (the previous segment's tail is copied into the next
    # segment's head and frozen at ``overlap_strength``). The Field default
    # below is the spike-validated K_v; it must be < every clip's stage-1
    # latent-frame count.
    overlap_frames: int = Field(3, ge=1, le=8)
    overlap_strength: float = Field(0.5, ge=0.0, le=1.0)
    # MiniMax H3's clip overlap in PIXEL frames, a different unit from
    # overlap_frames above (which H3 ignores): one of
    # h3_chain_math.H3_CHAIN_OVERLAP_CHOICES, checked by H3's validate_chain,
    # which writes 22 back over None. Both LTX families refuse the field
    # (CHAIN_REJECT_TABLE).
    overlap_pixel_frames: int | None = None

    # 1..24 clips. A plain chain needs at least 2 (a single clip is just
    # /generate); the clip-count floor in the model_validator lists the inputs
    # that make a single clip legal. Field floor is 1 so those paths validate;
    # capped so the timeline stays within MAX_CHAIN_TOTAL_PIXEL_FRAMES.
    clips: list[ChainClip] = Field(..., min_length=1, max_length=24)

    # Video-to-video continuation (optional). When set, the tail of an
    # uploaded source video is frozen as clip-0's head; see :class:`SourceVideoSpec`.
    source_video: SourceVideoSpec | None = None

    # Audio-to-video (optional). When set, an uploaded audio track is frozen as
    # the chain's audio latent and the video is generated to match it; see
    # :class:`SourceAudioSpec`. Mutually exclusive with ``source_video``.
    source_audio: SourceAudioSpec | None = None

    # Retake — temporal inpainting (optional; a request omitting this field
    # sends no "retake" key in the worker payload — the adapters' payload tests
    # pin the default chain key set). See :class:`RetakeSpec`.
    retake: RetakeSpec | None = None

    # End source — the chain ENDS with an uploaded video / still (optional; a
    # request omitting this field sends no "end_source" key in the worker
    # payload — the adapters' payload tests pin the default chain key set).
    # See :class:`EndSourceSpec`.
    end_source: EndSourceSpec | None = None

    # Latent anchor — MiniMax H3's colour-creep correction (optional, 台帳
    # §1-308; the API default is off). A request omitting this field sends no
    # "latent_anchor" key in the worker payload — the adapters' payload tests
    # pin the default chain key set. Its None fields are written back by H3's
    # validate_chain; both LTX families refuse it (CHAIN_REJECT_TABLE). See
    # :class:`LatentAnchorSpec`.
    latent_anchor: LatentAnchorSpec | None = None

    # Style/character IC-LoRA (optional). Same ``LoraSpec`` type/validation as
    # ``GenerateRequest.loras``; the strengths apply uniformly to EVERY clip and
    # every stage of the chain (no per-clip strengths — owner decision).
    # A2V (source_audio) and V2V continuation (source_video) may be combined with
    # loras (no exclusivity guard).
    loras: list[LoraSpec] = Field(default_factory=list)

    # Reference-video CONTROL IC-LoRA (optional): a chain MAY carry a
    # ``reference_video_id`` like a single ``/generate``, on ANY clip count the
    # ``clips`` field allows (owner decision). One long reference video covers
    # the WHOLE assembled timeline; the server auto-slices it into per-clip
    # windows for each stage-1 segment (chain_math.video_segment_windows), so
    # no per-clip upload exists or is needed. A reference shorter than the
    # timeline is not an error — segments past the end of the reference simply
    # generate without one. A depth-preprocess control adapter is the exception
    # (Video-Depth-Anything is a whole-clip design that cannot be windowed):
    # that combination is rejected on >1 clip, at the endpoint
    # (LORA_DEPTH_CHAIN_UNSUPPORTED). Mutually exclusive with ``source_video``:
    # the frozen V2V source head and a reference-conditioned control adapter
    # would otherwise compete for clip 0's head. Same type/bounds as
    # ``GenerateRequest.reference_video_id`` /
    # ``conditioning_attention_strength`` / ``reference_video_strength`` (see
    # there for field-level rationale); the control-vs-style adapter kind check
    # needs the registry, so it lives at the endpoint (api/generate_chain.py),
    # mirroring the single-generate check.
    reference_video_id: str | None = None
    conditioning_attention_strength: float | None = Field(None, ge=0.0, le=1.0)
    reference_video_strength: float | None = Field(None, ge=0.0, le=1.0)

    # Chunked-upsample opt-in (optional). When True the engine upsamples the
    # assembled stage-1 timeline in temporal chunks (halo overlap + CPU
    # offload) instead of one whole-timeline GPU pass, trading time for a flat
    # VRAM ceiling so long high-resolution chains fit a smaller GPU (see the
    # measured record); when False the engine keeps the one-pass path (owner
    # decision: the chunked path is opt-in, so the one-pass path is left
    # untouched).
    chunked_upsample: bool = False

    # Stage-2 window preset (optional; a request omitting this field sends no
    # "stage2_window" key in the worker payload). "standard" is the default
    # tile layout. The other tiled windows trade seams against per-tile
    # weight: "high_resolution" (a shorter window with a wider overlap) costs
    # fewer attention tokens per tile but gets MORE seams (owner decision); the
    # "w25".."w61" ladder (named for the window length) gets FEWER seams at the
    # cost of a heavier tile against the comfortable per-tile budget (the chain
    # budgets in the comfort_budgets table, served from the base-model
    # manifests' ``comfort`` block).
    #
    # Named for the geometry, NOT for a duration: the window's advance is a
    # LATENT-frame count, so its wall-clock length depends on frame_rate. The UI
    # is what renders it as seconds for the frame rate actually chosen.
    # chain_math.STAGE2_WINDOW_PRESETS is the single source of truth for the
    # numbers behind each name.
    #
    # "full_length" (no overlap between tiles) is the a2v (audio-to-video)
    # window: its length in pixel frames equals the ChainClip.num_frames
    # ceiling, so a ONE-clip chain always fits in a SINGLE stage-2 tile and its
    # stage-2 becomes exactly what plain POST /generate does — no tile seam
    # anywhere on the timeline. It is restricted below to 1 clip + source_audio,
    # the shape the Single/Batch a2v flow builds. It deliberately does NOT bound
    # how long that clip may comfortably be: that axis is
    # config.limits.spill_free_frames (the per-resolution comfortable frame cap
    # the server publishes), not this one.
    stage2_window: Literal[
        "standard", "high_resolution", "full_length",
        "w25", "w28", "w31", "w34", "w37", "w40", "w43",
        "w46", "w49", "w52", "w55", "w58", "w61",
    ] = "standard"

    @model_validator(mode="after")
    def validate_chain_constraints(self) -> "GenerateChainRequest":
        # The family's numeric rules (LTX: the 64 multiple, the distilled 8
        # steps / CFG 1.0, the V2V source_video.context_frames minimum / 8n+1 /
        # clip-0 comparison, 8n+1 and the overlap per clip, the keyframe grid,
        # the timeline geometry and its cap) are not checked here: they run once
        # the active family is known (services.engines.validate_chain_for_family;
        # LTX's are services/engines/ltx/chain_rules.py).
        if self.retake is None and len(self.prompt) < 1:
            raise ValueError("prompt must not be empty")
        if self.crop_output is not None:
            if self.crop_output.width > self.width:
                raise ValueError("crop_output.width must be <= width")
            if self.crop_output.height > self.height:
                raise ValueError("crop_output.height must be <= height")

        # A2V + V2V are mutually exclusive (do not mix an uploaded continuation
        # video with an uploaded driving audio). Rejected up front.
        if self.source_audio is not None and self.source_video is not None:
            raise ValueError(
                "source_audio and source_video are mutually exclusive "
                "(A2V and V2V cannot be combined)"
            )

        # A clip's own A2V (MiniMax H3, 台帳 §1-120) takes the same exclusions
        # as the single A2V on the chain: not with an input video, not with a
        # retake. With ``references`` it is accepted (the panel keeps them apart).
        clip_audio = [i for i, c in enumerate(self.clips) if c.source_audio is not None]
        if clip_audio:
            if self.source_video is not None:
                raise ValueError(
                    f"clips[{clip_audio[0]}].source_audio and source_video are mutually "
                    "exclusive (A2V and V2V cannot be combined)"
                )
            if self.retake is not None:
                raise ValueError(
                    f"clips[{clip_audio[0]}].source_audio and retake are mutually "
                    "exclusive (both want to own the clip's audio latent)"
                )

        # A2V accepts any clip count the ``clips`` field allows (long A2V). The
        # uploaded audio is ONE track spanning the whole assembled timeline;
        # chain_math.audio_segment_windows hands each stage-1 segment its own
        # window on that global audio latent (consecutive windows overlap by the
        # same per-join K_a the assembler crossfades with), so no per-clip audio
        # upload exists — and none is needed.

        # Retake owns BOTH ends of the one and only clip, so it cannot share the
        # timeline with any other head/end claimant. Rejected up front, in the
        # same style as the source_audio/source_video pair above.
        if self.retake is not None:
            if self.source_video is not None:
                raise ValueError(
                    "retake and source_video are mutually exclusive (a retake "
                    "freezes both ends of an existing window; a V2V continuation "
                    "freezes clip 0's head and generates onward)"
                )
            if self.source_audio is not None:
                raise ValueError(
                    "retake and source_audio are mutually exclusive (both want to "
                    "own the chain's audio latent)"
                )
            if self.reference_video_id is not None:
                raise ValueError(
                    "retake and reference_video_id are mutually exclusive (a "
                    "control adapter's reference conditioning would compete with "
                    "the frozen retake glue bands)"
                )
            if self.clips[0].conditioning_images:
                raise ValueError(
                    "retake is mutually exclusive with clips[0].conditioning_images "
                    "(the window's own frames already occupy the frozen ends)"
                )
            if self.clips[0].references:
                raise ValueError(
                    "retake is mutually exclusive with clips[0].references "
                    "(a Reference's conditioning would compete with the frozen "
                    "retake glue bands)"
                )
            # The window IS the clip; clips[0].num_frames is its length.
            if len(self.clips) != 1:
                raise ValueError("retake requires exactly 1 clip (the window itself)")

        # An end source freezes the tail of the WHOLE chain, so it cannot share
        # the timeline with anything else that claims an end or the audio track.
        # Rejected up front, in the same style as the retake block above. NOT
        # exclusive with source_video (start + end IS the interpolation use case)
        # nor with clips[0].conditioning_images (a keyframe is legal; there is
        # deliberately no keyframe x band collision check — see the note after
        # the layout below).
        if self.end_source is not None:
            if self.retake is not None:
                raise ValueError(
                    "retake and end_source are mutually exclusive (a retake "
                    "window already freezes the tail of the single clip it "
                    "regenerates; an end source freezes the tail of the whole "
                    "chain)"
                )
            if self.source_audio is not None:
                raise ValueError(
                    "end_source and source_audio are mutually exclusive (a "
                    "driving audio track owns the whole timeline's audio, while "
                    "an end source freezes the material's own audio over the "
                    "band — the two would collide at the end)"
                )
            if self.reference_video_id is not None:
                raise ValueError(
                    "end_source and reference_video_id are mutually exclusive (a "
                    "control adapter's per-segment reference conditioning would "
                    "compete with the frozen end-source band)"
                )

        # Clip-count floor: WITHOUT a source (video OR audio), a reference video,
        # a retake or an end_source, a chain needs >= 2 clips (a single clip is
        # just /generate). WITH a source_video the frozen source head IS the prior
        # segment, WITH a source_audio a single clip is the whole timeline, WITH
        # reference_video_id a single clip is a 1-clip reference-conditioned
        # chain, WITH a retake the single clip IS the window being repaired, and
        # WITH an end_source a single clip is "a 5-second video that ends with
        # this" (owner decision) — so 1 clip is OK in all five cases. (Forgetting
        # the retake term here would 422 EVERY retake request before it reached
        # any of its own validation.)
        if (
            self.source_video is None
            and self.source_audio is None
            and self.reference_video_id is None
            and self.retake is None
            and self.end_source is None
            and len(self.clips) < 2
        ):
            raise ValueError("chain requires at least 2 clips")

        # V2V continuation cross-validation (all 422 at request time; the
        # ``context_frames < clips[0].num_frames`` check is LTX's and lives in
        # services/engines/ltx/chain_rules.py validate_ltx_chain):
        if self.source_video is not None:
            # The frozen source head occupies clip-0's first latent frames, so the
            # start-frame slot is taken by the source — clip 0 cannot also carry
            # conditioning images.
            if self.clips[0].conditioning_images:
                raise ValueError(
                    "source_video is mutually exclusive with clips[0].conditioning_images "
                    "(the source tail already occupies clip 0's frozen head)"
                )

        for i, clip in enumerate(self.clips):
            # Only clip 0 may carry conditioning images.
            if i > 0 and clip.conditioning_images:
                raise ValueError(
                    "only clip 0 may carry conditioning_images (later clips are "
                    "later segments of one continuous timeline)"
                )
            # 枚数の上限は系統に依らない（GenerateRequest と同じ）。格子への
            # スナップと重複の検査は系統の規則（LTX は chain_rules.py）。
            if len(clip.conditioning_images) > MAX_CONDITIONING_IMAGES:
                raise ValueError(
                    f"clips[{i}]: at most {MAX_CONDITIONING_IMAGES} conditioning images "
                    "are supported"
                )
            # References: one material per (kind, slot) within a clip (the same
            # rule as GenerateRequest's). The counts and the slot ranges are
            # the family's (RequestRules.violation, per clip).
            seen_slots: set[tuple[str, int]] = set()
            for ref in clip.references:
                if (ref.kind, ref.slot) in seen_slots:
                    raise ValueError(
                        f"clips[{i}]: references has two {ref.kind} entries for slot "
                        f"{ref.slot} (each card number appears once per kind)"
                    )
                seen_slots.add((ref.kind, ref.slot))

        # The stage-2 window checks below stay on the schema (the schema tests
        # build the model directly for them). Stage-2 window preset -> the
        # (v_tile, v_adv) the engine will actually tile with.
        import chain_math
        stage2_v_tile, _stage2_v_adv = chain_math.resolve_stage2_window(self.stage2_window)

        # "full_length" (the zero-overlap, single-tile a2v window) is only
        # geometrically valid on the shape the a2v flow builds. Two independent
        # checks, each with its own message, so the 422 says which one failed.
        if self.stage2_window == chain_math.STAGE2_WINDOW_FULL_LENGTH:
            if len(self.clips) != 1:
                raise ValueError(
                    f'stage2_window="full_length" requires exactly 1 clip (got '
                    f"{len(self.clips)}): the window spans the WHOLE timeline as "
                    "one stage-2 tile, which only fits inside the 481-frame "
                    "per-clip ceiling when there is a single clip"
                )
            if self.source_audio is None:
                # Scope limit, not geometry: a 1-clip chain without audio would
                # tile fine, but the window is unlocked for the a2v flow only
                # (owner decision). THIS is the line to delete if a
                # non-A2V single-clip chain ever wants the same whole-timeline
                # stage-2.
                raise ValueError(
                    'stage2_window="full_length" requires source_audio (it is '
                    "the audio-to-video window; every other chain shape uses "
                    "one of the tiled windows (standard / high_resolution / "
                    "w25..w61))"
                )
            # No source_video / retake exclusivity check here on purpose: both
            # are ALREADY mutually exclusive with source_audio further up (the
            # source_audio x source_video pair and the retake x source_audio
            # pair), so those combinations 422 before reaching this block.

        # V2V x non-default window: the frozen source head must leave stage-2
        # TILE 0 something to generate. The V2V context cap
        # (v2v_context_frames_max; SourceVideoSpec checks config.py's
        # LimitsConfig value) is sized for the standard window, whose
        # chain_math.stage2_max_context_px ceiling is above it (as is every wider
        # "w*" window's), and is deliberately NOT changed here — a narrower window
        # such as "high_resolution" has a ceiling below the cap and needs its own
        # check, or a context at the cap would freeze tile 0 completely (an
        # untested degenerate that compute_chain_layout's own `n_ctx_v > v_tile`
        # guard would still wave through, since it only rejects a head LONGER
        # than the tile).
        if self.source_video is not None:
            max_ctx = chain_math.stage2_max_context_px(stage2_v_tile)
            if self.source_video.context_frames > max_ctx:
                raise ValueError(
                    f"source_video.context_frames ({self.source_video.context_frames}) "
                    f"must be <= {max_ctx} when stage2_window={self.stage2_window!r} "
                    "(a longer frozen head would fill the whole first stage-2 "
                    "window, leaving nothing to generate). Shorten context_frames "
                    "or choose a wider stage2_window."
                )

        # NO end-source x window cross-validation here. The band may span as many
        # stage-2 tiles as it needs (``chain_math`` publishes the per-tile plan in
        # ``ChainLayout.end_tile_bands``), so there is no window-derived ceiling
        # to check: end_context_frames_max (EndSourceSpec checks config.py's
        # LimitsConfig value) is an OPERATIONAL cap, not a geometric one.

        # Retake x non-default window: ALLOWED. A retake window must be refined
        # as ONE stage-2 tile, which is enforced by BOUNDING the window
        # (chain_math.retake_max_window_px(v_tile)) in LTX's chain rules
        # (services/engines/ltx/chain_rules.py), together with the rest of the
        # timeline geometry (chain_math.compute_chain_layout) and the
        # MAX_CHAIN_TOTAL_PIXEL_FRAMES cap.
        # config.limits.retake_window_{min,max}_frames publishes the
        # STANDARD-preset numbers; a client that offers other windows is
        # responsible for mirroring retake_max_window_px(v_tile) (see config.py).

        # NO end-source x clip-0-keyframe collision check here (owner ruling). In
        # the ``reverse`` and ``bridge`` modes the band is the LAST clip's tail
        # while the keyframes belong to the FIRST, so with two or more clips they
        # cannot reach each other and the test would be identically false. (Under
        # ``bridge`` a start source occupies clip 0's head as well, but that pair
        # is mutually exclusive with keyframes at the request level.) In the
        # ``in_window`` mode a keyframe CAN land inside the band (it is the clip's
        # own tail); it is accepted — see EndSourceSpec's docstring.

        # Reference-video CONTROL IC-LoRA: mirrors the same check in
        # GenerateRequest.validate_ltx_constraints plus the V2V exclusivity below.
        # The reverse still holds unconditionally: a reference video only ever
        # conditions a lora. When dynamic_prompts_enabled is True, control LoRAs
        # may arrive inside the prompt template and are extracted after expansion,
        # so these three checks are deferred to api/generate_chain.py.
        if not self.dynamic_prompts_enabled:
            if self.reference_video_id and not self.loras:
                raise ValueError(
                    "reference_video_id requires at least one lora (the reference "
                    "video only conditions an IC-LoRA)"
                )

            # A reference video accepts any clip count the ``clips`` field allows
            # (owner decision). A long reference video is ONE upload spanning the
            # whole assembled timeline; chain_math.video_segment_windows hands each
            # stage-1 segment its own pixel-frame window on that reference (segments
            # past the end of a too-short reference just generate without one — no
            # error). A depth-preprocess control adapter is refused on >1 clip, at
            # the endpoint (api/generate_chain.py) where the adapter's registry entry
            # is resolved, not here.

            # IC-LoRA control-adjustability fields only apply to a lora job.
            if self.conditioning_attention_strength is not None and not self.loras:
                raise ValueError(
                    "conditioning_attention_strength requires at least one lora "
                    "(it only adjusts an IC-LoRA control signal)"
                )
            if self.reference_video_strength is not None and not self.loras:
                raise ValueError(
                    "reference_video_strength requires at least one lora "
                    "(it only adjusts an IC-LoRA reference conditioning)"
                )
        # V2V continuation freezes clip 0's head from the source tail; a
        # reference-conditioned control adapter also drives conditioning at clip 0.
        # Disallow combining them (mirrors the source_audio/source_video
        # exclusivity above) rather than defining a precedence rule between the
        # two clip-0 heads.
        if self.reference_video_id and self.source_video is not None:
            raise ValueError(
                "reference_video_id and source_video are mutually exclusive "
                "(a control adapter's reference conditioning would compete with "
                "the frozen V2V source head at clip 0)"
            )
        if self.nag_enabled and not self.negative_prompt.strip():
            raise ValueError("nag_enabled requires a non-empty negative_prompt")
        return self

    def shared_prompt(self) -> str:
        """The shared ``prompt`` with both ends trimmed.

        Stage 2 refines every tile with this string alone; it rides the worker
        payload as the top-level ``prompt``.
        """
        return self.prompt.strip()

    def clip_prompt(self, index: int) -> str:
        """Stage-1 prompt for clip ``index``: the shared prompt + the clip's own
        (the rule is :func:`compose_clip_prompt`). This is the worker payload's
        ``clips[].prompt``.
        """
        return compose_clip_prompt(self.prompt, self.clips[index].prompt)

    def to_clip_request(self, index: int) -> "GenerateRequest":
        """Build the per-clip :class:`GenerateRequest` (clip 0 keeps its images).

        LIVE PATH: ``services/job_store.py`` (``create_chain_if_idle``) calls
        this on every chain job creation, and the result is re-validated as a
        ``GenerateRequest`` and stored as ``JobRecord.request``. Any field added
        to ``GenerateChainRequest`` that is not transcribed here silently drops
        out of the stored/serialized request for a chain job — omitting the nag
        fields would make chain creation 500 (nag_enabled True + empty
        negative_prompt would fail GenerateRequest's own validator).

        The acceleration fields (``attention_backend``, ``block_swap_prefetch``,
        ``keep_resident``, ``keep_resident_embeddings``,
        ``fused_gguf_dequant_kernel`` and ``vae_mode``) are
        transcribed for the same reason: they do not fail validation when
        dropped, so an omission would silently mis-report a chain job's
        settings in the stored record (GET /jobs' ``request`` would claim
        the default for a chain that sent another value; a chain's metadata.json is written from
        the chain request itself).
        The chain's OWN worker payload is built from the chain request, not from
        this per-clip copy — this transcription only feeds the stored record.
        ``embed_mp4_metadata`` is transcribed for the same reason (the stored
        record would otherwise claim the default), and so are ``vram16_mode``,
        ``shift_video`` and ``shift_audio`` (MiniMax H3's; ``None`` on LTX) and
        ``pi_h3`` / ``sol_vae`` / ``spark_h3`` (with its two numbers) /
        ``keep_reference_latents`` (MiniMax H3's;
        ``"off"`` / ``False`` on LTX, which refuses any other) and
        ``keep_text_conditioning`` (every engine's; an LTX chain forwards it
        to the worker as the single path does) and ``te_combined_read``
        (MiniMax H3's; ``False`` on LTX, which refuses ``True``).

        ``retake`` is deliberately NOT transcribed, following the same precedent
        as ``source_video``: it has no counterpart on ``GenerateRequest``, so
        there is nothing to drop it INTO, and dropping it changes no validation
        outcome. The chain's ``source_audio`` is deliberately NOT copied either,
        although ``GenerateRequest`` has a field of the same name: that one is
        the single-generate :class:`SingleSourceAudioSpec` (a different type,
        with a strength), so the stored per-clip record keeps ``None`` there.
        The authoritative copy of all three is ``JobRecord.chain_request``,
        which ``run_chain_job`` reads and which the worker payload is built
        from. A clip's own ``source_audio`` (:class:`ChainClipSourceAudioSpec`)
        is not copied either, for the same reason (the stored record keeps
        ``None``; the chain request holds every clip's).
        ``end_source`` follows that same precedent for the same reasons, and so
        do ``latent_anchor`` (MiniMax H3's chain-only correction: a single
        generate has no later clips to correct) and ``overlap_pixel_frames``
        (MiniMax H3's clip overlap: a single generate has no seam).

        ``references`` is transcribed from clip ``index``, so the per-clip
        record names what that clip sent. The stored record is built for clip
        0 only (``create_chain_if_idle``), so — like ``conditioning_images`` —
        it keeps clip 0's references alone; the
        authoritative copy of every clip's is ``JobRecord.chain_request``,
        which ``run_chain_job`` resolves the paths from.

        ``prompt`` is the chain's shared ``prompt`` exactly as sent (not
        trimmed, no clip prompt appended), so the stored record shows what the
        client wrote for the whole chain. The worker payload does not read it:
        the adapters build theirs from :meth:`shared_prompt` and
        :meth:`clip_prompt`.
        """
        clip = self.clips[index]
        return GenerateRequest(
            prompt=self.prompt or " ",
            negative_prompt=self.negative_prompt,
            nag_enabled=self.nag_enabled,
            nag_scale=self.nag_scale,
            nag_tau=self.nag_tau,
            nag_alpha=self.nag_alpha,
            neg_method=self.neg_method,
            vsf_scale=self.vsf_scale,
            attention_backend=self.attention_backend,
            block_swap_prefetch=self.block_swap_prefetch,
            keep_resident=self.keep_resident,
            keep_resident_embeddings=self.keep_resident_embeddings,
            fused_gguf_dequant_kernel=self.fused_gguf_dequant_kernel,
            vae_mode=self.vae_mode,
            embed_mp4_metadata=self.embed_mp4_metadata,
            dynamic_prompts_enabled=self.dynamic_prompts_enabled,
            dynamic_prompts_link_seed=self.dynamic_prompts_link_seed,
            dynamic_prompts_write_template=self.dynamic_prompts_write_template,
            vram16_mode=self.vram16_mode,
            pi_h3=self.pi_h3,
            sol_vae=self.sol_vae,
            spark_h3=self.spark_h3,
            spark_h3_topk_ratio=self.spark_h3_topk_ratio,
            spark_h3_full_steps=self.spark_h3_full_steps,
            keep_reference_latents=self.keep_reference_latents,
            keep_text_conditioning=self.keep_text_conditioning,
            te_combined_read=self.te_combined_read,
            width=self.width,
            height=self.height,
            crop_output=None,  # crop is applied once, on the final concat.
            num_frames=clip.num_frames,
            frame_rate=self.frame_rate,
            num_inference_steps=self.num_inference_steps,
            shift_video=self.shift_video,
            shift_audio=self.shift_audio,
            guidance_scale=self.guidance_scale,
            seed=self.seed,
            pipeline=self.pipeline,
            conditioning_images=clip.conditioning_images if index == 0 else [],
            references=clip.references,
        )


class UploadImageResponse(BaseModel):
    image_id: str
    original_filename: str
    stored_path: str
    width: int
    height: int
    content_type: str


class UploadVideoResponse(BaseModel):
    video_id: str
    original_filename: str
    stored_path: str
    content_type: str
    size_bytes: int
    # True only when a cut actually ran and succeeded: either the window of the
    # optional trim_start_sec/trim_duration_sec query arguments or the
    # max_frames ceiling (see services/video_upload_store.VideoUploadStore.save).
    # Additive: older clients simply ignore it, and an upload that sends
    # neither always reports False.
    trimmed: bool = False
    # What the STORED file measures (post-cut when a cut ran). Both None unless
    # the upload asked to be measured by sending ``max_frames`` -- an ordinary
    # upload spends no extra ffprobe. Also None whenever a probe or cut failed:
    # "unknown" is a legitimate answer and the client is expected to fall back
    # (the end source estimates the band length from the media duration
    # instead) rather than treat it as an error.
    # The end source's automatic band length is computed FROM these numbers, so
    # they must describe the file the server actually kept, never the original
    # upload -- see services/video_upload_store.VideoUploadStore.save.
    frame_count: int | None = None
    fps: float | None = None


class UploadAudioResponse(BaseModel):
    audio_id: str
    original_filename: str
    stored_path: str
    content_type: str
    size_bytes: int


class JoinRequest(BaseModel):
    """POST /jobs/{job_id}/join body (V2V, ADDITIVE — an endpoint of its own).

    Server-side join of a completed V2V job's continuation (``output.mp4``, the
    NEW part only) back onto its uploaded source video, producing ``joined.mp4``
    next to the job output. GPU-free (ffmpeg only) and independent of the
    single-GPU-job guard.

    ``audio_smoothing`` selects the audio treatment at the junction:

    * ``True`` — crossfade: a true overlapped equal-power crossfade
      via the engine's ``<stem>_audio_handle.wav`` sidecar when the job has one,
      else the no-handle fade-pair (see ``services/video_io.join_v2v`` and
      Docs/V2V_AUDIO_JOIN_RESEARCH.md).
    * ``False`` — hard concat (no fades). Kept for parity/testing; the GUI only
      exposes the smoothed path.

    ``handle_crossfade_ms`` applies to the handle true-crossfade only; it is an
    audio-only acrossfade (the video is always a hard cut at the seam). Its
    default is longer than the VERIFICATION_LOG §24.7 sweet spot, which left
    the seam slightly audible on real content (VERIFICATION_LOG §26.3); the
    GUI's crossfade dropdown offers alternatives. All fields are optional; an
    empty body ``{}`` uses every field's default.
    """

    audio_smoothing: bool = True
    handle_crossfade_ms: int = Field(300, ge=0, le=2000)
    # V2V Join tail-keep: keep only this many trailing seconds of the uploaded
    # source before concatenating the continuation, so the join delivers "the
    # last N seconds of the original + the new part". 0 is the explicit request
    # to join the source at full length. When the source is already this short
    # (or shorter) it is joined at full length unchanged.
    source_tail_seconds: float = Field(5.0, ge=0.0)


class JoinResponse(BaseModel):
    """POST /jobs/{job_id}/join result (synchronous 200).

    ``join_mode`` is the treatment actually applied: ``handle_crossfade`` |
    ``fade_pair`` | ``hard_concat`` | ``video_only`` (either side had no audio).
    ``source_normalized`` reports whether the uploaded source needed an ffmpeg
    normalization pass (scale + center-crop + fps resample) to match the
    continuation's resolution/fps before joining.
    """

    job_id: str
    joined_path: str
    join_mode: str
    source_normalized: bool
    source_lufs: float | None = None
    continuation_lufs_before: float | None = None
    fade_ms_applied: int = 0
    handle_crossfade_ms_applied: int = 0
    handle_context_seconds: float | None = None
    loudness_matched: bool = False
    # V2V Join tail-keep: seconds of the source dropped from its head by the
    # tail-keep trim (= source full duration - kept duration), i.e. the offset at
    # which the continuation begins in the joined timeline. 0.0 when no trim ran
    # (source_tail_seconds=0 or source already at/under that length).
    trimmed_source_seconds: float = 0.0
    # The source's measured fps (ffprobe). None when it could not be probed.
    source_fps: float | None = None


# Alpha Gen exit (第 3 弾): the fill colours of the chroma-key video, name ->
# hex. The ONE place the hex values live (the operation panel only knows the
# names). The list and its order are Docs/ALPHAGEN_DESIGN.md §10.2; the names
# match the presets of AviUtl2's ``data\Default\default.palette``.
ALPHA_CHROMA_COLORS: dict[str, str] = {
    "white": "FFFFFF",
    "red": "FF0000",
    "yellow": "FFFF00",
    "green": "00FF00",
    "aqua": "00FFFF",
    "blue": "0000FF",
    "magenta": "FF00FF",
    "black": "000000",
}
AlphaChromaColor = Literal[
    "white", "red", "yellow", "green", "aqua", "blue", "magenta", "black"
]
if set(get_args(AlphaChromaColor)) != set(ALPHA_CHROMA_COLORS):
    raise RuntimeError("AlphaChromaColor and ALPHA_CHROMA_COLORS name different colours")


class AlphaThresholds(BaseModel):
    """The matte levels the Alpha Gen exit applies before compositing
    (Docs/ALPHAGEN_DESIGN.md §10.1): matte values at or below
    ``transparent_threshold`` become 0, at or above ``opaque_threshold`` 255,
    and the values between are stretched linearly. Equal thresholds turn the
    matte into black and white (``>= opaque`` is 255); 0 / 255 leaves it
    unchanged. ``matte.mkv`` itself is never modified."""

    transparent_threshold: int = Field(7, ge=0, le=255)
    opaque_threshold: int = Field(248, ge=0, le=255)

    @model_validator(mode="after")
    def _ordered(self) -> "AlphaThresholds":
        if self.transparent_threshold > self.opaque_threshold:
            raise ValueError(
                "transparent_threshold must be <= opaque_threshold "
                f"(got {self.transparent_threshold} > {self.opaque_threshold})"
            )
        return self


class AlphaRgbaRequest(AlphaThresholds):
    """POST /jobs/{job_id}/alpha/rgba body (optional; ``{}`` or none uses the
    default thresholds). Makes the transparent ProRes 4444 MOV and its
    checkerboard preview, or reuses them when they were made with the same
    thresholds."""


class AlphaChromaRequest(AlphaThresholds):
    """POST /jobs/{job_id}/alpha/chroma body. ``color`` is required (one of
    :data:`ALPHA_CHROMA_COLORS`). Makes the chroma-key mp4 of that colour, or
    reuses it when it was made with the same thresholds."""

    color: AlphaChromaColor


class AlphaOutputResponse(BaseModel):
    """POST /jobs/{job_id}/alpha/rgba | chroma result (synchronous 200).

    ``path`` is store-relative (``outputs/<job>/rgba.mov`` or
    ``outputs/<job>/chroma_<color>.mp4``). ``reused`` is True when the file
    already existed with the same thresholds (and colour) and nothing was made.
    ``color`` is None for ``rgba``."""

    job_id: str
    kind: Literal["rgba", "chroma"]
    color: AlphaChromaColor | None = None
    transparent_threshold: int
    opaque_threshold: int
    path: str
    reused: bool


class AlphaOutputsInfo(BaseModel):
    """``JobResponse.alpha``: which Alpha Gen exit outputs exist now and the
    thresholds they were made with. An entry is present only when BOTH the
    record (``alpha_outputs.json``) has it and its file(s) exist (the rule
    lives in ``services.alpha_outputs_record.existing``). ``chroma`` is keyed
    by colour name (one file per colour)."""

    rgba: AlphaThresholds | None = None
    chroma: dict[str, AlphaThresholds] = Field(default_factory=dict)


class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"


class GenerateResponse(BaseModel):
    job_id: str
    status: JobStatus
    created_at: str


class GenerateChainResponse(BaseModel):
    job_id: str
    status: JobStatus
    created_at: str
    num_clips: int


class JobResult(BaseModel):
    video_url: str
    duration_seconds: float
    resolution: str
    file_size_bytes: int
    generation_time_seconds: float
    seed_used: int
    output_path: str
    metadata_path: str


class JobResponse(BaseModel):
    job_id: str
    status: JobStatus
    progress: float
    current_step: int | None
    total_steps: int | None
    # ADDITIVE: pipeline phase of the latest progress event, as the engine
    # worker names it ("encode" / "stage1_denoise" / "tile" / "decode" and so
    # on). None when the backend has not reported one (mock milestones, queued
    # jobs) — consumers must treat unknown values as "no label".
    stage: str | None = None
    # Chain clip progress (ADDITIVE, same discipline as ``stage``): 1-based
    # index of the clip (stage-1 segment) the chain is currently denoising and
    # the total clip count. Set only by chain jobs on real backends (the worker
    # reports the segment position); ``clip`` retains its last value through
    # the later whole-timeline stages (stage-2 tiles / decode), so clip ==
    # clip_count reads as "all clips are through stage 1". None for single
    # generates, queued jobs and mock milestones.
    clip: int | None = None
    clip_count: int | None = None
    # V2V (ADDITIVE): ``is_v2v`` is True when the job is a chain continuation of
    # an uploaded source video (has a ``source_video`` spec) — the only jobs
    # POST /jobs/{id}/join accepts. ``joined`` reports whether a ``joined.mp4``
    # currently exists next to the job output (i.e. a join has been run and not
    # deleted); it is False unless the responder resolved the output dir.
    is_v2v: bool = False
    joined: bool = False
    # Alpha Gen (ADDITIVE): ``matte`` reports whether a ``matte.mkv`` (the
    # lossless grey matte written by POST /generate/alpha jobs) currently exists
    # next to the job output; it is False unless the responder resolved the
    # output dir.
    matte: bool = False
    # Alpha Gen exit (ADDITIVE): None unless ``matte.mkv`` exists (i.e. not an
    # Alpha Gen job, or the responder did not resolve the output dir).
    # Otherwise the exit outputs that exist now and their thresholds (see
    # AlphaOutputsInfo; ``{"rgba": null, "chroma": {}}`` before any was made).
    alpha: AlphaOutputsInfo | None = None
    created_at: str
    started_at: str | None
    completed_at: str | None
    error: str | None
    request: GenerateRequest
    result: JobResult | None
