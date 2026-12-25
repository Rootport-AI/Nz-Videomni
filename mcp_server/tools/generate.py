"""単発生成＋チェーン生成＋Alpha Gen ツール（``submit_generate`` / ``submit_chain`` /
``submit_alpha_gen``、3本）。

``api/models.py`` の ``GenerateRequest`` の表面をほぼそのまま公開するが、隠し
フィールド（``pipeline`` / ``guidance_scale`` / ``crf``）は出さない
（``Docs/MCP_SERVER_DESIGN.md`` §2 の D8）-- ``two_stage_hq`` はエンジンが使わない
モック（LTX 2.5 では 422）で、CFG は LTX の distilled パイプラインで 1.0 に縛られ、
MiniMax H3 には CFG そのものが無いため。``num_inference_steps`` と shift
（``shift_video`` / ``shift_audio``）は、ステップ数が固定の LTX には意味が無いが
MiniMax H3 では利用者の選ぶ値なので、``submit_generate`` と ``submit_chain`` の
両方で任意引数として公開する（既定 ``None`` は送らない＝ベースモデルの既定値。
LTX では 8 以外は 422。H3 の連結は、送らなければ H3 の既定の 20 ステップ・shift 12 / 3、
``pi_h3`` を選んだときは選択の値〔4steps と v15_4steps は 4・12・3、2steps と v15_2steps は
2・12・3〕で動く）。
API の連結の既定は 8 で、H3 は「送られたかどうか」で見分けるため、MCP は ``None`` の
ときキー自体を送らない（``Docs/MCP_SERVER_DESIGN.md`` §2 の D41）。
一方で Acceleration 機能の引数（``GenerateRequest`` の Acceleration の
区画）はすべて公開する（同書 §2 の D12・D22）--
``attention_backend``（既定は ``ATTENTION_BACKEND_DEFAULT``＝``"sage"``、``"sdpa"`` も
選べる）と
``block_swap_prefetch``（既定は ``BLOCK_SWAP_PREFETCH_DEFAULT``。先読み block swap
で、off にすると同期スワップになる。既定の向きは実機ゲートの全合格を条件に
オーナーが決めた。VERIFICATION_LOG §44）、``keep_resident``（既定は
``KEEP_RESIDENT_DEFAULT``。ジョブ間のCPU骨格キャッシュ。LTX 2.5 では常駐するの
がテキストエンコーダだけ、MiniMax H3 では DiT・映像の復号器・音声 VAE で、
同じ名前でも中身が違う。VERIFICATION_LOG §76・設計正本 MINIMAX_H3_DESIGN §4）、
``keep_resident_embeddings``（既定は ``KEEP_RESIDENT_EMBEDDINGS_DEFAULT``。
**LTX 2.5 専用**で、埋め込み処理器のジョブ間常駐。VERIFICATION_LOG §92。他の
項目と違い、LTX 2.5 以外（LTX 2.3・MiniMax H3）を選んでいるときに既定以外にすると
422になる向きである）、
``fused_gguf_dequant_kernel``（既定は ``FUSED_GGUF_DEQUANT_KERNEL_DEFAULT``。GGUF
逆量子化の Triton 1カーネル化。出力は純 PyTorch 実装とビット単位で一致する。
既定の向きは実機ゲートの全合格を条件にオーナーが決めた。VERIFICATION_LOG
§51）、``vae_mode``（既定 ``"default"``、``"prune_vaed"`` で枝刈り版デコーダ。
VERIFICATION_LOG §52。公開はオーナー裁定で、``Docs/PRUNAVAED_WORKORDER.md``
§0 の表・§6.3）を公開する。

ネストオブジェクトを取る機能も平たい引数で公開する: ``submit_chain`` の
撮り直し（``retake_*`` 6引数 → ``retake`` ネスト）と、``submit_generate`` の
画角拡張（``outpaint_*`` 7引数 → ``outpaint`` ネスト）。どちらも正本はAPI側
（``RetakeSpec`` / ``OutpaintSpec``）で、MCPは引数をネストへ詰め替えて送る
（``Docs/MCP_SERVER_DESIGN.md`` §2 の D19・D20、記録は VERIFICATION_LOG §86）。
画角拡張の送り方は系統で違い、有効なベースモデルの ``constraints.outpaint`` の
有無で切り替える（MiniMax H3 は ``outpaint.source_video_id``・LoRA 注入なし。
同 D35）。部分の描き直し（``inpaint_*`` 5引数 → ``inpaint`` ネスト）も同じく
``constraints.inpaint`` の有無で切り替える（MiniMax H3 は ``inpaint.source_video_id``・
LoRA 注入なし。LTX は ``reference_video_id``＋in-outpainting LoRA を ``loras`` の先頭に。
``/models`` を読めないときは LTX の形）。

``vram16_mode``（MiniMax H3 の VRAM 16GB mode）は ``submit_generate`` と
``submit_chain`` の任意引数で公開する（既定 ``None`` は送らない＝ベースモデルの
既定値。H3 では on。LTX では ``True`` が 422。``Docs/MCP_SERVER_DESIGN.md`` §2 の
D28。``submit_chain`` では引数の並びの後ろのほう）。

Dynamic Prompts（``dynamic_prompts_enabled``・``dynamic_prompts_link_seed``・
``dynamic_prompts_write_template``）は両ツールの引数の後ろのほうに置き、送る鍵は
操作パネルの ``webui/src/shell/dynamicPromptsSettings.ts`` の
``dynamicPromptsRequestFields`` と同じにする（無効なら何も送らない。有効なら
``dynamic_prompts_enabled`` と、サーバーの既定と違う残りの 2 つ）。

``submit_chain`` は、``GET /models`` の有効なベースモデルの ``constraints`` を読む
ことがある（``active_base_model_constraints``。読むのは ``latent_anchor`` を省略して
使える条件の手元の半分〔pi-H3 が off・クリップ 2 つ以上〕を満たすときと、最上位の
``source_audio_id`` があるときだけで、1 回）。読めないとき（例外の種類を問わない）は
「鍵なし」として扱い、LTX の連結がこの読み取りのせいで失敗することはない。
``constraints.chain.source_audio`` があれば（MiniMax H3）、最上位の
``source_audio_id`` を最上位では送らず、自分の音声（``clips[i].source_audio``）を
持たないクリップへ、同じ ID と各クリップの開始位置（``h3_client_math`` の
``clip_start_frames``。重なりは ``overlap_pixel_frames``、省略なら
``constraints.chain.overlap_frames``）で配る。
``source_video_context_frames`` は指定したときだけ送る（省略は系統の既定。LTX 73・
H3 22）。``overlap_pixel_frames``（H3 のクリップ間の重なり）も指定したときだけ送る
（省略は 22）。どちらも選べる値の検査はサーバーに任せる。

``pi_h3``（MiniMax H3 の高速化 pi-H3。``"off"`` / ``"4steps"`` / ``"2steps"`` /
``"v15_4steps"`` / ``"v15_2steps"``。``"4steps"``・``"2steps"`` は v1.0、``v15_*`` は v1.5）は
``submit_generate`` と ``submit_chain`` の引数で、``"off"`` 以外のときだけ
送る（``vae_mode`` と同じ規則）。ステップ数・shift との食い違いも、版が導入されているか
（``GET /status`` の ``pi_h3.available``）も送る前に検査せず、サーバーの 422 に任せる。
LTX では ``"off"`` 以外が 422（``Docs/MCP_SERVER_DESIGN.md`` §2 の D37・D47）。

``sol_vae``（MiniMax H3 の高速化 Sol-H3-VAE。真偽値）は ``pi_h3`` の後ろに置き、
``True`` のときだけ送る。``pi_h3`` との同時指定は送る前に検査せず、サーバーの 422 に
任せる。LTX では ``True`` が 422。

``keep_reference_latents``（MiniMax H3 の参照素材の符号化結果の保持。真偽値）は
``sol_vae`` の後ろに置き、``True`` のときだけ送る。LTX では ``True`` が 422。

``keep_text_conditioning``（テキストエンコーダーの条件付けの保持。真偽値）は
``spark_h3`` の前に置き、``True`` のときだけ送る。送る前の検査はしない。MiniMax H3・
LTX 2.3・LTX 2.5 で使える。

``spark_h3``（MiniMax H3 の高速化 Spark-H3。真偽値）と、その 2 つの数
``spark_h3_topk_ratio``・``spark_h3_full_steps`` は ``te_combined_read`` の前に置き、
``spark_h3`` が ``True`` のときだけ 3 つをまとめて送る（``False`` ならどれも送らない）。
範囲の検査はサーバーの 422 に任せる。LTX では ``True`` が 422。使えない環境・
ステップが足りない・短い動画では、サーバーが Spark-H3 なしで完走させ、
``spark_h3_used`` が ``"on->off"`` になる（``Docs/MCP_SERVER_DESIGN.md`` §2 の D44）。

``te_combined_read``（MiniMax H3 のテキストエンコーダーのまとめ読み。真偽値）は
``spark_h3_full_steps`` の後ろに置き、``True`` のときだけ送る。LTX では ``True`` が 422。

``latent_anchor``（MiniMax H3 の連結の色調補正 Latent anchor。``True`` / ``False`` /
``None``）と、その 6 つの値
``latent_anchor_strength``（0〜1、既定 1.0）・``latent_anchor_ramp_end_frame``・
``latent_anchor_start_frame``・``latent_anchor_end_frame``（3 つとも 1 始まりのフレーム番号。
既定 ``None`` は送らない＝クリップの長さで決まるサーバーの既定）・
``latent_anchor_cap_contrast_pct``（0〜100、既定 20）・``latent_anchor_cap_color_pct``
（0〜200、既定 100）は ``submit_chain`` だけにあり（単発には連結が無い）、
``te_combined_read`` の後ろに置く。送るときは入れ子の ``latent_anchor``（強さと 2 つの
上限は必ず、3 つのフレーム番号は ``None`` でないときだけ）。``True`` なら必ず送り、
``False`` ならどの鍵も送らない（D44 と同じ規則）。既定の ``None`` は操作パネルと同じく、
配信に ``constraints.chain.latent_anchor`` があり、``pi_h3`` が ``"off"`` で、クリップが
2 つ以上のときだけ送る（``webui/src/modes/chained/latentAnchor.ts``）。``/models`` を
確かめられずに送らなかったときは、戻り値の ``note`` にそう書く。
``True`` のときの範囲・使えない条件（pi-H3・クリップが 1 つ・撮り直しは 422
VALIDATION_ERROR）・LTX の 422 FEATURE_UNSUPPORTED は送る前に検査せず、サーバーに
任せる（D15・D22）。V2V（``source_video_id``）でも使え、そのときクリップ 1 の先頭の
引き継いだフレーム（入力動画の末尾）は基準に使わない（D48）。オンにすると出力が変わり、
細部が少し甘くなることや、内容（場面転換など）が変わることがある。

``submit_generate`` と ``submit_chain`` は ``embed_mp4_metadata``（既定は
``EMBED_MP4_METADATA_DEFAULT``。既定と
違うときだけ送る）を持ち、読み出しは ``outputs`` の ``get_mp4_info`` が担う
（同書 §2 の D24、記録は VERIFICATION_LOG §115）。

送信ボディは「Noneまたは空は送らない」を徹底する（``tests/test_mcp_tools_generate.py``
が、必須の引数だけを渡したときのボディと、引数ごとに足される鍵を固定する）。
ただし素材の ID は空文字でも送る（捨てると素材なしで生成されるため、サーバーに
断らせる。``Docs/MCP_SERVER_DESIGN.md`` §2 の D54）。
``crop_width`` / ``crop_height`` は両方指定 or 両方省略のみを許す（片側だけの
指定はサーバーへ投げる前にここで弾く）。NAG系フィールドは ``nag_enabled=False``
のとき丸ごと省略する（サーバーの ``negative_prompt`` 必須チェックは
``nag_enabled=True`` のときだけ働くため、無効時に既定値を送っても実害は無い
が、パネルの「素の生成」との差分を最小化する意味でも送らない）。
"""

from __future__ import annotations

import logging
import math
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

import h3_client_math
from api.models import (
    ATTENTION_BACKEND_DEFAULT,
    BLOCK_SWAP_PREFETCH_DEFAULT,
    DYNAMIC_PROMPTS_ENABLED_DEFAULT,
    DYNAMIC_PROMPTS_LINK_SEED_DEFAULT,
    DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT,
    EMBED_MP4_METADATA_DEFAULT,
    FUSED_GGUF_DEQUANT_KERNEL_DEFAULT,
    KEEP_RESIDENT_DEFAULT,
    KEEP_RESIDENT_EMBEDDINGS_DEFAULT,
)
# LTX の Outpainting と Inpainting の固定の LoRA・なじませの既定・stage 2 の追従・
# 素材（末尾）の錨の長さ。正本は操作パネルの値。
from ltx_client_math import (
    DEFAULT_BLEND_DILATION_STAGE1 as _OUTPAINT_BLEND_DILATION_STAGE1_DEFAULT,
    END_SOURCE_CONTEXT_FRAMES,
    OUTPAINT_LORA_NAME as _OUTPAINT_LORA_NAME,
    OUTPAINT_LORA_STRENGTH as _OUTPAINT_LORA_STRENGTH,
    outpaint_stage2_from_stage1 as _outpaint_stage2_from_stage1,
)
from mcp_server.client import get_client
from mcp_server.params import ChainClipArg, ConditioningImageArg, LoraArg, ReferenceArg

_SUBMIT_TIMEOUT = 30.0
_CHAIN_SUBMIT_TIMEOUT = 30.0
_ALPHA_SUBMIT_TIMEOUT = 30.0

logger = logging.getLogger(__name__)

# 撮り直し（Retake）の補助引数の既定値。head_px / tail_px / audio_strength は
# 既定を持たず（None＝送らない）、系統ごとの既定（LTX 25/24・H3 22）はサーバーが
# 決める。regenerate_audio だけ ``RetakeSpec`` と同じ True を毎回送る
# （H3 は true を断らない）。
_RETAKE_REGENERATE_AUDIO_DEFAULT = True

# 素材（末尾）の固定強度の既定値（``EndSourceSpec`` と同じ）。
_END_SOURCE_STRENGTH_DEFAULT = 1.0


async def active_base_model_constraints(client: Any) -> dict[str, Any] | None:
    """有効なベースモデルの ``constraints``（``GET /models``）。読めなければ ``None``。

    ``base_models[]`` のうち ``active`` のものの ``constraints`` を返す。系統名を
    直書きせず、操作パネルと同じく鍵の有無で分けるための読み取り口で、
    ``submit_generate``（D35）・``submit_chain``・``plan_a2v_batch``（``tools/batch.py``）
    が使う。

    読めない（エラー応答・接続不能・ほかの例外・``base_models`` が無い・有効な
    ベースモデルが無い・``constraints`` が辞書でない）ときは ``None`` を返し、理由を
    ログに1行残す。呼び出し側は ``None`` を「鍵なし」として扱う（この読み取りのせいで
    ツールが失敗しないよう、例外の種類を問わない）。
    """
    try:
        listing = await client.get_json("/models")
    except Exception as exc:  # noqa: BLE001 -- unreadable means "no key", never a failed tool
        logger.warning("GET /models を読めないため、constraints の鍵なしとして扱う: %s", exc)
        return None
    base_models = listing.get("base_models") if isinstance(listing, dict) else None
    if not isinstance(base_models, list):
        logger.warning("GET /models に base_models が無いため、constraints の鍵なしとして扱う")
        return None
    for base_model in base_models:
        if isinstance(base_model, dict) and base_model.get("active") is True:
            constraints = base_model.get("constraints")
            if isinstance(constraints, dict):
                return constraints
            logger.warning("GET /models の有効なベースモデルに constraints が無いため、鍵なしとして扱う")
            return None
    logger.warning("GET /models に有効なベースモデルが無いため、constraints の鍵なしとして扱う")
    return None


async def _active_base_model_constraints_has(client: Any, key: str) -> bool:
    """有効なベースモデルが ``constraints.<key>`` を配信しているか（D35）。

    ``key="outpaint"`` なら、鍵があれば MiniMax H3 の Outpainting の形
    （``outpaint.source_video_id``）、無ければ LTX の形（``reference_video_id``
    ＋in-outpainting LoRA。D20）で送る。``key="inpaint"`` も同じく、鍵があれば
    MiniMax H3 の Inpainting の形（``inpaint.source_video_id``）、無ければ LTX の形
    （``reference_video_id``＋in-outpainting LoRA）で送る。

    ``/models`` を読めない（:func:`active_base_model_constraints` が ``None``）ときは
    「鍵なし」に倒す。どちらも LTX の形で送り、H3 ならサーバーが ``reference_video_id``
    を 422 で断るので、黙って別の結果になることはない。
    """
    constraints = await active_base_model_constraints(client)
    return constraints is not None and constraints.get(key) is not None


def _dynamic_prompts_fields(enabled: bool, link_seed: bool, write_template: bool) -> dict[str, Any]:
    """Dynamic Prompts の鍵（操作パネルの ``dynamicPromptsRequestFields`` と同じ）。

    無効なら空（本文はこの 3 引数が無かったときとバイト単位で同じ）。有効なら
    ``dynamic_prompts_enabled: true`` と、サーバーの既定と違う残りの 2 つだけ。
    """
    if not enabled:
        return {}
    fields: dict[str, Any] = {"dynamic_prompts_enabled": True}
    if link_seed != DYNAMIC_PROMPTS_LINK_SEED_DEFAULT:
        fields["dynamic_prompts_link_seed"] = link_seed
    if write_template != DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT:
        fields["dynamic_prompts_write_template"] = write_template
    return fields


def _snap_frame_rate(value: float) -> float:
    """フレームレートを整数へ丸める（サーバーが受理する範囲内のときだけ）。

    ``1.0 <= value <= 60.0`` かつ有限のときだけ ``floor(value + 0.5)`` で丸めて
    ``float`` で返し、それ以外（範囲外・NaN・±inf）は**素通し**する。

    **なぜ整数か（VERIFICATION_LOG §91）.** 非整数fpsが生成リクエストに乗ると、
    ①チェーン生成のstage-2音声タイル再組立検算が丸め誤差で落ち、ごく普通の
    クリップ構成が422になる（29.97 の ``[257, 257]`` が代表例。24や30
    なら通る）、②mp4書き出しでfpsが整数へ切り捨てられ、長尺ほど音声が
    ずれていく。サーバー側の恒久修正は凍結領域に広く及ぶため、
    **クライアントの全入口で整数へスナップして**両方の再現経路を塞ぐ。

    **なぜ範囲外を素通しするか.** 範囲の正本はサーバーの
    ``Field(ge=1.0, le=60.0)``（``api/models.py``）であり、範囲外は422で
    弾かれるべき入力である。ここで黙って既定値などに差し替えると、
    利用者が誤った引数を渡したことに気づけないままGPUジョブが走ってしまう。
    整数化はUI方針だが、範囲はAPIの制約——という役割の違いをそのまま
    実装に写している。

    **なぜ ``round()`` を使わないか.** Pythonの ``round()`` は偶数丸め
    （banker's rounding）なので ``round(0.5) == 0`` / ``round(2.5) == 2`` と
    なり、JavaScriptの ``Math.round``（常に0.5切り上げ）と食い違う。
    ``math.floor(value + 0.5)`` なら ``Math.round`` と同じ結果になる。

    **3実装の関係（写経パリティテストを書く前に読むこと）.** 丸め規則
    ``floor(x + 0.5)`` 相当は3つの実装で共通である:
    ``webui/src/modes/single/paramUtils.ts`` の ``snapFrameRate``（操作パネル）、
    本関数（MCP）、``gradio_ui/handlers.py`` の ``_snap_frame_rate``（Gradio）。
    ただし**範囲外の扱いは正反対**で、webuiは[1, 60]へクランプするのに対し、
    MCPとGradioは素通ししてサーバーの422へ委譲する。「3つとも同じ関数」と
    思い込んだパリティテストを書くと必ず落ちるので注意。
    """
    if not math.isfinite(value) or value < 1.0 or value > 60.0:
        return value
    return float(math.floor(value + 0.5))


async def submit_generate(
    prompt: str,
    negative_prompt: str = "",
    nag_enabled: bool = False,
    nag_scale: float = 11.0,
    nag_tau: float = 2.5,
    nag_alpha: float = 0.25,
    width: int = 512,
    height: int = 320,
    crop_width: int | None = None,
    crop_height: int | None = None,
    num_frames: int = 49,
    frame_rate: float = 24.0,
    seed: int = -1,
    conditioning_images: list[ConditioningImageArg] | None = None,
    loras: list[LoraArg] | None = None,
    reference_video_id: str | None = None,
    conditioning_attention_strength: float | None = None,
    reference_video_strength: float | None = None,
    neg_method: str = "nag",
    vsf_scale: float = 1.5,
    attention_backend: str = ATTENTION_BACKEND_DEFAULT,
    block_swap_prefetch: bool = BLOCK_SWAP_PREFETCH_DEFAULT,
    keep_resident: bool = KEEP_RESIDENT_DEFAULT,
    keep_resident_embeddings: bool = KEEP_RESIDENT_EMBEDDINGS_DEFAULT,
    fused_gguf_dequant_kernel: bool = FUSED_GGUF_DEQUANT_KERNEL_DEFAULT,
    vae_mode: Literal["default", "prune_vaed"] = "default",
    outpaint_pad_left: int = 0,
    outpaint_pad_right: int = 0,
    outpaint_pad_top: int = 0,
    outpaint_pad_bottom: int = 0,
    outpaint_blend_dilation_stage1: int | None = None,
    outpaint_freeze_source_audio: bool | None = None,
    outpaint_audio_strength: float | None = None,
    inpaint_mask_video_id: str | None = None,
    inpaint_audio_strength: float | None = None,
    inpaint_blend_dilation_stage1: int | None = None,
    inpaint_window_start_sec: float | None = None,
    embed_mp4_metadata: bool = EMBED_MP4_METADATA_DEFAULT,
    num_inference_steps: int | None = None,
    shift_video: float | None = None,
    shift_audio: float | None = None,
    vram16_mode: bool | None = None,
    source_audio_id: str | None = None,
    source_audio_strength: float | None = None,
    pi_h3: Literal["off", "4steps", "2steps", "v15_4steps", "v15_2steps"] = "off",
    sol_vae: bool = False,
    keep_reference_latents: bool = False,
    references: list[ReferenceArg] | None = None,
    keep_text_conditioning: bool = False,
    spark_h3: bool = False,
    spark_h3_topk_ratio: float = 0.2,
    spark_h3_full_steps: int = 2,
    te_combined_read: bool = False,
    dynamic_prompts_enabled: bool = DYNAMIC_PROMPTS_ENABLED_DEFAULT,
    dynamic_prompts_link_seed: bool = DYNAMIC_PROMPTS_LINK_SEED_DEFAULT,
    dynamic_prompts_write_template: bool = DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT,
    inpaint_blend_dilation_stage2: int | None = None,
) -> dict[str, Any]:
    """1本の動画生成ジョブを登録します（POST /generate、単発のT2V/I2V）。

    現在選択中のベースモデル（LTX 2.3 / LTX 2.5 など）が対応していない機能を
    使うと 422 FEATURE_UNSUPPORTED になるか、無視されます（例: MiniMax H3 の
    ``fused_gguf_dequant_kernel``）。どの機能が使えないかは
    ``list_models`` の ``base_models[].unsupported_features`` を見てください。
    LTX 2.5 では、このツールで使えないのは ``vae_mode``
    （既定値以外にした場合）と、MiniMax H3 専用の ``vram16_mode=True``・
    ``source_audio_id``・``pi_h3``（``"off"`` 以外）・``sol_vae=True``・
    ``spark_h3=True``・``keep_reference_latents=True``・``te_combined_read=True``・``references``（1件以上）だけです。**``nag_enabled``（ネガティブプロンプト。
    NAG と VSF）は LTX 2.5 でも使えます**（``negative_prompt``
    / ``nag_scale`` / ``nag_tau`` / ``nag_alpha`` / ``neg_method`` /
    ``vsf_scale`` も効きます）。**ただし ``nag_alpha=0`` に
    しても「NAG なし」とビット単位で同じ絵にはなりません**（負のプロンプトを
    1件足すぶん内部のバッチが増え、行列積のカーネル選択が変わりうるため）。
    **無効化したいときは ``nag_enabled`` を ``False`` にしてください。**
    ``loras``（スタイルLoRA・制御系IC-LoRA）と
    ``reference_video_id``、``conditioning_attention_strength`` /
    ``reference_video_strength`` は LTX 2.5 でも使えます。
    MiniMax H3 でも ``loras``（スタイル LoRA・Turbo LoRA）は使えます
    （各要素の ``audio_strength`` も効きます）。H3 では
    ``reference_video_id`` は 422 FEATURE_UNSUPPORTED です。
    ``keep_resident`` も LTX 2.5 で使えます（既定off。
    2.5 が常駐させるのはテキストエンコーダの重み1つだけで約7.7GiBです）。
    ``keep_resident_embeddings``（埋め込み処理器のジョブ間常駐）は
    **LTX 2.5 専用**です（既定off）。**これは他の引数と向きが逆で、LTX 2.5 以外
    （LTX 2.3・MiniMax H3）を選んでいるときに true を送ると 422 FEATURE_UNSUPPORTED
    になります**——「LTX 2.5 で使えない機能」ではなく「LTX 2.3 と MiniMax H3 で
    使えない機能」です。
    ``attention_backend``（SageAttention）も LTX 2.5 で
    使えます（既定 ``"sage"``）。**これだけは他の高速化と違い、
    ``"sage"`` と ``"sdpa"`` では同じシードでも生成結果の細部が違います**。
    速さは動画の大きさに強く依存し、1280x768 の連結生成で約1.10倍、
    512x320 級では効かないか、かえって遅くなることがあります（LTX 2.5 の
    実測。記録は ``Docs/VERIFICATION_LOG.md`` §77）。
    SageAttention を使えない環境では 422 にはならず自動的に ``"sdpa"``
    へ降格して完走し、``metadata.json`` の ``attention_used`` が
    ``"sage->sdpa"`` になります（降格の規律は LTX 2.3 と同じです）。
    ``submit_chain``（連結生成）も LTX 2.5 で使えます（使えない引数は
    ``submit_chain`` の説明を見てください）。

    同時に実行できるジョブは1本だけです。既にジョブが
    進行中の場合は 409 JOB_BUSY のエラーになります -- 先に ``job_status`` /
    ``wait_for_job`` で完了を確認してください。
    モデルの読み込み中は 409 PIPELINE_LOADING になります（読み込みが
    終わってから呼び直してください）。このツール自体はジョブを
    「登録」するだけで完了を待ちません。結果は返ってきた ``job_id`` を
    ``wait_for_job`` に渡して確認してください。

    サイズ・尺の制約（**ベースモデルごとに違います**。正本は ``list_models`` の
    ``base_models[].constraints``）:
      * ``width`` / ``height`` は ``constraints.dimension_multiple`` の倍数。
        LTX 2.3 / LTX 2.5 は64の倍数（two-stage distilledパイプラインの制約）、
        MiniMax H3 は32の倍数です。``reference_video_id`` を使う場合は128の
        倍数が必要（制御系IC-LoRAは参照動画を半分解像度で消費するため。LTX のみ）。
      * 最終的な表示サイズを倍数以外にしたい場合は ``crop_width`` /
        ``crop_height`` を使ってください（生成後にクロップされます）。両方
        セットするか、両方省略するかのどちらかにしてください。
      * ``num_frames`` は ``constraints.num_frames`` の格子
        （``step``×n＋``offset``、``min``〜``max``）に従います。LTX は 8n+1
        （9, 17, 25, ... 481）、MiniMax H3 は 17n+5 かつ 22 以上
        （22, 39, 56, ...）です。
      * ``frame_rate`` は ``constraints.frame_rate`` の ``min``〜``max``。LTX は
        1〜60、MiniMax H3 は 24 固定です。
      * **``num_frames`` の既定 49 は LTX の値です。MiniMax H3 で省略すると
        17n+5 に合わず 422 VALIDATION_ERROR になる**ので、H3 では必ず指定して
        ください。

    ステップ数と shift（``constraints.sampling`` があるベースモデル＝MiniMax H3）:
      * ``num_inference_steps`` / ``shift_video`` / ``shift_audio`` は省略
        （``None``）すると送らず、ベースモデルの既定値になります（H3 は
        20 / 12 / 3。範囲は ``constraints.sampling`` の各 ``min``〜``max``）。
        ``pi_h3`` を ``"off"`` 以外にしたときは、選択の値（4steps と v15_4steps は
        4 / 12 / 3、2steps と v15_2steps は 2 / 12 / 3）になります（下の ``pi_h3`` の項）。
      * LTX（``sampling`` が null）ではステップ数は distilled の 8 に固定で、
        8 以外を送ると 422 になります。shift は LTX には無い概念で、送っても
        無視されます。

    単発の A2V（音声から映像。**MiniMax H3 専用**）:
      * ``source_audio_id``（``upload_audio`` で取得した音声のID）を指定すると、
        その音声に口の動きなどが合う映像を生成します。LTX 2.3 / LTX 2.5 では
        422 FEATURE_UNSUPPORTED です（``unsupported_features`` に
        ``source_audio``）。LTX で A2V をしたいときは ``submit_chain`` の
        ``source_audio_id`` を使ってください。
      * ``source_audio_strength``（0〜1、``source_audio_id`` とセット）は音声を
        どれだけ固定するかです。省略すると送らず、サーバー側の既定 0.5 になります。**1.0 は音声を
        固定し、出力には元の音声波形をそのまま付けます。1.0 未満ではモデルが
        音声を解釈し直し、出力の音声はモデルが作ったものになります。**
      * 動画の長さが優先で、音声は動画の長さに切られます（足されません）。
        短すぎる音声は 422 SOURCE_AUDIO_TOO_SHORT、全サンプルが 0 の無音の
        音声トラックは 422 SOURCE_AUDIO_SILENT です。
      * ``source_audio_strength`` だけを指定するとエラーです（HTTP を呼ぶ前に
        弾きます）。

    参照素材からの生成（Ref2VA。**MiniMax H3 専用**）:
      * ``references`` に参照の画像・動画・音声を1件ずつ書きます
        （``{kind, id, slot, max_sec}``）。``id`` は種類ごとのアップロードの
        ID です（``kind="picture"`` は ``upload_image`` の ``image_id``、
        ``"video"`` は ``upload_video`` の ``video_id``、``"audio"`` は
        ``upload_audio`` の ``audio_id``）。
      * ``slot`` は**種類ごとの番号で、1 から**です。プロンプトには、その素材を
        指す札を同じ番号で書きます（画像は ``<Picture n>``、動画は
        ``<Video n>``、音声は ``<Audio n>``。``n`` は ``slot``）。
      * 本数の上限と ``slot`` の範囲はサーバーが検査し、違反は 422
        VALIDATION_ERROR です。上限の数は ``list_models`` の
        ``base_models[].constraints.reference`` で分かります。
      * ``max_sec`` は動画と音声で、先頭から使う秒数です（0 より大きい有限の
        値。0 以下は 422）。省略なら 1 本 15 秒までです。合計の秒数はサーバーが
        検査しません。画像に付けると 422 です。
      * 参照を効かせるには、Ref2VA の重み（または重みの種別が判定されない
        Hybrid）を読み込む必要があります。読み込んでいる transformer の種別は
        ``list_models`` の ``base_models[].transformer_role``（``"ref2va"`` /
        ``"fl2va"`` / null）で確かめます。切り替えは ``load_pipeline`` の
        ``models={"transformer": "<名前>"}``（名前は ``list_models`` の
        ``categories.transformer.entries``）です。FL2VA の重みのままでも 422
        にはなりません。
      * **4 ステップの Turbo では参照がほとんど効きません**。推奨は Turbo なしの
        20〜25 ステップ（既定の 20 / 12 / 3 のまま）です。
        **参照動画を使うときは、``vram16_mode`` を省略して on のままにして
        ください**（off にすると参照の行が増えて約 10 万行を超えたときに
        不正なメモリアクセスになる既知の限界があります）。
      * LTX 2.3 / LTX 2.5 では 422 FEATURE_UNSUPPORTED です。存在しない ``id``
        は 404 REFERENCE_NOT_FOUND、音声の参照で音声の流れが読めないときは 422
        REFERENCE_AUDIO_NO_STREAM、全サンプルが 0 の無音のときは 422
        REFERENCE_AUDIO_SILENT です。
      * 連結（``submit_chain``）では、各クリップの ``references`` に同じ形で書きます。

    IC-LoRA:
      * ``conditioning_images`` を1件以上指定するとI2V（画像条件付け）に
        なります。空ならT2V。
      * ``loras`` で指定するアダプタ名は ``list_loras`` で確認してください
        （一覧は選択中のベースモデルの系統ごとです）。
        参照動画が必須な制御系（control）アダプタを使う場合は
        ``reference_video_id`` も指定してください（``loras`` の中の位置は
        問いません。スタイル系/character系アダプタは参照動画不要）。

    画角拡張（outpainting、元動画の外側を描き足して画角を広げる）:
      * ``outpaint_pad_*``（左右上下のパディング、単位px）を1つ以上0より大きく
        すると画角拡張になります。4辺すべて0なら通常の生成です。
      * **``width`` / ``height`` は「拡張後の最終キャンバス」であり、パディング
        はその内側から切り出されます。** 元動画の解像度と一致しなければならない
        のは「残す領域」＝ ``width - outpaint_pad_left - outpaint_pad_right``
        × ``height - outpaint_pad_top - outpaint_pad_bottom`` のほうです
        （サーバーがffprobeで実測して照合し、食い違えば422で拒否します）。
        元動画がリサイズされることはありません。
      * 元動画（``upload_video`` で取得したID）は、どちらの系統でも
        ``reference_video_id`` に渡します（**必須**）。``conditioning_images`` と
        ``crop_width`` / ``crop_height`` とは排他です。
      * **系統によって送り方が違い、このツールが選択中のベースモデルに合わせて
        自動で切り替えます**（``list_models`` の有効なベースモデルの
        ``constraints.outpaint`` があれば MiniMax H3 の形、無ければ LTX の形）。
      * **LTX 2.3 / LTX 2.5**: 満たすべき幾何条件は4つです。(1) ``width`` /
        ``height`` は**128の倍数**（参照動画を使うため64ではなく128）。(2) 残す
        領域が元動画の解像度と完全一致。(3) 残す領域は**縦横とも256px以上**
        （なじみ処理がキャンバス長辺の約1/10まで内側に及ぶため）。(4) 元動画の
        フレーム数が ``num_frames`` 以上。
        **画角拡張には ``in-outpainting`` という制御系LoRAが必要で、このツールが
        自動で ``loras`` へ追加します**（``{"name": "in-outpainting",
        "strength": 1.0}``。あなたが ``loras`` に同名のものを既に入れていれば
        何もしません）。**``in-outpainting`` が導入されていない環境ではLoRAの
        解決に失敗して404になります**——事前に ``list_loras`` で存在を確認して
        ください。音声は ``outpaint_freeze_source_audio`` で決めます
        （``outpaint_audio_strength`` は 422 になります）。
      * **MiniMax H3**: ``width`` / ``height`` は**32の倍数**、``num_frames`` は
        17n+5（22以上）、``frame_rate`` は24です（残す領域の一致・縦横256px以上・
        フレーム数の条件は LTX と同じ。正本は ``list_models`` の
        ``constraints``）。元動画の縦横は偶数であること（奇数は422）。
        **LoRA は不要で、このツールは何も注入しません**（Turbo などの LoRA は
        いつもどおり ``loras`` で指定できます）。ステップ数と shift は
        ``num_inference_steps`` / ``shift_*`` で指定できます（``pi_h3`` が
        ``"off"`` 以外のときは指定せず、選択の値で動きます）。音声は
        ``outpaint_audio_strength``（0〜1、省略でサーバーの既定 0.5）で決めます。
        **``outpaint_freeze_source_audio`` は送らないでください**（指定すると
        送られ、H3 では 422 になります）。音声トラックの無い元動画では
        ``outpaint_audio_strength=0`` を明示してください（省略すると既定の 0.5
        になり、422 ``OUTPAINT_VIDEO_NO_AUDIO`` になります）。
      * **アップロード前に、ローカルで ffprobe 等により元動画の解像度と
        フレーム数を確認し、キャンバス（LTX は128の倍数、H3 は32の倍数）を逆算
        してください。``upload_video`` の応答は解像度を返しません**
        （``max_frames`` を渡せばフレーム数と ``fps`` だけは返ります）。
      * ``outpaint_blend_dilation_stage1`` は継ぎ目のなじみ幅（マスクぼかし）の
        段数です。実寸のピクセル幅は ``段数 × キャンバス長辺 ÷ 64`` です。
        LTX では1920px幅・既定5段なら約150pxで、stage 2 の段数は公式ワーク
        フローと同じ5:2の比で**自動追従**するので、指定するのはstage 1だけです。
        LTX では省略または5なら ``blend_dilation_stage1`` / ``_stage2`` の両キー
        とも送りません（このフィールドを知らない古いサーバーでも通るように
        するため）。H3 では指定したときだけ stage 1 を送り（省略はサーバーの
        既定）、stage 2 は送りません（H3 には段が1つしかないため）。既定と範囲の
        正本は ``list_models`` の ``constraints.outpaint.blend_dilation_stage1``
        です。
      * ネガティブプロンプトの引数（``nag_enabled`` ほか）と併用できます。
      * プロンプトは LTX 2.3 / LTX 2.5・MiniMax H3 のどちらでも必須です（空文字列不可。
        MiniMax H3 では空白のみも 422）。

    部分の描き直し（inpainting、マスクの白い所だけを描き直し、外は元動画に戻す）:
      * 元動画（``upload_video`` で取得したID）を ``reference_video_id`` に、
        白黒のマスク動画（``upload_video`` で取得したID。白＝描き直す所）を
        ``inpaint_mask_video_id`` に渡します（**両方必須**）。マスクは元動画と
        同じ縦横です。
      * ``inpaint_window_start_sec`` は元動画のどこから窓を切り出すか（秒。
        省略で 0.0＝先頭）。窓の長さは ``num_frames`` で決まります。
      * **系統によって送り方が違い、このツールが選択中のベースモデルに合わせて
        自動で切り替えます**（``list_models`` の有効なベースモデルの
        ``constraints.inpaint`` があれば MiniMax H3 の形、無ければ LTX の形）。
      * **LTX 2.3 / LTX 2.5**: **``width`` / ``height`` は元動画の実寸を128の
        倍数に切り上げた値**です（例: 1280x720 → 1280x768）。元動画の縦横は
        256px以上、``num_frames`` は 8n+1 です。**マスクはちょうど ``num_frames``
        枚**が要り、1 枚目が窓の 1 枚目に当たります（``upload_video`` に
        ``max_frames=num_frames`` を渡すと、先頭 ``num_frames`` 枚に切り詰めて
        保存できます）。**このツールが ``in-outpainting`` を ``loras`` の先頭へ
        自動で追加します**（同名のものが既にあれば何もしません。この 2 点は
        画角拡張と同じです。導入されていない環境では404です）。制御系の
        アダプタはこの1本だけにしてください。
        ``inpaint_blend_dilation_stage1`` / ``_stage2`` は2つの段の
        なじませ段数で、指定したものだけ送ります（省略はサーバーの既定 5 / 2）。
        ``inpaint_audio_strength`` は指定すると送られ、422 になります。
      * **MiniMax H3**: このツールが ``reference_video_id`` を
        ``inpaint.source_video_id`` へ移して送ります（H3 は
        ``reference_video_id`` の欄を断るため）。**``width`` / ``height`` は
        元動画の実寸を32の倍数に切り上げた値**です（例: 1280x720 → 1280x736）。
        サーバーは内部で32の倍数まで広げて生成し、出力を元の寸法に切り戻します。
        元動画の縦横は偶数・256px以上、``num_frames`` は 17n+5（22以上）、
        ``frame_rate`` は24です。マスクは24fps 換算で ``num_frames`` 枚以上が
        必要です（先頭から使います）。``inpaint_audio_strength`` は元動画の音声を
        どれだけ残すか（0〜1、省略でサーバーの既定 0.5）。音声トラックの無い
        元動画では 0 を明示してください（省略すると 422
        ``INPAINT_VIDEO_NO_AUDIO`` になります）。
        ``inpaint_blend_dilation_stage1`` はマスクの縁から外へ元の画素に
        なじませる段数（省略でサーバーの既定。既定と範囲の正本は
        ``list_models`` の ``constraints.inpaint.blend_dilation_stage1``）。
        ``inpaint_blend_dilation_stage2`` は使われません（H3 には段が1つしか
        ないため）。
      * どちらの系統でも、キャンバスが切り上げた値と一致しなければ 422
        ``INPAINT_SOURCE_MISMATCH`` です（詳細に期待値が載ります）。
      * 画角拡張（``outpaint_pad_*``）と同時には使えません（送る前にエラー）。
      * ネガティブプロンプトの引数（``nag_enabled`` ほか）と併用できます。
      * プロンプト: LTX 2.3 / LTX 2.5 の Inpainting は ``prompt=""``（空文字列）を
        許可します。MiniMax H3 では空文字列・空白のみ不可（422）です。

    Args:
        prompt: 生成プロンプト（必須引数。LTX 2.3 / LTX 2.5 の Inpainting のみ
            ``""`` 可。Outpainting・通常生成および MiniMax H3 全機能では空不可、
            MiniMax H3 では空白のみも 422）。
        negative_prompt: ネガティブプロンプト。``nag_enabled=True`` のときだけ
            効く（そのときは空文字列不可）。
        nag_enabled: NAG（Normalized Attention Guidance、CFGを使わないネガ
            ティブプロンプト手法）を有効にするか。
        nag_scale, nag_tau, nag_alpha: NAGのパラメータ（``nag_enabled=True``
            のときのみ意味を持つ）。
        neg_method: 非CFGネガティブプロンプトの方式（``"nag"`` または
            ``"vsf"``、``nag_enabled=True`` のときのみ意味を持つ）。VSF
            （Value Sign Flip, arXiv:2508.10931）は正負のコンテキストを連結
            し1回のattentionで処理する方式で、NAGより排除力が強い一方、正
            プロンプトへの忠実度はNAGが上（性格が異なるため選択式）。
            MiniMax H3 では ``"vsf"`` が必須（既定の ``"nag"`` は 422 FEATURE_UNSUPPORTED）。
        vsf_scale: VSFの負側V（value）への乗算係数α（既定1.5、0〜10、
            ``neg_method="vsf"`` のときのみ意味を持つ。0でも無効化にはなら
            ない）。
        width, height: 生成解像度（ベースモデルの
            ``constraints.dimension_multiple`` の倍数に従う。LTX は 64、
            MiniMax H3 は 32。参照動画使用時は128の倍数）。
        crop_width, crop_height: 最終出力のクロップサイズ（両方指定 or 両方
            省略）。
        num_frames: フレーム数（ベースモデルの ``constraints`` に従う。LTX は
            8n+1、MiniMax H3 は 17n+5 かつ 22 以上。
            既定 49 は LTX の値で、H3 で省略すると 422 になる）。
        frame_rate: フレームレート。1〜60の範囲内なら**整数へ四捨五入して**
            送る（29.97→30、23.976→24。非整数のfpsを避ける理由の記録は
            ``Docs/VERIFICATION_LOG.md`` §91）。範囲外の値は丸めずそのまま
            送るのでサーバーが422で弾く。
        seed: 乱数シード（-1でランダム）。
        conditioning_images: I2V用のキーフレーム画像（最大10件＝``config.py``
            の ``MAX_CONDITIONING_IMAGES``、``upload_image`` で得た ``image_id``
            を使う）。``frame_idx`` はベースモデルの規則に寄せられる（LTX は
            0 と 8n+1、MiniMax H3 は 0〜``num_frames``−1 の任意のフレーム）。
            ``strength`` は省略でベースモデルの既定（LTX は 0.8）。MiniMax H3
            には強度が無く、指定すると 422 FEATURE_UNSUPPORTED。
        loras: 適用するIC-LoRAアダプタのリスト。各要素の ``audio_strength``
            は映像軸（``strength``。0〜2）とは独立した音声軸の適用強度（省略可、
            0〜2）。省略時は音声側も ``strength`` に追従する。0は
            音声側の重みを一切適用しない（style LoRAが生成音声を壊す事例
            への対処）。``strength`` の0は映像側の重みを一切適用しない。
        reference_video_id: 制御系IC-LoRA用の参照動画ID（``upload_video`` で
            取得）。画角拡張と部分の描き直しでは元動画のID。
        conditioning_attention_strength: 制御系IC-LoRAの追従の強さ（0〜1、
            ``loras`` 指定時のみ）。
        reference_video_strength: 参照動画の条件付け強度（0〜1、``loras``
            指定時のみ）。
        attention_backend: attentionの実装（``"sage"``（既定）または
            ``"sdpa"``）。``"sage"`` はサーバーで SageAttention を使える
            場合のみ有効で、使えないときはサーバーが自動的に ``"sdpa"`` へ降格
            して完走します。**同一シードでも ``"sage"`` と ``"sdpa"`` では生成結果の
            細部が違います**（数値精度が異なるため）。利用可否は
            ``backend_status`` の ``acceleration.sage_available`` で確認で
            きます。実際に使われた方式はジョブ完了後のメタデータの
            ``attention_used`` に記録されます。
        block_swap_prefetch: block swap（VRAM節約のためtransformerのブロックを
            CPUとGPUのあいだで出し入れする仕組み）の転送を、計算の裏に先読み
            で隠します（既定on＝``api/models.py`` の ``BLOCK_SWAP_PREFETCH_DEFAULT``。
            offにすると同期スワップになります）。
            **``attention_backend`` と違い、生成結果は変わりません**（転送
            方式だけが変わるので、同一シードならビット単位で同一になります）。
            block swapが無効な設定では黙って無効になります。利用可否は
            ``backend_status`` の ``acceleration.block_swap_prefetch_available``
            で確認できます。実際に効いたかはジョブ完了後のメタデータの
            ``block_swap_prefetch_used`` に記録されます。
        keep_resident: モデルのCPU側「骨格」をジョブ間で常駐させ、2回目以降の
            生成の前処理を大幅に短縮します（実測 約70秒→約10秒）。**既定off**
            （``KEEP_RESIDENT_DEFAULT``。``block_swap_prefetch`` とは既定の向きが
            逆）。**メインメモリを約20GB常駐で使うため、64GB以上を推奨**します
            （実測の記録は ``Docs/VERIFICATION_LOG.md`` §48）。
            ``attention_backend`` と違い**生成結果は変わりません**（同一シードで
            ビット単位で同一）。offに戻すとキャッシュを解放し、再度onにすると
            作り直しで50〜70秒を1回だけ払い直します。
            ``dit_cpu_load=0`` または ``block_swap_prefetch=false``
            との併用では自動的にoffへ降格します（メインメモリ二重化の回避）。
            実際に効いたかはジョブ完了後のメタデータの ``keep_resident_used``
            （``"off"`` / ``"on"`` / ``"on->off"``）に記録されます。
            **上の数値と併用制限はすべて LTX 2.3 のものです。** LTX 2.5 でも
            使えますが、**契約が同じだけで中身は別物**で、
            常駐するのは Gemma 4 テキストエンコーダの重み1つだけ（実測
            7.68GiB）です。2本目以降の生成が 27.6秒→20.5秒（約25%短縮）に
            なり（記録は同 §76）、LTX 2.5 側には併用の制限も自動降格も無いため、
            エコーは ``"on"`` / ``"off"`` の2値しか出ません。
            MiniMax H3 でも使え、常駐するのは DiT・映像の復号器・音声 VAE
            （すべて CPU 上。GPU には残しません）です。併用の制限も自動降格も
            無く、エコーは ``"on"`` / ``"off"`` の2値です（実測は
            ``Docs/VERIFICATION_LOG.md`` §166）。
        keep_resident_embeddings: **LTX 2.5 専用**。2.5 の埋め込み処理器
            （プロンプトを読み取ったあとの内部表現を整える部品）のCPU側の
            重み1本をジョブ間で常駐させ、毎ジョブのGGUF読み直しを省きます
            （**既定off**＝``KEEP_RESIDENT_EMBEDDINGS_DEFAULT``）。``keep_resident``
            と同じく**生成結果は1バイトも変わりません**（構築が速くなるだけです）。
            代償はメインメモリで、実測4.66GiB が常駐します（正本は
            ``Docs/VERIFICATION_LOG.md`` §92）。``keep_resident`` とは別のスイッチなので、
            両方onにするとメモリ増分は加算になります。実際に効いたかはジョブ
            完了後のメタデータの ``keep_resident_embeddings_used``（``"on"`` /
            ``"off"`` の2値。降格経路が無いので ``"on->off"`` は出ません）に
            記録されます。**LTX 2.5 以外（LTX 2.3・MiniMax H3）を選んでいるときに
            true を送ると 422 FEATURE_UNSUPPORTED になります**（この部品がありません）。
        fused_gguf_dequant_kernel: GGUF（K量子化 Q4_K/Q5_K/Q6_K）の逆量子化を
            Tritonの1カーネルにまとめて高速化します（**既定on**＝
            ``FUSED_GGUF_DEQUANT_KERNEL_DEFAULT``。実機で約17.5%短縮、記録は
            ``Docs/VERIFICATION_LOG.md`` §51）。
            ``attention_backend`` と違い**生成結果は変わりません**（純 PyTorch
            実装とのビット一致を必須要件として検証しています。同一シードならビット
            単位で同一）。Tritonが無い・カーネルが例外を出した・起動時の自己
            検証で不一致だった、のいずれでも黙って純 PyTorch 実装へ降格し、生成は
            落としません。実際に効いたかはジョブ完了後のメタデータの
            ``fused_gguf_dequant_kernel_used``（``"off"`` / ``"on"`` /
            ``"on->off"``。``"on->off"`` は「要求したが実際には適用されな
            かった」）に記録されます。
        vae_mode: 映像VAE（潜在表現と映像を相互変換する部品）の**デコーダ**の
            実装選択。``"default"``（既定）または ``"prune_vaed"``。
            ``"prune_vaed"`` は枝刈り版（PrunaVAED）で、映像の復元が速くなる
            代わりに**出力品質がわずかに低下する可能性があります**
            （``attention_backend="sage"`` と同じく、同じシードでも出力が
            変わります）。
            **既定は ``"default"``（枝刈りしないデコーダ）で、既定のままなら
            キーはサーバーへ送られません。** 枝刈り版の重みが導入され
            ていない環境では黙って既定デコーダへ降格し、生成は落としません。
            実際に何で復元したかはジョブ完了後のメタデータの ``vae_mode_used``
            （``"off"`` / ``"on"`` / ``"on->off"``。``"on->off"`` は「頼んだが
            重みが無かったので既定で完走した」）に記録されます。
            **LTX 2.5 と MiniMax H3 では ``"prune_vaed"`` を指定すると 422
            FEATURE_UNSUPPORTED になります（``"default"`` は通ります）。LTX 2.5
            でも ``vae_mode_used`` は記録されますが、値はそのジョブが読み込んだ
            デコーダの実名（``"conv"`` または ``"diff"``）です**（語彙の正本は仕様書
            ``Videomni_Backend_Specification.md`` §6.6）。
        outpaint_pad_left, outpaint_pad_right, outpaint_pad_top,
        outpaint_pad_bottom: 画角拡張で描き足す幅（px、0〜4096、既定0）。
            **4辺すべて0なら画角拡張は行いません**（``outpaint`` はサーバーへ
            送られません）。1つでも0より大きければ画角拡張になり、
            ``reference_video_id``（元動画）が必須になります。負の値はサーバーが
            断ります（422）。上の「画角拡張」の節にある系統ごとの条件を必ず
            満たしてください。
        outpaint_blend_dilation_stage1: 継ぎ目のなじみ幅の段数（0〜15）。
            **省略（``None``）すると送らず、系統の既定になります**（LTX は5＝公式
            ワークフローの値、H3 は ``list_models`` の
            ``constraints.outpaint.blend_dilation_stage1.default``）。LTX では
            stage 2 の段数が5:2の比で自動追従し、5を指定しても送りません。H3 では
            指定した値をそのまま送り、stage 2 は送りません。画角拡張をしない
            （4辺すべて0）のに指定すると、黙って無視される代わりにエラーに
            なります。
        outpaint_freeze_source_audio: **LTX 専用。** 元動画の音声を両ステージで
            凍結するか（LTX の既定は True＝公式ワークフローと同じ。広がった画角に
            合わせて音声を作り直させたい場合だけFalseにします）。省略
            （``None``）すると送りません。LTX では ``True`` も送りません（既定と
            同じため）。**H3 では指定すると送られ、422 になります**（H3 は
            ``outpaint_audio_strength`` を使う）。画角拡張をしない（4辺すべて0）
            のに指定すると、黙って無視される代わりにエラーになります。
        outpaint_audio_strength: **MiniMax H3 専用。** 元動画の音声をどれだけ
            残すか（0〜1。1.0 は元の波形を出力に付け、0 は音声を作り直す）。
            **省略（``None``）すると送らず、サーバーの既定（0.5）になります。**
            音声トラックの無い元動画では 0 を明示してください。LTX では指定すると
            送られ、422 になります（LTX は ``outpaint_freeze_source_audio`` を
            使う）。画角拡張をしない（4辺すべて0）のに指定すると、黙って無視
            される代わりにエラーになります。
        inpaint_mask_video_id: 部分の描き直しのマスク動画のID（``upload_video``
            で取得。白＝描き直す所）。指定すると
            ``reference_video_id``（元動画）が必須になります。上の「部分の
            描き直し」の節の条件を満たしてください。省略で描き直しをしません。
        inpaint_audio_strength: **MiniMax H3 専用。** 元動画の音声をどれだけ
            残すか（0〜1）。省略（``None``）すると送らず、サーバーの既定（0.5）に
            なります。LTX では指定すると送られ、422 になります。
        inpaint_blend_dilation_stage1: マスクの縁のなじませ段数（LTX は stage 1）。
            省略（``None``）すると送らず、サーバーの既定になります。
        inpaint_window_start_sec: 元動画から窓を切り出す開始位置（秒）。省略
            （``None``）すると 0.0（先頭）を送ります。
            ``inpaint_audio_strength`` / ``inpaint_blend_dilation_stage1`` /
            ``inpaint_window_start_sec`` / ``inpaint_blend_dilation_stage2`` を
            ``inpaint_mask_video_id`` なしで指定すると、黙って無視される代わりに
            エラーになります。
        embed_mp4_metadata: 完成した ``output.mp4``（と、結合した
            ``joined.mp4``）に、``metadata.json`` と同じ JSON をコンテナの
            ``comment`` タグとして書き込むか（**既定True**＝
            ``EMBED_MP4_METADATA_DEFAULT``。再エンコード無しの後付けで、生成結果の
            映像・音声は変わりません）。**既定のままなら送信しません。**
            書き込んだ内容は ``get_mp4_info`` で読めます。
        num_inference_steps: ステップ数（MiniMax H3 用。省略で送らない＝
            ベースモデルの既定値。H3 は既定 20・範囲 1〜50。LTX は 8 固定で、
            8 以外は 422）。``pi_h3`` が ``"off"`` 以外のときは、この引数と
            ``shift_video`` / ``shift_audio`` は省略してください（選択の値で動きます）。
        shift_video: 映像のノイズスケジュールの shift（MiniMax H3 用。省略で
            送らない＝既定値。H3 は既定 12・範囲 1〜20。LTX では無視）。
        shift_audio: 音声のノイズスケジュールの shift（MiniMax H3 用。省略で
            送らない＝既定値。H3 は既定 3・範囲 1〜20。LTX では無視）。
        vram16_mode: MiniMax H3 の「VRAM 16GB mode」（ノイズ除去の計算を分割して
            VRAM 16GB に収める。精度は変えない）。**省略（``None``）すると
            送らず、ベースモデルの既定値になります（H3 は on）。** H3 で切る
            ときだけ ``False`` を指定してください。それでも収まらないときは
            ジョブが failed になり、``job_status`` の ``error`` が
            ``GPU_OOM: …`` で始まって案内（解像度かフレーム数を下げるか、
            VRAM 16GB mode を切ってください）を含みます。
            **LTX 2.3 / LTX 2.5 では ``True`` を送ると 422 FEATURE_UNSUPPORTED
            になります**（``False`` と省略は通ります）。実際に効いたかは
            ジョブ完了後のメタデータの ``vram16_mode_used``（``"off"`` /
            ``"on"``）に記録されます。

        source_audio_id: 単発 A2V の駆動音声のID（``upload_audio`` で取得）。
            **MiniMax H3 専用**（LTX では 422 FEATURE_UNSUPPORTED。LTX は
            ``submit_chain`` の ``source_audio_id`` を使う）。省略で送らない。
        source_audio_strength: 駆動音声の固定の強さ（0〜1、``source_audio_id``
            とセット）。省略すると送らず、サーバー側の既定 0.5 になる。1.0 は音声を固定して元の波形を
            出力に付け、1.0 未満はモデルが解釈し直した音声になる。
            ``source_audio_id`` なしで指定すると POST 前に ToolError。
        pi_h3: MiniMax H3 の高速化 pi-H3（少ないステップで仕上がるように蒸留した
            差分と、動画VAE の復号器を使わずに画素を出す復号）。``"off"``（既定）・
            ``"4steps"``・``"2steps"``（pi-H3 v1.0）・``"v15_4steps"``・
            ``"v15_2steps"``（pi-H3 v1.5）。v1.0 と v1.5 は共存し、ジョブごとに
            選べます。**既定の ``"off"`` のままならキーは
            サーバーへ送られません。** **MiniMax H3 専用で、LTX 2.3 / LTX 2.5 で
            ``"off"`` 以外を指定すると 422 FEATURE_UNSUPPORTED になります。**
            **有効のあいだは ``num_inference_steps`` / ``shift_video`` /
            ``shift_audio`` を指定しないでください**（選択の値で動きます。
            4steps と v15_4steps は 4・12・3、2steps と v15_2steps は 2・12・3。
            正本は ``list_models`` の ``constraints.pi_h3``。違う値を明示すると
            422 VALIDATION_ERROR）。
            **Turbo LoRA や Turbo モデルとの併用は非推奨です**（断られは
            しません）。**2steps は品質に課題があります**（細部が潰れたり、
            収束しきらない靄が残ったりします）。先頭に置いた絵から、絵柄や背景が
            変わることがあります。
            重みのファイルが無いと 422 MODEL_FILE_MISSING
            （``install-MiniMaxH3-pi-H3.bat`` で版を選んで取得します。両方の版を
            入れるときは、もう一度実行します）、本体の重みと合わないと
            422 MODEL_INCOMPATIBLE です。どの版が導入されているかは
            ``backend_status`` の ``status.pi_h3.available`` で分かります（送る前には
            確かめません。正本はこの 422 です）。実際に使われたかは、ジョブ完了後の
            メタデータの ``pi_h3_used``（pi-H3 のジョブにだけ入ります）。
        sol_vae: MiniMax H3 の高速化 Sol-H3-VAE（動画VAE の復号器を軽量化した
            版で復号します）。既定の ``False`` ならキーは送られません。復号だけを
            差し替えるので、ステップ数と shift は変わりません。**出力品質が
            わずかに低下する可能性があります。** **MiniMax H3 専用で、LTX 2.3 /
            LTX 2.5 で ``True`` を指定すると 422 FEATURE_UNSUPPORTED になります。**
            ``pi_h3`` と同時に指定すると 422 VALIDATION_ERROR です。重みが無い、
            または動画が大きすぎるときは、通常の VAE で復号し、メタデータの
            ``sol_vae_used`` が ``"on->off"`` になります（生成は完走します。
            Sol で復号したときは ``"on"``。``sol_vae`` のジョブにだけ入ります）。
            重みは ``install-MiniMaxH3.bat`` で取得します。
        keep_reference_latents: MiniMax H3 の参照素材（Ref2VA の参照画像・参照動画・
            参照音声）を符号化した結果の保持。既定の ``False`` ならキーは送られません。
            ``True`` にすると、符号化した結果をワーカーのメインメモリに保持し、同じ
            アップロードの id を使う次の生成と、連結の後ろのクリップで符号化を省きます
            （符号化する範囲、つまり画像は縮小後の大きさ、動画は実際に使うフレーム数、
            音声は実際に使う長さも同じときだけ。違えば符号化し直します）。
            生成結果は変わりません。メインメモリ 64GB 以上を推奨します。参照の無い
            ジョブや、この引数が ``False`` のジョブが来ると、保持した分は消えます。
            **MiniMax H3 専用で、LTX 2.3 / LTX 2.5 で ``True`` を指定すると 422
            FEATURE_UNSUPPORTED になります。**
        references: Ref2VA の参照素材（``{kind, id, slot, max_sec}`` のリスト）。
            **MiniMax H3 専用**で、LTX では 422 FEATURE_UNSUPPORTED。省略または
            空ならキーごと送りません（``max_sec`` も省略するとキーごと送りません）。
            使い方は上の「参照素材からの生成」の節。
        keep_text_conditioning: テキストエンコーダーの出力（条件付け）の
            保持。MiniMax H3・LTX 2.3・LTX 2.5 で使えます。既定の ``False`` ならキーは送られません。``True`` にすると、条件付けを
            ワーカーのメインメモリに保持し、入力が同じ次の生成と連結のクリップで、
            テキストエンコーダーの段を省きます。省くのは、入力（プロンプトの文字列と、
            テキストエンコーダーが読む素材）が同じときだけです。違えば通し直します。
            Positive と Negative は別々に持ち、片方だけが変わったら、もう片方は使い回します
            （MiniMax H3 と LTX 2.3 の場合。LTX 2.5 は、そのジョブが渡す文字列の並びの
            全体が同じときだけ使い回します）。
            生成結果は変わりません。メインメモリを使います。この引数が ``False`` の
            ジョブが来ると、保持した分は消えます。MiniMax H3 の ``keep_reference_latents``
            とは別の機能で、同時に使えます。
        spark_h3: MiniMax H3 の高速化 Spark-H3（ノイズ除去の本体の注意の計算を
            間引く疎な注意。``attention_backend`` の sdpa／sage に重ねて使います）。
            既定の ``False`` なら、3 つの ``spark_h3*`` のキーはどれも送られません。
            ``True`` のときだけ、``spark_h3_topk_ratio`` と ``spark_h3_full_steps``
            と一緒に送ります。**Spark-H3 をオンにすると、オフのときと出力が
            変わります。** **MiniMax H3 専用で、LTX 2.3 / LTX 2.5 で ``True`` を
            指定すると 422 FEATURE_UNSUPPORTED になります。** 使えない環境
            （部品が無い・GPU の系統が合わない）、総ステップ数が
            ``spark_h3_full_steps`` 以下のとき、短い動画では、生成は Spark-H3
            なしで完走し、メタデータの ``spark_h3_used`` が ``"on->off"`` に
            なります（間引いて計算したときは ``"on"``。``spark_h3`` のジョブに
            だけ入ります）。使えるかどうかは ``backend_status`` の
            ``status.acceleration.spark_h3_available`` で分かります。
        spark_h3_topk_ratio: Spark-H3 の「フルで演算する割合」（0.01〜0.5。既定
            0.2）。推奨の範囲は 0.1〜0.2 です。範囲の検査はサーバーが行います
            （範囲外は 422）。``spark_h3`` が ``False`` のときは送りません。
        spark_h3_full_steps: Spark-H3 の「フル演算するステップ数」（0〜10。既定 2）。
            最初のこの数のステップは間引かずに計算します。総ステップ数の 2 割が
            目安です（4 ステップなら 1、8 ステップなら 2、20 ステップなら 4）。
            ``pi_h3`` を選んでいるときの総ステップ数は、その選択の値（4 か 2）です。
            ``spark_h3`` が ``False`` のときは送りません。
        te_combined_read: MiniMax H3 のテキストエンコーダーのまとめ読み。既定の
            ``False`` ならキーは送られません。``True`` にすると、プロンプトが複数ある
            とき（このツールではポジティブとネガティブプロンプト）、テキスト
            エンコーダーの 1 回の読み込みでまとめて処理します。生成結果は変わりません。
            実験的な機能で、実機で確かめてあるのは RTX 4070 Ti SUPER だけです。
            **MiniMax H3 専用で、LTX 2.3 / LTX 2.5 で ``True`` を指定すると 422
            FEATURE_UNSUPPORTED になります。**
        dynamic_prompts_enabled: Dynamic Prompts（プロンプトの ``{a|b}`` の選択や
            ``__name__`` のワイルドカードを、サーバーが生成のたびに展開します。全ベース
            モデル共通）。既定の ``False`` なら、3 つの ``dynamic_prompts_*`` のキーは
            どれも送られません。``True`` のときは、展開後のプロンプトに書かれた
            ``<lora:名前:強さ>`` も ``loras`` に加わります。循環した参照は 422
            DYNAMIC_PROMPT_CYCLE、展開して空になると 422 DYNAMIC_PROMPT_EMPTY です
            （LTX 2.3 / LTX 2.5 の Inpainting は空展開を許可。Outpainting と
            MiniMax H3 全機能は 422 DYNAMIC_PROMPT_EMPTY）。
            展開後のプロンプトはメタデータの ``request.prompt`` に残ります。
        dynamic_prompts_link_seed: ``True`` にすると、展開の乱数を生成の ``seed`` に
            連動させます（既定 ``False``＝毎回別の展開）。``dynamic_prompts_enabled``
            が ``True`` で、この値が ``True`` のときだけ送ります。
        dynamic_prompts_write_template: 展開前のプロンプトをメタデータの
            ``dynamic_prompts`` に残すか（既定 ``True``）。``dynamic_prompts_enabled``
            が ``True`` で、この値が ``False`` のときだけ送ります。
        inpaint_blend_dilation_stage2: 部分の描き直しの仕上げの段（stage 2）の
            なじませ段数（LTX）。省略（``None``）すると送らず、サーバーの既定
            （2）になります。stage 1 とは独立で、追従しません。MiniMax H3 では
            使われません。

    Returns:
        job_id, status, created_at, next（次に呼ぶべきツールの案内文）。
    """
    # 0 でない辺があれば画角拡張。負の値も送り、サーバーに断らせる（D54）。
    outpaint_requested = any(
        (outpaint_pad_left, outpaint_pad_right, outpaint_pad_top, outpaint_pad_bottom)
    )
    # 「指定が黙って消える」型のPOST前チェック（既存のCROP_SIZE_INCOMPLETEと
    # 同じカテゴリ）。幾何条件・排他はサーバーの422に任せ、ここでは二重に
    # 持たない。
    if not outpaint_requested and (
        outpaint_blend_dilation_stage1 is not None
        or outpaint_freeze_source_audio is not None
        or outpaint_audio_strength is not None
    ):
        raise ToolError(
            "OUTPAINT_PADS_ALL_ZERO: outpaint_blend_dilation_stage1 / "
            "outpaint_freeze_source_audio / outpaint_audio_strength を指定するには、"
            "outpaint_pad_left / "
            "_right / _top / _bottom のいずれかを0より大きくしてください"
            "（4辺すべて0だと画角拡張そのものが行われず、指定が無視されます）"
        )
    if inpaint_mask_video_id is None and (
        inpaint_audio_strength is not None
        or inpaint_blend_dilation_stage1 is not None
        or inpaint_window_start_sec is not None
        or inpaint_blend_dilation_stage2 is not None
    ):
        raise ToolError(
            "INPAINT_MASK_REQUIRED: inpaint_audio_strength / "
            "inpaint_blend_dilation_stage1 / inpaint_window_start_sec / "
            "inpaint_blend_dilation_stage2 を指定するには "
            "inpaint_mask_video_id も指定してください（マスクが無いと部分の描き直し"
            "そのものが行われず、指定が無視されます）"
        )
    if inpaint_mask_video_id is not None and not reference_video_id:
        raise ToolError(
            "INPAINT_SOURCE_REQUIRED: inpaint_mask_video_id を指定するには "
            "reference_video_id に元動画のID（upload_video で取得）も指定してください"
        )
    if inpaint_mask_video_id is not None and outpaint_requested:
        raise ToolError(
            "INPAINT_OUTPAINT_CONFLICT: 部分の描き直し（inpaint_mask_video_id）と"
            "画角拡張（outpaint_pad_*）は同時に使えません。どちらか一方にしてください"
        )
    if source_audio_strength is not None and source_audio_id is None:
        raise ToolError(
            "SOURCE_AUDIO_ID_REQUIRED: source_audio_strength を指定するには "
            "source_audio_id も指定してください（強度だけでは音声が決まらず、"
            "指定が無視されます）"
        )
    if (crop_width is None) != (crop_height is None):
        raise ToolError(
            "CROP_SIZE_INCOMPLETE: crop_width と crop_height は両方指定するか、"
            "両方省略してください"
        )

    payload: dict[str, Any] = {"prompt": prompt}
    if negative_prompt:
        payload["negative_prompt"] = negative_prompt
    payload["width"] = width
    payload["height"] = height
    if crop_width is not None and crop_height is not None:
        payload["crop_output"] = {"width": crop_width, "height": crop_height}
    payload["num_frames"] = num_frames
    payload["frame_rate"] = _snap_frame_rate(frame_rate)
    payload["seed"] = seed
    # Steps / shift: sent only when given (None = the base model's own default,
    # which the server writes back; the same "None is not sent" rule as every
    # other optional key here).
    if num_inference_steps is not None:
        payload["num_inference_steps"] = num_inference_steps
    if shift_video is not None:
        payload["shift_video"] = shift_video
    if shift_audio is not None:
        payload["shift_audio"] = shift_audio
    # VRAM 16GB mode (MiniMax H3): the same "None is not sent" rule (None = the
    # base model's own default, on for H3, written back by the server).
    if vram16_mode is not None:
        payload["vram16_mode"] = vram16_mode

    if nag_enabled:
        payload["nag_enabled"] = True
        payload["nag_scale"] = nag_scale
        payload["nag_tau"] = nag_tau
        payload["nag_alpha"] = nag_alpha
        payload["neg_method"] = neg_method
        payload["vsf_scale"] = vsf_scale

    if attention_backend != ATTENTION_BACKEND_DEFAULT:
        payload["attention_backend"] = attention_backend
    # block_swap_prefetch: sent ONLY when it differs from the server's own
    # default (BLOCK_SWAP_PREFETCH_DEFAULT) — mirrors gradio_ui/handlers.py's
    # discipline. A "send only when True" branch would be unsafe whenever that
    # default is True: an explicit "off" call would never reach the wire and
    # the server's own default would silently turn it back on.
    if block_swap_prefetch != BLOCK_SWAP_PREFETCH_DEFAULT:
        payload["block_swap_prefetch"] = block_swap_prefetch
    # keep_resident: the same "differs from the server's own default" rule,
    # against KEEP_RESIDENT_DEFAULT. Do not fold the Acceleration flags into one
    # "send when True" branch: the comparison against each field's own constant
    # is the rule, and it stays correct whichever way a default points.
    if keep_resident != KEEP_RESIDENT_DEFAULT:
        payload["keep_resident"] = keep_resident
    # keep_resident_embeddings: the same rule once more, against its own
    # constant (KEEP_RESIDENT_EMBEDDINGS_DEFAULT) — a comparison, not a "send
    # when True" branch, exactly as for keep_resident above. Placed beside it
    # because they are the same KIND of switch (two objects kept resident across
    # jobs), not because they travel together.
    if keep_resident_embeddings != KEEP_RESIDENT_EMBEDDINGS_DEFAULT:
        payload["keep_resident_embeddings"] = keep_resident_embeddings
    # fused_gguf_dequant_kernel: same rule again, against
    # FUSED_GGUF_DEQUANT_KERNEL_DEFAULT.
    if fused_gguf_dequant_kernel != FUSED_GGUF_DEQUANT_KERNEL_DEFAULT:
        payload["fused_gguf_dequant_kernel"] = fused_gguf_dequant_kernel
    # vae_mode (PrunaVAED, VERIFICATION_LOG §52): same "differs from the
    # server's own default" rule, expressed against the "default" literal
    # because the server declares it inline (GenerateRequest.vae_mode in
    # api/models.py) rather than through a shared constant. Mirrors
    # make_generate_handler in gradio_ui/handlers.py.
    if vae_mode != "default":
        payload["vae_mode"] = vae_mode
    # embed_mp4_metadata: the same "differs from the server's own default" rule,
    # against EMBED_MP4_METADATA_DEFAULT.
    if embed_mp4_metadata != EMBED_MP4_METADATA_DEFAULT:
        payload["embed_mp4_metadata"] = embed_mp4_metadata
    # pi_h3 (MiniMax H3): the vae_mode rule, against the "off" literal (the
    # server declares it inline, GenerateRequest.pi_h3). No check against the
    # step count / shifts, nor whether the chosen version is installed
    # (/status pi_h3.available, D47): the server's 422 is the source of truth.
    if pi_h3 != "off":
        payload["pi_h3"] = pi_h3
    # sol_vae (MiniMax H3): sent only when True (the server's default is
    # False). The pi_h3 exclusion is the server's 422, not checked here.
    if sol_vae:
        payload["sol_vae"] = True
    # keep_reference_latents (MiniMax H3): sent only when True (the server's
    # default is False).
    if keep_reference_latents:
        payload["keep_reference_latents"] = True
    # keep_text_conditioning (all three base models): sent only when True (the
    # server's default is False).
    if keep_text_conditioning:
        payload["keep_text_conditioning"] = True
    # spark_h3 (MiniMax H3): the three keys together, only when True (the
    # server's default is False; an off call carries none of them). Range
    # checks are the server's 422.
    if spark_h3:
        payload["spark_h3"] = True
        payload["spark_h3_topk_ratio"] = spark_h3_topk_ratio
        payload["spark_h3_full_steps"] = spark_h3_full_steps
    # te_combined_read (MiniMax H3): sent only when True (the server's default
    # is False).
    if te_combined_read:
        payload["te_combined_read"] = True
    # Dynamic Prompts (all base models): the operation panel's
    # dynamicPromptsRequestFields -- nothing at all while disabled.
    payload.update(
        _dynamic_prompts_fields(
            dynamic_prompts_enabled, dynamic_prompts_link_seed, dynamic_prompts_write_template
        )
    )

    if conditioning_images:
        payload["conditioning_images"] = [ci.model_dump() for ci in conditioning_images]
    if references:
        # exclude_none: a picture reference must not carry ``max_sec: null``.
        payload["references"] = [r.model_dump(exclude_none=True) for r in references]
    if loras:
        payload["loras"] = [lora.model_dump(exclude_none=True) for lora in loras]
    if reference_video_id is not None:
        payload["reference_video_id"] = reference_video_id
    if source_audio_id is not None:
        # 強度の既定（0.5）はサーバーの pydantic が補う。MCP は値を発明しない。
        source_audio_payload: dict[str, Any] = {"audio_id": source_audio_id}
        if source_audio_strength is not None:
            source_audio_payload["strength"] = source_audio_strength
        payload["source_audio"] = source_audio_payload
    if conditioning_attention_strength is not None:
        payload["conditioning_attention_strength"] = conditioning_attention_strength
    if reference_video_strength is not None:
        payload["reference_video_strength"] = reference_video_strength

    client = get_client()

    # 画角拡張（outpainting）。ネストオブジェクトは end_source と同じく
    # 「使うときだけ丸ごと足す」（4辺すべて0＝使わない）。系統は名前ではなく
    # 有効なベースモデルの ``constraints.outpaint`` の有無で見分ける
    # （``Docs/MCP_SERVER_DESIGN.md`` §2 の D35。H3 だけが出す）。
    if outpaint_requested:
        outpaint: dict[str, Any] = {
            "pad_left": outpaint_pad_left,
            "pad_right": outpaint_pad_right,
            "pad_top": outpaint_pad_top,
            "pad_bottom": outpaint_pad_bottom,
        }
        if await _active_base_model_constraints_has(client, "outpaint"):
            # MiniMax H3（D35）: 元動画は ``outpaint.source_video_id`` で渡し、
            # ``reference_video_id`` は送らない（H3 は参照動画の欄を断る）。
            # in-outpainting LoRA は LTX の仕組みなので注入しない。stage 2 は
            # H3 に段が無いので送らない。stage 1・音声の Strength・
            # freeze_source_audio は指定されたときだけ送る（省略はサーバーが
            # 系統の既定を書き戻す。freeze_source_audio は H3 では 422 が返る
            # が、黙って落とさない）。
            source_video_id = payload.pop("reference_video_id", None)
            if source_video_id is not None:
                outpaint["source_video_id"] = source_video_id
            if outpaint_blend_dilation_stage1 is not None:
                outpaint["blend_dilation_stage1"] = outpaint_blend_dilation_stage1
            if outpaint_audio_strength is not None:
                outpaint["audio_strength"] = outpaint_audio_strength
            if outpaint_freeze_source_audio is not None:
                outpaint["freeze_source_audio"] = outpaint_freeze_source_audio
            payload["outpaint"] = outpaint
        else:
            # LTX（D20）。本文は D35 の前とバイト単位で同じ。
            # 既定（5）または省略のときは両キーごと省略する -- 操作パネル
            # （webui/src/modes/edit/useOutpaintForm.ts）と同じ後方互換の規律。
            # 非既定のときだけ、stage 2 を5:2で追従させて2キーとも送る。
            if (
                outpaint_blend_dilation_stage1 is not None
                and outpaint_blend_dilation_stage1 != _OUTPAINT_BLEND_DILATION_STAGE1_DEFAULT
            ):
                outpaint["blend_dilation_stage1"] = outpaint_blend_dilation_stage1
                outpaint["blend_dilation_stage2"] = _outpaint_stage2_from_stage1(
                    outpaint_blend_dilation_stage1
                )
            if outpaint_freeze_source_audio is False:
                outpaint["freeze_source_audio"] = False
            # 音声の Strength は H3 の欄。LTX のサーバーは 422 で断る
            # （freeze_source_audio を使う旨の文言）ので、黙って落とさず送る。
            if outpaint_audio_strength is not None:
                outpaint["audio_strength"] = outpaint_audio_strength
            payload["outpaint"] = outpaint

            # `in-outpainting` の自動注入（オーナー裁定）。操作パネルは
            # このLoRAを固定でピン留めしており、サーバーも outpaint には
            # preprocess の無い control 系アダプタを要求する（参照動画には control 系が
            # 要り、preprocess つきは OUTPAINT_PREPROCESS_CONFLICT で断られる）。
            # エージェントに毎回書かせると忘れて422になるだけなので、パネルと
            # 同じ振る舞いをここで再現する。重複判定は **name の一致だけ** で行う
            # -- 呼び出し側が strength 0.7 で明示していたらその指定を尊重する。
            existing_loras: list[dict[str, Any]] = payload.get("loras", [])
            if not any(lora.get("name") == _OUTPAINT_LORA_NAME for lora in existing_loras):
                payload["loras"] = [
                    *existing_loras,
                    {"name": _OUTPAINT_LORA_NAME, "strength": _OUTPAINT_LORA_STRENGTH},
                ]

    # 部分の描き直し（inpainting）。系統は outpaint と同じく有効なベースモデルの
    # ``constraints.inpaint`` の有無で見分ける（``/models`` を読めないときは LTX の形。
    # H3 ならサーバーが ``reference_video_id`` を 422 で断る）。画角拡張との同時指定は
    # 上で断っている（outpaint の枝が先に ``reference_video_id`` を取り出してしまうため）。
    # 窓の開始は省略なら 0.0（先頭）。
    if inpaint_mask_video_id is not None:
        window_start_sec = (
            inpaint_window_start_sec if inpaint_window_start_sec is not None else 0.0
        )
        if await _active_base_model_constraints_has(client, "inpaint"):
            # MiniMax H3: 元動画は ``inpaint.source_video_id`` で渡し、
            # ``reference_video_id`` は送らない（H3 は参照動画の欄を断る）。
            # 音声の Strength・なじませ段数は指定されたときだけ送る（省略はサーバーが
            # 系統の既定を書き戻す。stage 2 は H3 では使われないが、黙って落とさない）。
            inpaint: dict[str, Any] = {
                "mask_video_id": inpaint_mask_video_id,
                "source_video_id": payload.pop("reference_video_id"),
                "window_start_sec": window_start_sec,
            }
            if inpaint_audio_strength is not None:
                inpaint["audio_strength"] = inpaint_audio_strength
            if inpaint_blend_dilation_stage1 is not None:
                inpaint["blend_dilation_stage1"] = inpaint_blend_dilation_stage1
            if inpaint_blend_dilation_stage2 is not None:
                inpaint["blend_dilation_stage2"] = inpaint_blend_dilation_stage2
            payload["inpaint"] = inpaint
        else:
            # LTX: 元動画は ``reference_video_id`` のまま。なじませ段数は指定された
            # ものだけ送る（サーバーの既定 5 / 2 は操作パネルの既定と同じ）。音声の
            # Strength は H3 の欄で LTX のサーバーは 422 で断るが、黙って落とさず送る。
            inpaint = {
                "mask_video_id": inpaint_mask_video_id,
                "window_start_sec": window_start_sec,
            }
            if inpaint_blend_dilation_stage1 is not None:
                inpaint["blend_dilation_stage1"] = inpaint_blend_dilation_stage1
            if inpaint_blend_dilation_stage2 is not None:
                inpaint["blend_dilation_stage2"] = inpaint_blend_dilation_stage2
            if inpaint_audio_strength is not None:
                inpaint["audio_strength"] = inpaint_audio_strength
            payload["inpaint"] = inpaint
            # `in-outpainting` の自動注入（画角拡張と同じ規則。重複の判定は name の
            # 一致だけ）。並びは操作パネル（useInpaintForm.ts）と同じく一覧の先頭。
            existing_loras = payload.get("loras", [])
            if not any(lora.get("name") == _OUTPAINT_LORA_NAME for lora in existing_loras):
                payload["loras"] = [
                    {"name": _OUTPAINT_LORA_NAME, "strength": _OUTPAINT_LORA_STRENGTH},
                    *existing_loras,
                ]

    result = await client.post_json("/generate", json=payload, timeout=_SUBMIT_TIMEOUT)
    return {
        "job_id": result.get("job_id"),
        "status": result.get("status"),
        "created_at": result.get("created_at"),
        "next": "wait_for_job(job_id) を呼ぶ",
    }


def _serialize_chain_clip(clip: ChainClipArg) -> dict[str, Any]:
    """``ChainClipArg`` を送信用dictへ変換する。``prompt`` が None（=共通
    プロンプトだけを使う。指定時は共通プロンプトの後ろに追記される）と
    ``conditioning_images`` が None/空（=画像なし）の
    場合はキーごと省略する（「Noneまたは空は送らない」の送信規約）。
    ``references`` も同じ規約で、あれば ``exclude_none=True`` で送る（画像の
    参照に ``max_sec: null`` を載せないため）。``source_audio`` も、あれば
    ``exclude_none=True`` で送る（省略した強さと開始位置はサーバーの既定）。"""
    d: dict[str, Any] = {"num_frames": clip.num_frames}
    if clip.prompt is not None:
        d["prompt"] = clip.prompt
    if clip.conditioning_images:
        d["conditioning_images"] = [ci.model_dump() for ci in clip.conditioning_images]
    if clip.references:
        d["references"] = [r.model_dump(exclude_none=True) for r in clip.references]
    if clip.source_audio is not None:
        d["source_audio"] = clip.source_audio.model_dump(exclude_none=True)
    return d


def _served_chain(constraints: dict[str, Any] | None) -> dict[str, Any] | None:
    """``constraints.chain`` as ``submit_chain`` reads it: ``{}`` when the active
    base model has no such key (LTX), ``None`` when ``GET /models`` could not be
    read. A served ``chain`` always carries its integer ``overlap_frames``
    (``services/engines/ltx/request_rules.py``)."""
    if constraints is None:
        return None
    return constraints.get("chain") or {}


#: ``submit_chain``'s ``note`` when ``latent_anchor`` was omitted and the anchor was
#: not sent because ``GET /models`` could not be read.
_LATENT_ANCHOR_UNCHECKED_NOTE = (
    "このジョブは Latent anchor なしで登録しました（latent_anchor の省略時に使う "
    "GET /models から、有効なベースモデルの constraints.chain.latent_anchor を"
    "確かめられませんでした。使うときは latent_anchor=True を指定してください）"
)


async def submit_chain(
    prompt: str,
    clips: list[ChainClipArg],
    negative_prompt: str = "",
    nag_enabled: bool = False,
    nag_scale: float = 11.0,
    nag_tau: float = 2.5,
    nag_alpha: float = 0.25,
    width: int = 512,
    height: int = 320,
    crop_width: int | None = None,
    crop_height: int | None = None,
    frame_rate: float = 24.0,
    seed: int = -1,
    overlap_frames: int = 3,
    overlap_strength: float = 0.5,
    overlap_pixel_frames: int | None = None,
    source_video_id: str | None = None,
    source_video_context_frames: int | None = None,
    source_audio_id: str | None = None,
    loras: list[LoraArg] | None = None,
    reference_video_id: str | None = None,
    conditioning_attention_strength: float | None = None,
    reference_video_strength: float | None = None,
    chunked_upsample: bool = True,
    neg_method: str = "nag",
    vsf_scale: float = 1.5,
    attention_backend: str = ATTENTION_BACKEND_DEFAULT,
    block_swap_prefetch: bool = BLOCK_SWAP_PREFETCH_DEFAULT,
    keep_resident: bool = KEEP_RESIDENT_DEFAULT,
    keep_resident_embeddings: bool = KEEP_RESIDENT_EMBEDDINGS_DEFAULT,
    fused_gguf_dequant_kernel: bool = FUSED_GGUF_DEQUANT_KERNEL_DEFAULT,
    vae_mode: Literal["default", "prune_vaed"] = "default",
    end_source_video_id: str | None = None,
    end_source_image_id: str | None = None,
    end_source_context_frames: int = END_SOURCE_CONTEXT_FRAMES,
    end_source_strength: float = _END_SOURCE_STRENGTH_DEFAULT,
    retake_video_id: str | None = None,
    retake_window_start_sec: float | None = None,
    retake_head_px: int | None = None,
    retake_tail_px: int | None = None,
    retake_regenerate_audio: bool = _RETAKE_REGENERATE_AUDIO_DEFAULT,
    retake_audio_strength: float | None = None,
    embed_mp4_metadata: bool = EMBED_MP4_METADATA_DEFAULT,
    stage2_window: Literal[
        "standard", "high_resolution", "full_length",
        "w25", "w28", "w31", "w34", "w37", "w40", "w43",
        "w46", "w49", "w52", "w55", "w58", "w61",
    ] = "standard",
    pi_h3: Literal["off", "4steps", "2steps", "v15_4steps", "v15_2steps"] = "off",
    sol_vae: bool = False,
    keep_reference_latents: bool = False,
    num_inference_steps: int | None = None,
    shift_video: float | None = None,
    shift_audio: float | None = None,
    keep_text_conditioning: bool = False,
    spark_h3: bool = False,
    spark_h3_topk_ratio: float = 0.2,
    spark_h3_full_steps: int = 2,
    te_combined_read: bool = False,
    latent_anchor: bool | None = None,
    latent_anchor_strength: float = 1.0,
    latent_anchor_ramp_end_frame: int | None = None,
    latent_anchor_start_frame: int | None = None,
    latent_anchor_end_frame: int | None = None,
    latent_anchor_cap_contrast_pct: int = 20,
    latent_anchor_cap_color_pct: int = 100,
    vram16_mode: bool | None = None,
    dynamic_prompts_enabled: bool = DYNAMIC_PROMPTS_ENABLED_DEFAULT,
    dynamic_prompts_link_seed: bool = DYNAMIC_PROMPTS_LINK_SEED_DEFAULT,
    dynamic_prompts_write_template: bool = DYNAMIC_PROMPTS_WRITE_TEMPLATE_DEFAULT,
    source_audio_strength: float | None = None,
) -> dict[str, Any]:
    """クリップチェーン生成ジョブを登録します（POST /generate/chain）。

    現在選択中のベースモデル（LTX 2.3 / LTX 2.5 など）が対応していない機能を
    使うと 422 FEATURE_UNSUPPORTED になります。どの機能が使えないかは
    ``list_models`` の ``base_models[].unsupported_features`` を見てください。
    **LTX 2.5 では、連結生成そのもの（複数クリップを1本に繋ぐ本体の動作）に
    加えて、``source_video_id``（V2V継続）と ``source_audio_id``（A2V。長尺
    A2V＝複数クリップにまたがる音声も含みます）、``loras``（スタイルLoRA・
    制御系IC-LoRA）と ``reference_video_id``（参照動画。長尺IC-LoRA＝複数
    クリップにまたがる参照動画も含みます）も使えます**。
    **``end_source_video_id`` / ``end_source_image_id``（素材（末尾））と
    ``retake_video_id``（撮り直し）も LTX 2.5 で使えます**——``submit_chain``
    のモードは LTX 2.5 でもすべて通ります（幾何・受理範囲・``metadata.json`` の
    ``end_source`` ブロックはいずれも LTX 2.3 と同一です）。
    **``nag_enabled``（ネガティブプロンプト。NAG と VSF）も LTX 2.5 の連結生成
    で使えます**（``negative_prompt`` / ``nag_scale`` / ``nag_tau`` /
    ``nag_alpha`` / ``neg_method`` / ``vsf_scale`` も同時に効きます。
    連結生成では1本の ``negative_prompt`` が全クリップ・全ステージに効きます）。
    ただし次の引数は使えず、既定値以外にすると 422 FEATURE_UNSUPPORTED に
    なります: ``vae_mode``。これを使いたい場合は ``load_pipeline``
    で LTX 2.3 に切り替えてください。MiniMax H3 専用の ``pi_h3`` も、
    ``"off"`` 以外にすると LTX 2.3 / LTX 2.5 の両方で 422 FEATURE_UNSUPPORTED です
    （``sol_vae=True``・``spark_h3=True``・``keep_reference_latents=True``・``te_combined_read=True``・
    ``latent_anchor=True``・``vram16_mode=True`` も同じです）。
    **``keep_resident`` は LTX 2.5 の連結生成でも使えます**（既定off。2.5 が
    常駐させるのはテキストエンコーダの重み1つだけです）。
    ``keep_resident_embeddings``（埋め込み処理器のジョブ間常駐）は
    **LTX 2.5 専用**で、連結生成でも使えます（既定off）。**これは向きが逆で、
    LTX 2.5 以外（LTX 2.3・MiniMax H3）を選んでいるときに true を送ると 422
    FEATURE_UNSUPPORTED になります（LTX 2.3 と MiniMax H3 で使えない機能です）。**
    **``attention_backend``（SageAttention）も LTX 2.5 の連結生成で使えます**
    （既定は ``"sage"``。チェーンの全クリップ・全ステージへ一律に効きます。
    速さは動画の大きさに強く依存し、1280x768・2クリップ×121フレームで約1.10倍、
    512x320 級では効かないか、かえって遅くなることがあります。LTX 2.5 の実測。
    記録は ``Docs/VERIFICATION_LOG.md`` §77）。**ただし ``"sage"`` と ``"sdpa"``
    では同じシードでも生成結果の細部が違います。** エコーはチェーン全体の畳み込み
    で、どこか1回でも降格すれば ``"sage->sdpa"`` になります。

    **MiniMax H3 でも連結生成が使えます**。前の
    クリップの末尾 ``overlap_pixel_frames`` フレーム（5 / 22 / 39。省略で 22）を
    次のクリップの先頭に引き継ぎます。各クリップの ``num_frames`` は 17n+5 で、
    1 本目は 22 以上（重なりが 39 のときは 39 以上）・2 本目以降は重なり＋17 以上、
    幅と高さは 32 の倍数、``frame_rate`` は 24 です。
    ステップ数と shift（``constraints.sampling`` があるベースモデル＝MiniMax H3）:
    ``num_inference_steps`` / ``shift_video`` / ``shift_audio`` は省略（``None``）
    すると送らず、ベースモデルの既定値になります（H3 は 20 / 12 / 3。範囲は
    ``list_models`` の ``constraints.sampling``）。連結の全クリップに同じ値が効きます。
    Turbo LoRA の 4 ステップなどはここで指定します。``pi_h3`` を ``"off"`` 以外に
    したときは、選択の値（4steps と v15_4steps は 4・12・3、2steps と v15_2steps は
    2・12・3）で動きます。
    LTX ではステップ数は distilled の 8 に固定で、8 以外を送ると 422、shift は
    LTX には無い概念で、送っても無視されます。``overlap_frames`` /
    ``overlap_strength`` / ``stage2_window`` / ``chunked_upsample`` は H3 では無視されます
    （H3 の重なりは ``overlap_pixel_frames``。LTX では逆に 422 FEATURE_UNSUPPORTED）。
    ``clips[i].conditioning_images``（キーフレーム）は H3 でも使えます（``strength``
    は指定しない。指定すると 422 FEATURE_UNSUPPORTED の ``keyframe_strength``）。
    ``source_video_id``（V2V）も使えます（引き継ぐフレーム数 ``source_video_context_frames``
    は 22 / 39 / 56 / 73 で、省略すると 22。それ以外は 422。入力動画があればクリップ 0 は
    引き継ぎ＋17 以上で、1 本でも可）。
    ``nag_enabled`` は H3 の連結でも ``neg_method="vsf"`` なら使えます（既定の
    ``"nag"`` は 422 FEATURE_UNSUPPORTED）。``end_source_*``・``reference_video_id``
    などは H3 では 422 FEATURE_UNSUPPORTED です（A2V は下の「V2V / A2V」の節）。
    **参照素材（Ref2VA）は ``clips[i].references`` にクリップごとに書きます**
    （形と使い方は ``submit_generate`` の「参照素材からの生成」の節。H3 専用で、
    LTX ではいずれかのクリップに書くと 422 FEATURE_UNSUPPORTED）。各クリップの
    ``references`` は**そのクリップだけ**に効き、本数の上限と ``slot`` の範囲の
    検査もクリップごとです（連結全体の合計ではありません。違反の ``msg`` には
    ``clips[i]: `` が付きます）。**全クリップで同じ素材を使うときは、各クリップの
    ``references`` に同じ ``id`` を書いてください**（アップロードは 1 回でよく、
    専用の切り替えはありません）。参照の読み込みの失敗は、そのクリップの番で
    ジョブの失敗になります。

    複数クリップを1本の連続した動画に合成します（クリップ間はlatentレベルで
    継ぎ目なく繋がります――ピクセル領域での結合ではありません）。同時に実行
    できるジョブは1本だけです。既にジョブが進行中の場合は
    409 JOB_BUSY のエラーになります。
    モデルの読み込み中は 409 PIPELINE_LOADING になります（読み込みが
    終わってから呼び直してください）。このツールもジョブを「登録」するだけで
    完了を待ちません（``wait_for_job`` で確認してください）。

    クリップ数の下限:
      * ``source_video_id`` / ``source_audio_id`` / ``reference_video_id`` /
        ``retake_video_id`` / ``end_source_video_id`` / ``end_source_image_id``
        のどれも指定しない通常のチェーンは、``clips`` が2件以上必要です
        （1クリップなら submit_generate と同じなので）。
      * A2V（``source_audio_id`` 指定）は、LTX は ``clips`` が **1〜24件**、MiniMax H3 は
        **2〜24件**（H3 の 1 クリップの A2V は ``submit_generate`` の ``source_audio_id``）。
        アップロードした音声1本がチェーン全体の時間軸を受け持ちます（長尺A2V）。
      * V2V継続（``source_video_id`` 指定）は1クリップ以上（アップロード動画
        の末尾がクリップ0の先頭として凍結されるため、1クリップでも成立します）。
      * ``reference_video_id``（制御系IC-LoRA）を使うチェーンは、**1〜24
        クリップ** に対応します。長い参照動画1本をサーバー側が
        各クリップのstage-1区間へ自動スライスして注入し、参照が足りない
        区間は参照なしで生成されます。``source_video_id`` とは排他です。
        例外として、深度（depth）系の制御アダプタは2クリップ以上の
        チェーンでは非対応（422 ``LORA_DEPTH_CHAIN_UNSUPPORTED``。depthの
        前処理はチェーン全体分の参照を一括処理する設計のため）。
      * 撮り直し（``retake_video_id`` 指定）は **``clips`` がちょうど1件**
        です（そのクリップ自身が作り直す窓だからです）。

    V2V / A2V:
      * ``source_video_id`` と ``source_audio_id`` は同時に指定できません
        （このツールがPOST前にエラーにします）。
      * ``source_video_id`` を使う場合、アップロード動画の末尾
        ``source_video_context_frames`` フレーム（省略で系統の既定。LTX は 8n+1 で
        73、H3 は 22 / 39 / 56 / 73 で 22）がクリップ0の先頭として凍結されます。クリップ0には
        ``conditioning_images`` を同時指定できません（先頭が既に元動画で埋まっているため）。
      * ``source_audio_id`` を使う場合、アップロード音声に映像が同期するよう
        生成されます。``conditioning_images`` とは併用でき、撮り直し
        （``retake_video_id``）とは併用できません（422）。
      * **MiniMax H3**（``list_models`` の ``constraints.chain.source_audio`` がある
        ベースモデル）では、``source_audio_id`` を最上位では送らず、自分の ``source_audio``
        を持たないクリップへ同じ ID と開始位置 ``offset_frames`` で配ります（S_0=0、
        S_i=S_(i−1)+F_(i−1)−重なり。F は ``num_frames``、重なりは
        ``overlap_pixel_frames``、省略なら 22。強さは ``source_audio_strength``）。
        音声は連結全体（ΣF−重なり×(クリップ数−1) フレーム、24fps）以上の長さが要り、
        足りないと 422 SOURCE_AUDIO_TOO_SHORT（``clips[i].source_audio:`` で始まる文）。
        クリップの長さは呼び出し側が音声に合わせてください。
      * ``clips[i].source_audio``（``{audio_id, strength, offset_frames}``。H3 専用、LTX は
        422 FEATURE_UNSUPPORTED）はそのクリップだけの音声で、配る音声より優先されます。
        ``strength``（0〜1、省略で 0.5）は連結では 1.0 でも元の波形は付かず、
        ``offset_frames`` はその音声のどこから使うか（省略で 0）。``source_video_id``・
        ``retake_video_id`` とは併用できません（422）。
      * ``conditioning_images`` はどのクリップにも置けます。``frame_idx`` は
        そのクリップの先頭から数えます。クリップ1以降の先頭は前のクリップと
        重なるので、置けるのはその後ろからです（最初の位置は、LTX が
        8×``overlap_frames``−7 で既定 17、H3 が ``overlap_pixel_frames`` で
        既定 22）。それより前の ``frame_idx``（省略時の 0 も）は、その最初の
        位置へ寄せられます。逆順Chained（下の項）では、最後以外のクリップの
        末尾も次のクリップの冒頭を引き継ぐので、そこに近い画像は効きが
        弱くなります。
      * ``end_source_video_id`` / ``end_source_image_id``（素材（末尾））は
        **クリップが何件でも使えます**。指定した素材の
        先頭 ``end_source_context_frames`` フレーム（8の倍数。既定の8は
        操作パネルが送る値で、実機比較で最良でした——錨が長いほど窓を素材の
        再現に費やし、生成の創造性が下がります）が最後のクリップの末尾フレームとして
        凍結されます。素材は ``end_source_context_frames + 1`` フレーム以上
        必要です（因果VAEのプライマ1枚分）。
        **クリップが1件のときは窓内モードで、生成は1つのデノイズ窓の中で
        その素材へ到達するように行われます（推奨）**。**2件以上で
        ``source_video_id`` を併用しないときは
        逆順Chainedで、最後のクリップから順に生成し、各クリップは1つ後ろの
        クリップの冒頭を自分の末尾として引き継ぎます（継ぎ目の強さは
        ``overlap_strength`` が正順と同じように効きます。受理されますが
        推奨外です**——オーナーの目視・試聴で、クリップの境目・末尾（錨
        直前）に映像のモーフや音楽の不統一といった品質劣化が出ることが
        確認されており、これは仕様として許容しています
        （``Docs/VERIFICATION_LOG.md`` §64.7 / §65.8）。品質を重視して
        複数クリップを終端付きで繋ぎたい場合は、end_source をクリップ1件
        ずつ使い、生成物を次の素材にして過去へ遡って生成する手動リレーが
        実用的な回避策です。**この推奨外の逆順Chainedは、LTX 2.5 では音声の
        継ぎ目がさらに悪くなります**（同一の依頼・素材・解析器で、LTX 2.3 は
        6箇所とも連続、LTX 2.5 は 4/6 が不連続。映像側は 2.5 でも 6/6 連続です。
        記録は ``Docs/VERIFICATION_LOG.md`` §78.9）。**推奨のクリップ1件（窓内
        モード）には影響しません。**
        **出力の長さはどちらの場合もクリップの合計**であって、素材の分だけ
        伸びることはありません。
        ``retake_video_id`` / ``source_audio_id`` / ``reference_video_id``
        とは排他です。``source_video_id`` との併用はクリップ何件でも受理され
        ます。**1件のとき**は頭と尾の両方を固定して補間する構図（窓内モード）。
        **2件以上のとき**はブリッジモードで、クリップは通常どおり正順に生成
        され、最後のクリップだけが両側で条件付けされます（冒頭＝1つ前の
        クリップからののりしろ、末尾＝素材（末尾）の凍結フレーム）。内容の
        似ている2本の動画の間の欠落区間を補完する用途です。2本の内容が離れて
        いると最後のクリップ内でクロスフェードや不自然なモーフが起きますが、
        これは仕様として許容しています。**なおこの組み合わせは実験的な機能で、
        最後のクリップを長くすると映像がほぼ静止する時間が出ることがあります。**
      * ``end_source_strength``（既定1.0）は1.0で素材どおりに終わります
        （既定）。下げるとStage-1での素材へのなじみ方が緩くなりますが、
        Stage-2で改めて固定されるため最終フレームは常に素材どおりになり
        ます。

    Stage-2 の窓（``stage2_window``、既定 ``"standard"``）:
      * Stage-2（仕上げ）を時間方向に何潜在フレームずつの窓で処理するかの
        名前です。``standard``＝潜在22、``high_resolution``＝潜在19、
        ``w25``〜``w61``＝名前の数字がそのまま潜在フレーム数（名前と数の
        正本は ``chain_math.STAGE2_WINDOW_PRESETS``）。
        ``full_length`` はA2V 1クリップ専用（タイムライン全体を1窓で処理）
        で、クリップ1本＋``source_audio_id`` が必須です（撮り直しとは排他）。
      * 窓が広いほど継ぎ目が減りますが、1窓あたりのトークン数が増えてVRAMの
        快適上限に近づきます。窓ごとの目安解像度はMCPからは取れません
        （WebUIのラベルか ``Docs/COMFORT_LIMIT_TABLE.md`` 第 1 節〔線〕と
        第 12.1 節〔窓ごとの目安解像度の式〕を参照）。
      * 撮り直しの窓長上限は ``8×潜在フレーム数−7``（standard 169・
        high_resolution 145・w61 481）で、``source_video_context_frames``
        の上限も窓で変わります（high_resolution では137）。
      * 48fpsでは奇数段（w25・w31・…・w61）の多タイル構成はほとんどが422で
        断られます（条件は 200×送り÷fps が整数）。

    撮り直し（Retake、既存クリップの「まん中」だけ作り直す時間方向の
    inpainting）:
      * ``retake_video_id``（``upload_video`` で取得したID）を指定すると
        撮り直しになります。サーバーは元動画から窓
        ``[retake_window_start_sec, retake_window_start_sec + 窓長)`` を
        フレーム単位で切り出し、その窓**だけ**をエンジンへ渡します。
      * **窓長を決めるのは ``clips[0].num_frames`` ただ1つです**——長さを表す
        第2の引数は意図的に存在しません（食い違いを作らないため）。
        受理される範囲は **[73, 上限] フレーム**で、上限は ``stage2_window``
        で変わります（上の「Stage-2 の窓」の節を参照）。``get_config`` の
        ``limits.retake_window_max_frames`` は LTX の既定窓（standard）の値です。
        H3 の窓は ``limits.retake_window_min_frames``（73）から
        ``list_models`` の ``constraints.num_frames.max``（481）までです。
        ``clips`` はちょうど1件にしてください。
      * ``retake_window_start_sec`` は**必須**です（0以上の秒数）。
        ``retake_video_id`` を指定して ``retake_window_start_sec`` を省略すると、
        このツールがPOST前にエラーにします。
      * **窓の開始秒を決める下調べには ``upload_video(file_path, max_frames=...)``
        を使ってください**——``max_frames`` を渡したときだけ、保存された動画の
        ``frame_count`` と ``fps`` が実測されて返ります（``max_frames`` は
        「先頭Nフレームだけ残す」引数でもあるので、測るだけのときは元の尺より
        確実に大きい値を渡してください）。
      * ``retake_head_px`` と ``retake_tail_px`` は、窓の前後で凍結したまま
        残す「糊しろ」のフレーム数です。**指定しなければ送らず、サーバーが
        系統ごとの既定を使います**（LTX は 25/24、H3 は 22）。
      * 系統ごとの違い:
        - **LTX（2.3 / 2.5）**: 窓長は **8n+1**・[73, 上限]（上限は
          ``stage2_window`` で変わる）。糊しろは ``retake_head_px`` が 8n+1、
          ``retake_tail_px`` が 8の倍数（既定25/24）——映像VAEが因果的で、窓の
          両端が別の潜在グリッドに乗るためです。**既定の25/24は較正済みの
          推奨値であり、広くすれば良いというものではありません**（49/48は
          音声の継ぎ目をむしろ弱めることが実測されています）。
          ``retake_audio_strength`` を指定すると422です。
        - **MiniMax H3**: 窓長は **17n+5**・[73, 481]（``list_models`` の
          ``constraints.num_frames.max`` が481）。糊しろは **22固定**で、
          ``retake_head_px`` / ``retake_tail_px`` は指定しません（22以外を
          指定すると422）。音声は ``retake_audio_strength``（0〜1、既定0.5）で
          決まります——0で窓の真ん中の音声を作り直し、1.0で元の波形を
          そのまま使い戻します（頭と尾の糊しろは常に元の音声で固定）。
          音声トラックの無い動画を撮り直すときは ``retake_audio_strength=0``
          を明示してください（省略すると既定0.5が書き戻され、元の音声が
          無いので422 ``RETAKE_VIDEO_NO_AUDIO``）。
          ``retake_regenerate_audio=False`` はH3では422です（代わりに
          ``retake_audio_strength=1.0``）。
      * 納品されるmp4は**窓まるごと**で、糊しろはトリムされていません。この
        糊しろが、タイムライン上で元動画へ重ね直すための「のりしろ」であり、
        品質の継ぎ目を編集点ではなく窓の外側の縁へ追い出す仕組みです。
      * ``retake_regenerate_audio`` を False にすると、窓の**元の波形**を
        そのまま使い戻します（ボコーダをスキップします。LTX のみ。H3では422）。
        この場合、元動画に音声トラックが実際に無いと422
        ``RETAKE_VIDEO_NO_AUDIO`` で拒否されます。
      * ``source_video_id`` / ``source_audio_id`` / ``reference_video_id`` /
        ``end_source_video_id`` / ``end_source_image_id`` /
        ``clips[0].conditioning_images`` とは**すべて排他**です（いずれも1本の
        クリップの端を取り合うため）。
      * ネガティブプロンプトの引数（``nag_enabled`` ほか）とは併用できます。
      * プロンプト: LTX 2.3 / LTX 2.5 の Retake は ``prompt=""``（空文字列）を
        許可します。MiniMax H3 では空文字列・空白のみ不可（422）です。

    Latent anchor（MiniMax H3 の連結の色調補正。``latent_anchor*`` の引数の正本）:
      * Latent anchor は、連結するクリップが増えると濃くなっていく色調（コントラスト・
        彩度）を補正します。2 本目以降のクリップで新しく作った部分をクリップ 1 の色調
        （基準区間の平均と標準偏差）へ寄せ、出力にも次のクリップへの引き継ぎにも使います
        （継ぎ目の強さ 0 から ``latent_anchor_ramp_end_frame`` で最大）。
      * **ふつうは ``latent_anchor`` を省略でかまいません。** 省略すると、MiniMax H3 で
        クリップが 2 つ以上かつ ``pi_h3="off"`` ならオン、それ以外は自動でオフです
        （操作パネルの既定（オン）と同じ。確かめられなかったときはオフで登録し、戻り値の
        ``note`` に書きます）。切るには ``False``。``True`` は常にオンの指定で、使えない
        条件では 422 です（LTX は FEATURE_UNSUPPORTED、pi-H3・撮り直し・クリップが 1 つは
        VALIDATION_ERROR）。
      * **オンにすると出力が変わります**（細部が少し甘くなることや、場面転換など内容が変わることがあります）。
      * オンのとき、強さと 2 つの上限は必ず、3 つのフレーム番号は指定したときだけ
        送ります（オフならどの値も送りません）。範囲と既定値は ``list_models`` の
        ``constraints.chain.latent_anchor`` が正本で、範囲はサーバーが検査します。
      * V2V（``source_video_id``）でも使えます。クリップ 1 の先頭の引き継いだフレームは
        入力動画の末尾そのものなので、基準区間に含めても基準には使いません（その次の
        フレーム以降を使う）。基準区間は引き継ぎより後ろで終わらせてください（422）。
      * 使った値（省略した値はサーバーが決めた値）はメタデータの ``request.latent_anchor``
        に、補正の記録は ``h3.latent_anchor``（全体）と ``h3.clips[i].latent_anchor``
        （2 本目以降のクリップごと。上限が効いたチャンネル数を含みます）に残ります。強さ 0、
        または上限が両方 0 のときは何も変わらず、``h3.latent_anchor.applied`` が ``false``。

    その他:
      * ``loras`` はチェーン全体・全ステージに一律で効きます（クリップごとの
        強度指定はありません）。
      * ``chunked_upsample``（既定True、操作パネルの既定と同じ）は、アップ
        サンプル処理をチャンク分割してVRAM使用量を平坦化します（長尺・高解像
        度チェーンでのOOM回避）。常に明示的に送信します。

    Args:
        prompt: チェーン全体の共通プロンプト（必須引数。全クリップと Stage-2 に
            使われる。LTX 2.3 / LTX 2.5 の Retake のみ ``""`` 可。通常チェーンおよび
            MiniMax H3 全機能では空不可、MiniMax H3 では空白のみも 422）。各クリップの
            ``prompt`` を指定すると、共通プロンプトの後ろに半角スペース1つで追記される。
        clips: クリップごとの指定（``num_frames`` は LTX の場合 8n+1・9〜481
            で、省略時は49。H3 は上の段落。``prompt`` / ``conditioning_images`` /
            ``references`` / ``source_audio`` は省略可）。
            ``prompt`` が省略・空・空白だけのクリップは共通プロンプトだけ
            を使う。指定した ``prompt`` は Stage-1（クリップごとの生成）に
            だけ効き、Stage-2（全体の仕上げ）は共通プロンプトだけを使う。
        negative_prompt, nag_enabled, nag_scale, nag_tau, nag_alpha:
            submit_generate と同じ意味（チェーン全体・全ステージ共通）。
        neg_method, vsf_scale: submit_generate と同じ意味
            （``nag_enabled=True`` のときのみ意味を持ち、チェーン全体・全
            ステージ共通で効く）。
        width, height: 生成解像度（LTX の場合 64の倍数、参照動画使用時は128の
            倍数。MiniMax H3 では 32 の倍数）。
        crop_width, crop_height: 最終出力のクロップサイズ（両方指定 or 両方
            省略）。
        frame_rate: フレームレート。1〜60の範囲内なら**整数へ四捨五入して**
            送る（29.97→30、23.976→24。``_snap_frame_rate`` 参照）。範囲外の
            値は丸めずそのまま送るのでサーバーが422で弾く。
        seed: 乱数シード（-1でランダム）。
        overlap_frames: クリップ間の重なり潜在フレーム数（LTX の場合 1〜8）。
            MiniMax H3 では無視される（H3 の重なりは ``overlap_pixel_frames``。
            ``overlap_strength`` も同じく無視される）。
        overlap_strength: 重なり部分の強度（0〜1）。
        overlap_pixel_frames: MiniMax H3 のクリップ間の重なり（フレーム数）。
            5 / 22 / 39 のどれか。省略すると送らず 22（推奨）。撮り直しでは 22 だけ。
            LTX で指定すると 422 FEATURE_UNSUPPORTED。
        source_video_id: V2V継続元の動画ID（``upload_video`` で取得）。
        source_video_context_frames: 元動画から凍結するフレーム数（LTX は
            8n+1。MiniMax H3 は 22 / 39 / 56 / 73）。省略で送らず系統の既定（LTX 73・H3 22）。
            ``source_video_id`` なしで指定すると POST 前にエラー。
        source_audio_id: A2V駆動音声のID（``upload_audio`` で取得。H3 では自分の音声を
            持たないクリップへ配る。上の「V2V / A2V」の節）。
        loras: 適用するIC-LoRAアダプタのリスト。各要素の ``audio_strength``
            は映像軸（``strength``。0〜2）とは独立した音声軸の適用強度（省略可、
            0〜2）。省略時は音声側も ``strength`` に追従。0は
            音声側の重みを一切適用しない（style LoRAが生成音声を壊す事例
            への対処）。``strength`` の0は映像側の重みを一切適用しない。
        reference_video_id: 制御系IC-LoRA用の参照動画ID（``upload_video`` で
            取得。1〜24クリップに対応。上の「クリップ数の下限」の節を参照）。
        conditioning_attention_strength: 制御系IC-LoRAの追従の強さ（0〜1）。
        reference_video_strength: 参照動画の条件付け強度（0〜1）。
        chunked_upsample: アップサンプルのチャンク分割（既定True）。
        attention_backend: attentionの実装（``"sage"``（既定）または
            ``"sdpa"``）。``"sage"`` はサーバーで SageAttention を使える
            場合のみ有効で、使えないときはサーバーが自動的に ``"sdpa"`` へ降格
            して完走します。**同一シードでも ``"sage"`` と ``"sdpa"`` では生成結果の
            細部が違います**（数値精度が異なるため）。利用可否は
            ``backend_status`` の ``acceleration.sage_available`` で確認で
            きます。実際に使われた方式はジョブ完了後のメタデータの
            ``attention_used`` に記録されます（チェーン全体・全ステージ共通）。
        block_swap_prefetch: submit_generate と同じ意味（既定on。offにすると
            同期スワップになります。チェーン全体・全ステージ共通で
            効きます。生成結果はオン/オフどちらでも同一です）。
        keep_resident: submit_generate と同じ意味（**既定off・メモリ64GB以上
            推奨**。生成結果は変わりません。チェーンでも1つの設定がチェーン
            全体に効きます——骨格キャッシュはジョブ単位ではなくワーカー単位で
            持つためです）。LTX 2.5 では常駐するのがテキストエンコーダの重み
            1つだけ（約7.7GiB）で、その構築はジョブあたり1回です（実測で
            2本目の連結生成が 35.17秒→30.13秒。記録は
            ``Docs/VERIFICATION_LOG.md`` §76）。
        keep_resident_embeddings: submit_generate と同じ意味（**LTX 2.5 専用・
            既定off**。生成結果は変わりません。チェーンでも1つの設定がチェーン
            全体に効き、埋め込み処理器の構築はジョブあたり1回です。**LTX 2.3・
            MiniMax H3 で true にすると 422 になります**）。
        fused_gguf_dequant_kernel: submit_generate と同じ意味（**既定on**。
            生成結果は変わりません＝純 PyTorch 実装とビット一致。実行できない
            環境では黙って純 PyTorch 実装へ降格します。チェーン全体・全ステージ
            共通で効きます）。
        vae_mode: submit_generate と同じ意味（``"default"``（既定）または
            ``"prune_vaed"``。枝刈り版は映像の復元が速くなる代わりに**出力品質
            がわずかに低下する可能性があります**。**既定は ``"default"`` で、
            既定のままなら標準のデコーダで復元します**（キーは送りません）。
            チェーン全体・全クリップ・全ステージ共通で効きます。結果は
            ``vae_mode_used`` に記録されます）。
            **LTX 2.5 と MiniMax H3 では既定以外（``"prune_vaed"``）にすると422になります。
            ``vae_mode_used`` は LTX 2.5 でも記録され、値はそのジョブが読み込んだ
            デコーダの実名（``"conv"`` または ``"diff"``）になります**（語彙の正本
            は仕様書 ``Videomni_Backend_Specification.md`` §6.6）。
        end_source_video_id: 末尾を凍結する素材の動画ID（``upload_video`` で
            取得）。``end_source_image_id`` とは同時に指定できません。
        end_source_image_id: 末尾を凍結する素材の画像ID（``upload_image`` で
            取得）。``end_source_video_id`` とは同時に指定できません。
        end_source_context_frames: 素材の先頭から凍結するフレーム数（8の
            倍数。既定8＝操作パネルが送る値。実機比較で最良で、錨が長いほど
            素材の再現に窓を費やし、創造性が下がる）。素材（末尾）の ID なしで
            既定以外を指定すると POST 前にエラー（``end_source_strength`` も同じ）。
        end_source_strength: 素材（末尾）の固定強度（0〜1、既定1.0）。
            1.0＝素材どおりに終わる（既定）。下げるとStage-1での素材への
            なじみ方が緩くなりますが、Stage-2で改めて固定されるため最終
            フレームは常に素材どおりになります。
        retake_video_id: 撮り直す元動画のID（``upload_video`` で取得）。これを
            指定すると撮り直しになり、``clips`` はちょうど1件・窓長は
            ``clips[0].num_frames`` になります。
        retake_window_start_sec: 作り直す窓の開始秒（0以上）。**``retake_video_id``
            を指定するなら必須**です（省略するとPOST前にエラーになります）。
            ``upload_video(max_frames=...)`` が返す ``frame_count`` / ``fps``
            から算出してください。
        retake_head_px: 窓の先頭で凍結したまま残す糊しろのフレーム数。
            既定はNone（送らない。サーバーが LTX 25 / H3 22 を使う）。
            LTX では**8n+1**。**H3 は22固定で指定しない**（22以外は422）。
            **既定の25/24は較正済みの推奨値で、広げれば良いというものでは
            ありません。**
        retake_tail_px: 窓の末尾で凍結したまま残す糊しろのフレーム数。
            既定はNone（送らない。LTX 24 / H3 22）。LTX では**8の倍数**。
            H3 は22固定で指定しない（22以外は422）。
        retake_regenerate_audio: 窓の音声を作り直すか（既定True）。Falseにすると
            元の波形をそのまま使い戻します（LTX のみ。元動画に音声トラックが
            無いと422 ``RETAKE_VIDEO_NO_AUDIO``。H3 ではFalseが422——代わりに
            ``retake_audio_strength=1.0``）。
        retake_audio_strength: **H3 専用**。窓の真ん中の音声の強さ（0〜1）。
            0で作り直し、1.0で元の波形をそのまま戻します。既定はNone（送らず、
            サーバーの既定0.5）。音声トラックの無い動画では0を明示してください
            （省略すると既定0.5で元の音声が要ると判定され、422
            ``RETAKE_VIDEO_NO_AUDIO``）。範囲の検査はサーバーが行います。
            LTX で指定すると422です。
        embed_mp4_metadata: submit_generate と同じ意味（**既定True**。完成した
            連結動画の ``output.mp4`` に生成条件を書き込みます。既定のままなら
            送信しません）。
        stage2_window: Stage-2 の窓の名前（上の「Stage-2 の窓」の節。既定
            ``"standard"`` のときは送信しません）。
        pi_h3: submit_generate と同じ意味（MiniMax H3 の高速化 pi-H3。
            ``"off"``（既定）・``"4steps"``・``"2steps"``（pi-H3 v1.0）・
            ``"v15_4steps"``・``"v15_2steps"``（pi-H3 v1.5）。**既定のままなら
            キーは送りません。** 連結・V2V・撮り直しの全クリップに 1 つの選択が
            効きます）。**MiniMax H3 専用で、LTX 2.3 / LTX 2.5 で ``"off"`` 以外を
            指定すると 422 FEATURE_UNSUPPORTED になります。** **有効のあいだは
            ``num_inference_steps`` / ``shift_video`` / ``shift_audio`` を省略して
            ください**（選択の値で動きます。4steps と v15_4steps は 4・12・3、
            2steps と v15_2steps は 2・12・3。
            正本は ``list_models`` の ``constraints.pi_h3``。違う値を指定すると
            422）。**Turbo LoRA や Turbo モデルとの
            併用は非推奨です**（断られはしません）。**2steps は品質に課題が
            あります**（細部が潰れたり、収束しきらない靄が残ったりします）。
            先頭に置いた絵から、絵柄や背景が変わることがあります。重みの
            ファイルが無いと 422 MODEL_FILE_MISSING（``install-MiniMaxH3-pi-H3.bat``
            で版を選んで取得します）、本体の重みと合わないと 422 MODEL_INCOMPATIBLE
            です。どの版が導入されているかは ``backend_status`` の
            ``status.pi_h3.available`` で分かります（送る前には確かめません）。
            実際に使われたかは、ジョブ完了後のメタデータの ``pi_h3_used``
            （pi-H3 のジョブにだけ入ります）。
        sol_vae: submit_generate と同じ意味（MiniMax H3 の高速化 Sol-H3-VAE。
            既定の ``False`` ならキーは送りません。連結・V2V・撮り直しの 1 回の
            復号に効きます）。**MiniMax H3 専用で、LTX 2.3 / LTX 2.5 で ``True``
            を指定すると 422 FEATURE_UNSUPPORTED になります。** ``pi_h3`` と
            同時に指定すると 422 VALIDATION_ERROR です。重みが無い、または動画が
            大きすぎる（つないだあとの動画で数えます）ときは、通常の VAE で
            復号し、メタデータの ``sol_vae_used`` が ``"on->off"`` になります
            （生成は完走します。Sol で復号したときは ``"on"``）。
        keep_reference_latents: submit_generate と同じ意味（MiniMax H3 の参照素材の
            符号化結果の保持。既定の ``False`` ならキーは送りません）。参照画像・参照
            動画・参照音声を符号化した結果をワーカーのメインメモリに保持し、同じ
            アップロードの id を使う次の生成と、連結の後ろのクリップで符号化を省きます
            （符号化する範囲、つまり画像は縮小後の大きさ、動画は実際に使うフレーム数、
            音声は実際に使う長さも同じときだけ。違えば符号化し直します）。
            生成結果は変わりません。メインメモリ 64GB 以上を推奨します。参照の無い
            ジョブや、この引数が ``False`` のジョブが来ると、保持した分は消えます。
            **MiniMax H3 専用で、LTX 2.3 / LTX 2.5 で ``True`` を指定すると 422
            FEATURE_UNSUPPORTED になります。**
        num_inference_steps: ステップ数（MiniMax H3 用。省略で送らない＝
            ベースモデルの既定値。H3 は既定 20・範囲 1〜50。LTX は 8 固定で、
            8 以外は 422）。連結の全クリップに 1 つの値が効きます。``pi_h3`` が
            ``"off"`` 以外のときは、この引数と ``shift_video`` / ``shift_audio``
            は省略してください（選択の値で動きます）。
        shift_video: 映像のノイズスケジュールの shift（MiniMax H3 用。省略で
            送らない＝既定値。H3 は既定 12・範囲 1〜20。LTX では無視）。連結の
            全クリップに 1 つの値が効きます。
        shift_audio: 音声のノイズスケジュールの shift（MiniMax H3 用。省略で
            送らない＝既定値。H3 は既定 3・範囲 1〜20。LTX では無視）。連結の
            全クリップに 1 つの値が効きます。
        keep_text_conditioning: submit_generate と同じ意味（テキスト
            エンコーダーの条件付けの保持。MiniMax H3・LTX 2.3・LTX 2.5 で使えます。既定の ``False`` ならキーは送りません）。
            条件付けをワーカーのメインメモリに保持し、入力が同じ次の生成と連結の
            クリップで、テキストエンコーダーの段を省きます。省くのは、入力（プロンプトの
            文字列と、テキストエンコーダーが読む素材）が同じときだけです。Positive と
            Negative は別々に持ちます。生成結果は変わりません。メインメモリを使います。
            この引数が ``False`` のジョブが来ると、保持した分は消えます。
            MiniMax H3 の ``keep_reference_latents`` とは別の機能で、同時に使えます。
            LTX 2.5 は、そのジョブが渡す文字列の並びの全体が同じときだけ使い回します。
        spark_h3: submit_generate と同じ意味（MiniMax H3 の高速化 Spark-H3。既定の
            ``False`` なら、3 つの ``spark_h3*`` のキーはどれも送りません。``True``
            のときだけ 3 つをまとめて送ります）。連結・V2V・撮り直しの全クリップに
            1 つの指定が効き、「フル演算するステップ数」はクリップごとに数え直します。
            **Spark-H3 をオンにすると、オフのときと出力が変わります。**
            **MiniMax H3 専用で、LTX 2.3 / LTX 2.5 で ``True`` を指定すると 422
            FEATURE_UNSUPPORTED になります。** 使えない環境（部品が無い・GPU の
            系統が合わない）、総ステップ数が ``spark_h3_full_steps`` 以下のとき、
            短い動画では、生成は Spark-H3 なしで完走し、メタデータの
            ``spark_h3_used`` が ``"on->off"`` になります（1 クリップでも間引いて
            計算したときは ``"on"``）。使えるかどうかは ``backend_status`` の
            ``status.acceleration.spark_h3_available`` で分かります。
        spark_h3_topk_ratio: submit_generate と同じ意味（「フルで演算する割合」。
            0.01〜0.5・既定 0.2・推奨の範囲は 0.1〜0.2。``spark_h3`` が ``False``
            のときは送りません）。
        spark_h3_full_steps: submit_generate と同じ意味（「フル演算するステップ数」。
            0〜10・既定 2。総ステップ数の 2 割が目安。``spark_h3`` が ``False``
            のときは送りません）。
        te_combined_read: submit_generate と同じ意味（MiniMax H3 のテキスト
            エンコーダーのまとめ読み。既定の ``False`` ならキーは送りません）。
            プロンプトが複数あるとき（連結の各クリップ・ネガティブプロンプト）、
            テキストエンコーダーの 1 回の読み込みでまとめて処理します。生成結果は
            変わりません。実験的な機能で、実機で確かめてあるのは RTX 4070 Ti SUPER
            だけです。**MiniMax H3 専用で、LTX 2.3 / LTX 2.5 で ``True`` を指定すると
            422 FEATURE_UNSUPPORTED になります。**
        latent_anchor: MiniMax H3 の連結の色調補正 Latent anchor。省略（既定。条件が
            合えばオン）／``True``（常にオン）／``False``（オフ）。上の「Latent anchor」の節。
        latent_anchor_strength: 補正の強さ（0〜1.0、既定 1.0。操作パネルは
            0.1 刻み）。クリップ 1 の色調にどれだけ近づけるかです。強くするほど
            細部がボヤけることがあります。
        latent_anchor_ramp_end_frame: なじませ区間。各クリップの先頭から数えた
            フレーム番号（1 始まり）で、補正の強さが最大になる位置です。継ぎ目での
            色調の急変を防ぎます。範囲は O+1〜F−O（O は重なり ``overlap_pixel_frames``、
            F は 2 本目以降で最も短いクリップの長さ。F−O が O+1 未満なら O+1 だけ。
            重なり 22 なら 23〜F−22）。O+1 なら「ランプなし」。
            省略（``None``）すると送らず、サーバーが ``max(O+1, min(70, F−O))`` に
            します。値はエンジンで潜在の刻みに丸められます。
        latent_anchor_start_frame: 色調の基準区間の開始（クリップ 1 のフレーム
            番号、1 始まり）。17m+1（1, 18, 35, …）のどれかです。省略
            （``None``）すると送らず、1 になります。
        latent_anchor_end_frame: 色調の基準区間の終点（クリップ 1 のフレーム
            番号、1 始まりで端を含む）。17 の倍数か、クリップ 1 の最終フレーム
            です。区間は 51 フレーム以上必要で、クリップ 1 が 56 フレーム未満の
            ときは 1〜最終フレーム（クリップ 1 全体）だけを受け付けます。V2V では
            引き継いだフレームより後ろで終わらせてください。省略
            （``None``）すると送らず、クリップ 1 の最終フレームになります。
        latent_anchor_cap_contrast_pct: 補正の上限・濃さ（0〜100%、既定 20）。
            コントラスト・彩度の補正の効きすぎを防ぎます（倍率を 1/(1+p)〜1+p、
            p = 値/100 に収めます）。
        latent_anchor_cap_color_pct: 補正の上限・色味（0〜200%、既定 100）。
            明るさ・色合いの補正の効きすぎを防ぎます（平均のずれを、クリップ 1
            の標準偏差の 値/100 倍までに収めます）。
        vram16_mode: submit_generate と同じ意味（省略で送らず H3 の既定の on）。``clips[i].references``
            に動画があるときは省略（on）のまま（off は系列が約 10 万行を超えると不正なメモリアクセス）。
        dynamic_prompts_enabled, dynamic_prompts_link_seed, dynamic_prompts_write_template:
            submit_generate と同じ意味（共通は連結全体で 1 回、``clips[i].prompt`` は各々展開。
            LTX 2.3 / LTX 2.5 の Retake は空展開を許可、MiniMax H3 は 1 クリップでも空展開に
            なると 422 DYNAMIC_PROMPT_EMPTY）。
        source_audio_strength: **MiniMax H3 専用。** 配る音声の強さ（0〜1、省略で送らず 0.5。
            意味は ``clips[i].source_audio.strength`` と同じ。自分の ``source_audio`` を持つ
            クリップには効かない）。``source_audio_id`` が無い、または有効なベースモデルの
            ``constraints.chain.source_audio`` を確かめられない（LTX を含む）ときは POST 前にエラー。

    Returns:
        job_id, status, created_at, num_clips, next（次に呼ぶべきツールの案内文）。
        ``latent_anchor`` を省略し、条件を確かめられずにオフで登録したときだけ note。
    """
    # 撮り直しのPOST前チェック2本。どちらも「指定が黙って消える / 意図しない値に
    # 化ける」型（既存の CROP_SIZE_INCOMPLETE と同じカテゴリ）に限っている。
    # 幾何条件（8n+1・8の倍数・窓長の範囲）と排他はサーバーの422が正本で、
    # ここに二重の判断を置かない。
    if retake_video_id and retake_window_start_sec is None:
        raise ToolError(
            "RETAKE_WINDOW_START_REQUIRED: retake_video_id を指定する場合は "
            "retake_window_start_sec（作り直す窓の開始秒、0以上）も指定して"
            "ください（既定値はありません）"
        )
    if not retake_video_id and (
        retake_window_start_sec is not None
        or retake_head_px is not None
        or retake_tail_px is not None
        or retake_regenerate_audio != _RETAKE_REGENERATE_AUDIO_DEFAULT
        or retake_audio_strength is not None
    ):
        raise ToolError(
            "RETAKE_ARGS_WITHOUT_VIDEO_ID: retake_window_start_sec / "
            "retake_head_px / retake_tail_px / retake_regenerate_audio / "
            "retake_audio_strength を指定する"
            "には retake_video_id も指定してください（撮り直しでなければ"
            "これらの指定は無視されます）"
        )
    if source_video_id is not None and source_audio_id is not None:
        raise ToolError(
            "SOURCE_XOR_VIOLATION: source_video_id と source_audio_id は同時に"
            "指定できません（V2V継続とA2Vは併用できません）"
        )
    if end_source_video_id is not None and end_source_image_id is not None:
        raise ToolError(
            "END_SOURCE_XOR_VIOLATION: end_source_video_id と "
            "end_source_image_id は同時に指定できません"
        )
    if (crop_width is None) != (crop_height is None):
        raise ToolError(
            "CROP_SIZE_INCOMPLETE: crop_width と crop_height は両方指定するか、"
            "両方省略してください"
        )
    # The same type as submit_generate's (D30): a strength alone names no audio.
    if source_audio_strength is not None and source_audio_id is None:
        raise ToolError(
            "SOURCE_AUDIO_ID_REQUIRED: source_audio_strength を指定するには "
            "source_audio_id も指定してください（強度だけでは音声が決まらず、"
            "指定が無視されます。クリップ自身の音声の強さは clips[i].source_audio.strength）"
        )
    if source_video_context_frames is not None and source_video_id is None:
        raise ToolError(
            "SOURCE_VIDEO_ID_REQUIRED: source_video_context_frames を指定するには "
            "source_video_id も指定してください（フレーム数だけでは元動画が決まらず、"
            "指定が無視されます）"
        )
    if (
        end_source_video_id is None
        and end_source_image_id is None
        and (
            end_source_context_frames != END_SOURCE_CONTEXT_FRAMES
            or end_source_strength != _END_SOURCE_STRENGTH_DEFAULT
        )
    ):
        raise ToolError(
            "END_SOURCE_ID_REQUIRED: end_source_context_frames / end_source_strength を"
            "指定するには end_source_video_id か end_source_image_id も指定してください"
            "（末尾の素材が決まらず、これらの指定は無視されます）"
        )

    client = get_client()
    # GET /models, read once and only when something depends on it: the latent
    # anchor's default (None) once the request's own half of the panel's
    # condition holds (pi-H3 off, two clips or more), or a top-level audio that
    # H3 distributes to the clips. An unreadable listing is "no key".
    anchor_by_default = latent_anchor is None and pi_h3 == "off" and len(clips) >= 2
    served_chain: dict[str, Any] | None = None
    if anchor_by_default or source_audio_id is not None:
        served_chain = _served_chain(await active_base_model_constraints(client))
    known_chain = served_chain or {}
    distribute_audio = source_audio_id is not None and known_chain.get("source_audio") is not None
    # A strength the request would silently lose (LTX's chain audio has none):
    # refused before the POST, stating only what was found.
    if source_audio_strength is not None and not distribute_audio:
        if served_chain is None:
            raise ToolError(
                "SOURCE_AUDIO_STRENGTH_NOT_SENT: GET /models から有効なベースモデルの "
                "constraints.chain.source_audio を確かめられませんでした（POST していません）。"
                "backend_status と list_models を確かめてから呼び直すか、"
                "source_audio_strength を外してください"
            )
        raise ToolError(
            "SOURCE_AUDIO_STRENGTH_NOT_SENT: list_models の有効なベースモデルの "
            "constraints.chain.source_audio がありません（POST していません）。"
            "source_audio_strength を外して呼び直してください"
        )
    send_anchor = latent_anchor is True or (
        anchor_by_default and known_chain.get("latent_anchor") is not None
    )

    payload: dict[str, Any] = {"prompt": prompt}
    if negative_prompt:
        payload["negative_prompt"] = negative_prompt
    payload["width"] = width
    payload["height"] = height
    if crop_width is not None and crop_height is not None:
        payload["crop_output"] = {"width": crop_width, "height": crop_height}
    payload["frame_rate"] = _snap_frame_rate(frame_rate)
    payload["seed"] = seed
    # num_inference_steps / shift_*: same rule as submit_generate (sent only
    # when not None; no truthiness test, 0 must reach the server's 422). The
    # API's chain default is 8 and H3 tells "sent" from "omitted", so None must
    # leave the key out (D41).
    if num_inference_steps is not None:
        payload["num_inference_steps"] = num_inference_steps
    if shift_video is not None:
        payload["shift_video"] = shift_video
    if shift_audio is not None:
        payload["shift_audio"] = shift_audio
    # vram16_mode: same rule as submit_generate (None = the base model's own
    # default, on for H3).
    if vram16_mode is not None:
        payload["vram16_mode"] = vram16_mode

    if nag_enabled:
        payload["nag_enabled"] = True
        payload["nag_scale"] = nag_scale
        payload["nag_tau"] = nag_tau
        payload["nag_alpha"] = nag_alpha
        payload["neg_method"] = neg_method
        payload["vsf_scale"] = vsf_scale

    if attention_backend != ATTENTION_BACKEND_DEFAULT:
        payload["attention_backend"] = attention_backend
    # block_swap_prefetch: same "differs from BLOCK_SWAP_PREFETCH_DEFAULT"
    # discipline as submit_generate above — see that comment for why a "send
    # only when True" branch would be unsafe against a True server default.
    if block_swap_prefetch != BLOCK_SWAP_PREFETCH_DEFAULT:
        payload["block_swap_prefetch"] = block_swap_prefetch
    # keep_resident: same rule as submit_generate (sent only when it differs
    # from KEEP_RESIDENT_DEFAULT).
    if keep_resident != KEEP_RESIDENT_DEFAULT:
        payload["keep_resident"] = keep_resident
    # keep_resident_embeddings: same rule as submit_generate, beside it for the
    # same reason (sent only when it differs from
    # KEEP_RESIDENT_EMBEDDINGS_DEFAULT).
    if keep_resident_embeddings != KEEP_RESIDENT_EMBEDDINGS_DEFAULT:
        payload["keep_resident_embeddings"] = keep_resident_embeddings
    # fused_gguf_dequant_kernel: same rule as submit_generate.
    if fused_gguf_dequant_kernel != FUSED_GGUF_DEQUANT_KERNEL_DEFAULT:
        payload["fused_gguf_dequant_kernel"] = fused_gguf_dequant_kernel
    # vae_mode: same rule as submit_generate (compared against the "default"
    # literal), appended after it. Mirrors the chain payload built in
    # gradio_ui/handlers.py's make_chain_handler.
    if vae_mode != "default":
        payload["vae_mode"] = vae_mode
    # embed_mp4_metadata: same rule as submit_generate.
    if embed_mp4_metadata != EMBED_MP4_METADATA_DEFAULT:
        payload["embed_mp4_metadata"] = embed_mp4_metadata
    # pi_h3: same rule as submit_generate (sent only when not "off"; no
    # pre-check, the server's 422 is the source of truth).
    if pi_h3 != "off":
        payload["pi_h3"] = pi_h3
    # sol_vae: same rule as submit_generate (sent only when True).
    if sol_vae:
        payload["sol_vae"] = True
    # keep_reference_latents: same rule as submit_generate (sent only when True).
    if keep_reference_latents:
        payload["keep_reference_latents"] = True
    # keep_text_conditioning: same rule as submit_generate (sent only when True).
    if keep_text_conditioning:
        payload["keep_text_conditioning"] = True
    # spark_h3: same rule as submit_generate (the three keys together, only
    # when True).
    if spark_h3:
        payload["spark_h3"] = True
        payload["spark_h3_topk_ratio"] = spark_h3_topk_ratio
        payload["spark_h3_full_steps"] = spark_h3_full_steps
    # te_combined_read: same rule as submit_generate (sent only when True).
    if te_combined_read:
        payload["te_combined_read"] = True
    # Dynamic Prompts: same rule as submit_generate (nothing while disabled).
    payload.update(
        _dynamic_prompts_fields(
            dynamic_prompts_enabled, dynamic_prompts_link_seed, dynamic_prompts_write_template
        )
    )
    # latent_anchor (MiniMax H3, D46): the nested object when sent — the
    # strength and both caps always, the three frames only when not None (None
    # = the server's default for the clips). True always sends it, False never
    # (D44's rule), None as the operation panel does (latentAnchor.ts: served
    # constraints.chain.latent_anchor, pi-H3 off, two clips or more). No
    # pre-check for True: the ranges, the conflicts (pi-H3, a single clip,
    # retake; V2V is none since D48) and LTX's 422 are the server's (D15 / D22).
    if send_anchor:
        anchor: dict[str, Any] = {
            "strength": latent_anchor_strength,
            "cap_contrast_pct": latent_anchor_cap_contrast_pct,
            "cap_color_pct": latent_anchor_cap_color_pct,
        }
        if latent_anchor_ramp_end_frame is not None:
            anchor["ramp_end_frame"] = latent_anchor_ramp_end_frame
        if latent_anchor_start_frame is not None:
            anchor["anchor_start_frame"] = latent_anchor_start_frame
        if latent_anchor_end_frame is not None:
            anchor["anchor_end_frame"] = latent_anchor_end_frame
        payload["latent_anchor"] = anchor
    # stage2_window: same rule as vae_mode (sent only when it differs from the
    # server default "standard"). No pre-check here: the server's 422 is the
    # single source of truth (full_length shape / V2V context / retake window).
    if stage2_window != "standard":
        payload["stage2_window"] = stage2_window

    payload["overlap_frames"] = overlap_frames
    payload["overlap_strength"] = overlap_strength
    # overlap_pixel_frames only when given (H3's own overlap; None = its default,
    # LTX refuses the field). The choices are the server's 422.
    if overlap_pixel_frames is not None:
        payload["overlap_pixel_frames"] = overlap_pixel_frames
    payload["clips"] = [_serialize_chain_clip(c) for c in clips]
    # MiniMax H3 (served constraints.chain.source_audio): the top-level audio
    # goes to every clip without its own, with the same id and the clip's start
    # S_i on the timeline as offset_frames (the operation panel's distribution,
    # h3ChainAudio.ts); a clip's own audio wins. Never sent top-level there (H3
    # refuses it as a2v).
    if distribute_audio:
        starts = h3_client_math.clip_start_frames(
            [clip.num_frames for clip in clips],
            known_chain["overlap_frames"] if overlap_pixel_frames is None else overlap_pixel_frames,
        )
        for clip_body, start in zip(payload["clips"], starts):
            if "source_audio" not in clip_body:
                distributed: dict[str, Any] = {"audio_id": source_audio_id}
                if source_audio_strength is not None:
                    distributed["strength"] = source_audio_strength
                distributed["offset_frames"] = start
                clip_body["source_audio"] = distributed

    if source_video_id is not None:
        # context_frames only when given: the family's default otherwise (LTX
        # 73; H3 tells an omitted value from an explicit one and writes 22).
        source_video: dict[str, Any] = {"video_id": source_video_id}
        if source_video_context_frames is not None:
            source_video["context_frames"] = source_video_context_frames
        payload["source_video"] = source_video
    if source_audio_id is not None and not distribute_audio:
        payload["source_audio"] = {"audio_id": source_audio_id}
    if end_source_video_id is not None:
        payload["end_source"] = {
            "video_id": end_source_video_id,
            "context_frames": end_source_context_frames,
            "strength": end_source_strength,
        }
    elif end_source_image_id is not None:
        payload["end_source"] = {
            "image_id": end_source_image_id,
            "context_frames": end_source_context_frames,
            "strength": end_source_strength,
        }
    # 撮り直し（設計判断は ``Docs/MCP_SERVER_DESIGN.md`` §2 の D19）。
    # end_source と同型に「使うときだけネストを丸ごと足す」。
    # video_id / window_start_sec / regenerate_audio の3キーは常に入れる。
    # head_px / tail_px / audio_strength は None のとき載せない（系統ごとの
    # 既定はサーバーが決める。LTX の25/24をここで送るとH3では22以外で422）。
    # ``window_start_sec`` が None になるのは ``retake_video_id`` が空文字の
    # ときだけ（サーバーが 422 で断る）。
    if retake_video_id is not None:
        payload["retake"] = {
            "video_id": retake_video_id,
            "window_start_sec": retake_window_start_sec,
            "regenerate_audio": retake_regenerate_audio,
        }
        if retake_head_px is not None:
            payload["retake"]["head_px"] = retake_head_px
        if retake_tail_px is not None:
            payload["retake"]["tail_px"] = retake_tail_px
        if retake_audio_strength is not None:
            payload["retake"]["audio_strength"] = retake_audio_strength

    if loras:
        payload["loras"] = [lora.model_dump(exclude_none=True) for lora in loras]
    if reference_video_id is not None:
        payload["reference_video_id"] = reference_video_id
    if conditioning_attention_strength is not None:
        payload["conditioning_attention_strength"] = conditioning_attention_strength
    if reference_video_strength is not None:
        payload["reference_video_strength"] = reference_video_strength

    # 常に明示送信する（「Noneまたは空は送らない」規約の例外）。このツールの既定は
    # 操作パネルに揃えてあり、API 側の既定（GenerateChainRequest.chunked_upsample）
    # とは違うため、省略するとサーバーの既定が使われてしまう。
    payload["chunked_upsample"] = chunked_upsample

    result = await client.post_json("/generate/chain", json=payload, timeout=_CHAIN_SUBMIT_TIMEOUT)
    response: dict[str, Any] = {
        "job_id": result.get("job_id"),
        "status": result.get("status"),
        "created_at": result.get("created_at"),
        "num_clips": result.get("num_clips"),
        "next": "wait_for_job(job_id) を呼ぶ",
    }
    if anchor_by_default and served_chain is None:
        response["note"] = _LATENT_ANCHOR_UNCHECKED_NOTE
    return response


async def submit_alpha_gen(
    reference_video_id: str,
    num_frames: int,
    window_start_sec: float = 0.0,
    seed: int = -1,
    light_mode: bool = False,
    attention_backend: Literal["sdpa", "sage"] = ATTENTION_BACKEND_DEFAULT,
    block_swap_prefetch: bool = BLOCK_SWAP_PREFETCH_DEFAULT,
    fused_gguf_dequant_kernel: bool = FUSED_GGUF_DEQUANT_KERNEL_DEFAULT,
    keep_resident: bool = KEEP_RESIDENT_DEFAULT,
    keep_resident_embeddings: bool = KEEP_RESIDENT_EMBEDDINGS_DEFAULT,
    keep_text_conditioning: bool = False,
) -> dict[str, Any]:
    """動画から白黒のアルファマット動画を作るジョブを登録します（POST /generate/alpha）。

    **LTX 2.5 専用**です。LTX 2.5 以外（LTX 2.3・MiniMax H3）を選んでいるときは 422
    FEATURE_UNSUPPORTED になります（``load_pipeline(base_model="LTX25")`` で
    切り替えてください）。白＝不透明・黒＝透明・灰＝半透明のマットを、
    元動画と同じ寸法・同じフレーム数で返します。

    プロンプト・LoRA・強さはサーバーが固定します（プロンプトは空、
    ``alpha-gen`` という IC-LoRA を強さ 1.0 で使います）。**``alpha-gen`` が
    バックエンドに登録されていない環境では 404 LORA_NOT_FOUND になる**ので、
    事前に ``list_loras`` で存在を確認してください。

    元動画は ``upload_video`` で取得した ``reference_video_id`` で渡します。
    サーバーが元動画の寸法と fps を測り、``window_start_sec`` から
    ``num_frames`` フレームを**元動画の fps のまま（変換なし）**切り出して
    生成します。マットも元動画と同じ fps で書き出すので、固定フレームレートの
    素材なら元動画とコマがずれません（可変フレームレートの素材は対象外です）。
    fps を指定する引数はありません。元動画の縦横はどちらも偶数・256px 以上
    （1 段原寸モードではさらに 4096px 以下）、fps は整数に丸めて 1〜60 が
    必要です。

    既定は **1 段原寸モード**（``light_mode=False``）で、縮小はしません。
    快適上限を超えると遅くなるだけです（速く作りたいときは ``num_frames`` を
    減らすか、解像度の小さい元動画を渡してください）。``light_mode=True`` にすると既存の
    2 段の経路（軽量モード）で生成し、単発の快適上限に収まるまで縦横比を
    保って縮小して、生成後に元の寸法へ戻します。

    出力は 2 本です。``get_job_video_path`` で得られる ``output.mp4``
    （確認用の H.264）と、``get_job_matte_path`` で得られる ``matte.mkv``
    （合成用の劣化しない灰色マット。FFV1）。``save_job_video(which="matte")``
    でマットをコピーできます。同時に実行できるジョブは1本だけです
    （進行中なら 409 JOB_BUSY）。
    モデルの読み込み中は 409 PIPELINE_LOADING になります（読み込みが
    終わってから呼び直してください）。このツールは登録だけを行うので、結果は
    ``wait_for_job`` で待ってください。

    Args:
        reference_video_id: マットを作る元動画（``upload_video`` の video_id）。
        num_frames: フレーム数。8n+1 で 9〜145。
        window_start_sec: 元動画のどこから切り出すか（秒、既定 0）。
        seed: 乱数シード（-1 でランダム）。
        light_mode: True で軽量モード（2 段の経路）。既定 False（1 段原寸）。
        attention_backend / block_swap_prefetch / fused_gguf_dequant_kernel /
        keep_resident / keep_resident_embeddings / keep_text_conditioning:
            ``submit_generate`` の同名の引数と同じ意味・同じ既定です（他のジョブと
            同じ設定を同じ意味で受けるだけ。既定のままなら送信しません）。

    Returns:
        job_id, status, created_at, next（次に呼ぶべきツールの案内文）。
    """
    payload: dict[str, Any] = {
        "reference_video_id": reference_video_id,
        "num_frames": num_frames,
        "window_start_sec": window_start_sec,
        "seed": seed,
        "light_mode": light_mode,
    }
    # The pass-through Acceleration / residency fields follow submit_generate's
    # rule: sent ONLY when they differ from the server's own default constant.
    if attention_backend != ATTENTION_BACKEND_DEFAULT:
        payload["attention_backend"] = attention_backend
    if block_swap_prefetch != BLOCK_SWAP_PREFETCH_DEFAULT:
        payload["block_swap_prefetch"] = block_swap_prefetch
    if fused_gguf_dequant_kernel != FUSED_GGUF_DEQUANT_KERNEL_DEFAULT:
        payload["fused_gguf_dequant_kernel"] = fused_gguf_dequant_kernel
    if keep_resident != KEEP_RESIDENT_DEFAULT:
        payload["keep_resident"] = keep_resident
    if keep_resident_embeddings != KEEP_RESIDENT_EMBEDDINGS_DEFAULT:
        payload["keep_resident_embeddings"] = keep_resident_embeddings
    # keep_text_conditioning: same rule as submit_generate (sent only when True).
    if keep_text_conditioning:
        payload["keep_text_conditioning"] = True

    client = get_client()
    result = await client.post_json(
        "/generate/alpha", json=payload, timeout=_ALPHA_SUBMIT_TIMEOUT
    )
    return {
        "job_id": result.get("job_id"),
        "status": result.get("status"),
        "created_at": result.get("created_at"),
        "next": "wait_for_job(job_id) を呼ぶ",
    }


def register(mcp: FastMCP) -> None:
    mcp.tool()(submit_generate)
    mcp.tool()(submit_chain)
    mcp.tool()(submit_alpha_gen)
