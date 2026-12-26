"""System-level tools: backend reachability, config, and pipeline/model
management (6 tools total).

Note: there is no ``reload_loras`` tool -- ``GET /loras`` already rescans on
every call (``api/loras.py``), so a separate reload tool would be redundant
(``Docs/MCP_SERVER_DESIGN.md`` §4).
"""

from __future__ import annotations

from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP

from mcp_server.client import get_client

_WAIT_SEC_MIN = 5
_WAIT_SEC_MAX = 45


async def backend_status() -> dict[str, Any]:
    """バックエンドの疎通状況を確認します。

    他のどのツールよりも先に呼ぶことを想定しています。バックエンドが起動して
    いない・接続できない場合でも例外を投げず、``reachable: false`` を返します
    （それ以外のツールはエラー時に例外を投げます）。

    Returns:
        reachable: バックエンドに接続できたか。
        base_url: 接続を試みたベースURL（例: http://127.0.0.1:18620）。
        api_key_configured: Bearer認証キーが設定されているか。
        pipeline_load_in_flight: このMCPサーバーがload_pipelineの応答待ち中か。
        status: 接続できた場合のみ、GET /status の内容。主なフィールドは
            ``status.state``（パイプラインの状態。``unloaded`` / ``loading``
            / ``ready`` / ``running`` / ``error``）と ``status.base_model``
            （現在選択中のベースモデルのid。例: ``"LTX23"`` / ``"LTX25"``）。
            ``status.acceleration`` には高速化を使えるかどうかが入ります
            （例: ``sage_available``、MiniMax H3 の Spark-H3 の
            ``spark_h3_available``。使えないときに ``submit_generate`` /
            ``submit_chain`` の ``spark_h3=True`` を送っても断られず、Spark-H3
            なしで完走します）。``status.pi_h3.available`` は、MiniMax H3 の pi-H3 の
            選択（``4steps`` / ``2steps`` / ``v15_4steps`` / ``v15_2steps``）ごとに、
            重みのファイルがあって大きさの下限を満たすかを要求のたびに判定した
            真偽値です（``acceleration`` の中ではありません。ファイルの無い版を
            ``pi_h3`` で送ると、サーバーが 422 MODEL_FILE_MISSING で断ります）。
        error: 接続できなかった場合のみ、エラーの説明。
    """
    client = get_client()
    result: dict[str, Any] = {
        "reachable": False,
        "base_url": client.base_url,
        "api_key_configured": client.api_key_configured,
        "pipeline_load_in_flight": client.pipeline_load_in_flight,
    }
    try:
        status = await client.get_json("/status")
    except Exception as exc:  # noqa: BLE001 -- this tool must NEVER raise
        result["error"] = str(exc)
        return result
    result["reachable"] = True
    result["status"] = status
    return result


async def get_config() -> dict[str, Any]:
    """バックエンドの実効設定を取得します（GET /config）。

    解像度・フレーム数の上限、アップロード可能な拡張子とサイズ、
    ``source_video_context_frames`` / ``end_source_context_frames`` に渡せる範囲など、
    他のツールを呼ぶ前に確認しておくと良い情報が含まれます。

    Returns:
        設定オブジェクト全体（server / model / vram / limits / upload / output
        などのセクション）。``limits.comfort_budgets`` は快適上限（VRAM が
        共有メモリへ溢れない目安）の助言値で、行は重みの種別
        ``weight_class`` で分かれます。MiniMax H3 の系統は行を持たず
        ``single_rows_budget``（DiT に入る総行数の線。超えると VRAM 不足で
        失敗する可能性がある）と、重みの形式ごとにそれを置き換える
        ``single_rows_budget_by_quant_class``（鍵は list_models の
        ``transformer_quant_class``）だけを持ちます。Chained（連結生成）の各クリップにも同じ線を
        当てます（クリップごとの総行数は Single と同じ式）。読み方と経緯は
        ``Docs/COMFORT_LIMIT_TABLE.md`` 第 1 節。
    """
    client = get_client()
    return await client.get_json("/config")


async def list_models() -> dict[str, Any]:
    """選択可能なモデル（transformer / text_encoder / video_vae / audio）を
    カテゴリ別に一覧します（GET /models）。

    各カテゴリに現在有効な名前（active）と選択肢（entries）が含まれます。
    load_pipeline の ``models`` 引数にはここで得られる名前を渡してください。

    ベースモデル（LTX 2.3 / LTX 2.5 など、推論エンジンごと入れ替わる大枠）も
    このツールで確認します。``categories`` は**現在選択中のベースモデルのもの**
    であり、他のベースモデルの選択肢は ``base_models[]`` の各要素が持つ同名の
    ブロックにあります。選択中でないベースモデルのブロックの active は、
    そのベースモデルで最後に読み込んだ名前（load_pipeline に ``base_model``
    だけを渡して切り替えたときに、まず試す名前。一覧に無くなった名前は
    default）です。

    Returns:
        categories: カテゴリ名 -> {default, active, entries} の辞書
            （現在選択中のベースモデルのもの）。
        active_base_model: 現在選択中のベースモデルのid（例: ``"LTX23"``）。
        base_models: 宣言されている全ベースモデルのリスト。主なフィールドは
            ``id``（load_pipeline の ``base_model`` 引数に渡す値）、
            ``display_name``（表示名）、``active``（現在選択中か）、
            ``installed``（全カテゴリの既定ファイルが揃っているか）、
            ``missing_categories``（欠けているカテゴリ名のリスト）、
            ``unsupported_features``（そのベースモデルの推論エンジンが実行
            できない機能名のリスト）、``transformer_weight_class``（有効な
            ベースモデルで選択中の transformer の重みの種別 ``4bit`` /
            ``8bit`` / ``q6k`` / null。快適上限の行の照合に使う。
            ``Docs/COMFORT_LIMIT_TABLE.md`` 第 1 節参照）、
            ``transformer_role``（有効なベースモデルで選択中の transformer が
            既知の配布物のどれか。MiniMax H3 の ``fl2va`` / ``ref2va`` / null。
            読み込みの成功時にファイルの SHA-256 で判定した保存値）、
            ``transformer_quant_class``（有効なベースモデルで選択中の
            MiniMax H3 の transformer の重みの形式 ``int8`` / ``fp8`` /
            ``w4a8`` / ``bf16_blocks`` / null。本体ブロックの大きな線形層に
            量子化していない層が 1 つでもあれば ``bf16_blocks``、そうでなく
            w4a8 の層を 1 層でも含めば ``w4a8``。読み込みの
            成功時と起動時にヘッダから判定した値で、LTX は null。get_config
            の ``limits.comfort_budgets.h3.single_rows_budget_by_quant_class``
            の鍵と照合して快適上限の線を選ぶ。``Docs/COMFORT_LIMIT_TABLE.md``
            第 1.1 節参照）、``constraints``
            （そのベースモデルが受け付ける要求の形。``num_frames`` の格子
            ``{step, offset, min, max}``（LTX は 8n+1＝``{8, 1, 9, 481}``、
            MiniMax H3 は 17n+5 かつ 22 以上）、``dimension_multiple``（幅と
            高さの倍数。LTX は 64、H3 は 32）、``frame_rate`` の
            ``{min, max}``（LTX は 1〜60、H3 は 24 固定）、``sampling``（
            submit_generate / submit_chain の ``num_inference_steps`` /
            ``shift_video`` / ``shift_audio`` の ``{min, max, step, default}``。LTX は null＝
            ステップ数 8 固定で shift なし）、``keyframes``（キーフレームを
            置ける位置の格子 ``{step, offset}``。LTX は ``{8, 1}``＝位置 0 と
            8n+1、MiniMax H3 は ``{1, 0}``＝0〜num_frames−1 の任意のフレーム）、
            ``prompt_token_limit``（プロンプトのトークン数の上限。LTX は開始
            トークン込みで 1024、MiniMax H3 は null＝上限を確かめていない。
            サーバーはこの値で要求を検査しない）、``pi_h3``（MiniMax H3 だけ。
            submit_generate / submit_chain の ``pi_h3`` の選択ごとに、それで動く
            ``{num_inference_steps, shift_video, shift_audio}``。選択は 4 つで、
            4steps と v15_4steps は 4・12・3、2steps と v15_2steps は 2・12・3。
            LTX には鍵が無い）、``source_audio``（MiniMax H3 だけ。単発の A2V の
            強さ ``{strength: {min, max, step, default}}``〔submit_generate の
            ``source_audio_strength``〕。plan_a2v_batch はこの鍵の有無で送り先を
            決める）、``chain``（MiniMax H3 だけ。
            連結生成の決まり。``overlap_frames`` はクリップ間の重なりの既定〔22〕、
            ``overlap_pixel_frames`` は選べる重なり〔submit_chain の
            ``overlap_pixel_frames``〕、``source_video.context_frames`` は入力動画から
            引き継ぐフレーム数〔``source_video_context_frames``〕の
            ``{min, max, step, default}``、
            ``source_audio`` はクリップごとの A2V の強さ〔submit_chain の
            ``source_audio_strength`` と ``clips[i].source_audio.strength``。この鍵が
            あると submit_chain は最上位の ``source_audio_id`` を、自分の音声を持たない
            クリップへ配る〕、
            ``latent_anchor`` は submit_chain の Latent anchor〔``latent_anchor_*``。
            この鍵があり、``pi_h3`` が off でクリップが 2 つ以上なら、``latent_anchor``
            の省略時にオンで送る〕の
            範囲と既定値で、``strength`` / ``cap_contrast_pct`` / ``cap_color_pct`` の
            ``{min, max, step, default}``、``ramp_end_frame`` の
            ``{min, default, max_margin}``〔上限は F − ``max_margin``、F は 2 本目以降で
            最も短いクリップの長さ。既定はその範囲に収めた値。``min`` と ``max_margin``
            は重なり 22 のときの値で、重なり O では O+1 と O〕、``anchor_window`` の
            ``{step, min_frames, fixed_below}``〔クリップ 1 の基準区間の刻み・最短の
            長さ・クリップ 1 がこれ未満なら全体だけ〕、``formula_version``。LTX には
            鍵が無い））。ほかに
            ``engine_family`` / ``present`` / ``category_order`` /
            ``categories`` を含みます。
            ``unsupported_features`` に載っている機能を submit_generate /
            submit_chain / submit_alpha_gen で使うと、その系統では 422
            FEATURE_UNSUPPORTED になるか無視されます（``alpha_gen`` は
            submit_alpha_gen の機能です）。MiniMax H3 の ``a2v`` は API の連結の
            最上位の ``source_audio`` のことで、submit_chain の ``source_audio_id`` は
            このツール群がクリップへ配るので H3 でも使えます。
    """
    client = get_client()
    return await client.get_json("/models")


async def load_pipeline(
    models: dict[str, str] | None = None,
    wait_sec: int = 45,
    base_model: str | None = None,
) -> dict[str, Any]:
    """パイプライン（推論モデル一式）を読み込みます（POST /pipeline/load）。

    ジョブの実行中は、引数の有無によらず 409 JOB_BUSY になります（同時1ジョブ
    制約。引数なしで読み込み済みなら、POST を送らずに戻ります）。読み込みには
    数十秒〜数分かかることがあるため、``wait_sec``（既定45秒、5〜45秒にクランプ）
    だけ応答を待ち、それでも終わらない場合はタイムアウトを検出して
    ``finished: false`` を返します（エラーにはしません -- バックエンド側の処理
    は接続が切れても続行します）。

    Args:
        models: カテゴリ名 -> モデル名 の辞書（省略時は現在の選択のまま読み込み）。
            list_models で得られる名前を指定してください。``base_model`` で
            切り替えるときに省いたカテゴリは、切り替え先で最後に読み込んだ
            名前になります。重みを固定したいときは全カテゴリを明示し、
            既定に戻したいカテゴリには ``"default"`` を指定してください。
        wait_sec: 応答を待つ秒数（5〜45にクランプ）。
        base_model: 切り替えたいベースモデルのid（``list_models`` の
            ``base_models[].id``。例: ``"LTX23"`` / ``"LTX25"``）。省略時は
            現在のベースモデルを維持します。``base_model`` だけを渡すと、
            そのベースモデルで最後に読み込んだ重みの選択（list_models の
            そのベースモデルの ``categories`` の active）で読み込みます。
            覚えていた重みが使えないカテゴリは default で読み込み、応答の
            ``models`` に実際に読み込んだ名前が載ります。覚えていた組の
            読み込みが 503 PIPELINE_LOAD_FAILED で失敗すると、その組は
            消えます。切り替えはワーカーの載せ替えを
            伴うため数秒〜十数秒かかります。エラーは、ジョブ実行中なら
            409 JOB_BUSY、未知のidなら 404 MODEL_NOT_FOUND、重みが未導入なら
            422 MODEL_FILE_MISSING、重みファイルが使えない（形式が違う・
            壊れている・選択中のベースモデルとは別の LTX バージョン用）なら
            422 MODEL_INCOMPATIBLE、既に読み込み処理中なら 409 PIPELINE_LOADING
            です。**切り替え直後の1本目の生成はキャッシュが冷えているため
            通常の約2倍かかります**（``wait_for_job`` がタイムアウトしても
            失敗ではないので、複数回呼び直してください）。

    Returns:
        no_op branch: pipeline_loaded=True かつ models・base_model の両方を
            省略したとき、何もせず現状を返す（``no_op: true`` 付き）。
        in_flight branch: 既に読み込み中の場合、POSTを送らず
            ``in_flight: true`` を返す。
        timeout branch: 応答待ちがタイムアウトした場合、
            ``started: true, finished: false, hint: ...`` を返す。
        それ以外: バックエンドの応答（pipeline_loaded / pipeline_type / state
            / models / base_model）に ``finished: true`` を加えたもの。
            ``base_model`` と ``models`` は ``models`` か ``base_model`` の
            いずれかを指定したときだけ応答に載ります（引数なしの読み込みの
            応答は pipeline_loaded / pipeline_type / state の3キーです）。
    """
    client = get_client()
    wait_sec = max(_WAIT_SEC_MIN, min(_WAIT_SEC_MAX, wait_sec))

    if models is None and base_model is None:
        status = await client.get_json("/status")
        if status.get("pipeline_loaded"):
            return {
                "no_op": True,
                "pipeline_loaded": True,
                "pipeline_type": status.get("pipeline_type"),
            }

    if client.pipeline_load_in_flight:
        return {
            "in_flight": True,
            "started": False,
            "finished": False,
            "hint": (
                "既に読み込み処理が進行中です。しばらくしてから backend_status で "
                "pipeline_loaded を確認してください。"
            ),
        }

    client.pipeline_load_in_flight = True
    try:
        body: dict[str, Any] = {}
        if models:
            body["models"] = models
        if base_model:
            body["base_model"] = base_model
        try:
            result = await client.post_json("/pipeline/load", json=body, timeout=wait_sec)
        except httpx.ReadTimeout:
            return {
                "started": True,
                "finished": False,
                "hint": (
                    "応答がタイムアウトしましたが、バックエンド側では読み込みが継続している"
                    "可能性があります。backend_status で pipeline_loaded を確認してください。"
                ),
            }
        result["finished"] = True
        return result
    finally:
        client.pipeline_load_in_flight = False


async def unload_pipeline() -> dict[str, Any]:
    """パイプラインをメモリから解放します（POST /pipeline/unload）。

    ジョブ実行中は 409 JOB_BUSY になります（同時1ジョブ制約）。
    モデルの読み込み中は 409 PIPELINE_LOADING になります（読み込みが
    終わってから呼び直してください）。

    選択中のベースモデルは解放後も保持されます（次に load_pipeline を
    ``base_model`` なしで呼べば、同じベースモデルが読み込まれます）。

    Returns:
        pipeline_loaded: 解放後の状態（False のはず）。
        state: パイプラインマネージャの状態文字列。
    """
    client = get_client()
    return await client.post_json("/pipeline/unload")


async def list_loras() -> dict[str, Any]:
    """選択可能な LoRA を一覧します（GET /loras）。

    一覧は**選択中のベースモデルの系統ごと**です。MiniMax H3 では
    ``models/MiniMaxH3/LoRA`` のファイルだけ（制御系の IC-LoRA は出ません）、
    LTX 2.3 / LTX 2.5 では ``models/LTX23/StyleLoRA`` のファイルと、
    config.yaml の登録のうちファイルがあるものです。ベースモデルを
    切り替えたら呼び直してください。
    スタイル系（style）と制御系（control、参照動画が必須）の両方を含みます。
    呼ぶたびにサーバー側でフォルダを再スキャンするので、追加した直後の
    アダプタも再起動なしで見えます。

    各アダプタの ``supported`` はファイルの形式がその系統で読めるかどうかで、
    false のときは ``unsupported_reason`` に理由が入ります。LTX では
    ``supported`` が false のアダプタを ``loras`` に入れると 422
    LORA_FORMAT_UNSUPPORTED、MiniMax H3 では 422 にならず実行されますが、
    効果がない可能性があります。

    Returns:
        loras: 各アダプタの {name, kind, has_thumbnail, source, supported,
            unsupported_reason, ...} のリスト。
        lora_dir: 走査したフォルダ（例 ``models/MiniMaxH3/LoRA``）。
    """
    client = get_client()
    return await client.get_json("/loras")


def register(mcp: FastMCP) -> None:
    mcp.tool()(backend_status)
    mcp.tool()(get_config)
    mcp.tool()(list_models)
    mcp.tool()(load_pipeline)
    mcp.tool()(unload_pipeline)
    mcp.tool()(list_loras)
