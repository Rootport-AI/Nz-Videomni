"""バッチA2V計画ツール（1本）。

``plan_a2v_batch`` はwavフォルダを走査して行ごとの提案フレーム数等を返す計画ツール
です ―― アップロードやジョブ投入は一切行いません（部品＋エージェントループ方式。
長時間ブロックする複合ツールは作らない、``Docs/MCP_SERVER_DESIGN.md`` §2 の D4 と
同じ考え方）。送り先を決めるために ``GET /models`` を 1 回だけ読みます（以前の
「HTTP を使わないローカルの道具」を改めた）: 有効なベースモデルが
``constraints.source_audio`` を配信していれば MiniMax H3 の単発の A2V
（``submit_generate``。格子は ``constraints.num_frames``、fps は
``constraints.frame_rate``）、無ければ LTX の連結（``submit_chain``）の形で計画します。
確かめられない（バックエンドに接続できないときを含む）ときは LTX の形で計画し、戻り値の ``note`` に
そう書きます。実際の生成は ``next_steps`` の案内に従い、行ごとに直列で繰り返して
ください。
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import Any

import anyio
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from mcp_server import batch_planning
from mcp_server.client import get_client
from mcp_server.tools.generate import active_base_model_constraints

logger = logging.getLogger(__name__)

_NEXT_STEPS = (
    "各行を1件ずつ直列で処理してください（同時に実行できるジョブは1本だけです）: "
    "(1) skip_reason が付いている行はスキップする。 "
    "(2) upload_audio(wav_path) で audio_id を得る。 "
    "(3) submit_chain(prompt=..., clips=[{\"num_frames\": suggested_num_frames}], frame_rate=fps, "
    "source_audio_id=audio_id, chunked_upsample=True, "
    "stage2_window=\"full_length\")（image_path がある行は "
    "先に upload_image して clips[0].conditioning_images に渡す）でジョブを投げる。 "
    "(4) wait_for_job(job_id) が completed になるまで繰り返す。 "
    "(5) save_job_video(job_id, dest_dir) で保存する。 "
    "409 JOB_BUSY が出た場合は前のジョブの完了を待ってから同じ行を再試行してください。"
    "モデルの読み込み中は 409 PIPELINE_LOADING になります（読み込みが終わってから同じ行を再試行してください）。"
)

#: ``next_steps`` for the MiniMax H3 shape (single-generate A2V).
_NEXT_STEPS_H3 = (
    "各行を1件ずつ直列で処理してください（同時に実行できるジョブは1本だけです）: "
    "(1) skip_reason が付いている行はスキップする。 "
    "(2) upload_audio(wav_path) で audio_id を得る。 "
    "(3) submit_generate(prompt=..., num_frames=suggested_num_frames, frame_rate=fps, "
    "source_audio_id=audio_id)（width と height は list_models の "
    "constraints.dimension_multiple の倍数。image_path がある行は先に upload_image して "
    "conditioning_images=[{\"image_id\": image_id, \"frame_idx\": 0}] に渡す。strength は付けない）"
    "でジョブを投げる。 "
    "(4) wait_for_job(job_id) が completed になるまで繰り返す。 "
    "(5) save_job_video(job_id, dest_dir) で保存する。 "
    "409 JOB_BUSY が出た場合は前のジョブの完了を待ってから同じ行を再試行してください。"
    "モデルの読み込み中は 409 PIPELINE_LOADING になります（読み込みが終わってから同じ行を再試行してください）。"
)

#: ``note`` when ``GET /models`` could not be read (the plan is the LTX shape).
_UNREAD_NOTE = (
    "GET /models から有効なベースモデルの constraints を確かめられなかったため、"
    "LTX の形（submit_chain・8n+1）で計画しました。MiniMax H3 で使うときは、"
    "backend_status と list_models を確かめてから呼び直してください"
)


async def _read_active_constraints() -> dict[str, Any] | None:
    """The active base model's served ``constraints``, ``None`` when there is none to read."""
    try:
        client = get_client()
    except Exception as exc:  # noqa: BLE001 -- no backend to ask: the plan is the LTX shape
        logger.warning("plan_a2v_batch: バックエンドの接続先を作れないため、LTX の形で計画する: %s", exc)
        return None
    return await active_base_model_constraints(client)


def _h3_shape(constraints: dict[str, Any]) -> tuple[dict[str, Any], float, float] | None:
    """``(grid, fps_min, fps_max)`` of the MiniMax H3 shape when the active base model
    serves ``constraints.source_audio``, else ``None`` (the LTX shape)."""
    if constraints.get("source_audio") is None:
        return None
    num_frames = constraints["num_frames"]
    frame_rate = constraints["frame_rate"]
    grid = {key: num_frames[key] for key in ("step", "offset", "min", "max")}
    return grid, float(frame_rate["min"]), float(frame_rate["max"])


async def plan_a2v_batch(
    wav_dir: str,
    fps: float = 24.0,
    image_dir: str | None = None,
    max_frames: int = 481,
) -> dict[str, Any]:
    """A2Vバッチの実行計画を立てます（wavフォルダを走査し、送り先を決めるために
    ``GET /models`` を1回読みます。アップロードとジョブ投入はしません）。

    送り先は選択中のベースモデルで決まります。``list_models`` の有効なベースモデルが
    ``constraints.source_audio`` を配信していれば（MiniMax H3）、単発の A2V
    （``submit_generate``）の計画です。フレーム数は ``constraints.num_frames`` の
    格子（H3 は 17n+5）で、音声が覆う最大の値を提案し、fps は
    ``constraints.frame_rate``（H3 は 24 固定）に合わせます。そうでなければ
    （LTX 2.3 / LTX 2.5）、連結の A2V（``submit_chain``、8n+1）の計画です。
    ``GET /models`` から有効なベースモデルの ``constraints`` を確かめられないとき
    （バックエンドに接続できないときを含む）は LTX の形で計画し、戻り値の ``note`` に
    そう書きます。

    Gradio の Web 画面（``/ui``）の Generate タブにある「Batch A2V」と同じ
    走査規約です（規約の正本は ``Docs/BATCH_A2V_CSV_SPEC.md`` §6）: 音声拡張子
    （wav/mp3/m4a/aac/flac/ogg）を候補にし、マニフェストファイル自身は除外、
    更新日時（mtime）昇順に並べます。ただし **wav以外はフレーム数を測定できません**
    （stdlib の ``wave`` モジュールしか使わないため、mp3/m4a等は長さを読めず、
    ``skip_reason="wav-only-alpha"`` の可視Skip行になります――生成できない
    という意味ではなく、このツールが事前に長さを提案できないだけです。それ
    でも行として一覧には残ります）。1クリップの尺が実効上限（``min(max_frames,
    481)``、サーバーのハード上限481を超えては指定できません）を超える長さの
    wavは ``skip_reason="over-cap"`` になります。

    ``image_dir`` を指定すると、各wavと同じstem（拡張子を除くファイル名、
    大小無視）の画像ファイルを1件だけ自動で紐付けます（同stemが複数拡張子で
    あれば先勝ち）。一致しない・``image_dir`` 未指定の行は ``image_path: null``
    です。

    Args:
        wav_dir: 音声ファイルが入ったローカルフォルダの絶対パス。
        fps: フレームレート（フレーム数提案の計算に使う。MiniMax H3 では配信の
            ``constraints.frame_rate`` の範囲に収めた値を使う）。
        image_dir: 同stem画像を探すローカルフォルダの絶対パス（省略可）。
        max_frames: 1クリップの最大フレーム数（既定481）。実効上限は
            ``min(max_frames, 481)`` ―― サーバーのハード上限481より大きい値を
            渡しても481へ内部クランプされます（481 はサーバーの ``num_frames``
            の上限で、正本は ``api/models.py`` の ``Field``）。

    Returns:
        fps（計算に使った値。生成の ``frame_rate`` にもこれを渡す）, wav_dir,
        rows（index/wav_path/filename/duration_seconds/suggested_num_frames/
        image_path/skip_reason のリスト）, counts（total/plannable/skipped）,
        target（送り先のツール名。``"submit_generate"`` か ``"submit_chain"``）,
        num_frames_grid（提案の格子 ``{step, offset, min, max}``）,
        next_steps（次に行うべき手順の案内文。送り先ごとに違う）。
        ``constraints`` を確かめられなかったときだけ note（そのことを書いた1行）。
    """
    wav_path = Path(wav_dir)
    if not await anyio.to_thread.run_sync(wav_path.is_dir):
        raise ToolError(f"WAV_DIR_NOT_FOUND: {wav_dir}")

    img_path: Path | None = None
    if image_dir:
        img_path = Path(image_dir)
        if not await anyio.to_thread.run_sync(img_path.is_dir):
            raise ToolError(f"IMAGE_DIR_NOT_FOUND: {image_dir}")

    constraints = await _read_active_constraints()
    h3_shape = _h3_shape(constraints) if constraints is not None else None

    if h3_shape is not None:
        grid, fps_min, fps_max = h3_shape
        fps_used = min(max(float(fps), fps_min), fps_max)
        rows = await anyio.to_thread.run_sync(
            functools.partial(batch_planning.plan_rows, wav_path, fps_used, img_path, max_frames, grid=grid)
        )
        target, next_steps = "submit_generate", _NEXT_STEPS_H3
    else:
        grid, fps_used = dict(batch_planning.LTX_NUM_FRAMES_GRID), fps
        rows = await anyio.to_thread.run_sync(
            batch_planning.plan_rows, wav_path, fps, img_path, max_frames
        )
        target, next_steps = "submit_chain", _NEXT_STEPS

    total = len(rows)
    skipped = sum(1 for r in rows if r["skip_reason"])
    plannable = total - skipped

    result: dict[str, Any] = {
        "fps": fps_used,
        "wav_dir": str(wav_path),
        "rows": rows,
        "counts": {"total": total, "plannable": plannable, "skipped": skipped},
        "target": target,
        "num_frames_grid": grid,
        "next_steps": next_steps,
    }
    if constraints is None:
        result["note"] = _UNREAD_NOTE
    return result


def register(mcp: FastMCP) -> None:
    mcp.tool()(plan_a2v_batch)
