"""出力動画の実パス取得・ローカル保存・生成条件の読み出し・Alpha Gen の出口の作成ツール（7本）。

``get_job_video_path`` / ``get_joined_video_path`` / ``get_job_matte_path`` は ``GET /jobs/{id}`` で
状態だけを確認し、実パスは常に ``mcp_server.client.BackendClient.output_dir``
（ローカル ``config.yaml`` 由来）から ``mcp_server.paths`` で組み立てる ――
レスポンスの ``result.output_path`` は相対ハードコードで信用できないため
（``mcp_server/paths.py`` の docstring参照）、絶対に使わない。

``export_alpha_rgba`` / ``export_alpha_chroma`` は ``POST /jobs/{id}/alpha/rgba`` |
``chroma`` を呼ぶだけ（断る判定はサーバーに任せる。``Docs/MCP_SERVER_DESIGN.md``
§2 の D26 と同じ）。応答の ``path``（ストア相対）は使わず、上と同じく
``mcp_server.paths`` で組み立てた絶対パスに差し替えて返す。どちらも ``join_job``
と同じ同期の 200 なので、``httpx.ReadTimeout`` は D5 と同じく ``finished: false`` に
翻訳する。

``save_job_video`` はHTTPを一切使わない（バックエンドへ問い合わせず、ローカル
``output_dir`` から直接コピーする）。ブロッキングI/O（``Path.exists`` /
``Path.stat`` / ``Path.mkdir`` / ``shutil.copy2``）は ``anyio.to_thread.run_sync``
経由で呼ぶ（``Docs/MCP_SERVER_DESIGN.md`` §2 の D3）。

``get_mp4_info`` は ``POST /utils/mp4-info`` を呼ぶだけの薄いラッパー（ローカルの
事前検査はしない。404／422 は ``_raise_for_error`` が ``ToolError`` に翻訳する）。
"""

from __future__ import annotations

import functools
import shutil
from pathlib import Path
from typing import Any, Literal

import anyio
import httpx
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from api.models import AlphaChromaColor
from mcp_server.client import get_client
from mcp_server.paths import (
    job_alpha_chroma_path,
    job_alpha_preview_path,
    job_alpha_rgba_path,
    job_joined_path,
    job_matte_path,
    job_output_path,
    unique_dest,
)

# Alpha Gen の出口の作成を待つ秒数。join_job の wait_sec の上限と同じ（MCP の
# 呼び出し自体が時間切れになる前に返すため）。
_ALPHA_EXPORT_TIMEOUT = 45.0


async def _stat_if_exists(path: Path) -> tuple[bool, int | None]:
    exists = await anyio.to_thread.run_sync(path.exists)
    if not exists:
        return False, None
    size = (await anyio.to_thread.run_sync(path.stat)).st_size
    return True, size


async def get_job_video_path(job_id: str) -> dict[str, Any]:
    """ジョブの出力動画（``output.mp4``）のローカル絶対パスを返します。

    ``GET /jobs/{job_id}`` でジョブの状態だけを確認し、パス自体はローカルの
    ``output_dir``（MCPサーバーの ``config.yaml``）から組み立てます。ジョブが
    未完了・失敗している場合でも例外は投げず、``exists: false`` を返します
    （ファイルが物理的に存在するかどうかは常に実際にチェックします）。

    Args:
        job_id: submit_generate / submit_chain / submit_alpha_gen が返した job_id。

    Returns:
        path: 動画の絶対パス（存在するかどうかに関わらず組み立てられる）。
        exists: そのパスに実際にファイルがあるか。
        size_bytes: 存在する場合のみファイルサイズ、それ以外は None。
        status: ジョブの現在の状態。
        note: status が completed でない場合のみ付与される注意書き。
    """
    client = get_client()
    job = await client.get_json(f"/jobs/{job_id}")
    status = job.get("status")

    path = job_output_path(client.output_dir, job_id)
    exists, size_bytes = await _stat_if_exists(path)

    result: dict[str, Any] = {
        "path": str(path),
        "exists": exists,
        "size_bytes": size_bytes,
        "status": status,
    }
    if status != "completed":
        result["note"] = (
            f"ジョブがまだ completed ではありません（status={status}）。"
            "動画はまだ存在しないか、不完全な可能性があります。"
        )
    return result


async def get_joined_video_path(job_id: str) -> dict[str, Any]:
    """V2V継続ジョブの結合済み動画（``joined.mp4``）のローカル絶対パスを返します。

    ``get_job_video_path`` と同じ流儀ですが、``joined.mp4``（``join_job`` が
    生成する）を対象にします。あわせて ``GET /jobs/{job_id}`` の ``joined``
    フラグ（結合が実行済みか）も返します。

    Args:
        job_id: V2Vジョブの job_id。

    Returns:
        path, exists, size_bytes, status に加えて joined（bool）。status が
        completed でない場合のみ note が付与されます。
    """
    client = get_client()
    job = await client.get_json(f"/jobs/{job_id}")
    status = job.get("status")

    path = job_joined_path(client.output_dir, job_id)
    exists, size_bytes = await _stat_if_exists(path)

    result: dict[str, Any] = {
        "path": str(path),
        "exists": exists,
        "size_bytes": size_bytes,
        "status": status,
        "joined": job.get("joined"),
    }
    if status != "completed":
        result["note"] = (
            f"ジョブがまだ completed ではありません（status={status}）。"
            "結合済み動画はまだ存在しない可能性があります。"
        )
    return result


async def get_job_matte_path(job_id: str) -> dict[str, Any]:
    """Alpha Gen ジョブの合成用マット（``matte.mkv``）のローカル絶対パスを返します。

    ``get_job_video_path`` と同じ流儀ですが、``submit_alpha_gen`` のジョブが
    ``output.mp4``（確認用の H.264）と並べて書く ``matte.mkv``（劣化しない
    FFV1 の灰色マット。白＝不透明・黒＝透明。元動画と同じ寸法）を対象に
    します。あわせて ``GET /jobs/{job_id}`` の ``matte`` フラグ（マットが
    あるか）も返します。

    Args:
        job_id: submit_alpha_gen が返した job_id。

    Returns:
        path, exists, size_bytes, status に加えて matte（bool）。status が
        completed でない場合のみ note が付与されます。
    """
    client = get_client()
    job = await client.get_json(f"/jobs/{job_id}")
    status = job.get("status")

    path = job_matte_path(client.output_dir, job_id)
    exists, size_bytes = await _stat_if_exists(path)

    result: dict[str, Any] = {
        "path": str(path),
        "exists": exists,
        "size_bytes": size_bytes,
        "status": status,
        "matte": job.get("matte"),
    }
    if status != "completed":
        result["note"] = (
            f"ジョブがまだ completed ではありません（status={status}）。"
            "マットはまだ存在しない可能性があります。"
        )
    return result


def _alpha_export_timed_out() -> dict[str, Any]:
    return {
        "finished": False,
        "hint": (
            f"応答が {_ALPHA_EXPORT_TIMEOUT:.0f} 秒以内に返りませんでした。バックエンド側の作成は"
            "接続が切れても続きます。job_status の alpha に、出来た成果物と"
            "そのしきい値が載ります。"
        ),
    }


async def export_alpha_rgba(
    job_id: str,
    transparent_threshold: int = 7,
    opaque_threshold: int = 248,
) -> dict[str, Any]:
    """Alpha Gen のジョブから透過つき動画を作ります（POST /jobs/{job_id}/alpha/rgba）。

    ``submit_alpha_gen`` の完了したジョブに対して呼びます。サーバーが元動画の窓と
    ``matte.mkv`` を合成し、ジョブのフォルダに ``rgba.mov``（透過つき動画。
    ProRes 4444）と ``alpha_preview.mp4``（市松模様の背景に重ねた確認用の動画。
    幅 640）の 2 本を書きます（元動画に音声があれば、窓の音声も入ります）。
    GPU は使わず（ffmpeg だけ）、生成中のジョブがあっても呼べます。

    合成の前にマットへレベル補正を当てます。``transparent_threshold`` 以下を
    完全な透明、``opaque_threshold`` 以上を完全な不透明にし、間は直線で
    伸ばします（2 つが等しいと白黒の二値、0 と 255 で補正なし）。
    ``matte.mkv`` 自体は変わりません。同じしきい値で作った 2 本が残っていれば
    作り直さずに返し（``reused: true``）、違うしきい値なら作り直して上書きします。

    Alpha Gen 以外のジョブは 422 JOB_NOT_ALPHA、未完了のジョブは 409
    VIDEO_NOT_READY、しきい値の範囲外や大小の逆転は 422 です（判定はサーバーが
    行います）。
    応答が 45 秒以内に返らないときはエラーにせず ``finished: false`` を返します。

    Args:
        job_id: submit_alpha_gen が返した job_id。
        transparent_threshold: この値以下のマットを完全な透明にする（0〜255、既定 7）。
        opaque_threshold: この値以上のマットを完全な不透明にする（0〜255、既定 248。
            transparent_threshold 以上）。

    Returns:
        finished: true のとき、job_id・kind（"rgba"）・color（None）・
            transparent_threshold・opaque_threshold・reused と、path（``rgba.mov``
            のローカル絶対パス）・preview_path（``alpha_preview.mp4`` のローカル
            絶対パス）。``save_job_video`` の ``which="rgba"`` /
            ``"alpha_preview"`` で任意のフォルダへコピーできます。
        finished: false のとき、hint だけ（作成の結果は ``job_status`` の alpha）。
    """
    client = get_client()
    body = {
        "transparent_threshold": transparent_threshold,
        "opaque_threshold": opaque_threshold,
    }
    try:
        result = await client.post_json(
            f"/jobs/{job_id}/alpha/rgba", json=body, timeout=_ALPHA_EXPORT_TIMEOUT
        )
    except httpx.ReadTimeout:
        return _alpha_export_timed_out()
    result["path"] = str(job_alpha_rgba_path(client.output_dir, job_id))
    result["preview_path"] = str(job_alpha_preview_path(client.output_dir, job_id))
    result["finished"] = True
    return result


async def export_alpha_chroma(
    job_id: str,
    color: AlphaChromaColor,
    transparent_threshold: int = 7,
    opaque_threshold: int = 248,
) -> dict[str, Any]:
    """Alpha Gen のジョブから、背景を 1 色で塗りつぶした動画を作ります（POST /jobs/{job_id}/alpha/chroma）。

    ``submit_alpha_gen`` の完了したジョブに対して呼びます。サーバーが元動画の窓と
    ``matte.mkv`` を合成し、透明の部分を ``color`` の色で塗ったクロマキー用の
    動画（H.264 の mp4）を、ジョブのフォルダに ``chroma_{color}.mp4`` として
    書きます（色ごとに 1 本。元動画に音声があれば、窓の音声も入ります）。
    GPU は使わず（ffmpeg だけ）、生成中のジョブがあっても呼べます。

    しきい値の意味・使い回しの規則・エラーは ``export_alpha_rgba`` と同じです
    （使い回すのは、同じ色を同じしきい値で作った 1 本が残っているとき）。

    Args:
        job_id: submit_alpha_gen が返した job_id。
        color: 塗りつぶしの色の名前（必須）。
        transparent_threshold: この値以下のマットを完全な透明にする（0〜255、既定 7）。
        opaque_threshold: この値以上のマットを完全な不透明にする（0〜255、既定 248。
            transparent_threshold 以上）。

    Returns:
        finished: true のとき、job_id・kind（"chroma"）・color・
            transparent_threshold・opaque_threshold・reused と、path
            （``chroma_{color}.mp4`` のローカル絶対パス）。
            ``save_job_video(which="chroma", color=...)`` で任意のフォルダへ
            コピーできます。
        finished: false のとき、hint だけ（作成の結果は ``job_status`` の alpha）。
    """
    client = get_client()
    body = {
        "color": color,
        "transparent_threshold": transparent_threshold,
        "opaque_threshold": opaque_threshold,
    }
    try:
        result = await client.post_json(
            f"/jobs/{job_id}/alpha/chroma", json=body, timeout=_ALPHA_EXPORT_TIMEOUT
        )
    except httpx.ReadTimeout:
        return _alpha_export_timed_out()
    result["path"] = str(job_alpha_chroma_path(client.output_dir, job_id, color))
    result["finished"] = True
    return result


async def save_job_video(
    job_id: str,
    dest_dir: str,
    filename: str | None = None,
    no_clobber: bool = True,
    which: Literal["output", "joined", "matte", "rgba", "alpha_preview", "chroma"] = "output",
    color: AlphaChromaColor | None = None,
) -> dict[str, Any]:
    """出力動画をローカルの任意フォルダへコピーします（バックエンドへは問い合わせません）。

    ``which="output"`` なら ``output.mp4``（既定ファイル名 ``{job_id}.mp4``）、
    ``which="joined"`` なら ``joined.mp4``（既定ファイル名
    ``{job_id}_joined.mp4``）、``which="matte"`` なら Alpha Gen の
    ``matte.mkv``（既定ファイル名 ``{job_id}_matte.mkv``）をコピーします。
    Alpha Gen の出口は、``which="rgba"`` なら ``rgba.mov``（既定ファイル名
    ``{job_id}_rgba.mov``）、``which="alpha_preview"`` なら ``alpha_preview.mp4``
    （既定ファイル名 ``{job_id}_alpha_preview.mp4``。この 2 本は
    ``export_alpha_rgba`` が作る）、``which="chroma"`` なら ``color`` の色の
    ``chroma_{color}.mp4``（既定ファイル名 ``{job_id}_chroma_{color}.mp4``。
    ``export_alpha_chroma`` が作る）です――
    いずれも ``api/jobs.py`` の ``FileResponse`` が付けるダウンロードファイル名と
    同じ命名です。コピー元が存在しない場合（ジョブ未完了 / join未実行 /
    Alpha Gen 以外のジョブ / 出口が未作成など）は例外になります。

    Args:
        job_id: 対象ジョブの job_id。
        dest_dir: コピー先フォルダ（存在しなければ作成します）。
        filename: 保存ファイル名（省略時は既定ファイル名）。
        no_clobber: True（既定）なら同名ファイルがあった場合 ``_2`` ``_3`` ...
            と連番を振って衝突を避けます。False なら上書きします。
        which: "output"（通常の生成結果）か "joined"（V2V結合結果）か
            "matte"（Alpha Gen の合成用マット）か、Alpha Gen の出口の
            "rgba"（透過つき動画）・"alpha_preview"（その確認用の動画）・
            "chroma"（塗りつぶし動画）。
        color: which="chroma" のときだけ指定する塗りつぶしの色の名前（必須）。

    Returns:
        saved_path: 実際に保存された絶対パス。
        source_path: コピー元の絶対パス。
        size_bytes: 保存後のファイルサイズ。
        clobbered: no_clobber=False で既存ファイルを上書きしたか。
    """
    client = get_client()
    missing_note = (
        "ジョブが未完了・join 未実行・または matte は Alpha Gen のジョブにしか無い、"
        "のいずれかの可能性があります"
    )
    if which == "output":
        source_path = job_output_path(client.output_dir, job_id)
        default_filename = f"{job_id}.mp4"
    elif which == "joined":
        source_path = job_joined_path(client.output_dir, job_id)
        default_filename = f"{job_id}_joined.mp4"
    elif which == "matte":
        source_path = job_matte_path(client.output_dir, job_id)
        default_filename = f"{job_id}_matte.mkv"
    elif which == "rgba":
        source_path = job_alpha_rgba_path(client.output_dir, job_id)
        default_filename = f"{job_id}_rgba.mov"
        missing_note = "rgba.mov は export_alpha_rgba が作ります"
    elif which == "alpha_preview":
        source_path = job_alpha_preview_path(client.output_dir, job_id)
        default_filename = f"{job_id}_alpha_preview.mp4"
        missing_note = "alpha_preview.mp4 は export_alpha_rgba が作ります"
    elif which == "chroma":
        if color is None:
            raise ToolError(
                "CHROMA_COLOR_REQUIRED: which='chroma' でコピーするには color"
                "（塗りつぶしの色の名前）も指定してください"
            )
        source_path = job_alpha_chroma_path(client.output_dir, job_id, color)
        default_filename = f"{job_id}_chroma_{color}.mp4"
        missing_note = f"chroma_{color}.mp4 は export_alpha_chroma(color={color!r}) が作ります"
    else:
        raise ToolError(
            "INVALID_WHICH: which は 'output' か 'joined' か 'matte' か 'rgba' か "
            f"'alpha_preview' か 'chroma' である必要があります（{which!r}）"
        )
    if color is not None and which != "chroma":
        raise ToolError(
            f"COLOR_WITHOUT_CHROMA: color を指定するには which='chroma' にしてください（which={which!r}）"
        )

    source_exists = await anyio.to_thread.run_sync(source_path.exists)
    if not source_exists:
        raise ToolError(
            f"VIDEO_NOT_FOUND: {source_path} が見つかりません "
            f"(which={which}、{missing_note})"
        )

    dest_dir_path = Path(dest_dir)
    await anyio.to_thread.run_sync(
        functools.partial(dest_dir_path.mkdir, parents=True, exist_ok=True)
    )

    fname = filename or default_filename
    if no_clobber:
        dest_path = await anyio.to_thread.run_sync(unique_dest, dest_dir_path, fname)
        clobbered = False
    else:
        dest_path = dest_dir_path / fname
        clobbered = await anyio.to_thread.run_sync(dest_path.exists)

    await anyio.to_thread.run_sync(shutil.copy2, source_path, dest_path)
    size_bytes = (await anyio.to_thread.run_sync(dest_path.stat)).st_size

    return {
        "saved_path": str(dest_path),
        "source_path": str(source_path),
        "size_bytes": size_bytes,
        "clobbered": clobbered,
    }


async def get_mp4_info(path: str) -> dict[str, Any]:
    """動画ファイルに書き込まれた生成条件（コンテナの ``comment`` タグ）を読み出します。

    このアプリが生成した ``output.mp4`` / ``joined.mp4`` なら、``metadata.json``
    と同じ JSON 文字列が返ります（生成時に ``embed_mp4_metadata`` が有効だった
    場合。既定は ``api/models.py`` の ``EMBED_MP4_METADATA_DEFAULT``）。読み取りは
    バックエンドの ``POST /utils/mp4-info``（ffprobe）が行います。パスは
    バックエンドを動かしているマシン上のものです（この読み出しはループバック
    〔127.0.0.1 / ::1〕からの要求にだけ答え、それ以外は ``LOCAL_ONLY`` の
    エラーになります）。ファイルが無いと ``MEDIA_NOT_FOUND``、読めない・
    ネットワーク（UNC）パスだと ``MEDIA_UNREADABLE`` のエラーになります。

    Args:
        path: 動画ファイルのローカル絶対パス（``get_job_video_path`` などが返すもの）。

    Returns:
        path: 渡したパス。
        comment: ``comment`` タグの文字列。タグが無ければ None。
    """
    result = await get_client().post_json("/utils/mp4-info", {"path": path})
    return {"path": path, "comment": result.get("comment")}


def register(mcp: FastMCP) -> None:
    mcp.tool()(get_job_video_path)
    mcp.tool()(get_joined_video_path)
    mcp.tool()(get_job_matte_path)
    mcp.tool()(export_alpha_rgba)
    mcp.tool()(export_alpha_chroma)
    mcp.tool()(save_job_video)
    mcp.tool()(get_mp4_info)
