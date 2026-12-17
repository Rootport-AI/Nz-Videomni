"""バッチA2V計画のための純ローカルロジック（HTTP不使用。送り先の系統は呼び出し側の
``tools/batch.py`` が ``GET /models`` で決めて、MiniMax H3 なら格子を渡す）。

このモジュールは ``gradio_ui`` を一切 import しない ―― ``gradio_ui`` パッケージ
は ``__init__.py`` 経由で最終的に ``gradio`` を import してしまう
（重い・stdout汚染リスクがある。``Docs/MCP_SERVER_DESIGN.md`` §2 の D2）。import するのは
純Pythonの ``chain_math`` と ``h3_client_math``（Gradio と共有する MiniMax H3 の計算）
だけ。LTX の形は以下の2ファイルのロジックを写経する:

* ``gradio_ui/handlers.py`` の ``suggest_frames_for_audio``
  （フレーム数提案の正本 ―― ``chain_math.audio_latents_required`` と
  突き合わせて8刻みで縮める）。
* ``gradio_ui/manifest.py`` の ``_wav_duration_seconds``（stdlib ``wave`` で
  長さを取得する）・``raw_frame_count``・``over_frame_limit`` と
  ``scan_wav_folder`` 走査規約（全音声拡張子を候補にし、manifest/autosave/*.tmp
  を除外、mtime昇順、非wav・読めないwavは可視Skip行
  ``skip_reason="wav-only-alpha"``、実効上限（``min(max_frames,
  _DEFAULT_MAX_FRAMES)``）超は ``"over-cap"``。理由コードと上限の規約の正本は
  ``Docs/BATCH_A2V_CSV_SPEC.md``）。

写経ロジックの乖離を防ぐため、``tests/test_mcp_batch_planning.py`` が本家の
3 関数（``gradio_ui.handlers.suggest_frames_for_audio``・
``gradio_ui.manifest.raw_frame_count``・``gradio_ui.manifest.over_frame_limit``。
後の 2 つは fps が正・``max_frames`` が 1 以上の正常域）との総当たりパリティで
固定している。**ロジックを変更する場合は本家側とこのファイルとパリティ
テストの3点を必ず同時に更新すること。**

MiniMax H3 の形（``plan_rows`` の ``grid`` 引数。``constraints.num_frames`` の格子）
は、操作パネルの ``webui/src/modes/batch/useBatchForm.ts`` の H3 の枝と同じく、
フレーム数を ``h3_client_math.suggest_frames_for_single_audio``（格子の上限まで）で
提案し、上限なしで数えたフレーム数が実効上限（``min(max_frames, 481, 格子の上限)``）
を超える行を ``"over-cap"`` にする。走査の規約は LTX の形と同じ。

wav以外のファイルは stdlib ``wave`` で長さを測定できないため、走査結果では
可視のSkip行（``skip_reason="wav-only-alpha"``）になります（既知の制限で、
Gradio の Generate タブの Batch A2V と同じ）。

画像フォルダの同stemマッチング（``plan_rows`` の ``image_dir`` 引数）は
MCP専用の追加規約です ―― Gradio の Batch A2V は行ごとに手動でドロップダウンから
画像を選ぶ方式（``gradio_ui/ui.py::batch_image_choices``）で、自動の
同stemマッチングに相当する既存ロジックは存在しません。エージェントが非対話で
計画を立てられるよう、ここに置いています。
"""

from __future__ import annotations

import math
import wave
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import h3_client_math

# gradio_ui/manifest.py の MANIFEST_NAME / AUTOSAVE_NAME / ALLOWED_AUDIO_EXTENSIONS
# と同じ値（写経 -- 変更時は両方更新）。
_MANIFEST_NAME = "batch_a2v_manifest.csv"
_AUTOSAVE_NAME = "batch_a2v_manifest.autosave.csv"
_ALLOWED_AUDIO_EXTENSIONS = (".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg")

# gradio_ui/ui.py の _BATCH_IMAGE_EXTS と同一 -- 画像フォルダの同stemマッチング
# （MCP専用の追加規約、モジュールdocstring参照）が対象とする拡張子集合。
_ALLOWED_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")

_DEFAULT_MAX_FRAMES = 481

#: The grid the LTX form's suggestion lands on (8n+1 in ``[9, 481]``,
#: :func:`suggest_frames_for_audio`), in the keys of the served
#: ``constraints.num_frames``; ``plan_a2v_batch`` returns it as ``num_frames_grid``.
LTX_NUM_FRAMES_GRID: dict[str, int] = {"step": 8, "offset": 1, "min": 9, "max": _DEFAULT_MAX_FRAMES}


# --------------------------------------------------------------------------- #
# wav の長さとフレーム数の算術（gradio_ui/handlers.py・gradio_ui/manifest.py 写経）
# --------------------------------------------------------------------------- #
def _wav_duration_seconds(path: Path) -> float | None:
    """.wav の長さ（秒）を stdlib ``wave`` で取得する。読めない/不正なら None。

    ``gradio_ui/manifest.py::_wav_duration_seconds`` と同一ロジック（呼び出し
    側で拡張子を .wav に絞ってから呼ぶ規約も含めて写経）。
    """
    try:
        with wave.open(str(path), "rb") as w:
            frames = w.getnframes()
            rate = w.getframerate()
    except Exception:
        return None
    if not rate or rate <= 0:
        return None
    return frames / float(rate)


def _resolve_fps(fps: Any) -> float:
    """``gradio_ui/handlers.py::_resolve_fps`` の写経。"""
    try:
        fps_v = float(fps) if fps else 24.0
    except (TypeError, ValueError):
        fps_v = 24.0
    return fps_v or 24.0


def raw_frame_count(dur: float, fps: Any) -> int:
    """``gradio_ui/manifest.py::raw_frame_count`` と同じ式（未クランプの8n+1）。
    ただし fps は :func:`_resolve_fps` を通す（manifest 版は ``float(fps)`` を
    そのまま使う）ので、fps が空・0・数値でないときの結果は manifest 版と異なる。"""
    return ((math.floor(dur * _resolve_fps(fps)) - 1) // 8) * 8 + 1


def over_frame_limit(dur: float, fps: Any, max_frames: int = _DEFAULT_MAX_FRAMES) -> bool:
    """``gradio_ui/manifest.py::over_frame_limit`` と同じ判定（fps の扱いは
    :func:`raw_frame_count` を参照）。実効上限は ``min(max_frames,
    _DEFAULT_MAX_FRAMES)``（WebView2フロントエンド
    ``webui/src/modes/batch/manifestMerge.ts`` と同じ上限）。未指定/0の
    ``max_frames``（空欄相当）はハード上限へフォールバックする。"""
    cap = min(int(max_frames or _DEFAULT_MAX_FRAMES), _DEFAULT_MAX_FRAMES)
    return raw_frame_count(dur, fps) > cap


def suggest_frames_for_audio(dur: float, fps: Any) -> int:
    """``gradio_ui/handlers.py::suggest_frames_for_audio`` の写経（**パリティ
    テストで総当たり固定** ―― ロジックを変更する場合は本家・写経・テストの
    3点を同時に更新すること）。

    最大の8n+1フレーム数から出発し、``chain_math.audio_latents_required``
    （``kv=3``、A2Vチェーンの固定 ``overlap_frames`` を模す）が要求する潜在
    フレーム数を、実際にエンコードされる音声潜在フレーム数
    （``round(dur * chain_math.AUDIO_LATENTS_PER_SEC)``）が下回る間、8ずつ
    縮める。最後に ``[9, 481]`` にクランプする。
    """
    import chain_math

    fps_v = _resolve_fps(fps)
    nf = ((math.floor(dur * fps_v) - 1) // 8) * 8 + 1
    nf = max(nf, 9)
    while nf > 9:
        try:
            required = chain_math.audio_latents_required([nf], fps_v, kv=3)
        except ValueError:
            # nf が小さすぎて固定 kv=3 のオーバーラップすら計算できない
            # （サーバー側の同じ算術がぶつかる境界と同一）-- 縮小を止める。
            break
        available = round(dur * chain_math.AUDIO_LATENTS_PER_SEC)
        if available >= required:
            break
        nf -= 8
    return max(9, min(481, nf))


# --------------------------------------------------------------------------- #
# 画像フォルダの同stemマッチング（MCP専用の追加規約 -- モジュールdocstring参照）
# --------------------------------------------------------------------------- #
def _index_images_by_stem(image_dir: Path) -> dict[str, str]:
    """``image_dir`` 内の画像ファイルを stem（拡張子除くファイル名、小文字化）
    をキーに1件だけ索引する。同stemが複数拡張子で存在する場合は
    ``sorted(image_dir.iterdir())`` 順で先勝ち。"""
    index: dict[str, str] = {}
    try:
        entries = sorted(image_dir.iterdir())
    except OSError:
        return index
    for f in entries:
        if not f.is_file():
            continue
        if f.suffix.lower() not in _ALLOWED_IMAGE_EXTENSIONS:
            continue
        key = f.stem.lower()
        if key not in index:
            index[key] = str(f)
    return index


# --------------------------------------------------------------------------- #
# 走査（gradio_ui/manifest.py::scan_wav_folder と同じ走査規約。行は辞書で返し、
# 画像フォルダの同stemマッチングを足す）
# --------------------------------------------------------------------------- #
def plan_rows(
    wav_dir: Path | str,
    fps: Any,
    image_dir: Path | str | None = None,
    max_frames: int = _DEFAULT_MAX_FRAMES,
    *,
    grid: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """``wav_dir`` を走査し、行の辞書リストを返す（``tools/batch.py`` から
    ``anyio.to_thread.run_sync`` 経由で呼ばれるブロッキング関数）。

    ``gradio_ui/manifest.py::scan_wav_folder`` と同じ規約:
    全音声拡張子（``_ALLOWED_AUDIO_EXTENSIONS``）を候補にし、manifestファイル
    自身とautosave・``*.tmp`` は除外、mtime昇順。非wav・読めないwavは
    ``skip_reason="wav-only-alpha"`` の可視Skip行（除外はしない）。実効上限
    （``min(max_frames, _DEFAULT_MAX_FRAMES)``）超は ``skip_reason="over-cap"``。それ以外は
    ``suggest_frames_for_audio`` でフレーム数を提案する。

    ``grid``（配信の ``constraints.num_frames`` の ``step``・``offset``・``min``・``max``）を
    渡すと MiniMax H3 の形になる（モジュールdocstring）。``fps`` はそのとき呼び出し側が
    配信の ``constraints.frame_rate`` に合わせた値。
    """
    if grid is None:
        def over_cap(dur: float) -> bool:
            return over_frame_limit(dur, fps, max_frames)

        def frames_for(dur: float) -> int:
            return suggest_frames_for_audio(dur, fps)
    else:
        fps_v = _resolve_fps(fps)
        cap = min(int(max_frames or _DEFAULT_MAX_FRAMES), _DEFAULT_MAX_FRAMES, grid["max"])
        uncapped = {**grid, "max": math.inf}

        def over_cap(dur: float) -> bool:
            return h3_client_math.suggest_frames_for_single_audio(dur, fps_v, uncapped) > cap

        def frames_for(dur: float) -> int:
            return int(h3_client_math.suggest_frames_for_single_audio(dur, fps_v, grid))

    wav_dir = Path(wav_dir)
    reserved = {_MANIFEST_NAME, _AUTOSAVE_NAME}

    candidates: list[tuple[float, Path]] = []
    for p in wav_dir.iterdir():
        if not p.is_file():
            continue
        if p.name in reserved or p.name.endswith(".tmp"):
            continue
        if p.suffix.lower() not in _ALLOWED_AUDIO_EXTENSIONS:
            continue
        try:
            mtime = p.stat().st_mtime
        except OSError:
            continue
        candidates.append((mtime, p))
    candidates.sort(key=lambda t: t[0])

    image_index = _index_images_by_stem(Path(image_dir)) if image_dir else {}

    rows: list[dict[str, Any]] = []
    for i, (_mtime, p) in enumerate(candidates, start=1):
        is_wav = p.suffix.lower() == ".wav"
        dur = _wav_duration_seconds(p) if is_wav else None
        image_path = image_index.get(p.stem.lower())

        if dur is None:
            rows.append({
                "index": i,
                "wav_path": str(p),
                "filename": p.name,
                "duration_seconds": 0.0,
                "suggested_num_frames": None,
                "image_path": image_path,
                "skip_reason": "wav-only-alpha",
            })
            continue

        if over_cap(dur):
            rows.append({
                "index": i,
                "wav_path": str(p),
                "filename": p.name,
                "duration_seconds": dur,
                "suggested_num_frames": None,
                "image_path": image_path,
                "skip_reason": "over-cap",
            })
            continue

        rows.append({
            "index": i,
            "wav_path": str(p),
            "filename": p.name,
            "duration_seconds": dur,
            "suggested_num_frames": frames_for(dur),
            "image_path": image_path,
            "skip_reason": "",
        })

    return rows
