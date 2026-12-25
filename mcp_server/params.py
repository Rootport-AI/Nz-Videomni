"""MCPツールが受け取る引数のPydanticモデル群。

サーバー側（``api/models.py``）が既に全ての範囲・整合性チェックを持っている
（422がそちらの正本）ので、ここには範囲の検査を置かず、知らない名前だけを断る
（``_StrictArg``。``Docs/MCP_SERVER_DESIGN.md`` §2 の D54）。フィールド
名・既定値だけを ``api/models.py`` の対応するモデル（``ConditioningImage`` /
``LoraSpec`` / ``ChainClip`` / ``ReferenceInput`` / ``ChainClipSourceAudioSpec``）に
合わせる（``ChainClipSourceAudioArg`` の 2 つの数だけは既定 ``None``＝送らない）。
ここでの型はあくまで「MCPクライアントに見せる引数の形」であり、``submit_generate``
/ ``submit_chain`` が実際のPOSTボディを組み立てる際に送信用の辞書へ変換される
（``ConditioningImageArg`` / ``LoraArg`` は ``model_dump()``、``ReferenceArg`` と
``ChainClipSourceAudioArg`` は ``model_dump(exclude_none=True)``、``ChainClipArg`` は
``tools/generate.py`` の ``_serialize_chain_clip``）。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


class _StrictArg(BaseModel):
    """引数の型の共通の基底。知らない名前を、黙って捨てずに断る。"""

    model_config = ConfigDict(extra="forbid")


class ConditioningImageArg(_StrictArg):
    """1枚のキーフレーム画像条件付け（``submit_generate`` / ``ChainClipArg`` 共通）。

    ``image_id`` は ``upload_image`` が返す ID。``crf`` はサーバー側の隠し
    フィールド（two_stage_hq専用のモック残骸。``Docs/MCP_SERVER_DESIGN.md``
    §2 の D8 で非公開）なので、ここには出さない。``frame_idx`` はサーバー側で
    ベースモデルの規則に寄せられる（0 は開始フレーム。LTX はそれ以外を 8n+1
    へスナップ・クランプ、MiniMax H3 は 0〜``num_frames``−1 の任意の
    フレームをそのまま使い、それより後ろは最後のフレームに寄せる。どちらも
    最大 10 枚。連結のクリップ1以降は ``ChainClipArg`` の説明のとおり）。``strength`` は省略
    （``None``）でベースモデルの既定になる（LTX は 0.8）。MiniMax H3 には
    強度が無く、値を指定すると 422 FEATURE_UNSUPPORTED（``keyframe_strength``）
    になる。
    """

    image_id: str
    frame_idx: int = 0
    strength: float | None = None


class LoraArg(_StrictArg):
    """IC-LoRAアダプタ1件の指定（``submit_generate`` / ``submit_chain`` 共通）。

    ``name`` は ``list_loras`` で得られる登録済みアダプタ名（ファイルパスでは
    ない）。参照動画を要する制御系（control）アダプタも ``loras`` の先頭に
    置く必要は無い（サーバーは制御系かどうかを並び順ではなく各アダプタの
    種別〔``list_loras`` の ``kind``〕で見分ける）。``audio_strength`` は映像軸
    （``strength``）とは独立した音声軸の適用強度（省略時は ``strength`` に
    追従、0は音声側の重みを無効化）。MiniMax H3 には音声側だけの強度が無く、
    ``audio_strength`` は無視される（サーバーが ``None`` に直す。422 には
    ならない）。ここにはバリデータを置かない（範囲・整合性チェックは
    サーバー側422が正本）。
    """

    name: str
    strength: float = 1.0
    audio_strength: float | None = None


class ReferenceArg(_StrictArg):
    """1件の参照素材（Ref2VA。``submit_generate`` / ``ChainClipArg`` 共通。
    **MiniMax H3 専用**）。

    ``kind`` は ``"picture"`` / ``"video"`` / ``"audio"``。``id`` はその種類の
    アップロードのID（``picture`` は ``upload_image`` の ``image_id``、``video``
    は ``upload_video`` の ``video_id``、``audio`` は ``upload_audio`` の
    ``audio_id``）。``slot`` は種類ごとの番号（1 から。プロンプトの札
    ``<Picture n>`` / ``<Video n>`` / ``<Audio n>`` の ``n`` と同じ）。
    ``max_sec`` は動画と音声で、先頭から使う秒数（省略なら 1 本 15 秒まで）。画像に
    付けると 422 になる。省略（``None``）のときは本文にキーごと載せない。
    本数と ``slot`` の範囲はサーバーが検査する（ここにはバリデータを置かない）。
    """

    kind: Literal["picture", "video", "audio"]
    id: str
    slot: int
    max_sec: float | None = None


class ChainClipSourceAudioArg(_StrictArg):
    """1クリップ自身の A2V の音声（``ChainClipArg.source_audio``。**MiniMax H3 専用**）。

    ``audio_id`` は ``upload_audio`` の ID。``strength``（0〜1）はそのクリップの
    音声をどれだけ固定するか、``offset_frames``（0 以上）はその音声のどこから
    使うか（フレーム数。そのクリップの先頭が音声のこの位置に重なる）。2 つとも
    省略（``None``）すると本文に載せず、サーバーの既定（0.5・0）になる。連結は
    音声を必ず作り直すので、1.0 でも元の波形はそのまま付かない。``source_video_id``・
    ``retake_video_id`` とは併用できず（422）、LTX では 422 FEATURE_UNSUPPORTED。範囲と
    長さの検査はサーバーが行う（ここにはバリデータを置かない）。
    """

    audio_id: str
    strength: float | None = None
    offset_frames: int | None = None


class ChainClipArg(_StrictArg):
    """チェーンの1クリップ分の指定（``submit_chain`` の ``clips`` の1要素）。

    ``prompt`` は省略・空・空白だけなら、チェーン全体の共通プロンプトだけが
    使われる。指定すると、共通プロンプトの後ろに半角スペース1つで追記される
    （Stage-1 用）。Stage-2（全体の仕上げ）は共通プロンプトだけを使う。
    ``conditioning_images`` はどのクリップにも置ける。``frame_idx`` は
    そのクリップの先頭から数え、クリップ1以降では、前のクリップと重なる先頭の
    位置（省略時の 0 も）は重なりの直後のフレームへ寄せられる
    （詳しくは ``submit_chain`` の説明）。
    ``num_frames`` の既定 49 は LTX の値（8n+1）。MiniMax H3 の連結は 17n+5
    なので、H3 で省略すると 422 VALIDATION_ERROR になる（必ず指定する）。
    ``references``（参照素材。H3 専用）は**そのクリップだけ**に効き、本数と
    ``slot`` の範囲の検査もクリップごとです。全クリップで同じ素材を使うときは、
    各クリップの ``references`` に同じ ``id`` を書いてください（アップロードは
    1 回でよく、専用の切り替えはありません）。
    ``source_audio``（そのクリップ自身の A2V。H3 専用）は、``submit_chain`` の
    ``source_audio_id`` を配るときも、こちらが優先されます。
    """

    prompt: str | None = None
    num_frames: int = 49
    conditioning_images: list[ConditioningImageArg] | None = None
    references: list[ReferenceArg] | None = None
    source_audio: ChainClipSourceAudioArg | None = None
