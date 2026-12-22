# 保存領域の方針と実構造（STORAGE_POLICY）

作成: 2026-08-01（オーナーディスカッションによる方針確定）

## 0. 設計原則（最重要・新機能を作る人へ）

> **Outputsは宝物、Uploadsは事実上の一時ファイル置き場。**

- `outputs/` に置くもの: ユーザーが失いたくない**成果物**（完成動画・そのレシピであるmetadata.json）。バックアップの対象はここだけ。
- `uploads/` に置くもの: 生成のために一時的に預かった**入力素材**。いつ消えても成果物の閲覧・再ダウンロードには影響しない、キャッシュとして扱う。
- **保存物を作らない機能は本書の適用対象外である。** 物体追尾は`outputs/`にも`uploads/`にも何も書かない（成果物はAviUtl2のタイムライン上のオブジェクトの書き換えだけである）。詳細は[`OBJECT_TRACKING_DESIGN.md`](OBJECT_TRACKING_DESIGN.md)を参照。
- **新しい機能を追加するとき、「消すことのできないもの」「後から必要になる唯一のコピー」をuploads/へ保存してはならない。** 永続させたいものはoutputs/（ジョブに紐づくならそのジョブのディレクトリ）へ。この原則はSD WebUIの思想（outputsだけが永続で、入力・中間物——例えばControlNetのプリプロセッサ抽出画像——は既定では保存されない）に合わせたもの。

## 1. 実構造（2026-08-01実測）

### uploads/（入力素材・キャッシュ）

| 系統 | レイアウト | ID形式 | 実装 |
|---|---|---|---|
| 画像 | `uploads/{image_id}/input.png`（PNGへ正規化・EXIF回転補正） | UUID | `services/upload_store.py` |
| 動画 | `uploads/videos/{video_id}/input{ext}`（リボン範囲トリム指定時はffmpegで切り出し`input.mp4`へ置換） | UUID | `services/video_upload_store.py` |
| 音声 | `uploads/audios/{audio_id}/input{ext}` | UUID | `services/audio_upload_store.py` |

- **Inpaintingのマスク動画も、ほかの動画と同じく`uploads/videos/`を通る**（`POST /upload/video`で預ける一時的な入力素材である。マスクの受け渡し契約の正本は[`INPAINTING_DESIGN.md`](INPAINTING_DESIGN.md) §6）。
- TTL・自動削除・一覧/削除APIは**存在しない**（`api/uploads.py`にはPOST3本のみ）。
- 実測（2026-08-01）: 画像243件/約281MB・動画137件/710MB・音声154件/127MB、合計534件・約1.1GB（最古は約1ヶ月前）。

### outputs/（成果物）

- `outputs/{job_id}/` に `output.mp4`・`metadata.json`（設定で有効時）・V2V結合後は`joined.mp4`。job_idはジョブ作成時に発行されるUUID。
- **（2026-10-07〜）Alpha Gen（動画からマットを作る機能）のジョブは、`output.mp4`（プレビュー用）に加えて、合成用の劣化しない灰色のマット`matte.mkv`（FFV1・元の寸法）を同じジョブのディレクトリに書く。** こちらも成果物である（`GET /jobs/{job_id}/matte`で取り出せる）。設計の正本は[`ALPHAGEN_DESIGN.md`](ALPHAGEN_DESIGN.md)。
- **（2026-10-15〜）Alpha Genの出口（第3弾）の成果物も同じジョブのディレクトリに書く。** 透過つきの動画`rgba.mov`（ProRes 4444）とその市松模様のプレビュー`alpha_preview.mp4`、色で塗りつぶした動画`chroma_<色>.mp4`は**成果物である**。それらを作った閾値と色を書いた`alpha_outputs.json`は、成果物ではなく**ジョブと一緒に残る記録**である（中間物でもない）。利用者がボタンを押したときに作り、同じ条件なら使い回し、条件を変えると上書きする。何本残るか・使い回しの条件は[`Videomni_Backend_Specification.md`](../Videomni_Backend_Specification.md) §6.3cが正本（決定事項は[`ALPHAGEN_DESIGN.md`](ALPHAGEN_DESIGN.md) §10）。`DELETE /jobs/{job_id}`でジョブのディレクトリごと一緒に消える。
- **（2026-09-24〜）`output.mp4`と`joined.mp4`は、既定で`metadata.json`と同じ生成条件をmp4の中（`comment`タグ）にも持つ。** 書き込みの条件・止め方・`file_size_bytes`の扱いなどの規則は[`Videomni_Backend_Specification.md`](../Videomni_Backend_Specification.md) §6.6が正本。
- **撮り直し・画角拡張・Inpainting・Alpha Genは、途中で作った窓とキャンバスをそのジョブのディレクトリに残す**（`_retake_window.mp4`／`outpaint_canvas.mp4`／`_outpaint_source.mp4`／`_inpaint_window.mp4`／`_inpaint_mask.mp4`／`inpaint_canvas.mp4`／`_alpha_window.mp4`／`alpha_reference.mp4`）。「何を入れたらこれが出たか」を後から確かめるための証拠であり、**uploads/へは書かない**——あちらは利用者がいつ消してもよい領域だからである（§0）。ジョブを消せば一緒に消える。**例外としてAlpha Genのエンジンが書く中間の`_alpha_engine.mp4`は、`matte.mkv`と`output.mp4`を書き終えたら削除する**（無劣化で大きく、窓と参照があれば「何を入れたらこれが出たか」は確かめられるため）。
- `DELETE /jobs/{job_id}`（終了済みジョブのみ）が`outputs/{job_id}`を削除する。これが唯一のディスク削除API。
- 実測（2026-08-01）: 433件・約1.5GB。
- 文書の根拠にする実験の記録は、別のリポジトリへ写す（§5）。

## 2. UploadsとOutputsの紐づけ

- **命名上の一貫性は無い**（両方UUIDだが独立に発行される）。
- **ジョブ→アップロードの追跡は可能**: `outputs/{job_id}/metadata.json`の`request`にリクエスト全体が保存されており、使用した`image_id`（conditioning_images）・`reference_video_id`・`source_video.video_id`・`source_audio.audio_id`がそのまま読める。チェーンジョブは`v2v.source_video_id`/`a2v.source_audio_id`の明示ブロックも持つ。
- **`metadata.json`に記録するファイルのパスは、保存領域からの相対形である**（`uploads/audios/<ID>/input.wav`・`outputs/<ジョブ>/inpaint_canvas.mp4`のように、`uploads/`・`outputs/`から始まる形。**絶対パスは書かない**）。フォルダの改名・移設で壊れず、mp4に埋め込んで人に渡してもPCのユーザー名が漏れないためである。対象は名前が`path`で終わるキーの値で、変換の規則は[`Videomni_Backend_Specification.md`](../Videomni_Backend_Specification.md) §6.6が正本。この形になる前に作られたジョブの`metadata.json`は書き換えていないので、古いジョブには絶対パスが残っている。
- **アップロード→ジョブの逆引きは不可能**（参照カウント・使用履歴の類は無い）。突き合わせるには全metadata.jsonのID全文検索が必要。

## 3. ユーザー向けのディスク整理ルール

- **バックアップすべきはoutputs/だけ**。整理は`DELETE /jobs/{id}`またはジョブディレクトリ削除で1ジョブ単位。
- **uploads/はバックエンド停止中なら丸ごと削除して安全**。完了済みジョブの閲覧・再ダウンロード・Joinには影響しない（成果物と結合用の素材末尾はoutputs側に保存済み）。アップロードIDを掴んでいるのは実行中のUIセッションだけなので、次に使うときは自動で再アップロードされる。
- **稼働中のuploads/削除は避ける**: バッチ実行中のキャッシュ（同一画像/参照動画のIDを複数行が使い回す）や、画面のスロット引き継ぎが保持しているIDが404になり、以後のGenerateが失敗する。

## 4. 将来の改善候補（台帳: [`PENDING_TASKS.md`](PENDING_TASKS.md) §4-23）

- OutputsとUploadsの一本化案（「同じジョブのものは同じディレクトリへ」）は2026-08-01の議論で**スコープ外**とした。理由: アップロードはジョブ誕生前に起きる／1アップロードを複数ジョブが使い回すためコピーは重複を生む／SD WebUIの思想とも方向が異なる。
- 軽い改善として「**起動時に古いuploadsを自動掃除**（年齢ベースGC。例: 7日超を削除）」が有力。metadata.jsonの紐づけを使えば「どのジョブからも参照されない孤児のみ削除」も実装可能だが、キャッシュと割り切るなら年齢ベースで十分。

## 5. 実験の記録の保管先（Nz-Videomni-Research）

実験と計測の記録のうち文書が根拠として参照するものと、役目を終えた文書は、別のリポジトリ [Nz-Videomni-Research](https://github.com/Rootport-AI/Nz-Videomni-Research)（以下 Research）に置く。

- **実験は`outputs/`で行い、文書の根拠にするときに、Researchの`Docs/Outputs-archive/<回の名前>/`へ写す。** 何をどう写すかの正本は、Researchの[`Docs/Outputs-archive/README.md`](https://github.com/Rootport-AI/Nz-Videomni-Research/blob/main/Docs/Outputs-archive/README.md)。
- **プッシュはResearchが先、このリポジトリが後。** 文書のリンク先を先に公開しておくためである。どちらも、毎回プッシュの前に個人情報が無いことを確かめる。
- **文書やコードのコメントにある`Docs/Outputs-archive/…`（`Outputs-archive/…`とも書く）という文字は、Researchの同じパスを指す。** 移した文書の名前も同じである。
