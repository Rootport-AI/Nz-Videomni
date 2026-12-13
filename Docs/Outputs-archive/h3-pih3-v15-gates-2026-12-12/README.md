# pi-H3 v1.5 の実機の確認（GPU）の台本

**これは 2026-12-13 の時点の写しです。** 元のフォルダーは git の追跡外の `outputs/h3-pih3-v15-gates-2026-12-12/` で、回すときはそちらの台本を使います（mp4・メタデータ・ログ・`_rt/` は写していません）。

計画の「確認 → GPU」の 3 項目（B0・R・A2）を回す台本です。手順・関門・記録の形は `Docs/Outputs-archive/h3-pih3-gates-2026-11-23/h3_pih3_gates.py` に倣っています。台本はアプリ側の仮想環境（`.venv`）で動き、torch を読み込みません。項目ごとに一時の設定（`_rt/`）と専用のポート（18699）でバックエンドを起動し、終わると `finally` で止めます。

| 項目 | いつ | 中身 | GPU の目安 |
|---|---|---|---|
| B0 | **C2 をコミットする直前**（C2 の前のコード） | P1 と同じ要求で v1.0 4steps を 1 本。ストリームの MD5 を保存し、P1 の MD5 と同じかを参考として記録 | 約 3〜5 分 |
| R | C2・C3 のコミットと、v1.5 の導入のあと | 常駐 on の 1 セッションで 4steps → v15_4steps → 4steps。1 本目と 3 本目が B0 と一致、2 本目は v1.5 の記録の検査 | 約 10〜15 分（3 本） |
| A2 | R のあと | v15_2steps を 1 本。v1.5 の記録の検査 | 約 3〜5 分 |

1 本あたり約 3〜5 分です（バックエンドの起動と重みの読み込みを含む）。

## 回す前の約束

- **項目ごとにオーナーの了承をもらってから回します。**
- **オーナーは、先に自分のバックエンド（ポート 18620）を止めます。** 関門が止まっていることを確かめ、動いていれば断ります。
- **ライブの項目が動いている間は、全体の vitest・tsc・build を走らせません。** 以前、主記憶の取り合いで CUDA のメモリ不足が起きました。テストやビルドは、項目が終わってから順番に走らせます。
- 関門（各項目の前）: ポート 18620 で何も待ち受けていない・エンジンのワーカーのプロセスが残っていない・GPU の使用量が 3,072 MiB 以下。どれかに当たれば、その項目を断ります。
- 前提（関門の前）
  - B0: 作業ツリーが v1.5 の選択をまだ受け付けない（C2 が入っていない）。入っていれば断ります（承知の上なら `--allow-b0-after-c2`）。
  - R: B0 の MD5 があり、C2 が入り、v1.5 の 4 ステップ版が導入済み。
  - A2: C2 が入り、v1.5 の 2 ステップ版が導入済み。

## コマンド（リポジトリの直下で、この順に）

PowerShell の例です。Git Bash では `G=outputs/h3-pih3-v15-gates-2026-12-12/h3_pih3_v15_gates.py` として、`.venv/Scripts/python.exe -X utf8 $G …` と同じ引数で回します。

```powershell
$G = "outputs\h3-pih3-v15-gates-2026-12-12\h3_pih3_v15_gates.py"

# 1. GPU を使わない確認（いつでも可）
.\.venv\Scripts\python.exe -X utf8 $G --dry-run

# 2. オーナーがバックエンドを止めたあと、関門だけを確かめる
.\.venv\Scripts\python.exe -X utf8 $G --gate-check

# 3. C2 をコミットする直前（オーナーの了承のあと）
.\.venv\Scripts\python.exe -X utf8 $G --live --only B0

# 4. C2・C3 のコミットと v1.5 の導入（install-MiniMaxH3-pi-H3.bat で 2）のあと
.\.venv\Scripts\python.exe -X utf8 $G --dry-run        # R と A2 が「ready」になることを見る
.\.venv\Scripts\python.exe -X utf8 $G --gate-check
.\.venv\Scripts\python.exe -X utf8 $G --live --only R   # オーナーの了承のあと

# 5. A2（オーナーの了承のあと）
.\.venv\Scripts\python.exe -X utf8 $G --live --only A2

# 6. 一覧の作り直し（任意。ライブの終わりにも自動で作ります）
.\.venv\Scripts\python.exe -X utf8 $G --post-only
```

- 終了コード: 0＝回した（判定は記録の中）、1＝関門・前提で断った、2＝引数の誤り、3＝ジョブの失敗・不合格・止めた印。
- 「合格」以外の判定になると `runs/_halt.json` を書き、後の項目は断ります。原因を確かめてから `--continue-after-halt` を付けて進みます。済んだ項目を回し直すときは `--redo`（前の記録は `runs/<項目>.old-<時刻>` に移します）。

## 記録

- `summary.md`（オーナー向けの一覧）・`summary.json`
- `runs/<項目>/result.json`（項目ごとの記録）、`runs/<項目>/*.mp4`・`*.metadata.json`・ワーカーとサーバーのログの切り出し
- `dry_run.json`・`gate_check.json`・`logs/`

## オーナーの視聴（最小の組。見比べを含めて約 3 分）

`summary.md` と、ライブ・`--post-only` の終わりの表示に、パスが出ます。

- R の 1 本目（v1.0 4s）: `runs\R\R1_4steps.mp4`
- R の 2 本目（v1.5 4s）: `runs\R\R2_v15_4steps.mp4`
- 任意: A2（v1.5 2s）: `runs\A2\output.mp4`

## 注意

- R の 1 本目は、セッションの最初のジョブです。常駐の本体がまだ無いので、エンジンは `resident_dropped` を書きません。そのため、`resident_dropped` は 2 本目（期待 `"4steps"`）と 3 本目（期待 `"v15_4steps"`）だけで判定し、1 本目は記録だけします。3 本とも「本体をファイルから組み直した」（`dit_source` が `file`）ことは判定に入れます。
- GPU が P1 のときと違います（P1 の記録は RTX 4070 Ti SUPER、2026-12-12 の `--gate-check` は RTX 3080 Laptop GPU）。そのため B0 の MD5 は P1 と違うことがありえます。P1 との比較は参考で、R は B0 と比べます。時間の目安も、P1 の 78 秒より長めに見ています。
