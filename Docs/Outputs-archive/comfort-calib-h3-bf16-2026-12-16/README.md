# 台帳 1-291（MiniMax H3 の BF16 のブロックを含む重みの快適上限の較正）の記録の複写（2026-12-16）

一部のブロックを BF16 のまま残した MiniMax H3 の重み（重みの形式の種類 `bf16_blocks`。Sulphur-3 keepB0-1-49 と 10Eros int8HQ）の快適上限を測った記録のうち、文字の記録だけをここへ写しました。**結論と数値の正本は記録簿 [`../../VERIFICATION_LOG.md`](../../VERIFICATION_LOG.md) §254** です。線の判断に要る値と規則の形は快適上限表 [`../../COMFORT_LIMIT_TABLE.md`](../../COMFORT_LIMIT_TABLE.md) §22、台帳の記録は [`../../PENDING_TASKS_CLOSED.md`](../../PENDING_TASKS_CLOSED.md) 1-291 にあります。

一次記録は、git 管理外の `outputs/comfort-calib-h3-bf16-2026-12-16/`（計測の作業場所）にあります。下の表のパスは、その中のパスと同じです。ただし `analysis/check_results_bf16.py` だけは、原本では作業場所の直下（`outputs/comfort-calib-h3-bf16-2026-12-16/check_results_bf16.py`）にあり、ここでは集計の台本と出力をまとめるため `analysis/` に入れました。計画の写し `計画.md` の原本は、監督の作業フォルダ（scratchpad。git 管理外）の `plan_1-291.md` です。

## 写したもの

`.md` と `.txt` の先頭には、複写の断り書きを 1 行（と空行）足しました。その後ろは元のファイルのままです（`progress.md` の 1 か所だけ例外。下の「個人情報の除去」）。`.py`・`.json`・`.diff` は中身のままです。

| ファイル | 中身 |
|---|---|
| `README.md` | 本ファイル（写したもの・写さなかったもの・正本の所在） |
| `RESULTS.md` | 結果の集計（結論・解像度ごとの境界・線の候補での印の位置・仮説の照合・Turbo LoRA の点・読み〔推測を含む〕・検査）。`analysis/check_results_bf16.py` が組み立てたもので、数を手で打っていない |
| `progress.md` | 計測担当の時系列の記録（準備・工程ごとの点の表・監督への区切りの報告・片付け・集計） |
| `計画.md` | 監督の計測の計画（用語と判定の規則・前提の裏取り・利用者の既定との突き合わせ・較正台の変更・仮説・打つ点・止める条件・結論の形・片付け） |
| `analysis/check_results_bf16.py` | 作業場所の `runs/` の記録から全点の値と判定を組み直し、計画・要求・判定と突き合わせて、`analysis/` の 2 つと `RESULTS.md` を出す台本（原本は作業場所の直下） |
| `analysis/results.json`・`analysis/results_table.md` | `check_results_bf16.py` の出力（全点の値・検査 531 件・線の候補・印の位置・仮説の照合） |
| `calib_bf16.diff`・`mkplan_bf16.diff`・`dryrun_validate_bf16.diff` | 較正台の差分（11-13 の較正台に足した分。受け皿の行を `run.json` に残す・Turbo LoRA の強さを 1.0 にする・既定 off のスイッチが送られていないことを検算で確かめる） |
| `load_int8.txt`・`load_s3.txt`・`load_e10.txt` と、それぞれの `*_output.txt` | 重みを読み込んだ直後の確認（`GET /models` の active と `transformer_quant_class`、ワーカーの `LOAD_OK` の層の数と形式、ファイルの大きさ。`*_output.txt` は読み込みの応答と active の照合） |
| `git_state_*.txt` | 開始時・各重みの読み込みの前・立て直しの前・終了時の git の状態（HEAD と作業ツリーの差） |
| `restore_state_output.txt`・`load_restore.txt`・`unload_output.txt`・`state_compare.txt` | 片付けの確認（重みの選択を元に戻した読み込み・パイプラインの解放・開始時の状態との突き合わせ） |

## 写さなかったもの

どれも原本の `outputs/comfort-calib-h3-bf16-2026-12-16/` にあります。

- 点ごとの記録 `runs/<label>/`（`run.json`〔点ごとの正本〕・`metadata.json`・`point.json`・`request.json`・`job.json`・`wddm.csv` ほか）。サーバーのログの切り出しを含むので、写していません。**作業場所にだけあります。**
- 状態のファイル（`original_state.json`・`server.pid`・`luid.json`・`preflight_*`・`calib/` ほか）。
- キーフレームの画像 `keyframe_f0.png`（sha256 と大きさは `progress.md` の準備の節と `計画.md` §2）。
- 計画ファイル `plans/`、ログ（`drive2_*.log`・`rp_*.txt`・`cool_*.txt` ほか）、そのほかのコマンドの出力（`*_output.txt` のうち上の表に無いもの）、`commit_log.csv`（主メモリのコミット量の監視）・`manifest.jsonl`（投入の記録）。
- 較正台と台本の本体（`calib.py`・`mkplan.py`・`drive2.sh`・`sum.py` ほか。差分だけを写しました）と、自己試験 `selftest/` と事前の書き出し `dryrun/`。作業場所の `README.md`（11-13 から写した較正台の使い方）も写していません。

## 個人情報の除去

写したファイルと計画の写しを、すべて利用者のフォルダの名前で検索しました。該当は `progress.md` の 3 行目（計画の正本を指す絶対パス。利用者のフォルダを含む）の 1 か所だけで、リポジトリからの相対の書き方（本フォルダの `計画.md`）に直しました。そのほかの本文は原本のままです。
