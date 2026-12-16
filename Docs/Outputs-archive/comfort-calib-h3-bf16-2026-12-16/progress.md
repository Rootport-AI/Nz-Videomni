> 複写（スナップショット）: 原本 `outputs/comfort-calib-h3-bf16-2026-12-16/progress.md`（git 管理外）・複写日 2026-12-16。3 行目の計画の正本のパス（利用者のフォルダを含む絶対パス）だけ、複写のときにリポジトリからの相対の書き方に直した

# progress（台帳 1-291 MiniMax H3 の BF16 のブロックを含む重みの快適上限・2026-12-16）

計画の正本: `Docs/Outputs-archive/comfort-calib-h3-bf16-2026-12-16/計画.md`（写し。原本は監督の作業フォルダ〔scratchpad〕の `plan_1-291.md`。git 管理外）（案 B。監督の回答 1〜8 付き）。

## 準備（10:56〜11:02・GPU なし）
- 10:56 始める前の確認: 18620 番は空き。`engine.worker`・`main.py` のプロセスなし。AviUtl2 なし。nvidia-smi 740MiB（C+G のみ）。
- git: HEAD 7b4a51fc・dev・作業ツリーの差なし（git_state_start.txt）。
- 作業場所を作り、11-13 から計画 §4.1 のものだけを写した（計測の台本 7・集計の台本 5・監視の台本 2・selftest の台本 3 本と試験用の入力 3 フォルダ・keyframe_f0.png・README.md・対照の計画 3 本）。
- keyframe_f0.png: sha256 2c9ec216…698a・738,913 バイト（計画 §2 と一致）。
- 変更 5 つ（計画 §4.2）:
  1. 固定パス 8 か所（drive2.sh 2・mk.sh・rp.sh・wait.sh・cool.sh・commit_table.py・digest.py）。旧い名前の検索は 0 行。改行は LF のまま。
  2. mkplan.py の H3_TURBO_STRENGTH を 0.8 → 1.0（mkplan_bf16.diff）。
  3. 煙の計画 2 本（mk.sh の SMOKE で作成・preflight rc 0）。
  4. calib.py: ジョブの区間のワーカーのログから `BlockSwap prefetch ready:` の行を `worker_conditions.prefetch_ready_lines` に、`ring of N x M MB` を `worker_conditions.arenas_ring`（slots・slot_mb・total_mb・ring_off）に写す。判定には使わない（calib_bf16.diff）。
  5. selftest/dryrun_validate.py: 製品の検証の後に 6 つのスイッチを表示し、off でなければ失敗（dryrun_validate_bf16.diff）。
- 自己試験（門にしない）: 11-03 の作業場所は、自己試験が名指しする 17 本の計画ファイルだけを名前で写した（フォルダの一覧はしていない）。実行は scratchpad の run_with_plans.py（PLANS_DIR をその写しへ、参照素材と keyframe の解決先を 11-13 の作業場所へ）。
  - 変更の前: parser 289 件・失敗 0、analyse 43 件・失敗 0。
  - 変更の後: parser 289 件・失敗 0、analyse 43 件・失敗 0。前後の出力の差は 3 行で、どれも節 I の時刻だけ。
  - 自己試験は過去のログの行を読んで照合する作りなので、出力は件数と失敗の名前だけを見た（ログの中身は見ていない）。
- 計画 13 本の preflight は全て rc 0（警告はステップ 4・seed 固定のみ）。予測の S は計画 §6 と一致（4,784・38,984・151,808・70,144・143,972・18,464・139,882）。
- dry-run 13 本 → dryrun_validate.py: 13 本とも製品の検証を通り、6 つのスイッチは全て off（selftest/dryrun_validate_output.txt）。対照の 3 本の要求は 11-13 の request.json と image_id 以外で一致。
- 11:02 サーバー起動（run.ps1 を Start-Process・最小化）: powershell 11728 → python 29168（.venv main.py）→ python 29632（18620 で待ち受け）。conhost 17740。
- 11:02 `server start --pid 11728`: original_state.json の MiniMaxH3 transformer = h3ErosMax_beta5_3178732_int8_TURBO_Hybrid（計画どおり）。
- 11:02 luid: luid_0x00000000_0x0000f5ec_phys_0（749.4MB）。commit_monitor.ps1 を起動（PowerShell PID 8592・約 3 秒おき）。主メモリのコミット 21.27／139.30GiB（15.3%）。

# 工程 1（int8 の対照。transformer=default）
- 11:02:44 git_state_load_int8.txt（7b4a51fc・差なし）。load rc 0（3.7 秒。応答・/models の active とも default）。
- load_int8.txt: transformer_path …/minimax_h3_fl2va_pruned_int8_convrot.safetensors（20,970,379,616 バイト）・LOAD_OK quant_layers 200・{"int8_tensorwise": 200}・fp8_mode null・/models の transformer_role fl2va・transformer_quant_class int8。
- 11:03〜11:06 idle-calib 3 分 rc 0: dedicated 中央値 1,001.2MB・shared 中央値 161.5MB・182 標本。nvidia-smi 994MiB。
- 最初の点なので 11:06:24〜11:08:54 手で 150 秒待った。

| ラベル | 形 | 判定 | 開始〜終了 | S（predict／実測） | cap | 予約の山（denoise／decode） | 割り当ての山（denoise／decode） | retries | inactive_split | 1 ステップ秒（meta／log） | 所要秒 | 受け皿 | used_ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| warm__default | 640×384×56・K=1 | smoke（completed） | 11:08:57〜11:09:43 | 4,784／4,784 | 14,023 | 3,848／5,382 | 3,816／5,062 | 0 | 92 | 1.917／1.725 | 46 | 6×371.1MB | 真 |
| b1080_int8 | 1920×1088×56・K=1 FIRST | baseline（completed。共有メモリの中央値 denoise 1,688.8MB・n=78／decode 1,697.2・n=33） | 11:12:19〜11:14:30 | 38,984／38,984 | 13,999 | 5,866／10,486 | 4,340／8,143 | 0 | 616 | 19.795／19.625 | 130 | 6×371.1MB | 真 |

- warm__default: 11-13 の値（予約 3,848／5,382・割り当て 3,816／5,062・cap 14,023・inactive_split 92）と全て一致。ワーカーの generate: 行は keep_reference_latents=False keep_text_conditioning=False te_combined_read=False で、pi_h3=・sol_vae=・spark_h3= の部分なし。metadata.json に pi_h3_used・sol_vae_used・spark_h3_used なし。
- b1080_int8: 予約・割り当て・cap・retries・inactive_split が 11-13 と全て一致。スイッチの確かめも煙と同じく合格。
  - **共有 GPU メモリの水準が 11-13 より約 +513MB 高い**（denoise の中央値 1,688.8MB。11-13 は 1,175.4MB）。wddm.csv では、ジョブの頭（11:12:19）は 1,185MB で、約 10 秒後のテキストエンコーダーの段で 1,697MB に上がり、ジョブの終わりの後も 1,696MB のまま。煙の点（読み込み後の最初のジョブ）では上がっていない（denoise 1,159.7MB）。
  - 推測: 2026-11-29 から常に on のテキストエンコーダーの先読みの置き場（主メモリの 512MiB）が、ピン留めのメモリとして共有 GPU メモリに数えられている。判定は同じ腕の基準点との差なので、基準点もこの水準で測れていれば判定には響かない。baseline_health の「過去の帯から 300MB 以上外れた」は警告だけ（判定に使わない）。
  - 製品のコードの記述（`engine_h3/unbuffered_read.py` の冒頭）: テキストエンコーダーの読み込みは 2**29 バイト（512MiB）の置き場を使い、CUDA ではピン留めで確保し、確保した後はプロセスが持ち続けて次の段で使い回す。上の推測と合う。

| ラベル | 形 | 判定 | 開始〜終了 | S（predict／実測） | OOM の段・場所 | OOM の文（要求・free・許可・割り当て・予約済みの空き） | 何ステップ目 | 1 ステップ秒（log） | 所要秒 | Δ共有 denoise（n） | load_ok_dit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s1080_362_int8 | 1920×1088×362・K=1（基準 b1080_int8） | **OOM**（failed・oom_vram16）。denoise（線に数える）・`*.py:159 block_forward` の `o = torch.empty((s, inner), …)` | 11:17:07〜11:23:24 | 223,604／223,604（worker_log） | denoise | 2.99 GiB・3.89 GiB・13.67 GiB・6.94 GiB・3.84 GiB | 2 ステップ目（1/4 を 351.7 秒で完走） | 351.7 | 377 | −21.6（350） | int8_tensorwise 200 |

- **対照の合否（計画 §6.1・§7 の 1）: 合格**。OOM の文の 4 つの数（要求 2.99・割り当て 6.94・予約済みの空き 3.84・許可 13.67GiB）と free 3.89GiB は 11-13 と全て一致。OOM の場所（denoise・block_forward の `o` の確保・2 ステップ目）も同じ。1 ステップ目の秒は 351.7（11-13 は 352.9）。traceback の行番号だけ違う（11-13 の *.py:147 → 今回 :159。コードの行の移動）。
- error は空でなかった（取り直しは不要）。OOM の後の /status: pipeline_loaded false・unloaded・キュー空（completed 2・failed 1）。nvidia-smi 742MiB。主メモリのコミット 18.13／139.30GiB（13.0%）。この点の間のコミットの山 58.85GiB（42.2%）。
- 工程 1 終了（11:25）。ここで止めて監督へ報告（区切り 1）。
- 11:25 区切りの片付け: commit_monitor（PID 8592）を止めた（commit_log.csv の最後の行 11:25:13・18.22／139.30GiB・13.1%）。残っているのはサーバー（powershell 11728 → python 29168 → python 29632）だけ。ワーカーの孤児なし。再開のときは commit_monitor を起動し直す（commit_log.csv に追記）。

# 区切り 1 の後（監督の返信 11:26 頃）
- 監督: 対照は合格。工程 2 を計画どおりに始める。追加の注意: ある点が「VRAM 溢れ」と判定され、その増分が「約 +500MB・テキストエンコーダーの段で上がる」型に一致するときは、溢れとして数えずに止めて報告する。逆の向き（基準点より低い水準）は記録だけ。

# 工程 2（Sulphur-3。transformer=Sulphur-3_Ref2VA-hybrid_mid_int8_convrot_keepB0-1-49）
- 11:26:18 commit_monitor を起動し直した（PowerShell PID 12068・commit_log.csv に追記）。AviUtl2 なし・ワーカーの孤児なし・nvidia-smi 751MiB。
- 11:26:28 git_state_load_s3.txt（7b4a51fc・差なし）。load rc 0（8.1 秒。応答・/models の active とも Sulphur-3_…）。
- load_s3.txt: transformer_path …/Sulphur-3_Ref2VA-hybrid_mid_int8_convrot_keepB0-1-49.safetensors（22,104,811,854 バイト）・LOAD_OK quant_layers 235・{"int8_tensorwise": 235}・fp8_mode null・quant_specs 2 種（int8_tensorwise/convrot=False/g256 と convrot=True/g256）・/models の transformer_quant_class bf16_blocks（transformer_role null）。計画 §6.2 の期待どおり。
- 11:26〜11:29 idle-calib 3 分 rc 0: dedicated 中央値 1,005.2MB・shared 中央値 145.9MB・182 標本。nvidia-smi 999MiB。

| ラベル | 形 | 判定 | 開始〜終了 | S（predict／実測） | cap | 予約の山（denoise／decode） | 割り当ての山（denoise／decode） | 余裕（cap−予約 denoise） | retries | inactive_split | 1 ステップ秒（meta／log） | 所要秒 | 共有中央値 denoise／decode（n） | 受け皿 | used_ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| warm__Sulphur-3_… | 640×384×56・K=1 | smoke（completed） | 11:30:13〜11:30:59 | 4,784／4,784 | 14,023 | 6,056／5,362 | 6,014／5,061 | — | 0 | 117 | 2.02／1.775 | 46 | 2,704.6（7）／2,704.6（8） | 6×738.3MB | 真 |
| b1080_s3 | 1920×1088×56・K=1 FIRST | baseline（completed） | 11:33:34〜11:35:49 | 38,984／38,984 | 13,999 | 8,214／10,462 | 6,568／8,142 | 5,785 | 0 | 528 | 20.593／20.425 | 134 | 2,705.1（81）／2,696.4（34） | 6×738.3MB | 真 |

- 仮説 1（受け皿の増分 +2,204MiB）: 煙の点の割り当ての山 6,014 − int8 の 3,816 = **+2,198MiB**（予約は 6,056 − 3,848 = +2,208）。計画 §7 の 2 の「300MiB 以上ずれる」に当たらない。基準点は割り当て 6,568（int8 4,340 より +2,228。計画の見込み 6,550〜6,750 の中）、予約 8,214（+2,348）。復号の段の山は int8 と同じ（予約 10,462／int8 10,486・割り当て 8,142／8,143）。受け皿の行 `ring of 6 x 738.3 MB`（CPU masters 19,560MB・最大のブロック 738.3MB。int8 は 18,554MB・371.1MB）。
- スイッチの確かめ（計画 §4.4 の 4）: 煙の点・基準点とも generate: 行に pi_h3=・sol_vae=・spark_h3= なし、keep_reference_latents=False keep_text_conditioning=False te_combined_read=False。metadata.json に *_used の 3 つなし。
- 共有 GPU メモリ: 煙の点では、テキストエンコーダーの段で 154 → 656MB（約 +500。int8 の煙では見えなかった）、ノイズ除去の段で 2,704.6MB に上がり、そのまま保たれた。基準点はジョブの頭から 2,695MB で、ノイズ除去の中央値 2,705.1MB。int8 の基準点（1,688.8）より約 +1,016MB 高い（推測: ブロックの先読みのピン留めの置き場が、最大のブロックの大きさに比例して倍になった分）。基準点の中では水準は平らで、判定の物差しとして使える。

## 木 1080（基準点 b1080_s3）
| ラベル | 判定 | 開始〜終了 | S（predict／実測） | cap | 予約の山（denoise／decode） | 割り当ての山（denoise／decode） | 余裕 | retries | inactive_split | 1 ステップ秒（meta／log） | 所要秒 | Δ共有 denoise／decode（n） | 降格 | 受け皿 | used_ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s1080_243_s3（初手） | **comfortable**（completed） | 11:38:26〜11:53:00 | 151,808／151,808 | 13,999 | 13,022／10,512 | 12,648／8,224 | 977 | 9 | 3,376 | 178.268／178.05 | 874 | −4.0（710）／−1.9（142） | なし | 6×738.3MB | 真 |
- s1080_243_s3: 見込み（快適・余裕約 450MiB）より余裕が大きい（977MiB）。木に従い 1 段上の s1080_260_s3 へ（mk.sh・preflight rc 0・dry-run の検証 0 件の失敗・predict S 162,064）。
| s1080_260_s3（1 段上） | **comfortable**（completed） | 11:55:37〜12:11:48 | 162,064／162,064 | 13,999 | 13,596／10,526 | 13,200／8,233 | 403 | 9 | 3,603 | 200.053／199.85 | 971 | −36.9（797）／−3.2（152） | なし | 6×738.3MB | 真 |
- s1080_260_s3: 見込み（OOM・約 −110MiB）は外れ、快適（余裕 403MiB）。計画 §5 の仮説 5（甘く出る）の側。木に従い、さらに 1 段上の s1080_277_s3 へ（predict S 172,322・preflight rc 0・検証の失敗 0）。277 も快適なら初手から 2 段上なので止めて報告する。

| ラベル | 判定 | 開始〜終了 | S（predict／実測） | OOM の段・場所 | OOM の文（要求・free・許可・割り当て・予約済みの空き） | 何ステップ目 | 1 ステップ秒（log） | 所要秒 | Δ共有 denoise（n） | load_ok_dit |
|---|---|---|---|---|---|---|---|---|---|---|
| s1080_277_s3（2 段上） | **OOM**（failed・oom_vram16） | 12:14:25〜12:22:12 | 172,322／172,322（worker_log） | denoise（線に数える）。確保の行は `v_fp8 = torch.empty(v_transposed_permutted.shape, dtype=torch.float8_e4m3fn, device=v.device)`（traceback の途中が切られてファイル名は見えない。行の中身から、SageAttention の v の fp8 量子化の確保と読める＝推測。11-13 の w4a8・Eros の 345 は同じ関数の 1 つ前の確保 `v_transposed_permutted = torch.empty(...)` だった） | 170.00 MiB・1.08 GiB・13.67 GiB・13.26 GiB・328.75 MiB | 3 ステップ目（1/4・2/4 を完走。2 ステップで 446.7 秒） | 223.35 | 468 | −11.0（445） | int8_tensorwise 235 |

- **木 1080 の結論: c=260（S 162,064）・U=277（S 172,322。OOM 1 回・denoise・sage の中＝推測）**。見込み（c=243・U=260）より 1 段上（初手から 1 段のずれで、計画 §6.2 の木の範囲内）。快適の回数は 243 と 260 が各 1。c の 2 回目（s1080_260_s3_r2）はまだ。
- OOM の後の /status: unloaded・pipeline_loaded false・キュー空（completed 6・failed 2）。次の点の頭で drive2.sh の recover() が Sulphur-3 を読み込み直し、煙の計画で暖機する。
- 12:23 区切り 2（1920×1088 の木の終わり。K=0・Turbo・10Eros のフレーム数がここで決まる）で止めて監督へ報告。次の予定: s1080_260_s3_r2 → s1080_277_k0_s3（K=0・predict S 168,234。計算は較正台の token_counts_h3 で、計画ファイルはまだ作っていない）→（快適なら）_r2 → b1440_s3 …

# 区切り 2 の後（監督の返信 12:23 頃）
- 監督: 了承。報告の次の予定 1〜5 の順に工程 2 の残りを進める。K=0 は 277（事前検査で S 168,234 を確かめる）。2560×1472 の初手は 124 のまま（動かさない）。Turbo の点は 260。工程 2 の終わり（区切り 3）で止める。10Eros にはまだ進まない。
- 12:23:47 commit_monitor を起動し直した。計画 s1080_260_s3_r2（predict S 162,064）と s1080_277_k0_s3（K=0・**predict S 168,234**・要求の鍵は conditioning_images なしの 11 個）を作り、preflight rc 0・dry-run の検証の失敗 0。

| ラベル | 判定 | 開始〜終了 | S（predict／実測） | cap | 予約の山（denoise／decode） | 割り当ての山（denoise／decode） | 余裕 | retries | inactive_split | 1 ステップ秒（meta／log） | 所要秒 | Δ共有 denoise／decode（n） | 降格 | 受け皿 | used_ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s1080_260_s3_r2（c の 2 回目） | **comfortable**（completed）。recover（12:24:46 load Sulphur-3 rc 0・応答と /models の active 一致・idle-calib 1 分・暖機 warm__…_rec1216122552 completed〔予約 6,056／割り当て 6,014。共有メモリは暖機の中で 2,703.9MB まで上がった〕・冷却 150 秒）の後 | 12:29:02〜12:45:13 | 162,064／162,064 | 13,999 | 13,596／10,526 | 13,200／8,233 | 403 | 9 | 3,603 | 200.078／199.875 | 971 | −22.4（797）／−10.9（152） | なし | 6×738.3MB | 真 |
- s1080_260_s3_r2: 1 回目と予約・割り当て・retries・inactive_split が全て一致（差 0）。**c=260 は 2 回快適で確定**。
| s1080_277_k0_s3（K=0。基準 b1080_s3 を共用） | **comfortable**（completed） | 12:47:52〜13:05:08 | 168,234／168,234 | 13,999 | 13,908／10,518 | 13,511／8,240 | **91** | 9 | 3,727 | 214.095／213.9 | 1,036 | −19.5（852）／−10.8（162） | なし | 6×738.3MB | 真 |
- s1080_277_k0_s3: 見込み（境目・余裕約 130MiB）どおりの境目で快適（余裕 91MiB）。K=0 の text は 30 行（S の差は K=1 の 277 より −4,088 行）。快適なので 2 回目 s1080_277_k0_s3_r2 へ。
| s1080_277_k0_s3_r2（K=0 の 2 回目） | **comfortable**（completed） | 13:07:47〜13:25:01 | 168,234／168,234 | 13,999 | 13,908／10,518 | 13,511／8,240 | 91 | 9 | 3,727 | 214.075／213.9 | 1,034 | −19.5（853）／−13.5（162） | なし | 6×738.3MB | 真 |
- s1080_277_k0_s3_r2: 1 回目と予約・割り当て・retries・inactive_split が全て一致。**K=0・S 168,234 は 2 回快適で確定**。1920×1088 の帯: 快適だった S の最大 168,234（K=0・277）・OOM だった S の最小 172,322（K=1・277）。

## 1440（基準点 b1440_s3）
| ラベル | 判定 | 開始〜終了 | S（predict／実測） | cap | 予約の山（denoise／decode） | 割り当ての山（denoise／decode） | 余裕 | retries | inactive_split | 1 ステップ秒（meta／log） | 所要秒 | 共有中央値・Δ denoise／decode（n） | 降格 | 受け皿 | used_ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b1440_s3 | baseline（completed） | 13:27:37〜13:32:12 | 70,144／70,144 | 13,999 | 10,802／14,800 | 8,270／10,768 | 3,197 | 0 | 1,002 | 49.56／49.35 | 275 | 2,699.9（197）／2,691.5（56） | なし | 6×738.3MB | 真 |
- b1440_s3: 割り当て 8,270 は int8（11-13 の b1440_int8 5,709）より +2,561（計画の見込み +2,200〜2,600 の中）。予約は 10,802（int8 8,214 より +2,588）。復号の段の山は int8 と同じ（14,800／10,768）。

| ラベル（木 1440・基準点 b1440_s3） | 判定 | 開始〜終了 | S（predict／実測） | cap | 予約の山（denoise／decode） | 割り当ての山（denoise／decode） | 余裕 | retries | inactive_split | 1 ステップ秒（meta／log） | 所要秒 | Δ共有 denoise／decode（n） | 降格 | 受け皿 | used_ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s1440_124_s3（初手） | **comfortable**（completed） | 13:34:49〜13:48:06 | 143,972／143,972 | 13,999 | 12,618／14,826 | 12,247／10,822 | 1,381 | 9 | 3,212 | 162.845／162.65 | 797 | −1.7（649）／−8.6（125） | なし | 6×738.3MB | 真 |
- s1440_124_s3: 見込み（快適・余裕約 850MiB）より余裕が大きい（1,381MiB）。木に従い 1 段上の s1440_141_s3 へ（preflight rc 0・検証の失敗 0）。
| s1440_141_s3（1 段上） | **comfortable**（completed） | 13:50:45〜14:06:50 | 162,428／162,428 | 13,999 | 13,654／14,834 | 13,240／10,835 | 345 | 9 | 3,627 | 200.502／200.3 | 966 | −32.8（799）／−24.7（142） | なし | 6×738.3MB | 真 |
- s1440_141_s3: 見込み（OOM・約 −140MiB）は外れ、快適（余裕 345MiB）。1920×1088 と同じく仮説 5 の側。木に従い、さらに 1 段上の s1440_158_s3 へ。158 も快適なら初手から 2 段上なので止めて報告する。

| ラベル | 判定 | 開始〜終了 | S（predict／実測） | OOM の段・場所 | OOM の文（要求・free・許可・割り当て・予約済みの空き） | 何ステップ目 | 所要秒 | Δ共有 encode（n） | load_ok_dit |
|---|---|---|---|---|---|---|---|---|---|
| s1440_158_s3（2 段上） | **OOM**（failed・oom_vram16） | 14:09:31〜14:09:55 | 180,884／180,884（worker_log） | denoise（線に数える）。確保の行は `…(b, h_kv, head_dim, padded_len), dtype=v.dtype, device=v.device)`（traceback の途中が切られてファイル名は見えない。行の中身から SageAttention の `v_transposed_permutted` の確保と読める＝推測。11-13 の w4a8 の 345・fp8 の 1440×209・Eros の 345 と同じ形） | 354.00 MiB・1.12 GiB・13.67 GiB・13.38 GiB・158.59 MiB | 1 ステップ目（完走したステップなし） | 24 | −8.4（12。denoise・decode の標本なし） | int8_tensorwise 235 |

- **木 1440 の結論: c=141（S 162,428）・U=158（S 180,884。OOM 1 回・denoise・sage の中＝推測）**。見込み（c=124・U=141）より 1 段上（初手から 1 段のずれ・木の範囲内）。c の 2 回目 s1440_141_s3_r2 へ（preflight rc 0・検証の失敗 0。次の点の頭で recover が走る）。
| s1440_141_s3_r2（c の 2 回目） | **comfortable**（completed）。recover（14:12:31 load rc 0・応答と /models 一致・idle-calib 1 分・暖機 warm__…_rec1216141338 completed・冷却 150 秒）の後 | 14:16:47〜14:32:53 | 162,428／162,428 | 13,999 | 13,654／14,834 | 13,240／10,835 | 345 | 9 | 3,627 | 200.498／200.3 | 966 | −17.0（798）／−16.0（142） | なし | 6×738.3MB | 真 |
- s1440_141_s3_r2: 1 回目と予約・割り当て・retries・inactive_split が全て一致。**c=141 は 2 回快適で確定**。
- 14:17 Turbo の計画 t1080_260_s3 を作った（Turbo LoRA・強さ 1.0・predict S 162,064・preflight rc 0・検証の失敗 0。/loras に Turbo LoRA があることを確認）。

## 720（基準点 b720_s3）
| ラベル | 判定 | 開始〜終了 | S（predict／実測） | cap | 予約の山（denoise／decode） | 割り当ての山（denoise／decode） | 余裕 | retries | inactive_split | 1 ステップ秒（meta／log） | 所要秒 | 共有中央値・Δ denoise／decode（n） | 降格 | 受け皿 | used_ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b720_s3 | baseline（completed） | 14:35:29〜14:36:35 | 18,464／18,464 | 13,999 | 6,544／7,506 | 6,130／6,329 | 7,455 | 0 | 527 | 7.715／7.525 | 66 | 2,703.3（30）／2,703.3（18） | なし | 6×738.3MB | 真 |
- b720_s3: 割り当て 6,130 は int8（3,932）より +2,198（見込み約 +2,200 どおり）。
| s720_481_s3（基準 b720_s3） | **comfortable**（completed） | 14:39:12〜14:52:04 | 139,882／139,882 | 13,999 | 13,692／7,564 | 11,998／6,418 | **307** | 8 | 3,109 | 154.93／154.725 | 772 | −11.9（618）／−3.4（134） | なし | 6×738.3MB | 真 |
- s720_481_s3: 快適（仮説 7 のとおり）。ただし余裕は 307MiB で、見込み（約 800〜1,300MiB）より小さい。予約の山 13,692 と割り当ての山 11,998 の差が 1,694MiB と大きい（1920×1088・260 は 396、2560×1472・141 は 414）。

## Turbo（基準 b1080_s3）
| ラベル | 判定 | 開始〜終了 | S（predict／実測） | OOM の段・場所 | OOM の文（要求・free・許可・割り当て・予約済みの空き） | 何ステップ目 | 1 ステップ秒（log） | 所要秒 | Δ共有 denoise（n） | 受け皿 |
|---|---|---|---|---|---|---|---|---|---|---|
| t1080_260_s3（Turbo LoRA・強さ 1.0・c に合わせ 260） | **OOM**（failed・oom_vram16） | 14:54:42〜15:06:15 | 162,064／162,064（worker_log） | denoise。確保の行は `…(b, h_kv, head_dim, padded_len), dtype=v.dtype, …)`（SageAttention の `v_transposed_permutted` と読める＝推測。158 と同じ形） | 318.00 MiB・1.15 GiB・13.67 GiB・12.87 GiB・654.16 MiB | 3 ステップ目（2/4 を完走。2 ステップで 451.0 秒） | 225.5 | 692 | −13.8（449） | **6×774.2MB**（CPU masters 21,354MB） |
- t1080_260_s3: ワーカーの generate: 行の loras は `minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16.safetensors` 強さ 1.0（要求どおり）。受け皿は仮説 9 のとおり 6×774.2MB（Turbo なしより 6×35.9＝+215.4MB）。Turbo なしの同じ形（s1080_260_s3）は余裕 403MiB で快適だった。線は Turbo なしで定義する（裁定 89）ので、記録と留保にだけ使う。
- OOM の後の /status: unloaded・キュー空（completed 17・failed 4）。

## 工程 2 のまとめ（Sulphur-3）
- 快適だった S: 139,882（1280×768×481）・143,972（2560×1472×124）・151,808（1920×1088×243）・162,064（1920×1088×260・2 回）・162,428（2560×1472×141・2 回）・**168,234（1920×1088×277・K=0・2 回）**。
- OOM だった S（Turbo なし）: **172,322（1920×1088×277・K=1）**・180,884（2560×1472×158）。
- 快適だった S の最大 168,234 ＜ OOM だった S の最小 172,322 → 計画 §8.2 の「一本」の形（最終の集計は計測の後）。線の候補 168,234 は暫定の線 160,472 より +7,762 上。
- 15:06 工程 2 終了。区切り 3 で止めて監督へ報告。

# 区切り 3 の後（監督の返信 15:07 頃）
- 監督: 了承。工程 3（10Eros）を予定どおり（1920×1088 は 260／277、2560×1472 は 141／158）。10Eros の境界が Sulphur-3 と違ったら（c が OOM、または U が快適）木を延ばさずに止める。区切り 4 で止め、片付けは監督の返信を待つ。

# 工程 3（10Eros。transformer=10Eros_Max_h3_8stepTURBO_beta7_int8HQ）
- 15:07:4x commit_monitor を起動し直した（PowerShell PID 39088）。AviUtl2 なし・ワーカーの孤児なし。
- 15:07:52 git_state_load_e10.txt（7b4a51fc・差なし）。load rc 0（3.2 秒。応答・/models の active とも 10Eros_…）。
- load_e10.txt: transformer_path …/10Eros_Max_h3_8stepTURBO_beta7_int8HQ.safetensors（22,893,150,024 バイト）・LOAD_OK quant_layers 180・{"int8_tensorwise": 180}・fp8_mode null・quant_specs 1 種（int8_tensorwise/convrot=True/g256）・/models の transformer_quant_class bf16_blocks。計画 §6.3 の期待どおり。
- 計画 s1080_260_e10（S 162,064）・s1080_277_e10（172,322）・s1440_141_e10（162,428）・s1440_158_e10（180,884）を作った（preflight rc 0・dry-run の検証 26 本とも失敗 0・スイッチ全て off）。
- 15:08〜15:11 idle-calib 3 分 rc 0: dedicated 中央値 963.4MB・shared 中央値 131.2MB・182 標本。nvidia-smi 956MiB。

| ラベル | 形 | 判定 | 開始〜終了 | S（predict／実測） | cap | 予約の山（denoise／decode） | 割り当ての山（denoise／decode） | 余裕 | retries | inactive_split | 1 ステップ秒（meta／log） | 所要秒 | 共有中央値 denoise／decode（n） | 受け皿 | used_ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| warm__10Eros_… | 640×384×56・K=1 | smoke（completed） | 15:11:16〜15:11:54 | 4,784／4,784 | 14,023 | 6,056／5,362 | 6,014／5,061 | — | 0 | 117 | 2.083／1.8 | 38 | 2,720.1（7）／2,711.5（7） | 6×738.3MB | 真 |
- 煙の点: Sulphur-3 の煙と予約・割り当て・inactive_split が全て一致（仮説 8 の側）。int8 との差 +2,198MiB（計画 §7 の 2 に当たらない）。スイッチの確かめも合格。
| b1080_e10 | 1920×1088×56・K=1 FIRST | baseline（completed） | 15:14:30〜15:16:48 | 38,984／38,984 | 13,999 | 8,212／10,462 | 6,568／8,142 | 5,787 | 0 | 526 | 21.093／20.9 | 138 | 2,695.6（83）／2,703.8（34） | 6×738.3MB | 真 |
- b1080_e10: Sulphur-3 の b1080_s3（予約 8,214／割り当て 6,568／inactive_split 528）と比べて、割り当てと復号の段は同じ、ノイズ除去の予約は −2MiB・inactive_split は −2MiB（MiB 単位では完全には一致しない）。

## 木 1080（10Eros・基準点 b1080_e10）
| ラベル | 判定 | 開始〜終了 | S（predict／実測） | cap | 予約の山（denoise／decode） | 割り当ての山（denoise／decode） | 余裕 | retries | inactive_split | 1 ステップ秒（meta／log） | 所要秒 | Δ共有 denoise／decode（n） | 降格 | 受け皿 | used_ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s1080_260_e10（Sulphur-3 の c） | **comfortable**（completed） | 15:19:25〜15:35:46 | 162,064／162,064 | 13,999 | 13,596／10,526 | 13,200／8,233 | 403 | 9 | 3,603 | 202.078／201.875 | 982 | −4.3（805）／−10.1（153） | なし | 6×738.3MB | 真 |
- s1080_260_e10: Sulphur-3 の s1080_260_s3 と予約・割り当て・retries・inactive_split が全て一致。次は U の s1080_277_e10。
| s1080_277_e10（Sulphur-3 の U） | **OOM**（failed・oom_vram16）。denoise・3 ステップ目（2/4 を 450.9 秒で完走）。確保の行 `v_fp8 = torch.empty(v_transposed_permutted.shape, dtype=torch.float8_e4m3fn, …)`。OOM の文 170.00 MiB・free 1.08 GiB・許可 13.67 GiB・割り当て 13.26 GiB・予約済みの空き 328.75 MiB | 15:38:21〜15:46:15 | 172,322／172,322（worker_log） | — | — | — | — | — | — | —／225.45 | 474 | −9.3（449） | — | 6×738.3MB | — |
- s1080_277_e10: Sulphur-3 の s1080_277_s3 と OOM の文の 5 つの数・場所・何ステップ目まで全て同じ。**10Eros の 1080 の c・U は Sulphur-3 と同じ**（c の 2 回目はこれから）。次の s1080_260_e10_r2 の頭で recover が走る。
| s1080_260_e10_r2（c の 2 回目） | **comfortable**（completed）。recover（15:48:52 load 10Eros rc 0・応答と /models 一致・idle-calib 1 分・暖機 warm__10Eros_…_rec1216154959 completed・冷却 150 秒）の後 | 15:53:10〜16:09:29 | 162,064／162,064 | 13,999 | 13,596／10,526 | 13,200／8,233 | 403 | 9 | 3,603 | 201.942／201.75 | 979 | −18.2（805）／+3.5（153） | なし | 6×738.3MB | 真 |
- **10Eros の木 1080: c=260（2 回快適）・U=277（OOM）。Sulphur-3 と同じ**。

## 1440（10Eros・基準点 b1440_e10）
| ラベル | 判定 | 開始〜終了 | S（predict／実測） | cap | 予約の山（denoise／decode） | 割り当ての山（denoise／decode） | 余裕 | retries | inactive_split | 1 ステップ秒（meta／log） | 所要秒 | 共有中央値・Δ denoise／decode（n） | 降格 | 受け皿 | used_ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b1440_e10 | baseline（completed） | 16:12:05〜16:16:46 | 70,144／70,144 | 13,999 | 10,802／14,800 | 8,270／10,768 | 3,197 | 0 | 1,002 | 50.415／50.2 | 281 | 2,707.1（201）／2,699.9（56） | なし | 6×738.3MB | 真 |
- b1440_e10: Sulphur-3 の b1440_s3 と予約・割り当て・inactive_split が全て一致。
| s1440_141_e10（Sulphur-3 の c） | **comfortable**（completed） | 16:19:23〜16:35:36 | 162,428／162,428 | 13,999 | 13,654／14,834 | 13,240／10,835 | 345 | 9 | 3,627 | 202.47／202.25 | 974 | −17.4（806）／−33.1（141） | なし | 6×738.3MB | 真 |
- s1440_141_e10: Sulphur-3 の s1440_141_s3 と予約・割り当て・retries・inactive_split が全て一致。次は U の s1440_158_e10。
| s1440_158_e10（Sulphur-3 の U） | **OOM**（failed・oom_vram16）。denoise・1 ステップ目（完走したステップなし）。確保の行 `…(b, h_kv, head_dim, padded_len), dtype=v.dtype, device=v.device)`。OOM の文 354.00 MiB・free 1.12 GiB・許可 13.67 GiB・割り当て 13.38 GiB・予約済みの空き 158.59 MiB | 16:38:13〜16:38:39 | 180,884／180,884（worker_log） | — | — | — | — | — | — | — | 26 | 標本なし（encode −14.4・n=12） | — | 6×738.3MB | — |
- s1440_158_e10: Sulphur-3 の s1440_158_s3 と OOM の文の 5 つの数・場所・何ステップ目まで全て同じ。c の 2 回目 s1440_141_e10_r2 へ（次の点の頭で recover）。
| s1440_141_e10_r2（c の 2 回目） | **comfortable**（completed）。recover（16:41:15 load 10Eros rc 0・応答と /models 一致・idle-calib 1 分・暖機 warm__10Eros_…_rec1216164221 completed・冷却 150 秒）の後 | 16:45:31〜17:01:45 | 162,428／162,428 | 13,999 | 13,654／14,834 | 13,240／10,835 | 345 | 9 | 3,627 | 202.475／202.25 | 974 | −24.4（807）／−33.1（141） | なし | 6×738.3MB | 真 |

## 工程 3 のまとめ（10Eros）
- 1920×1088: c=260（2 回快適）・U=277（OOM）。2560×1472: c=141（2 回快適）・U=158（OOM）。**測った点では Sulphur-3 と同じ**（計画 §8.2 の「同」）。
- 快適の点・煙の点・2560×1472 の基準点は、予約・割り当て・retries・inactive_split が Sulphur-3 と MiB 単位で一致。OOM の点は OOM の文の 5 つの数・場所・何ステップ目まで一致。1920×1088 の基準点だけ、ノイズ除去の予約が −2MiB・inactive_split が −2MiB（割り当ては同じ）。
- 17:02 工程 3 終了。/status: ready・pipeline_loaded true（10Eros 読み込み済み）・キュー空（completed 26・failed 6）。区切り 4 で止めて監督へ報告（片付けは監督の返信の後）。

# 片付け（監督の返信 17:02 頃の後。計画 §9）
- 17:02:50 restore-state rc 0: MiniMaxH3／h3ErosMax_beta5_3178732_int8_TURBO_Hybrid を load（4.2 秒。応答と /models の active 一致・LOAD_OK int8_tensorwise 200・transformer_path …/h3ErosMax_beta5_3178732_int8_TURBO_Hybrid.safetensors 20,970,414,464 バイト）。state.json の selections.MiniMaxH3.transformer を確認（restore_state_output.txt・load_restore.txt）。
- POST /api/v1/pipeline/unload → {"pipeline_loaded":false,"state":"unloaded"}（unload_output.txt）。/status: unloaded・キュー空（completed 26・failed 6）。
- state.json と original_state.json（state_compare.txt）: active_base_model（MiniMaxH3）・selections の LTX23・LTX25・MiniMaxH3（各 4 鍵）が全て一致。違う鍵は記録用だけ（state.json の schema、original_state.json の captured_at・server_shell_pid・server_python_pids）。
- git_state_end.txt: 7b4a51fc・dev・作業ツリーの差なし（開始時と同じ）。GPU の待機使用量 710MiB（サーバー停止後 708MiB）。
- 17:03:08 自分で起動したサーバーの木を `taskkill /PID 11728 /T /F` で停止（29632・17740・29168・11728 が終了）。18620 番の待ち受けなし（残りは TimeWait のみ・接続は拒否）。engine.worker・main.py・較正台の台本・commit_monitor のプロセスなし。AviUtl2 は閉じたまま。

# 集計（計画 §8.1・GPU なし）
- 17:08〜 check_results_bf16.py を書いた（11-13 の check_results_quant.py の書き直し）。全 28 点を runs/<ラベル>/ の run.json・metadata.json・point.json・request.json・job.json・wddm.csv から組み直し、判定 v3'' を独立に組み直して run.json と突き合わせた。11-13 の値は写し元の runs/ から読むだけ。
- 結果: **検査 531 件・違反 0 件**（analysis/results_table.md・analysis/results.json）。検査が働くことは、期待値をわざと変えて失敗が出ることで確かめた（ファイルには書いていない）。
- RESULTS.md は同じ台本が出力から組み立てた（手で数を打っていない）。線の候補 S 168,234（一本の形）・印・仮説 1／2 の照合・Turbo の点・読み（推測を含む）。
