# 生成高速化 研究ノート

本書は、生成の高速化にまつわるアイディアと検討結果を集約する置き場である。台帳（[`PENDING_TASKS.md`](PENDING_TASKS.md)）は優先度順の一覧を保つための文書であり、高速化ネタを検討するたびにそこへ長文を書き足すと台帳が肥大化する。そこで個々のアイディアの概要・見込み・前提条件・リスクは本書に置き、台帳側は本書への相対リンク1本（§3-53）で委譲する。**個々の実測値そのものの正本は各テーマの[`VERIFICATION_LOG.md`](VERIFICATION_LOG.md)の該当節**であり、本書はそれらを見比べて次に着手する候補を選ぶための整理用ノートという位置づけである。

## 現在地（2026-08-04時点）

> **【2026-12-20 整理注記】** 本節および末尾「次の一歩」に記載した **165 秒**（[`VERIFICATION_LOG.md`](VERIFICATION_LOG.md) §48.10）・**147.60 秒**（同 §50）・**119.20 秒**（逆量子化 1 カーネル化後のベースライン、同 §52.8。PrunaVAED の短縮は既定 OFF の選択制）の分解計測は **LTX 2.3 当時の歴史的計測資料**であり、現行製品（LTX 2.5・MiniMax H3）の性能基準値ではない。あわせて LTX 2.5 では `metadata.json` の `ltx25.phases` に段ごとの秒数とテキストエンコード（`10_prompt_encode`）の内訳（`10a_te_build`・`10b_ep_build` 等）が記録される（正本は [`Videomni_Backend_Specification.md`](../Videomni_Backend_Specification.md) §6.6）。これらはいずれも研究資料として本書に保全し、台帳 [`PENDING_TASKS.md`](PENDING_TASKS.md) §3-53 には次世代モデルにも転用可能な施策を存置する。

768p/257f・attention（SageAttention）・block_swap_prefetch・keep_residentの三者併用フルスタックで**165秒**（実測は[`VERIFICATION_LOG.md`](VERIFICATION_LOG.md) §48.10）。大物——先読みblock swap・SageAttention・モデル骨格の常駐（keep_resident）——はすべて適用済みで、以後の高速化は**1〜2秒級の小物を積み上げる段階**に入っている。

**追記（2026-08-04）**: その後の分解計測（[`VERIFICATION_LOG.md`](VERIFICATION_LOG.md) §50）で「逆量子化の1カーネル化」だけは**約20秒級**の大物として残っていることが判明し、同日中に実装・実機ゲート合格・既定onまで到達した（[`VERIFICATION_LOG.md`](VERIFICATION_LOG.md) §51）。同計測での実測ベースラインは145〜148秒である（165秒との差の理由は「次の一歩」節に記載）。

候補を選ぶ基準は次の2点である。

- **品質リスクゼロ**（出力がビット単位で一致する、または明示的なオプトインで利用者が選べる）。
- **保守負担が軽い**（既存機構との衝突や、恒久的に抱える複雑さを増やさない）。

## 検討済み・no-go

### 1. fused GGUF dequant+GEMM（GEMM融合はno-go継続。「逆量子化の1カーネル化」は**実装完了・既定on**）

GGUFの逆量子化（dequantization）と行列積（GEMM）を1カーネルへ融合し、中間データの書き出しを省く案。2026-08-01に実装せずクローズ済み（正本＝台帳[`PENDING_TASKS_CLOSED.md`](PENDING_TASKS_CLOSED.md) §3-61、根拠データ＝[`VERIFICATION_LOG.md`](VERIFICATION_LOG.md) §44.3）。

**2026-08-03の再検算**: 165秒（三者併用フルスタック時のジョブ全体）を分母に取ると、逆量子化の見た目の割合は約11%まで育つ。しかし融合カーネルで実際に削れるのは一時BF16の往復分のみで、その量は変わらず約2.3秒＝**約1.4%**にとどまる。分母（ジョブ全体の生成時間）が縮んだことで割合の見え方は変わるが、削減できる絶対量は不変なので、クローズ判断は変わらない（詳細は[`VERIFICATION_LOG.md`](VERIFICATION_LOG.md) §48.10）。

**2026-08-04の分解計測で判定が割れた（[`VERIFICATION_LOG.md`](VERIFICATION_LOG.md) §50）**: 案を2つに分けて測り直した結果、

- **行列積との融合（文字通りのdequant+GEMM）は no-go のまま**。行列積側を自作カーネルで置き換えることになり、cuBLASに速度で勝てない。
- **逆量子化「だけ」の1カーネル化は GO**。実機計測で逆量子化のGPU時間は**21.77秒/ジョブ**（1パス1632回×11パス＋テキストエンコード分＝18,288回）、マイクロベンチによる融合後の加重速度比は**R = 13.42**。期待削減は **約20.1秒＝現ベースライン約146秒の約14%**で、GO基準（3.0秒）を6.7倍上回った。上記2026-08-03の「約2.3秒」という見積りは、削減対象を一時BF16の往復分のみと見なしていたために大きく過小だった（実際にはeager実装が1回の呼び出しで18〜33個のカーネルを起動し、中間データを最小必要量の16〜1285倍も往復させている）。
- 副産物として、**CPU側のカーネル発行時間がGPU実行時間を大きく上回っている**ことが判明した（逆量子化でCPU 93.2秒 対 GPU 21.8秒）。denoiseはGPUの計算力ではなくCPUの発行で律速している。1カーネル化はこちらも同時に削るため、期待削減20.1秒は上振れしうる。
- 実装方式は**Triton自作カーネル**（本番は`TORCH_COMPILE_DISABLE=1`固定のため`torch.compile`は使えない）。

**2026-08-04に実装完了・既定on**（正本＝[`VERIFICATION_LOG.md`](VERIFICATION_LOG.md) §51、台帳＝[`PENDING_TASKS_CLOSED.md`](PENDING_TASKS_CLOSED.md) §3-65〔元 §1-11〕）。Q4_K・Q5_K・Q6_Kの3本のTritonカーネルへ融合し、実機ゲートG1〜G8全項目に合格した。**実測短縮は25.28秒＝約17.5%**で、期待値の20.1秒を上回った（CPU側のカーネル発行時間も同時に削れたため）。生成結果はビット単位で不変。

### 2. テキストcross-attentionのK/Vキャッシュ

テキストcross-attention（attn2）のK/V射影はプロンプトが同じなら全11パスで使い回せるのではないか、という案。成立すればper-layer逆量子化のスキップも含めて約2秒/ジョブ・ビット一致の見込みだった。

**判定はno-go**。本番3種のGGUF（distilled/Sulphur/10Eros）すべてがメタデータで`cross_attention_adaln: true`を設定していることをGGUFバイナリから直接読んで実測確認した。attn2へ渡るコンテキストは各ブロックの`prompt_scale_shift_table`＋タイムステップ由来のscale/shiftで毎ステップ変調されるため、射影の入力がパスごとに異なり、素朴なキャッシュは数学的に不成立である。変種（蒸留スケジュールのシグマ固定を利用した同一プロンプトのジョブ間キャッシュ）もキャッシュ実体約2.2GBに対し利得約2秒で見送った。前提条件（AdaLN変調）が崩れない限り成立しないという記録であり、再訪候補ですらない（詳細は[`VERIFICATION_LOG.md`](VERIFICATION_LOG.md) §48.10追補）。

### 3. 係数2のuntiled参照エンコードのim2col問題（実装なし・記録のみ）

IC-LoRA Depth／DeblurのOOM修正（[`VERIFICATION_LOG.md`](VERIFICATION_LOG.md) §49.9）で判明した、torch 2.9.1のbf16 Conv3dのim2colフォールバックは、係数1（Deblur）だけでなく**係数2（canny/pose等の既存制御系）のuntiled参照エンコードでも同じ構造で起きる**。実測では257フレームでピーク8.4GBだった。バイト一致制約（既存アダプタの出力を変えないという§49.9の要件）を優先したため今回は対処していないが、その制約が緩む場面（例えば [`PENDING_TASKS_CLOSED.md`](PENDING_TASKS_CLOSED.md) 4-32〔未実装クローズ済み。1.86Mpx超の解像度におけるSingle長尺クリップの実現。旧§3-42〕の長尺チャンク化を単発生成へ移植する際）には削減余地として残る。

**【2026-09-05 追記】上半分（しきい値5,000トークンを超える帯）は決着した。** 参照自身の潜在トークン数が5,000を超えるときは、係数2の参照エンコードも時間方向のタイル化へ自動で切り替わり、そこには`channels_last_3d`（im2col経路を避けるメモリ配置）が必ず随伴する——正本は[`VERIFICATION_LOG.md`](VERIFICATION_LOG.md) §101（クローズ記録は[`PENDING_TASKS_CLOSED.md`](PENDING_TASKS_CLOSED.md) §3-76）。**しきい値以下は、上記のバイト一致制約を優先して従来どおりuntiledのままである**ので、**本節が言う削減余地はいまはこの帯だけを指す。** 残件を引き継いだ元 §4-39（旧§3-144）は [`PENDING_TASKS_CLOSED.md`](PENDING_TASKS_CLOSED.md) 4-39 で未着手クローズ済みである。**本節の記録そのものは不変である。**

なお、参照動画そのものの読み込み経路（wheelの`load_video_conditioning`がフレームを1枚ずつGPU上で`torch.cat`連結する実装で、確保総量がフレーム数の2乗に比例して膨張する問題）は別件として特定・根治済みである——`engine/pipeline/common.py`のCPU組み立て版（`load_video_conditioning_cpu`）へ置換した（2026-08-04、[`VERIFICATION_LOG.md`](VERIFICATION_LOG.md) §49.10）。

### 4. fp32エンコード案（却下）

Conv3dのim2colフォールバックを避ける代替として参照エンコードをfp32で行う案を検討したが、**却下**。実測でピークが2倍悪化し、速度も1.5倍遅くなった。

### 5. channels_last版エンコーダの常駐案（却下）

参照エンコーダの重みを常時channels_last_3dで保持しておく案も検討したが、**却下**。+608MiBの常駐メモリ増と、既存のcontiguous前提コードへの大掛かりな改造が必要になるため、今回採用した局所修正（ジョブ内でのみ変換し復元する方式）に劣る。

### 6. ConvRot高速化の他の方式（2026-10-03）

int8 ConvRot（アダマール回転を重みに焼き込んだ形式）の高速化で、候補Bを除く他の方式を検討した（元 §1-33 棚卸し〔[`PENDING_TASKS_CLOSED.md`](PENDING_TASKS_CLOSED.md) 3-214〕、[`VERIFICATION_LOG.md`](VERIFICATION_LOG.md) §146）。候補Bは下記「未着手の候補」(8)へ。

**A: 高速アダマール変換（eager・4段）は却下**。段ごとの読み書きが増えるため、速くならない見込み。

**C: Triton融合**は単発6〜7秒の短縮になりうるが、GGUFの逆量子化の1カーネル化（本節1番）と同規模——安全網・カーネル・自己点検で約1,300行の規模になる。

**D: 復元したbf16のキャッシュ**は、CPU側でRAM +17 GiB（コミット96%前後）・GPU側でVRAM +3 GB（快適上限が下がる）となり、どちらも割に合わない。

**ComfyUI方式**（入力側を回転してint8の行列積を使う）は、活性値の量子化で精度が下がるため、精度優先という方針に違反する。（注記 2026-12-20：これは LTX 系統での方針判断である。MiniMax H3 ではチェックポイント忠実再現方針として `comfy_kitchen` の活性化側回転＋INT8 GEMM を採用済み＝[`MINIMAX_H3_DESIGN.md`](MINIMAX_H3_DESIGN.md) §5。）

### 7. 動画エンコードの NVENC 化と、VAE の復号と書き出しの並行処理（候補から外した・2026-12-22）

書き出しだけの時間が短く、縮む分の上限が小さいので、台帳 [`PENDING_TASKS.md`](PENDING_TASKS.md) §3-53 の候補から外した。数字と条件の正本は [`VERIFICATION_LOG.md`](VERIFICATION_LOG.md) §274.4。2 つは同じ時間を取り合うので、効果は足せない。

いまの書き出しは、全 3 系統とも CPU の`libx264`である。

- LTX 2.3: `engine/pipeline/common.py`の`encode_video_output`から上流の`encode_video`を呼ぶ（`preset`・`crf`は未指定。復号と直列）。
- LTX 2.5: `engine25/ltxcore_compat.py`から上流の`encode_video`を呼ぶ（`crf=19`・`preset="veryfast"`。`_encode_chunks_threaded`で復号と並行化済み）。
- MiniMax H3: `engine_h3/media_out.py`の`write_mp4`（`crf=19`・`preset="veryfast"`。復号と直列だが、`H3VideoDecoder._decode_temporal`が時間の窓ごとに CPU の画素を返すので、並行化の余地はある）。

## 未着手の候補

### (1) プロンプト埋め込みのジョブ間キャッシュ ── 実装済み（2026-11-25 クローズ）

同一プロンプトでシードだけを振り直す運用（バッチ生成等）で、Gemmaによるテキストエンコードを2本目以降スキップする案。埋め込みの実体は約2MBで軽く、キャッシュヒット時はビット一致になる見込み。（注記 2026-11-25: いまの形〔映像 (1,1024,4096)＋音声 (1,1024,2048)、どちらも bf16〕から計算すると 1 件 約 12.6MB。形の根拠は LTX 2.5 のワーカーのログ〔`engine25/pipeline25.py` の `_call_with_negative` が出す行〕。）見込み秒数は未計測で、Gemmaエンコード単体の実測時間次第（次の一歩の分解計測で判明する）。

> **実装済み（2026-11-25）**: `keep_text_conditioning` として MiniMax H3（[`PENDING_TASKS_CLOSED.md`](PENDING_TASKS_CLOSED.md) 1-298・[`MINIMAX_H3_DESIGN.md`](MINIMAX_H3_DESIGN.md) §6.10）および LTX 2.3／LTX 2.5（[`PENDING_TASKS_CLOSED.md`](PENDING_TASKS_CLOSED.md) 1-299・[`MULTI_ENGINE_DESIGN.md`](MULTI_ENGINE_DESIGN.md) §5.9）の全 3 系統で実装・クローズ済み（LTX 2.3・H3 は Positive／Negative 独立保持、LTX 2.5 は文字列の並び全体が前回と一致したときのみ再利用する系統差がある）。

### (2) VAEデコードの単独torch.compile

VAEデコードはタイル形状が512/64固定＝静的shapeでcompileに向いている。常駐ワーカー方式のため初回コンパイルのコストを2本目以降で償却できる。見込みはVAEデコード単体の実測秒数次第（次の一歩待ち）。

**状態（2026-12-22）**: [`PENDING_TASKS.md`](PENDING_TASKS.md) §3-53 に存置（全 3 系統で `TORCH_COMPILE_DISABLE=1` 固定の共通論点）。元になる映像の復号が全体に占める割合は [`VERIFICATION_LOG.md`](VERIFICATION_LOG.md) §274.4。

### (3) 逆量子化バッファの使い回し

毎パスで約500回発生する32MBバッファの確保・破棄をリングバッファ化する案。ビット一致・見込み0.1〜0.3秒。効果は小さいが実装・保守コストも小さい部類。

**状態（2026-12-20）**: LTX 固有のため未実装のまま部分クローズし研究資料として保全（[`PENDING_TASKS_CLOSED.md`](PENDING_TASKS_CLOSED.md) 3-53（LTX固有候補のみ））。

### (4) 音声生成と動画VAEデコードの並行化

現状が直列であれば、別CUDAストリームに分けて並行実行する案。並行化に値するだけの依存関係の分離が可能かどうか、現状の実装構造が未確認。

**状態（2026-12-22）**: 候補から外した。音声の復号は LTX 2.3 でも MiniMax H3 でも 1 秒に満たず、得がほとんど無い（[`VERIFICATION_LOG.md`](VERIFICATION_LOG.md) §274.4）。MiniMax H3 では、VRAM 節約のため映像デコーダを解放してから音声デコーダを載せているので、並べるには VRAM も要る。

### (5) 深度前処理のfp16化

IC-LoRA Depth前処理（Video-Depth-Anything）をfp16化する案。G0スモークで実測済み：7.7秒→5.6秒（[`VERIFICATION_LOG.md`](VERIFICATION_LOG.md) §49.2系列）。ただし深度ジョブに限定される局所最適化であり、fp16の許容誤差は既に確認済みの範囲。

**状態（2026-12-20）**: LTX 固有のため未実装のまま部分クローズし研究資料として保全（[`PENDING_TASKS_CLOSED.md`](PENDING_TASKS_CLOSED.md) 3-53（LTX固有候補のみ））。

### (6) QKV/FFN射影のまとめ打ち（grouped GEMM）

個別に呼んでいるQKV/FFNの射影をまとめて1回のGEMMにする案。動画DiTはトークン数が3万を超え、この規模では個々のGEMMは既に計算律速（compute-bound）であるため、まとめ打ちで削れるのは起動オーバーヘッド分のみ＝天井は0.1〜0.5秒程度と見積もる。

K-quant（GGUFの量子化方式）は行単位で量子化されているため、変換時に行を連結すること自体は構造的に可能。しかしLoRAのforward時重みパッチ機構（`to_q`/`to_k`/`to_v`を個別キーとして扱う設計）と衝突するため、まとめると保守負担が大きい。着手するならmicro-bench（実形状での効果測定）を先に行うこと。

**状態（2026-12-20）**: LTX 固有のため未実装のまま部分クローズし研究資料として保全（[`PENDING_TASKS_CLOSED.md`](PENDING_TASKS_CLOSED.md) 3-53（LTX固有候補のみ））。

### (7) 固定8ステップスケジュール要素の事前計算

sigma・タイムステップ埋め込み・RoPEのsin-cos・position IDなど、蒸留の固定8ステップで値が決まっている要素を事前計算する案。単体の効果は合計0.1〜0.5秒級にとどまるが、**真価はCUDA Graph／fullgraph compileへの布石**になり得ること。

ただし、per-layer逆量子化のPython forward差し替えと、block swapのストリーム同期が、グラフをぶつ切りにする地雷原になる。単発の小物というより、独立した研究テーマ規模の話であることに注意。着手を検討する場合はこの前提を踏まえて別テーマとして起票し直すこと。

**状態（2026-12-20）**: LTX 固有のため未実装のまま部分クローズし研究資料として保全（[`PENDING_TASKS_CLOSED.md`](PENDING_TASKS_CLOSED.md) 3-53（LTX固有候補のみ））。

### (8) int8 ConvRotの回転を整数のまま計算してから倍率を掛ける（`torch._int_mm`）

ConvRot形式（アダマール回転を重みへ焼き込んだint8）のtransformerで、forwardごとの回転の戻し計算を整数のまま行ってから倍率を掛ける案（元 §1-33 棚卸し〔[`PENDING_TASKS_CLOSED.md`](PENDING_TASKS_CLOSED.md) 3-214〕、[`VERIFICATION_LOG.md`](VERIFICATION_LOG.md) §146。原本の数値は`inventory_1-33.md`〔git管理外〕）。

**何をするか**: `(s·q)·H ＝ s·(q·H±1)/16`という関係を使う。倍率`s`が行ごと・回転`H`が列方向なので、整数のまま正確に回転でき、±1のint8のHをキャッシュしておける。

**見込み**: 1080p全on単発で3〜4.6秒（2.9〜4.3%）の短縮。固定分0.26〜0.42秒/forwardをほぼ消す。

**規模**: `engine/sft_quant/dequant.py`のint8_convrotとw4a8の2分岐・20〜40行。Tritonは不要。

**精度**: CPU実験でfloat64の参照とbf16が完全一致（現行より誤差が小さい）。ただしConvRotの出力のビットは約0.08%の要素で変わる。

**検証の物差し**: §121のG1のNumPy突き合わせ（float64の参照との一致まで締められる）・fp8／回転なしint8のストリームMD5が不変であること・ConvRotの出力のPSNR／SSIM・交互の時間比較。

**未確認**: `torch._int_mm`のWindows・CUDA（Ada・Ampere）での動作と速さ、形の制約（行数が16超・列数が8の倍数であること）。

台帳の対応項目: [`PENDING_TASKS_CLOSED.md`](PENDING_TASKS_CLOSED.md) §3-214。

**状態（2026-12-20）**: [`PENDING_TASKS.md`](PENDING_TASKS.md) §3-53 に条件付き存置（MiniMax H3 の推論ホットパスは `comfy_kitchen` 活性化側回転のため非該当〔`engine_h3/pi_h3.py` のロード時 CPU 上 1 回のみの素 BF16 層向け呼出を除く〕だが、weight-only dequant 方針の後発モデルへの転用可能性を否定できないため存置。Windows／CUDA での動作と速度は未確認）。

## 次の一歩

**分解計測は完了した（2026-08-04・実測の正本＝[`VERIFICATION_LOG.md`](VERIFICATION_LOG.md) §50）。** 一時的な計測プローブを入れた実機計測で、フェーズごとの壁時計と逆量子化の内訳が確定した（プローブは撤去済みで、リポジトリのコードは計測前と同一）。

| フェーズ | 秒数（1280×768・257フレーム・8ステップ・三者併用フルスタック・キャッシュHIT） |
|---|---|
| テキストエンコード（Gemma） | 3.81 |
| stage1 denoise | 47.37 |
| アップサンプル | 0.34 |
| stage2 denoise | 55.11 |
| 音声VAEデコード | 0.17 |
| 映像VAEデコード（7回） | 33.07（動画エンコードの内側に含まれる） |
| 動画エンコード（ファイル書き出し） | 36.77 |
| **ジョブ全体** | **147.60** |

なお、この計測でのベースラインは145〜148秒で、§48.10の165.0秒より約19秒速い。プローブの有無とは無関係（プローブなしの対照も146.52秒）で、計測環境が清浄だったこと（オーナーの並行作業がなかったこと。§47.4参照）によると見ている。

**この結果を受けた優先順位**:

- **逆量子化の1カーネル化は完了した**（上記「検討済み・no-go」の1番。実測短縮25.28秒＝約17.5%）。
- **次の候補は(2)VAEデコードの単独torch.compile**。土台となる映像VAEデコードは**33.07秒**と大きい。ただし本番は`TORCH_COMPILE_DISABLE=1`固定であり、この制約をどう扱うかが先決である。
- **その次は後処理の動画エンコード（x264）の36.77秒**。ただし、この時間は映像VAEデコードの33.07秒を内側に含み、ファイル書き出しの分は残りの約3.7秒である。2026-12-22 に候補から外した（上記「検討済み・no-go」の7番）。
- (1)プロンプト埋め込みのジョブ間キャッシュ: 土台となるテキストエンコードは**3.81秒**と判明した。全部消せたとしても上限3.8秒で、しかも同一プロンプト運用に限られる。**優先度は下がる**。

**整理サマリー（2026-12-22）**: 上記の 2026-08-04 表および優先順位は LTX 2.3 当時の歴史的計測資料である。現在の台帳 [`PENDING_TASKS.md`](PENDING_TASKS.md) §3-53 に存置するのは、(2) VAEデコードの単独 `torch.compile` と (8) `int8 ConvRot` 回転の整数化（条件付き存置）の 2 つである。動画エンコードの NVENC 化・復号と書き出しの並行処理（「検討済み・no-go」の7番）と (4) 音声生成と動画VAEデコードの並行化は、候補から外した。一方、LTX 固有の (3)・(5)・(6)・(7) は [`PENDING_TASKS_CLOSED.md`](PENDING_TASKS_CLOSED.md) `3-53（LTX固有候補のみ）` で未実装クローズし研究資料として本書に保全した。(1) プロンプト埋め込みのジョブ間キャッシュは `keep_text_conditioning` として全 3 系統で実装・クローズ済みである（[`PENDING_TASKS_CLOSED.md`](PENDING_TASKS_CLOSED.md) 1-298・1-299）。

台帳の対応項目: [`PENDING_TASKS.md`](PENDING_TASKS.md) §3-53（2026-08-04に§4-27から昇格）。
