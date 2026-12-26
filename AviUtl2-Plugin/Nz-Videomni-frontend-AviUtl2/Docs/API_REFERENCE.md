# Nz-Videomni バックエンド API リファレンス

最終更新: 2026-12-26（LoRA の一覧に、ファイルのある登録だけが載るようになったのと、「🔁リロード」が全部の画面の一覧を取り直すようになったのに合わせた直し: §3.6・§3.7・§5.5。応答の形は変わらない。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.165 §6.3、画面の側は`DEVLOG.md` §211）／前回: 2026-12-25（Chained の各クリップのキーフレームに合わせた直し: §3.13 の事前検証、§5.2 の**ChainClip**・**EndSourceSpec**の排他。操作パネルの「素材（冒頭）」が「冒頭動画」になったのに合わせ、§5.2 の呼び方も改めた）／前回: 2026-12-24（文書だけの直し: §0・§1 のworkerと認証の対象、§3.5 の台帳の参照先、§5.1 の`attention_backend`の行・高速化フィールドの送信規約の経路・**InpaintSpec**の入口〔Gradio と MCP からも送れる〕、§7、§12.4）／前回: 2026-12-23（Settings の「Fast VAE」をドロップダウンにし、保存済みの pi-H3 の版が導入されていないと分かったら Off に戻すようにしたのに合わせた直し: §2 の`MODEL_FILE_MISSING`、§3.1 の最上位の`pi_h3`ブロック、§5.1 の`pi_h3`の行、高速化のフィールドの送信規約の 5 例目。配信の形と送る値は変わらない。画面の判断は`DEVLOG.md` §206）／前回: 2026-12-23（MiniMax H3 の Chained の「クリップ間の重なり」と「引き継ぎフレーム数」を、スライダーからラジオボタンにしたのに合わせた直し: §3.5 の`constraints.chain`と、§5.2 の**SourceVideoSpec**。配信の形と送る値は変わらない。画面の判断は`DEVLOG.md` §205）／前回: 2026-12-23（attention の既定が`"sage"`になったことと、MiniMax H3 の Chained でクリップ間の重なりと引き継ぎフレーム数を選べるようになったこと〔バックエンド台帳 4-22・3-269・4-44〕: §3.1 の`sage_available`、§3.5 の`constraints.chain`、§5.1・§5.2 の`attention_backend`、§5.2 の`overlap_pixel_frames`の行〔新設〕・**SourceVideoSpec**・**LatentAnchorSpec**、§5.4。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.158、画面の判断は`DEVLOG.md` §204）／前回: 2026-12-23（§3.2 の型`TransformerQuantClass`の記述と、§3.5 の、別の入口で動画モデルを替えたときに古い値が残る期間を、今のコードに合わせた）／前回: 2026-12-22（未導入のベースモデルを選んだときの案内の規約を「AviUtl2を起動し直してから」に改めた）／前回: 2026-12-21（空プロンプト許容条件の系統・機能別整理〔LTX 2.3／2.5 の Inpainting・Retake は空文字列 `""` 許容、Outpainting・その他機能および MiniMax H3 全機能は必須・空白のみ不可〕に合わせた直し: §2 の `DYNAMIC_PROMPT_EMPTY`、§3.12・§3.13 の Dynamic Prompts 免除条件、§5.1 の `prompt`・`inpaint`、§5.2 の `prompt`・`retake`／`RetakeSpec`。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.156 §6.2・§6.2b・§6.3・§6.8）／前回: 2026-12-19（ベースモデルを切り替えたとき、切り替え先で最後に読み込んだ重みの選択に戻るようになったのに合わせた直し〔バックエンド台帳`PENDING_TASKS.md` 3-281 の件〕: §3.3 に`base_model`を変えるときの選択、§3.5 に有効でないベースモデルの`active`を足した。操作パネルでは、開発用の模擬を同じ動きにそろえ、`api/types.ts`の注釈を直した。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.152 §6.9）／前回: 2026-12-18（Alpha Gen を断るときの文が、選択中のベースモデルについての文に変わったのに合わせた直し〔バックエンド台帳`PENDING_TASKS.md` 3-280 の (k)〕: §5.5 の文の引用をやめてバックエンド仕様書 v0.5.151 §6.8 を指し、断る相手を「LTX 2.5以外」〔LTX 2.3・MiniMax H3〕に直した。操作パネルでは、開発用の模擬の Alpha Gen の文を新しい文にそろえた。同じ台帳の項の操作パネルの直しの全体は`DEVLOG.md` §199）／前回: 2026-12-18（サーバーとワーカーのログを、サーバーを起動するたびに新しいファイル〔`<名前>_<日時>.log`〕にしたのに合わせた直し〔バックエンド台帳`PENDING_TASKS_CLOSED.md` 1-320〕: §4 の注意点の`peak_vram_mb`の読み先と、§5.1 の LTX 2.5 が無視したことを書くログの名前。操作パネルでは、追尾のワーカーが起動できないときの案内の文だけを新しい名前に合わせた。名前の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.150 §15.1）／前回: 2026-12-18（Gradio 検証UIの MiniMax H3 の追いつき〔バックエンド設計正本[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 121・§6.14〕に合わせた文書のみの直し: §5.1 の**InpaintSpec**の「AviUtl2フロントエンド専用」の注記〔MiniMax H3 の形は Gradio と MCP からも送れる〕と、§3.5 の応答例の`categories`の注記。同じ日に、§3.2 の`single_rows_budget`の画角拡張の未確認の記述を実測の結論に、§3.5 の応答例の`unsupported_features`を抜粋と分かる形に直した。操作パネルのコードは変えていない）／前回: 2026-12-16（MiniMax H3 の BF16 のブロックを含む重みの快適上限の線を、概算による値から実測の線に置き換えた〔バックエンド台帳`PENDING_TASKS_CLOSED.md` 1-291〕: §3.2 の`single_rows_budget_by_quant_class`の`bf16_blocks`の説明。操作パネルのコードは変えていない。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.141 §6.7、記録はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §254）／前回: 2026-12-14（Latent anchor の V2V 対応〔素材（冒頭）が動画でも使える。Clip 1 の先頭 22 フレームはサーバーが基準区間から除く〕: §5.2 の`latent_anchor`の行と、**LatentAnchorSpec**の「使えないとき」「バッチ」〔冒頭素材が動画の行も送る〕「記録」〔`anchor_latents`は実際に使った区間〕。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.140 §6.2b (o)・§6.6、設計の正本は[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 120、実装は`DEVLOG.md` §198）／前回: 2026-12-12（pi-H3 v1.5〔`pi_h3`の`"v15_4steps"`・`"v15_2steps"`〕と、版ごとの導入の有無: §2 の`MODEL_FILE_MISSING`、§3.1 の最上位の`pi_h3`ブロック〔新設。`pi_h3.available`〕、§3.5 の`constraints.pi_h3`〔4 つの選択〕、§5.1・§5.2 の`pi_h3`の行〔5 つの値〕、高速化のフィールドの送信規約の 5 例目、§5.2 の**LatentAnchorSpec**の「使えないとき」。設計の正本はバックエンド[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 118、実装は`DEVLOG.md` §196）／前回: 2026-12-11（Latent anchor の使えない理由の出し方: §5.2 の**LatentAnchorSpec**の「使えないとき」を、ホバーからアコーディオンの中の最上段の1行に直した。設計の正本は[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 117 ⑭、実装は`DEVLOG.md` §195）／前回: 2026-12-11（MiniMax H3 の Chained の色調の補正 Latent anchor〔`latent_anchor`〕: §3.5 の`constraints.chain.latent_anchor`、§5.2 の`latent_anchor`の行と**LatentAnchorSpec**〔新設。要求の形・配信の読み方・操作パネルの送り方〕。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.137 §6.2・§6.2b (e)・(o)、設計の正本は[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 117・§6.13、実装は`DEVLOG.md` §194）／前回: 2026-12-07（Dynamic Prompts と `<lora:...>` 局所最小除去〔方針 β〕: §2 の `DYNAMIC_PROMPT_CYCLE`・`DYNAMIC_PROMPT_EMPTY`、§3.2 の `dynamic_prompts.wildcards_dir`、§3.12・§3.13 の同期展開、§5.1・§5.2 の `dynamic_prompts_*` 3 欄、§5.3 の局所最小除去・展開後抽出・Chained 個別プロンプト／ネガティブプロンプトでの LoRA 指定不可。実装は `DEVLOG.md` §193）／前回: 2026-11-28（MiniMax H3 のテキストエンコーダーのまとめ読み〔`te_combined_read`〕: §3.5 の`unsupported_features`の`te_combined_read`、§5.1・§5.2 の`te_combined_read`の行、高速化のフィールドの送信規約の 10 例目と件数。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.134 §6.2・§6.2b (n)、設計の正本は[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 115・§6.12、実装は`DEVLOG.md` §189）／前回: 2026-11-26（MiniMax H3 の疎な注意 Spark-H3〔`spark_h3`・`spark_h3_topk_ratio`・`spark_h3_full_steps`〕: §3.1 の`acceleration.spark_h3_available`、§3.5 の`unsupported_features`の`spark_h3`、§5.1・§5.2 の 3 つの行、高速化のフィールドの送信規約の 9 例目。設計の正本はバックエンド[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 113・§6.11、実装は`DEVLOG.md` §187）／前回: 2026-11-25（テキストエンコーダーの条件付けのキャッシュ〔`keep_text_conditioning`〕を LTX 2.3・LTX 2.5 にも広げた: §5.1・§5.2 の`keep_text_conditioning`の行、高速化のフィールドの送信規約の 8 例目の注記、§5.5 の素通しの項目〔6 つ目〕。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.130 §6.2・§6.2b (l)・§6.3b、設計の正本は[`MULTI_ENGINE_DESIGN.md`](../../../Docs/MULTI_ENGINE_DESIGN.md) §5.9・[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 112、実装は`DEVLOG.md` §185）／前回: 2026-11-25（MiniMax H3 のテキストエンコーダーの条件付けのキャッシュ〔`keep_text_conditioning`〕: §5.1・§5.2 の`keep_text_conditioning`の行、高速化のフィールドの送信規約の 8 例目と件数。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.129 §6.2・§6.2b (l)、設計の正本は[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 111・§6.10、実装は`DEVLOG.md` §184）／前回: 2026-11-24（MiniMax H3 の参照素材の潜在の常駐〔`keep_reference_latents`〕: §5.1・§5.2 の`keep_reference_latents`の行、高速化のフィールドの送信規約の 7 例目と件数。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.127 §6.2・§6.2b (k)、設計の正本は[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 110・§6.9、実装は`DEVLOG.md` §182）／前回: 2026-11-24（MiniMax H3 の Chained のチェック「後続クリップにも同じ参照素材を使う」: §5.2 の`ChainClip`の行に、引き継いだクリップの送り方の 1 文。API は変わらない。裁定はバックエンド[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 109、実装は`DEVLOG.md` §181）／前回: 2026-11-24（MiniMax H3 の高速化 Sol-H3-VAE〔`sol_vae`〕: §5.1・§5.2 の`sol_vae`の行、高速化のフィールドの送信規約の 6 例目、`pi_h3`の行の Settings の行の名前〔「Fast VAE」〕。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.126 §6.2・§6.2b (j)、設計の正本は[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) §6.8、実装は`DEVLOG.md` §179）／前回: 2026-11-23（MiniMax H3 の高速化 pi-H3〔`pi_h3`〕: §2 の`MODEL_FILE_MISSING`・`MODEL_INCOMPATIBLE`、§3.5 の`constraints.pi_h3`と`unsupported_features`の`pi_h3`、§5.1・§5.2 の`pi_h3`の行と高速化のフィールドの送信規約。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.125 §6.2・§6.2b (i)、設計の正本は[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) §6.7）／前回: 2026-11-22（MiniMax H3 の BF16 のブロックを含む重みの暫定の快適上限の線〔バックエンド台帳`PENDING_TASKS.md` §1-292〕: §3.2 の`single_rows_budget_by_quant_class`と §3.5 の`transformer_quant_class`に`"bf16_blocks"`。操作パネルのコードは変えていない。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.124 §6.7・§6.9(c)、記録はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §222）／前回: 2026-11-13（MiniMax H3 の快適上限マーカーを重みの形式ごとに出す受け皿〔台帳1-286〕: §3.2 の`comfort_budgets`に`single_rows_budget_by_quant_class`、§3.5 に`transformer_quant_class`。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.123 §6.7・§6.9(c)、実装は`DEVLOG.md` §172）／前回: 2026-11-12（MiniMax H3 の fp8・w4a8 の重み〔台帳1-283〕: §3.3 に`MODEL_INCOMPATIBLE`の`detail`と Settings の表示、§3.5 の`transformer_weight_class`の H3 の注記。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.121 §6.8・§6.9(b)、実装は`DEVLOG.md` §171）／前回: 2026-11-12（MiniMax H3 の Inpainting〔台帳§1-124〕: §2 のエラー表に`INPAINT_SOURCE_NOT_FOUND`・`INPAINT_VIDEO_NO_AUDIO`と、`INPAINT_SOURCE_MISMATCH`・`INPAINT_MASK_FRAME_MISMATCH`の系統による違い、§3.5 の`constraints.inpaint`と`unsupported_features`、§5.1 の`inpaint`の行と`InpaintSpec`〔H3 の送信例〕、§5.4 の Inpainting の行。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.120 §6.3、実装は`DEVLOG.md` §169）／前回: 2026-11-10（MiniMax H3 の Outpainting〔台帳§1-125〕: §2 のエラー表に`OUTPAINT_SOURCE_NOT_FOUND`・`OUTPAINT_SOURCE_ODD_SIZE`・`OUTPAINT_VIDEO_NO_AUDIO`、§3.2 の`single_rows_budget`、§3.5 の`constraints.outpaint`と`unsupported_features`、§5.1 の`outpaint`の行〔新設〕、§5.4 に1行。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.118 §6.2・§6.3、実装は`DEVLOG.md` §168）／前回: 2026-11-09（MiniMax H3 のクリップごとの A2V〔台帳§1-120〕とバッチ A2V の H3 対応〔台帳§1-126〕: §3.5 の`constraints.chain.source_audio`と`constraints.source_audio`の読み方、§3.13 の事前検証、§5.2 の最上位`source_audio`の行と`ChainClip`の`source_audio`、§5.4 に1行。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.117 §6.2b (h)、実装は`DEVLOG.md` §166・§167）／前回: 2026-11-09（MiniMax H3 のネガティブプロンプトは VSF 方式だけ〔台帳1-127〕: §5.1・§5.2 の`nag_enabled`・`neg_method`の行。実装は`DEVLOG.md` §165）／前回: 2026-11-08（Retake の素材に音声トラックが無いときの専用コード〔台帳§1-123〕: §2 のエラー表に`RETAKE_VIDEO_NOT_FOUND`・`RETAKE_WINDOW_OUT_OF_RANGE`・`RETAKE_VIDEO_NO_AUDIO`。根拠はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §200.10、実装は`DEVLOG.md` §164）／前回: 2026-11-08（MiniMax H3 の Retake〔台帳§1-123〕: §3.5 の`constraints.retake`と`unsupported_features`、§5.2 の`retake`の行と`RetakeSpec`〔新設〕。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.112 §6.2・§6.2b (h)、実装は`DEVLOG.md` §163）／前回: 2026-11-08（MiniMax H3 の連結の快適上限マーカー〔台帳§1-276〕: §3.2 の`single_rows_budget`を Chained の各クリップにも当てる。鍵の追加なし。根拠はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §199、実装は`DEVLOG.md` §162）／前回: 2026-11-07（MiniMax H3 の単発の快適上限マーカー〔台帳§1-119〕: §3.2 の`comfort_budgets`に`single_rows_budget`と`h3`のプロファイル。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.110 §6.7、実装は`DEVLOG.md` §161）／前回: 2026-11-02（MiniMax H3 の連結の V2V とクリップ 0 の冒頭画像〔台帳§1-121〕: §3.5 の`unsupported_features`、§5.2 の`source_video`・`SourceVideoSpec`・`ChainClip`の行、§5.4 の V2V継続の行。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.109 §6.2・§6.2b (h)、実装は`DEVLOG.md` §160）／前回: 2026-11-01（無音の音声トラックの事前検査〔台帳§1-113〕: §2 のエラー表に`SOURCE_AUDIO_SILENT`・`REFERENCE_AUDIO_SILENT`、§3.11・§3.12・§3.13 の事前検証、§5.1 の`references`の行。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.108 §6.2・§6.2b (h)・§6.8、記録は`DEVLOG.md` §159）／前回: 2026-10-31（MiniMax H3 の参照付き連結〔台帳§1-109〕: §3.13 の事前検証、§5.2 の`ChainClip`の行、§5.4 に1行。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.105 §6.2b (h)、実装は`DEVLOG.md` §154）／前回: 2026-10-29（MiniMax H3 の連結〔台帳§1-106〕: §3.5 の`constraints.chain`と`unsupported_features`、§5.2 の連結の欄（`vram16_mode`・`num_inference_steps`・`shift_*`・H3 では送らない欄）、§5.4 の H3 の連結の行。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.104 §6.2b (h)、実装は`DEVLOG.md` §153）／前回: 2026-10-28（MiniMax H3 の Ref2VA〔参照素材からの生成。台帳§1-107〕: §2 のエラー表に`REFERENCE_NOT_FOUND`、§3.5 に`transformer_role`と`reference`の検査の範囲、§3.12 の事前検証、§5.1 の表に`references`、§5.4 に1行。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.103・§6.2・§6.2b・§6.9(c)、フロントエンド実装は[`DEVLOG.md`](DEVLOG.md) §151）／2026-10-25（MiniMax H3 の単発の A2V〔音声から映像。台帳§1-103〕: §3.5 の`constraints`に`source_audio`、§3.12 の事前検証、§5.1 の表に`source_audio`、§5.4 に1行。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.101・§6.2・§6.2b、フロントエンド実装は[`DEVLOG.md`](DEVLOG.md) §149）／2026-10-24（プロンプトの文字数の上限〔2,000文字〕の撤廃〔台帳§1-112〕: §5.1 の`prompt`・`negative_prompt`の行と §5.2 の`prompt`の行。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.98・§6.2、フロントエンド実装は[`DEVLOG.md`](DEVLOG.md) §147）／2026-10-24（プロンプトのトークン数〔台帳§1-111〕: §3.24〔新設〕に`POST /utils/prompt-tokens`、§3.5 の`constraints`に`prompt_token_limit`、認証の要る経路の列挙、§9 のテストの例。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.97・§6.1・§6.2b、フロントエンド実装は[`DEVLOG.md`](DEVLOG.md) §146）／2026-10-23（Chained のクリップごとのプロンプトを「置き換え」から「追記」へ〔台帳§1-110〕: §5.2 の`prompt`の行と`ChainClip`の行、合成後2,000文字を超えると422。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.96・§6.2、フロントエンド実装は[`DEVLOG.md`](DEVLOG.md) §145）／2026-10-21（Settings の Fused GGUF の行: §3.5 の`unsupported_features`の説明、§5.1 の4例目。正本は仕様書 v0.5.95、実装は[`DEVLOG.md`](DEVLOG.md) §144）／2026-10-19（MiniMax H3 のキーフレーム〔台帳§1-97〕: §3.2 の`limits`からキーフレームの格子の2鍵を削除、§3.5 の`constraints`に`keyframes`、§5.1 の`conditioning_images`の行と`ConditioningImage`〔位置は系統の格子・`strength`は省略可〕。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.94・§6.2・§6.2b、フロントエンド実装は[`DEVLOG.md`](DEVLOG.md) §143）／2026-10-19（VRAM 16GB mode の文言の現行化: §5.1 の`vram16_mode`の行に数値の約束の実際と、案内がジョブの`error`に入ること）／2026-10-18（VRAM 16GB mode〔台帳§1-101〕: §5.1 の表に`vram16_mode`、「高速化フィールドの送信規約」を7フィールドへ、§5.2 の表に「連結生成には無い」の1行）／2026-10-18（MiniMax H3 第 2 弾: §3.5 に`constraints`と`transformer_weight_class`の`h3`の扱い、§3.2 の`comfort_budgets`の外側の鍵、§5.1 の`GenerateRequest`の表〔系統の規則表・`num_inference_steps`の既定`null`・`shift_video`／`shift_audio`〕、§7 のステップ数の行）／2026-10-15（Alpha Gen 第3弾＝出口: §3.18a〜§3.18e〔新設〕に`POST /jobs/{job_id}/alpha/rgba`・`POST /jobs/{job_id}/alpha/chroma`と取得の3本、エラーコード一覧に`JOB_NOT_ALPHA`・`ALPHA_OUTPUT_NOT_READY`・`ALPHA_OUTPUT_FAILED`、§6 に`alpha`。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.89・§6.3c、決定事項はバックエンド[`ALPHAGEN_DESIGN.md`](../../../Docs/ALPHAGEN_DESIGN.md) §10） / 2026-10-14（§3.2 の`alpha_gen_budget`と§5.5 の`light_mode`・寸法の説明を現行化。縮小は軽量モードだけで、1段原寸モードは快適上限と無関係に原寸で生成する。`alpha_gen_budget`はサーバーが読まない操作パネルの線になった。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.88・§6.3b・§6.7、理由はバックエンド[`ALPHAGEN_DESIGN.md`](../../../Docs/ALPHAGEN_DESIGN.md) 第2部 §24） / 2026-10-13（§5.5 の`AlphaGenRequest`から`frame_rate`を削除。マットは元動画のfpsのまま作り、サーバーが測る。エラーコード一覧の`ALPHA_GEN_INVALID`にfpsの条件を追記。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.87・§6.3b） / 2026-10-07（Alpha Gen 第1弾: §3.2 の`comfort_budgets`に`alpha_gen_budget`、§5.5〔新設〕に`POST /generate/alpha`・`GET /jobs/{job_id}/matte`・`JobResponse.matte`、エラーコード一覧に`ALPHA_GEN_INVALID`を追記。§6 に`matte`の1行。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.86・§6.3b、設計はバックエンド[`ALPHAGEN_DESIGN.md`](../../../Docs/ALPHAGEN_DESIGN.md)） / 2026-10-06（§3.2 の`comfort_budgets`を重みの種別入りの行〔`requires.weight_class`〕に書き換え、`chain_comfort_token_budget`の「表が来ていれば使われない」を「一致する行が無いときの落ち先」に訂正。§3.5 に`base_models[].transformer_weight_class`を追記。バックエンド台帳`PENDING_TASKS.md` §1-31、正本はバックエンド[`COMFORT_LIMIT_TABLE.md`](../../../Docs/COMFORT_LIMIT_TABLE.md) 第1節・[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.7・§6.9(c)。同日 §7 の追補に Repeat count の注記） / 2026-10-03（§3.4 とエラーコード一覧に、読み込み中の `/pipeline/unload` も 409 `PIPELINE_LOADING` を返すことを追記。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) v0.5.81・§6.9(f)） / 出典: 調査エージェント報告(2026-07-07)。エラーコード一覧・§3.12・§3.13は、モデル読み込み中の`/generate`・`/generate/chain`がジョブ作成前に同期で`409 PIPELINE_LOADING`を返すようになったことに伴う追記(2026-08-31。バックエンド`Videomni_Backend_Specification.md` §6.9(f)、実装は`DEVLOG.md` §98)。§12はフロントエンド実装完了(1.0.0-rc1)に伴う追記(2026-07-08)。§5.2・§12.4はバックエンドのchain拡張(clips24枠・chunked_upsample・chainへのloras/reference_video_id全面解禁)とポーリングタイムアウト延長に伴う追記・修正(2026-07-15)。§12.2は「未解消の穴」がN2/N3実装で解消済みになったことの追記(2026-07-17)。§5.1・§5.2・§7はNAG（Normalized Attention Guidance）解禁(バックエンドコミット2ae497b)に伴う追記(2026-07-28)。§10はバックエンド新設のMCPサーバー(`mcp_server/`、このAPIのもう一つのクライアント)に伴う追記(2026-07-28)。§5.1・§5.2・§7はVSF（Value Sign Flip。NAGに続く2つ目の非CFGネガティブプロンプト手法）の`neg_method`/`vsf_scale`追加とフロントエンド追随完了に伴う追記(2026-07-29)。§3.1・§5.1・§5.2・§7はAcceleration（生成の高速化。`attention_backend`＝SageAttentionのジョブ単位切替と、モックの`vae_mode`）の追加とフロントエンド追随・実機ゲート合格に伴う追記(2026-08-01)。§5.1・§5.2はモデル骨格のジョブ間キャッシュ(`keep_resident`。前処理の待ち時間を2本目以降から消す代わりにメインメモリを約20GB占有する切替)の追加とフロントエンド追随・エージェント実機ゲート合格に伴う追記(2026-08-03)。§5.1・§5.2・§7.1はGGUF逆量子化の1カーネル化(`fused_gguf_dequant_kernel`。生成結果を変えずに約17.5%短縮する切替)の追加と既定on反転に伴う追記と修正(2026-08-04)。§3.2・§5.2はRetake(`retake`)とStage-2クリップ長連動の窓上限を追記(2026-08-10)。§5.2・§5.4は長尺A2V（クリップ連結でのA2V＝音声から動画を生成する機能の複数クリップ解禁。`source_audio`の「clips=1本限定」撤廃）に伴う修正(2026-08-10)。§3.6・§5.2・§7はチェーン（`/generate/chain`）の参照動画（IC-LoRA）の複数クリップ解禁（長尺IC-LoRA。`reference_video_id`の「clips=1本限定」撤廃と`depth-control`専用の新エラーコード`LORA_DEPTH_CHAIN_UNSUPPORTED`追加、`GET /loras`への`preprocess`/`reference_downscale_factor`追加）に伴う追記(2026-08-11)。§2・§3.10・§5.2はEnd source（素材（末尾）。`/generate/chain`の`end_source`と、`POST /upload/video`応答の`frame_count`/`fps`）の追加に伴う追記(2026-08-16)。§5.2は同機能の**窓内モード**化（クリップ1本＝素材をクリップ自身の末尾として凍結し出力尺は変わらない・推奨／2本以上＝旧方式・非推奨）に伴う全面書き換え(2026-08-17)。§5.2は錨の固定強度`strength`（既定1.0・Stage-1のみソフト化可能・Stage-2は常にハード凍結）追加に伴う追記(2026-08-18)。§5.2・§5.4は同機能の逆順Chained化（クリップ2本以上＝`reverse`。出力尺はクリップ合計のまま・新422・旧方式は到達不能化）に伴う全面改稿(2026-08-18)。§5.2は同機能の第3弾（錨への素材音声の凍結。素材に音声トラックがあれば窓内モード・逆順Chainedいずれの錨クリップでも常にその音声を凍結し、`strength`は映像専用のつまみになった）に伴う追記(2026-08-18)。§3.2はSingleタブの賢い快適上限マーカー（`limits.single_comfort_token_budget`＝44880の新設。5つの高速化トグル全onのときだけ有効で、1つでもoffなら`spill_free_frames`が正）の追加に伴う追記(2026-08-18)。§3.5・§5.1・§5.2はLTX 2.5の高速化第3弾(SageAttention＝`attention_backend`)の開通に伴う追記・修正(2026-08-25。`unsupported_features`は6件へ、単発の422系は4個・連結の422系は5個へ。正本はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §77。**オーナーの目視ゲートG8は2026-08-25に合格し、その記録は同 §77.10**)。§5.1の`attention_backend`欄は、そのオーナー目視ゲートG8の合格(2026-08-25)を反映して更新した。§3.5・§5.1・§5.2・§5.4は撮り直し(Retake)と素材（末尾）(End source)のLTX 2.5開通に伴う修正(2026-08-26。`unsupported_features`は**4件**へ、連結の422系は**3個**へ〔全34件＝422系3／無視5／動作23／従属3〕。単発側の4分類は無変更。**連結生成のスキーマが表現できるモードは、これで全部LTX 2.5でも通る**。正本はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §78。**オーナーの目視ゲートG8は2026-08-30に合格＝同 §78.14**)。§3.5・§5.1は画角拡張(Outpainting)のLTX 2.5開通に伴う修正(2026-08-29。`unsupported_features`は**3件**へ、単発の422系は**3個**・動作は**17個**へ〔全28件＝422系3／無視5／動作17／従属3〕。連結側の4分類は無変更。**これで単発生成の側にも連結生成の側にも、断っている「モード」は1つも残っていない**。正本はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §79。**オーナーの目視ゲートG8′は2026-08-29に合格＝同 §79.11**)。§3.5・§5.1・§5.2は非CFGネガティブプロンプト(NAG／VSF)のLTX 2.5開通に伴う修正(2026-08-30。`unsupported_features`は**2件**へ、単発・連結とも422系は**2個**・無視は**2個**・動作は**24個／30個**・従属は**0個**へ〔単発 全28件＝422系2／無視2／動作24／従属0、連結 全34件＝422系2／無視2／動作30／従属0〕。**7つのフィールドが3つの分類から同時に「動作」へ移り、「従属」は両スキーマとも空になった**〔**空でも表は残す**〕。正本はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §80。**オーナーの目視ゲートG8は2026-08-30に合格＝同 §80.10**)。§3.2は快適上限マーカーのエンジン系統〔ベースモデルの世代〕別配信テーブル`limits.comfort_budgets`の新設に伴う追記(2026-08-31。従来の`single_comfort_token_budget`／`chain_comfort_token_budget`は表を持たない古いサーバー向けの互換値へ降格。線の正本はバックエンド[`COMFORT_LIMIT_TABLE.md`](../../../Docs/COMFORT_LIMIT_TABLE.md) §1.1、較正の記録は[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §84)。**§3.1・§5.1・§5.2・§7は`vae_mode`（PrunaVAED＝枝刈り版の映像VAEデコーダ）の失効記述の是正(2026-09-01)**——同フィールドは2026-08-05から実機能であり、フロントエンドも送信・永続化・操作UIを持つのに、本書は3箇所で「モック（受理のみ）」と書いたままだった。**旧§7.1「モックのみ＝『出すが無効化する』機能」の節は、唯一の項目だった`vae_mode`が実機能になってメンバーが1つも無くなったため削除し**、そこにあった高速化5フィールドの送信規約は§5.1の本文へ移した（LTX 2.5がアクティブな間の行ごと非表示・保存値の`default`正規化を含む）。台帳の記録はバックエンド[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-118、設計正本は同[`PRUNAVAED_WORKORDER.md`](../../../Docs/PRUNAVAED_WORKORDER.md) §6。**§2・§3.6・§5.2は、kohya形式LoRAの受け入れに伴う新エラーコード`LORA_FORMAT_UNSUPPORTED`(422)の追加と、撮り直し（Retake）でのスタイルLoRA併用の解禁に伴う追記(2026-09-02。§3.6には「エンジンのローダーが読めない書式のファイルも`GET /loras`の一覧には出る（断るのは生成時）」ことを明記した。正本はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §88、台帳は同[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-108・§3-62-02)。** **§3.5・§5.1・§5.2は、高速化フィールドの6つ目`keep_resident_embeddings`（LTX 2.5の埋め込み処理器〔embeddings processor＝プロンプトを読み取ったあとの内部表現を整える部品〕のジョブ間常駐）の新設に伴う追記・修正(2026-09-03。バックエンド台帳§3-114)。この1件だけは向きが逆で、**LTX 2.3の`unsupported_features`が初めて空配列でなくなった**——名指ししている部品がLTX 2.5にしか無いため、非対応を宣言するのはLTX 2.3の側である。4分類は単発が全29件〔422系2／無視2／動作25／従属0〕、連結が全35件〔422系2／無視2／動作31／従属0〕へ。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.10(d)・(f)、実測は同[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §92、フロントエンド実装は[`DEVLOG.md`](DEVLOG.md) §106)。** **§3.2は`comfort_budgets`のプロファイル直下へ`outpaint_budget`（画角拡張〔Outpainting〕の快適上限マーカーのトークン予算）が加わったことに伴う追記(2026-09-05。それまでフロントエンドが自前の定数表として持っていた線をサーバー配信へ合流させたもので、**線の値は動いていない**。`null`・欠落は「線なし」＝警告を出さない、が唯一の規則である。値の正本はバックエンド[`COMFORT_LIMIT_TABLE.md`](../../../Docs/COMFORT_LIMIT_TABLE.md) §9、実装と設計判断の記録は同[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §99、フロントエンド実装は[`DEVLOG.md`](DEVLOG.md) §111)。** **§5.2は素材（冒頭）（`source_video`）と素材（末尾）（`end_source`）をクリップ2本以上で併用したときの新モード`"bridge"`（ブリッジモード）の追加に伴う全面追記(2026-09-07。それまで422で拒否していた組み合わせが受理へ転じた加算方向の変更で、フィールド・型・エラーコードの増減は無い。契約の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2、実測とゲートは同[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §102、設計の理由は同[`CHAIN_STAGE2_RESEARCH_NOTES.md`](../../../Docs/CHAIN_STAGE2_RESEARCH_NOTES.md) §11の【2026-09-07】の項、フロントエンド実装は[`DEVLOG.md`](DEVLOG.md) §113、台帳のクローズ記録はバックエンド[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-90)。** **§2・§3.1・§3.20〜§3.22・§7は物体追尾（部分フィルタの枠を追跡AIに追わせる機能）の新設に伴う追記(2026-09-11。動画生成とは別の名前空間`/utils/track/*`にエンドポイントが3本増え、エラーコードが5つ増え、`GET /status`に`tracking`ブロックが1つ加わった。**生成の契約〔§5・§6〕には一切触れていない**——追尾はジョブを作らず、キューの枠を取らず、GPUも保存領域も使わない。機能全体の正本はバックエンド[`OBJECT_TRACKING_DESIGN.md`](../../../Docs/OBJECT_TRACKING_DESIGN.md)で、API契約は同書§4が正本である)。** **§2・§3.5・§5.1・§5.4はInpainting（マスクによる部分再生成。マスク動画の白い領域の内側だけを描き替える機能）の新設に伴う追記・修正(2026-09-14実装・2026-09-15クローズ。`GenerateRequest`に`inpaint`〔`InpaintSpec`〕が1つ加わり、エラーコードが7つ〔`INPAINT_*`。404はマスクが見つからない1つだけで、残る6つは422〕増えた。**エンドポイントは1本も増えていない**——Inpaintingは`POST /generate`の新しいモードである。LTX 2.5は`inpaint`を`FEATURE_UNSUPPORTED`(422)で断るため、`unsupported_features`は同エンジンで3件へ、単発側の4分類は全30件〔422系3／無視2／動作25／従属0〕へ動いた。**連結生成の契約〔§5.2〕には一切触れていない**。機能全体の正本はバックエンド[`INPAINTING_DESIGN.md`](../../../Docs/INPAINTING_DESIGN.md)、実測とゲートは同[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §105、クローズ記録は同[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-55-02、フロントエンド実装は[`DEVLOG.md`](DEVLOG.md) §116である)。** **§2・§3.23・§5.1・§5.2・§10は、生成条件のmp4埋め込み（完成したmp4のコンテナの`comment`タグへ、`metadata.json`と同じJSONを書き込む機能。A1111〔Stable Diffusion web UI〕がPNGに生成条件を書き込むのと同じ考え方）と、その読み出し口`POST /utils/mp4-info`の新設に伴う追記(2026-09-24。単発・連結の両スキーマに`embed_mp4_metadata`が加わり、読み出し口専用のエラーコードが増えた。**既存のフィールドと応答の形は変わっていない**。契約の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.1・§6.2・§6.6・§6.8、実測とゲートは同[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §115、フロントエンド実装は[`DEVLOG.md`](DEVLOG.md) §124。あわせて§3.17に`joined.mp4`のタグの規則、§4の注意点に`peak_vram_mb`の読み先、§9にテストの使用例を1行ずつ足した)。** **§5.2の`stage2_window`と`retake`は、連結生成のStage-2の窓（潜在クリップ）に`w25`〜`w61`の13段が加わったことに伴う追記(2026-09-25。`stage2_window`は全16名になり、Retakeの窓長の上限は8×潜在フレーム数−7〔`standard`=169・`high_resolution`=145・`w61`=481〕として窓に連動する。台帳はバックエンド[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-165、記録は同[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §116、フロントエンド実装は[`DEVLOG.md`](DEVLOG.md) §125)。** **§3.5は、transformer の一覧には GGUF と量子化 safetensors が同じ形で並び、重みの種別を示す項目は無いことの追記(2026-09-27)。** **§5.2の`prompt`とChainClipは、クリップ別プロンプトは共通プロンプトを置き換えること〔結合しない〕と、Stage-2は全窓がクリップ0の実効プロンプト1本を使うことの追記(2026-09-28。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2)。** **§3.4・エラーコード一覧は、`/pipeline/unload`が読み込み中に409 `PIPELINE_LOADING`を返すようになったことに伴う追記(2026-10-03。バックエンド仕様書 v0.5.81。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.9(f))。**

関連ドキュメント: [SDK_REFERENCE.md](SDK_REFERENCE.md) ／ [WEB_RESEARCH.md](https://github.com/Rootport-AI/Nz-Videomni-Research/blob/main/AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/Docs/WEB_RESEARCH.md) ／ [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md) ／ [BRIDGE_CONTRACT.md](BRIDGE_CONTRACT.md) ／ [DEVLOG.md](DEVLOG.md)

対象: `Nz-Videomni`（REST API）。**基本方針は凍結**（フロントエンド側の都合でバックエンドAPIを変えない）だが、**V2V結合(Join)機能の復活のために限定的な解除・拡張を行った実績がある**（`POST /jobs/{job_id}/join` の `source_tail_seconds`、応答の `trimmed_source_seconds`／`source_fps` など。本文§3.17・§3.18・§6に反映済み）。したがって「変更禁止」ではなく「必要が確定した箇所だけをオーナー承認のうえで拡張する」という運用である。本ドキュメントはフロントエンド(`.aux2`プラグイン)実装のための一次参照であり、`gradio_ui/api_client.py` ・ `gradio_ui/handlers.py` ・ `Videomni_Backend_Specification.md` ・ [`../Mock/AVIUTL2_DESIGN_BRIEF.md`](../Mock/AVIUTL2_DESIGN_BRIEF.md)（デザインブリーフの生きた正本・**必読**。別のリポジトリ Nz-Videomni-Research の`Docs/AVIUTL2_DESIGN_BRIEF.md`（凍結スナップショット。v2時点で凍結、オーナー決定2026-08-11）は別物）を根拠資料とする。

---

## 0. 全体像

- **プロトコル**: HTTP REST(JSON)のみ。**WebSocket / SSE は無し**。進捗取得は**1秒間隔のポーリング**。
- **アプリ1プロセス＋エンジンのワーカー、用途別の複数のvenv**(venvの数と内訳の正本はバックエンド `README.md` §0「環境分離ポリシー」の「venv の構成」。任意導入の`./.venv-utils`〔物体追尾〕もある)。
  - `./.venv`(torch無し): FastAPIアプリ本体。API・ジョブ管理・Gradio検証UI・モックbackend。
  - `./.venv-engine`(LTX 2.3)／`./.venv-engine-ltx25`(LTX 2.5)／`./.venv-engine-h3`(MiniMax H3。任意導入): 実推論worker。ベースモデルの系統ごとに分かれており、**同時に動くのは1つだけ**である。アプリが `subprocess` として自動spawnするため、**フロントエンドは engine を直接意識する必要はない**。
- **backend選択**: `config.model.backend` = `auto` / `mock` / `real`(`config.yaml`の`model.backend`)。`auto`はGPU+モデルがあれば`real`、無ければ`mock`(合成クリップ)。**モックでもAPI・スキーマ・出力構造は実物と同一**なので、フロントはbackendの別を意識せず開発できる。開発中のE2E確認は原則mockバックエンドで行う。
- 一次資料: `Videomni_Backend_Specification.md`(API契約詳細)、`Docs/RESOLUTION_DURATION_CAPABILITY.md`(解像度別性能実測)、[`../Mock/AVIUTL2_DESIGN_BRIEF.md`](../Mock/AVIUTL2_DESIGN_BRIEF.md)(本フロントエンド専用の設計ブリーフ。§5「変えてはいけない制約」、§4「性能の現実」が必読)。

## 1. 起動・接続

### 起動方法
- **標準（エンドユーザー向け）**: リポジトリ直下の `setup.bat` で導入し、`run.bat` で起動する（バックエンド `README.md` §1「かんたんインストール」・§2「起動」）。`run.bat` は `run.ps1` を呼ぶだけの薄いラッパー。
- **推奨（開発者向け）**: `run.ps1` を直接実行する。環境変数(`UV_PYTHON_INSTALL_DIR`)の設定と `tools/` の `PATH` 前置を済ませてから、末尾で `.venv\Scripts\python.exe main.py @Args` を実行する。
- 直接: `.\.venv\Scripts\python.exe main.py`。
- real backend選択時、アプリが、選択中のベースモデルの系統のworkerを自動spawn（バックエンド `README.md` §3「アーキテクチャ」）。フロント側からの手動起動は不要。

### 接続先
- **既定ホスト/ポート: `127.0.0.1:18620`**(`config.yaml`の`server.host`／`server.port`、`config.py::ServerConfig`)。
- APIベースパス: **`/api/v1`**(`main.py::build_app` の `app.include_router(api_router, prefix="/api/v1")`)。全エンドポイントは `http://127.0.0.1:18620/api/v1/...`。
- 付随ルート: `GET /` → `/ui` に307リダイレクト(`main.py::register_root_route`)、`/docs`(Swagger UI)、`/ui`(Gradio検証UI)、`/favicon.ico`。
- **Swagger(`/docs`)と OpenAPI(`/openapi.json`)が使える**ので、フロント開発時のスキーマ確認に有用。

### CLIオプション(`main.py::parse_args`、バックエンド `README.md` §2「CLI オプション」)

| オプション | 意味 |
|---|---|
| `--listen` | `0.0.0.0`にバインド(家庭内LAN公開) |
| `--port <n>` | ポート変更 |
| `--api-key <key>` | Bearer認証を要求 |
| `--allow-all-cors` | CORS全許可 |
| `--config <path>` | config.yamlパス指定 |
| `--te-offload`/`--no-te-offload`, `--dit-cpu-load`/`--no-dit-cpu-load` | VRAM最適化(フロント無関係) |

### 認証(`api/deps.py::require_auth`)
- `config.server.api_key`(既定 `null`)が設定されている場合のみ、下の列挙のエンドポイントに `Authorization: Bearer <key>` ヘッダが必要。未設定なら認証不要。
- 認証が掛かるのは `require_auth` 依存を持つエンドポイントのみ = `/generate`, `/generate/chain`, `/generate/alpha`, `/upload/*`, `/pipeline/load`, `/pipeline/unload`, `/jobs/{id}/join`, `POST /jobs/{id}/alpha/*`(§3.18a・§3.18b), `DELETE /jobs/{id}`, `/utils/track/*`(§3.20〜§3.22、3本とも), `/utils/mp4-info`(§3.23), `/utils/prompt-tokens`(§3.24)。**GET系(status/config/job/loras/models/`/loras/{name}/thumbnail`)と`POST /loras/reload`は認証不要**(`api/loras.py`の2本とも`require_auth`を持たない)。
- 認証失敗は `401` + `{"error":{"code":"UNAUTHORIZED",...}}`。

### CORS(`main.py`の`LOCALHOST_CORS_REGEX`と`build_app`のCORSミドルウェア登録)
- 既定は `http://127.0.0.1` / `http://localhost`(任意ポート)のみ許可。WebView2からのCORS制約を回避するため、フロント設計はネイティブ側HTTPプロキシ経由を基本とする（詳細は [SDK_REFERENCE.md](SDK_REFERENCE.md) 参照）。

## 2. エラー形式(全エンドポイント共通)

`api/errors.py` により、全ドメインエラーは以下のエンベロープで返る(`main.py::register_exception_handlers`、`errors.py::APIError.to_envelope`):

```json
{ "error": { "code": "STRING_CODE", "message": "...", "job_id": "...(任意)", "detail": "...(任意)" } }
```

バリデーションエラー(422)は特別で(`main.py::register_exception_handlers`内の`_validation_handler`):
```json
{ "error": { "code": "VALIDATION_ERROR", "message": "Request validation failed",
  "detail": [ {"loc": [...], "msg": "...", "type": "..."} ] } }
```

### エラーコード一覧(`api/errors.py`)

| code | HTTP | 発生条件 |
|---|---|---|
| `JOB_BUSY` | 409 | 既にジョブ実行中(同時1ジョブ制約) |
| `UPLOAD_INVALID_TYPE` | 400 | 非対応画像/ファイル形式 |
| `UPLOAD_TOO_LARGE` | 400 | サイズ超過 |
| `IMAGE_NOT_FOUND` | 404 | image_id不明 |
| `REFERENCE_VIDEO_NOT_FOUND` / `SOURCE_VIDEO_NOT_FOUND` / `SOURCE_AUDIO_NOT_FOUND` / `END_SOURCE_NOT_FOUND` / `REFERENCE_NOT_FOUND` / `RETAKE_VIDEO_NOT_FOUND` / `OUTPAINT_SOURCE_NOT_FOUND` | 404 | アップロードIDが解決できない(`END_SOURCE_NOT_FOUND`は動画素材のみ、§5.2。`REFERENCE_NOT_FOUND`はMiniMax H3の`references[i].id`で、2026-10-28追加、§5.1。`RETAKE_VIDEO_NOT_FOUND`は`retake.video_id`。`OUTPAINT_SOURCE_NOT_FOUND`はMiniMax H3の`outpaint.source_video_id`で、2026-11-10追加、§5.1) |
| `SOURCE_VIDEO_TOO_SHORT` / `SOURCE_AUDIO_TOO_SHORT` / `END_SOURCE_TOO_SHORT` | 422 | 素材が短すぎる(`END_SOURCE_TOO_SHORT`は動画素材のみ、§5.2) |
| `SOURCE_AUDIO_SILENT` / `REFERENCE_AUDIO_SILENT` | 422 | 音声トラックはあるが全サンプルが0(無音)。`SOURCE_AUDIO_SILENT`はA2Vの元音声、`REFERENCE_AUDIO_SILENT`はMiniMax H3の音声の参照(§5.1)。2026-11-01追加 |
| `REFERENCE_AUDIO_NO_STREAM` | 422 | MiniMax H3の音声の参照に音声トラックが無い(§5.1。A2Vの元音声では同じ場合に`SOURCE_AUDIO_TOO_SHORT`)。2026-10-31追加 |
| `RETAKE_WINDOW_OUT_OF_RANGE` | 422 | 撮り直しで要求した窓(`window_start_sec`＋`num_frames`)が素材に収まらない |
| `RETAKE_VIDEO_NO_AUDIO` | 422 | 撮り直しで元の音声を使う指定(LTXは「映像のみ」、MiniMax H3は音声のStrength > 0)なのに、素材に音声トラックが無い。操作パネルは黄色の注意で案内する。2026-11-08追加 |
| `OUTPAINT_SOURCE_ODD_SIZE` | 422 | MiniMax H3の画角拡張(Outpainting、§5.1の`outpaint`)で、元動画の幅か高さが奇数(アプリが切り出すmp4がyuv420pで奇数の寸法を書けないため。LTXの経路では出ない)。2026-11-10追加 |
| `OUTPAINT_VIDEO_NO_AUDIO` | 422 | MiniMax H3の画角拡張で、元の音声を使う指定(音声のStrength > 0。省略したときの既定0.5を含む)なのに、元動画に音声トラックが無い。操作パネルは黄色の注意で案内する。2026-11-10追加 |
| `LORA_NOT_FOUND` | 404 | 未登録LoRA名 |
| `LORA_REQUIRES_REFERENCE` | 422 | 制御LoRAに参照動画が無い |
| `REFERENCE_REQUIRES_CONTROL_LORA` | 422 | 参照動画が指定されているのに制御系LoRAが1本も無い（`LORA_REQUIRES_REFERENCE`の逆方向。単発・チェーン共通。2026-08-03新設） |
| `LORA_PREPROCESS_CONFLICT` | 400 | 参照動画1本に複数種の前処理要求 |
| `LORA_FORMAT_UNSUPPORTED` | 422 | 指定したLoRAファイルの重み鍵の書式を、エンジンのローダーが読めない（**2026-09-02新設**）。**読めるのはA/B形式（`lora_A`/`lora_B`）とkohya形式（`lora_down`/`lora_up`＋`alpha`。鍵はドット区切りのみ）の2つだけ**で、DoRA・LoHa・LoKr・アンダースコア連結鍵のkohya（`lora_unet_…`）・LoRAの重み鍵を1つも持たないファイルは、ジョブを作る前にここで断る。`detail`に書式名と鍵の実例が入る。**それ以前は黙って空振りし、LoRA無しと同じ動画が出ていた。** 正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.8、実装記録は同[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-108 |
| `LORA_DEPTH_CHAIN_UNSUPPORTED` | 422 | チェーン（2クリップ以上）で`depth-control`アダプタを要求した（**2026-08-11新設**。深度前処理〔Video-Depth-Anything〕が全編一括設計でメモリに載らないための制限。depth以外の制御系〔canny/pose〕・参照系〔upscaler/deblur〕は多クリップで受理される。クリップ1本のチェーンと単発生成はdepth込みで従来どおり使える。旧`LORA_CONTROL_UNSUPPORTED_IN_CHAIN`〔2クリップ以上での制御系IC-LoRA全体拒否〕を置換） |
| `LORA_THUMBNAIL_NOT_FOUND` | 404 | サムネイル無し |
| `REFERENCE_RESOLUTION_INVALID` | 422 | 参照動画ジョブで width/height が128の倍数でない |
| `INPAINT_PREPROCESS_CONFLICT` | 422 | Inpainting（マスクによる部分再生成、§5.1の`inpaint`）で、参照動画を前処理（輪郭抽出・姿勢推定・深度推定）へ通す制御LoRAを併用した（**2026-09-14新設**）。センチネル緑で塗ったキャンバスは生の画素のまま制御LoRAへ渡す必要があるため。画角拡張の`OUTPAINT_PREPROCESS_CONFLICT`と同じ理由・同じ判定である。**以下7つの`INPAINT_*`はすべて2026-09-14新設で、機能全体の正本はバックエンド[`INPAINTING_DESIGN.md`](../../../Docs/INPAINTING_DESIGN.md)、クローズ記録は同[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-55-02である** |
| `INPAINT_SOURCE_MISMATCH` | 422 | 要求の`width`/`height`が、対象動画の実寸を128の倍数へ切り上げた値（＝キャンバス）と一致しない。**対象動画の辺が256画素未満のときも同じ符号**（どちらも「この素材ではキャンバスを作れない」という同じ結論で、直し方も同じ＝素材を差し替える）。寸法を読み取れなかったときもここ。**格子は系統で違う**: MiniMax H3（2026-11-12から）は32の倍数で、`message`の数字も`multiple of 128`ではなく`multiple of 32`になる。H3では元動画の縦横が奇数のときもこの符号（`detail`が理由を名指しする） |
| `INPAINT_MASK_NOT_FOUND` | 404 | `inpaint.mask_video_id`が保管庫に無い（アップロードが失敗したか、保存期間を過ぎて消えている）。**2026-11-12までは`INPAINT_*`のうち404はこれだけだった**（MiniMax H3の元動画の`INPAINT_SOURCE_NOT_FOUND`が加わった） |
| `INPAINT_MASK_RESOLUTION_MISMATCH` | 422 | マスク動画の解像度が対象動画の実寸と一致しない。**マスクは引き伸ばさない**——拡大縮小すると境界が利用者の見ていない量だけ動くため |
| `INPAINT_MASK_FRAME_MISMATCH` | 422 | マスク動画の枚数が`num_frames`と一致しない。足りないまま通すと、ffmpegの既定の同期規則で最終フレームが繰り返され、窓の後半が「何も描き替えない」まま静かに通ってしまう。**MiniMax H3（2026-11-12から）では条件が「24fpsに換算して`num_frames`枚以上」になる**（アプリがマスクを先頭から24fps・ちょうど`num_frames`枚に切り出して使うため。`message`は`… at least num_frames frames (counted at 24 fps)`） |
| `INPAINT_WINDOW_OUT_OF_RANGE` | 422 | 要求した窓が対象動画に収まらない（撮り直しの`RETAKE_WINDOW_OUT_OF_RANGE`の鏡で、GPUを使う前に断る） |
| `INPAINT_LORA_INVALID` | 422 | 制御LoRAがちょうど1本でない。**実際に出るのは「2本以上」のときだけ**で、0本のときは`REFERENCE_REQUIRES_CONTROL_LORA`が先に断る |
| `INPAINT_SOURCE_NOT_FOUND` | 404 | MiniMax H3のInpainting（§5.1の`inpaint`）で、`inpaint.source_video_id`が保管庫に無い（LTXの元動画`reference_video_id`の404は`REFERENCE_VIDEO_NOT_FOUND`のまま）。2026-11-12追加 |
| `INPAINT_VIDEO_NO_AUDIO` | 422 | MiniMax H3のInpaintingで、元の音声を使う指定（`inpaint.audio_strength` > 0。省略したときの既定0.5を含む）なのに、元動画に音声トラックが無い。操作パネルは赤いエラーカードの代わりに黄色の注意「元動画に音声トラックがありません。音声の Strength を 0 にするか、音声つきの動画を使ってください。」で案内する（画角拡張の`OUTPAINT_VIDEO_NO_AUDIO`と同じ型）。2026-11-12追加 |
| `ALPHA_GEN_INVALID` | 422 | Alpha Gen(§5.5)の要求を、この素材・この窓・この寸法では組み立てられない（**2026-10-07新設**）。素材の寸法が測れない／辺が奇数／辺が256画素未満／素材のfpsが測れない・整数に丸めて1-60を外れる／窓が素材に収まらない／作業寸法（軽量モードで縮めた寸法。OFF では元の寸法）かキャンバスが範囲外／組み立てた内部の要求が検証に落ちる／`alpha-gen`がcontrol・前処理なしで登録されていない。`POST /generate`に内部ブロック`alpha_gen`を付けたときもこれで断る。何が悪いかは`detail`が名指しする |
| `MODEL_NOT_FOUND`/`MODEL_FILE_MISSING`/`MODEL_INCOMPATIBLE` | 404/422/422 | モデル選択関連。**2026-11-23 から、MiniMax H3 の`pi_h3`(§5.1)で選んだ pi-H3 のファイルが無いときは`MODEL_FILE_MISSING`、本体の重みと名前や形が合わないときは`MODEL_INCOMPATIBLE`**(どちらもジョブを作る前。`detail`に事実を書いた日本語の文。操作パネルは決まり文句の下に`detail`を1行足して出す)。**2026-12-12 から、pi-H3 v1.5 の 2 つの選択(`"v15_4steps"`・`"v15_2steps"`)も同じ**。版ごとに導入されているかは`GET /status`の`pi_h3.available`(§3.1)で前もって分かるが、判定の正本は送信のときのこの 422 である(操作パネルは、導入されていないと分かった版を選べなくし、保存済みの選択は Off に戻す。§3.1) |
| `JOB_NOT_FOUND` | 404 | job_id不明 |
| `VIDEO_NOT_READY` | 409 | 完了前に動画取得 |
| `JOB_NOT_JOINABLE`/`JOIN_FAILED`/`JOINED_NOT_READY` | 422/503/404 | V2V結合関連 |
| `JOB_NOT_ALPHA`/`ALPHA_OUTPUT_FAILED`/`ALPHA_OUTPUT_NOT_READY` | 422/503/404 | Alpha Gen の出口関連(§3.18a〜§3.18e。**2026-10-15新設**)。順に、対象がAlpha Genのジョブではない／ffmpegの合成か出来たファイルの置き換えが失敗／成果物を作る前に取得した |
| `PIPELINE_LOAD_FAILED` | 503 | モデルロード失敗 |
| `PIPELINE_LOADING` | 409 | 読み込み中のパイプラインへ重ねてロードを要求した。**2026-08-31から`/generate`・`/generate/chain`も、ジョブを作る前に同期でこれを返す**。**2026-10-03から`/pipeline/unload`も読み込み中はこれを返す**（バックエンド`Videomni_Backend_Specification.md` §6.9(f)。詳細は§3.12・§3.13） |
| `GPU_OOM` | 503 | 生成中VRAM不足 |
| `GENERATION_FAILED` | 503 | 生成失敗 |
| `UNAUTHORIZED` | 401 | APIキー不一致 |
| `TRACK_BUSY` | 409 | 追尾のセッションが既に1本開いている（**2026-09-11新設**。同時に開けるのは1本だけ。§3.20） |
| `TRACK_UNAVAILABLE` | 503 | 追尾の仕組みが導入されていない、またはワーカーを起動できない（**2026-09-11新設**。事前判定には `GET /status` の `tracking` を使う。§3.1） |
| `TRACK_SESSION_NOT_FOUND` | 404 | 知らないセッション番号（**2026-09-11新設**。閉じたあとの2度目の`DELETE`もここに落ちる。§3.22） |
| `TRACK_FRAME_INVALID` | 400 | 送ったフレームのバイト長がセッションの`frame_bytes`と合わない（**2026-09-11新設**。上限を超える`Content-Length`もここで断る。§3.21） |
| `TRACK_FAILED` | 503 | 追尾の途中でワーカーが落ちた、またはワーカーがエラーを返した（**2026-09-11新設**） |
| `LOCAL_ONLY` | 403 | `POST /utils/mp4-info`(§3.23)へ、このPC以外(ループバック〔`127.0.0.1`／`::1`〕以外)から要求が来た（**2026-09-24新設**）。サーバーを`--listen`でLANに開いていても断る |
| `MEDIA_NOT_FOUND` | 404 | `POST /utils/mp4-info`に渡したパスが存在しない、または通常のファイルでない（**2026-09-24新設**） |
| `MEDIA_UNREADABLE` | 422 | `POST /utils/mp4-info`に渡したファイルをffprobeが読めない、またはパスがネットワーク上の共有を指す形(UNCパス)である（**2026-09-24新設**。UNCパスはファイルに触れる前に断る） |
| `DYNAMIC_PROMPT_CYCLE` | 422 | Dynamic Prompts 展開中にワイルドカードの循環参照を検出した（**2026-12-06新設**。先祖スタックで検出しジョブ作成前に停止、`detail` に循環経路が入る） |
| `DYNAMIC_PROMPT_EMPTY` | 422 | Dynamic Prompts 展開（および `<lora:...>` 除去）の結果、必須プロンプト（`prompt` または `nag_enabled=true` 時の `negative_prompt`）が空（空白のみを含む）になった（**2026-12-06新設**。`detail` に空になった欄名が入る）。`prompt` の免除対象は **LTX 2.3／2.5 の Inpainting・Retake のみ**で、Outpainting・その他機能および **MiniMax H3 全機能（Inpainting・Retake 含む）は免除しない**（MiniMax H3 の多クリップ連結では、一部クリップのみ展開後に合成プロンプトが空になった場合も返す。2026-12-21） |

**追尾の5コードに入らない誤りは422である。** 本文の形そのものが誤っているとき（値の型が違う、必須の項目が無い、幅・高さ・枠の大きさが0以下、`search_factor`が受け付ける範囲の外）は、上の5つではなく通常の`VALIDATION_ERROR`(422)で返る。生成側の`FEATURE_UNSUPPORTED`は使わない。

## 3. 全エンドポイント仕様

ルーター登録: `api/router.py`。全て `/api/v1` プレフィックス配下。

### 3.1 `GET /status`(`api/status.py::get_status`)— 認証不要

サーバー・GPU・VRAM・キュー状態。

```json
{
  "server": "running", "version": "0.4.0",
  "host": "127.0.0.1", "port": 18620,
  "pipeline_loaded": false, "pipeline_type": null,
  "gpu": { "available": true, "name": "NVIDIA ...",
           "vram_total_mb": 16376, "vram_used_mb": 1234, "vram_free_mb": 15000 },
  "vram_optimization": { "low_vram_mode": true, "low_vram_profile": "16gb_safe",
           "fp8_transformer": true, "cpu_offload_text_encoder": true,
           "vae_tiling": true, "attention_tiling": false, "block_swap": false,
           "low_vram_disabled_required": false },
  "acceleration": { "attention_backends": ["sdpa", "sage"], "sage_available": true, "spark_h3_available": true },
  "tracking": { "available": false, "reason": "not installed" },
  "pi_h3": { "available": { "4steps": true, "2steps": true, "v15_4steps": false, "v15_2steps": false } },
  "queue": { "mode": "single_job_in_memory",
             "pending": 0, "running": 0, "completed": 0, "failed": 0 }
}
```

- `gpu`ブロックの形は `services/gpu_info.py::get_gpu_info`。GPU無し/torch無しなら `available:false`, `vram_*_mb:0`。
- **`tracking`ブロック(2026-09-11新設)**: 物体追尾(§3.20〜§3.22)が使える状態かどうかだけを答える。使えるときは`{"available": true}`の1キーで、使えないときだけ`reason`が付く。**`reason`の値は`"not installed"`(重みが置かれていない＝`install-UETrack.bat`が未実行)と`"worker failed"`(ワーカーを起動できなかった)の2つだけ**である。フロントエンドはこれを読んでToolboxタブの追尾区画を灰色にし、案内を出す。**`queue`とは独立のブロックである**——追尾はキューの枠を取らないので、生成の混雑状況とは関係しない。
  - **注意（既知・不具合ではない）**: 実機でも `gpu.available` は**常に`false`**になる。バックエンドは「アプリ用仮想環境（torch無し）＋エンジン用仮想環境（torch+CUDA）」の2プロセス構成で、`/status`を返すのは前者だから。実際のGPUはエンジン側のworkerプロセスが握っている。フロントはこの値をGPUの有無の判定に使わないこと。
- **`pi_h3`ブロック(2026-12-12新設。設計の正本はバックエンド[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 118 ④)**: MiniMax H3 の高速化 pi-H3(§5.1 の`pi_h3`)の選択ごとに、ファイルが導入されているかを答える。形は`{"available": {"4steps": bool, "2steps": bool, "v15_4steps": bool, "v15_2steps": bool}}`で、`tracking`と同じく最上位の塊に`available`を置く。ファイルがあり、大きさの下限(2,100,000,000 バイト)を満たせば`true`。判定は要求のたびに行い、読み込み中のベースモデルによらない(LTX を読み込んでいても答える。記述子・レジストリ・資産の鍵が無ければ`false`)。サーバーの mock も同じ判定を使う。**`acceleration`ブロックには入れない**(あちらは環境の能力だけを載せる場所で、ファイルの有無で決まる`vae_mode`も載せていない)。**`GET /models`にも入れない**——操作パネルは`/status`を 10 秒ごとに読み直すので、起動中に`install-MiniMaxH3-pi-H3.bat`で導入しても約 10 秒で画面に届く。
  - **フロントの作法**: `false`の版は、ドロップダウンの項目を灰色にして選べなくし、そういう版が 1 つでもあれば、ドロップダウンの下に 1 行の案内を出す(現行の`SettingsPanel`の「Fast VAE」)。保存済みの選択が`false`の版なら、`"off"`に戻して保存する(`AppShell`。理由はバックエンド[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 118 ⑥の更新)。どちらも`shell/accelerationSettings.ts`の`piH3ChoiceUnavailable`で判定する(唯一の読み手)。**値が無い(古いバックエンド・`/status`がまだ無い・鍵が無い)ときは選べ、保存済みの選択も戻さない**(`sage_available`と同じ三値の作法)。その状態で、入っていない版のまま生成すると 422 になる(ファイルが無いときは `MODEL_FILE_MISSING`、途中までの小さいファイルはヘッダーの照合の 422。§2)。`StatusResponse`側も`pi_h3?`の optional として扱う。
  - **送信のときの判定の正本はサーバーの 422 のまま**（ファイルが無いときは `MODEL_FILE_MISSING`、途中までの小さいファイルはヘッダーの照合の 422）で、この塊は案内のためのものである。大きさの下限に満たない途中までのファイルは、この塊では`false`になるが、保存済みの選択や MCP から送ると有無の検査は通り、ヘッダーの照合で止まる。
- `acceleration`ブロック（**2026-07-31追加**、`services/pipeline_manager.py::acceleration_status_block`）。生成の高速化（Acceleration）機能の能力公開。凍結対象ではない。
  - `attention_backends`: `attention_backend`（§5.1）が受け付ける値の一覧。**実装のある項目だけ**が並ぶ。**`vae_mode`はここには載らない**——このブロックはattentionの実装選択だけを公開するもので、可否フラグを持たない`vae_mode`（§5.1）は対象外だからである（枝刈り済みの重みが無いときはサーバー側がジョブ単位で降格する）。
  - `sage_available`: SageAttention（注意機構を速くする外部カーネル）がサーバー側で使えるか。判定経路はサーバーの状態で変わる——mockなら常に`false`、パイプライン未ロードならエンジン用仮想環境のファイル存在チェック、ロード済みならworkerプロセス自身の判定（こちらが権威。LTXはimportできるか、MiniMax H3はそれに加えて、読み込みのときにGPUで実際に1回動かせたか〔2026-12-23から〕）。どちらの経路かは同じ応答の`pipeline_loaded`で判別できる。
  - **フロントの作法**: `false`のときは`sage`を選べないようにしてよい（現行の`SettingsPanel`はそうしていて、保存済みの選択が`sage`でも`sdpa`を選択中に見せる。保存値は変えない）。ただし**値が取れない・不明（`undefined`）のときは`sage`を封じないこと**——実際に使えなくてもサーバーが`sdpa`へ降格して完走するため、封じると無駄に機能を奪うことになる。`StatusResponse`側も`acceleration?`のoptionalとして扱う（`StatusResponse`は`/status`の部分型である点に注意）。
  - `spark_h3_available`（**2026-11-26追加**。設計の正本はバックエンド[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 113・§6.11）: MiniMax H3 の疎な注意 Spark-H3（`spark_h3`。§5.1）を、この環境で使えるか。決め方は`sage_available`と同じ 4 段で、mock なら常に`false`、ワーカーが動いていなければ H3 の仮想環境に部品が入っているか、ワーカーがモデルを読み込んだあとはワーカー自身の検査の値。**フロントの作法も`sage_available`と同じ**: `false`のときだけ Settings の「Spark-H3」のボタンを押せなくし、ツールチップを出す。値が無い（古いバックエンド・`/status`がまだ無い）ときは押せる。使えない環境で`spark_h3: true`が届いても、サーバーは断らず Spark-H3 なしで生成し、記録に`spark_h3_used: "on->off"`を残す。生成ボタンの下の注意文（§5.1 の`spark_h3`の行）は、この値では変えない。
- **注意**: `pipeline_loaded` は「今ロード済みか」。real backendでは初回生成時に自動ロードされる(`config.yaml`の`model.auto_load_on_generate`、既定`true`)。
- フロントの起動シーケンスの起点はここ。疎通失敗＝「サーバー未起動」表示。

### 3.2 `GET /config`(`api/status.py::get_config`)— 認証不要

`config.py:AppConfig` 全体を `model_dump()` して返す。**フロントはここから制約値・プリセット・上限を動的に取得すべき（ハードコード禁止）**。特に:

- `generation_presets`(`config.yaml`のトップレベル同名キー): `smoke_test`/`minimal`/`small`/`standard_720p`/`FHD_1080p`/`WQHD_1440p` の6種。各 `width/height/crop_output/num_frames`。
- `generation_defaults`(`config.yaml`のトップレベル同名キー): UI初期値(配布ひな型`config.yaml.example`では width 1280, height 768, num_frames 345, frame_rate 24.0, steps 8, guidance 1.0, seed -1。`standard_720p`プリセットと揃える)。
- `limits`(`config.yaml`のトップレベル同名キー、`config.py::LimitsConfig`): `max_width 1920`, `max_height 1088`（いずれも`config.py`のPydantic既定値。同梱`config.yaml`/`config.yaml.example`は4096）, `max_num_frames 481`, `max_conditioning_images 10`（**サーバー側の読み取り専用の算出値**。`config.yaml`に書いても変わらないので、フロントはこの配信値をそのまま信じてよい）, `phase1_max_concurrent_jobs 1`, `spill_free_frames`(解像度別の快適上限フレーム数), `v2v_context_frames_default/min/max`(73/25/145), `retake_window_min_frames`(73)/`retake_window_max_frames`(169、2026-08-10追加)、`comfort_budgets`(快適上限マーカーのエンジン系統×重みの種別ごとの配信テーブル、2026-08-31追加・種別は2026-10-06。下記参照)、`chain_comfort_token_budget`(40000、2026-08-12追加。下記参照)、`single_comfort_token_budget`(44880、2026-08-18追加。下記参照)、`end_context_frames_default/min/max`(72/8/136、2026-08-16追加。§5.2参照)。**キーフレームの格子の2鍵（`conditioning_frame_idx_multiple`／`conditioning_keyframe_grid_offset`）は2026-10-19に削除された**——格子は系統ごとに違うので、§3.5 の`constraints.keyframes`で配られる。操作パネルはこの版から`constraints`だけを読むので、**古い操作パネルと新しいサーバー（またはその逆）を組み合わせない**（古い操作パネルは2鍵が無いと格子がNaNになる）。**上限169は既定の窓`stage2_window="standard"`時の値**——実際の上限は窓ごとに`chain_math.retake_max_window_px(v_tile)`＝8×潜在フレーム数−7で、サーバーはこの式で検証する(`high_resolution`なら145、`w61`なら481)。**2026-09-25からフロントはこの配信値を読まず、同じ式(`retakeMaxWindowPx`)だけで上限を決める**(以前は配信値との小さい方を取っていたため、広い窓でも169で頭打ちだった。バックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §116.2)。
- `upload`(`config.yaml`のトップレベル同名キー): 各種サイズ上限・許可拡張子。
- **`spill_free_frames`**(生成サイズの文字列 → 快適上限フレーム数の対応表)は「これを超えると2-4倍遅くなる(OOMせず)」の警告閾値。フロントで警告表示に使う。**`comfort_budgets`に一致する行が無いときのフォールバックがこれである**(下記)。**値そのものはここへ書かない**——実体は`config.yaml`の`limits.spill_free_frames`（`config.yaml`はgit追跡外なので、リポジトリで確認するときは配布元の`config.yaml.example`を見ること。`config.py`側の既定は空の辞書で、鍵が無ければ配信されない）、説明の正本はバックエンド[`COMFORT_LIMIT_TABLE.md`](../../../Docs/COMFORT_LIMIT_TABLE.md) §付記(2026-08-31に再測定)。フロントは`webui/src/modes/single/spillUtils.ts`の`resolveSpillFreeFrames`(面積が最も近い鍵への丸め込み)を通して読む。
- **`comfort_budgets`**(2026-08-31追加。2026-10-06から行が重みの種別を持つ)は「快適上限マーカーの線を、エンジン系統〔ベースモデルの世代〕と重みファイルの種別ごとに配信する表」。**表の正本はバックエンドのマニフェスト`scripts/manifests/10-ltx23.json`・`20-ltx25.json`の`comfort`で、`config.yaml`に書いても上書きされない**(値の根拠と経緯はバックエンド[`COMFORT_LIMIT_TABLE.md`](../../../Docs/COMFORT_LIMIT_TABLE.md) 第1節)。**一致する行があれば、`single_comfort_token_budget`／`chain_comfort_token_budget`ではなくこちらが正である。** **下の例に出てくる値は例示であり、正本は同 第1節である。**

  ```jsonc
  "comfort_budgets": {
    "ltx":   { "spatial_factor": 32, "temporal_factor": 8,
               "outpaint_budget": 42240,
               "rows": [
                 { "requires": { "weight_class": "4bit", "attention_backend": "sage", "block_swap_prefetch": true,
                                 "keep_resident": true, "fused_gguf_dequant_kernel": true, "vae_mode": "prune_vaed" },
                   "single_budget": 42840, "chain_budget": 42240 },
                 { "requires": { "weight_class": "8bit" }, "single_budget": 32640, "chain_budget": 32384 },
                 { "requires": { "weight_class": "q6k", "attention_backend": "sage", "block_swap_prefetch": true,
                                 "keep_resident": true, "fused_gguf_dequant_kernel": true, "vae_mode": "prune_vaed" },
                   "single_budget": 43200, "chain_budget": 40832 } ] },
    "ltx25": { "spatial_factor": 32, "temporal_factor": 8,
               "outpaint_budget": 46080,
               "rows": [
                 { "requires": { "weight_class": "4bit" }, "single_budget": 46920, "chain_budget": 46376, "alpha_gen_budget": 23460 },
                 { "requires": { "weight_class": "8bit" }, "single_budget": 38760, "chain_budget": 39424, "alpha_gen_budget": 19380 },
                 { "requires": { "weight_class": "q6k" },  "single_budget": 43344, "chain_budget": 43648, "alpha_gen_budget": 21672 } ] }
  }
  ```

  - **外側の鍵はエンジン系統のid**——`GET /models`の`base_models[].engine_family`(§3.5)と同じ語彙で、`"ltx"`＝LTX 2.3系、`"ltx25"`＝LTX 2.5系である。`"h3"`＝MiniMax H3 は、`rows`を持たず下の`single_rows_budget`（と2026-11-13からはその種類ごとの線`single_rows_budget_by_quant_class`）だけを持つプロファイルで配られる（2026-11-07から。正本はマニフェスト`scripts/manifests/40-minimaxh3.json`の`comfort`、値の根拠はバックエンド[`COMFORT_LIMIT_TABLE.md`](../../../Docs/COMFORT_LIMIT_TABLE.md) §1.1）。
  - **`requires`はサーバー語彙**（リクエストのフィールド名`attention_backend`・`block_swap_prefetch`・`keep_resident`・`fused_gguf_dequant_kernel`・`vae_mode`をそのまま使う）。フロントは実効の高速化設定を同じ語彙へ写してから照合する(`webui/src/shell/accelerationSettings.ts`の`effectiveAccelerationFields`。keep_residentはblock_swap_prefetchの実効状態で畳み込んだ後の値を使う)。
  - **`requires.weight_class`(2026-10-06追加)は重みファイルの種別**で、値は`"4bit"`(Q4_K系のGGUF・w4a8)／`"8bit"`(fp8・fp8_scaled・int8・int8_convrot。混在は8bit側)／`"q6k"`(Q6_KのGGUF)の3つ。**配信される行はすべてこの鍵を持つ**(種別の無い汎用行はサーバーの起動時エラー)。照合の材料は`GET /models`の`base_models[].transformer_weight_class`(§3.5)で、フロントは`webui/src/shell/useBaseModels.ts`の`activeWeightClass`(`null`・欠落は`""`＝不明)を`resolveComfortRow`の第5引数に渡す。**種別が分かれば材料に`weight_class`を足し、分からなければ足さない**ので、不明のあいだはどの行にも一致せず下の落ち先へ進む。**種別を知らない古いフロントも同じ理由で不一致→落ち先になる**(落ち先は以前と同じ値〔4bit既定構成の表`spill_free_frames`・40,000〕で、8bitの重みには高すぎるので安全側の保証ではない。バックエンド[`COMFORT_LIMIT_TABLE.md`](../../../Docs/COMFORT_LIMIT_TABLE.md) 第1.5節)。
  - **照合は行の上から順で、全ての鍵が一致した最初の行を採る。** `requires`が空の行はどんな設定でも一致する。**フロントが知らない鍵を要求する行は不一致**として扱う（安全側へ倒す）。
  - **一致する行が無いときは落ち先へ進む——単発(Create)は`spill_free_frames`、連結(Chained・Retakeの窓ラベル)は`chain_comfort_token_budget`。これは異常ではなく正常系である。** `ltx`の4bitとQ6_Kの行は**全onの条件つきで、既定構成に当たる行を意図的に持っていない**——LTX 2.3の既定構成は復元(デコード)段での退避のため線がトークン数に対して単調にならず、1本の線では表せないからである(理由の正本はバックエンド[`COMFORT_LIMIT_TABLE.md`](../../../Docs/COMFORT_LIMIT_TABLE.md) 第1節)。`ltx`の8bitの行は全on＝既定構成と実測済みなので条件が種別だけである。**この表に「種別だけの`ltx`の4bit／Q6_Kの行」を足してはならない。**
  - **`outpaint_budget`**(2026-09-05追加)は「画角拡張(Outpainting)の快適上限マーカーに使うトークン予算」。**プロファイル直下にあり、`rows`とは別のフィールドである**——`rows`が加速構成(`requires`)で選ぶ行の列なのに対し、こちらは**構成に依存しない固定線**なので行へ相乗りさせていない(裁定J1。理由の正本はバックエンド[`COMFORT_LIMIT_TABLE.md`](../../../Docs/COMFORT_LIMIT_TABLE.md) §9.2)。**`null`・欠落・0以下は「線が無い」の意味で、フロントは画角拡張の快適超過の警告を一切出さない**——較正と裁定の済んでいない系統に仮の数字を当てて「分かったふり」の表示をしないためである(オーナー裁定2026-09-05)。**読み方はひとつに固定する**: 必ず`webui/src/shell/outpaintBudget.ts`の`resolveOutpaintComfortBudget`を通して読むこと(戻り値は`number | null`)。**単発・連結の予算とは別軸なので、一方を他方で代用してはならない**(同 §9.4)。**値の正本は同 §9**である。
  - **`spatial_factor`／`temporal_factor`**は、トークン数の式`(幅÷spatial_factor) × (高さ÷spatial_factor) × 潜在フレーム数`と、そこからフレーム数を逆算する式`フレーム数 = temporal_factor × (潜在フレーム数の上限 − 1) + 1`に使う係数。将来のモデルで変わりうるので表に持たせてある。
  - **読み方はひとつに固定する**: 必ず`webui/src/shell/comfortTable.ts`の`resolveComfortRow`を通して読むこと。**この鍵を持たない古いサーバー向け(と、`GET /models`がまだ系統を返していない一瞬)には同ファイルの互換シムが働き**、従来どおり「5つの高速化トグルが全onのときだけ賢い線」という挙動になる(そのときの予算が下の2鍵である。互換シムは種別を見ない)。
  - **`alpha_gen_budget`**(2026-10-07追加・`int | null`・省略可)は、行ごとの**Alpha Gen(§5.5)の1段原寸モードの線**(トークン)。`ltx25`の3行だけが持ち(種別ごとの単発の線のちょうど半分)、`ltx`の行は持たない(`null`＝線なし)。**暫定値である**(オーナー裁定。較正はバックエンド台帳`PENDING_TASKS.md` §3-223、数値の正本はバックエンド[`COMFORT_LIMIT_TABLE.md`](../../../Docs/COMFORT_LIMIT_TABLE.md) §9.5)。**サーバーはこの値を読まない**(2026-10-14〜)——1段原寸モードは線を超えても縮めず原寸で生成する(遅くなるだけ。理由はバックエンド[`ALPHAGEN_DESIGN.md`](../../../Docs/ALPHAGEN_DESIGN.md) 第2部 §24)。Alpha Gen の画面のフレーム数スライダーの快適上限マーカー(軽量モードOFFのとき)はこの値から引く。**軽量モードでは、サーバーが同じ行の`single_budget`で作業寸法を決め**、キャンバスのトークン数がこの予算に収まるまで元の動画を縮めて生成し、元の寸法へ戻す(予算や縦横比によっては422になる。重みの種別が判らない、または一致する行が無いときは各行の値の最小を使う)。マーカー(軽量モードONのとき)もこの`single_budget`から引く。
  - **`single_rows_budget`**(2026-11-07追加・`int | null`・省略可)は、プロファイル直下の**Single と Chained の各クリップに当てる行数の線**(DiT〔ノイズ除去の本体〕に入る総行数 S の上限)。今は`h3`だけが値を持ち、`ltx`・`ltx25`は`null`。数え方の正本はバックエンド[`COMFORT_LIMIT_TABLE.md`](../../../Docs/COMFORT_LIMIT_TABLE.md) §1.1(式は §17.3・§18.2)、フロントの実装は`webui/src/shell/h3SequenceRows.ts`。フロントは必ず`webui/src/shell/comfortTable.ts`の`resolveSequenceRowsBudget`／`singleLegacySpillTable`を通して読む(`DEVLOG.md` §161)。(連結専用の鍵は無い。連結の較正で各クリップの境界が Single と同じ段にあったため。根拠はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §199、フロントの実装は`DEVLOG.md` §162)。**MiniMax H3の画角拡張(Outpainting)もこの線を使う**(2026-11-10。`outpaint_budget`はH3では`null`のまま。フロントは拡張後のキャンバスの総行数をこの線と比べる。Inpainting(2026-11-12)も同じ線を使う。根拠は画角拡張の実測〔バックエンド[`COMFORT_LIMIT_TABLE.md`](../../../Docs/COMFORT_LIMIT_TABLE.md) §1.1・§20〕。`DEVLOG.md` §168)。
  - **`single_rows_budget_by_quant_class`**(2026-11-13追加・`{種類名: 正の整数}`・省略可。バックエンド台帳`PENDING_TASKS_CLOSED.md` 1-286)は、`single_rows_budget`を**重みの形式の種類ごとに置き換える線**。鍵は§3.5の`transformer_quant_class`の値(`"int8"`／`"fp8"`／`"w4a8"`／`"bf16_blocks"`)で、今は`h3`が`w4a8`と`bf16_blocks`の鍵を持ち、`ltx`・`ltx25`は`{}`。`bf16_blocks`の値は実測の線(2026-12-16 から。2026-11-22 に置いたときは概算による値)。選択中の重みの種類が鍵にあればその値、鍵に無い種類・`null`・鍵の無い古いサーバーでは`single_rows_budget`が線になる(int8・fp8は既定の線に落ちる)。値と配信の形の正本はバックエンド[`COMFORT_LIMIT_TABLE.md`](../../../Docs/COMFORT_LIMIT_TABLE.md) §1.1(w4a8 の根拠は同 §21、`bf16_blocks`の根拠は同 §22)。フロントは`resolveSequenceRowsBudget(limits, engineFamily, quantClass)`の第3引数に`useBaseModels`の`activeQuantClass`を渡して読む(`DEVLOG.md` §172)。`singleLegacySpillTable`はこの鍵を見ない(系統の判別は`single_rows_budget`が null でないかのまま)。種類の値は不透明な鍵として辞書を引くだけである。
  - **サーバーはこの表で一切の判定をしない**(拒否も丸めもしない。例外は`POST /generate/alpha`の軽量モードで、`single_budget`を作業寸法を決めるのに使う)——助言専用の公開値である点は下の2鍵と同じ。
- **`chain_comfort_token_budget`**(既定`40000`、2026-08-12追加。**`comfort_budgets`を持たない古いサーバー向けの互換値**)は「stage-2(アップスケール工程)の1回分が快適に収まる注意トークン数の上限」。トークン数＝`(幅÷32) × (高さ÷32) × 潜在フレーム数`で、`chain_math.CHAIN_COMFORT_TOKEN_BUDGET`を単一の正本として写した値である。**サーバーはこの値で一切の判定をしない**(拒否も丸めもしない)——Chained画面が解像度スライダーに引く快適上限の目安線と、超過時の速度低下の注意書きにだけ使う、クライアントへの助言専用の公開値。VRAM容量の異なる機体では正しい値も変わるため配信化した(`config.yaml`を書き換えてサーバー再起動すれば線が動く)。**この鍵を持たない古いサーバーがあり得るので、フロントは必ず`webui/src/shell/tokenBudget.ts`の`resolveChainComfortBudget`を通して読むこと**——欠落・0・負・NaNのときは同ファイルのミラー定数へ落ちる。**`comfort_budgets`に一致する行があればそちらの`chain_budget`が優先されるが、一致する行が無いとき(LTX 2.3の4bit・Q6_Kの既定構成・種別が不明なとき・表に無い系統)はこの鍵が連結の落ち先として使われる。**【2026-10-06 訂正】本行は2026-08-31から「`comfort_budgets`が来ている場合はこの鍵は使われない」と書いていたが、実装(`useChainForm.ts`の`comfortRow?.chainBudget ?? resolveChainComfortBudget(...)`)は当初から「一致する行が無いときの落ち先」としてこの鍵を読んでいた。`webui/src/modes/single/defaultConfig.ts`(オフライン時のフォールバック設定)の転記元でもある。
- **`single_comfort_token_budget`**(既定`44880`、2026-08-18追加。**`comfort_budgets`を持たない古いサーバー向けの互換値**)は「単発`/generate`(Create画面)1発が快適に収まる注意トークン数の上限」。式は`chain_comfort_token_budget`と同じ(`(幅÷32) × (高さ÷32) × 潜在フレーム数`)だが、**この鍵が使われるのは`comfort_budgets`が来ていないとき(と`GET /models`がまだ系統を返していない一瞬)だけ**である。そのとき互換シムは従来どおり「WebUIの5つの高速化トグル(sage・block_swap_prefetch・keep_resident・fused_gguf_dequant_kernel・vae_mode=prune_vaed)が全てonのときだけこの値からフレーム数マーカーの位置を逆算し、1つでもoffなら`spill_free_frames`へ落ちる」という振る舞いをする（フォールバックは`spill_free_frames`であって`chain_comfort_token_budget`ではない）。**`chain_comfort_token_budget`(Chained・stage-2の1窓分)とは別鍵・別値**で、単発は stage-2 タイル分割なしで全体を1パスで精製するため、チェーンの仕上げ工程1窓分とはワークロードが異なる。**サーバーはこの値で一切の判定をしない**(拒否も丸めもしない)——助言専用の公開値である点は`chain_comfort_token_budget`と同じ。44,880は2026-08-18の4段階・21ジョブ実機検証(3解像度×縦横両向き)で較正された値で、正本はバックエンド[`COMFORT_LIMIT_TABLE.md`](../../../Docs/COMFORT_LIMIT_TABLE.md)。**フロントは必ず`webui/src/shell/comfortTable.ts`の`resolveSingleComfortBudget`を通して読むこと**——欠落・0・負・NaNのときは同ファイルのミラー定数へ落ちる。
- `server`(`AppConfig.server`): `api_key`(設定済みならBearer認証に使う鍵。未設定は`null`)を含む。フロントは`webui/src/api/types.ts`の`AppConfig.server?.api_key`として型宣言しており、値そのものは表示せず**設定の有無だけ**をSettingsPanelのAPIキーバッジ(N13)判定に使う。
- `model`(`AppConfig.model`): `ic_loras`(canny/pose/depth/upscaler/deblur等のコントロールLoRA一覧。キー＝LoRA名)を含む。フロントは`webui/src/api/types.ts`の`AppConfig.model?.ic_loras`として型宣言しており、Create/Chain画面のコントロールLoRA選択ドロップダウン(N2)の選択肢生成に使う。
- `dynamic_prompts`(`AppConfig.dynamic_prompts`): `wildcards_dir`(Dynamic Prompts 用ワイルドカード置き場のパス。既定 `"./wildcards"`、プロジェクトルート相対。2026-12-06追加)。

### 3.3 `POST /pipeline/load`(`api/pipeline.py::load_pipeline`)— 認証あり

明示的モデルロード。**ボディ省略可**。

- ボディ無し/空: 現在の選択(既定は全default)をロード。応答 `{"pipeline_loaded":bool, "pipeline_type":str, "state":str}`。
- ボディ `{"models": {"transformer":"名前", "text_encoder":"名前", ...}}`: モデルスワップ(worker再構築、数分かかる)。カテゴリは `transformer`/`text_encoder`/`video_vae`/`audio`。`"default"`は既定に戻す意味。
- ボディに`base_model`(`GET /models`の`base_models[].id`)を入れると、ベースモデルを切り替える。名指ししないカテゴリは、切り替え先で最後に読み込みに成功した選択(サーバーの`state.json`)から始まる(2026-12-19から。それまでは全カテゴリ`"default"`)。覚えていた名前が使えないカテゴリは`"default"`で読み込み(応答の`models`に実際に読み込んだ名前が載る)、覚えていた組の読み込みが`503 PIPELINE_LOAD_FAILED`になるとその組は消える。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.9 (b)。操作パネルのヘッダーの切り替え(`shell/useBaseModels.ts`)は、重みを名指しせず`base_model`だけを送る。
- 応答の`models`欄(`webui/src/api/types.ts`の`PipelineLoadResponse.models?: Record<ModelCategory, string>`): リクエストが**非空の`models`ブロックか`base_model`を含んだ場合のみ**応答に含まれ、確定した各カテゴリのactive選択をエコーする。ボディ省略/空でロードした場合(上記の1つ目のケース)はこの欄自体が応答に無い。
- ジョブ実行中は `409 JOB_BUSY`。ロード失敗は `503 PIPELINE_LOAD_FAILED`(フォールバック無し)。
- 選んだファイルが事前検査に通らないときは `422 MODEL_INCOMPATIBLE`(ファイルが無いときは`422 MODEL_FILE_MISSING`)。`detail`にサーバーが書いた利用者向けの理由が入る(MiniMax H3 では「MiniMax H3 の重みファイルとして使えません」で始まる日本語の文。例はバックエンド仕様書 §6.8)。**Settings のモデル読み込み欄(`shell/ModelsPanel.tsx`)は、422 のときだけ`detail`をそのまま表示し、それ以外の失敗は従来の定型文を出す**(2026-11-12。ヘッダーのベースモデル欄`useBaseModels.ts`と同じ条件。`DEVLOG.md` §171)。
- **ロードは遅い**ので httpx タイムアウトは600秒推奨(`gradio_ui/api_client.py`の`ApiClient.load_pipeline`／`ApiClient.load_pipeline_models`)。

### 3.4 `POST /pipeline/unload`(`api/pipeline.py::unload_pipeline`)— 認証あり

workerを停止しVRAM解放。ジョブ実行中は `409 JOB_BUSY`、読み込み中は `409 PIPELINE_LOADING`(2026-10-03追加)。応答 `{"pipeline_loaded":false, "state":"unloaded"}`。

### 3.5 `GET /models`(`api/models_registry.py::list_models`)— 認証不要

カテゴリ別モデル一覧。

```json
{ "categories": {
    "transformer": { "default": "default", "active": "default",
       "entries": [ {"name":"default","path":"models/...","is_default":true,"exists":true,"source":"config"}, ... ] },
    "text_encoder": {...}, "video_vae": {...}, "audio": {...} } }
```

呼ぶたびディスク再スキャン。`transformer`の`entries`には、GGUF と量子化 safetensors（fp8／int8／w4a8。受け入れ規則の正本はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §121.3）が同じ形の行で並ぶ。**`entries`の行に重みの種別を示す項目は無い**——種別は下の`base_models[].transformer_weight_class`が**選択中の1本についてだけ**名乗る(2026-10-06、バックエンド台帳[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-216)。上の`categories`ブロックは**現在アクティブなベースモデル**のもので、形も並びも従来のまま(`services/model_registry.py`の`CATEGORIES`)。マルチエンジン土台(§3-97 P3a)で**加算**された層が次の2つである。

```jsonc
{
  "categories": { ... },            // 上のとおり（選択中のベースモデルの分）。ここだけを読む古い利用者もそのまま動く
  "active_base_model": "LTX23",
  "base_models": [
    { "id": "LTX23", "display_name": "LTX 2.3", "engine_family": "ltx",
      "transformer_weight_class": "8bit", "transformer_role": null, "transformer_quant_class": null,
      "active": true, "installed": true, "present": true, "missing_categories": [],
      "unsupported_features": ["keep_resident_embeddings", "alpha_gen", ...],   // 抜粋
      "constraints": { "num_frames": {"step": 8, "offset": 1, "min": 9, "max": 481},
                       "dimension_multiple": 64, "frame_rate": {"min": 1, "max": 60}, "sampling": null,
                       "keyframes": {"step": 8, "offset": 1}, "prompt_token_limit": 1024 },
      "category_order": ["transformer", "text_encoder", "video_vae", "audio"],
      "categories": { ... } }
  ]
}
```

- **`base_models[].categories`**: そのベースモデル自身のカテゴリ一覧(形は上の`categories`と同じ)。有効でないベースモデルの`active`は、最後に読み込みに成功した選択(一覧にある名前だけ。2026-12-19から)。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.9(c)。
- **`category_order`(2026-08-20追加)**: そのベースモデルのカテゴリを**画面に並べる順**。正本は記述子`scripts/manifests/<base>.json`の`categories`のキー順で、既定は交換頻度順(動画モデル→テキストエンコーダ→動画VAE→音声モデル)である。
  - **配列で渡しているのは意図的である。** `categories`オブジェクトのキー順も同じ並びで送っているが、**JSONオブジェクトのキー順は転送を越えて保たれるとは限らない**——AviUtl2プラグイン経由のWebUIでは、サーバーが記述子順で送った応答が受け側でアルファベット順(`audio`/`text_encoder`/`transformer`/`video_vae`)になっていた実例がある(2026-08-20)。配列の要素順にはその曖昧さが無いので、**表示順はこの配列を読むこと**。キー順に依存してはならない。
- **`transformer_weight_class`(`"4bit"`｜`"8bit"`｜`"q6k"`｜`null`、2026-10-06追加)**: そのベースモデルが**選択中の動画モデル(transformer)ファイルの重みの種別**。サーバーがファイルのヘッダ(GGUFのテンソル型の多数派・safetensorsの量子化方式の層数)を読んで判定する。分類は4bit＝Q4_K系のGGUF・w4a8／8bit＝fp8・fp8_scaled・int8・int8_convrot(混在は8bit側)／q6k＝Q6_KのGGUFで、Q8_0・F16・bf16・読めないファイルは`null`。**値が入るのは有効な(`active: true`の)ベースモデルだけ**で、他は`null`(`state.json`の記憶と食い違う値を見せないため)。**LTX以外の系統(MiniMax H3)は、有効でも`null`**(快適上限の表を持たないため判定しない。int8 ConvRot・fp8・w4a8のどの重みでも8bit・4bitとは名乗らない。H3 の形式は下の`transformer_quant_class`が名乗る)。§3.2の`comfort_budgets`の行の`requires.weight_class`と照合する材料である。**読み方**: `webui/src/shell/useBaseModels.ts`の`activeWeightClass`を通す(`null`・欠落は`""`＝不明)。**Settingsの動画モデルを差し替えても基本モデルの切り替えを通らないので、フロントは自分が出した`POST /pipeline/load`が終わるたびに(`JobsContext.pipelineLoading`の立ち下がり)この一覧を取り直す**(`AppShell.tsx`)。他のクライアント(MCP・Gradio)が読み込んだときは次の取り直しまで古い——系統(`engine_family`)と同じ既存の限界である。**古いサーバーは欄を返さない**(→不明)。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.9(c)。
- **`transformer_role`(`"fl2va"`｜`"ref2va"`｜`null`、2026-10-28追加・バックエンド台帳`PENDING_TASKS_CLOSED.md` 3-258)**: 選択中の動画モデル(transformer)ファイルが、記述子の既知の配布物(`known_weights`)のどれかを名乗る。いまはMiniMax H3だけで、FL2VA(先頭・末尾のフレームを指定する生成の重み)かRef2VA(参照素材からの生成の重み)か。サーバーがファイル全体のSHA-256で判定する(ファイル名は見ない。Hybridなど一致しないファイルは`null`)。**計算は読込の成功時だけ**で、この応答は保存値を返すだけである。値が入るのは有効なベースモデルだけで、LTX 2.3／2.5・有効でないベースモデル・まだ計算していないファイルは`null`。**操作パネルは`"fl2va"`のときReference の参照を送らず、この値で生成ボタンの下の注意文(①FL2VA で Enable が on／②Ref2VA で Enable が off)を出し分ける**(`webui/src/modes/single/referenceRules.ts`の`buildReferenceBody`・`referenceNotices`)。読込のたびに一覧を取り直すので、別の入口(Gradio・MCP)で transformer を替えたときは、AviUtl2を起動し直すか、操作パネルで読み込みをするまで古い値が残る(`transformer_weight_class`と同じ)。形の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.9(c)、仕組みは[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) §3.2。
- **`transformer_quant_class`(`"int8"`｜`"fp8"`｜`"w4a8"`｜`"bf16_blocks"`｜`null`、2026-11-13追加・`"bf16_blocks"`は2026-11-22追加・バックエンド台帳`PENDING_TASKS_CLOSED.md` 1-286・1-292)**: 選択中の MiniMax H3 の動画モデル(transformer)ファイルの重みの形式の種類。最初に、本体ブロックの大きな線形層(qkv・out_proj・fc1・fc2)に量子化の印が無いものが1つでもあれば`"bf16_blocks"`(一部のブロックを BF16 のまま残したファイルと、量子化の層が無い DiT。adaln_proj と token_refiner は数えない)、そうでなく w4a8 の層が1層でもあれば`"w4a8"`(w4a8 と int8 の層の混在も)、そうでなく fp8 の層があれば`"fp8"`、それ以外は`"int8"`。サーバーがヘッダを読むのは**読込の成功時と起動時(前回の選択の復元)だけ**で、この応答は持っている値を返すだけである。解放しても消えない。値が入るのは有効なベースモデルだけで、LTX 2.3／2.5・有効でないベースモデル・ファイルが無い・ヘッダが読めないときは`null`。§3.2の`comfort_budgets`の`single_rows_budget_by_quant_class`の鍵と照合する材料である。**読み方**: `webui/src/shell/useBaseModels.ts`の`activeQuantClass`を通す(`null`・欠落は`null`＝既定の線)。読込のたびに一覧を取り直すので、別の入口(MCP・Gradio・生成時の自動読込)で重みが替わったときは次の取り直しまで古い値が残る(`transformer_role`と同じ)。**古いサーバーは欄を返さない**(→既定の線)。形の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.9(c)、設計は[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 102・裁定 106。
- **`constraints`(2026-10-18追加)**: そのベースモデルの系統の数値の規約(フレーム数の格子・縦横の倍数・フレームレート・ステップ数とshift・キーフレームを置ける格子`keyframes {step, offset}`〔2026-10-19追加。LTXは`{8, 1}`＝0と8n+1、MiniMax H3は`{1, 0}`＝任意のフレーム。鍵が無い古いサーバーではLTXの値とみなす〕)。形と意味の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2b (e)。連結の重なりを画素のフレームで数えるベースモデルだけ`chain`(MiniMax H3だけ。LTXは鍵ごと無い)を持ち、操作パネルはこの有無だけでChainedをH3の形に切り替える(2026-10-29、台帳§1-106。[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2b (h))。`chain`の中の`overlap_pixel_frames {min, max, step, default}`はクリップ間の重なり、`source_video {context_frames: {min, max, step, default}}`は入力動画から引き継ぐフレーム数の範囲で(2026-12-23、台帳3-269・4-44。送り方は§5.2)、操作パネルはこの2つから、`min`〜`max`を`step`ごとに並べたラジオボタンを作る。2つの鍵が無い古いサーバーでは、どちらも`chain.overlap_frames`(22)の1つの値だけとみなし、ラジオボタンを出さない。`chain.overlap_frames`はRetakeののりしろの値でもある。`chain`の中の`source_audio {strength: {min, max, step, default}}`(2026-11-09、台帳§1-120。MiniMax H3だけ)は、各クリップの`source_audio`(§5.2の`ChainClip`)を受けるしるしで、操作パネルはこの有無だけでChainedの長い音声のカードを「各クリップに割り当て」の形で開き、範囲と既定をそのStrengthのスライダーに使う(`unsupported_features`の`a2v`では決めない。`DEVLOG.md` §166)。`chain`の中の`latent_anchor`(2026-12-10、台帳1-308。MiniMax H3だけ)は、連結の`latent_anchor`(§5.2の**LatentAnchorSpec**)を受けるしるしで、操作パネルはこの有無だけでChainedのアコーディオン「Latent anchor」を出し、範囲・既定・規則をその項目に使う(`unsupported_features`では決めない。形と読み方は§5.2。`DEVLOG.md` §194)。撮り直しの真ん中の音声のStrengthを受けるベースモデルだけ`retake {audio_strength}`(範囲・刻み・既定。MiniMax H3だけ。LTXは鍵ごと無い)を持ち、操作パネルはこの有無だけでRetake画面をH3の形に切り替える(2026-11-08、台帳§1-123。§5.2の`RetakeSpec`)。画角拡張の元の音声のStrengthとなじませ幅を系統の既定つきで受けるベースモデルだけ`outpaint {audio_strength, blend_dilation_stage1}`(どちらも範囲・刻み・既定。MiniMax H3だけ。LTXは鍵ごと無い)を持ち、操作パネルはこの有無だけでOutpainting画面をH3の形に切り替える(2026-11-10、台帳§1-125。§5.1の`outpaint`の行。`DEVLOG.md` §168)。Inpaintingの元の音声のStrengthとなじませ段数を系統の既定つきで受けるベースモデルだけ`inpaint {audio_strength, blend_dilation_stage1}`(どちらも範囲・刻み・既定。MiniMax H3だけ。LTXは鍵ごと無い)を持つ。**`constraints.inpaint`があること自体が、Inpainting画面をH3の形で開く合図である**(Outpaintingと同じ規約。2026-11-12、台帳§1-124。§5.1の`inpaint`の行。`DEVLOG.md` §169)。操作パネルは`shell/generationConstraints.ts`で読む。上の例はLTXの値(`sampling`は`null`＝スライダーを出さない)。
  - **`prompt_token_limit`(`int | null`、2026-10-24追加・台帳§1-111)**: テキストエンコーダーが読むプロンプトの長さの上限(トークン数)。LTX 2.3／2.5は開始トークン込みで`1024`、MiniMax H3は確かめていないので`null`。**サーバーはこの値で要求を検査しない**(超えた分はテキストエンコーダーが黙って切り捨てる)。操作パネルはトークンカウンター(§3.24)を`n / 上限 tokens`で出し、超えたら赤くする。`null`(上限を確かめていない)なら数だけを出す。鍵の無い古いサーバーは計数の窓口も持たないので、カウンター自体が出ない。他の`constraints`の鍵と違い、Create以外の画面(Chainedのクリップ・ネガティブプロンプト欄を含む)も読む。
  - **`source_audio`(`{strength: {min, max, step, default}}`、2026-10-25追加・台帳§1-103)**: 単発の`POST /generate`で`source_audio`(§5.1)を受ける系統だけが持つ鍵。いまはMiniMax H3だけで、LTX 2.3／2.5と古いサーバーには鍵ごと無い。**操作パネルはこの鍵の有無で、A2Vカードの送り先を`/generate`(鍵あり)か`/generate/chain`(鍵なし)に切り替え、鍵があるときだけStrengthのスライダーを出す**(範囲と既定はこの値。エンジン名では決めない)。**2026-11-09から、バッチA2Vもこの鍵があれば開き、各行を`/generate`の`source_audio`で送る**(`unsupported_features`に`a2v`があっても開く。台帳§1-126。`DEVLOG.md` §167)。形の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2b (e)
  - **`reference`(`{max_images, max_videos, max_audios, max_total, video_total_sec, audio_total_sec, clip_min_sec}`、2026-10-27追加・バックエンド台帳`PENDING_TASKS_CLOSED.md` 3-258)**: Ref2VA(参照した画像・動画・音声から映像を作る機能)の入力の上限。画像・動画・音声の各本数の上限と合計本数の上限(整数)、動画と音声それぞれの合計秒数の上限と、推奨の最短秒数`clip_min_sec`(小数。下回っても拒否せず警告のみ)である。MiniMax H3だけが、読み込んだ重みに関係なく常に持つ。LTX 2.3／2.5と古いサーバーには鍵ごと無い。**2026-10-28から、サーバーは`references`(§5.1)の本数と種類ごとの`slot`の範囲をこの値で検査する**(違反は422 `VALIDATION_ERROR`)。秒数(`video_total_sec`・`audio_total_sec`・`clip_min_sec`)は画面の目安で、検査しない。形の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2b (e)。
- `installed`(全カテゴリの既定ファイルが実在) / `present`(1つ以上実在＝一部導入) / `missing_categories`(不足カテゴリ名)。「未導入」と「一部導入」を利用者に区別して見せるための2フィールドである。**未導入のものを選んだときは導入バッチを名指しして案内し、切替を中止して元の選択へ戻す**——文面の規約（バッチ名は`install-<記述子のid>.bat`。組み立ては`webui/src/shell/useBaseModels.ts`の`baseModelInstaller()`）と、その理由は[`MULTI_ENGINE_DESIGN.md`](../../../Docs/MULTI_ENGINE_DESIGN.md) §6.2 が正本。案内には「AviUtl2を起動し直してから」を必ず含める（理由も同 §6.2）。
  - **`pi_h3`(`{"4steps": {num_inference_steps, shift_video, shift_audio}, "2steps": {…}, "v15_4steps": {…}, "v15_2steps": {…}}`、2026-11-23追加。v1.5 の 2 つは 2026-12-12追加)**: MiniMax H3 の高速化 pi-H3(§5.1 の`pi_h3`)の選択ごとに、それで動くステップ数と shift。値は`4steps`・`v15_4steps`が 4・12・3、`2steps`・`v15_2steps`が 2・12・3。MiniMax H3 だけが持ち、LTX 2.3／2.5 と古いサーバーには鍵ごと無い。**4 つとも、ファイルが導入されているかに関わらず載る**(導入の有無は`GET /status`の`pi_h3.available`。§3.1)。**操作パネルはこの値をスライダーの固定の表示に使い、自前の数値を持たない**(正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2b (i))。
- **`unsupported_features`(string[]、§3-98 P5で追加)**: そのベースモデルのエンジンが**扱えない機能の名前**。断られる、または効かない操作を先回りで灰色にするか隠すために読む(強制するのは常にサーバー側の422 `FEATURE_UNSUPPORTED`。ただしMiniMax H3の`fused_gguf_dequant_kernel`だけは、受理されて無視される項目である。2026-10-21)。各系統の内訳はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.10 と §6.2b (f)(MiniMax H3)。**2026-10-29から、MiniMax H3の一覧から`chain`が消え、`v2v`・`end_source`・`a2v`・`chain_start_image`(新設。クリップ0の冒頭画像)が加わる(`reference_video`は既存)**(操作パネルは`chain_start_image`で各クリップの「キーフレーム制御」とバッチ i2v-long を閉じる)。**2026-11-02から、MiniMax H3の一覧から`v2v`・`chain_start_image`が消えた**(H3の連結がV2Vとクリップ0の冒頭画像を受けるようになったため。バックエンド台帳`PENDING_TASKS_CLOSED.md` 1-121。今はどの系統もこの2つを公開しないが、操作パネルの`featureScope.ts`の行はサーバーの機能名の語彙として残す)。**2026-11-08から、MiniMax H3の一覧から`retake`も消えた**(H3の連結が撮り直しを受けるようになったため。バックエンド台帳`PENDING_TASKS_CLOSED.md` 1-123。Editタブは開き、生きるのはRetakeのサブタブだけ。`outpaint`・`inpaint`・`alpha_gen`は残る)。**2026-11-10から、MiniMax H3の一覧から`outpaint`も消えた**(H3が単発の画角拡張を受けるようになったため。バックエンド台帳`PENDING_TASKS_CLOSED.md` 1-125。Editタブで生きるのはRetakeとOutpaintingのサブタブ。`inpaint`・`alpha_gen`は残る)。**2026-11-12から、MiniMax H3の一覧から`inpaint`も消えた**(H3が単発のInpaintingを受けるようになったため。バックエンド台帳`PENDING_TASKS_CLOSED.md` 1-124。Editタブで生きるのはRetake・Outpainting・Inpaintingのサブタブで、閉じているのは`alpha_gen`のAlpha Genだけ)。**LTX 2.5 の内訳は 2026-09-15 の日中だけ`inpaint`を含む3件だった**——`inpaint`は2026-09-14のInpainting(LTX 2.3専用の第1弾)で加わり、2026-09-15にLTX 2.5側の駆動部ができて**同じ日のうちに外れた**(バックエンド台帳`Docs/PENDING_TASKS_CLOSED.md` §3-150、実測は同`Docs/VERIFICATION_LOG.md` §107)。**この配列の歴史で「入ってから出ていった」名前は`inpaint`だけである。** **画面ではEditタブの「Inpainting」サブタブの灰色が一度かかり、同じ日のうちに解けた**——`featureScope.ts`の`inpaint`の行は残してある(翻訳表であって今日の制限の一覧ではないため)。**LTX 2.3 は 2026-09-03 まで空配列だった**——同日に加わった`keep_resident_embeddings`(埋め込み処理器のジョブ間常駐)は**LTX 2.5にしか無い部品**を名指しするので、**非対応を宣言するのはLTX 2.3の側**になった。**この配列に名前が「増えた」のはこれが初めてである**(ここまでの動きはすべてLTX 2.5側の減少だった)。**ただしこれで画面のグレーアウトは1つも変わらない**——`keep_resident_embeddings`は下の3つの表のどこにも現れない語で、Settingsのこの行は灰色ではなく**行ごと非表示**にする作法(`prune_vaed`と同じ。下の§5.1「高速化フィールドの送信規約」)で扱う。**この配列が動いてもグレーアウトが変わらない項目がある**という区別の、3例目である。**`chain` / `v2v` / `a2v` は 2026-08-23 に、`loras` / `reference_video` は 2026-08-24 に、`keep_resident` と `sage_attention` は 2026-08-25 に、`retake` と `end_source` は 2026-08-26 に、`outpaint` は 2026-08-29 にこの配列から外れた**——LTX 2.5 でもクリップ連結・V2V継続・A2V(SingleタブのA2V・長尺A2V・バッチA2Vを含む)・スタイルLoRA・IC-LoRA(参照動画による制御。長尺を含む)・モデル骨格の常駐(`keep_resident`。既定 off のオプトイン)・SageAttention(`attention_backend`)・撮り直し(`retake`)・素材（末尾）(`end_source`)・画角拡張(`outpaint`)が動くようになったためで、宣言を残すと**動くタブやパネルを灰色にしてしまう**。**2026-08-26 に `retake` と `end_source` が、2026-08-29 に `outpaint` が外れたことで、モード名はこの配列から1つも無くなった**——いま LTX 2.5 の一覧に残る名前は、すべて単発生成の拒否表(`REJECT_TABLE`)から自動的に作られるもので、**どれもモードではなくエンジンが持っていない機能である**。**`nag` は 2026-08-30 に外れた**(非CFGネガティブプロンプトの開通)——**ただしこれで画面のグレーアウトは1つも変わらない。`nag` は下の3つの表のどこにも現れない語**で、NAG のトグルは `unsupported_features` を見ずに描かれていた(押せば422が返る、という関係だった)。**この配列が減ってもグレーアウトが変わらない項目がある**という区別の、2例目である。**フロントエンド側では、`retake` が外れると Edit タブの「撮り直し」サブタブ(とタイムラインの右クリックからそこへ入る導線)の灰色が解け、`end_source` が外れると Chained タブの「素材（末尾）」カードの灰色が解け、`outpaint` が外れると Edit タブの「画角拡張」サブタブの灰色が解ける。** **Edit タブはサブタブ単位で灰色にする**——タブ全体が灰色になるのは4つのサブタブ(撮り直し・画角拡張・Inpainting・Alpha Gen)が全部閉じたときだけである(`featureScope.ts`の`CONTAINER_TARGETS`)。**MiniMax H3 がその例だった**(2026-11-08より前は`retake`・`outpaint`・`inpaint`・`alpha_gen`を全部公開していたので、Edit タブは丸ごと灰色だった。2026-11-12からの H3 は`alpha_gen`だけを公開し、Retake・Outpainting・Inpainting のサブタブが生きる)。LTX 2.3 では Alpha Gen のサブタブだけが閉じ、LTX 2.5 ではどれも閉じない(`editSubTabsDisabledFor`。`chainPanelsDisabledFor`と同型の純関数で、サーバーの機能名`outpaint`とサブタブ名`outpainting`の読み替えもここだけで行う)。**フィールドそのものを返さないバックエンドは「制限なし」として扱うこと**(省略＝全部だめ、ではない)。**ただし、設定画面の Attention の選択が LTX 2.5 でも押せるようになったのは、この配列から `sage_attention` が外れたからではない**——設定画面(`SettingsPanel`)は`unsupported_features`をそもそも読んでおらず、Attentionの可否は`GET /status`の`acceleration.sage_available`だけで決まる。押せるようになったのは、**2026-08-25にバックエンドがその真理値表からLTX 2.5の例外(恒久的に`false`を返す上書き)を削除した**ためである(バックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §77.4)。**この配列が減ってもグレーアウトが変わらない項目がある**という区別に注意すること。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.10(b)。**2026-11-26から、LTX 2.3／2.5 の一覧に`spark_h3`が加わる**(MiniMax H3 の疎な注意 Spark-H3。LTX は`spark_h3: true`を422で断る)。操作パネルはこの名前で Settings の「Off / Spark-H3」の行とスライダー 2 本を隠し、保存値`sparkH3`を`false`へ書き戻す(2 つのスライダーの値は残す)。設計の正本はバックエンド[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 113・§6.11。**2026-11-28から、LTX 2.3／2.5 の一覧に`te_combined_read`が加わる**(MiniMax H3 のテキストエンコーダーのまとめ読み。LTX は`te_combined_read: true`を422で断る)。操作パネルはこの名前で Settings の「テキストエンコーダーのまとめ読み」の行と、ON のときの説明をまとめて隠し、保存値`teCombinedRead`を`false`へ書き戻す。設計の正本はバックエンド[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 115・§6.12。

### 3.6 `GET /loras`(`api/loras.py::list_loras`)— 認証不要

```json
{ "loras": [ {"name":"Pixar_Toon", "kind":"style", "has_thumbnail":true, "exists":true, "source":"scan",
              "preprocess":null, "reference_downscale_factor":null,
              "supported":true, "unsupported_reason":null}, ... ],
  "lora_dir": "models/LTX23/StyleLoRA" }
```

- 行の形は `services/lora_registry.py::LoraEntryInfo.as_dict`。**パスは漏らさない**(nameのみ)。
- **登録(`ic_loras`)のうち、ファイルがあるものだけが載る**(2026-12-26)。`exists`は常に`true`。ファイルの無い登録の名前を`loras`に入れて生成を頼むと、404 `LORA_NOT_FOUND`(無いファイルのパス付き)になる。`GET /config`の`model.ic_loras`には、ファイルが無くても残る。
- `kind`: `"style"`(画風・キャラ、参照動画不要) / `"control"`(制御、参照動画必須)。フロントでタブ分けに使う。
- `preprocess`(str \| null、**2026-08-11追加**): 制御系アダプタの前処理種別(`"canny"`/`"pose"`/`"depth"`等)。styleアダプタや前処理不要の参照系(`deblur`等)は`null`。フロントは**このフィールドの値が`"depth"`かどうか**でチェーン(2クリップ以上)を選ぶ操作を先回りブロックする(`LORA_DEPTH_CHAIN_UNSUPPORTED`、§2)。
- `reference_downscale_factor`(int \| null、**2026-08-11追加**): 参照動画の内部ダウンスケール倍率(`2`または`1`)。union-control系は`2`、`deblur`等のタイル化エンコード経路は`1`。
- **一覧は選択中のベースモデルの系統ごとに切り替わる**(2026-10-24・台帳§1-104)。LTX 2.3／2.5は呼ぶたび `config.model.lora_dir`(既定 `./models/LTX23/StyleLoRA`)と `ic_loras` の登録を再スキャンする。MiniMax H3はベースモデルの記述子の `lora_dir`(`models/MiniMaxH3/LoRA`)だけを再スキャンし、IC-LoRAは出さない。系統とディレクトリの対応はサーバーが持つ(正本はバックエンド[`MULTI_ENGINE_DESIGN.md`](../../../Docs/MULTI_ENGINE_DESIGN.md)の「LoRAの置き場」)。**フロントは系統を知らずに一覧を使う**ので、ベースモデルを切り替えたら取り直すこと(操作パネルの`useLoras`は、どの画面のものもベースモデルの切り替えで再取得する。Inventoryの「🔁リロード」も、画面にある一覧を全部再取得する)。
- **`supported`(bool)・`unsupported_reason`(str \| null)(2026-10-24追加)**: その系統のローダーが読める書式か。`false`のとき`unsupported_reason`に理由が入る。Inventoryのカードは「非対応」のバッジ(`title`に理由)を出す。
- **`lora_dir`(str、応答の最上位、2026-10-24追加)**: 選択中の系統の置き場(例 `models/MiniMaxH3/LoRA`)。Inventoryの空表示の案内文に使う。
- **エンジンのローダーが読めない書式のファイルも、この一覧には出る**(2026-09-02)。一覧は書式で絞り込まない。**LTX 2.3／2.5**では書式の判定を生成時のLoRA名前解決で行い、そこで422 `LORA_FORMAT_UNSUPPORTED`(§2のエラーコード表)になる。**MiniMax H3は422にしない**(2026-10-24)——非対応のファイルも選べて、生成できる(効果が出ない可能性がある)。操作パネルは生成ボタンの下に黄色い注意文を出す(送信は止めない。LTXでも同じ条件で同じ文言が出て、送信時に422のエラーカードが並ぶ)。一覧から消えるのは、そのファイルを置き場から取り除いたときだけ。

### 3.7 `POST /loras/reload`(`api/loras.py::reload_loras`)— 認証不要

明示再スキャン。応答 `{"total":N, "styles":n, "controls":m}`。Inventoryの「🔁リロード」用。数えるのは§3.6の一覧に載るものだけ。**件数だけを返す**(`supported`・`lora_dir`は含まない。2026-10-24にGET側へ足した項目を取るには、続けて§3.6を呼び直す)。スキャンの対象は§3.6と同じく選択中の系統の置き場。

### 3.8 `GET /loras/{name}/thumbnail`(`api/loras.py::get_lora_thumbnail`)— 認証不要

`<stem>.png` サムネイルを `image/png` で返す。無ければ `404 LORA_THUMBNAIL_NOT_FOUND`。**WebView2 の `<img src>` から直接叩ける**(絶対URL: `http://host:port/api/v1/loras/{name}/thumbnail`。CORS対象外のリソース取得なのでプロキシ不要)。

### 3.9 `POST /upload/image`(`api/uploads.py::upload_image`)— 認証あり

**multipart/form-data**、フィールド名 `file`。I2Vキーフレーム画像用。

- 応答 `UploadImageResponse`(`api/models.py::UploadImageResponse`): `{image_id, original_filename, stored_path, width, height, content_type}`。
- 返った `image_id` を `/generate` の `conditioning_images[].image_id` に渡す。
- 制約: `config.yaml`の`upload.max_image_size_mb`(20MB)／`upload.allowed_image_extensions`(`.png/.jpg/.jpeg/.webp`)／`upload.normalize_to_png`(既定でPNG正規化)。

### 3.10 `POST /upload/video`(`api/uploads.py::upload_video`)— 認証あり

multipart `file`。制御LoRAの参照動画 / V2V継続元 / 素材（末尾）。

- 応答 `UploadVideoResponse`(`api/models.py::UploadVideoResponse`): `{video_id, original_filename, stored_path, content_type, size_bytes, trimmed, frame_count, fps}`(`trimmed`は**2026-07-30追加**、`frame_count`/`fps`は**2026-08-16追加**。いずれも下記)。
- `video_id` を `/generate` の `reference_video_id`、`/generate/chain` の `source_video.video_id`、または同 `end_source.video_id` に渡す。
- 制約: max 200MB、`.mp4/.mov/.webm/.mkv`(`config.yaml`の`upload.max_video_size_mb`／`upload.allowed_video_extensions`)。再エンコードせず保存(下記のトリム引数を指定した場合を除く)。タイムアウト300秒推奨。

**任意のクエリ引数 `trim_start_sec` / `trim_duration_sec`(2026-07-30追加、V2Vリボン範囲トリム。台帳[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-59＝2026-08-01にクローズ済み。起票時は`PENDING_TASKS.md` §1-6)**

タイムライン上のリボンが元動画ファイルの一部しか占めていないとき、その範囲だけを切り出してアップロードするための引数。**クエリ文字列**で渡す(ボディではない)。**V2V継続元と IC-LoRA参照動画(`reference_video_id`)の両方が同じ引数を使う**(2026-08-01、フロントエンドが同じ判定関数`decideSourceTrim`を両経路へ適用するようになった。バックエンドは両者を区別しない)。

| 引数 | 型 | 既定 | 制約 |
|---|---|---|---|
| `trim_start_sec` | float \| null | `null` | **なし**(`Query(None)`に`ge=`/`le=`を付けていない) |
| `trim_duration_sec` | float \| null | `null` | 同上 |

- 意味: 保存する動画を `[trim_start_sec, trim_start_sec + trim_duration_sec)` の区間だけに切り詰める。切り出しは`services/video_io.py::cut_range_mp4`が担い、**ソースの実測fpsのままフレーム単位**で切る(リサンプルしない)。音声があれば同じ窓へ揃える。末尾を超える要求はエラーにせず残りだけを書く(クランプ)。
- **両方が揃って有限・`start >= 0`・`duration > 0` のときだけ**トリムが走る。それ以外(片方だけ指定・NaN/inf・負の開始・0以下の尺)は**黙って素通しし、従来どおり全体を保存する**。
- **設計判断: 不正値でも422にしない。** 制約を付けて422を返す設計にすると、それまで成功していたアップロードが失敗に変わる(クライアントが古い・値の導出にバグがある、のどちらでも起こり得る)。加えて`Docs/PENDING_TASKS.md` §3-32の「製品UIから422を起こす操作手段が無い」状態を壊してしまう。よって**このエンドポイントに新しい4xx/5xx経路は一切増えていない**。ffmpegが無い・コンテナが解析できない等の切り出し失敗も同様で、無傷の元アップロードを`trimmed: false`で返す。
- 応答 `trimmed`(bool): **2引数が指定され、かつ切り出しが実際に成功したときだけ`true`**。トリムを要求したのに`false`が返ったら「ID自体は使えるが指す中身は元動画全体」という意味なので、フロントエンド側はここでGenerateを止める(Chain=V2Vは`useChainForm`の`sourceTrimFailed`、Create=IC-LoRA参照動画は`useGenerationForm`の`referenceTrimFailed`〔2026-08-01追加〕。誤った区間から生成するより止めるほうが安全という判断)。
- **mkv/webm入力＋トリム時は保存が`input.mp4`へ正規化される**: 切り出し結果はmp4(libx264+AAC)なので、成功時は`uploads/videos/{video_id}/input.mp4`へ置き換わり、元の`input.mkv`は削除される(`path_for`が`glob("input.*")`で一意に解決できるよう`input.*`を常に1本に保つ設計)。したがって`content_type`は`video/mp4`、`size_bytes`は切り出し後の実サイズ、`stored_path`は`.../input.mp4`になる。トリムしなかった場合は従来どおり元の拡張子のまま保存される。
- **未指定時は従来リクエストとバイト単位で同一**: 2引数を送らなければ`cut_range_mp4`は呼ばれず、受信バイト列がそのまま保存される。ブリッジ側も`query`を省略するとURLが完全に不変になる(契約v10、[`BRIDGE_CONTRACT.md`](BRIDGE_CONTRACT.md) §4.5)。この等価性はバックエンドの`tests/test_upload_video_trim.py`とWebUIの`useSourceUpload.test.ts`の両方で機械的に固定してある。
- 検証記録: [`Nz-Videomni/Docs/VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §42。凍結契約表との関係は`Nz-Videomni/Videomni_Backend_Specification.md` §6.1の補足(本エンドポイントは凍結表に未掲載のADDITIVEエンドポイント)。

**任意のクエリ引数 `max_frames`(2026-08-11追加、長尺IC-LoRAの参照動画アップロード用。台帳[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-78)**

チェーンの総尺上限(`MAX_CHAIN_TOTAL_PIXEL_FRAMES = 11544`、§5.2)を超える参照動画をアップロードしようとした場合に、先頭をその値へ切り詰めるための引数。**int \| null、既定`null`**。実測フレーム数が指定値以下なら**一切変換しない**(再エンコードしないため画質は劣化しない)。超過したときだけ先頭を切り出す。`trim_start_sec`/`trim_duration_sec`と同様クエリ文字列で渡し、応答の`trimmed`は実際に切り詰めが発生したときだけ`true`になる。フロントエンドは右クリック#19(長尺IC-LoRA、[`RIGHTCLICK_REDESIGN_SPEC.md`](RIGHTCLICK_REDESIGN_SPEC.md) §3-4)経由のアップロードで`11544`を渡す。

**素材（末尾）のアップロードでは`max_frames=685`を渡す**(2026-08-16)。読み取るのは素材の先頭`context_frames+1`フレームだけなので、それ以上を`uploads/`へ残す理由がない——685は素材のフレームレートが生成側より高くても余裕がある値として選んだもので、窓内モード(§5.2)で実際に読むのは先頭9フレームだけになった今も**値は据え置いている**（下げても得るものが無く、フレームレートの高い素材を新たに弾く副作用だけが出るため）。**トリム(`trim_start_sec`/`trim_duration_sec`)と併用するときは`max_frames`が無視される既存仕様**があるため、フロントエンド側でトリムの秒数も`685/生成fps`でクランプしている。

**応答の `frame_count` / `fps`(2026-08-16追加。素材（末尾）が最低長9フレームを満たすかの判定に使う。台帳[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-82)**

| フィールド | 型 | 意味 |
|---|---|---|
| `frame_count` | int \| null | 保存された動画の実フレーム数 |
| `fps` | float \| null | 同じくフレームレート |

- **経路別の充填規則**: 無トリム・`max_frames`無し＝**両方`null`**（ffprobeの回数を増やさないため）／`max_frames`指定・未切り詰め＝`frame_count`は既存の実測値、`fps`は`probe_fps()`を1回だけ追加／切り詰め、または`max_frames`付きのトリムが成功＝`cut_range_mp4`の情報を流用（`max_frames`無しのトリムのみは両方`null`）／トリム失敗＝両方`null`。**通常のアップロード経路の挙動と所要時間は変わっていない。**
- クライアントはこの2値で**素材が最低長9フレーム（＝錨8＋因果VAEのプライマ1）を満たすか**を判定する（生成フレームレートへ保守側で換算）。窓内モード（§5.2）では錨が8フレーム固定なので、v2にあった「実測長から帯の長さを導出する」計算は無くなった。`null`のときは既知の尺（秒）からの推定へ、それも無ければ長さ不明として生成をブロックする——**黙って422を食わせないための段**である。

### 3.11 `POST /upload/audio`(`api/uploads.py::upload_audio`)— 認証あり

multipart `file`。A2V音声用。

- 応答 `UploadAudioResponse`(`api/models.py::UploadAudioResponse`): `{audio_id, original_filename, stored_path, content_type, size_bytes}`。
- `audio_id` を `/generate/chain` の `source_audio.audio_id` に渡す（MiniMax H3 は `/generate` の `source_audio.audio_id` にも。§5.1）。
- 制約: max 200MB、`.wav/.mp3/.m4a/.aac/.flac/.ogg`と動画の容器`.mp4/.mov/.webm/.mkv`（動画の容器は音声トラックだけを使う。音声トラックの無い動画は生成の事前検査で422 `SOURCE_AUDIO_TOO_SHORT`、音声トラックはあるが全サンプルが0の無音のものは422 `SOURCE_AUDIO_SILENT`。参照としての検査は §2・§5.1）(`config.yaml`の`upload.max_audio_size_mb`／`upload.allowed_audio_extensions`)。

### 3.12 `POST /generate`(`api/generate.py::generate`)— 認証あり — 中核

単一クリップ生成(T2V / I2V。MiniMax H3では単発のA2Vも)。**非同期**。ボディ = GenerateRequest(§5参照)。

- 成功: **HTTP 202** + `{job_id, status:"queued", created_at}`(`api/models.py::GenerateResponse`)。
- 事前検証(同期): conditioning画像の存在(`IMAGE_NOT_FOUND`)、参照動画の存在と解像度(128の倍数でないと`REFERENCE_RESOLUTION_INVALID`)、LoRA名解決とkind判定(`LORA_REQUIRES_REFERENCE`/`REFERENCE_REQUIRES_CONTROL_LORA`/`LORA_PREPROCESS_CONFLICT`)。
- Dynamic Prompts 展開(同期・全ベースモデル共通・2026-12-06追加): `dynamic_prompts_enabled=true` のとき、エンジン機能スコープ検査の後・系統数値検査および LoRA 解決の前に同期で `prompt`・`negative_prompt` を展開する（ワイルドカード `wildcards/` はリクエスト時にオンデマンド走査）。展開後に `prompt` から `<lora:...>` を抽出して `loras` へマージし、`negative_prompt` 内の `<lora:...>` は適用せず除去のみ行う。循環参照時はジョブ作成前に `422 DYNAMIC_PROMPT_CYCLE`、必須プロンプトが空になった場合は `422 DYNAMIC_PROMPT_EMPTY` を返す（`prompt` の免除対象は **LTX 2.3／2.5 の Inpainting のみ**で、Outpainting・その他機能および **MiniMax H3 全機能は免除しない**。2026-12-21）。`dynamic_prompts_write_template=true`（既定）のとき、展開前テンプレートと `prompt_seed` 等を `metadata.json`（および `embed_mp4_metadata=true` 時の mp4 `comment` タグ）の `dynamic_prompts` ブロックへ併記する。
- 単発のA2V(`source_audio`。MiniMax H3だけ。2026-10-25)の事前検証(同期・ジョブ作成前): LTX 2.3／2.5では`422 FEATURE_UNSUPPORTED`(機能名`source_audio`。文言はH3専用の案内)、音声の存在(`SOURCE_AUDIO_NOT_FOUND`)、音声の長さ(映像の`num_frames / frame_rate`秒に足りない・読める音声の流れが無いと`SOURCE_AUDIO_TOO_SHORT`)。音声トラックが無音(全サンプルが0)なら、長さの検査より前に`SOURCE_AUDIO_SILENT`(2026-11-01)。順序と文言の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2 の「単発の A2V の補足」。
- 参照素材(`references`。MiniMax H3だけ。2026-10-28)の事前検証(同期・ジョブ作成前): LTX 2.3／2.5では`422 FEATURE_UNSUPPORTED`(機能名`references`。文言は「参照素材（Ref2VA）は MiniMax H3 専用です。」)、本数と`slot`の範囲(`constraints.reference`。違反は`422 VALIDATION_ERROR`)、各`id`の存在(種類ごとのアップロードの置き場に無ければ`404 REFERENCE_NOT_FOUND`)。秒数は検査しない。順序と文言の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2 の「参照素材（`references`）の補足」。
- 実行中に別の生成を投げると `409 JOB_BUSY`(`api/generate.py::generate`の実行中ジョブガード)。
- 読み込み中は `409 PIPELINE_LOADING`(ジョブ作成前・単一ジョブガードより先に判定。2026-08-31追加)。

### 3.13 `POST /generate/chain`(`api/generate_chain.py::generate_chain`)— 認証あり

複数クリップ連結 / V2V継続 / A2V。ボディ = GenerateChainRequest(§5.2)。

- 成功: **202** + `{job_id, status, created_at, num_clips}`(`api/models.py::GenerateChainResponse`)。
- 事前検証: 全クリップの画像の存在、source_video/source_audioの404 + プリフライト(短すぎ→422。source_audioの音声トラックが無音〔全サンプルが0〕なら長さより前に422 `SOURCE_AUDIO_SILENT`、2026-11-01)。
- Dynamic Prompts 展開(同期・全ベースモデル共通・2026-12-06追加): `dynamic_prompts_enabled=true` のとき、エンジン機能スコープ検査の後・系統数値検査および LoRA 解決の前に同期展開する。共通 `prompt` はチェーン全体で 1 回展開（Stage-2 整合を維持）して `<lora:...>` を抽出・`loras` へマージし、各クリップの個別プロンプト（`clips[i].prompt`）はクリップ別に、`negative_prompt` はチェーン全体で独立展開したうえで `<lora:...>` を適用せず除去のみ行う（`dynamic_prompts_enabled=false` 時も個別・ネガティブ内の `<lora:...>` は除去のみ）。循環参照時は `422 DYNAMIC_PROMPT_CYCLE`、実効プロンプトが空または `nag_enabled=true` でネガティブが空になった場合は `422 DYNAMIC_PROMPT_EMPTY` を返す（`prompt` の免除対象は **LTX 2.3／2.5 の Retake のみ**。**MiniMax H3 は Retake も免除せず、多クリップ連結で一部クリップのみ展開後に合成プロンプトが空になった場合も `422 DYNAMIC_PROMPT_EMPTY` を返す**。2026-12-21）。`dynamic_prompts_write_template=true`（既定）のとき `metadata.json` の `dynamic_prompts` ブロックへ共通・各クリップ（`clip_prompt_templates`）・ネガティブの展開前テンプレートを併記する。
- 参照素材(`clips[i].references`。MiniMax H3だけ。2026-10-31)の事前検証(同期・ジョブ作成前): LTX 2.3／2.5では、いずれかのクリップに`references`があれば`422 FEATURE_UNSUPPORTED`(機能名`references`。文言は単発と同じ)、本数と`slot`の範囲は`constraints.reference`をクリップごとに適用(違反は`422 VALIDATION_ERROR`で`msg`に`clips[i]: `が付く)、各`id`の存在(全クリップ分。無ければ`404 REFERENCE_NOT_FOUND`で`message`は`clips[<i>].references[<j>].id not found: <id> (<kind> slot <slot>)`)。共通の参照は無い。順序と文言の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2b (h)。
- クリップごとのA2V(`clips[i].source_audio`。MiniMax H3だけ。2026-11-09・台帳§1-120)の事前検証(同期・ジョブ作成前): LTX 2.3／2.5では`422 FEATURE_UNSUPPORTED`(機能名`source_audio`)、H3では全クリップの音声の存在(`404 SOURCE_AUDIO_NOT_FOUND`)の後に、音声ごとに1回だけ流れ・無音・長さを測る(`422 SOURCE_AUDIO_TOO_SHORT`／`SOURCE_AUDIO_SILENT`。`detail`の頭に`clips[i].source_audio: `)。長さはクリップごとに開始位置から数える。順序・文言・長さの式の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2b (h)の「クリップごとのA2V」。
- 読み込み中は `409 PIPELINE_LOADING`(ジョブ作成前・`/generate`と同じ判定。2026-08-31追加)。

### 3.14 `GET /jobs`(`api/jobs.py::list_jobs`)— 認証不要

全ジョブ一覧 = `list[JobResponse]`(§6)。in-memory・再起動で消える。

### 3.15 `GET /jobs/{job_id}`(`api/jobs.py::get_job`)— 認証不要 — 進捗ポーリング用

1件の JobResponse(§6)。**フロントはこれを1秒間隔でポーリング**。不明IDは `404 JOB_NOT_FOUND`。

### 3.16 `GET /jobs/{job_id}/video`(`api/jobs.py::get_job_video`)— 認証不要

完成mp4をバイナリ(`video/mp4`, `filename={job_id}.mp4`)で返す。

- 未完了なら `409 VIDEO_NOT_READY`、出力欠落なら `404`。
- **これがフロントの主要な成果物取得口**。WebView2 なら `<video src>` に直接与えても、fetchでBlob化しても良い。

### 3.17 `POST /jobs/{job_id}/join`(`api/jobs.py::join_job`)— 認証あり

V2V結合(元動画+続きを1本化、音声クロスフェード付き)。**同期(200)・GPU不要・ffmpegのみ**。ボディ = JoinRequest(任意、`{}`可):

- `{audio_smoothing: bool(既定true), handle_crossfade_ms: int(既定300, 0-2000)}`(`api/models.py::JoinRequest`)。
- **`source_tail_seconds: float(既定5.0, 0=全長連結)`(2026-07-21・Join復活で追加)**: 元動画をフル尺で連結せず、末尾この秒数だけを切り出して続き動画とつなぐ「末尾トリム方式」。元動画がこの尺以下ならそのまま全長連結。長尺動画で再エンコード時間が元動画長に依存する問題を頭打ちにするための手当て。トリムはprobe後・normalize前にソース実測fpsで行い(リサンプル無し)、結果はatomic renameで`joined.mp4`へ差し替える。
- 応答 `{job_id, joined_path, join_mode, source_normalized, ...}`(`api/models.py::JoinResponse`)。**2026-07-21で応答に`trimmed_source_seconds: float`(実際に切り落とした元動画の秒数。フロントの🎞挿入位置計算に使う)と`source_fps: float|null`(元動画の実測fps)を追加**。
- V2Vジョブでないと `422 JOB_NOT_JOINABLE`、失敗 `503 JOIN_FAILED`。タイムアウト120秒推奨。
- **注**: `handle_crossfade_ms`は音声(`acrossfade`)にのみ効き、映像は常にハードカット。フロントUIのラベルも「音声クロスフェード」と表記する。
- **`joined.mp4`の`comment`タグ(2026-09-24〜)**: 元ジョブの生成条件(`metadata.json`と同じJSON)が入る。書き込むかどうかは元ジョブの`embed_mp4_metadata`に従い、書き込まないときも元動画のタグは引き継がない。規則の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.6、読み出しは§3.23。

### 3.18 `GET /jobs/{job_id}/joined`(`api/jobs.py::get_job_joined`)— 認証不要

結合済みmp4を返す。join前は `404 JOINED_NOT_READY`。

### Alpha Gen の出口の5本(`/jobs/{job_id}/alpha/*`、`api/jobs.py`)について — 2026-10-15新設

完了したAlpha Genのジョブ(§5.5)から、元動画の窓(音声つき)とマットを合成して成果物を作る。**押したときに作り、同じ閾値(と色)なら使い回す**。Joinと同じく**同期(200)・GPU不要・ffmpegのみ**で、単一ジョブガードから独立している。タイムアウトはJoinと同じ120秒を推奨。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.3c、決定事項はバックエンド[`ALPHAGEN_DESIGN.md`](../../../Docs/ALPHAGEN_DESIGN.md) §10。

- **閾値**(2つのPOSTの共通部分。`api/models.py::AlphaThresholds`): `transparent_threshold: int(既定7, 0-255)`・`opaque_threshold: int(既定248, 0-255)`。透過の閾値≦不透過の閾値でなければ`422 VALIDATION_ERROR`。マットへ「透過の閾値以下を0・不透過の閾値以上を255・間は直線」を当ててから合成する(等しければ白黒の二値化、0／255は無変換)。`matte.mkv`は書き換えない。
- **応答**(2つのPOSTで共通。`api/models.py::AlphaOutputResponse`): `{job_id, kind:"rgba"|"chroma", color:str|null, transparent_threshold, opaque_threshold, path, reused:bool}`。`reused:true`は作らずに既存のものを返したとき。
- **エラー**(ffmpegの前にすべて判定): ジョブが無い`404 JOB_NOT_FOUND`／未完了`409 VIDEO_NOT_READY`／Alpha Genのジョブでない`422 JOB_NOT_ALPHA`／窓かマットが無い`404 JOB_NOT_FOUND`／合成や置き換えの失敗`503 ALPHA_OUTPUT_FAILED`。

### 3.18a `POST /jobs/{job_id}/alpha/rgba`(`api/jobs.py::make_alpha_rgba`)— 認証あり

透過つきの動画`rgba.mov`(ProRes 4444・アルファ16bit・窓の音声をPCMで)と、市松模様の背景に重ねたプレビュー`alpha_preview.mp4`(H.264・幅640・音声はAAC)を、ffmpegの1回で作る。ボディ = 閾値(任意、`{}`可＝既定の閾値)。同じ閾値で作った2本が残っていれば`reused:true`で返す。

### 3.18b `POST /jobs/{job_id}/alpha/chroma`(`api/jobs.py::make_alpha_chroma`)— 認証あり

背景を指定の色で塗りつぶした動画`chroma_<色>.mp4`(H.264・元の寸法・音声はAAC)を作る。ボディ = 閾値＋**`color`(必須)**。`color`は8色の名前(white・red・yellow・green・aqua・blue・magenta・black)のどれかで、それ以外は`422 VALIDATION_ERROR`。名前と色の値の表はバックエンド[`ALPHAGEN_DESIGN.md`](../../../Docs/ALPHAGEN_DESIGN.md) §10.2が正本(画面側は名前だけを持つ)。**塗りつぶし動画は色ごとに1本**残り、同じ色・同じ閾値なら`reused:true`。`comment`タグに元ジョブの生成条件と`alpha_output`(色・閾値)が入る(元ジョブの`embed_mp4_metadata`に従う)。

### 3.18c `GET /jobs/{job_id}/alpha/rgba`(`api/jobs.py::get_alpha_rgba`)— 認証不要

`rgba.mov`をバイナリ(`video/quicktime`、`filename={job_id}_rgba.mov`)で返す。作る前は`404 ALPHA_OUTPUT_NOT_READY`。

### 3.18d `GET /jobs/{job_id}/alpha/preview`(`api/jobs.py::get_alpha_preview`)— 認証不要

`alpha_preview.mp4`をバイナリ(`video/mp4`、`filename={job_id}_alpha_preview.mp4`)で返す。作る前は`404 ALPHA_OUTPUT_NOT_READY`。カードの`<video>`に与えるときは、作り直した同じURLをブラウザが古いまま出さないよう、閾値をクエリに付けるとよい。

### 3.18e `GET /jobs/{job_id}/alpha/chroma/{color}`(`api/jobs.py::get_alpha_chroma`)— 認証不要

`chroma_<color>.mp4`をバイナリ(`video/mp4`、`filename={job_id}_chroma_{color}.mp4`)で返す。その色をまだ作っていなければ`404 ALPHA_OUTPUT_NOT_READY`、`color`が8色の名前でなければ`422`。

### 3.19 `DELETE /jobs/{job_id}`(`api/jobs.py::delete_job`)— 認証あり

- 実行中: **best-effortキャンセル**(`cancel_requested=true`)。応答 `{job_id, cancel_requested:true, status}`。**推論を安全に中断できないため、完了後に`cancelled`へ遷移**(即停止ではない)。UIは「キャンセル要求済み」の表示が必要。
- 完了/終了済み: レコード削除+出力ディレクトリ削除。応答 `{job_id, deleted:true}`。

### 物体追尾の3本(`/utils/track/*`、`api/tracking.py`)について — 2026-09-11新設

**名前空間が生成と分かれている。** 追尾はジョブを作らず、キューの枠を取らず、GPUも使わず、サーバーに保存物を1つも残さない。したがって`/jobs`系のポーリング(§4)も、`outputs/`も関与しない。呼び出すのはAviUtl2プラグインのネイティブ側だけで、操作パネル(webui)はこの3本を直接叩かない——プラグインが`timeline.trackObject`(ブリッジ契約v12、[`BRIDGE_CONTRACT.md`](BRIDGE_CONTRACT.md) §4.23)の中で往復する。**契約の正本はバックエンド[`OBJECT_TRACKING_DESIGN.md`](../../../Docs/OBJECT_TRACKING_DESIGN.md) §4**で、本節はその写しではなく、フロントエンドから見た要点である。

### 3.20 `POST /utils/track/sessions`(`api/tracking.py::open_track_session`)— 認証あり

追尾のセッションを1本開く。**同時に開けるのは1本だけで、2本目は409 `TRACK_BUSY`**。

- リクエスト(JSON): `{ "width": int, "height": int, "box": {"x": float, "y": float, "w": float, "h": float}, "search_factor": float|null }`
  - `width`/`height`は**プラグインが実際に描画した1枚目の実寸**。以後のフレームはすべてこの寸法として扱う。
  - `box`は追尾の種になる矩形(左上原点・画素)。`w`/`h`は0より大きいこと。
  - **`search_factor`は省略できる**。省略すると追跡AIのランタイムが持つ既定値になる。**サーバーが受け付ける上限は8.0**で、これを超える値は422。操作パネルが出すスライダーの範囲(2.0〜6.0)はこの内側にあり、8.0はUIの範囲ではなく外枠である。
- 応答: **201** で `{ "session_id": str, "width": int, "height": int, "frame_bytes": int }`。`frame_bytes`は1枚あたりのバイト数(幅×高さ×4)で、§3.21の検査はこの1つの数字と突き合わせる。
- エラー: `409 TRACK_BUSY`(既に1本開いている) / `503 TRACK_UNAVAILABLE`(未導入・ワーカーが起動できない) / `422`(本文の形の誤り)。
- **冷えたサーバーでは時間がかかる。** 最初のセッションを開く要求がワーカーの起動とモデル読み込みを引き起こすので、クライアント側のタイムアウトは余裕を持たせること。

### 3.21 `POST /utils/track/sessions/{session_id}/frame?frame=<int>`(`api/tracking.py::push_track_frame`)— 認証あり

フレームを1枚送って、枠を1つ受け取る。**1枚目も2枚目以降も同じエンドポイント**で、未初期化のセッションへ来た最初のフレームが初期化を兼ねる(応答の形は同じ)。

- 本文: **生のRGBAバイト列**(`Content-Type: application/octet-stream`)。JSONでもmultipartでもない。
- クエリ`frame`(必須・整数): AviUtl2のフレーム番号。**サーバーは中身を解釈せず、応答にそのまま載せ返すだけ**である(プラグインが応答と描画フレームを対応づけるためのもの)。
- 応答: **200** で `{ "frame": int, "box": {"x","y","w","h"}, "score": float }`。
- **「見失った」という状態はAPIに無い。** サーバーは`score`を生のまま返し、しきい値との比較・平滑化・中間点の間引きはすべてプラグイン側が行う。だから設定項目が増えてもこの契約は動かない。
- エラー: `400 TRACK_FRAME_INVALID`(バイト長が`frame_bytes`と合わない。**1枚あたりの上限を超える`Content-Length`は本文を読み込む前にここで断る**) / `404 TRACK_SESSION_NOT_FOUND` / `503 TRACK_FAILED`(ワーカーが落ちた・エラーを返した)。

### 3.22 `DELETE /utils/track/sessions/{session_id}`(`api/tracking.py::close_track_session`)— 認証あり

セッションを閉じる。本文は無し。応答は**200**で `{ "closed": true }`。

- **正常終了でも中止でも失敗でも、プラグインは必ずこれを送る。**
- **同じセッションを2度閉じると404 `TRACK_SESSION_NOT_FOUND`**。2度目を穏やかに200で返すと、呼び出し側の取り違えを隠してしまうため。
- **ワーカーのプロセスはセッションをまたいで常駐する**(モデルの読み込みは最初の1回だけ)。閉じて消えるのは対象ごとの追跡状態だけである。
- 放置されたセッションには期限があり、期限を過ぎたものは次に開く要求が来たときにその場で閉じられる(期限はソースコード上の定数で、設定項目ではない)。

### 3.23 `POST /utils/mp4-info`(`api/media_info.py::mp4_info`)— 認証あり

動画ファイルのコンテナの`comment`タグを読み出す(2026-09-24新設)。このアプリが生成した`output.mp4`／`joined.mp4`なら、`metadata.json`と同じJSON文字列が返る(書き込みの規則は§5.1の`embed_mp4_metadata`、契約の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2・§6.6)。読み取りはffprobeに任せ、サーバーは中身を解釈しない。ジョブは作らない。

- リクエスト(JSON): `{ "path": "<サーバーを動かしているPC上の絶対パス>" }`
- 応答: **200** で `{ "comment": str | null }`。タグが無ければ`null`。
- **このPCからの要求だけに答える。** ループバック(`127.0.0.1`／`::1`)以外からの要求は`403 LOCAL_ONLY`。本文にサーバー側のパスを書かせる入口なので、`--listen`でLANへ開いていても外からファイルを探らせない。
- **ネットワーク上の共有を指すパス(UNCパス。`\\server\share\…`・`//server/share/…`・`\\?\UNC\…`など、区切り記号が混ざった書き方も含む)は、ファイルに触れる前に`422 MEDIA_UNREADABLE`で断る。** 判定はパスを解釈した結果のドライブ部分が`\\`で始まるかどうかで行うため、副作用として長いパス用の書き方(`\\?\C:\…`)とデバイスパス(`\\.\…`)も断られる。**ネットワークドライブを割り当てたドライブ文字(`Z:\…`など)は断らない**(文字列からは区別できない。既知の制約)。
- エラー: `404 MEDIA_NOT_FOUND`(存在しない・通常のファイルでない) / `422 MEDIA_UNREADABLE`(ffprobeが読めない・UNCパス) / `403 LOCAL_ONLY` / `422 VALIDATION_ERROR`(本文の形の誤り)。
- **ローカル運用向けの機能である。** プラグインの接続先を別のPCにしている場合、手元でドロップしたパスは接続先のPCには存在しないので読めない。
- 操作パネルでは「Toolbox」タブの「mp4 info」サブタブがこの入口を使う。読み取ったJSONは、表示のほか、SingleとChainedの画面への流し込みにも使う（[DEVLOG.md](DEVLOG.md) §207）。

### 3.24 `POST /utils/prompt-tokens`(`api/prompt_tokens.py::prompt_tokens`)— 認証あり

有効なベースモデルのトークナイザーで、プロンプトのトークン数を数える(2026-10-24新設・台帳§1-111)。ジョブは作らず、生成の受け付けにも影響しない。契約の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.1 の補足。

- リクエスト(JSON): `{ "prompt": str, "negative_prompt"?: str, "clips"?: [str, ...] }`。`prompt`は送られたとおりに数える(`<lora:>`のタグは送る側が除く)。`clips`の各要素はクリップ自身のプロンプトで、サーバーが連結の合成規則(§5.2 の`prompt`の行。「共通＋半角スペース1つ＋個別」)で共通と結んでから数える。
- 応答: **常に 200** で `{ "prompt": int | null, "negative_prompt": int | null, "clips": [int, ...] | null }`。送らなかった項目は`null`。**数えられないとき(トークナイザーが無い・アプリの仮想環境に`tokenizers`が無いなど)は3つとも`null`**で、画面はカウンターを出さない。本文の形が違うときだけ`422 VALIDATION_ERROR`。
- 数える相手は有効なベースモデル(LTX 2.5では選択中のテキストエンコーダーも)。LTX 2.3／2.5は開始トークン込みで数えるので、空の欄も`1`になる。MiniMax H3は空が`0`で、I2Vの画像のトークンは数えない。比べる上限は§3.5 の`constraints.prompt_token_limit`。
- 操作パネルの使い方(`shell/usePromptTokenCounts.ts`): 入力が止まってから250ms後に送り、最新の要求の応答だけを採る。共通プロンプト欄(`<lora:>`を除いた後)とネガティブプロンプト欄はシェルが1往復で、Chainedのクリップ群はChainedタブを表示している間だけ別の1往復で数える。ベースモデルの切り替えと読み込みの完了で数え直す。Gradio・MCPは使わない。

## 4. ジョブフロー(非同期・ポーリング)

既存Gradio UIの実装(`gradio_ui/api_client.py`の`ApiClient`、`gradio_ui/handlers.py`の`make_generate_handler`→`_poll_job_until_done`)が参考シーケンス。

**T2Vの基本フロー**:

1. (I2Vなら)`POST /upload/image` → `image_id` 取得。
2. `POST /generate` → **202** で `job_id` 即取得。
3. **1秒間隔で `GET /jobs/{job_id}` をポーリング**(`handlers.py::_poll_job_until_done`、既定interval=1.0秒、timeout=7200秒[120分、2026-07-14延長])。
   - `status=="running"`: `progress`(0.0-1.0)、`current_step/total_steps`、`stage`、`clip/clip_count`(chainのみ)で進捗表示。
   - `status=="completed"`: `GET /jobs/{job_id}/video` でmp4取得。
   - `status in ("failed","cancelled")`: `error` フィールド表示。
4. AviUtl2 タイムラインへ受け渡し(具体手順は [SDK_REFERENCE.md](SDK_REFERENCE.md) §7参照)。

**Chainフロー**: `POST /generate/chain` → 同じポーリングループ(`handlers.py::make_chain_handler`→`_poll_job_until_done`)。chainジョブは `clip`/`clip_count` で「今どのクリップを処理中か」を返す。

**進捗の `stage` 値**(`api/models.py::JobResponse`の`stage`、`gradio_ui/handlers.py`の`_STAGE_LABEL_KEYS`): `"encode"`/`"stage1"`/`"stage1_denoise"`/`"stage2_denoise"`/`"denoise"`/`"tile"`/`"decode"`。mockやqueued時は `null`。

**注意点**:

- `peak_vram_mb` は jobs API応答に含まれない(`metadata.json` か LTX 2.3 のワーカーのログ `logs/ltx_worker_<日時>.log` のみ。`output.mp4`の`comment`タグにも、既定で`metadata.json`と同じJSONが入る＝条件は§5.1の`embed_mp4_metadata`、読み出しは§3.23)。
- ジョブ履歴はin-memory(再起動で消滅)。ただし `outputs/{job_id}/metadata.json` はディスクに残る。

## 5. 生成リクエストスキーマ(パラメータ・制約)

### 5.1 GenerateRequest(`api/models.py::GenerateRequest`)— T2V/I2V共通

> **LTX系では、H3専用のフィールド(`vram16_mode`・`references`など)が422になる。一覧はバックエンド仕様書§6.2。** LTX 2.5で従来から断られるのは`pipeline`(`"distilled"`以外)／`vae_mode`(`"default"`以外)で、いずれも**既定値と違うときだけ**エラーコード`FEATURE_UNSUPPORTED`(422)になり、**最初の1件だけ**が名指しされる。判定はジョブ作成前・素材の404より先。**`loras`と`reference_video_id`(および2つの強度)は2026-08-24に、`keep_resident`と`attention_backend`は2026-08-25に、`outpaint`は2026-08-29に、**`nag_enabled`は2026-08-30に**422を抜けて動作側へ移った——`outpaint`は単発生成の側で「モード」を名指ししていた最後の1つである。** 別に**「断らないが黙って無視する」4個**(`guidance_scale`／`num_inference_steps`／`shift_video`／`shift_audio`)があり、こちらはジョブが通常どおり走る(蒸留版2.5は工程数が固定で、CFGもshiftの概念も無いため。無視したことはバックエンドのサーバーのログ(`logs/server_<日時>.log`)に1行残る)——**ただしLTXの規則表が`guidance_scale`／`num_inference_steps`を`pipeline="distilled"`のとき既定値に固定する(8以外のステップ数は422)ので、この2つの行は出ない。** **フィールド単位の正本**はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.10(d)の4分類表(件数もそちら)。**MiniMax H3 を選んだときに断られるフィールドと機能名は、同 §6.2b (f)**(4分類の正本は`services/engines/h3/adapter.py`の表)。連結生成側は別の表で、§5.2の注記と同 §6.10(f)を見ること。**単発側のこの4分類は2026-08-26の改修では動かず(撮り直しと素材（末尾）は連結生成のスキーマにしか無いフィールドだからである)、2026-08-29の画角拡張の開通で動いた**——`outpaint`は逆に単発生成のスキーマにしか無い。**そして2026-08-30の非CFGネガティブプロンプトの開通では、単発側と連結側が同時に動いた**——7つのフィールド(`nag_enabled`／`negative_prompt`／`nag_scale`／`nag_tau`／`nag_alpha`／`neg_method`／`vsf_scale`)は両方のスキーマにあるためである。**この結果、422系の顔ぶれは単発側と連結側でまったく同じ2つになり、「従属」は両方とも空になった**(**空でも表そのものは残っている**——将来また422の背後に副パラメータができたときの置き場になるため)。**その「まったく同じ2つ」は2026-09-14のInpaintingで一度崩れ、単発側だけが3つになった**——`inpaint`は単発生成のスキーマにしか無いフィールドで、しかも**発見された制限ではなくオーナーの裁定による当面の線引き**だった。**【2026-09-15】その線引きは同じ日のうちに解消し、単発側と連結側はふたたびまったく同じ2つに戻っている**——LTX 2.5側の駆動部`engine25/inpaint25.py`が入り、`inpaint`は422から動作側へ移った(バックエンド台帳`Docs/PENDING_TASKS_CLOSED.md` §3-150、実測は同`Docs/VERIFICATION_LOG.md` §107)。
>
> **MiniMax H3のネガティブプロンプトはVSF方式だけ**(2026-11-09。バックエンド台帳§1-127)。`nag_enabled=true`は`neg_method="vsf"`のときだけ受け、NAG方式(`neg_method`の既定`"nag"`)は単発でも連結でも`FEATURE_UNSUPPORTED`(422)の`nag`になる。したがってH3の`unsupported_features`に残る`nag`は「NAG方式が使えない」の意味である。仕組みはバックエンド[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) §3.5、欄の扱いは[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2b (f)・(h)。
>
> **逆向きもある——LTX 2.3を選んでいるときに422になるフィールドが、2026-09-03から1つある**(バックエンド台帳§3-114)。`keep_resident_embeddings`(埋め込み処理器のジョブ間常駐)は**LTX 2.5にしか無い部品**を名指しするので、**断るのはLTX 2.3の側**である——既定(`false`)以外で送ると同じ`FEATURE_UNSUPPORTED`(422)になり、文面は切り替え先として「LTX 2.5」を名指しする。**これがLTX 2.3の初めての422フィールドである。** 判定の規律は2.5側と逐語で同じ(「フィールドが有るか」ではなく**既定値と違うか**・**最初の1件だけ**・ジョブ作成前)。**フロントエンドはこの422へ到達しない**——`unsupported_features`に名前が載っている間はSettingsの行ごと隠し、保存値を`false`へ書き戻すためである(下の「高速化フィールドの送信規約」)。
>
> **`nag_alpha`を0にしても「NAGなし」とビット単位で同じ絵にはならない**(負のプロンプトを1件足すぶんバックエンド内部のバッチが増え、行列積のカーネル選択が変わりうるため)。**切りたいときは`nag_enabled`を`false`にすること。**


| フィールド | 型/既定 | 制約 |
|---|---|---|
| `prompt` | str(必須) | 文字数の上限なし(LTXは1,024トークンを超えた分を黙って切り捨てる。トークン数は§3.24で数えられる)。**LTX 2.3／2.5 の Inpainting のみ空文字列 `""` を許容**し、Outpainting・その他機能は1文字以上必須。**MiniMax H3 は Inpainting・Outpainting を含む全機能で必須**（空・空白のみは422 `VALIDATION_ERROR`。2026-12-21） |
| `negative_prompt` | str `""` | 上限なし(2026-10-24に2,000文字の上限を撤廃)。**2026-07-28、NAG経由で条件付き解禁**(§8参照。`nag_enabled`未指定時はUI非表示のまま) |
| `width` | int `512` | 256-4096。**倍数は系統の規則表**(LTXは64の倍数・MiniMax H3は32の倍数。値はベースモデルの`constraints.dimension_multiple`) |
| `height` | int `320` | 128-4096。倍数は`width`と同じ |
| `crop_output` | `{width,height}` \| null | 各≥32、≤生成幅/高。最終mp4を中央クロップ(例1280×768生成→1280×720) |
| `num_frames` | int `49` | 9-481。**格子は系統の規則表**(LTXは8n+1・MiniMax H3は17n+5かつ22以上。値は`constraints.num_frames`) |
| `frame_rate` | float `24.0` | 1.0-60.0(MiniMax H3は24固定。値は`constraints.frame_rate`) |
| `num_inference_steps` | int \| null `null` | null＝系統の既定値。LTXはdistilledで8固定(それ以外は422。§8)、MiniMax H3は1〜50 |
| `shift_video` | float \| null `null` | `>0`。映像のノイズスケジュールのshift(MiniMax H3用。null＝既定。LTXでは無視〔LTX 2.5はログに1行、LTX 2.3はログなし〕) |
| `shift_audio` | float \| null `null` | `>0`。音声のノイズスケジュールのshift(MiniMax H3用。null＝既定。LTXでは無視〔LTX 2.5はログに1行、LTX 2.3はログなし〕) |
| `guidance_scale` | float `1.0` | **§8参照: distilledは1.0固定・変更不可** |
| `seed` | int `-1` | -1=ランダム |
| `pipeline` | `"distilled"` \| `"two_stage_hq"` | **§8参照: 既定distilled(実質distilledのみ)** |
| `conditioning_images` | list `[]` | **最大10枚**（正本は`GET /config`の`limits.max_conditioning_images`）。空=T2V、1件以上=I2V。`frame_idx`はベースモデルの格子（`constraints.keyframes`。LTXは8n+1、MiniMax H3は任意のフレーム）へ丸められるが、**丸めた先が他の1件と同じフレームになると422**（同じ位置に2件は置けない。文言は英語で、どの値とどの値がぶつかったかを名指しする） |
| `loras` | list `[]` | 登録済みLoRA名参照(§5.3)。**2026-08-02、`LoraSpec`へ`audio_strength`(音声軸の適用強度)追加**(詳細は§5.3) |
| `reference_video_id` | str \| null | 制御LoRA用。単独指定不可(loras必須) |
| `conditioning_attention_strength` | float \| null | 0.0-1.0、loras必須 |
| `reference_video_strength` | float \| null | 0.0-1.0、loras必須 |
| `outpaint` | `OutpaintSpec` \| null | 画角拡張(Outpainting。元動画の外側へキャンバスを広げて描き足す)。`{pad_left, pad_right, pad_top, pad_bottom, blend_dilation_stage1=5, blend_dilation_stage2=2, freeze_source_audio=true, source_video_id=null, audio_strength=null}`。`width`/`height`は**最終キャンバス**で、4つのpadはそこから切り取る量(保持矩形＝元動画の実寸と一致)。`conditioning_images`・`crop_output`とは排他。**元動画の送り方は系統で違う**: LTX 2.3／2.5は`reference_video_id`＋制御LoRA`in-outpainting`(キャンバスは128の倍数)。**MiniMax H3は`outpaint.source_video_id`**(2026-11-10追加。`reference_video_id`は422、制御LoRAは使わない、キャンバスは32の倍数・17n+5・24fps、元動画の縦横は偶数)で、`audio_strength`(元の音声のStrength)と`blend_dilation_stage1`(なじませ幅の段数)の範囲と既定は`constraints.outpaint`(§3.5)、`blend_dilation_stage2`は無視、`freeze_source_audio`は明示すると422、A2V(`source_audio`)・Ref2VA(`references`)との併用も422。LTXは`source_video_id`・`audio_strength`を422で断る。**操作パネルは`constraints.outpaint`の有無でH3の形を送り、H3では`blend_dilation_stage1`を常に送る**(LTXは5なら省く)。系統ごとの扱いと検査の順の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2(凍結制約12)・§6.3の`OutpaintSpec` |
| `inpaint` | `InpaintSpec` \| null | **2026-09-14追加**。Inpainting（マスクによる部分再生成。マスク動画の白い領域の内側だけを描き替える）。`outpaint`・`conditioning_images`・`crop_output`とは**排他**。`width`/`height`は**キャンバス**（対象動画の実寸を格子の倍数へ切り上げた値）でなければならない。**元動画の送り方は系統で違う**: LTX 2.3／2.5は`reference_video_id`（必須）＋制御LoRA`in-outpainting`で、キャンバスは128の倍数。**MiniMax H3は`inpaint.source_video_id`**（2026-11-12追加。`reference_video_id`は422、制御LoRAは使わない、キャンバスは32の倍数・17n+5・24fps）で、`audio_strength`（元の音声のStrength）と`blend_dilation_stage1`（なじませ段数）の範囲と既定は`constraints.inpaint`（§3.5）。**操作パネルは`constraints.inpaint`の有無でH3の形を送る**。**プロンプトは系統で扱いが違う（2026-12-21）**: LTX 2.3／2.5 は空文字列 `""` を許容するが、MiniMax H3 は必須（空・空白のみは操作パネルで送信前ブロック・API 422 `VALIDATION_ERROR`）。詳細は下の**InpaintSpec**、系統ごとの扱いと検査の順の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2（凍結制約13）・§6.3の`InpaintSpec`。**LTX 2.3でもLTX 2.5でも使える**（2026-09-15。それ以前はLTX 2.5では422 `FEATURE_UNSUPPORTED`だった） |
| `nag_enabled` | bool `false` | **2026-07-28追加**。NAG（Normalized Attention Guidance。CFGを使わずにネガティブプロンプトを効かせる手法）を使うか。`true`かつ`negative_prompt`が空文字だと**422**。**MiniMax H3は`neg_method="vsf"`のときだけ受ける**(2026-11-09。単発・連結とも。既定の`"nag"`のままだと422 `FEATURE_UNSUPPORTED`の`nag`) |
| `nag_scale` | float `11.0` | **2026-07-28追加**。1-20。NAGの効き具合の強さ |
| `nag_tau` | float `2.5` | **2026-07-28追加**。1-10。NAGの正規化しきい値 |
| `nag_alpha` | float `0.25` | **2026-07-28追加**。0-1。NAGの混合率 |
| `neg_method` | `"nag"` \| `"vsf"` `"nag"` | **2026-07-29追加**。非CFGネガティブプロンプトの方式選択。NAGは正負のattentionを2回計算して混ぜる方式、VSF（Value Sign Flip）は正負のコンテキストを連結し1回のattentionで済ませつつ負側のV（value）だけ符号反転×スケールする方式。`nag_enabled`がtrueのときのみ有効。**MiniMax H3は`"vsf"`だけ**(`"nag"`は422 `nag`。`detail`は「MiniMax H3 のネガティブプロンプトは VSF 方式だけです（neg_method を "vsf" にしてください）。」) |
| `vsf_scale` | float `1.5` | **2026-07-29追加**。0-10。VSFの効き具合の強さ(`neg_method="vsf"`時のみ参照)。実用域は1.5〜5(LTXの実測)、0を指定しても無効化はされない。**MiniMax H3も同じ既定と範囲(2026-11-09の較正の結果、LTXと分けないと裁定)**(バックエンド記録簿[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §203) |
| `attention_backend` | `"sdpa"` \| `"sage"` `"sage"` | **2026-07-31追加。既定は3つの系統とも`"sage"`**(2026-12-23から。それまでは`"sdpa"`)。attention（注意機構）の実装選択。`"sage"`はSageAttention 2.2.0（量子化で注意機構の計算そのものを速くする外部カーネル）。**720pで約1.17倍・1344×1728のi2vで約1.26倍**の高速化。**同一シードでも生成結果の細部が変わる**（数値精度の違い。構図は同じで質感やノイズの出方が変わる）。サーバーで使えなければ422にはならず`"sdpa"`へ降格して完走する。**LTX 2.5でも2026-08-25から使える**（**契約も実装も2.3と共有**しており、降格の規律も逐語で同じ）——実測は1280×768・2クリップ×121フレームの連結生成で**1.1017倍**。**効き目は形状に強く依存し、512×320級では効かないか、かえって遅くなる**（同一シードで細部が変わる点も2.5でそのまま当てはまる）。**「絵が変わる」種類**なので、固定ベンチマークのSHA-256一致では回帰を判定できない。詳細はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §43（2.3）・**§77（2.5開通。オーナー目視ゲートG8は2026-08-25に合格＝同 §77.10）** |
| `fused_gguf_dequant_kernel` | bool `true` | **2026-08-04追加**。GGUFのK量子化（Q4_K/Q5_K/Q6_K）の逆量子化（圧縮された重みを計算に使える形へ展開する処理）を、Tritonの1カーネルへまとめて速くする。**768p/257フレームの交互対比較で約17.5%短縮**（144.5秒→119.2秒）。**生成結果は変わらない**——同一シードならon/offでビット単位一致する（必須要件として検証済み）。Tritonが無い・カーネルが例外を出した・型ごとの初回自己検証で不一致だった、のいずれでも黙って従来実装へ降格し、生成そのものは落とさない。**既定は`true`**（2026-08-04、実機ゲートG1〜G8全項目合格を受けてオーナー承認のうえ`false`から反転）。既定と同じ値のときはリクエストにキーを載せないので、フロント側`accelerationRequestFields()`が`fused_gguf_dequant_kernel`を足すのは**OFFにしたときだけ**（`block_swap_prefetch`と同じ向き、`keep_resident`とは逆向き）。実際にどう扱われたかは`metadata.json`の`fused_gguf_dequant_kernel_used`（`"off"`／`"on"`／`"on->off"`。`"on->off"`は「要求したが実際には適用されなかった」）。詳細はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §51。なお**このAPIは未知のフィールドを送っても422にはならない**ので、古いクライアントが送ってくる撤去済みフィールドは黙って無視される |
| `vae_mode` | `"default"` \| `"prune_vaed"` `"default"` | **2026-07-31追加・2026-08-05から実機能**。映像を復元するVAEデコーダの選択で、`"prune_vaed"`は枝刈り版のPrunaVAED（軽いデコーダに差し替えて復号を速くする代わりに、出力品質がわずかに落ちる可能性がある）。**他の高速化項目と違い、これは絵が変わりうる選択である**。可否フラグは無く、枝刈り済みの重みが無ければサーバーがそのジョブだけ黙って通常のデコーダへ降格する（実際にどう扱われたかは`metadata.json`の`vae_mode_used`＝`"off"`／`"on"`／`"on->off"`）。既定と同じ`"default"`のときはリクエストにキーを載せない（フロント側`accelerationRequestFields()`は`"prune_vaed"`のときだけ足す）。永続化もされる（下の「高速化フィールドの送信規約」を参照）。**LTX 2.5では`unsupported_features`に`prune_vaed`が入っている間だけ422**（上の注記のとおり）で、フロントエンドはその間Settingsの行ごと隠すため、実操作でこの422へは到達しない。既存の`vram_optimization.vae_tiling`とは**無関係**。**LTX 2.5では本フィールドの指定自体が422になるが、`vae_mode_used`は引き続き書かれ、値は載っているデコーダの実名（例: `"conv"`）に変わる**——語彙の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.6。設計正本はバックエンド[`PRUNAVAED_WORKORDER.md`](../../../Docs/PRUNAVAED_WORKORDER.md) §6、実測は[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §52 |
| `keep_resident` | bool `false` | **2026-08-03追加**。モデルのCPU側「骨格」(GGUFから組み上げた重みの一覧とモジュール構造。DiT約16.5GB＋Gemma約8〜9GB)をジョブ間で保持して使い回し、2本目以降の前処理の待ち時間を消す。**HIT時の前処理は実測5.32秒**(ベースライン68.6〜75.0秒)。**生成結果は変わらない**——同一シードならon/offでビット単位一致し、GPUには何も常駐させないのでVRAMも不変。**メインメモリ64GB以上を推奨**(約20GBを常時占有)。既定`false`のときはリクエストにキーを載せない(フロント側`accelerationRequestFields()`はONのときだけ`keep_resident: true`を足す)。サーバー側で`dit_cpu_load=false`／`block_swap_prefetch=false`と併用された場合は警告のうえそのジョブだけ自動off。実際にどう扱われたかは`metadata.json`の`keep_resident_used`(`"off"`／`"on"`／`"on->off"`)。詳細はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §48。**LTX 2.5では2026-08-25から使えるが、契約が同じだけで実装は別物である**——2.5が常駐させるのはGemma 4テキストエンコーダの状態辞書(state dict)ただ1つで、増分は実測**7.68GiB**(2.3の約20GBとは別物)。2.5側には併用制限も降格経路も無く、エコーは`"on"`／`"off"`の2値しか出ない(同 §76) |
| `embed_mp4_metadata` | bool `true` | **2026-09-24追加**。完成した`output.mp4`(と、そのジョブを結合した`joined.mp4`)のコンテナの`comment`タグへ、`metadata.json`と同じJSON文字列を書き込むか。**書き込むのは`metadata.json`を書き出す設定のときだけ**で、条件と規則の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.6である。**プロンプトもそのまま入る**。映像と音声は再エンコードせず、入れ物を組み直すだけで書き込む。書き込みに失敗してもジョブは完了扱いで、元のmp4が残る。`false`にすると何も書かず、結合でも元動画のタグを引き継がない。mp4を再エンコードするとタグは消える。読み出しは§3.23。**高速化フィールドと同じく、既定(`true`)と違うときだけ送る**(操作パネルは`false`のときだけ`embed_mp4_metadata: false`を載せる。保存と送出は`webui/src/shell/accelerationSettings.ts`)。LTX 2.3・LTX 2.5のどちらでも効く |
| `dynamic_prompts_enabled` | bool `false` | **2026-12-06追加・全ベースモデル共通**。Dynamic Prompts（`{a\|b}` 選択・重み・複数選択・`__name__` ワイルドカード・`#` コメント等）をサーバー側で同期展開するか（§3.12）。操作パネル（`Toolbox > Prompts`）は有効時のみ `true` を送る（`webui/src/shell/dynamicPromptsSettings.ts` の `dynamicPromptsRequestFields`） |
| `dynamic_prompts_link_seed` | bool `false` | **2026-12-06追加・全ベースモデル共通**。`dynamic_prompts_enabled=true` のとき、展開乱数を生成シード（`-1` なら解決済みシード）へ連動させるか。`false` なら生成ごとに独立乱数で展開。操作パネルは有効かつ `true` のときのみ送る |
| `dynamic_prompts_write_template` | bool `true` | **2026-12-06追加・全ベースモデル共通**。`dynamic_prompts_enabled=true` のとき、展開前の元テンプレートと `prompt_seed` 等を `metadata.json`（および mp4 `comment` タグ）の `dynamic_prompts` ブロックへ併記するか。操作パネルは有効かつ `false` のときのみ送る |
| `keep_resident_embeddings` | bool `false` | **2026-09-03追加・LTX 2.5専用**(バックエンド台帳§3-114)。LTX 2.5の**埋め込み処理器**(embeddings processor＝プロンプトを読み取ったあとの内部表現を整える部品)のCPU側の重み1本をジョブ間で保持し、毎ジョブのGGUF読み直しを省く。**生成結果は変わらない**——同じ部品を作り直さずに使い回すだけで、構築が速くなるだけである。代償はメインメモリで、常駐は**実測4.66GiB**(実機ゲートG-R2の実測。**正本はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §92**)。**`keep_resident`とは別のスイッチ**で、常駐する相手も別物(あちらはテキストエンコーダの状態辞書・約7.68GiB)なので、**両方onにするとメインメモリの増分は加算になる**。既定`false`のときはリクエストにキーを載せない(フロント側`accelerationRequestFields()`はONのときだけ`keep_resident_embeddings: true`を足す)。実際にどう扱われたかは`metadata.json`の`keep_resident_embeddings_used`(**`"on"`／`"off"`の2値だけ**。降格経路が無いので`"on->off"`は出ない)。**この項目だけは向きが逆で、LTX 2.3で既定以外にすると422になる**(上の注記)——フロントエンドはLTX 2.3がアクティブな間、Settingsの行ごと隠して保存値を`false`へ戻すため、実操作でこの422へは到達しない |
| `vram16_mode` | bool \| null `null` | **2026-10-18追加・MiniMax H3専用**(バックエンド台帳§1-101)。「VRAM 16GB mode」。ノイズ除去の活性化(計算の途中で一時的に作られる大きなテンソル)を分割して、ジョブを VRAM 16GB に収める。**精度は変えない**(目標はビット一致。`sdpa`はビット一致、`sage`は 50 ブロック中 2 ブロックでわずかに値が違い、オーナーの目視で採用。バックエンド`Docs/VERIFICATION_LOG.md` §169.3)。`null`は「その系統の既定」で、**H3 の既定は`true`**(サーバーが書き戻す)。操作パネルは既定と違うときだけ送る＝**OFFにしたときだけ`vram16_mode: false`**(`fused_gguf_dequant_kernel`と同じ向き)。H3 でこのモードのまま VRAM が足りなければジョブは`GPU_OOM`で失敗し、ジョブの`error`(`GPU_OOM: … (detail)`の形)に「解像度かフレーム数を下げるか、VRAM 16GB mode を切る」案内が入る(黙って共有メモリへ退避する経路は無い)。**LTX 2.3／2.5 では`true`を送ると422**(`unsupported_features`に`vram16_mode`。`null`と`false`は通る)で、フロントエンドはその間 Settings の行ごと隠し、保存値を既定(`true`)へ書き戻すので、LTX への要求にこの鍵は載らない。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2b |
| `pi_h3` | `"off"` \| `"4steps"` \| `"2steps"` \| `"v15_4steps"` \| `"v15_2steps"` `"off"` | **2026-11-23追加・MiniMax H3専用**(設計の正本はバックエンド[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 107・§6.7。v1.5 は裁定 118)。高速化 pi-H3。少ないステップで仕上がるように蒸留した差分と、動画VAE の復号器を使わない復号(DWD)で生成する。**生成結果が変わる**。**`"4steps"`・`"2steps"`は pi-H3 v1.0、`"v15_4steps"`・`"v15_2steps"`(2026-12-12追加)は v1.5 で、2 つの版は共存する**(v1.0 の値も意味も変わらない。v1.5 にも下の決まりがそのまま効く)。有効のあいだは`num_inference_steps`・`shift_video`・`shift_audio`を送らない(サーバーが選択の値〔`constraints.pi_h3`〕で埋める。違う値の明示は 422 `VALIDATION_ERROR`)。ファイルが無いと 422 `MODEL_FILE_MISSING`、本体の重みと合わないと 422 `MODEL_INCOMPATIBLE`(§2)。LTX 2.3／2.5 は`"off"`以外を 422 `FEATURE_UNSUPPORTED`で断る(`unsupported_features`に`pi_h3`)。実際に使われたかは`metadata.json`の`pi_h3_used`(pi-H3 のジョブだけに入り、値は選択の文字列)。操作パネルは Settings の「Fast VAE」の行（2026-11-24 に「pi-H3」から改名。2026-12-23 からドロップダウンで、順は「Off」「Sol」「pi-H3(v1) 4s」「pi-H3(v1) 2s」「pi-H3(v1.5) 4s」「pi-H3(v1.5) 2s」）で pi-H3 の 4 つのどれかを選んでいるときだけ、その値を送る。`GET /status`の`pi_h3.available`が`false`の版の扱いは §3.1 |
| `sol_vae` | bool `false` | **2026-11-24追加・MiniMax H3専用**(設計の正本はバックエンド[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 108・§6.8)。高速化 Sol-H3-VAE。映像の潜在を、軽量化した復号器で画素にする(ステップ数と shift は変えない)。**生成結果がわずかに変わる**。`pi_h3`(`"off"`以外)との同時指定は 422 `VALIDATION_ERROR`。重みが無い、または動画が大きすぎるときは、受付で断らず通常の VAE で復号して完走する(`metadata.json`の`sol_vae_used`が`"on->off"`。Sol で復号したときは`"on"`。`sol_vae`が`true`のジョブだけに入る)。LTX 2.3／2.5 は`true`を 422 `FEATURE_UNSUPPORTED`で断る(`unsupported_features`に`sol_vae`)。操作パネルは Settings の「Fast VAE」の行で Sol を選んでいるときだけ`true`を送る(偽は送らない) |
| `keep_reference_latents` | bool `false` | **2026-11-24追加・MiniMax H3専用**(設計の正本はバックエンド[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 110・§6.9)。参照素材の潜在の常駐。`true`のジョブは、参照(`references`)を符号化した潜在をワーカーのメインメモリに持ち、同じ素材を同じ範囲で符号化する次のジョブと連結の後ろのクリップで符号化を省く(生成結果は変わらない前提の機能)。参照の無いジョブと`false`のジョブが来ると、持っている分はすべて消える。受付では何も断らない(参照の無い要求に`true`を付けても通る)。`true`のジョブだけ、`metadata.json`の参照ごとの記録に`latent_cache`(`"hit"`／`"miss"`)が入る。LTX 2.3／2.5 は`true`を 422 `FEATURE_UNSUPPORTED`で断る(`unsupported_features`に`keep_reference_latents`)。操作パネルは Settings の「参照素材の潜在の常駐（MiniMax H3）」が ON のときだけ`true`を送る(偽は送らない) |
| `keep_text_conditioning` | bool `false` | **2026-11-25追加・MiniMax H3・LTX 2.3・LTX 2.5**(設計の正本はバックエンド[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 111・裁定 112・§6.10、LTX の仕組みは[`MULTI_ENGINE_DESIGN.md`](../../../Docs/MULTI_ENGINE_DESIGN.md) §5.9)。テキストエンコーダーの条件付けのキャッシュ。`true`のジョブは、テキストエンコーダーの出力(条件付け)をワーカーのメインメモリに持ち、入力が同じ次のジョブと連結のクリップで、テキストエンコーダーの段を省く(生成結果は変わらない)。`false`のジョブが来ると、持っている分はすべて消える。受付では何も断らない。**当たる単位はベースモデルで違う**: MiniMax H3 は入力(プロンプトの文字列と、テキストエンコーダーが読む素材)が同じとき、Positive と Negative は別々。LTX 2.3 は文字列ごと(Positive と Negative は別々)。LTX 2.5 はそのジョブのプロンプトの並びの全体(Negative と連結の全クリップを含む)が同じときだけ。`true`のジョブだけ、`metadata.json`に記録が入る(MiniMax H3 は`h3.phases.encode`〔連結はクリップごと〕の`te_cache`と`conditioning_sha256`、LTX 2.3 は`ltx23`、LTX 2.5 は`ltx25`の`te_cache`と`conditioning_sha256`)。`keep_reference_latents`とは別の機能で、同時に使える。操作パネルは Settings の「テキストエンコーダーの条件付けのキャッシュ」が ON のときだけ`true`を送る(偽は送らない) |
| `spark_h3` | bool `false` | **2026-11-26追加・MiniMax H3専用**(設計の正本はバックエンド[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 113・§6.11)。疎な注意 Spark-H3。`true`のジョブは、ノイズ除去の本体の注意の計算を、`attention_backend`(sdpa／Sage)に重ねて間引く(生成結果は変わる)。最初の`spark_h3_full_steps`ステップと、系列が 12,288 トークンに届かないジョブは間引かずに計算する。使えない環境では断らず Spark-H3 なしで生成する(§3.1 の`spark_h3_available`)。LTX 2.3／2.5では422(`unsupported_features`に`spark_h3`)。**操作パネルは Settings の「Off / Spark-H3」が「Spark-H3」のときだけ、この欄と下の 2 つの欄をまとめて送る**(off のときは 3 つとも送らない)。あわせて、生成ボタンの下に黄色の注意文を 2 種類出す(総ステップ数〔pi-H3 のときはその固定の数〕が`spark_h3_full_steps`以下のとき／操作パネルの見積もりの系列が 12,288 に届かないとき。出すだけで、生成ボタンは止めない) |
| `spark_h3_topk_ratio` | float `0.2` | **2026-11-26追加・MiniMax H3専用**。Spark-H3 のフルで演算する割合(0.01〜0.5)。操作パネルは Settings のスライダー(1〜50%・整数)の値を 100 で割って送る |
| `spark_h3_full_steps` | int `2` | **2026-11-26追加・MiniMax H3専用**。Spark-H3 を使わずにフルで計算する、最初のステップ数(0〜10) |
| `te_combined_read` | bool `false` | **2026-11-28追加・MiniMax H3専用**(設計の正本はバックエンド[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 115・§6.12)。テキストエンコーダーのまとめ読み。`true`のジョブは、テキストエンコーダーに通すプロンプトが 2 つ以上あるとき(単発ではポジティブとネガティブプロンプト)、重みを 1 回だけ読んでまとめて処理する(生成結果は変わらない)。通すプロンプトが 1 つだけのジョブは今と同じに動く。受付では何も断らない。まとめて処理したジョブだけ、`metadata.json`の`h3.phases.encode`に`te_combined`が入る。`keep_text_conditioning`と同時に使える。LTX 2.3／2.5では422(`unsupported_features`に`te_combined_read`)。操作パネルは Settings の「テキストエンコーダーのまとめ読み」が ON のときだけ`true`を送る(偽は送らない) |
| `source_audio` | `{audio_id, strength}` \| null `null` | **2026-10-25追加・MiniMax H3専用**(バックエンド台帳§1-103)。単発のA2V(音声から映像)。`audio_id`は`POST /upload/audio`(§3.11)のID、`strength`は0〜1・既定0.5(元の音声へ寄せる強さ。1.0は元の波形をそのまま出力に入れ、1.0未満は出力の音声もモデルが作り直したものになる)。**連結の`source_audio`(§5.2。`{audio_id}`だけ)とは別の型**。キーフレームと併用できる。音声は映像の長さ以上が必要で、長い分は切り詰められる。LTX 2.3／2.5では422。操作パネルは`constraints.source_audio`(§3.5)があるときだけ送る。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2、仕組みは[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) §3.1 |
| `references` | `[{kind, id, slot, max_sec}]` `[]` | **2026-10-28追加・MiniMax H3専用**(バックエンド台帳§1-107)。Ref2VA(参照素材からの生成)。`kind`は`"picture"`／`"video"`／`"audio"`、`id`は種類ごとのアップロードのID(`POST /upload/image`・`/upload/video`・`/upload/audio`)、`slot`はプロンプトの札`<Picture n>`などのn(カードの番号。1以上・種類ごとに重複不可)、`max_sec`は動画と音声の先頭から使う秒数(省略で1本15秒まで。画像には付けられない。正の有限の値)。パスは受け付けない。LTX 2.3／2.5では422。`kind`が`"audio"`の参照が音声の流れを持たない(音声トラックの無い動画をアップロードした場合など)ときは、ジョブを作る前に422 `REFERENCE_AUDIO_NO_STREAM`、音声トラックはあるが全サンプルが0(無音)のときは422 `REFERENCE_AUDIO_SILENT`(2026-11-01)。**操作パネルはH3で、`transformer_role`(§3.5)が`"fl2va"`でないときだけ送る**。送るのは使われるカード(Enableがon・「Audio to video」が無効・アップロード済み)で、画像→動画→音声・番号順に並べ、切り詰めたカードにだけ`max_sec`を付ける(`webui/src/modes/single/referenceRules.ts`の`buildReferenceBody`)。送るカードがアップロード中の間は生成を止める(理由コード`referenceCardUploading`)。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2、仕組みは[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) §3.2 |

- **`keep_resident`は`/status`に載らない（意図的）**: `attention_backend`の`acceleration.sage_available`のような可否フラグ（能力ゲート）は存在しない。このマシンに十分なメインメモリがあるかという利用者側の選択にすぎず、サーバーが「できる／できない」を答えられる性質のものではないため。したがってフロント側もボタンを封じず、常に操作できる。

- **高速化フィールドの送信規約（Acceleration。12フィールド共通。Spark-H3 の 3 フィールドは下の 9 例目）**: `attention_backend`・`block_swap_prefetch`・`keep_resident`・`fused_gguf_dequant_kernel`・`vae_mode`・`keep_resident_embeddings`・`vram16_mode`・`pi_h3`・`sol_vae`・`keep_reference_latents`・`keep_text_conditioning`・`te_combined_read`は、**サーバー既定から変わったときにだけ**リクエストへ加算される。**送出点は`webui/src/shell/accelerationSettings.ts`の`accelerationRequestFields()`ただ1つ**で、Single／Chained／バッチ／Edit（撮り直し・画角拡張・Inpainting）の各経路はその結果を展開しているだけである（すべて既定なら`{}`を返すので、リクエストJSONは高速化機能が入る前とバイト等価になる）。永続化は`localStorage`の`nzvideomni.acceleration`キーで、全フィールドが対象である。**モック（受理はするが効かない）扱いのフィールドはもう1つも無い**——最後まで残っていた`vae_mode`が2026-08-05に実機能になったため。
  - **6つ目の`keep_resident_embeddings`は2026-09-03追加**（バックエンド台帳§3-114）。**規約そのものは`keep_resident`と同じ**（サーバー既定が`false`なので、ONのときだけ`keep_resident_embeddings: true`が載る）で、**この「既定なら鍵ごと出さない」性質が、LTX 2.3で422にならない理由でもある**。
  - **アクティブなベースモデルが断る項目は、隠す**（2026-09-01時点の作法）。`GET /models`の`unsupported_features`（§3.5）に`prune_vaed`が含まれている間は、Settingsから**PrunaVAEDの行ごと消す**（グレーアウトではない。PrunaVAEDは422で断られる項目である。この配列には「受理はされるが効かない」項目も載るようになったが〔下の4例目〕、どちらの種類も行ごと隠す）。あわせて、非対応のベースモデルがアクティブだと観測した時点でブラウザの保存値を`default`へ書き戻す。**画面のコードにベースモデル名は書かず、判定は必ず`unsupported_features`から引く。** 送信側の`accelerationRequestFields()`はこの件で1行も変えていない（同じ結果を2か所で担保しないという判断）。経緯はバックエンド[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-139。
  - **同じ作法の2例目が`keep_resident_embeddings`で、こちらは向きが逆である**（2026-09-03）。`unsupported_features`に`keep_resident_embeddings`が含まれている間——**すなわちLTX 2.3がアクティブな間**——は、Settingsから**この行と注記をまとめて消し**、保存値を`false`へ書き戻す。**判定はここでもベースモデル名ではなく`unsupported_features`から引く**ので、画面のコードは「どちらのモデルが持っていないか」を知らないままである。送信側の`accelerationRequestFields()`はこの件でも1行も変えていない。実装の記録は[`DEVLOG.md`](DEVLOG.md) §106。
  - **3例目が`vram16_mode`**（2026-10-18、台帳§1-101）。向きは`keep_resident_embeddings`と同じで、持っていない側（LTX 2.3／2.5）が`unsupported_features`に名前を載せ、その間は Settings の「VRAM 16GB mode」の行と注記をまとめて消す。違いは既定が`true`であることで、書き戻し先も`true`（＝鍵を送らない）になる。
  - **4例目が`fused_gguf_dequant_kernel`**（2026-10-21、バックエンド[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) 3-242）。向きは`prune_vaed`と同じで、持っていない側（MiniMax H3）が`unsupported_features`に名前を載せ、その間は Settings の「Fused GGUF Dequantization Kernel」の行と ON のときの注記をまとめて消し、保存値を既定（ON）へ書き戻す。違いはサーバーの扱いで、この項目は422ではなく無視される（MiniMax H3 は GGUF を使わない）。記録は[`DEVLOG.md`](DEVLOG.md) §144。
  - **5例目が`pi_h3`**（2026-11-23、設計正本 裁定 107）。向きは`vram16_mode`と同じで、持っていない側（LTX 2.3／2.5）が`unsupported_features`に名前を載せ、その間は Settings の「pi-H3」の行（2026-11-24 から「Fast VAE」の行）と注意書きをまとめて消し、保存値を既定（`"off"`＝鍵を送らない）へ書き戻す。**この項目だけは、有効のあいだ`num_inference_steps`・`shift_video`・`shift_audio`を落とす**（`samplingRequestFields`。サーバーが選択の値で埋め、違う値を明示すると 422 になるため）。**版ごとの導入の有無は、行を隠すのではなく、項目を灰色にする**（裁定 118 ⑥。`GET /status`の最上位の`pi_h3.available`が`false`の版だけ。§3.1）。行ごと隠すかどうかは`unsupported_features`だけで決める。保存済みの選択が`false`の版なら、2026-12-23 からは`AppShell`が既定（`"off"`）へ書き戻す。送信側の`accelerationRequestFields()`は導入の有無を見ないので、導入されていない版を、書き戻す前や、導入済みか分からないあいだに送ると 422 になる（§3.1）。
  - **6例目が`sol_vae`**（2026-11-24、設計正本 裁定 108）。向きは`pi_h3`と同じで、持っていない側（LTX 2.3／2.5）が`unsupported_features`に名前を載せ、その間は Settings の「Fast VAE」の行をまとめて消し、保存値`solVae`を既定（`false`＝鍵を送らない）へ書き戻す。`pi_h3`と`sol_vae`は Settings の 1 つの行（「Fast VAE」）を共有し、どちらの名前でも同じ行が消える。2 つが同時に有効な要求を作らないよう、保存値は 1 つの関数（`fastVaeSettings`）だけが書き、読み戻しでも pi-H3 の選択を優先して Sol を切る。`pi_h3`と違い、ステップ数と shift は落とさない。
  - **7例目が`keep_reference_latents`**（2026-11-24、設計正本 裁定 110）。向きは`sol_vae`と同じで、持っていない側（LTX 2.3／2.5）が`unsupported_features`に名前を載せ、その間は Settings の「参照素材の潜在の常駐（MiniMax H3）」の行と ON のときの注意書きをまとめて消し、保存値`keepReferenceLatents`を既定（`false`＝鍵を送らない）へ書き戻す。ほかの行とのつながりは無い。この欄も`accelerationRequestFields()`から全部の経路（Edit を含む）に同じ規則で載る。実装の記録と将来の改修者への注意は[`DEVLOG.md`](DEVLOG.md) §182。
  - **8例目が`keep_text_conditioning`**（2026-11-25、設計正本 裁定 111）。向きは`keep_reference_latents`と同じで、持っていない側（LTX 2.3／2.5）が`unsupported_features`に名前を載せ、その間は Settings の「テキストエンコーダーの条件付けのキャッシュ（MiniMax H3）」の行と ON のときの注意書きをまとめて消し、保存値`keepTextConditioning`を既定（`false`＝鍵を送らない）へ書き戻す。`keep_reference_latents`の行とのつながりは無い（別々に ON／OFF できる）。この欄も`accelerationRequestFields()`から全部の経路（Edit を含む）に同じ規則で載る。実装の記録と将来の改修者への注意は[`DEVLOG.md`](DEVLOG.md) §184。
    - **更新（2026-11-25）**: 同じ日のうちに LTX 2.3／2.5 もこの欄を受け付けるようになり、今のサーバーはどのベースモデルでも`unsupported_features`に`keep_text_conditioning`を載せない。そのため行はいつも出ていて、ベースモデルを切り替えても ON は残る。表示名は「テキストエンコーダーの条件付けのキャッシュ」（英語`Text encoder conditioning cache`）に改めた。隠す仕掛けそのものは、古いサーバーと組んだときの備えとして残してある。Alpha Gen の送信（§5.5）にも、ON のときだけこの欄が載る。記録は[`DEVLOG.md`](DEVLOG.md) §185。
  - **9例目が`spark_h3`**（2026-11-26、設計正本 裁定 113）。向きは`keep_reference_latents`と同じで、持っていない側（LTX 2.3／2.5）が`unsupported_features`に名前を載せ、その間は Settings の「Off / Spark-H3」の行（Attention の欄の 2 行目）とスライダー 2 本をまとめて消し、保存値`sparkH3`を既定（`false`）へ書き戻す。**ほかの例と違い、1 つの選択で 3 つの欄が動く**: `sparkH3`が真のときだけ`spark_h3: true`・`spark_h3_topk_ratio`（保存値`sparkH3TopkPercent`÷100）・`spark_h3_full_steps`（保存値`sparkH3FullSteps`）を一緒に載せ、偽のときは 1 つも載せない。2 つの数は off のあいだも保存され、書き戻しでも消さない。Alpha Gen の送信（§5.5）には載せない。実装の記録は[`DEVLOG.md`](DEVLOG.md) §187。
  - **10例目が`te_combined_read`**（2026-11-28、設計正本 裁定 115）。向きは`keep_reference_latents`と同じで、持っていない側（LTX 2.3／2.5）が`unsupported_features`に名前を載せ、その間は Settings の「テキストエンコーダーのまとめ読み」の行と ON のときの説明（注釈を含む）をまとめて消し、保存値`teCombinedRead`を既定（`false`＝鍵を送らない）へ書き戻す。ほかの行とのつながりは無い。この欄も`accelerationRequestFields()`から全部の経路（Edit を含む）に同じ規則で載る。Alpha Gen の送信（§5.5）には載せない。実装の記録と将来の改修者への注意は[`DEVLOG.md`](DEVLOG.md) §189。

**ConditioningImage**(`api/models.py::ConditioningImage`): `{image_id, frame_idx(既定0,≥0), strength(省略可・既定null＝ベースモデルの既定,0.0-1.0), crf}`。

- `frame_idx==0`=先頭フレーム。`>0`はサーバー側でベースモデルの格子へスナップ+範囲クランプ（LTXは8n+1＝`(f-1)//8*8+1`で`[1, num_frames-8]`、MiniMax H3は任意のフレームで`[1, num_frames-1]`）。フロントは自然値を送ってよい。画面は`constraints.keyframes`の格子でピンを置くので、ふつうは送った値のまま通る。
- `strength`（2026-10-19に省略可へ）: 省略はベースモデルの既定で、LTXはサーバーが0.8で埋める。**MiniMax H3には強度が無く、値を送ると0.8でも422 `FEATURE_UNSUPPORTED`（`keyframe_strength`）**。操作パネルは、`unsupported_features`に`keyframe_strength`があるベースモデルでは強度の行を出さず、`/generate`の本文から`strength`の鍵そのものを外す（`omitStrength`）。LTXでは今までどおり毎回送る。
- `generation_mode`: conditioning_imagesが空→`t2v`、あれば→`i2v`。

**InpaintSpec**(`api/models.py::InpaintSpec`、2026-09-14追加): `{mask_video_id, window_start_sec(既定0.0,≥0.0), blend_dilation_stage1(既定5,0-15), blend_dilation_stage2(既定2,0-15), source_video_id(既定null・MiniMax H3専用), audio_strength(既定null,0-1・MiniMax H3専用)}`。下の表は操作パネルが読む要点で、欄ごとの契約（系統ごとの範囲・既定・扱い）の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.3の`InpaintSpec`（「系統ごとの扱い」の表）である。

| フィールド | 型/既定 | 制約・意味 |
|---|---|---|
| `mask_video_id` | str(必須) | `POST /upload/video`で上げたマスク動画の識別子。**白（赤チャンネルの値 128 以上。灰色のマスクでは明るさと同じ）が「描き替える画素」**。解像度は対象動画の実寸と**完全一致**、枚数は`num_frames`と**完全一致**でなければならない(`INPAINT_MASK_RESOLUTION_MISMATCH`／`INPAINT_MASK_FRAME_MISMATCH`)。**マスクは引き伸ばされない**。MiniMax H3では枚数が「24fpsに換算して`num_frames`枚以上」になる |
| `window_start_sec` | float `0.0` | 描き替える窓の開始位置。**対象動画（アップロード後のファイル）自身の時間軸**で数える秒で、タイムライン上のリボンを頭側でトリムして上げたときは、その切り出し開始秒を呼び出し側が引いてから送る。**窓の長さは`GenerateRequest.num_frames`が持つ**——撮り直し(`RetakeSpec`)と同じく、長さを2箇所に書かない |
| `blend_dilation_stage1` | int `5` | 2段のブレンド（ラプラシアンピラミッド合成）の膨張段数。範囲は`OutpaintSpec`と同じ`0..15`。**MiniMax H3では「なじませ段数」1本**として使う——元動画への合成（マスクの外へ元の画素を戻す処理）で、マスクの縁から外へ元の画素となじませる幅を決める。範囲と既定（1）は`constraints.inpaint.blend_dilation_stage1` |
| `blend_dilation_stage2` | int `2` | 同上・仕上げ段。**見えるなじみ幅（「のりしろ」）を決めているのはこちら**で、実測はおよそ`stage2 × キャンバス（素材寸を128の倍数へ切り上げた値）の長辺 ÷ 64 ＋ 18px`（正本はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §105.3）。画角拡張がstage 1で決まるのとは事情が違う。MiniMax H3は無視する（操作パネルも送らない） |
| `source_video_id` | str \| null `null` | **MiniMax H3専用**（2026-11-12追加）。元動画の`POST /upload/video`のID。`GenerateRequest.reference_video_id`とちょうど一方を送る（LTXは`reference_video_id`）。見つからなければ404 `INPAINT_SOURCE_NOT_FOUND` |
| `audio_strength` | float \| null `null` | **MiniMax H3専用**（2026-11-12追加）。元動画の音声のStrength（0で音声を作り直し、1で元の音声のまま）。範囲と既定（0.5）は`constraints.inpaint.audio_strength`。0より大きいのに元動画が無音なら422 `INPAINT_VIDEO_NO_AUDIO` |

- **余白（パッド）はフィールドに無い。** サーバーが対象動画をffprobeして`キャンバス − 実寸`から導く——素材ファイルそのものを実寸の唯一の正本にするためで、パッドを送れるようにすると照合先の無い2つ目の正本ができてしまう。同じ理由で、出来上がる動画の解像度も要求のフィールドではなく**対象動画の実寸**である（右と下の余白は最後に無劣化で切り落とされる）。
- **LTXでは制御LoRAがちょうど1本**必要で、画角拡張と同じ`in-outpainting`を使う（MiniMax H3は制御LoRAを使わない）。0本なら`REFERENCE_REQUIRES_CONTROL_LORA`、2本以上なら`INPAINT_LORA_INVALID`。前処理を要求する制御LoRA（canny／pose／depth）との併用は`INPAINT_PREPROCESS_CONFLICT`。
- **LTXの形もMiniMax H3の形も、Gradio検証UI（「Edit（LTX）」「Edit（MiniMax H3）」タブ）とMCPの`submit_generate`から送れる**（どちらもマスク動画は利用者が用意する。バックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §12.2・[`MCP_SERVER_DESIGN.md`](../../../Docs/MCP_SERVER_DESIGN.md) D36・D52）。操作パネルでは、マスクはタイムラインの**部分フィルタ**の枠をAviUtl2本体に描かせて作る——その経路は[`BRIDGE_CONTRACT.md`](BRIDGE_CONTRACT.md) §4.24が正本。
- 送信例(AviUtl2フロントエンドが実際に組み立てる形。`webui/src/modes/edit/useInpaintForm.ts`の`buildRequest`)。まずLTX 2.3／2.5の形（従来）:

```json
{ "prompt": "green lawn", "width": 1280, "height": 768, "num_frames": 121,
  "frame_rate": 30.0, "seed": -1,
  "reference_video_id": "vid_...",
  "loras": [ {"name": "in-outpainting", "strength": 1.0} ],
  "inpaint": { "mask_video_id": "vid_...", "window_start_sec": 2.0,
               "blend_dilation_stage1": 5, "blend_dilation_stage2": 2 } }
```

  - **`blend_dilation_*`は既定値のままでも常に送る**（画面の数字と送った値が食い違う経路を作らないため。オーナー裁定）。加速系フィールドの「既定なら鍵ごと出さない」規約とは逆向きなので注意。

- MiniMax H3の形（2026-11-12から。`constraints.inpaint`があるとき。例は1920×1080の素材・30fpsのプロジェクト）:

```json
{ "prompt": "green lawn", "width": 1920, "height": 1088, "num_frames": 73,
  "frame_rate": 24, "seed": -1,
  "num_inference_steps": 20, "shift_video": 12, "shift_audio": 3,
  "inpaint": { "mask_video_id": "vid_...", "source_video_id": "vid_...",
               "window_start_sec": 2.0, "audio_strength": 0.5,
               "blend_dilation_stage1": 1 } }
```

  - **`width`/`height`は元の実寸を32の倍数へ切り上げた値**（1920×1080 → 1920×1088）。寸法がまだ分からない0は0のまま残し、操作パネルの「寸法が不明」の理由でGenerateを止める。
  - **`num_frames`は24fpsでの枚数で17n+5（22〜345）、`frame_rate`は24固定**。窓の換算と席の値は`DEVLOG.md` §169.3。
  - **`reference_video_id`・制御LoRA`in-outpainting`・`blend_dilation_stage2`は送らない**。`loras`はプロンプトのLoRAタグがあるときだけ付け、無ければ鍵ごと省く（LoRAの音声の強度を受けない系統では`audio_strength`を落とす）。
  - **`window_start_sec`はLTXと同じく送る**。元動画はリボンの範囲でトリムして上げるので、部分フィルタがクリップの頭に無い限り0にならない。アプリが元動画をここから24fpsで切り出し、エンジンは切り出した窓の先頭から見る。
  - **`audio_strength`と`blend_dilation_stage1`は既定値のままでも常に送る**（LTXの`blend_dilation_*`と同じ理由）。サンプリングの3項目（`num_inference_steps`・`shift_video`・`shift_audio`）は配信があるときだけ3つとも送る（画角拡張のH3と同じ）。

**凍結制約(緩和禁止)**:

- LTXの規則: width/height ÷64、num_frames 8n+1、distilled=8step/CFG=1.0。系統ごとの値は`GET /models`の`constraints`(§3.5)。
- 参照動画ジョブは width/height が**128の倍数**必須。
- 尺上限: 20秒(481f)@24fps。

### 5.2 GenerateChainRequest(`api/models.py::GenerateChainRequest`)

> **LTX系では、H3専用のフィールドが422になる。一覧はバックエンド仕様書§6.10(f)。** LTX 2.5で従来から断られるのは`pipeline`(`"distilled"`以外)／`vae_mode`(`"default"`以外)で、いずれも**既定値と違うときだけ**エラーコード`FEATURE_UNSUPPORTED`(422)になり、**最初の1件だけ**が名指しされる。判定はジョブ作成前・素材の404より先。**`source_video`と`source_audio`は2026-08-23に、`loras`と`reference_video_id`(および2つの強度)は2026-08-24に、`keep_resident`と`attention_backend`は2026-08-25に、`retake`と`end_source`は2026-08-26に、**`nag_enabled`(と`negative_prompt`／`nag_scale`／`nag_tau`／`nag_alpha`／`neg_method`／`vsf_scale`)は2026-08-30に**422や「無視」を抜けて動作側へ移った**ので、V2V継続・A2V・長尺A2V(複数クリップ)・Singleタブの`stage2_window="full_length"`・スタイルLoRA・IC-LoRA(クリップ別の参照窓＝長尺IC-LoRAを含む)・撮り直し・素材（末尾）はいずれもLTX 2.5で通る。ネガティブプロンプト(NAG／VSF)も含めてLTX 2.5で通る。**この2個はいずれも連結生成のモードではなく、エンジンが持っていない機能を指すフィールドである**——**`POST /generate/chain`のスキーマが表現できるモードは、2026-08-26から全部LTX 2.5でも通る**(**オーナーの目視ゲートG8も2026-08-30に合格した**。バックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §78.14)。**参照動画を添えるときは`width`/`height`が128の倍数であること**(系統に依存しない既存の検査)、**`depth-control`を2クリップ以上で使うと422**(`LORA_DEPTH_CHAIN_UNSUPPORTED`)という制約も従来どおり効く。**フィールドの4分類表(件数も)の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.10(f)** で、先回りのグレーアウトに使う機能名は`GET /models`の`unsupported_features`(§3.5)から取る。**連結生成では1本の`negative_prompt`が全クリップ・全ステージに効く**(この意味づけはLTX 2.3と同じである)。
>
> **逆向きの422も連結生成側にある**(2026-09-03。バックエンド台帳§3-114)。`keep_resident_embeddings`(埋め込み処理器のジョブ間常駐)は**LTX 2.5専用**で、**LTX 2.3で既定以外にすると`FEATURE_UNSUPPORTED`(422)になる**——単発生成とまったく同じ扱いである(§5.1の注記)。連結生成では1つの設定がチェーン全体に効き、埋め込み処理器の構築は**ジョブあたり1回**なので、節約されるのは**次のジョブの構築**であって、チェーンの内側ではない。

共通: width/height/crop_output/frame_rate/guidance_scale/seed/pipeline は上の LTX の制約と同じ。連結の数値の検査も系統ごとの規則で行う（LTX は縦横 64 の倍数・8n+1・distilled は 8 ステップ固定、H3 は[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2b (h)）。加えて:

| フィールド | 型/既定 | 制約 |
|---|---|---|
| `prompt` | str(必須) | 全体共通プロンプト(上限なし。**LTX 2.3／2.5 の Retake のみ空文字列 `""` を許容**し、それ以外は1文字以上必須。**MiniMax H3 は Retake を含む連結の全機能で必須**であり、いずれかのクリップの合成プロンプトが空・空白のみだと422 `VALIDATION_ERROR`。2026-12-21)。**クリップごとのプロンプト`clips[].prompt`は、これの後ろへ追記される**——各クリップのStage-1(半解像度で全体の動きを作る第1段階)は、両端の空白を除いた共通と個別を半角スペース1つで結んだ文字列で条件付けされる。個別が未指定・空文字列・空白だけのクリップは、共通だけになる。**Stage-2(全解像度へ仕上げ直す第2段階)は全部の窓が共通だけを使い、個別は入らない**ので、全体に効かせたい画風・質感はここに書き、クリップごとの場面は個別に書く(クリップ0に個別を書いても共通は消えない)。共通と個別を結んだ文字列にも文字数の上限は無い(LTXは1,024トークンを超えた分を黙って切り捨てる)。`GET /jobs`の`request.prompt`は共通のままで、個別は足されない。操作パネル・Gradio・Dynamic Prompts ON 時のサーバーが`<lora:名前:強さ>`のタグを`loras`へ変換するのもこの欄だけ（クリップの個別プロンプトおよびネガティブプロンプト内の`<lora:...>`は適用せず除去のみ。§5.3）。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2の補足「チェーンのプロンプトの効き方」 |
| `overlap_frames` | int `3` | 1-8。クリップ間の重なり |
| `overlap_strength` | float `0.5` | 0.0-1.0。つなぎ目ブレンド強度 |
| `clips` | list(必須) | **1-24本**(2026-07-14に8本から拡張)。`source_video`/`source_audio`/`reference_video_id`/`retake`/`end_source`のいずれも無ければ最低2本 |
| `source_video` | `{video_id, context_frames}` \| null | V2V継続（冒頭動画＝start source）。`context_frames`の規則は系統ごと（下記**SourceVideoSpec**） |
| `end_source` | `{video_id, image_id, context_frames, strength}` \| null | End source（素材（末尾）、2026-08-16追加。台帳[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-82）。**添付した動画・静止画へ繋がる動画を生成する**。`video_id`と`image_id`はどちらか一方（静止画はサーバー側で無音動画へ変換され、以降は1本の経路になる）。**`clips`が1本のときと2本以上のときで挙動が変わる**（1本＝窓内モード／2本以上＝逆順Chained。どちらも出力尺はクリップ合計／旧方式`internal_segment`は到達不能）。`strength`は2026-08-18追加。**LTX 2.5でも2026-08-26から使える**（モード判定・受理範囲・`metadata.json`の`end_source`ブロックはLTX 2.3と同一。**ただし推奨外の逆順Chainedは、LTX 2.5では音声の継ぎ目がさらに悪くなる**——下記**EndSourceSpec**の「エンジン系統による違い」を参照）。詳細は下記**EndSourceSpec** |
| `source_audio` | `{audio_id}` \| null | A2V（音声から動画を生成する機能）。source_videoと排他。**クリップ1〜24本**（2026-08-10に「clips=1本限定」を撤廃。台帳[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-74。記録当時は`PENDING_TASKS.md` §1-16で、2026-08-10のテーマ完結でクローズ移設）。連結タイムライン全体に対して**音声を1本だけ**添付し、各クリップが担当する音声潜在窓はサーバーが自動で割り当てる（`chain_math.audio_segment_windows`）。**クライアント側で音声を分割する必要はない**（分割ファイルを作らないのがフロントエンドの仕様でもある）。**LTX 2.3／2.5専用。MiniMax H3は断る**（422 `FEATURE_UNSUPPORTED`・機能名`a2v`。H3の連結の音声は各クリップの`source_audio`で送る——下記**ChainClip**） |
| `loras` | list `[]` | 2026-07-03解禁・2026-07-11に全面解禁。登録済みLoRA名参照(§5.3)。チェーン全クリップ・全ステージに一律適用(クリップ別の強さ指定は無い)。**2026-08-02、`LoraSpec`へ`audio_strength`追加**(§5.3参照) |
| `chunked_upsample` | bool `false` | チャンク化アップサンプル(halo overlap＋CPU offload)へのopt-in。既定`false`=旧来の一括アップサンプル(VRAM消費が総尺に比例)。長尺/高解像度chainを16GBに収めるための2026-07-14追加機能 |
| `reference_video_id` | str \| null | 制御LoRA用参照動画(§5.1と同義、2026-07-11にchainへ解禁・alphaスコープ)。**loras必須・source_videoと排他**。**2026-08-11、「clips=1本限定」を撤廃し1〜24クリップへ拡張**(長尺IC-LoRA。台帳[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-78。記録当時は`PENDING_TASKS.md` §1-15)。長い参照動画を1本だけ添付すると、各クリップが担当する区間をサーバーが`chain_math.video_segment_windows`で自動的に切り出し、stage-1(低解像度で全体の動きを作る第1段階)にのみ注入する(stage-2には入らずVRAM天井は不変)。参照が生成の尺より短ければ、足りない分は参照なしで生成される(エラーにしない)。**`depth-control`のみ2クリップ以上で例外的に422**(`LORA_DEPTH_CHAIN_UNSUPPORTED`、§2)——深度前処理が全編一括設計でメモリに載らないため。フロント側は選択アダプタの`preprocess`(§3.6)が`"depth"`かどうかでチェーン2クリップ以上の組み合わせを先回りブロックする |
| `conditioning_attention_strength` | float \| null | 0.0-1.0、loras必須(§5.1と同義) |
| `reference_video_strength` | float \| null | 0.0-1.0、loras必須(§5.1と同義) |
| `negative_prompt` | str `""` | §5.1と同義。**2026-07-28、NAG経由で条件付き解禁** |
| `nag_enabled` | bool `false` | §5.1と同義(2026-07-28追加)。**MiniMax H3の連結(Retakeを含む)も`neg_method="vsf"`のときだけ受ける**(2026-11-09。負のプロンプトはジョブで1本で全クリップに効く) |
| `nag_scale` | float `11.0` | §5.1と同義(2026-07-28追加) |
| `nag_tau` | float `2.5` | §5.1と同義(2026-07-28追加) |
| `nag_alpha` | float `0.25` | §5.1と同義(2026-07-28追加) |
| `neg_method` | `"nag"` \| `"vsf"` `"nag"` | §5.1と同義(2026-07-29追加)。MiniMax H3は`"vsf"`だけ(`"nag"`は単発と同じ422 `nag`) |
| `vsf_scale` | float `1.5` | §5.1と同義(2026-07-29追加)。MiniMax H3も同じ値(§5.1) |
| `attention_backend` | `"sdpa"` \| `"sage"` `"sage"` | §5.1と同義(2026-07-31追加)。チェーン全クリップ・全ステージに一律適用される。**LTX 2.5でも2026-08-25から使える**——エンジンはクリップごと・タイルごとに変換器を組み直すが、その**組み直しのたびに前のぶんを剥がして貼り直す**ので、エコー`attention_used`は**チェーン全体の畳み込み**（どこか1回でも降格すれば`"sage->sdpa"`）になる。実測は1280×768・2クリップ×121フレームで119.5秒→108.5秒＝**1.1017倍**(同 §77.5) |
| `fused_gguf_dequant_kernel` | bool `true` | §5.1と同義(2026-08-04追加)。チェーン全クリップ・全ステージに一律適用される |
| `vae_mode` | `"default"` \| `"prune_vaed"` `"default"` | §5.1と同義(2026-07-31追加・2026-08-05から実機能)。連結生成でも全クリップ・全ステージの復号に一律で効く |
| `keep_resident` | bool `false` | §5.1と同義(2026-08-03追加)。`to_clip_request`経由で各クリップへ転記される。チェーンはジョブ内で既に骨格を償却しているため、効くのは**次のジョブ**からである。**LTX 2.5では2026-08-25から使えるが別実装**(テキストエンコーダの状態辞書のみ・増分は実測7.68GiB)で、連結生成でも1つの設定がチェーン全体に効き、構築はジョブあたり1回だけ。実測では2本目の連結生成が35.17秒→30.13秒(同 §76.5) |
| `embed_mp4_metadata` | bool `true` | §5.1と同義(2026-09-24追加)。連結生成では完成した連結動画(`output.mp4`)に書き込む。`to_clip_request`経由で各クリップの記録へも転記される |
| `dynamic_prompts_enabled` | bool `false` | §5.1と同義（**2026-12-06追加・全ベースモデル共通**）。共通 `prompt` はチェーン全体で 1 回展開、各 `clips[].prompt` はクリップ別に、`negative_prompt` はチェーン全体で独立展開（§3.13） |
| `dynamic_prompts_link_seed` | bool `false` | §5.1と同義（**2026-12-06追加・全ベースモデル共通**） |
| `dynamic_prompts_write_template` | bool `true` | §5.1と同義（**2026-12-06追加・全ベースモデル共通**）。`metadata.json` の `dynamic_prompts` に `clip_prompt_templates` も併記する |
| `keep_resident_embeddings` | bool `false` | §5.1と同義(2026-09-03追加・**LTX 2.5専用**)。`to_clip_request`経由で各クリップへ転記される。連結生成でも1つの設定がチェーン全体に効き、**埋め込み処理器の構築はジョブあたり1回**なので、効くのは`keep_resident`と同じく**次のジョブ**からである。**LTX 2.3で既定以外にすると422**になる点も単発生成と同じ。実測はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §92 |
| `vram16_mode` | bool \| null `null` | **MiniMax H3 の連結だけが使う**(2026-10-29、台帳§1-106)。意味と送信規約は§5.1と同義。LTX は`true`を422で断る(`unsupported_features`に`vram16_mode`)。操作パネルは`accelerationRequestFields`で単発と同じ規則(`false`のときだけ送る)で載せる |
| `pi_h3` | `"off"` \| `"4steps"` \| `"2steps"` \| `"v15_4steps"` \| `"v15_2steps"` `"off"` | **MiniMax H3 の連結・V2V・Retake が使う**(2026-11-23。v1.5 の 2 つは 2026-12-12)。意味と送信規約は§5.1と同義で、1つの選択が全クリップに効く。有効のあいだ操作パネルは`num_inference_steps`・`shift_video`・`shift_audio`を送らない。LTX は`"off"`以外を422で断る(`unsupported_features`に`pi_h3`) |
| `sol_vae` | bool `false` | **MiniMax H3 の連結・V2V・Retake が使う**(2026-11-24)。意味と送信規約は§5.1と同義で、連結の 1 回の復号に効く(大きさはつないだあとの動画で数える)。`pi_h3`(`"off"`以外)との同時指定は 422。LTX は`true`を422で断る(`unsupported_features`に`sol_vae`) |
| `keep_reference_latents` | bool `false` | **MiniMax H3 の連結が使う**(2026-11-24)。意味と送信規約は§5.1と同義で、連結の全体が 1 つのジョブとして働く(後ろのクリップは、前のクリップで符号化した同じ参照の潜在を使い回す)。LTX は`true`を422で断る(`unsupported_features`に`keep_reference_latents`) |
| `keep_text_conditioning` | bool `false` | **MiniMax H3・LTX 2.3・LTX 2.5 の連結が使う**(2026-11-25)。意味と送信規約は§5.1と同義で、連結の全体が 1 つのジョブとして働く。MiniMax H3 と LTX 2.3 は、入力が同じクリップ(LTX 2.3 は文字列)ごとに、前のクリップや前のジョブの条件付けを使い回す(MiniMax H3 の Negative は最初のクリップで引く)。LTX 2.5 は、全クリップと Negative のプロンプトの並びの全体が前のジョブと同じときだけ使い回す |
| `spark_h3`・`spark_h3_topk_ratio`・`spark_h3_full_steps` | bool `false`・float `0.2`・int `2` | **MiniMax H3 の連結・V2V・Retake が使う**(2026-11-26)。意味と送信規約は§5.1と同義(3 つまとめて、Spark-H3 が「Spark-H3」のときだけ)。フル演算のステップ数は、クリップごとに 0 から数え直す。LTX は`spark_h3: true`を422で断る(`unsupported_features`に`spark_h3`) |
| `te_combined_read` | bool `false` | **MiniMax H3 の連結が使う**(2026-11-28)。意味と送信規約は§5.1と同義。1 本目のクリップの番で、全クリップのプロンプトとネガティブプロンプトをまとめて処理し、2 本目以降の番ではテキストエンコーダーを組まない(生成結果は変わらない)。参照素材がまったく同じクリップどうしは、出力が変わらない条件のときだけ、参照素材の部分の計算を 1 回にする。記録は`h3.phases.clips[0].encode.te_combined`。LTX は`true`を422で断る(`unsupported_features`に`te_combined_read`) |
| `latent_anchor` | `LatentAnchorSpec` \| null `null` | **MiniMax H3 の連結が使う**(2026-12-10、台帳1-308)。Clip 2 以降の新しい映像の潜在を、チャンネルごとに Clip 1 の基準区間の色調(平均と標準偏差)へ寄せる補正(Latent anchor)。補正した潜在は出力にも次のクリップへの引き継ぎにも使う。**API の既定はオフ**(`null`・省略)で、**操作パネルの既定はオン**——配信(`constraints.chain.latent_anchor`、§3.5)があり、見出しのチェックがオンで、使える(`pi_h3`が`"off"`・クリップ2本以上。冒頭動画があってもよい〔2026-12-14、裁定 120〕)ときだけ、6つの値を全部明示したオブジェクトを**要求のいちばん後ろの鍵**として載せ、それ以外は鍵ごと送らない。`retake`・`pi_h3`(`"off"`以外)・クリップ1本との同時指定は422 `VALIDATION_ERROR`(`source_video`とは同時に指定できる。V2V のクリップ1本はクリップ1本の422)。LTX は`null`以外を422 `FEATURE_UNSUPPORTED`で断る(`unsupported_features`には載らない)。詳細は下記**LatentAnchorSpec** |
| `num_inference_steps` | int `8` | LTX でも従来どおり。MiniMax H3 の連結では`constraints.sampling`の範囲で効き(2026-10-29)、操作パネルは`constraints.sampling`があれば常に送る |
| `shift_video`・`shift_audio` | float \| null `null` | **MiniMax H3 の連結だけが使う**(2026-10-29)。§5.1と同義(`constraints.sampling`の範囲) |
| `overlap_pixel_frames` | int \| null `null` | **MiniMax H3 の連結が使う**(2026-12-23、台帳4-44)。クリップ間の重なりのフレーム数で、`5`・`22`・`39`(`null`・省略はサーバーが22を書き戻す)。それ以外は422 `VALIDATION_ERROR`。`retake`と同時に指定できるのは22だけ。**下の`overlap_frames`(LTX の潜在フレーム)とは単位が違う別の欄**である。操作パネルは`constraints.chain`(§3.5)があるときだけ、既定の22のときも値を明示して送る(Retake の画面からは送らない)。LTX は`null`以外を422 `FEATURE_UNSUPPORTED`で断る(`unsupported_features`には載らない)。クリップに要る長さと出力の長さは[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2b (h) |
| `overlap_frames`・`overlap_strength`・`stage2_window`・`chunked_upsample` | — | MiniMax H3 では**送らない**(重なりは上の`overlap_pixel_frames`で決め、Stage 2 は無い。送っても無視される。詳細は[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2b (h))。LTX では従来どおり |
| `stage2_window` | `"standard"` \| `"high_resolution"` \| `"full_length"` \| `"w25"`〜`"w61"`(3刻みの13名) `"standard"` | Stage-2のクリップ長(潜在フレーム数)プリセット(2026-08-10追加、2026-08-12に`full_length`を、2026-09-25に`w25`〜`w61`を追加。全16名)。`standard`=潜在22(既定)、`high_resolution`=潜在19。**`w25`〜`w61`は名前の数字が潜在フレーム数で、送り＝窓−4・重なり4の多タイル用**(数値の正本はバックエンド`chain_math.py`の`STAGE2_WINDOW_PRESETS`、記録は同[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §116)。48fpsでは送りが奇数の窓(`w25`・`w31`…`w61`)は多タイル構成の大半が音声整合の422になる(同§116.4)。**`full_length`=潜在61(=481フレーム相当)・タイル数は必ず1**。Retake(`retake`、下記)の窓上限に連動し、上限は8×潜在フレーム数−7(`chain_math.retake_max_window_px(v_tile)`。`standard`=169、`high_resolution`=145、`w61`=481)。`full_length`指定時は**クリップ数1・`source_audio`必須**の2条件をAPI層が422で強制する(`source_video`・`retake`との排他は既存のペア排他制約が先に効くため、`full_length`固有のチェックとしては到達しない)。快適上限は`limits.spill_free_frames`(単発生成用の実測テーブル)側で判定され、Singleの既存の警告帯(琥珀色バナー)がそのまま実態に一致する。Single・Batchのa2vリクエストビルダーが常にこの値を固定送出し、Chained・Retakeのフォームには選択肢として出さない(フォームに出るのは`full_length`を除く15名) |
| `retake` | `RetakeSpec` \| null | Retake(選択範囲の撮り直し、2026-08-10追加)。`{video_id, window_start_sec, head_px=25, tail_px=24, regenerate_audio=true, audio_strength=null}`(`audio_strength`は2026-11-08追加。MiniMax H3専用。系統ごとの規則は下の**RetakeSpec**)。窓長の正は`clips[0].num_frames`(LTXは8n+1、73〜上限。上限は`stage2_window`に連動し、8×潜在フレーム数−7)。`source_video`・`source_audio`・`reference_video_id`・`clips[0].conditioning_images`・`clips[0].references`(2026-11-08追加)と排他。`clips`はちょうど1本必須。**プロンプトは系統で扱いが違う（2026-12-21）**: LTX 2.3／2.5 は空文字列 `""` を許容するが、MiniMax H3 は必須（空・空白のみは操作パネルで送信前ブロック・API 422 `VALIDATION_ERROR`）。**LTX 2.5でも2026-08-26から使える**——仕様（窓長の範囲・のりしろ・排他・`metadata.json`の`retake`ブロック）はエンジン系統に依存せず、LTX 2.3と同一である。**窓は121フレーム以上を推奨**（73フレームでは前後の帯25＋24を除くと自由に作り直せるのが24フレームしか残らず、出来上がりが元とほとんど変わらない。**LTX 2.3から引き継いだ性質**で2.5固有ではない）。**LTX 2.5でのオーナーの目視ゲートG8は2026-08-30に合格した**——AviUtl2の操作パネルからの実機生成で、プロンプトどおりに再生成されること・継ぎ目が分からないこと・「Picture and sound」で音声も生成されること・「Picture only (keep the original sound)」で音声はそのままであることの4点が確認されている（バックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) **§78.14**、実測は同 §78）。**スタイルLoRA（`loras`）は併用できる**（2026-09-02。撮り直しは1クリップのチェーンジョブなので、`loras`は元から素通しで受理される。フロントエンドが送るようになったのがこの日である）。**ただし制御系のIC-LoRAは使えない**——上記のとおり`retake`と`reference_video_id`は排他で、参照動画を送れないため`LORA_REQUIRES_REFERENCE`(422)になる。解禁は別テーマ（バックエンド[`PENDING_TASKS.md`](../../../Docs/PENDING_TASKS.md) §3-141）。記録は同[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-62-02・[`DEVLOG.md`](DEVLOG.md) §103 |

**ChainClip**(`api/models.py::ChainClip`): `{prompt(任意,共通の後ろへ追記), num_frames（LTX は 8n+1、MiniMax H3 は 17n+5）, conditioning_images, references, source_audio}`。`conditioning_images`は**どのクリップも持てる**(要素の形は§5.1と同じで、`frame_idx`はそのクリップの先頭から数える。前のクリップから引き継ぐ部分に当たる位置をサーバーがどう寄せるかは、バックエンド仕様書§6.2。操作パネルは、その部分の直後から後ろだけを送る。画面の決まりは[`KEYFRAME_TIMELINE_DESIGN_NOTES.md`](KEYFRAME_TIMELINE_DESIGN_NOTES.md) §5-1)。H3では`strength`を送らない(送ると422 `FEATURE_UNSUPPORTED`(`keyframe_strength`)。操作パネルはH3で強度のスライダーを隠し、`strength`を落として送る。バッチ i2v-long と、バッチChained: MiniMax H3(旧称 バッチ v2v-ref-long)の画像の行(冒頭素材の画像を`frame_idx` 0の1項としてクリップ0に載せる行。裁定 119)も、開始の時点の Chained の設定(`omitStartImageStrength`)に従って同じく落とす)。`references`(`[{kind, id, slot, max_sec}]` `[]`。2026-10-31追加・MiniMax H3専用)は**どのクリップも持てる**(要素の形は§5.1の`references`と同じ。そのクリップだけに効き、共通の参照は無い。LTX 2.3／2.5では422)。操作パネルはH3で`References`のチェックがオンのときだけ、使われるカードがあるクリップにだけ付けて送る(`transformer_role`が`"fl2va"`のときとLTXのときは送らない。`webui/src/modes/chained/ChainedScreen.tsx`の`buildSubmission`)。クリップカードのチェック「後続クリップにも同じ参照素材を使う」を入れたクリップより後ろのクリップには、そのクリップのカードの参照を同じ`id`で付けて送る(2026-11-24。`DEVLOG.md` §181)。`prompt`の挙動は上の`prompt`行とバックエンド仕様書§6.2。Retake使用時は`clips`がちょうど1本で、この`num_frames`がRetakeの窓長そのものになる。

| `ChainClip.source_audio`の欄(2026-11-09追加・MiniMax H3専用・台帳§1-120) | 型と既定 | 意味 |
|---|---|---|
| `audio_id` | str(必須・1文字以上) | `POST /upload/audio`(§3.11)のID |
| `strength` | float `0.5` | 0〜1。範囲と既定は`constraints.chain.source_audio`(§3.5) |
| `offset_frames` | int `0` | 0以上・上限なし。そのクリップの最初のフレームが音声の時間軸のどこにあるか(フレーム数) |

クリップごとのA2V(そのクリップの音声に口の動きを合わせる)。**どのクリップも持てる**(既定`null`)。`source_video`・`retake`との併用はスキーマの422、同じクリップの`references`との併用はサーバーは受ける。LTX 2.3／2.5では422 `FEATURE_UNSUPPORTED`(機能名`source_audio`)。開始位置の丸め・長さの検査・Strengthの意味・記録の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2b (h)の「クリップごとのA2V」。操作パネルは、長い音声を各クリップへ割り当てたときは全クリップに同じ`audio_id`と各クリップの開始位置`S_i`を、手で入れた音声には`0`を送る。送るのは`References`のチェックがオンで入力動画が無いときだけで、Audio to videoのカードが完了しているクリップにだけ`references`の後ろへ付け、A2Vを宣言したクリップの他の参照カードは送らない(`webui/src/modes/chained/ChainedScreen.tsx`の`buildSubmission`。判断は`DEVLOG.md` §166)。

**SourceVideoSpec**(`api/models.py::SourceVideoSpec`): `{video_id, context_frames}`(`context_frames`の既定は73)。`context_frames`の規則は系統ごとである(2026-11-02から)。スキーマ(全系統共通)が検査するのは145以下だけ。**LTX 2.3／2.5**は8n+1・25以上・`< clips[0].num_frames`(系統の規則。422の文言は従来どおり)。**MiniMax H3**は22・39・56・73(省略すると22を書き戻し、それ以外を明示すると422 `VALIDATION_ERROR`。2026-12-23から、台帳3-269)で、入力動画があればクリップは1〜24本・クリップ0は`context_frames`＋17フレーム以上になる。操作パネルはH3で、「冒頭動画」の「引き継ぎフレーム数」で選んだ値を、既定の22のときも明示して送る(範囲は`constraints.chain.source_video.context_frames`、§3.5)。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2の補足「連結の`source_video`（V2V）の`context_frames`の補足」と§6.2b (h)。

**RetakeSpec**(`api/models.py::RetakeSpec`): `{video_id, window_start_sec, head_px, tail_px, regenerate_audio, audio_strength}`。窓の長さは`clips[0].num_frames`ただ1つで決まり、クリップはちょうど1本。出力は窓まるごとで、タイムラインで元の動画に重ねる。規則は系統ごとである(2026-11-08から)。スキーマ(全系統共通)が検査するのは`head_px`9以上・`tail_px`8以上・`audio_strength`0〜1と排他だけで、のりしろの格子は系統の規則が検査する。**LTX 2.3／2.5**は窓が8n+1・73〜上限(上の行)、`head_px`8n+1・`tail_px`8の倍数(既定25／24)、プロンプト空文字列`""`許容、音声は`regenerate_audio`(`false`で元の波形を保つ)で、`audio_strength`を送ると422 `VALIDATION_ERROR`。**MiniMax H3**は窓が17n+5・73〜481(上限は`constraints.num_frames.max`)、縦横は32の倍数、fpsは24、プロンプト必須（空・空白のみは422 `VALIDATION_ERROR`）、のりしろは22だけ(省略するとサーバーが22を書き戻し、22以外を明示すると422)、`regenerate_audio=false`は422で、音声は`audio_strength`(0〜1。範囲・刻み・既定は`constraints.retake.audio_strength`。0で真ん中の音声を作り直し、1.0で元の波形のまま。頭と尾ののりしろの音声は常に固定)で決める。操作パネルはH3で`overlap_frames`・`overlap_strength`・`stage2_window`・`regenerate_audio`・`head_px`・`tail_px`を送らず、`retake.audio_strength`とサンプリングの3項目(`num_inference_steps`・`shift_video`・`shift_audio`)を送る(LTXは従来どおり`head_px`・`tail_px`を送らず、`overlap_*`と`regenerate_audio`を送る)。窓の下限は両系統とも`GET /config`の`limits.retake_window_min_frames`を読む。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2の補足「チェーンの`retake`（撮り直し）の系統ごとの規則の補足」と§6.2b (h)の「Retake」、操作パネルの判断は[`DEVLOG.md`](DEVLOG.md) §163。

**LatentAnchorSpec**(`api/models.py::LatentAnchorSpec`、2026-12-10追加・MiniMax H3専用・台帳1-308): `{strength, ramp_end_frame, anchor_start_frame, anchor_end_frame, cap_contrast_pct, cap_color_pct}`。6つとも任意で、`null`・省略はサーバー(`validate_chain`)がクリップの長さから決まる既定を書き戻す(`metadata.json`の`request.latent_anchor`には解決した値が残る)。フレームは1始まりで端を含む。スキーマが検査するのは静的な範囲(強さ0〜1、フレームは1以上、上限0〜100と0〜200)だけで、クリップの長さに依る範囲と衝突は`validate_chain`が検査する(違反は422 `VALIDATION_ERROR`、文は英語)。下の F は`clips[1:]`で最も短いクリップのフレーム数(クリップ1本なら`clips[0]`)、F1 は`clips[0].num_frames`、O はクリップ間の重なり(`overlap_pixel_frames`。既定22)、C は入力動画から引き継ぐフレーム数(`source_video.context_frames`。既定22)。

| 欄 | 型と範囲(サーバー) | 既定 | 操作パネル(Chained の「Latent anchor」) |
|---|---|---|---|
| `strength` | 数、0〜1 | 1.0 | 「補正の強さ」。スライダーの刻みは配信の`step`(0.1)。打ち込んだ値は範囲に収めるだけで、0.1には丸めない |
| `ramp_end_frame` | 整数、[O+1, max(O+1, F−O)] | 70をこの範囲に収めた値 | 「なじませ区間」。補正の強さが最大になるフレーム(O+1＝ランプなし)。0〜Fのスライダーと数値で、つまみを離したとき(数値はEnter・フォーカスが外れたとき)に寄せた値を送る: O以下→O+1、F−O以上→F−O、それ以外はその値を含む潜在の最初のフレーム(73→70、70→70)。矢印・上下ボタンで1つ上げたときは次の潜在の最初のフレーム(71→74)。F−OがO+1に届かない(Oが22ならF＝39)ならO+1に固定して灰色 |
| `anchor_start_frame` | 整数、17m+1(1・18・35…)、F1以内 | 1 | 「色調の基準区間」の左のつまみ(境目＋1) |
| `anchor_end_frame` | 整数、17の倍数かF1、F1以内。長さ(終点−開始+1)51以上。**F1<56なら[1, F1]だけ**。V2V では C より後ろ | F1 | 同じく右のつまみ(境目)。つまみは境目の列[0, 17, …, 17a, F1]の上を動き、幅はフレームで51以上を保つ。右端は「最終フレーム」で、Clip 1 の長さに追従する。F1<56なら[1, F1]に固定して灰色 |
| `cap_contrast_pct` | 整数、0〜100 | 20 | 「補正の上限」の「濃さ」(%。コントラスト・彩度の倍率を1/(1+p)〜1+p、p＝値/100に収める)。整数に丸めて範囲に収める |
| `cap_color_pct` | 整数、0〜200 | 100 | 同じく「色味」(%。明るさ・色合いの平均のずれを Clip 1 の標準偏差の値/100倍までに収める)。同上 |

- **配信の読み方(`constraints.chain.latent_anchor`、§3.5)**: 形は`{strength: {min, max, step, default}, cap_contrast_pct: {…}, cap_color_pct: {…}, ramp_end_frame: {min, default, max_margin}, anchor_window: {step, min_frames, fixed_below}, formula_version}`で、MiniMax H3 の値は`strength` 0〜1・刻み0.1・既定1、`cap_contrast_pct` 0〜100・1・20、`cap_color_pct` 0〜200・1・100、`ramp_end_frame` `{min: 23, default: 70, max_margin: 22}`(上限は`max(min, F − max_margin)`、既定はその範囲に収めて使う)、`anchor_window` `{step: 17, min_frames: 51, fixed_below: 56}`、`formula_version` 1(形の正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2b (e))。操作パネルは`shell/generationConstraints.ts`の`flattenChain`で`chain.latentAnchor`(`modes/chained/latentAnchor.ts`の`LatentAnchorRules`)へ写し、**鍵があることだけで**アコーディオンを出す。鍵の無い LTX と古いサーバーでは出さず、`latent_anchor`も送らない(古いサーバーに「オン」と見えて効かない、を防ぐ)。範囲・既定・17・51・56 はこの配信から読む。配信の`ramp_end_frame`の23と22は重なりが22のときの値なので、操作パネルは下限と余白を選んだ重なりから求める(`latentAnchorRulesForOverlap`。2026-12-23)。操作パネルが自分で持つのは H3 の潜在の形(17フレームが潜在5個で、最初の潜在が1フレーム、残りの4個が4フレームずつ)だけである(フレームと潜在の写像はバックエンドの`h3_chain_math.py`と同じ表で試験する)。`formula_version`は写すが、画面では使わない。
- **使えないとき**: 操作パネルは、サーバーの衝突の順のうち Chained の画面から来るもの(`pi_h3`が`"off"`以外〔v1.0・v1.5 のどちらも。2026-12-12〕 → クリップ1本。冒頭動画は、2026-12-14 から衝突ではない〔裁定 120〕)を送る前に判定し、当たればチェックを外した表示で灰色にし、理由をアコーディオンの中の最上段に1行の文字で出して(ホバーではない。チェックボックスの`aria-describedby`はこの行を指す。`DEVLOG.md` §195)、鍵を送らない(retake は Chained の画面から来ない)。利用者の値は残し、条件が解けたら戻す。
- **クリップの長さが変わったとき**: 送る値を範囲に収める(なじませ区間は上の寄せ方で F−O まで、基準区間は終点が F1 を超えたら最終フレームへ、開始は長さ51を保てる最大の境目へ。例: 243フレームで188〜238を選んでから Clip 1 を226フレームにすると171〜226)。冒頭動画があるとき(バッチChained: MiniMax H3 で冒頭動画をスキャンしてあるときも)は、終点が引き継ぐ C フレームの中にあれば、その後ろの最初の境目へ移す(2026-12-23)。クリップ間の重なりや引き継ぎフレーム数を変えたときも同じに収め直す。利用者の値そのものは残すので、長さや値を戻すと戻る。
- **ベースモデルの切り替え**: 値を既定に戻す(チェックはオン、区間は Clip 1 の全体)。値は保存しない(Chained のほかの設定と同じ)。
- **強さ0・上限が両方0**: 操作パネルも送る。サーバーは受けて、出力は補正なしと同じになり、`h3.latent_anchor.applied`が`false`になる。
- **バッチ**: MiniMax H3 ではバッチ i2v-long を出さない(裁定 119)。バッチChained: MiniMax H3(旧称 バッチ v2v-ref-long)は Chained の`buildRequest()`を雛形に写し、どの行(冒頭素材が動画の行〔`source_video`を付ける行〕・画像の行〔クリップ0に画像を載せる行。サーバーはクリップ0の画像との同時指定を受ける〕・冒頭素材の無い行)にも、Chained の画面が作ったとおりに`latent_anchor`を送る(2026-12-14、裁定 120)。Chained の画面に冒頭動画があっても同じ。
- **V2V(冒頭動画があるとき)**: 送る基準区間は、操作パネルのスライダーのとおり(1から選べる)。Clip 1 の先頭の C フレームは入力動画の末尾そのものなので、サーバーが統計を取る潜在の区間をその後ろから始める(2026-12-14、裁定 120。C が22なら潜在の7から)。そのため、実際に使う区間は51フレームより短くなりうる(例: C が22なら、1〜51 → フレーム23〜51)。終点が C 以内の区間は422 `VALIDATION_ERROR`で、操作パネルは送る前に終点を移す(上の「クリップの長さが変わったとき」)。画面には出さず、README にだけ書く。
- **記録**: `metadata.json`の`h3.latent_anchor`(連結の全体。設定・基準区間〔`anchor_frames`は解決した値、`anchor_latents`は統計を実際に取った潜在の区間で、V2V では始まりが引き継いだフレームの後ろ〕・Clip 1 の統計・`applied`)と、Clip 2 以降の`h3.clips[i].latent_anchor`(クリップごとの実際の値と、上限が効いたかどうか)・`raw_latents_sha256`。すべての連結のジョブ(LTX を含む)の`request`に`"latent_anchor"`の鍵が入る(使わないジョブは`null`)。形の正本はバックエンド仕様書 §6.6。
- 正本: 契約はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2・§6.2b (o)、仕組みと裁定は[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 117・裁定 120・§6.13、画面の作りは[`DEVLOG.md`](DEVLOG.md) §194・§198。

**EndSourceSpec**(`api/models.py::EndSourceSpec`): **`clips`の本数と`source_video`（冒頭動画）の有無で挙動が4つに分かれる**（2026-08-17に窓内モード追加、2026-08-18に逆順Chained追加、2026-09-07にブリッジモード追加）。判定は`chain_math.compute_chain_layout`が1箇所で行い、`metadata.json`の`end_source.mode`として公開する（リクエスト側にモードを指定するフィールドは無い）。フロントエンドが使うのは**窓内モード（クリップ1本）**・**逆順Chained（クリップ2本以上で冒頭動画なし）**・**ブリッジモード（クリップ2本以上で冒頭動画あり）**の3つで、**旧方式（`internal_segment`）はAPIから到達不能な死蔵コード**である（後方互換とテスト・切り戻し専用の内部引数`end_source_mode_override`でのみ選べる。通常のリクエストでは絶対に選ばれない）。**素材（末尾）だけを使うときの推奨は窓内モード（クリップ1本）のみ**（2026-08-18のオーナー裁定）。逆順Chained（クリップ2本以上で冒頭動画なし）は受理されるが推奨外で、クリップの境目・末尾（錨直前）に品質劣化が出ることがあり、これは仕様として許容している（詳細は本節末尾）。**冒頭動画を併用するブリッジモードはこの裁定の対象外**で、用途の違う別のモードである。

| | **窓内モード（クリップ1本）＝推奨** | **逆順Chained（クリップ2本以上・冒頭動画なし）＝受理される（推奨外、2026-08-18〜）** | **ブリッジモード（クリップ2本以上・冒頭動画あり、2026-09-07〜）** | **旧方式（`internal_segment`）＝死蔵・到達不能** |
|---|---|---|---|---|
| 凍結フレームの置き場所 | **クリップ自身の末尾**（生成される窓の内側） | **最終クリップの末尾**（生成される窓の内側） | **最終クリップの末尾**（生成される窓の内側） | クリップ列の後ろに継ぎ足す内部区画 |
| 出力長 | **変わらない**（＝クリップの`num_frames`そのもの） | **変わらない**（＝クリップ合計） | **変わらない**（＝クリップ合計から冒頭動画の凍結分を引いた長さ。`source_video`併用時の通常の規則） | クリップ合計＋`context_frames` |
| 生成順 | クリップ1本を1つの窓として生成 | **タイムラインの逆順**（最終クリップから先に生成し、過去側へリレーする） | **タイムライン順**（普通の正順チェーンと同じ。最終クリップだけが両側で条件付けされる） | タイムライン順（内部区画は最後） |
| 生成結果 | 素材へ自然に到達する（意味論的に近い素材の場合） | 機構としては成立（実機ゲートM1〜M7全PASS）。**オーナー目視・試聴済み**——クリップの境目・末尾にモーフが出ることがあり、品質劣化として仕様上許容（推奨外） | 継ぎ目はすべて正順チェーンと同じ。**2つの素材の内容が離れていると最終クリップの中でクロスフェードやモーフになるが、仕様として許容**（2026-09-07のオーナー裁定で一括受容。実験的な機能という位置づけ） | 素材へクロスフェードする既知問題 |
| UIからの到達 | Chainedタブの「素材（末尾）」カード | 同カード＋クリップを2本以上に増やす | 同カード＋「冒頭動画」に動画を入れ、クリップを2本以上に増やす | 到達不可 |

**窓内モード**では、素材の先頭フレームがクリップ自身の末尾フレームとして凍結され、stage-1の**1つのデノイズ窓**の中に素材が同居する。注意機構から全区間に見えるので、生成は最初から素材へ向かって進む。凍結分は出力の内側にあるため**出力の長さは伸びない**。実装と実機実験（4ラウンド20ジョブ）の正本はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §61である。

**逆順Chained**（`"reverse"`、2026-08-18追加。第2段階・バッチ2）は、複数クリップへEnd sourceを拡張する方式である。stage-1のみを依存順（タイムライン末尾から先頭へ）に生成し、各セグメントは自分より未来側のセグメントの頭を「のりしろ」として自分の尾に凍結する——正順Chainedの頭凍結（前のセグメントの尾を自分の頭に凍結）を鏡写しにした形で、**新しい凍結機構は増やしていない**（既存の`freeze_mask_values`が`tail_mask_value=None`のとき自動的に鏡写しソフト凍結になる仕組みをそのまま使う）。生成し終えた各セグメントの潜在は連結してから、既存の一括Stage-2へそのまま渡す（Stage-2は無改修）。設計の詳細はバックエンド[`CHAIN_STAGE2_RESEARCH_NOTES.md`](../../../Docs/CHAIN_STAGE2_RESEARCH_NOTES.md) §11、実装・機械検証・実機ゲートM1〜M7の正本は同[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §64である。

**ブリッジモード**（`"bridge"`、2026-09-07追加）は、**冒頭動画と素材（末尾）を両方指定したクリップ2本以上**のときのモードである。クリップは**普通の正順チェーンとまったく同じ順序・同じ表**で生成され（`seg_generation_order`は先頭から順、`seg_head_source`は1つ前のクリップ、`seg_tail_source`は全クリップとも`null`）、**最終クリップだけが両側で条件付けされる**（頭＝1つ前のクリップからののりしろ、尾＝素材（末尾）の末尾の凍結フレーム）。つまり**遡って生成する継ぎ目を1つも作らない**ので、継ぎ目の性質は通常のChainedと同じである。想定する用途は**内容の似ている2本の動画の間の欠落区間を補完すること**で、2本の内容が離れていると最終クリップの中でクロスフェードや不自然なモーフになるが、**これは仕様として許容している**（2026-09-07のオーナー裁定）。**したがってフロントエンドは、このモードでは素材（末尾）由来の品質警告も遡り生成のヒントも出さない。**`metadata.json`の`end_source.mode`は`"bridge"`で、`generation_order`・`stage1_order`はどちらも正順の並びになる。実装・機械検証・実機ゲートの正本はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §102、設計の理由は同[`CHAIN_STAGE2_RESEARCH_NOTES.md`](../../../Docs/CHAIN_STAGE2_RESEARCH_NOTES.md) §11の【2026-09-07】の項である。

- **意味拡張1: `overlap_frames`（既存フィールド）**: 逆順Chainedの継ぎ目（セグメント間で共有される重なり潜在）の幅そのものとして使われる。窓内モードでは従来どおり`overlap_frames >= 2`が必須だが、**逆順Chainedとブリッジモードはこの下限を免除され`overlap_frames = 1`が合法になる**（内部区画を追加しないため音声のりしろ予算の消費が素のチェーンと同一で、下限の根拠が消滅するため）。フロントエンドは「素材（末尾）×2本以上×冒頭動画なし」への遷移でだけ既定値を1へ自動的に切り替える（1では音声のりしろの判定を通らない構成では2へ。2026-10-06〜・下の「のりしろ1×短いクリップ構成」の追補。逆方向の遷移では従来既定へ復帰する。**冒頭動画を付けたブリッジモードでは通常の既定値3のままである**）。
- **意味拡張2: `overlap_strength`（既存フィールド）**: 逆順Chainedの継ぎ目にも、正順Chainedの継ぎ目と同じつまみとして効く（鏡写しソフト凍結の強度）。
- **出力長の意味論**: 逆順Chainedは窓内モードと同じ恒等式（`total_px == clips_total_px`）で、**帯はクリップ合計の内側にある**。旧方式のような加算（`+ end_context_px`）は無い。フロントエンドの出力長計算（`computeOutputFrames`）は変更不要だった。
- **素材の先頭1フレームは出力に現れない**: アプリは`context_frames + 1`フレームを切り出し（静止画なら合成し）、その先頭を因果VAEのキーフレーム潜在に使う。出力の末尾に並ぶのは素材の2フレーム目以降である。したがって**素材は最低`context_frames + 1`フレーム必要**（錨8なら9フレーム。フロントエンドの下限もこの9フレーム）。
- **`strength`（0.0〜1.0、既定1.0、2026-08-18追加）**: 錨の固定強度。既定1.0は**従来と厳密同値**（Stage-1・Stage-2ともハード凍結）。1.0未満にすると**Stage-1だけ**マスク値が`1.0 - strength`へ緩み、素材への「なじみ方」が緩やかになる。**Stage-2は`strength`の値に関わらず常にハード凍結**なので、`strength`を下げても**配信される最終フレームは常に素材どおり**である——緩むのはStage-1の途中経過だけ。`overlap_strength`（生成物同士の継ぎ目のブレンド強度）とは別物で、あちらは生成セグメント間の継ぎ目、こちらは素材そのものへの継ぎ目を制御する。応答の`freeze_proof`（`end_source`メタデータ）では、`s2_video_tail`は常に0.0、`s1_video_tail`は`strength < 1.0`のとき非ゼロが正常（`s1_expected_zero`が判定基準を記録する）。フロントエンドは既定値でも常に明示送信する。実装・機械検証・実機ゲートの正本はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §63。
- **錨への素材音声の凍結（第3弾、2026-08-18追加）**: 素材（`video_id`側）に音声トラックがあれば、**窓内モード・逆順Chained・ブリッジモードのいずれの錨クリップでも常にその音声が凍結される（3モードとも扱いは同じ）**。新設のフィールドは無く、`EndSourceSpec`はv1から音声用のトグル・スライダーを持たない——「音声は素材からは取り込まれず独立して生成される」というv1〜第2弾の挙動そのものが変わった**既存フィールドの意味変更**である。**`strength`は映像専用のつまみになった**（音声のマスク値は`strength`の値に関わらず常に0.0）。凍結する音声潜在の本数（`n_end_a`）は、Retakeの尾側のりしろ凍結と同じスキャン規則（潜在の時間支持区間が帯の開始時刻以降にあるものを末尾から連続して数える）で決まり、単純な丸め計算ではない。素材ファイルの末尾基準でスライスするため、素材の潜在格子とタイムラインの格子の位相が一般には一致せず、**最大1潜在（40ミリ秒）の位置ずれ**が許容として残る。**フォールバック（自由生成）は「音声トラック無し／デコード不能」のときのみ**——`audio_frozen=false`・`audio_fallback_reason="no_audio"`になる。音声潜在が必要数に足りない構成（端数不足）はエラーにせず**取れた分だけ凍結する**（`audio_frozen=true`のまま`n_end_a_frozen`が`n_end_a`を下回る形で表れる）。**デジタル無音の検出はしない**——無音の素材は無音のまま凍結され、帯の入口で音が唐突に消える聴感もあり得るがそれは正常動作である。画像end source（静止画）はそもそも音声を持たないため本改修の対象外で、従来どおり音声は自由生成にフォールバックする。**配信される錨区間の音声は原波形のmuxではない**——A2Vや非再生成のRetakeが元の波形をそのまま貼り付けるのとは違い、本機能は**潜在を凍結**するため、配信音声は音声VAE＋ボコーダを1往復した音になる（cross-attentionを効かせるには潜在である必要があり、muxでは目的を達成できないため。同じ曲だが少しこもった音になるのが仕様）。切り戻しはバックエンドのモジュール定数`END_SOURCE_FREEZE_AUDIO`（既定`true`）で、`false`にすると本機能追加より前とバイト完全同一の出力に戻る。実装・機械検証・機械ゲートA1〜A9の正本はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §65。
- **オーナー裁定（2026-08-18、テーマ完結）**: End sourceは**クリップ1本での使用を推奨**し、**複数クリップ（逆順Chained）は推奨外**の使い方と位置づける。実機ゲート後のオーナー目視・試聴で、複数クリップ時にクリップの境目・末尾（錨直前）へ系統的なモーフが出ることを確認しており、**この品質劣化は仕様として許容する**（根治にはモデル側の到着時刻拘束能力が要り、現行のLTX 2.3には無い）。UI上の警告文は**実装済み**である（`multiClipQualityWarning`。**冒頭動画を併用するブリッジモードでは出ない**）。品質を重視して複数クリップを終端付きで繋ぎたい場合は、End sourceをクリップ1本ずつ使い、生成物を次の素材にして過去へ遡って生成する**手動リレー**（AviUtl2タイムラインで組み合わせる。すべての継ぎ目が窓内モードの錨になる。音声錨の幅は映像の錨幅に比例し、錨8f〔UI既定〕なら音声7潜在≒約0.3秒・錨72fなら74潜在≒約3秒——音楽をしっかり引き継ぐには`context_frames`を大きくする必要があるが、UIは8固定のためAPI直叩きになる）が実用的な回避策になる。詳細・実験結果はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §64.7・§65.8、考察の正本は[`CHAIN_STAGE2_RESEARCH_NOTES.md`](../../../Docs/CHAIN_STAGE2_RESEARCH_NOTES.md) §11。
- **クリップ長169f/145fの品質警告は、クリップ1本（窓内モード）にのみ適用される**: `standard`（潜在22）なら169フレーム、`high_resolution`（潜在19）なら145フレームまで（一般には8×潜在フレーム数−7。`w61`なら481フレーム＝クリップの最大なので出ない）という「stage-2のタイル1枚に収めるのが望ましい」助言（422ではない）は、窓内モードの実験結果に基づくものであり、**複数クリップの逆順Chained・ブリッジモードには適用されない**（フロントエンドの警告バナーも`clips.length === 1`のときだけ表示する）。サーバーは何も判定しないので、いずれのモードでもGenerateはブロックしない。
- **`overlap_frames >= 2` はモード依存**: 窓内モードでは従来どおり必須（サーバーはのりしろ1を422にする）。**逆順Chained・ブリッジモードでは免除**（上記「意味拡張1」参照）。
- **排他**: `retake`（既に窓の両端を占有）・`source_audio`（映像だけを凍結するため音声と食い違う）・`reference_video_id`（制御アダプタのセグメント別条件付けと競合）とは、どのモードでも併用不可。**`source_video`との併用（＝冒頭と末尾を与えた補間）は、クリップ本数を問わず可能**である。クリップ1本なら窓内モード、**2本以上なら2026-09-07から受理されるブリッジモード**になる（それまでは2本以上を422で拒否していた。上の表と本節のブリッジモードの説明を参照）。クリップの`conditioning_images`との併用は可能。窓内モードでは凍結フレームがクリップの内側にあるため、極端に短いクリップでは頭と尾の凍結が窓を食い尽くして422になりうる（既定値では到達しない）。
- **新たに422になる構成（2026-08-18、受理範囲の後方非互換変更）**: 新しいエラーコードは増やさず、422 `VALIDATION_ERROR`として返る。最終クリップの潜在数が`kv + n_end_v`（のりしろ幅＋錨の潜在数）以下になる構成——逆向きに運ぶべき新規生成内容がゼロになるため、通るクリップ長を名指しした422で拒否する（既定値では到達しない。**ブリッジモードにも同じ検査が掛かる**）。**旧方式では通っていた構成が逆順Chainedでは422になる**点に注意（例: 最終クリップが極端に短い構成）。**かつてここに①として並べていた「`source_video`×`end_source`×2クリップ以上」は、2026-09-07にブリッジモードとして受理へ転じたので、いまは無い。**
- **のりしろ1×短いクリップ構成で既存の音声のりしろ枯渇422が新たに到達可能になる**: ③のりしろ1×短いクリップ構成では、既存の『音声のりしろ枯渇』422（`chain_math`の`sum_ka < n_join`）が逆順Chainedで初めて到達可能になる（窓内モードでは`kv >= 2`必須が覆い隠していた）。フロントエンドは`endSourceAudioOverlapBudget`ゲートで先回りブロックする。**追補(2026-10-06、オーナー裁定・バックエンド台帳[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-216)**: 素材（末尾）を付けてクリップ2本以上になったときの自動調整は、のりしろを1にした結果がこの判定(`chainUtils.endSourceAudioOverlapOk`)を通らない構成では2にする(2でも通らなければ2のまま、案内に任せる)——既定の尺345×2本・24fpsは1では通らないため2になる。
- **`metadata.json`の新出キー（2026-08-18）**: `end_source.mode`に`"reverse"`が加わった。`end_source.generation_order`（幾何が宣言する生成順。3クリップなら`[2,1,0]`）、`end_source.stage1_order`（Stage-1ループが実際に生成した順の実測値。`generation_order`と一致することがエンジンの正しい実行の証明）、`end_source.stage1_freezes`（各セグメントの実行時凍結記録の配列。`{seg, fkv, ftv, fka, fta}`）が新出。
- **`metadata.json`の新出キー（第3弾・錨への素材音声の凍結、2026-08-18追加）**: `end_source.n_end_a`（錨区間が凍結する音声潜在の本数、幾何計算値）・`end_source.end_tile_bands_a`（音声版Stage-2タイル帯、幾何版）・`end_source.audio_frozen`（真偽値。音声つき素材ならtrue）・`end_source.audio_fallback_reason`（`null`／`"no_audio"`。partialはこのキーではなく`audio_frozen=true`＋`n_end_a_frozen < n_end_a`で表現する）・`end_source.n_end_a_frozen`（実際に凍結した音声潜在の本数。端数不足以外は`n_end_a`と一致）・`end_source.end_tile_bands_a_frozen`（実効タイル帯。端数不足で再計算されたときだけ`end_tile_bands_a`と異なる）・`end_source.end_fully_frozen_tiles_a`（音声帯が全数凍結されたタイルの番号一覧）が新出。`freeze_proof`へ`s1_audio_tail`/`s2_audio_tail`（無条件ゼロ期待。`s1_expected_zero`は映像専用の判定基準で音声には適用されない）が加わった。
- **エンジン系統による違い（2026-08-26追加）**: **`end_source`は2026-08-26からLTX 2.5でも使える。** モード判定（`chain_math.compute_chain_layout`が1箇所で行う）・受理範囲・`metadata.json`の`end_source`ブロックは**LTX 2.3と完全に同一**である（幾何計算が両系統から呼ばれる共有コードのため）。**上のオーナー裁定（クリップ1本を推奨、2本以上は推奨外）もそのまま引き継がれる。** ただし**推奨外の逆順Chainedは、LTX 2.5ではLTX 2.3より音声の継ぎ目が悪い**（**数値の正本はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §78.9①**。映像側はLTX 2.5でも問題なく、**推奨のクリップ1本〔窓内モード〕には影響しない**——窓内モードはセグメントが1つだけで、この差が生じる余地が無い）。**2026-08-30の目視・試聴ゲートG8で、オーナーはこの継ぎ目を実際に聴き取ったうえで「想定の範囲内なので合格」と裁定している**（裁定の正本は同 **§78.14(3)**）——**劣化は仕様として許容済みである。** したがって**フロントエンドとしては警告文の出し分けは不要**である——推奨外である旨の警告はすでにクリップ2本以上のときに出しており、エンジン別の文言を足すかどうかは台帳バックエンド[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-117 に記録してある（2026-09-02、原因はモデル〔音声VAE・ボコーダ〕の性質と確定してクローズ済み）。
- **旧方式（`internal_segment`）の契約**: 配信尺は `クリップ合計 − のりしろ + context_frames`（恒等式 `total_px == clips_total_px + end_context_px`）で、**`source_video`とは逆向き**（あちらは凍結した頭を配信尺から差し引く）。帯はstage-2のタイルを何枚またいでもよく（`ChainLayout.end_tile_bands`）、総尺上限`MAX_CHAIN_TOTAL_PIXEL_FRAMES`にも数えない。**2026-08-18から、通常のAPIリクエストではこの方式に到達できない**（クリップ2本以上は逆順Chainedへ切り替わったため）。実装はテスト・切り戻し専用として温存してあり、削除の判断は実機検証後にオーナーが行う。経緯は[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-82／バックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §60。

**総尺上限**: `MAX_CHAIN_TOTAL_PIXEL_FRAMES = 24×481 = 11544`(`api/models.py`の同名モジュール定数、2026-07-14に`8×481=3848`から拡張)。**`end_source`の帯（旧方式のみ発生）はこの上限に数えない**（2026-08-16）。窓内モード・逆順Chained・ブリッジモードのいずれも凍結分がクリップの内側にあるため、そもそも加算する帯が存在しない。

### 5.3 LoraSpec(`api/models.py::LoraSpec`)

`{name(サーバー登録名、パス不可), strength(既定1.0, 0≤s≤2.0), audio_strength(既定null, 0≤s≤2.0)}`。`/`・`\`・`..` を含む名前は拒否。

- **`audio_strength`(2026-08-02追加)**: LoRAの適用強度を、映像軸(既存の`strength`)と音声軸(`audio_strength`)の2軸で独立に指定できるフィールド。**省略時(null)は音声側も`strength`の値にそのまま追従し、`audio_strength`を持たない従来のリクエストと完全同一の挙動になる**(後方互換)。範囲は`strength`と同じ0.0〜2.0で、`0`を指定すると音声側の重みを一切適用しない(=適用そのものをスキップする)。これはLTX 2.3において、映像目的で訓練された画風LoRA(Style LoRA。追加学習した差分重みを本体モデルに足し込む仕組み)に含まれる音声側の差分重みが、生成音声を壊す(雑音・音割れ)というコミュニティの報告への対処。`strength`の`0`は、同じように映像側の重みを適用しない(2026-12-25より前は、`strength`の0を422で断っていた)。両方が0なら、そのLoRAを付けないのと同じで、エラーにはならない。
  - **軸判定のルール(LTX 2.3／2.5)**: 1本のLoRAが持つ多数の重みキーのうち、どのキーが音声軸でどのキーが映像軸かは、キーをドット分割して得たコンポーネント名が判定順のどのパターンと一致するかで決まる(`engine/gguf/ic_lora_common.py::classify_lora_axis`)。コンポーネント名`video_to_audio_attn`、および`audio_`で始まるコンポーネント名は音声軸。**`audio_to_video_attn`はコンポーネント名に`audio_`を含むが、映像ストリームへ書き込むクロス注意(音声を参照して映像を更新する層)なので映像軸として扱う特例**——クロス注意はソース側ではなく書き込み先のストリームで軸を判定する。`av_ca_v2a_gate_adaln_single`等のv2a/a2v変調項にも同種の特例があり、判定順の全体は[`LORA_AUDIO_STRENGTH_WORKORDER.md`](../../../Docs/LORA_AUDIO_STRENGTH_WORKORDER.md) §3の表を参照。それ以外のコンポーネント名は映像軸。
  - **LTXで、音声関連の重みを持たないLoRA(例: 登録済みIC-LoRA、`Pixar_Toon`)では、`audio_strength`を指定しても効果がない(no-op)。** 分類対象となる音声軸のキー自体がLoRAに含まれていないため。
  - **MiniMax H3でも効く**(2026-12-25から。前はサーバーが`null`に書き換え、操作パネルは音声の操作部を隠していた)。H3は重みを映像用と音声用に分けていないので、LoRAのキーではなく、計算する列の行の位置で分ける。音声と参照の音声の行に`audio_strength`が、残りの行(映像・画像・文章)に`strength`が掛かる。音声用のキーが無いLoRAでも、`audio_strength`は効く。片方を0にしても、間接の影響は残る(仕組みと限界はバックエンド[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) §6.6)。
- **制御LoRA(kind=control)は `reference_video_id` 必須**。画風LoRA(kind=style)は不要。
- 既存UIはプロンプト内 `<lora:名前:映像の強さ:音声の強さ>` トークンをパースして `loras` 配列に変換(`gradio_ui/handlers.py::parse_prompt_loras`、強さは映像側・音声側とも0-2.0にクランプ)。**この記法はフロント側の慣習であり、API自体は `loras` 配列で受ける**（ただし `dynamic_prompts_enabled=true` 時は展開後の共通 `prompt` からバックエンドも `<lora:...>` を抽出して `loras` へマージする）。
  - **第3引数(音声の強さ、2026-08-02追加)**: 省略時は映像の強さにそのまま追従する。クランプ範囲は、映像の強さと同じ0〜2.0。
  - `<lora:名前::0>`(映像側の引数だけ省略)は**Gradio側とフロントエンド側で解釈が食い違うため使用しないこと**。Gradio側は`_LORA_TOKEN_RE`が数値限定マッチのため空の第2引数にはマッチせず、タグはLoRAとして解釈されずプロンプト本文にそのまま残る。フロントエンド側は`LORA_TAG_RE`が任意文字列にマッチするため空の第2引数でもタグとして認識され、`normalizeStrength`が既定値`1.0`を返して`{strength: 1.0, audio_strength: 0}`として送信される(映像側は既定強度で適用、音声側だけ0)。音声の強さだけを指定したい場合も映像の強さを明示すること。
  - 画風LoRAのカード(Library・Gradioギャラリーとも共通)をクリックしたときの既定挿入トークンは `<lora:名前:1.0>`。音声の強さを書かないので、映像の強さを変えると音声も一緒に変わる(2026-12-25より前は `<lora:名前:1.0:1.0>` で、映像の強さを下げても音声だけ1.0のまま残っていた)。
  - **タグ除去時の空白・改行・インデント保持（局所最小除去・方針 β、2026-12-06）**: WebUI（`webui/src/lora/loraTags.ts`）・バックエンド（`services/lora_tags.py`）・Gradio（`gradio_ui/handlers.py`）のすべてで、`<lora:...>` 除去時はタグ直近の境界だけを整える局所最小除去を行う。タグのみの独立行はその行と隣接する改行 1 つだけを消し、本文と同行のタグは隣接する半角スペースを最大 1 つだけ調整するため、プロンプト全体の空白・空行・改行・インデント（構造化プロンプトや JSON プロンプトを含む）は撹乱されない。
  - **Dynamic Prompts ON 時の展開後抽出（2026-12-06）**: `dynamic_prompts_enabled=true` のとき、WebUI は `{<lora:A:1.0>|<lora:B:0.8>}` や `<lora:__w__:0.8>`・ワイルドカード経由の `<lora:...>` を送信前に剥がさずそのままバックエンドへ渡し、バックエンドが展開後に `<lora:...>` を抽出して既存の `loras` 配列へマージ（同名後勝ち・初出順保持）する。
  - **Chained 個別プロンプト・ネガティブプロンプトでは LoRA を指定できない（2026-12-06 明文化・統一）**: **Chained のクリップ別プロンプト（`clips[].prompt`／操作パネルの「個別プロンプト」〔`Unique prompt`〕）および `negative_prompt` では LoRA（`<lora:...>`）を指定できない**（LoRA は共通 `prompt` 側で指定する）。個別プロンプトやネガティブプロンプト内に `<lora:...>` が含まれていた場合（Dynamic Prompts の展開結果に含まれた場合を含む）、LoRA としては一切適用されず、プロンプト本文からの局所最小除去のみが行われる（`services/lora_tags.py::strip_lora_tags_only`）。

### 5.4 生成モードまとめ

| モード | エンドポイント | 判定 |
|---|---|---|
| T2V | `/generate` | conditioning_images空 |
| I2V(最大10キーフレーム) | `/generate` | conditioning_images 1-10件（スナップ後の位置が重複しないこと） |
| クリップ連結 | `/generate/chain` | clips 2-24本(source系フィールドが無い場合の最低本数は2本) |
| V2V継続 | `/generate/chain` | source_video指定（MiniMax H3でも2026-11-02から。H3は引き継ぐフレーム数を22・39・56・73から選べ、クリップ1本でもよい。§5.2の**SourceVideoSpec**） |
| End source（素材（末尾）） | `/generate/chain` | end_source指定（1本＝窓内モード〔推奨〕／2本以上でsource_videoなし＝逆順Chained〔受理されるが推奨外、境目に品質劣化あり。LTX 2.5では音声の継ぎ目がさらに悪い。§5.2参照〕／2本以上でsource_videoあり＝ブリッジモード〔2026-09-07から受理。全クリップ正順で、最終クリップだけ両側条件付け。実験的な機能という位置づけ〕。いずれも出力尺はクリップ合計のまま変わらない。source_videoとの併用はクリップ本数を問わず可能で、冒頭と末尾を与えた補間になる。旧方式`internal_segment`は通常のAPIリクエストからは到達不能。**LTX 2.5でも2026-08-26から使える**） |
| Retake（撮り直し） | `/generate/chain` | retake指定（`clips`はちょうど1本で、その`num_frames`が窓長そのもの。§5.2参照）。既存動画の窓の真ん中だけを作り直し、前後の「のりしろ」は凍結したまま返す。**LTX 2.5でも2026-08-26から使える**（窓は121フレーム以上を推奨） |
| A2V | `/generate/chain` | source_audio指定(クリップ1〜24本。音声はチェーン全体へ1本だけ添付し、窓割り当てはサーバー側)。**LTX 2.3／2.5** |
| 単発のA2V（MiniMax H3） | `/generate` | source_audio指定（`{audio_id, strength}`。§5.1参照）。クリップは1本で、キーフレームと併用できる。**MiniMax H3のみ**（2026-10-25追加。H3の連結`/generate/chain`は最上位の`source_audio`を断る。[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.2b (h)）。2026-11-09から、バッチA2VもH3ではこの経路で各行を送る（`DEVLOG.md` §167） |
| クリップごとのA2V（MiniMax H3） | `/generate/chain` | `clips[i].source_audio`指定（`{audio_id, strength, offset_frames}`。§5.2の`ChainClip`参照）。長い音声1本を全クリップで共有し、各クリップは開始位置から読む。`source_video`・`retake`とは併用できない。**MiniMax H3のみ**（2026-11-09追加。LTX 2.3／2.5は422） |
| Ref2VA（参照素材からの生成。MiniMax H3） | `/generate` | references指定（`[{kind, id, slot, max_sec}]`。§5.1参照）。プロンプトに`<Picture 1>`などの札を書く。参照を使うにはRef2VA用の重みが要る（公式の説明。本製品はエンジン側で重みの種別による分岐を持たず、操作パネルがFL2VAのときに参照を送らない。`transformer_role`は§3.5）。キーフレーム・単発のA2Vと併用できる。**MiniMax H3のみ**（2026-10-28追加） |
| 参照付きのクリップ連結（MiniMax H3） | `/generate/chain` | `clips[i].references`指定（要素は`[{kind, id, slot, max_sec}]`。§5.2の`ChainClip`参照）。クリップごとに付き、共通の参照は無い。本数と番号の上限はクリップごとに数える。**MiniMax H3のみ**（2026-10-31追加。LTX 2.3／2.5は422） |
| 画角拡張（Outpainting） | `/generate` | outpaint指定。LTX 2.3／2.5は`reference_video_id`＋制御LoRA`in-outpainting`、MiniMax H3は`outpaint.source_video_id`（2026-11-10追加。制御LoRAは不要）。出力はキャンバス寸法の動画1本。§5.1の`outpaint`の行 |
| Inpainting（マスクによる部分再生成） | `/generate` | inpaint指定。LTX 2.3／2.5は`reference_video_id`＋制御LoRA`in-outpainting`ちょうど1本で、`width`/`height`は対象動画の実寸を128の倍数へ切り上げたキャンバス。MiniMax H3は`inpaint.source_video_id`（2026-11-12追加。制御LoRAは不要、キャンバスは32の倍数、17n+5・24fps）。窓の長さは`num_frames`。マスク動画の白い領域の内側だけを描き替え、外側は元の画素のまま残す。出力は対象動画の実寸の動画1本。§5.1の`inpaint`の行（2026-09-14追加） |
| 制御LoRA(canny/pose/depth/deblur) | `/generate` or `/chain` | loras(control)+reference_video_id |

`chain_math.py`: torch非依存の純Python幾何計算。latentフレーム数・stage2タイル・つなぎ目インデックスの単一の真実。フロントは直接使わないが、尺上限や8n+1の計算根拠。

### 5.5 Alpha Gen(`POST /generate/alpha`、`api/generate_alpha.py`)— 認証あり(2026-10-07新設)

Alpha Gen は、普通の動画から同じ大きさ・同じフレーム数の白黒の**マット動画**(白＝不透明・黒＝透明・灰＝半透明)を作る機能である。**LTX 2.5専用**で、LTX 2.5以外(LTX 2.3・MiniMax H3)を選んでいると`422 FEATURE_UNSUPPORTED`(文言の正本はバックエンド仕様書 §6.8 の`FEATURE_UNSUPPORTED`の行。本文の形の検査〔`422 VALIDATION_ERROR`〕を除き最初に判定)。`GET /models`のLTX 2.3とMiniMax H3の`unsupported_features`に`alpha_gen`が載る。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.3b、設計はバックエンド[`ALPHAGEN_DESIGN.md`](../../../Docs/ALPHAGEN_DESIGN.md)。

本文`AlphaGenRequest`(`api/models.py::AlphaGenRequest`):

| フィールド | 型/既定 | 制約 |
|---|---|---|
| `reference_video_id` | str(必須) | `POST /upload/video`のID(マットを作る対象の動画) |
| `window_start_sec` | float `0.0` | ≥0。素材自身の時間軸での窓の開始秒 |
| `num_frames` | int(必須) | 9-145、**8n+1必須** |
| `seed` | int `-1` | — |
| `light_mode` | bool `false` | `true`＝軽量モード(既存の2段経路。単発の快適上限に収まるまで縮めて生成し、元の寸法へ戻す)。`false`＝1段原寸モード(既定。縮めない) |

- **fpsは送らない**(2026-10-13に`frame_rate`を削除)。マットは元動画のfpsのまま作る——サーバーが元動画のfpsを測り、変換せずに窓を切り出し、出力2本も元動画と同じ正確なfps(例 `30000/1001`)で書く。古いクライアントが`frame_rate`を送っても無視して受け付ける(202)。
- **素通しの項目**: `attention_backend`・`block_swap_prefetch`・`keep_resident`・`keep_resident_embeddings`・`fused_gguf_dequant_kernel`・`keep_text_conditioning`（6 つ目。2026-11-25 追加）を、§5.1と同じ名前・同じ既定で受ける。**他のジョブと同じくSettingsの値を送ること**——LTX 2.5では`keep_resident`の鍵が無いこと自体が「常駐を解放してよい」の指示なので、送らないとAlpha Genのジョブのたびに常駐が外れる。`keep_text_conditioning`も同じで、鍵が無いと持っている条件付けが全部捨てられる。操作パネル（`modes/edit/useAlphaGenForm.ts`）は、`accelerationRequestFields()`の結果からこの 6 つだけを載せる（ON のときだけ`keep_text_conditioning: true`）。
- **プロンプト・LoRA・強さは送らない**(サーバーが固定する: プロンプト空・`alpha-gen`強さ1.0・参照の強さ1.0)。幅・高さも送らない——サーバーが元の動画を測って寸法を決める。**1段原寸モード(既定)は快適上限と無関係に原寸で生成する**(快適上限を超えると遅くなるだけ)。**軽量モードだけ**、単発の快適上限の予算(§3.2の行の`single_budget`)に収まるまで縮めて生成し、元の寸法へ戻して返す。
- 成功: **202** + `{job_id, status:"queued", created_at}`。その後は`/generate`と同じく`GET /jobs/{id}`でポーリングする。
- エラー(判定の順): LTX 2.5以外`422 FEATURE_UNSUPPORTED`／参照動画が無い`404 REFERENCE_VIDEO_NOT_FOUND`／`alpha-gen`が未登録・ファイル無し`404 LORA_NOT_FOUND`(control・前処理なしで登録されていなければ`422 ALPHA_GEN_INVALID`)／元の寸法・fps・窓・寸法の範囲・組み立てた内部の要求の問題`422 ALPHA_GEN_INVALID`(§2)／読み込み中`409 PIPELINE_LOADING`／実行中`409 JOB_BUSY`。**本文の形の検査(`422 VALIDATION_ERROR`)はこれらより前に走る**ので、LTX 2.5以外でも形が崩れた本文には`VALIDATION_ERROR`が先に返る(`/generate`と同じ)。
- **回転の情報を持つ素材**(スマートフォンの縦動画など)で、切り出した窓の縦横が元の寸法と入れ替わっていると、受付は通ってもジョブが`GENERATION_FAILED`で失敗する(手当てはしない。バックエンド台帳[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) 3-228)。
- **出力は2本**: `output.mp4`(プレビュー用のH.264・元の寸法・音声なし。`GET /jobs/{id}/video`)と`matte.mkv`(合成用の劣化しない灰色のマット。FFV1・元の寸法・音声なし)。完了後に作れる出口の成果物(透過つきのMOV・塗りつぶし動画)は§3.18a〜§3.18e。
- **`GET /jobs/{job_id}/matte`**(`api/jobs.py`)— 認証不要: `matte.mkv`をバイナリ(`video/x-matroska`、`filename={job_id}_matte.mkv`)で返す。未完了なら`409 VIDEO_NOT_READY`、マットが無ければ`404`。`GET /jobs/{id}/video`と同じ形。
- **`JobResponse.matte: bool`**: `outputs/{id}/matte.mkv`が存在するか(§6)。
- `metadata.json`には`alpha_gen`ブロック(`mode`＝`"one_stage"`／`"light"`、元の寸法・作業寸法・キャンバス・出力のfps`output_fps`など)が載る。`result.duration_seconds`と`request.frame_rate`の扱いはバックエンド[`ALPHAGEN_DESIGN.md`](../../../Docs/ALPHAGEN_DESIGN.md) §3.5を参照。`generation_mode`は`"t2v"`のままなので、Alpha Genかどうかは`alpha_gen.mode`で判定すること。
- **`alpha-gen`は`GET /config`の`model.ic_loras`に名前が出る。ファイルがあれば`GET /loras`にも出る**(サーバー側に予約名の仕組みは無い。§3.6)。LoRAの一覧に出さないのは画面側の役目で、Alpha Gen 第2弾で`webui/src/lora/controlLoras.ts`の`UI_HIDDEN_CONTROL_LORA_NAMES`に足した。

## 6. JobResponse(進捗・結果スキーマ)

`GET /jobs/{id}` / `GET /jobs` の1件(`api/models.py::JobResponse`、`services/job_store.py::JobRecord.to_response`):

```json
{
  "job_id": "uuid", "status": "queued|running|completed|failed|cancelled",
  "progress": 0.0,
  "current_step": 3, "total_steps": 8,
  "stage": "stage1_denoise",
  "clip": 2, "clip_count": 4,
  "is_v2v": false, "joined": false,
  "matte": false,
  "alpha": null,
  "created_at": "2026-06-25T12:00:00Z",
  "started_at": "...", "completed_at": "...",
  "error": "GENERATION_FAILED: ... (detail)",
  "request": { "...GenerateRequest全体..." : "" },
  "result": {
    "video_url": "/api/v1/jobs/{id}/video",
    "duration_seconds": 2.04, "resolution": "1280x720",
    "file_size_bytes": 123456, "generation_time_seconds": 168.3,
    "seed_used": 12345,
    "output_path": "outputs/{id}/output.mp4",
    "metadata_path": "outputs/{id}/metadata.json"
  }
}
```

- `resolution` は crop_output があればそれ、無ければ生成サイズ(`services/pipeline_manager.py::PipelineManager._finalize`)。
- タイムスタンプ形式: `YYYY-MM-DDTHH:MM:SSZ`(UTC)。
- **`is_v2v: bool`（2026-07-21・Join復活で追加）**: このジョブがv2v（`chain_request.source_video`由来）かどうか。フロントのJoinボタン表示ゲートはこのフラグのみで判定する。**`request`にはホワイトリスト（`to_clip_request`）で組むため`source_video`が構造的に含まれない**ので、v2v判定に`request`を覗いてはならない（実装以来Joinボタンが実機で表示されなかった旧バグの真因）。
- **`joined: bool`（2026-07-21で追加）**: `outputs/{id}/joined.mp4`が存在するか（＝Join済みか）。フロントは`GET /jobs/{id}/joined`の可否とJoin/Unjoin表示の初期値にこれを使う（ファイル削除で自然に`false`へ戻る）。
- **`matte: bool`（2026-10-07で追加）**: `outputs/{id}/matte.mkv`（Alpha Gen のマット、§5.5）が存在するか。`joined`と同じ形で、`GET /jobs/{id}/matte`の可否の判定に使う。
- **`alpha: {rgba, chroma} | null`（2026-10-15で追加）**: Alpha Gen の出口（§3.18a〜§3.18e）の成果物のうち今あるものと、それを作った閾値。`matte.mkv`が無いジョブでは`null`なので、**画面側はこれでAlpha Genのジョブを見分ける**。形は`{"rgba": {"transparent_threshold": 7, "opaque_threshold": 248} | null, "chroma": {"green": {...}, ...}}`で、まだ何も作っていなければ`{"rgba": null, "chroma": {}}`。記録とファイルの両方があるものだけが載るので、操作パネルを立ち上げ直しても「同じ閾値なら使い回せる」かをここから判定できる。

## 7. 未実装・未接続(フロント設計で重要)

> **UIに出してはいけない機能**
>
> [`../Mock/AVIUTL2_DESIGN_BRIEF.md`](../Mock/AVIUTL2_DESIGN_BRIEF.md) §5「変えてはいけない制約」の項目1が明示: 以下はAPIにフィールドはあるが engine に繋がっていないため、**UIコントロールとして表出させてはならない**（グレーアウト等で「場所のみ確保」は可）:
>
> - ~~ネガティブプロンプト(`negative_prompt`)~~ → **2026-07-28、NAG（Normalized Attention Guidance。CFGを使わずにネガティブプロンプトを効かせる手法）経由で条件付き解禁**（バックエンドコミット2ae497b）。CFGを迂回する専用の`nag_*`フィールド一式が実際にengineへ配線されたための解禁で、下のCFG/ステップ数/pipelineの禁止は変わらず有効（NAGはこれらを迂回する別経路のため）。フロント側の実装・UI詳細は`Docs/DEVLOG.md`の該当節、[`../Mock/AVIUTL2_DESIGN_BRIEF.md`](../Mock/AVIUTL2_DESIGN_BRIEF.md) §5・§11参照。**2026-07-29には方式選択が`neg_method`で解禁され、VSF（Value Sign Flip。正負のコンテキストを連結し1回のattentionで済ませつつ負側のVだけ符号反転×スケールする、NAGに続く2つ目の非CFGネガティブプロンプト手法）も選べるようになった**（`vsf_scale`、0-10、既定1.5）。フロントはNAG/VSFの方式をラジオで選び、方式に応じたスライダー(NAG: scale/tau/alpha、VSF: vsf_scale)を出し分ける。
> - CFG/ガイダンス強度スライダー(`guidance_scale`): distilled固定1.0。**引き続き禁止**
> - 品質モード切替(`pipeline: two_stage_hq`): 実質distilledのみ。**引き続き禁止**
> - 生成ステップ数変更(`num_inference_steps`): **LTXでは出さない（distilled で8に固定）。MiniMax H3ではステップ数と shift（`shift_video`・`shift_audio`）を出す（裁定 22、2026-10-17 第 2 弾）**。出し分けは系統名ではなく、`GET /models` の `base_models[].constraints.sampling` が `null` でないかで決める（`sampling` があるベースモデルでは3項目を毎回送り、無いベースモデルでは送らない）。経緯と画面の作りはフロント[`DEVLOG.md`](DEVLOG.md) §141。

> **「表示だけで実際は効かない」罠を避けるための約束事**（過去に`fp8_transformer`が「statusには出るがworkerの挙動を変えない」状態で長く残った反省から、生成の高速化（Acceleration）の項目には次の2点を構造で担保してある）:
>
> 1. **実際に使われた方式は必ず記録される**。生成後に`outputs/{job_id}/metadata.json`の実効値欄（`attention_used`＝`"sdpa"`／`"sage"`／`"sage->sdpa"`、`keep_resident_used`、`fused_gguf_dequant_kernel_used`、`vae_mode_used`）で、要求どおりに適用されたか・降格したかを確認できる。フロント側の実機ゲートもログではなくこの値で判定する。**`vae_mode_used`だけはLTX 2.3とLTX 2.5で値の語彙が違う**（2.3はPrunaVAEDの可否、2.5は載っているデコーダの実名）——正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §6.6。
> 2. **`metadata.json`と`GET /jobs`の`request`エコーには、効かないフィールドも現れる**（`model_dump()`をそのまま出す既存の作法。`pipeline: "two_stage_hq"`がその例）。「ジョブ記録に残る」ことと「効く」ことは別である点に注意。

その他の設計上の注意:

- キャンセルは即時でない(完了後に`cancelled`へ遷移)。UIは「キャンセル要求済み」表示が必要。
- 同時1ジョブ。実行中の新規投入は409。「混雑中」表示が必要（設計上は「予約」して現ジョブ完了後に自動送信する扱いを推奨。詳細は [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md) M3参照）。
  - **追補（2026-09-11・追尾はこの制約の外）**: 物体追尾（§3.20〜§3.22）は生成ジョブとは独立で、CPUだけを使う。実行中のジョブを止めず、`JOB_BUSY`の対象にもならず、逆に生成が走っていても追尾は始められる（追尾どうしの「同時1本」は`TRACK_BUSY`という別の錠前で守る）。
  - **追補（2026-07-17・予約機構は廃止）**: この「予約（現ジョブ完了後に自動送信）」方式はフロントエンドから取り除きました。実行中は生成ボタン自体をビジー状態で押せないように無効化する方式に変更しています（同時1ジョブという制約は変わらず、上の409応答の仕様もそのまま）。まれに状態の反映が遅れて409が返った場合は、生成ボタンのすぐ下にエラーを表示し、もう一度押せば再送信できます。Repeat count（フロント[`DEVLOG.md`](DEVLOG.md) §130.3）は自分のジョブの完了を待って同じ操作を呼び直すだけで、予約・キューではありません。
- ジョブ履歴はin-memory(再起動で消滅)。

## 8. 性能・UX前提

- **ロードは遅い**: real backend初回生成時にworker spawn+モデル構築(~28GB)。数分規模。「モデル読込中」の扱いが必要。
- **VRAM**: 16GB前提。512×320でpeak~9.2GB、720p実証済み。
- **生成時間の実測**(一次資料 `Docs/RESOLUTION_DURATION_CAPABILITY.md`):

  | 解像度 | 5秒生成 | 快適上限 | 上限での時間 |
  |---|---|---|---|
  | 720p(1280×768) | 約2.8分 | 約10.7秒(257f) | 約4.5分 |
  | 1080p(1920×1088) | 約4.3分 | 約6.3秒(153f) | 約5.7分 |
  | 1440p(2560×1472) | 約11分 | 約3.3秒(81f) | 約5.6分 |

  **上表の「快適上限」は2026-07-01時点の実測値である。** 現在の値は`GET /config`の`limits.spill_free_frames`(実体は`config.yaml`、説明の正本はバックエンド[`COMFORT_LIMIT_TABLE.md`](../../../Docs/COMFORT_LIMIT_TABLE.md) §付記。2026-08-31に再測定)を参照のこと——**フロントは必ず配信値を読み、この表の数字を焼き込まないこと。** 超過で2-4倍低速化(OOMせず)。フロントは警告表示(禁止ではなく注意喚起)。

- サーバー未起動/落ちている状態を「サーバー未起動」と表示。`GET /status` の疎通確認が起点。

## 9. テスト内のAPI利用例(`tests/`)

- `tests/test_smoke.py` — 基本疎通。
- `tests/test_join_api.py` — V2V join の使用例。
- `tests/test_mp4_metadata.py` — `POST /utils/mp4-info`(§3.23)の使用例と、生成した mp4 の`comment`タグの往復。
- `tests/test_prompt_tokens.py` — `POST /utils/prompt-tokens`(§3.24)の形・クリップの合成・数えられないときの`null`と、3系統の数え方。
- `tests/test_ic_lora_api.py` / `tests/test_loras_endpoint.py` — LoRAエンドポイント。
- `tests/test_validation.py` — GenerateRequestバリデーション。
- `tests/test_gradio_*.py` — 既存UIハンドラ(呼び出しシーケンスの実例)。
- `tests/conftest.py` が `model.backend="mock"` を強制。
- curl 具体例はバックエンド `Videomni_Backend_Specification.md` §16.1「16GB 実機の生成順序」。

## 10. 参考実装

- **`gradio_ui/api_client.py`** — 全REST呼び出しの集約実装。エンドポイント別のタイムアウト設定(load=600秒、upload/video=300秒、join=120秒等)の実例として最重要。
- **`gradio_ui/handlers.py`の`_poll_job_until_done`** — ポーリングループの実装(interval=1.0秒、timeout=7200秒[120分、2026-07-14延長])。`stage`値の扱い、chainの`clip`/`clip_count`表示、プロンプト内`<lora:name:strength>`タグのパース(`parse_prompt_loras`)も参照。
- **`mcp_server/`**(2026-07-28新設) — このAPIのもう一つのクライアント。Claude CodeなどMCP(Model Context Protocol)クライアントから、Web操作パネル相当のツール群(本数と一覧の正本は`Docs/MCP_SERVER_DESIGN.md` §8)でバックエンドを直接操作できる(AviUtl2タイムライン連携は対象外)。フロントエンド(`.aux2`)実装への影響は無い別系統のクライアントだが、参考として挙げておく。詳細はバックエンド`README.md` §8、`Docs/MCP_SERVER_DESIGN.md`参照。

## 11. 推奨実装フローまとめ

1. 起動時 `GET /api/v1/status` で疎通・GPU・混雑確認。失敗=「サーバー未起動」。
2. `GET /api/v1/config` でプリセット・制約・警告閾値を動的取得(ハードコードしない)。
3. `/upload/*`(multipart, field=`file`)→ `/generate`(202)→ 1秒ポーリング → `/jobs/{id}/video`。
4. LoRA: `GET /loras` + サムネは `<img>`直参照。
5. §7の未接続機能はUIに出さない。
6. 数分待ち前提 → 進捗可視化、混雑(409)、キャンセル非即時、spill超過警告を設計に織り込む。
7. api_key設定時のみ書き込み系にBearer。
8. 最重要参考実装: `gradio_ui/api_client.py`(全REST集約)と `gradio_ui/handlers.py`の`_poll_job_until_done`(ポーリングループ)。

## 12. 付録: フロントエンド開発中に発見された挙動

> 本節は2026-07-07〜08のフロントエンド(`.aux2`)実装中に判明した、本文(§1-11、2026-07-07時点の調査)には無かった挙動の追記。本文は改変していない。詳細な経緯は[DEVLOG.md](DEVLOG.md) §4を参照。この時点ではバックエンドのコード自体は変更していない(凍結方針のまま)。なお凍結方針は絶対の禁止ではなく、後の2026-07-21にV2V結合(Join)復活のための限定解除・拡張が入っている(§3.17・§3.18・§6)。

### 12.1 mockバックエンドはchainジョブの`clip`/`clip_count`を常に`null`で返す

§6のJobResponse例は`"clip": 2, "clip_count": 4`のように記載しているが、これは**実バックエンド(`real`)の挙動**を示したものである。`config.model.backend=mock`で動作するmockバックエンド(`services/ltx_runner.py::_MockBackend.generate_chain`)は`progress_callback(None, None, progress)`のみを呼び出し、`clip`/`clip_count`キーワード引数を一切渡さない。`services/pipeline_manager.py`のchain用`on_progress`は`clip is not None`のときにしか`job.clip`/`job.clip_count`を更新しないため、**mockバックエンドで確認する限り`GET /jobs/{id}`のchainジョブは`clip: null, clip_count: null`のまま**である。フロントの進捗UIはmock検証時にこれを前提に設計する必要がある(実バックエンドでは`clip`/`clip_count`が入る想定でUIを組んでおくこと)。

### 12.2 `reference_video_id`(§5.1)のフロント送信配線が完成(2026-07-08、右クリック生成の配線セッション)

§5.1に記載の`reference_video_id`(IC-LoRA参照動画、`/generate`専用、参照動画ジョブは width/height 128の倍数必須)は、**バックエンドAPI仕様としては1.0.0-rc1の時点で既に記載済み**であり、本節での追記は仕様値の変更ではない。1.0.0-rc1時点ではCreate画面のフォーム(`webui/src/modes/create/useGenerationForm.ts`)がこのフィールドを組み立てておらず、右クリックメニューの「IC-LoRA」アクションはM6の`menuRouting`がChain画面(`/generate/chain`)へ誤って送る配線になっていた(chainには`reference_video_id`が存在しないため破綻する不整合。[TIMELINE_ALPHA_REQUIREMENTS.md](TIMELINE_ALPHA_REQUIREMENTS.md) 第7-3-A参照)。

今回のセッションで是正した内容(フロント側の配線のみ。バックエンド仕様・制約値は無変更):

- `menuRouting`の行き先をChain→Createへ付け替え。
- Createフォームに参照動画アップロードUI(Chainの`useSourceUpload`を再利用)と、リクエスト型`GenerateRequest`(`webui/src/api/types.ts`)への`reference_video_id?: string | null`追加、`toGenerateRequest`への合流を実装。
- IC-LoRA有効時はwidth/heightを128の倍数に丸めるようフォーム側で対応(§5.1の「参照動画ジョブは128の倍数必須」制約への追従)。

**未解消の穴(次段)**: §5.1のとおり`reference_video_id`は単独指定不可でcontrol LoRA(`loras`)同伴が必須だが、今回のフロント配線はこの同伴をUI側で強制していない。ユーザーが参照動画のみを設定してcontrol LoRAを指定しないまま送信すると422になり得る(バックエンド仕様・制約値は無変更。[DEVLOG.md](DEVLOG.md) §7.7参照)。

**追補(2026-07-15、N2/N3で解消済み)**: 上記の穴は`WEBVIEW2_PARITY_BACKLOG.md`のN2(IC-LoRAコントロールLoRAの選択ドロップダウン)・N3(Create画面のIC-LoRA強度スライダー)の実装セッションで解消した。Create画面は現在、参照動画とcontrol LoRA(`loras`)を双方向に強制するゲート(`isValid`が「参照動画があるのに`loras`が空」「control LoRAを選んだのに参照動画が無い」の両方で送信をブロック)を実装しており、上記422の穴は塞がっている。また`conditioning_attention_strength`／`reference_video_strength`の強度スライダー2種も、Chain画面だけでなくCreate画面(通常の`/generate`)からも送信できるようになっている。詳細は[DEVLOG.md](DEVLOG.md) §11、[`WEBVIEW2_PARITY_BACKLOG.md`](WEBVIEW2_PARITY_BACKLOG.md) N2/N3を参照。

**フロント型定義の非対称(解消済み)**: 直前の追補(2026-07-15、N2/N3で解消済み)のとおり、この段落が指摘していた非対称は同セッションで解消されている。現在の`webui/src/api/types.ts`の`GenerateRequest`型は`reference_video_id`に加え`conditioning_attention_strength`/`reference_video_strength`の2フィールドも宣言済み(`types.ts`の`GenerateRequest`)で、Create画面のフォーム(`toGenerateRequest`)から単発生成側でも送信できる。`GenerateChainRequest`(§12.4)側の対応する2フィールドと合わせ、Create/Chain両経路で対称になっている。

詳細は[DEVLOG.md](DEVLOG.md) §7.4を参照。

### 12.3 `overlap_frames`にはclip側の`num_frames`に依存する未文書化の上限がある

§5.2は`overlap_frames`の制約を「int `3`(既定)、1-8」としか記載していないが、実際には**各クリップのstage-1 video latentフレーム数未満**という追加制約がある(`chain_math.py::compute_chain_layout`: `v_latent_frames(num_frames) ≈ (num_frames-1)//8+1`。`overlap_frames >= min(v_latent_frames(c.num_frames) for c in clips)`の場合、`"overlap_frames (K_v=...) must be < every clip's stage-1 latent frames [...]"`という例外で拒否される)。`num_frames`が小さいクリップ(例: 9〜16フレーム、stage-1 latentは2〜3)を含むchainでは、`overlap_frames`の既定値3でもこの制約に抵触し得る。フロント側は「1-8」の範囲チェックだけでなく、各clipの`num_frames`から`overlap_frames`の実効上限を動的に計算しUIで警告/クランプすることが望ましい。

### 12.4 chainの拡張(clips24枠・chunked_upsample・loras/reference_video_id全面解禁)とポーリングタイムアウト延長(2026-07-15)

バックエンド側で2026-07-03〜07-14にかけて`GenerateChainRequest`(§5.2)が段階的に拡張された。本節はその反映であり、この拡張はフロントエンド側の改修ではない(凍結方針のもとでバックエンド側が行った拡張を、フロントが追随して記録したもの)。その後2026-07-21には、V2V結合(Join)復活のためにフロント側の要件からバックエンドAPIを限定的に拡張した実績もある(§3.17・§3.18・§6)。

- **`clips`上限を8本→24本に拡張**(2026-07-14、`api/models.py::GenerateChainRequest`の`clips`)。同時に総尺上限`MAX_CHAIN_TOTAL_PIXEL_FRAMES`も`8×481=3848`→`24×481=11544`ピクセルフレームへ拡張(`api/models.py`の`MAX_CHAIN_TOTAL_PIXEL_FRAMES`)。
- **`loras`をchainへ解禁**(2026-07-03に受理開始、2026-07-11に全面解禁)。§5.3の挙動(プロンプト内`<lora:name:strength>`タグのパース)は`/generate`と`/generate/chain`の両方に等しく適用される。全クリップ・全ステージへ一律の強さで適用され、クリップ別の強さ指定は無い(`api/models.py::GenerateChainRequest`の`loras`)。
- **`reference_video_id`/`conditioning_attention_strength`/`reference_video_strength`をchainへ解禁**(2026-07-11、owner決定によりalphaスコープ)。§5.1の同名フィールドと型・範囲は同一だが、chain側は追加制約として**loras必須・clips=1本限定・source_videoと排他**が掛かる(`api/models.py::GenerateChainRequest.validate_chain_constraints`)。**「clips=1本限定」は2026-08-11に撤廃した**(§5.2)。
- **`chunked_upsample`(bool, 既定`false`)を新設**(2026-07-14)。組み立て済みのstage-1タイムラインをチャンク単位(halo overlap＋CPU offload)でアップサンプルする経路へのopt-inで、既定`false`は旧来の一括GPUアップサンプル(総尺に比例してVRAMを消費)のまま据え置く。長尺/高解像度chainを16GBに収めるための機能(`api/models.py::GenerateChainRequest`の`chunked_upsample`)。**フロントはこのフィールドを省略せず常に明示送信すること**(WebUI既定値`true`)。省略すると恒久的に旧来の一括アップサンプル経路にフォールバックする。
- **ポーリングタイムアウトを3600秒→7200秒(120分)に延長**(2026-07-14、`gradio_ui/handlers.py`の`_poll_job_until_done`の`timeout_s`既定値・`_resolve_poll`のフォールバック他)。§4・§10の記述を合わせて更新した。

`webui/src/api/types.ts`の`GenerateChainRequest`は本節の内容を反映済み(2026-07-15)。
