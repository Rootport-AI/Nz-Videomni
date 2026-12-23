# WebView2 側への反映バックログ

## 更新記録

- **2026-12-19追記**: 「AviUtl2フロントエンド専用の機能」に、LTX の Inpainting・画角拡張と、バッチパネルの i2v モード・Alpha Gen が Gradio からも送れるようになったことを追記した（バックエンド台帳[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) 1-316）。Gradio に画面が無いのは、物体追尾だけになった。
- **2026-12-18追記**: 「AviUtl2フロントエンド専用の機能」に、MiniMax H3 の Inpainting と画角拡張は Gradio の「Edit（MiniMax H3）」タブからも送れるようになったことを追記した（バックエンド[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) 裁定 121）。
- **2026-09-16追記**: バッチパネルのi2vモード追加（[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-152）を反映。「AviUtl2フロントエンド専用の機能」にi2vモードの項を、「逆方向の差分について」に行画像の生成強度とプロンプト欄の呼び名の差分を、それぞれ追記した。詳細は[`BATCH_A2V_I2V_MODE.md`](BATCH_A2V_I2V_MODE.md)。
- **2026-09-15追記**: 「逆方向の差分について」節に、**AviUtl2フロントエンド専用の機能**（Gradio検証UIに同じ画面が無く、パリティの対象外として扱うもの）の項を新設した。1件目はInpainting（マスクによる部分再生成。2026-09-15クローズ。バックエンド[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-55-02）で、あわせて同じ立場の画角拡張（Outpainting）と物体追尾にも触れている。
- **2026-09-06追記**: 「品質負債」節の実バックエンド通し確認の項目を現実に合わせて解消した。実バックエンド通し確認は2026-08-05に`Docs/REAL_BACKEND_CHECKLIST.md`§4.1〜§4.13が全項目合格済みであり、版数も2026-09-06に1.0.0へ統一（rc卒業）した。詳細は本文「品質負債」節を参照。
- **2026-09-01追記**: 上記2026-08-12の逆方向差分（バッチA2Vのスキップ判定）を**解消した**。Gradio側もスキップの実効上限をフロントエンドと同じ規約にし、理由コードも`over-cap`へ一本化している。詳細は本文「8-gに関する2件目の逆方向の差分」を参照。
- **2026-08-12追記**: バッチA2Vのスキップ判定の逆方向差分（フロントエンド`over-cap`／Gradio`over-481f`固定）をもう1件追記した。詳細は本文「8-gに関する2件目の逆方向の差分」を参照。
- **2026-07-28追記**: NAG（Normalized Attention Guidance。CFGを使わずにネガティブプロンプトを効かせる手法）のフロントエンドパリティを実装した（バックエンドコミット2ae497b対応）。詳細は台帳一本化方針（本書末尾）に従い台帳と[`DEVLOG.md`](DEVLOG.md)の該当節に譲り、本書には記さない。※起票当時の受け皿は`PENDING_TASKS.md`の§2-1・§2-2・§4-1だったが、**NAGは2026-07-28〜29に全項目合格してクローズしたため、現在の参照先は[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-51・§3-54である**（§2-1は2026-08-10、§2-2は2026-08-11に節ごと削除された）。
- **2026-07-15更新**: バックエンド側リポジトリ（`Nz-Videomni`）に、フロントエンド追随作業全体を統括する正本 [`Docs/FRONTEND_CATCHUP_WORKORDER.md`](https://github.com/Rootport-AI/Nz-Videomni-Research/blob/main/Docs/FRONTEND_CATCHUP_WORKORDER.md) が新設されました。**作業全体の優先順位・着手手順は今後そちらに従ってください。** 本書（`WEBVIEW2_PARITY_BACKLOG.md`）はその併読資料という位置づけに変わり、「Gradio GUIとのUIパリティ観点の詳細」（バックエンドGUIとフロントエンドの機能差分の一覧）を引き続き担います。あわせて、2026-07-11以降にバックエンドで発生したAPI契約（サーバーとクライアントの間で取り決めているリクエスト・レスポンスの形）の変更を新設の§8として追記しました。
- **2026-07-15追記（グループ1完了）**: `FRONTEND_CATCHUP_WORKORDER.md`のグループ1（APIコントラクト追随・§8-a〜§8-fに対応）を実装完了しました。§8-e（ジョブポーリング120分化）のみ、調査のうえ「対応不要」と判定しています（フロントエンドのジョブ監視はそもそも打ち切りのデッドラインを持たない非同期ポーリング構造のため）。§8-d（chain参照動画対応・α版）も任意扱いでしたが本セッションで対応しました。詳細は§8の各項目、およびフロントエンド`Docs/DEVLOG.md`§8を参照してください。
- **2026-07-15追記（グループ2完了）**: `FRONTEND_CATCHUP_WORKORDER.md`のグループ2（機能パリティ・項目7〜10）を実装完了しました。バッチA2V「就寝中一括生成」（項目7、§8-g参照）、モデル管理UI（項目8、#5）、Chain画面のプリセットドロップダウン（項目9、#4）、wav長→Frames自動調整・事前チェック（項目10、#2）の4項目すべてに対応しています。あわせて、バッチA2Vとwav長自動調整のために新設したブリッジ契約v6（`ui.pickFolder`／`fs.*`）のnative（C++側）実装も本セッションで完了しました。詳細はフロントエンド`Docs/DEVLOG.md`§9、`Docs/BRIDGE_CONTRACT.md`を参照してください。
- **2026-07-15追記（パリティ再棚卸し・構成変更）**: 実装済み項目を「実装済み」セクションへ集約し、新たに棚卸しで判明した未実装差分を「未実装の改修項目」セクションへ追加した。旧・項目1〜7および§ 8-a〜8-g（いずれも決着済み）は要約形式に圧縮して実装済みセクションへ移設し、詳細な経緯はフロントエンド`Docs/DEVLOG.md`§8〜§10を参照する形に変えている。
- **2026-07-15追記（第1〜3陣完了）**: 下記「推奨実装順」の第1陣（N6・N11・N10）、第2陣（N3→N2）、第3陣（N1・N7）の計7項目を実装しました。フロントの型検査（`tsc -b`）と全ユニットテスト（vitest 553件）は緑です。実機での目視確認（E2E）はオーナーが後日実施する予定で、本セッションでは未実施のまま残しています。各項目の実装内容は該当節に追記し、まとめの表（末尾）のステータスも更新しています。残る能動的な実装対象は第4陣（N4・N5・N8・N13）のみです（N9は2026-07-15のオーナー決定で将来の研究課題へ降格）。
- **2026-07-15追記（第4陣・前半完了）**: 第4陣のうちN13（APIキーバッジ）とN4（危険ゾーン。パイプライン解放と終了ジョブ一括削除）の2項目を実装しました。両者は同じ`SettingsPanel.tsx`と`i18n/strings.ts`を編集するため直列で実装しています。フロントの型検査（`tsc -b`）は0エラー、全ユニットテスト（vitest）は569件緑（10件skip）、単一ファイルビルドも成功しています。実機（WebView2・実GPU）での目視確認はオーナーが後日実施します。詳細はフロントエンド`Docs/DEVLOG.md`§12.8を参照してください。残る能動的な実装対象は第4陣・後半のN5（バッチ表の行内編集）とN8（テーマ切替dark/light）の2件のみです。
- **2026-07-15追記（第4陣・後半完了＝第4陣全完了）**: 第4陣・後半のN5（バッチ表の行内編集）とN8（テーマ切替dark/light）の2項目を実装しました。**これで第4陣（N4・N5・N8・N13）は全完了**です。N5はバッチ表の各行に、プロンプト直接編集（入力は即時state反映、CSV書き込みはblur確定）・共通プロンプト流し込み（離散操作として即CSV反映）・行別画像割当（`fs.listFiles`でスキャン時に列挙・ソートし先頭に`Shared`を付与する`<select>`）の3操作を追加しました。N8は設定画面に dark/light トグルを追加し、`index.css`をdark既定＋`:root[data-theme="light"]`上書き構成へ再編、新規`ThemeContext.tsx`（`LanguageContext.tsx`と同型）で状態管理し、`localStorage`（キー`nzvideomni.theme`）単独で永続化しています。いずれもバックエンド・ブリッジ契約の変更はゼロです。敵対的レビューで指摘M1（画像フォルダ切替時の旧一覧残留）・M2（打鍵ごとのCSV書き込み過剰）・L1（スキャン中の編集ゲート漏れ）を是正済みで、機能破壊級バグはありません。フロントの型検査（`tsc -b`）は0エラー、全ユニットテスト（vitest）は581件緑（10件skip）、単一ファイルビルドも成功しています。**これにより、未実装の能動的な実装対象はN1〜N13のうち無し（残るはN9=将来の研究課題・N12=クローズのみ）になりました。**実機（WebView2・実GPU）での目視確認、および行内編集のCSV往復・light/dark目視はオーナーが後日実施します。詳細はフロントエンド`Docs/DEVLOG.md`§12.9を参照してください。
- **2026-07-17追記（大規模UIリデザイン）**: パリティ実装の完了後、オーナーの実機使用感を踏まえた2日間のUIリデザインを実施しました。Chain画面のClips/V2Vサブタブを廃止（ソース動画の有無で自動判別する方式へ）、Chain画面が持っていた参照動画（IC-LoRA）UIを削除しCreate画面へ一本化、画面右に常設していたJobRail（ジョブレーン）とGenerationPanelの予約機構（409を「予約」で吸収する仕組み）を廃止しJobLedger（生成ボタンと同じパネル内の台帳）へ統合、という3点が主な変更です。バックエンドAPIのchain対応自体（`loras`／`reference_video_id`等の受理）は無変更で、変わったのはフロントエンドのUI配置のみです。本書内のN2・N3節（後述）はこのリデザイン以前のスナップショット記述を含むため、該当箇所に注記を追加しています。詳細はフロントエンド`Docs/DEVLOG.md`§13を参照してください。

## この資料について

2026-07-11 のセッションで、バックエンド（`Nz-Videomni`）の検証用 Gradio WebGUI（`/ui`）に使い勝手の改修を一式入れました。詳細は `Nz-Videomni/Videomni_Backend_Specification.md` §12.2 と `Nz-Videomni/README.md` を参照してください。

この資料は、その改修を含めGradio GUIとフロントエンド（本命。`webui/src` 配下・React + TypeScript + Vite）の機能差分を追跡する引き継ぎメモです。優先度の決定や設計判断はここでは行わず、「バックエンド側の現状」と「フロントエンド側の現状（コードを確認した範囲）」を対比するところまでに留めます。着手時期・優先順位は別途オーナーの判断によります（2026-07-15時点では、優先順位・着手手順は正本 `FRONTEND_CATCHUP_WORKORDER.md` に整理されています）。

**2026-07-15の再構成で、本書は「実装済み」と「未実装の改修項目」の2部構成になりました。**

- **実装済み**: 2026-07-11時点の差分分析（旧・項目1〜7）と、07-11〜07-14のAPI契約変更（旧・§8-a〜8-g）。いずれも本セッションまでに解消済み、または調査のうえ対応不要と判定済みです。履歴の索引としてのみ参照してください。
- **未実装の改修項目**: 2026-07-15に本書を再棚卸しした際に新たに見つかった差分です。見出しは棚卸し時点のままで、着手が必要なものは残っていません（末尾の「まとめ」）。

---

## 実装済み（グループ1〜3で対応完了・または対応不要）

以下はいずれも決着済みの項目です。詳細な経緯（バックエンドの現状／フロントの現状の対比、修正内容）はフロントエンド`Docs/DEVLOG.md`§8〜§10に譲り、ここでは見出し・一行要約・状態・参照先のみ記載します。

### 2026-07-11差分（旧・項目1〜7）

| # | 項目 | 要約 | 状態 | 参照 |
|---|------|------|------|------|
| 1 | A2Vの Create 画面への移設 | 単発A2VをChainのサブモードからCreate画面の音声添付欄へ移設。Chainは Clips/V2V の2サブモードに整理（A2Vサブモードは廃止）。 | 解消済み | DEVLOG §9 |
| 2 | wav長のFrames自動調整／音声長事前チェック | ソース音声アップロード時に`fs.probeAudioDuration`（契約v6ブリッジ）でwav長を実測し、Frames候補を自動算出・反映。短すぎる場合は送信前にブロック。 | 解消済み | DEVLOG §9.5 |
| 3 | 生成中ボタンの無効化表示 | Create/Chainとも元から実装済みだった（`isGenerating`連動）。 | 対応不要（元々実装済み） | — |
| 4 | Clip Chain のPresetドロップダウン | `config.generation_presets`駆動のプリセットドロップダウンをChainに追加。`spill_free_frames`優先の推奨クリップ長を全スロットへ自動反映。 | 解消済み | DEVLOG §9.4 |
| 5 | モデル管理UI | `SettingsPanel`内に`GET /models`／`POST /pipeline/load`を使うモデル管理UI（4カテゴリ×ドロップダウン＋Refresh＋Load）を追加。 | 解消済み | DEVLOG §9.3 |
| 6 | Width/Heightのスナップ方式統一 | 手入力は自由、ステッパー／矢印操作時のみ64刻み等でスナップするGradio式に統一。 | 解消済み | DEVLOG §9 |
| 7 | プリセットの改名・追加 | `GET /config`の`generation_presets`を動的取得しているため、フォールバック定数の同期のみ確認。追加対応不要。 | 対応不要 | `useConfig.ts` / `defaultConfig.ts` |

### API契約変更（旧・§8-a〜8-g、07-11〜07-14分）

| # | 項目 | 要約 | 状態 | 参照 |
|---|------|------|------|------|
| 8-a | Clip Chainのクリップ上限 8→24 | `MAX_CLIPS`を24、`MAX_CHAIN_TOTAL_FRAMES`を11544（24×481）へ更新。`mockBridge.ts`のバリデーションも追随。 | 解消済み | DEVLOG §8.1 |
| 8-b | `chunked_upsample`フラグの新設 | Chain画面に送信トグルを追加。UI初期値は既定オンとし、常に値を明示送信。 | 解消済み | DEVLOG §8.2 |
| 8-c | チェーンのLoRA対応の前提解消 | `<lora:...>`タグをストリップする誤った前提コード・警告を撤去し、`loras`配列としてそのままchain APIへ送信。 | 解消済み | DEVLOG §8.3 |
| 8-d | チェーンの参照動画対応（α版） | `reference_video_id`と2つの強度スライダーをChain（Clipsサブモード限定）に追加。`clips=1`かつ`source_video`と排他という制約に対応。 | 解消済み（任意扱いだったが対応） | DEVLOG §8.4 |
| 8-e | ジョブポーリングのタイムアウト120分化 | フロントのジョブ監視は打ち切りタイムアウトを持たない非同期ポーリング構造のため、Gradio側の「120分」概念自体が対応不要と判定。 | 対応不要と判定 | DEVLOG §8.5 |
| 8-f | 尺の算術の反映 | `chain_math`由来の算術を`chainUtils.ts`へ純関数として転記し、Chain画面に「予想出力尺」プレビューと減算理由の注記を追加。 | 解消済み | DEVLOG §8.6 |
| 8-g | バッチA2V「就寝中一括生成」 | `BATCH_A2V_CSV_SPEC.md`（版1.0）準拠のCSVマニフェスト相互運用によるバッチA2VをCreate画面に実装。実機ゲート済み。 | 解消済み | DEVLOG §9.1 |

**8-gに関する重要な発見（引き続き参照）**: GradioのバッチランナーはchunkedUpsample（§8-b）をチェーンリクエストに明示送信していない、バックエンド側の既存ギャップが判明した。フロントエンドのバッチA2Vは常に明示送信する実装で先行しており、この点ではフロントエンドの方がバックエンドの既存実装より進んだ状態になっている（重複記載を避けるため、詳細はこの一行のみに留める）。

**8-gの「重要な発見」の後日談（2026-09-17追記・解消済み）**: 上のギャップは**Gradio側が追随して解消した**。Gradioのバッチアコーディオンにも「Chunked upsample mode (for VRAM 16GB)」のチェックボックス（既定オン・Clip Chainタブと同じ文言）が付き、バッチは`chunked_upsample`を真偽どちらでも明示送信するようになった（Generateタブの単発A2Vはキーごと送らない従来のままである）。同じ改修で行画像の強度の規則も揃い、行ごとの`<lora:名:強度>`タグも両GUIで解釈されるようになった。記録はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §114である。

**8-gに関する2件目の逆方向の差分（2026-08-12追記・2026-09-01解消済み）**: バッチのスキップ判定の上限とスキップ理由コードがフロントエンドとGradio側で食い違っていた件は、**Gradio側がフロントエンドの規約へ追随して解消した**。上限も理由コードも両GUI共通で、契約の正本はバックエンド[`BATCH_A2V_CSV_SPEC.md`](../../../Docs/BATCH_A2V_CSV_SPEC.md)である。オーナーの実機確認も2026-09-01に合格し、台帳は[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-138としてクローズ済みである（本書には一行のみ）。

### 設計判断を要した項目（グループ3、旧・項目1・6として上記に統合済み）

項目1（A2VのCreate画面移設）・項目6（Width/Heightスナップ方式統一）は、単純な機能追従ではなくオーナー判断を要する設計項目だったが、いずれも2026-07-15にオーナー判断のうえ解決済み（上表に統合済み）。

### 品質負債（実装済みではないが参考として残す）

以下はいずれも解消済みの品質負債であり、Gradio GUIとの機能差分そのものではないが、正本 `FRONTEND_CATCHUP_WORKORDER.md` のグループ3に記載があった経緯を残すため参照として残す。

- 実バックエンド（mockではない本物の生成エンジン）での通し確認は**2026-08-05に全項目合格済み**（手順書＝`Docs/REAL_BACKEND_CHECKLIST.md`冒頭のとおり§4.1〜§4.13すべてが全項目合格）。あわせて版数は**2026-09-06に1.0.0へ統一**（rc卒業。`Docs/DEVLOG.md` §112）。
- ルートREADMEの「M1マイルストーン」表記負債は解消済み（グループ3・項目14）。実態（1.0.0）に合わせて更新済み。

詳細は [`FRONTEND_CATCHUP_WORKORDER.md`](https://github.com/Rootport-AI/Nz-Videomni-Research/blob/main/Docs/FRONTEND_CATCHUP_WORKORDER.md) のグループ3・項目13/14を参照。

---

## 未実装の改修項目（2026-07-15 棚卸しで新規発見）

2026-07-11時点の差分分析（上記「2026-07-11差分」の表）はその日時点のスナップショットであり、以下はそれ以降にバックエンドで実装されたGradio GUIの機能のうち、本書がこれまで拾えていなかったものを2026-07-15に棚卸しして新たに発見した項目です。あわせて、既存項目だったバッチA2VのShared（共有キーフレーム）画像対応も、8-gの実装範囲外だったことが判明したためここに追加しています。

**2026-07-15追記（第1〜3陣を実装完了）**: 見出しは棚卸し時点のまま「未実装の改修項目」としていますが、このうちN1・N2・N3・N6・N7・N10・N11（第1〜3陣）は本セッションで実装を完了しました。各項目の末尾の追記と、節末の「まとめ」表を参照してください。残る能動的な実装対象はN4・N5・N8・N13（第4陣）のみです（N9は2026-07-15のオーナー決定で将来の研究課題へ降格）。

**2026-07-15追記**: N2・N4・N10・N13の「要確認」としていた前提はいずれもコード調査で解決済み。4件ともバックエンド変更ゼロ（フロント側の型拡張・配線のみ）で実装できることが確認できている。詳細は各項目の「依存関係」行を参照。

#### 優先度の付け方の原則（2026-07-15 オーナー方針）

- **ゴールは「Gradio GUIに存在する機能をすべてフロントエンドにも実装すること」。** 以下のN1〜N13のうち、N12（品質モード`two_stage_hq`ラジオ）とN9（ポーリング間隔・タイムアウトのユーザー設定欄）はいずれもオーナー決定（2026-07-15）により将来の研究課題へ降格したため、能動的な実装対象はそれらを除く**11件（N1〜N8・N10・N11・N13）**です。詳細はN12・N9の項目（下記「小粒項目」節）と`Docs/PENDING_TASKS.md`「将来の研究課題」節を参照してください。
- **優先度（着手順）は「機能の重要性」ではなく「実装の難易度と依存関係（順番）」で決めます。** ある機能Aが別の機能Bの土台になっていて、Aが無いとBを設計できないなら、Aの方が先＝優先度が高い、という考え方です。
- したがって本セクションは、旧版の `重要度[中/低]`（＝機能の重要性による分類）という軸を**廃止**し、各項目に **「難易度（小/中/大）」** と **「依存関係」** の2行を持たせ、末尾に **「推奨実装順（段階）」** を新設する形へ組み替えました。以前の「中／低」という重要度ラベルは、この方針のもとでは意味を持たないため削除しています。

書式は **バックエンドGradioの現状 / フロントエンドの現状（file:line）/ 差分 / 難易度 / 依存関係**。バックエンド現状・フロント現状・差分の事実記述（file:line）は従来どおり実コードで裏取り済みのものをそのまま保持し、今回は「難易度」「依存関係」の2行を新たに各項目のコードを読んで裏取りのうえ追加しています。並び（N1〜N13の番号）は識別子として維持し、着手の順序は末尾の「推奨実装順」で表現します。

#### Crop出力（crop_output）

**バックエンドGradioの現状**: Generate/Chainの両タブに切り抜き出力欄（チェックボックス＋width/height）がある。Generateタブは`gradio_ui/ui.py:426-431`、Chainタブは`ui.py:757-763`。`handlers.py`側で`crop_output`を組み立て、`/generate`（`handlers.py:588-590`付近）と各chainクリップ（`handlers.py:1019-1021`付近）の両方へ送出しており、プリセット選択時には全スロットへ自動入力される。

**フロントエンドの現状**: 型`CropOutput`自体は存在する（`webui/src/api/types.ts:14,52,113`）が、Create/Chain画面では**UI欄も送信も皆無**。`chainUtils.ts`の`buildChainRequest`（`chainUtils.ts:416`）、`useGenerationForm.ts`の`toGenerateRequest`（`useGenerationForm.ts:440`）とも`crop_output`を組み立てておらず、`CommonGenerationFields.tsx`にも欄が無い。`applyPreset`（`useGenerationForm.ts:306-318`）もcropを無視する。なお`CropOutput`型自体はバッチA2V経路（`modes/batch/buildA2vChainPayload.ts`・`batchRunner.ts`）では既に使われているが、これはCreate/Chainの本流とは別経路。

**差分**: crop出力がCreate/Chainの本流では丸ごと未実装（型のみ残置、バッチA2V経路にのみ部分的に存在）。

**難易度**: 中。型`CropOutput`とpayloadスロット（`GenerateRequest.crop_output`／`GenerateChainRequest.crop_output`、`api/types.ts:52,113`）は既存で、バッチA2V経路（`buildA2vChainPayload`）では既に`crop_output`を常時送出済み。不足しているのはUI欄と、本流2経路（`useGenerationForm.toGenerateRequest`／`chainUtils.buildChainRequest`）での組み立てだけ。`SizeFields`（`CommonGenerationFields.tsx`、Create/Chain共用）と同じ「primitiveなvalue/limit/callbackを受け取る共有コンポーネント」方式で`CropOutputField`を1つ新設すれば、両画面へ同じ部品を配線できる。

**依存関係**: 単発の共有UIコンポーネント新設で、Create本流とChain本流の**両方に同時に効く**（1コンポーネント→2画面）。他のN項目の土台にはならない。前提となる型・送信スロットは既に揃っているため外部ブロックは無い。（※バッチA2Vパネルのcrop欄も未露出だが、本項の範囲はCreate/Chain本流に限定——関連ギャップとして別途認識。2026-09-16 に解消。下の追記を参照）

**2026-07-15追記（実装済み）**: 共有`CropOutputField`を新設し、Create画面・Chain画面の両方に配線した。LTX23は解像度が32で割り切れる必要がある（VAE〔動画を圧縮・復元する部品〕の空間圧縮率が32倍のため）ため、当初は入力値を32刻みにスナップし、生成サイズを超えないよう検証するロジックを入れていた。バッチA2V画面のCrop対応は今回のスコープからは見送った（上記「関連ギャップ」として引き続き未対応）。

**2026-07-17追記（32刻みスナップを撤廃）**: オーナーの実機フィードバックを受け、32刻みスナップは撤廃した。現在は「32以上・生成サイズ以下の任意整数」を自由入力でき、丸め込みは行わない（プリセット適用時は各プリセットの`crop_output`値をそのまま反映し、`crop_output`を持たないプリセットを適用した場合はクロップをオフへ戻す）。詳細は`DEVLOG.md`§14.3を参照。

**2026-09-16追記（関連ギャップの解消）**: バッチパネルにCrop**欄**は引き続き作らないが、Create画面の「出力をクロップ」の値を黙って継承し（a2v・i2v両モード、開始時に凍結）、Create側と同じ開始ゲート（クロップが生成サイズ超なら開始不可）を入れた。これでN1の「関連ギャップ」は閉じた。なお本項の以前の記述「バッチA2V経路では既に`crop_output`を常時送出済み」は「キーを常に送る（値は常に`null`）」の意味で、Create側の値を継承していたわけではない。設計正本は[`BATCH_A2V_I2V_MODE.md`](BATCH_A2V_I2V_MODE.md) §2.11。実機ゲートは[`REAL_BACKEND_CHECKLIST.md`](REAL_BACKEND_CHECKLIST.md) §4.19（2026-09-16に実機ゲート全合格、バックエンド台帳§4-14はCLOSED §3-153へ移送済み）。

**2026-09-16追記（自由入力化）**: 上の「自由入力でき、丸め込みは行わない」は当時は不正確で、32刻みのスナップは無くなっていたが上下限（32・生成サイズ）へのクランプが打鍵ごとに残っていた。2026-09-16にそのクランプも撤去し、文字どおり自由入力になった（空欄は`NaN`で持ち、判定は`isCropOutputValid`とGenerateゲートに一本化。設計の記録はフロントエンド[`DEVLOG.md`](DEVLOG.md) §121、実機ゲートは[`REAL_BACKEND_CHECKLIST.md`](REAL_BACKEND_CHECKLIST.md) §4.21）。

#### IC-LoRAコントロールLoRAの選択ドロップダウン

**バックエンドGradioの現状**: `adapter`ドロップダウン（`config.model.ic_loras`＝canny/pose/upscaler等から生成、`ui.py:530-533`）＋`adapter_strength`スライダー（`ui.py:534-537`）があり、選択されたLoRAは`_combine_generate_loras`（`handlers.py:319`、呼び出しは`handlers.py:672-673`）が自動で`loras[]`へ付与する。

**フロントエンドの現状**: `ic_loras`参照は皆無。コントロールLoRAはユーザーが`<lora:名:強度>`をプロンプトへ手打ちする方式で機構自体が異なる。

**差分**: ドロップダウンによる選択式UIが無く、手打ちタグ方式に一本化されている（機構差）。

**難易度**: 中。UIの置き場自体はCreate/ChainのIC-LoRA参照ブロック（既存）＝N3で整えるCreate側ブロックと共有できるが、選択されたLoRAをsubmit時に`loras[]`へ合成するロジック（Gradioの`_combine_generate_loras`相当）が新規に要る。

**依存関係**: 【確認済・2026-07-15】**A案（`/config`の`model.ic_loras`のキーを列挙）に決定**。オーナー方針「Gradio UIに近い挙動」に合致するのがA案で、Gradioの`build_adapter_choices`（`gradio_ui/adapters.py:28-43`）は`config.model.ic_loras`のキーをkindフィルタなしでそのままドロップダウンにしている。B案（`GET /loras`の`kind==="control"`抽出）は`services/lora_registry.py`の`lora_dir`スキャンとpreprocess/safetensorsヘッダ由来の算出`kind`を経由するため、`model.ic_loras`と**同一集合にならない**（例: `pixel-spatial-upscaler-x2`は`preprocess=none`でヘッダ次第ではstyle判定になりB案から欠落し得る）。前提だった「データソース未整備」も解消済み——`/config`は`AppConfig`を丸ごと`model_dump()`で返しており（`api/status.py:35-38`）、`model.ic_loras`（`config.py:101`、`config.yaml:42-56`に3件: pixel-spatial-upscaler-x2／canny-control／pose-control）を**既に含む**。よって**バックエンド変更不要**、フロントの`AppConfig`型に`model.ic_loras`を足すだけで実現できる（キーのみ列挙・pathは非露出・ラベルはGradioの`ADAPTER_FRIENDLY`相当の固定名で再現）。置き場の土台としてN3（Create側IC-LoRAブロックの整備）が先行しているとN2の実装が楽、という点は従来どおり。

**2026-07-15追記（実装済み）**: 決定していたA案のとおり、`/config`の`model.ic_loras`のキーからドロップダウンの選択肢を生成する形で実装した。選択すると`<lora:名:1.0>`タグがプロンプトへ自動挿入される。あわせて、IC-LoRAを選んだ状態で参照動画が未設定だと送信できないようにするゲートも追加した（LTX23のIC-LoRAは参照動画が必須で、無いと422エラーになるため）。これにより`Docs/PENDING_TASKS.md`§2（Create画面のIC-LoRA参照動画のUI非強制）も同時に解消している。

※この段落は2026-07-15時点のスナップショットです。2026-07-17のIC-LoRA UI再設計（第5波）により、上記の「タグ自動挿入」方式は廃止されました。現在はプロンプトタグを一切使わず、Create画面の参照動画アコーディオン内にある状態持ちドロップダウン（「なし」付き・選択保持）＋LoRA重みスライダー（既定1.0）へ入口が分離されています。手打ちタグは自動でパネル選択へ移行（強度引き継ぎ・トースト通知）されるうえでプロンプトから除去され、送信時は制御LoRAが`loras`配列の先頭にマージされます。詳細は`DEVLOG.md`§15、`README.md`のIC-LoRA reference video節を参照。

#### Create画面のIC-LoRA強度スライダー（conditioning_attention_strength/reference_video_strength）

**バックエンドGradioの現状**: `control_adherence`（`ui.py:538-542`）／`reference_strength`（`ui.py:543-547`）の2スライダー。`handlers.py:681-684`で、1.0未満の場合のみ`conditioning_attention_strength`／`reference_video_strength`として送信する（既定1.0は省略、互換維持）。

**フロントエンドの現状**: **Chain画面（Clipsサブモード）には両スライダーが実装済み**（`ChainScreen.tsx:474-485`、8-d対応分）。**しかしCreate画面だけ欠落**している。`GenerationForm.tsx`のIC-LoRA節はpick/change/clearのみで強度スライダーが無く、`useGenerationForm.ts`は`reference_video_id`しか送らない（`conditioning_attention_strength`／`reference_video_strength`の送信経路が無い）。
※この段落は2026-07-15時点のスナップショットです。下記「2026-07-15追記（実装済み）」のとおり、この直後のセッションでCreate画面にも両スライダーを実装しています。その後2026-07-16〜17のUIリデザインでChain画面のサブモードUI自体（Clips/V2Vの切り替えボタン、参照動画欄）が削除されているため、現在この差分記述自体が過去のものです。

**差分**: Create/Chainの実装差でもある——Chainには8-dで対応済みなのに、Createには未展開のまま。

**難易度**: 小〜中。Chainに完全実装済み（`ChainScreen.tsx:474-485`の`ReferenceStrengthField`、範囲定数は`chainUtils.ts:51-53`に既に共有可能な形で存在）で、実質は**Chain→Createの移植**。ただし着手には3つの前提作業がある: (1)`ReferenceStrengthField`はChainScreen.tsxローカル定義なので共有モジュールへ抽出、(2)`GenerateRequest`型（`api/types.ts:48-66`）に`conditioning_attention_strength`/`reference_video_strength`が**未宣言**（現状これらは`GenerateChainRequest`にしか無い）ので型に2フィールド追加、(3)`useGenerationForm.toGenerateRequest`（`useGenerationForm.ts:440-459`。現状`reference_video_id`しか送らない）へ`!= null`ガードでの送信経路を追加。

**依存関係**: (1)で抽出する共有`ReferenceStrengthField`と、Create側IC-LoRAブロックの整備が、**N2（curatedドロップダウン）のUI置き場の土台**になる。したがってN2より先に着手するのが妥当。バックエンドは8-dで既に両強度を受理済みのため外部ブロックは無い。

**2026-07-15追記（実装済み）**: `conditioning_attention_strength`・`reference_video_strength`の2スライダーを、Chain画面の実装から移植する形でCreate画面にも追加した。あわせて「参照動画を使うならLoRA（`loras`）が非空でないと送信できない」というゲートも新設し、従来`reference_video_id`だけが無条件送信されていた潜在バグ（`loras`が空だとバックエンドが422で拒否する）も是正している。

#### 設定の「危険ゾーン」（パイプラインunload・完了ジョブ一括purge）

**バックエンドGradioの現状**: パイプラインunload（`api.unload_pipeline()`、`ui.py:248-250`。UI側は`ui.py:1030-1040`の危険ゾーン節）と、完了ジョブ一括purge（`handlers.py:1229`の`delete_finished_jobs`、`ui.py:1811-1812`でボタンに接続）。

**フロントエンドの現状**: `purge`／`unload`に該当する実装は皆無。`SettingsPanel.tsx`は言語切替・backend URL・モデル管理（`ModelsPanel`）のみで構成されている。

**差分**: 危険ゾーン相当の機能が丸ごと未実装。

**難易度**: 中。SettingsPanelには`ModelsPanel`という「自己完結サブセクションを足す」パターンが確立済み（`SettingsPanel.tsx:126`、`ModelsPanel.tsx`）なので、危険ゾーンも同じ構造で追加できる。ただしAPI側の下ごしらえが要る: 現状`ApiClient`（`api/client.ts`）には**unload系メソッドが存在しない**（`getStatus`/`loadPipeline`等はあるがunloadは無い）。purge（完了ジョブ一括削除）は既存の`deleteJob`（`api/client.ts:143`）を`JobsContext`の完了ジョブ集合へループ適用すれば一括APIを足さずに実装できる。

**依存関係**: 【確認済・2026-07-15】`POST /api/v1/pipeline/unload`が実在する（`api/pipeline.py:96-102`）。body不要、戻りは`{pipeline_loaded, state}`、ジョブ実行中は409、`require_auth`付き（既定`api_key: null`の運用では認証不要）。**バックエンド追加不要**で、`ApiClient`へ`unloadPipeline()`を1メソッド足すだけでよい。purge（完了ジョブ一括削除）も新規エンドポイント不要で、既存の`listJobs`＋`deleteJob`（`api/client.ts`）ループで実現できる（Gradioの`delete_finished_jobs`と同型）。いずれも既存資産の組み合わせで、他N項目の土台にはならない独立項目。

**2026-07-15追記（実装済み）**: SettingsPanel最下部に「危険ゾーン」節を新設した。(1) パイプライン解放（unload、モデルをVRAMから降ろす操作）は`api/client.ts`に新規追加した`unloadPipeline()`から`POST /api/v1/pipeline/unload`を叩く。ジョブ実行中は409（`JOB_BUSY`）が返るため、その場合は「解放できません」とインライン表示する。(2) 終了ジョブ一括削除（purge）は、`listJobs`から完了・失敗・キャンセルの3状態（実行中・待機中は対象外）のジョブを抽出し、既存の`deleteJob`を1件ずつ逐次呼び出す形で実装した。Gradioの`delete_finished_jobs`にならい、1件の削除失敗が他件の削除を止めないよう個別に例外を握りつぶし、成功件数を数える設計にしている。結果表示は「対象なし／全件成功／部分・全失敗」の3分岐で、SettingsPanelの既存の慣習に合わせトーストではなくインライン表示とした。新規`shell/useDangerZone.ts`（ロジック）と`shell/DangerZonePanel.tsx`（表示）を追加し、バックエンド側の変更はゼロ。詳細はフロントエンド`Docs/DEVLOG.md`§12.8を参照。

#### バッチ表の行内編集

**バックエンドGradioの現状**: 表上でのプロンプト直接編集（`ui.py:1402`の`on_batch_prompt_edit`、`batch_table.edit`接続は`ui.py:1418`）、行別画像割当ドロップダウン（`ui.py:639-641`の`batch_img_dd`）、共通プロンプトの選択行への流し込み（`ui.py:644-645`の`batch_copy_common_btn`、ハンドラは`ui.py:1467`の`on_batch_copy_common`）、行のWaiting戻し（`ui.py:646-647`の`batch_regen_btn`）。

**フロントエンドの現状**: `BatchTable.tsx`（`webui/src/modes/batch/BatchTable.tsx:33-86`）は読み取り専用＋行ごとの「Reset to Waiting」ボタンのみ（`BatchTable.tsx:70-79`）。画像割当・共通プロンプトのコピーは無い。外部CSV/Excelでの直接編集はランナー側が尊重する設計のため、行内編集自体が無くても運用は成立している。

**差分**: バックエンドは表上の直接編集＋行別画像割当＋共通プロンプト流し込みの3操作を持つが、フロントはリセットボタンのみ。

**難易度**: 中。`BatchTable.tsx`は読み取り専用（`BatchTable.tsx:33-86`）なので、編集セル→`rows`状態への書き戻し→manifest CSVへのflushという経路を新設する。ただしその書き戻し＋flushのパターンは`useBatchForm`に既存（`resetRowToWaiting`／`flushManifest`、`useBatchForm.ts:258-317`）なので、それに倣える。3操作（prompt直接編集・行別画像ドロップダウン・共通プロンプト流し込み）分のUIとハンドラが増える。

**依存関係**: バッチ機能内で完結。行別画像割当はN7の「共有キーフレーム画像」とは別概念（行ごとのファイル名指定 vs 全Shared行への共通画像）なので、N7との土台共有は薄い。他N項目の土台にはならない独立項目。

**2026-07-15追記（実装済み）**: バッチ表の各行に3操作を実装した。①プロンプト直接編集（`<input>`。`onChange`で行の`prompt`を即座にin-memory更新し、`onBlur`で`flushManifest`（既存のアトミック書込み関数。`WRITE_LOCKED`時のautosaveフォールバックも既存のまま流用）を呼んでCSVへ確定する2段構え。打鍵のたびにCSVへ書き込むI/O過剰を避ける設計）。②共通プロンプト流し込み（各行のボタンでCreate画面の共通プロンプトをその行の`prompt`へコピー。ボタン押下という離散操作なので即`flushManifest`）。③行別画像割当（`<select>`。選択肢は`scan()`実行時に`fs.listFiles`〔既存の契約v6ブリッジ〕で画像フォルダを列挙し名前順にソート、先頭に`Shared`を固定で付与。画像フォルダを切り替える／クリアすると直前フォルダの一覧を即座に破棄し、次の`scan()`まで選択肢を`Shared`のみへ収縮させる。選択値が現在値と同じ場合はCSVへ書き込まないno-op抑制、空文字選択は`Shared`へ正規化）。行の`prompt`列はCSV仕様§8に従い`parseLoraPrompt`を通さず生文字列のまま保存する。編集は生成実行中に加えスキャン中（`isScanning`）も無効化する（敵対的レビュー指摘L1を反映済み。詳細は`Docs/DEVLOG.md`§12.9）。バックエンド・ブリッジ契約の変更はゼロ（`fs.listFiles`は既存の契約v6メソッド）。詳細はフロントエンド`Docs/DEVLOG.md`§12.9を参照。

**整合注記（2026-07-18）**: バッチA2VのCSV状態管理（`batch_a2v_manifest.csv`・上記の`flushManifest`書き戻し・`WRITE_LOCKED`時のautosaveフォールバック）は、この日の設計判断でステートレス化のため全廃された。上記段落が説明する「CSVへの書き戻し」機構自体はもう存在せず、行編集（プロンプト直接編集・共通プロンプト流し込み・画像割当）はメモリ内でのみ保持される。詳細は`Docs/DEVLOG.md`§26.3。

#### V2V結合のクロスフェード長（handle_crossfade_ms）

**バックエンドGradioの現状**: 150/300/500msの選択ドロップダウン（`ui.py:709-714`）を`/jobs/{id}/join`へ送信する。

**フロントエンドの現状**: `JoinControls.tsx:70`が`apiClient.joinJob(job.job_id)`をbodyパラメータ無しで呼んでおり（`api/client.ts:144-145`付近）、サーバー既定の300ms固定になる。`api/types.ts:162`付近に「M6ではUIノブ未露出」と明記されている。

**差分**: バックエンド・フロントとも`handle_crossfade_ms`の概念自体はあるが、フロントにはユーザーが値を選ぶUIが無く常に既定値300ms固定という挙動差がある。

**難易度**: 小（クイックウィン）。プラミングは既に**100%整っている**——型`JoinRequestBody.handle_crossfade_ms`（`api/types.ts:163-166`）と`apiClient.joinJob(jobId, body)`（`api/client.ts:144-145`。`body`を受け取り`/join`へ透過）は完成済みで、`JoinControls.tsx:66`が`joinJob(job.job_id)`をbody無しで呼んでいるだけ。150/300/500msのドロップダウンを1つ足して`{ handle_crossfade_ms }`を渡すのみ。

**依存関係**: なし。他項目にも依存されない、単独完結のクイックウィン。

**2026-07-15追記（実装済み）**: 150/300/500msから選べるドロップダウンを`JoinControls.tsx`に追加し、`{ handle_crossfade_ms }`をjoin APIへ送信するよう実装した。

#### バッチA2VのShared共有キーフレーム画像

**バックエンドGradioの現状**: バッチ表で`image=Shared`の行は、Generateタブのキーフレーム欄（kf1〜5、スロット1＝frame_idx0が必須ゲート）に設定した画像を、全Shared行のconditioningへ付与する（実処理は`_build_conditioning`＝`batch.py:433-454`、共有画像ループは`batch.py:441-447`。`shared_images`フィールド定義は`batch.py:162`、必須ゲートの検証は`batch.py:667-678`。※参照動画用の`_ensure_ref_video`〔`batch.py:479-485`〕とは別関数）。

**フロントエンドの現状**: `batchRunner.ts`の`resolveConditioning`（`batchRunner.ts:355-361`）は`IMAGE_SHARED`を無条件で`[]`に解決しており、共有画像を入力するUI自体も無い（`useBatchForm.ts:143-146`のドキュメントコメントに「Generate-tabの共通i2vキーフレームは未解決」と明記）。なお、バックエンド相当のロジックを実装した純関数`resolveConditioningImages`（`buildA2vChainPayload.ts:76`）は存在するが、`batchRunner.ts`からは呼ばれておらず、本番未配線のデッドコードになっている。

**差分**: Shared行の共有キーフレーム画像対応が丸ごと未実装（実装済みの純関数はあるが未配線）。

**難易度**: 中。土台が既にかなり揃っている——(a)バックエンド相当ロジックの純関数`resolveConditioningImages`（`buildA2vChainPayload.ts:76`）が実装済みで、現在デッドコード、(b)共有画像の入力UIには既存の`useKeyframes`（`useKeyframes.ts`。config＋bridgeを受け取り`conditioningImages`を返す）をそのまま再利用できる。不足は(1)バッチパネルへの共有画像入力UI（`useKeyframes`再利用）、(2)`BatchRunnerSettings`（`batchRunner.ts:72-83`）に`sharedImages`フィールド追加＋run開始時に凍結、(3)`batchRunner.resolveConditioning`（`batchRunner.ts:355-361`。現状`IMAGE_SHARED`を無条件`[]`）を既存純関数`resolveConditioningImages`呼び出しへ差し替え。

**依存関係**: バッチ機能内で完結。必要な土台（純関数＋`useKeyframes`）は既に存在するため「デッドコードの配線＋UI追加」が主眼で、外部ブロックは無い。他N項目の土台にはならない。

**相互参照**: この項目は`Docs/PENDING_TASKS_CLOSED.md`§3-2「バッチA2Vの共有キーフレーム画像（Shared条件付け・N7）の追随」（4段階再編前の旧§6）にも登録済みで、同書側でも実装済み・クローズ済みとして記録されている。同書では「仕様が確定した機能パリティの取りこぼしであり研究要素がないため、2026-07-15に『近日中の改修項目』へ格上げした」と記載されている。

**2026-07-15追記（実装済み）**: バッチA2VのCSVで`image`列が「Shared」の行に、共有キーフレーム画像群を条件付けとして流し込む配線を実装した。Gradio原典`batch.py`の`_validate()`に準拠し、実行対象行にShared行が含まれる場合は`frame_idx=0`の共有キーフレームが1枚必須というゲートも追加している（無ければ実行開始をブロックする）。これにより`Docs/PENDING_TASKS_CLOSED.md`§3-2（4段階再編前の旧§6）も完了・クローズ済みである。

### 小粒項目（旧・［低］軽微。機能重要性ではなく実装規模が小さいという意味）

以下は旧版で「［低］軽微」とまとめていた項目群。機能重要性による分類ではなく実装規模が小さいものが多い、というだけの区分に読み替える（オーナー方針では全項目が実装対象）。各項目の末尾に難易度・依存関係を付す。

- **N8 テーマ切替dark/light**: Gradio＝`ui.py:951-954`のドロップダウン（JS側トグルは`ui.py:1099-1102`）。フロント＝該当実装皆無。
  - **難易度**: 中。dark/lightのテーマ基盤（CSS変数＋ルート属性＋永続化）を**新規に**入れる必要がある（現状は各`.css`が色を直接指定）。UIトグル自体は小さいがインフラ導入分がある。
  - **依存関係**: 独立インフラ。他N項目の土台にはならない（逆に他項目もこれを前提としない）。
  - **着手前調査メモ（2026-07-15追記、次担当が自力調査せず済むよう先出し）**:
    - **既存の部分的なCSS変数基盤**: `webui/src/index.css:1-15`の`:root`に`color-scheme: dark`と`--bg`／`--bg-raised`／`--border`／`--text`／`--text-muted`／`--accent`／`--accent-bg`／`--accent-border`／`--success`／`--success-bg`／`--danger`／`--danger-bg`のCSSカスタムプロパティが既に定義されている。ただし値はdark固定で、light用の値・`data-theme`等のルート属性・トグル機構はいずれも無い。N8はこの変数群をlight/dark両対応へ拡張し、直値指定の箇所を変数参照へ寄せていく形が土台として使えそうだが、実際の設計判断は着手時に行うこと。
    - **色を直接指定している代表的な`.css`ファイル**（変数を経由せず16進数・rgba直値を使っている箇所の例。CSS変数化の起点候補）:
      - `webui/src/App.css:80`（`color: #fff;`）、`webui/src/App.css:93`（`background: #4a93ea;`）
      - `webui/src/shell/SettingsPanel.css:4`（`background: rgba(0, 0, 0, 0.5);`）、`webui/src/shell/SettingsPanel.css:163`（`color: #fff;`、`.btn-danger:hover`）
      - `webui/src/shell/AppShell.css:120`（`box-shadow: 0 4px 16px rgba(0, 0, 0, 0.32);`）、`webui/src/shell/AppShell.css:145`（`border-color: #d9a441;`、`.toast-warning`）
      - `webui/src/modes/create/CreateScreen.css:132-134`（`color: #d9a441; background: rgba(217, 164, 65, 0.16); border-color: rgba(217, 164, 65, 0.5);`）、`webui/src/modes/create/CreateScreen.css:230`（`background: #000;`）
      - `webui/src/jobs/jobs.css:105`（`background: #000;`）、`webui/src/jobs/jobs.css:120-121`（`color: #d9a441; background: rgba(217, 164, 65, 0.16);`、`.badge-running`）
      - （網羅ではなく代表例。上記6ファイル〔`index.css`のCSS変数定義12箇所を含む〕で直値の16進数／rgba指定が計28箇所確認できる。着手時に全箇所を洗い出すこと。）
    - **永続化先候補**: `webui/src/shell/useSettings.ts`が、現状唯一の設定永続化基盤（ネイティブブリッジの`settings.get`／`settings.set`、実体は`%LOCALAPPDATA%\NzVideomni\settings.json`）で、backend URLの永続化に使われている。現状は`baseUrl`のみを扱う設計（`UseSettingsResult`が`baseUrlInput`／`submit`のみ）なので、テーマ設定を永続化するにはこのフック（またはbridge契約の`settings.*`）をテーマ値も扱えるよう拡張する必要がある。拡張方針自体は着手時に判断すること。
  - **2026-07-15追記（実装済み）**: 設定画面に言語トグルの隣、dark/lightトグルを追加した。永続化先候補として挙げていた`useSettings.ts`（ネイティブブリッジ経由）は採用せず、**`localStorage`単独**（キー`nzvideomni.theme`、既定`dark`）とする設計判断とした——`i18n`の言語選択が既に`localStorage`単独で完結している前例に倣ったもので、native側（C++）・ブリッジ契約・`mockBridge`はいずれも変更していない。新規`shell/ThemeContext.tsx`に`ThemeProvider`／`useTheme`を`LanguageContext.tsx`と同型（コンテキスト＋プロバイダ＋フック＋`localStorage`読み書きヘルパー）で実装し、`AppShell.tsx`の最外周（`LanguageProvider`より外側）に配置した。`index.css`を`:root`＝dark既定＋`:root[data-theme="light"]`上書きの構成へ再編し、色をCSS変数化（新規`--warning`／`--warning-bg`／`--warning-border`を追加し、`CreateScreen.css`・`jobs.css`に散在していた`#d9a441`直値を置き換え）。**動画プレビューの黒背景（`CreateScreen.css`の`.result-video { background: #000; }`、`jobs.css`のサムネイル背景）とボタンの白文字（`App.css`／`SettingsPanel.css`の`color: #fff`）は両テーマ共通で意図的に据え置き**（テーマ変数化していない）。`main.tsx`で`createRoot(...).render(...)`の前に永続化済みテーマを同期適用し、初回描画時のちらつき（FOUC）を回避している。lightパレットの色調はオーナー承認済み。詳細はフロントエンド`Docs/DEVLOG.md`§12.9を参照。
- **N9 ポーリング間隔・タイムアウトのユーザー設定欄**: Gradio＝`ui.py:969-972`の`poll_interval`／`poll_timeout`欄。フロント＝`useGeneration.ts`で`POLL_INTERVAL_MS = 1_000`（`useGeneration.ts:9`）固定・無期限ポーリング。※§8-eで「フロントは打ち切りデッドラインを持たない非同期ポーリング構造のため対応不要」と既に判定済みだが、それとは別に「間隔をユーザーが変更できる設定欄」自体はGradio側にのみ存在する。
  - **難易度**: 中。`useGeneration.ts:9`の`POLL_INTERVAL_MS`と`batchRunner.ts`の`DEFAULT_POLL_INTERVAL_MS`をユーザー設定化するには、`useSettings`（現状はbackend URLのみ、`shell/useSettings.ts`）の永続化を拡張し、値を各poll consumerへ伝播させる必要がある。
  - **依存関係**: settings基盤への加筆はあるが独立。他項目の土台にはならない。
  - **【将来の研究課題へ降格、2026-07-15 オーナー決定】**: 現物のコードで確認したところ、フロントのジョブ進捗ポーリングは堅牢で機能的な問題がない。ジョブ一覧の常設ポーリングは`useJobsPoll.ts`が`GET /jobs`を2秒間隔（`DEFAULT_INTERVAL_MS = 2_000`）で回し、投げたジョブ専用の別ポーリングが`GET /jobs/{id}`を1秒間隔で回す。いずれも無期限だが、タイムアウトで進捗取得が止まるといった不具合は存在しない。さらに本番コードにはコンソールログが一切なく（`console.*`は本番0件）、ポーリングはコンソールを汚さない静かなfetchになっている。したがってN9は、ユーザーが解決すべき機能的問題があるわけではなく「Gradioにある操作つまみがフロントに無いだけ」の見た目パリティであり、N12と同じ扱いで能動的な実装対象（N1〜N13）から外し、追跡は`Docs/PENDING_TASKS.md`「将来の研究課題」節へ移す。**復活条件は「ポーリングまわりで何らかの不具合を発見した場合、またはユーザーからの要望があった場合」**とする。
- **N10 生の`/config` JSONビューア**: Gradio＝`ui.py:974-978`の`server_config_json`（`gr.JSON`）。フロント＝該当UI無し。
  - **難易度**: 小（クイックウィン）。`getConfig`は型上`AppConfig`へcastしているが、実body（`backend.request GET /config`）は全セクションを含む。生bodyを取り直して整形表示するだけ。SettingsPanelのサブセクションとして追加できる。
  - **依存関係**: なし。副次的に、N2で必要な`model.ic_loras`が実bodyに含まれるかの確認手段にもなる。
  - **状態（2026-07-15）**: 実装済み。SettingsPanelのサブセクションとして、`/config`の生JSONをそのまま整形表示するビューアを追加した。その後の敵対的レビューで、生JSON表示が`server.api_key`（APIキーの値）まで平文で出してしまう漏れ（重大度HIGH）が判明したため、表示直前に`redactConfigForDisplay`（新規`shell/redactConfig.ts`）で`server.api_key`を固定トークン`"***"`へ伏字化するよう是正済み（詳細は`Docs/DEVLOG.md`§12.7）。**この結果、N10ビューアとN13バッジの表示方針は「鍵の値は画面に出さない」で整合している。**
- **N11 spill-free（解像度→快適フレーム上限）一覧表**: Gradio＝`ui.py:980-984`付近の`spill_table`（`gr.Dataframe`）。フロントはこのデータをChainのプリセット自動入力（実装済み項目4）にインライン活用しているため部分対応と言えるが、独立した一覧表としては存在しない。
  - **難易度**: 小（クイックウィン）。データ`config.limits.spill_free_frames`は既に`AppConfig`（`api/types.ts:281`）にあり、`chainUtils.recommendedClipFrames`で使用中。既存データを表として純描画するだけ。
  - **依存関係**: なし。
  - **状態（2026-07-15）**: 実装済み。設定画面に、解像度ごとの快適フレーム上限（spill-free frames）一覧表を独立したセクションとして追加した。
  - **2026-09-17追記（表を差し替えた）**: この一覧表は、レガシー表`spill_free_frames`だけの1列から、**4列の「快適上限の目安」表**になった——「2.3 既定」（レガシー表の配信値そのまま）・「2.3 全on(Q4, Q6)」「2.5」（配信されるトークン予算を、Createの快適上限マーカーと同じ換算関数でフレーム数へ直したもの）・「2.5 Q6」（バックエンド`Docs/COMFORT_LIMIT_TABLE.md` §10の実測点。この列だけが静的な値で、他は配信値から描く）。見出しの(Q4, Q6)は`COMFORT_LIMIT_TABLE.md` §11の結論による。**アクティブなベースモデルの系統がLTX系でないとき（未接続を含む）は節ごと出さず**、表は横スクロールするラッパに入れてパネルの幅と縦スクロールを変えない。実装の記録は`Docs/DEVLOG.md` §123。

    > **更新（§149）**: 2026-10-06 に 7 列すべてを配信行から描く形に変えた（静的な列は無い。`COMFORT_LIMIT_TABLE.md` 第 1.1 節）。

- **N12 品質モード`two_stage_hq`ラジオ**: Gradio＝`ui.py:400-404`（Generateタブ）／`ui.py:733-737`（Chainタブ）。**バックエンドが値を無視する非機能プレースホルダ**（`ui.py:314`のコメントに「two_stage_hq is not yet consumed by the backend」と明記）であるため実害は無い。フロント＝該当UI無し。
  - **【将来の研究課題へ降格・クローズ、2026-07-15 オーナー決定】**: `two_stage_hq`は非量子化モデル（量子化していないフル精度のモデル）を動かすためのモードとして、API列挙型（`Nz-Videomni/api/models.py:89,310`の`pipeline: Literal["distilled","two_stage_hq"]`）とGradio UIのラジオにモック（枠）のみ用意されたもの。非量子化モデルを動かせるハイスペックな開発マシンをオーナーが所有していないため実装を保留しており、将来そうしたマシンを購入した際にバックエンド側（`engine/`）から再開発する予定（Gradio側も「バックエンド未対応（backend support pending）」と明示——`gradio_ui/i18n.py:44,495`）。よって本バックログの能動的な実装順（N1〜N13の着手対象）からは一旦クローズし、追跡は`Docs/PENDING_TASKS.md`「将来の研究課題」節へ移す。（現行`distilled`の内部two-stage〔Stage1半解像度→x2アップスケール→Stage2〕とは別の、フル精度モデル向けの高品質種別であり混同しないこと。）
- **N13 API-keyバッジ**: Gradio＝`ui.py:961-963`（`api_badge`本体。接続セクション見出しは956-957、`base_url_box`は958-960。base_urlとapi-keyはいずれもビルド時固定、バッジは`badge_set`／`badge_unset`の表示のみ）。フロント＝base_url編集欄はあるがバッジ表示は無い。
  - **難易度**: 小（表示のみ）。前提は確認済み（下記）。
  - **依存関係**: 【確認済・2026-07-15】フロントには元々api-key概念が無い（`settings.*`契約は`baseUrl`のみ、`api/client.ts`に認証ヘッダ付与なし）。**ただし「api-keyが設定済みか」の表示だけなら、`/config`の`server.api_key`（`model_dump()`で全dumpに含まれる、`api/status.py:35-38`）を`AppConfig`型へ露出して`!= null`判定すればよく、バックエンド変更不要**——バッジ単体は実質クイックウィン（第1陣級）に前倒し可能。認証を実際に送信する運用まで要る場合のみ、`settings.*`と`api/client.ts`へのapi-key概念の新規追加が別途前提作業になる。留意（記録のみ）: 現状`/config`はapi-key**値そのもの**をワイヤに載せている（既存挙動）。有無だけを返す伏字化はバックエンド側の判断事項。
  - **相互参照（2026-07-15）**: N10（生の`/config` JSONビューア）は既に`server.api_key`を伏字化済み（`redactConfigForDisplay`。`Docs/DEVLOG.md`§12.7）。したがってN13のバッジを「設定済みか否かの真偽値のみ表示・鍵の値は出さない」で実装すれば、N10との表示方針は一貫する（N13着手時に「N10がまだ平文で出しているのでは」と気にする必要はない）。
  - **2026-07-15追記（実装済み）**: SettingsPanelに「APIキー設定済み／未設定／不明」のバッジを追加した。`/config`の`server.api_key`の**有無（真偽）だけ**を判定して表示し、鍵の値そのものは画面へ一切出さない（N10の伏字化方針と整合）。判定は新規純関数`shell/apiKeyStatus.ts`が担い、値が非null・非空文字列なら「設定済み」、明示的にnull・空文字なら「未設定」、フォールバック構成（サーバー未接続などで実際の設定を確認できない状態）を使っている場合は「不明」を返す3値の設計にした。バッジの見た目は新設した中立色スタイル`.badge-neutral`（`App.css`）を使用。型面では`api/types.ts`の`AppConfig`に`server?: { api_key?: string | null }`をoptionalで追加しており、判定規約はN10で使っている`redactConfig.ts`の判定条件と一致させている。バックエンド側の変更はゼロ。詳細はフロントエンド`Docs/DEVLOG.md`§12.8を参照。

### 既知の意図的α省略（DEVLOG §9.8、参考として再掲）

以下2点は、バッチA2V実装時に「意図的に見送り済み・記録あり」の項目として`Docs/DEVLOG.md`§9.8に既に記載されている。Shared共有キーフレームは上記の未実装項目側（実装差として扱う）へ分離したため、ここには含めない。**なお2026-07-15オーナー方針（全項目実装がゴール）のもとでは、この2点も最終的には実装対象へ戻る**——ここでは「バッチ実装当初に意図的に省略した」という経緯の記録として残す。

- **バッチA2Vの参照動画（IC-LoRAコントロール）**: Gradio＝`batch.py`の`use_adapter`／`ref_video_path`／`control_adherence`／`reference_strength`フィールドと`_ensure_ref_video`（行番号はファイルの増減でずれるので、名前で引くこと）。フロント＝`batchRunner.ts:30-34`のドキュメントコメントで非対応を明記（バッチ設定パネルの「必要最小限」スコープ外という判断）。
- **バッチ開始時の一括再検証（re-judgement）**: Gradio＝`batch.py`の`_plan_rejudgement`（一括再検証の計画）と、その適用・foolproofバリデーション。フロント＝`batchRunner.ts:18-24`のドキュメントコメントで非採用を明記（行ごとtry/catchで「1行の失敗が全体を止めない」不変条件を代替として満たす設計）。なお空のプロンプトとSharedキーフレームは開始条件で止まり、フロントに無いのは画像不良の事前検査だけである（CLOSED §3-220）。

### 逆方向の差分について（重複記載なし）

フロントエンドがバックエンドより先行している逆方向の差分（`chunked_upsample`をバッチA2Vで常時明示送信している件。Gradioバッチ側は未送信）は、既に上記「実装済み」セクションの8-g「重要な発見」に記録済み。ここでは重複記載せず参照のみとする。

**（2026-09-17追記・解消済み）**: この逆方向の差分は解消した——Gradio側のバッチも`chunked_upsample`を明示送信するようになった。詳細は上記8-gの後日談を参照のこと。

- **行画像の生成強度（2026-09-16追記）**: WebUIのバッチパネルは行画像の強度をCreate画面冒頭のキーフレームカードの値（無ければ既定0.8）にするが、Gradio側バッチは引き続き固定1.0のまま送る。プロンプト欄の呼び名（「追加プロンプト」「プロンプト」）もWebUI側だけ変更済みで、Gradio側は従来どおり。詳細は[`BATCH_A2V_I2V_MODE.md`](BATCH_A2V_I2V_MODE.md) §2.5。
- **行画像の生成強度（2026-09-17追記・解消済み）**: 上の強度の差分は解消した。Gradio側バッチも「共有キーフレームのうち`frame_idx`がいちばん小さいものの強度、1枚も無ければ既定0.8」という同じ規則で送る。あわせて行ごとの`<lora:名:強度>`タグも両GUIで解釈されるようになった（合成と解析の規則の正本はバックエンド[`BATCH_A2V_CSV_SPEC.md`](../../../Docs/BATCH_A2V_CSV_SPEC.md) §8。未知のLoRA名を書いたときの断り方だけは両者で違う）。**プロンプト欄の呼び名がWebUI側だけである点は、いまも変わっていない。**
- **バッチのプロンプトの開始条件（2026-10-06・CLOSED §3-220）**: 操作パネルは、空のプロンプトの行（`<lora:>`タグを除いた本文が空）がある間は開始できない。Gradioの「Addモードで共通プロンプトが空なら一律不可」とは規則が異なる。正本は[`BATCH_A2V_I2V_MODE.md`](BATCH_A2V_I2V_MODE.md) §2.8。

**AviUtl2フロントエンド専用の機能（Gradio検証UIに画面が無い。2026-09-15追記）**

以下は「Gradio側が先行していてフロントエンドが追いつく」という本書の通常の向きではなく、**フロントエンドにしか操作画面が無い**機能である。**パリティの対象外**として扱う——どれも操作の起点がAviUtl2のタイムラインそのもので、ブラウザ1枚のGradioには持ち込めないためである（2026-07-15のオーナー方針「Gradio同梱UIとのパリティは最終的に全項目を実装対象とする」は、Gradio側にある機能をフロントエンドへ運ぶ向きの話であり、この逆向きには適用しない）。

- **Inpainting（マスクによる部分再生成）**: `POST /generate`の`inpaint`（[`API_REFERENCE.md`](API_REFERENCE.md) §5.1）を使う唯一の画面がEditタブの「Inpainting」サブタブである。Gradio＝該当UI無し。**理由は、マスクの出どころがタイムラインの部分フィルタだからである**——利用者が置いた部分フィルタの枠をAviUtl2本体に描かせてマスク動画にする仕組みで（[`BRIDGE_CONTRACT.md`](BRIDGE_CONTRACT.md) §4.24）、タイムラインもプラグインのブリッジも持たないGradioには同じ入力が作れない。機能全体の正本はバックエンド[`INPAINTING_DESIGN.md`](../../../Docs/INPAINTING_DESIGN.md)、クローズ記録は同[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-55-02。
- **画角拡張（Outpainting）と物体追尾も同じ立場である**（Gradio＝いずれも該当UI無し）。画角拡張は`POST /generate`の`outpaint`、物体追尾は`/utils/track/*`（[`API_REFERENCE.md`](API_REFERENCE.md) §3.20〜§3.22）を使い、どちらも操作の起点がタイムラインのオブジェクトである。
- **（2026-12-18追記）MiniMax H3 の Inpainting と画角拡張は、Gradio からも送れるようになった**: Gradio の「Edit（MiniMax H3）」タブで、マスク動画は利用者が用意し、元動画の幅・高さ・フレーム数も手で入れる（正本はバックエンド[`MINIMAX_H3_DESIGN.md`](../../../Docs/MINIMAX_H3_DESIGN.md) §6.14）。上の2項の「Gradio＝該当UI無し」は、LTX の分と物体追尾について今も当てはまる（LTX の分を Gradio に作るかどうかは、バックエンド台帳[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) 1-316 の棚卸しで決める。上の「対象外」は 2026-09-15 時点の判断）。
- **バッチパネルのi2vモード（2026-09-16追記）**: 音声フォルダを指定せず画像フォルダだけを指定すると、画像1枚につき`POST /generate`で動画を1本作るモード。Gradioのバッチは音声フォルダ必須のCSVマニフェスト方式で、画像フォルダだけで動くモードを持たない——**Gradio側に対応する画面が無い**。設計正本は[`BATCH_A2V_I2V_MODE.md`](BATCH_A2V_I2V_MODE.md) §1、クローズ記録は[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-152。
- **Alpha Gen（動画から背景透過用の白黒のマット動画を作る機能。2026-10-14追記）**: `POST /generate/alpha`（[`API_REFERENCE.md`](API_REFERENCE.md) §5.5）を使う画面は、EditタブのAlpha Genサブタブだけである。Gradio＝該当UI無し。Gradio側で行うのは、LoRAの一覧から`alpha-gen`を除くことだけと設計で決めている（正本はバックエンド[`ALPHAGEN_DESIGN.md`](../../../Docs/ALPHAGEN_DESIGN.md) §11、クローズ記録は[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-227）。（2026-10-15追記）出口（`/jobs/{id}/alpha/*`。[`API_REFERENCE.md`](API_REFERENCE.md) §3.18a〜e）を使うのはジョブカードだけで、Gradioに該当する画面は無い。
- **（2026-12-19追記）LTX の Inpainting・画角拡張と、バッチパネルの i2v モード・Alpha Gen は、Gradio からも送れるようになった**（バックエンド台帳[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) 1-316。オーナーの裁定 2026-12-19）。LTX の Inpainting・画角拡張・Alpha Gen とその出口は Gradio の「Edit（LTX）」タブ（マスク動画は利用者が用意し、元動画の幅・高さ・フレーム数は手で入れる）、i2v モードは「生成」タブの「バッチi2v」（LTX と MiniMax H3）、Chained のバッチ i2v-long は「クリップ連結」タブの「バッチi2v-long」で作る。正本はバックエンド[`Videomni_Backend_Specification.md`](../../../Videomni_Backend_Specification.md) §12.2。上の各項の「Gradio＝該当UI無し」が今も当てはまるのは、**物体追尾だけ**である（Gradio に入れない機能として、バックエンド台帳[`PENDING_TASKS.md`](../../../Docs/PENDING_TASKS.md) §4-50 に記録した）。

### 推奨実装順（段階と依存マップ）

各項目の「難易度」と「依存関係」（上記）にもとづく、**土台になるものを先に**という原則での推奨着手順。番号N1〜N13は識別子であり、以下の段階が実際の順序を表す。N12とN9は2026-07-15のオーナー決定により将来の研究課題へ降格したため、能動的な実装対象はN1〜N8・N10・N11・N13の**11件**。この順序は「効率よく・手戻りなく積み上げる」ための順番。

**依存マップ（AがBの土台／前提）**

- **N3 → N2**: N3で「共有`ReferenceStrengthField`の抽出＋Create側IC-LoRAブロックの整備」を先に済ませると、N2（curatedドロップダウン）のUI置き場が整う。よってN3を先に。
- **N2 の前提（確認済・2026-07-15）**: IC-LoRAデータソースはA案（`/config`の`model.ic_loras`のキーを列挙）に決定。`model.ic_loras`は`/config`に既出のためバックエンド変更不要、`AppConfig`型拡張のみで着手できる。
- **N7 の前提（充足済）**: 純関数`resolveConditioningImages`＋`useKeyframes`は既に存在。よってN7は「デッドコードの配線＋UI追加」で足りる。
- **N12・N9 は将来の研究課題へ降格（2026-07-15 オーナー決定）**: N12は詳細を「小粒項目」節のN12ブロック、N9は同節のN9ブロックおよび`Docs/PENDING_TASKS.md`「将来の研究課題」節を参照。いずれも能動的な実装順の依存関係からは除外。
- **N4・N13 の前提（確認済・2026-07-15）**: N4は`POST /api/v1/pipeline/unload`が実在（`ApiClient`へ1メソッド追加のみ）、N13は`/config`の`server.api_key`から設定有無を導出可（バックエンド変更不要）。
- **土台を1回作って複数に効く（グルーピング）**: N1（共有`CropOutputField`→Create/Chain両方）。N10・N11・N13（SettingsPanelのサブセクション増設を共有）。N5・N7（バッチのテーブル/ランナー周辺——ただし機能的依存は薄く、同じ担当者がまとめて触ると効率的という意味）。（※旧・N4／N9のsettings/ApiClient拡張グルーピングはN9降格に伴い解消し、N4は単独項目として第4陣に残る。）

**段階（推奨シーケンス）**

- **第1陣（クイックウィン・依存なし・既存プラミング流用・最小リスク）**: N6（V2Vクロスフェード。プラミング100%既存、UIのみ）／ N11（spill表。データ既存、純描画）／ N10（`/config`生JSON。生body整形のみ）。※他の土台にはならないが、最小コストで差分を潰しつつSettingsPanelのサブセクション追加パターン（N10/N11）を確立できる。
- **第2陣（既存実装の横展開＝Chain→Createポート、N2の土台化）**: **N3 →（そのあと）N2**。N3で共有`ReferenceStrengthField`と`GenerateRequest`型拡張を済ませ、Create側IC-LoRAブロックを整えてから、N2のドロップダウンを同じブロックへ乗せる。N2のデータソースはA案（`/config`の`model.ic_loras`）に確認済みのため、着手前の決定作業は不要。
- **第3陣（新規の共有UIコンポーネント／既存純関数の配線。単発だが波及効果あり）**: N1（共有`CropOutputField`を新設しCreate/Chain両本流へ配線）／ N7（`useKeyframes`再利用＋`resolveConditioningImages`のデッドコード配線）。
- **第4陣（独立・中規模。他に土台を提供しない）**: N4（危険ゾーン。ApiClientへunload追加＋SettingsPanelサブセクション）／ N5（バッチ行内編集）／ N8（テーマ切替の新規インフラ）／ N13（api-keyバッジ。前提確認済み＝`/config`から導出可のため実質第1陣級に前倒し可）。※N9（ポーリング間隔設定欄）は2026-07-15のオーナー決定で将来の研究課題へ降格したため、第4陣から除外した（詳細は上記N9ブロック参照）。第4陣はN4・N5・N8・N13の4件。**2026-07-15追記（前半完了）**: このうちN13→N4（前半）を同日中に直列で実装完了した。残るは後半のN5・N8のみ。**2026-07-15追記（後半完了＝第4陣全完了）**: 後半のN5→N8も同日中に実装完了し、第4陣（N4・N5・N8・N13）は全件完了した。
- **（旧・第5陣は消滅）**: バックエンド待ちだったN12は2026-07-15のオーナー決定で将来の研究課題へ降格・クローズしたため、能動的な実装順の段階からは削除した（詳細は上記N12ブロックおよび`Docs/PENDING_TASKS.md`参照）。

**2026-07-15追記（第1〜3陣完了）**: 上記の第1陣（N6・N11・N10）、第2陣（N3→N2）、第3陣（N1・N7）の計7項目を本セッションで実装した。フロントの型検査（`tsc -b`）と全ユニットテスト（vitest 553件）は緑で、実機での目視確認はオーナーが後日実施する。残る能動的な実装対象は第4陣（N4・N5・N8・N13）のみで、着手時期は未定（N9は同日、将来の研究課題へ降格）。※その後第4陣も全完了（上記「段階（推奨シーケンス）」節の第4陣、:260参照）。

---

## まとめ（実装順つきの索引）

### 実装済み

| # | 項目 | フロント側の状態 |
|---|------|------------------|
| 1 | A2V の Create 画面への移設 | **解消済み（2026-07-15）** |
| 2 | wav 長の Frames 自動調整／音声長事前チェック | **解消済み（2026-07-15）** |
| 3 | 生成中ボタンの無効化表示 | **対応済み**（参考のみ） |
| 4 | Clip Chain の Preset ドロップダウン | **解消済み（2026-07-15）** |
| 5 | モデル管理UI | **解消済み（2026-07-15）** |
| 6 | Width/Height スナップ方式の統一 | **解消済み（2026-07-15）** |
| 7 | プリセット改名・追加への追従 | **対応不要**（動的取得のため） |
| 8-a | Clip Chainクリップ上限 8→24 | **解消済み（2026-07-15）** |
| 8-b | `chunked_upsample` フラグ対応 | **解消済み（2026-07-15）** |
| 8-c | チェーンLoRA対応の前提解消 | **解消済み（2026-07-15）** |
| 8-d | チェーンの参照動画対応（α版） | **解消済み（2026-07-15、任意扱いだったが対応した）** |
| 8-e | ジョブポーリングのタイムアウト120分化 | **対応不要と判定（2026-07-15）** |
| 8-f | 尺の算術の反映 | **解消済み（2026-07-15）** |
| 8-g | バッチA2V「就寝中一括生成」 | **解消済み（2026-07-15）** |

上記8-a〜8-gのうち8-a〜8-fは`FRONTEND_CATCHUP_WORKORDER.md`のグループ1（既存クライアントを壊さない加算的な変更への追従・必須）に、8-gおよび項目2・4・5はグループ2（機能パリティ）に該当し、いずれも2026-07-15に完了した（8-eのみ対応不要と判定）。項目1（A2VのCreate画面移設）・項目6（Width/Heightスナップ方式統一）はグループ3（設計判断が必要な項目）の項目11・12として、同じく2026-07-15にオーナー判断のうえ解決済み。バッチA2Vとwav長自動調整のために新設したブリッジ契約v6（`ui.pickFolder`／`fs.*`）のnative（C++側）実装も本セッションで完了している（詳細はフロントエンド`Docs/BRIDGE_CONTRACT.md`を参照）。

### 未実装の改修項目（2026-07-15棚卸しで新規発見）

列は旧版の`重要度[中/低]`を廃し、`難易度`＋`推奨実装順（段階）`に置き換えた（2026-07-15オーナー方針。詳細な根拠は各項目の「難易度」「依存関係」行と、上記「推奨実装順（段階と依存マップ）」を参照）。番号N1〜N13は識別子で、並びは維持。実際の着手順は「段階」列で読む。

| # | 項目 | 難易度 | 推奨実装順（段階） | フロント側の状態 |
|---|------|--------|------------------|------------------|
| N1 | Crop出力（crop_output） | 中 | 第3陣（共有CropOutputFieldを新設しCreate/Chain両方へ） | **実装済み（2026-07-15）** |
| N2 | IC-LoRAコントロールLoRAの選択ドロップダウン | 中 | 第2陣（N3の後。前提=A案〔`/config`の`model.ic_loras`〕に決定・確認済） | **実装済み（2026-07-15）** |
| N3 | Create画面のIC-LoRA強度スライダー | 小〜中 | 第2陣（Chain→Createポート。N2の土台） | **実装済み（2026-07-15、Createにも展開）** |
| N4 | 設定の「危険ゾーン」（unload・purge） | 中 | 第4陣（unload実在・確認済） | **実装済み（2026-07-15）** |
| N5 | バッチ表の行内編集 | 中 | 第4陣 | **実装済み（2026-07-15）** |
| N6 | V2V結合のクロスフェード長 | 小 | 第1陣（クイックウィン・プラミング既存） | **実装済み（2026-07-15）** |
| N7 | バッチA2VのShared共有キーフレーム画像 | 中 | 第3陣（純関数＋useKeyframesの配線） | **実装済み（2026-07-15）** |
| N8 | テーマ切替dark/light | 中 | 第4陣（テーマ基盤の新規インフラ） | **実装済み（2026-07-15）** |
| N9 | ポーリング間隔・タイムアウトのユーザー設定欄 | 中 | **将来の研究課題へ降格（2026-07-15）** | 降格（ポーリングは堅牢で機能的問題なし。詳細は「小粒項目」節のN9ブロックおよび`Docs/PENDING_TASKS.md`「将来の研究課題」節） |
| N10 | 生の`/config` JSONビューア | 小 | 第1陣（クイックウィン） | **実装済み（2026-07-15）** |
| N11 | spill-free一覧表 | 小 | 第1陣（クイックウィン・データ既存） | **実装済み（2026-07-15、独立の一覧表として追加）** |
| N12 | 品質モード`two_stage_hq`ラジオ | — | **将来の研究課題へ降格・クローズ（2026-07-15）** | クローズ（非量子化モデル用モック。詳細は`Docs/PENDING_TASKS.md`「将来の研究課題」節） |
| N13 | API-keyバッジ | 小 | 第4陣（`/config`から導出可・確認済＝第1陣級に前倒し可） | **実装済み（2026-07-15）** |

**結論**: フロント追随のグループ1〜3（旧・項目1〜7、§8-a〜8-g）は全完了。残る品質負債はグループ3・項目13（実GPU＝real backendでの通し確認）のみで、これはオーナーが後日実施する最終ゲート（手順書＝`Docs/REAL_BACKEND_CHECKLIST.md`）として残っている。あわせて、2026-07-15の棚卸しで新たに13件（N1〜N13）の未実装差分が判明した。このうちN12（品質モード`two_stage_hq`ラジオ）とN9（ポーリング間隔・タイムアウトのユーザー設定欄）は同日オーナー決定により将来の研究課題へ降格したため、**能動的な実装対象はN1〜N8・N10・N11・N13の11件**であり、着手は「機能重要性」ではなく「実装難易度＋依存順序」で決める。推奨順は上表の「段階」列（第1陣＝クイックウィン→…→第4陣）のとおり。N12・N9の詳細・追跡は`Docs/PENDING_TASKS.md`「将来の研究課題」節を参照。

**2026-07-15追記（実装完了）**: 上表のN1・N2・N3・N6・N7・N10・N11（第1〜3陣・計7項目）は本セッションで実装が完了した。フロントの型検査（`tsc -b`）と全ユニットテスト（vitest 553件）は緑で、実機での目視確認はオーナーが後日実施する。残る能動的な実装対象は第4陣のN4・N5・N8・N13の4件のみ（N9は同日、将来の研究課題へ降格）。

**2026-07-15追記（第4陣・前半完了）**: 上表のN4・N13（第4陣・前半）も同日引き続き実装が完了した。フロントの型検査（`tsc -b`）は0エラー、全ユニットテスト（vitest）は569件緑（10件skip）、単一ファイルビルドも成功している。実機（WebView2・実GPU）での目視確認はオーナーが後日実施する。**能動的な実装対象として残るのは第4陣・後半のN5（バッチ表の行内編集）とN8（テーマ切替dark/light）の2件のみ**となった。詳細はフロントエンド`Docs/DEVLOG.md`§12.8を参照。

**2026-07-15追記（第4陣・後半完了＝第4陣全完了・能動的な実装対象は消化完了）**: 上表のN5・N8（第4陣・後半）も同日中に実装が完了し、**第4陣（N4・N5・N8・N13）は全件完了**した。これにより、2026-07-15の棚卸しで発見したN1〜N13のうち、能動的な実装対象だった11件（N1〜N8・N10・N11・N13）は**すべて実装済み**になった。残るのはN9（将来の研究課題へ降格）とN12（クローズ）のみで、いずれも今後の能動的な実装スケジュールには乗らない。フロントの型検査（`tsc -b`）は0エラー、全ユニットテスト（vitest）は581件緑（10件skip）、単一ファイルビルドも成功している。実機（WebView2・実GPU）での目視確認、行内編集のCSV往復、light/dark目視はオーナーが後日実施する。詳細はフロントエンド`Docs/DEVLOG.md`§12.9を参照。

---

## 以後の将来項目の管理について（2026-07-27追記）

**本書に記録した未実装差分のうち、いま生きている将来項目の管理は[`PENDING_TASKS.md`](../../../Docs/PENDING_TASKS.md)へ一本化しました。以後は同書で追跡します。** 上のN1〜N13の生死表と各追記（実装完了の履歴）は、当時の判断と経緯を残す歴史記録としてそのままにしています。

- N9（ポーリング間隔・タイムアウトのユーザー設定欄）＝[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-49（2026-07-28にクローズ・移設）。
- N12（品質モード`two_stage_hq`ラジオ）＝同書§4-28（2026-08-04に§3-2から降格）。
- N1に関連して残っていたバッチA2VパネルのCrop欄未露出＝[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) CLOSED §3-153（起票時§4-14。2026-09-16クローズ）。
- 「既知の意図的α省略」のバッチA2V関連＝同書§3-1（3点。**2026-09-18に「行ごとの`<lora:>`タグ非対応」の1箇条だけがクローズして4点から減った**——記録は[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-159）。
- なお、2026-07-15のオーナー方針（Gradio同梱UIとのパリティは最終的に全項目を実装対象とする）は生きています。同書§3-1の末尾にも同じ趣旨を記載しています。
