# Nz-Videomni ブリッジ契約リファレンス(WebUI ⇔ ネイティブ JSON-RPC, v4.1 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18)

最終更新: 2026-12-26(契約バージョンはv18のまま。右クリックメニューの`data.action`に値が加わった。§4.14の注記) / その前は 2026-12-25(契約バージョンはv18のまま。右クリックメニューの階層化で`data.action`の値が変わった。§4.14の注記) / その前は 2026-10-31(**契約v18＝`ui.pickFile`に`audioOrVideo`**——音声と動画のどちらも選べるファイル選択ダイアログ用の`kind`が1つ加わった。あわせて右クリックメニューから`videoAudioToVideo`と`videoAudioToLongA2v`の2項目を削除し、オブジェクトメニューは17項目になった。既存の引数・応答・エラーコードは変わらない。§3・§4.9・§4.14の注記・§8を更新) / その前は 2026-10-27(**契約v17＝`ui.makeThumbnail`が動画にも対応**——動画(mp4／mov／webm／mkv)のパスを渡すと、先頭のフレームを縮小したサムネイルが返るようになった。それまでは画像専用で、動画は必ず`THUMBNAIL_FAILED`になり、WebUIは固定の絵を出していた。引数・応答・エラーコードは変わらない。§3・§4.10・§8を更新) / その前は 2026-10-16(**文書のみの更新で、契約バージョンはv16のまま**——`backend.uploadFile`で元ファイルを読み取りで開けない／大きさが取れない／読めない失敗を、通信の失敗の`BACKEND_UNREACHABLE`ではなく`FILE_NOT_FOUND`に分類した。§4.5・§5・§8の注記を更新) / その前は 2026-10-15(**文書のみの更新で、契約バージョンはv16のまま**——`backend.downloadVideo`で保存先のファイルを開けない／書けない失敗を、`BACKEND_UNREACHABLE`ではなく`DOWNLOAD_FAILED`に分類した。§4.4・§5・§8の注記を更新) / その前は 2026-10-15(**契約v16＝`backend.downloadVideo`に`kind`と`color`**——取りに行く動画を`kind`(`output`／`joined`／`rgba`／`chroma`)で選べるようになり、`chroma`のときは塗りつぶしの色名`color`を添える。Alpha Gen(動画から透過用の白黒マット動画を作る機能)の出口として、透過つきの動画(`<jobId>_rgba.mov`)と色で塗りつぶした動画(`<jobId>_chroma_<color>.mp4`)をタイムラインへ置けるようにするため。両方とも省略すればv15と同じ挙動になる。§0・§3・§4.4・§4.7・§4.20・§7・§8を更新。決定事項の正本はバックエンド[`ALPHAGEN_DESIGN.md`](../../../Docs/ALPHAGEN_DESIGN.md) §10) / その前は 2026-10-14(**文書のみの更新で、契約バージョンはv15のまま**——Matroska(mkv/webm/mk3d)のfpsは規則で`0`(不明)になった。Windowsのmkv用の部品がfpsを本来の半分で返すと実測で分かったため。あわせて§4.14の注記のメニュー名を現行化し、§4.22の全ゼロ結果になる場合の説明を実情に合わせ、v15の台帳参照をクローズ記録へ改めた。§4.13・§4.14・§4.22・§8を更新) / その前は 2026-10-13(**契約v15＝`fs.probeMediaInfo`の結果に`fps`**——結果に、動画のフレームレート`fps`(Media Foundationが返す生の値。`0`＝不明)が1項目加わった。Alpha Gen(動画から透過用の白黒マット動画を作る機能)の操作パネルが、右クリック送付・ドラッグ&ドロップ・ファイル選択のどの入口でも同じ1本の経路で元動画のfpsを表示できるようにするため。読み取りにはv11の`mediaFps`と同じ部品`ProbeMediaFps`を使う。あわせて右クリックメニューに`alphaGenVideo`が加わったが、メニュー項目の追加では版を上げない前例に従う(§4.14)。§3・§4.14・§4.22・§8を更新。台帳はバックエンド[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-227〔起票時 §1-85〕) / その前は 2026-10-06(**契約v14＝カーソル位置への挿入の退避**——`timeline.insertMedia`は、指定位置(省略時はカーソル位置)での生成が`nullptr`を返した(既存オブジェクトとの重なり)とき、`layer_max+1`(最前面の新しいレイヤー)・同じフレームで1回だけ作り直すようになり、応答に`usedFallback`(必須)が加わった。同じ関数を通る`timeline.insertMediaForJob`の挿入経路でも`usedFallback`が真になり得る。§0・§3・§4.7・§4.25.4・§4.25.7・§5・§8を更新。台帳はバックエンド[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-221（元 §1-84）) / その前は 2026-09-29(**文書のみの更新で、契約バージョンはv13のまま**——§10の`sourceTrim.ts`の行にあった「唯一の」という言い切り2つを改めた〔§4.5のとおり`query`には`max_frames`も乗り、再生位置系フィールドは`retakeWindow.ts`と`AppShell.tsx`も読むため〕。ワイヤ形式・メソッド・イベント・エラーコードは1つも変えていない) / その前は 2026-09-17(**文書のみの更新で、契約バージョンはv13のまま**——§4.25を新設し、v5・v8の未収録宣言(§0冒頭注記・§0本文・§4.14.1・§5前文・§8)を解消した。ワイヤ形式・メソッド・イベント・エラーコードは1つも変えていない) / その前は 2026-09-15(**文書のみの更新で、契約バージョンはv13のまま**——Inpaintingが実機ゲートG1〜G10に全合格してクローズしたことに伴い、§10の`alias_util`の行にあった「白化効果の行は実機未採取につき暫定値」という注記を、**2026-09-14のオーナー実機採取で確定**（書いていた`effect.name=反転`／`輝度反転=1`と採取物が一致）へ改めた。ワイヤ形式・メソッド・イベント・エラーコードは1つも変えていない。クローズ記録はバックエンド[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-55-02) / その前は 2026-09-14(**契約v13＝Inpainting**——`timeline.renderMaskVideo`〔非同期〕メソッドと、イベント`timeline.maskProgress`、エラーコード3つ〔`MASK_BUSY`／`MASK_SEED_INVALID`／`MASK_FAILED`〕を新設した。v12で新設した単一のタイムラインジョブ枠(それまでは物体追尾専用)を、マスク描画にも広げた初めての機能でもある。§3・§4.24・§5・§6・§7・§8・§10を更新。機能全体の正本はバックエンド[`INPAINTING_DESIGN.md`](../../../Docs/INPAINTING_DESIGN.md)〔プラグイン側の処理手順は§5〕) / その前は 2026-09-11(**契約v12＝物体追尾**——`timeline.trackObject`〔非同期〕と`timeline.cancelTracking`〔同期〕の2メソッド、イベント`timeline.trackProgress`、エラーコード4つ〔`TRACK_BUSY`／`TRACK_SEED_INVALID`／`TRACK_WRITEBACK_FAILED`／`TRACK_FAILED`〕を新設し、`timeline.getSelection`の`effectName`にメディア4種・テキストのどれでもないオブジェクトの先頭効果名が入るようになった。§3・§4.13・§4.23・§5・§6・§8・§10を更新。機能全体の正本はバックエンド[`OBJECT_TRACKING_DESIGN.md`](../../../Docs/OBJECT_TRACKING_DESIGN.md)〔プラグイン側は§5〕) / その前は 2026-09-04(**文書のみの更新で、契約バージョンはv11のまま**——§4.13の`frameStart`/`frameEnd`の端点解釈を**未決から「包含」で解決**へ書き換えた〔同日いったん「排他」と書いた判断の撤回。webui側の`frameEnd - frameStart + 1`は元から正しく、直したのはネイティブの`frame=`ヘッダ1箇所だけである。§3-140追補〕) / その前は 2026-09-04(**文書のみの更新で、契約バージョンはv11のまま**——§3-140〔🎞挿入をエイリアス方式へ差し替え〕に伴う注記を§4.5・§4.7・§4.14.1・§5へ足し、あわせて§4.13へ`frameStart`/`frameEnd`の端点解釈が未決である旨を1箇所だけ記した。ワイヤ形式・RPCの引数・応答はいずれも1文字も変わっていない) / その前は 2026-09-01(contract v11＝素材fps——`timeline.getSelection`の`selected[]`へ`mediaFps`を追加した。素材そのもののフレームレートをMedia Foundationで読み、右クリックプリフィルのfps軸「素材に合わせる」へ流し込むためのもので、新規モジュール`native/src/media_fps_probe.{h,cpp}`が担う。§4.13・§8・§10を更新) / 出典: `webui/src/bridge/types.ts` と `native/src/bridge_core.h` / `bridge_core.cpp` / `bridge.h` / `bridge.cpp` / `native/src/webview_host.cpp` を突き合わせて作成(コード一次)。

> **注記(2026-07-17追記)**: ネイティブ側のJSON型を`nlohmann::json`から`nlohmann::ordered_json`(`bridge_core.h`)へ変更した。ワイヤ形式(送受信されるJSON文字列そのもの)には影響しない。変わったのはC++側でのオブジェクトのキー順が挿入順で保持されるようになった点のみ(従来はキーのアルファベット順)で、契約上の意味は無い。

> **注記(2026-07-08追記)**: `webui/src/bridge/types.ts`は既に「contract v5」(タイムライン生成AI機能向けの`timeline.getSelection`／`timeline.cutoutRange`／`timeline.extractAudio`／`timeline.insertProvisional`／`timeline.resolveProvisional`／`timeline.updateProvisionalText`／`timeline.scanProvisionals`と、イベント`timeline.menuInvoked`／`timeline.projectLoaded`)まで拡張されている。本書は右クリック生成の配線セッションで**`timeline.getSelection`と`timeline.menuInvoked`のみ**を§4.13/§4.14として追補した。上記の他のv5メソッド(cutoutRange等)は本書に未収録のままであり、別途の同期作業が必要(既知のドキュメント債務。詳細は本書を参照した親エージェントへの報告を参照)。——**2026-09-17に§4.25で収録し、この債務は解消した。**
>
> **注記(2026-07-15追記、contract v6)**: バッチA2V(CSVマニフェスト駆動の一括生成)とwav長自動調整のため、`webui/src/bridge/types.ts`に「contract v6」として`ui.pickFolder`／`fs.listFiles`／`fs.readTextFile`／`fs.writeTextFileAtomic`／`fs.probeAudioDuration`の5メソッドと、`backend.downloadVideo`への`destDir`/`fileName`/`noClobber`params拡張(既存呼び出しとの後方互換を保った追加専用の拡張)が加わった。本書は§4.15〜§4.20としてこれを追補している。**(`fs.readTextFile`／`fs.writeTextFileAtomic`は2026-07-18撤去・ステートレス化。§4.17/§4.18・DEVLOG §26参照。以下の記述は起票時点の history として残す。)**
5行目時点(起票直後)では`native/`側(C++)が未実装で、本書冒頭の「実装(C++側)を正とする」という原則がv6の6項目に限り逆転し`types.ts`を一次ソースとしていたが、**同じく2026-07-15のフロントエンド追随グループ2セッションでnative実装が完了した**(新規モジュール`native/src/wav_probe.h/.cpp`・`native/src/fs_util.h/.cpp`を追加し、`bridge_core.cpp`/`bridge.cpp`から配線。`native/tests/test_wav_probe.cpp`・`native/tests/test_fs_util.cpp`のdoctestで単体検証済み)。これにより、**「実装(C++側)を正とする」という本書冒頭の原則はv6についても回復した**。§4.15〜§4.20は実装コードと突き合わせ済みの内容に更新している。v5の残り6メソッド(cutoutRange等)の遡及補完は本セッションでは行っていない(上記2026-07-08注記のとおり、当時は既知の債務のまま。2026-09-17に§4.25で収録し解消——同注記の追記を参照)。
>
> **注記(2026-07-17追記、contract v7)**: ドラッグ&ドロップ対応のため、`webui/src/bridge/types.ts`に「contract v7」として`ui.resolveDroppedFiles`メソッド(§4.21)が新設され、既存の`ui.pickFile`に第3波のセッションで実装済みだった`"imageOrVideo"` kind(Chainのソース入力欄一本化用、ネイティブ側は`bridge_core.cpp`にすでに実装されていたが本書に未収録だった)を§4.9へ追補した。`ui.resolveDroppedFiles`は`native/src/bridge_core.h/.cpp`が新規純関数`ParseResolveDroppedFiles`/`MakeResolveDroppedFilesResult`として実装し(`HandleRequestJson`から同期ディスパッチ、`native/tests/test_bridge_core.cpp`のdoctestで単体検証済み)、`native/src/webview_host.cpp`の`WebMessageReceived`ハンドラが`ICoreWebView2WebMessageReceivedEventArgs2::get_AdditionalObjects()`経由でドロップされたファイルの実パスを解決して`params.__droppedPaths`へ強制注入する(§4.21のセキュリティ規律参照)。この注入処理自体(WebView2依存)は実機でしか確認できないため、`webview_host.cpp`に`REALDEVICE-VERIFY`コメントを残置している。
>
> **注記(2026-07-17追記、contract v7 BLOCKER修正)**: 敵対的レビューにより、上記実装には注入の発火条件に**BLOCKER**が1件見つかった — 部分文字列チェック(`"__droppedPaths"`を含むか)を**AdditionalObjectsの有無より先に**判定していたため、`params: {}`(空)を送る本物のドロップ経路(`useFileDrop.ts`)では常にfast pathへ素通しされ、注入が一度も実行されずD&D機能全体が実機で機能しない状態だった。`mockBridge.ts`がこの注入機構自体を経由せず`.name`から直接結果を合成していたため、webuiテスト・native側doctestのどちらもこの穴を検出できなかった。判定順序を「AdditionalObjectsの有無を先に確認」へ修正し、注入のJSON書き換え自体を純関数`InjectDroppedPathsIntoRequest`(`bridge_core.h/.cpp`)へ抽出してdoctestで再発防止テストを追加、`mockBridge.ts`もネイティブの注入を模倣する実装へ修正した。詳細は§4.21のセキュリティ規律の節(BLOCKER修正の経緯)を参照。
>
> **注記(2026-07-20追記、contract v9)**: Create画面の「Reference video(IC-LoRA。参照した動画の動きや輪郭をなぞって生成する仕組み)」欄・「Audio to video(A2V。音声から動画を生成する機能)」欄のカードリデザインで、添付ファイルの尺を「12.3s」のように表示するため、`webui/src/bridge/types.ts`に「contract v9」として`fs.probeMediaInfo`メソッド(§4.22)が新設された。単一のローカルメディアファイルの再生時間・解像度を、AviUtl2 SDKの`EDIT_SECTION::get_media_info`([SDK_REFERENCE.md](SDK_REFERENCE.md) §5.1)経由でベストエフォートに取得する同期メソッドである。`fs.probeAudioDuration`(§4.19)と同じく**取得できない場合もrejectせず`{durationSec:0, width:0, height:0}`の成功応答へ穏当に劣化する**設計で、rejectするのは`filePath`が欠落/空/非文字列の`BAD_REQUEST`のみ。native実装は`native/src/bridge_core.h/.cpp`の新規純関数`ParseProbeMediaInfo`/`MakeMediaInfoResult`(パース/整形、doctest対象)と、`native/src/bridge.cpp`の`ProbeMediaInfoEditProc`(`call_edit_section_param`経由でUIスレッド同期に`get_media_info`を呼ぶ実配線)からなる。doctestは`native/tests/test_bridge_core.cpp`に6ケースを追加(全252→258 pass/6 skip、退行なし)。
>
> **注記(2026-07-30追記、contract v10)**: V2Vリボン範囲トリム(タイムライン上のリボンが元動画ファイルの一部しか占めていないとき、その範囲だけを切り出してアップロードする機能。台帳は`PENDING_TASKS_CLOSED.md` §3-59＝2026-08-01にクローズ済み。起票時は`PENDING_TASKS.md` §1-6)のため、「contract v10」として`backend.uploadFile`に任意の`query`(`Record<string,string>`)を加算し、応答に任意の`trimmed`(bool)が加わった(§4.5)。`backend.request`が既に持っていた`query`と同型で、**省略時はURLが完全に不変**(＝v10以前と1バイトも変わらないリクエストになる)。native実装は`bridge_core.h/.cpp`の共有純関数`BuildQueryString`/`AppendQueryToUrl`(`backend.request`側の既存実装を切り出して両者で共有したもの)と、`bridge.cpp`の`UploadFileWorker`でのURL連結からなる。doctestは`native/tests/test_bridge_core.cpp`へ9ケース追加(258→**267 pass/6 skip**、退行なし。実測値は`NzVideomni_tests.exe --test-suite-exclude=integration`で確認)。**v10のもう半分——`timeline.getSelection`への再生位置系6フィールド(`playbackStartSec`／`playbackEndSec`／`hasPlaybackRange`／`playbackSpeed`／`loopPlay`／`sectionCount`)は2026-08-01の実機調査完了をもって実装・収録済みである(§4.13)**。単位は**素材時間軸の秒**で確定した。このときdoctestはさらに7ケース増えて**274 pass/6 skip**になっている。

関連ドキュメント: [API_REFERENCE.md](API_REFERENCE.md) ／ [SDK_REFERENCE.md](SDK_REFERENCE.md) ／ [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md) ／ [DEVLOG.md](DEVLOG.md)

対象: WebUI(React/TS, `webui/src/bridge/`)とネイティブ`.aux2`(`native/src/bridge.{h,cpp}` + `bridge_core.{h,cpp}`)の間のJSON-RPCメッセージ契約。**両ソースを実際に読んで突き合わせた結果、実装(C++側)を正とする**。TypeScript側の型定義(`types.ts`)は契約のミラーだが、意図的に narrow している箇所が2点ある(§9参照)。

---

## 0. 全体像

- バージョン: ネイティブ実装(`native/src/bridge_core.cpp`・`bridge.cpp`・`webview_host.cpp`)は**v5(タイムライン生成AI、7メソッド`timeline.getSelection`／`cutoutRange`／`extractAudio`／`insertProvisional`／`resolveProvisional`／`updateProvisionalText`／`scanProvisionals`を全て実装済み)＋v6(バッチA2V + fsブリッジ、起票時6項目のうち現存4項目——`fs.readTextFile`／`fs.writeTextFileAtomic`は2026-07-18撤去・ステートレス化。§4.17/§4.18・DEVLOG §26参照——を実装済み)＋v7(ドラッグ&ドロップ、`ui.resolveDroppedFiles`実装済み)＋v8(右クリック再設計群、`timeline.insertMediaForJob`／`timeline.updateProvisionalReservation`／`timeline.deleteProvisionalByJob`実装済み)＋v9(IC-LoRA／A2Vカードの尺表示、`fs.probeMediaInfo`実装済み)＋v10〜v18(各版の内容は§8)まで到達している**。プラグインの配布バージョン文字列(`bridge_core.h`の`kPluginVersion = "1.0.0"`)はビルド識別用の文字列であり、本書がここで扱う契約バージョン番号(v1〜v18)とは別体系なので混同しないこと(旧版の本書はこの2つを混同し「ネイティブ実装はv4.1まで」と誤記していたため訂正した)。`types.ts`(WebUI側の契約定義)もv18まで到達しており、実装(C++側)との差は無い。ただし本書がドキュメントとして収録しているのはこのうち§4.13/§4.14(`timeline.getSelection`／`timeline.menuInvoked`のみ)と§4.14.1(v8: `insertMediaForJob`・`updateProvisionalReservation`・`deleteProvisionalByJob`、`insertProvisional`の`numFrames`／`genFps`／配置系統／`textPrefix`契約、`getSelection`の`textContent`／`mediaDurationSec`拡張、`projectLoaded`購読の要点のみ)と§4.15〜§4.21(v6全項目＋v7)と§4.22(v9: `fs.probeMediaInfo`)と§4.23(v12: `timeline.trackObject`／`timeline.cancelTracking`／イベント`timeline.trackProgress`)と§4.24(v13: `timeline.renderMaskVideo`／イベント`timeline.maskProgress`)と§4.25であり、v5の残り(`cutoutRange`／`extractAudio`／`insertProvisional`／`resolveProvisional`／`updateProvisionalText`／`scanProvisionals`、イベント`timeline.projectLoaded`)とv8の3メソッド(`insertMediaForJob`／`updateProvisionalReservation`／`deleteProvisionalByJob`)の引数・応答は**§4.25で収録した(2026-09-17)**。v1(M1)→v2(M2: backend proxy)→v3(M4: capture/upload/pickFile/thumbnail)→v4(M7a: settings)→v4.1(M7c: `backend.request`の`timeoutMs`)→v5(タイムライン生成AI)→v6(バッチA2V + fsブリッジ)→v7(ドラッグ&ドロップ)→v8(右クリック再設計群: `insertMediaForJob`・`updateProvisionalReservation`・`deleteProvisionalByJob`、`insertProvisional`の`numFrames`/`genFps`/配置系統/`textPrefix`契約、`getSelection`の`textContent`/`mediaDurationSec`拡張、`projectLoaded`購読)→v9(IC-LoRA／A2Vカードの尺表示: `fs.probeMediaInfo`)→v10(V2Vリボン範囲トリム: `backend.uploadFile`の`query`と応答`trimmed`)の順に追加専用で拡張されてきた。**v10は2026-07-30に到達済み**(native・`types.ts`とも実装済み)で、本書は§4.5と§8で収録している。v10として計画されていた**`timeline.getSelection`への再生位置系6フィールドの追加も2026-08-01に完了した**(実機調査で`再生位置`の単位が「素材時間軸の秒」と確定したため。§4.13の拡張注記を参照)。**さらに2026-09-01、`timeline.getSelection`の`selected[]`へ素材そのもののフレームレート`mediaFps`を足したv11へ到達した**(native・`types.ts`とも実装済み。§4.13の拡張注記と§8を参照)。**2026-09-11には物体追尾のためのv12へ到達した**——**この版で初めて、ネイティブ側がバックエンドのRESTを長時間にわたって往復し続けるメソッドが加わった**(`timeline.trackObject`。§4.23・§8を参照)。**2026-09-14にはInpainting(マスクによる部分再生成)のためのv13へ到達した**——`timeline.renderMaskVideo`(非同期)とイベント`timeline.maskProgress`が加わり、**v12が新設した単一のタイムラインジョブ枠が、物体追尾以外の用途(マスク描画)にも広がった初めての版でもある**(§4.24・§8を参照)。**2026-10-06には、カーソル位置で重なったときの退避のためのv14へ到達した**——`timeline.insertMedia`の応答に`usedFallback`が1項目加わった(§4.7・§8を参照)。**2026-10-13には、`fs.probeMediaInfo`の結果に動画のfpsを足したv15へ到達した**(§4.22・§8を参照)。**2026-10-15には、`backend.downloadVideo`に`kind`と`color`を足したv16へ到達した**(§4.4・§8を参照)。**2026-10-27には、`ui.makeThumbnail`が動画の先頭フレームも返すようになったv17へ到達した**(§4.10・§8を参照)。**2026-10-31には、`ui.pickFile`に`audioOrVideo`を足したv18へ到達した**(§4.9・§8を参照)。
- トランスポート: WebView2の`postMessage`チャネル1本(**v7**の`ui.resolveDroppedFiles`だけは`postMessageWithAdditionalObjects`でファイルを追加添付する、§4.21参照)。JSON-RPC風だが**バッチ不可・双方向とも単一メッセージ**。
- 全12メソッド(v4.1時点): `ping` / `getEditInfo` / `backend.request` / `backend.downloadVideo` / `backend.uploadFile` / `backend.getBaseUrl` / `timeline.insertMedia` / `timeline.captureFrame` / `ui.pickFile` / `ui.makeThumbnail` / `settings.get` / `settings.set`。(**contract v5**でさらに`timeline.getSelection`ほか7メソッドが追加されているが、本書がv1〜v4.1時点の初版のため未反映だった。§4.13/§4.14で`timeline.getSelection`と`timeline.menuInvoked`イベントのみ追補ずみで、残り6メソッドとイベント`timeline.projectLoaded`は2026-09-17に§4.25で収録済み。**contract v6**でさらに`ui.pickFolder` / `fs.listFiles` / `fs.readTextFile` / `fs.writeTextFileAtomic` / `fs.probeAudioDuration`の5メソッドが追加され(このうち`fs.readTextFile`/`fs.writeTextFileAtomic`は2026-07-18撤去・ステートレス化、§4.17/§4.18・DEVLOG §26参照。現存するv6メソッドは`ui.pickFolder`/`fs.listFiles`/`fs.probeAudioDuration`の3つ)、`backend.downloadVideo`のparamsが拡張された(`destDir`/`fileName`/`noClobber`に加え、2026-07-18に`reuseIfPresent`も追加。§4.20参照)。こちらは§4.15〜§4.20に全て収録済み。**contract v7**でさらに`ui.resolveDroppedFiles`が追加され(§4.21)、`ui.pickFile`に`"imageOrVideo"` kindが追補された(§4.9)。)
- 一次ソース: `webui/src/bridge/types.ts`(契約の型定義+ JSDoc)、`native/src/bridge_core.h/.cpp`(純粋なパース/ディスパッチ実装、WebView2非依存でdoctest可能)、`native/src/bridge.h/.cpp`(WebView2/WinHTTP/SDKへの実配線、非同期メソッドのワーカー投入)、`native/src/webview_host.cpp`(WebView2のホスティングと`WebMessageReceived`ハンドラ — v7の`__droppedPaths`注入はここで行われる)。

## 1. メッセージエンベロープ

### 1.1 リクエスト(WebUI → ネイティブ)

```json
{ "id": 42, "method": "ping", "params": {} }
```

- `id`: number。WebUI側(`RequestDispatcher`)が単調増加(`nextId++`、1始まり)で採番。
- `method`: v4.1時点で12種(§0参照)。現在は§3のメソッド表(v5・v6分を含む)に列挙する全メソッドのいずれか。
- `params`: メソッドごとのオブジェクト(§4参照)。省略/非オブジェクトは`{}`として扱われる(`bridge_core.cpp`: `req.contains("params") && req["params"].is_object() ? req["params"] : json::object()`)。

送信は`window.chrome.webview.postMessage(obj)`— **`JSON.stringify`しない**(WebView2がシリアライズを担当)。ネイティブ側は`ICoreWebView2::add_WebMessageReceived`相当でUTF-8 JSON文字列として受け取る想定(`Bridge::HandleMessage(const std::string& request_json)`)。

### 1.2 成功レスポンス(ネイティブ → WebUI)

```json
{ "id": 42, "ok": true, "result": { "pong": true, "pluginVersion": "1.0.0" } }
```

### 1.3 エラーレスポンス

```json
{ "id": 42, "ok": false, "error": { "code": "BAD_REQUEST", "message": "..." } }
```

- `id`は`null`になり得る(リクエストJSONが破損していて`id`すら読めない場合。`ExtractId`は数値でなければ`null`を返す)。
- `code`はREST的な文字列コード(§5)。

### 1.4 イベント(ネイティブ発、v5以降`timeline.menuInvoked`で使用中)

```json
{ "event": "some.event", "data": { } }
```

`id`を持たないメッセージは`isBridgeEvent`(`typeof event === "string" && !("id" in candidate)`)でイベントと判定され、`RequestDispatcher.on(event, handler)`で購読できる配線は存在する。v4.1時点ではネイティブ側は一切イベントを送出していなかった(将来のジョブ進捗プッシュ等のために用意されたプラミングのみ)が、**v5でこの機構が初めて実際に使われるようになった**——右クリックメニューからのアクション通知`timeline.menuInvoked`(§4.14参照)がその第一号で、以後`timeline.projectLoaded`も同機構を使う。

### 1.5 応答なし(no-op)

`id`も`method`も持たないオブジェクトを受け取った場合、`HandleRequestJson`は空文字列を返し**何も投稿しない**(`bridge_core.cpp:66-70`)。

## 2. スレッドモデル

`native/src/bridge.h`冒頭コメントと[SDK_REFERENCE.md §12](SDK_REFERENCE.md)が正式な出典。要約:

| スレッド | 役割 |
|---|---|
| **WebView2 UIスレッド**(≒ホストのメインスレッド) | `Bridge::HandleMessage`が呼ばれる場所。同期メソッド(`ping`/`getEditInfo`/`backend.getBaseUrl`/`timeline.insertMedia`/`settings.get`/`settings.set`)はここで完結して即座にレスポンス文字列を返す。`timeline.insertMedia`は`call_edit_section_param`(SDK)がメインスレッド実行を要求するため、あえて非同期化せずここで同期実行される。`ui.pickFile`もここで`GetOpenFileNameW`のモーダルポンプを回す(再入防止に`pick_dialog_open_`アトミックフラグを使用)。 |
| **HTTPワーカースレッドプール**(`HttpClient`、`http_->Post(...)`) | `backend.request` / `backend.downloadVideo` / `backend.uploadFile` / `timeline.captureFrame`(PNG符号化まで)/ `ui.makeThumbnail`(WICデコード〜JPEG符号化)がここで実行される。`HandleMessage`はこれらに対して即座に空文字列を返し(「今は投稿するものがない」)、ワーカー完了時に`ResponsePoster`(`Bridge::Initialize`で注入)経由でレスポンスJSONをUIスレッドへマーシャリングして`PostWebMessageAsJson`する。 |
| **レンダリング専用スレッド**(ホストが管理) | `EDIT_HANDLE::rendering_scene_video`のコールバック(`CaptureRenderCb`)がここで呼ばれる。バッファ(`PIXEL_RGBA`)はコールバック内でしか有効でないため、`timeline.captureFrame`の実装はコールバック内で**即座にピッチ考慮のメモリコピー**を行い、条件変数でHTTPワーカー側へ引き渡す(タイムアウト10秒、`CaptureFrameWorker`)。タイムアウト時はワーカーが`abandoned`フラグを立てて離脱し、遅れて届いたコールバックが自分で`delete`して後始末する設計。 |

マーシャリングの要点: **`ResponsePoster`はワーカースレッドから呼ばれるので、実装(webview_host側)はUIスレッドへの投げ直しを保証する責務を持つ**(`bridge.h`の`ResponsePoster`コメント: "the implementation must be thread-safe and marshal onto the UI thread before touching WebView2")。

## 3. メソッド一覧(概要)

| メソッド | 同期/非同期 | 実行スレッド | 契約バージョン |
|---|---|---|---|
| `ping` | 同期 | UI | v1 |
| `getEditInfo` | 同期 | UI | v1 |
| `backend.request` | 非同期 | HTTPワーカー | v2(timeoutMsはv4.1) |
| `backend.downloadVideo` | 非同期 | HTTPワーカー | v2(`destDir`等はv6・`kind`/`color`はv16) |
| `backend.uploadFile` | 非同期 | HTTPワーカー | v3 |
| `backend.getBaseUrl` | 同期 | UI | v2 |
| `timeline.insertMedia` | 同期(UIスレッド上で`call_edit_section_param`同期呼び出し) | UI | v2(応答の`usedFallback`はv14) |
| `timeline.captureFrame` | 非同期(内部でレンダリングスレッド→HTTPワーカー) | UI起点→レンダリング→HTTPワーカー | v3 |
| `ui.pickFile` | 同期(モーダルダイアログ) | UI | v3 |
| `ui.makeThumbnail` | 非同期 | HTTPワーカー | v3(動画の先頭フレームはv17) |
| `settings.get` | 同期 | UI | v4 |
| `settings.set` | 同期 | UI | v4 |
| `timeline.getSelection` | 同期(`call_edit_section_param`) | UI | v5(§4.13) |
| `timeline.menuInvoked`(イベント、ネイティブ発) | — | UI | v5(§4.14) |
| `timeline.cutoutRange` | 非同期 | HTTPワーカー | v5(§4.25.1) |
| `timeline.extractAudio` | 非同期 | HTTPワーカー | v5(§4.25.2) |
| `timeline.insertProvisional` | 同期(`call_edit_section_param`) | UI | v5(§4.25.3、契約はv8で変更) |
| `timeline.resolveProvisional` | 同期(`call_edit_section_param`) | UI | v5(§4.25.4) |
| `timeline.updateProvisionalText` | 同期(`call_edit_section_param`) | UI | v5(§4.25.5) |
| `timeline.scanProvisionals` | 同期(`call_edit_section_param`) | UI | v5(§4.25.6) |
| `timeline.projectLoaded`(イベント、ネイティブ発) | — | UI | v5(§4.25.10) |
| `ui.pickFolder` | 同期(モーダルダイアログ、`IFileOpenDialog` + `FOS_PICKFOLDERS`) | UI | v6(§4.15) |
| `fs.listFiles` | 非同期(ディスク列挙+wavヘッダ読取) | HTTPワーカー | v6(§4.16) |
| `fs.probeAudioDuration` | 非同期 | HTTPワーカー | v6(§4.19) |
| `backend.downloadVideo`の`destDir`/`fileName`/`noClobber`/`reuseIfPresent`拡張 | 非同期(既存と同じ) | HTTPワーカー | v6(§4.20、`reuseIfPresent`は2026-07-18追加) |
| `ui.resolveDroppedFiles` | 同期(`HandleRequestJson`内の純粋な処理、I/O無し) | UI | v7(§4.21) |
| `ui.pickFile`の`"imageOrVideo"` kind拡張 | 同期(既存と同じ) | UI | v7(§4.9) |
| `ui.pickFile`の`"audioOrVideo"` kind拡張 | 同期(既存と同じ) | UI | v18(§4.9) |
| `timeline.insertMediaForJob` | 同期(`call_edit_section_param`) | UI | v8(§4.25.7) |
| `timeline.updateProvisionalReservation` | 同期(`call_edit_section_param`) | UI | v8(§4.25.8) |
| `timeline.deleteProvisionalByJob` | 同期(`call_edit_section_param`) | UI | v8(§4.25.9) |
| `fs.probeMediaInfo` | 同期(UIスレッド上で`call_edit_section_param`同期呼び出し) | UI | v9(§4.22。結果の`fps`はv15) |
| `backend.uploadFile`の`query`拡張／応答`trimmed` | 非同期(既存と同じ) | HTTPワーカー | v10(§4.5) |
| `timeline.trackObject` | 非同期(通信用ワーカースレッド。内部でレンダリング→REST往復をフレーム数だけ繰り返す) | UI起点→ワーカー→レンダリング | v12(§4.23) |
| `timeline.cancelTracking` | 同期(中止の合図を立てるだけ) | UI | v12(§4.23) |
| `timeline.trackProgress`(イベント、ネイティブ発) | — | ワーカー→UIへマーシャリング | v12(§4.23) |
| `timeline.renderMaskVideo` | 非同期(HTTPワーカースレッドへ投入。内部でUIスレッドの`call_edit_section_param`を繰り返し呼び、窓の1フレームごとにレンダリング→mp4書き込みを行う) | UI起点→ワーカー→レンダリング | v13(§4.24) |
| `timeline.maskProgress`(イベント、ネイティブ発) | — | ワーカー→UIへマーシャリング | v13(§4.24) |

v6行の「実行スレッド」列は、2026-07-15のnative実装完了により実装コードで確認済みの値である。`ui.pickFolder`は`ui.pickFile`と同じくUIスレッド上でモーダルダイアログ(`IFileOpenDialog`、`shobjidl.h`)をポンプする。`fs.listFiles`/`fs.probeAudioDuration`はいずれも`backend.uploadFile`等と同様にHTTPワーカースレッドで実行される(`bridge_core.cpp`のコメントに明記)。`ui.resolveDroppedFiles`は`ping`/`getEditInfo`と同じ「`HandleRequestJson`内で完結する同期メソッド」に分類される — ディスク I/O もSDK呼び出しも無い純粋なJSONの読み替えだからである(実際のドロップファイル解決=`AdditionalObjects`の取得自体は、`HandleMessage`が`HandleRequestJson`を呼ぶ**前**に`webview_host.cpp`のWebMessageReceivedハンドラ側で完了している。§4.21参照)。

## 4. メソッド詳細

### 4.1 `ping`

- params: `{}`
- result: `{ pong: true, pluginVersion: string }`(`pluginVersion`は`kPluginVersion` = `"1.0.0"`)
- エラー: なし(常に成功)。

### 4.2 `getEditInfo`

- params: `{}`
- result: `{ width, height, rate, scale, sampleRate, frame }`(number)。AviUtl2 SDKの`EDIT_INFO`をミラー。
- エラー: `NO_EDIT_HANDLE`(編集ハンドル未取得、またはホストがまだ`EDIT_INFO`を返せない場合)。
- 実装は`layer` / `frameMax` / `layerMax`も追加でJSONに含める。**2026-07-21（Join復活・I4）でWebUI側の型`BridgeResultMap["getEditInfo"]`にもこの3つを宣言追記した**（Join UIが最前面レイヤー挿入に`layerMax`を使うため）。ネイティブは従来からこの3つを常に返しており、**契約バージョンのbumpは不要**（型のミラーを実装へ寄せただけ）。詳細は§9。

### 4.3 `backend.request`

LTX23バックエンドREST APIを1回プロキシする(WinHTTP、CORS回避)。

- params:
  - `method`: `"GET" | "POST" | "DELETE"`(必須)
  - `path`: `/api/v1`プレフィックスを含むフルパス、例 `/api/v1/status`(必須、`/`始まり)
  - `query?`: `Record<string,string>`(URLエンコードされクエリ文字列化)
  - `body?`: object(JSONとしてdumpされ`Content-Type: application/json`で送信。object/arrayのみ許可)
  - `timeoutMs?`: number(**v4.1**。`[1000, 600000]`にクランプ。省略時は既定30秒。数値以外を渡すと`BAD_REQUEST`)
- result: `{ status: number, body: object | null }`。**4xx/5xxもここでは正常結果**(reject されるのはトランスポート層の失敗のみ)。`body`は空/非JSONなら`null`。
- エラー: `BAD_REQUEST`(paramsパース失敗)、`BACKEND_UNREACHABLE`(接続不可/リセット)、`BACKEND_TIMEOUT`(WinHTTPタイムアウト)。
- 役割分担: `backend.request`は呼び出し側(WebUI)が`/api/v1`込みのフルパスを`path`に渡し、ネイティブ側`BuildBackendUrl()`は`base_url + req.path`をそのまま結合する(prefixを追加で付与しない)。一方`backend.downloadVideo`/`backend.uploadFile`はネイティブ側がjobId/kindからprefix無しの相対パスを組み立て、`kBackendApiPrefix`を明示的に付けてURLを作る(§4.4/§4.5)。

### 4.4 `backend.downloadVideo`

完成ジョブの動画(mp4。v16の`kind:"rgba"`ではMOV)をネイティブ側にダウンロードし、ローカルパスを返す。

- params: `{ jobId: string, joined?: boolean, kind?: "output" | "joined" | "rgba" | "chroma", color?: string }`。`jobId`に`/`・`\`・`..`が含まれると`BAD_REQUEST`。`kind`と`color`はcontract v16(下記の拡張注記)。
- result: `{ filePath: string, sizeBytes: number }`
- 保存先: `%LOCALAPPDATA%\NzVideomni\downloads\<jobId>.mp4`(`joined:true`なら`<jobId>_joined.mp4`。v16の`kind`ごとの名前は下記)。
- タイムアウト: 既定 **300秒**(`kDefaultDownloadTimeoutMs`、`timeoutMs`オーバーライド不可 — `backend.request`のみが対応)。
- エラー: `BAD_REQUEST`、`BACKEND_UNREACHABLE`、`BACKEND_TIMEOUT`、`DOWNLOAD_FAILED`(HTTP 200以外・`noClobber`の保存名を確保できない・保存先のファイルを開けない／書けない(Windowsのエラー番号を文に添える)。2026-10-15の分類の変更は§8の注記)。
- **contract v6での拡張(§4.20に詳細)**: `destDir?: string` / `fileName?: string` / `noClobber?: boolean`の3つが追加された。全て省略可能で、省略時はv6以前と完全に同じ挙動(上記の保存先固定パス)になる後方互換の拡張。
- **contract v16での拡張(2026-10-15、Alpha Genの出口)**: `kind?`と`color?`の2つが加わった。どちらも省略すればv15と同じ挙動になる。
  - `kind`: 取りに行く動画。省略時(または`null`)は`joined`から決める(`joined:true`なら`"joined"`、それ以外は`"output"`)。4つの値と、取りに行く先(`/api/v1`の後ろ)・既定の保存名の対応は次のとおり。
    - `"output"`: `/jobs/<jobId>/video` → `<jobId>.mp4`
    - `"joined"`: `/jobs/<jobId>/joined` → `<jobId>_joined.mp4`
    - `"rgba"`: `/jobs/<jobId>/alpha/rgba` → `<jobId>_rgba.mov`(透過つき。ProRes 4444)
    - `"chroma"`: `/jobs/<jobId>/alpha/chroma/<color>` → `<jobId>_chroma_<color>.mp4`(背景を色で塗りつぶした動画)
  - `color`: `kind:"chroma"`の塗りつぶしの色名(例: `green`)。`chroma`では必須。URLのパスとファイル名に入るため、英小文字`a`〜`z`だけからなる空でない文字列に限る。ほかの`kind`では使わないが、渡された場合も同じ検査をする。色名の一覧はバックエンド側が正本で(`ALPHAGEN_DESIGN.md` §10.2)、ネイティブは文字種しか見ない。
  - `BAD_REQUEST`になるもの: 4つ以外の`kind`、文字列でない`kind`、`chroma`で`color`が無い(または`null`・空)、`color`に英小文字以外を含む、`joined:true`と`"joined"`以外の`kind`の組。
  - 操作パネルは、作り直しで同じ名前のファイルをAviUtl2が開いたままになる場合に備え、`rgba`／`chroma`を`noClobber:true`(§4.20)で取りに行く。

### 4.5 `backend.uploadFile`

ローカルファイルをバックエンドのmultipartアップロードエンドポイントへ転送する。

- params: `{ kind: "image" | "video" | "audio", filePath: string, query?: Record<string,string> }`(`query`は**contract v10**。下記)
- result: `{ status: number, body: object | null }`(`backend.request`と同じ「4xx/5xxも正常結果」規約)
- 内部: `UploadPath(kind)` = `/upload/<kind>`、`kBackendApiPrefix`と結合。`Content-Type`は拡張子から推定(`ContentTypeForExtension`: png/jpg/jpeg/webp/mp4/mov/webm/mkv/wav/mp3/m4a/aac/flac/ogg、それ以外は`application/octet-stream`)。
- タイムアウト: 既定 **120秒**(`kUploadTimeoutMs`、`backend.request`と異なりオーバーライド不可)。
- エラー: `BAD_REQUEST`、`FILE_NOT_FOUND`(送信前のローカルファイルの確認に失敗＝存在しない(`GetFileAttributesW`)・読み取りで開けない・大きさが取れない・読めない(Windowsのエラー番号を文に添える)。2026-10-16の分類の変更は§8の注記)、`BACKEND_UNREACHABLE`、`BACKEND_TIMEOUT`。

**contract v10での拡張(2026-07-30、V2Vリボン範囲トリム)**

- `query?: Record<string, string>`: アップロードURLへ付けるクエリパラメータ。値は文字列のみ(数値・真偽値・null・入れ子オブジェクトは`BAD_REQUEST`)。`backend.request`が既に持っていた`query`と**同じ形・同じ実装を共有**する。
- **省略時の等価性(契約上の保証)**: `query`が無い/`null`/空オブジェクトのとき、組み立てられるURLは**v10以前と完全に同一**になる。これはnative側で`AppendQueryToUrl`が「空クエリならURLをそのまま返す」1箇所に集約されているため構造的に保証されている(`bridge_core.cpp`)。WebUI側も`timeline/sourceTrim.ts`の`trimQuery()`が無トリム時に`undefined`を返し、呼び出し側が`...(query ? { query } : {})`でキーごと落とす作りで、`query: undefined`を送ることがない。
- **nativeの実装関数名**: パースと文字列化は`bridge_core.h/.cpp`の共有純関数 **`BuildQueryString(value, out, err_message)`**(JSONオブジェクト→RFC 3986のパーセントエンコード済み`"a=b&c=d"`。失敗時はメッセージを返し、呼び出し側が自分のメソッド名を前置する)と **`AppendQueryToUrl(url, query)`**(空クエリならURL不変)。`ParseUploadFile`(`bridge_core.cpp`)が`UploadFileRequest.query`(`std::string`。エンコード済みの`"a=b&c=d"`、または空)へ詰め、`bridge.cpp`の`backend.uploadFile`分岐が`AppendQueryToUrl(CurrentBaseUrl() + kBackendApiPrefix + UploadPath(ureq.kind), ureq.query)`でURLを作る。`out->query`は毎回`clear()`されるため、リクエストオブジェクトを再利用しても前回のクエリが漏れない。`HttpClient::UploadFileAsync`・`http_client`側は無改修(`CrackUrl`がクエリをパスへ再結合するため)。なお`BuildQueryString`/`AppendQueryToUrl`は`ParseBackendRequest`／`BuildBackendUrl`の既存実装から切り出したもので、**エラー文字列は1バイトも変えていない**ため既存doctestがそのまま回帰テストとして機能する。
- **応答の`trimmed`**: 今日の唯一の利用者は`POST /upload/video`の`trim_start_sec`/`trim_duration_sec`([`API_REFERENCE.md`](API_REFERENCE.md) §3.10)で、`UploadVideoResponse`に`trimmed: boolean`が加わっている。ブリッジ自身は`body`をそのまま透過するだけなので契約としては`result`の形は変わらないが、`types.ts`の`UploadVideoResponseBody`に任意フィールドとして宣言してある。**トリムを要求したのに`trimmed`が`true`で返らなかった場合、WebUIはGenerateを止める**(`useChainForm`の理由コード`sourceTrimFailed`)——`video_id`自体は使えるが指しているのは元動画全体であり、誤った区間から生成するより止めるほうが安全という判断。
- **transport自体はトリム非依存**: `query`は意図的に汎用で、トリム専用の意味づけをnative側に持たせていない。将来ほかのアップロードエンドポイントがクエリを要求しても、この口をそのまま使える。
- **応答の`frame_count`／`fps`(2026-08-16、素材（末尾）＝End source)**: `POST /upload/video`の応答に実測のフレーム数とフレームレートが加わった([`API_REFERENCE.md`](API_REFERENCE.md) §3.10)。`trimmed`と同じく**ブリッジは`body`を透過するだけで契約の形は変わらず**、`types.ts`の`UploadVideoResponseBody`へ任意フィールド(`number | null`)として宣言してあるだけである。nativeは無改修。WebUIはこの2値から素材（末尾）の帯の長さを決め、取れなかったときは既知の尺からの推定→長さ不明としてブロック、と段階的に退避する。同じ機能で使う`max_frames`クエリも、上記の汎用`query`をそのまま使っている(**この口を作っておいたことの2つ目の配当**)。
- **逆順Chained（End source第2段階バッチ2、2026-08-18）はブリッジ契約に影響しない**: 複数クリップへの拡張はサーバー側の生成方式（`chain_math`のモード判定・Stage-1の生成順）が変わっただけで、アップロード応答の使い道（帯の長さ決定）も系統E（末尾合わせ）の純関数群（`AppShell.tsx`・`ChainedScreen.tsx`）も無改修のままである。nativeは1行も変わっていない。
- **冒頭動画と素材（末尾）の併用（2026-09-07）もブリッジ契約に影響しない**: サーバー側に`"bridge"`という名前のモードが増えたが、**これは生成方式の名前であって本書が扱うブリッジ（WebUIとnativeの間の取り決め）とは別物である。** 変わったのはサーバーが受理する組み合わせの範囲だけで、アップロード応答の使い道も系統E（末尾合わせ）の純関数群も無改修、nativeも1行も変わっていない。契約は[`API_REFERENCE.md`](API_REFERENCE.md) §5.2、フロントエンド側の記録は[`DEVLOG.md`](DEVLOG.md) §113。
- doctest: `native/tests/test_bridge_core.cpp`に9ケース追加(258→**267 pass/6 skip**。実測は`build/ninja-release/NzVideomni_tests.exe --test-suite-exclude=integration`)。
- **`timeline.getSelection`のv10追加フィールド(再生位置系)は2026-08-01に収録済み**: トリムの判定には、リボンが元動画のどこから再生を始めているか(AviUtl2の`動画ファイル`エフェクトの`再生位置`項目)が必要である。この項目の**単位**(秒／プロジェクトfpsのフレーム／ソースfpsのフレーム)はSDKのどこにも書かれておらず実機で1回採取する必要があったが、2026-08-01の採取・解析で**素材時間軸の秒**と確定した。これを受けて`playbackStartSec`／`playbackEndSec`／`hasPlaybackRange`／`playbackSpeed`／`loopPlay`／`sectionCount`の6フィールドを`bridge/types.ts`の`timeline.getSelection`結果へ載せ、本書§4.13へ追記した(`webui/src/timeline/sourceTrim.ts`のローカル型に暫定的に置いていた4フィールドはこれに伴い廃止し、同型は契約型の再エクスポートになった)。詳細な確定事実は[`V2V_RIBBON_TRIM_WORKORDER.md`](V2V_RIBBON_TRIM_WORKORDER.md) §4を参照。**実機ゲートは2026-08-01に全5項目合格し、テーマはクローズ済みである**([`REAL_BACKEND_CHECKLIST.md`](REAL_BACKEND_CHECKLIST.md) §4.12、[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-59)。同日、この6フィールドの**2つ目の消費者としてIC-LoRA参照動画のアップロード経路**が加わったが、契約側の変更は無い(`decideSourceTrim`／`trimQuery`という既存の純関数を`CreateScreen.tsx`から呼ぶだけで完結した)。
- **注記(2026-09-04、§3-140の副作用。契約は不変)**: 🎞挿入がエイリアス方式になり`再生位置`を明示するようになったため(§4.7)、**🎞で置いたオブジェクトのリボンを手で詰めてからV2Vへ送ると、これまでの全尺送信ではなくトリム送信になる**。ドラッグ＆ドロップで置いたオブジェクトの挙動と一致させる方向の変化であり、`decideSourceTrim`のロジックも本書の契約も1文字も変えていない(トリムしていない場合は`spanCoversWholeMedia`のゲートで従来どおり全尺のまま)。経緯は[`DEVLOG.md`](DEVLOG.md) §107。

### 4.6 `backend.getBaseUrl`

- params: `{}`
- result: `{ baseUrl: string }`(直接`<video src>`/`<img src>`を組み立てる用途。`settings.get`と値は同じソースだが用途が異なる — §4.11参照)
- エラー: なし。

### 4.7 `timeline.insertMedia`

- params: `{ filePath: string, layer?: number, frame?: number }`(`layer`/`frame`省略時は現在の編集カーソル位置)
- result: `{ inserted: true, layer: number, frame: number, usedFallback: boolean }`(`layer`/`frame`は実際に使われた解決後の値。`usedFallback`(**必須**、contract v14)は、指定位置での生成が`nullptr`を返して`layer_max+1`へ退避したとき真で、そのとき`layer`は退避先のレイヤーになる。`frame`は退避しても変わらない)
- 実装: `call_edit_section_param`のコールバック内で、メディア生成を一手に引き受けるnative側のヘルパ`CreateMediaObject`(`native/src/bridge.cpp`)を呼ぶ(メインスレッド・更新ロック下、**同期**)。同ヘルパは`get_media_info`1回で素材の実尺と音声トラックの有無を採り、尺は`round(総時間秒 × プロジェクトfps)`で決める(この式は§3-140の前後で変わっていない)。**動画かつ尺が1フレーム以上なら、ドラッグ＆ドロップ相当のエイリアス(`音声付き`キー込み)を組み立てて`create_object_from_alias`へ渡す**——`create_object_from_media_file`は`音声付き`を立てず、できたオブジェクトが青一色になり右クリックの「音声を分離」も出ないためである(§3-140)。静止画・音声のみ・素材情報が読めない・尺が0フレームへ丸まる・パスにCR/LFを含む、のいずれかなら**従来どおり`create_object_from_media_file(file, layer, frame, length)`**を呼ぶ。エイリアス経路が`nullptr`を返した場合と、できたオブジェクトが要求尺より短かった場合(deleteしてから)も同APIへ退避する(**三重の安全網**)。詳細は[`DEVLOG.md`](DEVLOG.md) §107、SDK側の確定知見は[`SDK_REFERENCE.md`](SDK_REFERENCE.md) §16(g)(h)。
- **重なったときの退避(contract v14、2026-10-06)**: 指定位置(省略時はカーソル位置)での`CreateMediaObject`が`nullptr`を返したら、**`layer_max+1`(必ず空いている最前面の新しいレイヤー)・同じフレーム・同じ実尺で1回だけ再試行する**。同じ`call_edit_section_param`の中で行うので、取り消し(Ctrl+Z)は1回で済む。規則は`timeline.insertMediaForJob`の置換経路(§4.25.7)と同じである。素材の尺が求まった(1フレーム以上の)とき、既存オブジェクトと重なると最終的に`nullptr`になる根拠は、`create_object_from_media_file`が尺つきの重なりで`nullptr`を返すこと([`SDK_REFERENCE.md`](SDK_REFERENCE.md) §16(c))と、エイリアス経路が黙って短く作った場合も上の安全網(実尺不足なら削除して`create_object_from_media_file`で作り直す)が`nullptr`へ導くことである(エイリアス経路そのものの衝突挙動は未実測。§16(h))。再試行も失敗すれば`INSERT_FAILED`。
- **注記(2026-10-15、contract v16)**: `.mov`も同じ経路で置ける(拡張子の検査なし)。2026-10-15の関門で、L-SMASH Worksが透過つき(ProRes 4444)の`.mov`を透過つきで読めることを確認した。v16の`backend.downloadVideo`(`kind:"rgba"`、§4.4)が落とした`<jobId>_rgba.mov`はこの経路で置く。
- エラー: `BAD_REQUEST`(`filePath`欠落/空)、`FILE_NOT_FOUND`(送信前チェック)、`NO_EDIT_HANDLE`(編集ハンドル未取得、または`call_edit_section_param`が実行されなかった)、`INSERT_FAILED`(**エイリアス経路と従来API経路の両方が失敗**して`nullptr`しか得られなかった — 非対応形式や位置重複。v14以降は`layer_max+1`への再試行も失敗したとき。メッセージは§3-140で経路中立な`media object creation failed (unsupported format or overlapping object)`へ改めた)。

### 4.8 `timeline.captureFrame`

現在(または指定)のタイムラインフレームをPNGとしてディスクに書き出す(I2V用の条件画像取得)。

- params: `{ frame?: number }`(省略時は`get_edit_info().frame`)
- result: `{ filePath: string, width: number, height: number, frame: number }`
- 保存先: `%LOCALAPPDATA%\NzVideomni\captures\frame_<frame>_<yyyymmdd_HHMMSS_fff_nnn>.png`
- 内部フロー: `rendering_scene_video(frame, ...)`でレンダリングをキュー→レンダリングスレッドのコールバックで`PIXEL_RGBA`をピッチ考慮でコピー→HTTPワーカーへ引き渡し→WIC PNGエンコード(RGBA→BGRA変換、§ [DEVLOG.md](DEVLOG.md)参照)。
- タイムアウト: レンダリングコールバック到着待ちは**10秒**(ハードコード、`timeoutMs`パラメータ非対応)。
- エラー: `NO_EDIT_HANDLE`(編集ハンドルまたは`rendering_scene_video`関数ポインタが無い)、`BAD_REQUEST`(`frame`が整数でない)、`CAPTURE_FAILED`(`rendering_scene_video`が`false`を返す/コールバックが10秒以内に届かない/バッファが空・短い/PNGエンコード失敗)。

### 4.9 `ui.pickFile`

- params: `{ kind: "image" | "video" | "audio" | "imageOrVideo" | "audioOrVideo" }`
  - **`"imageOrVideo"`(contract v7として本書に追補。ネイティブ実装自体は先行して完了していた)**: Chainedの素材（末尾）の欄(`ChainEndSourcePanel.tsx`)用。単一のダイアログで画像・動画どちらも選べる組み合わせフィルタを先頭に出し(`bridge_core.cpp`の`PickFileFilter`)、呼び出し側(`modes/chained/sourceRouting.ts`の`routeSourceByExtension`)が選ばれたファイルの拡張子から事後的に画像/動画のどちらとして扱うかを振り分ける — ダイアログ自身が事前にkindを決め打ちしない設計。
  - **`"audioOrVideo"`(contract v18)**: 音声と動画のどちらも選べる欄用。`"imageOrVideo"`と同じ作りで、先頭に結合フィルタ「Audio or video files (*.wav;*.mp3;*.m4a;*.aac;*.flac;*.ogg;*.mp4;*.mov;*.webm;*.mkv)」を出し、続けて音声単体、動画単体、「All files (*.*)」の順に並ぶ。拡張子の一覧は`"audio"`と`"video"`のものと同じで、呼び出し側が選ばれたファイルの拡張子から音声/動画を振り分ける。
- result: `{ filePath: string, fileName: string }`
- 実装: `GetOpenFileNameW`のネイティブOpenダイアログ(UIスレッド上でモーダルポンプ、フィルタはバックエンドの許可拡張子と一致 — 画像`png/jpg/jpeg/webp`、動画`mp4/mov/webm/mkv`、音声`wav/mp3/m4a/aac/flac/ogg` + 「すべてのファイル」。`"imageOrVideo"`は画像+動画の結合フィルタ→画像単体→動画単体→すべてのファイル、`"audioOrVideo"`は音声+動画の結合フィルタ→音声単体→動画単体→すべてのファイル、の順)。
- 再入防止: ダイアログが既に開いている間に2件目の`ui.pickFile`が来ると`DIALOG_FAILED`(`pick_dialog_open_`アトミックフラグ)。
- エラー: `BAD_REQUEST`(`kind`不正)、`CANCELLED`(ユーザーがキャンセル — UIでエラー扱いしない)、`DIALOG_FAILED`(ダイアログ自体の失敗、または再入)。
- **WebUI側ローカル待機上限なし**: モーダルダイアログはユーザーが閉じるまで同期的に待つのが正しい動作であり「タイムアウト」という概念が無い。`RequestDispatcher`は`ui.pickFile`に対してローカルタイマーを張らない(`NO_LOCAL_TIMEOUT_METHODS`、§6参照)。ユーザーがダイアログで10秒以上迷っても、WebUI側が先に諦めて選択結果を握りつぶすことはない。

### 4.10 `ui.makeThumbnail`

ローカル画像をダウンスケールしてdata URLとして返す(キーフレームカードのサムネイル用)。contract v17からは、動画を渡すと先頭のフレームを同じ形で返す(下の拡張注記)。

- params: `{ filePath: string, maxDim?: number }`(`maxDim`既定256、`[16, 1024]`にクランプ)
- result: `{ dataUrl: string, width: number, height: number, sourceWidth: number, sourceHeight: number }`(`dataUrl`は`data:image/jpeg;base64,...`)
- サイズ計算: 長辺が`maxDim`以下なら等倍(アップスケールしない)。それ以外は長辺を`maxDim`に合わせ、短辺を四捨五入(最低1px)。
- エラー: `BAD_REQUEST`(`filePath`欠落/`maxDim`が数値でない)、`FILE_NOT_FOUND`(送信前チェック)、`THUMBNAIL_FAILED`(WICデコード/リサイズ/JPEGエンコード失敗)。
- **拡張(2026-10-27、contract v17＝動画の先頭フレーム)**: 拡張子が動画(`.mp4`／`.mov`／`.webm`／`.mkv`。大文字小文字は問わない)のときは、Media Foundationで先頭のフレームを1枚だけ読み、上と同じ縮小とJPEG化をして返す。`sourceWidth`／`sourceHeight`は動画の表示上の大きさである(H.264は16画素単位で復号するため、1080行の動画が1088行で出てくることがある。下の余り行は切り落とす)。回転情報と画素の縦横比は反映しない。8192×8192を超えるフレームと、メモリの確保に失敗したときも`THUMBNAIL_FAILED`になる。画素の取り出しは`IMFMediaBuffer::Lock`の1本で、行の向きはstrideの符号で決める(負なら下から上)。負のstride(下から上)の経路は実機で未検証。読めない動画(Windowsに復号器が無い形式・壊れたファイルなど)は`THUMBNAIL_FAILED`になり、WebUIは画像と同じく黙って固定の絵に戻す。引数・応答・エラーコードは変わらない。実装は`wic_png.cpp`の`MakeJpegThumbnailFromVideo`で、`bridge.cpp`が拡張子で振り分ける。

### 4.11 `settings.get`

- params: `{}`
- result: `{ baseUrl: string }`(`SettingsStore`の現在値。ストア未初期化時は組み込み既定 `http://127.0.0.1:18620`)
- `backend.getBaseUrl`との違い: `getBaseUrl`は`<video>/<img>`の直接参照URL構築用、`settings.get`は接続設定パネルの表示/編集用。値のソースは同じ(`Bridge::CurrentBaseUrl()`)。

### 4.12 `settings.set`

- params: `{ baseUrl?: string }`。省略または`null`は「読むだけ」の no-op(現在値をそのまま返す)。
- result: `{ baseUrl: string }`(正規化後の値。末尾`/`除去等は`NormalizeBaseUrl`参照)
- バリデーション(`NormalizeBaseUrl`): `http://`または`https://`で始まること(大小文字区別)、スキーム後のホスト部が非空であること。フルRFC 3986パースではない軽量チェック。
- 永続化: 検証成功時、`%LOCALAPPDATA%\NzVideomni\settings.json`へベストエフォートで書き込み(書き込み失敗はログのみでAPI呼び出し自体は成功扱い)。
- エラー: `BAD_REQUEST`(`baseUrl`が文字列でない、正規化失敗、または設定ストア未初期化)。

### 4.13 `timeline.getSelection`(contract v5)

現在のタイムライン選択/カーソル状態のスナップショットを返す。右クリック生成の配線(`useMenuRouter`→`deriveGenerationParams`)が、切り出し範囲や生成解像度の決定に使う。

- params: `{}`
- result:
  - `hasRange: boolean` / `rangeStart: number` / `rangeEnd: number` — フレーム範囲選択(`EDIT_INFO.select_range_start/end`起源。未選択なら`hasRange:false`)。
  - `selected: Array<{ layer, frameStart, frameEnd, effectName, filePath: string|null, objectName: string|null, mediaWidth: number, mediaHeight: number }>` — 選択中の各タイムラインオブジェクト。`filePath`/`objectName`は取得できない場合`null`。
    - **`frameStart`/`frameEnd`は「包含」である(2026-09-04に決着・解決済み)**: ネイティブは`OBJECT_LAYER_FRAME`の`start`/`end`を**素通しで**載せており(`bridge.cpp`の`GetSelectionEditProc`)、その`end`は**包含**(最後に占有するフレームそのものを指す)と確定した([SDK_REFERENCE.md](SDK_REFERENCE.md) §16 (h)が正本)。したがって**webui側が`frameEnd`を包含と読み、リボン長を`frameEnd - frameStart + 1`で算出しているのは正しい**(`timeline/prefillSeed.ts`・`jobs/fpsConvert.ts`・`timeline/retakeWindow.ts`)。[DEVLOG.md](DEVLOG.md) §44.4の「ネイティブ現物で`frameEnd`はinclusiveと確定した」という記録も**復権した**。
      - **経緯（同日中の訂正）**: 2026-09-04にいったん本項へ「`end`は**排他**と確定した——§44.4の包含と正面から衝突する・突き合わせは未了」と書いたが、**これは実機ログの誤読で、撤回した**。`end - start`が要求`length`と一致していたのは`end`が排他だったからではなく、**作られたオブジェクトが要求より1フレーム長かった**（エイリアスの`frame=`ヘッダに`length`をそのまま書いていた）ためである。**webui側は1行も変えていない**——直したのはネイティブの`NormalizeAliasObjectFrameHeader`が書く値だけで、`frame=0,length`→`frame=0,length−1`の1箇所である。詳細は[DEVLOG.md](DEVLOG.md) §107.11。
    - **`mediaWidth` / `mediaHeight`(2026-07-08追加)**: 選択オブジェクトが参照するメディアファイルの実解像度(整数)。ネイティブの`GetSelectionEditProc`(`bridge.cpp`)が、選択オブジェクトのファイルパスに対して`EDIT_SECTION::get_media_info`([SDK_REFERENCE.md](SDK_REFERENCE.md) §5.1)を呼び出して取得する。**解決できない場合(音声/図形オブジェクト、`get_media_info`未提供、失敗時)は`0`を返す(`null`にはしない)** — 「不明」は常に`0`として表現される。右クリック生成時の出力解像度を入力素材に合わせるためのseam(`webui/src/timeline/deriveGenerationParams.ts`)がこの値を最優先で参照する。
  - `cursorFrame` / `cursorLayer` — 編集カーソル位置。
  - `rate` / `scale` / `sampleRate` — `getEditInfo`と同じプロジェクトのフレームレート/サンプルレート(frame⇄time換算用)。
- エラー: `NO_EDIT_HANDLE`(編集ハンドル未取得、または`call_edit_section_param`が実行されなかった場合)。
- 実装注記: `get_media_info`の実際の挙動(取得不能ケースの扱いを含む)は**実機で確定済み**(2026-07-19 G1実機ゲート。プロジェクト解像度と異なるpngで実寸一致を確認。[TIMELINE_ALPHA_REQUIREMENTS.md](TIMELINE_ALPHA_REQUIREMENTS.md)第6節・[SDK_REFERENCE.md](SDK_REFERENCE.md) §16(a)〜)。コード上の`// REALDEVICE-VERIFY:`コメントはこのゲート消化に伴い整理対象。
- **拡張(2026-07-19〜20、右クリック再設計)**: `selected[]`の各要素に**`textContent: string|null`**(テキストオブジェクトの本文。`GetSelectionEditProc`が`get_object_item_value("テキスト","テキスト")`で取得。テキスト以外は`null`)と**`mediaDurationSec: number`**(選択メディアの実尺。長さガードに使用)が追加された。実装済みだが本書は詳細をSPEC側へ委譲する(下記§4.14の注記参照)。

- **拡張(2026-08-01、contract v10のもう半分＝再生位置系6フィールド)**: `selected[]`の各要素に、V2Vリボン範囲トリム(台帳[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-59。起票時は`PENDING_TASKS.md` §1-6)の判定に必要な6フィールドが追加された。すべて`動画ファイル`エフェクトのオブジェクトについてのみ意味を持ち、それ以外は既定値のまま返る。

  | フィールド | 型 | 意味 |
  | --- | --- | --- |
  | `playbackStartSec` | `number` | リボンが再生している**素材ファイル側の開始位置(秒)**。 |
  | `playbackEndSec` | `number` | 同・**終了位置(秒)**。 |
  | `hasPlaybackRange` | `boolean` | 上2つが実際に読めたかどうか。`false`なら値は無意味。 |
  | `playbackSpeed` | `number` | AviUtl2の`再生速度`を**1.0スケールに正規化**した値(生値は`"100.00"`のような百分率文字列で、nativeが100で割る)。取得できないときは`1.0`。 |
  | `loopPlay` | `boolean` | AviUtl2の`ループ再生`項目(生値`"0"`/`"1"`)。取得できないときは`false`。 |
  | `sectionCount` | `number` | 中間点で区切られた区間数(`get_object_section_num`)。取得できないときは`1`。 |

  - **単位は秒で確定済み(2026-08-01の実機調査)**。`再生位置`項目の生値は`開始,終了,再生範囲,0`という**4フィールドのCSV**で(例: `"2.000,10.700,再生範囲,0"`)、先頭2つが**素材の時間軸上の秒**(小数3桁固定・ピリオド小数点)である。**プロジェクトのフレームレートには依存しない**(同じ「頭を2秒削る」操作が30fpsでも24fpsでも`2.000`になることを実測)。無加工のリボンでも`0.000,<素材全長>`が省略されずに明示的に入る。第3フィールドは日本語のモード名なので、nativeのパーサ(`ParsePlaybackRange`、`bridge_core.cpp`)は**フィールド数にもモード名にも依存せず先頭2つの数値だけを読む**。
  - **`get_object_track_value`は使えない**: このAPIは`再生位置`について**常に第1値しか返さない**(実機で確認)。第2値はトラックAPIからは取得不能なため、生文字列のパース一択である。
  - **nullableにしない**: `mediaWidth`/`mediaHeight`と同じく「非nullable＋明示のhasフラグ」方式を採る。`0.0`は「先頭から再生」という正当な値でもあるため、値そのものでは「読めなかった」を表現できないからである。
  - **`types.ts`側では6つとも任意フィールド(`?`)として宣言している**。これは**古いプラグインが返さない場合にWebUIが安全側(＝トリムせず全体をアップロード)へ倒れる**ためだけの措置で、現行のnativeは常に6つとも返す。
  - 消費側は`webui/src/timeline/sourceTrim.ts`の`decideSourceTrim`のみ。切り出し尺は**`min(リボンの秒数, playbackEndSec − playbackStartSec)`**で決める(両方向のはみ出しを潰すため。理由は[`V2V_RIBBON_TRIM_WORKORDER.md`](V2V_RIBBON_TRIM_WORKORDER.md) §4を参照)。

- **拡張(2026-09-01、contract v11＝素材fps)**: `selected[]`の各要素に、右クリックプリフィルのfps軸「素材に合わせる」を成立させるためのフィールドが1つ加わった。台帳の記録は[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-13-02(2026-09-01にオーナーの実機ゲート合格でクローズ。起票時は[`PENDING_TASKS.md`](../../../Docs/PENDING_TASKS.md)§3-13で、実機ゲート待ちの間は同書§2-5。どちらも同書では欠番)。`動画ファイル`エフェクトのオブジェクトについてのみ意味を持ち、それ以外は既定値のまま返る。

  | フィールド | 型 | 意味 |
  | --- | --- | --- |
  | `mediaFps` | `number` | 素材そのもののフレームレート。Media Foundationが返す`MF_MT_FRAME_RATE`(分子/分母の`UINT32`対)をdoubleへ直した値で、**取得できないときは`0`**。 |

  - **nullableにしない**: `mediaWidth`/`mediaHeight`とまったく同じ規約で、「不明」は常に`0`として表現する(`null`は返さない)。fpsに`0`という正当な値は存在しないため、値そのもので「読めなかった」を表現できる。
  - **nativeが返すのは生値で、整数へのスナップはwebui側で行う**。29.97(30000/1001)は`29.97…`のまま返り、`29.97→30`・`23.976→24`という丸めは`webui/src/modes/single/paramUtils.ts`の`snapFrameRate`(`Math.round`のあと`[1, 60]`へクランプ。台帳§3-71/§3-72対策で、素材段だけでなくfpsが決まりうる全入口の丸めを担う正本へ統合された)が担当する。`media*`は「素材由来の事実」を運ぶ枠であって方針を混ぜないため、という規約上の理由による分担である。
  - **Matroska(mkv/webm/mk3d)は規則で`0`である(2026-10-14改訂)**。AviUtl2はbeta10でMedia Foundationのファイルリーダーを外しL-SMASH Worksが標準構成になったので、**「AviUtl2が読めるファイル」と「Media Foundationがfpsを正しく答えられるファイル」は同じ集合ではない**(mp4/movは確実)。Windows 11のMedia Foundationにはmkv用の部品(`mfmkvsrcsnk.dll`の「MKV Byte Stream Handler」。登録されている拡張子は`.mkv`・`.webm`・`.mk3d`ほか)があってmkv/webmを開けるが、**fpsを本来の半分で返す**(2026-10-14の実測: 29.97の素材が14.985、30が15、24が12。h264でBフレームの有無やストリーム内の時刻情報によらず、vp9のwebmでも同じ。同じh264をmp4/movに入れると正しく30000/1001。別の属性にも正しい値は無い。表はバックエンド[`VERIFICATION_LOG.md`](../../../Docs/VERIFICATION_LOG.md) §154)。誤った値は不明より害が大きいので、`ProbeMediaFps`は**拡張子が`.mkv`・`.webm`・`.mk3d`(大文字小文字を問わない)ならMedia Foundationを開かずに`0`(不明)を返す**規則にした。正しく読めるmkvがあっても見分けられないので一律である。`0`が返るとwebuiはプロジェクトfpsへ落ちる——これは異常ではないのでnative側はログにも出さない。(当初は「Media Foundationはmkv/webmを開けないので読めない」と書いていたが、実際には開けて半分の値を返していた。)
  - **`types.ts`側で任意フィールド(`?`)にしているのは、旧nativeビルドとの互換のためだけ**である(v10の再生位置系6フィールドとまったく同じ理由)。現行のnativeは常に返す。
  - 消費側は`prefillSeed.ts`のfps3段決定だけである——①fps軸が`material`なら`snapFrameRate(mediaFps)`(`paramUtils.ts`が正本)、②読めなければ選択のプロジェクトfps(`rate`/`scale`、これも同じ`snapFrameRate`で丸める)、③それも無ければconfig既定、の順に落ちる。
  - native実装は新規モジュール`native/src/media_fps_probe.{h,cpp}`(`MFCreateSourceReaderFromURL`→`GetNativeMediaType`→`MFGetAttributeRatio`。**最初の映像ストリームのネイティブ型を読むだけでデコーダを作らず1フレームも復号しない**ので、コストはファイル尺に比例しない)と、`bridge.cpp`の`GetSelectionEditProc`が動画エフェクト限定ブロック内から呼ぶ配線からなる。`MFStartup`は`std::call_once`でプロセス1回・対応する`MFShutdown`は意図的に呼ばない(プラグインの寿命＝プロセスの寿命であり、毎クリックのStartup/Shutdown往復と`Mp4Writer`稼働中の参照カウント落ちを同時に避けるため。理由はヘッダのコメントが正本)。COM初期化はUIスレッドがSTAなので`COINIT_APARTMENTTHREADED`を要求し、`S_FALSE`と`RPC_E_CHANGED_MODE`のどちらも失敗として扱わない。

- **拡張(2026-09-11、contract v12＝`effectName`のフォールバック)**: `selected[]`の`effectName`に、**メディア3種(動画ファイル／画像ファイル／音声ファイル)にもテキストにも当たらないオブジェクトについて、エイリアスの先頭の効果名**が入るようになった。フィールドの増減は無く、**これまで空文字だった枠が埋まるだけ**である。

  - 直接の用途は物体追尾で、**部分フィルタを右クリックしたときに`effectName`が`"部分フィルタ"`になる**ことが、右クリック項目#21の種別ガードの成立条件である([`RIGHTCLICK_REDESIGN_SPEC.md`](RIGHTCLICK_REDESIGN_SPEC.md) §4-1・§4-3)。副作用として、部分フィルタ以外の効果オブジェクトにもそれぞれの効果名が載る。
  - **既存の4種判定は1つも動かない。** webui側の種別判定(`classifySelectionKind`)は知っている名前の集合の外をすべて「不明」へ落とすので、新しく入る名前は`"部分フィルタ"`を除きこれまでどおり「不明」として扱われる。
  - 判定の順序は「メディア → テキスト → 先頭の効果名」で、フォールバックはテキスト判定が外れた枝の中にある(`bridge.cpp`の`GetSelectionEditProc`。エイリアスがそもそも無いオブジェクトはこの枝に入らない)。**部分フィルタの中で効果の順序を入れ替えると先頭の効果名も変わりうる**点は、実機確認の対象として[`OBJECT_TRACKING_DESIGN.md`](../../../Docs/OBJECT_TRACKING_DESIGN.md) §9に挙げてある。

### 4.14 `timeline.menuInvoked`(イベント、ネイティブ→WebUI、contract v5)

右クリックメニュー(タイムラインオブジェクト/レイヤーメニュー)からアクションが選ばれた際に、ネイティブがプッシュするイベント(`§1.4`のイベント機構を実際に使う初めてのケース)。

```json
{ "event": "timeline.menuInvoked", "data": { "action": "...", "selection": { /* timeline.getSelectionと同じ形 */ } } }
```

- `data.action: string` — 右クリックで選ばれたアクション種別(例: 続き生成/img2vid/IC-LoRA等。値の一覧は`webui/src/timeline/menuRouting.ts`)。
- `data.selection` — イベント発火時点の選択のスナップショット。形は`timeline.getSelection`と同じだが、`effectName`・`filePath`・寸法(`mediaWidth`/`mediaHeight`)・`textContent`は入らない。使う前に`timeline.getSelection`で取り直す。
- 消費側: `webui/src/timeline/useMenuRouter.ts`がこのイベントを購読して`RoutedMenuCommand`へルーティングし、`webui/src/shell/AppShell.tsx`の`onRoute`が実際にモード切替＋intentプリフィルを行う(2026-07-08の右クリック配線実装で新規に結線。以前は`useMenuRouter`を消費するコンポーネントが存在しなかった)。詳細は[DEVLOG.md](DEVLOG.md) §7参照。
- **注記(2026-07-19〜20、右クリック再設計)**: `data.action`の値集合（メニュー項目）は再設計で刷新された。素材種別ごとの新メニュー（`referenceVideo`／`audioToVideo`／`appendText`ほか。`videoAudioToVideo`はこの時点の項目だったが、contract v18で削除した）に変わり、旧「全10アクション」「`sendToChain`（生成画面へ送る）」は廃止・再編されている。現行の項目一覧・振る舞いの唯一の正は[`RIGHTCLICK_REDESIGN_SPEC.md`](RIGHTCLICK_REDESIGN_SPEC.md)を参照。
- **注記(2026-07-20、第2段階でのアクションID追加)**: レイヤーメニュー（`kLayerMenuItems`）に`addCurrentFrameAsKeyframe`（現在フレームをキーフレームに追加）・`currentFrameToClipChain`（現在フレームから長尺動画を生成、i2v Clip Chain）の2件が加わり、`data.action`の値集合は全12種（オブジェクトメニュー8種＋レイヤーメニュー4種）になった。**この追加は`timeline.menuInvoked`イベント自体のRPC形状（`data.action: string` / `data.selection`の各フィールド）を一切変えていない**——新しい`action`文字列が2つ増えただけで、ペイロードのスキーマは§4.13/§4.14に記載のとおり不変である。そのため契約バージョンは**v8のまま**据え置いている。あわせてネイティブ側`SnapshotSelection`に`use_mouse_frame`という真偽値引数が新設されたが、これは`timeline.menuInvoked`が送る`data.selection`の**値の決め方**（カメラ系3項目のみ`cursorFrame`を右クリック位置ではなく`EDIT_INFO`のカーソル値のまま据え置く）を変えるだけで、`data.selection`が持つフィールド自体の増減は無い。項目の詳細・配置基準は[`RIGHTCLICK_REDESIGN_SPEC.md`](RIGHTCLICK_REDESIGN_SPEC.md) §3-6・§5-1を参照。
- **注記(2026-07-22、フロントエンド微調整バッチでのアクションID追加)**: オブジェクトメニュー（`kObjectMenuItems`）に`insertProvisionalResult`（⬇ この生成結果を今すぐ挿入）、レイヤーメニュー（`kLayerMenuItems`）に`insertLatestResultHere`（⬇ 最新の生成結果をここに挿入）の2件が加わり、`data.action`の値集合はオブジェクトメニュー9種＋レイヤーメニュー5種の**全14種**になった。**この追加も`timeline.menuInvoked`イベントのRPC形状（`data.action: string` / `data.selection`）を一切変えていない**——新しい`action`文字列が2つ増えただけである。両アクションとも新規RPCを伴わず、WebUI側でジョブ台帳の逆引きと既存RPC（`timeline.insertMediaForJob`〔#13＝仮オブジェクトの🎞置換挿入〕／`timeline.insertMedia`〔#14＝位置指定の素挿入〕）を組み合わせて処理する。そのため契約バージョンは**v9のまま**据え置いている。項目の詳細・振る舞いは[`RIGHTCLICK_REDESIGN_SPEC.md`](RIGHTCLICK_REDESIGN_SPEC.md) §3-4・§3-6を参照。
- **注記(2026-10-31)**: `data.action`の値集合は全22種（オブジェクト17種＋レイヤー5種）。
- **注記(2026-07-22、フロントエンド微調整バッチ第2波〔X1〜X6〕は契約変更なし)**: 第1波に続く第2波（[`DEVLOG.md`](DEVLOG.md) §47）はwebuiのみの改修で、**ブリッジ契約には一切変更が無い（v9のまま）**。予約詰まりの修正（X2）で送信失敗時に予約席とプレースホルダを掃除する処理は、既存の`deleteProvisionalByJob`（§4.14.1、v8）の再利用であり、新規メソッドもparams拡張も伴わない。予約席の再構築を台帳認識（reconcile）方式へ変えた変更（X2b）は、ネイティブへ渡すRPCを増やさないWebUI内部のロジックである。その他のX項目（FPS軸のグレーアウト・短クリップのクライアント側ゲート・右クリックv2vの1クリップ化・併用プリフィルのアコーディオン挙動・Settingsラベル）もすべてWebUI内で完結する。
- **注記(2026-08-09、W0〔共通スパイン〕でのアクションID追加)**: オブジェクトメニューに`outpaintVideo`（Outpainting）・`retakeRange`（Retake）の2件が加わり、`data.action`の値集合は**全16種（オブジェクトメニュー11種＋レイヤーメニュー5種）**になった。**この追加も`timeline.menuInvoked`イベントのRPC形状を一切変えていない**——新しい`action`文字列が2つ増えただけで、契約バージョンは**v9のまま**据え置いている。項目の詳細は[`RIGHTCLICK_REDESIGN_SPEC.md`](RIGHTCLICK_REDESIGN_SPEC.md) §3-4・§3-6を参照。
- **注記(2026-11-10、MiniMax H3 の Outpainting は契約変更なし)**: MiniMax H3 を選んでいるときも`outpaintVideo`がEditタブのOutpaintingサブタブを開くようになった(バックエンド台帳`PENDING_TASKS_CLOSED.md` 1-125)。変わったのはwebui側の判定と画面だけで(`unsupported_features`から`outpaint`が消え、画面は`constraints.outpaint`でH3の形に切り替わる。[`DEVLOG.md`](DEVLOG.md) §168)、**RPCの形状・`action`の値集合・契約バージョンは変えていない**(v18のまま)。
- **注記(2026-08-10、長尺A2Vでのアクション追加／2026-08-11、長尺IC-LoRAでのアクションID追加。記録漏れの遡及補完)**: オブジェクトメニューに、2026-08-10の長尺A2V（台帳[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-74）で`videoAudioToLongA2v`（🎬 この動画の音声でlong a2v。contract v18で削除）・`audioToLongA2v`（長尺A2V）の2件、続けて2026-08-11の長尺IC-LoRA（同§3-78）で`referenceVideoChain`（長尺IC-LoRA）の1件が加わった。いずれの追加も`timeline.menuInvoked`イベントのRPC形状を一切変えておらず、`action`文字列が増えただけで契約バージョンは**v9のまま**据え置いている。この2回の追加は当時ここに記録されないまま実装・デプロイされていたため、`data.action`の値集合は本注記の時点で**全19種（オブジェクトメニュー14種＋レイヤーメニュー5種）**まで進んでいたことをあわせて補記する。項目の詳細は[`RIGHTCLICK_REDESIGN_SPEC.md`](RIGHTCLICK_REDESIGN_SPEC.md) §3-4・§3-6を参照。
- **注記(2026-08-16、End sourceでのアクションID追加)**: endWithThis（素材（末尾）へ入れる）が加わり、data.action は全20種（オブジェクト15種＋レイヤー5種）。RPC形状は不変で契約バージョンはv10のまま。
- **注記(2026-09-11、物体追尾でのアクションID追加)**: trackObject（🎯 部分フィルタ → 🎯 物体追尾）が加わり、data.action は全21種（オブジェクト16種＋レイヤー5種）。RPC形状は不変で契約バージョンはv12のまま（追尾本体の新設RPCは§4.23）。
- **注記(2026-09-14、InpaintingでのアクションID追加)**: inpaintPartialFilter（マスクにする部分フィルタ）・inpaintVideo（描き替える動画）の2件が加わり、data.action は全23種（オブジェクト18種＋レイヤー5種）。RPC形状は不変で契約バージョンはv13のまま（マスク描画の新設RPCは§4.24）。
- **注記(2026-10-13、Alpha GenでのアクションID追加)**: alphaGenVideo（Alpha Gen）が加わり、data.action は全24種（オブジェクト19種＋レイヤー5種）。RPC形状は不変で、この追加では契約バージョンを上げていない。同じ時期のv15は`fs.probeMediaInfo`の結果に`fps`を足したことによる版である（§4.22）。項目の詳細は[`RIGHTCLICK_REDESIGN_SPEC.md`](RIGHTCLICK_REDESIGN_SPEC.md) §3-4を参照。
- **注記(2026-12-25、メニューの階層化)**: `imageToClipChain`が無くなり、`imageToClip1`〜`imageToClip6`（画像を足すChainedのクリップの番号）が加わった。階層は項目の名前の中の`\`で作り（[`RIGHTCLICK_REDESIGN_SPEC.md`](RIGHTCLICK_REDESIGN_SPEC.md) §3-3）、`data.action`は階層を含まない。RPC形状も契約バージョンも変わらない。
- **注記(2026-12-26、素材の種類での整理とアクションIDの追加)**: `referenceImage`・`videoRefToClip1`〜`videoRefToClip6`・`imageRefToClip1`〜`imageRefToClip6`・`audioRefToClip1`〜`audioRefToClip6`・`textToClip1`〜`textToClip6`（末尾の数字はChainedのクリップの番号）が加わった。`endWithThis`は、動画と画像の2か所の項目が同じ値を送る。RPC形状も契約バージョンも変わらない。項目の名前と動きは[`RIGHTCLICK_REDESIGN_SPEC.md`](RIGHTCLICK_REDESIGN_SPEC.md) §3-4を参照。

### 4.14.1 右クリック再設計(2026-07-19〜20、contract v8)で新設/拡張されたRPC群(注記・引数と応答は§4.25)

タイムライン右クリック再設計の第1段階で、仮オブジェクトのライフサイクルを担う**新設ネイティブRPCと既存RPCの契約変更**が加わった。**いずれも`webui/src/bridge/types.ts`とnative(`bridge_core.*`／`bridge.cpp`)に実装済み**である。**引数・応答・エラーコードは§4.25で収録した（2026-09-17）。UXの流れ（画面の側から見た振る舞い）の正本は[`RIGHTCLICK_REDESIGN_SPEC.md`](RIGHTCLICK_REDESIGN_SPEC.md) §5、契約型は`types.ts`である。** 本節は当時の要点（何が・なぜ加わったか）の記録として残す。

- **`timeline.updateProvisionalReservation`（新設・SPEC §5-3）**: 仮オブジェクトの「削除＋付け替え」を1編集セクション（アンドゥ1件）で原子的に行う。用途は(a)予約移動、(b)旧予約の削除、(c)自己修復（旧予約が見つからなければcreateのみ）。位置衝突時はnative側で`EDIT_INFO.layer_max`を参照し`layer_max+1`へフォールバックcreate。
- **`timeline.insertMediaForJob`（新設・SPEC §5-10）**: 完成動画の🎞挿入を、仮オブジェクトのマーカー位置（レイヤー・フレーム）へ**位置連動で置換**する（現在選択レイヤー・カーソル位置は無視）。1編集セクションで delete＋create（明示尺）を行いアンドゥ1件にまとめる。ロールバック用の機能フラグ`REPLACE_INSERT_ENABLED`（webui側）で旧経路＝`timeline.insertMedia`＋`timeline.deleteProvisionalByJob`へ即時退避できる。**注記（2026-09-04、§3-140）**: このRPCが使う生成プリミティブは`timeline.insertMedia`と共通の`CreateMediaObject`ヘルパへ集約され、動画は`create_object_from_alias`（`音声付き`込み）経由になった（§4.7の実装欄が正本。RPCの引数・応答は不変で、契約バージョンも据え置き）。
- **`timeline.deleteProvisionalByJob`**: jobID指定で仮オブジェクトを逆引き削除する（旧✅マーカー自動削除経路）。webuiが呼ぶのは、結合した動画の後片付け（`JobCard`）と、送信失敗時の予約のロールバック（`provisionalReservation`）の2箇所。通常の🎞は`insertMediaForJob`に一本化済みで、かつてのロールバック用フラグ`REPLACE_INSERT_ENABLED`はwebuiから撤去済み。
- **`timeline.insertProvisional`の契約変更**: 長さ指定が旧`lengthFrames`から**`numFrames`（生成フレーム数）＋`genFps`（生成フレームレート）**へ変更された。尺換算はwebuiでは行わず、native側が`ProjectFramesForPixels()`（`timeline_math.h`）でプロジェクトfps基準へ換算する。あわせて配置系統パラメータ（(A)素材直後／(B)素材と同開始で`layer_max+1`／(C)右クリック位置）と`textPrefix`（状況表示テキストの接頭辞）が加わった。`updateProvisionalReservation`も同じ`numFrames`／`genFps`／配置系統を受ける。
- **`timeline.projectLoaded`（イベント）**: **§4.25.10で収録した（2026-09-17）。**孤児（セッションまたぎ）仮オブジェクトの予約検出に使う。検出はテキスト本文の`[#id]`マーカーを第一手段、`object_name`の`NzVideomni#<id>`を名前フォールバックとする二重化設計（SPEC §5-7）。

### 4.15〜4.20: contract v6(バッチA2V + fsブリッジ、native実装完了)

以下6項目はバッチA2V(CSVマニフェスト駆動の一括生成)とwav長自動調整機能のために追加された。§0冒頭の注記のとおり、起票時点(2026-07-15の前半)はnative未実装だったが、**同日のフロントエンド追随グループ2セッションでnative(`native/src/bridge.cpp`・`bridge_core.cpp`・新規`wav_probe.h/.cpp`・`fs_util.h/.cpp`)を実装した**。以下は実装コード(`native/src/bridge.cpp`の各`*Worker`関数・`bridge_core.cpp`の`Parse*`関数)を突き合わせて確認済みの内容である。

### 4.15 `ui.pickFolder`(contract v6)

ネイティブのフォルダ選択ダイアログを開く(`ui.pickFile`のフォルダ版)。

- params: `{ title?: string }`(ダイアログのタイトル/プロンプト文字列。省略時はnative既定のタイトル)
- result: `{ folderPath: string }`
- エラー: `CANCELLED`(ユーザーがダイアログをキャンセル — `ui.pickFile`と同じ規約でUIではエラー扱いしない)、`DIALOG_FAILED`(ダイアログ自体の失敗)。
- 実装: `IFileOpenDialog` + `FOS_PICKFOLDERS`(`shobjidl.h`)によるモーダルダイアログ。`ui.pickFile`と同じUIスレッド上のモーダルポンプ方式。
- **WebUI側ローカル待機上限なし**: `ui.pickFile`と同じ理由(§4.9参照)で`RequestDispatcher`はローカルタイマーを張らない(`NO_LOCAL_TIMEOUT_METHODS`、§6参照)。

### 4.16 `fs.listFiles`(contract v6)

指定フォルダ直下(非再帰)のファイル一覧を返す。バッチA2Vのマニフェスト生成画面が、フォルダ選択後にwav素材の候補一覧を作るのに使う。

- params: `{ folderPath: string, extensions?: string[], withAudioDuration?: boolean }`
  - `extensions`: 拡張子フィルタ(`.`込み、例`[".wav", ".csv"]`)。**小文字比較**(大文字小文字を区別しない)。省略時はフィルタなし。
  - `withAudioDuration`: `true`の場合、`.wav`ファイルのみヘッダを実測して`durationSec`を返す。`.wav`以外のファイル、および読み取りに失敗した`.wav`は`durationSec: 0`(**エラーにはしない**)。
- result: `{ files: Array<{ name: string, path: string, sizeBytes: number, mtimeMs: number, durationSec: number }> }`
- **並び順は未規定 — 呼び出し側(WebUI)が`files`を必要な基準(通常は`name`)でソートすること**。native実装は`FindFirstFileW`/`FindNextFileW`によるWindowsファイルシステムの列挙順をそのまま返すため、ソート済みである保証はない(契約上の注意点として維持)。
- エラー: 存在しないフォルダを指定した場合もエラーにせず**空配列を返す**(`FindFirstFileW`が`INVALID_HANDLE_VALUE`を返すケースをそのまま空の結果として扱う実装。native実装確定によりこの挙動が確定した)。ディレクトリ・隠しファイル・システムファイルは列挙結果から除外される。

### 4.17 / 4.18 `fs.readTextFile` / `fs.writeTextFileAtomic`(撤去済み)

> **2026-07-18: `fs.readTextFile` / `fs.writeTextFileAtomic` / エラーコード`WRITE_LOCKED`はバッチA2VのCSV状態管理廃止に伴い撤去した。** contract v6で追加された両メソッド(旧§4.17/§4.18)は、バッチA2Vがマニフェストcsvの読み書きに使っていた唯一の消費者だったが、CSV状態管理そのものが廃止されたため利用者がゼロになった。ネイティブ側の`ParseReadTextFile`/`ParseWriteTextFileAtomic`(`bridge_core.h/.cpp`)、両ワーカー(`bridge.cpp`)、ディスパッチ、doctest、および専用エラーコード`WRITE_LOCKED`を削除した。この撤去自体は既存メソッドの純粋な削除のため単独では契約バージョンを繰り上げていないが、その後2026-07-20に右クリック再設計群の追加(§4.14.1)を理由に契約バージョンはv8へ繰り上げ済みとなっている。BOM処理などの汎用ヘルパー(`fs_util.h`)は他用途向けの汎用ユーティリティとして残置している。

### 4.19 `fs.probeAudioDuration`(contract v6)

単一ファイルのwavヘッダを読んで再生時間を計測する(`fs.listFiles`の`withAudioDuration`の単体版。生成長をアップロードしたwavの長さに自動調整するUIヒント用)。

- params: `{ filePath: string }`
- result: `{ durationSec: number, isWav: boolean }`
- `.wav`以外のファイル、および読み取りに失敗したファイルは`{ durationSec: 0, isWav: false }`を返す(**エラーにはしない** — ベストエフォートのUIヒント用途であり、妥当性検証には使わない設計)。

### 4.20 `backend.downloadVideo`のparams拡張(contract v6)

§4.4の`backend.downloadVideo`に、バッチA2Vが各クリップを呼び出し側指定のフォルダへ保存できるよう、後方互換の追加paramsが計4つ加わった(`destDir`/`fileName`/`noClobber`の3つに加え、2026-07-18に`reuseIfPresent`を追加)。4つとも省略可能で、全て省略すればv6以前と完全に同じ挙動になる。

- 追加params: `destDir?: string` / `fileName?: string` / `noClobber?: boolean` / `reuseIfPresent?: boolean`
  - `destDir`: 指定時はここへ保存する(native既定の一時/キャッシュ場所の代わり)。親フォルダが存在しなければ作成する。
  - `fileName`: 拡張子込みの希望ファイル名(native既定の`<jobId>[_joined].mp4`命名の代わり。contract v16以降の既定の名前は`kind`で決まる——§4.4)。
  - `noClobber`: `true`の場合、解決後のパスに既存ファイルがあっても**絶対に上書きしない** — ファイル名の幹(拡張子を除いた部分)に`_2`, `_3`, ...と付番し、衝突しない名前が見つかるまで続ける。ただし無制限ではなく**上限1000通り**(`bridge.cpp`の`kMaxNoClobberAttempts = 1000`)まで試し、それでも衝突が解消しなければ失敗する。
  - `reuseIfPresent`(2026-07-18追記): `true`かつ解決後の保存先(`noClobber`未指定時のパス)に既にサイズ>0のファイルが存在する場合、ダウンロードを省略して既存のパス/サイズを返す。クリップ単位の不変な出力の再取得を避けるためのオプション。`noClobber`(元々上書きしない)指定時は無視される。
- result(既存と同じ形): `{ filePath: string, sizeBytes: number }`。`filePath`は(`noClobber`による付番後を含め)**実際に書き込まれたパス**を返す。
- contract v16の`kind`／`color`(§4.4)は、この4つと組み合わせられる。`noClobber`の付番は拡張子を除いた幹に付くので、`<jobId>_rgba.mov`なら`<jobId>_rgba_2.mov`になる。

### 4.21 `ui.resolveDroppedFiles`(contract v7)

エクスプローラーからのドラッグ&ドロップで受け取ったファイルの、実際のローカルパスを解決する。ファイルのドロップを受ける入力欄(`webui/src/shell/useFileDrop.ts`)が使う。

**背景**: WebView2の`AllowExternalDrop`は既定`true`(本プロジェクトでは変更していない)なので、ページ上の素のDOM `dragover`/`drop`は追加のネイティブ実装なしですでに発火する。ただしJavaScriptの`File`オブジェクトからは実際のローカルパスが取れない(ブラウザのセキュリティ制限で、WebView2もこれを解除しない)。この制限を回避するのが`ui.resolveDroppedFiles`で、通常の`postMessage`ではなく`chrome.webview.postMessageWithAdditionalObjects(request, [file, ...])`(WebUI側は`NativeBridge.requestWithFiles`、`webviewBridge.ts`)でファイルを追加のCOMオブジェクトとして同梱して送る。ネイティブ側は`ICoreWebView2WebMessageReceivedEventArgs2::get_AdditionalObjects()`でこれを取得し、各要素を`ICoreWebView2File`へクエリして`get_Path()`で実パスを得る(`webview_host.cpp`)。

- params: `{}`(呼び出し側が指定できるフィールドは無い。下記の`__droppedPaths`はネイティブが強制的に注入する予約キーで、呼び出し側からは触れない)
- result: `{ files: Array<{ filePath: string, fileName: string }> }`。ドロップされたファイルのうち実パスへ解決できたものだけが、`AdditionalObjects`に並んでいた順のまま並ぶ。何も解決できなければ(あるいはドロップ自体が無ければ)`files: []`。
- エラー: 無し(常に成功。`__droppedPaths`が無い/空/型不正のいずれも単に「何もドロップされなかった」として`files: []`を返す — `bridge_core.cpp`の`ParseResolveDroppedFiles`)。

**セキュリティ規律(敵対的レビュー済み設計、2026-07-17に発火条件のBLOCKERを修正 — 必読)**: `params.__droppedPaths`はページ側が正当な手段で設定できるフィールドでは**ない**。`native/src/webview_host.cpp`のWebMessageReceivedハンドラは、受信した**あらゆる**メッセージについて次の3条件のいずれかに従って`params.__droppedPaths`の扱いを決める(判定は**必ずこの順序**で行う):

1. **このメッセージのAdditionalObjectsが1件以上ある** → `params`が(無ければ空オブジェクトとして生成してでも)存在する前提で、`params.__droppedPaths`を**必ず**実際に解決できたパスの配列(添付オブジェクトが1件もファイルへ解決できなければ空配列`[]`)で上書きする。生のメッセージ文字列が何であるか(`__droppedPaths`という部分文字列を含むかどうか)は一切関係ない。
2. **AdditionalObjectsが0件、かつ生のメッセージ文字列に`"__droppedPaths"`という部分文字列が含まれる** → 同じく`params.__droppedPaths`を上書きするが、こちらは実ドロップが無かったので**空配列`[]`に強制**する(偽装対策 — ページ側が「本物のドロップを装った`__droppedPaths`」を送り込んでも、必ず空配列に潰される)。
3. **AdditionalObjectsが0件、かつ部分文字列も含まれない** → 何もしない(素通し)。この場合`HandleRequestJson`側が`__droppedPaths`というキーを見る経路自体が存在しないため、書き換えの必要が無い(パフォーマンス上のfast path — 大多数の通常メッセージがこれに該当する)。

これにより、ページ側が偽の`__droppedPaths`を送り込んでも、ネイティブに届く前に必ず実際の値(または空配列)へ差し替えられ、`ui.resolveDroppedFiles`を「任意のローカルファイルを読み出せるプリミティブ」に転用することはできない。

- **BLOCKER修正の経緯(2026-07-17)**: 初版の実装は条件1と条件2の順序が逆で、「生のメッセージ文字列に部分文字列が含まれるか」を**先に**判定し、含まれなければAdditionalObjectsを一切確認せずに素通ししていた。ところが実際のドロップ経路(`webui/src/shell/useFileDrop.ts`)は`requestWithFiles("ui.resolveDroppedFiles", {}, [file])`のように**空の`params: {}`**を送るため、本物のドロップのリクエストJSONには`"__droppedPaths"`という文字列がそもそも一度も現れない。その結果、本物のドロップは常にこのfast pathで素通しされてしまい、AdditionalObjectsの解決も注入も一切実行されず、`ui.resolveDroppedFiles`は実機で常に`files: []`(→WebUI側は`resolveFailed`表示)を返すだけで、D&D機能全体が機能しない状態だった。判定順序をAdditionalObjectsの有無優先に直したことで解消している。なお、この抜け穴は`mockBridge.ts`のテスト用実装がネイティブの注入機構を経由せず、渡されたファイルの`.name`から直接`{filePath, fileName}`を合成していたため、webuiのテスト・native側のdoctestのどちらでも検出できなかった(併せて修正済み — 下記参照)。
- 上記の上書き処理(条件1・2)が**免除される**のは、生のメッセージ文字列がJSONオブジェクトとしてパースできない場合だけである — その場合`HandleMessage`側の`HandleRequestJson`も同じ理由で独立にパースへ失敗し`BAD_REQUEST`を返すため、ここで書き換えてもしなくても結果は変わらない。
- `ICoreWebView2WebMessageReceivedEventArgs2`へのクエリ自体が失敗した場合(古いWebView2ランタイム等)は、AdditionalObjectsが0件だったのと同じ扱いになる(条件2または3が適用される)。
- 実装は「発火条件の判定(AdditionalObjects取得・部分文字列チェック — WebView2/COM依存、`webview_host.cpp`)」と「JSON書き換え自体(純粋関数`InjectDroppedPathsIntoRequest(request_json, paths)`、`native/src/bridge_core.h/.cpp`)」に分離されている。後者は「パースできて`params`がオブジェクトなら、`params`が空(`{}`)であっても`__droppedPaths`キーを必ず生やして上書きする」「オブジェクトとしてパースできなければ元の文字列をそのまま返す」という規律を担う純粋関数で、WebView2非依存のためdoctest対象(`native/tests/test_bridge_core.cpp`) — 特に「空`params`のリクエスト＋非空`paths`→注入される」テストは今回のBLOCKERの再発防止テストとして追加した。`ParseResolveDroppedFiles`/`MakeResolveDroppedFilesResult`も同様にWebView2非依存でdoctest対象。AdditionalObjectsの実解決自体(`ExtractDroppedFilePaths`、`webview_host.cpp`、WebView2依存)は実機でしか確認できず、該当箇所に`REALDEVICE-VERIFY`コメントを残置している。
- `webui/src/bridge/mockBridge.ts`の`requestWithFiles`も、渡されたファイルから`params.__droppedPaths`を合成してから`ui.resolveDroppedFiles`のハンドラへ渡すよう修正済み(ネイティブの注入を模倣) — ハンドラ自身は`params.__droppedPaths`を読む実装になり、実物と同じ契約(注入されたキーを読む)をwebuiのテストが検証できるようになった。

- タイムアウト: 他の同期メソッド(`ping`/`getEditInfo`等)と同じ、WebUI側の既定ローカル待機上限**10,000ms**(`DEFAULT_TIMEOUT_MS`)がそのまま適用される。`ui.pickFile`/`ui.pickFolder`と違って**`NO_LOCAL_TIMEOUT_METHODS`には含まれない** — モーダルダイアログを開くわけではなく、ユーザー操作を待たない即時処理だからである(§6参照)。

### 4.22 `fs.probeMediaInfo`(contract v9、結果の`fps`はv15)

単一のローカルメディアファイルの再生時間と解像度を、ベストエフォートで取得する。Create画面の参照動画(IC-LoRA。参照した動画の動きや輪郭をなぞって生成する仕組み)欄・音声(A2V。音声から動画を生成する機能)欄のカードに、添付したファイルの尺を「12.3s」の形で表示するためのUIヒント用途。`fs.probeAudioDuration`(§4.19、wavヘッダのみを読む音声専用版)の一般化にあたり、動画・画像も含めて`get_media_info`で計測する点が異なる。

- params: `{ filePath: string }`(**非空必須**。欠落/空/非文字列は`BAD_REQUEST`)
- result: `{ durationSec: number, width: number, height: number, fps: number }`(**4つとも非nullable。不明なときは`0`**)。`durationSec`は秒。静止画は`0`(尺の概念が無い)。`fps`(contract v15)は動画のフレームレートで、Media Foundationが返す生の値(29.97の素材なら`29.97…`のまま。整数へ丸めない)。動画以外・読み取れなかったときは`0`(下記の拡張注記)。
- エラー: `BAD_REQUEST`(`filePath`が欠落/空/非文字列のときのみ)。**それ以外では一切rejectしない**(下記)。
- 実装: `native/src/bridge.cpp`の`ProbeMediaInfoEditProc`が、`call_edit_section_param`のコールバック内で`EDIT_SECTION::get_media_info`([SDK_REFERENCE.md](SDK_REFERENCE.md) §5.1)をUIスレッド同期で呼ぶ(`timeline.insertMedia`/`timeline.getSelection`と同じ流儀)。`get_media_info`が要求するワイド文字列は、UTF-8のfilePathをEditProc内ローカルの`std::wstring`へ変換して渡す(コールバックのライフタイム内でのみ有効にすることでライフタイム安全を担保)。パース/整形は`bridge_core.h/.cpp`の純関数`ParseProbeMediaInfo`/`MakeMediaInfoResult`が担い、こちらはWebView2非依存でdoctest対象(`native/tests/test_bridge_core.cpp`に6ケース追加)。
- **設計上の要点(失敗しても穏当に劣化する)**: `fs.probeAudioDuration`と同じく、取得できないケースはすべて`{ durationSec: 0, width: 0, height: 0, fps: 0 }`の**成功応答**に落とし、rejectしない。具体的には(a)編集ハンドルが無い(プロジェクト未オープン)、(b)`get_media_info`自体が失敗(AviUtl2が開けないファイル)、(c)`MediaInfoProvider`が未配線、のいずれも全ゼロ結果になる。mkv/webmはAviUtl2が開けるので尺と寸法は返り、`fps`だけがMatroskaの規則で`0`になる(§4.13の拡張注記。2026-10-14改訂。当初は「未対応の動画コンテナ(webm/mkv等)」も全ゼロになる場合に挙げていた)。呼び出し側(webui)はこの`0`を「不明」と解釈して尺表示を単に出さない。この「非表示への穏当な劣化」がベストエフォートUIヒントとしての正しい振る舞いであり、妥当性検証には使わない(§4.19の`fs.probeAudioDuration`と同じ設計思想)。**注意**: webui側のprobe用エフェクト(`useGenerationForm.ts`ほか)には`.catch()`を必ず付け、`BAD_REQUEST`(filePath不正)のときの唯一のreject経路がunhandled rejectionにならないようにする規律がある(敵対的レビューで指摘された事項。詳細は[`DEVLOG.md`](DEVLOG.md) §42)。
- ディスパッチ位置: `HandleMessage`の非同期インターセプトには入れず、`HandleRequestJson`の同期分岐(`ui.resolveDroppedFiles`の後)で処理される。§3の表では`timeline.getSelection`と同じ「UIスレッド上で`call_edit_section_param`を同期呼び出しするメソッド」に分類される。
- タイムアウト: 他の同期メソッドと同じWebUI側の既定ローカル待機上限**10,000ms**(`DEFAULT_TIMEOUT_MS`)。`NO_LOCAL_TIMEOUT_METHODS`には含めない(§6参照)。
- **拡張(2026-10-13、contract v15＝動画のfps)**: 結果に`fps`(`number`)が1項目加わった。Alpha Gen(動画から透過用の白黒マット動画を作る機能)の操作パネルが、右クリック送付・ドラッグ&ドロップ・ファイル選択のどの入口でも、このメソッド1本で元動画の寸法・長さ・fpsを得るために足した(台帳はバックエンド[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-227〔起票時 §1-85〕、設計はバックエンド[`ALPHAGEN_DESIGN.md`](../../../Docs/ALPHAGEN_DESIGN.md) §9)。
  - **読み取りの部品と規約はv11の`mediaFps`と同じ**である(§4.13の拡張注記)。読むのは`media_fps_probe.h`の`ProbeMediaFps`で、生の値を返し、整数への丸めは呼び出し側が行う。Matroska(mkv/webm/mk3d)はv11と同じ規則で常に`0`(Windowsのmkv用の部品がfpsを本来の半分で返すため。§4.13の拡張注記)で、これは正常系なのでログにも出さない(2026-10-14改訂。当初は「mkv/webmはMedia Foundationが開けない」と書いていた)。UIスレッド上(`call_edit_section_param`のコールバック内)で呼ぶ前提もv11と同じである。
  - **読むのは動画のときだけ**である。`ProbeMediaInfoEditProc`は、`get_media_info`が成功し、かつ`MEDIA_INFO`の`video_track_num`(動画トラックの数)が1以上で`total_time`(長さ。静止画は0)が0より大きいときだけ`ProbeMediaFps`を呼ぶ。画像・音声のファイルではMedia Foundationを開かず、`fps`は`0`のまま返る。
  - **既存の3項目は1つも変えていない**。新規メソッド・新規エラーコードは無く、追加は1項目だけである(前例はv10の`trimmed`・v11の`mediaFps`・v14の`usedFallback`)。動画を渡したときだけMedia Foundationでコンテナの先頭を読む分、応答がわずかに遅くなりうる(デコーダは作らず、ファイルの長さに比例しない)。
  - `types.ts`側で`fps`を任意フィールド(`?`)にするのは、旧nativeビルドとの互換のためだけである(v11の`mediaFps`と同じ理由)。現行のnativeは常に返す。

### 4.23 `timeline.trackObject` / `timeline.cancelTracking` / `timeline.trackProgress`(contract v12)

タイムラインに置いた**部分フィルタ**(画面の一部だけに効果を掛けるAviUtl2のフィルタオブジェクト)の枠を、バックエンドの追跡AIに追わせて、結果を**中間点**(値の時間変化を指定する点)として書き戻す。**機能全体の正本はバックエンド[`OBJECT_TRACKING_DESIGN.md`](../../../Docs/OBJECT_TRACKING_DESIGN.md)で、プラグイン側の処理手順・後処理・エイリアスの書き換え範囲は同書§5が正本**である。本節はブリッジ契約として交わす形だけを書く。

**責務の位置**: 推論はバックエンド、座標の換算とエイリアスの組み立てと後処理はネイティブ、設定の保持と表示は操作パネル。**操作パネルは座標を計算せず、エイリアスの文字列も組み立てない**ので、この3つの形さえ固定すれば設定項目が増えても契約は動かない。

#### `timeline.trackObject`(非同期)

- params(**全項目必須**。1つでも欠けるか型が違えば`BAD_REQUEST`):

  | 項目 | 型 | 意味 |
  | --- | --- | --- |
  | `layer` | `number` | 対象の部分フィルタが載っているレイヤー。 |
  | `frame` | `number` | 追尾の起点。**必ず選択スナップショットの`frameStart`(対象オブジェクトの開始フレーム)を渡すこと**——再生カーソルの位置ではない。AviUtl2の検索関数が「そのフレーム以降で最初に見つかったもの」を返す仕様なので、ここが対象自身の開始フレームであることが「最初に見つかるのは対象自身」の前提になる。 |
  | `searchFactor` | `number` | 探索範囲の広さ。受け付ける範囲は操作パネルのスライダーと同じ2.0〜6.0(サーバー側の外枠8.0とは別で、狭いほうがここ)。 |
  | `smoothing` | `number` | 動きの滑らかさ。0〜1。 |
  | `followSize` | `boolean` | 枠の大きさも追従させるか。 |
  | `lostScoreThreshold` | `number` | 見失いのしきい値。0〜1。 |
  | `lostBehavior` | `string` | **`"hold"`(直前の位置で止める)か`"continue"`(そのまま追い続ける)の2値のみ**。他の文字列は`BAD_REQUEST`。 |
  | `keyframeStride` | `number` | 中間点を打つ間隔(1以上)。先頭と末尾の中間点はこの値にかかわらず必ず残る。 |

- result: `{ ok: boolean, frames: number, keyframes: number, lostRanges: Array<{start, end}>, elapsedMs: number, cancelled: boolean }`
  - **`keyframes`は打った中間点の「件数」**であって、中間点そのものの配列ではない(値はエイリアスへ書き戻され、操作パネルは件数しか使わない)。
  - **`lostRanges`は絶対フレーム番号である。** ネイティブ内部の後処理はオブジェクト相対の位置で動くが、応答に載せる直前に対象の開始フレームを足して**AviUtl2のフレーム番号**へ直す。進捗イベントの`frame`と同じ規約で、どちらも利用者が画面で見る番号と突き合わせられる。
  - `cancelled`が真なら途中打ち切りだが、**そこまでの中間点は書き戻し済み**である。
- **二重起動は`TRACK_BUSY`で断る。** 追尾中にもう一度呼ばれた場合で、解除は処理の出口で自動的に行われる。
- エラー: `TRACK_BUSY` / `TRACK_SEED_INVALID` / `TRACK_WRITEBACK_FAILED` / `TRACK_FAILED`、および`BAD_REQUEST`(§5)。**バックエンド由来の`TRACK_UNAVAILABLE`／`TRACK_SESSION_NOT_FOUND`／`TRACK_FRAME_INVALID`は、包み直さずそのままの符号で届く**(REST側の定義は[`API_REFERENCE.md`](API_REFERENCE.md) §2・§3.20〜§3.22)。

#### `timeline.cancelTracking`(同期)

- params: `{}` / result: 中止の合図を立てるだけ。
- **合図を立てて即座に返る。** 追尾のループが1フレームごとに先頭で協調的に確認するので、実際に止まるのは次のフレームの境目である。

#### `timeline.trackProgress`(イベント、ネイティブ→WebUI)

```json
{ "event": "timeline.trackProgress", "data": { "frame": 0, "index": 1, "total": 240, "score": 0.0, "lost": false } }
```

- `frame`は**絶対フレーム番号**(AviUtl2のもの)、`index`は**1始まり**の通し番号、`total`は総フレーム数、`score`は追跡AIが返した生のスコア、`lost`は後処理のしきい値判定の結果。
- **間引きの規則**: 直前に送ってから**200ミリ秒以上**が経ったときだけ送る。**ただし最初のフレームと最後のフレームは必ず送る**(でなければ0%のまま始まり、100%に届かないまま終わったように見える)。
- **1秒あたりのフレーム数はここに入れない。** 操作パネルがイベントの到着時刻から自分で計算する。
- イベント機構そのものは§1.4のとおりで、ワーカースレッドからの投稿はUIスレッドへマーシャリングされる(§2)。

### 4.24 `timeline.renderMaskVideo` / `timeline.maskProgress`(contract v13)

Inpainting(マスクによる部分再生成。部分フィルタの枠の内側だけを描き替える機能)のためのマスク動画を、**AviUtl2本体に描かせる**。部分フィルタの位置・大きさ・角の丸め・ぼかし・マスクの種類・回転・中間点による動きをネイティブ側で再現計算する代わりに、黒背景の上に「枠の内側を白くする効果」を1つだけ足した部分フィルタの複製を重ねて実際に合成描画させ、その結果をそのままmp4へ書き出す。**機能全体の正本はバックエンド[`INPAINTING_DESIGN.md`](../../../Docs/INPAINTING_DESIGN.md)で、一時オブジェクトの作り方・ソロ表示・後片付けの手順は同書§5が正本**である。本節はブリッジ契約として交わす形だけを書く。

**責務の位置**: マスクの意味づけ・アップロード・生成要求の組み立ては操作パネル、マスクの画素そのものを作るのはプラグイン。**操作パネルはマスクの画素に一切触れない**——プラグインが渡すのは書き出し済みのmp4のパスだけである。

#### `timeline.renderMaskVideo`(非同期)

- params(**全項目必須**。1つでも欠けるか型が違えば`BAD_REQUEST`。すべてAviUtl2の絶対フレーム番号で、両端を含む閉区間):

  | 項目 | 型 | 意味 |
  | --- | --- | --- |
  | `layer` | `number` | マスクの種にする部分フィルタが載っているレイヤー(0以上)。 |
  | `frameStart` | `number` | 部分フィルタの開始フレーム(0以上)。 |
  | `frameEnd` | `number` | 部分フィルタの終了フレーム(包含、`frameStart`以上)。 |
  | `windowStart` | `number` | 描画する窓の開始フレーム(0以上)。 |
  | `windowEnd` | `number` | 描画する窓の終了フレーム(包含、`windowStart`以上)。 |

  - **窓は部分フィルタの範囲を包含している必要はなく、重なってさえいればよい**(オーナー裁定D3。窓が部分フィルタより短くても長くても受け付ける——設計の正本は[`INPAINTING_DESIGN.md`](../../../Docs/INPAINTING_DESIGN.md) §4)。2つの区間が一切重ならないときは`BAD_REQUEST`。
  - **窓の長さの上限は4096フレーム**(`kMaskMaxWindowFrames`)。単発生成のAPI上限(481フレーム)より大幅に大きい値で、バグでしかありえない要求だけを止める安全弁である。長さの計算はint型のオーバーフローを避けるため64bit演算で行う。

- result: `{ filePath: string, width: number, height: number, frameCount: number }`。`width`/`height`は**プロジェクトの解像度**(マスクはシーンの合成結果そのものの描画のため)、`frameCount`は実際に書き出した枚数(＝窓の長さ)。`filePath`はそのまま`backend.uploadFile`へ渡せるローカルパスで、**操作パネルはこのファイルを開かず、画面にも出さない**(オーナー裁定。マスクは部分フィルタの枠そのものであり、プレビューに既に映っているため——[`INPAINTING_DESIGN.md`](../../../Docs/INPAINTING_DESIGN.md) §13)。
- 内部の処理(要約。手順の正本は[`INPAINTING_DESIGN.md`](../../../Docs/INPAINTING_DESIGN.md) §5): `layer_max+1`に黒背景のPNG、`layer_max+2`に部分フィルタの複製(最初の効果ブロックだけを残し、末尾に白化効果を1つ足したもの)を、**1回の編集区間の中で**作成する。作成後に両方の実際の位置・尺を読み直して検証し、片方でも要求どおりでなければ同じ編集区間の中で後始末して`MASK_FAILED`にする。この2つ**以外**のレイヤーをすべて一時的に無効化(ソロ表示)してから窓の各フレームを合成描画し、mp4へ書き出す。**削除とソロ解除は、削除を先に行う**。
- **受け入れる代償**: 「元に戻す」の履歴が、一時オブジェクトの作成と削除でそれぞれ1件ずつ、**合計2件増える**(利用者のオブジェクトは壊れない)。**AviUtl2の終了処理中だけは後片付けを諦め**、一時オブジェクトがタイムラインに残ることがある(追尾の`g_shutting_down`と同じ判断——UIスレッドを待つ`Bridge::Shutdown`と、そのUIスレッドを必要とする後片付けが、そのままでは互いを待ち合ってしまうため)。
- **マスクmp4は誰も消さない**——切り抜き(cutouts)と同じ扱いである。置き場所は§7を参照。
- エラー: `BAD_REQUEST` / `NO_EDIT_HANDLE` / `MASK_BUSY` / `MASK_SEED_INVALID` / `MASK_FAILED`(§5)。
- **単一のタイムラインジョブ枠を物体追尾(§4.23)と共有する**。v12で新設したこの枠は、v13でマスク描画にも広がった——追尾中に呼ぶと`MASK_BUSY`、逆にマスク描画中に`timeline.trackObject`を呼ぶと`TRACK_BUSY`で断られる。**エラーの符号は呼び出し側で決まる**(枠を握っているのがどちらであっても、`trackObject`は常に`TRACK_BUSY`、`renderMaskVideo`は常に`MASK_BUSY`を返す)。メッセージはどちらも固定文字列。
- **このバージョンには停止用のRPCが無い**。マスクは窓の全フレームが揃って初めて使えるため、途中で止めることは常に「失敗として捨てる」ことと同義であり、追尾の`timeline.cancelTracking`(そこまでの結果を書き戻す)とは性格が異なる(設計の理由は[`INPAINTING_DESIGN.md`](../../../Docs/INPAINTING_DESIGN.md) §18)。**マスク描画がジョブ枠を握っているあいだに`timeline.cancelTracking`を呼んでも**、握っているのが追尾でなければ何もせず`{cancelled:false}`を返す(§4.23の記述のとおり、これは失敗ではない)。

#### `timeline.maskProgress`(イベント、ネイティブ→WebUI)

```json
{ "event": "timeline.maskProgress", "data": { "frame": 0, "index": 1, "total": 240 } }
```

- `frame`は**絶対フレーム番号**(AviUtl2のもの)、`index`は**1始まり**の通し番号、`total`は窓の総フレーム数。
- **間引きの規則は`timeline.trackProgress`(§4.23)と同じ**: 直前に送ってから200ミリ秒以上が経ったときだけ送るが、**最初のフレームと最後のフレームは必ず送る**。
- **`score`/`lost`に相当するフィールドは無い**——マスク描画はフレームごとに描けるか描けないかのどちらかで、追尾のような評価値を持たない。
- **1秒あたりのフレーム数はここに入れない**。操作パネルがイベントの到着時刻から自分で計算する(`timeline.trackProgress`と同じ規約)。

### 4.25 v5・v8のタイムラインRPC群(2026-09-17収録)

これらはv5(2026-07-07)・v8(2026-07-19〜20)で実装済みだったが、本書に引数・応答が無かったものである。契約は当時から不変で、本節は実装(`webui/src/bridge/types.ts`／`native/src/bridge_core.cpp`／`native/src/bridge.cpp`)から起こした記録である。**ワイヤ形式もメソッドもエラーコードも、本節の収録にあたって1つも変えていない。**

共通の性質を先に書く。**`timeline.cutoutRange`と`timeline.extractAudio`だけが非同期**(`bridge.cpp`がHTTPワーカースレッドへ投入し、完了時に`ResponsePoster`で応答する。§2)で、残る7メソッドは`bridge_core.cpp`の`HandleRequestJson`で完結する同期メソッドである。ただし同期の7つも、タイムラインを実際にいじる部分は`bridge.cpp`が束ねたプロバイダ経由で**UIスレッド上の`call_edit_section_param`**として走る(`timeline.insertMedia`と同じ方式。§4.7)。仮オブジェクト系の機能そのもの(4段階の表示テキスト・予約席・孤児の扱い)の正本は[`RIGHTCLICK_REDESIGN_SPEC.md`](RIGHTCLICK_REDESIGN_SPEC.md)(以下、SPEC) §5であり、本節はブリッジ契約として交わす形だけを書く。

#### 4.25.1 `timeline.cutoutRange`(contract v5、非同期)

タイムラインの指定範囲をレンダリングしてmp4へ書き出し、そのまま`backend.uploadFile`へ渡せるローカルパスを返す。

- params(**全項目必須**。1つでも欠けるか型が違えば`BAD_REQUEST`。検証は`bridge_core.cpp`の`ParseRangeCommon`＋`ParseCutoutRange`):

  | 項目 | 型 | 必須/任意 | 意味 |
  | --- | --- | --- | --- |
  | `layer` | `number`(整数) | 必須 | 整数であることを要求するが、**書き出しワーカーはこの値を使わない**。映像は常にシーン全体が描画され、範囲は`frameStart`/`frameCount`で決まる。`audioMode`/`soloKeepLayers`による絞り込みは音声にだけ効く(本節末尾の備考を参照)。 |
  | `frameStart` | `number`(整数) | 必須 | 書き出す先頭フレーム(AviUtl2の絶対フレーム番号)。 |
  | `frameCount` | `number`(整数) | 必須 | 書き出す枚数。**1以上**でなければ`BAD_REQUEST`。 |
  | `withAudio` | `boolean` | 必須 | 音声を多重化するかどうか。 |
  | `audioMode` | `"mix"` \| `"solo"` | 必須 | `"mix"`は音声全体のミックス、`"solo"`は`soloKeepLayers`のレイヤーだけを残す。どちらでもない文字列は`BAD_REQUEST`。 |
  | `soloKeepLayers` | `number[]` | 必須 | `"solo"`のときに残すレイヤー。**配列そのものは`"mix"`でも必須**(空配列でよい)。要素が整数でなければ`BAD_REQUEST`。 |

- result:

  | 項目 | 型 | 意味 |
  | --- | --- | --- |
  | `filePath` | `string` | 書き出したmp4のローカルパス(置き場所は§7)。 |
  | `width` / `height` | `number` | **シーンの解像度**(`EDIT_INFO`の`width`/`height`)。要求した範囲によらない。 |
  | `frameCount` | `number` | 要求された枚数をそのまま返す。 |
  | `hasAudio` | `boolean` | 実際に音声トラックを載せたか。`withAudio`が真で、かつホストの`rendering_scene_audio`が使えるときだけ真。 |

- エラー: `BAD_REQUEST` / `BACKEND_UNREACHABLE` / `NO_EDIT_HANDLE` / `CUTOUT_FAILED`(§5)。
  - **`BACKEND_UNREACHABLE`は通信の失敗ではない**——このメソッドはバックエンドへ一切つながないが、HTTPワーカープールが初期化されていないときの入口ガードがこの符号を使う(`bridge.cpp`。非同期メソッド共通の書き方)。
  - `NO_EDIT_HANDLE`: 編集ハンドル・`rendering_scene_video`・`get_edit_info`のいずれかが無い。
  - `CUTOUT_FAILED`: シーンの解像度が0以下、mp4の初期化の失敗、1フレームの描画の失敗、フレーム書き込みの失敗、ファイナライズの失敗。
- 保存先は§7。
- 待機上限: §6の`timeline.cutoutRange`／`timeline.extractAudio`の行を参照。
- **配線状況: 本番未配線(死蔵)。** `webui/src/timeline/cutoutAndUpload.ts`は削除されたので、いまWebUIにこのメソッドを呼ぶ箇所は無い。配線するかどうかの判断の入口はバックエンド台帳[`PENDING_TASKS.md`](../../../Docs/PENDING_TASKS.md) §3-34である。
- 備考: 音声のソロ化が適用されるのは`withAudio`が真で`audioMode`が`"solo"`のときだけで、レイヤーの一時的な無効化は書き出しの出口で必ず元へ戻る。

#### 4.25.2 `timeline.extractAudio`(contract v5、非同期)

指定範囲の**音声だけ**をwavへ書き出す(映像は作らない)。音声を条件にした生成で使う。

- params(**全項目必須**): `layer` / `frameStart` / `frameCount` / `audioMode` / `soloKeepLayers`。意味と検証は§4.25.1と同じ(共通の`ParseRangeCommon`)で、**`withAudio`は無い**。`layer`をワーカーが使わない点も同じである。
- result:

  | 項目 | 型 | 意味 |
  | --- | --- | --- |
  | `filePath` | `string` | 書き出したwavのローカルパス(置き場所は§7)。 |
  | `durationSec` | `number` | 書き出したサンプル数÷サンプリング周波数。 |
  | `sampleRate` | `number` | `EDIT_INFO.sample_rate`。0以下のときは48,000へ落とす。 |
  | `hasAudioStream` | `boolean` | **成功応答では常に`true`**。無音は成功にならず`EXTRACT_FAILED`になるためである。 |

- エラー: `BAD_REQUEST` / `BACKEND_UNREACHABLE`(§4.25.1と同じ入口ガード) / `NO_EDIT_HANDLE`(編集ハンドル・`rendering_scene_audio`・`get_edit_info`のいずれかが無い) / `EXTRACT_FAILED`(§5)。
  - `EXTRACT_FAILED`の内訳: ワーカー側で`rendering_scene_audio`が使えない、1フレームの音声描画の失敗、**範囲が無音**(サンプルが無い、または振幅の最大が閾値未満)、wavの書き込みの失敗。
- 保存先は§7(16bit PCM・2チャンネル)、待機上限は§6(`timeline.cutoutRange`／`timeline.extractAudio`の行)。
- **配線状況: 本番配線済み。** `webui/src/timeline/extractObjectAudio.ts`(ソロ指定・直列化)を通して、`SingleScreen`(#7)・`AppShell`(H3 #7)・`ChainedScreen`(#18)が呼ぶ。**`timeline.cutoutRange`との配線の非対称は意図的なもの**で、SingleScreen側のコメントに理由が残っている。

#### 4.25.3 `timeline.insertProvisional`(contract v5、v8で契約変更、同期)

まだ終わっていない生成ジョブが後で占める場所を、テキストの仮オブジェクトで予約する(SPEC §5-1)。

- params(検証は`bridge_core.cpp`の`ParseInsertProvisional`＋`ParsePlacementFields`):

  | 項目 | 型 | 必須/任意 | 意味 |
  | --- | --- | --- | --- |
  | `jobId` | `string` | 必須 | 空文字は`BAD_REQUEST`。仮オブジェクトへ埋め込まれ、後の逆引きの鍵になる。 |
  | `displayText` | `string` | 必須 | 文字列であることだけを見るので、**空文字は正しい入力**である(段階1の予約挿入は実際に空文字を送る)。 |
  | `textPrefix` | `string` | 任意 | 表示テキストの接頭辞(SPEC §5-5)。省略・`null`はネイティブ既定の接頭辞。文字列以外は`BAD_REQUEST`。 |
  | `numFrames` | `number`(整数) | 必須 | 生成フレーム数。**1以上**でなければ`BAD_REQUEST`。 |
  | `genFps` | `number` | 必須 | 生成フレームレート。整数でなくてよいが**0以下は`BAD_REQUEST`**。 |
  | `placement` | `"A"` \| `"B"` \| `"C"` | 必須 | 配置系統(SPEC §5-9)。省略も他の文字列も`BAD_REQUEST`。 |
  | `materialLayer` | `number`(整数) | 任意(`"A"`で必要) | 選択素材のレイヤー。 |
  | `materialFrameStart` | `number`(整数) | 任意(`"B"`で必要) | 選択素材の開始フレーム。 |
  | `materialFrameEnd` | `number`(整数) | 任意(`"A"`で必要) | 選択素材の終了フレーム(**包含**＝最後に占めるフレーム)。ネイティブは`+1`して次の空きフレームにする。 |
  | `cursorLayer` | `number`(整数) | 任意(`"C"`で必要) | 右クリック位置のレイヤー。 |
  | `cursorFrame` | `number`(整数) | 任意(`"C"`で必要) | 右クリック位置のフレーム。 |

  後半5つは**パースの段階では任意**(あれば整数であることだけを見る)で、`placement`に応じて位置を決める段階で必要になる。`"A"`は`materialLayer`＋`materialFrameEnd`、`"B"`は`materialFrameStart`(と`EDIT_INFO.layer_max`)、`"C"`は`cursorLayer`＋`cursorFrame`を使い、いずれも**0以上**でなければならない。足りなければ`BAD_REQUEST`。

- result:

  | 項目 | 型 | 意味 |
  | --- | --- | --- |
  | `inserted` | `boolean` | 成功応答では常に`true`。 |
  | `layer` / `frame` | `number` | 仮オブジェクトが実際に置かれた位置。 |
  | `objectName` | `string` | ネイティブが付けたオブジェクト名(`NzVideomni#<jobId>`形式)。孤児検出の名前フォールバックに使う(SPEC §5-7)。 |
  | `placedLayer` / `placedFrame` | `number` | 置かれた位置(`layer`/`frame`と同じ値)。 |
  | `usedFallback` | `boolean` | 要求した席が埋まっていて`layer_max+1`へ退避したとき真(SPEC §5-4)。 |

  **`types.ts`は後ろ3つを任意宣言しているが、ネイティブは常に載せる**(型のほうが実装より狭い向きの差で、契約上の不整合ではない。§9)。

- エラー: `BAD_REQUEST` / `PROVISIONAL_FAILED`(§5)。
  - **編集ハンドルが使えないときも`NO_EDIT_HANDLE`ではなく`BAD_REQUEST`を返す。** 長さの換算も位置の解決もどちらも`EDIT_INFO`を要るため、入口で「使える編集ハンドルと0でないrate/scaleが要る」という`BAD_REQUEST`にまとめてある(実装から採った事実。他のタイムライン系メソッドとは違う扱いなので注意)。長さが0以下へ丸まった場合と、配置の解決に失敗した場合も`BAD_REQUEST`である。
  - `PROVISIONAL_FAILED`: 仮オブジェクトの作成そのものの失敗。
- 長さの決め方は§4.14.1の要点のとおり——webuiは換算せず、ネイティブが`ProjectFramesForPixels(numFrames, genFps, projectFps)`でプロジェクトfps基準へ直す(`projectFps`は`EDIT_INFO`の`rate`/`scale`から)。
- **配線状況: 本番配線済み**(`webui/src/timeline/provisionalReservation.ts`)。

#### 4.25.4 `timeline.resolveProvisional`(contract v5、同期)

仮オブジェクトを、完成した動画で置き換える。仮オブジェクトが見つからなければ、予約してあった位置へ動画を挿入する。

- params(**全項目必須**):

  | 項目 | 型 | 必須/任意 | 意味 |
  | --- | --- | --- | --- |
  | `jobId` | `string` | 必須 | 空文字は`BAD_REQUEST`。 |
  | `videoFilePath` | `string` | 必須 | 完成した動画のローカルパス。空文字は`BAD_REQUEST`。 |
  | `reservedLayer` | `number`(整数) | 必須 | 予約したレイヤー。仮オブジェクトが`[#id]`マーカーを失っていたときの位置フォールバックにも使う。 |
  | `reservedFrame` | `number`(整数) | 必須 | 予約した開始フレーム(同上)。 |
  | `lengthFrames` | `number`(整数) | 必須 | 置き換え後の尺(**プロジェクトfps基準のフレーム数**)。1以上でなければ`BAD_REQUEST`。 |

  **`lengthFrames`はlegacyである。** 予約系のほかの2メソッド(`timeline.insertProvisional`＝§4.25.3、`timeline.updateProvisionalReservation`＝§4.25.8)は`numFrames`＋`genFps`へ移り、換算をネイティブが引き受ける形になったが、**このRPCだけは旧来の「換算済みのフレーム数」を受け取り続けている**(`types.ts`では隣の`timeline.updateProvisionalReservation`のJSDocがこれを"legacy"と呼ぶ。`resolveProvisional`自身の宣言には注記が無い)。契約上の非対称で、換算の責任は呼び出し側に残る。

- result: `{ mode: "replaced" | "insertedReserved", layer: number, frame: number }`。`"replaced"`は仮オブジェクトがまだあってその場で入れ替えたとき、`"insertedReserved"`は仮オブジェクトが消えていた(利用者が消した等)ため予約位置へ挿入したとき。`layer`/`frame`は実際に置かれた位置。
- エラー: `BAD_REQUEST` / `PROVISIONAL_FAILED` / `FILE_NOT_FOUND` / `NO_EDIT_HANDLE`(§5)。
  - `PROVISIONAL_FAILED`: 置き換えの失敗、および`"insertedReserved"`側の挿入が「ファイルが無い」「編集ハンドルが無い」**以外**の理由で失敗したとき。
  - `FILE_NOT_FOUND` / `NO_EDIT_HANDLE`: `"insertedReserved"`側の挿入経路が返す。この2つは`timeline.insertMedia`(§4.7)の失敗種別をそのまま外へ出したものである。
- **配線状況: webuiに本番の呼び出し元は無い。** `webui/src/bridge/mockBridge.ts`が模擬の応答を持つだけで、完成動画の差し替えは今日ではv8の`timeline.insertMediaForJob`(§4.25.7)が担っている。ネイティブ実装は現役のまま残っている。
- **`"insertedReserved"`側の挿入も`timeline.insertMedia`と同じ提供側を通るので、予約位置で重なれば`layer_max+1`へ退避する(contract v14)。ただし応答は変えておらず、退避したことは応答に出ない**(返る`layer`は退避先)。

#### 4.25.5 `timeline.updateProvisionalText`(contract v5、同期)

まだ生成中の仮オブジェクトの表示テキストを書き換える(進捗の%、失敗時のメッセージ)。

- params(**全項目必須**):

  | 項目 | 型 | 必須/任意 | 意味 |
  | --- | --- | --- | --- |
  | `jobId` | `string` | 必須 | 空文字は`BAD_REQUEST`。 |
  | `layer` | `number`(整数) | 必須 | 予約位置のレイヤー。 |
  | `frame` | `number`(整数) | 必須 | 予約位置の開始フレーム。 |
  | `text` | `string` | 必須 | 新しい本文。文字列であればよく、空文字も通る。 |

  `layer`/`frame`は**位置フォールバックを兼ねる**——利用者が本文を編集して`[#id]`マーカーを壊した場合、この位置で仮オブジェクトを突き止める。

- result: `{ updated: boolean }`。仮オブジェクトが見つからず何もしなかったときは`false`。
- エラー: **`BAD_REQUEST`だけ**。書き換えに失敗しても`{ updated: false }`の**成功応答**になる。**`PROVISIONAL_FAILED`は返さない**——`types.ts`のJSDocはこのメソッドを`PROVISIONAL_FAILED`の発生元に挙げているが、実装に発生箇所が無い(§9)。
- **配線状況: 本番配線済み**(`webui/src/timeline/provisionalReservation.ts`)。

#### 4.25.6 `timeline.scanProvisionals`(contract v5、同期)

タイムラインに残っている仮オブジェクトを列挙する。セッションをまたいで取り残された孤児の掃除に使う(SPEC §5-7)。

- params: **無し**(`{}`)。ネイティブは`params`を一切読まない。
- result: `{ orphans: Array<{ jobId: string, layer: number, frame: number }> }`。
- エラー: **無し**。このメソッドには失敗する経路が実装に1つも無い(パースも外部呼び出しの失敗判定も持たない)。走査そのものができなければ空配列が返る。
- **返るのは孤児の「候補」である。** ネイティブは**空の稼働中ジョブ集合**で孤児判定を行うので、NzVideomniの仮オブジェクトが全件返る。まだ台帳が把握しているジョブの分を落とすのは**WebUIの責任**である——契約に稼働中ジョブを渡す引数を置かなかったことの帰結で、実装コメントに設計判断として明記されている。NzVideomni以外のオブジェクトは常に無視される。
- **配線状況: 本番配線済み**(`webui/src/timeline/provisionalReservation.ts`)。`webui/src/shell/AppShell.tsx`がイベント`timeline.projectLoaded`(§4.25.10)を購読して呼ぶ。

#### 4.25.7 `timeline.insertMediaForJob`(contract v8、同期)

完成した動画を、そのジョブの仮オブジェクトの位置へ**置換挿入**する(🎞挿入の位置連動。SPEC §5-10)。

- params(**全項目必須**): `jobId`(`string`、空文字は`BAD_REQUEST`) / `filePath`(`string`、空文字は`BAD_REQUEST`)。**位置は引数に取らない**——仮オブジェクトの位置が答えだからである。
- result:

  | 項目 | 型 | 意味 |
  | --- | --- | --- |
  | `ok` | `boolean` | 成功応答では常に`true`。 |
  | `mode` | `"replaced"` \| `"inserted"` | 仮オブジェクトが見つかってその場を置き換えたか、見つからず`timeline.insertMedia`と同じ挙動で挿入したか。 |
  | `layer` / `frame` | `number` | 動画が実際に置かれた位置。 |
  | `usedFallback` | `boolean` | 置換・挿入のどちらでも、生成が`nullptr`を返して`layer_max+1`へ退避したとき真。挿入経路の退避は`timeline.insertMedia`(§4.7)の退避そのもので、contract v14から(それまでは挿入経路では常に偽だった)。 |

- エラー: `BAD_REQUEST` / `INSERT_FAILED` / `FILE_NOT_FOUND` / `NO_EDIT_HANDLE`(§5)。
  - `INSERT_FAILED`: 置換経路の生成失敗と、挿入経路の生成失敗の両方。
  - `FILE_NOT_FOUND` / `NO_EDIT_HANDLE`: 挿入経路が返す(`timeline.insertMedia`の失敗種別そのまま)。
- 備考: 仮オブジェクトの照合は**ジョブIDの完全一致のみ**で、位置フォールバックは使わない(このジョブの印を持たないオブジェクトを絶対に触らないため)。見つからなければ`timeline.insertMedia`とまったく同じ挙動——現在の選択レイヤー・カーソル位置・素材の実尺、重なったときの`layer_max+1`への退避も含む——へ落ちる。生成プリミティブは`timeline.insertMedia`と共通の`CreateMediaObject`で、§4.7の実装欄が正本である。
- **配線状況: 本番配線済み**(`webui/src/jobs/downloadAndInsert.ts`)。

#### 4.25.8 `timeline.updateProvisionalReservation`(contract v8、同期)

予約の付け替え——古い仮オブジェクトの削除と新しい仮オブジェクトの作成——を1編集区間(アンドゥ1件)で行う(SPEC §5-3)。

- params:

  | 項目 | 型 | 必須/任意 | 意味 |
  | --- | --- | --- | --- |
  | `oldJobId` | `string` | **任意**(下記) | 削除する仮オブジェクトのジョブID。空文字は「探さずに作成だけ」。 |
  | `newJobId` | `string` | 必須 | 新しく作る仮オブジェクトのジョブID。空文字は`BAD_REQUEST`。 |
  | `displayText` | `string` | 必須 | §4.25.3と同じ(空文字可)。 |
  | `textPrefix` | `string` | 任意 | §4.25.3と同じ。 |
  | `numFrames` | `number`(整数) | 必須 | 1以上。 |
  | `genFps` | `number` | 必須 | 0以下は`BAD_REQUEST`。 |
  | `placement` | `"A"` \| `"B"` \| `"C"` | 必須 | §4.25.3と同じ。 |
  | `materialLayer` / `materialFrameStart` / `materialFrameEnd` / `cursorLayer` / `cursorFrame` | `number`(整数) | 任意(`placement`に応じて必要) | §4.25.3と同じ。 |

  **`oldJobId`は実装では任意である**(省略・`null`は空文字と同じ＝削除を探さない)。`types.ts`は必須と宣言しており、**型のほうが実装より狭い**(§9)。

- result: `{ ok: boolean, deletedOld: boolean, placedLayer: number, placedFrame: number, usedFallback: boolean }`。`ok`は成功応答では常に`true`、`deletedOld`は古い仮オブジェクトが実際に見つかって消えたか、`usedFallback`は席の衝突で`layer_max+1`へ退避したとき真。
- エラー: `BAD_REQUEST` / `PROVISIONAL_FAILED`(§5)。**編集ハンドルが使えないときに`BAD_REQUEST`を返す点も§4.25.3と同じ**である。
- 備考: このRPCは`lengthFrames`を持たず、長さは常に`numFrames`＋`genFps`から解決する(§4.25.4の非対称の相手側)。
- **配線状況: 本番配線済み**(`webui/src/timeline/provisionalReservation.ts`)。

#### 4.25.9 `timeline.deleteProvisionalByJob`(contract v8、同期)

ジョブIDで仮オブジェクトを逆引きして削除する。webuiが呼ぶのは、結合した動画の後片付け(`JobCard`)と、送信失敗時の予約のロールバック(`provisionalReservation`)の2箇所。通常の🎞は`insertMediaForJob`に一本化済みで、かつてのロールバック用フラグ`REPLACE_INSERT_ENABLED`はwebuiから撤去済み。

- params: `{ jobId: string }`(必須。空文字は`BAD_REQUEST`)。
- result: `{ ok: boolean, deleted: boolean }`。`ok`は常に`true`で、`deleted`が実際に消したかどうかを表す。
- エラー: **`BAD_REQUEST`だけ**。**見つからないのは失敗ではない**(冪等。`deleted: false`の成功応答)。
- 備考: 照合は**ジョブIDの完全一致のみ**・**最初の1件だけ**。同じIDの重複があっても2件目以降は無害なテキストとして残す。
- **配線状況: 本番配線済み**(`webui/src/jobs/JobCard.tsx`・`webui/src/timeline/provisionalReservation.ts`)。

#### 4.25.10 `timeline.projectLoaded`(イベント、ネイティブ→WebUI、contract v5)

```json
{ "event": "timeline.projectLoaded", "data": {} }
```

- 送出はブリッジではなく**プラグイン本体**(`native/src/plugin.cpp`の`OnProjectLoad`)である。ホストの`register_project_load_handler`へ登録したコールバックの中から、上のJSON文字列を**そのまま**ページへ投稿する(例外はここで握り潰し、ホストへ投げ返さない)。
- **payloadは意図的に空の`{}`**。ホストから渡される`PROJECT_FILE`の中身は一切載せない——このイベントは引き金でしかなく、WebUIは受け取ったら自分で`timeline.scanProvisionals`(§4.25.6)を呼んで孤児を探すからである。`types.ts`の`TimelineProjectLoadedData`も`Record<string, never>`、イベント名の定数は`TIMELINE_PROJECT_LOADED_EVENT`。
- 発火は「プロジェクトを読み込んだ後」で、SDKによればプロジェクトの初期化時にも呼ばれる。ホストが`register_project_load_handler`を持たない場合は登録自体を行わず、**このイベントは一度も飛ばない**(孤児の検出は利用者の操作起点になる)。
- **配線状況: 本番配線済み**——`webui/src/shell/AppShell.tsx`が購読し、§4.25.6の`timeline.scanProvisionals`を呼ぶ。
- イベント機構そのものは§1.4のとおりである。

## 5. エラーコード一覧

`KnownBridgeErrorCode`(`types.ts`)と`bridge_core.h`冒頭コメントは、**v4.1の範囲では**完全一致(§9参照、相違なし)。v6で追加された`WRITE_LOCKED`は`fs.writeTextFileAtomic`とともに2026-07-18に撤去された(§4.17/§4.18の撤去注記参照)。v5で追加されたコード(`CUTOUT_FAILED`/`EXTRACT_FAILED`/`PROVISIONAL_FAILED`)は、**§4.25でnative側(`bridge_core.cpp`／`bridge.cpp`)との突き合わせが済んでいる(2026-09-17)**——下表の「発生メソッド」欄はその突き合わせの結果である。

| コード | 意味 | 発生メソッド |
|---|---|---|
| `BAD_REQUEST` | paramsの形式不正・バリデーション失敗 | 全メソッド共通(params検証があるもの全て。§4.25の8メソッド(`timeline.scanProvisionals`を除く)を含む)。**`timeline.insertProvisional`と`timeline.updateProvisionalReservation`は、編集ハンドルが使えない場合もこの符号を返す**(§4.25.3) |
| `UNKNOWN_METHOD` | 未知の`method` | 全メソッド共通(ディスパッチのフォールバック) |
| `NO_EDIT_HANDLE` | 編集ハンドル未取得/取得直後で使用不可 | `getEditInfo`, `timeline.insertMedia`, `timeline.captureFrame`, `timeline.getSelection`(v5), `timeline.cutoutRange`(v5・§4.25.1), `timeline.extractAudio`(v5・§4.25.2), `timeline.resolveProvisional`(v5・§4.25.4), `timeline.insertMediaForJob`(v8・§4.25.7), `timeline.trackObject`(v12・§4.23), `timeline.renderMaskVideo`(v13・§4.24) |
| `BACKEND_UNREACHABLE` | 接続不可・切断等のトランスポート失敗(HTTPステータスを伴う応答はここに含まれない)。**通信をしないメソッドがHTTPワーカープール未初期化の入口ガードとしてこの符号を使うこともある**(§4.25.1) | `backend.request`, `backend.downloadVideo`, `backend.uploadFile`, `timeline.cutoutRange`(v5・入口ガードのみ), `timeline.extractAudio`(v5・入口ガードのみ), `timeline.trackObject`(v12・入口ガードのみ), `timeline.renderMaskVideo`(v13・入口ガードのみ) |
| `BACKEND_TIMEOUT` | WinHTTPタイムアウト | 同上 |
| `DOWNLOAD_FAILED` | ダウンロードHTTPステータスが200以外・`noClobber`の保存名を確保できない・保存先のファイルを開けない／書けない(Windowsのエラー番号を文に添える。2026-10-15の分類の変更は§8の注記) | `backend.downloadVideo` |
| `FILE_NOT_FOUND` | 送信前のローカルファイルの確認に失敗。`backend.uploadFile`では存在しないに加えて読み取りで開けない／大きさが取れない／読めないも含む(§4.5)。ほかのメソッドは存在チェックのみ | `timeline.insertMedia`, `backend.uploadFile`, `ui.makeThumbnail`, `timeline.resolveProvisional`(v5・§4.25.4), `timeline.insertMediaForJob`(v8・§4.25.7)。**後ろ2つは挿入経路が`timeline.insertMedia`の失敗種別をそのまま外へ出したものである** |
| `INSERT_FAILED` | メディアオブジェクトの生成に失敗(§3-140以降は**エイリアス経路と`create_object_from_media_file`の両方が`nullptr`**を返したとき。v14以降の`timeline.insertMedia`(と`timeline.insertMediaForJob`の挿入経路)は`layer_max+1`への再試行も失敗したとき。メッセージは経路中立な`media object creation failed …`) | `timeline.insertMedia`, `timeline.insertMediaForJob` |
| `CAPTURE_FAILED` | レンダリング/PNGエンコードの失敗(`NO_EDIT_HANDLE`除外後) | `timeline.captureFrame` |
| `CANCELLED` | ユーザーがファイル選択/フォルダ選択をキャンセル(UIではエラー非表示) | `ui.pickFile`, `ui.pickFolder`(v6・§4.15) |
| `DIALOG_FAILED` | ネイティブOpen/フォルダ選択ダイアログ自体の失敗・再入 | `ui.pickFile`, `ui.pickFolder`(v6・§4.15) |
| `THUMBNAIL_FAILED` | デコード/リサイズ/エンコード失敗 | `ui.makeThumbnail` |
| `CUTOUT_FAILED` | 範囲の書き出しの失敗——シーンの解像度が不正、mp4の初期化・1フレームの描画・フレーム書き込み・ファイナライズのいずれかの失敗(v5・§4.25.1) | `timeline.cutoutRange` |
| `EXTRACT_FAILED` | 範囲の音声の書き出しの失敗——音声レンダリングが使えない、1フレームの音声描画の失敗、**範囲が無音**、wavの書き込みの失敗(v5・§4.25.2) | `timeline.extractAudio` |
| `PROVISIONAL_FAILED` | 仮オブジェクトの作成・置き換え・付け替えの失敗(v5／v8・§4.25.3・§4.25.4・§4.25.8) | `timeline.insertProvisional`, `timeline.resolveProvisional`, `timeline.updateProvisionalReservation`(**`timeline.updateProvisionalText`は返さない**——失敗しても`{updated:false}`の成功応答になる。`types.ts`のJSDocとの相違は§9) |
| `TRACK_BUSY` | 追尾が既に1本走っている(v12・§4.23) | `timeline.trackObject` |
| `TRACK_SEED_INVALID` | 種にする部分フィルタの枠が読めない・矩形として成立しない(v12・§4.23) | `timeline.trackObject` |
| `TRACK_WRITEBACK_FAILED` | 追尾そのものは終わったが、エイリアスの書き戻しに失敗した(v12・§4.23。**元のエイリアスでの復元も失敗した場合にだけ出る**) | `timeline.trackObject` |
| `TRACK_FAILED` | 対象が見つからない・描画や通信が失敗した・バックエンドのエラーを分類できない(v12・§4.23) | `timeline.trackObject` |
| `MASK_BUSY` | 単一のタイムラインジョブ枠が塞がっている——追尾が走っているか、他のマスク描画が既に1本走っている(v13・§4.24) | `timeline.renderMaskVideo` |
| `MASK_SEED_INVALID` | 種にする部分フィルタが`layer`/`frameStart`に見つからない・部分フィルタでない(v13・§4.24) | `timeline.renderMaskVideo` |
| `MASK_FAILED` | 一時オブジェクトの作成・レイヤーの隔離・フレームの描画・mp4の書き出しのいずれかに失敗した(v13・§4.24。ネイティブは応答前に作成済みの一時オブジェクトと不完全なmp4を片付ける) | `timeline.renderMaskVideo` |
| `TIMEOUT`(ローカルのみ) | WebUI側でレスポンスを一定時間受信できなかった | 任意のメソッド(WebUI側`RequestDispatcher`が生成、ネイティブは関与しない) |
| `DISPOSED`(ローカルのみ) | ブリッジ破棄時に未解決のリクエストを一括reject | 同上 |

**上表に無いコードが`timeline.trackObject`から届くことがある。** 追尾はネイティブがバックエンドのRESTを直接叩く唯一のメソッドなので、**サーバー側のドメインエラー(`TRACK_UNAVAILABLE`／`TRACK_SESSION_NOT_FOUND`／`TRACK_FRAME_INVALID`)は包み直さず、その符号のまま応答へ載せる**(定義は[`API_REFERENCE.md`](API_REFERENCE.md) §2)。WebUI側は「知らないコードは原文のメッセージを見せる」という既存の扱いでそのまま受けられる。

## 6. タイムアウト既定値

| 項目 | 既定値 | 上書き | 出典 |
|---|---|---|---|
| WebUI `RequestDispatcher`のローカル待機上限 | **10,000ms**(`DEFAULT_TIMEOUT_MS`) | `params.timeoutMs`が数値であればそれを採用(現状`backend.request`のみ`timeoutMs`を持つ)。`ui.pickFile`/`ui.pickFolder`は下記の通り対象外 | `webui/src/bridge/types.ts`, `requestDispatcher.ts` |
| `ui.pickFile`/`ui.pickFolder`のWebUI側ローカル待機上限 | **無し**(`NO_LOCAL_TIMEOUT_METHODS`に列挙されたメソッドはタイマー自体を張らない) | ネイティブのファイルダイアログはユーザーが閉じるまで無期限に待つモーダルで「長すぎる」という概念が無いため。ユーザーが選択に10秒以上かけてもWebUI側が先にTIMEOUTで諦めることはない(ブリッジ破棄時は`DISPOSED`で解決)。同メソッドの集合には§4.23の`timeline.trackObject`と§4.24の`timeline.renderMaskVideo`も含む | `webui/src/bridge/types.ts`(`NO_LOCAL_TIMEOUT_METHODS`), `requestDispatcher.ts` |
| ネイティブ`backend.request`のWinHTTPタイムアウト | **30,000ms**(`kDefaultBackendTimeoutMs`) | `params.timeoutMs`を`[1000, 600000]`にクランプして適用 | `bridge_core.h` |
| `backend.downloadVideo`のダウンロードタイムアウト | **300,000ms**(`kDefaultDownloadTimeoutMs`) | 無し | `http_client.h` |
| `backend.uploadFile`のアップロードタイムアウト | **120,000ms**(`kUploadTimeoutMs`) | 無し | `http_client.h` |
| `timeline.captureFrame`のレンダリングコールバック待機 | **10秒**(ハードコード、`std::chrono::seconds(10)`) | 無し | `bridge.cpp::CaptureFrameWorker` |
| `POST /jobs/{id}/join`呼び出し時のWebUI側`timeoutMs`指定例 | **120,000ms**(`joinJob()`が`backend.request`へ明示的に渡す) | — | `webui/src/api/client.ts`(`bridge/types.ts`のJSDocに記載) |
| `POST /generate/chain`(連結の要求の投入)呼び出し時のWebUI側`timeoutMs`指定例 | **120,000ms**(`generateChain()`——Chained・Retake・SingleのA2Vが使う——と、バッチChained: MiniMax H3(旧称 バッチ v2v-ref-long)の実行の部品が`backend.request`へ明示的に渡す) | — | `webui/src/api/client.ts`、`webui/src/modes/batch-v2v-ref-long/runner.ts`(`bridge/types.ts`のJSDocに記載)。サーバーがジョブを作る前に入力動画のフレームを数える検査をするため、長い動画では既定の10秒を超える(理由と副作用は[`BATCH_V2V_REF_LONG.md`](BATCH_V2V_REF_LONG.md) §9・§14) |
| `ui.resolveDroppedFiles`のWebUI側ローカル待機上限(**contract v7**) | **10,000ms**(既定の`DEFAULT_TIMEOUT_MS`のまま。`NO_LOCAL_TIMEOUT_METHODS`には含めない) | 無し | `webui/src/bridge/types.ts`, `requestDispatcher.ts` |
| `fs.probeMediaInfo`のWebUI側ローカル待機上限(**contract v9**) | **10,000ms**(既定の`DEFAULT_TIMEOUT_MS`のまま。`NO_LOCAL_TIMEOUT_METHODS`には含めない) | 無し | `webui/src/bridge/types.ts`, `requestDispatcher.ts` |
| `timeline.cutoutRange`のWebUI側ローカル待機上限(**contract v5**) | **10,000ms**(既定の`DEFAULT_TIMEOUT_MS`のまま。`NO_LOCAL_TIMEOUT_METHODS`には含めない) | 無し | `webui/src/bridge/types.ts`, `requestDispatcher.ts` |
| `timeline.extractAudio`のWebUI側ローカル待機上限(**contract v5**。2026-10-31に免除) | **無し**(`NO_LOCAL_TIMEOUT_METHODS`に含める) | ネイティブ側の1フレームごと10秒の待機(`bridge.cpp`のExtractAudioWorker)。WebUI側で先に打ち切ると、ネイティブがソロのレイヤー無効化を掛けたまま描画している最中に`extractObjectAudio.ts`の直列化が解けてしまうため(2026-10-31) | `webui/src/bridge/types.ts`, `requestDispatcher.ts` |
| `timeline.trackObject`のWebUI側ローカル待機上限(**contract v12**) | **無し**(`NO_LOCAL_TIMEOUT_METHODS`に追加済み) | 数百フレームの追尾は数十秒〜数分かかるため。10,000msで諦めると、完走する追尾の前で「タイムアウト」の表示が残る | `webui/src/bridge/types.ts`(`NO_LOCAL_TIMEOUT_METHODS`), `requestDispatcher.ts` |
| `timeline.renderMaskVideo`のWebUI側ローカル待機上限(**contract v13**) | **無し**(`NO_LOCAL_TIMEOUT_METHODS`に追加済み) | 描画は往復のやり取りではなく窓自身の長さ(最大4096フレーム)に束縛されるうえ、このバージョンには止める手段が無い。10,000msの上限は誤った失敗を作るだけで何も守らない | `webui/src/bridge/types.ts`(`NO_LOCAL_TIMEOUT_METHODS`), `requestDispatcher.ts` |

**重要**: v4.1の`timeoutMs`は「ネイティブのWinHTTPタイムアウト」と「WebUI側のローカル待機上限」の**両方**に同じ値を伝播させる設計。バックエンド処理が長時間かかり得る呼び出し(例: chain join)でWebUI側が先に諦めてネイティブの応答を握りつぶさないようにするため。

## 7. ファイル保存場所一覧(`%LOCALAPPDATA%\NzVideomni\`)

| パス | 内容 | 書き込み元 |
|---|---|---|
| `logs\plugin.log` | UTF-8・タイムスタンプ付きファイルログ。AviUtl2はログをディスクに永続化しないため、自動検証が読める唯一のチャネルとして自前実装。ホストの`LOG_HANDLE`(1024文字/行制限)にも同時出力。 | `native/src/log.cpp` |
| `downloads\<jobId>.mp4` / `<jobId>_joined.mp4` / `<jobId>_rgba.mov` / `<jobId>_chroma_<color>.mp4` | `backend.downloadVideo`の保存先(後の2つはcontract v16の`kind:"rgba"`／`"chroma"`。§4.4)。`noClobber`のときは`_2`・`_3`…が付く(§4.20) | `bridge.cpp` |
| `captures\frame_<frame>_<stamp>.png` | `timeline.captureFrame`の保存先。`<stamp>` = `yyyymmdd_HHMMSS_fff_nnn`(並列キャプチャでも一意) | `bridge.cpp` |
| `cutouts\cutout_<開始>_<枚数>_<時刻印>.mp4` | `timeline.cutoutRange`(v5・§4.25.1)が書き出す範囲の切り抜き動画。`<開始>`は`frameStart`、`<枚数>`は`frameCount`、`<時刻印>`は`captures\`と同じ`yyyymmdd_HHMMSS_fff_nnn`。**誰も消さない** | `bridge.cpp`(フォルダは書き出し側の`mf_mp4_writer.cpp`が作る) |
| `audio\audio_<開始>_<枚数>_<時刻印>.wav` | `timeline.extractAudio`(v5・§4.25.2)が書き出す範囲の音声(16bit PCM・2チャンネル)。命名規則は`cutouts\`と同じ。**誰も消さない** | `bridge.cpp` |
| `masks\mask_<開始>_<枚数>_<時刻印>.mp4` | `timeline.renderMaskVideo`(v13・§4.24)が書き出すマスク動画。**誰も消さない**——切り抜き(cutouts)と同じ扱い(設計の正本は[`INPAINTING_DESIGN.md`](../../../Docs/INPAINTING_DESIGN.md) §5.5) | `bridge.cpp` |
| `masks\black_<W>x<H>.png` | マスク描画の黒背景。シーンの解像度ごとに1枚だけ書き出し、以後の`timeline.renderMaskVideo`が使い回す(既に読めるファイルがあれば書き直さない) | `bridge.cpp` |
| `settings.json` | `settings.get`/`settings.set`が読み書きする永続設定(現状`baseUrl`のみ)。ファイル欠落/JSON破損/値不正は既定値へ自己修復し、書き込みは行わない(次回`settings.set`成功まで) | `native/src/settings.cpp` |
| `webview2\` | WebView2の`UserDataFolder`(Cookie/キャッシュ等、WebView2 SDKが管理) | `native/src/webview_host.cpp` |
| `buildtools\`(開発環境のみ、配布物には含まれない) | VS2026にC++ CMakeツールが未同梱のため、ビルドスクリプトが自動取得するポータブルCMake+Ninja(per-userキャッシュ、PATH非変更) | `scripts/build.ps1` |

いずれも`AppDataDir()`(`log.h/.cpp`: `%LOCALAPPDATA%\NzVideomni`)を起点に構築される。`LOCALAPPDATA`が取得できない環境では空文字列となり、該当機能は無効化される(例: `settings_`はメモリ上のみで動作し、ファイルへは書き込まない)。

## 8. 契約バージョン変遷(参考)

|版 | マイルストーン | 追加内容 |
|---|---|---|
| v1 | M1 | `ping`, `getEditInfo` |
| v2 | M2 | `backend.request`, `backend.downloadVideo`, `backend.getBaseUrl`, `timeline.insertMedia` |
| v3 | M4 | `timeline.captureFrame`, `backend.uploadFile`, `ui.pickFile`, `ui.makeThumbnail` |
| v4 | M7a | `settings.get`, `settings.set` |
| v4.1 | M7c | `backend.request`の`timeoutMs`パラメータ |
| v5 | タイムライン生成AI機能(α版) | `timeline.getSelection`／`timeline.cutoutRange`／`timeline.extractAudio`／`timeline.insertProvisional`／`timeline.resolveProvisional`／`timeline.updateProvisionalText`／`timeline.scanProvisionals`、イベント`timeline.menuInvoked`／`timeline.projectLoaded`。**本書は`timeline.getSelection`と`timeline.menuInvoked`を§4.13/§4.14で、残り6メソッドと`timeline.projectLoaded`イベントを§4.25で収録済み(2026-09-17)**。`timeline.getSelection`の`selected[].mediaWidth`/`mediaHeight`は2026-07-08の右クリック生成配線セッションで追加。 |
| v6 | バッチA2V(CSVマニフェスト駆動の一括生成) + wav長自動調整(フロントエンド追随グループ2) | `ui.pickFolder`／`fs.listFiles`／`fs.readTextFile`／`fs.writeTextFileAtomic`／`fs.probeAudioDuration`の5メソッド新設、および`backend.downloadVideo`への`destDir`/`fileName`/`noClobber`params拡張(後方互換)。エラーコード`WRITE_LOCKED`を新設。**本書は§4.15〜§4.20で全項目を収録済み。native実装は2026-07-15(グループ2セッション)に完了(新規`native/src/wav_probe.h/.cpp`・`native/src/fs_util.h/.cpp`、doctest`test_wav_probe.cpp`/`test_fs_util.cpp`)し、実装コードとの突き合わせも完了している**。(なお`fs.readTextFile`/`fs.writeTextFileAtomic`および`WRITE_LOCKED`は2026-07-18にバッチA2VのCSV状態管理廃止に伴い撤去した——§4.17/§4.18参照。同日、`backend.downloadVideo`に`reuseIfPresent`paramが追加された——§4.20参照。現存するv6メソッドは`ui.pickFolder`/`fs.listFiles`/`fs.probeAudioDuration`の3つ。) |
| v7 | ドラッグ&ドロップ対応(第4波) | `ui.resolveDroppedFiles`メソッド新設(§4.21) — `postMessageWithAdditionalObjects`で同梱されたドロップファイルを実パスへ解決する。`params.__droppedPaths`はネイティブが常時強制上書きする予約キー(セキュリティ規律、§4.21参照)。合わせて、Chainのソース入力欄一本化セッションで先行実装済みだった`ui.pickFile`の`"imageOrVideo"` kindを§4.9へ追補。**本書は§4.9(追補分)/§4.21で全項目を収録済み。native実装(`bridge_core.h/.cpp`の`ParseResolveDroppedFiles`/`MakeResolveDroppedFilesResult`、`webview_host.cpp`の`__droppedPaths`注入)は同セッションで完了、doctest`test_bridge_core.cpp`で単体検証済み(AdditionalObjects解決自体はWebView2依存のためREALDEVICE-VERIFY対象)**。 |
| v8 | 右クリック再設計群(2026-07-19〜20) | `timeline.insertMediaForJob`／`timeline.updateProvisionalReservation`／`timeline.deleteProvisionalByJob`の新設、`timeline.insertProvisional`の契約変更(`numFrames`／`genFps`／配置系統／`textPrefix`)、`timeline.getSelection`への`textContent`／`mediaDurationSec`拡張、レイヤーメニューへの`addCurrentFrameAsKeyframe`／`currentFrameToClipChain`アクション追加。**本書は§4.14.1(当時の要点)と§4.13/§4.14の拡張注記で、3メソッドの引数・応答・エラーコードは§4.25で収録済み(2026-09-17)。UXの流れの正本は[`RIGHTCLICK_REDESIGN_SPEC.md`](RIGHTCLICK_REDESIGN_SPEC.md) §5。native・`types.ts`とも実装済み**。 |
| v9 | IC-LoRA／A2Vカードの尺表示(2026-07-20) | `fs.probeMediaInfo`メソッド新設(§4.22) — 単一のローカルメディアファイルの再生時間・解像度を`EDIT_SECTION::get_media_info`経由でベストエフォート取得する同期メソッド。IC-LoRA／A2Vカードのリデザインで添付ファイルの尺を「12.3s」表示するために追加。取得不能時は`{durationSec:0, width:0, height:0}`の成功応答へ穏当に劣化し、rejectは`filePath`不正の`BAD_REQUEST`のみ(新規エラーコードは無し)。**本書は§4.22で全項目を収録済み。native実装(`bridge_core.h/.cpp`の`ParseProbeMediaInfo`/`MakeMediaInfoResult`、`bridge.cpp`の`ProbeMediaInfoEditProc`)は完了、doctest`test_bridge_core.cpp`に6ケース追加(252→258 pass/6 skip)。`get_media_info`の実呼び出しは実機でのみ確認可能**。 |
| v10 | V2Vリボン範囲トリム(2026-07-30) | `backend.uploadFile`への任意`query`(`Record<string,string>`)加算と、応答`body`に加わる任意`trimmed`(bool)(§4.5)。タイムライン上のリボンが元動画の一部しか占めていないとき、`POST /upload/video?trim_start_sec=…&trim_duration_sec=…`でその範囲だけを切り出してアップロードするために追加。**省略時のURLはv10以前と完全に同一**(`AppendQueryToUrl`が空クエリでURLを変えないことで構造的に保証)。新規メソッド・新規エラーコードは無し。**本書は§4.5で収録済み。native実装(`bridge_core.h/.cpp`の共有純関数`BuildQueryString`/`AppendQueryToUrl`、`bridge.cpp`の`UploadFileWorker`でのURL連結)は完了、doctest`test_bridge_core.cpp`に9ケース追加(258→267 pass/6 skip)。もう半分の`timeline.getSelection`への再生位置系6フィールド(`playbackStartSec`/`playbackEndSec`/`hasPlaybackRange`/`playbackSpeed`/`loopPlay`/`sectionCount`)は2026-08-01の実機調査完了をもって実装・収録済み(§4.13、単位は素材時間軸の秒。doctestはさらに7ケース増えて274 pass/6 skip)**。 |
| v11 | 素材fpsの取得と操作パネルへの流し込み(2026-09-01) | `timeline.getSelection`の`selected[]`への`mediaFps`(素材そのもののフレームレート、非nullable・`0`＝不明)追加(§4.13)。右クリックプリフィルのfps軸「素材に合わせる」を実際に機能させるために追加した。新規メソッド・新規エラーコードは無く、**追加は1フィールドだけ**である。**取得はMedia Foundation**(`MF_MT_FRAME_RATE`)で、native実装は新規モジュール`native/src/media_fps_probe.h/.cpp`(`FpsFromRatio`／`ProbeMediaFps`)と`bridge.cpp`の`GetSelectionEditProc`からの呼び出し、`bridge_core.h`の`SelectionItem::media_fps`と`MakeSelectionResult`のJSON化からなる。**nativeは生値を返し、整数へのスナップ(29.97→30)はwebuiの`prefillSeed.ts`が行う**。**mkv/webmでの取得失敗は正常系**(webuiがプロジェクトfpsへ落ちる)。doctestは新設`native/tests/test_media_fps_probe.cpp`ほかで**278→282ケース・アサーション1416→1452**(いずれも0失敗。実測値は`build.ps1 -Config Release -RunTests`で確認)。**MFのプローブが実ファイルを開く経路は実機でのみ確認可能**で、オーナーの実機ゲートG1〜G8待ちである(項目は台帳[`PENDING_TASKS.md`](../../../Docs/PENDING_TASKS.md)「2. 実装済み・ユーザーのテスト待ち」)（その後クローズ: [`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-13-02）。 |
| v12 | 物体追尾(2026-09-11) | `timeline.trackObject`(非同期)と`timeline.cancelTracking`(同期)の2メソッド新設、イベント`timeline.trackProgress`新設、エラーコード4つ(`TRACK_BUSY`／`TRACK_SEED_INVALID`／`TRACK_WRITEBACK_FAILED`／`TRACK_FAILED`)新設、`timeline.getSelection`の`effectName`へ先頭効果名のフォールバック追加(§4.13・§4.23・§5)。**既存メソッドの引数・応答は1つも変えていない**——`effectName`はこれまで空文字だった枠が埋まるだけで、フィールドの増減は無い。右クリックのアクションIDも`trackObject`が1つ増えただけである([`RIGHTCLICK_REDESIGN_SPEC.md`](RIGHTCLICK_REDESIGN_SPEC.md) §3-4 #21)。**この版で初めて、ネイティブがバックエンドのRESTを長時間往復し続けるメソッドが加わった**(1フレームごとに描画→送信→応答を繰り返す)ため、サーバー側のドメインエラーが包み直されずそのまま届く経路も新しい(§5)。機能全体の正本はバックエンド[`OBJECT_TRACKING_DESIGN.md`](../../../Docs/OBJECT_TRACKING_DESIGN.md)、REST側の契約は[`API_REFERENCE.md`](API_REFERENCE.md) §3.20〜§3.22である。 |
| v13 | Inpainting(マスクによる部分再生成、2026-09-14) | `timeline.renderMaskVideo`(非同期)メソッド新設、イベント`timeline.maskProgress`新設、エラーコード3つ(`MASK_BUSY`／`MASK_SEED_INVALID`／`MASK_FAILED`)新設(§4.24・§5・§7)。**既存メソッドの引数・応答は1つも変えていない。** v12が新設した単一のタイムラインジョブ枠を、物体追尾以外の用途(マスク描画)にも広げた初めての版で、`timeline.cancelTracking`(§4.23)は枠をマスク描画が握っているときに呼ばれても`{cancelled:false}`を返すことを本書へ明記した(挙動自体はv12から不変)。**このバージョンには停止用のRPCが無い**——半分だけ描けたマスクには使い道が無いため(理由は[`INPAINTING_DESIGN.md`](../../../Docs/INPAINTING_DESIGN.md) §18)。右クリックのアクションIDは`inpaintPartialFilter`・`inpaintVideo`の2つが増えた([`RIGHTCLICK_REDESIGN_SPEC.md`](RIGHTCLICK_REDESIGN_SPEC.md) §3-4 #22・#23)。機能全体の正本はバックエンド[`INPAINTING_DESIGN.md`](../../../Docs/INPAINTING_DESIGN.md)である。 |
| v14 | カーソル位置への挿入の退避(2026-10-06) | `timeline.insertMedia`の応答へ`usedFallback`(`boolean`、必須)を追加(§4.7)。指定位置(省略時はカーソル位置)での生成が`nullptr`を返した(既存オブジェクトとの重なり)とき、`layer_max+1`・同じフレームで1回だけ作り直し、そのとき真になる。新規メソッド・新規エラーコードは無く、**追加は1項目だけ**である(前例はv10の`trimmed`・v11の`mediaFps`)。同じ関数を通る`timeline.insertMediaForJob`の挿入経路でも`usedFallback`が真になり得るようになり(§4.25.7。それまでは挿入経路では常に偽)、`timeline.resolveProvisional`の`"insertedReserved"`側も退避するが応答は変えていない(§4.25.4)。操作パネルは、新しくオブジェクトを置く挿入(応答が`inserted`。ジョブカードの🎞によるカーソル位置・W3の指定位置・結合した動画の算出位置)で退避したときだけ既存の注記「カーソル位置に既存オブジェクトがあったため、最前面のレイヤーNに挿入しました。」を出す。設計の記録は[`RIGHTCLICK_REDESIGN_SPEC.md`](RIGHTCLICK_REDESIGN_SPEC.md) §5-10の追記、経緯は[`DEVLOG.md`](DEVLOG.md) §131、台帳はバックエンド[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-221（元 §1-84）。 |
| v15 | Alpha Genの元動画fps(2026-10-13) | `fs.probeMediaInfo`の結果へ`fps`(`number`、非nullable・`0`＝不明)を追加(§4.22)。Media Foundationが返す生の値で、動画(`MEDIA_INFO`の`video_track_num`が1以上かつ`total_time`が0より大きい)のときだけ、v11の`mediaFps`と同じ`ProbeMediaFps`で読む。新規メソッド・新規エラーコードは無く、**追加は1項目だけ**である(前例はv10の`trimmed`・v11の`mediaFps`・v14の`usedFallback`)。Alpha Genの操作パネルが、右クリック送付・ドラッグ&ドロップ・ファイル選択のどの入口でも同じ経路で元動画のfpsを表示するために足した。同時に右クリックメニューへ`alphaGenVideo`を加えたが、メニュー項目の追加では版を上げない(§4.14の注記)。台帳はバックエンド[`PENDING_TASKS_CLOSED.md`](../../../Docs/PENDING_TASKS_CLOSED.md) §3-227〔起票時 §1-85〕。 |
| v16 | Alpha Genの出口(2026-10-15) | `backend.downloadVideo`のparamsへ`kind`(`"output"`／`"joined"`／`"rgba"`／`"chroma"`)と`color`(英小文字のみ)を追加(§4.4)。`rgba`は`/jobs/<jobId>/alpha/rgba`を`<jobId>_rgba.mov`へ、`chroma`は`/jobs/<jobId>/alpha/chroma/<color>`を`<jobId>_chroma_<color>.mp4`へ落とす。`kind`の既定は`joined`から決まるので、両方とも省略すればv15と同じ挙動になる。新規メソッド・新規エラーコードは無く、拒否は既存の`BAD_REQUEST`(4つ以外の`kind`・`chroma`で`color`が無い・`color`に英小文字以外・`joined:true`と`"joined"`以外の`kind`の組)。`timeline.insertMedia`は拡張子を見ないので`.mov`もそのまま置ける(§4.7の注記)。実装は`bridge_core.h/.cpp`の`ParseDownloadVideo`・`DownloadVideoPath`・`DownloadFileName`だけで、`bridge.cpp`の本体は変えていない。決定事項の正本はバックエンド[`ALPHAGEN_DESIGN.md`](../../../Docs/ALPHAGEN_DESIGN.md) §10。 |
| v17 | 動画のサムネイル(2026-10-27) | `ui.makeThumbnail`に動画(`.mp4`／`.mov`／`.webm`／`.mkv`)を渡すと、先頭のフレームを縮小したJPEGのdata URLを返すようになった(§4.10)。それまで動画は必ず`THUMBNAIL_FAILED`だった。Media FoundationでRGB32の1フレームを読み、表示上の大きさへ切り取ってから、画像と同じ縮小とJPEG化に流す。引数・応答・エラーコードは変わらず、読めない動画は従来どおり`THUMBNAIL_FAILED`になる。実装は`wic_png.cpp`の`MakeJpegThumbnailFromVideo`(Media Foundationの起動は`media_fps_probe`の`EnsureMediaFoundation`を共用)と、`bridge.cpp`の拡張子による振り分けだけである。Single画面の参照動画カードが固定の絵の代わりに先頭フレームを出すために足した。 |
| v18 | `ui.pickFile`の`audioOrVideo`(2026-10-31) | `ui.pickFile`の`kind`に`"audioOrVideo"`を追加した(§4.9)。結合フィルタ(音声+動画)→音声単体→動画単体→すべてのファイル、の順で、`"imageOrVideo"`と同じ作り。既存の`kind`の挙動は変わらず、新規メソッド・新規エラーコードも無い(`kind`の不正は従来どおり`BAD_REQUEST`)。あわせて右クリックの#3(`videoAudioToVideo`)・#17(`videoAudioToLongA2v`)を削除した(オブジェクトメニュー17項目)。実装は`bridge_core.cpp`の`ParsePickFileKind`・`PickFileFilter`と、`plugin.cpp`のメニュー表だけで、`Language/*.NzVideomni.aul2`から該当2行も削除した。doctestは`test_bridge_core.cpp`。 |

- **注記(2026-10-14、版は上げない)**: Matroska(mkv/webm/mk3d)の`mediaFps`(v11)と`fps`(v15)は規則で`0`になった。Windowsのmkv用の部品がfpsを本来の半分で返すと実測で分かったためで、`0`＝不明の契約の中の修正である(§4.13・§4.22)。上の表のv11の行の「mkv/webmでの取得失敗は正常系」は当時の理解のまま残している。
- **注記(2026-10-15、版は上げない)**: `backend.downloadVideo`で、それまで`BACKEND_UNREACHABLE`に分類していた「保存先のファイルを開けない／書けない」を`DOWNLOAD_FAILED`に改めた(通信の失敗ではないため)。params・result・符号の集合は不変で、1つの失敗の分類が変わっただけである(§4.4・§5)。
- **注記(2026-10-16、版は上げない)**: `backend.uploadFile`で、それまで`BACKEND_UNREACHABLE`に分類していた「元ファイルを読み取りで開けない／大きさが取れない／読めない」を`FILE_NOT_FOUND`に改めた(通信の失敗ではないため)。params・result・符号の集合は不変で、失敗の分類が変わっただけである(§4.5・§5)。

## 9. `types.ts` と `bridge_core.h`/`.cpp` の相違点

両ソースを突き合わせた結果、以下の相違を確認した(いずれも実装を正とする。現存する相違は`PROVISIONAL_FAILED`のJSDocの1点で、`getEditInfo`の項は解消済みの記録):

- **`getEditInfo`の`result`**: `bridge_core.cpp`(`HandleRequestJson`)は`width/height/rate/scale/sampleRate/frame`に加えて **`layer`、`frameMax`、`layerMax`** の3フィールドを常にJSONへ含める(`EDIT_INFO`の対応フィールドをそのまま転写)。かつては`webui/src/bridge/types.ts`の`BridgeResultMap["getEditInfo"]`がこの3つを宣言せず型を絞っていた（「将来これらを使う画面を追加する場合は`BridgeResultMap`側に追記するだけで済む・ネイティブ側の変更は不要」）が、**2026-07-21のJoin復活（I4）でその「将来」が到来し、TS型へ`layer` / `frameMax` / `layerMax`を宣言追記した**（Join UIのjoined挿入が最前面レイヤー算出に`layerMax`を使う）。予告どおりネイティブ側は無変更・契約バージョンのbumpも不要で、型のミラーを実装の現実へ寄せただけである。この項はもはや「相違点」ではなく、解消済みの記録として残す。
- **`PROVISIONAL_FAILED`のJSDoc(2026-09-17、§4.25の収録で判明)**: `types.ts`の`KnownBridgeErrorCode`は、この符号を返すメソッドとして`timeline.insertProvisional`／`timeline.resolveProvisional`／`timeline.updateProvisionalText`の3つを挙げている。ところが実装(`bridge_core.cpp`)が実際にこの符号を返すのは`timeline.insertProvisional`・`timeline.resolveProvisional`・**`timeline.updateProvisionalReservation`**の3つで、**挙げられていない`updateProvisionalReservation`が返し、挙げられている`updateProvisionalText`は返さない**(後者は失敗しても`{updated:false}`の成功応答になる。§4.25.5)。**ずれているのはJSDocの文章だけで、`KnownBridgeErrorCode`が持つ符号の集合そのものは実装と一致している**(型としての不整合は無い)ため、コードは触らず本書に記録するにとどめる。発生メソッドの正は§5の表である。

それ以外(エラーコード一覧、各メソッドのparams/result形状、`timeoutMs`のクランプ範囲、`settings.set`のno-op挙動等)はコード上一致していた。なお§4.25で突き合わせた9メソッドには、**`types.ts`のほうが実装より狭い**宣言が2箇所ある——`timeline.updateProvisionalReservation`の`oldJobId`を必須と宣言するが実装では省略可(§4.25.8)、`timeline.insertProvisional`の応答の`placedLayer`/`placedFrame`/`usedFallback`を任意と宣言するが実装は常に載せる(§4.25.3)。どちらも型が実装を受け入れられる向きの差なので相違点には数えず、各項の備考に書いた。

## 10. 参照ファイル(モノレポルート基準の相対パス)

- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/webui/src/bridge/types.ts`
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/webui/src/bridge/requestDispatcher.ts`
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/webui/src/bridge/webviewBridge.ts`
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/native/src/bridge_core.h` / `bridge_core.cpp`
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/native/src/bridge.h` / `bridge.cpp`
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/native/src/http_client.h`
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/native/src/settings.h` / `settings.cpp`
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/native/src/log.h` / `log.cpp`
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/native/src/wic_png.cpp`
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/native/src/wav_probe.h` / `wav_probe.cpp`(contract v6、wavヘッダ計測。2026-07-15新規)
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/native/src/fs_util.h` / `fs_util.cpp`(contract v6、フォルダ列挙・テキスト読み書き・原子的置換・noClobber付番。2026-07-15新規)
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/native/tests/test_bridge_core.cpp`(該当ファイルは`native/tests/`配下)
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/native/tests/test_wav_probe.cpp` / `test_fs_util.cpp`(contract v6のnative実装doctest)
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/native/src/webview_host.cpp`(contract v7、WebView2ホスティング＋`WebMessageReceived`ハンドラでの`__droppedPaths`注入。2026-07-17新規追記)
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/webui/src/bridge/mockBridge.ts`(contract v7、`requestWithFiles`/`ui.resolveDroppedFiles`のdev/testフィクスチャ)
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/webui/src/shell/useFileDrop.ts` / `DropZone.tsx`(contract v7、各画面のドロップゾーン〔Toolboxの「mp4 info」を含む〕が共有するD&D受付ロジック/UI)
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/webui/src/timeline/sourceTrim.ts`(contract v10、`query`のうちトリムの2キー〔`trim_start_sec`／`trim_duration_sec`〕を作る`trimQuery()`と、再生位置系フィールドからトリムの可否と切り出し範囲を決める判定関数`decideSourceTrim`。2026-07-30新規／2026-08-01に実機確定値へ更新)
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/native/src/media_fps_probe.h` / `media_fps_probe.cpp`(contract v11、Media Foundationによる素材fpsの読み取り。2026-09-01新規。**MFの寿命・COMアパートメント・取得失敗が正常系である理由の正本はこのヘッダのコメント**)
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/native/tests/test_media_fps_probe.cpp`(contract v11のnative実装doctest。純関数`FpsFromRatio`とMF往復)
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/native/src/track_postprocess.h` / `track_postprocess.cpp`(contract v12、追尾の後処理6段〔見失いの印つけ・埋め・平滑化・大きさの固定・間引き・区間まとめ〕を担う純関数群。2026-09-11新規。**順序が固定であることと、入力が相対位置・出力の見失い区間が呼び出し側で絶対フレームへ直されること**は[`OBJECT_TRACKING_DESIGN.md`](../../../Docs/OBJECT_TRACKING_DESIGN.md) §5.5が正本)
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/native/tests/test_track_postprocess.cpp`(contract v12の後処理doctest)
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/native/src/alias_util.h` / `alias_util.cpp`(contract v12、部分フィルタの値と矩形の換算・エイリアスの5行だけの差し替え・書き戻しの復元。`NormalizeAliasObjectFrameHeader`もここ。**contract v13でマスク複製専用の純関数4つ(`KeepOnlyFirstEffectBlock`／`AppendEffectBlock`／`NormalizeAliasFrameBoundariesToRelative`／`ClipAliasFrameBoundaries`)と、白化効果の行を返す`WhiteningEffectBlockLines`が追加された**。**後者の定数（`effect.name=反転`／`輝度反転=1`）は2026-09-14のオーナー実機採取で確定済みで、書いていた値と採取物は一致していた**——原文の転記は[`SDK_REFERENCE.md`](SDK_REFERENCE.md) §16(k)、設計の正本は[`INPAINTING_DESIGN.md`](../../../Docs/INPAINTING_DESIGN.md) §5.2)
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/native/tests/test_alias_util.cpp`(contract v13、マスク複製の純関数群のdoctest)
- `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/webui/src/timeline/prefillSeed.ts`(contract v11、`mediaFps`の唯一の消費者。fpsの3段フォールバックを実装。整数スナップと`[1, 60]`クランプ自体の正本は`modes/single/paramUtils.ts`の`snapFrameRate`——台帳§3-71/§3-72対策で全入口共通化)
