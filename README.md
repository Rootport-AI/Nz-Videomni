![Nz-Videomni-logo](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/Videomni_logo.jpg)

---  
# Nz-Videomni   
AviUtl2から動画生成AIを動かせるバックエンドPythonサーバーです。フロントエンドとしてAviUtl2 用`.aux2` プラグインを同梱。さらに、検証用の簡易なGradio UIを同梱しています。API は汎用設計なので、DaVinci Resolve など他の動画編集ソフトからも（フロントエンド用プラグインを開発すれば）使用できる見込みです。  

[![紹介動画サムネイル](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/Videomni%E7%B4%B9%E4%BB%8B%E5%8B%95%E7%94%BB%E3%82%B5%E3%83%A0%E3%83%8D%E3%82%A4%E3%83%AB_Github.jpg)](https://www.youtube.com/watch?v=YV_bjQDOaYc)

| 必須スペック | 要件 |  
|------|------|  
| GPU | **VRAM 16GB 以上** NVIDIA製GPU。動作検証には RTX 4070 ti SUPER および RTX 3080 mobile を使用 |  
| メインメモリ | 64GB （※ 32GB でもWindowsの`ページファイル`を有効にすれば動きます ） |  
| ストレージ | 50GB （ページファイル利用の場合は＋60GB）|  
| ストレージ（モデル追加時） | LTX 2.5の追加時：＋30GB／MiniMax H3の追加時：＋82GB |  
| その他 | [AviUtl2](https://spring-fragrance.mints.ne.jp/aviutl/)をインストール済みであること |

# インストール方法
### 概要    
1. [Git](https://git-scm.com/install/windows)をインストールする  
2. このアプリのデータを`git clone`でダウンロードする（後述）  
3. 同梱のsetup.batを実行してインストール  
4. 同梱のrun.batを実行してアプリを起動  
5. AviUtl2を起動し、` \AviUtl2-Plugin\NzVideomni.aux2`をプレビュー画面にドラッグ＆ドロップ   
※ 最初のAIとして`LTX 2.3`がインストールされます。  
  
> - 動画生成AIを追加したいとき：`install-〇〇.bat`を実行してください。  
> ※例）`install-LTX25.bat`を実行すると`LTX 2.5`がインストールされます。  
> 
> - アップデートするとき：`git pull`を実行し、その後、`Setup.bat`を再度実行する（後述）。AviUtl2で使っている場合は、`NzVideomni.aux2`ももう一度プレビュー画面にドラッグ＆ドロップする  
 
  
### 1) gitをインストールする  
[![git-installer](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/git_installer.jpg)](https://git-scm.com/install/windows)   
  
gitのインストールページ（ https://git-scm.com/install/windows ） から、あなたのマシンに合わせたインストーラーをダウンロードして実行し、gitをインストールしてください。  
> **Gitとは？**  
> プログラムの更新履歴を管理するアプリです。エンジニアの間では広く使われています。WEB上で公開されているアプリのダウンロードやアップデートにも利用できます。
  
  
### 2) このアプリのデータを`git clone`でダウンロードする  
**2-1. Windowsで、このアプリをインストールしたいフォルダを開く。**  
![任意のフォルダを開いた図](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/git-clone-001.jpg)  
※重要：OneDrive配下のフォルダは避けてください。数十GB～数百GB級のデータがダウンロードされるため。  
※パソコン初心者には、新しいフォルダを作ることを推奨します。  
  
**2-2. アドレスの入力欄をクリックし、`CMD`と打ちこみ、エンターキーを押す。**  
![アドレス入力欄の図](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/git-clone-002.jpg)  
![アドレス入力欄に「CMD」と打ち込んだ図](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/git-clone-003.jpg)  
　※この状態でエンターキーを押す。  
  
**2-3. 黒い画面（コマンドプロンプト）が開くので、以下のコマンドを打ちこむ。**  
```  
git clone --filter=blob:none https://github.com/Rootport-AI/Nz-Videomni.git  
```  
※`--filter=blob:none`は、古い版のファイルを省いて、ダウンロードの量を減らすための指定です。  
※この先の2枚の図に写っているのは、以前のコマンドです。上のコマンドを使ってください。  
![コマンドプロンプトの図](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/git-clone-005.jpg)  
　※この状態でエンターキーを押す。  
  
**2-4. インストールに必要なファイル群がダウンロードされる。**  
![コマンドプロンプトにダウンロード経過が表示された図](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/git-clone-006.jpg)  
※`Updating files: 100% (*** / ***), done.`と表示されたら、この黒い画面は閉じていい。  
  
### 3) 同梱のsetup.batを実行してインストール  
**3-1. ダウンロードされたファイル群の中から`setup.bat`を探し、ダブルクリックする。**  
![Setup.batを探そうの図](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/setup.bat.jpg)  

**3-2. 40～60分間ほど待つ。黒い画面は閉じない。**  
![インストール完了画面](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/setup.bat_002.jpg)
`続行するには何かキーを押してください．．．`という文章が出たらインストール完了。黒い画面を閉じていい。      

### 4) 同梱のrun.batを実行してアプリを起動  
![run.batの位置](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/run.bat.jpg)
![run.batのコンソール](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/run.bat_002.jpg)
  ※アプリの利用中はこの黒い画面を閉じてはならない。（※逆に、アプリ終了時にはこの画面を閉じるだけでいい。）  
  ※`Uvicorn running on http://127.0.0.1:18620 (Press CTRL+C to quit)`と表示されたら起動完了。  
  
  
### 5) `NzVideomni.aux2`をAviUtl2のプレビュー画面にドラッグ＆ドロップ  
ファイルの場所："\Nz-Videomni\AviUtl2-Plugin\NzVideomni.aux2"  
![aux2ファイルの位置](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/aux2_001.jpg)  
![aux2のドラッグ＆ドロップ時](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/aux2_002.jpg)
※`このプラグイン・スクリプトを信用して使用する`をクリックする。  
  
**5-2. メニューの`表示` → `Nz-Videomni`で、Videomniの操作パネルが表示されたらインストール成功。**  
![表示メニュー](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/aux2_003.jpg)　　
![Videomniの操作パネル](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/aux2_004.jpg) 
※操作パネルが表示されたらインストール成功です。  

  
---  
## 動作テストa： 簡単な動画を生成する。      
### 6. 操作パネルはウィンドウ分離すると使いやすい。  
![ウィンドウ分離](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/aux2_005.jpg)   
※操作パネルの`Nz-Videomni`という名前欄を右クリック → ウィンドウ配置 → ウィンドウ分離  
  
### 7. 動画を生成する。  
ベースモデルが「LTX 2.3」になっていることを確認する。プロンプト入力欄に適当な文章を入力し、「生成 / Generate」ボタンを押す。（※ここでは`a girl is walking in the forest`というプロンプトで動画生成した）  
  
**7-1. 基本的な操作方法**  
![画面の基本的な説明](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/aux2_006.jpg)  
  
**7-2. Generateボタンを押すと生成が始まる。**  
![生成中の画面](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/aux2_007.jpg)  
  
**7-3. 生成完了後、「🎞」ボタンを押すと、AviUtl2のタイムラインに動画が挿入される。**  
![挿入ボタン](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/aux2_008.jpg)  
![胴が挿入済みのタイムライン](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/aux2_009.jpg)  


---  
# 動作テストb： 動画の続きを生成する  
### 8. タイムライン上の動画オブジェクトを右クリック  
![右クリックメニュー](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/v2v_001.jpg)
※右クリック → プラグイン → Nz-Videomni → 🎬 動画 → `🎬 この動画の続きを生成 (v2v)`を選択する  

### 9. タイムラインに仮オブジェクトが挿入される。  
![仮オブジェクト](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/v2v_002-1.jpg)  
※仮オブジェクト＝「生成中の動画が将来この場所に挿入されること」を示すだけのテキストオブジェクト  
    
### 10. 操作パネルに、動画ファイルが送られる。  
![動画ファイル入力後の操作パネル](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/v2v_002-2.jpg)
※右クリック → プラグイン → Nz-Videomni → 🎬 動画 → `🎬 この動画の続きを生成 (v2v)`を選択すると…  
- 画面上部のタブが`Chained`に切り替わる。  
- 動画ファイルが入力されたことを示すメッセージが出る。
- `START SOURCE`のカードに、動画ファイルがセットされる。
- `CLIP`カードのスライダーで、追加したい動画の長さ（フレーム数）を指定できる。
- `Generate`ボタン（`生成`ボタン）を押すと、生成が始まる。  

### 11. 生成された動画ファイルを、`🎞`ボタンでタイムラインに送る。  
![挿入ボタンの位置](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/v2v_003.jpg)  
![挿入後のタイムライン](https://github.com/Rootport-AI/Nz-Videomni/blob/main/images/v2v_004.jpg)  
※生成後に`🎞`ボタンを押すと、タイムライン上の仮オブジェクトがその動画ファイルに置き換わる。  

---
# Nz-Videomniの詳細　　

> **リポジトリの構成（モノレポ）**
>
> | 場所 | 中身 |
> |------|------|
> | リポジトリ直下 | バックエンド（`main.py` / `api/` / `services/` / `engine/` / `engine25/` / `engine_h3/` / `tracking/` / `gradio_ui/` / `mcp_server/`） |
> | `AviUtl2-Plugin/NzVideomni.aux2` | ビルド済みの AviUtl2 プラグイン（配布物。AviUtl2 へドラッグ＆ドロップしてインストールします） |
> | `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/` | そのプラグインのソース（C++ の `native/` ＋ React/TypeScript の `webui/`） |
> | `Docs/` | プロジェクト全体の文書 |
> | `wildcards/` | Dynamic Prompts 用のワイルドカード（`.txt` / `.yaml` / `.yml`）置き場（案内ファイル `put_Wildcards_here.txt` のみ git 追跡、自分で置いたファイルは `.gitignore` 除外） |
> | `images/` | 本 README へ貼るための画像素材 |
>
> 開発で行った実験の記録と、役目を終えた文書は、別のリポジトリ [Nz-Videomni-Research](https://github.com/Rootport-AI/Nz-Videomni-Research) にあります。動画を生成するだけなら、要りません。

**Nz-Videomni は製品の名前、LTX 2.3 はベースモデルの名前**です。API 契約・スキーマの詳細仕様は [`Videomni_Backend_Specification.md`](Videomni_Backend_Specification.md) を参照してください。

実エンジンは **first-party の `engine/` パッケージ**（GGUF 量子化トランスフォーマー + block-swap + GGUF Gemma 逐次オフロード + DiT CPU 構築 + VAE タイリング）で、**VRAM 16GB の実機で 720p 級（1280×768）の生成に対応**します。GPU / モデルウェイトが無い環境では自動的に **モック backend**（合成クリップ）へフォールバックし、API・ジョブ管理・Gradio・テストまで完全に疎通します。公式 `ltx_pipelines` の safetensors ローダは 16GB / Windows で native crash するため不採用で、GGUF + component-file 経路にしています（設計判断と provenance の一次情報は [`engine/VENDOR_NOTICE.md`](engine/VENDOR_NOTICE.md)）。

---

## 0. 環境分離ポリシー（最重要）

**このプロジェクトは PC のシステム Python 環境を一切汚しません。** Python 本体を含め、必要なものはすべて
プロジェクトディレクトリ配下（`.venv/`, `.venv-engine/`, `.venv-engine-ltx25/`, `.venv-engine-h3/`（任意導入）, `.venv-utils/`（任意導入）, `.python/`, `.uv_cache/`, `tools/`）に閉じ込めます（仕様書 2.5）。

- グローバル/システムの `pip install` は **禁止**。必ず `uv` + プロジェクトローカル venv。
- 環境変数（`UV_PYTHON_INSTALL_DIR` など）は **そのプロセス内のみ**。永続化しない。
- 前提ツール（`uv` / `ffmpeg` / `ffprobe`）も `tools/` に取り込み、`PATH` への追加は **そのプロセス内のみ**。
  Windows の環境変数設定は書き換えません。
- パッケージのダウンロードキャッシュも `.uv_cache/` としてプロジェクト内に置きます（システムのユーザープロファイル配下は使いません）。
  各 venv は、実体をここに置いてハードリンク（同じ実体を指す別名）で共有します。
- 後片付けはこのディレクトリ（`.venv` / `.venv-engine` / `.venv-engine-ltx25` / `.venv-engine-h3` / `.venv-utils` / `.python` / `.uv_cache` / `tools` 含む）を
  削除するだけで完全に元に戻ります。

### venv の構成（重要）

このバックエンドは **アプリ1プロセス＋エンジン系統ごとのワーカー**という構成です。いずれも別インタプリタで、共存させません。

| venv | 役割 | 主要依存 |
|------|------|----------|
| `./.venv` | FastAPI アプリ（`main.py`・API・ジョブ・Gradio・モック backend） | FastAPI / Pydantic / Pillow / ffmpeg 呼び出し / `tokenizers`（プロンプト欄のトークン数を数える）。**torch は入れない** |
| `./.venv-engine` | LTX 2.3 用のエンジン worker（`engine/worker.py`） | **torch 2.9.1+cu128** + LTX 推論スタック（`ltx_core`/`ltx_pipelines`@`00dc53d` + `gguf`） |
| `./.venv-engine-ltx25` | LTX 2.5 用のエンジン worker（`engine25/worker.py`） | **torch 2.9.1+cu128** + 公式 v1.2.0 の推論スタック + `transformers` 5.x |
| `./.venv-engine-h3` | MiniMax H3 用のエンジン worker（`engine_h3/worker.py`）。**任意導入**で、`install-MiniMaxH3.bat` を実行した人だけに作られます | **CUDA 13 系の torch**（版は [`engine_h3/venv-engine-h3.freeze.txt`](engine_h3/venv-engine-h3.freeze.txt) が正本で、LTX の 2 つとは揃えていません）＋ int8 の計算に使う comfy-kitchen |
| `./.venv-utils` | 物体追尾のワーカー（`tracking/worker.py`）。**任意導入**で、`install-UETrack.bat` を実行した人だけに作られます | **CPU 版の torch**（GPU は使いません） |

エンジン系統ごとに venv を分けているのは、系統ごとに要求するパッケージのバージョンが同居できないためです（LTX 2.3 と LTX 2.5 は `transformers` の版が、MiniMax H3 は torch そのものの版が違います）。**worker は同時に1つだけ動き**、モデルを切り替えると古い worker を終了させてから新しい worker を起こします。

`./.venv-utils` だけは性格が違い、**動画生成のエンジンではありません**。物体追尾（タイムラインに置いた部分フィルタの枠を、被写体に合わせて自動で動かす機能）のためのもので、CPU 版の torch を使うため他の venv とは同居できず、生成用の worker の入れ替えにも巻き込まれません。**`setup.bat` はこの venv を作りません**——必要な人だけが `install-UETrack.bat` をダブルクリックします（§1「物体追尾を追加する」）。機能の詳細は [`Docs/OBJECT_TRACKING_DESIGN.md`](Docs/OBJECT_TRACKING_DESIGN.md) を参照してください。

アプリ（`./.venv`）は torch も LTX も import しません。実生成は、選ばれているモデルに対応する python で worker を **subprocess** として起動し、JSON-lines プロトコルで駆動します（§3「アーキテクチャ」）。`.venv-engine` の依存スナップショットは [`engine/venv-engine.freeze.txt`](engine/venv-engine.freeze.txt) に凍結してあります。

---

## 1. セットアップの詳細　　

### 必要なもの

- Windows 10/11 x64
- **git** — [公式サイト](https://git-scm.com/download/win)からインストーラを入手してください。画面上のボタンを押していくだけで導入が終わり、コマンドの入力は必要ありません。
- 実モデルで生成する場合のみ: NVIDIA CUDA GPU と十分なメインメモリ（下記「ハードウェア要件」）

**あらかじめ用意しておくものは git だけです。** パッケージ管理ツールの [`uv`](https://docs.astral.sh/uv/) と、動画の変換に使う `ffmpeg` / `ffprobe` は、`setup.bat` がこのプロジェクトの中（`tools/` フォルダ）へ自動的に取り込みます。Windows 側の設定（PATH など）は一切書き換えないので、後片付けはこのフォルダを削除するだけで済みます。

### かんたんインストール（`setup.bat` → `run.bat`）

コマンドを打つ必要はありません。次の順に進めてください。

1. **`setup.bat` をダブルクリックする。** 黒い画面が開き、道具の取り込み（`uv` / `ffmpeg`）→ 専用の Python 環境の作成 → モデルのダウンロード（約 33GB）が順に進みます。所要時間の目安は、光回線（下り 90〜100Mbps）でおよそ 50 分、30Mbps 程度の回線ではおよそ 2 時間半です。**途中でこの画面を閉じても構いません。** もう一度実行すれば続きから再開し、取得済みのファイルは取り直しません。通信が一時的に途切れたときは、その場で何度かやり直します。ただしパソコンがスリープすると通信が止まるので、長時間そのままにする場合は、電源の設定でスリープを「なし」にしておいてください。
2. **`run.bat` をダブルクリックする。** サーバーが起動し、黒い画面に `http://127.0.0.1:18620/ui` のようなアドレスが囲み枠つきで表示されます。
3. **表示されたアドレスをブラウザで開く。** これで Web の操作画面（Gradio UI）が使えます。
4. **AviUtl2 から使う場合**は、このリポジトリの **`AviUtl2-Plugin\NzVideomni.aux2`** を、**AviUtl2 のプレビュー画面へドラッグ＆ドロップ**してください。AviUtl2 公式のプラグイン導入方法です（本体添付の `aviutl2.txt` に記載があります）。
5. **AviUtl2 を再起動する。** 上部メニューから Nz-Videomni を開けるようになります。

#### サーバーの止め方

`run.bat` で開いた黒い画面を、**右上の × ボタンで閉じてください**。これでサーバーが止まります。

> **この案内に `Ctrl+C` を書き足さないでください（意図的な省略です）。** `Ctrl+C` で止めると、`cmd` が `Terminate batch job (Y/N)?` という英語のプロンプトを返すことがあり、本プロジェクトの想定利用者（PowerShell を自分で開けないリテラシー）はここで手が止まります。× で閉じる 1 通りだけを案内する、というのが決定事項です。

#### AviUtl2 から使うときの注意（重要）

**先に `run.bat` を起動して、その黒い画面を開いたままにしておいてください。** AviUtl2 のプラグインは、バックエンドのサーバーを自分で起動しません（プラグイン側にサーバーを立ち上げる仕組みは入っていません）。サーバーが動いていないと、プラグインの画面には**「サーバー未起動」**というバッジが出るだけで、生成はできません。黒い画面を閉じるとサーバーも止まるので、AviUtl2 から使っている間は閉じないでください。

#### 更新のしかた

1. VSCode の画面から `git pull`（同期）を実行して、最新のコードを取り込む。
2. **そのあと、`setup.bat` をもう一度実行する。**
3. **AviUtl2 から使っている場合は、`AviUtl2-Plugin\NzVideomni.aux2` を AviUtl2 のプレビュー画面へもう一度ドラッグ＆ドロップし、AviUtl2 を再起動する。** 操作パネルの画面はこのファイルに入っているので、入れ直さないと画面だけが古いままになります（新しいベースモデルを選べても、そのモデルの規則に合わない値が送られて生成が止まることがあります）。

**2 を省かないでください。** 依存パッケージの内容が変わっていた場合、`run.bat` は起動こそするものの中身が古いままで正しく動かない、という分かりにくい状態になります。`setup.bat` は 2 回目以降、すでに揃っているものを飛ばすので、変更が無ければ短時間で終わります。

更新で既定の設定が変わると、同じ設定・同じシードでも生成結果が変わることがあります（いまは attention の既定がこれに当たります。§5 の[注意書き](#sage-seed-note)）。

更新のあと、操作パネルのプロンプト欄にトークン数が出ず、`run.bat` の黒い画面に「setup.bat をもう一度実行してください」と出ている場合は、2 が済んでいません。`setup.bat` を実行してから `run.bat` を起動し直してください。

**専用のバッチで足した仮想環境は、`setup.bat` では当て直されません。** MiniMax H3 の仮想環境（`.venv-engine-h3`）と物体追尾の仮想環境（`.venv-utils`）がこれに当たり、作り直すのはそれぞれの導入バッチだけです。更新でこれらの依存の内容が変わったとき（MiniMax H3 なら `engine_h3/venv-engine-h3.freeze.txt` が変わったとき）は、`setup.bat` のあとに **`install-MiniMaxH3.bat`（物体追尾なら `install-UETrack.bat`）をもう一度実行してください。** 変わっていなければ、揃っているものを飛ばして短時間で終わるので、MiniMax H3（物体追尾）を導入済みの方は、迷ったときは実行して構いません（導入していない方が実行すると、導入そのものが始まります）。

自動更新の仕組みはあえて用意していません（更新確認の通信がウイルス対策ソフトに誤検知されるリスクを避けるためです）。

#### 設定ファイル `config.yaml` の扱い

`config.yaml` は **git の管理対象外**です。配布されるのはひな型の `config.yaml.example` で、`setup.bat`（および `run.bat`）が、`config.yaml` がまだ無いときにひな型から複製します。利用者が自分のマシンに合わせて書き換えた設定が、`git pull` のたびに衝突しないようにするための作りです。設定を変えたい方は `config.yaml` のほうを編集してください（ひな型を編集しても、動作中の設定には反映されません）。

すでに `config.yaml` を編集して使っている環境を移行するときの退避手順は、下の「models フォルダの構成」にあります。

### ハードウェア要件の詳細  

| 項目 | 要件 |
|------|------|
| GPU | NVIDIA 製・**VRAM 16GB 以上**。対応世代は Turing（GeForce RTX 20系）／Ampere（同 30系）／Ada Lovelace（同 40系）／Hopper／Blackwell（同 50系）。**MiniMax H3 は RTX 20 以降（GTX 10 以前は動きません）で、動作を確かめたのは RTX 40 と RTX 30 です**（下の「対応する GPU 世代」） |
| GPU ドライバ | **R570 以上を推奨**（Blackwell では必須）。CUDA 12.x のマイナーバージョン互換だけを見れば Windows では 525 以上が下限ですが、本プロジェクトは cu128 ビルドの torch を使うため R570 以上を勧めます。**MiniMax H3 を使う場合は R580 以上が必須**です（H3 の仮想環境は CUDA 13 系の torch を使うため、これより古いドライバでは動きません） |
| メインメモリ | **32GB 以上、かつページファイルを有効にしておくこと**（下の「メインメモリとページファイル」が最重要）。**モデル骨格の常駐（`keep_resident`）を使う場合は 64GB 以上を推奨**します（LTX 2.3 では約 20GB、LTX 2.5 では約 7.7GiB を常時占有するため。既定は off なので、使わないかぎりこの要件は増えません。§5「モデル骨格の常駐（`keep_resident`）」）。**LTX 2.5 を使う場合も 64GB 以上を推奨**します——2.5 のワーカーは仕上げ工程のために重みをメインメモリへ持ち続ける設計（`cache_weights`、既定 on）で、**生成中のメインメモリの山が実測で約 26GiB** あるためです。この既定を off にすれば常駐は減りますが、そのぶん仕上げ工程の作り直しに時間がかかります。**LTX 2.5 でモデル骨格の常駐も同時に on にする場合は、安全側の見積りとして合計 約 34GiB を見ておいてください**（内訳は連結生成の OFF ピーク 26.33GiB ＋ 常駐増分 7.68GiB ≒ 34.0GiB。[`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §69.19・§76.2(3)・**§76.8(3)**）。**さらに埋め込み処理器の常駐（`keep_resident_embeddings`。LTX 2.5 専用の項目です）も on にする場合は、合計 約 39GiB を見ておいてください**（同じ式に常駐増分 4.66GiB を足したもので、26.33 ＋ 7.68 ＋ 4.66 ≒ 38.7GiB。出所は同 **§92**。§5「[埋め込み処理器の常駐](#keep-resident-embeddings)」）。**MiniMax H3 を使う場合は 64GB を推奨します。** 32GB でも、ページファイルが「システム管理」なら短い動画の生成を確認済みです（コミット量の山がメインメモリ 32GB を超えるためページファイルに頼ることになり、遅くなる場合があります。§7.6） |
| ストレージ | **このフォルダを置くドライブに約 50GB**（`setup.bat`のみ＝LTX 2.3を導入した場合の必要空き容量。内訳は下の「必要な空き容量の内訳」参照）。**これとは別に**、ページファイルを置いたドライブに 60GB 以上の空き |
| ストレージ（ベースモデルを追加する場合） | **LTX 2.5：追加で約 30GB**（`install-LTX25.bat`。下の「LTX 2.5 を追加する」参照）／**MiniMax H3：追加で約 82GB**（重み 約 77GB（FL2VA 版と Ref2VA 版の DiT と、高速化 Sol-H3-VAE の 1 本を含む）＋ 専用の仮想環境 約 3.4GB ＋ 余裕。`install-MiniMaxH3.bat`。下の「MiniMax H3 を追加する」参照）／**高速化 pi-H3（MiniMax H3 専用）：版ごとに追加で約 4.4GB**（`install-MiniMaxH3-pi-H3.bat`。下の「[pi-H3 を追加する](#install-pi-h3)」参照） |
| attention（注意機構の計算方法） | 既定は **SageAttention**（計算を速くする外部の実装）です。使えない環境では、PyTorch 標準の **SDPA** に自動で切り替わります。**生成のたびに SDPA を選ぶこともできます**（§5「生成の高速化（Acceleration）」）。xformers・flash-attn は導入も使用もしません |

#### 対応する GPU 世代

エンジン venv の torch は **2.9.1+cu128** に固定してあり、この配布ビルドが同梱しているコンパイル済みカーネルの一覧（`torch.cuda.get_arch_list()` の実測値）は次のとおりです。

```text
['sm_70', 'sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120']
```

`sm_XX` は GPU の compute capability（世代を表す番号）です。Ampere（RTX 30系＝`sm_86`）・Hopper（`sm_90`）・Blackwell（RTX 50系＝`sm_120`、データセンター向け B200＝`sm_100`）は、この一覧にそのまま含まれています。**`sm_89`（Ada Lovelace＝RTX 40系）が無いのは、`sm_86` 向けにコンパイルされたカーネル（cubin）がそのまま Ada の GPU 上で動くためです**——NVIDIA の [Ada Compatibility Guide](https://docs.nvidia.com/cuda/archive/12.8.0/ada-compatibility-guide/index.html) が名指しの例として明記しています（逆方向はできません）。実機で確認できているのは Ada と Ampere の2世代で、残りは理論上の互換です（§7.3）。

**MiniMax H3 の仮想環境（`.venv-engine-h3`）だけは CUDA 13 系の torch を使うため、条件が違います。** 上の一覧は LTX の 2 つの仮想環境の話で、MiniMax H3 には当てはまりません。

- **NVIDIA ドライバ**: R580 以上（CUDA 13 系を使うため。これより古いドライバでは動きません）。
- **GPU**: RTX 20 シリーズ（Turing 世代）以降。GTX 10 シリーズ以前（Pascal 世代以前）は CUDA 13 の対象外のため動きません。
  - 動作を確かめたのは RTX 40 シリーズ（Ada Lovelace 世代。RTX 4070 Ti SUPER）と RTX 30 シリーズ（Ampere 世代。RTX 3080 Laptop 16GB）です。RTX 50 シリーズ（Blackwell 世代）は、まだ確かめていません。
  - RTX 20 シリーズは、int8（8 ビットの整数）の計算が遅い経路になります。MiniMax H3 が動くかどうかも、SageAttention が使えるかどうかも、確かめていません（SageAttention が使えなければ、標準の SDPA で動きます）。w4a8 の重み（下の「MiniMax H3 の重みの形式」）は、RTX 20 シリーズでは読み込みの時点で断ります（Settings には定型文が出ます。理由はアプリのフォルダの `logs\h3_worker_<日時>.log` に残ります）。
  - fp8 の重みは、RTX 40 シリーズ以降では fp8 のまま行列の計算をし、RTX 30 シリーズ以前では毎回 bf16（16 ビットの浮動小数点）に戻して計算します。戻すぶん、RTX 30 シリーズでは RTX 40 シリーズより遅くなります。w4a8 の重みは RTX 30 シリーズ以降で動きます。仕組みは [`Docs/MINIMAX_H3_DESIGN.md`](Docs/MINIMAX_H3_DESIGN.md) §5 です。
  - **高速化の Spark-H3**（§5 の「[Spark-H3](#spark-h3)」）は、作者が GPU の世代ごとに配っている部品を使うので、使える GPU が限られます。
    - RTX 40 シリーズ・RTX 30 シリーズ: 確認済みです。
    - RTX 50 シリーズ: 配布物があります。こちらでは確かめていません（作者は確認済みと書いています）。
    - それ以外（RTX 20 シリーズなど）: 配布物が無いので、使えません（MiniMax H3 そのものは使えます）。

attention の既定は SageAttention で、使えない環境では PyTorch の SDPA に切り替わります（§5）。xformers や flash-attn はインストールもしなければコードからも呼びません（16GB 環境で速度を主に決めているのは重みの転送であるため。仕様書 §5.4）。SageAttention に必要なパッケージは `setup.bat` が標準で入れるため、追加の作業は要りません（`sageattention` 2.2.0 と `triton-windows` 3.5.1.post24。後者は必要なコンパイラを同梱しているため、**Visual Studio の導入は不要**です）。MiniMax H3 の仮想環境に入れる SageAttention は、CUDA 13 系の torch に合わせたものを `install-MiniMaxH3.bat` が入れます。

#### 必要な空き容量の内訳

上の「ストレージ」欄の **約 50GB**（LTX 2.3 のみ）が、本プロジェクトで統一している必要容量の数字です。合計の正本はこの欄だけで、他の場所には数値を書き写しません。`setup.bat`（`scripts/setup.ps1`）が起動時に出す空き容量の案内・失敗時の案内は、この数字に余裕を足ししきい値として使っています。

中身は `models/`（モデル一式。フォルダの意味は下の「models フォルダの構成」を参照）＋ Python 環境（`.venv/` ＋ `.venv-engine/` ＋ `.venv-engine-ltx25/` ＋ 共有キャッシュ `.uv_cache/` ＋ `.python/`。3つの venv は `.uv_cache/` へのハードリンクで実体を共有するため、単純な足し算にはならず、キャッシュの再構築回数によっても変わります）＋ `tools/`（`uv` ＋ `ffmpeg`、約 0.4 GiB）です。**3つ目の仮想環境（`.venv-engine-ltx25`、LTX 2.5 用）は `install-LTX25.bat` ではなく `setup.bat` の時点で、選んだベースモデルに関わらず作られます**——この約 50GB にすでに含まれています。

> **この約 50GB に LTX 2.5 の重みは含まれていません。** LTX 2.5 は `setup.bat` ではなく `install-LTX25.bat` で別に導入するもので、上表の「ストレージ（ベースモデルを追加する場合）」＝追加で約 30GB を見てください（詳しくは下の「LTX 2.5 を追加する」）。

> **この約 50GB には、MiniMax H3 の重みも仮想環境も含まれていません。** MiniMax H3 は `install-MiniMaxH3.bat` で別に導入するもので、重みと一緒に専用の仮想環境（`.venv-engine-h3`）もこのバッチが作ります。この仮想環境は torch の版が他と違うため、上に書いたハードリンクによる共有が効かず、そのぶんがまるごと増えます。必要な容量は上表の「ストレージ（ベースモデルを追加する場合）」を見てください（詳しくは下の「MiniMax H3 を追加する」）。

> **ページファイル用の 60GB は、上の「ストレージ」欄の空きの代わりにはなりません。** ページファイルは別のドライブに置いていても構わない性質のもので（Windows の既定では C ドライブ）、用途もまったく別です。**両方**必要だと考えてください。たとえばこのフォルダを D ドライブへ置き、ページファイルが C ドライブにあるなら、D に約 50GB・C に 60GB の空きが要ります。

#### メインメモリとページファイル（最重要）

**実際に生死を分けるのはここです。** LTX 2.3 の推論では、Windows の「コミット」（プロセスが OS に確保を約束させた仮想メモリの総量。物理 RAM とページファイルの合計で裏打ちされる）が、物理メモリをはるかに超える量まで伸びます。開発機（メインメモリ 63.8GB ＋ ページファイル 48GB）で採取した実測値は次のとおりです。

| 時点 | コミット総量 | アイドル比 |
|------|--------------|-----------|
| アイドル（生成前） | 22.3GB | — |
| 生成ジョブ1のピーク | **70.1GB** | **+48GB** |
| 続けてジョブ2のピーク | 90.2GB | +68GB |
| 続けてジョブ3のピーク | 101.6GB | +79GB |

1回の生成でアイドル比 **+48GB**、さらに**連続して生成するとジョブごとに +12〜15GB ずつせり上がっていきます**（アプリを再起動すれば元に戻ります）。つまり **メインメモリ 32GB では物理メモリだけでは全く足りず、ページファイル（物理メモリが足りないときに中身をディスクへ退避させるための、ドライブ上の領域）が必須**です。設定は次のようにしてください。

- Windows のページファイル設定は **「システム管理サイズ」のままにする**（Windows の既定値。手動で固定サイズにしない）。
- ページファイルを置いているドライブに **60GB 以上の空き容量**を確保しておく。OS は足りなくなるとページファイルを
  自動的に広げますが、広げる先の空きが無いと失敗します。
- **ページファイルを無効化しない・小さな固定サイズにしない**。「SSD の寿命が心配」「メインメモリが潤沢だから要らない」
  といった理由で無効化・固定小サイズにしている環境では、**生成の途中でワーカープロセスがエラーメッセージを一切出さずに
  落ちます**。Python の例外もログも残らない（OS レベルのアクセス違反で即死するため）ので、この状態は原因究明が
  非常に困難です。「生成が途中で止まるのにログには何も出ていない」場合は、まずページファイルの設定を疑ってください。
  実測記録は [`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §8.8 にあります。

#### NVIDIA の「システム メモリ フォールバック」設定

**NVIDIA コントロールパネルの「CUDA - システム メモリ フォールバック ポリシー」は、既定（ドライバーの既定＝有効）のままにしておいてください。** これは VRAM（GPU が持つメモリ）が足りなくなったとき、あふれた分をメインメモリへ自動で逃がしてくれる仕組みです。これを「システム メモリ フォールバックを優先しない（Prefer No Sysmem Fallback）」へ変更しているとその逃げ道が無くなり、本来は**「遅くはなるけれど最後まで完走する」**種類の重い指定（長い尺に参照動画を組み合わせた生成など）が、`CUDA out of memory` というエラーでその場で失敗することがあります。アプリが生成前に出す「遅くなるおそれがあります」という警告も、この設定が既定のままであることを前提にした案内です。**生成が `CUDA out of memory` で止まるときは、まずこの設定が変更されていないか確認してください。**

### アプリ venv（`./.venv`, torch 無し）

> ここから先は**中で何が起きているかの説明**です。`setup.bat` が `scripts/install_ltx.ps1` を通じてほぼ同じことを自動で行うので、通常の利用では手で打つ必要はありません。

```powershell
# Python 本体もプロジェクト内に固定する（システムを汚さない）
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.python"

uv python install 3.12
uv venv --python 3.12 .venv
uv sync --extra dev   # テストも動かす場合。実行だけなら素の uv sync でよい
```

これで `.venv/`（アプリ仮想環境）と `.python/`（uv管理のPython 3.12）がプロジェクト内に作成されます。`pyproject.toml` / [`requirements.txt`](requirements.txt) には FastAPI 側の依存のみ定義しています（`torch` は含みません）。これだけで **モック backend** で API/UI/テストが動きます（GPU 不要）。

### エンジン venv（torch+cu128）と実モデル

実生成には、アプリ venv とは別に**エンジン系統ごとの venv**と GGUF/component モデル群が必要です。**分かれているのは、系統ごとに要求するパッケージのバージョンが同居できないためです**（LTX 2.3 と LTX 2.5 は `transformers` 4.57 と 5.x、MiniMax H3 は torch の版そのもの）。LTX の 2 つは `setup.bat` が自動で作るので、通常は意識する必要はありません。MiniMax H3 の venv は `install-MiniMaxH3.bat` が作ります（§1「MiniMax H3 を追加する」）。

| venv | 対象 | 依存の宣言（再構築に使うファイル） |
|------|------|------------------------------------|
| `./.venv-engine` | LTX 2.3（`engine/worker.py`） | [`engine/engine-venv-pyproject.toml`](engine/engine-venv-pyproject.toml)（`[tool.uv.sources]` に torch cu128 index と `ltx-core`/`ltx-pipelines`/`diffusers` の git rev を記載）＋ [`engine/venv-engine.freeze.txt`](engine/venv-engine.freeze.txt)（`name==version` の完全スナップショット） |
| `./.venv-engine-ltx25` | LTX 2.5（`engine25/worker.py`） | [`engine25/engine25-venv-pyproject.toml`](engine25/engine25-venv-pyproject.toml) ＋ [`engine25/venv-engine-ltx25.freeze.txt`](engine25/venv-engine-ltx25.freeze.txt)（同じ作法。公式 LTX-2 v1.2.0 ＋ `transformers` 5.x） |
| `./.venv-engine-h3` | MiniMax H3（`engine_h3/worker.py`）。任意導入 | [`engine_h3/engine_h3-venv-pyproject.toml`](engine_h3/engine_h3-venv-pyproject.toml)（手で作り直すときの仕様と、各版を選んだ理由）＋ [`engine_h3/venv-engine-h3.freeze.txt`](engine_h3/venv-engine-h3.freeze.txt)（版の正本。CUDA 13 系の torch） |

`.venv-engine` の provenance と再現手順の詳細は [`engine/VENDOR_NOTICE.md`](engine/VENDOR_NOTICE.md) を参照してください。

> **`setup.bat` を再実行したときのふるまい**: エンジン venv は「すでに存在するから飛ばす」のではなく、**ピン留めされた依存の内容が前回と変わっていないときだけ飛ばします**。freeze ファイルの依存の行（`名前==版`。コメント行は除く）と、`install_ltx.ps1` が持つ直接指定をまとめてハッシュにし、venv 内の `.nz-engine-state` に記録した前回の値と突き合わせる方式です（**エンジン venv はそれぞれ独立に判定されます**）。`git pull` で依存が変わっていれば自動で貼り直され、記録が無い場合（前回の導入が途中で中断した場合など）も貼り直しになります。「`git pull` のあとに `setup.bat` を再実行する」という更新手順は、この仕組みで成り立っています。**MiniMax H3 の venv も同じ方式で判定しますが、判定するのは `install-MiniMaxH3.bat` で、`setup.bat` ではありません**（§1「更新のしかた」）。

**必要なモデル**は `setup.bat` / `install_ltx.ps1` が自動でダウンロードします。**どのファイルがどこに要るかを宣言しているのは `config.yaml` ではなく「ベースモデル記述子」**＝`scripts/manifests/*.json` で、そこに書かれた相対パスは `config.yaml` の `model.models_dir`（既定 `./models`）を起点に解決されます。

| 要素 | 既定パス | 概算 | 役割 |
|------|----------|------|------|
| GGUF transformer (Q4_K_M) | `models/LTX23/Weights/LTX-2.3-22B-distilled-1.1-Q4_K_M.gguf` | ~17GB | 本番トランスフォーマー |
| GGUF Gemma (Q4_K_M) | `models/LTX23/TextEncoder/gemma-3-12b-it-Q4_K_M.gguf` | ~7.3GB | text encoder（GPU 推論・逐次オフロード） |
| component VAE / audio / text-projection | `models/LTX23/VAE/*.safetensors`（映像・音声 VAE と `prunavaed/` の枝刈りデコーダ）＋ `models/LTX23/TextEncoder/ltx-2.3_text_projection_bf16.safetensors` | ~3.9GB | 46GB モノリスを置換する小単体ファイル |
| spatial upsampler | `models/LTX23/Upscaler/ltx-2.3-spatial-upscaler-x2-1.1.safetensors` | ~0.95GB | 2段生成の x2 アップサンプラ |
| Gemma tokenizer dir (`gemma_root`) | `models/LTX23/TextEncoder/tokenizer/` | ~40MB | tokenizer/preprocessor のみ（`tokenizer.model` 等）。**重みは含まない** |
| IC-LoRA 2点 | `models/LTX23/IC-LoRA/{pixel-spatial-upscaler,union-control}/*.safetensors` | ~1.2GB | `config.yaml` の `ic_loras:` が登録するアダプタの実体（`pixel-spatial-upscaler-x2` と、同一の union-control ファイルを3つの名前で公開した `canny-control` / `pose-control` / `depth-control`） |
| IC-LoRA Deblur 1点 | `models/LTX23/IC-LoRA/deblur/ltx-2.3-22b-ic-lora-deblur-0.9.safetensors` | ~0.91GB | ピンぼけした動画をくっきりさせる `deblur` アダプタの実体（前処理を必要とせず、ぼけた参照動画をそのまま渡す） |
| IC-LoRA In-Outpainting 1点 | `models/LTX23/IC-LoRA/in-outpainting/ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors` | ~1.22GB | 動画のキャンバス拡張（Outpainting）で使う `in-outpainting` アダプタの実体 |
| DWPose 前処理器 2点 | `models/Preprocessors/DWPose/{yolox_l,dw-ll_ucoco_384_bs5}.torchscript.pt` | ~0.34GB | `pose-control` アダプタが参照動画から骨格を起こすときに使う姿勢推定モデル（`engine/preprocess/dwpose.py` が絶対パスで読む） |
| VDA 深度前処理器 2点 | `models/Preprocessors/VDA/video_depth_anything_vits.pth` ＋ `LICENSE` | ~0.12GB | `depth-control` アダプタが参照動画から深度マップ（手前と奥の距離を明暗で表した白黒映像）を起こすときに使う Video-Depth-Anything Small（`engine/preprocess/depth.py` が絶対パスで読む）。同梱の `LICENSE` は Apache-2.0 の全文で、この重みだけライセンスが異なるため必ず一緒に置かれる |

上記10要素はすべて、本プロジェクトが再ホストした3つの公開リポジトリ——[`Rootport/Nz-LTX23-weights`](https://huggingface.co/Rootport/Nz-LTX23-weights)（transformer・VAE・アップスケーラ・IC-LoRA・VDA）／[`Rootport/Nz-Gemma3-12B`](https://huggingface.co/Rootport/Nz-Gemma3-12B)（text encoder と tokenizer）／[`Rootport/Nz-DWPose`](https://huggingface.co/Rootport/Nz-DWPose)（姿勢推定）——から取得します。いずれも Public かつ非 Gated（ライセンス承諾の壁が無い）ため、**HuggingFace のアカウントもアクセストークンも一切必要ありません**。どのファイルをどこへ置くかは manifest（`scripts/manifests/*.json`）が決めており、リポジトリの中身はまず一時置き場（`models/.dl/`）へ落としてから上表の場所へ移します。一時置き場は成功するまで消さないので、途中で失敗しても再実行すればダウンロード済みの分は再取得されません。

インストールの最後に出る検証テーブルは、IC-LoRA・前処理器も含めて 1 ファイルずつ PASS/MISSING を表示します（**`setup.bat` が担当するのは LTX 2.3 と共用前処理器だけ**なので、この表に LTX 2.5・MiniMax H3 の行は出ません）。MISSING のまま気づかないと、Gradio UI の「制御アダプタ」には名前が出るのに、選んで生成すると 404 になる——という分かりにくい壊れ方をするため、あえて検証の対象に含めてあります。生成の中核として実際にロードされるモデルは合計 **~28GB**（28.15GiB）で、`install_ltx.ps1` はこれに IC-LoRA・前処理器・枝刈りデコーダを加えた **約 33GB（32.51GiB）** をダウンロードします。

backend の選択は `config.model.backend`（`auto`/`mock`/`real`）で行います。既定 `auto` は「そのエンジンの python・worker スクリプト・記述子が宣言するロード対象ファイルが全て存在」すれば **real**、無ければ **mock** です（`_real_available`）。**判定材料は選んでいるベースモデルのエンジン系統ごとに違います**。

| | LTX 2.3（エンジン系統 `ltx`） | LTX 2.5（エンジン系統 `ltx25`） | MiniMax H3（エンジン系統 `h3`） |
|---|---|---|---|
| python | `config.yaml` の `model.engine_python`（既定 `./.venv-engine/Scripts/python.exe`） | `config.yaml` の `model.engine_python_ltx25`（既定 `./.venv-engine-ltx25/Scripts/python.exe`） | `config.yaml` の `model.engine_python_h3`（既定 `./.venv-engine-h3/Scripts/python.exe`） |
| worker | `model.engine_dir`（既定 `./engine`）の `worker.py` | `./engine25/worker.py`（**設定項目は無く固定**。`engine25/` は本リポジトリ同梱のため置き場所の選択肢がありません） | `./engine_h3/worker.py`（LTX 2.5 と同じく**設定項目は無く固定**） |
| 重み | 記述子 `scripts/manifests/10-ltx23.json` の 4 カテゴリ＋固定ファイル 3 点 | 記述子 `scripts/manifests/20-ltx25.json` の 4 カテゴリ＋固定ファイル 1 点（空間アップスケーラのみ） | 記述子 `scripts/manifests/40-minimaxh3.json` の 4 カテゴリ＋tokenizer のフォルダ |
| 実装 | [`services/engines/ltx/adapter.py`](services/engines/ltx/adapter.py)（旧パス `services/ltx_runner.py` は再エクスポート用の薄い層です） | [`services/engines/ltx25/adapter.py`](services/engines/ltx25/adapter.py) | [`services/engines/h3/adapter.py`](services/engines/h3/adapter.py) |

### 追加の transformer（GGUF／量子化 safetensors）/ LoRA を配置する

**transformer GGUF**: `models/LTX23/Weights/`（LTX 2.5 なら `models/LTX25/Weights/`）**直下**に `.gguf` を置くだけで、ファイル名から自動認識され UI/API のドロップダウンに列挙されます。サブフォルダに入れても再帰スキャンで拾われます。**どこを・どの拡張子で・再帰するかを決めているのはベースモデル記述子**（`scripts/manifests/*.json` の `categories.transformer` の `scan` / `extensions` / `recursive`）で、スキャンを実行するのが [`services/model_registry.py`](services/model_registry.py) です。登録名はファイル名（拡張子除く）で、既定の登録名と衝突する場合は親フォルダ名が `親フォルダ名__ファイル名` の形で前置されます。`config.yaml` の編集は不要です（`model.transformers` への明示登録は、スキャンでは拾えないファイルを公開するための上書き用の代替手段です）。

選択は UI の「Models」設定タブのドロップダウン、または API `GET /models`（登録名の一覧確認）→ `POST /pipeline/load`（body `{"models": {"transformer": "<登録名>"}}`）で行います。選択が現在ロード中のものと異なる場合のみワーカーが再構築されます。

GGUF の要件: (1) KVメタデータに `config`（モデル設定のJSON文字列）が埋め込まれていること、(2) テンソル名が LTX ネイティブの生キーであること、(3) `embeddings_connector` 層が非量子化（F32/BF16）であること。これらを満たさない外部配布 GGUF はロードに失敗します（条件を満たすのは QuantStack 製、および自家製変換ツール `Nz-GGUF-Converter-LTX23` の出力）。量子化タイプは既定の Q4_K_M に加え Q6_K / Q8_0 にも対応します。読める量子化テンソルの型は Q4_K・Q5_K・Q6_K・Q8_0 の 4 つ（ほかに量子化されていない F16・BF16・F32 の層）で、それ以外の型（Q4_0・Q5_0・Q2_K・Q3_K・IQ 系など）を含む GGUF は、最初の生成でエラーになります（読めない層をゼロで埋めて続けることはしません）。

**fp8／int8 safetensors（LTX 2.3・LTX 2.5）**: CivitAI などで配布されている量子化 transformer の `.safetensors` も、**変換せずに `models/LTX23/Weights/`（LTX 2.5 なら `models/LTX25/Weights/`）へ置くだけで**、GGUF と同じドロップダウンに並びます。登録名の決まり方・選び方・API は上の GGUF と同じです。対応するのは fp8（重みを 8 ビットの浮動小数点で持つ形式）に加え、ComfyUI（画像・動画生成の定番 UI）が標準で読む 2 つの int8（8 ビットの整数）形式——`int8_tensorwise`（層ごとに倍率をスカラーか行ごとに持つ int8。多くはアダマール回転という前処理＝ConvRot を伴う）と `asym_w4a8_int8`（4 ビットの重みをコードブックで復元する方式）——です。**LTX 2.5 は Lightricks 公式が fp8 を配っていない**ので、fp8 で使えるのはコミュニティが変換したファイルです。

- **使える例**: 層ごとに倍率（`weight_scale`。量子化の値に掛けて元の重みへ戻す係数）が付いている fp8（Sulphur 2 の fp8・Lightricks 公式の fp8・Kijai 氏の配布物など）と、倍率の無い素の fp8／ComfyUI 標準の `int8_tensorwise`（倍率がスカラーでも行ごとでも、ConvRot ありでもなしでも）／`asym_w4a8_int8`／同じファイルの中で複数方式が混在するもの（REDGraft LTX 2.5 が該当。`int8_tensorwise`＋ConvRot と `asym_w4a8_int8` の混在）／量子化されていない F16・F32 の層（bf16 へ読み替えます）。1 つのファイルの中でこれらが混ざっていても構いません。VAE を含まない transformer だけのファイル、テンソル名の頭に `model.diffusion_model.` が付かないファイル、connector（テキスト埋め込みを transformer へ渡す部品）まで量子化したファイルも使えます。目安は「ComfyUI 標準の fp8／int8 系（上記）なら、ここでも置けば動く」です。
- **使えない例**: `nvfp4`・`mxfp8`・`convrot_w4a4` など対応外の量子化形式／量子化の印に `format` が無い旧 INT8-Fast 形式／`optimum-quanto`・SDNQ など他ライブラリの量子化（`config` が無い時点で断られます）／`asym_w4a8_int8` で codebook（復元用の対応表）が無いもの／`weight_correction` 等の余分な補助テンソルが付いたもの／倍率・補助テンソルの形が方式の決まりと違うもの／ヘッダの `__metadata__` に `config`（モデル設定の JSON）が無いもの（ComfyUI でも LTX として組めない形です）／置いたフォルダと世代が違うファイル（LTX 2.3 のフォルダに置いた LTX 2.5 のファイルなど。ヘッダの `model_version` で見分けます。この場合の detail は『ベースモデルに…を選んでください』の形です）／旧形式（`scaled_fp8`）／量子化を含まない bf16 のファイル（44 GB 級で、この機体では実用になりません）。これらを選ぶと、読み込みの前に 422 `MODEL_INCOMPATIBLE` で止まり、`detail` に「**量子化 safetensors の検査に不合格: **」で始まる 1 行で不合格の箇所が出ます。
- **同じ名前のファイル**: `X.gguf` と `X.safetensors` を同じフォルダに並べると、上の衝突の規則どおり、GGUF が `X`、safetensors が `Weights__X`（親フォルダ名つき）という登録名になります。
- **復元の仕方**: いずれの方式も forward（推論の順伝播）のたびに fp32 で計算してから bf16 へ戻します。ComfyUI 自身の int8 行列積（活性値側も量子化してから掛ける方式）は模倣していません——活性値の量子化と、それに伴う二重の丸めが無いぶん、数式の上ではこちらのほうが精度が高い側です。
- **VRAM の目安**: fp8 は GGUF より VRAM を一定量多く使い、VRAM の使用量（torch の割当ピーク）は LTX 2.3 で Q6_K 比 約 **+1.2 GiB**（別の日に測った Q4_K_M との比較では約 +1.7 GiB）、LTX 2.5 で公式 GGUF 比 約 **+2.1 GiB** でした。LTX 2.3 の増え方は、GPU に常駐させるブロックの重さの差から見込んだ値の約 2 倍で、ブロックの重さだけでは説明できません（実測は [`Docs/COMFORT_LIMIT_TABLE.md`](Docs/COMFORT_LIMIT_TABLE.md) 第13.3節）。**fp8 での快適上限の実測は [`Docs/COMFORT_LIMIT_TABLE.md`](Docs/COMFORT_LIMIT_TABLE.md) 第13節にあります**（GGUF より低いところで VRAM が溢れます。画面の快適上限マーカーは重みの種別〔4bit／8bit／Q6_K〕ごとの実測の線です。表は [`Docs/COMFORT_LIMIT_TABLE.md`](Docs/COMFORT_LIMIT_TABLE.md) 第 1 節）。**int8・w4a8 を同じプロセスで fp8 と並べた 1080p の実測（torch の割当ピークとコミットの最大）は [`Docs/COMFORT_LIMIT_TABLE.md`](Docs/COMFORT_LIMIT_TABLE.md) 第14.3節にあります（数値は一次記録の表3・表4）。`asym_w4a8_int8` は 4 ビット詰めのぶん GPU に常駐させるブロックがおよそ半分の重さですが、512×320 の実測では torch の割当ピークは int8・fp8 と同じでした（[`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §121.8）。**
- **コミット（仮想メモリ）の目安**: fp8 は Windows のコミットを Q6_K より約 15 GiB 多く使います（開発機では、LTX 2.3 の fp8 を加速の設定をすべて有効にして動かしたとき、最大で 110.59 GiB＝上限 113.82 GiB の約 97% に達し、快適上限の較正はそこで打ち切りました。[`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §119.4）。LTX 2.5 でも GGUF より増えます（数値は [`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §118.8）。ページファイルが小さい機体では、keep_resident と併用するとコミットの上限に当たることがあります（実測は [`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §117.8）。**int8・w4a8 の快適上限の較正結果は [`Docs/COMFORT_LIMIT_TABLE.md`](Docs/COMFORT_LIMIT_TABLE.md) 第14節にあります（いまの配信値は種別ごとの線として同書 第 1 節にまとめてあります）。**
- **`config.yaml` の `dit_cpu_load` は有効（既定の `true`）のままにしてください。** 無効にすると量子化された transformer を GPU 上で組むことになり必ずメモリが溢れるため、読み込みの時点でエラーにしています。
- **実機での確認**: LTX 2.3・LTX 2.5 の実在の int8 系の配布物（REDGraft の混在を含む）で、単発・スタイル LoRA・IC-LoRA・Chained・keep_resident の生成を確かめ、出来上がった動画も目で見て合格としています（記録は [`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §121）。確認したのは 5 本です（[`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §121.4）。それ以外の配布物は、標準形式なら通る設計ですが未検証です。

**MiniMax H3 は、ここまでの規則（GGUF・fp8／int8 safetensors）とは別の規則です。** `models/MiniMaxH3/Weights/` の `.safetensors` も同じように一覧へ並びます。<a id="h3-weight-formats"></a>**MiniMax H3 の重みの形式**: 読み込む前の検査で通るのは、枝刈り版（`install-MiniMaxH3.bat` が取得するものと同じ構造）の DiT で、量子化の形式が次の 3 つのものです。1 つのファイルに混ざっていても構いません。

- **int8 ConvRot**（ComfyUI の `int8_tensorwise`）: `install-MiniMaxH3.bat` が取得する公式の形式です。いちばん速く動きます。
- **fp8**（ComfyUI の `float8_e4m3fn`。Comfy-Org の `minimax_h3_fl2va_pruned_fp8_scaled` など）: ComfyUI で使っている fp8 の重みを、できるだけ同じ計算で再現します。int8 ConvRot より遅くなります。
- **w4a8**（重みを 4 ビット・入力を 8 ビットにして計算する形式。ComfyUI の `asym_w4a8_int8`。Kijai 氏の `minimax_h3_fl2va_pruned_w4a8_mixed` など）: 重みのファイルが小さくなります。RTX 30 シリーズ以降が必要です。快適上限の印との関係は §7.6「快適上限と速さ」です。

量子化の印（どの層がどの形式かを示す情報）を、層ごとではなくファイルの先頭にまとめて書いた古い書き方のファイルも読めます。int8 は ConvRot（回転の前処理）なしのものも読め、一部のブロックを BF16（量子化しない 16 ビットの浮動小数点）のまま残した int8 と、時刻による変調の層（adaln_proj）まで int8 にした int8 も読めます（開発機で完走を確かめたのは Sulphur-3 の `s3_raw_int8`・`Sulphur-3_Ref2VA-hybrid_mid_int8_convrot_keepB0-1-49` と `10Eros_Max_h3_8stepTURBO_beta7_int8HQ` です。[`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §221）。BF16 のブロックを含む重みは、block swap の置き場が約 2.2GB 増えるぶん VRAM を多く使います（快適上限の印も短い側に出ます。§7.6「快適上限と速さ」）。テキストエンコーダは、これまでどおり int8 ConvRot だけです。速さと VRAM の実測は [`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §211、GPU の世代による違いは上の「ハードウェア要件の詳細」の MiniMax H3 の項です。事前検査で使えないと分かったファイルを Settings で読み込もうとすると、「MiniMax H3 の重みファイルとして使えません」で始まる文が出ます。主に試してあるのは公式の配布物と、検証に使った第三者の fp8・w4a8 です。コミュニティ版のうち PinkCherry Hybrid は、置いて生成できた実績があります（動作の保証はありません）。それ以外の派生版の動作は保証していません（§7.6）。

**LoRA**: ここで言う LoRA は、利用者が自分で用意する**画風・キャラクター系（スタイル LoRA）**のことです。`config.yaml` の `ic_loras:` に登録済みの IC-LoRA（`pixel-spatial-upscaler-x2` / `canny-control` / `pose-control` / `depth-control` / `deblur` / `in-outpainting`、LTX 2.5 の `alpha-gen`〔`install-LTX25.bat` が取得〕）は `install_ltx.ps1` が自動取得するので、下記の手動配置の対象ではありません。**LoRA の置き場所は、LTX 2.3 と LTX 2.5 では共通です**——LTX 2.5 を選んでいるときも、`models/LTX23/StyleLoRA/` と `config.yaml` の `ic_loras:` に登録した同じファイルがそのまま使われます（効き方の違いは §7.1）。**MiniMax H3 は置き場所が別で、`models/MiniMaxH3/LoRA/` です**（下に書きます）。H3 を選ぶと、一覧にはこのフォルダの LoRA だけが並びます。H3 は IC-LoRA（参照動画による制御）には対応していません（§7.6）。

`models/LTX23/StyleLoRA/` に `.safetensors` を置くと自動認識されます（`GET /loras` で一覧確認、`POST /loras/reload` で明示再スキャン）。生成時は API の `loras: [{"name": ..., "strength": ...}]`、または操作パネル・Gradio UI のプロンプト内 `<lora:名前:強度>` 記法で適用します（強度は 0〜2。0 は適用しない）。**指定した値がそのまま効きます（ComfyUI と同じ数え方です）。** 音声側の適用強度だけを映像側と別に指定したい場合は `<lora:名前:映像の強度:音声の強度>` の第3引数（0〜2。音声側だけ 0＝適用しない、を指定できる）を使います。省略時は音声側も映像側の値に追従します（詳細は [`Docs/LORA_AUDIO_STRENGTH_WORKORDER.md`](Docs/LORA_AUDIO_STRENGTH_WORKORDER.md)）。`<lora:...>` タグを本文から取り除く際は、プロンプト全体の空白・改行・インデントを崩さない局所最小除去（MiniMax H3 の構造化プロンプト保護）を行います。**なお、Chained の個別プロンプトおよびネガティブプロンプトでは LoRA（`<lora:...>`）を指定できません**（LoRA は共通プロンプト側で指定してください。個別プロンプト・ネガティブプロンプト内に書かれた `<lora:...>` は適用されず本文から除去されます）。

**LTX 2.3／2.5 で読み込める書式は2つです。** ComfyUI 形式（`diffusion_model.` プレフィックス＋ `lora_A`/`lora_B`）と、**kohya 形式**（LoRA 学習ツール kohya-ss 系が出力する書式。`lora_down`/`lora_up` ＋ `alpha`）で、kohya 形式のファイルは読み込むときに自動で変換します（`alpha ÷ rank` の倍率もそこで重みへ畳み込みます）。ただし kohya 形式でも、**鍵がドットではなくアンダースコアでつながれているもの**（`lora_unet_…`）は読めません。**読めない書式のファイルを指定した生成は、422 `LORA_FORMAT_UNSUPPORTED` ではっきり断ります**——上記のアンダースコア連結の鍵に加えて、DoRA・LoHa・LoKr がこれに当たります。どちらの書式も量子化 GGUF モデルにそのまま適用できます（実行時加算方式のため、モデル側の量子化と衝突しません）。

**MiniMax H3 の LoRA（Style・Motion・Turbo など）**: `models/MiniMaxH3/LoRA/` に `.safetensors` を置くと、MiniMax H3 を選んでいるときの一覧（Inventory など）に並びます（`install-MiniMaxH3.bat` が空のフォルダと案内ファイルを作ります）。使い方は LTX と同じ `<lora:名前:強度>` で、同時に何本でも使えます。ステップ数と shift は自動では変わらないので、Turbo（少ないステップで生成するための蒸留 LoRA）を使うときは自分で減らしてください。

読める名前は、ComfyUI が読める形に合わせて **2 流儀**です。ドット区切り（`diffusion_model.…`。`lora_A`/`lora_B` または `lora_down`/`lora_up`）と、kohya のアンダースコア区切り（`lora_unet_blocks_0_attn_qkv_proj…`）の両方を読み、`.alpha` があればその分の倍率も掛けます。**H3 に写らない部分を含むファイル（DoRA・LoHa・LoKr、AdaLN などを狙うものなど）は、一覧に「非対応」と出ます。選んで生成することはできますが、効果が出ない可能性があります**（生成ボタンの下に黄色い注意文が出ます）。LoRA を足すと 1 ステップが少し遅くなります（実測は [`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §176）。設計は [`Docs/MINIMAX_H3_DESIGN.md`](Docs/MINIMAX_H3_DESIGN.md) §6.6 です。

**MiniMax H3 でも、映像と音声に別々の強度を付けられます。** LTX と同じく、書かなければ音声も映像と同じ強度になります。

- **音声だけ消す**（画風の LoRA で、声や環境音まで変えたくないとき）: 操作パネルで、プロンプト欄の下に LoRA ごとに並ぶ 🔊 を押します。もう一度押すと、映像と同じ強度に戻ります。`<lora:名前:1.0:0>` と手で書いても同じです。
- **映像だけ消す**（声の LoRA で、絵まで変えたくないとき）: タグを `<lora:名前:0:1.0>` と手で書きます。このタグで 🔊 を消して戻すと、音声も映像の 0 に合わせて効かなくなるので、数字を手で書き直してください。
- **限界**: H3 は映像と音声を互いに参照しながら作るので、片方を 0 にしても、間接の影響は残ります。LoRA を付けないときと同じ音や、同じ絵に戻るわけではありません（試した結果は [`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §290）。
- **サーバーを更新したら、プラグインも一緒に入れ替えてください**（§1「更新のしかた」の 3）。古いプラグインは、LoRA のカードを押したときに `<lora:名前:1.0:1.0>` と数字を 2 つ入れます。そのまま映像の強度だけを下げると、H3 では音声だけ 1.0 で効きます。前に書いたプロンプトに数字 2 つのタグが残っているときも同じなので、要らなければ 2 つ目の数字を消してください。

### models フォルダの構成

`models/` は「どのベースモデルのものか」を最上位で分ける構成になっています。置き場所がそのまま「このファイルは LTX 2.3 用です」という宣言になるため、ベースモデルが増えても、ファイルの中身を見分ける仕組みを足さずに並べていけます。**実際に `LTX23/` と `LTX25/` が並び、MiniMax H3 を足すと `MiniMaxH3/` が加わります。**

```
models/
├─ Preprocessors/            ベースモデルに依存しない前処理器（共用）
│   ├─ DWPose/               yolox_l.torchscript.pt, dw-ll_ucoco_384_bs5.torchscript.pt
│   └─ VDA/                  video_depth_anything_vits.pth（＋ LICENSE）
├─ LTX23/                    LTX 2.3 のためのファイル一式
    ├─ Weights/              transformer の GGUF（公式・自家変換とも）または量子化 safetensors（fp8／int8）。サブフォルダも再帰的に認識
    ├─ TextEncoder/          gemma-3-12b-it-Q4_K_M.gguf ＋ ltx-2.3_text_projection_bf16.safetensors
    │   └─ tokenizer/        tokenizer 一式（重みは含まない）
    ├─ VAE/                  映像 VAE・音声 VAE
    │   └─ prunavaed/        枝刈りデコーダ（PrunaVAED）
    ├─ Upscaler/             ltx-2.3-spatial-upscaler-x2-1.1.safetensors
    ├─ StyleLoRA/            利用者が用意する画風・キャラクター系 LoRA
    └─ IC-LoRA/              pixel-spatial-upscaler / union-control / deblur / in-outpainting
├─ LTX25/                    LTX 2.5 のためのファイル一式
    ├─ Weights/              transformer の GGUF または量子化 safetensors（fp8／int8）
    ├─ TextEncoder/          Gemma 4 の GGUF（tokenizer は GGUF の中に入っています）
    ├─ VAE/                  映像 VAE（畳み込みデコーダ版）・音声 VAE
    │   └─ diffvae/          拡散デコーダ版の映像 VAE（現在は使いません・退避先）
    ├─ Upscaler/             空間アップスケーラ
    └─ IC-LoRA/              alpha-gen（Alpha Gen 用。install-LTX25.bat が置く）
└─ MiniMaxH3/                MiniMax H3 のためのファイル一式（install-MiniMaxH3.bat が置く）
    ├─ Weights/              DiT（枝刈り版の safetensors。int8 ConvRot・fp8・w4a8）
    ├─ TextEncoder/          テキストエンコーダ（int8 ConvRot の safetensors）
    │   └─ qwen3vl_tokenizer/ tokenizer 一式（重みは含まない）
    ├─ VAE/                  映像 VAE・音声 VAE
    │   ├─ pi-H3/            高速化 pi-H3（v1.0・v1.5 の各 2 本。install-MiniMaxH3-pi-H3.bat が置く。動画VAE の一覧には出ない）
    │   └─ Sol/              高速化 Sol-H3-VAE の 1 本（動画VAE の一覧には出ない）
    ├─ LoRA/                 利用者が用意する LoRA（install-MiniMaxH3.bat が空のフォルダを作る）
    └─ LICENSE               MiniMax H3 のライセンスの写し
```

**LTX 2.5 の重みは、設計上 `setup.bat` の取得対象ではありません**（上の約33GBには含まれません）。`setup.bat` は Nz-Videomni 本体のインストーラで、「最初にお試しいただくAI」として LTX 2.3 だけを一緒に導入します。**別のベースモデルは、そのモデル専用のバッチファイルをダブルクリックして導入します**（下の「LTX 2.5 を追加する」「MiniMax H3 を追加する」）。

**古い構成のまま使っている場合**、`setup.bat` を再実行すると自動で新しい構成へ移ります。中身を**移動するだけ**（同じドライブ内なので数秒で終わり、再ダウンロードは発生しません）で、移動先に同名のファイルがある場合は上書きせずその場で止まります。自分で置いた LoRA・自家変換 GGUF・x4 アップスケーラーなども、対応表に無いものはそのまま持ち上がります。実行のたびに、何をどこへ移すかの一覧が画面に出て、1ファイル1行の記録が `logs\model_migration_日付_時刻.log` に残ります。`config.yaml` に対して行うのは、**旧構成のモデルパスの書き換え**と、**記述子へ移って読まれなくなった廃止済みキーの行の削除**の2種類だけで（どちらも実行前に `config.yaml.bak` を書き出します）、それ以外の設定値・コメント・空行には一切触れません。

> **元に戻したいとき**: 上の移行ログの `MOVE` 行は「移動元」「移動先」の順に並んだ表になっているので、ログを下から順に読み、各行の移動先を移動元へ戻す（PowerShell なら `Move-Item -LiteralPath models\<移動先> -Destination models\<移動元>`）だけで、移行前の配置に戻せます。`CONFIG` 行がある場合は `config.yaml.bak` を `config.yaml` へ戻してください。ただし、この作業は**古いコードへ戻す場合にだけ意味があります**（現在のコードは新しい構成のパスを見にいくため）。

### LTX 2.5 を追加する（`install-LTX25.bat`）

**先に `setup.bat` を済ませてください。** `install-LTX25.bat` は重みファイルを取ってくるだけのもので、Python 環境とダウンロード道具は `setup.bat` が用意します（済んでいないときは、その場でそう案内して止まります）。

準備ができたら、**リポジトリ直下の `install-LTX25.bat` をダブルクリックしてください。** 下表の 6 ファイルが `models/LTX25/` の下の各フォルダへ自動で置かれます。終わったら、画面上部のベースモデルの一覧から「LTX 2.5」を選べるようになります。**AviUtl2 で使う場合は AviUtl2 を再起動してください**（操作パネルを開いたままだと、未導入のままに見えます）。ブラウザの画面（Gradio UI）で使う場合は、ページを開き直してください。

- **ダウンロードの量はおよそ 26 GB**（必要な空き容量として上の「ハードウェア要件の詳細」に載せている約 30GB は、これに安全側の余裕を足した値）で、回線によっては1〜2時間かかります。途中でスリープしない設定にしておくと確実です（**バッチ自身も実行前に必要な空き容量を表示します**）。
- **揃っているファイルは取り直しません。** 途中で失敗しても、もう一度ダブルクリックすれば続きから再開します。`setup.bat` と続けて実行しても二重取得は起きません。
- 実行の記録は `logs\install_LTX25_<日時>.log` に残ります。うまくいかないときは、この記録を見てください。
- 検証に失敗したときは、**足りない 1 ファイルだけを消して**もう一度実行してください。`models\LTX25` をフォルダごと消さないでください（ご自身で置いた LoRA などが同居している場合、再取得できません）。
- **この導線は、まっさらな別のパソコンで、実際のダウンロードから生成まで通しで検証済みです。**

**LTX 2.5 のために取得して検証するファイルは 6 本です**（記述子 `scripts/manifests/20-ltx25.json` に載っているファイル。すべて `models/` からの相対パスです）。**下表はバッチが置く場所の内訳で、手で置きたい場合の対応表も兼ねています**——バッチを使わずに下記の公開リポジトリから手でダウンロードし、同じ場所へ同じファイル名で置いても、そのまま「導入済み」になります。ファイルごとの正確なサイズと SHA-256 は [`Docs/LTX25_RESEARCH_NOTES.md`](Docs/LTX25_RESEARCH_NOTES.md) 10節にあります。

| 役割 | 期待するパスとファイル名 | 取得元リポジトリ |
|------|--------------------------|------------------|
| transformer（本体） | `LTX25/Weights/LTX-2.5-22B-distilled-transformer.gguf` | [`Rootport/Nz-LTX25-weights`](https://huggingface.co/Rootport/Nz-LTX25-weights) |
| テキストエンコーダ（Gemma 4） | `LTX25/TextEncoder/LTX-2.5-gemma4-12b-text-encoder-Q4_K_M.gguf` | [`Rootport/Nz-Gemma4-12B-LTX25`](https://huggingface.co/Rootport/Nz-Gemma4-12B-LTX25) |
| 映像 VAE（畳み込みデコーダ版） | `LTX25/VAE/ltx-2.5-video-vae-conv-bf16.safetensors` | [`Rootport/Nz-LTX25-weights`](https://huggingface.co/Rootport/Nz-LTX25-weights) |
| 音声 VAE | `LTX25/VAE/ltx-2.5-audio-vae-bf16.safetensors` | [`Rootport/Nz-LTX25-weights`](https://huggingface.co/Rootport/Nz-LTX25-weights) |
| 空間アップスケーラ | `LTX25/Upscaler/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` | [`Rootport/Nz-LTX25-weights`](https://huggingface.co/Rootport/Nz-LTX25-weights) |
| Alpha Gen 用 IC-LoRA | `LTX25/IC-LoRA/alpha-gen/ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors` | [`Rootport/Nz-LTX25-weights`](https://huggingface.co/Rootport/Nz-LTX25-weights) |

**どちらのリポジトリも Public かつ非 Gated** なので、HuggingFace のアカウントもアクセストークンも要りません。リポジトリ内のフォルダ名（`Weights/` ・ `TextEncoder/` ・ `VAE/` ・ `Upscaler/` ・ `IC-LoRA/`）は上表のフォルダ名とそのまま対応しているので、ダウンロードしたファイルを同じ名前のフォルダへ入れるだけで済みます。テキストエンコーダだけリポジトリが分かれているのは、基になったモデル（Gemma 4）のライセンスが異なるためです。各フォルダには `put_〇〇_here.txt` という案内ファイルが1つ入っていて、ファイル名がそのまま「ここに置ける形式」の掲示になっています（この案内ファイル自体はモデルの読み込み対象になりません）。

> **`install-LTX25.bat` を実行するまで、LTX 2.5 は「選べるが未導入」として画面に出ます。** LTX 2.3 だけを使うぶんには何の影響もありません。テキストエンコーダのトークナイザは GGUF の中に入っているので別途置く必要はありません。**隣にできる `*.assets.safetensors` は、バックエンドが初回のモデル読み込み時に GGUF の中身から自動で作るもの**なので、ダウンロードする必要はありませんし、消しても次回に作り直されます。

### MiniMax H3 を追加する（`install-MiniMaxH3.bat`）

**MiniMax H3 は、映像と音声を 1 つのモデルで同時に作る、3 つ目のベースモデルです（α版）。** α版で使える範囲と制限は §7.6 にまとめてあります。導入の前に、上の「ハードウェア要件の詳細」にある MiniMax H3 の条件（NVIDIA ドライバ R580 以上・RTX 20 シリーズ以降・メインメモリ 64GB 推奨・追加で約 82GB の空き容量）を確かめてください。

**ドライバの版は、バッチが確かめてくれません。** 先にコマンドプロンプトで `nvidia-smi` と入力して実行し、表示の右上にある `Driver Version` が 580 以上であることを確かめてください（古いドライバのままだと、ダウンロードと準備が全部終わったあと、生成の時点で初めて止まります）。

**先に最新版へ更新し、`setup.bat` を済ませてください。** 古い版には `install-MiniMaxH3.bat` そのものがありません。§1「更新のしかた」の手順（`git pull` → `setup.bat` → AviUtl2 から使う場合は `AviUtl2-Plugin\NzVideomni.aux2` のドロップし直し）を済ませてから進んでください。操作パネルが古いままだと、MiniMax H3 を選べても規則に合わない値が送られて生成が止まります。`install-MiniMaxH3.bat` は、アプリの Python 環境とダウンロード道具を `setup.bat` が用意した前提で動きます（済んでいないときは、その場でそう案内して止まります）。

**実行する前に、下の「[ライセンス](#ライセンス)」の MiniMax H3 の段落を読み、利用できる地域と条件に当てはまることを確かめてください。** バッチも取得の前にライセンスの注意と本文の URL を表示しますが、何かを入力する必要はなく、そのまま次へ進みます（止めたいときは黒い画面を閉じれば止まります）。ただし、高速化 pi-H3 を入れる `install-MiniMaxH3-pi-H3.bat` だけは、最初に版の番号を入力します（下の「[pi-H3 を追加する](#install-pi-h3)」）。

準備ができたら、**リポジトリ直下の `install-MiniMaxH3.bat` をダブルクリックしてください。** LTX 2.5 のバッチと違い、**MiniMax H3 専用の Python 環境（`./.venv-engine-h3`、CUDA 13 系の torch）もこのバッチが作ります**。そのあと下表のファイルが `models/MiniMaxH3/` の下の各フォルダへ置かれます。終わったら、画面上部のベースモデルの一覧から「MiniMax H3」を選べるようになります。**AviUtl2 で使う場合は AviUtl2 を再起動してください**（操作パネルを開いたままだと、未導入のままに見えます）。ブラウザの画面（Gradio UI）で使う場合は、ページを開き直してください。高速化 pi-H3 は、このバッチでは入りません。使うときは、このあとで `install-MiniMaxH3-pi-H3.bat` を実行してください（下の「[pi-H3 を追加する](#install-pi-h3)」）。

- **ダウンロードの量は、重みだけでおよそ 77GB**（FL2VA 版と Ref2VA 版の DiT と、高速化 Sol-H3-VAE の 1 本〔約 2.0GB〕を含みます。高速化 pi-H3 は含みません。1GB＝10 億バイトで数えた値）あり、ほかに仮想環境のためのパッケージも取得します。回線によっては数時間かかります。途中でスリープしない設定にしておくと確実です。バッチ自身も実行前に「必要: 約 ○ GB」と空き容量の目安を表示します。この数は、重みの大きさに余裕を見込んで切り上げた安全側の目安なので、ここに書いた 77GB より大きい数になります。ただし重みの分だけで、仮想環境の分は含まないので、空き容量は上表の「追加で約 82GB」を目安にしてください。画面の「取得するファイル」の数は tokenizer のフォルダを 1 つと数えるので、下表のファイル数より少なく出ます。
- **揃っているものは取り直しません。** 仮想環境も重みも、揃っていれば飛ばします。途中で失敗しても、もう一度ダブルクリックすれば続きから再開します。
- 実行の記録は `logs\install_MiniMaxH3_<日時>.log` に残ります。うまくいかないときは、この記録を見てください。
- **DiT（FL2VA 版と Ref2VA 版）は、取得の直後に SHA-256（ファイルの指紋）を確かめます**（1 本あたり数分かかることがあります。Sol-H3-VAE の 1 本は大きさだけを確かめ、SHA-256 は確かめません）。「SHA-256 が記述子の値と一致しません」という警告が出ても、インストールは失敗ではなく、生成もできます。取得元のファイルが更新されたなどの理由で指紋が変わったという意味で、その重みを読み込んだときに、操作パネルの FL2VA／Ref2VA の注意（§7.6 の「参照素材からの生成（Ref2VA）」）が出なくなるだけです。警告は最後にもう一度まとめて表示されます。
- 検証の表で MISSING と出て終わったときは、**MISSING と出た行のファイルを 1 つだけ消して**（tokenizer の行なら、そのフォルダの中身を消して）もう一度実行してください。`models\MiniMaxH3` をフォルダごと消さないでください。**MISSING の表が出ないまま止まったとき**（Python 環境の構築やダウンロードの途中で止まったとき）は、**何も消さずに**もう一度実行してください。
- **`git pull` と `setup.bat` による更新では、MiniMax H3 の仮想環境は当て直されません。** 更新で H3 の依存が変わったときは、このバッチをもう一度実行してください（§1「更新のしかた」）。
- **高速化の Spark-H3 の部品も、このバッチが入れます**（§5 の「[Spark-H3](#spark-h3)」）。仮想環境を整えたあとに GPU の世代を調べ、合う部品を 1 つ、作者の GitHub の Releases から直接取得して入れます（ZIP 1 つで約 9〜18MB。本プロジェクトは再ホストしていません）。
  - **すでに MiniMax H3 を入れている場合は、`install-MiniMaxH3.bat` をもう一度実行してください。** 揃っている仮想環境と重みは飛ばし、Spark-H3 の部品だけが足されます。
  - 取得した ZIP の SHA-256 が記録の値と違うときは、注意文が出ますが、導入はそのまま進みます（注意文は最後にもう一度まとめて表示されます）。
  - 部品が無い世代の GPU、CUDA が使えないとき、取得に失敗したときは、その旨を表示して、部品を入れずに先へ進みます。MiniMax H3 そのものは、そのまま使えます。
  - GPU を別の世代のものに入れ替えたときは、もう一度実行すると、合う部品に入れ替わります。

**MiniMax H3 のために取得して検証するファイルは下表のとおりです**（記述子 `scripts/manifests/40-minimaxh3.json` に載っているファイル。すべて `models/` からの相対パスです）。**下表はバッチが置く場所の内訳で、手で置きたい場合の対応表も兼ねています**——ただし公開元のリポジトリ内のフォルダ名（`diffusion_models/`・`text_encoders/`・`vae/`・`FL2VA/text_encoder/`）は下表のフォルダ名と違うので、置く場所は下表に合わせてください。**仮想環境はバッチでしか作れないので、重みを手で置いた場合も `install-MiniMaxH3.bat` を一度実行してください**（揃っている重みは取り直しません）。バッチが取得する DiT は int8 ConvRot です。fp8 や w4a8 の DiT は自分で用意して `MiniMaxH3/Weights/` に置けば、一覧に並んで選べます（§1 の「[MiniMax H3 の重みの形式](#h3-weight-formats)」）。

| 役割 | 期待するパスとファイル名 | 取得元リポジトリ |
|------|--------------------------|------------------|
| DiT（本体。枝刈り版の int8 ConvRot） | `MiniMaxH3/Weights/minimax_h3_fl2va_pruned_int8_convrot.safetensors` | [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3) |
| DiT（参照素材からの生成（Ref2VA）用。Settings で選んで読み込む） | `MiniMaxH3/Weights/minimax_h3_ref2va_pruned_int8_convrot.safetensors` | [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3) |
| テキストエンコーダ（Qwen3-VL-32B の int8 ConvRot） | `MiniMaxH3/TextEncoder/qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3) |
| 映像 VAE | `MiniMaxH3/VAE/minimax_h3_video_vae_fp16.safetensors` | [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3) |
| 音声 VAE | `MiniMaxH3/VAE/minimax_h3_audio_vae_fp32.safetensors` | [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3) |
| tokenizer 一式（6 ファイル。重みは含まない） | `MiniMaxH3/TextEncoder/qwen3vl_tokenizer/` の `config.json`・`merges.txt`・`preprocessor_config.json`・`tokenizer.json`・`tokenizer_config.json`・`vocab.json` | [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3)（リポジトリ内の `FL2VA/text_encoder/` から、この 6 ファイルだけ） |
| ライセンスの写し | `MiniMaxH3/LICENSE` | [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) |
| 高速化 Sol-H3-VAE（INT8 ConvRot 版。§5 の「[Sol-H3-VAE](#sol-h3-vae)」） | `MiniMaxH3/VAE/Sol/minimax_h3_sol_vae_int8_convrot.safetensors` | [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3)（リポジトリ内の `vae/` から、この 1 ファイルだけ） |

**Comfy-Org と MiniMaxAI の 2 つのリポジトリは Public かつ非 Gated** なので、HuggingFace のアカウントもアクセストークンも要りません。**本プロジェクトは MiniMax H3 の重みも、Sol-H3-VAE の重みも再ホストしていません。** ライセンスに利用できる地域の条項があるため、重みは公開元（ComfyUI の開発元の Comfy-Org と、モデルの開発元の MiniMaxAI）のリポジトリから、お使いのパソコンが直接取得します。**MiniMax H3 のライセンスは、本プロジェクト（Apache-2.0）とも LTX とも違います。使う前に必ず下の「[ライセンス](#ライセンス)」の MiniMax H3 の段落を読んでください。**

> **`install-MiniMaxH3.bat` を実行するまで、MiniMax H3 は「選べるが未導入」として画面に出ます。** LTX 2.3・LTX 2.5 だけを使うぶんには何の影響もありません。

#### <a id="install-pi-h3"></a>pi-H3 を追加する（`install-MiniMaxH3-pi-H3.bat`）

**高速化 pi-H3（§5 の「[pi-H3](#pi-h3)」）の重みは、専用の `install-MiniMaxH3-pi-H3.bat` で足します。** 先に `install-MiniMaxH3.bat` を済ませてください（MiniMax H3 の Python 環境と重みのフォルダが無いときは、その場でそう案内して止まります）。pi-H3 には v1.0 と v1.5 の 2 つの版があり、両方を並べて置けます。

- **このバッチは、最初に版の番号を入力します。** ダブルクリックすると「インストールする pi-H3 のバージョンを選んでください。」と出るので、`1`（Ver 1.0）か `2`（Ver 1.5）を入力して Enter を押してください。ほかの入力では聞き直します。やめたいときは Ctrl+C を押してください（何も変わりません）。
- **1 回の実行で入るのは 1 つの版です。** 両方を使うときは、もう一度実行して、もう一方の番号を選んでください。揃っている版を選んだときは、取り直さずに終わります。
- **ダウンロードの量は、版ごとに約 4.4GB**（4 ステップ用と 2 ステップ用の 2 本）です。取得のあとは大きさだけを確かめ、SHA-256 は確かめません。
- 実行の記録は `logs\install_MiniMaxH3-pi-H3-v1.0_<日時>.log`（v1.5 なら `-v1.5`）に残ります。
- 取得の前に、ライセンスの注意と本文の URL（[`Lakonik/pi-H3` の `LICENSE.md`](https://huggingface.co/Lakonik/pi-H3/blob/main/LICENSE.md)）を表示します。pi-H3 は MiniMax H3 Community License の下の派生物として公開されていて、利用できる地域は MiniMax H3 と同じです（同意の入力は求めません）。

| 役割 | 期待するパスとファイル名 | 取得元リポジトリ |
|------|--------------------------|------------------|
| pi-H3 v1.0（4 ステップ用） | `MiniMaxH3/VAE/pi-H3/pi_h3_4step_dwd_adapter_int8_convrot.safetensors` | [`Lakonik/pi-H3`](https://huggingface.co/Lakonik/pi-H3) |
| pi-H3 v1.0（2 ステップ用） | `MiniMaxH3/VAE/pi-H3/pi_h3_2step_dwd_adapter_int8_convrot.safetensors` | [`Lakonik/pi-H3`](https://huggingface.co/Lakonik/pi-H3) |
| pi-H3 v1.5（4 ステップ用） | `MiniMaxH3/VAE/pi-H3/pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors` | [`Lakonik/pi-H3`](https://huggingface.co/Lakonik/pi-H3) |
| pi-H3 v1.5（2 ステップ用） | `MiniMaxH3/VAE/pi-H3/pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors` | [`Lakonik/pi-H3`](https://huggingface.co/Lakonik/pi-H3) |

記述子は `scripts/manifests/41-minimaxh3-pih3-v10.json`（v1.0）と `42-minimaxh3-pih3-v15.json`（v1.5）です。4 本とも、公開元のリポジトリの最上位にあるファイルで、手で置く場合は上表の場所へ同じファイル名で置いてください。**本プロジェクトは pi-H3 の重みを再ホストしていません。** 重みは配布元の `Lakonik/pi-H3` から、お使いのパソコンが直接取得します。

### 物体追尾を追加する（`install-UETrack.bat`）

**先に `setup.bat` を済ませてください。** `install-UETrack.bat` は追尾用の環境と重みを足すだけのもので、Python 環境とダウンロード道具は `setup.bat` が用意します（済んでいないときは、その場でそう案内して止まります）。

**物体追尾は、タイムラインに置いた部分フィルタ（画面の一部だけに効果を掛けるフィルタ）の枠を、被写体に合わせて自動で動かす機能です。** モザイクやぼかしを人物や物体に追従させたいときに使います。**これは動画を作る機能ではなく、既にタイムラインにあるオブジェクトの値を書き換える機能**なので、どのベースモデルを選んでいるかとは関係がありません。

準備ができたら、**リポジトリ直下の `install-UETrack.bat` をダブルクリックしてください。** 追尾専用の Python 環境（`./.venv-utils`、CPU 版の torch）が作られ、追跡AIの重み 1 ファイルが [`Rootport/Nz-UETrack`](https://huggingface.co/Rootport/Nz-UETrack) から `models/UETrack/` へ置かれます。

- **ダウンロードの量はおよそ 107MB** です（重みの本体だけを抜き出したファイルで、公開元の配布物より小さくなっています）。
- **任意導入です。** 入れなくても動画生成には何の影響もありません。既存の Python 環境（アプリと動画生成のエンジン）には一切触れないので、動いているインストールを壊すこともありません。
- **入れていないときは、操作パネルの追尾の設定が灰色になり、その場で `install-UETrack.bat` の実行を案内します。**

**使い方**: AviUtl2 のタイムラインで、追いかけたい映像の**下の段**に部分フィルタを置き、プレビューを見ながら枠を被写体に合わせます。その部分フィルタを右クリックして「🎯 部分フィルタ」→「🎯 物体追尾」を選ぶと、操作パネルが Toolbox タブに切り替わって追尾が始まります。部分フィルタを選んだまま、操作パネルの Toolbox タブの「Tracking」サブタブにある「🎯 追尾を開始」を押しても同じです。終わると部分フィルタの先頭から末尾まで枠に中間点が打たれているので、あとはモザイクでもぼかしでも好きな効果を足してください。**追尾は枠を動かすだけで、効果の種類には関与しません。**

**設計・設定項目・制限の詳細は [`Docs/OBJECT_TRACKING_DESIGN.md`](Docs/OBJECT_TRACKING_DESIGN.md) が正本です。**

### Inpainting（部分フィルタの枠の内側だけを描き替える）

**AviUtl2 の部分フィルタ（画面の一部だけに効果を掛けるフィルタ）の枠の内側だけを、動画生成モデルで描き替える機能です。** マスク（描き替える範囲を示す白黒の動画）はプラグインが部分フィルタから自動で描き、利用者に見せることはありません。

**使い方**: 部分フィルタを対象に合わせて置きます（追尾済みでも、手で中間点を打っても構いません）→ その部分フィルタを右クリックして「🎯 部分フィルタ」→「🖌 Inpainting のマスクに使う」を選ぶ → 描き替えたい動画のリボンを右クリックして「🎬 動画」→「🎬 Inpaintingする」を選ぶ（**順不同**）→ Edit タブの Inpainting でプロンプト・フレーム数・「マスク周囲ののりしろ」を確認して Generate → 完成した動画は、対象の動画の上に重ねて配置されます。

- **部分フィルタは、被写体の全体を影や反射まで含めて広めに覆ってください。**
- **消したいときは、代わりに描いてほしいものを肯定形で書いてください**（例:「空の芝生」）。否定の指示は効きません。
- **プロジェクトの解像度と、対象の動画の解像度を一致させてください。**

**使うアダプタは、画角拡張（Outpainting）と同じ In-Outpainting IC-LoRA です。** 追加の導入は要りません。**LTX 2.3 でも LTX 2.5 でも使えます。** MiniMax H3 でも使えます（IC-LoRA は使いません。違いは §7.6 の「[部分の描き直し（Inpainting）](#limit-h3)」）。

設計の詳細は [`Docs/INPAINTING_DESIGN.md`](Docs/INPAINTING_DESIGN.md) が正本です。

### Alpha Gen（動画から透過用の白黒マット動画を作る）

**普通の動画から、同じ大きさ・同じフレーム数の白黒のマット動画（白＝不透明・黒＝透明・灰＝半透明を明るさで表した動画）を作る機能です。LTX 2.5 専用です。** できたマットは、ジョブカードのボタンで背景を抜いた動画（ProRes 4444 の MOV・音声つき）やクロマキー用に一色で塗りつぶした動画にして、タイムラインへ置いたり保存したりできます（マットに当てる閾値はカードのスライダーで調整できます）。

**使い方**: 操作パネルの Edit タブの「Alpha Gen」サブタブで元動画を渡し、生成します。渡し方は 3 つで、タイムラインの動画を右クリックして「🎬 動画」→「🎬 背景透過 (Alpha Gen) (LTX 2.5)」を選ぶ（再生位置から）・パネルへドラッグ＆ドロップする（冒頭から）・📁 でファイルを選ぶ（冒頭から）のどれかです。マットは元動画の fps のまま作ります。Gradio UI では「Edit（LTX）」タブの Alpha Gen で作れます（§5 の「[Gradio UI](#gradio-ui-ltx)」）。

可変フレームレートの動画や、回転情報つきの動画（スマートフォンの縦動画など）は、途中で失敗したり、できた動画の向きが AviUtl2 での表示と違ったりすることがあります。そのときは、固定フレームレートで、回転を反映した動画に変換してから使ってください。

**使う LoRA**: Lightricks の Alpha Gen 用 IC-LoRA を、`config.yaml` の `model.ic_loras` の `alpha-gen` が指す場所に置きます（置き場所と書き方の正本は [`config.yaml.example`](config.yaml.example) の `alpha-gen` の行）。LoRA は `install-LTX25.bat` が他の LTX 2.5 のファイルと一緒に `models/LTX25/IC-LoRA/alpha-gen/` へ置きます（取得元は `Rootport/Nz-LTX25-weights`）。すでに LTX 2.5 を導入済みの方は、`install-LTX25.bat` をもう一度ダブルクリックすると、この LoRA だけを取りに行きます。

**`config.yaml` に `alpha-gen` の行が無い場合**（`config.yaml` の `model.ic_loras` の中に `alpha-gen:` の行が見当たらないとき。`config.yaml` を、Alpha Gen が加わる前の版の本プロジェクトで作った場合がこれに当たります）、LoRA が置かれていても、Alpha Gen の生成は `LORA_NOT_FOUND`（known adapters: […]）という 404 で止まります。`setup.bat` や `run.bat` を実行し直しても、既にある `config.yaml` には行を足しません。次のどちらかで直してください。

1. `config.yaml` の `model.ic_loras:` の中に、他の行と同じ字下げで次の 1 行を足す。
   `alpha-gen: "./models/LTX25/IC-LoRA/alpha-gen/ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors"`

   足したら、サーバー（`run.bat` の窓）を閉じて `run.bat` で起動し直してください。
2. サーバーを閉じ、`config.yaml` を別の名前に変えてから `run.bat` を起動し直す（`config.yaml.example` から作り直されます。ご自身で書き換えた設定があれば、古いファイルから手で戻してください）。

設計の詳細は [`Docs/ALPHAGEN_DESIGN.md`](Docs/ALPHAGEN_DESIGN.md) が正本です。

---

## 2. 起動

**通常は `run.bat` をダブルクリックしてください。** 起動が終わると、黒い画面に囲み枠つきで `http://127.0.0.1:18620/ui` のようなアドレスが表示されるので、それをブラウザで開きます（このアドレスを表示するのは `main.py` の起動バナーで、そこが表示の正本です）。止めるときは、その画面を × ボタンで閉じてください。

`run.bat` は、リポジトリ直下の `run.ps1` を実行ポリシーの制約を受けない形で呼び出すだけの薄いラッパーです。`run.ps1` は残っており、PowerShell から直接実行することもできます（引数はどちらからでも同じように渡せます）。

```powershell
# 起動スクリプト（環境変数設定 → tools/ を PATH の先頭へ → アプリ venv → main.py 起動 を一括）
./run.ps1

# もしくは直接（環境変数と PATH は自分で用意することになります）
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.python"
.\.venv\Scripts\python.exe main.py
```

**GPU のメモリまわりの環境変数は、設定する必要はありません**（`PYTORCH_CUDA_ALLOC_CONF` の `expandable_segments:True` は Windows では効かないため、プロジェクトのどこからも設定していません）。メモリの断片化への対策は、実際に断片化が起きる場所——生成の直前と、モデルの部品を GPU へ出し入れする仕組み——で行っています。

`run.ps1` は **アプリ**（`./.venv` の `main.py`）を起動します。real backend が選ばれると、アプリが、選ばれているモデルに対応する worker を subprocess として自動 spawn します（手動起動は不要）。起動を軽く保つため、**依存の再同期（`uv sync` など）は行いません**。`git pull` のあとは `setup.bat` を実行してください（§1「更新のしかた」）。なお `.venv` がまだ無い場合は、その旨を表示して終了します（自動では作りません。`.venv` だけ作ってもモデルもエンジン環境も無く、実生成はできないためです）。

起動後:
- UI: <http://127.0.0.1:18620/ui>
- API docs (Swagger): <http://127.0.0.1:18620/docs>
- Status: <http://127.0.0.1:18620/api/v1/status>

### CLI オプション

| オプション | 説明 |
|-----------|------|
| `--listen` | `0.0.0.0` にバインド（家庭内LAN公開。インターネット公開は非対応） |
| `--port <n>` | ポート変更（デフォルト 18620） |
| `--api-key <key>` | `Authorization: Bearer <key>` を要求 |
| `--allow-all-cors` | CORS 全許可（既定は localhost のみ） |
| `--config <path>` | `config.yaml` のパス指定 |
| `--te-offload` / `--no-te-offload` | Gemma text-encode の逐次 per-layer CPU オフロード（既定 ON） |
| `--dit-cpu-load` / `--no-dit-cpu-load` | DiT(transformer) を CPU 構築しブロックを GPU へストリーム（既定 ON。無効化するとロード時 ~16.9GB GPU スパイクが復活） |

```powershell
./run.ps1 --listen --port 19000
```

`run.bat` に渡した引数もそのまま `run.ps1` へ届きます（`run.bat --port 19000` のように使えます）。

---

## 3. アーキテクチャ

**2プロセス分離**（凍結 API 層 + 実エンジン worker）です。**worker は選んでいるベースモデルのエンジン系統によって中身が入れ替わります**（同時に生きているのは常に1つ）。

```text
[Gradio /ui]──HTTP──┐
                    ▼
┌───────────────────────────────────────────────┐
│  FastAPI アプリ (./.venv, torch 無し)          │
│   api/ ・ services/ ・ gradio_ui/ ・ mcp_server/│
│   services/engines/<系統>/adapter.py            │
│        ├─ _MockBackend (合成クリップ・GPU不要)  │
│        └─ _RealBackend ── subprocess.Popen ──┐ │
└──────────────────────────────────────────────┼─┘
                                                │ JSON-lines (@@LTX@@ frames)
                                                ▼ stdin/stdout
   ┌─────────────────────────────┬─────────────────────────────┐
   │ LTX 2.3 の worker（系統 ltx）│ LTX 2.5 の worker（系統 ltx25）│
   │  ./.venv-engine             │  ./.venv-engine-ltx25        │
   │  python -m engine.worker    │  python -m engine25.worker   │
   └─────────────────────────────┴─────────────────────────────┘
   ┌─────────────────────────────┐
   │ MiniMax H3 の worker（系統 h3）│
   │  ./.venv-engine-h3          │
   │  python -m engine_h3.worker │
   └─────────────────────────────┘

   ┌──────────────────────────────────────────────────────────┐
   │ ユーティリティワーカー（物体追尾・任意導入）               │
   │  ./.venv-utils ／ python -m tracking.worker               │
   │  CPU のみ・生成とは独立に常駐（GPU も outputs も使わない） │
   └──────────────────────────────────────────────────────────┘
```

- **`engine/`（LTX 2.3）と `engine25/`（LTX 2.5）はどちらも first-party**（project root 直下・git 追跡）で、由来と provenance は [`engine/VENDOR_NOTICE.md`](engine/VENDOR_NOTICE.md) にあります。上流参照用の `vendor/LTX-2` は温存しています。**`engine_h3/`（MiniMax H3）も同じく project root 直下・git 追跡**で、設計の正本は [`Docs/MINIMAX_H3_DESIGN.md`](Docs/MINIMAX_H3_DESIGN.md) です。
- **プロトコル**: アプリは real backend でも torch/LTX を import しません。`_RealBackend` がそのエンジンの python で worker を常駐起動し、`{"op":"load",...}` → `@@LTX@@{"event":"ready"}` → `{"op":"generate",...}` → `@@LTX@@{"event":"done",...}` と往復します。worker がモデルを **1度だけ**構築してジョブを使い回し、mp4 は worker が直接ディスクへ書きます（制御 JSON のみパイプを渡る）。**この受け答えの作法はどの系統でも共通**で、違うのは起動する python とモジュール、ロードペイロードの項目名、そしてワーカーログの名前だけです。
- **16GB 技術**: GGUF Q4_K_M transformer + block-swap（GPU 常駐 8 ブロック）+ GGUF Gemma の逐次 per-layer CPU オフロード（`--te-offload`）+ DiT の CPU 構築（`--dit-cpu-load`）+ VAE タイリング + component-file 経路。512×320 で peak_vram ~9.2GB、720p（1280×768→crop）実証済みです（内部の詳細は仕様書 §9「低VRAM戦略」）。
- **モック backend** は `./.venv` のみで動く合成クリップ生成で、テストと GPU 無し開発に使います（`GenerationOutcome.backend` だけが real と異なり、API/スキーマ/出力構造は同一）。
- **ユーティリティワーカー（物体追尾）は、上の「同時に1つ」の数に入りません。** エンジン worker とは別の第4のプロセスで、CPU だけを使い、生成ジョブを止めず、生成に止められもしません。起動するのは最初の追尾が始まったときで、以後はセッションをまたいで常駐します（重みの読み込みは1度だけ）。**任意導入**なので、`install-UETrack.bat` を実行していない環境ではそもそも存在しません。詳細は [`Docs/OBJECT_TRACKING_DESIGN.md`](Docs/OBJECT_TRACKING_DESIGN.md) §6 を参照してください。

### AviUtl2 操作パネルのタブ

**操作パネルの上端には、左から Toolbox・Single・Chained・Edit・Inventory の5つのタブが並びます。** どのタブも常に読み込まれたままなので、切り替えても入力した内容は消えません。

- **Toolbox**: 動画を生成しない道具箱で、**Tracking**・**mp4 info**・**Prompts** の3つのサブタブに分かれます。
  - **Tracking**（物体追尾）: 入口は2つあり、タイムラインで部分フィルタを右クリックする方法と、部分フィルタを選んだままこのサブタブの「🎯 追尾を開始」を押す方法です（§1「物体追尾を追加する」。設計の正本は [`Docs/OBJECT_TRACKING_DESIGN.md`](Docs/OBJECT_TRACKING_DESIGN.md)）。
  - **mp4 info**: 生成した mp4 をドロップする（またはボタンから選ぶ）と、その動画に書き込まれた生成条件を右側の欄に表示します（§5「[生成条件を mp4 に記録する](#mp4-recipe)」）。欄の下のボタンで、その条件を Single か Chained の画面へ流し込めます。
  - **Prompts**（Dynamic prompts）: ワイルドカードや `{a|b}` 選択構文を使う Dynamic Prompts の On / Off、シード連動、「メタデータに元のプロンプトも記録」を切り替えます（全ベースモデル共通。§5「[Dynamic Prompts](#dynamic-prompts)」）。有効時はプロンプト欄上部に青字で `Dynamic` と表示されます。
- **Single**: 動画を1本ずつ作るタブです。テキスト・画像・音声から作る基本の生成に加えて、途中の絵を指定するキーフレームと、フォルダの中身をまとめて流すバッチ（音声フォルダから作る a2v モードと、画像フォルダから作る i2v モード）がここにあります。「生成」ボタンの下の **Repeat count** に回数を入れると、同じ条件で指定の回数だけ生成を自動で繰り返します（シードが -1 なら毎回別の乱数になります。途中で設定を変えると次の回から反映されます）。プロンプト内の `<lora:...>` タグ除去はプロンプト全体の空白・改行・インデントを崩さない局所最小除去で行われ、Dynamic Prompts 有効時は展開後の `<lora:...>` も自動で抽出・適用されます。
- **Chained**: クリップをつないで長い動画を作るタブです。「冒頭動画」に入れた動画の続きを作る V2V と、素材（末尾）もここにあります。「生成」ボタンの下の **Repeat count** は Single と同じ働きです。
  - **キーフレーム**: 各クリップのカードの「キーフレーム制御」をオンにすると（既定はオフ）、そのクリップに画像を最大 10 枚置けます。操作は Single のキーフレームと同じです。2 本目以降のクリップでは、前のクリップから引き継ぐ部分の直後から置けます。タイムラインの画像を右クリックして「🖼 画像」→「🖼 Chained: キーフレームに追加」→「クリップ 1に」〜「クリップ 6に」を選んでも足せます。冒頭動画が入っているあいだは、1 本目のクリップには置けません。
  - **プロンプトの効き方**: クリップに個別のプロンプトを書くと、そのクリップでは共通のプロンプトの後ろへ半角スペース1つをはさんで付け足されます（共通の内容は残ります）。個別が空欄のクリップは、共通のプロンプトだけが使われます。タイムラインのテキストを右クリックして「📝 テキスト」→「📝 Chained: 個別プロンプトに追記」→「クリップ 1に」〜「クリップ 6に」を選ぶと、そのクリップの個別のプロンプトの末尾に足せます。個別のプロンプトが効くのは動きや場面を作る最初の工程だけで、そのあとの高解像度の仕上げの工程（Stage-2）は、動画全体を共通のプロンプトだけで仕上げます（1番目のクリップに個別のプロンプトを書いても、仕上げの条件は変わりません）。そのため、全体に効かせたい画風や質感・被写体は共通のプロンプトに、クリップごとに変えたい場面の移り変わりは個別のプロンプトに、共通との差分だけを書くのが確実です。**Chained の個別プロンプトでは LoRA（`<lora:...>`）を指定できません（共通プロンプト側で指定してください）。個別プロンプト・ネガティブプロンプト内の `<lora:...>` は適用されず、周囲の空白・改行・インデントを保ったまま本文から局所最小除去されます。** プロンプトの長さに文字数の上限はありません。ただし LTX は、（開始トークン込みで）1,024 トークンを超えた分を黙って切り捨てます。プロンプト欄のトークン数が赤くなったら、超えているということです（詳しい仕組みは [`Videomni_Backend_Specification.md`](Videomni_Backend_Specification.md) §6.2）。
- **Edit**: できあがった動画に手を入れるタブで、**Retake**（選んだ区間の撮り直し）・**Outpainting**（画角拡張）・**Inpainting**（部分フィルタの枠の内側だけを描き替える）・**Alpha Gen**（動画から透過用の白黒マット動画を作る。LTX 2.5 専用）のサブタブに分かれます（MiniMax H3 で使えるのは Retake・Outpainting・Inpainting。§7.6）。入口は動画や部分フィルタの右クリックが中心です（§1「Inpainting」「Alpha Gen」。設計の正本は [`Docs/INPAINTING_DESIGN.md`](Docs/INPAINTING_DESIGN.md) と [`Docs/ALPHAGEN_DESIGN.md`](Docs/ALPHAGEN_DESIGN.md)）。
- **Inventory**: 上がスタイル LoRA の棚、下が生成済みジョブの一覧です。棚のカードを押すとプロンプト欄へその LoRA のタグが入り、一覧の `🎞` ボタンで完成した動画をタイムラインへ送れます。

**MiniMax H3 を選んでいるときは、使えないタブ・サブタブ・項目が灰色になるか、表示されなくなります**（Edit のタブでは Alpha Gen のサブタブが灰色になります。Chained のタブは使えます。テキストからの連結・動画の続き（V2V）・クリップごとのキーフレームを使った連結ができ、クリップごとの参照素材も付けられます。素材（末尾）と IC-LoRA の参照動画は表示されません）。どれが使えないかは §7.6 にまとめてあります。

**Settings（上端の ⚙ ボタンで開く設定画面）** には、次の項目も並びます。

- **Base model（ベースモデル）**: 「モデル」区画のすぐ上にあり、画面左上の選択と同じもの（LTX 2.3 ／ LTX 2.5 ／ MiniMax H3 の切り替え）です。どちらで切り替えても両方が追随し、生成中やモデルの読み込み中は、どちらも選べません。切り替えが終わると、下の「モデル」区画も新しいベースモデルの内容に入れ替わります。切り替えると、そのベースモデルで最後に読み込んだ重みに戻ります（使えなくなった重みは default になります。規則は [`Videomni_Backend_Specification.md`](Videomni_Backend_Specification.md) §6.9）。
- **Metadata output（メタデータ出力）**: 「生成したmp4に生成条件をメタデータとして書き込む」の Off / On です（既定は On）。§5「[生成条件を mp4 に記録する](#mp4-recipe)」を参照してください。

右クリックメニューの項目と、それぞれがどのタブのどの欄へ着地するかは、フロントエンドの `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/Docs/RIGHTCLICK_REDESIGN_SPEC.md` が正本です。

---

## 4. API 概要（`/api/v1`）

> **この表は主要なものだけを載せた抜粋です。** 全ルートの一覧と各フィールドの詳細は、同じリポジトリ内のフロントエンドにある `AviUtl2-Plugin/Nz-Videomni-frontend-AviUtl2/Docs/API_REFERENCE.md` が正本です。稼働中のサーバーであれば `http://127.0.0.1:18620/docs`（Swagger UI）でも全ルートを確認できます。

| メソッド | パス | 説明 |
|---------|------|------|
| GET | `/status` | サーバー/GPU/低VRAM/キュー状態（`vram_optimization` ブロックを含む） |
| GET | `/config` | 現在の設定 |
| POST | `/pipeline/load` / `/pipeline/unload` | パイプラインの明示ロード/アンロード |
| POST | `/upload/image` | 最小I2V用画像をアップロードし `image_id` を返す |
| POST | `/generate` | 生成ジョブ開始（即 `job_id` を返す, 202） |
| GET | `/jobs` / `/jobs/{id}` | ジョブ一覧 / 状態 |
| GET | `/jobs/{id}/video` | 完了動画(mp4)を取得 |
| DELETE | `/jobs/{id}` | 実行中ジョブのキャンセル(best-effort) / 完了ジョブの削除 |
| POST / DELETE | `/utils/track/*` | 物体追尾のセッション（開く / フレームを1枚送る / 閉じる）。**生成とは別の名前空間**で、ジョブもキューの枠も保存物も作りません（[`Docs/OBJECT_TRACKING_DESIGN.md`](Docs/OBJECT_TRACKING_DESIGN.md) §4） |
| POST | `/utils/mp4-info` | サーバーと同じ PC 上の動画ファイルのパスを渡すと、書き込まれた生成条件（`comment` タグ）を返します。**同じ PC からの要求だけに答えます**（§5「[生成条件を mp4 に記録する](#mp4-recipe)」） |

### 凍結 API 契約（付録A・変更しない）

ここに挙げる数値は **LTX（LTX 2.3・LTX 2.5）の規則**です。系統ごとの値は `GET /models` の `base_models[].constraints` に出ます。MiniMax H3 の値は §7.6 にあります。

- **【LTX の規則】** 幅・高さは **64の倍数**（two-stage distilled が stage1 を半解像度で生成し x2 アップサンプルするための帰結。由来の解説は [`Docs/LTX23_REFERENCE.md`](Docs/LTX23_REFERENCE.md) §3、検証は系統の規則表 [`services/engines/ltx/request_rules.py`](services/engines/ltx/request_rules.py)）。
- **【LTX の規則】** フレーム数は **8n+1**（9, 17, 25, … 121）。尺 cap は **20s（481f=8×60+1）@24fps** まで許容。溢れ/低速/非実用は**クライアント UI 警告に委ねる**方針で、解像度別 spill-free フレーム数を `GET /api/v1/config` の `limits.spill_free_frames` に露出します（**値の正本は `config.yaml` の `limits.spill_free_frames` と [`Docs/COMFORT_LIMIT_TABLE.md`](Docs/COMFORT_LIMIT_TABLE.md)**。閾値の考え方は同書 §付記、実測の経緯は [`Docs/RESOLUTION_DURATION_CAPABILITY.md`](Docs/RESOLUTION_DURATION_CAPABILITY.md) §8.4/§8.6）。これを超えると shared へ溢れ ~2-4x 低速化します（OOM はしません）。1080p の長尺は非実用（~40分・commit リスク）のため **720p 生成＋外部 upscale** 推奨です。
- **【LTX の規則】** Distilled は **8 steps / CFG=1.0** 固定（検証は同じ規則表）。
- **【LTX の規則】** I2V のキーフレーム画像は **最大10枚**（画像なし=T2V、1枚以上=I2V）。LTX では `frame_idx` は `0`（開始フレーム）か 8n+1 で、それ以外の値を送っても 422 にはならず、8n+1 グリッドへ丸めて `[1, num_frames-8]` の範囲へ収められます。ただし**丸めた先が他の1枚と同じフレームになったときだけは 422 で断ります**（同じ位置に2枚あると条件付けが二重になり、出来上がりが定まらないためです）。上限の10枚を実際に置けるのは `num_frames` が 73 以上のときです（置ける位置が `(num_frames-9)//8+2` 個しかないため、それより短い尺では途中で必ずぶつかります）。MiniMax H3 の置き方は §7.6 にあります。
- `crop_output` を指定すると、任意の非64サイズ（例 960×540, 1280×720）を中央クロップで得ます。

---

## 5. 生成のしかたと高速化（16GB 向け生成テスト）

> **本節の数値と手順は、断りが無ければ LTX 2.3 のものです（MiniMax H3 専用の項目には、そう書いてあります）。LTX 2.5 を選んでいるときの違いは §7.1、MiniMax H3 を選んでいるときの違いは §7.6 にまとめてあります。**

出力は `outputs/{job_id}/output.mp4` と `outputs/{job_id}/metadata.json` に保存されます（`output.mp4` の中にも、既定で `metadata.json` と同じ生成条件が書き込まれます。下の「[生成条件を mp4 に記録する](#mp4-recipe)」）。`peak_vram_mb` は `metadata.json` またはワーカーログの `GENERATED_OK peak_vram_mb=` から取得できます（jobs API 応答には含まれません）。**ワーカーログはエンジン系統ごとに別ファイル**です（§7.4）。

動作確認用の `smoke_test`（384×256/17f）・`minimal`（512×320/49f）・720p・最小I2V を API から叩くときの curl / PowerShell の例は、[`Videomni_Backend_Specification.md`](Videomni_Backend_Specification.md) §16.1 にあります。

**使うときに困りやすい注意が3つあり、それぞれ正本は次の場所です。** ①[既定の `sage attention` は、`sdpa` と絵の細部が違う](#sage-seed-note)／②[PrunaVAED も同じく絵が変わり、LTX 2.5 では使えない](#prunavaed-quality-note)／③[素材（末尾）だけを使うときはクリップ1本での使用を推奨](#end-source-note)。

<a id="mp4-recipe"></a>
### 生成条件を mp4 に記録する

**完成した `output.mp4` には、その動画を作った生成条件（`metadata.json` とまったく同じ JSON）が書き込まれています。** 置き場所は mp4 の入れ物の標準的なコメント欄（`comment` タグ）です。動画を V2V の結合（Join）でつないだ `joined.mp4` にも、元のジョブの生成条件が入ります（書き込むかどうかは元のジョブを生成したときの設定に従います。規則は下に挙げる仕様書 §6.6）。Stable Diffusion web UI（A1111）が PNG 画像に生成条件を書き込み、「PNG Info」で読み戻せるのと同じ考え方です。

- **プロンプトもそのまま入ります。** 動画を人に渡すと、プロンプトや設定も一緒に渡ることになります。Dynamic Prompts 有効時かつ `Toolbox > Prompts` の「メタデータに元のプロンプトも記録」（Gradio UI では Settings タブの「Dynamic prompts」の区画の同じ名前のチェック。API `dynamic_prompts_write_template`、既定 On）が On のときは、展開後の実プロンプトに加えて `dynamic_prompts` キーに元テンプレート（および展開シード等）も併記されます。素材のファイルは `uploads/…`・`outputs/…` の形の相対パスで記録され、PC のユーザー名が分かるような絶対パスは入りません。
- **書き込みを止めることもできます。** AviUtl2 の操作パネルなら Settings の「Metadata output（メタデータ出力）」、Gradio UI なら Settings タブの「Metadata output（メタデータ出力）」にある「生成したmp4に生成条件をメタデータとして書き込む」を Off にします（既定は On）。API から使う場合は要求に `embed_mp4_metadata: false` を載せます。
- **再エンコードすると消えます。** AviUtl2 から書き出し直した動画や、動画サイトにアップロードした動画には残りません（PNG の生成条件が画像の変換で消えるのと同じです）。
- **読み方は3通りです。** AviUtl2 の操作パネルでは Toolbox タブの「mp4 info」サブタブへ mp4 をドロップします。Gradio UI では「MP4 Info（mp4 情報）」タブへファイルを置きます。MCP のツールでは `get_mp4_info` を使います（§8）。操作パネルと Gradio UI では、欄の文字を選択してコピーできます（コピー専用のボタンはありません）。生成条件が入っていない動画では「見つかりませんでした」と表示されます。
- **操作パネルでは、読み取った条件を Single か Chained の画面へ流し込めます。** 画像・動画・音声の素材は入らないので、入れ直してください。ベースモデルが違う動画と、Edit タブで作った動画の条件は流し込めません。操作パネルに欄の無い条件も入りません。
- **操作パネルと MCP の読み出しは、サーバーと同じ PC でだけ使えます。** バックエンドがファイルのパスを受け取って中を調べる仕組みなので、操作パネルの接続先を別の PC にしていると、手元でドロップしたファイルは接続先の PC に存在せず読めません。ネットワーク上の共有フォルダのパス（`\\サーバー名\…` の形）も受け付けません。Gradio UI はブラウザからサーバーへファイルを送る仕組みなので、別の PC からでも読めます。
- Windows のエクスプローラーの「詳細」欄では、生成条件が長いと「コメント」が空欄に見えることがあります。中身は入っているので、確かめるときは上の読み方を使ってください。

仕組みと約束事の正本は [`Videomni_Backend_Specification.md`](Videomni_Backend_Specification.md) §6.6（書き込みの規則）と §6.1（読み出しの入口）です。

### worker 単体スモーク（engine を直接叩く場合）

```powershell
$env:PYTHONPATH = (Get-Location).Path
& ".\.venv-engine\Scripts\python.exe" -m engine.worker   # LTX 2.3。{"op":"load",...} を stdin へ → @@LTX@@{"event":"ready"}

# LTX 2.5 は別の仮想環境・別のモジュール（受け答えの作法は同じ）
& ".\.venv-engine-ltx25\Scripts\python.exe" -m engine25.worker

# MiniMax H3 も同様（install-MiniMaxH3.bat で導入した場合）
& ".\.venv-engine-h3\Scripts\python.exe" -m engine_h3.worker
```

### Gradio UI

`/ui` を開き、画像なしで「生成」→ T2V、画像1枚を指定して「生成」→ 最小I2V です。

<a id="gradio-ui-ltx"></a>
**LTX（LTX 2.3・LTX 2.5）**: 操作パネルで作れる LTX の生成は、Gradio UI でも作れます（2026-12-19 から）。何を送るかと、操作パネルとの違いの一覧は、仕様書 [`Videomni_Backend_Specification.md`](Videomni_Backend_Specification.md) §12.2 にあります。

- **「Edit（LTX）」タブ**: Retake（撮り直し）・Outpainting（画角拡張）・Inpainting・Alpha Gen（LTX 2.5 のときだけ）の 4 つのアコーディオンがあります。元の動画の幅・高さ・フレーム数は自分で入れ、タブの fps は元の動画と同じ値にしてください（Gradio UI は動画の大きさと fps を測れません）。Inpainting のマスク動画（白＝描き替える・黒＝そのまま）は自分で用意します（先頭からフレーム数の分だけを使います）。Alpha Gen で作ったマットからは、同じ区画のボタンで、背景を透過した動画（ProRes 4444）や一色で塗りつぶした動画を作れます（ボタンは、タブの「ジョブID」の欄のジョブに対して働きます）。
- **Clip Chain タブ**: 生成モードに A2V（1 本の音声から連結全体を作る）が加わり、アコーディオン「素材（末尾）」（入れた動画か画像で終わる連結を作る）と「参照動画による制御（IC-LoRA）」が加わりました。「キーフレーム画像（開始画像もここ）」では、どのクリップにも画像を置けます（使い方は、下の「クリップ連結（MiniMax H3）タブ」の「キーフレーム画像」と同じで、LTX では行ごとに「適用強度」も選べます）。いちばん下の「バッチi2v-long」は、画像フォルダの画像 1 枚ごとに、その画像から始まる連結を 1 本ずつ作ります。
- **Generate タブの「バッチi2v」**: 画像フォルダの画像 1 枚ごとに、その画像から始まる動画を 1 本ずつ作ります（MiniMax H3 でも使えます）。
- **見え方が変わった点**: 生成ボタンの下に「快適上限の目安: N フレーム」の 1 行が出ます（超えても生成はできますが、大幅に遅くなります）。前の、解像度が表の値とぴったり合ったときだけ出ていた警告は、この 1 行に替わりました。Settings タブの快適上限の表は、操作パネルと同じ 6 行 × 7 列になりました。参照動画の「制御アダプタ」の一覧から `in-outpainting` が消えました（画角拡張は「Edit（LTX）」タブで行います）。
- **Gradio UI に無いもの**: 物体追尾・繰り返し生成・プロンプトのトークン数のカウンター・推定所要時間は、操作パネルだけにあります。

<a id="gradio-ui-h3"></a>
**MiniMax H3**: Settings タブの「モデル」区画で MiniMax H3 を選んで「選択したモデルを読込」を押すと、画面が MiniMax H3 に合わせて変わります（どの部品を出すかは、サーバーが `GET /models` で配る `constraints` で決まります）。LTX に戻すと、元の画面に戻ります。

- **使えるもの**: T2V・I2V（キーフレーム画像。強度のスライダーは隠れます）、単発の A2V（下の「A2V」）、バッチ A2V（下の「Batch A2V」）、参照素材からの生成（Ref2VA。Generate タブの「Reference」アコーディオン。使い方は次の項目の「Reference アコーディオン」）、クリップの連結（「クリップ連結（MiniMax H3）」タブ。動画の続き〔V2V〕・クリップごとのキーフレーム画像・クリップごとの参照素材と A2V・Latent anchor を含みます。使い方は下の「クリップ連結（MiniMax H3）タブ」）、冒頭素材と参照素材を替えた連結の続けての生成（クリップ連結（MiniMax H3）タブのいちばん下の「バッチChained: MiniMax H3」。使い方は下の「バッチChained: MiniMax H3」）、撮り直し（Retake）・画角拡張（Outpainting）・Inpainting（「Edit（MiniMax H3）」タブ。使い方は下の「Edit（MiniMax H3）タブ」）、画像フォルダの画像 1 枚ごとの生成（Generate タブの「バッチi2v」。上の「LTX」）、スタイル LoRA（プロンプトの `<lora:...>`）、ネガティブプロンプト（VSF 方式。方式のラジオは隠れて VSF になります）、ステップ数と Shift の 3 本のスライダー、Settings タブの生成の高速化（VRAM 16GB mode・Fast VAE・Spark-H3・参照素材の潜在の常駐・テキストエンコーダーの条件付けのキャッシュ・テキストエンコーダーのまとめ読み）。
- **Reference アコーディオン**: Enable をオンにし、Pictures・Videos・Audios の欄にファイルを入れます（1 つの欄に複数入れられます）。欄の中の並び順がカードの番号で、欄の下に「`<Picture 1>` ファイル名」のような対応が 1 行で出るので、プロンプトにはその札を書きます（複数のファイルを一度に選ぶと、選んだ順に並ぶとは限らないので、この 1 行で確かめてください）。FL2VA の重みのとき・Enable がオフのとき・A2V の音声を入れているときは、参照は送られません。生成ボタンのすぐ下に、操作パネルと同じ 3 つの注意（§7.6 の「[参照素材からの生成（Ref2VA）](#limit-h3)」）が出ます。**操作パネルとの違い**: 動画と音声を「種類ごとに合計 15 秒」で切り詰めることはしません（1 ファイルごとに先頭 15 秒まで使われます）。数の上限（画像 9 枚・動画 3 本・音声 3 本・合わせて 12 個）は画面では数えず、超えるとサーバーが理由の文を返して断ります。
- **快適上限の目安**: 生成ボタンのすぐ下に「快適上限の目安: N フレーム」の 1 行が出ます（操作パネルの快適上限マーカーと同じ線と数え方。§7.6 の「快適上限と速さ」）。フレーム数が N を超えると、「VRAM不足で生成に失敗する可能性があります。」が太字で足されます（生成は止まりません）。参照の動画と音声は長さを測らずに 15 秒として数えるので、操作パネルの印より短い側に出ることがあります。
- <a id="gradio-ui-h3-chain"></a>**クリップ連結（MiniMax H3）タブ**: MiniMax H3 を読み込んでいるあいだだけ、LTX 用の Clip Chain タブの代わりに出ます（英語の画面では「Clip Chain (MiniMax H3)」）。
  - **共通の設定**: プロンプト（タブの上の欄）・ネガティブプロンプト・Settings タブの生成の高速化は、Generate タブと共通です。幅と高さ（32 の倍数）・出力のクロップ・seed・ステップ数と Shift は、このタブの欄で選びます（Fast VAE で pi-H3 を選んでいるあいだは、ステップ数と Shift は固定されます）。「クリップ間の重なり」のラジオボタンもここにあります（選び方は §7.6 の「[クリップの連結（Chained）](#limit-h3)」）。タブのいちばん上に、幅と高さの倍数・各クリップのフレーム数の規則（17n+5）・1 本目と 2 本目以降に必要な長さ（選んだ重なりと引き継ぎで変わります）・重なりと引き継ぎのフレーム数と秒数が出ます。
  - **クリップ**: 24 のスロットがあり、最初は 2 つが出ています。「＋」「−」で増減します。スロットごとに、「クリップ N」のチェック（使うかどうか）・個別のプロンプト・フレーム数（17n+5）・参照素材の Pictures・Videos・Audios の欄・このクリップ自身の音声の欄（音声から生成）・その強さを選べます。チェックの入ったスロットだけが、上から順に生成されます。
  - **冒頭動画**: 動画を入れると、その動画の続き（V2V）を作ります。続きに引き継ぐ長さは「引き継ぎフレーム数」のラジオボタンで選びます。このときは結果の下に Join の欄が出て、元の動画と 1 本につなげます。
  - **キーフレーム画像**: 「クリップ一覧」のすぐ上の「キーフレーム画像（開始画像もここ）」を開くと、どのクリップにも画像を置けます。1 行に画像 1 枚で、行は「＋」「−」で増減します（24 行まで。1 つのクリップには 10 枚まで）。「クリップ」には一覧の番号を、「フレーム位置」にはそのクリップの先頭を 0 とした位置を入れます。画像から始めるときは、クリップ 1 の 0 に置きます。2 本目以降のクリップで 0 にすると、前のクリップから引き継いだ部分の直後に置かれます。強度はありません。使っていないクリップの行に画像があると、生成の前に理由を出して止まります。冒頭動画があるときは、最初のクリップには置けません（置くと、サーバーが理由の文を返して断ります）。
  - **長い音声**: 「長い音声」の欄に入れた音声は、自分の音声を持たないすべてのクリップへ、そのクリップの開始位置から割り当てられます。クリップの長さは、音声に合わせて自分で決めてください。スロットの「音声から生成（このクリップ自身の音声）」に入れた音声は、そのクリップの先頭から使われます。強さはスロットごとです。音声を使うクリップでは、参照素材は送られません。
  - **参照素材**: スロットの欄に入れた素材が、そのクリップの参照になります。札（`<Picture 1>` など）の番号はスロットごと・種類ごとのファイルの並び順で、「クリップ一覧」の下に、クリップごとに札とファイル名の対応が 1 行で出ます。FL2VA の重みのときは、参照は送られません。生成ボタンの下に、Reference アコーディオンと同じ注意が出ます。
  - **Latent anchor**: アコーディオン「Latent anchor」で選びます（既定でオン。中身は §5 の「[Latent anchor](#latent-anchor)」）。
  - **快適上限の目安**: 生成ボタンの下に、使うクリップごとに「クリップ N — 快適上限の目安: M フレーム」の 1 行が出ます。目安を超えたクリップがあると、その番号と「VRAM不足で生成に失敗する可能性があります。」が出ます（生成は止まりません）。行の番号はスロットの番号です（サーバーが断るときの文の `clips[i]` は、使うクリップだけを 0 から数えた番号なので、使わないスロットを挟むとずれます）。
  - **操作パネルとの違い**: 長い音声は、自分の音声を持たない全部のクリップへ配ります（一部のクリップだけに配ることはできません）。長い音声に合わせてクリップを自動で足したり縮めたりはしません。`References` のチェックと「後続クリップにも同じ参照素材を使う」のチェックはありません（同じ素材を使うときは、各スロットに同じファイルを入れてください）。継ぎ目で音声がわずかにずれる可能性の注意は出ません。数の上限と 15 秒の切り詰めの扱いは、上の「Reference アコーディオン」と同じです。
- <a id="gradio-ui-h3-batch-chained"></a>**バッチChained: MiniMax H3**: クリップ連結（MiniMax H3）タブのいちばん下のアコーディオンです（英語の画面では「Batch Chained: MiniMax H3」）。タブの設定（幅と高さ・出力のクロップ・seed・ステップ数と Shift・クリップ間の重なり・引き継ぎフレーム数・クリップの数と、各クリップの個別のプロンプトとフレーム数・Latent anchor）と、共通のプロンプト・ネガティブプロンプト・Settings タブの生成の高速化はそのままに、冒頭素材と参照素材だけを替えた連結を、1 本ずつ続けて生成します。規則は操作パネルの同じ名前のバッチと同じです（§7.6 の「[冒頭素材と参照素材を入れ替えて続けて生成する](#limit-h3)」）。設定は「バッチを開始」を押した時点の値が、全部の行に使われます。
  - **使い方**: 「冒頭素材フォルダ」に、冒頭素材（動画か画像。混ざっていても構いません）を入れたフォルダのパスを入れます。「参照素材フォルダ」の表には、1 行に 1 つずつ、参照素材のフォルダを書きます（**Clip**＝連結の何番目のクリップか〔「クリップ N」のチェックが入ったクリップを上から数えた順番で、「クリップ N」の N とは限りません。例: クリップ 2 のチェックを外すと、クリップ 3 がここでの 2 になります〕・**Kind**＝Picture／Video／Audio・**No.**＝札の番号〔Picture 2 なら `<Picture 2>`〕・**Folder**＝フォルダのパス）。「フォルダをスキャン」で結果の表に行が並び、「バッチを開始」で上の行から 1 本ずつ生成して、出力フォルダに保存します。結果の表は 2 秒ごとに更新されます。
  - **行の作り方**: ファイルは名前の順（`2` が `10` より前）に、1 行に 1 つずつ割り振られます。行の数は、ファイルが最も多いフォルダのファイルの数です。冒頭素材が動画の行（🎬）はその動画の続き、画像の行（🖼️）はその画像から始まる連結（強度はありません）になります。冒頭素材も参照素材も無い行は「除外」になります。表に書いた最も大きいクリップ番号より後ろのクリップは、「後続クリップにも同じ参照ファイルを入力」がオン（既定）なら、その番号のフォルダの素材を使います。
  - **このバッチが使わないもの**: タブに付けた素材（冒頭動画・キーフレーム画像・スロットの参照素材・音声）は使いません。タブに音声（長い音声、または「クリップ N」のチェックが入ったクリップの音声）が付いていると、開始できません（外してから開始してください）。
  - **Joined**（既定オン）: 🎬 の行は、元の動画の末尾 5 秒と生成した続きをつないだ 1 本を保存します。🖼️ の行は、オンでもつながずに保存します。
  - **出力フォルダ**: 空欄なら、ファイルが最も多いフォルダの隣の「フォルダ名_out」に保存します（使うフォルダは、スキャンと開始の結果の文に出ます）。ファイル名は、そのフォルダの同じ行のファイル名の拡張子を `.mp4` にしたもので、同じ名前があれば `_2` などを付けて上書きしません。
  - **参照素材を使うときは、Ref2VA か Hybrid の重みを読み込んでください。** FL2VA の重みのままでは開始できません（操作パネルと同じ文が出ます）。開始できないときの理由は、ボタンの下の文の欄に出ます。
  - **停止**: 「バッチを停止」を押すと、次の行へは進みません。生成中の 1 本は、サーバーでは最後まで作られますが、保存されずに「待機」に戻ります（操作パネルは、保存してから止まります）。その行が「待機」に戻るまでは、「バッチを開始」を押しても「バッチは既に実行中です。」と出て始まりません。続きから再開する機能は無く、もう一度「バッチを開始」を押すと、済んだ行も含めて最初の行から作り直します（同じ名前のファイルには `_2` などが付きます）。
  - **操作パネルとの違い**: 行ごとのプロンプトと参照素材の手直しはありません（行ごとに違うプロンプトにしたいときは、バッチを分けるか、タブで 1 本ずつ生成してください）。素材の長さと大きさは測らないので、操作パネルなら「🚫 Skip」になる行（クリップが 1 つの画像の行など）も送られ、サーバーに断られると、その行は失敗になります。動画と音声の参照の「種類ごとに合計 15 秒」の切り詰めはありません。1 本の待ち時間が Settings タブの「タイムアウト(分)」（既定 120 分）を超えると、その行は失敗になります。名前の並べ方は操作パネルにほぼ合わせてありますが、絵文字や珍しい記号・上付きや分数の数字・英語にない一部のラテン文字・漢数字の「〇」を含む名前では、順が違うことがあります。
  - **注意**: 実行中にページを開き直すと、結果の表の自動の更新が止まります（「バッチを開始」を押すと「バッチは既に実行中です。」と出て、更新が再開します）。Generate タブの Batch A2V と同時に走らせると、行が次々に失敗することがあります（サーバーは 1 度に 1 本しか生成しません）。
- <a id="gradio-ui-h3-edit"></a>**Edit（MiniMax H3）タブ**: MiniMax H3 を読み込んでいるあいだだけ、クリップ連結（MiniMax H3）タブの隣に出ます（英語の画面では「Edit (MiniMax H3)」）。
  - **共通の設定**: 中に Retake・Outpainting・Inpainting の 3 つのアコーディオンがあり、それぞれに生成ボタンがあります。プロンプト（タブの上の欄）と Settings タブの生成の高速化は、Generate タブと共通です。seed とステップ数・Shift はタブに 1 組で、3 つのアコーディオンで共通です（Fast VAE で pi-H3 を選んでいるあいだは、ステップ数と Shift は固定されます）。進み具合と結果の動画は、タブの右の列に出ます。
  - **ネガティブプロンプト**: アコーディオンの「non-CFG Negative」をオンにすると、Generate タブと同じく 3 つとも生成に載ります（操作パネルの Edit タブと同じです。MiniMax H3 は VSF 方式だけです）。オンで文が空のときは、生成を始めずに理由を出します。
  - **Retake**: 撮り直す動画・生成サイズ（幅と高さ。既定は 1280×704）・撮り直す区間の開始（秒）・撮り直す区間のフレーム数（17n+5）・音声の Strength を選んで、「Retake」を押します。操作パネルと違って元の動画の大きさは自動では入らないので、生成サイズは元の動画に合わせて選んでください（違う大きさでも生成はでき、選んだ大きさの動画になります。ただし縦横比が元の動画と違うと、元の動画は縦横比を保ったまま拡大されて中央が切り抜かれるので、端が切り取られます）。
  - **Outpainting**: 元になる動画・元の動画の幅と高さとフレーム数（自分で入れます）・描き足す量（左・右・上・下）・マスクブラー・音声の Strength を選んで、「生成」を押します。キャンバスは、元の動画の大きさに 4 辺を足した大きさです（規則は §7.6 の「[画角拡張（Outpainting）](#limit-h3)」と同じです）。
  - **Inpainting**: 描き替える動画・マスク動画（白＝描き替える・黒＝そのままの、自分で作った白黒の動画）・元の動画の幅と高さとフレーム数（自分で入れます）・元の動画の開始位置（秒）・マスクブラー・音声の Strength を選んで、「Inpaintingを実行」を押します。
  - **元の動画の幅・高さ・フレーム数**: Gradio UI は動画の大きさを測れないので、Outpainting と Inpainting では自分で入れてください。元の動画と合わないと、サーバーが理由の文を返して断ります。
  - **快適上限の目安**: Outpainting と Inpainting の生成ボタンのすぐ下に「快適上限の目安: N フレーム」の 1 行が出ます（キャンバスの大きさで数えます。元の動画の幅と高さを入れるまでは出ません）。Inpainting の目安は 345 フレームで頭打ちなので、345 を超えるフレーム数を入れると、目安に収まる長さでも注意が出ます。Outpainting の目安は、元の動画の長さを考えずに出ます。
  - **断られたとき**: 音声の無い動画で音声の Strength が 0 より大きいときや、幅・高さ・フレーム数が元の動画と合わないときは、サーバーの断りの文が JSON の形のまま進み具合の欄に出ます（操作パネルのような黄色の案内は出ません）。音声の無い動画では、音声の Strength を 0 にしてください。
  - **操作パネルとの違い**: タイムラインの範囲の選択・右クリックの入口・元の動画の大きさの自動の取得はありません。seed はタブに 1 つです（操作パネルは区画ごと）。プロンプトが空白だけのときは、生成の前に止まります。マスク動画は自分で用意します（操作パネルは、プラグインが部分フィルタから描きます）。
- **隠れるもの**: LTX 用の Clip Chain タブと「Edit（LTX）」タブと、IC-LoRA（参照動画による制御）のアコーディオンは、MiniMax H3 を読み込んでいるあいだ隠れます。
- **Dynamic Prompts**: Settings タブの「Dynamic prompts」の区画で選びます。3 つのベースモデルで、Gradio UI のすべての生成に効きます（下の「[Dynamic Prompts](#dynamic-prompts)」）。
- Settings タブの選択は、どれも保存されません（ページを開き直すと既定に戻ります）。

**pi-H3 と Sol-H3-VAE（MiniMax H3）**: Settings タブの「生成の高速化」の区画に「Fast VAE」の切り替え（Off・Sol・pi-H3(v1) 4s・pi-H3(v1) 2s・pi-H3(v1.5) 4s・pi-H3(v1.5) 2s）があります。導入されていない pi-H3 の版は、選択肢に出ません。効くのは **Generate タブ（単発・A2V・バッチ A2V）・クリップ連結（MiniMax H3）タブ・Edit（MiniMax H3）タブ** です。**選択は保存されず**、ページを開き直すと Off に戻ります（中身は §5 の「[pi-H3](#pi-h3)」と「[Sol-H3-VAE](#sol-h3-vae)」）。

**Spark-H3（MiniMax H3）**: Settings タブの「生成の高速化」の区画の Attention のすぐ下に、「Spark-H3」のチェックボックスと 2 本のスライダーがあります（中身は §5 の「[Spark-H3](#spark-h3)」）。**選択は保存されず**、ページを開き直すと既定に戻ります。

**A2V（音声から動画生成）**: Generate タブの「音声から動画生成（リップシンクなど）」アコーディオンに音声ファイルを添付します。`.wav` 推奨で、添付すると音声長に収まる最大フレーム数が自動で Frames に入ります（他形式は自動調整の対象外でサーバー側チェックに委ねます）。**MiniMax H3 では**、この音声を単発の A2V（§7.6 の「音声から動画」）として送り、アコーディオンに「強さ（Strength）」のスライダー（既定 0.5）が出ます。Frames に入るのは 17n+5 の値で、`.wav` が短すぎるときは、生成の前に必要な秒数を示して止まります。画像でキャラクター等を固定したい場合は「キーフレーム画像」アコーディオン（10スロットとも A2V と併用可）を使います。**スタイル LoRA とも、参照動画を必要とする control 系 IC-LoRA とも併用できます。** Clip Chain タブでの連結生成では、**長い参照動画を1本だけ添付すると各クリップが担当する区間をサーバーが自動で切り出して stage-1 にのみ注入する「長尺 IC-LoRA」**として働きます（参照が生成の尺より短ければ、足りない分は参照なしで生成されます）。ただし `depth-control` だけは前処理（Video-Depth-Anything）が全編一括設計でメモリに載らないため、2クリップ以上のチェーンでは `422 LORA_DEPTH_CHAIN_UNSUPPORTED` で断ります（クリップ1本のチェーンと単発生成は使えます）。

**Batch A2V（就寝中の一括生成）**: A2V の下にある「Batch A2V」アコーディオンの Enable をオンにすると、ゆっくり実況・VOICEROID実況（音声合成ソフトによるキャラクター実況動画）向けに、音声フォルダの中身をまとめて一括生成できます。音声フォルダ・画像フォルダ・出力先を入力して「Set audios」を押すと音声ファイルごとの行を持つ表ができ、行ごとにプロンプトや使用画像を編集して「Start a2v batch」で開始します。Generate タブの現在の設定がその時点のスナップショットとして全行に適用され、1件ずつ順番に生成されます。アコーディオンには「Chunked upsample mode (for VRAM 16GB)」のチェックボックスもあり、既定は on です（Clip Chain タブにあるものと同じ切替で、LTX のときバッチはこの値を毎回そのまま送ります）。行ごとのプロンプトには `<lora:名:強度>` のタグを書けます——共有プロンプトと合成してから解釈するので、AviUtl2 の操作パネルのバッチと同じ規則です。実処理は**サーバー側のバックグラウンドスレッド**で回るので、ブラウザを閉じても止まりません。進行は音声フォルダ直下の CSV マニフェスト（`batch_a2v_manifest.csv`）へ逐次記録され、電源断やアプリ再起動のあとも「Set audios」→「Start a2v batch」で続きから再開できます（Done/Skip 済みの行は再実行されません）。開始前には入力忘れの検査が走り、問題があれば理由を表示してバッチ自体を開始しません。**MiniMax H3 では**、各行が単発の A2V で作られます。行のフレーム数は 17n+5 の値で、Generate タブの Strength・ステップ数と Shift・Settings タブの生成の高速化の値を、開始の時点の値で全部の行に使います。LTX 用の「溢れない上限」の表示と警告は出ません。詳しい仕様・設計上の決定事項は [`Docs/BATCH_A2V_WORKORDER.md`](Docs/BATCH_A2V_WORKORDER.md)、CSV の列定義・文字コードなど相互運用の共通仕様は [`Docs/BATCH_A2V_CSV_SPEC.md`](Docs/BATCH_A2V_CSV_SPEC.md) が正本です。

<a id="dynamic-prompts"></a>
### Dynamic Prompts（ワイルドカード・ランダム選択）

プロンプト内のインライン選択 `{a|b|c}` やワイルドカード `__name__` をサーバー側で展開してから生成する機能です。**LTX 2.3・LTX 2.5・MiniMax H3 の全ベースモデル共通**で動作し、追加の外部パッケージ依存ゼロの軽量な自前実装（アプリ層前処理）です。

- **ワイルドカード置き場（`wildcards/`）**: リポジトリ直下の `wildcards/` フォルダに `.txt` / `.yaml` / `.yml`（UTF-8、サブフォルダ対応）を置きます。案内ファイル `wildcards/put_Wildcards_here.txt`（全行 `#` コメントのため候補には混入しません）のみ git 追跡しており、利用者が追加したファイルやサブフォルダは `.gitignore` で除外されます。VS Code 等で編集・保存するだけでリロード不要で次回生成から即座に反映されます（配置先は `config.yaml` の `dynamic_prompts.wildcards_dir` で変更可）。
- **操作パネルでの設定**: `Toolbox > Prompts` サブタブで **Dynamic prompts** を On にすると有効になり（設定は永続化されます）、有効時はプロンプト欄上部に青字で `Dynamic` と表示されます。同画面で **シード連動**（On で固定シード時の展開結果を再現、Off で毎回別パターン）と **メタデータに元のプロンプトも記録**（既定 On）も切り替えられます。
- **Gradio UI での設定**: Settings タブの「メタデータ出力」の下にある「Dynamic prompts」の区画の 3 つのチェックで選びます。**Dynamic prompts**（既定 Off）・**シード連動**（既定 Off）・**メタデータに元のプロンプトも記録**（既定 On）で、意味は操作パネルと同じです。3 つのベースモデルの、プロンプトを使うすべての生成に効きます（バッチは、開始の時点の選択を全部の行に使います）。**選択は保存されず**、ページを開き直すと既定に戻ります。送り方は操作パネルと同じで、Off のときは 3 つとも要求に載せません。On のあいだ、選択の書き方 `{…|…}` の中にある `<lora:...>` と、`__name__` のような書き方を含む `<lora:...>` は、画面では取り出さず、サーバーが展開してから適用します（このとき LoRA の名前は、大文字と小文字を区別して探されます。画面で取り出す `<lora:...>` は、大文字と小文字を区別せずに探されます）。
- **MCP での設定**: `submit_generate` と `submit_chain` の引数 `dynamic_prompts_enabled`（既定 `False`）・`dynamic_prompts_link_seed`（シード連動。既定 `False`）・`dynamic_prompts_write_template`（メタデータに元のプロンプトも記録。既定 `True`）で選びます。`dynamic_prompts_enabled` が `False` のときは、3 つとも要求に載せません（操作パネルと同じ送り方です）。
- **基本記法**: `{a|b|c}` 選択、`{2::red|0.5::blue}` 重み、`{2$$ and $$a|b|c}` や `{1-3$$, $$a|b|c}` 複数選択、`__name__` / `__folder/name__` / `__prefix-*__` ワイルドカード参照、`#` コメント、`\{ \} \| \\ \# \_` エスケープに対応します。ワイルドカードに循環参照（例：`a → b → a`）がある場合は生成開始前に **422**（`DYNAMIC_PROMPT_CYCLE`）で停止し、展開結果が空になった場合も **422**（`DYNAMIC_PROMPT_EMPTY`）で停止します。
- **`<lora:...>` の扱いと局所最小除去**: 共通プロンプト（およびそこから展開された選択構文・ワイルドカード）内の `<lora:...>` は展開後に抽出して適用します。一方、**Chained の個別プロンプトおよびネガティブプロンプトでは LoRA（`<lora:...>`）を指定できません**（LoRA は共通プロンプト側で指定してください。個別プロンプト・ネガティブプロンプト内の `<lora:...>` は適用されず本文から除去されます）。`<lora:...>` 除去時はプロンプト全体の空白・改行・インデントを撹乱しない局所最小除去（MiniMax H3 の構造化プロンプト保護）を行います。

API フィールド・メタデータ構造・エラーコードの正本は [`Videomni_Backend_Specification.md`](Videomni_Backend_Specification.md) §6.2・§6.6・§6.8・§11 です。

### 非CFGネガティブプロンプト（NAG）

蒸留版の LTX は CFG（Classifier-Free Guidance。正負2パスの denoise でネガティブプロンプトを効かせる従来手法）が `guidance_scale=1.0` に凍結されているため、従来型のネガティブプロンプトは何も効きません。**NAG（Normalized Attention Guidance）** は、cross-attention（テキストと映像/音声の対応を取る注意機構）の出力レベルで正負のプロンプト出力を外挿・正規化・ブレンドすることで、CFG の2パス化なしに1パスのままネガティブプロンプトを効かせる非CFG手法です。単発 Generate（`/generate`）・Clip Chain（`/generate/chain`）・バッチA2V の**全経路で使えます**。NAG と VSF の使い分けは [`Docs/VSF_README_NOTES.md`](Docs/VSF_README_NOTES.md) が正本です。

**API**（`GenerateRequest` / `GenerateChainRequest` 共通）:

| フィールド | 型 | デフォルト | 範囲 | 説明 |
|-----------|----|-----------|------|------|
| `nag_enabled` | bool | `false` | — | ONにするとNAGが有効になる。ONで`negative_prompt`が空だと422 |
| `nag_scale` | float | `11.0` | `1.0`〜`20.0` | 負プロンプトをどれだけ強く外挿するか |
| `nag_tau` | float | `2.5` | `1.0`〜`10.0` | ノルムの頭打ち上限（暴れ防止） |
| `nag_alpha` | float | `0.25` | `0.0`〜`1.0` | 正出力とのブレンド比率 |

`negative_prompt` にも文字数の上限はありません。既定値 11.0/2.5/0.25 は、先行実装 [kijai/ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) の `LTX2_NAG` に準拠したものです。**`nag_alpha` を 0 にしても「NAG なし」とまったく同じ絵にはなりません**——切りたいときはチェックボックス（`nag_enabled`）を外してください。

**GUI**: 共有プロンプト欄の直下（Generate/Clip Chain 両タブの外）にある「Negative Prompt」アコーディオンから使います。テキスト欄は既定では入力不可（グレーアウト）で、「non-CFG Negative」チェックボックスをONにすると編集可能になり、下の3スライダー（scale/tau/alpha）も効くようになります。**コスト**: cross-attention の計算が正負2回に増えます（自己注意は増えないため全体では数%〜15%程度の増加）。VRAM は negative context とゲート用の中間テンソル分だけ増えます（768p 帯で数百MB程度）。設計判断・非対称設計（AdaLN変調の扱い）の根拠は [`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §38 にあります。

### 生成の高速化（Acceleration）

生成そのものを速くするための切替を、設定画面の「Acceleration（生成の高速化）」という区画にまとめてあります（AviUtl2 の操作パネルなら Settings、Gradio UI なら Settings タブ）。**項目は7つで、これは両方の UI で共通です。** このほかに、MiniMax H3 専用の **Fast VAE** の行があり、**pi-H3** と **Sol-H3-VAE** のどちらか 1 つを選べます（AviUtl2 の操作パネルの Settings と、Gradio UI の Settings タブ。Gradio UI では Generate タブ〔単発・A2V・バッチ A2V〕とクリップ連結（MiniMax H3）タブと Edit（MiniMax H3）タブに効きます。下の「[pi-H3](#pi-h3)」と「[Sol-H3-VAE](#sol-h3-vae)」）。同じく MiniMax H3 専用の **Spark-H3** が、Attention の行のすぐ下にあります（両方の UI。下の「[Spark-H3](#spark-h3)」）。さらに、MiniMax H3 専用の **参照素材の潜在の常駐** と **テキストエンコーダーのまとめ読み**、3 つのベースモデルで使える **テキストエンコーダーの条件付けのキャッシュ** の 3 つの行があります（両方の UI。下の「[参照素材の潜在の常駐](#keep-reference-latents)」「[テキストエンコーダーの条件付けのキャッシュ](#keep-text-conditioning)」「[テキストエンコーダーのまとめ読み](#te-combined-read)」）。 **「どのモデルでも使えない項目」はありませんが、「そのモデルでは使えない項目」はモデルごとにあります**——LTX 2.5 では PrunaVAED が、LTX 2.3 では埋め込み処理器の常駐が、MiniMax H3 ではこの 2 つがどちらも使えません。逆に VRAM 16GB mode は MiniMax H3 専用で、LTX 2.3・LTX 2.5 では使えません。**どちらの UI でも、使えない行は単に表示されません。**

| 項目 | 選択肢 | LTX 2.3 での状態 | LTX 2.5 での扱い | MiniMax H3 での扱い |
|------|--------|------------------|------------------|---------------------|
| Fused GGUF Dequantization Kernel（GGUF逆量子化の1カーネル化） | Off / On | **実装済み**。既定は on | **実装済み**。既定は on | **無視されます**（GGUF の重みを持たないため。指定してもエラーにはなりません）。操作パネルと Gradio では、この行を表示しません |
| Attention（注意機構の実装） | `sdpa` / `sage attention` | **実装済み**。既定は `sage attention` | **実装済み**。既定は `sage attention` | **実装済み**。既定は `sage attention` |
| Block-swap prefetch（先読みblock swap） | Off / On | **実装済み**。既定は on | **実装済み**。既定は on | **実装済み**。既定は on |
| モデル骨格の常駐（keep_resident） | Off / On | **実装済み**。既定は off | **実装済み**。既定は off | **実装済み**。既定は off（中身は §7.6） |
| 埋め込み処理器の常駐（keep_resident_embeddings） | Off / On | **この項目はありません**。**AviUtl2 の操作パネルでも Gradio UI の Settings タブでも、この行そのものが見えません**。API へ指定すると **422** | **実装済み**。既定は off | LTX 2.3 と同じく**この項目はなく**、行は見えません。API へ指定すると **422** |
| VAE（映像の復元処理） | Default / PrunaVAED | **実装済み**。既定は Default（＝off） | Default のみ。PrunaVAED は **422**。**AviUtl2 の操作パネルでも Gradio UI の Settings タブでも、この行そのものが見えません** | LTX 2.5 と同じく Default のみで、行は見えません。PrunaVAED は **422** |
| VRAM 16GB mode（ノイズ除去の計算の分割） | Off / On | **この項目はありません**。行は見えません。API へ `true` を指定すると **422** | LTX 2.3 と同じく**この項目はなく**、行は見えません。API へ `true` を指定すると **422** | **実装済み**。既定は on（中身は §7.6） |
| pi-H3（少ないステップの生成） | off / 4steps / 2steps / v15_4steps / v15_2steps（4steps と 2steps が v1.0、`v15_` の 2 つが v1.5。両方の UI とも「Fast VAE」の行の pi-H3(v1) 4s・pi-H3(v1) 2s・pi-H3(v1.5) 4s・pi-H3(v1.5) 2s） | **この項目はありません**。行は見えません。API へ off 以外を指定すると **422** | LTX 2.3 と同じく**この項目はなく**、行は見えません。API へ off 以外を指定すると **422** | **実装済み**。既定は off（中身は下の「[pi-H3](#pi-h3)」） |
| Sol-H3-VAE（軽量化した映像の復元処理） | off / on（両方の UI とも「Fast VAE」の行の Sol） | **この項目はありません**。行は見えません。API へ `true` を指定すると **422** | LTX 2.3 と同じく**この項目はなく**、行は見えません。API へ `true` を指定すると **422** | **実装済み**。既定は off（中身は下の「[Sol-H3-VAE](#sol-h3-vae)」） |
| Spark-H3（注意の計算を間引く） | Off / Spark-H3（操作パネル）・チェックボックス（Gradio UI）。オンのときだけスライダー 2 本が効く | **この項目はありません**。行は見えません。API へ `true` を指定すると **422** | LTX 2.3 と同じく**この項目はなく**、行は見えません。API へ `true` を指定すると **422** | **実装済み**。既定は off（中身は下の「[Spark-H3](#spark-h3)」） |
| 参照素材の潜在の常駐（keep_reference_latents） | Off / On | **この項目はありません**。行は見えません。API へ `true` を指定すると **422** | LTX 2.3 と同じく**この項目はなく**、行は見えません。API へ `true` を指定すると **422** | **実装済み**。既定は off（中身は下の「[参照素材の潜在の常駐](#keep-reference-latents)」） |
| テキストエンコーダーの条件付けのキャッシュ（keep_text_conditioning） | Off / On | **実装済み**。既定は off。プロンプトの文字列ごとに使い回す | **実装済み**。既定は off。そのジョブのプロンプトの全部（ネガティブプロンプトと Chained の全クリップを含む）が前回と同じときだけ使い回す | **実装済み**。既定は off（中身は下の「[テキストエンコーダーの条件付けのキャッシュ](#keep-text-conditioning)」） |
| テキストエンコーダーのまとめ読み（te_combined_read） | Off / On | **この項目はありません**。行は見えません。API へ `true` を指定すると **422** | LTX 2.3 と同じく**この項目はなく**、行は見えません。API へ `true` を指定すると **422** | **実装済み（実験的な機能）**。既定は off（中身は下の「[テキストエンコーダーのまとめ読み](#te-combined-read)」） |

**GGUF逆量子化の1カーネル化と先読み block swap を LTX 2.5 で併用したときの生成時間は、実測で 102.86 秒 → 39.28 秒＝61.8%短縮です。** 出力そのものは変わらず、**固定の検証用ジョブ17本すべてで動画のファイルが1バイトも変わっていない**ことを確認しています。残る PrunaVAED だけは LTX 2.5 で **422** で断られます——利用者が意図して on にしたときだけ付くものなので、効かないまま黙って通すより断ったほうが親切だという判断です（詳しくは §7.1 と [`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §75・§76・§77）。

**選び方**: 既定の `sage` は [SageAttention 2.2.0](https://github.com/thu-ml/SageAttention)（量子化を使って注意機構の計算そのものを速くする外部カーネル）を使い、**生成が速くなります**。`sdpa` は PyTorch 標準の実装です。切替はラジオボタンを押すだけで、サーバーの再起動もモデルの読み込み直しも要りません。AviUtl2 の操作パネルでは選んだ内容が保存され、次に開いたときも保たれます（Gradio UI では保存されません）。

**どれくらい速いか**: 開発機（RTX 4070 Ti SUPER 16GB）での実測は次のとおりです。

| ベースモデル | 条件 | `sdpa` | `sage` | 倍率 |
|---|------|--------|--------|------|
| LTX 2.3 | 720p（1280×768）・257 フレーム | 261.4 秒 | 224.3 秒 | **1.17 倍** |
| LTX 2.3 | 同上・二段目（stage 2）だけを見た場合 | 32.76 秒/ステップ | 20.95 秒/ステップ | **1.56 倍** |
| LTX 2.3 | i2v（画像からの動画生成）＋NAG・1344×1728・153 フレーム | 460.63 秒 | 366.85 秒 | **1.26 倍** |
| LTX 2.3 | 512×320・121 フレーム | 80.8〜83.1 秒 | 77.8〜87.5 秒 | **0.95〜1.04 倍**（効かない） |
| **LTX 2.5** | 1280×768・2 クリップ×121 フレーム（クリップ連結） | 119.5 秒 | 108.5 秒 | **1.10 倍** |
| **LTX 2.5** | 1280×768・121 フレーム・二段目（stage 2）だけを見た場合 | 27.74 秒 | 22.71 秒 | **1.22 倍** |

VRAM の使用量は実測で変わりません（LTX 2.3 でピークの差は 0.08% 以内、LTX 2.5 では 0.31% 以内）。

> **⚠ 効き目は動画の大きさに強く左右されます。** `sage` が速くするのは注意機構の計算だけなので、**その計算量が大きいほど効きます**——大きい画面・長い尺ほど効き、**小さい画面（512×320 級）ではほとんど効かないか、かえって遅くなることがあります**（上の表の 0.95 倍の行がそれです）。また、`sage` が触れない区間（文章の読み取りと動画への書き出し）が全体の4分の1ほどあるため、二段目だけを見た倍率がそのまま全体の倍率になることはありません。**`sage` なら必ず速い、というものではありません。**

> <a id="sage-seed-note"></a>**⚠ `sage`（既定）と `sdpa` では、同じシードを指定しても生成結果の細部が変わります。** 計算に使う数値の精度が違うためで、
> 不具合ではありません。構図や被写体といった大枠は同じままで、質感やノイズの出方といった細かいところが変わります
> （実測での差は PSNR〔ピーク信号対雑音比。元の絵との違いを 1 つの数値にしたもので、単位は dB。数値が大きいほど元の絵に近い〕で 27〜28dB 程度）。**以前 `sdpa` で作った動画とまったく同じものを作り直したい場合は、`sdpa` を
> 選んでください。** この注意は、3 つのベースモデルのどれにも当てはまります。
> **この注意書きが `sage` についての正本**で、他の箇所（§7 の制限事項や §8 の MCP 注意事項）はここを参照します。
>
> **2026-12-23 の更新で、既定が `sdpa` から `sage` に変わりました。** 更新のあとの動きは、使い方によって違います。
>
> - **Gradio UI・MCP・API**: 指定していなければ `sage` になります。
> - **AviUtl2 の操作パネルを前から使っている方**: 保存されている選択のままです（変えていなければ `sdpa`）。`sage` にするには、Settings で選び直してください。
> - **サーバーだけを更新して、プラグインを入れ直していない方**: 画面で `sdpa` を選んでいても `sage` で動きます。プラグインを入れ直してください（§1「更新のしかた」の 3）。

**使えない環境ではどうなるか**: `sageattention` が入っていない環境（古い手順で作った仮想環境など）でも、入っていても GPU で動かない環境でも、**エラーにはならず、自動的に `sdpa` に切り替わって最後まで生成されます**（3 つのベースモデルで同じです。GPU で動くかどうかは、MiniMax H3 ではモデルの読み込みのときに 1 回だけ試し、LTX では生成の途中で動かなかったときに切り替えます）。利用可否は `GET /status` の `acceleration.sage_available` で確認できます（LTX と、MiniMax H3 を読み込む前は、入っているかどうかだけを表します）。使えないと分かっているとき、操作パネルでは `sage attention` のボタンが選べなくなり、`sdpa` が選ばれた表示になります（保存した選択は変わりません）。実際にどちらで生成されたかは `outputs/{ジョブID}/metadata.json` の `attention_used`（`"sdpa"` / `"sage"` / `"sage->sdpa"`）で確認できます。

> **最初の1本だけ遅く感じることがあります。** `sage` は内部で triton という仕組みを使い、その初回にだけ「JIT コンパイル」（実行時にカーネルを組み立てる処理）が走るためです。2本目以降は本来の速さになります。速度を測って比べたい場合は、この点と、**worker プロセスの最初のジョブだけ約 8% 速い**という癖の両方を踏まえて、`sdpa` と `sage` を交互に流して隣り合う組で比べてください（詳細は [`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §43.6）。

**API から使う場合**: `POST /generate` と `POST /generate/chain` のどちらにも `attention_backend`（`"sage"` または `"sdpa"`、既定 `"sage"`）を指定できます。詳しい設計判断・検証結果は [`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §43 を参照してください。

### 先読みblock swap（`block_swap_prefetch`）

block swap（VRAM を節約するために transformer のブロックを CPU と GPU のあいだで出し入れする既定の仕組み）の転送を、計算とは別の CUDA stream で先回りさせて待ち時間を隠す機能です。Settings の Acceleration 区画にある「Block-swap prefetch」トグルで、Attention と同じくジョブ単位で切り替えられます。**既定は on** です。

`sage` と違い、**転送方式だけを変えるので出力は変わりません**——同じシードなら off/on でビット単位で完全に同じ動画になります。LTX 2.3 の実測（768p/257フレーム、交互対比較3組）で平均約14.7%短縮、VRAM の増加はほぼ0です。off にすると従来の同期スワップへ戻ります（block swap 自体が無効な設定では、on/off にかかわらず何も起きません）。LTX 2.5 で単独で使ったときは**平均 25.3%短縮**で、こちらも**固定の検証用ジョブ17本すべてで動画のファイルが1バイトも変わりません**（[`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §44・§75）。

> **メインメモリを約416MB（207.9MB × 2枠）、サーバーを起動しているあいだずっと使います。** 重みを CPU から GPU へ
> 速く渡すために、OS が動かせない形で確保した受け渡し用の枠（ページ固定メモリ）を2つ持ち続けるためです。
> **この枠はジョブが終わっても返しません。off にしても返りません。解放されるのはサーバーを再起動したときだけです**
> ——枠を手放す処理は「block swap の仕組みそのものを取り外す」経路にしかなく、本番の運転ではその経路を通らないためです
> （枠を作り直すには 100ms 前後かかるうえ、長く動かしたプロセスほど確保に失敗しやすくなるので、
> 作っては返すのではなく持ち続ける設計にしてあります）。枠の大きさはモデルの最も大きなブロックに合わせて決まるので、
> LTX 2.3 では 253.8MB × 2枠（約508MB）になります。**LoRA を使うと最も大きなブロックがそのぶん育つので、枠も一緒に
> 大きくなります**（LTX 2.3 の実測で 260.8MB／266.8MB／277.9MB × 2枠。使う LoRA の大きさによって変わります）。

### GGUF逆量子化の1カーネル化（`fused_gguf_dequant_kernel`）

GGUF ファイルの中で圧縮された形で持っている重みを計算に使える形へ展開する処理（逆量子化）を、**これまでの18〜33個の細かい GPU 処理から、量子化形式ごとに1個の GPU 処理へまとめた**機能です。Settings の Acceleration 区画のトグルで、他の項目と同じくジョブ単位で切り替えられます。**既定は on** です。

先読みblock swap と同じく、**展開の手順しか変えないので出力は変わりません**。LTX 2.3 の実測（768p/257フレーム、交互対比較3組）で**約17.5%短縮**（144.5秒 → 119.2秒）、LTX 2.5 では生成時間の中央値が **99.95秒 → 65.72秒**で、**映像を作る本体だけでなく、文章を読み取る部分（テキストエンコーダ）にも効いて**います。この環境で動かせない場合（Triton が入っていない等）は自動的に従来の方法へ戻り、生成そのものは止まりません。実際に効いたかどうかはメタデータの `fused_gguf_dequant_kernel_used`（`"off"` / `"on"` / `"on->off"`）で確認できます（[`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §51・§75）。

### モデル骨格の常駐（`keep_resident`）

生成のたびに作り直している**モデルの「骨格」**（GGUF ファイルから組み上げた重みの一覧とモジュールの構造。DiT 約 16.5GB ＋ Gemma 約 8〜9GB）を、次のジョブでもそのまま使い回す機能です。Settings の Acceleration 区画にある「モデル骨格の常駐（ジョブ間キャッシュ）」トグルで切り替えます。**既定は off** です。

効くのは毎回の生成の先頭に乗っている待ち時間（前処理）だけで、開発機での実測は **68.6〜75.0 秒 → 5.32 秒**でした。2本目以降の生成から効くので、シードを変えて何本も試すときやバッチを流すときに差が出ます。**生成結果は変わりません**——同じシードなら on/off でビット単位まで同じ動画になります。GPU 側には何も置かないため、VRAM の使用量も変わりません。

> **⚠ 使うときはメインメモリ 64GB 以上を推奨します。** 骨格を持ち続けるぶん、**約 20GB のメインメモリを常時占有**します（実測 19.4GB）。既定を off にしてあるのはこのためで、**off に戻せば解放されます**（ただし OS がメモリを完全に返すまでには少し間があります）。32GB 級のマシンで on にすると、ページファイルへの追い出しが起きて逆に遅くなることがあります。

一部の設定とは併用できません。`dit_cpu_load` か先読み block swap を off にしている場合は、警告を出したうえで**そのジョブだけ自動的に off** になって最後まで生成されます（メモリが二重に必要になるため）。GGUF の逐次量子化を off にしている場合だけは、生成結果が壊れる（LoRA を融合した重みがキャッシュに焼き付く）ので**エラーで止まります**。実際にどう扱われたかは `metadata.json` の `keep_resident_used`（`"off"` / `"on"` / `"on->off"`）で確認できます。**API から使う場合**は `POST /generate` と `POST /generate/chain` のどちらにも `keep_resident`（真偽値・既定 `false`）を指定できます（[`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §48）。

#### LTX 2.5 での常駐

**LTX 2.5 でもこのトグルが効きます。既定は off です。** ただし**同じ名前でも中身は別物**です——LTX 2.3 が抱え込むのは全部品の骨格（約 20GB）ですが、**LTX 2.5 が抱えるのは文章を読み取る部分（Gemma 4 テキストエンコーダ）の重み1つだけ**で、**常駐に使うメインメモリは実測 7.7GiB** です。

- **効くのは2本目以降です。** 2本目からは重みの組み立て（6〜8秒）が **0.4秒**になり、**生成そのものが実測で 27.6秒 → 20.5秒＝約25%短縮**されます（連結生成では約5秒の短縮）。**出来上がる動画は1バイトも変わりません。**
- **VRAM は増えません。** off に戻すとそのジョブの先頭で解放され（ログに「released 7.68 GiB」と出ます）、もう一度 on にすると組み立てを1回だけ払い直します（実測 4.4秒）。
- **併用の制限も自動 off もありません。** `keep_resident_used` に出る値は **`"on"` か `"off"` の2つだけ**で、LTX 2.3 で出ることのある `"on->off"` は出ません。
- **メインメモリの目安**: LTX 2.5 は常駐 off のときでも生成中に約 26GiB まで使います。常駐を on にする場合は、安全側に見積もって **合計 約 34GiB** を見ておいてください（§1「ハードウェア要件」。実測は [`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §76）。

<a id="keep-resident-embeddings"></a>
### 埋め込み処理器の常駐（`keep_resident_embeddings`）

**この項目は LTX 2.5 専用です。** 上の「モデル骨格の常駐」と違い、**LTX 2.3 にはこの部品自体がありません**——そのため**LTX 2.3 を選んでいるあいだは、AviUtl2 の操作パネルの Settings でも Gradio UI の Settings タブでも、この行そのものが見えません**（PrunaVAED を LTX 2.5 で隠すのと同じ扱いで、向きだけが逆です）。API へ直接指定した場合は LTX 2.3 で **422** になります。

**埋め込み処理器**（embeddings processor）は、プロンプトを読み取ったあとの内部表現を整える部品です。生成のたびに自分の GGUF ファイルから組み直していたこの部品を、**次のジョブでもそのまま使い回す**のがこの機能です。Settings の Acceleration 区画にある「Embeddings processorの常駐（LTX 2.5）」トグルで切り替えます（Gradio UI の Settings タブにも同じチェックボックスがあります）。**既定は off** です（画面のラベルだけ原語のままです。この文書では日本語で「埋め込み処理器」と呼びます）。

- **効くのは2本目以降です。** 1本目は組み立てるので、これまでどおりの時間がかかります。**2本目からはその組み立てが 0.58秒になります**（1本目は 5.47秒でした）。組み立てに払っていた**3〜5秒がまるごと省かれる**ということです。
- **出来上がる動画は1バイトも変わりません。** 同じ部品を作り直さずに使い回すだけなので、速くなるだけです。
- **GPU（VRAM）は増えません。代償はメインメモリで、常駐は実測 4.66GiB（およそ 5GB）です。**
- **上の「モデル骨格の常駐」とは別のスイッチで、常駐する相手も別物です**（あちらは文章を読み取る部分＝テキストエンコーダの重み）。**両方 on にすると、メインメモリの増分は足し算になります**——片方が他方を含んでいるわけではありません。**メモリに余裕がない場合は、片方だけを on にする使い方もできます。** 両方 on にするときの合計の目安は §1「ハードウェア要件」にあります。
- **off に戻すと、そのジョブの先頭で解放されます**（ログに「released 4.64 GiB」と出ます）。
- **併用の制限も自動 off もありません。** `keep_resident_embeddings_used` に出る値は **`"on"` か `"off"` の2つだけ**です。

**API から使う場合**: `POST /generate` と `POST /generate/chain` のどちらにも `keep_resident_embeddings`（真偽値・既定 `false`）を指定できます。**連結生成でも1つの設定がチェーン全体に効き、組み立ては1ジョブにつき1回**なので、節約されるのは**次のジョブの組み立て**であって、チェーンの内側ではありません（`keep_resident` と同じ読み方です）。実測とゲートの記録の正本は [`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §92 です。

### 枝刈り版の映像VAEデコーダ（PrunaVAED・`vae_mode`）

映像の復元処理（生成の最後に、内部表現から実際の映像フレームを作る処理）を、**枝刈り**（pruning＝寄与の小さい部分を削ること）と**蒸留**（distillation＝軽くしたモデルに元の出力を教え込むこと）を施した軽量なデコーダへ差し替える機能です。上流は [Pruna AI](https://huggingface.co/PrunaAI/PrunaVAED) が公開している LTX-2.3 専用のデコーダで、これを当方で LTX-2.3 のエンジンが直接読める形（約690MB の単体ファイル）へ変換し、`setup.bat` が他のモデルと一緒に取得します。Settings の Acceleration 区画にある「VAE」の Default / PrunaVAED で、他の項目と同じくジョブ単位で切り替えられます。**既定は Default です。**

> <a id="prunavaed-quality-note"></a>**⚠ PrunaVAED を選ぶと、出力品質がわずかに低下する可能性があります。** 別のデコーダで映像を作るので、`sage` と
> 同じく「絵が変わる」種類の切替です。同一シードでの見比べでは「劣化は肉眼ではほとんど分からない」水準
> でしたが（客観指標では PSNR 36.06dB・SSIM〔構造類似度。2 つの映像がどれだけ同じ構造をしているかを 0〜1 で表す指標で、1 に近いほど同じ〕0.9854〔輝度〕）、**以前つくった動画とまったく同じものを作り直したい
> 場合は Default を選んでください**。既定を Default のままにしてあるのは、アップデートによって利用者の生成結果が
> 黙って変わることを避けるためです。**この注意書きが PrunaVAED についての正本**で、他の箇所（§7・§8）はここを参照します。
>
> **LTX 2.5 を選んでいるときは PrunaVAED そのものが使えません**——重みファイルの有無にかかわらず 422 で断られます
> （枝刈りデコーダは LTX 2.3 用のもので、LTX 2.5 には対応物がありません。§7「制限事項」）。

**PrunaVAED に対応していないベースモデルを選んでいる間は、AviUtl2 の操作パネルの Settings から「VAE」の行と注意書きがまるごと見えなくなります**（灰色にするのではなく非表示です。422 で断られる項目であって「受け付けるけれど効かない」たぐいではないため、こちらにしてあります）。同時に、ブラウザに残っていた選択も Default へ書き戻されます。**そのかわり、LTX 2.3 → LTX 2.5 → LTX 2.3 と往復すると、PrunaVAED の選択は Default に戻っています**（これは仕様です）。使いたいときは手で選び直してください。選び直すまでは快適上限のマーカーが Default 構成の低いほうの線を指しますが、**これは実際の設定を正しく映した結果です**。**Gradio UI の Settings タブも同じように隠します**——読み込んであるベースモデルが PrunaVAED に対応していなければ「VAE」の行が見えなくなり、選択も Default へ書き戻されます（ページを開いたとき・Refresh を押したとき・Load でモデルを切り替えたときの3回とも判定し直します）。**そのため、Gradio UI から PrunaVAED を選んで 422 になる経路も塞がっています。**

**どれくらい速いか**: 720p（1280×768）・257 フレームの実測（交互対比較4組）で、**1本あたり平均 12.5 秒短縮**（119.2 秒 → 106.7 秒＝約10.5%）。映像の復元処理そのものは 32.5 秒 → 20.2 秒（**1.61 倍**）で、短縮のほぼ全部がこの区間で説明できます。**VRAM の予約量は約 2.6GB 減ります**（13,911MB → 11,276MB）。動画が長いほど・解像度が高いほど効きやすくなります。**枝刈りデコーダのファイルが見つからない場合**は、エラーにはならず通常のデコーダで最後まで生成されます（ファイルを戻せば次のジョブからまた使われます。サーバーの再起動は要りません）。

**API から使う場合**: `POST /generate` と `POST /generate/chain` のどちらにも `vae_mode`（`"default"` または `"prune_vaed"`、既定 `"default"`）を指定できます。**フィールドの値が `"prune_vaed"` と綴られているのは、この機能を用意した当時の名前の誤記がそのまま外部仕様になったためです**（正しい名前は PrunaVAED）。値を変えると既存の利用者を壊すので、表示名だけを直してあります。なお、VRAM 節約のための `vram_optimization.vae_tiling`（タイル分割）とは**まったく別の設定**です。実際にどちらで生成されたかは `metadata.json` の `vae_mode_used` で確認できます（**LTX 2.5 では意味が変わり、載っているデコーダの実名〔現行の構成では `"conv"`〕がそのまま入ります**。[`Videomni_Backend_Specification.md`](Videomni_Backend_Specification.md) §6.6）。設計判断・重みの変換手順・実機ゲートの実測値は [`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §52 にあります。

### <a id="pi-h3"></a>pi-H3（MiniMax H3 の少ないステップの生成・`pi_h3`）

MiniMax H3 を、4 ステップまたは 2 ステップで生成する高速化です。少ないステップで仕上がるように学習し直した差分を本体の重みに当て、最後の映像の復元も専用の軽い仕組みで行います。**配布元の pi-H3 には v1.0 と v1.5 の 2 つの版があり、両方を並べて置いて、ジョブごとにどちらかを選べます。** AviUtl2 の操作パネルでは、Settings の「生成の高速化」にある **Fast VAE** のドロップダウンで、pi-H3(v1) 4s / pi-H3(v1) 2s / pi-H3(v1.5) 4s / pi-H3(v1.5) 2s のどれかを選びます（使わないときは Off）。他の項目と同じく、ジョブ単位で切り替えられます。**既定は off です。** 選んだ内容は保存され、AviUtl2 を起動し直しても保たれます。重みは `models\MiniMaxH3\VAE\pi-H3\` に置きます。

- **v1.5 について**: 配布元（[`Lakonik/pi-H3`](https://huggingface.co/Lakonik/pi-H3)）のモデルカードによると、v1.5 は v1.0 より画像から動画を作るときの一貫性が上がり、ちらつきもわずかに減っていますが、プロンプトの影響を受けやすく、詳しいプロンプトが勧められています。同じプロンプトと seed でも、v1.0 と v1.5 では結果が変わります。
- **pi-H3 のどれかを選んでいるあいだ、ステップ数と Shift（映像・音声）のスライダーは、選んだ方式の値で固定され、動かせません。** 値は、4s（v1.0・v1.5）がステップ数 4・映像の Shift 12・音声の Shift 3、2s（v1.0・v1.5）が 2・12・3 です。マウスを乗せると理由が出ます。off に戻すと、この 3 つは既定値に戻ります。Single・Chained・Edit（Retake・Outpainting・Inpainting）のどれでも同じです。
- **導入されていない版は、灰色で表示され、選べません。** 導入されていない版が 1 つでもあれば、ドロップダウンの下に「灰色の版は導入されていません。install-MiniMaxH3-pi-H3.bat で追加できます。」と 1 行出ます。起動中に導入したときは、約 10 秒で選べるようになります。前に選んで保存した版のファイルが無いと分かったときは、選択が Off に戻ります。ファイルを入れ直したあとは、もう一度選んでください。
- **LTX 2.3・LTX 2.5 を選んでいるあいだは、この行が見えません。** 選択は off へ戻ります（H3 に戻しても off のままです）。
- **断られたときは**、「生成」の下に、サーバーが返した説明の文が 1 行足されて出ます（たとえば重みのファイルが無いときは、ファイル名の入った文）。
- **Gradio UI**: Settings タブの「生成の高速化」の区画にある「Fast VAE」の pi-H3(v1) 4s・pi-H3(v1) 2s・pi-H3(v1.5) 4s・pi-H3(v1.5) 2s から選びます。導入されていない版は、選択肢に出ません（導入したあとは、Settings タブの「モデル一覧を更新」を押すか、ページを開き直すと出ます）。効くのは **Generate タブ（単発・A2V・バッチ A2V）・クリップ連結（MiniMax H3）タブ・Edit（MiniMax H3）タブ** です（バッチ A2V は、開始の時点の選択を全部の行に使います）。選んでいるあいだ、Generate タブ・クリップ連結（MiniMax H3）タブ・Edit（MiniMax H3）タブのステップ数と Shift のスライダーは固定され、下に固定の理由の 1 行が出ます。**選択は保存されません**（ページを開き直すと off に戻ります）。
- **MCP**: `submit_generate` と `submit_chain` の引数 `pi_h3`（`"off"`〔既定〕・`"4steps"`・`"2steps"`〔この 2 つが v1.0〕・`"v15_4steps"`・`"v15_2steps"`〔この 2 つが v1.5〕）で選びます。選んだときは、ステップ数と shift を指定しないでください（選んだ方式の値で動きます）。どの版が導入されているかは、`backend_status` の `status.pi_h3.available` で分かります（導入されていない版を選ぶと **422**）。
- **API**: `POST /generate` と `POST /generate/chain` の `pi_h3` です（値は `"off"`・`"4steps"`・`"2steps"`・`"v15_4steps"`・`"v15_2steps"` の 5 つ。正本は [`Videomni_Backend_Specification.md`](Videomni_Backend_Specification.md) §6.2・§6.2b (i)）。どの版が導入されているか（ファイルがあり、大きさの下限を満たすか）は、`GET /status` の最上位の `pi_h3.available` に、選択ごとの真偽値で載ります。実際に使われたかは、メタデータの `pi_h3_used` で分かります（pi-H3 のジョブにだけ入り、選んだ値が入ります）。
- **重み**: 版ごとに `install-MiniMaxH3-pi-H3.bat` で取得します（§1 の「[pi-H3 を追加する](#install-pi-h3)」）。`install-MiniMaxH3.bat` では入りません。

> **⚠ 使う前に知っておいてほしいこと**
> - **Turbo LoRA や Turbo モデルとの併用は非推奨です。** pi-H3 のどれか（v1.5 を含む）を選んでいるあいだ、行の下に赤い文で同じ注意が出ます（注意だけで、生成は止まりません）。
> - **2steps は品質に課題があります**（4steps より細部が潰れたり、収束しきらない靄が残ったりします）。
> - **先頭に置いた絵から、数コマかけて絵柄や背景が変わることがあります**（特にイラストの絵。pi-H3 の性質として受け入れています）。
>
> 設計の判断の正本は [`Docs/MINIMAX_H3_DESIGN.md`](Docs/MINIMAX_H3_DESIGN.md) の裁定 107・裁定 118 と §6.7 です。

### <a id="sol-h3-vae"></a>Sol-H3-VAE（MiniMax H3 の軽量化した映像の復元処理・`sol_vae`）

MiniMax H3 の生成の最後に、内部表現から映像のフレームを作る処理（映像の復元処理）を、軽く作り直した復元処理（Sol-H3-VAE）に差し替えて速くする高速化です。ステップ数・Shift・LoRA はそのままで、復元処理だけが変わります。**既定は off です。** 重みは `models\MiniMaxH3\VAE\Sol\` に置きます。

- **Turbo LoRA と一緒に使えます。** ステップ数を固定しないので、Turbo LoRA の 4 ステップなど、ふだんの設定のまま選べます。
- **pi-H3 とは同時に使えません。** 「Fast VAE」では、どちらか 1 つしか選べません。API で両方を指定すると **422** で断られます。
- **重みのファイルが無いときは、通常の VAE で最後まで生成します**（エラーにはなりません）。**動画が大きすぎるとき**（長い連結など）も、通常の VAE で最後まで生成します。どちらで作られたかは、メタデータの `sol_vae_used` で分かります（`"on"` が Sol-H3-VAE、`"on->off"` が通常の VAE。Sol-H3-VAE を選んだジョブにだけ入ります）。
- **重みのファイルはあるのに形式が合わないとき**は、生成の最初でジョブが失敗し、合わなかった所を書いた文が出ます（壊れたファイルを入れ直すきっかけにしてください）。
- **AviUtl2 の操作パネル**: Settings の「生成の高速化」にある「Fast VAE」のドロップダウンで Sol を選びます。選んだ内容は保存され、AviUtl2 を起動し直しても保たれます。ステップ数と Shift のスライダーは固定されません。LTX 2.3・LTX 2.5 を選んでいるあいだは、この行が見えません（選択は Off に戻ります）。
- **Gradio UI**: Settings タブの「生成の高速化」の区画にある「Fast VAE」の Sol で選びます。効くのは **Generate タブ（単発・A2V・バッチ A2V）・クリップ連結（MiniMax H3）タブ・Edit（MiniMax H3）タブ** です。ステップ数と Shift のスライダーは固定されません。**選択は保存されません**（ページを開き直すと Off に戻ります）。
- **MCP**: `submit_generate` と `submit_chain` の引数 `sol_vae`（`True` / `False`〔既定〕）で選びます。
- **API**: `POST /generate` と `POST /generate/chain` の `sol_vae` です（正本は [`Videomni_Backend_Specification.md`](Videomni_Backend_Specification.md) §6.2・§6.2b (j)）。連結・V2V・Retake では、つないだあとの動画の大きさで、Sol-H3-VAE を使えるかが決まります。
- **重み**: `install-MiniMaxH3.bat` が取得します（§1 の「MiniMax H3 を追加する」の表）。

> **⚠ 使う前に知っておいてほしいこと**
> - **出力品質がわずかに低下する可能性があります。** 別の復元処理で映像を作るので、同じシードでも通常の VAE と細部が変わります。以前つくった動画とまったく同じものを作り直したいときは、off にしてください。
> - **128 画素ごとの格子状の線が出ることがあります**（肌や平坦な領域で出ると報告されています）。Sol-H3-VAE で報告されている現象で、配布元でも解決していません。気になるときは off にしてください。
>
> 設計の判断の正本は [`Docs/MINIMAX_H3_DESIGN.md`](Docs/MINIMAX_H3_DESIGN.md) の裁定 108 と §6.8 です。

### <a id="spark-h3"></a>Spark-H3（MiniMax H3 の注意の計算を間引く高速化・`spark_h3`）

MiniMax H3 のノイズ除去の本体の注意の計算（映像と音声の各部分が、互いをどれだけ参照するかの計算）を、効きの大きい一部だけ正確に計算し、残りをまとめて近似することで速くする高速化です。作者（GitHub の [`zechengtang/Spark-H3`](https://github.com/zechengtang/Spark-H3)）の ComfyUI 版と同じ計算を使います。Attention の `sdpa` / `sage attention` に重ねて使い、間引かないステップは、選んでいる `sdpa` / `sage attention` で計算します。**既定は off です。**

- **どれくらい速いか**: 開発機（RTX 4070 Ti SUPER 16GB）で、Turbo LoRA の 4 ステップ・5 クリップの Chained・`sage attention` の生成が、全体で 769 秒から 685 秒になりました（割合 20%・フル演算するステップ数 1）。ほかの条件の数値は [`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §238 です。
- **AviUtl2 の操作パネル**: Settings の「生成の高速化」の Attention の欄で、「sdpa / sage attention」の行のすぐ下にある「Off / Spark-H3」の行で選びます。「Spark-H3」を選んでいるあいだだけ、その下にスライダーが 2 本出ます（Off にすると隠れますが、値は保存されたままです）。選んだ内容は保存され、AviUtl2 を起動し直しても保たれます。LTX 2.3・LTX 2.5 を選んでいるあいだは、この行が見えません（選択は Off に戻ります。2 本のスライダーの値は残ります）。
  - **フルで演算する割合**（1〜50%。既定 20%）: 正確に計算する部分の割合です。10% と 20% の位置に白い印があり、この間が推奨の範囲です。
  - **フル演算するステップ数**（0〜10。既定 2）: 最初のこの数のステップは、間引かずに計算します。総ステップ数の 2 割が目安です（4 ステップなら 1、8 ステップなら 2、20 ステップなら 4）。
- **効かないとき**: 次の 2 つのときは、Spark-H3 は働かず、間引かない計算で最後まで生成します。生成ボタンの下に黄色い注意文が出ます（注意文が出ても、生成ボタンは押せます）。Single・Chained・Edit（Retake・Inpainting・Outpainting）のどれでも同じです。
  - **総ステップ数が「フル演算するステップ数」以下のとき**: 「Stepsが少ないため、Spark-H3が効きません。Settings画面で「フル演算するステップ数」を下げてください。」と出ます。Fast VAE で pi-H3 を選んでいるときは、pi-H3 が決めるステップ数（4 か 2）で判定します。
  - **短い動画のとき**（解像度とフレーム数が小さく、計算する量が一定より少ないとき）: 「短い動画ではSpark-H3が効きません。」と出ます。Chained では、1 本でも短いクリップがあると出ます。この判定はプロンプトの長さを数えない見積もりなので、境目のごく近くでは、注意文が出ても実際には Spark-H3 が働くことがあります。
- **使えない環境ではどうなるか**: 部品が入っていない、または GPU が対応していない（§1 の「[対応する GPU 世代](#対応する-gpu-世代)」）ときは、「Spark-H3」のボタンが押せず、マウスを乗せると「この環境では Spark-H3 を使えません。」と出ます。MCP や Gradio UI から指定した場合も、エラーにはならず、Spark-H3 なしで最後まで生成します。
- **実際に効いたか**: メタデータの `spark_h3_used` で分かります（`"on"` が間引いて計算した、`"on->off"` が一度も間引かなかった。Spark-H3 を選んだジョブにだけ入ります）。効かなかった理由は `h3.spark_h3.reason` に入ります。
- **Gradio UI**: Settings タブの「生成の高速化」の区画で、Attention のすぐ下にある「Spark-H3」のチェックボックスと、2 本のスライダー（意味は上と同じ）で選びます。MiniMax H3 を選んでいるあいだは、チェックの有無によらず 2 本のスライダーが見えます。推奨の範囲と効かない条件は、説明文に書いてあります。生成ボタンの下の注意文は出ません。**選択は保存されません**（ページを開き直すと既定に戻ります）。
- **MCP**: `submit_generate` と `submit_chain` の引数 `spark_h3`（`True` / `False`〔既定〕）・`spark_h3_topk_ratio`（0.01〜0.5。既定 0.2）・`spark_h3_full_steps`（0〜10。既定 2）で選びます。使えるかどうかは `backend_status` の `status.acceleration.spark_h3_available` で分かります。
- **API**: `POST /generate` と `POST /generate/chain` の `spark_h3`・`spark_h3_topk_ratio`・`spark_h3_full_steps` です（正本は [`Videomni_Backend_Specification.md`](Videomni_Backend_Specification.md) §6.2・§6.2b (m)）。連結・V2V・Retake では 1 つの指定が全部のクリップに効き、「フル演算するステップ数」はクリップごとに数え直します。
- **部品**: `install-MiniMaxH3.bat` が入れます（§1 の「MiniMax H3 を追加する」）。

> **⚠ 使う前に知っておいてほしいこと**
> - **出力が変わります。** 計算の一部を近似するので、同じシードでも Spark-H3 を使わないときと同じ動画にはなりません。以前つくった動画とまったく同じものを作り直したいときは、off にしてください。
> - **動画の大きさを変えた最初の 1 回だけ、遅く感じることがあります。** 動画の大きさ（解像度とフレーム数の組）が変わった最初の 1 回だけ、部品の組み立てに 30〜45 秒かかるためです。2 回目以降は組み立て直しません（割合を変えても組み立て直しません）。
> - **快適上限マーカーの内側で使ってください。** 快適上限を超えて、VRAM に収まらずにメインメモリへ溢れる大きさでは、Spark-H3 を使うと、かえって大幅に遅くなることがあります（開発機では、VRAM 16GB mode を off にして快適上限を超えた生成で、1 本に 30 分近くかかりました）。数値は [`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §239.6 です。
>
> 設計の判断の正本は [`Docs/MINIMAX_H3_DESIGN.md`](Docs/MINIMAX_H3_DESIGN.md) の裁定 113 と §6.11 です。

### <a id="keep-reference-latents"></a>参照素材の潜在の常駐（MiniMax H3 の参照素材の使い回し・`keep_reference_latents`）

MiniMax H3 の参照素材（Reference の参照画像・参照動画・参照音声）を、モデルが扱う内部表現（潜在）に変換した結果をメインメモリに残し、同じ参照素材を使う次の生成と、Chained の後続クリップで、その変換を省いて速くする高速化です。**生成結果は変わりません。** **既定は off です。**

- **効く場面**: Single で同じ参照素材のまま生成を繰り返すとき、Chained で同じ参照素材を複数のクリップに使うとき（「後続クリップにも同じ参照素材を使う」を入れたときなど）。参照動画の変換は時間がかかるので、参照動画で特に効きます。省けるのは変換の段だけで、参照素材の読み込みと、プロンプトを読み取る段（テキストエンコーダー）は毎回行います（テキストエンコーダーの段は、別の項目「[テキストエンコーダーの条件付けのキャッシュ](#keep-text-conditioning)」で省けます。2 つは同時に on にできます）。
- **メインメモリ 64GB 以上を推奨します。**
- **同じ参照素材とみなす条件**: 同じアップロードのファイル（場所・大きさ・更新時刻が同じ）で、実際に変換する範囲（画像は縮小したあとの大きさ、動画は実際に使うフレーム数、音声は実際に使う長さ）も同じときだけ使い回します。違えば変換し直します。Chained の各カードに同じファイルを別々に入れた場合は、別の素材として扱います。
- **残しておく分**: 直前の生成で使った参照素材の分だけです。参照素材を使わない生成（Edit タブでの生成を含む）や、この項目を off にした生成をすると、残していた分はすべて消えます。生成の失敗で、その生成で新しく変換した分は捨てます。生成しないあいだは残ったままです。
- **AviUtl2 の操作パネル**: Settings の「生成の高速化」にある「参照素材の潜在の常駐（MiniMax H3）」の Off / On で選びます。On のあいだ、行の下に注意書きが出ます。選んだ内容は保存されます。LTX 2.3・LTX 2.5 を選んでいるあいだは、この行が見えません（選択は Off に戻ります）。
- **Gradio UI**: Settings タブの「生成の高速化」の区画にある「参照素材の潜在の常駐（MiniMax H3）」のチェックボックスで選びます。行の説明は操作パネルの注意書きと同じ文です。LTX 2.3・LTX 2.5 を選んでいるあいだは、この行が見えません（チェックは外れます）。効くのは、Generate タブの Reference を使う生成と、クリップ連結（MiniMax H3）タブで参照素材を使う連結です。**選択は保存されません**（ページを開き直すとオフに戻ります）。
- **MCP**: `submit_generate` と `submit_chain` の引数 `keep_reference_latents`（`True` / `False`〔既定〕）で選びます。
- **API**: `POST /generate` と `POST /generate/chain` の `keep_reference_latents` です（正本は [`Videomni_Backend_Specification.md`](Videomni_Backend_Specification.md) §6.2・§6.2b (k)）。使い回したかどうかは、メタデータの参照ごとの記録の `latent_cache`（`"hit"` が使い回し、`"miss"` が変換して残した）で分かります（この項目を on にした生成にだけ入ります）。

> **⚠ 手でファイルを差し替えたとき**: アップロード済みのファイル（`uploads` フォルダーの中）を、手で同じ名前の別のファイルに置き換えると、古い変換結果が使われることがあります。そのときは、この項目を off にして 1 回生成するか、素材を入れ直してください。
>
> 設計の判断の正本は [`Docs/MINIMAX_H3_DESIGN.md`](Docs/MINIMAX_H3_DESIGN.md) の裁定 110 と §6.9 です。

### <a id="keep-text-conditioning"></a>テキストエンコーダーの条件付けのキャッシュ（テキストエンコーダーの出力の使い回し・`keep_text_conditioning`）

テキストエンコーダー（プロンプトや参照素材を読み取って、モデルが扱う内部表現〔条件付け〕にする段）の出力をメインメモリに残し、入力が前回と同じ次の生成と、Chained のクリップで、その段を省いて速くする高速化です。**MiniMax H3・LTX 2.3・LTX 2.5 の 3 つのベースモデルで効きます。** **生成結果は変わりません。** **既定は off です。**

- **効く場面**: Single で同じプロンプト（と素材）のまま生成を繰り返すとき（seed や LoRA やステップ数だけを変えるときなど。LTX では解像度やフレーム数を変えても効きます）、Chained で同じ内容のクリップを含む生成を繰り返すとき。どのベースモデルで何が当たるかの表は [`Docs/MINIMAX_H3_DESIGN.md`](Docs/MINIMAX_H3_DESIGN.md) §6.10 の「使い分けの表」です。
- **ベースモデルによる違い**:
  - **MiniMax H3 と LTX 2.3**: ポジティブプロンプトとネガティブプロンプトを別々に残します。ポジティブプロンプトだけを変えたときは、ネガティブプロンプトの分を使い回します（逆も同じ）。Chained では、クリップごとに使い回します（一部のクリップのプロンプトだけを直して流し直すときも、残りのクリップの分は使い回します）。
  - **LTX 2.5**: そのジョブのプロンプトの全部（ネガティブプロンプトと、Chained の全クリップのプロンプトを含む）が前回と同じときだけ使い回します。どれか 1 つでも変えると、全部を作り直します（LTX 2.5 では、まとめて読み取るプロンプトの本数が変わると読み取った結果がわずかに変わるため。もともとこの段は短めです）。
- **同じ入力とみなす条件**: テキストエンコーダーが実際に読むものが同じときだけ使い回します。LTX が読むのはプロンプトの文字列（前後の空白も含めてそのまま）だけです。MiniMax H3 のポジティブ側はプロンプトの文字列（前後の空白も含めてそのまま）・参照素材（同じアップロードのファイルで、画像は縮小したあとの大きさ、動画は実際に読み込んだフレーム数も同じ。音声は中身を読まないので、番号が同じなら中身を変えても同じとみなします）・開始と終了のフレームの画像（参照素材の無いジョブだけ。そのときの解像度も含む）、ネガティブ側は文字列だけです。seed・LoRA・ステップ数・shift・VRAM 16GB mode・重みの種類（FL2VA／Ref2VA）・pi-H3・Sol は効きません。
- **残しておく分**: 直前の生成で使った分だけです。この項目を off にした生成をすると、残していた分はすべて消えます。生成の失敗で、その生成で新しく残した分は捨てます。件数や大きさの上限はありません。
- **メインメモリ**: **メインメモリ 64GB 以上を推奨します**（キャッシュをメインメモリに置くため）。LTX は 1 件 約 13MB です（プロンプトの長さによらず一定）。MiniMax H3 は、プロンプトだけなら 1 件 1MB 未満、参照素材が多いと 1 件で数百 MB になることがあります。Chained ではクリップごとに持ちます（実測と見積もりは [`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §235〔MiniMax H3〕・§236〔LTX〕）。
- **ほかの項目との関係**: 「参照素材の潜在の常駐」（MiniMax H3 専用）とは別の項目で、同時に on にできます。モデルの重みの常駐（`keep_resident`）とも別です。
- **AviUtl2 の操作パネル**: Settings の「生成の高速化」にある「テキストエンコーダーの条件付けのキャッシュ」の Off / On で選びます。3 つのベースモデルで共通の 1 行で、ベースモデルを切り替えても、行と Off / On の選択はそのまま残ります。On のあいだ、行の下に注意書きが出ます。選んだ内容は保存されます。
- **Gradio UI**: Settings タブの「生成の高速化」の区画にある「テキストエンコーダーの条件付けのキャッシュ」のチェックボックスで選びます。行の説明は操作パネルの注意書きと同じ文です。3 つのベースモデルで共通の 1 行で、オンにすると、Gradio UI のすべての生成に効きます。**選択は保存されません**（ページを開き直すとオフに戻ります）。
- **MCP**: `submit_generate`・`submit_chain`・`submit_alpha_gen`（LTX 2.5 の Alpha Gen）の引数 `keep_text_conditioning`（`True` / `False`〔既定〕）で選びます。
- **API**: `POST /generate` と `POST /generate/chain` の `keep_text_conditioning` です（LTX 2.5 の Alpha Gen の `POST /generate/alpha` でも受けます。正本は [`Videomni_Backend_Specification.md`](Videomni_Backend_Specification.md) §6.2・§6.2b (l)）。使い回したかどうかは、メタデータの次の欄で分かります（`"hit"` が使い回し、`"miss"` がテキストエンコーダーに通して残した。この項目を on にした生成にだけ入ります）。
  - MiniMax H3: `h3.phases.encode.te_cache`（Chained はクリップごとの `h3.phases.clips[i].encode.te_cache`）
  - LTX 2.3: `ltx23.te_cache`（Chained はクリップごとの `ltx23.te_cache.clips`）
  - LTX 2.5: `ltx25.te_cache`（Chained も 1 つ）

> **⚠ 手でファイルを差し替えたとき（MiniMax H3）**: アップロード済みのファイル（`uploads` フォルダーの中）を、手で同じ名前の別のファイルに置き換えると、古い出力が使われることがあります。そのときは、この項目を off にして 1 回生成するか、素材を入れ直してください。
>
> 設計の判断の正本は [`Docs/MINIMAX_H3_DESIGN.md`](Docs/MINIMAX_H3_DESIGN.md) の裁定 111・裁定 112 と §6.10、LTX の仕組みの正本は [`Docs/MULTI_ENGINE_DESIGN.md`](Docs/MULTI_ENGINE_DESIGN.md) §5.9 です。

### <a id="te-combined-read"></a>テキストエンコーダーのまとめ読み（MiniMax H3 の複数のプロンプトの一括処理・`te_combined_read`）

MiniMax H3 で、プロンプトが複数あるとき（Chained の各クリップと、ネガティブプロンプト）、テキストエンコーダー（プロンプトや参照素材を読み取る段）の重みを 1 回だけ読み込んで、全部のプロンプトをまとめて処理する高速化です。off のときはプロンプトごとに重みを読み込み直しているので、その回数が減ります（読み込みにかかる時間の内訳は [`Docs/H3_TE_READ_NOTES.md`](Docs/H3_TE_READ_NOTES.md)）。**生成結果は変わりません。** **既定は off です。** **実験的な機能で、実機で確かめてあるのは RTX 4070 Ti SUPER だけです。**

- **効く場面**: Chained（クリップが 2 本以上）と、ネガティブプロンプトを書いた生成（Single と Edit の Retake・Outpainting・Inpainting）。Chained では、1 本目のクリップの番で全クリップの分をまとめて処理するので、1 本目のテキストエンコーダーの段が長くなり、2 本目以降のその段はすぐに済みます。プロンプトが 1 つだけの生成（ネガティブプロンプトの無い Single など）は、今までと同じです。
- **参照素材が同じクリップ**: Chained で、参照素材（画像か動画）がまったく同じクリップどうしは、参照素材の部分の読み取りを 1 回にして、さらに速くします。ただし、これをするのは、結果が今までと 1 ビットも変わらないことを計測で確かめた条件（参照素材とプロンプトの長さで決まります）のときだけです。条件に合わないクリップは、まとめて処理するだけで、結果は同じです。どちらになったかは、メタデータで分かります（下の「API」）。参照素材が重い生成（長い参照動画や、大きな画像を何枚も使う生成）では、縮む時間は小さく、計測の試作では今より遅くなった条件もありました（[`Docs/H3_TE_READ_NOTES.md`](Docs/H3_TE_READ_NOTES.md) §11.3）。
- **長い動画を参照素材にした Chained**: on のときは、後ろのクリップの参照素材を、1 本目のクリップの番と、そのクリップの番の 2 回読みます。そのため、参照素材に 8 秒以上の動画があると、on のほうが生成が遅くなる可能性があります（RTX 4070 Ti SUPER での見積もり。元の動画の解像度でも変わります）。動画はクリップの長さまでしか読まないので、クリップが短ければ、影響は小さく済みます。画像の参照素材では、影響はごく小さく済みます。細部は [`Docs/MINIMAX_H3_DESIGN.md`](Docs/MINIMAX_H3_DESIGN.md) §6.12 の「既知の限界」です。
- **メインメモリ**: Chained では、全クリップの読み取りの結果を、1 本目のクリップの番から、そのクリップの番まで、メインメモリに置きます（1 クリップあたりの量は、「テキストエンコーダーの条件付けのキャッシュ」の 1 件と同じで、参照素材が多いほど大きくなります。見積もりは [`Docs/MINIMAX_H3_DESIGN.md`](Docs/MINIMAX_H3_DESIGN.md) §6.12 の「メインメモリと VRAM」）。
- **参照素材のファイルの問題が分かるタイミング**: on のときは、1 本目のクリップの番で、全クリップの参照素材を読みます。そのため、後ろのクリップの参照素材のファイルに問題があると、1 本目のクリップの番で止まります（エラーの文には、今までと同じく、そのファイルの場所が出ます）。
- **ほかの項目との関係**: 「[テキストエンコーダーの条件付けのキャッシュ](#keep-text-conditioning)」と同時に on にできます。そのときは、キャッシュに残っているプロンプトは読み取りを省き、残っていないものだけをまとめて処理します。
- **AviUtl2 の操作パネル**: Settings の「生成の高速化」の「テキストエンコーダーの条件付けのキャッシュ」のすぐ下にある「テキストエンコーダーのまとめ読み」の Off / On で選びます。On のあいだ、行の下に説明と注釈が出ます。選んだ内容は保存されます。LTX 2.3・LTX 2.5 を選んでいるあいだは、この行が見えません（選択は Off に戻ります）。
- **Gradio UI**: Settings タブの「生成の高速化」の区画の最後にある「テキストエンコーダーのまとめ読み」のチェックボックスで選びます。行の説明は操作パネルの説明と注釈と同じ文です。LTX 2.3・LTX 2.5 を選んでいるあいだは、この行が見えません（チェックは外れます）。効くのは、ネガティブプロンプトを使う（「non-CFG Negative」をオンにした）Generate タブと Edit（MiniMax H3）タブの生成と、クリップ連結（MiniMax H3）タブの連結（クリップが 2 本以上か、ネガティブプロンプトを使うもの）です。**選択は保存されません**（ページを開き直すとオフに戻ります）。
- **MCP**: `submit_generate` と `submit_chain` の引数 `te_combined_read`（`True` / `False`〔既定〕）で選びます。
- **API**: `POST /generate` と `POST /generate/chain` の `te_combined_read` です（正本は [`Videomni_Backend_Specification.md`](Videomni_Backend_Specification.md) §6.2・§6.2b (n)）。LTX 2.3・LTX 2.5 で `true` を指定すると **422** です。まとめて処理した生成にだけ、メタデータの `h3.phases.encode.te_combined`（Chained は 1 本目のクリップの `h3.phases.clips[0].encode.te_combined`）が入ります。参照素材の部分の読み取りを 1 回にしたクリップは `shared` に、しなかったクリップは `not_shared` に、判定した事実と一緒に載ります。

> 設計の判断の正本は [`Docs/MINIMAX_H3_DESIGN.md`](Docs/MINIMAX_H3_DESIGN.md) の裁定 115 と §6.12 です。

### <a id="latent-anchor"></a>Latent anchor（MiniMax H3 の Chained の色調の補正・`latent_anchor`）

MiniMax H3 の Chained で、クリップを繋ぐほどコントラストと彩度が少しずつ濃くなっていく現象を補正する機能です。2 本目以降の各クリップが新しく作った部分の内部表現（潜在）を、1 本目のクリップの色調（チャンネルごとの平均と標準偏差）へ寄せます。補正した結果は、そのクリップの出力にも、次のクリップへの引き継ぎにも使われるので、何本繋いでも 1 本目の色調から離れにくくなります。クリップ 2 以降に色合いの違うキーフレームを置くと、その色もクリップ 1 の色へ引き戻されます。継ぎ目では補正の強さを 0 から立ち上げ、色調が急に変わらないようにします。音声は補正しません。**AviUtl2 の操作パネルでは既定でオンです**（API の既定はオフです。MCP は、`latent_anchor` を省略すると操作パネルと同じく、使えるときに補正を送ります）。Chained は長いワンカットを作るためのもので、カット（場面の切り替え）を挟む使い方は対象にしていません（カットは Single で作り、AviUtl2 でつないでください）。最適な値は素材によって変わるので、既定値から試して調整してください。

- **AviUtl2 の操作パネル**: Chained タブの SHIFT（音声）のスライダーのすぐ下（「冒頭動画」のカードより上）にある、アコーディオン「Latent anchor」です。MiniMax H3 を選んでいるときだけ出ます。最初は閉じています。見出しの左のチェックボックスで使うかどうかを切り替え（既定はオン）、見出しの文字を押すと開閉します（チェックボックスを押しても開閉しません）。見出しの文字と各項目にマウスを乗せると、説明が出ます。
  - **補正の強さ**（0〜1.0。既定 1.0）: クリップ 1 の色調にどれだけ近づけるかです。強くするほど、細部がボヤけることがあります。
  - **なじませ区間**（既定 70）: 各クリップの先頭から数えて、補正の強さが最大になるフレームの位置です。継ぎ目での色調の急変を防ぎます。選べるのは「クリップ間の重なり＋1」（既定の重なり 22 なら 23）から「2 本目以降で最も短いクリップのフレーム数 − 重なり」までで、既定の 70 がこれを超えるときは上限の値になります。いちばん小さい値は「立ち上げなし」（継ぎ目の直後から最大の強さ）です。つまみを離すと（数値の欄では Enter を押すか欄から離れると）、内部表現の刻みに合う値に寄ります（その位置を含む刻みの先頭へ。たとえば 73 は 70 に。範囲の外の値は、下限か上限に）。キーボードの矢印や数値の欄の上下ボタンで 1 つ上げたときは、次の刻みへ進みます。2 本目以降に短いクリップがあって選べる値が 1 つしかないとき（重なり 22 なら、39 フレームのクリップがあるとき）は、その値に固定されて灰色になります。
  - **色調の基準区間**（既定はクリップ 1 の全体）: クリップ 1 のうち、どの区間の色調を基準にするかです。2 つのつまみで、17 フレーム刻み（終点はクリップ 1 の最後のフレームも選べます）・最短 51 フレームで選びます。横に「1〜243」のように区間が出ます。終点を最後のフレームにしておくと、クリップ 1 の長さを変えても区間が追従します。クリップ 1 を縮めて区間が収まらなくなったときは、収まる区間に直して送ります（クリップ 1 の長さを戻すと、選んだ区間に戻ります）。クリップ 1 が 56 フレーム未満のときは全体に固定されて灰色になります（補正そのものは使えます）。冒頭動画があるとき（動画の続き〔V2V〕）は、クリップ 1 の先頭の、入力動画から引き継いだフレームは基準に使いません。スライダーで 1 から選んでいても、実際に基準になるのはその次のフレームからです（画面の表示は変わりません）。このため、実際に使う区間は 51 フレームより短くなることがあります（例：引き継ぎが 22 フレームのとき、1〜51 を選ぶと、23〜51 の 29 フレーム）。終点が引き継いだフレームの中に入るときは、その先の区切りに動きます。
  - **補正の上限**の **濃さ**（0〜100%。既定 20%）と **色味**（0〜200%。既定 100%）: 補正の効きすぎを防ぐ上限です。濃さはコントラストと彩度、色味は明るさと色合いの補正にかかります。0% にすると、その部分は補正しません。
  - **使えないとき**: 次のときは、チェックが外れた表示で灰色になり、アコーディオンを開くと、中のいちばん上に理由が 1 行で出ます（例:「pi-H3 がオンのときは使えません。」）。Settings の Fast VAE で pi-H3 を選んでいるとき（pi-H3 は補正した内部表現から映像を作らないので、補正が画に出ません）・クリップが 1 つのとき（冒頭動画があるとき〔動画の続き〕は、クリップを 1 つにできます。冒頭動画が空のまま Chained タブのクリップが 1 つになるのは、バッチChained: MiniMax H3 の冒頭素材に動画があるときに、クリップを 1 つまで減らしたときだけです）。条件が解けると、元のチェックと値に戻ります。
  - **送るもの**: チェックがオンで使えるときだけ、6 つの値をすべて要求に載せます。チェックがオフのときと使えないときは何も載せず、要求はこの機能が入る前と同じです。
  - **値の保存**: 値は保存されません（AviUtl2 を起動し直すと既定に戻ります。Chained のほかの設定と同じです）。ベースモデルを切り替えたときも、既定（チェックはオン）に戻ります。
  - **バッチ**: MiniMax H3 の Chained タブでは、バッチ i2v-long は出ません。バッチChained: MiniMax H3 は、どの行（冒頭素材が動画の行〔🎬〕・画像の行〔🖼〕・冒頭素材の無い行）でも、Chained タブの設定のとおりに補正を送ります（Chained タブで補正が効く設定なら、それらの行は補正つきで生成されます。Chained タブに冒頭動画が入っていても同じです。このバッチは Chained タブの冒頭動画そのものは使いませんが、補正の設定は Chained タブから受け取ります）。🎬 の行では、上の「色調の基準区間」のとおり、クリップ 1 の引き継いだフレームは基準に使いません。
- **Gradio UI**: クリップ連結（MiniMax H3）タブのアコーディオン「Latent anchor」です（§5 の「[クリップ連結（MiniMax H3）タブ](#gradio-ui-h3-chain)」）。MiniMax H3 を選んでいて、サーバーがこの機能の規則を配っているときだけ出ます。チェック「Latent anchor を使う」の既定はオンで、操作パネルと同じく、チェックがオンで使えるときだけ 6 つの値をすべて要求に載せます。補正の強さと 2 つの上限はスライダー、なじませ区間と色調の基準区間の開始・終点は数値の欄で、**数値の欄を 0 のままにしておくと（最初は 0 です）、操作パネルと同じ既定の値**（クリップの長さから決まる値）を送ります。打ち込んだ値はそのまま送り、内部表現の刻みへの自動の寄せはありません（選べない値は、サーバーが理由の文を返して断ります）。使えないとき（pi-H3 を選んでいるとき・クリップが 1 つのとき）は、アコーディオンの中のいちばん上に理由が 1 行で出て、補正は送られません。値は保存されません（ページを開き直すと既定に戻ります）。
- **MCP**: `submit_chain` の引数 `latent_anchor`（`True` / `False` / 省略〔既定〕）と、6 つの値 `latent_anchor_strength`（既定 1.0）・`latent_anchor_ramp_end_frame`・`latent_anchor_start_frame`・`latent_anchor_end_frame`（この 3 つは省略するとサーバーがクリップの長さから決めます）・`latent_anchor_cap_contrast_pct`（既定 20）・`latent_anchor_cap_color_pct`（既定 100）で使います。**`latent_anchor` を省略すると、操作パネルの既定（オン）と同じく、使えるとき（`list_models` の `constraints.chain.latent_anchor` があり、`pi_h3` が `"off"` で、クリップが 2 つ以上）だけ補正を送ります。** `True` は必ず送り（使えない条件では 422）、`False` は送りません。省略したのに、使えるかどうかを確かめる情報（`list_models` と同じ `GET /models`）を読めずに送らなかったときは、戻り値の `note` にそう書かれます。範囲と既定の正本は `list_models` の `constraints.chain.latent_anchor`（なじませ区間の範囲は、重なりが 22 のときの値）です。単発の `submit_generate` にはありません。
- **API**: `POST /generate/chain` の `latent_anchor`（6 つの値のオブジェクト。省略〔`null`〕はオフ）です（正本は [`Videomni_Backend_Specification.md`](Videomni_Backend_Specification.md) §6.2・§6.2b (o)）。LTX 2.3・LTX 2.5 で指定すると **422** `FEATURE_UNSUPPORTED` です。MiniMax H3 でも、撮り直し（Retake）・pi-H3 と一緒に指定したときと、クリップが 1 本のとき（動画の続き〔V2V〕は 1 本でも連結できますが、補正には 2 本以上要ります）は **422** `VALIDATION_ERROR` です。動画の続き（V2V）で、基準区間の終わりが引き継いだフレームより後ろでないときも 422 です。引き継いだフレームは基準に使わないので、`h3.latent_anchor.anchor_latents`（実際に基準にした内部表現の区間）は、その後ろから始まります（引き継ぎが 22 フレームなら 7 以上。`anchor_frames` と `request.latent_anchor` は、指定した〔省略したらサーバーが決めた〕値のままです）。省略した値はサーバーが既定で埋め、埋めた後の値が `metadata.json` の `request.latent_anchor` に残ります。補正の記録は `h3.latent_anchor`（連結の全体）と `h3.clips[i].latent_anchor`（2 本目以降のクリップごと。上限が効いたかどうかを含む）です。

> **⚠ 使う前に知っておいてほしいこと**
> - **更新すると、MiniMax H3 の Chained の出力が変わります。** 操作パネルでは既定でオンなので、Latent anchor が Off のときと同じ設定・同じ seed で生成しても、同じ動画にはなりません。バッチChained: MiniMax H3 の画像の行と冒頭素材の無い行も Chained タブの設定を引き継ぐので、同じく変わります。冒頭動画のある Chained（動画の続き〔V2V〕）と、バッチChained: MiniMax H3 の冒頭素材が動画の行（🎬）も、同じく変わります。補正なしで生成したいときは、見出しのチェックを外してください。
> - **MCP の `submit_chain` で流す MiniMax H3 の連結（クリップ 2 つ以上）も、2026-12-17 の更新で出力が変わります。** `latent_anchor` を省略すると操作パネルと同じく補正が付くので、同じ設定・同じ seed でも以前と同じ動画にはなりません（補正なしで生成したいときは `latent_anchor=False` を指定してください）。
> - **細部が少し甘くなることがあります。** 色調と細部のボヤけはトレードオフです。気になるときは、補正の強さを下げてください。
> - **内容（場面転換など）が変わることがあります。** 補正した結果が次のクリップへ引き継がれるので、後ろのクリップの中身も変わります。開発中の試験では、補正なしではクロスフェードの場面転換があった生成で、その場面転換が消えた例がありました。
> - **連結のジョブ（LTX を含むすべて）の `metadata.json` の `request` と、mp4 に書き込む生成条件に、`"latent_anchor"` の鍵が増えます**（補正を使わないジョブは `null`）。
>
> 設計の判断の正本は [`Docs/MINIMAX_H3_DESIGN.md`](Docs/MINIMAX_H3_DESIGN.md) の裁定 117 と §6.13 です（MCP で省略したときの扱いは裁定 121）。

---

## 6. テスト

```powershell
.\.venv\Scripts\python.exe -m pytest
```

pytest は **アプリ venv（`./.venv`, torch 無し）** で動きます。`tests/conftest.py` が `model.backend="mock"` を強制するため、GPU/モデル無しで T2V/I2V のバリデーション（64倍数・8n+1・キーフレーム画像の上限10枚・`frame_idx` の丸めと、同じ位置へ丸められた重複の拒否）とモックランナーによる生成疎通、`GET /status` の `vram_optimization` 契約を検証します。

`setup.bat` で作った環境には、インストーラが常に `uv sync --extra dev` で同期するため pytest などの開発用依存が最初から入っています。素の `uv sync` を単体で実行するとそれらは取り除かれるので、その場合は `uv sync --extra dev` で入れ直してください。

---

## 7. 制限事項

**この節は「できないこと・気をつけること」だけを集めた場所です。** 長いので、先に中身を並べておきます。

| 節 | 内容 |
|----|------|
| [7.1](#limit-ltx25) | **LTX 2.5 を選んでいるときの制限**（使えない機能・無視される設定） |
| [7.2](#limit-onejob) | **同時に走る生成は1本だけ**（409 の理由・キャンセルの効き方） |
| [7.3](#limit-hardware) | 動作確認済みのハードウェア |
| [7.4](#limit-server) | サーバーとファイルの扱い（設定・ジョブ履歴・保存領域・ログ） |
| [7.5](#limit-generation) | 生成そのものの限界 |
| [7.6](#limit-h3) | **MiniMax H3（α版）を選んでいるときの制限**（できること・できないこと・メモリ） |

<a id="limit-ltx25"></a>
### 7.1 LTX 2.5 を選んでいるときの制限

**LTX 2.5 で使えないのは、下の2つだけです。** それ以外——基本生成（テキストから動画・画像から動画）、クリップ連結（Chained）、V2V（冒頭動画の続きを作る）、A2V（音声から動画。長尺・バッチを含む）、撮り直し（Retake）、素材（末尾）（End source）、スタイル LoRA・IC-LoRA（参照動画による制御。長尺を含む）、キャンバス拡張（画角拡張・Outpainting）、Inpainting（部分フィルタの枠の内側だけを描き替える）、ネガティブプロンプト（NAG／VSF）、生成の高速化のうち PrunaVAED（下の表）と VRAM 16GB mode（MiniMax H3 専用）を除く5項目——は**すべて LTX 2.5 でそのまま使えます**（**このうち埋め込み処理器の常駐は LTX 2.5 専用で、逆に LTX 2.3 では使えません**。§5「[埋め込み処理器の常駐](#keep-resident-embeddings)」）。**画面で灰色になるタブやサブタブはありません。** ここに挙げた範囲は実機で検証済みです（結果は [`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §69.21・§72.10・§73.10・§74.12・§77.10・§78.14・§79.11・§80.10・§92）。

下記は要求すると **422 で断られます**。

| 断られる機能 | 対応するリクエスト項目 |
|--------------|------------------------|
| 枝刈り版の映像VAEデコーダ（PrunaVAED） | `vae_mode` |
| 高品質パイプライン（`two_stage_hq`） | `pipeline` |

**この2つは、どちらも画面のタブやパネルとして出ている「機能」ではありません。** PrunaVAED は **LTX 2.5 版の枝刈り済み重みが世の中に無い**ため、非蒸留モデルは **それを動かせる計算機が手元に無い**ため、どちらも先送りです。**断り方は「入口ごとまとめて」ではなく項目ごとです**——連結生成（`POST /generate/chain`）そのものは通り、上の2項目を指定したときだけ 422 になります。

**使うときに知っておいてほしいことが3つあります。**

1. **「同じ設定なら同じ動画」にならない設定が2つあります。** 既定の `sage attention` は、`sdpa` と同じシードでも出来上がる絵の細部が違います（§5 の[注意書き](#sage-seed-note)。効き目は動画の大きさに強く左右され、512×320 級ではほとんど効かないか、かえって遅くなることがあります）。もう1つは**ネガティブプロンプトの `nag_alpha`** で、0 にしても「NAG なし」とまったく同じ絵にはなりません——切りたいときは**チェックボックス（`nag_enabled`）を外してください**（§5「非CFGネガティブプロンプト（NAG）」）。
2. **撮り直しと素材（末尾）には、使い方の推奨があります。** **撮り直しは、窓（作り直す範囲）を 121 フレーム以上にしてください**——73 フレームだと前後ののりしろ（25＋24フレーム）を除いて自由に作り直せるのが 24 フレームしか残らず、出来上がりが元とほとんど変わりません（**LTX 2.3 のときからそうで、LTX 2.5 で悪くなったわけではありません**）。**素材（末尾）だけを使うときは、クリップ1本での使用を推奨します**（§7.5 の[注意書き](#end-source-note)）。
3. **画面の見え方で戸惑いやすいところが2つあります。** **キャンバス拡張では、生成の進み具合の表示が 50% あたりで15秒ほど止まって見えます**が、不具合ではありません（内部で映像を組み直している区間で、進み具合の計算がこの区間を数えないためです。**LTX 2.3 でも同じです**）。**LoRA は LTX 2.5 でやや弱く効く傾向があります**——既定の強度は LTX 2.3 と同じ 1.0 のままなので、効きが弱いと感じたらプロンプト内の LoRA タグで `1.3` のように指定してください。**スタイル LoRA はトリガー語（学習時に使われた合言葉）をプロンプトに入れないと効きが穏やか**で、**参照動画で輪郭線制御（canny）を使うときは、ぼけていない鮮明な素材を渡してください**（輪郭がほとんど検出されません）。

**指定しても断らず、黙って無視して生成を続ける項目もあります**——`guidance_scale`・`num_inference_steps`・`shift_video`・`shift_audio` です（一覧の正本は [`Videomni_Backend_Specification.md`](Videomni_Backend_Specification.md) §6.10(d)）。蒸留版の LTX 2.5 は工程数が固定で、CFG（プロンプトへの従い具合の制御）も shift（ノイズの減らし方の偏り。MiniMax H3 の項目です）の概念も無いためです。**既定以外の値を指定したときは、無視したことが `logs/server_<日時>.log` に1行残ります**（`guidance_scale` と `num_inference_steps` は、LTX 2.5 が受け付けるリクエストでは既定値から動かせないので、実際に行が出るのは shift の 2 つを指定したときです）。**LTX 2.3 を選んでいるあいだは、`guidance_scale` と `num_inference_steps` は従来どおり使えます**（shift の 2 つは LTX 2.3 でも無視されます）。 LTX 2.5 の導入手順は §1「LTX 2.5 を追加する（`install-LTX25.bat`）」にあります。

<a id="limit-onejob"></a>
### 7.2 同時に走る生成は1本だけ

- **同時実行は 1 ジョブのみ**。実行中に新しい `POST /generate`（および `POST /generate/chain`）を投げると **409 Conflict**（`JOB_BUSY`）が返ります。モデルの読み込み中に投げたときも **409 Conflict**（`PIPELINE_LOADING`）が返るので、読み込みが終わってから投げ直してください。**ジョブキューはありません（同時に走る生成は1本だけです）**——単一ユーザー向けのローカルツールという前提で、「1ジョブ＋busy 409」を正式な仕様にしてあります（仕様書 §13.5）。
- **実行中ジョブのキャンセルは best-effort**。PyTorch 推論を安全に中断できないため、`running` のジョブは推論完了後に `cancelled` へ遷移します。まだ実行に移っていない `queued` のジョブは、`DELETE /jobs/{id}` で**即座に** `cancelled` になり単一ジョブガードが解放されます。
- **MCP サーバー（§8）経由でも同じ制約です。** 複数エージェント・複数セッションからの並行操作は非対応です。
- **物体追尾はこの制約の外です（任意導入）。** 追尾は CPU だけを使う別プロセスなので、生成ジョブを止めませんし、生成中でも始められます。ただし**追尾そのものは同時1本で、追える向きは前向きだけ**（部分フィルタの先頭から末尾へ）です。**見失ったあとの自動的な再検出はありません**——枠が被写体からずれたら、その位置で部分フィルタを分割し、後ろ側の枠を合わせ直してもう一度追尾させてください（[`Docs/OBJECT_TRACKING_DESIGN.md`](Docs/OBJECT_TRACKING_DESIGN.md) §1・§10）。

<a id="limit-hardware"></a>
### 7.3 動作確認済みのハードウェア

**動作確認済みのハードウェアは 2 構成です。**

- **開発機**: RTX 4070 Ti SUPER 16GB（Ada Lovelace）／メインメモリ 64GB／ページファイル 48GB。日常的な開発と検証はすべてこの 1 台で行っています。
- **サブマシン**: RTX 3080 Laptop 16GB（モバイル版。Ampere）／メインメモリ 32GB。**AviUtl2 を導入していない新規環境**で、導入から生成まで一通りを実測し、全項目に成功しました（`setup.bat` での導入 → `run.bat` での起動 → ブラウザで WebUI を開く → `smoke_test` サイズの生成 → **IC-LoRA の DWPose（pose-control）と canny をそれぞれ 768p・257 フレームで制御生成** → `NzVideomni.aux2` を AviUtl2 のプレビュー画面へドラッグ＆ドロップして導入 → 再起動後に操作パネルを表示 → タイムラインからの生成と、生成済み動画の右クリックからのタイムライン配置）。
- 残る GPU 世代（Turing・Hopper・Blackwell）は、torch 2.9.1+cu128 が同梱するカーネルの一覧と CUDA のバイナリ互換性から**理論上は動作するはずですが、実機では未検証**です。

**メインメモリ 32GB では、上記サブマシン 1 台での実測合格があります**（最小構成の生成だけでなく 768p・257 フレームの IC-LoRA 制御生成まで通りました）。ただしこれは**この 1 台での実測結果**であり、あらゆる 32GB 環境での動作を保証するものではありません。§1 の「メインメモリとページファイル」の案内は引き続き必ず守ってください。**LTX 2.5 を使う場合は 64GB 以上を推奨**します（§1 のハードウェア要件）。

**MiniMax H3 の推奨構成は、VRAM 16GB・メインメモリ 64GB です。** 動作を確かめたのは上記の 2 構成で、サブマシンでは `install-MiniMaxH3.bat` での導入から生成まで通しました。メインメモリ 32GB でも、ページファイルが「システム管理」なら短い動画の生成を確認済みです（コミット量の山がメインメモリ 32GB を超えるためページファイルに頼ることになり、遅くなる場合があります）。GPU の世代とドライバの条件も LTX とは違います（§1「対応する GPU 世代」）。

<a id="limit-server"></a>
### 7.4 サーバーとファイルの扱い

- **`low_vram_mode=true` がデフォルト**。16GB 環境前提。`low_vram_mode=false` は高VRAM/クラウド用の任意検証で、16GB成功は保証しません。
- ジョブ履歴は in-memory（再起動で消える）。`outputs/{job_id}/metadata.json` はディスクに残ります。
- **`uploads/`（アップロードした画像・動画・音声）に自動削除はありません**。ディスクに残るファイルの区別と整理のしかたは [`Docs/STORAGE_POLICY.md`](Docs/STORAGE_POLICY.md) にまとめてあります（`outputs/` は成果物、`uploads/` は入力素材のキャッシュ）。
- **ログは `logs\` に、サーバーを起動するたびに新しく作られます。** 名前は `server_<日時>.log`（サーバー）や `h3_worker_<日時>.log`（MiniMax H3 のワーカー）のような形で、日時はサーバーを起動した日時です。ワーカーごとの名前の一覧は仕様書 §15.1 にあります。
- **古いログは自動では消えません。** 要らなくなったら、エクスプローラーで消してください。

<a id="limit-generation"></a>
### 7.5 生成そのものの限界

- **この節は LTX（LTX 2.3・LTX 2.5）の話です。** MiniMax H3 の限界は §7.6 にあります。
- transformer は Q4_K_M 量子化のため、フル bf16 公式とビット一致ではありません（聴感・視感は良好）。
- **キーフレーム画像で「最終フレームちょうど」を条件にすることはできません**（`frame_idx` は `num_frames-8` にクランプされます）。末尾を指定したいときは end source（素材（末尾））を使ってください。MiniMax H3 では最終フレームにも置けます（§7.6）。
- **「生成の高速化（Acceleration）」のうち2項目は、どちらを選ぶかで絵が変わります**——Attention（既定の `sage attention` か `sdpa` か）と PrunaVAED です。詳しくは §5 の[`sage` の注意書き](#sage-seed-note)と[PrunaVAED の注意書き](#prunavaed-quality-note)を参照してください（`sage attention` は LTX 2.3・LTX 2.5 のどちらでも使えます。PrunaVAED は LTX 2.5 では 422 になります）。

> <a id="end-source-note"></a>**素材（末尾）（end source）だけを使うときは、クリップ1本での使用を推奨します。** 2本以上つなぐ使い方
> （末尾から遡って生成します）も受理しますが**推奨外**で、つなぎ目の音が段差状に聞こえます（仕様として許容しているものです）。
> また、素材が本体のシーンと意味論的に遠いと、クロスフェードやカットで繋がります（モデルの限界で、素材の選び方で回避します）。
> **長くつなぎたいときの道が2つあります。** ①**手動リレー**（コード変更不要・出荷済み機能の組み合わせです）。end source を
> クリップ1本ずつ使い、生成物の冒頭を次の素材にして過去へ遡ります。②**冒頭動画（start source）と素材（末尾）を両方指定する。**
> この組み合わせはクリップ2本以上でもそのまま送れます。**正順（先頭から順）に生成し、最終クリップだけを両側で条件付けします**ので、
> 遡って生成する継ぎ目はできません。**内容の似ている2本の動画の間の欠落区間を補完するための使い方**で、2本の内容が離れていると
> 最終クリップの中でクロスフェードやモーフになりますが、これは仕様として許容しています。**なお②は実験的な機能で、
> 最終クリップを長くすると映像がほぼ静止する時間が出ることがあります。** **手順と考察の正本は
> [`Docs/CHAIN_STAGE2_RESEARCH_NOTES.md`](Docs/CHAIN_STAGE2_RESEARCH_NOTES.md) §11** で、音声錨の幅と `context_frames` の
> 関係もそちらにあります。

<a id="limit-h3"></a>
### 7.6 MiniMax H3（α版）を選んでいるときの制限

**MiniMax H3 は α版です。** 映像と音声を 1 つのモデルで同時に作れますが、使えるのは基本の生成・単発の A2V・参照素材からの生成（Ref2VA）・連結（Chained。テキスト・動画の続き・キーフレームから）・撮り直し（Retake）・画角拡張（Outpainting）・部分の描き直し（Inpainting）などです。導入手順は §1「MiniMax H3 を追加する（`install-MiniMaxH3.bat`）」、推奨構成は §7.3、ライセンスは「[ライセンス](#ライセンス)」にあります。

**できること**

- **テキストから動画（T2V）と、キーフレームの画像からの動画（I2V）**。どちらも音声つきで生成されます。I2V の画像は、縦横比を保ったまま画面を覆うように拡大縮小し、はみ出た部分を中央で切り抜いて使います。
- **キーフレームは最大 10 枚で、どのフレームにも置けます**（LTX のような 8n+1 への丸めはありません。先頭は 0、末尾は「フレーム数 − 1」です）。
  - **先頭と末尾**は、MiniMax が公式に用意している「先頭と末尾のフレームを指定する生成」（FL2VA）と同じ扱いです。画像は映像の条件になるほか、プロンプトを読み取る部分にも見せます（先頭が `<Picture 1>`、末尾が `<Picture 2>`。末尾だけのときは末尾が `<Picture 1>` です）。
  - **中間のフレーム**は、ComfyUI が独自に足している拡張と同じ考え方で、映像の条件にだけ入ります（プロンプトを読み取る部分には見せません）。公式の正解が無いので、**品質はオーナーの目視で確かめて採用しています**。
  - **キーフレームの強度はありません。** 操作パネルでは強度の行が出ず、Gradio UI では強度のスライダーが隠れます。API と MCP では `strength` を省略してください（値を送ると断られます。下の表）。
  - 操作パネルで「キーフレームを追加」を押すと、2 枚目は最後のピンと末尾の中間に置かれます。末尾に置くときは、ピンを右端までドラッグするか、位置の数値を打ち込んでください。
- **音声から動画（単発の A2V）**。Single の「Reference」アコーディオンで、Audios のカードに音声を付けて「Audio to video」にチェックを入れると、その音声に合わせて口や体が動く動画を作ります（1 クリップだけで、キーフレームと一緒に使えます）。カードに出る「強さ」のスライダーで、元の音声にどれだけ寄せるかを 0〜1 で選べます（既定 0.5）。1.0 では元の音声をそのまま動画に入れ、1.0 未満では動画の音声もモデルが作り直したものになります。音声は動画の長さ以上が必要で、長い分は切り詰められます（足りないと断られます）。API では `POST /generate` の `source_audio`、MCP では `submit_generate` の `source_audio_id`・`source_audio_strength` です。Single タブのバッチ A2V（音声フォルダから順に生成する区画）も使え、各行が同じ単発の A2V で作られます（強さは、上の「強さ」の値。0.92 秒に満たない音声の行は、生成のときにサーバーに断られて Failed になります）。Gradio UI でも、Generate タブの A2V アコーディオンとバッチ A2V で、同じ単発の A2V を使えます（§5 の「[Gradio UI](#gradio-ui-h3)」）。
- **クリップの連結（Chained）**。前のクリップの最後の部分を次のクリップの先頭に引き継いで、複数のクリップを 1 本の動画につなぎます。この重なりは「クリップ間の重なり」のラジオボタンで 5・22・39 フレームから選べます。**推奨は既定の 22 です。** 5 はつなぎ目に気づきやすく、39 は途中でカットが切り替わることがありましたが、合う値は素材によって変わるので、試してみてください。各クリップの長さは 17n+5 で、必要な長さは下の表のとおりです。ステップ数と shift は Single と同じスライダーで選べ、LoRA（Turbo など）も使えます。継ぎ目の位置によっては音声がわずかにずれることがあり、操作パネルがクリップ長の下に一行で知らせます。Ref2VA の重みを読み込んでいるときは、クリップごとに参照素材も付けられます（下の「参照付きの連結」）。MCP の `submit_chain` では、ステップ数と shift を引数 `num_inference_steps`・`shift_video`・`shift_audio` で指定でき、Turbo LoRA の 4 ステップの連結も流せます（省略すると MiniMax H3 の既定の 20 ステップ・shift 12／3 で動きます。引数 `pi_h3` を選んだときは、ステップ数と shift を指定せず、選んだ方式の値で動きます）。重なりは引数 `overlap_pixel_frames` です（省略すると 22）。Gradio UI の Clip Chain タブは LTX 専用で、MiniMax H3 を読み込んでいるあいだは隠れ、代わりに「クリップ連結（MiniMax H3）」タブが出ます（§5 の「[クリップ連結（MiniMax H3）タブ](#gradio-ui-h3-chain)」）。

  | クリップ | 必要な長さ |
  |---|---|
  | 1 本目（動画の続きのとき） | 引き継ぎフレーム数＋17（22・39・56・73 なら、39・56・73・90 フレーム以上） |
  | 1 本目（それ以外） | 22 フレーム以上（重なりが 39 のときは 39 フレーム以上） |
  | 2 本目以降 | 重なり＋17（5・22・39 なら、22・39・56 フレーム以上） |

  - **動画の続き（V2V）**: Chained タブの「冒頭動画」に動画を入れると、その動画の最後の部分を引き継いで続きを作ります。引き継ぐ長さは、「冒頭動画」のカードの「引き継ぎフレーム数」のラジオボタンで 22・39・56・73 フレームから選べます。**推奨は既定の 22 です。** 動画は、選んだフレーム数以上の長さが必要です。動画に音声があれば音声も引き継ぎ、無ければ音声も新しく作ります。出力は続きの部分だけで、元の動画と 1 本につなぐときは Join を使います（継ぎ目の音声はクロスフェードでつながります）。クリップ 1 本でも使えます。右クリックの「🎬 動画」→「🎬 この動画の続きを生成 (v2v)」も使えます。MCP の `submit_chain` では `source_video_context_frames` で選びます（省略すると 22）。Gradio UI では、クリップ連結（MiniMax H3）タブの「冒頭動画」の欄で使えます（Join の欄も出ます）。
  - **クリップごとのキーフレーム**: 各クリップの「キーフレーム制御」で、画像を置けます（使い方は §3 の「AviUtl2 操作パネルのタブ」の Chained。Single と同じく強度はありません）。2 本目以降のクリップで置けるのは、「クリップ間の重なり」のフレームの後ろです。1 本目のクリップの冒頭の画像だけを替えて続けて作るときは、バッチChained: MiniMax H3 が使えます。MCP の `submit_chain` では `clips[i].conditioning_images` で指定します。Gradio UI では、クリップ連結（MiniMax H3）タブの「キーフレーム画像（開始画像もここ）」で、どのクリップにも置けます（使い方は §5 の「Gradio UI」の「[クリップ連結（MiniMax H3）タブ](#gradio-ui-h3-chain)」）。
  - **色調の補正（Latent anchor）**: クリップを繋ぐほどコントラストと彩度が濃くなっていくのを、1 本目のクリップの色調へ寄せて補正します。Chained タブの SHIFT（音声）のスライダーのすぐ下のアコーディオン「Latent anchor」で、操作パネルでは既定でオンです。**オフのときと同じ seed でも、出力が変わります。** Gradio UI のクリップ連結（MiniMax H3）タブにも同じアコーディオンがあります（既定でオン）。使い方と注意は §5 の「[Latent anchor](#latent-anchor)」です。
  - **長い音声から口の動きを合わせる（A2V）**: Chained の A2V アコーディオンに長い音声を 1 本入れて「各クリップに割り当て」を押すと、各クリップの Reference アコーディオンの Audios カードに同じ音声が入り（音声は切りません）、カードに担当区間が出ます。クリップが音声より短ければ約 10 秒のクリップが足され、長ければ後ろから縮みます（自分で長さを変えたクリップを縮める・消すときだけ確認が出ます）。右クリックの「🎵 音声（動画の音声も可）」→「🎵 Chained: long a2v」でも同じように入ります。Strength はカードのスライダーで選べ（既定 0.5）、クリップごとにも変えられますが、1.0 にしても動画の音声はモデルが作り直したものになります（Single と違い、元の音声はそのまま入りません）。Reference のチェックはオンのままにしてください（オフにすると生成が止まります）。音声を付けたクリップでは、ほかの参照素材は使われません。動画の続き（V2V）と同時には使えません。MCP の `submit_chain` では、最上位の `source_audio_id`（長い音声 1 本。強さは `source_audio_strength`）を、自分の音声を持たないクリップへ、操作パネルの割り当てと同じく各クリップの開始位置で配ります（クリップの長さは呼び出す側が音声に合わせます。クリップは 2 つ以上で、1 クリップなら `submit_generate` の単発の A2V）。クリップごとの音声 `clips[i].source_audio` も指定でき、配る音声より優先されます。Gradio UI では、クリップ連結（MiniMax H3）タブの「長い音声」の欄と、各スロットの「音声から生成（このクリップ自身の音声）」の欄で使えます（長い音声は、自分の音声を持たない全部のクリップへ配られます。§5 の「[クリップ連結（MiniMax H3）タブ](#gradio-ui-h3-chain)」）。
- **撮り直し（Retake）**。動画の選んだ区間だけを描き直します。Edit タブの Retake で使え、タイムラインの動画で範囲を選んで右クリックの「🎬 動画」→「🎬 選択範囲を撮り直す (Retake)」からも送れます。区間の頭と尾の 22 フレームは元の動画のまま残り、その間だけが新しくなります。出力は区間まるごとなので、タイムラインで元の動画の上に重ねて使います。音声は「音声の Strength」のスライダーで選び、0 で区間の真ん中の音声を作り直し、1 で元の音声のままにします（既定は 0.5）。音声の無い動画では Strength を 0 にしてください（0 より大きいと、元の音声が無いので断られます。画面には「この動画には音声トラックがありません」の黄色の注意が出ます）。区間の長さは 17n+5 のフレーム数にそろえられ、最短は LTX と同じです。MCP の `submit_chain` では `retake_audio_strength` で Strength を渡し、のりしろの `retake_head_px`／`retake_tail_px` は指定しません。Gradio UI では、Edit（MiniMax H3）タブの Retake で使えます（生成サイズは自分で選びます。§5 の「[Edit（MiniMax H3）タブ](#gradio-ui-h3-edit)」）。
- **画角拡張（Outpainting）**。動画の外側へキャンバスを広げて描き足します（2026-11-10 から）。元の動画は拡大縮小せずにそのまま残し、広げた部分だけを作ります。出力はキャンバスの大きさの動画 1 本なので、LTX と同じくタイムラインで元の動画の上に重ねて使います。LTX と違って In-Outpainting の LoRA は使わず、スタイル LoRA と Turbo LoRA はプロンプトの LoRA タグで使えます。キャンバスの縦横は 32 の倍数、フレーム数は 17n+5、24fps です。元の動画の縦横は偶数である必要があります（奇数だと断られます）。元の動画との境目は「マスクブラー」で内側の帯を混ぜてなじませます（既定は 1 段で、1920 幅のキャンバスでおよそ 30 ピクセル。0 にすると元の動画が一切混ざらずに残り、境目は硬くなります）。音声は「音声の Strength」のスライダーで選び、0 で作り直し、1 で元の音声のままにします（既定は 0.5）。音声の無い動画では Strength を 0 にしてください（0 より大きいと断られ、画面には黄色の注意が出ます）。API では `POST /generate` の `outpaint`（元の動画は `outpaint.source_video_id`。LTX の `reference_video_id` ではありません）、MCP では `submit_generate` の `outpaint_*` の引数です（下の「MCP サーバー」）。Gradio UI では、Edit（MiniMax H3）タブの Outpainting で使えます（元の動画の幅・高さ・フレーム数は自分で入れます。§5 の「[Edit（MiniMax H3）タブ](#gradio-ui-h3-edit)」）。仕組みは [`Docs/MINIMAX_H3_DESIGN.md`](Docs/MINIMAX_H3_DESIGN.md) §3.6、API の形は [`Videomni_Backend_Specification.md`](Videomni_Backend_Specification.md) §6.3 の OutpaintSpec です。
- **部分の描き直し（Inpainting）**。部分フィルタの枠の内側だけを描き替えます（2026-11-12 から）。使い方は LTX と同じで（§1 の「Inpainting」）、Edit タブの Inpainting で使えます。LTX と違って In-Outpainting の LoRA は使いません。出力は元の動画と同じ大きさの動画 1 本です。フレーム数は 17n+5（操作パネルでは 22〜345）、24fps です。境目は「マスクブラー」でなじませます（既定は 1 段）。音声は Outpainting と同じく「音声の Strength」のスライダーで選びます（既定は 0.5。音声の無い動画では 0 にしてください）。動く物を描き替えるときは、17 フレームのまとまりごとに、その間にマスクが通った範囲の全体が描き替わるので、描き替わる範囲が実際の動きより少し広がります。API では `POST /generate` の `inpaint`（元の動画は `inpaint.source_video_id`）、MCP では `submit_generate` の `inpaint_*` の引数です（元の動画は `reference_video_id` で渡します。`inpaint_blend_dilation_stage2` は H3 では使われません）。Gradio UI では、Edit（MiniMax H3）タブの Inpainting で使えます（マスク動画は自分で用意し、元の動画の幅・高さ・フレーム数も自分で入れます。§5 の「[Edit（MiniMax H3）タブ](#gradio-ui-h3-edit)」）。仕組みは [`Docs/MINIMAX_H3_DESIGN.md`](Docs/MINIMAX_H3_DESIGN.md) §3.7、API の形は [`Videomni_Backend_Specification.md`](Videomni_Backend_Specification.md) §6.3 の InpaintSpec です。
- **参照素材からの生成（Ref2VA）**。人物・衣装・背景の画像、参考にしたい動画、声の音声を参照として渡し、それに似せた動画を作ります。使い方は下の「参照素材からの生成（Ref2VA）」です。
- **フレームレートは 24fps 固定**です。**フレーム数は 17n+5 の形**（22・39・56 … と 17 ずつ）で、22 以上 481 以下です。**縦横は 32 の倍数**です。操作パネルでは、フレーム数がこの規則に合う値へ自動でそろいます。
- **ステップ数と shift（映像・音声）の 3 本のスライダー**で、ノイズ除去の工程数と、工程のどこにノイズの減らし方の重みを置くかを変えられます。操作パネルと Gradio UI の両方にあり、LTX を選んでいるときは表示されません。既定はステップ数 20・shift（映像）12・shift（音声）3 で、範囲はステップ数が 1〜50、shift が 1〜20 です（値の正本はサーバーが `GET /models` の `base_models[].constraints` で配るもので、ここはその写しです）。
- **ネガティブプロンプト（VSF 方式だけ）**。ネガティブプロンプトのアコーディオンのチェックを入れると、VSF 方式で Single と Chained と Edit タブの Retake・Outpainting・Inpainting に効きます（Gradio UI の Edit（MiniMax H3）タブも同じです。NAG のラジオは灰色です。LTX で NAG を選んだまま MiniMax H3 に切り替えると、自動で VSF に変わります。Gradio UI では方式のラジオが隠れ、VSF になります）。VSF scale の既定と範囲は LTX と同じです（H3 でも較正済み）。API と MCP では `neg_method: "vsf"` を指定してください。仕組みは [`Docs/MINIMAX_H3_DESIGN.md`](Docs/MINIMAX_H3_DESIGN.md) §3.5、NAG と VSF の違いは [`Docs/VSF_README_NOTES.md`](Docs/VSF_README_NOTES.md) です。
- **生成の高速化のうち、`sage attention`・先読み block swap・モデル骨格の常駐・VRAM 16GB mode・pi-H3・Sol-H3-VAE・Spark-H3**（§5 の表。VRAM 16GB mode は下の「快適上限と速さ」、pi-H3 は §5 の「[pi-H3](#pi-h3)」、Sol-H3-VAE は §5 の「[Sol-H3-VAE](#sol-h3-vae)」、Spark-H3 は §5 の「[Spark-H3](#spark-h3)」）。`sage attention` と `sdpa` で絵の細部が違う注意（§5 の[注意書き](#sage-seed-note)）は MiniMax H3 でも同じです。

**できないこと**——下記は要求すると **422 `FEATURE_UNSUPPORTED`** で断られます。操作パネルでは、これらの入口は灰色になるか、表示されません（Edit タブは開きますが、使えるのは Retake・Outpainting・Inpainting で、Alpha Gen のサブタブだけが灰色になります。Chained タブも開きますが、下の表の連結の入口は灰色になるか、表示されません）。Gradio UI では、IC-LoRA の参照動画のアコーディオンと LTX 用の Clip Chain タブが隠れ（代わりにクリップ連結（MiniMax H3）タブが出ます）、ネガティブプロンプトの方式のラジオが隠れて VSF になります。Retake・Outpainting・Inpainting は、Edit（MiniMax H3）タブで使えます（§5 の「[Gradio UI](#gradio-ui-h3)」）。

| 断られる機能 | 対応するリクエスト項目 |
|--------------|------------------------|
| 連結（Chained）のうち、素材（末尾）・IC-LoRA の参照動画と、連結全体に音声を 1 本付ける LTX の形の長尺 A2V。テキストからの連結・V2V・クリップごとのキーフレーム・長い音声を各クリップへ割り当てる A2V と撮り直し（Retake）は使えます（単発の A2V とバッチ A2V も使えます。上の「できること」） | `POST /generate/chain` の `end_source`・`reference_video_id`・最上位の `source_audio`（各クリップの `source_audio` は使えます） |
| Alpha Gen（画角拡張〔Outpainting〕と Inpainting は使えます） | `alpha_gen` |
| IC-LoRA（参照動画による制御）。スタイル LoRA は使えます（`models/MiniMaxH3/LoRA/`。音声だけの強度〔第3引数〕も使えます） | `reference_video_id`（`loras` は使えます） |
| ネガティブプロンプトの NAG 方式（VSF 方式は使えます。上の「できること」） | `neg_method: "nag"`（`nag_enabled` が true のとき。省略も `"nag"` 扱い） |
| キーフレームの強度（MiniMax H3 には強度がありません。省略すれば通ります） | `conditioning_images` の `strength`（値を入れると、0.8 でも断られます） |
| PrunaVAED・埋め込み処理器の常駐 | `vae_mode`・`keep_resident_embeddings` |
| 高品質パイプライン（`two_stage_hq`）・CFG の強さ | `pipeline`・`guidance_scale` |

断られる機能の名前の一覧は、`GET /models`（MCP なら `list_models`）の `base_models[].unsupported_features` でも確かめられます。**`fused_gguf_dequant_kernel` は MiniMax H3 の一覧に載りますが、指定しても断らず、無視して生成を続けます**（MiniMax H3 は GGUF の重みを持たないため。既定以外の値を指定したときは `logs/server_<日時>.log` に 1 行残ります）。操作パネルと Gradio では、この行を表示しません。

**プロンプトの書き方（先頭と末尾を指定するとき）**

MiniMax の公式のプロンプトの指南（Hugging Face の [VIDEO_PROMPT_WRITING_GUIDE](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md)）は、先頭と末尾を指定する生成では、プロンプトの最初に「Picture 1 は 0.00 秒、Picture 2 は S.SS 秒の時点に合わせる」という趣旨の指示文を書くよう勧めています（S.SS は動画の長さを秒で小数点以下 2 桁にした値で、例えば 8 秒の動画なら 8.00 です。指南では、この文をプロンプトの 1 行目に置き、空行を 1 つ挟んでから本文を書きます）。**本製品はこの指示文をプロンプトに自動で入れません。** 効かせたいときは、指南の文例を見ながらご自分で書き足してください（末尾だけを指定するときの書き方も同じ指南にあります）。

**参照素材からの生成（Ref2VA）**

MiniMax H3 には、2 種類の重みがあります。**FL2VA**（先頭と末尾のフレームを指定する生成の重み。既定で読み込まれます）と、**Ref2VA**（参照素材から生成する重み）です。参照素材を効かせるには、Ref2VA の重みを読み込みます。`install-MiniMaxH3.bat` は両方を取得します。

1. **Settings（⚙）の「モデル」区画で、「動画モデル (checkpoint)」に `minimax_h3_ref2va_pruned_int8_convrot` を選び、「選択したモデルを読込」を押します。** ドロップダウンで選んだだけでは切り替わりません。最初に読み込むときだけ、重みの種類を確かめるためにファイル全体を読むので、数十秒（HDD では数分）余計にかかります。
2. **Single タブの「Reference」アコーディオンを開き、Enable をオンにします。**
3. **Pictures・Videos・Audios のカードに素材を入れます。** 画像は 9 枚・動画は 3 本・音声は 3 本まで、合わせて 12 個までです。動画と音声は、それぞれ合計 15 秒までが使われます（番号順に数えて 15 秒に届いたカードは先頭の部分だけが使われ、それより後ろのカードは使われません。どちらもカードに警告が出ます）。参照動画は、生成する動画の長さ（フレーム数）までしか使われません。2 秒未満の素材は警告が出ますが、使えます。タイムラインの素材を右クリックして送ることもできます（画像と動画は「Single: 参照に追加」、音声は「Single: 音声を入力」）。
4. **プロンプトに、カードのタイトルと同じ札（`<Picture 1>`・`<Video 1>`・`<Audio 1>` など）を書いて、その素材が何なのかを説明します**（例: 「`<Picture 1>` の老紳士が `<Picture 2>` の宇宙船の艦橋で…」）。カードの ✒ ボタンで、その札をプロンプトに追記できます。
5. **生成します。** ステップ数は既定の 20（参照を強く効かせたいときは 25 前後）が勧められています。**4 ステップの Turbo LoRA では、参照がほとんど効きません。**

- **生成ボタンの下に出る注意**（琥珀色。どれも生成は止めません。ただし、空のカードで「Audio to video」をチェックしたときは生成が止まります。[`Docs/MINIMAX_H3_DESIGN.md`](Docs/MINIMAX_H3_DESIGN.md) 裁定 88）:
  - 「FL2VA モデルがロードされています。参照資料は無視されます。…」: FL2VA の重みのまま Reference をオンにしています。このときの参照は送られません。上の 1 で Ref2VA を読み込んでください。
  - 「Ref2VA モデルがロードされています。参照資料を使わない場合、…」: Ref2VA の重みで Reference がオフです。参照を使わないなら、FL2VA に戻したほうが良い結果になります。
  - 「参照ファイルがありません。」: Reference がオンなのに、使えるカードが 1 枚もありません（このまま生成すると、参照なしで作られます）。
  - **Hybrid（FL2VA と Ref2VA を混ぜたコミュニティの配布物。PinkCherry Hybrid など）を読み込んでいるときは、上の 1 つ目（FL2VA の注意）と 2 つ目（Ref2VA の注意）は出ません**（どちらの重みか判定できないため）。参照は送られます。3 つ目の「参照ファイルがありません。」は重みの種類に関係なく、Reference がオンでカードが 0 件なら出ます。
- **参照動画を使うときは、Settings の「VRAM 16GB mode」をオンのままにしてください。** 参照動画は 1 本で目的の動画と同じくらいの量の計算を足すので、本数を増やすほど 1 ステップが長くなり、オフの経路ではメモリの扱いの限界に届くことがあります。
- **Audios のカードの「Audio to video」を有効にしているときは**、そのカードは単発の A2V（上の「音声から動画」）として使われ、ほかのカードは灰色になって参照としては送られません。
- **キーフレームと一緒に使えます**が、公式の手順にはない組み合わせなので、仕上がりは保証できません。
- **キーフレームと一緒に使うときは、プロンプトをキーフレームの絵と食い違わないように書いてください。** たとえばキーフレームが誰もいない部屋なのに「`<Picture 1>` の人物が部屋に立っている」と書くと、冒頭がキーフレームの絵にならなかったり、途中でカメラが切り替わって別の場面になったりします。参照の人物がキーフレームに写っていないときは、「最初は誰もいない。そのあと `<Picture 1>` の人物が左から入ってくる」のように、あとから登場する形で書いてみてください。うまくいかないときは、seed を変えると結果が変わります。
- **費用の目安**（1344×768・124 フレーム・20 ステップ・VRAM 16GB mode オン・VRAM 16GB の GPU）: 参照画像 1 枚で約 18 分、参照動画 1 本（5 秒）で約 70 分でした。プロンプトを読む部分（テキストエンコーダー）の段は、参照動画を使っても VRAM 16GB に収まります。1 ステップの秒数など詳しい数値は [`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §180 と §182 にあります。
- 参照動画は先頭から使われ、映像だけが参照になります（参照動画の音声は使いません。声を参照したいときは Audios のカードに音声を入れてください）。動画の回転の情報は読みません。
- API では `POST /generate` の `references`（正本は [`Videomni_Backend_Specification.md`](Videomni_Backend_Specification.md) §6.2）を使います。MCP では `submit_generate` の `references` で渡せます（下の「AIエージェント連携（MCPサーバー）」のツール一覧）。Gradio UI では、Generate タブの「Reference」アコーディオンで使えます（操作パネルとの違いは §5 の「[Gradio UI](#gradio-ui-h3)」）。

**参照付きの連結（Chained の `References`）**

Chained タブでは、クリップごとに別々の参照素材（Ref2VA）を付けられます。前のクリップの末尾を次のクリップに引き継ぐ連結の仕組み（上の「できること」のクリップの連結）はそのままで、各クリップの生成に、そのクリップの参照を足します。

1. 上の「参照素材からの生成（Ref2VA）」の手順 1 で、Ref2VA の重みを読み込みます（FL2VA のままだと参照は無視されます）。
2. **Chained タブの `Clips` の見出しの右端にある `References` をオンにします**（既定はオフです）。各クリップの下に、Single と同じ Reference アコーディオンが出ます。
3. **クリップごとに素材を入れ、そのクリップの追記プロンプトに札（`<Picture 1>`・`<Video 1>`・`<Audio 1>` など）を書きます。** カードの ✒ ボタンで、そのクリップの追記欄に札を足せます。札の番号は、そのクリップのカードの番号です（ほかのクリップとは独立です）。素材は、タイムラインの動画を右クリックして「🎬 動画」→「🎬 Chained: 参照に追加 (H3)」→「クリップ 1に」〜「クリップ 6に」を選んでも入ります（画像は「🖼 画像」、音声は「🎵 音声（動画の音声も可）」の下にある、同じ名前の項目です）。`References` がオフなら、自動でオンになります。
4. 生成します。

- **参照は、入れたクリップにだけ効きます。** 同じ素材を後ろのクリップでも使いたいときは、そのクリップの Reference アコーディオンのいちばん下の「後続クリップにも同じ参照素材を使う」をオンにします（既定はオフです）。それより後ろのクリップは Reference アコーディオンが消え、オンにしたクリップの素材が後ろの全クリップで使われます（素材のアップロードは 1 回だけです。Settings の「参照素材の潜在の常駐（MiniMax H3）」がオフ〔既定〕なら、生成にかかる時間は各クリップに入れたときと同じで、オンなら、後ろのクリップで参照素材の変換が省かれます。[参照素材の潜在の常駐](#keep-reference-latents)）。オンにできるのは 1 つのクリップだけです。アコーディオンが消えたクリップのカードには、代わりに「クリップ n の参照素材が使われます。」（n はオンにしたクリップの番号）と出ます。消えたクリップに入れていた素材は残っていて、オフに戻すと元どおり使われます。
  - **「Audio to video」とは一緒に使えません。** どれかのクリップで「Audio to video」にチェックが入っているあいだは、このチェックは押せません。オンのあとで「Audio to video」が入ると（手でチェックしたときも、長い音声を各クリップに割り当てたときも）、このチェックは外れます。
  - **消えたクリップでは ✒ ボタンが使えません。** 後ろのクリップの追記プロンプトで札を使うときは、手で書いてください。番号は、チェックをオンにしたクリップのカードの番号です。
  - チェックの状態は保存されません（AviUtl2 を起動し直すと、オフに戻ります）。
- **数の上限は Single と同じで、クリップごとに数えます**（連結全体の合計ではありません）。
- **`References` をオフにすると、各クリップのアコーディオンは隠れますが、入れた素材は残り、生成には使われません。** クリップを削除すると、そのクリップの参照も消えます。LTX に切り替えると `References` もアコーディオンも隠れ、MiniMax H3 に戻すと素材が残っています（LTX の連結には送られません）。
- **生成ボタンの下の注意は Single と同じです**（1 か所だけ出ます）。「参照ファイルがありません。」は、すべてのクリップで使えるカードが 0 件のときだけ出ます（一部のクリップが 0 件でも出ません）。
- Audios のカードの「Audio to video」は、上の「できること」の「長い音声から口の動きを合わせる（A2V）」で使います（チェックを入れたクリップでは、ほかの参照素材は使われません。Single と同じ規則です）。割り当てを使わずに、途中のクリップだけ自分で音声を入れて Audio to video を有効にすることもできます。
- **新しい区間の追記の内容によって、継ぎ目の連続の度合いが変わります。** 前の区間の構図から続く内容（同じ人物が同じ場所で動き続けるなど）だと連続しやすく、人物の向きや場所を変える展開（振り返って歩き去るなど）だと、続きを描かずに新しいショットへ切り替わることがあります。参照の枚数が原因ではなく、現状は対処していない既知の限界です。仕組みと理由は [`Docs/MINIMAX_H3_DESIGN.md`](Docs/MINIMAX_H3_DESIGN.md) §3.3 の「参照付きの連結」、計測は [`Docs/VERIFICATION_LOG.md`](Docs/VERIFICATION_LOG.md) §185 にあります。
- 参照の注意（参照動画では VRAM 16GB mode を on のままにする・4 ステップの Turbo LoRA では参照がほとんど効かない）は Single と同じです。所要時間は、参照を入れたクリップごとにその分だけ増えます。
- 参照の読み込みに失敗する素材（読めない動画・短すぎる音声）があると、そのクリップの番になってから生成が失敗します。
- API では `POST /generate/chain` の各クリップの `references`（正本は [`Videomni_Backend_Specification.md`](Videomni_Backend_Specification.md) §6.2b (h)）を使います。LTX 2.3／2.5 は断ります。MCP では `submit_chain` の各クリップの `references` で渡せます（全クリップで同じ素材を使うときは、各クリップに同じ ID を書きます）。Gradio UI では、クリップ連結（MiniMax H3）タブの各スロットの Pictures・Videos・Audios の欄で付けられます（§5 の「[クリップ連結（MiniMax H3）タブ](#gradio-ui-h3-chain)」）。

**冒頭素材と参照素材を入れ替えて続けて生成する（バッチChained: MiniMax H3）**

Chained タブのいちばん下の「バッチChained: MiniMax H3」（旧称 バッチ v2v-ref-long）では、幅・高さ・ステップ数・seed・クリップ数・クリップ間の重なり・引き継ぎフレーム数などの設定はそのままに、冒頭素材と参照素材だけを替えた連結を、何本も続けて生成できます。冒頭素材は、続きを作る元の動画（動画の続き〔v2v〕）か、1 本目のクリップの最初のキーフレームにする画像（画像から始める〔i2v〕）です。MiniMax H3 を選んでいるときだけ出ます。MiniMax H3 では「バッチi2v-long（プロトタイプ）」は出ません（画像 1 枚ごとの連結も、このバッチで作れます）。

1. 「冒頭素材フォルダ」に冒頭素材（動画か画像。動画と画像が混ざっていても構いません）を入れたフォルダを、「参照素材フォルダ」のクリップごとの欄（`<Picture 1>`・`<Video 1>`・`<Audio 1>` など）に参照素材を入れたフォルダを指定します。使わない欄は空欄のままで構いません。欄は「画像フォルダを追加」などで増やし、各欄の ❌ で消します（最初からある `<Picture 1>`・`<Picture 2>`・`<Video 1>`・`<Audio 1>` の ❌ はパスだけを消して欄を残し、足した欄の ❌ は欄ごと消します。足した欄を消すと後ろの欄の番号が繰り上がるので、プロンプトに書いたタグは自分で直してください）。クリップ 2 以降の枠は「参照素材フォルダ」の中の「クリップを追加」で足します（Chained タブのクリップを増やす同じ名前のボタンとは別です）。
2. 「フォルダをスキャン」を押すと、表に行ができます。冒頭素材は、動画も画像も一緒に名前の順に並びます。「*2V」の列には、冒頭素材が動画の行は 🎬、画像の行は 🖼 が出ます（冒頭素材の無い行は空欄）。列名にマウスを載せると「🎬＝v2v、動画の続きを生成／🖼＝i2v、画像から動画を生成」と出ます。
3. 必要なら行ごとに手を入れます。「メインプロンプトの編集」の欄は共通のプロンプトに足すか置き換えるかを表の上で選べ、行の ▶ を開くと、クリップごとの個別プロンプトと Reference のカードを直せます。
4. 「バッチを開始」を押すと、上の行から 1 本ずつ生成して、出力フォルダに保存します。

- **参照素材を使うときは、Ref2VA か Hybrid の重みを読み込んでください。** FL2VA の重みのままでは開始できません（参照素材を使わない、冒頭素材だけのバッチは FL2VA のまま流せます）。
- **ファイルは名前の順（`2` が `10` より前）に、1 行に 1 つずつ割り振られます。** 行の数はファイルが最も多いフォルダのファイルの数になり（冒頭素材フォルダは、動画と画像を合わせて数えます）、ファイルが足りないフォルダの行は空になります。同じ参照素材を全部の行（🎬 の行も 🖼 の行も）で使いたいときは、行の数だけファイルを複製して参照素材フォルダに置いてください。「参照素材フォルダ」に枠の無いクリップ（Chained のクリップ数が枠の数より多いとき）には、最後の枠の「後続クリップにも同じ参照ファイルを入力」がオン（既定）なら、最後の枠と同じ素材が入ります。
- **冒頭素材フォルダに置いた画像は、すべて 🖼 の行になります。** これまで「動画フォルダ（冒頭用）」に指定していたフォルダに、サムネイルや静止画などの画像も入っていると、画像 1 枚ごとに 🖼 の行ができるので、行の並び（と行の数）や出力のファイル名が以前と変わります。冒頭素材フォルダには、冒頭素材にしたいファイルだけを置いてください。
- **🖼 の行**は、その画像を 1 本目のクリップの最初のキーフレームにして、画像から始まる連結を作ります（Single と同じく、強度はありません）。🖼 の行と冒頭素材の無い行は、Chained タブのクリップが 2 つ以上要ります。
- **動画と音声の参照は、Single と同じく種類ごとの合計の秒数までが使われます**（上の「参照素材からの生成（Ref2VA）」の 3）。使われないカードは灰色になり、その行の状態に ⚠ が付きます。生成が失敗すると分かっている行（冒頭素材が動画でないのにクリップが 1 つ、など）は「🚫 Skip」になって飛ばされます。理由は状態にマウスを載せると出ます（🖼 の行と冒頭素材の無い行で、クリップが 1 つのときは「2つ以上のクリップが必要です（v2vを除く）。」）。
- **Joined**（既定オン）: 🎬 の行（冒頭素材が動画の行）は、冒頭の動画の末尾 5 秒（それより短ければ全部）と生成した続きをつないだ 1 本を保存します（ジョブ一覧の Join と同じ）。オフにすると、続きの部分だけを保存します。Joined は 🎬 の行にだけ効き、🖼 の行と冒頭素材の無い行は、オンでもつながずに、生成した動画をそのまま保存します。
- **出力フォルダ**の欄を空欄のままスキャンすると、ファイルが最も多いフォルダの隣の「フォルダ名_out」が自動で入り、欄の下に「自動: 」と出ます（フォルダは最初の動画を保存するときに作られます）。手で入れたパスはスキャンで書き換わりません。欄を空欄に戻せば、次のスキャンでまた自動で入ります。ファイル名は、そのフォルダの同じ行のファイル名の拡張子を `.mp4` にしたもので、同じ名前があれば `_2` などを付けて上書きしません。冒頭素材フォルダに `a.mp4` と `a.png` のように拡張子だけが違うファイルがあると、どちらも `a.mp4` になるので、後から保存するほうは `a_2.mp4` などになります（注意は出ません）。
- **停止**を押しても、生成中の 1 本は最後まで作って保存してから止まります。もう一度「バッチを開始」を押すと、残りの行から続けます。
- **表と進捗は、AviUtl2 を起動し直すと消えます**（完成した動画は出力フォルダに残ります）。区画を閉じても、右クリックで Chained タブに素材を送っても消えませんが、スキャンし直すと行の手直しは消えます。
- **Latent anchor**（上の §5 の「[Latent anchor](#latent-anchor)」）: どの行（🎬・🖼・冒頭素材の無い行）も、Chained タブの「Latent anchor」の設定のとおりに補正を送ります。Chained タブに冒頭動画が入っていても同じです。🎬 の行では、クリップ 1 の引き継いだフレームは基準に使いません。
- Chained タブの冒頭動画・クリップの「キーフレーム制御」の画像・クリップの Reference（「後続クリップにも同じ参照素材を使う」のチェックを含む）・`References` のチェックは、このバッチでは使われません。🖼 の行でも同じで、送るのは各行の冒頭素材と、参照素材フォルダから割り振った（または行で手直しした）参照素材だけです。Chained の A2V アコーディオンに長い音声が入っていると開始できません。冒頭素材フォルダに動画があり、スキャンして表に 🎬 の行があれば、Chained タブの冒頭動画が空でも、Chained タブのクリップを 1 つまで減らせます（クリップを 1 つにすると、🖼 の行と冒頭素材の無い行は「🚫 Skip」になります。画像だけのフォルダでは、クリップは 2 つより減らせません）。冒頭動画が空でクリップ 1 つのあいだは、Chained タブの「生成」は「最低 2 本のクリップが必要です（冒頭動画が未指定のため）。」と出て押せませんが、「バッチを開始」には影響しません。冒頭素材に動画の無い指定でスキャンし直したり LTX に切り替えたりしても、クリップは自動では 2 つに戻らないので、手動で生成するときは「クリップを追加」で足してください。バッチは、Single タブのバッチ A2V とバッチ i2v-long と合わせて、同時に 1 つだけ走ります。
- **ベースモデルの切り替えとバッチ i2v-long**: LTX では、これまでどおり「バッチi2v-long（プロトタイプ）」が出ます（このバッチは出ません）。どちらのバッチの表も、ベースモデルを切り替えて戻すと、開始の前に入れた内容も含めて元どおり出ます（AviUtl2 を起動し直すと消えます）。
- **Gradio UI** では、クリップ連結（MiniMax H3）タブのいちばん下の「バッチChained: MiniMax H3」で使えます（§5 の「[バッチChained: MiniMax H3](#gradio-ui-h3-batch-chained)」。行ごとの手直しはありません）。

**読み込める重みは、枝刈り版の DiT で、量子化の形式が int8（ConvRot つきが標準）・fp8・w4a8 のものです**（§1 の「[MiniMax H3 の重みの形式](#h3-weight-formats)」）。枝刈りしていない版と、nvfp4・w4a4・GGUF などの形式は読み込めません。テキストエンコーダは int8 ConvRot だけです。fp8 は int8 ConvRot より遅く、RTX 30 シリーズ以前ではさらに遅くなります。w4a8 は RTX 20 シリーズでは使えません。主に試してあるのは公式の配布物と、検証に使った第三者の fp8・w4a8 です。コミュニティが配っている派生版のうち PinkCherry Hybrid は、フォルダに置いて生成できた実績があります（動作の保証はありません）。それ以外の派生版の動作は保証していません。

**快適上限と速さ**

- **Single タブのフレーム数のスライダーと、Chained タブの各クリップの長さのスライダーに、快適上限マーカー（VRAM 16GB に収まる尺の目安の印）が出ます。** MiniMax H3 の印の意味は LTX と違い、**印の位置を超えると VRAM 不足で生成に失敗する可能性があります**（LTX の印は「超えると遅くなる」です）。印を超えると、フレーム数の欄（Chained では各クリップの長さの欄）に「VRAM不足で生成に失敗する可能性があります。」と出ます（生成は止めません）。
  - **印は、解像度・キーフレームの枚数・参照素材で動きます。** 解像度を上げる、キーフレームや参照素材を足すと、印は短い側へ動きます。小さな画角（1280×768 など）では、参照素材が無ければ上限の 481 フレームまで印が端に張り付きます。
  - **FL2VA の重みを読み込んでいるときと、Reference の Enable がオフのときは、参照素材を数えません**（参照が送られないためです）。参照で印が動くのは、FL2VA 以外の重みで Enable がオンのときです。
  - 15 秒より長い参照動画・音声は先頭の 15 秒だけが使われるので、印も 15 秒分で数えます（上の「参照素材からの生成」の 3）。
  - 印の位置は開発機（VRAM 16GB）で、製品の既定（VRAM 16GB mode オン）のまま測った境界から計算しています。キーフレームが 2 枚以上のときも、印のすぐ下で失敗しないことを確かめています。ほかのアプリが VRAM を多く使っていると、印より手前で失敗することがあります。
  - **印の位置は、読み込んだ重みの形式で変わります。** int8 ConvRot と fp8 の重みは同じ位置です。w4a8（重みを 4 ビット・計算の入力を 8 ビットにする形式）の重みでは、印が短い側に出ます（1920×1088 と 2560×1472 では 17 フレーム短い。Kijai 氏の `minimax_h3_fl2va_pruned_w4a8_mixed` で測った境界です）。1 つのファイルに w4a8 と int8 の層が混在する重み（TenStrip の Eros など）も w4a8 の位置に出しますが、印の手前で失敗することがあります。そのときは印より少し短いフレーム数で試してください。一部のブロックを BF16 のまま残した重み（Sulphur-3 の keepB0-1-49・10Eros の int8HQ など）は VRAM を多く使うので、印がさらに短い側に出ます（たとえば 1920×1088・キーフレームなしでは 362 フレームから 277 フレームへ。開発機で生成して測った境界です。[`Docs/COMFORT_LIMIT_TABLE.md`](Docs/COMFORT_LIMIT_TABLE.md) 第22節）。ただし、Turbo LoRA（強さ 1.0）を組み合わせると、1920×1088・キーフレーム 1 枚の印の位置で VRAM が足りなくなりました。Turbo LoRA を使うときは、印より短めのフレーム数にしてください。印は重みを読み込むと切り替わり、アプリを再起動したときも前回選んだ重みに合わせて出ます（境界は [`Docs/COMFORT_LIMIT_TABLE.md`](Docs/COMFORT_LIMIT_TABLE.md) 第21節）。
  - **Chained タブでは、クリップごとに印が出ます。** 線は Single と同じです。キーフレームも参照素材も、それを付けたクリップだけで数えます（前のクリップから引き継ぐ重なりでは印は動きません。「後続クリップにも同じ参照素材を使う」で素材を引き継いだクリップは、引き継いだ素材を数えます）。印が見るのはクリップごとの長さだけで、連結の全体の長さに比例する上限（音声の復号と主メモリ）は測っていません。
  - 数え方と根拠は [`Docs/COMFORT_LIMIT_TABLE.md`](Docs/COMFORT_LIMIT_TABLE.md) 第1.1節の「MiniMax H3 の線」（Chained は第19節）にあります。
  - **Gradio UI では**、印の代わりに、Generate タブの生成ボタンのすぐ下に「快適上限の目安: N フレーム」の 1 行が出ます（線と数え方は同じで、参照の動画と音声だけは長さを測らずに 15 秒として数えます。§5 の「[Gradio UI](#gradio-ui-h3)」）。クリップ連結（MiniMax H3）タブでは、生成ボタンの下に、使うクリップごとに 1 行ずつ出ます。Edit（MiniMax H3）タブでは、Outpainting と Inpainting の生成ボタンの下に、キャンバスの大きさで数えた 1 行が出ます。
- **VRAM 16GB mode が既定で on のため、大きな画角でもノイズ除去の VRAM を物理の内側に収めます。開発機の実測では、共有メモリへの退避は起きませんでした。** ただし上限が縛るのはこのアプリの分だけで、生成中にほかのアプリが VRAM を増やした場合の退避までは防げません。I2V 896×1152・124 フレーム・20 ステップで、1 ステップ約 20 秒、全体で約 8 分でした。VRAM 16GB mode は、開発機（RTX 40 系・Ada）と、検証用の機械（RTX 30 系・Ampere・VRAM 16GB）の両方で確かめました。ただし生成時間の目安はまだ示せません。初めは 640×384 のような小さな画角と既定の尺から始めてください。
- **VRAM 16GB mode（既定 on）** は、ノイズ除去の途中のメモリを細かく分けて使い、上のような VRAM の溢れを防ぐ設定です（MiniMax H3 専用。Settings の「生成の高速化（Acceleration）」で切れます）。開発機で、配布版を操作パネルから使い、I2V 896×1152・124 フレームでも溢れずに生成できることを確認しました。メモリが足りずに失敗したときは、解像度かフレーム数を下げるか、この設定を切ってください。切ると以前の経路に戻ります（溢れて遅くなることがありますが、生成は続きます）。

**メインメモリと常駐**

- **推奨はメインメモリ 64GB です。** 32GB でも、ページファイルが「システム管理」なら短い動画の生成を確認済みです（コミット量の山がメインメモリ 32GB を超えるためページファイルに頼ることになり、遅くなる場合があります）。§1「メインメモリとページファイル」の案内は MiniMax H3 でも必ず守ってください。
- **モデル骨格の常駐（`keep_resident`）は、LTX と同じトグルですが中身が違います。** on にすると、DiT（映像と音声を作る本体）・映像の復号器・音声 VAE をメインメモリに持ち続け、2 本目以降の読み込みを省きます。テキストエンコーダは毎回ファイルから 1 層ずつ読んで捨てる作りなので、常駐の対象ではありません。既定は off で、使うときはメインメモリ 64GB を前提にしてください。
- **テキストエンコーダーの読み込みのために、メインメモリを約 512MiB、生成を受け持つプロセス（ワーカー）が終わるまで使います。** プロンプトを読み取る段を速くするために、テキストエンコーダーは、重みのファイルを OS のキャッシュ（Windows が読んだファイルを覚えておく仕組み）を通さずにディスクから読み、GPU へ渡す受け渡しの枠（OS が動かせない形で確保したメインメモリ）を 1 つ使い回します。さらに、1 層を計算しているあいだに、次の 1 層をこの枠へ先に読んでおきます（先読み。スイッチはありません）。この枠は最初にプロンプトを読んだときに確保され、ジョブが終わっても返らず、サーバーを止めると返ります。OS が動かせない形のメモリなので、ページファイルへ逃がすこともできません。常駐の on／off とは関係ありません。生成結果は変わりません。約 512MiB が取れない環境では約 128MiB の枠で先読みなしに、この読み方そのものが使えない環境では今までの読み方に、自動で戻り、生成は止まりません（今までの読み方では枠を使いません）。どう読んだかは、メタデータの `h3.phases.encode.te` の `unbuffered_read`（`"on"` / `"on->off"`）と `te_prefetch`（`"on"` / `"on->off"`）で分かります。タスク マネージャーの「共有 GPU メモリ」の数字が、この枠の分だけ増えて見えることがありますが、開発機の確認では VRAM の使用量は変わっていません。詳しくは [`Docs/MINIMAX_H3_DESIGN.md`](Docs/MINIMAX_H3_DESIGN.md) §4 の「主メモリ」です。

---

## 8. AIエージェント連携（MCPサーバー）

Claude Code などの **MCP（Model Context Protocol。AIエージェントが外部ツールを呼び出すための標準規格）クライアント**から、このバックエンドを直接操作できます。`mcp_server/` パッケージが、Web の操作パネルと同等のツール群（状態確認・アップロード・生成・ジョブ管理・出力取得・バッチ計画。本数の正本は [`Docs/MCP_SERVER_DESIGN.md`](Docs/MCP_SERVER_DESIGN.md) §8）を公開する MCP サーバーです。**AviUtl2 のタイムラインへの配置・編集はこのツール群の対象外**です（あくまでバックエンド単体の操作。タイムライン連携はフロントエンド側の拡張機能です）。

### 前提

`setup.bat` を一度実行していれば、セットアップの最後にリポジトリ直下へ **`.mcp.json` が自動生成**されます（このマシンの `.venv\Scripts\python.exe` への絶対パス入り）。手で書く必要はありません。実際に操作するには、生成ジョブを受け付ける **`run.bat` でバックエンドを起動しておく**必要があります（MCP サーバー自身はバックエンドを起動しません。`backend_status` ツールで疎通を確認できます）。

### Claude Code での使い方

1. このリポジトリのフォルダを Claude Code で開く。
2. 初回はワークスペースの信頼確認と、プロジェクトスコープの MCP サーバー登録に対する承認（**⏸ Pending approval**）が表示されるので、内容を確認して承認する。
3. `/mcp` コマンドで `nz-videomni` サーバーとツールの一覧が出れば成功（本数の正本は [`Docs/MCP_SERVER_DESIGN.md`](Docs/MCP_SERVER_DESIGN.md) §8）。
4. 承認をやり直したい場合（設定を変えた・一度拒否してしまった等）は `claude mcp reset-project-choices` を実行すると、次回起動時に承認確認からやり直せる。

### 他のMCPクライアント向け設定

Claude Code 以外の MCP クライアントでは、`.mcp.json` と同じ内容を各クライアントの設定に絶対パスで書きます（`<repo>` はこのリポジトリの絶対パスに置き換えてください）。

```json
{
  "mcpServers": {
    "nz-videomni": {
      "command": "<repo>\\.venv\\Scripts\\python.exe",
      "args": ["-m", "mcp_server"],
      "env": { "PYTHONUTF8": "1" }
    }
  }
}
```

### ツール一覧

ツールの本数の正本は [`Docs/MCP_SERVER_DESIGN.md`](Docs/MCP_SERVER_DESIGN.md) §8 です。

| ツール | 説明 |
|---|---|
| `backend_status` | バックエンドの疎通状況を確認する |
| `get_config` | バックエンドの実効設定を取得する（`GET /config`）。快適上限の表 `limits.comfort_budgets` の読み方は [`Docs/COMFORT_LIMIT_TABLE.md`](Docs/COMFORT_LIMIT_TABLE.md) 第 1 節 |
| `list_models` | 選択可能なモデル（transformer / text_encoder / video_vae / audio）を一覧する。**ベースモデル（LTX 2.3 / LTX 2.5 / MiniMax H3）の一覧・導入状況・いま選ばれているもの**もここで分かる |
| `load_pipeline` | パイプライン（推論モデル一式）を読み込む（`POST /pipeline/load`）。`base_model` に `"LTX23"` / `"LTX25"` / `"MiniMaxH3"` を渡すと**ベースモデルを切り替える** |
| `unload_pipeline` | パイプラインをメモリから解放する |
| `list_loras` | 選択中のベースモデルで使える LoRA を一覧する（`GET /loras`。MiniMax H3 では `models/MiniMaxH3/LoRA/` の LoRA） |
| `upload_image` | ローカルの画像ファイルをアップロードする（I2V・キーフレーム用） |
| `upload_video` | ローカルの動画ファイルをアップロードする（V2V・参照動画用）。`max_frames` を渡すと**尺（フレーム数）とフレームレートを実測して返す**ので、撮り直しの窓の開始秒を決める下調べに使える（先頭Nフレームだけ残す切り詰めも兼ねる引数なので、測るだけのときは元の尺より確実に大きい値を渡してください）。`trim_start_sec` と `trim_duration_sec`（秒）を両方渡すと、その区間だけを切り出して保存する（画角拡張は元の動画の先頭から使うので、途中の区間を広げたいときに使う） |
| `upload_audio` | ローカルの音声ファイル（動画ファイルの音声トラックも可）をアップロードする（A2V用） |
| `submit_generate` | 単発の動画生成ジョブを登録する（T2V/I2V、`POST /generate`。MiniMax H3 では単発の A2V も〔`source_audio_id`・`source_audio_strength`〕）。`attention_backend` ほか生成の高速化7項目（`vram16_mode` は MiniMax H3 専用）と MiniMax H3 専用の `pi_h3`・`sol_vae`・`spark_h3`（と 2 つの数 `spark_h3_topk_ratio`・`spark_h3_full_steps`）・`keep_reference_latents`・`te_combined_read`、3 つのベースモデルで使える `keep_text_conditioning` と Dynamic Prompts の 3 引数（`dynamic_prompts_enabled` ほか。§5「Dynamic Prompts」）に加え、**画角拡張（Outpainting）の7引数**も指定できる（送り方は選択中のベースモデルに合わせて自動で切り替わる。MiniMax H3 では元の動画を `outpaint.source_video_id` で送り、`in-outpainting` の LoRA を足さない。音声は `outpaint_audio_strength` で、`outpaint_freeze_source_audio` は H3 では指定しない）。**部分の描き直し（Inpainting）の5引数**（`inpaint_*`。元の動画は `reference_video_id` で渡す。送り方は画角拡張と同じく選択中のベースモデルに合わせて自動で切り替わる。詳細はツールの説明）と、MiniMax H3 では参照素材からの生成（Ref2VA）の `references`（`upload_image`・`upload_video`・`upload_audio` で上げた ID と、プロンプトの札 `<Picture 1>` などの番号）も指定できる |
| `submit_chain` | クリップチェーン生成ジョブを登録する（V2V/A2V/連結、`POST /generate/chain`）。生成の高速化の7項目（`vram16_mode` は MiniMax H3 専用で、省略すると既定の on）と MiniMax H3 専用の `pi_h3`・`sol_vae`・`spark_h3`（と 2 つの数）・`keep_reference_latents`・`te_combined_read`、3 つのベースモデルで使える `keep_text_conditioning` と Dynamic Prompts の 3 引数、MiniMax H3 のステップ数と shift（`num_inference_steps`・`shift_video`・`shift_audio`。連結全体に 1 つの値で、省略すると既定値）に加え、**撮り直し（Retake）の6引数**（`retake_audio_strength` は MiniMax H3 専用）と、**Stage-2 の窓（`stage2_window`。16 名から選ぶ。既定 `standard`）**、LTX の素材（末尾）の 4 引数（`end_source_*`。錨の長さ `end_source_context_frames` の既定は操作パネルと同じ 8。下の「注意事項」の ⚠）も指定できる。V2V の `source_video_context_frames` は省略するとベースモデルの既定（LTX は 73、MiniMax H3 は 22）。MiniMax H3 のクリップ間の重なりは `overlap_pixel_frames` で選ぶ（省略すると 22。選べる値は §7.6 の「クリップの連結」）。MiniMax H3 では各クリップの参照素材（`clips[i].references`。形は `submit_generate` と同じ）と、クリップごとの A2V の音声（`clips[i].source_audio`）、長い音声 1 本を各クリップへ配る `source_audio_id`（強さは `source_audio_strength`。§7.6 の「長い音声から口の動きを合わせる」）と、**色調の補正 Latent anchor の 7 引数**（`latent_anchor`〔省略すると操作パネルと同じく、使えるときだけ送る〕と、6 つの値 `latent_anchor_strength`・`latent_anchor_ramp_end_frame`・`latent_anchor_start_frame`・`latent_anchor_end_frame`・`latent_anchor_cap_contrast_pct`・`latent_anchor_cap_color_pct`。§5「[Latent anchor](#latent-anchor)」）も指定できる |
| `submit_alpha_gen` | Alpha Gen（動画から白黒のマット動画を作る）のジョブを登録する（`POST /generate/alpha`）。**LTX 2.5 専用**。1 段原寸モードが既定で、`light_mode` で軽量モード（既存の 2 段の経路）になる |
| `job_status` | 1件のジョブの詳細を取得する（全文） |
| `list_jobs` | 全ジョブの一覧を要約付きで取得する |
| `wait_for_job` | ジョブが終端状態になるまで待つ（最大45秒でタイムアウト） |
| `cancel_job` | 未終了のジョブをキャンセルする |
| `delete_job` | 終了済みジョブの記録と出力フォルダを削除する |
| `purge_terminal_jobs` | 終了済みジョブをまとめて削除する（`dry_run` あり） |
| `join_job` | V2V継続ジョブの続きの動画を、元動画の後ろにつなぐ（`joined.mp4`） |
| `get_job_video_path` | ジョブの出力動画（`output.mp4`）のローカル絶対パスを返す |
| `get_joined_video_path` | join済み動画（`joined.mp4`）のローカル絶対パスを返す |
| `get_job_matte_path` | Alpha Gen のジョブのマット（`matte.mkv`）のローカル絶対パスを返す |
| `export_alpha_rgba` | Alpha Gen の完了したジョブから、透過つき動画 `rgba.mov`（ProRes 4444）と確認用の `alpha_preview.mp4`（市松模様の背景）を作り、ローカル絶対パスを返す（`POST /jobs/{id}/alpha/rgba`。しきい値 2 つは省略できる。GPU は使わない。45 秒で返らなければエラーにせず `finished: false`） |
| `export_alpha_chroma` | Alpha Gen の完了したジョブから、背景を `color`（8 色から選ぶ。必須）で塗りつぶした `chroma_<色>.mp4` を作り、ローカル絶対パスを返す（`POST /jobs/{id}/alpha/chroma`。それ以外は `export_alpha_rgba` と同じ） |
| `save_job_video` | 出力動画をローカルの任意フォルダへコピーする（`which="matte"` で Alpha Gen のマット `matte.mkv`、`which="rgba"`・`"alpha_preview"` で `export_alpha_rgba` が作った 2 本、`which="chroma"` と `color` で `export_alpha_chroma` が作ったその色の 1 本をコピー） |
| `get_mp4_info` | 動画ファイルに書き込まれた生成条件（`comment` タグ）を読み出す（`POST /utils/mp4-info`）。このアプリが生成した `output.mp4`／`joined.mp4` なら `metadata.json` と同じ JSON が返る。パスは MCP サーバーを動かしているマシン上のもの |
| `plan_a2v_batch` | A2Vバッチの実行計画を立てる（音声フォルダを走査し、選択中のベースモデルを `GET /models` で 1 回読んで送り先を決める。MiniMax H3 なら `submit_generate`〔17n+5〕、LTX なら `submit_chain`〔8n+1〕の計画。アップロードとジョブ投入はしない） |

各ツールの引数の意味はツールの説明文（docstring）が正本で、設計の理由は [`Docs/MCP_SERVER_DESIGN.md`](Docs/MCP_SERVER_DESIGN.md) にあります。

### 典型ワークフロー

**T2V（テキストから動画）**:
1. `submit_generate` でプロンプト等を指定してジョブを登録する（`job_id` が返る）。
2. `wait_for_job` を繰り返し呼ぶ（1回で終わらなければ `timed_out: true` が返るので、終端状態になるまで呼び直す）。
3. `get_job_video_path` で出力動画のローカル絶対パスを取得する。

**I2V（画像から動画）**:
1. `upload_image` でローカルの画像をアップロードし `image_id` を得る。
2. `submit_generate` の `conditioning_images` にその `image_id` を指定してジョブを登録する。
3. 以降は T2V と同じ（`wait_for_job` → `get_job_video_path`）。

**LTX 2.5 へ切り替えて T2V**:
1. `list_models` で `base_models` を見て、切り替えたいベースモデルが `installed: true` であることを確認する（いま選ばれているものは `active_base_model`）。
2. `load_pipeline(base_model="LTX25")` を呼ぶ。ワーカーの載せ替えが起きるので数秒〜十数秒かかります。
3. `backend_status` の `status.state` が `ready`・`status.base_model` が `LTX25` になったことを確認する。
4. 以降は T2V と同じ。**切り替え直後の1本目だけは通常の約2倍**かかるので、`wait_for_job` を多めに呼び直してください。
5. LTX 2.3 へ戻すときは `load_pipeline(base_model="LTX23")`。**`submit_chain` が投げられるモードは LTX 2.5 でも全部通ります**（§7.1）。

**A2Vバッチ（音声フォルダの一括生成）**:
1. `plan_a2v_batch` で音声フォルダを走査し、行ごとの計画（音声パス・提案フレーム数・同stem画像等）と、送り先のツール（`target`。MiniMax H3 は `submit_generate`、LTX は `submit_chain`）を得る。選択中のベースモデルを読めなかったときは LTX の形で計画され、`note` にそう書かれる（MiniMax H3 で使うときは、バックエンドで H3 を読み込んでから呼び直す）。
2. 各行について **順番に**（同時1ジョブ制約のため直列で）: `upload_audio` → `target` のツール（手順は計画の `next_steps`）→ `wait_for_job` を繰り返し呼ぶ → `save_job_video` で任意の出力フォルダへ保存する。

### 注意事項

- **同時実行は1ジョブまで**: ジョブ実行中に新しい `submit_generate` / `submit_chain` を呼ぶと **409 JOB_BUSY** になります。モデルの読み込み中に呼ぶと **409 PIPELINE_LOADING** になります（読み込みが終わってから呼び直してください）。**ベースモデルの切り替え**（`load_pipeline` の `base_model` 引数）も**ワーカーの載せ替え**を伴うため、ジョブ実行中は同じく 409 で断られます。
- **`wait_for_job` は最大45秒でタイムアウト**します。エラーにはならず `timed_out: true` とその時点の進捗を返すので、終端状態になるまで繰り返し呼んでください。
- **`config.yaml` を変更した場合は MCPサーバーの再起動が必要**です（設定は起動時に1回だけ読み込みます）。MCPサーバーは Claude Code のプロセス内で管理されるサブプロセスなので、**Claude Code 自体を再起動**すれば再読み込みされます。
- 生成された動画は base64 等で埋め込まれず、**常にローカルの絶対パス**で返されます（`save_job_video` で任意のフォルダへコピーも可能）。パスは MCP サーバーを動かしているマシン上のものです。
- **「生成の高速化（Acceleration）」の7項目は、すべて MCP のツールに公開しています**（`attention_backend` / `block_swap_prefetch` / `keep_resident` / `fused_gguf_dequant_kernel` / `vae_mode` / `keep_resident_embeddings` / `vram16_mode`。`vram16_mode` は `submit_generate` と `submit_chain` の両方で、省略すると送らずベースモデルの既定）。**`vram16_mode=True` は MiniMax H3 専用で、LTX 2.3・LTX 2.5 では 422 になります。** それを除くと、**LTX 2.5 で 422 になるのは `vae_mode`（PrunaVAED）の1つだけ**、**LTX 2.3 で 422 になるのは `keep_resident_embeddings`（LTX 2.5 専用）の1つだけ**、**MiniMax H3 ではこの 2 つがどちらも 422 になり、`fused_gguf_dequant_kernel` は一覧に載りますが 422 にはならず、無視されます**（§7.1・§7.6。ツール側からは `list_models` の `base_models[].unsupported_features` でも確認できます）。`attention_backend` の既定は `"sage"` で、`"sdpa"` とは絵の細部が違います（既定が変わったときの影響も[注意書き](#sage-seed-note)にあります）。`vae_mode="prune_vaed"` も、選ぶと絵が変わります（[注意書き](#prunavaed-quality-note)）。実際に使われた方式はメタデータの `attention_used` / `vae_mode_used` に記録されます。**MiniMax H3 専用の `pi_h3`（`submit_generate` と `submit_chain` の両方）は、`"off"` 以外を指定すると LTX 2.3・LTX 2.5 では 422 になります。** 使われたかはメタデータの `pi_h3_used` に記録されます。**MiniMax H3 専用の `sol_vae`（`submit_generate` と `submit_chain` の両方）も、`True` を指定すると LTX 2.3・LTX 2.5 では 422 になります。** 実際に使われたか、通常の VAE に切り替わったかは、メタデータの `sol_vae_used`（`"on"` / `"on->off"`）に記録されます。**MiniMax H3 専用の `spark_h3`（`submit_generate` と `submit_chain` の両方）も、`True` を指定すると LTX 2.3・LTX 2.5 では 422 になります。** 間引いて計算したか、一度も間引かなかったかは、メタデータの `spark_h3_used`（`"on"` / `"on->off"`）に記録されます（§5「[Spark-H3](#spark-h3)」）。**MiniMax H3 専用の `keep_reference_latents`（`submit_generate` と `submit_chain` の両方）も、`True` を指定すると LTX 2.3・LTX 2.5 では 422 になります。** 使い回したかは、メタデータの参照ごとの `latent_cache` に記録されます（§5「[参照素材の潜在の常駐](#keep-reference-latents)」）。**MiniMax H3 専用の `te_combined_read`（`submit_generate` と `submit_chain` の両方）も、`True` を指定すると LTX 2.3・LTX 2.5 では 422 になります。** まとめて処理したかは、メタデータの `h3.phases.encode.te_combined`（Chained は 1 本目のクリップの分）に記録されます（§5「[テキストエンコーダーのまとめ読み](#te-combined-read)」）。**MiniMax H3 専用の `latent_anchor`（`submit_chain` だけ）も、`True` を指定すると LTX 2.3・LTX 2.5 では 422 になります**（MiniMax H3 でも、pi-H3・撮り直し〔Retake〕と一緒に指定したときと、クリップが 1 つのときは 422 です）。**省略すると、操作パネルの既定（オン）と同じく、使えるときだけ送ります**（このため MiniMax H3 の 2 クリップ以上の連結の出力が変わります。§5「[Latent anchor](#latent-anchor)」の ⚠）。 補正の記録は、メタデータの `h3.latent_anchor` と `h3.clips[i].latent_anchor` に残ります（§5「[Latent anchor](#latent-anchor)」）。**`keep_text_conditioning`（`submit_generate`・`submit_chain`・`submit_alpha_gen`）は、MiniMax H3・LTX 2.3・LTX 2.5 のどれでも使えます（`submit_alpha_gen` そのものは LTX 2.5 だけ）。** 使い回したかは、メタデータの `h3.phases.encode.te_cache`（MiniMax H3。Chained はクリップごと）、`ltx23.te_cache`（LTX 2.3）、`ltx25.te_cache`（LTX 2.5）に記録されます（§5「[テキストエンコーダーの条件付けのキャッシュ](#keep-text-conditioning)」）。
- **`submit_generate` / `submit_chain` には引数 `embed_mp4_metadata`（既定 `True`）があります。** `False` にすると、完成した mp4 に生成条件を書き込みません（§5「[生成条件を mp4 に記録する](#mp4-recipe)」）。
- **⚠ 2026-12-19 の更新で、`submit_chain` の `end_source_context_frames`（素材（末尾）の錨の長さ）の既定が 72 から 8 に変わりました。** 操作パネルが送る値に揃えたものです。素材（末尾）を使っていてこの引数を省略していた呼び出しは、同じ設定・同じ seed でも以前と同じ動画になりません（以前と同じにしたいときは `end_source_context_frames=72` を指定してください）。
- **⚠ 2026-12-23 の更新で、次の指定はエラーになります。** ツールに無い名前の引数、空の文字列の素材 ID、素材の ID を付けない `source_video_context_frames`、同じく `end_source_*`（こちらは既定と違う値のときだけ）です。以前は、多くが知らせなしに無視されていました。使わない引数は、省略してください。

---

## ライセンス

本リポジトリは **Apache-2.0** です（[LICENSE](LICENSE) を参照してください）。`engine/` は LTX-2 / LTX-Desktop 由来の派生コードを含むため、再配布時は上流の帰属表示を保持してください（[`engine/VENDOR_NOTICE.md`](engine/VENDOR_NOTICE.md)）。モデルウェイトは LTX-2 Community License に従ってください。

**MiniMax H3 を導入する場合は、そのモデルに別のライセンスが適用されます。** ライセンスの名称は **MiniMax H3 COMMUNITY LICENSE AGREEMENT** で、本文は [`https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE`](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) にあります（`install-MiniMaxH3.bat` が同じ本文の写しを `models/MiniMaxH3/LICENSE` に置きます）。**このモデルを利用できる地域は、EU・英国・韓国・米国を除く全世界です。** 本プロジェクトは MiniMax H3 の重みを再ホストしておらず、`install-MiniMaxH3.bat` は公開元のリポジトリからお使いのパソコンへ直接ダウンロードするだけです。高速化の Sol-H3-VAE の重み（`Comfy-Org/MiniMax-H3` の配布物）にも、このライセンスが適用されます（Sol-H3-VAE の復元処理のコードは、NVIDIA が Apache-2.0 で公開した実装を読んで本プロジェクトが書いたものです）。高速化の pi-H3 の重み（`Lakonik/pi-H3` の配布物）は、MiniMax H3 Community License の下の派生物（Model Derivative）として公開されていて、利用できる地域の条項も同じです（本文は [`https://huggingface.co/Lakonik/pi-H3/blob/main/LICENSE.md`](https://huggingface.co/Lakonik/pi-H3/blob/main/LICENSE.md)）。本プロジェクトは pi-H3 の重みも再ホストしておらず、`install-MiniMaxH3-pi-H3.bat` は配布元のリポジトリからお使いのパソコンへ直接ダウンロードするだけです。**ライセンスの条件を確かめ、守るのは、モデルを取得して使う方ご自身の責任です。** 使う前に必ず本文を読んでください。

**MiniMax H3 の高速化 Spark-H3** は、作者（GitHub の [`zechengtang/Spark-H3`](https://github.com/zechengtang/Spark-H3)）が **Apache-2.0** で公開しているものです。本プロジェクトは、作者の配布物のうち製品が使う Python のファイルを、作者の `LICENSE` と一緒に、1 バイトも変えずに [`engine_h3/third_party/spark_h3/`](engine_h3/third_party/spark_h3/) に置いています（出どころとファイルごとの SHA-256 は、同じフォルダの `README.md`）。組み立て済みの部品（`spark-h3-kitchen`。作者の `LICENSE` と `NOTICE` が付いています）は、`install-MiniMaxH3.bat` が導入のときに作者の GitHub の Releases から直接取得するもので、本プロジェクトは再ホストしていません。
