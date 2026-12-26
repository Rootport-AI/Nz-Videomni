"""FastMCP server construction + stdio entrypoint.

NEVER ``print()`` anywhere under ``mcp_server/`` (here or in any ``tools/*``
module): the stdio transport carries JSON-RPC on stdout, so any stray byte on
that stream corrupts every message after it. All logging in this process goes
to stderr instead (``logging.basicConfig(stream=sys.stderr, ...)`` in
:func:`main`).
"""

from __future__ import annotations

import logging
import sys
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from mcp_server.tools import register_all

SERVER_NAME = "nz-videomni"

INSTRUCTIONS = """\
Nz-Videomni バックエンド（LTX 2.3 / LTX 2.5 / MiniMax H3 動画生成）を操作するためのツール群です。

■ ベースモデル（LTX 2.3 / LTX 2.5 / MiniMax H3）の切り替え
  バックエンドは複数のベースモデル（推論エンジンごと入れ替わる大枠）を持ち、
  一度に1つだけが選択されています。list_models の base_models[] で、導入済みか
  （installed）・現在選択中か（active）・そのベースモデルで使えない機能
  （unsupported_features）を確認してください。切り替えは
  load_pipeline(base_model="LTX25") のように id を渡します。base_model だけを
  渡すと、切り替え先のベースモデルで最後に読み込んだ重みの選択で読み込みます
  （使えなくなった重みのカテゴリは default）。重みを固定したいときは models も
  明示してください（既定に戻したいカテゴリは "default"）。切り替えは
  ワーカーの載せ替えを伴い数秒〜十数秒かかるので、backend_status の
  status.state が ready になったことを確認してから生成を投げてください。
  切り替え直後の1本目の生成はキャッシュが冷えていて遅くなります
  （wait_for_job がタイムアウトしても失敗ではないので呼び直してください）。
  この説明では速さとメモリの実測値を書きません。数値は各ツールの説明
  （load_pipeline / submit_generate / submit_chain）を見てください。
  フレーム数・画角・fps の決まりはベースモデルごとに違います。list_models の
  base_models[].constraints が正本です（LTX は 8n+1・64 の倍数・1〜60fps）。
  MiniMax H3 の例: load_pipeline(base_model="MiniMaxH3") で切り替え、
  submit_generate(prompt=..., width=640, height=384, num_frames=124,
  frame_rate=24) のように、num_frames は 17n+5 かつ 22 以上、幅と高さは
  32 の倍数、fps は 24 固定で指定します（num_frames の既定 49 は LTX の値
  なので、H3 で省略すると 422 になります）。H3 では submit_generate と
  submit_chain の num_inference_steps / shift_video / shift_audio（省略で
  既定 20 / 12 / 3）が選べます。H3 では高速化の pi-H3（submit_generate と submit_chain の
  pi_h3。"off"〔既定〕/ "4steps" / "2steps"〔この 2 つは pi-H3 v1.0〕/
  "v15_4steps" / "v15_2steps"〔この 2 つは pi-H3 v1.5〕）も選べ、有効のあいだはステップ数と
  shift を指定せず選択の値（4steps と v15_4steps は 4 / 12 / 3、2steps と v15_2steps は
  2 / 12 / 3。正本は list_models の constraints.pi_h3）で動きます。重みは
  install-MiniMaxH3-pi-H3.bat で版を選んで取得し、どの版が導入されているかは
  backend_status の status.pi_h3.available で分かります（導入されていない版を送ると
  422 MODEL_FILE_MISSING。詳細は submit_generate の説明）。
  H3 では高速化の Sol-H3-VAE（submit_generate と submit_chain の sol_vae。
  既定 false）も選べ、復号だけを軽量版に差し替えます（pi_h3 とは同時に
  指定できません。重みが無い、または動画が大きすぎるときは通常の VAE で
  復号し、メタデータの sol_vae_used が "on->off" になります）。
  H3 では高速化の Spark-H3（submit_generate と submit_chain の spark_h3。
  既定 false。数は spark_h3_topk_ratio〔既定 0.2〕と spark_h3_full_steps〔既定 2〕）
  も選べ、ノイズ除去の本体の注意の計算を間引きます（attention_backend に重ねて
  使います。オンにすると、オフのときと出力が変わります）。使えない環境・総ステップ数が
  spark_h3_full_steps 以下のとき・短い動画では、Spark-H3 なしで完走し、
  メタデータの spark_h3_used が "on->off" になります。使えるかどうかは
  backend_status の status.acceleration.spark_h3_available で分かります。
  H3 では参照素材の符号化結果の保持（submit_generate と submit_chain の
  keep_reference_latents。既定 false）も選べ、参照画像・参照動画・参照音声を
  符号化した結果をワーカーのメインメモリに保持して、同じアップロードの id を
  使う次の生成と、連結の後ろのクリップで符号化を省きます（符号化する範囲、つまり
  画像は縮小後の大きさ、動画は実際に使うフレーム数、音声は実際に使う長さも同じ
  ときだけ。違えば符号化し直します。生成結果は変わりません。
  メインメモリ 64GB 以上を推奨。参照の無いジョブや false のジョブが来ると、
  保持した分は消えます）。
  テキストエンコーダーの条件付けの保持（submit_generate / submit_chain / submit_alpha_gen の
  keep_text_conditioning。既定 false。MiniMax H3・LTX 2.3・LTX 2.5 で使えます）を選ぶと、テキストエンコーダーの出力を
  ワーカーのメインメモリに保持して、入力が同じ次の生成と、連結のクリップで
  テキストエンコーダーの段を省きます（入力は、プロンプトの文字列と、テキスト
  エンコーダーが読む素材。違えば通し直します。Positive と Negative は別々に
  持ち、片方だけが変わったら、もう片方は使い回します。生成結果は変わりません。
  メインメモリを使います。false のジョブが来ると、保持した分は消えます。
  MiniMax H3 の keep_reference_latents とは別の機能で、同時に使えます。
  LTX 2.5 は、そのジョブが渡す文字列の並びの全体が同じときだけ使い回します）。
  H3 ではテキストエンコーダーのまとめ読み（submit_generate と submit_chain の
  te_combined_read。既定 false）も選べ、プロンプトが複数あるとき（連結の各クリップ・
  ネガティブプロンプト）、テキストエンコーダーの 1 回の読み込みでまとめて処理します
  （生成結果は変わりません。実験的な機能で、実機で確かめてあるのは
  RTX 4070 Ti SUPER だけです）。
  H3 の連結（submit_chain）では色調補正の Latent anchor も使えます（連結する
  クリップが増えると濃くなる色調を、2 本目以降でクリップ 1 の色調へ寄せます。
  オンにすると出力が変わり、細部が少し甘くなることや内容が変わることがあります）。
  latent_anchor を省略すると、操作パネルの既定（オン）と同じく、H3 で 2 クリップ
  以上かつ pi_h3 が off ならオン、それ以外はオフです。切るには false、true は常に
  オンの指定です（使えない条件では 422）。値（latent_anchor_strength・
  latent_anchor_ramp_end_frame・latent_anchor_start_frame / latent_anchor_end_frame・
  latent_anchor_cap_contrast_pct・latent_anchor_cap_color_pct）の意味は submit_chain
  の説明、範囲と既定値の正本は list_models の constraints.chain.latent_anchor です。
  Dynamic Prompts（submit_generate と submit_chain の dynamic_prompts_enabled。
  既定 false。全ベースモデル共通）を true にすると、プロンプトの {a|b} の選択や
  __name__ のワイルドカードをサーバーが展開します（dynamic_prompts_link_seed で
  展開を seed に連動、dynamic_prompts_write_template で展開前のプロンプトの記録）。
  H3 では VRAM 16GB mode（submit_generate と submit_chain の vram16_mode。省略で
  既定 on。切るときだけ false）も選べ、収まらないときはジョブが failed になり、
  job_status の error が「GPU_OOM: …」で始まって案内（解像度かフレーム数を
  下げるか、VRAM 16GB mode を切ってください）を含みます。LTX で vram16_mode=true を送ると 422
  FEATURE_UNSUPPORTED です。H3 は単発の T2V と I2V（キーフレームは最大 10 枚・
  frame_idx は 0〜num_frames−1 の任意のフレーム・strength は指定しない）
  と単発の A2V（submit_generate の source_audio_id と
  source_audio_strength。H3 専用）と、クリップの連結（submit_chain。
  重なりは overlap_pixel_frames で 5 / 22 / 39 フレーム（省略で 22）・2 本目以降は
  重なり＋17 フレーム以上。ステップ数と shift は
  submit_chain の num_inference_steps / shift_video / shift_audio で選べ、
  省略で既定の 20 / 12 / 3。pi_h3 を選んだときは選択の値で動きます）に
  対応します。連結の
  キーフレーム（clips[i].conditioning_images。どのクリップにも置ける。strength は
  指定しない。指定すると 422 FEATURE_UNSUPPORTED の keyframe_strength）も使えます。V2V
  （source_video_id）で引き継ぐフレーム数 source_video_context_frames は、
  H3 では 22 / 39 / 56 / 73 です（省略で系統の既定。H3 は 22、
  LTX は 73。H3 で入力動画があればクリップ 0 は引き継ぎ＋17 フレーム以上で、
  1 本でも可）。撮り直し（Retake）は H3 でも使えます（下の「撮り直し」の節）。
  ネガティブプロンプトは H3 では VSF 方式だけで、submit_generate でも
  submit_chain でも nag_enabled=true と neg_method="vsf" を指定すれば使えます
  （既定の neg_method="nag" は 422 FEATURE_UNSUPPORTED の nag）。
  H3 の連結の A2V は、クリップごとの clips[i].source_audio か、最上位の
  source_audio_id（2 クリップ以上。長い音声 1 本を、自分の音声を持たないクリップへ
  submit_chain が配ります。強さは source_audio_strength。詳細は submit_chain の
  説明の「V2V / A2V」）で使えます。素材（末尾）・
  reference_video_id は 422 FEATURE_UNSUPPORTED になります（使えない機能は
  unsupported_features を見てください）。H3 でも submit_generate と submit_chain の loras（スタイル LoRA・
  Turbo LoRA。名前は H3 を選んでいるときの list_loras で確認）は使えます。
  H3 でも loras の各要素の audio_strength（音声だけの強度。省略時は strength と同じ）が効きます。
  H3 では参照素材からの生成（Ref2VA）も使えます（submit_generate の references、
  submit_chain の clips[i].references。詳細は submit_generate の説明）。
  全クリップで同じ素材を使うときは、各クリップに同じ id を書きます。
  LTX 2.5 で submit_generate が使えないのは vae_mode（既定値以外）と、
  MiniMax H3 専用の vram16_mode=true・source_audio_id・pi_h3（"off" 以外）・
  sol_vae=true・spark_h3=true・keep_reference_latents=true・te_combined_read=true・references（1 件以上）だけです（422 FEATURE_UNSUPPORTED）。nag_enabled（ネガティブプロンプト。NAG と VSF）
  は LTX 2.5 でも使えます（negative_prompt / nag_scale / nag_tau / nag_alpha /
  neg_method / vsf_scale も効きます）。
  ただし nag_alpha=0 にしても「NAG なし」とビット単位で同じ絵にはならないので、
  無効化したいときは nag_enabled を false にしてください。
  撮り直し（retake_*）・画角拡張（outpaint_*）・部分の描き直し（inpaint_*）の
  引数は、ネガティブプロンプトの引数（nag_enabled ほか）と併用できます。
  vae_mode の "prune_vaed"（PrunaVAED）が使えるのは LTX 2.3 だけで、LTX 2.5 と
  MiniMax H3 では 422 FEATURE_UNSUPPORTED です。
  keep_resident（モデル骨格の常駐）が使えるのは LTX 2.3・LTX 2.5・MiniMax H3
  です（既定 off。ただし、それぞれ常駐する中身が違い、2.3 が抱えるのは全部品の
  骨格、2.5 が抱えるのはテキストエンコーダの重みだけ、H3 が抱えるのは DiT・
  映像の復号器・音声 VAE です〔すべて CPU 上〕。常駐ぶんのメモリを多く使います）。
  keep_resident_embeddings（埋め込み処理器の常駐）は LTX 2.5 専用です
  （既定 off。常駐ぶんのメインメモリを多く使います。keep_resident とは別の
  スイッチで、両方 on にするとメモリ増分は加算されます）。LTX 2.5 以外
  （LTX 2.3・MiniMax H3）を選んでいるときに true を送ると 422
  FEATURE_UNSUPPORTED になります。
  attention_backend（SageAttention）も LTX 2.5 で使えます
  （既定 "sage"）。ただしこれは他の高速化と違い、"sage" と "sdpa" では
  同じシードでも生成結果の細部が違います。速さは動画の大きさに強く依存し、
  大きい動画ほど効きます。小さい動画では効かないか、かえって遅く
  なることがあります。SageAttention を使えない環境では 422 にはならず
  自動的に "sdpa" へ降格して完走します（この降格の規律は 2.3 と同じです）。
  loras（スタイルLoRA・制御系IC-LoRA）と reference_video_id、および
  conditioning_attention_strength / reference_video_strength は LTX 2.5 でも
  使えます（list_loras の一覧はベースモデルの系統ごとで、LTX 2.3 と
  LTX 2.5 は同じ一覧です）。submit_chain は連結生成そのものに加えて
  source_video_id（V2V継続）と source_audio_id（A2V。複数クリップにまたがる
  長尺A2Vも含みます）、loras と reference_video_id（複数クリップにまたがる
  長尺IC-LoRAも含みます）が使えます。submit_chain のモードは、撮り直し
  （Retake）と end_source_video_id / end_source_image_id（素材（末尾））を
  含めて LTX 2.5 でもすべて使えます。submit_chain で LTX 2.5 では使えないのは
  vae_mode（既定値以外）と、MiniMax H3 専用の pi_h3（"off" 以外）・sol_vae=true・spark_h3=true・keep_reference_latents=true・te_combined_read=true・latent_anchor=true・overlap_pixel_frames・vram16_mode=true・clips[i].source_audio・clips[i].references（1 件以上）です（source_audio_strength は送る前にエラー。keep_resident・attention_backend・
  nag_enabled は submit_chain でも使えます）。keep_resident_embeddings は
  submit_chain でも LTX 2.5 専用で、LTX 2.5 以外（LTX 2.3・MiniMax H3）では
  422 になります。
  撮り直し（Retake）は submit_chain の引数（retake_* の 6 引数）、画角拡張
  （Outpainting）は submit_generate の引数（outpaint_* の 7 引数）で、
  どちらも LTX 2.3 / LTX 2.5 / MiniMax H3 で使えます。
  下の専用の節を読んでください。
  ほかに知っておくとよい引数とツール（詳細は各ツールの説明）:
  submit_chain の stage2_window は Stage-2 の窓の名前です
  （chain_math.STAGE2_WINDOW_PRESETS の名前から選ぶ。既定は standard）。
  submit_chain の chunked_upsample は既定 on のチャンク化アップサンプル
  です（説明は submit_chain の説明の「その他」）。
  submit_generate / submit_chain の embed_mp4_metadata は既定 on で、
  生成条件を mp4 に埋め込みます。埋め込んだ内容は get_mp4_info で読めます。
  plan_a2v_batch はフォルダの wav を走査して1行ずつの計画を返すだけで、
  アップロードとジョブ投入は行いません。選択中のベースモデルを GET /models で
  読み、MiniMax H3 なら submit_generate（17n+5）、それ以外は submit_chain
  （8n+1）の計画を返します（確かめられないときは LTX の形と note）。返ってきた
  next_steps に沿って upload_audio と送り先のツールを呼んでください。
  Inpainting（部分の描き直し）は submit_generate の inpaint_* の 5 引数で、
  LTX 2.3 / LTX 2.5 / MiniMax H3 で使えます（元動画の ID は reference_video_id、
  マスクの ID は inpaint_mask_video_id）。width/height は元動画の実寸を、LTX は
  128 の倍数、H3 は 32 の倍数に切り上げた値です。LTX のマスクはちょうど
  num_frames 枚が要ります（upload_video の max_frames で先頭を切り詰められます）。
  LTX 2.3 / LTX 2.5 の Inpainting は prompt="" を許可しますが、MiniMax H3 では
  空・空白のみ不可（422）です。
  詳細は submit_generate の説明の「部分の描き直し」の節を読んでください。
  Alpha Gen（動画から白黒のマット動画を作る。LTX 2.5 専用）は submit_alpha_gen、
  その出口（透過つき動画・塗りつぶし動画）は export_alpha_rgba /
  export_alpha_chroma です（下の専用の節を読んでください）。

■ 同時実行は1ジョブまで
  バックエンドは生成ジョブを同時に1本しか実行しません。
  ジョブが進行中に新しい submit_generate / submit_chain / submit_alpha_gen を
  呼ぶと 409 JOB_BUSY
  エラーになります。先に job_status か wait_for_job で完了を確認してから次を
  投げてください。pipeline の読み込み（load_pipeline）も同様に、ジョブ実行中は
  できません。モデルの読み込み中に生成を投げると 409 PIPELINE_LOADING になります
  （読み込みが終わってから呼び直してください）。

■ 基本の流れは「投げて→待つ」（submit + poll）
  生成は時間がかかるため、submit_generate / submit_chain / submit_alpha_gen は
  ジョブを登録してすぐ job_id を返すだけです。結果は wait_for_job（または
  job_status を繰り返し呼ぶ）で確認してください。wait_for_job はタイムアウトしてもエラーには
  せず、その時点の進捗を timed_out フラグ付きで返します。

■ 動画はローカルの絶対パスで返る
  生成された動画は base64 などで埋め込まれず、常にサーバー機上の絶対パスで
  返されます（save_job_video で任意のフォルダへコピーも可能）。パスは
  MCPサーバーを動かしているマシン上のものです。

■ end_source（素材（末尾））はクリップ何件でも使えますが、1件を推奨します
  submit_chain の end_source_video_id / end_source_image_id を指定すると、
  clips が**1件のときは窓内モード**（素材がそのクリップ自身の末尾として凍結され、
  1つのデノイズ窓の中で素材へ到達するように生成されます。**推奨**）、
  **2件以上で source_video を併用しないときは逆順Chained**（最後のクリップから
  順に生成し、各クリップは
  1つ後ろのクリップの冒頭を自分の末尾として引き継ぎます。**受理されますが
  推奨外**——クリップの境目・末尾（錨直前）に映像のモーフや音楽の不統一と
  いった品質劣化が出ることがあり、これは仕様として許容しています）になります。
  出力の長さはどちらの場合もクリップの合計であって、素材の分だけ伸びることは
  ありません。品質を重視して複数クリップを
  終端付きで繋ぎたい場合は、end_source をクリップ1件ずつ使い、生成物を次の
  素材にして過去へ遡って生成する手動リレー（AviUtl2タイムライン側で組み合わせる）
  が実用的な回避策です。
  end_source_context_frames の既定は 8 です（操作パネルが送る値）。実機比較で
  最良で、錨が長いほど窓を素材の再現に費やし、生成の創造性が下がります。
  2件以上で source_video（冒頭動画）を併用すると**ブリッジモード**になります。
  クリップは通常どおり正順（先頭から順）に生成され、最後のクリップだけが両側で
  条件付けされます——冒頭は1つ前のクリップからののりしろ、末尾は素材（末尾）の
  凍結フレームです。内容の似ている2本の動画の間の欠落区間を補完する用途を
  想定しています。2本の内容が離れていると、最後のクリップの中でクロスフェードや
  不自然なモーフが起きますが、これは仕様として許容しています。
  **なおこの組み合わせは実験的な機能で、最後のクリップを長くすると映像がほぼ
  静止する時間が出ることがあります。**

■ 撮り直し（Retake）— submit_chain の retake_* の 6 引数
  既に手元にある動画の「まん中」だけを作り直す機能です（時間方向の
  inpainting）。retake_video_id（upload_video で取得）と
  retake_window_start_sec（作り直す窓の開始秒）を指定すると、サーバーが
  その窓だけを切り出して作り直し、窓まるごとを返します。
  **窓の長さを決めるのは clips[0].num_frames ただ1つで、長さを表す第2の
  引数は存在しません。** clips はちょうど1件です。窓長は系統ごとに違います。
  LTX は 8n+1 で [73, 上限] フレーム（上限は stage2_window で変わる。
  8×潜在フレーム数−7。standard で 169、high_resolution で 145、w61 で 481）。
  H3 は 17n+5 で [73, 481] フレームです。get_config の
  limits.retake_window_max_frames は LTX の既定窓（standard）の値で、H3 の窓は
  limits.retake_window_min_frames（73）から list_models の
  constraints.num_frames.max（481）までです。
  **retake_window_start_sec には既定値がありません**——retake_video_id を
  指定して省略すると、submit_chain がPOST前にエラーにします。
  **窓の開始秒を決める下調べには upload_video(file_path, max_frames=...)
  を使ってください**——max_frames を渡したときだけ、保存された動画の
  frame_count と fps が実測されて返ります（max_frames は「先頭Nフレームだけ
  残す」引数でもあるので、測るだけのときは元の尺より確実に大きい値を
  渡してください）。
  糊しろ（頭と尾で凍結する区間）は系統ごとに違います。LTX は retake_head_px
  （8n+1・既定25）と retake_tail_px（8の倍数・既定24）で、較正済みの推奨値
  なので**広げれば良いというものではありません**。H3 は 22 固定で、
  retake_head_px / retake_tail_px を指定しません（22 以外は 422）。どちらも
  指定しなければ送らず、サーバーが系統ごとの既定を使います。
  音声: H3 は retake_audio_strength（0〜1、既定 0.5）で決まります。0 で真ん中の
  音声を作り直し、1.0 で元の波形をそのまま戻します。LTX で指定すると 422 です。
  音声トラックの無い動画を撮り直すときは retake_audio_strength=0 を明示します
  （省略すると既定 0.5 が書き戻され、元の音声が無いので 422
  RETAKE_VIDEO_NO_AUDIO）。
  retake_regenerate_audio=False は LTX 用で、H3 では 422 です（代わりに
  retake_audio_strength=1.0）。
  source_video_id / source_audio_id / reference_video_id / end_source_* /
  clips[0].conditioning_images とはすべて排他です。
  プロンプトは LTX 2.3 / LTX 2.5 の Retake のみ prompt="" を許可し、
  MiniMax H3 では空・空白のみ不可（422）です。

■ 画角拡張（Outpainting）— submit_generate の outpaint_* の 7 引数
  手元の動画の外側を描き足して画角を広げる機能です。
  outpaint_pad_left / _right / _top / _bottom（px）のいずれかを0より大きく
  すると有効になり、4辺すべて0なら通常の生成のままです。
  **width / height は「拡張後の最終キャンバス」であり、パディングはその
  内側から切り出されます。** 元動画の解像度と一致しなければならないのは
  「残す領域」（width - pad_left - pad_right × height - pad_top -
  pad_bottom）のほうで、サーバーが実測して照合します。
  元動画は、どちらの系統でも reference_video_id に渡します（必須）。
  conditioning_images と crop_width/crop_height とは排他です。
  **送り方は系統で違い、submit_generate が選択中のベースモデルに合わせて
  自動で切り替えます**（list_models の有効なベースモデルの
  constraints.outpaint があれば MiniMax H3 の形、無ければ LTX の形）。
  - LTX 2.3 / LTX 2.5: 幾何条件は4つです: width/height は128の倍数・残す
    領域が元動画の解像度と一致・残す領域は縦横とも256px以上・元動画の
    フレーム数が num_frames 以上。
    **in-outpainting という制御系LoRAが必要で、submit_generate が自動で
    loras へ追加します**（既に同名を入れていれば何もしません）。
    **in-outpainting が導入されていない環境では404になる**ので、事前に
    list_loras で存在を確認してください。
    outpaint_blend_dilation_stage1（なじみ幅の段数、既定5）は stage 2 が5:2の
    比で自動追従するので、指定するのは stage 1 だけです。音声は
    outpaint_freeze_source_audio で決めます（outpaint_audio_strength は422）。
  - MiniMax H3: width/height は32の倍数・num_frames は 17n+5（22以上）・
    24fps です（残す領域の一致・縦横256px以上・フレーム数の条件は同じ）。
    元動画の縦横は偶数であること。**LoRA は不要で、何も注入しません。**
    音声は outpaint_audio_strength（0〜1、省略で既定0.5、1.0 は元の波形）で
    決めます。音声トラックの無い元動画では outpaint_audio_strength=0 を
    明示します（省略すると 422 OUTPAINT_VIDEO_NO_AUDIO）。
    **outpaint_freeze_source_audio は送らないでください**（H3 では422）。
    outpaint_blend_dilation_stage1 は省略でサーバーの既定
    （constraints.outpaint.blend_dilation_stage1.default）になり、stage 2 は
    ありません。
  **upload_video の応答は解像度を返しません。** キャンバス（LTX は128の倍数、
  H3 は32の倍数）を逆算するには、アップロード前にローカルで ffprobe 等により
  元動画の解像度を確認してください。
  プロンプトは LTX 2.3 / LTX 2.5・MiniMax H3 とも必須で、空文字列不可
  （MiniMax H3 では空白のみも 422）です。

■ Alpha Gen（アルファマット生成）— submit_alpha_gen
  手元の動画から、同じ寸法・同じフレーム数の白黒のマット動画（白＝不透明・
  黒＝透明・灰＝半透明）を作る機能です。**LTX 2.5 専用**で、LTX 2.5 以外
  （LTX 2.3・MiniMax H3）を選んでいるときは 422 FEATURE_UNSUPPORTED になります。
  upload_video で元動画を上げ、その video_id と num_frames（8n+1・9〜145）を
  渡します。fps は渡しません（元動画の fps のまま・変換なしで、マットも同じ
  fps で書き出します。固定フレームレートの素材に限ります）。プロンプトと
  LoRA はサーバーが固定します。
  **alpha-gen という IC-LoRA の登録とファイルが必要**で、無ければ 404 になるので、
  事前に list_loras で確認してください。
  既定は 1 段原寸モードで、縮小はしません（快適上限を超えると遅くなる
  だけです）。light_mode=true は既存の 2 段の経路（軽量モード）で、単発の
  快適上限に収まるまで縮小して生成し、元の寸法へ戻して返します。
  出力は同じジョブフォルダの 2 本です: output.mp4（確認用の H.264。
  get_job_video_path）と matte.mkv（合成用の劣化しない灰色マット。
  get_job_matte_path・save_job_video(which="matte")）。
  出口: 完了したジョブに export_alpha_rgba を呼ぶと、透過つき動画 rgba.mov
  （ProRes 4444）と確認用の alpha_preview.mp4（市松模様の背景）を、
  export_alpha_chroma(color=...) を呼ぶと背景をその色で塗った
  chroma_<色>.mp4 を、同じジョブフォルダに作ります（GPU を使わない同期の
  処理。マットのしきい値と使い回しの規則は各ツールの説明）。コピーは
  save_job_video(which="rgba" / "alpha_preview"、または which="chroma" と
  color) です。

■ AviUtl2 のタイムライン連携は対象外
  このツール群はバックエンドの生成・ジョブ管理・バッチ計画のみを扱います。
  AviUtl2 側のタイムラインへの配置や編集操作は行いません。
"""


class _StrictFastMCP(FastMCP):
    """FastMCP that refuses an argument name the tool does not publish; the SDK
    would drop it without a word (``Docs/MCP_SERVER_DESIGN.md`` §2 D54)."""

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        tool = next((tool for tool in await self.list_tools() if tool.name == name), None)
        published = tool.inputSchema.get("properties") if tool is not None else None
        # A tool without arguments is not checked: some clients are reported to
        # send a placeholder argument to it.
        if published:
            unknown = [key for key in arguments if key not in published]
            if unknown:
                raise ToolError(
                    f"UNKNOWN_ARGUMENT: {name} に無い引数が指定されました: {', '.join(unknown)}"
                    "（ツールは実行していません）。引数の名前を直すか、外してください"
                )
        return await super().call_tool(name, arguments)


def build_server() -> FastMCP:
    """Construct the FastMCP server with every tool registered."""
    mcp = _StrictFastMCP(SERVER_NAME, instructions=INSTRUCTIONS)
    register_all(mcp)
    return mcp


def main() -> None:
    # stream=sys.stderr is load-bearing: the default StreamHandler target is
    # stderr already, but this is spelled out explicitly so nobody "fixes" it
    # to stdout later and silently kills the JSON-RPC stream.
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    build_server().run()  # stdio transport (FastMCP default)


if __name__ == "__main__":
    main()
