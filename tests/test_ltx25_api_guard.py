"""機能スコープのAPI層ガード(§3-98 Phase 5・ゲートG7-1/G7-4)。

アダプタ側の判断そのものは tests/test_ltx25_adapter.py が固定している。
ここで確かめるのは**その判断がHTTPの入口に本当に挿さっているか**であり、
見るべきことは4つに絞れる:

1. **挿入点の全網羅**。対応表の422系フィールド一つひとつについて、LTX 2.5が
   アクティブなら422/FEATURE_UNSUPPORTED、既定値なら通り、LTX 2.3がアクティブ
   なら**どれも**FEATURE_UNSUPPORTEDにならない。「2.5で落ちる」だけを見ても
   ガードが正しいことにはならない——2.3で落ちないことと対で初めて意味を持つ;
2. **chain系のフィールド単位の422**(§3-102で一括422から変わった)。Chained・
   Retake・End source・V2V・A2Vはすべて POST /generate/chain という一つの入口
   から来るが、**素のChainedは2.5でも走る**ので拒否は一つでは足りない。表の各行が
   422になり、素のChainedは202から completed まで行くこと、の両方を見る;
3. **GET /modelsの互換性**。応答の形として増えたのは ``unsupported_features``
   というキー1つだけで、2.3運用の既存クライアントから見た応答は1バイトも
   変わっていない(中身の機能名は、エンジンができることが増えれば減る——
   §3-102で ``chain`` が外れた);
4. **逆向きの拒否**(§3-114で新設)。ここまでの3点はすべて「2.5が断り、2.3が
   通す」形だったが、``keep_resident_embeddings`` は LTX 2.5 にしか無い部品の
   つまみなので、断るのは**2.3の側**である。1と同じ3点(422・ジョブ非生成・
   404より先)を、系統を入れ替えて見る。

ガードは**ジョブを作る前**に効く。効いていなければ、拒否したはずのリクエスト
がジョブ台帳に残り、同時1ジョブの枠を食い、次の正当なリクエストが409になる——
だから「422が返る」だけでなく「ジョブが増えていない」ところまで見る。

GPUも重みも要らない(両系統ともmockバックエンド)。
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import wave

import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image

import chain_math
import main
from api.models import GenerateChainRequest, GenerateRequest
from services import video_io
from services.engines.ltx import adapter as ltx23
from services.engines.ltx25 import adapter as ltx25

#: 422系フィールドの入力表は**アダプタのテストが正本**(rootdir挿入により
#: tests/ は sys.path 上にあるので、モジュール名で直接引ける)。ここで書き直す
#: と、対応表が育ったときにどちらか片方だけが更新される。単発の
#: ``GenerateRequest`` 用とchain用の2枚あり、扱う機能が違う。
from test_ltx25_adapter import (  # noqa: E402
    CHAIN_ACCEPTED_END_SOURCE,
    CHAIN_ACCEPTED_KEEP_RESIDENT,
    CHAIN_ACCEPTED_KEEP_RESIDENT_EMBEDDINGS,
    CHAIN_ACCEPTED_LORAS,
    CHAIN_ACCEPTED_NAG,
    CHAIN_ACCEPTED_RETAKE,
    CHAIN_ACCEPTED_SAGE,
    CHAIN_ACCEPTED_SOURCES,
    CHAIN_OVERRIDES,
    REQUEST_ACCEPTED_ALPHA_GEN,
    REQUEST_ACCEPTED_INPAINT,
    REQUEST_ACCEPTED_KEEP_RESIDENT,
    REQUEST_ACCEPTED_KEEP_RESIDENT_EMBEDDINGS,
    REQUEST_ACCEPTED_LORAS,
    REQUEST_ACCEPTED_NAG,
    REQUEST_ACCEPTED_OUTPAINT,
    REQUEST_ACCEPTED_SAGE,
    REQUEST_OVERRIDES,
)

#: 最小のリクエスト。320x320/9フレームなのは、mockでも本当に生成が走るテスト
#: が混ざっているため小さくしたい一方、outpaintの残し領域は各辺256px以上と
#: スキーマが要求するから(それ未満だとガードに届く前に422 VALIDATION_ERROR
#: になり、何を確かめているのか判らないテストになる)。
BASE_REQUEST: dict = {
    "prompt": "a quiet harbour at first light",
    "width": 320,
    "height": 320,
    "num_frames": 9,
}


def _make_args(config_path: str) -> argparse.Namespace:
    """conftestの同名ヘルパと同じ引数束(そちらは非公開名なので写した)。"""
    return argparse.Namespace(
        listen=False, port=None, api_key=None, allow_all_cors=False,
        config=config_path, te_offload=None, dit_cpu_load=None,
    )


def _activate(client, base_model: str) -> None:
    r = client.post("/api/v1/pipeline/load", json={"base_model": base_model})
    assert r.status_code == 200, r.text
    assert client.app_context.pipeline_manager.active_base_model == base_model


def _job_count(client) -> int:
    return len(client.get("/api/v1/jobs").json())


def _chain_body(**overrides) -> dict:
    body = {
        "prompt": "a quiet harbour at first light",
        "width": 320,
        "height": 320,
        "frame_rate": 24.0,
        "overlap_frames": 2,
        "clips": [{"num_frames": 25}, {"num_frames": 25}],
    }
    body.update(overrides)
    return body


# --------------------------------------------------------------------------- #
# 1) POST /generate — 対応表の422系フィールド全件
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("field", sorted(REQUEST_OVERRIDES))
def test_ltx25_refuses_every_field_in_the_reject_table(two_family_client, field):
    _activate(two_family_client, "LTX25")
    before = _job_count(two_family_client)

    r = two_family_client.post(
        "/api/v1/generate", json={**BASE_REQUEST, **REQUEST_OVERRIDES[field]}
    )

    assert r.status_code == 422, r.text
    error = r.json()["error"]
    assert error["code"] == "FEATURE_UNSUPPORTED"
    # メッセージは次の一手を言う(どの機能が・どうすれば使えるのか)。
    # MiniMax H3 専用の機能(vram16_mode)だけは LTX 2.3 へ誘導しない。
    if field in ltx23.H3_ONLY_REFUSALS:
        assert error["detail"] == ltx23.H3_ONLY_REFUSALS[field]
    else:
        assert "LTX 2.3" in error["detail"]
    # ジョブは作られていない。作られていたら同時1ジョブの枠を無駄に食う。
    assert _job_count(two_family_client) == before


@pytest.mark.parametrize(
    "field", sorted(set(REQUEST_OVERRIDES) - set(ltx23.H3_ONLY_REFUSALS))
)
def test_ltx23_accepts_every_field_the_2_5_engine_refuses(two_family_client, field):
    """対の検証。ガードが系統を見ずに効いていたら、ここが落ちる。

    MiniMax H3 専用の機能(``H3_ONLY_REFUSALS``)は両方の LTX が断るので対象外。

    ステータスコードそのものは問わない——``loras`` や ``reference_video_id`` は
    存在しない素材を指しているので404が正しい。見るのは「機能が無いから拒否
    された」という**別の理由**で落ちていないことである。
    """
    _activate(two_family_client, "LTX23")

    r = two_family_client.post(
        "/api/v1/generate", json={**BASE_REQUEST, **REQUEST_OVERRIDES[field]}
    )

    if r.status_code >= 400:
        assert r.json().get("error", {}).get("code") != "FEATURE_UNSUPPORTED", r.text


@pytest.mark.parametrize(
    "field,value",
    [("vae_mode", "prune_vaed")],
)
def test_ltx23_really_runs_the_jobs_2_5_refuses(two_family_client, field, value):
    """前のテストは「FEATURE_UNSUPPORTEDでない」しか言っていない。素材を必要と
    しない件については、2.3で本当に202まで通ることを見ておく。

    ``keep_resident`` は高速化第2弾でこの一覧を**外れた**。2.5でも受理される
    ようになったので、「2.5が拒否する仕事」という前提そのものが成り立たない
    ——2.3側の受理は下の肯定テストが2系統まとめて見る。``attention_backend``
    は高速化第3弾で同じ理由で外れ、残るのは ``vae_mode`` 1件だけになった
    (PrunaVAEDは2.5に該当する経路が無く、据え置きである)。"""
    _activate(two_family_client, "LTX23")
    r = two_family_client.post("/api/v1/generate", json={**BASE_REQUEST, field: value})
    assert r.status_code == 202, r.text


def test_a_plain_request_passes_the_guard_on_ltx25(two_family_client):
    """既定値のフィールドは「利用者が選んだこと」ではない。フロントエンドは
    毎回スキーマ全体を送るので、既定値で422にしたら素のT2Vが一度も通らない。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post("/api/v1/generate", json=BASE_REQUEST)
    assert r.status_code == 202, r.text


def test_crop_output_is_not_refused_on_ltx25(two_family_client):
    """crop_outputは仕上げのffmpegセンタークロップで、エンジンに依存しない。
    黙って消さない・拒否しない、が対応表の裁定である。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate",
        json={**BASE_REQUEST, "crop_output": {"width": 192, "height": 192}},
    )
    assert r.status_code == 202, r.text


def test_ignored_fields_do_not_fail_a_job_on_ltx25(two_family_client):
    """無視+ログ側は**通す**。素のT2Vでも負のプロンプト系の項目は一式送られて
    くるので、ここで拒否したら通常の生成が一度も通らない。

    block_swap_prefetch と fused_gguf_dequant_kernel は高速化第1弾で
    「無視+ログ」から**honoured（実際に効く）**へ移った。ただし本文で明示的に
    False を送る形は変えていない。どちらの分類でも202で受理されること自体は
    変わらず、この一本は「受理される」という利用者から見た約束を守る番人で
    あって、内部の分類を写した鏡ではないからである。"""
    _activate(two_family_client, "LTX25")
    body = {
        **BASE_REQUEST,
        "negative_prompt": "blurry, low quality",
        "block_swap_prefetch": False,
        "fused_gguf_dequant_kernel": False,
        "neg_method": "vsf",
        "vsf_scale": 2.0,
    }
    r = two_family_client.post("/api/v1/generate", json=body)
    assert r.status_code == 202, r.text


def test_the_acceleration_echoes_reach_metadata_json_on_ltx25(two_family_client):
    """高速化第1弾の配線を、mockで端から端まで1本通す。

    2.5のアダプタは done イベントの
    ``block_swap_prefetch_used`` / ``fused_gguf_dequant_kernel_used`` を
    そのまま中継し、pipeline_manager が metadata.json へ書く。mockバックエンド
    はGPUを持たず何もエコーしないので、正しい答えは**null**である——「実際に
    何が起きたか」を報告する欄に、誰も報告していないのに "off" と書いたら、
    それはmockが実機のふりをしたことになる。実機での "on"/"on->off" は
    ゲートG5で確かめる。

    欄そのものが metadata.json に存在することを見るのがこの一本の値打ちで、
    キーごと消えていれば実機で開通しても利用者には何も見えない。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post("/api/v1/generate", json=BASE_REQUEST)
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    assert two_family_client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "completed"

    ctx = two_family_client.app_context
    meta = json.loads(
        (ctx.config.output_dir / job_id / "metadata.json").read_text(encoding="utf-8")
    )
    assert meta["backend"] == ltx25.MOCK_BACKEND_25
    assert "block_swap_prefetch_used" in meta and "fused_gguf_dequant_kernel_used" in meta
    assert meta["block_swap_prefetch_used"] is None
    assert meta["fused_gguf_dequant_kernel_used"] is None
    # 高速化第2弾の3本目。理由も答えも第1弾の2本と同じで、mockは何も報告しない
    # のだから null が正しい。実機での "on"/"off" はゲートG5で確かめる。
    assert "keep_resident_used" in meta
    assert meta["keep_resident_used"] is None
    # 台帳 §3-131。``vae_mode_used`` は欄そのものは常に存在する（2.3の
    # PrunaVAED欄と共有）が、mockは何も報告しないのでnull。``ltx25`` は
    # 加算専用キーで、mockはoutcome.ltx25を作らない（実機のみ）ので、
    # metadata.jsonにキーごと現れない——「mockは実機のふりをしない」の
    # もう一つの現れ。
    assert "vae_mode_used" in meta and meta["vae_mode_used"] is None
    assert "ltx25" not in meta


def test_ltx25_single_generate_ltx25_dict_reaches_metadata_json(two_family_client):
    """台帳 §3-131。前のテストが確かめたのは「mockは ``ltx25`` を報告しない」
    という**mock固有**の事実で、それ自体は実配線の証拠にならない。この一本は
    ``pm.runner.generate`` の返り値へ ``outcome.ltx25`` を後乗せして、実機の
    ``services/engines/ltx25/adapter.py``(``ltx25=event.get("ltx25")``)と
    ``services/pipeline_manager.py``(``if outcome.ltx25 is not None:
    metadata["ltx25"] = outcome.ltx25``)の配線だけを、mockのままGPUなしで
    端から端まで1本通す。

    ラップは**_activate の後**でなければならない: ``base_model`` の切り替えは
    ``pm.runner`` を新しいランナー**インスタンス**へ差し替えるので(§3-97
    P3b)、先にラップすると _activate がそれごと握り潰す。同じ流儀が
    tests/test_runtime_state.py:340 の ``pm.runner.load = _raise`` シャドウに
    ある。"""
    _activate(two_family_client, "LTX25")
    pm = two_family_client.app_context.pipeline_manager
    orig = pm.runner.generate

    def wrapped(*a, **k):
        outcome = orig(*a, **k)
        outcome.ltx25 = {"tiling": None, "phases": {"decode": {"seconds": 1.0}}}
        return outcome

    pm.runner.generate = wrapped  # type: ignore[method-assign]

    r = two_family_client.post("/api/v1/generate", json=BASE_REQUEST)
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    assert two_family_client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "completed"

    ctx = two_family_client.app_context
    meta = json.loads(
        (ctx.config.output_dir / job_id / "metadata.json").read_text(encoding="utf-8")
    )
    assert meta["ltx25"] == {"tiling": None, "phases": {"decode": {"seconds": 1.0}}}


def test_ltx25_chain_ltx25_dict_reaches_metadata_json(two_family_client):
    """chain版の対。正本経路は ``GenerationOutcome.ltx25`` ではなく
    ``chain_metadata["ltx25"]``(``chain_metadata`` はmock上ただのdict)なので、
    そちらへ後乗せする——実機の中継(``chain=meta`` -> worker done event ->
    ``chain_metadata=event.get("chain")``)と同じ形。ラップが _activate の後で
    なければならない理由は単発の一本と同じ。"""
    _activate(two_family_client, "LTX25")
    pm = two_family_client.app_context.pipeline_manager
    orig = pm.runner.generate_chain

    def wrapped(*a, **k):
        outcome = orig(*a, **k)
        outcome.chain_metadata["ltx25"] = {"tiling": None, "phases": {"decode": {"seconds": 1.0}}}
        return outcome

    pm.runner.generate_chain = wrapped  # type: ignore[method-assign]

    r = two_family_client.post("/api/v1/generate/chain", json=_chain_body())
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    assert two_family_client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "completed"

    ctx = two_family_client.app_context
    meta = json.loads(
        (ctx.config.output_dir / job_id / "metadata.json").read_text(encoding="utf-8")
    )
    assert meta["ltx25"] == {"tiling": None, "phases": {"decode": {"seconds": 1.0}}}


def test_the_guard_runs_before_the_upload_and_lora_lookups(two_family_client):
    """機能の可否はサーバの性質で、リクエストの中身の話ではない。存在しない
    素材を指した2.5のリクエストに「その画像は無い」と答えたら、利用者は
    直せないものを直しに行く。

    題材のフィールドは**vae_mode**である。第3段でLoRAと参照動画が通るように
    なったので、それらで見たらガードではなく404側が正しい答えになってしまう。
    NAG/VSF段まではここがNAGだったが、負プロンプトも通るようになったので、
    2.5にいま残る拒否フィールドへ題材を移した——スキーマの相方も要らない
    ので、本体は素のリクエストに1値を足しただけになる。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate",
        json={
            **BASE_REQUEST,
            "vae_mode": "prune_vaed",
            "conditioning_images": [{"image_id": "does-not-exist"}],
        },
    )
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "FEATURE_UNSUPPORTED"


@pytest.mark.parametrize("case", sorted(REQUEST_ACCEPTED_NAG))
def test_ltx25_no_longer_refuses_the_negative_prompt(two_family_client, case):
    """NAG/VSF段の逆転を、HTTPの入口で7フィールド一件ずつ見る。

    ここまでの逆転(LoRA・参照動画など)と違い、素材のidが絡まないので202が
    そのまま期待値になる——負プロンプトはアップロードでもアダプタでもなく、
    リクエスト本体の値だけで完結している。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate", json={**BASE_REQUEST, **REQUEST_ACCEPTED_NAG[case]}
    )
    assert r.status_code == 202, f"{case}: {r.text}"


@pytest.mark.parametrize("case", sorted(CHAIN_ACCEPTED_NAG))
def test_ltx25_no_longer_refuses_the_chain_negative_prompt(two_family_client, case):
    """chain側の対。1本のnegative_promptが全クリップ・全ステージに効くという
    スキーマなので、本体の形はSingleと同じである。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate/chain", json=_chain_body(**CHAIN_ACCEPTED_NAG[case])
    )
    assert r.status_code == 202, f"{case}: {r.text}"


@pytest.mark.parametrize("case", sorted(REQUEST_ACCEPTED_LORAS))
def test_ltx25_no_longer_refuses_style_and_reference(two_family_client, case):
    """第3段の逆転(表駆動)。素材のidとアダプタ名は実在しないので404で構わない
    ——見るのは「機能が無いから拒否された」で落ちていないことだけである。
    第2段まではこの2件がまさにFEATURE_UNSUPPORTEDだった。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate", json={**BASE_REQUEST, **REQUEST_ACCEPTED_LORAS[case]}
    )
    if r.status_code >= 400:
        assert r.json().get("error", {}).get("code") != "FEATURE_UNSUPPORTED", r.text


@pytest.mark.parametrize("case", sorted(REQUEST_ACCEPTED_KEEP_RESIDENT))
def test_ltx25_no_longer_refuses_keep_resident(two_family_client, case):
    """高速化第2弾の逆転。ここは404で妥協しない——**202まで**を見る。

    このフィールドは素材を一つも要らないので、通るなら最後まで通るはずで
    あり、途中で止まる理由があるとしたらそれはガードだけである。そして
    直前まで、まさにここが422だった:2.5を選んだまま設定パネルで常駐を
    ONにすると、以後の**すべての**ジョブが422になる——利用者から見れば
    「LTX 2.5が壊れた」としか見えない罠で、それが消えたことをこの一本が
    見張る。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate", json={**BASE_REQUEST, **REQUEST_ACCEPTED_KEEP_RESIDENT[case]}
    )
    assert r.status_code == 202, r.text


@pytest.mark.parametrize("case", sorted(REQUEST_ACCEPTED_KEEP_RESIDENT_EMBEDDINGS))
def test_ltx25_accepts_keep_resident_embeddings(two_family_client, case):
    """§3-114。**逆向きのフィールドの、受理される側**である。素材を一つも
    要らないので、ここも404で妥協せず**202まで**見る——2.5で途中で止まる理由が
    あるとしたら、それはガードだけである。

    対になる「2.3では422」は下の§4節が見る。両方あって初めて「向きが逆」を
    確かめたことになる。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate",
        json={**BASE_REQUEST, **REQUEST_ACCEPTED_KEEP_RESIDENT_EMBEDDINGS[case]},
    )
    assert r.status_code == 202, r.text


@pytest.mark.parametrize("case", sorted(REQUEST_ACCEPTED_SAGE))
def test_ltx25_no_longer_refuses_sage_attention(two_family_client, case):
    """高速化第3弾の逆転。``keep_resident`` と同じくここも404で妥協せず
    **202まで**見る——sageは素材を一つも要らないので、途中で止まる理由がある
    としたらそれはガードだけである。

    そして罠も同じ形だった:2.5を選んだまま設定パネルで注意機構をsageにすると、
    以後の**すべての**ジョブが422になる。設定は残るので、利用者が設定パネルを
    開き直すまで直らない——「LTX 2.5が壊れた」としか見えない。これが消えたこと
    をこの一本が見張る。

    mockバックエンドなのでsageのカーネルそのものは走らない(GPUも重みも無い)。
    ここで見るのは**入口の裁定**だけで、本当にカーネルが効くことは実機ゲート
    (G5)の担当である。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate", json={**BASE_REQUEST, **REQUEST_ACCEPTED_SAGE[case]}
    )
    assert r.status_code == 202, r.text


@pytest.mark.parametrize("case", sorted(REQUEST_ACCEPTED_OUTPAINT))
def test_ltx25_no_longer_refuses_outpaint(two_family_client, case):
    """画角拡張(Outpainting)の逆転。**最後まで残っていたモード**がここで外れる。

    このフィクスチャには素材もアダプタも登録が無いので404で構わない——ここで
    見るのは「機能が無いから拒否された」で落ちていないことだけである。素材を
    揃えた202→completedは、下の専用フィクスチャの担当である。

    直前まで、この本文はFEATURE_UNSUPPORTEDだった。しかも``outpaint``の行は
    表の中でLoRAの2行より**前**に居たので、道連れ(参照動画+IC-LoRA)に
    メッセージを奪われないよう順序まで面倒を見ていた。行ごと外れたいま、同じ
    本文はその2つの規則の下も通り抜けなければならない。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate", json={**BASE_REQUEST, **REQUEST_ACCEPTED_OUTPAINT[case]}
    )
    if r.status_code >= 400:
        assert r.json().get("error", {}).get("code") != "FEATURE_UNSUPPORTED", r.text


@pytest.mark.parametrize("case", sorted(REQUEST_ACCEPTED_INPAINT))
def test_ltx25_no_longer_refuses_inpaint(two_family_client, case):
    """Inpaintingの逆転(台帳 §3-150)。**入って出た唯一の名前**がここで外れる。

    このフィクスチャには素材もマスクもアダプタも登録が無いので404で構わない
    ——ここで見るのは「機能が無いから拒否された」で落ちていないことだけである。

    直前まで、この本文はFEATURE_UNSUPPORTEDだった。しかも``inpaint``の行は表の
    中でLoRAの2行より**後ろ**に居たので、道連れ(参照動画+IC-LoRA)の規則を先に
    通り抜けていた。行ごと外れたいま、同じ本文はその2つの規則の下も、
    ``two_stage_hq``/``prune_vaed``の2行の下も通り抜けなければならない。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate", json={**BASE_REQUEST, **REQUEST_ACCEPTED_INPAINT[case]}
    )
    if r.status_code >= 400:
        assert r.json().get("error", {}).get("code") != "FEATURE_UNSUPPORTED", r.text


@pytest.mark.parametrize("case", sorted(REQUEST_ACCEPTED_ALPHA_GEN))
def test_generate_refuses_the_internal_alpha_gen_block_on_ltx25(two_family_client, case):
    """LTX AlphaGen 第 1 弾。``alpha_gen`` は ``POST /generate/alpha`` だけが
    組み立てる内部ブロックなので、``/generate`` に付いてきたら 2.5 でも
    422 ``ALPHA_GEN_INVALID`` で断る（素材を測ったのはそのエンドポイントで、
    外から渡された寸法は信用しない）。

    このフィクスチャには参照動画もアダプタも登録が無いが、404 ではなく
    この 422 になる——検査の位置が ``reject_unsupported`` の直後、素材と
    LoRA の照会より前だからである。ジョブも作られない。"""
    _activate(two_family_client, "LTX25")
    before = _job_count(two_family_client)
    r = two_family_client.post(
        "/api/v1/generate", json={**BASE_REQUEST, **REQUEST_ACCEPTED_ALPHA_GEN[case]}
    )
    assert r.status_code == 422, r.text
    error = r.json()["error"]
    assert error["code"] == "ALPHA_GEN_INVALID"
    assert error["detail"] == "alpha_gen is set by POST /generate/alpha only"
    assert _job_count(two_family_client) == before


def test_the_reject_table_and_this_suite_cover_the_same_fields():
    """パラメトライズはその入力表と同じ精度しか持たない。表が育ったら、
    ここが落ちてこのファイルの更新を強制する。"""
    assert set(REQUEST_OVERRIDES) == {f for f, _feat, _p in ltx25.REJECT_TABLE}
    assert set(REQUEST_OVERRIDES) <= set(GenerateRequest.model_fields)


# --------------------------------------------------------------------------- #
# 2) POST /generate/chain — chain系のフィールド単位の422と、素のChainedの完走
# --------------------------------------------------------------------------- #


#: ``CHAIN_OVERRIDES`` は機能名を鍵にする(``clips`` を読む行が 2 つある:
#: ``references`` と ``source_audio``)。
@pytest.mark.parametrize("feature", sorted(CHAIN_OVERRIDES))
def test_ltx25_refuses_every_field_in_the_chain_reject_table(two_family_client, feature):
    """chain系の拒否は**フィールド単位**である(§3-102)。V2V・A2V・Retake・
    End source・LoRA・参照動画・NAG・加速系はどれもこの一つの入口から来るので、
    表の各行がHTTPの入口で本当に効いていることを一件ずつ見る。

    素材のidは実在しない——ガードがそれらの解決より前に効くことも同時に見える
    (先に404を返していたら、素材を指す4件は404で落ちる)。"""
    _activate(two_family_client, "LTX25")
    before = _job_count(two_family_client)

    body = _chain_body(**CHAIN_OVERRIDES[feature])
    r = two_family_client.post("/api/v1/generate/chain", json=body)

    assert r.status_code == 422, f"{feature}: {r.text}"
    error = r.json()["error"]
    assert error["code"] == "FEATURE_UNSUPPORTED"
    assert f"'{feature}'" in error["message"]
    # H3 専用かどうかは機能名で判定する(連結用の文の表)。
    if feature in ltx23.H3_ONLY_CHAIN_REFUSALS:
        assert error["detail"] == ltx23.H3_ONLY_CHAIN_REFUSALS[feature]
    else:
        assert "LTX 2.3" in error["detail"]
    assert _job_count(two_family_client) == before



@pytest.mark.parametrize(
    "feature",
    sorted(feature for feature in CHAIN_OVERRIDES if feature not in ltx23.H3_ONLY_CHAIN_REFUSALS),
)
def test_ltx23_accepts_every_chain_field_the_2_5_engine_refuses(two_family_client, feature):
    """対の検証。ガードが系統を見ずに効いていたら、ここが落ちる。
    MiniMax H3 専用の機能(``H3_ONLY_REFUSALS``)は両方の LTX が断るので対象外。

    ステータスコードそのものは問わない——素材のidは実在しないので404が正しい。
    見るのは「機能が無いから拒否された」という**別の理由**で落ちていないこと。"""
    _activate(two_family_client, "LTX23")

    body = _chain_body(**CHAIN_OVERRIDES[feature])
    r = two_family_client.post("/api/v1/generate/chain", json=body)

    if r.status_code >= 400:
        assert r.json().get("error", {}).get("code") != "FEATURE_UNSUPPORTED", r.text


def test_the_chain_reject_table_and_this_suite_cover_the_same_fields():
    """パラメトライズはその入力表と同じ精度しか持たない。表が育ったら、
    ここが落ちてこのファイルの更新を強制する。"""
    assert set(CHAIN_OVERRIDES) == {feat for _f, feat, _p in ltx25.CHAIN_REJECT_TABLE}
    assert {f for f, _feat, _p in ltx25.CHAIN_REJECT_TABLE} <= set(GenerateChainRequest.model_fields)


def test_ltx25_runs_a_plain_chained_job(two_family_client):
    """§3-102の見出し。素のChainedは2.5でも202で受理され、mockバックエンドで
    最後まで走り切る(mockは2系統で共有なので、422を外せば完走する)。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post("/api/v1/generate/chain", json=_chain_body())
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]

    job = two_family_client.get(f"/api/v1/jobs/{job_id}").json()
    assert job["status"] == "completed", job

    ctx = two_family_client.app_context
    out = ctx.config.output_dir / job_id / "output.mp4"
    assert out.exists() and out.stat().st_size > 0
    meta = json.loads((ctx.config.output_dir / job_id / "metadata.json").read_text("utf-8"))
    assert meta["kind"] == "chain"
    # metadata.json が「どちらのエンジンのmockが走ったか」を名乗る。GPUの無い
    # 環境で2.3↔2.5の往復を確かめられるのは、この一行があるからである。
    assert meta["backend"] == ltx25.MOCK_BACKEND_25


def test_a_plain_chain_survives_the_optional_knobs_on_ltx25(two_family_client):
    """動作フィールド側の対。crop_output・chunked_upsample・stage2_window・
    クリップ毎プロンプトは黙って消さない・拒否しない、が対応表の裁定である。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate/chain",
        json=_chain_body(
            crop_output={"width": 256, "height": 192},
            chunked_upsample=True,
            stage2_window="high_resolution",
            clips=[{"num_frames": 25, "prompt": "夕暮れ"}, {"num_frames": 25}],
        ),
    )
    assert r.status_code == 202, r.text
    job = two_family_client.get(f"/api/v1/jobs/{r.json()['job_id']}").json()
    assert job["status"] == "completed", job


def test_the_ignored_chain_fields_do_not_fail_a_job_on_ltx25(two_family_client):
    """無視+ログ側は**通す**。素のChainedでも負のプロンプト系の項目は一式
    送られてくるので、ここで拒否したら連結生成が一度も通らない。

    単発側の双子と同じく、block_swap_prefetch と fused_gguf_dequant_kernel は
    高速化第1弾でhonouredへ移った。202で受理されるという約束は分類が変わっても
    同じで、それを見張るのがこの一本である。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate/chain",
        json=_chain_body(
            negative_prompt="blurry, low quality",
            block_swap_prefetch=False,
            fused_gguf_dequant_kernel=False,
            neg_method="vsf",
            vsf_scale=2.0,
        ),
    )
    assert r.status_code == 202, r.text


def test_the_chain_guard_runs_before_the_upload_lookups(two_family_client):
    """機能の可否はサーバの性質で、リクエストの中身の話ではない。存在しない
    素材を指した2.5の連結生成に「その画像は無い」と答えたら、利用者は直せない
    ものを直しに行く。ガードは ``upload_store.path_for`` や LoRA の解決に伴う
    404より**先**に居る。

    題材のフィールドは**vae_mode**である——第2段でV2V・A2Vが、第3段でLoRAと
    参照動画が、NAG/VSF段で負プロンプトが通るようになったので、2.5にいま残る
    拒否フィールドで見なければ、この順序は確かめられない。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate/chain",
        json=_chain_body(
            clips=[
                {"num_frames": 25, "conditioning_images": [{"image_id": "does-not-exist"}]},
                {"num_frames": 25},
            ],
            vae_mode="prune_vaed",
        ),
    )
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "FEATURE_UNSUPPORTED"


@pytest.mark.parametrize("case", sorted(CHAIN_ACCEPTED_LORAS))
def test_ltx25_no_longer_refuses_chain_style_and_reference(two_family_client, case):
    """chain側の逆転(表駆動)。素材のidは実在しないので404で構わない——見るのは
    「機能が無いから拒否された」で落ちていないことだけである。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate/chain", json=_chain_body(**CHAIN_ACCEPTED_LORAS[case])
    )
    if r.status_code >= 400:
        assert r.json().get("error", {}).get("code") != "FEATURE_UNSUPPORTED", r.text


@pytest.mark.parametrize("case", sorted(CHAIN_ACCEPTED_KEEP_RESIDENT))
def test_ltx25_no_longer_refuses_chain_keep_resident(two_family_client, case):
    """単発側の双子(高速化第2弾)。連結生成にも素材は要らないので、ここも
    **202まで**見る。設定パネルの常駐がONのままだと連結生成も一つ残らず422に
    なっていた——タブが違うだけで罠は同じものだった。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate/chain", json=_chain_body(**CHAIN_ACCEPTED_KEEP_RESIDENT[case])
    )
    assert r.status_code == 202, r.text


@pytest.mark.parametrize("case", sorted(CHAIN_ACCEPTED_KEEP_RESIDENT_EMBEDDINGS))
def test_ltx25_accepts_chain_keep_resident_embeddings(two_family_client, case):
    """単発側の双子(§3-114)。連結生成にも素材は要らないので、ここも**202まで**
    見る。対になる「2.3の連結生成では422」は下の§4節が見る。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate/chain",
        json=_chain_body(**CHAIN_ACCEPTED_KEEP_RESIDENT_EMBEDDINGS[case]),
    )
    assert r.status_code == 202, r.text


@pytest.mark.parametrize("case", sorted(CHAIN_ACCEPTED_SAGE))
def test_ltx25_no_longer_refuses_chain_sage_attention(two_family_client, case):
    """単発側の双子(高速化第3弾)。設定パネルの注意機構がsageのままだと連結生成
    も一つ残らず422になっていた——タブが違うだけで罠は同じものだった。ここも
    **202まで**見る。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate/chain", json=_chain_body(**CHAIN_ACCEPTED_SAGE[case])
    )
    assert r.status_code == 202, r.text


# --------------------------------------------------------------------------- #
# 2b) V2V・A2V・長尺A2Vがmockで往復すること(§3-102 第2段)
#
# 422が外れただけでは「使える」とは言えない。素材のアップロードから
# metadata.json まで、素のChainedと同じ道を最後まで通ることを見る。mockの
# バックエンドクラスは2系統で共有なので(設計裁定)、通れば2.5でも同じ形の
# 出力とメタデータが出る——GPUの無い環境で確かめられるのはここまでで、
# 実際の映像・音声の一致は実機ゲート(G5)の担当である。
# --------------------------------------------------------------------------- #


def _make_source_mp4(path, n_frames, fps, size=(96, 64)):
    frames = [Image.new("RGB", size, (i * 4 % 256, 90, 160)) for i in range(n_frames)]
    video_io.encode_frames_to_mp4(frames, path, frame_rate=fps)
    return path


def _make_wav(path, *, seconds, sr=16000, channels=1):
    n = int(round(seconds * sr))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(struct.pack("<%dh" % (n * channels), *[1000 if (i // 40) % 2 == 0 else -1000 for i in range(n * channels)]))
    return path


def _upload_video(client, path) -> str:
    r = client.post(
        "/api/v1/upload/video", files={"file": ("src.mp4", path.read_bytes(), "video/mp4")}
    )
    assert r.status_code == 200, r.text
    return r.json()["video_id"]


def _upload_image(client, png: bytes) -> str:
    r = client.post("/api/v1/upload/image", files={"file": ("end.png", png, "image/png")})
    assert r.status_code == 200, r.text
    return r.json()["image_id"]


def _upload_audio(client, path) -> str:
    r = client.post(
        "/api/v1/upload/audio", files={"file": ("voice.wav", path.read_bytes(), "audio/wav")}
    )
    assert r.status_code == 200, r.text
    return r.json()["audio_id"]


def _run_to_completion(client, body: dict) -> str:
    r = client.post("/api/v1/generate/chain", json=body)
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    job = client.get(f"/api/v1/jobs/{job_id}").json()
    assert job["status"] == "completed", job
    return job_id


def _metadata(client, job_id: str) -> dict:
    job_dir = client.app_context.config.output_dir / job_id
    return json.loads((job_dir / "metadata.json").read_text(encoding="utf-8"))


def test_ltx25_runs_a_v2v_chain_and_joins_it(two_family_client, tmp_path):
    """V2V往復の全長。アップロード→202→completed→メタの ``v2v`` ブロック→
    **Join 200**まで。Joinはこの機能の出口そのもの(元動画と続きを繋いで
    1本にする)なので、ここまで見て初めて「2.5でV2Vが使える」と言える。"""
    _activate(two_family_client, "LTX25")
    src = _make_source_mp4(tmp_path / "v2v_src.mp4", n_frames=50, fps=24.0)
    vid = _upload_video(two_family_client, src)

    job_id = _run_to_completion(
        two_family_client,
        _chain_body(
            clips=[{"num_frames": 49}],
            source_video={"video_id": vid, "context_frames": 25},
        ),
    )

    job_dir = two_family_client.app_context.config.output_dir / job_id
    # アプリが要求fpsへ切り出した末尾mp4。エンジンは再エンコードしない約束なので、
    # これが無いままworkerが呼ばれていたらV2Vは成立していない。
    assert (job_dir / "_source_tail.mp4").exists()
    out = job_dir / "output.mp4"
    assert out.exists() and out.stat().st_size > 0

    layout = chain_math.compute_chain_layout([49], 24.0, kv=2, source_context_px=25)
    assert video_io.frame_count(out) == layout.new_frames_px  # 文脈分は切り落とし済み

    meta = _metadata(two_family_client, job_id)
    assert meta["backend"] == ltx25.MOCK_BACKEND_25
    v2v = meta["v2v"]
    assert v2v["source_video_id"] == vid
    assert v2v["context_frames"] == 25
    assert v2v["new_frames_px"] == layout.new_frames_px
    assert v2v["v2v_context_junction_px"] == layout.v2v_context_junction_px
    # Joinが要求するサイドカー(切り落とし前の全長波形)も揃っている。
    assert (job_dir / v2v["audio_handle_filename"]).exists()

    r = two_family_client.post(f"/api/v1/jobs/{job_id}/join", json={})
    assert r.status_code == 200, r.text
    assert r.json()["joined_path"] == f"outputs/{job_id}/joined.mp4"
    assert (job_dir / "joined.mp4").exists()


def test_ltx25_runs_a_retake_chain(two_family_client, tmp_path):
    """Retake往復の全長。アップロード→202→completed→アプリが切り出した窓→
    メタの ``retake`` ブロックまで。422が外れただけでは「使える」とは言えない
    ので、素材の切り出しから metadata.json まで、2.3と同じ道を最後まで通る
    ことを見る。

    見どころは**納品が窓まるごと**であること。V2Vが文脈分を切り落とすのと
    逆で、撮り直しは糊代(前後の凍結帯)を付けたまま返す——タイムラインは
    それを元の映像に重ねて置くので、繋ぎ目が窓の外縁に来る。だから
    ``frame_count == 73`` であり、V2Vのような音声サイドカーも出ない。"""
    _activate(two_family_client, "LTX25")
    src = _make_source_mp4(tmp_path / "retake_src.mp4", n_frames=90, fps=24.0)
    vid = _upload_video(two_family_client, src)

    job_id = _run_to_completion(
        two_family_client,
        _chain_body(
            clips=[{"num_frames": 73}],
            retake={"video_id": vid, "window_start_sec": 0.0},
        ),
    )

    job_dir = two_family_client.app_context.config.output_dir / job_id
    # アプリが切り出した窓。エンジンは切りも再サンプルもしない約束なので、
    # これが無いままworkerが呼ばれていたら撮り直しは成立していない。
    assert (job_dir / "_retake_window.mp4").exists()
    assert video_io.frame_count(job_dir / "_retake_window.mp4") == 73

    out = job_dir / "output.mp4"
    assert out.exists() and out.stat().st_size > 0
    assert video_io.frame_count(out) == 73          # 窓まるごと・無トリム
    assert not list(job_dir.glob("*_audio_handle.wav"))   # V2Vと違い出さない

    meta = _metadata(two_family_client, job_id)
    assert meta["backend"] == ltx25.MOCK_BACKEND_25
    rt = meta["retake"]
    # 幾何は chain_math が唯一の出所——アプリの検証もエンジンもここを読む。
    layout = chain_math.compute_chain_layout(
        [73], 24.0, kv=2, retake_glue_px=(25, 24)
    )
    assert rt["window_px"] == layout.to_dict()["retake"]["window_px"] == 73
    assert (rt["head_px"], rt["tail_px"]) == (25, 24)
    assert (rt["n_head_v"], rt["n_tail_v"]) == (
        layout.to_dict()["retake"]["n_head_v"],
        layout.to_dict()["retake"]["n_tail_v"],
    )
    assert rt["free_middle_px"] == [25, 49]
    # 実行時の側。
    assert rt["regenerate_audio"] is True
    assert rt["decoded_frames_px"] == 73
    assert rt["retake_video_id"] == vid
    # mockは凍結の証明を捏造しない(潜在を持たないので出しようがない)。
    assert "freeze_proof" not in rt


def test_ltx25_runs_an_end_source_chain(two_family_client, tmp_path):
    """End source往復の全長。アップロード→202→completed→アプリが切り出した
    素材→メタの ``end_source`` ブロックまで。422が外れただけでは「使える」とは
    言えないので、素材の切り出しから metadata.json まで、2.3と同じ道を最後まで
    通ることを見る。

    見どころは**切り出しが context_frames + 1 フレーム**であることと、
    **納品の長さがクリップの長さのまま**であることの2点である。前者は因果VAEの
    プライマ1枚ぶん(エンコード後に捨てられ、残りがタイムラインの格子へ乗る)、
    後者はこのモードの約束——帯は最後のクリップ自身の末尾であって、
    タイムラインへの追加ではない。"""
    _activate(two_family_client, "LTX25")
    src = _make_source_mp4(tmp_path / "es_src.mp4", n_frames=60, fps=24.0)
    vid = _upload_video(two_family_client, src)

    job_id = _run_to_completion(
        two_family_client,
        _chain_body(
            clips=[{"num_frames": 121}],
            end_source={"video_id": vid, "context_frames": 24},
        ),
    )

    job_dir = two_family_client.app_context.config.output_dir / job_id
    # アプリが要求fpsへ切り出した素材。エンジンは切りも再サンプルもしない
    # 約束なので、これが無いままworkerが呼ばれていたらEnd sourceは成立しない。
    cut = job_dir / "_end_source.mp4"
    assert cut.exists()
    assert video_io.frame_count(cut) == 25          # context_frames + 1 プライマ

    out = job_dir / "output.mp4"
    assert out.exists() and out.stat().st_size > 0
    assert video_io.frame_count(out) == 121         # クリップの長さのまま

    meta = _metadata(two_family_client, job_id)
    assert meta["backend"] == ltx25.MOCK_BACKEND_25
    es = meta["end_source"]
    # 幾何は chain_math が唯一の出所——アプリの検証もエンジンもここを読む。
    layout = chain_math.compute_chain_layout(
        [121], 24.0, kv=2, end_context_px=24
    )
    geo = layout.to_dict()["end_source"]
    assert es["mode"] == geo["mode"] == "in_window"      # 1クリップ
    assert es["n_end_v"] == geo["n_end_v"]
    assert es["n_end_a"] == geo["n_end_a"]
    assert es["generation_order"] == geo["generation_order"] == [0]
    # 実行時の側。
    assert es["kind"] == "video"
    # 保存領域からの相対(台帳 §3-164、services/recipe_paths.py)。
    assert es["cut_path"] == f"outputs/{job_id}/_end_source.mp4"
    assert es["strength"] == 1.0
    assert es["decoded_frames_px"] == 121
    # mockは凍結の証明を捏造しない(潜在を持たないので出しようがない)。
    assert "freeze_proof" not in es


def test_ltx25_runs_a_reverse_end_source_chain(two_family_client, tmp_path):
    """クリップが2本以上のときの幾何(``reverse``)。1クリップとの違いは
    **stage-1の生成順**そのもの——最後のクリップから先に作り、各クリップは
    次のクリップの先頭を自分の末尾として凍結する——なので、`generation_order`
    が降順であることと、納品の長さが「素のchainと同じ」ことの2点を見る。

    納品長は重要である: このモードは帯のためにセグメントを足さないので、
    2クリップ×121フレームの出力長は素の2クリップchainと1フレームも違わない。"""
    _activate(two_family_client, "LTX25")
    src = _make_source_mp4(tmp_path / "es_rev_src.mp4", n_frames=60, fps=24.0)
    vid = _upload_video(two_family_client, src)

    job_id = _run_to_completion(
        two_family_client,
        _chain_body(
            clips=[{"num_frames": 121}, {"num_frames": 121}],
            end_source={"video_id": vid, "context_frames": 24},
        ),
    )

    job_dir = two_family_client.app_context.config.output_dir / job_id
    layout = chain_math.compute_chain_layout(
        [121, 121], 24.0, kv=2, end_context_px=24
    )
    plain = chain_math.compute_chain_layout([121, 121], 24.0, kv=2)
    assert layout.total_px == plain.total_px          # 帯のぶんは足されない
    assert video_io.frame_count(job_dir / "output.mp4") == layout.total_px

    meta = _metadata(two_family_client, job_id)
    es = meta["end_source"]
    assert es["mode"] == "reverse"
    assert es["generation_order"] == [1, 0]           # 後ろから作る
    assert es["kind"] == "video"


def test_ltx25_runs_an_end_source_chain_from_a_still_image(two_family_client, png_bytes):
    """静止画を終点にする形。アプリが無音の動画へループしてから渡すので、
    エンジンから見た道は動画のときと1本である——``kind`` だけが違う。
    その1本化がアプリ側で本当に起きていることを、切り出しのフレーム数と
    メタの ``kind`` の両方で見る。"""
    _activate(two_family_client, "LTX25")
    iid = _upload_image(two_family_client, png_bytes)

    job_id = _run_to_completion(
        two_family_client,
        _chain_body(
            clips=[{"num_frames": 121}],
            end_source={"image_id": iid, "context_frames": 8},
        ),
    )

    job_dir = two_family_client.app_context.config.output_dir / job_id
    assert video_io.frame_count(job_dir / "_end_source.mp4") == 9   # 8 + プライマ
    es = _metadata(two_family_client, job_id)["end_source"]
    assert es["kind"] == "image"
    assert es["mode"] == "in_window"


def test_ltx25_runs_a_single_tab_a2v_chain(two_family_client, tmp_path):
    """SingleタブのA2V=フロントエンドが ``stage2_window="full_length"`` 固定の
    1クリップChainedを投げる形。A2Vが開通すればSingle A2Vも同時に開通する、
    という設計の裏取りなので、窓の指定込みで往復させる。"""
    _activate(two_family_client, "LTX25")
    wav = _make_wav(tmp_path / "single.wav", seconds=6.0)
    aid = _upload_audio(two_family_client, wav)

    job_id = _run_to_completion(
        two_family_client,
        _chain_body(
            clips=[{"num_frames": 121}],
            source_audio={"audio_id": aid},
            stage2_window="full_length",
        ),
    )

    meta = _metadata(two_family_client, job_id)
    assert meta["backend"] == ltx25.MOCK_BACKEND_25
    assert meta["chain"]["stage2_window"] == "full_length"
    assert meta["chain"]["n_tiles"] == 1
    a2v = meta["a2v"]
    assert a2v["source_audio_id"] == aid
    assert a2v["a_total"] == chain_math.compute_chain_layout([121], 24.0, kv=2).a_total
    # A2Vの約束: ボコーダーを通さず、入力の原波形をそのままmuxする。
    assert a2v["muxed_original_waveform"] is True
    assert a2v["vocoder_skipped"] is True


def test_ltx25_runs_a_long_a2v_chain(two_family_client, tmp_path):
    """長尺A2V: 1本の音声が3クリップを駆動する。クリップ毎の音声は無く、
    エンジンが1本の潜在をstage-1のセグメントへ割り付ける——だからメタの
    ``a_total`` は組み上がったタイムライン全体の長さになる。"""
    _activate(two_family_client, "LTX25")
    layout = chain_math.compute_chain_layout([121, 121, 121], 24.0, kv=2)
    wav = _make_wav(tmp_path / "long.wav", seconds=16.0)
    aid = _upload_audio(two_family_client, wav)

    job_id = _run_to_completion(
        two_family_client,
        _chain_body(
            clips=[{"num_frames": 121}, {"num_frames": 121}, {"num_frames": 121}],
            source_audio={"audio_id": aid},
        ),
    )

    meta = _metadata(two_family_client, job_id)
    assert meta["backend"] == ltx25.MOCK_BACKEND_25
    assert meta["chain"]["num_clips"] == 3
    assert meta["a2v"]["a_total"] == layout.a_total
    assert meta["a2v"]["source_audio_id"] == aid


@pytest.mark.parametrize("case", sorted(CHAIN_ACCEPTED_SOURCES))
def test_ltx25_no_longer_refuses_the_two_source_modes(two_family_client, case):
    """対の検証(表駆動)。素材のidは実在しないので404で構わない——見るのは
    「機能が無いから拒否された」で落ちていないことだけである。第1段まではこの
    2件がまさにFEATURE_UNSUPPORTEDだったので、ここが逆転の証拠になる。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate/chain", json=_chain_body(**CHAIN_ACCEPTED_SOURCES[case])
    )
    if r.status_code >= 400:
        assert r.json().get("error", {}).get("code") != "FEATURE_UNSUPPORTED", r.text


def test_no_chain_mode_is_refused_any_more():
    """各段で外れたのは、その段が実装した分だけである。走らないモードまで
    一緒に落ちていたら、それが422にならず、mockでは通ってしまう——実機で
    初めて「エンジンにその道が無い」と判ることになる。

    End source段でその最後の1件も外れた。以後この表に残るのはエンジン側の
    機能だけで、chain系のモード名がここへ戻ってきたらそれは方針の変更ではなく
    退行である。NAG/VSF段でその「エンジン側の機能」も1件減り、残るのは
    two_stage_hq と prune_vaed の2件になった。"""
    refused = {f for f, _feat, _p in ltx25.CHAIN_REJECT_TABLE}
    assert not refused & {
        "source_video", "source_audio",
        "loras", "reference_video_id",
        "retake", "end_source",
        "nag_enabled",
    }
    # vram16_mode は MiniMax H3 専用(台帳 §1-106)で、両方の LTX が断る。
    # clips の行(クリップごとの references。台帳 §1-109)も同じ。pi_h3 も
    # sol_vae も spark_h3 も keep_reference_latents も te_combined_read も同じ。
    # latent_anchor（連結だけの色調クリープの補正。台帳 §1-308）も同じ。
    assert refused == {
        "pipeline", "vae_mode", "vram16_mode", "clips", "pi_h3", "sol_vae",
        "spark_h3", "keep_reference_latents", "te_combined_read", "latent_anchor",
    }


@pytest.mark.parametrize("case", sorted(CHAIN_ACCEPTED_RETAKE))
def test_ltx25_no_longer_refuses_retake(two_family_client, case):
    """Retake段の対の検証(表駆動)。素材のidは実在しないので404で構わない——
    見るのは「機能が無いから拒否された」で落ちていないことだけである。前段まで
    この3件はまさにFEATURE_UNSUPPORTEDだったので、ここが逆転の証拠になる。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate/chain", json=_chain_body(**CHAIN_ACCEPTED_RETAKE[case])
    )
    if r.status_code >= 400:
        assert r.json().get("error", {}).get("code") != "FEATURE_UNSUPPORTED", r.text


@pytest.mark.parametrize("case", sorted(CHAIN_ACCEPTED_END_SOURCE))
def test_ltx25_no_longer_refuses_end_source(two_family_client, case):
    """End source段の対の検証(表駆動)。素材のidは実在しないので404で構わない
    ——見るのは「機能が無いから拒否された」で落ちていないことだけである。
    前段までこの5件はまさにFEATURE_UNSUPPORTEDだったので、ここが逆転の証拠になる。"""
    _activate(two_family_client, "LTX25")
    r = two_family_client.post(
        "/api/v1/generate/chain", json=_chain_body(**CHAIN_ACCEPTED_END_SOURCE[case])
    )
    if r.status_code >= 400:
        assert r.json().get("error", {}).get("code") != "FEATURE_UNSUPPORTED", r.text


def test_ltx23_still_chains(two_family_client):
    _activate(two_family_client, "LTX23")
    r = two_family_client.post("/api/v1/generate/chain", json=_chain_body())
    assert r.status_code == 202, r.text


def test_switching_back_to_2_3_lifts_the_chain_refusals(two_family_client):
    """ガードは系統に追随する。往復して初めて「系統を見ている」と言える。

    **題材が二度変わった**。もとはEnd sourceで見ていた——2.5に残る最後の
    拒否モードだったからである。End source段でそれが通るようになったので
    NAGへ移し、NAG/VSF段でそれも通るようになったので、いまは **vae_mode**
    で見ている。畳まずに題材を差し替え続けているのは、畳むと**系統に追随する
    という性質そのもの**を見るテストが1つも残らないためである。

    題材はモードではないので「素材の切り出し」のような往復は無いが、見たいのは
    系統の切り替えに追随することだけである。相方の要らないフィールドなので、
    本体は素のchainに1値を足しただけになる。"""
    body = _chain_body(**CHAIN_OVERRIDES["prune_vaed"])
    _activate(two_family_client, "LTX25")
    assert two_family_client.post("/api/v1/generate/chain", json=body).status_code == 422
    _activate(two_family_client, "LTX23")
    # 2.3では機能の可否では落ちない。
    r = two_family_client.post("/api/v1/generate/chain", json=body)
    if r.status_code >= 400:
        assert r.json().get("error", {}).get("code") != "FEATURE_UNSUPPORTED", r.text
    _activate(two_family_client, "LTX25")
    assert two_family_client.post("/api/v1/generate/chain", json=body).status_code == 422


def test_the_active_family_follows_the_runner(two_family_client):
    pm = two_family_client.app_context.pipeline_manager
    _activate(two_family_client, "LTX25")
    assert pm.active_engine_family == "ltx25"
    _activate(two_family_client, "LTX23")
    assert pm.active_engine_family == "ltx"


# --------------------------------------------------------------------------- #
# 2c) Style LoRA・IC-LoRA・長尺IC-LoRAがmockで往復すること(§3-102 第3段)
#
# 422が外れただけでは「使える」とは言えない。アダプタの登録から
# metadata.json まで、2.3と同じ道を最後まで通ることを見る。mockのバックエンド
# クラスは2系統で共有なので(設計裁定)、通れば2.5でも同じ形の出力とメタデータが
# 出る——実際に絵柄が変わることや制御に追従することは実機ゲート(G5)の担当で、
# GPUの無い環境で確かめられるのはここまでである。
#
# **参照付きは全て%128の解像度**(512×384)。参照は出力の半分の解像度で64格子に
# 乗るので、api層が width/height % 128 != 0 を先に422にする(2.3と同じ規則)。
# --------------------------------------------------------------------------- #

#: 登録するアダプタ。名前は実機ゲートB9の題材(Pixar_Toon)と、2.3側のテストが
#: 使うcanny/depth/deblurの論理名に揃える。
STYLE_LORA = "Pixar_Toon"
CANNY_LORA = "canny-control"
DEPTH_LORA = "depth-control"
DEBLUR_LORA = "deblur"

#: 参照付きリクエストの基寸。512も384も128の倍数である。
REF_SIZE = {"width": 512, "height": 384}


def _write_safetensors(path, metadata=None):
    """ヘッダだけが意味を持つ最小のsafetensors(tests/test_lora_registry.py と同形)。

    ``reference_downscale_factor`` を持つヘッダは、preprocessが``none``でも
    **control**アダプタとして解決される——deblur(前処理不要の制御アダプタ)を
    再現するにはこれが要る。

    ``lora_A``テンソルを1本必ず入れるのは§3-108のため。重み鍵が1本も無い
    ヘッダは「読めない書式」と判定され``resolve()``が422で断るので、書式とは
    無関係なここのテストが巻き添えで落ちてしまう。
    """
    header: dict = {
        "diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight": {
            "dtype": "F16", "shape": [4, 8], "data_offsets": [0, 0],
        },
    }
    if metadata is not None:
        header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    blob = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)
        fh.write(bytes(16))
    return path


def _two_family_app_with_ic_loras(tmp_path, ic_loras: dict):
    """``two_family_client`` と同じ2系統の世界を、``ic_loras`` の登録だけ
    差し替えて建てる。

    共有フィクスチャ(conftest)を書き換えず別に建てるのは、``ic_loras`` を足すと
    ``GET /loras`` の応答が変わり、登録を前提にしていない既存テストの前提まで
    動いてしまうからである。組み立ての部品(記述子・重み・GGUFヘッダ)は
    conftestのものをそのまま使うので、二つの世界が食い違うことはない。

    **登録内容だけを引数にした共通部**である。この世界を要るテストは2種類あり
    (IC-LoRA一般と、画角拡張)、必要なアダプタが違うだけで**世界の組み立ては
    1文字も違わない**。写して2枚にすると、2系統の世界の定義が2つになる。
    """
    from conftest import (
        base_model_descriptor,
        build_model_layout,
        write_gguf_with_kv,
        write_model_file,
    )

    ltx23 = base_model_descriptor()
    ltx25_descriptor = base_model_descriptor("LTX25")
    ltx25_descriptor["display_name"] = "LTX 2.5"
    ltx25_descriptor["engine_family"] = "ltx25"

    fragment = build_model_layout(tmp_path, [ltx23, ltx25_descriptor])
    models_dir = tmp_path / "models"
    for category, spec in ltx25_descriptor["categories"].items():
        target = models_dir / spec["default_file"]
        if category == "transformer":
            write_gguf_with_kv(
                target, **{"general.architecture": "ltxv", "model_version": "2.5.0"}
            )
        else:
            write_model_file(target)
    write_gguf_with_kv(
        models_dir / ltx23["categories"]["transformer"]["default_file"],
        **{"general.architecture": "ltxv", "model_version": "2.3.0"},
    )

    cfg = {
        "server": {"log_dir": (tmp_path / "logs").as_posix()},
        "model": {
            "backend": "mock",
            **fragment,
            # スタイルLoRAの走査先も必ずtmpへ。既定のままだと開発機の実物の
            # StyleLoRAフォルダを読み、結果がその機械の持ち物に依存する。
            "lora_dir": (tmp_path / "style_scan").as_posix(),
            "ic_loras": ic_loras,
        },
        "output": {"dir": (tmp_path / "outputs").as_posix()},
        "upload": {"dir": (tmp_path / "uploads").as_posix()},
        "state_file": (tmp_path / "state.json").as_posix(),
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return main.build_app(_make_args(cfg_path.as_posix()))


@pytest.fixture()
def lora_two_family_client(tmp_path):
    """2系統の世界 + IC-LoRAの登録(style / canny / depth / deblur)。"""
    adapters = tmp_path / "adapters"
    style = _write_safetensors(adapters / "Pixar_Toon.safetensors")
    union = _write_safetensors(
        adapters / "union-control.safetensors", {"reference_downscale_factor": "2"}
    )
    deblur = _write_safetensors(
        adapters / "deblur.safetensors", {"reference_downscale_factor": "1"}
    )

    app = _two_family_app_with_ic_loras(
        tmp_path,
        {
            STYLE_LORA: style.as_posix(),
            CANNY_LORA: {"path": union.as_posix(), "preprocess": "canny"},
            DEPTH_LORA: {"path": union.as_posix(), "preprocess": "depth"},
            # 前処理不要の制御アダプタ(文字列形式)。controlになるのは
            # ヘッダの reference_downscale_factor による。
            DEBLUR_LORA: deblur.as_posix(),
        },
    )
    with TestClient(app) as client:
        client.app_context = app.state.context  # type: ignore[attr-defined]
        yield client


#: 参照動画として上げるバイト列。ストアは拡張子と大きさしか見ず、mockの
#: バックエンドはこれを開かない(実尺の計測はアプリ側でbest-effort)。
FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42" + bytes(64)


def _upload_reference(client) -> str:
    r = client.post(
        "/api/v1/upload/video", files={"file": ("ref.mp4", FAKE_MP4, "video/mp4")}
    )
    assert r.status_code == 200, r.text
    return r.json()["video_id"]


def test_ltx25_runs_a_style_lora_single_job(lora_two_family_client):
    """①Style LoRA単発。フロントエンドはプロンプトのタグ
    ``<lora:Pixar_Toon:1.0>`` で選ばせるが、HTTPの契約は ``loras`` フィールド
    そのものなので、ここではフィールドで直接指定する(タグの解釈はフロント側の
    話である)。202→completed→metadataの ``ic_lora`` ブロックまで見る。
    第2段まではこれがFEATURE_UNSUPPORTEDだった。"""
    _activate(lora_two_family_client, "LTX25")
    r = lora_two_family_client.post(
        "/api/v1/generate",
        json={**BASE_REQUEST, "loras": [{"name": STYLE_LORA, "strength": 1.0}]},
    )
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    job = lora_two_family_client.get(f"/api/v1/jobs/{job_id}").json()
    assert job["status"] == "completed", job

    meta = _metadata(lora_two_family_client, job_id)
    assert meta["backend"] == ltx25.MOCK_BACKEND_25
    assert meta["ic_lora"]["loras"] == [
        {"name": STYLE_LORA, "strength": 1.0, "preprocess": "none"}
    ]
    # スタイル単体は参照動画を要らない(kind-awareな裁定。2.3と同じ)。
    assert meta["ic_lora"]["reference_video_id"] is None


def test_ltx25_runs_a_style_lora_chain(lora_two_family_client):
    """②Style LoRA×Chained。連結の全クリップに同じアダプタが一様に効く形で、
    参照動画は無い——なので ``ic_lora`` ブロックは**出ない**のが正しい(2.3の
    裁定そのまま)。要求そのものは ``request`` ダンプに残る。"""
    _activate(lora_two_family_client, "LTX25")
    job_id = _run_to_completion(
        lora_two_family_client,
        _chain_body(loras=[{"name": STYLE_LORA, "strength": 0.8}]),
    )
    meta = _metadata(lora_two_family_client, job_id)
    assert meta["backend"] == ltx25.MOCK_BACKEND_25
    assert meta["request"]["loras"] == [
        {"name": STYLE_LORA, "strength": 0.8, "audio_strength": None}
    ]
    assert "ic_lora" not in meta


def test_ltx25_runs_a_control_lora_with_a_reference_video(lora_two_family_client):
    """③制御IC-LoRA+参照動画の単発。解像度は**512×384**——参照は出力の半分の
    解像度で64格子に乗るので、%128でなければアプリが先に422にする。"""
    _activate(lora_two_family_client, "LTX25")
    vid = _upload_reference(lora_two_family_client)

    r = lora_two_family_client.post(
        "/api/v1/generate",
        json={
            **BASE_REQUEST,
            **REF_SIZE,
            "loras": [{"name": CANNY_LORA, "strength": 1.0}],
            "reference_video_id": vid,
            "conditioning_attention_strength": 0.7,
        },
    )
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    job = lora_two_family_client.get(f"/api/v1/jobs/{job_id}").json()
    assert job["status"] == "completed", job

    meta = _metadata(lora_two_family_client, job_id)
    assert meta["backend"] == ltx25.MOCK_BACKEND_25
    ic_lora = meta["ic_lora"]
    assert ic_lora["reference_video_id"] == vid
    assert ic_lora["loras"][0]["name"] == CANNY_LORA
    assert ic_lora["loras"][0]["preprocess"] == "canny"
    assert ic_lora["conditioning_attention_strength"] == 0.7


def test_ltx25_refuses_a_non_128_resolution_for_a_reference_job(lora_two_family_client):
    """③の対。参照付きで%128でない解像度は、機能の可否ではなく**寸法**の理由で
    422になる——2.3と同じ符号でなければ、利用者は直せないものを直しに行く。"""
    _activate(lora_two_family_client, "LTX25")
    vid = _upload_reference(lora_two_family_client)
    r = lora_two_family_client.post(
        "/api/v1/generate",
        json={
            **BASE_REQUEST,  # 320x320: 128で割り切れない
            "loras": [{"name": CANNY_LORA, "strength": 1.0}],
            "reference_video_id": vid,
        },
    )
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "REFERENCE_RESOLUTION_INVALID"


def test_ltx25_still_refuses_a_depth_adapter_on_a_multi_clip_chain(lora_two_family_client):
    """④depth前処理×多クリップは、**エンジン非依存**の制限として残る
    (LORA_DEPTH_CHAIN_UNSUPPORTED)。Video-Depth-Anythingがクリップ全体を
    一括で見る設計だからで、2.5だから駄目なのではない——だから
    FEATURE_UNSUPPORTEDではなく、こちらの符号で落ちなければならない。"""
    _activate(lora_two_family_client, "LTX25")
    vid = _upload_reference(lora_two_family_client)

    r = lora_two_family_client.post(
        "/api/v1/generate/chain",
        json=_chain_body(
            **REF_SIZE,
            loras=[{"name": DEPTH_LORA, "strength": 1.0}],
            reference_video_id=vid,
        ),
    )
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "LORA_DEPTH_CHAIN_UNSUPPORTED"
    # 1クリップなら通る(制限はクリップ数の側にある)。
    r1 = lora_two_family_client.post(
        "/api/v1/generate/chain",
        json=_chain_body(
            **REF_SIZE,
            clips=[{"num_frames": 25}],
            loras=[{"name": DEPTH_LORA, "strength": 1.0}],
            reference_video_id=vid,
        ),
    )
    assert r1.status_code == 202, r1.text


def test_ltx25_runs_a_long_ic_lora_chain(lora_two_family_client):
    """⑤長尺IC-LoRA(§3-78の幾何)。1本の参照動画が2クリップを駆動し、
    metadataの ``reference_segment_windows`` が ``chain_math`` の直接呼び出しと
    一致する。窓はアプリ側が再計算して書くので、mockでもここまで確かめられる
    ——実機ゲートB12はこの一致を実物の映像で見る側の担当である。

    題材はdeblur(前処理不要の制御アダプタ)。depthと違い多クリップに乗る。"""
    _activate(lora_two_family_client, "LTX25")
    vid = _upload_reference(lora_two_family_client)
    clip_frames = [25, 25]

    job_id = _run_to_completion(
        lora_two_family_client,
        _chain_body(
            **REF_SIZE,
            clips=[{"num_frames": f} for f in clip_frames],
            loras=[{"name": DEBLUR_LORA, "strength": 1.0}],
            reference_video_id=vid,
        ),
    )

    meta = _metadata(lora_two_family_client, job_id)
    assert meta["backend"] == ltx25.MOCK_BACKEND_25
    ic_lora = meta["ic_lora"]
    assert ic_lora["reference_video_id"] == vid
    assert ic_lora["loras"][0]["name"] == DEBLUR_LORA

    layout = chain_math.compute_chain_layout(clip_frames, 24.0, kv=2)
    expected = [list(w) for w in chain_math.video_segment_windows(layout)]
    assert ic_lora["reference_segment_windows"] == expected
    assert len(expected) == len(clip_frames)
    assert ic_lora["reference_frames_needed"] == layout.total_px


def test_the_2_3_engine_runs_the_same_lora_jobs(lora_two_family_client):
    """対の検証。2.5で通るようになったからといって2.3が壊れていない——同じ
    リクエストが同じ登録の上で両系統とも202になる。"""
    for base_model in ("LTX23", "LTX25"):
        _activate(lora_two_family_client, base_model)
        r = lora_two_family_client.post(
            "/api/v1/generate",
            json={**BASE_REQUEST, "loras": [{"name": STYLE_LORA, "strength": 1.0}]},
        )
        assert r.status_code == 202, f"{base_model}: {r.text}"


# --------------------------------------------------------------------------- #
# 2c) POST /generate — 画角拡張(Outpainting)が202から completed まで通る
# --------------------------------------------------------------------------- #
#
# 上の逆転テストは「FEATURE_UNSUPPORTEDでない」しか言っていない。画角拡張は
# **素材を要求する唯一のモード**で、入口のガードが4つ重なっている:
#
#   1. 参照動画が実在すること(404 VIDEO_NOT_FOUND);
#   2. キャンバスが128の倍数であること(422 REFERENCE_RESOLUTION_INVALID);
#   3. 参照動画の解像度が**残し領域と一致**すること(422 OUTPAINT_SOURCE_MISMATCH。
#      ffprobeで実測する);
#   4. 参照動画のフレーム数が num_frames を満たすこと(422 OUTPAINT_SOURCE_TOO_SHORT);
#
# さらにIC-LoRAの規則として、参照動画は**control種のアダプタ**を通してしか
# 消費できず、そのアダプタは前処理なし(緑のセンチネルにcannyを掛けても意味が
# 無い)でなければならない。この4+2を全部満たす本文でなければ、202は
# 「ガードが外れた」証拠にならない——別の理由で落ちているだけである。
#
# だから**このファイル側に**素材を作るフィクスチャを新設する。2.3側の
# tests/test_outpaint_api.py は同じ形のものを持っているが、あちらは2.3の証跡
# であって、こちらの都合で1行も動かさない(作法だけを写した)。
#
# ffmpeg/ffprobe が要る:ガード3と4が実測で、緑キャンバスの生成
# (services.video_io.pad_green_mp4)もffmpegを呼ぶ。

#: 前処理なしの制御アダプタ。論理名は製品と同じ(フロントエンドの
#: useOutpaintForm.ts がこの名前を固定送信する)。
OUTPAINT_LORA = "in-outpainting"

#: 残し領域 512x256、キャンバス 768x384 -> 左右128/上下64。512も256も
#: OUTPAINT_MIN_KEEP_SIDE(256)以上で、768も384も128の倍数である。
OUTPAINT_SRC_W, OUTPAINT_SRC_H = 512, 256
OUTPAINT_CANVAS_W, OUTPAINT_CANVAS_H = 768, 384
OUTPAINT_PADS = {"pad_left": 128, "pad_right": 128, "pad_top": 64, "pad_bottom": 64}
#: 要求フレーム数より素材を長くしておく。ガード4は「足りていること」を見る
#: 規則なので、ちょうど同数にすると符号化の端数で落ちうる。
OUTPAINT_NUM_FRAMES = 25
OUTPAINT_SRC_FRAMES = 33

has_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="画角拡張の入口ガードと緑キャンバスの生成はどちらもffmpegを呼ぶ",
)


@pytest.fixture()
def outpaint_two_family_client(tmp_path):
    """2系統の世界 + 前処理なしの制御アダプタ1本(``in-outpainting``)。

    ``lora_two_family_client`` を使い回さないのは、あちらの登録には前処理つきの
    canny/depth が居て、``GET /loras`` の応答が画角拡張の話と関係のない名前で
    埋まるからである。世界の組み立て自体は共通部
    (:func:`_two_family_app_with_ic_loras`)が1つ持っている。
    """
    adapters = tmp_path / "adapters"
    # ヘッダの reference_downscale_factor が control 種に分類させる。1(=等倍)は
    # 配布の In/Outpainting IC-LoRA が実際に宣言している値である。
    control = _write_safetensors(
        adapters / "in-outpainting.safetensors", {"reference_downscale_factor": "1"}
    )
    app = _two_family_app_with_ic_loras(tmp_path, {OUTPAINT_LORA: control.as_posix()})
    with TestClient(app) as client:
        client.app_context = app.state.context  # type: ignore[attr-defined]
        client.tmp_path = tmp_path  # type: ignore[attr-defined]
        yield client


def _upload_outpaint_source(client) -> str:
    """残し領域とぴったり同じ大きさの、本物のmp4を上げる。

    ``FAKE_MP4`` の断片ではだめである——入口ガードが ffprobe で解像度と
    フレーム数を**実測**するので、開けない動画はガードに届く前に落ちる。
    """
    src = client.tmp_path / f"outpaint_src_{OUTPAINT_SRC_W}x{OUTPAINT_SRC_H}.mp4"
    if not src.exists():
        _make_source_mp4(
            src, OUTPAINT_SRC_FRAMES, 24, size=(OUTPAINT_SRC_W, OUTPAINT_SRC_H)
        )
    return _upload_video(client, src)


def _outpaint_body(video_id: str, **overrides) -> dict:
    body = {
        "prompt": "a wide suburban kitchen",
        "width": OUTPAINT_CANVAS_W,
        "height": OUTPAINT_CANVAS_H,
        "num_frames": OUTPAINT_NUM_FRAMES,
        "frame_rate": 24,
        "seed": 7,
        "loras": [{"name": OUTPAINT_LORA, "strength": 1.0}],
        "reference_video_id": video_id,
        "outpaint": dict(OUTPAINT_PADS),
    }
    body.update(overrides)
    return body


@has_ffmpeg
def test_ltx25_runs_an_outpaint_job_end_to_end(outpaint_two_family_client):
    """画角拡張が2.5で**202→completed**まで通る。ここは404で妥協しない。

    見どころは3つある。緑キャンバスが出力の隣に実際に書かれていること
    (アプリ層が作り、エンジンには参照動画として渡る)、その大きさが
    **キャンバス寸法**であること(素材の寸法ではない)、そして仕上がりの
    mp4もキャンバス寸法で出ていること——つまり「拡張された画角」が本当に
    最後まで運ばれている。

    mockバックエンドなので絵は合成の傾斜であり、実際に緑が塗り潰されること
    (LoRAの効き)は実機ゲートの担当である。ここで見るのは配管だけである。
    """
    client = outpaint_two_family_client
    _activate(client, "LTX25")
    vid = _upload_outpaint_source(client)

    r = client.post("/api/v1/generate", json=_outpaint_body(vid))
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    assert client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "completed"

    out_dir = client.app_context.config.output_dir / job_id
    canvas = out_dir / "outpaint_canvas.mp4"
    assert canvas.exists(), "緑キャンバスは出力の隣に書かれる"
    assert video_io.probe_resolution(canvas) == (OUTPAINT_CANVAS_W, OUTPAINT_CANVAS_H)
    assert video_io.frame_count(canvas) == OUTPAINT_NUM_FRAMES
    assert video_io.probe_resolution(out_dir / "output.mp4") == (
        OUTPAINT_CANVAS_W,
        OUTPAINT_CANVAS_H,
    )
    # どちらのエンジンが走ったかは metadata.json が名乗る。GPUの無い環境でも
    # 「2.5の側で通った」ことはこれで確かめられる。
    assert _metadata(client, job_id)["backend"] == ltx25.MOCK_BACKEND_25


@has_ffmpeg
def test_the_2_3_engine_runs_the_same_outpaint_job(outpaint_two_family_client):
    """対の検証。2.5で通るようになったからといって2.3が壊れていない——同じ
    本文が同じ登録の上で両系統とも202になる。"""
    client = outpaint_two_family_client
    for base_model in ("LTX23", "LTX25"):
        _activate(client, base_model)
        vid = _upload_outpaint_source(client)
        r = client.post("/api/v1/generate", json=_outpaint_body(vid))
        assert r.status_code == 202, f"{base_model}: {r.text}"


@has_ffmpeg
def test_the_outpaint_guards_still_bite_on_ltx25(outpaint_two_family_client):
    """開通は**ガードを外すこと**ではない。素材側の規則は2.5でも生きている。

    ここを見ておかないと、上の202が「全部素通しになった」ことの証拠にも
    なってしまう。解像度違いとフレーム不足の2つを、2.5がアクティブな状態で
    確かめる(どちらも ffprobe の実測に基づく422である)。"""
    client = outpaint_two_family_client
    _activate(client, "LTX25")

    wrong = client.tmp_path / "outpaint_src_wrong.mp4"
    _make_source_mp4(wrong, OUTPAINT_SRC_FRAMES, 24, size=(640, 256))
    r = client.post("/api/v1/generate", json=_outpaint_body(_upload_video(client, wrong)))
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "OUTPAINT_SOURCE_MISMATCH"

    short = client.tmp_path / "outpaint_src_short.mp4"
    _make_source_mp4(short, 17, 24, size=(OUTPAINT_SRC_W, OUTPAINT_SRC_H))
    r = client.post("/api/v1/generate", json=_outpaint_body(_upload_video(client, short)))
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "OUTPAINT_SOURCE_TOO_SHORT"


# --------------------------------------------------------------------------- #
# 3) GET /models — unsupported_features は加算のみ
# --------------------------------------------------------------------------- #


def test_models_publishes_unsupported_features_per_base_model(two_family_client):
    body = two_family_client.get("/api/v1/models").json()
    by_id = {b["id"]: b for b in body["base_models"]}

    # 2.3側は§3-114まで空だった。いまは**1件**だけ載る——
    # keep_resident_embeddings は LTX 2.5 にしか無い部品のつまみなので、
    # 非対応を宣言するのは2.3の側になる（この一覧の向きが初めて逆になった件）。
    # LTX AlphaGen 第 1 弾で**2件目** ``alpha_gen`` が同じ向きで加わった
    # （マット用の IC-LoRA は 2.5 用）。順序は REJECT_TABLE の順。
    # VRAM 16GB mode で**3件目** ``vram16_mode`` が加わった（MiniMax H3 専用で、
    # 2.5 も同じく断る）。単発の A2V の ``source_audio`` と Ref2VA の
    # ``references``（どちらも MiniMax H3 専用）が続く。
    assert by_id["LTX23"]["unsupported_features"] == [
        "keep_resident_embeddings",
        "alpha_gen",
        "vram16_mode",
        "source_audio",
        "references",
        "pi_h3",
        "sol_vae",
        "spark_h3",
        "keep_reference_latents",
        "te_combined_read",
    ]
    features = by_id["LTX25"]["unsupported_features"]
    # Retake段で ``retake`` が外れた——残っていればEditタブの「撮り直し」
    # サブタブも、タイムラインの右クリックからそこへ入る導線も灰色のままに
    # なる(どちらも動くようになった)。End source段で ``end_source`` も外れた。
    # これがchain系で最後のモード名だったので、いま2.5が公開するのは
    # エンジン側の機能名だけである。
    assert "retake" not in features
    assert "end_source" not in features
    # "chain" は§3-102で一覧から外れた。素のChainedが走るようになった以上、
    # ここに残っていればフロントエンドが動くタブを灰色にしてしまう。同じ理屈で
    # "v2v"/"a2v" も第2段で外れた——残っていればChainedタブのソース欄も、
    # Singleタブのa2vアコーディオンも、BatchタブのA2V行も灰色のままになる。
    assert "chain" not in features
    assert "v2v" not in features and "a2v" not in features
    # 第3段で ``loras`` / ``reference_video`` も外れた——残っていればLoRAチップも
    # 参照動画のパネルも灰色のままになる。
    assert "loras" not in features and "reference_video" not in features
    # そしてOutpainting段で ``outpaint`` も外れた。これが**種類を問わず最後の
    # モード名**で、残っていればEditタブの「画角拡張」サブタブが、動くモードの
    # ために灰色のままになる。
    assert "outpaint" not in features
    # NAG/VSF段で ``nag`` も外れた。残っていればSingle・Chained両タブの
    # ネガティブプロンプト欄が——手法の切り替えも3つのつまみも含めて——動く
    # 機能のために灰色のままになる。いま2.5が公開するのはエンジン側の機能名
    # 2つだけである。
    assert "nag" not in features
    # Inpainting段で ``inpaint`` が**入った**——この一覧で初めて「外れた」では
    # なく「増えた」名前である(台帳 §3-55)。そして§3-150で**また外れた**——
    # 2.5用の駆動部(``engine25/inpaint25.py``)ができた以上、名前を載せ続ければ
    # Editタブの「Inpainting」サブタブが、動くモードのために灰色のままになる。
    # 入って出た唯一の名前であり、いま2.5が公開するのはエンジン側の機能名
    # 2つだけ——モード名は種類を問わず1つも無い。
    assert "inpaint" not in features
    # VRAM 16GB mode で ``vram16_mode`` が**入った**（MiniMax H3 専用の機能で、
    # モード名ではない）。エンジン側の機能名 2 つにこれを足した 3 件になる。
    assert "vram16_mode" in features
    assert "source_audio" in features  # 単発 A2V（MiniMax H3 専用）
    assert "references" in features  # Ref2VA（MiniMax H3 専用）
    assert "pi_h3" in features  # pi-H3（MiniMax H3 専用）
    assert "sol_vae" in features  # Sol-H3-VAE（MiniMax H3 専用）
    assert "keep_reference_latents" in features  # 参照素材の符号化結果の保持（MiniMax H3 専用）
    assert "spark_h3" in features  # Spark-H3（MiniMax H3 専用）
    assert "te_combined_read" in features  # テキストエンコーダーのまとめ読み（MiniMax H3 専用）
    assert len(features) == 10
    assert set(features) == set(ltx25.UNSUPPORTED_FEATURES)
    assert isinstance(features, list), "JSONの配列であること(順序が保たれる)"


def test_the_published_list_matches_what_the_endpoints_actually_refuse(two_family_client):
    """機能名は飾りではない——フロントエンドがこの名前でコントロールを潰す。
    422側が名乗る機能名がこの一覧に無ければ、灰色にならないコントロールが
    残ることになる。"""
    body = two_family_client.get("/api/v1/models").json()
    published = set(
        next(b for b in body["base_models"] if b["id"] == "LTX25")["unsupported_features"]
    )
    assert {feat for _f, feat, _p in ltx25.REJECT_TABLE} <= published
    # chain側の表も同じ理屈で公開されていなければならない(§3-102)。
    # ただし連結だけの機能で、操作パネルが constraints.chain.<機能名> の有無で
    # 出し分けるもの(CHAIN_ONLY_CONSTRAINT_GATED。台帳 §1-308 の
    # latent_anchor)は、断るが公開しない。
    chain_features = {feat for _f, feat, _p in ltx25.CHAIN_REJECT_TABLE}
    assert chain_features - ltx25.CHAIN_ONLY_CONSTRAINT_GATED <= published
    assert not ltx25.CHAIN_ONLY_CONSTRAINT_GATED & published


def test_the_legacy_response_shape_is_untouched(two_family_client):
    """2.3運用の既存クライアント(gradio_ui/adapters.py)から見えている範囲は
    一切変わっていない。増えたのは base_models[] の中のキーだけである。"""
    body = two_family_client.get("/api/v1/models").json()
    assert set(body) == {"categories", "active_base_model", "base_models"}
    for block in body["categories"].values():
        assert set(block) == {"default", "active", "entries"}
    assert "unsupported_features" not in body["categories"]
    assert "unsupported_features" not in body


def test_every_base_model_entry_carries_the_key(two_family_client):
    """欠けているキーと空リストは別物。クライアントが「知らない=制限なし」と
    「制限なしと宣言された」を区別できるよう、常に在る。"""
    body = two_family_client.get("/api/v1/models").json()
    for entry in body["base_models"]:
        assert "unsupported_features" in entry, entry["id"]


# --------------------------------------------------------------------------- #
# 4) 逆向きの拒否 — LTX 2.3 が断る唯一のフィールド(§3-114)
# --------------------------------------------------------------------------- #
#
# ここまでの3節は「2.5が断り、2.3が通す」形しか扱っていない。§3-114で初めて
# **向きが逆のフィールド**ができた: ``keep_resident_embeddings`` が指す埋め込み
# 処理器は LTX 2.5 にしか無い部品なので、断るのは2.3の側である。
#
# 見ることは1節と同じ3点だが、系統を入れ替えて見る: 422/FEATURE_UNSUPPORTED で
# あること、**ジョブが作られていない**こと、そしてガードが素材の404より**先**に
# 居ること。2.5側で202まで通ることは上の2節が既に見ているので、対になる。


def test_ltx23_refuses_keep_resident_embeddings(two_family_client):
    """2.3がこのフィールドを422にする。ジョブは作られない。

    メッセージは次の一手を言う——ここだけは「LTX 2.5を選んでください」であり、
    ほかの全ての拒否メッセージ(「LTX 2.3を選んでください」)と逆を向く。"""
    _activate(two_family_client, "LTX23")
    before = _job_count(two_family_client)

    r = two_family_client.post(
        "/api/v1/generate",
        json={**BASE_REQUEST, "keep_resident_embeddings": True},
    )

    assert r.status_code == 422, r.text
    error = r.json()["error"]
    assert error["code"] == "FEATURE_UNSUPPORTED"
    assert "LTX 2.5" in error["detail"]
    assert _job_count(two_family_client) == before


def test_ltx23_refuses_keep_resident_embeddings_on_a_chain(two_family_client):
    """連結生成の入口にも同じガードが挿さっている。単発だけ塞いでも、同じ設定
    がChainedタブから素通りしては意味がない。"""
    _activate(two_family_client, "LTX23")
    before = _job_count(two_family_client)

    r = two_family_client.post(
        "/api/v1/generate/chain", json=_chain_body(keep_resident_embeddings=True)
    )

    assert r.status_code == 422, r.text
    error = r.json()["error"]
    assert error["code"] == "FEATURE_UNSUPPORTED"
    assert "LTX 2.5" in error["detail"]
    assert _job_count(two_family_client) == before


def test_the_2_3_guard_runs_before_the_upload_lookups(two_family_client):
    """順序も逆向きで確かめる。1節の
    ``test_the_guard_runs_before_the_upload_and_lora_lookups`` の鏡像で、
    理由も同じ: 機能の可否はサーバの性質で、リクエストの中身の話ではない。
    存在しない画像を指した2.3のリクエストに「その画像は無い」と答えたら、
    利用者は直せないものを直しに行く。"""
    _activate(two_family_client, "LTX23")
    r = two_family_client.post(
        "/api/v1/generate",
        json={
            **BASE_REQUEST,
            "keep_resident_embeddings": True,
            "conditioning_images": [{"image_id": "does-not-exist"}],
        },
    )
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "FEATURE_UNSUPPORTED"


def test_a_default_request_still_passes_on_ltx23(two_family_client):
    """述語は「既定値と違うか」であって「フィールドが在るか」ではない。
    フロントエンドは毎回スキーマ全体を送るので、ここが落ちたら2.3で素のT2Vが
    一度も通らなくなる——1件しかない表でも、この一本が要る理由である。"""
    _activate(two_family_client, "LTX23")
    assert two_family_client.post("/api/v1/generate", json=BASE_REQUEST).status_code == 202
    assert (
        two_family_client.post(
            "/api/v1/generate",
            json={**BASE_REQUEST, "keep_resident_embeddings": False},
        ).status_code
        == 202
    )


def test_switching_to_2_5_lifts_the_2_3_refusal(two_family_client):
    """ガードは系統に追随する——**こちら向きでも**。
    ``test_switching_back_to_2_3_lifts_the_chain_refusals`` の鏡像である。"""
    body = {**BASE_REQUEST, "keep_resident_embeddings": True}
    _activate(two_family_client, "LTX23")
    assert two_family_client.post("/api/v1/generate", json=body).status_code == 422
    _activate(two_family_client, "LTX25")
    assert two_family_client.post("/api/v1/generate", json=body).status_code == 202
    _activate(two_family_client, "LTX23")
    assert two_family_client.post("/api/v1/generate", json=body).status_code == 422
