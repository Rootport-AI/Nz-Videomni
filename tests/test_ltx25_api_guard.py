"""LTX の機能の断りが HTTP の入口につながっていること。

断る欄の一つひとつはアダプタの試験(tests/test_ltx25_adapter.py・
tests/test_ltx_adapter_audit.py)が関数で確かめる。ここで見るのは、その判断が
``POST /generate`` と ``POST /generate/chain`` に挿さっていて選択中の系統に追随する
こと、``GET /models`` が配る一覧、LTX 2.5 のジョブが metadata.json まで通ること。
どちらの系統も mock で動かす。
"""

from __future__ import annotations

import json

import pytest

from api.models import GenerateChainRequest, GenerateRequest
from services.engines.ltx25 import adapter as ltx25


def _activate(client, base_model: str) -> None:
    r = client.post("/api/v1/pipeline/load", json={"base_model": base_model})
    assert r.status_code == 200, r.text
    assert client.app_context.pipeline_manager.active_base_model == base_model


def _body(path: str, *, images: list[dict] | None = None, **overrides) -> dict:
    """``path`` の最小の要求。``images`` は単発の先頭か、連結の 1 本目のクリップに付く。"""
    body: dict = {"prompt": "a quiet harbour at first light", "width": 256, "height": 128}
    if path == "generate":
        body.update(num_frames=9, conditioning_images=images or [])
    else:
        clips = [{"num_frames": 25, "conditioning_images": images or []}, {"num_frames": 25}]
        body.update(overlap_frames=2, clips=clips)
    return {**body, **overrides}


def _run(client, path: str) -> tuple:
    """最小のジョブを完了まで流し、(ジョブのフォルダ, metadata.json) を返す。"""
    r = client.post(f"/api/v1/{path}", json=_body(path))
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    assert client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "completed"
    job_dir = client.app_context.config.output_dir / job_id
    return job_dir, json.loads((job_dir / "metadata.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# 断り
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "base_model, path, refused, feature, other",
    [
        pytest.param("LTX25", "generate", {"vae_mode": "prune_vaed"}, "prune_vaed", "LTX 2.3",
                     id="ltx25-single"),
        pytest.param("LTX25", "generate/chain", {"vae_mode": "prune_vaed"}, "prune_vaed", "LTX 2.3",
                     id="ltx25-chain"),
        pytest.param("LTX23", "generate/chain", {"keep_resident_embeddings": True},
                     "keep_resident_embeddings", "LTX 2.5", id="ltx23-chain"),
    ],
)
def test_the_refusal_answers_before_any_lookup_and_leaves_no_job(
    two_family_client, base_model, path, refused, feature, other
):
    """断りは素材の 404 より先に返り、ジョブを残さず、使えるほうの系統を名指しする。"""
    _activate(two_family_client, base_model)
    url, missing = f"/api/v1/{path}", [{"image_id": "does-not-exist"}]
    assert two_family_client.post(url, json=_body(path, images=missing)).status_code == 404

    r = two_family_client.post(url, json=_body(path, images=missing, **refused))
    assert r.status_code == 422, r.text
    error = r.json()["error"]
    assert error["code"] == "FEATURE_UNSUPPORTED"
    assert f"'{feature}'" in error["message"]
    assert f"「{other}」を選んでください" in error["detail"]
    assert two_family_client.get("/api/v1/jobs").json() == []


@pytest.mark.parametrize(
    "path, sent, refuses, takes",
    [
        pytest.param("generate/chain", {"vae_mode": "prune_vaed"}, "LTX25", "LTX23",
                     id="chain-ltx25_refuses"),
        pytest.param("generate", {"keep_resident_embeddings": True}, "LTX23", "LTX25",
                     id="single-ltx23_refuses"),
    ],
)
def test_the_refusal_follows_the_active_base_model(two_family_client, path, sent, refuses, takes):
    statuses = []
    for base_model in (refuses, takes, refuses):
        _activate(two_family_client, base_model)
        r = two_family_client.post(f"/api/v1/{path}", json=_body(path, **sent))
        statuses.append(r.status_code)
    assert statuses == [422, 202, 422]


@pytest.mark.parametrize(
    "reject, model, path, sent",
    [
        pytest.param(ltx25.reject_unsupported, GenerateRequest, "generate", {}, id="single"),
        pytest.param(
            ltx25.reject_chain, GenerateChainRequest, "generate/chain",
            {
                "chunked_upsample": True,
                "stage2_window": "high_resolution",
                "clips": [{"num_frames": 25, "prompt": "夕暮れ"}, {"num_frames": 25}],
            },
            id="chain",
        ),
    ],
)
def test_ltx25_does_not_refuse_the_finishing_settings(reject, model, path, sent):
    """切り抜き(単発・連結)と、連結だけの設定は 2.5 でも断らない。"""
    crop = {"width": 192, "height": 64}
    reject(model(**_body(path, crop_output=crop, **sent)))  # raise しない


def test_models_publishes_what_each_base_model_cannot_do(two_family_client):
    """操作パネルはこの名前で欄を灰色にする。連結だけの ``latent_anchor`` は載せない。"""
    body = two_family_client.get("/api/v1/models").json()
    h3_only = [
        "vram16_mode", "source_audio", "references", "pi_h3", "sol_vae", "spark_h3",
        "keep_reference_latents", "te_combined_read",
    ]
    assert {b["id"]: b["unsupported_features"] for b in body["base_models"]} == {
        "LTX23": ["keep_resident_embeddings", "alpha_gen", *h3_only],
        "LTX25": ["two_stage_hq", "prune_vaed", *h3_only],
    }


# --------------------------------------------------------------------------- #
# LTX 2.5 のジョブと metadata.json
# --------------------------------------------------------------------------- #


def test_the_acceleration_echoes_reach_metadata_json_on_ltx25(two_family_client):
    """「実際に何が起きたか」の欄は常に在り、何も報告しない mock では null になる。
    ``ltx25`` は実機だけの追加の鍵なので、mock ではキーごと現れない。"""
    _activate(two_family_client, "LTX25")
    _job_dir, meta = _run(two_family_client, "generate")
    assert meta["backend"] == "mock-ltx25"
    for key in (
        "block_swap_prefetch_used", "fused_gguf_dequant_kernel_used", "keep_resident_used",
        "keep_resident_embeddings_used", "vae_mode_used",
    ):
        assert key in meta and meta[key] is None, key
    assert "ltx25" not in meta


#: 実機のワーカーが返す ``ltx25`` の代わり。
_REPORT = {"tiling": None, "phases": {"decode": {"seconds": 1.0}}}


def test_ltx25_single_generate_ltx25_dict_reaches_metadata_json(two_family_client):
    """``GenerationOutcome.ltx25`` が metadata.json へ届く配線。系統の切り替えは runner を
    差し替えるので、包むのは _activate の後。"""
    _activate(two_family_client, "LTX25")
    runner = two_family_client.app_context.pipeline_manager.runner
    orig = runner.generate

    def wrapped(*a, **k):
        outcome = orig(*a, **k)
        outcome.ltx25 = _REPORT
        return outcome

    runner.generate = wrapped  # type: ignore[method-assign]
    _job_dir, meta = _run(two_family_client, "generate")
    assert meta["ltx25"] == _REPORT


def test_ltx25_runs_a_chain_and_its_ltx25_dict_reaches_metadata_json(two_family_client):
    """2.5 の連結を端から端まで流す代表。連結の ``ltx25`` は ``chain_metadata`` に載って届く。"""
    _activate(two_family_client, "LTX25")
    runner = two_family_client.app_context.pipeline_manager.runner
    orig = runner.generate_chain

    def wrapped(*a, **k):
        outcome = orig(*a, **k)
        outcome.chain_metadata["ltx25"] = _REPORT
        return outcome

    runner.generate_chain = wrapped  # type: ignore[method-assign]
    job_dir, meta = _run(two_family_client, "generate/chain")
    assert (job_dir / "output.mp4").stat().st_size > 0
    assert (meta["kind"], meta["backend"]) == ("chain", "mock-ltx25")
    assert meta["ltx25"] == _REPORT
