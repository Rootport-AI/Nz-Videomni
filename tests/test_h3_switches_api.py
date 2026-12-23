"""MiniMax H3's on/off switches on the app side: ``keep_reference_latents``,
``keep_text_conditioning`` and ``te_combined_read`` in the worker payload, and
what LTX refuses of the MiniMax H3 features. The fields' defaults and the clip
copy are in tests/test_validation.py; the engine is not touched here.
"""

from __future__ import annotations

import pytest

from api.errors import APIError
from api.models import GenerateRequest
from services.engines.ltx import adapter as ltx23
from services.engines.ltx25 import adapter as ltx25
from test_engine_h3_adapter import (
    CHAIN_DONE_EVENT,
    DONE_EVENT,
    GOLDEN_CHAIN_KEYS_H3,
    GOLDEN_GENERATE_KEYS_H3,
    PROMPT,
    _capturing_backend,
    _chain,
    _validated,
    _validated_chain,
)


# --------------------------------------------------------------------------- #
# the worker payloads
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("path", ["single", "chain"])
@pytest.mark.parametrize(
    "on",
    [
        ["keep_reference_latents"],
        ["keep_text_conditioning"],
        ["te_combined_read"],
        ["keep_reference_latents", "keep_text_conditioning"],
    ],
    ids="+".join,
)
def test_only_the_switches_that_are_on_ride_the_payload(tmp_path, path, on):
    """An absent key is off. ``keep_resident`` is on to pin the place in the order."""
    captured: list[dict] = []
    sent = {**dict.fromkeys(on, True), "keep_resident": True}
    if path == "single":
        backend = _capturing_backend(captured, DONE_EVENT)
        backend.generate(_validated(**sent), tmp_path / "job", seed=42)
        assert GOLDEN_GENERATE_KEYS_H3[-1] == "output_path"
        keys = GOLDEN_GENERATE_KEYS_H3[:-1] + on + ["output_path", "keep_resident"]
    else:
        backend = _capturing_backend(captured, CHAIN_DONE_EVENT)
        backend.generate_chain(_validated_chain(**sent), tmp_path / "job", seed=42)
        keys = GOLDEN_CHAIN_KEYS_H3 + on + ["keep_resident"]
    (payload,) = captured
    assert list(payload) == keys
    assert all(payload[field] is True for field in on)


# --------------------------------------------------------------------------- #
# LTX refuses the MiniMax H3 features
# --------------------------------------------------------------------------- #


def _refusal(reject, request) -> APIError:
    with pytest.raises(APIError) as excinfo:
        reject(request)
    assert (excinfo.value.status_code, excinfo.value.code) == (422, "FEATURE_UNSUPPORTED")
    return excinfo.value


@pytest.mark.parametrize("adapter", [ltx23, ltx25], ids=["ltx23", "ltx25"])
@pytest.mark.parametrize(
    "field, sentence",
    [
        ("vram16_mode", "VRAM 16GB mode は MiniMax H3 専用です。LTX では使えません。"),
        (
            "keep_reference_latents",
            "参照素材の符号化結果の保持（keep_reference_latents）は MiniMax H3 専用です。"
            "LTX では使えません。",
        ),
        (
            "te_combined_read",
            "テキストエンコーダーのまとめ読み（te_combined_read）は MiniMax H3 専用です。"
            "LTX では使えません。",
        ),
    ],
    ids=["vram16_mode", "keep_reference_latents", "te_combined_read"],
)
def test_ltx_refuses_the_switch_and_takes_false(adapter, field, sentence):
    single = {value: GenerateRequest(prompt=PROMPT, **{field: value}) for value in (True, False)}
    chain = {value: _chain(**{field: value}) for value in (True, False)}
    assert _refusal(adapter.reject_unsupported, single[True]).detail == sentence
    assert _refusal(adapter.reject_chain, chain[True]).detail == sentence
    adapter.reject_unsupported(single[False])  # no raise
    adapter.reject_chain(chain[False])  # no raise


#: feature name -> a chain request that uses it: everything LTX 2.3 refuses.
LTX23_CHAIN_REFUSED = {
    "keep_resident_embeddings": {"keep_resident_embeddings": True},
    "vram16_mode": {"vram16_mode": True},
    "references": {
        "clips": [
            {"num_frames": 25},
            {"num_frames": 25, "references": [{"kind": "picture", "id": "img-1", "slot": 1}]},
        ]
    },
    "source_audio": {
        "clips": [{"num_frames": 25}, {"num_frames": 25, "source_audio": {"audio_id": "aud-1"}}]
    },
    "pi_h3": {"pi_h3": "4steps"},
    "sol_vae": {"sol_vae": True},
    "spark_h3": {"spark_h3": True},
    "keep_reference_latents": {"keep_reference_latents": True},
    "te_combined_read": {"te_combined_read": True},
    "latent_anchor": {"latent_anchor": {}},
    "overlap_pixel_frames": {"overlap_pixel_frames": 22},
}


@pytest.mark.parametrize("feature", LTX23_CHAIN_REFUSED)
def test_an_ltx23_chain_refuses_and_names_the_feature(feature):
    error = _refusal(ltx23.reject_chain, _chain(**LTX23_CHAIN_REFUSED[feature]))
    assert f"'{feature}'" in error.message


def test_an_ltx23_chain_refuses_nothing_else():
    assert {feature for _field, feature, _pred in ltx23.CHAIN_REJECT_TABLE} == set(LTX23_CHAIN_REFUSED)
    # LTX 2.5 refuses these two; 2.3 runs them.
    ltx23.reject_chain(_chain(pipeline="two_stage_hq", vae_mode="prune_vaed"))  # no raise
