"""POST /pipeline/load's BASE-MODEL axis, its guards, and GET /status (§3-97 P6).

``models`` picks a file within a base model; ``base_model`` picks the base model
itself. What is pinned here:

* a body carrying ONLY ``base_model`` switches — and, on the way, runs the full
  resolve -> precheck -> KV ruling over EVERY category, which is what makes a
  base model whose weights belong to ANOTHER engine fail loud instead of
  reaching a worker that would mis-run them;
* a switch loads the target's REMEMBERED selection (Docs/MULTI_ENGINE_DESIGN.md
  §6.3): a remembered name that fails those checks falls back to "default",
  a name the caller sent does not, and a remembered combination whose load
  fails (503) is forgotten;
* an unchanged base model with an all-default selection still produces NO
  payload override, so the golden byte-identical load is untouched;
* a second load arriving while one is in flight is a 409, and an auto-load from
  inside a generate job surfaces that as a readable job error;
* ``unload`` is deliberately NOT behind that 409 — it is the recovery door.

Everything runs on the mock backend, so no weights and no GPU are involved: the
"LTX 2.5" file here is a hand-built GGUF header carrying ``model_version 2.5.0``,
which is all the ruling reads.
"""

from __future__ import annotations

import argparse
import json
import logging
import struct

import pytest
import yaml
from fastapi.testclient import TestClient

import main
from conftest import base_model_descriptor, build_model_layout, write_model_file

LTX25_ID = "LTX25"


# --------------------------------------------------------------------------- #
# fixtures: a two-base-model install
# --------------------------------------------------------------------------- #

def _gguf_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_gguf(path, **kv: str):
    """A minimal but structurally valid GGUF carrying string KV entries."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = b"".join(
        _gguf_string(key) + struct.pack("<I", 8) + _gguf_string(value)
        for key, value in kv.items()
    )
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + body)
    return path


def _make_args(config_path: str) -> argparse.Namespace:
    return argparse.Namespace(
        listen=False, port=None, api_key=None, allow_all_cors=False,
        config=config_path, te_offload=None, dit_cpu_load=None,
    )


def _second_descriptor() -> dict:
    """A SECOND base model, same four-category shape, own directory."""
    descriptor = base_model_descriptor(LTX25_ID)
    descriptor["display_name"] = "LTX 2.5"
    return descriptor


def _build(tmp_path, *, second_version: str):
    """Two installed base models, both declaring the 2.3 engine family; the
    second's transformer declares ``second_version`` ("2.5.0" -> a crossed
    pair the dispatcher refuses, "2.3.0" -> loads)."""
    descriptors = [base_model_descriptor(), _second_descriptor()]
    fragment = build_model_layout(tmp_path, descriptors)  # writes base #1's files
    models_dir = tmp_path / "models"
    for category, spec in descriptors[1]["categories"].items():
        target = models_dir / spec["default_file"]
        if category == "transformer":
            _write_gguf(
                target,
                **{"general.architecture": "ltxv", "model_version": second_version},
            )
        else:
            write_model_file(target)
    cfg = {
        "server": {"log_dir": (tmp_path / "logs").as_posix()},
        "model": {"backend": "mock", **fragment},
        "output": {"dir": (tmp_path / "outputs").as_posix()},
        "upload": {"dir": (tmp_path / "uploads").as_posix()},
        "state_file": (tmp_path / "state.json").as_posix(),
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return main.build_app(_make_args(cfg_path.as_posix()))


@pytest.fixture()
def client25(tmp_path):
    """Base model #2 is named "LTX 2.5" but declares the 2.3 engine family
    (``engine_family: "ltx"``) while its transformer is ``ltxv 2.5.0`` — a
    crossed pair, which the engine dispatcher refuses."""
    app = _build(tmp_path, second_version="2.5.0")
    with TestClient(app) as c:
        c.app_context = app.state.context  # type: ignore[attr-defined]
        c.tmp_path = tmp_path  # type: ignore[attr-defined]
        yield c


@pytest.fixture()
def client23(tmp_path):
    """Base model #2 is a second, RUNNABLE 2.3 install (a switch that works)."""
    app = _build(tmp_path, second_version="2.3.0")
    with TestClient(app) as c:
        c.app_context = app.state.context  # type: ignore[attr-defined]
        c.tmp_path = tmp_path  # type: ignore[attr-defined]
        yield c


def _backend(client):
    return client.app_context.pipeline_manager.runner._backend


# --------------------------------------------------------------------------- #
# the axis itself
# --------------------------------------------------------------------------- #

def test_base_model_alone_switches_and_reports_it(client23):
    r = client23.post("/api/v1/pipeline/load", json={"base_model": LTX25_ID})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["base_model"] == LTX25_ID
    assert body["pipeline_loaded"] is True
    # The NAMES stay "default" — a base change is not a model selection.
    assert set(body["models"].values()) == {"default"}
    # GET /models and GET /status both follow, without a second request.
    models = client23.get("/api/v1/models").json()
    assert models["active_base_model"] == LTX25_ID
    assert [b["id"] for b in models["base_models"] if b["active"]] == [LTX25_ID]
    assert client23.get("/api/v1/status").json()["base_model"] == LTX25_ID


def test_switching_passes_every_category_as_an_explicit_path(client23):
    """N-3: a base change cannot leave a category on "no override" — that would
    send the OLD base model's default weight to the worker."""
    client23.post("/api/v1/pipeline/load", json={"base_model": LTX25_ID})
    selection = _backend(client23).last_selection
    assert set(selection) == {"transformer", "text_encoder", "video_vae", "audio"}
    assert all(f"/{LTX25_ID}/" in p.replace("\\", "/") for p in selection.values())


def test_switching_back_restores_the_first_base_model(client23):
    client23.post("/api/v1/pipeline/load", json={"base_model": LTX25_ID})
    r = client23.post("/api/v1/pipeline/load", json={"base_model": "LTX23"})
    assert r.status_code == 200, r.text
    assert r.json()["base_model"] == "LTX23"
    selection = _backend(client23).last_selection
    assert all("/LTX23/" in p.replace("\\", "/") for p in selection.values())


def test_the_switch_is_remembered_across_a_restart(client23):
    client23.post("/api/v1/pipeline/load", json={"base_model": LTX25_ID})
    written = json.loads((client23.tmp_path / "state.json").read_text(encoding="utf-8"))
    assert written["active_base_model"] == LTX25_ID


def test_unknown_base_model_404_names_the_known_ids(client23):
    r = client23.post("/api/v1/pipeline/load", json={"base_model": "LTX99"})
    assert r.status_code == 404
    error = r.json()["error"]
    assert error["code"] == "MODEL_NOT_FOUND"
    assert "LTX23" in error["detail"] and LTX25_ID in error["detail"]


def test_no_op_is_judged_against_the_base_model_too(client23):
    """The same category names on a DIFFERENT base model are a different
    combination, so the no-op shortcut must not swallow the switch."""
    client23.post("/api/v1/pipeline/load", json={"base_model": LTX25_ID})
    backend = _backend(client23)
    calls_before = backend.load_calls

    # Same base, same (all-default) names -> genuinely nothing to do.
    r = client23.post("/api/v1/pipeline/load", json={"base_model": LTX25_ID})
    assert r.status_code == 200
    assert backend.load_calls == calls_before
    assert r.json()["base_model"] == LTX25_ID

    # Different base, identical names -> a rebuild. The backend OBJECT is
    # replaced rather than reloaded (whether the real stack is available is a
    # question about the NEW base model's files), so the proof is a fresh
    # instance that has loaded once — not a bumped counter on the old one.
    r = client23.post("/api/v1/pipeline/load", json={"base_model": "LTX23"})
    assert r.status_code == 200
    rebuilt = _backend(client23)
    assert rebuilt is not backend and rebuilt.load_calls == 1


def test_an_unchanged_base_with_all_defaults_still_sends_no_override(client23):
    """The byte-identity guarantee: naming the CURRENT base model explicitly
    must not start filling the payload with paths."""
    r = client23.post(
        "/api/v1/pipeline/load",
        json={"base_model": "LTX23", "models": {"transformer": "default"}},
    )
    assert r.status_code == 200, r.text
    assert _backend(client23).last_selection is None
    assert r.json()["base_model"] == "LTX23"


def test_a_bodyless_load_is_unaffected_by_the_new_axis(client23):
    r = client23.post("/api/v1/pipeline/load")
    assert r.status_code == 200
    # Legacy response key set exactly: neither "models" nor "base_model".
    assert set(r.json()) == {"pipeline_loaded", "pipeline_type", "state"}
    assert _backend(client23).last_selection is None


# --------------------------------------------------------------------------- #
# switching back loads the weights last used there (§6.3)
# --------------------------------------------------------------------------- #

#: Non-default LTX 2.3 weights, by category: (name, path under models/LTX23).
_ALTERNATES = {
    "transformer": ("alt", "Weights/alt.gguf"),
    "text_encoder": ("te-alt", "TextEncoder/te-alt.gguf"),
    "video_vae": ("LTX23_video_vae_alt", "VAE/LTX23_video_vae_alt.safetensors"),
}


def _ltx23_file(client, category):
    return client.tmp_path / "models" / "LTX23" / _ALTERNATES[category][1]


def _leave_ltx23_on(client, *categories):
    """Load LTX 2.3 with the alternates of ``categories``, then switch to the
    other base model, so LTX 2.3's remembered selection is those names."""
    for category in categories:
        write_model_file(_ltx23_file(client, category))
    models = {c: _ALTERNATES[c][0] for c in categories}
    r = client.post("/api/v1/pipeline/load", json={"models": models})
    assert r.status_code == 200, r.text
    r = client.post("/api/v1/pipeline/load", json={"base_model": LTX25_ID})
    assert r.status_code == 200, r.text
    assert set(r.json()["models"].values()) == {"default"}


def _state(client) -> dict:
    return json.loads((client.tmp_path / "state.json").read_text(encoding="utf-8"))


def test_switching_back_loads_the_weights_last_used_there(client23):
    _leave_ltx23_on(client23, "transformer")
    r = client23.post("/api/v1/pipeline/load", json={"base_model": "LTX23"})
    assert r.status_code == 200, r.text
    assert r.json()["models"]["transformer"] == "alt"
    assert _backend(client23).last_selection["transformer"].endswith("alt.gguf")
    assert _state(client23)["selections"]["LTX23"]["transformer"] == "alt"


def test_a_remembered_file_that_is_gone_falls_back_to_default(client23, caplog):
    """Only the category whose file is gone goes back to default; the other
    remembered name is still loaded, and the WARNING names the lost one."""
    _leave_ltx23_on(client23, "transformer", "text_encoder")
    _ltx23_file(client23, "transformer").unlink()
    with caplog.at_level(logging.WARNING, logger="ltx.state"):
        r = client23.post("/api/v1/pipeline/load", json={"base_model": "LTX23"})
    assert r.status_code == 200, r.text
    models = r.json()["models"]
    assert models["transformer"] == "default"
    assert models["text_encoder"] == "te-alt"
    selection = _backend(client23).last_selection
    assert selection["transformer"].endswith("LTX-2.3-22B-distilled-1.1-Q4_K_M.gguf")
    assert selection["text_encoder"].endswith("te-alt.gguf")
    assert any(
        r.levelno == logging.WARNING and "'alt'" in r.getMessage()
        for r in caplog.records
    )
    # The successful load rewrites the memory with what was really loaded.
    assert _state(client23)["selections"]["LTX23"]["transformer"] == "default"


def test_a_remembered_file_that_fails_the_kv_ruling_falls_back_too(client23, caplog):
    _leave_ltx23_on(client23, "transformer")
    _write_gguf(
        _ltx23_file(client23, "transformer"),
        **{"general.architecture": "ltxv", "model_version": "2.5.0"},
    )
    with caplog.at_level(logging.WARNING, logger="ltx.state"):
        r = client23.post("/api/v1/pipeline/load", json={"base_model": "LTX23"})
    assert r.status_code == 200, r.text
    assert r.json()["models"]["transformer"] == "default"
    assert any(
        "'alt'" in r.getMessage() and "MODEL_INCOMPATIBLE" in r.getMessage()
        for r in caplog.records
    )


def test_named_categories_win_and_omitted_ones_are_remembered(client23):
    """``base_model`` plus a partial ``models``: a named category is the name
    sent, ``"default"`` sent explicitly is the default, and an omitted one is
    the remembered name."""
    _leave_ltx23_on(client23, "transformer", "text_encoder", "video_vae")
    write_model_file(client23.tmp_path / "models" / "LTX23" / "Weights" / "alt2.gguf")
    r = client23.post(
        "/api/v1/pipeline/load",
        json={
            "base_model": "LTX23",
            "models": {"transformer": "alt2", "text_encoder": "default"},
        },
    )
    assert r.status_code == 200, r.text
    assert r.json()["models"] == {
        "transformer": "alt2",
        "text_encoder": "default",
        "video_vae": "LTX23_video_vae_alt",
        "audio": "default",
    }


@pytest.mark.parametrize(
    ("name", "status", "code"),
    [("nope", 404, "MODEL_NOT_FOUND"), ("smuggled", 422, "MODEL_INCOMPATIBLE")],
)
def test_a_named_weight_that_fails_is_refused_not_replaced(client23, name, status, code):
    """A name the CALLER sent is never swapped for the remembered or the
    default one: the switch is refused, as on an unchanged base model."""
    _leave_ltx23_on(client23, "transformer")
    _write_gguf(
        client23.tmp_path / "models" / "LTX23" / "Weights" / "smuggled.gguf",
        **{"general.architecture": "ltxv", "model_version": "2.5.0"},
    )
    r = client23.post(
        "/api/v1/pipeline/load",
        json={"base_model": "LTX23", "models": {"transformer": name}},
    )
    assert r.status_code == status, r.text
    assert r.json()["error"]["code"] == code
    assert client23.get("/api/v1/status").json()["base_model"] == LTX25_ID


def test_models_lists_the_remembered_selection_of_a_base_model_not_loaded(client23):
    _leave_ltx23_on(client23, "transformer", "text_encoder")
    ltx23 = _base_block(client23, "LTX23")
    assert ltx23["active"] is False
    assert ltx23["categories"]["transformer"]["active"] == "alt"
    assert ltx23["categories"]["text_encoder"]["active"] == "te-alt"
    assert ltx23["categories"]["audio"]["active"] == "default"
    # Only the active base model gets these; a remembered selection is not
    # used to guess them.
    assert ltx23["transformer_weight_class"] is None
    assert ltx23["transformer_role"] is None
    assert ltx23["transformer_quant_class"] is None
    # A remembered name its listing no longer has shows "default" (what the
    # switch would fall back to), so ``active`` is always one of ``entries``.
    _ltx23_file(client23, "text_encoder").unlink()
    ltx23 = _base_block(client23, "LTX23")
    assert ltx23["categories"]["text_encoder"]["active"] == "default"
    assert ltx23["categories"]["transformer"]["active"] == "alt"


def _base_block(client, base_id) -> dict:
    models = client.get("/api/v1/models").json()
    return next(b for b in models["base_models"] if b["id"] == base_id)


def _fail(*_args, **_kwargs):
    raise RuntimeError("the worker refused to start")


def test_a_remembered_combination_that_fails_to_load_is_forgotten(client23, monkeypatch):
    """503: nothing is retried, the remembered selection is dropped (the
    operating panel's switch names no weights, so it would otherwise retry the
    same combination forever), and the next switch loads the defaults."""
    _leave_ltx23_on(client23, "transformer")
    pm = client23.app_context.pipeline_manager
    # Same engine family on both sides, so the switch keeps the runner OBJECT
    # and the patch is what the switch calls.
    monkeypatch.setattr(pm.runner, "load", _fail)
    r = client23.post("/api/v1/pipeline/load", json={"base_model": "LTX23"})
    assert r.status_code == 503, r.text
    error = r.json()["error"]
    assert error["code"] == "PIPELINE_LOAD_FAILED"
    assert "覚えていた LTX 2.3 の重みの選択を消しました" in error["detail"]
    state = _state(client23)
    assert "LTX23" not in state["selections"]
    assert LTX25_ID in state["selections"]
    assert state["active_base_model"] == LTX25_ID

    monkeypatch.undo()
    r = client23.post("/api/v1/pipeline/load", json={"base_model": "LTX23"})
    assert r.status_code == 200, r.text
    assert set(r.json()["models"].values()) == {"default"}


def test_a_failed_load_forgets_nothing_once_every_remembered_name_fell_back(
    client23, monkeypatch
):
    """Only a combination that still carries a remembered non-default name is
    forgotten. Here the one remembered name fell back to "default" before the
    load, so what failed is the all-default load, and the memory stays."""
    _leave_ltx23_on(client23, "transformer")
    _ltx23_file(client23, "transformer").unlink()
    pm = client23.app_context.pipeline_manager
    monkeypatch.setattr(pm.runner, "load", _fail)
    r = client23.post("/api/v1/pipeline/load", json={"base_model": "LTX23"})
    assert r.status_code == 503, r.text
    assert "覚えていた" not in r.json()["error"]["detail"]
    assert _state(client23)["selections"]["LTX23"]["transformer"] == "alt"


def test_a_switch_refused_as_already_loading_forgets_nothing(client23):
    _leave_ltx23_on(client23, "transformer")
    _pin_loading(client23)
    r = client23.post("/api/v1/pipeline/load", json={"base_model": "LTX23"})
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "PIPELINE_LOADING"
    assert _state(client23)["selections"]["LTX23"]["transformer"] == "alt"


# --------------------------------------------------------------------------- #
# the KV ruling, reached through the API
# --------------------------------------------------------------------------- #

def test_selecting_2_5_weights_under_an_ltx_2_3_descriptor_is_refused(client25):
    """§3-98 P3c. This fixture's second base model declares
    ``engine_family: "ltx"`` (the 2.3 engine) but its transformer GGUF is an
    ``ltxv 2.5.0`` file — one of the two CROSSED cells of the family x KV table.

    Until the 2.5 engine existed, the refusal came from the 2.3 adapter and
    said "the LTX 2.5 engine is coming in a later stage". That stage is now
    here, so the ruling has moved up a level and changed meaning: the file and
    the base model belong to DIFFERENT ENGINES, and the message says which base
    model to pick instead. The four-cell table itself is pinned in
    tests/test_engine_dispatch.py."""
    r = client25.post("/api/v1/pipeline/load", json={"base_model": LTX25_ID})
    assert r.status_code == 422, r.text
    error = r.json()["error"]
    assert error["code"] == "MODEL_INCOMPATIBLE"
    assert "ltxv 2.5.0" in error["detail"]
    assert "LTX 2.5" in error["detail"] and "選んでください" in error["detail"]


def test_a_refused_switch_leaves_the_base_model_untouched(client25):
    """The ruling fires BEFORE the pipeline is touched, so the server is still
    on LTX 2.3 and still usable (G10's "switch back and keep generating")."""
    client25.post("/api/v1/pipeline/load")
    backend = _backend(client25)
    calls_before = backend.load_calls

    assert client25.post(
        "/api/v1/pipeline/load", json={"base_model": LTX25_ID}
    ).status_code == 422

    assert backend.load_calls == calls_before
    assert client25.get("/api/v1/status").json()["base_model"] == "LTX23"
    assert client25.get("/api/v1/models").json()["active_base_model"] == "LTX23"
    assert client25.app_context.pipeline_manager.state == "ready"


def test_the_ruling_runs_for_a_named_model_on_the_same_base(client25, tmp_path):
    """A 2.5 file dropped into the CURRENT base model's scan directory is
    refused just the same — the KV, not the folder, decides."""
    _write_gguf(
        tmp_path / "models" / "LTX23" / "Weights" / "smuggled.gguf",
        **{"general.architecture": "ltxv", "model_version": "2.5.0"},
    )
    r = client25.post(
        "/api/v1/pipeline/load", json={"models": {"transformer": "smuggled"}}
    )
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "MODEL_INCOMPATIBLE"


# --------------------------------------------------------------------------- #
# the loading guard (409) and its deliberate exception
# --------------------------------------------------------------------------- #

def _pin_loading(client) -> None:
    """Park the manager in the state a real in-flight load spends minutes in.

    Set directly rather than by stalling the mock backend: the guard is a pure
    state test, and a thread held open across a TestClient request is a far
    less readable way to reach the same line.
    """
    pm = client.app_context.pipeline_manager
    pm.state = pm.STATE_LOADING


def test_generate_while_loading_is_409_before_a_job_is_ever_created(client23):
    """The synchronous guard in api/generate.py: a load in flight must refuse
    BEFORE a job record exists, not 202 the request and fail it later inside
    the job thread."""
    _pin_loading(client23)
    payload = {
        "prompt": "A red ball rolling on a white floor",
        "width": 384, "height": 256, "num_frames": 17,
        "num_inference_steps": 8, "guidance_scale": 1.0, "seed": 42,
        "pipeline": "distilled",
    }
    r = client23.post("/api/v1/generate", json=payload)
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "PIPELINE_LOADING"
    assert client23.get("/api/v1/jobs").json() == []


def test_generate_chain_while_loading_is_409_before_a_job_is_ever_created(client23):
    """Same synchronous guard in api/generate_chain.py."""
    _pin_loading(client23)
    payload = {
        "prompt": "a serene mountain lake at dawn",
        "width": 384,
        "height": 256,
        "frame_rate": 24.0,
        "num_inference_steps": 8,
        "guidance_scale": 1.0,
        "seed": 123,
        "pipeline": "distilled",
        "overlap_frames": 2,
        "overlap_strength": 0.5,
        "clips": [{"num_frames": 25}, {"num_frames": 25}],
    }
    r = client23.post("/api/v1/generate/chain", json=payload)
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "PIPELINE_LOADING"
    assert client23.get("/api/v1/jobs").json() == []


def test_a_second_load_while_loading_is_409(client23):
    _pin_loading(client23)
    r = client23.post("/api/v1/pipeline/load")
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "PIPELINE_LOADING"


def test_a_swap_while_loading_is_409(client23):
    client23.post("/api/v1/pipeline/load")  # loaded -> the reload path
    _pin_loading(client23)
    r = client23.post("/api/v1/pipeline/load", json={"base_model": LTX25_ID})
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "PIPELINE_LOADING"


def test_unload_while_loading_is_409(client23):
    """Unload goes through the same guard as load/reload (§1-36): letting it
    through mid-load would flip the state to "unloaded" and reopen the 409
    for a second, overlapping load. The state is left alone."""
    _pin_loading(client23)
    r = client23.post("/api/v1/pipeline/unload")
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "PIPELINE_LOADING"
    assert client23.app_context.pipeline_manager.state == "loading"


def test_auto_load_during_a_load_fails_the_job_readably(client23):
    """Auto-load-on-generate goes through the same guard, where the 409 is
    re-wrapped as GENERATION_FAILED — the operator must still be able to read
    WHY out of the job record.

    This is the LAST LINE OF DEFENSE behind the synchronous 409 in
    api/generate.py (see test_generate_while_loading_is_409_before_a_job_is_ever_created
    above): it must keep working even though the API layer now refuses the
    request before a job ever exists. Reached directly through
    ``job_store.create`` + ``pipeline_manager.run_job`` (bypassing HTTP, and
    therefore the new synchronous guard) rather than through
    ``POST /generate``, which now returns 409 before creating a job — the same
    pattern as tests/test_smoke.py's ``test_run_job_honours_cancel_before_dispatch``.
    """
    from api.models import GenerateRequest, JobStatus

    _pin_loading(client23)
    ctx = client23.app_context
    request = GenerateRequest(
        prompt="A red ball rolling on a white floor",
        width=384, height=256, num_frames=17,
        num_inference_steps=8, guidance_scale=1.0, seed=42,
        pipeline="distilled",
    )
    job = ctx.job_store.create(request)

    ctx.pipeline_manager.run_job(job)

    assert job.status == JobStatus.failed
    assert "GENERATION_FAILED" in job.error
    assert "読み込み中" in job.error


@pytest.mark.parametrize(
    "path,clips",
    [
        ("/api/v1/generate", {"num_frames": 17}),
        ("/api/v1/generate/chain", {"clips": [{"num_frames": 25}, {"num_frames": 25}]}),
    ],
    ids=["single", "chain"],
)
@pytest.mark.parametrize(
    "auto_load,reason",
    [(True, "the worker refused to start"), (False, "auto_load_on_generate is disabled")],
    ids=["load-raises", "auto-load-off"],
)
def test_a_failed_auto_load_leaves_its_reason_on_the_job(
    client23, monkeypatch, path, clips, auto_load, reason
):
    """PIPELINE_LOAD_FAILED keeps its reason in ``detail``; the job's ``error``
    shows it for a single generate and for a chain."""
    ctx = client23.app_context
    monkeypatch.setattr(ctx.pipeline_manager.runner, "load", _fail)
    monkeypatch.setattr(ctx.config.model, "auto_load_on_generate", auto_load)
    r = client23.post(path, json={
        "prompt": "A red ball rolling on a white floor",
        "width": 384, "height": 256, "seed": 42, **clips,
    })
    assert r.status_code == 202, r.text
    job = client23.get(f"/api/v1/jobs/{r.json()['job_id']}").json()
    assert job["status"] == "failed", job
    assert job["error"].startswith("GENERATION_FAILED:"), job["error"]
    assert f"Failed to load the pipeline: {reason}" in job["error"]


# --------------------------------------------------------------------------- #
# GET /status
# --------------------------------------------------------------------------- #

def test_status_publishes_state_and_base_model(client23):
    status = client23.get("/api/v1/status").json()
    assert status["state"] == "unloaded"
    assert status["base_model"] == "LTX23"

    client23.post("/api/v1/pipeline/load")
    assert client23.get("/api/v1/status").json()["state"] == "ready"

    # A selection survives an unload; only the LOAD state changes.
    client23.post("/api/v1/pipeline/load", json={"base_model": LTX25_ID})
    client23.post("/api/v1/pipeline/unload")
    status = client23.get("/api/v1/status").json()
    assert status["state"] == "unloaded"
    assert status["base_model"] == LTX25_ID
