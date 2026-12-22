"""§1-36: while a load is in flight, unload is a 409 too — and no exit path of
``load``/``reload`` leaves the state stuck at "loading".

``PipelineManager.load``/``reload`` run the worker build OUTSIDE the lock, so
an unload that slipped through mid-load used to flip the state to "unloaded"
and let a second load past the 409 into an overlapping worker build. Unload
was kept outside the guard only as the way out of a stuck "loading"; the
``finally`` in ``load``/``reload`` removes that stuck state, so one rule now
covers every lifecycle call.
"""

from __future__ import annotations

import threading

import pytest

from api.errors import APIError
from api.models import GenerateRequest


class _Interrupted(KeyboardInterrupt):
    """A BaseException that ``except Exception`` does not see."""


def _stall_runner_load(monkeypatch, pm):
    """Make ``runner.load`` wait on a gate; return (entered, gate, calls)."""
    entered = threading.Event()
    gate = threading.Event()
    calls: list[int] = []
    orig = pm.runner.load

    def slow_load(*a, **k):
        calls.append(1)
        entered.set()
        gate.wait(5)
        return orig(*a, **k)

    monkeypatch.setattr(pm.runner, "load", slow_load)
    return entered, gate, calls


def test_unload_during_load_is_rejected_and_the_load_finishes(client, monkeypatch):
    pm = client.app_context.pipeline_manager
    pm.unload()
    assert pm.state == pm.STATE_UNLOADED
    entered, gate, calls = _stall_runner_load(monkeypatch, pm)

    t = threading.Thread(target=pm.load)
    t.start()
    try:
        assert entered.wait(5)
        assert pm.state == pm.STATE_LOADING
        with pytest.raises(APIError) as unload_exc:
            pm.unload()
        assert unload_exc.value.status_code == 409
        assert unload_exc.value.code == "PIPELINE_LOADING"
        assert pm.state == pm.STATE_LOADING
        # The guard stayed closed, so a second load is still refused.
        with pytest.raises(APIError) as load_exc:
            pm.load()
        assert load_exc.value.code == "PIPELINE_LOADING"
    finally:
        gate.set()
        t.join(5)
    assert not t.is_alive()
    assert calls == [1]
    assert pm.state == pm.STATE_READY


def test_http_unload_during_load_is_409(client, monkeypatch):
    pm = client.app_context.pipeline_manager
    client.post("/api/v1/pipeline/unload")
    entered, gate, _calls = _stall_runner_load(monkeypatch, pm)

    t = threading.Thread(target=pm.load)
    t.start()
    try:
        assert entered.wait(5)
        r = client.post("/api/v1/pipeline/unload")
        assert r.status_code == 409
        assert r.json()["error"]["code"] == "PIPELINE_LOADING"
        assert client.get("/api/v1/status").json()["state"] == "loading"
    finally:
        gate.set()
        t.join(5)
    assert client.get("/api/v1/status").json()["state"] == "ready"
    assert client.post("/api/v1/pipeline/unload").status_code == 200


def _interrupt_after_start(monkeypatch, runner):
    """Make ``runner.load`` start the worker and THEN raise a BaseException
    (a half-started worker: ``runner.loaded`` is already true); record every
    ``runner.unload`` call. Return the list of unload calls."""
    orig_load = runner.load
    orig_unload = runner.unload
    unloads: list[int] = []

    def half_load(*a, **k):
        orig_load(*a, **k)
        assert runner.loaded
        raise _Interrupted()

    def recording_unload():
        unloads.append(1)
        orig_unload()

    monkeypatch.setattr(runner, "load", half_load)
    monkeypatch.setattr(runner, "unload", recording_unload)
    return unloads


def _count_runner_loads(monkeypatch, runner):
    """Wrap ``runner.load`` to count calls (to see the next load really
    reaches the runner instead of early-returning on a stale worker)."""
    orig_load = runner.load
    calls: list[int] = []

    def counting_load(*a, **k):
        calls.append(1)
        return orig_load(*a, **k)

    monkeypatch.setattr(runner, "load", counting_load)
    return calls


def test_load_never_leaves_loading_behind_on_a_base_exception(client, monkeypatch):
    """A BaseException gets the same cleanup as ``except Exception``: the
    half-started worker is stopped, so the next load rebuilds it instead of
    adopting it as "ready"."""
    pm = client.app_context.pipeline_manager
    pm.unload()
    unloads = _interrupt_after_start(monkeypatch, pm.runner)
    with pytest.raises(_Interrupted):
        pm.load()
    assert unloads, "the half-started worker must be stopped"
    assert pm.state == "unloaded"
    assert not pm.runner.loaded
    # Not locked out, and not an early return: the next load reaches the runner.
    monkeypatch.undo()
    calls = _count_runner_loads(monkeypatch, pm.runner)
    pm.load()
    assert calls == [1]
    assert pm.state == pm.STATE_READY


def test_reload_never_leaves_loading_behind_on_a_base_exception(client, monkeypatch):
    pm = client.app_context.pipeline_manager
    pm.load()
    unloads = _interrupt_after_start(monkeypatch, pm.runner)
    with pytest.raises(_Interrupted):
        pm.reload(selection={}, active_names={})
    assert unloads
    assert pm.state == "unloaded"
    assert not pm.runner.loaded
    monkeypatch.undo()
    calls = _count_runner_loads(monkeypatch, pm.runner)
    pm.load()
    assert calls == [1]
    assert pm.state == pm.STATE_READY


@pytest.fixture()
def client_two_bases(tmp_path):
    """Two runnable base models (LTX23 and a second 2.3 install named LTX25)."""
    from fastapi.testclient import TestClient

    from test_base_model_axis import _build

    app = _build(tmp_path, second_version="2.3.0")
    with TestClient(app) as c:
        c.app_context = app.state.context  # type: ignore[attr-defined]
        yield c


def test_reload_rolls_the_base_model_back_on_a_base_exception(
    client_two_bases, monkeypatch
):
    from test_base_model_axis import LTX25_ID

    pm = client_two_bases.app_context.pipeline_manager
    pm.load()
    assert pm.active_base_model == "LTX23"
    unloads = _interrupt_after_start(monkeypatch, pm.runner)
    with pytest.raises(_Interrupted):
        pm.reload(selection={}, active_names={}, base_model=LTX25_ID)
    assert unloads
    assert pm.state == "unloaded"
    assert not pm.runner.loaded
    # ``_restore_base_model`` ran: the manager and the runner are back on LTX23.
    assert pm.active_base_model == "LTX23"
    assert pm.runner.descriptor.id == "LTX23"
    monkeypatch.undo()
    calls = _count_runner_loads(monkeypatch, pm.runner)
    pm.load()
    assert calls == [1]
    assert pm.state == pm.STATE_READY
    assert pm.active_base_model == "LTX23"


def _fail(*_a, **_k):
    raise RuntimeError("boom")


def test_load_failure_still_ends_unloaded_via_cleanup(client, monkeypatch):
    """The ordinary failure path is unchanged: ``_cleanup_after_error`` leaves
    UNLOADED exactly once, and the ``finally`` has nothing to override."""
    pm = client.app_context.pipeline_manager
    pm.unload()
    cleanups: list[int] = []
    orig_cleanup = pm._cleanup_after_error

    def counting_cleanup():
        cleanups.append(1)
        orig_cleanup()

    monkeypatch.setattr(pm, "_cleanup_after_error", counting_cleanup)
    monkeypatch.setattr(pm.runner, "load", _fail)
    with pytest.raises(APIError) as exc:
        pm.load()
    assert exc.value.code == "PIPELINE_LOAD_FAILED"
    assert pm.state == pm.STATE_UNLOADED
    assert cleanups == [1]


def test_reload_failure_still_ends_unloaded_via_cleanup(client, monkeypatch):
    pm = client.app_context.pipeline_manager
    pm.load()
    cleanups: list[int] = []
    orig_cleanup = pm._cleanup_after_error

    def counting_cleanup():
        cleanups.append(1)
        orig_cleanup()

    monkeypatch.setattr(pm, "_cleanup_after_error", counting_cleanup)
    monkeypatch.setattr(pm.runner, "load", _fail)
    with pytest.raises(APIError) as exc:
        pm.reload(selection={}, active_names={})
    assert exc.value.code == "PIPELINE_LOAD_FAILED"
    assert pm.state == pm.STATE_UNLOADED
    assert cleanups == [1]


def test_bodyless_load_is_409_job_busy_while_a_job_is_active(client, monkeypatch):
    """台帳 §3-280 (a): with a job queued, a load with no body or an empty
    body is 409 JOB_BUSY, like a load with a body and unload. The runner is
    not called and the state does not move; once the job is terminal the
    same requests load again."""
    ctx = client.app_context
    pm = ctx.pipeline_manager
    pm.unload()
    assert pm.state == pm.STATE_UNLOADED
    calls = _count_runner_loads(monkeypatch, pm.runner)
    job = ctx.job_store.create_if_idle(GenerateRequest(prompt="busy"))
    assert job is not None

    for kwargs in ({}, {"json": {}}):
        r = client.post("/api/v1/pipeline/load", **kwargs)
        assert r.status_code == 409, r.text
        assert r.json()["error"]["code"] == "JOB_BUSY"
    assert calls == []
    assert pm.state == pm.STATE_UNLOADED

    assert ctx.job_store.cancel_if_queued(job)
    for kwargs in ({}, {"json": {}}):
        r = client.post("/api/v1/pipeline/load", **kwargs)
        assert r.status_code == 200, r.text
    assert calls == [1]
    assert pm.state == pm.STATE_READY


# --------------------------------------------------------------------------- #
# §3-280 (p): terminal state is written LAST, after failure cleanup / post-load
# --------------------------------------------------------------------------- #


def _assert_all_lifecycle_calls_rejected_as_loading(pm) -> None:
    """Every lifecycle entry point answers 409 PIPELINE_LOADING and leaves
    ``pm.state`` at STATE_LOADING."""
    assert pm.state == pm.STATE_LOADING
    for call in (
        lambda: pm.load(),
        lambda: pm.reload(selection={}, active_names={}),
        lambda: pm.unload(),
        lambda: pm.reject_if_loading(),
    ):
        with pytest.raises(APIError) as exc:
            call()
        assert exc.value.status_code == 409
        assert exc.value.code == "PIPELINE_LOADING"
        assert pm.state == pm.STATE_LOADING


@pytest.mark.parametrize("op", ["load", "reload"])
def test_failure_cleanup_keeps_loading_guard_closed(client, monkeypatch, op):
    """While failure cleanup (``safe_memory_cleanup``) is still running after a
    failed ``load``/``reload``, ``pm.state`` stays ``STATE_LOADING`` (never
    transiently ``STATE_ERROR``) so concurrent calls all get 409
    ``PIPELINE_LOADING``. Once cleanup finishes, the caller receives
    ``PIPELINE_LOAD_FAILED``, ``pm.state`` becomes ``STATE_UNLOADED``, and a
    subsequent ``pm.load()`` succeeds."""
    import services.pipeline_manager as pm_mod

    pm = client.app_context.pipeline_manager
    if op == "load":
        pm.unload()
        assert pm.state == pm.STATE_UNLOADED
    else:
        pm.load()
        assert pm.state == pm.STATE_READY

    entered = threading.Event()
    gate = threading.Event()
    orig_cleanup = pm_mod.safe_memory_cleanup

    def gated_cleanup():
        entered.set()
        gate.wait(5)
        orig_cleanup()

    monkeypatch.setattr(pm.runner, "load", _fail)
    monkeypatch.setattr(pm_mod, "safe_memory_cleanup", gated_cleanup)

    raised: list[BaseException] = []

    def worker():
        try:
            if op == "load":
                pm.load()
            else:
                pm.reload(selection={}, active_names={})
        except BaseException as exc:
            raised.append(exc)

    t = threading.Thread(target=worker)
    t.start()
    try:
        assert entered.wait(5), "safe_memory_cleanup was never entered"
        _assert_all_lifecycle_calls_rejected_as_loading(pm)
    finally:
        gate.set()
        t.join(5)

    assert not t.is_alive()
    assert len(raised) == 1 and isinstance(raised[0], APIError)
    assert raised[0].code == "PIPELINE_LOAD_FAILED"
    assert pm.state == pm.STATE_UNLOADED
    assert not pm.runner.loaded

    monkeypatch.undo()
    calls = _count_runner_loads(monkeypatch, pm.runner)
    pm.load()
    assert calls == [1]
    assert pm.state == pm.STATE_READY
    assert pm.runner.loaded


def test_reload_initial_unload_runs_outside_lock_with_loading_guard_active(
    client, monkeypatch
):
    """``reload()`` releases ``_lock`` before its initial ``runner.unload()``,
    so concurrent calls immediately get 409 ``PIPELINE_LOADING`` instead of
    blocking behind the unload."""
    pm = client.app_context.pipeline_manager
    pm.load()
    assert pm.state == pm.STATE_READY

    entered = threading.Event()
    gate = threading.Event()
    orig_unload = pm.runner.unload

    def gated_unload():
        entered.set()
        gate.wait(5)
        orig_unload()

    monkeypatch.setattr(pm.runner, "unload", gated_unload)

    raised: list[BaseException] = []

    def worker():
        try:
            pm.reload(selection={}, active_names=dict(pm.active_models))
        except BaseException as exc:
            raised.append(exc)

    t = threading.Thread(target=worker)
    t.start()
    try:
        assert entered.wait(5), "runner.unload was never entered"
        _assert_all_lifecycle_calls_rejected_as_loading(pm)
        # All 4 calls returned 409 while the unload gate was still closed.
        assert not gate.is_set()
        assert t.is_alive()
    finally:
        gate.set()
        t.join(5)

    assert not t.is_alive()
    assert raised == []
    assert pm.state == pm.STATE_READY


@pytest.mark.parametrize("op", ["load", "reload"])
def test_post_load_processing_keeps_loading_guard_closed(client, monkeypatch, op):
    """While post-load steps (``_identify_transformer``) are still running
    after ``runner.load`` succeeded, ``pm.state`` stays ``STATE_LOADING`` so
    concurrent calls all get 409 ``PIPELINE_LOADING``. After release,
    ``pm.state`` becomes ``STATE_READY`` and ``active_models`` is updated."""
    pm = client.app_context.pipeline_manager
    if op == "load":
        pm.unload()
        assert pm.state == pm.STATE_UNLOADED
    else:
        pm.load()
        assert pm.state == pm.STATE_READY

    new_active = {**pm.active_models, "transformer": "alt"}
    entered = threading.Event()
    gate = threading.Event()
    orig_identify = pm._identify_transformer

    def gated_identify():
        entered.set()
        gate.wait(5)
        orig_identify()

    monkeypatch.setattr(pm, "_identify_transformer", gated_identify)

    raised: list[BaseException] = []

    def worker():
        try:
            if op == "load":
                pm.load(selection={}, active_names=new_active)
            else:
                pm.reload(selection={}, active_names=new_active)
        except BaseException as exc:
            raised.append(exc)

    t = threading.Thread(target=worker)
    t.start()
    try:
        assert entered.wait(5), "_identify_transformer was never entered"
        _assert_all_lifecycle_calls_rejected_as_loading(pm)
    finally:
        gate.set()
        t.join(5)

    assert not t.is_alive()
    assert raised == []
    assert pm.state == pm.STATE_READY
    assert pm.active_models == new_active


@pytest.mark.parametrize("op", ["load", "reload"])
@pytest.mark.parametrize("exc_cls", [RuntimeError, _Interrupted])
def test_post_load_exception_does_not_leave_state_stuck_loading(
    client, monkeypatch, op, exc_cls
):
    """Even if post-load processing raises ``RuntimeError`` or a
    ``BaseException`` (``_Interrupted``), the ``finally`` block transitions
    ``pm.state`` to ``STATE_READY`` rather than leaving it stuck at
    ``STATE_LOADING``."""
    pm = client.app_context.pipeline_manager
    if op == "load":
        pm.unload()
    else:
        pm.load()

    def failing_identify():
        raise exc_cls("post-load boom")

    monkeypatch.setattr(pm, "_identify_transformer", failing_identify)

    with pytest.raises(exc_cls):
        if op == "load":
            pm.load()
        else:
            pm.reload(selection={}, active_names=dict(pm.active_models))

    assert pm.runner.loaded
    assert pm.state == pm.STATE_READY
    pm.reject_if_loading()  # does not raise


@pytest.mark.parametrize("op", ["load", "reload"])
@pytest.mark.parametrize("mode", ["failure", "interrupted"])
def test_restore_base_model_failure_still_cleans_up_once_and_recovers(
    client_two_bases, monkeypatch, op, mode
):
    """When ``_restore_base_model`` itself raises on either a load failure or a
    ``_Interrupted`` base-exception abort, ``_cleanup_after_error`` still runs
    exactly once, leaving ``pm.state == STATE_UNLOADED``, and a subsequent
    ``pm.load()`` succeeds."""
    from test_base_model_axis import LTX25_ID

    pm = client_two_bases.app_context.pipeline_manager
    if op == "load":
        pm.unload()
        assert pm.state == pm.STATE_UNLOADED
    else:
        pm.load()
        assert pm.state == pm.STATE_READY
    assert pm.active_base_model == "LTX23"

    cleanups: list[int] = []
    orig_cleanup = pm._cleanup_after_error

    def counting_cleanup():
        cleanups.append(1)
        orig_cleanup()

    restore_calls: list[object] = []

    def failing_restore(rollback):
        restore_calls.append(rollback)
        raise RuntimeError("restore boom")

    monkeypatch.setattr(pm, "_cleanup_after_error", counting_cleanup)
    monkeypatch.setattr(pm, "_restore_base_model", failing_restore)

    if mode == "failure":
        monkeypatch.setattr(pm.runner, "load", _fail)
        with pytest.raises(APIError) as exc:
            if op == "load":
                pm.load(selection={}, active_names={}, base_model=LTX25_ID)
            else:
                pm.reload(selection={}, active_names={}, base_model=LTX25_ID)
        assert exc.value.code == "PIPELINE_LOAD_FAILED"
    else:
        _interrupt_after_start(monkeypatch, pm.runner)
        with pytest.raises(_Interrupted):
            if op == "load":
                pm.load(selection={}, active_names={}, base_model=LTX25_ID)
            else:
                pm.reload(selection={}, active_names={}, base_model=LTX25_ID)

    assert len(restore_calls) == 1
    assert restore_calls[0] is not None
    assert cleanups == [1]
    assert pm.state == pm.STATE_UNLOADED
    assert not pm.runner.loaded

    monkeypatch.undo()
    calls = _count_runner_loads(monkeypatch, pm.runner)
    pm.load()
    assert calls == [1]
    assert pm.state == pm.STATE_READY
    assert pm.runner.loaded
