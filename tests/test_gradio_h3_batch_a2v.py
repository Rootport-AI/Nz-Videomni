"""MiniMax H3 catch-up, stage 2: the batch A2V on the ``POST /generate`` route.

On a base model whose constraints carry ``source_audio`` (MiniMax H3) every
row goes to ``POST /generate`` -- the Generate tab's body plus
``source_audio`` -- sized on the served 17n+5 grid by ``h3_client_math``: the
operation panel's ``useBatchForm.ts`` / ``batchRunner.ts`` H3 branch
(expectations copied from ``useBatchForm.h3.test.ts``). The LTX chain route,
``gradio_ui.manifest`` and the MCP copies of it are unchanged.

MockTransport for the bodies; ``three_family_client`` for two rows run to the
end on the mock backend. No GPU.
"""

from __future__ import annotations

import json
import struct
import wave

import httpx
from PIL import Image

from gradio_ui import build_ui
from gradio_ui.api_client import ApiClient
from gradio_ui.batch import (
    BatchRunner,
    BatchSnapshot,
    _plan_rejudgement,
    generate_route,
    h3_row_judgment,
    prepare_batch_rows,
    scan_wav_folder_h3,
)
from gradio_ui.constraints import LTX_CONSTRAINTS, normalize_constraints
from gradio_ui.handlers import build_a2v_chain_payload
from gradio_ui.i18n import LABELS
from gradio_ui.manifest import (
    IMAGE_SHARED,
    STAT_DONE,
    STAT_SKIP,
    STAT_WAITING,
    BatchRow,
)

from test_gradio_h3_chain import _dep, _generate_lines, _lang_state, _live

_BASE = "http://testserver"
GRID = {"step": 17, "offset": 5, "min": 22, "max": 481}
H3 = normalize_constraints({
    "num_frames": GRID,
    "dimension_multiple": 32,
    "frame_rate": {"min": 24, "max": 24},
    "sampling": {
        "num_inference_steps": {"min": 1, "max": 50, "step": 1, "default": 20},
        "shift_video": {"min": 1, "max": 20, "step": 0.1, "default": 12},
        "shift_audio": {"min": 1, "max": 20, "step": 0.1, "default": 3},
    },
    "source_audio": {"strength": {"min": 0.0, "max": 1.0, "step": 0.05, "default": 0.5}},
})


def _wav(path, seconds: float, sr: int = 8000):
    n = int(round(seconds * sr))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(struct.pack("<%dh" % n, *[1000 if (i // 40) % 2 == 0 else -1000
                                                for i in range(n)]))
    return path


# ------------------------------------------------- row lengths on the grid ---


def test_row_lengths_and_the_over_cap_skip_match_the_panel():
    # useBatchForm.h3.test.ts: 5 s -> 107, 2 s -> 39, 30 s (720 frames) over 481.
    assert h3_row_judgment(5.0, 24, GRID, 481) == ("frames", 107)
    assert h3_row_judgment(2.0, 24, GRID, 481) == ("frames", 39)
    assert h3_row_judgment(30.0, 24, GRID, 481) == ("skip", "over-cap")
    # The over-cap line is min(Frames, the engine's ceiling): 15.5 s -> 362 on
    # the grid is under 481 but over a Frames of 345 ...
    assert h3_row_judgment(15.5, 24, GRID, 345) == ("skip", "over-cap")
    assert h3_row_judgment(15.5, 24, GRID, 481) == ("frames", 362)
    # ... and 19.9 s -> 464 is under a Frames of 481 but over a 409 ceiling.
    assert h3_row_judgment(19.9, 24, {**GRID, "max": 409}, 481) == ("skip", "over-cap")
    # An empty Frames box falls back to the hard cap.
    assert h3_row_judgment(5.0, 24, GRID, None) == ("frames", 107)
    for seconds in (1.0, 2.0, 5.0, 12.3, 19.0):
        kind, frames = h3_row_judgment(seconds, 24, GRID, 481)
        assert kind == "frames" and (frames - 5) % 17 == 0


def test_set_audios_scans_with_the_same_conventions_and_the_grid(tmp_path):
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()
    import os
    import time

    for i, (name, seconds) in enumerate((("a.wav", 5.0), ("b.wav", 2.0), ("c.wav", 30.0))):
        _wav(wav_dir / name, seconds)
        os.utime(wav_dir / name, (time.time() + i, time.time() + i))
    (wav_dir / "d.mp3").write_bytes(b"\x00" * 8)
    os.utime(wav_dir / "d.mp3", (time.time() + 9, time.time() + 9))
    rows = scan_wav_folder_h3(wav_dir, 24.0, GRID, max_frames=481)
    by = {r.wav: r for r in rows}
    assert (by["a.wav"].stat, by["a.wav"].frames, by["a.wav"].skip_reason) == (STAT_WAITING, 107, "")
    assert (by["b.wav"].stat, by["b.wav"].frames) == (STAT_WAITING, 39)
    assert (by["c.wav"].stat, by["c.wav"].skip_reason) == (STAT_SKIP, "over-cap")
    assert (by["d.mp3"].stat, by["d.mp3"].skip_reason) == (STAT_SKIP, "wav-only-alpha")
    assert [r.wav for r in rows] == ["a.wav", "b.wav", "c.wav", "d.mp3"]   # mtime order
    # The UI's "Set audios" takes the scope's grid.
    demo = build_ui(_BASE, api_key=None)
    out = demo.on_batch_set_audios(str(wav_dir), "", 512, 320, 24, 481, {}, "en",
                                   {"engine_family": "h3", "constraints": H3})
    rows = out[1]
    assert [(r.wav, r.stat, r.frames) for r in rows if r.stat == STAT_WAITING] == [
        ("a.wav", STAT_WAITING, 107), ("b.wav", STAT_WAITING, 39)]


def test_the_start_rejudges_on_the_grid_and_ltx_keeps_its_arithmetic():
    rows = [BatchRow(queue=1, wav="a.wav", duration_s=5.0, frames=49),
            BatchRow(queue=2, wav="c.wav", duration_s=30.0, frames=0),
            BatchRow(queue=3, wav="d.mp3", duration_s=0.0, stat=STAT_SKIP,
                     skip_reason="wav-only-alpha")]
    h3 = BatchSnapshot(wav_dir="x", out_dir="y", constraints=H3, frame_rate=24.0, num_frames=481)
    plan = _plan_rejudgement(h3, rows)
    assert plan == {id(rows[0]): ("frames", 107), id(rows[1]): ("skip", "over-cap")}
    ltx = BatchSnapshot(wav_dir="x", out_dir="y", frame_rate=24.0, num_frames=481)
    assert generate_route(ltx) is False and generate_route(h3) is True
    assert _plan_rejudgement(ltx, rows)[id(rows[0])] == ("frames", 113)


# ------------------------------------------------------------ the row body ---


def _runner_handler(captured: dict):
    counters = {"audio": 0, "image": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        for kind in counters:
            if path.endswith(f"/upload/{kind}"):
                counters[kind] += 1
                return httpx.Response(200, json={f"{kind}_id": f"{kind[:3]}-{counters[kind]}"})
        if path.endswith("/generate") or path.endswith("/generate/chain"):
            captured.setdefault("sends", []).append((path, json.loads(request.content)))
            return httpx.Response(202, json={"job_id": f"job-{len(captured['sends'])}"})
        if path.endswith("/video"):
            return httpx.Response(200, content=b"mp4")
        if "/jobs/" in path:
            return httpx.Response(200, json={"status": "completed"})
        return httpx.Response(404, json={})

    return handler


def _run_rows(tmp_path, snapshot_kw, rows):
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    img_dir = tmp_path / "pics"
    img_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48)).save(img_dir / "cover.png")
    for row in rows:
        _wav(wav_dir / row.wav, 5.0)
    snap = BatchSnapshot(**{
        "wav_dir": str(wav_dir), "out_dir": str(tmp_path / "out"),
        "img_dir": str(img_dir), "prompt_common": "base", "negative": "",
        "prompt_mode": "add", "width": 512, "height": 320, "crop_output": None,
        "frame_rate": 24.0, "seed": 1, "poll_interval": 0.0, "poll_timeout_s": 30.0,
        **snapshot_kw})
    assert prepare_batch_rows(rows, snap.prompt_common, snap.prompt_mode, ()) is None
    captured: dict = {}
    api = ApiClient(_BASE, client=httpx.Client(transport=httpx.MockTransport(
        _runner_handler(captured))))
    started, _ = BatchRunner().start(snap, rows, api, sync=True)
    assert started is True
    return captured


H3_KW = dict(constraints=H3, num_inference_steps=20, shift_video=12.0, shift_audio=3.0,
             source_audio_strength=0.65)


def test_an_h3_row_is_the_generate_tabs_body_plus_source_audio(tmp_path):
    rows = [BatchRow(queue=1, wav="a.wav", duration_s=5.0, image="cover.png", frames=107)]
    captured = _run_rows(tmp_path, H3_KW, rows)
    (path, body), = captured["sends"]
    assert path == "/api/v1/generate"
    # useBatchForm.h3.test.ts' send: num_frames 107, source_audio
    # {audio_id, strength 0.65}, the row image at frame 0 without strength,
    # the three sampling values, no clips -- plus the five keys the Gradio
    # single body always carries at the server's defaults.
    panel = {"prompt": "base", "width": 512, "height": 320, "num_frames": 107,
             "frame_rate": 24, "seed": 1,
             "num_inference_steps": 20, "shift_video": 12, "shift_audio": 3,
             "conditioning_images": [{"image_id": "ima-1", "frame_idx": 0}],
             "source_audio": {"audio_id": "aud-1", "strength": 0.65}}
    assert body == {**panel, "negative_prompt": "", "crop_output": None,
                    "guidance_scale": 1.0, "pipeline": "distilled"}
    assert "clips" not in body
    from api.models import GenerateRequest

    assert (GenerateRequest.model_validate(body).model_dump()
            == GenerateRequest.model_validate(panel).model_dump())
    assert rows[0].stat == STAT_DONE


def test_pi_h3_rows_carry_the_choice_and_no_sampling(tmp_path):
    locked = dict(H3, pi_h3={"4steps": {"num_inference_steps": 4, "shift_video": 12.0,
                                        "shift_audio": 3.0}})
    rows = [BatchRow(queue=1, wav="a.wav", duration_s=5.0, image="cover.png", frames=107)]
    captured = _run_rows(tmp_path, {**H3_KW, "constraints": locked, "pi_h3": "4steps"}, rows)
    (_path, body), = captured["sends"]
    assert body["pi_h3"] == "4steps"
    assert not {"num_inference_steps", "shift_video", "shift_audio"} & set(body)


def test_the_settings_values_are_frozen_into_every_row(tmp_path):
    rows = [BatchRow(queue=i, wav=f"{c}.wav", duration_s=5.0, image="cover.png", frames=107)
            for i, c in enumerate("ab", start=1)]
    captured = _run_rows(tmp_path, {
        **H3_KW, "vram16_mode": False, "sol_vae": True, "spark_h3": True,
        "spark_h3_ratio_percent": 15, "spark_h3_full_steps": 1,
        "keep_reference_latents": True, "keep_text_conditioning": True,
        "te_combined_read": True, "nag_enabled": True, "neg_method": "vsf",
        "negative": "blurry"}, rows)
    assert len(captured["sends"]) == 2
    for path, body in captured["sends"]:
        assert path == "/api/v1/generate"
        assert body["vram16_mode"] is False and body["sol_vae"] is True
        assert (body["spark_h3"], body["spark_h3_topk_ratio"], body["spark_h3_full_steps"]) == (
            True, 0.15, 1)
        assert body["keep_reference_latents"] is True
        assert body["keep_text_conditioning"] is True and body["te_combined_read"] is True
        assert (body["nag_enabled"], body["neg_method"], body["negative_prompt"]) == (
            True, "vsf", "blurry")
        assert body["source_audio"]["strength"] == 0.65
        assert "chunked_upsample" not in body and "stage2_window" not in body


def test_shared_rows_send_the_shared_keyframes_without_strength(tmp_path):
    img = tmp_path / "shared.png"
    Image.new("RGB", (64, 48)).save(img)
    rows = [BatchRow(queue=1, wav="a.wav", duration_s=5.0, image=IMAGE_SHARED, frames=107)]
    captured = _run_rows(tmp_path, {**H3_KW, "shared_images": [(str(img), 0, 0.8)]}, rows)
    (_path, body), = captured["sends"]
    assert body["conditioning_images"] == [{"image_id": "ima-1", "frame_idx": 0}]


def test_ltx_rows_keep_the_chain_route_and_take_only_the_conditioning_cache(tmp_path):
    rows = [BatchRow(queue=1, wav="a.wav", duration_s=5.0, image="cover.png", frames=113)]
    captured = _run_rows(tmp_path, {"keep_text_conditioning": True,
                                    "keep_reference_latents": True,
                                    "te_combined_read": True}, rows)
    (path, body), = captured["sends"]
    assert path == "/api/v1/generate/chain"
    expected = build_a2v_chain_payload(
        audio_id="aud-1", num_frames=113, prompt="base", negative_prompt="",
        width=512, height=320, crop_output=None, frame_rate=24.0, seed=1,
        conditioning_images=[{"image_id": "ima-1", "frame_idx": 0, "strength": 0.8}],
        loras=[], chunked_upsample=True)
    assert body == {**expected, "keep_text_conditioning": True}
    assert list(body)[-1] == "keep_text_conditioning"
    # Off: the chain body as it always was.
    rows = [BatchRow(queue=1, wav="a.wav", duration_s=5.0, image="cover.png", frames=113)]
    captured = _run_rows(tmp_path / "off", {}, rows)
    (_path, body), = captured["sends"]
    assert body == expected


# ------------------------------------------------------------- the dispatch ---


def _dispatch_args(width, scope, rows, wav_dir):
    return [
        "base", "", width, 320, False, 0, 0, 481, 24.0, 1, "__none__", 1.0, 1.0, 1.0, None, {},
        "en", 1.0, 60.0, None, True, rows, wav_dir, "auto", "", "add", "", True, scope,
        20, 12.0, 3.0, False, "sol", True, 15, 1,
        0.65, {"transformer_role": None, "transformer_quant_class": None},
        False, None, None, None, True, True, True,
        False, False, True,     # the Dynamic Prompts checkboxes (stage 6), off
        False, 11.0, 2.5, 0.25, "vsf", 1.0, "sage", True, False, True, "default",
        False, True,
    ]


def test_dispatch_checks_the_size_on_the_h3_multiple_with_zero_calls(tmp_path):
    demo = build_ui(_BASE, api_key=None)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(200, json={})

    demo.api._client = httpx.Client(transport=httpx.MockTransport(handler))
    dep = next(d for d in demo.fns.values() if getattr(d.fn, "__name__", "") == "dispatch")
    rows = [BatchRow(queue=1, wav="a.wav", stat=STAT_WAITING, frames=107)]
    scope = {"engine_family": "h3", "constraints": H3}
    out = list(dep.fn(*_dispatch_args(500, scope, rows, str(tmp_path))))
    assert out == [(LABELS["en"]["msg_bad_dimension_rule"].format(m=32), "", None)]
    assert calls["n"] == 0


def test_dispatch_freezes_the_h3_settings_into_the_snapshot(tmp_path, monkeypatch):
    import gradio_ui.ui as ui_mod

    seen = []

    class FakeRunner:
        state = "idle"

        def start(self, snapshot, rows, api):
            seen.append(snapshot)
            return False, "batch already running"

    monkeypatch.setattr(ui_mod, "get_runner", lambda: FakeRunner())
    demo = build_ui(_BASE, api_key=None)
    dep = next(d for d in demo.fns.values() if getattr(d.fn, "__name__", "") == "dispatch")
    rows = [BatchRow(queue=1, wav="a.wav", stat=STAT_WAITING, frames=107)]
    scope = {"engine_family": "h3", "constraints": H3}
    # 544 is a multiple of 32 (and not of 64): accepted on H3.
    list(dep.fn(*_dispatch_args(544, scope, rows, str(tmp_path))))
    (snap,) = seen
    assert generate_route(snap) and snap.width == 544
    assert (snap.num_inference_steps, snap.shift_video, snap.shift_audio) == (20, 12.0, 3.0)
    assert (snap.vram16_mode, snap.pi_h3, snap.sol_vae) == (False, "off", True)
    assert (snap.spark_h3, snap.spark_h3_ratio_percent, snap.spark_h3_full_steps) == (True, 15, 1)
    assert snap.source_audio_strength == 0.65
    assert (snap.keep_reference_latents, snap.keep_text_conditioning,
            snap.te_combined_read) == (True, True, True)
    # LTX: the 64 check and the chain route, as before.
    seen.clear()
    ltx = {"engine_family": "ltx", "constraints": LTX_CONSTRAINTS}
    out = list(dep.fn(*_dispatch_args(544, ltx, rows, str(tmp_path))))
    assert out == [(LABELS["en"]["msg_bad_dimension"], "", None)] and seen == []
    list(dep.fn(*_dispatch_args(512, ltx, rows, str(tmp_path))))
    assert generate_route(seen[0]) is False


def _maxdur_line(demo):
    """The "max duration" line and what it follows: width, height, fps, config,
    scope, language, engine State and the six acceleration controls (the batch
    scan writes the same line from the same values)."""
    scan = _dep(demo, "on_batch_set_audios")
    _wavs, _images, width, height, fps, _frames, config, lang, scope, *rest = scan.inputs
    return list(scan.outputs)[3], [width, height, fps, config, scope, lang, *rest]


def test_set_audios_is_wired_with_the_scope_last():
    import gradio as gr

    demo = build_ui(_BASE, api_key=None)
    en = LABELS["en"]
    ins = list(_dep(demo, "on_batch_set_audios").inputs)
    engine_state = list(_dep(demo, "refresh_model_dropdowns").outputs)[5]
    # Tail: gen_scope_state, chain_engine_state, and the six acceleration
    # controls in effective_acceleration_fields() order.
    assert len(ins) == 16
    assert isinstance(ins[-8], gr.State) and ins[-8].value["engine_family"] == ""
    assert ins[-7] is engine_state          # shared chain_engine_state
    assert engine_state in _live(demo, _generate_lines(demo)[1])[0].inputs
    assert [c.label for c in ins[-6:]] == [
        en["accel_lbl_attention"], en["accel_lbl_prefetch"], en["accel_lbl_keep_resident"],
        en["accel_lbl_fused_dequant"], en["accel_lbl_vae"],
        en["accel_lbl_keep_resident_embeddings"]]


def test_set_audios_drops_the_row_selection_unless_a_run_refuses_it(tmp_path, monkeypatch):
    import gradio as gr

    import gradio_ui.ui as ui_mod

    demo = build_ui(_BASE, api_key=None)
    set_audios, select = (next(d for d in demo.fns.values()
                               if getattr(d.fn, "__name__", "") == name)
                          for name in ("on_batch_set_audios", "on_batch_row_select"))
    row_index, _image, row_note = select.outputs
    assert list(set_audios.outputs)[-2:] == [row_index, row_note]

    runner = BatchRunner()
    monkeypatch.setattr(ui_mod, "get_runner", lambda: runner)
    monkeypatch.setattr(gr, "Warning", lambda *a, **k: None)
    _wav(tmp_path / "a.wav", 2.0)
    for folder in (tmp_path, tmp_path / "missing"):
        index, note = set_audios.fn(str(folder), "", 512, 320, 24, 481, {}, "en")[-2:]
        assert (index, note["value"]) == (None, ""), folder
    monkeypatch.setattr(BatchRunner, "state", "running")
    assert set_audios.fn(str(tmp_path), "", 512, 320, 24, 481, {}, "en")[-2:] == (
        gr.update(), gr.update())


# ------------------------------------------- two rows to the end (mock app) ---


def test_two_h3_rows_run_to_the_end_on_the_mock_backend(three_family_client, tmp_path):
    r = three_family_client.post("/api/v1/pipeline/load", json={"base_model": "MiniMaxH3"})
    assert r.status_code == 200, r.text
    listing = three_family_client.get("/api/v1/models").json()
    served = normalize_constraints(next(b for b in listing["base_models"]
                                        if b["id"] == "MiniMaxH3")["constraints"])
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()
    for name in ("a.wav", "b.wav"):
        _wav(wav_dir / name, 2.0, sr=16000)
    img_dir = tmp_path / "pics"
    img_dir.mkdir()
    Image.new("RGB", (64, 48), (40, 120, 200)).save(img_dir / "cover.png")
    rows = scan_wav_folder_h3(wav_dir, 24.0, served["num_frames"], max_frames=481)
    assert [r.frames for r in rows] == [39, 39]
    for row in rows:
        row.image = "cover.png"
    snap = BatchSnapshot(wav_dir=str(wav_dir), out_dir=str(tmp_path / "out"),
                         img_dir=str(img_dir), prompt_common="a speaker", width=640,
                         height=384, frame_rate=24.0, seed=3, poll_interval=0.0,
                         poll_timeout_s=60.0, constraints=served,
                         num_inference_steps=4, shift_video=12.0, shift_audio=3.0,
                         source_audio_strength=0.65, keep_text_conditioning=True)
    assert prepare_batch_rows(rows, snap.prompt_common, snap.prompt_mode, ()) is None
    api = ApiClient(_BASE, client=three_family_client)
    started, _ = BatchRunner().start(snap, rows, api, sync=True)
    assert started is True
    assert [r.stat for r in rows] == [STAT_DONE, STAT_DONE], [r.error for r in rows]
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["a.mp4", "b.mp4"]
    out_dir = three_family_client.app_context.config.output_dir
    metas = [json.loads(p.read_text(encoding="utf-8"))
             for p in out_dir.glob("*/metadata.json")]
    a2v = [m["a2v"] for m in metas if "a2v" in m]
    assert len(a2v) == 2 and all(x["strength"] == 0.65 for x in a2v)



# --------------------------------- LTX's spill-free table stays LTX's (H3) ---

SPILL_CFG = {"limits": {
    "spill_free_frames": {"512x320": 49},
    "comfort_budgets": {
        "ltx": {"rows": [], "single_rows_budget": None},
        "h3": {"spatial_factor": 32, "temporal_factor": 8, "rows": [],
               "single_rows_budget": 219516},
    },
}}


def test_the_max_duration_line_leaves_out_ltx_spill_free_part_on_h3():
    from gradio_ui.ui import batch_maxdur_text

    head = LABELS["en"]["batch_maxdur"].format(frames=481, secs=481 / 24)
    # LTX (and an unknown family, before the first GET /models): as before.
    assert batch_maxdur_text(512, 320, 24, SPILL_CFG, "en", "ltx") == f"{head} — 512x320: 49f"
    assert batch_maxdur_text(512, 320, 24, SPILL_CFG, "en") == f"{head} — 512x320: 49f"
    # A rows-line family (MiniMax H3): the generic line only.
    assert batch_maxdur_text(512, 320, 24, SPILL_CFG, "en", "h3") == head


def test_set_audios_on_h3_shows_no_ltx_spill_warning(tmp_path, recwarn):
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()
    _wav(wav_dir / "a.wav", 5.0)          # 107 frames: over the LTX 512x320 entry (49)
    demo = build_ui(_BASE, api_key=None)
    h3 = {"engine_family": "h3", "constraints": H3}
    out = demo.on_batch_set_audios(str(wav_dir), "", 512, 320, 24, 481, SPILL_CFG, "en", h3)
    head = LABELS["en"]["batch_maxdur"].format(frames=481, secs=481 / 24)
    assert out[3]["value"] == head
    # The fixed text between the warning's first two placeholders.
    spill_head = LABELS["en"]["batch_warn_spill"].split("}")[1].split("{")[0]
    assert spill_head.strip()
    assert not [w for w in recwarn if spill_head in str(w.message)]
    # LTX, same folder and size: the warning and the spill part, as before.
    ltx = {"engine_family": "ltx", "constraints": LTX_CONSTRAINTS}
    out = demo.on_batch_set_audios(str(wav_dir), "", 512, 320, 24, 481, SPILL_CFG, "en", ltx)
    assert out[3]["value"] == f"{head} — 512x320: 49f"
    assert [w for w in recwarn if spill_head in str(w.message)]


def test_the_max_duration_line_follows_the_loaded_base_model():
    import gradio as gr

    demo = build_ui(_BASE, api_key=None)
    en = LABELS["en"]
    # ONE wiring, on all 13: width, height, frame_rate, config_state,
    # gen_scope_state, lang_state, chain_engine_state, and the six
    # acceleration controls.
    line, ins = _maxdur_line(demo)
    dep, call = _live(demo, line)
    assert len(ins) == 13
    assert [getattr(c, "elem_id", None) for c in ins[:2]] == ["gen_width", "gen_height"]
    assert ins[2].label == en["lbl_fps"]
    assert isinstance(ins[3], gr.State) and ins[3].value == {}          # config_state
    assert isinstance(ins[4], gr.State) and ins[4].value["engine_family"] == ""
    assert ins[5] is _lang_state(demo)
    assert ins[6] is list(_dep(demo, "refresh_model_dropdowns").outputs)[5]
    assert [c.label for c in ins[7:]] == [
        en["accel_lbl_attention"], en["accel_lbl_prefetch"], en["accel_lbl_keep_resident"],
        en["accel_lbl_fused_dequant"], en["accel_lbl_vae"],
        en["accel_lbl_keep_resident_embeddings"]]
    assert {(c._id, "change") for c in ins} <= set(dep.targets)
    # Without an engine State.
    values = (512, 320, 24, SPILL_CFG, {"engine_family": "h3", "constraints": H3}, "en", None)
    assert call(dict(zip(ins, values)))["value"] == LABELS["en"]["batch_maxdur"].format(
        frames=481, secs=481 / 24)


# --------------------- §3-280 (u): Batch A2V comfort-limit judgment (LTX) ---

_LTX_ALL_ON_REQ = {
    "attention_backend": "sage", "block_swap_prefetch": True,
    "keep_resident": True, "fused_gguf_dequant_kernel": True,
    "vae_mode": "prune_vaed",
}
_ACCEL_DEFAULTS = ("sage", True, False, True, "default", False)
_ACCEL_ALL_ON = ("sage", True, True, True, "prune_vaed", False)

COMFORT_CFG = {"limits": {
    "max_num_frames": 481,
    "spill_free_frames": {"512x320": 481, "960x576": 481, "1280x768": 273,
                          "1920x1088": 161, "2560x1472": 81},
    "single_comfort_token_budget": 44880,
    "comfort_budgets": {
        "ltx": {
            "spatial_factor": 32, "temporal_factor": 8,
            "single_rows_budget": None,
            "rows": [
                {"requires": {"weight_class": "4bit", **_LTX_ALL_ON_REQ},
                 "single_budget": 42840, "chain_budget": 42240},
                {"requires": {"weight_class": "8bit"},
                 "single_budget": 32640, "chain_budget": 32384},
            ],
        },
        "ltx25": {
            "spatial_factor": 32, "temporal_factor": 8,
            "single_rows_budget": None,
            "rows": [
                {"requires": {"weight_class": "4bit"},
                 "single_budget": 46920, "chain_budget": 46376},
            ],
        },
        "h3": {
            "spatial_factor": 32, "temporal_factor": 8, "rows": [],
            "single_rows_budget": 219516,
        },
    },
}}


def test_batch_comfort_row_matching_follows_accel_weight_class_and_availability(
    tmp_path, monkeypatch
):
    import gradio as gr
    from gradio_ui.ui import batch_maxdur_text

    shown: list[str] = []
    monkeypatch.setattr(gr, "Warning", lambda msg, *a, **k: shown.append(str(msg)))

    wav_dir_mid = tmp_path / "wavs_mid"
    wav_dir_mid.mkdir()
    _wav(wav_dir_mid / "mid.wav", 13.0)       # ~297-305f @24fps: > 273, <= 345
    wav_dir_long = tmp_path / "wavs_long"
    wav_dir_long.mkdir()
    _wav(wav_dir_long / "long.wav", 15.5)     # ~361-369f @24fps: > 345, <= 377

    demo = build_ui(_BASE, api_key=None)
    head = LABELS["en"]["batch_maxdur"].format(frames=481, secs=481 / 24)
    ltx_scope = {"engine_family": "ltx", "constraints": LTX_CONSTRAINTS}
    ltx25_scope = {"engine_family": "ltx25", "constraints": LTX_CONSTRAINTS}
    eng_4bit = {"engine_family": "ltx", "engine_label": "LTX 2.3",
                "weight_class": "4bit", "sage_available": None,
                "prefetch_available": None}

    cases = [
        # (wav_dir, scope, engine_state, accel, expected_thr, expect_warn)
        # 4bit defaults: no row match -> spill_free_frames fallback (273f) -> mid warns
        (wav_dir_mid, ltx_scope, eng_4bit, _ACCEL_DEFAULTS, 273, True),
        # 4bit all-on: matched row (345f) -> mid does NOT warn
        (wav_dir_mid, ltx_scope, eng_4bit, _ACCEL_ALL_ON, 345, False),
        # 4bit all-on with sage_available=False -> demoted to fallback (273f) -> mid warns
        (wav_dir_mid, ltx_scope, dict(eng_4bit, sage_available=False),
         _ACCEL_ALL_ON, 273, True),
        # 4bit all-on with prefetch_available=False -> demoted to fallback (273f) -> mid warns
        (wav_dir_mid, ltx_scope, dict(eng_4bit, prefetch_available=False),
         _ACCEL_ALL_ON, 273, True),
        # 8bit on defaults: unconditional 8bit row (265f) -> mid warns with 265f
        (wav_dir_mid, ltx_scope, dict(eng_4bit, weight_class="8bit"),
         _ACCEL_DEFAULTS, 265, True),
        # long wav: exceeds LTX 2.3 4bit all-on (345f), fits LTX 2.5 4bit (377f)
        (wav_dir_long, ltx_scope, eng_4bit, _ACCEL_ALL_ON, 345, True),
        (wav_dir_long, ltx25_scope,
         {"engine_family": "ltx25", "engine_label": "LTX 2.5",
          "weight_class": "4bit", "sage_available": None, "prefetch_available": None},
         _ACCEL_DEFAULTS, 377, False),
    ]
    for wav_dir, scope, eng, accel, expected_thr, expect_warn in cases:
        shown.clear()
        expected_line = f"{head} — 1280x768: {expected_thr}f"
        assert batch_maxdur_text(
            1280, 768, 24, COMFORT_CFG, "en", scope["engine_family"],
            engine_state=eng, accel_values=accel,
        ) == expected_line
        out = demo.on_batch_set_audios(
            str(wav_dir), "", 1280, 768, 24, 481, COMFORT_CFG, "en",
            scope, eng, *accel)
        assert out[3]["value"] == expected_line
        expected_warn = LABELS["en"]["batch_warn_spill"].format(
            n=1, res="1280x768", frames=expected_thr)
        if expect_warn:
            assert expected_warn in shown
        else:
            assert not any("comfortable limit" in m for m in shown)


def test_batch_comfort_non_table_resolution_links_display_and_warning(
    tmp_path, monkeypatch
):
    import gradio as gr
    from gradio_ui.ui import batch_maxdur_text

    shown: list[str] = []
    monkeypatch.setattr(gr, "Warning", lambda msg, *a, **k: shown.append(str(msg)))

    # 1344x768 is NOT a key in COMFORT_CFG["limits"]["spill_free_frames"]:
    #   - nearest-area fallback -> 1280x768's 273f
    #   - LTX 2.3 4bit all-on (42840 tokens / (42*24=1008 cells)) -> 329f
    assert "1344x768" not in COMFORT_CFG["limits"]["spill_free_frames"]

    wav_dir_mid = tmp_path / "wavs_mid"
    wav_dir_mid.mkdir()
    _wav(wav_dir_mid / "mid.wav", 13.0)       # > 273f, <= 329f
    wav_dir_long = tmp_path / "wavs_long"
    wav_dir_long.mkdir()
    _wav(wav_dir_long / "long.wav", 15.0)     # > 329f

    demo = build_ui(_BASE, api_key=None)
    head = LABELS["en"]["batch_maxdur"].format(frames=481, secs=481 / 24)
    ltx_scope = {"engine_family": "ltx", "constraints": LTX_CONSTRAINTS}
    eng_4bit = {"engine_family": "ltx", "engine_label": "LTX 2.3",
                "weight_class": "4bit", "sage_available": None,
                "prefetch_available": None}

    # 1) Nearest-area fallback path (defaults -> 273f): display and warning match.
    shown.clear()
    assert batch_maxdur_text(
        1344, 768, 24, COMFORT_CFG, "en", "ltx",
        engine_state=eng_4bit, accel_values=_ACCEL_DEFAULTS,
    ) == f"{head} — 1344x768: 273f"
    out = demo.on_batch_set_audios(
        str(wav_dir_mid), "", 1344, 768, 24, 481, COMFORT_CFG, "en",
        ltx_scope, eng_4bit, *_ACCEL_DEFAULTS)
    assert out[3]["value"] == f"{head} — 1344x768: 273f"
    assert LABELS["en"]["batch_warn_spill"].format(
        n=1, res="1344x768", frames=273) in shown

    # 2) comfort_budgets calculation path (all-on -> 329f): mid is safe, long warns.
    shown.clear()
    assert batch_maxdur_text(
        1344, 768, 24, COMFORT_CFG, "en", "ltx",
        engine_state=eng_4bit, accel_values=_ACCEL_ALL_ON,
    ) == f"{head} — 1344x768: 329f"
    out_ok = demo.on_batch_set_audios(
        str(wav_dir_mid), "", 1344, 768, 24, 481, COMFORT_CFG, "en",
        ltx_scope, eng_4bit, *_ACCEL_ALL_ON)
    assert out_ok[3]["value"] == f"{head} — 1344x768: 329f"
    assert not any("comfortable limit" in m for m in shown)

    shown.clear()
    out_over = demo.on_batch_set_audios(
        str(wav_dir_long), "", 1344, 768, 24, 481, COMFORT_CFG, "en",
        ltx_scope, eng_4bit, *_ACCEL_ALL_ON)
    assert out_over[3]["value"] == f"{head} — 1344x768: 329f"
    assert LABELS["en"]["batch_warn_spill"].format(
        n=1, res="1344x768", frames=329) in shown


def test_batch_maxdur_follows_language_and_config_and_stays_silent_on_h3(
    tmp_path, monkeypatch
):
    import gradio as gr

    shown: list[str] = []
    monkeypatch.setattr(gr, "Warning", lambda msg, *a, **k: shown.append(str(msg)))

    demo = build_ui(_BASE, api_key=None)
    line, ins = _maxdur_line(demo)
    _wiring, call = _live(demo, line)

    def maxdur(*values):
        return call(dict(zip(ins, values)))["value"]

    ltx_scope = {"engine_family": "ltx", "constraints": LTX_CONSTRAINTS}
    h3_scope = {"engine_family": "h3", "constraints": H3}
    eng_4bit = {"engine_family": "ltx", "engine_label": "LTX 2.3",
                "weight_class": "4bit", "sage_available": None,
                "prefetch_available": None}

    en_head = LABELS["en"]["batch_maxdur"].format(frames=481, secs=481 / 24)
    ja_head = LABELS["ja"]["batch_maxdur"].format(frames=481, secs=481 / 24)

    # Before /config arrives (config_state == {}): no threshold suffix.
    assert maxdur(1280, 768, 24, {}, ltx_scope, "en", eng_4bit, *_ACCEL_DEFAULTS) == en_head
    assert maxdur(1280, 768, 24, {}, ltx_scope, "ja", eng_4bit, *_ACCEL_DEFAULTS) == ja_head

    # Once config_state updates and the language is switched: follows both.
    assert maxdur(1280, 768, 24, COMFORT_CFG, ltx_scope, "en", eng_4bit,
                  *_ACCEL_ALL_ON) == f"{en_head} — 1280x768: 345f"
    assert maxdur(1280, 768, 24, COMFORT_CFG, ltx_scope, "ja", eng_4bit,
                  *_ACCEL_ALL_ON) == f"{ja_head} — 1280x768: 345f"

    # H3: never shows the LTX suffix or emits a spill warning in either language.
    assert maxdur(1280, 768, 24, COMFORT_CFG, h3_scope, "en", eng_4bit, *_ACCEL_ALL_ON) == en_head
    assert maxdur(1280, 768, 24, COMFORT_CFG, h3_scope, "ja", eng_4bit, *_ACCEL_ALL_ON) == ja_head

    wav_dir = tmp_path / "wavs_h3"
    wav_dir.mkdir()
    _wav(wav_dir / "long.wav", 15.5)
    out = demo.on_batch_set_audios(
        str(wav_dir), "", 1280, 768, 24, 481, COMFORT_CFG, "ja",
        h3_scope, eng_4bit, *_ACCEL_ALL_ON)
    assert out[3]["value"] == ja_head
    assert shown == []
