"""MiniMax H3 catch-up, stage 5: the Gradio UI's Batch Chained (MiniMax H3).

``gradio_ui/h3_batch_chain.py`` scans the folders, plans the rows and runs
them on a thread with the operation panel's rules
(``webui/src/modes/batch-v2v-ref-long/``: ``scan.ts``, ``folderRules.ts``,
``rowModel.ts``, ``buildPayload.ts``, ``runner.ts``, ``startGuards.ts``);
``gradio_ui/h3_batch_chain_ui.py`` places and wires the accordion inside the
H3 chain tab. A row's body is the chain tab's body (``h3_chain``) with the
tab's material swapped for the row's.

Each expectation names the TypeScript test it is copied from (tests and line
numbers as of b485f614, before the panel's test cleanup of 2026-12-22).
MockTransport for the runner; ``three_family_client`` (the mock backend's real
routes, MiniMax H3 via ``POST /pipeline/load``) for two rows run to the end.
Every run here is ``sync=True`` (no thread outlives a test). No GPU.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import gradio as gr
import httpx
import pytest

import gradio_ui.batch as batch_module
from gradio_ui import build_ui
from gradio_ui.api_client import ApiClient
from gradio_ui.generation_shared import TAIL_LENGTH
from gradio_ui.h3_batch_chain import (
    H3_BATCH_FIELDS,
    JOIN_BODY,
    SKIP_NO_MATERIAL,
    ChainRow,
    H3BatchChainRunner,
    base_field,
    base_folder,
    derive_out_dir,
    empty_fields,
    files_of,
    frame_index_for_clip,
    list_folder,
    make_h3_batch_chain_scan,
    make_h3_batch_chain_start,
    natural_key,
    out_name_of,
    parse_ref_table,
    plan_rows,
    row_plan,
    scan_batch,
    split_batch_values,
)
from gradio_ui.h3_batch_chain_ui import (
    REF_TABLE_HEADERS,
    chain_rows_to_table,
    chain_summary_text,
    result_headers,
)
from gradio_ui.h3_chain import (
    H3_CHAIN_HEAD_FIELDS,
    H3_CHAIN_SLOT_FIELDS,
    build_h3_chain_payload,
    chain_uploads,
    plan_h3_chain,
)
from gradio_ui.i18n import LABELS
from gradio_ui.manifest import STAT_DONE, STAT_FAILED, STAT_SKIP, STAT_WAITING
from gradio_ui.presets import CHAIN_MAX_CLIPS
from test_engine_h3_adapter import _activate
from test_gradio_h3_chain import (
    ANCHOR_124,
    FL2VA,
    H3_SCOPE,
    LTX_SCOPE,
    _components_under,
    _dep,
    _form,
    _h3_scope,
    _png,
    _values,
)
from test_h3_ref_api import _make_mp4, _need_ffmpeg

_BASE = "http://testserver"
EN, JA = LABELS["en"], LABELS["ja"]

#: The panel's fallback upload lists (``single/defaultConfig.ts``), which
#: ``scan.test.ts`` scans with; the server's defaults are the same.
UPLOAD = {
    "max_image_size_mb": 20,
    "allowed_image_extensions": [".png", ".jpg", ".jpeg", ".webp"],
    "max_video_size_mb": 200,
    "allowed_video_extensions": [".mp4", ".mov", ".webm", ".mkv"],
    "max_audio_size_mb": 200,
    "allowed_audio_extensions": [".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg",
                                 ".mp4", ".mov", ".webm", ".mkv"],
}
CONFIG = {"upload": UPLOAD}


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00" * 16)
    return path


def _dir(path: Path, *names: str) -> Path:
    """A folder with ``names`` (16-byte files; ``.png`` files are real PNGs)."""
    path.mkdir(parents=True, exist_ok=True)
    for name in names:
        _png(path / name) if name.endswith(".png") else _touch(path / name)
    return path


def _ref(clip, kind, number, folder) -> list:
    return [str(clip), kind, str(number), str(folder)]


def _batch(start_dir="", *, table=(), out_dir="", joined=True, follow=True,
           config=CONFIG) -> list:
    """The batch's values after the chain tab's: H3_BATCH_FIELDS, then config."""
    return [str(start_dir), str(out_dir), joined, follow, [list(r) for r in table], config]


# --- the panel's test fixtures, as this module's scan dicts ---------------- #


def _files(path: str, names) -> list[dict]:
    return [{"name": n, "path": f"{path}\\{n}"} for n in names]


def _field(kind: str, slot: int, path: str, names) -> dict:
    return {"kind": kind, "slot": slot, "path": path, "files": _files(path, names)}


def _openings(path: str, names, kind: str = "video") -> list[dict]:
    return [{**f, "kind": kind} for f in _files(path, names)]


def _scan_of(source, frames, start_dir="D:\\src") -> dict:
    """``folderRules.test.ts``' ``scanOf``: a bare name in ``source`` is an
    opening video; ``frames`` lists every clip number's fields from clip 1
    (``[]`` for one without any), held sparse as ``scan_batch`` does."""
    src = [s if isinstance(s, dict) else _openings(start_dir, [s])[0] for s in source]
    return {"start_dir": start_dir, "source": src,
            "frames": {i: list(f) for i, f in enumerate(frames) if f},
            "frame_count": len(frames)}


# --- a MockTransport backend for the runner -------------------------------- #


class _Server:
    """Uploads answer ids numbered per store; a chain send is recorded and
    answered 202 (``busy`` 409s first); a job polls as ``status``; the video
    and the joined video are bytes naming the job; ``/join`` answers
    ``join_status`` (a status, or a callable of the job id)."""

    def __init__(self, *, busy=0, join_status=200, status="completed", fail_always=(),
                 fail_once=(), loras=("style-a",), on_poll=None):
        self.busy = busy
        self.join_status = join_status
        self.status = status
        self.fail_always = set(fail_always)
        self.fail_once = set(fail_once)
        self.loras = loras
        self.on_poll = on_poll
        self.attempts: list[tuple[str, str]] = []
        self.uploads: list[tuple[str, str]] = []
        self.sends: list[dict] = []
        self.joins: list[tuple[str, dict]] = []
        self.deletes: list[str] = []
        self.lora_reads = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        for store in ("image", "video", "audio"):
            if path.endswith(f"/upload/{store}"):
                found = re.search(rb'filename="([^"]+)"', request.read())
                name = found.group(1).decode() if found else ""
                self.attempts.append((store, name))
                if name in self.fail_always or name in self.fail_once:
                    self.fail_once.discard(name)
                    return httpx.Response(500, json={"error": {"code": "BOOM"}})
                self.uploads.append((store, name))
                n = sum(1 for s, _n in self.uploads if s == store)
                return httpx.Response(200, json={f"{store}_id": f"{store[:3]}-{n}"})
        if path.endswith("/loras"):
            self.lora_reads += 1
            return httpx.Response(200, json={"loras": [{"name": n} for n in self.loras]})
        if path.endswith("/generate/chain"):
            self.sends.append(json.loads(request.read()))
            if self.busy > 0:
                self.busy -= 1
                return httpx.Response(409, json={"error": {"code": "JOB_BUSY"}})
            return httpx.Response(202, json={"job_id": f"job-{len(self.sends)}"})
        found = re.search(r"/jobs/([^/]+)(/\w+)?$", path)
        if found:
            job_id, tail = found.group(1), found.group(2)
            if tail == "/join":
                self.joins.append((job_id, json.loads(request.read())))
                status = (self.join_status(job_id) if callable(self.join_status)
                          else self.join_status)
                return httpx.Response(status, json={"error": {"code": "JOIN_BROKE"}}
                                      if status != 200 else {"job_id": job_id})
            if tail == "/joined":
                return httpx.Response(200, content=f"joined {job_id}".encode())
            if tail == "/video":
                return httpx.Response(200, content=f"plain {job_id}".encode())
            if request.method == "DELETE":
                self.deletes.append(job_id)
                return httpx.Response(200, json={"cancel_requested": True})
            if self.on_poll is not None:
                self.on_poll(job_id)
            status = self.status(job_id) if callable(self.status) else self.status
            return httpx.Response(200, json={"status": status, "error": "the engine broke"})
        return httpx.Response(404, json={})

    def api(self) -> ApiClient:
        return ApiClient(_BASE, client=httpx.Client(transport=httpx.MockTransport(self.handler)))


def _start(server: _Server, batch: list, *, runner=None, **chain_kw):
    """Start with these values, run to the end (``sync=True``):
    ``(lines, rows)``."""
    fn = make_h3_batch_chain_start(server.api(), runner=runner or H3BatchChainRunner(),
                                   sync=True)
    lines, rows, lang = fn(*(_values(**chain_kw) + batch))
    assert lang == chain_kw.get("lang", "en")
    return lines, rows


def _row_body(form: dict, row: ChainRow, role=None) -> dict:
    """A row's body with each upload pair's id ``<kind>:<path>`` (the stage 3
    test's ``_body`` id scheme)."""
    plan = row_plan(plan_h3_chain(form), row, form["constraints"], role)
    ids = {pair: f"{pair[0]}:{pair[1]}" for pair in chain_uploads(plan)}
    return build_h3_chain_payload(form, plan, ids, prompt=form["prompt"], loras=[])


def _row(source_kind=None, source_path=None, refs=None, clips=2, queue=1, name="a.mp4"):
    refs = refs if refs is not None else [[] for _ in range(clips)]
    return ChainRow(queue=queue, name=name, source_kind=source_kind, source_path=source_path,
                    refs=refs, out_name=out_name_of(name))


# ------------------------------------------------------------------ 1. scan ---


def test_1_each_field_picks_up_its_kinds_formats_from_config(tmp_path):
    """scan.test.ts:58-85 (e.JPG in, d.txt out; Audio takes video containers),
    folderRules.test.ts:266-279 (each kind's list); a subfolder is not a file."""
    mix = _dir(tmp_path / "mix", "a.png", "b.mp4", "c.wav", "d.txt", "e.JPG")
    (mix / "f.png").mkdir()
    folders = [(1, "picture", 1, str(mix)), (1, "video", 1, str(mix)), (1, "audio", 1, str(mix))]
    scan = scan_batch(str(mix), folders, UPLOAD)
    assert [(f["name"], f["kind"]) for f in scan["source"]] == [
        ("a.png", "image"), ("b.mp4", "video"), ("e.JPG", "image")]
    pic, vid, aud = scan["frames"][0]
    assert (pic["kind"], pic["slot"], pic["path"]) == ("picture", 1, str(mix))
    assert [f["name"] for f in pic["files"]] == ["a.png", "e.JPG"]
    assert [f["name"] for f in vid["files"]] == ["b.mp4"]
    assert [f["name"] for f in aud["files"]] == ["b.mp4", "c.wav"]
    assert pic["files"][0]["path"] == str(mix / "a.png")
    # The served lists decide (folderRules.test.ts' uploadRuleOf lists).
    narrow = {"allowed_image_extensions": [".png"], "allowed_video_extensions": [".mp4"],
              "allowed_audio_extensions": [".wav", ".mp4"]}
    pic, vid, aud = scan_batch(str(mix), folders, narrow)["frames"][0]
    assert [f["name"] for f in pic["files"]] == ["a.png"]
    assert [f["name"] for f in aud["files"]] == ["b.mp4", "c.wav"]
    # No list served: nothing is picked up.
    assert scan_batch(str(mix), folders, None)["source"] == []


def test_1_natural_name_order(tmp_path):
    """scan.test.ts:87-92 and 118-131 (the start source is one order of both kinds)."""
    p = _dir(tmp_path / "p", "img10.png", "img2.png", "img1.png")
    assert [f["name"] for f in list_folder(str(p), [".png"])] == [
        "img1.png", "img2.png", "img10.png"]
    mix = _dir(tmp_path / "mix", "2.png", "10.mp4", "1.mp4", "3.jpg")
    scan = scan_batch(str(mix), [(1, "picture", 1, str(mix)), (1, "video", 1, str(mix))],
                      UPLOAD)
    assert [(f["name"], f["kind"]) for f in scan["source"]] == [
        ("1.mp4", "video"), ("2.png", "image"), ("3.jpg", "image"), ("10.mp4", "video")]
    pic, vid = scan["frames"][0]
    assert [f["name"] for f in pic["files"]] == ["2.png", "3.jpg"]
    assert [f["name"] for f in vid["files"]] == ["1.mp4", "10.mp4"]
    # Case is not a difference; the name breaks a tie.
    assert sorted(["B.png", "a.png", "A.png"], key=natural_key) == ["A.png", "a.png", "B.png"]
    # A symbol sorts before a digit (img.png first, as in the panel).
    q = _dir(tmp_path / "q", "img10.png", "img2.png", "img.png")
    assert [f["name"] for f in list_folder(str(q), [".png"])] == [
        "img.png", "img2.png", "img10.png"]


#: The panel's order: ``imageRows.ts``' ``compareByName``
#: (``a.localeCompare(b, "en", {numeric: true, sensitivity: "base"})``, then
#: the code units), run on Node.js v22.14.0 (ICU 76.1) over these names.
ICU_ORDER = [
    "「題」.png", "【告知】.png", "※注意.png", "～.png", "0.png", "１.png", "2.png", "10.png",
    "2026-12-17 take1.mp4", "2026-12-17 take10.mp4", "2026-12-17_take2.mp4", "a 1.mp4",
    "a_1.mp4", "a-1.mp4", "a.1.mp4", "a.mp4", "A.png", "a.png", "Ａ.png", "a1.mp4", "a10.mp4",
    "B.png", "b.PNG", "b.png", "cat.JPG", "cat.jpg", "cat.mov", "cat.mp4", "cat.png",
    "cat.webp", "clip 2.mp4", "clip_10.mp4", "Clip1.mp4", "clip2.mp4", "clip10.mp4", "e.png",
    "É.png", "é.png", "f.png", "img (2).png", "img 2.png", "img_2.png", "img-2.png",
    "img.png", "img(2).png", "img01.png", "img1.png", "img2.png", "IMG3.png", "img10.png",
    "shot_001.png", "shot_1.png", "shot_002.png", "shot_010.png", "shot-1.png", "x@.png",
    "x&.png", "x#.png", "x~.png", "x$.png", "ぁ.png", "あ.png", "ア.png", "ｱ.png", "い.png",
    "う.png", "ヴ.png", "か.png", "が.png", "カ.png", "ｶﾞ.png", "キャラクタ_2.png",
    "キャラクター.png", "キャラクタ1.png", "デー.png", "データ.png", "データ01.png",
    "データ1.png", "デア.png", "テスト 2.mp4", "テスト_2.mp4", "テスト（2）.mp4",
    "テスト(3).mp4", "テスト2.mp4", "デタ.png", "人々.png", "人1.png", "人生.png",
    "動画 1.mp4", "動画01.mp4", "動画2.mp4", "動画10.mp4", "漢字.png", "鈴木・田中.png",
    "鈴木.png", "鈴木1.png",
]


@pytest.mark.parametrize("seed", range(5))
def test_1_the_name_order_is_the_panels_icu_order(seed):
    import random

    names = random.Random(seed).sample(ICU_ORDER, len(ICU_ORDER))
    assert sorted(names, key=natural_key) == ICU_ORDER


@pytest.mark.skipif(os.name != "nt", reason="Windows' file attributes")
def test_1_hidden_and_system_files_are_not_listed(tmp_path):
    """BRIDGE_CONTRACT §4.16: no directories, hidden files or system files. A
    name starting with ``.`` is listed when it has an extension after it
    (``.png`` alone has none: the plug-in's ExtensionLower)."""
    import ctypes

    folder = tmp_path / "f"
    for name in ("a.png", "hidden.png", "system.png", ".dot.png", ".png", "B.PNG"):
        _touch(folder / name)
    (folder / "sub.png").mkdir()
    for name, attribute in (("hidden.png", 0x2), ("system.png", 0x4)):
        assert ctypes.windll.kernel32.SetFileAttributesW(str(folder / name), attribute)
    assert [f["name"] for f in list_folder(str(folder), [".png"])] == [
        ".dot.png", "a.png", "B.PNG"]


def test_1_a_large_clip_number_is_scanned_at_once(tmp_path):
    """The clip numbers are held sparse: a clip number of 10**9 lists one
    folder and plans the rows at once."""
    import time

    s = _dir(tmp_path / "s", "a.mp4")
    p = _dir(tmp_path / "p", "1.png")
    began = time.monotonic()
    entries, bad = parse_ref_table([_ref(10**9, "Picture", 1, p)])
    scan = scan_batch(str(s), entries, UPLOAD)
    rows = plan_rows(scan, 2, True)
    assert time.monotonic() - began < 5
    assert bad == [] and scan["frame_count"] == 10**9 and list(scan["frames"]) == [10**9 - 1]
    assert base_field(scan) == ("source",)
    assert len(rows) == 1 and rows[0].refs == [[], []]


def test_1_a_missing_folder_and_an_empty_one_list_nothing(tmp_path):
    """scan.test.ts:209-220."""
    p = _dir(tmp_path / "p", "notes.txt")
    scan = scan_batch(str(tmp_path / "nowhere"),
                      [(1, "picture", 1, str(p)), (1, "video", 1, str(tmp_path / "gone"))],
                      UPLOAD)
    assert scan["source"] == []
    assert [len(f["files"]) for f in scan["frames"][0]] == [0, 0]


def test_1_blank_paths_are_skipped_and_the_rest_trimmed(tmp_path):
    """scan.test.ts:222-229."""
    p = _dir(tmp_path / "p", "x.png")
    entries, bad = parse_ref_table([_ref(1, "Picture", 1, f"  {p}  "), _ref(2, "Picture", 1, " ")])
    assert bad == [] and entries == [(1, "picture", 1, str(p))]
    scan = scan_batch("  ", entries, UPLOAD)
    assert scan["start_dir"] == "" and scan["source"] == []
    assert scan["frames"][0][0]["path"] == str(p)
    assert len(scan["frames"]) == 1


# ------------------------------------------------- 2. the clip's folders ---


def test_2_a_clip_takes_its_own_folders_or_the_last_ones_while_following():
    """folderRules.test.ts:126-135."""
    assert frame_index_for_clip(2, True, 0) == 0
    assert frame_index_for_clip(2, True, 1) == 1
    assert frame_index_for_clip(2, True, 3) == 1
    assert frame_index_for_clip(2, False, 1) == 1
    assert frame_index_for_clip(2, False, 2) is None
    assert frame_index_for_clip(0, True, 0) is None


# ------------------------------------- 3. the base field and the row count ---


def test_3_the_field_with_the_most_files_is_the_base():
    """folderRules.test.ts:138-143."""
    scan = _scan_of(["a.mp4"], [[_field("picture", 1, "P1", ["1.png", "2.png"])]])
    assert base_field(scan) == ("ref", 0, "picture", 1)
    assert len(plan_rows(scan, 2, True)) == 2
    assert base_folder(scan) == "P1"


def test_3_a_tie_goes_to_the_start_source_then_picture_video_audio_then_the_next_clip():
    """folderRules.test.ts:145-159."""
    two = ["1", "2"]
    assert base_field(_scan_of(two, [[_field("picture", 1, "P1", two)]])) == ("source",)
    assert base_field(_scan_of([], [[_field("audio", 1, "A1", two), _field("video", 1, "V1", two),
                                     _field("picture", 2, "P2", two)]])) == (
        "ref", 0, "picture", 2)
    assert base_field(_scan_of([], [[_field("audio", 1, "A1", two),
                                     _field("video", 1, "V1", two)]])) == ("ref", 0, "video", 1)
    assert base_field(_scan_of([], [[_field("audio", 1, "A1", two)],
                                    [_field("picture", 1, "P", two)]])) == ("ref", 0, "audio", 1)


def test_3_every_clip_number_counts_whatever_the_clip_count():
    """folderRules.test.ts:161-165."""
    scan = _scan_of(["a"], [[_field("picture", 1, "P", ["1"])], [],
                            [_field("video", 1, "D:\\clip3", ["1", "2", "3"])]])
    assert base_field(scan) == ("ref", 2, "video", 1)
    assert len(plan_rows(scan, 2, True)) == 3


def test_3_a_mixed_start_source_is_one_field():
    """folderRules.test.ts:167-178."""
    source = (_openings("D:\\src", ["a.mp4"]) + _openings("D:\\src", ["b.png"], "image")
              + _openings("D:\\src", ["c.mp4"]))
    scan = _scan_of(source, [[_field("picture", 1, "P1", ["1.png", "2.png"])]])
    assert base_field(scan) == ("source",)
    rows = plan_rows(scan, 2, True)
    assert len(rows) == 3 and base_folder(scan) == "D:\\src"
    assert [r.out_name for r in rows] == ["a.mp4", "b.mp4", "c.mp4"]
    assert [r.source_kind for r in rows] == ["video", "image", "video"]


def test_3_every_field_empty_no_base_no_rows_and_the_empty_fields():
    """folderRules.test.ts:180-194."""
    scan = _scan_of([], [[_field("picture", 1, "P", [])]])
    assert base_field(scan) is None and base_folder(scan) is None
    assert plan_rows(scan, 2, True) == []
    scan = _scan_of([], [[_field("picture", 1, "P", []), _field("video", 1, "V", ["x"])]])
    assert empty_fields(scan) == [("source",), ("ref", 0, "picture", 1)]
    assert empty_fields({**scan, "start_dir": ""}) == [("ref", 0, "picture", 1)]
    assert files_of(scan, ("ref", 0, "video", 1))[0]["name"] == "x"


# ------------------------------------------- 4. output names and folder ---


def test_4_the_output_name_and_the_output_folder():
    """folderRules.test.ts:197-214."""
    scan = _scan_of(["clip.a.mov", "b.mp4"], [])
    assert [r.out_name for r in plan_rows(scan, 2, True)] == ["clip.a.mp4", "b.mp4"]
    scan = _scan_of(_openings("D:\\src", ["a.mp4"]) + _openings("D:\\src", ["a.png"], "image"), [])
    assert [r.out_name for r in plan_rows(scan, 2, True)] == ["a.mp4", "a.mp4"]
    assert derive_out_dir("D:\\work\\videos") == "D:\\work\\videos_out"
    assert derive_out_dir("D:\\work\\videos\\") == "D:\\work\\videos_out"
    assert derive_out_dir("videos") == "videos_out"


def test_4_the_same_name_is_saved_with_2_and_a_blank_output_folder_is_the_out_sibling(tmp_path):
    """folderRules.test.ts:204-214, runner.test.ts:394-399 (noClobber's _2)."""
    start = _dir(tmp_path / "src", "a.mp4", "a.png")
    server = _Server()
    lines, rows = _start(server, _batch(start, joined=False))
    out = tmp_path / "src_out"
    assert [r.stat for r in rows] == [STAT_DONE, STAT_DONE], [r.error for r in rows]
    assert [r.output for r in rows] == ["a.mp4", "a_2.mp4"]
    assert sorted(p.name for p in out.iterdir()) == ["a.mp4", "a_2.mp4"]
    # The folder it uses is shown (the panel's "Auto: <path>").
    assert lines[1] == EN["h3b_msg_out_dir_auto"].format(path=f"`{out}`")
    assert lines[-1] == EN["h3b_msg_started"].format(n=2) == "Batch started: 2 rows queued."


# ------------------------------------------- 5. the references of a row ---


def _standard_scan(source=None) -> dict:
    """rowModel.test.ts:68-80: clip 1 has Picture 1 (2 files) and Video 1
    (1 file), clip 2 has Picture 1 (2 files)."""
    source = source if source is not None else _openings("S", ["a.mp4", "b.mp4"])
    return _scan_of(source, [
        [_field("picture", 1, "P", ["1.png", "2.png"]), _field("video", 1, "V", ["v1.mp4"])],
        [_field("picture", 1, "Q", ["q1.png", "q2.png"])]], start_dir="S")


def test_5_each_folders_row_file_goes_to_its_kind_and_number():
    """rowModel.test.ts:98-134."""
    rows = plan_rows(_standard_scan(), 3, True)
    assert rows[0].refs[0] == [("picture", 1, "P\\1.png"), ("video", 1, "V\\v1.mp4")]
    # A folder without the row's file adds nothing.
    assert rows[1].refs[0] == [("picture", 1, "P\\2.png")]
    # Picture 2 is tag 2.
    scan = _scan_of([], [[_field("picture", 2, "P2", ["x.png"])]], start_dir="")
    assert plan_rows(scan, 1, True)[0].refs == [[("picture", 2, "P2\\x.png")]]
    # Past the clip numbers: the last one's while following, none otherwise.
    assert rows[0].refs[2] == [("picture", 1, "Q\\q1.png")]
    assert plan_rows(_standard_scan(), 3, False)[0].refs[2] == []


def test_5_a_row_carries_its_start_source_its_clips_and_its_name():
    """rowModel.test.ts:354-377."""
    row = plan_rows(_standard_scan(), 3, True)[1]
    assert (row.queue, row.source_kind, row.source_path) == (2, "video", "S\\b.mp4")
    assert len(row.refs) == 3 and row.refs[2] == [("picture", 1, "Q\\q2.png")]
    assert row.out_name == "b.mp4" and row.stat == STAT_WAITING
    row = plan_rows(_scan_of(_openings("S", ["a.png"], "image"), [], start_dir="S"), 2, True)[0]
    assert (row.source_kind, row.source_path, row.out_name) == ("image", "S\\a.png", "a.mp4")
    row = plan_rows(_standard_scan(_openings("S", ["a.mp4"])), 2, True)[1]
    assert row.source_kind is None and row.source_path is None
    assert row.out_name == "2.mp4"
    # Only the chain's clips are planned.
    assert len(plan_rows(_standard_scan(), 1, True)[0].refs) == 1


# --------------------------------------------- 6. a row with no material ---


def test_6_a_row_with_no_material_in_the_chains_clips_is_skipped():
    """rowModel.test.ts:255-263 (the base is clip 3's, past a clip count of 2)."""
    scan = _scan_of([], [[_field("picture", 1, "P", ["1.png"])], [],
                         [_field("video", 1, "V", ["a", "b"])]], start_dir="")
    rows = plan_rows(scan, 2, False)
    assert (rows[0].stat, rows[0].error) == (STAT_WAITING, "")
    assert (rows[1].stat, rows[1].error) == (STAT_SKIP, SKIP_NO_MATERIAL)
    assert chain_rows_to_table(rows, "en")[1][5] == EN["h3b_msg_no_material"]


# ------------------------------------------------------ 7. the table ---


def test_7_the_reference_table_rows():
    entries, bad = parse_ref_table([
        _ref(2, "picture", 1, "D:\\p"),
        [" 1 ", "AUDIO", "2.0", "D:\\a"],
        ["", "", "", ""],                       # blank: ignored
        ["x", "Picture", "1", ""],              # no folder: ignored, however unreadable
        ["0", "Picture", "1", "D:\\q"],         # clip 0
        ["1", "Image", "1", "D:\\q"],           # not a kind
        ["1", "Video", "1.5", "D:\\q"],         # not a whole number
        _ref(2, "Picture", 1, "D:\\other"),     # repeats row 1's (2, picture, 1)
        ["3", "Video", "1"],                    # a short row: no folder
        _ref(3, "Video", 1, "D:\\v"),
    ])
    assert entries == [(2, "picture", 1, "D:\\p"), (1, "audio", 2, "D:\\a"),
                       (3, "video", 1, "D:\\v")]
    assert bad == [5, 6, 7, 8]
    assert parse_ref_table(None) == ([], [])
    assert parse_ref_table({"headers": REF_TABLE_HEADERS,
                            "data": [_ref(1, "Video", 1, "D:\\v")]}) == (
        [(1, "video", 1, "D:\\v")], [])


def test_7_an_unreadable_row_refuses_the_scan_and_the_start(tmp_path):
    table = [_ref(1, "Picture", 1, tmp_path), _ref("one", "Picture", 2, tmp_path)]
    scan = make_h3_batch_chain_scan()
    lines, rows, _lang = scan(*_batch(table=table)[:5], *([True] * 2 + [False] * 22),
                              CONFIG, "en")
    assert rows is None
    assert lines == [EN["h3b_msg_bad_table"].format(rows="2")]
    server = _Server()
    lines, rows = _start(server, _batch(tmp_path, table=table))
    assert rows is None and lines == [EN["h3b_msg_bad_table"].format(rows="2")]
    assert server.attempts == [] and server.sends == []


# ------------------------------------------------- 8. a video row's body ---


def test_8_a_video_row_is_the_chain_tabs_body_with_that_opening_video():
    """buildPayload.test.ts:201-209 (source_video with the tab's context_frames,
    no image on clip 0) and 163-192 (each clip's references)."""
    sliders = {"overlap_pixel_frames": 39, "context_frames": 73}
    row = _row("video", "S\\a.mp4", refs=[[], [("picture", 1, "P\\1.png")]])
    body = _row_body(_form(head=sliders), row)
    assert body["source_video"] == {"video_id": "video:S\\a.mp4", "context_frames": 73}
    assert body["overlap_pixel_frames"] == 39
    assert "conditioning_images" not in body["clips"][0]
    assert "references" not in body["clips"][0]
    assert body["clips"][1]["references"] == [
        {"kind": "picture", "id": "picture:P\\1.png", "slot": 1}]
    # The same body the chain tab sends for the same material (stage 3).
    form = _form(head={**sliders, "start_video": "S\\a.mp4"},
                 slots=[{}, {"pictures": ["P\\1.png"]}])
    plan = plan_h3_chain(form)
    ids = {pair: f"{pair[0]}:{pair[1]}" for pair in chain_uploads(plan)}
    assert body == build_h3_chain_payload(form, plan, ids, prompt="a cat", loras=[])
    assert "source_audio" not in body["clips"][0] and "source_audio" not in body


# -------------------------------------------------- 9. an image row's body ---


def test_9_an_image_row_puts_its_image_on_clip_0_without_a_strength():
    """buildPayload.test.ts:283-309 (omitStrength: H3), runner.test.ts:282-305."""
    row = _row("image", "S\\a.png", refs=[[("picture", 1, "P\\1.png")], []])
    body = _row_body(_form(), row)
    assert body["clips"][0]["conditioning_images"] == [
        {"image_id": "picture:S\\a.png", "frame_idx": 0}]
    assert body["clips"][0]["references"] == [
        {"kind": "picture", "id": "picture:P\\1.png", "slot": 1}]
    assert "source_video" not in body
    assert "conditioning_images" not in body["clips"][1]
    form = _form(head={"start_image": "S\\a.png"}, slots=[{"pictures": ["P\\1.png"]}, {}])
    plan = plan_h3_chain(form)
    ids = {pair: f"{pair[0]}:{pair[1]}" for pair in chain_uploads(plan)}
    assert body == build_h3_chain_payload(form, plan, ids, prompt="a cat", loras=[])
    # A row with neither: no opening at all (buildPayload.test.ts:207-208).
    body = _row_body(_form(), _row(refs=[[], [("picture", 1, "P\\1.png")]]))
    assert "source_video" not in body and "conditioning_images" not in body["clips"][0]


# --------------------------------------- 10. the tab's material is left out ---


def test_10_the_chain_tabs_own_material_never_rides(tmp_path):
    """buildPayload.test.ts:88-101 and 232-248: the opening video and image and
    each slot's references of the chain tab are dropped; the clips' prompts,
    frames and the rest are the tab's."""
    pics = _dir(tmp_path / "p", "r.png")
    server = _Server()
    lines, rows = _start(
        server, _batch(table=[_ref(2, "Picture", 1, pics)]),
        head={"start_video": str(tmp_path / "screen.mp4"),
              "start_image": str(tmp_path / "screen.png")},
        slots=[{"prompt": "first", "pictures": [str(tmp_path / "screen-ref.png")]},
               {"frames": 39}])
    assert [r.stat for r in rows] == [STAT_DONE], [r.error for r in rows]
    assert server.uploads == [("image", "r.png")]
    (body,) = server.sends
    assert "source_video" not in body
    assert body["clips"][0] == {"num_frames": 124, "prompt": "first"}
    assert body["clips"][1] == {"num_frames": 39, "references": [
        {"kind": "picture", "id": "ima-1", "slot": 1}]}


@pytest.mark.parametrize("where", ["long_audio", "slot_audio"])
def test_10b_an_audio_on_the_chain_tab_refuses_the_start(tmp_path, where):
    """Supervisor ruling 1 (the panel's startGuards.ts:153 sourceAudioAttached):
    no upload, no send, the audio line."""
    start = _dir(tmp_path / "src", "a.mp4")
    kw = ({"head": {"long_audio": str(tmp_path / "long.wav")}} if where == "long_audio"
          else {"slots": [{}, {"audio": str(tmp_path / "own.wav")}]})
    server = _Server()
    lines, rows = _start(server, _batch(start), **kw)
    assert rows is None and lines == [EN["h3b_msg_audio"]]
    assert server.attempts == [] and server.sends == [] and server.lora_reads == 0
    lines, _rows = _start(_Server(), _batch(start), lang="ja", **kw)
    assert lines == [JA["h3b_msg_audio"]]


def test_10b_an_audio_on_a_slot_out_of_the_chain_does_not_refuse(tmp_path):
    """A slot whose Use is off is not in the chain (``plan_h3_chain``): its
    audio is not the chain's."""
    start = _dir(tmp_path / "src", "a.mp4")
    server = _Server()
    _lines, rows = _start(server, _batch(start, joined=False),
                          slots=[{}, {}, {"enabled": False, "audio": str(tmp_path / "x.wav")}])
    assert [r.stat for r in rows] == [STAT_DONE]
    assert len(server.sends) == 1 and len(server.sends[0]["clips"]) == 2


# ---------------------------------------------------- 11. the Latent anchor ---


def test_11_every_row_carries_the_same_latent_anchor():
    """buildPayload.latentAnchor.test.ts:72-115: the tab's anchor on a video
    row, an image row and a row with references only; none with one clip."""
    form = _form()
    for row in (_row("video", "S\\a.mp4"), _row("image", "S\\a.png"),
                _row(refs=[[("picture", 1, "P\\1.png")], []])):
        assert _row_body(form, row)["latent_anchor"] == ANCHOR_124
    one = _form(slots=[{}])
    assert "latent_anchor" not in _row_body(one, _row("video", "S\\a.mp4", clips=1))


# ------------------------------------------------- 12. each upload once ---


def test_12_the_same_reference_in_two_clips_is_one_upload(tmp_path):
    p = _dir(tmp_path / "p", "p.png")
    server = _Server()
    _lines, rows = _start(server, _batch(table=[_ref(1, "Picture", 1, p)]))
    assert [r.stat for r in rows] == [STAT_DONE]
    assert server.uploads == [("image", "p.png")]
    (body,) = server.sends
    assert body["clips"][0]["references"] == body["clips"][1]["references"] == [
        {"kind": "picture", "id": "ima-1", "slot": 1}]


def test_12_the_same_file_as_a_video_and_an_audio_is_two_uploads(tmp_path):
    """buildPayload.test.ts:110-127."""
    m = _dir(tmp_path / "m", "clip.mp4")
    server = _Server()
    _start(server, _batch(table=[_ref(1, "Video", 1, m), _ref(1, "Audio", 1, m)]))
    assert sorted(server.uploads) == [("audio", "clip.mp4"), ("video", "clip.mp4")]
    assert server.sends[0]["clips"][0]["references"] == [
        {"kind": "video", "id": "vid-1", "slot": 1}, {"kind": "audio", "id": "aud-1", "slot": 1}]


def test_12_an_opening_image_that_is_also_a_picture_is_one_upload(tmp_path):
    """buildPayload.test.ts:269-281."""
    s = _dir(tmp_path / "s", "a.png")
    server = _Server()
    _start(server, _batch(s, table=[_ref(1, "Picture", 1, s)]))
    assert server.uploads == [("image", "a.png")]
    clip = server.sends[0]["clips"][0]
    assert clip["conditioning_images"] == [{"image_id": "ima-1", "frame_idx": 0}]
    assert clip["references"] == [{"kind": "picture", "id": "ima-1", "slot": 1}]


def test_12_an_upload_is_kept_for_the_run_and_a_failed_one_is_not(tmp_path):
    """runner.test.ts:348-364. The start folder [a.mp4, b.png, c.png] is also
    clip 1's Picture 1 ([b.png, c.png]): row 1's reference b.png is row 2's
    opening image."""
    s = _dir(tmp_path / "s", "a.mp4", "b.png", "c.png")
    server = _Server()
    _lines, rows = _start(server, _batch(s, table=[_ref(1, "Picture", 1, s)], joined=False))
    assert [r.stat for r in rows] == [STAT_DONE] * 3
    assert server.uploads == [("video", "a.mp4"), ("image", "b.png"), ("image", "c.png")]
    first, second, third = server.sends
    assert (second["clips"][0]["conditioning_images"][0]["image_id"]
            == first["clips"][0]["references"][0]["id"])
    # A failed upload fails its row and is tried again by the next row.
    server = _Server(fail_once={"b.png"})
    _lines, rows = _start(server, _batch(s, table=[_ref(1, "Picture", 1, s)], joined=False))
    assert [r.stat for r in rows] == [STAT_FAILED, STAT_DONE, STAT_DONE]
    assert "500" in rows[0].error
    assert [a for a in server.attempts if a[1] == "b.png"] == [("image", "b.png")] * 2
    assert len(server.sends) == 2


# ------------------------------------------------------ 13. FL2VA ---


def test_13_fl2va_with_a_reference_in_the_chains_clips_refuses_the_start(tmp_path):
    """startGuards.test.ts:128-150 (裁定 104)."""
    s = _dir(tmp_path / "s", "a.mp4")
    p = _dir(tmp_path / "p", "1.png")
    server = _Server()
    lines, rows = _start(server, _batch(s, table=[_ref(1, "Picture", 1, p)]), weights=FL2VA)
    assert lines[-1] == EN["h3b_msg_fl2va"] and len(rows) == 1
    assert server.attempts == [] and server.sends == []
    # A reference past the clip count only: it runs (startGuards.test.ts:137-150).
    server = _Server()
    lines, rows = _start(server, _batch(s, table=[_ref(3, "Picture", 1, p)], joined=False),
                         weights=FL2VA)
    assert [r.stat for r in rows] == [STAT_DONE] and len(rows[0].refs) == 2
    assert lines[-1] == EN["h3b_msg_started"].format(n=1)
    assert server.uploads == [("video", "a.mp4")]


def test_13_no_row_to_run_refuses_the_start(tmp_path):
    """startGuards.test.ts:109 (noRunnableRows: its first sentence only),
    folderRules' all-empty line. No base folder: no output folder line."""
    server = _Server()
    lines, rows = _start(server, _batch(tmp_path / "nowhere"))
    assert rows == []
    assert lines == [EN["h3b_msg_scanned"].format(rows=0, clips=2),
                     EN["h3b_msg_empty_field"].format(label=EN["h3b_lbl_start_dir"]),
                     EN["h3b_msg_all_empty"], EN["h3b_msg_no_rows"]]
    assert EN["h3b_msg_no_rows"] == "There are no rows to run."
    assert JA["h3b_msg_no_rows"] == "実行できる行がありません。"
    assert server.sends == []


# ------------------------------------- 14. the prechecks and the LoRAs ---


@pytest.mark.parametrize("case", ["empty_prompt", "nag_without_text", "unknown_lora"])
def test_14_the_prechecks_upload_and_send_nothing(tmp_path, case):
    s = _dir(tmp_path / "s", "a.mp4")
    kw: dict = {}
    if case == "empty_prompt":
        kw["head"] = {"prompt": "   "}
        expected = EN["msg_prompt_required"]
    elif case == "nag_without_text":
        kw["nag"] = {"nag_enabled": True, "negative_prompt": "  "}
        expected = EN["nag_msg_negative_required"]
    else:
        kw["head"] = {"prompt": "a cat <lora:nope:1.0>"}
        expected = EN["lora_msg_unknown"].format(names="nope")
    server = _Server()
    lines, rows = _start(server, _batch(s), **kw)
    assert rows is None and lines == [expected]
    assert server.attempts == [] and server.sends == []


def test_14_the_loras_are_read_once_and_frozen_for_every_row(tmp_path):
    s = _dir(tmp_path / "s", "a.mp4", "b.mp4")
    server = _Server()
    _lines, rows = _start(server, _batch(s, joined=False),
                          head={"prompt": "a cat <lora:style-a:0.8>"})
    assert [r.stat for r in rows] == [STAT_DONE, STAT_DONE]
    assert server.lora_reads == 1
    for body in server.sends:
        assert body["prompt"] == "a cat"
        assert body["loras"] == [{"name": "style-a", "strength": 0.8}]
    # A tag-free prompt reads no LoRA list.
    server = _Server()
    _start(server, _batch(s, joined=False))
    assert server.lora_reads == 0


# ------------------------------------------------------------- 15. Join ---


def test_15_joined_joins_a_video_row_and_saves_the_joined_video(tmp_path):
    """runner.test.ts:240-305: the video row is joined with the Jobs panel's
    defaults and its joined video saved; the image row is saved as generated."""
    s = _dir(tmp_path / "s", "a.png", "b.mp4")
    out = tmp_path / "out"
    server = _Server()
    _lines, rows = _start(server, _batch(s, out_dir=out))
    assert [r.stat for r in rows] == [STAT_DONE, STAT_DONE], [r.error for r in rows]
    assert JOIN_BODY == {"handle_crossfade_ms": 300, "source_tail_seconds": 5}
    assert server.joins == [("job-2", JOIN_BODY)]
    assert (out / "a.mp4").read_bytes() == b"plain job-1"
    assert (out / "b.mp4").read_bytes() == b"joined job-2"
    # Joined off: no join.
    server = _Server()
    _lines, rows = _start(server, _batch(s, out_dir=tmp_path / "off", joined=False))
    assert server.joins == [] and (tmp_path / "off" / "b.mp4").read_bytes() == b"plain job-2"


def test_15_a_failed_join_fails_that_row_and_the_run_goes_on(tmp_path):
    """runner.test.ts:307-325."""
    s = _dir(tmp_path / "s", "a.mp4", "b.mp4")
    server = _Server(join_status=lambda job_id: 500 if job_id == "job-1" else 200)
    _lines, rows = _start(server, _batch(s, out_dir=tmp_path / "out"))
    assert rows[0].stat == STAT_FAILED
    assert rows[0].error.startswith("Join failed: 500: ") and "JOIN_BROKE" in rows[0].error
    assert (rows[1].stat, rows[1].output) == (STAT_DONE, "b.mp4")
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["b.mp4"]
    _lines, rows = _start(_Server(join_status=500), _batch(s, out_dir=tmp_path / "ja"),
                          lang="ja")
    assert rows[0].error.startswith("Join に失敗しました: 500: ")


# ------------------------------------------------------ 16. failures ---


def test_16_three_409s_fail_the_row(tmp_path, monkeypatch):
    """runner.test.ts:211-238."""
    monkeypatch.setattr(batch_module, "_JOB_BUSY_BACKOFF_S", 0.0)
    s = _dir(tmp_path / "s", "a.mp4")
    server = _Server(busy=3)
    _lines, rows = _start(server, _batch(s))
    assert len(server.sends) == 3
    assert (rows[0].stat, rows[0].error) == (STAT_FAILED, "server busy (409) after retries")
    server = _Server(busy=2)
    _lines, rows = _start(server, _batch(s, joined=False))
    assert len(server.sends) == 3 and rows[0].stat == STAT_DONE


def test_16_an_upload_failure_and_a_failed_job_fail_only_their_row(tmp_path):
    """runner.test.ts:334-346 and 372-378."""
    s = _dir(tmp_path / "s", "a.mp4", "b.mp4", "c.mp4")
    # Row 1 sends nothing, so row 2's job is job-1.
    server = _Server(fail_always={"a.mp4"},
                     status=lambda job_id: "failed" if job_id == "job-1" else "completed")
    _lines, rows = _start(server, _batch(s, joined=False))
    assert [r.stat for r in rows] == [STAT_FAILED, STAT_FAILED, STAT_DONE]
    assert "500" in rows[0].error
    assert rows[1].error == "the engine broke"
    assert len(server.sends) == 2


def test_16_stop_sends_no_further_row(tmp_path):
    """The batch A2V's stop (``BatchRunner.request_stop``): no further row,
    the job in flight cancelled; a cancelled job goes back to Waiting."""
    s = _dir(tmp_path / "s", "a.mp4", "b.mp4")
    runner = H3BatchChainRunner()
    server = _Server(status="cancelled", on_poll=lambda _job: runner.request_stop())
    lines, rows = _start(server, _batch(s), runner=runner)
    assert [r.stat for r in rows] == [STAT_WAITING, STAT_WAITING]
    assert len(server.sends) == 1 and server.deletes == ["job-1"]
    assert runner.state == "idle"


def test_16_a_second_start_while_running_is_refused():
    runner = H3BatchChainRunner()
    runner._state = "running"
    server = _Server()
    lines, rows = _start(server, _batch("D:\\nowhere"), runner=runner)
    assert rows is None and lines == [EN["batch_msg_already_running"]]
    assert server.attempts == [] and server.lora_reads == 0


# ------------------------------------------- 17. two rows on the mock app ---


def test_17_a_video_row_and_an_image_row_run_to_the_end(three_family_client, tmp_path):
    _need_ffmpeg()
    _activate(three_family_client, "MiniMaxH3")
    start = tmp_path / "start"
    start.mkdir()
    _make_mp4(start / "a.mp4", audio="sine", seconds=3.0)
    _png(start / "b.png")
    pics = _dir(tmp_path / "pics", "1.png", "2.png")
    out = tmp_path / "out"
    config = three_family_client.get("/api/v1/config").json()
    api = ApiClient(_BASE, client=three_family_client)
    fn = make_h3_batch_chain_start(api, runner=H3BatchChainRunner(), sync=True)
    values = (_values(scope=_h3_scope(three_family_client),
                      slots=[{"frames": 56}, {"frames": 39}])
              + _batch(start, out_dir=out, table=[_ref(2, "Picture", 1, pics)], config=config))
    lines, rows, _lang = fn(*values)
    assert [r.stat for r in rows] == [STAT_DONE, STAT_DONE], [r.error for r in rows]
    assert lines[-1] == EN["h3b_msg_started"].format(n=2)
    # A typed output folder is shown as it is.
    assert lines[1] == EN["h3b_msg_out_dir"].format(path=f"`{out}`")
    assert sorted(p.name for p in out.iterdir()) == ["a.mp4", "b.mp4"]

    server_out = three_family_client.app_context.config.output_dir
    metas = {p.parent.name: json.loads(p.read_text(encoding="utf-8"))
             for p in server_out.glob("*/metadata.json")}
    # metadata.json's request is the model's full dump (absent fields are None).
    (video_job,) = [j for j, m in metas.items() if m["request"].get("source_video")]
    (image_job,) = [j for j, m in metas.items() if not m["request"].get("source_video")]
    video, image = metas[video_job]["request"], metas[image_job]["request"]
    assert video["source_video"]["context_frames"] == 22
    assert metas[video_job]["v2v"]["context_frames"] == 22
    assert not video["clips"][0].get("conditioning_images")
    (opening,) = image["clips"][0]["conditioning_images"]
    assert opening["frame_idx"] == 0 and opening["image_id"]
    for request in (video, image):
        assert [c["num_frames"] for c in request["clips"]] == [56, 39]
        assert not request["clips"][0].get("references")
        assert not any(c.get("source_audio") for c in request["clips"])
        assert [(r["kind"], r["slot"]) for r in request["clips"][1]["references"]] == [
            ("picture", 1)]
    assert (video["clips"][1]["references"][0]["id"]
            != image["clips"][1]["references"][0]["id"])
    # The video row was joined and its joined version saved.
    assert (out / "a.mp4").read_bytes() == (server_out / video_job / "joined.mp4").read_bytes()


# ------------------------------------------------ 18. the screen's structure ---


def test_18_the_accordion_is_hidden_until_the_reference_key():
    demo = build_ui(_BASE, api_key=None)
    b, c = demo.h3_batch_chain, demo.h3_chain
    assert b is c.batch
    # Full width under the chain tab's two columns.
    assert [type(x).__name__ for x in c.tab.children] == ["Row", "Accordion"]
    assert c.tab.children[1] is b.accordion
    assert b.accordion.visible is False and b.accordion.open is False
    assert b.fns["on_scope"](H3_SCOPE) == {"__type__": "update", "visible": True}
    assert b.fns["on_scope"](LTX_SCOPE) == {"__type__": "update", "visible": False}
    assert b.timer.active is False
    table = b.fields["ref_table"]
    assert table.headers == REF_TABLE_HEADERS and table.column_count == (4, "fixed")
    assert table.type == "array" and table.interactive is True
    assert table.value["data"] == [["", "", "", ""]] * 8
    assert b.fields["joined"].value is True and b.fields["follow"].value is True
    assert b.result_table.interactive is False and b.result_table.column_count == (6, "fixed")


def test_18_the_wirings_inputs_and_outputs():
    demo = build_ui(_BASE, api_key=None)
    b, c = demo.h3_batch_chain, demo.h3_chain
    gen = _dep(demo, "h3_chain_generate")
    start = _dep(demo, "h3_batch_chain_start")
    ins = list(start.inputs)
    n_chain = 1 + len(H3_CHAIN_HEAD_FIELDS) - 1 + len(H3_CHAIN_SLOT_FIELDS) * CHAIN_MAX_CLIPS
    assert len(ins) == n_chain + TAIL_LENGTH + len(H3_BATCH_FIELDS) + 1 == 250
    assert ins[:n_chain + TAIL_LENGTH] == list(gen.inputs)
    assert ins[-6:-1] == b.own_inputs() == [b.fields[k] for k in H3_BATCH_FIELDS]
    assert isinstance(ins[-1], gr.State)
    assert list(start.outputs) == [b.status_md, b.summary_md, b.result_table, b.rows_state,
                                   b.timer]
    head, batch = split_batch_values(list(range(250)))
    assert len(head) == n_chain + TAIL_LENGTH and batch["config"] == 249
    assert [batch[k] for k in H3_BATCH_FIELDS] == [244, 245, 246, 247, 248]

    scan = _dep(demo, "h3_batch_chain_scan")
    assert list(scan.inputs) == [*b.own_inputs(), *(s["enabled"] for s in c.slots),
                                 ins[-1], list(scan.inputs)[-1]]
    assert list(scan.inputs)[-1].label == EN["lbl_lang"]
    assert list(scan.outputs) == [b.status_md, b.summary_md, b.result_table, b.rows_state]
    stop = _dep(demo, "h3_batch_chain_stop")
    assert stop.targets == [(b.stop_btn._id, "click")] and list(stop.outputs) == []
    tick = _dep(demo, "h3_batch_chain_tick")
    assert tick.targets == [(b.timer._id, "tick")]
    assert list(tick.outputs) == [b.summary_md, b.result_table, b.rows_state, b.timer]
    # The scope wiring and the language wiring hide their progress; no page
    # load is added (ui.py's four, VERIFICATION_LOG §35).
    on_scope = _dep(demo, "h3_batch_chain_on_scope")
    assert on_scope.show_progress == "hidden" and list(on_scope.outputs) == [b.accordion]
    assert isinstance(list(on_scope.inputs)[0], gr.State)
    on_lang = _dep(demo, "h3_batch_chain_on_lang")
    assert on_lang.show_progress == "hidden"
    assert list(on_lang.outputs) == [b.summary_md, b.result_table]
    assert sum(1 for d in demo.fns.values() if any(t[1] == "load" for t in d.targets)) == 4
    # The batch's wirings write nothing on the chain tab's two columns.
    columns = {x._id for x in _components_under(c.tab.children[0])}
    for name in ("h3_batch_chain_on_scope", "h3_batch_chain_scan", "h3_batch_chain_start",
                 "h3_batch_chain_tick", "h3_batch_chain_on_lang"):
        assert not columns & {x._id for x in _dep(demo, name).outputs}, name


def test_18_scan_previews_the_rows(tmp_path):
    s = _dir(tmp_path / "s", "a.mp4", "b.png")
    p = _dir(tmp_path / "p", "1.png")
    demo = build_ui(_BASE, api_key=None)
    uses = [True, True] + [False] * 22
    status, summary, table, rows = demo.h3_batch_chain.fns["scan"](
        str(s), "", True, True, [_ref(2, "Picture", 1, p), _ref(1, "Video", 1, tmp_path / "v")],
        *uses, CONFIG, "en")
    assert status["value"] == "\n\n".join([
        EN["h3b_msg_scanned"].format(rows=2, clips=2),
        EN["h3b_msg_out_dir_auto"].format(path=f"`{s}_out`"),
        EN["h3b_msg_empty_field"].format(
            label=EN["h3b_field_label"].format(n=1, tag="`<Video 1>`"))])
    assert EN["h3b_msg_out_dir_auto"].format(path="`x`") == "Output folder — Auto: `x`"
    assert JA["h3b_msg_out_dir_auto"].format(path="`x`") == "出力フォルダ — 自動: `x`"
    assert summary["value"] == EN["batch_msg_summary"].format(done=0, failed=0, skip=0,
                                                              waiting=2)
    assert table["value"] == [
        [1, "a.mp4", "🎬 a.mp4", "Clip 2: Picture 1: 1.png", "⚪ Waiting", ""],
        [2, "b.png", "🖼️ b.png", "", "⚪ Waiting", ""]]
    assert [r.out_name for r in rows] == ["a.mp4", "b.mp4"]


# ------------------------------------------------------ 19. language ---


_NEW_KEYS = (
    "h3b_accordion", "h3b_note_material", "h3b_note_table", "h3b_lbl_start_dir",
    "h3b_lbl_out_dir", "h3b_info_out_dir", "h3b_chk_joined", "h3b_chk_follow",
    "h3b_lbl_ref_table", "h3b_btn_scan", "h3b_btn_start", "h3b_msg_scanned",
    "h3b_field_label", "h3b_msg_empty_field", "h3b_msg_all_empty", "h3b_msg_no_material",
    "h3b_msg_fl2va", "h3b_msg_audio", "h3b_msg_bad_table", "h3b_msg_join_failed",
    "h3b_col_name", "h3b_col_source", "h3b_col_refs", "h3b_col_result",
    "h3b_msg_out_dir", "h3b_msg_out_dir_auto", "h3b_msg_started", "h3b_msg_no_rows",
)


def test_19_the_language_switch_keeps_its_arity_and_the_new_keys_exist():
    demo = build_ui(_BASE, api_key=None)
    updates = demo.switch_language("ja", {}, None)
    assert len(updates) == len(demo.label_registry) + 2 == len(demo.lang_switch_outputs)
    for key in _NEW_KEYS:
        assert EN.get(key) and JA.get(key), key
    idx = next(i for i, (comp, _key, _attr) in enumerate(demo.label_registry)
               if comp is demo.h3_batch_chain.accordion)
    assert updates[idx]["label"] == "バッチChained: MiniMax H3"
    # The panel's words (strings.ts batchV2vRefLong).
    assert EN["h3b_chk_follow"] == "Use the same reference files for the following clips"
    assert JA["h3b_chk_follow"] == "後続クリップにも同じ参照ファイルを入力"
    assert JA["h3b_msg_fl2va"] == ("Ref2VA モデルまたは Hybrid モデルをロードしてください。"
                                   "現在ロードされているFL2VA モデルでは、Referenceは使えません。")
    assert JA["h3b_msg_no_material"] == (
        "この行には素材がありません（冒頭素材も参照も割り振られていません）。")
    # Gradio renders ``info`` as Markdown: no angle brackets that would go as a tag.
    for lang in (EN, JA):
        assert "<" not in lang["h3b_info_out_dir"] and ">" not in lang["h3b_info_out_dir"]


def test_19_the_table_and_the_count_line_follow_the_language():
    demo = build_ui(_BASE, api_key=None)
    rows = [_row("video", "S\\a.mp4", refs=[[("picture", 1, "P\\1.png")], []]),
            ChainRow(queue=2, name="b.png", source_kind=None, source_path=None, refs=[[], []],
                     out_name="b.mp4", stat=STAT_SKIP, error=SKIP_NO_MATERIAL)]
    summary, table = demo.h3_batch_chain.fns["on_lang"]("ja", rows)
    assert table["headers"] == result_headers("ja") == [
        "#", "ファイル名", "冒頭素材", "参照素材", "状態", "出力／エラー"]
    assert table["value"][0][3] == "クリップ1: Picture 1: 1.png"
    assert table["value"][1][4:] == ["⛔ 除外", JA["h3b_msg_no_material"]]
    assert summary["value"] == JA["batch_msg_summary"].format(done=0, failed=0, skip=1,
                                                              waiting=1)
    assert chain_summary_text([], "en") == ""
