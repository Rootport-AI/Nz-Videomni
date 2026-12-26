"""MiniMax H3's batch chain ("Batch Chained") for the Gradio UI: the folder
scan, the rows, each row's ``POST /generate/chain`` body and the thread that
runs them. No ``gradio`` import here (``h3_batch_chain_ui.py`` places and wires
the controls).

The rules are the operation panel's ``webui/src/modes/batch-v2v-ref-long/``
(``scan.ts``, ``folderRules.ts``, ``rowModel.ts``, ``buildPayload.ts``,
``runner.ts``, ``startGuards.ts``):

* the scan: each folder's direct files whose extension (any case) is on
  ``GET /config``'s ``upload`` list for the field's kind (the start source
  folder on the video list and on the image list, merged into one natural
  name order); a missing folder lists as empty;
* the rows: the field with the most files decides the row count (the first in
  field order on a tie: the start source, then per clip Picture 1, 2..., Video
  1..., Audio 1...), row ``i`` takes each field's ``i``-th file and is named
  after the base field's ``i``-th file (``.mp4``; ``_2``... at the save);
* the references: clip ``c`` takes its own clip number's folders, a clip past
  them the last clip number's while "Use the same reference files for the
  following clips" is on;
* a row's body: the chain screen's body (``h3_chain.build_h3_chain_payload``)
  with the screen's own material taken out and the row's put in: a video row
  continues its video (``source_video`` with the screen's
  ``context_frames``), an image row puts its image on clip 0 (no strength);
  each clip sends its row's references (none on FL2VA); no audio rides;
* Start refuses an attached audio on the chain screen, an FL2VA weight with a
  row that has references (裁定 104) and a run with no rows; a row with no
  material at all is Skipped;
* one row at a time on a daemon thread (``batch.BatchRunner``'s loop, stop
  signal and polling), each upload once per run per (kind, path), a 409
  retried, a video row joined (``POST /jobs/{id}/join``) while Joined is on.

Left out (the plan): per-row prompt edits, per-row reference edits, the length
probes and the checks on them, the size checks, the resume file.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import threading
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from .batch import STATE_IDLE, STATE_RUNNING, BatchRunner, _resp_error, _summarize_exc
from .generation_shared import strip_prompt_loras
from .h3_chain import build_h3_chain_payload, chain_uploads, plan_h3_chain, read_h3_chain_form
from .h3_requests import REFERENCE_KINDS, reference_tag, references_sent
from .handlers import _resolve_poll
from .i18n import L, _DEFAULT_LANG
from .manifest import STAT_DONE, STAT_FAILED, STAT_GENERATING, STAT_SKIP, STAT_WAITING, unique_output_name
from .presets import CHAIN_MAX_CLIPS

logger = logging.getLogger(__name__)

#: The batch's own controls in wiring order (after the chain screen's values).
H3_BATCH_FIELDS: tuple[str, ...] = ("start_dir", "out_dir", "joined", "follow", "ref_table")

#: The Jobs panel's JOIN defaults the panel's batch joins with (``runner.ts``).
JOIN_BODY = {"handle_crossfade_ms": 300, "source_tail_seconds": 5}

#: ``ChainRow.error`` of a row with no material (shown in words by the UI).
SKIP_NO_MATERIAL = "no-material"

#: The reference table's kind cells (any case) -> the reference kinds.
_KIND_CELLS = {"picture": "picture", "video": "video", "audio": "audio"}
_KIND_RANK = {kind: i for i, kind in enumerate(REFERENCE_KINDS)}
#: The upload list each field kind is scanned with (``folderRules.ts``' ``uploadRuleOf``).
_UPLOAD_LIST = {"picture": "allowed_image_extensions", "video": "allowed_video_extensions",
                "audio": "allowed_audio_extensions"}


def split_batch_values(values: Sequence) -> tuple[list, dict]:
    """The Start wiring's values split into the chain screen's
    (``[prompt, *chain controls, *tail]``) and the batch's
    (:data:`H3_BATCH_FIELDS` plus ``"config"``, the last value)."""
    values = list(values)
    n = len(H3_BATCH_FIELDS) + 1
    head, tail = values[:-n], values[-n:]
    batch = dict(zip(H3_BATCH_FIELDS, tail[:-1]))
    batch["config"] = tail[-1]
    return head, batch


# --------------------------------------------------------------------------- #
# The reference folder table
# --------------------------------------------------------------------------- #


def _table_rows(table) -> list:
    if isinstance(table, Mapping):
        table = table.get("data")
    if isinstance(table, (list, tuple)):
        return [list(r) if isinstance(r, (list, tuple)) else [] for r in table]
    return []


def _positive_int(value) -> int | None:
    """A whole number from 1 (``1``, ``1.0``, ``" 2 "``), else ``None``."""
    if isinstance(value, bool):
        return None
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    if not number.is_integer() or number < 1:
        return None
    return int(number)


def parse_ref_table(table) -> tuple[list[tuple[int, str, int, str]], list[int]]:
    """``(entries, bad_rows)``: ``(clip, kind, number, folder)`` for every
    table row with a folder, and the 1-based numbers of the rows that cannot be
    read -- a clip or a number that is not a whole number from 1, a kind that
    is not Picture / Video / Audio (any case), or a (clip, kind, number) that
    an earlier row already has. A row whose folder is blank is ignored."""
    entries: list[tuple[int, str, int, str]] = []
    bad: list[int] = []
    seen: set = set()
    for index, cells in enumerate(_table_rows(table), start=1):
        cells = list(cells) + [""] * 4
        folder = cells[3].strip() if isinstance(cells[3], str) else ""
        if not folder:
            continue
        clip = _positive_int(cells[0])
        number = _positive_int(cells[2])
        kind = _KIND_CELLS.get(str(cells[1] or "").strip().casefold())
        if clip is None or number is None or kind is None or (clip, kind, number) in seen:
            bad.append(index)
            continue
        seen.add((clip, kind, number))
        entries.append((clip, kind, number, folder))
    return entries, bad


# --------------------------------------------------------------------------- #
# The scan
# --------------------------------------------------------------------------- #


#: ASCII's spaces, punctuation and symbols and common Japanese and
#: typographic ones (the iteration marks and the long-vowel mark among them)
#: in the order ICU's root collation gives them, read off Node.js 22 / ICU
#: 76's ``localeCompare("en")``. They all sort before the digits, the digits
#: before the letters; a symbol not listed here goes after the listed ones.
_PUNCT_ORDER = (" _-–—―〜・,、;:!?.‥…。'\"()[]{}〈〉《》「」『』【】〔〕§¶@*/\\&#%‰†‡′″※`^°©®"
                "←→↑↓+±÷×<=>|~■□▲△▼▽◆◇○◎●★☆♪々ゝーヽ¢$£¥€")
_PUNCT_RANK = {ch: i for i, ch in enumerate(_PUNCT_ORDER)}
_SMALL_KANA = dict(zip("ぁぃぅぇぉっゃゅょゎゕゖ", "あいうえおつやゆよわかけ"))


def _letter(ch: str) -> str:
    """A letter at the collation's base strength: no case, katakana as
    hiragana, small kana as large."""
    if "ァ" <= ch <= "ヶ":
        ch = chr(ord(ch) - 0x60)
    return _SMALL_KANA.get(ch, ch)


def natural_key(name: str) -> tuple:
    """The operation panel's name order (``batch-i2v-long/imageRows.ts``'
    ``compareByName``: ``localeCompare(…, "en", {numeric: true, sensitivity:
    "base"})``, then the UTF-16 code units). Approximated element by element:
    spaces, punctuation and symbols first (ICU's order for those in
    :data:`_PUNCT_ORDER`, the others after them by code point), then a run of
    digits as one number, then the letters without case or accents
    (full-width and half-width forms folded, katakana as hiragana)."""
    text = "".join(ch if ch in _PUNCT_RANK else unicodedata.normalize("NFKD", ch)
                   for ch in name)
    elements: list[tuple] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if unicodedata.category(ch) == "Mn":          # accents, (semi-)voiced marks
            i += 1
            continue
        if unicodedata.decimal(ch, None) is not None:
            value = 0
            while i < len(text) and unicodedata.decimal(text[i], None) is not None:
                value = value * 10 + unicodedata.decimal(text[i])
                i += 1
            elements.append((1, value))
            continue
        if ch in _PUNCT_RANK:                         # 々 ゝ ー are letters to Python
            elements.append((0, _PUNCT_RANK[ch]))
        elif ch.isalpha():
            elements.extend((2, _letter(c)) for c in ch.casefold())
        else:
            elements.append((0, len(_PUNCT_ORDER) + ord(ch)))
        i += 1
    return (tuple(elements), name.encode("utf-16-be"))


#: Windows' hidden and system attributes (``stat.FILE_ATTRIBUTE_*``).
_HIDDEN_OR_SYSTEM = 0x2 | 0x4


def _ascii_lower(text: str) -> str:
    return "".join(c.lower() if "A" <= c <= "Z" else c for c in text)


def _extension_lower(name: str) -> str:
    """The extension from the last ``.`` (none when that ``.`` is the first
    character, e.g. ``.png``), ASCII-lowercased -- the plug-in's
    ``ExtensionLower``, compared with each listed extension the same way."""
    idx = name.rfind(".")
    return _ascii_lower(name[idx:]) if idx > 0 else ""


def _listed(entry: os.DirEntry) -> bool:
    """A file, not hidden, not a system file (the plug-in's ``fs.listFiles``,
    BRIDGE_CONTRACT §4.16). Without Windows' attributes only the first holds."""
    if not entry.is_file():
        return False
    attributes = getattr(entry.stat(follow_symlinks=False), "st_file_attributes", None)
    return attributes is None or not attributes & _HIDDEN_OR_SYSTEM


def list_folder(folder: str, extensions) -> list[dict]:
    """The folder's direct files (no subfolders, no hidden or system files)
    whose extension is on ``extensions`` (any case), in the panel's name
    order, as ``{"name", "path"}``. A blank or missing folder lists as empty."""
    folder = str(folder or "").strip()
    if not folder or not os.path.isdir(folder):
        return []
    allowed = {_ascii_lower(str(e)) for e in (extensions or ())}
    found: list[dict] = []
    with os.scandir(folder) as entries:
        for entry in entries:
            if _listed(entry) and _extension_lower(entry.name) in allowed:
                found.append({"name": entry.name, "path": os.path.join(folder, entry.name)})
    return sorted(found, key=lambda f: natural_key(f["name"]))


def scan_batch(start_dir, folders, upload_cfg) -> dict:
    """List the start source folder and every table folder::

        {"start_dir": trimmed path,
         "source": [{"name", "path", "kind": "video" | "image"}],
         "frames": {c: [{"kind", "slot", "path", "files": [{"name", "path"}]}]},
         "frame_count": the largest clip number}

    ``frames[c]`` holds clip ``c + 1``'s fields (Picture, Video, Audio, each
    by number), only for the clip numbers ``folders`` names
    (:func:`parse_ref_table`'s entries); ``frame_count`` is the largest of
    them (0 without any). The extension lists are ``upload_cfg``'s (``GET
    /config``'s ``upload``; none served -> nothing is picked up). Each (kind,
    folder) is listed once."""
    upload = upload_cfg if isinstance(upload_cfg, Mapping) else {}
    cache: dict = {}

    def listing(kind: str, folder: str) -> list[dict]:
        key = (kind, folder)
        if key not in cache:
            cache[key] = list_folder(folder, upload.get(_UPLOAD_LIST[kind]) or ())
        return cache[key]

    start = str(start_dir or "").strip()
    source: list[dict] = []
    if start:
        source = sorted([{**f, "kind": "video"} for f in listing("video", start)]
                        + [{**f, "kind": "image"} for f in listing("picture", start)],
                        key=lambda f: natural_key(f["name"]))
    frames: dict[int, list[dict]] = {}
    for clip, kind, number, folder in sorted(folders, key=lambda e: (e[0], _KIND_RANK[e[1]], e[2])):
        frames.setdefault(clip - 1, []).append({"kind": kind, "slot": number, "path": folder,
                                                "files": listing(kind, folder)})
    return {"start_dir": start, "source": source, "frames": frames,
            "frame_count": max((e[0] for e in folders), default=0)}


def _fields_in_order(scan: Mapping) -> list[tuple]:
    """``("source",)`` then ``("ref", frame, kind, slot)`` per clip: Picture
    1, 2..., Video 1..., Audio 1... (``folderRules.ts``' ``fieldsInOrder``)."""
    out: list[tuple] = [("source",)]
    for frame in sorted(scan["frames"]):
        fields = scan["frames"][frame]
        for kind in REFERENCE_KINDS:
            for f in sorted((f for f in fields if f["kind"] == kind), key=lambda f: f["slot"]):
                out.append(("ref", frame, kind, f["slot"]))
    return out


def _field_entry(scan: Mapping, field_: tuple) -> Mapping | None:
    _ref, frame, kind, slot = field_
    return next((f for f in scan["frames"].get(frame, ())
                 if f["kind"] == kind and f["slot"] == slot), None)


def files_of(scan: Mapping, field_: tuple) -> list[dict]:
    """The files of a field (:func:`_fields_in_order`'s tuples)."""
    if field_[0] == "source":
        return scan["source"]
    entry = _field_entry(scan, field_)
    return entry["files"] if entry else []


def base_field(scan: Mapping) -> tuple | None:
    """The field with the most files (the first in field order on a tie), or
    ``None`` when every field is empty. Every clip number counts, whatever the
    chain's clip count."""
    best, best_count = None, 0
    for field_ in _fields_in_order(scan):
        count = len(files_of(scan, field_))
        if count > best_count:
            best, best_count = field_, count
    return best


def empty_fields(scan: Mapping) -> list[tuple]:
    """The fields that came back with no usable file (the start source only
    when its folder is given)."""
    return [f for f in _fields_in_order(scan)
            if not (f[0] == "source" and not scan["start_dir"]) and not files_of(scan, f)]


def base_folder(scan: Mapping) -> str | None:
    """The base field's folder, or ``None`` without a base field."""
    base = base_field(scan)
    if base is None:
        return None
    if base[0] == "source":
        return scan["start_dir"]
    return _field_entry(scan, base)["path"]


def out_name_of(file_name: str) -> str:
    """The file's name without its extension, plus ``.mp4`` (a leading dot is
    not an extension)."""
    idx = file_name.rfind(".")
    return f"{file_name[:idx] if idx > 0 else file_name}.mp4"


def derive_out_dir(base_folder_path: str) -> str:
    """A sibling of the base folder named ``{its name}_out`` (trailing
    separators dropped first)."""
    return re.sub(r"[\\/]+$", "", base_folder_path) + "_out"


def resolve_out_dir(out_dir, scan: Mapping) -> tuple[str | None, bool]:
    """``(folder, automatic)``: the typed folder, else the base folder's
    ``_out`` sibling (``None`` without a base field)."""
    typed = str(out_dir or "").strip()
    if typed:
        return typed, False
    base = base_folder(scan)
    return (derive_out_dir(base) if base is not None else None), True


# --------------------------------------------------------------------------- #
# The rows
# --------------------------------------------------------------------------- #


@dataclass
class ChainRow:
    """One row of the batch. ``refs[c]`` lists clip ``c``'s references as
    ``(kind, number, path)`` (only clips below the chain's clip count).
    ``queue`` / ``stat`` / ``output`` / ``error`` are the names
    ``batch.BatchRunner`` reads and writes."""

    queue: int
    name: str
    source_kind: str | None
    source_path: str | None
    refs: list = field(default_factory=list)
    out_name: str = ""
    stat: str = STAT_WAITING
    output: str = ""
    error: str = ""


def frame_index_for_clip(frame_count: int, follow: bool, clip: int) -> int | None:
    """The clip number's folders clip ``clip`` (0-based) takes: its own, else
    the last ones while ``follow``, else none."""
    if clip < frame_count:
        return clip
    if follow and frame_count > 0:
        return frame_count - 1
    return None


def plan_rows(scan: Mapping, clip_count: int, follow: bool) -> list[ChainRow]:
    """The rows of a scan for a chain of ``clip_count`` clips. A row with
    neither a start source nor a reference in those clips is Skipped
    (``SKIP_NO_MATERIAL``); the others wait."""
    base = base_field(scan)
    if base is None:
        return []
    frame_count = scan["frame_count"]
    rows: list[ChainRow] = []
    for i, base_file in enumerate(files_of(scan, base)):
        source = scan["source"][i] if i < len(scan["source"]) else None
        refs: list[list[tuple[str, int, str]]] = []
        for clip in range(max(0, clip_count)):
            frame = frame_index_for_clip(frame_count, follow, clip)
            clip_refs: list[tuple[str, int, str]] = []
            if frame is not None:
                for f in sorted(scan["frames"].get(frame, ()),
                                key=lambda f: (_KIND_RANK[f["kind"]], f["slot"])):
                    if i < len(f["files"]):
                        clip_refs.append((f["kind"], f["slot"], f["files"][i]["path"]))
            refs.append(clip_refs)
        row = ChainRow(queue=i + 1, name=base_file["name"],
                       source_kind=source["kind"] if source else None,
                       source_path=source["path"] if source else None,
                       refs=refs, out_name=out_name_of(base_file["name"]))
        if source is None and not any(refs):
            row.stat, row.error = STAT_SKIP, SKIP_NO_MATERIAL
        rows.append(row)
    return rows


def fl2va_blocks(rows: Sequence[ChainRow], role) -> bool:
    """FL2VA is loaded and a row that would run has a reference (裁定 104)."""
    return role == "fl2va" and any(any(row.refs) for row in rows if row.stat != STAT_SKIP)


def row_plan(base_plan: Mapping, row: ChainRow, constraints: Mapping, role) -> dict:
    """The chain screen's plan (``h3_chain.plan_h3_chain``) with the screen's
    material replaced by the row's: the row's start source (an image is the
    first clip's keyframe at frame 0), each clip's row references (sent unless
    the weight is FL2VA), no audio."""
    clips = []
    for i, clip in enumerate(base_plan["clips"]):
        files = list(row.refs[i]) if i < len(row.refs) else []
        audio = None                                   # the batch sends no audio
        sent = files if references_sent(constraints, True, role, audio is not None) else []
        keyframes = ([{"path": row.source_path, "frame": 0}]
                     if i == 0 and row.source_kind == "image" else [])
        clips.append({**clip, "keyframes": keyframes, "files": files, "references": sent,
                      "audio": audio, "offset_frames": 0})
    return {"start_video": row.source_path if row.source_kind == "video" else None,
            "clips": clips}


# --------------------------------------------------------------------------- #
# The lines under the controls
# --------------------------------------------------------------------------- #


def field_label(field_: tuple, lang: str = _DEFAULT_LANG) -> str:
    """A field's name: the start source folder, or ``Clip n <Picture 1>``
    (the tag in a code span, so Markdown keeps the angle brackets)."""
    if field_[0] == "source":
        return L("h3b_lbl_start_dir", lang)
    _ref, frame, kind, slot = field_
    return L("h3b_field_label", lang).format(n=frame + 1, tag=f"`{reference_tag(kind, slot)}`")


def scan_lines(scan: Mapping, rows: Sequence[ChainRow], clip_count: int, out_dir,
               lang: str = _DEFAULT_LANG) -> list[str]:
    """The scan's lines: the row and clip counts, the output folder the run
    uses (``Auto: …`` when it is the base folder's ``_out`` sibling; no line
    when there is none), one line per field with no usable file, and a line
    when no folder has any."""
    lines = [L("h3b_msg_scanned", lang).format(rows=len(rows), clips=clip_count)]
    folder, automatic = resolve_out_dir(out_dir, scan)
    if folder is not None:
        key = "h3b_msg_out_dir_auto" if automatic else "h3b_msg_out_dir"
        lines.append(L(key, lang).format(path=f"`{folder}`"))
    lines += [L("h3b_msg_empty_field", lang).format(label=field_label(f, lang))
              for f in empty_fields(scan)]
    if base_field(scan) is None:
        lines.append(L("h3b_msg_all_empty", lang))
    return lines


def _bad_table_line(bad: Sequence[int], lang: str) -> str:
    return L("h3b_msg_bad_table", lang).format(rows=", ".join(str(n) for n in bad))


# --------------------------------------------------------------------------- #
# The thread
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ChainBatchJob:
    """What Start freezes: the chain screen's values (``form``) and their plan,
    the prompt with its LoRA tags taken out and those LoRAs, Joined, the output
    folder and the polling."""

    form: dict
    base_plan: dict
    prompt: str
    loras: list
    joined: bool
    out_dir: str
    poll_interval: float
    poll_timeout_s: float


def _role(form: Mapping):
    return (form.get("weights") or {}).get("transformer_role")


class H3BatchChainRunner(BatchRunner):
    """``batch.BatchRunner``'s thread, stop signal, 409 retry and polling, with
    the chain rows: no CSV, the uploads remembered per (kind, path) for the
    run, the joined video saved for a video row while Joined is on."""

    def __init__(self) -> None:
        super().__init__()
        self._ids: dict = {}

    def start(self, job: ChainBatchJob, rows: list, api, *,
              sync: bool = False) -> tuple[bool, str]:
        """Run ``rows`` (``(started, reason)``; refused while running).
        ``sync=True`` runs them all before returning (the tests)."""
        with self._lock:
            if self._state != STATE_IDLE:
                return False, "batch already running"
            self._state = STATE_RUNNING
            self._snapshot = job
            self._rows = rows
            self._api = api
            self.stop_event.clear()
            self._current_job_id = None
            self._ids = {}
        if sync:
            self._run()
            return True, "completed"
        self._thread = threading.Thread(target=self._run, name="h3-batch-chain-runner",
                                        daemon=True)
        self._thread.start()
        return True, "started"

    def _process_row(self, row: ChainRow) -> None:
        api = self._api
        job: ChainBatchJob = self._snapshot
        logger.info("h3 batch chain: start row %s (%s)", row.queue, row.name)
        try:
            self._set_and_write(row, stat=STAT_GENERATING, error="")
            plan = row_plan(job.base_plan, row, job.form["constraints"], _role(job.form))
            uploaders = {"picture": api.upload_image, "video": api.upload_video,
                         "audio": api.upload_audio}
            for kind, path in chain_uploads(plan):
                if (kind, path) not in self._ids:
                    # Remembered only once it went up (a failed one is retried
                    # by the next row that uses it).
                    self._ids[(kind, path)] = uploaders[kind](path)
            payload = build_h3_chain_payload(job.form, plan, self._ids,
                                             prompt=job.prompt, loras=job.loras)
            job_id = self._submit_with_retry(payload)
            if job_id is None:
                self._set_and_write(row, stat=STAT_FAILED,
                                    error="server busy (409) after retries")
                return
            with self._lock:
                self._current_job_id = job_id
            self._poll_row(row, job_id)
        except Exception as exc:
            logger.exception("h3 batch chain: row %s errored", row.queue)
            self._set_and_write(row, stat=STAT_FAILED, error=_summarize_exc(exc))
        finally:
            with self._lock:
                self._current_job_id = None

    def _join(self, job_id: str) -> str | None:
        """``POST /jobs/{id}/join``: ``None`` on 200, else a short reason."""
        try:
            resp = self._api.join_job(job_id, dict(JOIN_BODY))
        except Exception as exc:
            return _summarize_exc(exc)
        if resp.status_code == 200:
            return None
        return f"{resp.status_code}: {_resp_error(resp)}"

    def _finish_completed(self, row: ChainRow, job_id: str) -> None:
        api = self._api
        job: ChainBatchJob = self._snapshot
        joined = job.joined and row.source_kind == "video"
        if joined:
            reason = self._join(job_id)
            if reason is not None:
                lang = job.form.get("lang") or _DEFAULT_LANG
                self._set_and_write(row, stat=STAT_FAILED,
                                    error=L("h3b_msg_join_failed", lang).format(err=reason)[:500])
                return
            tmp_path = api.fetch_joined(job_id)
        else:
            tmp_path = api.fetch_video(job_id)
        os.makedirs(job.out_dir, exist_ok=True)
        out_name = unique_output_name(job.out_dir, row.out_name)
        try:
            shutil.copy(tmp_path, os.path.join(job.out_dir, out_name))
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                logger.debug("h3 batch chain: temp video cleanup failed: %s", tmp_path,
                             exc_info=True)
        self._set_and_write(row, stat=STAT_DONE, output=out_name, error="")

    def _write_csv(self) -> None:
        """No resume file for this batch."""


_RUNNER: H3BatchChainRunner | None = None
_RUNNER_LOCK = threading.Lock()


def get_chain_runner() -> H3BatchChainRunner:
    """The process-wide runner of this batch (the UI and its timer share it)."""
    global _RUNNER
    with _RUNNER_LOCK:
        if _RUNNER is None:
            _RUNNER = H3BatchChainRunner()
        return _RUNNER


# --------------------------------------------------------------------------- #
# The handlers (plain values; the UI module turns them into updates)
# --------------------------------------------------------------------------- #


def make_h3_batch_chain_scan():
    """Scan (a preview: Start scans again). Takes ``[*the batch's five
    controls, *the chain's 24 Use boxes, config, lang]`` and returns
    ``(lines, rows | None, lang)`` (``None``: the table could not be read)."""

    def h3_batch_chain_scan_values(*values):
        values = list(values)
        batch = dict(zip(H3_BATCH_FIELDS, values[:len(H3_BATCH_FIELDS)]))
        uses = values[len(H3_BATCH_FIELDS):len(H3_BATCH_FIELDS) + CHAIN_MAX_CLIPS]
        config, lang = values[-2], values[-1] or _DEFAULT_LANG
        entries, bad = parse_ref_table(batch["ref_table"])
        if bad:
            return [_bad_table_line(bad, lang)], None, lang
        upload = (config or {}).get("upload") if isinstance(config, Mapping) else None
        scan = scan_batch(batch["start_dir"], entries, upload)
        clip_count = sum(1 for use in uses if use)
        rows = plan_rows(scan, clip_count, bool(batch["follow"]))
        return scan_lines(scan, rows, clip_count, batch["out_dir"], lang), rows, lang

    return h3_batch_chain_scan_values


def make_h3_batch_chain_start(api, *, runner: H3BatchChainRunner | None = None,
                              sync: bool = False):
    """Start. Takes ``[prompt, *the chain's controls, *GenerationShared.tail_inputs(),
    *the batch's five controls, config]`` and returns ``(lines, rows | None,
    lang)`` (``None``: refused before the scan). Refuses, with no upload and
    no send: a run already going, an empty prompt, Negative on with no text,
    an audio attached to the chain screen (it is not used here), a LoRA tag
    naming no LoRA, an unreadable table row, no row to run, FL2VA with a row
    that has references. ``runner`` / ``sync`` are for the tests."""

    def h3_batch_chain_start_values(*values):
        run = runner if runner is not None else get_chain_runner()
        chain_values, batch = split_batch_values(values)
        form = read_h3_chain_form(chain_values)
        lang = form.get("lang") or _DEFAULT_LANG
        if run.state != STATE_IDLE:
            return [L("batch_msg_already_running", lang)], None, lang
        prompt = form.get("prompt")
        if not prompt or not str(prompt).strip():
            return [L("msg_prompt_required", lang)], None, lang
        nag = form["nag"]
        if nag.get("nag_enabled") and not (nag.get("negative_prompt") or "").strip():
            return [L("nag_msg_negative_required", lang)], None, lang
        base_plan = plan_h3_chain(form)
        if form.get("long_audio") or any(clip["audio"] for clip in base_plan["clips"]):
            return [L("h3b_msg_audio", lang)], None, lang
        send_prompt, loras, lora_err = strip_prompt_loras(api, prompt, lang, form["settings"])
        if lora_err is not None:
            return [lora_err], None, lang

        entries, bad = parse_ref_table(batch["ref_table"])
        if bad:
            return [_bad_table_line(bad, lang)], None, lang
        config = batch["config"]
        upload = (config or {}).get("upload") if isinstance(config, Mapping) else None
        scan = scan_batch(batch["start_dir"], entries, upload)
        clip_count = len(base_plan["clips"])
        rows = plan_rows(scan, clip_count, bool(batch["follow"]))
        lines = scan_lines(scan, rows, clip_count, batch["out_dir"], lang)
        runnable = [row for row in rows if row.stat == STAT_WAITING]
        if not runnable:
            return lines + [L("h3b_msg_no_rows", lang)], rows, lang
        if fl2va_blocks(rows, _role(form)):
            return lines + [L("h3b_msg_fl2va", lang)], rows, lang

        out_dir, _automatic = resolve_out_dir(batch["out_dir"], scan)
        interval, timeout_s = _resolve_poll(form.get("poll_interval"), form.get("poll_timeout"))
        job = ChainBatchJob(form=form, base_plan=base_plan, prompt=send_prompt, loras=loras,
                            joined=bool(batch["joined"]), out_dir=out_dir,
                            poll_interval=interval, poll_timeout_s=timeout_s)
        started, _reason = run.start(job, rows, api, sync=sync)
        if not started:
            return lines + [L("batch_msg_already_running", lang)], rows, lang
        return lines + [L("h3b_msg_started", lang).format(n=len(runnable))], rows, lang

    return h3_batch_chain_start_values
