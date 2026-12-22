"""The image-folder batches of the Gradio UI: the folder scan, the rows, the
thread that runs them and each row's body -- ``POST /generate`` for the
Generate tab's "Batch i2v" (one video per image), ``POST /generate/chain``
for the LTX Clip Chain tab's "Batch i2v-long" (one chain per image). No
``gradio`` call here (``ltx_batch_i2v_ui.py`` places and wires the controls).

Batch i2v follows the operation panel's batch i2v mode
(``webui/src/modes/batch/``: ``manifestMerge.ts``' ``scanImagesToBatchRows``,
``buildI2vGeneratePayload.ts``, ``batchRunner.ts``, ``useBatchForm.ts``):

* the scan: the image folder's direct files whose extension (any case) is on
  ``GET /config``'s ``upload.allowed_image_extensions`` (the server's default
  list when none is served), in the panel's name order
  (``h3_batch_chain.list_folder``);
* a row's body: the Generate tab's single body
  (``handlers.build_generate_payload``) from the Generate tab's values at
  Start, with the row's image as its only keyframe, at frame 0. Its strength
  is the leading keyframe's (``batch.row_image_strength``); on a base model
  that takes A2V on ``POST /generate`` (MiniMax H3) no strength rides, as on
  the batch A2V's rows there. The A2V audio and the Reference files are not
  sent; the control adapter (IC-LoRA) and its reference video are, as on the
  Generate tab and the batch A2V;
* the output: ``{image name}.mp4`` (``_2``... when taken) in the output
  folder, else in ``{image folder}_i2v_out`` next to the image folder;
* one row at a time on a daemon thread (``batch.BatchRunner``'s loop, stop,
  409 retry and polling), each upload once per run per (kind, path).

Batch i2v-long follows the operation panel's ``webui/src/modes/batch-i2v-long/``
(``buildI2vLongPayload.ts``, ``batchI2vLongRunner.ts``,
``useBatchI2vLongForm.ts``): the same scan, rows and thread; a row's body is
the Clip Chain tab's body (``ltx_chain.build_ltx_chain_payload`` from the
tab's values at Start) with the row's image as clip 0's only keyframe, at
frame 0 and strength 1.0; the output folder's default is the image folder's
``_i2vlong_out`` sibling. Start refuses while the tab would send material of
its own (V2V, A2V, a control adapter's reference video, an end source) and
whatever the tab's own checks before sending refuse.

Left out (the plan): the CSV and the resume, per-row prompt edits (every row
takes the shared prompt).
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from .adapters import ADAPTER_NONE
from .batch import STATE_IDLE, STATE_RUNNING, BatchRunner, _summarize_exc, row_image_strength
from .constraints import scope_constraints, single_shape_error, split_fast_vae
from .generation_shared import TAIL_LENGTH, read_tail, strip_prompt_loras
from .h3_batch_chain import list_folder
from .h3_edit import _float_or, _int_or
from .h3_requests import takes
from .handlers import (
    MODE_A2V,
    MODE_V2V,
    _combine_generate_loras,
    _resolve_poll,
    build_generate_payload,
)
from .i18n import L, _DEFAULT_LANG
from .ltx_chain import (
    _FALLBACK_IMAGE_EXTS,
    CHAIN_EXTRA_DEFAULTS,
    build_ltx_chain_payload,
    plan_ltx_chain,
)
from .manifest import STAT_DONE, STAT_FAILED, STAT_GENERATING, STAT_WAITING, unique_output_name
from .presets import CHAIN_MAX_CLIPS, KF_MAX_SLOTS
from .validation import check_chain_total

logger = logging.getLogger(__name__)

#: The Generate tab's controls the Start wiring reads, after the shared prompt
#: and before the keyframe slots (``(enabled, image, frame, strength)`` each).
GENERATE_FIELDS: tuple[str, ...] = (
    "width", "height", "crop_enabled", "crop_w", "crop_h", "num_frames", "frame_rate",
    "seed", "steps", "shift_video", "shift_audio", "adapter", "adapter_strength",
    "control_adherence", "reference_strength", "ref_video")

#: The values of the Generate tab's keyframe slots.
KEYFRAME_VALUES = 4 * KF_MAX_SLOTS

#: The batch's own controls in wiring order (after ``GenerationShared.tail_inputs()``).
BATCH_I2V_FIELDS: tuple[str, ...] = ("img_dir", "out_dir")


def read_batch_i2v_form(values: Sequence) -> dict:
    """The Start wiring's values by name: ``"prompt"``, :data:`GENERATE_FIELDS`,
    ``"keyframes"`` (the slots as tuples), the tail (``generation_shared.read_tail``),
    :data:`BATCH_I2V_FIELDS`, ``"config"`` (the last value) and
    ``"constraints"`` (the loaded base model's, from the scope State)."""
    values = list(values)
    n_head = 1 + len(GENERATE_FIELDS)
    expected = n_head + KEYFRAME_VALUES + TAIL_LENGTH + len(BATCH_I2V_FIELDS) + 1
    if len(values) != expected:
        raise ValueError(f"expected {expected} values, got {len(values)}")
    head = dict(zip(("prompt", *GENERATE_FIELDS), values[:n_head]))
    flat = values[n_head:n_head + KEYFRAME_VALUES]
    keyframes = [tuple(flat[i:i + 4]) for i in range(0, KEYFRAME_VALUES, 4)]
    rest = values[n_head + KEYFRAME_VALUES:]
    tail = read_tail(rest[:TAIL_LENGTH])
    own = dict(zip(BATCH_I2V_FIELDS, rest[TAIL_LENGTH:-1]))
    return {**head, "keyframes": keyframes, **tail, **own, "config": rest[-1],
            "constraints": scope_constraints(tail["scope"])}


# --------------------------------------------------------------------------- #
# The scan, the rows and the output folder
# --------------------------------------------------------------------------- #


@dataclass
class ImageRow:
    """One image of the folder. ``queue`` / ``stat`` / ``output`` / ``error``
    are the names ``batch.BatchRunner`` reads and writes."""

    queue: int
    name: str
    path: str
    stat: str = STAT_WAITING
    output: str = ""
    error: str = ""


def image_extensions(config) -> list:
    """``GET /config``'s ``upload.allowed_image_extensions``, else the
    server's default list."""
    upload = config.get("upload") if isinstance(config, Mapping) else None
    listed = upload.get("allowed_image_extensions") if isinstance(upload, Mapping) else None
    return list(listed or _FALLBACK_IMAGE_EXTS)


def scan_images(img_dir, config) -> list[ImageRow]:
    """A row per image directly in ``img_dir``, numbered from 1 in the
    panel's name order. A blank or missing folder has none."""
    files = list_folder(img_dir, image_extensions(config))
    return [ImageRow(queue=i, name=f["name"], path=f["path"])
            for i, f in enumerate(files, start=1)]


#: Batch i2v's automatic output folder suffix (``useBatchForm.ts``' ``deriveOutDir``).
I2V_OUT_SUFFIX = "_i2v_out"


def derive_out_dir(img_dir: str, suffix: str = I2V_OUT_SUFFIX) -> str:
    """A sibling of the image folder named ``{its name}{suffix}`` (trailing
    separators dropped first)."""
    return re.sub(r"[\\/]+$", "", img_dir) + suffix


def resolve_out_dir(out_dir, img_dir, suffix: str = I2V_OUT_SUFFIX) -> tuple[str | None, bool]:
    """``(folder, automatic)``: the typed folder, else the image folder's
    ``suffix`` sibling (``None`` without an image folder)."""
    typed = str(out_dir or "").strip()
    if typed:
        return typed, False
    folder = str(img_dir or "").strip()
    return (derive_out_dir(folder, suffix) if folder else None), True


def scan_lines(rows: Sequence[ImageRow], img_dir, out_dir, config,
               lang: str = _DEFAULT_LANG, suffix: str = I2V_OUT_SUFFIX) -> list[str]:
    """The image count, the output folder the run uses (``Auto: …`` when it
    is the ``suffix`` sibling; no line without one) and, with no image, the
    line that says so."""
    lines = [L("bi2v_msg_scanned", lang).format(n=len(rows))]
    folder, automatic = resolve_out_dir(out_dir, img_dir, suffix)
    if folder is not None:
        key = "h3b_msg_out_dir_auto" if automatic else "h3b_msg_out_dir"
        lines.append(L(key, lang).format(path=f"`{folder}`"))
    if not rows:
        lines.append(L("bi2v_msg_no_images", lang).format(
            exts=", ".join(image_extensions(config))))
    return lines


# --------------------------------------------------------------------------- #
# A row's body (Batch i2v)
# --------------------------------------------------------------------------- #


def shared_keyframes(keyframes: Sequence) -> list[tuple]:
    """``(image, frame, strength)`` of the keyframe slots in use with an image
    (the batch A2V's ``shared_images``, ``ui.py``'s ``dispatch``)."""
    shared: list[tuple] = []
    for enabled, image, frame, strength in keyframes:
        if enabled and image:
            try:
                shared.append((image, int(frame or 0), float(strength)))
            except (TypeError, ValueError):
                continue
    return shared


def _crop_output(form: Mapping) -> dict | None:
    try:
        if form.get("crop_enabled") and int(form["crop_w"]) > 0 and int(form["crop_h"]) > 0:
            return {"width": int(form["crop_w"]), "height": int(form["crop_h"])}
    except (TypeError, ValueError):
        pass
    return None


def uses_adapter(form: Mapping) -> bool:
    adapter = form.get("adapter")
    return bool(adapter) and adapter != ADAPTER_NONE


def generate_body_kwargs(form: Mapping, *, prompt, loras) -> dict:
    """``handlers.build_generate_payload``'s keyword arguments for the
    Generate tab's values (as ``ui.py``'s ``dispatch`` hands them to the
    single send), all but ``conditioning_images`` and ``reference_video_id``.
    ``prompt`` / ``loras`` are the shared prompt with its ``<lora:...>`` tags
    taken out and those tags; the control adapter goes in first. An
    unreadable seed is sent as -1 and an unreadable fps as 0 (the server
    judges it)."""
    s = form["settings"]
    nag = form["nag"]
    pi_h3, sol_vae = split_fast_vae(s["fast_vae"])
    adapter = uses_adapter(form)
    return {
        "prompt": prompt,
        "negative_prompt": nag["negative_prompt"],
        "width": form["width"],
        "height": form["height"],
        "crop_output": _crop_output(form),
        "num_frames": form["num_frames"],
        "frame_rate": _float_or(form["frame_rate"], 0.0),
        "seed": _int_or(form["seed"], -1),
        "constraints": form["constraints"],
        "num_inference_steps": form["steps"],
        "shift_video": form["shift_video"],
        "shift_audio": form["shift_audio"],
        "loras": _combine_generate_loras(adapter, form["adapter"], form["adapter_strength"],
                                         loras),
        "use_adapter": adapter,
        "control_adherence": form["control_adherence"],
        "reference_strength": form["reference_strength"],
        "nag_enabled": nag["nag_enabled"],
        "nag_scale": nag["nag_scale"],
        "nag_tau": nag["nag_tau"],
        "nag_alpha": nag["nag_alpha"],
        "neg_method": nag["neg_method"],
        "vsf_scale": nag["vsf_scale"],
        "attention_backend": s["attention_backend"],
        "block_swap_prefetch": s["block_swap_prefetch"],
        "keep_resident": s["keep_resident"],
        "fused_gguf_dequant_kernel": s["fused_gguf_dequant_kernel"],
        "vae_mode": s["vae_mode"],
        "keep_resident_embeddings": bool(s["keep_resident_embeddings"]),
        "embed_mp4_metadata": bool(s["embed_mp4_metadata"]),
        "vram16_mode": bool(s["vram16_mode"]),
        "pi_h3": pi_h3,
        "sol_vae": sol_vae,
        "spark_h3": bool(s["spark_h3"]),
        "spark_h3_ratio_percent": s["spark_h3_ratio_percent"],
        "spark_h3_full_steps": s["spark_h3_full_steps"],
        "keep_reference_latents": bool(s["keep_reference_latents"]),
        "keep_text_conditioning": bool(s["keep_text_conditioning"]),
        "te_combined_read": bool(s["te_combined_read"]),
        "dynamic_prompts_enabled": bool(s["dynamic_prompts_enabled"]),
        "dynamic_prompts_link_seed": bool(s["dynamic_prompts_link_seed"]),
        "dynamic_prompts_write_template": bool(s["dynamic_prompts_write_template"]),
    }


def row_image_strength_for(form: Mapping) -> float | None:
    """The strength a row's image is sent at: the leading keyframe's
    (``batch.row_image_strength``), or ``None`` (not sent) on a base model
    that takes A2V on ``POST /generate`` (MiniMax H3), the batch A2V's rule."""
    if takes(form["constraints"], "source_audio"):
        return None
    return row_image_strength(shared_keyframes(form["keyframes"]))


@dataclass(frozen=True)
class I2vBatchJob:
    """What Start freezes: the body's arguments (:func:`generate_body_kwargs`),
    the row image's strength (``None``: not sent), the control adapter's
    reference video, the output folder and the polling."""

    body: dict
    strength: float | None
    reference_video: str | None
    out_dir: str
    poll_interval: float
    poll_timeout_s: float

    def request(self, row: ImageRow, upload: Callable[[str, str], str]) -> tuple[dict, bool]:
        """A row's ``(body, on POST /generate)``; ``upload(kind, path)`` is the
        runner's upload, once per run per (kind, path)."""
        image_id = upload("image", row.path)
        reference_id = upload("video", self.reference_video) if self.reference_video else None
        return build_i2v_row_payload(self, image_id, reference_id), True


def build_i2v_row_payload(job: I2vBatchJob, image_id: str,
                          reference_video_id: str | None = None) -> dict:
    """A row's ``POST /generate`` body: the frozen arguments with the row's
    image as the only keyframe, at frame 0."""
    entry: dict = {"image_id": image_id, "frame_idx": 0}
    if job.strength is not None:
        entry["strength"] = job.strength
    return build_generate_payload(**job.body, conditioning_images=[entry],
                                  reference_video_id=reference_video_id)


# --------------------------------------------------------------------------- #
# The thread
# --------------------------------------------------------------------------- #


class ImageBatchRunner(BatchRunner):
    """``batch.BatchRunner``'s thread, stop signal, 409 retry and polling,
    with image rows: no CSV, the uploads remembered per (kind, path) for the
    run, each video saved under the row's image name. A row's request comes
    from the frozen job's ``request(row, upload)``."""

    def __init__(self) -> None:
        super().__init__()
        self._ids: dict = {}

    def start(self, job, rows: list, api, *, sync: bool = False) -> tuple[bool, str]:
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
        self._thread = threading.Thread(target=self._run, name="image-batch-runner",
                                        daemon=True)
        self._thread.start()
        return True, "started"

    def _upload(self, kind: str, path: str) -> str:
        """Upload once per run; remembered only once it went up (a failed one
        is retried by the next row that uses it)."""
        key = (kind, path)
        if key not in self._ids:
            uploaders = {"image": self._api.upload_image, "video": self._api.upload_video}
            self._ids[key] = uploaders[kind](path)
        return self._ids[key]

    def _process_row(self, row: ImageRow) -> None:
        logger.info("image batch: start row %s (%s)", row.queue, row.name)
        try:
            self._set_and_write(row, stat=STAT_GENERATING, error="")
            payload, on_generate = self._snapshot.request(row, self._upload)
            job_id = self._submit_with_retry(payload, on_generate=on_generate)
            if job_id is None:
                self._set_and_write(row, stat=STAT_FAILED,
                                    error="server busy (409) after retries")
                return
            with self._lock:
                self._current_job_id = job_id
            self._poll_row(row, job_id)
        except Exception as exc:
            logger.exception("image batch: row %s errored", row.queue)
            self._set_and_write(row, stat=STAT_FAILED, error=_summarize_exc(exc))
        finally:
            with self._lock:
                self._current_job_id = None

    def _finish_completed(self, row: ImageRow, job_id: str) -> None:
        out_dir = self._snapshot.out_dir
        tmp_path = self._api.fetch_video(job_id)
        os.makedirs(out_dir, exist_ok=True)
        out_name = unique_output_name(out_dir, row.name)
        try:
            shutil.copy(tmp_path, os.path.join(out_dir, out_name))
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                logger.debug("image batch: temp video cleanup failed: %s", tmp_path,
                             exc_info=True)
        self._set_and_write(row, stat=STAT_DONE, output=out_name, error="")

    def _write_csv(self) -> None:
        """No resume file for this batch."""


#: The process-wide runners by batch (each accordion has its own table and
#: timer, so its own runner).
_RUNNERS: dict[str, ImageBatchRunner] = {}
_RUNNER_LOCK = threading.Lock()


def _runner(name: str) -> ImageBatchRunner:
    with _RUNNER_LOCK:
        if name not in _RUNNERS:
            _RUNNERS[name] = ImageBatchRunner()
        return _RUNNERS[name]


def get_i2v_runner() -> ImageBatchRunner:
    """The process-wide runner of Batch i2v (the UI and its timer share it)."""
    return _runner("i2v")


def get_i2v_long_runner() -> ImageBatchRunner:
    """The process-wide runner of Batch i2v-long (the UI and its timer share it)."""
    return _runner("i2v_long")


# --------------------------------------------------------------------------- #
# The handlers (plain values; the UI module turns them into updates)
# --------------------------------------------------------------------------- #


def make_batch_i2v_scan(suffix: str = I2V_OUT_SUFFIX):
    """Scan (a preview: Start scans again). Takes ``[img_dir, out_dir,
    config, lang]`` and returns ``(lines, rows, lang)``; ``suffix`` names the
    automatic output folder."""

    def batch_i2v_scan_values(img_dir, out_dir, config, lang):
        lang = lang or _DEFAULT_LANG
        rows = scan_images(img_dir, config)
        return scan_lines(rows, img_dir, out_dir, config, lang, suffix), rows, lang

    return batch_i2v_scan_values


def make_batch_i2v_start(api, *, runner: ImageBatchRunner | None = None, sync: bool = False):
    """Start. Takes ``[prompt, *GENERATE_FIELDS, *the keyframe slots,
    *GenerationShared.tail_inputs(), *BATCH_I2V_FIELDS, config]`` and returns
    ``(lines, rows | None, lang)`` (``None``: refused before the scan).
    Refuses, with no upload and no send: a run already going, an empty
    prompt, Negative on with no text, the size or the frame count off the
    loaded base model's rule (the Generate tab's ``single_shape_error``), a
    control adapter with no reference video, a ``<lora:...>`` tag naming no
    LoRA (or a LoRA list that cannot be read), a prompt of nothing but tags;
    then a folder with no image. ``runner`` / ``sync`` are for the tests."""

    def batch_i2v_start_values(*values):
        run = runner if runner is not None else get_i2v_runner()
        form = read_batch_i2v_form(values)
        lang = form.get("lang") or _DEFAULT_LANG
        if run.state != STATE_IDLE:
            return [L("batch_msg_already_running", lang)], None, lang
        prompt = form.get("prompt")
        if not prompt or not str(prompt).strip():
            return [L("msg_prompt_required", lang)], None, lang
        nag = form["nag"]
        if nag.get("nag_enabled") and not (nag.get("negative_prompt") or "").strip():
            return [L("nag_msg_negative_required", lang)], None, lang
        shape_err = single_shape_error(form["width"], form["height"], form["num_frames"],
                                       form["constraints"], lang)
        if shape_err is not None:
            return [shape_err], None, lang
        if uses_adapter(form) and not form.get("ref_video"):
            return [L("msg_ref_video_required", lang)], None, lang
        send_prompt, loras, lora_err = strip_prompt_loras(api, prompt, lang, form["settings"])
        if lora_err is not None:
            return [lora_err], None, lang
        if not str(send_prompt).strip():
            return [L("msg_prompt_required", lang)], None, lang

        rows = scan_images(form["img_dir"], form["config"])
        lines = scan_lines(rows, form["img_dir"], form["out_dir"], form["config"], lang)
        if not rows:
            return lines, rows, lang
        out_dir, _automatic = resolve_out_dir(form["out_dir"], form["img_dir"])
        interval, timeout_s = _resolve_poll(form.get("poll_interval"), form.get("poll_timeout"))
        job = I2vBatchJob(
            body=generate_body_kwargs(form, prompt=send_prompt, loras=loras),
            strength=row_image_strength_for(form),
            reference_video=str(form["ref_video"]) if uses_adapter(form) else None,
            out_dir=out_dir, poll_interval=interval, poll_timeout_s=timeout_s)
        started, _reason = run.start(job, rows, api, sync=sync)
        if not started:
            return lines + [L("batch_msg_already_running", lang)], rows, lang
        return lines + [L("batch_msg_started", lang).format(n=len(rows))], rows, lang

    return batch_i2v_start_values


# --------------------------------------------------------------------------- #
# Batch i2v-long: one chain per image, in the LTX Clip Chain tab
# --------------------------------------------------------------------------- #

#: Batch i2v-long's automatic output folder suffix (``imageRows.ts``).
I2V_LONG_OUT_SUFFIX = "_i2vlong_out"

#: The row image's strength on clip 0 (``buildI2vLongPayload.ts``' ``buildRowPayload``).
I2V_LONG_IMAGE_STRENGTH = 1.0

#: The Clip Chain tab's own controls the Start wiring reads, after the shared
#: prompt and before the clip slots, by the names of ``ltx_chain``'s form.
CHAIN_TAB_FIELDS: tuple[str, ...] = (
    "width", "height", "crop_enabled", "crop_w", "crop_h", "frame_rate", "seed",
    "overlap_frames", "overlap_strength", "mode", "src_video", "context_frames",
    "chunked_upsample", "stage2_window")

#: The values of the tab's clip slots: slot 1's ``(enabled, prompt, frames,
#: image, strength)``, then ``(enabled, prompt, frames)`` per other slot.
CHAIN_SLOT_VALUES = 5 + 3 * (CHAIN_MAX_CLIPS - 1)


def read_batch_i2v_long_form(values: Sequence) -> dict:
    """The Start wiring's values by name. ``"chain"`` is ``ltx_chain``'s form,
    made as ``handlers.make_chain_handler`` makes it from the values ``ui.py``'s
    ``chain_dispatch`` hands over (the same Settings values, coerced the same
    way); beside it ``"settings"`` / ``"lang"`` / ``"poll_interval"`` /
    ``"poll_timeout"`` (the tail), :data:`BATCH_I2V_FIELDS` and ``"config"``.
    Takes ``[prompt, *CHAIN_TAB_FIELDS, *the clip slots, *the tab's
    CHAIN_EXTRA_DEFAULTS controls, *GenerationShared.tail_inputs(), *BATCH_I2V_FIELDS,
    config]``."""
    values = list(values)
    n_head = 1 + len(CHAIN_TAB_FIELDS)
    n_extra = len(CHAIN_EXTRA_DEFAULTS)
    expected = (n_head + CHAIN_SLOT_VALUES + n_extra + TAIL_LENGTH
                + len(BATCH_I2V_FIELDS) + 1)
    if len(values) != expected:
        raise ValueError(f"expected {expected} values, got {len(values)}")
    head = dict(zip(("prompt", *CHAIN_TAB_FIELDS), values[:n_head]))
    flat = values[n_head:n_head + CHAIN_SLOT_VALUES]
    slots = [tuple(flat[:5])] + [(*flat[i:i + 3], None, None)
                                 for i in range(5, CHAIN_SLOT_VALUES, 3)]
    rest = values[n_head + CHAIN_SLOT_VALUES:]
    extras = dict(zip(CHAIN_EXTRA_DEFAULTS, rest[:n_extra]))
    tail = read_tail(rest[n_extra:n_extra + TAIL_LENGTH])
    own = dict(zip(BATCH_I2V_FIELDS, rest[n_extra + TAIL_LENGTH:-1]))
    nag, s = tail["nag"], tail["settings"]
    chain = {
        **head,
        "negative_prompt": nag["negative_prompt"],
        "slots": slots,
        "config": rest[-1],
        "nag_enabled": nag["nag_enabled"], "nag_scale": nag["nag_scale"],
        "nag_tau": nag["nag_tau"], "nag_alpha": nag["nag_alpha"],
        "neg_method": nag["neg_method"], "vsf_scale": nag["vsf_scale"],
        "attention_backend": s["attention_backend"],
        "block_swap_prefetch": s["block_swap_prefetch"],
        "keep_resident": s["keep_resident"],
        "fused_gguf_dequant_kernel": s["fused_gguf_dequant_kernel"],
        "vae_mode": s["vae_mode"],
        "keep_resident_embeddings": s["keep_resident_embeddings"],
        "embed_mp4_metadata": s["embed_mp4_metadata"],
        "spark_h3": bool(s["spark_h3"]),
        "spark_h3_ratio_percent": s["spark_h3_ratio_percent"],
        "spark_h3_full_steps": s["spark_h3_full_steps"],
        "keep_text_conditioning": bool(s["keep_text_conditioning"]),
        "dynamic_prompts_enabled": bool(s["dynamic_prompts_enabled"]),
        "dynamic_prompts_link_seed": bool(s["dynamic_prompts_link_seed"]),
        "dynamic_prompts_write_template": bool(s["dynamic_prompts_write_template"]),
        **CHAIN_EXTRA_DEFAULTS, **extras,
    }
    return {"chain": chain, "settings": s, "lang": tail["lang"],
            "poll_interval": tail["poll_interval"], "poll_timeout": tail["poll_timeout"],
            **own, "config": rest[-1]}


def i2v_long_material_error(chain: Mapping, lang: str = _DEFAULT_LANG) -> str | None:
    """The tab's own material, which every row's chain would carry instead of
    or beside its image: V2V (the source video), A2V (the audio), a chosen
    control adapter (its reference video), an end source -- the panel's
    ``sourceVideoAttached`` / ``sourceAudioAttached`` /
    ``referenceVideoAttached`` / ``endSourceAttached``, in that order."""
    if chain["mode"] == MODE_V2V:
        return L("bi2vl_msg_v2v", lang)
    if chain["mode"] == MODE_A2V:
        return L("bi2vl_msg_a2v", lang)
    adapter = chain["ref_adapter"]
    if adapter and adapter != ADAPTER_NONE:
        return L("bi2vl_msg_reference", lang)
    if chain["end_source"]:
        return L("bi2vl_msg_end_source", lang)
    return None


def plan_i2v_long(chain: Mapping, lang: str = _DEFAULT_LANG) -> tuple[dict | None, str | None]:
    """The Clip Chain tab's checks before sending (``ltx_chain.plan_ltx_chain``
    and the chain-total check on its geometry, as ``handlers.make_chain_handler``
    runs them): ``(plan, None)`` or ``(None, message)``."""
    plan, err = plan_ltx_chain(chain, lang)
    if err is None:
        geometry = plan["geometry"]
        err = check_chain_total(
            geometry["clip_frames"], geometry["fps"], geometry["overlap_frames"], lang,
            source_context_px=geometry["source_context_px"],
            stage2_window=geometry["stage2_window"],
            end_context_px=geometry["end_context_px"])
    return (None, err) if err is not None else (plan, None)


def build_i2v_long_template(chain: Mapping, plan: Mapping, *, prompt, loras) -> dict:
    """The Clip Chain tab's body without its clip 0 start image
    (``buildI2vLongTemplate``). With :func:`i2v_long_material_error` passed,
    the plan carries no source, end source or reference video."""
    return build_ltx_chain_payload(chain, plan, prompt=prompt, loras=loras, conditioning=[])


def build_i2v_long_row_payload(template: Mapping, image_id: str) -> dict:
    """A row's ``POST /generate/chain`` body: the template with the row's
    image as clip 0's only keyframe (``buildRowPayload``). The template is
    not changed."""
    clips = list(template["clips"])
    clips[0] = {**clips[0], "conditioning_images": [
        {"image_id": image_id, "frame_idx": 0, "strength": I2V_LONG_IMAGE_STRENGTH}]}
    return {**template, "clips": clips}


@dataclass(frozen=True)
class I2vLongBatchJob:
    """What Start freezes: the template body, the output folder and the
    polling."""

    template: dict
    out_dir: str
    poll_interval: float
    poll_timeout_s: float

    def request(self, row: ImageRow, upload: Callable[[str, str], str]) -> tuple[dict, bool]:
        """A row's ``(body, on POST /generate)``: the chain route."""
        return build_i2v_long_row_payload(self.template, upload("image", row.path)), False


def make_batch_i2v_long_start(api, *, runner: ImageBatchRunner | None = None,
                              sync: bool = False):
    """Start of Batch i2v-long. Takes :func:`read_batch_i2v_long_form`'s values
    and returns ``(lines, rows | None, lang)`` (``None``: refused before the
    scan). Refuses, with no upload and no send: a run already going, the tab's
    own material (:func:`i2v_long_material_error`), what the tab's checks
    before sending refuse (:func:`plan_i2v_long`: an empty prompt, Negative on
    with no text, the size, fps, clip count -- 2 to 24 --, frames and overlap),
    a ``<lora:...>`` tag naming no LoRA (or a LoRA list that cannot be read), a
    prompt of nothing but tags; then a folder with no image. ``runner`` /
    ``sync`` are for the tests."""

    def batch_i2v_long_start_values(*values):
        run = runner if runner is not None else get_i2v_long_runner()
        form = read_batch_i2v_long_form(values)
        chain = form["chain"]
        lang = form.get("lang") or _DEFAULT_LANG
        if run.state != STATE_IDLE:
            return [L("batch_msg_already_running", lang)], None, lang
        err = i2v_long_material_error(chain, lang)
        if err is not None:
            return [err], None, lang
        plan, err = plan_i2v_long(chain, lang)
        if err is not None:
            return [err], None, lang
        send_prompt, loras, lora_err = strip_prompt_loras(api, chain["prompt"], lang,
                                                          form["settings"])
        if lora_err is not None:
            return [lora_err], None, lang
        if not str(send_prompt).strip():
            return [L("msg_prompt_required", lang)], None, lang

        rows = scan_images(form["img_dir"], form["config"])
        lines = scan_lines(rows, form["img_dir"], form["out_dir"], form["config"], lang,
                           I2V_LONG_OUT_SUFFIX)
        if not rows:
            return lines, rows, lang
        out_dir, _automatic = resolve_out_dir(form["out_dir"], form["img_dir"],
                                              I2V_LONG_OUT_SUFFIX)
        interval, timeout_s = _resolve_poll(form.get("poll_interval"), form.get("poll_timeout"))
        job = I2vLongBatchJob(
            template=build_i2v_long_template(chain, plan, prompt=send_prompt, loras=loras),
            out_dir=out_dir, poll_interval=interval, poll_timeout_s=timeout_s)
        started, _reason = run.start(job, rows, api, sync=sync)
        if not started:
            return lines + [L("batch_msg_already_running", lang)], rows, lang
        return lines + [L("batch_msg_started", lang).format(n=len(rows))], rows, lang

    return batch_i2v_long_start_values
