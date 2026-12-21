"""LTX's Edit (Retake, Outpainting, Inpainting) for the Gradio UI: the names of
the screen's values, the request bodies, the comfort guides and the handler.

Each body is the operation panel's for the same choices, its LTX branch
(``webui/src/modes/edit/useRetakeForm.ts``, ``useOutpaintForm.ts``,
``useInpaintForm.ts``):

* Retake -> ``POST /generate/chain``: one clip (the window), the glue
  ``overlap_frames`` 3 / ``overlap_strength`` 0.5, ``stage2_window`` unless it
  is the default, ``retake.video_id`` / ``window_start_sec`` /
  ``regenerate_audio``.
* Outpainting -> ``POST /generate``: the canvas (the source size plus the four
  pads), ``reference_video_id``, the pinned control LoRA ``in-outpainting``
  first in ``loras``, ``outpaint`` with the four pads, the two blend dilations
  only off the default (stage 2 follows stage 1) and ``freeze_source_audio``.
* Inpainting -> ``POST /generate``: the canvas (the source size rounded up to a
  multiple of 128), ``reference_video_id``, the pinned control LoRA first in
  ``loras``, ``inpaint`` with ``mask_video_id``, ``window_start_sec`` and both
  blend dilations, always.

All three carry the prompt with its ``<lora:...>`` tags taken out and those
tags (Outpainting too: after the pinned LoRA, as Inpainting), the size, the
typed fps, the seed, the seven Negative fields while Negative is on
(``negative_prompt_fields``) and the Settings fields
(``generation_settings_fields``; the
MiniMax H3 controls are reset to their defaults on LTX, so they add nothing).
Gradio cannot measure the source video, so its width, height and the frame
count are typed in; nothing here refuses a size, a frame count or a mismatch --
the server's 422 does.

:func:`read_ltx_edit_form`, :func:`ltx_edit_uploads` and the ``build_*``
functions take values, paths and ids only and call no ``gr.*``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ltx_client_math import (
    DEFAULT_BLEND_DILATION_STAGE1,
    DEFAULT_BLEND_DILATION_STAGE2,
    OUTPAINT_LORA_NAME,
    OUTPAINT_LORA_STRENGTH,
    outpaint_stage2_from_stage1,
    round_up_128,
)

from .api_client import ApiClient
from .comfort import (
    STAGE2_WINDOW_DEFAULT,
    _usable_rows_budget,
    comfort_frames_for_budget,
    single_comfort_text,
)
from .constraints import scope_constraints
from .formatting import format_api_error
from .generation_shared import (
    generation_settings_fields,
    negative_prompt_fields,
    read_tail,
    strip_prompt_loras,
)
from .h3_edit import PAD_FIELDS, _float_or, _head, _int_or, outpaint_canvas
from .h3_requests import takes
from .handlers import _poll_job_until_done, _precheck_reject, _resolve_poll, _snap_frame_rate
from .i18n import L, _DEFAULT_LANG

#: The values every area's generate wiring takes first: the shared prompt
#: above the tabs, then the tab's seed and frame rate (one per tab).
LTX_EDIT_COMMON_FIELDS: tuple[str, ...] = ("prompt", "seed", "fps")

#: Each area's own values in wiring order. ``width`` / ``height`` (Retake) are
#: the generated size; ``source_width`` / ``source_height`` (Outpainting,
#: Inpainting) are the source video's own size, typed in.
LTX_EDIT_FIELDS: dict[str, tuple[str, ...]] = {
    "retake": ("video", "width", "height", "start_sec", "frames", "regenerate_audio",
               "stage2_window"),
    "outpaint": ("video", "source_width", "source_height", "frames",
                 "pad_left", "pad_right", "pad_top", "pad_bottom", "blend"),
    "inpaint": ("video", "mask", "source_width", "source_height", "frames", "start_sec",
                "blend_stage1", "blend_stage2"),
}

#: Retake's glue, sent because the chain request requires both
#: (``useRetakeForm.ts``' ``RETAKE_OVERLAP_FRAMES`` / ``RETAKE_OVERLAP_STRENGTH``).
RETAKE_OVERLAP_FRAMES = 3
RETAKE_OVERLAP_STRENGTH = 0.5

#: The frame range the comfort guides search: the panel's LTX frames field
#: (``inpaintWindow.ts``' ``INPAINT_FRAMES_MIN`` / ``INPAINT_FRAMES_MAX``).
GUIDE_FRAMES_MIN = 9
GUIDE_FRAMES_MAX = 481
#: The LTX VAE's latent cell and latent frame (``useInpaintForm.ts`` hands
#: these to ``comfortFramesForBudget``).
GUIDE_SPATIAL_FACTOR = 32
GUIDE_TEMPORAL_FACTOR = 8

#: The mode name the "Job started" line shows (the panel's sub-tab names).
_MODE = {"retake": "Retake", "outpaint": "Outpainting", "inpaint": "Inpainting"}


def _fixed_lora() -> dict:
    """The control LoRA Outpainting and Inpainting pin (a new dict per body)."""
    return {"name": OUTPAINT_LORA_NAME, "strength": OUTPAINT_LORA_STRENGTH}


def _dilation(value, fallback: int) -> int:
    return int(round(_float_or(value, fallback)))


def _frame_rate(form: Mapping) -> float:
    """The typed fps, snapped to a whole number inside the server's range
    (``handlers._snap_frame_rate``); an unreadable field is sent as 0 and the
    server's 422 judges it."""
    return _snap_frame_rate(_float_or(form.get("fps"), 0.0))


# --------------------------------------------------------------------------- #
# The canvas
# --------------------------------------------------------------------------- #


def ltx_inpaint_canvas(source_width, source_height) -> tuple[int, int]:
    """Inpainting's canvas: the source size rounded up to multiples of 128
    (``useInpaintForm.ts``' LTX branch, ``inpaintWindow.ts``' ``roundUpTo128``);
    0 for an unknown (unreadable or non-positive) side."""
    def side(px) -> int:
        value = _int_or(px, 0)
        return round_up_128(value) if value > 0 else 0
    return side(source_width), side(source_height)


# --------------------------------------------------------------------------- #
# The values, by name
# --------------------------------------------------------------------------- #


def read_ltx_edit_form(kind: str, values: Sequence) -> dict:
    """An area's generate wiring values by name: :data:`LTX_EDIT_COMMON_FIELDS`,
    the area's :data:`LTX_EDIT_FIELDS`, the tail (``generation_shared.read_tail``) and
    ``"constraints"`` (the loaded base model's, from the scope State)."""
    values = list(values)
    names = LTX_EDIT_COMMON_FIELDS + LTX_EDIT_FIELDS[kind]
    head = dict(zip(names, values[:len(names)]))
    tail = read_tail(values[len(names):])
    return {**head, **tail, "constraints": scope_constraints(tail["scope"])}


def ltx_edit_uploads(kind: str, form: Mapping) -> list[tuple[str, str, int | None]]:
    """``(name, path, max_frames)`` of the files the request names, in upload
    order: the source video, then (Inpainting) the mask video. The mask is cut
    to its first ``frames`` frames on upload (the server wants exactly
    ``num_frames`` of them); the source is sent whole. A missing file is left
    out (the handler refuses before it)."""
    out: list[tuple[str, str, int | None]] = []
    if form.get("video"):
        out.append(("video", str(form["video"]), None))
    if kind == "inpaint" and form.get("mask"):
        frames = _int_or(form.get("frames"), 0)
        out.append(("mask", str(form["mask"]), frames if frames > 0 else None))
    return out


# --------------------------------------------------------------------------- #
# The bodies
# --------------------------------------------------------------------------- #


def _tail(form: Mapping) -> dict:
    """The Negative fields, then the Settings fields: the body's end."""
    return {**negative_prompt_fields(form["nag"]),
            **generation_settings_fields(form["constraints"], form["settings"])}


def build_ltx_retake_payload(form: Mapping, ids: Mapping, *, prompt, loras) -> dict:
    """``POST /generate/chain``'s body for an LTX Retake (``useRetakeForm.ts``'
    ``buildRequest``, LTX branch). ``ids["video"]`` is the source's upload id."""
    stage2 = form.get("stage2_window") or STAGE2_WINDOW_DEFAULT
    return {
        **_head(prompt, loras),
        "width": _int_or(form.get("width"), 0),
        "height": _int_or(form.get("height"), 0),
        "frame_rate": _frame_rate(form),
        "seed": _int_or(form.get("seed"), -1),
        "overlap_frames": RETAKE_OVERLAP_FRAMES,
        "overlap_strength": RETAKE_OVERLAP_STRENGTH,
        "clips": [{"num_frames": _int_or(form.get("frames"), 0)}],
        **({} if stage2 == STAGE2_WINDOW_DEFAULT else {"stage2_window": stage2}),
        "retake": {
            "video_id": ids["video"],
            "window_start_sec": _float_or(form.get("start_sec"), 0.0),
            "regenerate_audio": bool(form.get("regenerate_audio")),
        },
        **_tail(form),
    }


def build_ltx_outpaint_payload(form: Mapping, ids: Mapping, *, prompt, loras) -> dict:
    """``POST /generate``'s body for an LTX Outpainting (``useOutpaintForm.ts``'
    ``buildRequest``, LTX branch): the canvas, the pinned LoRA and then the
    prompt's tags, and both dilations only off the default."""
    width, height = outpaint_canvas(form.get("source_width"), form.get("source_height"), form)
    blend = _dilation(form.get("blend"), DEFAULT_BLEND_DILATION_STAGE1)
    dilations = ({} if blend == DEFAULT_BLEND_DILATION_STAGE1
                 else {"blend_dilation_stage1": blend,
                       "blend_dilation_stage2": outpaint_stage2_from_stage1(blend)})
    return {
        "prompt": prompt,
        "width": width,
        "height": height,
        "num_frames": _int_or(form.get("frames"), 0),
        "frame_rate": _frame_rate(form),
        "seed": _int_or(form.get("seed"), -1),
        "reference_video_id": ids["video"],
        "loras": [_fixed_lora(), *loras],
        "outpaint": {
            **{name: _int_or(form.get(name), 0) for name in PAD_FIELDS},
            **dilations,
            "freeze_source_audio": True,
        },
        **_tail(form),
    }


def build_ltx_inpaint_payload(form: Mapping, ids: Mapping, *, prompt, loras) -> dict:
    """``POST /generate``'s body for an LTX Inpainting (``useInpaintForm.ts``'
    ``buildRequest``, LTX branch): the 128 canvas, ``ids["video"]`` as the
    reference video, ``ids["mask"]`` as the mask and both dilations always."""
    width, height = ltx_inpaint_canvas(form.get("source_width"), form.get("source_height"))
    return {
        "prompt": prompt,
        "width": width,
        "height": height,
        "num_frames": _int_or(form.get("frames"), 0),
        "frame_rate": _frame_rate(form),
        "seed": _int_or(form.get("seed"), -1),
        "reference_video_id": ids["video"],
        "loras": [_fixed_lora(), *loras],
        "inpaint": {
            "mask_video_id": ids["mask"],
            "window_start_sec": _float_or(form.get("start_sec"), 0.0),
            "blend_dilation_stage1": _dilation(form.get("blend_stage1"),
                                               DEFAULT_BLEND_DILATION_STAGE1),
            "blend_dilation_stage2": _dilation(form.get("blend_stage2"),
                                               DEFAULT_BLEND_DILATION_STAGE2),
        },
        **_tail(form),
    }


_BUILDERS = {"retake": build_ltx_retake_payload, "outpaint": build_ltx_outpaint_payload,
             "inpaint": build_ltx_inpaint_payload}


def build_ltx_edit_payload(kind: str, form: Mapping, ids: Mapping, *, prompt, loras) -> dict:
    """The body of ``kind`` (one of ``h3_edit.EDIT_KINDS``)."""
    return _BUILDERS[kind](form, ids, prompt=prompt, loras=loras)


# --------------------------------------------------------------------------- #
# The comfort guides (Outpainting, Inpainting)
# --------------------------------------------------------------------------- #


def resolve_outpaint_comfort_budget(limits: Mapping | None,
                                    engine_family: str | None) -> float | None:
    """``limits.comfort_budgets[engine_family].outpaint_budget`` as a positive
    finite number, else ``None`` (no line) -- port of
    ``shell/outpaintBudget.ts``' ``resolveOutpaintComfortBudget``. A fixed
    line: the rows and the acceleration values take no part."""
    table = (limits or {}).get("comfort_budgets") if isinstance(limits, Mapping) else None
    if not isinstance(table, Mapping) or not engine_family:
        return None
    profile = table.get(engine_family)
    if not isinstance(profile, Mapping):
        return None
    return _usable_rows_budget(profile.get("outpaint_budget"))


def _guide_line(form: Mapping, config, lang: str, width: int, height: int) -> str:
    """The frame count the Outpainting line allows at ``width`` x ``height``
    (``comfortFramesForBudget`` over the panel's frames field), and LTX's
    over-the-guide warning once Frames is past it. ``""`` without a line."""
    limits = config.get("limits") if isinstance(config, Mapping) else None
    family = (form.get("scope") or {}).get("engine_family") or ""
    budget = resolve_outpaint_comfort_budget(limits, family)
    if budget is None:
        return ""
    frames = comfort_frames_for_budget(width, height, budget, GUIDE_FRAMES_MIN,
                                       GUIDE_FRAMES_MAX, GUIDE_SPATIAL_FACTOR,
                                       GUIDE_TEMPORAL_FACTOR)
    if frames is None:
        return ""
    return single_comfort_text(frames, form.get("frames"), lang, over_key="ltx_comfort_over")


def ltx_outpaint_guide(form: Mapping, config, lang: str = _DEFAULT_LANG) -> str:
    """Outpainting's comfort-limit line at the canvas. ``""`` while the area
    is hidden (``constraints.outpaint`` served: MiniMax H3), without a source
    size, or without a served line."""
    if takes(form["constraints"], "outpaint"):
        return ""
    if _int_or(form.get("source_width"), 0) <= 0 or _int_or(form.get("source_height"), 0) <= 0:
        return ""
    width, height = outpaint_canvas(form.get("source_width"), form.get("source_height"), form)
    return _guide_line(form, config, lang, width, height)


def ltx_inpaint_guide(form: Mapping, config, lang: str = _DEFAULT_LANG) -> str:
    """Inpainting's comfort-limit line at the 128 canvas, on the same line as
    Outpainting (``useInpaintForm.ts``). ``""`` while the area is hidden,
    without a canvas, or without a served line."""
    if takes(form["constraints"], "inpaint"):
        return ""
    width, height = ltx_inpaint_canvas(form.get("source_width"), form.get("source_height"))
    if width <= 0 or height <= 0:
        return ""
    return _guide_line(form, config, lang, width, height)


# --------------------------------------------------------------------------- #
# The handler
# --------------------------------------------------------------------------- #


def make_ltx_edit_handler(api: ApiClient, kind: str, lang: str = _DEFAULT_LANG):
    """The generate button's handler of the ``kind`` area. Takes the wiring's
    values (``[prompt, seed, fps, *the area's controls,
    *GenerationShared.tail_inputs()]``) and yields ``(progress, job_id, video_path)``.
    Refuses before any call only what the Gradio flows refuse there: an empty
    prompt on Outpainting only (Retake and Inpainting allow an empty prompt),
    Negative on with no negative text, a missing source (or mask)
    video, a ``<lora:...>`` tag that names no LoRA (or a LoRA list that cannot
    be read)."""
    default_lang = lang
    send = api.generate_chain if kind == "retake" else api.generate

    def generate(*values):
        form = read_ltx_edit_form(kind, values)
        lang = form.get("lang") or default_lang
        interval, timeout_s = _resolve_poll(form.get("poll_interval"), form.get("poll_timeout"))
        prompt = form.get("prompt")
        prompt = "" if prompt is None else str(prompt)
        if kind == "outpaint" and not prompt.strip():
            yield _precheck_reject(L("msg_prompt_required", lang)), "", None
            return
        nag = form["nag"]
        if nag.get("nag_enabled") and not (nag.get("negative_prompt") or "").strip():
            yield _precheck_reject(L("nag_msg_negative_required", lang)), "", None
            return
        if not form.get("video"):
            yield _precheck_reject(L("h3e_msg_video_required", lang)), "", None
            return
        if kind == "inpaint" and not form.get("mask"):
            yield _precheck_reject(L("h3e_msg_mask_required", lang)), "", None
            return
        send_prompt, loras, lora_err = strip_prompt_loras(api, prompt, lang, form["settings"])
        if lora_err is not None:
            yield _precheck_reject(lora_err), "", None
            return

        ids: dict = {}
        for name, path, max_frames in ltx_edit_uploads(kind, form):
            yield L("v2v_msg_uploading" if name == "video" else "h3e_msg_uploading_mask",
                    lang), "", None
            try:
                ids[name] = api.upload_video(path, max_frames=max_frames)
            except Exception as exc:
                yield L("msg_upload_failed", lang).format(err=exc), "", None
                return

        payload = build_ltx_edit_payload(kind, form, ids, prompt=send_prompt, loras=loras)
        try:
            resp = send(payload)
        except Exception as exc:
            yield L("msg_generate_failed", lang).format(err=exc), "", None
            return
        if resp.status_code == 409:
            yield L("msg_job_busy", lang), "", None
            return
        if resp.status_code >= 400:
            try:
                err_body: object = resp.json()
            except Exception:
                err_body = resp.text
            yield format_api_error(err_body, lang), "", None
            return
        job_id = resp.json()["job_id"]
        yield L("msg_job_started", lang).format(mode=_MODE[kind], job_id=job_id), job_id, None
        yield from _poll_job_until_done(api, job_id, lang, interval, timeout_s)

    generate.__name__ = generate.__qualname__ = f"ltx_edit_{kind}_generate"
    return generate
