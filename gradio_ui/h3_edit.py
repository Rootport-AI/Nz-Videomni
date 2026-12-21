"""MiniMax H3's Edit (Retake, Outpainting, Inpainting) for the Gradio UI: the
names of the screen's values, the request bodies and the handler.

Each body is the operation panel's for the same choices, its H3 branch
(``webui/src/modes/edit/useRetakeForm.ts``, ``useOutpaintForm.ts``,
``useInpaintForm.ts``):

* Retake -> ``POST /generate/chain``: one clip (the window), ``retake.video_id``
  / ``window_start_sec`` / ``audio_strength``. No glue (``overlap_*``), no
  ``stage2_window``, no ``regenerate_audio``, no ``head_px`` / ``tail_px``.
* Outpainting -> ``POST /generate``: the canvas (the source size plus the four
  pads, ``outpaintGeometry.ts``' ``canvasSize``), ``outpaint`` with the four
  pads, ``source_video_id``, ``audio_strength`` and ``blend_dilation_stage1``
  (always, even at the served default).
* Inpainting -> ``POST /generate``: the canvas (the source size rounded up to
  a multiple of 32, ``inpaintWindow.ts``' ``roundUpTo32``), ``inpaint`` with
  ``mask_video_id``, ``source_video_id``, ``window_start_sec``,
  ``audio_strength`` and ``blend_dilation_stage1``.

All three carry the prompt with its ``<lora:...>`` tags taken out and those
tags, the size, the served fps, the seed, the three sampling values (none while
pi-H3 locks them), the seven Negative fields while Negative is on
(``negative_prompt_fields``) and the Settings fields. Gradio cannot measure the source
video, so its width, height and the frame count are typed in; nothing here
refuses a size, a frame count or a mismatch -- the server's 422 does.

:func:`read_h3_edit_form`, :func:`edit_uploads` and the ``build_*`` functions
take values, paths and ids only and call no ``gr.*``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from .api_client import ApiClient
from .comfort import single_comfort_frames, single_comfort_text
from .constraints import scope_constraints
from .formatting import format_api_error
from .generation_shared import (
    generation_settings_fields,
    h3_sampling_fields,
    negative_prompt_fields,
    read_tail,
    strip_prompt_loras,
)
from .h3_requests import takes
from .handlers import _poll_job_until_done, _precheck_reject, _resolve_poll
from .i18n import L, _DEFAULT_LANG

#: The three Edit areas, in screen order; each is shown on its own
#: ``constraints`` key (``h3_requests.takes``).
EDIT_KINDS: tuple[str, ...] = ("retake", "outpaint", "inpaint")

#: The values every area's generate wiring takes first: the shared prompt
#: above the tabs, then the tab's seed and its sampling row (one per tab).
H3_EDIT_COMMON_FIELDS: tuple[str, ...] = (
    "prompt", "seed", "steps", "shift_video", "shift_audio")

#: Each area's own values in wiring order. ``width`` / ``height`` (Retake) are
#: the generated size; ``source_width`` / ``source_height`` (Outpainting,
#: Inpainting) are the source video's own size, typed in.
H3_EDIT_FIELDS: dict[str, tuple[str, ...]] = {
    "retake": ("video", "width", "height", "start_sec", "frames", "audio_strength"),
    "outpaint": ("video", "source_width", "source_height", "frames",
                 "pad_left", "pad_right", "pad_top", "pad_bottom",
                 "audio_strength", "blend"),
    "inpaint": ("video", "mask", "source_width", "source_height", "frames", "start_sec",
                "audio_strength", "blend"),
}

#: The four pads in the request's order (``OutpaintSpec``).
PAD_FIELDS: tuple[str, ...] = ("pad_left", "pad_right", "pad_top", "pad_bottom")

#: The mode name the "Job started" line shows (the panel's sub-tab names).
_MODE = {"retake": "Retake", "outpaint": "Outpainting", "inpaint": "Inpainting"}


def _int_or(value, fallback: int) -> int:
    """``int(value)``, or ``fallback`` when it cannot be read (an empty field
    is sent as ``fallback`` and the server decides)."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def _float_or(value, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(fallback)


# --------------------------------------------------------------------------- #
# The served sliders
# --------------------------------------------------------------------------- #


def edit_slider_spec(constraints: Mapping, kind: str, name: str) -> Mapping | None:
    """A served Edit slider (``{min, max, step, default}``):
    ``constraints[kind][name]`` -- ``audio_strength`` of the three areas,
    ``blend_dilation_stage1`` of Outpainting and Inpainting -- or ``None``."""
    block = constraints.get(kind) if isinstance(constraints, Mapping) else None
    spec = block.get(name) if isinstance(block, Mapping) else None
    return spec if isinstance(spec, Mapping) else None


def _served_default(constraints: Mapping, kind: str, name: str, fallback: float) -> float:
    spec = edit_slider_spec(constraints, kind, name)
    if spec is not None and isinstance(spec.get("default"), (int, float)):
        return float(spec["default"])
    return float(fallback)


# --------------------------------------------------------------------------- #
# The canvas
# --------------------------------------------------------------------------- #


def outpaint_canvas(source_width, source_height, pads: Mapping) -> tuple[int, int]:
    """Outpainting's canvas: the source size plus the pads on each axis
    (``outpaintGeometry.ts``' ``canvasSize``). An unreadable value counts as 0."""
    return (_int_or(source_width, 0) + _int_or(pads.get("pad_left"), 0)
            + _int_or(pads.get("pad_right"), 0),
            _int_or(source_height, 0) + _int_or(pads.get("pad_top"), 0)
            + _int_or(pads.get("pad_bottom"), 0))


def round_up_32(px) -> int:
    """``px`` rounded up to a multiple of 32; 0 for an unknown (unreadable,
    non-finite or non-positive) value (``inpaintWindow.ts``' ``roundUpTo32``)."""
    try:
        value = float(px)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(value) or value <= 0:
        return 0
    return math.ceil(value / 32) * 32


def inpaint_canvas(source_width, source_height) -> tuple[int, int]:
    """Inpainting's canvas: the source size rounded up to multiples of 32
    (``useInpaintForm.ts``' H3 branch)."""
    return round_up_32(source_width), round_up_32(source_height)


# --------------------------------------------------------------------------- #
# The values, by name
# --------------------------------------------------------------------------- #


def read_h3_edit_form(kind: str, values: Sequence) -> dict:
    """An area's generate wiring values by name: :data:`H3_EDIT_COMMON_FIELDS`,
    the area's :data:`H3_EDIT_FIELDS`, the tail (``generation_shared.read_tail``) and
    ``"constraints"`` (the loaded base model's, from the scope State)."""
    values = list(values)
    names = H3_EDIT_COMMON_FIELDS + H3_EDIT_FIELDS[kind]
    head = dict(zip(names, values[:len(names)]))
    tail = read_tail(values[len(names):])
    return {**head, **tail, "constraints": scope_constraints(tail["scope"])}


def edit_uploads(kind: str, form: Mapping) -> list[tuple[str, str]]:
    """``(name, path)`` of the files the request names, in upload order: the
    source video, then (Inpainting) the mask video. A missing file is left out
    (the handler refuses before it)."""
    out = []
    for name in ("video", "mask") if kind == "inpaint" else ("video",):
        path = form.get(name)
        if path:
            out.append((name, str(path)))
    return out


# --------------------------------------------------------------------------- #
# The bodies
# --------------------------------------------------------------------------- #


def _head(prompt, loras) -> dict:
    """``prompt`` and, when a tag named any, ``loras`` (the panel's
    ``...(loras.length > 0 ? { loras } : {})`` right after the prompt)."""
    head: dict = {"prompt": prompt}
    if loras:
        head["loras"] = loras
    return head


def _sampling(form: Mapping) -> dict:
    return h3_sampling_fields(form["constraints"], form["settings"], form.get("steps"),
                              form.get("shift_video"), form.get("shift_audio"))


def _audio_strength(form: Mapping, kind: str) -> float:
    return _float_or(form.get("audio_strength"),
                     _served_default(form["constraints"], kind, "audio_strength", 0.5))


def _blend(form: Mapping, kind: str) -> int:
    default = _served_default(form["constraints"], kind, "blend_dilation_stage1", 1)
    return int(round(_float_or(form.get("blend"), default)))


def build_h3_retake_payload(form: Mapping, ids: Mapping, *, prompt, loras) -> dict:
    """``POST /generate/chain``'s body for a MiniMax H3 Retake (``useRetakeForm.ts``'
    ``buildRequest``, ``h3`` branch). ``ids["video"]`` is the source's upload id."""
    c = form["constraints"]
    return {
        **_head(prompt, loras),
        "width": _int_or(form.get("width"), 0),
        "height": _int_or(form.get("height"), 0),
        "frame_rate": c["frame_rate"]["min"],
        "seed": _int_or(form.get("seed"), -1),
        "clips": [{"num_frames": _int_or(form.get("frames"), 0)}],
        **_sampling(form),
        "retake": {
            "video_id": ids["video"],
            "window_start_sec": _float_or(form.get("start_sec"), 0.0),
            "audio_strength": _audio_strength(form, "retake"),
        },
        **negative_prompt_fields(form["nag"]),
        **generation_settings_fields(c, form["settings"]),
    }


def build_h3_outpaint_payload(form: Mapping, ids: Mapping, *, prompt, loras) -> dict:
    """``POST /generate``'s body for a MiniMax H3 Outpainting (``useOutpaintForm.ts``'
    ``buildRequest``, ``h3`` branch): the canvas, and ``blend_dilation_stage1``
    always (the server writes its own default back when it is left out)."""
    c = form["constraints"]
    width, height = outpaint_canvas(form.get("source_width"), form.get("source_height"), form)
    return {
        **_head(prompt, loras),
        "width": width,
        "height": height,
        "num_frames": _int_or(form.get("frames"), 0),
        "frame_rate": c["frame_rate"]["min"],
        "seed": _int_or(form.get("seed"), -1),
        **_sampling(form),
        "outpaint": {
            **{name: _int_or(form.get(name), 0) for name in PAD_FIELDS},
            "source_video_id": ids["video"],
            "audio_strength": _audio_strength(form, "outpaint"),
            "blend_dilation_stage1": _blend(form, "outpaint"),
        },
        **negative_prompt_fields(form["nag"]),
        **generation_settings_fields(c, form["settings"]),
    }


def build_h3_inpaint_payload(form: Mapping, ids: Mapping, *, prompt, loras) -> dict:
    """``POST /generate``'s body for a MiniMax H3 Inpainting (``useInpaintForm.ts``'
    ``buildRequest``, ``h3`` branch): the canvas, ``ids["mask"]`` as the mask
    and ``ids["video"]`` as the source."""
    c = form["constraints"]
    width, height = inpaint_canvas(form.get("source_width"), form.get("source_height"))
    return {
        **_head(prompt, loras),
        "width": width,
        "height": height,
        "num_frames": _int_or(form.get("frames"), 0),
        "frame_rate": c["frame_rate"]["min"],
        "seed": _int_or(form.get("seed"), -1),
        **_sampling(form),
        "inpaint": {
            "mask_video_id": ids["mask"],
            "source_video_id": ids["video"],
            "window_start_sec": _float_or(form.get("start_sec"), 0.0),
            "audio_strength": _audio_strength(form, "inpaint"),
            "blend_dilation_stage1": _blend(form, "inpaint"),
        },
        **negative_prompt_fields(form["nag"]),
        **generation_settings_fields(c, form["settings"]),
    }


_BUILDERS = {"retake": build_h3_retake_payload, "outpaint": build_h3_outpaint_payload,
             "inpaint": build_h3_inpaint_payload}


def build_h3_edit_payload(kind: str, form: Mapping, ids: Mapping, *, prompt, loras) -> dict:
    """The body of ``kind`` (one of :data:`EDIT_KINDS`)."""
    return _BUILDERS[kind](form, ids, prompt=prompt, loras=loras)


# --------------------------------------------------------------------------- #
# The comfort guides (Outpainting, Inpainting)
# --------------------------------------------------------------------------- #

#: The range Inpainting's guide searches: the panel's H3 frames field
#: (``inpaintWindow.ts``' ``H3_INPAINT_FRAMES_MIN`` / ``H3_INPAINT_FRAMES_MAX``),
#: which ``useInpaintForm.ts`` hands to ``h3ComfortFrames``.
INPAINT_GUIDE_FRAMES: dict = {"min": 22, "max": 345}


def _guide_line(form: Mapping, config, lang: str, width: int, height: int,
                frames_grid: Mapping) -> str:
    """Single's marker at ``width`` x ``height`` with no conditioning, searched
    over ``frames_grid`` (``comfort.single_comfort_frames``), and the
    over-the-guide warning once Frames is past it (``single_comfort_text``).
    ``""`` without a rows line (LTX)."""
    limits = (config or {}).get("limits") if isinstance(config, Mapping) else None
    family = (form.get("scope") or {}).get("engine_family") or ""
    quant = (form.get("weights") or {}).get("transformer_quant_class")
    frames = single_comfort_frames(limits, family, quant, width, height, frames_grid)
    if frames is None:
        return ""
    return single_comfort_text(frames, form.get("frames"), lang)


def outpaint_guide(form: Mapping, config, lang: str = _DEFAULT_LANG) -> str:
    """Outpainting's comfort-limit line: Single's marker at the canvas with no
    conditioning (``useOutpaintForm.ts``' ``comfortFrames``: the panel draws it
    only while the source size is known; the search runs over the served
    frame grid), and the over-the-guide warning once Frames is past it. ``""``
    without ``constraints.outpaint``, without a source size, or without a rows
    line (LTX)."""
    c = form["constraints"]
    if not takes(c, "outpaint"):
        return ""
    if _int_or(form.get("source_width"), 0) <= 0 or _int_or(form.get("source_height"), 0) <= 0:
        return ""
    width, height = outpaint_canvas(form.get("source_width"), form.get("source_height"), form)
    return _guide_line(form, config, lang, width, height, c["num_frames"])


def inpaint_guide(form: Mapping, config, lang: str = _DEFAULT_LANG) -> str:
    """Inpainting's comfort-limit line: Single's marker at the canvas (the
    source size rounded up to multiples of 32) with no conditioning, searched
    over the panel's frames field 22-345 (``useInpaintForm.ts``'
    ``comfortFrames``: drawn only while the canvas is known), and the
    over-the-guide warning once Frames is past it. ``""`` without
    ``constraints.inpaint``, without a source size, or without a rows line
    (LTX)."""
    if not takes(form["constraints"], "inpaint"):
        return ""
    width, height = inpaint_canvas(form.get("source_width"), form.get("source_height"))
    if width <= 0 or height <= 0:
        return ""
    return _guide_line(form, config, lang, width, height, INPAINT_GUIDE_FRAMES)


# --------------------------------------------------------------------------- #
# The handler
# --------------------------------------------------------------------------- #


def make_h3_edit_handler(api: ApiClient, kind: str, lang: str = _DEFAULT_LANG):
    """The generate button's handler of the ``kind`` area. Takes the wiring's
    values (``[prompt, *the tab's seed and sampling, *the area's controls,
    *GenerationShared.tail_inputs()]``) and yields ``(progress, job_id, video_path)``.
    Refuses before any call only what the Gradio flows refuse there: an empty
    prompt, Negative on with no negative text, a missing source (or mask)
    video, a ``<lora:...>`` tag that names no LoRA (or a LoRA list that cannot
    be read)."""
    default_lang = lang
    send = api.generate_chain if kind == "retake" else api.generate

    def generate(*values):
        form = read_h3_edit_form(kind, values)
        lang = form.get("lang") or default_lang
        interval, timeout_s = _resolve_poll(form.get("poll_interval"), form.get("poll_timeout"))
        prompt = form.get("prompt")
        if not prompt or not str(prompt).strip():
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
        for name, path in edit_uploads(kind, form):
            yield L("v2v_msg_uploading" if name == "video" else "h3e_msg_uploading_mask",
                    lang), "", None
            try:
                ids[name] = api.upload_video(path)
            except Exception as exc:
                yield L("msg_upload_failed", lang).format(err=exc), "", None
                return

        payload = build_h3_edit_payload(kind, form, ids, prompt=send_prompt, loras=loras)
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

    generate.__name__ = generate.__qualname__ = f"h3_edit_{kind}_generate"
    return generate
