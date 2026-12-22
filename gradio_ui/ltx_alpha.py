"""LTX 2.5's Alpha Gen for the Gradio UI (the fourth area of the LTX Edit tab):
the names of the area's values, the request body and the handlers of its
generate button and its three exits.

The body is the operation panel's (``webui/src/modes/edit/useAlphaGenForm.ts``'
``prepareRequest``) with two differences: the source goes up whole and the
start is sent as ``window_start_sec`` (the panel uploads the window alone; the
server cuts the same window), and ``seed`` is the tab's (the panel always sends
-1). The prompt, the LoRA, the fps and the size are the server's; of the
Settings values only the six keys ``AlphaGenRequest`` passes through ride, each
on the condition every Gradio send uses (``generation_settings_fields``).

The exits are the operation panel's job-card controls (``jobs/AlphaControls.tsx``)
on the job in the tab's Job ID: ``POST /jobs/{id}/alpha/rgba`` (then the
checkerboard preview and ``rgba.mov`` are downloaded), ``POST
/jobs/{id}/alpha/chroma`` (then its mp4) and ``GET /jobs/{id}/matte``. Every
POST is sent as it is: the server reuses a file made with the same thresholds
(and color), and judges the job, the thresholds and the color (its error line
is shown).

:func:`read_ltx_alpha_form` and :func:`build_ltx_alpha_payload` take values and
ids only and call no ``gr.*``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import httpx

from .api_client import ApiClient
from .constraints import scope_constraints
from .formatting import format_api_error
from .generation_shared import generation_settings_fields, read_tail
from .h3_edit import _float_or, _int_or
from .handlers import _poll_job_until_done, _precheck_reject, _resolve_poll
from .i18n import L, _DEFAULT_LANG

#: The value the generate wiring takes first: the tab's seed (one per tab).
LTX_ALPHA_COMMON_FIELDS: tuple[str, ...] = ("seed",)
#: The area's own values in wiring order. ``start_sec`` is the window's start
#: in the source video.
LTX_ALPHA_FIELDS: tuple[str, ...] = ("video", "start_sec", "frames", "light_mode")

#: The frame-count slider (``useAlphaGenForm.ts``' ``ALPHA_GEN_MIN_FRAMES`` /
#: ``ALPHA_GEN_MAX_FRAMES`` / ``ALPHA_GEN_DEFAULT_FRAMES``; 8n+1 values).
ALPHA_FRAMES_MIN = 9
ALPHA_FRAMES_MAX = 145
ALPHA_FRAMES_DEFAULT = 81

#: The Settings keys ``AlphaGenRequest`` passes through, in the panel's order.
ALPHA_SETTINGS_KEYS: tuple[str, ...] = (
    "attention_backend", "block_swap_prefetch", "keep_resident", "keep_resident_embeddings",
    "fused_gguf_dequant_kernel", "keep_text_conditioning")

#: The two thresholds the exits start on (``AlphaThresholds``' defaults).
TRANSPARENT_THRESHOLD_DEFAULT = 7
OPAQUE_THRESHOLD_DEFAULT = 248
#: The fill colors in the panel's order (``jobs/alphaColors.ts``; the server's
#: ``AlphaChromaColor``) and the one it starts on.
ALPHA_CHROMA_COLORS: tuple[str, ...] = (
    "white", "red", "yellow", "green", "aqua", "blue", "magenta", "black")
ALPHA_CHROMA_COLOR_DEFAULT = "green"

#: The mode name the "Job started" line shows (the panel's sub-tab name).
_MODE = "Alpha Gen"


# --------------------------------------------------------------------------- #
# The values and the bodies
# --------------------------------------------------------------------------- #


def read_ltx_alpha_form(values: Sequence) -> dict:
    """The generate wiring's values by name: :data:`LTX_ALPHA_COMMON_FIELDS`,
    :data:`LTX_ALPHA_FIELDS`, the tail (``generation_shared.read_tail``) and
    ``"constraints"`` (the loaded base model's, from the scope State)."""
    values = list(values)
    names = LTX_ALPHA_COMMON_FIELDS + LTX_ALPHA_FIELDS
    head = dict(zip(names, values[:len(names)]))
    tail = read_tail(values[len(names):])
    return {**head, **tail, "constraints": scope_constraints(tail["scope"])}


def build_ltx_alpha_payload(form: Mapping, video_id: str) -> dict:
    """``POST /generate/alpha``'s body: the source's upload id, the window,
    the seed, light mode and the Settings keys of :data:`ALPHA_SETTINGS_KEYS`
    that differ from the server's defaults. An unreadable frame count is sent
    as 0 and the server's 422 judges it."""
    settings = generation_settings_fields(form["constraints"], form["settings"])
    return {
        "reference_video_id": video_id,
        "window_start_sec": _float_or(form.get("start_sec"), 0.0),
        "num_frames": _int_or(form.get("frames"), 0),
        "seed": _int_or(form.get("seed"), -1),
        "light_mode": bool(form.get("light_mode")),
        **{key: settings[key] for key in ALPHA_SETTINGS_KEYS if key in settings},
    }


def alpha_thresholds_body(transparent, opaque) -> dict:
    """The two thresholds of an exit's body (an unreadable one falls back to
    its default; the server judges the range and the order)."""
    return {"transparent_threshold": _int_or(transparent, TRANSPARENT_THRESHOLD_DEFAULT),
            "opaque_threshold": _int_or(opaque, OPAQUE_THRESHOLD_DEFAULT)}


def alpha_chroma_body(color, transparent, opaque) -> dict:
    """``POST /jobs/{id}/alpha/chroma``'s body: the color, then the thresholds
    (the panel's ``{ color, ...thresholds }``)."""
    return {"color": color, **alpha_thresholds_body(transparent, opaque)}


# --------------------------------------------------------------------------- #
# The handlers
# --------------------------------------------------------------------------- #


def _response_error(resp: httpx.Response, lang: str) -> str:
    try:
        body: object = resp.json()
    except Exception:
        body = resp.text
    return format_api_error(body, lang)


def _failure(exc: Exception, lang: str) -> str:
    """A failed call's line: the server's error envelope when a download got
    an error status, else the exception."""
    if isinstance(exc, httpx.HTTPStatusError):
        return _response_error(exc.response, lang)
    return L("lta_msg_failed", lang).format(err=exc)


def _job_id(value) -> str:
    return str(value).strip() if value else ""


def _made(resp: httpx.Response) -> dict:
    """The thresholds the server made the file with (``AlphaOutputResponse``)."""
    made = resp.json()
    return {"transparent": made.get("transparent_threshold"),
            "opaque": made.get("opaque_threshold")}


def make_ltx_alpha_handler(api: ApiClient, lang: str = _DEFAULT_LANG):
    """The generate button's handler. Takes the wiring's values (``[seed,
    *the area's controls, *GenerationShared.tail_inputs()]``) and yields ``(progress,
    job_id, video_path)``; the video is the job's ``output.mp4`` (the matte's
    preview). Refuses before any call only a missing source video."""
    default_lang = lang

    def ltx_alpha_generate(*values):
        form = read_ltx_alpha_form(values)
        lang = form.get("lang") or default_lang
        interval, timeout_s = _resolve_poll(form.get("poll_interval"), form.get("poll_timeout"))
        if not form.get("video"):
            yield _precheck_reject(L("h3e_msg_video_required", lang)), "", None
            return

        yield L("v2v_msg_uploading", lang), "", None
        try:
            video_id = api.upload_video(str(form["video"]))
        except Exception as exc:
            yield L("msg_upload_failed", lang).format(err=exc), "", None
            return

        payload = build_ltx_alpha_payload(form, video_id)
        try:
            resp = api.generate_alpha(payload)
        except Exception as exc:
            yield L("msg_generate_failed", lang).format(err=exc), "", None
            return
        if resp.status_code == 409:
            yield L("msg_job_busy", lang), "", None
            return
        if resp.status_code >= 400:
            yield _response_error(resp, lang), "", None
            return
        job_id = resp.json()["job_id"]
        yield L("msg_job_started", lang).format(mode=_MODE, job_id=job_id), job_id, None
        yield from _poll_job_until_done(api, job_id, lang, interval, timeout_s)

    return ltx_alpha_generate


def make_ltx_alpha_rgba_handler(api: ApiClient, lang: str = _DEFAULT_LANG):
    """The "Make the transparent video" button: ``(job_id, transparent,
    opaque, lang)`` -> yields ``(message, preview_path, mov_path)``. Refuses
    an empty Job ID before any call."""
    default_lang = lang

    def ltx_alpha_make_rgba(job_id, transparent, opaque, ui_lang=None):
        lang = ui_lang or default_lang
        job_id = _job_id(job_id)
        if not job_id:
            yield _precheck_reject(L("lta_msg_no_job", lang)), None, None
            return
        yield L("lta_msg_making", lang), None, None
        try:
            resp = api.alpha_rgba(job_id, alpha_thresholds_body(transparent, opaque))
        except Exception as exc:
            yield _failure(exc, lang), None, None
            return
        if resp.status_code >= 400:
            yield _response_error(resp, lang), None, None
            return
        made = _made(resp)
        try:
            preview = api.fetch_alpha_preview(job_id)
            mov = api.fetch_alpha_rgba(job_id)
        except Exception as exc:
            yield _failure(exc, lang), None, None
            return
        yield L("lta_msg_rgba_done", lang).format(**made), preview, mov

    return ltx_alpha_make_rgba


def make_ltx_alpha_chroma_handler(api: ApiClient, lang: str = _DEFAULT_LANG):
    """The "Make the fill video" button: ``(job_id, color, transparent,
    opaque, lang)`` -> yields ``(message, video_path, video_path)`` (the
    preview and the file to save are the same mp4). Refuses an empty Job ID
    before any call."""
    default_lang = lang

    def ltx_alpha_make_chroma(job_id, color, transparent, opaque, ui_lang=None):
        lang = ui_lang or default_lang
        job_id = _job_id(job_id)
        if not job_id:
            yield _precheck_reject(L("lta_msg_no_job", lang)), None, None
            return
        yield L("lta_msg_making", lang), None, None
        try:
            resp = api.alpha_chroma(job_id, alpha_chroma_body(color, transparent, opaque))
        except Exception as exc:
            yield _failure(exc, lang), None, None
            return
        if resp.status_code >= 400:
            yield _response_error(resp, lang), None, None
            return
        made = _made(resp)
        try:
            video = api.fetch_alpha_chroma(job_id, color)
        except Exception as exc:
            yield _failure(exc, lang), None, None
            return
        yield L("lta_msg_chroma_done", lang).format(color=color, **made), video, video

    return ltx_alpha_make_chroma


def make_ltx_alpha_matte_handler(api: ApiClient, lang: str = _DEFAULT_LANG):
    """The "Get the matte" button: ``(job_id, lang)`` -> ``(message, None,
    mkv_path)``: the preview is emptied, as the other two exits empty it
    before they make anything (the matte's own preview is the tab's result
    video). Refuses an empty Job ID before any call."""
    default_lang = lang

    def ltx_alpha_get_matte(job_id, ui_lang=None):
        lang = ui_lang or default_lang
        job_id = _job_id(job_id)
        if not job_id:
            return _precheck_reject(L("lta_msg_no_job", lang)), None, None
        try:
            matte = api.fetch_matte(job_id)
        except Exception as exc:
            return _failure(exc, lang), None, None
        return L("lta_msg_matte_done", lang), None, matte

    return ltx_alpha_get_matte
