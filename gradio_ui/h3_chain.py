"""MiniMax H3's chain (``POST /generate/chain``) for the Gradio UI: the names
of the screen's values, the request body and the handler.

The body is the operation panel's for the same choices
(``webui/src/modes/chained/chainUtils.ts``' ``buildChainRequest`` in its
fixed-overlap mode, plus what ``ChainedScreen.tsx``' ``buildSubmission`` adds
per clip): the shared size, seed and sampling, the clip overlap
(``overlap_pixel_frames``), each clip's keyframe images without a strength, an
opening video with its ``context_frames``, each clip's References, each
clip's A2V audio (a clip's own audio from its start, the long audio from the
clip's start ``S_i`` on it), the Negative and Settings fields, and the Latent
anchor while it applies. None of the LTX seam keys (``overlap_frames``,
``overlap_strength``, ``chunked_upsample``, ``stage2_window``) and none of the
Gradio single body's default keys (``negative_prompt`` with NAG off,
``guidance_scale``, ``pipeline``) ride.

:func:`plan_h3_chain`, :func:`chain_uploads`, :func:`latent_anchor_body` and
:func:`build_h3_chain_payload` take values, paths and ids only and call no
``gr.*`` (the batch chain runs them off the UI thread). Nothing here refuses a
size, a frame count or a clip count: the server's 422 does.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import h3_client_math

from .api_client import ApiClient
from .chain_keyframes import (
    CKF_FIELDS_H3,
    CKF_ROWS,
    conditioning_images,
    keyframe_paths,
    read_chain_keyframes,
    unused_clip_error,
)
from .comfort import single_comfort_frames
from .constraints import frame_rule, pi_h3_locked_values, scope_constraints, split_fast_vae
from .formatting import format_api_error
from .generation_shared import (
    generation_settings_fields,
    h3_sampling_fields,
    negative_prompt_fields,
    read_tail,
    strip_prompt_loras,
)
from .h3_requests import (
    NOTICE_FL2VA,
    NOTICE_NONE,
    NOTICE_REF2VA,
    build_reference_body,
    reference_files,
    reference_notices,
    reference_tag_line,
    references_sent,
    sequence_references,
    takes,
)
from .handlers import _poll_job_until_done, _precheck_reject, _resolve_poll
from .i18n import L, _DEFAULT_LANG
from .presets import CHAIN_MAX_CLIPS

#: The screen's own values in wiring order. ``prompt`` is the shared prompt
#: above the tabs (the first input of the generate wiring); the rest are the
#: screen's controls. ``steps`` / ``shift_video`` / ``shift_audio`` are its
#: sampling row.
H3_CHAIN_HEAD_FIELDS: tuple[str, ...] = (
    "prompt",
    "width", "height", "crop_enabled", "crop_w", "crop_h", "seed",
    "steps", "shift_video", "shift_audio",
    "overlap_pixel_frames",
    "start_video", "context_frames",
    "long_audio",
    "anchor_enabled", "anchor_strength", "anchor_ramp_end",
    "anchor_start", "anchor_end", "anchor_cap_contrast", "anchor_cap_color")

#: One clip slot's values in wiring order: Use, the clip's own prompt, its
#: frame count, its References (pictures, videos, audios; one multi-file input
#: each), its own A2V audio and the A2V Strength.
H3_CHAIN_SLOT_FIELDS: tuple[str, ...] = (
    "enabled", "prompt", "frames", "pictures", "videos", "audios", "audio", "strength")

#: The Reference notice codes -> i18n keys (the Generate tab's).
_REF_NOTICE_KEYS = {NOTICE_FL2VA: "ref_notice_fl2va",
                    NOTICE_REF2VA: "ref_notice_ref2va",
                    NOTICE_NONE: "ref_notice_none"}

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


def _chain_block(constraints: Mapping) -> Mapping:
    """``constraints.chain`` (``{}`` without one)."""
    block = constraints.get("chain") if isinstance(constraints, Mapping) else None
    return block if isinstance(block, Mapping) else {}


def _slider_default(spec, fallback: float) -> float:
    """A served slider's ``default`` (``fallback`` when none is served)."""
    if isinstance(spec, Mapping) and isinstance(spec.get("default"), (int, float)):
        return float(spec["default"])
    return float(fallback)


def overlap_spec(constraints: Mapping) -> Mapping | None:
    """The served ``constraints.chain.overlap_pixel_frames`` choices (the
    frames two neighbouring clips share), or ``None``."""
    spec = _chain_block(constraints).get("overlap_pixel_frames")
    return spec if isinstance(spec, Mapping) else None


def context_spec(constraints: Mapping) -> Mapping | None:
    """The served ``constraints.chain.source_video.context_frames`` choices
    (the frames carried over from an opening video), or ``None``."""
    block = _chain_block(constraints).get("source_video")
    spec = block.get("context_frames") if isinstance(block, Mapping) else None
    return spec if isinstance(spec, Mapping) else None


def latent_anchor_rules(constraints: Mapping) -> Mapping | None:
    """The served ``constraints.chain.latent_anchor``, or ``None``."""
    rules = _chain_block(constraints).get("latent_anchor")
    return rules if isinstance(rules, Mapping) else None


def chain_audio_strength_spec(constraints: Mapping) -> Mapping | None:
    """The served ``constraints.chain.source_audio.strength`` slider
    (``{min, max, step, default}``), or ``None``."""
    block = _chain_block(constraints).get("source_audio")
    spec = block.get("strength") if isinstance(block, Mapping) else None
    return spec if isinstance(spec, Mapping) else None


# --------------------------------------------------------------------------- #
# The values, by name
# --------------------------------------------------------------------------- #


def read_h3_chain_form(values: Sequence) -> dict:
    """The generate wiring's values by name: the head fields
    (:data:`H3_CHAIN_HEAD_FIELDS`), ``"slots"`` (one dict per slot,
    :data:`H3_CHAIN_SLOT_FIELDS`), ``"keyframes"``
    (``chain_keyframes.read_chain_keyframes``), the tail
    (``generation_shared.read_tail``) and ``"constraints"`` (the loaded base
    model's, from the scope State)."""
    values = list(values)
    n_head = len(H3_CHAIN_HEAD_FIELDS)
    n_slot = len(H3_CHAIN_SLOT_FIELDS)
    n_keyframe = len(CKF_FIELDS_H3) * CKF_ROWS
    head = dict(zip(H3_CHAIN_HEAD_FIELDS, values[:n_head]))
    flat = values[n_head:n_head + n_slot * CHAIN_MAX_CLIPS]
    slots = [dict(zip(H3_CHAIN_SLOT_FIELDS, flat[i * n_slot:(i + 1) * n_slot]))
             for i in range(CHAIN_MAX_CLIPS)]
    rest = values[n_head + n_slot * CHAIN_MAX_CLIPS:]
    tail = read_tail(rest[n_keyframe:])
    return {**head, "slots": slots,
            "keyframes": read_chain_keyframes(rest[:n_keyframe], CKF_FIELDS_H3), **tail,
            "constraints": scope_constraints(tail["scope"])}


def _role(form: Mapping):
    return (form.get("weights") or {}).get("transformer_role")


def _pi_h3(form: Mapping) -> str:
    return split_fast_vae((form.get("settings") or {}).get("fast_vae"))[0]


# --------------------------------------------------------------------------- #
# The plan: what each clip sends
# --------------------------------------------------------------------------- #


def plan_h3_chain(form: Mapping) -> dict:
    """What the request is made of, before any upload::

        {"start_video": path | None,
         "clips": [{"slot", "num_frames", "prompt",
                    "keyframes": [...],                     # the clip's images
                    "files":      [(kind, number, path)],   # every attached file
                    "references": [(kind, number, path)],   # the ones sent
                    "audio": path | None, "strength", "offset_frames"}]}

    One entry per slot whose Use is on, in slot order. A clip's audio is its
    own (from its start, ``offset_frames`` 0) or, without one, the long audio
    from the clip's start on it (``h3_client_math.clip_start_frames`` with the
    chosen overlap). A clip's References are not sent on an FL2VA
    transformer, nor on a clip that has audio (``h3_requests.references_sent``,
    the operation panel's ``buildReferenceBody``)."""
    c = form["constraints"]
    role = _role(form)
    enabled = [(number, slot) for number, slot in enumerate(form["slots"], start=1)
               if slot.get("enabled")]
    frames = [_int_or(slot.get("frames"), 0) for _n, slot in enabled]
    starts = h3_client_math.clip_start_frames(frames, _int_or(form.get("overlap_pixel_frames"), 0))
    long_audio = form.get("long_audio") or None
    strength_spec = chain_audio_strength_spec(c)
    clips: list[dict] = []
    for i, (number, slot) in enumerate(enabled):
        own = slot.get("audio") or None
        audio = own or long_audio
        files = reference_files(slot.get("pictures"), slot.get("videos"), slot.get("audios"))
        sent = files if references_sent(c, True, role, audio is not None) else []
        clips.append({
            "slot": number,
            "num_frames": frames[i],
            "prompt": slot.get("prompt"),
            "keyframes": [k for k in form["keyframes"] if k["clip"] == number],
            "files": files,
            "references": sent,
            "audio": audio,
            "strength": _float_or(slot.get("strength"), _slider_default(strength_spec, 0.5)),
            "offset_frames": 0 if own else starts[i],
        })
    return {"start_video": form.get("start_video") or None, "clips": clips}


def chain_uploads(plan: Mapping) -> list[tuple[str, str]]:
    """``(kind, path)`` of every file the request names, each pair once, in
    upload order: the keyframe images, the opening video, the clips' audio, the
    clips' References. ``kind`` is the store (``picture`` / ``video`` /
    ``audio``)."""
    out: list[tuple[str, str]] = []

    def add(kind: str, path) -> None:
        if path and (kind, str(path)) not in out:
            out.append((kind, str(path)))

    for path in keyframe_paths(plan["clips"]):
        add("picture", path)
    add("video", plan.get("start_video"))
    for clip in plan["clips"]:
        add("audio", clip.get("audio"))
    for clip in plan["clips"]:
        for kind, _number, path in clip["references"]:
            add(kind, path)
    return out


# --------------------------------------------------------------------------- #
# The body
# --------------------------------------------------------------------------- #


def latent_anchor_body(form: Mapping, clip_frames: Sequence[int]) -> dict | None:
    """``latent_anchor``, or ``None`` to leave the key out. Sent while the
    loaded base model serves its rule (``constraints.chain.latent_anchor``),
    the box is checked and it can run: no pi-H3 choice locks the sampling and
    there are two clips or more (``useChainForm.ts``; an opening video is no
    reason, 裁定 120). All six values, in the server's order; a frame field
    at 0 or blank takes the default for these clips (``latentAnchor.ts``'
    ``resolveLatentAnchorDefaults``; the blend-in span ends between the chosen
    overlap + 1 and the shortest later clip's length - the overlap; frames
    count from 1, and Gradio's Number shows an empty field as 0), a value
    typed in is sent as it is (the server's 422 judges it)."""
    c = form["constraints"]
    rules = latent_anchor_rules(c)
    if rules is None or not form.get("anchor_enabled"):
        return None
    if pi_h3_locked_values(c, _pi_h3(form)) is not None or len(clip_frames) < 2:
        return None
    ramp = rules.get("ramp_end_frame") or {}
    overlap = _int_or(form.get("overlap_pixel_frames"), 0)
    default_ramp = max(overlap + 1, min(ramp.get("default", 0), min(clip_frames[1:]) - overlap))

    def frame(value, default: int) -> int:
        return default if value is None or value == "" or value == 0 else _int_or(value, default)

    def pct(value, spec) -> int:
        return int(round(_float_or(value, _slider_default(spec, 0))))

    return {
        "strength": _float_or(form.get("anchor_strength"),
                              _slider_default(rules.get("strength"), 1.0)),
        "ramp_end_frame": frame(form.get("anchor_ramp_end"), default_ramp),
        "anchor_start_frame": frame(form.get("anchor_start"), 1),
        "anchor_end_frame": frame(form.get("anchor_end"), clip_frames[0]),
        "cap_contrast_pct": pct(form.get("anchor_cap_contrast"), rules.get("cap_contrast_pct")),
        "cap_color_pct": pct(form.get("anchor_cap_color"), rules.get("cap_color_pct")),
    }


def build_h3_chain_payload(form: Mapping, plan: Mapping, ids: Mapping, *,
                           prompt, loras) -> dict:
    """``POST /generate/chain``'s body for MiniMax H3. ``ids`` maps each
    :func:`chain_uploads` pair to its upload id; ``prompt`` / ``loras`` are the
    shared prompt with its ``<lora:...>`` tags taken out and those tags."""
    c = form["constraints"]
    settings = form["settings"]
    picture_ids = {path: upload_id for (kind, path), upload_id in ids.items()
                   if kind == "picture"}
    clips: list[dict] = []
    for clip in plan["clips"]:
        entry: dict = {"num_frames": clip["num_frames"]}
        if clip["prompt"] and str(clip["prompt"]).strip():
            entry["prompt"] = clip["prompt"]
        if clip["keyframes"]:
            entry["conditioning_images"] = conditioning_images(clip["keyframes"], picture_ids)
        if clip["references"]:
            entry["references"] = build_reference_body(
                (kind, number, ids[(kind, str(path))])
                for kind, number, path in clip["references"])
        if clip["audio"]:
            entry["source_audio"] = {"audio_id": ids[("audio", str(clip["audio"]))],
                                     "strength": clip["strength"],
                                     "offset_frames": clip["offset_frames"]}
        clips.append(entry)

    payload: dict = {
        "prompt": prompt,
        "width": _int_or(form.get("width"), 0),
        "height": _int_or(form.get("height"), 0),
        "frame_rate": c["frame_rate"]["min"],
        "seed": _int_or(form.get("seed"), -1),
        **h3_sampling_fields(c, settings, form.get("steps"), form.get("shift_video"),
                             form.get("shift_audio")),
        "overlap_pixel_frames": _int_or(form.get("overlap_pixel_frames"), 0),
        "clips": clips,
        **negative_prompt_fields(form["nag"]),
        **generation_settings_fields(c, settings),
    }
    crop_w = _int_or(form.get("crop_w"), 0)
    crop_h = _int_or(form.get("crop_h"), 0)
    if form.get("crop_enabled") and crop_w > 0 and crop_h > 0:
        payload["crop_output"] = {"width": crop_w, "height": crop_h}
    if plan["start_video"]:
        payload["source_video"] = {"video_id": ids[("video", str(plan["start_video"]))],
                                   "context_frames": _int_or(form.get("context_frames"), 0)}
    if loras:
        payload["loras"] = loras
    anchor = latent_anchor_body(form, [clip["num_frames"] for clip in plan["clips"]])
    if anchor is not None:
        payload["latent_anchor"] = anchor
    return payload


# --------------------------------------------------------------------------- #
# The lines under the controls
# --------------------------------------------------------------------------- #


def _frames_text(frames, fps: float, lang: str) -> str:
    """``39 frames (1.63s)``: a frame count with its seconds, a half rounded up."""
    n = _int_or(frames, 0)
    return L("h3c_frames_secs", lang).format(
        frames=n, secs=f"{math.floor(n * 100 / fps + 0.5) / 100:.2f}")


def frame_choices(spec: Mapping, constraints: Mapping, lang: str) -> list[tuple[str, int]]:
    """A served ``{min, max, step, default}`` of frame counts as a radio's
    choices, each labelled with its seconds (:func:`overlap_spec`,
    :func:`context_spec`)."""
    fps = constraints["frame_rate"]["min"]
    return [(_frames_text(n, fps, lang), n)
            for n in range(int(spec["min"]), int(spec["max"]) + 1, int(spec["step"]))]


def chain_summary(form: Mapping, plan: Mapping, config, lang: str = _DEFAULT_LANG
                  ) -> tuple[str, str, str, str, str]:
    """The five lines the screen shows for these values:
    ``(rule, guide, tags, notice, anchor_note)``.

    * ``rule``: the size multiple, the clip grid, the lengths clip 1 (with
      and without an opening video: a batch row brings its own) and the later
      clips take, the chosen overlap and carried-over frames with their
      seconds;
    * ``guide``: each clip's comfort-limit guide (Single's marker at the clip's
      length with the clip's keyframe images -- none on the first clip after
      an opening video -- and its sent References, ``ChainedScreen.tsx``'
      ``clipSequenceInputs``), and the clips past it;
    * ``tags``: each clip's References' tags and file names;
    * ``notice``: the Reference notices (``referenceNotices``);
    * ``anchor_note``: why the Latent anchor cannot run (pi-H3 first, then a
      single clip; ``latentAnchorUnavailableReason``).

    Every line is ``""`` when it has nothing to say (all five off a base model
    without the chain key)."""
    c = form["constraints"]
    if not takes(c, "chain"):
        return "", "", "", "", ""
    nf = c["num_frames"]
    fps = c["frame_rate"]["min"]
    overlap = _int_or(form.get("overlap_pixel_frames"), 0)
    context = _int_or(form.get("context_frames"), 0)
    # The shortest clips h3_chain_math.compute_h3_chain_layout accepts: one grid
    # step past a fixed head; clip 1 without one holds the overlap it hands over.
    rule = L("h3c_rule_line", lang).format(
        m=c["dimension_multiple"], rule=frame_rule(c), max=nf["max"],
        first=max(nf["min"], overlap), first_video=context + nf["step"],
        later=overlap + nf["step"],
        overlap=_frames_text(overlap, fps, lang), context=_frames_text(context, fps, lang))

    limits = (config or {}).get("limits") if isinstance(config, Mapping) else None
    family = (form.get("scope") or {}).get("engine_family") or ""
    quant = (form.get("weights") or {}).get("transformer_quant_class")
    lines: list[str] = []
    over: list[str] = []
    for i, clip in enumerate(plan["clips"]):
        frames = single_comfort_frames(
            limits, family, quant, form.get("width"), form.get("height"), nf,
            keyframe_count=0 if i == 0 and plan["start_video"] else len(clip["keyframes"]),
            references=sequence_references(clip["references"]))
        if frames is None:
            continue
        lines.append(L("h3c_comfort_line", lang).format(n=clip["slot"], frames=frames))
        if clip["num_frames"] > frames:
            over.append(str(clip["slot"]))
    if over:
        lines.append(f"{L('h3c_comfort_over', lang).format(clips=', '.join(over))}"
                     f" — **{L('h3_comfort_over', lang)}**")
    guide = "\n\n".join(lines)

    tags = "\n\n".join(f"{L('clip' + str(clip['slot']), lang)}: {reference_tag_line(clip['files'])}"
                       for clip in plan["clips"] if clip["files"])

    notice = ""
    if takes(c, "reference"):
        plain = [clip for clip in plan["clips"] if not clip["audio"]]
        enabled = any(clip["files"] for clip in plan["clips"])
        a2v_active = (any(clip["audio"] for clip in plan["clips"])
                      and not any(clip["files"] for clip in plain))
        used = sum(len(clip["files"]) for clip in plain)
        codes = reference_notices(_role(form), enabled, a2v_active, used)
        notice = "\n\n".join(L(_REF_NOTICE_KEYS[code], lang) for code in codes)

    anchor_note = ""
    if pi_h3_locked_values(c, _pi_h3(form)) is not None:
        anchor_note = L("h3c_anchor_note_pi_h3", lang)
    elif len(plan["clips"]) < 2:
        anchor_note = L("h3c_anchor_note_single", lang)
    return rule, guide, tags, notice, anchor_note


# --------------------------------------------------------------------------- #
# The handler
# --------------------------------------------------------------------------- #


def _upload_role(kind: str, path: str, plan: Mapping) -> str:
    """What an upload is for: ``keyframe``, ``start_video``, ``audio`` (a
    clip's A2V) or ``reference`` -- it picks the progress line's existing
    words."""
    if kind == "picture" and path in keyframe_paths(plan["clips"]):
        return "keyframe"
    if kind == "video" and path == str(plan.get("start_video") or ""):
        return "start_video"
    if kind == "audio" and path in {str(c["audio"]) for c in plan["clips"] if c["audio"]}:
        return "audio"
    return "reference"


def make_h3_chain_handler(api: ApiClient, lang: str = _DEFAULT_LANG):
    """The generate button's handler. Takes the wiring's values
    (``[prompt, *the screen's controls, *GenerationShared.tail_inputs()]``) and yields
    ``(progress, job_id, video_path)``. Refuses before any call only what the
    Gradio flows always refuse there: an empty prompt, Negative on with no
    negative text, a ``<lora:...>`` tag that names no LoRA (or a LoRA list
    that cannot be read), a keyframe image on a clip that is not in use."""
    default_lang = lang

    def h3_chain_generate(*values):
        form = read_h3_chain_form(values)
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
        send_prompt, loras, lora_err = strip_prompt_loras(api, prompt, lang, form["settings"])
        if lora_err is not None:
            yield _precheck_reject(lora_err), "", None
            return

        plan = plan_h3_chain(form)
        err = unused_clip_error(form["keyframes"], [clip["slot"] for clip in plan["clips"]], lang)
        if err is not None:
            yield _precheck_reject(err), "", None
            return
        uploads = chain_uploads(plan)
        uploaders = {"picture": api.upload_image, "video": api.upload_video,
                     "audio": api.upload_audio}
        roles = [_upload_role(kind, path, plan) for kind, path in uploads]
        ref_total = roles.count("reference")
        ref_index = keyframe_index = 0
        ids: dict = {}
        for (kind, path), role in zip(uploads, roles):
            if role == "keyframe":
                keyframe_index += 1
                yield L("msg_uploading_keyframe", lang).format(
                    i=keyframe_index, n=roles.count("keyframe")), "", None
            elif role == "start_video":
                yield L("v2v_msg_uploading", lang), "", None
            elif role == "audio":
                yield L("a2v_msg_uploading", lang), "", None
            else:
                ref_index += 1
                yield L("ref_msg_uploading", lang).format(i=ref_index, n=ref_total), "", None
            try:
                ids[(kind, path)] = uploaders[kind](path)
            except Exception as exc:
                yield L("msg_upload_failed", lang).format(err=exc), "", None
                return

        payload = build_h3_chain_payload(form, plan, ids, prompt=send_prompt, loras=loras)
        try:
            resp = api.generate_chain(payload)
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
        yield L("msg_chain_started", lang).format(n=len(payload["clips"]), job_id=job_id), job_id, None
        yield from _poll_job_until_done(api, job_id, lang, interval, timeout_s)

    return h3_chain_generate
