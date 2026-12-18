"""MiniMax H3 request parts for the Gradio UI -- pure, no ``gradio`` import.

The pieces the Generate tab (single A2V, Ref2VA), the batch A2V and the
H3 screens (the chain, Edit and the batch chain) share, ported from the
operation panel so the two GUIs send the same fields for the same choices:

* which H3 parts the LOADED base model takes -- decided by the keys of its
  ``GET /models`` ``constraints`` alone (``source_audio``, ``reference``,
  ``chain``, ...), never by an engine name (:func:`takes`);
* single-generate A2V's ``source_audio`` block (:func:`source_audio_body`);
* the three Settings rows that ride as request flags
  (:func:`settings_rows_body`, ``shell/accelerationSettings.ts``);
* the Reference (Ref2VA) body and notices
  (``webui/src/modes/single/referenceRules.ts``' ``buildReferenceBody`` /
  ``referenceNotices``). The Gradio form has one multi-file input per kind, so
  a card is a file and its number is its position in that input. Two of the
  panel's rules are deliberately NOT ported:

  - the per-kind 15-second cut (``max_sec``): the engine stops only each file
    at 15 seconds, so a kind's total can exceed 15 (a known difference from the
    panel, ``Docs/MINIMAX_H3_DESIGN.md`` §6.14);
  - the mixed-total cap (12 cards, the panel's ``overTotal``): the panel leaves
    out the cards past it in the order they were ADDED, across the kinds,
    which this form's inputs cannot reproduce; the server's 422 names the cap.

Nothing here refuses a request: what to send is decided here, whether it is
acceptable is the server's 422.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping

import h3_client_math

# --------------------------------------------------------------------------- #
# Which H3 parts the loaded base model takes
# --------------------------------------------------------------------------- #

#: The ``constraints`` keys only MiniMax H3 publishes (``RequestRules.constraints``
#: leaves each out for a family without the part). ``keyframes`` and
#: ``prompt_token_limit`` are published by LTX too, so they are not here.
H3_CONSTRAINT_KEYS: tuple[str, ...] = (
    "source_audio", "chain", "reference", "retake", "outpaint", "inpaint")


def takes(constraints: Mapping | None, key: str) -> bool:
    """Whether the loaded base model's constraints carry ``key`` (one of
    :data:`H3_CONSTRAINT_KEYS`): the one judgment every H3 part of this UI is
    shown and sent on."""
    return isinstance(constraints, Mapping) and isinstance(constraints.get(key), Mapping)


def source_audio_strength_spec(constraints: Mapping | None) -> dict | None:
    """The served ``constraints.source_audio.strength`` slider
    (``{min, max, step, default}``), or ``None`` when the base model takes no
    single-generate A2V."""
    if not takes(constraints, "source_audio"):
        return None
    spec = constraints["source_audio"].get("strength")
    return dict(spec) if isinstance(spec, Mapping) else None


# --------------------------------------------------------------------------- #
# Single-generate A2V (POST /generate's ``source_audio``)
# --------------------------------------------------------------------------- #


def source_audio_strength_value(constraints: Mapping | None, strength) -> float:
    """The Strength slider's value as a float; an unreadable value falls back
    to the served default (the server's own default when nothing is served)."""
    try:
        return float(strength)
    except (TypeError, ValueError):
        spec = source_audio_strength_spec(constraints) or {}
        default = spec.get("default")
        return float(default) if isinstance(default, (int, float)) else 0.5


def source_audio_body(audio_id: str, strength: float) -> dict:
    """``GenerateRequest.source_audio``: ``{"audio_id", "strength"}`` -- the
    operation panel's single A2V on ``/generate`` (``SingleScreen.tsx``)."""
    return {"audio_id": audio_id, "strength": float(strength)}


def single_audio_frames(seconds: float, fps, constraints: Mapping) -> int:
    """The Frames value a ``seconds``-long audio suggests on the served grid
    (``constraints.num_frames``): the largest grid value the audio covers
    (``h3_client_math.suggest_frames_for_single_audio``)."""
    return int(h3_client_math.suggest_frames_for_single_audio(
        seconds, float(fps), constraints["num_frames"]))


# --------------------------------------------------------------------------- #
# The three Settings rows that ride as request flags
# --------------------------------------------------------------------------- #


def settings_rows_body(keep_reference_latents=False, keep_text_conditioning=False,
                       te_combined_read=False) -> dict:
    """The keys of the Settings rows "Keep reference latents resident",
    "Text encoder conditioning cache" and "Text encoder combined read": each
    only when on (every server default is off), so an all-off choice adds no
    key at all. ``keep_text_conditioning`` rides on every family (LTX takes it
    too); the other two are MiniMax H3's, and their rows are hidden and reset
    to off on LTX (gradio_ui/feature_scope.py), so they never reach it."""
    out: dict = {}
    if keep_reference_latents:
        out["keep_reference_latents"] = True
    if keep_text_conditioning:
        out["keep_text_conditioning"] = True
    if te_combined_read:
        out["te_combined_read"] = True
    return out


# --------------------------------------------------------------------------- #
# Reference (Ref2VA)
# --------------------------------------------------------------------------- #

#: The three kinds in body order (pictures, videos, audios).
REFERENCE_KINDS: tuple[str, ...] = ("picture", "video", "audio")
_TAG_NAMES = {"picture": "Picture", "video": "Video", "audio": "Audio"}
#: The kinds as ``h3_client_math.H3Reference`` names them.
_SEQUENCE_KINDS = {"picture": "image", "video": "video", "audio": "audio"}


def reference_tag(kind: str, slot: int) -> str:
    """``<Picture 1>`` / ``<Video 2>`` / ``<Audio 3>`` -- the prompt's tag for a card."""
    return f"<{_TAG_NAMES[kind]} {slot}>"


def _paths(value) -> list[str]:
    """A multi-file input's value as a list of paths (``None`` -> ``[]``; a
    single path is a one-element list)."""
    if not value:
        return []
    if isinstance(value, (str, os.PathLike)):
        return [str(value)]
    return [str(v) for v in value if v]


def reference_files(pictures, videos, audios) -> list[tuple[str, int, str]]:
    """``(kind, slot, path)`` for every file of the three inputs, in body
    order: pictures, videos, audios; within a kind the input's order, which is
    the card number (1-based)."""
    out: list[tuple[str, int, str]] = []
    for kind, value in zip(REFERENCE_KINDS, (pictures, videos, audios)):
        for slot, path in enumerate(_paths(value), start=1):
            out.append((kind, slot, path))
    return out


def references_sent(constraints: Mapping | None, enabled, role, a2v_active) -> bool:
    """Whether the Reference cards go out at all: the base model takes them
    (``constraints.reference``), Enable is on, the loaded transformer is not
    FL2VA (its notice says they are ignored, so they are not sent) and no A2V
    is set (A2V is exclusive). A Hybrid or an unrecognised file
    (``role`` ``None``) sends them. Port of ``referenceRules.ts``' ``sentSlots``
    gate (``isH3`` is the key's presence here)."""
    return (takes(constraints, "reference") and bool(enabled)
            and role != "fl2va" and not a2v_active)


def build_reference_body(uploaded: Iterable[tuple[str, int, str]]) -> list[dict]:
    """``GenerateRequest.references`` from ``(kind, slot, id)`` triples:
    pictures, then videos, then audios, each by card number -- port of
    ``referenceRules.ts``' ``buildReferenceBody`` without ``max_sec`` (the
    15-second cut is not ported)."""
    rank = {kind: i for i, kind in enumerate(REFERENCE_KINDS)}
    return [{"kind": kind, "id": ref_id, "slot": int(slot)}
            for kind, slot, ref_id in sorted(uploaded, key=lambda t: (rank[t[0]], t[1]))]


def sequence_references(files: Iterable[tuple[str, int, str]]) -> list[h3_client_math.H3Reference]:
    """The sent cards as the comfort marker counts them (``sequenceReferences``):
    a picture without seconds, a video or an audio with an unknown length
    (``None``, counted as the 15-second ceiling -- Gradio does not measure them)."""
    return [h3_client_math.H3Reference(_SEQUENCE_KINDS[kind]) for kind, _slot, _path in files]


#: The notice codes in display order (``ReferenceNoticeCode``).
NOTICE_FL2VA = "fl2vaLoaded"
NOTICE_REF2VA = "ref2vaLoaded"
NOTICE_NONE = "noReferences"


def reference_notices(role, enabled, a2v_active, used_count: int) -> list[str]:
    """Port of ``referenceRules.ts``' ``referenceNotices``. Each notice is
    decided on its own (no rule suppresses another):

    * ``fl2vaLoaded``: FL2VA loaded, Enable on, no A2V;
    * ``ref2vaLoaded``: Ref2VA loaded, Enable off;
    * ``noReferences``: Enable on, no A2V, no card used."""
    codes: list[str] = []
    if role == "fl2va" and enabled and not a2v_active:
        codes.append(NOTICE_FL2VA)
    if role == "ref2va" and not enabled:
        codes.append(NOTICE_REF2VA)
    if enabled and not a2v_active and used_count == 0:
        codes.append(NOTICE_NONE)
    return codes


def reference_tag_line(files: Iterable[tuple[str, int, str]]) -> str:
    """One line pairing each card's tag with its file name, in body order
    (each tag in a code span so the Markdown keeps the angle brackets);
    ``""`` when no file is attached."""
    return " · ".join(f"`{reference_tag(kind, slot)}` {os.path.basename(path)}"
                      for kind, slot, path in files)


# --------------------------------------------------------------------------- #
# Weights of the loaded base model (GET /models)
# --------------------------------------------------------------------------- #


def weights_from_models(models_json: Mapping | None) -> dict:
    """``{"transformer_role", "transformer_quant_class"}`` of the LOADED base
    model (the ``base_models[]`` entry flagged ``active``): which known weight
    the selected transformer is (``"fl2va"`` / ``"ref2va"``) and the kind of its
    weights (the comfort line's per-kind key). ``None`` for each when it cannot
    be told."""
    for entry in (models_json or {}).get("base_models") or []:
        if isinstance(entry, Mapping) and entry.get("active"):
            role = entry.get("transformer_role")
            quant = entry.get("transformer_quant_class")
            return {"transformer_role": role if isinstance(role, str) else None,
                    "transformer_quant_class": quant if isinstance(quant, str) else None}
    return {"transformer_role": None, "transformer_quant_class": None}
