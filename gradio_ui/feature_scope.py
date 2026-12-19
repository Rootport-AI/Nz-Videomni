"""Server feature name -> Gradio control: the ONE place a declared feature
limitation turns into a closed piece of this UI.

Mirror of the WebView2 frontend's ``webui/src/shell/featureScope.ts``: the
server names FEATURES (``prune_vaed``, ``two_stage_hq``, ...) because that is
what a request field is, while a GUI has controls. This module is the
translation, and it is the only place in :mod:`gradio_ui` allowed to know a
server feature name — every caller receives a finished set of control ids.

Hiding a control is only half the job: a Gradio component keeps SENDING its
value while invisible, so a choice made on a base model that supports the
feature would keep riding along after a switch, to be refused with 422 or
ignored on every job. Hence :data:`RESET_VALUES`: a hidden control is also
written back to the server default.

Two exceptions to "back to the server default", each noted at its entry:

* a layout block that holds no value (the reference-video accordion, the LTX
  Edit tab's Alpha Gen area) is only hidden -- its :data:`RESET_VALUES` entry
  is ``None``, "write no value";
* the NAG method radio goes to ``"vsf"``, not to the server default
  ``"nag"``: a base model that refuses the NAG method (MiniMax H3) takes the
  VSF negative prompt, so the hidden radio is moved onto the method that still
  runs there (the operation panel moves its choice the same way).

A feature with no control here is simply absent from the table rather than
listed with an empty tuple — ``two_stage_hq`` (the quality radio already falls
back to distilled) is a name a live backend publishes that this UI has
nothing to close.
Unknown names are ignored for the same reason the frontend ignores
them: a build of this UI is older than the server it talks to more often than
the reverse, so an unrecognised name is the ordinary case, not an error.
"""

from __future__ import annotations

from typing import Iterable

from .adapters import ADAPTER_NONE
from .handlers import SPARK_H3_FULL_STEPS_DEFAULT, SPARK_H3_RATIO_PERCENT_DEFAULT
from .presets import KF_MAX_SLOTS, KF_STRENGTH_DEFAULT

#: Feature name -> the control id(s) it closes. Control ids are defined here
#: and nowhere else; ``ui.py`` maps them to components.
FEATURE_UI: dict[str, tuple[str, ...]] = {
    "prune_vaed": ("accel_vae",),
    "keep_resident_embeddings": ("accel_keep_resident_embeddings",),
    "vram16_mode": ("accel_vram16",),
    # MiniMax H3 only: both LTX families name ``pi_h3``. The radio alone; its
    # warning line follows the radio's own .change (ui.py), not this table.
    "pi_h3": ("accel_pi_h3",),
    # The same radio carries Sol-H3-VAE (the "Fast VAE" row); both LTX
    # families name ``sol_vae`` too.
    "sol_vae": ("accel_pi_h3",),
    # MiniMax H3 only: both LTX families name ``spark_h3``. The toggle and its
    # two sliders (the sliders are shown whenever the toggle's row is, on or
    # off).
    "spark_h3": ("accel_spark_h3", "accel_spark_h3_ratio",
                 "accel_spark_h3_full_steps"),
    # Published by the family without GGUF weights (MiniMax H3). The server
    # ignores the value rather than 422-ing it; it is hidden because the
    # control can do nothing there.
    "fused_gguf_dequant_kernel": ("accel_fused_dequant",),
    # One strength slider per keyframe slot; a base model without keyframe
    # strength (MiniMax H3) closes all of them.
    "keyframe_strength": tuple(
        f"kf_strength_{i}" for i in range(1, KF_MAX_SLOTS + 1)),
    # The Generate tab's reference-video (IC-LoRA) accordion and the control
    # adapter dropdown inside it (MiniMax H3 refuses reference_video_id). The
    # accordion holds no value (RESET_VALUES None); the dropdown goes back to
    # "None", which also clears the reference video (ui.py on_adapter_change).
    "reference_video": ("gen_iclora_accordion", "gen_iclora_adapter"),
    # The NAG method radio of the shared Negative Prompt accordion: a base
    # model that refuses the NAG method (MiniMax H3) still takes VSF.
    "nag": ("nag_method",),
    # MiniMax H3 only (both LTX families name them): the Settings rows
    # "Keep reference latents resident" and "Text encoder combined read".
    "keep_reference_latents": ("accel_keep_reference_latents",),
    "te_combined_read": ("accel_te_combined_read",),
    # LTX 2.5 only (LTX 2.3 and MiniMax H3 name it): the LTX Edit tab's Alpha
    # Gen area (gradio_ui/ltx_edit_ui.py). It holds no value of its own: its
    # controls are sent only by its own buttons.
    "alpha_gen": ("ltx_alpha_accordion",),
}

#: The value a hidden control is reset to — the server's own default for the
#: field it feeds, so an invisible control cannot keep a value that is
#: refused with 422 or ignored on the wire. Every id named in
#: :data:`FEATURE_UI` must appear here. The type is as wide as the controls
#: are: a radio resets to a string literal, a checkbox to a bool, a slider to
#: a float; ``None`` is a block without a value (it is only hidden).
RESET_VALUES: dict[str, str | bool | float | None] = {
    "accel_vae": "default",
    "accel_keep_resident_embeddings": False,
    # Reset to the H3 default (on), not False: the handler sends the key only
    # when the box is OFF, so a hidden box at its default puts nothing on the
    # wire and LTX never sees vram16_mode.
    "accel_vram16": True,
    # Reset to "off" (the server default): the handler sends the key only
    # when it is not "off", so a hidden radio puts nothing on the wire.
    "accel_pi_h3": "off",
    # Reset to off (the server default): the handlers send the three Spark-H3
    # keys only when the toggle is on. The sliders go back to their defaults
    # (the ratio slider is a percent) so they show those again on H3.
    "accel_spark_h3": False,
    "accel_spark_h3_ratio": SPARK_H3_RATIO_PERCENT_DEFAULT,
    "accel_spark_h3_full_steps": SPARK_H3_FULL_STEPS_DEFAULT,
    # Reset to the default (on): the handlers send the key only when the box
    # is OFF, so a hidden box puts nothing on the wire.
    "accel_fused_dequant": True,
    # Reset to the LTX default, not to "no strength": the handler sends the
    # key only when a slot differs from it, so a hidden slider at its default
    # puts nothing on the wire and H3 never sees strength.
    **{f"kf_strength_{i}": KF_STRENGTH_DEFAULT
       for i in range(1, KF_MAX_SLOTS + 1)},
    # A layout block: nothing to write back, it is only hidden.
    "gen_iclora_accordion": None,
    # No control adapter: the handlers then send no reference_video_id.
    "gen_iclora_adapter": ADAPTER_NONE,
    # The exception to "the server default" (see the module docstring): VSF,
    # the method a base model that refuses NAG still runs.
    "nag_method": "vsf",
    # Reset to off (the server default): the handlers send each key only when
    # it is on, so a hidden box puts nothing on the wire.
    "accel_keep_reference_latents": False,
    "accel_te_combined_read": False,
    # A layout block: nothing to write back, it is only hidden.
    "ltx_alpha_accordion": None,
}

#: Every gated control id, in :data:`FEATURE_UI` order and deduplicated. This
#: is the order ``ui.py`` appends the gated components to its refresh output
#: list in, so the two stay in step.
GATED_CONTROLS: tuple[str, ...] = tuple(dict.fromkeys(
    control for controls in FEATURE_UI.values() for control in controls))


def hidden_controls(unsupported: Iterable[str]) -> frozenset[str]:
    """The control ids the active base model's ``unsupported_features`` hides.

    Unknown feature names are ignored, so the ordinary case (a base model whose
    limitations this UI has no control for, or a backend that publishes no list
    at all) answers with an empty set and no special-casing anywhere."""
    hidden: set[str] = set()
    for name in unsupported or ():
        hidden.update(FEATURE_UI.get(name, ()))
    return frozenset(hidden)
