"""What the generation screens of the Gradio UI share — both the MiniMax H3
screens (the chain, Edit and the batch chain) and the LTX screens (Edit LTX,
Alpha Gen, Batch i2v and Batch i2v-long): the hand-over of the controls that
live outside each screen, and the request parts their sends are built from.

Each screen that wires against :class:`GenerationShared` is built in two steps,
as ``ui.py`` is (controls first, then ``# ---- events ----``): ``build_…(reg)``
places the screen's controls inside ``gr.Tabs()``, and ``wire_…(controls,
shared)`` wires them once the Settings tab exists. :class:`GenerationShared` is
what ``ui.py`` hands to the second step.

Every generate / start wiring using it takes ``[*its own controls,
*shared.tail_inputs()]`` (with ``shared.prompt`` first on every screen that
sends a prompt; Alpha Gen omits it); the handler reads the tail back by name
(:func:`read_tail`), so no wiring indexes its inputs from the end. The request
parts:

* MiniMax H3 screens only — the three sampling values
  (:func:`h3_sampling_fields`): none while a pi-H3 choice locks them (the
  server fills them in);
* the seven Negative fields (:func:`negative_prompt_fields`): only while NAG is
  on, as the operation panel's ``nagRequestFields``;
* the Settings fields (:func:`generation_settings_fields`): each key on the
  same condition ``handlers.build_generate_payload`` sends it on, the Dynamic
  Prompts keys last;
* the prompt's ``<lora:...>`` tags (:func:`strip_prompt_loras`; while Dynamic
  Prompts is on, its dynamic tags stay in the prompt for the server).

Dynamic Prompts' three Settings checkboxes close
:data:`GENERATION_SETTINGS_FIELDS` (and ``ui.py``'s ``settings``), its keys
close :func:`generation_settings_fields` and its tag rule lives in
:func:`strip_prompt_loras`, to which a screen hands the Settings values it
already reads (``form["settings"]``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import gradio as gr

from .api_client import ApiClient
from .constraints import (
    pi_h3_locked_values,
    pi_h3_sampling_updates,
    sampling_payload,
    scope_constraints,
    split_fast_vae,
)
from .dynamic_prompts import DYNAMIC_PROMPTS_FIELDS, dynamic_prompts_fields
from .h3_requests import settings_rows_body
from .handlers import (
    ATTENTION_BACKEND_DEFAULT,
    BLOCK_SWAP_PREFETCH_DEFAULT,
    EMBED_MP4_METADATA_DEFAULT,
    FUSED_GGUF_DEQUANT_KERNEL_DEFAULT,
    KEEP_RESIDENT_DEFAULT,
    KEEP_RESIDENT_EMBEDDINGS_DEFAULT,
    VRAM16_MODE_DEFAULT_H3,
    _LORA_TOKEN_RE,
    parse_prompt_loras,
    spark_h3_payload,
)
from .i18n import L

#: The shared Negative Prompt accordion's seven controls, in request order
#: (``negative`` is the text box, ``neg_method`` the NAG / VSF radio).
NAG_FIELDS: tuple[str, ...] = (
    "negative_prompt", "nag_enabled", "nag_scale", "nag_tau", "nag_alpha",
    "neg_method", "vsf_scale")

#: The Settings tab's per-job controls shared by the MiniMax H3 screens and the
#: LTX screens (Edit LTX, Alpha Gen, Batch i2v, Batch i2v-long), in this order.
#: ``fast_vae`` is the "Fast VAE" radio (pi-H3 and Sol-H3-VAE,
#: ``constraints.split_fast_vae``). Controls hidden by the active base model
#: (such as ``vae_mode``, ``keep_resident_embeddings`` and
#: ``fused_gguf_dequant_kernel`` on MiniMax H3, or the MiniMax H3 controls on
#: LTX) are reset to their defaults there (``feature_scope.py``), so their keys
#: do not appear: every value is handed over and each key's own condition
#: decides. The three Dynamic Prompts checkboxes close the tuple
#: (``dynamic_prompts.DYNAMIC_PROMPTS_FIELDS``).
GENERATION_SETTINGS_FIELDS: tuple[str, ...] = (
    "attention_backend", "block_swap_prefetch", "keep_resident", "fused_gguf_dequant_kernel",
    "vae_mode", "keep_resident_embeddings", "embed_mp4_metadata", "vram16_mode", "fast_vae",
    "spark_h3", "spark_h3_ratio_percent", "spark_h3_full_steps",
    "keep_reference_latents", "keep_text_conditioning", "te_combined_read",
    *DYNAMIC_PROMPTS_FIELDS)

#: What a tab that comes and goes with the loaded base model is built with
#: (``visible``); the tab's scope wiring shows it. Built with ``True`` or
#: ``False``, its button can stay as it was built: Gradio 6.19 leaves the button
#: of a tab it has not drawn (one not opened yet), 6.34 puts it back when the
#: tab is hidden.
TAB_HIDDEN = "hidden"

#: The States and the two poll Numbers between the Negative controls and the
#: Settings controls in :meth:`GenerationShared.tail_inputs`.
_TAIL_MIDDLE: tuple[str, ...] = ("scope", "weights", "lang", "poll_interval", "poll_timeout")

#: How many values :meth:`GenerationShared.tail_inputs` hands over.
TAIL_LENGTH = len(NAG_FIELDS) + len(_TAIL_MIDDLE) + len(GENERATION_SETTINGS_FIELDS)


@dataclass(frozen=True)
class GenerationShared:
    """The controls outside a generation screen that its wiring reads
    (``ui.py`` builds one after the Settings tab and hands it to the MiniMax H3
    screens and the LTX screens: Edit LTX / Alpha Gen, Batch i2v and
    Batch i2v-long)."""

    api: ApiClient
    #: The shared prompt above the tabs.
    prompt: gr.Textbox
    #: The Negative Prompt accordion's seven controls, in :data:`NAG_FIELDS` order.
    nag: tuple
    config_state: gr.State
    gen_scope_state: gr.State
    gen_weights_state: gr.State
    #: The language, copied from its dropdown. What follows the language is
    #: wired to this State, never to the dropdown (:func:`wire_together`).
    lang_state: gr.State
    poll_interval: gr.Number
    poll_timeout: gr.Number
    #: The Fast VAE radio (also in ``settings``) and its copy, the pi-H3
    #: lock's trigger (as the language's).
    fast_vae: gr.Radio
    fast_vae_state: gr.State
    #: The Settings controls, in :data:`GENERATION_SETTINGS_FIELDS` order.
    settings: tuple
    on_generate_btn_start: Callable
    make_generate_btn_restore: Callable

    def tail_inputs(self) -> list:
        """``[*nag, gen_scope_state, gen_weights_state, lang_state,
        poll_interval, poll_timeout, *settings]`` -- the end of every shared
        generation wiring's inputs (:func:`read_tail` reads it back)."""
        return [*self.nag, self.gen_scope_state, self.gen_weights_state,
                self.lang_state, self.poll_interval, self.poll_timeout,
                *self.settings]


def read_tail(values: Sequence) -> dict:
    """The values of :meth:`GenerationShared.tail_inputs`, by name:
    ``{"nag": {...}, "scope", "weights", "lang", "poll_interval",
    "poll_timeout", "settings": {...}}``. A list of another length is a wiring
    mistake (``ValueError``)."""
    values = list(values)
    if len(values) != TAIL_LENGTH:
        raise ValueError(f"expected {TAIL_LENGTH} tail values, got {len(values)}")
    n_nag = len(NAG_FIELDS)
    n_mid = len(_TAIL_MIDDLE)
    middle = dict(zip(_TAIL_MIDDLE, values[n_nag:n_nag + n_mid]))
    return {
        "nag": dict(zip(NAG_FIELDS, values[:n_nag])),
        **middle,
        "settings": dict(zip(GENERATION_SETTINGS_FIELDS, values[n_nag + n_mid:])),
    }


def h3_sampling_fields(constraints: Mapping, settings: Mapping,
                       steps, shift_video, shift_audio) -> dict:
    """MiniMax H3 screens only — ``num_inference_steps`` / ``shift_video`` /
    ``shift_audio``: none while the Fast VAE radio's pi-H3 choice locks them
    (``pi_h3`` rides instead, :func:`generation_settings_fields`), else
    ``constraints.sampling_payload``."""
    pi_h3, _sol = split_fast_vae(settings.get("fast_vae"))
    if pi_h3_locked_values(constraints, pi_h3) is not None:
        return {}
    return sampling_payload(constraints, steps, shift_video, shift_audio)


def negative_prompt_fields(nag: Mapping) -> dict:
    """The seven Negative fields while NAG is on, none while it is off (the
    operation panel's ``nagRequestFields``; ``negative_prompt`` rides only
    with them)."""
    if not nag.get("nag_enabled"):
        return {}
    return {
        "negative_prompt": nag.get("negative_prompt") or "",
        "nag_enabled": True,
        "nag_scale": float(nag["nag_scale"]),
        "nag_tau": float(nag["nag_tau"]),
        "nag_alpha": float(nag["nag_alpha"]),
        "neg_method": nag["neg_method"],
        "vsf_scale": float(nag["vsf_scale"]),
    }


def generation_settings_fields(constraints: Mapping, settings: Mapping) -> dict:
    """The Settings keys of a shared generation send (MiniMax H3 screens and
    LTX Edit / Alpha Gen), each on the condition
    ``handlers.build_generate_payload`` sends it on (only when it differs from
    the server default; ``pi_h3`` only while it locks the sampling; ``sol_vae``
    only when on; Spark-H3 and the three rows only when on; the Dynamic Prompts
    keys only while it is on), in that function's order.
    ``tests/test_gradio_h3_chain.py``, ``tests/test_gradio_ltx_edit.py`` and
    ``tests/test_gradio_dynamic_prompts.py`` pin the two against each other."""
    s = settings
    out: dict = {}
    if s["attention_backend"] != ATTENTION_BACKEND_DEFAULT:
        out["attention_backend"] = s["attention_backend"]
    if s["block_swap_prefetch"] != BLOCK_SWAP_PREFETCH_DEFAULT:
        out["block_swap_prefetch"] = bool(s["block_swap_prefetch"])
    if s["keep_resident"] != KEEP_RESIDENT_DEFAULT:
        out["keep_resident"] = bool(s["keep_resident"])
    if s["fused_gguf_dequant_kernel"] != FUSED_GGUF_DEQUANT_KERNEL_DEFAULT:
        out["fused_gguf_dequant_kernel"] = bool(s["fused_gguf_dequant_kernel"])
    if s["vae_mode"] != "default":
        out["vae_mode"] = s["vae_mode"]
    if bool(s["keep_resident_embeddings"]) != KEEP_RESIDENT_EMBEDDINGS_DEFAULT:
        out["keep_resident_embeddings"] = bool(s["keep_resident_embeddings"])
    if bool(s["embed_mp4_metadata"]) != EMBED_MP4_METADATA_DEFAULT:
        out["embed_mp4_metadata"] = bool(s["embed_mp4_metadata"])
    if bool(s["vram16_mode"]) != VRAM16_MODE_DEFAULT_H3:
        out["vram16_mode"] = bool(s["vram16_mode"])
    pi_h3, sol_vae = split_fast_vae(s["fast_vae"])
    if pi_h3_locked_values(constraints, pi_h3) is not None:
        out["pi_h3"] = pi_h3
    if sol_vae:
        out["sol_vae"] = True
    out.update(spark_h3_payload(bool(s["spark_h3"]), s["spark_h3_ratio_percent"],
                                s["spark_h3_full_steps"]))
    out.update(settings_rows_body(bool(s["keep_reference_latents"]),
                                  bool(s["keep_text_conditioning"]),
                                  bool(s["te_combined_read"])))
    out.update(dynamic_prompts_fields(s["dynamic_prompts_enabled"],
                                      s["dynamic_prompts_link_seed"],
                                      s["dynamic_prompts_write_template"]))
    return out


def strip_prompt_loras(api: ApiClient, prompt, lang: str,
                       settings: Mapping) -> tuple[str, list[dict], str | None]:
    """The prompt's ``<lora:...>`` tags taken out: ``(prompt, loras, error)``.
    ``GET /loras`` is read only when a tag is present, so a tag-free prompt is
    returned as it is with no call. ``error`` is a localized line (the LoRA
    list could not be read, or a tag names an unknown LoRA) meaning "send
    nothing". The block of ``handlers.make_chain_handler`` made a function.
    ``settings`` is the send's Settings values
    (:data:`GENERATION_SETTINGS_FIELDS`): while its Dynamic Prompts checkbox is
    on, the dynamic tags stay in the prompt for the server
    (``parse_prompt_loras``' ``skip_dynamic_variants``)."""
    if not _LORA_TOKEN_RE.search(prompt or ""):
        return prompt, [], None
    try:
        lora_list = api.list_loras()
    except Exception as exc:
        return prompt, [], L("lora_msg_list_failed", lang).format(err=exc)
    known = [e.get("name") for e in (lora_list or [])
             if isinstance(e, dict) and e.get("name")]
    send_prompt, loras, err = parse_prompt_loras(
        prompt, known, lang,
        skip_dynamic_variants=bool(settings.get("dynamic_prompts_enabled")))
    if err is not None:
        return prompt, [], err
    return send_prompt, loras, None


@dataclass
class SamplingRow:
    """An H3 screen's three sampling sliders and its "fixed because pi-H3"
    caption."""

    steps: gr.Slider
    shift_video: gr.Slider
    shift_audio: gr.Slider
    lock_caption: gr.Markdown


def build_sampling_row(reg) -> SamplingRow:
    """The three sliders in a row and the caption under them, built with the
    Generate tab's look before ``GET /models`` (steps fixed, no shift sliders);
    :func:`wire_sampling_row` puts the served range and default in."""
    with gr.Row():
        steps = reg(gr.Slider(1, 50, value=8, step=1, label=L("lbl_steps"),
                              interactive=False), "lbl_steps")
        shift_video = reg(gr.Slider(1.0, 20.0, value=12.0, step=0.1,
                                    label=L("lbl_shift_video"), visible=False),
                          "lbl_shift_video")
        shift_audio = reg(gr.Slider(1.0, 20.0, value=3.0, step=0.1,
                                    label=L("lbl_shift_audio"), visible=False),
                          "lbl_shift_audio")
    lock_caption = reg(gr.Markdown(L("cap_pi_h3_lock"), visible=False),
                       "cap_pi_h3_lock", "value")
    return SamplingRow(steps, shift_video, shift_audio, lock_caption)


def sampling_row_updates(scope, fast_vae) -> tuple:
    """The four updates of a sampling row for the loaded base model and the
    Fast VAE radio (``constraints.pi_h3_sampling_updates``)."""
    pi_h3, _sol = split_fast_vae(fast_vae)
    return pi_h3_sampling_updates(scope_constraints(scope), pi_h3)


def wire_sampling_row(row: SamplingRow, shared: GenerationShared) -> None:
    """Two wirings, both :func:`sampling_row_updates`: the loaded base model
    changed, and the Fast VAE radio changed. The Generate tab's own wirings
    are not touched."""
    outputs = [row.steps, row.shift_video, row.shift_audio, row.lock_caption]
    inputs = [shared.gen_scope_state, shared.fast_vae]
    shared.gen_scope_state.change(sampling_row_updates, inputs=inputs, outputs=outputs,
                                  show_progress="hidden")
    shared.fast_vae_state.change(sampling_row_updates, inputs=inputs, outputs=outputs,
                                 show_progress="hidden")


def image_states(images: Sequence) -> list:
    """A State per image, for the live lines to read and to follow.
    ``gr.Image`` opens its picture for every wiring that reads it, and one it
    cannot open fails that wiring, with every line it writes; this one copies
    the values as the page sends them."""
    states = [gr.State() for _image in images]
    gr.on([image.change for image in images], lambda *values: values,
          inputs=images, outputs=states, preprocess=False,
          show_progress="hidden", trigger_mode="always_last")
    return states


def wire_together(triggers: Sequence, *parts: tuple) -> None:
    """One wiring for several functions that follow the same controls; each
    part is ``(function, inputs, outputs)``, as ``gr.on`` takes them.

    A control's event may start ONE ``always_last`` wiring (the default of
    ``.change``), no more: when Gradio 6.19 re-runs a wiring that had to wait,
    it re-runs every wiring of that event, so two of them keep each other
    running for ever (VERIFICATION_LOG §291.10). A State's change is free of
    this, so what cannot share a wiring follows a State the control is copied
    to (``lang_state``, ``fast_vae_state``)."""
    parts = [(fn, *(c if isinstance(c, (list, tuple)) else [c] for c in ends))
             for fn, *ends in parts]
    inputs = list({c._id: c for _fn, takes_, _writes in parts for c in takes_}.values())

    def together(*values):
        value = dict(zip((c._id for c in inputs), values))
        results = []
        for fn, takes_, writes in parts:
            result = fn(*(value[c._id] for c in takes_))
            results.extend(result if len(writes) > 1 else [result])
        return tuple(results)

    gr.on(triggers=triggers, fn=together, inputs=inputs,
          outputs=[c for _fn, _takes, writes in parts for c in writes],
          show_progress="hidden", trigger_mode="always_last")
